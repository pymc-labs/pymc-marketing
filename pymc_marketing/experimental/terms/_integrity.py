#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Structural and log-density checks for saved SCM posterior artifacts."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import xarray as xr
from numpy.typing import NDArray
from pymc.model.transform import remove_value_transforms
from pytensor.graph.basic import Variable

from pymc_marketing.names.mmm import SCMKey

_SAMPLE_DIMS = ("chain", "draw")
_LOGP_DRAWS = 3
_LOGP_RTOL = 1e-6


def _validate_posterior(model: pm.Model, posterior: xr.Dataset) -> None:
    for sample_dim in _SAMPLE_DIMS:
        coord = posterior.coords.get(sample_dim)
        if coord is None or coord.dims != (sample_dim,) or not coord.size:
            raise ValueError(
                f"The SCM posterior requires a nonempty {sample_dim!r} coordinate."
            )
        index = coord.to_index()
        if not index.is_unique or index.hasnans:
            raise ValueError(
                f"The SCM posterior has duplicate or missing {sample_dim!r} labels."
            )

    free = model.free_RVs
    if missing := [rv.name for rv in free if rv.name not in posterior.data_vars]:
        raise ValueError(f"The SCM posterior is missing free RVs: {missing}.")

    # Compare declared dimensions by name and labels. For implicit axes the
    # model has no labels to check, but its rank and axis lengths still apply.
    checked_dims: dict[str, int] = {}
    symbolic_lengths: list[Variable] = []
    unresolved: list[tuple[str, str, int]] = []
    for var in [*free, *model.deterministics]:
        name = var.name
        if name not in posterior.data_vars:
            continue
        value = posterior[name]
        # A sampler may store integer-valued deterministics as floats.
        if value.dtype.kind not in "biuf":
            raise ValueError(f"Incorrect posterior dtype for {name!r}: {value.dtype}.")
        axes = tuple(dim for dim in value.dims if dim not in _SAMPLE_DIMS)
        declared = model.named_vars_to_dims.get(name, ())
        if (
            len(axes) != var.ndim
            or value.ndim != var.ndim + len(_SAMPLE_DIMS)
            or not set(_SAMPLE_DIMS).issubset(value.dims)
            or len(set(axes)) != len(axes)
            or len(declared) > len(axes)
            or any(dim is not None and axes[i] != dim for i, dim in enumerate(declared))
        ):
            raise ValueError(
                f"The SCM posterior has incorrect dimensions for {name!r}: {value.dims}."
            )
        for i, (axis, static_size) in enumerate(zip(axes, var.type.shape, strict=True)):
            dim = declared[i] if i < len(declared) else None
            size = value.sizes[axis]
            if dim is not None and dim not in checked_dims:
                labels = model.coords[dim]
                if labels is None:
                    checked_dims[dim] = int(model.dim_lengths[dim].eval())
                else:
                    coord = posterior.coords.get(dim)
                    if (
                        coord is None
                        or coord.dims != (dim,)
                        or not coord.to_index().equals(
                            pd.Index(labels, tupleize_cols=False)
                        )
                    ):
                        raise ValueError(
                            f"The SCM posterior has incorrect labels for dimension {dim!r}."
                        )
                    checked_dims[dim] = len(labels)
            if (static_size is not None and size != static_size) or (
                dim is not None and size != checked_dims[dim]
            ):
                raise ValueError(
                    f"The SCM posterior has incorrect size for {name!r} along {axis!r}."
                )
            if dim is None and static_size is None:
                symbolic_lengths.append(var.shape[i])
                unresolved.append((name, axis, size))

    if symbolic_lengths:
        lengths = pytensor.function(
            [],
            symbolic_lengths,
            givens=[(rv, model.rvs_to_values[rv]) for rv in model.observed_RVs],
            mode="FAST_COMPILE",
            on_unused_input="ignore",
            no_default_updates=True,
        )()
        for (name, axis, size), length in zip(unresolved, lengths, strict=True):
            if size != length:
                raise ValueError(
                    f"The SCM posterior has incorrect size for {name!r} along {axis!r}."
                )


def _positions(value: Any, axis: str, size: int) -> NDArray[np.intp]:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= _LOGP_DRAWS
        or any(type(pos) is not int or not 0 <= pos < size for pos in value)
    ):
        raise ValueError(
            f"The saved SCM log-density requires nonempty, in-bounds integer {axis!r} positions."
        )
    return np.asarray(value, dtype=np.intp)


def _saved_scores(value: Any, label: str, count: int) -> NDArray[np.float64]:
    if (
        not isinstance(value, list)
        or len(value) != count
        or any(type(score) not in (int, float) for score in value)
    ):
        raise ValueError(
            f"The saved SCM {label} log-density must be a vector of {count} numbers."
        )
    try:
        scores = np.asarray(value, dtype=float)
    except OverflowError as exc:
        raise ValueError(f"The saved SCM {label} log-density is not finite.") from exc
    if not np.isfinite(scores).all():
        raise ValueError(f"The saved SCM {label} log-density is not finite.")
    return scores


def _log_densities(
    model: pm.Model,
    posterior: xr.Dataset,
    chain: NDArray[np.intp],
    draw: NDArray[np.intp],
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    # The posterior stores constrained values. As in SCM/1, the aggregate
    # includes free RV priors and observed likelihoods, but not potentials.
    untransformed = remove_value_transforms(model)
    free = untransformed.free_RVs
    observed = untransformed.observed_RVs
    rvs = [*free, *observed]
    values = untransformed.rvs_to_values
    evaluate = untransformed.compile_fn(
        untransformed.logp(vars=rvs, jacobian=False, sum=False),
        inputs=untransformed.value_vars,
        on_unused_input="ignore",
    )
    factors = {str(rv.name): np.empty(chain.size) for rv in observed}
    aggregate = np.empty(chain.size)
    for i, (c, d) in enumerate(zip(chain, draw, strict=True)):
        point = {}
        for rv in free:
            sample = posterior[rv.name].isel(chain=int(c), draw=int(d)).values
            converted = np.asarray(sample, dtype=values[rv].dtype)
            if converted.dtype.kind in "biu" and not np.array_equal(sample, converted):
                raise ValueError(f"Invalid discrete posterior value for {rv.name!r}.")
            point[values[rv].name] = converted
        raw = evaluate(point)
        total = 0
        for rv, logp in zip(rvs, raw, strict=True):
            score = np.asarray(logp).sum()
            if not np.isfinite(score):
                raise ValueError(f"The SCM log-density for {rv.name!r} is not finite.")
            if rv.name in factors:
                factors[rv.name][i] = score
            total = total + score
        aggregate[i] = total
    if not np.isfinite(aggregate).all():
        raise ValueError("The SCM aggregate log-density is not finite.")
    return aggregate, factors


def logp_check(
    model: pm.Model, posterior: xr.Dataset, members: Mapping[str, list[str]]
) -> dict[str, Any]:
    """Record aggregate and observed-factor densities at representative paired draws.

    Parameters
    ----------
    model : pymc.Model
        The model fitted to obtain the posterior.
    posterior : xarray.Dataset
        The fitted samples in their original units.
    members : Mapping[str, list[str]]
        Map each observed RV to the equations that contribute to its factor.

    Returns
    -------
    dict[str, Any]
        JSON-compatible checkpoint with positional sample indices and log-densities.
    """
    _validate_posterior(model, posterior)
    draws = posterior.sizes["draw"]
    total = posterior.sizes["chain"] * draws
    flat = np.unique(np.linspace(0, total - 1, num=_LOGP_DRAWS).round().astype(np.intp))
    chain, draw = np.divmod(flat, draws)
    aggregate, factors = _log_densities(model, posterior, chain, draw)
    return {
        "chain": chain.tolist(),
        "draw": draw.tolist(),
        SCMKey.LOGP: aggregate.tolist(),
        SCMKey.FACTORS: {
            name: {SCMKey.MEMBERS: members[name], SCMKey.LOGP: scores.tolist()}
            for name, scores in factors.items()
        },
    }


def verify_artifact(
    model: pm.Model,
    posterior: xr.Dataset,
    members: Mapping[str, list[str]],
    saved: Any,
    *,
    check: bool,
) -> None:
    """Validate posterior structure and optionally reproduce saved log-densities.

    Parameters
    ----------
    model : pymc.Model
        The rebuilt fitted model.
    posterior : xarray.Dataset
        The saved samples, which may be backed by a lazy store.
    members : Mapping[str, list[str]]
        Map each observed RV to the equations that contribute to its factor.
    saved : Any
        The saved checkpoint. SCM/1 checkpoints may omit factor details.
    check : bool
        Whether to evaluate densities at the saved positions. Structure is always checked.
    """
    _validate_posterior(model, posterior)
    if not isinstance(saved, Mapping):
        raise ValueError("The saved SCM log-density check must be a mapping.")
    chain, draw = (
        _positions(saved.get(dim), dim, posterior.sizes[dim]) for dim in _SAMPLE_DIMS
    )
    if chain.size != draw.size or len(set(zip(chain, draw, strict=True))) != chain.size:
        raise ValueError(
            "The saved SCM log-density requires distinct paired chain and draw positions."
        )
    aggregate = _saved_scores(saved.get(SCMKey.LOGP), "aggregate", chain.size)
    factors = {}
    if SCMKey.FACTORS in saved:
        saved_factors = saved[SCMKey.FACTORS]
        if (
            not isinstance(saved_factors, Mapping)
            or saved_factors.keys() != members.keys()
        ):
            raise ValueError(
                "The saved SCM log-density factor names do not match the model."
            )
        for name, equations in members.items():
            factor = saved_factors[name]
            if (
                not isinstance(factor, Mapping)
                or factor.get(SCMKey.MEMBERS) != equations
            ):
                raise ValueError(
                    f"The saved SCM factor membership for {name!r} does not match the model."
                )
            factors[name] = _saved_scores(
                factor.get(SCMKey.LOGP), f"factor {name!r}", chain.size
            )

    if not check:
        return
    rebuilt, rebuilt_factors = _log_densities(model, posterior, chain, draw)
    for name, scores in factors.items():
        _compare_scores(rebuilt_factors[name], scores, f"factor {name!r}")
    _compare_scores(rebuilt, aggregate, "aggregate")


def _compare_scores(
    rebuilt: NDArray[np.float64], saved: NDArray[np.float64], label: str
) -> None:
    if not np.allclose(rebuilt, saved, rtol=_LOGP_RTOL, atol=0):
        raise ValueError(
            f"The rebuilt model does not reproduce the saved log-density for {label} "
            f"(saved {saved.tolist()}, rebuilt {rebuilt.tolist()}). "
            "Pass check=False to skip the numerical comparison."
        )
