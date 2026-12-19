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
"""Posterior summary and sampler diagnostics for fitted inference data."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import arviz_stats as az
import numpy as np
import pandas as pd
import xarray as xr

_SAMPLE_DIMS: Final = ("chain", "draw")


@dataclass(frozen=True)
class DiagnosticReport:
    """Sampler diagnostics without a pass/fail verdict.

    Attributes
    ----------
    rhat, ess_bulk, ess_tail : xarray.Dataset or None
        Rank-normalized split R-hat and bulk and tail effective sample sizes, by parameter and coordinate.
    bfmi : xarray.DataArray or None
        Bayesian fraction of missing information, by chain.
    divergences, max_treedepth_hits : int or None
        Counts from per-draw sampler flags.
    divergence_rate : float or None
        Fraction of posterior draws that diverged, across all chains.

    Notes
    -----
    Missing diagnostics are ``None`` or NaN at the affected coordinates.
    """

    rhat: xr.Dataset | None
    ess_bulk: xr.Dataset | None
    ess_tail: xr.Dataset | None
    bfmi: xr.DataArray | None
    divergences: int | None
    max_treedepth_hits: int | None
    divergence_rate: float | None


def posterior(idata: xr.DataTree) -> xr.Dataset:
    """Validate the sample axes without materializing unrelated posterior variables.

    Parameters
    ----------
    idata : xarray.DataTree
        Fitted inference data with a posterior group.

    Returns
    -------
    xarray.Dataset
        Posterior samples with nonempty chain and draw axes.

    Raises
    ------
    ValueError
        If the posterior group is missing or does not contain posterior samples.
    """
    node = idata.children.get("posterior")
    if node is not None:
        dataset = node.to_dataset()
        if (
            all(dataset.sizes.get(dim, 0) > 0 for dim in _SAMPLE_DIMS)
            and any(var.size for var in dataset.data_vars.values())
            and all(
                set(_SAMPLE_DIMS).issubset(var.dims)
                for var in dataset.data_vars.values()
            )
        ):
            return dataset
    raise ValueError(
        "Diagnostics require a nonempty posterior with chain and draw dimensions. Fit the model first."
    )


def summary(
    idata: xr.DataTree, var_names: str | Sequence[str] | None = None, **kwargs: Any
) -> pd.DataFrame | xr.Dataset:
    """Summarize posterior draws using ArviZ.

    Parameters
    ----------
    idata : xarray.DataTree
        Fitted inference data.
    var_names : str or sequence of str, optional
        Posterior variables to summarize. By default, summarize all variables.
    **kwargs : Any
        Options for ArviZ summary, such as ``kind`` or ``fmt``. Only the posterior group is supported.

    Returns
    -------
    pandas.DataFrame or xarray.Dataset
        ArviZ summary of the selected posterior variables.

    Raises
    ------
    ValueError
        If there is no usable posterior or another group was requested.
    """
    dataset = posterior(idata)
    if kwargs.pop("group", "posterior") != "posterior":
        raise ValueError("Diagnostics summary only supports the posterior group.")
    kwargs.setdefault("sample_dims", _SAMPLE_DIMS)
    result = az.summary(dataset, var_names=var_names, **kwargs)
    return result.copy(deep=True) if isinstance(result, xr.Dataset) else result


def _sample_stat(
    stats: xr.Dataset, dataset: xr.Dataset, name: str
) -> xr.DataArray | None:
    stat = stats.data_vars.get(name)
    if stat is None or set(stat.dims) != set(_SAMPLE_DIMS):
        return None
    for dim in _SAMPLE_DIMS:
        index = stat.get_index(dim)
        if not index.is_unique or not index.equals(dataset.get_index(dim)):
            return None
    return stat


def _flag_count(flag: xr.DataArray | None) -> int | None:
    if flag is None or flag.dtype.kind not in "buif":
        return None
    values = flag.to_numpy()
    if not ((values == 0) | (values == 1)).all():
        return None
    return int(np.count_nonzero(values))


def check(
    idata: xr.DataTree, var_names: str | Sequence[str] | None = None
) -> DiagnosticReport:
    """Compute ArviZ estimates and report available sampler statistics.

    Parameters
    ----------
    idata : xarray.DataTree
        Fitted inference data. Sampler statistics must match the posterior sample axes and labels.
    var_names : str or sequence of str, optional
        Posterior variables for R-hat and ESS. Sampler statistics always describe the full fit.

    Returns
    -------
    DiagnosticReport
        Parameter estimates and sampler statistics, with unavailable metrics marked as missing.

    Raises
    ------
    ValueError
        If the fitted inference data do not contain a usable posterior.
    """
    dataset = posterior(idata)
    selected = dataset
    if var_names is not None:
        names = [var_names] if isinstance(var_names, str) else list(var_names)
        if missing := set(names).difference(dataset.data_vars):
            raise KeyError(f"Unknown posterior variables: {sorted(missing)}")
        selected = dataset[names]

    rhat = ess_bulk = ess_tail = None
    if selected.data_vars and dataset.sizes["draw"] >= 4:
        valid = np.isfinite(selected).all(dim=_SAMPLE_DIMS)
        ess_bulk = _valid_estimate(
            az.ess(selected, sample_dims=_SAMPLE_DIMS, method="bulk"), valid
        )
        ess_tail = _valid_estimate(
            az.ess(selected, sample_dims=_SAMPLE_DIMS, method="tail"), valid
        )
        if dataset.sizes["chain"] >= 2:
            rhat = _valid_estimate(az.rhat(selected, sample_dims=_SAMPLE_DIMS), valid)

    node = idata.children.get("sample_stats")
    if node is None:
        return DiagnosticReport(rhat, ess_bulk, ess_tail, None, None, None, None)

    stats = node.to_dataset()
    divergences = _flag_count(_sample_stat(stats, dataset, "diverging"))
    max_treedepth_hits = _flag_count(
        _sample_stat(stats, dataset, "reached_max_treedepth")
    )
    energy = _sample_stat(stats, dataset, "energy")
    bfmi = None
    if energy is not None and energy.sizes["draw"] >= 2 and energy.dtype.kind in "uif":
        if energy.dtype.kind != "f":
            energy = energy.astype(float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            estimate = az.bfmi(energy, sample_dims=_SAMPLE_DIMS)
        valid_energy = np.isfinite(energy).all(dim="draw")
        bfmi = estimate.where(np.isfinite(estimate) & valid_energy).copy(deep=True)

    sample_count = dataset.sizes["chain"] * dataset.sizes["draw"]
    return DiagnosticReport(
        rhat=rhat,
        ess_bulk=ess_bulk,
        ess_tail=ess_tail,
        bfmi=bfmi,
        divergences=divergences,
        max_treedepth_hits=max_treedepth_hits,
        divergence_rate=None if divergences is None else divergences / sample_count,
    )


def _valid_estimate(estimate: xr.Dataset, valid: xr.Dataset) -> xr.Dataset:
    return estimate.where(np.isfinite(estimate) & valid).copy(deep=True)
