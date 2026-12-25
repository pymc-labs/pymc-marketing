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
"""Bind fitted terms to deterministic, labeled inputs shared by scoring and optimization."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from functools import cache
from numbers import Integral
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytensor.xtensor as ptx
import xarray as xr
from pymc.pytensorf import rvs_in_graph
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Variable, clone_get_equiv
from pytensor.graph.replace import clone_replace
from pytensor.graph.rewriting import rewrite_graph
from pytensor.graph.traversal import ancestors, truncated_graph_inputs
from pytensor.tensor.shape import Shape, Shape_i
from pytensor.xtensor.type import XTensorSharedVariable, XTensorVariable, as_xtensor

from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._date_axis import (
    _date_axis_proof,
    _fixed_shape_proof,
)
from pymc_marketing.experimental.terms._replay import frozen_names, gp_index, gp_indexes
from pymc_marketing.experimental.terms._selection import check_replayable
from pymc_marketing.experimental.terms._temporal import (
    check_cadence,
    fitted_cadence,
    requires_cadence,
)
from pymc_marketing.experimental.terms._terms import MediaTransform
from pymc_marketing.mmm.components.adstock import (
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.names.mmm import Dim
from pymc_marketing.pytensor_utils import (
    _posterior_sample_major,
    extract_response_distribution,
    frozen_variables,
)
from pymc_marketing.terms import (
    Dot,
    ModelTerm,
    Parameter,
    Ref,
)
from pymc_marketing.terms._data import (
    _align_labels,
    _dates,
    validate_dataset,
)
from pymc_marketing.terms._graph import (
    BuildContext,
    Data,
    Equation,
    walk,
)

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._scm import SCM

_LOWER = ("lower_xtensor", "canonicalize", "stabilize")


def _input_provenance(
    context: BuildContext, declared: Collection[str]
) -> dict[Variable, str]:
    """Keep authoritative container ownership before inferring declared shared aliases."""
    model = context.model
    result = {model[raw]: raw for raw in context.data_variables}
    for variable, raw in context._registered_inputs.items():
        result.setdefault(variable, raw)
    for raw in declared:
        if raw in model.named_vars and isinstance(model[raw], XTensorSharedVariable):
            result.setdefault(model[raw], raw)
    return result


def _fitted_inputs(scm: SCM) -> dict[Variable, str]:
    """Recover fitted raw input provenance, including shared-term data aliases."""
    return _input_provenance(
        cast(BuildContext, scm._context),
        _data_dependencies({"equations": scm.equations}),
    )


def _fitted_graphs(terms: Mapping[str, Any], scm: SCM) -> list[Variable]:
    """Resolve fitted identities and explicit references without rebuilding equations."""
    context = cast(BuildContext, scm._context)
    result = []
    for node in walk(
        terms, stop=lambda node: id(node) in context.variables or isinstance(node, Ref)
    ):
        if id(node) in context.variables:
            value = context.variables[id(node)]
        elif isinstance(node, Ref):
            if node.name not in context.model.named_vars:
                raise ValueError(
                    f"Ref({node.name!r}) must reference a variable in the fitted model."
                )
            value = context.model[node.name]
        else:
            continue
        if isinstance(value, Variable):
            result.append(value)
    return result


def _posterior_leaves(fitted: BuildContext) -> set[Variable]:
    """Cut the fitted graph at free parameters and declared frozen deterministics."""
    return set(fitted.model.free_RVs) | set(
        frozen_variables(fitted.model, frozen_names(fitted)).values()
    )


def _data_dependencies(terms: Mapping[str, Any], scm: SCM | None = None) -> set[str]:
    """Find every declared input and, when fitted, inputs hidden behind named references."""
    context = None
    if scm is not None:
        scm._check_fitted("binding deterministic terms")
        context = cast(BuildContext, scm._context)
    required: set[str] = set()
    for node in walk(
        terms,
        stop=lambda node: (
            context is not None
            and (id(node) in context.variables or isinstance(node, Ref))
        ),
    ):
        # A fitted boundary reads its actual graph, not the prior or lifecycle recipe.
        if context is not None and (
            id(node) in context.variables or isinstance(node, Ref)
        ):
            continue
        if isinstance(node, Data):
            required.add(node.var_name)
        elif isinstance(node, ModelTerm):
            required.update(node.data_vars)
    if scm is not None and context is not None:
        inputs = _fitted_inputs(scm)
        blockers = _posterior_leaves(context) | set(context.model.observed_RVs)
        required.update(
            inputs[node]
            for node in ancestors(_fitted_graphs(terms, scm), blockers=blockers)
            if node in inputs
        )
    return required


def _scenario_data(
    scm: SCM, required: set[str], data: xr.Dataset, clocks: set[str]
) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
    """Align scenario inputs, retaining fitted dimension and nondate label order."""
    if not isinstance(data, xr.Dataset):
        raise TypeError("Scenario data must be an xarray.Dataset.")
    missing = required.difference(data.data_vars)
    if missing:
        raise ValueError(f"Required scenario data are missing: {sorted(missing)}.")
    if missing_clocks := clocks.difference(data.variables):
        raise ValueError(
            f"Selected fitted GPs require fixed time references {sorted(missing_clocks)}. "
            "Supply their values in scenario data; dates alone do not supply a separate clock."
        )
    # Non-dimension clocks are fixed inputs even when supplied as auxiliary coordinates.
    data = scm._prediction_data(
        xr.Dataset(
            {
                name: data[name].variable
                for name in sorted(required | clocks.difference(data.dims))
            },
            coords={
                name: coord
                for name, coord in data.coords.items()
                if name in data.dims or name not in clocks
            },
        ),
        required,
        time_references=clocks,
    )
    templates = {name: data[name] for name in sorted(required)}
    if any("sample" in value.dims for value in templates.values()):
        raise ValueError("Input dimension 'sample' is reserved for posterior draws.")
    return data, templates


def _window_input(
    value: xr.DataArray, template: xr.DataArray, name: str, *, fixed_clock: bool
) -> xr.DataArray:
    """Align a fixed window input, preserving explicit datetime clocks."""
    value = _align_labels(
        value, template, dims=[dim for dim in template.dims if dim != Dim.DATE]
    ).transpose(*template.dims)
    if fixed_clock and template.dtype.kind == "M":
        if value.dtype.kind != "M" or np.isnat(value.values).any():
            raise ValueError(f"Time reference {name!r} needs finite datetime values.")
        return value
    return BuildContext._canonical_input(value, name, copy=not fixed_clock)


def _append_carryover(
    scm: SCM,
    scenario: xr.Dataset,
    templates: Mapping[str, xr.DataArray],
    carryover: int | xr.Dataset,
    clocks: set[str],
) -> tuple[xr.Dataset, dict[str, XTensorVariable]]:
    """Append owned fixed tail rows without inventing GP clock values."""
    dated_clocks = {
        name
        for name in clocks
        if name in scenario.data_vars and Dim.DATE in scenario[name].dims
    }
    dated = {name for name, value in templates.items() if Dim.DATE in value.dims}
    dated.update(dated_clocks)
    if isinstance(carryover, xr.Dataset):
        missing = (dated - dated_clocks).difference(carryover.data_vars)
        missing.update(dated_clocks.difference(carryover.variables))
        extra = set(carryover.data_vars).difference(dated)
        if missing or extra:
            raise ValueError(
                f"Carryover requires exactly the date-indexed inputs {sorted(dated)}; "
                f"missing {sorted(missing)}, extra {sorted(extra)}."
            )
        tail = validate_dataset(
            carryover.reset_coords(sorted(dated_clocks.intersection(carryover.coords)))
        )
        if Dim.DATE not in tail.dims:
            raise ValueError("Carryover data must contain labeled tail dates.")
    else:
        if (
            isinstance(carryover, bool)
            or not isinstance(carryover, Integral)
            or carryover < 0
        ):
            raise ValueError(
                "Carryover must be a nonnegative integer or an xarray.Dataset."
            )
        if not carryover:
            return scenario, {}
        if dated_clocks:
            raise ValueError(
                f"Carryover requires explicit values for fixed GP time references {sorted(dated_clocks)}. "
                "Supply a carryover dataset instead of an integer."
            )
        frequency = fitted_cadence(cast(xr.Dataset, scm._training_data))
        if Dim.DATE not in scenario.dims:
            raise ValueError("Carryover requires labeled decided dates.")
        dates = pd.date_range(
            scenario.get_index(Dim.DATE)[-1], periods=int(carryover) + 1, freq=frequency
        )[1:].as_unit("us")
        tail = xr.Dataset(
            {
                name: xr.DataArray(
                    np.zeros(
                        tuple(
                            len(dates) if dim == Dim.DATE else value.sizes[dim]
                            for dim in value.dims
                        ),
                        dtype="float64",
                    ),
                    dims=value.dims,
                    coords={
                        dim: dates if dim == Dim.DATE else value.coords[dim]
                        for dim in value.dims
                    },
                )
                for name, value in templates.items()
                if name in dated
            },
            coords={Dim.DATE: dates},
        )
    if Dim.DATE not in scenario.dims:
        raise ValueError("Carryover requires labeled decided dates.")
    if tail.get_index(Dim.DATE)[0] <= scenario.get_index(Dim.DATE)[-1]:
        raise ValueError("Carryover dates must strictly follow decided dates.")
    arrays = dict(scenario.data_vars)
    fixed = {}
    for name in sorted(dated):
        template = scenario[name]
        value = tail[name]
        if set(value.dims) != set(template.dims):
            raise ValueError(
                f"Carryover input {name!r} must have dimensions {template.dims}."
            )
        value = _window_input(value, template, name, fixed_clock=name in clocks)
        if name in templates:
            fixed[name] = as_xtensor(value)
        arrays[name] = xr.concat(
            [template, value],
            dim=Dim.DATE,
            coords="minimal",
            compat="override",
            join="exact",
        )
    coords = dict(scenario.coords)
    coords[Dim.DATE] = np.concatenate(
        [scenario.coords[Dim.DATE].values, tail.coords[Dim.DATE].values]
    )
    combined = xr.Dataset(arrays, coords=coords)
    if not isinstance(carryover, xr.Dataset):
        check_cadence(cast(xr.Dataset, scm._training_data), combined, frequency)
    return combined, fixed


def _prepend_history(
    scenario: xr.Dataset,
    templates: Mapping[str, xr.DataArray],
    history: xr.Dataset | None,
    clocks: set[str],
) -> tuple[xr.Dataset, dict[str, XTensorVariable], int]:
    """Prepend fixed history dates, adding values only to date-indexed inputs."""
    if history is None:
        return scenario, {}, 0
    if not isinstance(history, xr.Dataset):
        raise TypeError("History must be an xarray.Dataset.")
    if Dim.DATE not in scenario.dims:
        raise ValueError("History requires a date-indexed scenario.")
    dated = {name for name, value in templates.items() if Dim.DATE in value.dims}
    dated_clocks = {
        name
        for name in clocks
        if name in scenario.data_vars and Dim.DATE in scenario[name].dims
    }
    missing = dated.difference(history.data_vars)
    missing.update(dated_clocks.difference(history.variables))
    dated.update(dated_clocks)
    if missing:
        raise ValueError(f"History is missing date-indexed inputs: {sorted(missing)}.")
    history_variables = sorted(dated | ({Dim.DATE} & set(history.coords)))
    history = validate_dataset(
        history[history_variables].reset_coords(
            sorted(dated_clocks.intersection(history.coords))
        )
    )
    if Dim.DATE not in history.dims:
        raise ValueError("History must contain labeled dates.")
    if history.get_index(Dim.DATE)[-1] >= scenario.get_index(Dim.DATE)[0]:
        raise ValueError("History dates must strictly precede scenario dates.")
    arrays = dict(scenario.data_vars)
    fixed = {}
    for name in sorted(dated):
        template = scenario[name]
        value = history[name]
        if set(value.dims) != set(template.dims):
            raise ValueError(
                f"History input {name!r} must have dimensions {template.dims}."
            )
        value = _window_input(value, template, name, fixed_clock=name in clocks)
        if name in templates:
            fixed[name] = as_xtensor(value)
        arrays[name] = xr.concat(
            [value, template],
            dim=Dim.DATE,
            coords="minimal",
            compat="override",
            join="exact",
        )
    coords = dict(scenario.coords)
    coords[Dim.DATE] = np.concatenate(
        [history.coords[Dim.DATE].values, scenario.coords[Dim.DATE].values]
    )
    return xr.Dataset(arrays, coords=coords), fixed, history.sizes[Dim.DATE]


def _dated_constant_replacements(
    context: BuildContext,
    built: Mapping[str, XTensorVariable],
    blockers: set[Variable],
) -> dict[Variable, Variable]:
    """Validate selected deterministic constant labels, selecting covered scenario dates."""
    selected = set(ancestors(list(built.values()), blockers=blockers))
    needed = {
        variable: value
        for variable, value in context._labeled_constants.items()
        if variable in selected
    }
    if not needed:
        return {}
    reference = xr.Dataset(
        coords=_coordinates(
            {
                dim: pd.Index(labels, name=dim, tupleize_cols=False)
                for dim, labels in context.model.coords.items()
                if labels is not None
            }
        )
    )
    replacements = {}
    for variable, value in needed.items():
        for dim in value.dims:
            if dim not in value.coords or value.coords[dim].dims != (dim,):
                raise ValueError(
                    f"Deterministic constant dimension {dim!r} must label its own dimension."
                )
        value = _align_labels(
            value, reference, dims=[dim for dim in value.dims if dim != Dim.DATE]
        )
        if Dim.DATE in value.dims:
            replacements[variable] = as_xtensor(context._select_constant_dates(value))
    return replacements


def _check_history_dates(
    scm: SCM,
    terms: Mapping[str, Any],
    context: BuildContext,
    built: Mapping[str, XTensorVariable],
    inputs: Mapping[Variable, str],
    templates: Mapping[str, xr.DataArray],
    dated_constants: Mapping[Variable, Variable],
    gp_sources: set[Variable],
    *,
    history: bool = True,
) -> None:
    """Prove ordered combined axes, retaining stricter measured-history semantics."""
    fitted = cast(BuildContext, scm._context)
    leaves = _posterior_leaves(fitted)
    blockers = leaves | set(fitted.model.observed_RVs)
    sources = {
        value
        for value, raw in inputs.items()
        if raw in templates and Dim.DATE in templates[raw].dims
    }
    sources.update(
        value
        for value in leaves | gp_sources
        if Dim.DATE
        in getattr(value, "dims", fitted.model.named_vars_to_dims.get(value.name, ()))
    )
    sources.update(dated_constants)
    fourier_outputs = {
        value
        for _, term in context._fourier_terms.values()
        if isinstance(value := context.variables.get(id(term)), XTensorVariable)
    }
    sources.update(fourier_outputs)
    adstock_inputs: dict[Variable, Variable] = {}
    for node in walk([terms, scm.equations]):
        if not isinstance(node, MediaTransform) or type(node.transformation) not in (
            BinomialAdstock,
            DelayedAdstock,
            GeometricAdstock,
            WeibullCDFAdstock,
            WeibullPDFAdstock,
        ):
            continue
        value = context.variables.get(id(node))
        media = context.variables.get(id(node.media), node.media)
        if isinstance(value, XTensorVariable) and isinstance(media, XTensorVariable):
            # Built-in adstock retains the input's date axis after its internal padding/convolution.
            adstock_inputs[value] = media
        elif (
            isinstance(value, XTensorVariable)
            and isinstance(media, xr.DataArray)
            and Dim.DATE in media.dims
        ):
            # Literal dated media have already passed immutable constant-label validation.
            sources.add(value)

    depends_on_dates, preserves_dates = _date_axis_proof(
        sources,
        blockers,
        set(inputs) | blockers | fourier_outputs | gp_sources,
        context.ds.sizes.get(Dim.DATE, 0),
        adstock_inputs=adstock_inputs,
        history=history,
    )

    for name, output in built.items():
        if Dim.DATE not in output.dims:
            if history and depends_on_dates(output):
                raise ValueError(
                    f"Selected term {name!r} reduces date before history can be removed; "
                    "select a date-indexed term and reduce scenario dates in the callback instead."
                )
        elif not preserves_dates(output):
            if not history:
                raise ValueError(
                    f"Selected term {name!r} must retain the full date axis in its original order; "
                    "perform date slicing and scoring inside the callback instead."
                )
            raise ValueError(
                f"Selected term {name!r} must retain the full combined date axis in its original order "
                "without a dependency that reduces date before history can be removed; "
                "perform date slicing and scoring inside the callback instead."
            )


def _check_temporal_dates(
    scm: SCM,
    terms: Mapping[str, Any],
    context: BuildContext,
    built: Mapping[str, XTensorVariable],
) -> None:
    """Validate selected temporal cadence even when history and carryover are absent."""
    fitted = cast(BuildContext, scm._context)
    blockers = _posterior_leaves(fitted) | set(fitted.model.observed_RVs)
    selected = set(ancestors(list(built.values()), blockers=blockers))
    temporal = False
    for node in walk([terms, scm.equations]):
        value = context.variables.get(id(node))
        if not isinstance(value, Variable) or value not in selected:
            continue
        temporal |= requires_cadence(node, value)
    if temporal:
        training = cast(xr.Dataset, scm._training_data)
        check_cadence(training, context.ds, fitted_cadence(training))


def _check_history_inputs(
    scm: SCM,
    terms: Mapping[str, Any],
    context: BuildContext,
    built: Mapping[str, XTensorVariable],
    templates: Mapping[str, xr.DataArray],
    dated_constants: Mapping[Variable, Variable],
    gp_sources: set[Variable],
    varying: set[str],
) -> None:
    """Validate full date provenance and immutable temporal history."""
    fitted = cast(BuildContext, scm._context)
    blockers = _posterior_leaves(fitted) | set(fitted.model.observed_RVs) | gp_sources
    selected = set(ancestors(list(built.values()), blockers=blockers))
    inputs = _fitted_inputs(scm)
    inputs.update(_input_provenance(context, templates))

    fourier_outputs = {
        value
        for _, term in context._fourier_terms.values()
        if isinstance(value := context.variables.get(id(term)), XTensorVariable)
    }
    has_fixed_shape = _fixed_shape_proof(set(inputs) | blockers | fourier_outputs)

    # A fixed input shape is harmless; a data-dependent cardinality is not.
    value_blockers = blockers | {
        value
        for value in selected
        if value.owner is not None
        and isinstance(value.owner.op, (Shape, Shape_i))
        and has_fixed_shape(value.owner.inputs[0])
    }
    _check_history_dates(
        scm, terms, context, built, inputs, templates, dated_constants, gp_sources
    )
    dated_inputs = {
        value
        for value, raw in inputs.items()
        if raw in templates and Dim.DATE in templates[raw].dims
    }

    @cache
    def depends_on_dated_decisions(value: Variable) -> bool:
        if value in dated_inputs:
            return True
        if value in value_blockers or value.owner is None:
            return False
        return any(depends_on_dated_decisions(item) for item in value.owner.inputs)

    for node in walk([terms, scm.equations]):
        value = context.variables.get(id(node))
        if not isinstance(value, Variable) or value not in selected:
            continue
        lookback = getattr(node, "required_history", 0)
        if not lookback:
            continue
        upstream_nodes = set(ancestors([value], blockers=value_blockers))
        upstream = {
            inputs[ancestor] for ancestor in upstream_nodes if ancestor in inputs
        }
        static = sorted(
            raw
            for raw in upstream
            if raw in varying and Dim.DATE not in templates[raw].dims
        )
        if static:
            raise ValueError(
                f"Static inputs {static} occur upstream of a history-dependent term; "
                "scenario decisions must not change measured history. "
                "Place static decision inputs downstream of temporal terms instead."
            )
        if any(
            isinstance(ancestor, XTensorVariable)
            and Dim.DATE not in ancestor.dims
            and depends_on_dated_decisions(ancestor)
            for ancestor in upstream_nodes
        ):
            raise ValueError(
                "A decision-derived intermediate reduces date upstream of a history-dependent term; "
                "scenario decisions must not change measured history. "
                "Place date reductions downstream of temporal terms or score them inside the callback instead."
            )


def _freeze_posterior_shapes(
    scm: SCM,
    context: BuildContext,
    built: dict[str, XTensorVariable],
    gp_sources: set[Variable],
) -> dict[str, XTensorVariable]:
    """Freeze proven shape metadata before adding a posterior sample axis."""
    fitted = cast(BuildContext, scm._context)
    leaves = _posterior_leaves(fitted)
    blockers = leaves | set(fitted.model.observed_RVs)
    nodes = set(ancestors(list(built.values()), blockers=blockers))
    inputs = _fitted_inputs(scm)
    inputs.update(_input_provenance(context, context.data_variables))
    fourier = {
        value
        for _, term in context._fourier_terms.values()
        if isinstance(value := context.variables.get(id(term)), XTensorVariable)
    }
    fixed_shape = _fixed_shape_proof(set(inputs) | blockers | fourier | gp_sources)
    shapes = [
        node
        for node in nodes
        if node.owner is not None
        and isinstance(node.owner.op, (Shape, Shape_i))
        and fixed_shape(node.owner.inputs[0])
        and leaves.intersection(ancestors([node], blockers=blockers))
    ]
    if not shapes:
        return built
    shape_nodes = set(ancestors(shapes, blockers=blockers))
    replacements: dict[Variable, Variable] = {
        original: context.model[raw]
        for original, raw in inputs.items()
        if raw in context.data_variables
    }
    # These are value-free shape stand-ins, never substitute posterior values or priors.
    for value in shape_nodes.intersection(leaves | fourier | gp_sources):
        dims = getattr(
            value, "dims", fitted.model.named_vars_to_dims.get(value.name, ())
        )
        sizes = []
        for dim in dims:
            if dim in context.ds.sizes:
                sizes.append(context.ds.sizes[dim])
            else:
                labels = context.model.coords.get(dim)
                if labels is None:
                    raise ValueError(
                        f"Posterior shape metadata requires labeled coordinates for {dim!r}."
                    )
                sizes.append(len(labels))
        zeros = pt.zeros(sizes, dtype=value.dtype)
        replacements[value] = (
            as_xtensor(zeros, dims=dims)
            if isinstance(value, XTensorVariable)
            else zeros
        )
    rewritten = clone_replace(shapes, replace=replacements, rebuild_strict=False)
    values = pytensor.function([], rewritten)()
    outputs = list(built.values())
    boundaries = {
        **{
            node: pt.as_tensor_variable(value)
            for node, value in zip(shapes, values, strict=True)
        },
        **{rv: rv for rv in blockers},
    }
    memo = clone_get_equiv(
        list(truncated_graph_inputs(outputs, boundaries)),
        outputs,
        copy_inputs=False,
        copy_orphans=False,
        memo=boundaries,
        strict=False,
    )
    return {name: cast(XTensorVariable, memo[value]) for name, value in built.items()}


def _condition_outputs(
    scm: SCM,
    built: dict[str, XTensorVariable],
    data: xr.Dataset,
    shape_context: BuildContext,
    gp_sources: set[Variable],
) -> tuple[dict[str, XTensorVariable], pd.Index | None]:
    """Condition fitted posterior leaves, rejecting stochastic outcomes and foreign RVs."""
    context = cast(BuildContext, scm._context)
    model = context.model
    leaves = _posterior_leaves(context)
    blockers = leaves | set(model.observed_RVs)
    nodes = set(ancestors(list(built.values()), blockers=blockers))
    # An equation observing a latent has no model variable of its own
    equations = {
        model[name]
        for name in context.equation_names.values()
        if name in model.named_vars
    }
    if nodes.intersection(equations):
        raise ValueError(
            "Selected terms must be deterministic, not stochastic Equation outputs."
        )
    placeholders = clone_replace(
        list(built.values()), replace={value: value.clone() for value in leaves}
    )
    if rvs_in_graph(placeholders):
        raise ValueError(
            "Selected terms contain stochastic variables not bound to this fitted model; "
            "use its actual fitted parameter objects, not new parameters with matching names."
        )
    built = _freeze_posterior_shapes(scm, shape_context, built, gp_sources)
    nodes = set(ancestors(list(built.values()), blockers=blockers))
    needed = nodes.intersection(leaves)
    if not needed:
        return built, None
    posterior = cast(xr.DataTree, scm.idata)["posterior"].to_dataset()
    indexers = {}
    for rv in needed:
        if rv.name not in posterior:
            kind = "parameter" if rv in model.free_RVs else "frozen deterministic"
            raise ValueError(f"The fitted posterior is missing {kind} {rv.name!r}.")
        value = posterior[rv.name]
        dims = getattr(rv, "dims", model.named_vars_to_dims.get(rv.name, ()))
        for dim in dims:
            if dim == "sample":
                raise ValueError(
                    "Parameter dimension 'sample' is reserved for posterior draws."
                )
            if dim not in data.coords:
                raise ValueError(
                    f"Posterior parameter {rv.name!r} requires scenario labels for {dim!r}."
                )
            labels = data.get_index(dim)
            given = value.get_index(dim)
            if dim == Dim.DATE:
                matches = given.is_unique and labels.isin(given).all()
            else:
                matches = (
                    given.is_unique
                    and len(labels) == len(given)
                    and labels.isin(given).all()
                )
            if not matches:
                raise ValueError(
                    f"Posterior parameter {rv.name!r} has no fitted draws for the requested {dim!r} labels."
                )
            indexers[dim] = data.coords[dim]
    # This is a labeled, read-only view of the actual joint draws, not an assignment to the SCM.
    posterior = posterior[sorted(cast(str, rv.name) for rv in needed)].sel(indexers)
    idata = xr.DataTree.from_dict({"posterior": posterior})
    sampled = [
        name
        for name, value in built.items()
        if leaves.intersection(ancestors([value], blockers=leaves))
    ]
    conditioned = extract_response_distribution(
        model,
        idata,
        [built[name] for name in sampled],
        frozen_deterministics=list(frozen_names(context)),
    )
    result = dict(built)
    # Every built output is an xtensor, and an xtensor response comes back as one.
    result.update(zip(sampled, cast(list[XTensorVariable], conditioned), strict=True))
    return result, _posterior_sample_major(idata).get_index("sample")


def _coordinates(coords: Mapping[str, pd.Index]) -> xr.Coordinates:
    """Construct labeled coordinates without implicit MultiIndex promotion."""
    result = xr.Coordinates(
        {
            dim: labels
            for dim, labels in coords.items()
            if not isinstance(labels, pd.MultiIndex)
        }
    )
    for dim, labels in coords.items():
        if isinstance(labels, pd.MultiIndex):
            result.update(xr.Coordinates.from_pandas_multiindex(labels, dim))
    return result


class _BoundTerms:
    """Evaluate selected deterministic terms on original-unit scenario decisions."""

    def __init__(
        self,
        outputs: dict[str, XTensorVariable],
        containers: dict[str, XTensorSharedVariable],
        templates: dict[str, xr.DataArray],
        coords: dict[str, pd.Index],
        output_coords: dict[str, pd.Index],
        history: dict[str, XTensorVariable],
        carryover: dict[str, XTensorVariable],
    ) -> None:
        self.outputs = outputs
        self.containers = containers
        self.templates = templates
        self.coords = coords
        self.output_coords = output_coords
        self._history = history
        self._carryover = carryover
        self._full_date_sources: set[Variable] = set()
        self._numeric: Callable[..., list[np.ndarray]] | None = None

    def __call__(self, u: Mapping[str, XTensorVariable]) -> dict[str, XTensorVariable]:
        """Substitute decided inputs once, surrounding them with fixed history and tail."""
        missing = set(self.containers).difference(u)
        extra = set(u).difference(self.containers)
        if missing or extra:
            raise ValueError(
                f"evaluate requires exactly {sorted(self.containers)}; "
                f"missing {sorted(missing)}, extra {sorted(extra)}."
            )
        replacements = {}
        for name, container in self.containers.items():
            value = u[name]
            if not isinstance(value, XTensorVariable):
                raise TypeError(f"Input {name!r} must be an XTensorVariable.")
            if set(value.dims) != set(container.dims):
                raise ValueError(
                    f"Input {name!r} must have dimensions {container.dims}, got {value.dims}."
                )
            value = value.transpose(*container.dims)
            if name in self._history:
                value = ptx.concat([self._history[name], value], dim=Dim.DATE)
            if name in self._carryover:
                value = ptx.concat([value, self._carryover[name]], dim=Dim.DATE)
            replacements[container] = value
        values = clone_replace(
            list(self.outputs.values()), replace=replacements, rebuild_strict=False
        )
        outputs = {
            name: as_xtensor(
                pt.specify_shape(
                    value.values,
                    tuple(len(self.output_coords[dim]) for dim in value.dims),
                ),
                dims=value.dims,
            )
            for name, value in zip(
                self.outputs, cast(list[XTensorVariable], values), strict=True
            )
        }
        self._full_date_sources.update(
            value for value in outputs.values() if Dim.DATE in value.dims
        )
        return outputs

    def constant(self, value: xr.DataArray) -> XTensorVariable:
        """Align a labeled original-unit constant to the evaluator's coordinates.

        Parameters
        ----------
        value : xarray.DataArray
            Scalar or labeled array over decided or full output dates and posterior dimensions.

        Returns
        -------
        XTensorVariable
            Constant with each dimension's labels in evaluator order.
        """
        if not isinstance(value, xr.DataArray):
            raise TypeError("constant expects a labeled xarray.DataArray.")
        for dim in value.dims:
            if dim not in value.coords or value.coords[dim].dims != (dim,):
                raise ValueError(
                    f"Constant dimension {dim!r} must label its own dimension."
                )
        coords = self.coords
        if Dim.DATE in value.dims:
            labels = _dates(value.get_index(Dim.DATE)).as_unit("us")
            for candidate in (self.coords, self.output_coords):
                if Dim.DATE not in candidate:
                    continue
                target = _dates(candidate[Dim.DATE]).as_unit("us")
                if (
                    labels.is_unique
                    and len(labels) == len(target)
                    and labels.isin(target).all()
                ):
                    coords = candidate
                    break
            else:
                raise ValueError(
                    "Constant 'date' labels must match exactly the decided dates or the full "
                    "decided-plus-carryover output dates."
                )
        reference = xr.Dataset(coords=_coordinates(coords))
        result = as_xtensor(_align_labels(value, reference).astype(float))
        if Dim.DATE in result.dims and len(coords[Dim.DATE]) == len(
            self.output_coords[Dim.DATE]
        ):
            self._full_date_sources.add(result)
        return result

    def decided(self, value: XTensorVariable) -> XTensorVariable:
        """Select decided rows only after proving a full ordered output date axis."""
        if not isinstance(value, XTensorVariable):
            raise TypeError("decided expects an XTensorVariable output.")
        if Dim.DATE not in value.dims:
            return value
        _, preserves_dates = _date_axis_proof(
            self._full_date_sources,
            self._full_date_sources,
            self._full_date_sources,
            len(self.output_coords[Dim.DATE]),
        )
        if not preserves_dates(value):
            raise ValueError(
                "decided expects the full output date axis in its original order; "
                "call evaluate.decided on the full ordered output before slicing or permuting dates."
            )
        return value.isel(date=slice(0, len(self.coords[Dim.DATE])))

    def validate_plan(
        self, plan: xr.Dataset | Mapping[str, xr.DataArray]
    ) -> dict[str, np.ndarray]:
        """Require exactly the decided inputs and labels, returning canonical numeric arrays."""
        if not isinstance(plan, (xr.Dataset, Mapping)):
            raise TypeError(
                "An evaluation plan must be an xarray.Dataset or a mapping of DataArrays."
            )
        names = set(plan.data_vars) if isinstance(plan, xr.Dataset) else set(plan)
        missing = set(self.templates).difference(names)
        extra = names.difference(self.templates)
        if missing or extra:
            raise ValueError(
                f"An evaluation plan requires exactly {sorted(self.templates)}; "
                f"missing {sorted(missing)}, extra {sorted(extra)}."
            )
        arrays = {}
        for name, template in self.templates.items():
            value = plan[name]
            if not isinstance(value, xr.DataArray):
                raise TypeError(
                    f"Plan input {name!r} must be a labeled xarray.DataArray."
                )
            if set(value.dims) != set(template.dims):
                raise ValueError(
                    f"Input {name!r} must have dimensions {template.dims}, got {value.dims}."
                )
            for dim in value.dims:
                if dim not in value.coords or value.coords[dim].dims != (dim,):
                    raise ValueError(
                        f"Plan input {name!r} dimension {dim!r} must label its own dimension."
                    )
            value = _align_labels(value, template).transpose(*template.dims)
            value = validate_dataset(value.to_dataset(name=name))[name]
            value = BuildContext._canonical_input(value, name)
            arrays[name] = value.values
        return arrays

    def compile(self) -> None:
        """Compile numeric evaluation once without evaluating any placeholder plan."""
        if self._numeric is not None:
            return
        tensors = {
            name: pt.tensor(name=name, dtype="float64", shape=template.shape)
            for name, template in self.templates.items()
        }
        values = self(
            {
                name: as_xtensor(tensors[name], dims=template.dims)
                for name, template in self.templates.items()
            }
        )
        outputs = rewrite_graph(
            [value.values for value in values.values()], include=_LOWER
        )
        self._numeric = pytensor.function(
            list(tensors.values()),
            outputs,
            on_unused_input="ignore",
        )

    def evaluate(self, plan: xr.Dataset | Mapping[str, xr.DataArray]) -> xr.Dataset:
        """Evaluate a decided plan on the already bound joint posterior draws.

        Parameters
        ----------
        plan : xarray.Dataset or mapping of str to xarray.DataArray
            Exactly the decided inputs with the bound dimensions and coordinate labels.

        Returns
        -------
        xarray.Dataset
            Selected original-unit outputs over decided and carryover dates, excluding history.
            Only posterior-dependent outputs carry ``sample``.
        """
        arrays = self.validate_plan(plan)
        self.compile()
        numeric = cast(Callable[..., list[np.ndarray]], self._numeric)(*arrays.values())
        return xr.Dataset(
            {
                name: xr.DataArray(
                    value,
                    dims=output.dims,
                    coords=_coordinates(
                        {dim: self.output_coords[dim] for dim in output.dims}
                    ),
                )
                for (name, output), value in zip(
                    self.outputs.items(), numeric, strict=True
                )
            }
        )


def _bind_terms(
    scm: SCM,
    terms: Mapping[str, Any],
    data: xr.Dataset,
    history: xr.Dataset | None = None,
    continuation: int | xr.Dataset | None = None,
    *,
    required: set[str],
    varying: set[str],
) -> _BoundTerms:
    """Reuse fitted term provenance, freeze the joint posterior, and bind only selected inputs."""
    scm._check_fitted("binding deterministic terms")
    fitted = cast(SCMContext, scm._context)
    admitted = tuple(walk(terms, stop=lambda node: id(node) in fitted.variables))
    check_replayable(admitted)
    blockers = _posterior_leaves(fitted) | set(fitted.model.observed_RVs)
    fitted_nodes = set(ancestors(_fitted_graphs(terms, scm), blockers=blockers))
    # Check before rebuilding or rewriting the graph. A non-date
    # latent is still an equation, even when its fitted draw is a free RV.
    if any(isinstance(node, Equation) for node in admitted) or any(
        fitted.variables.get(key) in fitted_nodes for key in fitted.equations
    ):
        raise ValueError(
            "Selected terms must be deterministic, not stochastic Equation outputs."
        )
    check_replayable(
        node
        for node in walk(scm.equations)
        if fitted.variables.get(id(node)) in fitted_nodes
    )
    check_replayable(
        owner
        for name, owner in fitted.producers.items()
        if fitted.model[name] in fitted_nodes
    )
    indexes = {
        index: term
        for index, term in gp_indexes(fitted).items()
        if index in fitted_nodes
    }
    clocks = {term.var_name for term in indexes.values()}
    if shared := varying.intersection(clocks):
        raise ValueError(
            f"GP time references {sorted(shared)} also appear as ordinary inputs. "
            "Keep the GP index fixed by excluding these names from vary."
        )
    scenario, templates = _scenario_data(scm, required, data, clocks)
    output_scenario, tail = _append_carryover(
        scm, scenario, templates, 0 if continuation is None else continuation, clocks
    )
    combined, fixed, history_length = _prepend_history(
        output_scenario, templates, history, clocks
    )
    for node in admitted:
        if isinstance(node, (Parameter, Dot)) and id(node) not in fitted.variables:
            raise ValueError(
                "Selected terms contain a stochastic parameter not bound to this fitted model; "
                "use its actual fitted parameter objects, not new parameters with matching names."
            )
    with pm.Model(
        model=None,
        coords={
            dim: coord.values
            for dim, coord in combined.coords.items()
            if dim in combined.dims
        },
    ) as model:
        context = BuildContext(
            combined,
            bindings=scm._bindings,
            prediction=True,
            allow_constant_date_subset=True,
        )
        # Reuse the fitted deterministic graph and its actual random-variable identities.
        context.variables.update(fitted.variables)
        for node in admitted:
            if isinstance(node, Ref) and id(node) not in context.variables:
                context.variables[id(node)] = fitted.model[node.name]
        context._labeled_constants.update(fitted._labeled_constants)
        context._suggested_names.update(fitted._suggested_names)
        context._fourier_terms.update(fitted._fourier_terms)
        context._names.update(fitted._names)
        containers = {
            name: cast(XTensorSharedVariable, context.data(name)) for name in templates
        }
        built = {name: as_xtensor(context.build(term)) for name, term in terms.items()}
    selected = set(ancestors(list(built.values()), blockers=blockers))
    gp_sources = selected.intersection(indexes)
    gp_clones = {id(term): index for index, term in indexes.items()}
    for name, owner in fitted.producers.items():
        index = gp_clones.get(id(fitted._clones.get(id(owner))))
        if index is None:
            continue
        value = fitted.model[name]
        # Only the GP's own time-indexed outputs are trusted, never downstream transforms.
        if (
            value in selected
            and isinstance(value, XTensorVariable)
            and indexes[index].time_dim in value.dims
            and index in ancestors([value], blockers=blockers)
        ):
            gp_sources.add(value)
    legacy_inputs = sorted(
        f"{raw!r} ({getattr(value, 'dtype', None)})"
        for value, raw in _fitted_inputs(scm).items()
        if value in selected and getattr(value, "dtype", None) != "float64"
    )
    if legacy_inputs:
        raise ValueError(
            f"Selected fitted inputs {legacy_inputs} do not have canonical float64 graph dtype. "
            "Rebuild and refit the model, or save/reload it and verify that the reloaded fitted input "
            "graphs use float64 before optimizing."
        )
    dated_constants = _dated_constant_replacements(context, built, blockers)
    _check_temporal_dates(scm, terms, context, built)
    if history_length or (history is not None and history.sizes.get(Dim.DATE, 0) > 0):
        _check_history_inputs(
            scm, terms, context, built, templates, dated_constants, gp_sources, varying
        )
    else:
        inputs = _fitted_inputs(scm)
        inputs.update(_input_provenance(context, templates))
        _check_history_dates(
            scm,
            terms,
            context,
            built,
            inputs,
            templates,
            dated_constants,
            gp_sources,
            history=False,
        )
    fixed_replacements = dict(dated_constants)
    fixed_replacements.update(
        {
            index: as_xtensor(gp_index(term, combined).copy(deep=True))
            for index, term in indexes.items()
            if index in selected
        }
    )
    if fixed_replacements:
        # Rebind before posterior graph rewrites can fold or replace a recorded leaf.
        # Keep actual posterior identities so extraction can cut their owned graphs.
        outputs_to_rebind = list(built.values())
        fixed_replacements.update({value: value for value in blockers})
        memo = clone_get_equiv(
            list(truncated_graph_inputs(outputs_to_rebind, fixed_replacements)),
            outputs_to_rebind,
            copy_inputs=False,
            copy_orphans=False,
            memo=fixed_replacements,
            strict=False,
        )
        built = {
            name: cast(XTensorVariable, memo[value]) for name, value in built.items()
        }
        # Shape proofs must follow the Fourier output that actually survives rebinding.
        for _, term in context._fourier_terms.values():
            key = id(term)
            value = context.variables.get(key)
            if isinstance(value, XTensorVariable) and value in memo:
                context.variables[key] = memo[value]
        gp_sources = {memo[value] for value in gp_sources if value in memo}
    built, samples = _condition_outputs(scm, built, combined, context, gp_sources)
    # Fixed predictors are constants over the entire bound window. Only varying
    # variables go through the evaluator's per-plan prefix and suffix handling.
    bound_inputs = {
        name: container
        if name in varying
        else as_xtensor(combined[name].copy(deep=True))
        for name, container in containers.items()
    }
    replacements: dict[Variable, Variable] = {
        original: bound_inputs[raw]
        for original, raw in _fitted_inputs(scm).items()
        if raw in bound_inputs
    }
    replacements.update(
        {
            original: bound_inputs[raw]
            for original, raw in _input_provenance(context, templates).items()
        }
    )
    for dim, length in fitted.model.dim_lengths.items():
        if dim in combined.dims:
            replacements[length] = pt.as_tensor_variable(np.int64(combined.sizes[dim]))
    graph_nodes = set(ancestors(list(built.values())))
    for fourier, _ in fitted._fourier_terms.values():
        name = f"_{fourier.prefix}_dayofperiod"
        original = fitted.model[name]
        if original in graph_nodes:
            if Dim.DATE not in combined.dims:
                raise ValueError(
                    "Selected Fourier terms require scenario date coordinates."
                )
            days = fourier._get_days_in_period(_dates(combined.coords[Dim.DATE].values))
            replacements[original] = as_xtensor(days.to_numpy(), dims=(Dim.DATE,))
    values = clone_replace(
        list(built.values()), replace=replacements, rebuild_strict=False
    )
    outputs = dict(zip(built, cast(list[XTensorVariable], values), strict=True))
    if history_length:
        outputs = {
            name: output.isel(date=slice(history_length, None))
            if Dim.DATE in output.dims
            else output
            for name, output in outputs.items()
        }
    if rvs_in_graph(list(outputs.values())):
        raise ValueError(
            "Selected outputs still contain stochastic variables after posterior conditioning."
        )
    allowed = {containers[name] for name in varying}
    unresolved = {
        node.name
        for node in ancestors(list(outputs.values()))
        if isinstance(node, SharedVariable) and node not in allowed
    }
    if unresolved:
        raise ValueError(
            f"Selected terms contain unresolved shared inputs {sorted(unresolved, key=str)}; "
            "declare their raw data dependencies through Data or ModelTerm.data_vars."
        )
    coords = {
        dim: scenario.get_index(dim)
        if dim in scenario.dims
        else pd.Index(labels, name=dim, tupleize_cols=False)
        for dim, labels in model.coords.items()
        if labels is not None
    }
    if samples is not None:
        if "sample" in coords and not coords["sample"].equals(samples):
            raise ValueError(
                "Selected term sample labels must match the fitted joint posterior sample labels."
            )
        coords["sample"] = samples
    output_coords = dict(coords)
    if Dim.DATE in output_scenario.dims:
        output_coords[Dim.DATE] = output_scenario.get_index(Dim.DATE)
    dimensions = {dim for output in outputs.values() for dim in output.dims}
    if missing := dimensions.difference(output_coords):
        raise ValueError(
            f"Selected outputs require labeled coordinates for dimensions {sorted(missing)}."
        )
    # xarray promotes a variable with a dimension's name into a coordinate,
    # silently discarding the original labels. MultiIndex levels count too.
    coordinates = set(dimensions)
    for dim in dimensions:
        if isinstance(index := output_coords[dim], pd.MultiIndex):
            coordinates.update(index.names)
    if collisions := coordinates.intersection(outputs):
        raise ValueError(
            f"Output names {sorted(collisions)} conflict with result coordinates. "
            "Choose distinct names for the selected terms."
        )
    return _BoundTerms(
        outputs,
        {name: value for name, value in containers.items() if name in varying},
        {name: value for name, value in templates.items() if name in varying},
        coords,
        output_coords,
        {name: value for name, value in fixed.items() if name in varying},
        {name: value for name, value in tail.items() if name in varying},
    )
