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

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._date_axis import (
    _date_axis_proof,
    _fixed_shape_proof,
)
from pymc_marketing.experimental.terms._dependencies import (
    Dependencies,
    _RegisteredInput,
)
from pymc_marketing.experimental.terms._history import _check_data_windows
from pymc_marketing.experimental.terms._interventions import Intervention
from pymc_marketing.experimental.terms._replay import frozen_names, gp_index, gp_indexes
from pymc_marketing.experimental.terms._scenario import active_data, callback_data
from pymc_marketing.experimental.terms._selection import (
    bind_producers,
    check_replayable,
    innovation_name,
)
from pymc_marketing.experimental.terms._temporal import check_cadence, fitted_cadence
from pymc_marketing.experimental.terms._terms import MediaTransform
from pymc_marketing.experimental.terms._windows import combine_windows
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
    Data,
    Dot,
    Parameter,
    Ref,
)
from pymc_marketing.terms._data import (
    _align_labels,
    _dates,
    validate_dataset,
)
from pymc_marketing.terms._graph import (
    Binding,
    BuildContext,
    Equation,
    _symbolic_children,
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
    result = context._registered_inputs.copy()
    for raw in declared:
        # A registered computation may share its name with a different
        # term's dataset column. Only its own callback can establish identity.
        if isinstance(context, SCMContext) and raw in context.data_registrations:
            continue
        if raw in model.named_vars and isinstance(model[raw], XTensorSharedVariable):
            result.setdefault(model[raw], raw)
    return result


def _fitted_inputs(scm: SCM) -> dict[Variable, str]:
    """Recover fitted raw input provenance, including shared-term data aliases."""
    return _input_provenance(cast(BuildContext, scm._context), scm.inputs)


def _posterior_leaves(fitted: BuildContext) -> set[Variable]:
    """Cut the fitted graph at free parameters and declared frozen deterministics."""
    return set(fitted.model.free_RVs) | set(
        frozen_variables(fitted.model, frozen_names(fitted)).values()
    )


class _SelectedTerms:
    """Discover actual fitted dependencies, stopping at posterior leaves and supplied values."""

    def __init__(
        self,
        scm: SCM,
        terms: Mapping[str, Any],
        condition: tuple[str, ...],
        interventions: Mapping[str, Intervention] | None = None,
    ) -> None:
        fitted = cast(SCMContext, scm._context)
        self.terms = terms
        self.admitted = tuple(
            walk(terms, stop=lambda node: id(node) in fitted.variables)
        )
        self.references: dict[int, Variable] = {}
        roots: list[Variable] = []
        fresh: list[Any] = []
        for node in self.admitted:
            if id(node) in fitted.variables:
                value = fitted.variables[id(node)]
            elif isinstance(node, Ref):
                if node.name in fitted.model.named_vars:
                    value = fitted.model[node.name]
                else:
                    # An equation in a marginalized likelihood has a value but
                    # no separately registered random variable.
                    target = fitted.dependencies.target(node)
                    if (
                        not isinstance(target, Equation)
                        or id(target) not in fitted.variables
                    ):
                        raise ValueError(
                            f"Ref({node.name!r}) must reference a variable in the fitted model."
                        )
                    value = fitted.variables[id(target)]
                self.references[id(node)] = node._validate_variable(value)
            elif isinstance(node, Equation):
                raise ValueError(
                    "Selected terms must not contain a foreign stochastic Equation."
                )
            else:
                fresh.append(node)
                continue
            if isinstance(value, Variable):
                roots.append(value)

        self.blockers = _posterior_leaves(fitted) | set(fitted.model.observed_RVs)
        equations = {
            fitted.variables[key]: binding
            for key, binding in scm._bindings.items()
            if key in fitted.variables
        }
        self.blockers.update(equations)
        self.nodes = set(ancestors(roots, blockers=self.blockers))
        # A registered container can hide a deterministic computation
        # behind an eager conversion. Resolve those edges before cuts.
        indexes = gp_indexes(fitted)
        self.registered: dict[Variable, _RegisteredInput] = {}
        for value in fitted.registration_order():
            if value not in self.nodes or value in indexes:
                continue
            name = str(value.name)
            owner = fitted.data_registrations.get(name)
            if owner is None or type(owner) is Dot:
                continue
            if not self.registered:
                self.dependencies = scm._dependencies()
                bind_producers(fitted, self.dependencies)
            target = self.dependencies.target(Ref(name))
            if isinstance(target, _RegisteredInput):
                self.registered[value] = target
        registrations: tuple[Any, ...] = ()
        if self.registered:
            registrations = tuple(self.dependencies.input_nodes(self.registered))
            self.nodes.update(
                self.dependencies.registration_ancestry(registrations, self.blockers)
            )
        self.held: dict[Variable, Binding] = {
            value: binding
            for value, binding in equations.items()
            if value in self.nodes and binding.name in condition
        }
        self.assigned = {
            value: interventions[binding.name]
            for value, binding in equations.items()
            if value in self.nodes and interventions and binding.name in interventions
        }
        supplied = self.held.keys() | self.assigned.keys()
        # A non-date latent remains a stochastic equation, even if its fitted
        # draw is a free RV. Do not silently score it at the training realization.
        if unheld := self.nodes.intersection(equations).difference(supplied):
            names = sorted(equations[value].name for value in unheld)
            raise ValueError(
                f"Selected terms must be deterministic, not stochastic Equation outputs {names}. "
                "Hold observed equations or supply explicit interventions in a Scenario."
            )
        # A raw or offset draw referenced directly bypasses the deterministic
        # wrapper. Replacing the result does not supply its underlying noise.
        for value in self.nodes.intersection(self.blockers):
            owner = fitted.producers.get(str(value.name))
            if isinstance(owner, Equation):
                binding = fitted.binding(owner)
                if value.name != binding.name and value.name == innovation_name(
                    owner, binding
                ):
                    raise ValueError(
                        f"Selected terms must be deterministic, not the stochastic innovation {value.name!r}."
                    )
        check_replayable(fresh)
        # Replaying a data registration never invokes its producer's
        # create_variable or needs sampler state for its other outputs.
        bound = supplied.union(fitted.model.data_vars)
        check_replayable(
            node
            for node in walk(scm.equations)
            if fitted.variables.get(id(node)) in self.nodes
            and fitted.variables.get(id(node)) not in bound
        )
        check_replayable(
            owner
            for name, owner in fitted.producers.items()
            if fitted.model[name] in self.nodes and fitted.model[name] not in bound
        )
        self.required = set(_inspection._input_names(fresh))
        self.required.update(_inspection._input_names(registrations))
        self.required.update(
            raw
            for variable, raw in _fitted_inputs(scm).items()
            if variable in self.nodes
        )
        self.indexes = {
            index: term for index, term in indexes.items() if index in self.nodes
        }
        self.clocks = {term.var_name for term in self.indexes.values()}
        self.observations = {
            cast(str, binding.observed) for binding in self.held.values()
        }
        # Classify holds only once all registered aliases are resolved.
        # Reading the raw observation still excludes it from the plan.
        self.observations.update(
            binding.observed
            for binding in scm._bindings.values()
            if binding.name in condition
            and binding.observed is not None
            and binding.observed in self.required
        )
        for assignment in (interventions or {}).values():
            assignment.check_inputs(self.required | self.clocks)


def _bind_registration(
    context: SCMContext,
    original: Variable,
    value: Any,
    combined: xr.Dataset,
    names: tuple[str, ...],
    varying: set[str],
    replacements: dict[Variable, Variable],
) -> None:
    """Freeze an eager registration, or validate substitution by a raw decision."""
    if decisions := varying.intersection(names):
        raw = context._registered_inputs.get(original)
        # A renamed container in a multi-input callback may combine inputs,
        # even when its values happen to equal one column on this window.
        if (
            raw is None
            or decisions != {raw}
            or (raw != original.name and names != (raw,))
            or not isinstance(value, XTensorSharedVariable)
            or value.dtype != "float64"
            or value.dims != combined[raw].dims
            or not np.array_equal(value.get_value(borrow=True), combined[raw].values)
            or (
                original is not value
                and (
                    not isinstance(original, XTensorSharedVariable)
                    or original.dims != context.ds[raw].dims
                    or not np.array_equal(
                        original.get_value(borrow=True), context.ds[raw].values
                    )
                )
            )
        ):
            raise ValueError(
                f"Registered data {original.name!r} must be a raw alias to vary its inputs. "
                "Use vary=() for fixed data or apply the transformation symbolically."
            )
        return
    array = value.get_value(borrow=True)
    replacements[original] = (
        as_xtensor(array, dims=value.dims)
        if isinstance(original, XTensorVariable)
        else pt.constant(array)
    )


def _registered_replacements(
    fitted: SCMContext,
    selection: _SelectedTerms,
    context: SCMContext,
    cuts: Mapping[Variable, Variable],
    varying: set[str],
) -> dict[Variable, Variable]:
    """Replay fitted inputs before running any fresh preprocessing callbacks."""
    if not selection.registered:
        return {}
    replacements: dict[Variable, Variable] = {}
    combined = context.ds
    coords = {dim: combined.coords[dim].values for dim in combined.dims}
    with pm.Model(model=None, coords=coords):
        replay = SCMContext(
            callback_data(combined, fitted.ds),
            selection.dependencies,
            bindings=fitted._bindings,
            prediction=True,
            history_length=context.history_length,
        )
        for key in fitted.equations:
            if (source := fitted.variables.get(key)) in cuts:
                replay.variables[key] = cuts[source]
        active = set()
        for original, target in selection.registered.items():
            value = replay.build(target)
            active.add(value)
            context.registration_values[original] = target, value
            names = _inspection._input_names(
                selection.dependencies.input_nodes((original,))
            )
            _bind_registration(
                fitted, original, value, combined, names, varying, replacements
            )
        if context.history_length:
            _check_data_windows(replay, active)
    return replacements


def _scenario_data(
    scm: SCM, selected: _SelectedTerms, data: xr.Dataset, clocks: set[str]
) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
    """Align inputs, retaining fitted dimension and nondate label order."""
    if not isinstance(data, xr.Dataset):
        raise TypeError("Scenario data must be an xarray.Dataset.")
    required = selected.required
    # Match Data and prediction: a fixed predictor can be an auxiliary
    # coordinate. active_data promotes it after fitted label alignment.
    if missing := required.difference(data.variables):
        raise ValueError(f"Required scenario data are missing: {sorted(missing)}.")
    if missing_clocks := clocks.difference(data.variables):
        raise ValueError(
            f"Selected fitted GPs require fixed time references {sorted(missing_clocks)}. "
            "Supply their values in scenario data; dates alone do not supply a separate clock."
        )
    data = scm._prediction_data(
        data,
        required,
        time_references=clocks,
        observations=tuple(selected.observations),
    )
    scm._validate_observations(data, selected.held.values())
    data = active_data(data, required | selected.observations, clocks)
    templates = {name: data[name] for name in sorted(required)}
    if any("sample" in value.dims for value in templates.values()):
        raise ValueError("Input dimension 'sample' is reserved for posterior draws.")
    return data, templates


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
    selection: _SelectedTerms,
    context: SCMContext,
    built: Mapping[str, XTensorVariable],
    inputs: Mapping[Variable, str],
    templates: Mapping[str, xr.DataArray],
    dated_constants: Mapping[Variable, Variable],
    gp_sources: set[Variable],
    steps: list[tuple[Any, Variable]],
    *,
    history: bool = True,
) -> None:
    """Prove ordered combined axes, retaining stricter measured-history semantics."""
    fitted = cast(BuildContext, scm._context)

    def dimensions(value: Variable) -> tuple[str, ...]:
        if isinstance(value, XTensorVariable):
            return value.dims
        # Plain tensors carry their axis names only in the registering model.
        # A fresh expression can reuse a fitted name for a different container.
        owner = (
            context.model
            if context.model.named_vars.get(value.name) is value
            else fitted.model
        )
        return owner.named_vars_to_dims.get(value.name, ())

    leaves = _posterior_leaves(fitted)
    blockers = selection.blockers
    sources = {
        value
        for value, raw in inputs.items()
        if raw in templates and Dim.DATE in templates[raw].dims
    }
    sources.update(
        value
        for value in leaves
        | gp_sources
        | blockers
        | dated_constants.keys()
        | selection.registered.keys()
        if Dim.DATE in dimensions(value)
    )
    fourier_outputs = {
        value
        for _, term in context._fourier_terms.values()
        if isinstance(value := context.variables.get(id(term)), XTensorVariable)
    }
    sources.update(fourier_outputs)
    if history:
        # A report can generate rows from the model calendar without any
        # dated inputs. Fixed tensor shape metadata is handled separately.
        sources.update(
            model.dim_lengths[Dim.DATE]
            for model in (fitted.model, context.model)
            if Dim.DATE in model.dim_lengths
        )
    adstock_inputs: dict[Variable, Variable] = {}
    temporal_parents: list[XTensorVariable] = []
    for node, value in steps:
        if not isinstance(node, MediaTransform):
            # A declared temporal primitive owns its internal shifts and padding.
            # Check its inputs, not siblings or its downstream calculations.
            sources.add(value)
            upstream = set(ancestors([value], blockers=blockers))
            temporal_parents.extend(
                parent
                for dep in _symbolic_children(node)
                if isinstance(parent := context.operand(node, dep), XTensorVariable)
                and parent in upstream
            )
            continue
        if type(node.transformation) not in (
            BinomialAdstock,
            DelayedAdstock,
            GeometricAdstock,
            WeibullCDFAdstock,
            WeibullPDFAdstock,
        ):
            continue
        media = context.variables.get(id(node.media), node.media)
        if isinstance(media, XTensorVariable):
            # Built-in adstock retains the input's date axis after its internal padding/convolution.
            adstock_inputs[value] = media
        elif isinstance(media, xr.DataArray) and Dim.DATE in media.dims:
            # Literal dated media have already passed immutable constant-label validation.
            sources.add(value)

    depends_on_dates, preserves_dates = _date_axis_proof(
        sources,
        blockers,
        set(inputs) | blockers | fourier_outputs | gp_sources,
        context.ds.sizes.get(Dim.DATE, 0),
        temporal_inputs=adstock_inputs,
        registered_axes={
            value: dims.index(Dim.DATE)
            for value in sources
            if not isinstance(value, XTensorVariable)
            and Dim.DATE in (dims := dimensions(value))
        },
        history=history,
    )

    if any(
        depends_on_dates(parent) and not preserves_dates(parent)
        for parent in temporal_parents
    ):
        raise ValueError(
            "A temporal input reduces or reorders the date axis before the window can be scored."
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
    selection: _SelectedTerms,
    context: SCMContext,
    selected: set[Variable],
) -> list[tuple[Any, Variable]]:
    """Check cadence and return the actual steps used by these expressions."""
    fitted = cast(SCMContext, scm._context)
    producers = {
        id(owner)
        for name, owner in fitted.producers.items()
        if fitted.model[name] in selected
    }
    steps: list[tuple[Any, Variable]] = []
    for node in walk([selection.terms, scm.equations]):
        value = context.variables.get(id(node))
        if not isinstance(value, Variable) or (
            value not in selected and id(node) not in producers
        ):
            continue
        origin = fitted if id(node) in fitted.variables else context
        sources = origin.temporal_sources(node)
        # Index bounds can depend on the date extent. A shift that
        # was causal at fit need not remain so on the scoring window.
        length = context.ds.sizes.get(Dim.DATE)
        current = (
            origin.temporal_sources(node, length=length)
            if sources and length != origin.ds.sizes.get(Dim.DATE)
            else sources
        )
        for source, ordered in sources.items():
            if source not in selected:
                continue
            if not ordered or not current.get(source, False):
                raise ValueError(
                    f"Cannot prove the original order of the date axis for {source.name!r}. "
                    "Return the temporal operation from its own term and keep other reports separate."
                )
            steps.append((node, source))
    if steps:
        check_cadence(fitted.ds, context.ds, fitted_cadence(fitted.ds))
    return steps


def _check_history_inputs(
    scm: SCM,
    selection: _SelectedTerms,
    context: SCMContext,
    built: Mapping[str, XTensorVariable],
    templates: Mapping[str, xr.DataArray],
    dated_constants: Mapping[Variable, Variable],
    gp_sources: set[Variable],
    varying: set[str],
    steps: list[tuple[Any, Variable]],
) -> None:
    """Validate full date provenance and immutable temporal history."""
    blockers = selection.blockers | gp_sources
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
        scm,
        selection,
        context,
        built,
        inputs,
        templates,
        dated_constants,
        gp_sources,
        steps,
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

    for node, value in steps:
        if not node.required_history:
            continue
        upstream_nodes = set(ancestors([value], blockers=value_blockers))
        if selection.registered:
            registrations = tuple(
                selection.dependencies.input_nodes(
                    item for item in selection.registered if item in upstream_nodes
                )
            )
            upstream_nodes.update(
                selection.dependencies.registration_ancestry(
                    registrations, value_blockers
                )
            )
        if context.data_registrations and context.registration_terms:
            registrations = tuple(
                context.dependencies.input_nodes(
                    item for item in context.model.data_vars if item in upstream_nodes
                )
            )
            upstream_nodes.update(
                context.dependencies.registration_ancestry(
                    registrations, value_blockers, origin=cast(SCMContext, scm._context)
                )
            )
        for parent, assignment in selection.assigned.items():
            binding = assignment.binding
            if Dim.DATE not in binding.dims and (
                parent in upstream_nodes
                or dated_constants.get(parent) in upstream_nodes
            ):
                raise ValueError(
                    f"Static intervention on {binding.name!r} would change measured history."
                )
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
        original: as_xtensor(context._input_array(raw))
        for original, raw in inputs.items()
        if original in shape_nodes and raw in context.ds.variables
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
        containers: dict[str, XTensorVariable],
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

    def select_output(self, name: str) -> _BoundTerms:
        """Share the bound plan and draws, but lower only the requested expression."""
        return _BoundTerms(
            {name: self.outputs[name]},
            self.containers,
            self.templates,
            self.coords,
            self.output_coords,
            self._history,
            self._carryover,
        )

    def __call__(self, u: Mapping[str, XTensorVariable]) -> dict[str, XTensorVariable]:
        """Expose full-window expressions to the optimizer's date-axis proof."""
        outputs = self._substitute(u)
        self._full_date_sources.update(
            value for value in outputs.values() if Dim.DATE in value.dims
        )
        return outputs

    def _substitute(
        self, u: Mapping[str, XTensorVariable]
    ) -> dict[str, XTensorVariable]:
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
        return {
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

    def check_inputs(self, plan: xr.Dataset | Mapping[str, xr.DataArray]) -> None:
        """Require exactly the varying inputs, independently of their batch layout."""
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

    def plan_array(
        self, name: str, value: xr.DataArray, batch_dim: str | None = None
    ) -> np.ndarray:
        """Align one shared input or one bounded chunk, preserving scenario order."""
        template = self.templates[name]
        if not isinstance(value, xr.DataArray):
            raise TypeError(f"Plan input {name!r} must be a labeled xarray.DataArray.")
        dims = template.dims if batch_dim is None else (batch_dim, *template.dims)
        if set(value.dims) != set(dims) or value.ndim != len(dims):
            raise ValueError(
                f"Input {name!r} must have dimensions {dims}, got {value.dims}."
            )
        for dim in value.dims:
            if dim not in value.coords or value.coords[dim].dims != (dim,):
                raise ValueError(
                    f"Plan input {name!r} dimension {dim!r} must label its own dimension."
                )
        value = _align_labels(value, template, dims=template.dims).transpose(*dims)
        if batch_dim is None:
            value = validate_dataset(value.to_dataset(name=name))[name]
        return BuildContext._canonical_input(value, name).values

    def validate_plan(
        self, plan: xr.Dataset | Mapping[str, xr.DataArray]
    ) -> dict[str, np.ndarray]:
        """Require exactly the decided inputs and labels, returning canonical numeric arrays."""
        self.check_inputs(plan)
        return {name: self.plan_array(name, plan[name]) for name in self.templates}

    def numeric_graph(
        self,
    ) -> tuple[dict[str, pt.TensorVariable], dict[str, pt.TensorVariable]]:
        """Lower the conditioned expressions, including all fixed window rows."""
        tensors = {
            name: pt.tensor(name=name, dtype="float64", shape=template.shape)
            for name, template in self.templates.items()
        }
        values = self._substitute(
            {
                name: as_xtensor(tensors[name], dims=template.dims)
                for name, template in self.templates.items()
            }
        )
        outputs = rewrite_graph(
            [value.values for value in values.values()], include=_LOWER
        )
        return tensors, dict(zip(values, outputs, strict=True))

    def compile(self) -> None:
        """Compile numeric evaluation once without evaluating any placeholder plan."""
        if self._numeric is not None:
            return
        tensors, outputs = self.numeric_graph()
        self._numeric = pytensor.function(
            list(tensors.values()), list(outputs.values()), on_unused_input="ignore"
        )

    def dataset(
        self,
        values: Mapping[str, np.ndarray],
        *,
        batch: tuple[str, pd.Index] | None = None,
    ) -> xr.Dataset:
        """Restore named dimensions and the original joint draw coordinates."""
        coords = {
            dim: self.output_coords[dim]
            for output in self.outputs.values()
            for dim in output.dims
        }
        leading: tuple[str, ...] = ()
        if batch is not None:
            dim, index = batch
            coords[dim] = index
            leading = (dim,)
        return xr.Dataset(
            {
                name: ((*leading, *output.dims), values[name])
                for name, output in self.outputs.items()
            },
            coords=_coordinates(coords),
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
        return self.dataset(dict(zip(self.outputs, numeric, strict=True)))


def _bind_terms(
    scm: SCM,
    selection: _SelectedTerms,
    data: xr.Dataset,
    history: xr.Dataset | None = None,
    continuation: int | xr.Dataset | None = None,
    *,
    varying: set[str],
    project: bool,
) -> _BoundTerms:
    """Reuse fitted term provenance, freeze the joint posterior, and bind only selected inputs."""
    fitted = cast(SCMContext, scm._context)
    admitted = selection.admitted
    blockers = selection.blockers
    terms = selection.terms
    indexes, clocks = selection.indexes, selection.clocks
    if shared := varying.intersection(clocks):
        raise ValueError(
            f"GP time references {sorted(shared)} also appear as ordinary inputs. "
            "Keep the GP index fixed by excluding these names from vary."
        )
    scenario, templates = _scenario_data(scm, selection, data, clocks)
    if labels := varying.intersection(scenario.dims):
        raise ValueError(
            f"Dimension coordinates {sorted(labels)} cannot vary. "
            "Keep them fixed or use a separate data variable for the decision."
        )
    combined, history_length = combine_windows(
        fitted.ds,
        scenario,
        history=history,
        continuation=continuation,
        clocks=clocks,
        observations=selection.observations,
        measured=set(),
        predictors=selection.required,
        project=project,
    )
    output_scenario = (
        combined.isel(date=slice(history_length, None)) if history_length else combined
    )
    fixed = {}
    tail = {}
    if history_length or output_scenario.sizes.get(Dim.DATE) != scenario.sizes.get(
        Dim.DATE
    ):
        end = history_length + scenario.sizes[Dim.DATE]
        for name in varying:
            if Dim.DATE not in templates[name].dims:
                continue
            # Callbacks see the supplied dtype. The evaluator's fixed rows
            # must match its floating decision tensor, including wide floats.
            if history_length:
                prefix = combined[name].isel(date=slice(0, history_length))
                fixed[name] = as_xtensor(BuildContext._canonical_input(prefix, name))
            if end < combined.sizes[Dim.DATE]:
                suffix = combined[name].isel(date=slice(end, None))
                tail[name] = as_xtensor(BuildContext._canonical_input(suffix, name))
    for node in admitted:
        if isinstance(node, (Parameter, Dot)) and id(node) not in fitted.variables:
            raise ValueError(
                "Selected terms contain a stochastic parameter not bound to this fitted model; "
                "use its actual fitted parameter objects, not new parameters with matching names."
            )
    cuts: dict[Variable, Variable] = {}
    for value, binding in selection.held.items():
        observation = combined[cast(str, binding.observed)].transpose(*binding.dims)
        cuts[value] = as_xtensor(observation.copy(deep=True))
    for value, assignment in selection.assigned.items():
        cuts[value] = as_xtensor(assignment.align(combined, history_length))
    with pm.Model(
        model=None,
        coords={
            dim: coord.values
            for dim, coord in combined.coords.items()
            if dim in combined.dims
        },
    ) as model:
        context = SCMContext(
            callback_data(combined, data),
            Dependencies((), {}),
            bindings=scm._bindings,
            prediction=True,
            history_length=history_length,
            trace_registrations=True,
            allow_constant_date_subset=True,
        )
        # Reuse the fitted deterministic graph and its actual random-variable identities.
        context.variables.update(fitted.variables)
        context.variables.update(selection.references)
        context._labeled_constants.update(fitted._labeled_constants)
        context._suggested_names.update(fitted._suggested_names)
        context._fourier_terms.update(fitted._fourier_terms)
        context._names.update(fitted._names)
        registered = _registered_replacements(fitted, selection, context, cuts, varying)
        if history_length and context.registration_values:
            # Both split checks can enter an imported registration, whose
            # retained symbols belong to the fitted callback, not the fresh one.
            context.registration_symbols.update(fitted.registration_symbols)
            context.registration_terms.update(fitted.registration_terms)

        @cache
        def temporal_outputs() -> set[Variable]:
            return {
                source
                for node in walk(scm.equations)
                for source in fitted.temporal_sources(node)
            }

        @cache
        def bind_registration_value(key: int, original: Variable) -> Variable:
            if original not in cuts and original not in fitted.model.deterministics:
                return original
            if (owner := fitted.producers.get(str(original.name))) is not None:
                # Record the boundary before substituting the supplied value.
                # Even an eagerly evaluated intervention must not rewrite a
                # measured prefix through a downstream registration.
                context.registration_terms.setdefault(key, {})[original] = owner
            if original in cuts:
                return cuts[original]
            # A fresh callback can read a deterministic eagerly, before the
            # usual output substitution pass. Rebind only its input closure.
            leaves = set(ancestors([original], blockers=blockers))
            # Temporal expressions must remain symbolic. Keep their exact
            # identity for the order and history proofs; registration_ancestry
            # rejects any attempt to materialize them as new input data.
            if Dim.DATE in combined.dims and not temporal_outputs().isdisjoint(leaves):
                return original
            inputs: dict[Variable, Variable] = {
                node: cuts.get(node, node) for node in blockers if node in leaves
            }
            for dim, length in fitted.model.dim_lengths.items():
                if length in leaves and dim in combined.sizes:
                    inputs[length] = pt.constant(np.int64(combined.sizes[dim]))
            for node, (_, replayed) in context.registration_values.items():
                if node in leaves:
                    inputs[node] = replayed
            for node, raw in _fitted_inputs(scm).items():
                if node in leaves and node not in inputs and raw in combined:
                    # Restore just the raw leaves for a retained expression,
                    # not a fitted graph that would reopen equation cuts.
                    inputs[node] = as_xtensor(
                        BuildContext._canonical_input(combined[raw], raw)
                    )
                    context._registered_inputs[inputs[node]] = raw
                    registered[inputs[node]] = node
            if not inputs:
                return original
            return clone_get_equiv(
                list(truncated_graph_inputs([original], inputs)),
                [original],
                copy_inputs=False,
                copy_orphans=False,
                memo=inputs,
                strict=False,
            )[original]

        context.bind_registration_value = bind_registration_value
        # A fresh callback must see the scenario, not a pre-registered
        # placeholder or an eager read of the training Data container.
        for node in admitted:
            if not isinstance(node, (Data, Ref)):
                continue
            raw = node.var_name if isinstance(node, Data) else node.name
            owner = fitted.data_registrations.get(raw)
            if type(owner) is Dot or (owner is None and raw in fitted.data_variables):
                context.variables.pop(id(node), None)
                if isinstance(node, Ref):
                    context.dependencies.register_raw(raw)
        built = {name: as_xtensor(context.build(term)) for name, term in terms.items()}
        context.bind_registration_value = None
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
    for original, (_, replayed) in context.registration_values.items():
        if replayed in selected:
            # A callback may keep the symbolic container rather than
            # converting it to an array. Bind both identities to one plan.
            registered[replayed] = registered.get(original, original)
            if (source_name := fitted._registered_inputs.get(original)) is not None:
                context._registered_inputs[replayed] = source_name
    if context.data_registrations:
        if history_length or context.registration_terms:
            context.dependencies = scm._dependencies()
            bind_producers(fitted, context.dependencies)
        context.dependencies.register_inputs(context)
        for name in context.data_registrations:
            value = model[name]
            if value not in selected:
                continue
            nodes = tuple(context.dependencies.input_nodes((value,)))
            context.dependencies.registration_ancestry(nodes, blockers, origin=fitted)
            names = _inspection._input_names(nodes)
            _bind_registration(
                context, value, value, combined, names, varying, registered
            )
        if history_length:
            _check_data_windows(context, selected, cuts, fitted_data=fitted.ds)
    # Fixed registered values retain the callback's dtype. Only raw
    # substitutions require a compatible canonical graph input.
    legacy_inputs = sorted(
        f"{raw!r} ({getattr(value, 'dtype', None)})"
        for value, raw in _fitted_inputs(scm).items()
        if value in selected
        and value not in registered
        and getattr(value, "dtype", None) != "float64"
    )
    if legacy_inputs:
        raise ValueError(
            f"Selected fitted inputs {legacy_inputs} do not have canonical float64 graph dtype. "
            "Rebuild and refit the model, or save/reload it and verify that the reloaded fitted input "
            "graphs use float64 before optimizing."
        )
    dated_constants = _dated_constant_replacements(context, built, blockers)
    dated_constants.update(cuts)
    # A fresh registration can retain the already-aligned observation
    # directly rather than the fitted equation it replaces.
    dated_constants.update({cut: cut for cut in cuts.values() if cut in selected})
    dated_constants.update(registered)
    steps = _check_temporal_dates(scm, selection, context, selected)
    if history_length:
        _check_history_inputs(
            scm,
            selection,
            context,
            built,
            templates,
            dated_constants,
            gp_sources,
            varying,
            steps,
        )
    else:
        inputs = _fitted_inputs(scm)
        inputs.update(_input_provenance(context, templates))
        _check_history_dates(
            scm,
            selection,
            context,
            built,
            inputs,
            templates,
            dated_constants,
            gp_sources,
            steps,
            history=False,
        )
    fixed_replacements = dated_constants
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
        for value in blockers:
            fixed_replacements.setdefault(value, value)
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
        name: ptx.xtensor(name, dtype="float64", dims=template.dims)
        if name in varying
        else as_xtensor(BuildContext._canonical_input(combined[name], name, copy=True))
        for name, template in templates.items()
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
    unresolved = {
        node.name
        for node in ancestors(list(outputs.values()))
        if isinstance(node, SharedVariable)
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
        {name: value for name, value in bound_inputs.items() if name in varying},
        {name: value for name, value in templates.items() if name in varying},
        coords,
        output_coords,
        fixed,
        tail,
    )
