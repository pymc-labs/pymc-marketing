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
"""Protect measured prefixes and the report window of a selected forecast."""

from __future__ import annotations

from collections.abc import Collection
from itertools import chain
from typing import Any, cast

import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Variable
from pytensor.graph.traversal import ancestors
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._date_axis import _date_axis_proof
from pymc_marketing.experimental.terms._dependencies import _RegisteredInput
from pymc_marketing.experimental.terms._scenario import (
    Scenario,
    active_data,
    callback_data,
    input_role_changed,
)
from pymc_marketing.experimental.terms._selection import Selection
from pymc_marketing.experimental.terms._temporal import check_cadence, fitted_cadence
from pymc_marketing.experimental.terms._windows import combine_windows
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import Data, Dot, Equation, Ref
from pymc_marketing.terms._graph import GraphTerm
from pymc_marketing.terms._media import MediaTransform
from pymc_marketing.terms.gp import GPDataTerm


def _lag_inputs(
    fitted: SCMContext, selection: Selection, temporal: list[tuple[Any, Variable]]
) -> tuple[set[str], set[str], list[Equation]]:
    """Trace upstream values, opaque input roles and measured equation boundaries."""
    lagged = [(node, source) for node, source in temporal if node.required_history]
    if not lagged:
        return set(), set(), []
    # A measured equation contributes observations, not the new upstream
    # mechanism. A custom builder may use other inputs *after* publishing a lag.
    blocked = selection.cut_points(fitted)
    blocked.update(fitted.model.free_RVs)
    blocked.update(fitted.variables[key] for key in selection.bindings)
    active = set(ancestors((source for _, source in lagged), blockers=blocked))
    # Eager registrations can read earlier containers via get_value().
    # Their dependencies are not edges of the fitted PyTensor graph.
    registered = tuple(
        selection.dependencies.input_nodes(
            fitted.model[name]
            for name in fitted.data_registrations
            if fitted.model[name] in active
        )
    )
    active.update(selection.dependencies.registration_ancestry(registered, blocked))
    equations = [
        node
        for node in selection.nodes
        if isinstance(node, Equation) and fitted.variables[id(node)] in active
    ]
    # The symbolic graph identifies upstream *values*. A callback can
    # additionally use an input's role without reading its tensor. Check
    # the declarations of reached publishers, including the lag itself,
    # without freezing a numerical adjustment used only after the lag.
    publishers = {
        id(owner)
        for value in fitted.model.deterministics
        if value in active
        and (owner := fitted.producers.get(str(value.name))) is not None
    }
    parents = [
        node
        for node in selection.nodes
        if not selection.stopped(node)
        and (fitted.variables.get(id(node)) in active or id(node) in publishers)
    ]
    # Declared inputs of a pre-lag publisher can determine an eager
    # calibration with no tensor edge. Only the lag builder itself can
    # have a separate, post-lag return at this boundary.
    lag_owners = {id(node) for node, _ in lagged}
    names = set(
        _inspection._input_names(
            node
            for node in parents
            if id(node) not in lag_owners or fitted.variables.get(id(node)) in active
        )
    )
    roles = set(_inspection._input_names(parents))
    for node in parents:
        if isinstance(node, Equation):
            continue
        for child in selection.dependencies.children(node):
            if isinstance(child, Data):
                roles.add(child.var_name)
                # Builders can use dataset values directly.
                if id(child) not in fitted.variables and (
                    isinstance(node, GraphTerm) or id(node) not in lag_owners
                ):
                    names.add(child.var_name)
    names.update(name for name in fitted.data_variables if fitted.model[name] in active)
    names.update(_inspection._input_names(registered))
    return names, roles, equations


def _measured_history(
    fitted: SCMContext,
    selection: Selection,
    temporal: list[tuple[Any, Variable]],
    *,
    forecast: xr.Dataset | None = None,
) -> tuple[set[str], set[str]]:
    """Identify measured observations and splices, protecting any implicit prefix."""
    names, roles, equations = _lag_inputs(fitted, selection, temporal)
    measured: set[str] = set()
    splice: set[str] = set()
    for node in equations:
        binding = selection.bindings[id(node)]
        if Dim.DATE not in binding.dims:
            if id(node) in selection.assigned:
                raise ValueError(
                    f"Static intervention on {binding.name!r} would change measured history."
                )
            if binding.observed is not None:
                if id(node) not in selection.held:
                    raise ValueError(
                        f"Static equation {binding.name!r} cannot be regenerated inside measured history. "
                        "Hold it with condition_on."
                    )
                names.add(binding.observed)
            continue
        if selection.stopped(node):
            continue
        if binding.observed is None:
            raise ValueError(
                f"Observation-indexed latent equation {binding.name!r} cannot regenerate an unobserved history."
            )
        measured.add(binding.observed)
        splice.add(binding.name)
    if forecast is not None:
        _check_static_inputs(fitted.ds, forecast, names)
        roles.update(names)
        changed = sorted(
            name for name in roles if input_role_changed(fitted.ds, forecast, name)
        )
        if changed:
            raise ValueError(
                f"Input roles {changed} would change measured history. "
                "Preserve the fitted coordinate roles, indexes and coordinate dtypes, "
                "or use include_last_observations=False for an independent scenario."
            )
    return measured, splice


def _check_static_inputs(
    training: xr.Dataset, data: xr.Dataset, names: set[str]
) -> None:
    """Prevent a single new, undated value from rewriting every historical row."""
    changed = sorted(
        name
        for name in names
        if Dim.DATE not in data[name].dims
        and not data[name]
        .transpose(*training[name].dims)
        .variable.equals(training[name].variable)
    )
    if changed:
        raise ValueError(
            f"Static inputs {changed} would change measured history. "
            "Keep their fitted values or use include_last_observations=False for an independent scenario."
        )


def _temporal_nodes(
    fitted: SCMContext, selection: Selection
) -> list[tuple[Any, Variable]]:
    """Keep only time steps that contribute to a requested value."""
    sources = {
        id(node): values
        for node in selection.nodes
        if not selection.stopped(node) and (values := fitted.temporal_sources(node))
    }
    if not sources:
        return []
    if fitted.registration_terms:
        registered = selection.reached(
            fitted, (fitted.model[name] for name in fitted.data_registrations)
        )
        selection.dependencies.registration_ancestry(
            tuple(selection.dependencies.input_nodes(registered)),
            selection.cut_points(fitted) | set(fitted.model.free_RVs),
        )
    # A custom builder can publish a pointwise value before running a
    # temporal transformation. Building the latter does not require the
    # former to assume a cadence when it is reported on its own.
    active = selection.reached(fitted, chain.from_iterable(sources.values()))
    return [
        (node, source)
        for node in selection.nodes
        for source in sources.get(id(node), ())
        if source in active
    ]


def prediction_window(
    fitted: SCMContext, selection: Selection, data: xr.Dataset, include_history: bool
) -> tuple[xr.Dataset, int, set[str]]:
    """Check the selected cadence and prepend measured rows only for actual lookback."""
    temporal = _temporal_nodes(fitted, selection)
    if not temporal:
        return data, 0, set()
    training = fitted.ds
    frequency = fitted_cadence(training)
    check_cadence(training, data, frequency)
    count = (
        min(selection.required_history, training.sizes[Dim.DATE])
        if include_history
        else 0
    )
    if not count:
        return data, 0, set()
    expected = pd.date_range(
        training.get_index(Dim.DATE)[-1], periods=2, freq=frequency
    )[1]
    if data.get_index(Dim.DATE)[0] != expected:
        raise ValueError(
            "With temporal history, prediction dates must immediately follow training at the fitted cadence. "
            "Use include_last_observations=False for independent or in-sample scenarios."
        )
    measured, splice = _measured_history(fitted, selection, temporal, forecast=data)
    # Keep only values used by this forecast. Never read a generated observation
    # from the scenario; its historical values are used solely for downstream splices.
    held = {cast(str, binding.observed) for binding in selection.observations}
    clocks = set(selection.time_references)
    predictors = set(selection.inputs)
    dated = {
        name
        for name in predictors | held | clocks | measured
        if name != Dim.DATE and Dim.DATE in training[name].dims
    }
    # Reuse the explicit-window binder so a fitted integer prefix is never
    # padded with NaNs or rounded by a float-valued forecast (or vice versa).
    combined, count = combine_windows(
        training,
        active_data(data, predictors | held, clocks),
        history=active_data(training.isel(date=slice(-count, None)), dated, set()),
        continuation=None,
        clocks=clocks,
        observations=held,
        measured=measured,
        predictors=predictors,
        project=True,
    )
    return callback_data(combined, data), count, splice


def explicit_window(
    fitted: SCMContext,
    selection: Selection,
    scenario: Scenario,
    data: xr.Dataset,
) -> tuple[xr.Dataset, int, set[str]]:
    """Use only the supplied rows and splice measured equations upstream of a lag."""
    held = {cast(str, binding.observed) for binding in selection.observations}
    clocks = set(selection.time_references)
    base = active_data(data, set(selection.inputs) | held, clocks)
    measured: set[str] = set()
    splice: set[str] = set()
    temporal = _temporal_nodes(fitted, selection)
    if scenario._history is not None:
        measured, splice = _measured_history(fitted, selection, temporal)
    combined, count = combine_windows(
        fitted.ds,
        base,
        history=scenario._history,
        continuation=scenario._continuation,
        project=True,
        clocks=clocks,
        observations=held,
        measured=measured,
        predictors=set(selection.inputs),
    )
    if temporal:
        check_cadence(fitted.ds, combined, fitted_cadence(fitted.ds))
    return combined, count, splice


def _check_data_windows(
    context: SCMContext,
    active: Collection[Variable],
    cuts: dict[Variable, Variable] | None = None,
    *,
    fitted_data: xr.Dataset | None = None,
) -> None:
    """Check that opaque, eager registrations do not mix the two windows."""
    # Unlike a symbolic transformation, preprocessing inside register_data
    # has no inspectable graph. A date label alone cannot rule out centering
    # over the entire input window. Dot registers the raw array unchanged.
    selected = [
        cast(SharedVariable, value)
        for value in context.registration_order()
        if value in active
        and (owner := context.data_registrations.get(str(value.name))) is not None
        and type(owner) is not Dot
    ]
    if not selected:
        return
    imported: tuple[_RegisteredInput, ...] = ()
    if fitted_data is not None and context.registration_values:
        # A fresh consumer may borrow only the last output of a chain.
        # Its fitted producers need their own view on both window halves.
        # Keep the actual imported objects: the fresh dependency index has
        # distinct proxies for the same fitted names.
        roots = tuple(target for target, _ in context.registration_values.values())
        imported = tuple(
            node
            for node in context.dependencies.walk(
                roots, stop=lambda node: isinstance(node, Equation)
            )
            if isinstance(node, _RegisteredInput)
        )
    # Check the report and the measured prefix independently: the latter
    # can feed a lag and must not incorporate future values either.
    split = context.history_length
    for window in (slice(split, None), slice(None, split)):
        data = context.ds.isel(date=window)
        with pm.Model(
            model=None, coords={dim: data.coords[dim].values for dim in data.dims}
        ) as model:
            replay = SCMContext(
                data, context.dependencies, bindings=context._bindings, prediction=True
            )
            # A callback may retain an equation for create_variable.
            # Do not reopen an upstream mechanism that was held or replaced.
            for key in context._bindings:
                if (effective := context.variables.get(key)) is not None:
                    if cuts:
                        effective = cuts.get(effective, effective)
                    replay.variables[key] = (
                        effective.isel(date=window)
                        if Dim.DATE in getattr(effective, "dims", ())
                        else effective
                    )
            if fitted_data is not None:
                for registration in imported:
                    replay._registration_datasets[id(registration)] = callback_data(
                        replay._registration_dataset(registration), fitted_data
                    )
            for value in selected:
                name = str(value.name)
                registered = replay.build(context.dependencies.target(Ref(name)))
                dims = context.model.named_vars_to_dims.get(name, ())
                expected = value.get_value(borrow=True)
                if Dim.DATE in dims:
                    expected = expected[
                        (slice(None),) * dims.index(Dim.DATE) + (window,)
                    ]
                if (
                    model.named_vars_to_dims.get(name, ()) != dims
                    or registered.dtype != value.dtype
                    or not np.array_equal(expected, registered.get_value(borrow=True))
                ):
                    raise ValueError(
                        f"Registered data {name!r} does not preserve the date window when history is included. "
                        "Register the raw dated rows and perform window-dependent transformations symbolically."
                    )


def check_report_window(
    context: SCMContext, selection: Selection, active: Collection[Variable]
) -> None:
    """Reject date reductions and reordering that would leak a prefix into the report."""
    leaves: set[Variable] = set(context.model.data_vars) | set(context.model.free_RVs)
    leaves.update(context._labeled_constants)
    leaves.update(context.posterior_inputs.values())
    leaves.update(
        context.model[name]
        for name in selection.normalizers
        if name in context.model.named_vars
    )
    leaves.update(
        context.variables[id(term)] for _, term in context._fourier_terms.values()
    )
    for node in selection.nodes:
        value = context.variables.get(id(node))
        # A primitive temporal operation owns its ordered output axis. Its
        # inputs, including equation parameters, are verified independently.
        if isinstance(node, (Equation, GPDataTerm, MediaTransform)):
            if isinstance(value, XTensorVariable):
                leaves.add(value)
        else:
            leaves.update(
                source
                for source, ordered in context.temporal_sources(node).items()
                if ordered
            )
    outputs = [context.model[name] for name in selection.outputs]
    axes: dict[Variable, int | None] = {}
    for value in chain(leaves, outputs, active):
        if (
            not isinstance(value, XTensorVariable)
            and context.model.named_vars.get(value.name) is value
        ):
            dims = context.model.named_vars_to_dims.get(value.name, ())
            axes[value] = dims.index(Dim.DATE) if Dim.DATE in dims else None
    sources = {
        value
        for value in leaves
        if axes.get(value) is not None or Dim.DATE in getattr(value, "dims", ())
    }
    sources.add(context.model.dim_lengths[Dim.DATE])
    _check_data_windows(context, active)
    depends, ordered = _date_axis_proof(
        sources,
        leaves,
        leaves,
        context.ds.sizes[Dim.DATE],
        registered_axes=axes,
        history=True,
        purpose="report",
    )
    # Ignore unused siblings built by a selected producer. Active equation
    # and temporal inputs still need checking below their ordered outputs.
    for value in chain(outputs, active):
        if value in leaves:
            continue
        if depends(value) and not ordered(value):
            raise ValueError(
                f"Expression {value.name or 'in the selected graph'!r} reduces or reorders date "
                "before history can be removed. "
                "Select a date-indexed expression and reduce the predicted rows afterwards."
            )
