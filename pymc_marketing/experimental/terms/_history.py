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

from typing import Any, cast

import pandas as pd
import xarray as xr
from pytensor.graph.basic import Variable
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._date_axis import _date_axis_proof
from pymc_marketing.experimental.terms._scenario import Scenario, active_data
from pymc_marketing.experimental.terms._selection import Selection
from pymc_marketing.experimental.terms._temporal import (
    check_cadence,
    fitted_cadence,
    requires_cadence,
)
from pymc_marketing.experimental.terms._windows import combine_windows
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import Equation
from pymc_marketing.terms._media import MediaTransform
from pymc_marketing.terms.gp import GPDataTerm


def _check_static_inputs(
    selection: Selection, temporal: list[Any], data: xr.Dataset, training: xr.Dataset
) -> None:
    """Prevent a single new, undated value from rewriting every historical row."""

    def boundary(node: Any) -> bool:
        return selection.stopped(node) or isinstance(node, Equation)

    names: set[str] = set()
    for node in temporal:
        if not node.required_history:
            continue
        # A dated upstream equation contributes its measured prefix, not its new
        # mechanism. Do not prohibit downstream controls or changes behind the splice.
        parents = tuple(selection.dependencies.walk(node, stop=boundary))
        names.update(
            _inspection._input_names(
                parent for parent in parents if not boundary(parent)
            )
        )
        for parent in parents:
            if not isinstance(parent, Equation):
                continue
            binding = selection.bindings[id(parent)]
            if Dim.DATE in binding.dims or binding.observed is None:
                continue
            if id(parent) not in selection.held:
                raise ValueError(
                    f"Static equation {binding.name!r} cannot be regenerated inside measured history. "
                    "Hold it with condition_on."
                )
            names.add(binding.observed)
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


def prediction_window(
    fitted: SCMContext, selection: Selection, data: xr.Dataset, include_history: bool
) -> tuple[xr.Dataset, int]:
    """Check the selected cadence and prepend measured rows only for actual lookback."""
    temporal = [
        node
        for node in selection.nodes
        if not selection.stopped(node)
        and requires_cadence(node, fitted.variables.get(id(node)))
    ]
    if not temporal:
        return data, 0
    training = fitted.ds
    frequency = fitted_cadence(training)
    check_cadence(training, data, frequency)
    count = (
        min(selection.required_history, training.sizes[Dim.DATE])
        if include_history
        else 0
    )
    if not count:
        return data, 0
    expected = pd.date_range(
        training.get_index(Dim.DATE)[-1], periods=2, freq=frequency
    )[1]
    if data.get_index(Dim.DATE)[0] != expected:
        raise ValueError(
            "With temporal history, prediction dates must immediately follow training at the fitted cadence. "
            "Use include_last_observations=False for independent or in-sample scenarios."
        )
    _check_static_inputs(selection, temporal, data, training)
    # Keep only values used by this forecast. Never read a generated observation
    # from the scenario; its historical values are used solely for downstream splices.
    inputs = set(selection.inputs).union(selection.time_references)
    inputs.update(cast(str, binding.observed) for binding in selection.observations)
    measured = {
        binding.observed
        for binding in selection.generated
        if binding.observed is not None
    }
    dated = sorted(
        name
        for name in inputs | measured
        if name != Dim.DATE and Dim.DATE in training[name].dims
    )
    history = training[[Dim.DATE, *dated]].isel(date=slice(-count, None))
    forecast = data.drop_vars(set(data.data_vars) - inputs)
    combined = xr.concat(
        [history, forecast],
        dim=Dim.DATE,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="exact",
    )
    return combined, count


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
    if scenario._history is not None:
        lagged = tuple(
            node
            for node in selection.nodes
            if not selection.stopped(node)
            and bool(getattr(node, "required_history", 0))
            and requires_cadence(node, fitted.variables.get(id(node)))
        )
        for node in selection.dependencies.walk(
            lagged,
            stop=lambda node: selection.stopped(node) or isinstance(node, Equation),
        ):
            if not isinstance(node, Equation):
                continue
            binding = selection.bindings[id(node)]
            if id(node) in selection.assigned and Dim.DATE not in binding.dims:
                raise ValueError(
                    f"Static intervention on {binding.name!r} would change measured history."
                )
            if selection.stopped(node):
                continue
            if Dim.DATE not in binding.dims:
                if binding.observed is not None:
                    raise ValueError(
                        f"Static equation {binding.name!r} cannot be regenerated inside measured history. "
                        "Hold it with condition_on."
                    )
                continue
            if binding.observed is None:
                raise ValueError(
                    f"Observation-indexed latent equation {binding.name!r} cannot regenerate an unobserved history."
                )
            measured.add(binding.observed)
            splice.add(binding.name)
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
    # Reuse the active-mechanism cadence check without inferring any prefix.
    prediction_window(fitted, selection, combined, include_history=False)
    return combined, count, splice


def check_report_window(context: SCMContext, selection: Selection) -> None:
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
        if not isinstance(value, XTensorVariable):
            continue
        # A primitive temporal operation owns its ordered output axis. Its
        # inputs, including equation parameters, are verified independently.
        if isinstance(node, (Equation, GPDataTerm, MediaTransform)) or requires_cadence(
            node, value
        ):
            leaves.add(value)
    sources = {value for value in leaves if Dim.DATE in getattr(value, "dims", ())}
    depends, ordered = _date_axis_proof(
        sources, leaves, leaves, context.ds.sizes[Dim.DATE], history=True
    )
    for value in context.variables.values():
        if not isinstance(value, XTensorVariable) or value in leaves:
            continue
        if depends(value) and not ordered(value):
            raise ValueError(
                f"Expression {value.name or 'in the selected graph'!r} reduces or reorders date "
                "before history can be removed. "
                "Select a date-indexed expression and reduce the predicted rows afterwards."
            )
