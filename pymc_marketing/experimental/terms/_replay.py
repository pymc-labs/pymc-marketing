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
"""Replay declared posterior state without re-estimating it on a scenario window."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pymc.dims as pmd
import xarray as xr
from pytensor.graph.basic import Variable, clone_get_equiv
from pytensor.graph.traversal import ancestors, truncated_graph_inputs

from pymc_marketing.terms import ModelTerm
from pymc_marketing.terms._graph import BuildContext, walk
from pymc_marketing.terms.gp import GPDataTerm

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._context import SCMContext


def frozen_names(fitted: BuildContext) -> tuple[str, ...]:
    """Find deterministic posterior leaves by explicit declaration, not by trace membership."""
    return tuple(
        dict.fromkeys(
            name
            for node in walk(tuple(fitted.equations.values()))
            if isinstance(node, ModelTerm)
            for name in node.frozen_deterministics
        )
    )


def gp_indexes(fitted: BuildContext) -> dict[Variable, GPDataTerm]:
    """Associate every fitted numeric GP index with its own training anchor and resolution."""
    return {
        fitted.model[term.index_var]: term
        for term in fitted._clones.values()
        if isinstance(term, GPDataTerm)
    }


def gp_index(term: GPDataTerm, data: xr.Dataset) -> xr.DataArray:
    """Apply the same coordinate, anchor and conversion rules as GPDataTerm.set_data."""
    if term.var_name not in data:
        raise ValueError(f"GP {term.name!r} requires time reference {term.var_name!r}.")
    term._check_extra_coords(data)
    values = data[term.var_name]
    term._check_window_start(values.values)
    index = term._time_index(values)
    BuildContext._finite(index, term.var_name)
    return index


def replay_gp(fitted: SCMContext, context: SCMContext, node: GPDataTerm) -> None:
    """Reuse a fitted basis, substituting only its time index and posterior leaves.

    The GP graph contains numeric constants evaluated on the *training* window,
    notably the basis means. Re-registering the recipe on new data would replace
    those constants as well as the anchor and deferred hyperparameters.
    """
    term = fitted._clones[id(node)]
    index = pmd.Data(term.index_var, gp_index(term, context.ds))
    original = fitted.model
    outputs = [
        original[name]
        for name, owner in fitted.producers.items()
        if owner is node and original[name] in original.deterministics
    ]
    leaves = set(original.free_RVs) | {
        original[name] for name in term.frozen_deterministics
    }
    selected = set(ancestors(outputs, blockers=leaves))
    replacements = {
        original[term.index_var]: index,
        **{
            value: context.posterior_leaf(fitted, str(value.name))
            for value in leaves
            if value in selected
        },
    }
    memo = clone_get_equiv(
        list(truncated_graph_inputs(outputs, replacements)),
        outputs,
        copy_inputs=False,
        copy_orphans=False,
        memo=replacements,
        strict=False,
    )
    for value in outputs:
        if value in leaves:
            continue
        dims = original.named_vars_to_dims.get(value.name)
        context.model.add_named_variable(memo[value], dims=dims)
        context.model.deterministics.append(memo[value])
    context.variables[id(node)] = memo[fitted.variables[id(node)]]
