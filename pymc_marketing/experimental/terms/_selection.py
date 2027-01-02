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
"""Select an effective forward graph before reading or concatenating prediction inputs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, cast

import xarray as xr

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._dependencies import Dependencies
from pymc_marketing.experimental.terms._latent import LatentStateSpace
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import Equation, ModelTerm, Ref
from pymc_marketing.terms._graph import Binding
from pymc_marketing.terms.gp import GPDataTerm


def check_replayable(nodes: Iterable[Any]) -> None:
    """Reject terms whose predictive state cannot be restored from posterior draws."""
    for node in nodes:
        if isinstance(node, ModelTerm) and node.sample_vars:
            raise NotImplementedError(
                f"{type(node).__name__} declares sample_vars {node.sample_vars!r}. "
                "SCM cannot transfer the fitted sampler state required by this term."
            )


def _clocks(nodes: Iterable[Any]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(node.var_name for node in nodes if isinstance(node, GPDataTerm))
    )


class Selection:
    """One prediction's roots, reachable mechanisms and posterior-only leaves."""

    def __init__(
        self,
        fitted: SCMContext,
        dependencies: Dependencies,
        outputs: list[str],
        condition: Sequence[str],
    ) -> None:
        self.dependencies = dependencies
        self.outputs = outputs
        self.roots = tuple(Ref(name) for name in outputs)
        self.bindings = {
            key: fitted.binding(node) for key, node in fitted.equations.items()
        }
        self.held = {
            key for key, binding in self.bindings.items() if binding.name in condition
        }
        # An RV is not its producer (e.g. Dot's coefficient is not its linear predictor).
        # Trace leaves stop traversal before any data used only to set a prior.
        free = set(fitted.model.free_RVs)
        self.frozen = {
            id(owner): name
            for name, owner in fitted.producers.items()
            if not isinstance(owner, Equation)
            and fitted.model[name] in free
            and fitted.variables.get(id(owner)) is fitted.model[name]
        }
        for name, owner in fitted.producers.items():
            if fitted.model[name] not in free:
                dependencies.artifacts[name] = owner
        self.nodes = self._reachable()
        keys = {id(node) for node in self.nodes}
        self.held.intersection_update(keys)
        self.frozen = {key: name for key, name in self.frozen.items() if key in keys}
        self.owners = {
            name: owner
            for name, owner in fitted.producers.items()
            if id(owner) in keys and not self.stopped(owner)
        }
        for node in self.nodes:
            if isinstance(node, LatentStateSpace):
                raise NotImplementedError(
                    "Forecasting a marginalized latent requires the state at the end of the fitted data. "
                    "Select another output or hold the observed equation."
                )
            if isinstance(node, Ref) and dependencies.target(node) is None:
                check_replayable((fitted.producers.get(node.name),))
                if node.name not in self.owners:
                    if fitted.model[node.name] not in free:
                        raise ValueError(
                            f"{node.name!r} is a fit-only artifact with no active prediction mechanism."
                        )
                    self.frozen[id(node)] = node.name
        check_replayable(node for node in self.nodes if id(node) not in self.held)
        active = tuple(node for node in self.nodes if not self.stopped(node))
        self.inputs = _inspection._input_names(active)
        self.time_references = _clocks(active)
        self.observations = tuple(
            self.bindings[id(node)] for node in self.nodes if id(node) in self.held
        )
        self.generated = tuple(
            self.bindings[id(node)] for node in active if isinstance(node, Equation)
        )
        for binding in self.generated:
            if binding.observed in self.inputs:
                raise ValueError(
                    f"Observation {binding.observed!r} is both an explicit input and generated by {binding.name!r}. "
                    "Use condition_on to hold it, or use the Equation or Ref for propagation."
                )

    def _reachable(self) -> tuple[Any, ...]:
        """Replay a producer when a requested artifact is not the RV the producer returns."""
        while True:
            nodes = tuple(self.dependencies.walk(self.roots, stop=self.stopped))
            # A custom term can both return a parameter and publish other
            # expressions. Each expansion removes at least one frozen boundary.
            replay = {
                id(owner)
                for node in nodes
                if isinstance(node, Ref)
                and self.dependencies.target(node) is None
                and (owner := self.dependencies.artifacts.get(node.name)) is not None
                and id(owner) in self.frozen
            }
            if not replay:
                return nodes
            for key in replay:
                del self.frozen[key]

    def stopped(self, node: Any) -> bool:
        """Held equations and frozen parameters do not execute their mechanisms."""
        return id(node) in self.held or id(node) in self.frozen

    @property
    def required_history(self) -> int:
        """History for selected mechanisms only."""
        return self.dependencies.lookback(self.roots, stop=self.stopped)

    def validate_latents(self, data: xr.Dataset, training: xr.Dataset) -> None:
        """Reuse fixed latent draws only for the same upstream observations and inputs."""
        for node in self.nodes:
            if not isinstance(node, Equation):
                continue
            binding = self.bindings[id(node)]
            if binding.observed is not None or Dim.DATE in binding.dims:
                continue
            parents = tuple(self.dependencies.walk(node, stop=self.stopped))
            active = tuple(parent for parent in parents if not self.stopped(parent))
            inputs = set(_inspection._input_names(active)).union(_clocks(active))
            for parent in parents:
                if parent is node or not isinstance(parent, Equation):
                    continue
                source: Binding = self.bindings[id(parent)]
                if id(parent) in self.held:
                    inputs.add(cast(str, source.observed))
                elif source.observed is not None or Dim.DATE in source.dims:
                    raise ValueError(
                        f"Cannot reuse latent equation {binding.name!r} with generated parent {source.name!r}."
                    )
            for name in sorted(inputs):
                original = training[name]
                supplied = data[name].transpose(*original.dims)
                if not original.variable.equals(supplied.variable) or any(
                    not original.get_index(dim).equals(supplied.get_index(dim))
                    for dim in original.dims
                ):
                    raise ValueError(
                        f"Cannot reuse latent equation {binding.name!r} with changed input {name!r}. "
                        "Refit for the new inputs or specify a generative mechanism."
                    )
