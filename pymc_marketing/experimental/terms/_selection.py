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

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
import xarray as xr
from pytensor.graph.basic import Variable
from pytensor.graph.traversal import ancestors

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._dependencies import Dependencies
from pymc_marketing.experimental.terms._interventions import Intervention
from pymc_marketing.experimental.terms._latent import LatentStateSpace
from pymc_marketing.experimental.terms._replay import frozen_names
from pymc_marketing.experimental.terms._scenario import (
    callback_data,
    input_role_changed,
)
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import Data, Dot, Equation, ModelTerm, Parameter, Ref
from pymc_marketing.terms._data import validate_dataset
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


def innovation_name(node: Equation, binding: Binding) -> str:
    """Identify the equation's own draw, not a nested prior with identical dimensions."""
    # Prior.create_variable names the base before applying a transform
    # and draws an offset for a noncentered base.
    name = binding.name
    if node.likelihood.transform:
        name = f"{name}_raw"
    if not node.likelihood.centered:
        name = f"{name}_offset"
    return name


def bind_producers(
    fitted: SCMContext, dependencies: Dependencies
) -> tuple[tuple[str, ...], set[Variable]]:
    """Link registered outputs to their builders, not raw data or posterior leaves."""
    dependencies.register_inputs(fitted)
    normalizers = frozen_names(fitted)
    free = set(fitted.model.free_RVs)
    free.update(
        fitted.model[name] for name in normalizers if name in fitted.model.named_vars
    )
    for name, owner in fitted.producers.items():
        # A Dot coefficient isn't the predictor. An equation innovation,
        # however, follows its mechanism even when requested by itself.
        if type(owner) is Dot:
            continue
        if fitted.model[name] not in free or (
            isinstance(owner, Equation)
            and name == innovation_name(owner, fitted.binding(owner))
        ):
            dependencies.artifacts[name] = owner
    return normalizers, free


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
        interventions: Mapping[str, Intervention] | None = None,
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
        self.assigned = {
            key: interventions[binding.name]
            for key, binding in self.bindings.items()
            if interventions and binding.name in interventions
        }
        self.normalizers, free = bind_producers(fitted, dependencies)
        # Trace leaves stop traversal before any data used only to set a prior.
        self.frozen = {
            id(owner): name
            for name, owner in fitted.producers.items()
            if not isinstance(owner, Equation)
            and fitted.model[name] in free
            and fitted.variables.get(id(owner)) is fitted.model[name]
        }
        self._resolve_nodes(fitted)
        keys = {id(node) for node in self.nodes}
        self.held.intersection_update(keys)
        self.assigned = {
            key: value for key, value in self.assigned.items() if key in keys
        }
        self.frozen = {key: name for key, name in self.frozen.items() if key in keys}
        # A transformed or noncentered coefficient can itself be a
        # deterministic. Rebuild just the coefficient prior when its dot
        # product isn't selected, sharing it with requests for its raw draws.
        coefficients: dict[int, Parameter] = {}
        for node in self.nodes:
            if (
                isinstance(node, Ref)
                and dependencies.target(node) is None
                and type(owner := fitted.producers.get(node.name)) is Dot
                and id(owner) not in keys
                and id(owner) not in coefficients
                and fitted.model[node.name] not in free
            ):
                coefficients[id(owner)] = Parameter(cast(str, owner.name), owner.prior)
        # Nested builders finish in a different order than they publish.
        self.owners: dict[str, ModelTerm] = {}
        for name in fitted.model.named_vars:
            owner = fitted.producers.get(name)
            if owner is None:
                continue
            if id(owner) in keys and not self.stopped(owner):
                self.owners[name] = owner
            elif id(owner) in coefficients and name not in fitted.data_registrations:
                self.owners[name] = coefficients[id(owner)]
        for node in self.nodes:
            if isinstance(node, LatentStateSpace):
                raise NotImplementedError(
                    "Forecasting a marginalized latent requires the state at the end of the fitted data. "
                    "Select another output or hold the observed equation."
                )
            if isinstance(node, Ref) and dependencies.target(node) is None:
                check_replayable((fitted.producers.get(node.name),))
                if node.name not in self.owners:
                    if (
                        node.name in dependencies.artifacts
                        or fitted.model[node.name] not in free
                    ):
                        raise ValueError(
                            f"{node.name!r} is a fit-only artifact with no active prediction mechanism."
                        )
                    self.frozen[id(node)] = node.name
        check_replayable(
            node
            for node in self.nodes
            if id(node) not in self.held and id(node) not in self.assigned
        )
        active = tuple(node for node in self.nodes if not self.stopped(node))
        self.inputs = _inspection._input_names(active)
        self.time_references = _clocks(active)
        for assignment in (interventions or {}).values():
            assignment.check_inputs((*self.inputs, *self.time_references))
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

    def _implicit_inputs(self, fitted: SCMContext) -> tuple[Any, ...]:
        """Find shared inputs read by a builder without a stored Data child."""
        active = {id(node): node for node in self.nodes if not self.stopped(node)}
        implicit = fitted.data_variables.difference(
            node.var_name for node in active.values() if isinstance(node, Data)
        )
        implicit.update(
            name
            for name, owner in fitted.data_registrations.items()
            if id(owner) not in active
        )
        if not implicit:
            return ()
        # A builder also creates its unrequested publications. These need
        # their input containers for the build, not a new output selection.
        built = {
            value
            for value in fitted.model.deterministics
            if id(fitted.producers.get(str(value.name))) in active
        }
        built.update(
            value
            for node in active.values()
            if isinstance((value := fitted.variables.get(id(node))), Variable)
        )
        used = self.reached(fitted, (fitted.model[name] for name in implicit), built)
        if not used:
            return ()
        known = {id(node) for node in self.nodes}
        return tuple(
            node
            for node in self.dependencies.input_nodes(used)
            if id(node) not in known
        )

    def _resolve_nodes(self, fitted: SCMContext) -> None:
        """Discover all producers and registrations before discarding unrelated cuts."""
        roots: tuple[Any, ...] = self.roots
        while True:
            self.nodes = tuple(self.dependencies.walk(roots, stop=self.stopped))
            # A custom term can both return a parameter and publish other
            # expressions. Each expansion removes at least one frozen boundary.
            replay = {
                id(owner)
                for node in self.nodes
                if isinstance(node, Ref)
                and self.dependencies.target(node) is None
                and (owner := self.dependencies.artifacts.get(node.name)) is not None
                and id(owner) in self.frozen
            }
            if replay:
                for key in replay:
                    del self.frozen[key]
            elif extra := self._implicit_inputs(fitted):
                roots += extra
            else:
                return

    def stopped(self, node: Any) -> bool:
        """Do not execute a held, replaced or posterior-only mechanism."""
        return (
            id(node) in self.held
            or id(node) in self.assigned
            or id(node) in self.frozen
        )

    def cut_points(self, fitted: SCMContext) -> set[Variable]:
        """Stop fitted ancestry at interventions, held values and posterior leaves."""
        blocked = {
            fitted.variables[id(node)]
            for node in self.nodes
            if self.stopped(node) and id(node) in fitted.variables
        }
        blocked.update(
            fitted.model[name]
            for name in self.normalizers
            if name in fitted.model.named_vars
        )
        return blocked

    def reached(
        self,
        fitted: SCMContext,
        candidates: Iterable[Variable],
        additional: Iterable[Variable] = (),
    ) -> set[Variable]:
        """Find candidate values needed by the chosen roots, respecting graph cuts."""
        outputs = [
            fitted.model[name]
            for name in self.outputs
            if name in fitted.model.named_vars
        ]
        outputs.extend(additional)
        blocked = self.cut_points(fitted)
        innovations = set(self.innovations())
        blocked.update(rv for rv in fitted.model.free_RVs if rv.name not in innovations)
        return set(candidates).intersection(ancestors(outputs, blockers=blocked))

    def innovations(self) -> list[str]:
        """Select the actual draws of generated outcomes, not their fitted hyperparameters."""
        result = []
        for node in self.nodes:
            if not isinstance(node, Equation) or self.stopped(node):
                continue
            binding = self.bindings[id(node)]
            if binding.observed is None and Dim.DATE not in binding.dims:
                continue
            result.append(innovation_name(node, binding))
        return result

    @property
    def required_history(self) -> int:
        """History for selected mechanisms only."""
        return self.dependencies.lookback(self.roots, stop=self.stopped)

    def _uses_dates(self, fitted: SCMContext) -> bool:
        """Detect a clock on the selected graph, even if an expression reduces it away."""
        if any(Dim.DATE in self.bindings[key].dims for key in self.assigned) or any(
            Dim.DATE in binding.dims
            for binding in (*self.generated, *self.observations)
        ):
            return True
        model = fitted.model
        if Dim.DATE not in model.coords:
            return False
        values = [
            value
            for node in self.nodes
            if isinstance((value := fitted.variables.get(id(node))), Variable)
        ]
        values.extend(model[name] for name in self.outputs if name in model.named_vars)
        # A Fourier term, for instance, can consume only a coordinate.
        leaves = set(model.free_RVs) | set(model.observed_RVs)
        # Replacements also cut deterministic wrappers around latent draws.
        leaves.update(fitted.variables[key] for key in self.assigned)
        leaves.update(
            model[name] for name in self.normalizers if name in model.named_vars
        )
        length = model.dim_lengths[Dim.DATE]
        return any(
            value is length
            or Dim.DATE
            in getattr(value, "dims", model.named_vars_to_dims.get(value.name, ()))
            for value in ancestors(values, blockers=leaves)
        )

    def template(
        self,
        fitted: SCMContext,
        training: xr.Dataset,
        dates: pd.DatetimeIndex | Sequence[str] | None,
    ) -> xr.Dataset:
        """Return independent, unfilled arrays in fitted dimension and label order."""
        names = dict.fromkeys(
            (
                *self.inputs,
                *self.time_references,
                *(cast(str, binding.observed) for binding in self.observations),
            )
        )
        dims = dict.fromkeys(dim for name in names for dim in training[name].dims)
        dated = Dim.DATE in dims or self._uses_dates(fitted)
        if dated and dates is None:
            raise ValueError("Provide dates for the selected prediction variables.")
        if not dated and dates is not None:
            raise ValueError("The selected prediction variables do not use dates.")
        coords = {
            dim: training.get_index(dim).copy(deep=True)
            for dim in dims
            if dim != Dim.DATE
        }
        if dates is not None:
            coords[Dim.DATE] = pd.Index(dates, name=Dim.DATE)
        result = validate_dataset(xr.Dataset(coords=coords))
        for name in names:
            if name in result.dims:
                continue
            reference = training[name]
            shape = tuple(result.sizes[dim] for dim in reference.dims)
            fill = np.datetime64("NaT", "us") if reference.dtype.kind == "M" else np.nan
            result[name] = (reference.dims, np.full(shape, fill))
        return callback_data(result, training)

    def validate_latents(self, data: xr.Dataset, fitted: SCMContext) -> dict[str, str]:
        """Validate latent inputs and return the registrations to compare after replay."""
        registrations: dict[str, str] = {}
        for node in self.nodes:
            if not isinstance(node, Equation) or self.stopped(node):
                continue
            binding = self.bindings[id(node)]
            if binding.observed is not None or Dim.DATE in binding.dims:
                continue
            parents = tuple(self.dependencies.walk(node, stop=self.stopped))
            active = tuple(parent for parent in parents if not self.stopped(parent))
            inputs = set(_inspection._input_names(active)).union(_clocks(active))
            # Follow this latent's fitted mechanism, including implicit
            # inputs. Other equations have their own reuse/hold rules;
            # a posterior parameter does not re-read its prior's inputs.
            blocked = self.cut_points(fitted)
            blocked.update(
                fitted.variables[key] for key in self.bindings if key != id(node)
            )
            innovation = innovation_name(node, binding)
            blocked.update(rv for rv in fitted.model.free_RVs if rv.name != innovation)
            used = set(fitted.model.data_vars).intersection(
                ancestors([fitted.variables[id(node)]], blockers=blocked)
            )
            inputs.update(_inspection._input_names(self.dependencies.input_nodes(used)))
            for value in used:
                if value.name in fitted.data_registrations:
                    registrations[str(value.name)] = binding.name
            for parent in parents:
                if parent is node or not isinstance(parent, Equation):
                    continue
                source: Binding = self.bindings[id(parent)]
                if id(parent) in self.assigned:
                    raise ValueError(
                        f"Cannot reuse latent {binding.name!r} after an intervention on parent {source.name!r}."
                    )
                if id(parent) in self.held:
                    inputs.add(cast(str, source.observed))
                elif source.observed is not None or Dim.DATE in source.dims:
                    raise ValueError(
                        f"Cannot reuse latent equation {binding.name!r} with generated parent {source.name!r}."
                    )
            # A declared coordinate can affect a symbolic operation without
            # changing (or even creating) a registered PyMC container.
            for name in sorted(inputs):
                original = fitted.ds[name]
                supplied = data[name].transpose(*original.dims)
                if (
                    input_role_changed(fitted.ds, data, name)
                    or not original.variable.equals(supplied.variable)
                    or any(
                        not original.get_index(dim).equals(supplied.get_index(dim))
                        for dim in original.dims
                    )
                ):
                    raise ValueError(
                        f"Cannot reuse latent equation {binding.name!r} with changed input {name!r}. "
                        "Refit for the new inputs or specify a generative mechanism."
                    )
        return registrations
