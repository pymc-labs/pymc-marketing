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
"""SCM-specific reference binding, without changing ordinary PyMC term composition."""

from itertools import islice
from typing import Any

import xarray as xr
from pytensor.graph.basic import Variable

from pymc_marketing.experimental.terms._dependencies import Dependencies
from pymc_marketing.terms import ModelTerm, Ref
from pymc_marketing.terms._graph import Binding, BuildContext


class SCMContext(BuildContext):
    """Resolve references to structural expressions before falling back to PyMC artifacts."""

    def __init__(
        self, ds: xr.Dataset, dependencies: Dependencies, **kwargs: Any
    ) -> None:
        super().__init__(ds, **kwargs)
        self.dependencies = dependencies
        self.producers: dict[str, ModelTerm] = {}
        self.posterior_inputs: dict[str, Variable] = {}
        self.joint_factors: dict[str, list[str]] = {}
        self.history_equations: set[str] | None = None

    def _history_for(self, binding: Binding) -> int:
        if (
            self.history_equations is not None
            and binding.name not in self.history_equations
        ):
            return 0
        return super()._history_for(binding)

    def factor_members(self) -> dict[str, list[str]]:
        """Map each observed factor to its equations without splitting joint likelihoods."""
        return {
            rv.name: self.joint_factors.get(rv.name, [rv.name])
            for rv in self.model.observed_RVs
        }

    def posterior_leaf(self, fitted: "SCMContext", name: str) -> Variable:
        """Expose a shared posterior draw without importing the training graph."""
        if name not in self.posterior_inputs:
            # PyMC substitutes the matching draw via freeze_vars. The ownerless
            # clone keeps the original dtype and dimensions, not the prior.
            leaf = fitted.model[name].clone()
            self.model.add_named_variable(
                leaf, dims=fitted.model.named_vars_to_dims.get(name)
            )
            self.model.deterministics.append(leaf)
            self.posterior_inputs[name] = leaf
        return self.posterior_inputs[name]

    def bind_posterior(
        self,
        fitted: "SCMContext",
        frozen: dict[int, str],
        owners: dict[str, ModelTerm],
    ) -> None:
        """Expose fitted leaves as trace inputs, never rebuilding a prior-only dependency."""
        self.producers.update(owners)
        for key, name in frozen.items():
            self.variables[key] = self.posterior_leaf(fitted, name)

    def build(self, expression: Any, name: str = "param") -> Any:
        """Reuse a declared term's effective value, including any measured prefix."""
        before = len(self.model.named_vars)
        if isinstance(expression, Ref) and id(expression) not in self.variables:
            target = self.dependencies.target(expression)
            if target is not None:
                # model[ref.name] would return the unspliced random variable instead.
                self.variables[id(expression)] = self.build(target)
            elif (
                expression.name not in self.model.named_vars
                and expression.name in self.producers
            ):
                self.build(self.producers[expression.name])
        result = super().build(expression, name)
        if not self.prediction and isinstance(expression, ModelTerm):
            # Nested builds finish first. Attribute each new name to its innermost
            # producer, not to the root or to a guessed prefix.
            created = len(self.model.named_vars) - before
            if created:
                for key in islice(reversed(self.model.named_vars), created):
                    self.producers.setdefault(key, expression)
        return result
