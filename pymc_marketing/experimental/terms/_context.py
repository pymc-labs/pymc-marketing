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

from typing import Any

import xarray as xr

from pymc_marketing.experimental.terms._dependencies import Dependencies
from pymc_marketing.terms import Ref
from pymc_marketing.terms._graph import BuildContext


class SCMContext(BuildContext):
    """Resolve references to structural expressions before falling back to PyMC artifacts."""

    def __init__(
        self, ds: xr.Dataset, dependencies: Dependencies, **kwargs: Any
    ) -> None:
        super().__init__(ds, **kwargs)
        self.dependencies = dependencies

    def build(self, expression: Any, name: str = "param") -> Any:
        """Reuse a declared term's effective value, including any measured prefix."""
        if isinstance(expression, Ref) and id(expression) not in self.variables:
            target = self.dependencies.target(expression)
            if target is not None:
                # model[ref.name] would return the unspliced random variable instead.
                self.variables[id(expression)] = self.build(target)
        return super().build(expression, name)
