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
"""The fitted state the package's functions read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import xarray as xr

    from pymc_marketing.data.idata.mmm_wrapper import MMMIDataWrapper
    from pymc_marketing.mmm.mmm import MMM


class FittedState(Protocol):
    """The fitted state an :class:`~pymc_marketing.mmm.incrementality.Incrementality` holds.

    The functions of this package read the fitted model through this
    protocol rather than through ``self``: a function typed this way
    cannot call a method of the class, which is what keeps the layers
    honest, and the three attributes stay the one source of truth.
    """

    model: MMM
    data: MMMIDataWrapper
    idata: xr.DataTree

    @property
    def _data_fingerprint(self) -> tuple | None:
        """Fingerprint of the constant data the evaluator cache is keyed by."""
        ...
