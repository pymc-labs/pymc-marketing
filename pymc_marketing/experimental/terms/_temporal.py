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
"""Calendar rules shared by predictions and deterministic scenarios."""

from numbers import Integral
from typing import Any

import pandas as pd
import xarray as xr

from pymc_marketing.mmm.components.adstock import AdstockTransformation, NoAdstock
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms._data import _dates
from pymc_marketing.terms._media import MediaTransform


def requires_cadence(node: Any, value: Any) -> bool:
    """Distinguish a dated operation using time steps from a merely dated value."""
    if isinstance(node, MediaTransform) and isinstance(
        node.transformation, AdstockTransformation
    ):
        # A one-period nonidentity kernel still has calendar semantics but no prefix.
        return not isinstance(node.transformation, NoAdstock)
    lookback = getattr(node, "required_history", 0)
    if isinstance(lookback, bool) or not isinstance(lookback, Integral) or lookback < 0:
        raise ValueError("Term required_history must be a nonnegative integer.")
    return bool(lookback) and Dim.DATE in getattr(value, "dims", ())


def fitted_cadence(training: xr.Dataset) -> str | pd.Timedelta:
    """Infer a regular cadence, including the two-observation case."""
    if training.sizes.get(Dim.DATE, 0) < 2:
        raise ValueError(
            "Temporal scenarios require at least two training dates to infer the fitted cadence."
        )
    dates = _dates(training.get_index(Dim.DATE)).as_unit("us")
    frequency = pd.infer_freq(dates) if len(dates) >= 3 else dates[1] - dates[0]
    if frequency is None:
        raise ValueError("Temporal scenarios require regularly spaced training dates.")
    return frequency


def check_cadence(
    training: xr.Dataset, data: xr.Dataset, frequency: str | pd.Timedelta
) -> None:
    """Require consecutive dates in the original phase, not necessarily adjacent to training."""
    if Dim.DATE not in data.dims:
        raise ValueError("Temporal scenarios require labeled date coordinates.")
    dates = _dates(data.get_index(Dim.DATE)).as_unit("us")
    expected = pd.date_range(dates[0], periods=len(dates), freq=frequency).as_unit("us")
    if not dates.equals(expected):
        raise ValueError(
            "Dates for a temporal mechanism must be consecutive at the fitted cadence."
        )
    anchor = _dates(training.get_index(Dim.DATE)).as_unit("us")[0]
    offset = pd.tseries.frequencies.to_offset(frequency)
    if isinstance(offset, pd.offsets.Tick):
        aligned = (dates[0] - anchor) % pd.Timedelta(offset) == pd.Timedelta(0)
    else:
        start, end = sorted((anchor, dates[0]))
        phase = pd.date_range(start, end, freq=frequency).as_unit("us")
        aligned = len(phase) > 0 and phase[0] == start and phase[-1] == end
    if not aligned:
        raise ValueError("Scenario dates must match the fitted cadence's phase.")
