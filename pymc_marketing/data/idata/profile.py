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
"""Bounded JSON summaries of ``xr.Dataset`` contents.

Describe what an ``xr.Dataset`` (an ``idata`` group) holds without embedding the
data itself: a summary of each coordinate and a numeric range per variable. Used
by the MLflow dataset profiles and available for any other consumer of model
data.
"""

from __future__ import annotations

import datetime
from typing import Any, Final

import numpy as np
import pandas as pd
import xarray as xr

MAX_COORD_LABELS: Final = 64
"""Max number of coordinate labels to log in full before summarizing to a count."""


def summarize_coords(dataset: xr.Dataset) -> dict[str, Any]:
    """Summarize the coordinates of a dataset, bounded to stay small.

    Ordered (numeric, datetime) dimensions become ``min``/``max``/``n``; small
    categoricals become the full label list; anything bigger or higher-dimensional
    becomes just ``n``.
    """
    summaries: dict[str, Any] = {}
    for coord_name, coord in dataset.coords.items():
        name = str(coord_name)
        values = coord.to_numpy()
        if values.ndim != 1 or values.size == 0:
            summaries[name] = {"n": int(values.size)}
        elif values.dtype.kind in ("M", "m", "biuf"):
            summaries[name] = {
                "min": scalar_to_json(values.min()),
                "max": scalar_to_json(values.max()),
                "n": int(values.size),
            }
        elif values.size <= MAX_COORD_LABELS:
            summaries[name] = {"values": [scalar_to_json(v) for v in values.tolist()]}
        else:
            summaries[name] = {"n": int(values.size)}
    return summaries


def summarize_values(dataset: xr.Dataset) -> dict[str, dict[str, Any]]:
    """Summarize numeric ranges of each variable, e.g. the scale of the data.

    Only numeric variables are summarized; string and object arrays are
    skipped. Non-finite values are excluded from the range and reported
    through ``n_nan``.
    """
    summaries: dict[str, dict[str, Any]] = {}
    for var_name, variable in dataset.data_vars.items():
        name = str(var_name)
        values = variable.to_numpy()
        if values.size == 0 or values.dtype.kind not in "biufM":
            continue
        finite = values[np.isfinite(values)] if values.dtype.kind == "f" else values
        entry: dict[str, Any] = {}
        if finite.size:
            entry["min"] = scalar_to_json(finite.min())
            entry["max"] = scalar_to_json(finite.max())
        if values.dtype.kind == "f":
            n_nan = int(np.isnan(values).sum())
            if n_nan:
                entry["n_nan"] = n_nan
        summaries[name] = entry
    return summaries


def scalar_to_json(value: Any) -> Any:
    """Convert a scalar into a JSON-serializable value.

    Handles numpy scalars, pandas timestamps, and datetime objects, which all
    appear depending on how the coordinates were constructed.
    """
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.timedelta64):
        return str(value)
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value
