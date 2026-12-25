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
"""Combine fixed date windows for prediction and deterministic scoring."""

from numbers import Integral

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.experimental.terms._interventions import _check_integer_promotion
from pymc_marketing.experimental.terms._temporal import check_cadence, fitted_cadence
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms._data import _align_labels, validate_dataset
from pymc_marketing.terms._graph import BuildContext


def _window_dataset(
    data: xr.Dataset,
    base: xr.Dataset,
    required: set[str],
    clocks: set[str],
    *,
    prefix: bool,
    project: bool,
    measured: set[str],
    observations: set[str],
) -> xr.Dataset:
    """Validate the dates and variables of one supplied window."""
    # Auxiliary coordinates can supply fixed values, as in the base window.
    missing = required.difference(data.variables)
    static = set()
    kind = "History" if prefix else "Continuation"
    if prefix or project:
        if missing:
            raise ValueError(
                f"{kind} is missing date-indexed inputs: {sorted(missing)}."
            )
        static = (set(base.data_vars) - required).intersection(data.variables)
    else:
        named_coords = set(data.coords).intersection(set(base.data_vars) | measured)
        extra = (set(data.data_vars) | named_coords) - required
        if missing or extra:
            raise ValueError(
                f"Continuation requires exactly the date-indexed inputs {sorted(required)}; "
                f"missing {sorted(missing)}, extra {sorted(extra)}."
            )

    names = required | static | ({Dim.DATE} & set(data.coords))
    window = validate_dataset(data[sorted(names)])
    if Dim.DATE not in window.dims:
        if prefix:
            raise ValueError("History must contain labeled dates.")
        raise ValueError("Continuation data must contain labeled dates.")
    dates = window.get_index(Dim.DATE)
    decided = base.get_index(Dim.DATE)
    if prefix and dates[-1] >= decided[0]:
        raise ValueError("History dates must strictly precede scenario dates.")
    if not prefix and dates[0] <= decided[-1]:
        raise ValueError("Continuation dates must strictly follow scenario dates.")
    for name in sorted(static):
        template = base[name]
        value = _window_input(
            window[name],
            template,
            name,
            kind=kind,
            clock=name in clocks,
            observation=name in observations,
        )
        if not value.variable.equals(template.variable):
            raise ValueError(
                f"Static {kind.lower()} input {name!r} must match scenario data."
            )
    return window


def _window_input(
    value: xr.DataArray,
    template: xr.DataArray,
    name: str,
    *,
    kind: str,
    clock: bool,
    observation: bool,
) -> xr.DataArray:
    """Validate the original values and restore the expected dimension and label order."""
    if set(value.dims) != set(template.dims):
        raise ValueError(f"{kind} input {name!r} must have dimensions {template.dims}.")
    reorder = [
        dim
        for dim in template.dims
        if dim != Dim.DATE and not value.get_index(dim).equals(template.get_index(dim))
    ]
    if reorder:
        # Only dimension labels govern alignment. Auxiliary lookup indexes
        # are rebuilt on the completed window from its ordered values.
        if extra := value.xindexes.keys() - set(value.dims):
            value = value.drop_indexes(sorted(extra))
        value = _align_labels(value, template, dims=reorder)
    if value.dims != template.dims:
        value = value.transpose(*template.dims)
    if observation:
        BuildContext._finite(value, name)
    elif clock and template.dtype.kind == "M":
        if value.dtype.kind != "M" or np.isnat(value.values).any():
            raise ValueError(f"Time reference {name!r} needs finite datetime values.")
    else:
        # Validate before concatenating. Keep the builder's typed coordinate
        # separate from the floating view a numeric Data node will register.
        BuildContext._canonical_input(value, name)
    return value


def _zero_continuation(
    training: xr.Dataset,
    base: xr.Dataset,
    dated: set[str],
    count: int,
    *,
    clocks: set[str],
    observations: set[str],
) -> xr.Dataset:
    """Generate a dated, zero-valued suffix for legacy integer carryover."""
    if fixed_clocks := dated & clocks:
        raise ValueError(
            f"Carryover requires explicit values for fixed GP time references {sorted(fixed_clocks)}. "
            "Supply a carryover dataset instead of an integer."
        )
    if held := dated & observations:
        raise ValueError(
            f"Carryover requires explicit values for held observations {sorted(held)}. "
            "Supply a carryover dataset instead of an integer."
        )
    frequency = fitted_cadence(training)
    check_cadence(training, base, frequency)
    dates = pd.date_range(
        base.get_index(Dim.DATE)[-1], periods=int(count) + 1, freq=frequency
    )[1:].as_unit("us")
    nondate = {dim for name in dated for dim in base[name].dims if dim != Dim.DATE}
    return xr.Dataset(
        {
            name: (
                base[name].dims,
                np.zeros(
                    tuple(
                        count if dim == Dim.DATE else base.sizes[dim]
                        for dim in base[name].dims
                    ),
                    dtype=base[name].dtype,
                ),
            )
            for name in sorted(dated)
        },
        coords={**{dim: base.coords[dim] for dim in nondate}, Dim.DATE: dates},
    )


def combine_windows(
    training: xr.Dataset,
    base: xr.Dataset,
    *,
    history: xr.Dataset | None,
    continuation: int | xr.Dataset | None,
    clocks: set[str],
    observations: set[str],
    measured: set[str],
    predictors: set[str],
    project: bool,
) -> tuple[xr.Dataset, int]:
    """
    Combine the dated portions of a scenario, leaving static variables unchanged.

    Parameters
    ----------
    training : xr.Dataset
        Fitted data, providing the schema for measured history and the cadence for an integer suffix.
    base : xr.Dataset
        Validated, aligned inputs, fixed clocks and held observations for the base window.
    history : xr.Dataset or None
        Optional preceding window, including any required measured values.
    continuation : int, xr.Dataset or None
        Optional following window, or the number of zero-valued rows for legacy carryover.
    clocks : set of str
        Fixed clock names, including dimension coordinates when used as clocks.
    observations : set of str
        Held observations needed in every window where they are dated.
    measured : set of str
        Observations from generated equations that are read only in the historical prefix.
    predictors : set of str
        Columns used as numeric inputs, even when also supplied as held observations.
    project : bool
        Select only active columns from a shared Scenario. Standalone suffixes require exact columns.

    Returns
    -------
    xr.Dataset
        Combined windows in chronological order.
    int
        Number of rows in the historical prefix.
    """
    if history is not None and not isinstance(history, xr.Dataset):
        raise TypeError("History must be an xarray.Dataset.")
    if continuation is not None and not isinstance(continuation, xr.Dataset):
        if (
            isinstance(continuation, bool)
            or not isinstance(continuation, Integral)
            or continuation < 0
        ):
            raise ValueError(
                "Carryover must be a nonnegative integer or an xarray.Dataset."
            )
        if not continuation:
            continuation = None
    if history is None and continuation is None:
        return base, 0
    if Dim.DATE not in base.dims:
        if history is not None:
            raise ValueError("History requires a date-indexed scenario.")
        raise ValueError("Continuation requires labeled scenario dates.")

    dated = {name for name, value in base.data_vars.items() if Dim.DATE in value.dims}
    windows = []
    prefix = None
    measured_only = set()
    if history is not None:
        measured_only = {
            name for name in measured - dated if Dim.DATE in training[name].dims
        }
        prefix = _window_dataset(
            history,
            base,
            dated | measured_only,
            clocks,
            prefix=True,
            project=project,
            measured=measured,
            observations=observations,
        )
        windows.append(("History", prefix))
    windows.append(("Base", base))
    if isinstance(continuation, xr.Dataset):
        suffix = _window_dataset(
            continuation,
            base,
            dated,
            clocks,
            prefix=False,
            project=project,
            measured=measured,
            observations=observations,
        )
        windows.append(("Continuation", suffix))
    elif continuation is not None:
        suffix = _zero_continuation(
            training,
            base,
            dated,
            int(continuation),
            clocks=clocks,
            observations=observations,
        )
        windows.append(("Continuation", suffix))

    dates = np.concatenate([window[Dim.DATE].values for _, window in windows])
    coords = {
        name: coord for name, coord in base.coords.items() if Dim.DATE not in coord.dims
    }
    coords[Dim.DATE] = xr.DataArray(dates, dims=Dim.DATE)
    arrays = {name: value.variable for name, value in base.data_vars.items()}
    for name in sorted(dated):
        template = base[name]
        pieces = [
            template.variable
            if window is base
            else _window_input(
                window[name],
                template,
                name,
                kind=kind,
                clock=name in clocks,
                observation=name in observations,
            ).variable
            for kind, window in windows
        ]
        if name in observations and name in predictors:
            # A measurement can also be read as a predictor. Validate each original
            # integer array before concatenation can promote it to a float.
            for piece in pieces:
                BuildContext._canonical_input(xr.DataArray(piece), name)
        elif name in observations:
            _check_integer_promotion(pieces, f"Held observation {name!r}")
        arrays[name] = xr.Variable.concat(pieces, dim=Dim.DATE)
    if prefix is not None:
        for name in sorted(measured_only):
            value = _window_input(
                prefix[name],
                training[name],
                name,
                kind="History",
                clock=False,
                observation=True,
            )
            for dim in value.dims:
                if dim != Dim.DATE and dim not in coords:
                    coords[dim] = value.coords[dim]
            value = value.reset_coords(drop=True)
            # Future slots are unused. Keep integer prefixes exact instead of promoting them to float for NaN.
            if value.dtype.kind in "biu":
                value = value.reindex({Dim.DATE: dates}, fill_value=value.dtype.type(0))
            else:
                value = value.reindex({Dim.DATE: dates})
            arrays[name] = value.variable
    history_length = 0 if prefix is None else prefix.sizes[Dim.DATE]
    return xr.Dataset(arrays, coords=coords, attrs=base.attrs), history_length
