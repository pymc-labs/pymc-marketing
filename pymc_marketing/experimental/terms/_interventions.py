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
"""Own and align explicit mechanism replacements."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms._data import _align_labels, _dates
from pymc_marketing.terms._graph import Binding, BuildContext

type Assignment = xr.DataArray | float | int


def _numeric(value: xr.DataArray, name: str) -> None:
    if value.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain finite real numeric values.")
    BuildContext._finite(value, name)


def normalize_assignments(
    values: Mapping[str, Assignment] | None, *, copy: bool
) -> dict[str, xr.DataArray]:
    """Validate labels and values, taking ownership only for a persistent scenario."""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError("interventions must map equation names to replacement values.")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Intervention names must be nonempty strings.")
        label = f"Intervention {name!r}"
        if isinstance(value, xr.DataArray):
            array = (
                value.reset_coords(drop=True).copy(deep=True).load() if copy else value
            )
        elif isinstance(
            value, (float, int, np.floating, np.integer)
        ) and not isinstance(value, bool):
            array = xr.DataArray(value)
        else:
            raise TypeError(f"{label} must be a labeled DataArray or a numeric scalar.")
        _numeric(array, label)
        for dim, size in array.sizes.items():
            if (
                not isinstance(dim, str)
                or not dim
                or not size
                or dim not in array.xindexes
                or array.coords[dim].dims != (dim,)
            ):
                raise ValueError(
                    f"{label} dimension {dim!r} needs nonempty, one-dimensional coordinate labels."
                )
            index = array.get_index(dim)
            if dim == Dim.DATE:
                index = _dates(index).as_unit("us")
                array = array.assign_coords({Dim.DATE: index})
            missing = (
                any((codes == -1).any() for codes in index.codes)
                if isinstance(index, pd.MultiIndex)
                else index.hasnans
            )
            if not index.is_unique or missing:
                raise ValueError(
                    f"{label} coordinate {dim!r} must have unique, nonmissing labels."
                )
        result[name] = array
    return result


def _aligned(
    value: xr.DataArray, reference: xr.Dataset, dims: tuple[str, ...], name: str
) -> xr.DataArray:
    if set(value.dims) != set(dims):
        raise ValueError(f"{name} must have dimensions {dims}.")
    if any(dim not in value.xindexes or dim not in reference.xindexes for dim in dims):
        raise ValueError(f"{name} must have matching named coordinates for {dims}.")
    try:
        return _align_labels(value, reference, dims=dims).transpose(*dims)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _check_integer_promotion(pieces: Sequence[xr.Variable], name: str) -> None:
    """Reject integer measurements that would round in the combined floating dtype."""
    dtype = np.result_type(*(piece.dtype for piece in pieces))
    if dtype.kind != "f":
        return

    exact = 1 << (np.finfo(dtype).nmant + 1)
    for piece in pieces:
        if piece.dtype.kind not in "iu":
            continue
        limit = int(np.iinfo(piece.dtype).max) + 1
        if limit <= exact:
            continue
        integers = piece.values
        largest = integers.max()
        if int(largest) <= exact and (
            piece.dtype.kind == "u" or int(integers.min()) >= -exact
        ):
            continue
        # Rounding up to the exclusive upper bound can make a cast back saturate.
        if largest.astype(dtype) >= dtype.type(limit) or not np.array_equal(
            integers.astype(dtype).astype(piece.dtype), integers
        ):
            raise ValueError(
                f"{name} would lose integer precision when combined as {dtype}."
            )


def _prepend(prefix: xr.DataArray, value: xr.DataArray, name: str) -> xr.DataArray:
    """Join windows only when their shared dtype preserves the measurements."""
    _check_integer_promotion([prefix.variable, value.variable], name)
    return xr.concat([prefix, value], dim=Dim.DATE, join="exact")


@dataclass(frozen=True)
class Intervention:
    """A resolved equation replacement and its optional measured history."""

    binding: Binding
    value: xr.DataArray
    history: xr.Dataset | None

    def check_inputs(self, names: Collection[str]) -> None:
        """Reject explicit raw inputs that would bypass this replacement."""
        observed = self.binding.observed
        if observed is not None and observed in names:
            raise ValueError(
                f"Raw input {observed!r} reads the observation assigned by intervention "
                f"{self.binding.name!r}. Use the Equation or Ref to propagate the intervention."
            )

    def align(self, combined: xr.Dataset, history_length: int) -> xr.DataArray:
        """Align to the full scored window, retaining actual measurements in its prefix."""
        binding = self.binding
        name = f"Intervention {binding.name!r}"
        if Dim.DATE not in binding.dims or not history_length:
            return _aligned(self.value, combined, binding.dims, name)

        reported = combined.isel({Dim.DATE: slice(history_length, None)})
        value = _aligned(self.value, reported, binding.dims, name)
        observed = binding.observed
        history_name = f"History for intervention {binding.name!r}"
        if observed is None:
            raise ValueError(
                f"{name} cannot supply measured history for a latent equation."
            )
        if self.history is None or observed not in self.history.data_vars:
            raise ValueError(
                f"{name} requires measured history for observation {observed!r}."
            )
        prefix = _aligned(
            self.history[observed].reset_coords(drop=True),
            combined.isel({Dim.DATE: slice(0, history_length)}),
            binding.dims,
            history_name,
        )
        _numeric(prefix, history_name)
        return _prepend(prefix, value, name)
