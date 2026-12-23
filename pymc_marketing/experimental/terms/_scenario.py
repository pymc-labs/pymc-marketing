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
"""Snapshotted inputs for forward prediction, evaluation and optimization."""

from collections.abc import Mapping, Sequence

import xarray as xr

from pymc_marketing.experimental.terms._interventions import (
    Assignment,
    normalize_assignments,
)
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms._data import validate_dataset


def _names(names: Sequence[str], label: str) -> tuple[str, ...]:
    if (
        isinstance(names, str)
        or not isinstance(names, Sequence)
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise TypeError(f"{label} must be a sequence of input names.")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must name each input at most once.")
    return tuple(names)


def varying_inputs(required: set[str], vary: Sequence[str] | None) -> set[str]:
    """Resolve roles before looking up fixed scenario values."""
    if vary is None:
        return required
    varying = set(_names(vary, "vary"))
    if unknown := varying - required:
        raise ValueError(
            f"Unknown varying inputs: {sorted(unknown)}. Available inputs: {sorted(required)}. "
            "Held observations cannot vary."
        )
    return varying


def callback_data(data: xr.Dataset, source: xr.Dataset) -> xr.Dataset:
    """Restore both input roles without relabeling dimensions or mutating the caller."""
    # A fresh callback and a fitted one can consume the same input under
    # different roles, even within a single scoring expression.
    extra = (data.xindexes.keys() - source.xindexes.keys()).difference(data.dims)
    if extra:
        data = data.drop_indexes(sorted(extra))
    variables = (data.coords.keys() & source.data_vars.keys()).difference(data.dims)
    if variables:
        data = data.reset_coords(sorted(variables))
    if auxiliary := source.coords.keys() & data.data_vars.keys():
        data = data.set_coords(sorted(auxiliary))
    # Alignment operates on dimension indexes only. Rebuild auxiliary
    # lookup indexes from the aligned values, never the source row order.
    for name in (source.xindexes.keys() & data.coords.keys()) - data.xindexes.keys():
        if type(source.xindexes[name]) is xr.indexes.PandasIndex:
            data = data.set_xindex(name)
    return data


def input_role_changed(training: xr.Dataset, data: xr.Dataset, name: str) -> bool:
    """Check the input schema used by a fitted mechanism, independently of row values."""
    return (
        (name in data.coords) != (name in training.coords)
        or (name in data.xindexes) != (name in training.xindexes)
        or (name in data.coords and training[name].dtype != data[name].dtype)
    )


def active_data(data: xr.Dataset, names: set[str], clocks: set[str]) -> xr.Dataset:
    """Keep active values and dimension labels, promoting auxiliary inputs and clocks."""
    return xr.Dataset(
        {
            name: data[name].variable
            for name in sorted((names | clocks).difference(data.dims))
        },
        # A dimension DataArray can carry the original auxiliary coordinates
        # back into the dataset, silently undoing their promotion.
        coords={
            dim: data.coords[dim].variable for dim in data.dims if dim in data.coords
        },
    )


class Scenario:
    """Share one labeled input window across prediction, scoring and optimization.

    Parameters
    ----------
    data : xarray.Dataset
        Values to predict or score, including fixed controls and observations to hold.
        Every dimension has explicit labels. No particular dimension is required.
    vary : sequence of str, optional
        Selected raw inputs that each plan supplies or that an optimizer may change.
        Auxiliary coordinates can supply decision values, but dimension labels must stay fixed.
        By default all active predictors vary, except held observations. Use ``()`` to fix all.
        Prediction uses the actual values in ``data`` regardless of this choice.
    history : xarray.Dataset, optional
        Preceding dated inputs and any measured upstream equations needed for history.
        These rows are fixed and excluded from the result. No training rows are added automatically.
    continuation : xarray.Dataset, optional
        Subsequent dated inputs. These rows are fixed and included in the result, but never allocated.
    condition_on : sequence of str, default ()
        Observed equation or observation names.
        Use supplied measurements instead of generating them, without updating posterior draws.
    interventions : mapping of str to scalar or xarray.DataArray, optional
        Replace each named equation's mechanism with an explicit value or a policy evaluated by the caller.
        Scalars require scalar equations.
        Arrays must label all target dimensions, including any continuation dates but not history.
        A dated replacement with history requires the measured prefix in ``history``.
        Use the equation or ``Ref`` to read a replacement, not a raw observation column.
        Neither replacements nor holds update the posterior or identify a causal effect.
        Explicitly modeled undated latents can retain fitted information about measured outcomes.

    Notes
    -----
    The scenario owns its inputs. To change the window, construct another scenario.
    Each consumer validates only the mechanisms it selects, including any cadence requirements.
    """

    def __init__(
        self,
        data: xr.Dataset,
        *,
        vary: Sequence[str] | None = None,
        history: xr.Dataset | None = None,
        continuation: xr.Dataset | None = None,
        condition_on: Sequence[str] = (),
        interventions: Mapping[str, Assignment] | None = None,
    ) -> None:
        data = validate_dataset(data)
        self._interventions = normalize_assignments(interventions, copy=True)
        self._vary = None if vary is None else _names(vary, "vary")
        self._condition_on = _names(condition_on, "condition_on")
        if self._vary is not None:
            varying = set(self._vary)
            if missing := varying.difference(data.variables):
                raise ValueError(
                    f"Scenario data are missing varying inputs: {sorted(missing)}."
                )
            if labels := varying.intersection(data.dims):
                raise ValueError(f"Dimension coordinates {sorted(labels)} cannot vary.")
        self._data = data.copy(deep=True).load()
        self._history = self._window(history, before=True)
        self._continuation = self._window(continuation, before=False)

    def _window(self, window: xr.Dataset | None, *, before: bool) -> xr.Dataset | None:
        if window is None:
            return None
        window = validate_dataset(window)
        if Dim.DATE not in window.dims or Dim.DATE not in self._data.dims:
            raise ValueError(
                "History and continuation require a labeled date axis in both windows."
            )
        first, second = (window, self._data) if before else (self._data, window)
        if first.get_index(Dim.DATE)[-1] >= second.get_index(Dim.DATE)[0]:
            raise ValueError(
                "History, scenario and continuation dates must be ordered and disjoint."
            )
        return window.copy(deep=True).load()

    @property
    def data(self) -> xr.Dataset:
        """Return a detached copy of the base inputs."""
        return self._data.copy(deep=True)

    @property
    def vary(self) -> tuple[str, ...] | None:
        """Return explicit plan-input names, or None to infer them from the selection."""
        return self._vary

    @property
    def history(self) -> xr.Dataset | None:
        """Return a detached copy of the fixed, unscored prefix if supplied."""
        return None if self._history is None else self._history.copy(deep=True)

    @property
    def continuation(self) -> xr.Dataset | None:
        """Return a detached copy of the fixed, scored suffix if supplied."""
        return (
            None if self._continuation is None else self._continuation.copy(deep=True)
        )

    @property
    def condition_on(self) -> tuple[str, ...]:
        """Return the selectors of observations held at supplied values."""
        return self._condition_on

    @property
    def interventions(self) -> dict[str, xr.DataArray]:
        """Return independent copies of the structural assignments."""
        return {
            key: value.copy(deep=True) for key, value in self._interventions.items()
        }
