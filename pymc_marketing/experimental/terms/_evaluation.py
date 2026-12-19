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
"""Compile selected deterministic terms independently of optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.experimental.terms._binding import (
    _bind_terms,
    _BoundTerms,
    _data_dependencies,
)
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import ModelTerm, Product, Sum
from pymc_marketing.terms._data import _dates

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._scm import SCM

type _Term = ModelTerm | Product | Sum


def _normalize_terms(terms: _Term | Mapping[str, _Term]) -> dict[str, _Term]:
    """Use the same naming and expression rules for scoring and solving."""
    if isinstance(terms, (ModelTerm, Product, Sum)):
        return {"term": terms}
    if not isinstance(terms, Mapping) or not terms:
        raise TypeError(
            "terms must be one deterministic term or a nonempty named mapping of terms."
        )
    if any(
        not isinstance(name, str)
        or not name
        or not isinstance(term, (ModelTerm, Product, Sum))
        for name, term in terms.items()
    ):
        raise TypeError(
            "terms must map nonempty string names to deterministic term expressions."
        )
    return dict(terms)


def _normalize_dates(dates: pd.DatetimeIndex | None) -> pd.DatetimeIndex | None:
    if dates is None:
        return None
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("dates must be a pandas.DatetimeIndex.")
    dates = _dates(dates).as_unit("us")
    if not len(dates) or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("dates must be nonempty, unique, and in increasing order.")
    return dates


def _varying_inputs(required: set[str], vary: Sequence[str] | None) -> set[str]:
    """Resolve the role of each input before looking up fixed scenario values."""
    if vary is None:
        return required
    if (
        isinstance(vary, str)
        or not isinstance(vary, Sequence)
        or any(not isinstance(name, str) for name in vary)
    ):
        raise TypeError("vary must be a sequence of input names.")
    varying = set(vary)
    if len(varying) != len(vary):
        raise ValueError("vary must name each input at most once.")
    if unknown := varying - required:
        raise ValueError(
            f"Unknown varying inputs: {sorted(unknown)}. Available inputs: {sorted(required)}."
        )
    return varying


def _construction_data(
    model: SCM,
    required: set[str],
    dates: pd.DatetimeIndex | None,
    *,
    vary: set[str] | None = None,
) -> xr.Dataset:
    """Recover fitted input shapes; never synthesize values for fixed inputs."""
    training = cast(xr.Dataset, model._training_data)
    if unknown := required.difference(training.variables):
        raise ValueError(
            f"Cannot recover fitted raw inputs {sorted(unknown)}. Supply their labeled data."
        )
    arrays = {}
    for name in sorted(required):
        value = training[name]
        if Dim.DATE in value.dims:
            if dates is None:
                raise ValueError(f"Provide dates for dated input {name!r}.")
            if vary is not None and name not in vary:
                if not dates.isin(training.get_index(Dim.DATE)).all():
                    raise ValueError(
                        f"Supply data for fixed input {name!r} on the requested dates."
                    )
                value = value.sel(date=dates)
            else:
                # Only dimensions and dtype are needed. A varying plan must supply
                # its actual values before any score or objective is evaluated.
                value = value.isel(date=np.arange(len(dates)) % value.sizes[Dim.DATE])
                value = value.assign_coords(date=dates)
        arrays[name] = value
    return xr.Dataset(arrays, coords={} if dates is None else {Dim.DATE: dates})


class Evaluator:
    """Score labeled inputs on the same joint posterior draws, without an objective or solver.

    Create with :meth:`SCM.compile`. Inputs are in the units of the original model.
    Only posterior-dependent outputs carry the ``sample`` index pairing chains and draws.
    """

    def __init__(self, bound: _BoundTerms) -> None:
        self._bound = bound
        bound.compile()

    @property
    def inputs(self) -> xr.Dataset:
        """Return a fresh NaN template of the variables required for each evaluation."""
        return xr.Dataset(
            {
                name: xr.full_like(value, np.nan, dtype=float)
                for name, value in self._bound.templates.items()
            }
        )

    def evaluate(
        self, plan: xr.Dataset | Mapping[str, xr.DataArray] | None = None
    ) -> xr.Dataset:
        """Evaluate one plan without sampling, changing the fit, or solving.

        Parameters
        ----------
        plan : xarray.Dataset or mapping of str to xarray.DataArray, optional
            Exactly the varying inputs with their bound labels. Order may differ; broadcasting is not implicit.
            Omit for a graph with no varying inputs.

        Returns
        -------
        xarray.Dataset
            Selected outputs, excluding any explicit history and including any fixed continuation.
        """
        return self._bound.evaluate({} if plan is None else plan)


def compile_terms(
    model: SCM,
    terms: _Term | Mapping[str, _Term],
    data: xr.Dataset | None,
    *,
    dates: pd.DatetimeIndex | None,
    vary: Sequence[str] | None,
    history: xr.Dataset | None,
    continuation: xr.Dataset | None,
) -> Evaluator:
    """Resolve fitted templates or an explicit dataset, then bind and compile once."""
    model._check_fitted("compiling deterministic terms")
    named = _normalize_terms(terms)
    if data is not None and dates is not None:
        raise ValueError("Supply either data with its coordinates or dates, not both.")
    if continuation is not None and not isinstance(continuation, xr.Dataset):
        raise TypeError("continuation must be a labeled xarray.Dataset.")
    required = _data_dependencies(named, model)
    varying = _varying_inputs(required, vary)
    if data is None:
        if dates is None:
            data = cast(xr.Dataset, model._training_data)
        else:
            data = _construction_data(
                model,
                required,
                _normalize_dates(dates),
                vary=varying,
            )
    return Evaluator(
        _bind_terms(
            model,
            named,
            data,
            history=history,
            continuation=continuation,
            required=required,
            varying=varying,
        )
    )
