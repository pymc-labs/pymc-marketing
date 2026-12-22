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
"""An independently trained, read-only view of one SCM fit."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from types import MappingProxyType
from typing import Any, Concatenate, cast

import pandas as pd
import xarray as xr

from pymc_marketing.experimental.terms._diagnostics import Diagnostics
from pymc_marketing.experimental.terms._evaluation import (
    Evaluator,
    _normalize_terms,
    _Term,
)
from pymc_marketing.experimental.terms._scenario import Scenario
from pymc_marketing.experimental.terms._scm import SCM
from pymc_marketing.experimental.terms._snapshot import Aliases, snapshot
from pymc_marketing.terms import Ref


def _forward[**P, R](
    method: Callable[Concatenate[SCM, P], R],
    *,
    inspect_spec: bool = False,
) -> Callable[Concatenate[FittedSCM, P], R]:
    """Share a read-only operation and its signature without exposing a bound mutable SCM."""

    @wraps(method)
    def call(self: FittedSCM, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return method(
            self._specification() if inspect_spec else self._state, *args, **kwargs
        )

    return call


@dataclass(frozen=True, init=False, eq=False, repr=False)
class FittedSCM:
    """One independent fit of a structural model.

    Create with :meth:`SCM.fit_result`. The result owns its specification, training inputs and posterior.
    Rebuilding, refitting or editing the source has no effect on it.
    Use the original expression objects, ``result.terms[name]`` or ``Ref(name)`` to select terms.
    A newly constructed parameter with the same name is not a fitted parameter.
    The mutable PyMC graph is not part of this interface.

    Parameters
    ----------
    source : SCM
        Declaration to snapshot, whether or not it already has a fit.
    data : xarray.Dataset
        Labeled training data, with each equation's own dimensions.
    **kwargs : Any
        Sampling arguments as for :meth:`SCM.fit`.
    """

    __slots__ = ("_aliases", "_state")

    _state: SCM
    _aliases: Aliases

    def __init__(self, source: SCM, data: xr.Dataset, **kwargs: Any) -> None:
        if not isinstance(data, xr.Dataset):
            raise TypeError("Data must be an xarray.Dataset with labeled variables.")
        roots, aliases, bindings = snapshot(source.equations)
        state = SCM(*roots)
        state._builder_bindings = bindings
        # Materialize any borrowed lazy inputs before the training build takes
        # its owned copy. Do not change the caller's dataset or its file state.
        state.fit(data.copy(deep=False).load(), **kwargs)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_aliases", aliases)

    @property
    def idata(self) -> xr.DataTree:
        """Return a detached inference tree, including posterior and available sampler statistics."""
        return cast(xr.DataTree, self._state.idata).copy(deep=True)

    @property
    def training_data(self) -> xr.Dataset:
        """Return a detached snapshot of the observations, predictors and labels used for this fit."""
        return cast(xr.Dataset, self._state._training_data).copy(deep=True)

    def _specification(self) -> SCM:
        """Guard inspection paths that do not otherwise require a fit."""
        bindings = self._state._builder_bindings
        if bindings is not None:
            bindings.check()
        return self._state

    @property
    def terms(self) -> Mapping[str, Ref]:
        """Return fresh, composable references rather than mutable nodes of the private graph."""
        return MappingProxyType(
            {name: Ref(name) for name in self._specification().terms}
        )

    @property
    def inputs(self) -> tuple[str, ...]:
        """Return the declared predictor names."""
        return self._specification().inputs

    @property
    def outputs(self) -> tuple[str, ...]:
        """Return the root equation names."""
        return self._state.outputs

    @property
    def parameters(self) -> tuple[str, ...]:
        """Return names of the free variables of this fit."""
        return self._state.parameters

    @property
    def deterministics(self) -> tuple[str, ...]:
        """Return the fitted deterministic variable names."""
        return self._state.deterministics

    @property
    def required_history(self) -> int:
        """Return the largest declared lookback, zero for a graph without memory."""
        return self._specification().required_history

    @property
    def diagnostics(self) -> Diagnostics:
        """Inspect the sampler and predictive errors for this fit alone."""
        return self._state.diagnostics

    describe = _forward(SCM.describe, inspect_spec=True)
    graph = _forward(SCM.graph, inspect_spec=True)
    prediction_template = _forward(SCM.prediction_template)
    validate_prediction = _forward(SCM.validate_prediction)
    sample_posterior_predictive = _forward(SCM.sample_posterior_predictive)
    check_serializable = _forward(SCM.check_serializable, inspect_spec=True)
    save = _forward(SCM.save)

    def _evaluation_source(
        self, terms: _Term | Mapping[str, _Term]
    ) -> tuple[SCM, dict[str, _Term]]:
        """Rebind original identities, including inside newly composed expressions."""
        named = _normalize_terms(terms)
        # A dead weak reference is not an alias: Python can recycle its id.
        memo = {
            key: owned
            for key, (original, owned) in self._aliases.items()
            if original() is not None
        }
        return self._state, deepcopy(named, memo)

    @wraps(SCM.compile)
    def compile(
        self,
        terms: _Term | Mapping[str, _Term],
        data: xr.Dataset | Scenario | None = None,
        *,
        dates: pd.DatetimeIndex | None = None,
        history: xr.Dataset | None = None,
        continuation: xr.Dataset | None = None,
        vary: Sequence[str] | None = None,
    ) -> Evaluator:
        """Compile selected terms against this fit's parameter identities and draw pairs."""
        state, bound = self._evaluation_source(terms)
        return state.compile(
            bound,
            data,
            dates=dates,
            history=history,
            continuation=continuation,
            vary=vary,
        )
