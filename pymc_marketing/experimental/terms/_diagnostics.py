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
"""Posterior and predictive diagnostics at the original training labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import xarray as xr
from pymc.backends.arviz import (
    apply_function_over_dataset,
    coords_and_dims_for_inferencedata,
)
from pymc.model.transform import remove_value_transforms
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import _diagnostic_stats as stats
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._integrity import _validate_posterior
from pymc_marketing.experimental.terms._selection import Selection
from pymc_marketing.terms._graph import Binding

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._scm import SCM


class Diagnostics:
    """Examine a joint fit or an individual measured equation, without changing the fit.

    Access through ``scm.diagnostics``. Predictive checks draw new observations at the
    training inputs, rather than assuming a likelihood has a particular mean parameter.
    """

    def __init__(self, model: SCM) -> None:
        self._model = model

    def _fit(self) -> xr.DataTree:
        self._model._check_fitted("diagnostics")
        return cast(xr.DataTree, self._model.idata)

    def _observed(self, equation: str | None) -> dict[str, Binding]:
        observed = {
            binding.name: binding
            for binding in self._model._bindings.values()
            if binding.observed is not None
        }
        if equation is None:
            return observed
        (name,) = self._model._condition_names((equation,))
        return {name: observed[name]}

    def summary(
        self, var_names: str | Sequence[str] | None = None, **kwargs: Any
    ) -> pd.DataFrame | xr.Dataset:
        """Summarize posterior draws with ArviZ.

        Parameters
        ----------
        var_names : str or sequence of str, optional
            Posterior variables to summarize. By default include all stored variables.
        **kwargs : Any
            Additional arguments to ``arviz.summary``, such as ``kind`` or ``fmt``.

        Returns
        -------
        pandas.DataFrame or xarray.Dataset
            ArviZ summaries in the requested format.
        """
        return stats.summary(self._fit(), var_names, **kwargs)

    def check(
        self, var_names: str | Sequence[str] | None = None
    ) -> stats.DiagnosticReport:
        """Inspect chain diagnostics and available sampler statistics.

        Parameters
        ----------
        var_names : str or sequence of str, optional
            Posterior variables for effective sample sizes and R-hat.

        Returns
        -------
        DiagnosticReport
            Labeled estimates and sampler counts. Missing metrics are not a passing check.
        """
        return stats.check(self._fit(), var_names)

    def log_likelihood(
        self, equation: str | None = None, *, progressbar: bool = False
    ) -> xr.Dataset:
        """Compute unsummed conditional log densities without extending the inference data.

        Parameters
        ----------
        equation : str, optional
            Observed equation or unique observation name. Defaults to all observed equations.
        progressbar : bool, default False
            Show PyMC's progress while evaluating posterior draws.

        Returns
        -------
        xarray.Dataset
            One array per equation with chain, draw and likelihood batch dimensions.
            A multivariate event contributes one density, not one per coordinate.

        Notes
        -----
        A marginalized state-space likelihood cannot be split into equation-wise scores.
        Select an ordinary equation instead. A pointwise density alone does not justify
        treating observations as independent units for cross-validation.
        """
        idata = self._fit()
        selected = self._observed(equation)
        context = cast(SCMContext, self._model._context)
        for factor, members in context.joint_factors.items():
            if affected := selected.keys() & set(members):
                raise ValueError(
                    f"Equations {sorted(affected)} belong to the joint marginalized likelihood "
                    f"{factor!r}. Select an ordinary observed equation for pointwise scores."
                )
        posterior = stats.posterior(idata)
        _validate_posterior(context.model, posterior)
        # PyMC's compute_log_likelihood labels results by dropping trailing event
        # axes. In a dims-native SCM the event can be first, even when its size
        # equals a batch size. Use the actual named axes of the logp graph instead.
        model = remove_value_transforms(context.model)
        factors = cast(
            list[XTensorVariable],
            model.logp(vars=[model[name] for name in selected], sum=False),
        )
        dims = {
            name: list(factor.dims)
            for name, factor in zip(selected, factors, strict=True)
        }
        coords, _ = coords_and_dims_for_inferencedata(model)
        dtypes = {value.name: value.dtype for value in model.value_vars}
        return apply_function_over_dataset(
            model.compile_fn(
                factors, inputs=model.value_vars, on_unused_input="ignore"
            ),
            posterior[list(dtypes)].astype(dtypes, copy=False),
            output_var_names=list(selected),
            coords=coords,
            dims=dims,
            progressbar=progressbar,
        )

    def prior_predictive(
        self, equation: str | None = None, *, draws: int = 500, **kwargs: Any
    ) -> xr.Dataset:
        """Simulate measured outcomes from the prior on the fitted input grid.

        Parameters
        ----------
        equation : str, optional
            Observed equation or unique observation name. Defaults to all observed equations.
        draws : int, default 500
            Number of prior draws.
        **kwargs : Any
            Additional sampling options, such as ``random_seed``.

        Returns
        -------
        xarray.Dataset
            Prior predictive samples, with no conditioning on measurements.
        """
        self._fit()
        selected = self._observed(equation)
        result = self._model.sample_prior_predictive(
            cast(xr.Dataset, self._model._training_data),
            var_names=list(selected),
            draws=draws,
            **kwargs,
        )
        return result["prior_predictive"].to_dataset()

    def posterior_predictive(
        self, equation: str | None = None, *, conditional: bool = False, **kwargs: Any
    ) -> xr.Dataset:
        """Simulate measurements at the original inputs without prepending history.

        Parameters
        ----------
        equation : str, optional
            Observed equation or unique observation name. Defaults to all observed equations.
        conditional : bool, default False
            For one selected equation, hold its upstream measurements at their observed values.
            Otherwise generate the upstream outcomes too, propagating their uncertainty.
        **kwargs : Any
            Additional sampling options, such as ``random_seed``.

        Returns
        -------
        xarray.Dataset
            Predictive draws keyed by model equation name.
        """
        stats.posterior(self._fit())
        selected = self._observed(equation)
        held: tuple[str, ...] = ()
        if conditional:
            if equation is None:
                raise ValueError(
                    "Select one observed equation for a conditional predictive check."
                )
            held = tuple(
                binding.name
                for binding in self._model._bindings.values()
                if binding.observed is not None and binding.name not in selected
            )
        # These are model identities, not user selectors. A model name can
        # also be a different equation's observation alias.
        selection = Selection(
            cast(SCMContext, self._model._context),
            self._model._dependencies(),
            list(selected),
            held,
        )
        plan = self._model._prepare_selected(
            cast(xr.Dataset, self._model._training_data),
            selection,
            include_last_observations=False,
        )
        return plan.sample(**kwargs)

    def residuals(
        self, equation: str, *, conditional: bool = True, **kwargs: Any
    ) -> xr.DataArray:
        """Subtract replicated observations from the measured values, draw by draw.

        Parameters
        ----------
        equation : str
            Observed equation or unique observation name.
        conditional : bool, default True
            Hold observed parents fixed to isolate this equation's predictive error.
            Use False for the error of the joint forward simulation.
        **kwargs : Any
            Additional sampling options, such as ``random_seed``.

        Returns
        -------
        xarray.DataArray
            Observed minus predictive draws in original units and predictive dimension order.
        """
        if not isinstance(equation, str):
            raise TypeError("Select one observed equation by name for residuals.")
        draws = self.posterior_predictive(equation, conditional=conditional, **kwargs)
        (name,) = draws.data_vars
        binding = self._observed(equation)[name]
        training = cast(xr.Dataset, self._model._training_data)
        observed, predicted = xr.align(
            training[binding.observed], draws[name], join="exact"
        )
        return (
            (observed.astype(float, copy=False) - predicted)
            .transpose(*predicted.dims)
            .rename(name)
        )
