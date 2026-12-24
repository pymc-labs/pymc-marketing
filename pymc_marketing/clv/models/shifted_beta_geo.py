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
"""Shifted Beta Geometric model."""

from collections.abc import Sequence

import arviz_stats as az
import numpy as np
import pandas as pd
import pymc as pm
import xarray
from arviz_stats.utils import ELPDData
from pymc_extras.prior import Prior
from scipy.special import gammaln, hyp2f1

from pymc_marketing.clv._aggregation import (
    UNIQUE_DIM,
    UNWEIGHTED_ATTR,
    AggregatedObservations,
    aggregate_observations,
    customer_loo,
    identity_aggregation,
)
from pymc_marketing.clv.distributions import CensoredShiftedBetaGeometric
from pymc_marketing.clv.models import CLVModel
from pymc_marketing.clv.utils import to_xarray
from pymc_marketing.model_config import ModelConfig
from pymc_marketing.names.clv import Col, Dim, Var

__all__ = ["ShiftedBetaGeoModel"]


class ShiftedBetaGeoModel(CLVModel):
    """Shifted Beta Geometric (sBG) model for customers renewing contracts over discrete time periods.

    The sBG model has the following assumptions:

    * Dropout probabilities for each cohort are Beta-distributed with hyperparameters ``alpha`` and ``beta``.
    * Cohort retention rates change over time due to customer heterogeneity.
    * Customers in the same cohort began their contract in the same time period.

    This model requires data to be summarized by *recency*, *T*, and *cohort* for each customer.
    Modeling assumptions require *1 <= recency <= T*, and *T >= 2*.

    First introduced by Fader & Hardie in [1]_, with additional expressions and enhancements
    described in [2]_ and [3]_.

    Parameters
    ----------
    data : ~pandas.DataFrame
        DataFrame containing the following columns:

        - ``customer_id``: Unique customer identifier.
        - ``recency``: Time period of last contract renewal. It should equal ``T`` for
          active customers.
        - ``T``: Max observed time period in the cohort. All customers in a given cohort
          share the same value for ``T``.
        - ``cohort``: Customer cohort label.
        - Any columns listed in ``dropout_covariate_cols`` when using covariates.
        - ``weight`` (optional): Strictly positive number of customers each row stands
          for, for data that is already aggregated (for example the output of
          ``survival_counts_to_sbg_data``). Its presence turns aggregation on.

    model_config : dict, optional
        Dictionary of model prior parameters:

        - ``alpha``: Prior or None (cohort-level). Shape parameter of dropout process.
          Default is ``phi * kappa`` when ``alpha`` is not provided directly.
        - ``beta``: Prior or None (cohort-level). Shape parameter of dropout process.
          Default is ``(1 - phi) * kappa`` when ``beta`` is not provided directly.
        - ``phi``: Prior for pooling if ``alpha`` and ``beta`` are not provided directly;
          default ``Prior("Uniform", lower=0, upper=1, dims="cohort")``.
        - ``kappa``: Prior for pooling if ``alpha`` and ``beta`` are not provided directly;
          default ``Prior("Pareto", alpha=1, m=1, dims="cohort")``.
        - ``dropout_coefficient``: Prior for covariate coefficients; default
          ``Prior("Normal", mu=0, sigma=1)``.
        - ``dropout_covariate_cols``: Sequence[str]. Column names for customer-level,
          time-invariant covariates; default ``[]``.
        - ``aggregate``: bool. Evaluate the likelihood once per unique
          ``(cohort, recency, T, *dropout_covariate_cols)`` row, weighted by the number
          of customers sharing it, instead of once per customer; default ``False``.
          The posterior is identical and the likelihood cost stops growing with the
          number of customers. See Notes.
    sampler_config : dict, optional
        Dictionary of sampler parameters. Defaults to *None*.

    References
    ----------
    .. [1] Fader, P. S., & Hardie, B. G. (2007). "How to project customer retention."
       Journal of Interactive Marketing, 21(1), 76-90.
       `PDF <https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf>`_
    .. [2] Fader, P. S., & Hardie, B. G. (2010). "Customer-Base Valuation in a
       Contractual Setting: The Perils of Ignoring Heterogeneity." Marketing Science,
       29(1), 85-93.
       `PDF <https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_contractual_mksc_10.pdf>`_
    .. [3] Fader, P., & Hardie, B. (2007). "Incorporating Time-Invariant Covariates into
       the Pareto/NBD and BG/NBD Models."
       `Note 019 <https://www.brucehardie.com/notes/019/time_invariant_covariates.pdf>`_

    Notes
    -----
    **Aggregated likelihood.** With ``aggregate=True`` (or a ``weight`` column) the
    observed variable ``dropout`` and ``observed_data["dropout"]`` are indexed by a
    ``unique_obs`` dimension (one entry per unique row) instead of ``customer_id``,
    and the row counts are stored as ``pm.Data("weights")``. Everything else keeps the
    ``customer_id`` dimension: ``model.data`` and the ``fit_data`` group stay customer
    level and every ``expected_*`` method returns one value per customer. In the
    covariate branch the per-customer ``alpha`` and ``beta`` deterministics are not
    registered when aggregating; predictions rebuild them from ``alpha_scale``,
    ``beta_scale`` and the coefficients. ``model.aggregation`` exposes the unique rows,
    their weights and the inverse map. Customer-level covariates work as long as they
    are categorical or otherwise repeated across customers; continuous covariates defeat
    aggregation and trigger a warning.

    **Cross-validation.** Use :meth:`loo` (or :meth:`compute_log_likelihood`) rather
    than ``az.loo`` on the ``idata``: PyMC stores ``weights * logp`` per unique row, so
    ``az.loo`` on an aggregated fit is leave-one-*configuration*-out. :meth:`loo`
    returns the exact customer-level result, comparable across aggregated and
    customer-level fits in ``az.compare``.

    **Posterior predictive.** ``pm.sample_posterior_predictive`` on an aggregated model
    draws one ``recency`` per unique row and ignores the weights; it is not a
    customer-level predictive sample.

    Example:
    --------
    Required `data` format:

        +-------------+----------+-----+-------------+--------------------+----------------------+
        | customer_id | recency  | T   | cohort      | discrete_covariate | continuous_covariate |
        +=============+==========+=====+=============+====================+======================+
        | 1           | 8        | 8   | 2025-02     | 1                  | 2.172                |
        +-------------+----------+-----+-------------+--------------------+----------------------+
        | 2           | 1        | 5   | 2025-04     | 0                  | 1.234                |
        +-------------+----------+-----+-------------+--------------------+----------------------+
        | 3           | 4        | 5   | 2025-04     | 1                  | 2.345                |
        +-------------+----------+-----+-------------+--------------------+----------------------+

    Example usage:

    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.clv import ShiftedBetaGeoModel

        model = ShiftedBetaGeoModel(
            model_config={
                "alpha": Prior("HalfNormal", sigma=10),
                "beta": Prior("HalfStudentT", nu=4, sigma=10),
            },
            sampler_config={
                "draws": 1000,
                "tune": 1000,
                "chains": 4,
                "cores": 4,
                "nuts_kwargs": {"target_accept": 0.95},
            },
        )

        # Fit model quickly to large datasets via Maximum a Posteriori
        model.fit(method="map")
        model.fit_summary()

        # Use 'mcmc' for more informative predictions and reliable performance on smaller datasets
        model.fit(data=data,method="mcmc")
        model.fit_summary()

        # Millions of customers: weight unique (cohort, recency, T) rows instead
        model_large = ShiftedBetaGeoModel(model_config={"aggregate": True})
        model_large.fit(data=data, method="mcmc")
        model_large.loo()  # customer-level PSIS-LOO, usable in az.compare

        # Predict probability customers are still active
        expected_alive_probability = model.expected_probability_alive(
            active_customers,
            future_t=0,
        )

        # Predict retention rate for a specific cohort
        cohort_name = "2025-02-01"

        expected_alive_probability = model.expected_retention_rate(
            future_t=0,
        ).sel(cohort=cohort_name)

        # Predict expected remaining lifetime for all customers with a 5% discount rate
        expected_alive_probability = model.expected_residual_lifetime(
            discount_rate=0.05,
        )

        # Predict expected retention elasticity for all customers in a specific cohort
        expected_alive_probability = model.expected_retention_elasticity(
            discount_rate=0.05,
        ).sel(cohort=cohort_name)

        # Example with customer-level covariates
        model_with_covariates = ShiftedBetaGeoModel(
            ),
            model_config={
                "dropout_coefficient": Prior("Normal", mu=0, sigma=2),
                "dropout_covariate_cols": ["covariate1", "covariate2"],
            },
        )
        model_with_covariates.fit(data=covariate_data, method="demz")
    """

    _model_type = "Shifted Beta-Geometric"
    _skipped_config_keys = {"alpha", "beta"}

    def __init__(
        self,
        *,
        model_config: ModelConfig | None = None,
        sampler_config: dict | None = None,
    ):
        super().__init__(
            model_config=model_config,
            sampler_config=sampler_config,
        )

    def _validate_cohorts(
        self,
        data: pd.DataFrame,
        check_pred_data: bool = False,
        check_param_dims: Sequence[str] | None = None,
    ):
        """Validate cohort parameter dims, T homogeneity, and if provided in external data."""
        if check_pred_data:
            # Validate cohorts in external prediction data match any or all cohorts used to fix model.
            cohorts_present = pd.Index(data[Col.COHORT].unique())
            cohorts_present = cohorts_present.intersection(pd.Index(self.cohorts))
            if len(cohorts_present) == 0:
                raise ValueError(
                    "Cohorts in prediction data do not match cohorts used to fit the model."
                )
            return cohorts_present
        else:
            # Validate T is homogeneous within each cohort
            t_per_cohort = data.groupby(Col.COHORT)[Col.T].nunique()
            non_homogeneous_cohorts = t_per_cohort[t_per_cohort > 1]
            if len(non_homogeneous_cohorts) > 0:
                cohort_names = ", ".join(
                    map(str, non_homogeneous_cohorts.index.tolist())
                )
                raise ValueError(
                    f"T must be homogeneous within each cohort. "
                    f"The following cohorts have multiple T values: {cohort_names}"
                )
            if check_param_dims is not None:
                # Validate provided Priors specify dims="cohort"
                for key in check_param_dims:
                    prior = self.model_config.get(key)
                    if isinstance(prior, Prior):
                        # Normalize dims to a tuple of strings for comparison
                        dims = prior.dims
                        if isinstance(dims, str):
                            dims_tuple = (dims,)
                        else:
                            dims_tuple = tuple(dims) if dims is not None else tuple()

                        if Dim.COHORT not in dims_tuple:
                            raise ValueError(
                                f"ModelConfig Prior for '{key}' must include dims=\"cohort\". "
                                f'Got dims={prior.dims!r}. Example: Prior("HalfFlat", dims="cohort").'
                            )

    @property
    def default_model_config(self) -> ModelConfig:
        """Default model configuration."""
        return {
            # Cohort-level hierarchical defaults (no covariates)
            "phi": Prior("Uniform", lower=0, upper=1, dims=Dim.COHORT),
            "kappa": Prior("Pareto", alpha=1, m=1, dims=Dim.COHORT),
            "dropout_coefficient": Prior("Normal", mu=0, sigma=1),
            "dropout_covariate_cols": [],
            "aggregate": False,
        }

    @property
    def dropout_covariate_cols(self) -> list[str]:
        """Dropout covariate column names from model_config."""
        return list(self.model_config.get("dropout_covariate_cols", []))

    @property
    def cohorts(self) -> np.ndarray | pd.api.extensions.ExtensionArray:
        """Unique cohort values from data."""
        if not hasattr(self, "data") or self.data is None:
            raise AttributeError(
                "cohorts not available. Call build_model(data=...) first."
            )
        return self.data[Col.COHORT].unique()

    @property
    def cohort_idx(self) -> np.ndarray:
        """Cohort indices for each customer."""
        if not hasattr(self, "data") or self.data is None:
            raise AttributeError(
                "cohort_idx not available. Call build_model(data=...) first."
            )
        return pd.Categorical(self.data[Col.COHORT], categories=self.cohorts).codes

    @property
    def aggregation(self) -> AggregatedObservations:
        """Likelihood rows, their weights and the map back to customers.

        With ``aggregate=False`` and no ``weight`` column every customer is its own row
        with weight ``1``. Otherwise rows are the unique ``(cohort, recency, T, *covariates)``
        combinations and ``weights`` counts the customers (or sums ``weight``) in each.
        """
        if getattr(self, "_aggregation", None) is None:
            raise AttributeError(
                "aggregation not available. Call build_model(data=...) first."
            )
        return self._aggregation

    def _validate_data(self, data: pd.DataFrame) -> None:
        """Validate Shifted Beta-Geometric-specific data requirements."""
        self._validate_cols(
            data,
            required_cols=[
                Col.CUSTOMER_ID,
                Col.RECENCY,
                Col.T,
                Col.COHORT,
                *self.dropout_covariate_cols,
            ],
            must_be_unique=[Col.CUSTOMER_ID],
        )

        if (data[Col.RECENCY] < 1).any():
            raise ValueError("Column recency must be at least 1")
        if (data[Col.RECENCY] > data[Col.T]).any():
            raise ValueError("recency cannot be greater than T")
        if (data[Col.T] < 2).any():
            raise ValueError("Column T must be at least 2")

        self._validate_cohorts(data, check_param_dims=("alpha", "beta"))

    def _aggregate(self, data: pd.DataFrame) -> tuple[AggregatedObservations, str]:
        """Choose the likelihood rows and their dimension name.

        Aggregation is used when ``model_config["aggregate"]`` is set or when ``data``
        carries a ``weight`` column (already aggregated input).
        """
        key_cols = (Col.COHORT, Col.RECENCY, Col.T, *self.dropout_covariate_cols)
        weight_col = "weight" if "weight" in data.columns else None
        if self.model_config["aggregate"] or weight_col is not None:
            return aggregate_observations(data, key_cols, weight_col), UNIQUE_DIM
        return identity_aggregation(data, key_cols), Dim.CUSTOMER_ID

    def build_model(self, data: pd.DataFrame) -> None:  # type: ignore[override]
        """Build the model.

        Parameters
        ----------
        data : pd.DataFrame
            Input data with customer_id, recency, T, and cohort columns, plus the
            dropout covariate columns and an optional ``weight`` column.
        """
        self._validate_data(data)
        self.data = data
        self._aggregation, obs_dim = self._aggregate(data)
        self._obs_dim = obs_dim
        aggregated = obs_dim == UNIQUE_DIM
        unique = self._aggregation.unique
        obs_cohort_idx = pd.Categorical(
            unique[Col.COHORT], categories=self.cohorts
        ).codes

        coords: dict = {
            Dim.COHORT: self.cohorts,
            Dim.DROPOUT_COVARIATE: self.dropout_covariate_cols,
        }
        if aggregated:
            # No model variable has a customer_id dimension under aggregation, and
            # PyMC stores coordinates as Python tuples, which does not scale to 10^8
            # customers. Customer ids stay on ``self.data`` / ``self.aggregation``.
            coords[UNIQUE_DIM] = np.arange(self._aggregation.n_unique)
        else:
            coords[Dim.CUSTOMER_ID] = self.data[Col.CUSTOMER_ID]

        with pm.Model(coords=coords) as self.model:
            if self.dropout_covariate_cols:
                # Customer-level behavior with covariates
                dropout_data = pm.Data(
                    "dropout_data",
                    unique[self.dropout_covariate_cols].to_numpy(),
                    dims=(obs_dim, Dim.DROPOUT_COVARIATE),
                )

                # Get scale parameters (cohort-level baseline)
                if "alpha" in self.model_config and "beta" in self.model_config:
                    alpha_scale = self.model_config["alpha"].create_variable(
                        Var.ALPHA_SCALE
                    )
                    beta_scale = self.model_config["beta"].create_variable(
                        Var.BETA_SCALE
                    )
                else:
                    # hierarchical pooling of dropout rate priors
                    phi = self.model_config["phi"].create_variable("phi")
                    kappa = self.model_config["kappa"].create_variable("kappa")

                    alpha_scale = pm.Deterministic(
                        Var.ALPHA_SCALE, phi * kappa, dims=Dim.COHORT
                    )
                    beta_scale = pm.Deterministic(
                        Var.BETA_SCALE, (1.0 - phi) * kappa, dims=Dim.COHORT
                    )

                # Get covariate coefficients
                self.model_config["dropout_coefficient"].dims = Dim.DROPOUT_COVARIATE
                dropout_coefficient_alpha = self.model_config[
                    "dropout_coefficient"
                ].create_variable(Var.DROPOUT_COEFFICIENT_ALPHA)
                dropout_coefficient_beta = self.model_config[
                    "dropout_coefficient"
                ].create_variable(Var.DROPOUT_COEFFICIENT_BETA)

                # Apply covariate effects to get row-level parameters
                # expressions adapted from BG/NBD covariate extensions on p2 of [3]_:
                # https://www.brucehardie.com/notes/019/time_invariant_covariates.pdf
                alpha = alpha_scale[obs_cohort_idx] * pm.math.exp(
                    -pm.math.dot(dropout_data, dropout_coefficient_alpha)
                )
                beta = beta_scale[obs_cohort_idx] * pm.math.exp(
                    -pm.math.dot(dropout_data, dropout_coefficient_beta)
                )
                if not aggregated:
                    # One value per customer; predictive methods rebuild these from
                    # alpha_scale/beta_scale and the coefficients, so aggregated models
                    # leave them unregistered rather than storing draws x unique rows.
                    alpha = pm.Deterministic("alpha", alpha, dims=Dim.CUSTOMER_ID)
                    beta = pm.Deterministic("beta", beta, dims=Dim.CUSTOMER_ID)
            else:
                # Cohort-level behavior only, no covariates
                if "alpha" in self.model_config and "beta" in self.model_config:
                    alpha = self.model_config["alpha"].create_variable("alpha")
                    beta = self.model_config["beta"].create_variable("beta")
                else:
                    # hierarchical pooling of dropout rate priors
                    phi = self.model_config["phi"].create_variable("phi")
                    kappa = self.model_config["kappa"].create_variable("kappa")

                    alpha = pm.Deterministic("alpha", phi * kappa, dims=Dim.COHORT)
                    beta = pm.Deterministic(
                        "beta", (1.0 - phi) * kappa, dims=Dim.COHORT
                    )

                alpha = alpha[obs_cohort_idx]
                beta = beta[obs_cohort_idx]

            self._build_likelihood(alpha, beta, obs_dim)

    def _build_likelihood(self, alpha, beta, obs_dim: str) -> None:
        """Add the (weighted) right-censored sBG likelihood over the rows of ``obs_dim``.

        ``alpha`` and ``beta`` are already indexed per row. Each row is ``recency``
        observed over ``T`` periods; ``recency == T`` is right-censored. Under
        aggregation the row weights enter as ``pm.Data("weights")`` so the log-likelihood
        can be unweighted afterwards (see :meth:`compute_log_likelihood`).
        """
        unique = self.aggregation.unique
        weights = (
            pm.Data("weights", self.aggregation.weights, dims=obs_dim)
            if obs_dim == UNIQUE_DIM
            else None
        )
        CensoredShiftedBetaGeometric(
            "dropout",
            alpha=alpha,
            beta=beta,
            T=unique[Col.T].to_numpy(),
            weights=weights,
            observed=unique[Col.RECENCY].to_numpy(),
            dims=obs_dim,
        )

    @property
    def _is_aggregated(self) -> bool:
        return getattr(self, "_obs_dim", Dim.CUSTOMER_ID) == UNIQUE_DIM

    def compute_log_likelihood(self, **kwargs) -> xarray.Dataset:
        """Compute the per-row log-likelihood and store it in ``idata.log_likelihood``.

        With ``aggregate=False`` this is :func:`pymc.compute_log_likelihood` over
        ``customer_id``. Under aggregation, PyMC returns ``weights * logp`` per unique
        row, which is wrong for cross-validation; the stored value is divided by the
        row weights so it is the log-likelihood of **one** customer of that row, with
        dims ``(chain, draw, unique_obs)``. Use :meth:`loo` for customer-level LOO.

        Parameters
        ----------
        **kwargs
            Forwarded to :func:`pymc.compute_log_likelihood` (for example
            ``progressbar``).

        Returns
        -------
        xarray.Dataset
            The ``log_likelihood`` group.
        """
        if self.idata is None or "posterior" not in self.idata:
            raise RuntimeError("The model hasn't been fit yet, call .fit() first")
        kwargs.setdefault("progressbar", False)
        log_lik = pm.compute_log_likelihood(
            self.idata,
            var_names=["dropout"],
            model=self.model,
            extend_inferencedata=False,
            **kwargs,
        )
        if isinstance(log_lik, xarray.DataTree):
            log_lik = log_lik["log_likelihood"].to_dataset()
        if self._is_aggregated:
            weights = xarray.DataArray(self.aggregation.weights, dims=UNIQUE_DIM)
            log_lik = log_lik.assign(dropout=log_lik["dropout"] / weights)
        # Marks the group as per-customer; a group PyMC wrote itself (for example via
        # ``idata_kwargs={"log_likelihood": True}``) is ``weights * logp`` and lacks it.
        log_lik.attrs[UNWEIGHTED_ATTR] = "true"
        if "log_likelihood" in self.idata:
            del self.idata["log_likelihood"]
        self.idata["log_likelihood"] = xarray.DataTree(log_lik)
        return log_lik

    def loo(self, **loo_kwargs) -> ELPDData:
        """Customer-level PSIS-LOO cross-validation.

        Computes :meth:`compute_log_likelihood` first when the ``log_likelihood`` group
        is missing. For aggregated models the row-level result is reduced exactly to
        the customer level with the row weights, so the output is comparable with
        ``az.loo`` on a customer-level fit (and with other models in
        :func:`arviz_stats.compare`). Calling ``az.loo`` directly on an aggregated
        model's ``idata`` gives leave-one-*configuration*-out instead.

        Parameters
        ----------
        **loo_kwargs
            Forwarded to :func:`arviz_stats.loo`.

        Returns
        -------
        arviz_stats.utils.ELPDData
        """
        if (
            self.idata is None
            or "log_likelihood" not in self.idata
            or UNWEIGHTED_ATTR not in self.idata["log_likelihood"].attrs
        ):
            self.compute_log_likelihood()
        if self._is_aggregated:
            return customer_loo(
                self.idata, self.aggregation, var_name="dropout", **loo_kwargs
            )
        loo_kwargs.setdefault("pointwise", True)
        return az.loo(self.idata, var_name="dropout", **loo_kwargs)

    def _extract_predictive_variables(
        self,
        pred_data: pd.DataFrame,
        customer_varnames: Sequence[str] = (),
    ) -> xarray.Dataset:
        """
        Extract predictive variables from the data.

        Utility function assigning default customer arguments
        for predictive methods and converting to xarrays.
        """
        self._validate_cols(
            pred_data,
            required_cols=[
                Col.CUSTOMER_ID,
                *customer_varnames,
                *self.dropout_covariate_cols,
            ],
            must_be_unique=[Col.CUSTOMER_ID],
        )

        # Validate T requirements for predictions (T>=2 only required for fit data)
        if np.any(pred_data[Col.T] <= 0):
            raise ValueError(
                "T must be a non-zero, positive whole number.",
            )

        # Validate cohorts in prediction data match any or all cohorts used to fit model
        cohorts_present = self._validate_cohorts(pred_data, check_pred_data=True)

        # Use cohorts in prediction data to extract only cohort-level parameters
        pred_cohorts = xarray.DataArray(
            cohorts_present.values,
            dims=(Dim.COHORT,),
            coords={Dim.COHORT: cohorts_present.values},
        )

        # Create a cohort-by-customer array to map cohort parameters to each customer
        customer_cohort_map = pred_data.set_index(Col.CUSTOMER_ID)[Col.COHORT]

        # Use consistent customer_id coordinate source for all xarrays
        customer_ids = np.asarray(pred_data[Col.CUSTOMER_ID])

        if self.dropout_covariate_cols:
            # Get alpha and beta scale parameters for each cohort
            alpha_cohort = self.fit_result[Var.ALPHA_SCALE].sel(cohort=pred_cohorts)
            beta_cohort = self.fit_result[Var.BETA_SCALE].sel(cohort=pred_cohorts)
            # Get dropout covariate coefficients
            dropout_coefficient_alpha = self.fit_result[Var.DROPOUT_COEFFICIENT_ALPHA]
            dropout_coefficient_beta = self.fit_result[Var.DROPOUT_COEFFICIENT_BETA]

            # Create customer-cohort mapping
            customer_cohort_mapping = xarray.DataArray(
                customer_cohort_map.values,
                dims=(Dim.CUSTOMER_ID,),
                coords={Dim.CUSTOMER_ID: customer_ids},
                name="customer_cohort_mapping",
            )

            # Extract cohort-level parameters for each customer
            alpha_base = alpha_cohort.sel(cohort=customer_cohort_mapping)
            beta_base = beta_cohort.sel(cohort=customer_cohort_mapping)

            # Create covariate xarray with same customer_id coordinates
            dropout_xarray = xarray.DataArray(
                pred_data[self.dropout_covariate_cols].values,
                dims=[Dim.CUSTOMER_ID, Dim.DROPOUT_COVARIATE],
                coords={
                    Dim.CUSTOMER_ID: customer_ids,
                    Dim.DROPOUT_COVARIATE: self.dropout_covariate_cols,
                },
            )

            # Apply covariate effects
            covariate_effect_alpha = np.exp(
                -xarray.dot(
                    dropout_xarray, dropout_coefficient_alpha, dim=Dim.DROPOUT_COVARIATE
                )
            )
            covariate_effect_beta = np.exp(
                -xarray.dot(
                    dropout_xarray, dropout_coefficient_beta, dim=Dim.DROPOUT_COVARIATE
                )
            )

            alpha_pred = alpha_base * covariate_effect_alpha
            alpha_pred.name = "alpha"

            beta_pred = beta_base * covariate_effect_beta
            beta_pred.name = "beta"

        else:
            # Get alpha and beta parameters for each cohort
            alpha_cohort = self.fit_result["alpha"].sel(cohort=pred_cohorts)
            beta_cohort = self.fit_result["beta"].sel(cohort=pred_cohorts)

            # Map cohorts to customer_id for alpha and beta
            customer_cohort_mapping = xarray.DataArray(
                customer_cohort_map.values,
                dims=(Dim.CUSTOMER_ID,),
                coords={Dim.CUSTOMER_ID: customer_ids},
                name="customer_cohort_mapping",
            )
            alpha_pred = alpha_cohort.sel(cohort=customer_cohort_mapping)
            beta_pred = beta_cohort.sel(cohort=customer_cohort_mapping)

        # Add cohorts as non-dimensional coordinates to merge with predictive variables
        alpha_pred = alpha_pred.assign_coords(
            {Dim.COHORT: (Dim.CUSTOMER_ID, customer_cohort_map.values)}
        )
        beta_pred = beta_pred.assign_coords(
            {Dim.COHORT: (Dim.CUSTOMER_ID, customer_cohort_map.values)}
        )

        # Filter out cohort from customer_varnames to avoid coord mismatch error
        # (it's already added as a coordinate above)
        customer_varnames_filtered = [v for v in customer_varnames if v != Col.COHORT]

        if customer_varnames_filtered:
            customer_vars = to_xarray(
                customer_ids,
                *[
                    pred_data[customer_varname]
                    for customer_varname in customer_varnames_filtered
                ],
            )
            if len(customer_varnames_filtered) == 1:
                customer_vars = [customer_vars]

            # Add cohort coordinate to customer_vars for consistent swap_dims behavior
            customer_vars = [
                cv.assign_coords(
                    {Dim.COHORT: (Dim.CUSTOMER_ID, customer_cohort_map.values)}
                )
                for cv in customer_vars
            ]

        else:
            customer_vars = []

        return xarray.combine_by_coords(
            (
                alpha_pred,
                beta_pred,
                *customer_vars,
            ),
            compat="override",
        ).swap_dims(
            {Dim.CUSTOMER_ID: Dim.COHORT}
        )  # swap dims to enable cohort selection for predictions

    def expected_retention_rate(
        self,
        data: pd.DataFrame | None = None,
        *,
        future_t: int | np.ndarray | pd.Series | None = None,
    ) -> xarray.DataArray:
        """Compute expected retention rate for each customer.

        This is the percentage of customers who were active in the previous time period
        and are still active in the current period. Retention rates are expected to increase over time.

        The *data* parameter is only required for out-of-sample customers.

        Adapted from equation (8) in [1]_.

        Parameters
        ----------
        future_t : int, array_like
            Number of time periods in the future to predict retention rate.
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:
            * `customer_id`: Unique customer identifier
            * `T`: Number of time periods customer has been active
            * `cohort`: Customer cohort label
            * Covariate columns specified in `dropout_covariate_cols` (if using covariates)

        References
        ----------
        .. [1] Fader, P. S., & Hardie, B. G. (2007). "How to project customer retention."
            Journal of Interactive Marketing, 21(1), 76-90.
            https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf
        """
        if data is None:
            data = self.data.query("recency == T").copy()

        if future_t is not None:
            data = data.assign(**{Col.FUTURE_T: future_t})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.T, Col.FUTURE_T, Col.COHORT]
        )

        alpha = dataset["alpha"]
        beta = dataset["beta"]
        T = dataset[Col.T]
        t = dataset[Col.FUTURE_T]

        retention_rate = (beta + T + t - 1) / (alpha + beta + T + t - 1)
        return retention_rate.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, Dim.COHORT, missing_dims="ignore"
        )

    def expected_probability_alive(
        self,
        data: pd.DataFrame | None = None,
        *,
        future_t: int | np.ndarray | pd.Series | None = None,
    ) -> xarray.DataArray:
        """Compute expected probability of contract renewal for each customer.

        The *data* parameter is only required for out-of-sample customers.

        Adapted from equation (6) in [1]_.

        Parameters
        ----------
        future_t : int, array_like
            Number of time periods in the future to predict probability of being active.
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:
            * `customer_id`: Unique customer identifier
            * `T`: Number of time periods customer has been active
            * `cohort`: Customer cohort label
            * Covariate columns specified in `dropout_covariate_cols` (if using covariates)

        References
        ----------
        .. [1] Fader, P. S., & Hardie, B. G. (2007). "How to project customer retention."
            Journal of Interactive Marketing, 21(1), 76-90.
            https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf
        """
        if data is None:
            data = self.data.query("recency == T").copy()

        if future_t is not None:
            data = data.assign(**{Col.FUTURE_T: future_t})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.T, Col.FUTURE_T, Col.COHORT]
        )

        alpha = dataset["alpha"]
        beta = dataset["beta"]
        T = dataset[Col.T]
        t = dataset[Col.FUTURE_T]

        logS = (
            gammaln(beta + T + t)
            - gammaln(beta)
            + gammaln(alpha + beta)
            - gammaln(alpha + beta + T + t)
        )
        survival = np.exp(logS)

        return survival.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, Dim.COHORT, missing_dims="ignore"
        )

    def expected_residual_lifetime(
        self,
        data: pd.DataFrame | None = None,
        *,
        discount_rate: float | np.ndarray | pd.Series | None = 0.0,
    ) -> xarray.DataArray:
        """Compute expected residual lifetime of each customer.

        This is the expected number of periods a customer will remain active after the current time period,
        subject to a discount rate for net present value (NPV) calculations.
        It is recommended to set a discount rate > 0 to avoid infinite lifetime estimates.

        Adapted from equation (6) in [1]_.

        Parameters
        ----------
        discount_rate : float
            Discount rate to apply for net present value estimations.
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:
            * `customer_id`: Unique customer identifier
            * `T`: Number of time periods customer has been active
            * `cohort`: Customer cohort label
            * Covariate columns specified in `dropout_covariate_cols` (if using covariates)

        References
        ----------
        .. [1] Fader, P. S., & Hardie, B. G. (2010). "Customer-Base Valuation in a Contractual Setting:
            The Perils of Ignoring Heterogeneity". Marketing Science, 29(1), 85-93.
            https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_contractual_mksc_10.pdf
        """
        if data is None:
            data = self.data

        if discount_rate is not None:
            data = data.assign(**{Col.DISCOUNT_RATE: discount_rate})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.T, Col.DISCOUNT_RATE]
        )
        alpha = dataset["alpha"]
        beta = dataset["beta"]
        T = dataset[Col.T]
        d = dataset[Col.DISCOUNT_RATE]

        retention_rate = (beta + T - 1) / (alpha + beta + T - 1)
        retention_elasticity = hyp2f1(1, beta + T, alpha + beta + T, 1 / (1 + d))
        expected_lifetime_purchases = retention_rate * retention_elasticity

        return expected_lifetime_purchases.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, Dim.COHORT, missing_dims="ignore"
        )

    def expected_retention_elasticity(
        self,
        data: pd.DataFrame | None = None,
        *,
        discount_rate: float | np.ndarray | pd.Series | None = 0.0,
    ) -> xarray.DataArray:
        """Compute expected retention elasticity for each customer.

        This is the percent increase in expected residual lifetime given a 1% increase in the retention rate,
        subject to a discount rate for net present value (NPV) calculations.
        It is recommended to set a discount rate > 0 to avoid infinite retention elasticity estimates.

        Adapted from equation (8) in [1]_.

        Parameters
        ----------
        discount_rate : float
            Discount rate to apply for net present value estimations.
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:
            * `customer_id`: Unique customer identifier
            * `T`: Number of time periods customer has been active
            * `cohort`: Customer cohort label
            * Covariate columns specified in `dropout_covariate_cols` (if using covariates)

        References
        ----------
        .. [1] Fader, P. S., & Hardie, B. G. (2010). "Customer-Base Valuation in a Contractual Setting:
            The Perils of Ignoring Heterogeneity". Marketing Science, 29(1), 85-93.
            https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_contractual_mksc_10.pdf
        """
        if data is None:
            data = self.data

        if discount_rate is not None:
            data = data.assign(**{Col.DISCOUNT_RATE: discount_rate})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.T, Col.DISCOUNT_RATE]
        )

        alpha = dataset["alpha"]
        beta = dataset["beta"]
        T = dataset[Col.T]
        d = dataset[Col.DISCOUNT_RATE]

        retention_elasticity = hyp2f1(
            1, beta + T - 1, alpha + beta + T - 1, 1 / (1 + d)
        )
        return retention_elasticity.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, Dim.COHORT, missing_dims="ignore"
        )
