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
"""Pareto/GGG Model."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pymc as pm
import xarray
from pymc.util import RandomState
from pymc_extras.prior import Prior
from scipy.special import gammaincc, gammainccinv

from pymc_marketing.clv.distributions import ParetoGGG
from pymc_marketing.clv.models.basic import CLVModel
from pymc_marketing.clv.utils import to_xarray
from pymc_marketing.model_builder import SamplingMethod
from pymc_marketing.model_config import ModelConfig
from pymc_marketing.names.clv import Col, Dim, Var


class ParetoGGGModel(CLVModel):
    """Pareto/GGG model for continuous, non-contractual customers.

    The Pareto/GGG model of Platzer and Reutterer [1]_ extends the Pareto/NBD model
    by a customer-level *regularity* of the purchase timing. While alive, a customer's
    intertransaction times are Gamma(k, k * purchase_rate) distributed, and the
    customer's lifetime is Exponential(dropout) distributed. For regular customers
    (k > 1) a long time since the last purchase is much stronger evidence of churn
    than for irregular ones, which sharpens the estimate of who is still alive.

    By default, heterogeneity across customers is modeled with three Gamma
    distributions, with Weibull hyperpriors on their shapes and rates:

    * regularity ~ Gamma(regularity_alpha, regularity_beta)
    * purchase_rate ~ Gamma(purchase_rate_alpha, purchase_rate_beta)
    * dropout ~ Gamma(dropout_alpha, dropout_beta)

    Unlike the other transaction models, the customer-level parameters cannot be
    integrated out, so the model has three parameters for each customer. It is fit
    with NUTS, and predictions are available for the customers the model was fit on,
    as of the end of the observation period it was fit on. To predict from newer
    data, fit the model again.

    Parameters
    ----------
    model_config : dict, optional
        Dictionary of the priors of the customer-level parameters. Each must have
        ``dims="customer_id"``. The defaults are
        ``Prior("Gamma", alpha=..., beta=..., dims="customer_id")`` with these
        hyperpriors on the shape ``alpha`` and the rate ``beta``:

        * `regularity`: Regularity of the purchase timing;
          ``alpha=Prior("Weibull", alpha=2, beta=2)``, ``beta=Prior("Weibull", alpha=2, beta=1)``
        * `purchase_rate`: Purchase rate while alive;
          ``alpha=Prior("Weibull", alpha=2, beta=1)``, ``beta=Prior("Weibull", alpha=2, beta=10)``
        * `dropout`: Dropout rate;
          ``alpha=Prior("Weibull", alpha=2, beta=1)``, ``beta=Prior("Weibull", alpha=2, beta=10)``

        The likelihood takes the parameters of each customer as given, so any prior
        on positive values can replace a default, for example
        ``Prior("LogNormal", mu=0, sigma=Prior("HalfNormal", sigma=1), dims="customer_id")``.

    sampler_config : dict, optional
        Dictionary of sampler parameters. Defaults to *None*.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.clv import ParetoGGGModel, rfm_summary

        rfm_df = rfm_summary(
            transactions,
            customer_id_col="customer_id",
            datetime_col="date",
            include_litt=True,
        )

        model = ParetoGGGModel()
        model.fit(rfm_df, nuts_sampler="nutpie")
        print(model.fit_summary(var_names=["regularity_alpha", "regularity_beta"]))

        # Probability that each customer is still alive
        p_alive = model.expected_probability_alive()

        # Number of purchases of each customer over the next 52 time periods
        purchases = model.expected_purchases(future_t=52)
        print(purchases.mean(("chain", "draw")))

    References
    ----------
    .. [1] Platzer, Michael, and Thomas Reutterer (2016).
           "Ticking Away the Moments: Timing Regularity Helps to Better Predict
           Customer Activity." Marketing Science, 35(5), 779-799.
           https://doi.org/10.1287/mksc.2015.0963

    """

    _model_type = "Pareto/GGG"  # Pareto / Gamma-Gamma-Gamma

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

    @property
    def default_model_config(self) -> ModelConfig:
        """Default model configuration."""
        return {
            "regularity": Prior(
                "Gamma",
                alpha=Prior("Weibull", alpha=2, beta=2),
                beta=Prior("Weibull", alpha=2, beta=1),
                dims=Dim.CUSTOMER_ID,
            ),
            "purchase_rate": Prior(
                "Gamma",
                alpha=Prior("Weibull", alpha=2, beta=1),
                beta=Prior("Weibull", alpha=2, beta=10),
                dims=Dim.CUSTOMER_ID,
            ),
            "dropout": Prior(
                "Gamma",
                alpha=Prior("Weibull", alpha=2, beta=1),
                beta=Prior("Weibull", alpha=2, beta=10),
                dims=Dim.CUSTOMER_ID,
            ),
        }

    def _validate_data(self, data: pd.DataFrame) -> None:
        """Validate Pareto/GGG-specific data requirements."""
        super()._validate_data(data)
        self._validate_cols(
            data,
            required_cols=[
                Col.CUSTOMER_ID,
                Col.FREQUENCY,
                Col.RECENCY,
                Col.T,
                Col.LITT,
            ],
            must_be_unique=[Col.CUSTOMER_ID],
        )
        if not np.isfinite(data[Col.LITT]).all():
            raise ValueError("Column litt has missing or infinite values")
        if ((data[Col.FREQUENCY] == 0) & (data[Col.LITT] != 0)).any():
            raise ValueError("litt must be 0 if frequency is 0")

    def build_model(self, data: pd.DataFrame | xarray.Dataset) -> None:  # type: ignore[override]
        """Build the model.

        Parameters
        ----------
        data : pd.DataFrame or xr.Dataset
            DataFrame containing the following columns:

            * `customer_id`: Unique customer identifier
            * `frequency`: Number of repeat purchases
            * `recency`: Time between the first and the last purchase
            * `T`: Time between the first purchase and the end of the observation period
            * `litt`: Sum of the logarithms of the intertransaction times, 0 for
              customers without repeat purchases. See
              :func:`~pymc_marketing.clv.rfm.rfm_summary` with ``include_litt=True``.

            Or a Dataset with a `customer_id` coordinate and the other four as
            variables along it, such as ``df.set_index("customer_id").to_xarray()``.
            The Dataset may hold more variables, for example covariates; all its
            variables are saved with the model.
        """
        if isinstance(data, xarray.Dataset):
            # shallow copy: later edits to the caller's Dataset stay out of the model
            modeling_data: xarray.Dataset | None = data.copy()
            data = _customer_frame(
                data, required=(Col.FREQUENCY, Col.RECENCY, Col.T, Col.LITT)
            )
        else:
            modeling_data = None
        self._validate_data(data)

        coords = {
            Dim.OBS_VAR: [Col.RECENCY, Col.FREQUENCY, Col.LITT],
            Dim.CUSTOMER_ID: data[Col.CUSTOMER_ID],
        }
        # self.data and self.model are set only once the model is complete: fit skips
        # the build when self.model exists, so it would sample a half-built model left
        # by an error, and builds from self.data when it exists without a model.
        with pm.Model(coords=coords) as model:
            regularity = self.model_config["regularity"].create_variable(Var.REGULARITY)
            purchase_rate = self.model_config["purchase_rate"].create_variable(
                Var.PURCHASE_RATE
            )
            dropout = self.model_config["dropout"].create_variable(Var.DROPOUT)
            # Predictions read one value of each parameter per customer.
            for name in (Var.REGULARITY, Var.PURCHASE_RATE, Var.DROPOUT):
                dims = model.named_vars_to_dims.get(name)
                if dims != (Dim.CUSTOMER_ID,):
                    raise ValueError(
                        f"The prior of {name!r} in model_config must have "
                        f"dims={Dim.CUSTOMER_ID!r}, got dims={dims!r}"
                    )

            ParetoGGG(
                name=Var.RECENCY_FREQUENCY,
                k=regularity,
                lam=purchase_rate,
                mu=dropout,
                T=data[Col.T],
                observed=np.stack(
                    (
                        data[Col.RECENCY],
                        data[Col.FREQUENCY],
                        data[Col.LITT],
                    ),
                    axis=1,
                ),
                dims=[Dim.CUSTOMER_ID, Dim.OBS_VAR],
            )
        self.data = data
        self._modeling_data = modeling_data
        self.model = model

    def fit(  # type: ignore[override]
        self,
        data: pd.DataFrame | xarray.Dataset | None = None,
        *,
        method: SamplingMethod = "mcmc",
        **kwargs,
    ):
        """Infer posteriors of model parameters to run predictions.

        Parameters
        ----------
        data : pd.DataFrame or xr.Dataset, optional
            Data to fit the model on. See :meth:`build_model` for the columns.
        method : str
            Method used to fit the model. Options are:

            * "mcmc": Full posterior distributions via No U-Turn Sampler (NUTS) (default).
            * "demz": Differential Evolution Metropolis sampler.
            * "advi", "fullrank_advi": Variational approximations.

            "map" is not available: the model has parameters for every customer,
            and the mode of their joint posterior is not a useful summary of it.

        kwargs : dict
            Other keyword arguments passed to the underlying PyMC routines,
            for example ``nuts_sampler="nutpie"``.

        """
        if method == "map":
            raise ValueError(
                "ParetoGGGModel has parameters for every customer and cannot be fit "
                "with method='map'. Use method='mcmc'."
            )
        return super().fit(data=data, method=method, **kwargs)

    def _extract_predictive_variables(
        self,
        data: pd.DataFrame | xarray.Dataset | None,
        future_t: int | float | np.ndarray | pd.Series | None,
    ) -> xarray.Dataset:
        """Combine customer-level posterior draws with the fitted data of the same customers."""
        fit_data = self.data
        if data is None:
            data = fit_data
        elif isinstance(data, xarray.Dataset):
            data = _customer_frame(
                data,
                optional=(Col.FUTURE_T, Col.FREQUENCY, Col.RECENCY, Col.T, Col.LITT),
            )
        self._validate_cols(
            data, required_cols=[Col.CUSTOMER_ID], must_be_unique=[Col.CUSTOMER_ID]
        )
        unknown = ~data[Col.CUSTOMER_ID].isin(fit_data[Col.CUSTOMER_ID])
        if unknown.any():
            raise ValueError(
                "ParetoGGGModel can only predict for customers it was fit on. "
                f"Unknown customer_id: {data[Col.CUSTOMER_ID][unknown].tolist()[:10]}"
            )

        if future_t is not None:
            if isinstance(future_t, pd.Series):
                # Take the values in order, as for an array; assign would align
                # them on the index.
                future_t = future_t.to_numpy()
            data = data.assign(**{Col.FUTURE_T: future_t})
        elif Col.FUTURE_T not in data:
            data = data.assign(**{Col.FUTURE_T: 0})

        customer_id = data[Col.CUSTOMER_ID]
        fit_data = fit_data.set_index(Col.CUSTOMER_ID).loc[customer_id]
        # The customer-level posteriors belong to the fitted data, so other values
        # of the same customers cannot be predicted from.
        for col in (Col.FREQUENCY, Col.RECENCY, Col.T, Col.LITT):
            if col in data and not np.allclose(
                data[col].to_numpy(dtype=float), fit_data[col].to_numpy(dtype=float)
            ):
                raise ValueError(
                    f"The {col!r} of data differs from the data the model was "
                    "fit on. ParetoGGGModel predicts from the fitted customer-level "
                    "posteriors: fit the model again to predict from new data."
                )
        customer_vars = to_xarray(
            customer_id,
            fit_data[Col.RECENCY],
            fit_data[Col.T],
            data[Col.FUTURE_T],
        )
        posterior = self.fit_result[
            [Var.REGULARITY, Var.PURCHASE_RATE, Var.DROPOUT]
        ].sel({Dim.CUSTOMER_ID: customer_id.to_numpy()})

        return xarray.combine_by_coords((posterior, *customer_vars), compat="override")

    def expected_probability_alive(
        self,
        data: pd.DataFrame | xarray.Dataset | None = None,
        *,
        future_t: int | float | np.ndarray | pd.Series | None = None,
    ) -> xarray.DataArray:
        r"""Compute the probability that a customer is alive.

        Given the customer-level parameters, the probability of being alive at the
        end of the observation period is

        .. math::

            P(\text{alive} \mid k, \lambda, \mu, t_x, T) =
            \frac{e^{-\mu (T - t_x)} Q(k, k\lambda (T - t_x))}
            {1 - c^k + c^k Q(k, (k\lambda + \mu)(T - t_x))},
            \quad c = \frac{k\lambda}{k\lambda + \mu}

        with :math:`Q` the regularized upper incomplete gamma function. Staying alive
        for another *future_t* periods multiplies this by :math:`e^{-\mu \, future\_t}`.

        Parameters
        ----------
        data : ~pandas.DataFrame or ~xarray.Dataset, optional
            Customers the model was fit on: a DataFrame with a `customer_id` column,
            or a Dataset with a `customer_id` coordinate, optionally with `future_t`.
            Defaults to all fitted customers.
        future_t : array_like, optional
            Number of time periods in the future to estimate the alive probability for.
            Defaults to 0, or to the `future_t` of `data`.

        """
        dataset = self._extract_predictive_variables(data, future_t)
        k = dataset[Var.REGULARITY]
        lam = dataset[Var.PURCHASE_RATE]
        mu = dataset[Var.DROPOUT]
        future_t = dataset[Col.FUTURE_T]

        log_prob_alive = _log_prob_alive(
            k, lam, mu, dataset[Col.T] - dataset[Col.RECENCY]
        )
        prob_alive = np.exp(log_prob_alive - mu * future_t)

        return prob_alive.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, missing_dims="ignore"
        )

    def expected_purchases(
        self,
        data: pd.DataFrame | xarray.Dataset | None = None,
        *,
        future_t: int | float | np.ndarray | pd.Series | None = None,
        random_seed: RandomState | None = None,
    ) -> xarray.DataArray:
        """Simulate the number of future purchases.

        There is no closed-form expression for the expected number of purchases of
        the Pareto/GGG model. Instead, the purchases over the next *future_t* periods
        are simulated once for every posterior draw of the customer-level parameters:
        the customer is alive with the probability given by
        :meth:`expected_probability_alive`, then stays alive for an exponentially
        distributed time, and purchases at gamma distributed intervals.

        The values are draws from the posterior predictive distribution. Their mean
        over the `chain` and `draw` dimensions estimates the expected number of
        purchases, and their quantiles give prediction intervals.

        Every call is a new simulation, so the results for two values of *future_t*
        are independent draws and their difference is not the number of purchases in
        between. A draw with a regularity close to zero has purchases in tight
        clusters and can hold a very large count; where the posterior allows such
        values, the median is a more stable summary than the mean.

        Parameters
        ----------
        data : ~pandas.DataFrame or ~xarray.Dataset, optional
            Customers the model was fit on: a DataFrame with a `customer_id` column,
            or a Dataset with a `customer_id` coordinate, optionally with `future_t`.
            Defaults to all fitted customers.
        future_t : array_like, optional
            Number of time periods to predict purchases for.
            Not required if `data` contains `future_t`.
        random_seed : int, RandomState or Generator, optional
            Seed for the simulation.

        """
        if future_t is None and (data is None or Col.FUTURE_T not in data):
            raise ValueError("future_t is required, either as an argument or in data")
        dataset = self._extract_predictive_variables(data, future_t)
        dataset = dataset.transpose("chain", "draw", Dim.CUSTOMER_ID)
        k = dataset[Var.REGULARITY]

        if isinstance(random_seed, np.random.RandomState):
            random_seed = random_seed.randint(2**31)
        purchases = _simulate_future_purchases(
            k=k.to_numpy(),
            lam=dataset[Var.PURCHASE_RATE].to_numpy(),
            mu=dataset[Var.DROPOUT].to_numpy(),
            elapsed=(dataset[Col.T] - dataset[Col.RECENCY]).to_numpy(),
            future_t=dataset[Col.FUTURE_T].to_numpy(),
            rng=np.random.default_rng(random_seed),
        )

        return xarray.DataArray(purchases, coords=k.coords, dims=k.dims)


def _customer_frame(
    ds: xarray.Dataset,
    required: Sequence[str] = (),
    optional: Sequence[str] = (),
) -> pd.DataFrame:
    """Turn the per-customer variables of a dataset into DataFrame columns.

    The `required` variables must be along `customer_id`. The `optional` ones are
    used when present and may also be scalars, such as one `future_t` for all
    customers. Other variables of the dataset are left out.
    """
    if Dim.CUSTOMER_ID not in ds.indexes:
        raise ValueError("The dataset must have a 'customer_id' coordinate.")
    if missing := [name for name in required if name not in ds]:
        raise ValueError(f"The dataset is missing the variables {missing}.")
    customer_id = ds.indexes[Dim.CUSTOMER_ID]
    columns = {Col.CUSTOMER_ID: customer_id.to_numpy()}
    for name in required:
        if ds[name].dims != (Dim.CUSTOMER_ID,):
            raise ValueError(
                f"The {name!r} variable of the dataset must have the dims "
                f"{(Dim.CUSTOMER_ID,)}, got {ds[name].dims}."
            )
        columns[name] = ds[name].to_numpy()
    for name in optional:
        if name not in ds:
            continue
        if ds[name].dims not in ((), (Dim.CUSTOMER_ID,)):
            raise ValueError(
                f"The {name!r} variable of the dataset must have no dims or the dims "
                f"{(Dim.CUSTOMER_ID,)}, got {ds[name].dims}."
            )
        columns[name] = np.broadcast_to(ds[name].to_numpy(), len(customer_id))
    return pd.DataFrame(columns)


def _log_prob_alive(k, lam, mu, elapsed):
    """Log-probability of being alive, `elapsed` periods after the last purchase."""
    kl = k * lam
    log_c = -np.log1p(mu / kl)
    with np.errstate(divide="ignore"):
        log_alive = -mu * elapsed + np.log(gammaincc(k, kl * elapsed))
        log_q = np.log(gammaincc(k, (kl + mu) * elapsed))
    log_total = np.logaddexp(np.log(-np.expm1(k * log_c)), k * log_c + log_q)
    return log_alive - log_total


def _simulate_future_purchases(k, lam, mu, elapsed, future_t, rng):
    """Draw the number of purchases in the next `future_t` periods.

    One draw for each element of the broadcast arguments, given that the last
    purchase was `elapsed` periods before the end of the observation period.
    """
    k, lam, mu, elapsed, future_t = np.broadcast_arrays(k, lam, mu, elapsed, future_t)
    shape = k.shape
    k, lam, mu, elapsed, future_t = (
        np.ravel(v).astype(float) for v in (k, lam, mu, elapsed, future_t)
    )
    kl = k * lam

    alive = rng.random(k.size) < np.exp(_log_prob_alive(k, lam, mu, elapsed))
    idx = np.flatnonzero(alive)

    # Time is measured from the last purchase. Purchases count until the end of the
    # prediction window or until the customer drops out, whichever comes first.
    end = elapsed[idx] + np.minimum(
        future_t[idx], rng.exponential(size=idx.size) / mu[idx]
    )
    # The interval that was open at the end of the observation period is known to
    # be longer than `elapsed`: draw it from the upper tail of its gamma distribution.
    upper_tail = gammaincc(k[idx], kl[idx] * elapsed[idx]) * (
        1.0 - rng.random(idx.size)
    )
    time = np.maximum(gammainccinv(k[idx], upper_tail) / kl[idx], elapsed[idx])

    purchases = np.zeros(k.size, dtype=np.int64)
    active = time <= end
    idx, time, end = idx[active], time[active], end[active]
    while idx.size:
        purchases[idx] += 1
        time = time + rng.gamma(k[idx]) / kl[idx]
        active = time <= end
        idx, time, end = idx[active], time[active], end[active]

    return purchases.reshape(shape)
