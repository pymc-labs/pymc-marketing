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
"""Forecast cadence applies only to selected dated temporal dependencies."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.mmm.components.adstock import NoAdstock
from pymc_marketing.terms import Data, Equation, Parameter

BIWEEKLY = pd.date_range("2025-01-06", periods=4, freq="2W-MON")
IRREGULAR = pd.to_datetime(["2025-01-06", "2025-01-14", "2025-01-20", "2025-01-30"])
FUTURE = pd.date_range("2025-04-14", periods=3, freq="2W-MON")
IRREGULAR_FUTURE = FUTURE[[0, 2]] + pd.Timedelta(days=1)
PREDICT_KWARGS = {"random_seed": 13, "progressbar": False}


def _training(dates: pd.DatetimeIndex) -> xr.Dataset:
    return xr.Dataset(
        {"driver": ("date", [1.0, 2.0, 0.5, 3.0]), "y": ("date", [1.2, 1.8, 0.3, 3.1])},
        coords={"date": dates},
    )


def _fit(scm: SCM, train: xr.Dataset) -> xr.Dataset:
    return scm.fit(
        train,
        draws=6,
        tune=20,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )["posterior"].to_dataset()


def _temporal_equation(l_max: int, gain: Parameter) -> Equation:
    driver = Data("driver") >> GeometricAdstock(
        l_max=l_max, normalize=False, priors={"alpha": 0.5}
    )
    return Equation(
        observed=f"y{l_max}",
        mu=(gain * driver).named(f"mean{l_max}"),
        likelihood=Prior("Normal", sigma=1),
    )


@pytest.fixture(scope="module")
def fitted_biweekly() -> tuple[SCM, xr.Dataset]:
    gain = Parameter("gain", Prior("Normal"))
    plain = Equation(
        observed="y",
        mu=(gain * Data("load")).named("plain_mean"),
        likelihood=Prior("Normal", sigma=1),
    )
    scm = SCM(_temporal_equation(1, gain), _temporal_equation(2, gain), plain)
    train = _training(BIWEEKLY)
    train = train.assign(load=2 * train.driver, y1=train.y, y2=train.y + 0.5)
    return scm, _fit(scm, train)


@pytest.mark.parametrize(
    ("var_name", "dates", "message"),
    [
        pytest.param(
            "mean1",
            FUTURE[:2] + pd.Timedelta(weeks=1),
            "match the fitted cadence's phase",
            id="off-phase",
        ),
        pytest.param(
            "mean2", FUTURE[[0, 2]], "consecutive at the fitted cadence", id="gap"
        ),
    ],
)
def test_selected_temporal_forecast_requires_cadence_without_history(
    fitted_biweekly: tuple[SCM, xr.Dataset],
    var_name: str,
    dates: pd.DatetimeIndex,
    message: str,
) -> None:
    scm, _ = fitted_biweekly
    future = xr.Dataset({"driver": ("date", [3.0, 5.0])}, coords={"date": dates})

    with pytest.raises(ValueError, match=message):
        scm.validate_prediction(
            future, var_names=var_name, include_last_observations=False
        )
    with pytest.raises(ValueError, match=message):
        scm.sample_posterior_predictive(
            future,
            var_names=var_name,
            include_last_observations=False,
            **PREDICT_KWARGS,
        )


def test_aligned_temporal_forecast_without_history_can_start_later(
    fitted_biweekly: tuple[SCM, xr.Dataset],
) -> None:
    scm, posterior = fitted_biweekly
    future = xr.Dataset({"driver": ("date", [3.0, 5.0, 1.0])}, coords={"date": FUTURE})
    prediction = scm.sample_posterior_predictive(
        future,
        var_names=["mean1", "mean2"],
        include_last_observations=False,
        **PREDICT_KWARGS,
    )

    current = future.driver
    previous = current.shift(date=1, fill_value=0)
    xr.testing.assert_allclose(prediction.mean1, posterior.gain * current)
    xr.testing.assert_allclose(
        prediction.mean2, posterior.gain * (current + 0.5 * previous)
    )


def test_selecting_unrelated_dated_mean_does_not_require_cadence(
    fitted_biweekly: tuple[SCM, xr.Dataset],
) -> None:
    scm, posterior = fitted_biweekly
    future = xr.Dataset(
        {"load": ("date", [3.0, 5.0])}, coords={"date": IRREGULAR_FUTURE}
    )
    prediction = scm.sample_posterior_predictive(
        future, var_names="plain_mean", **PREDICT_KWARGS
    )

    xr.testing.assert_allclose(prediction.plain_mean, posterior.gain * future["load"])


def test_identity_adstock_with_nominal_lag_allows_irregular_dates() -> None:
    predictor = Data("driver") >> NoAdstock(l_max=3)
    gain = Parameter("gain", Prior("Normal"))
    scm = SCM(
        Equation(
            observed="y",
            mu=(gain * predictor).named("expected"),
            likelihood=Prior("Normal", sigma=1),
        )
    )
    posterior = _fit(scm, _training(IRREGULAR))
    future = xr.Dataset(
        {"driver": ("date", [3.0, 5.0])}, coords={"date": IRREGULAR_FUTURE}
    )
    prediction = scm.sample_posterior_predictive(
        future, var_names="expected", **PREDICT_KWARGS
    )

    xr.testing.assert_allclose(prediction.expected, posterior.gain * future.driver)


def test_training_validation_rejects_irregular_temporal_data() -> None:
    scm = SCM(_temporal_equation(2, Parameter("gain", Prior("Normal"))))

    with pytest.raises(ValueError, match="regularly spaced"):
        scm.validate(_training(IRREGULAR).rename(y="y2"))


def test_scalar_fit_and_forecast_need_no_date() -> None:
    gain = Parameter("gain", Prior("Normal"))
    scm = SCM(
        Equation(
            observed="y",
            mu=(gain * Data("driver")).named("expected"),
            likelihood=Prior("Normal", sigma=1),
        )
    )
    posterior = _fit(scm, xr.Dataset({"driver": 1.0, "y": 1.2}))
    prediction = scm.sample_posterior_predictive(
        xr.Dataset({"driver": 3.0}), var_names="expected", **PREDICT_KWARGS
    )

    xr.testing.assert_allclose(prediction.expected, 3 * posterior.gain)
