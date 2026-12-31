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
"""Behavioral safeguards for forecasts that prepend measured history."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, MediaTransform
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Parameter

ALPHA = 0.5
PREDICT_KWARGS = {"random_seed": 7, "progressbar": False}


@pytest.fixture(scope="module")
def fitted_history() -> tuple[SCM, xr.Dataset, xr.Dataset]:
    driver = Data("driver")
    lagged = MediaTransform(
        driver * Data("input_gain"),
        GeometricAdstock(l_max=2, normalize=True, priors={"alpha": ALPHA}),
    )
    scale = Parameter("scale", Prior("HalfNormal", sigma=1.0))
    spread = (1 + scale * lagged * Data("output_gain")).named("spread")
    total = spread.sum("date").named("total")
    rebroadcast = (total + driver).named("rebroadcast")
    scm = SCM(
        Equation(
            observed="reading",
            likelihood=Prior("Normal", mu=0.0),
            parameters={"sigma": spread},
        ),
        Equation(
            observed="report",
            mu=rebroadcast,
            likelihood=Prior("Normal", sigma=3.0),
        ),
    )
    train = xr.Dataset(
        {
            "driver": ("date", [2.0, 1.0, 4.0, 2.0, 3.0, 7.0]),
            "input_gain": 2.0,
            "output_gain": 1.0,
            "reading": ("date", [1.0, -0.5, 1.8, -2.0, 0.7, 2.5]),
            "report": ("date", [14.0, 12.0, 16.0, 13.0, 15.0, 19.0]),
        },
        coords={"date": pd.date_range("2025-01-01", periods=6, freq="D")},
    )
    future = xr.Dataset(
        {
            "driver": ("date", [3.0, 5.0, 2.0]),
            "input_gain": 2.0,
            "output_gain": 1.0,
        },
        coords={"date": pd.date_range("2025-01-07", periods=3, freq="D")},
    )
    fit = scm.fit(
        train,
        draws=6,
        tune=20,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm, fit["posterior"].to_dataset(), future


def _expected_spread(
    posterior: xr.Dataset, future: xr.Dataset, previous_driver: float
) -> xr.DataArray:
    driver = future["driver"]
    previous = driver.shift(date=1, fill_value=previous_driver)
    lagged = future["input_gain"] * (driver + ALPHA * previous) / (1 + ALPHA)
    return 1 + posterior["scale"] * lagged * future["output_gain"]


def test_history_rejects_changed_static_input_upstream_of_lag(
    fitted_history: tuple[SCM, xr.Dataset, xr.Dataset],
) -> None:
    scm, _, future = fitted_history
    with pytest.raises(ValueError, match=r"(?is)static.*history|history.*static"):
        scm.sample_posterior_predictive(
            future.assign(input_gain=3.0), var_names="reading", **PREDICT_KWARGS
        )


@pytest.mark.parametrize("output_gain", [1.0, 2.5], ids=["unchanged", "changed"])
def test_history_allows_static_input_downstream_of_lag(
    fitted_history: tuple[SCM, xr.Dataset, xr.Dataset], output_gain: float
) -> None:
    scm, posterior, future = fitted_history
    future = future.assign(output_gain=output_gain)
    prediction = scm.sample_posterior_predictive(
        future, var_names=["reading", "spread"], **PREDICT_KWARGS
    )
    expected = _expected_spread(posterior, future, previous_driver=7.0)
    xr.testing.assert_allclose(prediction["spread"], expected)


@pytest.mark.parametrize("output", ["total", "rebroadcast"])
def test_date_reduction_requires_independent_forecast_window(
    fitted_history: tuple[SCM, xr.Dataset, xr.Dataset], output: str
) -> None:
    scm, posterior, future = fitted_history
    with pytest.raises(ValueError, match=r"(?is)date.*history|history.*date"):
        scm.sample_posterior_predictive(future, var_names=output, **PREDICT_KWARGS)

    prediction = scm.sample_posterior_predictive(
        future, var_names=output, include_last_observations=False, **PREDICT_KWARGS
    )
    expected = _expected_spread(posterior, future, previous_driver=0.0).sum("date")
    if output == "rebroadcast":
        expected = expected + future["driver"]
    xr.testing.assert_allclose(prediction[output], expected)
