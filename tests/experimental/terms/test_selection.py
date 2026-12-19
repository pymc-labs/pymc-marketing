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
"""Behavioral contracts for prediction of isolated SCM outputs."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Dot, Equation, Parameter, Ref

STATIONS = ["east", "west", "central"]
PREDICT_KWARGS = {"random_seed": 7, "progressbar": False}


@pytest.fixture(scope="module")
def fitted_selection() -> tuple[SCM, xr.Dataset]:
    gain = Parameter("gain", Prior("HalfNormal", sigma=1.0))
    features = Dot(
        var_name="features", name="weights", prior=Prior("Normal", dims="feature")
    )
    lagged_driver = Data("driver") >> GeometricAdstock(l_max=2, priors={"alpha": 0.5})
    calibration = Equation(
        observed="calibration",
        mu=gain * lagged_driver + features,
        likelihood=Prior("Normal", sigma=Prior("HalfNormal", sigma=1.0)),
    )
    unscaled = (2 * Data("load")).named("unscaled")
    reading = Equation(
        observed="reading",
        likelihood=Prior("Normal"),
        parameters={"sigma": (Ref("gain") * unscaled).named("spread")},
    )
    check = Equation(
        observed="check",
        mu=(2 * Ref("weights")).named("weight_effect"),
        likelihood=Prior("Normal", sigma=1.0),
    )
    train = xr.Dataset(
        {
            "driver": ("date", [0.5, 1.0, 0.2, 1.5]),
            "features": (
                ("date", "feature"),
                [[1.0, 2.0], [1.0, -0.5], [2.0, 0.0], [0.5, 1.0]],
            ),
            "calibration": ("date", [0.5, 0.2, 1.5, 1.1]),
            "load": ("station", [0.6, 1.3, 0.9]),
            "reading": ("station", [0.8, -0.5, 0.2]),
            "check": ("feature", [0.3, -0.4]),
        },
        coords={
            "station": STATIONS,
            "feature": ["width", "height"],
            "date": pd.date_range("2025-01-01", periods=4, freq="D"),
        },
    )
    scm = SCM(calibration, reading, check)
    # The unrelated calibration scale is fitted but deliberately not saved.
    fit = scm.fit(
        train,
        var_names=["gain", "weights"],
        draws=6,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    posterior = (
        fit["posterior"]
        .to_dataset()
        .assign_coords(chain=[21, 8], draw=[10, 13, 16, 19, 22, 25])
    )
    fit["posterior"] = posterior
    return scm, posterior


def test_selects_undated_likelihood_scale_without_calibration_inputs(
    fitted_selection: tuple[SCM, xr.Dataset],
) -> None:
    scm, posterior = fitted_selection
    future = xr.Dataset(
        {"load": ("station", [2.5, 1.4, 0.8])},
        coords={"station": STATIONS[::-1]},
    )
    scm.validate_prediction(future, var_names="spread")
    prediction = scm.sample_posterior_predictive(
        future, var_names="spread", **PREDICT_KWARGS
    )

    expected = 2 * posterior["gain"] * future["load"].sel(station=STATIONS)
    xr.testing.assert_allclose(prediction, expected.to_dataset(name="spread"))
    with pytest.raises(ValueError, match=r"\b(driver|features|date)\b"):
        scm.validate_prediction(future)


@pytest.mark.parametrize(
    ("name", "condition_on"), [("reading", ("reading",)), ("unscaled", ())]
)
def test_selection_without_parameters_preserves_sample_labels(
    fitted_selection: tuple[SCM, xr.Dataset],
    name: str,
    condition_on: tuple[str, ...],
) -> None:
    scm, posterior = fitted_selection
    values = xr.DataArray(
        [1.25, 3.5, 2.0], dims="station", coords={"station": STATIONS}
    )
    future = values.to_dataset(name="reading" if condition_on else "load")
    prediction = scm.sample_posterior_predictive(
        future, var_names=name, condition_on=condition_on, **PREDICT_KWARGS
    )

    expected = values if condition_on else 2 * values
    expected = expected.expand_dims(
        chain=posterior["chain"].values, draw=posterior["draw"].values
    )
    xr.testing.assert_equal(prediction, expected.to_dataset(name=name))


@pytest.mark.parametrize(("name", "factor"), [("weights", 1), ("weight_effect", 2)])
def test_dot_coefficient_and_reference_need_no_producer_inputs(
    fitted_selection: tuple[SCM, xr.Dataset], name: str, factor: int
) -> None:
    scm, posterior = fitted_selection
    empty = xr.Dataset()
    scm.validate_prediction(empty, var_names=name)
    prediction = scm.sample_posterior_predictive(
        empty, var_names=name, **PREDICT_KWARGS
    )

    xr.testing.assert_equal(
        prediction, (factor * posterior["weights"]).to_dataset(name=name)
    )
