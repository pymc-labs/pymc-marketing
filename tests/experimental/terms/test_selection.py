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

from pymc_marketing.experimental.terms import SCM, Scenario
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


def test_template_follows_the_selected_inputs_not_the_joint_models_clock(
    fitted_selection,
):
    scm, posterior = fitted_selection
    template = scm.prediction_template(var_names="spread")
    assert set(template.data_vars) == {"load"}
    assert tuple(template.dims) == ("station",)
    assert template.station.values.tolist() == STATIONS
    assert template["load"].isnull().all()
    with pytest.raises(ValueError, match="nonfinite"):
        scm.validate_prediction(template, var_names="spread")
    template["load"].values[:] = [1.0, 0.5, 3.0]
    prediction = scm.sample_posterior_predictive(
        template, var_names="spread", **PREDICT_KWARGS
    )
    xr.testing.assert_allclose(prediction.spread, 2 * posterior.gain * template["load"])
    assert scm.prediction_template(var_names="spread")["load"].isnull().all()
    assert not scm.prediction_template(var_names="weights").variables
    with pytest.raises(ValueError, match="do not use dates"):
        scm.prediction_template(dates=["2026-01-03"], var_names="spread")


def test_template_swaps_an_active_mechanism_for_its_held_observation(fitted_selection):
    scm, _ = fitted_selection
    dates = pd.date_range("2025-01-05", periods=2)
    with pytest.raises(ValueError, match="Provide dates"):
        scm.prediction_template(var_names="calibration")
    template = scm.prediction_template(dates=dates, var_names="calibration")
    assert set(template.data_vars) == {"driver", "features"}
    assert template.features.dims == ("date", "feature")
    assert template.feature.values.tolist() == ["width", "height"]
    assert template.get_index("date").equals(dates)
    assert template.features.isnull().all() and template.driver.isnull().all()
    held = scm.prediction_template(
        dates=dates, var_names="calibration", condition_on=["calibration"]
    )
    assert set(held.data_vars) == {"calibration"}
    assert held.calibration.dims == ("date",)
    held.calibration.values[:] = [17.0, 19.0]
    result = scm.sample_posterior_predictive(
        held, var_names="calibration", condition_on=["calibration"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(
        result.calibration.isel(chain=0, draw=0, drop=True), held.calibration
    )


def test_undated_hold_cuts_a_date_reduction_out_of_the_template():
    total = Equation(
        observed="total", mu=(Parameter("gain") * Data("signal")).sum("date")
    )
    downstream = Equation(observed="reading", mu=(2 * Ref("total")).named("expected"))
    model = SCM(total, downstream)
    train = xr.Dataset(
        {
            "signal": (("date", "station"), [[1.0, 2.0], [3.0, 4.0]]),
            "total": ("station", [4.0, 6.0]),
            "reading": ("station", [8.0, 12.0]),
        },
        coords={"date": pd.date_range("2026-01-01", periods=2), "station": ["a", "b"]},
    )
    model.fit(
        train,
        draws=6,
        tune=8,
        chains=1,
        cores=1,
        random_seed=42,
        progressbar=False,
        compute_convergence_checks=False,
    )
    selection = {"var_names": "expected", "condition_on": ["total"]}
    held = model.prediction_template(**selection)
    assert set(held.data_vars) == {"total"} and set(held.dims) == {"station"}
    with pytest.raises(ValueError, match="do not use dates"):
        model.prediction_template(**selection, dates=["2026-01-03"])
    held["total"].values[:] = [4.0, 9.0]
    result = model.sample_posterior_predictive(held, **selection, **PREDICT_KWARGS)
    xr.testing.assert_equal(
        result.expected.isel(chain=0, draw=0, drop=True), 2 * held["total"]
    )

    assignments = {"total": held["total"]}
    template = model.prediction_template(
        var_names="expected", interventions=assignments
    )
    assert not template.variables
    case = Scenario(template, interventions=assignments)
    model.validate_prediction(case, var_names="expected")
    predicted = model.sample_posterior_predictive(
        case, var_names="expected", **PREDICT_KWARGS
    )
    xr.testing.assert_equal(predicted, result)
    with pytest.raises(ValueError, match="both held"):
        model.prediction_template(**selection, interventions=assignments)


def test_coordinate_only_template_and_scalar_predictor_do_not_invent_axes():
    train = xr.Dataset(
        {"level": 1.0, "sensor": ("date", [1.0, 2.0, 3.0])},
        coords={"date": pd.date_range("2026-01-01", periods=3)},
    )
    mean = (Data("level") + Parameter("intercept")).named("mean")
    scm = SCM(Equation(observed="sensor", mu=mean))
    scm.fit(
        train,
        draws=6,
        tune=8,
        chains=1,
        cores=1,
        random_seed=42,
        progressbar=False,
        compute_convergence_checks=False,
    )
    scalar = scm.prediction_template(var_names="mean")
    assert not scalar.dims and scalar.level.isnull()
    with pytest.raises(ValueError, match="Provide dates"):
        scm.prediction_template()
    template = scm.prediction_template(dates=["2027-01-01", "2027-02-13"])
    assert template.level.dims == ()
    assert template.sizes == {"date": 2}
    result = scm.sample_posterior_predictive(template.fillna(2), **PREDICT_KWARGS)
    xr.testing.assert_equal(result.date, template.date)
    with pytest.raises(ValueError, match="unique"):
        scm.prediction_template(dates=["2027-01-01", "2027-01-01"])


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
