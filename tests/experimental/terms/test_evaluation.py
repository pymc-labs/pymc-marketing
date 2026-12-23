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
"""Standalone deterministic SCM scores on labeled plans and explicit windows."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.tensor.shape import Shape_i
from pytensor.xtensor.type import as_xtensor

from pymc_marketing.experimental.terms import SCM, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Parameter, Ref, Transform


def _fit(scm: SCM, data: xr.Dataset) -> xr.Dataset:
    return (
        scm.fit(
            data,
            draws=6,
            tune=20,
            chains=2,
            cores=1,
            random_seed=49,
            progressbar=False,
            compute_convergence_checks=False,
        )["posterior"]
        .to_dataset()
        .stack(sample=("chain", "draw"))
    )


@pytest.fixture(scope="module")
def fitted_undated() -> tuple[SCM, xr.Dataset, xr.Dataset]:
    slope = Parameter("slope", Prior("Normal"))
    offset = Parameter("offset", Prior("Normal"))
    mean = (slope * Data("signal") + offset * Data("setting")).named("expected")
    scm = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
    )
    data = xr.Dataset(
        {
            "signal": ("station", [1.0, 3.0]),
            "setting": 2.0,
            "reading": ("station", [1.4, 3.6]),
        },
        coords={"station": ["east", "west"]},
    )
    # The fitted predictor is an auxiliary coordinate, not a dimension.
    return scm, data, _fit(scm, data.set_coords("signal"))


def test_undated_labeled_plans_keep_fixed_inputs_and_joint_draws(
    fitted_undated: tuple[SCM, xr.Dataset, xr.Dataset],
) -> None:
    scm, data, posterior = fitted_undated
    signal, setting = data["signal"], xr.DataArray(4.0)
    scenario = xr.Dataset({"signal": signal, "setting": setting.copy()})
    expected = Ref("expected")
    evaluator = scm.compile(
        {
            "mean": expected,
            "scaled": (2 * expected).named("scaled_mean"),
            "control": 2 * Data("setting"),
        },
        scenario,
        vary=("signal",),
    )
    template = evaluator.inputs
    assert set(template.data_vars) == {"signal"}
    xr.testing.assert_identical(template["signal"], xr.full_like(signal, float("nan")))
    scenario["setting"].values[...] = -10.0

    changed = xr.DataArray([5.0, -2.0], dims="station", coords=signal.coords)
    for plan in (signal, changed):
        template["signal"].values[:] = plan.values
        scores = evaluator.evaluate({"signal": template["signal"].isel(station=[1, 0])})
        joint = posterior["slope"] * plan + posterior["offset"] * setting
        xr.testing.assert_allclose(
            scores["mean"], joint.transpose(*scores["mean"].dims)
        )
        xr.testing.assert_allclose(scores["scaled"], 2 * scores["mean"])
        xr.testing.assert_equal(scores["control"], 2 * setting)
    assert evaluator.inputs["signal"].isnull().all()

    fixed = (
        xr.Dataset({"setting": setting}, coords={"signal": changed})
        .isel(station=[1, 0])
        .set_xindex("signal")
    )
    prediction = scm.sample_posterior_predictive(
        fixed,
        var_names="expected",
        random_seed=13,
        progressbar=False,
    )["expected"].stack(sample=("chain", "draw"))
    xr.testing.assert_allclose(
        scores["mean"], prediction.transpose(*scores["mean"].dims)
    )
    xr.testing.assert_allclose(
        scm.compile(expected, fixed, vary=()).evaluate().term, scores["mean"]
    )
    assert "signal" in fixed.xindexes
    scenario_with_labels = Scenario(fixed, vary=("signal",))
    auxiliary = scm.compile(expected, scenario_with_labels)
    assert set(auxiliary.inputs.data_vars) == {"signal"}
    rescaled = auxiliary.evaluate({"signal": signal}).term
    joint = posterior["slope"] * signal + posterior["offset"] * setting
    xr.testing.assert_allclose(rescaled, joint.transpose(*rescaled.dims))
    with pytest.raises(
        ValueError, match=r"Dimension coordinates.*station.*cannot vary"
    ):
        Scenario(fixed, vary=("station",))
    wrong = changed.assign_coords(station=["east", "wrong"]).to_dataset(name="signal")
    with pytest.raises(ValueError, match=r"labels.*station"):
        evaluator.evaluate(wrong)


def test_scalar_plans_and_no_plan_when_nothing_varies(
    fitted_undated: tuple[SCM, xr.Dataset, xr.Dataset],
) -> None:
    scm, data, posterior = fitted_undated
    evaluator = scm.compile(Ref("offset") * Data("setting"))
    xr.testing.assert_equal(evaluator.inputs, xr.Dataset({"setting": float("nan")}))
    xr.testing.assert_allclose(
        evaluator.evaluate(xr.Dataset({"setting": 3.0}))["term"],
        3 * posterior["offset"],
    )

    fixed = scm.compile(Ref("expected"), vary=())
    assert not fixed.inputs.variables
    joint = posterior["slope"] * data["signal"] + posterior["offset"] * data["setting"]
    result = fixed.evaluate()["term"]
    xr.testing.assert_allclose(result, joint.transpose(*result.dims))

    parameter_only = scm.compile(Ref("slope") + Ref("offset"))
    xr.testing.assert_allclose(
        parameter_only.evaluate()["term"], posterior["slope"] + posterior["offset"]
    )


@pytest.mark.parametrize("name", ["station", "sample", "chain", "draw"])
def test_score_names_cannot_replace_input_labels_or_posterior_indexes(
    fitted_undated: tuple[SCM, xr.Dataset, xr.Dataset], name: str
) -> None:
    scm, _, _ = fitted_undated
    with pytest.raises(ValueError, match=rf"{name}.*coordinates"):
        scm.compile({name: Ref("expected")})


def test_auxiliary_shape_uses_the_scoring_window_without_training_rows() -> None:
    dates = pd.date_range("2026-03-01", periods=4)
    signal = Data("signal")
    mean = (Parameter("gain") * signal).named("mean")
    scm = SCM(Equation(observed="y", mu=mean))
    train = xr.Dataset(
        {"signal": ("date", [1.0, 2.0, 3.0, 4.0]), "y": ("date", [1.0, 2.0, 3.0, 4.0])},
        coords={"date": dates},
    )
    _fit(scm, train)
    count = Transform(mean, lambda value: as_xtensor(Shape_i(0)(value.values)))
    plan = train[["signal"]].isel(date=slice(-2, None)).set_coords("signal")
    assert scm.compile(count, plan, vary=()).evaluate().term.item() == 2


def test_dated_plans_use_only_explicit_history_and_continuation() -> None:
    dates = pd.date_range("2025-01-01", periods=7).as_unit("us")
    training = xr.Dataset(
        {
            "driver": ("date", [1.0, 2.0, 3.0, 4.0]),
            "reading": ("date", [1.0, 2.2, 4.0, 5.5]),
        },
        coords={"date": dates[:4]},
    )
    lagged = Data("driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": 0.5}
    )
    term = (Parameter("gain", Prior("Normal")) * lagged).named("response")
    scm = SCM(
        Equation(observed="reading", mu=term, likelihood=Prior("Normal", sigma=1))
    )
    posterior = _fit(scm, training.set_coords("driver"))

    def assert_response(
        scores: xr.Dataset, values: list[float], index: pd.DatetimeIndex
    ) -> None:
        driver = xr.DataArray(values, dims="date", coords={"date": index})
        expected = posterior["gain"] * driver
        xr.testing.assert_allclose(
            scores["term"], expected.transpose(*scores["term"].dims)
        )

    fitted = scm.compile(term)
    xr.testing.assert_equal(
        fitted.inputs, xr.full_like(training[["driver"]], float("nan"))
    )
    assert_response(
        fitted.evaluate(training[["driver"]]), [1.0, 2.5, 4.0, 5.5], dates[:4]
    )

    plan = xr.Dataset({"driver": ("date", [3.0, 5.0])}, coords={"date": dates[4:6]})
    with pytest.raises(ValueError, match=r"Unknown varying inputs.*Driver"):
        scm.compile(term, dates=dates[4:6], vary=["Driver"])
    with pytest.raises(TypeError, match="vary must be a sequence"):
        scm.compile(term, dates=dates[4:6], vary="driver")
    future = scm.compile(term, dates=dates[4:6])
    xr.testing.assert_equal(future.inputs, xr.full_like(plan, float("nan")))
    assert_response(future.evaluate(plan), [3.0, 6.5], dates[4:6])
    # Ordinary prediction, unlike a standalone plan, prepends the fitted row.
    forecast = scm.sample_posterior_predictive(
        plan.set_coords("driver"),
        var_names="response",
        random_seed=13,
        progressbar=False,
    )
    assert_response(
        forecast.rename(response="term").stack(sample=("chain", "draw")),
        [5.0, 6.5],
        dates[4:6],
    )

    windowed = scm.compile(
        term,
        dates=dates[4:6],
        history=training[["driver"]]
        .isel(date=slice(-1, None))
        .astype(np.longdouble)
        .set_coords("driver"),
        continuation=xr.Dataset(
            coords={"driver": ("date", [np.longdouble(7)]), "date": dates[6:]}
        ),
    )
    xr.testing.assert_equal(windowed.inputs, future.inputs)
    assert_response(windowed.evaluate(plan), [5.0, 6.5, 9.5], dates[4:])
    assert_response(windowed.evaluate(2 * plan), [8.0, 13.0, 12.0], dates[4:])
