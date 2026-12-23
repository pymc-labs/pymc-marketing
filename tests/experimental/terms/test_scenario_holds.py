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
"""Held observations cut stochastic paths in prediction and scoring."""

from dataclasses import dataclass

import pandas as pd
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, MediaTransform, Problem, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import (
    Data,
    Equation,
    ModelTerm,
    Named,
    Parameter,
    Ref,
    build_param,
)


@dataclass
class _FittedHold:
    scm: SCM
    train: xr.Dataset
    mean: Named


@pytest.fixture(scope="module")
def fitted_hold() -> _FittedHold:
    train = xr.Dataset(
        {
            "upstream": ("unit", [1.0, 3.0, 2.0]),
            "measured_x": ("unit", [1.5, 2.5, 2.0]),
            "dose": 1.0,
            "y": ("unit", [18.5, 30.0, 24.0]),
        },
        coords={"unit": ["east", "north", "west"]},
    )
    x = Equation(
        name="X",
        observed="measured_x",
        mu=Data("upstream"),
        likelihood=Prior("Normal", sigma=1),
    )
    gain = Parameter("gain", Prior("Normal", mu=1, sigma=0.5))
    rate = Parameter("rate", Prior("HalfNormal", sigma=2))
    propagated = (gain * (2 * x + 3 * Ref("X")) + rate * Data("dose")).named(
        "propagated"
    )
    mean = (propagated + 7 * Data("measured_x")).named("y_mean")
    scm = SCM(x, Equation(observed="y", mu=mean, likelihood=Prior("Normal", sigma=1)))
    scm.fit(
        train,
        draws=6,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return _FittedHold(scm, train, mean)


def _expected(
    posterior: xr.Dataset, held: xr.DataArray, dose: xr.DataArray
) -> xr.DataArray:
    return (5 * posterior["gain"] + 7) * held + posterior["rate"] * dose


@pytest.mark.parametrize(
    "selector", ["X", "measured_x"], ids=["equation", "observation"]
)
def test_held_scenario_predicts_scores_and_allocates_only_dose(
    fitted_hold: _FittedHold, selector: str
) -> None:
    scm = fitted_hold.scm
    assert scm.idata is not None
    posterior = scm.idata["posterior"].to_dataset().copy(deep=True)
    plan = xr.Dataset({"dose": 1.25})
    held = xr.DataArray(
        [4.0, -1.0, 6.0], dims="unit", coords={"unit": fitted_hold.train["unit"]}
    )
    scenario = Scenario(plan.assign(measured_x=held), condition_on=(selector,))

    prediction = scm.sample_posterior_predictive(
        scenario, var_names=["X", "y_mean"], random_seed=13, progressbar=False
    )
    expected = _expected(posterior, held, plan["dose"])
    xr.testing.assert_allclose(
        prediction["y_mean"], expected.transpose(*prediction["y_mean"].dims)
    )
    xr.testing.assert_equal(
        prediction["X"],
        held.broadcast_like(expected).transpose(*prediction["X"].dims).rename("X"),
    )

    evaluator = scm.compile(fitted_hold.mean, scenario)
    assert set(evaluator.inputs.data_vars) == {"dose"}
    expected_scores = expected.stack(sample=("chain", "draw"))
    score = evaluator.evaluate(plan).term
    xr.testing.assert_allclose(score, expected_scores.transpose(*score.dims))

    if selector == "X":
        problem = Problem(
            model=scm,
            terms=Ref("y_mean"),
            data=scenario,
            bounds={"dose": (0.0, 3.0)},
            objective=lambda e, u: e(u)["term"].sum("unit").mean("sample"),
        )
        assert set(problem.decisions.data_vars) == {"dose"}
        score = problem.evaluate(plan).term
        xr.testing.assert_allclose(score, expected_scores.transpose(*score.dims))

        solution = problem.solve(plan)
        assert solution.scipy.success and solution.feasible
        optimum = xr.Dataset({"dose": 3.0})
        xr.testing.assert_allclose(solution.allocation, optimum)
        optimum_mean = _expected(posterior, held, optimum["dose"])
        assert solution.objective == pytest.approx(
            float(optimum_mean.sum("unit").mean(("chain", "draw")))
        )
    xr.testing.assert_identical(scm.idata["posterior"].to_dataset(), posterior)


def test_held_observation_cannot_vary_even_when_read_as_raw_data(
    fitted_hold: _FittedHold,
) -> None:
    base = fitted_hold.train[["measured_x", "dose"]]
    scenario = Scenario(base, condition_on=["X"])
    raw = fitted_hold.scm.compile(Data("measured_x") + Data("dose"), scenario)
    assert set(raw.inputs) == {"dose"}
    xr.testing.assert_allclose(
        raw.evaluate(xr.Dataset({"dose": 3.0})).term, base.measured_x + 3.0
    )
    movable = Scenario(base, condition_on=("X",), vary=("dose", "measured_x"))
    message = r"Held observations cannot vary:.*measured_x"
    with pytest.raises(ValueError, match=message):
        fitted_hold.scm.compile(fitted_hold.mean, movable)
    with pytest.raises(ValueError, match=message):
        Problem(
            model=fitted_hold.scm,
            terms=fitted_hold.mean,
            data=movable,
            bounds={"dose": (0.0, 3.0), "measured_x": (0.0, 10.0)},
            objective=lambda e, u: e(u)["term"].sum("unit").mean("sample"),
        )


def test_unheld_stochastic_path_cannot_be_scored_at_training_values(
    fitted_hold: _FittedHold,
) -> None:
    term = Ref("propagated")
    scenario = Scenario(fitted_hold.train, vary=("dose",))
    message = r"stochastic Equation outputs \['X'\]"
    with pytest.raises(ValueError, match=message):
        fitted_hold.scm.compile(term, data=scenario)
    with pytest.raises(ValueError, match=message):
        Problem(
            model=fitted_hold.scm,
            terms=term,
            data=scenario,
            bounds={"dose": (0.0, 3.0)},
            objective=lambda e, u: e(u)["term"].sum("unit").mean("sample"),
        )


def test_observation_history_is_only_required_where_a_lag_reads_it() -> None:
    dates = pd.date_range("2026-03-01", periods=7).as_unit("us")
    stage = Equation(
        name="stage",
        observed="meter",
        mu=Data("driver"),
        likelihood=Prior("Normal", sigma=1),
    )
    mean = MediaTransform(
        Ref("stage"),
        GeometricAdstock(l_max=2, normalize=False, priors={"alpha": 0.5}),
    ).named("smoothed")
    scm = SCM(stage, Equation(observed="reported", mu=mean))
    train = xr.Dataset(
        {
            name: ("date", [1.0, 2.0, 3.0, 4.0])
            for name in ("driver", "meter", "reported")
        },
        coords={"date": dates[:4]},
    )
    posterior = scm.fit(
        train,
        draws=6,
        tune=10,
        chains=1,
        cores=1,
        random_seed=79,
        progressbar=False,
        compute_convergence_checks=False,
    )["posterior"].to_dataset()
    history = xr.Dataset({"meter": ("date", [40.0])}, coords={"date": dates[3:4]})
    base = xr.Dataset({"meter": ("date", [3.0, 5.0])}, coords={"date": dates[4:6]})
    suffix = xr.Dataset({"meter": ("date", [7.0])}, coords={"date": dates[6:]})
    held = Scenario(base, condition_on=["meter"], history=history, continuation=suffix)
    expected = xr.DataArray([23.0, 6.5, 9.5], dims="date", coords={"date": dates[4:]})
    xr.testing.assert_allclose(scm.compile(mean, held).evaluate().term, expected)
    draws = scm.sample_posterior_predictive(
        held, var_names=["reported", "smoothed"], progressbar=False
    )
    expected_draws = expected.expand_dims(chain=posterior.chain, draw=posterior.draw)
    xr.testing.assert_allclose(
        draws.smoothed, expected_draws.transpose(*draws.smoothed.dims)
    )
    xr.testing.assert_equal(
        draws.reported.coords.to_dataset(), expected_draws.coords.to_dataset()
    )

    forecast = base.rename(meter="driver")
    prefix = history.assign(driver=history.meter)
    missing = Scenario(forecast, history=prefix.drop_vars("meter"))
    message = r"History is missing date-indexed inputs: \['meter'\]"
    # Discover the measured ancestor even when stage is not a requested output.
    with pytest.raises(ValueError, match=message):
        scm.validate_prediction(missing, var_names="smoothed")

    outputs = ["stage", "smoothed", "reported"]
    generated = Scenario(forecast, history=prefix)
    simulated = scm.sample_posterior_predictive(
        generated, var_names=outputs, random_seed=15, progressbar=False
    )
    expected_draws = simulated.stage + 0.5 * simulated.stage.shift(
        date=1, fill_value=40.0
    )
    xr.testing.assert_allclose(simulated.smoothed, expected_draws)
    expected_coords = forecast.coords.to_dataset().assign_coords(
        chain=posterior.chain, draw=posterior.draw
    )
    xr.testing.assert_equal(simulated.reported.coords.to_dataset(), expected_coords)

    with pytest.raises(ValueError, match=message):
        scm.validate_prediction(missing, var_names=outputs)


class _PeriodChange(ModelTerm):
    required_history = 1

    def __init__(self, source: Ref) -> None:
        self.source = source

    def create_variable(self) -> XTensorVariable:
        values = ptx.as_xtensor(build_param(self.source))
        previous = ptx.concat(
            [values.isel(date=slice(1)) * 0, values.isel(date=slice(-1))],
            dim="date",
        )
        return values - previous


@pytest.fixture(scope="module")
def fitted_change() -> tuple[SCM, pd.DatetimeIndex]:
    dates = pd.date_range("2026-03-01", periods=6).as_unit("us")
    count = Equation(name="count", observed="meter", likelihood=Prior("Poisson", mu=3))
    change = _PeriodChange(Ref("count")).named("count_change")
    scm = SCM(count, Equation(observed="reported", mu=change))
    train = xr.Dataset(
        {
            "meter": ("date", [1.0, 2.0, 3.0, 5.0]),
            "reported": ("date", [0.8, 1.2, 1.1, 2.1]),
        },
        coords={"date": dates[:4]},
    )
    scm.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=86,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm, dates


def test_fitted_history_rejects_lossy_held_observation(
    fitted_change: tuple[SCM, pd.DatetimeIndex],
) -> None:
    scm, dates = fitted_change
    future = xr.Dataset({"meter": ("date", [2**53 + 1])}, coords={"date": dates[4:5]})
    with pytest.raises(
        ValueError, match=r"Held observation 'meter'.*lose integer precision"
    ):
        scm.sample_posterior_predictive(
            future, condition_on=("count",), var_names="count_change", progressbar=False
        )


@pytest.mark.parametrize(
    ("history_value", "base_value", "tail_value", "expected_values"),
    [
        pytest.param(2**53 + 1, 2.0, 3, None, id="lossy-history"),
        pytest.param(1, 2.0, 2**53 + 1, None, id="lossy-continuation"),
        pytest.param(1, 2**63 - 1, 3.0, None, id="rounds-out-of-int64-range"),
        pytest.param(
            2**53 + 2, float(2**53 + 4), 2**53 + 6, [2, 2], id="exact-float-promotion"
        ),
        pytest.param(2**53 + 1, 2**53 + 2, 2**53 + 3, [1, 1], id="all-integer"),
    ],
)
def test_held_windows_preserve_measurement_precision(
    fitted_change: tuple[SCM, pd.DatetimeIndex],
    history_value: int | float,
    base_value: int | float,
    tail_value: int | float,
    expected_values: list[int] | None,
) -> None:
    scm, dates = fitted_change

    def window(value: int | float, row: int) -> xr.Dataset:
        return xr.Dataset(
            {"meter": ("date", [value])}, coords={"date": dates[row : row + 1]}
        )

    scenario = Scenario(
        window(base_value, 4),
        condition_on=("count",),
        history=window(history_value, 3),
        continuation=window(tail_value, 5),
    )
    if expected_values is None:
        message = r"Held observation 'meter'.*lose integer precision"
        with pytest.raises(ValueError, match=message):
            scm.sample_posterior_predictive(
                scenario, var_names="count_change", random_seed=17, progressbar=False
            )
        with pytest.raises(ValueError, match=message):
            scm.compile(Ref("count_change"), scenario)
    else:
        expected = xr.DataArray(
            expected_values, dims="date", coords={"date": dates[4:]}
        )
        xr.testing.assert_equal(
            scm.compile(Ref("count_change"), scenario).evaluate().term, expected
        )
        forecast = scm.sample_posterior_predictive(
            scenario, var_names="count_change", random_seed=17, progressbar=False
        ).count_change
        xr.testing.assert_equal(forecast, expected.broadcast_like(forecast))
