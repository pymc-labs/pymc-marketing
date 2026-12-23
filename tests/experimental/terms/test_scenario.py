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
"""Shared Scenario window and decision semantics across SCM consumers."""

import pandas as pd
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, Problem, Scenario
from pymc_marketing.terms import Data, Equation, ModelTerm, Parameter
from pymc_marketing.terms._graph import BuildContext, GraphTerm

type FittedSeries = tuple[SCM, ModelTerm, pd.DatetimeIndex]


class _LaggedSum(GraphTerm):
    required_history = 1

    @property
    def data_vars(self) -> tuple[str, ...]:
        return ("driver", "control")

    def _build(self, context: BuildContext) -> XTensorVariable:
        values = context.data("driver") * context.data("control")
        lagged = ptx.concat(
            [values.isel(date=slice(0, 1)) * 0.0, values.isel(date=slice(None, -1))],
            dim="date",
        )
        return values + lagged


def _driver(values: list[float], dates: pd.DatetimeIndex) -> xr.Dataset:
    return xr.Dataset(
        {"driver": (("date", "station"), [[value] for value in values])},
        coords={"date": dates, "station": ["north"]},
    )


def _base_window(dates: pd.DatetimeIndex) -> xr.Dataset:
    return _driver([3.0, 5.0], dates[4:6]).assign(control=1.0)


def _fit(mean: ModelTerm, data: xr.Dataset, *, tune: int, random_seed: int) -> SCM:
    scm = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
    )
    scm.fit(
        data,
        draws=6,
        tune=tune,
        chains=1,
        cores=1,
        random_seed=random_seed,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm


@pytest.fixture(scope="module")
def fitted_lag() -> FittedSeries:
    dates = pd.date_range("2025-01-01", periods=7, freq="7D").as_unit("us")
    term = _LaggedSum().named("signal")
    train = _driver([1.0, 1.0, 1.0, 4.0], dates[:4]).assign(
        control=2.0, reading=_driver([2.0, 4.0, 4.0, 10.0], dates[:4]).driver
    )
    mean = term + Parameter("offset", Prior("Normal", mu=0, sigma=1))
    return _fit(mean, train, tune=12, random_seed=42), term, dates


def _problem(
    scm: SCM, term: ModelTerm, scenario: Scenario, *, vary_control: bool = False
) -> Problem:
    bounds = {"driver": (0.0, 10.0)}
    if vary_control:
        bounds["control"] = (0.0, 10.0)
    return Problem(
        model=scm,
        terms=term,
        data=scenario,
        bounds=bounds,
        objective=lambda e, u: e(u)["term"].sum("date").sum("station"),
    )


def _assert_prediction(scm: SCM, scenario: Scenario, expected: xr.DataArray) -> None:
    signal = scm.sample_posterior_predictive(
        scenario, var_names=["signal"], random_seed=17, progressbar=False
    ).signal
    expected = expected.expand_dims(chain=signal.chain, draw=signal.draw)
    xr.testing.assert_equal(signal, expected.transpose(*signal.dims))


def test_explicit_windows_agree_and_own_their_values(fitted_lag: FittedSeries) -> None:
    scm, term, dates = fitted_lag
    history = _driver([2.0], dates[3:4])
    base = _base_window(dates)
    continuation = _driver([7.0], dates[6:])
    vary = ["driver"]
    scenario = Scenario(base, vary=vary, history=history, continuation=continuation)
    plan = base[["driver"]].copy(deep=True)
    original = base.copy(deep=True)
    original_history = history.copy(deep=True)
    original_continuation = continuation.copy(deep=True)

    base.driver.values[:] = 99.0
    base.control.values[...] = 99.0
    history.driver.values[:] = 99.0
    continuation.driver.values[:] = 99.0
    vary.append("control")
    scenario.data.control.values[...] = 88.0
    scenario.data.driver.values[:] = 88.0
    detached_history = scenario.history
    detached_continuation = scenario.continuation
    assert detached_history is not None and detached_continuation is not None
    detached_history.driver.values[:] = 88.0
    detached_continuation.driver.values[:] = 88.0

    evaluator = scm.compile(term, scenario)
    problem = _problem(scm, term, scenario)
    template = xr.full_like(plan, float("nan"))
    xr.testing.assert_identical(evaluator.inputs, template)
    xr.testing.assert_identical(problem.decisions, template)

    scm.validate_prediction(scenario, var_names=["signal"])
    changed = _driver([6.0, 10.0, 13.0], dates[4:]).driver
    changed_plan = plan + 1.0
    xr.testing.assert_equal(evaluator.evaluate(changed_plan).term, changed)
    xr.testing.assert_equal(problem.evaluate(changed_plan).term, changed)

    expected = _driver([5.0, 8.0, 12.0], dates[4:]).driver
    _assert_prediction(scm, scenario, expected)
    xr.testing.assert_equal(evaluator.evaluate(plan).term, expected)
    xr.testing.assert_equal(problem.evaluate(plan).term, expected)
    xr.testing.assert_identical(scenario.data, original)
    xr.testing.assert_identical(scenario.history, original_history)
    xr.testing.assert_identical(scenario.continuation, original_continuation)
    assert scenario.vary == ("driver",)
    assert scenario.condition_on == ()

    result = problem.solve(plan)
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, xr.full_like(plan, 10.0))


def test_reusable_scenario_selects_the_same_columns_from_every_window(
    fitted_lag: FittedSeries,
) -> None:
    scm, term, dates = fitted_lag
    data = _driver([3.0, 5.0, 7.0], dates[4:])
    shared = data.assign(other=2.0 * data.driver, control=1.0, reading=-data.driver)
    scenario = Scenario(
        shared.isel(date=slice(2)),
        vary=["driver", "other"],
        continuation=shared.isel(date=slice(2, None)),
    )
    plan = data.isel(date=slice(2))
    expected = _driver([3.0, 8.0, 12.0], dates[4:]).driver
    _assert_prediction(scm, scenario, expected)
    xr.testing.assert_equal(scm.compile(term, scenario).evaluate(plan).term, expected)
    xr.testing.assert_equal(_problem(scm, term, scenario).evaluate(plan).term, expected)
    conflict = Scenario(
        scenario.data, continuation=shared.isel(date=[2]).assign(control=2.0)
    )
    with pytest.raises(ValueError, match="control"):
        scm.validate_prediction(conflict, var_names="signal")
    with pytest.raises(ValueError, match="control"):
        scm.compile(term, conflict)
    alternate = scm.compile(Data("other"), scenario)
    xr.testing.assert_equal(
        alternate.evaluate(scenario.data[["other"]]).term, shared.other
    )


def test_default_scenario_has_no_prefix_or_implicit_plan(
    fitted_lag: FittedSeries,
) -> None:
    scm, term, dates = fitted_lag
    base = _base_window(dates)
    scenario = Scenario(base)
    expected = _driver([3.0, 8.0], dates[4:6]).driver
    _assert_prediction(scm, scenario, expected)
    evaluator = scm.compile(term, data=scenario)
    with pytest.raises(ValueError, match=r"missing.*driver"):
        evaluator.evaluate()
    xr.testing.assert_equal(evaluator.evaluate(base)["term"], expected)


def test_scoring_cannot_vary_a_static_control_inside_the_prefix(
    fitted_lag: FittedSeries,
) -> None:
    scm, term, dates = fitted_lag
    base = _base_window(dates)
    scenario = Scenario(base, history=_driver([2.0], dates[3:4]))
    _assert_prediction(scm, scenario, _driver([5.0, 8.0], dates[4:6]).driver)
    with pytest.raises(ValueError, match=r"(?i)static.*control"):
        scm.compile(term, scenario)
    with pytest.raises(ValueError, match=r"(?i)static.*control"):
        _problem(scm, term, scenario, vary_control=True)


def test_continuation_requires_matching_station_labels(
    fitted_lag: FittedSeries,
) -> None:
    scm, term, dates = fitted_lag
    base = _base_window(dates)
    continuation = _driver([7.0], dates[6:]).assign_coords(station=["south"])
    scenario = Scenario(base, vary=["driver"], continuation=continuation)
    message = "Coordinate labels for dimension 'station' do not match"
    with pytest.raises(ValueError, match=message):
        scm.validate_prediction(scenario, var_names=["signal"])
    with pytest.raises(ValueError, match=message):
        scm.compile(term, scenario)


def test_temporal_continuation_cannot_skip_a_date(fitted_lag: FittedSeries) -> None:
    scm, term, dates = fitted_lag
    base = _base_window(dates)
    continuation = _driver([7.0], dates[6:] + pd.Timedelta(days=7))
    scenario = Scenario(base, vary=["driver"], continuation=continuation)
    message = "consecutive at the fitted cadence"
    with pytest.raises(ValueError, match=message):
        scm.sample_posterior_predictive(scenario, var_names=["signal"])
    with pytest.raises(ValueError, match=message):
        _problem(scm, term, scenario)


def test_scenario_rejects_separate_role_and_window_arguments(
    fitted_lag: FittedSeries,
) -> None:
    scm, term, dates = fitted_lag
    base = _base_window(dates)
    scenario = Scenario(base, vary=["driver"])
    with pytest.raises((TypeError, ValueError), match="Scenario"):
        scm.validate_prediction(
            scenario, var_names=["signal"], condition_on=["reading"]
        )
    with pytest.raises((TypeError, ValueError), match="Scenario"):
        scm.sample_posterior_predictive(
            scenario, var_names=["signal"], include_last_observations=True
        )
    with pytest.raises((TypeError, ValueError), match="Scenario"):
        scm.compile(term, scenario, vary=["driver"])
    with pytest.raises((TypeError, ValueError), match="Scenario"):
        Problem(
            model=scm,
            terms=term,
            data=scenario,
            carryover=1,
            bounds={"driver": (0.0, 10.0)},
            objective=lambda e, u: e(u)["term"].sum("date").sum("station"),
        )


@pytest.fixture(scope="module")
def fitted_irregular() -> FittedSeries:
    dates = pd.to_datetime(
        [
            "2024-12-27",
            "2025-01-03",
            "2025-01-06",
            "2025-01-15",
            "2025-01-28",
            "2025-02-02",
        ]
    ).as_unit("us")
    signal = (2.0 * Data("driver")).named("signal")
    gain = Parameter("gain", Prior("Normal"))
    load_mean = (gain * Data("load")).named("load_mean")
    train = _driver([0.5, 1.0, 2.0, 3.0], dates[:4]).assign(
        load=("date", [1.0, 2.0, 0.5, 3.0])
    )
    reading = 2.0 * train.driver + train["load"].copy(data=[1.2, 1.8, 0.3, 3.1])
    scm = _fit(
        signal + load_mean, train.assign(reading=reading), tune=20, random_seed=49
    )
    return scm, signal, dates


def test_non_temporal_fit_forecasts_unseen_irregular_dataset(
    fitted_irregular: FittedSeries,
) -> None:
    scm, _, _ = fitted_irregular
    future = xr.Dataset(
        {"load": ("date", [3.0, 5.0, 1.5])},
        coords={"date": pd.to_datetime(["2025-03-04", "2025-03-18", "2025-03-27"])},
    )
    assert scm.idata is not None
    gain = scm.idata.posterior.gain
    prediction = scm.sample_posterior_predictive(
        future, var_names="load_mean", random_seed=13, progressbar=False
    )
    xr.testing.assert_allclose(prediction.load_mean, gain * future["load"])


def test_irregular_non_temporal_scenario_supports_explicit_windows(
    fitted_irregular: FittedSeries,
) -> None:
    scm, term, dates = fitted_irregular
    base = _driver([3.0, 5.0], dates[3:5])
    history = _driver([2.0], dates[2:3])
    continuation = _driver([7.0], dates[5:])
    scenario = Scenario(base, history=history, continuation=continuation)
    expected = _driver([6.0, 10.0, 14.0], dates[3:]).driver
    _assert_prediction(scm, scenario, expected)
    xr.testing.assert_equal(
        scm.compile(term, scenario).evaluate(base)["term"], expected
    )
    xr.testing.assert_equal(
        _problem(scm, term, scenario).evaluate(base)["term"], expected
    )

    fixed = Scenario(base, vary=(), history=history, continuation=continuation)
    evaluator = scm.compile(term, fixed)
    xr.testing.assert_equal(evaluator.evaluate()["term"], expected)
    with pytest.raises(ValueError, match=r"extra.*driver"):
        evaluator.evaluate(base)
