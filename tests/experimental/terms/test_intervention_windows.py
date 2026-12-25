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
"""Dated equation replacements preserve measured prefixes and fixed tails."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, MediaTransform, Problem, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Parameter, Ref


@dataclass
class _FittedWindow:
    scm: SCM
    base: xr.Dataset
    history: xr.Dataset
    continuation: xr.Dataset
    assignment: xr.DataArray


@pytest.fixture(scope="module")
def fitted_window() -> _FittedWindow:
    dates = pd.date_range("2026-03-01", periods=7).as_unit("us")
    regions = ["east", "west"]
    readings = [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]]
    train = xr.Dataset(
        {
            "driver": (("date", "region"), readings),
            "meter": (("date", "region"), readings),
            "reported": (
                ("date", "region"),
                [[2.0, 3.0], [3.5, 5.0], [5.0, 6.5], [6.5, 8.0]],
            ),
            "control": ("date", [1.0, 1.0, 1.0, 1.0]),
            "setting": 2.0,
            "other": 4.0,
            "adjusted": ("date", [4.0, 6.0, 6.0, 6.0]),
        },
        coords={"date": dates[:4], "region": regions},
    )
    upstream = Equation(
        name="X",
        observed="meter",
        mu=Data("driver"),
        likelihood=Prior("Normal", sigma=1),
    )
    lagged = MediaTransform(
        Ref("X"), GeometricAdstock(l_max=2, normalize=False, priors={"alpha": 0.5})
    )
    response = (lagged + Data("control")).named("response")
    standalone = (2 * Data("setting")).named("standalone")
    static = Equation(
        observed="other",
        mu=standalone + Parameter("offset", Prior("Normal")),
        likelihood=Prior("Normal", sigma=1),
    )
    adjusted = MediaTransform(
        static * Data("control"),
        GeometricAdstock(l_max=2, normalize=False, priors={"alpha": 0.5}),
    ).named("adjusted_mean")
    scm = SCM(
        upstream,
        Equation(observed="reported", mu=response, likelihood=Prior("Normal", sigma=1)),
        static,
        Equation(observed="adjusted", mu=adjusted, likelihood=Prior("Normal", sigma=1)),
    )
    scm.fit(
        train,
        draws=6,
        tune=12,
        chains=1,
        cores=1,
        random_seed=42,
        progressbar=False,
        compute_convergence_checks=False,
    )
    history = xr.Dataset(
        {"meter": (("date", "region"), [[40.0, 80.0]]), "control": ("date", [0.0])},
        coords={"date": dates[3:4], "region": regions},
    )
    base = xr.Dataset({"control": ("date", [1.0, 2.0])}, coords={"date": dates[4:6]})
    continuation = xr.Dataset({"control": ("date", [4.0])}, coords={"date": dates[6:]})
    assignment = xr.DataArray(
        [[3.0, 11.0], [5.0, 13.0], [7.0, 17.0]],
        dims=("date", "region"),
        coords={"date": dates[4:], "region": regions},
    )
    return _FittedWindow(scm, base, history, continuation, assignment)


def test_dated_replacement_template_needs_dates_but_not_predictors(
    fitted_window: _FittedWindow,
) -> None:
    fit = fitted_window
    assignments = {"meter": fit.assignment}
    with pytest.raises(ValueError, match="Provide dates"):
        fit.scm.prediction_template(var_names="X", interventions=assignments)

    assigned = fit.scm.prediction_template(
        var_names="X", dates=fit.base.get_index("date"), interventions=assignments
    )
    assert set(assigned.variables) == {"date"}
    case = Scenario(assigned, interventions=assignments, continuation=fit.continuation)
    result = fit.scm.sample_posterior_predictive(
        case, var_names="X", progressbar=False
    ).X
    expected = fit.assignment.expand_dims(chain=result.chain, draw=result.draw)
    xr.testing.assert_allclose(result, expected.transpose(*result.dims))


def test_replacement_splices_measured_history_and_scores_fixed_tail(
    fitted_window: _FittedWindow,
) -> None:
    fit = fitted_window
    assignments = {
        "meter": fit.assignment.isel(region=[1, 0]).transpose("region", "date")
    }
    template = fit.scm.prediction_template(
        var_names="response",
        dates=fit.base.get_index("date"),
        interventions=assignments,
    )
    assert set(template.data_vars) == {"control"}
    template["control"] = fit.base.control
    scenario = Scenario(
        template,
        history=fit.history,
        continuation=fit.continuation,
        interventions=assignments,
    )
    expected = fit.assignment.copy(data=[[24.0, 52.0], [8.5, 20.5], [13.5, 27.5]])
    prediction = fit.scm.sample_posterior_predictive(
        scenario, var_names="response", random_seed=15, progressbar=False
    ).response
    expected_draws = expected.expand_dims(chain=prediction.chain, draw=prediction.draw)
    xr.testing.assert_allclose(prediction, expected_draws.transpose(*prediction.dims))

    evaluator = fit.scm.compile(Ref("response"), scenario)
    problem = Problem(
        model=fit.scm,
        terms=Ref("response"),
        data=scenario,
        bounds={"control": (0.0, 6.0)},
        objective=lambda e, u: e(u)["term"].sum(("date", "region")),
    )
    for score in (evaluator.evaluate(fit.base).term, problem.evaluate(fit.base).term):
        xr.testing.assert_allclose(score, expected.transpose(*score.dims))

    result = problem.solve(fit.base)
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, xr.full_like(fit.base, 6.0))
    assert result.objective == pytest.approx(164.0)


@pytest.mark.parametrize(
    ("invalid", "message", "scoring"),
    [
        (
            "dates",
            r"Intervention 'X': Coordinate labels for dimension 'date' do not match",
            False,
        ),
        (
            "short_assignment",
            r"Intervention 'X': Coordinate labels for dimension 'date' do not match",
            True,
        ),
        ("dimension", r"Intervention 'X' must have dimensions", False),
        (
            "labels",
            r"Intervention 'X': Coordinate labels for dimension 'region' do not match",
            True,
        ),
        ("precision", r"Intervention 'X'.*lose integer precision", False),
        ("precision", r"Intervention 'X'.*lose integer precision", True),
    ],
)
def test_replacement_rejects_misaligned_or_lossy_policy(
    fitted_window: _FittedWindow, invalid: str, message: str, scoring: bool
) -> None:
    fit = fitted_window
    assignment = fit.assignment
    if invalid == "dates":
        assignment = assignment.assign_coords(
            date=assignment.indexes["date"] + pd.Timedelta(days=1)
        )
    elif invalid == "short_assignment":
        assignment = assignment.isel(date=slice(0, -1))
    elif invalid == "dimension":
        assignment = assignment.rename(region="market")
    elif invalid == "labels":
        assignment = assignment.assign_coords(region=["east", "north"])
    elif invalid == "precision":
        assignment = xr.full_like(assignment, 2**53 + 1, dtype=np.int64)

    scenario = Scenario(
        fit.base,
        history=fit.history,
        continuation=fit.continuation,
        interventions={"meter": assignment},
    )
    with pytest.raises(ValueError, match=message):
        if scoring:
            fit.scm.compile(Ref("response"), scenario)
        else:
            fit.scm.validate_prediction(scenario, var_names="response")


def test_replacement_requires_measured_history(fitted_window: _FittedWindow) -> None:
    fit = fitted_window
    scenario = Scenario(
        fit.base,
        history=fit.history.drop_vars("meter"),
        continuation=fit.continuation,
        interventions={"meter": fit.assignment},
    )
    message = r"Intervention 'X' requires measured history for observation 'meter'"
    with pytest.raises(ValueError, match=message):
        fit.scm.validate_prediction(scenario, var_names="response")
    with pytest.raises(ValueError, match=message):
        fit.scm.compile(Ref("response"), scenario)


def test_static_intervention_cannot_change_inputs_used_by_a_lag_in_history(
    fitted_window: _FittedWindow,
) -> None:
    fit = fitted_window
    case = Scenario(
        fit.base,
        history=fit.history.assign(control=fit.history.control + 1),
        interventions={"other": 10.0},
    )
    with pytest.raises(ValueError, match=r"Static intervention.*history"):
        fit.scm.validate_prediction(case, var_names="adjusted_mean")
    with pytest.raises(ValueError, match=r"Static intervention.*history"):
        fit.scm.compile(Ref("adjusted_mean"), case)

    independent = Scenario(fit.base, interventions={"other": 10.0})
    expected = fit.base.control.copy(data=[10.0, 25.0])
    score = fit.scm.compile(Ref("adjusted_mean"), independent).evaluate(fit.base)
    xr.testing.assert_allclose(score.term, expected)


def test_inactive_dated_replacement_does_not_require_dates_or_predictors(
    fitted_window: _FittedWindow,
) -> None:
    fit = fitted_window
    assignments = {"meter": fit.assignment}
    template = fit.scm.prediction_template(
        var_names="standalone", interventions=assignments
    )
    assert set(template.variables) == {"setting"}
    data = template.assign(setting=3.0)
    scenario = Scenario(data, interventions=assignments)
    prediction = fit.scm.sample_posterior_predictive(
        scenario, var_names="standalone", random_seed=15, progressbar=False
    ).standalone
    assert prediction.dims == ("chain", "draw")
    xr.testing.assert_allclose(prediction, xr.full_like(prediction, 6.0))
    evaluator = fit.scm.compile(Ref("standalone"), scenario)
    xr.testing.assert_allclose(evaluator.evaluate(data).term, xr.DataArray(6.0))
