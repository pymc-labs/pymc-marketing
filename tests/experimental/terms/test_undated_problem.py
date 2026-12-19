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
"""Original-unit optimization without a required calendar."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import as_xtensor

from pymc_marketing.experimental.terms import SCM, Problem
from pymc_marketing.terms import Data, Equation, ModelTerm, Parameter, Product, Sum


def _fit(term: ModelTerm | Product | Sum, train: xr.Dataset) -> SCM:
    model = SCM(
        Equation(
            observed="y",
            mu=term + Parameter("intercept", Prior("Normal", mu=0, sigma=1)),
            likelihood=Prior("Normal", sigma=1),
        )
    )
    model.fit(
        train,
        draws=8,
        tune=12,
        chains=1,
        cores=1,
        random_seed=42,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return model


def test_undated_scalar_quadratic_preserves_original_units_and_parameter_defaults() -> (
    None
):
    x = Data("x")
    model = _fit(x, xr.Dataset({"x": 1.0, "y": 1.0}))
    problem = Problem(
        model=model,
        terms=x,
        objective=lambda e, u: (
            -((e.decided(e(u)["term"]) - e.parameter("target")) ** 2)
        ),
        bounds={"x": (0.0, 6.0)},
        parameters={"target": 3.0},
    )
    initial = xr.Dataset({"x": 1.0})
    xr.testing.assert_identical(problem.decisions, xr.Dataset({"x": float("nan")}))

    bounded = problem.solve(initial, parameters={"target": 8.0})
    assert bounded.scipy.success and bounded.feasible
    xr.testing.assert_allclose(bounded.allocation, xr.Dataset({"x": 6.0}), atol=1e-8)
    assert bounded.objective == pytest.approx(-4.0, abs=1e-8)

    result = problem.solve(initial)
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, xr.Dataset({"x": 3.0}), atol=1e-8)
    assert result.objective == pytest.approx(0.0, abs=1e-10)
    scores = problem.evaluate(result.allocation)
    xr.testing.assert_allclose(scores, xr.Dataset({"term": 3.0}), atol=1e-8)
    xr.testing.assert_identical(scores, model.compile(x).evaluate(result.allocation))

    with pytest.raises(ValueError, match=r"Constraint dimensions .*date.*not labeled"):
        Problem(
            model=model,
            terms=x,
            objective=lambda e, u: e(u)["term"],
            bounds={"x": (0.0, 6.0)},
            constraints=[
                {"type": "ineq", "fun": lambda e, u: as_xtensor([1.0], dims=("date",))}
            ],
        )


def test_undated_callbacks_align_parameters_and_constraints_on_arbitrary_axes() -> None:
    target = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("station", "grade"),
        coords={"station": ["south", "north"], "grade": [20, 10]},
    )
    floor = xr.DataArray(
        [1.0, 0.5], dims="station", coords={"station": ["north", "south"]}
    )
    initial = xr.Dataset({"x": xr.full_like(target, 2.0)})
    x = Data("x")
    model = _fit(x, initial.assign(y=initial["x"]))
    problem = Problem(
        model=model,
        terms={"response": x},
        objective=lambda e, u: (
            -((e(u)["response"] - e.parameter("target")) ** 2)
            .sum("station")
            .sum("grade")
        ),
        bounds={"x": (0.0, 6.0)},
        parameters={"target": target},
        constraints=[
            {"type": "ineq", "fun": lambda e, u: e(u)["response"] - e.constant(floor)}
        ],
    )
    expected = target + 0.5
    result = problem.solve(
        initial.isel(station=[1, 0]),
        parameters={
            "target": expected.isel(grade=[1, 0]).transpose("grade", "station")
        },
        options={"ftol": 1e-12},
    )
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(
        result.allocation, expected.to_dataset(name="x"), atol=1e-7
    )
    xr.testing.assert_allclose(result.constraints[0], expected - floor, atol=1e-7)
    assert result.objective == pytest.approx(0.0, abs=1e-10)
    xr.testing.assert_allclose(
        problem.evaluate(result.allocation),
        expected.to_dataset(name="response"),
        atol=1e-7,
    )


def test_scalar_decision_scores_on_irregular_dates_without_a_temporal_term() -> None:
    dates = pd.DatetimeIndex(
        ["2025-01-03", "2025-01-08", "2025-01-20"], dtype="datetime64[us]"
    )
    weights = xr.DataArray([2.0, 3.0, 5.0], dims="date", coords={"date": dates})
    level = Data("level")
    offset = Data("offset")
    term = level * weights
    model = _fit(
        term + offset,
        xr.Dataset({"level": 1.0, "offset": xr.zeros_like(weights), "y": weights}),
    )
    target = 3.0 * weights
    problem = Problem(
        model=model,
        terms=term,
        dates=dates,
        objective=lambda e, u: (
            -((e.decided(e(u)["term"]) - e.parameter("target")) ** 2).sum("date")
        ),
        bounds={"level": (0.0, 6.0)},
        parameters={"target": target.isel(date=[2, 0, 1])},
    )
    result = problem.solve(xr.Dataset({"level": 1.0}))
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, xr.Dataset({"level": 3.0}), atol=1e-8)
    assert result.objective == pytest.approx(0.0, abs=1e-10)
    scores = problem.evaluate(result.allocation)
    xr.testing.assert_allclose(scores, target.to_dataset(name="term"), atol=1e-8)
    xr.testing.assert_identical(
        scores, model.compile(term, dates=dates).evaluate(result.allocation)
    )

    with pytest.raises(ValueError, match=r"(?i)date"):
        Problem(
            model=model,
            terms=offset,
            objective=lambda e, u: e(u)["term"].sum("date"),
            bounds={"offset": (0.0, 6.0)},
        )
