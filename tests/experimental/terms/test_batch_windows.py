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
"""Single and batched scores with explicit temporal windows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Named, Parameter


@dataclass(frozen=True)
class _FittedWindow:
    scm: SCM
    training: xr.Dataset
    dates: pd.DatetimeIndex
    posterior: xr.Dataset
    response: Named
    batch_response: Named


@pytest.fixture(scope="module")
def fitted_window() -> _FittedWindow:
    dates = pd.date_range("2025-01-01", periods=8).as_unit("us")
    training = xr.Dataset(
        {
            "driver": ("date", [1.0, 2.0, 3.0, 4.0]),
            "reading": ("date", [1.0, 2.2, 4.0, 5.5]),
            "batch_driver": ("date", [1.0, 2.0, 3.0, 4.0]),
            "control": ("date", [0.5, 1.5, 2.5, 3.5]),
            "batch_reading": ("date", [1.5, 3.95, 6.4, 8.85]),
        },
        coords={"date": dates[:4]},
    )
    fixed_lag = Data("driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": 0.5}, prefix="fixed_adstock"
    )
    response = (Parameter("gain", Prior("Normal")) * fixed_lag).named("response")
    sampled_lag = Data("batch_driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": Prior("Beta", alpha=2, beta=2)}
    )
    batch_response = (sampled_lag + Data("control")).named("batch_response")
    scm = SCM(
        Equation(observed="reading", mu=response, likelihood=Prior("Normal", sigma=1)),
        Equation(
            observed="batch_reading",
            mu=batch_response,
            likelihood=Prior("Normal", sigma=1),
        ),
    )
    posterior = (
        scm.fit(
            training.set_coords("driver"),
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
    return _FittedWindow(scm, training, dates, posterior, response, batch_response)


def test_dated_plans_use_only_explicit_history_and_continuation(
    fitted_window: _FittedWindow,
) -> None:
    scm, term = fitted_window.scm, fitted_window.response
    dates, training = fitted_window.dates, fitted_window.training
    gain = fitted_window.posterior["gain"]

    def assert_response(
        scores: xr.Dataset, values: list[float], index: pd.DatetimeIndex
    ) -> None:
        driver = xr.DataArray(values, dims="date", coords={"date": index})
        expected = gain * driver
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
            coords={"driver": ("date", [np.longdouble(7)]), "date": dates[6:7]}
        ),
    )
    xr.testing.assert_equal(windowed.inputs, future.inputs)
    assert_response(windowed.evaluate(plan), [5.0, 6.5, 9.5], dates[4:7])
    assert_response(windowed.evaluate(2 * plan), [8.0, 13.0, 12.0], dates[4:7])


def test_batches_preserve_temporal_windows(fitted_window: _FittedWindow) -> None:
    window = xr.Dataset(
        {
            "batch_driver": ("date", [5.0, 3.0, 8.0, 13.0]),
            "control": ("date", [1.0, 2.0, 4.0, 6.0]),
        },
        coords={"date": fitted_window.dates[4:]},
    )
    history = window.isel(date=slice(1))
    continuation = window.isel(date=slice(-1, None))
    scenario = Scenario(
        window.isel(date=slice(1, -1)), history=history, continuation=continuation
    )
    evaluator = fitted_window.scm.compile(
        {"response": fitted_window.batch_response, "shared_control": Data("control")},
        scenario,
    )
    alpha = fitted_window.posterior["adstock_alpha"]
    plans = xr.Dataset(
        {
            "batch_driver": (("date", "case"), [[3.0, 9.0, 11.0], [8.0, 2.0, 7.0]]),
            "control": window.control.isel(date=slice(1, -1)),
        },
        coords={"case": ["baseline", "front-loaded", "changed"]},
    )

    def assert_batch(scores: xr.Dataset, plans: xr.Dataset) -> None:
        current = xr.concat(
            [
                plans.batch_driver,
                continuation.batch_driver.expand_dims(case=plans.case),
            ],
            dim="date",
        )
        previous = current.shift(date=1, fill_value=history.batch_driver.item())
        control = xr.concat([plans.control, continuation.control], dim="date")
        expected = current + alpha * previous + control
        xr.testing.assert_identical(scores.case, plans.case)
        xr.testing.assert_identical(scores["sample"], alpha["sample"])
        xr.testing.assert_allclose(
            scores.response, expected.transpose(*scores.response.dims)
        )
        xr.testing.assert_equal(
            scores.shared_control, control.expand_dims(case=plans.case)
        )

    original = plans.copy(deep=True)
    batch = evaluator.evaluate_many(plans, dim="case", batch_size=2)
    xr.testing.assert_identical(plans, original)
    single = evaluator.evaluate(plans.sel(case="changed", drop=True))
    xr.testing.assert_allclose(batch.sel(case="changed", drop=True), single)

    changed = plans.assign(
        batch_driver=plans.batch_driver + 2.0, control=plans.control - 1.0
    ).sel(case=["changed", "baseline", "front-loaded"])
    original_changed = changed.copy(deep=True)
    warm = evaluator.evaluate_many(changed, dim="case", batch_size=1)
    xr.testing.assert_identical(changed, original_changed)
    for name in single.data_vars:
        assert batch[name].dims == warm[name].dims == ("case", *single[name].dims)
    assert_batch(batch, original)
    assert_batch(warm, original_changed)
