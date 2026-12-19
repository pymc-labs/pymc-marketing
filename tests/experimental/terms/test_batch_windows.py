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
"""Labeled batch evaluations with an explicit history and continuation."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Evaluator, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation


@pytest.fixture(scope="module")
def fitted_window() -> tuple[Evaluator, xr.DataArray, xr.Dataset]:
    dates = pd.date_range("2025-01-01", periods=8).as_unit("us")
    training = xr.Dataset(
        {
            "driver": ("date", [1.0, 2.0, 3.0, 4.0]),
            "control": ("date", [0.5, 1.5, 2.5, 3.5]),
            "reading": ("date", [1.5, 3.95, 6.4, 8.85]),
        },
        coords={"date": dates[:4]},
    )
    lagged = Data("driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": Prior("Beta", alpha=2, beta=2)}
    )
    control = Data("control")
    response = (lagged + control).named("response")
    scm = SCM(
        Equation(observed="reading", mu=response, likelihood=Prior("Normal", sigma=1))
    )
    posterior = scm.fit(
        training,
        draws=6,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )["posterior"].to_dataset()
    alpha = posterior["adstock_alpha"].stack(sample=("chain", "draw"))
    window = xr.Dataset(
        {
            "driver": ("date", [5.0, 3.0, 8.0, 13.0]),
            "control": ("date", [1.0, 2.0, 4.0, 6.0]),
        },
        coords={"date": dates[4:]},
    )
    scenario = Scenario(
        window.isel(date=slice(1, -1)),
        history=window.isel(date=slice(1)),
        continuation=window.isel(date=slice(-1, None)),
    )
    evaluator = scm.compile({"response": response, "shared_control": control}, scenario)
    return evaluator, alpha, window


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_batches_preserve_temporal_windows(
    fitted_window: tuple[Evaluator, xr.DataArray, xr.Dataset], batch_size: int
) -> None:
    evaluator, alpha, window = fitted_window
    plans = xr.Dataset(
        {
            "driver": (("date", "case"), [[3.0, 9.0, 11.0], [8.0, 2.0, 7.0]]),
            "control": window.control.isel(date=slice(1, -1)),
        },
        coords={"case": ["baseline", "front-loaded", "changed"]},
    )
    original_plans = plans.copy(deep=True)
    batch = evaluator.evaluate_many(plans, dim="case", batch_size=batch_size)
    xr.testing.assert_identical(plans, original_plans)
    xr.testing.assert_identical(batch.case, plans.case)

    for label in plans.case.values:
        single = evaluator.evaluate(plans.sel(case=label, drop=True))
        for name in single.data_vars:
            assert batch[name].dims == ("case", *single[name].dims)
        xr.testing.assert_allclose(batch.sel(case=label, drop=True), single)

    # Unnormalized two-tap adstock is current + alpha * previous, including both window boundaries.
    scored = window.isel(date=slice(1, None))
    current = xr.DataArray([11.0, 7.0, 13.0], dims="date", coords={"date": scored.date})
    previous = xr.DataArray([5.0, 11.0, 7.0], dims="date", coords={"date": scored.date})
    expected = current + alpha * previous + scored.control
    changed = batch.response.sel(case="changed", drop=True)
    xr.testing.assert_allclose(changed, expected.transpose(*changed.dims))
