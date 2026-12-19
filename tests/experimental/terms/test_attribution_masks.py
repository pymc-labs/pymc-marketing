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
"""Attribution on labeled plan cells with a fixed forecast window."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Attribution, Evaluator, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Parameter

type FittedWindow = tuple[Evaluator, xr.Dataset, xr.DataArray]
type MaskPlans = tuple[xr.Dataset, xr.Dataset, dict[str, xr.Dataset]]


@pytest.fixture(scope="module")
def fitted_window() -> FittedWindow:
    dates = pd.date_range("2025-01-01", periods=8).as_unit("us")
    inputs = xr.Dataset(
        {
            "driver": (
                ("date", "site"),
                [
                    [1.0, 2.0],
                    [2.0, 3.0],
                    [1.0, 4.0],
                    [3.0, 1.0],
                    [8.0, 7.0],
                    [4.0, 8.0],
                    [7.0, 9.0],
                    [5.0, 3.0],
                ],
            ),
            "control": ("date", [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            "adjustment": ("date", [0.0, 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0]),
        },
        coords={"date": dates, "site": ["west", "east"]},
    )
    lagged = Data("driver") >> GeometricAdstock(
        l_max=2, priors={"alpha": 0.5}, normalize=False
    )
    slope = Parameter("slope", Prior("Normal"))
    response = (slope * lagged + Data("control") + Data("adjustment")).named("response")
    scm = SCM(
        Equation(observed="reading", mu=response, likelihood=Prior("Normal", sigma=1))
    )
    training = inputs.isel(date=slice(4))
    driver = training.driver
    reading = (
        0.8 * (driver + 0.5 * driver.shift(date=1, fill_value=0))
        + training.control
        + training.adjustment
    )
    posterior = scm.fit(
        training.assign(reading=reading),
        draws=6,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )["posterior"].to_dataset()
    plan = inputs.isel(date=slice(5, 7))
    evaluator = scm.compile(
        {"response": response},
        Scenario(
            plan,
            history=inputs.isel(date=slice(4, 5)),
            continuation=inputs.isel(date=slice(7, 8)),
        ),
    )
    slope_draws = posterior.slope.stack(sample=("chain", "draw"))
    return evaluator, inputs.isel(date=slice(5, None)), slope_draws


@pytest.fixture
def mask_plans(fitted_window: FittedWindow) -> MaskPlans:
    _, window, _ = fitted_window
    reference = window.isel(date=slice(2)).copy(deep=True)
    delta = np.array([[0.0, -4.0], [6.0, 0.0]])
    alternative = reference.assign(driver=reference.driver + delta)
    west = (reference.site == "west") & (reference.date == reference.date.isel(date=-1))
    east = (reference.site == "east") & (reference.date == reference.date.isel(date=0))
    masks = {
        "last-west": west.to_dataset(name="driver"),
        "first-east": east.to_dataset(name="driver"),
    }
    return reference, alternative, masks


def _expected_mask_effects(window: xr.Dataset, slope: xr.DataArray) -> xr.DataArray:
    # The last planned west change contributes 6 now and 0.5 * 6 on fixed continuation.
    lagged_changes = xr.DataArray(
        [[[0.0, 0.0], [6.0, 0.0], [3.0, 0.0]], [[0.0, -4.0], [0.0, -2.0], [0.0, 0.0]]],
        dims=("player", "date", "site"),
        coords={
            "player": ["last-west", "first-east"],
            "date": window.date,
            "site": window.site,
        },
    )
    return lagged_changes * slope


def test_cell_players_keep_labels_draws_and_fixed_continuation(
    fitted_window: FittedWindow, mask_plans: MaskPlans
) -> None:
    evaluator, window, slope = fitted_window
    reference, alternative, masks = mask_plans
    reference = reference.sel(site=["east", "west"]).transpose("site", "date")
    masks["last-west"] = (
        masks["last-west"].sel(site=["east", "west"]).transpose("date", "site")
    )
    attribution = Attribution(evaluator, "response", reference, alternative, masks)
    expected = _expected_mask_effects(window, slope)
    response_dims = evaluator.evaluate(alternative)["response"].dims

    joint = attribution.joint()
    assert joint.dims == response_dims
    # The expected date index includes the fixed continuation but excludes history.
    xr.testing.assert_allclose(joint, expected.sum("player").transpose(*response_dims))
    for player in masks:
        contrast = attribution.contrast([player])
        xr.testing.assert_allclose(
            contrast, expected.sel(player=player, drop=True).transpose(*response_dims)
        )
    for allocation in (
        attribution.removal(batch_size=1),
        attribution.shapley(batch_size=2),
    ):
        assert allocation.dims == ("player", *response_dims)
        xr.testing.assert_allclose(allocation, expected.transpose(*allocation.dims))


def test_grouped_whole_inputs_receive_their_combined_effect(
    fitted_window: FittedWindow, mask_plans: MaskPlans
) -> None:
    evaluator, window, slope = fitted_window
    reference, alternative, _ = mask_plans
    alternative = alternative.assign(
        control=alternative.control + np.array([1.0, -2.0]),
        adjustment=alternative.adjustment + np.array([2.0, 3.0]),
    )
    players = {
        "driver-and-control": ["driver", "control"],
        "adjustment-only": ("adjustment",),
    }
    attribution = Attribution(evaluator, "response", reference, alternative, players)
    control_effect = xr.DataArray(
        [1.0, -2.0, 0.0], dims="date", coords={"date": window.date}
    )
    adjustment_effect = xr.DataArray(
        [2.0, 3.0, 0.0], dims="date", coords={"date": window.date}
    )
    combined = _expected_mask_effects(window, slope).sum("player") + control_effect
    expected = xr.concat(
        [combined, adjustment_effect.broadcast_like(combined)],
        dim=xr.IndexVariable("player", list(players)),
    )
    response_dims = evaluator.evaluate(alternative)["response"].dims
    xr.testing.assert_allclose(
        attribution.contrast(["driver-and-control"]), combined.transpose(*response_dims)
    )
    for allocation in (
        attribution.removal(batch_size=1),
        attribution.shapley(batch_size=2),
    ):
        assert allocation.dims == ("player", *response_dims)
        xr.testing.assert_allclose(allocation, expected.transpose(*allocation.dims))


def test_attribution_snapshots_plans_and_masks(
    fitted_window: FittedWindow, mask_plans: MaskPlans
) -> None:
    evaluator, window, slope = fitted_window
    reference, alternative, masks = mask_plans
    attribution = Attribution(evaluator, "response", reference, alternative, masks)
    reference.driver.values[:] += 10
    alternative.driver.values[:] -= 3
    masks["last-west"].driver.values[:] = False
    contrast = attribution.contrast(["last-west"])
    expected = _expected_mask_effects(window, slope).sel(player="last-west", drop=True)
    xr.testing.assert_allclose(contrast, expected.transpose(*contrast.dims))


@pytest.mark.parametrize(
    "invalidate",
    [
        pytest.param(lambda west, east: west | east, id="overlapping-cells"),
        pytest.param(lambda west, east: west & False, id="empty-player"),
        pytest.param(
            lambda west, east: west.assign_coords(site=["west", "other"]),
            id="wrong-label",
        ),
        pytest.param(
            lambda west, east: west.assign_coords(site=["west", "west"]),
            id="duplicate-label",
        ),
        pytest.param(
            lambda west, east: west.isel(site=0, drop=True), id="missing-dimension"
        ),
        pytest.param(lambda west, east: west.astype(int), id="non-boolean"),
        pytest.param(
            lambda west, east: west.rename({"driver": "unknown"}), id="unknown-input"
        ),
    ],
)
def test_rejects_invalid_player_masks(
    fitted_window: FittedWindow,
    mask_plans: MaskPlans,
    invalidate: Callable[[xr.Dataset, xr.Dataset], xr.Dataset],
) -> None:
    evaluator, _, _ = fitted_window
    reference, alternative, masks = mask_plans
    masks["last-west"] = invalidate(masks["last-west"], masks["first-east"])
    with pytest.raises((TypeError, ValueError)):
        Attribution(evaluator, "response", reference, alternative, masks)
