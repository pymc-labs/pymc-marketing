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
    cell_reference = (
        reference.sel(site=["east", "west"]).transpose("site", "date").copy(deep=True)
    )
    cell_alternative = alternative.copy(deep=True)
    masks["last-west"] = (
        masks["last-west"].sel(site=["east", "west"]).transpose("date", "site")
    )
    cells = Attribution(evaluator, "response", cell_reference, cell_alternative, masks)
    expected = _expected_mask_effects(window, slope)

    cell_reference.driver.values[:] += 10
    cell_alternative.driver.values[:] -= 3
    masks["last-west"].driver.values[:] = False
    original_reference = cell_reference.copy(deep=True)
    original_alternative = cell_alternative.copy(deep=True)
    original_masks = {name: mask.copy(deep=True) for name, mask in masks.items()}

    response_dims = evaluator.evaluate(alternative)["response"].dims

    def assert_allocations(game: Attribution, expected: xr.DataArray) -> None:
        for allocation in (game.removal(batch_size=1), game.shapley(batch_size=2)):
            assert allocation.dims == ("player", *response_dims)
            xr.testing.assert_allclose(allocation, expected.transpose(*allocation.dims))

    joint = cells.joint()
    assert joint.dims == response_dims
    # The expected date index includes the fixed continuation but excludes history.
    lagged_effect = expected.sum("player")
    xr.testing.assert_allclose(joint, lagged_effect.transpose(*response_dims))
    xr.testing.assert_allclose(
        cells.contrast(["last-west"]),
        expected.sel(player="last-west", drop=True).transpose(*response_dims),
    )
    assert_allocations(cells, expected)

    # The same evaluator must rebind a coalition varying three inputs, then return to driver only.
    grouped_alternative = alternative.assign(
        control=alternative.control + np.array([1.0, -2.0]),
        adjustment=alternative.adjustment + np.array([2.0, 3.0]),
    )
    players = {
        "driver-and-control": ["driver", "control"],
        "adjustment-only": ("adjustment",),
    }
    grouped = Attribution(
        evaluator, "response", reference, grouped_alternative, players
    )
    control_effect = xr.DataArray(
        [1.0, -2.0, 0.0], dims="date", coords={"date": window.date}
    )
    adjustment_effect = xr.DataArray(
        [2.0, 3.0, 0.0], dims="date", coords={"date": window.date}
    )
    combined = lagged_effect + control_effect
    expected_groups = xr.concat(
        [combined, adjustment_effect.broadcast_like(combined)],
        dim=xr.IndexVariable("player", list(players)),
    )
    xr.testing.assert_allclose(
        grouped.contrast(["driver-and-control"]), combined.transpose(*response_dims)
    )
    assert_allocations(grouped, expected_groups)
    xr.testing.assert_allclose(
        cells.contrast(["first-east"]),
        expected.sel(player="first-east", drop=True).transpose(*response_dims),
    )

    xr.testing.assert_identical(cell_reference, original_reference)
    xr.testing.assert_identical(cell_alternative, original_alternative)
    assert tuple(masks) == tuple(original_masks)
    for name, mask in original_masks.items():
        xr.testing.assert_identical(masks[name], mask)


@pytest.mark.parametrize(
    ("invalidate", "match"),
    [
        pytest.param(
            lambda west, east: (west | east, east),
            r"overlaps another player on input 'driver'",
            id="overlapping-cells",
        ),
        pytest.param(
            lambda west, east: (west & False, west | east),
            "must select at least one input cell",
            id="empty-player",
        ),
        pytest.param(
            lambda west, east: (west.assign_coords(site=["west", "other"]), east),
            "Coordinate labels for dimension 'site'",
            id="wrong-label",
        ),
        pytest.param(
            lambda west, east: (west.assign_coords(site=["west", "west"]), east),
            "Coordinate labels for dimension 'site'",
            id="duplicate-label",
        ),
        pytest.param(
            lambda west, east: (west.isel(site=0, drop=True), east),
            "must be boolean with dimensions",
            id="missing-dimension",
        ),
        pytest.param(
            lambda west, east: (west.astype(int), east),
            "must be boolean with dimensions",
            id="non-boolean",
        ),
        pytest.param(
            lambda west, east: (west.rename({"driver": "unknown"}), east),
            "Unknown player input 'unknown'",
            id="unknown-input",
        ),
    ],
)
def test_rejects_invalid_player_masks(
    fitted_window: FittedWindow,
    mask_plans: MaskPlans,
    invalidate: Callable[[xr.Dataset, xr.Dataset], tuple[xr.Dataset, xr.Dataset]],
    match: str,
) -> None:
    evaluator, _, _ = fitted_window
    reference, alternative, masks = mask_plans
    west, east = invalidate(masks["last-west"], masks["first-east"])
    with pytest.raises(ValueError, match=match):
        Attribution(
            evaluator,
            "response",
            reference,
            alternative,
            {"first-east": east, "last-west": west},
        )
