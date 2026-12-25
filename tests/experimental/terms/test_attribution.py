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
"""Exact attribution for undated, paired deterministic scores."""

import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Attribution, Evaluator
from pymc_marketing.terms import Data, Equation, Parameter, Transform

type FittedEvaluator = tuple[Evaluator, xr.Dataset, xr.DataArray]


@pytest.fixture(scope="module")
def fitted_evaluator() -> FittedEvaluator:
    a, b, c = Data("a"), Data("b"), Data("c")
    slope = Parameter("slope", Prior("Normal", sigma=0.1))
    scalar = a + b + a * b
    grid = slope * (1 + c) * scalar
    scm = SCM(
        Equation(observed="reading", mu=grid, likelihood=Prior("Normal", sigma=2))
    )
    inputs = xr.Dataset(
        {
            "a": 1.0,
            "b": 2.0,
            "c": (("station", "level"), [[1.0, 2.0], [3.0, 4.0]]),
        },
        coords={"station": ["north", "south"], "level": [20, 10]},
    )
    posterior = (
        scm.fit(
            inputs.assign(reading=1 + inputs["c"]),
            draws=4,
            tune=12,
            chains=2,
            cores=1,
            random_seed=49,
            progressbar=False,
            compute_convergence_checks=False,
        )["posterior"]
        .to_dataset()
        .stack(sample=("chain", "draw"))
    )
    evaluator = scm.compile(
        {
            "scalar": scalar,
            "grid": grid,
            "large": Transform(a, lambda v: v.astype("int64") + 2**53),
            "counts": Transform(a, lambda v: v.astype("uint64")),
        }
    )
    return evaluator, inputs, posterior["slope"]


def test_scalar_attribution_owns_plans_and_reuses_coalitions(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    reference = xr.zeros_like(inputs)
    alternative = reference.copy(deep=True).assign(a=2.0, b=3.0)
    players = ["a", "b"]
    attribution = Attribution(evaluator, "scalar", reference, alternative, players)

    expected_shapley = xr.DataArray(
        [5.0, 6.0], dims="player", coords={"player": players}
    )
    xr.testing.assert_allclose(attribution.shapley(max_coalitions=4), expected_shapley)
    xr.testing.assert_identical(reference, xr.zeros_like(inputs))
    xr.testing.assert_identical(alternative, xr.zeros_like(inputs).assign(a=2.0, b=3.0))

    reference["a"].values[...] = 9.0
    alternative["b"].values[...] = -10.0
    players.clear()
    xr.testing.assert_allclose(attribution.joint(), xr.DataArray(11.0))
    xr.testing.assert_allclose(attribution.contrast([]), xr.DataArray(0.0))
    xr.testing.assert_allclose(attribution.contrast(["a"]), xr.DataArray(2.0))
    xr.testing.assert_allclose(attribution.contrast(["b"]), xr.DataArray(3.0))
    xr.testing.assert_allclose(
        attribution.removal(batch_size=1), expected_shapley.copy(data=[8.0, 9.0])
    )
    xr.testing.assert_allclose(attribution.shapley(batch_size=3), expected_shapley)


@pytest.mark.parametrize(
    ("response", "before", "after", "expected"),
    [("large", 0, 1, 1), ("counts", 2, 1, -1)],
)
def test_integer_response_differences_are_neither_rounded_nor_wrapped(
    fitted_evaluator: FittedEvaluator,
    response: str,
    before: int,
    after: int,
    expected: int,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    analysis = Attribution(
        evaluator, response, inputs.assign(a=before), inputs.assign(a=after), ["a"]
    )
    assert analysis.joint().item() == expected
    assert analysis.removal().item() == expected
    assert analysis.shapley(batch_size=1).item() == expected


def test_masked_cells_preserve_grid_and_paired_draws(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, reference, slope = fitted_evaluator
    change = reference["c"].copy(data=[[2.0, 0.0], [-1.0, 2.0]])
    alternative = reference.assign(a=2.0, b=4.0, c=reference["c"] + change)
    north = change.where(change.station == "north", 0)
    south = change - north
    north_mask = (
        (north != 0).transpose("level", "station").isel(level=[1, 0], station=[1, 0])
    )
    attribution = Attribution(
        evaluator,
        "grid",
        reference,
        alternative,
        {
            "first": ("a",),
            "second": ["b"],
            "north": north_mask.to_dataset(),
            "south": (south != 0).to_dataset(),
        },
        player_dim="effect",
    )
    north_mask.values[...] = False

    dims = evaluator.evaluate(reference)["grid"].dims
    q = 1 + reference["c"]
    effects = xr.IndexVariable("effect", ["first", "second", "north", "south"])
    joint = slope * (9 * q + 14 * change)
    xr.testing.assert_allclose(attribution.joint(), joint.transpose(*dims))
    xr.testing.assert_allclose(
        attribution.contrast(["first", "north"]),
        (slope * (3 * q + 8 * north)).transpose(*dims),
    )
    removal = slope * xr.concat(
        [5 * (q + change), 6 * (q + change), 14 * north, 14 * south], dim=effects
    )
    xr.testing.assert_allclose(
        attribution.removal(batch_size=3), removal.transpose("effect", *dims)
    )

    # Expanding (1 + c) * (a + b + a*b) in the changes gives 3q, 4q, 5dc
    # for the single effects, 2q, 3dc, 4dc for the pairs, and 2dc for the triple.
    expected = slope * xr.concat(
        [
            4 * q + 13 * change / 6,
            5 * q + 8 * change / 3,
            55 * north / 6,
            55 * south / 6,
        ],
        dim=effects,
    )
    actual = attribution.shapley(batch_size=3)
    xr.testing.assert_identical(actual["sample"], slope["sample"])
    xr.testing.assert_allclose(actual, expected.transpose("effect", *dims))


def test_coalition_limit_counts_empty_and_full_plans(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, reference, _ = fitted_evaluator
    alternative = reference.assign(a=2.0, b=3.0)
    attribution = Attribution(evaluator, "scalar", reference, alternative, ["a", "b"])

    with pytest.raises(ValueError, match="coalition"):
        attribution.shapley(max_coalitions=3)
    xr.testing.assert_allclose(
        attribution.shapley(max_coalitions=4).sum("player"), attribution.joint()
    )


@pytest.mark.parametrize("invalid", ["overlap", "uncovered", "labels"])
def test_masks_require_disjoint_complete_and_labeled_coverage(
    fitted_evaluator: FittedEvaluator, invalid: str
) -> None:
    evaluator, reference, _ = fitted_evaluator
    alternative = reference.assign(c=reference["c"] + 1)
    first = reference["c"] < 3
    second = ~first
    if invalid == "overlap":
        second = first | second
    elif invalid == "uncovered":
        second = reference["c"] > 3
    else:
        second = second.assign_coords(level=[20, 99])

    with pytest.raises(ValueError):
        Attribution(
            evaluator,
            "grid",
            reference,
            alternative,
            {"first": first.to_dataset(), "second": second.to_dataset()},
        )
