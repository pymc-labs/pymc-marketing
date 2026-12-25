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

import numpy as np
import pymc.dims as pmd
import pytensor.tensor as pt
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
    upper = np.finfo(float).tiny * 32
    lower = np.nextafter(upper, 0.0)
    only_b = (1 - a) * b
    maximum = np.finfo(float).max

    def table(*levels: float) -> Transform:
        # With binary inputs, the three players contribute bits 1, 2 and 4.
        index = a + 2 * b + c.sum("station").sum("level")
        # A power-of-two scale keeps the table's sum representable while
        # PyTensor hashes the constant, without rounding its entries.
        scores = pt.as_tensor_variable(np.asarray(levels, dtype=float) / len(levels))
        return Transform(
            index,
            lambda value: pmd.as_xtensor(
                scores[value.values.astype("int64") % len(levels)] * len(levels),
                dims=(),
            ),
        )

    evaluator = scm.compile(
        {
            "scalar": scalar,
            "threshold": ((1 - a) * lower + a * upper) * b * (1 - c),
            "tiny": only_b * (5 * np.finfo(float).smallest_subnormal)
            + (1 - only_b) * (upper / 2),
            "explosive": Transform(
                1000 * (a - b - c.sum("station").sum("level")), pmd.math.exp
            ),
            "limits": table(maximum, np.inf, maximum, -maximum),
            "midpoint": table(1.0, maximum, -(2.0**972), maximum - 2.0**971),
            "interacting": table(
                -(2.0**970),
                maximum,
                1.0,
                maximum,
                -(2.0**971),
                maximum,
                -(2.0**970),
                maximum,
            ),
            "grid": grid,
            "large": Transform(a, lambda v: v.astype("int64") + 2**53),
            "counts": Transform(a, lambda v: v.astype("uint64")),
            "signal": a,
            "phasor": Transform(a, lambda v: v.astype("complex128") * (1 - 1j)),
            "mixed": a * (1.0 - b) + float(2**55) * b,
            "tiers": float(2**120) * ((1 - a) * (1 - b) * (1 - c) + a * b * c)
            + float(2**60) * (1 - a) * (1 - b) * c
            + 6.0 * (1 - a) * b * (1 - c)
            - float(2**59) * (1 - a) * b * c,
            "inventory": Transform(a, lambda v: v.astype("int64"))
            + Transform(b, lambda v: v.astype("int64") * 2**55),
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


@pytest.mark.parametrize(("response", "small"), [("mixed", 0.5), ("inventory", 1.0)])
def test_shapley_retains_small_effects_next_to_large_levels(
    fitted_evaluator: FittedEvaluator, response: str, small: float
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    low = inputs.assign(a=0.0, b=0.0)
    high = inputs.assign(a=1.0, b=1.0)
    for start, end, sign in ((low, high, 1), (high, low, -1)):
        for players in (["a", "b"], ["b", "a"]):
            game = Attribution(evaluator, response, start, end, players)
            for batch_size in (1, 3, 4):
                result = game.shapley(batch_size=batch_size)
                # Efficiency alone cannot detect the loss of the small effect.
                assert result.sel(player="a").item() == sign * small
                assert result.sel(player="b").item() == sign * 2**55


def test_shapley_cancels_multiple_scales_before_rounding(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    game = Attribution(
        evaluator, "tiers", xr.zeros_like(inputs), xr.ones_like(inputs), ["a", "b", "c"]
    )
    # A's weighted 2**120 terms cancel, as do the 2**60 and 2**59
    # terms. Only the marginal -6 with weight 1/6 remains.
    for size in (1, 3, 8):
        np.testing.assert_array_equal(
            game.shapley(batch_size=size).sel(player="a"), -1.0
        )


def test_shapley_preserves_finite_extreme_contrasts(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    upper = np.finfo(float).max
    lower = 3.0 * 2**970
    game = Attribution(
        evaluator, "signal", inputs.assign(a=lower), inputs.assign(a=upper), ["a"]
    )
    assert game.shapley().item() == upper - lower
    game = Attribution(
        evaluator,
        "signal",
        inputs.assign(a=-3.0 * 2**968),
        inputs.assign(a=upper),
        ["a", "b", "c"],
    )
    np.testing.assert_array_equal(game.shapley(), [upper, 0.0, 0.0])
    unit = np.finfo(float).smallest_subnormal
    game = Attribution(
        evaluator,
        "signal",
        inputs.assign(a=unit),
        inputs.assign(a=3 * unit),
        ["a", "b"],
    )
    np.testing.assert_array_equal(game.shapley().values, [2 * unit, 0])


@pytest.mark.parametrize(
    ("response", "players"),
    [("midpoint", ["a", "b"]), ("interacting", ["a", "b", "c"])],
)
def test_small_residual_keeps_allocation_below_overflow_midpoint(
    fitted_evaluator: FittedEvaluator, response: str, players: list[str]
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    low = xr.zeros_like(inputs)
    high = xr.ones_like(inputs) if "c" in players else low.assign(a=1.0, b=1.0)
    forward = Attribution(evaluator, response, low, high, players)
    reverse = Attribution(evaluator, response, high, low, players)
    # The exact effect is max_float + 2**970 minus 1/2 or 1/6.
    for size in (1, 3, 8):
        assert forward.shapley(batch_size=size).sel(player="a") == np.finfo(float).max
        assert reverse.shapley(batch_size=size).sel(player="a") == -np.finfo(float).max


@pytest.mark.parametrize(
    "target",
    [
        2 * np.finfo(float).smallest_subnormal,
        float(2**54 - 4),
        np.nextafter(np.finfo(float).max, 0.0),
    ],
)
def test_null_players_do_not_change_real_or_complex_effect(
    fitted_evaluator: FittedEvaluator, target: float
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    reference = xr.zeros_like(inputs)
    alternative = xr.ones_like(inputs).assign(a=target)
    for response, expected in (
        ("signal", target),
        ("phasor", complex(target, -target)),
    ):
        game = Attribution(evaluator, response, reference, alternative, ["a", "b", "c"])
        np.testing.assert_array_equal(game.shapley(batch_size=3), [expected, 0, 0])


def test_subnormal_and_normal_terms_cancel_before_rounding(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    low, high = xr.zeros_like(inputs), xr.ones_like(inputs)
    unit = np.finfo(float).smallest_subnormal
    game = Attribution(evaluator, "threshold", low, high, ["a", "b", "c"])
    # The only nonzero marginal for a is 16 subnormal units, with weight 1/6.
    np.testing.assert_array_equal(game.shapley().sel(player="a"), 3 * unit)
    game = Attribution(evaluator, "tiny", low, low.assign(a=1.0, b=1.0), ["a", "b"])
    assert game.shapley().sel(player="a").item() == 8 * np.finfo(float).tiny - 4 * unit


def test_infinite_coalition_keeps_each_players_sign(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    low, high = xr.zeros_like(inputs), xr.ones_like(inputs)
    players = {
        "a": ["a"],
        "b": ["b"],
        "north": (inputs.c < 3).to_dataset(),
        "south": (inputs.c >= 3).to_dataset(),
    }
    game = Attribution(evaluator, "explosive", low, high, players)
    np.testing.assert_array_equal(game.shapley(), [np.inf, -np.inf, -np.inf, -np.inf])
    # Empty and {b} score max_float, {a} scores +inf, {a,b} scores -max_float.
    game = Attribution(evaluator, "limits", low, low.assign(a=1.0, b=1.0), ["a", "b"])
    np.testing.assert_array_equal(game.shapley(), [np.inf, -np.inf])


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
