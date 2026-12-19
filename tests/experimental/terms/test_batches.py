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
"""Labeled batched scoring on the same joint samples as single plans."""

from collections.abc import Callable

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Evaluator
from pymc_marketing.terms import Data, Equation, Parameter, Ref

type FittedEvaluator = tuple[Evaluator, xr.Dataset, xr.Dataset]


@pytest.fixture(scope="module")
def fitted_evaluator() -> FittedEvaluator:
    signal, control, bias = Data("signal"), Data("control"), Data("bias")
    slope = Parameter("slope", Prior("Normal"))
    offset = Parameter("offset", Prior("Normal"))
    mean = (slope * signal + offset * control + bias).named("expected")
    scm = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
    )
    inputs = xr.Dataset(
        {
            "signal": (("station", "level"), [[1.0, 3.0, 2.0], [4.0, 1.0, 5.0]]),
            "control": ("station", [2.0, -1.0]),
            "bias": 0.5,
        },
        coords={"station": ["west", "east"], "level": [30, 10, 20]},
    )
    posterior = (
        scm.fit(
            inputs.assign(reading=0.6 * inputs["signal"] + inputs["control"]),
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
    evaluator = scm.compile(
        {
            "score": Ref("expected"),
            "raw": 2 * signal,
            "shared_control": 2 * control,
            "scalar": 2 * bias,
            "offset_only": offset,
        }
    )
    return evaluator, inputs, posterior


def test_batches_align_labeled_plans_and_keep_draws_paired(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, posterior = fitted_evaluator
    labels = ["reference", "change", "repeat", "control", "last"]
    signal = inputs["signal"].expand_dims(candidate=labels).copy(deep=True)
    signal.loc[dict(candidate="change", station="east", level=10)] = -7.0
    plans = inputs.assign(signal=signal).isel(station=[1, 0], level=[2, 0, 1])
    plans["signal"] = plans["signal"].transpose("level", "candidate", "station")
    original = plans.copy(deep=True)

    actual = evaluator.evaluate_many(plans, dim="candidate", batch_size=2)

    singles = xr.concat(
        [evaluator.evaluate(plans.sel(candidate=label, drop=True)) for label in labels],
        dim=signal["candidate"],
    )
    xr.testing.assert_allclose(actual, singles)
    oracle = {
        "score": posterior["slope"] * signal
        + posterior["offset"] * inputs["control"]
        + inputs["bias"],
        "raw": 2 * signal,
        "shared_control": (2 * inputs["control"]).expand_dims(candidate=labels),
        "scalar": (2 * inputs["bias"]).expand_dims(candidate=labels),
        "offset_only": posterior["offset"].expand_dims(candidate=labels),
    }
    for name, expected in oracle.items():
        assert actual[name].dims == singles[name].dims
        assert actual[name].dims[0] == "candidate"
        xr.testing.assert_allclose(actual[name], expected.transpose(*actual[name].dims))
    xr.testing.assert_identical(plans, original)


def test_batches_broadcast_all_shared_inputs(fitted_evaluator: FittedEvaluator) -> None:
    evaluator, inputs, _ = fitted_evaluator
    labels = ["second", "first", "third"]
    actual = evaluator.evaluate_many(inputs.assign_coords(scenario=labels))
    expected = evaluator.evaluate(inputs).expand_dims(scenario=labels)
    xr.testing.assert_allclose(actual, expected)


def test_shared_and_repeated_inputs_have_the_same_selectable_levels(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    labels = pd.MultiIndex.from_product(
        [["north", "south"], [1, 2]], names=["group", "rep"]
    )
    plans = inputs.assign_coords(
        xr.Coordinates.from_pandas_multiindex(labels, "scenario")
    )
    shared = evaluator.evaluate_many(plans)
    repeated = evaluator.evaluate_many(
        plans.assign(signal=plans.signal.expand_dims(scenario=len(labels)))
    )
    expected = evaluator.evaluate(inputs).expand_dims(rep=[1, 2])
    for result in (shared, repeated):
        xr.testing.assert_allclose(result.sel(group="south", drop=True), expected)


@pytest.mark.parametrize(
    "invalidate",
    [
        pytest.param(lambda plans: plans.isel(scenario=0, drop=True), id="absent-axis"),
        pytest.param(lambda plans: plans.drop_vars("scenario"), id="unlabeled-axis"),
        pytest.param(
            lambda plans: plans.assign_coords(scenario=["same", "same"]),
            id="duplicate-scenario-labels",
        ),
        pytest.param(lambda plans: plans.isel(scenario=slice(0)), id="empty-axis"),
        pytest.param(
            lambda plans: plans.assign_coords(level=[30, 10, 99]),
            id="wrong-model-labels",
        ),
        pytest.param(
            lambda plans: plans.isel(level=0, drop=True), id="missing-model-dim"
        ),
        pytest.param(lambda plans: plans.drop_vars("bias"), id="missing-input"),
        pytest.param(lambda plans: plans.assign(other=0.0), id="extra-input"),
    ],
)
def test_batches_reject_invalid_plans(
    fitted_evaluator: FittedEvaluator,
    invalidate: Callable[[xr.Dataset], xr.Dataset],
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    plans = inputs.assign(signal=inputs["signal"].expand_dims(scenario=["a", "b"]))
    with pytest.raises(ValueError):
        evaluator.evaluate_many(invalidate(plans))


@pytest.mark.parametrize("batch_size", [0, -2, True])
def test_batches_reject_invalid_batch_sizes(
    fitted_evaluator: FittedEvaluator, batch_size: int
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    with pytest.raises(ValueError, match="positive integer"):
        evaluator.evaluate_many(
            inputs.assign_coords(scenario=["a"]), batch_size=batch_size
        )


def test_batches_reject_dim_that_matches_result_name(
    fitted_evaluator: FittedEvaluator,
) -> None:
    evaluator, inputs, _ = fitted_evaluator
    with pytest.raises(ValueError, match="score"):
        evaluator.evaluate_many(inputs.assign_coords(score=["a", "b"]), dim="score")
