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
"""Deterministic SCM scores for single and batched labeled plans."""

from collections.abc import Callable

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.tensor.shape import Shape_i
from pytensor.xtensor.type import as_xtensor

from pymc_marketing.experimental.terms import SCM, Evaluator, Scenario
from pymc_marketing.terms import Data, Equation, Parameter, Ref, Transform

type FittedUndated = tuple[SCM, xr.Dataset, xr.Dataset, Parameter]
type FittedBatch = tuple[Evaluator, xr.Dataset, xr.Dataset]


def _fit(scm: SCM, data: xr.Dataset) -> xr.Dataset:
    return (
        scm.fit(
            data,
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


@pytest.fixture(scope="module")
def fitted_undated() -> FittedUndated:
    slope = Parameter("slope", Prior("Normal"))
    offset = Parameter("offset", Prior("Normal"))
    mean = (slope * Data("signal") + offset * Data("setting")).named("expected")
    batch_mean = (
        slope * Data("batch_signal") + offset * Data("control") + Data("bias")
    ).named("batch_expected")
    scm = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1)),
        Equation(
            observed="batch_reading", mu=batch_mean, likelihood=Prior("Normal", sigma=1)
        ),
    )
    # Keep the one-dimensional auxiliary predictor and the matrix on separately ordered axes.
    data = xr.Dataset(
        {
            "signal": ("station", [1.0, 3.0]),
            "setting": 2.0,
            "reading": ("station", [1.4, 3.6]),
            "batch_signal": (("site", "level"), [[1.0, 3.0, 2.0], [4.0, 1.0, 5.0]]),
            "control": ("site", [2.0, -1.0]),
            "bias": 0.5,
        },
        coords={
            "station": ["east", "west"],
            "site": ["west", "east"],
            "level": [30, 10, 20],
        },
    )
    training = data.assign(batch_reading=0.6 * data.batch_signal + data.control)
    return scm, data, _fit(scm, training.set_coords("signal")), offset


def test_undated_labeled_plans_keep_fixed_inputs_and_joint_draws(
    fitted_undated: FittedUndated,
) -> None:
    scm, data, posterior, _ = fitted_undated
    signal, setting = data["signal"], xr.DataArray(4.0)
    scenario = xr.Dataset({"signal": signal, "setting": setting.copy()})
    expected = Ref("expected")
    evaluator = scm.compile(
        {
            "mean": expected,
            "scaled": (2 * expected).named("scaled_mean"),
            "control": 2 * Data("setting"),
        },
        scenario,
        vary=("signal",),
    )
    template = evaluator.inputs
    assert set(template.data_vars) == {"signal"}
    xr.testing.assert_identical(template["signal"], xr.full_like(signal, float("nan")))
    scenario["setting"].values[...] = -10.0

    changed = xr.DataArray([5.0, -2.0], dims="station", coords=signal.coords)
    for plan in (signal, changed):
        template["signal"].values[:] = plan.values
        scores = evaluator.evaluate({"signal": template["signal"].isel(station=[1, 0])})
        joint = posterior["slope"] * plan + posterior["offset"] * setting
        xr.testing.assert_allclose(
            scores["mean"], joint.transpose(*scores["mean"].dims)
        )
        xr.testing.assert_allclose(scores["scaled"], 2 * scores["mean"])
        xr.testing.assert_equal(scores["control"], 2 * setting)
    assert evaluator.inputs["signal"].isnull().all()

    fixed = (
        xr.Dataset({"setting": setting}, coords={"signal": changed})
        .isel(station=[1, 0])
        .set_xindex("signal")
    )
    original_fixed = fixed.copy(deep=True)
    prediction = scm.sample_posterior_predictive(
        fixed,
        var_names="expected",
        random_seed=13,
        progressbar=False,
    )["expected"].stack(sample=("chain", "draw"))
    xr.testing.assert_allclose(
        scores["mean"], prediction.transpose(*scores["mean"].dims)
    )
    xr.testing.assert_allclose(
        scm.compile(expected, fixed, vary=()).evaluate().term, scores["mean"]
    )
    scenario_with_labels = Scenario(fixed, vary=("signal",))
    auxiliary = scm.compile(expected, scenario_with_labels)
    assert set(auxiliary.inputs.data_vars) == {"signal"}
    rescaled = auxiliary.evaluate({"signal": signal}).term
    joint = posterior["slope"] * signal + posterior["offset"] * setting
    xr.testing.assert_allclose(rescaled, joint.transpose(*rescaled.dims))
    with pytest.raises(
        ValueError, match=r"Dimension coordinates.*station.*cannot vary"
    ):
        Scenario(fixed, vary=("station",))
    assert "signal" in fixed.xindexes
    xr.testing.assert_identical(fixed, original_fixed)
    wrong = changed.assign_coords(station=["east", "wrong"]).to_dataset(name="signal")
    with pytest.raises(ValueError, match=r"labels.*station"):
        evaluator.evaluate(wrong)


def test_scalar_plans_and_no_plan_when_nothing_varies(
    fitted_undated: FittedUndated,
) -> None:
    scm, data, posterior, _ = fitted_undated
    evaluator = scm.compile(Ref("offset") * Data("setting"))
    xr.testing.assert_equal(evaluator.inputs, xr.Dataset({"setting": float("nan")}))
    xr.testing.assert_allclose(
        evaluator.evaluate(xr.Dataset({"setting": 3.0}))["term"],
        3 * posterior["offset"],
    )

    fixed = scm.compile(Ref("expected"), vary=())
    assert not fixed.inputs.variables
    joint = posterior["slope"] * data["signal"] + posterior["offset"] * data["setting"]
    result = fixed.evaluate()["term"]
    xr.testing.assert_allclose(result, joint.transpose(*result.dims))

    parameter_only = scm.compile(Ref("slope") + Ref("offset"))
    xr.testing.assert_allclose(
        parameter_only.evaluate()["term"], posterior["slope"] + posterior["offset"]
    )


@pytest.mark.parametrize("name", ["station", "sample", "chain", "draw"])
def test_score_names_cannot_replace_input_labels_or_posterior_indexes(
    fitted_undated: FittedUndated, name: str
) -> None:
    scm, _, _, _ = fitted_undated
    with pytest.raises(ValueError, match=rf"{name}.*coordinates"):
        scm.compile({name: Ref("expected")})


@pytest.fixture(scope="module")
def fitted_batch(fitted_undated: FittedUndated) -> FittedBatch:
    scm, data, posterior, offset = fitted_undated
    evaluator = scm.compile(
        {
            "score": Ref("batch_expected"),
            "raw": 2 * Data("batch_signal"),
            "shared_control": 2 * Data("control"),
            "scalar": 2 * Data("bias"),
            "offset_only": offset,
        }
    )
    return evaluator, data[["batch_signal", "control", "bias"]], posterior


def _batch_scores(inputs: xr.Dataset, posterior: xr.Dataset) -> xr.Dataset:
    return xr.Dataset(
        {
            "score": posterior.slope * inputs.batch_signal
            + posterior.offset * inputs.control
            + inputs.bias,
            "raw": 2 * inputs.batch_signal,
            "shared_control": 2 * inputs.control,
            "scalar": 2 * inputs.bias,
            "offset_only": posterior.offset,
        }
    )


def test_batches_align_labeled_plans_and_keep_draws_paired(
    fitted_batch: FittedBatch,
) -> None:
    evaluator, inputs, posterior = fitted_batch
    labels = ["reference", "change", "repeat", "control", "last"]
    signal = inputs.batch_signal.expand_dims(candidate=labels).copy(deep=True)
    signal.loc[dict(candidate="change", site="east", level=10)] = -7.0
    signal.loc[dict(candidate="last", site="west", level=20)] = 9.0
    plans = inputs.assign(batch_signal=signal).isel(site=[1, 0], level=[2, 0, 1])
    plans["batch_signal"] = plans.batch_signal.transpose("level", "candidate", "site")
    original = plans.copy(deep=True)

    actual = evaluator.evaluate_many(plans, dim="candidate", batch_size=len(labels))
    # Each chunk must realign both model axes, including the final singleton.
    ragged = evaluator.evaluate_many(plans, dim="candidate", batch_size=2)
    xr.testing.assert_identical(ragged, actual)
    changed = plans.sel(candidate="change", drop=True)
    single = evaluator.evaluate(changed)
    xr.testing.assert_allclose(actual.sel(candidate="change", drop=True), single)
    xr.testing.assert_identical(actual["sample"], posterior["sample"])

    oracle = _batch_scores(inputs.assign(batch_signal=signal), posterior)
    for name, expected in oracle.data_vars.items():
        assert actual[name].dims == ("candidate", *single[name].dims)
        if "candidate" not in expected.dims:
            expected = expected.expand_dims(candidate=labels)
        xr.testing.assert_allclose(actual[name], expected.transpose(*actual[name].dims))
    xr.testing.assert_identical(plans, original)


def test_batches_broadcast_all_shared_inputs(fitted_batch: FittedBatch) -> None:
    evaluator, inputs, posterior = fitted_batch
    labels = ["second", "first", "third"]
    actual = evaluator.evaluate_many(inputs.assign_coords(scenario=labels))
    expected = _batch_scores(inputs, posterior).expand_dims(scenario=labels)
    xr.testing.assert_allclose(actual, expected)


def test_shared_and_repeated_inputs_have_the_same_selectable_levels(
    fitted_batch: FittedBatch,
) -> None:
    evaluator, inputs, posterior = fitted_batch
    labels = pd.MultiIndex.from_product(
        [["north", "south"], [1, 2]], names=["group", "rep"]
    )
    coordinates = xr.Coordinates.from_pandas_multiindex(labels, "scenario")
    plans = inputs.assign_coords(coordinates)
    shared = evaluator.evaluate_many(plans)
    repeated = evaluator.evaluate_many(
        plans.assign(batch_signal=plans.batch_signal.expand_dims(scenario=len(labels))),
        batch_size=1,
    )
    baseline = _batch_scores(inputs, posterior)
    full = baseline.expand_dims(scenario=len(labels)).assign_coords(coordinates)
    south = baseline.expand_dims(rep=[1, 2])
    for result in (shared, repeated):
        xr.testing.assert_identical(result["scenario"], plans["scenario"])
        xr.testing.assert_allclose(result, full)
        xr.testing.assert_allclose(result.sel(group="south", drop=True), south)


@pytest.mark.parametrize(
    ("invalidate", "match"),
    [
        pytest.param(
            lambda plans: plans.isel(scenario=0, drop=True),
            "requires explicit coordinate labels",
            id="absent-axis",
        ),
        pytest.param(
            lambda plans: plans.drop_vars("scenario"),
            "requires explicit coordinate labels",
            id="unlabeled-axis",
        ),
        pytest.param(
            lambda plans: plans.assign_coords(scenario=["same", "same"]),
            "needs nonempty, unique, nonmissing labels",
            id="duplicate-scenario-labels",
        ),
        pytest.param(
            lambda plans: plans.isel(scenario=slice(0)),
            "needs nonempty, unique, nonmissing labels",
            id="empty-axis",
        ),
        pytest.param(
            lambda plans: plans.assign_coords(level=[30, 10, 99]),
            "Coordinate labels for dimension 'level'",
            id="wrong-model-labels",
        ),
        pytest.param(
            lambda plans: plans.isel(level=0, drop=True),
            "Input 'batch_signal' must have dimensions",
            id="missing-model-dim",
        ),
        pytest.param(
            lambda plans: plans.drop_vars("bias"),
            r"missing \['bias'\]",
            id="missing-input",
        ),
        pytest.param(
            lambda plans: plans.assign(other=0.0),
            r"extra \['other'\]",
            id="extra-input",
        ),
    ],
)
def test_batches_reject_invalid_plans(
    fitted_batch: FittedBatch,
    invalidate: Callable[[xr.Dataset], xr.Dataset],
    match: str,
) -> None:
    evaluator, inputs, _ = fitted_batch
    plans = inputs.assign(
        batch_signal=inputs.batch_signal.expand_dims(scenario=["a", "b"])
    )
    with pytest.raises(ValueError, match=match):
        evaluator.evaluate_many(invalidate(plans))


@pytest.mark.parametrize("batch_size", [0, -2, True])
def test_batches_reject_invalid_batch_sizes(
    fitted_batch: FittedBatch, batch_size: int
) -> None:
    evaluator, inputs, _ = fitted_batch
    with pytest.raises(ValueError, match="positive integer"):
        evaluator.evaluate_many(
            inputs.assign_coords(scenario=["a"]), batch_size=batch_size
        )


def test_batches_reject_dim_that_matches_result_name(fitted_batch: FittedBatch) -> None:
    evaluator, inputs, _ = fitted_batch
    with pytest.raises(ValueError, match=r"Scenario labels conflict.*score"):
        evaluator.evaluate_many(inputs.assign_coords(score=["a", "b"]), dim="score")


def test_auxiliary_shape_uses_the_scoring_window_without_training_rows() -> None:
    dates = pd.date_range("2026-03-01", periods=4)
    signal = Data("signal")
    mean = (Parameter("gain") * signal).named("mean")
    scm = SCM(Equation(observed="y", mu=mean))
    train = xr.Dataset(
        {"signal": ("date", [1.0, 2.0, 3.0, 4.0]), "y": ("date", [1.0, 2.0, 3.0, 4.0])},
        coords={"date": dates},
    )
    _fit(scm, train)
    count = Transform(mean, lambda value: as_xtensor(Shape_i(0)(value.values)))
    plan = train[["signal"]].isel(date=slice(-2, None)).set_coords("signal")
    assert scm.compile(count, plan, vary=()).evaluate().term.item() == 2
