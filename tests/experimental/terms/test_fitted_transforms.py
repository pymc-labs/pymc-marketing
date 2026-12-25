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
"""Fitted SCM transforms replay their original symbolic behavior on new rows."""

from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest
import xarray as xr
from numpy.typing import NDArray
from pymc_extras.prior import CUSTOM_TRANSFORMS, Prior, register_tensor_transform
from pytensor import scan, shared
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable
from scipy.special import softmax

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.serialization import SerializationError
from pymc_marketing.terms import Data, Equation, Parameter, Ref, Transform
from pymc_marketing.terms._graph import BuildContext, GraphTerm

_SAMPLE_KWARGS = {
    "draws": 5,
    "tune": 20,
    "chains": 2,
    "cores": 1,
    "random_seed": 841,
    "progressbar": False,
    "compute_convergence_checks": False,
}
_TRAIN_DATES = pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-14", "2025-01-15"])
_PLAN_DATES = pd.to_datetime(["2025-01-23", "2025-01-24", "2025-02-01"])
_GLOBAL_OFFSET = np.array([2.0])


def _training(driver: list[float], readings: list[float]) -> xr.Dataset:
    return xr.Dataset(
        {"driver": ("date", driver), "reading": ("date", readings)},
        coords={"date": _TRAIN_DATES},
    )


def _future() -> xr.Dataset:
    return xr.Dataset(
        {"driver": ("date", [2.5, -0.5, 4.0])}, coords={"date": _PLAN_DATES}
    )


class _Calibration:
    offset = 6.0

    def apply(self, value: XTensorVariable) -> XTensorVariable:
        return value + self.offset / 10


def _adjust(
    offset: NDArray[np.float64],
    value: XTensorVariable,
    *,
    correction: NDArray[np.float64],
) -> XTensorVariable:
    return value + (offset[0] + correction[0]) / 10


def test_fitted_runtime_transforms_ignore_external_mutations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    global_offset = np.array([2.0])
    monkeypatch.setitem(globals(), "_GLOBAL_OFFSET", global_offset)
    closure = np.array([1.0])
    settings = ModuleType("fitted_transform_settings")
    settings.scale = 3.0
    positional_default = np.array([4.0])
    keyword_default = np.array([5.0])
    calibration = _Calibration()
    partial_arg = np.array([7.0])
    partial_kwarg = np.array([8.0])

    gain = Parameter("gain", Prior("Normal"))
    baseline = Parameter("baseline", Prior("Normal"))
    runtime = Transform(
        gain * Data("driver") + baseline,
        lambda value, pos=positional_default, *, kw=keyword_default: (
            value
            + (closure[0] + _GLOBAL_OFFSET[0] + settings.scale + pos[0] + kw[0]) / 10
        ),
    )
    calibrated = Transform(runtime, calibration.apply)
    mean = Transform(
        calibrated, partial(_adjust, partial_arg, correction=partial_kwarg)
    ).named("mean")
    source = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
    )
    fitted = source.fit_result(
        _training([0.0, 1.0, 2.0, 3.0], [3.7, 4.8, 5.3, 6.7]), **_SAMPLE_KWARGS
    )

    closure[0] = 11.0
    global_offset[0] = 22.0
    monkeypatch.setitem(globals(), "_GLOBAL_OFFSET", np.array([32.0]))
    settings.scale = 33.0
    positional_default[0] = 44.0
    keyword_default[0] = 55.0
    calibration.offset = 66.0
    partial_arg[0] = 77.0
    partial_kwarg[0] = 88.0

    plan = _future()
    posterior = fitted.idata["posterior"].to_dataset().stack(sample=("chain", "draw"))
    expected = posterior["gain"] * plan["driver"] + posterior["baseline"] + 3.6
    score = fitted.compile(Ref("mean"), plan).evaluate(plan)["term"]
    prediction = fitted.sample_posterior_predictive(
        plan, var_names="mean", random_seed=43, progressbar=False
    )["mean"].stack(sample=("chain", "draw"))
    xr.testing.assert_allclose(score, expected.transpose(*score.dims))
    xr.testing.assert_allclose(prediction.transpose(*score.dims), score)

    with pytest.raises(SerializationError, match=r"serializ|register"):
        fitted.save(tmp_path / "runtime.zarr")


def test_snapshot_replays_native_softmax_and_owns_custom_term_settings() -> None:
    class Scale(GraphTerm):
        def __init__(self, gain: float) -> None:
            self.gain = gain

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("driver",)

        def _build(self, context: BuildContext) -> XTensorVariable:
            return self.gain * context.data("driver")

    scale = Scale(0.75)
    weights = Transform(
        scale * Parameter("slope"),
        lambda x: as_xtensor(pt.special.softmax(x.values, axis=0), dims=x.dims),
    ).named("weights")
    model = SCM(
        Equation(observed="reading", mu=weights, likelihood=Prior("Normal", sigma=0.1))
    )
    fit = model.fit_result(
        _training([1.0, 2.0, 4.0, 3.0], [0.1, 0.2, 0.4, 0.3]), **_SAMPLE_KWARGS
    )
    scale.gain = -2.0
    plan = _future()
    expected = xr.apply_ufunc(
        softmax,
        fit.idata.posterior.slope * plan.driver * 0.75,
        input_core_dims=[["date"]],
        output_core_dims=[["date"]],
        kwargs={"axis": -1},
    )
    prediction = fit.sample_posterior_predictive(
        plan, var_names="weights", progressbar=False
    ).weights
    scores = fit.compile(weights, plan).evaluate(plan).term.unstack("sample")
    xr.testing.assert_allclose(prediction, expected.transpose(*prediction.dims))
    xr.testing.assert_allclose(scores, expected.transpose(*scores.dims))

    reversed_weights = Transform(
        Data("driver"),
        lambda x: as_xtensor(pt.special.softmax(x.values[::-1], axis=0), dims=x.dims),
    )
    with pytest.raises(ValueError, match="original order"):
        fit.compile(reversed_weights, plan)
    with pytest.raises(ValueError, match="history"):
        fit.compile(weights, plan, history=fit.training_data[["driver"]])


def test_pure_nested_graphs_detach_scan_constants_without_imposing_a_calendar() -> None:
    gain = np.array([0.25, 0.5])

    def smooth(x: XTensorVariable) -> XTensorVariable:
        values = scan(
            lambda row, last: row + last * gain,
            sequences=[x.values],
            outputs_info=[pt.zeros_like(x.values[0])],
            return_updates=False,
        )
        return as_xtensor(values, dims=x.dims)

    driver = Data("driver")
    filtered = Transform(driver, smooth).named("filtered")
    squares = Transform(
        driver,
        lambda x: as_xtensor(pt.einsum("ij,ij->ij", x.values, x.values), dims=x.dims),
    ).named("squares")
    train = xr.Dataset(
        {
            "driver": (("step", "cell"), [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "reading": (("step", "cell"), [[2.0, 6.0], [12.0, 21.0], [31.0, 45.0]]),
        },
        coords={"step": [1, 2, 3], "cell": ["a", "b"]},
    )
    source = SCM(
        Equation(
            observed="reading",
            mu=filtered + squares + Parameter("bias"),
            likelihood=Prior("Normal", sigma=1),
        )
    )
    fit = source.fit_result(train, **_SAMPLE_KWARGS)
    gain[:] = 0.0
    plan = train[["driver"]] * 2
    prediction = fit.sample_posterior_predictive(
        plan.transpose("cell", "step"),
        var_names=["filtered", "squares"],
        progressbar=False,
    )
    expected = plan.driver.copy(deep=True)
    for row in range(1, expected.sizes["step"]):
        expected.values[row] += np.array([0.25, 0.5]) * expected.values[row - 1]
    xr.testing.assert_allclose(
        prediction.filtered, expected.broadcast_like(prediction.filtered)
    )
    xr.testing.assert_allclose(
        prediction.squares, (plan.driver**2).broadcast_like(prediction.squares)
    )


def test_custom_term_cannot_rebuild_using_external_settings() -> None:
    config = {"shift": 1.0}

    class External(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + _GLOBAL_OFFSET[0] + config["shift"]

    class Nested(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            def adjustment() -> float:
                return sum(_GLOBAL_OFFSET[i] for i in range(1))

            return context.data("dose") + adjustment()

    class ClassSetting(GraphTerm):
        settings = config

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + self.settings["shift"]

    class DefaultSetting(GraphTerm):
        def _build(
            self, context: BuildContext, *, settings: dict[str, float] = config
        ) -> XTensorVariable:
            return context.data("dose") + settings["shift"]

    for term in (External(), Nested(), ClassSetting(), DefaultSetting()):
        source = SCM(Equation(observed="reading", mu=term + Parameter("bias")))
        with pytest.raises(ValueError, match=r"external setting .*term instance"):
            source.fit_result(
                xr.Dataset({"dose": 0.5, "reading": 3.5}), **_SAMPLE_KWARGS
            )


def test_fitted_transform_rejects_external_shared_tensor_before_sampling() -> None:
    offset = as_xtensor(shared(np.array(1.0), name="external_offset"))
    mean = Transform(
        Parameter("location", Prior("Normal")), lambda value: value + offset
    )
    source = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
    )

    def fail_on_draw(trace: object, draw: object) -> None:
        pytest.fail("Sampling began before the external shared variable was rejected")

    with pytest.raises(ValueError, match=r"(?i)shared"):
        source.fit_result(
            xr.Dataset({"reading": 2.0}), callback=fail_on_draw, **_SAMPLE_KWARGS
        )


def test_fitted_registered_transform_round_trips_but_cannot_save_changed_capture(
    tmp_path: Path,
) -> None:
    scale = np.array([2.0])

    def calibrate(value: XTensorVariable) -> XTensorVariable:
        return 1 + scale[0] * (value - 1)

    key = "test_fitted_transform_calibrate"
    register_tensor_transform(key, calibrate)
    try:
        gain = Parameter("gain", Prior("Normal"))
        mean = (gain * Transform(Data("driver"), calibrate)).named("mean")
        source = SCM(
            Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=1))
        )
        fitted = source.fit_result(
            _training([1.0] * 4, [1.0, 1.4, 0.8, 1.1]), **_SAMPLE_KWARGS
        )
        path = tmp_path / "registered.zarr"
        fitted.save(path)
        plan = _future()
        expected = fitted.idata["posterior"].to_dataset()["gain"] * (
            2 * plan["driver"] - 1
        )
        with SCM.load(path) as loaded:
            prediction = loaded.sample_posterior_predictive(
                plan, var_names="mean", random_seed=43, progressbar=False
            )["mean"]
        xr.testing.assert_allclose(prediction, expected.transpose(*prediction.dims))

        # All training inputs equal one, so even exact training logp checks miss this drift.
        scale[0] = 5.0
        stale_path = tmp_path / "changed.zarr"
        with pytest.raises(SerializationError):
            fitted.save(stale_path)
        assert not stale_path.exists()
    finally:
        CUSTOM_TRANSFORMS.pop(key)
