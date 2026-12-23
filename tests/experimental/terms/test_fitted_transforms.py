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

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial, partialmethod, wraps
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest
import xarray as xr
from numpy import square
from numpy.random import default_rng
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PrivateAttr
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pymc_extras.prior import CUSTOM_TRANSFORMS, Prior, register_tensor_transform
from pytensor import scan, shared
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.math import exp
from pytensor.xtensor.type import XTensorVariable
from scipy.special import softmax

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.serialization import SerializationError
from pymc_marketing.terms import (
    Data,
    Equation,
    ModelTerm,
    Parameter,
    Ref,
    Transform,
    build_param,
)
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

    class Base(ModelTerm):
        dose = Data("dose")

    class Bypass(Base):
        def create_variable(self) -> XTensorVariable:
            return build_param(super().dose)

    class LifecycleSetting(ModelTerm):
        dose = Data("dose")
        settings = config

        def create_variable(self) -> XTensorVariable:
            return build_param(self.dose) + self.settings["shift"]

    class DefaultSetting(GraphTerm):
        def _build(
            self, context: BuildContext, *, settings: dict[str, float] = config
        ) -> XTensorVariable:
            return context.data("dose") + settings["shift"]

    data = xr.Dataset({"dose": 0.5, "reading": 3.5})
    for term in (External(), Nested(), ClassSetting(), DefaultSetting()):
        source = SCM(Equation(observed="reading", mu=term + Parameter("bias")))
        with pytest.raises(ValueError, match=r"external setting .*term instance"):
            source.fit_result(data, **_SAMPLE_KWARGS)

    bypass = SCM(Equation(observed="reading", mu=Bypass() + Parameter("bias")))
    with pytest.raises(
        ValueError, match=r"external setting 'super\(\)\.dose'.*term instance"
    ):
        bypass.fit_result(data, **_SAMPLE_KWARGS)

    mutable = SCM(
        Equation(observed="reading", mu=LifecycleSetting() + Parameter("bias"))
    )
    match = (
        r"LifecycleSetting\.settings: external setting 'class attribute'.*term instance"
    )
    with pytest.raises(ValueError, match=match):
        mutable.fit_result(data, **_SAMPLE_KWARGS)


def test_snapshot_refuses_external_namespaces_in_custom_builders() -> None:
    lookup = globals

    class LocalImport(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            def precision() -> int:
                from numpy import get_printoptions

                return get_printoptions()["precision"]

            return context.data("dose") + precision()

    class ModuleProperty(GraphTerm):
        @property
        def precision(self) -> int:
            return np.get_printoptions()["precision"]

    class Inherited(ModuleProperty):
        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + self.precision

    class Dynamic(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + lookup()["_GLOBAL_OFFSET"][0]

    class RandomHelper(GraphTerm):
        @staticmethod
        def offset() -> float:
            return default_rng().normal()

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + self.offset()

    class ModuleDefault(GraphTerm):
        def _build(
            self, context: BuildContext, namespace: ModuleType = np
        ) -> XTensorVariable:
            return context.data("dose") + namespace.random.random()

    data = xr.Dataset({"dose": 0.5, "reading": 3.5})
    for term in (
        LocalImport(),
        Inherited(),
        Dynamic(),
        RandomHelper(),
        ModuleDefault(),
    ):
        model = SCM(Equation(observed="reading", mu=term + Parameter("bias")))
        with pytest.raises(ValueError, match=r"external setting .*term instance"):
            model.fit_result(data, **_SAMPLE_KWARGS)


def test_snapshot_rejects_live_settings_through_composed_objects() -> None:
    class Curve:
        @property
        def gain(self) -> float:
            return float(_GLOBAL_OFFSET[0])

    class Extra(BaseModel):
        model_config = ConfigDict(extra="allow")

        @property
        def gain(self) -> float:
            return self.curve.gain

    class Settings:
        gain = 2.0

    class ClassSettings:
        __settings__ = {"scale": 2.0}

        @property
        def gain(self) -> float:
            return self.__settings__["scale"]

    class Fallback(dict[str, float]):
        def __missing__(self, key: str) -> float:
            return float(_GLOBAL_OFFSET[0])

    class Shift(GraphTerm):
        def __init__(
            self, curve: Curve | Extra | ClassSettings | type[Settings]
        ) -> None:
            self.curve = curve

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.curve.gain

    class Lookup(GraphTerm):
        def __init__(self) -> None:
            self.settings = Fallback()

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.settings["gain"]

    class Calibration:
        def __eq__(self, value: object) -> bool:
            return bool(_GLOBAL_OFFSET[0] == value)

    class Conditional(GraphTerm):
        def __init__(self) -> None:
            self.calibration = Calibration()

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * (1 if self.calibration == 0 else 2)

    class Record(GraphTerm):
        calibration = np.array([(1.5,)], dtype=[("gain", "f8")])[0]

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.calibration["gain"]

    class Switch:
        @staticmethod
        def __bool__() -> bool:
            return bool(_GLOBAL_OFFSET[0])

    class Switched(GraphTerm):
        def __init__(self) -> None:
            self.switch = Switch()

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * (1 if self.switch else 2)

    class Collection(GraphTerm):
        def __init__(self, curves) -> None:
            self.curves = curves

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.curves[0].gain

    data = xr.Dataset({"dose": 0.5, "reading": 3.5})
    for curves in (
        deque([Curve()]),
        np.array([Curve()], dtype=object),
        pd.Index([Curve()]),
        pd.Series([Curve()]),
        xr.DataArray(np.array([Curve()], dtype=object)),
    ):
        model = SCM(
            Equation(observed="reading", mu=Collection(curves) + Parameter("bias"))
        )
        with pytest.raises(
            ValueError, match=r"(external setting|Python object).*term instance"
        ):
            model.fit_result(data, **_SAMPLE_KWARGS)

    for term in (
        Shift(Curve()),
        Shift(Settings),
        Shift(Extra(curve=Curve())),
        Shift(ClassSettings()),
        Lookup(),
        Conditional(),
        Record(),
        Switched(),
    ):
        model = SCM(Equation(observed="reading", mu=term + Parameter("bias")))
        with pytest.raises(
            ValueError, match=r"(external setting|class namespace).*term instance"
        ):
            model.fit_result(data, **_SAMPLE_KWARGS)


def test_builder_rejects_indirect_callbacks_with_live_state() -> None:
    settings = {"rate": 2.0}

    @wraps(exp)
    def scaled(value: XTensorVariable) -> XTensorVariable:
        return exp(value) * settings["rate"]

    class Wrapped(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            return scaled(context.data("dose"))

    class Fallback(GraphTerm):
        def __init__(self) -> None:
            self.rates = defaultdict(lambda: settings["rate"])

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.rates["default"]

    class Linked(GraphTerm):
        link = staticmethod(scaled)

        def _build(self, context: BuildContext) -> XTensorVariable:
            return self.link(context.data("dose"))

    cached = lru_cache(scaled)

    class Cached(GraphTerm):
        def _build(self, context: BuildContext) -> XTensorVariable:
            return cached(context.data("dose"))

    class Coefficient:
        __float__ = partialmethod(lambda self: settings["rate"])

    class Indirect(GraphTerm):
        def __init__(self) -> None:
            self.coefficient = Coefficient()

        def _build(self, context: BuildContext) -> XTensorVariable:
            return float(self.coefficient) * context.data("dose")

    class Key:
        def __repr__(self) -> str:
            return "high" if settings["rate"] > 1 else "low"

    class Calibrated(GraphTerm):
        def __init__(self) -> None:
            self.key = Key()
            self.rates = {"high": 2.0, "low": 1.0}

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * self.rates[str(self.key)]

    class Registry(GraphTerm):
        def __init__(self) -> None:
            self.transform = "exp"

        def _build(self, context: BuildContext) -> XTensorVariable:
            prior = Prior("Normal", transform=self.transform)
            return context.data("dose") * build_param(prior, name="weight")

    data = xr.Dataset({"dose": 0.5, "reading": 3.5})
    for term, reason in [
        (Registry(), "external setting 'Prior'"),
        (Calibrated(), r"Key\.__repr__: external setting 'settings'"),
        (Indirect(), "external setting"),
        (Wrapped(), "external setting"),
        (Linked(), "external setting"),
        (Cached(), "external setting"),
        (Fallback(), "callback"),
    ]:
        model = SCM(Equation(observed="reading", mu=term + Parameter("bias")))
        with pytest.raises(ValueError, match=reason):
            model.fit_result(data, **_SAMPLE_KWARGS)


def test_builder_rejects_live_random_generator_in_instance_state() -> None:
    class Noisy(GraphTerm):
        def __init__(self) -> None:
            self.generator = default_rng(3)

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") + self.generator.normal()

    model = SCM(Equation(observed="reading", mu=Noisy() + Parameter("bias")))
    with pytest.raises(ValueError, match="random generator"):
        model.fit_result(xr.Dataset({"dose": 0.5, "reading": 3.5}), **_SAMPLE_KWARGS)


def test_custom_builder_replays_composite_labels_and_private_settings() -> None:
    class Config(BaseModel):
        model_config = ConfigDict(frozen=True)
        _weight: float = PrivateAttr(default=2.0)

    @pydantic_dataclass
    class Location:
        name: str

        @cached_property
        def identifier(self) -> str:
            return self.name.lower()

    class Calibration(GraphTerm):
        data_vars = ("dose",)

        def __init__(self) -> None:
            self.config = Config()
            self.location = Location("A")
            key = ("a", pd.Timestamp("2026-01-01"))
            self.rates = pd.Series([1.5], index=pd.MultiIndex.from_tuples([key]))
            self.labels = self.rates.index.to_numpy()

        @cached_property
        def factor(self) -> float:
            key = (self.location.identifier, self.labels[0][1])
            return self.config._weight * self.rates.loc[key]

        def _build(self, context: BuildContext) -> XTensorVariable:
            return context.data("dose") * (self.factor if context.prediction else 3.0)

    term = Calibration()
    mean = (term + Parameter("bias")).named("expected")
    fit = SCM(Equation(observed="reading", mu=mean)).fit_result(
        xr.Dataset({"dose": 1.0, "reading": 3.2}), **_SAMPLE_KWARGS
    )
    term.config._weight = 10.0
    term.rates.iloc[0] = 100.0
    bias = fit.idata.posterior.bias
    for dose in (2.0, 3.0):
        draws = fit.sample_posterior_predictive(
            xr.Dataset({"dose": dose}), var_names="expected", progressbar=False
        )
        xr.testing.assert_allclose(draws.expected, bias + 3.0 * dose)


def test_builder_copies_record_settings_and_detects_rebound_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Config(BaseModel):
        rate: float

    class Settings(NamedTuple):
        config: Config

    link = square

    class Base(GraphTerm):
        data_vars = ("dose",)
        scale = 2.0

    class Calibration(Base):
        def __init__(self, settings: Settings) -> None:
            self.settings = settings

        def _build(self, context: BuildContext) -> XTensorVariable:
            rate = round(self.settings.config.rate, 1)
            return context.data("dose") * self.scale * link(rate)

    settings = Settings(Config(rate=1.5))
    mean = (Calibration(settings) + Parameter("bias")).named("expected")
    model = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=0.1))
    )
    fit = model.fit_result(xr.Dataset({"dose": 1.0, "reading": 5.0}), **_SAMPLE_KWARGS)
    plan = xr.Dataset({"dose": 2.0})
    settings.config.rate = 100.0
    draws = fit.sample_posterior_predictive(
        plan, var_names="expected", progressbar=False
    )
    xr.testing.assert_allclose(draws.expected, fit.idata.posterior.bias + 9.0)

    with monkeypatch.context() as patch:
        patch.setitem(globals(), "round", np.maximum)
        with pytest.raises(RuntimeError, match="binding 'round' changed"):
            fit.validate_prediction(plan, var_names="expected")
    link = np.sqrt
    with pytest.raises(RuntimeError, match="binding 'link' changed"):
        fit.validate_prediction(plan, var_names="expected")
    del link
    with pytest.raises(RuntimeError, match="binding 'link' changed"):
        fit.validate_prediction(plan, var_names="expected")
    link = square
    with monkeypatch.context() as patch:
        patch.setattr(Calibration, "scale", 5.0)
        with pytest.raises(RuntimeError, match="binding 'scale' changed"):
            fit.sample_posterior_predictive(
                plan, var_names="expected", progressbar=False
            )
    Base.data_vars = ("other",)
    with pytest.raises(RuntimeError, match="binding 'data_vars' changed"):
        _ = fit.inputs


def test_undated_builders_own_pandas_frequency_and_categorical_metadata() -> None:
    class FrequencyLookup(GraphTerm):
        data_vars = ("frequency_dose",)

        def __init__(self) -> None:
            rows = pd.date_range("2026-01-01", periods=2)
            columns = pd.timedelta_range("1 day", periods=2)
            self.weights = pd.Series([1.5, 2.0], index=rows)
            self.table = pd.DataFrame(
                [[2.0, 3.0], [4.0, 5.0]], index=rows, columns=columns
            )

        def _build(self, context: BuildContext) -> XTensorVariable:
            row = 0 if self.weights.index.freq else 1
            col = 0 if self.table.columns.freq else 1
            return (
                context.data("frequency_dose")
                * self.weights.iloc[row]
                * self.table.iloc[row, col]
            )

    class CategoricalLookup(GraphTerm):
        data_vars = ("categorical_dose",)

        def __init__(self) -> None:
            labels = pd.date_range("2026-01-01", periods=2)
            self.groups = pd.Series(
                pd.Categorical.from_codes([0, 1], categories=labels)
            )
            self.table = self.groups.to_frame("group")
            self.table.attrs["labels"] = pd.CategoricalIndex(labels)
            self.weights = pd.Series([2, 1])
            self.weights.attrs["labels"] = pd.CategoricalIndex(labels)

        def _build(self, context: BuildContext) -> XTensorVariable:
            active = (
                self.groups.cat.categories.freq
                and self.table["group"].cat.categories.freq
                and self.table.attrs["labels"].categories.freq
                and self.weights.attrs["labels"].categories.freq
            )
            return (
                context.data("categorical_dose") * self.weights.iloc[0 if active else 1]
            )

    frequency = FrequencyLookup()
    categorical = CategoricalLookup()
    frequency_mean = (frequency + Parameter("frequency_bias")).named("frequency_mean")
    categorical_mean = (categorical + Parameter("categorical_bias")).named(
        "categorical_mean"
    )
    fit = SCM(
        Equation(observed="frequency_reading", mu=frequency_mean),
        Equation(observed="categorical_reading", mu=categorical_mean),
    ).fit_result(
        xr.Dataset(
            {
                "frequency_dose": 1.0,
                "frequency_reading": 3.2,
                "categorical_dose": 1.0,
                "categorical_reading": 2.2,
            }
        ),
        **_SAMPLE_KWARGS,
    )

    frequency.weights.index.freq = None
    frequency.table.columns.freq = None
    categorical.groups.cat.categories.freq = None
    categorical.table["group"].cat.categories.freq = None
    categorical.table.attrs["labels"].categories.freq = None
    categorical.weights.attrs["labels"].categories.freq = None

    posterior = fit.idata.posterior
    frequency_draws = fit.sample_posterior_predictive(
        xr.Dataset({"frequency_dose": 2.0}),
        var_names="frequency_mean",
        progressbar=False,
    )
    xr.testing.assert_allclose(
        frequency_draws.frequency_mean, posterior.frequency_bias + 6.0
    )

    categorical_draws = fit.sample_posterior_predictive(
        xr.Dataset({"categorical_dose": 2.0}),
        var_names="categorical_mean",
        progressbar=False,
    )
    xr.testing.assert_allclose(
        categorical_draws.categorical_mean, posterior.categorical_bias + 4.0
    )


@pytest.mark.parametrize("rename", [False, True])
def test_custom_builder_owns_categorical_xarray_coordinates(rename: bool) -> None:
    class Calibration(GraphTerm):
        data_vars = ("dose",)

        def __init__(self) -> None:
            labels = pd.CategoricalIndex(pd.date_range("2026", periods=2), name="cell")
            self.rates = xr.DataArray([2.0, 1.0], coords={"cell": labels})
            pairs = pd.MultiIndex.from_product(
                [labels, ["a", "b"]], names=["cell", "group"]
            )
            coords = xr.Coordinates.from_pandas_multiindex(pairs, "pair")
            self.scales = xr.Dataset(
                {"scale": ("pair", [3.0, 2.0, 1.0, 0.0])}, coords=coords
            )
            self.scales.pair.attrs["units"] = "count"
            if rename:
                self.scales = self.scales.rename_dims({"pair": "row"})

        def _build(self, context: BuildContext) -> XTensorVariable:
            i = 0 if self.rates.indexes["cell"].categories.freq else 1
            active = (
                self.scales.indexes["pair"].levels[0].categories.freq
                and self.scales.pair.attrs["units"] == "count"
                and self.scales.pair.dims == self.scales.scale.dims
            )
            j = 0 if active else 1
            return (
                context.data("dose")
                * self.rates.values[i]
                * self.scales.scale.values[j]
            )

    calibration = Calibration()
    mean = (calibration + Parameter("bias")).named("expected")
    fit = SCM(Equation(observed="reading", mu=mean)).fit_result(
        xr.Dataset({"dose": 1.0, "reading": 6.2}), **_SAMPLE_KWARGS
    )
    calibration.rates.indexes["cell"].categories.freq = None
    calibration.scales.indexes["pair"].levels[0].categories.freq = None
    plan = xr.Dataset({"dose": 2.0})
    draws = fit.sample_posterior_predictive(
        plan, var_names="expected", progressbar=False
    )
    xr.testing.assert_allclose(draws.expected, fit.idata.posterior.bias + 12.0)


def test_custom_builder_explicit_operations_work_on_undated_labels() -> None:
    @runtime_checkable
    class ResponseCurve(Protocol):
        def apply(self, dose: XTensorVariable) -> XTensorVariable: ...

    @dataclass(slots=True)
    class Curve(ResponseCurve):
        gains: list[float]

        def __post_init__(self) -> None:
            self.gains = np.asarray(self.gains, dtype=float).tolist()

        def apply(self, dose: XTensorVariable) -> XTensorVariable:
            def saturate(x: XTensorVariable) -> XTensorVariable:
                return 1 - exp(-x)

            rate = sum(square(g) for g in self.gains)
            return saturate(as_xtensor(dose.values * rate, dims=dose.dims))

    class Base(GraphTerm, ABC):
        @property
        @abstractmethod
        def data_vars(self) -> tuple[str, ...]:
            """Declare the predictors consumed by the response."""

    class Response(Base):
        def __init__(self, gains: list[float]) -> None:
            self.curve = Curve(gains)

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("dose",)

        def _build(self, context: BuildContext) -> XTensorVariable:
            return self.curve.apply(context.data("dose"))

    response = Response([0.5, 1.5])
    expected = (response + Parameter("bias")).named("expected")
    model = SCM(
        Equation(observed="reading", mu=expected, likelihood=Prior("Normal", sigma=0.2))
    )
    train = xr.Dataset(
        {"dose": ("cell", [0.2, 0.4]), "reading": ("cell", [0.6, 1.0])},
        coords={"cell": ["b", "a"]},
    )
    first = model.fit_result(train, **_SAMPLE_KWARGS)
    response.curve.gains[:] = [1.0]
    second = model.fit_result(train, **_SAMPLE_KWARGS)
    response.curve.gains[:] = [0.0]
    plan = train[["dose"]] * 2
    for fit, rate in ((first, 2.5), (second, 1.0)):
        prediction = fit.sample_posterior_predictive(
            plan, var_names="expected", progressbar=False
        ).expected
        oracle = fit.idata.posterior.bias + (1 - np.exp(-rate * plan.dose))
        xr.testing.assert_allclose(prediction, oracle.transpose(*prediction.dims))
        score = fit.compile(expected).evaluate(plan).term.unstack("sample")
        xr.testing.assert_allclose(score, oracle.transpose(*score.dims))


def test_fit_owns_class_declared_operands_after_source_changes() -> None:
    driver = Data("dose")
    gain = Parameter("gain", Prior("Normal"))
    correction = 3.0 * gain
    original_ref = Ref("gain")

    class Base(ModelTerm):
        dose = driver

    class Calibrated(Base):
        extra = correction
        reference = original_ref

        def create_variable(self) -> XTensorVariable:
            return (
                build_param(self.dose)
                + build_param(self.extra)
                + build_param(self.reference)
            )

    mean = (driver + gain + Calibrated()).named("expected")
    source = SCM(Equation(observed="reading", mu=mean))
    train = xr.Dataset(
        {"dose": ("cell", [1.0, 2.0]), "reading": ("cell", [3.0, 5.0])},
        coords={"cell": ["b", "a"]},
    )
    fit = source.fit_result(train, **_SAMPLE_KWARGS)

    driver.var_name = "unfitted_dose"
    correction.left = 100.0
    original_ref.name = "unfitted_gain"
    Calibrated.reference = Ref("dose")

    assert fit.inputs == ("dose",)
    plan = 2 * train[["dose"]]
    scores = fit.compile(
        {
            "original": mean,
            "named": Ref("expected"),
            "gain": original_ref,
        },
        plan,
        vary=(),
    ).evaluate()
    draws = fit.sample_posterior_predictive(
        plan, var_names="expected", progressbar=False
    ).expected.stack(sample=("chain", "draw"))
    posterior = fit.idata.posterior.gain.stack(sample=("chain", "draw"))
    oracle = 2 * plan.dose + 5 * posterior
    xr.testing.assert_allclose(scores.original, oracle.transpose(*scores.original.dims))
    xr.testing.assert_allclose(scores.original, scores.named)
    xr.testing.assert_allclose(scores.original, draws.transpose(*scores.original.dims))
    xr.testing.assert_allclose(scores.gain, posterior)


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
