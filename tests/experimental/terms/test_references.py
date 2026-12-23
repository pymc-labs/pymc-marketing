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
"""Behavioral contracts for references in experimental SCM equations."""

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytest
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view
from pymc_extras.prior import Prior
from pytensor import scan
from pytensor.compile.builders import OpFromGraph
from scipy.stats import norm

from pymc_marketing.experimental.terms import SCM, MediaTransform, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import (
    Data,
    Dot,
    Equation,
    ModelTerm,
    Parameter,
    Ref,
    build_param,
)


def test_forward_references_in_an_undated_joint_model() -> None:
    data = xr.Dataset(
        {
            "drive": ("station", [2.0, -1.0, 3.0]),
            "measured": ("station", [1.5, 0.5, -0.5]),
            "response": ("station", [3.0, 1.0, -2.0]),
        },
        coords={"station": ["east", "west", "central"]},
    )
    gain = Parameter("gain", Prior("Normal", dims="station"))
    upstream = Equation(
        name="stage",
        observed="measured",
        mu=(Data("drive") * gain).named("location"),
        likelihood=Prior("Normal", sigma=1),
    )
    downstream = Equation(
        observed="response",
        mu=Ref("drive") + Ref("gain") + Ref("location") + Ref("stage"),
        likelihood=Prior("Normal", sigma=1),
    )
    scm = SCM(downstream, upstream)
    shared = next(
        line for line in scm.describe().splitlines() if line.startswith("Shared terms:")
    )
    assert "gain" in shared and "Data('drive')" in shared
    model = scm.build_model(data)

    point = np.array([0.25, -0.5, 1.5])
    location = data["drive"].values * point
    expected = (
        norm.logpdf(point).sum()
        + norm.logpdf(data["measured"], loc=location).sum()
        + norm.logpdf(
            data["response"], loc=data["drive"] + point + location + data["measured"]
        ).sum()
    )
    np.testing.assert_allclose(model.compile_logp()({"gain": point}), expected)
    assert model.coords["station"] == ("east", "west", "central")
    assert model.named_vars_to_dims["response"] == ("station",)


def test_describe_counts_uses_of_the_target_not_the_ref_wrapper() -> None:
    declaration = Equation(observed="calibration", mu=Parameter("gain"))
    ref = Ref("gain")
    for other in (ref, Ref("gain")):
        model = SCM(declaration, Equation(observed="reading", mu=ref + other))
        assert "Shared terms: gain" in model.describe().splitlines()


@pytest.mark.parametrize("operation", ["build", "history"])
def test_reference_cycle_is_reported(operation: str) -> None:
    left = Equation(observed="left", mu=Ref("right"))
    right = Equation(observed="right", mu=(2 * Ref("left")).named("link"))

    with pytest.raises(ValueError, match=r"(?i)\bcycle\b"):
        scm = SCM(left, right)
        if operation == "build":
            scm.build_model(xr.Dataset({"left": 0.0, "right": 1.0}))
        else:
            _ = scm.required_history


def test_reference_to_built_dot_coefficient_uses_the_coefficient() -> None:
    data = xr.Dataset(
        {
            "features": (("unit", "feature"), [[1.0, 2.0], [-1.0, 0.5], [2.0, -2.0]]),
            "score": ("unit", [0.0, -1.0, 2.0]),
            "calibration": ("feature", [1.0, -0.5]),
        },
        coords={"unit": ["a", "b", "c"], "feature": ["width", "height"]},
    )
    score = Equation(
        observed="score",
        mu=Dot(
            var_name="features", name="weights", prior=Prior("Normal", dims="feature")
        ),
        likelihood=Prior("Normal", sigma=1),
    )
    calibration = Equation(
        observed="calibration", mu=Ref("weights"), likelihood=Prior("Normal", sigma=1)
    )
    model = SCM(score, calibration).build_model(data)

    weights = np.array([0.4, -0.75])
    expected = (
        norm.logpdf(weights).sum()
        + norm.logpdf(data["score"], loc=data["features"].values @ weights).sum()
        + norm.logpdf(data["calibration"], loc=weights).sum()
    )
    np.testing.assert_allclose(model.compile_logp()({"weights": weights}), expected)


def _geometric_sum(history: np.ndarray, future: np.ndarray, alpha: float) -> np.ndarray:
    prefix = np.broadcast_to(history, (*future.shape[:-1], history.size))
    series = np.concatenate([prefix, future], axis=-1)
    windows = sliding_window_view(series, history.size + 1, axis=-1)
    return windows @ alpha ** np.arange(history.size, -1, -1)


def test_generated_name_connects_history_and_checks_plain_report_axes() -> None:
    class PlainReading(ModelTerm):
        def __init__(self) -> None:
            self.signal = Data("signal")

        def create_variable(self):
            return pm.Deterministic(
                "plain_step", 3 * build_param(self.signal).values, dims="date"
            )

    class UnregisteredReading(ModelTerm):
        signal = Data("signal")

        def __init__(self, debug_name: str | None = None) -> None:
            self.debug_name = debug_name

        def create_variable(self):
            value = 2 * build_param(self.signal).values
            value.name = self.debug_name
            return value

    class Reading(ModelTerm):
        def __init__(self) -> None:
            self.total = (2 * Data("signal")).sum("date").named("diagnostic_total")
            self.step = PlainReading()
            self.anonymous = UnregisteredReading()
            self.debug = UnregisteredReading("debug_only")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.raw = pm.Data("plain_input", ds.signal.values, dims="date")
            self.unlabeled = pm.Data("unlabeled", ds.signal.values)
            pmd.Data("eager_centered", ds.signal - ds.signal.mean("date"))
            pmd.Data("lead", ds.signal.shift(date=-1, fill_value=0))

        @property
        def frozen_deterministics(self) -> tuple[str, ...]:
            return ("training_mean",)

        def create_variable(self):
            pm.Deterministic("raw_copy", 2 * self.raw, dims="date")
            pm.Deterministic("by_length", self.raw / self.raw.shape[0], dims="date")
            outer = self.raw[:, None] * self.raw[None, :]
            pm.Deterministic("outer_length", outer.shape[1])
            pmd.Deterministic(
                "from_plain", pmd.as_xtensor(build_param(self.step), dims=("date",))
            )
            pmd.Deterministic(
                "from_anonymous",
                pmd.as_xtensor(build_param(self.anonymous), dims=("date",)),
            )
            pmd.Deterministic(
                "from_debug", pmd.as_xtensor(build_param(self.debug), dims=("date",))
            )
            pm.Deterministic(
                "by_coord",
                self.raw / pm.modelcontext(None).dim_lengths["date"],
                dims="date",
            )
            pm.Deterministic("raw_total", self.raw.sum())
            pm.Deterministic("unlabeled_total", self.unlabeled.sum())
            pm.Deterministic("raw_centered", self.raw - self.raw.mean(), dims="date")
            pmd.Deterministic(
                "reversed_reading", pmd.as_xtensor(self.raw[::-1], dims=("date",))
            )
            center = pmd.Deterministic(
                "training_mean", pmd.as_xtensor(self.unlabeled.mean(), dims=())
            )
            pmd.Deterministic(
                "corrected", pmd.as_xtensor(self.raw, dims=("date",)) - center
            )
            return build_param(self.total)

    class Filtered(ModelTerm):
        def __init__(self, inner: ModelTerm) -> None:
            self.inner = inner

        def create_variable(self):
            value = build_param(self.inner)
            pm.Deterministic("plain", 2 * value.values, dims="date")
            pm.Deterministic("total", value.values.sum())
            pm.Deterministic(
                "centered", value.values - value.values.mean(), dims="date"
            )
            return pmd.Deterministic("filtered", value)

    dates = pd.date_range("2025-01-01", periods=10)
    signal = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0])
    train = xr.Dataset(
        {
            "signal": ("date", signal[:7]),
            "x": ("date", np.ones(7)),
            "y": ("date", np.ones(7)),
        },
        coords={"date": dates[:7]},
    )
    future = xr.Dataset({"signal": ("date", signal[7:])}, coords={"date": dates[7:]})
    first = Data("signal") >> GeometricAdstock(
        l_max=3, priors={"alpha": 0.5}, normalize=False, prefix="first"
    )
    second = MediaTransform(
        Ref("filtered"),
        GeometricAdstock(
            l_max=3, priors={"alpha": 0.25}, normalize=False, prefix="second"
        ),
    )
    model = SCM(
        Equation(observed="x", mu=Filtered(first) + Reading() + Parameter("level")),
        Equation(observed="y", mu=second.named("cascade")),
    )
    assert model.required_history == 2  # The custom output does not exist until build.
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert model.required_history == 4
    assert "Required history: 4" in model.describe().splitlines()
    result = model.sample_posterior_predictive(
        future,
        var_names=[
            "cascade",
            "plain",
            "raw_copy",
            "corrected",
            "from_plain",
            "from_anonymous",
            "from_debug",
        ],
        random_seed=9,
        progressbar=False,
    )
    intermediate = _geometric_sum(signal[3:5], signal[5:], 0.5)
    expected = _geometric_sum(intermediate[:2], intermediate[2:], 0.25)
    np.testing.assert_allclose(
        result.cascade.values, np.broadcast_to(expected, result.cascade.shape)
    )
    np.testing.assert_allclose(
        result.plain.values, np.broadcast_to(2 * intermediate[2:], result.plain.shape)
    )
    xr.testing.assert_equal(result.date, future.date)
    np.testing.assert_array_equal(
        result.raw_copy, np.broadcast_to(2 * signal[7:], result.raw_copy.shape)
    )
    np.testing.assert_array_equal(
        result.from_plain, np.broadcast_to(3 * signal[7:], result.from_plain.shape)
    )
    xr.testing.assert_equal(result.from_anonymous, result.raw_copy)
    xr.testing.assert_equal(result.from_debug, result.raw_copy)
    np.testing.assert_allclose(
        result.corrected,
        np.broadcast_to(signal[7:] - signal[:7].mean(), result.corrected.shape),
    )
    for name in (
        "total",
        "centered",
        "eager_centered",
        "by_length",
        "outer_length",
        "by_coord",
        "diagnostic_total",
        "lead",
        "raw_total",
        "raw_centered",
        "reversed_reading",
        "unlabeled",
        "unlabeled_total",
    ):
        with pytest.raises(ValueError, match=r"date.*history"):
            model.validate_prediction(future, var_names=["cascade", name])
    # The unfiltered registration has no lookback of its own.
    unfiltered = model.sample_posterior_predictive(
        future,
        var_names=["plain_input", "raw_total", "eager_centered", "by_length"],
        random_seed=9,
        progressbar=False,
    )
    np.testing.assert_array_equal(unfiltered.raw_total, signal[7:].sum())
    np.testing.assert_allclose(
        unfiltered.by_length,
        np.broadcast_to(signal[7:] / len(signal[7:]), unfiltered.by_length.shape),
    )
    np.testing.assert_allclose(
        unfiltered.eager_centered,
        np.broadcast_to(
            signal[7:] - signal[7:].mean(), unfiltered.eager_centered.shape
        ),
    )
    xr.testing.assert_equal(unfiltered.date, future.date)


def test_nested_builders_can_exchange_generated_names_in_fitted_order() -> None:
    class Inner(ModelTerm):
        def __init__(self) -> None:
            self.input = Ref("early")

        def create_variable(self):
            return pmd.Deterministic("middle", 2 * build_param(self.input))

    class Outer(ModelTerm):
        def __init__(self) -> None:
            self.source = Data("x")
            self.inner = Inner()
            self.output = Ref("middle")

        def create_variable(self):
            pmd.Deterministic("early", build_param(self.source) + 1)
            build_param(self.inner)
            return 3 * build_param(self.output)

    model = SCM(Equation(observed="y", mu=Outer().named("result") + Parameter("bias")))
    model.fit(
        xr.Dataset({"x": 1.0, "y": 12.0}),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = xr.Dataset({"x": 5.0})
    model.validate_prediction(future)
    expected = {"early": 6.0, "middle": 12.0, "result": 36.0}
    for names in (["middle"], ["result"], list(expected), list(reversed(expected))):
        forecast = model.sample_posterior_predictive(
            future, var_names=names, random_seed=9, progressbar=False
        )
        for name in names:
            np.testing.assert_array_equal(forecast[name], expected[name])


def test_one_builder_can_publish_and_consume_a_lag_in_either_output_order() -> None:
    class Cascade(ModelTerm):
        def __init__(self) -> None:
            self.signal = Data("signal")
            self.first = self.signal >> GeometricAdstock(
                l_max=2, priors={"alpha": 0.5}, normalize=False, prefix="first"
            )
            self.second = MediaTransform(
                Ref("early"),
                GeometricAdstock(
                    l_max=4, priors={"alpha": 0.25}, normalize=False, prefix="second"
                ),
            ).named("cascade")

        def create_variable(self):
            pmd.Deterministic("pointwise", 2 * build_param(self.signal))
            pmd.Deterministic("early", build_param(self.first))
            return build_param(self.second)

    signal = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0])
    data = xr.Dataset(
        {"signal": ("date", signal), "response": ("date", np.ones_like(signal))},
        coords={"date": pd.date_range("2026-01-01", periods=len(signal))},
    )
    parallel = MediaTransform(
        Ref("early"),
        GeometricAdstock(
            l_max=3, priors={"alpha": 0.5}, normalize=False, prefix="third"
        ),
    ).named("parallel")
    # The parallel branch starts at early, not at the end of cascade.
    model = SCM(
        Equation(observed="response", mu=Cascade() + parallel + Parameter("bias"))
    )
    model.fit(
        data.isel(date=slice(7)),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert model.required_history == 4
    future = data[["signal"]].isel(date=slice(7, None))
    irregular = future.assign_coords(
        date=pd.to_datetime(["2026-02-05", "2026-04-04", "2026-04-08"])
    )
    direct = model.sample_posterior_predictive(
        irregular, var_names="pointwise", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        direct.pointwise, np.broadcast_to(2 * signal[7:], direct.pointwise.shape)
    )
    xr.testing.assert_equal(direct.date, irregular.date)
    with pytest.raises(ValueError, match="consecutive"):
        model.validate_prediction(irregular, var_names=["pointwise", "cascade"])
    early = np.convolve(signal, [1.0, 0.5])[: len(signal)]
    expected = np.convolve(early, 0.25 ** np.arange(4))[7 : len(signal)]
    for names in (
        ["early", "cascade"],
        ["cascade", "early"],
        ["cascade"],
        ["parallel", "cascade"],
    ):
        result = model.sample_posterior_predictive(
            future, var_names=names, random_seed=9, progressbar=False
        )
        np.testing.assert_allclose(
            result.cascade, np.broadcast_to(expected, result.cascade.shape)
        )
        if "early" in names:
            np.testing.assert_allclose(
                result.early, np.broadcast_to(early[7:], result.early.shape)
            )
        if "parallel" in names:
            other = np.convolve(early, 0.5 ** np.arange(3))[7 : len(signal)]
            np.testing.assert_allclose(
                result.parallel, np.broadcast_to(other, result.parallel.shape)
            )


@pytest.mark.parametrize(
    "returned", ["scaled", "summary", "unpublished", "pointwise", "referenced", "plain"]
)
def test_custom_lookback_belongs_to_the_lag_not_its_pointwise_input(
    returned: str,
) -> None:
    class Previous(ModelTerm):
        required_history = 1

        def __init__(self) -> None:
            self.signal = Data("signal")
            if returned == "referenced":
                self.previous = Ref("previous")

        def create_variable(self):
            value = pmd.Deterministic("raw_signal", build_param(self.signal))
            pmd.Deterministic("centered_signal", value - value.mean("date"))
            pmd.Deterministic("flipped", value.isel(date=slice(None, None, -1)))
            pm.Deterministic("plain_flipped", value.values[::-1], dims="date")
            ordinal = pmd.as_xtensor(
                pt.arange(pm.modelcontext(None).dim_lengths["date"]), dims=("date",)
            )
            pmd.Deterministic("ordinal", ordinal)
            pmd.Deterministic("indexed", value + ordinal)
            pm.Deterministic("positions", pt.arange(value.values.shape[0]), dims="date")
            delayed = pmd.concat(
                [value.isel(date=slice(1)) * 0, value.isel(date=slice(-1))],
                dim="date",
            )
            if returned == "unpublished":
                return delayed
            if returned == "plain":
                plain = pm.Deterministic("plain_previous", delayed.values, dims="date")
                delayed = pmd.as_xtensor(plain, dims=("date",))
            previous = pmd.Deterministic("previous", delayed)
            if returned == "summary":
                return previous.sum("date")
            if returned == "pointwise":
                return 2 * value
            if returned == "referenced":
                return 2 * build_param(self.previous)
            return 2 * previous

    dates = pd.date_range("2026-03-01", periods=6)
    train = xr.Dataset(
        {
            "signal": ("date", [2.0, 3.0, 7.0, 9.0]),
            "y": ("date", [1.0, 4.0, 6.0, 14.0]),
        },
        coords={"date": dates[:4]},
    )

    class Calibration(ModelTerm):
        def create_variable(self):
            return pmd.Deterministic("factor", pmd.as_xtensor(2.0))

    # An unrelated generated reference must not hide a selectable lag
    # from model-wide inspection when its builder returns a pointwise value.
    train["other"] = 4.0
    model = SCM(
        Equation(observed="y", mu=Previous().named(returned) + Parameter("bias")),
        Equation(observed="other", mu=Calibration() + Ref("factor")),
    )
    with pytest.raises(ValueError, match="regularly spaced training dates"):
        model.validate(train.assign_coords(date=dates[[0, 1, 2, 4]]))
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert model.required_history == 1
    future = xr.Dataset({"signal": ("date", [5.0, 12.0])}, coords={"date": dates[4:]})
    irregular = future.assign_coords(date=dates[[2, 5]])
    pointwise = model.sample_posterior_predictive(
        irregular, var_names="raw_signal", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        pointwise.raw_signal, np.broadcast_to([5.0, 12.0], pointwise.raw_signal.shape)
    )
    lag = "unpublished" if returned == "unpublished" else "previous"
    with pytest.raises(ValueError, match="consecutive"):
        model.compile(Ref(lag), irregular)
    compiled = model.compile(
        Ref(lag), future, history=train[["signal"]].isel(date=[-1]), vary=()
    )
    np.testing.assert_array_equal(compiled.evaluate().term, [9.0, 5.0])
    centered = model.sample_posterior_predictive(
        irregular, var_names="centered_signal", random_seed=9, progressbar=False
    )
    xr.testing.assert_allclose(
        centered.centered_signal,
        pointwise.raw_signal - pointwise.raw_signal.mean("date"),
    )
    aligned = model.sample_posterior_predictive(
        irregular,
        var_names=["ordinal", "indexed", "positions"],
        random_seed=9,
        progressbar=False,
    )
    np.testing.assert_array_equal(
        aligned.ordinal, np.broadcast_to([0, 1], aligned.ordinal.shape)
    )
    xr.testing.assert_equal(aligned.positions, aligned.ordinal)
    xr.testing.assert_equal(aligned.indexed, pointwise.raw_signal + aligned.ordinal)
    for report_name in (
        "centered_signal",
        "flipped",
        "plain_flipped",
        "ordinal",
        "indexed",
        "positions",
    ):
        with pytest.raises(ValueError, match="reduces or reorders"):
            model.validate_prediction(future, var_names=[report_name, lag])
    if returned == "pointwise":
        report = model.sample_posterior_predictive(
            irregular, var_names=returned, random_seed=9, progressbar=False
        )
        xr.testing.assert_equal(report.pointwise, 2 * pointwise.raw_signal)
        evaluator = model.compile(Ref(returned), irregular, vary=())
        xr.testing.assert_equal(evaluator.evaluate().term, 2 * irregular.signal)
        for selection in ([lag], [returned, lag]):
            with pytest.raises(ValueError, match="consecutive"):
                model.validate_prediction(irregular, var_names=selection)
    requests = [[lag]]
    if returned == "scaled":
        requests.extend([[lag, "scaled"], ["scaled", lag]])
    for names in requests:
        result = model.sample_posterior_predictive(
            future, var_names=names, random_seed=9, progressbar=False
        )
        np.testing.assert_array_equal(
            result[lag], np.broadcast_to([9.0, 5.0], result[lag].shape)
        )
        if "scaled" in names:
            xr.testing.assert_equal(result.scaled, 2 * result.previous)


def test_splice_only_observed_ancestors_of_selected_lags() -> None:
    class Previous(ModelTerm):
        required_history = 1

        def __init__(self, source: ModelTerm) -> None:
            self.source = source

        def create_variable(self):
            value = build_param(self.source)
            return pmd.concat(
                [value.isel(date=slice(1)) * 0, value.isel(date=slice(-1))], dim="date"
            )

    level = Equation(name="level", dims="date")
    model = SCM(
        Equation(observed="y", mu=Previous(Data("signal")).named("previous")),
        Equation(observed="z", mu=Previous(level).named("latent_lag")),
    )
    rows = xr.Dataset(
        {"signal": ("date", [2.0, 3.0, 7.0, 9.0, 5.0, 12.0])},
        coords={"date": pd.date_range("2026-03-01", periods=6)},
    )
    train = rows.isel(date=slice(4))
    model.fit(
        train.assign(y=train.signal, z=-train.signal),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = rows.isel(date=slice(4, None))
    for plan in (future, Scenario(future, history=train.isel(date=[-1]))):
        result = model.sample_posterior_predictive(
            plan, var_names=["level", "previous"], random_seed=9, progressbar=False
        )
        xr.testing.assert_equal(result.level.date, future.date)
        np.testing.assert_array_equal(
            result.previous, np.broadcast_to([9.0, 5.0], result.previous.shape)
        )
        with pytest.raises(ValueError, match=r"level.*unobserved history"):
            model.validate_prediction(plan, var_names=["previous", "latent_lag"])


def test_masked_gather_replays_a_forward_input_reference_before_trimming() -> None:
    class Previous(ModelTerm):
        required_history = 1

        def __init__(self, *, reverse: bool = False) -> None:
            self.raw = Ref("signal")
            self.reverse = reverse

        def register_data(self, ds: xr.Dataset) -> None:
            values = build_param(self.raw).get_value()
            self.signal = pmd.Data("reading", xr.DataArray(values, dims="date"))

        def create_variable(self):
            values = self.signal.values
            row = pt.arange(values.shape[0])
            lag = pt.where(row > 0, values[row - 1], 0.0)
            if self.reverse:
                return pmd.as_xtensor(lag[::-1], dims=("date",))
            return 2 * pmd.Deterministic(
                "previous", pmd.as_xtensor(lag, dims=("date",))
            )

    rows = xr.Dataset(
        {"signal": ("date", [2.0, 3.0, 7.0, 9.0, 5.0, 12.0])},
        coords={"date": pd.date_range("2026-03-01", periods=6)},
    )

    class Retained(ModelTerm):
        source = Ref("previous")
        data_vars = ("gain",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.lag = build_param(self.source)
            self.gain = pmd.Data("gain", ds.gain)

        def create_variable(self):
            return self.gain * self.lag

    class Materialized(ModelTerm):
        source = Ref("previous")

        def register_data(self, ds: xr.Dataset) -> None:
            lag = build_param(self.source).values.eval()
            self.value = pmd.Data("captured", xr.DataArray(lag, dims="date"))

        def create_variable(self) -> pmd.XTensorVariable:
            return self.value

    model = SCM(
        Equation(observed="meter", mu=Data("driver")),
        Equation(
            observed="y",
            mu=Previous().named("scaled") + Data("signal") + Parameter("bias"),
        ),
        Equation(observed="z", mu=Materialized()),
        Equation(observed="u", mu=Retained().named("weighted")),
    )
    model.fit(
        rows.assign(
            y=rows.signal, z=rows.signal, u=rows.signal, gain=2.0, meter=1.0, driver=2.0
        ).isel(date=slice(4)),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = rows.isel(date=slice(4, None))
    result = model.sample_posterior_predictive(
        future, var_names="previous", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        result.previous, np.broadcast_to([9.0, 5.0], result.previous.shape)
    )
    plan = Scenario(future, history=rows.isel(date=[3]), vary=())
    weighted = Scenario(future.assign(gain=3.0), history=rows.isel(date=[3]), vary=())
    predicted = model.sample_posterior_predictive(
        weighted, var_names="weighted", random_seed=9, progressbar=False
    )["weighted"]
    np.testing.assert_array_equal(
        predicted, np.broadcast_to([27.0, 15.0], predicted.shape)
    )
    scores = model.compile(
        {"fitted": Ref("weighted"), "fresh": Retained()}, weighted
    ).evaluate()
    np.testing.assert_array_equal(scores.fitted, [27.0, 15.0])
    xr.testing.assert_equal(scores.fresh, scores.fitted)
    # Eagerly copying a lag loses the symbolic history boundary. Do not
    # silently return a zero-padded first row in place of measured history.
    with pytest.raises(ValueError, match="materialize a temporal dependency"):
        model.validate_prediction(future, var_names="captured")
    with pytest.raises(ValueError, match="materialize a temporal dependency"):
        model.compile(Ref("captured"), plan)
    score = model.compile(Ref("scaled"), plan).evaluate()
    np.testing.assert_array_equal(score.term, [18.0, 10.0])
    xr.testing.assert_equal(model.compile(Previous(), plan).evaluate().term, score.term)
    with pytest.raises(ValueError, match="original order"):
        model.compile(Previous(reverse=True), plan)

    class Borrow(Previous):
        def __init__(self, *, reverse: bool = False, level: float | Ref = 0.0) -> None:
            self.raw = Ref("reading")
            self.level = level
            self.reverse = reverse

        def register_data(self, ds: xr.Dataset) -> None:
            self.signal = build_param(self.raw) + build_param(self.level)

    xr.testing.assert_equal(model.compile(Borrow(), plan).evaluate().term, score.term)
    with pytest.raises(ValueError, match="original order"):
        model.compile(Borrow(reverse=True), plan)

    class MaterializedInput(Previous):
        data_vars = ("signal",)
        meter = Ref("meter")

        def register_data(self, ds: xr.Dataset) -> None:
            factor = build_param(self.meter).values.eval().item()
            self.signal = pmd.Data("amplified", ds.signal * factor)

    assigned = Scenario(
        future, history=rows.isel(date=[3]), interventions={"meter": 11.0}, vary=()
    )
    for term in (Borrow(level=Ref("meter")), MaterializedInput()):
        with pytest.raises(ValueError, match="Static intervention on 'meter'"):
            model.compile(term, assigned)
    with pytest.raises(ValueError, match="consecutive"):
        model.validate_prediction(
            future.assign_coords(date=rows.date.values[[2, 5]]), var_names="previous"
        )


def test_causal_gather_is_distinct_from_a_pointwise_return_and_a_lead() -> None:
    class Reversed(ModelTerm):
        required_history = 1
        signal = Data("signal")

        def create_variable(self):
            return pmd.as_xtensor(build_param(self.signal).values[::-1], dims=("date",))

    class ClippedLag(ModelTerm):
        required_history = 1
        signal = Data("signal")

        def create_variable(self):
            values = build_param(self.signal).values
            rows = pt.arange(values.shape[0])
            return pmd.as_xtensor(
                values[pt.minimum(pt.maximum(rows - 1, 0), 2)], dims=("date",)
            )

    class Gather(ModelTerm):
        required_history = 1
        signal = Data("signal")

        def create_variable(self):
            value = build_param(self.signal)
            rows = pt.arange(value.values.shape[0])
            pmd.Deterministic(
                "sorted_signal", pmd.as_xtensor(pt.sort(value.values), dims=("date",))
            )
            for name, index in (
                ("previous", pt.maximum(rows - 1, 0)),
                ("clipped", pt.minimum(pt.maximum(rows - 1, 0), 2)),
                (
                    "shortened",
                    pt.where(
                        pt.eq(value.values[:-1].shape[0], value.values.shape[0]),
                        pt.maximum(rows - 1, 0),
                        (rows + 1) % value.values.shape[0],
                    ),
                ),
                ("following", pt.minimum(rows + 1, value.values.shape[0] - 1)),
            ):
                pmd.Deterministic(
                    name, pmd.as_xtensor(value.values[index], dims=("date",))
                )
            return 2 * value

    dates = pd.date_range("2026-03-01", periods=6)
    train = xr.Dataset(
        {
            "signal": ("date", [2.0, 3.0, 7.0, 9.0]),
            "y": ("date", [1.0, 4.0, 6.0, 14.0]),
        },
        coords={"date": dates[:4]},
    )
    model = SCM(
        Equation(
            observed="y",
            mu=Gather().named("current")
            + ClippedLag().named("single")
            + Reversed().named("reverse")
            + Parameter("bias"),
        )
    )
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = xr.Dataset({"signal": ("date", [5.0, 12.0])}, coords={"date": dates[4:]})
    template = model.prediction_template(var_names="previous", dates=dates[4:])
    assert set(template.data_vars) == {"signal"}
    result = model.sample_posterior_predictive(
        future, var_names=["previous", "current"], random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        result.previous, np.broadcast_to([9.0, 5.0], result.previous.shape)
    )
    np.testing.assert_array_equal(
        result.current, np.broadcast_to([10.0, 24.0], result.current.shape)
    )
    # The upper clip is inert for four training rows but not on six
    # combined rows. Never reuse that fitted proof on a longer window.
    plan = Scenario(future, history=train[["signal"]], vary=())
    with pytest.raises(ValueError, match="reduces or reorders"):
        model.validate_prediction(plan, var_names=["previous", "clipped"])
    with pytest.raises(ValueError, match="original order"):
        model.compile(Ref("clipped"), plan)
    for name in ("single", "reverse"):
        with pytest.raises(ValueError, match="reduces or reorders"):
            model.validate_prediction(plan, var_names=name)
        with pytest.raises(ValueError, match="original order"):
            model.compile(Ref(name), plan)
    np.testing.assert_array_equal(
        model.compile(Ref("previous"), plan).evaluate().term, [9.0, 5.0]
    )
    for name in ("following", "sorted_signal", "shortened"):
        with pytest.raises(ValueError, match="reduces or reorders"):
            model.validate_prediction(future, var_names=["previous", name])
        with pytest.raises(ValueError, match="original order"):
            model.compile(Ref(name), future, history=train[["signal"]].isel(date=[-1]))
    irregular = future.assign_coords(date=dates[[2, 5]])
    standalone = model.sample_posterior_predictive(
        irregular, var_names="sorted_signal", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        standalone.sorted_signal,
        np.broadcast_to([5.0, 12.0], standalone.sorted_signal.shape),
    )
    model.validate_prediction(irregular, var_names="current")
    with pytest.raises(ValueError, match="consecutive"):
        model.validate_prediction(irregular, var_names="previous")


@pytest.mark.parametrize(
    "kind", ["gathers", "published", "symbolic_slice", "labeled_slice", "indexed_write"]
)
def test_bounded_shift_preserves_observations_without_trusting_wraparound(
    kind: str,
) -> None:
    class Previous(ModelTerm):
        required_history = 2

        def __init__(self) -> None:
            self.signal = Data("signal")

        def create_variable(self):
            x = build_param(self.signal)
            y = x.values
            n = y.shape[0]
            if kind in ("gathers", "published"):
                positions = pt.maximum(pt.arange(n) - 1, 0)
                first = y[positions]
                if kind == "published":
                    first = pmd.Deterministic(
                        "first", pmd.as_xtensor(first, dims=("date",))
                    ).values
                delayed = pmd.as_xtensor(first[positions], dims=("date",))
            elif kind == "indexed_write":
                delayed = pmd.as_xtensor(
                    pt.set_subtensor(pt.zeros_like(y)[2:], y[:-2]), dims=("date",)
                )
            elif kind == "symbolic_slice":
                delayed = pmd.as_xtensor(
                    pt.concatenate([pt.zeros_like(y[:2]), y[: n - 2]]), dims=("date",)
                )
            else:
                delayed = pmd.concat(
                    [x.isel(date=slice(2)) * 0, x.isel(date=slice(n - 2))], dim="date"
                )
            pmd.Deterministic("previous", delayed)
            pmd.Deterministic(
                "wrapped",
                pmd.as_xtensor(pt.concatenate([y[-2:], y[:-2]]), dims=("date",)),
            )
            return 2 * x

    dates = pd.date_range("2026-03-01", periods=6)
    train = xr.Dataset(
        {
            "signal": ("date", [2.0, 3.0, 7.0, 9.0]),
            "y": ("date", [1.0, 4.0, 6.0, 14.0]),
        },
        coords={"date": dates[:4]},
    )
    model = SCM(
        Equation(observed="y", mu=Previous().named("current") + Parameter("bias"))
    )
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = xr.Dataset({"signal": ("date", [13.0, 17.0])}, coords={"date": dates[4:]})
    result = model.sample_posterior_predictive(
        future, var_names="previous", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        result.previous, np.broadcast_to([7.0, 9.0], result.previous.shape)
    )
    history = train[["signal"]].isel(date=slice(-2, None))
    compiled = model.compile(Ref("previous"), future, history=history, vary=())
    np.testing.assert_array_equal(compiled.evaluate().term, [7.0, 9.0])
    if kind == "published":
        assert model.required_history == 2
        names = ["first", "previous"]
        joint = model.sample_posterior_predictive(
            future, var_names=names, random_seed=9, progressbar=False
        )
        scores = model.compile(
            {name: Ref(name) for name in names}, future, history=history, vary=()
        ).evaluate()
        for name, expected in (("first", [9.0, 13.0]), ("previous", [7.0, 9.0])):
            np.testing.assert_array_equal(scores[name], expected)
            np.testing.assert_array_equal(
                joint[name], np.broadcast_to(expected, joint[name].shape)
            )
    short = history.isel(date=[-1])
    with pytest.raises(ValueError, match="reduces or reorders"):
        model.validate_prediction(
            Scenario(future, history=short), var_names=["previous", "wrapped"]
        )
    with pytest.raises(ValueError, match="original order"):
        model.compile(Ref("wrapped"), future, history=short)
    irregular = future.assign_coords(date=dates[[2, 5]])
    model.validate_prediction(irregular, var_names="current")
    with pytest.raises(ValueError, match="consecutive"):
        model.validate_prediction(irregular, var_names="previous")


@pytest.mark.parametrize("training_rows", [1, 4])
@pytest.mark.parametrize("date_axis", [0, 1])
def test_lag_requires_cadence_but_cannot_select_a_station_from_the_window_size(
    training_rows: int,
    date_axis: int,
) -> None:
    class Station(ModelTerm):
        required_history = 1

        def __init__(self) -> None:
            self.readings = Data("readings")

        def create_variable(self):
            readings = build_param(self.readings)
            values = readings.values
            n = values.shape[date_axis]
            position = pt.maximum(pt.arange(n) - 1, 0)
            for name, station in (("fixed", 1), ("switching", n % 2)):
                selected = (
                    values[position, station]
                    if date_axis == 0
                    else values[station, position]
                )
                report = pmd.as_xtensor(selected, dims=("date",))
                pmd.Deterministic(name, report)
            current = values[:, 0] if date_axis == 0 else values[0, :]
            return pmd.as_xtensor(current, dims=("date",))

    dates = pd.date_range("2026-03-01", periods=6)
    data = xr.Dataset(
        {
            "readings": (
                ("date", "station"),
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                    [7.0, 8.0],
                    [9.0, 10.0],
                    [11.0, 12.0],
                ],
            ),
            "y": ("date", [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]),
        },
        coords={"date": dates, "station": ["a", "b"]},
    )
    if date_axis == 1:
        data = data.transpose("station", "date")
    model = SCM(
        Equation(observed="y", mu=Station().named("current") + Parameter("bias"))
    )
    train = data.isel(date=slice(4 - training_rows, 4))
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = data[["readings"]].isel(date=slice(4, None))
    irregular = future.assign_coords(date=dates[[2, 5]])
    model.validate_prediction(irregular, var_names="current")
    if training_rows == 1:
        with pytest.raises(ValueError, match="two training dates"):
            model.validate_prediction(irregular, var_names="fixed")
        with pytest.raises(ValueError, match="two training dates"):
            model.compile(Ref("fixed"), irregular)
        return
    result = model.sample_posterior_predictive(
        future, var_names=["fixed", "current"], random_seed=9, progressbar=False
    )
    history = train[["readings"]].isel(date=[-1])
    scores = model.compile(
        {"fixed": Ref("fixed"), "current": Ref("current")},
        future,
        history=history,
        vary=(),
    ).evaluate()
    for name, expected in (("fixed", [8.0, 10.0]), ("current", [9.0, 11.0])):
        np.testing.assert_array_equal(scores[name], expected)
        np.testing.assert_array_equal(
            result[name], np.broadcast_to(expected, result[name].shape)
        )
    with pytest.raises(ValueError, match="reduces or reorders"):
        model.validate_prediction(future, var_names=["fixed", "switching"])
    with pytest.raises(ValueError, match="original order"):
        model.compile(Ref("switching"), future, history=history)


@pytest.mark.parametrize("publish_child", [False, True])
def test_built_history_uses_parallel_publications_without_explicit_references(
    publish_child: bool,
) -> None:
    def delay(x, count):
        return pmd.concat(
            [x.isel(date=slice(count)) * 0, x.isel(date=slice(-count))],
            dim="date",
        )

    class LongLag(ModelTerm):
        required_history = 3

        def __init__(self) -> None:
            self.y = Data("y")

        def create_variable(self):
            return delay(build_param(self.y), 3)

    class Parallel(ModelTerm):
        required_history = 2

        def __init__(self) -> None:
            self.x = Data("x")
            self.other = LongLag().named("diagnostic") if publish_child else LongLag()

        def create_variable(self):
            short = delay(build_param(self.x), 2)
            if publish_child:
                build_param(self.other)
                return short
            pmd.Deterministic("short", short)
            return build_param(self.other)

    model = SCM(Equation(observed="response", mu=Parallel()))
    rows = np.arange(6.0)
    model.build_model(
        xr.Dataset(
            {"x": ("date", rows), "y": ("date", 2 * rows), "response": ("date", rows)},
            coords={"date": pd.date_range("2026-03-01", periods=len(rows))},
        )
    )
    assert model.required_history == 3
    assert "Required history: 3" in model.describe().splitlines()


def test_merged_lag_counts_the_declaration_once_per_incoming_path() -> None:
    def delay(value, rows):
        return pmd.concat(
            [value.isel(date=slice(rows)) * 0, value.isel(date=slice(-rows))],
            dim="date",
        )

    class LongLag(ModelTerm):
        required_history = 4
        signal = Data("y")

        def create_variable(self):
            return delay(build_param(self.signal), 4)

    class Merge(ModelTerm):
        required_history = 2

        def __init__(self) -> None:
            self.primary = Data("x")
            self.other = LongLag()

        def create_variable(self):
            early = pmd.Deterministic("early", delay(build_param(self.primary), 1))
            mixed = early + build_param(self.other)
            return pmd.Deterministic("late", delay(mixed, 1))

    x = np.arange(10.0, 21.0)
    y = np.arange(100.0, 111.0)
    data = xr.Dataset(
        {"x": ("date", x), "y": ("date", y), "response": ("date", x + y)},
        coords={"date": pd.date_range("2026-03-01", periods=len(x))},
    )
    model = SCM(Equation(observed="response", mu=Merge() + Parameter("bias")))
    model.fit(
        data.isel(date=slice(8)),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    inputs = data[["x", "y"]]
    future = inputs.isel(date=slice(8, None))
    assert model.required_history == 6
    # A full declaration costs two rows along either path. For this
    # implementation, exactly five rows suffice for x[t-2] + y[t-5].
    explicit = Scenario(future, history=inputs.isel(date=slice(3, 8)))
    for scenario in (future, explicit):
        for names in (["late"], ["early", "late"], ["late", "early"]):
            result = model.sample_posterior_predictive(
                scenario, var_names=names, progressbar=False
            )
            expected = x[6:9] + y[3:6]
            np.testing.assert_array_equal(
                result.late, np.broadcast_to(expected, result.late.shape)
            )
            if "early" in names:
                np.testing.assert_array_equal(
                    result.early, np.broadcast_to(x[7:10], result.early.shape)
                )


@pytest.mark.parametrize(
    "kind",
    [
        "kernel",
        "wrapped",
        "scan",
        "contraction",
        "centered",
        "plain_centered",
        "ordinal",
        "indexed",
        "reversed",
    ],
)
def test_published_shift_cannot_replace_the_independent_returned_kernel(
    kind: str,
) -> None:
    class TwoReports(ModelTerm):
        required_history = 1
        primary = Data("primary")
        diagnostic = Data("diagnostic")

        def create_variable(self):
            x = build_param(self.primary).values
            other = build_param(self.diagnostic).values
            rows = pt.arange(other.shape[0])
            diagnostic = pmd.as_xtensor(other[pt.maximum(rows - 1, 0)], dims=("date",))
            pmd.Deterministic("diagnostic_lag", diagnostic)
            if kind == "scan":
                _, previous = scan(
                    lambda current, prior: (current, prior),
                    sequences=x,
                    outputs_info=[pt.zeros((), dtype=x.dtype), None],
                    return_updates=False,
                )
                return pmd.as_xtensor(previous, dims=("date",))
            if kind == "wrapped":
                source = pt.vector(dtype=x.dtype)
                previous = pt.concatenate([source[:1] * 0, source[:-1]])
                result = OpFromGraph([source], [previous])(x)
                return pmd.as_xtensor(result, dims=("date",))
            if kind == "contraction":
                return pmd.as_xtensor(pt.eye(x.shape[0], k=-1) @ x, dims=("date",))
            if kind == "ordinal":
                return pmd.as_xtensor(pt.arange(x.shape[0]), dims=("date",))
            if kind == "indexed":
                return pmd.as_xtensor(x + pt.arange(x.shape[0]), dims=("date",))
            if kind == "reversed":
                return pmd.as_xtensor(x[::-1], dims=("date",))
            if kind == "centered":
                primary = build_param(self.primary)
                return primary - primary.mean("date")
            if kind == "plain_centered":
                return pmd.as_xtensor(x - x.mean(), dims=("date",))
            previous = pt.where(pt.arange(x.shape[0]) > 0, pt.roll(x, 1), 0.0)
            return pmd.as_xtensor(previous, dims=("date",))

    data = xr.Dataset(
        {
            "primary": ("date", [2.0, 3.0, 7.0, 9.0, 5.0, 12.0]),
            "diagnostic": ("date", [1.0, 2.0, 3.0, 4.0, 8.0, 10.0]),
            "y": ("date", [0.0, 2.0, 3.0, 7.0, 9.0, 5.0]),
        },
        coords={"date": pd.date_range("2026-03-01", periods=6)},
    )
    model = SCM(
        Equation(observed="y", mu=TwoReports().named("primary_lag") + Parameter("bias"))
    )
    model.fit(
        data.isel(date=slice(4)),
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    inputs = data[["primary", "diagnostic"]]
    history = inputs.isel(date=[3])
    future = inputs.isel(date=slice(4, None))
    expected = {"primary_lag": [9.0, 5.0], "diagnostic_lag": [4.0, 8.0]}
    if kind == "contraction":
        # The diagnostic gather is still independent. Fail closed on the
        # ambiguous matrix kernel rather than silently forecasting it cold.
        with pytest.raises(ValueError, match="reduces or reorders"):
            model.validate_prediction(future, var_names="primary_lag")
        with pytest.raises(ValueError, match="original order"):
            model.compile(Ref("primary_lag"), future, history=history)
        diagnostic = model.sample_posterior_predictive(
            future, var_names="diagnostic_lag", random_seed=9, progressbar=False
        ).diagnostic_lag
        np.testing.assert_array_equal(
            diagnostic, np.broadcast_to([4.0, 8.0], diagnostic.shape)
        )
        return
    if kind not in ("kernel", "wrapped", "scan"):
        irregular = future.assign_coords(date=data.date.values[[2, 5]])
        single = model.sample_posterior_predictive(
            irregular, var_names="primary_lag", random_seed=9, progressbar=False
        ).primary_lag
        report = {"ordinal": [0, 1], "indexed": [5, 13], "reversed": [12, 5]}.get(
            kind, [-3.5, 3.5]
        )
        np.testing.assert_array_equal(single, np.broadcast_to(report, single.shape))
        with pytest.raises(ValueError, match="reduces or reorders"):
            model.validate_prediction(future, var_names=list(expected))
        with pytest.raises(ValueError, match="original order"):
            model.compile(
                {name: Ref(name) for name in expected}, future, history=history
            )
        return
    for names in (["primary_lag"], ["diagnostic_lag"], list(expected)):
        template = model.prediction_template(var_names=names, dates=future.date.values)
        assert set(template.data_vars) == set(future.data_vars)
        result = model.sample_posterior_predictive(
            future, var_names=names, random_seed=9, progressbar=False
        )
        scores = model.compile(
            {name: Ref(name) for name in names}, future, history=history, vary=()
        ).evaluate()
        for name in names:
            np.testing.assert_array_equal(scores[name], expected[name])
            np.testing.assert_array_equal(
                result[name], np.broadcast_to(expected[name], result[name].shape)
            )


def test_history_checks_actual_lag_inputs_and_calendar_derived_registrations() -> None:
    class Filter(ModelTerm):
        required_history = 1

        def __init__(self) -> None:
            self.signal = Data("signal") * Data("before")
            self.gain = Data("after")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("adjustment",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.adjustment = pmd.Data("registered_adjustment", ds.adjustment)

        def create_variable(self):
            value = build_param(self.signal)
            delayed = pmd.concat(
                [value.isel(date=slice(1)) * 0, value.isel(date=slice(-1))],
                dim="date",
            )
            previous = pmd.Deterministic("previous", delayed)
            return previous * build_param(self.gain) * self.adjustment

    class Calendar(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("level",)

        def register_data(self, ds: xr.Dataset) -> None:
            offsets = xr.DataArray(np.arange(ds.sizes["date"]), dims="date")
            self.elapsed = pmd.Data("elapsed", ds.level * offsets)

        def create_variable(self):
            length = pm.modelcontext(None).dim_lengths["date"]
            pmd.Deterministic("ordinal_total", pmd.as_xtensor(pt.arange(length).sum()))
            return self.elapsed

    dates = pd.date_range("2026-03-01", periods=6)
    train = xr.Dataset(
        {
            "signal": ("date", [2.0, 3.0, 7.0, 9.0]),
            "y": ("date", [1.0, 4.0, 6.0, 14.0]),
            "level": 2.0,
            "before": 1.0,
            "after": 1.0,
            "adjustment": 1.0,
        },
        coords={"date": dates[:4]},
    )
    model = SCM(
        Equation(
            observed="y", mu=Filter().named("scaled") + Calendar() + Parameter("bias")
        )
    )
    model.fit(
        train,
        draws=4,
        tune=10,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = xr.Dataset(
        {
            "signal": ("date", [5.0, 12.0]),
            "level": 2.0,
            "before": 1.0,
            "after": 1.5,
            "adjustment": 2.0,
        },
        coords={"date": dates[4:]},
    )
    result = model.sample_posterior_predictive(
        future, var_names=["previous", "scaled"], random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        result.previous, np.broadcast_to([9.0, 5.0], result.previous.shape)
    )
    xr.testing.assert_equal(result.scaled, 3 * result.previous)
    evaluator = model.compile(
        Ref("scaled"),
        future.drop_vars("level"),
        vary=["after"],
        history=train[["signal"]].isel(date=[-1]),
    )
    np.testing.assert_array_equal(
        evaluator.evaluate(future[["after"]]).term, [27.0, 15.0]
    )
    with pytest.raises(ValueError, match=r"Static inputs.*before"):
        model.validate_prediction(future.assign(before=2.0), var_names="previous")
    elapsed = model.sample_posterior_predictive(
        future, var_names="elapsed", random_seed=9, progressbar=False
    )
    np.testing.assert_array_equal(
        elapsed.elapsed, np.broadcast_to([0.0, 2.0], elapsed.elapsed.shape)
    )
    with pytest.raises(ValueError, match=r"elapsed.*date.*history"):
        model.validate_prediction(future, var_names=["elapsed", "previous"])
    terms = {"previous": Ref("previous"), "ordinal_total": Ref("ordinal_total")}
    assert model.compile(terms, future, vary=()).evaluate().ordinal_total.item() == 1
    with pytest.raises(ValueError, match=r"ordinal_total.*date.*history"):
        model.validate_prediction(future, var_names=list(terms))
    with pytest.raises(ValueError, match=r"ordinal_total.*date.*history"):
        model.compile(terms, future, history=train[["signal"]].isel(date=[-1]), vary=())


def test_cascaded_lookbacks_use_the_effective_observation_reference() -> None:
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    train = xr.Dataset(
        {
            "drive": ("date", [2.0, 3.0, 1.0, 6.0, 2.0, 7.0, 5.0]),
            "measured": ("date", [6.0, 4.0, 12.0, 8.0, 7.0, 20.0, 28.0]),
            "response": ("date", [7.0, 6.0, 14.0, 12.0, 11.0, 23.0, 34.0]),
        },
        coords={"date": dates[:7]},
    )
    future = xr.Dataset(
        {"drive": ("date", [8.0, 1.0, 4.0])}, coords={"date": dates[7:]}
    )
    stage_mean = Data("drive") >> GeometricAdstock(
        l_max=4, priors={"alpha": 0.5}, normalize=False, prefix="first"
    )
    stage = Equation(
        name="stage",
        observed="measured",
        mu=stage_mean.named("stage_mean"),
        likelihood=Prior("Normal", sigma=1),
    )
    carried_stage = MediaTransform(
        Ref("stage"),
        GeometricAdstock(
            l_max=3, priors={"alpha": 0.25}, normalize=False, prefix="second"
        ),
    )
    response = Equation(
        observed="response",
        mu=(Parameter("baseline") + carried_stage).named("response_mean"),
        likelihood=Prior("Normal", sigma=1),
    )
    scm = SCM(response, stage)
    assert scm.required_history == 5
    fit = scm.fit(
        train,
        draws=8,
        tune=12,
        chains=1,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    baseline = fit["posterior"]["baseline"].transpose("chain", "draw").values[..., None]
    predict_kwargs = {"random_seed": 9, "progressbar": False}
    forecast = scm.sample_posterior_predictive(
        future, var_names=["stage", "stage_mean", "response_mean"], **predict_kwargs
    ).transpose("chain", "draw", "date")

    np.testing.assert_array_equal(forecast["date"], future["date"])
    draws = forecast["stage"].values
    expected_stage_mean = _geometric_sum(
        train["drive"].values[-3:], future["drive"].values, 0.5
    )
    np.testing.assert_allclose(
        forecast["stage_mean"], np.broadcast_to(expected_stage_mean, draws.shape)
    )
    measured_history = train["measured"].values[-2:]
    np.testing.assert_allclose(
        forecast["response_mean"],
        baseline + _geometric_sum(measured_history, draws, 0.25),
    )

    held = xr.Dataset({"measured": ("date", [9.0, 3.0, 17.0])}, coords=future.coords)
    with pytest.raises(ValueError, match=r"Required data variable 'drive'"):
        scm.validate_prediction(held)
    conditioned = scm.sample_posterior_predictive(
        held,
        condition_on=["stage"],
        var_names=["stage", "response_mean"],
        **predict_kwargs,
    ).transpose("chain", "draw", "date")

    np.testing.assert_array_equal(conditioned["date"], held["date"])
    np.testing.assert_array_equal(
        conditioned["stage"], np.broadcast_to(held["measured"].values, draws.shape)
    )
    np.testing.assert_allclose(
        conditioned["response_mean"],
        baseline + _geometric_sum(measured_history, held["measured"].values, 0.25),
    )
