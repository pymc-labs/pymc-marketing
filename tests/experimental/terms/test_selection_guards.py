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
"""Guardrails for predicting selected outputs of a fitted SCM."""

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.serialization import SerializationError
from pymc_marketing.terms import (
    Data,
    Dot,
    Equation,
    ModelTerm,
    Parameter,
    Ref,
    Transform,
    build_param,
)
from pymc_marketing.terms._graph import BuildContext, GraphTerm
from pymc_marketing.terms._media import MediaTransform

SAMPLE_KWARGS = {
    "draws": 12,
    "tune": 20,
    "chains": 1,
    "cores": 1,
    "random_seed": 892,
    "progressbar": False,
    "compute_convergence_checks": False,
}
PREDICT_KWARGS = {"random_seed": 7, "progressbar": False}


def test_undated_latent_reuses_fitted_draws_only_with_unchanged_inputs() -> None:
    train = xr.Dataset(
        {
            "x": ("unit", [1.0, 3.0]),
            "offset": ("unit", [0.5, -0.5]),
            "calibration": ("unit", [1.5, 2.5]),
            "outcome": ("unit", [3.0, 5.0]),
        },
        coords={"unit": ["right", "left"]},
    )
    z = Equation(
        name="Z", mu=Data("x"), likelihood=Prior("Normal", sigma=1), dims="unit"
    )
    calibration = Equation(
        observed="calibration", mu=z, likelihood=Prior("Normal", sigma=1)
    )
    mean = (2 * Ref("Z") + Data("offset")).named("outcome_mean")
    outcome = Equation(observed="outcome", mu=mean, likelihood=Prior("Normal", sigma=1))
    scm = SCM(calibration, outcome)
    posterior = scm.fit(train, **SAMPLE_KWARGS)["posterior"].to_dataset()

    # The offset changes the selected mean but is not a parent of Z.
    future = train[["x", "offset"]].assign(offset=train["offset"] + 4)
    result = scm.sample_posterior_predictive(
        future, var_names=["Z", "outcome_mean", "outcome"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(result["Z"], posterior["Z"])
    expected = (2 * posterior["Z"] + future["offset"]).rename("outcome_mean")
    xr.testing.assert_allclose(result["outcome_mean"], expected)
    assert result["outcome"].dims == expected.dims

    changed = future.assign(x=future["x"] + 1)
    # Selecting only the outcome reaches Z through Ref, not via a second root.
    with pytest.raises(ValueError, match=r"(?is)(?=.*latent)(?=.*\bZ\b)(?=.*\bx\b)"):
        scm.sample_posterior_predictive(changed, var_names="outcome", **PREDICT_KWARGS)


def test_implicit_data_replays_calibration_and_guards_fixed_latent_inputs() -> None:
    class Calibrated(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("x", 2 * ds.x)

        def create_variable(self) -> XTensorVariable:
            return self.value

    class Dynamic(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            return build_param(Data("x")) + 1

    latent = Equation(name="level", mu=Dynamic(), likelihood=Prior("Normal", sigma=1))
    model = SCM(
        Equation(observed="calibration", mu=Calibrated()),
        Equation(observed="y", mu=Dynamic().named("reading") + latent + Data("offset")),
    )
    train = xr.Dataset({"x": 2.0, "offset": 1.0, "calibration": 4.0, "y": 10.0})
    posterior = model.fit(train, **SAMPLE_KWARGS).posterior
    for names in (["reading"], ["x", "reading"], ["reading", "x"]):
        future = xr.Dataset({"x": 5.0})
        result = model.sample_posterior_predictive(
            future, var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result.reading, 11.0)
    assert set(model.prediction_template(var_names="level").data_vars) == {"x"}
    same = model.sample_posterior_predictive(
        train[["x", "offset"]].assign(offset=-1.0),
        var_names=["level", "y"],
        **PREDICT_KWARGS,
    )
    xr.testing.assert_equal(same["level"], posterior["level"])
    for name in ("level", "y"):
        with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'x'"):
            model.validate_prediction(
                xr.Dataset({"x": 5.0, "offset": 1.0}), var_names=name
            )


@pytest.mark.parametrize("held", [False, True], ids=["input", "held-parent"])
def test_fixed_latent_checks_the_combined_window(held: bool) -> None:
    dates = pd.date_range("2026-01-01", periods=3)
    train = xr.Dataset(
        {
            "x": ("date", [1.0, 2.0, 3.0]),
            "w": ("date", [1.0, 1.0, 1.0]),
            "y": ("date", [6.0, 6.5, 5.5]),
        },
        coords={"date": dates},
    )
    source = Equation(observed="x", mu=2) if held else Data("x")
    level = Equation(
        name="level", mu=(1.0 * source).sum("date"), likelihood=Prior("Normal", sigma=1)
    )
    model = SCM(Equation(observed="y", mu=(level * Data("w")).named("mean")))
    posterior = model.fit(train, **SAMPLE_KWARGS).posterior
    condition = ["x"] if held else []
    base = train[["x", "w"]]
    # The same training inputs can be supplied as a base and a continuation.
    split = Scenario(
        base.isel(date=slice(None, 2)),
        continuation=base.isel(date=slice(2, None)),
        condition_on=condition,
    )
    draws = model.sample_posterior_predictive(split, var_names="mean", **PREDICT_KWARGS)
    xr.testing.assert_allclose(draws["mean"], posterior["level"] * base.w)
    tail = base.isel(date=slice(0, 1)).assign_coords(
        date=[dates[-1] + pd.Timedelta(days=1)]
    )
    for plan in (
        Scenario(xr.concat([base, tail], dim="date"), condition_on=condition),
        Scenario(base, continuation=tail, condition_on=condition),
    ):
        with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'x'"):
            model.validate_prediction(plan, var_names="mean")


@pytest.mark.parametrize(
    "noncentered", [False, True], ids=["transformed", "noncentered"]
)
def test_dated_latent_redraws_its_innovations_but_not_its_scale(noncentered: bool):
    dates = pd.to_datetime(["2026-03-01", "2026-03-04", "2026-03-19"])
    training = xr.Dataset(
        {"reading": ("date", [0.5, 1.0, 0.25])}, coords={"date": dates}
    )
    if noncentered:
        prior = Prior(
            "Normal", mu=0, sigma=Prior("HalfNormal", sigma=1), centered=False
        )
        outputs = ["level", "level_offset", "level_sigma"]
    else:
        prior = Prior("Normal", mu=0, sigma=1, transform="exp")
        outputs = ["level", "level_raw"]
    level = Equation(name="level", dims="date", likelihood=prior)
    model = SCM(
        Equation(observed="reading", mu=level, likelihood=Prior("Normal", sigma=0.1))
    )
    posterior = model.fit(training, **SAMPLE_KWARGS).posterior
    innovation = outputs[1]
    with pytest.raises(ValueError, match="stochastic innovation"):
        model.compile(Ref(innovation))
    for grid in (dates, pd.to_datetime(["2026-04-02"])):
        future = xr.Dataset(coords={"date": grid})
        draws = model.sample_posterior_predictive(
            future, var_names=outputs, **PREDICT_KWARGS
        )
        assert draws.get_index("date").equals(grid)
        alone = model.sample_posterior_predictive(
            future, var_names=innovation, **PREDICT_KWARGS
        )
        xr.testing.assert_identical(alone[innovation], draws[innovation])
        if grid.equals(dates):
            assert not np.array_equal(draws.level.values, posterior["level"].values)
        if noncentered:
            xr.testing.assert_equal(draws.level_sigma, posterior.level_sigma)
            expected = draws.level_sigma * draws.level_offset
        else:
            expected = np.exp(draws.level_raw)
        xr.testing.assert_allclose(draws.level, expected.transpose(*draws.level.dims))


@pytest.mark.parametrize(
    ("centered", "transform"),
    [(True, None), (True, "exp"), (False, None), (False, "exp")],
)
def test_latent_scale_matching_the_output_grid_stays_fitted(
    centered: bool, transform: str | None
):
    dates = pd.date_range("2026-03-01", periods=4)
    training = xr.Dataset(
        {"reading": ("date", [0.5, 1.0, 0.25, 0.8])}, coords={"date": dates}
    )
    prior = Prior(
        "Normal",
        mu=0,
        sigma=Prior("HalfNormal", sigma=1, dims="date"),
        centered=centered,
        transform=transform,
    )
    level = Equation(name="level", dims="date", likelihood=prior)
    model = SCM(
        Equation(observed="reading", mu=level, likelihood=Prior("Normal", sigma=0.1))
    )
    posterior = model.fit(training, **SAMPLE_KWARGS).posterior
    scale = "level_raw_sigma" if transform else "level_sigma"
    grid = dates[[0, 2]]
    draws = model.sample_posterior_predictive(
        xr.Dataset(coords={"date": grid}), var_names=["level", scale], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(draws[scale], posterior[scale].sel(date=grid))
    assert not np.array_equal(
        draws.level.values, posterior["level"].sel(date=grid).values
    )
    with pytest.raises(ValueError, match=scale):
        model.validate_prediction(
            xr.Dataset(coords={"date": dates + pd.Timedelta(weeks=1)}),
            var_names="level",
        )


def test_parameter_and_sibling_deterministic_have_distinct_replay_boundaries():
    class Calibrated(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            gain = pmd.Normal("gain", mu=0, sigma=1)
            pmd.Deterministic("double_gain", gain * 2)
            pm.Deterministic("plain_gain", gain.values * 3)
            offset = pmd.Normal("offset", mu=0, sigma=1)
            pmd.Deterministic("adjusted_gain", gain + offset)
            return gain

    model = SCM(Equation(observed="reading", mu=Calibrated()))
    fit = model.fit(xr.Dataset({"reading": 1.0}), **SAMPLE_KWARGS)
    posterior = fit.posterior.to_dataset()[["gain"]]
    fit["posterior"] = posterior
    result = model.sample_posterior_predictive(
        xr.Dataset(), var_names=["plain_gain", "double_gain", "gain"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(result.gain, posterior.gain)
    xr.testing.assert_allclose(result.double_gain, 2 * posterior.gain)
    xr.testing.assert_allclose(result.plain_gain, 3 * posterior.gain)
    with pytest.raises(ValueError, match=r"plain_gain.*not dims-native"):
        model.compile(2 * Ref("plain_gain"), xr.Dataset(), vary=())
    with pytest.raises(ValueError, match=r"posterior.*offset"):
        model.validate_prediction(xr.Dataset(), var_names="adjusted_gain")


def test_raw_dot_output_needs_no_coefficient_or_unrelated_inputs() -> None:
    train = xr.Dataset(
        {
            "features": (("unit", "feature"), [[1.0, 0.0], [1.0, 2.0], [-1.0, 3.0]]),
            "reading": ("unit", [1.0, 2.5, 0.5]),
            "control": ("unit", [0.2, 0.5, 0.1]),
        },
        coords={"unit": ["c", "a", "b"], "feature": ["width", "height"]},
    )
    predictor = Dot(
        var_name="features",
        name="weights",
        prior=Prior("Normal", dims="feature", transform="exp"),
    )
    total = Ref("weights").sum("feature").named("total")
    mean = (Parameter("bias") + Data("control") + predictor + total).named("mean")
    model = SCM(Equation(observed="reading", mu=mean))
    fit = model.fit(train, **SAMPLE_KWARGS)
    draws = fit.posterior.to_dataset()[["bias", "weights_raw"]]
    fit["posterior"] = draws
    expected_weights = np.exp(draws.weights_raw)
    assert not model.prediction_template(var_names=["weights", "total"]).variables
    coefficients = model.sample_posterior_predictive(
        xr.Dataset(), var_names=["weights", "weights_raw", "total"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(coefficients.weights_raw, draws.weights_raw)
    xr.testing.assert_allclose(coefficients.weights, expected_weights)
    xr.testing.assert_allclose(coefficients.total, expected_weights.sum("feature"))
    joint = model.sample_posterior_predictive(
        train, var_names=["weights", "mean"], **PREDICT_KWARGS
    )
    xr.testing.assert_allclose(joint.weights, expected_weights)
    xr.testing.assert_allclose(
        joint["mean"],
        draws.bias
        + train.control
        + (expected_weights * (1 + train.features)).sum("feature"),
    )
    posterior = draws[["bias"]]
    fit["posterior"] = posterior
    template = model.prediction_template(var_names="features")
    assert set(template.data_vars) == {"features"}
    future = (train[["features"]] * 3).isel(unit=[2, 0, 1], feature=[1, 0]).transpose()
    result = model.sample_posterior_predictive(
        future, var_names="features", **PREDICT_KWARGS
    )
    expected = (3 * train.features).expand_dims(
        chain=posterior.chain.values, draw=posterior.draw.values
    )
    xr.testing.assert_equal(result.features, expected)
    with pytest.raises(ValueError, match=r"posterior.*weights"):
        model.validate_prediction(train, var_names="mean")


def test_registered_alias_uses_only_its_source_not_the_surrounding_expression() -> None:
    class CalibratedInput(ModelTerm):
        def __init__(self) -> None:
            self.adjustment = Data("adjustment")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.x = pmd.Data("registered_x", ds.x)
            pmd.Data("doubled_x", 2 * ds.x)

        def create_variable(self) -> XTensorVariable:
            return self.x + build_param(self.adjustment)

    class Report(ModelTerm):
        def __init__(self) -> None:
            self.source = Ref("doubled_x")

        def register_data(self, ds: xr.Dataset) -> None:
            values = build_param(self.source).get_value()
            self.value = pmd.Data("tripled", xr.DataArray(3 * values, dims="unit"))

        def create_variable(self) -> XTensorVariable:
            return self.value

    mean = (CalibratedInput() + Parameter("bias")).named("mean")
    model = SCM(Equation(observed="y", mu=mean + Report()))
    train = xr.Dataset(
        {"x": ("unit", [2, 4]), "adjustment": 10.0, "y": ("unit", [12.0, 14.0])},
        coords={"unit": ["small", "large"]},
    )
    posterior = model.fit(train, **SAMPLE_KWARGS).posterior
    template = model.prediction_template(var_names="doubled_x")
    assert set(template.data_vars) == {"x"}
    future = template.assign(x=("unit", [1.5, 3.25]))
    forecast = model.sample_posterior_predictive(
        future, var_names=["doubled_x", "registered_x", "tripled"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(forecast.doubled_x, 2 * forecast.registered_x)
    xr.testing.assert_equal(forecast.tripled, 6 * forecast.registered_x)
    scores = model.compile(
        {"fitted": Ref("tripled"), "fresh": Report()}, future, vary=()
    ).evaluate()
    xr.testing.assert_equal(scores.fresh, 6 * future.x)
    xr.testing.assert_equal(scores.fitted, scores.fresh)
    xr.testing.assert_equal(
        forecast.registered_x,
        future.x.expand_dims(chain=posterior.chain.values, draw=posterior.draw.values),
    )
    for names in (["mean", "registered_x"], ["registered_x", "mean"]):
        joint = model.sample_posterior_predictive(
            future.assign(adjustment=2.0), var_names=names, **PREDICT_KWARGS
        )
        xr.testing.assert_equal(joint.registered_x, forecast.registered_x)
        xr.testing.assert_allclose(joint["mean"], posterior.bias + future.x + 2.0)


def test_ref_rejects_plain_registered_data_even_with_a_data_declaration() -> None:
    class Source(ModelTerm):
        def __init__(self) -> None:
            self.signal = Data("signal")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            pm.Data("signal", ds.signal.values)

        def create_variable(self) -> XTensorVariable:
            return pmd.as_xtensor(build_param(self.signal))

    source = Equation(observed="first", mu=Source())
    consumer = Equation(observed="second", mu=Transform(Ref("signal"), pmd.as_xtensor))
    train = xr.Dataset({"signal": 5.0, "first": 5.0, "second": 5.0})
    with pytest.raises(ValueError, match=r"Ref\('signal'\).*not dims-native"):
        SCM(source, consumer).build_model(train)

    model = SCM(source)
    model.fit(train, **SAMPLE_KWARGS)
    future = xr.Dataset({"signal": 7.0})
    result = model.sample_posterior_predictive(
        future, var_names="signal", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result.signal, 7.0)
    with pytest.raises(ValueError, match=r"Ref\('signal'\).*not dims-native"):
        model.compile(Ref("signal"), future, vary=())


def test_registration_precedes_frozen_owner_and_shared_data_in_every_order() -> None:
    class CalibratedPrior(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.x = pmd.Data("x", 2 * ds.x)
            pmd.Data("shifted", ds.x + 1)
            pmd.Data("scaled_x", 3 * ds.x)

        def create_variable(self) -> XTensorVariable:
            return pmd.Normal("calibration", mu=self.x, sigma=1)

    class Reading(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            return pm.modelcontext(None)["scaled_x"] + 1

    model = SCM(
        Equation(observed="y", mu=CalibratedPrior().named("frozen_mean")),
        Equation(observed="z", mu=(Data("x") + 3).named("shared_mean")),
        Equation(observed="u", mu=Reading().named("reading")),
    )
    fit = model.fit(
        xr.Dataset({"x": 2.0, "y": 4.0, "z": 7.0, "u": 7.0}), **SAMPLE_KWARGS
    )
    assert not model.prediction_template(var_names="frozen_mean").data_vars
    for names in (
        ["frozen_mean", "shifted"],
        ["shared_mean"],
        ["shared_mean", "x", "frozen_mean"],
        ["x", "frozen_mean", "shared_mean"],
        ["reading"],
        ["reading", "frozen_mean"],
        ["frozen_mean", "reading"],
    ):
        assert set(model.prediction_template(var_names=names).data_vars) == {"x"}
        result = model.sample_posterior_predictive(
            xr.Dataset({"x": 5.0}), var_names=names, **PREDICT_KWARGS
        )
        if "frozen_mean" in names:
            xr.testing.assert_equal(result.frozen_mean, fit.posterior.calibration)
        for name, expected in (
            ("x", 10.0),
            ("shared_mean", 13.0),
            ("shifted", 6.0),
            ("reading", 16.0),
        ):
            if name in names:
                np.testing.assert_array_equal(result[name], expected)


def test_an_input_created_later_is_not_visible_during_earlier_registration() -> None:
    class Measurement(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            multiplier = 1 if "gain" in pm.modelcontext(None) else 2
            self.amount = pmd.Data("amount", multiplier * ds.x)

        def create_variable(self) -> XTensorVariable:
            return self.amount

    class Reuse(ModelTerm):
        def register_data(self, ds: xr.Dataset) -> None:
            model = pm.modelcontext(None)
            self.source = model["gain"] if "gain" in model else model["amount"]

        def create_variable(self) -> XTensorVariable:
            return self.source

    reused = Reuse().named("reused")
    mean = (Measurement() + reused + Data("gain")).named("mean")
    model = SCM(Equation(observed="y", mu=mean + Parameter("bias")))
    data = xr.Dataset({"x": 4.0, "gain": 3.0})
    fit = model.fit(data.assign(y=19.0), **SAMPLE_KWARGS)
    np.testing.assert_array_equal(fit.posterior["mean"], 19.0)
    for names in (["reused"], ["gain", "reused"], ["reused", "gain"]):
        result = model.sample_posterior_predictive(
            data, var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result.reused, 8.0)
    for names in (["mean"], ["gain", "mean"], ["mean", "gain", "amount"]):
        prediction = model.sample_posterior_predictive(
            data, var_names=names, **PREDICT_KWARGS
        )
        xr.testing.assert_equal(prediction["mean"], fit.posterior["mean"])
    np.testing.assert_array_equal(
        model.compile(Ref("mean"), data, vary=()).evaluate().term, 19.0
    )


def test_fitted_direct_input_stays_primary_when_an_alias_reuses_it() -> None:
    class ReuseInput(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            model = pm.modelcontext(None)
            self.x = model["x"] if "x" in model else pmd.Data("x", 2 * ds.x)
            pmd.Data("alias", ds.x + 1)

        def create_variable(self) -> XTensorVariable:
            return self.x

    model = SCM(
        Equation(observed="a", mu=(Data("x") + 1).named("report") + Parameter("bias")),
        Equation(observed="b", mu=ReuseInput().named("reused")),
    )
    model.fit(xr.Dataset({"x": 2.0, "a": 3.0, "b": 2.0}), **SAMPLE_KWARGS)
    for names in (["report"], ["reused"], ["report", "alias"], ["alias", "report"]):
        result = model.sample_posterior_predictive(
            xr.Dataset({"x": 5.0}), var_names=names, **PREDICT_KWARGS
        )
        for name in names:
            np.testing.assert_array_equal(
                result[name], 5.0 if name == "reused" else 6.0
            )


@pytest.mark.parametrize("declares_input", [False, True])
def test_later_registration_preserves_the_alias_it_actually_used(
    declares_input: bool,
) -> None:
    class Converted(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x", "rate")

        def register_data(self, ds: xr.Dataset) -> None:
            self.x = pmd.Data("scaled_x", ds.x * ds.rate)

        def create_variable(self) -> XTensorVariable:
            return self.x

    class Reading(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",) if declares_input else ()

        def register_data(self, ds: xr.Dataset) -> None:
            model = pm.modelcontext(None)
            source = (
                model["scaled_x"] if "scaled_x" in model else pmd.Data("raw_x", ds.x)
            )
            self.inputs = {"source": 1 + source}

        def create_variable(self) -> XTensorVariable:
            return self.inputs["source"]

    model = SCM(
        Equation(observed="a", mu=Converted() + Parameter("bias")),
        Equation(observed="b", mu=Reading().named("reading")),
    )
    model.fit(xr.Dataset({"x": 2.0, "rate": 1.0, "a": 2.0, "b": 3.0}), **SAMPLE_KWARGS)
    assert set(model.prediction_template(var_names="reading").data_vars) == {
        "x",
        "rate",
    }
    for names in (["reading"], ["reading", "scaled_x"], ["scaled_x", "reading"]):
        result = model.sample_posterior_predictive(
            xr.Dataset({"x": 5.0, "rate": 3.0}), var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result.reading, 16.0)


def test_raw_column_is_independent_of_an_earlier_container_with_the_same_name() -> None:
    class Source(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("calibration", "multiplier")

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("signal", ds.calibration * ds.multiplier)

        def create_variable(self) -> XTensorVariable:
            return self.value

    class CopyColumn(Source):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("copied_signal", ds.signal)

    model = SCM(
        Equation(observed="a", mu=Source() + Parameter("bias")),
        Equation(observed="b", mu=CopyColumn()),
    )
    train = xr.Dataset(
        {"calibration": 2.0, "multiplier": 2.0, "signal": 3.0, "a": 4.0, "b": 3.0}
    )
    model.fit(train, **SAMPLE_KWARGS)
    assert set(model.prediction_template(var_names="copied_signal").data_vars) == {
        "signal"
    }
    data = xr.Dataset({"signal": 7.0})
    result = model.sample_posterior_predictive(
        data, var_names="copied_signal", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result.copied_signal, 7.0)
    np.testing.assert_array_equal(
        model.compile(Ref("copied_signal"), data, vary=()).evaluate().term, 7.0
    )

    converted = xr.Dataset({"calibration": 7.0, "multiplier": 2.5})
    assert set(model.prediction_template(var_names="signal").data_vars) == set(
        converted.data_vars
    )
    prediction = model.sample_posterior_predictive(
        converted, var_names="signal", **PREDICT_KWARGS
    )
    score = model.compile(Ref("signal"), converted, vary=()).evaluate()
    np.testing.assert_array_equal(prediction.signal, 17.5)
    np.testing.assert_array_equal(score.term, 17.5)


def test_dimension_labels_can_feed_a_fixed_score_but_cannot_be_a_decision() -> None:
    class Levels(ModelTerm):
        data_vars = ("level",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("levels", ds.level)

        def create_variable(self) -> XTensorVariable:
            return self.value

    model = SCM(Equation(observed="y", mu=Levels() + Parameter("bias")))
    plan = xr.Dataset(coords={"level": [3.0, 7.0]})
    model.fit(plan.assign(y=("level", [4.0, 8.0])), **SAMPLE_KWARGS)
    with pytest.raises(ValueError, match=r"Dimension coordinates.*level.*cannot vary"):
        model.compile(Ref("levels"), plan)
    fixed = model.compile(Ref("levels"), plan, vary=()).evaluate()
    xr.testing.assert_equal(fixed.term, plan.level)


def test_registration_receives_transposed_auxiliary_in_fitted_order() -> None:
    class FirstRow(ModelTerm):
        data_vars = ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data(
                "first", xr.DataArray(ds.coords["signal"].values[0, 1])
            )

        def create_variable(self) -> XTensorVariable:
            return self.value

    model = SCM(Equation(observed="y", mu=FirstRow() + Parameter("bias")))
    train = xr.Dataset(
        {"signal": (("site", "probe"), [[1.0, 2.0], [3.0, 4.0]]), "y": 2.0},
        coords={"site": ["east", "west"], "probe": ["a", "b"]},
    )
    model.fit(train.set_coords("signal"), **SAMPLE_KWARGS)
    future = (train[["signal"]] * 10).set_coords("signal").transpose("probe", "site")
    prediction = model.sample_posterior_predictive(
        future, var_names="first", **PREDICT_KWARGS
    )
    score = model.compile(Ref("first"), future, vary=()).evaluate().term
    np.testing.assert_array_equal(prediction["first"], 20.0)
    assert score.item() == 20.0
    assert model.compile(FirstRow(), future, vary=()).evaluate().term.item() == 20.0
    assert future.coords["signal"].dims == ("probe", "site")


def test_auxiliary_roles_reach_fresh_and_fitted_split_window_callbacks() -> None:
    class Reading(ModelTerm):
        data_vars = ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("raw_signal", ds.coords["signal"])

        def create_variable(self) -> XTensorVariable:
            return self.value

    class Double(ModelTerm):
        def __init__(self, source: str, name: str) -> None:
            self.source = Ref(source)
            self.name = name

        def register_data(self, ds: xr.Dataset) -> None:
            values = 2 * build_param(self.source).get_value()
            self.value = pmd.Data(self.name, xr.DataArray(values, dims="date"))

        def create_variable(self) -> XTensorVariable:
            return self.value

    class Fresh(ModelTerm):
        data_vars = ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            factor = 2 if "signal" in ds.coords else 1
            self.value = pmd.Data("fresh_signal", factor * ds.signal)

        def create_variable(self) -> XTensorVariable:
            return self.value

    dates = pd.date_range("2026-03-01", periods=4)
    train = xr.Dataset(
        {"y": ("date", [1.0, 2.0, 3.0, 4.0])},
        coords={"date": dates, "signal": ("date", [1.0, 2.0, 3.0, 4.0])},
    )
    mean = Reading() + Double("raw_signal", "doubled") + Parameter("bias")
    model = SCM(Equation(observed="y", mu=mean))
    model.fit(train, **SAMPLE_KWARGS)
    raw = train.reset_coords("signal")[["signal"]] * 10
    plan = Scenario(
        raw.isel(date=slice(2, None)), history=raw.isel(date=slice(2)), vary=()
    )
    scores = model.compile(
        {
            "fitted": Ref("raw_signal"),
            "fresh": Fresh(),
            "double": Double("raw_signal", "direct"),
        },
        plan,
    ).evaluate()
    np.testing.assert_array_equal(scores.fitted, [30.0, 40.0])
    xr.testing.assert_equal(scores.fresh, scores.fitted)
    np.testing.assert_array_equal(scores.double, [60.0, 80.0])
    # No raw_signal root: the fitted coordinate is needed two registrations back.
    nested = model.compile(Double("doubled", "nested"), plan).evaluate()
    np.testing.assert_array_equal(nested.term, [120.0, 160.0])


def test_typed_flags_survive_implicit_history_and_explicit_windows() -> None:
    class Flag(GraphTerm):
        bits = Data("bits")
        data_vars = ("scale",)

        def dependencies(self) -> tuple[Data, ...]:
            return (self.bits,)

        def _build(self, context: BuildContext) -> XTensorVariable:
            ds = context.ds
            value = context.build(ds.bits & 1 if "bits" in ds.coords else 2 * ds.bits)
            pmd.Deterministic("twice", 2 * ds.scale.item() * value)
            return value.astype("float64")

    dates = pd.date_range("2026-03-01", periods=6)
    inputs = xr.Dataset(
        {"driver": ("date", [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]), "scale": 1.0},
        coords={"date": dates, "bits": ("date", [6, 3, 3, 1, 4, 5])},
    )
    lag = Data("driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": 0.5}
    )
    flag = Flag()
    filtered = flag >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": 0.5}, prefix="bits"
    )
    published = MediaTransform(
        Ref("twice"),
        GeometricAdstock(
            l_max=2, normalize=False, priors={"alpha": 0.5}, prefix="reported"
        ),
    )
    model = SCM(
        Equation(
            observed="y",
            mu=(lag + flag).named("reading")
            + filtered.named("filtered")
            + published.named("via_ref"),
        )
    )
    model.fit(
        inputs.isel(date=slice(3)).assign(y=("date", [0.0, 3.0, 5.0])), **SAMPLE_KWARGS
    )
    plan = inputs.isel(date=slice(3, 5))
    scenario = Scenario(
        plan,
        history=inputs.isel(date=slice(2, 3)),
        continuation=inputs.isel(date=slice(5, None)),
    )
    # The published calculation uses a static value with no tensor edge.
    with pytest.raises(ValueError, match=r"Static inputs.*scale.*history"):
        model.validate_prediction(plan.assign(scale=2.0), var_names="via_ref")
    # Only the two lagged flags depend on the role of the *fitted* flag.
    relabeled = plan.reset_coords("bits")
    for output, values in (("filtered", [1.5, 0.5]), ("via_ref", [3.0, 1.0])):
        with pytest.raises(ValueError, match=r"Input roles.*bits.*history"):
            model.validate_prediction(relabeled, var_names=output)
        warm = model.sample_posterior_predictive(
            plan, var_names=output, **PREDICT_KWARGS
        )[output]
        np.testing.assert_array_equal(warm, np.broadcast_to(values, warm.shape))
    cold = Scenario(plan, continuation=inputs.isel(date=slice(5, None)))
    for data, expected in (
        (plan, [9.0, 11.0]),
        (relabeled, [10.0, 19.0]),
        (scenario, [9.0, 11.0, 15.0]),
        (cold, [7.0, 11.0, 15.0]),
    ):
        draws = model.sample_posterior_predictive(
            data, var_names="reading", **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(
            draws.reading, np.broadcast_to(expected, draws.reading.shape)
        )


@pytest.mark.parametrize("registered", [False, True], ids=["data_vars", "Data"])
def test_fixed_latent_preserves_native_input_roles(registered: bool) -> None:
    class Level(GraphTerm):
        signal = Data("signal")
        data_vars = () if registered else ("signal",)

        def dependencies(self) -> tuple[Data, ...]:
            return (self.signal,) if registered else ()

        def _build(self, context: BuildContext) -> XTensorVariable:
            value = (
                context.data("signal")
                if registered
                else context.build(context.ds.signal.item())
            )
            return value + int("signal" in context.ds.coords)

    level = Equation(name="level", mu=Level(), likelihood=Prior("Normal", sigma=1))
    model = SCM(Equation(observed="y", mu=level))
    train = xr.Dataset({"signal": 1.0, "y": 2.0})
    model.fit(train, **SAMPLE_KWARGS)
    model.validate_prediction(train, var_names="level")
    plan = Scenario(xr.Dataset(coords={"signal": 1.0}))
    with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'signal'"):
        model.validate_prediction(plan, var_names="level")


def test_prediction_restores_active_lookup_index_after_alignment() -> None:
    class Lookup(GraphTerm):
        signal = Data("signal")
        weight = Data("weight")
        position = Data("position")

        def dependencies(self) -> tuple[Data, ...]:
            return self.signal, self.weight, self.position

        def _build(self, context: BuildContext) -> XTensorVariable:
            ds = context.ds
            chosen = ds.sel(signal=5)
            offset = ds.weight.isel(station=ds.position.item())
            return pmd.as_xtensor(chosen.weight * (chosen.signal & 1) + 2 * offset)

    train = xr.Dataset(
        {"weight": ("station", [1.0, 3.0]), "y": 2.0},
        coords={
            "station": ["east", "west"],
            "signal": ("station", [5, 8]),
            "position": 1,
        },
    ).set_xindex("signal")
    model = SCM(
        Equation(observed="y", mu=Lookup().named("reading") + Parameter("bias"))
    )
    model.fit(train, **SAMPLE_KWARGS)
    template = model.prediction_template(var_names="reading")
    assert set(template.data_vars) == {"weight"}
    assert "signal" in template.xindexes and template.signal.isnull().all()
    assert "position" in template.coords and template.position.isnull()
    template.coords["position"] = 1
    assert template.position.dtype == train.position.dtype
    plan = xr.Dataset(
        {"weight": ("station", [20.0, 60.0])},
        coords={
            "station": ["west", "east"],
            "signal": ("station", [5, 9]),
            "position": 0,
        },
    ).set_xindex("signal")
    result = model.sample_posterior_predictive(
        plan, var_names="reading", **PREDICT_KWARGS
    )
    # The signal selects west, while position zero selects east after alignment.
    np.testing.assert_array_equal(result.reading, 20.0 + 2 * 60.0)
    assert plan.sel(signal=5).station.item() == "west"


@pytest.mark.parametrize("auxiliary", [False, True])
def test_prediction_preserves_supplied_coordinate_roles(auxiliary: bool) -> None:
    class Reading(ModelTerm):
        data_vars = ("signal",)

        def __init__(self, name: str = "adjusted") -> None:
            self.name = name

        def register_data(self, ds: xr.Dataset) -> None:
            factor = ds.signal.attrs.get("factor", 2 if "signal" in ds.coords else 1)
            self.value = pmd.Data(self.name, factor * ds.signal)

        def create_variable(self) -> XTensorVariable:
            return self.value

    level = Equation(name="level", mu=Reading(), likelihood=Prior("Normal", sigma=1))
    model = SCM(Equation(observed="y", mu=level + Parameter("bias")))
    train = xr.Dataset({"signal": 1.0, "y": 1.0})
    future = xr.Dataset({"signal": 7.0})
    if auxiliary:
        future = future.set_coords("signal")
    else:
        train = train.set_coords("signal")
    model.fit(train, **SAMPLE_KWARGS)
    result = model.sample_posterior_predictive(
        future, var_names="adjusted", **PREDICT_KWARGS
    )
    expected = 14.0 if auxiliary else 7.0
    np.testing.assert_array_equal(result.adjusted, expected)
    scores = model.compile(
        {"fitted": Ref("adjusted"), "fresh": Reading("new")}, future, vary=()
    ).evaluate()
    assert scores.fresh.item() == expected
    assert scores.fitted.item() == (7.0 if auxiliary else 14.0)
    template = model.prediction_template(var_names="level")
    assert template.signal.isnull()
    assert ("signal" in template.coords) == ("signal" in train.coords)
    template["signal"] = 1.0
    model.validate_prediction(template, var_names="level")
    changed = xr.Dataset({"signal": 1.0})
    if auxiliary:
        changed = changed.set_coords("signal")
    with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'signal'"):
        model.validate_prediction(Scenario(changed), var_names="level")
    calibrated = train.copy(deep=True)
    calibrated.signal.attrs["factor"] = 3
    with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'adjusted'"):
        model.validate_prediction(calibrated, var_names="level")


def test_fixed_latent_refuses_a_retyped_registration_with_equal_values() -> None:
    class Reading(ModelTerm):
        data_vars = ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.offset = int("signal" in ds.coords)
            self.value = pmd.Data(
                "meter", ds.signal.astype(ds.signal.attrs.get("unit_dtype", "int32"))
            )

        def create_variable(self) -> XTensorVariable:
            return self.value + self.offset + int(self.value.dtype == "int32")

    level = Equation(name="level", mu=Reading(), likelihood=Prior("Normal", sigma=1))
    model = SCM(Equation(observed="y", mu=level))
    train = xr.Dataset({"signal": 1.0, "y": 2.0})
    model.fit(train, **SAMPLE_KWARGS)
    model.validate_prediction(train, var_names="level")
    with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'signal'"):
        model.validate_prediction(
            Scenario(train.set_coords("signal")), var_names="level"
        )
    retyped = train.copy(deep=True)
    retyped.signal.attrs["unit_dtype"] = "float64"
    with pytest.raises(ValueError, match=r"latent equation 'level'.*input 'meter'"):
        model.validate_prediction(retyped, var_names="level")


def test_typed_fixed_registration_preserves_the_eager_cast() -> None:
    class IntegerReading(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            pmd.Data("x", ds.x)
            pmd.Data("copy_x", ds.x)
            self.value = pmd.Data("reading", ds.x.astype("int32"))

        def create_variable(self) -> XTensorVariable:
            return self.value

    model = SCM(Equation(observed="y", mu=IntegerReading() + Parameter("bias")))
    model.fit(xr.Dataset({"x": 1.75, "y": 1.0}), **SAMPLE_KWARGS)
    future = xr.Dataset({"x": 3.75})
    result = model.sample_posterior_predictive(
        future, var_names="reading", **PREDICT_KWARGS
    )
    score = model.compile(Ref("reading"), future, vary=()).evaluate().term
    assert score.dtype == np.dtype("int32")
    assert score.item() == 3
    fresh = model.compile(IntegerReading(), future, vary=()).evaluate().term
    xr.testing.assert_identical(fresh, score)
    assert fresh.dtype == score.dtype
    np.testing.assert_array_equal(result.reading, 3)
    with pytest.raises(ValueError, match=r"reading.*raw alias"):
        model.compile(Ref("reading"), future)
    aliases = model.compile({"first": Ref("x"), "second": Ref("copy_x")}, future)
    updated = aliases.evaluate(xr.Dataset({"x": 7.25}))
    assert updated.first.item() == updated.second.item() == 7.25


def test_registered_aliases_of_a_held_observation_stay_fixed() -> None:
    class Reports(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("measured",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.first = pmd.Data("first", ds.measured)
            self.second = pmd.Data("second", 2 * ds.measured)

        def create_variable(self) -> XTensorVariable:
            return self.first + self.second

    model = SCM(
        Equation(name="meter", observed="measured", mu=Parameter("bias")),
        Equation(observed="y", mu=Reports()),
    )
    model.fit(xr.Dataset({"measured": 2.0, "y": 6.0}), **SAMPLE_KWARGS)
    data = xr.Dataset({"measured": 5.0})
    plan = Scenario(data, condition_on=["meter"])
    score = model.compile(Ref("first") + Ref("second"), plan).evaluate()
    np.testing.assert_array_equal(score.term, 15.0)
    # A new term has no fitted registrations. Its second input still
    # carries the factor of two, rather than another copy of the raw plan.
    assert model.compile(Reports(), data, vary=()).evaluate().term.item() == 15.0
    with pytest.raises(ValueError, match=r"second.*raw alias"):
        model.compile(Reports(), data)


def test_named_registration_cannot_hide_a_second_varying_column() -> None:
    class Convert(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("amount", "rate")

        def register_data(self, ds: xr.Dataset) -> None:
            self.amount = pmd.Data("amount", ds.amount * ds.rate)

        def create_variable(self) -> XTensorVariable:
            return self.amount

    model = SCM(Equation(observed="y", mu=Convert() + Parameter("bias")))
    data = xr.Dataset({"amount": 5.0, "rate": 1.0})
    model.fit(data.assign(y=5.0), **SAMPLE_KWARGS)
    for vary in (None, ["rate"]):
        with pytest.raises(ValueError, match=r"amount.*raw alias"):
            model.compile(Ref("amount"), data, vary=vary)
    score = model.compile(
        Ref("amount"), data.assign(amount=7.0, rate=2.5), vary=()
    ).evaluate()
    np.testing.assert_array_equal(score.term, 17.5)


def test_eager_and_direct_scores_use_the_same_float_input_for_integer_coordinates() -> (
    None
):
    class Capture(ModelTerm):
        source = Ref("square")

        def register_data(self, ds: xr.Dataset) -> None:
            value = build_param(self.source).values.eval()
            self.copy = pmd.Data("captured", xr.DataArray(value))

        def create_variable(self) -> XTensorVariable:
            return self.copy

    square = (Data("x") * Data("x")).named("square")
    model = SCM(Equation(observed="y", mu=square + Parameter("bias")))
    model.fit(xr.Dataset({"y": 4.0, "x": 2.0}), **SAMPLE_KWARGS)
    plan = xr.Dataset(coords={"x": np.int64(2**32)})
    scores = model.compile(
        {"direct": Ref("square"), "eager": Capture()}, plan, vary=()
    ).evaluate()
    assert scores.direct.item() == scores.eager.item() == 2**64
    assert plan.x.dtype == np.dtype("int64")


def test_eager_deterministic_registration_reads_the_current_input() -> None:
    class Scale(ModelTerm):
        raw = Data("x")
        data_vars = ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.x = build_param(self.raw)

        def create_variable(self) -> XTensorVariable:
            return 2 * self.x

    class Capture(ModelTerm):
        source = Ref("scaled")

        def register_data(self, ds: xr.Dataset) -> None:
            value = build_param(self.source).values.eval()
            self.copy = pmd.Data("captured", xr.DataArray(value))

        def create_variable(self) -> XTensorVariable:
            return self.copy

    class DualUseCapture(Capture):
        def register_data(self, ds: xr.Dataset) -> None:
            value = build_param(self.source).values.eval()
            self.copy = pmd.Data("copy", xr.DataArray(value))

        def create_variable(self) -> XTensorVariable:
            return self.copy + build_param(self.source)

    class Fixed(Capture):
        def register_data(self, ds: xr.Dataset) -> None:
            self.operand = build_param(self.source)
            self.fixed = pmd.Data("fixed", xr.DataArray(3.0))

        def create_variable(self) -> XTensorVariable:
            return self.fixed + self.operand

    model = SCM(
        Equation(
            observed="y",
            mu=Scale().named("scaled")
            + Capture()
            + DualUseCapture().named("both")
            + Fixed(),
        )
    )
    model.fit(xr.Dataset({"x": 2.0, "y": 23.0}), **SAMPLE_KWARGS)
    assert not model.prediction_template(var_names="fixed").variables
    model.validate_prediction(xr.Dataset(), var_names="fixed")
    assert (
        model.compile(Ref("fixed"), xr.Dataset(), vary=()).evaluate().term.item() == 3.0
    )
    future = xr.Dataset({"x": 7.0})
    assert set(model.prediction_template(var_names="copy").data_vars) == {"x"}
    for name in ("scaled", "captured", "copy"):
        forecast = model.sample_posterior_predictive(
            future, var_names=name, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(forecast[name], 14.0)
    scores = model.compile(
        {"fitted": Ref("captured"), "fresh": Capture()}, future, vary=()
    ).evaluate()
    assert scores.fitted.item() == scores.fresh.item() == 14.0
    assert model.compile(Ref("copy"), future, vary=()).evaluate().term.item() == 14.0
    both = model.compile(
        {"fitted": Ref("both"), "fresh": DualUseCapture()}, future, vary=()
    ).evaluate()
    assert both.fitted.item() == both.fresh.item() == 28.0
    for term in (Capture(), Ref("captured")):
        with pytest.raises(ValueError, match=r"captured.*raw alias"):
            model.compile(term, future, vary=["x"])


@pytest.mark.parametrize(
    "source", [None, Data("x"), Ref("scaled")], ids=["constant", "raw", "deterministic"]
)
def test_eager_registration_does_not_depend_on_a_separate_symbolic_lag(
    source: Data | Ref | None,
) -> None:
    class Previous(ModelTerm):
        driver = Data("driver")
        required_history = 1

        def create_variable(self) -> XTensorVariable:
            x = build_param(self.driver)
            return pmd.concat(
                [0 * x.isel(date=slice(1)), x.isel(date=slice(-1))], dim="date"
            )

    class Capture(ModelTerm):
        temporal = Ref("lagged")

        def __init__(self) -> None:
            self.source = source

        def register_data(self, ds: xr.Dataset) -> None:
            self.lag = build_param(self.temporal)
            if source is None:
                value = 3.0
            elif isinstance(source, Data):
                value = 2 * build_param(self.source).get_value()
            else:
                value = build_param(self.source).values.eval()
            self.saved = pmd.Data("captured", xr.DataArray(value))

        def create_variable(self) -> XTensorVariable:
            return self.saved + self.lag

    model = SCM(
        Equation(
            observed="y",
            mu=(2 * Data("x")).named("scaled") + Previous().named("lagged") + Capture(),
        )
    )
    train = xr.Dataset(
        {
            "x": 2.0,
            "driver": ("date", [1.0, 2.0, 3.0]),
            "y": ("date", [8.0, 10.0, 12.0]),
        },
        coords={"date": pd.date_range("2026-03-01", periods=3)},
    )
    model.fit(train, **SAMPLE_KWARGS)
    future = xr.Dataset() if source is None else xr.Dataset({"x": 7.0})
    expected = 3.0 if source is None else 14.0
    assert set(model.prediction_template(var_names="captured").data_vars) == set(
        future.data_vars
    )
    score = model.compile(Ref("captured"), future, vary=()).evaluate().term
    assert score.item() == expected
    forecast = model.sample_posterior_predictive(
        future, var_names="captured", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(forecast.captured, expected)


@pytest.mark.parametrize("source", ["direct", "shared", "registered", "equation"])
def test_raw_read_after_a_retained_reference_created_the_input(source: str) -> None:
    class Calibration(ModelTerm):
        data_vars = ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("calibrated", 3 * ds.x)

        def create_variable(self) -> XTensorVariable:
            return self.value

    registered = source in ("registered", "equation")
    x = Calibration() if registered else Data("x")
    input_name = "calibrated" if registered else "x"
    shared = Ref(input_name)

    class Capture(ModelTerm):
        report = Ref("report")
        raw = x if source == "direct" else shared

        def register_data(self, ds: xr.Dataset) -> None:
            factor = 1 if input_name in pm.modelcontext(None) else 2
            self.operand = build_param(self.report)
            value = build_param(self.raw).get_value()
            self.copy = pmd.Data("copy", xr.DataArray(factor * value))

        def create_variable(self) -> XTensorVariable:
            return self.operand + self.copy

    train = xr.Dataset({"x": 2.0, "y": 8.0})
    if source == "equation":
        model = SCM(
            Equation(observed="y", mu=Capture()), Equation(observed="report", mu=x)
        )
        train["report"] = 6.0
    else:
        report = (x + shared) if source == "shared" else x
        model = SCM(Equation(observed="y", mu=Capture() + report.named("report")))
    model.fit(train, **SAMPLE_KWARGS)
    assert set(model.prediction_template(var_names="copy").data_vars) == {"x"}
    plan = Scenario(xr.Dataset({"x": 7.0}), vary=())
    expected = 42.0 if registered else 14.0
    for names in (["copy"], [input_name, "copy"], ["copy", input_name]):
        forecast = model.sample_posterior_predictive(
            plan, var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(forecast["copy"], expected)
        if len(names) == 1:
            assert model.compile(Ref("copy"), plan).evaluate().term.item() == expected
        else:
            scores = model.compile({name: Ref(name) for name in names}, plan).evaluate()
            assert scores["copy"].item() == expected
            assert scores[input_name].item() == expected / 2


def test_nested_registration_resolves_dependencies_at_the_point_of_use() -> None:
    class Child(ModelTerm):
        gain = Ref("gain")
        data_vars = ("input",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.scale = build_param(self.gain)
            self.raw = pmd.Data("raw", ds["input"])

        def create_variable(self) -> XTensorVariable:
            return self.raw * self.scale

    class Parent(ModelTerm):
        child = Child()

        def create_variable(self) -> XTensorVariable:
            pmd.Normal("gain")
            return build_param(self.child)

    class Capture(ModelTerm):
        source = Ref("scaled")

        def register_data(self, ds: xr.Dataset) -> None:
            value = build_param(self.source).values.eval()
            pmd.Data("inner", xr.DataArray(value))

    class Container(ModelTerm):
        child = Capture()

        def register_data(self, ds: xr.Dataset) -> None:
            self.child.register_data(ds)
            self.value = pmd.Data("outer", xr.DataArray(1.0))

        def create_variable(self) -> XTensorVariable:
            return self.value

    model = SCM(
        Equation(
            observed="y",
            mu=(2 * Data("x")).named("scaled")
            + Parent().named("estimate")
            + Container(),
        )
    )
    fit = model.fit(xr.Dataset({"x": 2.0, "input": 1.0, "y": 5.0}), **SAMPLE_KWARGS)
    assert set(model.prediction_template(var_names="outer").data_vars) == {"x"}
    model.validate_prediction(Scenario(xr.Dataset({"x": 7.0})), var_names="outer")
    result = model.sample_posterior_predictive(
        xr.Dataset({"input": 5.0}), var_names="estimate", **PREDICT_KWARGS
    )
    xr.testing.assert_allclose(result.estimate, 5 * fit.posterior.gain)


def test_registered_deterministic_stops_at_the_supplied_equation() -> None:
    class Capture(ModelTerm):
        def __init__(self, source: str) -> None:
            self.source = Ref(source)
            self.name = f"captured_{source}"

        def register_data(self, ds: xr.Dataset) -> None:
            value = build_param(self.source).values.eval()
            self.copy = pmd.Data(self.name, xr.DataArray(value))

        def create_variable(self) -> XTensorVariable:
            return self.copy

    class Implicit(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            return 2 * pm.modelcontext(None)["captured_meter"]

    model = SCM(
        Equation(observed="meter", mu=Data("driver")),
        Equation(
            observed="y",
            mu=(Ref("meter") + 1).named("adjusted")
            + Capture("adjusted").named("report")
            + Capture("meter")
            + Implicit().named("doubled"),
        ),
    )
    model.fit(xr.Dataset({"driver": 2.0, "meter": 3.0, "y": 8.0}), **SAMPLE_KWARGS)
    for plan in (
        Scenario(xr.Dataset({"meter": 7.0}), condition_on=["meter"], vary=()),
        Scenario(xr.Dataset(), interventions={"meter": 7.0}, vary=()),
    ):
        forecast = model.sample_posterior_predictive(
            plan, var_names="report", **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(forecast.report, 8.0)
        assert model.compile(Ref("report"), plan).evaluate().term.item() == 8.0
        direct = model.sample_posterior_predictive(
            plan, var_names="captured_meter", **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(direct.captured_meter, 7.0)
        assert model.compile(Ref("captured_meter"), plan).evaluate().term.item() == 7.0
        implicit = model.sample_posterior_predictive(
            plan, var_names="doubled", **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(implicit.doubled, 14.0)
    for name in ("report", "captured_meter"):
        with pytest.raises(ValueError, match="stochastic Equation"):
            model.compile(Ref(name), xr.Dataset({"driver": 2.0}), vary=())


def test_registration_resolves_raw_references_posterior_and_assignments() -> None:
    class Calibration(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            return pmd.Normal("gain")

    class Report(ModelTerm):
        meter = Ref("meter")

        def __init__(self) -> None:
            self.source = Ref("x")
            self.gain = Ref("gain")

        def register_data(self, ds: xr.Dataset) -> None:
            raw = build_param(self.source).get_value()
            self.doubled = pmd.Data("doubled", xr.DataArray(2 * raw))
            self.scale = build_param(self.gain)
            self.level = build_param(self.meter)

        def create_variable(self) -> XTensorVariable:
            return self.doubled * self.scale + self.level

    model = SCM(
        Equation(observed="meter", mu=Data("driver") + Calibration()),
        Equation(observed="y", mu=Report().named("reading") + Data("x")),
    )
    fit = model.fit(
        xr.Dataset({"x": 2.0, "driver": 1.0, "meter": 3.0, "y": 7.0}),
        **SAMPLE_KWARGS,
    )
    future = xr.Dataset({"x": 7.0})
    plan = Scenario(future, interventions={"meter": 11.0}, vary=())
    predicted = model.sample_posterior_predictive(
        plan, var_names="reading", **PREDICT_KWARGS
    )
    expected = 14 * fit.posterior.gain + 11
    xr.testing.assert_allclose(predicted.reading, expected)
    scores = model.compile(
        {"fresh": Report(), "fitted": Ref("reading")}, plan
    ).evaluate()
    xr.testing.assert_allclose(scores.fresh, expected.stack(sample=("chain", "draw")))
    xr.testing.assert_equal(scores.fresh, scores.fitted)
    # Selecting just the container still invokes the callback but needs
    # neither the upstream mechanism nor its posterior.
    assert set(model.prediction_template(var_names="doubled").data_vars) == {"x"}
    alias = model.sample_posterior_predictive(
        plan, var_names="doubled", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(alias.doubled, 14.0)
    assert model.compile(Ref("doubled"), plan).evaluate().term.item() == 14.0
    with pytest.raises(ValueError, match=r"doubled.*raw alias"):
        model.compile(Report(), Scenario(future, interventions={"meter": 11.0}))


def test_eager_lookup_replays_even_without_a_retained_symbolic_reference() -> None:
    class Source(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("amount", "rate")

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("scaled", ds.amount * ds.rate)

        def create_variable(self) -> XTensorVariable:
            return self.value

    fee = Data("fee")

    class Consumer(Source):
        def __init__(self) -> None:
            self.fee = fee
            self.tax = Data("tax")

        def register_data(self, ds: xr.Dataset) -> None:
            scaled = pm.modelcontext(None).named_vars["scaled"].get_value()
            adjustment = build_param(self.fee).get_value()
            # This input is created here, unlike the already shared fee.
            multiplier = 2 if "tax" in pm.modelcontext(None) else 1
            tax = build_param(self.tax).get_value()
            self.value = pmd.Data(
                "converted", xr.DataArray(scaled + adjustment + multiplier * tax)
            )

        def create_variable(self) -> XTensorVariable:
            model = pm.modelcontext(None)
            return self.value * (model["gain"] if "gain" in model else 2)

    class WithInput(ModelTerm):
        def __init__(self) -> None:
            self.gain = Data("gain")

        def create_variable(self) -> XTensorVariable:
            model = pm.modelcontext(None)
            initial = model.named_vars.get("gain", 1.0)
            gain = build_param(self.gain)
            return initial + gain + model["gain"]

    model = SCM(
        Equation(observed="a", mu=fee + Source() + Parameter("bias")),
        Equation(observed="b", mu=Consumer().named("measurement")),
        Equation(observed="c", mu=WithInput().named("own_input")),
    )
    model.fit(
        xr.Dataset(
            {
                "amount": 2.0,
                "rate": 2.0,
                "fee": 0.5,
                "tax": 0.25,
                "a": 4.0,
                "b": 10.0,
                "gain": 4.0,
                "c": 4.0,
            }
        ),
        **SAMPLE_KWARGS,
    )
    assert set(model.prediction_template(var_names="converted").data_vars) == {
        "fee",
        "tax",
        "amount",
        "rate",
    }
    future = xr.Dataset(
        {"amount": 5.0, "rate": 3.0, "gain": 7.0, "fee": 1.0, "tax": 2.0}
    )
    assert set(model.prediction_template(var_names="tax").data_vars) == {"tax"}
    tax = model.compile(Ref("tax"), future[["tax"]])
    assert tax.evaluate(xr.Dataset({"tax": 3.5})).term.item() == 3.5
    assert model.compile(Ref("converted"), future, vary=()).evaluate().term.item() == 18
    for names in (["converted"], ["scaled", "converted"], ["converted", "scaled"]):
        result = model.sample_posterior_predictive(
            Scenario(future), var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result.converted, 18.0)
    # Registration of an unrelated later input must not change the fitted
    # expression, whichever output is requested first.
    assert (
        model.compile(Ref("measurement"), future, vary=()).evaluate().term.item() == 36
    )
    for names in (
        ["measurement"],
        ["gain", "measurement"],
        ["measurement", "gain"],
        ["tax", "measurement"],
        ["measurement", "tax"],
    ):
        result = model.sample_posterior_predictive(
            future, var_names=names, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result.measurement, 36.0)
        if "gain" in names:
            np.testing.assert_array_equal(result.gain, 7.0)
    result = model.sample_posterior_predictive(
        future, var_names=["own_input", "measurement"], **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result.own_input, 15.0)
    np.testing.assert_array_equal(result.measurement, 36.0)


def test_dot_replays_the_fitted_sharing_of_a_custom_container() -> None:
    class Calibrated(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("x", 2 * ds.x)

        def create_variable(self) -> XTensorVariable:
            return self.value

    model = SCM(
        Equation(observed="a", mu=Calibrated()),
        Equation(observed="b", mu=Data("x") + 1),
        Equation(
            observed="score",
            mu=Dot(
                var_name="x", name="weights", prior=Prior("Normal", dims="feature")
            ).named("projection"),
        ),
    )
    train = xr.Dataset(
        {
            "x": ("feature", [1.0, 3.0]),
            "a": ("feature", [2.0, 6.0]),
            "b": ("feature", [3.0, 7.0]),
            "score": 4.0,
        },
        coords={"feature": ["width", "height"]},
    )
    fit = model.fit(train, **SAMPLE_KWARGS)
    future = xr.Dataset(
        {"x": ("feature", [7.0, 2.0])}, coords={"feature": ["height", "width"]}
    )
    expected = (fit.posterior.weights * (2 * future.x)).sum("feature")
    for names in (["projection"], ["projection", "x"], ["x", "projection"]):
        result = model.sample_posterior_predictive(
            future, var_names=names, **PREDICT_KWARGS
        )
        xr.testing.assert_allclose(result.projection, expected)


def test_nested_registration_replays_its_enclosing_source_first() -> None:
    class Converted(ModelTerm):
        def __init__(self) -> None:
            self.adjustment = Data("adjustment")
            self.source = Ref("source")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("rate",)

        def register_data(self, ds: xr.Dataset) -> None:
            source = build_param(self.source)
            self.value = pmd.Data("converted", ds.rate * source.get_value())

        def create_variable(self) -> XTensorVariable:
            return self.value + build_param(self.adjustment)

    class Source(ModelTerm):
        def __init__(self) -> None:
            self.child = Converted()

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("amount",)

        def register_data(self, ds: xr.Dataset) -> None:
            pmd.Data("source", ds.amount * 2)
            self.child.register_data(ds)

        def create_variable(self) -> XTensorVariable:
            return build_param(self.child)

    model = SCM(Equation(observed="y", mu=Source() + Parameter("bias")))
    model.fit(
        xr.Dataset({"amount": 2.0, "rate": 2.0, "adjustment": 4.0, "y": 12.0}),
        **SAMPLE_KWARGS,
    )
    for names in (
        ["source"],
        ["converted"],
        ["source", "converted"],
        ["converted", "source"],
    ):
        template = model.prediction_template(var_names=names)
        assert set(template.data_vars) == {"amount", "rate"}
        future = template.assign(amount=5.0, rate=3.0)
        for plan in (future, Scenario(future)):
            result = model.sample_posterior_predictive(
                plan, var_names=names, **PREDICT_KWARGS
            )
            for name in names:
                np.testing.assert_array_equal(
                    result[name], 10.0 if name == "source" else 30.0
                )


def test_nested_registration_enters_parent_before_child_publication() -> None:
    class Inner(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("inner", ds.signal)

        def create_variable(self) -> XTensorVariable:
            return self.value

    class Outer(ModelTerm):
        def __init__(self) -> None:
            self.inner = Inner()

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("factor", "signal")

        def register_data(self, ds: xr.Dataset) -> None:
            factor = 1 if "inner" in pm.modelcontext(None) else ds.factor
            self.inner.register_data(ds)
            self.value = pmd.Data("outer", factor * ds.signal)

        def create_variable(self) -> XTensorVariable:
            return self.value + build_param(self.inner)

    model = SCM(Equation(observed="y", mu=Outer() + Parameter("bias")))
    rows = xr.Dataset(
        {"signal": ("date", [2.0, 3.0, 4.0, 5.0, 6.0]), "factor": 2.0},
        coords={"date": pd.date_range("2026-03-01", periods=5)},
    )
    train = rows.isel(date=slice(3))
    model.fit(train.assign(y=3 * train.signal), **SAMPLE_KWARGS)
    future = rows.isel(date=slice(3, None))
    for names in (["inner"], ["outer"], ["inner", "outer"], ["outer", "inner"]):
        fields = ["signal", "factor"] if "outer" in names else ["signal"]
        plan = Scenario(future[fields], history=train[fields].isel(date=[-1]), vary=())
        predicted = model.sample_posterior_predictive(
            plan, var_names=names, **PREDICT_KWARGS
        )
        scores = model.compile({name: Ref(name) for name in names}, plan).evaluate()
        for name in names:
            expected = future.signal * (2 if name == "outer" else 1)
            xr.testing.assert_equal(scores[name], expected)
            xr.testing.assert_equal(
                predicted[name], expected.broadcast_like(predicted[name])
            )


def test_lag_preserves_calibration_of_an_eagerly_registered_signal() -> None:
    class Calibration(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("scale",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.gain = pmd.Data("gain", ds.scale * 2)

        def create_variable(self) -> XTensorVariable:
            return self.gain

    class Measured(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("signal",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.gain = pm.modelcontext(None)["gain"]
            factor = 2 if "signal" in ds.coords else 1
            self.x = pmd.Data("calibrated", factor * ds.signal * self.gain.get_value())

        def create_variable(self) -> XTensorVariable:
            return self.x

    class Previous(ModelTerm):
        required_history = 1

        def __init__(self) -> None:
            self.signal = Measured()

        def create_variable(self) -> XTensorVariable:
            x = build_param(self.signal)
            return pmd.concat(
                [x.isel(date=slice(1)) * 0, x.isel(date=slice(-1))], dim="date"
            )

    model = SCM(
        Equation(observed="baseline", mu=Calibration() + Parameter("bias")),
        Equation(observed="y", mu=Previous().named("previous")),
    )
    dates = pd.date_range("2026-03-01", periods=6)
    train = xr.Dataset(
        {
            "scale": 1.0,
            "signal": ("date", [2.0, 3.0, 7.0, 9.0]),
            "baseline": 2.0,
            "y": ("date", [0.0, 4.0, 6.0, 14.0]),
        },
        coords={"date": dates[:4]},
    )
    model.fit(train, **SAMPLE_KWARGS)
    future = xr.Dataset(
        {"scale": 3.0, "signal": ("date", [5.0, 12.0])}, coords={"date": dates[4:]}
    )
    with pytest.raises(ValueError, match=r"Static inputs.*scale"):
        model.validate_prediction(future, var_names="previous")
    relabeled = future.assign(scale=1.0).set_coords("signal")
    with pytest.raises(ValueError, match=r"Input roles.*signal.*history"):
        model.validate_prediction(relabeled, var_names="previous")
    cold = model.sample_posterior_predictive(
        relabeled,
        var_names="previous",
        include_last_observations=False,
        **PREDICT_KWARGS,
    )
    np.testing.assert_array_equal(
        cold.previous, np.broadcast_to([0.0, 20.0], cold.previous.shape)
    )
    for use_history, scale, expected in (
        (True, 1.0, [18.0, 10.0]),
        (False, 3.0, [0.0, 30.0]),
    ):
        result = model.sample_posterior_predictive(
            future.assign(scale=scale),
            var_names="previous",
            include_last_observations=use_history,
            **PREDICT_KWARGS,
        )
        np.testing.assert_array_equal(
            result.previous, np.broadcast_to(expected, result.previous.shape)
        )
        history = train[["signal"]].isel(date=[-1]) if use_history else None
        plan = Scenario(future.assign(scale=scale), history=history, vary=())
        score = model.compile(Ref("previous"), plan).evaluate()
        np.testing.assert_array_equal(score.term, expected)
    with pytest.raises(ValueError, match=r"calibrated.*raw alias"):
        model.compile(Ref("previous"), future, vary=["scale"])


@pytest.mark.parametrize("as_term", [False, True], ids=["data_vars", "Data"])
def test_implicit_history_protects_inputs_of_a_published_callback_series(
    as_term: bool,
) -> None:
    class Calibration(ModelTerm):
        required_history = 1
        data_vars = () if as_term else ("flag",)
        flag_input = Data("flag") if as_term else None
        source = Data("driver")

        def register_data(self, ds: xr.Dataset) -> None:
            self.flag = pmd.Data("registered", ds.flag)
            self.scale = 2 if "flag" in ds.coords else 1

        def create_variable(self) -> XTensorVariable:
            series = self.scale * build_param(self.source)
            pmd.Deterministic("scaled", series)
            previous = pmd.concat(
                [0 * series.isel(date=slice(1)), series.isel(date=slice(-1))],
                dim="date",
            )
            pmd.Deterministic("previous", previous)
            return self.flag

    lag = MediaTransform(
        Ref("scaled"), GeometricAdstock(l_max=2, normalize=False, priors={"alpha": 0.5})
    )
    model = SCM(Equation(observed="y", mu=Calibration() + lag.named("lagged")))
    data = xr.Dataset(
        {"driver": ("date", [1.0, 2.0, 3.0, 4.0])},
        coords={
            "date": pd.date_range("2026-03-01", periods=4),
            "flag": ("date", [1.0, 0.0, 1.0, 0.0]),
        },
    )
    model.fit(
        data.isel(date=slice(3)).assign(y=("date", [3.0, 5.0, 9.0])), **SAMPLE_KWARGS
    )
    future = data.isel(date=slice(3, None))
    # Check both a lag applied by a separate term and one published by
    # the callback itself. Neither calculation reads the flag tensor.
    for name, expected in (("lagged", 11.0), ("previous", 6.0)):
        result = model.sample_posterior_predictive(
            future, var_names=name, **PREDICT_KWARGS
        )
        np.testing.assert_array_equal(result[name], expected)
        with pytest.raises(ValueError, match=r"Input roles.*flag.*history"):
            model.validate_prediction(future.reset_coords("flag"), var_names=name)


def test_scoring_replays_registered_lag_without_erasing_its_calibration() -> None:
    class CalibratedLag(ModelTerm):
        required_history = 1

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.signal = pmd.Data("calibrated", 2 * ds.x)

        def create_variable(self) -> XTensorVariable:
            x = self.signal
            previous = pmd.concat(
                [0 * x.isel(date=slice(1)), x.isel(date=slice(-1))], dim="date"
            )
            pmd.Deterministic("previous", previous)
            return x

    rows = xr.Dataset(
        {"x": ("date", [2.0, 3.0, 7.0, 9.0, 5.0, 12.0])},
        coords={"date": pd.date_range("2026-03-01", periods=6)},
    )
    model = SCM(Equation(observed="y", mu=CalibratedLag() + Parameter("bias")))
    model.fit(rows.assign(y=2 * rows.x).isel(date=slice(4)), **SAMPLE_KWARGS)
    future = rows.isel(date=slice(4, None))
    history = rows.isel(date=[3])
    plan = Scenario(future, history=history, vary=())
    predicted = model.sample_posterior_predictive(
        plan, var_names="previous", **PREDICT_KWARGS
    )
    score = model.compile(Ref("previous"), plan).evaluate()
    np.testing.assert_array_equal(score.term, [18.0, 10.0])
    np.testing.assert_array_equal(
        predicted.previous, np.broadcast_to(score.term, predicted.previous.shape)
    )
    with pytest.raises(ValueError, match=r"calibrated.*raw alias"):
        model.compile(Ref("previous"), future, history=history)


def test_fresh_plain_registration_cannot_reduce_history_into_a_score() -> None:
    class Combined(ModelTerm):
        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("x", "z")

        def register_data(self, ds: xr.Dataset) -> None:
            self.values = pm.Data("combined", (ds.x + ds.z).values, dims="date")

        def create_variable(self) -> XTensorVariable:
            return pmd.as_xtensor(self.values, dims=("date",))

    data = xr.Dataset(
        {"x": ("date", [2.0, 4.0, 6.0]), "z": ("date", [3.0, 5.0, 7.0])},
        coords={"date": pd.date_range("2026-05-01", periods=3)},
    )
    model = SCM(Equation(observed="y", mu=Data("x") + Parameter("bias")))
    model.fit(data.assign(y=data.x), **SAMPLE_KWARGS)
    plan = Scenario(data.isel(date=[1, 2]), history=data.isel(date=[0]), vary=())
    combined = Combined()
    np.testing.assert_array_equal(
        model.compile(combined, plan).evaluate().term, [9.0, 13.0]
    )
    with pytest.raises(ValueError, match="reduces date before history"):
        model.compile(combined.sum("date"), plan)


def test_calendar_length_report_requests_dates_without_raw_inputs() -> None:
    class CalendarSize(ModelTerm):
        def create_variable(self) -> XTensorVariable:
            length = pm.modelcontext(None).dim_lengths["date"]
            pm.Deterministic("report_length", length)
            return pmd.as_xtensor(length, dims=())

    model = SCM(Equation(observed="y", mu=CalendarSize() + Parameter("bias")))
    train = xr.Dataset(
        {"y": ("date", [1.0, 3.0, 2.0])},
        coords={"date": pd.date_range("2026-01-01", periods=3)},
    )
    model.fit(train, **SAMPLE_KWARGS)
    with pytest.raises(ValueError, match="Provide dates"):
        model.prediction_template(var_names="report_length")
    dates = pd.to_datetime(["2026-01-17", "2026-02-02"])
    template = model.prediction_template(var_names="report_length", dates=dates)
    assert not template.data_vars
    result = model.sample_posterior_predictive(
        template, var_names="report_length", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result.report_length, 2)


def test_alias_keeps_inputs_read_together_by_custom_registration() -> None:
    class ConvertedInput(ModelTerm):
        def __init__(self) -> None:
            self.adjustment = Data("adjustment")

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("amount", "rate")

        def register_data(self, ds: xr.Dataset) -> None:
            self.value = pmd.Data("converted", ds["amount"] * ds["rate"])
            pmd.Data("rate", ds["rate"])

        def create_variable(self) -> XTensorVariable:
            return self.value + build_param(self.adjustment)

    model = SCM(Equation(observed="y", mu=ConvertedInput() + Parameter("bias")))
    train = xr.Dataset({"amount": 5, "rate": 1.0, "adjustment": 4.0, "y": 9.0})
    model.fit(train, **SAMPLE_KWARGS)
    assert set(model.prediction_template(var_names="converted").data_vars) == {
        "amount",
        "rate",
    }
    with pytest.raises(ValueError, match=r"rate.*missing"):
        model.validate_prediction(xr.Dataset({"amount": 7}), var_names="converted")
    result = model.sample_posterior_predictive(
        xr.Dataset({"amount": 7, "rate": 2.5}), var_names="converted", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result.converted, 17.5)
    fixed = xr.Dataset({"amount": 7, "rate": 2.5})
    score = model.compile(Ref("converted"), fixed, vary=()).evaluate()
    np.testing.assert_array_equal(score.term, 17.5)
    with pytest.raises(ValueError, match=r"converted.*raw alias"):
        model.compile(Ref("converted"), fixed.assign(rate=1.0), vary=["amount"])
    # The same callback registers an unmodified, independently named input.
    rate = model.compile(Ref("rate"), fixed, vary=["rate"])
    np.testing.assert_array_equal(rate.evaluate(xr.Dataset({"rate": 3.5})).term, 3.5)


def test_builder_can_reuse_a_name_published_before_its_children() -> None:
    class CalibratedReading(ModelTerm):
        def __init__(self, calibration: Ref) -> None:
            self.inner = (Data("signal") * calibration).named("calibrated")

        def create_variable(self) -> XTensorVariable:
            pmd.Deterministic("gain", 1 + pmd.HalfNormal("scale", sigma=1))
            return build_param(self.inner)

    gain = Ref("gain")
    source = Equation(observed="reading", mu=CalibratedReading(gain))
    check = Equation(observed="check", mu=(2 * gain).named("double_gain"))
    train = xr.Dataset(
        {
            "signal": ("station", [1.0, 2.0]),
            "reading": ("station", [2.0, 3.5]),
            "check": 4.0,
        },
        coords={"station": ["east", "west"]},
    )
    model = SCM(source, check)
    posterior = model.fit(train, **SAMPLE_KWARGS).posterior
    assert model.required_history == 0
    future = train[["signal"]] * 1.5
    model.validate_prediction(future, var_names="reading")
    for outputs in (
        ["calibrated"],
        ["gain", "calibrated", "double_gain"],
        ["reading", "gain", "calibrated"],
    ):
        draws = model.sample_posterior_predictive(
            future, var_names=outputs, **PREDICT_KWARGS
        )
        xr.testing.assert_allclose(
            draws.calibrated, (1 + posterior.scale) * future.signal
        )
        if "gain" in outputs:
            xr.testing.assert_allclose(draws.gain, 1 + posterior.scale)
        if "double_gain" in outputs:
            xr.testing.assert_allclose(draws.double_gain, 2 * draws.gain)


class _ResampledNormal(ModelTerm):
    @property
    def data_vars(self) -> tuple[str, ...]:
        return ("offset",)

    def register_data(self, ds: xr.Dataset) -> None:
        self.offset = pmd.Data("raw_offset", ds.offset)

    @property
    def sample_vars(self) -> tuple[str, ...]:
        return ("component_draw",)

    def create_variable(self) -> XTensorVariable:
        return pmd.Normal("component_draw", mu=self.offset, sigma=1)


def test_sample_vars_under_named_term_only_rejects_reachable_prediction(
    tmp_path: Path,
) -> None:
    unsupported_mean = _ResampledNormal().named("unsupported_mean")
    unsupported = Equation(
        observed="unsupported", mu=unsupported_mean, likelihood=Prior("Normal", sigma=1)
    )
    other_mean = (2 * Data("dose")).named("other_mean")
    other = Equation(
        observed="other", mu=other_mean, likelihood=Prior("Normal", sigma=1)
    )
    scm = SCM(unsupported, other)
    scm.fit(
        xr.Dataset({"unsupported": 0.5, "other": 2.0, "dose": 1.0, "offset": 0.0}),
        **SAMPLE_KWARGS,
    )

    path = tmp_path / "unsupported.zarr.zip"
    with pytest.raises(SerializationError, match="sample_vars"):
        scm.check_serializable()
    with pytest.raises(SerializationError, match="sample_vars"):
        scm.save(path)
    assert not path.exists()

    data = xr.Dataset({"offset": 2.0})
    with pytest.raises(NotImplementedError, match="sample_vars"):
        scm.sample_posterior_predictive(
            data, var_names="unsupported_mean", **PREDICT_KWARGS
        )
    with pytest.raises(NotImplementedError, match="sample_vars"):
        scm.compile(Ref("component_draw"), data)
    registered = scm.sample_posterior_predictive(
        data, var_names="raw_offset", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(registered.raw_offset, 2.0)
    evaluator = scm.compile(Ref("raw_offset"), data)
    assert evaluator.evaluate(data.assign(offset=5.0)).term.item() == 5.0

    result = scm.sample_posterior_predictive(
        xr.Dataset({"dose": 3.0}), var_names="other_mean", **PREDICT_KWARGS
    )
    np.testing.assert_array_equal(result["other_mean"], 6.0)


def test_raw_observation_predictor_requires_hold_when_its_equation_is_selected() -> (
    None
):
    train = xr.Dataset(
        {"measured": ("unit", [1.0, 3.0]), "reading": ("unit", [2.0, 6.0])},
        coords={"unit": ["left", "right"]},
    )
    stage = Equation(
        name="stage", observed="measured", mu=0.0, likelihood=Prior("Normal", sigma=1)
    )
    slope = Parameter("slope", Prior("Normal", mu=2, sigma=0.5))
    reading_mean = (slope * Data("measured")).named("reading_mean")
    reading = Equation(
        observed="reading", mu=reading_mean, likelihood=Prior("Normal", sigma=1)
    )
    scm = SCM(stage, reading)
    posterior = scm.fit(train, **SAMPLE_KWARGS)["posterior"].to_dataset()

    supplied = train[["measured"]].assign(measured=train["measured"] + 5)
    outputs = ["stage", "reading_mean"]
    with pytest.raises(ValueError, match="condition_on"):
        scm.validate_prediction(supplied)
    with pytest.raises(ValueError, match="condition_on"):
        scm.sample_posterior_predictive(supplied, var_names=outputs, **PREDICT_KWARGS)

    result = scm.sample_posterior_predictive(
        supplied, var_names=outputs, condition_on=["stage"], **PREDICT_KWARGS
    )
    expected = (posterior["slope"] * supplied["measured"]).rename("reading_mean")
    xr.testing.assert_equal(
        result["stage"], supplied["measured"].broadcast_like(expected).rename("stage")
    )
    xr.testing.assert_allclose(result["reading_mean"], expected)
