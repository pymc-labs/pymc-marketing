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
import pytest
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view
from pymc_extras.prior import Prior
from scipy.stats import norm

from pymc_marketing.experimental.terms import SCM, MediaTransform
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Dot, Equation, Parameter, Ref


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
