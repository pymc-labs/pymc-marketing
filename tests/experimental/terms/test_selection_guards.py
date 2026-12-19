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
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, Scenario
from pymc_marketing.serialization import SerializationError
from pymc_marketing.terms import Data, Equation, ModelTerm, Parameter, Ref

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
            return gain

    model = SCM(Equation(observed="reading", mu=Calibrated()))
    posterior = model.fit(xr.Dataset({"reading": 1.0}), **SAMPLE_KWARGS)["posterior"]
    result = model.sample_posterior_predictive(
        xr.Dataset(), var_names=["double_gain", "gain"], **PREDICT_KWARGS
    )
    xr.testing.assert_equal(result.gain, posterior.gain)
    xr.testing.assert_allclose(result.double_gain, 2 * posterior.gain)


class _ResampledNormal(ModelTerm):
    @property
    def sample_vars(self) -> tuple[str, ...]:
        return ("component_draw",)

    def create_variable(self) -> XTensorVariable:
        return pmd.Normal("component_draw", mu=0, sigma=1)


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
        xr.Dataset({"unsupported": 0.5, "other": 2.0, "dose": 1.0}), **SAMPLE_KWARGS
    )

    path = tmp_path / "unsupported.zarr.zip"
    with pytest.raises(SerializationError, match="sample_vars"):
        scm.check_serializable()
    with pytest.raises(SerializationError, match="sample_vars"):
        scm.save(path)
    assert not path.exists()

    with pytest.raises(NotImplementedError, match="sample_vars"):
        scm.sample_posterior_predictive(
            xr.Dataset(), var_names="unsupported_mean", **PREDICT_KWARGS
        )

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
