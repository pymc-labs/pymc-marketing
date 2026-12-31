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
"""Draw-wise replay of fit-dependent deterministics on undated data."""

from dataclasses import dataclass, replace

import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import (
    Data,
    Equation,
    HSGPTerm,
    ModelTerm,
    Named,
    Parameter,
    Ref,
    build_param,
    collect_coords,
    register_data,
)

SAMPLE_KWARGS = {
    "draws": 6,
    "tune": 25,
    "chains": 2,
    "cores": 1,
    "random_seed": 49,
    "progressbar": False,
    "compute_convergence_checks": False,
}
PREDICT_KWARGS = {"random_seed": 7, "progressbar": False}


@dataclass
class _TrainingCentered(ModelTerm):
    load: Data
    gain: Parameter

    @property
    def frozen_deterministics(self) -> tuple[str, ...]:
        return ("training_center",)

    def create_variable(self) -> XTensorVariable:
        load = build_param(self.load)
        center = pmd.Deterministic(
            "training_center", load.mean("station") * build_param(self.gain)
        )
        return load - center


@pytest.fixture(scope="module")
def fitted_center() -> tuple[SCM, Named, xr.Dataset]:
    train = xr.Dataset(
        {"load": ("station", [1.0, 3.0, 2.0]), "reading": ("station", [0.1, 2.2, 1.1])},
        coords={"station": ["west", "east", "central"]},
    )
    gain = Parameter("gain", Prior("Normal", mu=0.5, sigma=0.4))
    mean = _TrainingCentered(Data("load"), gain).named("centered_load")
    scm = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=0.5))
    )
    scm.fit(train, **SAMPLE_KWARGS)
    return scm, mean, train


def test_frozen_center_uses_training_draws_but_mean_uses_new_plan(
    fitted_center: tuple[SCM, Named, xr.Dataset],
) -> None:
    scm, mean, train = fitted_center
    scenario = train[["load"]].assign(load=("station", [4.0, 3.0, 6.0]))
    plan = scenario.assign(load=("station", [8.0, 4.0, 2.0]))
    assert scm.idata is not None
    center = train["load"].mean("station") * scm.idata["posterior"]["gain"]
    expected = (plan["load"] - center).transpose("chain", "draw", "station")

    prediction = scm.sample_posterior_predictive(
        plan, var_names="centered_load", **PREDICT_KWARGS
    )
    score = scm.compile({"mean": mean}, scenario).evaluate(plan)

    xr.testing.assert_allclose(prediction["centered_load"], expected)
    xr.testing.assert_allclose(
        score["mean"].unstack("sample").transpose(*expected.dims), expected
    )


def test_missing_frozen_center_matters_only_when_reached(
    fitted_center: tuple[SCM, Named, xr.Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    scm, mean, train = fitted_center
    assert scm.idata is not None
    posterior = scm.idata["posterior"].to_dataset().drop_vars("training_center")
    trace = scm.idata.copy()
    trace["posterior"] = posterior
    monkeypatch.setattr(scm, "idata", trace)

    gain = scm.sample_posterior_predictive(
        xr.Dataset(), var_names="gain", **PREDICT_KWARGS
    )
    xr.testing.assert_equal(gain["gain"], posterior["gain"])

    scenario = train[["load"]].assign(load=2 * train["load"])
    missing = r"(?is)(?=.*posterior)(?=.*training_center)"
    with pytest.raises(ValueError, match=missing):
        scm.sample_posterior_predictive(
            scenario, var_names="centered_load", **PREDICT_KWARGS
        )
    with pytest.raises(ValueError, match=missing):
        scm.compile({"mean": mean}, scenario).evaluate(scenario)


def test_numeric_clock_updates_the_fitted_gp_without_decision_inputs() -> None:
    train = xr.Dataset(
        {
            "clock": ("session", [0.0, 0.6, 1.5, 2.2, 3.8, 4.1]),
            "reading": ("session", [0.2, 0.6, 0.8, 0.5, -0.5, -0.7]),
        },
        coords={"session": ["c", "h", "b", "e", "p", "m"]},
    )
    trend = HSGPTerm(var_name="clock", name="trend", m=5, L=6.0, eta=1.0, ls=1.5)
    scm = SCM(
        Equation(observed="reading", mu=trend, likelihood=Prior("Normal", sigma=0.3))
    )
    posterior = scm.fit(train, **SAMPLE_KWARGS)["posterior"].to_dataset()
    data = train[["clock"]].assign(clock=train["clock"] + 2.0)

    # Build the reference basis on training data before changing just the clock.
    reference = replace(trend)
    with pm.Model(coords=collect_coords(reference, ds=train)) as model:
        register_data(reference, ds=train)
        build_param(reference)
    reference.set_data(data, model=model)
    expected = pm.sample_posterior_predictive(
        posterior,
        model=model,
        var_names=["trend"],
        sample_vars=["trend"],
        **PREDICT_KWARGS,
    )["posterior_predictive"]["trend"]

    prediction = scm.sample_posterior_predictive(
        data, var_names="trend", **PREDICT_KWARGS
    )["trend"]
    xr.testing.assert_allclose(prediction, expected)
    for term in (trend, Ref("trend")):
        score = scm.compile({"mean": term}, data).evaluate()["mean"]
        xr.testing.assert_allclose(
            score.unstack("sample").transpose(*prediction.dims), prediction
        )

    # Varying just the raw copy would silently desynchronize it from the GP.
    with pytest.raises(ValueError, match=r"clock.*ordinary inputs.*fixed"):
        scm.compile({"mean": trend + Data("clock")}, data)
    fixed = scm.compile(trend + Data("clock"), data, vary=()).evaluate()["term"]
    xr.testing.assert_allclose(
        fixed.unstack("sample").transpose(*prediction.dims), prediction + data.clock
    )
