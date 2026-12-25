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
"""Guardrails for binding deterministic scores to a fitted SCM."""

from dataclasses import dataclass

import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, Scenario
from pymc_marketing.terms import Data, Equation, ModelTerm, Parameter, Product, Ref, Sum


class _ResampledNormal(ModelTerm):
    @property
    def sample_vars(self) -> tuple[str, ...]:
        return ("component_draw",)

    def create_variable(self) -> XTensorVariable:
        return pmd.Normal("component_draw", mu=0, sigma=1)


@dataclass
class _FittedScores:
    scm: SCM
    train: xr.Dataset
    posterior: xr.Dataset
    slope: Parameter
    targets: dict[str, ModelTerm | Product | Sum]


@pytest.fixture(scope="module")
def fitted_scores() -> _FittedScores:
    train = xr.Dataset(
        {
            "x": ("unit", [1.0, 3.0]),
            "y": ("unit", [2.5, 8.0]),
            "dose": ("unit", [0.5, 2.0]),
            "other": ("unit", [1.5, 4.5]),
            "unsupported": 0.5,
        },
        coords={"unit": ["right", "left"]},
    )
    likelihood = Prior("Normal", sigma=1)
    z = Equation(name="Z", mu=Data("x"), likelihood=likelihood, dims="unit")
    scaled_z = 2 * z
    y_mean = scaled_z + Ref("Z")
    named_y_mean = y_mean.named("y_mean")
    slope = Parameter("slope", Prior("Normal", mu=0, sigma=1))
    other_mean = (2 * Data("dose")).named("other_mean")
    resampled = _ResampledNormal()
    named_resampled = resampled.named("unsupported_mean")
    scm = SCM(
        Equation(observed="y", mu=named_y_mean, likelihood=likelihood),
        Equation(observed="other", mu=slope + other_mean, likelihood=likelihood),
        Equation(observed="unsupported", mu=named_resampled, likelihood=likelihood),
    )
    posterior = scm.fit(
        train,
        draws=12,
        tune=20,
        chains=1,
        cores=1,
        random_seed=892,
        progressbar=False,
        compute_convergence_checks=False,
    )["posterior"].to_dataset()
    return _FittedScores(
        scm,
        train,
        posterior,
        slope,
        {
            "latent": z,
            "latent_ref": Ref("Z"),
            "product": scaled_z,
            "sum": y_mean,
            "named_mean": named_y_mean,
            "mean_ref": Ref("y_mean"),
            "resampled": resampled,
            "named_resampled": named_resampled,
            "resampled_ref": Ref("unsupported_mean"),
        },
    )


@pytest.mark.parametrize(
    "target", ["latent", "latent_ref", "product", "sum", "named_mean", "mean_ref"]
)
def test_compile_rejects_stochastic_equations_at_training_values(
    fitted_scores: _FittedScores, target: str
) -> None:
    with pytest.raises(ValueError, match=r"(?i)Equation|stochastic"):
        fitted_scores.scm.compile(
            fitted_scores.targets[target], data=fitted_scores.train[["x"]]
        )


def test_replacing_latent_uses_assigned_values_not_posterior_realizations(
    fitted_scores: _FittedScores,
) -> None:
    model = fitted_scores.scm
    assigned = fitted_scores.train.x + 7
    case = Scenario(xr.Dataset(), interventions={"Z": assigned})
    variables = {"latent": fitted_scores.targets["latent"], "mean": Ref("y_mean")}
    scores = model.compile(variables, case).evaluate()
    xr.testing.assert_equal(scores.latent, assigned)
    xr.testing.assert_allclose(scores["mean"], 3 * assigned)
    simulated = model.sample_posterior_predictive(
        case, var_names=["Z", "y_mean"], progressbar=False
    )
    xr.testing.assert_allclose(simulated.Z, assigned.broadcast_like(simulated.Z))
    xr.testing.assert_allclose(simulated.y_mean, 3 * simulated.Z)


def test_compile_rejects_foreign_parameter_with_same_name_and_prior(
    fitted_scores: _FittedScores,
) -> None:
    foreign = Parameter("slope", Prior("Normal", mu=0, sigma=1))
    with pytest.raises(ValueError, match=r"(?i)stochastic|fitted"):
        fitted_scores.scm.compile(2 * foreign)


def test_compile_scores_unrelated_parameter_and_independent_target(
    fitted_scores: _FittedScores,
) -> None:
    evaluator = fitted_scores.scm.compile(
        {"scaled_slope": 2 * fitted_scores.slope, "other_mean": Ref("other_mean")}
    )
    result = evaluator.evaluate(fitted_scores.train[["dose"]])

    slope = fitted_scores.posterior["slope"].stack(sample=("chain", "draw"))
    xr.testing.assert_allclose(
        result["scaled_slope"], (2 * slope).rename("scaled_slope")
    )
    xr.testing.assert_allclose(
        result["other_mean"], (2 * fitted_scores.train["dose"]).rename("other_mean")
    )


@pytest.mark.parametrize("target", ["resampled", "named_resampled", "resampled_ref"])
def test_compile_rejects_terms_declaring_sample_vars(
    fitted_scores: _FittedScores, target: str
) -> None:
    with pytest.raises(NotImplementedError, match="sample_vars"):
        fitted_scores.scm.compile(fitted_scores.targets[target])
