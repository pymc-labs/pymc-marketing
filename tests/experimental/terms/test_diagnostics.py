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
"""Equation diagnostics for a fitted model with a stochastic observed parent."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from scipy.stats import dirichlet

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Observed, Parameter

SIGMA = 0.1
PREDICT_KWARGS = {"random_seed": 7, "progressbar": False}


@pytest.fixture(scope="module")
def fitted_equations() -> tuple[SCM, xr.Dataset, xr.DataTree]:
    data = xr.Dataset(
        {
            "measured_signal": ("subject", [4.0, 6.0, 5.0]),
            "measured_response": ("subject", [10.1, 14.4, 11.8]),
        },
        coords={"subject": ["s-9", "control", "s-2"]},
    )
    signal = Equation(
        name="signal",
        observed="measured_signal",
        mu=0.0,
        likelihood=Prior("Normal", sigma=1.0),
    )
    response = Equation(
        name="response",
        observed="measured_response",
        mu=2 * signal + Parameter("offset", Prior("Normal", mu=0, sigma=1)),
        likelihood=Prior("Normal", sigma=SIGMA),
    )
    scm = SCM(signal, response)
    idata = scm.fit(
        data,
        draws=20,
        tune=30,
        chains=2,
        cores=1,
        random_seed=892,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm, data, idata


def test_pointwise_log_likelihood_uses_measured_parent(
    fitted_equations: tuple[SCM, xr.Dataset, xr.DataTree],
) -> None:
    scm, data, idata = fitted_equations
    before = idata.copy(deep=True)
    mean = 2 * data.measured_signal + idata["posterior"]["offset"]
    standardized = (data.measured_response - mean) / SIGMA
    expected = -0.5 * standardized**2 - np.log(SIGMA * np.sqrt(2 * np.pi))

    joint = scm.diagnostics.log_likelihood()
    assert set(joint.data_vars) == {"signal", "response"}
    xr.testing.assert_allclose(joint.response.transpose(*expected.dims), expected)
    xr.testing.assert_equal(
        scm.diagnostics.log_likelihood("measured_response"), joint[["response"]]
    )
    xr.testing.assert_identical(scm.idata, before)


def test_joint_and_conditional_predictions_give_different_residuals(
    fitted_equations: tuple[SCM, xr.Dataset, xr.DataTree],
) -> None:
    scm, data, idata = fitted_equations
    before = idata.copy(deep=True)
    diagnostics = scm.diagnostics
    joint = diagnostics.posterior_predictive(**PREDICT_KWARGS)
    held = diagnostics.posterior_predictive(
        "measured_response", conditional=True, **PREDICT_KWARGS
    ).response
    offset = idata["posterior"]["offset"]

    joint_noise = abs(joint.response - (2 * joint.signal + offset))
    assert float(joint_noise.max()) < 6 * SIGMA
    held_noise = abs(held - (2 * data.measured_signal + offset))
    assert SIGMA < float(held_noise.max()) < 6 * SIGMA
    assert float(held.mean() - joint.response.mean()) > 5

    xr.testing.assert_identical(held.subject, data.subject)
    expected = (data.measured_response - held).transpose(*held.dims)
    residuals = diagnostics.residuals("measured_response", **PREDICT_KWARGS)
    xr.testing.assert_allclose(residuals.transpose(*expected.dims), expected)
    xr.testing.assert_identical(scm.idata, before)


def test_prior_predictive_generates_both_stages_without_changing_fit(
    fitted_equations: tuple[SCM, xr.Dataset, xr.DataTree],
) -> None:
    scm, data, idata = fitted_equations
    before = idata.copy(deep=True)
    prior = scm.diagnostics.prior_predictive(draws=64, random_seed=17)

    xr.testing.assert_identical(prior.subject, data.subject)
    assert prior.sizes["draw"] == 64
    assert abs(float(prior.signal.mean())) < 1
    assert float(prior.signal.std()) > 0.5
    # The signal is regenerated, and removing its effect leaves a shared prior offset.
    noise_and_offset = prior.response - 2 * prior.signal
    assert float(abs(noise_and_offset.diff("subject")).max()) < 1
    assert abs(float(noise_and_offset.mean())) < 0.75
    xr.testing.assert_identical(scm.idata, before)


def test_held_model_names_are_not_reinterpreted_as_observation_aliases() -> None:
    parent = Equation(
        name="signal", observed="measured", mu=0, likelihood=Prior("Normal", sigma=1)
    )
    independent = Equation(name="other", observed="signal", mu=Parameter("bias"))
    child = Equation(
        observed="response", mu=2 * parent, likelihood=Prior("Normal", sigma=0.01)
    )
    scm = SCM(parent, independent, child)
    scm.fit(
        xr.Dataset({"measured": 4.0, "signal": 0.1, "response": 8.0}),
        draws=6,
        tune=10,
        chains=1,
        cores=1,
        random_seed=11,
        progressbar=False,
        compute_convergence_checks=False,
    )
    errors = scm.diagnostics.residuals("response", **PREDICT_KWARGS)
    assert float(abs(errors).max()) < 0.1
    independent_errors = scm.diagnostics.residuals("other", **PREDICT_KWARGS)
    draws = scm.diagnostics.posterior_predictive("other", **PREDICT_KWARGS)
    xr.testing.assert_allclose(independent_errors, 0.1 - draws.other)
    with pytest.raises(ValueError, match="Ambiguous"):
        scm.diagnostics.residuals("signal")


@pytest.mark.parametrize("independent", [False, True], ids=["mutable", "snapshot"])
def test_multivariate_event_is_not_mislabeled_as_a_batch_axis(
    independent: bool,
) -> None:
    data = xr.Dataset(
        {
            "mix": (("component", "site"), [[0.3, 0.6], [0.7, 0.4]]),
            "weight": ("component", [1.0, 1.5]),
        },
        coords={"site": ["east", "west"], "component": ["a", "b"]},
    )
    concentration = Parameter("scale", Prior("HalfNormal", sigma=3))
    scm = SCM(
        Equation(
            observed="mix",
            likelihood=Prior("Dirichlet", core_dims="component"),
            parameters={"a": Data("weight") * concentration},
        )
    )
    kwargs = {
        "draws": 6,
        "tune": 10,
        "chains": 1,
        "cores": 1,
        "random_seed": 42,
        "progressbar": False,
        "compute_convergence_checks": False,
    }
    if independent:
        result = scm.fit_result(data, **kwargs)
        posterior = result.idata["posterior"].to_dataset()
        density = result.diagnostics.log_likelihood().mix
    else:
        posterior = scm.fit(data, **kwargs)["posterior"].to_dataset()
        density = scm.diagnostics.log_likelihood().mix
    assert density.dims == ("chain", "draw", "site")
    xr.testing.assert_identical(density.site, data.site)
    expected = [
        dirichlet.logpdf(data.mix.values, data.weight.values * scale)
        for scale in posterior.scale.values[0]
    ]
    np.testing.assert_allclose(density.values[0], expected)


def test_training_replicates_use_no_automatic_prefix_or_universal_mean() -> None:
    data = xr.Dataset(
        {
            "driver": ("date", [2.0, 3.0, 9.0, 15.0]),
            "reading": ("date", [2.0, 4.0, 10.5, 19.5]),
            "detected": ("unit", [0, 1, 1]),
        },
        coords={
            "date": pd.date_range("2025-01-01", periods=4),
            "unit": ["d", "b", "c"],
        },
    )
    mechanism = Data("driver") >> GeometricAdstock(
        l_max=2, normalize=False, priors={"alpha": 0.5}
    )
    probability = Parameter("probability", Prior("Beta", alpha=2, beta=2))
    scm = SCM(
        Equation(
            observed="reading", mu=mechanism, likelihood=Prior("Normal", sigma=0.01)
        ),
        Observed("Bernoulli", observed="detected", p=probability),
    )
    idata = scm.fit(
        data,
        draws=8,
        tune=10,
        chains=1,
        cores=1,
        random_seed=321,
        progressbar=False,
        compute_convergence_checks=False,
    )
    errors = scm.diagnostics.residuals("reading", **PREDICT_KWARGS)
    assert float(abs(errors).max()) < 0.1
    probabilities = idata["posterior"]["probability"]
    expected = xr.where(data.detected, np.log(probabilities), np.log1p(-probabilities))
    scores = scm.diagnostics.log_likelihood("detected").detected
    xr.testing.assert_allclose(scores, expected.transpose(*scores.dims))
    replicated = scm.diagnostics.posterior_predictive(
        "detected", **PREDICT_KWARGS
    ).detected
    residuals = scm.diagnostics.residuals("detected", **PREDICT_KWARGS)
    xr.testing.assert_allclose(
        residuals, (data.detected - replicated).transpose(*residuals.dims)
    )
