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
"""Shared fixtures for customer-choice tests."""

import importlib.metadata
import warnings

import pytest

from pymc_marketing.customer_choice import BayesianBLP, generate_blp_panel
from tests.conftest import session_artifact


@pytest.fixture
def fake_numpyro(monkeypatch):
    """Return a function that makes NumPyro look installed or missing.

    It fakes the ``importlib.metadata`` versions of ``numpyro`` and ``jax`` only,
    so the default-sampler tests don't depend on what is really installed.
    """
    real_version = importlib.metadata.version

    def fake(installed: bool) -> None:
        versions = (
            {"numpyro": "0.19.0", "jax": "0.7.0"} if installed else {"numpyro": None}
        )

        def version(name):
            if name not in versions:
                return real_version(name)
            if versions[name] is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return versions[name]

        monkeypatch.setattr(importlib.metadata, "version", version)

    return fake


@pytest.fixture(scope="session")
def blp_panel_small():
    """Small single-region BLP panel for fast unit tests."""
    df, truth = generate_blp_panel(
        T=20,
        J=3,
        K=2,
        L=2,
        R_geo=1,
        true_alpha=-2.0,
        sigma_alpha=0.5,
        price_xi_corr=0.6,
        market_size=2_000,
        n_dgp_draws=2_000,
        random_seed=42,
        return_truth=True,
    )
    return df, truth


@pytest.fixture(scope="session")
def blp_panel_multi_region():
    """Three-region BLP panel for hierarchical-pooling tests."""
    df, truth = generate_blp_panel(
        T=15,
        J=3,
        K=2,
        L=2,
        R_geo=3,
        region_heterogeneity=0.5,
        true_alpha=-2.0,
        sigma_alpha=0.5,
        price_xi_corr=0.5,
        market_size=2_000,
        n_dgp_draws=2_000,
        random_seed=7,
        return_truth=True,
    )
    return df, truth


@session_artifact
def fitted_blp(blp_panel_small):
    """A small BayesianBLP fitted on ``blp_panel_small`` (1-D price RC).

    Built once per run via ``session_artifact``: xdist workers share the
    cached fit instead of each repeating the fit. Consumed only by the
    slow-marked tests that assert economic direction or sampler health.
    Promoted from ``test_bayesian_blp.py`` to ``conftest.py`` so other
    test modules (e.g. ``test_taste_profiles.py``) can reuse it.

    numpyro is pinned deliberately: the directional tests below were
    calibrated against this posterior. With the default sampler they
    flipped in CI (shocked share 0.294 vs baseline 0.268 on
    test_price_increase_reduces_own_share).
    """
    df, truth = blp_panel_small
    model = BayesianBLP(
        market_data=df,
        characteristics=truth["characteristic_cols"],
        instruments=truth["instrument_cols"],
        random_coef_on=["price"],
        n_mc_draws=80,
        random_seed=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            nuts_sampler="numpyro",
            draws=200,
            tune=200,
            chains=2,
            progressbar=False,
            random_seed=0,
        )
    return model, truth


# Structural stand-ins: prior-predictive sampling instead of MCMC, via the
# repo-wide ``mock_pymc_sample`` fixture. They support tests that pin shapes,
# coordinates, filtering and validation paths. Tests that assert economic
# direction or compare against the posterior itself must use the real cached
# fixture above. Module-scoped because ``mock_pymc_sample`` is; the mocked
# fit is cheap enough to repeat per module.


@pytest.fixture(scope="module")
def mock_fitted_blp(mock_pymc_sample, blp_panel_small):
    """BayesianBLP fitted under the sampling mock (1-D price RC)."""
    df, truth = blp_panel_small
    model = BayesianBLP(
        market_data=df,
        characteristics=truth["characteristic_cols"],
        instruments=truth["instrument_cols"],
        random_coef_on=["price"],
        n_mc_draws=80,
        random_seed=0,
    )
    model.fit(draws=100, progressbar=False, random_seed=0)
    return model, truth


@pytest.fixture(scope="module")
def mock_fitted_blp_multidim(mock_pymc_sample, blp_panel_small):
    """BayesianBLP fitted under the sampling mock (price + 2 characteristics)."""
    df, truth = blp_panel_small
    model = BayesianBLP(
        market_data=df,
        characteristics=truth["characteristic_cols"],
        instruments=truth["instrument_cols"],
        random_coef_on=["price", *truth["characteristic_cols"]],
        n_mc_draws=120,
        random_seed=0,
    )
    model.fit(draws=150, progressbar=False, random_seed=0)
    return model, truth


@pytest.fixture(scope="module")
def mock_fitted_blp_time(mock_pymc_sample, blp_panel_multi_region):
    """BayesianBLP with time_col fitted under the sampling mock."""
    df, truth = blp_panel_multi_region
    model = BayesianBLP(
        market_data=df,
        characteristics=truth["characteristic_cols"],
        instruments=truth["instrument_cols"],
        region_col="region",
        time_col="period",
        random_coef_on=["price"],
        n_mc_draws=50,
        random_seed=0,
    )
    model.fit(draws=100, progressbar=False, random_seed=0)
    return model, truth
