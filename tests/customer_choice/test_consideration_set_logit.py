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


import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pymc_marketing.customer_choice.consideration_set_logit import (
    ConsiderationSetMixedLogit,
)


def _generate_hiring_data(n=50, random_consideration=False, seed=42):
    """Generate synthetic hiring data with consideration instruments."""
    local_rng = np.random.default_rng(seed)

    TRUE_ALPHA = np.array([0.6, 1.1, 0.0])
    TRUE_B_AGE = -0.9
    TRUE_B_EXP = 0.4
    TRUE_GAMMA_Z = np.array([2.5, 3.5, 3.0])

    Z_GRAD_MEAN = 0.40
    Z_WHITE_MEAN = 0.65
    Z_YOUNG_MEAN = 0.55
    Z_MEANS = np.array([Z_GRAD_MEAN, Z_WHITE_MEAN, Z_YOUNG_MEAN])

    TRUE_SIGMA_CONSIDER = 1.5 if random_consideration else 0.0
    eta = local_rng.normal(0, max(TRUE_SIGMA_CONSIDER, 1e-10), size=n)

    rows = []
    for i in range(n):
        age_A = local_rng.uniform(22, 60)
        age_B = local_rng.uniform(22, 60)
        age_C = local_rng.uniform(22, 60)
        exp_A = local_rng.uniform(0, 30)
        exp_B = local_rng.uniform(0, 30)
        exp_C = local_rng.uniform(0, 30)

        is_college_grad = local_rng.beta(2, 3)
        is_white = float(local_rng.binomial(1, 0.65))
        is_under_40 = float(local_rng.binomial(1, 0.55))
        z_raw = np.array([is_college_grad, is_white, is_under_40])
        z_tilde = z_raw - Z_MEANS

        log_odds_c = TRUE_GAMMA_Z * z_tilde
        if random_consideration:
            log_odds_c += eta[i]
        pi = 1.0 / (1.0 + np.exp(-log_odds_c))

        V = np.array(
            [
                TRUE_ALPHA[0] + TRUE_B_AGE * age_A + TRUE_B_EXP * exp_A,
                TRUE_ALPHA[1] + TRUE_B_AGE * age_B + TRUE_B_EXP * exp_B,
                TRUE_ALPHA[2] + TRUE_B_AGE * age_C + TRUE_B_EXP * exp_C,
            ]
        )

        U_adj = np.log(pi + 1e-8) + V
        U_adj = U_adj - U_adj.max()
        exp_u = np.exp(U_adj)
        p = exp_u / exp_u.sum()
        choice = local_rng.choice(["Firm A", "Firm B", "Firm C"], p=p)

        rows.append(
            {
                "choice": choice,
                "age_A": age_A,
                "age_B": age_B,
                "age_C": age_C,
                "exp_A": exp_A,
                "exp_B": exp_B,
                "exp_C": exp_C,
                "is_college_grad": is_college_grad,
                "is_white": is_white,
                "is_under_40": is_under_40,
            }
        )

    df = pd.DataFrame(rows)
    Z_raw = np.column_stack([df["is_college_grad"], df["is_white"], df["is_under_40"]])
    Z_tilde = Z_raw - Z_MEANS

    return df, Z_tilde


@pytest.fixture
def hiring_df():
    df, _ = _generate_hiring_data(n=50)
    return df


@pytest.fixture
def Z_tilde():
    _, Z = _generate_hiring_data(n=50)
    return Z


@pytest.fixture
def utility_equations():
    return [
        "Firm A ~ age_A + exp_A",
        "Firm B ~ age_B + exp_B",
        "Firm C ~ age_C + exp_C",
    ]


class TestConsiderationSetMixedLogitBuild:
    def test_model_builds(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.build_model()
        assert model.model is not None

        # Check that consideration-stage variables exist
        var_names = [v.name for v in model.model.free_RVs]
        assert "gamma_z" in var_names
        assert "sigma_consider_eta" not in var_names  # not random

    def test_model_builds_with_random_consideration(
        self, hiring_df, Z_tilde, utility_equations
    ):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            random_consideration=True,
        )
        model.build_model()

        var_names = [v.name for v in model.model.free_RVs]
        assert "gamma_z" in var_names
        assert "sigma_consider_eta" in var_names
        assert "z_consider_eta" in var_names

    def test_model_has_pi_deterministic(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.build_model()

        det_names = [v.name for v in model.model.deterministics]
        assert "pi" in det_names
        assert "p" in det_names

    def test_model_builds_with_consideration_intercept(
        self, hiring_df, Z_tilde, utility_equations
    ):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            consideration_intercept=True,
        )
        model.build_model()

        var_names = [v.name for v in model.model.free_RVs]
        assert "gamma_0" in var_names
        assert "gamma_z" in var_names

    def test_no_gamma_0_by_default(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.build_model()

        var_names = [v.name for v in model.model.free_RVs]
        assert "gamma_0" not in var_names


class TestConsiderationSetMixedLogitPrior:
    def test_prior_predictive(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        prior = model.sample_prior_predictive(samples=10, random_seed=42)
        assert "/prior_predictive" in prior.groups
        assert "likelihood" in prior["prior_predictive"]

    def test_prior_predictive_random(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            random_consideration=True,
        )
        prior = model.sample_prior_predictive(samples=10, random_seed=42)
        assert "/prior_predictive" in prior.groups


class TestConsiderationSetMixedLogitConfig:
    def test_default_config_has_gamma_z(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        assert "gamma_z" in model.model_config

    def test_default_config_random_has_sigma(
        self, hiring_df, Z_tilde, utility_equations
    ):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            random_consideration=True,
        )
        assert "sigma_consider_eta" in model.model_config
        assert "z_consider_eta" in model.model_config

    def test_serializable_config(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            random_consideration=True,
        )
        model.build_model()
        config = model._serializable_model_config
        assert "gamma_z" in config
        assert "sigma_consider_eta" in config

    def test_model_type(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        assert model._model_type == "Consideration Set Mixed Logit"

    def test_config_with_consideration_intercept(
        self, hiring_df, Z_tilde, utility_equations
    ):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            consideration_intercept=True,
        )
        assert "gamma_0" in model.model_config
        model.build_model()
        config = model._serializable_model_config
        assert "gamma_0" in config


class TestConsiderationSetMixedLogitInference:
    """Tests for sample_posterior_predictive and apply_intervention."""

    def test_sample_posterior_predictive(self, hiring_df, Z_tilde, utility_equations):
        """Fit model then sample posterior predictive."""
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        idata = model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )
        assert idata is not None

        post_pred = model.sample_posterior_predictive(random_seed=42)
        assert "/posterior_predictive" in post_pred.groups
        assert "p" in post_pred["posterior_predictive"]
        assert "likelihood" in post_pred["posterior_predictive"]

    def test_sample_posterior_predictive_with_new_instruments(
        self, hiring_df, Z_tilde, utility_equations
    ):
        """Posterior predictive with new consideration instruments."""
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )

        # Counterfactual: shift Z_tilde
        Z_cf = Z_tilde.copy()
        Z_cf[:, 0] = 1.0  # increase consideration for first alt

        post_pred = model.sample_posterior_predictive(
            consideration_instruments={"Z_tilde": Z_cf},
            extend_idata=False,
            random_seed=42,
        )
        assert "/posterior_predictive" in post_pred.groups
        assert "p" in post_pred["posterior_predictive"]

    def test_apply_intervention(self, hiring_df, Z_tilde, utility_equations):
        """Apply intervention with new consideration instruments."""
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )

        # Counterfactual: everyone gets high consideration for alt 0
        Z_cf = Z_tilde.copy()
        Z_cf[:, 0] = 2.0

        idata_cf = model.apply_intervention(
            new_choice_df=hiring_df,
            new_consideration_instruments={"Z_tilde": Z_cf},
        )
        assert "/posterior_predictive" in idata_cf.groups
        assert "p" in idata_cf["posterior_predictive"]
        assert hasattr(model, "intervention_idata")

    def test_sample_posterior_predictive_with_new_choice_df(
        self, hiring_df, Z_tilde, utility_equations
    ):
        """Posterior predictive with a new choice_df and matching instruments."""
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )

        # Use the same-sized data but with shifted values + new Z
        new_df = hiring_df.copy()
        new_df["age_A"] = new_df["age_A"] + 5  # everyone is older
        Z_cf = Z_tilde.copy()
        Z_cf[:, 0] = 1.0  # shift consideration for first alt

        post_pred = model.sample_posterior_predictive(
            choice_df=new_df,
            consideration_instruments={"Z_tilde": Z_cf},
            extend_idata=False,
            random_seed=42,
        )
        assert "/posterior_predictive" in post_pred.groups
        assert "p" in post_pred["posterior_predictive"]

    def test_apply_intervention_multi_instrument(self, hiring_df, utility_equations):
        """Apply intervention with multi-instrument Z_tilde."""
        n = len(hiring_df)
        local_rng = np.random.default_rng(0)
        Z_multi = local_rng.standard_normal((n, 3, 2))
        z_names = ["inst_A", "inst_B"]

        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={
                "Z_tilde": Z_multi,
                "z_instrument_names": z_names,
            },
        )
        model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )

        # Counterfactual: shift first instrument
        Z_cf = Z_multi.copy()
        Z_cf[:, :, 0] = 2.0

        idata_cf = model.apply_intervention(
            new_choice_df=hiring_df,
            new_consideration_instruments={
                "Z_tilde": Z_cf,
                "z_instrument_names": z_names,
            },
        )
        assert "/posterior_predictive" in idata_cf.groups
        assert "p" in idata_cf["posterior_predictive"]

    def test_apply_intervention_with_new_equations(
        self, hiring_df, Z_tilde, utility_equations
    ):
        """Apply intervention with new utility equations (triggers refit).

        The refit branch builds a fresh model and runs full MCMC. We wire
        each firm's utility to a *different* firm's age column, which gives
        a design matrix that patsy cannot canonicalise back to the
        baseline (unlike additive-term reordering).
        """
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.fit(
            random_seed=42,
            draws=50,
            tune=50,
            chains=1,
            target_accept=0.8,
        )

        baseline_X = model.X.copy()

        # Cross-firm age assignment: genuinely different design-matrix
        # values, same shape.
        new_equations = [
            "Firm A ~ age_B + exp_A",
            "Firm B ~ age_C + exp_B",
            "Firm C ~ age_A + exp_C",
        ]

        idata_cf = model.apply_intervention(
            new_choice_df=hiring_df,
            new_utility_equations=new_equations,
            new_consideration_instruments={"Z_tilde": Z_tilde},
            fit_kwargs={
                "draws": 50,
                "tune": 50,
                "chains": 1,
                "target_accept": 0.8,
            },
        )
        assert "/posterior_predictive" in idata_cf.groups
        assert "/posterior" in idata_cf.groups
        assert "p" in idata_cf["posterior_predictive"]
        assert hasattr(model, "intervention_idata")
        # The refit branch restores the training design matrix after the intervention.
        np.testing.assert_array_equal(model.X, baseline_X)


class TestConsiderationSetMixedLogitStability:
    @pytest.mark.parametrize("z_value", [-10.0, -50.0])
    def test_extreme_z_tilde_no_nan(self, hiring_df, utility_equations, z_value):
        """Large-magnitude Z_tilde should not cause NaN.

        Exercises the ``log_pi = log_odds - softplus(log_odds)`` identity used
        in place of ``log(sigmoid(x) + eps)``. The ``z = -50`` case in
        particular catches regressions that reintroduce the naive formulation.
        """
        n = len(hiring_df)
        Z_extreme = np.zeros((n, 3))
        Z_extreme[:, 2] = z_value  # Firm C effectively unavailable

        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_extreme},
        )
        prior = model.sample_prior_predictive(samples=10, random_seed=42)
        assert "/prior_predictive" in prior.groups
        # Check no NaN in choice probabilities
        p_vals = prior["prior"]["p"].values
        assert not np.any(np.isnan(p_vals))

    def test_idata_attrs(self, hiring_df, Z_tilde, utility_equations):
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
            consideration_intercept=True,
            random_consideration=True,
        )
        model.build_model()
        attrs = model.create_idata_attrs()
        assert "random_consideration" in attrs
        assert "consideration_intercept" in attrs
        assert "consideration_instruments" in attrs

    def test_multi_instrument_z_tilde(self, hiring_df, utility_equations):
        """Test Z_tilde with shape (N, J, K_z) for multiple instruments."""
        n = len(hiring_df)
        local_rng = np.random.default_rng(0)
        # 3 alternatives, 2 instruments each
        Z_multi = local_rng.standard_normal((n, 3, 2))

        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={
                "Z_tilde": Z_multi,
                "z_instrument_names": ["inst_A", "inst_B"],
            },
        )
        model.build_model()
        assert model.model is not None
        assert model._multi_instrument is True

        # gamma_z should have shape (alts, z_instruments)
        var_names = [v.name for v in model.model.free_RVs]
        assert "gamma_z" in var_names

        # Prior predictive should work
        prior = model.sample_prior_predictive(samples=10, random_seed=42)
        assert "/prior_predictive" in prior.groups
        p_vals = prior["prior"]["p"].values
        assert not np.any(np.isnan(p_vals))


class TestConsiderationSetMixedLogitValidation:
    """Negative tests for input validation."""

    def test_z_tilde_wrong_rank_1d_raises(self, hiring_df, utility_equations):
        with pytest.raises(ValueError, match=r"2-D.*3-D"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={"Z_tilde": np.zeros(50)},
            )

    def test_z_tilde_wrong_rank_4d_raises(self, hiring_df, utility_equations):
        with pytest.raises(ValueError, match=r"2-D.*3-D"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={"Z_tilde": np.zeros((50, 3, 2, 1))},
            )

    def test_z_instrument_names_length_mismatch_raises(
        self, hiring_df, utility_equations
    ):
        n = len(hiring_df)
        local_rng = np.random.default_rng(0)
        Z_multi = local_rng.standard_normal((n, 3, 2))
        with pytest.raises(ValueError, match="z_instrument_names"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={
                    "Z_tilde": Z_multi,
                    "z_instrument_names": ["only_one"],  # K_z=2, names=1
                },
            )

    def test_missing_Z_tilde_key_raises(self, hiring_df, utility_equations):
        with pytest.raises(ValueError, match="Z_tilde"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={"wrong_key": np.zeros((50, 3))},
            )

    def test_dim_switch_2d_to_3d_after_build_raises(
        self, hiring_df, Z_tilde, utility_equations
    ):
        """Switching from 2-D to 3-D Z_tilde on an already-built model must fail."""
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={"Z_tilde": Z_tilde},
        )
        model.build_model()

        n = len(hiring_df)
        local_rng = np.random.default_rng(0)
        Z_3d = local_rng.standard_normal((n, 3, 2))
        with pytest.raises(ValueError, match="dimensionality"):
            model.sample_posterior_predictive(
                consideration_instruments={"Z_tilde": Z_3d}
            )

    def test_dim_switch_3d_to_2d_after_build_raises(
        self, hiring_df, Z_tilde, utility_equations
    ):
        """Switching from 3-D to 2-D Z_tilde on an already-built model must fail."""
        n = len(hiring_df)
        local_rng = np.random.default_rng(0)
        Z_3d = local_rng.standard_normal((n, 3, 2))
        model = ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments={
                "Z_tilde": Z_3d,
                "z_instrument_names": ["inst_A", "inst_B"],
            },
        )
        model.build_model()

        with pytest.raises(ValueError, match="dimensionality"):
            model.sample_posterior_predictive(
                consideration_instruments={"Z_tilde": Z_tilde}
            )

    def test_z_tilde_row_count_mismatch_raises(self, hiring_df, utility_equations):
        """Z_tilde.shape[0] must match len(choice_df)."""
        n = len(hiring_df)
        with pytest.raises(ValueError, match="rows"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={"Z_tilde": np.zeros((n + 5, 3))},
            )

    def test_z_tilde_alt_count_mismatch_raises(self, hiring_df, utility_equations):
        """Z_tilde.shape[1] must match the number of alternatives."""
        n = len(hiring_df)
        with pytest.raises(ValueError, match="alternatives"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                # 3 utility equations but only 2 alternatives along axis 1
                consideration_instruments={"Z_tilde": np.zeros((n, 2))},
            )

    def test_z_tilde_non_numeric_dtype_raises(self, hiring_df, utility_equations):
        """Non-numeric Z_tilde must be rejected with a clear error."""
        n = len(hiring_df)
        with pytest.raises(ValueError, match="numeric"):
            ConsiderationSetMixedLogit(
                choice_df=hiring_df,
                utility_equations=utility_equations,
                depvar="choice",
                covariates=["age", "exp"],
                consideration_instruments={"Z_tilde": np.full((n, 3), "a")},
            )


def _z_instrument_inputs(z_variant, Z_tilde):
    if z_variant == "2d":
        return {"Z_tilde": Z_tilde.copy()}
    Z_multi = np.stack((Z_tilde, -Z_tilde), axis=-1)
    return {
        "Z_tilde": Z_multi,
        "z_instrument_names": ["visibility", "screening"],
    }


def _instrumental_vars(n_rows):
    values = np.arange(1, 3 * n_rows + 1, dtype=float).reshape(n_rows, 3)
    return {"X_instruments": values.copy(), "y_price": values + 100}


@pytest.fixture
def consideration_model_factory(hiring_df, utility_equations):
    def build(consideration_instruments, **kwargs):
        return ConsiderationSetMixedLogit(
            choice_df=hiring_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments=consideration_instruments,
            **kwargs,
        )

    return build


@pytest.mark.parametrize(
    "prediction",
    [
        pytest.param("posterior_predictive", id="posterior-predictive"),
        pytest.param("intervention_new_rows", id="intervention"),
        pytest.param("intervention_z_only", id="intervention-z-only"),
    ],
)
def test_prediction_restores_training_instruments(
    prediction,
    consideration_model_factory,
    hiring_df,
    Z_tilde,
    mock_pymc_sample,
):
    model = consideration_model_factory({"Z_tilde": Z_tilde})
    model.fit(random_seed=42)

    if prediction == "intervention_z_only":
        new_df = hiring_df
        new_Z = Z_tilde + 1.0
    else:
        new_df = pd.concat([hiring_df, hiring_df], ignore_index=True)
        new_Z = np.concatenate([Z_tilde, Z_tilde + 1.0])

    if prediction == "posterior_predictive":
        model.sample_posterior_predictive(
            choice_df=new_df,
            consideration_instruments={"Z_tilde": new_Z},
            extend_idata=False,
            random_seed=42,
        )
    else:
        model.apply_intervention(
            new_df,
            new_consideration_instruments={"Z_tilde": new_Z},
            random_seed=42,
        )

    np.testing.assert_array_equal(model.model["Z"].get_value(), Z_tilde)
    assert len(model.model.coords["obs"]) == len(hiring_df)
    np.testing.assert_array_equal(model.consideration_instruments["Z_tilde"], Z_tilde)

    model.fit(random_seed=42)

    np.testing.assert_array_equal(model.model["Z"].get_value(), Z_tilde)
    np.testing.assert_array_equal(
        model.idata["fit_data"]["_consideration"].dataset["Z_tilde"], Z_tilde
    )


def _assert_loaded_model_matches(model, loaded):
    expected_names = model.model.coords.get("z_instruments")
    if expected_names is not None:
        expected_names = list(expected_names)
    expected_Z = model.consideration_instruments["Z_tilde"]
    assert loaded.id == model.id
    assert loaded.model_config == model.model_config
    assert loaded.consideration_intercept is model.consideration_intercept
    assert loaded.random_consideration is model.random_consideration
    assert loaded.consideration_instruments.get("z_instrument_names") == expected_names
    if expected_names is not None:
        assert list(loaded.model.coords["z_instruments"]) == expected_names
    np.testing.assert_array_equal(
        loaded.consideration_instruments["Z_tilde"], expected_Z
    )
    pd.testing.assert_frame_equal(
        loaded.choice_df,
        model.choice_df,
        check_dtype=False,
        check_index_type=False,
        check_names=False,
    )
    xr.testing.assert_equal(loaded.idata["posterior"], model.idata["posterior"])

    if model.instrumental_vars is None:
        assert loaded.instrumental_vars is None
    else:
        for name in ("X_instruments", "y_price"):
            np.testing.assert_array_equal(
                loaded.instrumental_vars[name], model.instrumental_vars[name]
            )
        assert loaded.instrumental_vars["diagonal"] is True


class TestConsiderationSetMixedLogitRoundTrip:
    @pytest.mark.parametrize(
        ("z_variant", "configuration"),
        [
            pytest.param("2d", "default", id="2d-netcdf"),
            pytest.param("2d", "flags", id="2d-flags-netcdf"),
            pytest.param("3d-named", "instrumented", id="3d-instrumented-netcdf"),
        ],
    )
    def test_save_load_roundtrip(
        self,
        z_variant,
        configuration,
        consideration_model_factory,
        hiring_df,
        Z_tilde,
        tmp_path,
        mock_pymc_sample,
    ):
        kwargs = {}
        if configuration == "flags":
            kwargs = {"consideration_intercept": True, "random_consideration": True}
        elif configuration == "instrumented":
            kwargs = {"instrumental_vars": _instrumental_vars(len(hiring_df))}
        model = consideration_model_factory(
            _z_instrument_inputs(z_variant, Z_tilde), **kwargs
        )
        model.fit(random_seed=42)

        path = tmp_path / "consideration.nc"
        model.save(str(path))
        loaded = ConsiderationSetMixedLogit.load(str(path))

        _assert_loaded_model_matches(model, loaded)
        prediction = loaded.sample_posterior_predictive(extend_idata=False)
        assert prediction["posterior_predictive"]["p"].sizes["obs"] == len(hiring_df)

    def test_save_load_roundtrip_unnamed_multi_instrument(
        self,
        consideration_model_factory,
        Z_tilde,
        tmp_path,
        mock_pymc_sample,
    ):
        Z_multi = np.stack((Z_tilde, -Z_tilde), axis=-1)
        model = consideration_model_factory({"Z_tilde": Z_multi})
        model.fit(random_seed=42)

        path = tmp_path / "consideration-unnamed.nc"
        model.save(str(path))
        loaded = ConsiderationSetMixedLogit.load(str(path))

        _assert_loaded_model_matches(model, loaded)
        assert list(loaded.model.coords["z_instruments"]) == ["z_0", "z_1"]

    def test_fit_data_keeps_training_z_when_inputs_change_after_fit(
        self,
        consideration_model_factory,
        Z_tilde,
        mock_pymc_sample,
    ):
        instruments = {"Z_tilde": Z_tilde.copy()}
        model = consideration_model_factory(instruments)
        model.fit(random_seed=42)

        def fitted_Z():
            dataset = model.idata["fit_data"]["_consideration"].dataset
            return dataset["Z_tilde"].values

        training_Z = fitted_Z().copy()
        instruments["Z_tilde"][:] += 1
        np.testing.assert_array_equal(fitted_Z(), training_Z)
        np.testing.assert_array_equal(
            model.consideration_instruments["Z_tilde"], Z_tilde
        )

        model.consideration_instruments["Z_tilde"][:] += 10
        np.testing.assert_array_equal(fitted_Z(), training_Z)

    @pytest.mark.parametrize(
        ("storage", "groups"),
        [
            pytest.param("nc", None, id="nc"),
            pytest.param("zarr", None, id="zarr"),
            pytest.param("nc", ["posterior", "fit_data"], id="nc-posterior-fit-data"),
        ],
    )
    def test_roundtrip_with_choice_columns_named_like_stored_arrays(
        self,
        storage,
        groups,
        hiring_df,
        Z_tilde,
        utility_equations,
        tmp_path,
        mock_pymc_sample,
    ):
        columns = (
            "X_instruments",
            "y_price",
            "Z_tilde",
            "instruments",
            "consideration",
        )
        choice_df = hiring_df.assign(
            **{
                name: np.arange(len(hiring_df)) + index
                for index, name in enumerate(columns)
            }
        )
        instruments = _z_instrument_inputs("3d-named", Z_tilde)
        instrumental_vars = _instrumental_vars(len(hiring_df))
        model = ConsiderationSetMixedLogit(
            choice_df=choice_df,
            utility_equations=utility_equations,
            depvar="choice",
            covariates=["age", "exp"],
            consideration_instruments=instruments,
            instrumental_vars=instrumental_vars,
        )
        model.fit(random_seed=42)

        path = tmp_path / f"consideration-storage-names.{storage}"
        model.save(str(path), groups=groups)
        loaded = ConsiderationSetMixedLogit.load(str(path))

        pd.testing.assert_frame_equal(
            loaded.choice_df,
            choice_df,
            check_dtype=False,
            check_index_type=False,
            check_names=False,
        )
        for name in columns:
            assert name in loaded.choice_df.columns
        np.testing.assert_array_equal(
            loaded.consideration_instruments["Z_tilde"], instruments["Z_tilde"]
        )
        for name in ("X_instruments", "y_price"):
            np.testing.assert_array_equal(
                loaded.instrumental_vars[name], instrumental_vars[name]
            )

    def test_loaded_model_counterfactual_save_preserves_training_instruments(
        self,
        consideration_model_factory,
        Z_tilde,
        tmp_path,
        mock_pymc_sample,
    ):
        instruments = _z_instrument_inputs("2d", Z_tilde)
        model = consideration_model_factory(instruments)
        model.fit(random_seed=42)
        first_path = tmp_path / "first.nc"
        model.save(str(first_path))
        loaded = ConsiderationSetMixedLogit.load(str(first_path))

        counterfactual = {"Z_tilde": loaded.consideration_instruments["Z_tilde"]}
        counterfactual["Z_tilde"][:] += 1
        prediction = loaded.sample_posterior_predictive(
            consideration_instruments=counterfactual,
            extend_idata=False,
            random_seed=42,
        )
        assert "p" in prediction["posterior_predictive"]

        second_path = tmp_path / "counterfactual.nc"
        loaded.save(str(second_path))
        reloaded = ConsiderationSetMixedLogit.load(str(second_path))

        _assert_loaded_model_matches(model, reloaded)

    def test_released_file_reports_missing_z_tilde(
        self,
        consideration_model_factory,
        hiring_df,
        Z_tilde,
        tmp_path,
        mock_pymc_sample,
    ):
        model = consideration_model_factory(_z_instrument_inputs("3d-named", Z_tilde))
        model.fit(random_seed=42)
        released = model.idata.copy(deep=True)
        fit_data = released["fit_data"].dataset.copy(deep=True)
        fit_data["Z_tilde"] = ("obs", np.arange(len(hiring_df)))
        columns = json.loads(fit_data.attrs["choice_data_columns"])
        fit_data.attrs["choice_data_columns"] = json.dumps([*columns, "Z_tilde"])
        released["fit_data"].dataset = fit_data
        released["fit_data"] = released["fit_data"].drop_nodes("_consideration")
        released.attrs["id"] = "0" * 16
        path = tmp_path / "released.nc"
        released.to_netcdf(str(path))

        with pytest.raises(ValueError, match="Z_tilde"):
            ConsiderationSetMixedLogit.load(str(path))
