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
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytest
from pymc_extras.prior import Prior
from scipy.stats import pearsonr

from pymc_marketing.pie import PIEModel
from pymc_marketing.serialization import serialization
from pymc_marketing.terms import Bart, Dot, Intercept, ModelTerm, Named, Transform

EXPECTED_COLUMNS = [
    "campaign_id",
    "objective",
    "vertical",
    "audience_type",
    "budget",
    "exposure_rate",
    "ctr",
    "avg_treated_outcome",
    "last_click_conversions_per_dollar",
    "measured_incrementality_per_dollar",
]

PRE = ["objective", "vertical", "budget", "audience_type"]
POST = [
    "exposure_rate",
    "ctr",
    "last_click_conversions_per_dollar",
    "avg_treated_outcome",
]


def generate_synthetic_rct_corpus(
    n_campaigns: int = 500,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a synthetic RCT corpus (linear DGP) for exercising PIEModel."""
    rng = np.random.default_rng(seed)

    objectives = np.array(["conversions", "traffic", "awareness"])
    verticals = np.array(["retail", "travel", "finance"])
    audience_types = np.array(["prospecting", "retargeting"])

    objective = rng.choice(objectives, size=n_campaigns)
    vertical = rng.choice(verticals, size=n_campaigns)
    audience_type = rng.choice(audience_types, size=n_campaigns)

    budget = rng.uniform(1_000, 100_000, size=n_campaigns)
    exposure_rate = rng.uniform(0.1, 0.9, size=n_campaigns)
    ctr = rng.uniform(0.01, 0.1, size=n_campaigns)
    avg_treated_outcome = rng.uniform(0.0, 5.0, size=n_campaigns)

    obj_oh = (objective[:, None] == objectives).astype(float)
    vert_oh = (vertical[:, None] == verticals).astype(float)
    aud_oh = (audience_type[:, None] == audience_types).astype(float)

    X_dgp = np.column_stack(
        [
            obj_oh,
            vert_oh,
            aud_oh,
            budget / 100_000,
            exposure_rate,
            ctr,
            avg_treated_outcome / 5.0,
        ]
    )

    betas = np.array(
        [0.30, -0.10, 0.20, 0.40, -0.20, 0.10, 0.50, -0.30, 0.20, 0.60, -0.10, 0.30]
    )

    tau_true = X_dgp @ betas
    y_observed = rng.normal(tau_true, scale=0.1)
    last_click = np.clip(
        0.2 + 0.65 * tau_true + rng.normal(0.0, scale=0.25, size=n_campaigns),
        0.0,
        None,
    )

    return pd.DataFrame(
        {
            "campaign_id": [f"c_{i:04d}" for i in range(n_campaigns)],
            "objective": objective,
            "vertical": vertical,
            "audience_type": audience_type,
            "budget": budget,
            "exposure_rate": exposure_rate,
            "ctr": ctr,
            "avg_treated_outcome": avg_treated_outcome,
            "last_click_conversions_per_dollar": last_click,
            "measured_incrementality_per_dollar": y_observed,
        }
    )


def read_bart_m(model: PIEModel) -> int:
    """Read the tree count wired into the model's BART RV."""
    bart_rv = next(r for r in model.model.free_RVs if r.name == "bart")
    for inp in bart_rv.owner.inputs:
        if not hasattr(inp, "eval"):
            continue
        out = inp.eval()
        if getattr(out, "ndim", 1) != 0:
            continue
        value = float(out)
        if value.is_integer() and 0 < value <= 256:
            return int(value)
    raise AssertionError("No tree count input found on the BART RV")


def test_synthetic_corpus_schema():
    """Generated corpus has the documented columns, dtypes, and value ranges."""
    df = generate_synthetic_rct_corpus(n_campaigns=50, seed=0)

    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 50

    for col in ("objective", "vertical", "audience_type"):
        assert not pd.api.types.is_numeric_dtype(df[col]), (
            f"{col} should be a string column"
        )

    assert (df["budget"] >= 1_000).all() and (df["budget"] <= 100_000).all()
    assert (df["exposure_rate"] >= 0.1).all() and (df["exposure_rate"] <= 0.9).all()
    assert (df["ctr"] >= 0.01).all() and (df["ctr"] <= 0.1).all()
    assert (df["avg_treated_outcome"] >= 0.0).all() and (
        df["avg_treated_outcome"] <= 5.0
    ).all()
    assert (df["last_click_conversions_per_dollar"] >= 0.0).all()

    assert set(df["objective"]).issubset({"conversions", "traffic", "awareness"})
    assert set(df["vertical"]).issubset({"retail", "travel", "finance"})
    assert set(df["audience_type"]).issubset({"prospecting", "retargeting"})


def test_synthetic_corpus_reproducible():
    """The same seed yields an identical corpus."""
    df1 = generate_synthetic_rct_corpus(n_campaigns=20, seed=7)
    df2 = generate_synthetic_rct_corpus(n_campaigns=20, seed=7)
    pd.testing.assert_frame_equal(df1, df2)


def test_synthetic_corpus_different_seeds():
    """Different seeds yield different incrementality labels."""
    df1 = generate_synthetic_rct_corpus(n_campaigns=20, seed=1)
    df2 = generate_synthetic_rct_corpus(n_campaigns=20, seed=2)
    assert not df1["measured_incrementality_per_dollar"].equals(
        df2["measured_incrementality_per_dollar"]
    )


@pytest.fixture(scope="module")
def small_corpus():
    """A 50-row corpus split into the feature matrix X and target y."""
    df = generate_synthetic_rct_corpus(n_campaigns=50, seed=42)
    X = df.drop(columns=["campaign_id", "measured_incrementality_per_dollar"])
    y = df["measured_incrementality_per_dollar"]
    return X, y


@pytest.fixture
def default_model():
    """Fresh PIEModel per test, since tests mutate it via build_model."""
    return PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
    )


def test_build_model(default_model, small_corpus):
    """build_model wires up the BART graph, sigma, and coords."""
    X, y = small_corpus
    default_model.build_model(X, y)

    model = default_model.model
    assert sorted(model.named_vars) == ["X", "bart", "mu", "sigma", "y", "y_obs"]

    assert "obs" in model.coords
    assert "feature" in model.coords
    assert list(model.coords["obs"]) == X.index.tolist()
    assert list(model.coords["feature"]) == PRE + POST


def test_dtype_categorical_detection(default_model, small_corpus):
    """Object-dtype columns get encoders; numeric columns do not."""
    X, y = small_corpus
    default_model.build_model(X, y)

    for col in ("objective", "vertical", "audience_type"):
        assert col in default_model._encoders, f"Expected encoder for {col}"

    for col in ("budget", "exposure_rate", "ctr"):
        assert col not in default_model._encoders, f"Unexpected encoder for {col}"


def test_string_dtype_feature_is_encoded(default_model, small_corpus):
    """Pandas StringDtype columns are detected as categorical and encoded."""
    X, y = small_corpus
    X_string = X.astype({"objective": "string"})
    assert isinstance(X_string["objective"].dtype, pd.StringDtype)

    default_model.build_model(X_string, y)

    assert "objective" in default_model._encoders, (
        "string-dtype column should have been label-encoded"
    )
    default_model._data_setter(X_string, y=None)


def test_model_config_override(small_corpus):
    """model_config overrides reach the built model."""
    X, y = small_corpus
    custom = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 50, "alpha": 0.9, "beta": 1.5},
            "sigma": Prior("HalfNormal", sigma=2.0),
        },
    )
    custom.build_model(X, y)
    assert custom.model_config["bart"]["m"] == 50
    assert custom.model_config["sigma"].parameters["sigma"] == 2.0


def test_feature_not_in_X_raises(small_corpus):
    """A declared feature absent from X raises ValueError."""
    X, y = small_corpus
    bad_model = PIEModel(
        pre_determined_features=["objective", "MISSING_FEATURE"],
        post_determined_features=POST,
    )
    with pytest.raises(ValueError, match="MISSING_FEATURE"):
        bad_model.build_model(X, y)


def test_negative_incrementality_is_allowed(default_model, small_corpus):
    """Negative incrementality values are accepted."""
    X, y = small_corpus
    y_with_negative_values = y - y.mean()
    default_model.build_model(X, y_with_negative_values)


def test_pymc_bart_missing_raises(small_corpus, monkeypatch):
    """build_model raises ImportError when pymc-bart is unavailable."""
    monkeypatch.setitem(sys.modules, "pymc_bart", None)

    import pymc_marketing.terms.bart as bart_module

    monkeypatch.setattr(bart_module, "pmb", None)

    model = PIEModel(pre_determined_features=PRE, post_determined_features=POST)
    X, y = small_corpus
    with pytest.raises(ImportError, match="pymc-marketing\\[pie\\]"):
        model.build_model(X, y)


def test_build_model_length_mismatch_raises(default_model, small_corpus):
    """Mismatched X and y lengths raise ValueError."""
    X, y = small_corpus
    with pytest.raises(ValueError, match="same length"):
        default_model.build_model(X, y.iloc[:-1])


def test_build_model_non_finite_y_raises(default_model, small_corpus):
    """Non-finite y raises ValueError."""
    X, y = small_corpus
    y_bad = y.copy()
    y_bad.iloc[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        default_model.build_model(X, y_bad)


def test_build_model_invalid_categorical_split_raises():
    """An invalid categorical_split raises ValueError at construction."""
    with pytest.raises(ValueError, match="categorical_split"):
        PIEModel(
            pre_determined_features=PRE,
            post_determined_features=POST,
            model_config={
                "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
                "sigma": Prior("HalfNormal", sigma=1.0),
                "categorical_split": "not_a_valid_choice",
            },
        )


def test_build_model_continuous_split_rules(small_corpus):
    """categorical_split='continuous' builds without error."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
            "categorical_split": "continuous",
        },
    )
    model.build_model(X, y)
    assert model.model_config["categorical_split"] == "continuous"


def test_partial_bart_override_raises(small_corpus):
    """A partial bart override raises a clear ValueError, not a bare KeyError."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={"bart": {"m": 50}},
    )
    with pytest.raises(ValueError, match="missing required keys"):
        model.build_model(X, y)


@pytest.mark.parametrize("response", ["constant", "linear", "mix"])
def test_bart_response_override(small_corpus, response):
    """Every supported BART response builds; an invalid one raises ValueError."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0, "response": response},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.build_model(X, y)

    bad = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0, "response": "nonsense"},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    with pytest.raises(ValueError, match="response"):
        bad.build_model(X, y)


def test_any_dataframe_library_builds_the_pandas_model(
    to_eager_backend, default_model, small_corpus
):
    """Non-pandas X goes through validation, build, fit_data and prediction data."""
    X, y = small_corpus
    X_native = to_eager_backend(X)

    X_valid, y_valid = default_model._validate_fit_inputs(X_native, y)
    default_model.build_model(X_valid, y_valid)
    fit_data = default_model.create_fit_data(X_valid, y_valid)
    default_model._data_setter(X_native)

    expected = PIEModel(
        pre_determined_features=default_model.pre_determined_features,
        post_determined_features=default_model.post_determined_features,
    )
    expected.build_model(X, y)
    np.testing.assert_array_equal(
        default_model.model["X"].get_value(), expected.model["X"].get_value()
    )
    assert set(fit_data.data_vars) == {*X.columns, default_model.output_var}
    prior = default_model.sample_prior_predictive(X_native, samples=5)
    assert prior[default_model.output_var].sizes["sample"] == 5


def test_lazy_X_is_rejected(to_lazy_backend, default_model, small_corpus):
    X, y = small_corpus
    X_lazy = to_lazy_backend(X)
    with pytest.raises(TypeError, match=r"Lazy frames .* are not supported"):
        default_model.fit(X_lazy, y)
    with pytest.raises(TypeError, match=r"Lazy frames .* are not supported"):
        default_model.sample_prior_predictive(X_lazy)
    # Also covers predict and predict_posterior, which share this path.
    with pytest.raises(TypeError, match=r"Lazy frames .* are not supported"):
        default_model.sample_posterior_predictive(X_lazy)


def test_extra_columns_in_X_are_ignored(small_corpus):
    """Columns outside the pre/post features are dropped, not trained on."""
    X, y = small_corpus
    model = PIEModel(pre_determined_features=PRE, post_determined_features=POST)
    X_extra = X.assign(campaign_note="ignore-me")

    model.build_model(X_extra, y)

    assert model._feature_columns == PRE + POST
    assert list(model.model.coords["feature"]) == PRE + POST
    assert "campaign_note" not in model._encoders


def test_output_var_conflict_in_X_raises(small_corpus):
    """fit rejects an X containing a column named like the target variable."""
    X, y = small_corpus
    model = PIEModel(pre_determined_features=PRE, post_determined_features=POST)
    X_conflict = X.assign(y=0.0)
    with pytest.raises(ValueError, match="conflicts with the target variable"):
        model.fit(X_conflict, y)


def test_unseen_categorical_raises(default_model, small_corpus):
    """An unseen category at predict time raises ValueError."""
    X, y = small_corpus
    default_model.build_model(X, y)

    X_bad = X.copy()
    X_bad.loc[X_bad.index[0], "objective"] = "UNSEEN_LEVEL"

    with pytest.raises(ValueError, match="objective"):
        default_model._data_setter(X_bad)


def test_data_setter_dummy_y_when_none(default_model, small_corpus):
    """_data_setter installs zeros for the observed y in predict mode."""
    X, y = small_corpus
    default_model.build_model(X, y)
    default_model._data_setter(X, y=None)
    y_obs_value = default_model.model["y_obs"].get_value()
    np.testing.assert_array_equal(y_obs_value, np.zeros(len(X)))


def test_data_setter_requires_training_feature_schema(default_model, small_corpus):
    """_data_setter requires the training features and ignores extra columns."""
    X, y = small_corpus
    default_model.build_model(X, y)

    with pytest.raises(ValueError, match=r"missing.*budget"):
        default_model._data_setter(X.drop(columns=["budget"]))

    default_model._data_setter(X.assign(extra_feature=1.0), y=None)


def test_data_setter_reorders_columns_to_training_order(default_model, small_corpus):
    """_data_setter tolerates columns supplied in a different order."""
    X, y = small_corpus
    default_model.build_model(X, y)

    default_model._data_setter(X[list(reversed(X.columns))], y=None)


def test_data_setter_with_y_rescales(default_model, small_corpus):
    """A y passed to _data_setter is divided by _target_scale."""
    X, y = small_corpus
    default_model.build_model(X, y)

    X_new = X.iloc[:5].copy()
    y_new = y.iloc[:5]
    default_model._data_setter(X_new, y=y_new)

    y_obs_value = default_model.model["y_obs"].get_value()
    expected = y_new.to_numpy() / default_model._target_scale
    np.testing.assert_allclose(y_obs_value, expected)


def test_data_setter_y_length_mismatch_raises(default_model, small_corpus):
    """Mismatched X and y lengths raise ValueError in _data_setter."""
    X, y = small_corpus
    default_model.build_model(X, y)
    with pytest.raises(ValueError, match="same length"):
        default_model._data_setter(X.iloc[:5], y=y.iloc[:4])


def test_data_setter_non_finite_y_raises(default_model, small_corpus):
    """Non-finite y raises ValueError in _data_setter."""
    X, y = small_corpus
    default_model.build_model(X, y)
    y_bad = y.iloc[:5].copy()
    y_bad.iloc[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        default_model._data_setter(X.iloc[:5], y=y_bad)


def test_sample_posterior_predictive_unscaled(small_corpus):
    """Posterior predictive draws are returned in the original target scale."""
    X, y = small_corpus
    y_big = y * 1000.0
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X, y_big, draws=10, tune=5, chains=1, random_seed=0)

    preds = model.sample_posterior_predictive(X)

    pred_max = float(abs(preds["y"]).max())
    stored_max = float(abs(model.idata.posterior_predictive["y"]).max())
    assert pred_max > 100, f"Predictions look scaled: pred_max={pred_max:.4f}"
    assert stored_max > 100, (
        f"Stored idata predictions look scaled: stored_max={stored_max:.4f}"
    )


def test_sample_posterior_predictive_supports_new_obs_count(small_corpus):
    """Prediction works for an observation count different from training."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X, y, draws=10, tune=5, chains=1, random_seed=0)

    X_new = X.iloc[:7].copy()
    preds = model.sample_posterior_predictive(X_new, extend_idata=False)

    assert preds["y"].sizes["obs"] == len(X_new)
    assert list(preds["y"].coords["obs"].values) == X_new.index.tolist()


def test_save_load_roundtrip(small_corpus, tmp_path):
    """A saved model reloads with its config and predicts."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X, y, draws=10, tune=5, chains=1, random_seed=0)

    fname = str(tmp_path / "pie_model")
    model.save(fname)

    loaded = PIEModel.load(fname)

    assert loaded.pre_determined_features == PRE
    assert loaded.post_determined_features == POST
    assert loaded.target_column == "y"
    assert abs(loaded._target_scale - model._target_scale) < 1e-6

    preds = loaded.sample_posterior_predictive(X)
    assert preds["y"].sizes["obs"] == len(X)


def test_predict_returns_unscaled_means(small_corpus):
    """predict returns means in the original target scale."""
    X, y = small_corpus
    y_big = y * 1000.0
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X, y_big, draws=10, tune=5, chains=1, random_seed=0)

    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert abs(preds).max() > 100, (
        f"predict() looks scaled: max(|preds|)={abs(preds).max():.4f}"
    )


def test_predict_posterior_returns_unscaled_draws(small_corpus):
    """predict_posterior returns draws in the original target scale."""
    X, y = small_corpus
    y_big = y * 1000.0
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X, y_big, draws=10, tune=5, chains=1, random_seed=0)

    draws = model.predict_posterior(X, extend_idata=False)

    assert draws.sizes["obs"] == len(X)
    assert float(abs(draws).max()) > 100, (
        f"predict_posterior looks scaled: max={float(abs(draws).max()):.4f}"
    )


def test_partial_model_config_override(small_corpus):
    """Omitted top-level model_config keys fall back to defaults."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={"bart": {"m": 25, "alpha": 0.95, "beta": 2.0}},
    )
    assert model.model_config["bart"]["m"] == 25

    assert isinstance(model.model_config["sigma"], Prior)
    assert model.model_config["sigma"].distribution == "HalfNormal"
    assert model.model_config["sigma"].parameters["sigma"] == 1.0

    assert model.model_config["categorical_split"] == "onehot"

    model.build_model(X, y)


@pytest.mark.slow
def test_fit_recovers_known_effects():
    """Predictions correlate with held-out incrementality and match its scale."""
    df = generate_synthetic_rct_corpus(n_campaigns=200, seed=0)
    split = 150
    train = df.iloc[:split]
    test = df.iloc[split:]

    X_train = train.drop(columns=["campaign_id", "measured_incrementality_per_dollar"])
    y_train = train["measured_incrementality_per_dollar"]
    X_test = test.drop(columns=["campaign_id", "measured_incrementality_per_dollar"])
    y_test = test["measured_incrementality_per_dollar"].values

    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 100, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0),
        },
    )
    model.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=0)

    preds = model.sample_posterior_predictive(X_test, extend_idata=False)
    pred_mean = preds["y"].mean(dim="sample").values

    r, _ = pearsonr(pred_mean, y_test)
    assert r > 0.5, f"Expected Pearson r > 0.5, got r={r:.3f}"

    mean_abs_pred = float(np.abs(pred_mean).mean())
    assert 0.05 < mean_abs_pred < 10.0, (
        f"Predictions off the expected scale: mean|pred|={mean_abs_pred:.4f}"
    )


@pytest.mark.parametrize("legacy_key", ["dist", "distribution"])
def test_pie_model_rejects_legacy_dict_prior(legacy_key) -> None:
    """A legacy dict-format prior gets the migration hint at construction.

    `PIEModel.__init__` passes `model_config` straight to `super().__init__`,
    which never calls `parse_model_config`. Without an explicit call the dict
    survives init and fails much later with an opaque error.
    """
    from pymc_marketing.model_config import ModelConfigError

    with pytest.raises(ModelConfigError, match=r"use pymc_extras\.prior\.Prior"):
        PIEModel(
            pre_determined_features=PRE,
            post_determined_features=POST,
            model_config={"sigma": {legacy_key: "HalfNormal", "kwargs": {"sigma": 1}}},
        )


def test_pie_model_default_config_parses() -> None:
    """The defaults survive `parse_model_config` untouched."""
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
    )

    assert isinstance(model.model_config["sigma"], Prior)
    assert model.model_config["bart"]["m"] == 200
    assert model.model_config["categorical_split"] == "onehot"


def test_linear_mean_function_via_recipe(small_corpus):
    """A Dot recipe in model_config['mu'] swaps BART for plain linear regression."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Dot(
                var_name="X", name="mu_coef", prior=Prior("Normal", dims="feature")
            ),
        },
    )
    model.build_model(X, y)
    assert model.model["mu_coef"] is not None
    assert "bart" not in model.model.named_vars


def test_linear_recipe_fit_and_predict(small_corpus):
    """The linear (Dot) recipe fits and predicts without pymc-bart."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Dot(
                var_name="X", name="mu_coef", prior=Prior("Normal", dims="feature")
            ),
        },
    )
    model.fit(X, y, draws=10, tune=5, chains=1, random_seed=0)
    X_new = X.iloc[:20].reset_index(drop=True)
    preds = model.predict(X_new)
    assert len(preds) == 20
    assert not np.isnan(preds).any()


def test_custom_bart_recipe(small_corpus):
    """A live Bart recipe in model_config['mu'] is honored."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Bart(
                var_name="X",
                y_name="y_obs",
                m=10,
                split_rules=["ContinuousSplit"] * len(PRE + POST),
                name="bart",
            ),
        },
    )
    model.build_model(X, y)
    assert "bart" in model.model.named_vars
    # The recipe, not the default (m=200), must reach the graph.
    assert read_bart_m(model) == 10


def test_mu_recipe_serialized_dict(small_corpus):
    """A serialized term dict in model_config['mu'] is deserialized."""
    X, y = small_corpus
    bart = Bart(
        var_name="X",
        y_name="y_obs",
        m=10,
        split_rules=[
            "OneHotSplit" if col in PRE else "ContinuousSplit" for col in PRE + POST
        ],
        name="bart",
    )
    recipe = bart.to_dict()
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={"sigma": Prior("HalfNormal", sigma=1.0), "mu": recipe},
    )
    model.build_model(X, y)
    assert "bart" in model.model.named_vars
    # The recipe, not the default (m=200), must reach the graph.
    assert read_bart_m(model) == 10


def test_mu_recipe_dict_without_type_raises(small_corpus):
    """A plain dict without '__type__' in model_config['mu'] raises ValueError."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={"sigma": Prior("HalfNormal", sigma=1.0), "mu": {"m": 10}},
    )
    with pytest.raises(ValueError, match="serialized term dict"):
        model.build_model(X, y)


@serialization.register
@dataclass(kw_only=True)
class PlainMean(ModelTerm):
    """Test-only mean term that deliberately returns a plain tensor.

    Mimics a non-dims-native PyMC op: the free scale is a plain scalar and
    the output is a plain ``(obs,)`` tensor built from the shared data.
    Registered so a fit's ``create_idata_attrs`` write-side check accepts
    it as a ``mu`` recipe.
    """

    var_name: str
    name: str = "plain_scale"

    def to_dict(self):
        return {"var_name": self.var_name, "name": self.name}

    @classmethod
    def from_dict(cls, data):
        return cls(var_name=data["var_name"], name=data.get("name", "plain_scale"))

    def get_coords(self, ds):
        return {
            dim: ds[self.var_name].coords[dim].values.tolist()
            for dim in ds[self.var_name].dims
        }

    def register_data(self, ds):
        model = pm.modelcontext(None)
        if self.var_name not in model:
            pmd.Data(self.var_name, ds[self.var_name])

    def set_data(self, ds, model=None):
        if self.var_name in ds:
            da = ds[self.var_name]
            coords = {d: ds[d].values for d in da.dims if d in ds.coords}
            pm.set_data({self.var_name: da.values}, model=model, coords=coords)

    def create_variable(self):
        model = pm.modelcontext(None)
        x = model[self.var_name]
        scale = Prior("Normal").create_variable(self.name)
        return pt.mean(x.values, axis=1) * scale


def test_plain_tensor_recipe_is_lifted_to_obs_dims(small_corpus):
    """A custom term returning a plain tensor works as the mean function.

    ``build_model`` lifts the plain output with ``pmd.as_xtensor`` into the
    ``obs`` dims, so a non-dims-native term needs no dims plumbing.
    """
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": PlainMean(var_name="X"),
        },
    )
    model.build_model(X, y)

    mu = model.model["mu"]
    assert tuple(mu.dims) == ("obs",)
    assert "plain_scale" in model.model.named_vars


def test_plain_tensor_recipe_fit_and_predict(small_corpus):
    """The plain-tensor recipe fits and predicts out of sample."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": PlainMean(var_name="X"),
        },
    )
    model.fit(X, y, draws=10, tune=5, chains=1, random_seed=0)
    X_new = X.iloc[:20].reset_index(drop=True)
    preds = model.predict(X_new)
    assert len(preds) == 20
    assert not np.isnan(preds).any()


def test_dimensional_sigma_prior_builds_on_default_path(small_corpus):
    """A sigma prior carrying dims builds again on the default BART path."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "bart": {"m": 10, "alpha": 0.95, "beta": 2.0},
            "sigma": Prior("HalfNormal", sigma=1.0, dims="obs"),
        },
    )
    model.build_model(X, y)
    sigma = model.model["sigma"]
    assert sigma.eval().shape == y.shape


def test_mu_recipe_key_is_ignored_without_warning(small_corpus):
    """model_config['mu'] is a declared key: no 'not used' warning."""
    import warnings

    X, y = small_corpus
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = PIEModel(
            pre_determined_features=PRE,
            post_determined_features=POST,
            model_config={
                "sigma": Prior("HalfNormal", sigma=1.0),
                "mu": Dot(
                    var_name="X", name="mu_coef", prior=Prior("Normal", dims="feature")
                ),
            },
        )
        model.build_model(X, y)


def test_unregistered_recipe_rejected_at_construction():
    """An unregistered 'mu' recipe fails at __init__, not after sampling."""
    from pymc_marketing.terms import ModelTerm

    class Unregistered(ModelTerm):
        def get_coords(self, ds):
            return {}

    with pytest.raises(KeyError, match="Unregistered"):
        PIEModel(
            pre_determined_features=PRE,
            post_determined_features=POST,
            model_config={
                "sigma": Prior("HalfNormal", sigma=1.0),
                "mu": Unregistered(),
            },
        )


def test_sum_composition_recipe(small_corpus):
    """A Sum composition (Intercept + Bart) is accepted as the mean."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Intercept(name="intercept")
            + Bart(
                var_name="X",
                y_name="y_obs",
                m=10,
                split_rules=["ContinuousSplit"] * len(PRE + POST),
                name="bart",
            ),
        },
    )
    model.build_model(X, y)
    assert "intercept" in model.model.named_vars
    assert "bart" in model.model.named_vars
    assert model._recipe_sample_vars == ["bart"]


def test_registered_bart_recipe_is_serializable(small_corpus):
    """A registered Bart recipe in model_config serializes with __type__."""
    from pymc_marketing.serialization import serialization

    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Bart(
                var_name="X",
                y_name="y_obs",
                m=10,
                split_rules=[
                    "OneHotSplit" if col in PRE else "ContinuousSplit"
                    for col in PRE + POST
                ],
                name="bart",
            ),
        },
    )
    recipe = serialization.serialize(model.model_config["mu"])
    assert "__type__" in recipe
    assert recipe["__type__"] == "pymc_marketing.terms.bart.Bart"


def test_save_load_roundtrip_linear_recipe(small_corpus, tmp_path):
    """A linear (Dot) recipe fits, saves, loads, and still predicts."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Dot(
                var_name="X", name="mu_coef", prior=Prior("Normal", dims="feature")
            ),
        },
    )
    model.fit(X, y, draws=10, tune=5, chains=1, random_seed=0)

    fname = tmp_path / "linear_model.nc"
    model.save(fname)
    loaded = PIEModel.load(fname)

    assert loaded._feature_columns == model._feature_columns
    X_new = X.iloc[:10].reset_index(drop=True)
    preds = loaded.predict(X_new)
    assert not np.isnan(np.asarray(preds)).any()


def test_transform_wrapped_bart_recipe_keeps_sample_vars(small_corpus):
    """sample_vars survive a Transform-wrapped recipe."""
    import pytensor.xtensor as ptx

    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Transform(
                Bart(
                    var_name="X",
                    y_name="y_obs",
                    m=10,
                    split_rules=["ContinuousSplit"] * len(PRE + POST),
                    name="bart",
                ),
                func=ptx.math.exp,
            ),
        },
    )
    model.build_model(X, y)
    assert model._recipe_sample_vars == ["bart"]


def test_named_wrapped_bart_recipe_keeps_sample_vars(small_corpus):
    """sample_vars survive a Named-wrapped recipe."""
    X, y = small_corpus
    model = PIEModel(
        pre_determined_features=PRE,
        post_determined_features=POST,
        model_config={
            "sigma": Prior("HalfNormal", sigma=1.0),
            "mu": Named(
                "f",
                Bart(
                    var_name="X",
                    y_name="y_obs",
                    m=10,
                    split_rules=["ContinuousSplit"] * len(PRE + POST),
                    name="bart",
                ),
            ),
        },
    )
    model.build_model(X, y)
    assert model._recipe_sample_vars == ["bart"]


# Deliberate exercise of deprecated or experimental paths trips these
# warnings in most tests here; the warnings themselves are asserted
# explicitly where they are the subject of a test.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:Options linear and mix are experimental:UserWarning"
    ),
]
