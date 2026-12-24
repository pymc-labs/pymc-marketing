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
"""Tests for additive linear HSGP time-varying intercept support in MMM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.hsgp_kwargs import HSGPKwargs
from pymc_marketing.mmm import (
    HSGP,
    MMM,
    GeometricAdstock,
    HSGPPeriodic,
    LogisticSaturation,
    SoftPlusHSGP,
)
from pymc_marketing.mmm.hsgp import CovFunc
from pymc_marketing.mmm.tvp import create_hsgp_from_config
from pymc_marketing.serialization import serialization


@pytest.fixture
def simple_df() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 24
    dates = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    X = pd.DataFrame(
        {
            "date": dates,
            "channel_1": rng.uniform(0.1, 1.0, n),
            "channel_2": rng.uniform(0.1, 1.0, n),
        }
    )
    y = pd.Series(
        1.0 + 0.2 * np.cos(2 * np.pi * np.arange(n) / n) + rng.normal(0, 0.05, n),
        name="y",
    )
    return X, y


@pytest.fixture
def panel_df() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(123)
    n = 20
    dates = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    frames = []
    for idx, geo in enumerate(("geo_a", "geo_b")):
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "geo": geo,
                    "channel_1": rng.uniform(0.1, 1.0, n),
                    "channel_2": rng.uniform(0.1, 1.0, n),
                    "y": 0.5
                    + 0.2 * idx
                    + 0.1 * np.sin(2 * np.pi * np.arange(n) / n)
                    + rng.normal(0, 0.05, n),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    return df.drop(columns=["y"]), df["y"]


def _build_linear_hsgp(dims: tuple[str, ...], m: int = 12) -> HSGP:
    return HSGP(
        eta=Prior("Exponential", lam=1.0),
        ls=Prior("InverseGamma", mu=5.0, sigma=10.0),
        m=m,
        L=40.0,
        cov_func=CovFunc.Matern52,
        dims=dims,
        centered=False,
        drop_first=False,
        demeaned_basis=True,
    )


def _eval_intercept_components(
    mmm: MMM, baseline_value: float, coef_value: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate baseline, latent process, and total intercept at fixed RV values."""
    model = mmm.model
    ip = model.initial_point()
    replacements = {}
    for rv in model.free_RVs:
        val_var = model.rvs_to_values[rv]
        if rv.name == "intercept_baseline":
            replacements[rv] = np.full(
                ip[val_var.name].shape, baseline_value, dtype=float
            )
        elif rv.name.endswith("hsgp_coefs_offset"):
            replacements[rv] = np.full(ip[val_var.name].shape, coef_value, dtype=float)
        elif rv.name.endswith("_eta"):
            replacements[rv] = np.full(ip[val_var.name].shape, 1.0, dtype=float)
        elif rv.name.endswith("_ls"):
            replacements[rv] = np.full(ip[val_var.name].shape, 5.0, dtype=float)

    fn = pytensor.function(
        [],
        [
            model["intercept_baseline"].values,
            model["intercept_latent_process"].values,
            model["intercept_contribution"].values,
        ],
        givens=replacements,
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )
    return tuple(np.asarray(arr) for arr in fn())  # type: ignore[return-value]


class TestDefaultSoftPlusUnchanged:
    """Verify default multiplicative SoftPlusHSGP behavior is completely preserved."""

    def test_boolean_true_remains_multiplicative_softplus(self, simple_df) -> None:
        X, y = simple_df
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            model_config={"intercept_tvp_config": HSGPKwargs(m=12)},
        )
        mmm.build_model(X, y)

        assert "intercept_latent_process_f_mean" in mmm.model.named_vars
        assert mmm.frozen_deterministics == ["intercept_latent_process_f_mean"]

        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=2.0)
        np.testing.assert_allclose(total, baseline * latent)

    def test_explicit_softplus_hsgp_remains_multiplicative(self, simple_df) -> None:
        X, y = simple_df
        hsgp = SoftPlusHSGP.parameterize_from_data(X=np.arange(len(X)), dims=("date",))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )
        mmm.build_model(X, y)

        assert "intercept_latent_process_f_mean" in mmm.model.named_vars
        assert mmm.frozen_deterministics == ["intercept_latent_process_f_mean"]

        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=1.5)
        np.testing.assert_allclose(total, baseline * latent)


class TestAdditiveLinearHSGPIntercept:
    """Verify opt-in additive linear HSGP intercept behavior."""

    def test_linear_hsgp_builds_additive_graph(self, simple_df) -> None:
        X, y = simple_df
        hsgp = _build_linear_hsgp(dims=("date",))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )
        mmm.build_model(X, y)

        assert "intercept_latent_process" in mmm.model.named_vars
        assert "intercept_latent_process_f_mean" not in mmm.model.named_vars
        assert mmm.frozen_deterministics == []

        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=1.5)
        # Demeaned basis ensures latent process has zero time-mean
        assert np.abs(latent.mean()) < 1e-10
        np.testing.assert_allclose(total, baseline + latent)

    @pytest.mark.parametrize("hsgp_dims", [("date",), ("date", "geo")])
    def test_linear_hsgp_panel_dims(self, panel_df, hsgp_dims) -> None:
        X, y = panel_df
        hsgp = _build_linear_hsgp(dims=hsgp_dims)
        mmm = MMM(
            date_column="date",
            dims=("geo",),
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )
        mmm.build_model(X, y)

        assert mmm.frozen_deterministics == []
        assert mmm.model.named_vars_to_dims["intercept_contribution"] == (
            "date",
            "geo",
        )
        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=1.2)
        expected = baseline[None, :] + (latent[:, None] if latent.ndim == 1 else latent)
        np.testing.assert_allclose(total, expected)

    def test_no_pinch_singularity_at_zero_baseline(self, simple_df) -> None:
        """Linear additive HSGP keeps non-zero values and gradients at baseline=0."""
        X, y = simple_df
        mmm_add = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=_build_linear_hsgp(dims=("date",)),
        )
        mmm_add.build_model(X, y)

        mmm_mul = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            model_config={"intercept_tvp_config": HSGPKwargs(m=12)},
        )
        mmm_mul.build_model(X, y)

        # At intercept_baseline = 0: multiplicative collapses identically to 0,
        # whereas additive preserves the full HSGP signal.
        _, latent_add, total_add = _eval_intercept_components(
            mmm_add, baseline_value=0.0, coef_value=0.5
        )
        _, _, total_mul = _eval_intercept_components(
            mmm_mul, baseline_value=0.0, coef_value=0.5
        )
        assert np.max(np.abs(total_mul)) == 0.0
        assert np.max(np.abs(total_add)) > 1e-2
        np.testing.assert_allclose(total_add, latent_add)

        # Check the data-likelihood gradient d(log p(y | ...))/d(hsgp_coefs_offset)
        # at intercept_baseline = 0: under SoftPlusHSGP, y does not depend on HSGP
        # coefficients at baseline=0 so the likelihood gradient vanishes identically;
        # under additive HSGP, the likelihood gradient remains non-zero.
        def _likelihood_grad_norm_at_zero_baseline(mmm: MMM) -> float:
            model = mmm.model
            coef_rv = next(
                rv for rv in model.free_RVs if rv.name.endswith("hsgp_coefs_offset")
            )
            coef_val = model.rvs_to_values[coef_rv]
            loglik = model.logp(vars=model.observed_RVs)
            grad_loglik = pt.grad(loglik, coef_val)
            dloglik_fn = model.compile_fn(grad_loglik)
            point = model.initial_point()
            point["intercept_baseline"] = np.zeros_like(point["intercept_baseline"])
            point[coef_val.name] = np.full_like(point[coef_val.name], 0.5)
            return float(np.linalg.norm(dloglik_fn(point)))

        assert _likelihood_grad_norm_at_zero_baseline(mmm_mul) == pytest.approx(0.0)
        assert _likelihood_grad_norm_at_zero_baseline(mmm_add) > 1e-2

    def test_prior_and_posterior_predictive_in_and_out_of_sample(
        self, simple_df
    ) -> None:
        X, y = simple_df
        hsgp = _build_linear_hsgp(dims=("date",))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )

        # Prior predictive builds model and runs cleanly
        mmm.sample_prior_predictive(X, y, samples=10, random_seed=42)
        prior = mmm.idata.prior
        assert "intercept_contribution" in prior
        assert "intercept_latent_process" in prior
        np.testing.assert_allclose(
            prior["intercept_contribution"].values,
            prior["intercept_baseline"].values[..., None]
            + prior["intercept_latent_process"].values,
        )

        # Use prior draws as mock posterior to exercise sample_posterior_predictive
        # without slow MCMC sampling.
        mmm.idata = xr.DataTree.from_dict(
            {
                "posterior": prior,
                "constant_data": mmm.idata.constant_data,
            }
        )

        # In-sample posterior predictive
        pp_in = mmm.sample_posterior_predictive(
            X, extend_idata=False, combined=False, random_seed=42
        )
        assert pp_in["y"].sizes["date"] == len(X)

        # Out-of-sample future dates posterior predictive
        future_dates = pd.date_range(
            X["date"].iloc[-1] + pd.Timedelta(weeks=1), periods=4, freq="W-MON"
        )
        X_future = pd.DataFrame(
            {
                "date": future_dates,
                "channel_1": np.full(4, 0.5),
                "channel_2": np.full(4, 0.5),
            }
        )
        pp_oos = mmm.sample_posterior_predictive(
            X_future,
            extend_idata=False,
            combined=False,
            include_last_observations=True,
            random_seed=42,
        )
        assert pp_oos["y"].sizes["date"] == len(X_future)
        assert np.all(np.isfinite(pp_oos["y"].values))

    def test_hsgp_periodic_builds_additive_graph(self, simple_df) -> None:
        X, y = simple_df
        hsgp = HSGPPeriodic(
            scale=Prior("HalfNormal", sigma=1.0),
            ls=Prior("InverseGamma", alpha=2.0, beta=1.0),
            m=6,
            period=12.0,
            dims=("date",),
            demeaned_basis=True,
        )
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )
        mmm.build_model(X, y)

        assert mmm.frozen_deterministics == []
        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=0.0)
        np.testing.assert_allclose(total, baseline + latent)

    def test_linear_hsgp_save_load_roundtrip(self, simple_df, tmp_path) -> None:
        X, y = simple_df
        hsgp = _build_linear_hsgp(dims=("date",))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=hsgp,
        )
        mmm.sample_prior_predictive(X, y, samples=4, random_seed=42)
        mmm.idata = xr.DataTree.from_dict(
            {
                "posterior": mmm.idata.prior,
                "constant_data": mmm.idata.constant_data,
            }
        )
        mmm.idata.attrs = mmm.create_idata_attrs()

        path = tmp_path / "additive_hsgp_mmm.nc"
        mmm.save(path)
        loaded = MMM.load(path)

        assert type(loaded.time_varying_intercept) is HSGP
        assert loaded.time_varying_intercept.demeaned_basis is True
        assert loaded.time_varying_intercept.drop_first is False
        assert loaded.frozen_deterministics == []


class TestAdditiveConfigMode:
    """Verify opt-in additive mode via config and create_hsgp_from_config."""

    def test_create_hsgp_from_config_modes(self) -> None:
        X_arr = np.arange(30, dtype=float)
        X_da = xr.DataArray(X_arr, dims=("date",))

        # Default stays SoftPlusHSGP
        h_default = create_hsgp_from_config(
            X=X_da, dims="date", config=HSGPKwargs(m=12)
        )
        assert type(h_default) is SoftPlusHSGP
        assert h_default.demeaned_basis is False

        # HSGPKwargs with mode="additive" -> linear HSGP with demeaned_basis=True
        h_add_kwargs = create_hsgp_from_config(
            X=X_da, dims="date", config=HSGPKwargs(m=12, mode="additive")
        )
        assert type(h_add_kwargs) is HSGP
        assert h_add_kwargs.demeaned_basis is True
        assert h_add_kwargs.drop_first is False

        # Dict HSGPKwargs format with mode="additive"
        h_add_dict = create_hsgp_from_config(
            X=X_da, dims="date", config={"m": 12, "mode": "additive"}
        )
        assert type(h_add_dict) is HSGP
        assert h_add_dict.demeaned_basis is True

        # parameterize_from_data dict with mode="additive"
        h_add_pfd = create_hsgp_from_config(
            X=X_arr,
            dims="date",
            config={"ls_lower": 1.0, "ls_upper": 10.0, "mode": "additive"},
        )
        assert type(h_add_pfd) is HSGP
        assert h_add_pfd.demeaned_basis is True
        assert h_add_pfd.drop_first is False

        # Explicit hsgp_cls override
        h_cls = create_hsgp_from_config(
            X=X_da, dims="date", config=HSGPKwargs(m=12), hsgp_cls=HSGP
        )
        assert type(h_cls) is HSGP
        assert h_cls.demeaned_basis is True

    def test_invalid_mode_raises(self) -> None:
        X = np.arange(30, dtype=float)
        with pytest.raises(ValueError, match="Invalid HSGP mode"):
            create_hsgp_from_config(
                X=X, dims="date", config={"ls_lower": 1.0, "mode": "invalid"}
            )

    @pytest.mark.parametrize(
        "intercept_tvp_config",
        [
            pytest.param(HSGPKwargs(m=12, mode="additive"), id="hsgp_kwargs"),
            pytest.param({"m": 12, "mode": "additive"}, id="hsgp_kwargs_dict"),
            pytest.param(
                {"ls_lower": 1.0, "ls_upper": 10.0, "mode": "additive"},
                id="parameterize_from_data_dict",
            ),
        ],
    )
    def test_mmm_additive_mode_via_model_config(
        self, simple_df, intercept_tvp_config
    ) -> None:
        X, y = simple_df
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            model_config={"intercept_tvp_config": intercept_tvp_config},
        )
        mmm.build_model(X, y)

        assert "intercept_latent_process_f_mean" not in mmm.model.named_vars
        assert mmm.frozen_deterministics == []

        baseline, latent, total = _eval_intercept_components(mmm, baseline_value=0.0)
        assert np.max(np.abs(total)) > 1e-2
        np.testing.assert_allclose(total, baseline + latent)

    def test_media_tvp_rejects_additive_mode(self, simple_df) -> None:
        X, y = simple_df
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_media=True,
            model_config={"media_tvp_config": HSGPKwargs(m=12, mode="additive")},
        )
        with pytest.raises(ValueError, match="time_varying_intercept"):
            mmm.build_model(X, y)

    def test_hsgp_kwargs_mode_serialization_roundtrip(self) -> None:
        original = HSGPKwargs(m=32, mode="additive")
        data = serialization.serialize(original)
        restored = serialization.deserialize(data)
        assert restored == original
        assert restored.mode == "additive"

        # Legacy payloads without "mode" default to "multiplicative"
        legacy_payload = {k: v for k, v in data.items() if k != "mode"}
        restored_legacy = serialization.deserialize(legacy_payload)
        assert restored_legacy.mode == "multiplicative"

    def test_time_varying_media_custom_hsgp_frozen_deterministics(
        self, simple_df
    ) -> None:
        X, y = simple_df
        hsgp = _build_linear_hsgp(dims=("date",))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_media=hsgp,
        )
        mmm.build_model(X, y)
        assert mmm.frozen_deterministics == []
