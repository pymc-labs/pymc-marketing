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
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.clv import ParetoGGGModel
from pymc_marketing.clv.models.pareto_ggg import _simulate_future_purchases
from tests.clv.conftest import set_model_fit


def simulate_customers(k, lam, mu, T, future_t, rng):
    """Simulate customers from their first purchase on, with a holdout period."""
    n = len(k)
    end = np.minimum(rng.exponential(1 / mu), T + future_t)
    frequency, recency, litt, holdout = (np.zeros(n) for _ in range(4))
    time, active = np.zeros(n), np.arange(n)
    while active.size:
        wait = rng.gamma(k[active], 1 / (k[active] * lam[active]))
        time_next = time[active] + wait
        keep = time_next <= end[active]
        active, time_next, wait = active[keep], time_next[keep], wait[keep]
        observed = time_next <= T[active]
        frequency[active[observed]] += 1
        recency[active[observed]] = time_next[observed]
        litt[active[observed]] += np.log(wait[observed])
        holdout[active[~observed]] += 1
        time[active] = time_next
    data = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "frequency": frequency,
            "recency": recency,
            "T": T,
            "litt": litt,
        }
    )
    return data, holdout


def prob_alive(k, lam, mu, elapsed):
    """P(alive) by numerical integration over the dropout time."""
    from scipy import integrate, stats

    survive = stats.gamma(k, scale=1 / (k * lam)).sf
    alive = np.exp(-mu * elapsed) * survive(elapsed)
    churned, _ = integrate.quad(
        lambda tau: mu * np.exp(-mu * tau) * survive(tau), 0, elapsed
    )
    return alive / (alive + churned)


class TestParetoGGGModel:
    @classmethod
    def setup_class(cls):
        cls.rng = np.random.default_rng(34)
        cls.N = 50
        cls.chains, cls.draws = 2, 400
        cls.k_true = cls.rng.gamma(4, 0.5, cls.N) + 0.2
        cls.lam_true = cls.rng.gamma(2, 0.1, cls.N) + 0.01
        cls.mu_true = cls.rng.gamma(2, 0.01, cls.N) + 0.002
        cls.data, _ = simulate_customers(
            cls.k_true,
            cls.lam_true,
            cls.mu_true,
            T=np.full(cls.N, 40.0),
            future_t=0.0,
            rng=cls.rng,
        )

        # A posterior that puts all its mass on the true customer-level parameters
        cls.model = ParetoGGGModel()
        cls.model.build_model(cls.data)

        def customer_draws(values):
            return (
                ("chain", "draw", "customer_id"),
                np.broadcast_to(values, (cls.chains, cls.draws, cls.N)).copy(),
            )

        posterior = xr.Dataset(
            {
                "regularity": customer_draws(cls.k_true),
                "purchase_rate": customer_draws(cls.lam_true),
                "dropout": customer_draws(cls.mu_true),
            },
            coords={"customer_id": cls.data["customer_id"].to_numpy()},
        )
        set_model_fit(cls.model, posterior)

    def test_model(self):
        assert set(self.model.model_config) == {
            "regularity",
            "purchase_rate",
            "dropout",
        }
        assert [rv.name for rv in self.model.model.free_RVs] == [
            "regularity_alpha",
            "regularity_beta",
            "regularity",
            "purchase_rate_alpha",
            "purchase_rate_beta",
            "purchase_rate",
            "dropout_alpha",
            "dropout_beta",
            "dropout",
        ]

        # the likelihood takes each customer's parameters as given, so the
        # heterogeneity does not have to be Gamma
        custom = Prior(
            "LogNormal", mu=0, sigma=Prior("HalfNormal", sigma=1), dims="customer_id"
        )
        model = ParetoGGGModel(model_config={"regularity": custom})
        model.build_model(self.data)

        assert model.model_config["regularity"] == custom
        assert [rv.name for rv in model.model.free_RVs][:2] == [
            "regularity_sigma",
            "regularity",
        ]
        assert [rv.name for rv in model.model.observed_RVs] == ["recency_frequency"]
        assert model.model.coords["obs_var"] == ("recency", "frequency", "litt")
        logp = model.model.compile_logp()(model.model.initial_point())
        assert np.isfinite(logp)

    def test_prior_without_customer_dims_raises(self):
        model = ParetoGGGModel(
            model_config={"dropout": Prior("Gamma", alpha=1, beta=20)}
        )
        with pytest.raises(ValueError, match="'dropout' in model_config must have"):
            model.build_model(self.data)
        # a half-built model would be fit as it is on the next call
        assert not hasattr(model, "model")
        # the failed build keeps no data for a later fit to build from
        with pytest.raises(ValueError, match="data is required"):
            model.fit()
        with pytest.raises(ValueError, match="'dropout' in model_config must have"):
            model.fit(self.data)

    @pytest.mark.parametrize(
        "missing_column", ["customer_id", "frequency", "recency", "T", "litt"]
    )
    def test_missing_cols(self, missing_column):
        with pytest.raises(ValueError, match="missing"):
            ParetoGGGModel().build_model(self.data.drop(columns=missing_column))

    def test_invalid_litt(self):
        data = self.data.copy()
        data.loc[0, "litt"] = np.nan
        with pytest.raises(ValueError, match="missing or infinite"):
            ParetoGGGModel().build_model(data)

        data = self.data.copy()
        no_repeat = data["frequency"].idxmin()
        data.loc[no_repeat, ["frequency", "recency", "litt"]] = [0, 0, 1.5]
        with pytest.raises(ValueError, match="litt must be 0"):
            ParetoGGGModel().build_model(data)

    def test_customer_id_error(self):
        data = self.data.assign(customer_id=0)
        with pytest.raises(ValueError, match="duplicate entries"):
            ParetoGGGModel().build_model(data)

    def test_map_fit_raises(self):
        with pytest.raises(ValueError, match="method='map'"):
            ParetoGGGModel().fit(self.data, method="map")

    def test_model_repr(self):
        assert "Pareto/GGG" in repr(self.model)
        assert "ParetoGGG" in repr(self.model)

    def test_expected_probability_alive(self):
        res = self.model.expected_probability_alive()
        assert res.dims == ("chain", "draw", "customer_id")
        assert res.shape == (self.chains, self.draws, self.N)

        elapsed = (self.data["T"] - self.data["recency"]).to_numpy()
        expected = [
            prob_alive(*args)
            for args in zip(
                self.k_true, self.lam_true, self.mu_true, elapsed, strict=True
            )
        ]
        np.testing.assert_allclose(res.mean(("chain", "draw")), expected, rtol=1e-6)

    def test_expected_probability_alive_future_t(self):
        now = self.model.expected_probability_alive()
        later = self.model.expected_probability_alive(future_t=10)
        np.testing.assert_allclose(
            later.mean(("chain", "draw")),
            now.mean(("chain", "draw")) * np.exp(-self.mu_true * 10),
        )
        from_column = self.model.expected_probability_alive(
            self.data.assign(future_t=10)
        )
        xr.testing.assert_allclose(later, from_column)

    def test_predictions_for_subset(self):
        subset = self.data.iloc[[7, 3, 11]]
        res = self.model.expected_probability_alive(subset)
        full = self.model.expected_probability_alive()
        assert res["customer_id"].to_numpy().tolist() == [7, 3, 11]
        xr.testing.assert_allclose(res, full.sel(customer_id=[7, 3, 11]))

    def test_future_t_series_is_taken_in_order(self):
        subset = self.data.iloc[[7, 3, 11]]
        future_t = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
        res = self.model.expected_probability_alive(subset, future_t=future_t)
        expected = self.model.expected_probability_alive(
            subset, future_t=np.array([1.0, 2.0, 3.0])
        )
        assert np.isfinite(res).all()
        xr.testing.assert_allclose(res, expected)

    @pytest.mark.parametrize("column", ["frequency", "recency", "T", "litt"])
    def test_predictions_from_changed_data_raise(self, column):
        changed = self.data.iloc[[7, 3, 11]].copy()
        changed[column] = changed[column] + 1.0
        with pytest.raises(ValueError, match="differs from the data the model was"):
            self.model.expected_probability_alive(changed)

    def test_predictions_for_unknown_customer(self):
        new = pd.DataFrame({"customer_id": [3, 10_000]})
        with pytest.raises(ValueError, match="only predict for customers"):
            self.model.expected_probability_alive(new)
        with pytest.raises(ValueError, match="only predict for customers"):
            self.model.expected_purchases(new, future_t=5)

    def test_expected_purchases(self):
        with pytest.raises(ValueError, match="future_t is required"):
            self.model.expected_purchases()

        res = self.model.expected_purchases(future_t=20, random_seed=1)
        assert res.dims == ("chain", "draw", "customer_id")
        assert res.shape == (self.chains, self.draws, self.N)
        assert (res >= 0).all()
        xr.testing.assert_equal(
            res, self.model.expected_purchases(future_t=20, random_seed=1)
        )

        # no purchases without time, and none for customers that are surely gone
        assert (self.model.expected_purchases(future_t=0) == 0).all()
        p_alive = self.model.expected_probability_alive().mean(("chain", "draw"))
        gone = (p_alive < 1e-6).to_numpy()
        assert (res.mean(("chain", "draw")).to_numpy()[gone] == 0).all()

    def test_save_load(self, tmp_path):
        self.model.save(tmp_path / "pareto_ggg.nc")
        loaded = ParetoGGGModel.load(tmp_path / "pareto_ggg.nc")
        assert loaded.model_config == self.model.model_config
        pd.testing.assert_frame_equal(
            loaded.data.reset_index(drop=True), self.data, check_names=False
        )
        xr.testing.assert_allclose(
            loaded.expected_probability_alive(),
            self.model.expected_probability_alive(),
        )

    def test_build_model_from_dataset(self):
        model = ParetoGGGModel()
        model.build_model(self.data.set_index("customer_id").to_xarray())
        pd.testing.assert_frame_equal(model.data, self.data)

    def test_dataset_with_rfm_variable_as_coordinate(self):
        # An RFM variable carried as a coordinate rather than a data
        # variable: building works, so saving must not fail when the
        # modeling dataset is merged into the fit_data group.
        ds = xr.Dataset(
            data_vars={
                c: ("customer_id", self.data[c])
                for c in ["frequency", "recency", "litt"]
            },
            coords={
                "customer_id": self.data["customer_id"],
                "T": ("customer_id", self.data["T"]),
            },
        )
        model = ParetoGGGModel()
        model.build_model(ds)
        fit_data = model.create_fit_data_group()
        # The coordinate form is preserved, so the saved dataset
        # reloads as the dataset the model was built from.
        assert "T" in fit_data.coords
        xr.testing.assert_equal(fit_data["T"], ds["T"])

    def test_dataset_with_indexed_rfm_coordinate(self):
        # Same, with the RFM coordinate also an index (set_xindex).
        ds = xr.Dataset(
            data_vars={
                c: ("customer_id", self.data[c])
                for c in ["frequency", "recency", "litt"]
            },
            coords={
                "customer_id": self.data["customer_id"],
                "T": ("customer_id", self.data["T"]),
            },
        ).set_xindex("T")
        model = ParetoGGGModel()
        model.build_model(ds)
        fit_data = model.create_fit_data_group()
        assert "T" in fit_data.xindexes
        xr.testing.assert_equal(fit_data["T"], ds["T"])

    def test_dataset_with_missing_rfm_coordinate_value(self):
        # A missing value in the RFM coordinate compares unequal to
        # itself under ==, but must not stop the save merge.
        t = self.data["T"].to_numpy(dtype=float, copy=True)
        t[1] = np.nan
        ds = xr.Dataset(
            data_vars={
                c: ("customer_id", self.data[c])
                for c in ["frequency", "recency", "litt"]
            },
            coords={"customer_id": self.data["customer_id"], "T": ("customer_id", t)},
        )
        model = ParetoGGGModel()
        model.build_model(ds)
        fit_data = model.create_fit_data_group()
        assert "T" in fit_data.coords
        xr.testing.assert_equal(fit_data["T"], ds["T"])

    @pytest.mark.parametrize(
        "change, match",
        [
            (lambda ds: ds.drop_vars("litt"), r"missing the variables \['litt'\]"),
            (lambda ds: ds.assign(T=40.0), "'T' variable of the dataset must have"),
            (lambda ds: ds.drop_vars("customer_id"), "'customer_id' coordinate"),
        ],
    )
    def test_build_model_from_invalid_dataset(self, change, match):
        ds = change(self.data.set_index("customer_id").to_xarray())
        with pytest.raises(ValueError, match=match):
            ParetoGGGModel().build_model(ds)

    def test_predictions_from_dataset(self):
        subset = (
            self.data.set_index("customer_id").to_xarray().isel(customer_id=[7, 3, 11])
        )
        xr.testing.assert_allclose(
            self.model.expected_probability_alive(subset),
            self.model.expected_probability_alive(self.data.iloc[[7, 3, 11]]),
        )
        # one future_t for all customers
        xr.testing.assert_allclose(
            self.model.expected_probability_alive(subset.assign(future_t=10)),
            self.model.expected_probability_alive(subset, future_t=10),
        )
        xr.testing.assert_equal(
            self.model.expected_purchases(subset.assign(future_t=10), random_seed=1),
            self.model.expected_purchases(subset, future_t=10, random_seed=1),
        )

        with pytest.raises(ValueError, match="only predict for customers"):
            self.model.expected_probability_alive(
                xr.Dataset(coords={"customer_id": [3, 10_000]})
            )
        with pytest.raises(ValueError, match="'customer_id' coordinate"):
            self.model.expected_probability_alive(subset.drop_vars("customer_id"))

    def test_fit_save_load_dataset(self, tmp_path):
        ds = self.data.set_index("customer_id").to_xarray()
        # data the model does not use yet, such as covariates for terms
        ds["covariate_data"] = (
            ("customer_id", "covariate"),
            np.random.default_rng(0).normal(size=(self.N, 2)),
        )
        ds = ds.assign_coords(covariate=["age", "income"])

        model = ParetoGGGModel()
        model.build_model(ds)
        with pytest.raises(ValueError, match="built with different data"):
            model.fit(ds.isel(customer_id=slice(1, None)), method="advi")
        model.fit(ds, method="advi", n=50, draws=10, progressbar=False, random_seed=1)
        model.save(tmp_path / "pareto_ggg.nc")
        loaded = ParetoGGGModel.load(tmp_path / "pareto_ggg.nc")

        assert loaded.model_config == model.model_config
        xr.testing.assert_equal(loaded._modeling_data, ds)
        xr.testing.assert_allclose(
            loaded.expected_probability_alive(), model.expected_probability_alive()
        )

        loaded.save(tmp_path / "again.nc")
        xr.testing.assert_equal(
            ParetoGGGModel.load(tmp_path / "again.nc")._modeling_data, ds
        )


def test_simulated_purchases_match_pareto_nbd_expectation():
    """For k = 1 the expected number of purchases has a closed form."""
    n = 400_000
    for elapsed, lam, mu, future_t in [
        (10.0, 0.2, 0.05, 40.0),
        (2.0, 1.5, 0.002, 10.0),
    ]:
        draws = _simulate_future_purchases(
            np.ones(n), lam, mu, elapsed, future_t, np.random.default_rng(1)
        )
        p_alive = prob_alive(1.0, lam, mu, elapsed)
        expected = p_alive * lam / mu * -np.expm1(-mu * future_t)
        assert abs(draws.mean() - expected) < 4 * draws.std() / np.sqrt(n)


@pytest.mark.parametrize("k", [0.4, 3.0, 8.0])
def test_simulated_purchases_match_forward_simulation(k):
    """Holdout purchases of simulated customers and predictions given only their
    calibration data have the same distribution, for regular and irregular timing."""
    rng = np.random.default_rng(3)
    n = 200_000
    params = np.full(n, k), np.full(n, 0.15), np.full(n, 0.03)
    data, holdout = simulate_customers(
        *params, T=np.full(n, 40.0), future_t=30.0, rng=rng
    )
    elapsed = (data["T"] - data["recency"]).to_numpy()
    predicted = _simulate_future_purchases(*params, elapsed, 30.0, rng)

    # by time since the last purchase, where P(alive) and the open interval matter
    for group in pd.qcut(elapsed, 6, duplicates="drop").categories:
        mask = (elapsed > group.left) & (elapsed <= group.right)
        se = np.sqrt((holdout[mask].var() + predicted[mask].var()) / mask.sum())
        assert abs(holdout[mask].mean() - predicted[mask].mean()) <= 4.5 * se

    # the whole distribution of counts, not only its mean
    size = int(max(holdout.max(), predicted.max())) + 1
    freq_holdout = np.bincount(holdout.astype(int), minlength=size) / n
    freq_predicted = np.bincount(predicted, minlength=size) / n
    assert np.abs(freq_holdout - freq_predicted).max() < 0.006


@pytest.mark.slow
def test_model_convergence():
    """NUTS recovers the customer-level purchase rates of simulated customers."""
    rng = np.random.default_rng(12)
    n = 150
    k = rng.gamma(4, 0.5, n) + 0.2
    lam = rng.gamma(2, 0.1, n) + 0.01
    mu = rng.gamma(1, 0.02, n) + 0.001
    data, _ = simulate_customers(k, lam, mu, np.full(n, 52.0), 0.0, rng)

    model = ParetoGGGModel()
    idata = model.fit(
        data, chains=2, draws=300, tune=500, random_seed=rng, progressbar=False
    )
    assert int(idata["sample_stats"]["diverging"].sum()) == 0

    estimate = model.fit_result["purchase_rate"].mean(("chain", "draw")).to_numpy()
    repeat = data["frequency"].to_numpy() >= 3
    assert np.corrcoef(np.log(estimate[repeat]), np.log(lam[repeat]))[0, 1] > 0.8
    np.testing.assert_allclose(
        model.fit_result["regularity_alpha"].mean()
        / model.fit_result["regularity_beta"].mean(),
        k.mean(),
        rtol=0.5,
    )
