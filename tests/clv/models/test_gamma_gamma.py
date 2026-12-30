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
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from pymc_extras.prior import Prior

from pymc_marketing.clv.models.gamma_gamma import (
    GammaGammaModel,
    GammaGammaModelIndividual,
)
from tests.clv.conftest import assert_save_load_roundtrip, mock_fit_map, set_model_fit


class BaseTestGammaGammaModel:
    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(18)

        # Hyperparameters
        p_true = 6.0
        q_true = 4.0
        v_true = 15.0

        # Number of subjects
        N = 1000
        # Subject level parameters
        nu_true = pm.draw(pm.Gamma.dist(q_true, v_true, size=N), random_seed=rng)

        # Number of observations per subject
        x = rng.poisson(lam=5, size=N) + 1
        idx = np.repeat(np.arange(0, N), x)

        # Observations
        z = pm.draw(pm.Gamma.dist(p_true, nu_true[idx]), random_seed=rng)

        # Aggregate per subject
        z_mean = pd.DataFrame(data={"z": z, "id": idx}).groupby("id").mean()["z"].values

        cls.rng = rng
        cls.p_true = p_true
        cls.q_true = q_true
        cls.v_true = v_true
        cls.N = N
        cls.z = z
        cls.z_idx = idx
        cls.z_mean = z_mean
        cls.z_mean_idx = list(range(N))
        cls.z_mean_nobs = x

        cls.data = pd.DataFrame(
            {
                "customer_id": cls.z_mean_idx,
                "monetary_value": cls.z_mean,
                "frequency": cls.z_mean_nobs,
            }
        )

        cls.individual_data = pd.DataFrame(
            {
                "customer_id": cls.z_idx,
                "individual_transaction_value": cls.z,
            }
        )


class TestGammaGammaModel(BaseTestGammaGammaModel):
    @pytest.mark.parametrize(
        "missing_column",
        ["customer_id", "frequency", "monetary_value"],
    )
    def test_missing_columns(self, missing_column):
        data_invalid = self.data.drop(columns=missing_column)

        with pytest.raises(
            ValueError,
            match=rf"The following required columns are missing from the input data: \['{missing_column}'\]",
        ):
            model = GammaGammaModel()
            model.build_model(data=data_invalid)

    @pytest.mark.parametrize(
        "data, match",
        [
            (
                {"customer_id": [1], "frequency": [-1], "monetary_value": [10.0]},
                "Column frequency has negative values",
            ),
            (
                {"customer_id": [1], "frequency": [1.5], "monetary_value": [10.0]},
                "frequency column must contain only integer values",
            ),
            (
                {"customer_id": [1], "frequency": [1], "monetary_value": [0.0]},
                "Column monetary_value contains zeroes or negative values",
            ),
            (
                {"customer_id": [1], "frequency": [1], "monetary_value": [-10.0]},
                "Column monetary_value contains zeroes or negative values",
            ),
        ],
    )
    def test_invalid_values(self, data, match):
        with pytest.raises(ValueError, match=match):
            model = GammaGammaModel()
            model.build_model(data=pd.DataFrame(data))

    @pytest.mark.parametrize(
        "config",
        [
            None,
            {
                "p": Prior("HalfNormal"),
                "q": Prior("HalfStudentT", nu=4),
            },
        ],
    )
    def test_model(self, config):
        model = GammaGammaModel(
            model_config=config,
        )
        model.build_model(data=self.data)
        assert isinstance(
            model.model["p"].owner.op,
            (pm.Weibull if config is None else pm.HalfNormal),
        )
        assert isinstance(
            model.model["q"].owner.op,
            (pm.Weibull if config is None else pm.HalfStudentT),
        )
        assert isinstance(
            model.model["v"].owner.op,
            pm.Weibull,
        )
        assert model.model.eval_rv_shapes() == {
            "p": (),
            "p_log__": (),
            "q": (),
            "q_log__": (),
            "v": (),
            "v_log__": (),
        }
        assert len(model.model.potentials) == 1
        assert model.model.coords == {
            "customer_id": tuple(range(self.N)),
        }

    @pytest.mark.slow
    def test_model_convergence(self):
        rng = np.random.default_rng(13)
        model_config = {
            "p": Prior("HalfNormal", sigma=10),
            "q": Prior("HalfNormal", sigma=10),
            "v": Prior("HalfNormal", sigma=10),
        }
        model = GammaGammaModel(model_config=model_config)
        model.fit(data=self.data, chains=2, progressbar=False, random_seed=rng)
        fit = model.idata.posterior

        # The aggregated likelihood (Eq 1a) pins down q and the population mean
        # spend p * v / (q - 1), but only weakly constrains p and v separately:
        # the posterior runs along a p-v ridge, and under the default HalfFlat
        # priors it is not identified at all. So assert point recovery on the
        # identified quantities, and interval coverage on p and v.
        np.testing.assert_allclose(fit["q"].mean(), self.q_true, rtol=0.15)
        np.testing.assert_allclose(
            (fit["p"] * fit["v"] / (fit["q"] - 1)).mean(),
            self.p_true * self.v_true / (self.q_true - 1),
            rtol=0.1,
        )
        for name, true_value in (("p", self.p_true), ("v", self.v_true)):
            low, high = np.percentile(fit[name].values, [3, 97])
            assert low <= true_value <= high, (
                f"94% credible interval for {name} "
                f"[{low:.3f}, {high:.3f}] excludes {true_value}"
            )

    @pytest.mark.parametrize("distribution", (True, False))
    def test_spend(self, distribution):
        p_mean = self.p_true
        q_mean = self.q_true
        v_mean = self.v_true
        custom_model_config = {
            # Narrow values
            "p": Prior("Normal", mu=p_mean, sigma=0.01),
            "q": Prior("Normal", mu=q_mean, sigma=0.01),
            "v": Prior("Normal", mu=v_mean, sigma=0.01),
        }
        model = GammaGammaModel(
            model_config=custom_model_config,
        )
        model.fit(data=self.data, chains=1, progressbar=False, random_seed=self.rng)

        # Force posterior close to empirical mean with many observations
        forced_data = self.data.copy()
        forced_data["frequency"] = 1000

        if distribution:
            preds = model.distribution_customer_spend(
                data=forced_data,
                random_seed=self.rng,
            )
        else:
            preds = model.expected_customer_spend(data=forced_data)
        assert preds.shape == (1, 1000, len(self.z_mean_idx))
        np.testing.assert_allclose(
            preds.mean(("draw", "chain")), self.z_mean, rtol=0.05
        )

        # Closed formula solution for the mean and var of the population spend (eqs 3, 4 from [1])
        expected_preds_mean = p_mean * v_mean / (q_mean - 1)
        expected_preds_std = np.sqrt(
            (p_mean**2 * v_mean**2) / ((q_mean - 1) ** 2 * (q_mean - 2))
        )

        # Force posterior close to group mean with zero observations
        mean_df = pd.DataFrame(
            {
                "customer_id": self.z_mean_idx[:10],
                "monetary_value": self.z_mean[:10],
                "frequency": 0,
            }
        )

        if distribution:
            preds = model.distribution_customer_spend(
                data=mean_df,
                random_seed=self.rng,
            )
            assert preds.shape == (1, 1000, 10)
            np.testing.assert_allclose(
                preds.mean(("draw", "chain")), expected_preds_mean, rtol=0.1
            )
            np.testing.assert_allclose(
                preds.std(("draw", "chain")), expected_preds_std, rtol=0.5
            )

        else:
            # Force posterior close to group mean with zero observations
            preds = model.expected_customer_spend(
                data=mean_df,
            )
            assert preds.shape == (1, 1000, 10)
            np.testing.assert_allclose(
                preds.mean(("draw", "chain")), expected_preds_mean, rtol=0.025
            )

    def test_distribution_customer_spend_unsorted_customer_ids(self):
        rng = np.random.default_rng(42)
        custom_model_config = {
            "p": Prior("Normal", mu=self.p_true, sigma=0.01),
            "q": Prior("Normal", mu=self.q_true, sigma=0.01),
            "v": Prior("Normal", mu=self.v_true, sigma=0.01),
        }
        model = GammaGammaModel(model_config=custom_model_config)
        model.build_model(data=self.data)
        fake_fit = pm.sample_prior_predictive(
            draws=1000, model=model.model, random_seed=rng
        )
        set_model_fit(model, fake_fit.prior)

        unsorted_data = pd.DataFrame(
            {
                "customer_id": ["bob", "alice"],
                "frequency": [100, 100],
                "monetary_value": [100.0, 10.0],
            },
            index=[10, 5],
        )

        expected = model.expected_customer_spend(data=unsorted_data)
        dist = model.distribution_customer_spend(data=unsorted_data, random_seed=rng)

        assert list(dist.coords["customer_id"].values) == ["bob", "alice"]
        np.testing.assert_allclose(
            dist.sel(customer_id="bob").mean(("chain", "draw")),
            expected.sel(customer_id="bob").mean(("chain", "draw")),
            rtol=0.05,
        )
        np.testing.assert_allclose(
            dist.sel(customer_id="alice").mean(("chain", "draw")),
            expected.sel(customer_id="alice").mean(("chain", "draw")),
            rtol=0.05,
        )

    def test_distribution_customer_spend_duplicate_customer_ids(self):
        rng = np.random.default_rng(42)
        model = GammaGammaModel()
        model.build_model(data=self.data)
        fake_fit = pm.sample_prior_predictive(
            draws=10, model=model.model, random_seed=rng
        )
        set_model_fit(model, fake_fit.prior)

        duplicate_data = pd.DataFrame(
            {
                "customer_id": ["bob", "bob"],
                "frequency": [10, 20],
                "monetary_value": [100.0, 50.0],
            }
        )

        with pytest.raises(
            ValueError, match="Column customer_id has duplicate entries"
        ):
            model.distribution_customer_spend(data=duplicate_data, random_seed=rng)

    @pytest.mark.parametrize("distribution", (True, False))
    def test_new_customer_spend(self, distribution):
        p_mean = 35
        q_mean = 15
        v_mean = 3
        test_seed = np.random.default_rng(1234)
        custom_model_config = {
            # Narrow values
            "p": Prior("Normal", mu=p_mean, sigma=0.01),
            "q": Prior("Normal", mu=q_mean, sigma=0.01),
            "v": Prior("Normal", mu=v_mean, sigma=0.01),
        }
        model = GammaGammaModel(
            model_config=custom_model_config,
        )
        model.build_model(data=self.data)
        fake_fit = pm.sample_prior_predictive(
            draws=1000, model=model.model, random_seed=self.rng
        )
        set_model_fit(model, fake_fit.prior)
        # Closed formula solution for the mean and var of the population spend (eqs 3, 4 from [1])
        expected_preds_mean = p_mean * v_mean / (q_mean - 1)
        expected_preds_std = np.sqrt(
            (p_mean**2 * v_mean**2) / ((q_mean - 1) ** 2 * (q_mean - 2))
        )

        if distribution:
            preds = model.distribution_new_customer_spend(n=5, random_seed=test_seed)
            assert preds.shape == (1, 1000, 5)
            np.testing.assert_allclose(
                preds.mean(("draw", "chain")), expected_preds_mean, rtol=0.1
            )
            np.testing.assert_allclose(
                preds.std(("draw", "chain")), expected_preds_std, rtol=0.25
            )
        else:
            preds = model.expected_new_customer_spend()
            assert preds.shape == (1, 1000)
            np.testing.assert_allclose(
                preds.mean(("draw", "chain")), expected_preds_mean, rtol=0.05
            )

    def test_model_repr(self):
        custom_model_config = {
            "p": Prior("HalfNormal", sigma=10),
        }
        model = GammaGammaModel(model_config=custom_model_config)
        model.build_model(data=self.data)

        assert model.__repr__().replace(" ", "") == (
            "Gamma-GammaModel(MeanTransactions)"
            "\np~HalfNormal(0,10)"
            "\nq~Weibull(2,1)"
            "\nv~Weibull(2,10)"
            "\nlikelihood~Potential(f(q,p,v))"
        )

    # mock_fit_MAP samples the prior predictive of the Potential-based likelihood
    @pytest.mark.filterwarnings(
        "ignore:The effect of Potentials on other parameters is ignored"
    )
    def test_save_load(self, mocker, tmp_path):
        model = GammaGammaModel()
        model.model_config = {
            param: Prior("HalfNormal") for param in model.model_config
        }

        mocker.patch("pymc_marketing.clv.models.basic.CLVModel._fit_map", mock_fit_map)
        model.fit(data=self.data, method="map", maxeval=1)
        assert_save_load_roundtrip(model, tmp_path)


class TestGammaGammaModelIndividual(BaseTestGammaGammaModel):
    @pytest.mark.parametrize(
        "missing_column",
        ["customer_id", "individual_transaction_value"],
    )
    def test_missing_columns(self, missing_column):
        data_invalid = self.individual_data.drop(columns=missing_column)

        with pytest.raises(
            ValueError,
            match=rf"The following required columns are missing from the input data: \['{missing_column}'\]",
        ):
            model = GammaGammaModelIndividual()
            model.build_model(data=data_invalid)

    @pytest.mark.parametrize("individual_transaction_value", [0.0, -10.0])
    def test_invalid_values(self, individual_transaction_value):
        data_invalid = pd.DataFrame(
            {
                "customer_id": [1],
                "individual_transaction_value": [individual_transaction_value],
            }
        )

        with pytest.raises(
            ValueError,
            match="Column individual_transaction_value contains zeroes or negative values",
        ):
            model = GammaGammaModelIndividual()
            model.build_model(data=data_invalid)

    @pytest.mark.parametrize(
        "config",
        [
            None,
            {
                "p": Prior("HalfNormal"),
                "q": Prior("HalfStudentT", nu=4),
            },
        ],
    )
    def test_model(self, config):
        model = GammaGammaModelIndividual(
            model_config=config,
        )
        model.build_model(data=self.individual_data)
        assert isinstance(
            model.model["p"].owner.op,
            pm.Weibull if config is None else pm.HalfNormal,
        )
        assert isinstance(
            model.model["q"].owner.op,
            pm.Weibull if config is None else pm.HalfStudentT,
        )
        assert isinstance(model.model["v"].owner.op, pm.Weibull)
        assert model.model.eval_rv_shapes() == {
            "p": (),
            "p_log__": (),
            "q": (),
            "q_log__": (),
            "v": (),
            "v_log__": (),
            "nu": (self.N,),
            "nu_log__": (self.N,),
        }
        assert model.model.coords == {
            "customer_id": tuple(range(self.N)),
            "obs": tuple(range(len(self.z))),
        }

    @pytest.mark.slow
    def test_model_convergence(self):
        rng = np.random.default_rng(13)
        model = GammaGammaModelIndividual()
        model.fit(
            data=self.individual_data, chains=2, progressbar=False, random_seed=rng
        )
        fit = model.idata.posterior
        np.testing.assert_allclose(
            [fit["p"].mean(), fit["q"].mean(), fit["v"].mean()],
            [self.p_true, self.q_true, self.v_true],
            rtol=0.3,
        )

    @patch(
        "pymc_marketing.clv.models.gamma_gamma.BaseGammaGammaModel.distribution_customer_spend"
    )
    def test_distribution_spend(self, dummy_method):
        model = GammaGammaModelIndividual()
        model.build_model(data=self.individual_data)
        model.distribution_customer_spend(data=self.data, random_seed=123)

        dummy_method.assert_called_once()

        kwargs = dummy_method.call_args[1]
        np.testing.assert_array_equal(
            kwargs["data"]["customer_id"].values, self.z_mean_idx
        )
        np.testing.assert_array_equal(
            kwargs["data"]["monetary_value"].values, self.z_mean
        )
        np.testing.assert_array_equal(
            kwargs["data"]["frequency"].values, self.z_mean_nobs
        )
        assert kwargs["random_seed"] == 123

    @patch(
        "pymc_marketing.clv.models.gamma_gamma.BaseGammaGammaModel.expected_customer_spend"
    )
    def test_expected_spend(self, dummy_method):
        model = GammaGammaModelIndividual()

        model.expected_customer_spend(data=self.data)

        dummy_method.assert_called_once()

        kwargs = dummy_method.call_args[1]
        np.testing.assert_array_equal(
            kwargs["data"]["customer_id"].values, self.z_mean_idx
        )
        np.testing.assert_array_equal(
            kwargs["data"]["monetary_value"].values, self.z_mean
        )
        np.testing.assert_array_equal(
            kwargs["data"]["frequency"].values, self.z_mean_nobs
        )

    def test_model_repr(self):
        custom_model_config = {
            "q": Prior("HalfNormal", sigma=10),
        }
        model = GammaGammaModelIndividual(
            model_config=custom_model_config,
        )
        model.build_model(data=self.individual_data)

        assert model.__repr__().replace(" ", "") == (
            "Gamma-GammaModel(IndividualTransactions)"
            "\np~Weibull(2,1)"
            "\nq~HalfNormal(0,10)"
            "\nv~Weibull(2,10)"
            "\nnu~Gamma(q,f(v))"
            "\nspend~Gamma(p,f(nu))"
        )

    def test_save_load(self, mocker, tmp_path):
        model = GammaGammaModelIndividual()
        model.model_config = {
            param: Prior("HalfNormal") for param in model.model_config
        }
        mocker.patch("pymc_marketing.clv.models.basic.CLVModel._fit_map", mock_fit_map)
        model.fit(data=self.individual_data, method="map", maxeval=1)
        assert_save_load_roundtrip(model, tmp_path)
