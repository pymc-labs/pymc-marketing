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
"""The ``estimand="allocation"`` route, and what it refuses."""

import json
import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.mmm import (
    DelayedAdstock,
    GeometricAdstock,
    LogisticSaturation,
    NoSaturation,
    RootSaturation,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.incrementality import kernel as kernel_module
from pymc_marketing.mmm.incrementality import posterior as posterior_module
from pymc_marketing.mmm.incrementality.kernel import (
    _adstock_kernel,
    _adstock_parameters,
)
from pymc_marketing.serialization import serialization
from tests.mmm.incrementality.conftest import (
    DoubledGeometric,
    _fit_custom_mmm,
    _fit_with_saturation,
    forbid_evaluation,
)


class TestAllocationEstimand:
    """``split_incremental_contribution_over_time(estimand="allocation")``.

    Aumann-Shapley shares that reconcile with ``channel_contribution`` by
    column; issue #2941, PR 2.
    """

    @staticmethod
    def _allocation(mmm, **kwargs):
        kwargs.setdefault("frequency", "original")
        return mmm.incrementality.split_incremental_contribution_over_time(
            estimand="allocation", **kwargs
        )

    @staticmethod
    def _channel_contribution(mmm):
        """The model's own ``channel_contribution`` in the matrix's layout."""
        stored = mmm.idata.posterior.dataset["channel_contribution_original_scale"]
        return stored.rename(date="realization_date").transpose(
            "chain", "draw", "realization_date", ...
        )

    @classmethod
    def _assert_columns_reconcile(cls, mmm, matrix):
        """Summing over spend periods gives the model's contribution per date."""
        by_date = matrix.sum("spend_date") if "spend_date" in matrix.dims else matrix
        expected = cls._channel_contribution(mmm)

        assert not matrix.isnull().any()
        assert bool(matrix.coords["observed"].all())
        xr.testing.assert_allclose(
            by_date.drop_vars(
                ["spend_date", "period_start", "observed", "complete"], errors="ignore"
            ).transpose(*expected.dims),
            expected,
            rtol=1e-8,
            atol=1e-8,
        )

    @pytest.mark.parametrize(
        "model_fixture, frequency",
        [
            ("simple_fitted_mmm", "original"),
            ("simple_fitted_mmm", "monthly"),
            ("simple_fitted_mmm", "all_time"),
            ("panel_fitted_mmm", "monthly"),
            ("dataset_ordered_panel_fitted_mmm", "monthly"),
            ("monthly_fitted_mmm", "original"),
            ("time_varying_media_fitted_mmm", "original"),
            ("time_varying_intercept_fitted_mmm", "monthly"),
            ("adstock_last_fitted_mmm", "original"),
            ("adstock_last_fitted_mmm", "monthly"),
            ("adstock_last_fitted_mmm", "all_time"),
        ],
    )
    def test_columns_reconcile_with_channel_contribution(
        self, request, model_fixture, frequency
    ):
        """Summing over spend periods gives the model's contribution on each date."""
        mmm = request.getfixturevalue(model_fixture)

        self._assert_columns_reconcile(mmm, self._allocation(mmm, frequency=frequency))

    @pytest.mark.parametrize(
        "adstock",
        [
            pytest.param(DelayedAdstock(l_max=5), id="DelayedAdstock"),
            pytest.param(WeibullPDFAdstock(l_max=5), id="WeibullPDFAdstock"),
            pytest.param(
                GeometricAdstock(l_max=4, priors={"alpha": 0.5}), id="fixed-alpha"
            ),
        ],
    )
    def test_columns_reconcile_for_other_adstocks(self, simple_mmm_data, adstock):
        """Other kernels, and one with no ``alpha`` in the posterior, reconcile too.

        Each samples the kernel differently: ``DelayedAdstock`` peaks after the
        spend date, ``WeibullPDFAdstock`` can put no weight on lag 0, and a fixed
        ``alpha`` leaves ``sample_curve`` nothing to read from the posterior.
        """
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=adstock
        )

        self._assert_columns_reconcile(mmm, self._allocation(mmm, frequency="monthly"))

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    @pytest.mark.parametrize(
        "saturation",
        [
            pytest.param(NoSaturation(), id="NoSaturation"),
            pytest.param(
                RootSaturation(priors={"alpha": 1.0}), id="RootSaturation-alpha-1"
            ),
        ],
    )
    def test_matches_the_counterfactual_when_the_response_is_linear(
        self, simple_mmm_data, saturation, frequency
    ):
        """Without saturation nothing is shared, so both estimands agree exactly."""
        mmm = _fit_with_saturation(
            simple_mmm_data, saturation, adstock=GeometricAdstock(l_max=4)
        )
        incr = mmm.incrementality

        allocation = self._allocation(mmm, frequency=frequency)
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency=frequency
        ).sel(realization_date=allocation.realization_date)

        assert float(abs(allocation).max()) > 0
        xr.testing.assert_allclose(
            allocation.drop_vars(["observed", "complete"]),
            counterfactual.drop_vars("observed"),
            rtol=1e-9,
            atol=1e-9,
        )

    def test_concave_saturation_separates_the_estimands(self, simple_fitted_mmm):
        """Counterfactual rows undershoot; the allocation is what adds up."""
        incr = simple_fitted_mmm.incrementality
        allocation = self._allocation(simple_fitted_mmm, frequency="monthly")
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency="monthly"
        ).sel(realization_date=allocation.realization_date)

        assert float(counterfactual.sum()) < float(allocation.sum())
        assert not np.allclose(allocation.values, counterfactual.values, rtol=1e-3)

    def test_entries_are_shares_of_the_date_contribution(self, simple_fitted_mmm):
        """Positive beta and spend give non-negative entries, none above their column."""
        matrix = self._allocation(simple_fitted_mmm)
        column = matrix.sum("spend_date")

        assert float(matrix.min()) >= -1e-9
        assert bool((matrix <= column + 1e-9).all())

    def test_a_date_without_adstocked_spend_allocates_nothing(self, simple_mmm_data):
        """No spend within the kernel's reach gives zeros, not NaN from 0 / 0."""
        X = simple_mmm_data["X"].copy()
        channels = ["channel_1", "channel_2", "channel_3"]
        X.loc[X.index[:3], channels] = 0.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=2),
        )

        matrix = self._allocation(mmm)

        assert not matrix.isnull().any()
        assert float(abs(matrix.isel(realization_date=slice(0, 3))).max()) == 0.0

    def test_rows_are_the_requested_periods_and_columns_the_fitted_dates(
        self, simple_fitted_mmm
    ):
        """A narrower range picks rows only; the shares still use every cohort."""
        full = self._allocation(simple_fitted_mmm, frequency="monthly")
        dates = simple_fitted_mmm.incrementality.data.dates
        narrow = self._allocation(
            simple_fitted_mmm,
            frequency="monthly",
            start_date=pd.Timestamp(full.period_start.values[1]),
            end_date=pd.Timestamp(full.spend_date.values[2]),
        )

        assert narrow.sizes["spend_date"] == 2
        assert pd.DatetimeIndex(narrow.realization_date.values).equals(dates)
        xr.testing.assert_allclose(
            narrow,
            full.isel(spend_date=slice(1, 3)),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_labels_match_the_counterfactual_layout(self, simple_fitted_mmm):
        """The rows carry the same ``spend_date`` and ``period_start`` labels."""
        incr = simple_fitted_mmm.incrementality
        allocation = self._allocation(simple_fitted_mmm, frequency="monthly")
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency="monthly"
        )

        assert allocation.dims == counterfactual.dims
        np.testing.assert_array_equal(
            allocation.spend_date.values, counterfactual.spend_date.values
        )
        np.testing.assert_array_equal(
            allocation.period_start.values, counterfactual.period_start.values
        )

    def test_all_time_drops_the_spend_axis_but_keeps_its_bounds(
        self, simple_fitted_mmm
    ):
        matrix = self._allocation(simple_fitted_mmm, frequency="all_time")

        assert "spend_date" not in matrix.dims
        assert "spend_date" in matrix.coords
        assert "period_start" in matrix.coords

    def test_a_seeded_subsample_is_reproducible(self, simple_fitted_mmm):
        """The same seed gives the same draws, as an int or as a Generator.

        That the weights come from the draws the contribution was computed at
        is pinned by the ratio test below on a subsample, not here.
        """
        matrix = self._allocation(
            simple_fitted_mmm, frequency="monthly", num_samples=7, random_state=3
        )
        again = self._allocation(
            simple_fitted_mmm, frequency="monthly", num_samples=7, random_state=3
        )
        generator = self._allocation(
            simple_fitted_mmm,
            frequency="monthly",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert matrix.sizes["draw"] == 7
        xr.testing.assert_identical(matrix, again)
        xr.testing.assert_identical(matrix, generator)

    @pytest.mark.parametrize(
        "subsample",
        [
            pytest.param(lambda: {"num_samples": None}, id="every-draw"),
            # A Generator is spent by the draw it makes, so each use gets a new
            # one at the same seed; an int would give any second draw the same
            # rows, and a pipeline that drew twice would go unseen.
            pytest.param(
                lambda: {"num_samples": 7, "random_state": np.random.default_rng(3)},
                id="subsample",
            ),
        ],
    )
    @pytest.mark.parametrize("normalize", [True, False])
    def test_shares_follow_the_adstock_weights_under_concave_saturation(
        self, simple_mmm_data, normalize, subsample
    ):
        """Two spikes on one channel split a date by ``w_lag * spend``.

        Every share column sums to one whatever the weights are, so the column
        reconciliation cannot tell right weights from wrong ones, and with
        concave saturation the counterfactual is not the allocation to compare
        with.  Here the ratio of two cohorts' entries on a date they both reach
        is pinned to ``alpha**lag * spend`` computed outside the pipeline, draw
        by draw.  On a subsample too, where the weights have to come from the
        same draws as the contribution they split.
        """
        X = simple_mmm_data["X"].copy()
        X["channel_1"] = 0.0
        first, second, landing = 1, 3, 4
        X.loc[X.index[first], "channel_1"] = 300.0
        X.loc[X.index[second], "channel_1"] = 900.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=6, normalize=normalize),
        )

        full = self._allocation(mmm, **subsample())
        matrix = full.sel(channel="channel_1")
        dates = pd.DatetimeIndex(matrix.spend_date.values)
        a_first = matrix.sel(spend_date=dates[first], realization_date=dates[landing])
        a_second = matrix.sel(spend_date=dates[second], realization_date=dates[landing])

        posterior = mmm.idata.posterior.dataset.sel(chain=full.chain, draw=full.draw)
        alpha = posterior["adstock_alpha"].sel(channel="channel_1")
        expected = (alpha ** (landing - first) * 300.0) / (
            alpha ** (landing - second) * 900.0
        )
        np.testing.assert_allclose(
            (a_first / a_second).values, expected.values, rtol=1e-8
        )
        # The two cohorts are all that reaches that date, so they split it whole.
        column = matrix.sum("spend_date").sel(realization_date=dates[landing])
        np.testing.assert_allclose(
            (a_first + a_second).values, column.values, rtol=1e-10
        )
        # The ratio and the split hold whatever draws the contribution was
        # computed at.  This is what ties it to the draws the weights come from:
        # each column is the contribution of the very draw the subsample picked.
        stored = mmm.idata.posterior.dataset["channel_contribution_original_scale"].sel(
            chain=full.chain, draw=full.draw
        )
        expected = stored.rename(date="realization_date").transpose(*full.dims[:2], ...)
        np.testing.assert_allclose(
            full.sum("spend_date")
            .drop_vars("realization_date")
            .transpose(*expected.dims)
            .values,
            expected.drop_vars("realization_date").values,
            rtol=1e-8,
            atol=1e-8,
        )
        # And with concave saturation this is not what zeroing a cohort gives.
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original", **subsample()
        ).sel(channel="channel_1")
        assert not np.allclose(
            counterfactual.sel(
                spend_date=dates[first], realization_date=dates[landing]
            ).values,
            a_first.values,
            rtol=1e-3,
        )

    def test_shares_follow_a_kernel_that_peaks_after_the_spend(self, simple_mmm_data):
        """A delayed kernel pins the lag index, which a geometric ratio cannot.

        The geometric ratio of two cohorts is the same however the lags are
        numbered, so a shift by one lag would go unseen there.  The delayed
        weight of lag ``l`` is ``alpha ** ((l - theta) ** 2)``, and a shift
        changes the ratio.
        """
        X = simple_mmm_data["X"].copy()
        X["channel_1"] = 0.0
        first, second, landing = 1, 3, 4
        X.loc[X.index[first], "channel_1"] = 300.0
        X.loc[X.index[second], "channel_1"] = 900.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=DelayedAdstock(l_max=6, normalize=False),
        )

        matrix = self._allocation(mmm).sel(channel="channel_1")
        dates = pd.DatetimeIndex(matrix.spend_date.values)
        a_first = matrix.sel(spend_date=dates[first], realization_date=dates[landing])
        a_second = matrix.sel(spend_date=dates[second], realization_date=dates[landing])

        posterior = mmm.idata.posterior.dataset.sel(channel="channel_1")
        alpha, theta = posterior["adstock_alpha"], posterior["adstock_theta"]
        expected = (alpha ** ((landing - first - theta) ** 2) * 300.0) / (
            alpha ** ((landing - second - theta) ** 2) * 900.0
        )
        np.testing.assert_allclose(
            (a_first / a_second).values, expected.values, rtol=1e-8
        )

    @pytest.mark.parametrize(
        "model_fixture", ["simple_fitted_mmm", "adstock_last_fitted_mmm"]
    )
    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_late_rows_are_marked_incomplete(self, request, model_fixture, frequency):
        """A row whose carryover runs past the data says so; the others do not."""
        mmm = request.getfixturevalue(model_fixture)
        matrix = self._allocation(mmm, frequency=frequency)
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency=frequency
        )

        complete = matrix.coords["complete"]
        assert complete.dims == ("spend_date",)
        assert not bool(complete.values[-1])
        assert bool(complete.values[0])
        # The same rows the counterfactual matrix has cells unobserved in.
        np.testing.assert_array_equal(
            complete.values,
            counterfactual.coords["observed"].all("realization_date").values,
        )
        assert any(
            "complete=False" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_all_time_completeness_is_a_scalar(self, simple_fitted_mmm):
        matrix = self._allocation(simple_fitted_mmm, frequency="all_time")

        assert matrix.coords["complete"].dims == ()
        assert not bool(matrix.coords["complete"])

    def test_no_carryover_leaves_every_row_complete(self, no_carryover_fitted_mmm):
        matrix = self._allocation(no_carryover_fitted_mmm)

        assert bool(matrix.coords["complete"].all())
        assert not any(
            "complete=False" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_attrs_describe_the_allocation(self, simple_fitted_mmm, tmp_path):
        matrix = self._allocation(simple_fitted_mmm, frequency="monthly")
        assumptions = json.loads(matrix.attrs["assumptions"])

        assert matrix.attrs["estimand"] == "allocation"
        assert matrix.attrs["method"] == "pipeline"
        assert matrix.attrs["effective_horizon"] == simple_fitted_mmm.adstock.l_max - 1
        assert assumptions["allocation_rule"] == "aumann_shapley_share"
        assert any(
            "fitted dates only" in n for n in json.loads(matrix.attrs["warnings"])
        )

        matrix.to_netcdf(tmp_path / "allocation.nc", engine="scipy")
        with xr.open_dataarray(tmp_path / "allocation.nc", engine="scipy") as back:
            assert back.attrs["assumptions"] == matrix.attrs["assumptions"]

    def test_adstock_last_reports_the_separable_rule(self, adstock_last_fitted_mmm):
        matrix = self._allocation(adstock_last_fitted_mmm)

        assert (
            json.loads(matrix.attrs["assumptions"])["allocation_rule"]
            == "separable_cohorts"
        )

    def test_degenerate_adstock_is_diagonal(self, no_carryover_fitted_mmm):
        """With no carryover each date's contribution belongs to its own spend."""
        matrix = self._allocation(no_carryover_fitted_mmm)
        diagonal = xr.DataArray(
            np.eye(matrix.sizes["spend_date"], dtype=bool),
            dims=("spend_date", "realization_date"),
            coords={
                "spend_date": matrix.spend_date,
                "realization_date": matrix.realization_date,
            },
        )

        assert float(abs(matrix.where(~diagonal)).max()) == 0.0
        assert float(abs(matrix.where(diagonal)).max()) > 0.0

    @pytest.mark.parametrize(
        "model_fixture, error, match",
        [
            ("log_link_fitted_mmm", NotImplementedError, "identity"),
            ("funnel_identity_fitted_mmm", NotImplementedError, "mu_effect"),
            ("mixing_identity_fitted_mmm", NotImplementedError, "mixes"),
        ],
    )
    def test_unsupported_models_raise_before_evaluating(
        self, request, monkeypatch, model_fixture, error, match
    ):
        mmm = request.getfixturevalue(model_fixture)
        forbid_evaluation(monkeypatch)

        with pytest.raises(error, match=match):
            self._allocation(mmm, frequency="monthly")

    def test_a_leading_kernel_raises_before_evaluating(
        self, non_after_fitted_mmm, monkeypatch
    ):
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match=r"ConvMode\.After"):
            self._allocation(non_after_fitted_mmm, frequency="monthly")

    def test_a_spend_factor_other_than_zero_raises(self, simple_fitted_mmm):
        with pytest.raises(ValueError, match="must be 0"):
            self._allocation(simple_fitted_mmm, counterfactual_spend_factor=1.01)

    def test_an_unbounded_reach_raises_with_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        """A transform that reduces over ``date`` is refused in either order.

        With ``adstock_first=False`` the counterfactual matrix would otherwise
        be returned as the allocation, and its columns would not reconcile.
        """
        from tests.mmm.conftest import DateNormalizedSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            DateNormalizedSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match="dies out within the fitted"):
            self._allocation(mmm, frequency="monthly")

    def test_a_mu_effect_is_refused_before_the_baseline(
        self, funnel_identity_fitted_mmm, monkeypatch
    ):
        """The model's structure says so, so nothing is evaluated at all."""

        def evaluated(*args, **kwargs):
            raise AssertionError("the baseline was evaluated")

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", evaluated)

        with pytest.raises(NotImplementedError, match="mu_effect"):
            self._allocation(funnel_identity_fitted_mmm, frequency="monthly")

    def test_sampling_the_kernel_logs_nothing(self, simple_fitted_mmm, caplog):
        """pymc's ``Sampling: []`` line is held back, and the logger left as it was."""
        logger = logging.getLogger("pymc.sampling.forward")
        level, filters = logger.level, list(logger.filters)

        with caplog.at_level(logging.INFO):
            self._allocation(simple_fitted_mmm, frequency="monthly")

        assert not any(r.getMessage().startswith("Sampling") for r in caplog.records)
        assert logger.level == level
        assert logger.filters == filters

    def test_other_records_of_the_logger_still_get_through(self, caplog):
        """Only the ``Sampling:`` line is dropped, not whatever else is logged."""
        logger = logging.getLogger("pymc.sampling.forward")

        with caplog.at_level(logging.INFO, logger=logger.name):
            with posterior_module._quiet_posterior_predictive_log():
                logger.info("Sampling: [x]")
                logger.info("something else")

        assert [r.getMessage() for r in caplog.records] == ["something else"]


@serialization.register
class SquaredGeometric(GeometricAdstock):
    """A custom adstock that is not linear: the impulse is squared first."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return super().function(x**2, alpha, halflife, dim=dim)


@serialization.register
class SquaredOutputGeometric(GeometricAdstock):
    """A custom adstock that is not linear: its output is squared."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return super().function(x, alpha, halflife, dim=dim) ** 2


@serialization.register
class FastMinusSlowGeometric(GeometricAdstock):
    """A linear custom adstock whose kernel goes negative after the first lag."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        fast = super().function(x, alpha, halflife, dim=dim)
        slow = super().function(x, alpha**0.5, halflife, dim=dim)
        return fast - 0.9 * slow


class TestAllocationInputGuards:
    """What ``estimand="allocation"`` refuses or flags about its inputs."""

    @staticmethod
    def _allocation(mmm, **kwargs):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", estimand="allocation", **kwargs
        )

    @staticmethod
    def _signed(simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        X.loc[X.index[5:8], "channel_1"] *= -1.0
        return {"X": X, "y": simple_mmm_data["y"]}

    def test_negative_spend_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            self._signed(simple_mmm_data),
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match="negative channel data"):
            self._allocation(mmm)

    def test_negative_spend_is_allowed_with_adstock_last(self, simple_mmm_data):
        """Saturation runs first there, so the cohorts separate whatever the sign."""
        mmm = _fit_with_saturation(
            self._signed(simple_mmm_data),
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        matrix = self._allocation(mmm)

        assert not matrix.isnull().any()

    def test_a_pruned_posterior_is_refused(self, simple_fitted_mmm, monkeypatch):
        """A kernel parameter missing from the posterior would be drawn from its prior."""
        mmm = simple_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)
        forbid_evaluation(monkeypatch)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._allocation(mmm)

    def test_a_fixed_adstock_parameter_is_not_missing(self, simple_mmm_data):
        """A fixed ``alpha`` is never in the posterior, and needs not be."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4, priors={"alpha": 0.5}),
        )

        assert "adstock_alpha" not in mmm.idata.posterior.dataset

        assert not self._allocation(mmm).isnull().any()

    def test_a_nonlinear_custom_adstock_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=SquaredGeometric(l_max=4, normalize=False),
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match="linear convolution"):
            self._allocation(mmm)

    def test_a_negative_kernel_weight_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        """A linear kernel can still send adstocked spend to zero or below."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=FastMinusSlowGeometric(
                l_max=4, normalize=False, priors={"alpha": 0.3}
            ),
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match="non-negative"):
            self._allocation(mmm)

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data, monkeypatch, adstock_first
    ):
        """The probe sees spend move the response further than the kernel does.

        A window of carryover inside the saturation is bounded, so the probe
        raises no flag of its own, and the response on a date is not one
        cohort's: the columns miss ``channel_contribution`` (adstock last) or the
        shares split a date between the wrong cohorts (adstock first).
        """
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=adstock_first,
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(
            NotImplementedError,
            match=r"^estimand='allocation'.*moves the response up to",
        ):
            self._allocation(mmm)

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_rows_in_a_subset_keep_the_fitted_dates_as_columns(
        self, simple_mmm_data, adstock_first
    ):
        """``realization_date`` is the fitted dates whichever order and rows."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=adstock_first,
        )
        dates = mmm.incrementality.data.dates

        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original",
            estimand="allocation",
            start_date=dates[5],
            end_date=dates[8],
        )

        pd.testing.assert_index_equal(
            pd.DatetimeIndex(matrix.realization_date.values), dates, check_names=False
        )
        assert matrix.sizes["spend_date"] == 4
        assert matrix.coords["observed"].dtype == bool
        assert bool(matrix.coords["observed"].all())
        assert not matrix.isnull().any()

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_the_columns_note_says_when_rows_are_a_subset(
        self, simple_fitted_mmm, adstock_last_fitted_mmm, adstock_first
    ):
        mmm = simple_fitted_mmm if adstock_first else adstock_last_fitted_mmm
        dates = mmm.incrementality.data.dates

        def notes(**kwargs):
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original", estimand="allocation", **kwargs
            )
            return " ".join(json.loads(matrix.attrs["warnings"]))

        assert "Columns sum to channel_contribution" in notes()
        assert "keep only some spend periods" not in notes()
        subset = notes(start_date=dates[5], end_date=dates[8])
        assert "keep only some spend periods" in subset
        assert "Columns sum to channel_contribution" not in subset

    @pytest.mark.filterwarnings("ignore:.*implicitly frozen:UserWarning")
    def test_a_hierarchical_kernel_is_read_from_the_adstock_variables(
        self, simple_mmm_data
    ):
        """The kernel is built from ``adstock_alpha`` and its hyperparameter.

        ``_adstock_parameters`` keeps both, and the other variables of the
        posterior are not needed to sample it.  Pruning the hyperparameter
        leaves the weights where they were, because pymc holds ``adstock_alpha``
        at its posterior value instead of drawing it again.
        """
        hierarchical = GeometricAdstock(
            l_max=4,
            priors={
                "alpha": Prior(
                    "Beta",
                    alpha=Prior("Gamma", alpha=2, beta=1, dims="channel"),
                    beta=3,
                    dims="channel",
                )
            },
        )
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=hierarchical
        )
        posterior = mmm.idata.posterior.dataset
        incrementality = mmm.incrementality

        kept = _adstock_parameters(incrementality, posterior)
        pruned = _adstock_parameters(
            incrementality, posterior.drop_vars("adstock_alpha_alpha")
        )

        assert set(kept.data_vars) == {"adstock_alpha", "adstock_alpha_alpha"}
        assert set(pruned.data_vars) == {"adstock_alpha"}
        xr.testing.assert_allclose(
            _adstock_kernel(incrementality, posterior, divides=True),
            _adstock_kernel(
                incrementality, posterior.drop_vars("adstock_alpha_alpha"), divides=True
            ),
        )

    def test_the_kernel_is_sampled_from_the_adstock_variables_alone(
        self, simple_fitted_mmm
    ):
        mmm = simple_fitted_mmm

        kept = _adstock_parameters(mmm.incrementality, mmm.idata.posterior.dataset)

        assert set(kept.data_vars) == {"adstock_alpha"}
        assert kept.sizes["draw"] == mmm.idata.posterior.dataset.sizes["draw"]

    def test_a_hierarchical_adstock_keeps_its_hyperparameters(self):
        """So pymc has nothing upstream to resample, and warns about nothing."""
        posterior = xr.Dataset(
            {
                name: (("chain", "draw"), np.zeros((1, 3)))
                for name in (
                    "adstock_alpha",
                    "adstock_alpha_alpha",
                    "channel_contribution",
                )
            }
        )
        mmm = SimpleNamespace(
            model=SimpleNamespace(
                adstock=SimpleNamespace(variable_mapping={"alpha": "adstock_alpha"})
            )
        )

        kept = _adstock_parameters(mmm, posterior)

        assert set(kept.data_vars) == {"adstock_alpha", "adstock_alpha_alpha"}

    def test_the_built_in_adstocks_are_all_listed(self):
        """A new adstock in the library must not be taken for a custom one."""
        import inspect

        from pymc_marketing.mmm.components import adstock as adstock_module

        defined = {
            cls
            for _, cls in inspect.getmembers(adstock_module, inspect.isclass)
            if issubclass(cls, adstock_module.AdstockTransformation)
            and cls is not adstock_module.AdstockTransformation
            and cls.__module__ == adstock_module.__name__
        }

        assert defined == set(kernel_module.BUILTIN_ADSTOCKS)

    def test_a_nonlinear_custom_adstock_is_refused_with_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        """The cohorts separate only if the adstock is a linear convolution.

        With ``adstock_first=False``, ``c_t = sum_l w_l h(x_{t-l})`` is one
        cohort's per lag only when the adstock is linear.  A squared kernel has
        the same reach as the geometric one, so the probe cannot tell, and its
        columns miss ``channel_contribution`` with no warning.
        """
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=SquaredOutputGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(NotImplementedError, match="linear convolution"):
            self._allocation(mmm)

    def test_a_linear_custom_adstock_with_adstock_last_runs_with_a_warning(
        self, simple_mmm_data
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        TestAllocationEstimand._assert_columns_reconcile(mmm, matrix)
        assert any(
            "homogeneity" in note for note in json.loads(matrix.attrs["warnings"])
        )
        assert (
            json.loads(matrix.attrs["assumptions"])["allocation_rule"]
            == "separable_cohorts"
        )

    def test_negative_kernel_weights_are_allowed_with_adstock_last(
        self, simple_mmm_data
    ):
        """Nothing divides by the adstocked spend there, so the sign is free."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=FastMinusSlowGeometric(
                l_max=4, normalize=False, priors={"alpha": 0.3}
            ),
            adstock_first=False,
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        assert not matrix.isnull().any()

    def test_a_pruned_posterior_is_refused_for_a_custom_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)
        forbid_evaluation(monkeypatch)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._allocation(mmm)

    def test_the_built_in_adstock_is_not_warned_about_with_adstock_last(
        self, adstock_last_fitted_mmm
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            matrix = self._allocation(adstock_last_fitted_mmm)

        assert not any("homogeneity" in n for n in json.loads(matrix.attrs["warnings"]))

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_periods_without_a_fitted_date_are_complete(
        self, monthly_mmm_data, adstock_first
    ):
        """A week with no data has no spend, so nothing of it lands past the data.

        On monthly data most weekly periods hold no fitted date.  Both routes
        and the counterfactual then give them the same ``complete``, and the
        note about carryover running past the data is left out unless a period
        with spend really does.
        """
        mmm = _fit_custom_mmm(
            monthly_mmm_data,
            adstock=GeometricAdstock(l_max=4),
            adstock_first=adstock_first,
        )
        dates = mmm.incrementality.data.dates

        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="weekly", estimand="allocation"
        )
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="weekly"
        )

        spend = np.array(
            [
                bool(((dates >= start) & (dates <= end)).any())
                for start, end in zip(
                    matrix.period_start.values, matrix.spend_date.values, strict=True
                )
            ]
        )
        assert not spend.all()
        np.testing.assert_array_equal(
            matrix.complete.values,
            counterfactual.observed.all("realization_date").values,
        )
        assert matrix.complete.values[~spend].all()
        notes = " ".join(json.loads(matrix.attrs["warnings"]))
        assert ("complete=False" in notes) == (not matrix.complete.all())

    def test_a_linear_custom_adstock_runs_with_a_warning(self, simple_mmm_data):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        assert any(
            "homogeneity" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_the_built_in_adstocks_are_not_warned_about(self, simple_fitted_mmm):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            matrix = self._allocation(simple_fitted_mmm)

        assert not any("homogeneity" in n for n in json.loads(matrix.attrs["warnings"]))

    def test_a_subclass_of_a_built_in_adstock_is_not_built_in(self):
        assert kernel_module._is_builtin_adstock(GeometricAdstock(l_max=2))
        assert not kernel_module._is_builtin_adstock(DoubledGeometric(l_max=2))
