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
"""Link-dependent reduction and the dispatch that picks a reducer."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pymc_marketing.mmm.incrementality import (
    IdentityLinkReducer,
    IncrementalReducer,
    LogLinkReducer,
)
from pymc_marketing.mmm.incrementality.reducers import _build_reducer, _stack_samples


class TestStackSamples:
    """Flattening ``(chain, draw)`` ahead of the link-specific reduction."""

    def test_preserves_custom_dims_and_their_coords(self):
        """Panel quantities keep every non-sample dimension, labels included.

        ``y_sigma`` and ``mu_original_scale`` both carry the model's custom
        dims, and the reduction broadcasts them against a ``(date, channel,
        *custom_dims)`` perturbation by name, so the labels have to survive.
        """
        da = xr.DataArray(
            np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2),
            dims=("chain", "draw", "country"),
            coords={"country": ["US", "UK"]},
        )

        stacked = _stack_samples(da)

        assert stacked.dims == ("sample", "country")
        assert stacked.coords["country"].values.tolist() == ["US", "UK"]

    def test_flattening_is_chain_major(self):
        """Positions along ``sample`` must line up with the batched evaluation.

        ``extract_response_distribution`` stacks the posterior chain-major, so
        anything multiplied into its output has to use the same order.
        """
        da = xr.DataArray(
            np.arange(2 * 3, dtype=float).reshape(2, 3),
            dims=("chain", "draw"),
        )

        stacked = _stack_samples(da)

        assert stacked.dims == ("sample",)
        np.testing.assert_allclose(stacked.values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])


class TestIncrementalReducers:
    """Unit tests for the link-specific reduction, without a fitted model.

    These exercise the one piece of the calculation that depends on the link
    function, in isolation from the counterfactual machinery.
    """

    @staticmethod
    def _delta(values, dates):
        return xr.DataArray(
            np.asarray(values, dtype=float),
            dims=("sample", "date", "channel"),
            coords={"date": dates},
        )

    def test_identity_reducer_is_scaled_sum_over_date(self):
        """Identity link: the base term cancels, leaving s * sum_t delta."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta([[[1.0, -2.0], [3.0, 4.0], [0.5, 0.5]]], dates)

        result = IdentityLinkReducer(scale=10.0).counterfactual_minus_baseline(delta)

        np.testing.assert_allclose(result.values, [[45.0, 25.0]])
        assert result.dims == ("sample", "channel")

    def test_log_reducer_weights_by_baseline_response(self):
        """Log link: sum_t yhat_t * (exp(delta) - 1)."""
        dates = pd.date_range("2024-01-01", periods=2, freq="W")
        delta = self._delta([[[0.1, -0.2], [0.3, -0.4]]], dates)
        baseline = xr.DataArray(
            [[100.0, 200.0]],
            dims=("sample", "date"),
            coords={"date": dates},
        )

        result = LogLinkReducer(baseline_response=baseline)
        result = result.counterfactual_minus_baseline(delta)

        expected = [
            [
                100.0 * np.expm1(0.1) + 200.0 * np.expm1(0.3),
                100.0 * np.expm1(-0.2) + 200.0 * np.expm1(-0.4),
            ]
        ]
        np.testing.assert_allclose(result.values, expected)

    def test_log_reducer_selects_baseline_by_date_label(self):
        """The baseline spans the fitted data; only the eval window is used."""
        all_dates = pd.date_range("2024-01-01", periods=5, freq="W")
        baseline = xr.DataArray(
            [[1.0, 2.0, 4.0, 8.0, 16.0]],
            dims=("sample", "date"),
            coords={"date": all_dates},
        )
        window = all_dates[2:4]
        delta = self._delta([[[0.5], [0.25]]], window)

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        expected = 4.0 * np.expm1(0.5) + 8.0 * np.expm1(0.25)
        np.testing.assert_allclose(result.values, [[expected]])

    @pytest.mark.parametrize(
        "call",
        [
            lambda inc: inc.compute_incremental_contribution(frequency="all_time"),
            lambda inc: inc.split_incremental_contribution_over_time(
                frequency="original"
            ),
        ],
        ids=["total", "band"],
    )
    def test_a_dim_the_reducer_brings_in_is_refused(
        self, simple_fitted_mmm, monkeypatch, call
    ):
        """The increment is laid out by name, so an unexpected dim raises instead of riding along."""
        real = IdentityLinkReducer.per_date_increment

        def with_extra_dim(self, delta, **kwargs):
            return real(self, delta, **kwargs).expand_dims(extra=2)

        monkeypatch.setattr(IdentityLinkReducer, "per_date_increment", with_extra_dim)

        with pytest.raises(ValueError, match="extra"):
            call(simple_fitted_mmm.incrementality)

    def test_log_reducer_zero_perturbation_gives_zero(self):
        """No change in the linear predictor means no incremental response."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta(np.zeros((2, 3, 2)), dates)
        baseline = xr.DataArray(
            np.full((2, 3), 50.0),
            dims=("sample", "date"),
            coords={"date": dates},
        )

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        np.testing.assert_allclose(result.values, np.zeros((2, 2)))

    def test_log_reducer_beats_naive_exp_minus_one_on_tiny_perturbation(self):
        """expm1 keeps precision where exp(x) - 1 loses it.

        Marginal incrementality perturbs spend by 1 %, so delta is small and
        ``exp(delta) - 1`` cancels leading digits.
        """
        dates = pd.date_range("2024-01-01", periods=1, freq="W")
        tiny = 1e-17
        delta = self._delta([[[tiny]]], dates)
        baseline = xr.DataArray(
            [[1.0]], dims=("sample", "date"), coords={"date": dates}
        )

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        # exp(1e-17) - 1 rounds to exactly 0 in float64; expm1 does not.
        assert np.exp(tiny) - 1.0 == 0.0
        np.testing.assert_allclose(result.values, [[tiny]])

    @pytest.mark.parametrize("link", ["identity", "log"])
    def test_per_date_increment_sums_to_the_reduction(self, link):
        """The kept-axis term is exactly what the window sum reduces."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta([[[0.1, -0.2], [0.3, 0.4], [0.05, 0.5]]], dates)
        reducer = (
            IdentityLinkReducer(scale=10.0)
            if link == "identity"
            else LogLinkReducer(
                baseline_response=xr.DataArray(
                    [[2.0, 3.0, 5.0]],
                    dims=("sample", "date"),
                    coords={"date": dates},
                )
            )
        )

        per_date = reducer.per_date_increment(delta)

        assert "date" in per_date.dims
        xr.testing.assert_allclose(
            per_date.sum("date"), reducer.counterfactual_minus_baseline(delta)
        )

    def test_reducer_is_abstract(self):
        """The base class cannot be instantiated without a reduction."""
        with pytest.raises(TypeError):
            IncrementalReducer()

    def test_a_reducer_must_decide_how_to_restrict_to_samples(self):
        """A reducer without ``for_samples`` cannot be instantiated.

        Inheriting ``return self`` while holding a per-sample input would pass
        every test small enough to be one block, and fail only on a posterior
        large enough to be split.
        """

        class Undecided(IncrementalReducer):
            def per_date_increment(self, delta):
                return delta

        with pytest.raises(TypeError, match="for_samples"):
            Undecided()


class TestLinkDispatch:
    """Selection of the link-specific reducer."""

    def test_identity_link_uses_identity_reducer(self, simple_fitted_mmm):
        incr = simple_fitted_mmm.incrementality
        reducer = _build_reducer(incr, incr.idata.posterior.dataset, "median")
        assert isinstance(reducer, IdentityLinkReducer)

    def test_log_link_uses_log_reducer(self, log_link_fitted_mmm):
        incr = log_link_fitted_mmm.incrementality
        reducer = _build_reducer(incr, incr.idata.posterior.dataset, "median")
        assert isinstance(reducer, LogLinkReducer)

    def test_unknown_link_raises_not_implemented(self, simple_fitted_mmm):
        """A new link must add a reducer rather than silently reuse the additive one."""
        incr = simple_fitted_mmm.incrementality
        incr.model.link = "sqrt"

        with pytest.raises(NotImplementedError, match="link='sqrt'"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_invalid_central_tendency_raises(self, simple_fitted_mmm):
        incr = simple_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="central_tendency must be"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mode"
            )

    def test_central_tendency_is_a_no_op_for_identity_link(self, simple_fitted_mmm):
        """The Normal likelihood's mean equals its median, so both agree."""
        incr = simple_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(
            frequency="all_time", central_tendency="median"
        )
        mean = incr.compute_incremental_contribution(
            frequency="all_time", central_tendency="mean"
        )

        xr.testing.assert_allclose(median, mean)

    def test_truncated_normal_refuses_mean_central_tendency(
        self, truncated_normal_fitted_mmm
    ):
        """An offset correction cannot be folded into the reducer's scale.

        Truncation shifts ``E[y]`` off ``mu`` by an amount that is nonlinear in
        ``mu``, so it neither cancels in the difference of two predictions nor
        survives as a factor.  Returning ``1.0``, which is what happened before
        the correction was likelihood-aware, is the bug this refuses to
        reproduce.  The median needs no correction, so it still works, and the
        message has to point at the entry point that *can* apply the offset.
        """
        incr = truncated_normal_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(frequency="all_time")
        assert np.isfinite(median.values).all()

        with pytest.raises(ValueError, match="is an offset, not a factor"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mean"
            )

        # The other entry point corrects a level, so it does apply the offset.
        corrected = (
            truncated_normal_fitted_mmm.compute_counterfactual_contributions_dataset(
                central_tendency="mean"
            )
        )
        uncorrected = (
            truncated_normal_fitted_mmm.compute_counterfactual_contributions_dataset(
                central_tendency="median"
            )
        )
        assert not corrected["intercept"].equals(uncorrected["intercept"])

    def test_missing_baseline_response_raises(self, log_link_fitted_mmm):
        """A posterior stripped of the response-scale prediction fails clearly."""
        incr = log_link_fitted_mmm.incrementality
        posterior = incr.idata.posterior.dataset.drop_vars("mu_original_scale")

        with pytest.raises(ValueError, match="mu_original_scale"):
            _build_reducer(incr, posterior, "median")

    def test_fixed_sigma_lognormal_refuses_mean_central_tendency(
        self, log_link_fixed_sigma_fitted_mmm
    ):
        """A fixed LogNormal sigma leaves no ``y_sigma`` to build the correction from.

        The median scale needs no correction, so it still works; asking for the
        mean has to fail with a message naming the missing variable rather than
        silently returning median-scale numbers.
        """
        incr = log_link_fixed_sigma_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(frequency="all_time")
        assert np.isfinite(median.values).all()

        with pytest.raises(ValueError, match="y_sigma"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mean"
            )
