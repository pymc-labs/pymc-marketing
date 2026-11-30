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
"""The ratios: contribution over spend, spend over contribution, marginal."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pymc_marketing.mmm import incrementality as incrementality_module
from pymc_marketing.mmm.incrementality.spend import _aggregate_spend
from tests.mmm.incrementality.conftest import (
    compute_ground_truth_incremental_by_period,
    source_spend,
)


class TestConvenienceFunctions:
    """Test convenience wrapper functions."""

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    def test_contribution_over_spend_matches_the_oracle(
        self, simple_fitted_mmm, simple_mmm_data, frequency
    ):
        """ROAS against a numerator and a denominator the module did not compute.

        Both halves are independent: the increment comes from the
        ``sample_posterior_predictive`` oracle, the spend from the fixture's own
        frame.  Dividing the module's own increment by the module's own spend --
        as this test used to -- checks the division and would pass with an
        arbitrarily wrong increment, which is the whole of what ROAS is.
        """
        roas = simple_fitted_mmm.incrementality.contribution_over_spend(
            frequency=frequency
        )
        increment = compute_ground_truth_incremental_by_period(
            simple_fitted_mmm, frequency=frequency
        )
        spend = source_spend(
            simple_mmm_data["X"], frequency, simple_fitted_mmm.channel_columns
        )

        assert roas.size > 0  # sanity check
        assert not np.isnan(roas).any()  # sanity check
        xr.testing.assert_allclose(roas, increment / spend, rtol=1e-6)

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    def test_marginal_contribution_over_spend_matches_the_oracle(
        self, simple_fitted_mmm, simple_mmm_data, frequency
    ):
        """mROAS is equation (11): a 1 % perturbation over 1 % of the spend.

        Same independence as the total: the numerator is the oracle's increment at
        ``alpha = 1.01`` and the denominator is one percent of the source frame's
        spend, so the factor and the divisor are checked rather than cancelled.
        """
        spend_increase_pct = 0.01

        mroas = simple_fitted_mmm.incrementality.marginal_contribution_over_spend(
            frequency=frequency, spend_increase_pct=spend_increase_pct
        )
        increment = compute_ground_truth_incremental_by_period(
            simple_fitted_mmm,
            frequency=frequency,
            counterfactual_spend_factor=1.0 + spend_increase_pct,
        )
        spend = source_spend(
            simple_mmm_data["X"], frequency, simple_fitted_mmm.channel_columns
        )

        assert not np.isnan(mroas).any()  # sanity check
        xr.testing.assert_allclose(
            mroas, increment / (spend_increase_pct * spend), rtol=1e-6
        )

    def test_contribution_over_spend_handles_zero_spend(self, simple_fitted_mmm):
        """Test that zero spend results in NaN ROAS."""
        from unittest.mock import patch

        incr = simple_fitted_mmm.incrementality

        # Get actual spend and inject a zero entry
        spend = _aggregate_spend(incr, "original")
        zero_spend = spend.copy(deep=True)
        zero_date = zero_spend.date.values[0]
        zero_channel = zero_spend.channel.values[0]
        zero_spend.loc[dict(date=zero_date, channel=zero_channel)] = 0.0

        with patch.object(
            incrementality_module, "_aggregate_spend", return_value=zero_spend
        ):
            roas = incr.contribution_over_spend(frequency="original")

        # Where spend is zero, ROAS should be NaN
        zero_roas = roas.sel(date=zero_date, channel=zero_channel)
        assert np.isnan(zero_roas).all(), "Expected NaN ROAS where spend is zero"

        # Where spend is non-zero, ROAS should be finite
        nonzero_roas = roas.sel(channel=zero_spend.channel.values[1])
        assert np.isfinite(nonzero_roas).all(), (
            "Expected finite ROAS where spend is non-zero"
        )

    def test_spend_over_contribution_is_reciprocal(self, simple_fitted_mmm):
        """Test that CAC is reciprocal of ROAS."""
        incr = simple_fitted_mmm.incrementality
        roas = incr.contribution_over_spend(frequency="all_time")
        cac = incr.spend_over_contribution(frequency="all_time")

        expected_cac = 1.0 / roas
        xr.testing.assert_allclose(cac, expected_cac)

    def test_marginal_less_than_total_for_saturation(self, simple_fitted_mmm):
        """Test that marginal ROAS < total ROAS for saturating response."""
        incr = simple_fitted_mmm.incrementality

        total_roas = incr.contribution_over_spend(frequency="all_time")
        marginal_roas = incr.marginal_contribution_over_spend(
            frequency="all_time",
            spend_increase_pct=0.01,
        )

        mean_total = total_roas.mean(dim=["chain", "draw"])
        mean_marginal = marginal_roas.mean(dim=["chain", "draw"])

        # For saturating curves, marginal should be less than total
        assert (mean_marginal < mean_total).any()

    @pytest.mark.parametrize(
        "method_name",
        [
            "contribution_over_spend",
            "spend_over_contribution",
            "marginal_contribution_over_spend",
        ],
    )
    def test_convenience_functions_support_period_filtering(
        self, simple_fitted_mmm, method_name
    ):
        """Test that convenience functions accept start_date/end_date."""
        incr = simple_fitted_mmm.incrementality
        all_dates = pd.to_datetime(simple_fitted_mmm.idata.fit_data.date.values)
        mid_date = all_dates[len(all_dates) // 2]

        method = getattr(incr, method_name)
        result = method(
            frequency="original",
            start_date=all_dates[0],
            end_date=mid_date,
        )

        assert len(result.date) < len(all_dates)

    @pytest.mark.parametrize(
        "method_name",
        [
            "contribution_over_spend",
            "spend_over_contribution",
            "marginal_contribution_over_spend",
        ],
    )
    def test_convenience_functions_support_num_samples(
        self, simple_fitted_mmm, method_name
    ):
        """Test that num_samples subsamples the posterior."""
        incr = simple_fitted_mmm.incrementality

        method = getattr(incr, method_name)
        result = method(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )
        assert result.sizes["draw"] == 10
