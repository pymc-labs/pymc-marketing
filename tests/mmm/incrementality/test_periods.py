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
"""Calendar arithmetic on the fitted date axis."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from pymc_marketing.mmm.counterfactual import EvaluationWindows
from pymc_marketing.mmm.incrementality.periods import (
    _create_period_groups,
    _validate_input,
)


class TestHelperMethods:
    """Tests for extracted helper methods."""

    def test_validate_input(self, incrementality_lite):
        """None dates default to data bounds; invalid ranges are rejected."""
        incr, _ = incrementality_lite
        dates = incr.data.dates

        # None dates default to data bounds
        start, end = _validate_input(incr, None, None)
        assert start == dates[0]
        assert end == dates[-1]

        # Start before data raises
        with pytest.raises(ValueError, match="before fitted data"):
            _validate_input(incr, "1900-01-01", None)

        # End after data raises
        with pytest.raises(ValueError, match="after fitted data"):
            _validate_input(incr, None, "2099-12-31")

        # Reversed range raises
        with pytest.raises(ValueError, match="is after"):
            _validate_input(incr, dates[-1], dates[0])

    def test_an_interior_window_reaches_l_max_either_side(self, incrementality_lite):
        """An interior period reaches l_max fitted dates either side."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))

        # Pick a period well within the data
        mid_idx = len(dates) // 2

        # Only run test if the period is far enough from boundaries
        if mid_idx >= l_max and (len(dates) - 1 - mid_idx) >= l_max:
            windows = EvaluationWindows.build(
                periods=[(dates[mid_idx], dates[mid_idx])],
                dates=dates,
                l_max=l_max,
                freq_offset=freq_offset,
            )
            assert windows.windows[0].n_actual == 2 * l_max + 1

    def test_a_boundary_window_is_clamped_to_the_data(self, incrementality_lite):
        """A boundary period's window stops at the data instead of padding past it.

        There is no history before the first fitted date to supply, and the
        graph's own adstock already pads with zeros there.  Synthesising rows
        instead would be inert for spend but not for an effect whose contribution
        at zero spend is its own intercept.
        """
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))

        windows = EvaluationWindows.build(
            periods=[(dates[0], dates[0])],
            dates=dates,
            l_max=l_max,
            freq_offset=freq_offset,
        )
        # No dates exist before dates[0], so the window starts there and only
        # carries the carry-out side.
        assert windows.windows[0].actual_dates[0] == dates[0]
        assert windows.windows[0].n_actual == l_max + 1

    def test_full_axis_windows_span_every_fitted_date(self, incrementality_lite):
        """Full-axis mode gives every period the complete date axis."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        periods = _create_period_groups(incr.data.dates, dates[0], dates[-1], "monthly")

        windows = EvaluationWindows.build(
            periods=periods,
            dates=dates,
            l_max=l_max,
            freq_offset=freq_offset,
            full_axis=True,
        )

        assert windows.max_window == len(dates)
        assert all(window.n_actual == len(dates) for window in windows.windows)
        # Each period still knows its own bounds, which is what keeps the
        # perturbation and the aggregation period-specific.
        assert [(w.start, w.end) for w in windows.windows] == list(periods)

    def test_build_counterfactual_scenarios_shape(self, incrementality_lite):
        """Counterfactual array has correct shape."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        extra_shape = baseline_array.shape[1:]

        periods = _create_period_groups(incr.data.dates, dates[0], dates[-1], "monthly")
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )

        scenarios = windows.build_scenarios(
            baseline_array=baseline_array,
            counterfactual_spend_factor=0.0,
            dtype="float64",
            channel_axis=None,
            n_channels=baseline_array.shape[-1],
            estimand="per_channel",
        )

        # Separable mode: one all-channels scenario per period.
        assert scenarios.spend.shape == (
            len(periods),
            windows.max_window,
            *extra_shape,
        )
        assert [window.end for window in windows.windows] == [end for _, end in periods]
        # Every channel of a period reads that period's single scenario.
        assert {
            scenarios.rows[(0, channel)] for channel in range(baseline_array.shape[-1])
        } == {0}

    def test_build_counterfactual_scenarios_factor_applied(self, incrementality_lite):
        """Counterfactual factor is only applied to target period dates."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        extra_shape = baseline_array.shape[1:]

        # Use "original" frequency: each period is a single date
        periods = _create_period_groups(
            incr.data.dates, dates[0], dates[-1], "original"
        )
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )

        def build(factor):
            return windows.build_scenarios(
                baseline_array=baseline_array,
                counterfactual_spend_factor=factor,
                dtype="float64",
                channel_axis=None,
                n_channels=baseline_array.shape[-1],
                estimand="per_channel",
            ).spend

        # Factor = 0 should zero out only the target date
        cf_array_zero = build(0.0)
        # Factor = 1 (no change) should preserve all data
        cf_array_one = build(1.0)

        # With factor=0, some values should be zero (the target period dates)
        assert (cf_array_zero == 0).any()
        # With factor=1, counterfactual should equal baseline (no modification)
        # within padded windows
        expected_baseline = np.zeros(
            (len(periods), windows.max_window, *extra_shape), dtype="float64"
        )
        for i, window in enumerate(windows.windows):
            expected_baseline[i, : window.n_actual] = baseline_array[
                window.in_window
            ].astype("float64")
        np.testing.assert_allclose(cf_array_one, expected_baseline)

    def test_invalid_frequency_raises_validation_error(self, incrementality_lite):
        """Invalid frequency raises pydantic ValidationError."""
        incr, _ = incrementality_lite

        with pytest.raises(ValidationError):
            _create_period_groups(
                incr.data.dates,
                pd.Timestamp("2023-01-01"),
                pd.Timestamp("2023-03-31"),
                "biweekly",  # invalid
            )
