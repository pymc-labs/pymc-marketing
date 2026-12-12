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
"""The carryover split over time, and the layout it shares."""

import json

import numpy as np
import pandas as pd
import pytensor.xtensor as ptx
import pytest
import xarray as xr

from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.counterfactual import EvaluationWindows
from pymc_marketing.mmm.incrementality import carryover as carryover_module
from pymc_marketing.mmm.incrementality import kernel as kernel_module
from pymc_marketing.mmm.incrementality.arguments import validate_horizon
from pymc_marketing.mmm.incrementality.carryover import stack_current_future
from pymc_marketing.mmm.incrementality.closed_form import (
    _cut_periods,
    _lags_within_window,
    _sum_by_period,
)
from pymc_marketing.mmm.incrementality.guards import check_reach_supports_split
from pymc_marketing.mmm.incrementality.periods import current_window_end
from pymc_marketing.mmm.incrementality.readouts import (
    PeriodCurrentFuture,
    ReadoutContext,
)
from pymc_marketing.mmm.spend_reach import SpendReach
from pymc_marketing.mmm.transformers import ConvMode, batched_convolution
from tests.mmm.conftest import mock_fit
from tests.mmm.incrementality.conftest import forbid_evaluation


class TestSplitIncrementalContribution:
    """``split_incremental_contribution_over_time`` and its reduction.

    The reduction is ``split_incremental_contribution_current_future``; issue
    #2941, PR 1.
    """

    @staticmethod
    def _row_sums(matrix):
        """Sum each row and relabel it the way the incrementality API does."""
        summed = matrix.sum("realization_date")
        if "spend_date" in summed.dims:
            summed = summed.rename(spend_date="date")
        return summed.drop_vars(
            ["period_start", "spend_date"], errors="ignore"
        ).transpose(*matrix.dims[:2], ...)

    @staticmethod
    def _per_spend_date(split, name):
        """``split[name]`` relabelled onto ``date``, with only its own coords."""
        values = split[name]
        if "spend_date" in values.dims:
            values = values.rename(spend_date="date")
        return values.drop_vars(
            ["complete", "period_start", "spend_date"], errors="ignore"
        )

    @staticmethod
    def _any_nan_per_row(values):
        """Whether each spend date has a NaN anywhere in its cells."""
        return values.isnull().any([d for d in values.dims if d != "spend_date"])

    @pytest.mark.parametrize(
        "model_fixture, frequency, counterfactual_spend_factor",
        [
            ("simple_fitted_mmm", "original", 0.0),
            ("simple_fitted_mmm", "monthly", 0.0),
            ("simple_fitted_mmm", "all_time", 0.0),
            ("simple_fitted_mmm", "monthly", 1.01),
            ("panel_fitted_mmm", "monthly", 0.0),
            ("monthly_fitted_mmm", "original", 0.0),
            ("time_varying_media_fitted_mmm", "original", 0.0),
            ("time_varying_intercept_fitted_mmm", "monthly", 0.0),
            ("adstock_last_fitted_mmm", "original", 0.0),
            ("adstock_last_fitted_mmm", "monthly", 0.0),
            ("log_link_fitted_mmm", "monthly", 0.0),
            ("log_link_fitted_mmm", "all_time", 0.0),
            ("log_link_fitted_mmm", "original", 1.01),
            ("log_link_panel_fitted_mmm", "monthly", 0.0),
            ("funnel_log_link_fitted_mmm", "monthly", 0.0),
        ],
    )
    def test_rows_reconcile_with_incremental_contribution(
        self, request, model_fixture, frequency, counterfactual_spend_factor
    ):
        """Summing a row over realization dates gives today's incrementality."""
        mmm = request.getfixturevalue(model_fixture)
        incr = mmm.incrementality

        matrix = incr.split_incremental_contribution_over_time(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )
        expected = incr.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

        assert matrix.dims[:2] == ("chain", "draw")
        assert "realization_date" in matrix.dims
        assert ("spend_date" in matrix.dims) == (frequency != "all_time")
        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_adstock_last_matches_the_analytic_split(
        self, simple_mmm_data, adstock_last_fitted_mmm
    ):
        """Each row is the saturated spend spread over the adstock kernel.

        With saturation before carryover the response is separable by cohort,
        so the split has a closed form: spend on date ``s`` lands on ``s + l``
        as ``target_scale * beta * saturation(x_s / channel_scale) * w_l`` with
        ``w_l = alpha**l / sum_k alpha**k`` for ``l < l_max``, and nothing at
        ``l_max`` or beyond (up to floating-point noise from the difference of
        two forward passes).  This pins the entries to numbers computed outside
        the pipeline, not to the pipeline's own row sums.
        """
        mmm = adstock_last_fitted_mmm
        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original"
        )
        post = mmm.idata.posterior
        scalers = mmm.scalers
        l_max = mmm.adstock.l_max

        spend_dates = pd.DatetimeIndex(matrix.spend_date.values)
        realization = pd.DatetimeIndex(matrix.realization_date.values)
        assert realization[0] == spend_dates[0]
        n_spend, n_real = len(spend_dates), len(realization)
        lag = xr.DataArray(
            np.arange(n_real)[None, :] - np.arange(n_spend)[:, None],
            dims=("spend_date", "realization_date"),
        )

        x = xr.DataArray(
            simple_mmm_data["X"][["channel_1", "channel_2", "channel_3"]].to_numpy(),
            dims=("spend_date", "channel"),
            coords={"channel": ["channel_1", "channel_2", "channel_3"]},
        )
        lam_x = post["saturation_lam"] * x / scalers["_channel"]
        saturated = (
            post["saturation_beta"] * (1 - np.exp(-lam_x)) / (1 + np.exp(-lam_x))
        )
        alpha = post["adstock_alpha"]
        in_kernel = (lag >= 0) & (lag < l_max)
        weight = (alpha ** lag.clip(0, l_max - 1)).where(in_kernel, 0.0)
        weight = weight / sum(alpha**k for k in range(l_max))
        expected = (scalers["_target"] * saturated * weight).transpose(*matrix.dims)

        observed = matrix.coords["observed"]
        np.testing.assert_allclose(
            matrix.where(observed).values,
            expected.where(observed).values,
            rtol=1e-6,
            atol=1e-10,
        )
        at_l_max = np.abs(matrix.where(lag == l_max)).max(
            ("spend_date", "realization_date")
        )
        assert float(at_l_max.max()) < 1e-9 * float(np.abs(matrix).max())

    def test_no_carryover_gives_a_diagonal(self, no_carryover_fitted_mmm):
        """With ``l_max=1`` every row's increment sits on its own date.

        Nothing reaches past the spend date, so nothing is unobserved either:
        the last date's spend lands entirely on the last date.
        """
        incr = no_carryover_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency="original")
        spend = pd.DatetimeIndex(matrix.spend_date.values)
        realization = pd.DatetimeIndex(matrix.realization_date.values)
        off_diagonal = xr.DataArray(
            spend.values[:, None] != realization.values[None, :],
            dims=("spend_date", "realization_date"),
        )

        assert matrix.attrs["effective_horizon"] == 0
        assert bool(matrix.coords["observed"].all())
        assert not bool(matrix.isnull().any())
        mean = matrix.mean(("chain", "draw"))
        assert np.all(np.abs(mean.where(off_diagonal, 0.0)) < 1e-10)
        diagonal = mean.where(~off_diagonal).sum("realization_date")
        assert np.all(np.abs(diagonal) > 0)

        split = incr.split_incremental_contribution_current_future(frequency="original")
        assert bool(split["complete"].all())
        assert bool((split["future"] == 0).all())
        assert not bool(split["current"].isnull().any())

    def test_truncated_cohorts_are_marked_unobserved(self, simple_fitted_mmm):
        """Carryover past the last fitted date is NaN and observed=False."""
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )
        )
        dates = pd.DatetimeIndex(simple_fitted_mmm.idata.fit_data.date.values)
        observed = matrix.coords["observed"]
        horizon = matrix.attrs["effective_horizon"]

        # The realization axis runs past the data exactly as far as the last
        # date's carryover reaches, so the missing tail is visible.
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=horizon)
        assert int((~observed.isel(spend_date=-1)).sum()) == horizon
        assert bool(observed.isel(spend_date=0).all())
        assert bool(matrix.where(~observed).isnull().all())
        assert not bool(matrix.where(observed).isnull().all("realization_date").any())
        assert json.loads(matrix.attrs["warnings"])

    @pytest.mark.parametrize(
        "frequency, expected",
        [
            # Weekly spend over 14 dates with a 9-lag kernel: the cohort at index
            # 4 lands its last carryover on the last fitted date, index 5 does not.
            ("original", [True] * 5 + [False] * 9),
            # January's last spend (2023-01-29) plus 9 weeks is 2023-04-02, the
            # last fitted date, so January is complete; February is not.
            ("monthly", [True, False, False, False]),
        ],
    )
    def test_complete_cohorts_end_at_the_measured_reach(
        self, simple_fitted_mmm, frequency, expected
    ):
        """The boundary cohort is complete, the one after it is not.

        A cut-off one date too late flags a fully observed cohort as truncated;
        one date too early hides a truncated one.  Pinning the boundary catches
        both, which comparing the first row with the last cannot.
        """
        incr = simple_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        split = incr.split_incremental_contribution_current_future(frequency=frequency)

        assert matrix.attrs["effective_horizon"] == 9
        complete = matrix.coords["observed"].all("realization_date")
        assert complete.values.tolist() == expected
        assert split["complete"].values.tolist() == expected
        future = split["future"]
        assert not bool(future.isel(spend_date=complete.values).isnull().any())
        assert bool(future.isel(spend_date=~complete.values).isnull().all())

    def test_a_partial_last_period_is_unobserved_from_its_last_spend(
        self, simple_fitted_mmm
    ):
        """The tail of a period the data ends inside starts from its spend.

        April 2023 runs to 04-30 but the data ends on 04-02, its only spend.
        That spend reaches 9 weeks on, to 06-04; the April dates after 04-02
        carry none of it beyond what that reach covers.
        """
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )
        )
        april = matrix.coords["observed"].isel(spend_date=-1)
        unobserved = pd.DatetimeIndex(april.realization_date.values[~april.values])

        assert unobserved[0] == pd.Timestamp("2023-04-09")
        assert unobserved[-1] == pd.Timestamp("2023-06-04")
        assert len(unobserved) == 9

    def test_attrs(self, simple_fitted_mmm):
        """The matrix says what it is and what it assumed."""
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )
        )

        assert matrix.attrs["estimand"] == "counterfactual"
        assert matrix.attrs["method"] == "pipeline"
        # A plain adstock's kernel covers lags 0..l_max-1, so exactly l_max - 1.
        assert matrix.attrs["effective_horizon"] == simple_fitted_mmm.adstock.l_max - 1
        assumptions = json.loads(matrix.attrs["assumptions"])
        assert assumptions["adstock_first"] is True
        assert assumptions["l_max"] == simple_fitted_mmm.adstock.l_max
        assert assumptions["frequency"] == "monthly"
        assert assumptions["evaluation"] == "window"
        assert isinstance(json.loads(matrix.attrs["warnings"]), list)

    @pytest.mark.parametrize(
        "fixture, frequency, n_notes",
        [
            # Some months run past the data: one note.
            ("simple_fitted_mmm", "monthly", 1),
            # No carryover and nothing to say: an empty list, which h5netcdf
            # would read back as a float array.
            ("no_carryover_fitted_mmm", "original", 0),
        ],
    )
    def test_results_can_be_written_to_netcdf(
        self, request, fixture, frequency, n_notes, tmp_path
    ):
        """Both outputs persist next to the idata, attributes included.

        Written with the scipy engine, the one a plain install falls back to,
        which refuses list attributes outright.
        """
        incr = request.getfixturevalue(fixture).incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        split = incr.split_incremental_contribution_current_future(frequency=frequency)
        assert len(json.loads(matrix.attrs["warnings"])) == n_notes

        matrix.to_netcdf(tmp_path / "matrix.nc", engine="scipy")
        split.to_netcdf(tmp_path / "split.nc", engine="scipy")

        with xr.open_dataarray(tmp_path / "matrix.nc", engine="scipy") as reloaded:
            for name in ("assumptions", "effective_horizon"):
                assert reloaded.attrs[name] == matrix.attrs[name]
            assert json.loads(reloaded.attrs["warnings"]) == json.loads(
                matrix.attrs["warnings"]
            )
            np.testing.assert_array_equal(
                reloaded.coords["observed"].values, matrix.coords["observed"].values
            )
        with xr.open_dataset(tmp_path / "split.nc", engine="scipy") as reloaded:
            assert reloaded.attrs["horizon"] == 0
            assert json.loads(reloaded.attrs["warnings"]) == json.loads(
                split.attrs["warnings"]
            )
            np.testing.assert_array_equal(
                reloaded.coords["complete"].values, split.coords["complete"].values
            )

    @pytest.mark.parametrize(
        "model_fixture",
        ["partial_channel_funnel_fitted_mmm", "funnel_log_link_fitted_mmm"],
    )
    def test_a_mediated_tail_sets_the_horizon(self, request, model_fixture):
        """A mediated path that outlives the direct one is the horizon.

        Two chained kernels of length 3 land through lag 2 + 2 = 4, past the
        direct path's 2.  The declaring fixture sizes its window to 6 by
        declaring the mediator's own ``l_max``; that is slack in the window, not
        carryover, so it moves neither the horizon nor the unobserved tail.
        """
        mmm = request.getfixturevalue(model_fixture)
        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original"
        )

        assert mmm.adstock.l_max == 3
        assert matrix.attrs["effective_horizon"] == 4
        last_row = matrix.coords["observed"].isel(spend_date=-1)
        assert int((~last_row).sum()) == 4

    def test_monthly_data_counts_its_tail_in_months(self, monthly_fitted_mmm):
        """Month-start data: the tail runs on from the last spend month.

        The last quarter spends through 2024-06-01, the last fitted date, and a
        3-month kernel carries that two months on.  Every earlier quarter's
        carryover lands inside the data.
        """
        matrix = (
            monthly_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="quarterly"
            )
        )
        observed = matrix.coords["observed"]
        last = observed.isel(spend_date=-1)
        unobserved = pd.DatetimeIndex(last.realization_date.values[~last.values])

        assert matrix.attrs["effective_horizon"] == 2
        assert observed.all("realization_date").values.tolist() == [True] * 5 + [False]
        assert unobserved.tolist() == [
            pd.Timestamp("2024-07-01"),
            pd.Timestamp("2024-08-01"),
        ]

    @pytest.mark.parametrize(
        "kwargs, error",
        [
            ({"method": "closed_form"}, NotImplementedError),
            ({"estimand": "allocation", "method": "closed_form"}, NotImplementedError),
            ({"estimand": "shapley"}, ValueError),
            ({"method": "approximate"}, ValueError),
        ],
    )
    def test_unsupported_options_raise(self, simple_fitted_mmm, kwargs, error):
        """Options for later PRs fail loudly rather than falling back."""
        with pytest.raises(error):
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly", **kwargs
            )

    def test_non_after_mode_warns_but_reconciles(self, non_after_fitted_mmm):
        """A leading kernel is reported, with a warning, and still reconciles."""
        incr = non_after_fitted_mmm.incrementality
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="monthly")
        expected = incr.compute_incremental_contribution(frequency="monthly")

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_split_current_future_rejects_non_after_mode(self, non_after_fitted_mmm):
        """Under a leading kernel there is no current/future split to report."""
        with pytest.raises(ValueError, match=r"ConvMode\.After"):
            non_after_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly"
            )

    @pytest.mark.parametrize(
        "frequency, expected",
        [
            # 24 weekly cohorts, a kernel reaching 2 lags past each: cohort 21
            # lands its last carryover on the last fitted date, 22 does not.
            ("original", [True] * 22 + [False] * 2),
            # May's last spend (05-29) plus 2 weeks is the last fitted date.
            ("monthly", [True] * 5 + [False]),
        ],
    )
    def test_full_axis_matrix_is_returned_with_observed(
        self, global_normalization_fitted_mmm, frequency, expected
    ):
        """Full-axis evaluation still returns the matrix, saying what it lacks.

        No horizon was measured, so the tail past the data is the kernel's own
        ``l_max - 1`` lags: a lower bound on what is unobserved, not nothing.
        """
        mmm = global_normalization_fitted_mmm
        incr = mmm.incrementality
        dates = incr.data.dates
        tail = mmm.adstock.l_max - 1
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        expected_total = incr.compute_incremental_contribution(frequency=frequency)

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected_total.dims),
            expected_total,
            rtol=1e-8,
        )
        observed = matrix.coords["observed"]
        assert tail == 2
        assert observed.all("realization_date").values.tolist() == expected
        assert int((~observed.isel(spend_date=-1)).sum()) == tail
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        assert bool(matrix.where(~observed).isnull().all())
        # A lower bound is not a measured horizon, so none is claimed.
        assert "effective_horizon" not in matrix.attrs
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        notes = json.loads(matrix.attrs["warnings"])
        assert any("full date axis" in note for note in notes)
        assert any("excluded by convention" in note for note in notes)

    def test_full_axis_tail_follows_the_convolution_mode(self, non_after_fitted_mmm):
        """A leading kernel's tail past the data is its own trailing lags.

        With ``l_max=4``, ``Overlap`` places ``4 // 2 = 2`` lags after the spend
        date and ``Before`` none, so only ``Overlap`` has dates past the axis.
        Neither excludes the dates before a period, and the notes say nothing
        of the kind.
        """
        mmm = non_after_fitted_mmm
        incr = mmm.incrementality
        dates = incr.data.dates
        tail = {ConvMode.Before: 0, ConvMode.Overlap: 2}[mmm.adstock.mode]
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="original")
        expected = incr.compute_incremental_contribution(frequency="original")

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        observed = matrix.coords["observed"]
        n_dates = len(dates)
        assert observed.all("realization_date").values.tolist() == (
            [True] * (n_dates - tail) + [False] * tail
        )
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        notes = json.loads(matrix.attrs["warnings"])
        assert any("full date axis" in note for note in notes)
        assert not any("excluded by convention" in note for note in notes)
        assert any("runs past the end" in note for note in notes) == bool(tail)

    def test_leading_kernel_the_probe_can_bound_still_uses_the_full_axis(
        self, simple_mmm_data
    ):
        """A ``Before`` kernel the probe can bound keeps its horizon on the full axis.

        With ``adstock_alpha`` near zero the leading weights fall below the
        probe's tolerance, so the probe bounds the reach and only lag 0 moves.
        Every non-``After`` model is still evaluated on the full axis, and the
        measured horizon is still reported.  It is ``0`` rather than
        ``l_max - 1``, so no date past the data is reported unobserved.
        """

        mmm = MMM(
            channel_columns=["channel_1", "channel_2", "channel_3"],
            date_column="date",
            target_column="target",
            control_columns=None,
            adstock=GeometricAdstock(l_max=4, mode=ConvMode.Before),
            saturation=LogisticSaturation(),
        )
        mock_fit(mmm, simple_mmm_data["X"], simple_mmm_data["y"], random_seed=42)
        posterior = mmm.idata.posterior.dataset
        mmm.idata["/posterior"] = posterior.assign(
            adstock_alpha=xr.full_like(posterior["adstock_alpha"], 1e-10)
        )
        incr = mmm.incrementality
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="original")
        expected = incr.compute_incremental_contribution(frequency="original")

        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert matrix.attrs["effective_horizon"] == 0
        assert bool(matrix.coords["observed"].all())
        assert not bool(matrix.isnull().any())
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == incr.data.dates[-1]
        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_split_current_future_rejects_full_axis(
        self, global_normalization_fitted_mmm, monkeypatch
    ):
        """No measured horizon means no future share, known before evaluating."""
        mmm = global_normalization_fitted_mmm
        assert mmm.adstock.mode == ConvMode.After
        forbid_evaluation(monkeypatch)
        with pytest.raises(ValueError, match="full date axis"):
            mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly"
            )

    @pytest.mark.parametrize("frequency", ["original", "monthly", "all_time"])
    def test_current_plus_future_is_the_increment(self, simple_fitted_mmm, frequency):
        """Where the window is observed, current + future is today's number."""
        incr = simple_fitted_mmm.incrementality
        dates = incr.data.dates
        # The all-time cohort holds the last date, so with the default range it
        # is never complete.  Ending the spend range effective_horizon (9)
        # periods early lets its whole carryover land on fitted dates.
        end_date = dates[-1 - 9] if frequency == "all_time" else None
        split = incr.split_incremental_contribution_current_future(
            frequency=frequency, end_date=end_date
        )
        expected = incr.compute_incremental_contribution(
            frequency=frequency, end_date=end_date
        )

        total = split["current"] + split["future"]
        if "spend_date" in total.dims:
            complete = split["complete"].values
            assert complete.any()
            total = total.isel(spend_date=np.flatnonzero(complete))
            total = total.rename(spend_date="date")
            expected = expected.sel(date=total.date.values)
        else:
            assert bool(split["complete"])
        total = total.drop_vars(
            ["complete", "period_start", "spend_date"], errors="ignore"
        )
        assert not bool(total.isnull().any())
        xr.testing.assert_allclose(total.transpose(*expected.dims), expected, rtol=1e-8)

    @pytest.mark.parametrize("frequency", ["original", "monthly", "all_time"])
    def test_current_is_the_same_period_increment(self, simple_fitted_mmm, frequency):
        """Same-period current is the increment without carryover.

        Independent of the band reduction: ``include_carryover=False`` sums the
        same counterfactual over the period's own dates.  The one place they
        differ is a period the data ends inside (April here), where the
        carryover still due inside the period is unobserved, so current is NaN
        rather than the truncated sum ``include_carryover=False`` reports.
        """
        incr = simple_fitted_mmm.incrementality
        split = incr.split_incremental_contribution_current_future(frequency=frequency)
        expected = incr.compute_incremental_contribution(
            frequency=frequency, include_carryover=False
        )

        current = self._per_spend_date(split, "current")
        unseen = current.isnull()
        if frequency == "monthly":
            per_row = unseen.any([d for d in unseen.dims if d != "date"])
            assert per_row.values.tolist() == [False, False, False, True]
        else:
            assert not bool(unseen.any())
        xr.testing.assert_allclose(
            current.transpose(*expected.dims),
            expected.where(~unseen.transpose(*expected.dims)),
        )

    def test_incomplete_periods_report_nan_future(self, simple_fitted_mmm):
        """A truncated window gives NaN future, not a silently short one."""
        split = simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original"
        )
        incomplete = ~split["complete"]

        assert bool(incomplete.any())
        assert bool(split["future"].where(incomplete).isnull().all())
        # At the data's own frequency the current window is the spend date
        # itself, which is always on the axis.
        assert not bool(split["current"].isnull().any())

    def test_unobserved_current_is_not_summed_as_zero(self, simple_fitted_mmm):
        """Current is NaN wherever its own window runs past the data."""
        incr = simple_fitted_mmm.incrementality
        split = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=5
        )

        # Lags 0..5 after spend at index i stay on the 14 fitted dates for i <= 8.
        assert self._any_nan_per_row(split["current"]).values.tolist() == (
            [False] * 9 + [True] * 5
        )

    def test_original_frequency_current_is_lag_zero(self, simple_fitted_mmm):
        """At the data's own frequency, current is exactly the diagonal."""
        incr = simple_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency="original")
        split = incr.split_incremental_contribution_current_future(frequency="original")

        # Pointwise: the indexer runs along spend_date, so each row picks out
        # the column on its own date.
        diagonal = matrix.sel(realization_date=matrix["spend_date"]).drop_vars(
            ["realization_date", "observed"]
        )
        xr.testing.assert_allclose(
            split["current"].drop_vars("complete"),
            diagonal.transpose(*split["current"].dims),
        )

    def test_horizon(self, simple_fitted_mmm):
        """A wider current window moves value from future to current."""
        incr = simple_fitted_mmm.incrementality
        default = incr.split_incremental_contribution_current_future(
            frequency="original"
        )
        zero = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=0
        )
        two = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=2
        )
        everything = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=default.attrs["effective_horizon"]
        )

        xr.testing.assert_allclose(default, zero)
        # Widening "current" only relabels value: the total is conserved.
        complete = default["complete"]
        xr.testing.assert_allclose(
            (two["current"] + two["future"]).where(complete, drop=True),
            (default["current"] + default["future"]).where(complete, drop=True),
        )
        assert bool((two["current"] != default["current"]).any())
        assert two.attrs["horizon"] == 2
        # The longest measured lag makes every observed cohort all current.
        np.testing.assert_allclose(
            everything["future"].where(complete, drop=True).values, 0.0, atol=1e-10
        )

    @pytest.mark.parametrize(
        "frequency, horizon, match",
        [
            # One refusal per check: the horizon on its own, then the horizon
            # against the measured reach.  The helper tests own the full matrix.
            ("monthly", 1, "frequency='original'"),
            ("original", 10, r"horizon must be in 0\.\.9"),
        ],
    )
    def test_horizon_is_validated_before_evaluating(
        self, simple_fitted_mmm, monkeypatch, frequency, horizon, match
    ):
        """A bad horizon fails before any period is evaluated."""
        forbid_evaluation(monkeypatch)
        with pytest.raises(ValueError, match=match):
            simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency=frequency, horizon=horizon
            )


class TestAllocationHelpers:
    """The pure pieces of the ``estimand="allocation"`` share split."""

    def test_row_of_dates_maps_dates_to_periods(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="W-MON")
        periods = [(dates[1], dates[2]), (dates[3], dates[3])]

        np.testing.assert_array_equal(
            carryover_module.row_of_dates(dates, periods), [-1, 0, 0, 1, -1]
        )

    def test_scatter_by_cohort_places_a_lag_by_its_spend_date(self):
        """Lag ``l`` landing on date ``t`` goes to the row of ``t - l``."""
        row_of = np.array([0, 0, 1, -1])
        landed = np.arange(1.0, 5.0).reshape(1, 1, 4)
        values = np.zeros((1, 1, 2, 4))

        carryover_module.scatter_by_cohort(values, landed, row_of=row_of, lag=1)

        # Spent on 0 and 1 (row 0) lands on 1 and 2; spent on 2 (row 1) on 3;
        # what was spent on 3 would land past the axis.
        np.testing.assert_array_equal(
            values[0, 0], [[0.0, 2.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]]
        )

    def test_scatter_by_cohort_ignores_a_lag_longer_than_the_axis(self):
        values = np.zeros((1, 1, 1, 2))

        carryover_module.scatter_by_cohort(
            values, np.ones((1, 1, 2)), row_of=np.array([0, 0]), lag=3
        )

        assert not values.any()

    def test_adstock_terms_sum_to_the_convolution(self):
        """The terms add up to ``batched_convolution`` of the spend."""
        weights = xr.DataArray([0.5, 0.3, 0.2], dims=("time since exposure",))
        spend = xr.DataArray(
            [[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 0.0]],
            dims=("date", "channel"),
        )

        terms = list(kernel_module.adstock_terms(weights, spend))
        convolved = batched_convolution(
            ptx.as_xtensor(spend.values, dims=spend.dims),
            ptx.as_xtensor(weights.values, dims=("lag",)),
            dim="date",
            kernel_dim="lag",
            mode=ConvMode.After,
        )
        expected = convolved.eval()

        assert len(terms) == 3
        np.testing.assert_allclose(sum(terms).transpose(*convolved.dims), expected)


def _band(values, dates):
    """One period's band: one chain, draw and channel."""
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values.reshape(1, 1, -1, 1),
        dims=("chain", "draw", "realization_date", "channel"),
        coords={
            "chain": [0],
            "draw": [0],
            "realization_date": pd.DatetimeIndex(dates),
            "channel": ["c"],
        },
    )


class TestSplitIncrementalContributionHelpers:
    """The pieces ``split_incremental_contribution_current_future`` is built from.

    Synthetic inputs with hand-computed answers, no model: the end-to-end tests
    in :class:`TestSplitIncrementalContribution` pin the assembled behaviour.
    """

    WEEKS = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    WEEKLY = pd.tseries.frequencies.to_offset("W-SUN")

    # Jan 1, 8, 15, 22, 29 and Feb 5: five January Sundays, then one in February.
    MONTHS = [
        (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-31")),
        (pd.Timestamp("2023-02-01"), pd.Timestamp("2023-02-28")),
        (pd.Timestamp("2023-03-01"), pd.Timestamp("2023-03-31")),
    ]

    def _month_rows(self):
        return carryover_module.row_of_dates(self.WEEKS, self.MONTHS)

    @pytest.mark.parametrize(
        "lags, expected",
        [(0, "2023-01-31"), (2, "2023-02-12")],
    )
    def test_current_window_end(self, lags, expected):
        """A zero lag leaves an off-anchor period end where it is."""
        end = current_window_end(
            pd.Timestamp("2023-01-31"), lags=lags, freq_offset=self.WEEKLY
        )

        assert end == pd.Timestamp(expected)

    @pytest.mark.parametrize(
        "l_max, expected",
        [(8, [4, 3, 2, 1, 0, 3]), (3, [2, 2, 2, 1, 0, 2])],
    )
    def test_lags_within_a_monthly_window(self, l_max, expected):
        """Week 1 of January has four more January Sundays to land on, week 5 none.

        The February date runs past the data: its window reaches Feb 26, three
        Sundays later.  The count stops at the kernel's last lag.
        """
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        spent, counted = _lags_within_window(
            self.WEEKS,
            self._month_rows(),
            current_end,
            l_max=l_max,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(spent, np.arange(6))
        np.testing.assert_array_equal(counted, expected)

    def test_lags_within_a_fixed_horizon(self):
        """At the data's own frequency with ``horizon=1`` every date counts lag 1."""
        periods = [(date, date) for date in self.WEEKS]
        current_end = pd.DatetimeIndex(
            [
                current_window_end(end, lags=1, freq_offset=self.WEEKLY)
                for _, end in periods
            ]
        )

        _, counted = _lags_within_window(
            self.WEEKS,
            carryover_module.row_of_dates(self.WEEKS, periods),
            current_end,
            l_max=4,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(counted, [1] * 6)

    def test_cut_periods(self):
        """Where the data's end cuts each month's carryover, with a reach of 3.

        January's last spend (Jan 29) reaches Feb 19, past the data but after
        January, so only its future is unobserved.  February's (Feb 5) reaches
        Feb 26, and its window covers Feb 12, so its current is unobserved and its
        future is not.  March has no spend.
        """
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        cut, current_unobserved, future_unobserved = _cut_periods(
            self.WEEKS,
            self._month_rows(),
            current_end,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(cut, [True, True, False])
        np.testing.assert_array_equal(current_unobserved, [False, True, False])
        np.testing.assert_array_equal(future_unobserved, [True, False, False])

    def test_no_reach_cuts_nothing(self):
        """A one-weight kernel lands on its spend date, inside the data."""
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        cut, current_unobserved, future_unobserved = _cut_periods(
            self.WEEKS,
            self._month_rows(),
            current_end,
            max_lag=0,
            freq_offset=self.WEEKLY,
        )

        assert not (cut.any() or current_unobserved.any() or future_unobserved.any())

    def test_sum_by_period(self):
        """Contiguous dates add up per period; a period without dates is zero."""
        values = np.array([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4)

        summed = _sum_by_period(values, np.array([0, 0, 2, 2]), 3)

        np.testing.assert_array_equal(summed, [[[3.0, 0.0, 7.0]]])
        assert _sum_by_period(values[:, :, :0], np.array([], int), 2).shape == (1, 1, 2)

    @pytest.mark.parametrize(
        "horizon, frequency, error, match",
        [
            (1.5, "original", TypeError, "integer"),
            (True, "original", TypeError, "integer"),
            (-1, "original", ValueError, "horizon must be >= 0"),
            (1, "monthly", ValueError, "frequency='original'"),
        ],
    )
    def test_validate_horizon_refuses(self, horizon, frequency, error, match):
        """Non-integers, ``bool``, negatives, and positives off ``original``."""
        with pytest.raises(error, match=match):
            validate_horizon(horizon, frequency)

    @pytest.mark.parametrize(
        "horizon, frequency, lags",
        [
            # No horizon, or zero, is the same-period default at any frequency.
            (None, "monthly", 0),
            (0, "monthly", 0),
            # A NumPy integer is an integer.
            (np.int64(2), "original", 2),
        ],
    )
    def test_validate_horizon_returns_the_lags(self, horizon, frequency, lags):
        """An accepted ``horizon`` comes back as a plain ``int`` of lags."""
        result = validate_horizon(horizon, frequency)

        assert result == lags
        assert type(result) is int

    def test_a_horizon_may_reach_exactly_the_measured_lag(self):
        """The measured horizon is the last lag allowed, not the first refused."""
        reach = SpendReach(effective_l_max=4, requires_full_axis=False, max_lag=3)

        check_reach_supports_split(reach, lags=3)
        with pytest.raises(ValueError, match=r"horizon must be in 0\.\.3"):
            check_reach_supports_split(reach, lags=4)

    def test_a_full_axis_reach_supports_no_split(self):
        """Without a measured horizon even the same-period split is refused."""
        reach = SpendReach(effective_l_max=4, requires_full_axis=True)

        with pytest.raises(ValueError, match="full date axis"):
            check_reach_supports_split(reach, lags=0)

    def _split(self, band, *, start, end, lags, dates, tail_lags):
        """Split *band* through :class:`PeriodCurrentFuture`, in one block."""
        window = EvaluationWindows.build(
            periods=[(start, end)],
            dates=dates,
            l_max=tail_lags,
            freq_offset=self.WEEKLY,
        ).windows[0]
        context = ReadoutContext(
            dates=dates, reported_order={}, tail_lags=tail_lags, freq_offset=self.WEEKLY
        )
        readout = PeriodCurrentFuture(lags)
        return readout.finish_period(
            readout.reduce_block(band, window=window, context=context),
            window=window,
            context=context,
        )

    @pytest.mark.parametrize(
        "lags, current, future",
        [(0, 1.0, 14.0), (1, 3.0, 12.0), (3, 15.0, 0.0)],
    )
    def test_split_counts_lags_after_the_period_end(self, lags, current, future):
        """Spend on one date: current is lags ``0 .. lags``, future the rest."""
        band = _band([1.0, 2.0, 4.0, 8.0], self.WEEKS[:4])

        got_current, got_future, complete = self._split(
            band,
            start=self.WEEKS[0],
            end=self.WEEKS[0],
            lags=lags,
            dates=self.WEEKS,
            tail_lags=3,
        )

        assert float(got_current.squeeze()) == current
        assert float(got_future.squeeze()) == future
        assert complete
        assert "realization_date" not in got_current.dims

    @pytest.mark.parametrize(
        "lags, current, future",
        [
            # The unobserved date is future: future is unknown, current is not.
            (1, 3.0, np.nan),
            # The unobserved date is current: current is unknown.
            (3, np.nan, 0.0),
        ],
    )
    def test_split_does_not_sum_an_unobserved_date_as_zero(self, lags, current, future):
        """A tail date makes the sum it falls in ``NaN``, and the split incomplete.

        The data ends on the third week, and the carryover reaches the fourth.
        """
        band = _band([1.0, 2.0, 4.0], self.WEEKS[:3])

        got_current, got_future, complete = self._split(
            band,
            start=self.WEEKS[0],
            end=self.WEEKS[0],
            lags=lags,
            dates=self.WEEKS[:3],
            tail_lags=3,
        )

        np.testing.assert_equal(float(got_current.squeeze()), current)
        np.testing.assert_equal(float(got_future.squeeze()), future)
        assert not complete

    def test_split_keeps_a_period_end_off_the_data_frequency(self):
        """A month ending mid-week keeps the next Sunday out of its current window.

        ``2023-01-31`` plus zero ``W-SUN`` periods rolls forward to
        ``2023-02-05``, so computing the end with a zero lag would count
        February's first week as January's current value.
        """
        band = _band([1.0, 1.0, 1.0, 1.0, 1.0, 10.0], self.WEEKS)

        current, future, _ = self._split(
            band,
            start=pd.Timestamp("2023-01-01"),
            end=pd.Timestamp("2023-01-31"),
            lags=0,
            dates=self.WEEKS,
            tail_lags=1,
        )

        assert float(current.squeeze()) == 5.0
        assert float(future.squeeze()) == 10.0

    @staticmethod
    def _per_period(values):
        """One ``(geo, channel, chain, draw)`` array per period, out of order."""
        return [
            xr.DataArray(
                np.full((1, 1, 1, 1), value),
                dims=("geo", "channel", "chain", "draw"),
                coords={"geo": ["g"], "channel": ["c"], "chain": [0], "draw": [0]},
            )
            for value in values
        ]

    def test_stack_current_future(self):
        """Periods stack on ``spend_date``, with the share and both coordinates."""
        spend_dates = pd.DatetimeIndex(["2023-01-31", "2023-02-28"])
        period_starts = pd.DatetimeIndex(["2023-01-01", "2023-02-01"])

        result = stack_current_future(
            self._per_period([3.0, -1.0]),
            self._per_period([1.0, 1.0]),
            [True, False],
            spend_dates=spend_dates,
            period_starts=period_starts,
            frequency="monthly",
            custom_dims=["geo"],
        )

        assert result["current"].dims == (
            "chain",
            "draw",
            "spend_date",
            "channel",
            "geo",
        )
        # 1 / (3 + 1); a zero total leaves no share, not 1 / 0.
        np.testing.assert_equal(
            result["future_share"].squeeze(("chain", "draw", "channel", "geo")).values,
            [0.25, np.nan],
        )
        np.testing.assert_array_equal(
            result.coords["spend_date"].values, spend_dates.values
        )
        np.testing.assert_array_equal(
            result.coords["period_start"].values, period_starts.values
        )
        assert result.coords["complete"].values.tolist() == [True, False]

    def test_stack_current_future_all_time(self):
        """``all_time`` keeps the single period's labels as scalar coordinates."""
        result = stack_current_future(
            self._per_period([3.0]),
            self._per_period([1.0]),
            [True],
            spend_dates=pd.DatetimeIndex(["2023-04-02"]),
            period_starts=pd.DatetimeIndex(["2023-01-01"]),
            frequency="all_time",
            custom_dims=["geo"],
        )

        assert result["future_share"].dims == ("chain", "draw", "channel", "geo")
        assert result.coords["spend_date"].values == np.datetime64("2023-04-02")
        assert result.coords["period_start"].values == np.datetime64("2023-01-01")
        assert bool(result.coords["complete"])
