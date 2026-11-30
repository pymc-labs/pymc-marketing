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
"""Incremental contribution over periods, for the identity and the log link."""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pymc_marketing
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation, LogSaturation
from pymc_marketing.mmm.incrementality import Incrementality
from pymc_marketing.mmm.incrementality.periods import _create_period_groups
from pymc_marketing.mmm.incrementality.spend import _aggregate_spend
from tests.mmm.conftest import mock_fit
from tests.mmm.incrementality.conftest import (
    _fit_dataset_ordered_panel_mmm,
    compute_ground_truth_incremental_by_period,
    compute_log_link_ground_truth_by_period,
    evaluate_under_spend,
    source_spend,
)


@pytest.fixture(scope="module")
def per_geo_scaled_dataset_ordered_panel_fitted_mmm():
    """The unsorted panel MMM with one target scale per geo.

    The identity reducer multiplies every increment by the target scale, so
    with a ``geo`` axis on the scale a geo paired with another's scale is off
    by the size ratio, a factor of three or more.
    """
    mmm = _fit_dataset_ordered_panel_mmm(
        scaling={
            "target": {"method": "max", "dims": ()},
            "channel": {"method": "max", "dims": ()},
        }
    )
    assert mmm.model["target_scale"].type.ndim == 1
    return mmm


@pytest.fixture(scope="module")
def log_link_dataset_ordered_panel_fitted_mmm():
    """The unsorted panel MMM under a log link.

    The log reducer weights every increment by the baseline response
    ``mu_original_scale``, which carries a ``geo`` axis.
    """
    return _fit_dataset_ordered_panel_mmm(link="log", saturation=LogSaturation())


@pytest.fixture(scope="module")
def saturation_first_dataset_ordered_panel_fitted_mmm():
    """The unsorted, per-geo-scaled panel MMM with saturation before the adstock.

    The class of model the closed form is exact for, whose saturation stage is
    evaluated through PyMC on the spend in ``constant_data``.
    """
    return _fit_dataset_ordered_panel_mmm(
        adstock_first=False,
        scaling={
            "target": {"method": "max", "dims": ()},
            "channel": {"method": "max", "dims": ()},
        },
    )


_INCREMENT_ROUTES = {
    "per_channel": lambda incr: incr.compute_incremental_contribution(
        frequency="all_time"
    ),
    "per_channel_mean": lambda incr: incr.compute_incremental_contribution(
        frequency="all_time", central_tendency="mean"
    ),
    "marginal": lambda incr: incr.compute_incremental_contribution(
        frequency="monthly", counterfactual_spend_factor=1.01
    ),
    "joint": lambda incr: incr.compute_joint_incremental_contribution(
        frequency="all_time"
    ),
    "over_time": lambda incr: incr.split_incremental_contribution_over_time(
        frequency="monthly"
    ),
    "current_future": (
        lambda incr: incr.split_incremental_contribution_current_future(
            frequency="monthly"
        )
    ),
    "allocation": lambda incr: incr.split_incremental_contribution_over_time(
        frequency="monthly", estimand="allocation"
    ),
    "closed_form_over_time": (
        lambda incr: incr.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )
    ),
    "closed_form_allocation": (
        lambda incr: incr.split_incremental_contribution_over_time(
            frequency="monthly", estimand="allocation", method="closed_form"
        )
    ),
    "closed_form_current_future": (
        lambda incr: incr.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )
    ),
}


_ROUTES_BY_MODEL = {
    "log_link_dataset_ordered_panel_fitted_mmm": (
        "per_channel",
        "per_channel_mean",
        "marginal",
        "joint",
        "over_time",
    ),
    "per_geo_scaled_dataset_ordered_panel_fitted_mmm": (
        "per_channel",
        "joint",
        "over_time",
        "current_future",
        "allocation",
    ),
    "saturation_first_dataset_ordered_panel_fitted_mmm": (
        "closed_form_over_time",
        "closed_form_allocation",
        "closed_form_current_future",
    ),
}


_CYCLE = [1, 2, 0]


_INVERSE_CYCLE = [2, 0, 1]


def _assert_same_increments(result, expected) -> None:
    """Assert ``result`` holds ``expected``'s numbers under ``expected``'s labels.

    The current/future split is a Dataset whose variables share one layout.
    """
    layout = (
        expected["current"] if isinstance(expected, xr.Dataset) else expected
    ).dims
    labels = {
        name: expected[name].values
        for name in ("geo", "channel")
        if name in expected.dims
    }
    xr.testing.assert_allclose(
        result.sel(labels).transpose(*layout), expected, rtol=1e-8
    )


class TestIncrementality:
    """Tests for compute_incremental_contribution and supporting methods."""

    @pytest.mark.parametrize(
        "model_fixture, frequency, include_carryover, counterfactual_spend_factor",
        [
            ("simple_fitted_mmm", "original", True, 0.0),
            ("simple_fitted_mmm", "monthly", True, 0.0),
            ("simple_fitted_mmm", "all_time", True, 0.0),
            ("simple_fitted_mmm", "monthly", False, 0.0),
            ("simple_fitted_mmm", "monthly", True, 1.01),
            ("panel_fitted_mmm", "monthly", True, 0.0),
            ("panel_fitted_mmm", "all_time", True, 1.01),
            ("dataset_ordered_panel_fitted_mmm", "all_time", True, 0.0),
            ("dataset_ordered_panel_fitted_mmm", "monthly", True, 1.01),
            ("monthly_fitted_mmm", "original", True, 0.0),
            ("time_varying_media_fitted_mmm", "original", True, 0.0),
            ("time_varying_media_fitted_mmm", "monthly", True, 0.0),
            ("time_varying_media_fitted_mmm", "all_time", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "original", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "monthly", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "all_time", True, 0.0),
        ],
    )
    def test_compute_incremental_contribution_matches_ground_truth(
        self,
        request,
        model_fixture,
        frequency,
        include_carryover,
        counterfactual_spend_factor,
    ):
        """Validate incrementality against ground truth.

        For each period defined by *frequency*, the ground truth creates a
        **separate** counterfactual where only that period's spend is modified
        (all other periods retain actual spend).  This mirrors
        ``compute_incremental_contribution()`` which processes periods
        independently.
        """
        mmm = request.getfixturevalue(model_fixture)
        gt = compute_ground_truth_incremental_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )
        # check no Nans in ground truth
        assert not np.isnan(gt).any()  # sanity check
        # The identity-link reduction is a sum of differences against the
        # oracle's difference of sums, so the two agree to float rounding and
        # nothing about the algebra is approximate.  Measured across this whole
        # parametrisation the worst relative error is 2.2e-11, so the tolerance
        # keeps three orders of margin rather than the seven 1e-4 allowed.
        xr.testing.assert_allclose(result, gt, rtol=1e-8)

    def test_joint_increment_pairs_each_label_with_its_own_cell(
        self, dataset_ordered_panel_fitted_mmm
    ):
        """The joint estimand labels an unsorted custom dim like the model (#3212).

        Under an additive link with no mediation the joint increment is the
        per-channel ground truth summed over channels, so the oracle above
        carries over to the ``scope="joint"`` output, whose only non-sample dim
        is the custom one.
        """
        mmm = dataset_ordered_panel_fitted_mmm
        gt = compute_ground_truth_incremental_by_period(mmm, frequency="all_time")

        joint = mmm.incrementality.compute_joint_incremental_contribution(
            frequency="all_time"
        )

        xr.testing.assert_allclose(joint, gt.sum("channel"), rtol=1e-8)

    def test_panel_roas_divides_each_geo_by_its_own_spend(
        self, dataset_ordered_panel_fitted_mmm
    ):
        """Per-geo ROAS pairs each geo's increment with that geo's spend (#3212).

        The division aligns by label, so an increment labeled with another
        geo is divided by that geo's spend, an error of a factor of about two
        or more.
        """
        mmm = dataset_ordered_panel_fitted_mmm
        spend = mmm.xarray_dataset["_channel"].sum("date")
        expected = (
            compute_ground_truth_incremental_by_period(mmm, frequency="all_time")
            / spend
        )

        roas = mmm.incrementality.contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(roas, expected.transpose(*roas.dims), rtol=1e-8)

    @pytest.mark.parametrize(
        "model_fixture",
        [
            "dataset_ordered_panel_fitted_mmm",
            "per_geo_scaled_dataset_ordered_panel_fitted_mmm",
        ],
    )
    def test_labels_pair_with_their_cells_after_save_and_load(
        self, request, model_fixture, tmp_path
    ):
        """A reloaded model labels each geo with its own increment (#3212).

        ``MMM.load`` rebuilds the model from ``fit_data``, whose labels are
        sorted, while ``posterior`` and ``constant_data`` keep the Dataset's
        order; the rebuilt model must read every draw and input with its own
        geo, including a per-geo target scale.  Under this additive model the
        all-time zero-out increment is the stored contribution summed over
        dates.
        """
        path = tmp_path / "mmm.nc"
        request.getfixturevalue(model_fixture).save(str(path))
        loaded = MMM.load(str(path))
        expected = loaded.idata.posterior["channel_contribution_original_scale"].sum(
            "date"
        )

        result = loaded.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )

        xr.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=1e-8)

    @pytest.mark.parametrize(
        "group",
        ["posterior", "constant_data", "both_same", "both_different", "mixed"],
    )
    @pytest.mark.parametrize(
        "model_fixture, dim, route",
        [
            *[
                ("log_link_dataset_ordered_panel_fitted_mmm", "geo", route)
                for route in _ROUTES_BY_MODEL[
                    "log_link_dataset_ordered_panel_fitted_mmm"
                ]
            ],
            *[
                (model_fixture, dim, route)
                for model_fixture in (
                    "per_geo_scaled_dataset_ordered_panel_fitted_mmm",
                    "saturation_first_dataset_ordered_panel_fitted_mmm",
                )
                for dim in ("geo", "channel")
                for route in _ROUTES_BY_MODEL[model_fixture]
            ],
        ],
    )
    def test_a_reordered_axis_in_idata_leaves_every_increment_unchanged(
        self, request, model_fixture, dim, route, group
    ):
        """Storing ``geo`` or ``channel`` in another order in ``idata`` changes no number.

        The evaluator computes the change in the linear predictor in the model's
        order.  The reducer rescales it by inputs read from ``idata`` in the
        order idata stores them: ``mu_original_scale`` and the mean-scale
        correction under the log link, the per-geo target scale under the
        identity link.  The closed form and the allocation shares evaluate the
        posterior's transformations through PyMC on the spend in
        ``constant_data``.  The axis is permuted cyclically in the posterior,
        in ``constant_data``, in both the same way, in both in inverse orders
        (so the model, the posterior and the data each have their own order),
        or in the posterior while ``constant_data`` permutes the other axis.
        Each cell must still meet its own draws and inputs on every route, and
        the geos are sized ``10 : 3 : 1``, so a positional pairing shows.
        """
        mmm = request.getfixturevalue(model_fixture)
        other = "channel" if dim == "geo" else "geo"
        orders = {
            "posterior": {"posterior": {dim: _CYCLE}},
            "constant_data": {"constant_data": {dim: _CYCLE}},
            "both_same": {"posterior": {dim: _CYCLE}, "constant_data": {dim: _CYCLE}},
            "both_different": {
                "posterior": {dim: _CYCLE},
                "constant_data": {dim: _INVERSE_CYCLE},
            },
            "mixed": {"posterior": {dim: _CYCLE}, "constant_data": {other: _CYCLE}},
        }[group]
        reordered = mmm.idata.copy()
        for name, indexers in orders.items():
            reordered[name] = xr.DataTree(reordered[name].to_dataset().isel(indexers))

        expected = _INCREMENT_ROUTES[route](mmm.incrementality)
        result = _INCREMENT_ROUTES[route](Incrementality(model=mmm, idata=reordered))

        _assert_same_increments(result, expected)

    @pytest.mark.parametrize(
        "model_fixture, route",
        [
            (model_fixture, route)
            for model_fixture, routes in _ROUTES_BY_MODEL.items()
            for route in routes
        ],
    )
    def test_a_transposed_posterior_variable_leaves_every_increment_unchanged(
        self, request, model_fixture, route
    ):
        """Storing a posterior variable's dims in another order changes no number.

        Every variable with two or more non-sample dims is stored with them
        reversed, so ``saturation_lam`` and ``adstock_alpha`` are stored as
        ``(channel, geo)``: three by three, so a positional read is wrong
        without an error.  The closed form and the allocation shares evaluate
        those parameters through PyMC, which reads values in storage order
        against the dims the model declares.
        """
        mmm = request.getfixturevalue(model_fixture)
        posterior = mmm.idata["posterior"].to_dataset()
        # Every variable is stored as (chain, draw, ...), so the rest is reversed.
        transposed = posterior.assign(
            {
                name: var.transpose("chain", "draw", *reversed(var.dims[2:]))
                for name, var in posterior.data_vars.items()
                if var.ndim > 3
            }
        )
        stored = mmm.idata.copy()
        stored["posterior"] = xr.DataTree(transposed)

        expected = _INCREMENT_ROUTES[route](mmm.incrementality)
        result = _INCREMENT_ROUTES[route](Incrementality(model=mmm, idata=stored))

        _assert_same_increments(result, expected)

    def test_non_after_convolution_matches_full_axis_oracle(self, non_after_fitted_mmm):
        """The public API retains all leading kernel mass for one-date periods."""
        mmm = non_after_fitted_mmm
        dates = pd.to_datetime(mmm.idata.fit_data.date.values)
        period_date = dates[len(dates) // 2]

        expected = compute_ground_truth_incremental_by_period(
            mmm,
            frequency="original",
            start_date=period_date,
            end_date=period_date,
        )
        actual = mmm.incrementality.compute_incremental_contribution(
            frequency="original",
            start_date=period_date,
            end_date=period_date,
        )

        assert not np.isnan(expected).any()
        xr.testing.assert_allclose(actual, expected, rtol=1e-8)

    def test_negative_counterfactual_factor_raises_error(self, incrementality_lite):
        """Test that negative counterfactual factor raises ValueError."""
        incr, _ = incrementality_lite
        with pytest.raises(
            ValueError, match="counterfactual_spend_factor must be >= 0"
        ):
            incr.compute_incremental_contribution(
                frequency="all_time",
                counterfactual_spend_factor=-0.5,
            )

    def test_start_date_end_date_filters_dates(self, simple_fitted_mmm):
        """Test that start_date and end_date filter date range."""
        incr = simple_fitted_mmm.incrementality
        all_dates = pd.to_datetime(simple_fitted_mmm.idata.fit_data.date.values)
        mid_date = all_dates[len(all_dates) // 2]

        result = incr.compute_incremental_contribution(
            frequency="original",
            start_date=all_dates[0],
            end_date=mid_date,
        )

        result_dates = pd.to_datetime(result.date.values)
        assert result_dates[-1] <= mid_date
        assert len(result_dates) < len(all_dates)

    def test_num_samples_subsamples_posterior(self, simple_fitted_mmm):
        """Test that num_samples reduces draw dimension."""
        incr = simple_fitted_mmm.incrementality

        result_sub = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )

        n_chains = simple_fitted_mmm.idata.posterior.sizes["chain"]
        assert result_sub.sizes["chain"] == n_chains
        assert result_sub.sizes["draw"] == math.ceil(10 / n_chains)

    def test_num_samples_selects_whole_draws_across_chains(self, simple_fitted_mmm):
        """``num_samples`` keeps whole draws, under the posterior's labels.

        The second chain gets a rescaled ``saturation_beta`` so every
        ``(chain, draw)`` pair yields a distinct increment.  Duplicating the
        posterior instead would let a chain-major/draw-major mix-up pass
        unnoticed, since both orderings would then select equal values.  The
        labels are not ``0..n-1``, so a result relabeled by position would
        fail to line up with the posterior.
        """
        mmm = simple_fitted_mmm
        posterior = mmm.idata.posterior
        if hasattr(posterior, "dataset"):
            posterior = posterior.dataset

        posterior = posterior.assign_coords(
            chain=[7], draw=posterior.draw.values + 1000
        )
        chain2 = posterior.assign_coords(chain=[9])
        chain2["saturation_beta"] = chain2["saturation_beta"] * 0.5
        multi_chain = xr.concat([posterior, chain2], dim="chain")
        mmm.idata["posterior"] = multi_chain

        n_chains = multi_chain.sizes["chain"]
        num_samples = 11  # not a multiple of n_chains, so rounding up is exercised
        assert n_chains == 2

        full = mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        subset = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            num_samples=num_samples,
            random_state=42,
        )

        for dim in ("chain", "draw"):
            np.testing.assert_array_equal(full[dim], multi_chain[dim])
        # num_samples is a total, kept as the same draws in every chain.
        assert subset.sizes["chain"] == n_chains
        assert subset.sizes["draw"] == math.ceil(num_samples / n_chains)

        # The premise: the chains genuinely disagree, so draw identity matters.
        assert not np.allclose(full.isel(chain=0).values, full.isel(chain=1).values)

        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-10
        )

    def test_random_state_makes_subsampling_reproducible(self, simple_fitted_mmm):
        """Test that random_state ensures reproducible subsampling."""
        incr = simple_fitted_mmm.incrementality

        result1 = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )
        result2 = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )

        xr.testing.assert_allclose(result1, result2)

    def test_time_varying_intercept_no_unused_input_error(
        self, time_varying_intercept_fitted_mmm
    ):
        """Regression: time_varying_intercept without time_varying_media must not raise.

        When the model has time_varying_intercept=True but
        time_varying_media=False, ``time_index`` exists in the model but is
        not part of the ``channel_contribution`` graph.  Previously the code
        unconditionally added it as a compiled function input, causing
        ``UnusedInputError``.
        """
        incr = time_varying_intercept_fitted_mmm.incrementality
        result = incr.contribution_over_spend(frequency="all_time")
        assert result.sizes["chain"] >= 1
        assert result.sizes["draw"] >= 1

    def test_aggregate_spend_matches_data_wrapper(self, simple_fitted_mmm):
        """Test that _aggregate_spend delegates correctly to data wrapper."""
        incr = simple_fitted_mmm.incrementality

        spend_incr = _aggregate_spend(incr, frequency="monthly")

        data_monthly = simple_fitted_mmm.data.aggregate_time(
            period="monthly", method="sum"
        )
        spend_data = data_monthly.get_channel_spend()

        xr.testing.assert_allclose(spend_incr, spend_data)

    def test_create_period_groups_rejects_mid_end_date(self, incrementality_lite):
        """_create_period_groups raises ValueError for mid-period end dates."""
        incr, _ = incrementality_lite

        with pytest.raises(ValueError, match="falls in the middle of a"):
            _create_period_groups(
                incr.data.dates,
                pd.Timestamp("2023-01-01"),
                pd.Timestamp("2023-02-15"),
                "monthly",
            )


class TestLogLinkIncrementality:
    """Incrementality for multiplicative (log-link) models."""

    @pytest.mark.parametrize(
        "model_fixture, frequency, include_carryover, counterfactual_spend_factor",
        [
            ("log_link_fitted_mmm", "all_time", True, 0.0),
            ("log_link_fitted_mmm", "monthly", True, 0.0),
            ("log_link_fitted_mmm", "all_time", False, 0.0),
            # At all_time the carryover mask cannot differ (the last period
            # already ends at the last fitted date), so a monthly case is what
            # actually exercises include_carryover=False under a log link.
            ("log_link_fitted_mmm", "monthly", False, 0.0),
            ("log_link_fitted_mmm", "all_time", True, 1.01),
            # Factors strictly between 0 and 1 measure the cost of *less*
            # spend, and 1.0 is the no-op boundary of the sign convention.
            ("log_link_fitted_mmm", "all_time", True, 0.5),
            ("log_link_fitted_mmm", "all_time", True, 1.0),
            # Controls enter the baseline weight rather than cancelling.
            ("log_link_control_fitted_mmm", "all_time", True, 0.0),
            ("log_link_control_fitted_mmm", "all_time", True, 1.01),
            # HSGP media multiplier on the date-dependent evaluation path.
            ("log_link_time_varying_media_fitted_mmm", "all_time", True, 0.0),
            ("log_link_time_varying_media_fitted_mmm", "monthly", True, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", True, 0.0),
            ("log_link_panel_fitted_mmm", "monthly", True, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", False, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", True, 1.01),
        ],
    )
    def test_matches_per_channel_ground_truth(
        self,
        request,
        model_fixture,
        frequency,
        include_carryover,
        counterfactual_spend_factor,
    ):
        """Validate against brute-force per-channel response-scale counterfactuals.

        The ground truth runs one ``sample_posterior_predictive`` per
        ``(period, channel)`` on ``mu_original_scale``.  Matching it confirms
        that reading per-channel increments off a single all-channels
        perturbation stays valid under a log link, provided the baseline
        response is used as the weight.
        """
        mmm = request.getfixturevalue(model_fixture)

        gt = compute_log_link_ground_truth_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )
        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )

        assert not np.isnan(gt).any()  # sanity check
        # Increments are differences of ~1e15 response terms; a 1-ULP difference in
        # the linear predictor (pytensor>=3.2) gives ~1e-6 relative error.
        xr.testing.assert_allclose(result, gt, rtol=1e-5)

    def test_single_channel_equals_total_media_contribution(
        self, log_link_single_channel_fitted_mmm
    ):
        """With one channel, incrementality must equal the model's own counterfactual.

        ``LogLinkSpec.create_media_contribution_deterministic`` registers
        ``total_media_contribution_original_scale`` as
        ``sum_t [exp(mu) - exp(mu - mu_media)] * s``.  With a single channel
        ``mu_media`` is that channel's contribution, and ``LogSaturation`` maps
        zero spend to zero contribution, so a full-range zero-out counterfactual
        must reproduce it draw for draw.
        """
        mmm = log_link_single_channel_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            counterfactual_spend_factor=0.0,
        ).squeeze("channel", drop=True)
        expected = mmm.idata.posterior["total_media_contribution_original_scale"]

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_channel_increments_exceed_total_media_by_the_overlap(
        self, log_link_fitted_mmm
    ):
        """Per-channel increments must not sum to the total media increment.

        Under a log link, removing both channels at once is not the sum of
        removing each alone.  Writing :math:`e_m = \\exp(-v_m)`, the per-channel
        increments sum to :math:`\\sum_t \\hat{Y}_t (2 - e_1 - e_2)` while the
        joint knock-out is :math:`\\sum_t \\hat{Y}_t (1 - e_1 e_2)`, leaving an
        overlap of :math:`\\sum_t \\hat{Y}_t (1 - e_1)(1 - e_2) > 0` whenever
        both contributions are positive.  So the per-channel sum *overstates*
        the joint effect: media effects double count where they coincide.

        This is a property of the model, not of the estimator.  Asserting the
        direction pins the interpretation down, so nobody "fixes" the module
        into forcing additivity.
        """
        mmm = log_link_fitted_mmm
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        per_channel = mmm.incrementality.compute_incremental_contribution(**kwargs)
        joint = mmm.incrementality.compute_joint_incremental_contribution(**kwargs)

        # LogSaturation with a HalfNormal beta keeps every contribution
        # positive, which is what fixes the sign of the overlap term.
        assert (mmm.idata.posterior["channel_contribution"] > 0).all()

        summed = per_channel.sum(dim="channel")
        assert (summed > joint).all()
        assert not np.allclose(summed.values, joint.values)

        # The joint estimand is a spend knock-out, and LogSaturation sends zero
        # spend to zero contribution, so it has to land on the model's own
        # media counterfactual deterministic.
        xr.testing.assert_allclose(
            joint,
            mmm.idata.posterior["total_media_contribution_original_scale"],
            rtol=1e-6,
        )

    def test_result_is_not_the_linear_predictor_difference(self, log_link_fitted_mmm):
        """Guard against a regression to summing linear-predictor contributions.

        The pre-fix behaviour summed ``channel_contribution`` differences and
        multiplied by ``target_scale``, which is not incremental response under
        a log link.  Assert the two disagree, so an accidental revert fails
        loudly rather than returning plausible-looking numbers.
        """
        mmm = log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            counterfactual_spend_factor=0.0,
        )

        actual_data = mmm.model["channel_data"].get_value()
        baseline = evaluate_under_spend(mmm, actual_data, "channel_contribution")
        cf = evaluate_under_spend(
            mmm, np.zeros_like(actual_data), "channel_contribution"
        )
        linear_predictor_version = (baseline - cf).sum(
            dim="date"
        ) * mmm.data.get_target_scale()

        assert not np.allclose(
            result.values, linear_predictor_version.transpose(*result.dims).values
        )

    def test_mean_central_tendency_applies_lognormal_correction(
        self, log_link_fitted_mmm
    ):
        """``central_tendency="mean"`` rescales by exp(sigma**2 / 2) per draw.

        The correction multiplies the baseline response, which enters the
        increment linearly, so it factors straight through the sum.
        """
        incr = log_link_fitted_mmm.incrementality
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        median = incr.compute_incremental_contribution(
            central_tendency="median", **kwargs
        )
        mean = incr.compute_incremental_contribution(central_tendency="mean", **kwargs)

        sigma = log_link_fitted_mmm.idata.posterior["y_sigma"]
        expected_ratio = np.exp(sigma**2 / 2)

        ratio = (mean / median).transpose("chain", "draw", "channel")
        np.testing.assert_allclose(
            ratio.values,
            np.broadcast_to(
                expected_ratio.values[..., None],
                ratio.shape,
            ),
            rtol=1e-6,
        )

    def test_panel_mean_central_tendency_corrects_each_custom_dim_cell(
        self, log_link_panel_fitted_mmm
    ):
        """Panel ``central_tendency="mean"`` applies each cell's own sigma.

        A panel ``y_sigma`` keeps the model's custom dims, so the LogNormal
        correction differs per country.  Collapsing it to a single factor --
        or dropping the dim while stacking samples -- has to fail here.
        """
        incr = log_link_panel_fitted_mmm.incrementality
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        median = incr.compute_incremental_contribution(
            central_tendency="median", **kwargs
        )
        mean = incr.compute_incremental_contribution(central_tendency="mean", **kwargs)

        sigma = log_link_panel_fitted_mmm.idata.posterior["y_sigma"]
        assert "country" in sigma.dims  # guards the premise of this test

        ratio = mean / median
        xr.testing.assert_allclose(
            ratio, np.exp(sigma**2 / 2).broadcast_like(ratio), rtol=1e-6
        )

    def test_convenience_methods_match_the_log_link_oracle(
        self, log_link_fitted_mmm, log_link_mmm_data
    ):
        """ROAS and mROAS under a log link, against response-scale counterfactuals.

        This is the headline of the change and it needs a number, not a shape.
        Asserting only that the results are finite and reciprocal -- as this used
        to -- passes for any increment whatsoever, so the correctness of the
        log-link ROAS rested entirely on the increment's own tests.
        """
        mmm = log_link_fitted_mmm
        incr = mmm.incrementality
        spend = source_spend(log_link_mmm_data["X"], "all_time", mmm.channel_columns)

        roas = incr.contribution_over_spend(frequency="all_time")
        mroas = incr.marginal_contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(
            roas,
            compute_log_link_ground_truth_by_period(mmm, frequency="all_time") / spend,
            rtol=1e-6,
        )
        xr.testing.assert_allclose(
            mroas,
            compute_log_link_ground_truth_by_period(
                mmm, frequency="all_time", counterfactual_spend_factor=1.01
            )
            / (0.01 * spend),
            rtol=1e-6,
        )

    def test_cac_is_the_reciprocal_of_roas_under_log_link(self, log_link_fitted_mmm):
        """CAC adds nothing but a reciprocal, and the dimensions survive it."""
        incr = log_link_fitted_mmm.incrementality

        roas = incr.contribution_over_spend(frequency="all_time")
        cac = incr.spend_over_contribution(frequency="all_time")

        for result in (roas, cac):
            assert set(result.dims) == {"chain", "draw", "channel"}
            assert np.isfinite(result.values).all()
        np.testing.assert_allclose(cac.values, 1.0 / roas.values, rtol=1e-10)

    def test_a_two_chain_posterior_matches_the_oracle(
        self, log_link_two_chain_fitted_mmm
    ):
        """Draws are flattened chain-major, and the flattening has to be right.

        The reduction lines a posterior array up against a batched graph
        evaluation positionally, so its ``(chain, draw)`` flattening has to agree
        with the one ``extract_response_distribution`` used.  With a single chain
        both orders coincide and a mismatch is invisible; with two it is a wrong
        number rather than an error, which is why every log-link fixture having
        ``chain=1`` was worth fixing.
        """
        mmm = log_link_two_chain_fitted_mmm
        assert mmm.idata.posterior.dataset.sizes["chain"] == 2  # guards the premise

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(mmm, frequency="all_time")

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

        # The mean correction is also per draw, so it has to survive the same
        # flattening rather than being broadcast against the wrong chain.
        mean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", central_tendency="mean"
        )
        sigma = mmm.idata.posterior["y_sigma"]
        xr.testing.assert_allclose(
            mean / result, np.exp(sigma**2 / 2).broadcast_like(result), rtol=1e-6
        )

    def test_num_samples_matches_the_oracle_on_the_selected_draws(
        self, log_link_two_chain_fitted_mmm
    ):
        """Subsampling keeps the baseline weights aligned with the evaluated draws.

        ``LogLinkReducer`` weights each draw's linear-predictor change by the
        *same* draw's baseline response, taken from the subsampled posterior,
        while the change itself comes from a graph conditioned on that same
        subsample.  A draw misalignment between the two would weight deltas by
        the wrong draws' baselines -- a silently wrong number, not an error --
        and a self-consistency check cannot see it.  So the subsampled result is
        compared against the full oracle at the labels of the draws it reports,
        on a two-chain posterior so the chain-major flattening is observable too.
        """
        mmm = log_link_two_chain_fitted_mmm
        num_samples = 10

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=num_samples, random_state=123
        )

        full = compute_log_link_ground_truth_by_period(mmm, frequency="all_time")
        expected = full.sel(chain=result.chain, draw=result.draw)

        np.testing.assert_allclose(
            result.transpose(*expected.dims).values, expected.values, rtol=1e-6
        )

    def test_mean_central_tendency_matches_the_corrected_oracle(
        self, log_link_fitted_mmm
    ):
        """End to end, the mean scale is the median-scale oracle times exp(sigma^2/2).

        The ratio tests above cannot catch a mean-scale result that is wrong on
        both scales by the same factor.  The correction multiplies the baseline
        weight, which enters the increment linearly, so the corrected oracle is
        exact rather than approximate -- and a monthly frequency runs it through
        the windowing rather than only the full range.
        """
        mmm = log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", central_tendency="mean"
        )

        sigma = mmm.idata.posterior["y_sigma"]
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly"
        ) * np.exp(sigma**2 / 2)

        xr.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=1e-6)

    def test_contribution_over_spend_matches_the_monthly_log_link_oracle(
        self, log_link_fitted_mmm, log_link_mmm_data
    ):
        """Monthly ROAS under a log link: windowed increments over monthly spend.

        The all-time case divides one number by one number; the monthly one has
        to line period labels up between the increment and the spend, which is
        where a date-alignment bug would hide.
        """
        mmm = log_link_fitted_mmm

        roas = mmm.incrementality.contribution_over_spend(frequency="monthly")

        spend = source_spend(log_link_mmm_data["X"], "monthly", mmm.channel_columns)
        expected = (
            compute_log_link_ground_truth_by_period(mmm, frequency="monthly") / spend
        )

        assert not np.isnan(roas).any()
        xr.testing.assert_allclose(roas, expected, rtol=1e-6)

    def test_panel_roas_matches_the_log_link_oracle(
        self, log_link_panel_fitted_mmm, panel_mmm_data
    ):
        """Panel ROAS divides each country's increment by that country's spend."""
        mmm = log_link_panel_fitted_mmm

        roas = mmm.incrementality.contribution_over_spend(frequency="all_time")

        totals = panel_mmm_data["X"].groupby("country")[list(mmm.channel_columns)].sum()
        spend = xr.DataArray(
            totals.to_numpy(),
            dims=("country", "channel"),
            coords={
                "country": totals.index.to_list(),
                "channel": list(mmm.channel_columns),
            },
        )
        expected = (
            compute_log_link_ground_truth_by_period(mmm, frequency="all_time") / spend
        )

        assert set(roas.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(roas, expected.transpose(*roas.dims), rtol=1e-6)

    def test_date_filtering_matches_the_log_link_oracle(self, log_link_fitted_mmm):
        """``start_date``/``end_date`` restrict the periods, not just the output.

        The identity-link filtering test only checks the returned date labels;
        under a log link the filtered increment also has to carry the right
        baseline weights for the shorter window, so it is compared against the
        oracle built over the same restricted range.
        """
        mmm = log_link_fitted_mmm
        dates = pd.to_datetime(mmm.idata.fit_data.date.values)
        start, end = dates[3], dates[9]

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", start_date=start, end_date=end
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", start_date=start, end_date=end
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)
        # And the restriction genuinely changed the answer.
        full = mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert not np.allclose(result.values, full.values)


class TestWarningFrameAttribution:
    """The full-axis fallback warning has to blame the caller, not spend_reach.

    A static ``stacklevel`` cannot be right from every public entry point at
    once: the call depth from ``SpendProbe.measure`` back to user code differs
    per entry point (``Incrementality.contribution_over_spend`` is one frame
    shallower than ``mmm.summary.roas(method="incremental")``, for instance).
    ``skip_file_prefixes`` fixes this by walking up until the first frame
    outside the package, regardless of depth.
    """

    @pytest.fixture
    def unmeasurable_spend_fitted_mmm(self, simple_mmm_data):
        """A model whose channels spend only on the first date.

        No interior date can be probed (see
        ``SpendProbe._select_probe_indices``), so ``measure`` cannot establish
        a window and falls back to full-axis evaluation, warning as it does.
        """

        X = simple_mmm_data["X"].copy()
        channel_cols = ["channel_1", "channel_2", "channel_3"]
        X.loc[X.index[1:], channel_cols] = 0.0
        y = simple_mmm_data["y"]

        mmm = MMM(
            channel_columns=channel_cols,
            date_column="date",
            target_column="target",
            control_columns=None,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mock_fit(mmm, X, y, random_seed=42)
        return mmm

    def test_fallback_warning_filename_is_outside_the_package(
        self, unmeasurable_spend_fitted_mmm
    ):
        """The reported filename is this test file's, not spend_reach.py's.

        Regression for the stacklevel=3 bug: at this call depth (test ->
        ``contribution_over_spend`` -> ``compute_incremental_contribution`` ->
        ``_compute_increments`` -> ``SpendProbe.measure`` ->
        ``warnings.warn``) a static ``stacklevel=3`` lands in the incrementality
        package, still inside the library, rather than at this test.
        """
        package_dir = str(Path(pymc_marketing.__file__).resolve().parent)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unmeasurable_spend_fitted_mmm.incrementality.contribution_over_spend(
                frequency="all_time"
            )

        fallback = [w for w in caught if "could not be measured" in str(w.message)]
        assert len(fallback) == 1
        assert not fallback[0].filename.startswith(package_dir), (
            f"warning attributed to {fallback[0].filename!r}, inside the "
            f"package directory {package_dir!r}"
        )
