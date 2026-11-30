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
"""Incremental mediators, induced spend and the mediators table."""

import json
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import pymc.dims as pmd
import pytest
import xarray as xr

from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.additive_effect import IncrementalitySpec, MediatorSpec
from pymc_marketing.mmm.estimand_label import EstimandLabel
from pymc_marketing.mmm.incrementality import kernel_trailing_lags
from pymc_marketing.mmm.incrementality.periods import _create_period_groups
from pymc_marketing.mmm.incrementality.pipeline import _carryover_lags
from pymc_marketing.mmm.incrementality.spend import _aggregate_spend
from pymc_marketing.mmm.spend_reach import SpendReach, TemporalReach
from pymc_marketing.mmm.transformers import ConvMode
from tests.mmm.conftest import (
    FUNNEL_L_MAX,
    FunnelEffect,
    GlobalNormalizationEffect,
    _build_funnel_mmm,
    _build_simple_effect_mmm,
    _funnel_effect,
    _media_transformation,
    mock_fit,
)
from tests.mmm.conftest import seed as fit_seed
from tests.mmm.incrementality.conftest import (
    FUNNEL_NODES,
    HubEffect,
    _NoDataEffect,
    assert_matches,
    moved_spend,
    no_probe_data,
    oracle,
    response,
)
from tests.mmm.test_spend_reach import build_spend_probe, measure_reach

LF_SPEND = "funnel_lf_spend"


DEMAND = "funnel_demand"


def expected_complete(mmm, frequency, max_lag) -> list[bool]:
    """Per period, whether its last spend date plus *max_lag* dates is still fitted."""
    incr = mmm.incrementality
    dates = incr.data.dates
    periods = _create_period_groups(incr.data.dates, dates[0], dates[-1], frequency)
    step = dates[1] - dates[0]
    return [
        bool(dates[dates <= end][-1] + max_lag * step <= dates[-1])
        for _, end in periods
    ]


class IndicatorEffect(_NoDataEffect):
    """An effect that measures a spend-driven indicator and adds nothing spend moves.

    Its term does not read spend, so the model stays separable: one
    all-channels counterfactual serves every channel's contribution.  The
    indicator has no column per channel, so its movement cannot be read that
    way.  With ``memory`` it also remembers a series of its own over twelve
    dates, so on a shorter window it takes another value than on the full
    date axis with spend unchanged, which only ``evaluation_mode`` can fix.
    ``carryover_lags`` is the effect's ``additional_carryover_lags``, which
    no reach reconciles, since its term does not read spend.
    """

    memory: bool = False
    evaluation_mode: Literal["auto", "full"] = "auto"
    carryover_lags: int | None = None

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare the indicator, reported in searches."""
        return IncrementalitySpec(
            additional_carryover_lags=self.carryover_lags,
            evaluation_mode=self.evaluation_mode,
            mediators=(
                MediatorSpec(
                    name="searches",
                    variable=f"{self.prefix}_searches",
                    units="searches",
                    scale=250.0,
                    is_spend=False,
                ),
            ),
        )

    def create_effect(self, mmm):
        """Register the indicator and add a constant level."""
        n_dates = len(mmm.model.coords["date"])
        searches = pmd.math.tanh(mmm.channel_data_scaled.sum(dim="channel"))
        if self.memory:
            organic = pmd.Data(
                f"{self.prefix}_organic",
                1.0 + 0.5 * np.sin(np.arange(n_dates)),
                dims="date",
            )
            memory = _media_transformation("memory", (), 12)
            searches = searches + memory(organic, dim="date")
        pmd.Deterministic(f"{self.prefix}_searches", searches)
        level = pmd.Normal(f"{self.prefix}_level", sigma=0.1)
        ones = pmd.Data(f"{self.prefix}_ones", np.ones(n_dates), dims="date")
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", level * ones)


class TwoHubsEffect(_NoDataEffect):
    """A mediator with a hub that can be reported and one that cannot.

    The second hub keeps the ``channel`` dimension, and a movement per channel
    of a node that already has one would have two meanings.
    """

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare both hubs."""
        return IncrementalitySpec(
            role="mediator",
            mediators=(
                MediatorSpec(name="pooled", variable=f"{self.prefix}_pooled"),
                MediatorSpec(name="split", variable=f"{self.prefix}_split"),
            ),
        )

    def create_effect(self, mmm):
        """Add both hubs, each with its own coefficient."""
        spend = mmm.channel_data_scaled
        pooled = pmd.Deterministic(
            f"{self.prefix}_pooled", pmd.math.tanh(spend.sum(dim="channel"))
        )
        split = pmd.Deterministic(f"{self.prefix}_split", pmd.math.tanh(spend))
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            beta * (pooled + split.sum(dim="channel")),
        )


class ShrinkingHubEffect(HubEffect):
    """A spend mediator that more channel spend makes smaller, by a lot."""

    def create_effect(self, mmm):
        """Add ``beta * hub`` with a hub that falls steeply with spend."""
        spend = mmm.channel_data_scaled.sum(dim="channel")
        hub = pmd.Deterministic(f"{self.prefix}_hub", -1e3 * pmd.math.tanh(spend))
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1e-3)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", beta * hub)


class MemoryNodeFunnelEffect(FunnelEffect):
    """A funnel effect with one more declared node, which remembers another series.

    The node adds a twelve-date adstock of ``lf_budget`` to demand.  On a window
    shorter than that memory it takes another value than on the full date axis
    with spend unchanged.
    """

    evaluation_mode: Literal["auto", "full"] = "auto"

    def incrementality_spec(self) -> IncrementalitySpec:
        """Add the node and the effect's evaluation mode to the funnel's declaration."""
        spec = super().incrementality_spec()
        index = MediatorSpec(name="index", variable=f"{self.prefix}_index")
        return spec.model_copy(
            update={
                "mediators": (*spec.mediators, index),
                "evaluation_mode": self.evaluation_mode,
            }
        )

    def create_effect(self, mmm):
        """Register the node next to the funnel's term."""
        term = super().create_effect(mmm)
        memory = _media_transformation("memory", (), 12)
        pmd.Deterministic(
            f"{self.prefix}_index",
            mmm.model[f"{self.prefix}_demand"]
            + memory(mmm.model["lf_budget"], dim="date"),
        )
        return term


class IndexedHubEffect(_NoDataEffect):
    """A hub, and a second node that scales it by a series written into the graph.

    The series is a constant as long as the date axis and not ``pm.Data``, so
    the node cannot be evaluated on a window.
    """

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare the hub and the node built on it."""
        return IncrementalitySpec(
            role="mediator",
            mediators=(
                MediatorSpec(name="hub", variable=f"{self.prefix}_hub"),
                MediatorSpec(name="index", variable=f"{self.prefix}_index"),
            ),
        )

    def create_effect(self, mmm):
        """Add ``beta * hub`` and register the hub times the constant series."""
        spend = mmm.channel_data_scaled.sum(dim="channel")
        hub = pmd.Deterministic(f"{self.prefix}_hub", pmd.math.tanh(spend))
        n_dates = len(mmm.model.coords["date"])
        series = pmd.as_xtensor(1.0 + 0.1 * np.arange(n_dates), dims=("date",))
        pmd.Deterministic(f"{self.prefix}_index", hub * series)
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", beta * hub)


def movement_oracle(
    mmm, variable, *, frequency, factor=0.0, scope="per_channel", scale=1.0
) -> xr.DataArray:
    """The node's movement by brute force, laid out as the module's."""
    incr = mmm.incrementality
    dates = incr.data.dates
    periods = _create_period_groups(incr.data.dates, dates[0], dates[-1], frequency)
    channels = list(mmm.channel_columns)
    keys = range(len(channels)) if scope == "per_channel" else [None]
    factual = response(mmm, mmm.model["channel_data"].get_value(), var=variable)
    sign = scale if factor <= 1.0 else -scale

    stacked = []
    for period in periods:
        moves = [
            sign
            * (
                factual
                - response(mmm, moved_spend(mmm, period, key, factor), var=variable)
            ).sum("date")
            for key in keys
        ]
        stacked.append(
            xr.concat(moves, dim=pd.Index(channels, name="channel"))
            if scope == "per_channel"
            else moves[0]
        )
    if frequency == "all_time":
        return stacked[0]
    ends = pd.DatetimeIndex([end for _, end in periods], name="date")
    return xr.concat(stacked, dim=ends)


@pytest.fixture(scope="module")
def indicator_fitted_mmm(funnel_mmm_data):
    """Separable identity-link MMM with a measurement-only node."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, IndicatorEffect(prefix="ind"), link="identity"
    )


@pytest.fixture(scope="module")
def scaled_hub_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM whose hub is reported in impressions, 250 per model unit."""
    return _build_simple_effect_mmm(
        funnel_mmm_data,
        HubEffect(prefix="halo", units="impressions", scale=250.0),
        link="identity",
    )


@pytest.fixture(scope="module")
def two_hubs_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM with one reportable hub and one that keeps ``channel``."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, TwoHubsEffect(prefix="two"), link="identity"
    )


def _panel_mmm(panel_mmm_data, *effects) -> MMM:
    """Mock-fitted panel MMM over two countries carrying *effects*."""
    X = panel_mmm_data["X"].copy()
    for column in X.columns[X.columns.str.startswith("channel_")]:
        X[column] = X[column].astype(np.float64)
    mmm = MMM(
        channel_columns=["channel_1", "channel_2"],
        date_column="date",
        target_column="target",
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mock_fit(mmm, X, panel_mmm_data["y"], random_seed=fit_seed)
    return mmm


@pytest.fixture(scope="module")
def panel_hubs_fitted_mmm(panel_mmm_data):
    """Panel MMM with a spend hub per country and a national one."""
    return _panel_mmm(
        panel_mmm_data,
        HubEffect(prefix="local", units="USD", is_spend=True),
        HubEffect(prefix="national", units="USD", is_spend=True, national=True),
    )


class TestIncrementalMediator:
    """How far a spend counterfactual moves a declared node, in its reported units."""

    @pytest.mark.parametrize(
        "frequency, scope, factor",
        [
            ("all_time", "per_channel", 0.0),
            ("monthly", "joint", 0.0),
            ("all_time", "per_channel", 1.5),
        ],
    )
    def test_a_movement_is_the_node_under_the_counterfactual(
        self, funnel_log_link_fitted_mmm, frequency, scope, factor
    ):
        """Summed over each period's evaluated dates, per channel or for all at once.

        More spend makes more demand in this model, so the movement is positive
        whichever way spend is moved: above a factor of one it is counterfactual
        minus actual.
        """
        mmm = funnel_log_link_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(
            frequency=frequency,
            scope=scope,
            counterfactual_spend_factor=factor,
            mediators=[LF_SPEND],
        )

        expected = movement_oracle(
            mmm, LF_SPEND, frequency=frequency, factor=factor, scope=scope
        )
        assert list(moved.data_vars) == [LF_SPEND]
        assert_matches(moved[LF_SPEND], expected)
        assert (moved[LF_SPEND] > 0).all()

    def test_every_readable_mediator_is_reported_by_default(
        self, funnel_log_link_fitted_mmm
    ):
        """One variable per declared node, each saying which node it is."""
        moved = funnel_log_link_fitted_mmm.incrementality.compute_incremental_mediator(
            frequency="all_time"
        )

        assert set(moved.data_vars) == {DEMAND, LF_SPEND}
        assert moved.attrs == {}
        label = EstimandLabel.read(moved[LF_SPEND])
        assert label.quantity == "incremental_mediator"
        assert (label.mediator, label.variable) == (LF_SPEND, LF_SPEND)
        assert (label.units, label.is_spend) == ("USD", True)
        assert (label.paths, label.central_tendency) == (None, None)
        assert label.definition == "M(x) - M(x')"
        assert EstimandLabel.read(moved[DEMAND]).is_spend is False

    def test_a_movement_is_in_the_reported_units(self, scaled_hub_fitted_mmm):
        """The declared scale converts model units before anything is summed."""
        mmm = scaled_hub_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="monthly")

        expected = movement_oracle(mmm, "halo_hub", frequency="monthly", scale=250.0)
        assert_matches(moved["halo"], expected)
        assert EstimandLabel.read(moved["halo"]).units == "impressions"

    def test_a_separable_model_still_moves_one_channel_at_a_time(
        self, indicator_fitted_mmm
    ):
        """A node has no column per channel, so each channel gets its own row.

        Read off the one all-channels counterfactual a separable model
        evaluates, every channel would be given the joint movement.
        """
        mmm = indicator_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="all_time")

        expected = movement_oracle(
            mmm, "ind_searches", frequency="all_time", scale=250.0
        )
        assert_matches(moved["searches"], expected)
        per_channel = moved["searches"].mean(("chain", "draw"))
        assert not np.isclose(per_channel[0], per_channel[1], rtol=1e-3)

    def test_a_node_keeps_its_own_dimensions(self, panel_hubs_fitted_mmm):
        """A national node in a panel model has no ``country`` to report."""
        mmm = panel_hubs_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="all_time")

        assert moved["national"].dims == ("chain", "draw", "channel")
        assert moved["local"].dims == ("chain", "draw", "channel", "country")
        for name in ("national", "local"):
            assert_matches(
                moved[name],
                movement_oracle(mmm, f"{name}_hub", frequency="all_time"),
            )

    def test_periods_the_data_cuts_short_are_marked(self, funnel_log_link_fitted_mmm):
        """``complete`` is false where a node's carryover runs past the fitted dates.

        Lower-funnel spend follows the model's adstock, whose kernel covers
        ``FUNNEL_L_MAX`` dates.  Only the last month's spend still moves it
        after the data ends.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        reach = FUNNEL_L_MAX - 1

        monthly = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )
        without = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND], include_carryover=False
        )
        all_time = incr.compute_incremental_mediator(
            frequency="all_time", mediators=[LF_SPEND]
        )

        assert monthly[LF_SPEND]["complete"].dims == ("date",)
        assert monthly[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", reach
        )
        assert monthly[LF_SPEND]["complete"].values.tolist() == [True] * 5 + [False]
        assert without[LF_SPEND]["complete"].all()
        assert all_time[LF_SPEND]["complete"].item() is False

    @pytest.mark.parametrize(
        ("mode", "l_max"),
        [
            (ConvMode.Before, FUNNEL_L_MAX),
            (ConvMode.Before, 1),
            (ConvMode.Overlap, 1),
            (ConvMode.Overlap, 2),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("link", ["identity", "log"])
    def test_a_non_after_period_sums_the_forward_carryover_of_an_effect(
        self, funnel_mmm_data, link, mode, l_max
    ):
        """Under a non-``After`` adstock a period sums every date after its end.

        The model's own kernel moves at most ``l_max // 2`` dates after the
        spend, but the funnel's second adstock carries lower-funnel spend
        further.  The total, both paths and the movement match the brute-force
        difference over every fitted date, and only the periods the data cuts
        short are marked.  With ``Before`` and ``l_max=1``, or ``Overlap`` and
        ``l_max`` up to 2, the kernel moves no date before the spend, which the
        probe alone would evaluate on a window.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data, link=link, l_max=l_max, adstock_mode=mode
        )
        incr = mmm.incrementality

        total = incr.compute_incremental_contribution(frequency="monthly")
        parts = incr.decompose_incremental_contribution(frequency="monthly")
        moved = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )

        expected = oracle(mmm, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(total, expected["total"])
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        assert_matches(
            moved[LF_SPEND], movement_oracle(mmm, LF_SPEND, frequency="monthly")
        )
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", FUNNEL_L_MAX - 1
        )

    @pytest.mark.parametrize(
        ("mode", "l_max"), [(ConvMode.Before, 1), (ConvMode.Overlap, 2)], ids=str
    )
    def test_a_full_axis_split_keeps_the_horizon_the_probe_measured(
        self, funnel_mmm_data, mode, l_max
    ):
        """Full-axis evaluation of a non-``After`` model keeps the measured horizon.

        The kernel moves no date before the spend and the probe bounds the
        funnel's carryover, so the split reports the horizon and the unobserved
        tail of the ``After`` model with ``l_max=1``, which stays on a window.
        """

        def split(adstock_mode, adstock_l_max):
            mmm = _build_funnel_mmm(
                funnel_mmm_data,
                link="identity",
                l_max=adstock_l_max,
                adstock_mode=adstock_mode,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return mmm.incrementality.split_incremental_contribution_over_time(
                    frequency="monthly"
                )

        matrix = split(mode, l_max)
        reference = split(ConvMode.After, 1)

        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert json.loads(reference.attrs["assumptions"])["evaluation"] == "window"
        assert matrix.attrs["effective_horizon"] == reference.attrs["effective_horizon"]
        np.testing.assert_array_equal(
            matrix.coords["observed"].values, reference.coords["observed"].values
        )
        assert not bool(matrix.coords["observed"].all())
        notes = json.loads(matrix.attrs["warnings"])
        assert not any("could not bound" in note for note in notes)

    def test_a_full_axis_split_keeps_the_lags_the_probe_bounded(self, funnel_mmm_data):
        """Where the probe cannot bound the reach, the tail keeps the lags it did bound.

        ``Before`` with ``l_max=3`` moves dates before the spend, so
        ``channel_contribution`` is full-axis and no horizon is reported.  The
        probe still bounds the funnel effect's reach, 4 lags after the
        spend.  The tail past the data is those 4 lags, not the kernel's 0
        trailing lags under ``Before``.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data, link="identity", l_max=3, adstock_mode=ConvMode.Before
        )
        reach = measure_reach(mmm)
        assert reach["channel_contribution"].requires_full_axis
        assert not reach["funnel_effect_contribution"].requires_full_axis
        tail = reach["funnel_effect_contribution"].max_lag
        assert tail == 4

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )

        dates = mmm.incrementality.data.dates
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert "effective_horizon" not in matrix.attrs
        observed = matrix.coords["observed"]
        # June's last spend is the last fitted date, so all 4 lags are past it.
        assert int((~observed.isel(spend_date=-1)).sum()) == tail
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        assert bool(matrix.where(~observed).isnull().all())
        notes = json.loads(matrix.attrs["warnings"])
        assert any("runs past the end" in note for note in notes)

    def test_a_full_axis_node_does_not_set_the_tail(self, funnel_mmm_data):
        """A node whose reach the probe could not bound is left out of the tail.

        The global effect normalizes over the whole axis, so its lag only says
        the axis ended first.  The funnel effect stops 4 lags after the spend,
        past the kernel's 2 trailing lags, and those 4 lags set the tail.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="identity",
            effects=[_funnel_effect(), GlobalNormalizationEffect(prefix="global")],
        )
        reach = measure_reach(mmm)
        assert reach["global_effect_contribution"].requires_full_axis
        assert not reach["funnel_effect_contribution"].requires_full_axis
        assert reach["funnel_effect_contribution"].max_lag == 4
        assert mmm.adstock.l_max - 1 == 2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )

        observed = matrix.coords["observed"]
        assert int((~observed.isel(spend_date=-1)).sum()) == 4

    def test_a_date_reduction_that_stops_moving_early_does_not_set_the_tail(
        self, funnel_mmm_data
    ):
        """A node that reduces over ``date`` is no carryover bound, even short of the end.

        With no spend in the last 6 weeks, normalizing spend by its date-mean
        moves nothing there, so the effect's last moved date falls short of the
        axis end.  That lag is not carryover, so the tail stays the kernel's 2
        trailing lags past the last date.
        """
        X_df = funnel_mmm_data["X_df"].copy()
        X_df.loc[X_df.index[-6:], ["channel_1", "channel_2"]] = 0.0
        mmm = _build_simple_effect_mmm(
            {**funnel_mmm_data, "X_df": X_df},
            GlobalNormalizationEffect(prefix="global"),
            link="identity",
        )
        probe, _, effects = build_spend_probe(mmm)
        (probe_index,) = probe.probe_indices
        reach = probe.measure(
            effects=effects,
            l_max=mmm.adstock.l_max,
            trailing_lags=kernel_trailing_lags(mmm.adstock.l_max, mmm.adstock.mode),
        ).measured["global_effect_contribution"]
        assert reach.requires_full_axis
        # The last date the effect moves is before the last fitted date.
        assert probe_index + reach.max_lag < len(X_df) - 1

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )

        tail = mmm.adstock.l_max - 1
        assert tail == 2
        assert matrix.sizes["realization_date"] == len(X_df) + tail

    def test_where_no_probe_can_be_placed_the_declarations_mark(
        self, no_probe_funnel_mmm
    ):
        """The kernel's lags and the lags the funnel declares stand in for a measurement.

        A request for mediators alone returns no increment, so it is not told
        that the accounting of one goes unverified.
        """
        mmm = no_probe_funnel_mmm

        with pytest.warns(UserWarning, match="could not be measured") as caught:
            moved = mmm.incrementality.compute_incremental_mediator(
                frequency="monthly", mediators=[LF_SPEND]
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        declared = (FUNNEL_L_MAX - 1) + FUNNEL_L_MAX
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", declared
        )

    @pytest.mark.parametrize("declared", [4, None])
    def test_where_no_probe_can_be_placed_a_node_s_own_effects_mark_it(
        self, funnel_mmm_data, declared
    ):
        """The effect that declares a node bounds it, also one whose term reads no spend.

        That effect is in no reach, so only its declaration says how far the
        node carries spend.  Without one, nothing bounds the node and no period
        is vouched for.
        """
        mmm = _build_simple_effect_mmm(
            no_probe_data(funnel_mmm_data),
            IndicatorEffect(prefix="ind", carryover_lags=declared),
            link="identity",
        )

        with pytest.warns(UserWarning, match="could not be measured"):
            moved = mmm.incrementality.compute_incremental_mediator(frequency="monthly")

        marks = moved["searches"]["complete"].values.tolist()
        if declared is None:
            assert marks == [False] * len(marks)
        else:
            expected = expected_complete(mmm, "monthly", (FUNNEL_L_MAX - 1) + declared)
            assert marks == expected
            assert True in expected and False in expected

    def test_a_node_that_differs_on_a_window_is_named(self, funnel_mmm_data):
        """Its movement on a window is not the effect of spend alone.

        The refusal names the node and the fix, and the fix works: declared as
        needing the full axis, the node is reported and matches the
        intervention.  A request that does not read the node is answered.
        """
        windowed = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(MemoryNodeFunnelEffect)],
        )
        full = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryNodeFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )

        with pytest.raises(ValueError, match=r"(?s)'index'.*evaluation_mode='full'"):
            windowed.incrementality.compute_incremental_mediator(frequency="monthly")
        others = windowed.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )
        moved = full.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=["index"]
        )

        assert_matches(
            others[LF_SPEND], movement_oracle(windowed, LF_SPEND, frequency="monthly")
        )
        assert_matches(
            moved["index"], movement_oracle(full, "funnel_index", frequency="monthly")
        )

    def test_a_node_whose_effect_reads_no_spend_gets_the_full_axis_it_declares(
        self, funnel_mmm_data
    ):
        """The declaration of the effect that declares a node holds for the node.

        Without it the indicator is refused by name, with that declaration as
        the fix; with it the indicator is reported and matches the intervention.
        """
        windowed, full = (
            _build_simple_effect_mmm(
                funnel_mmm_data,
                IndicatorEffect(prefix="ind", memory=True, evaluation_mode=mode),
                link="identity",
            )
            for mode in ("auto", "full")
        )

        with pytest.raises(ValueError, match=r"(?s)'searches'.*evaluation_mode='full'"):
            windowed.incrementality.compute_incremental_mediator(frequency="monthly")
        moved = full.incrementality.compute_incremental_mediator(frequency="monthly")

        assert_matches(
            moved["searches"],
            movement_oracle(full, "ind_searches", frequency="monthly", scale=250.0),
        )

    def test_a_declared_full_axis_keeps_the_measured_marks(self, funnel_mmm_data):
        """Evaluating on the full date axis does not change how far a period reaches.

        The probe still measures the last lag at which each node moves, and the
        marks are read off those lags, as they are on a window.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryNodeFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )
        incr = mmm.incrementality

        ratio = incr.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        moved = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )

        assert ratio["complete"].values.tolist() == expected_complete(
            mmm, "monthly", 2 * (FUNNEL_L_MAX - 1)
        )
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", FUNNEL_L_MAX - 1
        )

    def test_a_request_evaluates_only_the_nodes_it_reads(self, funnel_mmm_data):
        """A node the request does not name cannot fail it.

        The other node of this effect cannot be evaluated on a window at all.
        """
        mmm = _build_simple_effect_mmm(
            funnel_mmm_data, IndexedHubEffect(prefix="i"), link="log"
        )

        moved = mmm.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=["hub"]
        )

        assert_matches(moved["hub"], movement_oracle(mmm, "i_hub", frequency="monthly"))

    def test_a_node_that_cannot_be_reported_is_named(self, two_hubs_fitted_mmm):
        """Left out of the default with a warning, and refused when asked for."""
        incr = two_hubs_fitted_mmm.incrementality

        with pytest.warns(UserWarning, match=r"'split'.*'channel' dimension"):
            moved = incr.compute_incremental_mediator(frequency="all_time")
        assert list(moved.data_vars) == ["pooled"]

        with pytest.raises(ValueError, match=r"'split'.*'channel' dimension"):
            incr.compute_incremental_mediator(frequency="all_time", mediators=["split"])

    @pytest.mark.parametrize(
        "nodes, declared, reads_response, lags",
        [
            pytest.param(
                {"hub": 2}, 9, False, 2, id="a measurement over a declaration"
            ),
            pytest.param(
                {"hub": 2}, None, False, 2, id="a measurement with nothing declared"
            ),
            pytest.param(
                {"hub": 2}, 9, True, 3, id="a response floored at the kernel's lags"
            ),
            pytest.param(
                {}, 4, False, 3 + 4, id="no probe: the kernel and the declaration"
            ),
            pytest.param({}, None, False, None, id="no probe and nothing declared"),
            pytest.param({"hub": None}, 9, False, None, id="a node with no last lag"),
        ],
    )
    def test_the_marks_read_the_measured_last_lag(
        self, nodes, declared, reads_response, lags
    ):
        """How far a period's carryover lands, from what the probe measured.

        ``None`` in *nodes* stands for a node the probe found still moving at
        the end of the axis, and an empty *nodes* for a model no probe could be
        placed on.
        """
        measured = {
            name: (
                TemporalReach.full_axis()
                if last is None
                else TemporalReach(
                    additional_carryover_lags=0,
                    requires_full_axis=False,
                    max_lag=last,
                )
            )
            for name, last in nodes.items()
        }
        full_axis = not measured or any(
            reach.requires_full_axis for reach in measured.values()
        )
        reach = SpendReach(
            effective_l_max=3 + 4,
            requires_full_axis=full_axis,
            measured=measured,
            max_lag=None if full_axis else 2,
        )

        found = _carryover_lags(
            ["hub"],
            reach,
            kernel_lags=3,
            declared_lags={"hub": declared},
            reads_response=reads_response,
        )

        assert found == lags

    @pytest.mark.parametrize(
        "mediators, complaint",
        [
            pytest.param(LF_SPEND, "sequence of names", id="a bare string"),
            pytest.param([1], "sequence of names", id="a number for a name"),
            pytest.param([], "at least one", id="an empty list"),
            pytest.param(
                [LF_SPEND, LF_SPEND], "more than once", id="a name given twice"
            ),
        ],
    )
    def test_a_request_for_no_usable_mediator_is_refused(
        self, funnel_log_link_fitted_mmm, mediators, complaint
    ):
        """Refused before anything is compiled."""
        with pytest.raises(ValueError, match=complaint):
            funnel_log_link_fitted_mmm.incrementality.compute_incremental_mediator(
                frequency="all_time", mediators=mediators
            )


class TestInducedSpend:
    """Spend a counterfactual induces downstream, next to the spend it moves."""

    def test_a_roas_over_all_incremental_spend(self, funnel_log_link_fitted_mmm):
        """Numerator and denominator are each the intervention's, on the same draws."""
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        spend = _aggregate_spend(incr, "all_time")

        roas = incr.contribution_over_spend(
            frequency="all_time", induced_spend=[LF_SPEND]
        )

        total = oracle(mmm, frequency="all_time")["total"]
        induced = movement_oracle(mmm, LF_SPEND, frequency="all_time")
        assert_matches(roas, total / (spend + induced))
        assert bool((roas < incr.contribution_over_spend(frequency="all_time")).all())
        label = EstimandLabel.read(roas)
        assert (label.induced_spend, label.induced_spend_units) == ((LF_SPEND,), "USD")
        assert label.definition == "[Y(x) - Y(x')] / [S(x) - S(x') + M(x) - M(x')]"

    def test_the_reciprocal_and_the_marginal_ratio_take_it_too(
        self, funnel_log_link_fitted_mmm
    ):
        """Each method adds the induced movement to its own denominator."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = _aggregate_spend(incr, "monthly")
        raised = {"frequency": "monthly", "counterfactual_spend_factor": 1.05}
        total = incr.compute_incremental_contribution(**raised)
        induced = incr.compute_incremental_mediator(**raised, mediators=[LF_SPEND])

        marginal = incr.marginal_contribution_over_spend(
            frequency="monthly", spend_increase_pct=0.05, induced_spend=[LF_SPEND]
        )
        roas = incr.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        cac = incr.spend_over_contribution(
            frequency="monthly", induced_spend=[LF_SPEND]
        )

        assert_matches(marginal, total / (0.05 * spend + induced[LF_SPEND]), rtol=1e-9)
        xr.testing.assert_allclose(cac, 1.0 / roas, rtol=1e-12)
        assert EstimandLabel.read(marginal).definition == (
            "[Y(x') - Y(x)] / [S(x') - S(x) + M(x') - M(x)]"
        )
        assert EstimandLabel.read(cac).induced_spend == (LF_SPEND,)

    def test_a_ratio_and_the_decomposition_share_one_mark(
        self, funnel_log_link_fitted_mmm
    ):
        """The numerator's carryover reaches further than the mediator's.

        The mediated path chains the funnel's adstock behind the model's, so a
        period's response still moves two kernels after its spend.  Every
        variable of the decomposition carries the request's mark, and its label
        says so, which the label of the same variable without induced spend
        does not.
        """
        mmm = funnel_log_link_fitted_mmm
        expected = expected_complete(mmm, "monthly", 2 * (FUNNEL_L_MAX - 1))

        roas = mmm.incrementality.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        unmarked = mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly"
        )

        assert expected == [True] * 4 + [False] * 2
        assert roas["complete"].values.tolist() == expected
        assert parts["complete"].values.tolist() == expected
        assert set(parts.data_vars) == {
            "total",
            "direct",
            "mediated",
            "spend_change",
            "induced_spend",
        }
        assert all(EstimandLabel.read(parts[name]).marked for name in parts.data_vars)
        assert not EstimandLabel.read(unmarked["total"]).marked

    def test_induced_spend_goes_with_the_total_path(self, funnel_log_link_fitted_mmm):
        """With the mediators held there is no induced movement to add."""
        with pytest.raises(ValueError, match="paths='total'"):
            funnel_log_link_fitted_mmm.incrementality.contribution_over_spend(
                frequency="all_time", paths="direct", induced_spend=[LF_SPEND]
            )

    def test_spend_mediators_in_one_currency_add_up(self, panel_mmm_data):
        """The named mediators are summed into one induced movement."""
        mmm = _panel_mmm(
            panel_mmm_data,
            HubEffect(prefix="dollars", units="USD", is_spend=True),
            HubEffect(prefix="more", units="USD", is_spend=True),
        )
        incr = mmm.incrementality

        parts = incr.decompose_incremental_contribution(
            frequency="all_time", induced_spend=["dollars", "more"]
        )
        moved = incr.compute_incremental_mediator(
            frequency="all_time", mediators=["dollars", "more"]
        )

        assert_matches(
            parts["induced_spend"], moved["dollars"] + moved["more"], rtol=1e-12
        )

    def test_a_national_mediator_is_not_spread_over_the_geos(
        self, panel_hubs_fitted_mmm
    ):
        """A ratio per geo has no place for it; the decomposition returns it as it is.

        Added to a per-geo denominator, a national movement would be counted
        once for every geo.  A per-geo node has the model's dimensions, and the
        two are not added into one movement.
        """
        incr = panel_hubs_fitted_mmm.incrementality

        with pytest.raises(ValueError, match=r"'national'.*\('country',\)"):
            incr.contribution_over_spend(
                frequency="all_time", induced_spend=["national"]
            )
        with pytest.raises(
            ValueError, match=r"\{'national': \(\), 'local': \('country',\)\}"
        ):
            incr.decompose_incremental_contribution(
                frequency="all_time", induced_spend=["national", "local"]
            )
        parts = incr.decompose_incremental_contribution(
            frequency="all_time", induced_spend=["national"]
        )
        moved = incr.compute_incremental_mediator(
            frequency="all_time", mediators=["national"]
        )

        assert parts["induced_spend"].dims == ("chain", "draw", "channel")
        assert_matches(parts["induced_spend"], moved["national"], rtol=1e-12)
        label = EstimandLabel.read(parts["induced_spend"])
        assert (label.quantity, label.induced_spend) == ("induced_spend", ("national",))
        assert label.induced_spend_units == "USD"
        # Each part summed over its own dimensions before anything is divided.
        cells = ("channel", "country")
        roas = parts["total"].sum(cells) / (
            parts["spend_change"].sum(cells) + parts["induced_spend"].sum("channel")
        )
        assert roas.dims == ("chain", "draw")
        assert bool(np.isfinite(roas).all())

    def test_a_period_without_a_fitted_date_is_answered(
        self, funnel_log_link_fitted_mmm
    ):
        """A range that starts between two fitted dates leaves its first period empty.

        No spend is moved in such a period.  The decomposition reports a spend
        change of zero for it, and a ratio leaves it out, as it does without
        induced spend.
        """
        incr = funnel_log_link_fitted_mmm.incrementality
        request = {"frequency": "monthly", "start_date": "2023-01-31"}

        parts = incr.decompose_incremental_contribution(
            **request, induced_spend=[LF_SPEND]
        )
        with_induced = incr.contribution_over_spend(**request, induced_spend=[LF_SPEND])
        marginal = incr.marginal_contribution_over_spend(
            **request, induced_spend=[LF_SPEND]
        )
        plain = incr.contribution_over_spend(**request)

        assert parts.sizes["date"] == plain.sizes["date"] + 1
        empty = parts.isel(date=0)
        assert float(np.abs(empty["spend_change"]).max()) == 0.0
        assert float(np.abs(empty["total"]).max()) == 0.0
        for ratio in (with_induced, marginal):
            assert ratio.indexes["date"].equals(plain.indexes["date"])
            assert ratio["complete"].dims == ("date",)
        assert_matches(
            with_induced,
            (parts["total"] / (parts["spend_change"] + parts["induced_spend"])).sel(
                date=plain["date"]
            ),
            rtol=1e-9,
        )

    def test_a_denominator_that_is_not_positive_is_not_divided_by(
        self, funnel_mmm_data
    ):
        """Such a draw is ``NaN``, and the call says how many there are."""
        mmm = _build_simple_effect_mmm(
            funnel_mmm_data,
            ShrinkingHubEffect(prefix="shrink", units="USD", is_spend=True),
            link="identity",
        )

        with pytest.warns(UserWarning, match=r"100\.0% of the draws"):
            roas = mmm.incrementality.contribution_over_spend(
                frequency="all_time", induced_spend=["shrink"]
            )

        assert roas.isnull().all()


class TestMediatorsTable:
    """The declared nodes of a model, and what is wrong with each."""

    def test_one_row_per_declared_node(self, funnel_log_link_fitted_mmm):
        """What a user can pass as ``mediators`` or ``induced_spend``."""
        table = funnel_log_link_fitted_mmm.incrementality.mediators

        assert list(table.columns) == [
            "name",
            "variable",
            "effects",
            "units",
            "scale",
            "is_spend",
            "feeds_term",
            "readable",
            "problem",
            "unreadable",
        ]
        assert table["name"].tolist() == [DEMAND, LF_SPEND]
        assert table["is_spend"].tolist() == [False, True]
        # Missing text is None in every column, with or without text beside it.
        assert table["units"].tolist() == [None, "USD"]
        assert table["problem"].tolist() == [None, None]
        assert table["readable"].all()
        assert table["effects"].tolist() == [("FunnelEffect",)] * 2

    def test_a_fault_is_a_row_and_not_an_exception(self, two_hubs_fitted_mmm):
        """The table lists a node that cannot be reported, with the reason."""
        table = two_hubs_fitted_mmm.incrementality.mediators.set_index("name")

        assert bool(table.loc["pooled", "readable"])
        assert not table.loc["split", "readable"]
        assert "'channel' dimension" in table.loc["split", "unreadable"]
        assert table.loc["split", "problem"] is None

    def test_a_model_without_declarations_has_an_empty_table(self, simple_fitted_mmm):
        """The columns are there, with nothing in them."""
        table = simple_fitted_mmm.incrementality.mediators

        assert len(table) == 0
        assert "readable" in table.columns


def test_the_paths_of_a_panel_model_match_holding_its_hubs(panel_hubs_fitted_mmm):
    """A hub per country and a national one are both held, each in its own dimensions."""
    mmm = panel_hubs_fitted_mmm

    parts = mmm.incrementality.decompose_incremental_contribution(frequency="all_time")

    expected = oracle(mmm, frequency="all_time", held=["local_hub", "national_hub"])
    assert EstimandLabel.read(parts["direct"]).held == (
        "local_effect_contribution",
        "national_effect_contribution",
    )
    for path in ("total", "direct", "mediated"):
        assert_matches(parts[path], expected[path])
    assert float(np.abs(parts["mediated"]).max()) > 0
