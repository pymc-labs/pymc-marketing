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
"""Mediated effects: what a funnel model's increments are."""

import gc
import weakref

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from pymc_marketing.mmm.additive_effect import IncrementalitySpec
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator, EvaluationWindows
from pymc_marketing.mmm.incrementality import preparation as preparation_module
from pymc_marketing.mmm.incrementality.periods import _create_period_groups
from pymc_marketing.mmm.incrementality.preparation import _probe_reach
from pymc_marketing.mmm.spend_reach import (
    LINEAR_PREDICTOR,
    ProbeStatistics,
    SpendProbe,
    TemporalReach,
    resolve_channel_dependent_effects,
)
from tests.mmm.incrementality.conftest import (
    compute_log_link_ground_truth_by_period,
    evaluate_under_spend,
    mediated_identity_oracle,
)
from tests.mmm.test_spend_reach import (
    assert_identical_statistics,
    effective_l_max,
    measure_reach,
    measure_spend_reach,
    measures_channel_mixing,
)


def identity_joint_oracle(mmm, *effect_vars, l_max=None):
    """All-channels increment for an additive model, read off the graph.

    The joint counterpart of :func:`mediated_identity_oracle`: a single
    counterfactual zeroing every channel at once, whose whole change in the
    linear predictor is the joint increment.  No per-channel column is read, so
    this is the one estimand a media transform that mixes channels cannot
    disturb.

    Parameters
    ----------
    mmm : MMM
        Fitted model built with ``link="identity"``.
    *effect_vars : str
        Contribution variables of the mediated effects to include.
    l_max : int, optional
        Carry-out length; defaults to the reconciled reach the module uses.

    Returns
    -------
    xr.DataArray
        All-time increment with dimensions ``(chain, draw, *dims)``.
    """
    dates = pd.to_datetime(mmm.idata.fit_data.date.values)
    actual = mmm.model["channel_data"].get_value()
    target_scale = mmm.idata.constant_data["target_scale"].squeeze(drop=True)
    if l_max is None:
        l_max = effective_l_max(mmm)
    freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
    eval_dates = dates[dates <= dates[-1] + l_max * freq_offset]

    def predictor(channel_data):
        return (
            evaluate_under_spend(mmm, channel_data, "channel_contribution"),
            [evaluate_under_spend(mmm, channel_data, var) for var in effect_vars],
        )

    base_channel, base_effects = predictor(actual)
    cf_channel, cf_effects = predictor(np.zeros_like(actual))

    delta = (base_channel - cf_channel).sum("channel")
    for base, counterfactual in zip(base_effects, cf_effects, strict=True):
        delta = delta + (base - counterfactual)

    return (delta.sel(date=eval_dates).sum(dim="date") * target_scale).transpose(
        "chain", "draw", ...
    )


class TestMediatedMuEffects:
    """Incrementality when a ``mu_effect`` stands between spend and the response.

    The module's original assumption was that a spend counterfactual reaches the
    response only through ``channel_contribution``.  A funnel effect breaks that:
    it reads ``channel_data`` itself, so part of the incremental response travels
    through the effect rather than through ``channel_contribution``.  These tests
    pin down that the mediated part is now included, that it is *material* (so a
    regression would be caught rather than shrugged at), and that an effect which
    has not opted in is refused instead of silently dropped.
    """

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize("counterfactual_spend_factor", [0.0, 1.01])
    def test_matches_oracle_under_log_link(
        self, funnel_log_link_fitted_mmm, frequency, counterfactual_spend_factor
    ):
        """Mediated increments match a per-channel posterior-predictive oracle.

        The oracle re-runs ``sample_posterior_predictive`` on the response scale
        for every (period, channel) counterfactual and never forms a
        linear-predictor difference, so agreement checks the mediated algebra,
        the widened carryover window and the windowing of the effect's own
        ``lf_budget`` data all at once.
        """
        mmm = funnel_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            l_max=effective_l_max(mmm),
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_matches_oracle_under_identity_link(self, funnel_identity_fitted_mmm):
        """The mediated path is included under an additive link too.

        Under ``link="identity"`` the increment is ``target_scale`` times the
        summed change in the linear predictor, so the oracle can read the
        mediated part straight off the effect's own contribution deterministic --
        an independent route to the same number.
        """
        mmm = funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, "funnel_effect_contribution", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_leave_one_out_overcounts_the_joint(self, funnel_log_link_fitted_mmm):
        """Per-channel increments do not sum to the joint, and are labelled so.

        Two sources of non-additivity compound here: the log link, and a funnel
        that mixes channels inside a saturating transform.  The per-channel
        numbers are leave-one-out, so interaction mass is counted by every
        channel that touches it and the sum exceeds the joint.  Asserting the
        direction rather than a value keeps this a statement about the estimand.
        """
        incr = funnel_log_link_fitted_mmm.incrementality

        loo = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        loo_total = float(loo.sum("channel").mean(("chain", "draw")))
        joint_total = float(joint.mean(("chain", "draw")))

        assert joint_total > 0
        assert loo_total > joint_total

    def test_joint_equals_channel_sum_for_an_additive_model(self, simple_fitted_mmm):
        """With an additive link and no mediation the two estimands coincide.

        This is the boundary case the paper's :math:`\\text{ROAS}_m` derivation
        assumes, and the reason the joint estimand is not interesting there.
        """
        incr = simple_fitted_mmm.incrementality

        loo = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        xr.testing.assert_allclose(loo.sum("channel"), joint, rtol=1e-10)

    def test_ignoring_the_mediated_path_understates_the_increment(
        self, funnel_log_link_fitted_mmm, monkeypatch
    ):
        """The mediated part is material, not a rounding correction.

        Reproduces the pre-fix behaviour by resolving no effects at all, which is
        exactly what the module used to do, and checks the resulting number is
        materially smaller.  Without a magnitude assertion, a regression that
        quietly dropped the effect again would still pass every other test here.

        Dropping the effect also has to be *caught*, so the completeness guard
        is checked to fire before being disabled to take the measurement.
        """
        incr = funnel_log_link_fitted_mmm.incrementality
        full = incr.compute_incremental_contribution(frequency="all_time")

        monkeypatch.setattr(
            preparation_module, "resolve_channel_dependent_effects", lambda model: ()
        )
        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

        monkeypatch.setattr(
            SpendProbe,
            "assert_increment_is_complete",
            lambda self, **kwargs: None,
        )
        direct_only = incr.compute_incremental_contribution(frequency="all_time")

        full_total = float(full.sum("channel").mean(("chain", "draw")))
        direct_total = float(direct_only.sum("channel").mean(("chain", "draw")))

        assert full_total > 0
        # The mediated path carries a double-digit share for one of the channels
        # in this fixture.  How large a share is a property of the priors, so the
        # bound is deliberately loose; what it rules out is the path vanishing.
        assert direct_total < 0.95 * full_total

    @pytest.fixture
    def probed(self, monkeypatch):
        """Every :class:`ProbedReach` ``_probe_reach`` returns during the test."""
        results = []
        probe_reach = _probe_reach

        def spy(fitted, *args, **kwargs):
            result = probe_reach(fitted, *args, **kwargs)
            results.append(result)
            return result

        monkeypatch.setattr(preparation_module, "_probe_reach", spy)
        return results

    def test_the_retained_baseline_drops_the_predictor(
        self, funnel_log_link_fitted_mmm, probed, monkeypatch
    ):
        """``mu`` is evaluated for the completeness check, then freed.

        Nothing after the check reads it, and the request holds the baseline
        until it ends.  The array itself is checked, not the dict key: the
        saving relies on the probe and the request sharing one baseline dict.
        """
        predictors = []
        evaluate = CounterfactualEvaluator.evaluate_baseline

        def spy(self, *args, **kwargs):
            out = evaluate(self, *args, **kwargs)
            predictors.append(weakref.ref(out[LINEAR_PREDICTOR]))
            return out

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", spy)
        funnel_log_link_fitted_mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        gc.collect()

        # Still holds the probe and the baseline.
        (result,) = probed
        stats = next(iter(result.probe.probes.values()))
        # The predictor was there, and the probe checked against it.
        assert stats.accounted
        # The first evaluation in _probe_reach is the baseline.
        assert predictors[0]() is None
        assert LINEAR_PREDICTOR not in result.baseline

    def test_folding_the_probe_one_sample_at_a_time_changes_nothing(
        self, mixing_funnel_identity_fitted_mmm, probed, monkeypatch
    ):
        """The probe's checks read maxima, so slicing the samples cannot move them.

        The fixtures are small enough to fold in one slice, so the slicing is
        forced here: one sample per slice, through the reach, the completeness
        check and the channel-mixing check, on a model that mixes channels.
        """
        incr = mixing_funnel_identity_fitted_mmm.incrementality

        whole = incr.compute_incremental_contribution(frequency="all_time")
        whole_mixes = probed[0].probe.mixes_channels(
            non_date_dims=probed[0].evaluator.non_date_dims
        )
        monkeypatch.setattr(ProbeStatistics, "FOLD_ELEMENTS", 1)
        sliced = incr.compute_incremental_contribution(frequency="all_time")
        sliced_mixes = probed[1].probe.mixes_channels(
            non_date_dims=probed[1].evaluator.non_date_dims
        )

        first, second = probed
        assert first.probe.probes.keys() == second.probe.probes.keys()
        for index, stats in first.probe.probes.items():
            assert stats.accounted
            assert_identical_statistics(stats, second.probe.probes[index])
        assert second.reach == first.reach
        assert whole_mixes
        assert sliced_mixes == whole_mixes
        xr.testing.assert_identical(sliced, whole)

    def test_effect_that_ignores_spend_is_left_alone(self, trend_effect_fitted_mmm):
        """A ``mu_effect`` the counterfactual cannot reach needs no opt-in.

        A linear trend does not read ``channel_data``, so it cancels in the
        difference.  It must be skipped without ever consulting its spec --
        otherwise every effect that already exists would suddenly have to opt in.
        """
        incr = trend_effect_fitted_mmm.incrementality

        assert resolve_channel_dependent_effects(incr.model) == ()
        # And the computation still runs, on the separable path.
        result = incr.compute_incremental_contribution(frequency="all_time")
        assert set(result.dims) == {"chain", "draw", "channel"}

    def test_effect_without_a_spec_raises(self, funnel_not_opted_in_fitted_mmm):
        """A spend-dependent effect that has not opted in is refused."""
        incr = funnel_not_opted_in_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="incrementality_spec"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_duck_typed_baseline_effect_still_works(
        self, duck_typed_baseline_effect_fitted_mmm
    ):
        """An effect that is not a ``MuEffect`` does not break incrementality.

        The additive-effect module documents duck typing as a supported way to
        write an effect, so such an effect has no ``contribution_var_name`` to
        read.  It is also not reached by a spend counterfactual here, which
        makes asking it for one pointless.  Demanding the attribute up front
        would turn every model owning such an effect into a crash.
        """
        incr = duck_typed_baseline_effect_fitted_mmm.incrementality

        assert resolve_channel_dependent_effects(incr.model) == ()
        result = incr.compute_incremental_contribution(frequency="all_time")
        assert set(result.dims) == {"chain", "draw", "channel"}

    def test_a_duck_typed_spend_effect_is_refused(
        self, duck_typed_spend_effect_fitted_mmm
    ):
        """An unattributable effect that spend reaches is caught, not ignored.

        The other side of the previous test: being unable to name the effect's
        contribution is only harmless while the counterfactual cannot reach it.
        Here it can, so the increment would be missing a real path -- and the
        completeness guard is what notices, since effect resolution deliberately
        said nothing.
        """
        incr = duck_typed_spend_effect_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_misreported_contribution_is_refused(self, funnel_misreported_fitted_mmm):
        """Naming the wrong contribution variable does not pass unnoticed.

        The effect names ``funnel_demand``: a real variable, spend-dependent,
        and not the term it adds to the linear predictor.  Evaluating it in
        place of the true contribution would leave the mediated path out of the
        increment while looking entirely well-formed.
        """
        incr = funnel_misreported_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

    @pytest.mark.parametrize(
        "model_fixture, blocked",
        [
            pytest.param("latent_demand_fitted_mmm", "latent_demand", id="opted in"),
            pytest.param(
                "two_route_latent_demand_fitted_mmm",
                "latent_demand",
                id="also reads spend directly",
            ),
            pytest.param(
                "misnamed_latent_demand_fitted_mmm",
                "latent_demand",
                id="contribution under another name",
            ),
            pytest.param(
                "duck_typed_latent_demand_fitted_mmm", "duck_demand", id="duck typed"
            ),
        ],
    )
    def test_a_spend_path_through_a_random_variable_is_refused(
        self, request, model_fixture, blocked
    ):
        """A mediator the posterior holds fixed is named, not left out of the increment.

        ``demand ~ Normal(f(spend), sigma)`` keeps its posterior draws whatever
        spend is, so the path from spend through it to the target is cut.  The
        opt-in check is satisfied by the effect's spec, or never sees the effect,
        and the completeness check compares a predictor and accounted nodes that
        both fail to move through ``demand``.  Before the structural guard the
        first case failed with an error about a ``__batch__`` dimension, and the
        other three returned the rest of the effect of spend as the total.
        """
        incr = request.getfixturevalue(model_fixture).incrementality

        with pytest.raises(NotImplementedError, match=blocked):
            incr.compute_joint_incremental_contribution(frequency="all_time")

    @pytest.mark.parametrize(
        "request_increment",
        [
            pytest.param(
                lambda incr: incr.contribution_over_spend(frequency="all_time"),
                id="ratio",
            ),
            pytest.param(
                lambda incr: incr.split_incremental_contribution_over_time(
                    frequency="monthly"
                ),
                id="split on windows",
            ),
            pytest.param(
                lambda incr: incr.split_incremental_contribution_over_time(
                    frequency="monthly", estimand="allocation"
                ),
                id="allocation",
            ),
        ],
    )
    def test_every_route_refuses_a_blocked_spend_path(
        self, misnamed_latent_demand_fitted_mmm, request_increment
    ):
        """Every public route reads the model through the same door.

        The allocation has structural guards of its own, but they look for a
        channel-dependent effect, and an effect that was never resolved is not
        one.  On windows the same model used to fail on the shape of
        ``demand``'s draws, which span the fitted dates and not the window.
        """
        incr = misnamed_latent_demand_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="latent_demand"):
            request_increment(incr)

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize(
        "fixture_name",
        [
            pytest.param(
                "measured_hub_fitted_mmm",
                id="a likelihood on an indicator of the mediator",
            ),
            pytest.param(
                "non_centered_demand_fitted_mmm",
                id="demand as a function of spend plus a shock",
            ),
        ],
    )
    def test_a_mediator_the_counterfactual_moves_matches_the_oracle(
        self, request, fixture_name, frequency
    ):
        """The two ways of writing a mediator that propagates are answered in full.

        A likelihood on an indicator is downstream of spend and feeds nothing,
        so it is not on a path.  The second model is what the refusal tells an
        author to write: its random variable does not depend on spend, and the
        shock built from it is frozen, which is what cuts it to a window.
        """
        mmm = request.getfixturevalue(fixture_name)

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency=frequency, l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_second_node_named_mu_leaves_the_increment_unchanged(
        self, funnel_identity_fitted_mmm, shadow_named_node
    ):
        """A second node named ``mu`` no longer creates an ambiguity.

        ``mu`` used to be anonymous under the identity link, so recovering it
        meant scanning the graph, where a shadow node made the name useless and
        the computation had to stop.  It is now registered as a Deterministic
        under both links, so it resolves through ``named_vars``, where PyMC
        enforces a unique name, and the shadow is simply not consulted.  The
        increment therefore has to come back *identical*, not merely non-None:
        a shadow that shifted the numbers would mean the wrong node was found.
        """
        incr = funnel_identity_fitted_mmm.incrementality
        unshadowed = incr.compute_incremental_contribution(frequency="all_time")

        shadow_named_node(funnel_identity_fitted_mmm, LINEAR_PREDICTOR)
        shadowed = incr.compute_incremental_contribution(frequency="all_time")

        xr.testing.assert_identical(shadowed, unshadowed)

    def test_a_frozen_predictor_says_the_check_was_skipped(
        self, funnel_log_link_fitted_mmm, monkeypatch
    ):
        """An unrecoverable predictor is announced, not passed over in silence.

        Freezing ``mu`` at its posterior value leaves it unable to respond to
        the probe, so there is nothing to check the accounted nodes against.
        The increment is still computed, but a model carrying ``mu_effects`` is
        exactly the case the completeness check exists for, and losing it
        without a word is how a missing mediated path would go unnoticed.
        """
        monkeypatch.setattr(
            type(funnel_log_link_fitted_mmm),
            "frozen_deterministics",
            property(lambda self: [LINEAR_PREDICTOR]),
        )
        incr = funnel_log_link_fitted_mmm.incrementality

        with pytest.warns(UserWarning, match="completeness of the increment"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_global_effect_selects_full_axis_evaluation(
        self, global_normalization_fitted_mmm
    ):
        """An effect reading the whole series is evaluated on the whole series.

        ``spend / spend.mean("date")`` has no bounded reach to widen a window
        by: perturbing one date moves *every* date, including earlier ones,
        because the denominator is a reduction over the axis.  Evaluating it on
        a window would silently compute a different function -- the mean of the
        window rather than of the series -- so the probe has to notice and
        switch to the full axis.

        A monthly frequency is what gives the test teeth: at ``all_time`` the
        window is already the whole axis and the distinction cannot fail.

        The oracle sums each period's difference to the axis end.  A perturbation
        that moves every date has no tail length to stop at, so a sum ending
        ``l_max`` past the period would leave out moves the effect demonstrably
        makes: the correction is to the oracle, whose old window was the model's
        ``l_max`` for want of anything better, and not to the assertion.
        """
        mmm = global_normalization_fitted_mmm

        assert measure_reach(mmm)["global_effect_contribution"].requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", full_axis=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_global_effect_is_exactly_zero_at_unit_factor(
        self, global_normalization_fitted_mmm
    ):
        """Not perturbing spend produces no increment, to the last bit.

        Under full-axis evaluation the counterfactual array at ``alpha = 1.0``
        is the baseline array, so the two evaluations are the same computation
        on the same inputs and the difference is exactly zero -- no tolerance
        needed.  A windowing bug would show up here as a small non-zero number,
        which is the shape a truncation error takes.
        """
        result = global_normalization_fitted_mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", counterfactual_spend_factor=1.0
        )

        np.testing.assert_array_equal(result.values, np.zeros_like(result.values))

    def test_under_declared_carryover_is_refused(
        self, funnel_under_declared_fitted_mmm
    ):
        """Declaring less reach than the effect has raises, with both numbers.

        This is the quiet failure the measurement exists for: the window would
        be sized for the direct path, the mediated tail would fall outside it,
        and the increment would come back low with nothing to indicate anything
        had been cut.
        """
        incr = funnel_under_declared_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="additional_carryover_lags=0"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_measured_reach_is_covered_by_the_declaration(
        self, funnel_log_link_fitted_mmm
    ):
        """The fixture declares at least what the probe measures.

        The oracle these tests compare against builds its window from the
        declaration, so a measurement exceeding it would make the module and the
        oracle disagree about the window rather than about the algebra.
        """
        mmm = funnel_log_link_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)
        measured = measure_reach(mmm)["funnel_effect_contribution"]

        assert not measured.requires_full_axis
        # Two chained adstocks of l_max each reach 2 * (l_max - 1) lags, of
        # which the model's own window already covers l_max.
        assert measured.additional_carryover_lags == mmm.adstock.l_max - 2
        assert measured.additional_carryover_lags <= effects[0].declared_carryover_lags

    def test_effective_l_max_widens_the_window(self, funnel_log_link_fitted_mmm):
        """A mediated path that chains a second adstock lengthens the window."""
        mmm = funnel_log_link_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)

        assert len(effects) == 1
        assert effects[0].contribution_var == "funnel_effect_contribution"
        extra = mmm.mu_effects[0].demand_transform.adstock.l_max
        assert effective_l_max(mmm) == mmm.adstock.l_max + extra

    def test_the_window_length_is_a_known_number(self, funnel_log_link_fitted_mmm):
        """The window the oracle sums over, written down rather than derived.

        Every other mediated test takes its window from ``effective_l_max``, which
        reads it back off the module.  Narrow the module's own calculation and both
        sides narrow together, so a dozen oracle comparisons keep passing while the
        mediated tail is quietly cut off.  One literal is what breaks that tie.
        """
        mmm = funnel_log_link_fitted_mmm

        assert mmm.adstock.l_max == 3
        assert mmm.mu_effects[0].demand_transform.adstock.l_max == 3
        assert effective_l_max(mmm) == 6

    def test_a_declared_full_axis_mode_is_honoured(self, funnel_full_axis_fitted_mmm):
        """``evaluation_mode="full"`` overrides a measurement that says otherwise.

        The effect's reach is bounded and the probe says so, so ``"auto"`` would
        give it a window.  An author may still know of a dependence on the whole
        series that one perturbation cannot reveal, and honouring the declaration
        costs compute rather than correctness -- which the oracle then confirms.
        """
        mmm = funnel_full_axis_fitted_mmm

        reach = measure_spend_reach(mmm)
        assert not reach.measured["funnel_effect_contribution"].requires_full_axis
        assert reach.requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=effective_l_max(mmm)
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_an_unbounded_mediated_tail_is_summed_to_the_axis_end(
        self, long_tail_funnel_fitted_mmm
    ):
        """A tail the axis cannot bound is summed whole, not cut back to ``l_max``.

        The mediator's second adstock is long enough that a perturbation early in
        the series still moves the very last fitted date, so the probe cannot put
        a number on the tail and selects full-axis evaluation.  Full-axis mode
        widens the *window*, and the danger is that it stops there: the dates
        entering the *sum* used to be bounded by ``end + effective_l_max``, which
        for an effect declaring nothing is the model's own ``l_max``.  The tail
        beyond that was computed correctly and then dropped, so the increment came
        back low with nothing to indicate anything had been cut, which is exactly
        the failure the measurement exists to prevent.

        The oracle sums every date from the period's start onwards, which is what
        a reach that could not be bounded leaves as the only honest window.
        """
        mmm = long_tail_funnel_fitted_mmm

        reach = measure_spend_reach(mmm)
        # Guards the premise: the tail is unbounded, and nothing was declared.
        assert reach.measured["funnel_effect_contribution"].requires_full_axis
        assert reach.requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", full_axis=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_declaring_a_window_for_a_date_reduction_is_refused(
        self, windowed_global_normalization_fitted_mmm
    ):
        """``evaluation_mode="window"`` against a measured full-axis need raises.

        The mirror image of an under-declared carryover: the declaration is
        falsifiable, the probe falsifies it, and honouring it would evaluate the
        mean of the window in place of the mean of the series.
        """
        incr = windowed_global_normalization_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="evaluation_mode='window'"):
            incr.compute_incremental_contribution(frequency="monthly")

    def test_a_dark_start_still_measures_the_mediated_reach(
        self, dark_start_funnel_fitted_mmm
    ):
        """A flighted campaign does not disable the probe.

        The end-to-end form of :class:`TestSpendProbe`'s blocker: with no spend
        before the tenth date, a probe placed a quarter of the way along the axis
        perturbs an all-zero row, measures nothing, and sizes the window from the
        model's own adstock alone.  The mediated tail then falls outside it and the
        increment comes back low with nothing to indicate anything was cut, so the
        oracle -- which sums over the *right* window -- is what catches it.
        """
        mmm = dark_start_funnel_fitted_mmm
        spend = mmm.data.get_channel_data().values
        assert not spend[len(spend) // 4].any()  # guards the premise

        assert effective_l_max(mmm) == 6
        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=6
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_mediator_reading_a_dark_channel_is_probed_on_its_own_dates(
        self, dark_probe_funnel_fitted_mmm, partial_channel_funnel_fitted_mmm
    ):
        """A mediated channel dark at the probed date still gets its tail.

        An A/B on one graph: the mediator reads ``channel_1`` alone and declares
        nothing, so the window has only the measurement to go on.  In the control
        every date carries spend on both channels; in the treatment the channels'
        spend supports are disjoint, and a probe placed by total spend lands
        where ``channel_1`` is dark -- the mediator then came back bit-identical,
        its measured reach collapsed to nothing, and the window was sized from
        the model's own adstock alone, silently understating the increment.  The
        two arms have to agree: probing per channel when no date covers them all
        is what makes them.
        """
        control = partial_channel_funnel_fitted_mmm
        treatment = dark_probe_funnel_fitted_mmm

        # Guards the premise: no date moves both channels, and the head of the
        # axis -- where a single probe would land -- is dark on the mediated one.
        spend = treatment.data.get_channel_data().values
        assert not (spend[:, 0] * spend[:, 1]).any()
        assert not spend[: len(spend) // 8, 0].any()

        reach_control = measure_spend_reach(control)
        reach_treatment = measure_spend_reach(treatment)
        mediator = "funnel_effect_contribution"

        assert reach_control.measured[mediator] != TemporalReach.none()
        assert reach_treatment.measured[mediator] == reach_control.measured[mediator]
        assert reach_treatment.effective_l_max == reach_control.effective_l_max
        assert not reach_treatment.requires_full_axis

        result = treatment.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            treatment, frequency="all_time", l_max=reach_treatment.effective_l_max
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_evaluator_discovers_the_effect_s_own_data(
        self, funnel_log_link_fitted_mmm
    ):
        """Date-indexed inputs an effect reads are found in the graph, not declared.

        ``lf_budget`` has to be cut to the same window as spend or the graph is
        handed inputs of two different lengths.  Discovery is by traversal so an
        effect cannot forget to mention one; ``channel_data`` and ``time_index``
        are handled separately and must not be double-counted.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        effects = resolve_channel_dependent_effects(incr.model)

        evaluator = CounterfactualEvaluator(
            pymc_model=mmm.model,
            posterior=incr.idata.posterior.dataset,
            response_vars=["channel_contribution", effects[0].contribution_var],
            frozen_deterministics=mmm.frozen_deterministics,
            dates=incr.data.dates,
        )

        assert evaluator.windowed_data_vars == ("lf_budget",)
        assert evaluator.non_date_dims["channel_contribution"] == ("channel",)
        assert evaluator.non_date_dims["funnel_effect_contribution"] == ()

    def test_cutting_an_input_matches_the_spend_window(self, incrementality_lite):
        """An auxiliary input is cut position for position like spend is."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        periods = _create_period_groups(
            incr.data.dates, dates[0], dates[-1], "original"
        )
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )
        values = np.arange(len(dates), dtype="float64") + 1.0

        cut = windows.cut(values, dtype="float64")

        assert cut.shape == (len(periods), windows.max_window)
        # Fitted values start at position zero, in order.
        window = windows.windows[0]
        np.testing.assert_allclose(cut[0, : window.n_actual], values[window.in_window])
        # Anything past the window's own length is padding, and is zero.
        assert (cut[0, window.n_actual :] == 0).all()

    @staticmethod
    def _scenarios(incrementality_lite, *, channel_axis, estimand, frequency):
        """Build scenarios directly, bypassing the compiled evaluation."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        periods = _create_period_groups(incr.data.dates, dates[0], dates[-1], frequency)
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )
        return periods, windows.build_scenarios(
            baseline_array=baseline_array,
            counterfactual_spend_factor=0.0,
            dtype="float64",
            channel_axis=channel_axis,
            n_channels=baseline_array.shape[-1],
            estimand=estimand,
        )

    def test_per_channel_scenarios_perturb_one_channel_each(self, incrementality_lite):
        """In per-channel mode each scenario zeroes exactly one channel."""
        n_channels = incrementality_lite[0].data.get_channel_spend().shape[-1]
        _, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=0,
            estimand="per_channel",
            frequency="all_time",
        )

        assert scenarios.spend.shape[0] == n_channels
        for channel in range(n_channels):
            spend = scenarios.spend[scenarios.rows[(0, channel)]]
            assert (spend[:, channel] == 0).all()
            others = [c for c in range(n_channels) if c != channel]
            assert (spend[:, others] != 0).any()

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize(
        ("channel_axis", "estimand", "per_period"),
        [
            (None, "per_channel", 1),
            (None, "joint", 1),
            (0, "per_channel", 2),
            (0, "joint", 1),
        ],
    )
    def test_only_the_scenarios_that_are_read_are_built(
        self, incrementality_lite, frequency, channel_axis, estimand, per_period
    ):
        """Scenario counts are pinned, per estimand and per mode.

        Everything downstream is proportional to this count -- the perturbed
        spend arrays, the compiled evaluation, the memory it holds -- so a
        mediated model asked for the joint number must not build the
        per-channel rows it will never read.  Separable models need one
        all-channels row either way, since each channel's column can be read
        straight off it.
        """
        periods, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=channel_axis,
            estimand=estimand,
            frequency=frequency,
        )

        assert scenarios.spend.shape[0] == per_period * len(periods)
        # And whatever the estimand asks to read is addressable.
        keys = (
            range(2)
            if estimand == "per_channel" and channel_axis is not None
            else [None]
        )
        for period_idx in range(len(periods)):
            for key in keys:
                assert (period_idx, key) in scenarios.rows

    def test_the_joint_scenario_zeroes_every_channel(self, incrementality_lite):
        """The all-channels perturbation is exactly that."""
        _, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=0,
            estimand="joint",
            frequency="all_time",
        )

        assert (scenarios.spend[scenarios.rows[(0, None)]] == 0).all()


class TestChannelMixingMediaTransforms:
    r"""Increments when the media transform itself is not separable across channels.

    Both readout sites in the module rest on the same unverified assumption: that
    :math:`v_{t,c}` depends on channel *c*'s spend alone.  A saturation of the
    shape :math:`x_c / (1 + \sum_{c'} x_{c'})` is expressible -- ``forward_pass``
    hands the saturation the whole ``(date, channel)`` tensor -- and breaks it in
    both places at once.  Without an effect, the module perturbs every channel
    together and reads column *m* as channel *m*'s unilateral counterfactual; with
    one, it perturbs channel *m* alone but then discards the movement its
    perturbation caused in every other column.  Neither failure is visible to the
    existing guards: the reach probe collapses the channel dimension, and the
    completeness identity sums over channels, so it still closes.
    """

    def test_a_mixing_transform_matches_the_unilateral_oracle(
        self, mixing_identity_fitted_mmm
    ):
        """The separable branch: per-channel increments are truly unilateral.

        The oracle zeroes one channel at a time and sums the *whole* change in
        ``channel_contribution``, which is what the increment for channel *m*
        means.  On a single all-channels perturbation, column *m* answers a
        different question -- what channel *m* contributed when every channel was
        dark -- and the two numbers are not close.
        """
        mmm = mixing_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, l_max=effective_l_max(mmm), sum_channels=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_the_mixing_is_material(self, mixing_identity_fitted_mmm):
        """The two readouts differ by far more than rounding.

        Without this, a regression that quietly went back to reading the joint
        row's column *m* could still satisfy a loose tolerance somewhere.  The
        column readout attributes the whole shared denominator to every channel,
        so it overstates each one.
        """
        mmm = mixing_identity_fitted_mmm

        unilateral = mediated_identity_oracle(
            mmm, l_max=effective_l_max(mmm), sum_channels=True
        )
        joint_column = mediated_identity_oracle(mmm, l_max=effective_l_max(mmm))

        assert float(unilateral.mean(("chain", "draw")).sum()) > 0
        assert float(joint_column.mean(("chain", "draw")).sum()) > 1.2 * float(
            unilateral.mean(("chain", "draw")).sum()
        )

    def test_a_mediated_mixing_transform_matches_the_unilateral_oracle(
        self, mixing_funnel_identity_fitted_mmm
    ):
        """The mediated branch: the dedicated per-channel row is read whole.

        The funnel effect already forces one counterfactual per channel, so the
        perturbation is right; what the pre-fix readout does is take channel
        *m*'s column out of it and drop the movement the same perturbation caused
        in the other columns.  That movement is exactly zero for a separable
        transform, which is why this needs a mixing one to have anything to fail
        on.
        """
        mmm = mixing_funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm,
            "funnel_effect_contribution",
            l_max=effective_l_max(mmm),
            sum_channels=True,
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_mixing_is_detected_and_separability_is_not_assumed(
        self, mixing_identity_fitted_mmm, simple_fitted_mmm
    ):
        """The probe measures the assumption rather than the module taking it.

        The detection is what routes a mixing model onto per-channel scenarios in
        the first place, and it has to stay quiet for a separable model or every
        plain MMM pays a factor of ``n_channels`` for nothing.
        """
        assert measures_channel_mixing(mixing_identity_fitted_mmm)
        assert not measures_channel_mixing(simple_fitted_mmm)

    def test_the_joint_estimand_is_unaffected_by_mixing(
        self, mixing_identity_fitted_mmm
    ):
        """Perturbing every channel at once needs no per-channel column at all.

        The joint number sums the contribution delta over channels either way, so
        mixing changes nothing about how it is read -- and it must not start
        paying for per-channel scenarios it would never look at.
        """
        mmm = mixing_identity_fitted_mmm

        result = mmm.incrementality.compute_joint_incremental_contribution(
            frequency="all_time"
        )
        expected = identity_joint_oracle(mmm, l_max=effective_l_max(mmm))

        assert "channel" not in result.dims
        xr.testing.assert_allclose(result, expected, rtol=1e-6)


class TestMediatedEdgeCases:
    """Mediation crossed with the settings that change how a window is built.

    Every test in :class:`TestMediatedMuEffects` uses the same funnel fixture at
    its default settings, so the mediated path and the ordinary machinery are
    only ever exercised in one combination.  These are the combinations where
    the two interact: the window's length, its position on the date axis, the
    layout of the array being perturbed, and how many effects have to be
    collected.
    """

    def test_the_window_comes_from_the_mediator_when_the_model_carries_nothing(
        self, funnel_instantaneous_adstock_fitted_mmm
    ):
        """With an instantaneous adstock, the mediated path sets the window alone.

        Every other mediated test has the model's own adstock to fall back on,
        so a bug that widened the window by the model's ``l_max`` instead of the
        mediator's would still land inside the right ballpark.  Here the model's
        adstock reaches lag zero only and the mediator has to supply the rest.
        """
        mmm = funnel_instantaneous_adstock_fitted_mmm

        assert mmm.adstock.l_max == 1
        l_max = effective_l_max(mmm)
        assert l_max > mmm.adstock.l_max

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=l_max
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_carryover_can_be_excluded_under_mediation(
        self, funnel_log_link_fitted_mmm
    ):
        """``include_carryover=False`` still evaluates on the widened window.

        The two lengths do different jobs and must not be conflated: the window
        is sized for the longest path spend can take, so the graph sees the
        right inputs, while the *evaluation mask* is what ``include_carryover``
        narrows to the period itself.  Collapsing the window along with the mask
        would change the numbers inside the period too.
        """
        mmm = funnel_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", include_carryover=False
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency="monthly",
            include_carryover=False,
            l_max=effective_l_max(mmm),
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)
        # And excluding the tail really does leave something out.
        with_carryover = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        assert float(result.sum()) < float(with_carryover.sum())

    def test_a_time_varying_multiplier_survives_the_widened_window(
        self, funnel_time_varying_media_fitted_mmm
    ):
        """Mediation and ``time_index`` are consistent about where a window sits.

        The HSGP multiplier evaluates its basis at the window's absolute
        positions on the date axis, and mediation is what makes that window
        wider than the model's own adstock implies.  Get the positions from the
        un-widened window and the multiplier is read at the wrong dates.
        """
        mmm = funnel_time_varying_media_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_two_mediators_are_both_collected_and_the_longer_sets_the_window(
        self, two_mediators_fitted_mmm
    ):
        """Two effects of different reach: both included, the wider one governs.

        Taking the first effect's reach, or averaging the two, would truncate
        the slower mediator's tail; summing only one contribution would drop a
        real path.  A single-effect fixture cannot tell any of these apart.
        """
        mmm = two_mediators_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)

        assert {effect.contribution_var for effect in effects} == {
            "funnel_effect_contribution",
            "slow_effect_contribution",
        }
        declared = [effect.declared_carryover_lags for effect in effects]
        assert effective_l_max(mmm) == mmm.adstock.l_max + max(declared)

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_panel_model_perturbs_the_channel_axis_not_the_first_one(
        self, panel_mediated_fitted_mmm
    ):
        """Mediated panel models index ``channel`` where it actually is.

        ``channel_data`` is ``(date, country, channel)`` here, so the
        per-channel scenarios have to perturb the last axis.  Perturbing axis
        zero of the non-date axes would silently zero a *country* instead, and
        with two of each the shapes would agree throughout.

        The effect's contribution also drops the panel dimension, which the
        increment has to broadcast back rather than refuse.
        """
        mmm = panel_mediated_fitted_mmm
        incr = mmm.incrementality

        (effect,) = resolve_channel_dependent_effects(incr.model)
        assert effect.contribution_var == "global_effect_contribution"

        result = incr.compute_incremental_contribution(frequency="all_time")
        expected = mediated_identity_oracle(mmm, effect.contribution_var)

        assert set(result.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_panel_log_link_model_with_a_mediator_matches_the_oracle(
        self, panel_mediated_log_link_fitted_mmm
    ):
        """Panel layout, log link and mediation combine without shortcuts.

        ``channel_data`` is ``(date, country, channel)``, the effect's
        contribution drops the panel dimension, and the log-link reducer weights
        the perturbation with a ``(date, country)`` baseline response.  The
        identity-link panel test and the non-mediated log-link panel test each
        pass with one of those axes confused in a way the other cancels; the
        combination is what pins all three down at once.
        """
        mmm = panel_mediated_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=effective_l_max(mmm)
        )

        assert set(result.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_subsampling_the_posterior_keeps_the_mediated_path(
        self, funnel_log_link_fitted_mmm
    ):
        """``num_samples`` selects draws for every evaluated node alike.

        The mediated increment reads several nodes out of one compiled
        evaluation, so a subsample that applied to ``channel_contribution`` but
        not to the effect would misalign the two and produce a difference of
        unrelated draws -- a wrong number, not an error.
        """
        incr = funnel_log_link_fitted_mmm.incrementality

        result = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=20260804
        )

        assert result.sizes["draw"] * result.sizes["chain"] == 10
        # And it is still the mediated number, not the direct one: rerunning on
        # the same subsample is deterministic, so the two agree exactly.
        again = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=20260804
        )
        xr.testing.assert_allclose(result, again, rtol=0)

    @pytest.mark.parametrize("counterfactual_spend_factor", [0.0, 0.5, 1.0, 1.01])
    @pytest.mark.parametrize("estimand", ["per_channel", "joint"])
    def test_every_factor_and_estimand_matches_the_oracle(
        self, funnel_log_link_fitted_mmm, counterfactual_spend_factor, estimand
    ):
        """The whole factor grid, on both estimands, under mediation.

        ``0.0`` is the leave-one-out case, ``0.5`` a halving, ``1.01`` the
        marginal perturbation, and ``1.0`` no intervention at all -- which must
        come back as exactly zero rather than as accumulated float noise, since
        the counterfactual array is then the baseline array.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        compute = (
            incr.compute_incremental_contribution
            if estimand == "per_channel"
            else incr.compute_joint_incremental_contribution
        )

        result = compute(
            frequency="all_time",
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

        if counterfactual_spend_factor == 1.0:
            np.testing.assert_array_equal(result.values, np.zeros_like(result.values))
            return

        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency="all_time",
            counterfactual_spend_factor=counterfactual_spend_factor,
            l_max=effective_l_max(mmm),
            joint=estimand == "joint",
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_the_gap_between_the_estimands_has_no_fixed_direction(
        self, negative_effect_fitted_mmm
    ):
        """Summed per-channel increments can fall *below* the joint one.

        With strictly positive contributions the per-channel numbers overcount,
        because interaction mass is claimed by every channel that touches it --
        which is the case the module docstring used to state as though it were
        general.  A mediated term that subtracts from the response reverses the
        interaction, and the sum lands under the joint number instead.  The
        estimands differ by an interaction, not by a bias with a known sign.
        """
        incr = negative_effect_fitted_mmm.incrementality

        per_channel = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        summed = float(per_channel.sum("channel").mean(("chain", "draw")))
        joint_total = float(joint.mean(("chain", "draw")))

        assert summed < joint_total


class TestIncrementalitySpecValidation:
    """What the extension point accepts, and what it refuses.

    ``IncrementalitySpec`` is the only thing a third-party effect has to write
    to take part in incrementality, and its ``additional_carryover_lags`` sizes
    an evaluation window.  Accepting ``True`` or ``1.5`` there would produce a
    window of a nonsensical length rather than a message saying so.
    """

    @pytest.mark.parametrize("bad", [-1])
    def test_a_negative_window_is_refused(self, bad):
        """A negative carryover length is a mistake, not a shorter window."""
        with pytest.raises(ValidationError, match="additional_carryover_lags"):
            IncrementalitySpec(additional_carryover_lags=bad)

    @pytest.mark.parametrize("bad", [1.5, 2.0, True, "3"])
    def test_a_non_integer_window_is_refused(self, bad):
        """Only integers size a window; a float or a bool is a typo."""
        with pytest.raises(ValidationError, match="additional_carryover_lags"):
            IncrementalitySpec(additional_carryover_lags=bad)

    @pytest.mark.parametrize("good", [0, 7, np.int64(4)])
    def test_an_integer_window_is_accepted(self, good):
        """Zero is meaningful, and a NumPy integer is still an integer.

        ``0`` says "this effect adds no carryover of its own", which the
        reconciliation then checks against the probe.  NumPy integers arrive
        wherever a caller writes ``spec.l_max`` of something array-shaped.
        """
        spec = IncrementalitySpec(additional_carryover_lags=good)

        assert spec.additional_carryover_lags == int(good)

    def test_the_default_leaves_everything_to_be_measured(self):
        """An empty spec opts in and declares nothing."""
        spec = IncrementalitySpec()

        assert spec.additional_carryover_lags is None
        assert spec.evaluation_mode == "auto"

    def test_an_unknown_field_is_refused(self):
        """A misspelled field is a silent no-op unless the model forbids it."""
        with pytest.raises(ValidationError, match="carryover_lags"):
            IncrementalitySpec(carryover_lags=3)

    @pytest.mark.parametrize("bad", ["windowed", "partial", ""])
    def test_an_unknown_evaluation_mode_is_refused(self, bad):
        """The mode is a closed set; anything else would be read as ``auto``."""
        with pytest.raises(ValidationError, match="evaluation_mode"):
            IncrementalitySpec(evaluation_mode=bad)

    def test_the_spec_is_immutable(self):
        """An effect's declaration cannot be edited after it is read."""
        spec = IncrementalitySpec(additional_carryover_lags=2)

        with pytest.raises(ValidationError):
            spec.additional_carryover_lags = 5
