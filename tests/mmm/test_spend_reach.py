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
"""Tests for the spend-reach probe: window length and increment completeness."""

import dataclasses
import gc
import weakref

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from pytensor.graph.traversal import ancestors

from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.additive_effect import IncrementalitySpec
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.incrementality import kernel_trailing_lags
from pymc_marketing.mmm.spend_reach import (
    CHANNEL_CONTRIBUTION,
    COMPLETENESS_ACCUMULATION_SAFETY_FACTOR,
    LINEAR_PREDICTOR,
    ChannelDependentEffect,
    ProbeStatistics,
    SpendProbe,
    SpendReach,
    TemporalReach,
    completeness_tolerance,
    linear_predictor,
    refuse_blocked_spend_paths,
    resolve_channel_dependent_effects,
)
from tests.mmm.conftest import (
    FrozenLevelEffect,
    ObservedDemandEffect,
    PotentialTiedDemandEffect,
    RandomContributionEffect,
    SpendScaledPriorEffect,
)


class FakeEvaluator:
    """Evaluator stand-in whose nodes are known functions of spend.

    :class:`SpendProbe` asks two things of an evaluator: the dtype the spend array
    has to be in, and an evaluation of every node under a given spend array.
    Supplying analytic nodes -- a causal filter of a chosen length, a reduction
    over ``date`` -- makes the measurement checkable against arithmetic rather
    than against a fitted model, and makes the degenerate spend arrays the probe
    has to survive cheap to construct.
    """

    channel_dtype = "float64"
    non_date_dims = {CHANNEL_CONTRIBUTION: ("channel",), LINEAR_PREDICTOR: ()}
    """The dimensions after ``sample`` and ``date`` of the usual analytic nodes."""

    def __init__(self, **nodes):
        self.nodes = nodes

    def evaluate_baseline(self, channel_data):
        """Evaluate every node under *channel_data*."""
        return {name: node(channel_data) for name, node in self.nodes.items()}


def causal_filter(reach):
    """A ``channel_contribution``-shaped node moving for *reach* dates after spend.

    An impulse at date *i* therefore moves dates ``i .. i + reach - 1`` and no
    others, which is what an adstock of ``l_max = reach`` does.
    """

    def node(spend):
        out = np.zeros_like(spend, dtype="float64")
        for lag in range(reach):
            out[lag:] += spend[: len(spend) - lag] / (lag + 1)
        return out[np.newaxis]

    return node


def single_channel_filter(reach, channel):
    """A mediator-shaped node reading one channel and ignoring the others.

    An effect is free to select channels before transforming, so its node moves
    only when *that* channel's spend does -- the case a probe placed by total
    spend alone can miss entirely.
    """

    def node(spend):
        out = np.zeros(len(spend))
        column = spend[:, channel]
        for lag in range(reach):
            out[lag:] += column[: len(column) - lag] / (lag + 1)
        return out[np.newaxis]

    return node


def separable_columns(spend):
    """A ``channel_contribution`` whose column *c* reads channel *c* alone.

    What every stock adstock/saturation pair produces, and the assumption the
    separable readout rests on: perturbing one channel leaves every other column
    bit-identical.
    """
    return (spend / (1.0 + spend))[np.newaxis]


def shared_denominator_columns(spend):
    """A ``channel_contribution`` whose columns compete for one pool.

    ``x_c / (1 + sum_c x_c)``: expressible as a custom saturation, since
    ``forward_pass`` hands the whole ``(date, channel)`` tensor over, and enough
    to make column *m* of an all-channels counterfactual something other than
    channel *m*'s unilateral counterfactual.
    """
    return (spend / (1.0 + spend.sum(axis=-1, keepdims=True)))[np.newaxis]


def leaks_into_the_next_channel(spend):
    """A ``channel_contribution`` mixing in one direction only.

    Channel 0's spend enters channel 1's column, and nothing enters channel 0's.
    A single probe placed on channel 1 therefore sees a perfectly separable
    graph, which is why the mixing probes are taken per channel.
    """
    out = spend / (1.0 + spend)
    if spend.shape[-1] > 1:
        out[..., 1] = out[..., 1] + 0.5 * spend[..., 0]
    return out[np.newaxis]


def date_normalized(spend):
    """A node whose value at every date depends on every date.

    ``x / x.mean("date")`` and its relatives: not a causal filter, so no window
    reproduces it.  Written here as a ``channel_contribution``, because a custom
    saturation is free to do this and no ``mu_effect`` need be involved.
    """
    total = spend.reshape(len(spend), -1).sum(axis=1)
    return (total / total.mean())[np.newaxis]


def constant_node(spend):
    """A node a change in spend does not move at all."""
    return np.ones((1, len(spend)))


def ramp(week, first, last):
    """Spend rising by one per date from *first* to *last*, zero elsewhere.

    A flight that builds up toward its last week puts its largest spend at its
    end, which is what makes a late flight hard to probe.
    """
    return np.where((week >= first) & (week <= last), week - first + 1.0, 0.0)


def float32_cancellation_values(
    n_dates,
    *,
    n_channels=6,
    node_magnitude=12_000.0,
    delta=2e-3,
    changed=2,
    seed=27,
):
    """Build float32 ``channel_contribution``/predictor arrays with rounding noise.

    ``channel_totals`` and ``probed_totals`` agree exactly in float64: only
    ``changed`` moves, by exactly *delta*.  Rounding each side to float32
    independently -- the per-channel totals on one side, their sum on the other
    -- does not preserve that identity, because the sum's float32 grid (spacing
    ``eps32 * node_magnitude``) is coarser than the grid a single small channel
    rounds on.  The resulting mismatch is on the order of ``eps32 *
    node_magnitude``, not of *delta*, which is what makes it noise rather than a
    real unaccounted contribution: it does not shrink as more decimal digits of
    *delta* are supplied, and it does not grow if the channels are re-scaled
    without changing ``node_magnitude``.

    Parameters
    ----------
    n_dates : int
        Number of dates to broadcast the (date-independent) values over.
    n_channels : int, default=6
        Number of synthetic ``channel_contribution`` components.
    node_magnitude : float, default=12_000.0
        Target magnitude of the predictor and of the channel totals combined --
        the scale the float32 rounding step is taken relative to.
    delta : float, default=2e-3
        Size of the move applied to channel *changed*, small relative to
        *node_magnitude*.
    changed : int, default=2
        Index of the channel that moves.
    seed : int, default=27
        Seed for the channel split.  Fixed rather than randomized per test run:
        the magnitude of the float32 cancellation this produces depends on
        exactly where the rounding boundaries fall, and a seed found to produce
        a representative amount of it is kept rather than re-drawn.

    Returns
    -------
    tuple of np.ndarray
        ``(channel_base, channel_probed, predictor_base, predictor_probed)``,
        each float32, shaped ``(n_dates, n_channels)`` for the channel pair and
        ``(n_dates,)`` for the predictor pair.
    """
    rng = np.random.default_rng(seed)
    channel_totals = rng.uniform(10.0, 3000.0, n_channels)
    channel_totals *= node_magnitude / channel_totals.sum()
    probed_totals = channel_totals.copy()
    probed_totals[changed] += delta

    channel_base32 = channel_totals.astype("float32")
    channel_probed32 = probed_totals.astype("float32")
    # The predictor is rounded from the float64 *sum*, not from the already
    # float32-rounded channel totals: that is what a real graph does, since the
    # predictor and channel_contribution are separate evaluations rather than
    # one derived from the other's rounded output.
    predictor_base32 = np.float32(channel_base32.sum(dtype=np.float32))
    predictor_probed32 = np.float32(channel_probed32.sum(dtype=np.float32))

    channel_base = np.broadcast_to(channel_base32, (n_dates, n_channels)).astype(
        "float32"
    )
    channel_probed = np.broadcast_to(channel_probed32, (n_dates, n_channels)).astype(
        "float32"
    )
    predictor_base = np.full(n_dates, predictor_base32, dtype="float32")
    predictor_probed = np.full(n_dates, predictor_probed32, dtype="float32")
    return channel_base, channel_probed, predictor_base, predictor_probed


def dtype_probe(*, spend, channel_dtype, **paired_arrays):
    """Build a :class:`SpendProbe` whose nodes return arrays chosen by hand.

    :class:`FakeEvaluator` normally derives a node's output from the spend array
    it is handed; here the desired -- already dtype-rounded -- baseline and
    probed values are supplied directly, because the cancellation this module
    tests for is the product of a real graph's many chained float32 operations,
    which a two-line node function cannot reproduce from arithmetic on *spend*
    alone.

    Each entry of *paired_arrays* maps a node name to a ``(baseline, probed)``
    pair.  :class:`SpendProbe` evaluates a node exactly twice: once outside
    construction, building the baseline dict from the untouched *spend* array,
    and once inside ``__init__``, evaluating the perturbed array.  The node
    function returns the baseline member of the pair when handed an array equal
    to *spend*, and the probed member otherwise.

    Parameters
    ----------
    spend : np.ndarray
        Actual spend, ``(n_dates, n_channels)``.  Only its shape and the dates
        it makes probeable matter; the constructed nodes ignore its values.
    channel_dtype : str
        Dtype the evaluator reports, and so the dtype the perturbed spend array
        is cast to before a node ever sees it.
    **paired_arrays
        Node name to ``(baseline, probed)`` array pair.

    Returns
    -------
    SpendProbe
        A probe built from the paired arrays.
    """

    def make_node(baseline_value, probed_value):
        def node(candidate):
            return baseline_value if np.array_equal(candidate, spend) else probed_value

        return node

    nodes = {
        name: make_node(baseline_value, probed_value)
        for name, (baseline_value, probed_value) in paired_arrays.items()
    }
    evaluator = FakeEvaluator(**nodes)
    evaluator.channel_dtype = channel_dtype
    baseline = evaluator.evaluate_baseline(spend)
    return SpendProbe(
        evaluator=evaluator,
        baseline=baseline,
        baseline_array=spend,
        counterfactual_spend_factor=0.0,
    )


def build_spend_probe(mmm, counterfactual_spend_factor=0.0):
    """Return ``(probe, evaluator, effects)`` for *mmm*, as the module builds them.

    Reassembles the pieces :meth:`Incrementality._compute_increments` puts
    together, so a test can ask what the probe concluded without inferring it from
    the numbers that come out the other end.
    """
    incr = mmm.incrementality
    effects = resolve_channel_dependent_effects(mmm)
    evaluator = CounterfactualEvaluator(
        pymc_model=mmm.model,
        posterior=incr.idata.posterior.dataset,
        response_vars=[
            CHANNEL_CONTRIBUTION,
            *(effect.contribution_var for effect in effects),
        ],
        frozen_deterministics=mmm.frozen_deterministics,
        dates=incr.data.dates,
    )
    baseline_array = incr.data.get_channel_data().values
    probe = SpendProbe(
        evaluator=evaluator,
        baseline=evaluator.evaluate_baseline(baseline_array),
        baseline_array=baseline_array,
        counterfactual_spend_factor=counterfactual_spend_factor,
    )
    return probe, evaluator, effects


def measure_spend_reach(mmm, counterfactual_spend_factor=0.0):
    """Return the :class:`SpendReach` the module's probe arrives at for *mmm*."""
    probe, _, effects = build_spend_probe(mmm, counterfactual_spend_factor)
    return probe.measure(
        effects=effects,
        l_max=mmm.adstock.l_max,
        trailing_lags=kernel_trailing_lags(mmm.adstock.l_max, mmm.adstock.mode),
    )


def measures_channel_mixing(mmm, counterfactual_spend_factor=0.0):
    """Whether the probe finds one channel's spend moving another's contribution."""
    probe, evaluator, _ = build_spend_probe(mmm, counterfactual_spend_factor)
    return probe.mixes_channels(non_date_dims=evaluator.non_date_dims)


def measure_reach(mmm, counterfactual_spend_factor=0.0):
    """Return the per-node :class:`TemporalReach` the probe measured for *mmm*."""
    return measure_spend_reach(mmm, counterfactual_spend_factor).measured


def effective_l_max(mmm):
    """Evaluation-window half-length the module will use for *mmm*.

    The oracle the incrementality tests compare against sums over the same
    window, so it has to agree with the module about the length.  Derived rather
    than hard-coded because the fixtures differ in both the model's own
    ``l_max`` and the mediator's, and a literal here would be a literal repeated
    eleven times; the two headline fixtures pin the value itself in
    ``test_the_window_length_is_a_known_number``.

    Cached on the model instance, because deriving it compiles a fresh evaluator
    and runs a full probe -- and most tests ask twice, once for the oracle's
    window and once inside the module call under test.
    """
    cached = getattr(mmm, "_tests_effective_l_max", None)
    if cached is None:
        cached = measure_spend_reach(mmm).effective_l_max
        mmm._tests_effective_l_max = cached
    return cached


class TestResolveChannelDependentEffects:
    """What ``resolve_channel_dependent_effects`` does with an unusual effect.

    ``AttributeError`` is overloaded: Python raises it both when an attribute is
    genuinely absent (the documented duck-typing escape hatch) and when a
    property that *is* present fails while computing its value.  The two must
    be told apart, because collapsing them means a bug inside
    ``contribution_var_name`` gets reclassified as "this effect has none" and
    silently dropped instead of surfacing as the programming error it is.
    """

    def test_attribute_error_inside_the_property_propagates(self, simple_fitted_mmm):
        """A property that raises ``AttributeError`` internally must not be caught.

        On the pre-fix code the broad ``except (AttributeError, ...)`` swallows
        this exactly like a genuinely missing attribute, and the effect is
        silently skipped instead of the bug surfacing.
        """

        class BuggyContributionVarNameEffect:
            """An effect whose property touches a misspelled instance attribute."""

            @property
            def contribution_var_name(self) -> str:
                """Read a name that was never set, raising ``AttributeError``."""
                return self._typo_never_set

        mmm = simple_fitted_mmm
        mmm.mu_effects = [*mmm.mu_effects, BuggyContributionVarNameEffect()]

        with pytest.raises(AttributeError):
            resolve_channel_dependent_effects(mmm)

    def test_a_duck_typed_instance_attribute_is_resolved(self, simple_fitted_mmm):
        """An instance-level ``contribution_var_name`` is not mistaken for absent.

        Duck-typed effects that set ``contribution_var_name`` on the instance
        rather than as a class-level property are a documented pattern; the fix
        must keep resolving them rather than special-casing them away as
        "class has no such attribute".
        """

        class DuckTypedInstanceAttributeEffect:
            """An effect that sets ``contribution_var_name`` in ``__init__``."""

            def __init__(self, contribution_var_name: str) -> None:
                self.contribution_var_name = contribution_var_name

            def incrementality_spec(self):
                """Opt in and declare nothing: the reach is measured."""
                return IncrementalitySpec()

        # A real, already-registered, channel-dependent deterministic (created
        # by ``mock_fit``'s ``add_original_scale_contribution_variable`` call)
        # with no declared dims, so it is trivially within the allowed dims of
        # any model regardless of how many extra dims that model carries.
        contribution_var = "total_media_contribution_original_scale"
        mmm = simple_fitted_mmm
        mmm.mu_effects = [
            *mmm.mu_effects,
            DuckTypedInstanceAttributeEffect(contribution_var),
        ]

        resolved = resolve_channel_dependent_effects(mmm)

        assert any(effect.contribution_var == contribution_var for effect in resolved)


def build_with_effect(data, effect):
    """An identity-link MMM on the funnel frame carrying *effect*, built and not fitted.

    The guard on blocked spend paths reads the graph alone, so there is no
    posterior to make up.
    """
    mmm = MMM(
        channel_columns=["channel_1", "channel_2"],
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
    )
    mmm.add_mu_effect(effect)
    mmm.build_model(data["X_df"], data["y_series"])
    return mmm


class TestRefuseBlockedSpendPaths:
    """What a posterior-conditioned evaluation holds fixed on a path from spend.

    A random variable keeps its draws and a frozen deterministic its posterior
    values whatever spend is, so a path from ``channel_data`` to the linear
    predictor through one of them is cut.  The evaluations cannot show it: the
    predictor and the accounted nodes fail to move through it together.  The
    refusal is therefore read off the graph, and names the variable.

    The four ways of writing a latent mediator are tested through the public
    methods in ``test_incrementality.py``.  The shapes here are the other things
    the posterior holds fixed.
    """

    @pytest.mark.parametrize(
        "effect, held",
        [
            pytest.param(
                ObservedDemandEffect(prefix="measured"),
                "measured_demand",
                id="an observed variable",
            ),
            pytest.param(
                RandomContributionEffect(prefix="noisy"),
                "noisy_effect_contribution",
                id="a contribution that is a random variable",
            ),
            pytest.param(
                FrozenLevelEffect(prefix="scaled"),
                "scaled_level",
                id="a frozen deterministic",
            ),
            pytest.param(
                SpendScaledPriorEffect(prefix="empirical"),
                "empirical_beta",
                id="a prior scaled by spend",
            ),
        ],
    )
    def test_a_held_variable_on_a_spend_path_is_refused_by_name(
        self, funnel_mmm_data, effect, held
    ):
        """Each kind of held variable is refused, and the refusal says which one.

        The last case is not a structural equation: ``beta`` is a parameter, and
        today's number for that model is right.  The graph cannot tell it from a
        latent mediator, so it is refused with the others.
        """
        mmm = build_with_effect(funnel_mmm_data, effect)

        with pytest.raises(NotImplementedError, match=held):
            refuse_blocked_spend_paths(mmm, resolve_channel_dependent_effects(mmm))

    def test_the_refusal_warns_that_a_potential_does_not_fix_the_path(
        self, funnel_mmm_data
    ):
        """Moving the tie into a Potential silences the refusal, not the gap."""
        mmm = build_with_effect(funnel_mmm_data, ObservedDemandEffect(prefix="m"))

        with pytest.raises(NotImplementedError) as excinfo:
            refuse_blocked_spend_paths(mmm, resolve_channel_dependent_effects(mmm))
        assert "pm.Potential removes this error but not the problem" in str(
            excinfo.value
        )

    def test_a_likelihood_that_reads_spend_and_feeds_nothing_is_not_on_a_path(self):
        """A calibration likelihood is downstream of spend, and no path runs through it.

        ``roas_calibration`` is the one random variable besides the target that
        the library itself puts downstream of ``channel_data``.  It is a leaf,
        as the likelihood on a mediator's indicator is, so the model is answered.
        """
        rng = np.random.default_rng(3128)
        dates = pd.date_range("2025-01-05", periods=12, freq="W")
        X = pd.concat(
            [
                pd.DataFrame(
                    {
                        "date": dates,
                        "geo": geo,
                        "C1": rng.uniform(50, 150, len(dates)),
                        "C2": rng.uniform(20, 80, len(dates)),
                    }
                )
                for geo in ("a", "b")
            ],
            ignore_index=True,
        )
        mmm = MMM(
            date_column="date",
            channel_columns=["C1", "C2"],
            dims=("geo",),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            link="log",
        )
        mmm.build_model(X, pd.Series(rng.uniform(500, 900, len(X)), name="y"))
        mmm.add_cost_per_target_calibration(
            data=X,
            calibration_data=pd.DataFrame(
                {"channel": ["C1"], "geo": ["a"], "roas": [2.0], "sigma": [0.5]}
            ),
            name_prefix="roas_calibration",
            target_column="roas",
            target_per_cost=True,
        )
        model = mmm.model
        calibration = model["roas_calibration"]
        assert model["channel_data"] in set(ancestors([calibration]))

        assert refuse_blocked_spend_paths(mmm, effects=()) is None

    def test_a_variable_tied_to_spend_only_by_a_potential_is_not_refused(
        self, funnel_mmm_data
    ):
        """A Potential reads spend, but makes nothing downstream of it.

        ``demand`` is upstream of the predictor and the Potential reads both it
        and spend, yet ``demand`` is not a function of spend.  It keeps its draws
        in the counterfactual, as the ``incrementality_spec`` docstring says.
        """
        mmm = build_with_effect(
            funnel_mmm_data, PotentialTiedDemandEffect(prefix="tied")
        )
        model = mmm.model
        tie_reads = set(ancestors([model["tied_tie"]]))
        assert {model["channel_data"], model["tied_demand"]} <= tie_reads
        assert model["channel_data"] not in set(ancestors([model["tied_demand"]]))

        assert (
            refuse_blocked_spend_paths(mmm, resolve_channel_dependent_effects(mmm))
            is None
        )

    def test_a_roas_prior_written_as_a_potential_is_not_refused(self, funnel_mmm_data):
        """A soft calibration prior on the saturation parameters is not a spend path.

        The Potential reads the contribution and spend, and so the saturation
        parameters, which keep their draws as their author means them to.
        """
        mmm = MMM(
            channel_columns=["channel_1", "channel_2"],
            date_column="date",
            target_column="y",
            adstock=GeometricAdstock(l_max=3),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(funnel_mmm_data["X_df"], funnel_mmm_data["y_series"])
        model = mmm.model
        with model:
            roas = (
                model["channel_contribution"].values.sum()
                / model["channel_data"].values.sum()
            )
            pm.Potential("roas_prior", pm.logp(pm.Normal.dist(2.0, 0.5), roas))
        assert model["saturation_beta"] in set(ancestors([model["roas_prior"]]))

        assert refuse_blocked_spend_paths(mmm, effects=()) is None


class TestSpendProbe:
    """What the probe establishes, and what happens when it cannot.

    Two facts about the fitted graph are read off one single-date perturbation:
    how far in time it moves each evaluated node, and whether those nodes account
    for the whole move in the linear predictor.  Both are only as good as the date
    the probe picks, so the choice is tested here directly rather than inferred
    from the numbers a fitted model happens to produce.
    """

    n_dates = 24
    l_max = 3
    dark = 9
    """Dates before this carry no spend in the flighted-spend cases below."""

    @staticmethod
    def _spend(n_dates=24, n_channels=2, dark=0, spike=None):
        """Flat spend, less a dark run at the front and plus one spike."""
        spend = np.full((n_dates, n_channels), 2.0)
        spend[:dark] = 0.0
        if spike is not None:
            spend[spike] = 10.0
        return spend

    def _probe(self, spend, **nodes):
        """A probe over analytic nodes, built the way the module builds one."""
        evaluator = FakeEvaluator(**nodes)
        return SpendProbe(
            evaluator=evaluator,
            baseline=evaluator.evaluate_baseline(spend),
            baseline_array=spend,
            counterfactual_spend_factor=0.0,
        )

    # ---------- reach ----------

    @pytest.mark.parametrize(
        "length, max_lag, effective_l_max",
        [
            # A plain kernel: lags 0..l_max-1, in a window one date longer.
            (3, 2, 3),
            # A kernel whose last weights fall below the probe's tolerance still
            # counts at its full length, so the horizon does not depend on draws.
            (2, 2, 3),
            # A tail ending exactly at lag l_max fits the same window, but its
            # last lag is l_max, not l_max - 1.
            (4, 3, 3),
            # A tail past l_max sizes the window to exactly its last lag.
            (6, 5, 5),
        ],
    )
    def test_the_longest_lag_is_measured_not_derived_from_the_window(
        self, length, max_lag, effective_l_max
    ):
        """``max_lag`` is the last lag that moved, not ``effective_l_max - 1``.

        The two differ by one for a plain adstock and agree for a tail past
        ``l_max``, so neither can be computed from the other.  The kernel's own
        length is the floor.
        """
        probe = self._probe(
            self._spend(), **{CHANNEL_CONTRIBUTION: causal_filter(length)}
        )

        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert reach.max_lag == max_lag
        assert reach.effective_l_max == effective_l_max

    @pytest.mark.parametrize("trailing_lags", [0, 1], ids=["Before", "Overlap"])
    def test_the_longest_lag_is_floored_at_the_given_trailing_lags(self, trailing_lags):
        """The floor under ``max_lag`` is the one passed in, not ``l_max - 1``.

        A node that moves only its own date is what a ``Before`` kernel looks
        like when the probe cannot see its leading weights.  A floor fixed at
        ``l_max - 1`` (2 here) would report carryover that does not exist, so
        the horizon is the trailing lags the caller passes: ``0`` for
        ``Before`` and ``3 // 2 = 1`` for ``Overlap``.  A floor at ``l_max - 1``
        and a reach past the floor are covered above.
        """
        probe = self._probe(self._spend(), **{CHANNEL_CONTRIBUTION: causal_filter(1)})

        reach = probe.measure(effects=(), l_max=self.l_max, trailing_lags=trailing_lags)

        assert not reach.requires_full_axis
        assert reach.max_lag == trailing_lags

    def test_a_wider_declaration_widens_the_window_not_the_longest_lag(self):
        """A declaration the probe could not confirm sizes the window only.

        The documented recipe declares the mediator's own ``l_max``, which
        overstates a chained reach, so counting it as carryover would flag fully
        observed cohorts as truncated.
        """
        effect = ChannelDependentEffect(
            contribution_var="mediator",
            label="Mediator",
            declared_carryover_lags=4,
            declared_evaluation_mode="auto",
        )
        probe = self._probe(
            self._spend(),
            **{
                CHANNEL_CONTRIBUTION: causal_filter(self.l_max),
                "mediator": causal_filter(2),
            },
        )

        reach = probe.measure(
            effects=(effect,), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert not reach.requires_full_axis
        assert reach.effective_l_max == self.l_max + 4
        assert reach.max_lag == self.l_max - 1

    def test_a_reduction_over_date_cannot_be_windowed(self):
        """A direct path that is not causal in ``date`` selects the full axis.

        No ``mu_effect`` is involved: a custom adstock or saturation that
        normalises over the date axis puts a reduction inside
        ``channel_contribution`` itself.  Measuring only the effects would leave
        such a model windowed silently wrong -- the window's mean standing in for
        the series' mean -- which is a different function, not a truncation.
        """
        probe = self._probe(self._spend(), **{CHANNEL_CONTRIBUTION: date_normalized})

        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert reach.measured[CHANNEL_CONTRIBUTION].requires_full_axis
        assert reach.requires_full_axis
        # No window bounds the reach, so there is no longest lag either.
        assert reach.max_lag is None

    def test_a_full_axis_reach_still_carries_the_lags_it_demonstrated(self):
        """A tail that runs off the axis is unbounded, not unmeasured.

        The probe cannot say how long such a tail is, but it can say it had not
        ended by the last fitted date, which is a lower bound on the lags: from
        an impulse at ``probe_index`` the node was still moving at
        ``n_dates - 1``.  Reporting zero there would throw that away, and with it
        the only thing that lets a false declaration be caught for a full-axis
        node.
        """
        # A filter spanning the whole axis: from a probe near the front it
        # reaches past the last date, so the reach cannot be bounded.
        probe = self._probe(
            self._spend(n_dates=self.n_dates),
            **{CHANNEL_CONTRIBUTION: causal_filter(self.n_dates)},
        )
        assert probe.probe_indices == [1]

        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )
        measured = reach.measured[CHANNEL_CONTRIBUTION]

        assert measured.requires_full_axis
        # Moving from date 1 to date 23 is 22 lags, of which l_max is covered.
        assert measured.additional_carryover_lags == (
            self.n_dates - 1 - probe.probe_indices[0] - self.l_max
        )
        assert measured.additional_carryover_lags == 19

    @pytest.mark.parametrize("mode", ["auto", "full"])
    def test_a_declaration_under_a_full_axis_measurement_is_refused(self, mode):
        """A declaration the probe contradicted is refused on the full axis too.

        The reach here is unbounded, so the evaluation will run to the axis end
        and no window will cut anything.  The declaration is still false, and an
        author who believes the effect settles after two periods may well have
        built it around that, so it is refused rather than silently widened.

        The message has to say *that*, though.  Repeating the windowed case's
        "the increment would be understated" would send the reader looking for a
        truncation that is not happening.  Neither evaluation mode changes the
        answer: the measurement is what the declaration is judged against.
        """
        effect = ChannelDependentEffect(
            contribution_var="mediator",
            label="Mediator",
            declared_carryover_lags=2,
            declared_evaluation_mode=mode,
        )
        probe = self._probe(
            self._spend(n_dates=self.n_dates),
            **{
                CHANNEL_CONTRIBUTION: causal_filter(self.l_max),
                "mediator": single_channel_filter(self.n_dates, channel=0),
            },
        )
        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert reach.effective_l_max == self.l_max

        with pytest.raises(ValueError, match="at least 19 periods further") as excinfo:
            probe.measure(
                effects=(effect,), l_max=self.l_max, trailing_lags=self.l_max - 1
            )

        message = str(excinfo.value)
        assert "nothing is cut" in message
        assert "declared window" not in message

    def test_the_probe_avoids_a_date_that_carries_no_spend(self):
        """With a dark run at the front, the probe lands past it and still measures.

        Scaling an all-zero row by anything leaves it alone, so a probe placed by
        position measures nothing and reports a bounded reach it never observed.
        """
        spend = self._spend(dark=self.dark, spike=self.dark)
        probe = self._probe(
            spend, **{CHANNEL_CONTRIBUTION: causal_filter(self.l_max + 3)}
        )

        # The date a fixed positional heuristic picks is inside the dark run.
        assert not spend[len(spend) // 4].any()
        # Every channel spends past the dark run, so one probe covers them all.
        assert len(probe.probe_indices) == 1
        assert spend[probe.probe_indices[0]].all()
        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )
        assert reach.effective_l_max == self.l_max + 2

    def test_the_probe_avoids_the_last_date_too(self):
        """Flighted spend peaking on the final date must not park the probe there.

        An impulse at the last date has nowhere later to move, so
        :meth:`_reach_of` reads ``last_moved == n_dates - 1`` and reports every
        node full-axis regardless of its true reach.  A dark head followed by
        spend that only grows produces exactly this: the argmax fallback used
        to land on the last date because nothing excluded it, the same way the
        unexcluded first date used to swallow a reduction over ``date``.
        """
        spend = np.zeros((self.n_dates, 1))
        spend[self.dark :, 0] = np.arange(1, self.n_dates - self.dark + 1, dtype=float)
        assert spend[-1, 0] == spend.max()  # spend peaks on the final date

        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: causal_filter(1)})

        assert probe.probe_indices != []
        assert probe.probe_indices[0] != self.n_dates - 1
        reach = probe.measure(effects=(), l_max=0, trailing_lags=0)
        assert not reach.requires_full_axis

    def test_perturbing_a_dark_date_moves_nothing_at_all(self):
        """The failure mode the choice of date exists to avoid, stated directly.

        Without this, the previous test could pass for the wrong reason -- a probe
        anywhere in the dark run happening to work.  It does not: every node comes
        back bit-identical, so the reach measurement sees a node spend does not
        move and the completeness check compares zero against zero.
        """
        spend = self._spend(dark=self.dark, spike=self.dark)
        evaluator = FakeEvaluator(
            **{CHANNEL_CONTRIBUTION: causal_filter(self.l_max + 3)}
        )

        probed = evaluator.evaluate_baseline(
            SpendProbe._perturb(
                baseline_array=spend,
                probe_index=len(spend) // 4,
                counterfactual_spend_factor=0.0,
                dtype="float64",
            )
        )

        np.testing.assert_array_equal(
            probed[CHANNEL_CONTRIBUTION],
            evaluator.evaluate_baseline(spend)[CHANNEL_CONTRIBUTION],
        )

    @pytest.mark.parametrize("spend_on_first_date", [False, True])
    def test_no_interior_spend_falls_back_to_the_full_axis(self, spend_on_first_date):
        """Spend nowhere, or only on the first date, leaves nothing to probe.

        The first date is excluded deliberately: an impulse there has no earlier
        date to move, so a reduction over ``date`` could not be told apart from a
        causal filter.  With nothing measured, the window falls back to the only
        mode that is correct without a measurement, and says so.
        """
        spend = self._spend(dark=self.n_dates)
        if spend_on_first_date:
            spend[0] = 2.0
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: causal_filter(2)})

        assert probe.probe_indices == []
        with pytest.warns(UserWarning, match="could not be measured"):
            reach = probe.measure(
                effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
            )

        assert reach.requires_full_axis
        assert reach.effective_l_max == self.l_max
        assert reach.measured == {}

    def test_an_unprobeable_axis_also_skips_the_completeness_check(self):
        """With no probe, the completeness guard has nothing to compare -- and says so.

        The predictor here moves twice as much as the accounted nodes, which a
        probe would refuse loudly.  With nothing probeable both guards are
        disarmed at once, so the fallback warning has to admit the second one
        too rather than presenting full-axis evaluation as the whole cost.
        """
        spend = self._spend(dark=self.n_dates)
        node = causal_filter(2)
        probe = self._probe(
            spend,
            **{
                CHANNEL_CONTRIBUTION: node,
                LINEAR_PREDICTOR: lambda s: 2 * node(s).sum(axis=-1),
            },
        )

        assert probe.probe_indices == []
        # The misattribution goes unnoticed: nothing was probed, so nothing is
        # compared.  This is the disarmed state the warning below has to name.
        probe.assert_increment_is_complete(
            effects=(),
            non_date_dims={CHANNEL_CONTRIBUTION: ("channel",), LINEAR_PREDICTOR: ()},
        )

        with pytest.warns(UserWarning, match="completeness .* goes unverified"):
            probe.measure(effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1)

    def test_a_mediator_reading_a_dark_channel_gets_its_own_probe(self):
        """Channels with no common spend date are probed one by one.

        The probe date used to be chosen by *total* spend, so a mediator reading
        only a channel that is dark at that date came back bit-identical: reach
        ``none()``, window sized from the model's own adstock, mediated tail cut
        off, increment silently understated.  With disjoint spend supports there
        is no single date that moves every channel, so every spending channel has
        to get a probe of its own.
        """
        spend = np.zeros((self.n_dates, 2))
        spend[1:3, 0] = 5.0  # channel 0: the head, where one probe would land
        spend[12, 1] = 2.0  # channel 1: dark until far past the head
        effect = ChannelDependentEffect(
            contribution_var="mediator",
            label="Mediator",
            declared_carryover_lags=None,
            declared_evaluation_mode="auto",
        )
        probe = self._probe(
            spend,
            **{
                CHANNEL_CONTRIBUTION: causal_filter(self.l_max),
                "mediator": single_channel_filter(self.l_max + 3, channel=1),
            },
        )

        # One probe per channel, each at a date its channel spends.
        assert len(probe.probe_indices) == 2
        assert spend[probe.probe_indices].any(axis=0).all()

        reach = probe.measure(
            effects=(effect,), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert reach.measured["mediator"] != TemporalReach.none()
        assert not reach.requires_full_axis
        # Reaching l_max + 3 dates is l_max + 2 lags, of which l_max is covered.
        assert reach.effective_l_max == self.l_max + 2

    def test_one_date_every_channel_spends_keeps_the_probe_single(self):
        """A covering date is preferred: one probe moves every possible subset.

        Both channels are dark over the head, so a covering probe exists only
        further along the axis -- and one evaluation is all the measurement then
        costs, exactly as before.
        """
        spend = self._spend(dark=self.dark)
        spend[: self.dark + 2, 0] = 0.0  # channel 0 stays dark a little longer

        indices = SpendProbe._select_probe_indices(spend)

        assert len(indices) == 1
        assert spend[indices[0]].all()

    def test_a_covering_peak_at_the_end_of_the_axis_is_not_the_probe(self):
        """Among late covering dates, the probe leaves room for the tail.

        A channel that runs in flights is dark over the head, so the covering
        probe comes from further along the axis.  Picking the largest covering
        week there used to land on a peak right before the axis end, whose tail
        the axis cannot show, and the measurement then demanded full-axis
        evaluation for a plain causal filter.
        """
        spend = self._spend(dark=self.dark)
        spend[-2] = 50.0  # the largest covering week is the last interior date
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: causal_filter(self.l_max)})

        assert probe.probe_indices[0] < self.n_dates - 1 - self.l_max

        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        assert not reach.requires_full_axis
        assert reach.effective_l_max == self.l_max

    @pytest.mark.parametrize(
        "n_dates, flight",
        [
            pytest.param(
                104,
                lambda week: np.where(week >= 20, 0.5 + week / 100, 0.0),
                id="dark-head-then-ramp",
            ),
            pytest.param(52, lambda week: ramp(week, 40, 50), id="q4-ramp"),
            pytest.param(
                52,
                lambda week: np.where(
                    (week >= 40) & (week <= 50), 6.0 - np.abs(week - 45.0), 0.0
                ),
                id="q4-mid-flight-peak",
            ),
            pytest.param(
                104,
                lambda week: 0.1 * (week == 50) + ramp(week, 95, 102),
                id="small-early-date-and-late-ramp",
            ),
            pytest.param(
                104,
                lambda week: sum(
                    scale * ramp(week, first, first + 9)
                    for scale, first in enumerate((20, 45, 70, 92), start=1)
                ),
                id="four-ramping-flights-biggest-last",
            ),
            pytest.param(
                104, lambda week: ramp(week, 90, 102), id="late-ramp-in-last-13-dates"
            ),
        ],
    )
    def test_a_late_flight_is_probed_where_its_tail_fits(self, n_dates, flight):
        """A channel that only spends late in the axis still gets a bounded reach.

        With a dark head the probe comes from further along the axis, and a
        flight that ramps up puts its largest spend close to the axis end.  The
        probe has to land on a date that leaves room for the tail whenever some
        spending date does, which every shape here has.
        """
        l_max = 8
        week = np.arange(n_dates)
        # (date, channel): the flighted channel next to an always-on one, so a
        # covering date exists wherever the flight spends.
        spend = np.column_stack([flight(week), np.ones(n_dates)])
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: causal_filter(l_max)})

        assert len(probe.probe_indices) == 1
        # The filter moves l_max dates from the probe on, and the last of them
        # has to come before the last date of the axis.
        assert probe.probe_indices[0] + l_max - 1 < n_dates - 1

        reach = probe.measure(effects=(), l_max=l_max, trailing_lags=l_max - 1)

        assert not reach.requires_full_axis
        assert reach.effective_l_max == l_max

    def test_an_all_zero_channel_does_not_force_extra_probes(self):
        """A channel that never spends cannot be moved, so it needs no probe."""
        spend = self._spend()
        spend[:, 1] = 0.0

        assert len(SpendProbe._select_probe_indices(spend)) == 1

    def test_a_channel_spending_only_on_the_first_date_disables_the_probe(self):
        """A channel no interior impulse can reach leaves the window untrusted.

        The counterfactual will move that channel's first-date spend, but no
        probe can, so nothing measured on the other channels vouches for it.
        """
        spend = self._spend()
        spend[:, 1] = 0.0
        spend[0, 1] = 2.0
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: causal_filter(2)})

        assert probe.probe_indices == []
        with pytest.warns(UserWarning, match="could not be measured"):
            reach = probe.measure(
                effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
            )
        assert reach.requires_full_axis

    def test_a_channel_spending_only_on_the_last_date_disables_the_probe(self):
        """The last-date counterpart of the first-date-only case.

        Spend sitting only at the very last date is exactly as unreachable by an
        interior impulse as spend sitting only at the very first, so it has to
        trip the same guard.
        """
        spend = self._spend()
        spend[:, 1] = 0.0
        spend[-1, 1] = 2.0

        assert SpendProbe._select_probe_indices(spend) == []

    def test_a_channel_spending_only_at_the_first_and_last_dates_disables_the_probe(
        self,
    ):
        """A channel reachable only at the axis ends is unprobeable either way.

        No interior impulse can move spend that sits only at the first or last
        date, so nothing measured on the other channels can vouch for this one
        either; the honest fallback has to fire.
        """
        spend = self._spend()
        spend[:, 1] = 0.0
        spend[0, 1] = 2.0
        spend[-1, 1] = 2.0

        assert SpendProbe._select_probe_indices(spend) == []

    # ---------- channel mixing ----------

    channel_dims = {CHANNEL_CONTRIBUTION: ("channel",)}
    """Dimensions a ``channel_contribution``-shaped analytic node carries."""

    def test_a_separable_transform_reports_no_mixing(self):
        """Columns that depend on their own channel alone cost nothing extra.

        The overwhelmingly common case, and the one the whole separable readout
        is built on.  A false positive here would multiply every plain MMM's
        counterfactual bill by the number of channels.
        """
        probe = self._probe(self._spend(), **{CHANNEL_CONTRIBUTION: separable_columns})

        assert not probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_a_shared_denominator_is_detected_as_mixing(self):
        """One channel's spend moving another channel's column is measured.

        Nothing else in the module can see this: the reach probe collapses the
        channel dimension before comparing, and the completeness identity sums
        over channels, so the cross-column movement cancels inside it.
        """
        probe = self._probe(
            self._spend(), **{CHANNEL_CONTRIBUTION: shared_denominator_columns}
        )

        assert probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_asymmetric_mixing_is_detected_from_the_channel_that_shows_it(self):
        """One probe per channel, because mixing need not run both ways.

        Channel 0 leaks into channel 1's column and not the other way round, so a
        single probe on channel 1 would come back clean and the model would be
        declared separable on the strength of the one direction that is.
        """
        probe = self._probe(
            self._spend(), **{CHANNEL_CONTRIBUTION: leaks_into_the_next_channel}
        )

        assert probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_a_late_flight_s_mixing_probe_keeps_its_largest_spend(self):
        """A mixing probe needs no room for a tail, so it keeps the largest spend.

        The reach rule puts a late flight's probe at the front of the flight,
        which for channel 0 here is week 40.  The other channel is dark at that
        week, so a mixing probe there would see the shared denominator move no
        column but its own, and would read a mixing transform as separable.
        """
        week = np.arange(52)
        # (date, channel): a ramp over weeks 40 to 50, and a channel that
        # spends at week 2 and over the last weeks of that ramp.
        other = np.where((week == 2) | ((week >= 45) & (week <= 50)), 1.0, 0.0)
        spend = np.column_stack([ramp(week, 40, 50), other])
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: shared_denominator_columns})

        assert SpendProbe._select_channel_probe_indices(spend) == {0: 50, 1: 2}
        assert probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_an_unprobeable_channel_is_treated_as_mixing(self):
        """No measurement means the conservative answer, not the cheap one.

        A channel whose only spend sits at an axis end cannot be given an
        interior impulse, so nothing establishes that it leaves the other
        columns alone.  Per-channel scenarios are then correct at worst wasteful;
        assuming separability is wrong at worst silent.
        """
        spend = self._spend()
        spend[:, 1] = 0.0
        spend[0, 1] = 2.0
        probe = self._probe(spend, **{CHANNEL_CONTRIBUTION: separable_columns})

        assert probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_a_single_channel_model_cannot_mix(self):
        """With one channel there is no other column for spend to reach into."""
        probe = self._probe(
            self._spend(n_channels=1),
            **{CHANNEL_CONTRIBUTION: shared_denominator_columns},
        )

        assert not probe.mixes_channels(non_date_dims=self.channel_dims)

    def test_the_widest_reach_wins_on_both_counts(self):
        """Combining per-node reaches takes the longest tail and any full axis.

        Per node rather than aggregated, because a declaration is judged against
        its own node's measurement -- a slow mediator beside a fast one must not
        make the fast one's honest declaration look like an under-declaration.
        """
        combined = TemporalReach.widest(
            [
                TemporalReach(
                    additional_carryover_lags=2, requires_full_axis=False, max_lag=5
                ),
                TemporalReach.full_axis(max_lag=1),
            ]
        )

        assert combined.additional_carryover_lags == 2
        assert combined.requires_full_axis
        assert combined.max_lag == 5
        assert TemporalReach.widest([]) == TemporalReach.none()

    @pytest.mark.parametrize(
        "requires_full_axis, max_lag, valid",
        [
            (False, 3, True),
            (True, None, True),
            # A window without a horizon would read as nothing past the axis.
            (False, None, False),
            (True, 3, False),
        ],
    )
    def test_a_reach_has_a_horizon_exactly_when_windowed(
        self, requires_full_axis, max_lag, valid
    ):
        """``max_lag`` is ``None`` for full-axis evaluation and for nothing else."""
        kwargs = {
            "effective_l_max": 4,
            "requires_full_axis": requires_full_axis,
            "max_lag": max_lag,
        }
        if valid:
            assert SpendReach(**kwargs).max_lag == max_lag
        else:
            with pytest.raises(ValueError, match="max_lag must be None exactly"):
                SpendReach(**kwargs)

    def test_the_predictor_is_recoverable_under_an_identity_link(
        self, simple_fitted_mmm
    ):
        """An identity-link MMM registers its linear predictor.

        ``mmm.py`` wraps it in a ``Deterministic`` under both links, so it is
        in ``named_vars`` and the lookup settles it without a graph search.
        The search remains for models fitted before that was true.
        """
        assert LINEAR_PREDICTOR in simple_fitted_mmm.model.named_vars

        node = linear_predictor(simple_fitted_mmm)

        assert node is not None
        assert node.name == LINEAR_PREDICTOR

    def test_a_second_node_named_mu_is_shadowed_by_the_registered_one(
        self, simple_fitted_mmm, shadow_named_node
    ):
        """A second node named ``mu`` is no longer consulted.

        Recovering the predictor by name was only sound while the name picked
        out one node, and a custom effect whose intermediate happened to be
        named ``mu`` broke that.  Registering ``mu`` moves the resolution into
        ``named_vars``, where PyMC enforces a unique name, so the shadow is
        never reached and the model's own node wins.
        """
        shadow_named_node(simple_fitted_mmm, LINEAR_PREDICTOR)

        node = linear_predictor(simple_fitted_mmm)

        assert node is simple_fitted_mmm.model[LINEAR_PREDICTOR]

    def test_an_unregistered_ambiguous_predictor_is_still_refused(
        self, simple_fitted_mmm, shadow_named_node
    ):
        """The graph search kept for legacy models keeps its ambiguity guard.

        A model fitted before ``mu`` was registered under the identity link has
        no ``named_vars`` entry to settle the name, so ``linear_predictor``
        falls back to scanning the graph.  Dropping the entry reproduces that
        model.  With a shadow in place the name no longer picks out one node,
        and guessing is worse than stopping.
        """
        model = simple_fitted_mmm.model
        registered = model.named_vars.pop(LINEAR_PREDICTOR)
        shadow_named_node(simple_fitted_mmm, LINEAR_PREDICTOR)
        try:
            with pytest.raises(ValueError, match="distinct nodes named 'mu'"):
                linear_predictor(simple_fitted_mmm)
        finally:
            model.named_vars[LINEAR_PREDICTOR] = registered

    def test_declared_carryover_survives_an_unprobeable_axis(self):
        """With nothing to probe, a declaration is all there is to go on.

        ``requires_full_axis`` widens the *window*, but the carry-out that enters
        each period's sum is sized by ``effective_l_max``, so falling back to the
        model's own ``l_max`` would silently shorten the sum by the declared
        mediated tail -- a narrower failure than the one the fallback exists to
        avoid, but the same kind.  Nothing was measured, so nothing can contradict
        the declaration and it is taken at face value.
        """
        probe = self._probe(
            self._spend(dark=self.n_dates),
            **{CHANNEL_CONTRIBUTION: causal_filter(2), "mediator": causal_filter(2)},
        )
        effect = ChannelDependentEffect(
            contribution_var="mediator",
            label="Mediator",
            declared_carryover_lags=4,
            declared_evaluation_mode="auto",
        )

        with pytest.warns(UserWarning, match="could not be measured"):
            reach = probe.measure(
                effects=(effect,), l_max=self.l_max, trailing_lags=self.l_max - 1
            )

        assert reach.requires_full_axis
        assert reach.effective_l_max == self.l_max + 4
        assert reach.max_lag is None

    def test_a_plain_mmm_has_its_direct_path_measured(self, simple_fitted_mmm):
        """The probe runs on a model with no ``mu_effects`` in sight.

        Which is the point: the hazards above need no effect to exist, and gating
        the probe on ``mu_effects`` would leave every plain MMM unmeasured.  For an
        ordinary adstock the answer is that nothing changes.
        """
        reach = measure_spend_reach(simple_fitted_mmm)

        assert set(reach.measured) == {CHANNEL_CONTRIBUTION}
        assert not reach.requires_full_axis
        assert reach.effective_l_max == simple_fitted_mmm.adstock.l_max
        assert reach.max_lag == simple_fitted_mmm.adstock.l_max - 1

    # ---------- non-finite predictions ----------

    def test_a_non_finite_probed_node_fails_construction_loudly(self):
        """A NaN produced only under the perturbation is caught at construction.

        ``spend / spend`` is finite everywhere on the baseline, which spends a
        flat amount at every date, but the probe zeroes one date's spend to
        perturb it -- so that date's evaluation divides zero by zero, the
        shape of a real custom-transform bug.  Before this check, that NaN
        reached :meth:`SpendProbe.measure`, where it poisoned ``largest`` in
        ``_reach_of`` and made every date compare as unmoved, so
        ``np.flatnonzero(moved)[-1]`` raised a bare ``IndexError`` instead of
        naming the actual problem.
        """
        spend = self._spend()

        def divide_by_self(spend: np.ndarray) -> np.ndarray:
            column = spend[:, 0]
            return (column / column)[np.newaxis]

        with pytest.raises(ValueError, match=CHANNEL_CONTRIBUTION) as excinfo:
            self._probe(spend, **{CHANNEL_CONTRIBUTION: divide_by_self})

        assert "non-finite" in str(excinfo.value)

    def test_a_non_finite_baseline_only_fails_construction_loudly(self):
        """A NaN present only in the baseline's linear-predictor entry is also caught.

        The baseline dict, including the linear predictor entry, is never run
        back through the reach measurement, so a NaN sitting there is only
        ever read by :meth:`SpendProbe.assert_increment_is_complete`.  Before
        this check, that method would compare a finite probed predictor
        against a NaN baseline, find the accounted and expected moves do not
        match within tolerance, and raise the misleading unattributed-spend
        ``NotImplementedError`` -- blaming attribution for what is a
        numerical problem in the model's own prediction.
        """
        spend = self._spend()
        evaluator = FakeEvaluator(
            **{
                CHANNEL_CONTRIBUTION: causal_filter(self.l_max),
                LINEAR_PREDICTOR: lambda spend: causal_filter(self.l_max)(spend).sum(
                    axis=-1
                ),
            }
        )
        baseline = evaluator.evaluate_baseline(spend)
        baseline[LINEAR_PREDICTOR][0, 5] = np.nan

        with pytest.raises(ValueError, match=LINEAR_PREDICTOR) as excinfo:
            SpendProbe(
                evaluator=evaluator,
                baseline=baseline,
                baseline_array=spend,
                counterfactual_spend_factor=0.0,
            )

        assert "non-finite" in str(excinfo.value)

    # ---------- completeness ----------

    def _assert_complete(self, **nodes):
        """Run the completeness check over analytic nodes."""
        probe = self._probe(self._spend(), **nodes)
        probe.assert_increment_is_complete(
            effects=(),
            non_date_dims={CHANNEL_CONTRIBUTION: ("channel",), LINEAR_PREDICTOR: ()},
        )

    def test_a_predictor_the_accounted_nodes_reproduce_is_accepted(self):
        """The identity the whole increment rests on, satisfied."""
        node = causal_filter(self.l_max)

        self._assert_complete(
            **{
                CHANNEL_CONTRIBUTION: node,
                LINEAR_PREDICTOR: lambda spend: node(spend).sum(axis=-1),
            }
        )

    def test_a_predictor_that_moves_more_than_the_accounted_nodes_is_refused(self):
        """Spend reaching the predictor by an unattributed route is caught."""
        node = causal_filter(self.l_max)

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            self._assert_complete(
                **{
                    CHANNEL_CONTRIBUTION: node,
                    LINEAR_PREDICTOR: lambda spend: 2 * node(spend).sum(axis=-1),
                }
            )

    def test_accounted_nodes_moving_while_the_predictor_does_not_is_refused(self):
        """A predictor that stands still cannot excuse nodes that move.

        Scaling the comparison by the *predictor's* own move alone makes this pass
        vacuously: the tolerance collapses to zero and the guard returns early
        rather than comparing anything.  A frozen or misidentified predictor is
        exactly the case where that matters, since the increment would then be
        assembled from nodes nothing has vouched for.
        """
        with pytest.raises(NotImplementedError, match="Some path from spend"):
            self._assert_complete(
                **{
                    CHANNEL_CONTRIBUTION: causal_filter(self.l_max),
                    LINEAR_PREDICTOR: constant_node,
                }
            )

    def test_nothing_moving_anywhere_is_not_an_error(self):
        """Two nodes spend does not reach agree, and there is nothing to report."""
        self._assert_complete(
            **{
                CHANNEL_CONTRIBUTION: lambda spend: np.ones(
                    (1, len(spend), spend.shape[-1])
                ),
                LINEAR_PREDICTOR: constant_node,
            }
        )

    # ---------- dtype cancellation noise ----------

    def test_float32_cancellation_noise_does_not_trip_the_completeness_check(self):
        """A float32 model's own rounding must not read as unattributed spend.

        ``channel_base``/``channel_probed`` and ``predictor_base``/
        ``predictor_probed`` are built so the accounted identity -- the
        predictor's move equals the sum of the channel moves -- holds exactly
        in float64; only independently rounding each side to float32 disturbs
        it (see :func:`float32_cancellation_values`).  The resulting move is
        small (a few thousandths) while the nodes themselves are not (order
        ``1e4``), which is exactly the shape a real float32 model produces: the
        old ``atol = COMPLETENESS_TOLERANCE * scale`` floor is proportional to
        the *move*, so it cannot absorb rounding proportional to the *node*.
        Before the fix this raises the misleading unattributed-spend
        ``NotImplementedError``; after it, the check passes.
        """
        spend = self._spend()
        channel_base, channel_probed, predictor_base, predictor_probed = (
            float32_cancellation_values(len(spend))
        )
        probe = dtype_probe(
            spend=spend,
            channel_dtype="float32",
            **{
                CHANNEL_CONTRIBUTION: (
                    channel_base[np.newaxis],
                    channel_probed[np.newaxis],
                ),
                LINEAR_PREDICTOR: (
                    predictor_base[np.newaxis],
                    predictor_probed[np.newaxis],
                ),
            },
        )

        probe.assert_increment_is_complete(
            effects=(),
            non_date_dims={CHANNEL_CONTRIBUTION: ("channel",), LINEAR_PREDICTOR: ()},
        )

    def test_a_genuinely_broken_float32_attribution_is_still_refused(self):
        """The loosened tolerance does not stop catching a real unaccounted path.

        Mirrors the case above at the same node magnitude (``1e4``) and dtype,
        but here the channels genuinely account for only 95% of the predictor's
        100-unit move -- a real missing contribution, not rounding noise. Its
        size (5 units) is far above both the old tolerance and the new
        ``K * eps * node_magnitude`` floor, so this must keep raising after the
        fix exactly as it does before it.
        """
        spend = self._spend()
        n_dates = len(spend)
        predictor_base = np.full(n_dates, 12_000.0, dtype="float32")
        predictor_probed = np.full(n_dates, 12_100.0, dtype="float32")
        channel_base = np.broadcast_to(
            np.array([6_000.0, 6_000.0], dtype="float32"), (n_dates, 2)
        ).astype("float32")
        # Only 95 of the predictor's 100-unit move is attributed.
        channel_probed = np.broadcast_to(
            np.array([6_047.5, 6_047.5], dtype="float32"), (n_dates, 2)
        ).astype("float32")

        probe = dtype_probe(
            spend=spend,
            channel_dtype="float32",
            **{
                CHANNEL_CONTRIBUTION: (
                    channel_base[np.newaxis],
                    channel_probed[np.newaxis],
                ),
                LINEAR_PREDICTOR: (
                    predictor_base[np.newaxis],
                    predictor_probed[np.newaxis],
                ),
            },
        )

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            probe.assert_increment_is_complete(
                effects=(),
                non_date_dims={
                    CHANNEL_CONTRIBUTION: ("channel",),
                    LINEAR_PREDICTOR: (),
                },
            )


EFFECT = "effect_contribution"


def assert_identical_statistics(left, right):
    """Assert two :class:`ProbeStatistics` hold bitwise-equal values in every field."""
    for statistic in dataclasses.fields(ProbeStatistics):
        left_value = getattr(left, statistic.name)
        right_value = getattr(right, statistic.name)
        if statistic.name == "per_date_move":
            assert left_value.keys() == right_value.keys()
            for name, per_date in left_value.items():
                assert per_date.dtype == right_value[name].dtype
                np.testing.assert_array_equal(per_date, right_value[name])
        else:
            assert left_value == right_value, statistic.name


class TestProbeStatistics:
    """The probe keeps statistics folded over slices of samples, never evaluations."""

    non_date_dims = {
        CHANNEL_CONTRIBUTION: ("geo", "channel"),
        EFFECT: ("geo",),
        LINEAR_PREDICTOR: ("geo",),
    }
    accounted = (CHANNEL_CONTRIBUTION, EFFECT)

    @staticmethod
    def _evaluations(rng, dtype, n_samples=7, n_dates=11):
        """Random baseline and probe evaluations of a channel node, an effect and mu."""
        shapes = {
            CHANNEL_CONTRIBUTION: (n_samples, n_dates, 3, 4),
            EFFECT: (n_samples, n_dates, 3),
            LINEAR_PREDICTOR: (n_samples, n_dates, 3),
        }
        baseline = {
            name: (rng.normal(size=shape) * 1e3).astype(dtype)
            for name, shape in shapes.items()
        }
        probed = {
            name: (values + rng.normal(size=values.shape)).astype(dtype)
            for name, values in baseline.items()
        }
        return probed, baseline

    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("seed", range(5))
    def test_any_slicing_gives_bitwise_equal_statistics(self, dtype, seed, monkeypatch):
        """Every statistic is a maximum, so slicing and order cannot change it."""
        rng = np.random.default_rng(seed)
        probed, baseline = self._evaluations(rng, dtype)
        whole = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=self.accounted,
            non_date_dims=self.non_date_dims,
        )

        n_samples = baseline[LINEAR_PREDICTOR].shape[0]
        n_cuts = int(rng.integers(1, n_samples))
        cuts = np.sort(rng.choice(np.arange(1, n_samples), size=n_cuts, replace=False))
        shuffled = ProbeStatistics(accounted=self.accounted)
        for samples in np.split(rng.permutation(n_samples), cuts):
            shuffled.update(
                {name: values[samples] for name, values in probed.items()},
                {name: values[samples] for name, values in baseline.items()},
                non_date_dims=self.non_date_dims,
            )
        monkeypatch.setattr(ProbeStatistics, "FOLD_ELEMENTS", 1)
        one_at_a_time = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=self.accounted,
            non_date_dims=self.non_date_dims,
        )

        assert_identical_statistics(whole, shuffled)
        assert_identical_statistics(whole, one_at_a_time)

    def test_statistics_compare_by_identity(self):
        """A generated ``__eq__`` would compare dicts of arrays and raise."""
        left = ProbeStatistics(per_date_move={CHANNEL_CONTRIBUTION: np.zeros(3)})
        right = ProbeStatistics(per_date_move={CHANNEL_CONTRIBUTION: np.zeros(3)})

        assert left == left
        assert left != right

    def test_a_nan_move_survives_any_slicing(self, monkeypatch):
        """A NaN move is in the largest move, whether its sample is folded alone or not.

        Sample 0's float32 channel moves overflow and sum to ``inf - inf``;
        sample 1 moves by 2.  A NaN-skipping maximum would drop the NaN over
        the whole evaluation but keep it when sample 0 is a slice of its own.
        """
        n_dates = 6
        channel_base = np.zeros((2, n_dates, 2), dtype="float32")
        channel_base[0, :, 0], channel_base[0, :, 1] = -3e38, 3e38
        channel_probed = -channel_base
        channel_probed[1] = 1.0
        predictor_base = np.zeros((2, n_dates), dtype="float32")
        probed = {
            CHANNEL_CONTRIBUTION: channel_probed,
            LINEAR_PREDICTOR: predictor_base + 2,
        }
        baseline = {
            CHANNEL_CONTRIBUTION: channel_base,
            LINEAR_PREDICTOR: predictor_base,
        }
        non_date_dims = FakeEvaluator.non_date_dims

        with np.errstate(over="ignore", invalid="ignore"):
            whole = ProbeStatistics.fold(
                probed,
                baseline,
                accounted=(CHANNEL_CONTRIBUTION,),
                non_date_dims=non_date_dims,
            )
            monkeypatch.setattr(ProbeStatistics, "FOLD_ELEMENTS", 1)
            one_at_a_time = ProbeStatistics.fold(
                probed,
                baseline,
                accounted=(CHANNEL_CONTRIBUTION,),
                non_date_dims=non_date_dims,
            )

        for stats in (whole, one_at_a_time):
            assert stats.max_expected == 2.0
            assert np.isnan(stats.max_accounted)
            assert np.isnan(stats.max_residual)

    def test_a_residual_at_the_rounding_of_atol_is_decided_as_allclose(self):
        """A float32 residual within an ulp of ``atol`` gets numpy.allclose's answer.

        ``allclose`` compares in the arrays' dtype, so an ``atol`` a quarter ulp
        below the residual rounds up to it and passes.  Comparing the folded
        residual in float64 would refuse it.
        """
        residual = np.float32(0.1)
        n_dates = 3
        baseline = {
            CHANNEL_CONTRIBUTION: np.zeros((1, n_dates, 1), dtype="float32"),
            LINEAR_PREDICTOR: np.zeros((1, n_dates), dtype="float32"),
        }
        probed = {name: values.copy() for name, values in baseline.items()}
        probed[CHANNEL_CONTRIBUTION][0, 1, 0] = residual
        stats = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=(CHANNEL_CONTRIBUTION,),
            non_date_dims=FakeEvaluator.non_date_dims,
        )
        accounted = (probed[CHANNEL_CONTRIBUTION] - baseline[CHANNEL_CONTRIBUTION]).sum(
            axis=-1
        )
        expected = probed[LINEAR_PREDICTOR] - baseline[LINEAR_PREDICTOR]

        ulp = float(np.spacing(residual))
        candidates = [float(residual) + k * ulp / 4 for k in range(-6, 7)]
        reference = [
            np.allclose(accounted, expected, rtol=0.0, atol=atol) for atol in candidates
        ]

        assert [stats.residual_within(atol) for atol in candidates] == reference
        assert any(
            passes and atol < float(residual)
            for atol, passes in zip(candidates, reference, strict=True)
        )

    @pytest.mark.parametrize("ulps_above", [0, 1])
    def test_the_tolerance_is_decided_as_allclose_for_float64_nodes(self, ulps_above):
        """Float64 nodes feeding a float32 predictor get numpy.allclose's answer.

        The predictor's float32 ``eps`` times the float64 node's magnitude sets
        the tolerance, a float32 value.  A residual exactly at it passes and
        one float32 ulp above it refuses, in ``residual_within`` as in
        ``allclose``.
        """
        magnitude = 1e4
        atol = float(
            COMPLETENESS_ACCUMULATION_SAFETY_FACTOR
            * np.finfo(np.float32).eps
            * magnitude
        )
        residual = np.float32(atol)
        for _ in range(ulps_above):
            residual = np.nextafter(residual, np.float32(np.inf))
        n_dates = 3
        baseline = {
            CHANNEL_CONTRIBUTION: np.zeros((1, n_dates, 1), dtype="float64"),
            LINEAR_PREDICTOR: np.zeros((1, n_dates), dtype="float32"),
        }
        baseline[CHANNEL_CONTRIBUTION][0, 0, 0] = magnitude
        probed = {name: values.copy() for name, values in baseline.items()}
        probed[CHANNEL_CONTRIBUTION][0, 1, 0] = residual
        stats = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=(CHANNEL_CONTRIBUTION,),
            non_date_dims=FakeEvaluator.non_date_dims,
        )
        accounted = (probed[CHANNEL_CONTRIBUTION] - baseline[CHANNEL_CONTRIBUTION]).sum(
            axis=-1
        )
        expected = probed[LINEAR_PREDICTOR] - baseline[LINEAR_PREDICTOR]

        # Exact: atol is built as completeness_tolerance builds it, in the same
        # order and dtype.
        assert stats.tolerance() == atol
        within = ulps_above == 0
        assert stats.residual_within(stats.tolerance()) is within
        assert (
            bool(np.allclose(accounted, expected, rtol=0.0, atol=stats.tolerance()))
            is within
        )

    def test_a_float64_tolerance_is_rounded_by_allclose_to_a_float32_predictor(self):
        """A caller's float64 tolerance gets allclose's float32 answer.

        ``completeness_tolerance`` with a float64 dtype puts the tolerance a
        quarter float32 ulp below the residual.  ``allclose`` rounds a Python
        float ``atol`` to the float32 predictor and passes; a ``np.float64``
        would not be rounded and would refuse.
        """
        residual = np.float32(0.1)
        target = float(residual) - float(np.spacing(residual)) / 4
        magnitude = target / (
            COMPLETENESS_ACCUMULATION_SAFETY_FACTOR * np.finfo(np.float64).eps
        )
        atol = completeness_tolerance(scale=0.0, magnitude=magnitude, dtype="float64")

        # The tolerance lies in the quarter ulp that rounds up to the residual.
        assert atol < float(residual) <= float(np.float32(atol))
        assert np.allclose(
            np.array([float(residual)]),
            np.zeros(1, dtype="float32"),
            rtol=0.0,
            atol=atol,
        )

    def test_a_float32_predictor_over_float64_nodes_gets_a_float32_floor(self):
        """A float32 predictor rounds on float32's grid, whatever feeds it.

        The float64 channel move is reproduced in full by the predictor, but
        rounding the predictor near 1e6 to float32 leaves a residual of about
        1e-2, far above the float64 floor of the nodes.
        """
        n_dates = 4
        offset = 1e6
        baseline = {CHANNEL_CONTRIBUTION: np.full((1, n_dates, 1), 1e4)}
        probed = {CHANNEL_CONTRIBUTION: baseline[CHANNEL_CONTRIBUTION].copy()}
        probed[CHANNEL_CONTRIBUTION][0, 1, 0] += 0.3
        for values in (baseline, probed):
            values[LINEAR_PREDICTOR] = (
                values[CHANNEL_CONTRIBUTION].sum(-1) + offset
            ).astype(np.float32)
        stats = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=(CHANNEL_CONTRIBUTION,),
            non_date_dims=FakeEvaluator.non_date_dims,
        )

        assert stats.max_residual > 1e-3
        assert stats.accounting_gap() is None

    def test_float64_terms_that_cancel_in_a_float32_predictor_get_a_float32_floor(
        self,
    ):
        """Each float64 term is rounded to float32 at its own size, not at mu's.

        Two channels near +1e6 and -1e6 cancel, so ``|mu|`` stays small, but
        each term is cast to float32 before the sum and carries float32
        rounding of 1e6.
        """
        n_dates = 4
        baseline = {CHANNEL_CONTRIBUTION: np.zeros((1, n_dates, 2))}
        baseline[CHANNEL_CONTRIBUTION][..., 0] = 1e6
        baseline[CHANNEL_CONTRIBUTION][..., 1] = -1e6
        probed = {CHANNEL_CONTRIBUTION: baseline[CHANNEL_CONTRIBUTION].copy()}
        probed[CHANNEL_CONTRIBUTION][0, 1, 0] += 0.3
        for values in (baseline, probed):
            values[LINEAR_PREDICTOR] = (
                values[CHANNEL_CONTRIBUTION].astype(np.float32).sum(-1)
            )
        stats = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=(CHANNEL_CONTRIBUTION,),
            non_date_dims=FakeEvaluator.non_date_dims,
        )

        assert stats.max_residual > 1e-3
        assert stats.accounting_gap() is None

    @pytest.mark.parametrize(
        "unattributed, complete",
        [(0.0, True), (1.0, False)],
        ids=["matched", "unattributed"],
    )
    def test_float32_nodes_summed_in_float32_under_a_float64_predictor_get_a_float32_floor(
        self, unattributed, complete
    ):
        """Float32 terms summed before the upcast to a float64 mu round in float32.

        float32 contributions plus a float64 term upcast mu to float64.  When
        the channels are summed in float32 first, the sum carries float32
        rounding of its size, far above mu's float64 floor.  The floor is
        float32's at the nodes' own size, about 0.12, not at mu's, about 12: a
        move of 1 in mu that the nodes do not carry is still refused.
        """
        n_dates = 4
        baseline = {CHANNEL_CONTRIBUTION: np.full((1, n_dates, 3), 1e4, np.float32)}
        probed = {CHANNEL_CONTRIBUTION: baseline[CHANNEL_CONTRIBUTION].copy()}
        probed[CHANNEL_CONTRIBUTION][0, 1, 0] += np.float32(0.37)
        for values in (baseline, probed):
            values[LINEAR_PREDICTOR] = (
                values[CHANNEL_CONTRIBUTION].sum(-1).astype(np.float64) + 1e6
            )
        probed[LINEAR_PREDICTOR][0, 1] += unattributed
        stats = ProbeStatistics.fold(
            probed,
            baseline,
            accounted=(CHANNEL_CONTRIBUTION,),
            non_date_dims=FakeEvaluator.non_date_dims,
        )

        assert stats.max_residual > 1e-4
        assert (stats.accounting_gap() is None) is complete

    @pytest.mark.parametrize("with_predictor", [True, False])
    def test_one_probe_evaluation_alive_at_a_time(self, with_predictor):
        """No array of an earlier probe is alive while the next one is evaluated.

        Two flighted channels never spend on the same date, so each gets its
        own probe date.
        """
        returned = []
        alive_at_each_call = []

        class RecordingEvaluator(FakeEvaluator):
            def evaluate_baseline(self, channel_data):
                gc.collect()
                alive_at_each_call.append(sum(ref() is not None for ref in returned))
                out = super().evaluate_baseline(channel_data)
                returned.extend(weakref.ref(array) for array in out.values())
                return out

        node = causal_filter(3)
        nodes = {CHANNEL_CONTRIBUTION: node}
        if with_predictor:
            nodes[LINEAR_PREDICTOR] = lambda spend: node(spend).sum(axis=-1)
        evaluator = RecordingEvaluator(**nodes)
        spend = np.zeros((24, 2))
        spend[1::2, 0] = 2.0
        spend[2::2, 1] = 2.0
        baseline = evaluator.evaluate_baseline(spend)
        returned.clear()
        alive_at_each_call.clear()

        probe = SpendProbe(
            evaluator=evaluator,
            baseline=baseline,
            baseline_array=spend,
            counterfactual_spend_factor=0.0,
        )

        assert len(probe.probe_indices) == 2
        assert alive_at_each_call == [0, 0]

    def test_the_probe_keeps_no_evaluation(self):
        """Once folded, no array the evaluator returned for a probe is alive."""
        returned = []

        class RecordingEvaluator(FakeEvaluator):
            def evaluate_baseline(self, channel_data):
                out = super().evaluate_baseline(channel_data)
                returned.extend(weakref.ref(array) for array in out.values())
                return out

        node = causal_filter(3)
        evaluator = RecordingEvaluator(
            **{
                CHANNEL_CONTRIBUTION: node,
                LINEAR_PREDICTOR: lambda spend: node(spend).sum(axis=-1),
            }
        )
        spend = TestSpendProbe._spend()
        baseline = evaluator.evaluate_baseline(spend)
        n_baseline = len(returned)

        probe = SpendProbe(
            evaluator=evaluator,
            baseline=baseline,
            baseline_array=spend,
            counterfactual_spend_factor=0.0,
        )
        probe.assert_increment_is_complete(
            effects=(), non_date_dims=evaluator.non_date_dims
        )
        probe.measure(effects=(), l_max=3, trailing_lags=2)
        probe.mixes_channels(non_date_dims=evaluator.non_date_dims)
        gc.collect()

        probe_arrays = returned[n_baseline:]
        assert probe.probe_indices
        assert probe_arrays
        assert all(ref() is None for ref in probe_arrays)

    def test_a_nan_residual_is_refused(self):
        """A NaN residual is not within atol, as numpy.allclose decides it.

        Finite float32 nodes can still move by more than float32 holds: the
        channel moves overflow and their sum is ``inf - inf``.  A fold that
        dropped the NaN would pass the check.
        """
        n_dates = 6
        spend = np.full((n_dates, 2), 2.0)
        channel_base = np.zeros((1, n_dates, 2), dtype="float32")
        channel_base[0, :, 0], channel_base[0, :, 1] = -3e38, 3e38
        channel_probed = -channel_base
        predictor_base = np.zeros((1, n_dates), dtype="float32")
        predictor_probed = predictor_base + 1

        with np.errstate(over="ignore", invalid="ignore"):
            probe = dtype_probe(
                spend=spend,
                channel_dtype="float32",
                **{
                    CHANNEL_CONTRIBUTION: (channel_base, channel_probed),
                    LINEAR_PREDICTOR: (predictor_base, predictor_probed),
                },
            )
            with pytest.raises(NotImplementedError, match="Some path from spend"):
                probe.assert_increment_is_complete(
                    effects=(), non_date_dims=FakeEvaluator.non_date_dims
                )

    @pytest.mark.parametrize(
        "accounted_move, complete",
        [(3e38, True), (0.5, False)],
        ids=["matched", "unattributed"],
    )
    def test_an_infinite_predictor_move_is_decided_as_allclose(
        self, accounted_move, complete
    ):
        """Where mu moves by inf, numpy.allclose asks for the same inf, not |x - y| <= atol.

        The accounted sum that moves by the same inf is complete.  One that
        moves by 1 leaves a path unattributed, even though the tolerance,
        scaled by the inf move, is inf too.
        """
        n_dates = 6
        spend = np.full((n_dates, 1), 2.0)
        channel_base = np.full((1, n_dates, 1), -accounted_move, dtype="float32")
        predictor_probed = np.full((1, n_dates), 3e38, dtype="float32")

        with np.errstate(over="ignore", invalid="ignore"):
            probe = dtype_probe(
                spend=spend,
                channel_dtype="float32",
                **{
                    CHANNEL_CONTRIBUTION: (channel_base, -channel_base),
                    LINEAR_PREDICTOR: (-predictor_probed, predictor_probed),
                },
            )
            if complete:
                probe.assert_increment_is_complete(
                    effects=(), non_date_dims=FakeEvaluator.non_date_dims
                )
            else:
                with pytest.raises(NotImplementedError, match="Some path from spend"):
                    probe.assert_increment_is_complete(
                        effects=(), non_date_dims=FakeEvaluator.non_date_dims
                    )

    def test_the_completeness_check_refuses_effects_it_was_not_folded_for(self):
        """The fold sums every baseline node but mu; asking about others is an error."""
        node = causal_filter(3)
        evaluator = FakeEvaluator(
            **{
                CHANNEL_CONTRIBUTION: node,
                EFFECT: lambda spend: 0.5 * node(spend).sum(axis=-1),
                LINEAR_PREDICTOR: lambda spend: 1.5 * node(spend).sum(axis=-1),
            }
        )
        evaluator.non_date_dims = {
            **FakeEvaluator.non_date_dims,
            EFFECT: (),
        }
        spend = TestSpendProbe._spend()
        probe = SpendProbe(
            evaluator=evaluator,
            baseline=evaluator.evaluate_baseline(spend),
            baseline_array=spend,
            counterfactual_spend_factor=0.0,
        )
        effect = ChannelDependentEffect(
            contribution_var=EFFECT,
            label="effect",
            declared_carryover_lags=None,
            declared_evaluation_mode="auto",
        )

        probe.assert_increment_is_complete(
            effects=(effect,), non_date_dims=evaluator.non_date_dims
        )
        with pytest.raises(ValueError, match="was folded for"):
            probe.assert_increment_is_complete(
                effects=(), non_date_dims=evaluator.non_date_dims
            )


HUB = "funnel_hub"


def predictor_of(*nodes):
    """A linear predictor that is the sum of *nodes*, each summed over its channels."""

    def node(spend):
        total = 0.0
        for term in nodes:
            value = term(spend)
            total = total + (value.sum(axis=-1) if value.ndim == 3 else value)
        return total

    return node


class TestMediatorNodes:
    """Nodes the probe is asked to measure without counting them in the predictor.

    A request that reports a mediator evaluates it next to the accounted terms.
    The mediator is not a term of the linear predictor, so it stays out of the
    completeness check, and its reach sizes the window like any other node's.
    """

    l_max = 3

    def _probe(self, *, mediators=(HUB,)):
        """A probe over a causal contribution, its predictor and a slower hub."""
        contribution = causal_filter(self.l_max)
        nodes = {
            CHANNEL_CONTRIBUTION: contribution,
            LINEAR_PREDICTOR: predictor_of(contribution),
            HUB: single_channel_filter(self.l_max + 3, channel=0),
        }
        evaluator = FakeEvaluator(**nodes)
        evaluator.non_date_dims = {**FakeEvaluator.non_date_dims, HUB: ()}
        spend = TestSpendProbe._spend()
        baseline = evaluator.evaluate_baseline(spend)
        probe = SpendProbe(
            evaluator=evaluator,
            baseline=baseline,
            baseline_array=spend,
            counterfactual_spend_factor=0.0,
            mediators=mediators,
        )
        return probe, evaluator

    def test_a_mediator_stays_out_of_the_accounting(self):
        """Summed into the accounted move, the hub would read as an unattributed path."""
        probe, evaluator = self._probe()

        compared = probe.assert_increment_is_complete(
            effects=(), non_date_dims=evaluator.non_date_dims
        )

        assert compared

    def test_a_node_that_is_not_named_as_a_mediator_is_accounted(self):
        """The same graph without the declaration fails, which is what the check is for."""
        probe, evaluator = self._probe(mediators=())
        hub_as_effect = ChannelDependentEffect(
            contribution_var=HUB,
            label="hub",
            declared_carryover_lags=None,
            declared_evaluation_mode="auto",
        )

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            probe.assert_increment_is_complete(
                effects=(hub_as_effect,), non_date_dims=evaluator.non_date_dims
            )

    def test_a_mediator_that_outlives_the_contribution_widens_the_window(self):
        """Its movement is summed on the same window, so the window has to hold it."""
        probe, _ = self._probe()

        reach = probe.measure(
            effects=(), l_max=self.l_max, trailing_lags=self.l_max - 1
        )

        # Six dates are five lags, three of which the model's own window carries.
        assert reach.measured[HUB].max_lag == self.l_max + 2
        assert reach.max_lag == self.l_max + 2
        assert reach.effective_l_max == self.l_max + 2
        assert reach.measured[CHANNEL_CONTRIBUTION].max_lag == self.l_max - 1


class TestCompletenessReport:
    """The tolerance the completeness check shares with the requests' own rows."""

    @pytest.mark.parametrize(
        "predictor_move, gap",
        [
            pytest.param(2.0, None, id="the terms account for the whole move"),
            pytest.param(3.0, 1.0 / 3.0, id="a third of the move is unaccounted"),
            pytest.param(0.0, 1.0, id="the terms move and the predictor does not"),
        ],
    )
    def test_the_gap_is_a_share_of_the_larger_move(self, predictor_move, gap):
        """One tolerance, for the probe and for a request's own rows."""
        stats = ProbeStatistics(accounted=(CHANNEL_CONTRIBUTION,))
        stats.update(
            {
                CHANNEL_CONTRIBUTION: np.ones((2, 4, 2)),
                LINEAR_PREDICTOR: np.full((2, 4), predictor_move),
            },
            {
                CHANNEL_CONTRIBUTION: np.zeros((2, 4, 2)),
                LINEAR_PREDICTOR: np.zeros((2, 4)),
            },
            non_date_dims={CHANNEL_CONTRIBUTION: ("channel",), LINEAR_PREDICTOR: ()},
        )

        assert stats.accounting_gap() == (None if gap is None else pytest.approx(gap))

    def test_statistics_with_nothing_folded_report_no_gap(self):
        """Nothing was compared, so nothing can be missing."""
        assert ProbeStatistics().accounting_gap() is None

    def test_unattributed_path_error_mentions_float32_rounding_when_flagged(self):
        """Float32 rounding hint is appended without altering the core message."""
        from pymc_marketing.mmm.spend_reach import unattributed_path_error

        plain = str(unattributed_path_error((CHANNEL_CONTRIBUTION,), 0.1))
        hinted = str(
            unattributed_path_error(
                (CHANNEL_CONTRIBUTION,), 0.1, float_rounding_hint=True
            )
        )
        assert "Some path from spend" in hinted
        assert "float32 rounding" in hinted
        assert "float32 rounding" not in plain
