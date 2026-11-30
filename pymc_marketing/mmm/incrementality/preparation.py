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
"""From a request to a validated, probed and windowed evaluation."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator, EvaluationWindows
from pymc_marketing.mmm.evaluator_cache import EvaluatorCacheKey, EvaluatorLease
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.kernel import kernel_trailing_lags
from pymc_marketing.mmm.incrementality.periods import (
    _create_period_groups,
    _data_freq_offset,
    _validate_input,
)
from pymc_marketing.mmm.incrementality.posterior import (
    _channel_data_in_model_order,
    _posterior_in_data_order,
    subsample_draws_per_chain,
)
from pymc_marketing.mmm.incrementality.reducers import (
    CentralTendency,
    IncrementalReducer,
    _build_reducer,
)
from pymc_marketing.mmm.incrementality.results import PathReads
from pymc_marketing.mmm.mediation import (
    ResolvedMediator,
    resolve_mediators,
    resolve_path_plan,
    select_mediators,
)
from pymc_marketing.mmm.spend_reach import (
    _PKG_PREFIX,
    SpendProbe,
    linear_predictor,
    refuse_blocked_spend_paths,
    resolve_channel_dependent_effects,
)
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.names.mmm import Dim, Var
from pymc_marketing.pytensor_utils import (
    _frozen_renames_read_elsewhere,
    _reached_frozen_names,
    _refuse_frozen_deterministic_renames,
    needed_posterior_names,
)

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState
    from pandas.tseries.offsets import BaseOffset
    from pytensor.graph.basic import Variable

    from pymc_marketing.mmm.spend_reach import ChannelDependentEffect, SpendReach


@dataclass(frozen=True)
class ProbedReach:
    """Leased evaluator, factual baseline and measured reach of one evaluation.

    Parameters
    ----------
    lease : EvaluatorLease
        The compiled batched evaluator, held for the duration of the request.
    baseline : dict
        The factual evaluation of every node the request reads except the
        linear predictor, which only the completeness checks read, per node
        ``(n_samples, n_dates, *non_date_dims)``.
    baseline_array : np.ndarray
        The factual spend the baseline was evaluated on.
    probe : SpendProbe
        The probe, for what is measured on demand (channel mixing).
    reach : SpendReach
        How far in time a change in spend moves the evaluated nodes.
    effect_names : tuple of str
        The contribution variables of the channel-dependent effects evaluated.
    trailing_lags : int
        The adstock kernel's own trailing lags.
    channel_data_dims : list of str
        ``channel_data``'s declared axis order.
    compared : bool
        Whether the probe compared the accounted terms with the linear
        predictor.  ``False`` when it had no date to probe or no predictor.
    has_predictor : bool
        Whether the evaluator computes the linear predictor.
    windowed_outputs : tuple of str
        The response variables evaluated on each window: all of them but the
        linear predictor, which only a path request reads there.
    """

    lease: EvaluatorLease
    baseline: dict
    baseline_array: np.ndarray
    probe: SpendProbe
    reach: SpendReach
    effect_names: tuple[str, ...]
    trailing_lags: int
    channel_data_dims: list[str]
    windowed_outputs: tuple[str, ...]
    compared: bool = False
    has_predictor: bool = False

    @property
    def evaluator(self) -> CounterfactualEvaluator:
        """The compiled batched evaluator this request holds."""
        return self.lease.evaluator

    def release(self) -> None:
        """Return the evaluator to the cache, also when the request raised."""
        self.lease.release()


@dataclass(frozen=True)
class PreparedEvaluation:
    """Validated request, posterior, reducer, probe and windows of one evaluation.

    Parameters
    ----------
    start_ts, end_ts : pd.Timestamp
        The validated range of spend periods.
    periods : list of tuple
        ``(start, end)`` of each spend period.
    posterior : xr.Dataset
        The subsampled posterior everything is evaluated at.
    reducer : IncrementalReducer or None
        Maps a linear-predictor change to a response-scale increment.  ``None``
        for a request that reads mediators only.
    effects : tuple of ChannelDependentEffect
        The channel-dependent effects evaluated with ``channel_contribution``.
    probed : ProbedReach
        The leased evaluator, the baseline and the measured reach.
    freq_offset : BaseOffset
        The data's date frequency.
    windows : EvaluationWindows
        Each period's evaluation window.
    held_terms : tuple of str
        The terms a direct effect holds; empty unless a path is asked for and
        the model has a mediator.
    mediators : tuple of ResolvedMediator
        The mediator nodes the request reads.
    """

    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    periods: list[tuple[pd.Timestamp, pd.Timestamp]]
    posterior: xr.Dataset
    reducer: IncrementalReducer | None
    effects: tuple[ChannelDependentEffect, ...]
    probed: ProbedReach
    freq_offset: BaseOffset
    windows: EvaluationWindows
    held_terms: tuple[str, ...] = ()
    mediators: tuple[ResolvedMediator, ...] = ()

    def release(self) -> None:
        """Return the leased evaluator to the model's cache."""
        self.probed.release()


def _evaluates_on_full_axis(fitted: FittedState, reach: SpendReach) -> bool:
    """Whether every period is evaluated on the full date axis.

    The probe asks for it when it cannot bound the reach.  A model whose
    adstock is not ``ConvMode.After`` always gets it: its windowed sum ends
    at most ``l_max // 2`` dates past the period, which cuts the forward
    carryover of an effect with its own adstock, even when the probe
    measured that carryover.  So does a request in which a date-indexed
    posterior variable the evaluator does not cut to windows meets a
    windowed ``date`` axis in a term read on each window
    (:attr:`~pymc_marketing.mmm.spend_reach.SpendReach.uncut_date_paths`):
    only on the full axis does it line up with the other inputs' dates.

    Parameters
    ----------
    reach : SpendReach
        What the probe measured.

    Returns
    -------
    bool
        True for full-axis evaluation.
    """
    return (
        reach.requires_full_axis
        or bool(reach.uncut_date_paths)
        or fitted.model.adstock.mode != ConvMode.After
    )


def _evaluator_frozen(
    fitted: FittedState, response_vars: Sequence[str | Variable]
) -> tuple[str, ...]:
    """Return the frozen deterministics the evaluator holds fixed.

    An unread frozen name changes nothing in the graphs, except a Deterministic
    that only renames a free random variable: on the evaluator's clone it would
    hold every read of the variable.  See
    ``pymc_marketing.pytensor_utils._reached_frozen_names``.  For the same
    reason, a frozen rename of a free random variable over ``date`` that the
    responses also read without going through the rename is left out with a
    warning: on the clone, freezing it would cut every read of the variable to
    the evaluation windows.

    Parameters
    ----------
    response_vars : sequence of str or Variable
        Responses the evaluator is built for.

    Returns
    -------
    tuple of str
        The names, in the order of the MMM's ``frozen_deterministics``.
    """
    model = fitted.model.model
    resolved = [model[var] if isinstance(var, str) else var for var in response_vars]
    reached = _reached_frozen_names(model, resolved, fitted.model.frozen_deterministics)
    shared = {
        name: var
        for name, var in _frozen_renames_read_elsewhere(
            model, resolved, reached
        ).items()
        if Dim.DATE in (model.named_vars_to_dims.get(var) or ())
    }
    if shared:
        listing = ", ".join(
            f"{name!r} (a view of {var!r})" for name, var in shared.items()
        )
        warnings.warn(
            f"frozen_deterministics includes {listing}, but the responses also "
            "read the variable without going through the rename.  A "
            "Deterministic that only renames a variable cannot be frozen apart "
            "from it, so the rename is left out, as if it were not listed.  When "
            "every read of the variable is date by date, freeze the variable "
            "itself instead: "
            f"{', '.join(map(repr, dict.fromkeys(shared.values())))}.  Otherwise, "
            "see MuEffect.frozen_deterministics for the paths to freeze.",
            UserWarning,
            skip_file_prefixes=(_PKG_PREFIX,),
        )
    return tuple(name for name in reached if name not in shared)


def _evaluator_cache_key(
    fitted: FittedState,
    response_vars: Sequence[str | Variable],
    frozen: tuple[str, ...],
) -> EvaluatorCacheKey:
    """Return the cache identity of the evaluator ``_compute_increments`` needs.

    The key mirrors what the evaluator bakes into its compiled graph (responses, target, mode, frozen
    deterministics) and identifies the data by its dates and a ``constant_data`` fingerprint.

    Parameters
    ----------
    response_vars : sequence of str or Variable
        Responses in order.  A node is keyed by its name, which is how the
        evaluator resolves it against its intervened clone.
    frozen : tuple of str
        The frozen deterministics the evaluator holds fixed, from
        :meth:`_evaluator_frozen`.

    Returns
    -------
    EvaluatorCacheKey
        Identity the evaluator is cached under.

    Raises
    ------
    ValueError
        If a response node has no name, which the evaluator could not
        resolve either.
    """
    names = tuple(var if isinstance(var, str) else var.name for var in response_vars)
    unnamed = [position for position, name in enumerate(names) if name is None]
    if unnamed:
        raise ValueError(
            f"Response variables at positions {unnamed} have no name; the "
            "evaluator resolves responses by name."
        )
    return EvaluatorCacheKey(
        response_vars=cast(tuple[str, ...], names),
        intervention_target=Var.CHANNEL_DATA,
        intervention_mode="replace",
        frozen_deterministics=frozen,
        dates=tuple(fitted.data.dates),
        data_fingerprint=fitted._data_fingerprint,
    )


def _prepare_evaluation(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    central_tendency: CentralTendency,
    counterfactual_spend_factor: float,
    include_carryover: bool,
    validate_reach: Callable[[SpendReach], None] | None,
    posterior: xr.Dataset | None = None,
    reads: PathReads = PathReads(),
) -> PreparedEvaluation:
    """Validate a request, subsample the posterior, probe the reach and build the windows.

    Everything that comes before a period is evaluated or a closed form is
    read, in one order for every route, so that the pipeline and the closed
    form validate, subsample and window a request the same way.

    Parameters
    ----------
    frequency, start_date, end_date, num_samples, random_state, central_tendency
        As in :meth:`~pymc_marketing.mmm.incrementality.pipeline._compute_increments`.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.
    include_carryover : bool
        Whether to extend the evaluation window by the carryover length.
    validate_reach : callable, optional
        Called with the measured reach before the windows are built.
    posterior : xr.Dataset, optional
        An already subsampled posterior, used as is.
    reads : PathReads, optional
        The paths to reduce and the mediators to read.

    Returns
    -------
    PreparedEvaluation
        The periods, the posterior, the reducer, the effects, the probe, the
        date frequency and the windows.

    Raises
    ------
    ValueError
        If an input is out of range, or the date frequency cannot be
        inferred.  For a request that reads a path or a mediator: if an
        effect's declaration is not valid, or the graph contradicts the
        declared roles.
    NotImplementedError
        If the link has no reducer, a channel-dependent ``mu_effect`` has
        not opted in, or a path from spend to the linear predictor passes
        through a variable the posterior holds fixed.  For a path request:
        if a channel-dependent effect declares no role, or the model's
        linear predictor cannot be recovered.
    """
    if counterfactual_spend_factor < 0:
        raise ValueError(
            f"counterfactual_spend_factor must be >= 0, got {counterfactual_spend_factor}"
        )
    if not np.isfinite(counterfactual_spend_factor):
        raise ValueError(
            "counterfactual_spend_factor must be a finite number, got "
            f"{counterfactual_spend_factor}"
        )
    if central_tendency not in ("median", "mean"):
        raise ValueError(
            f"central_tendency must be 'median' or 'mean', got {central_tendency!r}"
        )

    start_ts, end_ts = _validate_input(fitted, start_date, end_date)

    # Subsample the posterior's draws, unless the caller did.
    posterior_sub = _posterior_in_data_order(
        fitted,
        posterior
        if posterior is not None
        else subsample_draws_per_chain(
            fitted.idata.posterior.dataset,
            num_samples=num_samples,
            random_state=random_state,
        ),
    )

    # Resolve the link-specific reduction and the effects to include before
    # compiling anything, so an unsupported link, an effect that has not
    # opted in or a spend path the posterior holds fixed fails fast rather
    # than after the expensive work.  A mediator's movement is read off the
    # graph as it is, so a request for mediators alone needs no reducer.
    reducer = (
        _build_reducer(fitted, posterior_sub, central_tendency)
        if reads.wanted
        else None
    )
    effects = resolve_channel_dependent_effects(fitted.model)
    refuse_blocked_spend_paths(fitted.model, effects)

    held_terms, mediators = _resolve_reads(fitted, reads, effects)

    periods = _create_period_groups(fitted.data.dates, start_ts, end_ts, frequency)
    freq_offset = _data_freq_offset(fitted)

    probed = _probe_reach(
        fitted,
        posterior=posterior_sub,
        effects=effects,
        counterfactual_spend_factor=counterfactual_spend_factor,
        validate_reach=validate_reach,
        # The evaluator computes the nodes the request reads and no other,
        # so a declared node outside the request cannot fail it.  Sorted,
        # so that the order of the names does not make a new evaluator.
        mediators=tuple(sorted(mediator.variable for mediator in mediators)),
        # Only a total rests on the probe for its accounting: a path checks
        # its own rows, and a request for mediators alone returns no
        # increment.
        accounting_rests_on_probe=bool(reads.wanted) and not reads.is_path,
        mediators_need_full_axis=any(mediator.full_axis for mediator in mediators),
        # A path request checks its rows against the predictor on each
        # window; a total reads the predictor only through the probe.
        predictor_on_windows=reads.is_path,
    )

    # The stretch of dates each period is evaluated over, which of them enter
    # the sum, and the length they all stack to.  A failure here still has to
    # return the leased evaluator; the caller only releases once it has a
    # prepared evaluation.
    try:
        reach = probed.reach
        if (
            reach.uncut_date_paths
            and not reach.requires_full_axis
            and fitted.model.adstock.mode == ConvMode.After
        ):
            listing = ", ".join(repr(name) for name in reach.uncut_date_paths)
            warnings.warn(
                f"The posterior variables {listing} have a 'date' dimension, "
                "are not cut to evaluation windows, and meet a windowed "
                "'date' axis in a term this request reads on each window, so "
                "every period is evaluated on the full date axis.  The result "
                "is correct but slower than a window.  To keep the windows, "
                "list a Deterministic of each variable's own path in its mu "
                "effect's frozen_deterministics; see "
                "MuEffect.frozen_deterministics.",
                UserWarning,
                skip_file_prefixes=(_PKG_PREFIX,),
            )
        windows = EvaluationWindows.build(
            periods=periods,
            dates=fitted.data.dates,
            l_max=probed.reach.effective_l_max,
            freq_offset=freq_offset,
            full_axis=_evaluates_on_full_axis(fitted, probed.reach),
            include_carryover=include_carryover,
            mode=fitted.model.adstock.mode,
        )
    except BaseException:
        probed.release()
        raise

    return PreparedEvaluation(
        start_ts=start_ts,
        end_ts=end_ts,
        periods=periods,
        posterior=posterior_sub,
        reducer=reducer,
        effects=tuple(effects),
        probed=probed,
        freq_offset=freq_offset,
        windows=windows,
        held_terms=held_terms,
        mediators=mediators,
    )


def _evaluator_posterior(
    fitted: FittedState,
    posterior: xr.Dataset,
    response_vars: Sequence[str | Variable],
    frozen: tuple[str, ...],
) -> xr.Dataset:
    """Return the posterior variables the evaluator's graphs read.

    A compiled evaluator keeps the draws it was conditioned on for as long as
    it lies in the cache, so handing it the whole subsample would pin every
    large deterministic in the posterior -- ``channel_contribution`` among
    them -- although the graphs read only the free RVs and the frozen
    deterministics they are built over.  Narrowing here leaves the reducer,
    which does want the whole subsample, untouched.

    Parameters
    ----------
    posterior : xr.Dataset
        The already subsampled posterior.
    response_vars : sequence of str or Variable
        Responses the evaluator is built for.  A response given as a raw node
        is resolved against the model for the traversal only; the evaluator
        still receives the node.
    frozen : tuple of str
        The frozen deterministics the evaluator holds fixed, from
        :meth:`_evaluator_frozen`.

    Returns
    -------
    xr.Dataset
        The variables those responses read, in ``posterior``'s own order.  A
        variable the posterior lacks is left out, so the evaluator raises its
        usual error when the graph asks for it.  When none of the variables
        they read is in ``posterior`` -- in particular when they read none,
        every channel parameter being fixed in the model config -- the result
        holds no variable, only the ``chain`` and ``draw`` coordinates the
        evaluator still broadcasts over; an empty selection would drop them.

    Raises
    ------
    ValueError
        If a frozen name the responses read only renames another
        Deterministic, or is renamed by one: the clone the evaluator reads
        keeps one of the two names.
    """
    model = fitted.model.model
    _refuse_frozen_deterministic_renames(model, frozen)
    resolved = [model[var] if isinstance(var, str) else var for var in response_vars]
    read = set(needed_posterior_names(model, resolved, frozen))
    names = [name for name in posterior.data_vars if name in read]
    if names:
        return posterior[names]
    return xr.Dataset(coords={"chain": posterior["chain"], "draw": posterior["draw"]})


def _probe_reach(
    fitted: FittedState,
    *,
    posterior: xr.Dataset,
    effects: Sequence[ChannelDependentEffect],
    counterfactual_spend_factor: float,
    validate_reach: Callable[[SpendReach], None] | None,
    mediators: Sequence[str] = (),
    accounting_rests_on_probe: bool = True,
    mediators_need_full_axis: bool = False,
    predictor_on_windows: bool = False,
) -> ProbedReach:
    """Compile the batched evaluator, evaluate the baseline and probe the reach.

    Called from :meth:`_prepare_evaluation` for every route.  The closed
    form evaluates no period, but it still needs the reach and the channel
    mixing that the probe measures on the evaluator.

    Parameters
    ----------
    posterior : xr.Dataset
        The already subsampled posterior the evaluator conditions on.
    effects : sequence of ChannelDependentEffect
        The channel-dependent effects to evaluate with ``channel_contribution``.
    counterfactual_spend_factor : float
        Multiplicative factor the probe applies to spend.
    validate_reach : callable, optional
        Called with the measured
        :class:`~pymc_marketing.mmm.spend_reach.SpendReach`, so that a request
        the reach rules out fails before anything else is evaluated.
    mediators : sequence of str, default ()
        Variables of the mediator nodes the request reads.  The evaluator
        computes them next to the accounted terms, and they enter the
        baseline, the probe and the window.
    accounting_rests_on_probe : bool, default=True
        Whether the request returns an increment whose accounting only the
        probe checks: a total.  The warnings for a model whose predictor is
        lost or on which no probe can be placed say that the accounting
        goes unverified only then.
    mediators_need_full_axis : bool, default=False
        Whether an effect that declares a node in *mediators* asks for
        ``evaluation_mode="full"``; see
        :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.measure`.
    predictor_on_windows : bool, default=False
        Whether the request reads the linear predictor on each window, as a
        path request does to check its rows.  Otherwise the predictor is
        left out of the windowed evaluation, and an uncut date path only it
        reads does not send the periods to the full date axis.

    Returns
    -------
    ProbedReach
        The evaluator, the baseline and the probe with what it measured.
    """
    dates = fitted.data.dates

    # Compile one batched evaluator over every node the counterfactual
    # reaches: channel_contribution plus each included effect's contribution.
    # A model carrying mu_effects also evaluates the linear predictor, whose
    # only use is the completeness check below -- it costs a few additions
    # on top of a subgraph already being computed, and it is the difference
    # between assuming the increment is complete and knowing it.  A model
    # without mu_effects does not need it: an MMM assembles its predictor as
    # intercept plus channel_contribution plus controls, seasonality and the
    # effects, so with no effects there is no route by which spend could
    # reach mu other than the one already being evaluated.
    posterior_predictive_model = fitted.model.model
    effect_names = tuple(effect.contribution_var for effect in effects)
    predictor = linear_predictor(fitted.model) if fitted.model.mu_effects else None
    if fitted.model.mu_effects and predictor is None and accounting_rests_on_probe:
        # The one case the check exists for is a model with mu_effects, so
        # losing it here is worth a word: an effect that reports the wrong
        # contribution variable, or a model-level node reading spend outside
        # any effect, would drop a real part of the increment and the result
        # would report the remainder as if it were the whole.
        warnings.warn(
            "This model's linear predictor could not be recovered, either "
            "because it is frozen at its posterior values or because it is "
            "not exposed by the model's graph.  The increment is still "
            "computed, but the completeness of the increment -- that the "
            "evaluated nodes account for the whole move in the linear "
            "predictor -- goes unverified.",
            UserWarning,
            skip_file_prefixes=(_PKG_PREFIX,),
        )
    # The evaluator applies the spend intervention through pm.do, which
    # clones the model; response variables handed over as raw nodes, like
    # the predictor above, are re-resolved by name against that clone.
    # expected_aux_values lets the evaluator catch a post-fit mutation of
    # its auxiliary inputs -- MMM.sample_posterior_predictive(...,
    # clone_model=False) or a direct pm.set_data() call -- rather than
    # silently evaluating on whatever the live model happens to hold.
    # constant_data is missing only for idata built before this group was
    # recorded, and the evaluator falls back to the live snapshot then.
    response_vars: list[str | Variable] = [
        Var.CHANNEL_CONTRIBUTION,
        *effect_names,
        *([predictor] if predictor is not None else []),
        *mediators,
    ]
    # Reuse the compiled evaluator for this graph shape and dataset.  The
    # evaluator is leased for the whole request: it leaves the cache here and
    # comes back below, so a concurrent call misses and compiles its own
    # rather than rebinding the draws under this one.
    frozen = _evaluator_frozen(fitted, response_vars)
    posterior_for_evaluator = _evaluator_posterior(
        fitted, posterior, response_vars, frozen
    )
    build_evaluator = partial(
        CounterfactualEvaluator,
        pymc_model=posterior_predictive_model,
        posterior=posterior_for_evaluator,
        response_vars=response_vars,
        frozen_deterministics=list(frozen),
        dates=dates,
        expected_aux_values=(
            fitted.idata.constant_data
            if hasattr(fitted.idata, "constant_data")
            else None
        ),
    )
    cache = fitted.model._incrementality_evaluator_cache()
    lease = cache.lease(
        _evaluator_cache_key(fitted, response_vars, frozen), build_evaluator
    )
    evaluator = lease.evaluator
    # A hit carries the draws of the request that built it; a miss was just
    # conditioned on this request's posterior, so rebinding it would copy the
    # same draws a second time.
    try:
        if lease.cached:
            evaluator.set_posterior(posterior_for_evaluator)

        # channel_data's declared axis order, which the baseline array below and
        # the per-channel scenarios further down are both read against.  Taken
        # from the model rather than assumed: it is not always (date, channel),
        # since panel models lay channel_data out as (date, *custom_dims,
        # channel).
        channel_data_dims = list(
            posterior_predictive_model.named_vars_to_dims.get(Var.CHANNEL_DATA, ())
        )

        # Evaluate baseline on full dataset (once).  Comparable to the windowed
        # counterfactuals because a window is clamped to the fitted dates and
        # carries l_max of history, so every evaluated date sees the same inputs
        # it would on the full axis.  Transposed into the declared order rather
        # than trusting constant_data to already hold it, so date-first and the
        # position of ``channel`` are both facts about the model here, not
        # assumptions about the idata group.
        channel_data = _channel_data_in_model_order(fitted)
        if channel_data_dims:
            channel_data = channel_data.transpose(*channel_data_dims)
        baseline_array = channel_data.values
        baseline = evaluator.evaluate_baseline(baseline_array)
        # Per node: (n_samples, n_dates, *non_date_dims)

        # What the window is allowed to assume, measured on the compiled graph
        # rather than declared.  Unconditional: a mediated path that outlives the
        # direct one is the obvious reason a window has to be widened, but it is
        # not the only one -- a custom adstock or saturation that reduces over
        # ``date`` is not a causal filter, and a plain MMM carrying one cannot be
        # windowed at all.  Costs one more call to an already-compiled function.
        probe = SpendProbe(
            evaluator=evaluator,
            baseline=baseline,
            baseline_array=baseline_array,
            counterfactual_spend_factor=counterfactual_spend_factor,
            mediators=mediators,
        )
        compared = probe.assert_increment_is_complete(
            effects=effects, non_date_dims=evaluator.non_date_dims
        )
        # Only the completeness check above reads the predictor.  The pop
        # frees it because ``probe.baseline`` is this same dict object: a
        # copy without it would leave the probe holding the predictor.
        baseline.pop(Var.MU, None)
        # The adstock kernel's own trailing lags: the floor under the measured
        # horizon, and the floor under the unobserved tail when the probe
        # sends every period to the full date axis.
        trailing_lags = kernel_trailing_lags(
            fitted.model.adstock.l_max, fitted.model.adstock.mode
        )
        reach = probe.measure(
            effects=effects,
            l_max=fitted.model.adstock.l_max,
            trailing_lags=trailing_lags,
            # Only a total rests on the probe for its accounting, and a
            # model without mu_effects has nothing to check.
            accounting_needs_probe=(
                bool(fitted.model.mu_effects) and accounting_rests_on_probe
            ),
            mediators_need_full_axis=mediators_need_full_axis,
        )
        # A date-indexed posterior variable the evaluator does not cut lines
        # up with the other inputs only on the full date axis; the reach the
        # probe measured there stands.  Only the responses evaluated on
        # windows count: a total reads the predictor through the probe alone.
        windowed_outputs = tuple(
            name
            for name in evaluator.response_vars
            if predictor is None or predictor_on_windows or name != predictor.name
        )
        reach = replace(
            reach,
            uncut_date_paths=evaluator.uncut_date_paths(windowed_outputs),
        )
        if validate_reach is not None:
            validate_reach(reach)
    except BaseException:
        # The request never got a prepared evaluation to release from, so the
        # evaluator goes back here rather than being dropped with the frame.
        lease.release()
        raise

    return ProbedReach(
        lease=lease,
        baseline=baseline,
        baseline_array=baseline_array,
        probe=probe,
        reach=reach,
        effect_names=effect_names,
        trailing_lags=trailing_lags,
        channel_data_dims=channel_data_dims,
        windowed_outputs=windowed_outputs,
        compared=compared,
        has_predictor=predictor is not None,
    )


def _resolve_reads(
    fitted: FittedState, reads: PathReads, effects: Sequence[ChannelDependentEffect]
) -> tuple[tuple[str, ...], tuple[ResolvedMediator, ...]]:
    """Resolve what a request reads beyond a total: the held terms and the mediators.

    Roles and mediator nodes are read only by the requests that need them,
    so a total consults nothing here.

    Parameters
    ----------
    reads : PathReads
        The paths to reduce and the mediators to read.
    effects : sequence of ChannelDependentEffect
        The model's channel-dependent effects.

    Returns
    -------
    tuple
        The effect terms a direct effect holds fixed, sorted, and the
        mediator nodes to read.  Both are empty for a total.

    Raises
    ------
    ValueError
        If a declaration is not valid, the graph contradicts the declared
        roles, or a named mediator cannot be read; see
        :func:`~pymc_marketing.mmm.mediation.check_roles` and
        :func:`~pymc_marketing.mmm.mediation.select_mediators`.
    NotImplementedError
        For a path request, if a channel-dependent effect declares no role
        or the model's linear predictor cannot be recovered.
    """
    if not (reads.is_path or reads.reads_mediators):
        return (), ()
    registry = resolve_mediators(fitted.model, effects)
    held_terms: tuple[str, ...] = ()
    if reads.is_path:
        held_terms = resolve_path_plan(
            model=fitted.model, effects=effects, registry=registry
        ).held_terms
        if fitted.model.mu_effects and linear_predictor(fitted.model) is None:
            raise NotImplementedError(
                "A request for the direct or the mediated path checks, on "
                "its own rows, that the evaluated terms carry the whole "
                "move of the linear predictor.  This model's linear "
                "predictor cannot be recovered, because it is frozen at "
                "its posterior values or not exposed by the graph, so "
                "there is nothing to check against and the path is not "
                "returned.  A total is still computed, with a warning."
            )
    mediators: tuple[ResolvedMediator, ...] = ()
    if reads.reads_mediators:
        mediators = select_mediators(
            registry,
            reads.mediators,
            induced_into=reads.induced_into,
            model_dims=fitted.model.dims,
        )
    return held_terms, mediators
