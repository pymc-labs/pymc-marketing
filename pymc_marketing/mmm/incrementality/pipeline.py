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
"""From scenarios to sample blocks to per-period results."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import CounterfactualScenarios, Estimand
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.periods import _carryover_cut
from pymc_marketing.mmm.incrementality.posterior import _channel_data_in_model_order
from pymc_marketing.mmm.incrementality.preparation import (
    PreparedEvaluation,
    _prepare_evaluation,
)
from pymc_marketing.mmm.incrementality.readouts import (
    PeriodReadout,
    PeriodTotal,
    ReadoutContext,
)
from pymc_marketing.mmm.incrementality.reducers import CentralTendency
from pymc_marketing.mmm.incrementality.reduction import (
    PeriodReduction,
    _compute_period_increments,
)
from pymc_marketing.mmm.incrementality.results import (
    PathReads,
    PeriodIncrements,
    PeriodResults,
)
from pymc_marketing.mmm.spend_reach import TemporalReach
from pymc_marketing.names.mmm import Dim, Var

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState

    from pymc_marketing.mmm.spend_reach import SpendReach


def _compute_increments[R](
    fitted: FittedState,
    *,
    scope: Estimand,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    include_carryover: bool,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    counterfactual_spend_factor: float,
    central_tendency: CentralTendency,
    readout: PeriodReadout[Any, R],
    validate_reach: Callable[[SpendReach], None] | None = None,
    posterior: xr.Dataset | None = None,
    validate_dedicated_rows: Callable[[bool], None] | None = None,
) -> PeriodIncrements[R]:
    """Shared machinery behind the per-channel and joint increments.

    Resolves which nodes the counterfactual reaches, compiles one batched
    evaluator for them, builds the scenarios, evaluates, and reduces each
    period.  The callers differ in ``scope`` and in how they lay the
    periods out.

    Parameters
    ----------
    scope : {"per_channel", "joint"}
        Whether to perturb channels one at a time or all together.
    frequency : Frequency
        Time aggregation frequency.
    start_date : str or pd.Timestamp, optional
        Start of the evaluation range.
    end_date : str or pd.Timestamp, optional
        End of the evaluation range.
    include_carryover : bool
        Whether to extend the evaluation window by the carryover length.
    num_samples : int or None
        Posterior subsample size.
    random_state : RandomState or Generator or None
        Seed for the subsample.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.
    central_tendency : {"median", "mean"}
        Central tendency of the differenced predictions.
    readout : PeriodReadout
        What each period is read out as: its increment per realization date
        (:class:`~pymc_marketing.mmm.incrementality.readouts.PeriodBand`), or its current and future value
        (:class:`~pymc_marketing.mmm.incrementality.readouts.PeriodCurrentFuture`).
    validate_reach : callable, optional
        Called with the measured :class:`~pymc_marketing.mmm.spend_reach.SpendReach`
        before any period is evaluated, so that a request the reach rules
        out fails before the expensive part rather than after it.
    posterior : xr.Dataset, optional
        A posterior the caller has already subsampled, used as is:
        ``num_samples`` and ``random_state`` are then ignored.  For a caller
        that needs the very same draws for a second computation, since
        drawing twice from a ``Generator`` gives two different subsets.
    validate_dedicated_rows : callable, optional
        Called with whether the model needs a dedicated counterfactual row
        per channel (a channel-dependent ``mu_effect``, or a media transform
        the probe measured to mix channels or could not measure), before
        any period is evaluated.  For results that only make sense when each
        channel's column depends on that channel's own spend alone.

    Returns
    -------
    PeriodIncrements
        Each period's increment in the original scale of the target, as
        *readout* read it out, with the windows, measured reach and date
        frequency they came from.

    Raises
    ------
    ValueError
        If an input is out of range, or the date frequency cannot be inferred.
    NotImplementedError
        If the link has no reducer, a channel-dependent ``mu_effect`` has
        not opted in, or the posterior holds a spend path fixed.
    """
    results = _compute_results(
        fitted,
        scope=scope,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        include_carryover=include_carryover,
        num_samples=num_samples,
        random_state=random_state,
        counterfactual_spend_factor=counterfactual_spend_factor,
        central_tendency=central_tendency,
        readout=readout,
        validate_reach=validate_reach,
        posterior=posterior,
        validate_dedicated_rows=validate_dedicated_rows,
    )
    return PeriodIncrements(
        periods=results.responses["total"],
        windows=results.windows,
        reach=results.reach,
        freq_offset=results.freq_offset,
    )


def _compute_results[R](
    fitted: FittedState,
    *,
    scope: Estimand,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    include_carryover: bool,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    counterfactual_spend_factor: float,
    central_tendency: CentralTendency,
    readout: PeriodReadout[Any, R],
    validate_reach: Callable[[SpendReach], None] | None = None,
    posterior: xr.Dataset | None = None,
    validate_dedicated_rows: Callable[[bool], None] | None = None,
    reads: PathReads = PathReads(),
) -> PeriodResults[R]:
    """Evaluate every period once and reduce it to everything a request reads.

    The evaluation behind every increment, ratio and mediator movement.
    One set of scenarios is evaluated block by block, and each block is
    reduced to the wanted paths and to the movement of the mediators read,
    so all of them come from the same draws and the same rows.

    A total (``reads`` left at its default) adds every term in one sum, in
    the order of the effects, and is checked by the probe.  A request for
    the direct or the mediated path also evaluates actual spend on each
    period's window and checks its accounting on its own rows; see
    :meth:`~pymc_marketing.mmm.incrementality.reduction._check_rows`.

    Parameters
    ----------
    scope, frequency, start_date, end_date, include_carryover, num_samples
        As in :meth:`_compute_increments`.
    random_state, counterfactual_spend_factor, central_tendency
        As in :meth:`_compute_increments`.
    validate_reach, posterior, validate_dedicated_rows
        As in :meth:`_compute_increments`.
    readout : PeriodReadout
        What each wanted path keeps of every period: its total
        (:class:`~pymc_marketing.mmm.incrementality.readouts.PeriodTotal`), or as in :meth:`_compute_increments`.  A
        mediator's movement is a total whatever the readout.
    reads : PathReads, optional
        The paths to reduce and the mediators to read.

    Returns
    -------
    PeriodResults
        Per wanted path and per mediator, each period's result.

    Raises
    ------
    ValueError
        As in :meth:`~pymc_marketing.mmm.incrementality.preparation._prepare_evaluation`; or, for a path request, if an
        accounted term takes another value on a window than on the full
        date axis with spend unchanged.
    NotImplementedError
        As in :meth:`~pymc_marketing.mmm.incrementality.preparation._prepare_evaluation`; or, for a path request, if the
        accounted terms do not reproduce the predictor's move on a row.
    """
    prepared = _prepare_evaluation(
        fitted,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        num_samples=num_samples,
        random_state=random_state,
        central_tendency=central_tendency,
        counterfactual_spend_factor=counterfactual_spend_factor,
        include_carryover=include_carryover,
        validate_reach=validate_reach,
        posterior=posterior,
        reads=reads,
    )
    # The evaluator is held until the increments it was leased for are
    # computed, and returned also when that raises.
    try:
        probed = prepared.probed
        needs_dedicated_rows = _needs_dedicated_rows(prepared, scope=scope)
        if validate_dedicated_rows is not None:
            validate_dedicated_rows(needs_dedicated_rows)
        channel_axis = (
            _channel_axis(probed.channel_data_dims) if needs_dedicated_rows else None
        )
        # A path request compares every row with actual spend evaluated on
        # the same window.  A model without mu_effects evaluates no
        # predictor, and has nothing to compare: spend reaches its mean
        # through channel_contribution alone.  A mediator is compared with
        # itself in the same way, in a model with a predictor or without.
        check_rows = reads.is_path and probed.has_predictor
        scenarios = prepared.windows.build_scenarios(
            baseline_array=probed.baseline_array,
            counterfactual_spend_factor=counterfactual_spend_factor,
            dtype=probed.evaluator.channel_dtype,
            channel_axis=channel_axis,
            n_channels=len(fitted.model.channel_columns),
            estimand=scope,
            factual_rows=check_rows or bool(prepared.mediators),
        )
        reduction = PeriodReduction(
            scope=scope,
            wanted=reads.wanted,
            held_terms=prepared.held_terms,
            mediators=prepared.mediators,
            effect_names=probed.effect_names,
            counterfactual_spend_factor=counterfactual_spend_factor,
            dedicated_channel_rows=channel_axis is not None,
            model_coords=_model_coords(fitted),
            custom_dims=tuple(fitted.model.dims),
            non_date_dims=probed.evaluator.non_date_dims,
            readout=readout,
            context=_readout_context(fitted, prepared),
            check_rows=check_rows,
        )
        finished = _finish_periods(
            _reduce_in_sample_blocks(prepared, scenarios, reduction),
            prepared,
            reduction,
        )
        return PeriodResults(
            responses={name: finished[name] for name in reads.wanted},
            movements={
                mediator.name: finished[mediator.name]
                for mediator in prepared.mediators
            },
            windows=prepared.windows,
            reach=probed.reach,
            freq_offset=prepared.freq_offset,
            start=prepared.start_ts,
            end=prepared.end_ts,
            held_terms=prepared.held_terms,
            mediators=prepared.mediators,
            # A path is verified on its rows, or has nothing to verify.  A
            # total is verified when the probe compared, and a model
            # without mu_effects has no other route to compare against.
            accounting_verified=(
                reads.is_path or probed.compared or not fitted.model.mu_effects
            ),
            complete=(
                _complete_marks(
                    fitted, prepared, reads=reads, include_carryover=include_carryover
                )
                if prepared.mediators
                else None
            ),
        )
    finally:
        prepared.release()


def _needs_dedicated_rows(prepared: PreparedEvaluation, *, scope: Estimand) -> bool:
    """Whether every channel needs a counterfactual row of its own.

    Two ways a per-channel column can stop being channel m's unilateral
    counterfactual.  An effect can mix channels before reaching the
    response, so no per-channel column survives at all.  Failing that, the
    media transform itself can mix them -- ``forward_pass`` hands the
    saturation the whole (date, channel) tensor, so a shared denominator is
    expressible -- which is measured rather than assumed away, and only
    where a per-channel column is going to be read: the joint estimand sums
    over channels either way, and with effects the per-channel scenarios
    are already being built.  A mediator has no column per channel to read
    at all, so its per-channel movement needs each channel's own
    counterfactual in every model, separable or not.

    Parameters
    ----------
    prepared : PreparedEvaluation
        The request's evaluation, with its effects, mediators and probe.
    scope : {"per_channel", "joint"}
        Whether each channel is moved on its own.

    Returns
    -------
    bool
        True when the scenarios need a row per (period, channel).
    """
    if prepared.effects:
        return True
    if scope != "per_channel":
        return False
    probed = prepared.probed
    return bool(prepared.mediators) or probed.probe.mixes_channels(
        non_date_dims=probed.evaluator.non_date_dims
    )


def _channel_axis(channel_data_dims: Sequence[str]) -> int:
    """Return where ``channel`` sits among the non-date axes of ``channel_data``.

    It is not always the first: a panel model lays ``channel_data`` out as
    ``(date, *custom_dims, channel)``.
    """
    return [dim for dim in channel_data_dims if dim != Dim.DATE].index(Dim.CHANNEL)


def _model_coords(fitted: FittedState) -> dict[str, np.ndarray]:
    """Return the ``channel`` and custom-dim labels in the model's order.

    The evaluator computes every node in that order, so a change in the
    linear predictor is labelled with these coordinates.
    """
    channel_data = _channel_data_in_model_order(fitted)
    return {
        dim: channel_data.coords[dim].values
        for dim in [Dim.CHANNEL, *fitted.model.dims]
    }


def _reduce_in_sample_blocks(
    prepared: PreparedEvaluation,
    scenarios: CounterfactualScenarios,
    reduction: PeriodReduction,
) -> dict[str, list[list[tuple[Mapping[str, slice], Any]]]]:
    """Evaluate the scenarios a block of samples at a time and reduce each block.

    Each block is reduced before the next is evaluated, so at most one
    block of the counterfactual is held.  The iterator is closed on the way
    out, so even after an error the evaluator is bound to the request's
    draws again, as ``iter_counterfactual`` promises.  The cache does not
    rely on that: :meth:`~pymc_marketing.mmm.incrementality.preparation._probe_reach` rebinds on every hit.

    Parameters
    ----------
    prepared : PreparedEvaluation
        The request's evaluation.
    scenarios : CounterfactualScenarios
        The rows to evaluate.
    reduction : PeriodReduction
        What each period is reduced to.

    Returns
    -------
    dict
        Per result name and period, each block's positions in the posterior
        and what the request's readout holds of it (a mediator's movement
        as it is).
    """
    probed = prepared.probed
    windows = prepared.windows
    labels = {dim: prepared.posterior[dim].values for dim in ("chain", "draw")}
    per_period: dict[str, list[list[tuple[Mapping[str, slice], Any]]]] = {
        name: [[] for _ in windows.windows] for name in reduction.result_names
    }
    with closing(
        probed.evaluator.iter_counterfactual(
            scenarios, windows=windows, outputs=probed.windowed_outputs
        )
    ) as blocks:
        for block in blocks:
            # A slice, so the baseline's share of the block is a view.
            samples = block.samples
            periods = _compute_period_increments(
                windows=windows,
                scenarios=scenarios,
                baseline={
                    name: values[samples] for name, values in probed.baseline.items()
                },
                counterfactual=block.outputs,
                labels={dim: labels[dim][s] for dim, s in block.isel.items()},
                reducer=(
                    None
                    if prepared.reducer is None
                    else prepared.reducer.for_samples(samples)
                ),
                reduction=reduction,
            )
            for name, results in periods.items():
                for parts, result in zip(per_period[name], results, strict=True):
                    parts.append((block.isel, result))
            del block, periods
    return per_period


def _readout_context(
    fitted: FittedState, prepared: PreparedEvaluation
) -> ReadoutContext:
    """Return what every period of a request is labelled with.

    Parameters
    ----------
    prepared : PreparedEvaluation
        The request's evaluation, with its probe and date frequency.

    Returns
    -------
    ReadoutContext
        The fitted dates, the order callers see the custom dims in, how far
        a period's carryover is known to land, and the date frequency.
    """
    probed = prepared.probed
    # Each period goes back to the order of ``constant_data``, which is the
    # order callers see.
    data_order = fitted.data.get_channel_data()
    return ReadoutContext(
        dates=fitted.data.dates,
        reported_order={
            dim: data_order.coords[dim].values for dim in fitted.model.dims
        },
        # How far past a period's last spend date its carryover is known to
        # land: the measured horizon under a window, a lower bound on the
        # full axis.  Where no probe could be placed nothing was measured,
        # and this is the kernel's lags alone: a declared carryover can
        # overstate the reach, which a lower bound must not.
        tail_lags=TemporalReach.longest_bounded_lag(
            probed.reach.measured.values(), floor=probed.trailing_lags
        ),
        freq_offset=prepared.freq_offset,
    )


def _finish_periods(
    per_period: dict[str, list[list[tuple[Mapping[str, slice], Any]]]],
    prepared: PreparedEvaluation,
    reduction: PeriodReduction,
) -> dict[str, list[Any]]:
    """Join each period's blocks and read the period out as callers see it.

    Each period's blocks are released once joined, so the joined results
    and the blocks are not both held in full.  What depends on the period
    alone is done once, on the joined result.

    Parameters
    ----------
    per_period : dict
        What :meth:`_reduce_in_sample_blocks` returned.  Emptied as it is
        read.
    prepared : PreparedEvaluation
        The request's evaluation.
    reduction : PeriodReduction
        What every period was reduced to: a wanted path is read out by
        its readout, a mediator's movement as a total.

    Returns
    -------
    dict
        Per result name, one result per period, in period order.
    """
    finished: dict[str, list[Any]] = {name: [] for name in per_period}
    for name, periods in per_period.items():
        # The names besides the wanted paths are the mediators read, and a
        # mediator's movement is a total whatever the request's readout.
        readout = reduction.readout if name in reduction.wanted else PeriodTotal()
        for idx, window in enumerate(prepared.windows.windows):
            finished[name].append(
                readout.finish_period(
                    _join_sample_blocks(periods[idx]),
                    window=window,
                    context=reduction.context,
                )
            )
            periods[idx] = []
    return finished


def _carryover_lags(
    nodes: Sequence[str],
    reach: SpendReach,
    *,
    kernel_lags: int,
    declared_lags: Mapping[str, int | None],
    reads_response: bool,
) -> int | None:
    """Return how far past a period's last spend date the carryover of *nodes* lands.

    The last lag the probe measured each node to move at.  A declared full
    axis changes how a period is evaluated and not these measurements.  The
    kernel's own trailing lags are the floor for a response.  Where no
    probe could be placed nothing was measured, and each node's declaration
    stands in: the kernel's lags plus the carryover declared for it.  A
    node nothing is declared for has no bound.

    Parameters
    ----------
    nodes : sequence of str
        The evaluated nodes the request reads.
    reach : SpendReach
        What the probe measured.
    kernel_lags : int
        Lags after a spend date that the model's adstock kernel reaches.
    declared_lags : mapping of str to int or None
        Per node, the carryover declared for it beyond the model's own
        adstock, or ``None`` where nothing is.  Read only for a node the
        probe did not measure.
    reads_response : bool
        Whether the request reads the response, which the kernel always
        reaches.

    Returns
    -------
    int or None
        The number of lags, or ``None`` when no period can be vouched for:
        a node the probe found still moving at the end of the axis, or
        before the perturbed date, has no last lag, and neither has a node
        nothing was measured or declared for.
    """
    measured = [reach.measured[node] for node in nodes if node in reach.measured]
    if any(node.requires_full_axis for node in measured):
        return None
    lags = max((node.max_lag for node in measured), default=0)
    if reads_response:
        lags = max(lags, kernel_lags)
    for node in nodes:
        if node in reach.measured:
            continue
        declared = declared_lags.get(node)
        if declared is None:
            return None
        lags = max(lags, kernel_lags + declared)
    return lags


def _complete_marks(
    fitted: FittedState,
    prepared: PreparedEvaluation,
    *,
    reads: PathReads,
    include_carryover: bool,
) -> list[bool]:
    """Mark, per period, whether the dates it sums hold all of its carryover.

    Parameters
    ----------
    prepared : PreparedEvaluation
        The evaluation of a request that reads a mediator.
    reads : PathReads
        What the request reads.
    include_carryover : bool
        Without carryover, a period sums only its own dates by definition,
        and every period is complete.

    Returns
    -------
    list of bool
        One mark per period; see :meth:`~pymc_marketing.mmm.incrementality.periods._carryover_cut`.
    """
    probed = prepared.probed
    # What the channel-dependent effects declare beyond the model's own
    # adstock, the widest of them.  More than a node upstream of an
    # effect's own adstock reaches, which for a mark that vouches for a
    # period is the safer error.  A mediator node is also bounded by what
    # the effects that declare it declare, also one whose own term does
    # not read spend and so is in no reach, and by nothing when none of
    # them declares anything.
    effects_declare = probed.reach.effective_l_max - fitted.model.adstock.l_max
    declared_lags: dict[str, int | None] = {}
    if reads.wanted:
        declared_lags |= dict.fromkeys(
            (Var.CHANNEL_CONTRIBUTION, *probed.effect_names), effects_declare
        )
    for mediator in prepared.mediators:
        own = mediator.declared_carryover_lags
        declared_lags[mediator.variable] = (
            None if own is None else max(own, effects_declare)
        )
    lags = _carryover_lags(
        list(declared_lags),
        probed.reach,
        kernel_lags=probed.trailing_lags,
        declared_lags=declared_lags,
        reads_response=bool(reads.wanted),
    )
    return [
        not include_carryover
        or (
            lags is not None
            and not _carryover_cut(
                window=window,
                dates=fitted.data.dates,
                lags=lags,
                freq_offset=prepared.freq_offset,
            )
        )
        for window in prepared.windows.windows
    ]


def _join_sample_blocks[B: (xr.DataArray, xr.Dataset)](
    blocks: Sequence[tuple[Mapping[str, slice], B]],
) -> B:
    """Join one period's result over the sample blocks it was computed in.

    Parameters
    ----------
    blocks : sequence of (isel, xr.DataArray or xr.Dataset)
        Each block's positions in the posterior and its result, in the
        chain-major order :meth:`CounterfactualEvaluator.iter_counterfactual`
        yields them: runs of whole chains, or runs of draws within a chain.

    Returns
    -------
    xr.DataArray or xr.Dataset
        The blocks joined over ``draw`` within a chain, then over ``chain``.
        Each block carries its own ``chain`` and ``draw`` labels, so the
        result keeps the posterior's.
    """
    if len(blocks) == 1:
        return blocks[0][1]
    # Blocks are disjoint and agree on every other dim by construction.
    join = partial(xr.concat, join="exact", coords="minimal", compat="override")
    chains = [
        join([result for _, result in run], dim="draw")
        for _, run in groupby(blocks, key=lambda block: block[0]["chain"])
    ]
    return join(chains, dim="chain")
