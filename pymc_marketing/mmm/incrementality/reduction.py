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
"""One period, one block of samples: path deltas and accounting checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.mmm.counterfactual import (
    CounterfactualScenarios,
    Estimand,
    EvaluationWindows,
)
from pymc_marketing.mmm.estimand_label import PathEffect
from pymc_marketing.mmm.incrementality.readouts import PeriodReadout, ReadoutContext
from pymc_marketing.mmm.incrementality.reducers import IncrementalReducer
from pymc_marketing.mmm.mediation import ResolvedMediator
from pymc_marketing.mmm.spend_reach import (
    ProbeStatistics,
    SpendProbe,
    completeness_tolerance,
    unattributed_path_error,
)
from pymc_marketing.names.mmm import Dim, Var

if TYPE_CHECKING:
    from pymc_marketing.mmm.counterfactual import PeriodWindow


@dataclass(frozen=True)
class PathDeltas:
    """A change in the linear predictor, split by what a direct effect keeps.

    Parameters
    ----------
    kept : xr.DataArray
        The move of ``channel_contribution`` and of every effect term that is
        not held: the move of the linear predictor with spend changed and the
        mediators kept at the value they have under actual spend.
    released : xr.DataArray or None
        The further move once the mediators are released: the move of the held
        mediator terms.  ``None`` when nothing is held, so that a total adds its
        terms in one order and never adds a zero.
    """

    kept: xr.DataArray
    released: xr.DataArray | None


@dataclass(frozen=True)
class PeriodReduction:
    """What every period of one request is reduced to, fixed before the first block.

    Parameters
    ----------
    scope : {"per_channel", "joint"}
        ``"per_channel"`` moves one channel at a time and keeps a ``channel``
        dimension; ``"joint"`` moves all channels together.
    wanted : tuple of {"total", "direct", "mediated"}
        The paths to reduce.  ``"direct"`` reduces the move of the terms that
        are not held, ``"mediated"`` the further move of the held ones on top
        of it, and ``"total"`` both together.
    held_terms : tuple of str
        The effect terms a direct effect holds at their factual value.
    mediators : tuple of ResolvedMediator
        The mediator nodes whose movement over each period is read.
    effect_names : tuple of str
        Contribution variables of the included effects, a subset of the
        evaluated nodes.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend, which sets the sign.
    dedicated_channel_rows : bool
        Whether the scenarios hold a row per (period, channel), each moving
        that channel alone.  A dedicated row's whole ``channel_contribution``
        move belongs to the moved channel, while a shared all-channels row has
        to be read column by column, since summing it would hand every channel
        the joint move.
    model_coords : mapping
        ``channel`` and custom-dim coordinates in the model's label order, the
        order the evaluator computed every node in.
    custom_dims : tuple of str
        The model's dimensions besides ``date`` and ``channel``.
    non_date_dims : mapping
        Per evaluated node, its dimensions with ``date`` removed.
    readout : PeriodReadout
        What each wanted path keeps of every period.  A mediator's movement
        is always a total.
    context : ReadoutContext
        What every period of the request is labelled with.
    check_rows : bool
        Check on every row that the accounted terms carry the predictor's
        whole move; see :func:`~pymc_marketing.mmm.incrementality.reduction._check_rows`.  Needs the factual
        rows in the scenarios.
    """

    scope: Estimand
    wanted: tuple[PathEffect, ...]
    held_terms: tuple[str, ...]
    mediators: tuple[ResolvedMediator, ...]
    effect_names: tuple[str, ...]
    counterfactual_spend_factor: float
    dedicated_channel_rows: bool
    model_coords: Mapping[str, np.ndarray]
    custom_dims: tuple[str, ...]
    non_date_dims: Mapping[str, tuple[str, ...]]
    readout: PeriodReadout
    context: ReadoutContext
    check_rows: bool

    @property
    def per_channel(self) -> bool:
        """Whether each channel is moved on its own."""
        return self.scope == "per_channel"

    @property
    def raised(self) -> bool:
        """Whether spend is raised, so a result is counterfactual minus actual."""
        return self.counterfactual_spend_factor > 1.0

    @property
    def channels(self) -> list:
        """The channel labels, in the order the evaluator computed them."""
        return self.model_coords[Dim.CHANNEL].tolist()

    @property
    def out_dims(self) -> list[str]:
        """The dimensions of a result besides the samples and the date."""
        if self.per_channel:
            return [Dim.CHANNEL, *self.custom_dims]
        return list(self.custom_dims)

    @property
    def result_names(self) -> tuple[str, ...]:
        """The wanted paths, then the declared names of the mediators read."""
        return (*self.wanted, *(mediator.name for mediator in self.mediators))

    @property
    def row_slices(self) -> list[tuple[int | None, int | None]]:
        """The scenario key and the ``channel_contribution`` column of each output slice.

        The joint estimand reads one scenario and sums the channel dimension
        away.  The per-channel one reads its own scenario per channel, and
        sums that too whenever the scenario moved that channel alone; see the
        ``channel`` of :func:`~pymc_marketing.mmm.incrementality.reduction._path_deltas` for why the two
        cases differ.
        """
        if not self.per_channel:
            return [(None, None)]
        return [
            (idx, None if self.dedicated_channel_rows else idx)
            for idx in range(len(self.channels))
        ]


def _path_deltas(
    row: int,
    cf_slice: slice,
    window_dates: pd.DatetimeIndex,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
    non_date_dims: Mapping[str, tuple[str, ...]],
    coords: Mapping[str, np.ndarray],
    effect_names: Sequence[str],
    channel: int | None,
    held_terms: Sequence[str] = (),
) -> PathDeltas:
    r"""Change in the linear predictor over one period's evaluation window.

    The counterfactual reaches :math:`\mu` through ``channel_contribution``
    and through every included effect, and :math:`\mu` is their *sum*, so
    the perturbation is the sum of their perturbations:

    .. math::

        \Delta \mu_t = \Delta v_{t,m} + \sum_j \Delta e_{t,j}

    This is what keeps the :class:`~pymc_marketing.mmm.incrementality.reducers.IncrementalReducer` hierarchy out of the
    mediation problem entirely.  A reducer converts a change in the linear
    predictor into a change in the response; it does not care how many nodes
    that change was collected from.

    Parameters
    ----------
    row : int
        Row of the counterfactual predictions to read, from
        :attr:`CounterfactualScenarios.rows`.
    cf_slice : slice
        The evaluation dates' positions in the padded window, from
        :attr:`~pymc_marketing.mmm.counterfactual.PeriodWindow.window_eval_slice`.
    window_dates : pd.DatetimeIndex
        The same dates as labels, from
        :attr:`~pymc_marketing.mmm.counterfactual.PeriodWindow.eval_dates`, so
        the reducer can align a baseline response by label.  Coming from one
        place is what makes them the same dates: derived separately, their
        agreement would rest on two expressions being kept in step.
    baseline : dict
        Per response variable, unperturbed predictions already restricted to
        the evaluation dates, shape ``(n_samples, n_eval_dates, *non_date_dims)``.
        Read through basic indexing, as is the counterfactual, so both sides
        of each difference are views and the difference is the only array
        made.
    counterfactual : dict
        Per response variable, predictions per scenario, shape
        ``(n_scenarios, n_samples, max_window, *non_date_dims)``.
    non_date_dims : dict
        Per response variable, its dimensions with ``date`` removed.
    coords : mapping
        The labels of the non-date dimensions in the order the evaluator
        computed them, the model's.  The change carries them so that xarray
        pairs it with each reducer input by label: the target scale,
        ``mu_original_scale`` and the mean-scale correction are read from
        ``idata`` in whatever order it stores them.  A dimension without an
        entry stays unlabeled.
    effect_names : sequence of str
        The included effects' contribution variables.  Passed in rather than
        read off the other arguments' keys, which also carry nodes evaluated
        for other reasons -- the linear predictor is evaluated to check the
        increment is complete and must not be added into it.
    channel : int or None
        Column of ``channel_contribution`` to read, or ``None`` to sum the
        channel dimension away.  A column is read only when *row* is a
        **shared** all-channels perturbation whose other columns answer for
        other channels; that is the separable case, where the untouched
        columns of a channel's own counterfactual are exactly unmoved and
        summing would return the joint delta instead.  When *row* is a
        perturbation of one channel alone -- the mediated case, and the
        measured-mixing one -- the whole delta belongs to that channel,
        including the movement it caused in the other columns, so the sum is
        what the unilateral estimand asks for.  Only the column read is
        differenced: the other columns' change is neither computed nor kept
        alive by a view of one column.
    held_terms : sequence of str, default ()
        The effects' contribution variables a direct effect holds at their
        factual value.  Their perturbations are collected apart.

    Returns
    -------
    PathDeltas
        ``kept`` is :math:`\Delta v_{t,m}` plus the perturbation of every
        effect that is not held, with dimensions
        ``("sample", "date", *custom_dims)`` and labeled with *coords*.
        ``released`` is the sum of the held effects' perturbations, or
        ``None`` when nothing is held.  With nothing held ``kept`` adds
        every term in the order of *effect_names*.  The order is part of
        the result: regrouping the terms changes the last bits of the sum.
    """

    def delta(name: str, column: int | None = None) -> xr.DataArray:
        dims = non_date_dims[name]
        cf_index: tuple = (row, slice(None), cf_slice)
        baseline_index: tuple = (slice(None), slice(None))
        if column is not None:
            to_channel = (slice(None),) * dims.index(Dim.CHANNEL)
            cf_index = (*cf_index, *to_channel, column)
            baseline_index = (*baseline_index, *to_channel, column)
            dims = tuple(dim for dim in dims if dim != Dim.CHANNEL)
        return xr.DataArray(
            counterfactual[name][cf_index] - baseline[name][baseline_index],
            dims=("sample", Dim.DATE, *dims),
            coords={
                Dim.DATE: window_dates,
                **{dim: coords[dim] for dim in dims if dim in coords},
            },
        )

    kept = delta(Var.CHANNEL_CONTRIBUTION, channel)
    if channel is None:
        kept = kept.sum(dim=Dim.CHANNEL)
    released = None
    for name in effect_names:
        # xarray aligns by name, so an effect carrying only a subset of
        # the model's dimensions broadcasts without any reshaping here.
        if name in held_terms:
            released = delta(name) if released is None else released + delta(name)
        else:
            kept = kept + delta(name)
    return PathDeltas(kept=kept, released=released)


def _compute_period_increments(
    windows: EvaluationWindows,
    scenarios: CounterfactualScenarios,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
    labels: Mapping[str, np.ndarray],
    reducer: IncrementalReducer | None,
    reduction: PeriodReduction,
) -> dict[str, list[Any]]:
    """Compute each period's results on one block of samples.

    For each period, checks what the request has to check on its rows,
    reduces the wanted paths (:meth:`_path_increments`), has the request's
    readout reduce each path to what it holds of the block
    (:meth:`PeriodReadout.reduce_block <pymc_marketing.mmm.incrementality.readouts.PeriodReadout.reduce_block>`),
    and reads the mediators' movement (:meth:`_mediator_movement`).
    Everything that depends on the period alone, such as the dates past
    the fitted axis and the order of the custom dims, is left to the
    readout's :meth:`PeriodReadout.finish_period
    <pymc_marketing.mmm.incrementality.readouts.PeriodReadout.finish_period>`, so that it runs once per
    period rather than once per block.

    Parameters
    ----------
    windows : EvaluationWindows
        The per-period windows the scenarios were built for.  They own the
        evaluation dates, so this method neither knows nor recomputes the
        carry-out length.
    scenarios : CounterfactualScenarios
        Scenario bookkeeping, used to find the row belonging to each
        (period, perturbation) pair.
    baseline : mapping
        Per evaluated node, predictions on actual data over the full date
        axis, for the block's samples.
    counterfactual : mapping
        Per evaluated node, predictions per scenario.
    labels : mapping
        ``chain`` and ``draw`` coordinates of the block's samples, in the
        evaluator's chain-major order.
    reducer : IncrementalReducer or None
        Link-specific reduction from a change in the linear predictor to a
        response-scale increment, restricted to the block.  ``None`` for a
        request that wants no path.
    reduction : PeriodReduction
        What every period is reduced to.

    Returns
    -------
    dict
        Per wanted path and per mediator name, one result per period, in
        period order.  A path is in original scale, as the readout holds
        it, from an increment with dims ``(chain, draw, *out_dims)``, or
        ``(chain, draw, realization_date, *out_dims)`` over the period's
        evaluated dates for a readout that keeps them.  A mediator's
        movement is in its reported units, summed over the evaluated dates,
        with the dimensions among ``out_dims`` that the node has.
    """
    results: dict[str, list[Any]] = {name: [] for name in reduction.result_names}
    row_slices = reduction.row_slices
    for period_idx, window in enumerate(windows.windows):
        # The same evaluation dates on both sides of the difference, in the
        # same order: ``eval_slice`` reads them out of the full-axis baseline
        # and ``window_eval_slice`` out of the padded counterfactual window,
        # both as views.  Both come from the window itself, so there is no
        # second expression to keep in step with the first.  The views share
        # memory with the full-axis baseline every later period reads, so
        # nothing may write into them in place.
        period_baseline = {
            name: values[:, window.eval_slice] for name, values in baseline.items()
        }
        cf_slice = window.window_eval_slice
        rows = [scenarios.rows[(period_idx, key)] for key, _ in row_slices]
        # A period with no fitted date in its window has nothing evaluated to
        # compare.  Wider than ``moves_spend`` on purpose: a period that moves
        # no spend still has its rows checked, which is what tells rounding
        # apart from a term that takes another value on the window.
        evaluated = len(window.eval_dates) > 0
        # A period with no fitted date of its own scales no spend, so every
        # scenario of it is the factual spend and every result is zero.  The
        # difference below is zero only to rounding, since the window and the
        # full-axis baseline are evaluated at different shapes: future would
        # be a residue and its share 1.0 where the closed form has NaN.
        moves_spend = window.target_offsets.size > 0

        if reduction.check_rows and evaluated:
            _check_rows(
                rows=sorted(set(rows)),
                factual_row=scenarios.factual_rows[period_idx],
                cf_slice=cf_slice,
                baseline=period_baseline,
                counterfactual=counterfactual,
                non_date_dims=reduction.non_date_dims,
                accounted=(Var.CHANNEL_CONTRIBUTION, *reduction.effect_names),
            )
        if reduction.wanted:
            increments = _path_increments(
                rows=rows,
                window=window,
                cf_slice=cf_slice,
                baseline=period_baseline,
                counterfactual=counterfactual,
                # A request that wants a path always comes with its reducer.
                reducer=cast(IncrementalReducer, reducer),
                reduction=reduction,
            )
            for path, increment in increments.items():
                unflattened = _unflatten_samples(
                    increment,
                    reduction.out_dims,
                    labels,
                    window.eval_dates if Dim.DATE in increment.dims else None,
                )
                # Zeroed before the readout reduces it, so what the readout
                # holds of such a period is zero too.
                results[path].append(
                    reduction.readout.reduce_block(
                        unflattened if moves_spend else xr.zeros_like(unflattened),
                        window=window,
                        context=reduction.context,
                    )
                )

        if reduction.mediators and evaluated:
            _check_mediators_on_window(
                mediators=reduction.mediators,
                rows=sorted(set(rows)),
                factual_row=scenarios.factual_rows[period_idx],
                cf_slice=cf_slice,
                baseline=period_baseline,
                counterfactual=counterfactual,
            )
        for mediator in reduction.mediators:
            movement = _mediator_movement(
                mediator,
                rows=rows,
                cf_slice=cf_slice,
                baseline=period_baseline,
                counterfactual=counterfactual,
                labels=labels,
                reduction=reduction,
            )
            results[mediator.name].append(
                movement if moves_spend else xr.zeros_like(movement)
            )
    return results


def _stack_channel_rows(
    parts: Sequence[xr.DataArray], reduction: PeriodReduction
) -> xr.DataArray:
    """Stack one array per channel row along ``channel``, or pass the joint row through.

    The labels are the evaluator's.  The reducer's inputs come from
    ``idata`` in whatever order it stores them, and xarray pairs them with
    the change by label, so the result takes its labels from the reduced
    increment itself, never by position.
    """
    if not reduction.per_channel:
        return parts[0]
    return xr.concat(parts, dim=Dim.CHANNEL).assign_coords(channel=reduction.channels)


def _unflatten_samples(
    values: xr.DataArray,
    dims: Sequence[str],
    labels: Mapping[str, np.ndarray],
    realization_dates: pd.DatetimeIndex | None = None,
) -> xr.DataArray:
    """Reshape the flattened ``sample`` axis to ``(chain, draw)``.

    Parameters
    ----------
    values : xr.DataArray
        Dims ``("sample", [date,] *dims)``, with ``sample`` the chain-major
        flattening of ``(chain, draw)``.
    dims : sequence of str
        The dimensions after ``sample`` and the date.
    labels : mapping
        ``chain`` and ``draw`` coordinates of the samples.
    realization_dates : pd.DatetimeIndex, optional
        The labels of a per-date band's date axis, which becomes
        ``realization_date``.  ``None`` for a result with no date axis.

    Returns
    -------
    xr.DataArray
        Dims ``("chain", "draw", [realization_date,] *dims)``.  A labeled
        product keeps its first operand's order, which may be the reducer
        input's, so the labels of *dims* are read off *values*.
    """
    reshaped = values.values.reshape(
        len(labels["chain"]), len(labels["draw"]), *values.shape[1:]
    )
    coords: dict = {
        "chain": labels["chain"],
        "draw": labels["draw"],
        **{dim: values.coords[dim].values for dim in dims},
    }
    if realization_dates is None:
        return xr.DataArray(reshaped, dims=("chain", "draw", *dims), coords=coords)
    return xr.DataArray(
        reshaped,
        dims=("chain", "draw", "realization_date", *dims),
        coords={**coords, "realization_date": realization_dates},
    )


def _reduce_move(
    reducer: IncrementalReducer,
    delta: xr.DataArray,
    reduction: PeriodReduction,
    base: xr.DataArray | None = None,
) -> xr.DataArray:
    """Reduce a change in the linear predictor to a signed response-scale increment.

    Above a spend factor of one the result is counterfactual minus actual,
    and at or below one it is actual minus counterfactual.  The request's
    readout decides whether the per-date term is kept; if it is, ``date``
    rides along by name, so the reshape threads it like any other dim.

    Parameters
    ----------
    reducer : IncrementalReducer
        The link's reduction, restricted to the block.
    delta : xr.DataArray
        The change to reduce.
    reduction : PeriodReduction
        What the period is reduced to.
    base : xr.DataArray, optional
        A change in place on both sides of the difference.  Passed only for
        the mediated part, so that a reducer written before ``base``
        existed still answers a total.

    Returns
    -------
    xr.DataArray
        Dims ``("sample", [date,] *out_dims)``, listed in full, so a
        dimension the reducer brings in raises.
    """
    increment = reduction.readout.reduce_move(reducer, delta, base=base)
    date_dims = (Dim.DATE,) if Dim.DATE in increment.dims else ()
    increment = increment.transpose("sample", *date_dims, *reduction.out_dims)
    return increment if reduction.raised else -increment


def _path_increments(
    *,
    rows: Sequence[int],
    window: PeriodWindow,
    cf_slice: slice,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
    reducer: IncrementalReducer,
    reduction: PeriodReduction,
) -> dict[PathEffect, xr.DataArray]:
    """Reduce one period's change in the linear predictor to every wanted path.

    Parameters
    ----------
    rows : sequence of int
        The period's scenario row per output slice; see
        :attr:`PeriodReduction.row_slices`.
    window : PeriodWindow
        The period's window.
    cf_slice : slice
        The evaluated dates' positions in the padded window.
    baseline : mapping
        Per node, the full-axis baseline on the evaluated dates.
    counterfactual : mapping
        Per node, every row's evaluation on the block's samples.
    reducer : IncrementalReducer
        The link's reduction, restricted to the block.
    reduction : PeriodReduction
        What the period is reduced to.

    Returns
    -------
    dict
        Per wanted path, the signed increment with dims
        ``("sample", [date,] *out_dims)``.
    """
    deltas = [
        _path_deltas(
            row=row,
            cf_slice=cf_slice,
            window_dates=window.eval_dates,
            baseline=baseline,
            counterfactual=counterfactual,
            non_date_dims=reduction.non_date_dims,
            coords=reduction.model_coords,
            effect_names=reduction.effect_names,
            channel=channel,
            held_terms=reduction.held_terms,
        )
        for row, (_, channel) in zip(rows, reduction.row_slices, strict=True)
    ]
    kept = _stack_channel_rows([delta.kept for delta in deltas], reduction)
    released = None
    if deltas[0].released is not None:
        # An effect's term may lack a dimension the kept move has.
        released = _stack_channel_rows(
            [cast(xr.DataArray, delta.released) for delta in deltas], reduction
        ).broadcast_like(kept)
    return _reduce_paths(kept, released, reducer, reduction)


def _reduce_paths(
    kept: xr.DataArray,
    released: xr.DataArray | None,
    reducer: IncrementalReducer,
    reduction: PeriodReduction,
) -> dict[PathEffect, xr.DataArray]:
    """Reduce the kept and the released move to the wanted paths.

    ``"direct"`` is the kept move, ``"mediated"`` the released move on top
    of it, and ``"total"`` both.  The mediated part has its own reduction,
    not the total less the direct part, which loses digits when the two are
    close.  The kept move is reduced once: it is the direct part, and with
    nothing held also the total and the template of a mediated part that
    is zero.

    Parameters
    ----------
    kept : xr.DataArray
        The move of ``channel_contribution`` and of every term not held.
    released : xr.DataArray or None
        The move of the held terms, or ``None`` when nothing is held.
    reducer : IncrementalReducer
        The link's reduction, restricted to the block.
    reduction : PeriodReduction
        What the period is reduced to.

    Returns
    -------
    dict
        Per wanted path, in the order wanted, the signed increment.
    """
    increments: dict[PathEffect, xr.DataArray] = {}
    kept_increment: xr.DataArray | None = None
    for path in reduction.wanted:
        if released is not None and path == "mediated":
            increment = _reduce_move(reducer, released, reduction, base=kept)
        elif released is not None and path == "total":
            increment = _reduce_move(reducer, kept + released, reduction)
        elif kept_increment is None:
            kept_increment = increment = _reduce_move(reducer, kept, reduction)
        else:
            increment = kept_increment.copy()
        if released is None and path == "mediated":
            increment = xr.zeros_like(increment)
        increments[path] = increment
    return increments


def _mediator_movement(
    mediator: ResolvedMediator,
    *,
    rows: Sequence[int],
    cf_slice: slice,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
    labels: Mapping[str, np.ndarray],
    reduction: PeriodReduction,
) -> xr.DataArray:
    """Sum how far one period's counterfactual moves a mediator node.

    Parameters
    ----------
    mediator : ResolvedMediator
        The node, with the scale it is reported in.
    rows : sequence of int
        The period's scenario row per output slice.
    cf_slice : slice
        The evaluated dates' positions in the padded window.
    baseline : mapping
        Per node, the full-axis baseline on the evaluated dates.
    counterfactual : mapping
        Per node, every row's evaluation on the block's samples.
    labels : mapping
        ``chain`` and ``draw`` coordinates of the block's samples.
    reduction : PeriodReduction
        What the period is reduced to.

    Returns
    -------
    xr.DataArray
        The movement in the node's reported units, with the sign of the
        response, dims ``("chain", "draw", *dims)`` where *dims* are the
        dimensions among ``out_dims`` that the node has.
    """
    dims = reduction.non_date_dims[mediator.variable]
    coords = {
        dim: reduction.model_coords[dim]
        for dim in dims
        if dim in reduction.model_coords
    }
    movement = _stack_channel_rows(
        [
            xr.DataArray(
                counterfactual[mediator.variable][row, :, cf_slice]
                - baseline[mediator.variable],
                dims=("sample", Dim.DATE, *dims),
                coords=coords,
            ).sum(Dim.DATE)
            for row in rows
        ],
        reduction,
    )
    movement = movement * mediator.scale
    movement_dims = [
        dim for dim in reduction.out_dims if dim == Dim.CHANNEL or dim in dims
    ]
    movement = movement.transpose("sample", *movement_dims)
    return _unflatten_samples(
        movement if reduction.raised else -movement, movement_dims, labels
    )


def _check_rows(
    *,
    rows: Sequence[int],
    factual_row: int,
    cf_slice: slice,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
    non_date_dims: Mapping[str, tuple[str, ...]],
    accounted: Sequence[str],
) -> None:
    """Check, on a period's own rows, that the accounted terms carry the predictor's move.

    The probe checks one perturbation of one date.  A request for the
    direct or the mediated path leaves terms out of a sum, so what it
    returns rests on every term being what it is taken for on the rows it
    evaluates, and those are checked here with the probe's tolerance.

    The predictor's move is taken against actual spend evaluated on the
    same window.  The predictor also holds terms that do not read spend,
    and one with memory of its own, or one that reduces over ``date``,
    takes another value on a window than on the full date axis.  That
    difference is in both rows and cancels.  The accounted terms' move is
    the one the reduction uses, against the full-axis baseline.

    Parameters
    ----------
    rows : sequence of int
        The perturbed rows of the period.
    factual_row : int
        The row holding actual spend on the period's window.
    cf_slice : slice
        The evaluated dates' positions in the padded window.
    baseline : mapping
        Per accounted node, the full-axis baseline on the evaluated dates.
    counterfactual : mapping
        Per node, every row's evaluation on the block's samples.
    non_date_dims : mapping
        Per node, its dimensions with ``date`` removed.
    accounted : sequence of str
        ``channel_contribution`` and the effects' contribution variables.

    Raises
    ------
    ValueError
        If a compared node is not finite on a row; or if the accounting
        closes against the factual row and not against the full-axis
        baseline, which means an accounted term takes another value on the
        window with spend unchanged.
    NotImplementedError
        If the accounted terms do not reproduce the predictor's move.
    """
    compared = (Var.MU, *accounted)
    factual = {
        name: counterfactual[name][factual_row, :, cf_slice] for name in compared
    }
    for name, values in factual.items():
        SpendProbe._assert_finite(name, values)
    reference = {
        Var.MU: factual[Var.MU],
        **{name: baseline[name] for name in accounted},
    }
    for row in rows:
        moved = {name: counterfactual[name][row, :, cf_slice] for name in compared}
        for name, values in moved.items():
            SpendProbe._assert_finite(name, values)
        stats = ProbeStatistics.fold(
            moved,
            reference,
            accounted=accounted,
            non_date_dims=non_date_dims,
            measures_reach=False,
        )
        gap = stats.accounting_gap()
        if gap is None:
            continue
        on_window = ProbeStatistics.fold(
            moved,
            factual,
            accounted=accounted,
            non_date_dims=non_date_dims,
            measures_reach=False,
        ).accounting_gap()
        if on_window is not None:
            raise unattributed_path_error(accounted, gap)
        differing = _terms_off_on_window(
            factual, baseline, accounted=accounted, atol=stats.tolerance()
        )
        raise ValueError(
            f"With spend unchanged, the accounted terms {differing} take "
            "another value on a period's evaluation window than on the full "
            "date axis, so their move on a window is not the effect of "
            f"spend alone: it is off by {gap:.1%} of the largest move.  A "
            "term does this when it reads a date-indexed input through "
            "more history than the window carries, such as an adstock of "
            "another series that is longer than the reach measured for "
            "spend, or when it reduces over 'date'.  Declare "
            "evaluation_mode='full' in the IncrementalitySpec of the "
            "effect, which evaluates every period on the full date axis."
        )


def _terms_off_on_window(
    factual: Mapping[str, np.ndarray],
    baseline: Mapping[str, np.ndarray],
    *,
    accounted: Sequence[str],
    atol: float,
) -> list[str]:
    """Name the accounted terms that take another value on a window, spend unchanged.

    Parameters
    ----------
    factual : mapping
        Per term, its value under actual spend evaluated on the window.
    baseline : mapping
        Per term, its value under actual spend on the full date axis, on
        the same dates.
    accounted : sequence of str
        The terms to compare.
    atol : float
        The tolerance the accounting gap was judged by.

    Returns
    -------
    list of str
        Every term that differs by more than *atol*, in the order of
        *accounted*, or, when none does on its own, the one that differs
        most.
    """
    sizes = {
        name: float(np.abs(factual[name] - baseline[name]).max()) for name in accounted
    }
    return [name for name, size in sizes.items() if size > atol] or [
        max(sizes, key=sizes.__getitem__)
    ]


def _check_mediators_on_window(
    *,
    mediators: Sequence[ResolvedMediator],
    rows: Sequence[int],
    factual_row: int,
    cf_slice: slice,
    baseline: Mapping[str, np.ndarray],
    counterfactual: Mapping[str, np.ndarray],
) -> None:
    """Refuse a mediator whose value on a window is not its value on the full axis.

    A movement is the node on a period's window under the counterfactual
    less the node on the full date axis under actual spend.  That is the
    effect of spend only if actual spend on the window gives the node the
    value it has on the full axis.  A node that reads another date-indexed
    input through more history than the window carries, or that reduces
    over ``date``, does not, and its movement would carry the difference.

    The tolerance is the completeness check's, with the node's largest
    movement on the period in place of the predictor's move.

    Parameters
    ----------
    mediators : sequence of ResolvedMediator
        The nodes the request reads.
    rows : sequence of int
        The perturbed rows of the period.
    factual_row : int
        The row holding actual spend on the period's window.
    cf_slice : slice
        The evaluated dates' positions in the padded window.
    baseline : mapping
        Per node, the full-axis baseline on the evaluated dates.
    counterfactual : mapping
        Per node, every row's evaluation on the block's samples.

    Raises
    ------
    ValueError
        If a node is not finite on the window, or differs there from the
        full date axis with spend unchanged.
    """
    for mediator in mediators:
        on_axis = baseline[mediator.variable]
        on_window = counterfactual[mediator.variable][factual_row, :, cf_slice]
        SpendProbe._assert_finite(mediator.variable, on_window)
        largest_move = max(
            float(
                np.abs(
                    counterfactual[mediator.variable][row, :, cf_slice] - on_axis
                ).max()
            )
            for row in rows
        )
        atol = completeness_tolerance(
            scale=largest_move,
            magnitude=float(np.abs(on_axis).max()),
            dtype=on_window.dtype,
        )
        gap = float(np.abs(on_window - on_axis).max())
        if gap > atol:
            raise ValueError(
                f"With spend unchanged, the mediator {mediator.name!r} "
                f"({mediator.variable!r}) takes another value on a period's "
                "evaluation window than on the full date axis, by up to "
                f"{gap:.3g} against a largest movement of "
                f"{largest_move:.3g}, so its movement on a window is not "
                "the effect of spend alone.  A node does this when it reads "
                "a date-indexed input through more history than the window "
                "carries, or when it reduces over 'date'.  Declare "
                "evaluation_mode='full' in the IncrementalitySpec of an "
                "effect that declares it, which evaluates every period on "
                "the full date axis, or leave the mediator out of the "
                "request."
            )
