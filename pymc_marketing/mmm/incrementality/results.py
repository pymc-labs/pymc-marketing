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
"""What one evaluation returns, and how it is stacked and labelled."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import Estimand, EvaluationWindows
from pymc_marketing.mmm.estimand_label import EstimandLabel, PathEffect
from pymc_marketing.mmm.incrementality.reducers import CentralTendency
from pymc_marketing.mmm.mediation import ResolvedMediator
from pymc_marketing.names.mmm import Dim, IncrementalityResult

if TYPE_CHECKING:
    from pandas.tseries.offsets import BaseOffset

    from pymc_marketing.mmm.spend_reach import SpendReach


@dataclass(frozen=True)
class PeriodIncrements[R]:
    """Every period's increment, before the periods are laid out together.

    What the evaluation shared by every :class:`~pymc_marketing.mmm.incrementality.Incrementality` method returns,
    so that each public method chooses its own layout without re-deriving what
    the evaluation established: a dense matrix of bands for
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time` and the
    allocation estimand, and current and future value per period for
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`.

    Parameters
    ----------
    periods : list
        One per period, in period order, as the :class:`~pymc_marketing.mmm.incrementality.readouts.PeriodReadout` of
        the
        call read it out: its band, the per-date increment on
        ``realization_date`` over the period's evaluated dates plus its
        unobserved tail, with a boolean ``observed`` coordinate
        (:class:`~pymc_marketing.mmm.incrementality.readouts.PeriodBand`), or its
        :class:`~pymc_marketing.mmm.incrementality.readouts.CurrentFuture`
        (:class:`~pymc_marketing.mmm.incrementality.readouts.PeriodCurrentFuture`).
    windows : EvaluationWindows
        The windows the periods were evaluated over, in the same order.
    reach : SpendReach
        What the probe measured about how far spend moves the evaluated nodes.
    freq_offset : BaseOffset
        The data's date frequency, as resolved and validated for the evaluation.
    """

    periods: list[R]
    windows: EvaluationWindows
    reach: SpendReach
    freq_offset: BaseOffset


@dataclass(frozen=True)
class PathReads:
    """What a request reads from one evaluation.

    Parameters
    ----------
    wanted : tuple of {"total", "direct", "mediated"}
        The response results to reduce.  Empty for a request that reads
        mediators only.
    mediators : tuple of str or None
        Declared names of the mediator nodes whose movement is read; ``None``
        for every readable one.
    induced_into : {"ratio", "decomposition"}, optional
        Set when the mediators are read as spend a counterfactual induces, to
        be added to a denominator or returned next to the spend change.  Each
        has its own rules for which mediators qualify.
    """

    wanted: tuple[PathEffect, ...] = ("total",)
    mediators: tuple[str, ...] | None = ()
    induced_into: Literal["ratio", "decomposition"] | None = None

    @property
    def is_path(self) -> bool:
        """Whether the direct or the mediated path is asked for."""
        return any(path != "total" for path in self.wanted)

    @property
    def reads_mediators(self) -> bool:
        """Whether any mediator node is read."""
        return self.mediators is None or bool(self.mediators)


@dataclass(frozen=True)
class PeriodResults[R]:
    """Everything one evaluation produced, period by period.

    Parameters
    ----------
    responses : dict
        Per wanted path, one result per period, as the request's
        :class:`~pymc_marketing.mmm.incrementality.readouts.PeriodReadout` read it out.
    movements : dict
        Per mediator name, one array per period: the node's movement in its
        reported units, summed over the period's evaluated dates.
    windows : EvaluationWindows
        The windows the periods were evaluated over.
    reach : SpendReach
        What the probe measured.
    freq_offset : BaseOffset
        The data's date frequency.
    start, end : pd.Timestamp
        The resolved range of spend periods.
    held_terms : tuple of str
        The terms a direct effect held, sorted.
    mediators : tuple of ResolvedMediator
        The mediators read, in the order of *movements*.
    accounting_verified : bool
        Whether the accounted terms were checked to reproduce the whole move in
        the linear predictor, or there was nothing to check.
    complete : list of bool or None
        Per period, whether the dates it sums hold all of the carryover of what
        the request reads; see :func:`~pymc_marketing.mmm.incrementality.periods.carryover_cut`.  ``None``
        for a request that reads no mediator.
    """

    responses: dict[str, list[R]]
    movements: dict[str, list[xr.DataArray]]
    windows: EvaluationWindows
    reach: SpendReach
    freq_offset: BaseOffset
    start: pd.Timestamp
    end: pd.Timestamp
    held_terms: tuple[str, ...]
    mediators: tuple[ResolvedMediator, ...]
    accounting_verified: bool
    complete: list[bool] | None


def label(
    results: PeriodResults[xr.DataArray],
    *,
    quantity: str,
    scope: Estimand,
    frequency: Frequency,
    counterfactual_spend_factor: float,
    include_carryover: bool,
    central_tendency: CentralTendency | None = None,
    paths: PathEffect | None = None,
    induced: Sequence[ResolvedMediator] = (),
    mediator: ResolvedMediator | None = None,
) -> EstimandLabel:
    """Build the label of one result of an evaluation.

    Parameters
    ----------
    results : PeriodResults
        The evaluation the result came from: its resolved period, what it
        held, whether its accounting was verified and whether it marks its
        periods ``complete``.
    quantity : str
        What the result is, as in
        :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel`.
    scope, frequency, counterfactual_spend_factor, include_carryover
        The request.
    central_tendency : {"median", "mean"}, optional
        For a response result.
    paths : {"total", "direct", "mediated"}, optional
        For a response result.
    induced : sequence of ResolvedMediator, default ()
        The spend mediators whose movement is in the result.
    mediator : ResolvedMediator, optional
        For a mediator's movement.

    Returns
    -------
    EstimandLabel
        The label, built from plain Python values: its fields are strict.
    """
    is_path = paths in ("direct", "mediated")
    return EstimandLabel(
        quantity=quantity,
        scope=scope,
        frequency=frequency,
        start_date=results.start.isoformat(),
        end_date=results.end.isoformat(),
        counterfactual_spend_factor=float(counterfactual_spend_factor),
        include_carryover=bool(include_carryover),
        central_tendency=central_tendency,
        accounting_verified=(
            None if paths is None else bool(results.accounting_verified)
        ),
        marked=results.complete is not None,
        paths=paths,
        held=results.held_terms if is_path else (),
        held_at="factual" if is_path else None,
        induced_spend=tuple(sorted(entry.name for entry in induced)),
        induced_spend_units=induced[0].units if induced else None,
        mediator=None if mediator is None else mediator.name,
        variable=None if mediator is None else mediator.variable,
        units=None if mediator is None else mediator.units,
        is_spend=None if mediator is None else bool(mediator.is_spend),
    )


def mark_complete(
    result: xr.DataArray, complete: Sequence[bool] | None, frequency: Frequency
) -> xr.DataArray:
    """Attach the ``complete`` coordinate of a request that reads a mediator.

    Parameters
    ----------
    result : xr.DataArray
        A stacked result of the request.
    complete : sequence of bool or None
        Per period, whether the dates it sums hold its whole carryover.
        ``None`` leaves the result as it is.
    frequency : Frequency
        ``"all_time"`` has one period and no ``date`` dimension.

    Returns
    -------
    xr.DataArray
        The result with a boolean coordinate on ``date``, or a scalar one
        for ``"all_time"``.
    """
    if complete is None:
        return result
    if frequency == "all_time":
        return result.assign_coords({IncrementalityResult.COMPLETE: bool(complete[0])})
    return result.assign_coords(
        {IncrementalityResult.COMPLETE: (Dim.DATE, list(complete))}
    )


def stack_period_arrays(
    periods: Sequence[xr.DataArray], frequency: Frequency
) -> xr.DataArray:
    """Stack one result's periods into one array, one ``date`` per period.

    Parameters
    ----------
    periods : sequence of xr.DataArray
        One per period, each with a length-one ``date`` dimension.
    frequency : Frequency
        Time aggregation frequency; ``"all_time"`` drops ``date``.

    Returns
    -------
    xr.DataArray
        Dims ``(chain, draw, date, *out_dims)``, without ``date`` for
        ``"all_time"``.
    """
    if frequency == "all_time":
        # Single period, no date dimension
        result = periods[0].squeeze(Dim.DATE, drop=True)
    else:
        result = xr.concat(periods, dim=Dim.DATE)
    # Already on the original (response) scale: the reducer applied the
    # link's inverse transform and target_scale per draw, before summing.
    return result.transpose("chain", "draw", ...)
