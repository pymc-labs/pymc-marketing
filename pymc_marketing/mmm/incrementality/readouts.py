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
"""What each public output keeps of a period."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.mmm.incrementality.periods import current_window_end, tail_dates
from pymc_marketing.mmm.incrementality.reducers import IncrementalReducer
from pymc_marketing.names.mmm import Dim

if TYPE_CHECKING:
    from pandas.tseries.offsets import BaseOffset

    from pymc_marketing.mmm.counterfactual import PeriodWindow


@dataclass(frozen=True)
class ReadoutContext:
    """What every period of one request is labelled with.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The full fitted date axis.
    reported_order : mapping
        Custom-dim coordinates in the order of ``constant_data``, which is the
        order callers see.
    tail_lags : int
        Lags after a period's last fitted spend date that its carryover is
        known to reach: the longest lag the probe measured for a node whose
        reach it bounded, floored at the kernel's own trailing lags; see
        :meth:`~pymc_marketing.mmm.spend_reach.TemporalReach.longest_bounded_lag`.
        Under a window that is the measured
        :attr:`~pymc_marketing.mmm.spend_reach.SpendReach.max_lag`.  Required,
        so that no readout gets a band without its unobserved tail by leaving
        it out; a total does not read it.
    freq_offset : BaseOffset
        The data's date frequency, which ``lags`` and *tail_lags* are counted
        in.
    """

    dates: pd.DatetimeIndex
    reported_order: Mapping[str, np.ndarray]
    tail_lags: int
    freq_offset: BaseOffset

    def in_reported_order[T: (xr.DataArray, xr.Dataset)](self, result: T) -> T:
        """Put the custom dims of *result* in the order callers see.

        A mediator's movement may carry fewer dimensions than the model, so
        only the dims *result* has are selected.
        """
        return result.sel(
            {
                dim: order
                for dim, order in self.reported_order.items()
                if dim in result.dims
            }
        )


class PeriodReadout[B, R](ABC):
    """What one public output keeps of each period's increment.

    :class:`~pymc_marketing.mmm.incrementality.Incrementality` reduces the counterfactual one block of samples at
    a time, and the readout decides what is kept at each step:

    1. :meth:`reduce_move` converts one period's change in the linear
       predictor, stacked over ``channel`` for the per-channel estimand, into
       a response-scale increment, through the link's reducer.
    2. :meth:`reduce_block` reduces one period of one block, signed and laid
       out as ``(chain, draw, ...)``, to what is held until every block is in.
       The blocks are joined along ``chain`` and ``draw``, so it keeps both.
    3. :meth:`finish_period` turns the joined blocks into the period as the
       output reads it.  It runs once per period rather than once per block.

    One subclass per output, so that each states what it keeps, rather than a
    flag that switches between code paths.  ``B`` is what one block of a
    period is held as, ``R`` what a period is read out as.  By default the
    per-date increment is kept and a block is held as it is; a subclass
    overrides only the steps it changes.
    """

    def reduce_move(
        self,
        reducer: IncrementalReducer,
        delta: xr.DataArray,
        *,
        base: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """Reduce a change in the linear predictor to a response-scale increment.

        Parameters
        ----------
        reducer : IncrementalReducer
            The link's reduction, restricted to the block's samples.
        delta : xr.DataArray
            The change, with ``sample``, ``date`` and the output dims.
        base : xr.DataArray, optional
            A change in place on both sides of the difference; see
            :meth:`IncrementalReducer.counterfactual_minus_baseline
            <pymc_marketing.mmm.incrementality.reducers.IncrementalReducer.counterfactual_minus_baseline>`. Passed
            on only when given, so that a reducer written before ``base``
            existed still answers a total.

        Returns
        -------
        xr.DataArray
            The increment on each date of *delta*: the default, which every
            readout that keeps the dates uses.  ``date`` becomes
            ``realization_date`` when the samples are laid out as
            ``(chain, draw)``.
        """
        passed = {} if base is None else {"base": base}
        return reducer.per_date_increment(delta, **passed)

    def reduce_block(
        self,
        increment: xr.DataArray,
        *,
        window: PeriodWindow,
        context: ReadoutContext,
    ) -> B:
        """Reduce one period of one block of samples to what is held.

        Parameters
        ----------
        increment : xr.DataArray
            The period's increment after :meth:`reduce_move`, signed, with
            dims ``("chain", "draw", *dims)``: the block's labels on ``chain``
            and ``draw``, then what :meth:`reduce_move` kept, with the custom
            dims in the model's label order.
        window : PeriodWindow
            The period's window.
        context : ReadoutContext
            What every period of the request is labelled with.

        Returns
        -------
        xr.DataArray or xr.Dataset
            What is held of the block until every block is in: *increment*
            itself, by default.
        """
        # The default holds the block as it is, so it is only correct when ``B``
        # is ``xr.DataArray``.  A subclass with any other ``B`` must override
        # this method; the cast hides a missing override from the type checker.
        return cast("B", increment)

    @abstractmethod
    def finish_period(
        self, increment: B, *, window: PeriodWindow, context: ReadoutContext
    ) -> R:
        """Read one period out of its blocks, joined.

        Parameters
        ----------
        increment : xr.DataArray or xr.Dataset
            What :meth:`reduce_block` returned for each block, joined along
            ``chain`` and ``draw``, so labelled with the posterior's.
        window : PeriodWindow
            The period's window.
        context : ReadoutContext
            What every period of the request is labelled with.

        Returns
        -------
        object
            The period as the output reads it, with the custom dims in the
            order callers see.
        """


class PeriodTotal(PeriodReadout[xr.DataArray, xr.DataArray]):
    """Each period's increment summed over its evaluation dates.

    What the totals report: :meth:`~pymc_marketing.mmm.incrementality.Incrementality.compute_incremental_contribution`,
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.compute_joint_incremental_contribution` and the
    methods built on them, and every mediator's movement.  A period gets dims
    ``(date, chain, draw, *out_dims)``, with ``date`` of length one, the
    period end.
    """

    def reduce_move(
        self,
        reducer: IncrementalReducer,
        delta: xr.DataArray,
        *,
        base: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """See :meth:`PeriodReadout.reduce_move`; a total sums over ``date``."""
        passed = {} if base is None else {"base": base}
        return reducer.counterfactual_minus_baseline(delta, **passed)

    def finish_period(
        self,
        increment: xr.DataArray,
        *,
        window: PeriodWindow,
        context: ReadoutContext,
    ) -> xr.DataArray:
        """See :meth:`PeriodReadout.finish_period`."""
        return context.in_reported_order(
            increment.assign_coords(date=window.end).expand_dims(Dim.DATE)
        )


class PeriodBand(PeriodReadout[xr.DataArray, xr.DataArray]):
    """Each period's increment on every date it lands on.

    What :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time` lays
    out as a matrix, for either estimand.  A period gets dims
    ``(chain, draw, realization_date, *out_dims)``: its evaluated dates,
    extended past the fitted axis as far as the carryover reaches, with a
    boolean ``observed`` coordinate on ``realization_date``; see
    :func:`~pymc_marketing.mmm.incrementality.readouts._append_unobserved_tail`.
    """

    def finish_period(
        self,
        increment: xr.DataArray,
        *,
        window: PeriodWindow,
        context: ReadoutContext,
    ) -> xr.DataArray:
        """See :meth:`PeriodReadout.finish_period`."""
        band = _append_unobserved_tail(
            increment,
            window=window,
            dates=context.dates,
            tail_lags=context.tail_lags,
            freq_offset=context.freq_offset,
        )
        return context.in_reported_order(band)


class CurrentFuture(NamedTuple):
    """One period's current and future value, as :class:`PeriodCurrentFuture` reads it out.

    Attributes
    ----------
    current, future : xr.DataArray
        The period's current and future value: every realization date from its
        start through its end plus the readout's ``lags`` data periods, and
        every date after that.
    complete : bool
        Whether every date of the period's band is observed: whether none of
        its carryover falls past the fitted axis.
    """

    current: xr.DataArray
    future: xr.DataArray
    complete: bool


@dataclass(frozen=True)
class PeriodCurrentFuture(PeriodReadout[xr.Dataset, CurrentFuture]):
    """Each period's increment split into its current and future value.

    What :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`
    reports.  Each block's band is split as soon as it is reduced, so only the
    two sums are held across blocks, never a band.  Each sum runs along
    ``realization_date`` alone, so splitting block by block adds the same
    numbers in the same order as splitting the joined band.  What depends on
    the window alone, the dates past the fitted axis and the order callers
    see, is applied once per period, in :meth:`finish_period`.

    Parameters
    ----------
    lags : int
        Data periods after a period's end that still count as current.
    """

    lags: int

    def reduce_block(
        self,
        increment: xr.DataArray,
        *,
        window: PeriodWindow,
        context: ReadoutContext,
    ) -> xr.Dataset:
        """See :meth:`PeriodReadout.reduce_block`.

        Only the evaluated dates are summed here, in the model's label order.
        The band's dates past the fitted axis hold ``NaN`` and come after every
        evaluated date, so they change a sum only by making it ``NaN``, which
        :meth:`finish_period` applies.

        Returns
        -------
        xr.Dataset
            ``current`` and ``future`` over the evaluated dates.  Neither sum
            skips ``NaN``: an unobserved date is carryover the model has and
            the data cannot show, not a zero.
        """
        current_end = current_window_end(
            window.end, lags=self.lags, freq_offset=context.freq_offset
        )
        realization = increment.indexes["realization_date"]
        in_current = (realization >= window.start) & (realization <= current_end)
        # Boolean selection, as the split of the joined band did: a slice would
        # change the memory layout the sum runs over, and with it the last bits.
        return xr.Dataset(
            {
                "current": increment.isel(realization_date=in_current).sum(
                    "realization_date", skipna=False
                ),
                "future": increment.isel(
                    realization_date=realization > current_end
                ).sum("realization_date", skipna=False),
            }
        )

    def finish_period(
        self,
        increment: xr.Dataset,
        *,
        window: PeriodWindow,
        context: ReadoutContext,
    ) -> CurrentFuture:
        """See :meth:`PeriodReadout.finish_period`.

        Returns
        -------
        CurrentFuture
            The period's current and future value, and whether its carryover
            is fully observed.
        """
        tail = tail_dates(
            window=window,
            dates=context.dates,
            tail_lags=context.tail_lags,
            freq_offset=context.freq_offset,
        )
        current_end = current_window_end(
            window.end, lags=self.lags, freq_offset=context.freq_offset
        )
        sums = context.in_reported_order(increment)
        current, future = sums["current"], sums["future"]
        # A date past the fitted axis is carryover the data cannot show, so a
        # sum that reaches one is NaN rather than the observed part alone.
        if ((tail >= window.start) & (tail <= current_end)).any():
            current = xr.full_like(current, np.nan)
        if (tail > current_end).any():
            future = xr.full_like(future, np.nan)
        return CurrentFuture(current, future, tail.empty)


def _append_unobserved_tail(
    band: xr.DataArray,
    *,
    window: PeriodWindow,
    dates: pd.DatetimeIndex,
    tail_lags: int,
    freq_offset: BaseOffset,
) -> xr.DataArray:
    """Extend a period's band past the fitted axis, as far as it reaches.

    Windows are clamped to the fitted dates, so a period near the end of the
    data is evaluated on fewer dates than its carryover lands on.  The
    missing dates are appended as ``NaN`` with ``observed=False``: carryover
    the model has but the data ends before, which summing as zero would
    silently truncate.

    They start at the first date after the last fitted date and run to the
    period's last fitted spend date plus *tail_lags*.  Not to the window's
    own bound, which sits one date past a plain adstock's kernel, and not to
    the period's calendar end, which for a last period the data ends
    partway through lies past any spend there is.  When the probe bounded
    the reach, *tail_lags* is the reach it measured, on a window or on the
    full axis.  When it could not, no horizon was measured, and *tail_lags*
    is the longest lag it measured for a node whose reach it bounded,
    floored at the kernel's own trailing lags, so the appended dates are a
    lower bound on what the data cannot show: a node it could not bound,
    such as one that reduces over ``date``, can reach further.

    Only the trailing side is extended.  A kernel with leading mass also
    loses the mass that falls before the first fitted date, which no date
    on the axis can label, so ``observed`` does not mark it.  Every mode
    other than ``ConvMode.After`` is evaluated on the full axis, and
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`
    refuses those modes.

    Parameters
    ----------
    band : xr.DataArray
        The period's increment over its evaluated dates, dims
        ``(chain, draw, realization_date, *out_dims)``.
    window : PeriodWindow
        The period's window.
    dates : pd.DatetimeIndex
        The full fitted date axis.
    tail_lags : int
        Lags after the period's last fitted spend date that its carryover
        is known to reach, in data periods.
    freq_offset : BaseOffset
        The data's date frequency.

    Returns
    -------
    xr.DataArray
        *band* with the unobserved dates appended and a boolean
        ``observed`` coordinate on ``realization_date``.
    """
    tail = tail_dates(
        window=window, dates=dates, tail_lags=tail_lags, freq_offset=freq_offset
    )
    realization = band.indexes["realization_date"].append(tail)
    return band.reindex(realization_date=realization).assign_coords(
        observed=("realization_date", ~realization.isin(tail))
    )
