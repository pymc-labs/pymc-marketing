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
"""The denominators: aggregated, changed and induced spend."""

from __future__ import annotations

import warnings

import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import Estimand
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.results import (
    PeriodResults,
    stack_period_arrays,
)
from pymc_marketing.mmm.spend_reach import _PKG_PREFIX
from pymc_marketing.names.mmm import Dim


def spend_change(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    counterfactual_spend_factor: float,
    scope: Estimand,
    like: xr.DataArray,
) -> xr.DataArray:
    """Return the channel spend a counterfactual removes or adds, per period.

    Parameters
    ----------
    frequency, start_date, end_date
        The request's periods.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.
    scope : {"per_channel", "joint"}
        ``"joint"`` sums the channels.
    like : xr.DataArray
        A result of the same request, whose label order the spend takes.

    Returns
    -------
    xr.DataArray
        ``|1 - factor|`` times the spend the ratio methods divide by, so
        ``cost_per_unit`` applies as it does there.  Dims
        ``(date, channel, *custom_dims)``, without ``date`` for
        ``"all_time"`` and without ``channel`` for ``"joint"``.
    """
    spend = aggregate_spend(fitted, frequency, start_date, end_date)
    if scope == "joint":
        spend = spend.sum(Dim.CHANNEL)
    # A period that holds no fitted date is missing from the aggregate, and
    # no spend is moved in it.
    if Dim.DATE in spend.dims:
        spend = spend.reindex({Dim.DATE: like[Dim.DATE].values}, fill_value=0.0)
    # In the label order of the results it stands next to, so that putting
    # them in one Dataset reorders none of them.
    spend = spend.sel({dim: like[dim].values for dim in spend.dims})
    return abs(1.0 - counterfactual_spend_factor) * spend


def induced_movement(
    results: PeriodResults[xr.DataArray], frequency: Frequency
) -> xr.DataArray:
    """Add up the movement of the spend mediators an evaluation read.

    Parameters
    ----------
    results : PeriodResults
        An evaluation that read spend mediators.
    frequency : Frequency
        The request's frequency.

    Returns
    -------
    xr.DataArray
        The summed movement, in the mediators' declared units.
    """
    movements = [
        stack_period_arrays(results.movements[mediator.name], frequency)
        for mediator in results.mediators
    ]
    total = movements[0]
    for movement in movements[1:]:
        total = total + movement
    return total


def spend_with_induced(
    spend: xr.DataArray,
    results: PeriodResults[xr.DataArray],
    frequency: Frequency,
) -> xr.DataArray:
    """Return a ratio's denominator: channel spend plus the spend it induced.

    Parameters
    ----------
    spend : xr.DataArray
        The method's own denominator.
    results : PeriodResults
        The evaluation, which read the induced movement on the same draws.
    frequency : Frequency
        The request's frequency.

    Returns
    -------
    xr.DataArray
        Per draw, *spend* plus the induced movement, and ``NaN`` where the
        sum is not positive.

    Warns
    -----
    UserWarning
        If the sum is not positive for some draw where there was spend or
        movement at all.  With plain spend a cell is ``NaN`` for every draw
        or for none; here single draws can be, and a reduction that skips
        ``NaN`` is then taken over the others.
    """
    induced = induced_movement(results, frequency)
    denominator = spend + induced
    positive = denominator > 0
    nothing_moved = (spend == 0) & (induced == 0)
    share = float((~positive & ~nothing_moved).mean())
    if share > 0:
        warnings.warn(
            "Channel spend plus induced spend is not positive in "
            f"{share:.1%} of the draws and cells, which are returned as "
            "NaN.  A reduction that skips NaN is then taken over the "
            "remaining draws only.",
            UserWarning,
            skip_file_prefixes=(_PKG_PREFIX,),
        )
    return denominator.where(positive)


def aggregate_spend(
    fitted: FittedState,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> xr.DataArray:
    """Aggregate channel spend by frequency over a date range.

    Delegates to ``fitted.data`` (MMMIDataWrapper) for date filtering and time
    aggregation.

    Parameters
    ----------
    frequency : Frequency
        Time aggregation frequency
    start_date, end_date : str or pd.Timestamp, optional
        Date range. If None, uses full fitted data range.

    Returns
    -------
    xr.DataArray
        Aggregated spend with dims ``(date, channel, *custom_dims)`` or
        ``(channel, *custom_dims)`` for ``"all_time"``
    """
    # 1. Filter to date range
    data = fitted.data.filter_dates(start_date, end_date)
    if frequency != "original" and not len(data.dates):
        raise ValueError(
            f"No fitted date falls between {start_date} and {end_date}, so "
            "no spend falls in the range to aggregate.  Choose a range that "
            "holds at least one date of the fitted data."
        )

    # 2. Aggregate over time (no-op for "original")
    if frequency != "original":
        data = data.aggregate_time(period=frequency, method="sum")

    # 3. Return spend with channel dimension
    return data.get_channel_spend()
