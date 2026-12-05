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
"""Calendar arithmetic on the fitted date axis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from pydantic import ConfigDict, validate_call

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.utils import infer_frequency

if TYPE_CHECKING:
    from pandas.tseries.offsets import BaseOffset

    from pymc_marketing.mmm.counterfactual import PeriodWindow


def _data_freq_offset(fitted: FittedState) -> BaseOffset:
    """Resolve the fitted data's date frequency.

    Returns
    -------
    BaseOffset
        The offset between consecutive fitted dates.

    Raises
    ------
    ValueError
        If the frequency cannot be inferred from the date index.
    """
    inferred_freq = infer_frequency(fitted.data.dates)
    if inferred_freq is None:
        raise ValueError(
            "Could not infer frequency from the date index. "
            "Ensure the fitted data has a regular date frequency."
        )
    return pd.tseries.frequencies.to_offset(inferred_freq)


def _current_window_end(
    end: pd.Timestamp, *, lags: int, freq_offset: BaseOffset
) -> pd.Timestamp:
    """Return the last date a period's current window covers.

    Parameters
    ----------
    end : pd.Timestamp
        The period's end.
    lags : int
        Data periods after *end* that still count as current.
    freq_offset : BaseOffset
        The data's date frequency, which *lags* is counted in.

    Returns
    -------
    pd.Timestamp
        *end* plus *lags* data periods.
    """
    # Adding zero periods of an anchored offset rolls an off-anchor date
    # forward (a month end plus 0 weeks is the next Sunday), so a zero lag
    # leaves the period end where it is.
    return end + lags * freq_offset if lags else end


def _dates_past_the_data(
    dates: pd.DatetimeIndex, *, periods: int, freq_offset: BaseOffset
) -> pd.DatetimeIndex:
    """Extend the fitted dates by *periods* data periods.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The fitted date axis.
    periods : int
        How many dates to add after the last one.
    freq_offset : BaseOffset
        The data's date frequency.

    Returns
    -------
    pd.DatetimeIndex
        *dates* followed by the *periods* dates after them.
    """
    return pd.DatetimeIndex(
        dates.append(
            pd.date_range(dates[-1], periods=periods + 1, freq=freq_offset)[1:]
        )
    )


def _validate_input(
    fitted: FittedState,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Parse and validate input dates against the fitted data range.

    Parameters
    ----------
    start_date : str or pd.Timestamp or None
        Start date. If None, uses start of fitted data.
    end_date : str or pd.Timestamp or None
        End date. If None, uses end of fitted data.

    Returns
    -------
    tuple of (pd.Timestamp, pd.Timestamp)
        Validated ``(start_date, end_date)``.

    Raises
    ------
    ValueError
        If dates are outside fitted data range or start > end.
    """
    dates = fitted.data.dates
    data_start = dates[0]
    data_end = dates[-1]

    start_date_ts: pd.Timestamp = (
        data_start if start_date is None else pd.to_datetime(start_date)
    )
    end_date_ts: pd.Timestamp = (
        data_end if end_date is None else pd.to_datetime(end_date)
    )

    if start_date_ts < data_start:
        raise ValueError(
            f"start_date '{start_date_ts.date()}' is before fitted data "
            f"start '{data_start.date()}'."
        )
    if end_date_ts > data_end:
        raise ValueError(
            f"end_date '{end_date_ts.date()}' is after fitted data "
            f"end '{data_end.date()}'."
        )
    if start_date_ts > end_date_ts:
        raise ValueError(
            f"start_date '{start_date_ts.date()}' is after "
            f"end_date '{end_date_ts.date()}'."
        )

    return start_date_ts, end_date_ts


def _tail_dates(
    *,
    window: PeriodWindow,
    dates: pd.DatetimeIndex,
    tail_lags: int,
    freq_offset: BaseOffset,
) -> pd.DatetimeIndex:
    """List the dates past the fitted axis that a period's carryover lands on.

    Parameters
    ----------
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
    pd.DatetimeIndex
        From the first date after the last fitted date to the period's last
        fitted spend date plus *tail_lags*; empty for a period with no fitted
        spend date.
    """
    spend = dates[(dates >= window.start) & (dates <= window.end)]
    tail = pd.DatetimeIndex([])
    if len(spend):
        reach_end = spend[-1] + tail_lags * freq_offset
        tail = pd.date_range(dates[-1], reach_end, freq=freq_offset)
        tail = tail[tail > dates[-1]]
    return tail


def _carryover_cut(
    *,
    window: PeriodWindow,
    dates: pd.DatetimeIndex,
    lags: int,
    freq_offset: BaseOffset,
) -> bool:
    """Whether a period's carryover lands past the last date its result sums.

    That date is the last fitted date at most.  On the full date axis (every
    adstock ``mode`` other than ``After``, and an ``After`` model that
    :meth:`~pymc_marketing.mmm.incrementality.preparation._evaluates_on_full_axis` sends there) it is the last fitted
    date;
    on an ``After`` window it is the window's own bound.

    Parameters
    ----------
    window : PeriodWindow
        The period's window.
    dates : pd.DatetimeIndex
        The full fitted date axis.
    lags : int
        Lags after the period's last fitted spend date that its carryover is
        known to reach, in data periods.
    freq_offset : BaseOffset
        The data's date frequency.

    Returns
    -------
    bool
        False for a period with no fitted spend date, which moves nothing.
    """
    spend = dates[(dates >= window.start) & (dates <= window.end)]
    if not len(spend):
        return False
    return spend[-1] + lags * freq_offset > window.eval_dates[-1]


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def _create_period_groups(
    fitted_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    frequency: Frequency,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Create list of (period_start, period_end) tuples for given frequency.

    Parameters
    ----------
    fitted_dates : pd.DatetimeIndex
        The dates the model was fitted on, which the native frequency and
        the last date of the data are read from.
    start : pd.Timestamp
        Start of overall date range
    end : pd.Timestamp
        End of overall date range
    frequency : Frequency
        Time aggregation frequency

    Returns
    -------
    list of tuple
        List of (period_start, period_end) pairs. For "all_time", returns
        single tuple. For "original", returns one tuple per date. For other
        frequencies, returns tuples aligned to period boundaries (week-end,
        month-end, etc.).
    """
    if frequency == "all_time":
        return [(start, end)]

    if frequency == "original":
        # One tuple per date in the data's native frequency
        dates = pd.date_range(
            start,
            end,
            freq=infer_frequency(fitted_dates),
        )
        return [(d, d) for d in dates]

    # Map frequency to pandas period code
    freq_map = {
        "weekly": "W",
        "monthly": "M",
        "quarterly": "Q",
        "yearly": "Y",
    }

    dates = pd.date_range(start, end, freq="D")
    periods = dates.to_period(freq_map[frequency])
    unique_periods = periods.unique()

    # Validate that end aligns with a period boundary.
    last_period_boundary = unique_periods[-1].to_timestamp(how="end").normalize()
    if end < last_period_boundary:
        data_last_date = fitted_dates[-1]
        if end != data_last_date:
            raise ValueError(
                f"end_date ({end.strftime('%Y-%m-%d')}) falls in the "
                f"middle of a {frequency} period that ends on "
                f"{last_period_boundary.strftime('%Y-%m-%d')}. "
                f"Use an end_date that aligns with a {frequency} "
                f"boundary, or omit end_date to use the last date "
                f"of the fitted data "
                f"({data_last_date.strftime('%Y-%m-%d')})."
            )

    period_ranges = []
    for period in unique_periods:
        period_start = period.to_timestamp()
        period_end = period.to_timestamp(how="end").normalize()

        # Clip start to the requested range (needed when the user
        # passes a start date inside a period)
        period_start = max(period_start, start)

        period_ranges.append((period_start, period_end))

    return period_ranges
