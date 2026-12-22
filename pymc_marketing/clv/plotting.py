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
"""Plotting functions for the CLV module."""

import warnings
from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pymc as pm
import seaborn as sns
from matplotlib.lines import Line2D
from narwhals.stable.v2.typing import IntoFrame
from scipy.special import bdtr
from scipy.stats import binom

from pymc_marketing.clv import BetaGeoModel, ParetoNBDModel
from pymc_marketing.clv._narwhals_utils import (
    TIME_UNIT_DAYS,
    TempCol,
    TimeSpec,
    _collect_small,
    _prepare_transactions,
    _resolve_time_spec,
)
from pymc_marketing.names.clv import Col, Dim, Var

__all__ = [
    "plot_cohorts",
    "plot_customer_exposure",
    "plot_expected_purchases_over_time",
    "plot_expected_purchases_ppc",
    "plot_frequency_recency_matrix",
    "plot_probability_alive_matrix",
    "plot_transaction_cohorts",
    "simultaneous_band",
]

# Predictive samples per observation below which the ECDF confidence band is too narrow, because
# the reference CDF is estimated rather than known. Simulated coverage of a nominal 95% band, on
# negative-binomial counts with n = 2357: 0.28-0.41 at a ratio of 1, 0.83 at 10, 0.89 at 20, and
# indistinguishable from nominal (0.90-0.96, within Monte Carlo error at these replicate counts)
# from 50 upwards.
_MIN_PPC_RATIO = 20

# Predictive draws per customer used to estimate the ECDF reference CDF on a point-estimate fit,
# whose posterior holds a single draw. Bounded rather than taken from `samples`, because the cost is
# linear in the draws while the coverage above saturates well before this: at 20k customers a ratio
# of 1000 costs 646 MB and 171 s, against 38 MB and 9 s at 50, for no measurable gain.
_REFERENCE_DRAWS = 100

# Cell count above which per-cell annotations on a cohort heatmap become unreadable, so they
# are suppressed unless the caller asks for them explicitly. A daily transaction log easily
# produces hundreds of cohorts by hundreds of periods.
_MAX_ANNOT_CELLS = 200
# A digit is about 0.65 em wide in matplotlib's default font; labels fill 85% of a cell.
_DIGIT_EMS = 0.65
_LABEL_FILL = 0.85
# Labels in large cells grow up to this multiple of the default font size.
_MAX_LABEL_SCALE = 1.4
# Labels slanted 30 degrees clear each other when the gap between neighbours, times
# sin(30), covers a line of text: 2.4 font sizes. 3 leaves room between them.
_SLANT_SPACING = 3.0
# A figure the cohort plots create grows to at most this multiple of its default width.
_MAX_WIDEN = 3.0


def plot_customer_exposure(
    df: pd.DataFrame,
    linewidth: float | None = None,
    size: float | None = None,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    padding: float = 0.25,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot the recency and T of DataFrame of customers.

    Plots customers as horizontal lines with markers representing their recency and T starting.
    Order is the same as the DataFrame and plotted from the bottom up.

    The lines are colored by recency and T.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame with columns "recency" and "T" representing the recency and age of customers.
    linewidth : float, optional
        The width of the horizontal lines in the plot.
    size : float, optional
        The size of the markers in the plot.
    labels : Sequence[str], optional
        A sequence of labels for the legend. Default is ["Recency", "T"].
    colors : Sequence[str], optional
        A sequence of colors for the legend. Default is ["C0", "C1"].
    padding : float, optional
        The padding around the plot. Default is 0.25.
    ax : plt.Axes, optional
        A matplotlib axes instance to plot on. If None, a new figure and axes is created.

    Returns
    -------
    plt.Axes
        The matplotlib axes instance.

    Examples
    --------
    Plot customer exposure

    .. code-block:: python

        df = pd.DataFrame({"recency": [0, 1, 2, 3, 4], "T": [5, 5, 5, 5, 5]})

        plot_customer_exposure(df)

    Plot customer exposure ordered by recency and T

    .. code-block:: python

        (df.sort_values(["recency", "T"]).pipe(plot_customer_exposure))

    Plot exposure for only those with time until last purchase is less than 3

    .. code-block:: python

        (df.query("T - recency < 3").pipe(plot_customer_exposure))

    """
    if padding < 0:
        raise ValueError("padding must be non-negative")

    if size is not None and size < 0:
        raise ValueError("size must be non-negative")

    if linewidth is not None and linewidth < 0:
        raise ValueError("linewidth must be non-negative")

    if ax is None:
        ax = plt.gca()

    n = len(df)
    customer_idx = np.arange(1, n + 1)

    recency = df[Col.RECENCY].to_numpy()
    T = df[Col.T].to_numpy()

    if colors is None:
        colors = ["C0", "C1"]

    if len(colors) != 2:
        raise ValueError("colors must be a sequence of length 2")

    recency_color, T_color = colors

    ax.hlines(
        y=customer_idx, xmin=0, xmax=recency, linewidth=linewidth, color=recency_color
    )
    ax.hlines(y=customer_idx, xmin=recency, xmax=T, linewidth=linewidth, color=T_color)

    ax.scatter(x=recency, y=customer_idx, linewidth=linewidth, s=size, c=recency_color)
    ax.scatter(x=T, y=customer_idx, linewidth=linewidth, s=size, c=T_color)

    ax.set(
        xlabel="Time since first purchase",
        ylabel="Customer",
        xlim=(0 - padding, T.max() + padding),
        ylim=(1 - padding, n + padding),
        title="Customer Exposure",
    )

    if labels is None:
        labels = ["Recency", "T"]

    if len(labels) != 2:
        raise ValueError("labels must be a sequence of length 2")

    recency_label, T_label = labels

    legend_elements = [
        Line2D([0], [0], color=recency_color, label=recency_label),
        Line2D([0], [0], color=T_color, label=T_label),
    ]

    ax.legend(handles=legend_elements, loc="best")

    return ax


def _count_customers(customers: nw.LazyFrame, keys: list[str]) -> pd.DataFrame:
    """Count the customers sharing each combination of ``keys``, one row per combination.

    Grouping before collecting keeps the result small however many customers there are.
    """
    counts = _collect_small(customers.group_by(*keys).agg(nw.len().alias("n")))
    return pd.DataFrame({col: counts[col].to_numpy() for col in counts.columns})


def _active_by_period(
    data: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    spec: TimeSpec,
    show_pct: bool,
) -> pd.DataFrame:
    """Count each cohort's customers with a purchase in each period of ``spec``.

    A customer's cohort is the period of their first transaction, so every customer is
    active at age 0. Periods run from the cohort's first to the last period of the log,
    and periods without a purchase count as zero. Returns one row per cohort and age.
    """
    frame, _ = _prepare_transactions(data, customer_id_col, datetime_col, None, spec)
    active = (
        frame.select(customer_id_col, TempCol.PERIOD)
        .unique()
        .with_columns(
            nw.col(TempCol.PERIOD).min().over(customer_id_col).alias(TempCol.FIRST)
        )
    )
    counts = _count_customers(active, [TempCol.FIRST, TempCol.PERIOD])

    # Periods are day numbers; label them as the calendar periods they start.
    freq = _period_freq(spec)
    cohorts = pd.PeriodIndex(pd.to_datetime(counts[TempCol.FIRST], unit="D"), freq=freq)
    periods = pd.PeriodIndex(
        pd.to_datetime(counts[TempCol.PERIOD], unit="D"), freq=freq
    )
    wide = pd.Series(counts["n"].to_numpy(), index=[cohorts, periods]).unstack(
        fill_value=0
    )
    wide = wide.reindex(
        columns=pd.period_range(cohorts.min(), periods.max(), freq=freq), fill_value=0
    )

    table = wide.rename_axis(index=Col.COHORT, columns="period").stack().reset_index()
    # Period ordinals of one frequency differ by the number of periods between them.
    table["cohort_age"] = table["period"].array.asi8 - table[Col.COHORT].array.asi8
    table = table[table["cohort_age"] >= 0].rename(columns={0: "value"})
    if show_pct:
        size = table.loc[table["cohort_age"] == 0].set_index(Col.COHORT)["value"]
        size = table[Col.COHORT].map(size)
        table["value"] = 100 * table["value"] / size
    return table


def _cohorts_from_summary(data: IntoFrame, cohort_col: str | None) -> pd.DataFrame:
    """Count customers by cohort, *recency* and *T* from a summary DataFrame.

    When no cohort column is available the acquisition cohort is recovered from *T*: a
    larger *T* means an earlier acquisition.
    """
    frame = nw.from_native(data).lazy()
    schema = frame.collect_schema()
    columns = schema.names()
    missing = [col for col in (Col.RECENCY, Col.T) if col not in columns]
    if missing:
        raise ValueError(
            f"Summary data must contain 'recency' and 'T' columns; missing {missing}. "
            "For a raw transaction log, use plot_transaction_cohorts instead."
        )
    # One missing T would otherwise make T.max() NaN and merge every derived cohort.
    frame = frame.drop_nulls([Col.RECENCY, Col.T])
    for col in (Col.RECENCY, Col.T):
        # Polars keeps NaN apart from null.
        if schema[col].is_float():
            frame = frame.filter(~nw.col(col).is_nan())

    if cohort_col is None and Col.COHORT in columns:
        cohort_col = Col.COHORT
    if cohort_col is not None and cohort_col not in columns:
        raise ValueError(f"'{cohort_col}' is not a column of the provided data.")

    if cohort_col is not None:
        cohort = nw.col(cohort_col)
        # Dates as local clock time, as _prepare_transactions reads transactions;
        # collecting would turn zoned times into UTC and move them across periods.
        dtype = schema[cohort_col]
        if isinstance(dtype, nw.Date):
            cohort = cohort.cast(nw.Datetime)
        elif isinstance(dtype, nw.Datetime) and dtype.time_zone is not None:
            cohort = cohort.dt.replace_time_zone(None)
        customers = frame.select(cohort.alias(Col.COHORT), Col.RECENCY, Col.T)
        return _count_customers(customers, [Col.COHORT, Col.RECENCY, Col.T])

    counts = _count_customers(frame, [Col.RECENCY, Col.T])
    T = counts[Col.T].to_numpy().astype(float)
    counts[Col.COHORT] = np.rint(T.max() - T).astype(np.int64)
    if counts[Col.COHORT].nunique() == 1:
        warnings.warn(
            "All customers share the same 'T', so they collapse into a single cohort. "
            "Supply 'cohort_col' to group customers explicitly.",
            UserWarning,
            stacklevel=3,
        )
    return counts


def _cohort_retention_table(customers: pd.DataFrame, show_pct: bool) -> pd.DataFrame:
    """Count customers still active at each cohort age, one row per cohort and age.

    Each row of *customers* stands for ``n`` customers.
    """
    frames = []

    for label, group in customers.groupby(Col.COHORT, sort=True):
        # Only ages that every member was observed through; past a member's own T,
        # their lapse is unknown, not churn.
        n_ages = int(np.floor(group[Col.T].min()))
        if n_ages < 1:
            continue
        ages = np.arange(n_ages)
        # A customer is retained at age ``a`` when their last observed activity falls
        # strictly after it, which makes the resulting curve non-increasing in age.
        n = group["n"].to_numpy()
        surviving = n @ (group[Col.RECENCY].to_numpy()[:, None] > ages[None, :])
        value = 100 * surviving / n.sum() if show_pct else surviving
        frames.append(
            pd.DataFrame({Col.COHORT: label, "cohort_age": ages, "value": value})
        )

    if not frames:
        raise ValueError(
            "No cohort has a full period of follow-up, so there is nothing to plot."
        )

    return pd.concat(frames, ignore_index=True)


def _compact_count(value: float) -> str:
    """Format a count in at most five characters, as 950, 9,999, 118k or 2.0M."""
    if np.isnan(value):
        return ""
    # Each cut-off sits where rounding would carry, so 9,950,000 prints "10M", not
    # "10.0M", and 999,500 prints "1.0M", not "1000k".
    size = abs(value)
    if size >= 9_950_000:
        return f"{value / 1e6:.0f}M"
    if size >= 999_500:
        return f"{value / 1e6:.1f}M"
    if size >= 9_999.5:
        return f"{value / 1e3:.0f}k"
    return f"{value:,.0f}"


def _plot_retention(
    table: pd.DataFrame,
    *,
    show_pct: bool,
    annot: bool | None,
    title: str | None,
    xlabel: str | None,
    ylabel: str,
    ax: plt.Axes | None,
    x_axis: str,
    **kwargs,
) -> plt.Axes:
    """Draw a retention table, one row per cohort and cohort age, as a heatmap.

    With ``x_axis='calendar'`` the cohorts must be periods; columns then run over every
    period from the first to the last, with labels slanted so they do not run together.
    """
    calendar = x_axis == "calendar"
    if calendar:
        column = table[Col.COHORT] + table["cohort_age"]
        default_xlabel = "Time Period"
    else:
        column = table["cohort_age"]
        default_xlabel = "Cohort Age"
    pivot = table.assign(column=column).pivot(
        index=Col.COHORT, columns="column", values="value"
    )
    pivot = pivot.sort_index().sort_index(axis=1)
    if calendar:
        # Periods no cohort reached still get a column, so the axis has no silent gaps.
        pivot = pivot.reindex(
            columns=pd.period_range(pivot.columns.min(), pivot.columns.max())
        )
    # Text labels: seaborn reads Period rows through the deprecated PeriodIndex.values,
    # and prints datetimes to the nanosecond.
    pivot.index = pivot.index.astype(str)
    pivot.columns = pivot.columns.astype(str)

    small = pivot.size <= _MAX_ANNOT_CELLS
    if annot is None:
        annot = small

    fmt = kwargs.pop("fmt", None)
    if show_pct:
        cbar_format = mtick.FuncFormatter(lambda y, _: f"{y:.0f}%")
        default_title = "Cohort Retention Rate (%)"
        fmt = ".0f" if fmt is None else fmt
    else:
        cbar_format = mtick.FuncFormatter(lambda y, _: _compact_count(y))
        default_title = "Cohort Customer Counts"

    def label(value: float) -> str:
        if np.isnan(value):
            return ""
        if fmt is None:
            return _compact_count(value)
        # Empty cells make the table float, which integer formats such as "d" refuse.
        return format(int(value) if float(value).is_integer() else value, fmt)

    labels = pivot.map(label) if annot else None
    widest = labels.map(len).to_numpy().max() if labels is not None else 0
    # Width of a cell that fits the widest label, in font sizes.
    cell_ems = _DIGIT_EMS * widest / _LABEL_FILL

    owns_figure = ax is None
    if ax is None:
        # A new figure, so a second chart neither draws over the first nor inherits
        # its aspect and tick labels, and the resizing below touches no figure of the
        # caller's.
        _, ax = plt.subplots()

    kwargs.setdefault("cmap", "viridis_r")
    # Square, outlined cells suit small tables; on hundreds of daily columns they squash
    # the chart into a strip and the grid lines cover the cells.
    kwargs.setdefault("square", small)
    if small:
        kwargs.setdefault("linewidths", 0.2)
        kwargs.setdefault("linecolor", "black")
    # Whole-number ticks, so a narrow range does not print rounded repeats.
    kwargs.setdefault(
        "cbar_kws", {"format": cbar_format, "ticks": mtick.MaxNLocator(integer=True)}
    )

    n_texts = len(ax.texts)
    sns.heatmap(
        pivot,
        annot=labels.to_numpy() if labels is not None else False,
        fmt="",
        ax=ax,
        **kwargs,
    )
    # Styles such as arviz-darkgrid draw their grid through the empty cells.
    ax.grid(False)
    # Only the cell labels; text the caller drew on ``ax`` keeps its size.
    cell_texts = ax.texts[n_texts:]

    def cell_size() -> tuple[float, float]:
        """Width and height of one cell, in points."""
        ax.apply_aspect()
        # Display extent rather than the figure size, which a SubFigure does not have.
        box = ax.get_window_extent()
        points = 72 / ax.figure.dpi
        return (
            box.width * points / pivot.shape[1],
            box.height * points / pivot.shape[0],
        )

    def fitting_fontsize() -> float:
        """Largest font size at which the widest label fits its cell."""
        cell_width, cell_height = cell_size()
        return min(cell_width / cell_ems, 0.6 * cell_height)

    default_size = plt.rcParams["font.size"]
    if owns_figure:
        # Square cells stop growing once they fill the axes' height; widening past that
        # only adds blank space, so it is capped there and at _MAX_WIDEN overall.
        fig_height = ax.figure.get_size_inches()[1]
        max_cell = (
            ax.get_position(original=True).height * fig_height * 72 / pivot.shape[0]
        )
        # Widen a figure this function made until the cell labels are wide enough for
        # the default font size and, on a calendar, the slanted period labels clear each
        # other. Only the width: a wider figure cannot make cells taller.
        scale = default_size * cell_ems / cell_size()[0] if cell_texts else 1.0
        ticks = ax.get_xticklabels()
        if calendar and len(ticks) == pivot.shape[1]:
            scale = max(
                scale, _SLANT_SPACING * ticks[0].get_fontsize() / cell_size()[0]
            )
        scale = min(scale, _MAX_WIDEN)
        if kwargs["square"]:
            scale = min(scale, max_cell / cell_size()[0])
        if scale > 1:
            fig_width, fig_height = ax.figure.get_size_inches()
            ax.figure.set_size_inches(fig_width * scale, fig_height)

    annot_kws = kwargs.get("annot_kws") or {}
    if cell_texts and not {"size", "fontsize"} & annot_kws.keys():
        fontsize = min(fitting_fontsize(), _MAX_LABEL_SCALE * default_size)
        for text in cell_texts:
            text.set_fontsize(fontsize)

    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    if calendar:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    ax.set(
        title=default_title if title is None else title,
        xlabel=default_xlabel if xlabel is None else xlabel,
        ylabel=ylabel,
    )

    return ax


def plot_cohorts(
    data: IntoFrame,
    *,
    cohort_col: str | None = None,
    x_axis: Literal["cohort_age", "calendar"] = "cohort_age",
    time_unit: str | None = None,
    week_start: str | None = None,
    show_pct: bool = False,
    annot: bool | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str = "Cohort",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot observed cohort retention from summary data as a heatmap.

    Each row is a cohort and each column a cohort age, with cells reporting how many of
    that cohort were still active. This describes the observed data only; no model is
    fitted or consulted. The data is the summary consumed by ``BetaGeoModel``,
    ``ModifiedBetaGeoModel``, ``ParetoNBDModel``, ``BetaGeoBetaBinomModel`` and
    ``ShiftedBetaGeoModel``. To plot the share of each cohort that purchased in each
    period, which needs the full transaction log, use :func:`plot_transaction_cohorts`.

    A customer counts as retained at cohort age ``a`` when their last observed activity falls
    strictly after ``a``. Note what this means for the first column, because it differs by
    model family. ``ShiftedBetaGeoModel`` records *recency* as the one-indexed period of the
    last contract renewal, so *recency* is always at least 1 and age 0 is 100% by
    construction. In RFM data *recency* is elapsed time since the first purchase, which is 0
    for one-time buyers, so age 0 sits below 100% and reads as the repeat-purchase rate.
    Percentages are always relative to the full cohort size. Each cohort runs to the
    shortest *T* among its members, the last age at which all of them were observed.

    Parameters
    ----------
    data : DataFrame
        Any dataframe supported by Narwhals holding *recency* and *T*.
    cohort_col : str, optional
        Column holding the cohort label. Defaults to ``"cohort"`` when that column is
        present. If neither is available the acquisition cohort is derived from *T*, since a
        larger *T* implies an earlier acquisition. Rows are sorted by label, so use dates or
        labels that sort in time order, such as ``"2025-01"``, for a chronological chart.
    x_axis : {"cohort_age", "calendar"}, optional
        ``'cohort_age'`` indexes columns by periods since the cohort started, giving a
        rectangular chart. ``'calendar'`` places cohorts on a shared timeline, giving an
        upper-triangular chart; it needs a cohort column of date, datetime or period
        dtype, holding any date inside each cohort's first period, and *time_unit*. Default:
        ``'cohort_age'``.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Calendar period that *recency* and *T* count in. Required by
        ``x_axis='calendar'``; with dated cohorts on either axis, dates within one period
        form one cohort.
    week_start : str, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``.
    show_pct : bool, optional
        Default: *False*. Show retention as a percentage of the cohort's starting size rather
        than as customer counts. Counts from 10,000 up are shortened, as in 118k or 2.0M.
    annot : bool, optional
        Write the value into each cell. Defaults to *True* for small matrices and *False*
        beyond 200 cells, where the annotations stop being readable.
    title : str, optional
        Figure title
    xlabel : str, optional
        Figure xlabel. Defaults to ``"Cohort Age"`` or ``"Time Period"`` after *x_axis*.
    ylabel : str, optional
        Figure ylabel
    ax : matplotlib.Axes, optional
        A matplotlib Axes instance. Creates new axes instance by default.
    kwargs
        Passed into the seaborn.heatmap command.
        Cells are square by default; pass ``square=False`` to fill the axes. *fmt*
        formats the cell labels, as in ``fmt=".1f"``.

    Returns
    -------
    axes : matplotlib.AxesSubplot

    Raises
    ------
    ValueError
        If *data* lacks *recency* or *T*, if *cohort_col* is not a column of *data*, if
        *x_axis* or *time_unit* is not a recognized option, if ``x_axis='calendar'`` and
        *time_unit* is missing or the cohorts are not dates, or if no cohort has a full period of follow-up.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.clv import plot_cohorts

        plot_cohorts(rfm_data, show_pct=True)

    """
    if x_axis not in ("cohort_age", "calendar"):
        raise ValueError("'x_axis' must be one of 'cohort_age' or 'calendar'.")
    if x_axis == "calendar" and time_unit is None:
        raise ValueError(
            "x_axis='calendar' needs time_unit, the period that recency and T count in."
        )
    if time_unit is not None:
        freq = _period_freq(_resolve_time_spec(None, time_unit, week_start))

    customers = _cohorts_from_summary(data, cohort_col)
    cohorts = customers[Col.COHORT]
    if isinstance(cohorts.dtype, pd.PeriodDtype):
        cohorts = customers[Col.COHORT] = cohorts.dt.start_time
    if x_axis == "calendar" and not pd.api.types.is_datetime64_any_dtype(cohorts):
        # Only real dates place cohorts on a calendar; text labels are never parsed.
        raise ValueError(
            "x_axis='calendar' needs a cohort column of date or datetime dtype, "
            f"not {cohorts.dtype}."
        )
    if time_unit is not None and pd.api.types.is_datetime64_any_dtype(cohorts):
        # Before grouping, so dates within one period form one cohort on either axis.
        customers[Col.COHORT] = cohorts.dt.to_period(freq)
    table = _cohort_retention_table(customers, show_pct)

    return _plot_retention(
        table,
        show_pct=show_pct,
        annot=annot,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        x_axis=x_axis,
        **kwargs,
    )


def plot_transaction_cohorts(
    transactions: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    *,
    time_unit: str = "day",
    week_start: str | None = None,
    x_axis: Literal["calendar", "cohort_age"] = "calendar",
    show_pct: bool = False,
    annot: bool | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str = "Cohort",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot how many of each cohort purchased in each period, from a transaction log.

    A customer's cohort is the period of their first transaction, and they count as
    active in every period of *time_unit* with at least one transaction. Every customer
    is active at age 0, and later periods can rise and fall as customers lapse and
    return, as is usual for non-contractual businesses. Periods run up to the last period
    of the log, which may be incomplete.

    For the share of each cohort whose last purchase falls after each age, which can only
    fall with age, summarise the log with :func:`rfm_summary` and pass it to
    :func:`plot_cohorts`.

    Parameters
    ----------
    transactions : DataFrame
        Any dataframe supported by Narwhals holding *customer_id_col* and *datetime_col*,
        which must have a datetime or date dtype.
    customer_id_col : str
        Column denoting the customer ID.
    datetime_col : str
        Column denoting the transaction datetimes.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Calendar period that defines cohorts and the steps of the axis. Default: ``"day"``.
    week_start : str, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``.
    x_axis : {"calendar", "cohort_age"}, optional
        ``'calendar'`` places cohorts on a shared timeline, giving the familiar
        upper-triangular chart. ``'cohort_age'`` indexes columns by periods since the cohort
        started, giving a rectangular chart. Default: ``'calendar'``.
    show_pct : bool, optional
        Default: *False*. Show active customers as a percentage of the cohort's size rather
        than as customer counts. Counts from 10,000 up are shortened, as in 118k or 2.0M.
    annot : bool, optional
        Write the value into each cell. Defaults to *True* for small matrices and *False*
        beyond 200 cells, where the annotations stop being readable.
    title : str, optional
        Figure title
    xlabel : str, optional
        Figure xlabel. Defaults to ``"Time Period"`` or ``"Cohort Age"`` after *x_axis*.
    ylabel : str, optional
        Figure ylabel
    ax : matplotlib.Axes, optional
        A matplotlib Axes instance. Creates new axes instance by default.
    kwargs
        Passed into the seaborn.heatmap command. The colour scale tops out at the highest
        value after age 0, which would otherwise wash out every later period; pass *vmax*
        to change it.
        Cells are square by default; pass ``square=False`` to fill the axes. *fmt*
        formats the cell labels, as in ``fmt=".1f"``.

    Returns
    -------
    axes : matplotlib.AxesSubplot

    Raises
    ------
    ValueError
        If *x_axis* or *time_unit* is not a recognized option.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.clv import plot_transaction_cohorts

        plot_transaction_cohorts(transactions, "id", "date", time_unit="month")

    """
    if x_axis not in ("calendar", "cohort_age"):
        raise ValueError("'x_axis' must be one of 'calendar' or 'cohort_age'.")

    spec = _resolve_time_spec(None, time_unit, week_start)
    table = _active_by_period(
        transactions, customer_id_col, datetime_col, spec, show_pct
    )

    # Age 0 holds the whole cohort; scaling colours to later ages keeps them apart.
    vmax = table.loc[table["cohort_age"] > 0, "value"].max()
    if vmax > 0:
        kwargs.setdefault("vmax", vmax)

    return _plot_retention(
        table,
        show_pct=show_pct,
        annot=annot,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        x_axis=x_axis,
        **kwargs,
    )


def _create_frequency_recency_meshes(
    max_frequency: int,
    max_recency: int,
) -> tuple[np.ndarray, np.ndarray]:
    frequency = np.arange(max_frequency + 1)
    recency = np.arange(max_recency + 1)
    mesh_frequency, mesh_recency = np.meshgrid(frequency, recency)

    return mesh_frequency, mesh_recency


def plot_frequency_recency_matrix(
    model: BetaGeoModel | ParetoNBDModel,
    future_t: int = 1,
    max_frequency: int | None = None,
    max_recency: int | None = None,
    title: str | None = None,
    xlabel: str = "Customer's Historical Frequency",
    ylabel: str = "Customer's Recency",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot expected purchases in *future_t* time periods as a heatmap based on customer population *frequency* and *recency*.

    Parameters
    ----------
    model: CLV model
        A fitted CLV model.
    future_t: float, optional
        Future time periods over which to run predictions.
    max_frequency: int, optional
        The maximum *frequency* to plot. Defaults to max observed *frequency*.
    max_recency: int, optional
        The maximum *recency* to plot. This also determines the age of the customer. Defaults to max observed *recency*.
    title: str, optional
        Figure title
    xlabel: str, optional
        Figure xlabel
    ylabel: str, optional
        Figure ylabel
    ax: plt.Axes, optional
        A matplotlib axes instance. Creates new axes instance by default.
    kwargs
        Passed into the matplotlib.imshow command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    """  # noqa: E501
    if max_frequency is None:
        max_frequency = int(model.data[Col.FREQUENCY].max())

    if max_recency is None:
        max_recency = int(model.data[Col.RECENCY].max())

    mesh_frequency, mesh_recency = _create_frequency_recency_meshes(
        max_frequency=max_frequency,
        max_recency=max_recency,
    )

    # create dataframe for model input
    transaction_data = pd.DataFrame(
        {
            Col.CUSTOMER_ID: np.arange(mesh_recency.size),  # placeholder
            Col.FREQUENCY: mesh_frequency.ravel(),
            Col.RECENCY: mesh_recency.ravel(),
            Col.T: max_recency,
        }
    )

    # run model predictions to create heatmap values
    Z = (
        model.expected_purchases(
            data=transaction_data,
            future_t=future_t,
        )
        .mean(("draw", "chain"))
        .values.reshape(mesh_recency.shape)
    )

    if ax is None:
        ax = plt.subplot(111)

    pcm = ax.imshow(Z, **kwargs)
    if title is None:
        title = (
            "Expected Number of Future Purchases for {} Unit{} of Time,".format(
                future_t, "s"[future_t == 1 :]
            )
            + "\nby Frequency and Recency of a Customer"
        )

    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )

    _force_aspect(ax)

    # plot colorbar beside matrix
    plt.colorbar(pcm, ax=ax)

    return ax


def plot_probability_alive_matrix(
    model: BetaGeoModel | ParetoNBDModel,
    max_frequency: int | None = None,
    max_recency: int | None = None,
    title: str = "Probability Customer is Alive,\nby Frequency and Recency of a Customer",
    xlabel: str = "Customer's Historical Frequency",
    ylabel: str = "Customer's Recency",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot probability alive matrix as a heatmap based on customer population *frequency* and *recency*.

    Parameters
    ----------
    model: CLV model
        A fitted CLV model.
    max_frequency: int, optional
        The maximum *frequency* to plot. Defaults to max observed *frequency*.
    max_recency: int, optional
        The maximum *recency* to plot. This also determines the age of the customer. Defaults to max observed *recency*.
    title: str, optional
        Figure title
    xlabel: str, optional
        Figure xlabel
    ylabel: str, optional
        Figure ylabel
    ax: plt.Axes, optional
        A matplotlib axes instance. Creates new axes instance by default.
    kwargs
        Passed into the matplotlib.imshow command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    """
    if max_frequency is None:
        max_frequency = int(model.data[Col.FREQUENCY].max())

    if max_recency is None:
        max_recency = int(model.data[Col.RECENCY].max())

    mesh_frequency, mesh_recency = _create_frequency_recency_meshes(
        max_frequency=max_frequency,
        max_recency=max_recency,
    )

    # create dataframe for model input
    transaction_data = pd.DataFrame(
        {
            Col.CUSTOMER_ID: np.arange(mesh_recency.size),  # placeholder
            Col.FREQUENCY: mesh_frequency.ravel(),
            Col.RECENCY: mesh_recency.ravel(),
            Col.T: max_recency,
        }
    )

    # run model predictions to create heatmap values
    Z = (
        model.expected_probability_alive(data=transaction_data)
        .mean(("draw", "chain"))
        .values.reshape(mesh_recency.shape)
    )

    interpolation = kwargs.pop("interpolation", "none")

    if ax is None:
        ax = plt.subplot(111)

    pcm = ax.imshow(Z, interpolation=interpolation, **kwargs)

    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )
    _force_aspect(ax)

    # plot colorbar beside matrix
    plt.colorbar(pcm, ax=ax)

    return ax


# pandas period alias of each time unit, for the optional date index.
_PERIOD_ALIASES = {"day": "D", "month": "M", "quarter": "Q", "year": "Y"}
# pandas names a week by its last day, the day before ``week_start``.
_WEEK_ENDS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


def _period_freq(spec: TimeSpec) -> str:
    """Pandas period frequency of ``spec.unit``, weeks starting on ``week_start``."""
    if spec.unit == "week":
        return f"W-{_WEEK_ENDS[spec.week_start_offset]}"
    return _PERIOD_ALIASES[spec.unit]


def _expected_cumulative_transactions(
    model: BetaGeoModel | ParetoNBDModel,
    transactions: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    t: int,
    granularity: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    set_index_date: bool = False,
) -> pd.DataFrame:
    """
    Aggregate actual and expected cumulative transactions over time for a fitted ``BetaGeoModel`` or ``ParetoNBDModel``.

    This function follows the formulation on page 8 of [1]_. Specifically, we take only customers who have made their
    first transaction before the specified number of ``t`` time periods, run ``expected_purchases_new_customer()``
    for all remaining time periods, then sum across the customer population.

    Adapted from legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/utils.py#L506

    Parameters
    ----------
    model:
        A fitted ``BetaGeoModel`` or ``ParetoNBDModel``.
    transactions : DataFrame
        Any dataframe supported by Narwhals, containing *customer_id_col* and
        *datetime_col*, which must have a datetime or date dtype.
    customer_id_col : string
        Column in the *transactions* DataFrame denoting the *customer_id*.
    datetime_col :  string
        Column in the *transactions* DataFrame denoting datetimes purchase were made.
    t: int
        Number of periods of ``granularity`` since the earliest transaction for which
        we want to aggregate cumulative transactions.
    granularity : string, optional
        Calendar period in which a customer's purchases count as one transaction:
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``. Defaults to the period
        of ``time_unit``.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Unit the model was fitted in. Default ``"day"``. It must be the period of
        ``granularity`` or a whole number of them, as with daily periods and a
        model in weeks; the result then has one row per ``time_unit``.
    week_start : string, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``.
    set_index_date: bool, optional
        Set to True to return a dataframe with a period index.

    Returns
    -------
    pandas.DataFrame
        Dataframe containing columns for actual and predicted values, one row per
        ``time_unit``.

    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005),
    A Note on Implementing the Pareto/NBD Model in MATLAB.
    http://brucehardie.com/notes/008/
    """
    spec = _resolve_time_spec(granularity, time_unit, week_start)
    period_days = TIME_UNIT_DAYS[spec.unit]
    step = TIME_UNIT_DAYS[spec.time_unit] / period_days
    if not step.is_integer():
        raise ValueError(
            f"time_unit {time_unit!r} is not a whole number of {spec.unit}s; use the "
            "unit of the granularity or a multiple of it."
        )
    step = int(step)

    frame, _ = _prepare_transactions(
        transactions, customer_id_col, datetime_col, None, spec
    )
    # Two small tables, one row per period: the customers who buy in it, and those
    # among them who buy for the first time.
    active = _collect_small(
        frame.group_by(TempCol.PERIOD).agg(
            nw.col(customer_id_col).n_unique().alias("n")
        )
    )
    first = _collect_small(
        frame.group_by(customer_id_col)
        .agg(nw.col(TempCol.PERIOD).min())
        .group_by(TempCol.PERIOD)
        .agg(nw.len().alias("n"))
    )
    start = int(first[TempCol.PERIOD].min())

    def per_period(counts: nw.DataFrame) -> np.ndarray:
        """Return the counts of periods 0 to ``t`` after the log's first purchase."""
        days = counts[TempCol.PERIOD].to_numpy() - start
        # Whole periods: starts of n calendar periods are within a few days of n
        # times the mean period length.
        index = np.rint(days / period_days).astype(int)
        result = np.zeros(t + 1)
        result[index[index <= t]] = counts["n"].to_numpy()[index <= t]
        return result

    new_customers = per_period(first)
    repeat_purchases = per_period(active) - new_customers

    # Expected purchases of one new customer after 1 to ``t`` periods, in the
    # model's unit. The id column only labels the rows.
    # TODO: This does not currently support a covariate model
    horizons = np.arange(1, t + 1) / step
    expected = (
        model.expected_purchases_new_customer(
            pd.DataFrame({Col.CUSTOMER_ID: horizons, Col.NEW_CUSTOMER_T: horizons})
        )
        .mean(dim=("chain", "draw"))
        .to_numpy()
    )
    # At each period, every earlier cohort adds its size times the expected
    # purchases of a customer of its age.
    predicted = np.convolve(new_customers[:t], expected)[:t]
    actual = np.cumsum(repeat_purchases[:t])

    # One row per time unit: the last period of each.
    index: pd.Index | range = range(t // step)
    if set_index_date:
        index = pd.period_range(
            pd.Timestamp("1970-01-01") + pd.Timedelta(days=start),
            periods=t,
            freq=_period_freq(spec),
        )[step - 1 :: step]
    return pd.DataFrame(
        {"actual": actual[step - 1 :: step], "predicted": predicted[step - 1 :: step]},
        index=index,
    )


def plot_expected_purchases_over_time(
    model: BetaGeoModel | ParetoNBDModel,
    purchase_history: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    t: int,
    plot_cumulative: bool = True,
    t_start_eval: int | None = None,
    *,
    granularity: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    set_index_date: bool = False,
    title: str | None = None,
    xlabel: str = "Time Periods",
    ylabel: str = "Purchases",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot actual and expected purchases over time for a fitted ``BetaGeoModel`` or ``ParetoNBDModel``.

    This function is based on the formulation on page 8 of [1]_. Specifically, we take only customers who have made
    their first purchase before the specified number of ``t`` time periods, and run
    ``expected_purchases_new_customer()`` for all remaining time periods. Results can be either cumulative or
    incremental.

    Adapted from the legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/plotting.py#L392

    Parameters
    ----------
    model :
        A fitted ``BetaGeoModel`` or ``ParetoNBDModel``.
    purchase_history : DataFrame
        Any dataframe supported by Narwhals, containing *customer_id_col* and
        *datetime_col*, which must have a datetime or date dtype.
    customer_id_col : string
        Column in the *purchases* DataFrame denoting the *customer_id*.
    datetime_col :  string
        Column in the *purchases* DataFrame denoting datetimes purchase were made.
    t : int
        Number of periods of ``granularity`` since the earliest purchase to include
        in the plot.
    plot_cumulative : bool
        Default: *True*
        Plot cumulative purchases over time. Set to *False* to plot incremental purchases.
    t_start_eval : int, optional
        If testing model on unobserved data, specify number of time units in training data to add an indicator for
        the start of the testing period.
    granularity : string, optional
        Calendar period in which a customer's purchases count as one transaction:
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``. Defaults to the period
        of ``time_unit``. Use the values the model's data was summarized with in
        :func:`~pymc_marketing.clv.rfm.rfm_summary`.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Unit the model was fitted in. Default ``"day"``. It must be the period of
        ``granularity`` or a whole number of them; the plot then has one point per
        ``time_unit``. Daily periods with a model in weeks work; daily periods with
        a model in months do not, because a month is no whole number of days.
    week_start : string, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``. Use the value the model's data was summarized with.
    set_index_date : bool, optional
        Set to True to plot against calendar periods instead of period numbers.
    title : str, optional
        Figure title
    xlabel : str, optional
        Figure xlabel
    ylabel : str, optional
        Figure ylabel
    ax : matplotlib.Axes, optional
        A matplotlib Axes instance. Creates new axes instance by default.
    kwargs
        Additional arguments to pass into the pandas.DataFrame.plot command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005),
       A Note on Implementing the Pareto/NBD Model in MATLAB.
       http://brucehardie.com/notes/008/
    """
    if ax is None:
        ax = plt.subplot(111)

    df_cum_purchases = _expected_cumulative_transactions(
        model=model,
        transactions=purchase_history,
        customer_id_col=customer_id_col,
        datetime_col=datetime_col,
        t=t,
        granularity=granularity,
        time_unit=time_unit,
        week_start=week_start,
        set_index_date=set_index_date,
    )

    if not plot_cumulative:
        df_cum_purchases = df_cum_purchases.diff()
        if title is None:
            title = "Tracking Incremental Transactions"
    else:
        if title is None:
            title = "Tracking Cumulative Transactions"

    # TODO: After utility func supports xarrays, refactor this for matplotlib API.
    ax = df_cum_purchases.plot(ax=ax, title=title, **kwargs)

    if t_start_eval:
        if set_index_date:
            x_vline = df_cum_purchases.index[int(t_start_eval)]
        else:
            x_vline = t_start_eval
        ax.axvline(x=x_vline, color="r", linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_expected_purchases_ppc(
    model,
    ppc: str = "posterior",
    max_purchases: int = 10,
    samples: int = 1000,
    random_seed: int = 45,
    ax: plt.Axes | Sequence[plt.Axes] | None = None,
    plot_type: str = "hist",
    **kwargs,
) -> plt.Axes | tuple[plt.Axes, plt.Axes]:
    """Plot a prior or posterior predictive check for the customer purchase frequency distribution.

    ``ParetoNBDModel``, ``BetaGeoBetaBinomModel``, ``BetaGeoModel`` and ``ModifiedBetaGeoModel`` are supported.

    Adapted from legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/plotting.py#L25

    Parameters
    ----------
    model : CLVModel
        A built CLV model is required for prior predictive checks, and a fitted model for posterior predictive checks.
    ppc : string, optional
        Type of predictive check to perform. Options are 'prior' or 'posterior'; defaults to 'posterior'.
    max_purchases : int, optional
        Cutoff for bars of purchase counts to plot. Only used when ``plot_type`` is 'hist'. Default is 10.
    samples : int, optional
        Number of samples to draw for prior predictive checks. This is not used for posterior predictive checks.
    random_seed : int, optional
        Random seed to fix sampling results
    ax : matplotlib.Axes or sequence of matplotlib.Axes, optional
        A matplotlib Axes instance, or a pair of Axes when ``plot_type`` is 'ecdf'. Creates new axes
        instance(s) by default.
    plot_type : string, optional
        Type of plot to produce. Options are 'hist' for a bar chart of estimated vs observed purchase
        counts, or 'ecdf' for an ECDF plot with a 95% simultaneous confidence band and a companion
        difference plot.
        Defaults to 'hist'.
    **kwargs
        Additional arguments to pass into the pandas.DataFrame.plot command when ``plot_type`` is
        'hist'. When ``plot_type`` is 'ecdf', ``num_trials`` and ``confidence_level`` can be passed
        to control the confidence band.

    Returns
    -------
    axes : matplotlib.AxesSubplot, or tuple of two matplotlib.AxesSubplot when ``plot_type`` is 'ecdf'

    Notes
    -----
    The confidence band of the 'ecdf' plot assumes a continuous reference CDF, which does not hold
    for integer purchase counts, so its coverage is only approximately the nominal level. It also
    assumes that CDF is known rather than estimated, so it warns when the predictive samples behind
    it are too few relative to the number of customers.
    """
    if plot_type not in ("hist", "ecdf"):
        raise ValueError("Specify 'hist' or 'ecdf' for 'plot_type' parameter.")

    if plot_type == "ecdf":
        if ax is not None and not (
            np.shape(ax) == (2,) and all(isinstance(panel, plt.Axes) for panel in ax)
        ):
            raise ValueError(
                "Specify a sequence of two matplotlib Axes for 'ax' when 'plot_type' is 'ecdf'."
            )
        if max_purchases != 10:
            warnings.warn(
                "'max_purchases' is ignored when 'plot_type' is 'ecdf'.",
                UserWarning,
                stacklevel=2,
            )
    elif ax is None:
        ax = plt.subplot(111)
    elif not isinstance(ax, plt.Axes):
        raise ValueError(
            "Specify a single matplotlib Axes for 'ax' when 'plot_type' is 'hist'."
        )

    match ppc:
        # TODO: Revisit prior logic after adding PPC support for CLVModels in ModelBuilder
        case "prior":
            prior_idata = pm.sample_prior_predictive(
                draws=samples,
                model=model.model,
                random_seed=random_seed,
            )

            # obs_var must be retrieved from prior_idata if model has not been fit
            obs_freq = prior_idata.observed_data[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            ppc_freq = prior_idata.prior_predictive[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            title = "Prior Predictive Check for Customer Frequency"
            title_prefix = "Prior Predictive"
        case "posterior":
            obs_freq = model.idata.observed_data[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            # n_samples only takes effect for a point-estimate fit, where the posterior holds a
            # single draw; a sampled posterior already provides (chain * draw * customer) samples.
            # Only the ECDF band needs a precise reference CDF, so only it pays for the extra draws.
            ppc_freq = model.distribution_new_customer_recency_frequency(
                random_seed=random_seed,
                n_samples=_REFERENCE_DRAWS if plot_type == "ecdf" else 1,
            ).sel({Dim.OBS_VAR: Col.FREQUENCY})
            title = "Posterior Predictive Check for Customer Frequency"
            title_prefix = "Posterior Predictive"
        case _:
            raise NameError("Specify 'prior' or 'posterior' for 'ppc' parameter.")

    if plot_type == "ecdf":
        return _plot_expected_purchases_ecdf(
            observed=obs_freq.values.ravel(),
            ppc=ppc_freq.values.ravel(),
            title_prefix=title_prefix,
            random_seed=random_seed,
            ax=ax,
            **kwargs,
        )

    # convert estimated and observed xarrays into dataframes for plotting
    estimated = ppc_freq.to_dataframe().value_counts(normalize=True).sort_index()
    observed = obs_freq.to_dataframe().value_counts(normalize=True).sort_index()

    # PPC histogram plot
    ax = pd.DataFrame(
        {
            "Estimated": estimated.reset_index()["proportion"].head(max_purchases),
            "Observed": observed.reset_index()["proportion"].head(max_purchases),
        },
    ).plot(
        kind="bar",
        ax=ax,
        title=title,
        xlabel="Repeat Purchases",
        ylabel="% of Customer Population",
        rot=0.0,
        **kwargs,
    )
    return ax


def _plot_expected_purchases_ecdf(
    observed: np.ndarray,
    ppc: np.ndarray,
    title_prefix: str,
    random_seed: int,
    ax: plt.Axes | Sequence[plt.Axes] | None = None,
    num_trials: int = 500,
    confidence_level: float = 0.95,
) -> tuple[plt.Axes, plt.Axes]:
    """Plot an ECDF plot and companion difference plot against a simultaneous confidence band.

    The band of Sailynoja et al. (2021) assumes a continuous reference CDF, which does not hold for
    integer purchase counts, so its coverage is only approximately the nominal level.

    It also assumes the reference CDF is known rather than estimated. ``ppc`` therefore has to hold
    many more samples than ``observed``; otherwise both curves carry sampling error of the same
    order and the band comes out too narrow, failing models that fit perfectly well. Warns rather
    than raising when it does not, since the plot is still readable and a short fit is a legitimate
    thing to want to look at.
    """
    if observed.min() == observed.max():
        raise ValueError(
            "An ECDF plot requires more than one distinct observed purchase count."
        )

    if len(ppc) < _MIN_PPC_RATIO * len(observed):
        warnings.warn(
            "The confidence band treats the predictive CDF as known, which needs at least "
            f"{_MIN_PPC_RATIO} predictive samples per observation; got "
            f"{len(ppc) / len(observed):.3g}. The band is too narrow, so a well-fitting model can "
            "fall outside it. Increase 'samples' for a prior check, or fit the model with more "
            "draws for a posterior check.",
            UserWarning,
            stacklevel=3,
        )

    if ax is None:
        _, (ax_ecdf, ax_diff) = plt.subplots(2, 1, layout="constrained")
    else:
        ax_ecdf, ax_diff = ax

    # purchase counts are integers, so evaluate on the attainable counts
    x = np.arange(observed.min(), observed.max() + 1)
    # reference cdf estimated from the (prior or posterior) predictive samples
    z = _ecdf(ppc, x)
    lower, upper = simultaneous_band(
        z,
        n=len(observed),
        prob=confidence_level,
        n_simulations=num_trials,
        rng=np.random.default_rng(random_seed),
    )

    band_label = f"{confidence_level * 100:.4g}% simultaneous band"
    observed_ecdf = _ecdf(observed, x)

    ax_ecdf.step(x, observed_ecdf, where="post", label="Observed")
    ax_ecdf.fill_between(x, lower, upper, step="post", alpha=0.2, label=band_label)
    ax_ecdf.set_title(f"{title_prefix} ECDF Plot")
    ax_ecdf.set_xlabel("Purchases per Customer")
    ax_ecdf.set_ylabel("Proportion of Customers")
    ax_ecdf.legend()

    ax_diff.step(x, observed_ecdf - z, where="post", label="Observed")
    ax_diff.fill_between(
        x, lower - z, upper - z, step="post", alpha=0.2, label=band_label
    )
    ax_diff.set_title(f"{title_prefix} Difference Plot")
    ax_diff.set_xlabel("Purchases per Customer")
    ax_diff.set_ylabel("Deviation from Expected Proportion")
    ax_diff.legend()

    return ax_ecdf, ax_diff


def _ecdf(sample: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical CDF of ``sample`` evaluated at ``x``."""
    return np.searchsorted(np.sort(sample), x, side="right") / len(sample)


def simultaneous_band(
    z: np.ndarray,
    n: int,
    prob: float,
    n_simulations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute a simultaneous confidence band for an empirical CDF.

    Returns the band that contains the whole ECDF of ``n`` independent draws, at every evaluation
    point at once, with probability about ``prob``. The evaluation points are given by the values
    ``z`` of the reference CDF there, so the band applies to any distribution, discrete or
    continuous. This is the simulation method of Säilynoja et al. [1]_, for a single sample.

    Parameters
    ----------
    z : ndarray
        Reference CDF at the evaluation points, each value in [0, 1] and sorted in increasing order.
        For a predictive check, this is the ECDF of the predictive draws at the points where the
        observed ECDF is evaluated.
    n : int
        Number of draws behind the ECDF that the band is for, such as the number of observations.
    prob : float
        Simultaneous coverage probability of the band, in (0, 1), for example 0.95.
    n_simulations : int
        Number of ECDFs of uniform samples to simulate when calibrating the band. More simulations
        give a less noisy band at linear cost.
    rng : numpy.random.Generator
        Random number generator for the simulations.

    Returns
    -------
    lower : ndarray
        Lower bound of the band at each point of ``z``, as a proportion of ``n``.
    upper : ndarray
        Upper bound of the band at each point of ``z``, as a proportion of ``n``.

    See Also
    --------
    plot_expected_purchases_ppc : Draws this band around the observed ECDF when ``plot_type`` is
        'ecdf'.

    Notes
    -----
    The ECDF count at a point where the reference CDF equals :math:`z_j` is
    :math:`\mathrm{Binomial}(n, z_j)`. Each simulation draws ``n`` uniforms, takes their ECDF at
    ``z``, and records :math:`\gamma`, the smallest pointwise level whose binomial band contains
    that ECDF at every point. The band is the pointwise binomial band at the ``prob`` quantile of
    :math:`\gamma`, so it contains the whole ECDF with probability ``prob``, up to Monte Carlo error.

    With integer data the simulated levels tie, and the quantile often equals one of them exactly.
    Such ties resolve towards the wider band, so the band keeps the ECDFs that set its level.

    The band treats ``z`` as known. When ``z`` is estimated from predictive draws, use many more
    draws than ``n``; otherwise the band comes out too narrow.

    This function replaces ``simulate_confidence_bands`` and ``get_pointwise_confidence_band``,
    which arviz-stats removed in version 1.4.0.

    References
    ----------
    .. [1] Säilynoja, T., Bürkner, P.-C., and Vehtari, A. (2022). "Graphical test for discrete
       uniformity and its applications in goodness-of-fit evaluation and multiple sample
       comparison". *Statistics and Computing*, 32, 32. https://doi.org/10.1007/s11222-022-10090-6

    Examples
    --------
    Check the observed purchase counts against a predictive distribution:

    .. code-block:: python

        import numpy as np

        from pymc_marketing.clv.plotting import simultaneous_band

        rng = np.random.default_rng(42)
        observed = rng.poisson(2.0, size=500)
        predictive = rng.poisson(2.0, size=50_000)

        x = np.arange(observed.max() + 1)
        z = np.searchsorted(np.sort(predictive), x, side="right") / predictive.size
        lower, upper = simultaneous_band(
            z, n=observed.size, prob=0.95, n_simulations=500, rng=rng
        )

        observed_ecdf = (
            np.searchsorted(np.sort(observed), x, side="right") / observed.size
        )
        np.all((lower <= observed_ecdf) & (observed_ecdf <= upper))
    """
    gamma = np.empty(n_simulations)
    for i in range(n_simulations):
        counts = np.searchsorted(np.sort(rng.uniform(size=n)), z, side="right")
        lower_tail = np.min(bdtr(counts, n, z))
        upper_tail = np.min(1 - bdtr(counts - 1, n, z))
        gamma[i] = 1 - 2 * min(lower_tail, upper_tail)
    # Integer counts make gamma tie, so the quantile can equal a simulated level exactly; widen by
    # far more than rounding error so the band keeps the ECDF that set it, as the simulation did.
    tail = (1 - np.quantile(gamma, prob)) / 2 - 1e-12
    return binom.ppf(tail, n, z) / n, binom.ppf(1 - tail, n, z) / n


def _force_aspect(ax: plt.Axes, aspect=1):
    im = ax.get_images()
    extent = im[0].get_extent()
    ax.set_aspect(abs((extent[1] - extent[0]) / (extent[3] - extent[2])) / aspect)
