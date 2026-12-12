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
"""Layout shared by the splits: matrix, current/future dataset, attributes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.kernel import (
    CUSTOM_ADSTOCK_NOTE,
    is_builtin_adstock,
)
from pymc_marketing.mmm.incrementality.preparation import evaluates_on_full_axis
from pymc_marketing.mmm.incrementality.results import PeriodIncrements
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.names.mmm import Dim

if TYPE_CHECKING:
    from pymc_marketing.mmm.counterfactual import PeriodWindow
    from pymc_marketing.mmm.spend_reach import SpendReach


INCOMPLETE_SPLIT_NOTE = (
    "Some periods' carryover runs past the end of the fitted data; future is "
    "NaN there, and so is current where that carryover falls inside the "
    "current window."
)


def row_of_dates(
    dates: pd.DatetimeIndex, periods: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> np.ndarray:
    """Map each date to the spend period it falls in.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The fitted date axis.
    periods : list of tuple
        ``(start, end)`` of each spend period, in row order.

    Returns
    -------
    np.ndarray
        Per date, the index of its period, or ``-1`` for a date in none of them.
    """
    row_of = np.full(len(dates), -1)
    for row, (start, end) in enumerate(periods):
        row_of[(dates >= start) & (dates <= end)] = row
    return row_of


def scatter_by_cohort(
    values: np.ndarray,
    landed: np.ndarray,
    *,
    row_of: np.ndarray,
    lag: int,
    columns: np.ndarray | None = None,
) -> None:
    """Add one lag's landed contribution to its spend periods' rows, in place.

    What lands on date :math:`t` at lag ``lag`` was spent on :math:`t - lag`, so
    it goes to that date's row, in column :math:`t`.  Spend dates outside every
    period are dropped.

    Parameters
    ----------
    values : np.ndarray
        The matrix, ``(chain, draw, row, realization_date, *rest)``.
    landed : np.ndarray
        What this lag puts on each date, ``(chain, draw, date, *rest)``, on the
        fitted dates.
    row_of : np.ndarray
        Per date, its row, or ``-1``; see :func:`row_of_dates`.
    lag : int
        The lag *landed* was taken at.
    columns : np.ndarray, optional
        Per fitted date, its column in *values*, or ``-1`` for a date that is not
        a column.  By default the columns are the fitted dates themselves.
    """
    spent = np.arange(len(row_of) - lag)
    rows = row_of[spent]
    in_rows = rows >= 0
    realized = spent[in_rows] + lag
    rows = rows[in_rows]
    if columns is not None:
        placed = columns[realized] >= 0
        rows, realized, target = (
            rows[placed],
            realized[placed],
            columns[realized][placed],
        )
    else:
        target = realized
    values[:, :, rows, target] += landed[:, :, realized]


def finish_counterfactual_matrix(
    fitted: FittedState,
    matrix: xr.DataArray,
    reach: SpendReach,
    *,
    notes: list[str],
    estimand: str,
    method: str,
    frequency: Frequency,
    counterfactual_spend_factor: float,
) -> xr.DataArray:
    """Order the dims of a counterfactual matrix and describe it.

    The pipeline and the closed form both call this once their matrix is
    laid out, so the two return the same dimension order, notes and
    attributes.

    Parameters
    ----------
    matrix : xr.DataArray
        As :func:`carryover_band_to_matrix` returns it.
    reach : SpendReach
        What the spend probe measured for the evaluation behind *matrix*.
    notes : list of str
        Notes already collected on how to read the result.
    estimand, method : str
        As passed to :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    frequency : Frequency
        Aggregation of the spend periods.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.

    Returns
    -------
    xr.DataArray
        *matrix*, transposed and with its attributes set.
    """
    mode = fitted.model.adstock.mode
    if not bool(matrix.coords["observed"].all()):
        note = (
            "Some periods' carryover runs past the end of the fitted data; "
            "those entries are NaN with observed=False, and the row sums "
            "count only the part the data covers"
        )
        # Only a forward-only kernel with a measured reach keeps the observed
        # cells independent of what comes after the data, so that the
        # skipped tail is all a row sum misses.
        if mode == ConvMode.After and not reach.requires_full_axis:
            note += (
                ", a lower bound on those periods' effect whenever more "
                "spend never lowers the response on a later date"
            )
        notes.append(note + ".")

    dim_order = ["chain", "draw", "spend_date", "realization_date", Dim.CHANNEL]
    if frequency == "all_time":
        dim_order.remove("spend_date")

    matrix = matrix.transpose(*dim_order, *fitted.model.dims)

    matrix.attrs = carryover_attrs(
        fitted,
        reach,
        estimand=estimand,
        method=method,
        frequency=frequency,
        counterfactual_spend_factor=counterfactual_spend_factor,
        notes=notes,
    )

    return matrix


def finish_allocation_matrix(
    fitted: FittedState,
    matrix: xr.DataArray,
    complete: list[bool],
    reach: SpendReach,
    *,
    rule: str,
    method: str,
    frequency: Frequency,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> xr.DataArray:
    """Mark each row's completeness, order the dims and describe the allocation.

    Called by the pipeline's and the closed form's allocation once the
    matrix holds the fitted dates only.

    Parameters
    ----------
    matrix : xr.DataArray
        The allocation on the fitted dates.
    complete : list of bool
        Per row, whether its carryover lands within the fitted dates.
    reach : SpendReach
        What the spend probe measured for the evaluation behind *matrix*.
    rule : str
        The allocation rule, echoed into ``assumptions``.
    method : str
        Echoed into the result's attributes.
    frequency : Frequency
        Aggregation of the spend periods.
    start_ts, end_ts : pd.Timestamp
        The validated range of spend periods.

    Returns
    -------
    xr.DataArray
        *matrix* with a ``complete`` coordinate, transposed, with attributes.
    """
    matrix = matrix.assign_coords(
        complete=complete[0] if frequency == "all_time" else ("spend_date", complete)
    )

    notes = [
        "The allocation covers the fitted dates only: attributing a date "
        "past the data would need spend that has not happened, so there is "
        "no observed=False tail and each row is the part of the period's "
        "effect the data can show.",
    ]
    dates = fitted.data.dates
    if start_ts <= dates[0] and end_ts >= dates[-1]:
        notes.append(
            "Columns sum to channel_contribution less its value at zero "
            "spend, which is nil for a saturation through the origin."
        )
    else:
        notes.append(
            "start_date and end_date keep only some spend periods, so each "
            "column sums to the part of channel_contribution (less its "
            "value at zero spend) that those periods produced, not to all "
            "of it."
        )
    if not is_builtin_adstock(fitted.model.adstock):
        notes.append(CUSTOM_ADSTOCK_NOTE)
    if not all(complete):
        notes.append(
            "Rows with complete=False are periods whose carryover runs past "
            "the end of the fitted data.  Their entries are exact, but the "
            "part landing after the last fitted date is not in the matrix, "
            "so reducing them to current vs future value understates future "
            "value."
        )

    dim_order = ["chain", "draw", "spend_date", "realization_date", Dim.CHANNEL]

    if frequency == "all_time":
        dim_order.remove("spend_date")

    matrix = matrix.transpose(*dim_order, *fitted.model.dims)

    matrix.attrs = carryover_attrs(
        fitted,
        reach,
        estimand="allocation",
        method=method,
        frequency=frequency,
        counterfactual_spend_factor=0.0,
        notes=notes,
        extra_assumptions={"allocation_rule": rule},
    )
    return matrix


def on_fitted_dates(fitted: FittedState, matrix: xr.DataArray) -> xr.DataArray:
    """Give a matrix of per-period bands the fitted dates as its columns.

    The bands only cover the dates the requested periods move, and any past
    the last fitted date are not data.  Every other fitted date is a cell no
    requested period reaches, so it is ``0``, and an observed zero.

    Parameters
    ----------
    matrix : xr.DataArray
        As :func:`carryover_band_to_matrix` returns it.

    Returns
    -------
    xr.DataArray
        *matrix* with ``realization_date`` equal to the fitted dates.
    """
    dates = fitted.data.dates
    within = matrix.realization_date.values <= dates[-1]
    matrix = matrix.isel(realization_date=within)
    # reindex would fill the non-index ``observed`` coordinate with NaN.
    observed = matrix.coords["observed"].reindex(
        realization_date=dates, fill_value=True
    )
    return (
        matrix.drop_vars("observed")
        .reindex(realization_date=dates, fill_value=0.0)
        .assign_coords(observed=observed)
    )


def stack_current_future(
    current: Sequence[xr.DataArray],
    future: Sequence[xr.DataArray],
    complete: Sequence[bool],
    *,
    spend_dates: pd.DatetimeIndex,
    period_starts: pd.DatetimeIndex,
    frequency: Frequency,
    custom_dims: Sequence[str],
) -> xr.Dataset:
    """Stack each period's current and future value into one dataset.

    Parameters
    ----------
    current, future : sequence of xr.DataArray
        One per period, in period order, each with dims
        ``(chain, draw, channel, *custom_dims)`` in any order.
    complete : sequence of bool
        Per period, whether its carryover is fully observed.
    spend_dates, period_starts : pd.DatetimeIndex
        Per period, its end, which labels ``spend_date``, and its start.
    frequency : Frequency
        Aggregation of the spend periods.  ``"all_time"`` keeps
        ``spend_date`` as a scalar coordinate instead of a dimension.
    custom_dims : sequence of str
        The model's own dimensions, placed last.

    Returns
    -------
    xr.Dataset
        ``current``, ``future`` and ``future_share``, the future value over
        current plus future, ``NaN`` where that total is zero.  Coordinates
        ``period_start`` and ``complete`` sit on ``spend_date``.
    """
    index = pd.Index(spend_dates, name="spend_date")

    return current_future_dataset(
        xr.concat(current, dim=index),
        xr.concat(future, dim=index),
        complete,
        period_starts=period_starts,
        frequency=frequency,
        custom_dims=custom_dims,
    )


def current_future_dataset(
    current: xr.DataArray,
    future: xr.DataArray,
    complete: Sequence[bool],
    *,
    period_starts: pd.DatetimeIndex,
    frequency: Frequency,
    custom_dims: Sequence[str],
) -> xr.Dataset:
    """Assemble current, future and future share into the split's dataset.

    The pipeline stacks one array per period into it, the closed form passes
    every period at once.

    Parameters
    ----------
    current, future : xr.DataArray
        Dims ``(chain, draw, spend_date, channel, *custom_dims)`` in any
        order, with ``spend_date`` labelled by each period's end.
    complete : sequence of bool
        Per period, whether its carryover is fully observed.
    period_starts : pd.DatetimeIndex
        Per period, its start.
    frequency : Frequency
        Aggregation of the spend periods.  ``"all_time"`` keeps
        ``spend_date`` as a scalar coordinate instead of a dimension.
    custom_dims : sequence of str
        The model's own dimensions, placed last.

    Returns
    -------
    xr.Dataset
        ``current``, ``future`` and ``future_share``, the future value over
        current plus future, ``NaN`` where that total is zero.  Coordinates
        ``period_start`` and ``complete`` sit on ``spend_date``.
    """
    total = current + future
    result = xr.Dataset(
        {
            "current": current,
            "future": future,
            "future_share": (future / total).where(total != 0),
        }
    ).assign_coords(
        period_start=("spend_date", period_starts),
        complete=("spend_date", list(complete)),
    )

    dim_order = ["chain", "draw", "spend_date", Dim.CHANNEL, *custom_dims]
    if frequency == "all_time":
        result = result.squeeze("spend_date", drop=False)
        dim_order.remove("spend_date")

    return result.transpose(*dim_order)


def carryover_attrs(
    fitted: FittedState,
    reach: SpendReach,
    *,
    estimand: str,
    method: str,
    frequency: Frequency,
    counterfactual_spend_factor: float,
    notes: list[str],
    extra_assumptions: dict | None = None,
) -> dict:
    """Describe a carryover result in attributes ``to_netcdf`` can write.

    Parameters
    ----------
    reach : SpendReach
        What the spend probe measured for the evaluation behind the result.
    estimand, method : str
        As passed to :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    frequency : Frequency
        Aggregation of the spend periods.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.
    notes : list of str
        Caller-specific notes on how to read the result; the ones every
        carryover result shares are appended here.
    extra_assumptions : dict, optional
        Further JSON-serializable entries for ``assumptions``.

    Returns
    -------
    dict
        ``estimand``, ``method``, ``effective_horizon`` (omitted when the
        probe could not bound the reach), and ``assumptions`` and
        ``warnings`` as JSON strings.  A list attribute would not survive
        ``to_netcdf``: the scipy engine, the one a plain install has,
        refuses it, and h5netcdf reads an empty list back as a float array
        and a single note as a bare string.
    """
    notes = list(notes)
    if reach.requires_full_axis:
        note = (
            "The spend probe could not bound the perturbation's reach, or an "
            "effect asks for evaluation_mode='full', so each period was "
            "evaluated on the full date axis.  No carryover horizon is "
            "reported.  observed=False marks the dates past the fitted axis "
            "up to the longest lag the probe measured for a node whose reach "
            "it could bound, and at least the adstock kernel's own trailing "
            "lags.  This is a lower bound on what the data cannot show."
        )
        if fitted.model.adstock.mode == ConvMode.After:
            # Under a leading kernel the dates before a period are kept, and
            # the mode warning already says so.
            note += (
                "  Dates before a period are excluded by convention rather "
                "than measured to be zero."
            )
        notes.append(note)
    elif reach.uncut_date_paths and fitted.model.adstock.mode == ConvMode.After:
        # Any other mode is on the full axis anyway.
        listing = ", ".join(repr(name) for name in reach.uncut_date_paths)
        notes.append(
            f"The posterior variables {listing} have a 'date' dimension and "
            "are not cut to evaluation windows, so every period uses the "
            "full date axis, where they line up with the dates they were "
            "fitted on."
        )
    if fitted.model.time_varying_media:
        notes.append(
            "time_varying_media scales the contribution on each realization "
            "date by that date's latent multiplier, held at its posterior "
            "values; the split reflects those draws, not the adstock alone."
        )
    assumptions = {
        "adstock_first": bool(fitted.model.adstock_first),
        "normalize": bool(getattr(fitted.model.adstock, "normalize", False)),
        "mode": str(fitted.model.adstock.mode),
        "l_max": int(fitted.model.adstock.l_max),
        "link": str(fitted.model.link),
        "time_varying_media": bool(fitted.model.time_varying_media),
        "frequency": frequency,
        "counterfactual_spend_factor": float(counterfactual_spend_factor),
        "evaluation": (
            "full_axis" if evaluates_on_full_axis(fitted, reach) else "window"
        ),
        **(extra_assumptions or {}),
    }
    attrs: dict = {"estimand": estimand, "method": method}
    if reach.max_lag is not None:
        attrs["effective_horizon"] = int(reach.max_lag)
    attrs["assumptions"] = json.dumps(assumptions)
    attrs["warnings"] = json.dumps(notes)
    return attrs


def carryover_band_to_matrix(
    increments: PeriodIncrements[xr.DataArray], frequency: Frequency
) -> xr.DataArray:
    """Lay per-period increment bands out as a spend x realization matrix.

    Each period contributes one row, labelled ``spend_date`` by the period's
    end (the same label
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.compute_incremental_contribution`
    stamps on its ``date``).  The columns are the union of every row's realization
    dates.  Three kinds of entry result:

    - on the row's band and on the fitted axis: the model's per-date
      increment;
    - on the row's band but past the fitted axis: ``NaN``, with
      ``observed=False`` (see :func:`~pymc_marketing.mmm.incrementality.readouts._append_unobserved_tail`);
    - off the row's band: ``0``.  With a windowed evaluation the probe
      (:class:`~pymc_marketing.mmm.spend_reach.SpendProbe`) measured the
      window to contain every date the perturbation moves, so these entries
      are zero by construction.  Under full-axis evaluation the band
      follows ``adstock.mode``.  With ``ConvMode.After`` it starts at the
      period itself and runs to the axis end, and the dates before the
      period are excluded by convention: a node that reduces over ``date``
      can move them, and keeping them would make rows overlap.  A leading
      kernel keeps the dates before the period, where it places real mass:
      under ``ConvMode.Before`` and ``ConvMode.Overlap`` the band starts at
      the axis start and ends at the axis end.

    A sum over ``realization_date`` with xarray's default ``skipna`` therefore
    reproduces :meth:`~pymc_marketing.mmm.incrementality.Incrementality.compute_incremental_contribution` exactly.

    Parameters
    ----------
    increments : PeriodIncrements
        Per-period bands, from :func:`~pymc_marketing.mmm.incrementality.pipeline.compute_increments` with
        :class:`~pymc_marketing.mmm.incrementality.readouts.PeriodBand`.
    frequency : Frequency
        Aggregation frequency; ``"all_time"`` drops ``spend_date``.

    Returns
    -------
    xr.DataArray
        Dims ``(chain, draw, spend_date, realization_date, *out_dims)``,
        with a ``period_start`` coordinate on ``spend_date`` and a boolean
        ``observed`` coordinate on ``(spend_date, realization_date)``.

    Raises
    ------
    ValueError
        If a band's dates are missing from the realization axis, which the
        union makes impossible.
    """
    bands = increments.periods
    windows = increments.windows.windows
    realization = bands[0].indexes["realization_date"]
    for band in bands[1:]:
        realization = realization.union(band.indexes["realization_date"])

    template = bands[0]
    out_dims = tuple(map(str, template.dims[3:]))
    n_rows, n_cols = len(bands), len(realization)
    values = np.zeros(
        (
            template.sizes["chain"],
            template.sizes["draw"],
            n_rows,
            n_cols,
            *(template.sizes[dim] for dim in out_dims),
        ),
        dtype=template.dtype,
    )
    observed = np.ones((n_rows, n_cols), dtype=bool)
    for row, band in enumerate(bands):
        cols = realization.get_indexer(band.indexes["realization_date"])
        if (cols < 0).any():  # pragma: no cover - the union contains them
            raise ValueError("A band's dates are missing from the matrix axis.")
        values[:, :, row, cols] = band.values
        observed[row, cols] = band.coords["observed"].values

    coords = {
        name: coord
        for name, coord in template.coords.items()
        if name in ("chain", "draw", *out_dims)
    }
    return matrix_from_arrays(
        values,
        observed,
        realization=realization,
        windows=windows,
        coords=coords,
        out_dims=out_dims,
        frequency=frequency,
    )


def matrix_from_arrays(
    values: np.ndarray,
    observed: np.ndarray,
    *,
    realization: pd.DatetimeIndex,
    windows: Sequence[PeriodWindow],
    coords: dict,
    out_dims: Sequence[str],
    frequency: Frequency,
) -> xr.DataArray:
    """Wrap a spend x realization array in the carryover matrix's coordinates.

    Both routes build the matrix through this, so their layouts match: the
    pipeline fills the array from per-period bands, the closed form from the
    adstock kernel.

    Parameters
    ----------
    values : np.ndarray
        The entries, ``(chain, draw, spend_date, realization_date, *out_dims)``.
    observed : np.ndarray
        ``(spend_date, realization_date)``; ``False`` where the data ends
        before the entry's date.
    realization : pd.DatetimeIndex
        The columns.
    windows : sequence of PeriodWindow
        One per row, in row order, for the rows' labels.
    coords : dict
        Coordinates of ``chain``, ``draw`` and *out_dims*.
    out_dims : sequence of str
        Dimensions after ``realization_date``.
    frequency : Frequency
        Aggregation of the spend periods; ``"all_time"`` drops ``spend_date``.

    Returns
    -------
    xr.DataArray
        Dims ``(chain, draw, spend_date, realization_date, *out_dims)`` with
        ``period_start`` and ``observed`` coordinates.
    """
    matrix = xr.DataArray(
        values,
        dims=("chain", "draw", "spend_date", "realization_date", *out_dims),
        coords={
            **coords,
            "spend_date": [window.end for window in windows],
            "realization_date": realization,
        },
    ).assign_coords(
        period_start=("spend_date", [window.start for window in windows]),
        observed=(("spend_date", "realization_date"), observed),
    )
    if frequency == "all_time":
        # Keep the period's bounds as scalar coordinates, so a reduction can
        # still tell current from future dates.
        matrix = matrix.squeeze("spend_date", drop=False)
    return matrix
