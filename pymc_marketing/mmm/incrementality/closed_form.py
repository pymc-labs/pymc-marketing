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
"""The ``method="closed_form"`` route."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import EvaluationWindows
from pymc_marketing.mmm.incrementality.carryover import (
    INCOMPLETE_SPLIT_NOTE,
    carryover_attrs,
    current_future_dataset,
    finish_allocation_matrix,
    finish_counterfactual_matrix,
    matrix_from_arrays,
    on_fitted_dates,
    row_of_dates,
    scatter_by_cohort,
)
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.guards import (
    CLOSED_FORM_REQUIREMENT,
    refuse_allocation_spend_factor,
    refuse_dedicated_rows,
    refuse_unsupported_closed_form,
    validate_closed_form_reach,
)
from pymc_marketing.mmm.incrementality.kernel import (
    adstock_kernel,
    adstock_terms,
    kernel_trailing_lags,
)
from pymc_marketing.mmm.incrementality.periods import (
    current_window_end,
    dates_past_the_data,
    tail_dates,
)
from pymc_marketing.mmm.incrementality.posterior import (
    quiet_posterior_predictive_log,
    transformation_parameters,
)
from pymc_marketing.mmm.incrementality.preparation import (
    PreparedEvaluation,
    prepare_evaluation,
)
from pymc_marketing.mmm.incrementality.reducers import (
    CentralTendency,
    IdentityLinkReducer,
)
from pymc_marketing.names.mmm import Dim

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState
    from pandas.tseries.offsets import BaseOffset


@dataclass(frozen=True)
class ClosedFormInputs:
    r"""A prepared evaluation plus the saturated spend the closed form reads.

    Parameters
    ----------
    prepared : PreparedEvaluation
        The validated request, posterior, probe and windows.
    saturated : xr.DataArray
        :math:`\beta g(x_t) - \beta g(f x_t)` in original scale, per date and
        draw, signed like the pipeline's increments.
    labels : mapping
        ``chain`` and ``draw`` coordinates of the (subsampled) posterior.
    """

    prepared: PreparedEvaluation
    saturated: xr.DataArray
    labels: Mapping[str, np.ndarray]


def _closed_form_inputs(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    central_tendency: CentralTendency,
    counterfactual_spend_factor: float,
    lags: int | None = None,
) -> ClosedFormInputs:
    r"""Probe the model and evaluate the saturation stage, for the closed form.

    Runs :func:`~pymc_marketing.mmm.incrementality.preparation.prepare_evaluation`, refuses a media transform the spend
    probe finds to mix channels, and evaluates the change in saturated
    spend :math:`V_t` once for all dates.

    Parameters
    ----------
    frequency, start_date, end_date, num_samples, random_state, central_tendency
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.
    lags : int, optional
        For a current/future split, the lags after each spend date that count
        as current, checked against the measured reach.

    Returns
    -------
    ClosedFormInputs
        The probe, the windows and the saturated spend.

    Raises
    ------
    ValueError
        If ``central_tendency`` is unknown, ``counterfactual_spend_factor`` is
        negative, the date range is out of range, or *lags* is past the
        measured reach.
    NotImplementedError
        When the spend probe cannot verify that the effect of a change in
        spend dies out within the fitted dates and no further than the
        kernel reaches, or cannot establish that each channel's column
        depends on that channel's spend alone.
    """
    adstock = fitted.model.adstock
    prepared = prepare_evaluation(
        fitted,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        num_samples=num_samples,
        random_state=random_state,
        central_tendency=central_tendency,
        counterfactual_spend_factor=counterfactual_spend_factor,
        include_carryover=True,
        validate_reach=partial(
            validate_closed_form_reach,
            kernel_lags=kernel_trailing_lags(adstock.l_max, adstock.mode),
            lags=lags,
        ),
    )
    # The probe is the closed form's only use of the evaluator, so the lease
    # ends with it rather than with the matrix the caller builds afterwards.
    try:
        # No channel-dependent effects reach this point: the guards refused them.
        probed = prepared.probed
        refuse_dedicated_rows(
            probed.probe.mixes_channels(non_date_dims=probed.evaluator.non_date_dims),
            requirement=CLOSED_FORM_REQUIREMENT,
        )

        # The identity link is one of the guards, so the reducer only rescales.
        reducer = cast(IdentityLinkReducer, prepared.reducer)
        posterior = prepared.posterior
        labels = {dim: posterior[dim].values for dim in ("chain", "draw")}
        saturated = (
            _saturated_media(fitted, posterior, counterfactual_spend_factor)
            * reducer.scale
        ).sel(labels)
    finally:
        prepared.release()
    return ClosedFormInputs(prepared=prepared, saturated=saturated, labels=labels)


def split_closed_form(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    estimand: str,
    method: str,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    counterfactual_spend_factor: float,
    central_tendency: CentralTendency,
) -> xr.DataArray:
    r"""Build the matrix of ``method="closed_form"`` without evaluating any period.

    With saturation first, a cohort's increment on lag :math:`l` is
    :math:`w_l V_s`: the adstock's kernel times
    :math:`V_s = \beta g(x_s) - \beta g(f x_s)`, the change in the
    saturated spend.  Both are read off the posterior, the second by
    evaluating the saturation stage alone, and no period is evaluated.  What
    the model's structure rules out is refused first; what only the spend
    probe can establish (a saturation that carries spend over a window or
    mixes channels) is refused after the probe, with the checks the
    allocation makes.  The layout is that of the pipeline route, entry for entry, and
    both estimands give the same numbers here: the model is additively
    separable across cohorts, where a counterfactual and an allocation
    coincide.

    Parameters
    ----------
    frequency, start_date, end_date, num_samples, random_state
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    counterfactual_spend_factor, central_tendency
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    estimand : {"counterfactual", "allocation"}
        Which layout to return.
    method : str
        Echoed into the result's attributes.

    Returns
    -------
    xr.DataArray
        As :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.

    Raises
    ------
    ValueError
        For ``estimand="allocation"`` with a ``counterfactual_spend_factor``
        other than ``0``, for a random adstock or saturation parameter
        missing from the posterior, if ``central_tendency`` is unknown, or
        if the date range is out of range.
    NotImplementedError
        For a model outside the class the closed form is exact for (see
        :func:`~pymc_marketing.mmm.incrementality.guards.refuse_unsupported_closed_form`); when the spend probe
        cannot verify that the effect of a change in spend dies out within
        the fitted dates and no further than the kernel reaches, or cannot
        establish that each channel's column depends on that channel's
        spend alone.
    """
    if estimand == "allocation":
        refuse_allocation_spend_factor(counterfactual_spend_factor)
    refuse_unsupported_closed_form(fitted)

    inputs = _closed_form_inputs(
        fitted,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        num_samples=num_samples,
        random_state=random_state,
        central_tendency=central_tendency,
        counterfactual_spend_factor=counterfactual_spend_factor,
    )
    prepared = inputs.prepared
    probed, windows = prepared.probed, prepared.windows
    freq_offset = prepared.freq_offset
    weights = adstock_kernel(fitted, prepared.posterior, divides=False)
    matrix = _closed_form_matrix(
        fitted,
        inputs.saturated,
        weights.sel(inputs.labels),
        periods=prepared.periods,
        windows=windows,
        tail_lags=probed.reach.max_lag,
        freq_offset=freq_offset,
        frequency=frequency,
    )
    start_ts, end_ts = prepared.start_ts, prepared.end_ts

    if estimand == "counterfactual":
        return finish_counterfactual_matrix(
            fitted,
            matrix,
            probed.reach,
            notes=[],
            estimand=estimand,
            method=method,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

    complete = [
        bool(done)
        for done in np.atleast_1d(
            matrix.coords["observed"].all("realization_date").values
        )
    ]
    return finish_allocation_matrix(
        fitted,
        on_fitted_dates(fitted, matrix),
        complete,
        probed.reach,
        rule="separable_cohorts",
        method=method,
        frequency=frequency,
        start_ts=start_ts,
        end_ts=end_ts,
    )


def _saturated_media(
    fitted: FittedState, posterior: xr.Dataset, counterfactual_spend_factor: float
) -> xr.DataArray:
    r"""Evaluate how much the saturation stage moves when spend is scaled.

    Per date and draw, :math:`\beta g(x_t) - \beta g(f x_t)` with
    :math:`f` the counterfactual spend factor, signed as the pipeline signs
    its increments: actual minus counterfactual for :math:`f \le 1`, the
    other way round above.  With :math:`f = 0` this is the saturated spend
    less its value at zero spend, so a saturation that does not pass
    through the origin is handled too.  When saturation runs before the
    adstock, ``channel_contribution`` is the adstock of these values.

    The spend goes in as the model sees it, divided by ``channel_scale``
    with a non-finite ratio taken as zero, mirroring the input scaling in
    :meth:`~pymc_marketing.mmm.mmm.MMM.build_model`.  Both spend levels are
    evaluated in one posterior-predictive run.

    Parameters
    ----------
    posterior : xr.Dataset
        The already subsampled posterior.
    counterfactual_spend_factor : float
        Multiplicative factor applied to spend in the counterfactual.

    Returns
    -------
    xr.DataArray
        The increment in the model's own units (the target scaled),
        ``(chain, draw, ...)`` with ``date`` among the other dimensions.
    """
    saturation = fitted.model.saturation
    # The model scales its input the same way when it builds the graph
    # (``channel_data / channel_scale`` with NaN and inf switched to 0, in
    # MMM.build_model).  That one is symbolic, so the two cannot share code;
    # keep them in step.
    spend = fitted.data.get_channel_data() / fitted.data.get_channel_scale()
    spend = spend.where(np.isfinite(spend), 0.0)
    parameters = transformation_parameters(posterior, saturation)

    # Both spend levels go through one application of the saturation: a
    # second application would create its parameters a second time.
    coords = {
        dim: np.asarray(coord)
        for dim, coord in spend.coords.items()
        if dim in spend.dims
    }
    coords["spend_level"] = np.asarray(["actual", "counterfactual"])
    with quiet_posterior_predictive_log():
        sampled = saturation._sample_response(
            "saturated_media",
            parameters,
            np.stack([spend.values, counterfactual_spend_factor * spend.values]),
            dims=("spend_level", *map(str, spend.dims)),
            coords=coords,
            core_dim=Dim.DATE,
            progressbar=False,
        )

    increment = sampled.sel(spend_level="actual", drop=True) - sampled.sel(
        spend_level="counterfactual", drop=True
    )
    return increment if counterfactual_spend_factor <= 1.0 else -increment


def _closed_form_matrix(
    fitted: FittedState,
    saturated: xr.DataArray,
    weights: xr.DataArray,
    *,
    periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    windows: EvaluationWindows,
    tail_lags: int | None,
    freq_offset: BaseOffset,
    frequency: Frequency,
) -> xr.DataArray:
    r"""Lay out :math:`A[s, u] = w_{u-s} V_s` as the pipeline route would.

    One pass over the kernel's lags: what lag :math:`l` lands on each date
    is :math:`w_l V_{t-l}`, and it
    goes to the period its spend date belongs to, so an aggregated period's
    row is the sum of its dates' cohorts.  The columns are those of the
    pipeline route, the evaluated dates of every period plus the dates past
    the fitted axis that a period's carryover reaches, and these are ``NaN``
    with ``observed=False``: carryover the model has but the data ends
    before.

    Parameters
    ----------
    saturated : xr.DataArray
        :math:`V_t` in original scale, ``(chain, draw, ...)`` with ``date``.
    weights : xr.DataArray
        The adstock kernel, with a ``"time since exposure"`` dimension.
    periods : list of tuple
        ``(start, end)`` of each spend period, the rows.
    windows : EvaluationWindows
        The periods' evaluation windows, for the rows' labels and columns.
    tail_lags : int
        Lags past a period's last fitted spend date that its carryover
        reaches.
    freq_offset : BaseOffset
        The data's date frequency.
    frequency : Frequency
        Aggregation of the spend periods.

    Returns
    -------
    xr.DataArray
        As :func:`~pymc_marketing.mmm.incrementality.carryover.carryover_band_to_matrix` returns it.
    """
    if tail_lags is None:  # pragma: no cover - refuse_unbounded_reach ran
        raise ValueError("An unbounded reach reached the closed form.")

    dates = fitted.data.dates
    out_dims = tuple(
        str(dim) for dim in saturated.dims if dim not in ("chain", "draw", Dim.DATE)
    )
    n_chains, n_draws = saturated.sizes["chain"], saturated.sizes["draw"]
    sizes = tuple(saturated.sizes[dim] for dim in out_dims)

    tails = [
        tail_dates(
            window=window,
            dates=dates,
            tail_lags=tail_lags,
            freq_offset=freq_offset,
        )
        for window in windows.windows
    ]
    realization = windows.windows[0].eval_dates
    for window, tail in zip(windows.windows, tails, strict=True):
        realization = realization.union(window.eval_dates).union(tail)

    # Straight into the matrix: it is the size of the result, and a second
    # array of that size to copy from would cost more than the kernel pass.
    values = np.zeros((n_chains, n_draws, len(periods), len(realization), *sizes))
    observed = np.ones((len(periods), len(realization)), dtype=bool)
    row_of = row_of_dates(dates, periods)
    columns = realization.get_indexer(dates)
    for lag, term in enumerate(adstock_terms(weights, saturated)):
        scatter_by_cohort(
            values,
            term.transpose("chain", "draw", Dim.DATE, *out_dims).values,
            row_of=row_of,
            lag=lag,
            columns=columns,
        )
    for row, tail in enumerate(tails):
        tail_columns = realization.get_indexer(tail)
        values[:, :, row, tail_columns] = np.nan
        observed[row, tail_columns] = False

    return matrix_from_arrays(
        values,
        observed,
        realization=realization,
        windows=windows.windows,
        coords={
            "chain": saturated["chain"].values,
            "draw": saturated["draw"].values,
            **{dim: saturated.coords[dim].values for dim in out_dims},
        },
        out_dims=out_dims,
        frequency=frequency,
    )


def current_future_closed_form(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    lags: int,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    counterfactual_spend_factor: float,
    central_tendency: CentralTendency,
) -> xr.Dataset:
    r"""Build the current/future split of ``method="closed_form"`` without a matrix.

    Date :math:`s`, spent in period :math:`P`, puts :math:`V_s \sum_{l \le m}
    w_l` on the dates up to the period's current end, :math:`m` data periods
    after it.  With :math:`W = \sum_l w_l` and :math:`C(m)` the share of the
    kernel within :math:`m` lags, that is :math:`V_s W\,C(m)`, and the rest
    of :math:`V_s W` is future.  A period's value is the sum over its dates.
    At ``frequency="original"`` :math:`m` is the one constant ``horizon`` and
    :math:`C` is the share
    :meth:`~pymc_marketing.mmm.components.adstock.AdstockTransformation.cumulative_weights`
    returns; at an aggregated frequency :math:`m` is the number of data
    periods left in the reporting period, which depends on the date.  Both
    read the cumulative kernel from one sampling, and no period-by-date
    matrix is built.

    ``NaN`` follows the pipeline: ``future`` where a period's carryover runs
    past the data, ``current`` too when that carryover falls inside the
    current window.

    Parameters
    ----------
    frequency, start_date, end_date, num_samples, random_state
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`.
    counterfactual_spend_factor, central_tendency
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`.
    lags : int
        Lags after each spend date that count as current, already validated.

    Returns
    -------
    xr.Dataset
        As :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`.
    """
    inputs = _closed_form_inputs(
        fitted,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        num_samples=num_samples,
        random_state=random_state,
        central_tendency=central_tendency,
        counterfactual_spend_factor=counterfactual_spend_factor,
        lags=lags,
    )
    prepared = inputs.prepared
    adstock = fitted.model.adstock
    reach, windows = prepared.probed.reach, prepared.windows.windows
    max_lag = reach.max_lag
    if max_lag is None:  # pragma: no cover - refuse_unbounded_reach ran
        raise ValueError("An unbounded reach reached the closed form.")

    # The kernel's weight within each lag, W C(m), read off one sampling of
    # the kernel.  Its last entry is the whole kernel, so the future part is
    # exactly zero for a date whose window covers it.
    cumulative = (
        adstock_kernel(fitted, prepared.posterior, divides=False)
        .sel(inputs.labels)
        .cumsum(Dim.TIME_SINCE_EXPOSURE)
    )

    dates = fitted.data.dates
    offset = prepared.freq_offset
    saturated = inputs.saturated
    out_dims = tuple(
        str(dim) for dim in saturated.dims if dim not in ("chain", "draw", Dim.DATE)
    )
    row_of = row_of_dates(dates, prepared.periods)
    current_end = pd.DatetimeIndex(
        [
            current_window_end(window.end, lags=lags, freq_offset=offset)
            for window in windows
        ]
    )
    spent, counted = _lags_within_window(
        dates,
        row_of,
        current_end,
        l_max=adstock.l_max,
        max_lag=max_lag,
        freq_offset=offset,
    )

    cohorts = saturated.isel(date=spent)
    within = cumulative.isel(
        {Dim.TIME_SINCE_EXPOSURE: xr.DataArray(counted, dims=Dim.DATE)}
    )
    within = within.assign_coords(date=cohorts[Dim.DATE].values)
    whole = cumulative.isel({Dim.TIME_SINCE_EXPOSURE: -1}, drop=True)
    order = ("chain", "draw", Dim.DATE, *out_dims)
    rows = row_of[spent]

    current = _sum_by_period(
        (cohorts * within).transpose(*order).values, rows, len(windows)
    )
    future = _sum_by_period(
        (cohorts * (whole - within)).transpose(*order).values, rows, len(windows)
    )

    cut, current_unobserved, future_unobserved = _cut_periods(
        dates, row_of, current_end, max_lag=max_lag, freq_offset=offset
    )
    current[:, :, current_unobserved] = np.nan
    future[:, :, future_unobserved] = np.nan

    coords = {
        **inputs.labels,
        "spend_date": pd.Index([window.end for window in windows], name="spend_date"),
        **{dim: saturated.coords[dim].values for dim in out_dims},
    }
    dims = ("chain", "draw", "spend_date", *out_dims)
    result = current_future_dataset(
        xr.DataArray(current, dims=dims, coords=coords),
        xr.DataArray(future, dims=dims, coords=coords),
        list(~cut),
        period_starts=pd.DatetimeIndex([window.start for window in windows]),
        frequency=frequency,
        custom_dims=list(fitted.model.dims),
    )

    notes: list[str] = []
    if cut.any():
        notes.append(INCOMPLETE_SPLIT_NOTE)
    result.attrs = carryover_attrs(
        fitted,
        reach,
        estimand="counterfactual",
        method="closed_form",
        frequency=frequency,
        counterfactual_spend_factor=counterfactual_spend_factor,
        notes=notes,
    )
    result.attrs["horizon"] = lags

    return result


def _lags_within_window(
    dates: pd.DatetimeIndex,
    row_of: np.ndarray,
    current_end: pd.DatetimeIndex,
    *,
    l_max: int,
    max_lag: int,
    freq_offset: BaseOffset,
) -> tuple[np.ndarray, np.ndarray]:
    """Count, for each spend date, the kernel lags inside its current window.

    Lag :math:`l` of spend on date :math:`s` lands :math:`l` data periods
    later, and it is current if that date is on or before the window's end.
    Lags past the kernel carry no weight, so the count stops at
    ``l_max - 1``.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The fitted date axis.
    row_of : np.ndarray
        Per date, its period, or ``-1``; see :func:`~pymc_marketing.mmm.incrementality.carryover.row_of_dates`.
    current_end : pd.DatetimeIndex
        Per period, the last date of its current window.
    l_max : int
        The adstock's number of kernel weights.
    max_lag : int
        The measured reach, how far past the data a window can need dates.
    freq_offset : BaseOffset
        The data's date frequency.

    Returns
    -------
    spent : np.ndarray
        Indices of the dates that belong to a period.
    counted : np.ndarray
        For each of them, the last lag that is current, ``0 .. l_max - 1``.
    """
    spent = np.flatnonzero(row_of >= 0)
    extended = dates_past_the_data(dates, periods=max_lag, freq_offset=freq_offset)
    position = np.searchsorted(
        extended.values, current_end.values[row_of[spent]], "right"
    )
    return spent, np.clip(position - 1 - spent, 0, l_max - 1)


def _cut_periods(
    dates: pd.DatetimeIndex,
    row_of: np.ndarray,
    current_end: pd.DatetimeIndex,
    *,
    max_lag: int,
    freq_offset: BaseOffset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the periods whose carryover the data cuts, and where that shows.

    A period is cut when its last spend date plus the reach lies past the
    last fitted date.  Its current value is then unobserved if the current
    window reaches the first date after the data, and its future value if
    the carryover runs past the window.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The fitted date axis.
    row_of : np.ndarray
        Per date, its period, or ``-1``; see :func:`~pymc_marketing.mmm.incrementality.carryover.row_of_dates`.
    current_end : pd.DatetimeIndex
        Per period, the last date of its current window.
    max_lag : int
        The measured reach, in data periods.
    freq_offset : BaseOffset
        The data's date frequency.

    Returns
    -------
    cut, current_unobserved, future_unobserved : np.ndarray
        Booleans per period.
    """
    n_dates = len(dates)
    last_spent = np.full(len(current_end), -1)
    spent = np.flatnonzero(row_of >= 0)
    np.maximum.at(last_spent, row_of[spent], spent)
    cut = (last_spent >= 0) & (last_spent + max_lag > n_dates - 1)

    extended = dates_past_the_data(dates, periods=max_lag, freq_offset=freq_offset)
    reached = extended.values[np.where(cut, last_spent + max_lag, 0)]
    # The first unobserved date comes from the last fitted one, since the
    # extended axis is empty past the data when the reach is zero.
    first_unobserved = dates[-1] + freq_offset
    current_unobserved = cut & np.asarray(first_unobserved <= current_end)
    future_unobserved = cut & (reached > current_end.values)
    return cut, current_unobserved, future_unobserved


def _sum_by_period(values: np.ndarray, rows: np.ndarray, n_rows: int) -> np.ndarray:
    """Sum per-date values into their periods.

    Parameters
    ----------
    values : np.ndarray
        ``(chain, draw, date, *rest)`` on the dates that belong to a period.
    rows : np.ndarray
        Each of those dates' period, non-decreasing.
    n_rows : int
        The number of periods; a period without dates sums to ``0``.

    Returns
    -------
    np.ndarray
        ``(chain, draw, period, *rest)``.
    """
    summed = np.zeros((*values.shape[:2], n_rows, *values.shape[3:]))
    if len(rows):
        # Each period's dates are contiguous, so reduceat sums each run.
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        summed[:, :, rows[starts]] = np.add.reduceat(values, starts, axis=2)
    return summed
