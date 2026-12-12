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
"""The ``estimand="allocation"`` route."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.incrementality.carryover import (
    carryover_band_to_matrix,
    finish_allocation_matrix,
    on_fitted_dates,
    row_of_dates,
    scatter_by_cohort,
)
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.guards import (
    ALLOCATION_REQUIREMENT,
    refuse_dedicated_rows,
    refuse_unbounded_reach,
    refuse_unsupported_allocation,
)
from pymc_marketing.mmm.incrementality.kernel import (
    adstock_kernel,
    adstock_terms,
    is_builtin_adstock,
    kernel_trailing_lags,
)
from pymc_marketing.mmm.incrementality.periods import (
    create_period_groups,
    validate_input,
)
from pymc_marketing.mmm.incrementality.pipeline import compute_increments
from pymc_marketing.mmm.incrementality.posterior import (
    posterior_in_data_order,
    subsample_draws_per_chain,
)
from pymc_marketing.mmm.incrementality.readouts import PeriodBand
from pymc_marketing.mmm.incrementality.reducers import CentralTendency
from pymc_marketing.mmm.incrementality.results import PeriodIncrements
from pymc_marketing.names.mmm import Dim

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState


def split_allocation(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    method: str,
    num_samples: int | None,
    random_state: RandomState | Generator | None,
    counterfactual_spend_factor: float,
    central_tendency: CentralTendency,
) -> xr.DataArray:
    """Build the ``estimand="allocation"`` matrix.

    The body of
    :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`
    for the allocation estimand; see there for the definition and the layout.  What
    the model's structure rules out is refused before anything is
    evaluated; what only the spend probe can establish (an effect that dies out within the fitted dates,
    channels that do not mix) is refused after the probe and before any
    period is evaluated.

    Parameters
    ----------
    frequency, start_date, end_date, num_samples, random_state, central_tendency
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.
    method : str
        Echoed into the result's attributes.
    counterfactual_spend_factor : float
        Must be ``0``: the allocation is measured against zero spend.

    Returns
    -------
    xr.DataArray
        As :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`, with
        ``realization_date`` restricted to the fitted dates and a ``complete``
        coordinate on ``spend_date``.

    Raises
    ------
    ValueError
        If ``counterfactual_spend_factor`` is not ``0``, or a random adstock
        parameter is missing from the posterior.
    NotImplementedError
        Under a log link, a non-``After`` adstock or a channel-dependent
        ``mu_effect``; for a custom adstock that is not linear; for negative
        channel data or kernel weights with ``adstock_first=True``; when the
        probe could
        not verify that the effect of a change in spend dies out within the
        fitted dates, or finds that it outlasts the kernel; and when it
        could not establish that each channel's column depends on that
        channel's spend alone.
    """
    refuse_unsupported_allocation(fitted, counterfactual_spend_factor)

    start_ts, end_ts = validate_input(fitted, start_date, end_date)
    periods = create_period_groups(fitted.data.dates, start_ts, end_ts, frequency)

    # One subset for both computations below: drawing twice from a
    # Generator would give each a different one.
    posterior_sub = posterior_in_data_order(
        fitted,
        subsample_draws_per_chain(
            fitted.idata.posterior.dataset,
            num_samples=num_samples,
            random_state=random_state,
        ),
    )

    # The shares need c - c0 on every date, so adstock-first evaluates the
    # whole axis whatever rows were asked for.
    whole_axis = fitted.model.adstock_first
    # What the kernel alone can refuse is refused before the evaluation.
    weights = None
    if whole_axis:
        weights = adstock_kernel(fitted, posterior_sub, divides=True)
    elif not is_builtin_adstock(fitted.model.adstock):
        # Nothing divides by the adstocked spend here, but the cohorts only
        # separate if the adstock is a linear convolution.
        adstock_kernel(fitted, posterior_sub, divides=False)
    increments = _allocation_increments(
        fitted,
        frequency="all_time" if whole_axis else frequency,
        start_date=None if whole_axis else start_date,
        end_date=None if whole_axis else end_date,
        posterior=posterior_sub,
        central_tendency=central_tendency,
    )
    max_lag = increments.reach.max_lag
    if max_lag is None:  # pragma: no cover - refuse_unbounded_reach ran
        raise ValueError("An unbounded reach reached the allocation.")

    if weights is not None:
        rule = "aumann_shapley_share"
        matrix = _allocate_by_shares(
            fitted,
            increments.periods[0],
            weights=weights,
            periods=periods,
            frequency=frequency,
        )
        complete = _rows_complete(periods, fitted.data.dates, max_lag)
    else:
        rule = "separable_cohorts"
        # Saturation runs before the adstock, so each cohort's response is
        # its own and the counterfactual already adds up by column.
        matrix = carryover_band_to_matrix(increments, frequency=frequency)
        # A row is complete when no part of its carryover was left past the
        # fitted dates, which is what the band's unobserved tail records.
        complete = [
            bool(done)
            for done in np.atleast_1d(
                matrix.coords["observed"].all("realization_date").values
            )
        ]
        matrix = on_fitted_dates(fitted, matrix)

    return finish_allocation_matrix(
        fitted,
        matrix,
        complete,
        increments.reach,
        rule=rule,
        method=method,
        frequency=frequency,
        start_ts=start_ts,
        end_ts=end_ts,
    )


def _allocation_increments(
    fitted: FittedState,
    *,
    frequency: Frequency,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    posterior: xr.Dataset,
    central_tendency: CentralTendency,
) -> PeriodIncrements[xr.DataArray]:
    """Evaluate the zero-spend counterfactual the allocation is built from.

    Per channel, carryover included, kept per realization date, on the
    caller's posterior subset, and refused when the probe cannot verify that the
    effect of a spend change dies out within the fitted dates or cannot show the channels to be separable.

    Parameters
    ----------
    frequency, start_date, end_date
        The spend periods to evaluate.
    posterior : xr.Dataset
        The already subsampled posterior, shared with the shares.
    central_tendency : {"median", "mean"}
        As in :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time`.

    Returns
    -------
    PeriodIncrements
        Each period's per-date band, as :func:`~pymc_marketing.mmm.incrementality.pipeline.compute_increments` with
        :class:`~pymc_marketing.mmm.incrementality.readouts.PeriodBand`.
    """
    return compute_increments(
        fitted,
        scope="per_channel",
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        include_carryover=True,
        num_samples=None,
        random_state=None,
        counterfactual_spend_factor=0.0,
        central_tendency=central_tendency,
        readout=PeriodBand(),
        validate_reach=partial(
            refuse_unbounded_reach,
            requirement=ALLOCATION_REQUIREMENT,
            kernel_lags=kernel_trailing_lags(
                fitted.model.adstock.l_max, fitted.model.adstock.mode
            ),
        ),
        posterior=posterior,
        validate_dedicated_rows=partial(
            refuse_dedicated_rows, requirement=ALLOCATION_REQUIREMENT
        ),
    )


def _rows_complete(
    periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    dates: pd.DatetimeIndex,
    tail_lags: int,
) -> list[bool]:
    """Whether each period's carryover lands within the fitted dates.

    Parameters
    ----------
    periods : list of tuple
        ``(start, end)`` of each spend period.
    dates : pd.DatetimeIndex
        The fitted date axis.
    tail_lags : int
        Lags after a period's last spend date that its carryover reaches,
        in data periods.

    Returns
    -------
    list of bool
        ``True`` where the period's last fitted spend date plus *tail_lags*
        is still a fitted date.  A period with no fitted date has no spend,
        so nothing of it lands past the data and it is ``True``, as the
        counterfactual's ``observed`` coordinate has it.
    """
    complete = []
    for start, end in periods:
        spent = np.flatnonzero((dates >= start) & (dates <= end))
        complete.append(not len(spent) or bool(spent[-1] + tail_lags <= len(dates) - 1))
    return complete


def _allocate_by_shares(
    fitted: FittedState,
    contribution: xr.DataArray,
    *,
    weights: xr.DataArray,
    periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    frequency: Frequency,
) -> xr.DataArray:
    r"""Split each date's contribution among the cohorts that produced it.

    The Aumann-Shapley share split for ``adstock_first=True``,

    .. math::

        A[s, t] = (c_t - c_t^0)\,\frac{w_{t-s}\,x_s}{z_t},

    with :math:`z_t = \sum_l w_l x_{t-l}`.  The weights are the adstock's
    impulse response at the posterior draws, which is its kernel for any
    causal convolution; a date with no adstocked spend gets ``0``.  The
    shares do not depend on the channel's scale, so the spend is taken as
    recorded.

    Two passes over the lags keep memory at a few arrays the size of
    *contribution* rather than ``l_max`` of them: the first sums the
    adstocked spend :math:`z_t`, the second recomputes each lag's term and
    places its share of :math:`(c_t - c_t^0) / z_t` in the matrix.

    Parameters
    ----------
    contribution : xr.DataArray
        :math:`c_t - c_t^0` in original scale, as the per-date band of the
        all-time counterfactual.  Dims ``(chain, draw, realization_date,
        channel, *custom_dims)`` with an ``observed`` coordinate.
    weights : xr.DataArray
        The adstock's kernel at the draws *contribution* was computed at,
        from :func:`~pymc_marketing.mmm.incrementality.kernel.adstock_kernel`.
    periods : list of tuple
        ``(start, end)`` of each spend period, the rows of the result.
    frequency : Frequency
        Aggregation of the periods; ``"all_time"`` drops ``spend_date``.

    Returns
    -------
    xr.DataArray
        Dims ``(chain, draw, spend_date, realization_date, channel,
        *custom_dims)``, ``realization_date`` being the fitted dates, with
        ``period_start`` and ``observed`` coordinates as
        :func:`~pymc_marketing.mmm.incrementality.carryover.carryover_band_to_matrix`.  ``spend_date`` is a scalar
        coordinate for a single ``"all_time"`` period.
    """
    out_dims = tuple(
        dim
        for dim in contribution.dims
        if dim not in ("chain", "draw", "realization_date")
    )
    total = (
        contribution.isel(realization_date=contribution["observed"].values)
        .drop_vars("observed")
        .rename(realization_date=Dim.DATE)
    )
    dates = pd.DatetimeIndex(total[Dim.DATE].values)
    # The kernel and the spend go into the contribution's label order, the
    # one its values and the matrix's coordinates are laid out in: a labeled
    # product keeps its first operand's order, and the masks below pair
    # cells exactly.  The posterior and ``constant_data`` may store others.
    # A draw of the contribution missing from the kernel raises a KeyError here.
    in_total_order = {dim: total[dim].values for dim in out_dims}
    weights = weights.sel(
        {
            "chain": total["chain"].values,
            "draw": total["draw"].values,
            **{
                dim: labels
                for dim, labels in in_total_order.items()
                if dim in weights.dims
            },
        }
    )
    spend = fitted.data.get_channel_data().sel(in_total_order)

    adstocked = sum(adstock_terms(weights, spend))
    positive = adstocked > 0
    # The contribution per unit of adstocked spend: each cohort's entry is
    # this times its own term.  A NaN contribution on a date with spend
    # still comes through as NaN.
    per_unit = (total / adstocked.where(positive)).where(positive, 0.0)

    row_of = row_of_dates(dates, periods)
    values = np.zeros(
        (
            total.sizes["chain"],
            total.sizes["draw"],
            len(periods),
            len(dates),
            *(total.sizes[dim] for dim in out_dims),
        ),
        dtype=total.dtype,
    )
    for lag, term in enumerate(adstock_terms(weights, spend)):
        landed = per_unit * term
        scatter_by_cohort(
            values,
            landed.transpose("chain", "draw", Dim.DATE, *out_dims).values,
            row_of=row_of,
            lag=lag,
        )

    matrix = xr.DataArray(
        values,
        dims=("chain", "draw", "spend_date", "realization_date", *out_dims),
        coords={
            **{
                name: coord
                for name, coord in total.coords.items()
                if name in ("chain", "draw", *out_dims)
            },
            "spend_date": [end for _, end in periods],
            "realization_date": dates,
        },
    ).assign_coords(
        period_start=("spend_date", [start for start, _ in periods]),
        observed=(
            ("spend_date", "realization_date"),
            np.ones((len(periods), len(dates)), dtype=bool),
        ),
    )

    if frequency == "all_time":
        matrix = matrix.squeeze("spend_date", drop=False)

    return matrix
