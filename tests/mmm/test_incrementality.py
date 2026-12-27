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
"""Tests for Incrementality module - counterfactual analysis with carryover."""

import copy
import gc
import itertools
import json
import logging
import math
import sys
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from pydantic import ValidationError
from pymc_extras.prior import Prior

import pymc_marketing
from pymc_marketing.data.idata.utils import subsample_draws
from pymc_marketing.mmm import (
    MMM,
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    HillSaturation,
    HillSaturationSigmoid,
    InverseScaledLogisticSaturation,
    LogisticSaturation,
    LogSaturation,
    MichaelisMentenSaturation,
    NoAdstock,
    NoSaturation,
    RootSaturation,
    TanhSaturation,
    TanhSaturationBaselined,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm import incrementality as incrementality_module
from pymc_marketing.mmm.additive_effect import (
    IncrementalitySpec,
    MediatorSpec,
    MuEffect,
)
from pymc_marketing.mmm.counterfactual import (
    CounterfactualEvaluator,
    EvaluationWindows,
)
from pymc_marketing.mmm.estimand_label import EstimandLabel
from pymc_marketing.mmm.incrementality import (
    CurrentFuture,
    IdentityLinkReducer,
    Incrementality,
    IncrementalReducer,
    LogLinkReducer,
    PeriodBand,
    PeriodCurrentFuture,
    PeriodTotal,
    ReadoutContext,
    kernel_trailing_lags,
    subsample_draws_per_chain,
)
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.mmm.spend_reach import (
    LINEAR_PREDICTOR,
    ProbeStatistics,
    SpendProbe,
    SpendReach,
    TemporalReach,
    resolve_channel_dependent_effects,
)
from pymc_marketing.mmm.transformers import (
    ConvMode,
    batched_convolution,
    geometric_adstock,
    logistic_saturation,
)
from pymc_marketing.model_graph import deterministics_to_flat
from pymc_marketing.pytensor_utils import ConditionedModel
from pymc_marketing.serialization import serialization
from tests.mmm.conftest import (
    FUNNEL_L_MAX,
    FunnelEffect,
    GlobalNormalizationEffect,
    NegativeEffect,
    _build_funnel_mmm,
    _build_simple_effect_mmm,
    _funnel_effect,
    _media_transformation,
    mock_fit,
)
from tests.mmm.conftest import seed as fit_seed
from tests.mmm.test_counterfactual import eval_mask
from tests.mmm.test_spend_reach import (
    assert_identical_statistics,
    build_spend_probe,
    effective_l_max,
    measure_reach,
    measure_spend_reach,
    measures_channel_mixing,
)


def evaluate_under_spend(mmm, channel_data_values, var_name):
    """Evaluate ``var_name`` for given channel_data using sample_posterior_predictive.

    Uses the standard PyMC evaluation path (completely independent from
    extract_response_distribution + vectorize_graph) as an oracle.
    """
    names = mmm.frozen_deterministics
    if names:
        model = deterministics_to_flat(mmm.model, names=names)
    else:
        model = mmm.model.copy()
    with model:
        pm.set_data(
            {
                "channel_data": channel_data_values.astype(
                    model["channel_data"].type.dtype
                )
            }
        )
        result = pm.sample_posterior_predictive(
            mmm.idata,
            var_names=[var_name],
        )
    return result.posterior_predictive[var_name]


def evaluate_channel_contribution(mmm, channel_data_values, original_scale=False):
    """Evaluate channel_contribution for given channel_data (identity-link oracle)."""
    var_name = (
        "channel_contribution_original_scale"
        if original_scale
        else "channel_contribution"
    )
    return evaluate_under_spend(mmm, channel_data_values, var_name)


def compute_ground_truth_incremental_by_period(
    mmm,
    frequency="all_time",
    counterfactual_spend_factor=0.0,
    include_carryover=True,
    start_date=None,
    end_date=None,
):
    """Compute ground truth incremental contribution per period using the oracle.

    For each period defined by *frequency*, creates a **separate** counterfactual
    where only that period's spend is modified (all other periods keep actual
    spend), evaluates using ``sample_posterior_predictive`` (the oracle), and
    sums the difference over the appropriate evaluation window.

    This mirrors the logic of ``compute_incremental_contribution()`` which
    processes each period independently with its own counterfactual, and serves
    as a reference implementation that is completely independent of the
    vectorized graph path.

    Parameters
    ----------
    mmm : MMM
        Fitted MMM model.
    frequency : str
        One of ``"original"``, ``"monthly"``, ``"all_time"``, etc.
    counterfactual_spend_factor : float
        Factor applied to the target period's spend (``0.0`` = zero-out).
    include_carryover : bool
        Whether to include adstock carryover effects (both carry-in and
        carry-out).
    start_date, end_date : str or pd.Timestamp, optional
        Bounds of the periods to evaluate. Defaults to the fitted date range.

    Returns
    -------
    xr.DataArray
        Ground truth incremental contribution with dimensions matching
        ``compute_incremental_contribution`` output:
        ``(chain, draw, date, channel, *custom_dims)`` or
        ``(chain, draw, channel, *custom_dims)`` for ``"all_time"``.
    """
    actual_data = mmm.model["channel_data"].get_value()
    dates = pd.to_datetime(mmm.idata.fit_data.date.values)

    # pm.set_data cannot accept float when the model's channel_data is integer.
    # Fractional factors (e.g. 1.01) produce float values that would truncate.
    if counterfactual_spend_factor not in (0.0, 1.0) and np.issubdtype(
        actual_data.dtype, np.integer
    ):
        raise ValueError(
            f"counterfactual_spend_factor={counterfactual_spend_factor} produces "
            "fractional values, but the model's channel_data has integer dtype. "
            "pm.set_data rejects float for integer shared variables. Use a model "
            "fit with float channel_data (e.g. simple_fitted_mmm) for "
            "marginal incrementality ground truth."
        )

    incr = mmm.incrementality
    start_date = dates[0] if start_date is None else pd.Timestamp(start_date)
    end_date = dates[-1] if end_date is None else pd.Timestamp(end_date)
    periods = incr._create_period_groups(start_date, end_date, frequency)

    # Evaluate baseline once (reused for all periods), always in original scale
    baseline_contrib = evaluate_channel_contribution(
        mmm, actual_data, original_scale=True
    )

    period_results = []
    for t0, t1 in periods:
        # Create counterfactual: only modify spend in [t0, t1]
        target_mask = (dates >= t0) & (dates <= t1)
        cf_data = actual_data.copy()
        cf_data[target_mask] = actual_data[target_mask] * counterfactual_spend_factor

        cf_contrib = evaluate_channel_contribution(mmm, cf_data, original_scale=True)

        # Sign convention
        if counterfactual_spend_factor > 1.0:
            diff = cf_contrib - baseline_contrib
        else:
            diff = baseline_contrib - cf_contrib

        # Determine evaluation window for summing
        if include_carryover:
            # Sum the full fitted axis so this independent oracle does not
            # encode assumptions about which side of the period the configured
            # convolution mode places its kernel mass on. Unaffected dates add
            # exact zeros to the baseline/counterfactual difference.
            eval_mask = np.ones(len(dates), dtype=bool)
        else:
            eval_mask = (dates >= t0) & (dates <= t1)

        # Sum over evaluation window
        period_incr = diff.sel(date=dates[eval_mask]).sum(dim="date")
        # Shape: (chain, draw, channel, *custom_dims)

        # Assign period label and expand date dim
        period_incr = period_incr.assign_coords(date=t1).expand_dims("date")
        period_results.append(period_incr)

    return _format_ground_truth(period_results, frequency)


def _format_ground_truth(period_results, frequency, joint=False):
    """Concatenate per-period ground truth and match the module's dimension order."""
    if frequency == "all_time":
        result = period_results[0].squeeze("date", drop=True)
    else:
        result = xr.concat(period_results, dim="date")

    # Standard dimension order: (chain, draw, [date,] [channel,] *custom_dims)
    channel_dims = [] if joint else ["channel"]
    core_dims = ["chain", "draw", *channel_dims]
    extra_dims = [d for d in result.dims if d not in [*core_dims, "date"]]

    date_dims = [] if frequency == "all_time" else ["date"]
    return result.transpose("chain", "draw", *date_dims, *channel_dims, *extra_dims)


def compute_log_link_ground_truth_by_period(
    mmm,
    frequency="all_time",
    counterfactual_spend_factor=0.0,
    include_carryover=True,
    l_max=None,
    joint=False,
    start_date=None,
    end_date=None,
    full_axis=False,
):
    """Ground truth incremental contribution for a multiplicative (log-link) model.

    Deliberately brute force, and deliberately **per channel**: under a log
    link the response is multiplicative, so channel *m*'s increment cannot be
    read off a single all-channels counterfactual the way it can under an
    identity link.  Each ``(period, channel)`` pair therefore gets its own
    counterfactual, evaluated on the model's response-scale prediction
    ``mu_original_scale`` (the LogNormal median) through
    ``sample_posterior_predictive``.

    Shares no code with the incrementality module -- in particular it never
    forms a linear-predictor difference -- so it is an independent check of
    both the algebra and the carryover window.

    Parameters
    ----------
    mmm : MMM
        Fitted MMM built with ``link="log"``.
    frequency : str
        One of ``"original"``, ``"monthly"``, ``"all_time"``, etc.
    counterfactual_spend_factor : float
        Factor applied to the target period's spend (``0.0`` = zero-out).
    include_carryover : bool
        Whether to include adstock carryover effects.
    l_max : int, optional
        Carry-out length of the evaluation window.  Defaults to the model's own
        ``adstock.l_max``; a mediated effect that chains a second adstock needs a
        longer window, and the module's
        :attr:`~pymc_marketing.mmm.spend_reach.SpendReach.effective_l_max` is
        what it has to agree with.
    joint : bool, default False
        Perturb every channel in one counterfactual and return a single number
        per period, matching
        :meth:`Incrementality.compute_joint_incremental_contribution`, instead of
        one leave-one-out counterfactual per channel.
    start_date, end_date : str or pd.Timestamp, optional
        Date range the periods are built over, matching the module's
        ``start_date``/``end_date`` parameters.  Default to the fitted range.
    full_axis : bool, default False
        Sum each period's difference all the way to the last fitted date instead
        of stopping ``l_max`` past the period.  What the module does when the
        probe selects full-axis evaluation, either because some node's reach
        could not be bounded from the axis or because it reduces over ``date``:
        there is no measured tail length to stop at, so the sum runs to the end.
        Supersedes *l_max*, which then has nothing to size.

    Returns
    -------
    xr.DataArray
        Ground truth with dimensions matching
        ``compute_incremental_contribution`` output.
    """
    actual_data = mmm.model["channel_data"].get_value()
    dates = pd.to_datetime(mmm.idata.fit_data.date.values)
    channels = list(mmm.channel_columns)
    response_var = "mu_original_scale"

    # Do not assume channel sits on axis 1: panel models lay channel_data out as
    # (date, *custom_dims, channel), so the axis has to be looked up.
    channel_axis = list(mmm.data.get_channel_data().dims).index("channel")

    start = dates[0] if start_date is None else pd.to_datetime(start_date)
    end = dates[-1] if end_date is None else pd.to_datetime(end_date)
    periods = mmm.incrementality._create_period_groups(start, end, frequency)
    if l_max is None:
        l_max = mmm.adstock.l_max
    freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))

    baseline = evaluate_under_spend(mmm, actual_data, response_var)

    period_results = []
    for t0, t1 in periods:
        target_mask = (dates >= t0) & (dates <= t1)
        if not include_carryover:
            eval_mask = (dates >= t0) & (dates <= t1)
        elif full_axis:
            eval_mask = dates >= t0
        else:
            eval_mask = (dates >= t0) & (dates <= t1 + l_max * freq_offset)

        channel_results = []
        for i, channel in enumerate(channels):
            # Perturb ONE channel; every other channel keeps actual spend.  For
            # the joint estimand, perturb them all in a single counterfactual.
            selector: list = [slice(None)] * actual_data.ndim
            selector[0] = target_mask
            if not joint:
                selector[channel_axis] = i

            cf_data = actual_data.copy()
            cf_data[tuple(selector)] = (
                actual_data[tuple(selector)] * counterfactual_spend_factor
            )
            cf = evaluate_under_spend(mmm, cf_data, response_var)

            # Sign convention matches compute_incremental_contribution.
            if counterfactual_spend_factor > 1.0:
                diff = cf - baseline
            else:
                diff = baseline - cf

            summed = diff.sel(date=dates[eval_mask]).sum(dim="date")
            if joint:
                channel_results.append(summed)
                break
            channel_results.append(summed.assign_coords(channel=channel))

        if joint:
            period_incr = channel_results[0]
        else:
            period_incr = xr.concat(channel_results, dim="channel")
        period_results.append(period_incr.assign_coords(date=t1).expand_dims("date"))

    return _format_ground_truth(period_results, frequency, joint=joint)


def source_spend(X, frequency, channels):
    """Total spend per channel per period, computed from the source frame.

    Independent of both the module and ``MMMIDataWrapper``.  A ROAS test whose
    denominator comes from ``_aggregate_spend`` -- the very call the method under
    test makes -- verifies a division and nothing else, and would pass with an
    arbitrarily wrong numerator.

    Parameters
    ----------
    X : pd.DataFrame
        The fixture's own source frame, with a ``date`` column.
    frequency : str
        ``"all_time"`` or ``"monthly"``.
    channels : sequence of str
        Channel columns, in the model's order.

    Returns
    -------
    xr.DataArray
        Dimensions ``("date", "channel")``, or ``("channel",)`` for
        ``"all_time"``.  Period labels are the period *ends*, matching
        :meth:`Incrementality._create_period_groups`.
    """
    frame = X.set_index("date")[list(channels)]
    if frequency == "all_time":
        return xr.DataArray(
            frame.to_numpy().sum(axis=0),
            dims="channel",
            coords={"channel": list(channels)},
        )
    totals = frame.groupby(frame.index.to_period("M")).sum()
    return xr.DataArray(
        totals.to_numpy(),
        dims=("date", "channel"),
        coords={
            "date": [
                period.to_timestamp(how="end").normalize() for period in totals.index
            ],
            "channel": list(channels),
        },
    )


def mediated_identity_oracle(mmm, *effect_vars, l_max=None, sum_channels=False):
    """Per-channel mediated increment for an additive model, read off the graph.

    Under ``link="identity"`` the increment is ``target_scale`` times the summed
    change in the linear predictor, so the mediated part is available directly
    from each effect's own contribution deterministic -- no response-scale
    counterfactual needed.  Every evaluation goes through
    ``sample_posterior_predictive``, so this shares no code with the module.

    Parameters
    ----------
    mmm : MMM
        Fitted MMM built with ``link="identity"``.
    *effect_vars : str
        Contribution variables of the mediated effects to include.
    l_max : int, optional
        Carry-out length; defaults to the reconciled reach the module uses.
    sum_channels : bool, default=False
        How to read ``channel_contribution`` out of a counterfactual that zeroed
        one channel.  ``False`` reads that channel's own column, which is the
        whole of its unilateral effect only while the media transform is
        separable across channels.  ``True`` sums the whole contribution delta,
        which is the unilateral estimand under any transform and is bit-identical
        to the column readout for a separable one, since the untouched columns
        do not move at all.

    Returns
    -------
    xr.DataArray
        All-time increment with dimensions ``(chain, draw, channel, *dims)``.
    """
    dates = pd.to_datetime(mmm.idata.fit_data.date.values)
    actual = mmm.model["channel_data"].get_value()
    target_scale = mmm.idata.constant_data["target_scale"].squeeze(drop=True)
    if l_max is None:
        l_max = effective_l_max(mmm)
    freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
    eval_dates = dates[dates <= dates[-1] + l_max * freq_offset]
    # Panel models lay channel_data out as (date, *custom_dims, channel), so the
    # axis a per-channel counterfactual zeroes has to be looked up, not assumed.
    channel_axis = list(mmm.data.get_channel_data().dims).index("channel")

    def predictor(channel_data):
        return (
            evaluate_under_spend(mmm, channel_data, "channel_contribution"),
            [evaluate_under_spend(mmm, channel_data, var) for var in effect_vars],
        )

    base_channel, base_effects = predictor(actual)

    expected = []
    for idx, channel in enumerate(mmm.channel_columns):
        cf_data = actual.copy()
        selector: list = [slice(None)] * actual.ndim
        selector[channel_axis] = idx
        cf_data[tuple(selector)] = 0.0
        cf_channel, cf_effects = predictor(cf_data)

        delta = (
            (base_channel - cf_channel).sum("channel")
            if sum_channels
            else base_channel.isel(channel=idx, drop=True)
            - cf_channel.isel(channel=idx, drop=True)
        )
        for base, counterfactual in zip(base_effects, cf_effects, strict=True):
            delta = delta + (base - counterfactual)

        expected.append(
            (delta.sel(date=eval_dates).sum(dim="date") * target_scale).assign_coords(
                channel=channel
            )
        )

    return xr.concat(expected, dim="channel").transpose("chain", "draw", "channel", ...)


def identity_joint_oracle(mmm, *effect_vars, l_max=None):
    """All-channels increment for an additive model, read off the graph.

    The joint counterpart of :func:`mediated_identity_oracle`: a single
    counterfactual zeroing every channel at once, whose whole change in the
    linear predictor is the joint increment.  No per-channel column is read, so
    this is the one estimand a media transform that mixes channels cannot
    disturb.

    Parameters
    ----------
    mmm : MMM
        Fitted model built with ``link="identity"``.
    *effect_vars : str
        Contribution variables of the mediated effects to include.
    l_max : int, optional
        Carry-out length; defaults to the reconciled reach the module uses.

    Returns
    -------
    xr.DataArray
        All-time increment with dimensions ``(chain, draw, *dims)``.
    """
    dates = pd.to_datetime(mmm.idata.fit_data.date.values)
    actual = mmm.model["channel_data"].get_value()
    target_scale = mmm.idata.constant_data["target_scale"].squeeze(drop=True)
    if l_max is None:
        l_max = effective_l_max(mmm)
    freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
    eval_dates = dates[dates <= dates[-1] + l_max * freq_offset]

    def predictor(channel_data):
        return (
            evaluate_under_spend(mmm, channel_data, "channel_contribution"),
            [evaluate_under_spend(mmm, channel_data, var) for var in effect_vars],
        )

    base_channel, base_effects = predictor(actual)
    cf_channel, cf_effects = predictor(np.zeros_like(actual))

    delta = (base_channel - cf_channel).sum("channel")
    for base, counterfactual in zip(base_effects, cf_effects, strict=True):
        delta = delta + (base - counterfactual)

    return (delta.sel(date=eval_dates).sum(dim="date") * target_scale).transpose(
        "chain", "draw", ...
    )


@pytest.fixture
def incrementality_lite():
    """Lightweight Incrementality stub for testing helpers without model fitting.

    Provides an ``Incrementality`` instance whose ``data`` and ``idata``
    attributes are thin stubs — just enough for ``_validate_input``,
    ``_create_period_groups``, and the static helper methods.  Avoids the
    expensive model-build + prior-sampling that ``simple_fitted_mmm`` requires.

    Returns ``(incr, l_max)`` tuple.
    """
    dates = pd.date_range("2023-01-01", periods=14, freq="W")
    spend_values = (
        np.random.default_rng(42).integers(100, 500, size=(14, 2)).astype(float)
    )
    spend = xr.DataArray(
        spend_values,
        dims=("date", "channel"),
        coords={"date": dates, "channel": ["ch_A", "ch_B"]},
    )

    incr = object.__new__(Incrementality)
    incr.data = SimpleNamespace(
        dates=dates,
        get_channel_spend=lambda: spend,
    )
    incr.idata = SimpleNamespace(
        fit_data=SimpleNamespace(
            date=SimpleNamespace(values=dates.values),
        ),
    )

    return incr, 4


@pytest.fixture(params=[ConvMode.Before, ConvMode.Overlap], ids=str)
def non_after_fitted_mmm(request, simple_mmm_data):
    """Create a fitted MMM whose adstock has leading kernel mass."""
    from tests.mmm.conftest import mock_fit

    channel_columns = ["channel_1", "channel_2", "channel_3"]
    mmm = MMM(
        channel_columns=channel_columns,
        date_column="date",
        target_column="target",
        control_columns=None,
        adstock=GeometricAdstock(l_max=4, mode=request.param),
        saturation=LogisticSaturation(),
    )
    mock_fit(
        mmm,
        simple_mmm_data["X"],
        simple_mmm_data["y"],
        random_seed=42,
    )
    return mmm


def _fit_dataset_ordered_panel_mmm(**model_kwargs):
    """Fit a panel MMM whose ``geo`` coordinate is not in sorted order (#3212).

    A ``DataFrame`` input is sorted on the way into the model, so only a model
    built from an ``xr.Dataset`` keeps an unsorted coordinate, while
    ``fit_data`` is sorted by ``create_fit_data`` regardless.  ``north``,
    ``east`` and ``south`` are sized ``10 : 3 : 1`` and their spend and sales
    scale with that size, so a label paired with another geo's value is off
    by a factor of about two or more rather than by rounding.  Each axis has
    three labels, so a test can permute an axis cyclically: a permutation of
    two labels is a swap, its own inverse, and cannot tell a reorder from one
    applied backwards.  ``channel`` is unsorted too, and no cyclic
    permutation of either axis is its sorted order, the order an xarray
    alignment can produce.

    Fitted like :func:`tests.mmm.conftest.mock_fit`, which cannot be reused
    here: it builds the model and ``fit_data`` from the same ``X``, while this
    fixture needs a model built from the Dataset and a ``fit_data`` built from
    the sorted DataFrame.  ``model_kwargs`` override the MMM's defaults (a
    ``LogisticSaturation`` under the identity link).
    """
    rng = np.random.default_rng(3212)
    dates = pd.date_range("2024-01-01", periods=16, freq="W-MON")
    geos = ["north", "east", "south"]
    channels = ["tv", "social", "search"]
    size = xr.DataArray([10.0, 3.0, 1.0], dims="geo", coords={"geo": geos})
    unit_spend = xr.DataArray(
        rng.gamma(2.0, 1.0, size=(len(dates), len(geos), len(channels))),
        dims=("date", "geo", "channel"),
        coords={"date": dates, "geo": geos, "channel": channels},
    )
    media = (size * unit_spend).transpose("date", "geo", "channel")
    target = (
        size
        * (
            1.0
            + 0.3 * unit_spend.sel(channel="tv", drop=True)
            + 0.5 * unit_spend.sel(channel="search", drop=True)
            + 0.2 * unit_spend.sel(channel="social", drop=True)
        )
    ).transpose("date", "geo")
    X = media.to_dataset("channel").to_dataframe().reset_index()
    y = target.rename("target").to_series()

    with warnings.catch_warnings():
        # link="log" is flagged experimental.
        warnings.simplefilter("ignore", UserWarning)
        mmm = MMM(
            date_column="date",
            channel_columns=channels,
            target_column="target",
            dims=("geo",),
            adstock=GeometricAdstock(l_max=2),
            **{"saturation": LogisticSaturation(), **model_kwargs},
        )
    mmm.build_model(X=xr.Dataset({"media": media, "target": target}))
    assert list(mmm.model.coords["geo"]) == geos
    if mmm.link == "identity":
        # Under the identity link the stored original-scale contribution
        # summed over dates is the all-time zero-out increment.
        mmm.add_original_scale_contribution_variable(var=["channel_contribution"])
    mmm._set_xarray_data(mmm.xarray_dataset, model=mmm.model)
    with mmm.model:
        idata = pm.sample_prior_predictive(draws=100, random_seed=rng)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="The group fit_data is not defined in the DataTree scheme",
        )
        idata["/posterior"] = idata["/prior"].to_dataset()
        idata["/fit_data"] = mmm.create_fit_data(X, y)
    assert list(idata["fit_data"].coords["geo"].values) == sorted(geos)
    mmm.idata = idata
    mmm.set_idata_attrs(idata=idata)
    return mmm


@pytest.fixture(scope="module")
def dataset_ordered_panel_fitted_mmm():
    """A panel MMM with an unsorted ``geo`` coordinate and a scalar target scale."""
    return _fit_dataset_ordered_panel_mmm()


@pytest.fixture(scope="module")
def per_geo_scaled_dataset_ordered_panel_fitted_mmm():
    """The unsorted panel MMM with one target scale per geo.

    The identity reducer multiplies every increment by the target scale, so
    with a ``geo`` axis on the scale a geo paired with another's scale is off
    by the size ratio, a factor of three or more.
    """
    mmm = _fit_dataset_ordered_panel_mmm(
        scaling={
            "target": {"method": "max", "dims": ()},
            "channel": {"method": "max", "dims": ()},
        }
    )
    assert mmm.model["target_scale"].type.ndim == 1
    return mmm


@pytest.fixture(scope="module")
def log_link_dataset_ordered_panel_fitted_mmm():
    """The unsorted panel MMM under a log link.

    The log reducer weights every increment by the baseline response
    ``mu_original_scale``, which carries a ``geo`` axis.
    """
    return _fit_dataset_ordered_panel_mmm(link="log", saturation=LogSaturation())


@pytest.fixture(scope="module")
def saturation_first_dataset_ordered_panel_fitted_mmm():
    """The unsorted, per-geo-scaled panel MMM with saturation before the adstock.

    The class of model the closed form is exact for, whose saturation stage is
    evaluated through PyMC on the spend in ``constant_data``.
    """
    return _fit_dataset_ordered_panel_mmm(
        adstock_first=False,
        scaling={
            "target": {"method": "max", "dims": ()},
            "channel": {"method": "max", "dims": ()},
        },
    )


# Every route that reduces an increment, by name, for the tests that store
# ``idata`` in another layout and expect the same numbers.
_INCREMENT_ROUTES = {
    "per_channel": lambda incr: incr.compute_incremental_contribution(
        frequency="all_time"
    ),
    "per_channel_mean": lambda incr: incr.compute_incremental_contribution(
        frequency="all_time", central_tendency="mean"
    ),
    "marginal": lambda incr: incr.compute_incremental_contribution(
        frequency="monthly", counterfactual_spend_factor=1.01
    ),
    "joint": lambda incr: incr.compute_joint_incremental_contribution(
        frequency="all_time"
    ),
    "over_time": lambda incr: incr.split_incremental_contribution_over_time(
        frequency="monthly"
    ),
    "current_future": (
        lambda incr: incr.split_incremental_contribution_current_future(
            frequency="monthly"
        )
    ),
    "allocation": lambda incr: incr.split_incremental_contribution_over_time(
        frequency="monthly", estimand="allocation"
    ),
    "closed_form_over_time": (
        lambda incr: incr.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )
    ),
    "closed_form_allocation": (
        lambda incr: incr.split_incremental_contribution_over_time(
            frequency="monthly", estimand="allocation", method="closed_form"
        )
    ),
    "closed_form_current_future": (
        lambda incr: incr.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )
    ),
}

# The routes each unsorted panel model is checked on: the log reducer's own
# inputs, every identity route, and the closed form where it is exact.
_ROUTES_BY_MODEL = {
    "log_link_dataset_ordered_panel_fitted_mmm": (
        "per_channel",
        "per_channel_mean",
        "marginal",
        "joint",
        "over_time",
    ),
    "per_geo_scaled_dataset_ordered_panel_fitted_mmm": (
        "per_channel",
        "joint",
        "over_time",
        "current_future",
        "allocation",
    ),
    "saturation_first_dataset_ordered_panel_fitted_mmm": (
        "closed_form_over_time",
        "closed_form_allocation",
        "closed_form_current_future",
    ),
}

# A cyclic permutation of three labels and its inverse.  Unlike a swap, a
# cycle is not its own inverse, so a reorder applied backwards shows.
_CYCLE = [1, 2, 0]
_INVERSE_CYCLE = [2, 0, 1]


def _assert_same_increments(result, expected) -> None:
    """Assert ``result`` holds ``expected``'s numbers under ``expected``'s labels.

    The current/future split is a Dataset whose variables share one layout.
    """
    layout = (
        expected["current"] if isinstance(expected, xr.Dataset) else expected
    ).dims
    labels = {
        name: expected[name].values
        for name in ("geo", "channel")
        if name in expected.dims
    }
    xr.testing.assert_allclose(
        result.sel(labels).transpose(*layout), expected, rtol=1e-8
    )


class TestIncrementality:
    """Tests for compute_incremental_contribution and supporting methods."""

    @pytest.mark.parametrize(
        "model_fixture, frequency, include_carryover, counterfactual_spend_factor",
        [
            ("simple_fitted_mmm", "original", True, 0.0),
            ("simple_fitted_mmm", "monthly", True, 0.0),
            ("simple_fitted_mmm", "all_time", True, 0.0),
            ("simple_fitted_mmm", "monthly", False, 0.0),
            ("simple_fitted_mmm", "monthly", True, 1.01),
            ("panel_fitted_mmm", "monthly", True, 0.0),
            ("panel_fitted_mmm", "all_time", True, 1.01),
            ("dataset_ordered_panel_fitted_mmm", "all_time", True, 0.0),
            ("dataset_ordered_panel_fitted_mmm", "monthly", True, 1.01),
            ("monthly_fitted_mmm", "original", True, 0.0),
            ("time_varying_media_fitted_mmm", "original", True, 0.0),
            ("time_varying_media_fitted_mmm", "monthly", True, 0.0),
            ("time_varying_media_fitted_mmm", "all_time", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "original", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "monthly", True, 0.0),
            ("time_varying_intercept_fitted_mmm", "all_time", True, 0.0),
        ],
    )
    def test_compute_incremental_contribution_matches_ground_truth(
        self,
        request,
        model_fixture,
        frequency,
        include_carryover,
        counterfactual_spend_factor,
    ):
        """Validate incrementality against ground truth.

        For each period defined by *frequency*, the ground truth creates a
        **separate** counterfactual where only that period's spend is modified
        (all other periods retain actual spend).  This mirrors
        ``compute_incremental_contribution()`` which processes periods
        independently.
        """
        mmm = request.getfixturevalue(model_fixture)
        gt = compute_ground_truth_incremental_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )
        # check no Nans in ground truth
        assert not np.isnan(gt).any()  # sanity check
        # The identity-link reduction is a sum of differences against the
        # oracle's difference of sums, so the two agree to float rounding and
        # nothing about the algebra is approximate.  Measured across this whole
        # parametrisation the worst relative error is 2.2e-11, so the tolerance
        # keeps three orders of margin rather than the seven 1e-4 allowed.
        xr.testing.assert_allclose(result, gt, rtol=1e-8)

    def test_joint_increment_pairs_each_label_with_its_own_cell(
        self, dataset_ordered_panel_fitted_mmm
    ):
        """The joint estimand labels an unsorted custom dim like the model (#3212).

        Under an additive link with no mediation the joint increment is the
        per-channel ground truth summed over channels, so the oracle above
        carries over to the ``scope="joint"`` output, whose only non-sample dim
        is the custom one.
        """
        mmm = dataset_ordered_panel_fitted_mmm
        gt = compute_ground_truth_incremental_by_period(mmm, frequency="all_time")

        joint = mmm.incrementality.compute_joint_incremental_contribution(
            frequency="all_time"
        )

        xr.testing.assert_allclose(joint, gt.sum("channel"), rtol=1e-8)

    def test_panel_roas_divides_each_geo_by_its_own_spend(
        self, dataset_ordered_panel_fitted_mmm
    ):
        """Per-geo ROAS pairs each geo's increment with that geo's spend (#3212).

        The division aligns by label, so an increment labeled with another
        geo is divided by that geo's spend, an error of a factor of about two
        or more.
        """
        mmm = dataset_ordered_panel_fitted_mmm
        spend = mmm.xarray_dataset["_channel"].sum("date")
        expected = (
            compute_ground_truth_incremental_by_period(mmm, frequency="all_time")
            / spend
        )

        roas = mmm.incrementality.contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(roas, expected.transpose(*roas.dims), rtol=1e-8)

    @pytest.mark.parametrize(
        "model_fixture",
        [
            "dataset_ordered_panel_fitted_mmm",
            "per_geo_scaled_dataset_ordered_panel_fitted_mmm",
        ],
    )
    def test_labels_pair_with_their_cells_after_save_and_load(
        self, request, model_fixture, tmp_path
    ):
        """A reloaded model labels each geo with its own increment (#3212).

        ``MMM.load`` rebuilds the model from ``fit_data``, whose labels are
        sorted, while ``posterior`` and ``constant_data`` keep the Dataset's
        order; the rebuilt model must read every draw and input with its own
        geo, including a per-geo target scale.  Under this additive model the
        all-time zero-out increment is the stored contribution summed over
        dates.
        """
        path = tmp_path / "mmm.nc"
        request.getfixturevalue(model_fixture).save(str(path))
        loaded = MMM.load(str(path))
        expected = loaded.idata.posterior["channel_contribution_original_scale"].sum(
            "date"
        )

        result = loaded.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )

        xr.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=1e-8)

    @pytest.mark.parametrize(
        "group",
        ["posterior", "constant_data", "both_same", "both_different", "mixed"],
    )
    @pytest.mark.parametrize(
        "model_fixture, dim, route",
        [
            *[
                ("log_link_dataset_ordered_panel_fitted_mmm", "geo", route)
                for route in _ROUTES_BY_MODEL[
                    "log_link_dataset_ordered_panel_fitted_mmm"
                ]
            ],
            *[
                (model_fixture, dim, route)
                for model_fixture in (
                    "per_geo_scaled_dataset_ordered_panel_fitted_mmm",
                    "saturation_first_dataset_ordered_panel_fitted_mmm",
                )
                for dim in ("geo", "channel")
                for route in _ROUTES_BY_MODEL[model_fixture]
            ],
        ],
    )
    def test_a_reordered_axis_in_idata_leaves_every_increment_unchanged(
        self, request, model_fixture, dim, route, group
    ):
        """Storing ``geo`` or ``channel`` in another order in ``idata`` changes no number.

        The evaluator computes the change in the linear predictor in the model's
        order.  The reducer rescales it by inputs read from ``idata`` in the
        order idata stores them: ``mu_original_scale`` and the mean-scale
        correction under the log link, the per-geo target scale under the
        identity link.  The closed form and the allocation shares evaluate the
        posterior's transformations through PyMC on the spend in
        ``constant_data``.  The axis is permuted cyclically in the posterior,
        in ``constant_data``, in both the same way, in both in inverse orders
        (so the model, the posterior and the data each have their own order),
        or in the posterior while ``constant_data`` permutes the other axis.
        Each cell must still meet its own draws and inputs on every route, and
        the geos are sized ``10 : 3 : 1``, so a positional pairing shows.
        """
        mmm = request.getfixturevalue(model_fixture)
        other = "channel" if dim == "geo" else "geo"
        orders = {
            "posterior": {"posterior": {dim: _CYCLE}},
            "constant_data": {"constant_data": {dim: _CYCLE}},
            "both_same": {"posterior": {dim: _CYCLE}, "constant_data": {dim: _CYCLE}},
            "both_different": {
                "posterior": {dim: _CYCLE},
                "constant_data": {dim: _INVERSE_CYCLE},
            },
            "mixed": {"posterior": {dim: _CYCLE}, "constant_data": {other: _CYCLE}},
        }[group]
        reordered = mmm.idata.copy()
        for name, indexers in orders.items():
            reordered[name] = xr.DataTree(reordered[name].to_dataset().isel(indexers))

        expected = _INCREMENT_ROUTES[route](mmm.incrementality)
        result = _INCREMENT_ROUTES[route](Incrementality(model=mmm, idata=reordered))

        _assert_same_increments(result, expected)

    @pytest.mark.parametrize(
        "model_fixture, route",
        [
            (model_fixture, route)
            for model_fixture, routes in _ROUTES_BY_MODEL.items()
            for route in routes
        ],
    )
    def test_a_transposed_posterior_variable_leaves_every_increment_unchanged(
        self, request, model_fixture, route
    ):
        """Storing a posterior variable's dims in another order changes no number.

        Every variable with two or more non-sample dims is stored with them
        reversed, so ``saturation_lam`` and ``adstock_alpha`` are stored as
        ``(channel, geo)``: three by three, so a positional read is wrong
        without an error.  The closed form and the allocation shares evaluate
        those parameters through PyMC, which reads values in storage order
        against the dims the model declares.
        """
        mmm = request.getfixturevalue(model_fixture)
        posterior = mmm.idata["posterior"].to_dataset()
        # Every variable is stored as (chain, draw, ...), so the rest is reversed.
        transposed = posterior.assign(
            {
                name: var.transpose("chain", "draw", *reversed(var.dims[2:]))
                for name, var in posterior.data_vars.items()
                if var.ndim > 3
            }
        )
        stored = mmm.idata.copy()
        stored["posterior"] = xr.DataTree(transposed)

        expected = _INCREMENT_ROUTES[route](mmm.incrementality)
        result = _INCREMENT_ROUTES[route](Incrementality(model=mmm, idata=stored))

        _assert_same_increments(result, expected)

    def test_non_after_convolution_matches_full_axis_oracle(self, non_after_fitted_mmm):
        """The public API retains all leading kernel mass for one-date periods."""
        mmm = non_after_fitted_mmm
        dates = pd.to_datetime(mmm.idata.fit_data.date.values)
        period_date = dates[len(dates) // 2]

        expected = compute_ground_truth_incremental_by_period(
            mmm,
            frequency="original",
            start_date=period_date,
            end_date=period_date,
        )
        actual = mmm.incrementality.compute_incremental_contribution(
            frequency="original",
            start_date=period_date,
            end_date=period_date,
        )

        assert not np.isnan(expected).any()
        xr.testing.assert_allclose(actual, expected, rtol=1e-8)

    def test_negative_counterfactual_factor_raises_error(self, incrementality_lite):
        """Test that negative counterfactual factor raises ValueError."""
        incr, _ = incrementality_lite
        with pytest.raises(
            ValueError, match="counterfactual_spend_factor must be >= 0"
        ):
            incr.compute_incremental_contribution(
                frequency="all_time",
                counterfactual_spend_factor=-0.5,
            )

    def test_start_date_end_date_filters_dates(self, simple_fitted_mmm):
        """Test that start_date and end_date filter date range."""
        incr = simple_fitted_mmm.incrementality
        all_dates = pd.to_datetime(simple_fitted_mmm.idata.fit_data.date.values)
        mid_date = all_dates[len(all_dates) // 2]

        result = incr.compute_incremental_contribution(
            frequency="original",
            start_date=all_dates[0],
            end_date=mid_date,
        )

        result_dates = pd.to_datetime(result.date.values)
        assert result_dates[-1] <= mid_date
        assert len(result_dates) < len(all_dates)

    def test_num_samples_subsamples_posterior(self, simple_fitted_mmm):
        """Test that num_samples reduces draw dimension."""
        incr = simple_fitted_mmm.incrementality

        result_sub = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )

        n_chains = simple_fitted_mmm.idata.posterior.sizes["chain"]
        assert result_sub.sizes["chain"] == n_chains
        assert result_sub.sizes["draw"] == math.ceil(10 / n_chains)

    def test_num_samples_selects_whole_draws_across_chains(self, simple_fitted_mmm):
        """``num_samples`` keeps whole draws, under the posterior's labels.

        The second chain gets a rescaled ``saturation_beta`` so every
        ``(chain, draw)`` pair yields a distinct increment.  Duplicating the
        posterior instead would let a chain-major/draw-major mix-up pass
        unnoticed, since both orderings would then select equal values.  The
        labels are not ``0..n-1``, so a result relabeled by position would
        fail to line up with the posterior.
        """
        mmm = simple_fitted_mmm
        posterior = mmm.idata.posterior
        if hasattr(posterior, "dataset"):
            posterior = posterior.dataset

        posterior = posterior.assign_coords(
            chain=[7], draw=posterior.draw.values + 1000
        )
        chain2 = posterior.assign_coords(chain=[9])
        chain2["saturation_beta"] = chain2["saturation_beta"] * 0.5
        multi_chain = xr.concat([posterior, chain2], dim="chain")
        mmm.idata["posterior"] = multi_chain

        n_chains = multi_chain.sizes["chain"]
        num_samples = 11  # not a multiple of n_chains, so rounding up is exercised
        assert n_chains == 2

        full = mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        subset = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            num_samples=num_samples,
            random_state=42,
        )

        for dim in ("chain", "draw"):
            np.testing.assert_array_equal(full[dim], multi_chain[dim])
        # num_samples is a total, kept as the same draws in every chain.
        assert subset.sizes["chain"] == n_chains
        assert subset.sizes["draw"] == math.ceil(num_samples / n_chains)

        # The premise: the chains genuinely disagree, so draw identity matters.
        assert not np.allclose(full.isel(chain=0).values, full.isel(chain=1).values)

        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-10
        )

    def test_random_state_makes_subsampling_reproducible(self, simple_fitted_mmm):
        """Test that random_state ensures reproducible subsampling."""
        incr = simple_fitted_mmm.incrementality

        result1 = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )
        result2 = incr.compute_incremental_contribution(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )

        xr.testing.assert_allclose(result1, result2)

    def test_time_varying_intercept_no_unused_input_error(
        self, time_varying_intercept_fitted_mmm
    ):
        """Regression: time_varying_intercept without time_varying_media must not raise.

        When the model has time_varying_intercept=True but
        time_varying_media=False, ``time_index`` exists in the model but is
        not part of the ``channel_contribution`` graph.  Previously the code
        unconditionally added it as a compiled function input, causing
        ``UnusedInputError``.
        """
        incr = time_varying_intercept_fitted_mmm.incrementality
        result = incr.contribution_over_spend(frequency="all_time")
        assert result.sizes["chain"] >= 1
        assert result.sizes["draw"] >= 1

    def test_aggregate_spend_matches_data_wrapper(self, simple_fitted_mmm):
        """Test that _aggregate_spend delegates correctly to data wrapper."""
        incr = simple_fitted_mmm.incrementality

        spend_incr = incr._aggregate_spend(frequency="monthly")

        data_monthly = simple_fitted_mmm.data.aggregate_time(
            period="monthly", method="sum"
        )
        spend_data = data_monthly.get_channel_spend()

        xr.testing.assert_allclose(spend_incr, spend_data)

    def test_create_period_groups_rejects_mid_end_date(self, incrementality_lite):
        """_create_period_groups raises ValueError for mid-period end dates."""
        incr, _ = incrementality_lite

        with pytest.raises(ValueError, match="falls in the middle of a"):
            incr._create_period_groups(
                pd.Timestamp("2023-01-01"),
                pd.Timestamp("2023-02-15"),
                "monthly",
            )


class TestHelperMethods:
    """Tests for extracted helper methods."""

    def test_validate_input(self, incrementality_lite):
        """None dates default to data bounds; invalid ranges are rejected."""
        incr, _ = incrementality_lite
        dates = incr.data.dates

        # None dates default to data bounds
        start, end = incr._validate_input(None, None)
        assert start == dates[0]
        assert end == dates[-1]

        # Start before data raises
        with pytest.raises(ValueError, match="before fitted data"):
            incr._validate_input("1900-01-01", None)

        # End after data raises
        with pytest.raises(ValueError, match="after fitted data"):
            incr._validate_input(None, "2099-12-31")

        # Reversed range raises
        with pytest.raises(ValueError, match="is after"):
            incr._validate_input(dates[-1], dates[0])

    def test_an_interior_window_reaches_l_max_either_side(self, incrementality_lite):
        """An interior period reaches l_max fitted dates either side."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))

        # Pick a period well within the data
        mid_idx = len(dates) // 2

        # Only run test if the period is far enough from boundaries
        if mid_idx >= l_max and (len(dates) - 1 - mid_idx) >= l_max:
            windows = EvaluationWindows.build(
                periods=[(dates[mid_idx], dates[mid_idx])],
                dates=dates,
                l_max=l_max,
                freq_offset=freq_offset,
            )
            assert windows.windows[0].n_actual == 2 * l_max + 1

    def test_a_boundary_window_is_clamped_to_the_data(self, incrementality_lite):
        """A boundary period's window stops at the data instead of padding past it.

        There is no history before the first fitted date to supply, and the
        graph's own adstock already pads with zeros there.  Synthesising rows
        instead would be inert for spend but not for an effect whose contribution
        at zero spend is its own intercept.
        """
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))

        windows = EvaluationWindows.build(
            periods=[(dates[0], dates[0])],
            dates=dates,
            l_max=l_max,
            freq_offset=freq_offset,
        )
        # No dates exist before dates[0], so the window starts there and only
        # carries the carry-out side.
        assert windows.windows[0].actual_dates[0] == dates[0]
        assert windows.windows[0].n_actual == l_max + 1

    def test_full_axis_windows_span_every_fitted_date(self, incrementality_lite):
        """Full-axis mode gives every period the complete date axis."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        periods = incr._create_period_groups(dates[0], dates[-1], "monthly")

        windows = EvaluationWindows.build(
            periods=periods,
            dates=dates,
            l_max=l_max,
            freq_offset=freq_offset,
            full_axis=True,
        )

        assert windows.max_window == len(dates)
        assert all(window.n_actual == len(dates) for window in windows.windows)
        # Each period still knows its own bounds, which is what keeps the
        # perturbation and the aggregation period-specific.
        assert [(w.start, w.end) for w in windows.windows] == list(periods)

    def test_build_counterfactual_scenarios_shape(self, incrementality_lite):
        """Counterfactual array has correct shape."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        extra_shape = baseline_array.shape[1:]

        periods = incr._create_period_groups(dates[0], dates[-1], "monthly")
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )

        scenarios = windows.build_scenarios(
            baseline_array=baseline_array,
            counterfactual_spend_factor=0.0,
            dtype="float64",
            channel_axis=None,
            n_channels=baseline_array.shape[-1],
            estimand="per_channel",
        )

        # Separable mode: one all-channels scenario per period.
        assert scenarios.spend.shape == (
            len(periods),
            windows.max_window,
            *extra_shape,
        )
        assert [window.end for window in windows.windows] == [end for _, end in periods]
        # Every channel of a period reads that period's single scenario.
        assert {
            scenarios.rows[(0, channel)] for channel in range(baseline_array.shape[-1])
        } == {0}

    def test_build_counterfactual_scenarios_factor_applied(self, incrementality_lite):
        """Counterfactual factor is only applied to target period dates."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        extra_shape = baseline_array.shape[1:]

        # Use "original" frequency: each period is a single date
        periods = incr._create_period_groups(dates[0], dates[-1], "original")
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )

        def build(factor):
            return windows.build_scenarios(
                baseline_array=baseline_array,
                counterfactual_spend_factor=factor,
                dtype="float64",
                channel_axis=None,
                n_channels=baseline_array.shape[-1],
                estimand="per_channel",
            ).spend

        # Factor = 0 should zero out only the target date
        cf_array_zero = build(0.0)
        # Factor = 1 (no change) should preserve all data
        cf_array_one = build(1.0)

        # With factor=0, some values should be zero (the target period dates)
        assert (cf_array_zero == 0).any()
        # With factor=1, counterfactual should equal baseline (no modification)
        # within padded windows
        expected_baseline = np.zeros(
            (len(periods), windows.max_window, *extra_shape), dtype="float64"
        )
        for i, window in enumerate(windows.windows):
            expected_baseline[i, : window.n_actual] = baseline_array[
                window.in_window
            ].astype("float64")
        np.testing.assert_allclose(cf_array_one, expected_baseline)

    def test_invalid_frequency_raises_validation_error(self, incrementality_lite):
        """Invalid frequency raises pydantic ValidationError."""
        incr, _ = incrementality_lite

        with pytest.raises(ValidationError):
            incr._create_period_groups(
                pd.Timestamp("2023-01-01"),
                pd.Timestamp("2023-03-31"),
                "biweekly",  # invalid
            )


class TestConvenienceFunctions:
    """Test convenience wrapper functions."""

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    def test_contribution_over_spend_matches_the_oracle(
        self, simple_fitted_mmm, simple_mmm_data, frequency
    ):
        """ROAS against a numerator and a denominator the module did not compute.

        Both halves are independent: the increment comes from the
        ``sample_posterior_predictive`` oracle, the spend from the fixture's own
        frame.  Dividing the module's own increment by the module's own spend --
        as this test used to -- checks the division and would pass with an
        arbitrarily wrong increment, which is the whole of what ROAS is.
        """
        roas = simple_fitted_mmm.incrementality.contribution_over_spend(
            frequency=frequency
        )
        increment = compute_ground_truth_incremental_by_period(
            simple_fitted_mmm, frequency=frequency
        )
        spend = source_spend(
            simple_mmm_data["X"], frequency, simple_fitted_mmm.channel_columns
        )

        assert roas.size > 0  # sanity check
        assert not np.isnan(roas).any()  # sanity check
        xr.testing.assert_allclose(roas, increment / spend, rtol=1e-6)

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    def test_marginal_contribution_over_spend_matches_the_oracle(
        self, simple_fitted_mmm, simple_mmm_data, frequency
    ):
        """mROAS is equation (11): a 1 % perturbation over 1 % of the spend.

        Same independence as the total: the numerator is the oracle's increment at
        ``alpha = 1.01`` and the denominator is one percent of the source frame's
        spend, so the factor and the divisor are checked rather than cancelled.
        """
        spend_increase_pct = 0.01

        mroas = simple_fitted_mmm.incrementality.marginal_contribution_over_spend(
            frequency=frequency, spend_increase_pct=spend_increase_pct
        )
        increment = compute_ground_truth_incremental_by_period(
            simple_fitted_mmm,
            frequency=frequency,
            counterfactual_spend_factor=1.0 + spend_increase_pct,
        )
        spend = source_spend(
            simple_mmm_data["X"], frequency, simple_fitted_mmm.channel_columns
        )

        assert not np.isnan(mroas).any()  # sanity check
        xr.testing.assert_allclose(
            mroas, increment / (spend_increase_pct * spend), rtol=1e-6
        )

    def test_contribution_over_spend_handles_zero_spend(self, simple_fitted_mmm):
        """Test that zero spend results in NaN ROAS."""
        from unittest.mock import patch

        incr = simple_fitted_mmm.incrementality

        # Get actual spend and inject a zero entry
        spend = incr._aggregate_spend("original")
        zero_spend = spend.copy(deep=True)
        zero_date = zero_spend.date.values[0]
        zero_channel = zero_spend.channel.values[0]
        zero_spend.loc[dict(date=zero_date, channel=zero_channel)] = 0.0

        with patch.object(incr, "_aggregate_spend", return_value=zero_spend):
            roas = incr.contribution_over_spend(frequency="original")

        # Where spend is zero, ROAS should be NaN
        zero_roas = roas.sel(date=zero_date, channel=zero_channel)
        assert np.isnan(zero_roas).all(), "Expected NaN ROAS where spend is zero"

        # Where spend is non-zero, ROAS should be finite
        nonzero_roas = roas.sel(channel=zero_spend.channel.values[1])
        assert np.isfinite(nonzero_roas).all(), (
            "Expected finite ROAS where spend is non-zero"
        )

    def test_spend_over_contribution_is_reciprocal(self, simple_fitted_mmm):
        """Test that CAC is reciprocal of ROAS."""
        incr = simple_fitted_mmm.incrementality
        roas = incr.contribution_over_spend(frequency="all_time")
        cac = incr.spend_over_contribution(frequency="all_time")

        expected_cac = 1.0 / roas
        xr.testing.assert_allclose(cac, expected_cac)

    def test_marginal_less_than_total_for_saturation(self, simple_fitted_mmm):
        """Test that marginal ROAS < total ROAS for saturating response."""
        incr = simple_fitted_mmm.incrementality

        total_roas = incr.contribution_over_spend(frequency="all_time")
        marginal_roas = incr.marginal_contribution_over_spend(
            frequency="all_time",
            spend_increase_pct=0.01,
        )

        mean_total = total_roas.mean(dim=["chain", "draw"])
        mean_marginal = marginal_roas.mean(dim=["chain", "draw"])

        # For saturating curves, marginal should be less than total
        assert (mean_marginal < mean_total).any()

    @pytest.mark.parametrize(
        "method_name",
        [
            "contribution_over_spend",
            "spend_over_contribution",
            "marginal_contribution_over_spend",
        ],
    )
    def test_convenience_functions_support_period_filtering(
        self, simple_fitted_mmm, method_name
    ):
        """Test that convenience functions accept start_date/end_date."""
        incr = simple_fitted_mmm.incrementality
        all_dates = pd.to_datetime(simple_fitted_mmm.idata.fit_data.date.values)
        mid_date = all_dates[len(all_dates) // 2]

        method = getattr(incr, method_name)
        result = method(
            frequency="original",
            start_date=all_dates[0],
            end_date=mid_date,
        )

        assert len(result.date) < len(all_dates)

    @pytest.mark.parametrize(
        "method_name",
        [
            "contribution_over_spend",
            "spend_over_contribution",
            "marginal_contribution_over_spend",
        ],
    )
    def test_convenience_functions_support_num_samples(
        self, simple_fitted_mmm, method_name
    ):
        """Test that num_samples subsamples the posterior."""
        incr = simple_fitted_mmm.incrementality

        method = getattr(incr, method_name)
        result = method(
            frequency="all_time",
            num_samples=10,
            random_state=42,
        )
        assert result.sizes["draw"] == 10


class TestStackSamples:
    """Flattening ``(chain, draw)`` ahead of the link-specific reduction."""

    def test_preserves_custom_dims_and_their_coords(self):
        """Panel quantities keep every non-sample dimension, labels included.

        ``y_sigma`` and ``mu_original_scale`` both carry the model's custom
        dims, and the reduction broadcasts them against a ``(date, channel,
        *custom_dims)`` perturbation by name, so the labels have to survive.
        """
        da = xr.DataArray(
            np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2),
            dims=("chain", "draw", "country"),
            coords={"country": ["US", "UK"]},
        )

        stacked = Incrementality._stack_samples(da)

        assert stacked.dims == ("sample", "country")
        assert stacked.coords["country"].values.tolist() == ["US", "UK"]

    def test_flattening_is_chain_major(self):
        """Positions along ``sample`` must line up with the batched evaluation.

        ``extract_response_distribution`` stacks the posterior chain-major, so
        anything multiplied into its output has to use the same order.
        """
        da = xr.DataArray(
            np.arange(2 * 3, dtype=float).reshape(2, 3),
            dims=("chain", "draw"),
        )

        stacked = Incrementality._stack_samples(da)

        assert stacked.dims == ("sample",)
        np.testing.assert_allclose(stacked.values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])


class TestSubsampleDraws:
    """Choosing the posterior draws a subsampled result is computed from."""

    def test_rounding_up_to_every_draw_returns_the_posterior(self):
        """Five of six draws round up to three per chain, which is all of them."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        subsample = subsample_draws_per_chain(posterior, num_samples=5)

        assert subsample is posterior

    @pytest.mark.parametrize(
        "subsample",
        [subsample_draws_per_chain, subsample_draws],
        ids=["per_chain", "flattened"],
    )
    @pytest.mark.parametrize("num_samples", [0, -1])
    def test_refuses_fewer_than_one_draw(self, subsample, num_samples):
        """Zero would return an empty ``draw`` dimension instead of failing."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        with pytest.raises(ValueError, match="num_samples must be at least 1"):
            subsample(posterior, num_samples=num_samples)

    def test_picks_the_draws_the_incrementality_methods_read(
        self, log_link_two_chain_fitted_mmm
    ):
        """The same sample count and seed select the draws a method computes from.

        A readout computed on the subsample then pairs with the method's result
        by ``chain`` and ``draw``.
        """
        mmm = log_link_two_chain_fitted_mmm
        posterior = mmm.idata.posterior.dataset

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=123
        )
        subsample = subsample_draws_per_chain(
            posterior, num_samples=10, random_state=123
        )

        # Two chains, so a subsampler that flattens them would pick other draws.
        assert subsample.sizes["chain"] == 2
        assert subsample.sizes["draw"] < posterior.sizes["draw"]
        np.testing.assert_array_equal(result["chain"], subsample["chain"])
        np.testing.assert_array_equal(result["draw"], subsample["draw"])

    def test_the_private_name_warns(self):
        """The private name released up to 1.5.0 still works, with a warning."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        with pytest.warns(
            FutureWarning, match=r"incrementality\.subsample_draws_per_chain"
        ):
            subsample = incrementality_module._subsample_draws_per_chain(
                posterior, num_samples=2, random_state=0
            )

        xr.testing.assert_identical(
            subsample,
            subsample_draws_per_chain(posterior, num_samples=2, random_state=0),
        )


class TestIncrementalReducers:
    """Unit tests for the link-specific reduction, without a fitted model.

    These exercise the one piece of the calculation that depends on the link
    function, in isolation from the counterfactual machinery.
    """

    @staticmethod
    def _delta(values, dates):
        return xr.DataArray(
            np.asarray(values, dtype=float),
            dims=("sample", "date", "channel"),
            coords={"date": dates},
        )

    def test_identity_reducer_is_scaled_sum_over_date(self):
        """Identity link: the base term cancels, leaving s * sum_t delta."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta([[[1.0, -2.0], [3.0, 4.0], [0.5, 0.5]]], dates)

        result = IdentityLinkReducer(scale=10.0).counterfactual_minus_baseline(delta)

        np.testing.assert_allclose(result.values, [[45.0, 25.0]])
        assert result.dims == ("sample", "channel")

    def test_log_reducer_weights_by_baseline_response(self):
        """Log link: sum_t yhat_t * (exp(delta) - 1)."""
        dates = pd.date_range("2024-01-01", periods=2, freq="W")
        delta = self._delta([[[0.1, -0.2], [0.3, -0.4]]], dates)
        baseline = xr.DataArray(
            [[100.0, 200.0]],
            dims=("sample", "date"),
            coords={"date": dates},
        )

        result = LogLinkReducer(baseline_response=baseline)
        result = result.counterfactual_minus_baseline(delta)

        expected = [
            [
                100.0 * np.expm1(0.1) + 200.0 * np.expm1(0.3),
                100.0 * np.expm1(-0.2) + 200.0 * np.expm1(-0.4),
            ]
        ]
        np.testing.assert_allclose(result.values, expected)

    def test_log_reducer_selects_baseline_by_date_label(self):
        """The baseline spans the fitted data; only the eval window is used."""
        all_dates = pd.date_range("2024-01-01", periods=5, freq="W")
        baseline = xr.DataArray(
            [[1.0, 2.0, 4.0, 8.0, 16.0]],
            dims=("sample", "date"),
            coords={"date": all_dates},
        )
        window = all_dates[2:4]
        delta = self._delta([[[0.5], [0.25]]], window)

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        expected = 4.0 * np.expm1(0.5) + 8.0 * np.expm1(0.25)
        np.testing.assert_allclose(result.values, [[expected]])

    @pytest.mark.parametrize(
        "call",
        [
            lambda inc: inc.compute_incremental_contribution(frequency="all_time"),
            lambda inc: inc.split_incremental_contribution_over_time(
                frequency="original"
            ),
        ],
        ids=["total", "band"],
    )
    def test_a_dim_the_reducer_brings_in_is_refused(
        self, simple_fitted_mmm, monkeypatch, call
    ):
        """The increment is laid out by name, so an unexpected dim raises instead of riding along."""
        real = IdentityLinkReducer.per_date_increment

        def with_extra_dim(self, delta, **kwargs):
            return real(self, delta, **kwargs).expand_dims(extra=2)

        monkeypatch.setattr(IdentityLinkReducer, "per_date_increment", with_extra_dim)

        with pytest.raises(ValueError, match="extra"):
            call(simple_fitted_mmm.incrementality)

    def test_log_reducer_zero_perturbation_gives_zero(self):
        """No change in the linear predictor means no incremental response."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta(np.zeros((2, 3, 2)), dates)
        baseline = xr.DataArray(
            np.full((2, 3), 50.0),
            dims=("sample", "date"),
            coords={"date": dates},
        )

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        np.testing.assert_allclose(result.values, np.zeros((2, 2)))

    def test_log_reducer_beats_naive_exp_minus_one_on_tiny_perturbation(self):
        """expm1 keeps precision where exp(x) - 1 loses it.

        Marginal incrementality perturbs spend by 1 %, so delta is small and
        ``exp(delta) - 1`` cancels leading digits.
        """
        dates = pd.date_range("2024-01-01", periods=1, freq="W")
        tiny = 1e-17
        delta = self._delta([[[tiny]]], dates)
        baseline = xr.DataArray(
            [[1.0]], dims=("sample", "date"), coords={"date": dates}
        )

        result = LogLinkReducer(
            baseline_response=baseline
        ).counterfactual_minus_baseline(delta)

        # exp(1e-17) - 1 rounds to exactly 0 in float64; expm1 does not.
        assert np.exp(tiny) - 1.0 == 0.0
        np.testing.assert_allclose(result.values, [[tiny]])

    @pytest.mark.parametrize("link", ["identity", "log"])
    def test_per_date_increment_sums_to_the_reduction(self, link):
        """The kept-axis term is exactly what the window sum reduces."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W")
        delta = self._delta([[[0.1, -0.2], [0.3, 0.4], [0.05, 0.5]]], dates)
        reducer = (
            IdentityLinkReducer(scale=10.0)
            if link == "identity"
            else LogLinkReducer(
                baseline_response=xr.DataArray(
                    [[2.0, 3.0, 5.0]],
                    dims=("sample", "date"),
                    coords={"date": dates},
                )
            )
        )

        per_date = reducer.per_date_increment(delta)

        assert "date" in per_date.dims
        xr.testing.assert_allclose(
            per_date.sum("date"), reducer.counterfactual_minus_baseline(delta)
        )

    def test_reducer_is_abstract(self):
        """The base class cannot be instantiated without a reduction."""
        with pytest.raises(TypeError):
            IncrementalReducer()

    def test_a_reducer_must_decide_how_to_restrict_to_samples(self):
        """A reducer without ``for_samples`` cannot be instantiated.

        Inheriting ``return self`` while holding a per-sample input would pass
        every test small enough to be one block, and fail only on a posterior
        large enough to be split.
        """

        class Undecided(IncrementalReducer):
            def per_date_increment(self, delta):
                return delta

        with pytest.raises(TypeError, match="for_samples"):
            Undecided()


class TestLogLinkIncrementality:
    """Incrementality for multiplicative (log-link) models."""

    @pytest.mark.parametrize(
        "model_fixture, frequency, include_carryover, counterfactual_spend_factor",
        [
            ("log_link_fitted_mmm", "all_time", True, 0.0),
            ("log_link_fitted_mmm", "monthly", True, 0.0),
            ("log_link_fitted_mmm", "all_time", False, 0.0),
            # At all_time the carryover mask cannot differ (the last period
            # already ends at the last fitted date), so a monthly case is what
            # actually exercises include_carryover=False under a log link.
            ("log_link_fitted_mmm", "monthly", False, 0.0),
            ("log_link_fitted_mmm", "all_time", True, 1.01),
            # Factors strictly between 0 and 1 measure the cost of *less*
            # spend, and 1.0 is the no-op boundary of the sign convention.
            ("log_link_fitted_mmm", "all_time", True, 0.5),
            ("log_link_fitted_mmm", "all_time", True, 1.0),
            # Controls enter the baseline weight rather than cancelling.
            ("log_link_control_fitted_mmm", "all_time", True, 0.0),
            ("log_link_control_fitted_mmm", "all_time", True, 1.01),
            # HSGP media multiplier on the date-dependent evaluation path.
            ("log_link_time_varying_media_fitted_mmm", "all_time", True, 0.0),
            ("log_link_time_varying_media_fitted_mmm", "monthly", True, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", True, 0.0),
            ("log_link_panel_fitted_mmm", "monthly", True, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", False, 0.0),
            ("log_link_panel_fitted_mmm", "all_time", True, 1.01),
        ],
    )
    def test_matches_per_channel_ground_truth(
        self,
        request,
        model_fixture,
        frequency,
        include_carryover,
        counterfactual_spend_factor,
    ):
        """Validate against brute-force per-channel response-scale counterfactuals.

        The ground truth runs one ``sample_posterior_predictive`` per
        ``(period, channel)`` on ``mu_original_scale``.  Matching it confirms
        that reading per-channel increments off a single all-channels
        perturbation stays valid under a log link, provided the baseline
        response is used as the weight.
        """
        mmm = request.getfixturevalue(model_fixture)

        gt = compute_log_link_ground_truth_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )
        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
        )

        assert not np.isnan(gt).any()  # sanity check
        # Increments are differences of ~1e15 response terms; a 1-ULP difference in
        # the linear predictor (pytensor>=3.2) gives ~1e-6 relative error.
        xr.testing.assert_allclose(result, gt, rtol=1e-5)

    def test_single_channel_equals_total_media_contribution(
        self, log_link_single_channel_fitted_mmm
    ):
        """With one channel, incrementality must equal the model's own counterfactual.

        ``LogLinkSpec.create_media_contribution_deterministic`` registers
        ``total_media_contribution_original_scale`` as
        ``sum_t [exp(mu) - exp(mu - mu_media)] * s``.  With a single channel
        ``mu_media`` is that channel's contribution, and ``LogSaturation`` maps
        zero spend to zero contribution, so a full-range zero-out counterfactual
        must reproduce it draw for draw.
        """
        mmm = log_link_single_channel_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            counterfactual_spend_factor=0.0,
        ).squeeze("channel", drop=True)
        expected = mmm.idata.posterior["total_media_contribution_original_scale"]

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_channel_increments_exceed_total_media_by_the_overlap(
        self, log_link_fitted_mmm
    ):
        """Per-channel increments must not sum to the total media increment.

        Under a log link, removing both channels at once is not the sum of
        removing each alone.  Writing :math:`e_m = \\exp(-v_m)`, the per-channel
        increments sum to :math:`\\sum_t \\hat{Y}_t (2 - e_1 - e_2)` while the
        joint knock-out is :math:`\\sum_t \\hat{Y}_t (1 - e_1 e_2)`, leaving an
        overlap of :math:`\\sum_t \\hat{Y}_t (1 - e_1)(1 - e_2) > 0` whenever
        both contributions are positive.  So the per-channel sum *overstates*
        the joint effect: media effects double count where they coincide.

        This is a property of the model, not of the estimator.  Asserting the
        direction pins the interpretation down, so nobody "fixes" the module
        into forcing additivity.
        """
        mmm = log_link_fitted_mmm
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        per_channel = mmm.incrementality.compute_incremental_contribution(**kwargs)
        joint = mmm.incrementality.compute_joint_incremental_contribution(**kwargs)

        # LogSaturation with a HalfNormal beta keeps every contribution
        # positive, which is what fixes the sign of the overlap term.
        assert (mmm.idata.posterior["channel_contribution"] > 0).all()

        summed = per_channel.sum(dim="channel")
        assert (summed > joint).all()
        assert not np.allclose(summed.values, joint.values)

        # The joint estimand is a spend knock-out, and LogSaturation sends zero
        # spend to zero contribution, so it has to land on the model's own
        # media counterfactual deterministic.
        xr.testing.assert_allclose(
            joint,
            mmm.idata.posterior["total_media_contribution_original_scale"],
            rtol=1e-6,
        )

    def test_result_is_not_the_linear_predictor_difference(self, log_link_fitted_mmm):
        """Guard against a regression to summing linear-predictor contributions.

        The pre-fix behaviour summed ``channel_contribution`` differences and
        multiplied by ``target_scale``, which is not incremental response under
        a log link.  Assert the two disagree, so an accidental revert fails
        loudly rather than returning plausible-looking numbers.
        """
        mmm = log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time",
            counterfactual_spend_factor=0.0,
        )

        actual_data = mmm.model["channel_data"].get_value()
        baseline = evaluate_under_spend(mmm, actual_data, "channel_contribution")
        cf = evaluate_under_spend(
            mmm, np.zeros_like(actual_data), "channel_contribution"
        )
        linear_predictor_version = (baseline - cf).sum(
            dim="date"
        ) * mmm.data.get_target_scale()

        assert not np.allclose(
            result.values, linear_predictor_version.transpose(*result.dims).values
        )

    def test_mean_central_tendency_applies_lognormal_correction(
        self, log_link_fitted_mmm
    ):
        """``central_tendency="mean"`` rescales by exp(sigma**2 / 2) per draw.

        The correction multiplies the baseline response, which enters the
        increment linearly, so it factors straight through the sum.
        """
        incr = log_link_fitted_mmm.incrementality
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        median = incr.compute_incremental_contribution(
            central_tendency="median", **kwargs
        )
        mean = incr.compute_incremental_contribution(central_tendency="mean", **kwargs)

        sigma = log_link_fitted_mmm.idata.posterior["y_sigma"]
        expected_ratio = np.exp(sigma**2 / 2)

        ratio = (mean / median).transpose("chain", "draw", "channel")
        np.testing.assert_allclose(
            ratio.values,
            np.broadcast_to(
                expected_ratio.values[..., None],
                ratio.shape,
            ),
            rtol=1e-6,
        )

    def test_panel_mean_central_tendency_corrects_each_custom_dim_cell(
        self, log_link_panel_fitted_mmm
    ):
        """Panel ``central_tendency="mean"`` applies each cell's own sigma.

        A panel ``y_sigma`` keeps the model's custom dims, so the LogNormal
        correction differs per country.  Collapsing it to a single factor --
        or dropping the dim while stacking samples -- has to fail here.
        """
        incr = log_link_panel_fitted_mmm.incrementality
        kwargs = {"frequency": "all_time", "counterfactual_spend_factor": 0.0}

        median = incr.compute_incremental_contribution(
            central_tendency="median", **kwargs
        )
        mean = incr.compute_incremental_contribution(central_tendency="mean", **kwargs)

        sigma = log_link_panel_fitted_mmm.idata.posterior["y_sigma"]
        assert "country" in sigma.dims  # guards the premise of this test

        ratio = mean / median
        xr.testing.assert_allclose(
            ratio, np.exp(sigma**2 / 2).broadcast_like(ratio), rtol=1e-6
        )

    def test_convenience_methods_match_the_log_link_oracle(
        self, log_link_fitted_mmm, log_link_mmm_data
    ):
        """ROAS and mROAS under a log link, against response-scale counterfactuals.

        This is the headline of the change and it needs a number, not a shape.
        Asserting only that the results are finite and reciprocal -- as this used
        to -- passes for any increment whatsoever, so the correctness of the
        log-link ROAS rested entirely on the increment's own tests.
        """
        mmm = log_link_fitted_mmm
        incr = mmm.incrementality
        spend = source_spend(log_link_mmm_data["X"], "all_time", mmm.channel_columns)

        roas = incr.contribution_over_spend(frequency="all_time")
        mroas = incr.marginal_contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(
            roas,
            compute_log_link_ground_truth_by_period(mmm, frequency="all_time") / spend,
            rtol=1e-6,
        )
        xr.testing.assert_allclose(
            mroas,
            compute_log_link_ground_truth_by_period(
                mmm, frequency="all_time", counterfactual_spend_factor=1.01
            )
            / (0.01 * spend),
            rtol=1e-6,
        )

    def test_cac_is_the_reciprocal_of_roas_under_log_link(self, log_link_fitted_mmm):
        """CAC adds nothing but a reciprocal, and the dimensions survive it."""
        incr = log_link_fitted_mmm.incrementality

        roas = incr.contribution_over_spend(frequency="all_time")
        cac = incr.spend_over_contribution(frequency="all_time")

        for result in (roas, cac):
            assert set(result.dims) == {"chain", "draw", "channel"}
            assert np.isfinite(result.values).all()
        np.testing.assert_allclose(cac.values, 1.0 / roas.values, rtol=1e-10)

    def test_a_two_chain_posterior_matches_the_oracle(
        self, log_link_two_chain_fitted_mmm
    ):
        """Draws are flattened chain-major, and the flattening has to be right.

        The reduction lines a posterior array up against a batched graph
        evaluation positionally, so its ``(chain, draw)`` flattening has to agree
        with the one ``extract_response_distribution`` used.  With a single chain
        both orders coincide and a mismatch is invisible; with two it is a wrong
        number rather than an error, which is why every log-link fixture having
        ``chain=1`` was worth fixing.
        """
        mmm = log_link_two_chain_fitted_mmm
        assert mmm.idata.posterior.dataset.sizes["chain"] == 2  # guards the premise

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(mmm, frequency="all_time")

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

        # The mean correction is also per draw, so it has to survive the same
        # flattening rather than being broadcast against the wrong chain.
        mean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", central_tendency="mean"
        )
        sigma = mmm.idata.posterior["y_sigma"]
        xr.testing.assert_allclose(
            mean / result, np.exp(sigma**2 / 2).broadcast_like(result), rtol=1e-6
        )

    def test_num_samples_matches_the_oracle_on_the_selected_draws(
        self, log_link_two_chain_fitted_mmm
    ):
        """Subsampling keeps the baseline weights aligned with the evaluated draws.

        ``LogLinkReducer`` weights each draw's linear-predictor change by the
        *same* draw's baseline response, taken from the subsampled posterior,
        while the change itself comes from a graph conditioned on that same
        subsample.  A draw misalignment between the two would weight deltas by
        the wrong draws' baselines -- a silently wrong number, not an error --
        and a self-consistency check cannot see it.  So the subsampled result is
        compared against the full oracle at the labels of the draws it reports,
        on a two-chain posterior so the chain-major flattening is observable too.
        """
        mmm = log_link_two_chain_fitted_mmm
        num_samples = 10

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=num_samples, random_state=123
        )

        full = compute_log_link_ground_truth_by_period(mmm, frequency="all_time")
        expected = full.sel(chain=result.chain, draw=result.draw)

        np.testing.assert_allclose(
            result.transpose(*expected.dims).values, expected.values, rtol=1e-6
        )

    def test_mean_central_tendency_matches_the_corrected_oracle(
        self, log_link_fitted_mmm
    ):
        """End to end, the mean scale is the median-scale oracle times exp(sigma^2/2).

        The ratio tests above cannot catch a mean-scale result that is wrong on
        both scales by the same factor.  The correction multiplies the baseline
        weight, which enters the increment linearly, so the corrected oracle is
        exact rather than approximate -- and a monthly frequency runs it through
        the windowing rather than only the full range.
        """
        mmm = log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", central_tendency="mean"
        )

        sigma = mmm.idata.posterior["y_sigma"]
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly"
        ) * np.exp(sigma**2 / 2)

        xr.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=1e-6)

    def test_contribution_over_spend_matches_the_monthly_log_link_oracle(
        self, log_link_fitted_mmm, log_link_mmm_data
    ):
        """Monthly ROAS under a log link: windowed increments over monthly spend.

        The all-time case divides one number by one number; the monthly one has
        to line period labels up between the increment and the spend, which is
        where a date-alignment bug would hide.
        """
        mmm = log_link_fitted_mmm

        roas = mmm.incrementality.contribution_over_spend(frequency="monthly")

        spend = source_spend(log_link_mmm_data["X"], "monthly", mmm.channel_columns)
        expected = (
            compute_log_link_ground_truth_by_period(mmm, frequency="monthly") / spend
        )

        assert not np.isnan(roas).any()
        xr.testing.assert_allclose(roas, expected, rtol=1e-6)

    def test_panel_roas_matches_the_log_link_oracle(
        self, log_link_panel_fitted_mmm, panel_mmm_data
    ):
        """Panel ROAS divides each country's increment by that country's spend."""
        mmm = log_link_panel_fitted_mmm

        roas = mmm.incrementality.contribution_over_spend(frequency="all_time")

        totals = panel_mmm_data["X"].groupby("country")[list(mmm.channel_columns)].sum()
        spend = xr.DataArray(
            totals.to_numpy(),
            dims=("country", "channel"),
            coords={
                "country": totals.index.to_list(),
                "channel": list(mmm.channel_columns),
            },
        )
        expected = (
            compute_log_link_ground_truth_by_period(mmm, frequency="all_time") / spend
        )

        assert set(roas.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(roas, expected.transpose(*roas.dims), rtol=1e-6)

    def test_date_filtering_matches_the_log_link_oracle(self, log_link_fitted_mmm):
        """``start_date``/``end_date`` restrict the periods, not just the output.

        The identity-link filtering test only checks the returned date labels;
        under a log link the filtered increment also has to carry the right
        baseline weights for the shorter window, so it is compared against the
        oracle built over the same restricted range.
        """
        mmm = log_link_fitted_mmm
        dates = pd.to_datetime(mmm.idata.fit_data.date.values)
        start, end = dates[3], dates[9]

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", start_date=start, end_date=end
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", start_date=start, end_date=end
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)
        # And the restriction genuinely changed the answer.
        full = mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert not np.allclose(result.values, full.values)


class TestLinkDispatch:
    """Selection of the link-specific reducer."""

    def test_identity_link_uses_identity_reducer(self, simple_fitted_mmm):
        incr = simple_fitted_mmm.incrementality
        reducer = incr._build_reducer(incr.idata.posterior.dataset, "median")
        assert isinstance(reducer, IdentityLinkReducer)

    def test_log_link_uses_log_reducer(self, log_link_fitted_mmm):
        incr = log_link_fitted_mmm.incrementality
        reducer = incr._build_reducer(incr.idata.posterior.dataset, "median")
        assert isinstance(reducer, LogLinkReducer)

    def test_unknown_link_raises_not_implemented(self, simple_fitted_mmm):
        """A new link must add a reducer rather than silently reuse the additive one."""
        incr = simple_fitted_mmm.incrementality
        incr.model.link = "sqrt"

        with pytest.raises(NotImplementedError, match="link='sqrt'"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_invalid_central_tendency_raises(self, simple_fitted_mmm):
        incr = simple_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="central_tendency must be"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mode"
            )

    def test_central_tendency_is_a_no_op_for_identity_link(self, simple_fitted_mmm):
        """The Normal likelihood's mean equals its median, so both agree."""
        incr = simple_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(
            frequency="all_time", central_tendency="median"
        )
        mean = incr.compute_incremental_contribution(
            frequency="all_time", central_tendency="mean"
        )

        xr.testing.assert_allclose(median, mean)

    def test_truncated_normal_refuses_mean_central_tendency(
        self, truncated_normal_fitted_mmm
    ):
        """An offset correction cannot be folded into the reducer's scale.

        Truncation shifts ``E[y]`` off ``mu`` by an amount that is nonlinear in
        ``mu``, so it neither cancels in the difference of two predictions nor
        survives as a factor.  Returning ``1.0``, which is what happened before
        the correction was likelihood-aware, is the bug this refuses to
        reproduce.  The median needs no correction, so it still works, and the
        message has to point at the entry point that *can* apply the offset.
        """
        incr = truncated_normal_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(frequency="all_time")
        assert np.isfinite(median.values).all()

        with pytest.raises(ValueError, match="is an offset, not a factor"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mean"
            )

        # The other entry point corrects a level, so it does apply the offset.
        corrected = (
            truncated_normal_fitted_mmm.compute_counterfactual_contributions_dataset(
                central_tendency="mean"
            )
        )
        uncorrected = (
            truncated_normal_fitted_mmm.compute_counterfactual_contributions_dataset(
                central_tendency="median"
            )
        )
        assert not corrected["intercept"].equals(uncorrected["intercept"])

    def test_missing_baseline_response_raises(self, log_link_fitted_mmm):
        """A posterior stripped of the response-scale prediction fails clearly."""
        incr = log_link_fitted_mmm.incrementality
        posterior = incr.idata.posterior.dataset.drop_vars("mu_original_scale")

        with pytest.raises(ValueError, match="mu_original_scale"):
            incr._build_reducer(posterior, "median")

    def test_fixed_sigma_lognormal_refuses_mean_central_tendency(
        self, log_link_fixed_sigma_fitted_mmm
    ):
        """A fixed LogNormal sigma leaves no ``y_sigma`` to build the correction from.

        The median scale needs no correction, so it still works; asking for the
        mean has to fail with a message naming the missing variable rather than
        silently returning median-scale numbers.
        """
        incr = log_link_fixed_sigma_fitted_mmm.incrementality

        median = incr.compute_incremental_contribution(frequency="all_time")
        assert np.isfinite(median.values).all()

        with pytest.raises(ValueError, match="y_sigma"):
            incr.compute_incremental_contribution(
                frequency="all_time", central_tendency="mean"
            )


class TestMediatedMuEffects:
    """Incrementality when a ``mu_effect`` stands between spend and the response.

    The module's original assumption was that a spend counterfactual reaches the
    response only through ``channel_contribution``.  A funnel effect breaks that:
    it reads ``channel_data`` itself, so part of the incremental response travels
    through the effect rather than through ``channel_contribution``.  These tests
    pin down that the mediated part is now included, that it is *material* (so a
    regression would be caught rather than shrugged at), and that an effect which
    has not opted in is refused instead of silently dropped.
    """

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize("counterfactual_spend_factor", [0.0, 1.01])
    def test_matches_oracle_under_log_link(
        self, funnel_log_link_fitted_mmm, frequency, counterfactual_spend_factor
    ):
        """Mediated increments match a per-channel posterior-predictive oracle.

        The oracle re-runs ``sample_posterior_predictive`` on the response scale
        for every (period, channel) counterfactual and never forms a
        linear-predictor difference, so agreement checks the mediated algebra,
        the widened carryover window and the windowing of the effect's own
        ``lf_budget`` data all at once.
        """
        mmm = funnel_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            l_max=effective_l_max(mmm),
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_matches_oracle_under_identity_link(self, funnel_identity_fitted_mmm):
        """The mediated path is included under an additive link too.

        Under ``link="identity"`` the increment is ``target_scale`` times the
        summed change in the linear predictor, so the oracle can read the
        mediated part straight off the effect's own contribution deterministic --
        an independent route to the same number.
        """
        mmm = funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, "funnel_effect_contribution", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_leave_one_out_overcounts_the_joint(self, funnel_log_link_fitted_mmm):
        """Per-channel increments do not sum to the joint, and are labelled so.

        Two sources of non-additivity compound here: the log link, and a funnel
        that mixes channels inside a saturating transform.  The per-channel
        numbers are leave-one-out, so interaction mass is counted by every
        channel that touches it and the sum exceeds the joint.  Asserting the
        direction rather than a value keeps this a statement about the estimand.
        """
        incr = funnel_log_link_fitted_mmm.incrementality

        loo = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        loo_total = float(loo.sum("channel").mean(("chain", "draw")))
        joint_total = float(joint.mean(("chain", "draw")))

        assert joint_total > 0
        assert loo_total > joint_total

    def test_joint_equals_channel_sum_for_an_additive_model(self, simple_fitted_mmm):
        """With an additive link and no mediation the two estimands coincide.

        This is the boundary case the paper's :math:`\\text{ROAS}_m` derivation
        assumes, and the reason the joint estimand is not interesting there.
        """
        incr = simple_fitted_mmm.incrementality

        loo = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        xr.testing.assert_allclose(loo.sum("channel"), joint, rtol=1e-10)

    def test_ignoring_the_mediated_path_understates_the_increment(
        self, funnel_log_link_fitted_mmm, monkeypatch
    ):
        """The mediated part is material, not a rounding correction.

        Reproduces the pre-fix behaviour by resolving no effects at all, which is
        exactly what the module used to do, and checks the resulting number is
        materially smaller.  Without a magnitude assertion, a regression that
        quietly dropped the effect again would still pass every other test here.

        Dropping the effect also has to be *caught*, so the completeness guard
        is checked to fire before being disabled to take the measurement.
        """
        incr = funnel_log_link_fitted_mmm.incrementality
        full = incr.compute_incremental_contribution(frequency="all_time")

        monkeypatch.setattr(
            incrementality_module, "resolve_channel_dependent_effects", lambda model: ()
        )
        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

        monkeypatch.setattr(
            SpendProbe,
            "assert_increment_is_complete",
            lambda self, **kwargs: None,
        )
        direct_only = incr.compute_incremental_contribution(frequency="all_time")

        full_total = float(full.sum("channel").mean(("chain", "draw")))
        direct_total = float(direct_only.sum("channel").mean(("chain", "draw")))

        assert full_total > 0
        # The mediated path carries a double-digit share for one of the channels
        # in this fixture.  How large a share is a property of the priors, so the
        # bound is deliberately loose; what it rules out is the path vanishing.
        assert direct_total < 0.95 * full_total

    @pytest.fixture
    def probed(self, monkeypatch):
        """Every :class:`ProbedReach` ``_probe_reach`` returns during the test."""
        results = []
        probe_reach = Incrementality._probe_reach

        def spy(self, *args, **kwargs):
            result = probe_reach(self, *args, **kwargs)
            results.append(result)
            return result

        monkeypatch.setattr(Incrementality, "_probe_reach", spy)
        return results

    def test_the_retained_baseline_drops_the_predictor(
        self, funnel_log_link_fitted_mmm, probed, monkeypatch
    ):
        """``mu`` is evaluated for the completeness check, then freed.

        Nothing after the check reads it, and the request holds the baseline
        until it ends.  The array itself is checked, not the dict key: the
        saving relies on the probe and the request sharing one baseline dict.
        """
        predictors = []
        evaluate = CounterfactualEvaluator.evaluate_baseline

        def spy(self, *args, **kwargs):
            out = evaluate(self, *args, **kwargs)
            predictors.append(weakref.ref(out[LINEAR_PREDICTOR]))
            return out

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", spy)
        funnel_log_link_fitted_mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        gc.collect()

        # Still holds the probe and the baseline.
        (result,) = probed
        stats = next(iter(result.probe.probes.values()))
        # The predictor was there, and the probe checked against it.
        assert stats.accounted
        # The first evaluation in _probe_reach is the baseline.
        assert predictors[0]() is None
        assert LINEAR_PREDICTOR not in result.baseline

    def test_folding_the_probe_one_sample_at_a_time_changes_nothing(
        self, mixing_funnel_identity_fitted_mmm, probed, monkeypatch
    ):
        """The probe's checks read maxima, so slicing the samples cannot move them.

        The fixtures are small enough to fold in one slice, so the slicing is
        forced here: one sample per slice, through the reach, the completeness
        check and the channel-mixing check, on a model that mixes channels.
        """
        incr = mixing_funnel_identity_fitted_mmm.incrementality

        whole = incr.compute_incremental_contribution(frequency="all_time")
        whole_mixes = probed[0].probe.mixes_channels(
            non_date_dims=probed[0].evaluator.non_date_dims
        )
        monkeypatch.setattr(ProbeStatistics, "FOLD_ELEMENTS", 1)
        sliced = incr.compute_incremental_contribution(frequency="all_time")
        sliced_mixes = probed[1].probe.mixes_channels(
            non_date_dims=probed[1].evaluator.non_date_dims
        )

        first, second = probed
        assert first.probe.probes.keys() == second.probe.probes.keys()
        for index, stats in first.probe.probes.items():
            assert stats.accounted
            assert_identical_statistics(stats, second.probe.probes[index])
        assert second.reach == first.reach
        assert whole_mixes
        assert sliced_mixes == whole_mixes
        xr.testing.assert_identical(sliced, whole)

    def test_effect_that_ignores_spend_is_left_alone(self, trend_effect_fitted_mmm):
        """A ``mu_effect`` the counterfactual cannot reach needs no opt-in.

        A linear trend does not read ``channel_data``, so it cancels in the
        difference.  It must be skipped without ever consulting its spec --
        otherwise every effect that already exists would suddenly have to opt in.
        """
        incr = trend_effect_fitted_mmm.incrementality

        assert resolve_channel_dependent_effects(incr.model) == ()
        # And the computation still runs, on the separable path.
        result = incr.compute_incremental_contribution(frequency="all_time")
        assert set(result.dims) == {"chain", "draw", "channel"}

    def test_effect_without_a_spec_raises(self, funnel_not_opted_in_fitted_mmm):
        """A spend-dependent effect that has not opted in is refused."""
        incr = funnel_not_opted_in_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="incrementality_spec"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_duck_typed_baseline_effect_still_works(
        self, duck_typed_baseline_effect_fitted_mmm
    ):
        """An effect that is not a ``MuEffect`` does not break incrementality.

        The additive-effect module documents duck typing as a supported way to
        write an effect, so such an effect has no ``contribution_var_name`` to
        read.  It is also not reached by a spend counterfactual here, which
        makes asking it for one pointless.  Demanding the attribute up front
        would turn every model owning such an effect into a crash.
        """
        incr = duck_typed_baseline_effect_fitted_mmm.incrementality

        assert resolve_channel_dependent_effects(incr.model) == ()
        result = incr.compute_incremental_contribution(frequency="all_time")
        assert set(result.dims) == {"chain", "draw", "channel"}

    def test_a_duck_typed_spend_effect_is_refused(
        self, duck_typed_spend_effect_fitted_mmm
    ):
        """An unattributable effect that spend reaches is caught, not ignored.

        The other side of the previous test: being unable to name the effect's
        contribution is only harmless while the counterfactual cannot reach it.
        Here it can, so the increment would be missing a real path -- and the
        completeness guard is what notices, since effect resolution deliberately
        said nothing.
        """
        incr = duck_typed_spend_effect_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_misreported_contribution_is_refused(self, funnel_misreported_fitted_mmm):
        """Naming the wrong contribution variable does not pass unnoticed.

        The effect names ``funnel_demand``: a real variable, spend-dependent,
        and not the term it adds to the linear predictor.  Evaluating it in
        place of the true contribution would leave the mediated path out of the
        increment while looking entirely well-formed.
        """
        incr = funnel_misreported_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="Some path from spend"):
            incr.compute_incremental_contribution(frequency="all_time")

    @pytest.mark.parametrize(
        "model_fixture, blocked",
        [
            pytest.param("latent_demand_fitted_mmm", "latent_demand", id="opted in"),
            pytest.param(
                "two_route_latent_demand_fitted_mmm",
                "latent_demand",
                id="also reads spend directly",
            ),
            pytest.param(
                "misnamed_latent_demand_fitted_mmm",
                "latent_demand",
                id="contribution under another name",
            ),
            pytest.param(
                "duck_typed_latent_demand_fitted_mmm", "duck_demand", id="duck typed"
            ),
        ],
    )
    def test_a_spend_path_through_a_random_variable_is_refused(
        self, request, model_fixture, blocked
    ):
        """A mediator the posterior holds fixed is named, not left out of the increment.

        ``demand ~ Normal(f(spend), sigma)`` keeps its posterior draws whatever
        spend is, so the path from spend through it to the target is cut.  The
        opt-in check is satisfied by the effect's spec, or never sees the effect,
        and the completeness check compares a predictor and accounted nodes that
        both fail to move through ``demand``.  Before the structural guard the
        first case failed with an error about a ``__batch__`` dimension, and the
        other three returned the rest of the effect of spend as the total.
        """
        incr = request.getfixturevalue(model_fixture).incrementality

        with pytest.raises(NotImplementedError, match=blocked):
            incr.compute_joint_incremental_contribution(frequency="all_time")

    @pytest.mark.parametrize(
        "request_increment",
        [
            pytest.param(
                lambda incr: incr.contribution_over_spend(frequency="all_time"),
                id="ratio",
            ),
            pytest.param(
                lambda incr: incr.split_incremental_contribution_over_time(
                    frequency="monthly"
                ),
                id="split on windows",
            ),
            pytest.param(
                lambda incr: incr.split_incremental_contribution_over_time(
                    frequency="monthly", estimand="allocation"
                ),
                id="allocation",
            ),
        ],
    )
    def test_every_route_refuses_a_blocked_spend_path(
        self, misnamed_latent_demand_fitted_mmm, request_increment
    ):
        """Every public route reads the model through the same door.

        The allocation has structural guards of its own, but they look for a
        channel-dependent effect, and an effect that was never resolved is not
        one.  On windows the same model used to fail on the shape of
        ``demand``'s draws, which span the fitted dates and not the window.
        """
        incr = misnamed_latent_demand_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="latent_demand"):
            request_increment(incr)

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize(
        "fixture_name",
        [
            pytest.param(
                "measured_hub_fitted_mmm",
                id="a likelihood on an indicator of the mediator",
            ),
            pytest.param(
                "non_centered_demand_fitted_mmm",
                id="demand as a function of spend plus a shock",
            ),
        ],
    )
    def test_a_mediator_the_counterfactual_moves_matches_the_oracle(
        self, request, fixture_name, frequency
    ):
        """The two ways of writing a mediator that propagates are answered in full.

        A likelihood on an indicator is downstream of spend and feeds nothing,
        so it is not on a path.  The second model is what the refusal tells an
        author to write: its random variable does not depend on spend, and the
        shock built from it is frozen, which is what cuts it to a window.
        """
        mmm = request.getfixturevalue(fixture_name)

        result = mmm.incrementality.compute_incremental_contribution(
            frequency=frequency
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency=frequency, l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_second_node_named_mu_leaves_the_increment_unchanged(
        self, funnel_identity_fitted_mmm, shadow_named_node
    ):
        """A second node named ``mu`` no longer creates an ambiguity.

        ``mu`` used to be anonymous under the identity link, so recovering it
        meant scanning the graph, where a shadow node made the name useless and
        the computation had to stop.  It is now registered as a Deterministic
        under both links, so it resolves through ``named_vars``, where PyMC
        enforces a unique name, and the shadow is simply not consulted.  The
        increment therefore has to come back *identical*, not merely non-None:
        a shadow that shifted the numbers would mean the wrong node was found.
        """
        incr = funnel_identity_fitted_mmm.incrementality
        unshadowed = incr.compute_incremental_contribution(frequency="all_time")

        shadow_named_node(funnel_identity_fitted_mmm, LINEAR_PREDICTOR)
        shadowed = incr.compute_incremental_contribution(frequency="all_time")

        xr.testing.assert_identical(shadowed, unshadowed)

    def test_a_frozen_predictor_says_the_check_was_skipped(
        self, funnel_log_link_fitted_mmm, monkeypatch
    ):
        """An unrecoverable predictor is announced, not passed over in silence.

        Freezing ``mu`` at its posterior value leaves it unable to respond to
        the probe, so there is nothing to check the accounted nodes against.
        The increment is still computed, but a model carrying ``mu_effects`` is
        exactly the case the completeness check exists for, and losing it
        without a word is how a missing mediated path would go unnoticed.
        """
        monkeypatch.setattr(
            type(funnel_log_link_fitted_mmm),
            "frozen_deterministics",
            property(lambda self: [LINEAR_PREDICTOR]),
        )
        incr = funnel_log_link_fitted_mmm.incrementality

        with pytest.warns(UserWarning, match="completeness of the increment"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_a_global_effect_selects_full_axis_evaluation(
        self, global_normalization_fitted_mmm
    ):
        """An effect reading the whole series is evaluated on the whole series.

        ``spend / spend.mean("date")`` has no bounded reach to widen a window
        by: perturbing one date moves *every* date, including earlier ones,
        because the denominator is a reduction over the axis.  Evaluating it on
        a window would silently compute a different function -- the mean of the
        window rather than of the series -- so the probe has to notice and
        switch to the full axis.

        A monthly frequency is what gives the test teeth: at ``all_time`` the
        window is already the whole axis and the distinction cannot fail.

        The oracle sums each period's difference to the axis end.  A perturbation
        that moves every date has no tail length to stop at, so a sum ending
        ``l_max`` past the period would leave out moves the effect demonstrably
        makes: the correction is to the oracle, whose old window was the model's
        ``l_max`` for want of anything better, and not to the assertion.
        """
        mmm = global_normalization_fitted_mmm

        assert measure_reach(mmm)["global_effect_contribution"].requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", full_axis=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_global_effect_is_exactly_zero_at_unit_factor(
        self, global_normalization_fitted_mmm
    ):
        """Not perturbing spend produces no increment, to the last bit.

        Under full-axis evaluation the counterfactual array at ``alpha = 1.0``
        is the baseline array, so the two evaluations are the same computation
        on the same inputs and the difference is exactly zero -- no tolerance
        needed.  A windowing bug would show up here as a small non-zero number,
        which is the shape a truncation error takes.
        """
        result = global_normalization_fitted_mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", counterfactual_spend_factor=1.0
        )

        np.testing.assert_array_equal(result.values, np.zeros_like(result.values))

    def test_under_declared_carryover_is_refused(
        self, funnel_under_declared_fitted_mmm
    ):
        """Declaring less reach than the effect has raises, with both numbers.

        This is the quiet failure the measurement exists for: the window would
        be sized for the direct path, the mediated tail would fall outside it,
        and the increment would come back low with nothing to indicate anything
        had been cut.
        """
        incr = funnel_under_declared_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="additional_carryover_lags=0"):
            incr.compute_incremental_contribution(frequency="all_time")

    def test_measured_reach_is_covered_by_the_declaration(
        self, funnel_log_link_fitted_mmm
    ):
        """The fixture declares at least what the probe measures.

        The oracle these tests compare against builds its window from the
        declaration, so a measurement exceeding it would make the module and the
        oracle disagree about the window rather than about the algebra.
        """
        mmm = funnel_log_link_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)
        measured = measure_reach(mmm)["funnel_effect_contribution"]

        assert not measured.requires_full_axis
        # Two chained adstocks of l_max each reach 2 * (l_max - 1) lags, of
        # which the model's own window already covers l_max.
        assert measured.additional_carryover_lags == mmm.adstock.l_max - 2
        assert measured.additional_carryover_lags <= effects[0].declared_carryover_lags

    def test_effective_l_max_widens_the_window(self, funnel_log_link_fitted_mmm):
        """A mediated path that chains a second adstock lengthens the window."""
        mmm = funnel_log_link_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)

        assert len(effects) == 1
        assert effects[0].contribution_var == "funnel_effect_contribution"
        extra = mmm.mu_effects[0].demand_transform.adstock.l_max
        assert effective_l_max(mmm) == mmm.adstock.l_max + extra

    def test_the_window_length_is_a_known_number(self, funnel_log_link_fitted_mmm):
        """The window the oracle sums over, written down rather than derived.

        Every other mediated test takes its window from ``effective_l_max``, which
        reads it back off the module.  Narrow the module's own calculation and both
        sides narrow together, so a dozen oracle comparisons keep passing while the
        mediated tail is quietly cut off.  One literal is what breaks that tie.
        """
        mmm = funnel_log_link_fitted_mmm

        assert mmm.adstock.l_max == 3
        assert mmm.mu_effects[0].demand_transform.adstock.l_max == 3
        assert effective_l_max(mmm) == 6

    def test_a_declared_full_axis_mode_is_honoured(self, funnel_full_axis_fitted_mmm):
        """``evaluation_mode="full"`` overrides a measurement that says otherwise.

        The effect's reach is bounded and the probe says so, so ``"auto"`` would
        give it a window.  An author may still know of a dependence on the whole
        series that one perturbation cannot reveal, and honouring the declaration
        costs compute rather than correctness -- which the oracle then confirms.
        """
        mmm = funnel_full_axis_fitted_mmm

        reach = measure_spend_reach(mmm)
        assert not reach.measured["funnel_effect_contribution"].requires_full_axis
        assert reach.requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=effective_l_max(mmm)
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_an_unbounded_mediated_tail_is_summed_to_the_axis_end(
        self, long_tail_funnel_fitted_mmm
    ):
        """A tail the axis cannot bound is summed whole, not cut back to ``l_max``.

        The mediator's second adstock is long enough that a perturbation early in
        the series still moves the very last fitted date, so the probe cannot put
        a number on the tail and selects full-axis evaluation.  Full-axis mode
        widens the *window*, and the danger is that it stops there: the dates
        entering the *sum* used to be bounded by ``end + effective_l_max``, which
        for an effect declaring nothing is the model's own ``l_max``.  The tail
        beyond that was computed correctly and then dropped, so the increment came
        back low with nothing to indicate anything had been cut, which is exactly
        the failure the measurement exists to prevent.

        The oracle sums every date from the period's start onwards, which is what
        a reach that could not be bounded leaves as the only honest window.
        """
        mmm = long_tail_funnel_fitted_mmm

        reach = measure_spend_reach(mmm)
        # Guards the premise: the tail is unbounded, and nothing was declared.
        assert reach.measured["funnel_effect_contribution"].requires_full_axis
        assert reach.requires_full_axis

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", full_axis=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_declaring_a_window_for_a_date_reduction_is_refused(
        self, windowed_global_normalization_fitted_mmm
    ):
        """``evaluation_mode="window"`` against a measured full-axis need raises.

        The mirror image of an under-declared carryover: the declaration is
        falsifiable, the probe falsifies it, and honouring it would evaluate the
        mean of the window in place of the mean of the series.
        """
        incr = windowed_global_normalization_fitted_mmm.incrementality

        with pytest.raises(ValueError, match="evaluation_mode='window'"):
            incr.compute_incremental_contribution(frequency="monthly")

    def test_a_dark_start_still_measures_the_mediated_reach(
        self, dark_start_funnel_fitted_mmm
    ):
        """A flighted campaign does not disable the probe.

        The end-to-end form of :class:`TestSpendProbe`'s blocker: with no spend
        before the tenth date, a probe placed a quarter of the way along the axis
        perturbs an all-zero row, measures nothing, and sizes the window from the
        model's own adstock alone.  The mediated tail then falls outside it and the
        increment comes back low with nothing to indicate anything was cut, so the
        oracle -- which sums over the *right* window -- is what catches it.
        """
        mmm = dark_start_funnel_fitted_mmm
        spend = mmm.data.get_channel_data().values
        assert not spend[len(spend) // 4].any()  # guards the premise

        assert effective_l_max(mmm) == 6
        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=6
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_mediator_reading_a_dark_channel_is_probed_on_its_own_dates(
        self, dark_probe_funnel_fitted_mmm, partial_channel_funnel_fitted_mmm
    ):
        """A mediated channel dark at the probed date still gets its tail.

        An A/B on one graph: the mediator reads ``channel_1`` alone and declares
        nothing, so the window has only the measurement to go on.  In the control
        every date carries spend on both channels; in the treatment the channels'
        spend supports are disjoint, and a probe placed by total spend lands
        where ``channel_1`` is dark -- the mediator then came back bit-identical,
        its measured reach collapsed to nothing, and the window was sized from
        the model's own adstock alone, silently understating the increment.  The
        two arms have to agree: probing per channel when no date covers them all
        is what makes them.
        """
        control = partial_channel_funnel_fitted_mmm
        treatment = dark_probe_funnel_fitted_mmm

        # Guards the premise: no date moves both channels, and the head of the
        # axis -- where a single probe would land -- is dark on the mediated one.
        spend = treatment.data.get_channel_data().values
        assert not (spend[:, 0] * spend[:, 1]).any()
        assert not spend[: len(spend) // 8, 0].any()

        reach_control = measure_spend_reach(control)
        reach_treatment = measure_spend_reach(treatment)
        mediator = "funnel_effect_contribution"

        assert reach_control.measured[mediator] != TemporalReach.none()
        assert reach_treatment.measured[mediator] == reach_control.measured[mediator]
        assert reach_treatment.effective_l_max == reach_control.effective_l_max
        assert not reach_treatment.requires_full_axis

        result = treatment.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            treatment, frequency="all_time", l_max=reach_treatment.effective_l_max
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_evaluator_discovers_the_effect_s_own_data(
        self, funnel_log_link_fitted_mmm
    ):
        """Date-indexed inputs an effect reads are found in the graph, not declared.

        ``lf_budget`` has to be cut to the same window as spend or the graph is
        handed inputs of two different lengths.  Discovery is by traversal so an
        effect cannot forget to mention one; ``channel_data`` and ``time_index``
        are handled separately and must not be double-counted.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        effects = resolve_channel_dependent_effects(incr.model)

        evaluator = CounterfactualEvaluator(
            pymc_model=mmm.model,
            posterior=incr.idata.posterior.dataset,
            response_vars=["channel_contribution", effects[0].contribution_var],
            frozen_deterministics=mmm.frozen_deterministics,
            dates=incr.data.dates,
        )

        assert evaluator.windowed_data_vars == ("lf_budget",)
        assert evaluator.non_date_dims["channel_contribution"] == ("channel",)
        assert evaluator.non_date_dims["funnel_effect_contribution"] == ()

    def test_cutting_an_input_matches_the_spend_window(self, incrementality_lite):
        """An auxiliary input is cut position for position like spend is."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        periods = incr._create_period_groups(dates[0], dates[-1], "original")
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )
        values = np.arange(len(dates), dtype="float64") + 1.0

        cut = windows.cut(values, dtype="float64")

        assert cut.shape == (len(periods), windows.max_window)
        # Fitted values start at position zero, in order.
        window = windows.windows[0]
        np.testing.assert_allclose(cut[0, : window.n_actual], values[window.in_window])
        # Anything past the window's own length is padding, and is zero.
        assert (cut[0, window.n_actual :] == 0).all()

    @staticmethod
    def _scenarios(incrementality_lite, *, channel_axis, estimand, frequency):
        """Build scenarios directly, bypassing the compiled evaluation."""
        incr, l_max = incrementality_lite
        dates = incr.data.dates
        freq_offset = pd.tseries.frequencies.to_offset(pd.infer_freq(dates))
        baseline_array = incr.data.get_channel_spend().values
        periods = incr._create_period_groups(dates[0], dates[-1], frequency)
        windows = EvaluationWindows.build(
            periods=periods, dates=dates, l_max=l_max, freq_offset=freq_offset
        )
        return periods, windows.build_scenarios(
            baseline_array=baseline_array,
            counterfactual_spend_factor=0.0,
            dtype="float64",
            channel_axis=channel_axis,
            n_channels=baseline_array.shape[-1],
            estimand=estimand,
        )

    def test_per_channel_scenarios_perturb_one_channel_each(self, incrementality_lite):
        """In per-channel mode each scenario zeroes exactly one channel."""
        n_channels = incrementality_lite[0].data.get_channel_spend().shape[-1]
        _, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=0,
            estimand="per_channel",
            frequency="all_time",
        )

        assert scenarios.spend.shape[0] == n_channels
        for channel in range(n_channels):
            spend = scenarios.spend[scenarios.rows[(0, channel)]]
            assert (spend[:, channel] == 0).all()
            others = [c for c in range(n_channels) if c != channel]
            assert (spend[:, others] != 0).any()

    @pytest.mark.parametrize("frequency", ["all_time", "monthly"])
    @pytest.mark.parametrize(
        ("channel_axis", "estimand", "per_period"),
        [
            (None, "per_channel", 1),
            (None, "joint", 1),
            (0, "per_channel", 2),
            (0, "joint", 1),
        ],
    )
    def test_only_the_scenarios_that_are_read_are_built(
        self, incrementality_lite, frequency, channel_axis, estimand, per_period
    ):
        """Scenario counts are pinned, per estimand and per mode.

        Everything downstream is proportional to this count -- the perturbed
        spend arrays, the compiled evaluation, the memory it holds -- so a
        mediated model asked for the joint number must not build the
        per-channel rows it will never read.  Separable models need one
        all-channels row either way, since each channel's column can be read
        straight off it.
        """
        periods, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=channel_axis,
            estimand=estimand,
            frequency=frequency,
        )

        assert scenarios.spend.shape[0] == per_period * len(periods)
        # And whatever the estimand asks to read is addressable.
        keys = (
            range(2)
            if estimand == "per_channel" and channel_axis is not None
            else [None]
        )
        for period_idx in range(len(periods)):
            for key in keys:
                assert (period_idx, key) in scenarios.rows

    def test_the_joint_scenario_zeroes_every_channel(self, incrementality_lite):
        """The all-channels perturbation is exactly that."""
        _, scenarios = self._scenarios(
            incrementality_lite,
            channel_axis=0,
            estimand="joint",
            frequency="all_time",
        )

        assert (scenarios.spend[scenarios.rows[(0, None)]] == 0).all()


class TestChannelMixingMediaTransforms:
    r"""Increments when the media transform itself is not separable across channels.

    Both readout sites in the module rest on the same unverified assumption: that
    :math:`v_{t,c}` depends on channel *c*'s spend alone.  A saturation of the
    shape :math:`x_c / (1 + \sum_{c'} x_{c'})` is expressible -- ``forward_pass``
    hands the saturation the whole ``(date, channel)`` tensor -- and breaks it in
    both places at once.  Without an effect, the module perturbs every channel
    together and reads column *m* as channel *m*'s unilateral counterfactual; with
    one, it perturbs channel *m* alone but then discards the movement its
    perturbation caused in every other column.  Neither failure is visible to the
    existing guards: the reach probe collapses the channel dimension, and the
    completeness identity sums over channels, so it still closes.
    """

    def test_a_mixing_transform_matches_the_unilateral_oracle(
        self, mixing_identity_fitted_mmm
    ):
        """The separable branch: per-channel increments are truly unilateral.

        The oracle zeroes one channel at a time and sums the *whole* change in
        ``channel_contribution``, which is what the increment for channel *m*
        means.  On a single all-channels perturbation, column *m* answers a
        different question -- what channel *m* contributed when every channel was
        dark -- and the two numbers are not close.
        """
        mmm = mixing_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, l_max=effective_l_max(mmm), sum_channels=True
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_the_mixing_is_material(self, mixing_identity_fitted_mmm):
        """The two readouts differ by far more than rounding.

        Without this, a regression that quietly went back to reading the joint
        row's column *m* could still satisfy a loose tolerance somewhere.  The
        column readout attributes the whole shared denominator to every channel,
        so it overstates each one.
        """
        mmm = mixing_identity_fitted_mmm

        unilateral = mediated_identity_oracle(
            mmm, l_max=effective_l_max(mmm), sum_channels=True
        )
        joint_column = mediated_identity_oracle(mmm, l_max=effective_l_max(mmm))

        assert float(unilateral.mean(("chain", "draw")).sum()) > 0
        assert float(joint_column.mean(("chain", "draw")).sum()) > 1.2 * float(
            unilateral.mean(("chain", "draw")).sum()
        )

    def test_a_mediated_mixing_transform_matches_the_unilateral_oracle(
        self, mixing_funnel_identity_fitted_mmm
    ):
        """The mediated branch: the dedicated per-channel row is read whole.

        The funnel effect already forces one counterfactual per channel, so the
        perturbation is right; what the pre-fix readout does is take channel
        *m*'s column out of it and drop the movement the same perturbation caused
        in the other columns.  That movement is exactly zero for a separable
        transform, which is why this needs a mixing one to have anything to fail
        on.
        """
        mmm = mixing_funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm,
            "funnel_effect_contribution",
            l_max=effective_l_max(mmm),
            sum_channels=True,
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_mixing_is_detected_and_separability_is_not_assumed(
        self, mixing_identity_fitted_mmm, simple_fitted_mmm
    ):
        """The probe measures the assumption rather than the module taking it.

        The detection is what routes a mixing model onto per-channel scenarios in
        the first place, and it has to stay quiet for a separable model or every
        plain MMM pays a factor of ``n_channels`` for nothing.
        """
        assert measures_channel_mixing(mixing_identity_fitted_mmm)
        assert not measures_channel_mixing(simple_fitted_mmm)

    def test_the_joint_estimand_is_unaffected_by_mixing(
        self, mixing_identity_fitted_mmm
    ):
        """Perturbing every channel at once needs no per-channel column at all.

        The joint number sums the contribution delta over channels either way, so
        mixing changes nothing about how it is read -- and it must not start
        paying for per-channel scenarios it would never look at.
        """
        mmm = mixing_identity_fitted_mmm

        result = mmm.incrementality.compute_joint_incremental_contribution(
            frequency="all_time"
        )
        expected = identity_joint_oracle(mmm, l_max=effective_l_max(mmm))

        assert "channel" not in result.dims
        xr.testing.assert_allclose(result, expected, rtol=1e-6)


class TestMediatedEdgeCases:
    """Mediation crossed with the settings that change how a window is built.

    Every test in :class:`TestMediatedMuEffects` uses the same funnel fixture at
    its default settings, so the mediated path and the ordinary machinery are
    only ever exercised in one combination.  These are the combinations where
    the two interact: the window's length, its position on the date axis, the
    layout of the array being perturbed, and how many effects have to be
    collected.
    """

    def test_the_window_comes_from_the_mediator_when_the_model_carries_nothing(
        self, funnel_instantaneous_adstock_fitted_mmm
    ):
        """With an instantaneous adstock, the mediated path sets the window alone.

        Every other mediated test has the model's own adstock to fall back on,
        so a bug that widened the window by the model's ``l_max`` instead of the
        mediator's would still land inside the right ballpark.  Here the model's
        adstock reaches lag zero only and the mediator has to supply the rest.
        """
        mmm = funnel_instantaneous_adstock_fitted_mmm

        assert mmm.adstock.l_max == 1
        l_max = effective_l_max(mmm)
        assert l_max > mmm.adstock.l_max

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=l_max
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_carryover_can_be_excluded_under_mediation(
        self, funnel_log_link_fitted_mmm
    ):
        """``include_carryover=False`` still evaluates on the widened window.

        The two lengths do different jobs and must not be conflated: the window
        is sized for the longest path spend can take, so the graph sees the
        right inputs, while the *evaluation mask* is what ``include_carryover``
        narrows to the period itself.  Collapsing the window along with the mask
        would change the numbers inside the period too.
        """
        mmm = funnel_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", include_carryover=False
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency="monthly",
            include_carryover=False,
            l_max=effective_l_max(mmm),
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)
        # And excluding the tail really does leave something out.
        with_carryover = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        assert float(result.sum()) < float(with_carryover.sum())

    def test_a_time_varying_multiplier_survives_the_widened_window(
        self, funnel_time_varying_media_fitted_mmm
    ):
        """Mediation and ``time_index`` are consistent about where a window sits.

        The HSGP multiplier evaluates its basis at the window's absolute
        positions on the date axis, and mediation is what makes that window
        wider than the model's own adstock implies.  Get the positions from the
        un-widened window and the multiplier is read at the wrong dates.
        """
        mmm = funnel_time_varying_media_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="monthly", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_two_mediators_are_both_collected_and_the_longer_sets_the_window(
        self, two_mediators_fitted_mmm
    ):
        """Two effects of different reach: both included, the wider one governs.

        Taking the first effect's reach, or averaging the two, would truncate
        the slower mediator's tail; summing only one contribution would drop a
        real path.  A single-effect fixture cannot tell any of these apart.
        """
        mmm = two_mediators_fitted_mmm
        effects = resolve_channel_dependent_effects(mmm)

        assert {effect.contribution_var for effect in effects} == {
            "funnel_effect_contribution",
            "slow_effect_contribution",
        }
        declared = [effect.declared_carryover_lags for effect in effects]
        assert effective_l_max(mmm) == mmm.adstock.l_max + max(declared)

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_panel_model_perturbs_the_channel_axis_not_the_first_one(
        self, panel_mediated_fitted_mmm
    ):
        """Mediated panel models index ``channel`` where it actually is.

        ``channel_data`` is ``(date, country, channel)`` here, so the
        per-channel scenarios have to perturb the last axis.  Perturbing axis
        zero of the non-date axes would silently zero a *country* instead, and
        with two of each the shapes would agree throughout.

        The effect's contribution also drops the panel dimension, which the
        increment has to broadcast back rather than refuse.
        """
        mmm = panel_mediated_fitted_mmm
        incr = mmm.incrementality

        (effect,) = resolve_channel_dependent_effects(incr.model)
        assert effect.contribution_var == "global_effect_contribution"

        result = incr.compute_incremental_contribution(frequency="all_time")
        expected = mediated_identity_oracle(mmm, effect.contribution_var)

        assert set(result.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_a_panel_log_link_model_with_a_mediator_matches_the_oracle(
        self, panel_mediated_log_link_fitted_mmm
    ):
        """Panel layout, log link and mediation combine without shortcuts.

        ``channel_data`` is ``(date, country, channel)``, the effect's
        contribution drops the panel dimension, and the log-link reducer weights
        the perturbation with a ``(date, country)`` baseline response.  The
        identity-link panel test and the non-mediated log-link panel test each
        pass with one of those axes confused in a way the other cancels; the
        combination is what pins all three down at once.
        """
        mmm = panel_mediated_log_link_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = compute_log_link_ground_truth_by_period(
            mmm, frequency="all_time", l_max=effective_l_max(mmm)
        )

        assert set(result.dims) == {"chain", "draw", "channel", "country"}
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_subsampling_the_posterior_keeps_the_mediated_path(
        self, funnel_log_link_fitted_mmm
    ):
        """``num_samples`` selects draws for every evaluated node alike.

        The mediated increment reads several nodes out of one compiled
        evaluation, so a subsample that applied to ``channel_contribution`` but
        not to the effect would misalign the two and produce a difference of
        unrelated draws -- a wrong number, not an error.
        """
        incr = funnel_log_link_fitted_mmm.incrementality

        result = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=20260804
        )

        assert result.sizes["draw"] * result.sizes["chain"] == 10
        # And it is still the mediated number, not the direct one: rerunning on
        # the same subsample is deterministic, so the two agree exactly.
        again = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=20260804
        )
        xr.testing.assert_allclose(result, again, rtol=0)

    @pytest.mark.parametrize("counterfactual_spend_factor", [0.0, 0.5, 1.0, 1.01])
    @pytest.mark.parametrize("estimand", ["per_channel", "joint"])
    def test_every_factor_and_estimand_matches_the_oracle(
        self, funnel_log_link_fitted_mmm, counterfactual_spend_factor, estimand
    ):
        """The whole factor grid, on both estimands, under mediation.

        ``0.0`` is the leave-one-out case, ``0.5`` a halving, ``1.01`` the
        marginal perturbation, and ``1.0`` no intervention at all -- which must
        come back as exactly zero rather than as accumulated float noise, since
        the counterfactual array is then the baseline array.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        compute = (
            incr.compute_incremental_contribution
            if estimand == "per_channel"
            else incr.compute_joint_incremental_contribution
        )

        result = compute(
            frequency="all_time",
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

        if counterfactual_spend_factor == 1.0:
            np.testing.assert_array_equal(result.values, np.zeros_like(result.values))
            return

        expected = compute_log_link_ground_truth_by_period(
            mmm,
            frequency="all_time",
            counterfactual_spend_factor=counterfactual_spend_factor,
            l_max=effective_l_max(mmm),
            joint=estimand == "joint",
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_the_gap_between_the_estimands_has_no_fixed_direction(
        self, negative_effect_fitted_mmm
    ):
        """Summed per-channel increments can fall *below* the joint one.

        With strictly positive contributions the per-channel numbers overcount,
        because interaction mass is claimed by every channel that touches it --
        which is the case the module docstring used to state as though it were
        general.  A mediated term that subtracts from the response reverses the
        interaction, and the sum lands under the joint number instead.  The
        estimands differ by an interaction, not by a bias with a known sign.
        """
        incr = negative_effect_fitted_mmm.incrementality

        per_channel = incr.compute_incremental_contribution(frequency="all_time")
        joint = incr.compute_joint_incremental_contribution(frequency="all_time")

        summed = float(per_channel.sum("channel").mean(("chain", "draw")))
        joint_total = float(joint.mean(("chain", "draw")))

        assert summed < joint_total


class TestPostFitMutationGuard:
    """A same-length in-place mutation of an auxiliary input after fitting is refused.

    ``MMM.sample_posterior_predictive(..., clone_model=False)`` and any direct
    ``pm.set_data`` call mutate a fitted model's shared variables in place.
    ``lf_budget`` -- the funnel mediator's exogenous input -- is exactly such
    a variable: it never reaches ``fit_data``, so
    :class:`~pymc_marketing.mmm.counterfactual.CounterfactualEvaluator` reads
    it off the live model rather than off a frame it could re-check the shape
    of.  A mutation that keeps its length unchanged used to pass through
    unnoticed and silently mix the fitted spend and posterior with the
    mutated budget; it is now compared against ``idata.constant_data`` and
    refused.
    """

    @pytest.fixture
    def mutated_lf_budget(self, funnel_identity_fitted_mmm):
        """Mutate ``lf_budget`` in place on the fixture, then restore it.

        ``funnel_identity_fitted_mmm`` is module-scoped and reused by many
        other tests in this file, so the mutation must not outlive this one
        test regardless of whether it passes or fails.
        """
        model = funnel_identity_fitted_mmm.model
        original = model["lf_budget"].get_value(borrow=False).copy()
        with model:
            pm.set_data({"lf_budget": original + 5.0})
        try:
            yield funnel_identity_fitted_mmm
        finally:
            with model:
                pm.set_data({"lf_budget": original})

    def test_a_mutated_mediator_input_is_refused(self, mutated_lf_budget):
        """The mutation is caught and named, not silently evaluated.

        On the code this guards against, the call below succeeds and returns
        an increment computed from the mutated budget instead of the fitted
        one, with nothing to say so.
        """
        with pytest.raises(ValueError, match=r"'lf_budget'.*changed since"):
            mutated_lf_budget.incrementality.compute_incremental_contribution(
                frequency="all_time"
            )

    def test_an_unmutated_model_still_constructs_and_computes(
        self, funnel_identity_fitted_mmm
    ):
        """The same fixture, left alone, computes exactly as it did before the guard."""
        mmm = funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, "funnel_effect_contribution", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)


class TestIncrementalitySpecValidation:
    """What the extension point accepts, and what it refuses.

    ``IncrementalitySpec`` is the only thing a third-party effect has to write
    to take part in incrementality, and its ``additional_carryover_lags`` sizes
    an evaluation window.  Accepting ``True`` or ``1.5`` there would produce a
    window of a nonsensical length rather than a message saying so.
    """

    @pytest.mark.parametrize("bad", [-1])
    def test_a_negative_window_is_refused(self, bad):
        """A negative carryover length is a mistake, not a shorter window."""
        with pytest.raises(ValidationError, match="additional_carryover_lags"):
            IncrementalitySpec(additional_carryover_lags=bad)

    @pytest.mark.parametrize("bad", [1.5, 2.0, True, "3"])
    def test_a_non_integer_window_is_refused(self, bad):
        """Only integers size a window; a float or a bool is a typo."""
        with pytest.raises(ValidationError, match="additional_carryover_lags"):
            IncrementalitySpec(additional_carryover_lags=bad)

    @pytest.mark.parametrize("good", [0, 7, np.int64(4)])
    def test_an_integer_window_is_accepted(self, good):
        """Zero is meaningful, and a NumPy integer is still an integer.

        ``0`` says "this effect adds no carryover of its own", which the
        reconciliation then checks against the probe.  NumPy integers arrive
        wherever a caller writes ``spec.l_max`` of something array-shaped.
        """
        spec = IncrementalitySpec(additional_carryover_lags=good)

        assert spec.additional_carryover_lags == int(good)

    def test_the_default_leaves_everything_to_be_measured(self):
        """An empty spec opts in and declares nothing."""
        spec = IncrementalitySpec()

        assert spec.additional_carryover_lags is None
        assert spec.evaluation_mode == "auto"

    def test_an_unknown_field_is_refused(self):
        """A misspelled field is a silent no-op unless the model forbids it."""
        with pytest.raises(ValidationError, match="carryover_lags"):
            IncrementalitySpec(carryover_lags=3)

    @pytest.mark.parametrize("bad", ["windowed", "partial", ""])
    def test_an_unknown_evaluation_mode_is_refused(self, bad):
        """The mode is a closed set; anything else would be read as ``auto``."""
        with pytest.raises(ValidationError, match="evaluation_mode"):
            IncrementalitySpec(evaluation_mode=bad)

    def test_the_spec_is_immutable(self):
        """An effect's declaration cannot be edited after it is read."""
        spec = IncrementalitySpec(additional_carryover_lags=2)

        with pytest.raises(ValidationError):
            spec.additional_carryover_lags = 5


# ============================================================================
# End-to-end ROAS recovery (slow): the three mmm_multiplicative variants
# ============================================================================
#
# Every other test in this file compares the module against an oracle evaluated
# on the *same* posterior, so a systematic problem upstream of the module -- the
# wrong estimand, the wrong scale, a link misread at fit time -- would cancel
# out of all of them.  The recovery tests close that loop: data is simulated
# from the ``mmm_example`` notebook's data-generating process (library
# ``geometric_adstock`` and ``logistic_saturation``, additive response), the
# **true** ROAS is computed from the DGP itself -- a counterfactual difference
# of the noise-free response, the ``mmm_roas`` notebook's construction -- and
# the three model variants the ``mmm_multiplicative`` notebook fits -- linear
# (identity link), log, and log-log -- are each fit with real MCMC and asked to
# recover it through ``mmm.incrementality.contribution_over_spend``.
#
# The data is additive, so the linear model is well-specified; the log and
# log-log models are misspecified in the way real models always are, and only
# have to land close.  Slow by construction (three NUTS fits), hence the
# marker; run with ``pytest --run-slow``.

SEED = sum(map(ord, "incrementality_recovery"))
N_DATES = 120
L_MAX = 8
ADSTOCK_ALPHA = {"x1": 0.4, "x2": 0.2}
SATURATION_LAM = {"x1": 4.0, "x2": 3.0}
BETA = {"x1": 3.0, "x2": 2.0}
INTERCEPT = 2.0
NOISE_SIGMA = 0.25
CHANNELS = ["x1", "x2"]

FIT_KWARGS = {
    "draws": 300,
    "tune": 300,
    "chains": 2,
    "cores": 2,
    "target_accept": 0.9,
    "random_seed": SEED,
    "progressbar": False,
}


@pytest.fixture(scope="module")
def recovery_data():
    """The ``mmm_example`` DGP, with its DGP-derived true ROAS.

    Spend patterns, transformations and coefficients follow the notebook: two
    channels (one always-on with spikes, one flighted), the library's
    ``geometric_adstock`` and ``logistic_saturation``, and an additive target.
    Trend, seasonality and events are omitted so the three fitted variants need
    no control columns.

    The true ROAS is the ``mmm_roas`` notebook's construction: the summed
    difference between the noise-free response with actual spend and with
    channel *m*'s spend zeroed over the whole range, divided by the channel's
    spend.  The DGP is additive and both transformations map zero spend to
    zero, so that difference is exactly channel *m*'s own media term.
    """
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2022-01-03", periods=N_DATES, freq="W-MON")

    x1 = rng.uniform(size=N_DATES)
    x1 = np.where(x1 > 0.9, x1, x1 / 2)
    x2 = rng.uniform(size=N_DATES)
    x2 = np.where(x2 > 0.8, x2, 0.0)
    spend = {"x1": x1, "x2": x2}

    media = {}
    for channel, values in spend.items():
        adstocked = geometric_adstock(
            x=xr.DataArray(values, dims=("date",)),
            alpha=ADSTOCK_ALPHA[channel],
            l_max=L_MAX,
            normalize=True,
            dim="date",
        )
        saturated = logistic_saturation(x=adstocked, lam=SATURATION_LAM[channel])
        media[channel] = BETA[channel] * np.asarray(saturated.eval())

    mu = INTERCEPT + media["x1"] + media["x2"]
    y = mu + rng.normal(0.0, NOISE_SIGMA, size=N_DATES)

    true_roas = {
        channel: float(media[channel].sum() / spend[channel].sum())
        for channel in CHANNELS
    }

    X = pd.DataFrame({"date": dates, "x1": x1, "x2": x2})
    return {"X": X, "y": pd.Series(y, name="y"), "true_roas": true_roas}


def _fit(recovery_data, saturation, link):
    """Fit one ``mmm_multiplicative`` variant on the shared data."""
    mmm = MMM(
        date_column="date",
        channel_columns=CHANNELS,
        adstock=GeometricAdstock(l_max=L_MAX),
        saturation=saturation,
        link=link,
    )
    with warnings.catch_warnings():
        # link="log" is flagged experimental and LogSaturation overrides the
        # channel scaling; both are the point of the fixture.
        warnings.simplefilter("ignore", UserWarning)
        mmm.fit(recovery_data["X"], recovery_data["y"], **FIT_KWARGS)
    return mmm


@pytest.fixture(scope="module")
def linear_recovery_mmm(recovery_data):
    """The notebook's additive variant: identity link, logistic saturation."""
    return _fit(recovery_data, LogisticSaturation(), "identity")


@pytest.fixture(scope="module")
def log_recovery_mmm(recovery_data):
    """The notebook's multiplicative variant: log link, logistic saturation."""
    return _fit(recovery_data, LogisticSaturation(), "log")


@pytest.fixture(scope="module")
def loglog_recovery_mmm(recovery_data):
    """The notebook's log-log variant: log link, ``LogSaturation`` on raw spend."""
    return _fit(recovery_data, LogSaturation(), "log")


def _posterior_roas(mmm):
    """All-time ROAS samples per channel, flattened over (chain, draw)."""
    roas = mmm.incrementality.contribution_over_spend(frequency="all_time")
    return roas.stack(sample=("chain", "draw"))


@pytest.mark.slow
class TestRoasRecovery:
    """The three notebook variants recover the DGP's ROAS, and agree."""

    # The misspecified models absorb the DGP's additive structure into their
    # own multiplicative form, so bias rather than posterior width dominates;
    # their bound is on accuracy, not coverage.
    MISSPECIFIED_RTOL = 0.35
    WELL_SPECIFIED_RTOL = 0.15

    @pytest.mark.parametrize(
        "model_fixture, rtol",
        [
            ("linear_recovery_mmm", WELL_SPECIFIED_RTOL),
            ("log_recovery_mmm", MISSPECIFIED_RTOL),
            ("loglog_recovery_mmm", MISSPECIFIED_RTOL),
        ],
    )
    def test_posterior_median_roas_is_close_to_the_truth(
        self, request, recovery_data, model_fixture, rtol
    ):
        """Each variant's posterior-median ROAS lands within tolerance per channel."""
        mmm = request.getfixturevalue(model_fixture)
        roas = _posterior_roas(mmm).median("sample")

        for channel, truth in recovery_data["true_roas"].items():
            estimate = float(roas.sel(channel=channel))
            assert abs(estimate - truth) < rtol * truth, (
                f"{model_fixture}: channel {channel} ROAS {estimate:.4f} vs "
                f"true {truth:.4f}"
            )

    def test_the_well_specified_model_covers_the_truth(
        self, recovery_data, linear_recovery_mmm
    ):
        """The linear model has the DGP's form, so its posterior has to reach the truth.

        The 99% interval rather than the conventional 94%, with a small relative
        slack: the model is well-specified in functional form, but the default
        priors shrink the spiky channel's coefficient slightly, and with a tight
        posterior that bias parks the truth at the interval's edge.  What the
        test rules out is the truth sitting *clear* of the posterior -- the
        signature of a wrong estimand rather than of shrinkage.
        """
        samples = _posterior_roas(linear_recovery_mmm)
        slack = 0.02

        for channel, truth in recovery_data["true_roas"].items():
            channel_samples = samples.sel(channel=channel)
            low = float(channel_samples.quantile(0.005))
            high = float(channel_samples.quantile(0.995))
            assert low * (1 - slack) < truth < high * (1 + slack), (
                f"channel {channel}: true ROAS {truth:.4f} outside [{low:.4f}, "
                f"{high:.4f}]"
            )

    def test_the_three_variants_agree_with_each_other(
        self, linear_recovery_mmm, log_recovery_mmm, loglog_recovery_mmm
    ):
        """The estimand is a property of the data, not of the link chosen.

        All three models see the same spend and the same response, so their
        ROAS estimates have to be close to *each other* as well as to the truth
        -- this is the claim the ``mmm_multiplicative`` notebook makes when it
        compares the variants' channel contributions.
        """
        medians = {
            name: _posterior_roas(mmm).median("sample")
            for name, mmm in {
                "linear": linear_recovery_mmm,
                "log": log_recovery_mmm,
                "loglog": loglog_recovery_mmm,
            }.items()
        }

        for channel in CHANNELS:
            estimates = np.array(
                [float(roas.sel(channel=channel)) for roas in medians.values()]
            )
            spread = estimates.max() / estimates.min() - 1.0
            assert spread < 0.35, f"channel {channel}: estimates {estimates}"

    def test_the_pre_fix_computation_would_not_recover_the_truth(
        self, recovery_data, log_recovery_mmm
    ):
        """The linear-predictor version this PR replaced fails this suite.

        Before the fix, incrementality summed ``channel_contribution``
        differences and multiplied by ``target_scale`` -- under a log link that
        is a log-space quantity wearing response-scale units.  The saturation
        maps zero spend to zero contribution, so the pre-fix all-time number is
        simply ``channel_contribution.sum("date") * target_scale``, and on this
        data it misses the truth by 60-70% per channel while the fixed
        estimator lands within 10%.  End-to-end negative control: an accidental
        revert cannot pass.

        Only the log variant serves as the control: for the log-log variant on
        this DGP the pre-fix number for the spiky channel happens to land
        within the model-misspecification range (~28%), so it could not
        discriminate a revert from an imperfect model.
        """
        mmm = log_recovery_mmm
        posterior = mmm.idata.posterior

        pre_fix = (
            posterior["channel_contribution"].sum("date") * mmm.data.get_target_scale()
        ).median(("chain", "draw"))
        spend = mmm.data.get_channel_spend().sum("date")
        pre_fix_roas = pre_fix / spend

        for channel, truth in recovery_data["true_roas"].items():
            estimate = float(pre_fix_roas.sel(channel=channel))
            assert abs(estimate - truth) > 0.5 * truth, (
                f"channel {channel}: pre-fix ROAS {estimate:.4f} is "
                f"unexpectedly close to the truth {truth:.4f}"
            )


class TestWarningFrameAttribution:
    """The full-axis fallback warning has to blame the caller, not spend_reach.

    A static ``stacklevel`` cannot be right from every public entry point at
    once: the call depth from ``SpendProbe.measure`` back to user code differs
    per entry point (``Incrementality.contribution_over_spend`` is one frame
    shallower than ``mmm.summary.roas(method="incremental")``, for instance).
    ``skip_file_prefixes`` fixes this by walking up until the first frame
    outside the package, regardless of depth.
    """

    @pytest.fixture
    def unmeasurable_spend_fitted_mmm(self, simple_mmm_data):
        """A model whose channels spend only on the first date.

        No interior date can be probed (see
        ``SpendProbe._select_probe_indices``), so ``measure`` cannot establish
        a window and falls back to full-axis evaluation, warning as it does.
        """
        from tests.mmm.conftest import mock_fit

        X = simple_mmm_data["X"].copy()
        channel_cols = ["channel_1", "channel_2", "channel_3"]
        X.loc[X.index[1:], channel_cols] = 0.0
        y = simple_mmm_data["y"]

        mmm = MMM(
            channel_columns=channel_cols,
            date_column="date",
            target_column="target",
            control_columns=None,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mock_fit(mmm, X, y, random_seed=42)
        return mmm

    def test_fallback_warning_filename_is_outside_the_package(
        self, unmeasurable_spend_fitted_mmm
    ):
        """The reported filename is this test file's, not spend_reach.py's.

        Regression for the stacklevel=3 bug: at this call depth (test ->
        ``contribution_over_spend`` -> ``compute_incremental_contribution`` ->
        ``_compute_increments`` -> ``SpendProbe.measure`` ->
        ``warnings.warn``) a static ``stacklevel=3`` lands inside
        incrementality.py, still inside the package, rather than at this test.
        """
        package_dir = str(Path(pymc_marketing.__file__).resolve().parent)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unmeasurable_spend_fitted_mmm.incrementality.contribution_over_spend(
                frequency="all_time"
            )

        fallback = [w for w in caught if "could not be measured" in str(w.message)]
        assert len(fallback) == 1
        assert not fallback[0].filename.startswith(package_dir), (
            f"warning attributed to {fallback[0].filename!r}, inside the "
            f"package directory {package_dir!r}"
        )


def _fit_custom_mmm(data, **kwargs):
    from tests.mmm.conftest import mock_fit

    mmm = MMM(
        channel_columns=["channel_1", "channel_2", "channel_3"],
        date_column="date",
        target_column="target",
        control_columns=None,
        saturation=LogisticSaturation(),
        **kwargs,
    )
    mock_fit(mmm, data["X"], data["y"], random_seed=42)
    return mmm


def _two_relabeled_chains(mmm):
    """Lay *mmm*'s posterior out as two chains under non-default labels.

    The second chain has its own ``saturation_beta`` and ``adstock_alpha``, so
    pairing a draw of one array with another draw of the other gives a
    different number.
    """
    posterior = mmm.idata.posterior.dataset.assign_coords(
        chain=[7], draw=mmm.idata.posterior.draw.values + 1000
    )
    chain2 = posterior.assign_coords(chain=[9])
    chain2["saturation_beta"] = chain2["saturation_beta"] * 0.5
    chain2["adstock_alpha"] = chain2["adstock_alpha"] * 0.7
    mmm.idata["posterior"] = xr.concat([posterior, chain2], dim="chain")
    return mmm


@pytest.fixture
def adstock_last_fitted_mmm(simple_mmm_data):
    """An ``adstock_first=False`` model, where saturation runs before carryover."""
    return _fit_custom_mmm(
        simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
    )


@pytest.fixture
def no_carryover_fitted_mmm(simple_mmm_data):
    """An ``l_max=1`` model: spend lands entirely in its own period."""
    return _fit_custom_mmm(simple_mmm_data, adstock=GeometricAdstock(l_max=1))


class TestSplitIncrementalContribution:
    """``split_incremental_contribution_over_time`` and its reduction.

    The reduction is ``split_incremental_contribution_current_future``; issue
    #2941, PR 1.
    """

    @staticmethod
    def _row_sums(matrix):
        """Sum each row and relabel it the way the incrementality API does."""
        summed = matrix.sum("realization_date")
        if "spend_date" in summed.dims:
            summed = summed.rename(spend_date="date")
        return summed.drop_vars(
            ["period_start", "spend_date"], errors="ignore"
        ).transpose(*matrix.dims[:2], ...)

    @staticmethod
    def _per_spend_date(split, name):
        """``split[name]`` relabelled onto ``date``, with only its own coords."""
        values = split[name]
        if "spend_date" in values.dims:
            values = values.rename(spend_date="date")
        return values.drop_vars(
            ["complete", "period_start", "spend_date"], errors="ignore"
        )

    @staticmethod
    def _any_nan_per_row(values):
        """Whether each spend date has a NaN anywhere in its cells."""
        return values.isnull().any([d for d in values.dims if d != "spend_date"])

    @staticmethod
    def _evaluation_forbidden(monkeypatch):
        """Make evaluating the periods fail, to show a check runs before it."""

        def evaluated(*args, **kwargs):
            raise AssertionError("the periods were evaluated")

        monkeypatch.setattr(CounterfactualEvaluator, "iter_counterfactual", evaluated)

    @pytest.mark.parametrize(
        "model_fixture, frequency, counterfactual_spend_factor",
        [
            ("simple_fitted_mmm", "original", 0.0),
            ("simple_fitted_mmm", "monthly", 0.0),
            ("simple_fitted_mmm", "all_time", 0.0),
            ("simple_fitted_mmm", "monthly", 1.01),
            ("panel_fitted_mmm", "monthly", 0.0),
            ("monthly_fitted_mmm", "original", 0.0),
            ("time_varying_media_fitted_mmm", "original", 0.0),
            ("time_varying_intercept_fitted_mmm", "monthly", 0.0),
            ("adstock_last_fitted_mmm", "original", 0.0),
            ("adstock_last_fitted_mmm", "monthly", 0.0),
            ("log_link_fitted_mmm", "monthly", 0.0),
            ("log_link_fitted_mmm", "all_time", 0.0),
            ("log_link_fitted_mmm", "original", 1.01),
            ("log_link_panel_fitted_mmm", "monthly", 0.0),
            ("funnel_log_link_fitted_mmm", "monthly", 0.0),
        ],
    )
    def test_rows_reconcile_with_incremental_contribution(
        self, request, model_fixture, frequency, counterfactual_spend_factor
    ):
        """Summing a row over realization dates gives today's incrementality."""
        mmm = request.getfixturevalue(model_fixture)
        incr = mmm.incrementality

        matrix = incr.split_incremental_contribution_over_time(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )
        expected = incr.compute_incremental_contribution(
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

        assert matrix.dims[:2] == ("chain", "draw")
        assert "realization_date" in matrix.dims
        assert ("spend_date" in matrix.dims) == (frequency != "all_time")
        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_adstock_last_matches_the_analytic_split(
        self, simple_mmm_data, adstock_last_fitted_mmm
    ):
        """Each row is the saturated spend spread over the adstock kernel.

        With saturation before carryover the response is separable by cohort,
        so the split has a closed form: spend on date ``s`` lands on ``s + l``
        as ``target_scale * beta * saturation(x_s / channel_scale) * w_l`` with
        ``w_l = alpha**l / sum_k alpha**k`` for ``l < l_max``, and nothing at
        ``l_max`` or beyond (up to floating-point noise from the difference of
        two forward passes).  This pins the entries to numbers computed outside
        the pipeline, not to the pipeline's own row sums.
        """
        mmm = adstock_last_fitted_mmm
        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original"
        )
        post = mmm.idata.posterior
        scalers = mmm.scalers
        l_max = mmm.adstock.l_max

        spend_dates = pd.DatetimeIndex(matrix.spend_date.values)
        realization = pd.DatetimeIndex(matrix.realization_date.values)
        assert realization[0] == spend_dates[0]
        n_spend, n_real = len(spend_dates), len(realization)
        lag = xr.DataArray(
            np.arange(n_real)[None, :] - np.arange(n_spend)[:, None],
            dims=("spend_date", "realization_date"),
        )

        x = xr.DataArray(
            simple_mmm_data["X"][["channel_1", "channel_2", "channel_3"]].to_numpy(),
            dims=("spend_date", "channel"),
            coords={"channel": ["channel_1", "channel_2", "channel_3"]},
        )
        lam_x = post["saturation_lam"] * x / scalers["_channel"]
        saturated = (
            post["saturation_beta"] * (1 - np.exp(-lam_x)) / (1 + np.exp(-lam_x))
        )
        alpha = post["adstock_alpha"]
        in_kernel = (lag >= 0) & (lag < l_max)
        weight = (alpha ** lag.clip(0, l_max - 1)).where(in_kernel, 0.0)
        weight = weight / sum(alpha**k for k in range(l_max))
        expected = (scalers["_target"] * saturated * weight).transpose(*matrix.dims)

        observed = matrix.coords["observed"]
        np.testing.assert_allclose(
            matrix.where(observed).values,
            expected.where(observed).values,
            rtol=1e-6,
            atol=1e-10,
        )
        at_l_max = np.abs(matrix.where(lag == l_max)).max(
            ("spend_date", "realization_date")
        )
        assert float(at_l_max.max()) < 1e-9 * float(np.abs(matrix).max())

    def test_no_carryover_gives_a_diagonal(self, no_carryover_fitted_mmm):
        """With ``l_max=1`` every row's increment sits on its own date.

        Nothing reaches past the spend date, so nothing is unobserved either:
        the last date's spend lands entirely on the last date.
        """
        incr = no_carryover_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency="original")
        spend = pd.DatetimeIndex(matrix.spend_date.values)
        realization = pd.DatetimeIndex(matrix.realization_date.values)
        off_diagonal = xr.DataArray(
            spend.values[:, None] != realization.values[None, :],
            dims=("spend_date", "realization_date"),
        )

        assert matrix.attrs["effective_horizon"] == 0
        assert bool(matrix.coords["observed"].all())
        assert not bool(matrix.isnull().any())
        mean = matrix.mean(("chain", "draw"))
        assert np.all(np.abs(mean.where(off_diagonal, 0.0)) < 1e-10)
        diagonal = mean.where(~off_diagonal).sum("realization_date")
        assert np.all(np.abs(diagonal) > 0)

        split = incr.split_incremental_contribution_current_future(frequency="original")
        assert bool(split["complete"].all())
        assert bool((split["future"] == 0).all())
        assert not bool(split["current"].isnull().any())

    def test_truncated_cohorts_are_marked_unobserved(self, simple_fitted_mmm):
        """Carryover past the last fitted date is NaN and observed=False."""
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )
        )
        dates = pd.DatetimeIndex(simple_fitted_mmm.idata.fit_data.date.values)
        observed = matrix.coords["observed"]
        horizon = matrix.attrs["effective_horizon"]

        # The realization axis runs past the data exactly as far as the last
        # date's carryover reaches, so the missing tail is visible.
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=horizon)
        assert int((~observed.isel(spend_date=-1)).sum()) == horizon
        assert bool(observed.isel(spend_date=0).all())
        assert bool(matrix.where(~observed).isnull().all())
        assert not bool(matrix.where(observed).isnull().all("realization_date").any())
        assert json.loads(matrix.attrs["warnings"])

    @pytest.mark.parametrize(
        "frequency, expected",
        [
            # Weekly spend over 14 dates with a 9-lag kernel: the cohort at index
            # 4 lands its last carryover on the last fitted date, index 5 does not.
            ("original", [True] * 5 + [False] * 9),
            # January's last spend (2023-01-29) plus 9 weeks is 2023-04-02, the
            # last fitted date, so January is complete; February is not.
            ("monthly", [True, False, False, False]),
        ],
    )
    def test_complete_cohorts_end_at_the_measured_reach(
        self, simple_fitted_mmm, frequency, expected
    ):
        """The boundary cohort is complete, the one after it is not.

        A cut-off one date too late flags a fully observed cohort as truncated;
        one date too early hides a truncated one.  Pinning the boundary catches
        both, which comparing the first row with the last cannot.
        """
        incr = simple_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        split = incr.split_incremental_contribution_current_future(frequency=frequency)

        assert matrix.attrs["effective_horizon"] == 9
        complete = matrix.coords["observed"].all("realization_date")
        assert complete.values.tolist() == expected
        assert split["complete"].values.tolist() == expected
        future = split["future"]
        assert not bool(future.isel(spend_date=complete.values).isnull().any())
        assert bool(future.isel(spend_date=~complete.values).isnull().all())

    def test_a_partial_last_period_is_unobserved_from_its_last_spend(
        self, simple_fitted_mmm
    ):
        """The tail of a period the data ends inside starts from its spend.

        April 2023 runs to 04-30 but the data ends on 04-02, its only spend.
        That spend reaches 9 weeks on, to 06-04; the April dates after 04-02
        carry none of it beyond what that reach covers.
        """
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )
        )
        april = matrix.coords["observed"].isel(spend_date=-1)
        unobserved = pd.DatetimeIndex(april.realization_date.values[~april.values])

        assert unobserved[0] == pd.Timestamp("2023-04-09")
        assert unobserved[-1] == pd.Timestamp("2023-06-04")
        assert len(unobserved) == 9

    def test_attrs(self, simple_fitted_mmm):
        """The matrix says what it is and what it assumed."""
        matrix = (
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )
        )

        assert matrix.attrs["estimand"] == "counterfactual"
        assert matrix.attrs["method"] == "pipeline"
        # A plain adstock's kernel covers lags 0..l_max-1, so exactly l_max - 1.
        assert matrix.attrs["effective_horizon"] == simple_fitted_mmm.adstock.l_max - 1
        assumptions = json.loads(matrix.attrs["assumptions"])
        assert assumptions["adstock_first"] is True
        assert assumptions["l_max"] == simple_fitted_mmm.adstock.l_max
        assert assumptions["frequency"] == "monthly"
        assert assumptions["evaluation"] == "window"
        assert isinstance(json.loads(matrix.attrs["warnings"]), list)

    @pytest.mark.parametrize(
        "fixture, frequency, n_notes",
        [
            # Some months run past the data: one note.
            ("simple_fitted_mmm", "monthly", 1),
            # No carryover and nothing to say: an empty list, which h5netcdf
            # would read back as a float array.
            ("no_carryover_fitted_mmm", "original", 0),
        ],
    )
    def test_results_can_be_written_to_netcdf(
        self, request, fixture, frequency, n_notes, tmp_path
    ):
        """Both outputs persist next to the idata, attributes included.

        Written with the scipy engine, the one a plain install falls back to,
        which refuses list attributes outright.
        """
        incr = request.getfixturevalue(fixture).incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        split = incr.split_incremental_contribution_current_future(frequency=frequency)
        assert len(json.loads(matrix.attrs["warnings"])) == n_notes

        matrix.to_netcdf(tmp_path / "matrix.nc", engine="scipy")
        split.to_netcdf(tmp_path / "split.nc", engine="scipy")

        with xr.open_dataarray(tmp_path / "matrix.nc", engine="scipy") as reloaded:
            for name in ("assumptions", "effective_horizon"):
                assert reloaded.attrs[name] == matrix.attrs[name]
            assert json.loads(reloaded.attrs["warnings"]) == json.loads(
                matrix.attrs["warnings"]
            )
            np.testing.assert_array_equal(
                reloaded.coords["observed"].values, matrix.coords["observed"].values
            )
        with xr.open_dataset(tmp_path / "split.nc", engine="scipy") as reloaded:
            assert reloaded.attrs["horizon"] == 0
            assert json.loads(reloaded.attrs["warnings"]) == json.loads(
                split.attrs["warnings"]
            )
            np.testing.assert_array_equal(
                reloaded.coords["complete"].values, split.coords["complete"].values
            )

    @pytest.mark.parametrize(
        "model_fixture",
        ["partial_channel_funnel_fitted_mmm", "funnel_log_link_fitted_mmm"],
    )
    def test_a_mediated_tail_sets_the_horizon(self, request, model_fixture):
        """A mediated path that outlives the direct one is the horizon.

        Two chained kernels of length 3 land through lag 2 + 2 = 4, past the
        direct path's 2.  The declaring fixture sizes its window to 6 by
        declaring the mediator's own ``l_max``; that is slack in the window, not
        carryover, so it moves neither the horizon nor the unobserved tail.
        """
        mmm = request.getfixturevalue(model_fixture)
        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original"
        )

        assert mmm.adstock.l_max == 3
        assert matrix.attrs["effective_horizon"] == 4
        last_row = matrix.coords["observed"].isel(spend_date=-1)
        assert int((~last_row).sum()) == 4

    def test_monthly_data_counts_its_tail_in_months(self, monthly_fitted_mmm):
        """Month-start data: the tail runs on from the last spend month.

        The last quarter spends through 2024-06-01, the last fitted date, and a
        3-month kernel carries that two months on.  Every earlier quarter's
        carryover lands inside the data.
        """
        matrix = (
            monthly_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="quarterly"
            )
        )
        observed = matrix.coords["observed"]
        last = observed.isel(spend_date=-1)
        unobserved = pd.DatetimeIndex(last.realization_date.values[~last.values])

        assert matrix.attrs["effective_horizon"] == 2
        assert observed.all("realization_date").values.tolist() == [True] * 5 + [False]
        assert unobserved.tolist() == [
            pd.Timestamp("2024-07-01"),
            pd.Timestamp("2024-08-01"),
        ]

    @pytest.mark.parametrize(
        "kwargs, error",
        [
            ({"method": "closed_form"}, NotImplementedError),
            ({"estimand": "allocation", "method": "closed_form"}, NotImplementedError),
            ({"estimand": "shapley"}, ValueError),
            ({"method": "approximate"}, ValueError),
        ],
    )
    def test_unsupported_options_raise(self, simple_fitted_mmm, kwargs, error):
        """Options for later PRs fail loudly rather than falling back."""
        with pytest.raises(error):
            simple_fitted_mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly", **kwargs
            )

    def test_non_after_mode_warns_but_reconciles(self, non_after_fitted_mmm):
        """A leading kernel is reported, with a warning, and still reconciles."""
        incr = non_after_fitted_mmm.incrementality
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="monthly")
        expected = incr.compute_incremental_contribution(frequency="monthly")

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_split_current_future_rejects_non_after_mode(self, non_after_fitted_mmm):
        """Under a leading kernel there is no current/future split to report."""
        with pytest.raises(ValueError, match=r"ConvMode\.After"):
            non_after_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly"
            )

    @pytest.mark.parametrize(
        "frequency, expected",
        [
            # 24 weekly cohorts, a kernel reaching 2 lags past each: cohort 21
            # lands its last carryover on the last fitted date, 22 does not.
            ("original", [True] * 22 + [False] * 2),
            # May's last spend (05-29) plus 2 weeks is the last fitted date.
            ("monthly", [True] * 5 + [False]),
        ],
    )
    def test_full_axis_matrix_is_returned_with_observed(
        self, global_normalization_fitted_mmm, frequency, expected
    ):
        """Full-axis evaluation still returns the matrix, saying what it lacks.

        No horizon was measured, so the tail past the data is the kernel's own
        ``l_max - 1`` lags: a lower bound on what is unobserved, not nothing.
        """
        mmm = global_normalization_fitted_mmm
        incr = mmm.incrementality
        dates = incr.data.dates
        tail = mmm.adstock.l_max - 1
        matrix = incr.split_incremental_contribution_over_time(frequency=frequency)
        expected_total = incr.compute_incremental_contribution(frequency=frequency)

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected_total.dims),
            expected_total,
            rtol=1e-8,
        )
        observed = matrix.coords["observed"]
        assert tail == 2
        assert observed.all("realization_date").values.tolist() == expected
        assert int((~observed.isel(spend_date=-1)).sum()) == tail
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        assert bool(matrix.where(~observed).isnull().all())
        # A lower bound is not a measured horizon, so none is claimed.
        assert "effective_horizon" not in matrix.attrs
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        notes = json.loads(matrix.attrs["warnings"])
        assert any("full date axis" in note for note in notes)
        assert any("excluded by convention" in note for note in notes)

    def test_full_axis_tail_follows_the_convolution_mode(self, non_after_fitted_mmm):
        """A leading kernel's tail past the data is its own trailing lags.

        With ``l_max=4``, ``Overlap`` places ``4 // 2 = 2`` lags after the spend
        date and ``Before`` none, so only ``Overlap`` has dates past the axis.
        Neither excludes the dates before a period, and the notes say nothing
        of the kind.
        """
        mmm = non_after_fitted_mmm
        incr = mmm.incrementality
        dates = incr.data.dates
        tail = {ConvMode.Before: 0, ConvMode.Overlap: 2}[mmm.adstock.mode]
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="original")
        expected = incr.compute_incremental_contribution(frequency="original")

        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        observed = matrix.coords["observed"]
        n_dates = len(dates)
        assert observed.all("realization_date").values.tolist() == (
            [True] * (n_dates - tail) + [False] * tail
        )
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        notes = json.loads(matrix.attrs["warnings"])
        assert any("full date axis" in note for note in notes)
        assert not any("excluded by convention" in note for note in notes)
        assert any("runs past the end" in note for note in notes) == bool(tail)

    def test_leading_kernel_the_probe_can_bound_still_uses_the_full_axis(
        self, simple_mmm_data
    ):
        """A ``Before`` kernel the probe can bound keeps its horizon on the full axis.

        With ``adstock_alpha`` near zero the leading weights fall below the
        probe's tolerance, so the probe bounds the reach and only lag 0 moves.
        Every non-``After`` model is still evaluated on the full axis, and the
        measured horizon is still reported.  It is ``0`` rather than
        ``l_max - 1``, so no date past the data is reported unobserved.
        """
        from tests.mmm.conftest import mock_fit

        mmm = MMM(
            channel_columns=["channel_1", "channel_2", "channel_3"],
            date_column="date",
            target_column="target",
            control_columns=None,
            adstock=GeometricAdstock(l_max=4, mode=ConvMode.Before),
            saturation=LogisticSaturation(),
        )
        mock_fit(mmm, simple_mmm_data["X"], simple_mmm_data["y"], random_seed=42)
        posterior = mmm.idata.posterior.dataset
        mmm.idata["/posterior"] = posterior.assign(
            adstock_alpha=xr.full_like(posterior["adstock_alpha"], 1e-10)
        )
        incr = mmm.incrementality
        with pytest.warns(UserWarning, match="leading kernel mass"):
            matrix = incr.split_incremental_contribution_over_time(frequency="original")
        expected = incr.compute_incremental_contribution(frequency="original")

        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert matrix.attrs["effective_horizon"] == 0
        assert bool(matrix.coords["observed"].all())
        assert not bool(matrix.isnull().any())
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == incr.data.dates[-1]
        xr.testing.assert_allclose(
            self._row_sums(matrix).transpose(*expected.dims), expected, rtol=1e-8
        )

    def test_split_current_future_rejects_full_axis(
        self, global_normalization_fitted_mmm, monkeypatch
    ):
        """No measured horizon means no future share, known before evaluating."""
        mmm = global_normalization_fitted_mmm
        assert mmm.adstock.mode == ConvMode.After
        self._evaluation_forbidden(monkeypatch)
        with pytest.raises(ValueError, match="full date axis"):
            mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly"
            )

    @pytest.mark.parametrize("frequency", ["original", "monthly", "all_time"])
    def test_current_plus_future_is_the_increment(self, simple_fitted_mmm, frequency):
        """Where the window is observed, current + future is today's number."""
        incr = simple_fitted_mmm.incrementality
        dates = incr.data.dates
        # The all-time cohort holds the last date, so with the default range it
        # is never complete.  Ending the spend range effective_horizon (9)
        # periods early lets its whole carryover land on fitted dates.
        end_date = dates[-1 - 9] if frequency == "all_time" else None
        split = incr.split_incremental_contribution_current_future(
            frequency=frequency, end_date=end_date
        )
        expected = incr.compute_incremental_contribution(
            frequency=frequency, end_date=end_date
        )

        total = split["current"] + split["future"]
        if "spend_date" in total.dims:
            complete = split["complete"].values
            assert complete.any()
            total = total.isel(spend_date=np.flatnonzero(complete))
            total = total.rename(spend_date="date")
            expected = expected.sel(date=total.date.values)
        else:
            assert bool(split["complete"])
        total = total.drop_vars(
            ["complete", "period_start", "spend_date"], errors="ignore"
        )
        assert not bool(total.isnull().any())
        xr.testing.assert_allclose(total.transpose(*expected.dims), expected, rtol=1e-8)

    @pytest.mark.parametrize("frequency", ["original", "monthly", "all_time"])
    def test_current_is_the_same_period_increment(self, simple_fitted_mmm, frequency):
        """Same-period current is the increment without carryover.

        Independent of the band reduction: ``include_carryover=False`` sums the
        same counterfactual over the period's own dates.  The one place they
        differ is a period the data ends inside (April here), where the
        carryover still due inside the period is unobserved, so current is NaN
        rather than the truncated sum ``include_carryover=False`` reports.
        """
        incr = simple_fitted_mmm.incrementality
        split = incr.split_incremental_contribution_current_future(frequency=frequency)
        expected = incr.compute_incremental_contribution(
            frequency=frequency, include_carryover=False
        )

        current = self._per_spend_date(split, "current")
        unseen = current.isnull()
        if frequency == "monthly":
            per_row = unseen.any([d for d in unseen.dims if d != "date"])
            assert per_row.values.tolist() == [False, False, False, True]
        else:
            assert not bool(unseen.any())
        xr.testing.assert_allclose(
            current.transpose(*expected.dims),
            expected.where(~unseen.transpose(*expected.dims)),
        )

    def test_incomplete_periods_report_nan_future(self, simple_fitted_mmm):
        """A truncated window gives NaN future, not a silently short one."""
        split = simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original"
        )
        incomplete = ~split["complete"]

        assert bool(incomplete.any())
        assert bool(split["future"].where(incomplete).isnull().all())
        # At the data's own frequency the current window is the spend date
        # itself, which is always on the axis.
        assert not bool(split["current"].isnull().any())

    def test_unobserved_current_is_not_summed_as_zero(self, simple_fitted_mmm):
        """Current is NaN wherever its own window runs past the data."""
        incr = simple_fitted_mmm.incrementality
        split = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=5
        )

        # Lags 0..5 after spend at index i stay on the 14 fitted dates for i <= 8.
        assert self._any_nan_per_row(split["current"]).values.tolist() == (
            [False] * 9 + [True] * 5
        )

    def test_original_frequency_current_is_lag_zero(self, simple_fitted_mmm):
        """At the data's own frequency, current is exactly the diagonal."""
        incr = simple_fitted_mmm.incrementality
        matrix = incr.split_incremental_contribution_over_time(frequency="original")
        split = incr.split_incremental_contribution_current_future(frequency="original")

        # Pointwise: the indexer runs along spend_date, so each row picks out
        # the column on its own date.
        diagonal = matrix.sel(realization_date=matrix["spend_date"]).drop_vars(
            ["realization_date", "observed"]
        )
        xr.testing.assert_allclose(
            split["current"].drop_vars("complete"),
            diagonal.transpose(*split["current"].dims),
        )

    def test_horizon(self, simple_fitted_mmm):
        """A wider current window moves value from future to current."""
        incr = simple_fitted_mmm.incrementality
        default = incr.split_incremental_contribution_current_future(
            frequency="original"
        )
        zero = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=0
        )
        two = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=2
        )
        everything = incr.split_incremental_contribution_current_future(
            frequency="original", horizon=default.attrs["effective_horizon"]
        )

        xr.testing.assert_allclose(default, zero)
        # Widening "current" only relabels value: the total is conserved.
        complete = default["complete"]
        xr.testing.assert_allclose(
            (two["current"] + two["future"]).where(complete, drop=True),
            (default["current"] + default["future"]).where(complete, drop=True),
        )
        assert bool((two["current"] != default["current"]).any())
        assert two.attrs["horizon"] == 2
        # The longest measured lag makes every observed cohort all current.
        np.testing.assert_allclose(
            everything["future"].where(complete, drop=True).values, 0.0, atol=1e-10
        )

    @pytest.mark.parametrize(
        "frequency, horizon, match",
        [
            # One refusal per check: the horizon on its own, then the horizon
            # against the measured reach.  The helper tests own the full matrix.
            ("monthly", 1, "frequency='original'"),
            ("original", 10, r"horizon must be in 0\.\.9"),
        ],
    )
    def test_horizon_is_validated_before_evaluating(
        self, simple_fitted_mmm, monkeypatch, frequency, horizon, match
    ):
        """A bad horizon fails before any period is evaluated."""
        self._evaluation_forbidden(monkeypatch)
        with pytest.raises(ValueError, match=match):
            simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency=frequency, horizon=horizon
            )


def _fit_with_saturation(data, saturation, **kwargs):
    from tests.mmm.conftest import mock_fit

    mmm = MMM(
        channel_columns=["channel_1", "channel_2", "channel_3"],
        date_column="date",
        target_column="target",
        control_columns=None,
        saturation=saturation,
        **kwargs,
    )
    mock_fit(mmm, data["X"], data["y"], random_seed=42)
    return mmm


class TestAllocationEstimand:
    """``split_incremental_contribution_over_time(estimand="allocation")``.

    Aumann-Shapley shares that reconcile with ``channel_contribution`` by
    column; issue #2941, PR 2.
    """

    @staticmethod
    def _allocation(mmm, **kwargs):
        kwargs.setdefault("frequency", "original")
        return mmm.incrementality.split_incremental_contribution_over_time(
            estimand="allocation", **kwargs
        )

    @staticmethod
    def _channel_contribution(mmm):
        """The model's own ``channel_contribution`` in the matrix's layout."""
        stored = mmm.idata.posterior.dataset["channel_contribution_original_scale"]
        return stored.rename(date="realization_date").transpose(
            "chain", "draw", "realization_date", ...
        )

    @classmethod
    def _assert_columns_reconcile(cls, mmm, matrix):
        """Summing over spend periods gives the model's contribution per date."""
        by_date = matrix.sum("spend_date") if "spend_date" in matrix.dims else matrix
        expected = cls._channel_contribution(mmm)

        assert not matrix.isnull().any()
        assert bool(matrix.coords["observed"].all())
        xr.testing.assert_allclose(
            by_date.drop_vars(
                ["spend_date", "period_start", "observed", "complete"], errors="ignore"
            ).transpose(*expected.dims),
            expected,
            rtol=1e-8,
            atol=1e-8,
        )

    @pytest.mark.parametrize(
        "model_fixture, frequency",
        [
            ("simple_fitted_mmm", "original"),
            ("simple_fitted_mmm", "monthly"),
            ("simple_fitted_mmm", "all_time"),
            ("panel_fitted_mmm", "monthly"),
            ("dataset_ordered_panel_fitted_mmm", "monthly"),
            ("monthly_fitted_mmm", "original"),
            ("time_varying_media_fitted_mmm", "original"),
            ("time_varying_intercept_fitted_mmm", "monthly"),
            ("adstock_last_fitted_mmm", "original"),
            ("adstock_last_fitted_mmm", "monthly"),
            ("adstock_last_fitted_mmm", "all_time"),
        ],
    )
    def test_columns_reconcile_with_channel_contribution(
        self, request, model_fixture, frequency
    ):
        """Summing over spend periods gives the model's contribution on each date."""
        mmm = request.getfixturevalue(model_fixture)

        self._assert_columns_reconcile(mmm, self._allocation(mmm, frequency=frequency))

    @pytest.mark.parametrize(
        "adstock",
        [
            pytest.param(DelayedAdstock(l_max=5), id="DelayedAdstock"),
            pytest.param(WeibullPDFAdstock(l_max=5), id="WeibullPDFAdstock"),
            pytest.param(
                GeometricAdstock(l_max=4, priors={"alpha": 0.5}), id="fixed-alpha"
            ),
        ],
    )
    def test_columns_reconcile_for_other_adstocks(self, simple_mmm_data, adstock):
        """Other kernels, and one with no ``alpha`` in the posterior, reconcile too.

        Each samples the kernel differently: ``DelayedAdstock`` peaks after the
        spend date, ``WeibullPDFAdstock`` can put no weight on lag 0, and a fixed
        ``alpha`` leaves ``sample_curve`` nothing to read from the posterior.
        """
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=adstock
        )

        self._assert_columns_reconcile(mmm, self._allocation(mmm, frequency="monthly"))

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    @pytest.mark.parametrize(
        "saturation",
        [
            pytest.param(NoSaturation(), id="NoSaturation"),
            pytest.param(
                RootSaturation(priors={"alpha": 1.0}), id="RootSaturation-alpha-1"
            ),
        ],
    )
    def test_matches_the_counterfactual_when_the_response_is_linear(
        self, simple_mmm_data, saturation, frequency
    ):
        """Without saturation nothing is shared, so both estimands agree exactly."""
        mmm = _fit_with_saturation(
            simple_mmm_data, saturation, adstock=GeometricAdstock(l_max=4)
        )
        incr = mmm.incrementality

        allocation = self._allocation(mmm, frequency=frequency)
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency=frequency
        ).sel(realization_date=allocation.realization_date)

        assert float(abs(allocation).max()) > 0
        xr.testing.assert_allclose(
            allocation.drop_vars(["observed", "complete"]),
            counterfactual.drop_vars("observed"),
            rtol=1e-9,
            atol=1e-9,
        )

    def test_concave_saturation_separates_the_estimands(self, simple_fitted_mmm):
        """Counterfactual rows undershoot; the allocation is what adds up."""
        incr = simple_fitted_mmm.incrementality
        allocation = self._allocation(simple_fitted_mmm, frequency="monthly")
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency="monthly"
        ).sel(realization_date=allocation.realization_date)

        assert float(counterfactual.sum()) < float(allocation.sum())
        assert not np.allclose(allocation.values, counterfactual.values, rtol=1e-3)

    def test_entries_are_shares_of_the_date_contribution(self, simple_fitted_mmm):
        """Positive beta and spend give non-negative entries, none above their column."""
        matrix = self._allocation(simple_fitted_mmm)
        column = matrix.sum("spend_date")

        assert float(matrix.min()) >= -1e-9
        assert bool((matrix <= column + 1e-9).all())

    def test_a_date_without_adstocked_spend_allocates_nothing(self, simple_mmm_data):
        """No spend within the kernel's reach gives zeros, not NaN from 0 / 0."""
        X = simple_mmm_data["X"].copy()
        channels = ["channel_1", "channel_2", "channel_3"]
        X.loc[X.index[:3], channels] = 0.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=2),
        )

        matrix = self._allocation(mmm)

        assert not matrix.isnull().any()
        assert float(abs(matrix.isel(realization_date=slice(0, 3))).max()) == 0.0

    def test_rows_are_the_requested_periods_and_columns_the_fitted_dates(
        self, simple_fitted_mmm
    ):
        """A narrower range picks rows only; the shares still use every cohort."""
        full = self._allocation(simple_fitted_mmm, frequency="monthly")
        dates = simple_fitted_mmm.incrementality.data.dates
        narrow = self._allocation(
            simple_fitted_mmm,
            frequency="monthly",
            start_date=pd.Timestamp(full.period_start.values[1]),
            end_date=pd.Timestamp(full.spend_date.values[2]),
        )

        assert narrow.sizes["spend_date"] == 2
        assert pd.DatetimeIndex(narrow.realization_date.values).equals(dates)
        xr.testing.assert_allclose(
            narrow,
            full.isel(spend_date=slice(1, 3)),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_labels_match_the_counterfactual_layout(self, simple_fitted_mmm):
        """The rows carry the same ``spend_date`` and ``period_start`` labels."""
        incr = simple_fitted_mmm.incrementality
        allocation = self._allocation(simple_fitted_mmm, frequency="monthly")
        counterfactual = incr.split_incremental_contribution_over_time(
            frequency="monthly"
        )

        assert allocation.dims == counterfactual.dims
        np.testing.assert_array_equal(
            allocation.spend_date.values, counterfactual.spend_date.values
        )
        np.testing.assert_array_equal(
            allocation.period_start.values, counterfactual.period_start.values
        )

    def test_all_time_drops_the_spend_axis_but_keeps_its_bounds(
        self, simple_fitted_mmm
    ):
        matrix = self._allocation(simple_fitted_mmm, frequency="all_time")

        assert "spend_date" not in matrix.dims
        assert "spend_date" in matrix.coords
        assert "period_start" in matrix.coords

    def test_a_seeded_subsample_is_reproducible(self, simple_fitted_mmm):
        """The same seed gives the same draws, as an int or as a Generator.

        That the weights come from the draws the contribution was computed at
        is pinned by the ratio test below on a subsample, not here.
        """
        matrix = self._allocation(
            simple_fitted_mmm, frequency="monthly", num_samples=7, random_state=3
        )
        again = self._allocation(
            simple_fitted_mmm, frequency="monthly", num_samples=7, random_state=3
        )
        generator = self._allocation(
            simple_fitted_mmm,
            frequency="monthly",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert matrix.sizes["draw"] == 7
        xr.testing.assert_identical(matrix, again)
        xr.testing.assert_identical(matrix, generator)

    @pytest.mark.parametrize(
        "subsample",
        [
            pytest.param(lambda: {"num_samples": None}, id="every-draw"),
            # A Generator is spent by the draw it makes, so each use gets a new
            # one at the same seed; an int would give any second draw the same
            # rows, and a pipeline that drew twice would go unseen.
            pytest.param(
                lambda: {"num_samples": 7, "random_state": np.random.default_rng(3)},
                id="subsample",
            ),
        ],
    )
    @pytest.mark.parametrize("normalize", [True, False])
    def test_shares_follow_the_adstock_weights_under_concave_saturation(
        self, simple_mmm_data, normalize, subsample
    ):
        """Two spikes on one channel split a date by ``w_lag * spend``.

        Every share column sums to one whatever the weights are, so the column
        reconciliation cannot tell right weights from wrong ones, and with
        concave saturation the counterfactual is not the allocation to compare
        with.  Here the ratio of two cohorts' entries on a date they both reach
        is pinned to ``alpha**lag * spend`` computed outside the pipeline, draw
        by draw.  On a subsample too, where the weights have to come from the
        same draws as the contribution they split.
        """
        X = simple_mmm_data["X"].copy()
        X["channel_1"] = 0.0
        first, second, landing = 1, 3, 4
        X.loc[X.index[first], "channel_1"] = 300.0
        X.loc[X.index[second], "channel_1"] = 900.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=6, normalize=normalize),
        )

        full = self._allocation(mmm, **subsample())
        matrix = full.sel(channel="channel_1")
        dates = pd.DatetimeIndex(matrix.spend_date.values)
        a_first = matrix.sel(spend_date=dates[first], realization_date=dates[landing])
        a_second = matrix.sel(spend_date=dates[second], realization_date=dates[landing])

        posterior = mmm.idata.posterior.dataset.sel(chain=full.chain, draw=full.draw)
        alpha = posterior["adstock_alpha"].sel(channel="channel_1")
        expected = (alpha ** (landing - first) * 300.0) / (
            alpha ** (landing - second) * 900.0
        )
        np.testing.assert_allclose(
            (a_first / a_second).values, expected.values, rtol=1e-8
        )
        # The two cohorts are all that reaches that date, so they split it whole.
        column = matrix.sum("spend_date").sel(realization_date=dates[landing])
        np.testing.assert_allclose(
            (a_first + a_second).values, column.values, rtol=1e-10
        )
        # The ratio and the split hold whatever draws the contribution was
        # computed at.  This is what ties it to the draws the weights come from:
        # each column is the contribution of the very draw the subsample picked.
        stored = mmm.idata.posterior.dataset["channel_contribution_original_scale"].sel(
            chain=full.chain, draw=full.draw
        )
        expected = stored.rename(date="realization_date").transpose(*full.dims[:2], ...)
        np.testing.assert_allclose(
            full.sum("spend_date")
            .drop_vars("realization_date")
            .transpose(*expected.dims)
            .values,
            expected.drop_vars("realization_date").values,
            rtol=1e-8,
            atol=1e-8,
        )
        # And with concave saturation this is not what zeroing a cohort gives.
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original", **subsample()
        ).sel(channel="channel_1")
        assert not np.allclose(
            counterfactual.sel(
                spend_date=dates[first], realization_date=dates[landing]
            ).values,
            a_first.values,
            rtol=1e-3,
        )

    def test_shares_follow_a_kernel_that_peaks_after_the_spend(self, simple_mmm_data):
        """A delayed kernel pins the lag index, which a geometric ratio cannot.

        The geometric ratio of two cohorts is the same however the lags are
        numbered, so a shift by one lag would go unseen there.  The delayed
        weight of lag ``l`` is ``alpha ** ((l - theta) ** 2)``, and a shift
        changes the ratio.
        """
        X = simple_mmm_data["X"].copy()
        X["channel_1"] = 0.0
        first, second, landing = 1, 3, 4
        X.loc[X.index[first], "channel_1"] = 300.0
        X.loc[X.index[second], "channel_1"] = 900.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=DelayedAdstock(l_max=6, normalize=False),
        )

        matrix = self._allocation(mmm).sel(channel="channel_1")
        dates = pd.DatetimeIndex(matrix.spend_date.values)
        a_first = matrix.sel(spend_date=dates[first], realization_date=dates[landing])
        a_second = matrix.sel(spend_date=dates[second], realization_date=dates[landing])

        posterior = mmm.idata.posterior.dataset.sel(channel="channel_1")
        alpha, theta = posterior["adstock_alpha"], posterior["adstock_theta"]
        expected = (alpha ** ((landing - first - theta) ** 2) * 300.0) / (
            alpha ** ((landing - second - theta) ** 2) * 900.0
        )
        np.testing.assert_allclose(
            (a_first / a_second).values, expected.values, rtol=1e-8
        )

    @pytest.mark.parametrize(
        "model_fixture", ["simple_fitted_mmm", "adstock_last_fitted_mmm"]
    )
    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_late_rows_are_marked_incomplete(self, request, model_fixture, frequency):
        """A row whose carryover runs past the data says so; the others do not."""
        mmm = request.getfixturevalue(model_fixture)
        matrix = self._allocation(mmm, frequency=frequency)
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency=frequency
        )

        complete = matrix.coords["complete"]
        assert complete.dims == ("spend_date",)
        assert not bool(complete.values[-1])
        assert bool(complete.values[0])
        # The same rows the counterfactual matrix has cells unobserved in.
        np.testing.assert_array_equal(
            complete.values,
            counterfactual.coords["observed"].all("realization_date").values,
        )
        assert any(
            "complete=False" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_all_time_completeness_is_a_scalar(self, simple_fitted_mmm):
        matrix = self._allocation(simple_fitted_mmm, frequency="all_time")

        assert matrix.coords["complete"].dims == ()
        assert not bool(matrix.coords["complete"])

    def test_no_carryover_leaves_every_row_complete(self, no_carryover_fitted_mmm):
        matrix = self._allocation(no_carryover_fitted_mmm)

        assert bool(matrix.coords["complete"].all())
        assert not any(
            "complete=False" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_attrs_describe_the_allocation(self, simple_fitted_mmm, tmp_path):
        matrix = self._allocation(simple_fitted_mmm, frequency="monthly")
        assumptions = json.loads(matrix.attrs["assumptions"])

        assert matrix.attrs["estimand"] == "allocation"
        assert matrix.attrs["method"] == "pipeline"
        assert matrix.attrs["effective_horizon"] == simple_fitted_mmm.adstock.l_max - 1
        assert assumptions["allocation_rule"] == "aumann_shapley_share"
        assert any(
            "fitted dates only" in n for n in json.loads(matrix.attrs["warnings"])
        )

        matrix.to_netcdf(tmp_path / "allocation.nc", engine="scipy")
        with xr.open_dataarray(tmp_path / "allocation.nc", engine="scipy") as back:
            assert back.attrs["assumptions"] == matrix.attrs["assumptions"]

    def test_adstock_last_reports_the_separable_rule(self, adstock_last_fitted_mmm):
        matrix = self._allocation(adstock_last_fitted_mmm)

        assert (
            json.loads(matrix.attrs["assumptions"])["allocation_rule"]
            == "separable_cohorts"
        )

    def test_degenerate_adstock_is_diagonal(self, no_carryover_fitted_mmm):
        """With no carryover each date's contribution belongs to its own spend."""
        matrix = self._allocation(no_carryover_fitted_mmm)
        diagonal = xr.DataArray(
            np.eye(matrix.sizes["spend_date"], dtype=bool),
            dims=("spend_date", "realization_date"),
            coords={
                "spend_date": matrix.spend_date,
                "realization_date": matrix.realization_date,
            },
        )

        assert float(abs(matrix.where(~diagonal)).max()) == 0.0
        assert float(abs(matrix.where(diagonal)).max()) > 0.0

    @pytest.mark.parametrize(
        "model_fixture, error, match",
        [
            ("log_link_fitted_mmm", NotImplementedError, "identity"),
            ("funnel_identity_fitted_mmm", NotImplementedError, "mu_effect"),
            ("mixing_identity_fitted_mmm", NotImplementedError, "mixes"),
        ],
    )
    def test_unsupported_models_raise_before_evaluating(
        self, request, monkeypatch, model_fixture, error, match
    ):
        mmm = request.getfixturevalue(model_fixture)
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(error, match=match):
            self._allocation(mmm, frequency="monthly")

    def test_a_leading_kernel_raises_before_evaluating(
        self, non_after_fitted_mmm, monkeypatch
    ):
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match=r"ConvMode\.After"):
            self._allocation(non_after_fitted_mmm, frequency="monthly")

    def test_a_spend_factor_other_than_zero_raises(self, simple_fitted_mmm):
        with pytest.raises(ValueError, match="must be 0"):
            self._allocation(simple_fitted_mmm, counterfactual_spend_factor=1.01)

    def test_an_unbounded_reach_raises_with_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        """A transform that reduces over ``date`` is refused in either order.

        With ``adstock_first=False`` the counterfactual matrix would otherwise
        be returned as the allocation, and its columns would not reconcile.
        """
        from tests.mmm.conftest import DateNormalizedSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            DateNormalizedSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match="dies out within the fitted"):
            self._allocation(mmm, frequency="monthly")

    def test_a_mu_effect_is_refused_before_the_baseline(
        self, funnel_identity_fitted_mmm, monkeypatch
    ):
        """The model's structure says so, so nothing is evaluated at all."""

        def evaluated(*args, **kwargs):
            raise AssertionError("the baseline was evaluated")

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", evaluated)

        with pytest.raises(NotImplementedError, match="mu_effect"):
            self._allocation(funnel_identity_fitted_mmm, frequency="monthly")

    def test_sampling_the_kernel_logs_nothing(self, simple_fitted_mmm, caplog):
        """pymc's ``Sampling: []`` line is held back, and the logger left as it was."""
        logger = logging.getLogger("pymc.sampling.forward")
        level, filters = logger.level, list(logger.filters)

        with caplog.at_level(logging.INFO):
            self._allocation(simple_fitted_mmm, frequency="monthly")

        assert not any(r.getMessage().startswith("Sampling") for r in caplog.records)
        assert logger.level == level
        assert logger.filters == filters

    def test_other_records_of_the_logger_still_get_through(self, caplog):
        """Only the ``Sampling:`` line is dropped, not whatever else is logged."""
        logger = logging.getLogger("pymc.sampling.forward")

        with caplog.at_level(logging.INFO, logger=logger.name):
            with incrementality_module._quiet_posterior_predictive_log():
                logger.info("Sampling: [x]")
                logger.info("something else")

        assert [r.getMessage() for r in caplog.records] == ["something else"]


@serialization.register
class SquaredGeometric(GeometricAdstock):
    """A custom adstock that is not linear: the impulse is squared first."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return super().function(x**2, alpha, halflife, dim=dim)


@serialization.register
class SquaredOutputGeometric(GeometricAdstock):
    """A custom adstock that is not linear: its output is squared."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return super().function(x, alpha, halflife, dim=dim) ** 2


@serialization.register
class DoubledGeometric(GeometricAdstock):
    """A custom adstock that is linear, but not one of the library's own."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return 2 * super().function(x, alpha, halflife, dim=dim)


@serialization.register
class FastMinusSlowGeometric(GeometricAdstock):
    """A linear custom adstock whose kernel goes negative after the first lag."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        fast = super().function(x, alpha, halflife, dim=dim)
        slow = super().function(x, alpha**0.5, halflife, dim=dim)
        return fast - 0.9 * slow


class TestAllocationInputGuards:
    """What ``estimand="allocation"`` refuses or flags about its inputs."""

    @staticmethod
    def _allocation(mmm, **kwargs):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", estimand="allocation", **kwargs
        )

    @staticmethod
    def _signed(simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        X.loc[X.index[5:8], "channel_1"] *= -1.0
        return {"X": X, "y": simple_mmm_data["y"]}

    def test_negative_spend_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            self._signed(simple_mmm_data),
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match="negative channel data"):
            self._allocation(mmm)

    def test_negative_spend_is_allowed_with_adstock_last(self, simple_mmm_data):
        """Saturation runs first there, so the cohorts separate whatever the sign."""
        mmm = _fit_with_saturation(
            self._signed(simple_mmm_data),
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        matrix = self._allocation(mmm)

        assert not matrix.isnull().any()

    def test_a_pruned_posterior_is_refused(self, simple_fitted_mmm, monkeypatch):
        """A kernel parameter missing from the posterior would be drawn from its prior."""
        mmm = simple_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._allocation(mmm)

    def test_a_fixed_adstock_parameter_is_not_missing(self, simple_mmm_data):
        """A fixed ``alpha`` is never in the posterior, and needs not be."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4, priors={"alpha": 0.5}),
        )

        assert "adstock_alpha" not in mmm.idata.posterior.dataset

        assert not self._allocation(mmm).isnull().any()

    def test_a_nonlinear_custom_adstock_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=SquaredGeometric(l_max=4, normalize=False),
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match="linear convolution"):
            self._allocation(mmm)

    def test_a_negative_kernel_weight_is_refused_before_evaluating(
        self, simple_mmm_data, monkeypatch
    ):
        """A linear kernel can still send adstocked spend to zero or below."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=FastMinusSlowGeometric(
                l_max=4, normalize=False, priors={"alpha": 0.3}
            ),
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match="non-negative"):
            self._allocation(mmm)

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data, monkeypatch, adstock_first
    ):
        """The probe sees spend move the response further than the kernel does.

        A window of carryover inside the saturation is bounded, so the probe
        raises no flag of its own, and the response on a date is not one
        cohort's: the columns miss ``channel_contribution`` (adstock last) or the
        shares split a date between the wrong cohorts (adstock first).
        """
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=adstock_first,
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(
            NotImplementedError,
            match=r"^estimand='allocation'.*moves the response up to",
        ):
            self._allocation(mmm)

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_rows_in_a_subset_keep_the_fitted_dates_as_columns(
        self, simple_mmm_data, adstock_first
    ):
        """``realization_date`` is the fitted dates whichever order and rows."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=adstock_first,
        )
        dates = mmm.incrementality.data.dates

        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="original",
            estimand="allocation",
            start_date=dates[5],
            end_date=dates[8],
        )

        pd.testing.assert_index_equal(
            pd.DatetimeIndex(matrix.realization_date.values), dates, check_names=False
        )
        assert matrix.sizes["spend_date"] == 4
        assert matrix.coords["observed"].dtype == bool
        assert bool(matrix.coords["observed"].all())
        assert not matrix.isnull().any()

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_the_columns_note_says_when_rows_are_a_subset(
        self, simple_fitted_mmm, adstock_last_fitted_mmm, adstock_first
    ):
        mmm = simple_fitted_mmm if adstock_first else adstock_last_fitted_mmm
        dates = mmm.incrementality.data.dates

        def notes(**kwargs):
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original", estimand="allocation", **kwargs
            )
            return " ".join(json.loads(matrix.attrs["warnings"]))

        assert "Columns sum to channel_contribution" in notes()
        assert "keep only some spend periods" not in notes()
        subset = notes(start_date=dates[5], end_date=dates[8])
        assert "keep only some spend periods" in subset
        assert "Columns sum to channel_contribution" not in subset

    @pytest.mark.filterwarnings("ignore:.*implicitly frozen:UserWarning")
    def test_a_hierarchical_kernel_is_read_from_the_adstock_variables(
        self, simple_mmm_data
    ):
        """The kernel is built from ``adstock_alpha`` and its hyperparameter.

        ``_adstock_parameters`` keeps both, and the other variables of the
        posterior are not needed to sample it.  Pruning the hyperparameter
        leaves the weights where they were, because pymc holds ``adstock_alpha``
        at its posterior value instead of drawing it again.
        """
        hierarchical = GeometricAdstock(
            l_max=4,
            priors={
                "alpha": Prior(
                    "Beta",
                    alpha=Prior("Gamma", alpha=2, beta=1, dims="channel"),
                    beta=3,
                    dims="channel",
                )
            },
        )
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=hierarchical
        )
        posterior = mmm.idata.posterior.dataset
        incrementality = mmm.incrementality

        kept = incrementality._adstock_parameters(posterior)
        pruned = incrementality._adstock_parameters(
            posterior.drop_vars("adstock_alpha_alpha")
        )

        assert set(kept.data_vars) == {"adstock_alpha", "adstock_alpha_alpha"}
        assert set(pruned.data_vars) == {"adstock_alpha"}
        xr.testing.assert_allclose(
            incrementality._adstock_kernel(posterior, divides=True),
            incrementality._adstock_kernel(
                posterior.drop_vars("adstock_alpha_alpha"), divides=True
            ),
        )

    def test_the_kernel_is_sampled_from_the_adstock_variables_alone(
        self, simple_fitted_mmm
    ):
        mmm = simple_fitted_mmm

        kept = mmm.incrementality._adstock_parameters(mmm.idata.posterior.dataset)

        assert set(kept.data_vars) == {"adstock_alpha"}
        assert kept.sizes["draw"] == mmm.idata.posterior.dataset.sizes["draw"]

    def test_a_hierarchical_adstock_keeps_its_hyperparameters(self):
        """So pymc has nothing upstream to resample, and warns about nothing."""
        posterior = xr.Dataset(
            {
                name: (("chain", "draw"), np.zeros((1, 3)))
                for name in (
                    "adstock_alpha",
                    "adstock_alpha_alpha",
                    "channel_contribution",
                )
            }
        )
        mmm = SimpleNamespace(
            model=SimpleNamespace(
                adstock=SimpleNamespace(variable_mapping={"alpha": "adstock_alpha"})
            )
        )

        kept = Incrementality._adstock_parameters(mmm, posterior)

        assert set(kept.data_vars) == {"adstock_alpha", "adstock_alpha_alpha"}

    def test_the_built_in_adstocks_are_all_listed(self):
        """A new adstock in the library must not be taken for a custom one."""
        import inspect

        from pymc_marketing.mmm.components import adstock as adstock_module

        defined = {
            cls
            for _, cls in inspect.getmembers(adstock_module, inspect.isclass)
            if issubclass(cls, adstock_module.AdstockTransformation)
            and cls is not adstock_module.AdstockTransformation
            and cls.__module__ == adstock_module.__name__
        }

        assert defined == set(incrementality_module.BUILTIN_ADSTOCKS)

    def test_a_nonlinear_custom_adstock_is_refused_with_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        """The cohorts separate only if the adstock is a linear convolution.

        With ``adstock_first=False``, ``c_t = sum_l w_l h(x_{t-l})`` is one
        cohort's per lag only when the adstock is linear.  A squared kernel has
        the same reach as the geometric one, so the probe cannot tell, and its
        columns miss ``channel_contribution`` with no warning.
        """
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=SquaredOutputGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(NotImplementedError, match="linear convolution"):
            self._allocation(mmm)

    def test_a_linear_custom_adstock_with_adstock_last_runs_with_a_warning(
        self, simple_mmm_data
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        TestAllocationEstimand._assert_columns_reconcile(mmm, matrix)
        assert any(
            "homogeneity" in note for note in json.loads(matrix.attrs["warnings"])
        )
        assert (
            json.loads(matrix.attrs["assumptions"])["allocation_rule"]
            == "separable_cohorts"
        )

    def test_negative_kernel_weights_are_allowed_with_adstock_last(
        self, simple_mmm_data
    ):
        """Nothing divides by the adstocked spend there, so the sign is free."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=FastMinusSlowGeometric(
                l_max=4, normalize=False, priors={"alpha": 0.3}
            ),
            adstock_first=False,
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        assert not matrix.isnull().any()

    def test_a_pruned_posterior_is_refused_for_a_custom_adstock_last(
        self, simple_mmm_data, monkeypatch
    ):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._allocation(mmm)

    def test_the_built_in_adstock_is_not_warned_about_with_adstock_last(
        self, adstock_last_fitted_mmm
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            matrix = self._allocation(adstock_last_fitted_mmm)

        assert not any("homogeneity" in n for n in json.loads(matrix.attrs["warnings"]))

    @pytest.mark.parametrize("adstock_first", [True, False])
    def test_periods_without_a_fitted_date_are_complete(
        self, monthly_mmm_data, adstock_first
    ):
        """A week with no data has no spend, so nothing of it lands past the data.

        On monthly data most weekly periods hold no fitted date.  Both routes
        and the counterfactual then give them the same ``complete``, and the
        note about carryover running past the data is left out unless a period
        with spend really does.
        """
        mmm = _fit_custom_mmm(
            monthly_mmm_data,
            adstock=GeometricAdstock(l_max=4),
            adstock_first=adstock_first,
        )
        dates = mmm.incrementality.data.dates

        matrix = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="weekly", estimand="allocation"
        )
        counterfactual = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="weekly"
        )

        spend = np.array(
            [
                bool(((dates >= start) & (dates <= end)).any())
                for start, end in zip(
                    matrix.period_start.values, matrix.spend_date.values, strict=True
                )
            ]
        )
        assert not spend.all()
        np.testing.assert_array_equal(
            matrix.complete.values,
            counterfactual.observed.all("realization_date").values,
        )
        assert matrix.complete.values[~spend].all()
        notes = " ".join(json.loads(matrix.attrs["warnings"]))
        assert ("complete=False" in notes) == (not matrix.complete.all())

    def test_a_linear_custom_adstock_runs_with_a_warning(self, simple_mmm_data):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
        )

        with pytest.warns(UserWarning, match="homogeneity check"):
            matrix = self._allocation(mmm)

        assert any(
            "homogeneity" in note for note in json.loads(matrix.attrs["warnings"])
        )

    def test_the_built_in_adstocks_are_not_warned_about(self, simple_fitted_mmm):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            matrix = self._allocation(simple_fitted_mmm)

        assert not any("homogeneity" in n for n in json.loads(matrix.attrs["warnings"]))

    def test_a_subclass_of_a_built_in_adstock_is_not_built_in(self):
        assert incrementality_module._is_builtin_adstock(GeometricAdstock(l_max=2))
        assert not incrementality_module._is_builtin_adstock(DoubledGeometric(l_max=2))


def _assert_same_matrix(closed, pipeline):
    """The closed form is the pipeline's matrix: entries, layout, labels, attributes."""
    assert closed.dims == pipeline.dims
    xr.testing.assert_allclose(closed, pipeline, rtol=1e-9, atol=1e-9)
    for name in (
        "spend_date",
        "realization_date",
        "period_start",
        "observed",
        "complete",
    ):
        assert (name in closed.coords) == (name in pipeline.coords)
        if name in closed.coords:
            np.testing.assert_array_equal(
                closed.coords[name].values, pipeline.coords[name].values
            )
    assert closed.attrs["method"] == "closed_form"
    assert pipeline.attrs["method"] == "pipeline"
    assert closed.attrs.get("effective_horizon") == pipeline.attrs.get(
        "effective_horizon"
    )
    for key in ("assumptions", "warnings"):
        assert json.loads(closed.attrs[key]) == json.loads(pipeline.attrs[key])
    # The closed form only covers models separable by cohort, never the share rule.
    rule = json.loads(closed.attrs["assumptions"]).get("allocation_rule")
    assert rule in (None, "separable_cohorts")


@pytest.fixture(scope="module")
def separable_fit():
    """Fit each saturation-first model once per module, for read-only parity tests.

    The parity tests parametrize over frequencies and estimands on the same few
    models, and only read from them, so refitting per case only costs time.
    The data are those of ``simple_mmm_data``.
    """
    from tests.mmm.conftest import SIMPLE_MMM_DATA_KWARGS, _make_mmm_data

    data = _make_mmm_data(**SIMPLE_MMM_DATA_KWARGS)
    fitted: dict[str, MMM] = {}

    def fit(adstock):
        key = repr(adstock)
        if key not in fitted:
            fitted[key] = _fit_custom_mmm(data, adstock=adstock, adstock_first=False)
        return fitted[key]

    return fit


@pytest.fixture
def panel_adstock_last_fitted_mmm(panel_mmm_data):
    """A panel model, hierarchical priors, with saturation before the adstock."""
    from pymc_marketing.special_priors import LogNormalPrior
    from tests.mmm.conftest import mock_fit

    X = panel_mmm_data["X"].copy()
    for column in ("channel_1", "channel_2"):
        X[column] = X[column].astype(float)
    mmm = MMM(
        channel_columns=["channel_1", "channel_2"],
        date_column="date",
        target_column="target",
        dims=("country",),
        control_columns=None,
        adstock=GeometricAdstock(
            priors={
                "alpha": Prior("Beta", alpha=2, beta=5, dims=("country", "channel"))
            },
            l_max=5,
        ),
        saturation=LogisticSaturation(
            priors={
                "beta": LogNormalPrior(
                    mean=Prior("Gamma", mu=0.25, sigma=0.10, dims="channel"),
                    std=Prior("Exponential", scale=0.10, dims="channel"),
                    dims=("channel", "country"),
                    centered=False,
                ),
                "lam": Prior("Gamma", mu=0.5, sigma=0.25, dims="channel"),
            }
        ),
        adstock_first=False,
    )
    mock_fit(mmm, X, panel_mmm_data["y"], random_seed=1)
    return mmm


class TestClosedFormMatrix:
    """``method="closed_form"`` builds the pipeline's matrix without evaluating a period.

    With saturation first a cohort's entry on lag ``l`` is ``w_l * beta * g(x_s)``,
    so the pipeline's zero-out per period and the kernel times the saturated
    spend must agree entry for entry, in both estimands.
    """

    @staticmethod
    def _both(mmm, **kwargs):
        kwargs.setdefault("frequency", "original")
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)
        closed = mmm.incrementality.split_incremental_contribution_over_time(
            method="closed_form", **kwargs
        )
        return closed, pipeline

    @pytest.mark.parametrize(
        "adstock, frequency, estimand",
        [
            pytest.param(
                adstock, frequency, estimand, id=f"{name}-{frequency}-{estimand}"
            )
            for name, adstock in (
                ("geometric", GeometricAdstock(l_max=4)),
                ("delayed", DelayedAdstock(l_max=5)),
                ("weibull-pdf", WeibullPDFAdstock(l_max=5)),
            )
            for frequency in ("original", "monthly", "all_time")
            for estimand in ("counterfactual", "allocation")
        ]
        + [
            # The unnormalized kernel follows the same paths as the normalized
            # one, so it is kept once per frequency and once per estimand.
            pytest.param(
                GeometricAdstock(l_max=6, normalize=False),
                frequency,
                estimand,
                id=f"geometric-unnormalized-{frequency}-{estimand}",
            )
            for frequency, estimand in (
                ("original", "counterfactual"),
                ("monthly", "allocation"),
                ("all_time", "counterfactual"),
            )
        ],
    )
    def test_it_is_the_pipeline_matrix(
        self, separable_fit, adstock, frequency, estimand
    ):
        mmm = separable_fit(adstock)

        closed, pipeline = self._both(mmm, frequency=frequency, estimand=estimand)

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize(
        "frequency, kwargs",
        [
            ("original", {"start_date": "2023-02-05", "end_date": "2023-02-26"}),
            # A first period that starts inside its month, clamped to the start.
            ("monthly", {"start_date": "2023-01-15"}),
        ],
    )
    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_a_subset_of_rows_keeps_its_layout(
        self, simple_mmm_data, estimand, frequency, kwargs
    ):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(
            mmm, estimand=estimand, frequency=frequency, **kwargs
        )

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_weekly_rows_on_monthly_data(self, monthly_mmm_data, estimand):
        """Most periods hold no fitted date: their rows are zero, and complete."""
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="weekly", estimand=estimand)

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_panel_with_hierarchical_priors(
        self, panel_adstock_last_fitted_mmm, frequency, estimand
    ):
        closed, pipeline = self._both(
            panel_adstock_last_fitted_mmm, frequency=frequency, estimand=estimand
        )

        _assert_same_matrix(closed, pipeline)
        assert "country" in closed.dims

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_a_subsample_takes_the_same_draws(self, simple_mmm_data, estimand):
        """A fresh ``Generator`` at one seed per route gives each the same rows."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        pipeline = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly",
            estimand=estimand,
            num_samples=7,
            random_state=np.random.default_rng(3),
        )
        closed = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly",
            estimand=estimand,
            method="closed_form",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert closed.sizes["draw"] == 7
        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize(
        ("split", "method", "estimand"),
        [
            ("over_time", "closed_form", "counterfactual"),
            ("over_time", "closed_form", "allocation"),
            ("over_time", "pipeline", "allocation"),
            ("current_future", "closed_form", None),
        ],
    )
    def test_a_subsample_lines_up_with_the_posterior_by_label(
        self, simple_mmm_data, split, method, estimand
    ):
        """The kernel and saturated spend are paired with the draws by label."""
        mmm = _two_relabeled_chains(
            _fit_custom_mmm(
                simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
            )
        )

        incrementality = mmm.incrementality
        kwargs = {"frequency": "monthly", "method": method}
        if split == "over_time":
            call = incrementality.split_incremental_contribution_over_time
            kwargs["estimand"] = estimand
        else:
            call = incrementality.split_incremental_contribution_current_future
        full = call(**kwargs)
        subset = call(**kwargs, num_samples=11, random_state=3)

        np.testing.assert_array_equal(subset["chain"], [7, 9])
        assert subset.sizes["draw"] == math.ceil(11 / 2)
        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-9
        )

    @pytest.mark.parametrize("method", ["closed_form", "pipeline"])
    def test_a_subsample_of_a_posterior_without_labels_keeps_their_positions(
        self, simple_mmm_data, method
    ):
        """Without ``chain``/``draw`` coordinates, the positions are the labels."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        mmm.idata["posterior"] = mmm.idata.posterior.dataset.drop_vars(
            ["chain", "draw"]
        )

        call = mmm.incrementality.split_incremental_contribution_over_time
        full = call(frequency="monthly", method=method)
        subset = call(frequency="monthly", method=method, num_samples=4, random_state=0)

        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-9
        )

    @pytest.mark.parametrize("method", ["closed_form", "pipeline"])
    @pytest.mark.parametrize("num_samples", [None, 4])
    def test_refuses_repeated_draw_labels(self, simple_mmm_data, method, num_samples):
        """Two runs concatenated along ``draw`` cannot be matched by label."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        posterior = mmm.idata.posterior.dataset
        mmm.idata["posterior"] = xr.concat([posterior, posterior], dim="draw")

        with pytest.raises(ValueError, match="'draw' labels are not unique"):
            mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly",
                method=method,
                num_samples=num_samples,
                random_state=0,
            )

    def test_no_period_is_evaluated(self, simple_mmm_data, monkeypatch):
        """The pipeline evaluates every period's scenario; the closed form none."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        calls = {"n": 0}
        original = CounterfactualEvaluator.iter_counterfactual

        def counted(self, *args, **kwargs):
            calls["n"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(CounterfactualEvaluator, "iter_counterfactual", counted)

        mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )
        assert calls["n"] == 0

        mmm.incrementality.split_incremental_contribution_over_time(frequency="monthly")
        assert calls["n"] == 1

    def test_the_kernel_and_the_saturated_spend_rebuild_the_contribution(
        self, simple_mmm_data
    ):
        """``channel_contribution = sum_l w_l V_{t-l}``: what the closed form rests on."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        incrementality = mmm.incrementality
        posterior = mmm.idata.posterior.dataset

        saturated = incrementality._saturated_media(posterior, 0.0)
        saturated = saturated * float(mmm.data.get_target_scale())
        weights = incrementality._adstock_kernel(posterior, divides=False)
        rebuilt = sum(incrementality_module._adstock_terms(weights, saturated))

        stored = posterior["channel_contribution_original_scale"]
        np.testing.assert_allclose(
            rebuilt.transpose(*stored.dims).values, stored.values, rtol=1e-9, atol=1e-9
        )


class TestClosedFormProbeGuards:
    """What only the spend probe can see is refused after it, before any period."""

    @staticmethod
    def _closed_form(mmm):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )

    @pytest.fixture(autouse=True)
    def _nothing_is_evaluated(self, monkeypatch):
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data
    ):
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=False,
        )

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*moves the response up to",
        ):
            self._closed_form(mmm)

    def test_a_saturation_that_reduces_over_date_is_refused(self, simple_mmm_data):
        from tests.mmm.conftest import DateNormalizedSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            DateNormalizedSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*dies out within the fitted",
        ):
            self._closed_form(mmm)

    def test_a_saturation_that_mixes_channels_is_refused(self, simple_mmm_data):
        from tests.mmm.conftest import SharedDenominatorSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            SharedDenominatorSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        with pytest.raises(NotImplementedError, match=r"^method='closed_form'.*mixes"):
            self._closed_form(mmm)

    def test_carryover_longer_than_the_data_is_refused(
        self, simple_mmm_data, monkeypatch
    ):
        """The probe cannot bound a reach longer than the data, so nothing is read.

        The pipeline still evaluates this model, on the full date axis.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=20), adstock_first=False
        )
        assert mmm.incrementality.data.dates.size < 20

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*dies out within the fitted",
        ):
            self._closed_form(mmm)

        monkeypatch.undo()
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly"
        )
        assert json.loads(pipeline.attrs["assumptions"])["evaluation"] == "full_axis"

    def test_a_pruned_saturation_posterior_is_refused(
        self, adstock_last_fitted_mmm, monkeypatch
    ):
        """A saturation parameter missing from the posterior would be drawn from its prior."""
        mmm = adstock_last_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("saturation_lam")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)

        with pytest.raises(ValueError, match=r"saturation_lam.*posterior"):
            self._closed_form(mmm)


def _assert_same_split(closed, pipeline):
    """The closed form's current/future split is the pipeline's, ``NaN`` for ``NaN``."""
    assert closed.current.dims == pipeline.current.dims
    assert set(closed.data_vars) == set(pipeline.data_vars)
    for name in pipeline.data_vars:
        np.testing.assert_array_equal(
            closed[name].isnull().values, pipeline[name].isnull().values
        )
        xr.testing.assert_allclose(closed[name], pipeline[name], rtol=1e-9, atol=1e-9)
    for name in ("spend_date", "period_start", "complete"):
        assert (name in closed.coords) == (name in pipeline.coords)
        if name in closed.coords:
            np.testing.assert_array_equal(
                closed.coords[name].values, pipeline.coords[name].values
            )
    assert closed.attrs["method"] == "closed_form"
    assert pipeline.attrs["method"] == "pipeline"
    assert closed.attrs["horizon"] == pipeline.attrs["horizon"]
    assert closed.attrs.get("effective_horizon") == pipeline.attrs.get(
        "effective_horizon"
    )
    for key in ("assumptions", "warnings"):
        assert json.loads(closed.attrs[key]) == json.loads(pipeline.attrs[key])


class TestClosedFormCurrentFuture:
    """``split_incremental_contribution_current_future(method="closed_form")``.

    The split without a period-by-date matrix: each date puts ``V_s * W * C(m)``
    into current, where ``C`` is the share of the kernel within the ``m`` lags
    left in the period, and the rest into future.
    """

    @staticmethod
    def _both(mmm, **kwargs):
        pipeline = mmm.incrementality.split_incremental_contribution_current_future(
            **kwargs
        )
        closed = mmm.incrementality.split_incremental_contribution_current_future(
            method="closed_form", **kwargs
        )
        return closed, pipeline

    @pytest.mark.parametrize(
        "frequency, horizon",
        [
            ("original", None),
            ("original", 1),
            ("original", 3),
            ("monthly", None),
            ("quarterly", None),
            ("all_time", None),
        ],
    )
    @pytest.mark.parametrize(
        "adstock",
        [
            GeometricAdstock(l_max=4),
            GeometricAdstock(l_max=6, normalize=False),
            DelayedAdstock(l_max=5),
            WeibullPDFAdstock(l_max=5),
        ],
        ids=["geometric", "geometric-unnormalized", "delayed", "weibull-pdf"],
    )
    def test_it_is_the_pipeline_split(self, separable_fit, adstock, frequency, horizon):
        if horizon is not None and horizon > adstock.l_max - 1:
            pytest.skip("past this kernel")
        mmm = separable_fit(adstock)

        closed, pipeline = self._both(mmm, frequency=frequency, horizon=horizon)

        _assert_same_split(closed, pipeline)

    def test_the_last_periods_are_cut_by_the_data(self, simple_mmm_data):
        """``complete`` and the ``NaN`` of the cut periods are the pipeline's."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="original", horizon=2)

        assert not closed.complete.all()
        assert closed.future.isnull().any()
        assert closed.current.isnull().any()
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize(
        "frequency, kwargs",
        [
            ("original", {"end_date": "2023-02-19"}),
            ("original", {"start_date": "2023-02-05", "end_date": "2023-02-26"}),
            ("monthly", {"end_date": "2023-02-28"}),
            # A first period that starts inside its month, clamped to the start.
            ("monthly", {"start_date": "2023-01-15"}),
        ],
    )
    def test_a_subset_of_rows(self, simple_mmm_data, frequency, kwargs):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency=frequency, **kwargs)

        _assert_same_split(closed, pipeline)

    def test_an_unnormalized_kernel_splits_the_whole_increment(self, simple_mmm_data):
        """With ``normalize=False``, current plus future is still the period's value.

        The share is divided by the kernel's own total, which is what makes it a
        share; were it not, current plus future would miss
        ``compute_incremental_contribution`` by that total.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data,
            adstock=GeometricAdstock(l_max=6, normalize=False),
            adstock_first=False,
        )
        incrementality = mmm.incrementality

        split = incrementality.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )
        totals = incrementality.compute_incremental_contribution(frequency="monthly")

        complete = split.sel(spend_date=split.complete)
        expected = totals.rename(date="spend_date").sel(spend_date=complete.spend_date)
        np.testing.assert_allclose(
            (complete.current + complete.future).transpose(*expected.dims).values,
            expected.values,
            rtol=1e-9,
        )

    @pytest.mark.parametrize("frequency", ["original", "weekly", "quarterly"])
    def test_monthly_data_at_finer_and_coarser_frequencies(
        self, monthly_mmm_data, frequency
    ):
        """Most weekly periods hold no fitted date: zero, and complete."""
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency=frequency)

        _assert_same_split(closed, pipeline)

    def test_a_period_without_fitted_dates_is_zero_whatever_the_rounding(
        self, monthly_mmm_data, monkeypatch
    ):
        """A weekly period between two monthly dates scales no spend: its current and
        future are exactly zero and its future share NaN, as in the closed form.

        The pipeline subtracts a baseline evaluated on the full date axis from one
        evaluated on the period's window.  The two agree to rounding, not always to
        the bit, which a baseline one ulp off stands in for.  Current is zero either
        way, since such a period's window holds no date of its own; it is future
        that would be a residue, and its share 1.0.
        """
        evaluate = CounterfactualEvaluator.evaluate_baseline
        nudged = []

        def one_ulp_up(self, *args, **kwargs):
            nudged.append(True)
            return {
                name: np.nextafter(values, np.inf)
                for name, values in evaluate(self, *args, **kwargs).items()
            }

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", one_ulp_up)
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="weekly")

        assert nudged

        fitted = pd.DatetimeIndex(monthly_mmm_data["X"]["date"])
        empty = np.array(
            [
                not ((fitted >= start) & (fitted <= end)).any()
                for start, end in zip(
                    pipeline.period_start.values,
                    pipeline.spend_date.values,
                    strict=True,
                )
            ]
        )
        assert empty.sum() > empty.size / 2
        quiet = pipeline.isel(spend_date=empty)
        assert (quiet.current == 0.0).all()
        assert (quiet.future == 0.0).all()
        assert quiet.future_share.isnull().all()
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_panel_with_hierarchical_priors(
        self, panel_adstock_last_fitted_mmm, frequency
    ):
        closed, pipeline = self._both(
            panel_adstock_last_fitted_mmm, frequency=frequency
        )

        _assert_same_split(closed, pipeline)
        assert "country" in closed.current.dims

    def test_a_subsample_takes_the_same_draws(self, simple_mmm_data):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        incrementality = mmm.incrementality

        pipeline = incrementality.split_incremental_contribution_current_future(
            frequency="monthly", num_samples=7, random_state=np.random.default_rng(3)
        )
        closed = incrementality.split_incremental_contribution_current_future(
            frequency="monthly",
            method="closed_form",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert closed.sizes["draw"] == 7
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize("horizon", [0, 1, 2])
    def test_a_fixed_window_is_the_cumulative_weight_of_the_row_total(
        self, simple_mmm_data, horizon
    ):
        """``current = C(horizon) * (current + future)`` on a complete row.

        Shortcut B: at the original frequency the share that lands within the
        window is one constant per draw and channel, the adstock's
        ``cumulative_weights``, whatever the spend.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=6), adstock_first=False
        )

        closed = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", horizon=horizon, method="closed_form"
        )
        complete = closed.sel(spend_date=closed.complete)
        share = mmm.adstock.cumulative_weights(
            mmm.incrementality._adstock_parameters(mmm.idata.posterior.dataset),
            horizon,
            progressbar=False,
        )

        assert complete.sizes["spend_date"] > 0
        np.testing.assert_allclose(
            complete.current.values,
            (share * (complete.current + complete.future))
            .transpose(*complete.current.dims)
            .values,
            rtol=1e-9,
        )

    def test_the_product_is_formed_draw_by_draw(self, simple_mmm_data):
        """``E[C] E[total] != E[C * total]``, and the split follows the second.

        The share and the row total are both functions of the same draws, so
        multiplying their summaries would give a different, wrong number.
        """
        adstock = GeometricAdstock(
            l_max=8, priors={"alpha": Prior("Beta", alpha=1, beta=1, dims="channel")}
        )
        mmm = _fit_custom_mmm(simple_mmm_data, adstock=adstock, adstock_first=False)

        closed = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", method="closed_form"
        )
        row = closed.sel(spend_date=closed.complete).isel(spend_date=3, channel=0)
        share = adstock.cumulative_weights(
            mmm.idata.posterior.dataset, 0, progressbar=False
        ).isel(channel=0)
        total = row.current + row.future

        per_draw = float((share * total).mean())
        of_means = float(share.mean() * total.mean())

        np.testing.assert_allclose(float(row.current.mean()), per_draw, rtol=1e-9)
        assert abs(per_draw - of_means) > 1e-3 * abs(per_draw)

    @pytest.mark.parametrize(
        "method_name",
        [
            "split_incremental_contribution_over_time",
            "split_incremental_contribution_current_future",
        ],
    )
    def test_the_posterior_is_sampled_once_per_transformation(
        self, adstock_last_fitted_mmm, monkeypatch, method_name
    ):
        """One run for the saturation, one for the kernel, on either route."""
        calls = {"n": 0}
        original = pm.sample_posterior_predictive

        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(pm, "sample_posterior_predictive", counted)

        getattr(adstock_last_fitted_mmm.incrementality, method_name)(
            frequency="monthly", method="closed_form"
        )

        assert calls["n"] == 2

    def test_sampling_the_kernel_logs_nothing(self, adstock_last_fitted_mmm, caplog):
        """No ``Sampling: []`` line from the kernel or the saturation."""
        with caplog.at_level(logging.INFO):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )

        assert not any(r.getMessage().startswith("Sampling") for r in caplog.records)

    def test_no_period_is_evaluated(self, simple_mmm_data, monkeypatch):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        split = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )

        assert split.attrs["method"] == "closed_form"

    def test_an_unknown_method_raises(self, adstock_last_fitted_mmm):
        with pytest.raises(ValueError, match="method must be"):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="exact"
            )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"horizon": 4}, r"horizon must be in 0\.\.3"),
            ({"horizon": 1, "frequency": "monthly"}, "frequency='original'"),
        ],
    )
    def test_a_horizon_the_split_cannot_use_raises_before_evaluating(
        self, adstock_last_fitted_mmm, monkeypatch, kwargs, match
    ):
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(ValueError, match=match):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                **{"frequency": "original", **kwargs}, method="closed_form"
            )

    def test_adstock_first_is_refused(self, simple_fitted_mmm, monkeypatch):
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        # The split has no estimand, so the message must not suggest one.
        with pytest.raises(
            NotImplementedError, match=r"adstock_first=False(?!.*estimand=)"
        ):
            simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )

    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data, monkeypatch
    ):
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=False,
        )
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*moves the response up to",
        ):
            mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )


class TestClosedFormCoverage:
    """Built-in transforms and edge cases the parity classes above leave out."""

    @staticmethod
    def _assert_both_routes_agree(mmm, frequency, **kwargs):
        incrementality = mmm.incrementality
        _assert_same_matrix(
            incrementality.split_incremental_contribution_over_time(
                frequency=frequency, method="closed_form", **kwargs
            ),
            incrementality.split_incremental_contribution_over_time(
                frequency=frequency, **kwargs
            ),
        )
        _assert_same_split(
            incrementality.split_incremental_contribution_current_future(
                frequency=frequency, method="closed_form", **kwargs
            ),
            incrementality.split_incremental_contribution_current_future(
                frequency=frequency, **kwargs
            ),
        )

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_saturation_with_a_value_at_zero_spend(self, simple_mmm_data, frequency):
        """The increment is ``g(x) - g(0)``, not ``g(x)``, as zeroing the spend gives."""
        from tests.mmm.conftest import OffsetSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            OffsetSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(mmm, frequency)

    @pytest.mark.parametrize("factor", [0.5, 1.5])
    @pytest.mark.parametrize("offset", [False, True], ids=["logistic", "offset"])
    def test_a_spend_factor_other_than_zero(self, simple_mmm_data, offset, factor):
        """``g(x) - g(f x)``, signed as the pipeline signs it on either side of 1."""
        from tests.mmm.conftest import OffsetSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            OffsetSaturation() if offset else LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(
            mmm, "monthly", counterfactual_spend_factor=factor
        )

    @pytest.mark.parametrize(
        "adstock, saturation",
        [
            (BinomialAdstock(l_max=4), LogisticSaturation()),
            (WeibullCDFAdstock(l_max=5), LogisticSaturation()),
            (GeometricAdstock(l_max=4), MichaelisMentenSaturation()),
            (GeometricAdstock(l_max=4), TanhSaturation()),
            (GeometricAdstock(l_max=4), HillSaturation()),
            (GeometricAdstock(l_max=4), HillSaturationSigmoid()),
            (GeometricAdstock(l_max=4), InverseScaledLogisticSaturation()),
            (GeometricAdstock(l_max=4), TanhSaturationBaselined()),
            # requires_unscaled_input: channel_scale is forced to 1, the scaling
            # the closed form mirrors from the model.
            (GeometricAdstock(l_max=4), LogSaturation()),
        ],
        ids=[
            "binomial",
            "weibull-cdf",
            "michaelis-menten",
            "tanh",
            "hill",
            "hill-sigmoid",
            "inverse-scaled-logistic",
            "tanh-baselined",
            "log",
        ],
    )
    def test_other_built_in_transforms(self, simple_mmm_data, adstock, saturation):
        mmm = _fit_with_saturation(
            simple_mmm_data, saturation, adstock=adstock, adstock_first=False
        )

        self._assert_both_routes_agree(mmm, "monthly")

    @pytest.mark.parametrize(
        "adstock",
        [GeometricAdstock(l_max=1), NoAdstock(l_max=1)],
        ids=["geometric-l_max-1", "no-adstock"],
    )
    def test_a_single_weight_kernel_is_all_current(self, simple_mmm_data, adstock):
        """No reach past the spend date: a diagonal matrix and no future."""
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=adstock, adstock_first=False
        )

        self._assert_both_routes_agree(mmm, "original")
        split = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", method="closed_form"
        )
        assert float(abs(split.future).max()) == 0.0
        assert bool(split.complete.all())

    @pytest.mark.parametrize(
        "saturation",
        [NoSaturation(), RootSaturation(priors={"alpha": 1.0})],
        ids=["no-saturation", "root-alpha-1"],
    )
    def test_a_linear_response_makes_the_estimands_one(
        self, simple_mmm_data, saturation
    ):
        """Linear in spend, zeroing a cohort and splitting by shares agree."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            saturation,
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )
        incrementality = mmm.incrementality

        self._assert_both_routes_agree(mmm, "original")
        allocation = incrementality.split_incremental_contribution_over_time(
            frequency="original", estimand="allocation", method="closed_form"
        )
        counterfactual = incrementality.split_incremental_contribution_over_time(
            frequency="original", method="closed_form"
        ).sel(realization_date=allocation.realization_date)
        np.testing.assert_allclose(
            counterfactual.values, allocation.values, rtol=1e-12, atol=1e-12
        )

    def test_a_channel_without_spend(self, simple_mmm_data):
        """A zero channel_scale gives a non-finite ratio, taken as no spend."""
        X = simple_mmm_data["X"].copy()
        X["channel_3"] = 0.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(mmm, "monthly")

    def test_a_target_scale_per_country(self, panel_mmm_data):
        """The original-scale factor is a DataArray over ``country``."""
        from tests.mmm.conftest import mock_fit

        X = panel_mmm_data["X"].copy()
        for column in ("channel_1", "channel_2"):
            X[column] = X[column].astype(float)
        mmm = MMM(
            channel_columns=["channel_1", "channel_2"],
            date_column="date",
            target_column="target",
            dims=("country",),
            control_columns=None,
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            adstock_first=False,
            scaling={
                "target": {"method": "max", "dims": ()},
                "channel": {"method": "max", "dims": ()},
            },
        )
        mock_fit(mmm, X, panel_mmm_data["y"], random_seed=1)
        assert mmm.data.get_target_scale().sizes == {"country": 2}

        self._assert_both_routes_agree(mmm, "original")


class TestClosedFormGuards:
    """``method="closed_form"`` refuses what its closed form is not exact for.

    Each guard reads the model alone, so it fires before anything is evaluated.
    The fixtures are reused as they are; where one would trip an earlier guard
    first, ``adstock_first`` is set to ``False`` on it, which is all the guards
    read.
    """

    @staticmethod
    def _closed_form(mmm, **kwargs):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form", **kwargs
        )

    @pytest.fixture(autouse=True)
    def _nothing_is_evaluated(self, monkeypatch):
        TestSplitIncrementalContribution._evaluation_forbidden(monkeypatch)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_adstock_first_is_refused(self, simple_fitted_mmm, estimand):
        with pytest.raises(NotImplementedError, match="adstock_first=False"):
            self._closed_form(simple_fitted_mmm, estimand=estimand)

    def test_a_log_link_is_refused(self, log_link_fitted_mmm, monkeypatch):
        monkeypatch.setattr(log_link_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="link='identity'"):
            self._closed_form(log_link_fitted_mmm)

    def test_a_custom_adstock_is_refused(self, simple_mmm_data):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )

        with pytest.raises(NotImplementedError, match="DoubledGeometric"):
            self._closed_form(mmm)

    def test_a_leading_kernel_is_refused(self, non_after_fitted_mmm, monkeypatch):
        monkeypatch.setattr(non_after_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match=r"ConvMode\.After"):
            self._closed_form(non_after_fitted_mmm)

    def test_a_mediated_effect_is_refused(
        self, funnel_identity_fitted_mmm, monkeypatch
    ):
        monkeypatch.setattr(funnel_identity_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="mu_effect"):
            self._closed_form(funnel_identity_fitted_mmm)

    def test_time_varying_media_is_refused(
        self, time_varying_media_fitted_mmm, monkeypatch
    ):
        monkeypatch.setattr(time_varying_media_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="time_varying_media"):
            self._closed_form(time_varying_media_fitted_mmm)

    def test_an_allocation_against_scaled_spend_is_refused(
        self, adstock_last_fitted_mmm
    ):
        """The allocation is defined against zero spend, whichever the method."""
        with pytest.raises(ValueError, match=r"^estimand='allocation'.*must be 0"):
            self._closed_form(
                adstock_last_fitted_mmm,
                estimand="allocation",
                counterfactual_spend_factor=1.01,
            )

    def test_a_pruned_posterior_is_refused(self, adstock_last_fitted_mmm, monkeypatch):
        """A kernel parameter missing from the posterior would be drawn from its prior."""
        mmm = adstock_last_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._closed_form(mmm)


class TestAllocationHelpers:
    """The pure pieces of the ``estimand="allocation"`` share split."""

    def test_row_of_dates_maps_dates_to_periods(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="W-MON")
        periods = [(dates[1], dates[2]), (dates[3], dates[3])]

        np.testing.assert_array_equal(
            incrementality_module._row_of_dates(dates, periods), [-1, 0, 0, 1, -1]
        )

    def test_scatter_by_cohort_places_a_lag_by_its_spend_date(self):
        """Lag ``l`` landing on date ``t`` goes to the row of ``t - l``."""
        row_of = np.array([0, 0, 1, -1])
        landed = np.arange(1.0, 5.0).reshape(1, 1, 4)
        values = np.zeros((1, 1, 2, 4))

        incrementality_module._scatter_by_cohort(values, landed, row_of=row_of, lag=1)

        # Spent on 0 and 1 (row 0) lands on 1 and 2; spent on 2 (row 1) on 3;
        # what was spent on 3 would land past the axis.
        np.testing.assert_array_equal(
            values[0, 0], [[0.0, 2.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]]
        )

    def test_scatter_by_cohort_ignores_a_lag_longer_than_the_axis(self):
        values = np.zeros((1, 1, 1, 2))

        incrementality_module._scatter_by_cohort(
            values, np.ones((1, 1, 2)), row_of=np.array([0, 0]), lag=3
        )

        assert not values.any()

    def test_adstock_terms_sum_to_the_convolution(self):
        """The terms add up to ``batched_convolution`` of the spend."""
        weights = xr.DataArray([0.5, 0.3, 0.2], dims=("time since exposure",))
        spend = xr.DataArray(
            [[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 0.0]],
            dims=("date", "channel"),
        )

        terms = list(incrementality_module._adstock_terms(weights, spend))
        convolved = batched_convolution(
            ptx.as_xtensor(spend.values, dims=spend.dims),
            ptx.as_xtensor(weights.values, dims=("lag",)),
            dim="date",
            kernel_dim="lag",
            mode=ConvMode.After,
        )
        expected = convolved.eval()

        assert len(terms) == 3
        np.testing.assert_allclose(sum(terms).transpose(*convolved.dims), expected)


class TestKernelTrailingLags:
    """``kernel_trailing_lags``, the floor every carryover horizon starts from."""

    @pytest.mark.parametrize("mode", list(ConvMode), ids=str)
    @pytest.mark.parametrize("l_max", [1, 2, 3, 4, 5])
    def test_matches_the_convolution(self, l_max, mode):
        """The lags returned are exactly the ones ``batched_convolution`` reaches.

        A unit impulse convolved with an all-ones kernel is nonzero on every
        date the kernel covers, so its last nonzero date after the impulse is
        the last trailing lag.  An even ``l_max`` under ``Overlap`` separates
        ``l_max // 2`` from ``(l_max - 1) // 2``, and ``l_max >= 2`` separates
        ``After``'s ``l_max - 1`` from ``l_max``.
        """
        impulse_at = 10
        spend = np.zeros(2 * impulse_at + 1)
        spend[impulse_at] = 1.0
        response = batched_convolution(
            ptx.as_xtensor(spend, dims=("date",)),
            ptx.as_xtensor(np.ones(l_max), dims=("lag",)),
            dim="date",
            kernel_dim="lag",
            mode=mode,
        ).eval()

        last_reached = int(np.flatnonzero(response)[-1])
        assert kernel_trailing_lags(l_max, mode) == last_reached - impulse_at

    def test_rejects_an_unknown_mode(self):
        """A mode the convolution does not know has no trailing lags."""
        with pytest.raises(ValueError, match="Wrong Mode"):
            kernel_trailing_lags(4, "Sideways")


def _band(values, dates):
    """One period's band: one chain, draw and channel."""
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values.reshape(1, 1, -1, 1),
        dims=("chain", "draw", "realization_date", "channel"),
        coords={
            "chain": [0],
            "draw": [0],
            "realization_date": pd.DatetimeIndex(dates),
            "channel": ["c"],
        },
    )


class TestSplitIncrementalContributionHelpers:
    """The pieces ``split_incremental_contribution_current_future`` is built from.

    Synthetic inputs with hand-computed answers, no model: the end-to-end tests
    in :class:`TestSplitIncrementalContribution` pin the assembled behaviour.
    """

    WEEKS = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    WEEKLY = pd.tseries.frequencies.to_offset("W-SUN")

    # Jan 1, 8, 15, 22, 29 and Feb 5: five January Sundays, then one in February.
    MONTHS = [
        (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-31")),
        (pd.Timestamp("2023-02-01"), pd.Timestamp("2023-02-28")),
        (pd.Timestamp("2023-03-01"), pd.Timestamp("2023-03-31")),
    ]

    def _month_rows(self):
        return incrementality_module._row_of_dates(self.WEEKS, self.MONTHS)

    @pytest.mark.parametrize(
        "lags, expected",
        [(0, "2023-01-31"), (2, "2023-02-12")],
    )
    def test_current_window_end(self, lags, expected):
        """A zero lag leaves an off-anchor period end where it is."""
        end = Incrementality._current_window_end(
            pd.Timestamp("2023-01-31"), lags=lags, freq_offset=self.WEEKLY
        )

        assert end == pd.Timestamp(expected)

    @pytest.mark.parametrize(
        "l_max, expected",
        [(8, [4, 3, 2, 1, 0, 3]), (3, [2, 2, 2, 1, 0, 2])],
    )
    def test_lags_within_a_monthly_window(self, l_max, expected):
        """Week 1 of January has four more January Sundays to land on, week 5 none.

        The February date runs past the data: its window reaches Feb 26, three
        Sundays later.  The count stops at the kernel's last lag.
        """
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        spent, counted = Incrementality._lags_within_window(
            self.WEEKS,
            self._month_rows(),
            current_end,
            l_max=l_max,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(spent, np.arange(6))
        np.testing.assert_array_equal(counted, expected)

    def test_lags_within_a_fixed_horizon(self):
        """At the data's own frequency with ``horizon=1`` every date counts lag 1."""
        periods = [(date, date) for date in self.WEEKS]
        current_end = pd.DatetimeIndex(
            [
                Incrementality._current_window_end(end, lags=1, freq_offset=self.WEEKLY)
                for _, end in periods
            ]
        )

        _, counted = Incrementality._lags_within_window(
            self.WEEKS,
            incrementality_module._row_of_dates(self.WEEKS, periods),
            current_end,
            l_max=4,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(counted, [1] * 6)

    def test_cut_periods(self):
        """Where the data's end cuts each month's carryover, with a reach of 3.

        January's last spend (Jan 29) reaches Feb 19, past the data but after
        January, so only its future is unobserved.  February's (Feb 5) reaches
        Feb 26, and its window covers Feb 12, so its current is unobserved and its
        future is not.  March has no spend.
        """
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        cut, current_unobserved, future_unobserved = Incrementality._cut_periods(
            self.WEEKS,
            self._month_rows(),
            current_end,
            max_lag=3,
            freq_offset=self.WEEKLY,
        )

        np.testing.assert_array_equal(cut, [True, True, False])
        np.testing.assert_array_equal(current_unobserved, [False, True, False])
        np.testing.assert_array_equal(future_unobserved, [True, False, False])

    def test_no_reach_cuts_nothing(self):
        """A one-weight kernel lands on its spend date, inside the data."""
        current_end = pd.DatetimeIndex([end for _, end in self.MONTHS])

        cut, current_unobserved, future_unobserved = Incrementality._cut_periods(
            self.WEEKS,
            self._month_rows(),
            current_end,
            max_lag=0,
            freq_offset=self.WEEKLY,
        )

        assert not (cut.any() or current_unobserved.any() or future_unobserved.any())

    def test_sum_by_period(self):
        """Contiguous dates add up per period; a period without dates is zero."""
        values = np.array([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4)

        summed = Incrementality._sum_by_period(values, np.array([0, 0, 2, 2]), 3)

        np.testing.assert_array_equal(summed, [[[3.0, 0.0, 7.0]]])
        assert Incrementality._sum_by_period(
            values[:, :, :0], np.array([], int), 2
        ).shape == (1, 1, 2)

    @pytest.mark.parametrize(
        "horizon, frequency, error, match",
        [
            (1.5, "original", TypeError, "integer"),
            (True, "original", TypeError, "integer"),
            (-1, "original", ValueError, "horizon must be >= 0"),
            (1, "monthly", ValueError, "frequency='original'"),
        ],
    )
    def test_validate_horizon_refuses(self, horizon, frequency, error, match):
        """Non-integers, ``bool``, negatives, and positives off ``original``."""
        with pytest.raises(error, match=match):
            Incrementality._validate_horizon(horizon, frequency)

    @pytest.mark.parametrize(
        "horizon, frequency, lags",
        [
            # No horizon, or zero, is the same-period default at any frequency.
            (None, "monthly", 0),
            (0, "monthly", 0),
            # A NumPy integer is an integer.
            (np.int64(2), "original", 2),
        ],
    )
    def test_validate_horizon_returns_the_lags(self, horizon, frequency, lags):
        """An accepted ``horizon`` comes back as a plain ``int`` of lags."""
        result = Incrementality._validate_horizon(horizon, frequency)

        assert result == lags
        assert type(result) is int

    def test_a_horizon_may_reach_exactly_the_measured_lag(self):
        """The measured horizon is the last lag allowed, not the first refused."""
        reach = SpendReach(effective_l_max=4, requires_full_axis=False, max_lag=3)

        Incrementality._check_reach_supports_split(reach, lags=3)
        with pytest.raises(ValueError, match=r"horizon must be in 0\.\.3"):
            Incrementality._check_reach_supports_split(reach, lags=4)

    def test_a_full_axis_reach_supports_no_split(self):
        """Without a measured horizon even the same-period split is refused."""
        reach = SpendReach(effective_l_max=4, requires_full_axis=True)

        with pytest.raises(ValueError, match="full date axis"):
            Incrementality._check_reach_supports_split(reach, lags=0)

    def _split(self, band, *, start, end, lags, dates, tail_lags):
        """Split *band* through :class:`PeriodCurrentFuture`, in one block."""
        window = EvaluationWindows.build(
            periods=[(start, end)],
            dates=dates,
            l_max=tail_lags,
            freq_offset=self.WEEKLY,
        ).windows[0]
        context = ReadoutContext(
            dates=dates, reported_order={}, tail_lags=tail_lags, freq_offset=self.WEEKLY
        )
        readout = PeriodCurrentFuture(lags)
        return readout.finish_period(
            readout.reduce_block(band, window=window, context=context),
            window=window,
            context=context,
        )

    @pytest.mark.parametrize(
        "lags, current, future",
        [(0, 1.0, 14.0), (1, 3.0, 12.0), (3, 15.0, 0.0)],
    )
    def test_split_counts_lags_after_the_period_end(self, lags, current, future):
        """Spend on one date: current is lags ``0 .. lags``, future the rest."""
        band = _band([1.0, 2.0, 4.0, 8.0], self.WEEKS[:4])

        got_current, got_future, complete = self._split(
            band,
            start=self.WEEKS[0],
            end=self.WEEKS[0],
            lags=lags,
            dates=self.WEEKS,
            tail_lags=3,
        )

        assert float(got_current.squeeze()) == current
        assert float(got_future.squeeze()) == future
        assert complete
        assert "realization_date" not in got_current.dims

    @pytest.mark.parametrize(
        "lags, current, future",
        [
            # The unobserved date is future: future is unknown, current is not.
            (1, 3.0, np.nan),
            # The unobserved date is current: current is unknown.
            (3, np.nan, 0.0),
        ],
    )
    def test_split_does_not_sum_an_unobserved_date_as_zero(self, lags, current, future):
        """A tail date makes the sum it falls in ``NaN``, and the split incomplete.

        The data ends on the third week, and the carryover reaches the fourth.
        """
        band = _band([1.0, 2.0, 4.0], self.WEEKS[:3])

        got_current, got_future, complete = self._split(
            band,
            start=self.WEEKS[0],
            end=self.WEEKS[0],
            lags=lags,
            dates=self.WEEKS[:3],
            tail_lags=3,
        )

        np.testing.assert_equal(float(got_current.squeeze()), current)
        np.testing.assert_equal(float(got_future.squeeze()), future)
        assert not complete

    def test_split_keeps_a_period_end_off_the_data_frequency(self):
        """A month ending mid-week keeps the next Sunday out of its current window.

        ``2023-01-31`` plus zero ``W-SUN`` periods rolls forward to
        ``2023-02-05``, so computing the end with a zero lag would count
        February's first week as January's current value.
        """
        band = _band([1.0, 1.0, 1.0, 1.0, 1.0, 10.0], self.WEEKS)

        current, future, _ = self._split(
            band,
            start=pd.Timestamp("2023-01-01"),
            end=pd.Timestamp("2023-01-31"),
            lags=0,
            dates=self.WEEKS,
            tail_lags=1,
        )

        assert float(current.squeeze()) == 5.0
        assert float(future.squeeze()) == 10.0

    @staticmethod
    def _per_period(values):
        """One ``(geo, channel, chain, draw)`` array per period, out of order."""
        return [
            xr.DataArray(
                np.full((1, 1, 1, 1), value),
                dims=("geo", "channel", "chain", "draw"),
                coords={"geo": ["g"], "channel": ["c"], "chain": [0], "draw": [0]},
            )
            for value in values
        ]

    def test_stack_current_future(self):
        """Periods stack on ``spend_date``, with the share and both coordinates."""
        spend_dates = pd.DatetimeIndex(["2023-01-31", "2023-02-28"])
        period_starts = pd.DatetimeIndex(["2023-01-01", "2023-02-01"])

        result = Incrementality._stack_current_future(
            self._per_period([3.0, -1.0]),
            self._per_period([1.0, 1.0]),
            [True, False],
            spend_dates=spend_dates,
            period_starts=period_starts,
            frequency="monthly",
            custom_dims=["geo"],
        )

        assert result["current"].dims == (
            "chain",
            "draw",
            "spend_date",
            "channel",
            "geo",
        )
        # 1 / (3 + 1); a zero total leaves no share, not 1 / 0.
        np.testing.assert_equal(
            result["future_share"].squeeze(("chain", "draw", "channel", "geo")).values,
            [0.25, np.nan],
        )
        np.testing.assert_array_equal(
            result.coords["spend_date"].values, spend_dates.values
        )
        np.testing.assert_array_equal(
            result.coords["period_start"].values, period_starts.values
        )
        assert result.coords["complete"].values.tolist() == [True, False]

    def test_stack_current_future_all_time(self):
        """``all_time`` keeps the single period's labels as scalar coordinates."""
        result = Incrementality._stack_current_future(
            self._per_period([3.0]),
            self._per_period([1.0]),
            [True],
            spend_dates=pd.DatetimeIndex(["2023-04-02"]),
            period_starts=pd.DatetimeIndex(["2023-01-01"]),
            frequency="all_time",
            custom_dims=["geo"],
        )

        assert result["future_share"].dims == ("chain", "draw", "channel", "geo")
        assert result.coords["spend_date"].values == np.datetime64("2023-04-02")
        assert result.coords["period_start"].values == np.datetime64("2023-01-01")
        assert bool(result.coords["complete"])


def _split_joined_band(band, *, start, end, lags, freq_offset):
    """Split one period's joined band as the split did before it had a readout.

    The reference :class:`PeriodCurrentFuture` is checked against: the band
    over every sample block, extended by its unobserved tail, summed over the
    current and the future window.  Neither sum skips ``NaN``.
    """
    current_end = Incrementality._current_window_end(
        end, lags=lags, freq_offset=freq_offset
    )
    realization = band.indexes["realization_date"]
    in_current = (realization >= start) & (realization <= current_end)
    current = band.isel(realization_date=in_current).sum(
        "realization_date", skipna=False
    )
    future = band.isel(realization_date=realization > current_end).sum(
        "realization_date", skipna=False
    )
    return current, future, bool(band.coords["observed"].all())


def _period_band(values, dates, *, chains=1, draws=1, channel=True):
    """One period of one block: ``(chain, draw, realization_date, [channel,] geo)``.

    *values* are per date; every chain, draw, channel and geo gets them scaled
    by its own factor, so a mix-up between entries would show.
    """
    values = np.asarray(values, dtype=float)
    n_channels = 2 if channel else 1
    factors = np.arange(1, chains * draws * n_channels * 2 + 1, dtype=float).reshape(
        chains, draws, 1, n_channels, 2
    )
    band = xr.DataArray(
        values.reshape(1, 1, -1, 1, 1) * factors,
        dims=("chain", "draw", "realization_date", "channel", "geo"),
        coords={
            "chain": np.arange(chains),
            "draw": np.arange(draws),
            "realization_date": pd.DatetimeIndex(dates),
            "channel": ["c0", "c1"][:n_channels],
            "geo": ["g0", "g1"],
        },
    )
    return band if channel else band.squeeze("channel", drop=True)


class TestReduceMove:
    """Each readout hands the reducer the change, and ``base`` only when given."""

    DATES = pd.date_range("2023-01-01", periods=6, freq="W-SUN")

    @pytest.fixture
    def delta(self):
        return xr.DataArray(
            np.arange(6.0).reshape(2, 3) / 10,
            dims=("sample", "date"),
            coords={"date": self.DATES[:3]},
        )

    def test_a_total_sums_and_a_band_keeps_the_dates(self, delta):
        reducer = IdentityLinkReducer(scale=2.0)

        total = PeriodTotal().reduce_move(reducer, delta)

        assert total.dims == ("sample",)
        np.testing.assert_allclose(
            total.values, [2.0 * (0.0 + 0.1 + 0.2), 2.0 * (0.3 + 0.4 + 0.5)]
        )
        for readout in (PeriodBand(), PeriodCurrentFuture(0)):
            xr.testing.assert_identical(
                readout.reduce_move(reducer, delta), reducer.per_date_increment(delta)
            )

    @pytest.mark.parametrize("readout", [PeriodTotal(), PeriodBand()], ids=type)
    def test_base_reaches_the_reducer(self, readout, delta):
        """The mediated path is reduced on top of the move a direct effect keeps."""
        rng = np.random.default_rng(0)
        reducer = LogLinkReducer(
            baseline_response=xr.DataArray(
                rng.uniform(1, 2, size=(2, 5)),
                dims=("sample", "date"),
                coords={"date": self.DATES[:5]},
            )
        )
        base = delta * 0.5

        got = readout.reduce_move(reducer, delta, base=base)

        expected = (
            reducer.counterfactual_minus_baseline(delta, base=base)
            if isinstance(readout, PeriodTotal)
            else reducer.per_date_increment(delta, base=base)
        )
        xr.testing.assert_identical(got, expected)
        assert not np.allclose(got, readout.reduce_move(reducer, delta), rtol=1e-3), (
            "base changed nothing, so the test cannot tell it was passed"
        )

    @pytest.mark.parametrize("readout", [PeriodTotal(), PeriodBand()], ids=type)
    def test_no_base_keyword_without_a_base(self, readout, delta):
        """A reducer written before ``base`` existed still answers a total."""

        class Legacy(IdentityLinkReducer):
            def per_date_increment(self, delta):
                return super().per_date_increment(delta)

            def counterfactual_minus_baseline(self, delta):
                return self.per_date_increment(delta).sum("date")

        xr.testing.assert_identical(
            readout.reduce_move(Legacy(scale=2.0), delta),
            readout.reduce_move(IdentityLinkReducer(scale=2.0), delta),
        )


class TestPeriodReadouts:
    """Each readout keeps what its output reads, and only that.

    Synthetic bands, no model.  The reference for the current and future split
    is what the split computed before it had a readout: the band joined over
    every block, extended by its unobserved tail and put in the reported
    order, then :func:`_split_joined_band`.
    """

    DATES = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    WEEKLY = pd.tseries.frequencies.to_offset("W-SUN")
    # The reported order of ``geo`` differs from the order the increment
    # arrives in, as it can for a reloaded model.
    CONTEXT = ReadoutContext(
        dates=DATES,
        reported_order={"geo": np.array(["g1", "g0"])},
        tail_lags=3,
        freq_offset=WEEKLY,
    )

    @pytest.fixture
    def windows(self):
        # Week 1 lands inside the data; week 4 lands on weeks 4 to 7, and the
        # data ends at week 5, so weeks 6 and 7 are an unobserved tail.
        return EvaluationWindows.build(
            periods=[(self.DATES[1], self.DATES[1]), (self.DATES[4], self.DATES[4])],
            dates=self.DATES,
            l_max=3,
            freq_offset=self.WEEKLY,
        )

    def _reference(self, band, window, lags):
        joined = Incrementality._append_unobserved_tail(
            band,
            window=window,
            dates=self.DATES,
            tail_lags=self.CONTEXT.tail_lags,
            freq_offset=self.WEEKLY,
        ).sel(self.CONTEXT.reported_order)
        return _split_joined_band(
            joined,
            start=window.start,
            end=window.end,
            lags=lags,
            freq_offset=self.WEEKLY,
        )

    def _read(self, readout, band, window, *, n_blocks):
        """Reduce *band* in *n_blocks* blocks of draws per chain, join them, and finish.

        The blocks come chain by chain, as the evaluator yields them.
        """
        edges = np.linspace(0, band.sizes["draw"], n_blocks + 1).astype(int)
        parts = [
            (
                {"chain": slice(chain, chain + 1), "draw": slice(start, stop)},
                readout.reduce_block(
                    band.isel(chain=[chain], draw=slice(start, stop)),
                    window=window,
                    context=self.CONTEXT,
                ),
            )
            for chain in range(band.sizes["chain"])
            for start, stop in itertools.pairwise(edges)
        ]
        return readout.finish_period(
            Incrementality._join_sample_blocks(parts),
            window=window,
            context=self.CONTEXT,
        )

    @pytest.mark.parametrize(
        "start, end, tail_lags, expected",
        [
            # The carryover ends inside the data.
            ("2023-01-08", "2023-01-08", 3, []),
            # Three weeks after 2023-01-29, past the data's end on 2023-02-05.
            ("2023-01-29", "2023-01-29", 3, ["2023-02-12", "2023-02-19"]),
            # A month end off the data frequency counts from its last spend date.
            ("2023-01-01", "2023-01-31", 3, ["2023-02-12", "2023-02-19"]),
            # No fitted spend date in the period.
            ("2023-03-01", "2023-03-31", 3, []),
            # No carryover past the last fitted date.
            ("2023-02-05", "2023-02-05", 0, []),
        ],
        ids=["inside", "past-the-end", "month-end", "no-spend", "no-lags"],
    )
    def test_tail_dates(self, start, end, tail_lags, expected):
        """The dates past the fitted axis, up to the last spend date plus the lags."""
        window = EvaluationWindows.build(
            periods=[(pd.Timestamp(start), pd.Timestamp(end))],
            dates=self.DATES,
            l_max=tail_lags,
            freq_offset=self.WEEKLY,
        ).windows[0]

        tail = Incrementality._tail_dates(
            window=window,
            dates=self.DATES,
            tail_lags=tail_lags,
            freq_offset=self.WEEKLY,
        )

        assert list(tail) == list(pd.DatetimeIndex(expected))

    def test_in_reported_order_selects_only_the_dims_a_result_has(self):
        """A mediator's movement can lack a custom dim the model has."""
        context = ReadoutContext(
            dates=self.DATES,
            reported_order={
                "geo": np.array(["g1", "g0"]),
                "brand": np.array(["b1", "b0"]),
            },
            tail_lags=0,
            freq_offset=self.WEEKLY,
        )
        movement = xr.DataArray(
            [1.0, 2.0], dims="geo", coords={"geo": ["g0", "g1"]}, name="movement"
        )

        result = context.in_reported_order(movement)

        xr.testing.assert_identical(result, movement.sel(geo=["g1", "g0"]))

    @pytest.mark.parametrize("channel", [True, False], ids=["per-channel", "joint"])
    @pytest.mark.parametrize("n_chains, n_blocks", [(1, 1), (1, 2), (2, 2)])
    @pytest.mark.parametrize("lags", [0, 1, 2, 3])
    @pytest.mark.parametrize("period", [0, 1])
    def test_current_future_matches_splitting_the_joined_band(
        self, windows, period, lags, n_chains, n_blocks, channel
    ):
        """The same sums, ``NaN`` where an unobserved date falls, and ``complete``.

        For the period near the end: with ``lags=0`` the tail is future, so
        future is ``NaN`` and current is not; with ``lags=2`` the tail
        straddles both; with ``lags=3`` it is all current and future sums
        nothing.
        """
        window = windows.windows[period]
        band = _period_band(
            np.arange(1.0, len(window.eval_dates) + 1),
            window.eval_dates,
            chains=n_chains,
            draws=4,
            channel=channel,
        )
        expected_current, expected_future, expected_complete = self._reference(
            band, window, lags
        )

        result = self._read(PeriodCurrentFuture(lags), band, window, n_blocks=n_blocks)

        assert isinstance(result, CurrentFuture)
        xr.testing.assert_identical(result.current, expected_current.rename("current"))
        xr.testing.assert_identical(result.future, expected_future.rename("future"))
        assert result.complete is expected_complete
        assert result.complete is (period == 0)

    def test_the_tail_makes_a_sum_nan(self, windows):
        """An unobserved date is not summed as zero, on whichever side it falls."""
        window = windows.windows[1]
        band = _period_band([1.0, 2.0], window.eval_dates)

        current, future, _ = self._read(
            PeriodCurrentFuture(0), band, window, n_blocks=1
        )
        assert np.isfinite(current).all()
        assert np.isnan(future).all()

        current, future, _ = self._read(
            PeriodCurrentFuture(3), band, window, n_blocks=1
        )
        assert np.isnan(current).all()
        assert (future == 0).all()

    def test_a_month_end_off_the_data_frequency_keeps_the_tail_future(self):
        """The Sunday after a month end is future, even when it is in the tail.

        The data ends on 2023-01-29 and January ends on Tuesday 2023-01-31, so
        the tail starts on 2023-02-05.  ``2023-01-31`` plus zero ``W-SUN``
        periods rolls forward to that Sunday; with ``lags=0`` the tail must
        stay future and leave January's current value finite.
        """
        dates = self.DATES[:5]
        context = ReadoutContext(
            dates=dates,
            reported_order={"geo": np.array(["g1", "g0"])},
            tail_lags=3,
            freq_offset=self.WEEKLY,
        )
        window = EvaluationWindows.build(
            periods=[(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-31"))],
            dates=dates,
            l_max=3,
            freq_offset=self.WEEKLY,
        ).windows[0]
        band = _period_band(np.arange(1.0, 6.0), window.eval_dates)
        readout = PeriodCurrentFuture(0)

        current, future, complete = readout.finish_period(
            readout.reduce_block(band, window=window, context=context),
            window=window,
            context=context,
        )

        xr.testing.assert_identical(
            current,
            band.sum("realization_date").sel(context.reported_order).rename("current"),
        )
        assert np.isnan(future).all()
        assert complete is False

    @pytest.mark.parametrize("n_chains, n_blocks", [(1, 1), (1, 2), (2, 2)])
    def test_band_appends_its_tail_in_the_reported_order(
        self, windows, n_chains, n_blocks
    ):
        """A band joined over blocks, extended by its tail, as callers see it."""
        window = windows.windows[1]
        band = _period_band([1.0, 2.0], window.eval_dates, chains=n_chains, draws=4)

        result = self._read(PeriodBand(), band, window, n_blocks=n_blocks)

        np.testing.assert_array_equal(result["geo"], ["g1", "g0"])
        np.testing.assert_array_equal(
            result.coords["observed"], [True, True, False, False]
        )
        xr.testing.assert_identical(
            result.sel(realization_date=window.eval_dates).drop_vars("observed"),
            band.sel(self.CONTEXT.reported_order),
        )

    def test_total_is_labelled_by_the_period_end(self, windows):
        """A total gets a length-one ``date``, the period's end."""
        window = windows.windows[0]
        total = _period_band([1.0, 2.0], window.eval_dates[:2], draws=2).sum(
            "realization_date"
        )

        result = self._read(PeriodTotal(), total, window, n_blocks=2)

        assert result.sizes["date"] == 1
        assert pd.Timestamp(result["date"].values[0]) == window.end
        xr.testing.assert_identical(
            result.squeeze("date", drop=True),
            total.sel(self.CONTEXT.reported_order),
        )


def _three_draws_per_block(monkeypatch):
    """From here on, evaluate the counterfactual at most three draws of a chain at a time.

    The budget is set from a draw's own size, so every chain is split whatever
    the model; the number of blocks each call made is recorded.
    """
    blocks_per_call = []
    sample_blocks = CounterfactualEvaluator._sample_blocks

    def three_draws(self, *, n_scenarios, max_window, max_elements):
        per_draw = self._elements_per_date * max_window * n_scenarios
        blocks = sample_blocks(
            self,
            n_scenarios=n_scenarios,
            max_window=max_window,
            max_elements=3 * per_draw,
        )
        blocks_per_call.append(len(blocks))
        return blocks

    monkeypatch.setattr(CounterfactualEvaluator, "_sample_blocks", three_draws)
    return blocks_per_call


class TestSampleBlocks:
    """Reducing the counterfactual one block of draws at a time changes no result.

    Draws are independent and no block splits the date axis, so a blocked call
    computes the same numbers as an unblocked one, up to rounding, and joins
    them back under the posterior's labels.  Up to rounding because the
    compiled graph may round differently for a different number of draws:
    whether a case comes out bit for bit equal depends on the posterior and the
    backend, so the values are compared with a tolerance and the labels
    exactly.
    """

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("compute_incremental_contribution", {"frequency": "all_time"}),
            ("compute_incremental_contribution", {"frequency": "monthly"}),
            ("compute_joint_incremental_contribution", {"frequency": "monthly"}),
            ("split_incremental_contribution_over_time", {"frequency": "monthly"}),
            # Pairs the joined result with each date's shares by label.
            (
                "split_incremental_contribution_over_time",
                {"frequency": "monthly", "estimand": "allocation"},
            ),
            # Scattered draw labels, which each block has to keep.
            (
                "compute_incremental_contribution",
                {"frequency": "monthly", "num_samples": 7, "random_state": 0},
            ),
            (
                "split_incremental_contribution_current_future",
                {"frequency": "monthly"},
            ),
        ],
    )
    def test_blocks_join_back_under_the_posterior_labels(
        self, simple_mmm_data, monkeypatch, method, kwargs
    ):
        """Two relabeled chains, split into blocks of up to three draws, give the same result."""
        mmm = _two_relabeled_chains(
            _fit_custom_mmm(
                simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
            )
        )
        call = getattr(mmm.incrementality, method)
        whole = call(**kwargs)
        blocks_per_call = _three_draws_per_block(monkeypatch)
        blocked = call(**kwargs)

        assert blocks_per_call and min(blocks_per_call) > 2
        np.testing.assert_array_equal(blocked["chain"], [7, 9])
        for dim in ("chain", "draw"):
            np.testing.assert_array_equal(blocked[dim], whole[dim])
        xr.testing.assert_allclose(blocked, whole, rtol=1e-12)

    @pytest.mark.parametrize(
        ("frequency", "central_tendency"),
        [("monthly", "median"), ("all_time", "median"), ("monthly", "mean")],
    )
    def test_blocks_with_a_mediated_effect(
        self, funnel_log_link_fitted_mmm, monkeypatch, frequency, central_tendency
    ):
        """A dedicated row per channel, a log link and a mean correction are blocked too.

        The log link's baseline response, and the mean correction, carry a value
        per sample, so each block has to read its own.  Equal to rounding rather
        than exactly: on the Numba backend the compiled graph can round the
        mediated effect differently for a different number of draws, by one
        ulp, and a few entries then differ by up to 3e-15 relative.  The C
        backend gives identical results.
        """
        incrementality = funnel_log_link_fitted_mmm.incrementality
        kwargs = {"frequency": frequency, "central_tendency": central_tendency}
        whole = incrementality.compute_incremental_contribution(**kwargs)
        blocks_per_call = _three_draws_per_block(monkeypatch)
        blocked = incrementality.compute_incremental_contribution(**kwargs)

        assert blocks_per_call and min(blocks_per_call) > 2
        xr.testing.assert_allclose(blocked, whole, rtol=1e-12, atol=0)


class TestEvaluatorCache:
    """The MMM-level cache that lets Incrementality reuse compiled evaluators.

    One compiled ``CounterfactualEvaluator`` is cached per graph shape and dataset.
    Every ``Incrementality`` object a fitted MMM creates leases those evaluators.
    That covers direct calls and the summary factory.
    """

    @pytest.fixture
    def constructed(self, monkeypatch):
        """Patch the evaluator global so each construction's arguments are recorded."""
        calls = []
        real = incrementality_module.CounterfactualEvaluator

        class CountingEvaluator(real):
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(
            incrementality_module, "CounterfactualEvaluator", CountingEvaluator
        )
        return calls

    @staticmethod
    def _idata_with_offset(mmm, offset):
        """A copy of the model's idata whose channel_data is shifted by ``offset``."""
        original = mmm.idata.constant_data["channel_data"].values.copy()
        idata = mmm.idata.copy()
        node = idata["constant_data"]
        node.dataset = node.dataset.assign(
            channel_data=node.dataset["channel_data"] + offset
        )
        # The copy must not alias the original: shifting it leaves the source channel_data unchanged.
        np.testing.assert_array_equal(
            mmm.idata.constant_data["channel_data"].values, original
        )
        return idata

    @staticmethod
    def _idata_without_constant_data(mmm, name):
        """A copy of the model's idata whose ``constant_data`` lacks ``name``.

        A pre-``constant_data`` idata looks like this, and the name is then only
        available from the model's live shared variable.
        """
        idata = mmm.idata.copy()
        node = idata["constant_data"]
        node.dataset = node.dataset.drop_vars(name)
        return idata

    @staticmethod
    def _idata_with_reordered_dim(mmm, dim, order):
        """A copy of the model's idata whose posterior stores ``dim`` in ``order``."""
        idata = mmm.idata.copy()
        posterior = idata["posterior"].to_dataset().isel({dim: order})
        idata["posterior"] = xr.DataTree(posterior)
        return idata

    def test_same_shape_reuses_and_compiles_once(self, simple_fitted_mmm, monkeypatch):
        """A miss compiles once, and a second same-shape call never recompiles."""
        builds = []
        real_build = CounterfactualEvaluator._build

        def counting_build(self):
            builds.append(1)
            return real_build(self)

        monkeypatch.setattr(CounterfactualEvaluator, "_build", counting_build)

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )
        assert len(builds) == 1

        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )
        incr.compute_incremental_contribution(frequency="all_time")

        assert len(builds) == 1

    def test_a_rebind_does_not_count_as_a_source_change(
        self, simple_fitted_mmm, constructed
    ):
        """Only new draws arrive on a rebind, so the cache entry stays a hit."""
        mmm = simple_fitted_mmm
        incr = mmm.incrementality
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )

        # The second call is a hit and rebinds the cached evaluator to its draws.
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )

        assert len(constructed) == 1

    @pytest.mark.parametrize(
        ("variable", "fixture_name", "replacement", "drop_from_constant_data"),
        [
            (
                "channel_scale",
                "simple_fitted_mmm",
                lambda values: values * 2.0,
                False,
            ),
            (
                "lf_budget",
                "funnel_identity_fitted_mmm",
                lambda values: values + 5.0,
                True,
            ),
        ],
    )
    def test_a_replaced_source_input_matches_a_cold_cache(
        self,
        variable,
        fixture_name,
        replacement,
        drop_from_constant_data,
        request,
        constructed,
    ):
        """A warm cache re-reads a replaced input instead of returning fit-time numbers.

        ``channel_scale`` is in ``constant_data`` but is not date-indexed, so the
        evaluate-time check does not cover it.  ``lf_budget`` is date-indexed but
        dropped from the copy's ``constant_data``, so it is not covered either.
        Both are otherwise read from the clone made at the first build.
        """
        mmm = request.getfixturevalue(fixture_name)
        model = mmm.model
        original = model[variable].get_value(borrow=False).copy()
        assert variable in mmm.idata.constant_data.data_vars
        idata = (
            self._idata_without_constant_data(mmm, variable)
            if drop_from_constant_data
            else mmm.idata
        )
        kwargs = {"frequency": "all_time"}

        held = Incrementality(model=mmm, idata=idata)
        fit_time = held.compute_incremental_contribution(**kwargs)
        try:
            with model:
                pm.set_data({variable: replacement(original)})

            # A second instance finds the entry stale and rebuilds it once...
            shared = Incrementality(
                model=mmm, idata=idata
            ).compute_incremental_contribution(**kwargs)
            # ...and the held instance then hits the rebuilt entry.
            warm = held.compute_incremental_contribution(**kwargs)
            rebuilds = len(constructed)
            mmm._clear_incrementality_evaluator_cache()
            cold = Incrementality(
                model=mmm, idata=idata
            ).compute_incremental_contribution(**kwargs)
        finally:
            with model:
                pm.set_data({variable: original})
            mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(warm, cold)
        xr.testing.assert_allclose(shared, cold)
        assert not np.allclose(warm, fit_time)
        assert rebuilds == 2

    def test_the_constant_data_fingerprint_is_computed_once_per_instance(
        self, simple_fitted_mmm, monkeypatch
    ):
        """``idata`` is fixed for the instance, so two requests hash it once."""
        calls = []
        real = incrementality_module.constant_data_fingerprint

        def counting(idata):
            calls.append(1)
            return real(idata)

        monkeypatch.setattr(
            incrementality_module, "constant_data_fingerprint", counting
        )

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(frequency="all_time")
        incr.compute_incremental_contribution(frequency="all_time")

        assert len(calls) == 1

    def test_a_miss_does_not_rebind_the_posterior_it_was_built_on(
        self, simple_fitted_mmm, monkeypatch
    ):
        """Only a cache hit rebinds the draws; a miss is already conditioned on them."""
        rebinds = []
        real = ConditionedModel.set_posterior

        def counting(self, idata):
            rebinds.append(1)
            return real(self, idata)

        # The model the evaluator wraps, which sees the block loop's rebinds too.
        monkeypatch.setattr(ConditionedModel, "set_posterior", counting)

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(frequency="all_time")
        assert rebinds == []

        incr.compute_incremental_contribution(frequency="all_time")
        assert len(rebinds) == 1

    @pytest.mark.parametrize("entry_point", ["incremental", "marginal"])
    def test_reused_result_matches_a_fresh_build(
        self, simple_fitted_mmm, constructed, entry_point
    ):
        """A reused evaluator matches a cleared-cache build for the call's own seed and draws."""
        mmm = simple_fitted_mmm
        incr = mmm.incrementality

        def call(num_samples, seed):
            kwargs = {
                "frequency": "all_time",
                "num_samples": num_samples,
                "random_state": np.random.default_rng(seed),
            }
            if entry_point == "marginal":
                return incr.marginal_contribution_over_spend(**kwargs)
            return incr.compute_incremental_contribution(**kwargs)

        call(num_samples=50, seed=7)
        assert len(constructed) == 1

        reused = call(num_samples=20, seed=8)
        assert len(constructed) == 1
        assert reused.sizes["draw"] == 20

        mmm._clear_incrementality_evaluator_cache()
        fresh = call(num_samples=20, seed=8)

        xr.testing.assert_allclose(reused, fresh)

    def test_summary_factory_shares_the_cache(self, simple_fitted_mmm, constructed):
        """The summary factory reuses the evaluator mmm.incrementality built."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="original")
        assert len(constructed) == 1

        mmm.summary.roas(method="incremental", frequency="original", num_samples=10)

        assert len(constructed) == 1

    def test_a_reordered_posterior_does_not_poison_the_evaluator_cache(
        self, simple_fitted_mmm
    ):
        """A first call from a reordered posterior reads draws in the model's order.

        The evaluator cache key does not include the posterior, so the first
        call's label order used to be the reference for every later call: the
        second call and ``summary.roas`` were wrong without an error.
        """
        mmm = simple_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        clean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        clean_roas = mmm.summary.roas(method="incremental", frequency="all_time")

        mmm._clear_incrementality_evaluator_cache()
        reordered = self._idata_with_reordered_dim(mmm, "channel", [2, 0, 1])
        first = Incrementality(
            model=mmm, idata=reordered
        ).compute_incremental_contribution(frequency="all_time")
        # The second call hits the evaluator the first one built.
        second = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        roas = mmm.summary.roas(method="incremental", frequency="all_time")
        mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(first, clean)
        xr.testing.assert_allclose(second, clean)
        pd.testing.assert_frame_equal(roas, clean_roas)

    @pytest.mark.parametrize("dim", ["country", "channel"])
    def test_a_reordered_panel_axis_does_not_poison_the_evaluator_cache(
        self, panel_fitted_mmm, dim
    ):
        """Reversing a panel axis in the first posterior leaves later calls correct."""
        mmm = panel_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        clean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )

        mmm._clear_incrementality_evaluator_cache()
        labels = mmm.idata["posterior"].to_dataset().indexes[dim]
        reordered = self._idata_with_reordered_dim(
            mmm, dim, list(reversed(range(len(labels))))
        )
        first = Incrementality(
            model=mmm, idata=reordered
        ).compute_incremental_contribution(frequency="all_time")
        second = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(first, clean)
        xr.testing.assert_allclose(second, clean)

    def test_closed_form_and_pipeline_share_one_evaluator(
        self, simple_mmm_data, constructed
    ):
        """The closed-form path builds its evaluator through the same cache as the pipeline."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        kwargs = {"frequency": "monthly"}

        closed = mmm.incrementality.split_incremental_contribution_over_time(
            method="closed_form", **kwargs
        )
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)

        assert len(constructed) == 1
        mmm._clear_incrementality_evaluator_cache()
        fresh = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)
        xr.testing.assert_allclose(pipeline, fresh)
        xr.testing.assert_allclose(closed, pipeline)

    def test_rebuild_clears_the_cache(
        self, simple_fitted_mmm, simple_mmm_data, constructed
    ):
        """build_model drops the compiled evaluators, so the next call compiles again."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        mmm.build_model(simple_mmm_data["X"], simple_mmm_data["y"])
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 2

    def test_deepcopy_drops_the_cache_and_still_computes(
        self, simple_fitted_mmm, constructed
    ):
        """A deep-copied MMM compiles its own evaluator and recomputes the same increments."""
        mmm = simple_fitted_mmm
        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )
        assert len(constructed) == 1

        clone = copy.deepcopy(mmm)
        cloned = clone.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )

        assert len(constructed) == 2
        xr.testing.assert_allclose(cloned, result)

    def test_different_data_build_two_evaluators(self, simple_fitted_mmm, constructed):
        """Two Incrementality objects over different data each build their own evaluator."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        other = Incrementality(model=mmm, idata=self._idata_with_offset(mmm, 1))
        other.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 2

    def test_relabeled_data_builds_its_own_evaluator(
        self, panel_fitted_mmm, constructed
    ):
        """``constant_data`` with the same values under swapped labels is other data.

        Swapping the ``country`` labels leaves every value array byte for byte
        the same, so only the labels tell the two datasets apart, and the second
        wrapper must not lease the evaluator built for the first.
        """
        mmm = panel_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        relabeled = mmm.idata.copy()
        constant_data = relabeled["constant_data"].to_dataset()
        swapped = constant_data["country"].values[::-1]
        relabeled["constant_data"] = xr.DataTree(
            constant_data.assign_coords(country=swapped)
        )
        Incrementality(model=mmm, idata=relabeled).compute_incremental_contribution(
            frequency="all_time"
        )

        assert len(constructed) == 2

    def test_a_mutation_after_the_first_call_is_still_refused(
        self, funnel_identity_fitted_mmm
    ):
        """A pm.set_data mutation after a cached call makes the next call raise."""
        mmm = funnel_identity_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")

        model = mmm.model
        original = model["lf_budget"].get_value(borrow=False).copy()
        try:
            with model:
                pm.set_data({"lf_budget": original + 5.0})
            with pytest.raises(ValueError, match=r"'lf_budget'.*changed since"):
                mmm.incrementality.compute_incremental_contribution(
                    frequency="all_time"
                )
        finally:
            with model:
                pm.set_data({"lf_budget": original})

    def test_the_cached_evaluator_holds_only_the_variables_its_graphs_read(
        self, simple_fitted_mmm, constructed, monkeypatch
    ):
        """A cached evaluator is handed the draws it reads, not the whole subsample.

        The evaluator lives in the MMM's cache for as long as the entry survives,
        so holding the subsample it was conditioned on would pin every large
        deterministic -- ``channel_contribution`` among them -- although the
        graphs are evaluated against it, not from it.  Both the posterior it is
        built on and the one a cache hit rebinds it to are checked.
        """
        mmm = simple_fitted_mmm
        rebound = []
        real = ConditionedModel.set_posterior

        def recording(self, idata):
            rebound.append(idata)
            return real(self, idata)

        monkeypatch.setattr(ConditionedModel, "set_posterior", recording)
        for seed in (3, 4):
            mmm.incrementality.compute_incremental_contribution(
                frequency="all_time",
                num_samples=50,
                random_state=np.random.default_rng(seed),
            )

        assert len(constructed) == 1
        assert len(rebound) == 1
        read = {rv.name for rv in mmm.model.free_RVs} | set(mmm.frozen_deterministics)
        assert "channel_contribution" in mmm.idata.posterior.data_vars
        for held in (constructed[0]["posterior"], rebound[0]):
            assert set(held.data_vars) <= read
            assert "channel_contribution" not in held.data_vars
            assert held.sizes["draw"] == 50

    @pytest.mark.parametrize(
        "adstock",
        [NoAdstock(l_max=1), GeometricAdstock(l_max=4, priors={"alpha": 0.5})],
        ids=["no-adstock", "fixed-alpha"],
    )
    def test_a_graph_that_reads_no_draws_matches_the_oracle(
        self, simple_mmm_data, adstock, constructed
    ):
        """Fixed channel parameters leave the evaluator no posterior variable to read.

        The sample axis then has to come from the posterior itself, both on the
        call that builds the evaluator and on a later call that rebinds it to a
        smaller subsample, and the cached evaluator still pins no draws.
        """
        from tests.mmm.conftest import mock_fit

        mmm = MMM(
            channel_columns=["channel_1", "channel_2", "channel_3"],
            date_column="date",
            target_column="target",
            adstock=adstock,
            saturation=NoSaturation(priors={"beta": 2.0}),
        )
        mock_fit(mmm, simple_mmm_data["X"], simple_mmm_data["y"], random_seed=42)
        expected = compute_ground_truth_incremental_by_period(mmm, frequency="all_time")

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-8)

        incr = mmm.incrementality
        rebound = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=3, random_state=0
        )
        assert rebound.sizes["draw"] == 3
        # No draw enters the media response, so every draw has the same increment.
        np.testing.assert_allclose(
            rebound.values,
            np.broadcast_to(expected.isel(chain=0, draw=0).values, rebound.shape),
            rtol=1e-8,
        )
        assert len(constructed) == 1
        assert not constructed[0]["posterior"].data_vars

    @pytest.mark.parametrize(
        "failing_method",
        ["set_posterior", "evaluate_baseline", "iter_counterfactual"],
    )
    def test_a_failed_call_returns_the_evaluator_to_the_cache(
        self, simple_fitted_mmm, monkeypatch, failing_method, constructed
    ):
        """The lease ends in a ``finally``, so a raising call leaves a warm cache.

        The call after the failure is a hit: nothing is compiled again.
        """
        mmm = simple_fitted_mmm
        incr = mmm.incrementality
        # Warm the cache, so the failing call below is a hit that rebinds.
        expected = incr.compute_incremental_contribution(frequency="all_time")

        def failing(*args, **kwargs):
            raise RuntimeError("evaluation failed")

        with monkeypatch.context() as patch:
            patch.setattr(CounterfactualEvaluator, failing_method, failing)
            with pytest.raises(RuntimeError, match="evaluation failed"):
                incr.compute_incremental_contribution(frequency="all_time")

        result = incr.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 1
        xr.testing.assert_allclose(result, expected)


@pytest.fixture
def quick_thread_switching():
    """Make the GIL change hands often, so calls issued together interleave.

    A call on a mock-fit model is short enough to finish inside a default 5 ms
    slice, which would let a concurrency test pass because of the scheduler
    rather than because the calls do not share an evaluator.  The interval is
    global to the process, so it is restored.
    """
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


class TestConcurrentCalls:
    """Several threads calling incrementality on one fitted MMM at the same time."""

    @staticmethod
    def _increment(mmm, seed, num_samples):
        """One call's total incremental contribution, as a plain number."""
        return float(
            mmm.incrementality.compute_incremental_contribution(
                frequency="monthly", num_samples=num_samples, random_state=seed
            ).sum()
        )

    @pytest.mark.parametrize(
        "requests",
        [
            [(seed, 50) for seed in range(8)],
            [(seed, num_samples) for seed in range(6) for num_samples in (20, 50)],
        ],
        ids=["same-num-samples", "mixed-num-samples"],
    )
    def test_threaded_calls_return_their_own_numbers(
        self, simple_fitted_mmm, quick_thread_switching, requests
    ):
        """A call in a thread pool returns the value it returns when run alone."""
        mmm = simple_fitted_mmm
        expected = {request: self._increment(mmm, *request) for request in requests}

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                request: pool.submit(self._increment, mmm, *request)
                for request in requests
            }
            results = {request: future.result() for request, future in futures.items()}

        for request, result in results.items():
            np.testing.assert_allclose(result, expected[request], rtol=1e-8)


# ============================================================================
# The paths of an increment: direct, mediated and total
# ============================================================================
#
# The numbers are compared with an oracle that shares neither the batched
# evaluator nor ``ConditionedModel`` with the module.  The model is cloned, the
# mediator nodes are turned into inputs that hold their posterior draws, spend is
# set with ``pm.set_data`` and the response is read with
# ``sample_posterior_predictive``.  Holding the nodes is the intervention itself,
# ``do(spend := x', mediators := M(x))``, while the module gets there by leaving
# terms out of a sum.

FUNNEL_TERM = "funnel_effect_contribution"
FUNNEL_NODES = ("funnel_demand",)
"""Demand cuts every route from spend into the funnel's term, so holding it holds the term."""


class _NoDataEffect(MuEffect):
    """An effect built from the model alone, with no data of its own to set."""

    prefix: str

    def create_data(self, mmm) -> None:
        """No data of its own."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own."""


class HubEffect(_NoDataEffect):
    """Spend moves a hub and the hub moves the target: a mediator with one node.

    ``national`` sums the hub over every dimension of a panel but ``date``, so
    the node carries fewer dimensions than the model.
    """

    role: str | None = "mediator"
    units: str | None = None
    scale: float = 1.0
    is_spend: bool = False
    national: bool = False

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare the hub, under the effect's prefix as its name."""
        return IncrementalitySpec(
            role=self.role,
            mediators=(
                MediatorSpec(
                    name=self.prefix,
                    variable=f"{self.prefix}_hub",
                    units=self.units,
                    scale=self.scale,
                    is_spend=self.is_spend,
                ),
            ),
        )

    def create_effect(self, mmm):
        """Add ``beta * hub`` with ``hub`` a saturating function of total spend."""
        spend = mmm.channel_data_scaled
        summed = (
            [dim for dim in spend.dims if dim != "date"] if self.national else "channel"
        )
        hub = pmd.Deterministic(
            f"{self.prefix}_hub", pmd.math.tanh(spend.sum(dim=summed))
        )
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", beta * hub)


class DirectSynergyEffect(NegativeEffect):
    """A product of the channels' spend, declared as one more direct function of spend."""

    def incrementality_spec(self) -> IncrementalitySpec:
        """Claim the direct path."""
        return IncrementalitySpec(role="direct")


class CentredControlEffect(_NoDataEffect):
    """A control centred on its own mean over the fitted dates, inside the graph.

    It does not read spend, so it is no accounted term, and its value on a
    window is not its value on the full axis.  Compared against the full-axis
    baseline, the predictor's move on a window would be off by the difference.
    It reads ``lf_budget``, which the funnel effect registers.
    """

    def create_effect(self, mmm):
        """Add ``beta * (lf_budget - mean(lf_budget))``."""
        series = mmm.model["lf_budget"]
        beta = pmd.Normal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            beta * (series - series.mean(dim="date")),
        )


class MemoryFunnelEffect(FunnelEffect):
    """A funnel effect whose term also adds a long-memory transform of another series.

    The term is accounted, and on a window shorter than that memory it takes
    another value than on the full axis with spend unchanged.
    """

    evaluation_mode: Literal["auto", "full"] = "auto"

    def incrementality_spec(self) -> IncrementalitySpec:
        """The funnel's declaration, with the effect's evaluation mode."""
        return (
            super()
            .incrementality_spec()
            .model_copy(update={"evaluation_mode": self.evaluation_mode})
        )

    def create_effect(self, mmm):
        """Add the funnel's term plus a twelve-date adstock of ``lf_budget``."""
        funnel = super().create_effect(mmm)
        memory = _media_transformation("memory", (), 12)
        return pmd.Deterministic(
            f"{self.prefix}_total_contribution",
            funnel + memory(mmm.model["lf_budget"], dim="date"),
        )

    @property
    def contribution_var_name(self) -> str:
        """The sum of both parts is what enters the linear predictor."""
        return f"{self.prefix}_total_contribution"


def response(mmm, spend, *, held=(), var=None) -> xr.DataArray:
    """Evaluate the response, or *var*, per draw and date under *spend*.

    Nodes named in *held* keep their stored posterior draws whatever spend is.
    """
    names = [*mmm.frozen_deterministics, *held]
    model = (
        deterministics_to_flat(mmm.model, names=names) if names else mmm.model.copy()
    )
    log_link = mmm.link == LinkFunction.LOG
    name = var or ("mu_original_scale" if log_link else "mu")
    with model:
        pm.set_data({"channel_data": spend.astype(model["channel_data"].type.dtype)})
        values = pm.sample_posterior_predictive(
            mmm.idata, var_names=[name], progressbar=False
        ).posterior_predictive[name]
    if var is None and not log_link:
        values = values * mmm.incrementality.data.get_target_scale()
    return values


def moved_spend(mmm, period, channel, factor) -> np.ndarray:
    """Actual spend with *period* scaled by *factor*, for one channel or for all."""
    spend = mmm.model["channel_data"].get_value().copy()
    dates = mmm.incrementality.data.dates
    in_period = np.asarray((dates >= period[0]) & (dates <= period[1]))
    if channel is None:
        spend[in_period] = spend[in_period] * factor
    else:
        spend[in_period, ..., channel] = spend[in_period, ..., channel] * factor
    return spend


def oracle(mmm, *, frequency, factor=0.0, scope="per_channel", held=()) -> dict:
    """Total, direct and mediated increments by brute force, laid out as the module's.

    Each difference is summed over every fitted date.  The models here are
    causal filters of spend, so the difference is zero before a period and past
    its carryover, and the sum equals the module's sum over its window.
    """
    incr = mmm.incrementality
    dates = incr.data.dates
    periods = incr._create_period_groups(dates[0], dates[-1], frequency)
    channels = list(mmm.channel_columns)
    keys = range(len(channels)) if scope == "per_channel" else [None]
    factual = response(mmm, mmm.model["channel_data"].get_value())
    sign = 1.0 if factor <= 1.0 else -1.0

    stacked: dict[str, list[xr.DataArray]] = {"total": [], "direct": [], "mediated": []}
    for period in periods:
        parts: dict[str, list[xr.DataArray]] = {name: [] for name in stacked}
        for key in keys:
            spend = moved_spend(mmm, period, key, factor)
            moved = response(mmm, spend)
            moved_held = response(mmm, spend, held=held) if held else moved
            parts["total"].append(sign * (factual - moved).sum("date"))
            parts["direct"].append(sign * (factual - moved_held).sum("date"))
            parts["mediated"].append(sign * (moved_held - moved).sum("date"))
        for name, values in parts.items():
            stacked[name].append(
                xr.concat(values, dim=pd.Index(channels, name="channel"))
                if scope == "per_channel"
                else values[0]
            )
    ends = pd.DatetimeIndex([end for _, end in periods], name="date")
    return {
        name: values[0] if frequency == "all_time" else xr.concat(values, dim=ends)
        for name, values in stacked.items()
    }


def assert_matches(result: xr.DataArray, expected: xr.DataArray, rtol=1e-6) -> None:
    """Assert *result* equals *expected* per draw, whatever order the dimensions are in.

    The ``complete`` mark of either side is left out of the comparison.
    """
    result = result.drop_vars("complete", errors="ignore")
    expected = expected.drop_vars("complete", errors="ignore")
    scale = float(np.abs(expected).max())
    xr.testing.assert_allclose(
        result, expected.transpose(*result.dims), rtol=rtol, atol=1e-9 * scale
    )


@pytest.fixture(scope="module")
def two_mediators_declared_mmm(funnel_mmm_data):
    """Log-link funnel MMM with a second mediator effect that has its own hub."""
    return _build_funnel_mmm(
        funnel_mmm_data,
        link="log",
        effects=[_funnel_effect(), HubEffect(prefix="halo")],
    )


@pytest.fixture(scope="module")
def direct_synergy_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM whose one effect is declared as a direct function of spend."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, DirectSynergyEffect(prefix="synergy"), link="identity"
    )


class TestDirectAndMediated:
    """The two parts of a total, against the intervention that defines them."""

    @pytest.mark.parametrize(
        "fixture_name, frequency, factor",
        [
            ("funnel_log_link_fitted_mmm", "monthly", 0.0),
            ("funnel_log_link_fitted_mmm", "all_time", 1.01),
            ("funnel_identity_fitted_mmm", "all_time", 0.5),
        ],
    )
    def test_the_decomposition_matches_holding_the_mediator(
        self, request, fixture_name, frequency, factor
    ):
        """``direct`` is the response with spend moved and demand where it was.

        Checked per draw, period and channel, under both links, when spend is
        removed, cut in half and raised.  The factor above one pins the sign:
        the result is then counterfactual minus actual.
        """
        mmm = request.getfixturevalue(fixture_name)

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency=frequency, counterfactual_spend_factor=factor
        )

        expected = oracle(mmm, frequency=frequency, factor=factor, held=FUNNEL_NODES)
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        xr.testing.assert_allclose(
            parts["direct"] + parts["mediated"], parts["total"], rtol=1e-9
        )
        assert float(np.abs(parts["mediated"]).max()) > 1e-3 * float(
            np.abs(parts["total"]).max()
        )

    def test_the_joint_scope_moves_every_channel_at_once(
        self, funnel_log_link_fitted_mmm
    ):
        """One number for every channel moved at once, with the same two parts."""
        mmm = funnel_log_link_fitted_mmm

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="all_time", scope="joint"
        )

        expected = oracle(mmm, frequency="all_time", scope="joint", held=FUNNEL_NODES)
        assert "channel" not in parts["direct"].dims
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])

    def test_every_mediator_effect_is_held(self, two_mediators_declared_mmm):
        """``direct`` holds the nodes of both effects, and its label lists both terms."""
        mmm = two_mediators_declared_mmm

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="all_time"
        )

        expected = oracle(mmm, frequency="all_time", held=(*FUNNEL_NODES, "halo_hub"))
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        assert EstimandLabel.read(parts["direct"]).held == (
            FUNNEL_TERM,
            "halo_effect_contribution",
        )

    def test_under_an_additive_link_direct_is_the_channel_contribution(
        self, funnel_identity_fitted_mmm
    ):
        """What the notebooks assemble by hand is right under the identity link.

        Removing a channel removes its contribution, and with the mediators
        held nothing else moves, so the response drops by exactly that.
        """
        mmm = funnel_identity_fitted_mmm

        direct = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", paths="direct"
        )

        stored = mmm.idata.posterior["channel_contribution_original_scale"]
        xr.testing.assert_allclose(
            direct, stored.sum("date").transpose(*direct.dims), rtol=1e-8
        )


class TestPathsOnThePublicMethods:
    """``paths=`` on the increments and the ratios, and what each result says of itself."""

    @pytest.mark.parametrize(
        "method, scope, paths",
        [
            ("compute_incremental_contribution", "per_channel", "direct"),
            ("compute_joint_incremental_contribution", "joint", "mediated"),
        ],
    )
    def test_an_increment_is_the_decomposition_s_variable(
        self, funnel_log_link_fitted_mmm, method, scope, paths
    ):
        """Asking for one part alone gives the number and the label the decomposition gives."""
        incr = funnel_log_link_fitted_mmm.incrementality

        alone = getattr(incr, method)(frequency="monthly", paths=paths)
        together = incr.decompose_incremental_contribution(
            frequency="monthly", scope=scope
        )

        xr.testing.assert_allclose(alone, together[paths], rtol=1e-12)
        label = EstimandLabel.read(alone)
        assert label == EstimandLabel.read(together[paths])
        assert (label.scope, label.held, label.held_at) == (
            scope,
            (FUNNEL_TERM,),
            "factual",
        )

    def test_each_ratio_divides_the_part_by_its_own_spend(
        self, funnel_log_link_fitted_mmm
    ):
        """The ratio methods keep their own denominators, the marginal one included."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = incr._aggregate_spend("all_time")
        direct = incr.compute_incremental_contribution(
            frequency="all_time", paths="direct"
        )
        mediated = incr.compute_incremental_contribution(
            frequency="all_time", paths="mediated", counterfactual_spend_factor=1.05
        )

        roas = incr.contribution_over_spend(frequency="all_time", paths="direct")
        cac = incr.spend_over_contribution(frequency="all_time", paths="direct")
        marginal = incr.marginal_contribution_over_spend(
            frequency="all_time", spend_increase_pct=0.05, paths="mediated"
        )

        xr.testing.assert_allclose(roas, direct / spend, rtol=1e-12)
        xr.testing.assert_allclose(
            cac, (spend / direct).transpose(*cac.dims), rtol=1e-12
        )
        xr.testing.assert_allclose(marginal, mediated / (0.05 * spend), rtol=1e-12)
        assert EstimandLabel.read(roas).definition == (
            "[Y(x) - Y(x', M(x))] / [S(x) - S(x')]"
        )
        assert EstimandLabel.read(marginal).definition == (
            "[Y(x') - Y(x', M(x))] / [S(x') - S(x)]"
        )

    @pytest.mark.parametrize(
        "call, complaint",
        [
            pytest.param(
                lambda incr: incr.compute_incremental_contribution(
                    frequency="all_time", paths="indirect"
                ),
                "paths must be one of",
                id="an unknown path",
            ),
            pytest.param(
                lambda incr: incr.decompose_incremental_contribution(
                    frequency="all_time", scope="each"
                ),
                "scope must be one of",
                id="an unknown scope",
            ),
            pytest.param(
                lambda incr: incr.spend_over_contribution(
                    frequency="all_time", paths="mediated"
                ),
                "paths='mediated'",
                id="spend over a mediated share, which can be zero",
            ),
            pytest.param(
                lambda incr: incr.compute_incremental_contribution(
                    frequency="all_time", counterfactual_spend_factor=float("inf")
                ),
                "counterfactual_spend_factor",
                id="an infinite spend factor",
            ),
            pytest.param(
                lambda incr: incr.marginal_contribution_over_spend(
                    frequency="all_time", spend_increase_pct=1e-20
                ),
                "too small to change spend",
                id="an increase too small to change spend",
            ),
            pytest.param(
                lambda incr: incr.decompose_incremental_contribution(
                    frequency="monthly", start_date="2023-01-31", end_date="2023-01-31"
                ),
                "No fitted date",
                id="a range that holds no fitted date",
            ),
        ],
    )
    def test_a_request_that_makes_no_sense_is_refused(
        self, funnel_log_link_fitted_mmm, call, complaint
    ):
        """Each refusal names what is wrong with the request."""
        with pytest.raises(ValueError, match=complaint):
            call(funnel_log_link_fitted_mmm.incrementality)


class TestNothingToHold:
    """Models without a mediator answer every path, so one loop covers them all."""

    @pytest.mark.parametrize(
        "fixture_name", ["direct_synergy_fitted_mmm", "simple_fitted_mmm"]
    )
    def test_direct_is_the_total_and_mediated_is_zero(self, request, fixture_name):
        """A direct effect only, or no effect at all: nothing is on the mediated path."""
        incr = request.getfixturevalue(fixture_name).incrementality

        total = incr.compute_incremental_contribution(frequency="monthly")
        parts = incr.decompose_incremental_contribution(frequency="monthly")

        for path in ("total", "direct"):
            xr.testing.assert_allclose(parts[path], total, rtol=1e-12)
        assert not parts["mediated"].any()
        label = EstimandLabel.read(parts["mediated"])
        assert (label.held, label.held_at) == ((), "factual")
        assert label.accounting_verified is True

    def test_an_effect_with_no_role_is_refused_and_its_total_is_not(
        self, negative_effect_fitted_mmm
    ):
        """Opting in to totals does not say which path a term is on."""
        incr = negative_effect_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="NegativeEffect"):
            incr.compute_incremental_contribution(frequency="all_time", paths="direct")
        with pytest.raises(NotImplementedError, match="NegativeEffect"):
            incr.decompose_incremental_contribution(frequency="all_time")
        assert (
            incr.compute_incremental_contribution(frequency="all_time").notnull().all()
        )


def no_probe_data(funnel_mmm_data) -> dict:
    """Funnel data whose second channel spends on the last date alone.

    No interior date has every channel spending, so no probe can be placed.
    """
    data = {key: value.copy(deep=True) for key, value in funnel_mmm_data.items()}
    media = data["X"]["media"].values
    media[:-1, 1] = 0.0
    data["X_df"]["channel_2"] = media[:, 1]
    return data


@pytest.fixture(scope="module")
def no_probe_funnel_mmm(funnel_mmm_data):
    """Log-link funnel MMM on which no probe can be placed."""
    return _build_funnel_mmm(no_probe_data(funnel_mmm_data), link="log")


class TestDefaultTotal:
    """A request that names no path returns the total, with a label on it."""

    def test_a_total_reads_no_role_and_no_node(self, funnel_mmm_data):
        """A spec that only a path request would read is never asked for.

        The effect does not read spend, so a total skips it without calling
        ``incrementality_spec``.  The requests that list mediator nodes do call
        it, and its error is theirs.
        """

        class Unreadable(CentredControlEffect):
            def create_effect(self, mmm):
                beta = pmd.Normal(f"{self.prefix}_beta", sigma=1.0)
                return pmd.Deterministic(
                    f"{self.prefix}_effect_contribution", beta * mmm.model["lf_budget"]
                )

            def incrementality_spec(self):
                raise RuntimeError("this spec was not meant to be read")

        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(), Unreadable(prefix="plain")],
        )
        incr = mmm.incrementality

        assert (
            incr.compute_incremental_contribution(frequency="all_time").notnull().all()
        )
        with pytest.raises(RuntimeError, match="not meant to be read"):
            incr.compute_incremental_contribution(frequency="all_time", paths="direct")

    def test_a_total_the_probe_could_not_check_says_so(
        self, funnel_mmm_data, monkeypatch
    ):
        """``accounting_verified`` is false only under the warning that says why."""
        mmm = _build_funnel_mmm(funnel_mmm_data, link="log")
        monkeypatch.setattr(type(mmm), "frozen_deterministics", ["mu"])

        with pytest.warns(UserWarning, match="could not be recovered"):
            total = mmm.incrementality.compute_incremental_contribution(
                frequency="all_time"
            )

        assert EstimandLabel.read(total).accounting_verified is False

    def test_a_model_without_effects_has_no_accounting_left_open(self, funnel_mmm_data):
        """Spend reaches its mean through ``channel_contribution`` alone.

        Where no probe can be placed its total is warned that the reach was
        not measured, and neither the warning nor the label says the
        accounting is unverified.
        """
        data = no_probe_data(funnel_mmm_data)
        mmm = _build_funnel_mmm(data, link="log", effects=[])

        with pytest.warns(UserWarning, match="could not be measured") as caught:
            total = mmm.incrementality.compute_incremental_contribution(
                frequency="monthly"
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        assert EstimandLabel.read(total).accounting_verified is True


class TestAccountingOnRows:
    """A path request checks, on its own rows, that its terms carry the whole move."""

    def test_a_term_that_does_not_read_spend_may_differ_on_a_window(
        self, funnel_mmm_data
    ):
        """The predictor is compared with itself on the same window.

        A control centred on its date mean takes another value on a window.
        It cancels between a perturbed row and the factual row of the same
        window, which the full-axis baseline could not make it do.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(), CentredControlEffect(prefix="centred")],
        )

        direct = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", paths="direct"
        )

        expected = oracle(mmm, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(direct, expected["direct"])

    def test_an_accounted_term_that_differs_on_a_window_is_named(self, funnel_mmm_data):
        """On a window the term moves without spend moving, and the refusal names it.

        The fix it names works: declared as needing the full axis, the same
        effect is answered, and matches the intervention.
        """
        windowed = _build_funnel_mmm(
            funnel_mmm_data, link="log", effects=[_funnel_effect(MemoryFunnelEffect)]
        )
        full = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )

        with pytest.raises(
            ValueError, match=r"(?s)'funnel_total_contribution'.*evaluation_mode='full'"
        ):
            windowed.incrementality.compute_incremental_contribution(
                frequency="monthly", paths="direct"
            )
        direct = full.incrementality.compute_incremental_contribution(
            frequency="monthly", paths="direct"
        )

        expected = oracle(full, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(direct, expected["direct"])

    def test_a_windowed_total_that_differs_on_a_window_is_named(self, funnel_mmm_data):
        """A default total also refuses an accounted term with a window artefact.

        The fix it names works: declared with ``evaluation_mode='full'``, the
        total matches the intervention on the full date axis.
        """
        windowed = _build_funnel_mmm(
            funnel_mmm_data,
            link="identity",
            effects=[_funnel_effect(MemoryFunnelEffect)],
        )
        full = _build_funnel_mmm(
            funnel_mmm_data,
            link="identity",
            effects=[
                _funnel_effect(MemoryFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )

        with pytest.raises(
            ValueError, match=r"(?s)'funnel_total_contribution'.*evaluation_mode='full'"
        ):
            windowed.incrementality.compute_incremental_contribution(
                frequency="monthly"
            )
        total = full.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )

        expected = oracle(full, frequency="monthly")
        assert_matches(total, expected["total"])

    def test_a_model_the_probe_cannot_place_is_still_checked(self, no_probe_funnel_mmm):
        """The rows need no probe, so a path is verified where a total is not.

        Both are warned that the reach could not be measured.  Only the total
        is told that its accounting goes unverified.
        """
        incr = no_probe_funnel_mmm.incrementality

        with pytest.warns(UserWarning, match="goes unverified"):
            total = incr.compute_incremental_contribution(frequency="monthly")
        with pytest.warns(UserWarning, match="could not be measured") as caught:
            direct = incr.compute_incremental_contribution(
                frequency="monthly", paths="direct"
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        assert EstimandLabel.read(total).accounting_verified is False
        assert EstimandLabel.read(direct).accounting_verified is True

    def test_a_path_the_terms_do_not_carry_is_refused_on_the_rows(
        self, funnel_mmm_data
    ):
        """Without a probe a total answers with a warning; a path request raises.

        The effect adds its term to the predictor twice and reports it once, so
        half of the mediated move is in no accounted term.
        """

        class HalfReportedFunnelEffect(FunnelEffect):
            def create_effect(self, mmm):
                reported = super().create_effect(mmm)
                return 2.0 * reported

        mmm = _build_funnel_mmm(
            no_probe_data(funnel_mmm_data),
            link="log",
            effects=[_funnel_effect(HalfReportedFunnelEffect)],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(NotImplementedError, match="Some path from spend"):
                mmm.incrementality.compute_incremental_contribution(
                    frequency="monthly", paths="direct"
                )

    def test_a_frozen_predictor_leaves_nothing_to_check_against(
        self, funnel_mmm_data, monkeypatch
    ):
        """A path is never returned unverified, so the request is refused."""
        mmm = _build_funnel_mmm(funnel_mmm_data, link="log")
        monkeypatch.setattr(type(mmm), "frozen_deterministics", ["mu"])

        with pytest.raises(NotImplementedError, match="linear predictor"):
            mmm.incrementality.compute_incremental_contribution(
                frequency="all_time", paths="direct"
            )

    @pytest.mark.parametrize(
        "offsets, named",
        [
            pytest.param(
                {"channel_contribution": 0.0, "f": 1.0},
                ["f"],
                id="the term off by more than the tolerance",
            ),
            pytest.param(
                {"channel_contribution": 0.9, "f": 1.0},
                ["channel_contribution", "f"],
                id="every such term, in order",
            ),
            pytest.param(
                {"channel_contribution": 0.2, "f": 0.4},
                ["f"],
                id="none on its own: the one off most",
            ),
        ],
    )
    def test_the_terms_off_on_a_window_are_named(self, offsets, named):
        """The refusal names the terms to declare ``evaluation_mode='full'`` for."""
        baseline = {name: np.zeros((2, 3)) for name in offsets}
        factual = {name: np.full((2, 3), offset) for name, offset in offsets.items()}

        found = Incrementality._terms_off_on_window(
            factual, baseline, accounted=list(offsets), atol=0.5
        )

        assert found == named


class TestTheDecomposition:
    """The three paths and the spend change, from one evaluation on one set of draws."""

    def test_every_variable_is_computed_on_the_same_draws(
        self, funnel_log_link_fitted_mmm
    ):
        """A ``Generator`` is consumed once, so the parts add up draw for draw."""
        parts = funnel_log_link_fitted_mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly", num_samples=8, random_state=np.random.default_rng(3)
        )

        assert parts["total"].sizes["draw"] == 8
        xr.testing.assert_allclose(
            parts["direct"] + parts["mediated"], parts["total"], rtol=1e-9
        )
        assert parts.attrs == {}
        assert {
            name: EstimandLabel.read(parts[name]).quantity for name in parts.data_vars
        } == {
            "total": "incremental_contribution",
            "direct": "incremental_contribution",
            "mediated": "incremental_contribution",
            "spend_change": "spend_change",
        }

    @pytest.mark.parametrize(
        "scope, factor, share", [("per_channel", 1.01, 0.01), ("joint", 0.5, 0.5)]
    )
    def test_spend_change_is_the_spend_the_counterfactual_moves(
        self, funnel_log_link_fitted_mmm, factor, share, scope
    ):
        """The denominator of any ratio of the parts, on the same periods."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = incr._aggregate_spend("monthly")

        parts = incr.decompose_incremental_contribution(
            frequency="monthly", counterfactual_spend_factor=factor, scope=scope
        )

        expected = share * (spend if scope == "per_channel" else spend.sum("channel"))
        xr.testing.assert_allclose(parts["spend_change"], expected, rtol=1e-9)
        assert "chain" not in parts["spend_change"].dims
        label = EstimandLabel.read(parts["spend_change"])
        assert label.definition == ("S(x') - S(x)" if factor > 1 else "S(x) - S(x')")

    def test_a_ratio_of_the_parts_is_the_ratio_method(self, funnel_log_link_fitted_mmm):
        """Arithmetic on one result reproduces a ratio, to rounding."""
        incr = funnel_log_link_fitted_mmm.incrementality

        parts = incr.decompose_incremental_contribution(frequency="all_time")
        roas = incr.contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(
            parts["total"] / parts["spend_change"], roas, rtol=1e-9
        )


# ============================================================================
# The movement of mediator nodes, and the spend a counterfactual induces
# ============================================================================
#
# A movement is compared with the node itself, read with
# ``sample_posterior_predictive`` under actual spend and under the
# counterfactual.

LF_SPEND = "funnel_lf_spend"
DEMAND = "funnel_demand"


class IndicatorEffect(_NoDataEffect):
    """An effect that measures a spend-driven indicator and adds nothing spend moves.

    Its term does not read spend, so the model stays separable: one
    all-channels counterfactual serves every channel's contribution.  The
    indicator has no column per channel, so its movement cannot be read that
    way.  With ``memory`` it also remembers a series of its own over twelve
    dates, so on a shorter window it takes another value than on the full
    date axis with spend unchanged, which only ``evaluation_mode`` can fix.
    ``carryover_lags`` is the effect's ``additional_carryover_lags``, which
    no reach reconciles, since its term does not read spend.
    """

    memory: bool = False
    evaluation_mode: Literal["auto", "full"] = "auto"
    carryover_lags: int | None = None

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare the indicator, reported in searches."""
        return IncrementalitySpec(
            additional_carryover_lags=self.carryover_lags,
            evaluation_mode=self.evaluation_mode,
            mediators=(
                MediatorSpec(
                    name="searches",
                    variable=f"{self.prefix}_searches",
                    units="searches",
                    scale=250.0,
                    is_spend=False,
                ),
            ),
        )

    def create_effect(self, mmm):
        """Register the indicator and add a constant level."""
        n_dates = len(mmm.model.coords["date"])
        searches = pmd.math.tanh(mmm.channel_data_scaled.sum(dim="channel"))
        if self.memory:
            organic = pmd.Data(
                f"{self.prefix}_organic",
                1.0 + 0.5 * np.sin(np.arange(n_dates)),
                dims="date",
            )
            memory = _media_transformation("memory", (), 12)
            searches = searches + memory(organic, dim="date")
        pmd.Deterministic(f"{self.prefix}_searches", searches)
        level = pmd.Normal(f"{self.prefix}_level", sigma=0.1)
        ones = pmd.Data(f"{self.prefix}_ones", np.ones(n_dates), dims="date")
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", level * ones)


class TwoHubsEffect(_NoDataEffect):
    """A mediator with a hub that can be reported and one that cannot.

    The second hub keeps the ``channel`` dimension, and a movement per channel
    of a node that already has one would have two meanings.
    """

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare both hubs."""
        return IncrementalitySpec(
            role="mediator",
            mediators=(
                MediatorSpec(name="pooled", variable=f"{self.prefix}_pooled"),
                MediatorSpec(name="split", variable=f"{self.prefix}_split"),
            ),
        )

    def create_effect(self, mmm):
        """Add both hubs, each with its own coefficient."""
        spend = mmm.channel_data_scaled
        pooled = pmd.Deterministic(
            f"{self.prefix}_pooled", pmd.math.tanh(spend.sum(dim="channel"))
        )
        split = pmd.Deterministic(f"{self.prefix}_split", pmd.math.tanh(spend))
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            beta * (pooled + split.sum(dim="channel")),
        )


class ShrinkingHubEffect(HubEffect):
    """A spend mediator that more channel spend makes smaller, by a lot."""

    def create_effect(self, mmm):
        """Add ``beta * hub`` with a hub that falls steeply with spend."""
        spend = mmm.channel_data_scaled.sum(dim="channel")
        hub = pmd.Deterministic(f"{self.prefix}_hub", -1e3 * pmd.math.tanh(spend))
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1e-3)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", beta * hub)


class MemoryNodeFunnelEffect(FunnelEffect):
    """A funnel effect with one more declared node, which remembers another series.

    The node adds a twelve-date adstock of ``lf_budget`` to demand.  On a window
    shorter than that memory it takes another value than on the full date axis
    with spend unchanged.
    """

    evaluation_mode: Literal["auto", "full"] = "auto"

    def incrementality_spec(self) -> IncrementalitySpec:
        """Add the node and the effect's evaluation mode to the funnel's declaration."""
        spec = super().incrementality_spec()
        index = MediatorSpec(name="index", variable=f"{self.prefix}_index")
        return spec.model_copy(
            update={
                "mediators": (*spec.mediators, index),
                "evaluation_mode": self.evaluation_mode,
            }
        )

    def create_effect(self, mmm):
        """Register the node next to the funnel's term."""
        term = super().create_effect(mmm)
        memory = _media_transformation("memory", (), 12)
        pmd.Deterministic(
            f"{self.prefix}_index",
            mmm.model[f"{self.prefix}_demand"]
            + memory(mmm.model["lf_budget"], dim="date"),
        )
        return term


class IndexedHubEffect(_NoDataEffect):
    """A hub, and a second node that scales it by a series written into the graph.

    The series is a constant as long as the date axis and not ``pm.Data``, so
    the node cannot be evaluated on a window.
    """

    def incrementality_spec(self) -> IncrementalitySpec:
        """Declare the hub and the node built on it."""
        return IncrementalitySpec(
            role="mediator",
            mediators=(
                MediatorSpec(name="hub", variable=f"{self.prefix}_hub"),
                MediatorSpec(name="index", variable=f"{self.prefix}_index"),
            ),
        )

    def create_effect(self, mmm):
        """Add ``beta * hub`` and register the hub times the constant series."""
        spend = mmm.channel_data_scaled.sum(dim="channel")
        hub = pmd.Deterministic(f"{self.prefix}_hub", pmd.math.tanh(spend))
        n_dates = len(mmm.model.coords["date"])
        series = pmd.as_xtensor(1.0 + 0.1 * np.arange(n_dates), dims=("date",))
        pmd.Deterministic(f"{self.prefix}_index", hub * series)
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", beta * hub)


def movement_oracle(
    mmm, variable, *, frequency, factor=0.0, scope="per_channel", scale=1.0
) -> xr.DataArray:
    """The node's movement by brute force, laid out as the module's."""
    incr = mmm.incrementality
    dates = incr.data.dates
    periods = incr._create_period_groups(dates[0], dates[-1], frequency)
    channels = list(mmm.channel_columns)
    keys = range(len(channels)) if scope == "per_channel" else [None]
    factual = response(mmm, mmm.model["channel_data"].get_value(), var=variable)
    sign = scale if factor <= 1.0 else -scale

    stacked = []
    for period in periods:
        moves = [
            sign
            * (
                factual
                - response(mmm, moved_spend(mmm, period, key, factor), var=variable)
            ).sum("date")
            for key in keys
        ]
        stacked.append(
            xr.concat(moves, dim=pd.Index(channels, name="channel"))
            if scope == "per_channel"
            else moves[0]
        )
    if frequency == "all_time":
        return stacked[0]
    ends = pd.DatetimeIndex([end for _, end in periods], name="date")
    return xr.concat(stacked, dim=ends)


def expected_complete(mmm, frequency, max_lag) -> list[bool]:
    """Per period, whether its last spend date plus *max_lag* dates is still fitted."""
    incr = mmm.incrementality
    dates = incr.data.dates
    periods = incr._create_period_groups(dates[0], dates[-1], frequency)
    step = dates[1] - dates[0]
    return [
        bool(dates[dates <= end][-1] + max_lag * step <= dates[-1])
        for _, end in periods
    ]


@pytest.fixture(scope="module")
def indicator_fitted_mmm(funnel_mmm_data):
    """Separable identity-link MMM with a measurement-only node."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, IndicatorEffect(prefix="ind"), link="identity"
    )


@pytest.fixture(scope="module")
def scaled_hub_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM whose hub is reported in impressions, 250 per model unit."""
    return _build_simple_effect_mmm(
        funnel_mmm_data,
        HubEffect(prefix="halo", units="impressions", scale=250.0),
        link="identity",
    )


@pytest.fixture(scope="module")
def two_hubs_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM with one reportable hub and one that keeps ``channel``."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, TwoHubsEffect(prefix="two"), link="identity"
    )


def _panel_mmm(panel_mmm_data, *effects) -> MMM:
    """Mock-fitted panel MMM over two countries carrying *effects*."""
    X = panel_mmm_data["X"].copy()
    for column in X.columns[X.columns.str.startswith("channel_")]:
        X[column] = X[column].astype(np.float64)
    mmm = MMM(
        channel_columns=["channel_1", "channel_2"],
        date_column="date",
        target_column="target",
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mock_fit(mmm, X, panel_mmm_data["y"], random_seed=fit_seed)
    return mmm


@pytest.fixture(scope="module")
def panel_hubs_fitted_mmm(panel_mmm_data):
    """Panel MMM with a spend hub per country and a national one."""
    return _panel_mmm(
        panel_mmm_data,
        HubEffect(prefix="local", units="USD", is_spend=True),
        HubEffect(prefix="national", units="USD", is_spend=True, national=True),
    )


class TestIncrementalMediator:
    """How far a spend counterfactual moves a declared node, in its reported units."""

    @pytest.mark.parametrize(
        "frequency, scope, factor",
        [
            ("all_time", "per_channel", 0.0),
            ("monthly", "joint", 0.0),
            ("all_time", "per_channel", 1.5),
        ],
    )
    def test_a_movement_is_the_node_under_the_counterfactual(
        self, funnel_log_link_fitted_mmm, frequency, scope, factor
    ):
        """Summed over each period's evaluated dates, per channel or for all at once.

        More spend makes more demand in this model, so the movement is positive
        whichever way spend is moved: above a factor of one it is counterfactual
        minus actual.
        """
        mmm = funnel_log_link_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(
            frequency=frequency,
            scope=scope,
            counterfactual_spend_factor=factor,
            mediators=[LF_SPEND],
        )

        expected = movement_oracle(
            mmm, LF_SPEND, frequency=frequency, factor=factor, scope=scope
        )
        assert list(moved.data_vars) == [LF_SPEND]
        assert_matches(moved[LF_SPEND], expected)
        assert (moved[LF_SPEND] > 0).all()

    def test_every_readable_mediator_is_reported_by_default(
        self, funnel_log_link_fitted_mmm
    ):
        """One variable per declared node, each saying which node it is."""
        moved = funnel_log_link_fitted_mmm.incrementality.compute_incremental_mediator(
            frequency="all_time"
        )

        assert set(moved.data_vars) == {DEMAND, LF_SPEND}
        assert moved.attrs == {}
        label = EstimandLabel.read(moved[LF_SPEND])
        assert label.quantity == "incremental_mediator"
        assert (label.mediator, label.variable) == (LF_SPEND, LF_SPEND)
        assert (label.units, label.is_spend) == ("USD", True)
        assert (label.paths, label.central_tendency) == (None, None)
        assert label.definition == "M(x) - M(x')"
        assert EstimandLabel.read(moved[DEMAND]).is_spend is False

    def test_a_movement_is_in_the_reported_units(self, scaled_hub_fitted_mmm):
        """The declared scale converts model units before anything is summed."""
        mmm = scaled_hub_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="monthly")

        expected = movement_oracle(mmm, "halo_hub", frequency="monthly", scale=250.0)
        assert_matches(moved["halo"], expected)
        assert EstimandLabel.read(moved["halo"]).units == "impressions"

    def test_a_separable_model_still_moves_one_channel_at_a_time(
        self, indicator_fitted_mmm
    ):
        """A node has no column per channel, so each channel gets its own row.

        Read off the one all-channels counterfactual a separable model
        evaluates, every channel would be given the joint movement.
        """
        mmm = indicator_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="all_time")

        expected = movement_oracle(
            mmm, "ind_searches", frequency="all_time", scale=250.0
        )
        assert_matches(moved["searches"], expected)
        per_channel = moved["searches"].mean(("chain", "draw"))
        assert not np.isclose(per_channel[0], per_channel[1], rtol=1e-3)

    def test_a_node_keeps_its_own_dimensions(self, panel_hubs_fitted_mmm):
        """A national node in a panel model has no ``country`` to report."""
        mmm = panel_hubs_fitted_mmm

        moved = mmm.incrementality.compute_incremental_mediator(frequency="all_time")

        assert moved["national"].dims == ("chain", "draw", "channel")
        assert moved["local"].dims == ("chain", "draw", "channel", "country")
        for name in ("national", "local"):
            assert_matches(
                moved[name],
                movement_oracle(mmm, f"{name}_hub", frequency="all_time"),
            )

    def test_periods_the_data_cuts_short_are_marked(self, funnel_log_link_fitted_mmm):
        """``complete`` is false where a node's carryover runs past the fitted dates.

        Lower-funnel spend follows the model's adstock, whose kernel covers
        ``FUNNEL_L_MAX`` dates.  Only the last month's spend still moves it
        after the data ends.
        """
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        reach = FUNNEL_L_MAX - 1

        monthly = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )
        without = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND], include_carryover=False
        )
        all_time = incr.compute_incremental_mediator(
            frequency="all_time", mediators=[LF_SPEND]
        )

        assert monthly[LF_SPEND]["complete"].dims == ("date",)
        assert monthly[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", reach
        )
        assert monthly[LF_SPEND]["complete"].values.tolist() == [True] * 5 + [False]
        assert without[LF_SPEND]["complete"].all()
        assert all_time[LF_SPEND]["complete"].item() is False

    @pytest.mark.parametrize(
        ("mode", "l_max"),
        [
            (ConvMode.Before, FUNNEL_L_MAX),
            (ConvMode.Before, 1),
            (ConvMode.Overlap, 1),
            (ConvMode.Overlap, 2),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("link", ["identity", "log"])
    def test_a_non_after_period_sums_the_forward_carryover_of_an_effect(
        self, funnel_mmm_data, link, mode, l_max
    ):
        """Under a non-``After`` adstock a period sums every date after its end.

        The model's own kernel moves at most ``l_max // 2`` dates after the
        spend, but the funnel's second adstock carries lower-funnel spend
        further.  The total, both paths and the movement match the brute-force
        difference over every fitted date, and only the periods the data cuts
        short are marked.  With ``Before`` and ``l_max=1``, or ``Overlap`` and
        ``l_max`` up to 2, the kernel moves no date before the spend, which the
        probe alone would evaluate on a window.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data, link=link, l_max=l_max, adstock_mode=mode
        )
        incr = mmm.incrementality

        total = incr.compute_incremental_contribution(frequency="monthly")
        parts = incr.decompose_incremental_contribution(frequency="monthly")
        moved = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )

        expected = oracle(mmm, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(total, expected["total"])
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        assert_matches(
            moved[LF_SPEND], movement_oracle(mmm, LF_SPEND, frequency="monthly")
        )
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", FUNNEL_L_MAX - 1
        )

    @pytest.mark.parametrize(
        ("mode", "l_max"), [(ConvMode.Before, 1), (ConvMode.Overlap, 2)], ids=str
    )
    def test_a_full_axis_split_keeps_the_horizon_the_probe_measured(
        self, funnel_mmm_data, mode, l_max
    ):
        """Full-axis evaluation of a non-``After`` model keeps the measured horizon.

        The kernel moves no date before the spend and the probe bounds the
        funnel's carryover, so the split reports the horizon and the unobserved
        tail of the ``After`` model with ``l_max=1``, which stays on a window.
        """

        def split(adstock_mode, adstock_l_max):
            mmm = _build_funnel_mmm(
                funnel_mmm_data,
                link="identity",
                l_max=adstock_l_max,
                adstock_mode=adstock_mode,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return mmm.incrementality.split_incremental_contribution_over_time(
                    frequency="monthly"
                )

        matrix = split(mode, l_max)
        reference = split(ConvMode.After, 1)

        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert json.loads(reference.attrs["assumptions"])["evaluation"] == "window"
        assert matrix.attrs["effective_horizon"] == reference.attrs["effective_horizon"]
        np.testing.assert_array_equal(
            matrix.coords["observed"].values, reference.coords["observed"].values
        )
        assert not bool(matrix.coords["observed"].all())
        notes = json.loads(matrix.attrs["warnings"])
        assert not any("could not bound" in note for note in notes)

    def test_a_full_axis_split_keeps_the_lags_the_probe_bounded(self, funnel_mmm_data):
        """Where the probe cannot bound the reach, the tail keeps the lags it did bound.

        ``Before`` with ``l_max=3`` moves dates before the spend, so
        ``channel_contribution`` is full-axis and no horizon is reported.  The
        probe still bounds the funnel effect's reach, 4 lags after the
        spend.  The tail past the data is those 4 lags, not the kernel's 0
        trailing lags under ``Before``.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data, link="identity", l_max=3, adstock_mode=ConvMode.Before
        )
        reach = measure_reach(mmm)
        assert reach["channel_contribution"].requires_full_axis
        assert not reach["funnel_effect_contribution"].requires_full_axis
        tail = reach["funnel_effect_contribution"].max_lag
        assert tail == 4

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly"
            )

        dates = mmm.incrementality.data.dates
        assert json.loads(matrix.attrs["assumptions"])["evaluation"] == "full_axis"
        assert "effective_horizon" not in matrix.attrs
        observed = matrix.coords["observed"]
        # June's last spend is the last fitted date, so all 4 lags are past it.
        assert int((~observed.isel(spend_date=-1)).sum()) == tail
        last = pd.Timestamp(matrix.realization_date.values[-1])
        assert last == dates[-1] + pd.Timedelta(weeks=tail)
        assert bool(matrix.where(~observed).isnull().all())
        notes = json.loads(matrix.attrs["warnings"])
        assert any("runs past the end" in note for note in notes)

    def test_a_full_axis_node_does_not_set_the_tail(self, funnel_mmm_data):
        """A node whose reach the probe could not bound is left out of the tail.

        The global effect normalizes over the whole axis, so its lag only says
        the axis ended first.  The funnel effect stops 4 lags after the spend,
        past the kernel's 2 trailing lags, and those 4 lags set the tail.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="identity",
            effects=[_funnel_effect(), GlobalNormalizationEffect(prefix="global")],
        )
        reach = measure_reach(mmm)
        assert reach["global_effect_contribution"].requires_full_axis
        assert not reach["funnel_effect_contribution"].requires_full_axis
        assert reach["funnel_effect_contribution"].max_lag == 4
        assert mmm.adstock.l_max - 1 == 2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )

        observed = matrix.coords["observed"]
        assert int((~observed.isel(spend_date=-1)).sum()) == 4

    def test_a_date_reduction_that_stops_moving_early_does_not_set_the_tail(
        self, funnel_mmm_data
    ):
        """A node that reduces over ``date`` is no carryover bound, even short of the end.

        With no spend in the last 6 weeks, normalizing spend by its date-mean
        moves nothing there, so the effect's last moved date falls short of the
        axis end.  That lag is not carryover, so the tail stays the kernel's 2
        trailing lags past the last date.
        """
        X_df = funnel_mmm_data["X_df"].copy()
        X_df.loc[X_df.index[-6:], ["channel_1", "channel_2"]] = 0.0
        mmm = _build_simple_effect_mmm(
            {**funnel_mmm_data, "X_df": X_df},
            GlobalNormalizationEffect(prefix="global"),
            link="identity",
        )
        probe, _, effects = build_spend_probe(mmm)
        (probe_index,) = probe.probe_indices
        reach = probe.measure(
            effects=effects,
            l_max=mmm.adstock.l_max,
            trailing_lags=kernel_trailing_lags(mmm.adstock.l_max, mmm.adstock.mode),
        ).measured["global_effect_contribution"]
        assert reach.requires_full_axis
        # The last date the effect moves is before the last fitted date.
        assert probe_index + reach.max_lag < len(X_df) - 1

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matrix = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="original"
            )

        tail = mmm.adstock.l_max - 1
        assert tail == 2
        assert matrix.sizes["realization_date"] == len(X_df) + tail

    def test_where_no_probe_can_be_placed_the_declarations_mark(
        self, no_probe_funnel_mmm
    ):
        """The kernel's lags and the lags the funnel declares stand in for a measurement.

        A request for mediators alone returns no increment, so it is not told
        that the accounting of one goes unverified.
        """
        mmm = no_probe_funnel_mmm

        with pytest.warns(UserWarning, match="could not be measured") as caught:
            moved = mmm.incrementality.compute_incremental_mediator(
                frequency="monthly", mediators=[LF_SPEND]
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        declared = (FUNNEL_L_MAX - 1) + FUNNEL_L_MAX
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", declared
        )

    @pytest.mark.parametrize("declared", [4, None])
    def test_where_no_probe_can_be_placed_a_node_s_own_effects_mark_it(
        self, funnel_mmm_data, declared
    ):
        """The effect that declares a node bounds it, also one whose term reads no spend.

        That effect is in no reach, so only its declaration says how far the
        node carries spend.  Without one, nothing bounds the node and no period
        is vouched for.
        """
        mmm = _build_simple_effect_mmm(
            no_probe_data(funnel_mmm_data),
            IndicatorEffect(prefix="ind", carryover_lags=declared),
            link="identity",
        )

        with pytest.warns(UserWarning, match="could not be measured"):
            moved = mmm.incrementality.compute_incremental_mediator(frequency="monthly")

        marks = moved["searches"]["complete"].values.tolist()
        if declared is None:
            assert marks == [False] * len(marks)
        else:
            expected = expected_complete(mmm, "monthly", (FUNNEL_L_MAX - 1) + declared)
            assert marks == expected
            assert True in expected and False in expected

    def test_a_node_that_differs_on_a_window_is_named(self, funnel_mmm_data):
        """Its movement on a window is not the effect of spend alone.

        The refusal names the node and the fix, and the fix works: declared as
        needing the full axis, the node is reported and matches the
        intervention.  A request that does not read the node is answered.
        """
        windowed = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(MemoryNodeFunnelEffect)],
        )
        full = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryNodeFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )

        with pytest.raises(ValueError, match=r"(?s)'index'.*evaluation_mode='full'"):
            windowed.incrementality.compute_incremental_mediator(frequency="monthly")
        others = windowed.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )
        moved = full.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=["index"]
        )

        assert_matches(
            others[LF_SPEND], movement_oracle(windowed, LF_SPEND, frequency="monthly")
        )
        assert_matches(
            moved["index"], movement_oracle(full, "funnel_index", frequency="monthly")
        )

    def test_a_node_whose_effect_reads_no_spend_gets_the_full_axis_it_declares(
        self, funnel_mmm_data
    ):
        """The declaration of the effect that declares a node holds for the node.

        Without it the indicator is refused by name, with that declaration as
        the fix; with it the indicator is reported and matches the intervention.
        """
        windowed, full = (
            _build_simple_effect_mmm(
                funnel_mmm_data,
                IndicatorEffect(prefix="ind", memory=True, evaluation_mode=mode),
                link="identity",
            )
            for mode in ("auto", "full")
        )

        with pytest.raises(ValueError, match=r"(?s)'searches'.*evaluation_mode='full'"):
            windowed.incrementality.compute_incremental_mediator(frequency="monthly")
        moved = full.incrementality.compute_incremental_mediator(frequency="monthly")

        assert_matches(
            moved["searches"],
            movement_oracle(full, "ind_searches", frequency="monthly", scale=250.0),
        )

    def test_a_declared_full_axis_keeps_the_measured_marks(self, funnel_mmm_data):
        """Evaluating on the full date axis does not change how far a period reaches.

        The probe still measures the last lag at which each node moves, and the
        marks are read off those lags, as they are on a window.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryNodeFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )
        incr = mmm.incrementality

        ratio = incr.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        moved = incr.compute_incremental_mediator(
            frequency="monthly", mediators=[LF_SPEND]
        )

        assert ratio["complete"].values.tolist() == expected_complete(
            mmm, "monthly", 2 * (FUNNEL_L_MAX - 1)
        )
        assert moved[LF_SPEND]["complete"].values.tolist() == expected_complete(
            mmm, "monthly", FUNNEL_L_MAX - 1
        )

    def test_a_request_evaluates_only_the_nodes_it_reads(self, funnel_mmm_data):
        """A node the request does not name cannot fail it.

        The other node of this effect cannot be evaluated on a window at all.
        """
        mmm = _build_simple_effect_mmm(
            funnel_mmm_data, IndexedHubEffect(prefix="i"), link="log"
        )

        moved = mmm.incrementality.compute_incremental_mediator(
            frequency="monthly", mediators=["hub"]
        )

        assert_matches(moved["hub"], movement_oracle(mmm, "i_hub", frequency="monthly"))

    def test_a_node_that_cannot_be_reported_is_named(self, two_hubs_fitted_mmm):
        """Left out of the default with a warning, and refused when asked for."""
        incr = two_hubs_fitted_mmm.incrementality

        with pytest.warns(UserWarning, match=r"'split'.*'channel' dimension"):
            moved = incr.compute_incremental_mediator(frequency="all_time")
        assert list(moved.data_vars) == ["pooled"]

        with pytest.raises(ValueError, match=r"'split'.*'channel' dimension"):
            incr.compute_incremental_mediator(frequency="all_time", mediators=["split"])

    @pytest.mark.parametrize(
        "nodes, declared, reads_response, lags",
        [
            pytest.param(
                {"hub": 2}, 9, False, 2, id="a measurement over a declaration"
            ),
            pytest.param(
                {"hub": 2}, None, False, 2, id="a measurement with nothing declared"
            ),
            pytest.param(
                {"hub": 2}, 9, True, 3, id="a response floored at the kernel's lags"
            ),
            pytest.param(
                {}, 4, False, 3 + 4, id="no probe: the kernel and the declaration"
            ),
            pytest.param({}, None, False, None, id="no probe and nothing declared"),
            pytest.param({"hub": None}, 9, False, None, id="a node with no last lag"),
        ],
    )
    def test_the_marks_read_the_measured_last_lag(
        self, nodes, declared, reads_response, lags
    ):
        """How far a period's carryover lands, from what the probe measured.

        ``None`` in *nodes* stands for a node the probe found still moving at
        the end of the axis, and an empty *nodes* for a model no probe could be
        placed on.
        """
        measured = {
            name: (
                TemporalReach.full_axis()
                if last is None
                else TemporalReach(
                    additional_carryover_lags=0,
                    requires_full_axis=False,
                    max_lag=last,
                )
            )
            for name, last in nodes.items()
        }
        full_axis = not measured or any(
            reach.requires_full_axis for reach in measured.values()
        )
        reach = SpendReach(
            effective_l_max=3 + 4,
            requires_full_axis=full_axis,
            measured=measured,
            max_lag=None if full_axis else 2,
        )

        found = Incrementality._carryover_lags(
            ["hub"],
            reach,
            kernel_lags=3,
            declared_lags={"hub": declared},
            reads_response=reads_response,
        )

        assert found == lags

    @pytest.mark.parametrize(
        "mediators, complaint",
        [
            pytest.param(LF_SPEND, "sequence of names", id="a bare string"),
            pytest.param([1], "sequence of names", id="a number for a name"),
            pytest.param([], "at least one", id="an empty list"),
            pytest.param(
                [LF_SPEND, LF_SPEND], "more than once", id="a name given twice"
            ),
        ],
    )
    def test_a_request_for_no_usable_mediator_is_refused(
        self, funnel_log_link_fitted_mmm, mediators, complaint
    ):
        """Refused before anything is compiled."""
        with pytest.raises(ValueError, match=complaint):
            funnel_log_link_fitted_mmm.incrementality.compute_incremental_mediator(
                frequency="all_time", mediators=mediators
            )


class TestInducedSpend:
    """Spend a counterfactual induces downstream, next to the spend it moves."""

    def test_a_roas_over_all_incremental_spend(self, funnel_log_link_fitted_mmm):
        """Numerator and denominator are each the intervention's, on the same draws."""
        mmm = funnel_log_link_fitted_mmm
        incr = mmm.incrementality
        spend = incr._aggregate_spend("all_time")

        roas = incr.contribution_over_spend(
            frequency="all_time", induced_spend=[LF_SPEND]
        )

        total = oracle(mmm, frequency="all_time")["total"]
        induced = movement_oracle(mmm, LF_SPEND, frequency="all_time")
        assert_matches(roas, total / (spend + induced))
        assert bool((roas < incr.contribution_over_spend(frequency="all_time")).all())
        label = EstimandLabel.read(roas)
        assert (label.induced_spend, label.induced_spend_units) == ((LF_SPEND,), "USD")
        assert label.definition == "[Y(x) - Y(x')] / [S(x) - S(x') + M(x) - M(x')]"

    def test_the_reciprocal_and_the_marginal_ratio_take_it_too(
        self, funnel_log_link_fitted_mmm
    ):
        """Each method adds the induced movement to its own denominator."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = incr._aggregate_spend("monthly")
        raised = {"frequency": "monthly", "counterfactual_spend_factor": 1.05}
        total = incr.compute_incremental_contribution(**raised)
        induced = incr.compute_incremental_mediator(**raised, mediators=[LF_SPEND])

        marginal = incr.marginal_contribution_over_spend(
            frequency="monthly", spend_increase_pct=0.05, induced_spend=[LF_SPEND]
        )
        roas = incr.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        cac = incr.spend_over_contribution(
            frequency="monthly", induced_spend=[LF_SPEND]
        )

        assert_matches(marginal, total / (0.05 * spend + induced[LF_SPEND]), rtol=1e-9)
        xr.testing.assert_allclose(cac, 1.0 / roas, rtol=1e-12)
        assert EstimandLabel.read(marginal).definition == (
            "[Y(x') - Y(x)] / [S(x') - S(x) + M(x') - M(x)]"
        )
        assert EstimandLabel.read(cac).induced_spend == (LF_SPEND,)

    def test_a_ratio_and_the_decomposition_share_one_mark(
        self, funnel_log_link_fitted_mmm
    ):
        """The numerator's carryover reaches further than the mediator's.

        The mediated path chains the funnel's adstock behind the model's, so a
        period's response still moves two kernels after its spend.  Every
        variable of the decomposition carries the request's mark, and its label
        says so, which the label of the same variable without induced spend
        does not.
        """
        mmm = funnel_log_link_fitted_mmm
        expected = expected_complete(mmm, "monthly", 2 * (FUNNEL_L_MAX - 1))

        roas = mmm.incrementality.contribution_over_spend(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly", induced_spend=[LF_SPEND]
        )
        unmarked = mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly"
        )

        assert expected == [True] * 4 + [False] * 2
        assert roas["complete"].values.tolist() == expected
        assert parts["complete"].values.tolist() == expected
        assert set(parts.data_vars) == {
            "total",
            "direct",
            "mediated",
            "spend_change",
            "induced_spend",
        }
        assert all(EstimandLabel.read(parts[name]).marked for name in parts.data_vars)
        assert not EstimandLabel.read(unmarked["total"]).marked

    def test_induced_spend_goes_with_the_total_path(self, funnel_log_link_fitted_mmm):
        """With the mediators held there is no induced movement to add."""
        with pytest.raises(ValueError, match="paths='total'"):
            funnel_log_link_fitted_mmm.incrementality.contribution_over_spend(
                frequency="all_time", paths="direct", induced_spend=[LF_SPEND]
            )

    def test_spend_mediators_in_one_currency_add_up(self, panel_mmm_data):
        """The named mediators are summed into one induced movement."""
        mmm = _panel_mmm(
            panel_mmm_data,
            HubEffect(prefix="dollars", units="USD", is_spend=True),
            HubEffect(prefix="more", units="USD", is_spend=True),
        )
        incr = mmm.incrementality

        parts = incr.decompose_incremental_contribution(
            frequency="all_time", induced_spend=["dollars", "more"]
        )
        moved = incr.compute_incremental_mediator(
            frequency="all_time", mediators=["dollars", "more"]
        )

        assert_matches(
            parts["induced_spend"], moved["dollars"] + moved["more"], rtol=1e-12
        )

    def test_a_national_mediator_is_not_spread_over_the_geos(
        self, panel_hubs_fitted_mmm
    ):
        """A ratio per geo has no place for it; the decomposition returns it as it is.

        Added to a per-geo denominator, a national movement would be counted
        once for every geo.  A per-geo node has the model's dimensions, and the
        two are not added into one movement.
        """
        incr = panel_hubs_fitted_mmm.incrementality

        with pytest.raises(ValueError, match=r"'national'.*\('country',\)"):
            incr.contribution_over_spend(
                frequency="all_time", induced_spend=["national"]
            )
        with pytest.raises(
            ValueError, match=r"\{'national': \(\), 'local': \('country',\)\}"
        ):
            incr.decompose_incremental_contribution(
                frequency="all_time", induced_spend=["national", "local"]
            )
        parts = incr.decompose_incremental_contribution(
            frequency="all_time", induced_spend=["national"]
        )
        moved = incr.compute_incremental_mediator(
            frequency="all_time", mediators=["national"]
        )

        assert parts["induced_spend"].dims == ("chain", "draw", "channel")
        assert_matches(parts["induced_spend"], moved["national"], rtol=1e-12)
        label = EstimandLabel.read(parts["induced_spend"])
        assert (label.quantity, label.induced_spend) == ("induced_spend", ("national",))
        assert label.induced_spend_units == "USD"
        # Each part summed over its own dimensions before anything is divided.
        cells = ("channel", "country")
        roas = parts["total"].sum(cells) / (
            parts["spend_change"].sum(cells) + parts["induced_spend"].sum("channel")
        )
        assert roas.dims == ("chain", "draw")
        assert bool(np.isfinite(roas).all())

    def test_a_period_without_a_fitted_date_is_answered(
        self, funnel_log_link_fitted_mmm
    ):
        """A range that starts between two fitted dates leaves its first period empty.

        No spend is moved in such a period.  The decomposition reports a spend
        change of zero for it, and a ratio leaves it out, as it does without
        induced spend.
        """
        incr = funnel_log_link_fitted_mmm.incrementality
        request = {"frequency": "monthly", "start_date": "2023-01-31"}

        parts = incr.decompose_incremental_contribution(
            **request, induced_spend=[LF_SPEND]
        )
        with_induced = incr.contribution_over_spend(**request, induced_spend=[LF_SPEND])
        marginal = incr.marginal_contribution_over_spend(
            **request, induced_spend=[LF_SPEND]
        )
        plain = incr.contribution_over_spend(**request)

        assert parts.sizes["date"] == plain.sizes["date"] + 1
        empty = parts.isel(date=0)
        assert float(np.abs(empty["spend_change"]).max()) == 0.0
        assert float(np.abs(empty["total"]).max()) == 0.0
        for ratio in (with_induced, marginal):
            assert ratio.indexes["date"].equals(plain.indexes["date"])
            assert ratio["complete"].dims == ("date",)
        assert_matches(
            with_induced,
            (parts["total"] / (parts["spend_change"] + parts["induced_spend"])).sel(
                date=plain["date"]
            ),
            rtol=1e-9,
        )

    def test_a_denominator_that_is_not_positive_is_not_divided_by(
        self, funnel_mmm_data
    ):
        """Such a draw is ``NaN``, and the call says how many there are."""
        mmm = _build_simple_effect_mmm(
            funnel_mmm_data,
            ShrinkingHubEffect(prefix="shrink", units="USD", is_spend=True),
            link="identity",
        )

        with pytest.warns(UserWarning, match=r"100\.0% of the draws"):
            roas = mmm.incrementality.contribution_over_spend(
                frequency="all_time", induced_spend=["shrink"]
            )

        assert roas.isnull().all()


class TestMediatorsTable:
    """The declared nodes of a model, and what is wrong with each."""

    def test_one_row_per_declared_node(self, funnel_log_link_fitted_mmm):
        """What a user can pass as ``mediators`` or ``induced_spend``."""
        table = funnel_log_link_fitted_mmm.incrementality.mediators

        assert list(table.columns) == [
            "name",
            "variable",
            "effects",
            "units",
            "scale",
            "is_spend",
            "feeds_term",
            "readable",
            "problem",
            "unreadable",
        ]
        assert table["name"].tolist() == [DEMAND, LF_SPEND]
        assert table["is_spend"].tolist() == [False, True]
        # Missing text is None in every column, with or without text beside it.
        assert table["units"].tolist() == [None, "USD"]
        assert table["problem"].tolist() == [None, None]
        assert table["readable"].all()
        assert table["effects"].tolist() == [("FunnelEffect",)] * 2

    def test_a_fault_is_a_row_and_not_an_exception(self, two_hubs_fitted_mmm):
        """The table lists a node that cannot be reported, with the reason."""
        table = two_hubs_fitted_mmm.incrementality.mediators.set_index("name")

        assert bool(table.loc["pooled", "readable"])
        assert not table.loc["split", "readable"]
        assert "'channel' dimension" in table.loc["split", "unreadable"]
        assert table.loc["split", "problem"] is None

    def test_a_model_without_declarations_has_an_empty_table(self, simple_fitted_mmm):
        """The columns are there, with nothing in them."""
        table = simple_fitted_mmm.incrementality.mediators

        assert len(table) == 0
        assert "readable" in table.columns


def test_the_paths_of_a_panel_model_match_holding_its_hubs(panel_hubs_fitted_mmm):
    """A hub per country and a national one are both held, each in its own dimensions."""
    mmm = panel_hubs_fitted_mmm

    parts = mmm.incrementality.decompose_incremental_contribution(frequency="all_time")

    expected = oracle(mmm, frequency="all_time", held=["local_hub", "national_hub"])
    assert EstimandLabel.read(parts["direct"]).held == (
        "local_effect_contribution",
        "national_effect_contribution",
    )
    for path in ("total", "direct", "mediated"):
        assert_matches(parts[path], expected[path])
    assert float(np.abs(parts["mediated"]).max()) > 0


class TestPathDeltas:
    """The change in the linear predictor, one node and one column at a time.

    Synthetic arrays, no model.  The change is read through the window's
    slices; the reference differences every node over the evaluation masks in
    full, then keeps a ``channel_contribution`` column or sums the channels.
    """

    DATES = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    N_SAMPLES = 3
    GEOS = ["g0", "g1"]
    CHANNELS = ["c0", "c1", "c2"]
    # The channel axis is not the first non-date axis, so reading a column has
    # to find it.
    NON_DATE_DIMS = {
        "channel_contribution": ("geo", "channel"),
        "effect_contribution": ("geo",),
        "mu": ("geo",),
    }

    @pytest.fixture
    def windows(self):
        return EvaluationWindows.build(
            periods=[(self.DATES[0], self.DATES[1]), (self.DATES[3], self.DATES[4])],
            dates=self.DATES,
            l_max=2,
            freq_offset=pd.tseries.frequencies.to_offset("W-SUN"),
        )

    @pytest.fixture
    def arrays(self, windows):
        rng = np.random.default_rng(0)
        sizes = {"geo": len(self.GEOS), "channel": len(self.CHANNELS)}
        counterfactual, baseline = {}, {}
        for name, dims in self.NON_DATE_DIMS.items():
            shape = tuple(sizes[dim] for dim in dims)
            counterfactual[name] = rng.normal(
                size=(2 * len(windows), self.N_SAMPLES, windows.max_window, *shape)
            )
            baseline[name] = rng.normal(size=(self.N_SAMPLES, len(self.DATES), *shape))
        return counterfactual, baseline

    def _reference(
        self, counterfactual, baseline, row, window, mask, channel, effects, held
    ):
        def delta(name):
            dims = self.NON_DATE_DIMS[name]
            return xr.DataArray(
                counterfactual[name][row][:, mask] - baseline[name][:, window.in_eval],
                dims=("sample", "date", *dims),
                coords={
                    "date": window.eval_dates,
                    "geo": self.GEOS,
                    **({"channel": self.CHANNELS} if "channel" in dims else {}),
                },
            )

        contribution = delta("channel_contribution")
        kept = (
            contribution.sum(dim="channel")
            if channel is None
            else contribution.isel(channel=channel, drop=True)
        )
        released = None
        for name in effects:
            if name in held:
                released = delta(name) if released is None else released + delta(name)
            else:
                kept = kept + delta(name)
        return kept, released

    @pytest.mark.parametrize(
        "effects, held",
        [
            ((), ()),
            (("effect_contribution",), ()),
            (("effect_contribution",), ("effect_contribution",)),
        ],
        ids=["no-effect", "effect", "held-effect"],
    )
    @pytest.mark.parametrize("channel", [None, 0, 2])
    def test_matches_differencing_every_node_in_full(
        self, windows, arrays, channel, effects, held
    ):
        """Bitwise the same change, column read or channels summed, held or kept."""
        counterfactual, baseline = arrays

        for period_idx, window in enumerate(windows.windows):
            row = 2 * period_idx + 1
            mask = eval_mask(window, windows.max_window)
            got = Incrementality._path_deltas(
                row=row,
                cf_slice=window.window_eval_slice,
                window_dates=window.eval_dates,
                baseline={
                    name: values[:, window.eval_slice]
                    for name, values in baseline.items()
                },
                counterfactual=counterfactual,
                non_date_dims=self.NON_DATE_DIMS,
                coords={"geo": np.array(self.GEOS), "channel": np.array(self.CHANNELS)},
                effect_names=effects,
                channel=channel,
                held_terms=held,
            )
            kept, released = self._reference(
                counterfactual, baseline, row, window, mask, channel, effects, held
            )

            xr.testing.assert_identical(got.kept, kept)
            if released is None:
                assert got.released is None
            else:
                xr.testing.assert_identical(got.released, released)
