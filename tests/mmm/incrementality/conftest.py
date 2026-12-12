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
"""Fixtures, oracles and helpers shared by the incrementality tests."""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr

from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.additive_effect import (
    IncrementalitySpec,
    MediatorSpec,
    MuEffect,
)
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.incrementality import Incrementality
from pymc_marketing.mmm.incrementality.periods import create_period_groups
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.model_graph import deterministics_to_flat
from pymc_marketing.serialization import serialization
from tests.mmm.conftest import _build_funnel_mmm, mock_fit
from tests.mmm.test_spend_reach import effective_l_max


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
    periods = create_period_groups(incr.data.dates, start_date, end_date, frequency)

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
    periods = create_period_groups(mmm.incrementality.data.dates, start, end, frequency)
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
    denominator comes from ``aggregate_spend`` -- the very call the method under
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
        :func:`~pymc_marketing.mmm.incrementality.periods.create_period_groups`.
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


@pytest.fixture
def incrementality_lite():
    """Lightweight Incrementality stub for testing helpers without model fitting.

    Provides an ``Incrementality`` instance whose ``data`` and ``idata``
    attributes are thin stubs — just enough for ``validate_input``,
    ``create_period_groups``, and the static helper methods.  Avoids the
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


def _fit_custom_mmm(data, **kwargs):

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


def forbid_evaluation(monkeypatch):
    """Make evaluating the periods fail, to show a check runs before it."""

    def evaluated(*args, **kwargs):
        raise AssertionError("the periods were evaluated")

    monkeypatch.setattr(CounterfactualEvaluator, "iter_counterfactual", evaluated)


def _fit_with_saturation(data, saturation, **kwargs):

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


@serialization.register
class DoubledGeometric(GeometricAdstock):
    """A custom adstock that is linear, but not one of the library's own."""

    def function(self, x, alpha=None, halflife=None, *, dim):
        return 2 * super().function(x, alpha, halflife, dim=dim)


FUNNEL_NODES = ("funnel_demand",)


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
    periods = create_period_groups(incr.data.dates, dates[0], dates[-1], frequency)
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
