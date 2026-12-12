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
"""Link-dependent reduction of a linear-predictor perturbation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import xarray as xr

from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.names.mmm import Dim, Var

CentralTendency = Literal["median", "mean"]


class IncrementalReducer(ABC):
    r"""Map a linear-predictor perturbation to a response-scale increment.

    :class:`~pymc_marketing.mmm.incrementality.Incrementality` perturbs spend and evaluates
    ``channel_contribution``, which lives in the **linear predictor**

    .. math::

        \mu_t = \text{base}_t + \sum_c v_{t,c}

    where :math:`v_{t,c}` is channel *c*'s contribution and
    :math:`\text{base}_t` collects the intercept, controls and seasonality.
    The response is :math:`\hat{Y}_t = \text{inv}(\mu_t)\,s` for inverse link
    :math:`\text{inv}` and target scale :math:`s`.

    Translating :math:`\Delta_{t,m} = v^{\text{cf}}_{t,m} - v_{t,m}` into a
    change in :math:`\hat{Y}` is the *only* link-dependent step of the
    calculation, so it is isolated here.  Subclasses correspond one-to-one to
    the :class:`~pymc_marketing.mmm.link.LinkSpec` implementations; see
    :func:`~pymc_marketing.mmm.incrementality.reducers.build_reducer` for the dispatch.

    Notes
    -----
    For a total, *delta* is the **complete** change in the linear predictor:
    ``channel_contribution`` plus every channel-dependent ``mu_effect`` the
    counterfactual reaches.  For a path it is the part of that change the path
    follows, with the rest passed as *base* where it is in place on both sides
    of the difference.  Collecting those terms is the caller's job
    (:func:`~pymc_marketing.mmm.incrementality.reduction._path_deltas`), and that the collected nodes account
    for the whole move is checked rather than assumed, by
    :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.assert_increment_is_complete`
    for a total and on the request's own rows for a path.
    A reducer only converts that change into a response-scale increment; it
    does not care how many nodes the change was collected from.

    *base* is passed only when it is set, which is for the mediated part of a
    path request.  A subclass whose methods predate the keyword still reduces
    every total and direct part.

    See Also
    --------
    IdentityLinkReducer : Additive response (``link="identity"``).
    LogLinkReducer : Multiplicative response (``link="log"``).
    """

    @abstractmethod
    def per_date_increment(
        self, delta: xr.DataArray, *, base: xr.DataArray | None = None
    ) -> xr.DataArray:
        r"""Return :math:`\hat{Y}^{\text{cf}}_t - \hat{Y}_t` for every date.

        The per-date term every reduction is built from.  Keeping the ``date``
        axis is what lets
        :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_over_time` say
        *when* a period's increment lands, rather than only how large it is in
        total.

        Parameters
        ----------
        delta : xr.DataArray
            As in :meth:`counterfactual_minus_baseline`.
        base : xr.DataArray, optional
            As in :meth:`counterfactual_minus_baseline`.

        Returns
        -------
        xr.DataArray
            Response-scale difference per date.  Every dimension of *delta*,
            ``date`` included, is preserved.
        """

    def counterfactual_minus_baseline(
        self, delta: xr.DataArray, *, base: xr.DataArray | None = None
    ) -> xr.DataArray:
        r"""Return :math:`\sum_t [\hat{Y}^{\text{cf}}_t - \hat{Y}_t]`.

        Parameters
        ----------
        delta : xr.DataArray
            :math:`\Delta_{t,m}`, the counterfactual-minus-baseline change in
            the linear-predictor contribution.  It carries ``"sample"``,
            ``"date"``, the model's own non-date dimensions and -- for the
            per-channel estimand -- ``"channel"``, and **no dimension order is
            guaranteed**: the per-channel path concatenates along ``"channel"``
            last, which puts it first, while a panel model's own dims arrive in
            the layout the graph produced.  Reductions here are by dimension
            *name* for exactly that reason.  The ``date`` coordinates span the
            evaluation window of a single period.
        base : xr.DataArray, optional
            A change in the linear predictor that is in place on both sides of
            the difference, laid out like *delta*.  The result is then the
            response at :math:`\mu + \text{base} + \Delta` less the response at
            :math:`\mu + \text{base}`.  This is how the mediated part of an
            increment is reduced: *base* is the move of the terms a direct
            effect keeps and *delta* the further move of the mediator terms.
            Under an additive link it changes nothing.

        Returns
        -------
        xr.DataArray
            Response-scale difference summed over ``date``.  The ``date``
            dimension is dropped; every other dimension is preserved.
        """
        if base is None:
            return self.per_date_increment(delta).sum(dim=Dim.DATE)
        return self.per_date_increment(delta, base=base).sum(dim=Dim.DATE)

    @abstractmethod
    def for_samples(self, samples: slice) -> IncrementalReducer:
        """Restrict the reducer to a block of the flat ``sample`` axis.

        :class:`~pymc_marketing.mmm.incrementality.Incrementality` reduces the counterfactual one block of
        posterior samples at a time, and a *delta* then carries only that
        block's samples.  Abstract, so that every reducer decides: one
        holding nothing per sample returns itself, and one that inherited
        that default while holding a per-sample input would fail only on a
        posterior large enough to be split.

        Parameters
        ----------
        samples : slice
            The block's positions on the ``sample`` axis.

        Returns
        -------
        IncrementalReducer
            A reducer whose per-sample inputs are views of the block.
        """


class IdentityLinkReducer(IncrementalReducer):
    r"""Increment reducer for an additive response (``link="identity"``).

    With :math:`\text{inv} = \text{id}` the base term cancels exactly:

    .. math::

        \sum_t [\hat{Y}^{\text{cf}}_t - \hat{Y}_t] = s \sum_t \Delta_{t,m}

    Per-channel increments are therefore independent of the baseline, of the
    control variables and of the other channels, and they sum to the total
    media increment -- the setting in which the paper's :math:`\text{ROAS}_m`
    is derived.

    Parameters
    ----------
    scale : xr.DataArray or float
        Target scale :math:`s` mapping the linear predictor back to the
        response scale.  Scalar, or dimensioned for panel models
        (e.g. ``("country",)``).
    """

    def __init__(self, scale: xr.DataArray | float) -> None:
        self.scale = scale

    def per_date_increment(
        self, delta: xr.DataArray, *, base: xr.DataArray | None = None
    ) -> xr.DataArray:
        """See :meth:`IncrementalReducer.per_date_increment`.

        The response is additive in the linear predictor, so *base* cancels.
        """
        return delta * self.scale

    def for_samples(self, samples: slice) -> IncrementalReducer:
        """See :meth:`IncrementalReducer.for_samples`.

        The scale holds nothing per sample: the identity link's mean
        correction is ``1``, so the reducer is returned as is.
        """
        return self


class LogLinkReducer(IncrementalReducer):
    r"""Increment reducer for a multiplicative response (``link="log"``).

    With :math:`\text{inv} = \exp` the base term does **not** cancel.  Because
    the linear predictor is additive in the channel contributions, perturbing
    channel *m* alone gives
    :math:`\exp(\mu^{\text{cf}}_t) = \exp(\mu_t)\exp(\Delta_{t,m})`, hence

    .. math::

        \sum_t [\hat{Y}^{\text{cf}}_t - \hat{Y}_t]
            = \sum_t \hat{Y}_t \bigl[\exp(\Delta_{t,m}) - 1\bigr]

    so the baseline response :math:`\hat{Y}_t` enters as a weight.  This is
    the same estimand as
    :meth:`~pymc_marketing.mmm.mmm.MMM.compute_counterfactual_contributions_dataset`,
    evaluated per posterior draw, but with the spend counterfactual and
    carryover window of the incrementality module rather than a whole-component
    knock-out.

    Two consequences follow, and both are properties of the *model* rather
    than artefacts of this implementation: per-channel increments depend on
    the baseline, the controls and the other channels; and they do not sum to
    the total media increment.

    ``expm1`` is used instead of ``exp(x) - 1`` because marginal
    incrementality perturbs spend by only 1%, which makes :math:`\Delta` small
    and the subtraction cancellation-prone.

    Parameters
    ----------
    baseline_response : xr.DataArray
        Baseline prediction on the response scale -- the model's
        ``mu_original_scale`` deterministic (the LogNormal median
        ``exp(mu) * target_scale``) -- with dimensions
        ``("sample", "date", *custom_dims)`` and ``date`` coordinates spanning
        the fitted data.  It already carries ``target_scale``, so the
        increment needs no further rescaling.
    """

    def __init__(self, baseline_response: xr.DataArray) -> None:
        self.baseline_response = baseline_response

    def per_date_increment(
        self, delta: xr.DataArray, *, base: xr.DataArray | None = None
    ) -> xr.DataArray:
        r"""See :meth:`IncrementalReducer.per_date_increment`.

        With *base* the weight is the response at :math:`\mu + \text{base}`,
        :math:`\hat{Y}_t \exp(\text{base}_t)`.  The mediated part is reduced
        this way, and not as the total less the direct part, which loses
        digits when the two are close.
        """
        baseline = self.baseline_response.sel(date=delta.coords[Dim.DATE])
        if base is not None:
            baseline = baseline * np.exp(base)
        return baseline * np.expm1(delta)

    def for_samples(self, samples: slice) -> IncrementalReducer:
        """See :meth:`IncrementalReducer.for_samples`."""
        return LogLinkReducer(
            baseline_response=self.baseline_response.isel(sample=samples)
        )


def _stack_samples(da: xr.DataArray) -> xr.DataArray:
    """Flatten ``(chain, draw)`` into a single ``sample`` dimension.

    Uses the same C-order (chain-major) flattening as the batched graph
    evaluation, so positions along ``sample`` line up with the evaluated
    predictions.

    Every dimension other than ``chain`` and ``draw`` is kept, along with
    its coordinates: the reduction broadcasts these arrays against the
    perturbation by dimension *name*, so a panel model's custom dims have
    to survive the flattening.

    Parameters
    ----------
    da : xr.DataArray
        Array with ``chain`` and ``draw`` dimensions.

    Returns
    -------
    xr.DataArray
        Array with dimensions ``("sample", *other_dims)``, where
        ``other_dims`` are *da*'s remaining dimensions in their original
        order.
    """
    other_dims = tuple(d for d in da.dims if d not in ("chain", "draw"))
    stacked = da.transpose("chain", "draw", *other_dims)
    return xr.DataArray(
        stacked.values.reshape(-1, *stacked.shape[2:]),
        dims=("sample", *other_dims),
        coords={
            dim: stacked.coords[dim] for dim in other_dims if dim in stacked.coords
        },
    )


def _mean_scale_factor(
    fitted: FittedState,
    posterior: xr.Dataset,
    central_tendency: CentralTendency,
) -> xr.DataArray:
    """Per-draw factor rescaling a median-scale prediction to the mean scale.

    An incrementality reducer folds this into a scale, so only a
    *multiplicative* correction can be used here.  Under the identity link
    with a ``TruncatedNormal`` likelihood the correction is an offset that
    is nonlinear in ``mu``, so it does not cancel in a difference of two
    predictions and cannot be expressed as a factor:
    :meth:`~pymc_marketing.mmm.link.LinkSpec.mean_scale_factor` raises
    there.  That is why
    :meth:`~pymc_marketing.mmm.mmm.MMM.compute_counterfactual_contributions_dataset`
    can return mean-scale numbers for a model on which
    ``central_tendency="mean"`` fails here: it applies the offset to a
    level, while this applies a factor to a difference.

    Parameters
    ----------
    posterior : xr.Dataset
        Posterior samples (already subsampled).
    central_tendency : {"median", "mean"}
        Requested central tendency of the counterfactual predictions.

    Returns
    -------
    xr.DataArray
        Scalar ``1.0`` when no correction applies, otherwise a factor over
        ``sample`` and any dimensions the likelihood scale carries -- for a
        panel model the correction differs per custom-dim cell.

    Raises
    ------
    ValueError
        If ``E[y]`` is undefined for the likelihood, or if its correction
        is an offset rather than a factor.
    """
    if central_tendency == "median":
        return xr.DataArray(1.0)

    correction = fitted.model._link_spec.mean_scale_factor(
        posterior,
        fitted.model.model_config["likelihood"],
        fitted.model.output_var,
    )
    if "chain" not in correction.dims:
        return correction
    return _stack_samples(correction)


def _baseline_response(fitted: FittedState, posterior: xr.Dataset) -> xr.DataArray:
    """Baseline prediction on the response scale, flattened over samples.

    Parameters
    ----------
    posterior : xr.Dataset
        Posterior samples (already subsampled).

    Returns
    -------
    xr.DataArray
        ``mu_original_scale`` with dimensions
        ``("sample", "date", *custom_dims)``.

    Raises
    ------
    ValueError
        If the deterministic is absent from the posterior.
    """
    if Var.MU_ORIGINAL_SCALE not in posterior:
        raise ValueError(
            f"Incrementality under link='{fitted.model.link}' needs the baseline "
            f"response-scale prediction '{Var.MU_ORIGINAL_SCALE}', which is not in "
            "the posterior. It is registered automatically when a log-link "
            "model is built, so this posterior was most likely sampled with a "
            "restricted 'var_names'. Refit without filtering it out."
        )

    return _stack_samples(posterior[Var.MU_ORIGINAL_SCALE])


def build_reducer(
    fitted: FittedState,
    posterior: xr.Dataset,
    central_tendency: CentralTendency,
) -> IncrementalReducer:
    """Select the :class:`IncrementalReducer` matching the model's link.

    Parameters
    ----------
    posterior : xr.Dataset
        Posterior samples (already subsampled).
    central_tendency : {"median", "mean"}
        Requested central tendency of the counterfactual predictions.

    Returns
    -------
    IncrementalReducer
        Reducer that maps linear-predictor perturbations to response-scale
        increments.

    Raises
    ------
    NotImplementedError
        If the model's link function has no reducer.  Failing here is
        deliberate: silently reusing the additive reduction under a
        non-additive link returns numbers that are not incremental
        response.
    """
    correction = _mean_scale_factor(fitted, posterior, central_tendency)

    if fitted.model.link == LinkFunction.IDENTITY:
        return IdentityLinkReducer(
            scale=fitted.data.get_target_scale() * correction,
        )
    if fitted.model.link == LinkFunction.LOG:
        return LogLinkReducer(
            baseline_response=_baseline_response(fitted, posterior) * correction,
        )
    raise NotImplementedError(
        f"Incrementality is not implemented for link='{fitted.model.link}'. "
        "Add an IncrementalReducer subclass describing how a change in the "
        "linear predictor maps to the response scale under this link."
    )
