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
"""Refusals of the allocation and closed-form routes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.kernel import _is_builtin_adstock
from pymc_marketing.mmm.incrementality.posterior import _missing_variables
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.mmm.spend_reach import resolve_channel_dependent_effects
from pymc_marketing.mmm.transformers import ConvMode

if TYPE_CHECKING:
    from pymc_marketing.mmm.spend_reach import SpendReach


ALLOCATION_REQUIREMENT = "estimand='allocation'"


CLOSED_FORM_REQUIREMENT = "method='closed_form'"


def _refuse_unbounded_reach(
    reach: SpendReach, *, kernel_lags: int, requirement: str
) -> None:
    """Refuse a reach that runs further than the adstock kernel.

    Passed as ``validate_reach`` with *kernel_lags* and *requirement* bound.
    The allocation and the closed form both read each date's response as the
    sum of one cohort's kernel weights, so the probe has to find that a change
    in spend moves the response no further than the kernel does.

    Parameters
    ----------
    reach : SpendReach
        What the probe measured.
    kernel_lags : int
        The last lag the adstock's own kernel reaches, from
        :func:`~pymc_marketing.mmm.incrementality.kernel.kernel_trailing_lags`.
    requirement : str
        What reads the kernel, for the message: :data:`ALLOCATION_REQUIREMENT`
        or :data:`CLOSED_FORM_REQUIREMENT`.

    Raises
    ------
    NotImplementedError
        If the reach requires the full date axis, or runs past the kernel.
    """
    if reach.requires_full_axis:
        raise NotImplementedError(
            f"{requirement} reads the adstock as a fixed causal kernel, "
            "and the spend probe could not verify that the effect of a change "
            "in spend dies out within the fitted dates.  A transform that "
            "reduces over date, carryover that outlasts the fitted dates, or a "
            "channel that spends only where the probe cannot perturb it (on the "
            "first or last date) each leave that unverified."
        )

    if reach.max_lag is not None and reach.max_lag > kernel_lags:
        raise NotImplementedError(
            f"{requirement} reads each date's response as the adstock "
            f"kernel's, which reaches {kernel_lags} periods after the spend, "
            f"but the spend probe found that spend moves the response up to "
            f"{reach.max_lag} periods later.  Something else in the media "
            "transform, such as a saturation that carries spend over a window, "
            "spreads it across dates, which the kernel does not describe."
        )


def _refuse_dedicated_rows(needs_dedicated_rows: bool, *, requirement: str) -> None:
    """Refuse a result whose per-channel columns are not each channel's own.

    Passed as ``validate_dedicated_rows`` with *requirement* bound.  A
    channel-dependent ``mu_effect`` is refused before this, from the model
    alone, so what is left is what the probe measured about the media
    transform.

    Parameters
    ----------
    needs_dedicated_rows : bool
        Whether the channels have to be perturbed one at a time.
    requirement : str
        What needs the columns, for the message: :data:`ALLOCATION_REQUIREMENT`
        or :data:`CLOSED_FORM_REQUIREMENT`.

    Raises
    ------
    NotImplementedError
        If they do.
    """
    if needs_dedicated_rows:
        raise NotImplementedError(
            f"{requirement} needs each channel's column to depend on "
            "that channel's spend alone, and the spend probe could not "
            "establish that: either the media transform mixes channels, or some "
            "channel spends only where the probe cannot perturb it."
        )


def _validate_closed_form_reach(
    reach: SpendReach, *, kernel_lags: int, lags: int | None
) -> None:
    """Refuse a reach the closed form cannot be read from.

    Parameters
    ----------
    reach : SpendReach
        What the probe measured.
    kernel_lags : int
        The last lag the adstock's own kernel reaches.
    lags : int, optional
        For a current/future split, the lags that count as current.

    Raises
    ------
    NotImplementedError
        If the reach is unbounded or runs past the kernel.
    ValueError
        If *lags* is past the measured reach.
    """
    _refuse_unbounded_reach(
        reach, kernel_lags=kernel_lags, requirement=CLOSED_FORM_REQUIREMENT
    )
    if lags is not None:
        _check_reach_supports_split(reach, lags=lags)


def _refuse_unsupported_closed_form(fitted: FittedState) -> None:
    r"""Refuse what the closed form is not exact for, from the model alone.

    ``method="closed_form"`` reads each cohort's response as
    :math:`w_l V_s` on lag :math:`l`: the adstock's kernel times a change in
    saturated spend that depends on that date's spend alone.  That holds
    only when saturation runs first, the kernel is a known linear
    convolution that places its first weight on the spend period, and
    ``channel_contribution`` is the only route from spend to the response.
    Outside that class the closed form is not exact, so it raises;
    ``method="pipeline"`` handles those models.

    Every check reads the model's structure or its posterior, so none of
    them needs an evaluation.  What only the spend probe can establish (a
    saturation that carries spend over a window or mixes channels) is
    refused after the probe, with the same checks as the allocation.

    Raises
    ------
    ValueError
        If a random adstock or saturation parameter is missing from the
        posterior.
    NotImplementedError
        For ``adstock_first=True``, a non-identity link, a custom adstock, a
        channel-dependent ``mu_effect``, an adstock that is not
        ``ConvMode.After`` or ``time_varying_media``.
    """
    if fitted.model.adstock_first:
        raise NotImplementedError(
            "method='closed_form' needs adstock_first=False.  With "
            "saturation after the adstock it acts on the sum of every "
            "cohort's carryover, so a cohort's response is not its kernel "
            "times its own spend.  Use method='pipeline'."
        )

    _refuse_non_separable_route(
        fitted, CLOSED_FORM_REQUIREMENT, hint="  Use method='pipeline'."
    )

    if not _is_builtin_adstock(fitted.model.adstock):
        raise NotImplementedError(
            "method='closed_form' needs one of the library's adstocks, whose "
            "kernels are known to be linear convolutions, got "
            f"{type(fitted.model.adstock).__name__}.  Use method='pipeline', "
            "which evaluates any adstock."
        )

    # TODO: support time_varying_media.  The pipeline already does, by
    # scaling the contribution on each realization date.  Here a cohort's
    # entry on lag l would be beta * m_{s+l} * w_l * g(x_s): the multiplier
    # has to enter the scatter per lag, and the split can no longer use one
    # cumulative weight per draw.
    if fitted.model.time_varying_media:
        raise NotImplementedError(
            "method='closed_form' does not support time_varying_media.  The "
            "temporal multiplier acts on each realization date, so a "
            "cohort's entries are no longer the kernel's weights times one "
            "number.  Use method='pipeline'."
        )

    _refuse_missing_parameters(fitted, "adstock", CLOSED_FORM_REQUIREMENT)
    _refuse_missing_parameters(fitted, "saturation", CLOSED_FORM_REQUIREMENT)


def _refuse_non_separable_route(
    fitted: FittedState, requirement: str, hint: str = ""
) -> None:
    """Refuse the model structures that neither the allocation nor the closed form reads.

    Both read a date's contribution as cohorts of one channel's own spend,
    each spread over the dates after it by the adstock kernel.  That needs
    an identity link, a kernel placed on and after the spend date, and
    ``channel_contribution`` as the only route from spend to the response.

    Parameters
    ----------
    requirement : str
        Who refuses, for the message: :data:`ALLOCATION_REQUIREMENT` or
        :data:`CLOSED_FORM_REQUIREMENT`.
    hint : str, optional
        A sentence appended to each message, such as where to go instead.

    Raises
    ------
    NotImplementedError
        Under a non-identity link, an adstock that is not
        ``ConvMode.After`` or a channel-dependent ``mu_effect``.
    """
    if fitted.model.link != LinkFunction.IDENTITY:
        raise NotImplementedError(
            f"{requirement} needs link='identity'.  Under "
            f"link='{fitted.model.link}' channel_contribution lives in the "
            "linear predictor, so a response-scale increment is not a sum "
            f"of the cohorts' contributions.{hint}"
        )

    mode = fitted.model.adstock.mode
    if mode != ConvMode.After:
        raise NotImplementedError(
            f"{requirement} needs a forward-looking adstock "
            f"(ConvMode.After), got {mode!s}.  A leading kernel puts weight "
            "on dates before the spend, which the kernel's lags do not "
            f"describe.{hint}"
        )

    if resolve_channel_dependent_effects(fitted.model):
        raise NotImplementedError(
            f"{requirement} needs channel_contribution to be the only route "
            "from spend to the response.  This model has a "
            "channel-dependent mu_effect, whose contribution would be left "
            f"out.{hint}"
        )


def _refuse_allocation_spend_factor(counterfactual_spend_factor: float) -> None:
    """Refuse an allocation against anything but zero spend.

    Parameters
    ----------
    counterfactual_spend_factor : float
        Must be ``0``: the allocation splits each date's contribution less
        its value at zero spend.

    Raises
    ------
    ValueError
        If ``counterfactual_spend_factor`` is not ``0``.
    """
    if counterfactual_spend_factor != 0.0:
        raise ValueError(
            "estimand='allocation' splits the contribution against zero "
            "spend, so counterfactual_spend_factor must be 0, got "
            f"{counterfactual_spend_factor}."
        )


def _refuse_unsupported_allocation(
    fitted: FittedState, counterfactual_spend_factor: float
) -> None:
    """Refuse what the allocation is not defined for, from the model alone.

    Every check here reads the model's structure, so none of them needs an
    evaluation.  The ones that need the spend probe run inside
    :meth:`~pymc_marketing.mmm.incrementality.pipeline._compute_increments`, through :func:`_refuse_unbounded_reach` and
    :func:`_refuse_dedicated_rows`.

    Parameters
    ----------
    counterfactual_spend_factor : float
        Must be ``0``: the allocation is measured against zero spend.

    Raises
    ------
    ValueError
        If ``counterfactual_spend_factor`` is not ``0``, or a random adstock
        parameter is missing from the posterior.
    NotImplementedError
        Under a log link, a non-``After`` adstock or a channel-dependent
        ``mu_effect``; and, with ``adstock_first=True``, for negative
        channel data.
    """
    _refuse_allocation_spend_factor(counterfactual_spend_factor)
    _refuse_non_separable_route(fitted, ALLOCATION_REQUIREMENT)

    if fitted.model.adstock_first:
        _refuse_signed_spend(fitted)

    # The kernel is sampled whenever the shares need it or a custom adstock
    # has to be checked for linearity.
    if fitted.model.adstock_first or not _is_builtin_adstock(fitted.model.adstock):
        _refuse_missing_parameters(fitted, "adstock")


def _refuse_signed_spend(fitted: FittedState) -> None:
    """Refuse negative spend, which the adstock-first shares cannot split.

    The shares divide each date's contribution by its adstocked spend, and
    with spend of both signs that can sit near or at zero while the
    contribution does not, so the columns would not reconcile.

    Raises
    ------
    NotImplementedError
        If any channel has negative spend.
    """
    if (fitted.data.get_channel_data() < 0).any():
        raise NotImplementedError(
            "estimand='allocation' with adstock_first=True splits each "
            "date's contribution in proportion to the adstocked spend, "
            "which is not defined for negative channel data.  Remove the "
            "negative values, or fit with adstock_first=False, where the "
            "allocation does not divide by it."
        )


def _refuse_missing_parameters(
    fitted: FittedState,
    component: Literal["adstock", "saturation"],
    requirement: str = ALLOCATION_REQUIREMENT,
) -> None:
    """Refuse a posterior that lacks a parameter *component* is drawn from.

    Evaluating the transformation draws a parameter that is missing from the
    posterior from its prior, so the kernel or the saturated spend would no
    longer be the one the contribution was computed at.  Fixed parameters
    never appear in the posterior and are skipped.

    Parameters
    ----------
    component : {"adstock", "saturation"}
        Which of the model's transformations is evaluated.
    requirement : str, default=ALLOCATION_REQUIREMENT
        What needs it, for the message.

    Raises
    ------
    ValueError
        If a random parameter of *component* is not in the posterior.
    """
    missing = _missing_variables(
        getattr(fitted.model, component), fitted.idata.posterior.dataset
    )
    if missing:
        raise ValueError(
            f"{requirement} needs the {component} parameters {missing} in the "
            "posterior; without them they would be drawn from the prior."
        )


def _check_reach_supports_split(reach: SpendReach, *, lags: int) -> None:
    """Refuse a current/future split the measured reach cannot support.

    Parameters
    ----------
    reach : SpendReach
        What the probe measured about how far spend moves the evaluated
        nodes.
    lags : int
        Lags after each spend date that count as current.

    Raises
    ------
    ValueError
        If the evaluation needs the full date axis, which leaves no
        measured horizon for *future* to be a share of, or if ``lags`` is
        past the measured horizon.
    """
    if reach.requires_full_axis or reach.max_lag is None:
        raise ValueError(
            "The spend probe could not bound this model's reach, so "
            "periods would be evaluated on the full date axis.  A future "
            "share against a horizon the model was measured not to "
            "respect is not a number; use "
            "split_incremental_contribution_over_time and its observed "
            "coordinate instead."
        )

    if lags > reach.max_lag:
        raise ValueError(
            f"horizon must be in 0..{reach.max_lag} (the measured "
            f"carryover lags), got {lags}"
        )
