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
"""Link function abstraction for MMM models.

Provides the :class:`LinkFunction` enum and the :class:`LinkSpec` strategy
hierarchy that centralise all link-dependent logic (inverse link, default
likelihood, default intercept prior, target validation, and total-media
contribution graph construction).
"""

from __future__ import annotations

import numbers
import warnings
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
import pymc.dims as pmd
import xarray as xr
from pymc_extras.prior import Censored, Prior, Scaled
from pytensor.xtensor import math as ptxm
from pytensor.xtensor.type import XTensorVariable
from scipy.special import erfcx
from scipy.stats import truncnorm

from pymc_marketing.names.mmm import Dim, Var
from pymc_marketing.special_priors import MaskedPrior

if TYPE_CHECKING:
    import pymc as pm


class LinkFunction(StrEnum):
    """Supported link functions for the MMM."""

    IDENTITY = "identity"
    LOG = "log"


#: ``pymc_marketing.special_priors`` classes admitted as identity-link
#: likelihoods.  They are matched by class name, not by a distribution name
#: accepted by ``Prior(...)``, and are passed directly as the likelihood.
SPECIAL_PRIOR_LIKELIHOODS = frozenset({"LogNormalPrior"})

#: Likelihoods whose ``mu`` parameter is on the scale of the response, so the
#: additive decomposition under the identity link is in the units of the target.
#: This is about units only.  ``mu`` still need not equal ``E[y]``: under
#: ``TruncatedNormal`` it does not, so ``*_original_scale`` will not reconcile
#: against the posterior predictive mean.  See issue #2834.
#: Three ``pymc.dims`` likelihoods take ``mu`` on the response scale and are
#: still left out.  ``Poisson`` and ``NegativeBinomial`` are discrete while the
#: likelihood is observed on the target divided by ``target_scale``, which is
#: not integer-valued, so they cannot be used under this model at all.
#: ``Beta`` needs the target inside ``(0, 1)``, which the scaling does not
#: guarantee.  :meth:`LinkSpec.validate_likelihood_support` now rejects a
#: target outside any of those supports at build time (issue #2835) rather
#: than letting it through to an ``-inf`` logp, but that check says nothing
#: about whether ``mu`` is on the response scale, which is what this set is
#: for.
#: Entries are ``pymc`` distribution names plus ``SPECIAL_PRIOR_LIKELIHOODS``,
#: which are class names because ``SpecialPrior`` objects have no
#: ``distribution`` attribute.
RESPONSE_SCALE_LIKELIHOODS = (
    frozenset(
        {
            "Normal",
            "StudentT",
            "TruncatedNormal",
            "Gamma",
            "Laplace",
            "InverseGamma",
        }
    )
    | SPECIAL_PRIOR_LIKELIHOODS
)

#: Likelihoods whose ``mu`` parameter is on some other scale, mapped to the name
#: of that scale.  Rejected under the identity link.
NON_RESPONSE_SCALE_LIKELIHOODS = {"LogNormal": "log"}

# TODO(pymc-devs/pymc#8676): drop a row once the pinned pymc refuses it;
# test_mu_overriding_parameters_match_pymc fails when that happens.
#: Parameters that, when all given, make pymc ignore the ``mu`` the model
#: passes in, by distribution name.  pymc reads them before ``mu``, so the
#: linear predictor would have no path to the observed variable.
#: ``InverseGamma`` defaults ``beta`` to 1 when only ``alpha`` is given.
#: The second item is the parameter that keeps ``mu`` in use.  ``Beta`` takes
#: ``nu`` rather than ``sigma``, since its ``sigma`` must stay below
#: ``sqrt(mu * (1 - mu))``.
MU_OVERRIDING_PARAMETERS = {
    "Gamma": (frozenset({"alpha", "beta"}), "sigma"),
    "InverseGamma": (frozenset({"alpha"}), "sigma"),
    "Beta": (frozenset({"alpha", "beta"}), "nu"),
}

#: Likelihoods allowed for the non-identity links, which each need one specific
#: distributional form for their counterfactual decomposition to be correct.
LINK_LIKELIHOODS = {LinkFunction.LOG: frozenset({"LogNormal"})}


#: Likelihoods whose identity-link mean correction is an offset rather than a
#: factor, so it cannot be folded into a scale.
ADDITIVE_CORRECTION_LIKELIHOODS = frozenset({"TruncatedNormal"})

#: Key of the baseline term in a counterfactual contribution dataset.  Under
#: the identity link a correction that belongs to the noise distribution is
#: added here rather than spread across the component contributions.
BASELINE_PART = "intercept"

#: Name of the Deterministic holding the inverse link of the linear predictor
#: on the original scale, ``original_scale_transform(mu)``.  Under
#: ``link="log"`` it is ``exp(mu) * target_scale``, the LogNormal median, and
#: ``MMM.build_model`` registers it.  It is a prediction without observation
#: noise; the predictive draws of the target on the original scale are
#: ``y_original_scale = y * target_scale`` under every link (issue #3132).
MU_ORIGINAL_SCALE = Var.MU_ORIGINAL_SCALE

#: Prior wrappers that hold another distribution and move its mean off ``mu``,
#: so no identity-link mean correction is defined for them.  Matched by type
#: rather than by the absence of a ``parameters`` attribute, so that a wrapper
#: gaining one does not turn a hard error into wrong mean-scale numbers.
WRAPPER_LIKELIHOODS: tuple[type, ...] = (Censored, Scaled)


def _check_studentt_mean_exists(
    posterior: xr.Dataset,
    likelihood: Prior,
    output_var: str,
) -> None:
    """Raise if the StudentT degrees of freedom leave the mean undefined.

    ``E[y]`` exists only for ``nu > 1``.  ``nu`` may be fixed or sampled, so
    check whichever applies.  A single draw at or below 1 is enough: ``E[y]``
    does not exist for that draw, so the posterior of the mean-scale
    contributions has a hole in it and cannot be summarised.  The message
    reports how many draws are affected, since one stray draw and a posterior
    concentrated below 1 need different fixes.

    A hierarchical ``nu`` carries dimensions beyond ``(chain, draw)``, so the
    count reduces over those first: a draw is unusable as soon as any one of
    its cells is at or below 1, and reporting the raw number of cells would
    overstate how much of the posterior is affected.
    """
    nu = likelihood.parameters.get("nu")
    if nu is None:
        return

    if isinstance(nu, Prior):
        nu_name = f"{output_var}_nu"
        # Sampled but absent from the posterior: nothing to check against.
        # This is the pre-sampling path, where the caller has no draws yet.
        if nu_name not in posterior:
            return
        nu_values = posterior[nu_name]
        smallest = float(nu_values.min())
        below = nu_values <= 1
        sample_dims = [dim for dim in ("chain", "draw") if dim in below.dims]
        extra_dims = [dim for dim in below.dims if dim not in sample_dims]
        if sample_dims and extra_dims:
            below = below.any(extra_dims)
        unit = "draws" if sample_dims else "posterior values"
        share = f" {int(below.sum())} of {below.size} {unit} are at or below 1, and the"
    else:
        smallest = float(np.min(nu))
        share = " The"

    if smallest <= 1:
        raise ValueError(
            f"A StudentT likelihood has no mean when nu <= 1, so mean-scale "
            f"contributions are undefined.{share} smallest value found is "
            f"{smallest:.4g}. Use central_tendency='median', or keep nu above 1."
        )


def _response_scale_likelihoods_display() -> str:
    """Render ``RESPONSE_SCALE_LIKELIHOODS`` for user-facing messages.

    ``SPECIAL_PRIOR_LIKELIHOODS`` are listed separately from the ``Prior``
    distribution names to stop readers from trying
    ``Prior("LogNormalPrior", ...)``.
    """
    names = sorted(RESPONSE_SCALE_LIKELIHOODS - SPECIAL_PRIOR_LIKELIHOODS)
    special = ", ".join(
        f"pymc_marketing.special_priors.{name}"
        for name in sorted(SPECIAL_PRIOR_LIKELIHOODS)
    )
    return (
        f"{names} (Prior distribution names) or a {special} instance passed "
        "directly as the likelihood"
    )


def _unwrap_masked(likelihood: Prior | MaskedPrior) -> Prior:
    """Return the prior inside any ``MaskedPrior`` layers of *likelihood*.

    A masked likelihood observes only the active cells of its mask, but the
    distribution it wraps still decides the scale of ``mu``, its support and
    its mean correction, so those checks dispatch on the inner prior.
    """
    # MaskedPrior cannot wrap another MaskedPrior (it holds no ``deepcopy``
    # for a nested wrap to survive), so one level is enough.
    if isinstance(likelihood, MaskedPrior):
        likelihood = likelihood.prior
    return likelihood


def _masked_values(likelihood: Prior | MaskedPrior) -> np.ndarray | None:
    """Boolean mask values of a masked likelihood, or ``None`` if unmasked."""
    if isinstance(likelihood, MaskedPrior):
        return np.asarray(likelihood.mask.values, dtype=bool)
    return None


def _distribution_name(likelihood: Prior) -> str:
    """Return the distribution name of *likelihood*.

    Wrappers such as ``Censored`` hold another prior in ``distribution``
    instead of a name, so unwrap until a name is reached.  Objects without a
    ``distribution`` at all, such as the ``SpecialPrior`` subclasses, fall
    back to their class name, so the checks below compare a real name rather
    than ``None``.  A ``MaskedPrior`` reports the name of the prior it wraps:
    masking changes which cells are observed, not the distribution.
    """
    likelihood = _unwrap_masked(likelihood)
    dist = getattr(likelihood, "distribution", None)
    while dist is not None and not isinstance(dist, str):
        dist = getattr(dist, "distribution", None)
    return dist if dist is not None else type(likelihood).__name__


def _reject_mu_overriding_parameters(likelihood: Prior) -> None:
    """Raise if *likelihood* has parameters that make pymc ignore ``mu``.

    ``Censored`` holds the parameters on the prior it wraps, which is always
    a plain ``Prior``, so one level of unwrapping is enough.  A
    ``MaskedPrior`` is unwrapped first: it holds its parameters on the prior
    it wraps, and masking does not change whether ``mu`` is ignored.
    """
    likelihood = _unwrap_masked(likelihood)
    inner = likelihood.distribution if isinstance(likelihood, Censored) else likelihood
    entry = MU_OVERRIDING_PARAMETERS.get(getattr(inner, "distribution", ""))
    if entry is None:
        return
    overriding, keeps_mu = entry
    given = set(inner.parameters)
    if overriding <= given:
        dist_name = inner.distribution
        # Everything but keeps_mu goes: Beta ignores nu when sigma is given.
        drop = ", ".join(sorted(given - {keeps_mu}))
        raise ValueError(
            f"Likelihood '{dist_name}' given {drop} ignores 'mu': pymc builds "
            "it without the linear predictor, so no channel, control or "
            f"intercept term would reach the target. Drop {drop}; with 'mu' "
            f"from the model, '{dist_name}' needs only a '{keeps_mu}'. "
            "A model already fitted with this likelihood must be refit: its "
            "posterior never saw the target through 'mu'."
        )


def _reject_wrapped_likelihood(likelihood: Prior, *, calibration: bool = False) -> None:
    """Raise for a wrapper likelihood, whose mean is not a function of ``mu`` alone.

    Wrappers such as ``Censored`` and ``Scaled`` resolve to the name of the
    distribution they hold but move its mean, so ``E[y]`` is not the
    ``mu``-based mean of that distribution under either link.  Rejected before
    any mean correction is dispatched on the held name, rather than silently
    returning median-scale numbers labelled as means.

    The remedy depends on the caller.  When *reporting* the model
    (:meth:`LinkSpec.to_mean_scale`, :meth:`LinkSpec.mean_scale_factor`) the
    median-scale number is a well-defined summary the user may read instead.
    When *calibrating* (:meth:`LinkSpec.mean_ratio_tensor`) the value being
    matched is an observed readout whose scale is fixed by how it was
    measured, so ``"median"`` is only right when that value is itself a
    latent-median quantity; the message says so rather than sending the
    caller from a safe refusal into a silent miscalibration.

    Named types first, so that the day pymc-extras gives a wrapper its own
    ``parameters`` the hard error stays a hard error instead of turning into
    wrong numbers.  The duck-typed arm stays as the catch-all for a wrapper
    this module has not been told about.  It is narrower than the check in
    :meth:`LinkSpec.validate_likelihood_support` on purpose: a ``SpecialPrior``
    such as ``LogNormalPrior`` has parameters and passes.

    Parameters
    ----------
    likelihood : Prior
        The likelihood prior to check.
    calibration : bool, default ``False``
        Whether the caller is building a calibration target rather than
        reporting the model; selects the message.

    Raises
    ------
    ValueError
        If *likelihood* is one of ``WRAPPER_LIKELIHOODS`` or has no
        ``parameters`` attribute.
    """
    # A masked likelihood observes a subset of cells but does not move the
    # mean off ``mu`` (the inner prior decides that), so it is not a wrapper
    # for this check: dispatch on the prior it wraps.
    if isinstance(likelihood, MaskedPrior) and _distribution_name(likelihood) in {
        "LogNormal",
        "TruncatedNormal",
    }:
        # Their mean corrections need the likelihood scale on the full grid,
        # but a masked likelihood stores it over the active cells only
        # (``f"{output_var}_active_sigma"``), so the lookups below would
        # fail with a message about a missing or fixed sigma that is untrue.
        raise ValueError(
            f"Mean-scale correction is not supported for a masked likelihood "
            f"('{_distribution_name(likelihood)}'): its scale is stored over "
            "the active cells, so the full-grid correction cannot read it. "
            "Use central_tendency='median'."
        )
    likelihood = _unwrap_masked(likelihood)
    if not (
        isinstance(likelihood, WRAPPER_LIKELIHOODS)
        or getattr(likelihood, "parameters", None) is None
    ):
        return
    dist_name = _distribution_name(likelihood)
    wrapper = type(likelihood).__name__
    # Censored resolves to the name it holds, Scaled to its own, so naming
    # both would read as "Scaled holding 'Scaled'".
    held = "" if dist_name == wrapper else f" holding '{dist_name}'"
    if calibration:
        raise ValueError(
            f"Observed-outcome (mean-scale) calibration is not supported for a "
            f"wrapped likelihood ({wrapper}{held}): the wrapper moves the "
            f"observed mean off any 'mu'-based quantity, so the increment would "
            f"be the latent, not the observed, lift. central_tendency='median' "
            f"calibrates the median-scale lift of the latent response (before "
            f"censoring or any other wrapper) and is appropriate only when the "
            f"calibration values are themselves such latent-median quantities, "
            f"not an observed experiment readout."
        )
    raise ValueError(
        f"No mean correction is defined for a wrapped likelihood "
        f"({wrapper}{held}). The "
        f"wrapper moves the mean off 'mu', so the contributions cannot "
        f"be read as means. Use central_tendency='median'."
    )


def _label_parameter(
    value: Any,
    likelihood: Prior,
    parameter: str,
) -> Any:
    """Attach dimension names to a non-scalar fixed likelihood parameter.

    A truncation bound or a fixed scale handed to ``Prior`` as a bare array
    carries no dimension names, so arithmetic against ``posterior["mu"]``
    would fall back to positional numpy broadcasting.  That is wrong here: the
    identity link registers ``mu`` without transposing it, so its dimension
    order is whatever the linear predictor happened to produce.  A
    per-``country`` value on a panel model then either raises an opaque shape
    error or, worse, lines up against ``date`` and silently corrects the wrong
    cells.

    PyMC broadcasts a parameter array against the prior's ``dims`` by
    right-alignment, so the trailing ``dims`` are the parameter's own.
    Labelling it with them reproduces what the likelihood itself did and lets
    xarray align by name.

    Scalars are returned untouched: they broadcast unambiguously and stay
    plain floats, which keeps the ``erfcx`` branches out of xarray.
    """
    if np.ndim(value) == 0:
        return value

    array = np.asarray(value)
    dims = likelihood.dims
    dims = (dims,) if isinstance(dims, str) else tuple(dims or ())
    if array.ndim > len(dims):
        raise ValueError(
            f"The truncation correction cannot place the {array.ndim}-dimensional "
            f"'{parameter}': the likelihood declares dims {dims}, which is too "
            f"few to name its axes. Declare the likelihood's dims, pass a scalar "
            f"'{parameter}', or use central_tendency='median'."
        )
    return xr.DataArray(array, dims=dims[len(dims) - array.ndim :])


def _positive(likelihood: Prior, observed: np.ndarray):
    return ~(observed > 0), "strictly positive"


def _unit_interval(likelihood: Prior, observed: np.ndarray):
    return ~((observed > 0) & (observed < 1)), "strictly inside (0, 1)"


def _non_negative_integer(likelihood: Prior, observed: np.ndarray):
    return ~((observed >= 0) & (observed == np.floor(observed))), (
        "a non-negative integer"
    )


def _within_truncation(likelihood: Prior, observed: np.ndarray):
    """Check *observed* against whichever of ``lower``/``upper`` is a number.

    A bound given as a ``Prior`` or an array is left alone: the support then
    varies per draw or per element, so there is no single interval to report.
    """
    parameters = getattr(likelihood, "parameters", {})
    bounds = {
        name: parameters[name]
        for name in ("lower", "upper")
        if isinstance(parameters.get(name), numbers.Real)
        and not isinstance(parameters.get(name), bool)
    }
    if not bounds:
        return None

    mask = ~np.isfinite(observed)
    if "lower" in bounds:
        mask |= observed < bounds["lower"]
    if "upper" in bounds:
        mask |= observed > bounds["upper"]

    described = " and ".join(f"{name} {value}" for name, value in bounds.items())
    return mask, f"within its truncation ({described})"


def _attribute_violation(offending: np.ndarray, target_scale) -> str:
    """Describe the likely cause of *offending*, the violating observed values.

    An exact ``0.0`` is ambiguous.  ``build_model`` rewrites a NaN or infinite
    ratio to ``0.0``, so it can be the clamp's output, but a target that
    genuinely contains zeros produces the same value under a healthy scale,
    and that is by far the more common case.  The two are only
    distinguishable with the scale in hand: the clamp fires for a finite
    target exactly when the scale has a zero entry.  Without it, name both
    rather than assert one.
    """
    if not np.all(offending == 0.0):
        return " Fix the target, or choose a likelihood whose support covers it."

    zeros = (
        " Every violating value is exactly 0.0."
        " That is either a zero in the target itself, which this likelihood"
        " cannot observe, or the value build_model writes when"
        " 'target / target_scale' is NaN or infinite."
    )

    if target_scale is None:
        return (
            zeros + " Check the target for zeros and 'target_scale' for a zero entry."
        )

    if np.any(np.asarray(target_scale, dtype=float) == 0.0):
        return (
            zeros + " 'target_scale' has a zero entry, which a target slice"
            " whose maximum is zero produces, so the scale is the cause"
            " rather than the target's own values."
        )

    return (
        zeros + " 'target_scale' has no zero entry, so these are zeros in the"
        " target rather than a scaling artefact. Remove or impute them, or"
        " choose a likelihood whose support includes zero."
    )


#: Support checks by distribution name.  Each returns the mask of violating
#: values and a description of what was required, or ``None`` when the
#: distribution carries no checkable bound.  Distributions absent from this
#: mapping are not checked: ``Normal``, ``StudentT`` and ``Laplace`` are
#: unbounded, and anything unrecognised already draws a warning from
#: :meth:`LinkSpec.validate_likelihood_compatibility`.
_SUPPORT_CHECKS = {
    "LogNormal": _positive,
    "Gamma": _positive,
    "InverseGamma": _positive,
    "Beta": _unit_interval,
    "Poisson": _non_negative_integer,
    "NegativeBinomial": _non_negative_integer,
    "TruncatedNormal": _within_truncation,
}


class LinkSpec(ABC):
    """Strategy object that centralises all link-dependent behaviour.

    Subclasses implement the six link-specific decisions:

    * :meth:`inverse_link` -- map the linear predictor to the response scale.
    * :meth:`default_likelihood` -- default likelihood prior.
    * :meth:`default_intercept` -- default intercept prior.
    * :meth:`validate_target` -- fit-time target checks.
    * :meth:`create_media_contribution_deterministic` -- graph for
      ``total_media_contribution_original_scale`` (and, under the log link,
      :data:`MU_ORIGINAL_SCALE`).
    * :meth:`channel_incremental_contribution` -- the per-channel level change
      a cost-per-target calibration constrains, registered under
      :attr:`channel_increment_var`.

    One concrete helper is shared by all links:
    :meth:`create_total_response_deterministic` (the mu-effect objective
    ``total_response_original_scale``, registered by ``MMM.build_model`` only
    when the model has mu effects).  :meth:`mean_ratio_tensor` is concrete too:
    it returns ``None`` unless the link overrides it.
    """

    link: LinkFunction

    #: Name of the Deterministic holding :meth:`channel_incremental_contribution`.
    #: A name ending in ``_original_scale`` is rebuilt on load with
    #: ``MMM.add_original_scale_contribution_variable``, so only a link whose
    #: increment *is* that transform of a model variable may use one.
    channel_increment_var: str

    @abstractmethod
    def inverse_link(self, mu: XTensorVariable) -> XTensorVariable:
        """Map the linear predictor *mu* to the response scale."""

    @abstractmethod
    def default_likelihood(self, dims: tuple[str, ...]) -> Prior:
        """Return the default likelihood prior for this link."""

    @abstractmethod
    def default_intercept(self, dims: tuple[str, ...]) -> Prior:
        """Return the default intercept prior for this link."""

    @abstractmethod
    def validate_target(self, y: np.ndarray) -> None:
        """Validate that *y* is compatible with this link function.

        Raises
        ------
        ValueError
            If the target values are incompatible.
        """

    @abstractmethod
    def original_scale_transform(
        self,
        variable: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        """Transform a model variable to the original (response) scale.

        Parameters
        ----------
        variable : XTensorVariable
            A model variable in the linear-predictor space.
        target_scale : XTensorVariable
            The target scaling factor.

        Returns
        -------
        XTensorVariable
            The variable expressed in original scale.
        """

    @abstractmethod
    def create_media_contribution_deterministic(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> None:
        """Register total media contribution deterministic nodes.

        Creates ``total_media_contribution_original_scale`` (and, for the log
        link, :data:`MU_ORIGINAL_SCALE`) as :func:`pmd.Deterministic` nodes.
        """

    @abstractmethod
    def channel_incremental_contribution(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        r"""Per-channel, per-date level change from removing that channel's term.

        The change in the response (original scale) at date :math:`t` when
        channel :math:`c`'s term :math:`m_{t,c}` is dropped from the linear
        predictor, every other term held fixed:

        .. math::

            \Delta_{t,c} = \text{inv}(\mu_t) - \text{inv}(\mu_t - m_{t,c})

        on the ``target_scale``.  For a channel whose spend reaches the
        response only through ``channel_contribution`` -- no ``mu_effect``
        reads its spend -- dropping its term is the same as setting its spend
        to zero over the fitted window, so :math:`\sum_t \Delta_{t,c}` is the
        all-time spend counterfactual of
        :class:`~pymc_marketing.mmm.incrementality.Incrementality`, and it is
        what :meth:`~pymc_marketing.mmm.mmm.MMM.add_cost_per_target_calibration`
        constrains.

        :math:`\text{inv}(\mu)` is the conditional **median** of the response
        (the mean too, under the identity link with a ``Normal`` likelihood);
        :meth:`mean_ratio_tensor` is the factor to the conditional mean.

        Parameters
        ----------
        mu_var : XTensorVariable
            The finalized linear predictor, carrying ``date`` and ``dims`` in
            any order (``MMM.build_model`` transposes it to ``("date", *dims)``
            under the log link only).
        channel_contribution : XTensorVariable
            The per-channel term of the linear predictor, dims
            ``("date", *dims, "channel")``.
        target_scale : XTensorVariable
            The target scaling factor.

        Returns
        -------
        XTensorVariable
            The increment, dims ``("date", *dims, "channel")``, on the
            original scale of the target.
        """

    def mean_ratio_tensor(
        self,
        model: pm.Model,
        likelihood: Prior,
        output_var: str = Var.Y,
    ) -> XTensorVariable | None:
        """Graph counterpart of :meth:`_mean_ratio` for a channel increment.

        The factor taking :meth:`channel_incremental_contribution` from the
        median to the conditional-mean scale, built from *model*'s own
        likelihood parameters so that it can enter a likelihood term (a
        cost-per-target calibration) rather than post-process a posterior.

        ``None`` by default, meaning the increment is the same on both scales.
        That holds for the identity link with every likelihood whose mean is
        ``mu``.  Under ``TruncatedNormal`` the mean also moves through the
        truncation offset, which is not a factor; like
        ``MMM.compute_counterfactual_contributions_dataset``, the increment
        leaves that offset out.  A wrapper likelihood (``Censored``,
        ``Scaled``) is refused on every link, as :meth:`to_mean_scale` and
        :meth:`mean_scale_factor` refuse it: the wrapper moves the observed
        mean off any ``mu``-based quantity, so no increment on the mean scale
        can be built from the graph.

        Parameters
        ----------
        model : pm.Model
            The model whose likelihood parameters the factor is built from.
        likelihood : Prior
            The likelihood prior the model was built with.  The refusal
            dispatches on it, not on the model's variables.
        output_var : str, default ``"y"``
            Name of the observed variable, used to locate the likelihood
            parameters in *model*.

        Returns
        -------
        XTensorVariable or None
            The factor, with the dims of the likelihood parameters it is built
            from, or ``None`` when the link needs none.

        Raises
        ------
        ValueError
            If *likelihood* is a wrapper.
        """
        _reject_wrapped_likelihood(likelihood, calibration=True)
        return None

    def create_total_response_deterministic(
        self,
        mu_var: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> None:
        """Register ``total_response_original_scale``.

        The total predicted response (original scale, scalar per draw),
        computed via :meth:`original_scale_transform` so it is correct for
        every link.  Because ``mu_var`` already includes every additive
        mu-effect, this is the natural objective for optimizing an effect's
        lever, or a mediated funnel path, jointly with media
        (:class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer` with
        ``response_variable="total_response_original_scale"``).

        The result is a scalar: the sum reduces **every** dimension, so a model
        with extra dims (geo, product) totals across all of them. That is the
        right contract for a single shared budget, and the wrong one if segments
        hold separate budgets -- those want a per-segment objective and a
        constraint per segment.

        Parameters
        ----------
        mu_var : XTensorVariable
            The finalized linear predictor, including every mu effect.
        target_scale : XTensorVariable
            The target scaling factor.

        Warnings
        --------
        Unlike ``total_media_contribution_original_scale``, this quantity
        includes the (approximately constant) baseline response.  For the
        default mean utility the ``argmax`` is unchanged, but a risk-adjusted
        utility function shifts the mean/variance trade-off, so those should
        prefer a media or effect contribution response variable.  In an
        optimization model the sum also runs over the full date coord, which
        includes the ``adstock_periods`` carry-over tail, so an event window
        landing in that tail would be optimized against periods outside the
        intended plan.

        This is a response total, not a media attribution: for the
        direct-versus-mediated decomposition see
        :class:`~pymc_marketing.mmm.incrementality.Incrementality`, which
        computes proper counterfactuals.

        Under the log link this sums ``exp(mu) * target_scale``, the conditional
        *median* rather than the mean; :meth:`mean_scale_factor` is the factor
        between them. The argmax is unaffected, since that factor is per-draw
        and budget-independent, but a reader taking the value itself as the
        expected response is off by it.
        """
        pmd.Deterministic(
            Var.TOTAL_RESPONSE_ORIGINAL_SCALE,
            self.original_scale_transform(mu_var, target_scale).sum(),
        )

    @abstractmethod
    def to_mean_scale(
        self,
        dataset: xr.Dataset,
        posterior: xr.Dataset,
        likelihood: Prior,
        target_scale: xr.DataArray,
        output_var: str = Var.Y,
    ) -> xr.Dataset:
        """Rescale a median-scale contribution dataset to the response mean.

        Counterfactual contributions are computed on the **conditional
        median** of the response (the inverse link applied to ``mu``).  Where
        the conditional mean differs from the median, this applies the
        correction and returns the mean-scale dataset.

        The correction's *form* is link-dependent, which is why this applies
        it rather than returning a factor.  Under the log link the model is
        multiplicative in the components, so a proportional factor is right.
        Under the identity link the discrepancy belongs to the noise
        distribution rather than to any component, so it is added to the
        baseline term instead of being spread across all of them.

        Parameters
        ----------
        dataset : xr.Dataset
            Median-scale counterfactual contributions, one variable per
            component, including an ``"intercept"`` baseline term.
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``.
        likelihood : Prior
            The likelihood prior.  Under the identity link the correction
            depends on it, not only on the link.
        target_scale : xr.DataArray
            The target scaling factor.  ``dataset`` is in target units while
            the likelihood parameters are on the scaled axis.
        output_var : str, default ``"y"``
            Name of the observed variable, used to locate the likelihood
            parameters in the posterior.

        Returns
        -------
        xr.Dataset
            The dataset on the conditional-mean scale.
        """

    def mean_correction(
        self,
        posterior: xr.Dataset,
        output_var: str = Var.Y,
    ) -> xr.DataArray:
        """Per-draw factor converting median-scale outputs to the response mean.

        .. deprecated:: 1.2.0
            Use :meth:`to_mean_scale`, or :meth:`mean_scale_factor` where a
            factor is what the caller needs.  A single multiplicative factor
            cannot express the identity-link correction, which depends on the
            likelihood and is additive rather than proportional.

        Parameters
        ----------
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``.
        output_var : str, default ``"y"``
            Name of the observed variable, used to locate the likelihood
            scale parameter in the posterior.

        Returns
        -------
        xr.DataArray
            The multiplicative correction with ``(chain, draw, ...)`` dims
            (broadcasting over ``date``).

        Raises
        ------
        ValueError
            Under the identity link, where the right correction depends on the
            likelihood this signature cannot see.  See
            :meth:`IdentityLinkSpec.mean_correction`.
        """
        warnings.warn(
            f"{type(self).__name__}.mean_correction is deprecated, use "
            f"to_mean_scale instead. A single factor cannot express the "
            f"identity-link correction, which depends on the likelihood and "
            f"is additive rather than proportional.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._mean_ratio(posterior, output_var)

    def mean_scale_factor(
        self,
        posterior: xr.Dataset,
        likelihood: Prior,
        output_var: str = Var.Y,
    ) -> xr.DataArray:
        """Return the mean correction as a multiplicative factor.

        For callers that fold the correction into a scale rather than applying
        it to a contribution dataset.  Raises where the correction is not
        expressible as a factor, which is the whole reason
        :meth:`to_mean_scale` exists.

        Parameters
        ----------
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``.
        likelihood : Prior
            The likelihood prior.  Under the identity link the correction
            depends on it, not only on the link.
        output_var : str, default ``"y"``
            Name of the observed variable, used to locate the likelihood
            parameters in the posterior.

        Returns
        -------
        xr.DataArray
            The multiplicative correction with ``(chain, draw, ...)`` dims
            (broadcasting over ``date``).

        Raises
        ------
        ValueError
            If ``E[y]`` is undefined for *likelihood*, or if the correction for
            this link and likelihood is additive.

        Warns
        -----
        UserWarning
            If no correction is known for *likelihood*, in which case the
            factor is ``1``.
        """
        # Shared with to_mean_scale so both entry points reject and warn about
        # the same likelihoods. as_factor lets the link that has an additive
        # correction refuse it here, rather than the base class testing which
        # subclass it is.
        self._validate_mean_defined(posterior, likelihood, output_var, as_factor=True)
        return self._mean_ratio(posterior, output_var)

    def _validate_mean_defined(
        self,
        posterior: xr.Dataset,
        likelihood: Prior,
        output_var: str,
        as_factor: bool = False,
    ) -> None:
        """Raise or warn where ``E[y]`` is undefined or unknown for *likelihood*.

        No-op by default, for a link whose :meth:`validate_likelihood_compatibility`
        leaves nothing to check at this point.  Both built-in links override
        it: the identity link dispatches on the likelihood, and the log link
        refuses the wrappers its validator looks through.

        Parameters
        ----------
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``.
        likelihood : Prior
            The likelihood prior to check.
        output_var : str
            Name of the observed variable.
        as_factor : bool, default ``False``
            Whether the caller needs the correction as a multiplicative
            factor, which a link whose correction is additive must refuse.
        """
        return None

    def _mean_ratio(
        self,
        posterior: xr.Dataset,
        output_var: str = Var.Y,
    ) -> xr.DataArray:
        """Return the mean/median ratio, ``1`` unless a link overrides it."""
        return xr.DataArray(1.0)

    @staticmethod
    def validate_likelihood_compatibility(
        link: LinkFunction, likelihood: Prior
    ) -> None:
        """Raise if *likelihood* is incompatible with *link*.

        The criterion is whether ``mu`` lives on the scale of the response.
        Under the identity link every contribution Deterministic is a share of
        ``mu``, so a likelihood that places ``mu`` on another scale (LogNormal
        places it on the log scale) turns each ``*_original_scale`` variable
        into a delta on that other scale multiplied by ``target_scale``, which
        is not a contribution in any units.  Likelihoods that are not
        recognised warn instead of raising, so custom priors keep building.

        The log link requires LogNormal so that the counterfactual
        decomposition (``exp(mu) - exp(mu - media)``) is correct.

        The error message tells the reader to flip ``link`` and rebuild rather
        than refit.  That works because the likelihood is handed the linear
        predictor directly and ``inverse_link`` is never applied to it, so
        ``link='identity'`` and ``link='log'`` with the same likelihood give
        the same observed-variable graph and the same free variables.  Only
        the ``*_original_scale`` Deterministics differ, so an existing
        posterior is reinterpreted rather than invalidated.

        Parameters
        ----------
        link : LinkFunction
            The link function used by the model.
        likelihood : Prior
            The likelihood distribution prior.

        Raises
        ------
        ValueError
            If the combination is known to produce incorrect downstream
            decomposition or optimisation results, or if the likelihood is
            given parameters that make pymc ignore ``mu`` (see
            :data:`MU_OVERRIDING_PARAMETERS`), which would leave the linear
            predictor with no path to the target.

        Warns
        -----
        UserWarning
            If the likelihood is not one whose ``mu`` scale is known.
        """
        dist_name = _distribution_name(likelihood)

        if link == LinkFunction.IDENTITY:
            if dist_name in NON_RESPONSE_SCALE_LIKELIHOODS:
                scale = NON_RESPONSE_SCALE_LIKELIHOODS[dist_name]
                raise ValueError(
                    f"Likelihood '{dist_name}' is not compatible with "
                    f"link='identity'. Its 'mu' is on the {scale} scale, not on "
                    f"the scale of the target, so every '*_original_scale' "
                    f"contribution would be a {scale}-scale delta multiplied by "
                    "'target_scale'. Use link='log' with LogNormal (it needs a "
                    "strictly positive target), or keep link='identity' with a "
                    "likelihood whose 'mu' is the response scale: "
                    f"{_response_scale_likelihoods_display()}. "
                    "To repair an already saved model without refitting:\n"
                    "    kwargs = MMM.idata_to_init_kwargs(idata)\n"
                    "    kwargs['link'] = 'log'  # or edit "
                    "kwargs['model_config']['likelihood']\n"
                    "    mmm = MMM(**kwargs)"
                )
            _reject_mu_overriding_parameters(likelihood)
            if dist_name not in RESPONSE_SCALE_LIKELIHOODS:
                warnings.warn(
                    f"Likelihood '{dist_name}' is "
                    "not a known response-scale likelihood. With "
                    "link='identity' the contribution decomposition assumes "
                    "'mu' is on the scale of the target. Check that it is "
                    "before reading '*_original_scale' variables. Known "
                    "response-scale likelihoods: "
                    f"{_response_scale_likelihoods_display()}.",
                    UserWarning,
                    stacklevel=2,
                )
            return

        allowed = LINK_LIKELIHOODS.get(link, frozenset())
        if dist_name not in allowed:
            raise ValueError(
                f"Likelihood '{dist_name}' is not compatible with link='{link.value}'. "
                f"Allowed likelihoods for link='{link.value}': {sorted(allowed)}. "
                f"Using an incompatible likelihood will produce incorrect "
                f"decomposition and optimisation results."
            )
        _reject_mu_overriding_parameters(likelihood)

    @staticmethod
    def validate_likelihood_support(
        likelihood: Prior, observed, target_scale=None
    ) -> None:
        """Raise if *observed* falls outside the support of *likelihood*.

        *observed* is the value the likelihood is given, which is the target
        divided by ``target_scale`` rather than the target itself.  The two
        differ in sign whenever the scale is negative, which
        ``DataDerivedScaling`` allows because it reduces with ``max``/``mean``
        rather than their absolute values, so this check cannot be run against
        the raw target.  ``build_model`` clamps a NaN or infinite ratio to
        ``0.0``, which is finite but outside every positive-only support, and
        this check reports that too.

        Without it a target outside the support builds without complaint and
        fails later as an ``-inf`` logp with nothing naming the cause.

        Unrecognised distributions are not checked and do not warn:
        :meth:`validate_likelihood_compatibility` already warns for those, and
        a second warning on the same line would say nothing new.

        Parameters
        ----------
        likelihood : Prior
            The likelihood distribution prior.
        observed : np.ndarray or XTensorVariable
            The values handed to the likelihood.  A symbolic variable is
            evaluated only once a distribution with a checkable support has
            been found, so the default ``Normal`` costs no compile.
        target_scale : array-like, optional
            The scale the target was divided by.  Used only to attribute a
            violation made of exact zeros: those are the clamp's output when
            the scale has a zero entry, and ordinary target values when it
            does not.  Omit it and the error names both possibilities rather
            than picking one.

        Raises
        ------
        ValueError
            If any observed value lies outside the support.
        """
        # A masked likelihood's inner prior keeps its own support, but only
        # the active cells are observed, so the check below runs on those
        # cells alone: an inactive cell may hold anything (it is commonly
        # zero-filled) without being a support violation.
        masked_values = _masked_values(likelihood)
        likelihood = _unwrap_masked(likelihood)

        if not isinstance(getattr(likelihood, "distribution", None), str):
            # Anything whose own ``distribution`` is not a name is either a
            # wrapper such as ``Censored`` or a ``SpecialPrior`` subclass.
            # ``_distribution_name`` reports the inner name for those, but the
            # inner support is not theirs: censoring at zero is precisely what
            # makes a zero observation valid under ``LogNormal``, so applying
            # it would reject the data the wrapper exists for.  The special
            # priors validate their own observations instead.
            return

        dist_name = _distribution_name(likelihood)
        check = _SUPPORT_CHECKS.get(dist_name)
        if check is None:
            return

        if hasattr(observed, "eval"):
            try:
                observed = observed.eval()
            except Exception:
                # A check that can break model construction for a graph it did
                # not anticipate is worse than no check.
                return

        # After ``_align_masked_likelihood`` the mask has the data grid's
        # shape, so the observed values always match it.
        values = np.asarray(observed, dtype=float)
        if masked_values is not None:
            values = values.ravel()[masked_values.ravel()]
        violation = check(likelihood, values)
        if violation is None:
            return

        mask, requirement = violation
        count = int(np.count_nonzero(mask))
        if not count:
            return

        message = (
            f"Likelihood '{dist_name}' requires the observed target to be "
            f"{requirement}, but {count} of {mask.size} values are not. "
            "The likelihood observes the target divided by 'target_scale', "
            "not the raw target, so a value that looks valid in the original "
            "units can still fall outside the support. Without this check the "
            "model would build and then sample an '-inf' logp."
        )

        raise ValueError(message + _attribute_violation(values[mask], target_scale))


class IdentityLinkSpec(LinkSpec):
    """Identity link: ``E[y] = mu * target_scale``."""

    link = LinkFunction.IDENTITY
    # The increment is channel_contribution * target_scale, exactly what
    # add_original_scale_contribution_variable registers under this name, so
    # the two share one node and the name is rebuilt on load.
    channel_increment_var = Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE

    def inverse_link(self, mu: XTensorVariable) -> XTensorVariable:
        """Return *mu* unchanged (identity transform)."""
        return mu

    def default_likelihood(self, dims: tuple[str, ...]) -> Prior:
        """Return ``Normal`` likelihood prior."""
        return Prior(
            "Normal",
            sigma=Prior("HalfNormal", sigma=2, dims=dims),
            dims=(Dim.DATE, *dims),
        )

    def default_intercept(self, dims: tuple[str, ...]) -> Prior:
        """Return ``Normal(0, 2)`` intercept prior."""
        return Prior("Normal", mu=0, sigma=2, dims=dims)

    def validate_target(self, y: np.ndarray) -> None:
        """No-op: identity link accepts any target values."""

    def original_scale_transform(
        self,
        variable: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        """Return ``variable * target_scale``."""
        return variable * target_scale

    def create_media_contribution_deterministic(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> None:
        """Register additive ``total_media_contribution_original_scale``."""
        pmd.Deterministic(
            Var.TOTAL_MEDIA_CONTRIBUTION_ORIGINAL_SCALE,
            (channel_contribution.sum(dim=Dim.DATE) * target_scale).sum(),
        )

    def channel_incremental_contribution(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        """Return ``channel_contribution * target_scale``.

        Under the identity link the base term cancels in the difference, so the
        increment is the contribution itself -- the same tensor
        ``add_original_scale_contribution_variable(["channel_contribution"])``
        registers as ``channel_contribution_original_scale``.
        """
        return channel_contribution * target_scale

    def to_mean_scale(
        self,
        dataset: xr.Dataset,
        posterior: xr.Dataset,
        likelihood: Prior,
        target_scale: xr.DataArray,
        output_var: str = Var.Y,
    ) -> xr.Dataset:
        """Apply the identity-link mean correction, which depends on *likelihood*.

        ``mu`` is in the units of the target, so most response-scale
        likelihoods have ``E[y] == mu`` and nothing to do.  ``TruncatedNormal``
        is the exception: clipping shifts the mean off ``mu`` by an amount that
        belongs to the noise distribution, not to any component of the linear
        predictor.  The offset is therefore added to the baseline term and the
        component contributions are left alone.

        Raises
        ------
        ValueError
            If no mean correction is defined for *likelihood*, or if
            ``TruncatedNormal`` needs the baseline term and *dataset* has none.

        Warns
        -----
        UserWarning
            If no correction is known for *likelihood*, in which case *dataset*
            is returned unchanged, on the median scale.
        """
        self._validate_mean_defined(posterior, likelihood, output_var)

        if _distribution_name(likelihood) in ADDITIVE_CORRECTION_LIKELIHOODS:
            if BASELINE_PART not in dataset:
                raise ValueError(
                    f"The truncation correction is added to the "
                    f"'{BASELINE_PART}' term, which is missing from the "
                    f"contribution dataset (found "
                    f"{sorted(dataset.data_vars)}). Use "
                    f"central_tendency='median'."
                )
            offset = self._truncation_offset(posterior, likelihood, output_var)
            corrected = dataset.copy()
            corrected[BASELINE_PART] = corrected[BASELINE_PART] + offset * target_scale
            return corrected

        # Everything the validator let through has E[y] == mu, so the
        # median-scale dataset is already on the mean scale.
        return dataset

    def _validate_mean_defined(
        self,
        posterior: xr.Dataset,
        likelihood: Prior,
        output_var: str,
        as_factor: bool = False,
    ) -> None:
        """Reject the identity-link likelihoods whose ``E[y]`` is not ``mu``.

        Both :meth:`to_mean_scale` and :meth:`mean_scale_factor` go through
        here, so a likelihood that cannot be corrected is caught whichever
        entry point the caller uses.

        Parameters
        ----------
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``; unused, kept
            for the signature shared with the other links.
        likelihood : Prior
            The likelihood prior to check.
        output_var : str
            Name of the observed variable; unused, kept for the signature
            shared with the other links.
        as_factor : bool, default ``False``
            Whether the caller needs a multiplicative factor, which the
            likelihoods with an additive correction cannot provide.

        Raises
        ------
        ValueError
            If *likelihood* is a wrapper, has ``mu`` off the response scale,
            has no mean, or (when *as_factor*) needs an additive correction.

        Warns
        -----
        UserWarning
            If no correction is known for *likelihood*.
        """
        dist_name = _distribution_name(likelihood)

        _reject_wrapped_likelihood(likelihood)

        # validate_likelihood_compatibility rejects these at build time, so a
        # model cannot reach here with one. Rejected again rather than warned
        # about, because 'mu' is not even in the units of the target.
        if dist_name in NON_RESPONSE_SCALE_LIKELIHOODS:
            scale = NON_RESPONSE_SCALE_LIKELIHOODS[dist_name]
            raise ValueError(
                f"Likelihood '{dist_name}' has 'mu' on the {scale} scale, not "
                f"on the scale of the target, so there is no mean correction "
                f"for it under link='identity'. Use link='log', or "
                f"central_tendency='median'."
            )

        if as_factor and dist_name in ADDITIVE_CORRECTION_LIKELIHOODS:
            raise ValueError(
                f"The mean correction for '{dist_name}' under link='identity' "
                f"is an offset, not a factor, so it cannot be folded into a "
                f"scale. Use central_tendency='median'."
            )

        if dist_name == "StudentT":
            _check_studentt_mean_exists(
                posterior, _unwrap_masked(likelihood), output_var
            )
        elif dist_name not in RESPONSE_SCALE_LIKELIHOODS:
            warnings.warn(
                f"No mean correction is known for likelihood '{dist_name}' under "
                f"link='identity', so the contributions are returned on the median "
                f"scale. Check whether E[y] equals 'mu' for it before reading them "
                f"as means.",
                UserWarning,
                # This runs one frame below the public entry point, so 3 lands on
                # the caller of to_mean_scale / mean_scale_factor.
                stacklevel=3,
            )

    def mean_correction(
        self,
        posterior: xr.Dataset,
        output_var: str = Var.Y,
    ) -> xr.DataArray:
        """Refuse: the identity-link correction needs the likelihood.

        .. versionremoved:: 1.2.0
            This override never returns a value.  It is a removal rather than
            a deprecation on purpose: the only thing it could return is ``1``,
            which is wrong for ``TruncatedNormal``, so there is no behaviour
            left to warn about and keep.  Use :meth:`to_mean_scale`, or
            :meth:`mean_scale_factor` where a factor is what the caller needs.

        The base implementation returns ``1``, which was the legacy behaviour
        and is wrong for ``TruncatedNormal``.  Rather than keep returning a
        known-wrong number from a public method, this refuses and names the
        replacements.  Which correction applies is decided by the likelihood,
        and this signature cannot see it.

        Parameters
        ----------
        posterior : xr.Dataset
            Unused; kept for the inherited signature.
        output_var : str, default ``"y"``
            Unused; kept for the inherited signature.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError(
            "IdentityLinkSpec.mean_correction is removed and no longer "
            "returns a value: under link='identity' the right correction "
            "depends on the likelihood, which this signature cannot see, and "
            "returning 1 is wrong for TruncatedNormal. Use to_mean_scale to "
            "correct a contribution dataset, or mean_scale_factor to get a "
            "factor."
        )

    @staticmethod
    def _truncation_offset(
        posterior: xr.Dataset,
        likelihood: Prior,
        output_var: str,
    ) -> xr.DataArray:
        r"""Return ``E[y] - mu`` for a truncated Normal, per draw and date.

        For ``y`` truncated to ``[lower, upper]`` with ``alpha = (lower - mu)
        / sigma`` and ``beta = (upper - mu) / sigma``:

        .. math::

            E[y] - \mu = \sigma \,
                \frac{\phi(\alpha) - \phi(\beta)}{\Phi(\beta) - \Phi(\alpha)}

        One-sided truncation is evaluated through ``erfcx`` rather than that
        expression directly, since the ratio loses all precision far from the
        bound.  The value is the same.
        """
        if Var.MU not in posterior:
            raise ValueError(
                "Mean-scale contributions under link='identity' with a "
                "TruncatedNormal likelihood need 'mu' in the posterior, which "
                "was not found. Models fitted before 1.2.0, where 'mu' was "
                "first registered under the identity link, have to be "
                "refitted; otherwise use central_tendency='median'."
            )

        parameters = _unwrap_masked(likelihood).parameters

        # A fixed sigma never reaches the posterior, but it is usable directly.
        # Labelled like the bounds: a fixed per-cell scale is just as prone to
        # aligning against the wrong axis of an untransposed mu.
        sigma_name = f"{output_var}_sigma"
        if sigma_name in posterior:
            sigma = posterior[sigma_name]
        elif "sigma" in parameters and not isinstance(parameters["sigma"], Prior):
            sigma = _label_parameter(parameters["sigma"], likelihood, "sigma")
        else:
            raise ValueError(
                f"The truncation correction needs the likelihood scale, which "
                f"is neither in the posterior as '{sigma_name}' nor a fixed "
                f"'sigma' on the prior. A tau-parameterised TruncatedNormal "
                f"lands here too. Use central_tendency='median'."
            )

        bounds = {}
        for bound, default in (("lower", -np.inf), ("upper", np.inf)):
            value = parameters.get(bound, default)
            if isinstance(value, Prior):
                raise ValueError(
                    f"The truncation correction needs a fixed '{bound}' bound, "
                    f"but it was given a prior. Use central_tendency='median'."
                )
            bounds[bound] = _label_parameter(value, likelihood, bound)

        mu = posterior[Var.MU]
        alpha = (bounds["lower"] - mu) / sigma
        beta = (bounds["upper"] - mu) / sigma

        # The textbook ratio cancels to zero once the truncation point is about
        # ten sigma from mu, which the identity link permits, and returns nan
        # there.  erfcx is the scaled complementary error function, which keeps
        # the one-sided cases exact and is a ufunc, so it stays vectorised.
        # scipy.stats.truncnorm is exact too but roughly 2000x slower, which
        # matters on a full posterior.
        # np.all, because a bound may be an array (labelled by _label_parameter):
        # a partly infinite one is not one-sided everywhere, so it falls through
        # to the two-sided branch, which handles infinite entries correctly
        # (only more slowly).
        root_two = np.sqrt(2.0)
        if np.all(np.isposinf(bounds["upper"])):
            offset = sigma * np.sqrt(2 / np.pi) / erfcx(alpha / root_two)
        elif np.all(np.isneginf(bounds["lower"])):
            offset = -sigma * np.sqrt(2 / np.pi) / erfcx(-beta / root_two)
        else:
            # Two-sided truncation. The direct form returns inf or nan once
            # both bounds sit on the same side of mu, since numerator and
            # denominator both underflow. scipy handles the whole range; it is
            # far slower, but a two-sided likelihood is uncommon and
            # correctness comes first.
            offset = xr.apply_ufunc(
                lambda a, b, m, s: truncnorm.mean(a, b, loc=m, scale=s) - m,
                alpha,
                beta,
                mu,
                sigma,
            )

        # A labelled bound or scale can lead the broadcast and leave the result
        # transposed. Correct either way, since the caller adds it to the
        # baseline term by name, but a returned array whose axis order depends
        # on which parameters happened to be vectors is a trap for anyone
        # reading .values.
        return offset.transpose(*mu.dims, ...)


class LogLinkSpec(LinkSpec):
    r"""Log link: ``median(y) = exp(mu) * target_scale``.

    The likelihood is ``LogNormal(mu, sigma)``, so ``exp(mu)`` is the
    conditional **median** of the response, not its mean
    (``E[y] = exp(mu + sigma**2 / 2) * target_scale``).  All predictions and
    counterfactual contributions are computed on this median scale; use the
    ``central_tendency="mean"`` option (which applies :meth:`to_mean_scale`,
    the ``exp(sigma**2 / 2)`` factor) to obtain mean-scale quantities.
    """

    link = LinkFunction.LOG
    # No _original_scale suffix: under this link that suffix means
    # exp(variable) * target_scale, and there is no variable whose transform
    # the increment is, so build_from_idata could not rebuild it.
    channel_increment_var = Var.CHANNEL_INCREMENTAL_CONTRIBUTION

    def inverse_link(self, mu: XTensorVariable) -> XTensorVariable:
        """Return ``exp(mu)`` (the conditional median of the LogNormal response)."""
        return ptxm.exp(mu)

    def default_likelihood(self, dims: tuple[str, ...]) -> Prior:
        """Return ``LogNormal`` likelihood prior."""
        return Prior(
            "LogNormal",
            sigma=Prior("HalfNormal", sigma=0.5, dims=dims),
            dims=(Dim.DATE, *dims),
        )

    def default_intercept(self, dims: tuple[str, ...]) -> Prior:
        """Return ``Normal(0, 5)`` intercept prior (wider for log-scale)."""
        return Prior("Normal", mu=0, sigma=5, dims=dims)

    def validate_target(self, y: np.ndarray) -> None:
        """Raise ``ValueError`` if *y* contains non-positive values.

        This is a link-level rule about the target, not the ``LogNormal``
        support check.  The two are easy to confuse because the log link
        always uses ``LogNormal``, but they test different arrays: this one
        runs on the raw target before scaling, while
        :meth:`LinkSpec.validate_likelihood_support` runs on
        ``target / target_scale``, which is what the likelihood observes.  A
        target that is entirely negative fails here and passes there, because
        a negative ``target_scale`` makes the ratio positive.
        """
        if np.any(y <= 0):
            raise ValueError(
                "All target values must be strictly positive when using "
                "link='log' (LogNormal likelihood). Found non-positive "
                "values in the target. Consider removing or imputing zeros/negatives."
            )

    def original_scale_transform(
        self,
        variable: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        """Return ``exp(variable) * target_scale``."""
        return ptxm.exp(variable) * target_scale

    def create_media_contribution_deterministic(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> None:
        """Register counterfactual ``total_media_contribution_original_scale`` and :data:`MU_ORIGINAL_SCALE`.

        The counterfactual ``exp(mu) - exp(mu - media)`` is a median-scale
        delta for whatever variable the likelihood puts ``mu`` on.  Under a
        ``Censored(LogNormal)`` likelihood that is the latent uncensored
        variable, so the result describes unconstrained demand rather than the
        observed clipped response.  Note that
        :meth:`LogLinkSpec.validate_target` rejects any non-positive target,
        so the zero-inflated data that left-censoring at zero is meant for
        cannot be fitted under this link at all.

        :data:`MU_ORIGINAL_SCALE` is ``exp(mu) * target_scale``, the LogNormal
        median per date: the same ``original_scale_transform`` applied to
        ``mu`` that the ``*_original_scale`` opt-in applies to a component.
        It is not the output variable: ``y_original_scale`` stays
        ``y * target_scale``, the predictive draws with observation noise.
        """
        mu_media = channel_contribution.sum(dim=Dim.CHANNEL)
        y_hat = ptxm.exp(mu_var) * target_scale
        y_hat_no_media = ptxm.exp(mu_var - mu_media) * target_scale

        pmd.Deterministic(
            Var.TOTAL_MEDIA_CONTRIBUTION_ORIGINAL_SCALE,
            (y_hat - y_hat_no_media).sum(dim=Dim.DATE).sum(),
        )

        pmd.Deterministic(Var.MU_ORIGINAL_SCALE, y_hat.transpose(Dim.DATE, ...))

    def channel_incremental_contribution(
        self,
        mu_var: XTensorVariable,
        channel_contribution: XTensorVariable,
        target_scale: XTensorVariable,
    ) -> XTensorVariable:
        r"""Return ``target_scale * exp(mu) * (1 - exp(-channel_contribution))``.

        This is :math:`s\,(e^{\mu_t} - e^{\mu_t - m_{t,c}})`, the median-scale
        response with channel *c*'s factor removed, written with ``expm1`` so a
        small :math:`m_{t,c}` does not cancel.  The baseline :math:`s\,e^{\mu_t}`
        enters as a weight: a dollar in a strong week moves more of the
        response than a dollar in a weak one, which is a property of the
        multiplicative model, not of this formula.

        It is on the **median** scale, like every other original-scale node
        the log link registers.  The conditional-mean increment is this times
        :meth:`mean_ratio_tensor`, :math:`\exp(\sigma^2 / 2)`, which carries the
        dims of the likelihood scale (``dims`` by default), so it moves each
        cell's ratio by that cell's factor rather than every ratio by one.
        """
        return -ptxm.expm1(-channel_contribution) * ptxm.exp(mu_var) * target_scale

    def to_mean_scale(
        self,
        dataset: xr.Dataset,
        posterior: xr.Dataset,
        likelihood: Prior,
        target_scale: xr.DataArray,
        output_var: str = Var.Y,
    ) -> xr.Dataset:
        """Multiply by the LogNormal mean/median ratio.

        The log-link model is multiplicative in the components, so the
        proportional form is the right one here.  :meth:`_validate_mean_defined`
        is called first, so that both entry points reject the same likelihoods
        on every link.
        """
        self._validate_mean_defined(posterior, likelihood, output_var)
        return dataset * self._mean_ratio(posterior, output_var)

    def _validate_mean_defined(
        self,
        posterior: xr.Dataset,
        likelihood: Prior,
        output_var: str,
        as_factor: bool = False,
    ) -> None:
        """Refuse a wrapper likelihood; every other log-link likelihood is LogNormal.

        :meth:`validate_likelihood_compatibility` pins the log link to
        ``LogNormal`` but looks through ``Censored``, so a censored model
        reaches here with an observed mean that is not
        ``exp(mu + sigma**2 / 2)``.  The factor would then be the latent mean
        correction, labelled as the observed one.

        Parameters
        ----------
        posterior : xr.Dataset
            Posterior group of the fitted model's ``DataTree``; unused.
        likelihood : Prior
            The likelihood prior to check.
        output_var : str
            Name of the observed variable; unused.
        as_factor : bool, default ``False``
            Unused: the LogNormal correction is always a factor.

        Raises
        ------
        ValueError
            If *likelihood* is a wrapper.
        """
        _reject_wrapped_likelihood(likelihood)

    def _mean_ratio(
        self,
        posterior: xr.Dataset,
        output_var: str = Var.Y,
    ) -> xr.DataArray:
        r"""Return ``exp(sigma**2 / 2)``, the LogNormal mean/median ratio.

        For ``y \sim \text{LogNormal}(\mu, \sigma)`` the conditional median is
        ``exp(mu)`` while the conditional mean is ``exp(mu + sigma**2 / 2)``.
        The ratio ``exp(sigma**2 / 2)`` therefore rescales a median-based
        quantity to the mean.

        Raises
        ------
        ValueError
            If the likelihood scale ``f"{output_var}_sigma"`` is not present
            in the posterior (e.g. a fixed-sigma likelihood), so the mean
            correction cannot be computed.
        """
        sigma_name = f"{output_var}_sigma"
        if sigma_name not in posterior:
            raise ValueError(
                f"Mean-scale contributions require a sampled likelihood scale "
                f"'{sigma_name}' in the posterior, which was not found. This "
                f"happens when the LogNormal sigma is fixed rather than given a "
                f"prior. Use central_tendency='median' or give sigma a prior."
            )
        return np.exp(posterior[sigma_name] ** 2 / 2)

    def mean_ratio_tensor(
        self,
        model: pm.Model,
        likelihood: Prior,
        output_var: str = Var.Y,
    ) -> XTensorVariable | None:
        r"""Return ``exp(sigma**2 / 2)`` built from *model*'s likelihood scale.

        The graph counterpart of :meth:`_mean_ratio`, with the same
        requirements: the likelihood has to be a plain ``LogNormal`` (a
        ``Censored`` one is refused first, before the scale is looked up,
        because the model still carries ``y_sigma`` and the factor would be
        the latent, not the observed, mean correction), and the scale has to
        be a model variable, ``f"{output_var}_sigma"``.

        Parameters
        ----------
        model : pm.Model
            The model holding the likelihood scale.
        likelihood : Prior
            The likelihood prior the model was built with.
        output_var : str, default ``"y"``
            Name of the observed variable.

        Returns
        -------
        XTensorVariable
            The factor, with the dims of the likelihood scale.

        Raises
        ------
        ValueError
            If *likelihood* is a wrapper, or if ``f"{output_var}_sigma"`` is
            not a variable of *model* (e.g. a fixed-sigma likelihood).
        """
        _reject_wrapped_likelihood(likelihood, calibration=True)
        sigma_name = f"{output_var}_sigma"
        if sigma_name not in model.named_vars:
            raise ValueError(
                f"A mean-scale increment requires the likelihood scale "
                f"'{sigma_name}' as a model variable, which was not found. This "
                f"happens when the LogNormal sigma is fixed rather than given a "
                f"prior. Give sigma a prior. central_tendency='median' "
                f"calibrates the median-scale increment, a factor of "
                f"exp(sigma**2 / 2) below the mean increment an experiment "
                f"measures (per cell of the likelihood scale), so it is "
                f"appropriate only when the calibration values were derived "
                f"from median-scale quantities."
            )
        return ptxm.exp(model[sigma_name] ** 2 / 2)


LINK_SPECS: dict[LinkFunction, type[LinkSpec]] = {
    LinkFunction.IDENTITY: IdentityLinkSpec,
    LinkFunction.LOG: LogLinkSpec,
}


def get_link_spec(link: LinkFunction) -> LinkSpec:
    """Return the :class:`LinkSpec` instance for *link*."""
    cls = LINK_SPECS.get(link)
    if cls is None:
        raise ValueError(
            f"Unsupported link function: '{link}'. "
            f"Supported: {[lf.value for lf in LinkFunction]}"
        )
    return cls()
