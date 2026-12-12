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
"""What the package knows about the adstock kernel."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from pymc_marketing.mmm.components.adstock import (
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    NoAdstock,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.mmm.incrementality.posterior import (
    quiet_posterior_predictive_log,
    transformation_parameters,
)
from pymc_marketing.mmm.spend_reach import _PKG_PREFIX
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.names.mmm import Dim

if TYPE_CHECKING:
    from pymc_marketing.mmm.components.adstock import AdstockTransformation


LAG_DIM = Dim.TIME_SINCE_EXPOSURE
"""Adstock lag dimension, an alias of ``Dim.TIME_SINCE_EXPOSURE`` in :mod:`pymc_marketing.names.mmm`."""


BUILTIN_ADSTOCKS = (
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    NoAdstock,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)


CUSTOM_ADSTOCK_NOTE = (
    "This model's adstock is not one of the built-in ones.  The allocation reads "
    "it as a linear convolution, and it passed a homogeneity check (doubling "
    "the spend doubles the kernel), which does not prove linearity.  If it is "
    "not a linear convolution, the allocation is wrong even if the columns add "
    "up."
)


def kernel_trailing_lags(l_max: int, mode: ConvMode) -> int:
    """Lags after a spend date that the adstock kernel itself reaches.

    Follows the padding in
    :func:`~pymc_marketing.mmm.transformers.batched_convolution`: ``After``
    places the kernel's ``l_max`` weights on lags ``0 .. l_max - 1``, ``Overlap``
    centres them so ``l_max // 2`` fall after the spend date, and ``Before``
    places them all on or before it.
    :meth:`~pymc_marketing.mmm.counterfactual.EvaluationWindows.build` builds a
    window with carryover only for ``After``, whose range keeps one date of
    slack past the last lag; ``Overlap`` and ``Before`` are evaluated on the
    full axis, where the range ends at the last fitted date.

    The one definition of how far a plain kernel carries.  :class:`~pymc_marketing.mmm.incrementality.Incrementality`
    passes it to :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.measure` as
    the floor under the measured horizon, and, where no horizon is reported,
    uses it as the floor under the lower bound on how far a period's carryover
    runs.

    Parameters
    ----------
    l_max : int
        The adstock's number of kernel weights.
    mode : ConvMode
        The adstock's convolution mode.

    Returns
    -------
    int
        The last lag the kernel places weight on, ``0`` for ``Before``.

    Raises
    ------
    ValueError
        For an unknown mode.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.mmm.incrementality import kernel_trailing_lags
        from pymc_marketing.mmm.transformers import ConvMode

        kernel_trailing_lags(8, ConvMode.After)  # 7
        kernel_trailing_lags(8, ConvMode.Overlap)  # 4
        kernel_trailing_lags(8, ConvMode.Before)  # 0
    """
    if mode == ConvMode.After:
        return int(l_max - 1)
    if mode == ConvMode.Overlap:
        return int(l_max // 2)
    if mode == ConvMode.Before:
        return 0
    raise ValueError(f"Wrong Mode: {mode}, expected one of {', '.join(ConvMode)}")


def is_builtin_adstock(adstock: object) -> bool:
    """Whether *adstock* is exactly one of the library's own adstocks.

    The type is compared, not its ancestry: a subclass of a built-in adstock can
    override ``function`` with anything, so it is not known to be linear.  The
    classes are listed in :data:`BUILTIN_ADSTOCKS`, not told apart by where
    they are defined, so moving one between modules cannot demote it.

    Parameters
    ----------
    adstock : object
        The model's adstock transformation.

    Returns
    -------
    bool
        ``True`` if its class is one of :data:`BUILTIN_ADSTOCKS`.
    """
    return type(adstock) in BUILTIN_ADSTOCKS


def _require_homogeneous_adstock(
    adstock: AdstockTransformation, weights: xr.DataArray, posterior: xr.Dataset
) -> None:
    """Refuse a custom adstock whose response to a unit impulse does not scale.

    The allocation reads the response to a unit impulse as a convolution kernel.
    That holds only if the adstock is linear, and a nonlinear one gives an
    allocation that is wrong, with the columns still reconciling under
    ``adstock_first=True``.  Doubling the impulse
    must double the response; this catches an adstock with a power or a
    saturation inside, but a pass is necessary, not sufficient, for linearity.

    Parameters
    ----------
    adstock : AdstockTransformation
        The model's adstock, not a built-in one.
    weights : xr.DataArray
        Its response to a unit impulse at *posterior*.
    posterior : xr.Dataset
        The draws *weights* were sampled at.

    Raises
    ------
    NotImplementedError
        If the response to a double impulse is not twice *weights*.
    """
    with quiet_posterior_predictive_log():
        doubled = adstock.sample_curve(
            parameters=posterior, amount=2.0, progressbar=False
        )
    if not np.allclose(doubled.values, 2 * weights.values, rtol=1e-5, atol=1e-12):
        raise NotImplementedError(
            "estimand='allocation' needs the adstock to be a linear convolution "
            f"(spend x kernel), but {type(adstock).__name__} does not scale: "
            "doubling the spend does not double its response, so the "
            "allocation would be wrong."
        )
    warnings.warn(CUSTOM_ADSTOCK_NOTE, UserWarning, skip_file_prefixes=(_PKG_PREFIX,))


def adstock_terms(weights: xr.DataArray, spend: xr.DataArray) -> Iterator[xr.DataArray]:
    """Yield each lag's term of the adstocked spend, lag by lag.

    Term ``l`` is :math:`w_l x_{t-l}` on every date :math:`t`, with spend before
    the first date taken as zero, as
    :func:`~pymc_marketing.mmm.transformers.batched_convolution` pads it under
    ``ConvMode.After``.  Their sum is the adstocked spend.

    Parameters
    ----------
    weights : xr.DataArray
        The adstock kernel, with a ``"time since exposure"`` lag dimension.
    spend : xr.DataArray
        The channel spend, with a ``date`` dimension.

    Yields
    ------
    xr.DataArray
        One lag's term, ``weights``'s dims less the lag, broadcast with
        ``spend``'s.
    """
    for lag in range(weights.sizes[Dim.TIME_SINCE_EXPOSURE]):
        yield weights.isel({Dim.TIME_SINCE_EXPOSURE: lag}, drop=True) * spend.shift(
            date=lag, fill_value=0.0
        )


def _adstock_parameters(fitted: FittedState, posterior: xr.Dataset) -> xr.Dataset:
    """Keep the posterior's draws, and only the adstock's own variables.

    Parameters
    ----------
    posterior : xr.Dataset
        The draws the kernel is sampled at.

    Returns
    -------
    xr.Dataset
        *posterior* without the variables the adstock does not read; see
        :func:`~pymc_marketing.mmm.incrementality.posterior.transformation_parameters`.
    """
    return transformation_parameters(posterior, fitted.model.adstock)


def adstock_kernel(
    fitted: FittedState, posterior: xr.Dataset, *, divides: bool
) -> xr.DataArray:
    """Sample the adstock's kernel at each posterior draw, and vet it.

    Everything the allocation needs to know about the kernel is checked
    here, from the posterior alone, so a kernel it cannot use is refused
    before any period is evaluated.

    Parameters
    ----------
    posterior : xr.Dataset
        The draws to evaluate the kernel at.
    divides : bool
        Whether the allocation divides by the adstocked spend, as the
        adstock-first shares do.  Only then must the weights be
        non-negative.

    Returns
    -------
    xr.DataArray
        The adstock of a unit impulse, with a ``"time since exposure"`` lag
        dimension of length ``l_max`` and the parameters' other dimensions.
        The draws are in the posterior's order and under its labels.

    Raises
    ------
    NotImplementedError
        If *divides* and a kernel weight is negative, or the adstock is a
        custom one that fails the homogeneity check.
    """
    adstock = fitted.model.adstock
    parameters = _adstock_parameters(fitted, posterior)
    with quiet_posterior_predictive_log():
        weights = adstock.sample_curve(parameters=parameters, progressbar=False)
    if divides and bool((weights < 0).any()):
        raise NotImplementedError(
            "estimand='allocation' needs the adstock's kernel weights to be "
            "non-negative: with a negative weight the adstocked spend can "
            "be zero or negative on a date where the contribution is not, "
            "and that date would be left out of the matrix."
        )
    if not is_builtin_adstock(adstock):
        _require_homogeneous_adstock(adstock, weights, parameters)
    return weights
