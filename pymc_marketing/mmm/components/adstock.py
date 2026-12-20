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
"""Adstock transformations for MMM.

Each of these transformations is a subclass of
:class:`pymc_marketing.mmm.components.adstock.AdstockTransformation`
and defines a function that takes a time series and returns the adstocked
version of it. The parameters of the function are the parameters
of the adstock transformation.

Examples
--------
Create a new adstock transformation:

.. code-block:: python

    from pymc_marketing.mmm import AdstockTransformation
    from pymc_extras.prior import Prior


    from pymc_marketing.serialization import serialization


    @serialization.register
    class MyAdstock(AdstockTransformation):
        def function(self, x, alpha):
            return x * alpha

        default_priors = {"alpha": Prior("HalfNormal", sigma=1)}

Plot the default priors for an adstock transformation:

.. code-block:: python

    from pymc_marketing.mmm import GeometricAdstock

    import matplotlib.pyplot as plt

    adstock = GeometricAdstock(l_max=15)
    prior = adstock.sample_prior()
    curve = adstock.sample_curve(prior)
    adstock.plot_curve(curve)
    plt.show()

"""

from __future__ import annotations

from inspect import signature
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import xarray as xr
from pydantic import Field, validate_call
from pymc_extras.prior import Prior
from pytensor.xtensor import as_xtensor

from pymc_marketing.mmm.components.base import (
    ParameterPriorException,
    SupportedPrior,
    Transformation,
)
from pymc_marketing.mmm.transformers import (
    ConvMode,
    WeibullType,
    binomial_adstock,
    delayed_adstock,
    geometric_adstock,
    weibull_adstock,
)
from pymc_marketing.names.mmm import Dim
from pymc_marketing.serialization import serialization


class AdstockTransformation(Transformation):
    """Subclass for all adstock functions.

    In order to use a custom saturation function, inherit from this class and define:

    - `function`: a function that takes x to adstock x, along a given `dim`
    - `default_priors`: dictionary with priors for every parameter in function

    Consider the predefined subclasses as examples.

    """

    prefix: str = "adstock"

    @validate_call
    def __init__(
        self,
        l_max: int = Field(
            ..., gt=0, description="Maximum lag for the adstock transformation."
        ),
        normalize: bool = Field(
            True, description="Whether to normalize the adstock values."
        ),
        mode: ConvMode = Field(ConvMode.After, description="Convolution mode."),
        priors: dict[str, SupportedPrior] | None = Field(
            default=None, description="Priors for the parameters."
        ),
        prefix: str | None = Field(None, description="Prefix for the parameters."),
    ) -> None:
        self.l_max = l_max
        self.normalize = normalize
        self.mode = mode

        super().__init__(priors=priors, prefix=prefix)

    def __repr__(self) -> str:
        """Representation of the adstock transformation."""
        return (
            f"{self.__class__.__name__}("
            f"prefix={self.prefix!r}, "
            f"l_max={self.l_max}, "
            f"normalize={self.normalize}, "
            f"mode={self.mode.name!r}, "
            f"priors={self.function_priors}"
            ")"
        )

    def to_dict(self) -> dict:
        """Convert the adstock transformation to a dictionary."""
        data = super().to_dict()

        data["l_max"] = self.l_max
        data["normalize"] = self.normalize
        data["mode"] = self.mode.name

        return data

    def sample_curve(
        self,
        parameters: xr.Dataset,
        amount: float = 1.0,
        **sample_prior_predictive_kwargs: Any,
    ) -> xr.DataArray:
        """Sample the adstock transformation given parameters.

        Parameters
        ----------
        parameters : xr.Dataset
            Dataset with parameter values.
        amount : float, optional
            Amount to apply the adstock transformation to, by default 1.0.
        sample_prior_predictive_kwargs : Any
            Pass kwargs to pm.sample_prior_predictive

        Returns
        -------
        xr.DataArray
            Adstocked version of the amount.

        """
        time_since = np.arange(0, self.l_max)
        coords = {
            Dim.TIME_SINCE_EXPOSURE: time_since,
        }
        x = np.zeros(self.l_max)
        x[0] = amount

        return self._sample_curve(
            var_name="adstock",
            parameters=parameters,
            x=x,
            coords=coords,
            **sample_prior_predictive_kwargs,
        )

    def cumulative_weights(
        self,
        parameters: xr.Dataset,
        horizon: int | None = None,
        **sample_posterior_predictive_kwargs: Any,
    ) -> xr.DataArray:
        r"""Share of the kernel's weight that lands within *horizon* periods.

        With the kernel :math:`w_0, \dots, w_{l_{max}-1}` on lags
        :math:`0 \dots l_{max}-1` after the spend period, this is

        .. math::

            C(c) = \frac{\sum_{l \le c} w_l}{\sum_{l < l_{max}} w_l}.

        Under ``normalize=True`` the weights already sum to one over the
        truncated kernel, so the denominator is one.  Under ``normalize=False``
        it is not, and dividing by it is what makes :math:`C` a share; the same
        kernel then gives the same :math:`C` whichever way it was built.

        The kernel is sampled once per posterior draw through
        :meth:`sample_curve`, so parameters with their own dimensions
        (``channel``, ``country``, ...) broadcast.  Nothing is reduced over
        draws: multiply :math:`C` by a contribution draw by draw and summarize
        last, because :math:`E[C]\,E[\text{contribution}] \ne
        E[C \cdot \text{contribution}]` whenever the two vary together.

        The share is of *modelled* value.  The kernel stops at ``l_max``, so
        nothing past it is attributed, however long the real carryover.

        A draw whose kernel is not finite has no share and gives ``NaN``.

        Parameters
        ----------
        parameters : xr.Dataset
            Dataset with the adstock's parameters, with ``chain`` and ``draw``
            dimensions, as :meth:`sample_curve` takes it.
        horizon : int or None, default=None
            Periods after the spend period that count, in ``0 .. l_max - 1``.
            ``0`` is the spend period alone and ``l_max - 1`` the whole kernel,
            for which :math:`C` is exactly one.  ``None`` returns every horizon
            on a ``"horizon"`` dimension, from one sampling of the kernel.
        sample_posterior_predictive_kwargs : Any
            Passed to :meth:`sample_curve`, for example ``progressbar=False``.

        Returns
        -------
        xr.DataArray
            :math:`C(\text{horizon})`, the shape of the sampled kernel without
            its ``"time since exposure"`` dimension; for ``horizon=None``, with a
            ``"horizon"`` dimension of length ``l_max`` in its place.

        Raises
        ------
        TypeError
            If *horizon* is not an integer.
        ValueError
            If *horizon* is outside ``0 .. l_max - 1``, or if ``mode`` is not
            ``ConvMode.After``: under ``Before`` and ``Overlap`` the kernel is
            placed on dates before the spend, so its first entries are not the
            spend period and a cumulative sum from lag 0 is not "current".

        Examples
        --------
        Share of a geometric adstock's weight within two periods of the spend:

        .. code-block:: python

            adstock = GeometricAdstock(l_max=8)
            parameters = adstock.sample_prior()
            share = adstock.cumulative_weights(parameters, horizon=2)
        """
        if self.mode != ConvMode.After:
            raise ValueError(
                "cumulative_weights needs mode=ConvMode.After, got "
                f"{self.mode!s}.  Under a leading kernel the first entries are "
                "not the spend period, so their cumulative sum is not the share "
                "that lands within a horizon."
            )

        if horizon is not None and (
            isinstance(horizon, bool) or not isinstance(horizon, int | np.integer)
        ):
            raise TypeError(f"horizon must be an integer or None, got {horizon!r}.")

        if horizon is not None and not 0 <= horizon <= self.l_max - 1:
            raise ValueError(
                f"horizon must be in 0..{self.l_max - 1} (the periods after the "
                f"spend period that the kernel of l_max={self.l_max} covers), "
                f"got {horizon}."
            )

        weights = self.sample_curve(parameters, **sample_posterior_predictive_kwargs)
        lag = Dim.TIME_SINCE_EXPOSURE

        # Dividing by the cumulative sum's own last entry makes the whole kernel
        # exactly one, so the share beyond it is exactly zero; a sum taken in
        # another order can differ from it in the last bit.
        cumulative = weights.cumsum(lag)
        curve = cumulative / cumulative.isel({lag: -1})

        if horizon is None:
            curve = curve.rename({lag: "horizon"}).assign_coords(
                horizon=np.arange(self.l_max)
            )
            return curve.rename("cumulative_weights")

        return curve.isel({lag: horizon}, drop=True).rename("cumulative_weights")


# Only a base for type checkers: at runtime the mixin derives from object, so it
# is not itself an AdstockTransformation and is skipped by anything collecting
# the subclasses. Type checkers still need the base to resolve the cooperative
# super().__init__ call and the members the mixin reads off the transformation.
if TYPE_CHECKING:
    _MixinBase = AdstockTransformation
else:
    _MixinBase = object


class _AlphaHalfLifeParametrization(_MixinBase):
    """Let a decay be parametrised by its retention rate or by its half-life.

    Mixed in ahead of :class:`AdstockTransformation` so that the
    ``function_priors`` setter, ``variable_mapping``, ``model_config`` and the
    prior checks all key off whichever parametrization is active. It is not a
    usable transformation on its own.

    Subclasses provide ``default_priors`` for the ``alpha`` parametrization,
    ``halflife_priors`` for the half-life one, and ``_alpha_from_halflife`` to
    map between them.
    """

    _alternative_parameters = ("alpha", "halflife")

    default_priors: dict[str, SupportedPrior]
    halflife_priors: dict[str, SupportedPrior]

    @validate_call
    def __init__(
        self,
        l_max: int = Field(
            ..., gt=0, description="Maximum lag for the adstock transformation."
        ),
        normalize: bool = Field(
            True, description="Whether to normalize the adstock values."
        ),
        mode: ConvMode = Field(ConvMode.After, description="Convolution mode."),
        priors: dict[str, SupportedPrior] | None = Field(
            default=None, description="Priors for the parameters."
        ),
        prefix: str | None = Field(None, description="Prefix for the parameters."),
        parametrization: Literal["alpha", "halflife"] | None = Field(
            None, description="Whether to parametrize the decay by alpha or half-life."
        ),
    ) -> None:
        prior_names = set(priors or {})

        if parametrization is None:
            parametrization = "halflife" if "halflife" in prior_names else "alpha"

        if parametrization == "halflife":
            # Shadows the class attribute so that variable_mapping, model_config
            # and the function_priors setter all key off halflife.
            self.default_priors = self.halflife_priors

        self.parametrization = parametrization

        # Priors for the inactive parametrization are rejected by the
        # function_priors setter, which this call assigns through.
        super().__init__(
            l_max=l_max,
            normalize=normalize,
            mode=mode,
            priors=priors,
            prefix=prefix,
        )

    @staticmethod
    def _alpha_from_halflife(halflife):
        """Map a half-life onto the retention rate of the decay."""
        raise NotImplementedError

    def _resolve_alpha(self, alpha, halflife):
        """Return the retention rate, from whichever parameter was given."""
        if (alpha is None) == (halflife is None):
            raise ValueError("Provide exactly one of 'alpha' and 'halflife'.")

        return alpha if halflife is None else self._alpha_from_halflife(halflife)

    @AdstockTransformation.function_priors.setter  # type: ignore[attr-defined]
    def function_priors(self, priors: dict[str, Any | Prior] | None) -> None:
        """Reject priors for the inactive parametrization before storing them.

        The base setter merges what it is given into ``default_priors``, so a
        prior for the inactive parameter would be kept, ignored when building
        the model, and then serialised alongside the parametrization into
        something that ``from_dict`` refuses to load.
        """
        if conflicting := (
            set(self._alternative_parameters) - {self.parametrization}
        ) & set(priors or {}):
            raise ValueError(
                f"Priors for {conflicting.pop()!r} are not used when"
                f" parametrization={self.parametrization!r}."
                f" 'alpha' and 'halflife' are alternatives, so pass a prior for"
                f" {self.parametrization!r} only."
            )

        AdstockTransformation.function_priors.fset(self, priors)  # type: ignore[attr-defined]

    def _has_defaults_for_all_arguments(self) -> None:
        """Check the priors of the active parametrization.

        ``alpha`` and ``halflife`` are alternatives, so only the one of the
        active parametrization needs a prior. Every other argument of
        ``function`` still does, which keeps the check meaningful for subclasses
        that override it.
        """
        function_signature = signature(self.function)

        # Drop the first one as assumed to be the data, and the dim kwarg
        parameters = set(list(function_signature.parameters.keys())[1:]) - {"dim"}
        parameters_that_need_priors = (
            parameters - set(self._alternative_parameters)
        ) | {self.parametrization}
        parameters_with_priors = set(self.default_priors)

        missing_priors = parameters_that_need_priors - parameters_with_priors
        missing_parameters = parameters_with_priors - parameters_that_need_priors

        if missing_priors or missing_parameters:
            raise ParameterPriorException(missing_priors, missing_parameters)

    def to_dict(self) -> dict:
        """Convert the adstock transformation to a dictionary."""
        data = super().to_dict()

        if self.parametrization != "alpha":
            data["parametrization"] = self.parametrization

        return data


@serialization.register
class BinomialAdstock(AdstockTransformation):
    """Wrapper around the binomial adstock function.

    Calls :func:`pymc_marketing.mmm.transformers.binomial_adstock` with the wrapper's
    ``l_max``, ``normalize`` and ``mode`` settings.

    Parameters
    ----------
    alpha : tensor
        Retention rate of the ad effect; must be between 0 and 1. Default prior:
        ``Prior("Beta", alpha=1, beta=3)``.

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np
        from pymc_marketing.mmm import BinomialAdstock

        rng = np.random.default_rng(0)

        adstock = BinomialAdstock(l_max=10)
        prior = adstock.sample_prior(random_seed=rng)
        curve = adstock.sample_curve(prior)
        adstock.plot_curve(curve, random_seed=rng)
        plt.show()

    """

    def function(self, x, alpha, *, dim: str):
        """Binomial adstock function."""
        return binomial_adstock(
            x,
            alpha=alpha,
            l_max=self.l_max,
            normalize=self.normalize,
            mode=self.mode,
            dim=dim,
        )

    default_priors = {"alpha": Prior("Beta", alpha=1, beta=3)}


@serialization.register
class GeometricAdstock(_AlphaHalfLifeParametrization, AdstockTransformation):
    r"""Wrapper around geometric adstock function.

    Calls :func:`pymc_marketing.mmm.transformers.geometric_adstock` with the wrapper's
    ``l_max``, ``normalize`` and ``mode`` settings.

    The decay can be parametrised either by the retention rate ``alpha`` (the
    default) or by the half-life of the ad effect. Since the weight at lag
    :math:`t` is :math:`\alpha^{t}`, a half-life :math:`h` corresponds to

    .. math::

        \alpha = 0.5^{1 / h}

    which maps any positive half-life into :math:`(0, 1)` and holds exactly for
    every ``l_max`` and either setting of ``normalize``. Under the half-life
    parametrisation the trace will contain ``adstock_halflife`` instead of
    ``adstock_alpha``.

    The two defaults are matched, implying a median ``alpha`` of 0.207 against
    0.206. The priors imply a median half-life of 0.44 periods. A custom
    half-life prior should keep its mass away from zero, where the likelihood
    goes numerically flat. The
    :ref:`adstock functions guide <adstock_functions_guide>` covers both points.

    Parameters
    ----------
    alpha : tensor
        Retention rate of the ad effect; must be between 0 and 1. Default prior:
        ``Prior("Beta", alpha=1, beta=3)``. Only used when
        ``parametrization="alpha"``.
    halflife : tensor
        Number of time periods after which the ad effect has decayed by half;
        must be positive. Default prior:
        ``Prior("InverseGamma", alpha=2.6, beta=1)``. Only used when
        ``parametrization="halflife"``.
    parametrization : str
        Either ``"alpha"`` or ``"halflife"``. When left unset it is inferred
        from the priors, defaulting to ``"alpha"``. Passing a prior for the
        parameter of the other parametrisation raises a ``ValueError``.
    fused : bool, optional
        If ``True``, evaluate via the Numba-lowered
        :class:`~pymc_marketing.mmm.fused_ops.FusedGeometricAdstockOp`. Helps
        most with multi-geo models under Numba. Numba and C backends only (not
        JAX samplers); second-order derivatives with respect to ``alpha`` are
        not implemented. By default ``False``.

    Examples
    --------
    Parametrise the decay by its half-life instead of the retention rate:

    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.mmm import GeometricAdstock

        adstock = GeometricAdstock(
            l_max=10,
            priors={"halflife": Prior("InverseGamma", alpha=4, beta=2)},
        )

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np
        from pymc_marketing.mmm import GeometricAdstock

        rng = np.random.default_rng(0)

        adstock = GeometricAdstock(l_max=10)
        prior = adstock.sample_prior(random_seed=rng)
        curve = adstock.sample_curve(prior)
        adstock.plot_curve(curve, random_seed=rng)
        plt.show()

    """

    def __init__(
        self,
        l_max: int,
        normalize: bool = True,
        mode: ConvMode = ConvMode.After,
        priors: dict[str, SupportedPrior] | None = None,
        prefix: str | None = None,
        parametrization: Literal["alpha", "halflife"] | None = None,
        fused: bool = False,
    ) -> None:
        if not isinstance(fused, bool):
            raise TypeError(f"fused must be a bool, got {type(fused).__name__}")
        self.fused = fused
        super().__init__(
            l_max=l_max,
            normalize=normalize,
            mode=mode,
            priors=priors,
            prefix=prefix,
            parametrization=parametrization,
        )

    def __repr__(self) -> str:
        """Representation of the geometric adstock transformation."""
        base = super().__repr__()
        if self.fused:
            return f"{base[:-1]}, fused=True)"
        return base

    def to_dict(self) -> dict:
        """Convert the geometric adstock transformation to a dictionary."""
        data = super().to_dict()
        if self.fused:
            data["fused"] = True
        return data

    @staticmethod
    def _alpha_from_halflife(halflife):
        """Map a half-life onto the retention rate of the decay."""
        return 0.5 ** (1.0 / halflife)

    def function(self, x, alpha=None, halflife=None, *, dim: str):
        """Geometric adstock function."""
        return geometric_adstock(
            x,
            alpha=self._resolve_alpha(alpha, halflife),
            l_max=self.l_max,
            normalize=self.normalize,
            mode=self.mode,
            dim=dim,
            fused=self.fused,
        )

    default_priors = {"alpha": Prior("Beta", alpha=1, beta=3)}
    # Implies approximately the default alpha prior under alpha = 0.5 ** (1 / h)
    halflife_priors = {"halflife": Prior("InverseGamma", alpha=2.6, beta=1)}


@serialization.register
class DelayedAdstock(_AlphaHalfLifeParametrization, AdstockTransformation):
    r"""Wrapper around delayed adstock function.

    Calls :func:`pymc_marketing.mmm.transformers.delayed_adstock` with the wrapper's
    ``l_max``, ``normalize`` and ``mode`` settings.

    The width of the response around the peak can be parametrised either by the
    retention rate ``alpha`` (the default) or by the half-life of the ad effect.
    Since the weight at lag :math:`\ell` is :math:`\alpha^{(\ell-\theta)^2}`, a
    half-life :math:`h` corresponds to

    .. math::

        \alpha = 2^{-1 / h^{2}},
        \qquad
        w_\ell = 2^{-\left(\frac{\ell-\theta}{h}\right)^{2}},

    which maps any positive half-life into :math:`(0, 1)` and holds exactly for
    every ``l_max`` and either setting of ``normalize``. Under the half-life
    parametrisation the trace will contain ``adstock_halflife`` instead of
    ``adstock_alpha``.

    Unlike :class:`GeometricAdstock`, where the half-life is a decay time
    measured from lag zero, here it is a half-width either side of the peak at
    ``theta``: the effect takes ``halflife`` periods to rise to its peak as well
    as to fall back from it.

    The two defaults are matched, implying a median ``alpha`` of 0.207 against
    0.206. The priors imply a median half-life of 0.66 periods. A custom
    half-life prior must have positive support and should keep its mass away
    from zero, where the likelihood goes numerically flat. The
    :ref:`adstock functions guide <adstock_functions_guide>` covers both points.

    Parameters
    ----------
    alpha : tensor
        Retention rate of the ad effect; must be between 0 and 1. Default prior:
        ``Prior("Beta", alpha=1, beta=3)``. Only used when
        ``parametrization="alpha"``.
    halflife : tensor
        Number of time periods between peak effectiveness and half of it; must be
        positive. Because the kernel is symmetric about ``theta``, this is both
        the time over which effectiveness rises from half to its peak and the
        time over which it decays from the peak back to half. Default prior:
        ``Prior("InverseGamma", alpha=9, beta=5.75)``. Only used when
        ``parametrization="halflife"``.
    theta : tensor
        Delay from exposure to peak effectiveness; must be between 0 and
        ``l_max - 1``. Default prior: ``Prior("HalfNormal", sigma=1)``. Used by
        both parametrisations, and passed to ``function`` by keyword only, so
        that a positional call cannot bind it to ``halflife`` by mistake.
    parametrization : str
        Either ``"alpha"`` or ``"halflife"``. When left unset it is inferred
        from the priors, defaulting to ``"alpha"``. Passing a prior for the
        parameter of the other parametrisation raises a ``ValueError``.
    fused : bool, optional
        If ``True``, evaluate via the Numba-lowered
        :class:`~pymc_marketing.mmm.fused_ops.FusedGeometricAdstockOp`. Helps
        most with multi-geo models under Numba. Numba and C backends only (not
        JAX samplers); second-order derivatives with respect to ``alpha`` are
        not implemented. By default ``False``.

    Examples
    --------
    Parametrise the width of the response by its half-life rather than by the
    retention rate. For weekly data the priors below say that the effect peaks a
    couple of weeks after exposure and takes about three weeks to move between
    half and peak effectiveness:

    .. code-block:: python

        import numpy as np
        from pymc_extras.prior import Prior
        from pymc_marketing.mmm import DelayedAdstock

        adstock = DelayedAdstock(
            l_max=12,
            priors={
                "halflife": Prior("LogNormal", mu=np.log(3), sigma=0.3),
                "theta": Prior("HalfNormal", sigma=2),
            },
        )

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np
        from pymc_marketing.mmm import DelayedAdstock

        rng = np.random.default_rng(0)

        adstock = DelayedAdstock(l_max=10)
        prior = adstock.sample_prior(random_seed=rng)
        curve = adstock.sample_curve(prior)
        adstock.plot_curve(curve, random_seed=rng)
        plt.show()

    """

    @staticmethod
    def _alpha_from_halflife(halflife):
        """Map a half-life onto the retention rate of the decay."""
        return 2.0 ** (-1.0 / halflife**2)

    def function(self, x, alpha=None, halflife=None, *, theta, dim: str):
        """Delayed adstock function."""
        return delayed_adstock(
            x,
            alpha=self._resolve_alpha(alpha, halflife),
            theta=theta,
            l_max=self.l_max,
            normalize=self.normalize,
            mode=self.mode,
            dim=dim,
        )

    default_priors = {
        "alpha": Prior("Beta", alpha=1, beta=3),
        "theta": Prior("HalfNormal", sigma=1),
    }
    # Implies approximately the default alpha prior under alpha = 2 ** (-1 / h**2)
    halflife_priors = {
        "halflife": Prior("InverseGamma", alpha=9, beta=5.75),
        "theta": Prior("HalfNormal", sigma=1),
    }


@serialization.register
class WeibullPDFAdstock(AdstockTransformation):
    """Wrapper around weibull adstock with PDF function.

    Calls :func:`pymc_marketing.mmm.transformers.weibull_adstock` with
    ``type=WeibullType.PDF`` and the wrapper's ``l_max``, ``normalize`` and ``mode``
    settings.

    Parameters
    ----------
    lam : tensor
        Scale parameter of the Weibull distribution; must be positive. Default prior:
        ``Prior("Gamma", mu=2, sigma=1)``.
    k : tensor
        Shape parameter of the Weibull distribution; must be positive. Default prior:
        ``Prior("Gamma", mu=3, sigma=1)``.

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np
        from pymc_marketing.mmm import WeibullPDFAdstock

        rng = np.random.default_rng(0)

        adstock = WeibullPDFAdstock(l_max=10)
        prior = adstock.sample_prior(random_seed=rng)
        curve = adstock.sample_curve(prior)
        adstock.plot_curve(curve, random_seed=rng)
        plt.show()

    """

    def function(self, x, lam, k, *, dim: str):
        """Weibull adstock function."""
        return weibull_adstock(
            x=x,
            lam=lam,
            k=k,
            l_max=self.l_max,
            mode=self.mode,
            type=WeibullType.PDF,
            normalize=self.normalize,
            dim=dim,
        )

    default_priors = {
        "lam": Prior("Gamma", mu=2, sigma=1),
        "k": Prior("Gamma", mu=3, sigma=1),
    }


@serialization.register
class WeibullCDFAdstock(AdstockTransformation):
    """Wrapper around weibull adstock with CDF function.

    Calls :func:`pymc_marketing.mmm.transformers.weibull_adstock` with
    ``type=WeibullType.CDF`` and the wrapper's ``l_max``, ``normalize`` and ``mode``
    settings.

    .. note::
        ``l_max`` is the total number of kernel weights: the current period plus
        ``l_max - 1`` lags. Releases up to and including 1.2.0 applied one extra
        CDF weight (``l_max + 1`` in total), so models saved with those releases
        can produce different predictions when reloaded.

    Parameters
    ----------
    lam : tensor
        Scale parameter of the Weibull distribution; must be positive. Default prior:
        ``Prior("Gamma", mu=2, sigma=2.5)``.
    k : tensor
        Shape parameter of the Weibull distribution; must be positive. Default prior:
        ``Prior("Gamma", mu=2, sigma=2.5)``.

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np
        from pymc_marketing.mmm import WeibullCDFAdstock

        rng = np.random.default_rng(0)

        adstock = WeibullCDFAdstock(l_max=10)
        prior = adstock.sample_prior(random_seed=rng)
        curve = adstock.sample_curve(prior)
        adstock.plot_curve(curve, random_seed=rng)
        plt.show()

    """

    def function(self, x, lam, k, *, dim: str):
        """Weibull adstock function."""
        return weibull_adstock(
            x=x,
            lam=lam,
            k=k,
            l_max=self.l_max,
            mode=self.mode,
            type=WeibullType.CDF,
            normalize=self.normalize,
            dim=dim,
        )

    default_priors = {
        "lam": Prior("Gamma", mu=2, sigma=2.5),
        "k": Prior("Gamma", mu=2, sigma=2.5),
    }


@serialization.register
class NoAdstock(AdstockTransformation):
    """Wrapper around no adstock transformation.

    Identity transformation that returns the input unchanged. Useful as a no-op
    placeholder when carryover is not modelled. Takes no priors.
    """

    def function(self, x, *, dim: str | None = None):
        """No adstock function."""
        x = as_xtensor(x)
        return x

    default_priors = {}

    def update_priors(self, priors):
        """Update priors for the no adstock transformation."""
        return
