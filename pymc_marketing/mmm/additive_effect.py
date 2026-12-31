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
"""Additive effects for the multidimensional Marketing Mix Model.

Example of a custom additive effect
-----------------------------------

1. Custom negative-effect component (added as a MuEffect)

.. code-block:: python

    import numpy as np
    import pandas as pd
    import pymc as pm
    import pymc.dims as pmd
    from pymc_extras.prior import create_dim_handler

    # A simple custom effect that penalizes certain dates/segments with a
    # negative-only coefficient. This is not a "control" in the MMM sense, so
    # give it a different name/prefix to avoid clashing with built-in controls.
    class PenaltyEffect:
        '''Example MuEffect that applies a negative coefficient to a user-specified pattern.
        '''

        def __init__(self, name: str, penalty_provider):
            self.name = name
            self.penalty_provider = penalty_provider

        def create_data(self, mmm):
            # Produce penalty values aligned with model dates (and optional extra dims)
            dates = safe_to_datetime(mmm.model.coords["date"], "date")
            penalty = self.penalty_provider(dates)
            pmd.Data(f"{self.name}_penalty", penalty, dims=("date", *mmm.dims))

        def create_effect(self, mmm):
            model = mmm.model
            penalty = model[f"{self.name}_penalty"]  # dims: (date, *mmm.dims)

            # Negative-only coefficient per extra dims, broadcast over date
            coef = pmd.TruncatedNormal(f"{self.name}_coef", mu=-0.5, sigma=-0.05, lower=-1.0, upper=0.0, dims=mmm.dims)

            dim_handler = create_dim_handler(("date", *mmm.dims))
            effect = pmd.Deterministic(
                f"{self.name}_effect_contribution",
                dim_handler(coef, mmm.dims) * penalty,
                dims=("date", *mmm.dims),
            )
            return effect  # Must have dims ("date", *mmm.dims)

        def set_data(self, mmm, model, X):
            # Update to future dates during posterior predictive
            dates = safe_to_datetime(model.coords["date"], "date")
            penalty = self.penalty_provider(dates)
            pm.set_data({f"{self.name}_penalty": penalty}, model=model)

    Usage
    -----
    # Example weekend penalty (Sat/Sun = 1, else 0), applied per geo if present
    weekend_penalty = PenaltyEffect(
        name="brand_penalty",
        penalty_provider=lambda dates: pd.Series(dates)
        .dt.dayofweek.isin([5, 6])
        .astype(float)
        .to_numpy()[:, None]  # if mmm.dims == ("geo",), broadcast over geo
    )

    # Build your MMM as usual (with channels, etc.), then add the effect before build/fit:
    # mmm = MMM(...)
    # mmm.add_mu_effect(weekend_penalty)
    # mmm.build_model(X, y)
    # mmm.fit(X, y, ...)
    # At prediction time, the effect updates itself via set_data.

How it works
------------
- Mu effects follow a simple protocol: ``create_data(mmm)``, ``create_effect(mmm)``,
  and ``set_data(mmm, model, X)``.
- During ``MMM.build_model(...)``, each effect's ``create_data`` is called first to
  introduce any needed ``pmd.Data``. Then ``create_effect`` must return a tensor with
  dims ``("date", *mmm.dims)`` that is added additively to the model mean.
- Random variables in an effect may come from ``pymc.dims`` or from ``pymc``. Wrap a
  ``pymc`` variable with ``as_xtensor``, and pass ``dims=`` to the ``pymc``
  distribution when the variable has any axes: analyses conditioned on the
  posterior read its draws by dim name, and incrementality refuses to read a
  ``pymc`` variable with axes but no ``dims``. An effect that opts into incrementality must
  register its contribution with ``pmd.Deterministic``; incrementality refuses one
  registered with ``pm.Deterministic``.
- During posterior predictive, ``set_data`` is called with the cloned PyMC model
  and the new coordinates; update any ``pmd.Data`` you created using ``pm.set_data``.

Tips for custom components
--------------------------
- Use unique variable prefixes to avoid name clashes with built-in pieces like
  controls. Do not call your component "control"; choose a distinct name/prefix.
- Follow the patterns used by the provided effects in this module (e.g.,
  ``FourierEffect``, ``LinearTrendEffect``, ``EventAdditiveEffect``):

  - In ``create_data``, derive and register any required inputs into the model.
  - In ``create_effect``, construct PyTensor expressions and return a contribution
    with dims ``("date", *mmm.dims)``. If you need broadcasting, use
    ``pymc_extras.prior.create_dim_handler`` as shown above.
  - In ``set_data``, update the data variables when dates/dims change.

Built-in data-referencing effects
----------------------------------

The module provides ready-to-use ``MuEffect`` subclasses that read data
directly from the training ``xr.Dataset``.

``DataVarMuEffect``
    Abstract base for effects that reference named variables in the Dataset.
    Subclasses implement ``create_effect``; ``create_data`` and ``set_data``
    are provided.  Each dataset column is registered once as ``pm.Data`` under
    its dataset name; effects that share a column reuse the same graph node.

``MediaMuEffect(DataVarMuEffect)``
    Applies a ``MediaTransformation`` (adstock + saturation) to a named
    media variable, then aggregates over ``channel_dim``.

``ControlMuEffect(DataVarMuEffect)``
    Applies a configurable prior coefficient to each control variable,
    automatically summing extra dimensions.

Example: multi-granularity media and controls
..............................................

.. code-block:: python

    from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.additive_effect import (
        MediaMuEffect,
        ControlMuEffect,
    )
    from pymc_marketing.mmm.media_transformation import MediaTransformation

    # X is an xr.Dataset with:
    #   media:              (date, product, geo, channel)
    #   media_product:      (date, product, product-channel)
    #   media_geo:          (date, geo, geo-channel)
    #   control_national:   (date,)
    #   control_product:    (date, product)

    mmm = (
        MMM(
            date_column="date",
            channel_columns=["tv", "digital"],
            dims=("product", "geo"),
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
        )
        .add_mu_effect(
            MediaMuEffect(
                data_vars=["media_product"],
                media_transformation=MediaTransformation(
                    adstock=GeometricAdstock(l_max=8),
                    saturation=LogisticSaturation(),
                    adstock_first=True,
                    dims=("product", "product-channel"),
                ),
                channel_dim="product-channel",
                prefix="product_media",
            )
        )
        .add_mu_effect(
            MediaMuEffect(
                data_vars=["media_geo"],
                media_transformation=MediaTransformation(
                    adstock=GeometricAdstock(l_max=8),
                    saturation=LogisticSaturation(),
                    adstock_first=True,
                    dims=("geo", "geo-channel"),
                ),
                channel_dim="geo-channel",
                prefix="geo_media",
            )
        )
        .add_mu_effect(
            ControlMuEffect(
                data_vars=["control_national"],
                prefix="national_ctrl",
            )
        )
        .add_mu_effect(
            ControlMuEffect(
                data_vars=["control_product"],
                prefix="product_ctrl",
            )
        )
    )

    mmm.fit(X, y)

Each grain uses a distinct dimension name (``"product-channel"`` vs
``"geo-channel"``) to avoid xarray's coordinate union and the ``NaN``
values it would produce.  ``ControlMuEffect`` uses a scalar
``Prior("Normal", ...)`` by default, broadcasting across all dimensions;
pass ``Prior("Normal", mu=0, sigma=2, dims="product")`` for per-product
coefficients.

.. note::

    ``MediaMuEffect`` does not apply any automatic scaling.  Media data
    should be pre-scaled (e.g. max-scaling) before being placed in the
    ``xr.Dataset``, or users can create a custom ``MuEffect`` that wraps
    ``MediaMuEffect`` with scaling logic.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Annotated, Any, Literal, Protocol, Self, cast, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as ptx
import xarray as xr
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    InstanceOf,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)
from pymc_extras.prior import Prior, VariableFactory
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.mmm.estimand_label import PathEffect
from pymc_marketing.mmm.events import EventEffect, days_from_reference
from pymc_marketing.mmm.fourier import FourierBase
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.media_transformation import MediaTransformation
from pymc_marketing.mmm.optimization_variables import (
    reject_missing_coords,
    reject_unknown_coords,
)
from pymc_marketing.mmm.validating import _validate_non_numeric_dtype
from pymc_marketing.names import Key
from pymc_marketing.names.mmm import Dim, IncrementalityResult, effect_contribution_name
from pymc_marketing.serialization import SerializableBaseModel, serialization


def safe_to_datetime(
    coords_values: pd.Series | pd.Index | list | tuple | pd.DatetimeIndex | npt.NDArray,
    coord_name: str = "date",
    validate_non_numeric: bool = True,
) -> pd.DatetimeIndex:
    """Safely convert coordinates to datetime, with validation.

    This function prevents the issue where numeric values (e.g., [0, 1, 2, 3])
    get incorrectly converted to dates starting from January 1st 1970 with
    nanosecond intervals.

    Parameters
    ----------
    coords_values : pd.Series | pd.Index | list | tuple | pd.DatetimeIndex | npt.NDArray
        The coordinate values to convert to datetime
    coord_name : str, optional
        The name of the coordinate dimension (default: "date")
    validate_non_numeric : bool, optional
        Whether to validate that values are not numeric dtype. Set to False
        when intentionally converting numeric time indices. Default: True

    Returns
    -------
    pd.DatetimeIndex
        The converted datetime index

    Raises
    ------
    ValueError
        If the coordinate values have numeric dtype and validate_non_numeric is True

    Examples
    --------
    >>> # Good usage - string dates
    >>> safe_to_datetime(["2024-01-01", "2024-01-02"])

    >>> # Good usage - already datetime
    >>> safe_to_datetime(pd.to_datetime(["2024-01-01", "2024-01-02"]))

    >>> # Raises error - numeric values with validation
    >>> safe_to_datetime([0, 1, 2, 3])  # Raises ValueError

    >>> # Allowed - numeric time indices with validation disabled
    >>> safe_to_datetime([0, 1, 2, 3], validate_non_numeric=False)
    """
    # Convert to pandas Series/Index for dtype checking
    if isinstance(coords_values, pd.DatetimeIndex):
        # Already datetime, return as-is
        return coords_values

    # Validate that values are not numeric dtype (if requested)
    if validate_non_numeric:
        _validate_non_numeric_dtype(coords_values, f"Coordinate '{coord_name}'")

    result = pd.to_datetime(coords_values)
    # Ensure we always return DatetimeIndex, not Series
    if isinstance(result, pd.Series):
        return pd.DatetimeIndex(result)
    return result


def _get_datetime_coords(
    coords: pd.Index | npt.NDArray,
    coord_name: str,
) -> pd.DatetimeIndex:
    """Get datetime coordinates with automatic validation logic.

    Automatically skips numeric validation for non-date coordinate names
    (e.g., 'time'), allowing numeric indices for customer choice models.

    Parameters
    ----------
    coords : pd.Index | npt.NDArray
        The coordinate values from the model
    coord_name : str
        The name of the coordinate dimension

    Returns
    -------
    pd.DatetimeIndex
        The converted datetime index
    """
    # Skip validation for non-date coordinates (e.g., numeric "time" indices)
    validate = coord_name == Dim.DATE
    return safe_to_datetime(coords, coord_name, validate_non_numeric=validate)


class Model(Protocol):
    """Protocol MMM."""

    @property
    def dims(self) -> tuple[str, ...]:
        """The additional dimensions of the MMM target."""

    @property
    def model(self) -> pm.Model:
        """The PyMC model."""

    @property
    def xarray_dataset(self) -> xr.Dataset:
        """Training data for the model and its additive effects.

        Contains named data variables at arbitrary granularities that
        ``MuEffect`` subclasses reference via ``data_vars``.
        Variables may include media spend at different dimensionalities,
        control variables, event indicators, or any other input needed
        by the model's additive components, all sharing a single
        ``date`` coordinate across the dataset.
        """


def _accept_numpy_integer(value: Any) -> Any:
    """Let a NumPy integer stand in for a Python one.

    ``StrictInt`` is here to refuse ``True`` and ``2.0``, both of which would
    otherwise size an evaluation window without anyone noticing.  It also
    refuses ``np.int64``, which is not the same kind of mistake: it is what a
    caller gets from the shape or ``l_max`` of anything array-backed.
    """
    return int(value) if isinstance(value, np.integer) else value


CarryoverLags = Annotated[
    StrictInt, BeforeValidator(_accept_numpy_integer), Field(ge=0)
]
"""A non-negative window length, tolerant of NumPy integers but not of ``bool``."""

RESERVED_MEDIATOR_NAMES = frozenset(
    {
        *get_args(PathEffect),
        IncrementalityResult.SPEND_CHANGE,
        IncrementalityResult.INDUCED_SPEND,
        IncrementalityResult.COMPLETE,
        "chain",
        "draw",
        Dim.DATE,
        Dim.CHANNEL,
    }
)
"""Names an incrementality result already uses for a variable, a dimension or a coordinate.

The paths of an increment name the variables of a decomposition, next to the
names in :class:`~pymc_marketing.names.mmm.IncrementalityResult`.
"""


class MediatorSpec(BaseModel):
    r"""A node of an effect that a spend counterfactual moves, and how to report it.

    Declared in :attr:`IncrementalitySpec.mediators`.  A node is a registered
    ``Deterministic`` that sits between spend and the term the effect adds to
    the linear predictor: latent demand in a funnel, or the lower-funnel spend
    that demand induces.  Declaring it does two things.
    :class:`~pymc_marketing.mmm.incrementality.Incrementality` can report how far
    a counterfactual moves it, and for an effect whose ``role`` is
    ``"mediator"`` the nodes mark where every route from spend into the
    effect's term is cut.

    The effect has to read the registered variable and not the expression it
    was registered from: write ``hub = pmd.Deterministic(...)`` and build the
    next line on ``hub``.

    .. note::

        Provisional.  The fields may change once structural effects
        (issue #2901) settle their node vocabulary.  Building the
        declaration in :meth:`MuEffect.incrementality_spec` from fields the
        effect already saves keeps a saved model independent of this class.

    Parameters
    ----------
    name : str
        What users pass and what results are labelled with.  A Python
        identifier, since it becomes a variable of a result ``Dataset``, and
        none of the names a result already uses.  It names one variable in the
        whole model, so an effect that can be added more than once puts its
        prefix in the name.
    variable : str
        Name of the registered ``Deterministic`` in the model.  For its
        movement to be reported it has to be registered through ``pymc.dims``
        and be numeric.
    units : str, optional
        What a movement is reported in.  Required when ``scale`` is not one or
        ``is_spend`` is set.
    scale : float, default 1.0
        Reported units per model unit.  A movement is multiplied by it before
        it is summed.  One number: a node scaled differently per geo has to be
        modelled in its reported units.
    is_spend : bool, default False
        Whether the reported movement is money in the currency of channel
        spend, which is what admits it to the denominator of a ratio.  The
        author's claim: nothing in the model can verify it.

    Examples
    --------
    A spend node tied to observed lower-funnel spend by a likelihood with a
    unit coefficient:

    .. code-block:: python

        MediatorSpec(
            name="lf_spend",
            variable=f"{self.prefix}_spend",
            units="USD",
            is_spend=True,
        )

    A mediator in normalized units, reported in impressions:

    .. code-block:: python

        MediatorSpec(
            name="sem",
            variable=f"{self.prefix}_mediator",
            units="impressions",
            scale=self.impressions_scale,
        )
    """

    model_config = ConfigDict(frozen=True, extra="forbid", validate_assignment=True)

    name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    variable: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    units: (
        Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)] | None
    ) = None
    scale: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)] = 1.0
    is_spend: StrictBool = False

    @model_validator(mode="after")
    def _reported_quantities_have_units(self) -> Self:
        if self.name in RESERVED_MEDIATOR_NAMES:
            raise ValueError(
                f"The mediator name {self.name!r} is reserved: a result already "
                f"uses {sorted(RESERVED_MEDIATOR_NAMES)}."
            )
        if self.is_spend and self.units is None:
            raise ValueError(
                f"The mediator {self.name!r} is declared as spend, so 'units' "
                "has to name its currency."
            )
        if self.scale != 1.0 and self.units is None:
            raise ValueError(
                f"The mediator {self.name!r} is rescaled, so 'units' has to "
                "name what it is reported in."
            )
        return self


class IncrementalitySpec(BaseModel):
    r"""Declaration that an effect may take part in incrementality analysis.

    Returned by :meth:`MuEffect.incrementality_spec`.  Only effects whose
    contribution depends on ``channel_data`` need one: a spend counterfactual
    cannot reach any other effect, so those are part of the baseline and are
    left alone.

    Nothing has to be filled in.  An empty ``IncrementalitySpec()`` opts the
    effect in and lets
    :class:`~pymc_marketing.mmm.incrementality.Incrementality` work the rest out
    from the graph: the date-indexed ``pm.Data`` the effect reads is discovered
    by traversal, and how far in time the effect carries a change in spend is
    *measured* by perturbing one date and watching where the contribution moves.
    The fields below override that measurement when a caller would rather state
    the answer than have it derived.

    Parameters
    ----------
    additional_carryover_lags : int, optional
        Number of periods *beyond* the model's own ``adstock.l_max`` over which
        a change in spend at time *t* can still move this effect's contribution.
        For an effect that chains a second adstock behind the model's -- as a
        funnel mediator does, with ``upper_transform`` feeding
        ``demand_transform`` -- it is the ``l_max`` of that second adstock.
        Left at ``None`` it is measured.  A declared value is allowed to be
        *larger* than the measured reach (a wider window only costs compute) but
        a smaller one is rejected, since it would silently truncate the mediated
        tail and understate the increment.  It also speaks for the nodes in
        ``mediators``, also when the effect's own term does not read spend:
        where no probe can be placed, a node is taken to move for the model's
        kernel plus the widest value the effects that declare it declare, or
        plus the widest value any effect that reads spend declares, if that is
        wider.  A node none of its effects declares one for has no period
        marked ``complete``.
    evaluation_mode : {"auto", "window", "full"}, default="auto"
        How much of the date axis the effect needs to see to be evaluated
        correctly.  ``"window"`` is the cheap case: the effect propagates spend
        forward over a bounded number of periods, so a counterfactual can be
        evaluated on a window around each period.  ``"full"`` is required by an
        effect that reads the whole series at once -- anything with a reduction
        over ``date``, such as a normalisation by ``x.mean("date")`` -- because
        such an effect takes a different value on a truncated axis.  ``"auto"``
        measures which of the two applies.
    role : {"mediator", "direct"}, optional
        What the term this effect adds to the linear predictor is, for a
        request that separates the direct path from the mediated one
        (``paths="direct"`` or ``"mediated"``).

        - ``"mediator"``: spend reaches the term only through the nodes
          declared in ``mediators``.  The term is then held at its factual
          value in a direct effect.  At least one node has to be declared.
        - ``"direct"``: the term is one more direct function of spend, such as
          a synergy between channels or a normalization.  It is never held.
        - ``None``: nothing is claimed.  Totals work, and a request for a
          path is refused with the effect's name.

        The role is the author's causal claim.  The graph cannot prove it, but
        it can contradict it, and a path request checks that it does not: a
        ``"mediator"`` term that spend also reaches past its nodes, or a
        ``"direct"`` term that reads a declared node, is refused.
    mediators : tuple of MediatorSpec, default ()
        Nodes of the effect to report, and for a ``"mediator"`` the nodes its
        term is built from.  Their order carries no meaning: they are kept
        sorted by name.

    Examples
    --------
    Opt in and let everything be measured:

    .. code-block:: python

        class FunnelEffect(DataVarMuEffect):
            def incrementality_spec(self) -> IncrementalitySpec:
                return IncrementalitySpec()

    Declare the carryover instead, for a funnel whose mediator applies a second
    adstock of ``l_max=8``:

    .. code-block:: python

        class FunnelEffect(DataVarMuEffect):
            def incrementality_spec(self) -> IncrementalitySpec:
                return IncrementalitySpec(
                    additional_carryover_lags=self.demand_transform.adstock.l_max
                )

    Declare the funnel as a mediator, with the demand hub and the lower-funnel
    spend it induces, so that direct and mediated increments can be asked for
    and the induced spend can enter a ROAS denominator:

    .. code-block:: python

        class FunnelEffect(DataVarMuEffect):
            def incrementality_spec(self) -> IncrementalitySpec:
                return IncrementalitySpec(
                    role="mediator",
                    mediators=(
                        MediatorSpec(name="demand", variable=f"{self.prefix}_hub"),
                        MediatorSpec(
                            name="lf_spend",
                            variable=f"{self.prefix}_spend",
                            units="USD",
                            is_spend=True,
                        ),
                    ),
                )
    """

    model_config = ConfigDict(frozen=True, extra="forbid", validate_assignment=True)

    additional_carryover_lags: CarryoverLags | None = None
    evaluation_mode: Literal["auto", "window", "full"] = "auto"
    role: Literal["mediator", "direct"] | None = None
    mediators: tuple[MediatorSpec, ...] = ()

    @field_validator("mediators")
    @classmethod
    def _canonical_mediators(
        cls, mediators: tuple[MediatorSpec, ...]
    ) -> tuple[MediatorSpec, ...]:
        names = [mediator.name for mediator in mediators]
        variables = [mediator.variable for mediator in mediators]
        for label, values in (("names", names), ("variables", variables)):
            repeated = sorted({value for value in values if values.count(value) > 1})
            if repeated:
                raise ValueError(
                    f"Mediators need distinct {label}; repeated: {repeated}."
                )
        crossed = sorted(
            mediator.name
            for mediator in mediators
            if mediator.name in variables and mediator.name != mediator.variable
        )
        if crossed:
            raise ValueError(
                f"The mediator names {crossed} are another mediator's variable."
            )
        return tuple(sorted(mediators, key=lambda mediator: mediator.name))

    @model_validator(mode="after")
    def _a_mediator_names_its_nodes(self) -> Self:
        if self.role == "mediator" and not self.mediators:
            raise ValueError(
                "role='mediator' says spend reaches the effect's term only "
                "through nodes the effect declares, so 'mediators' needs at "
                "least one of them."
            )
        return self


class MuEffect(SerializableBaseModel, ABC):
    """Abstract base class for arbitrary additive mu effects.

    All mu_effects must inherit from this Pydantic BaseModel to ensure proper
    serialization and deserialization when saving/loading MMM models.
    A subclass is saved under its fully-qualified class path by default;
    register a stable key with
    ``serialization.register("my_package.MyEffect", MyEffect)`` so that saved
    models still load after the module defining it moves.
    """

    @property
    def supports_new_dates(self) -> bool:
        """Whether the effect can be evaluated on dates other than the fitted ones.

        ``True`` by default. An effect whose contribution exists only on the dates
        the MMM was fitted on overrides this property to return ``False``. Each of
        these then raises a ``NotImplementedError`` naming the effect:
        :meth:`MMM.sample_posterior_predictive` and :meth:`MMM.predict` on any other
        set of dates, and time-slice cross-validation, before it fits the first
        fold. The budget optimizer refuses an objective that reaches a frozen path
        over ``date`` instead, see :attr:`frozen_deterministics`.
        """
        return True

    @abstractmethod
    def create_data(self, mmm: Model) -> None:
        """Create the required data in the model."""

    @abstractmethod
    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the additive effect in the model."""

    @abstractmethod
    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Set the data for new predictions."""

    @property
    def contribution_var_name(self) -> str:
        """Name of the posterior deterministic holding this effect's contribution.

        Used by :meth:`MMM.compute_counterfactual_contributions_dataset` to
        locate the effect's linear-predictor contribution and include it in
        the decomposition.  The default is
        :func:`~pymc_marketing.names.mmm.effect_contribution_name`, that is
        ``f"{self.prefix}_effect_contribution"``.  Effects that register a
        different name override this property, as :class:`FourierEffect` and
        :class:`EventAdditiveEffect` do.

        Raises
        ------
        NotImplementedError
            If the effect has no ``prefix`` attribute and does not override
            this property.
        """
        prefix = getattr(self, "prefix", None)
        if prefix is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define 'contribution_var_name'."
            )
        return effect_contribution_name(prefix)

    def incrementality_spec(self) -> IncrementalitySpec | None:
        """Opt this effect in to spend-counterfactual incrementality analysis.

        :class:`~pymc_marketing.mmm.incrementality.Incrementality` perturbs
        ``channel_data`` and reads the resulting change in the linear predictor.
        An effect that depends on ``channel_data`` -- a funnel mediator, say --
        carries part of that change, and is only included in the increment if it
        returns a spec here.

        The default returns ``None``, which is correct for every effect whose
        contribution does not depend on ``channel_data``: such an effect belongs
        to the baseline and is unaffected by the counterfactual, and a total
        skips it without consulting this method.  An effect that *does* depend
        on ``channel_data`` and returns ``None`` raises ``NotImplementedError``
        rather than being silently dropped from the increment.

        A request that reads roles or mediator nodes -- ``paths="direct"`` or
        ``"mediated"``, ``compute_incremental_mediator``, ``induced_spend`` and
        :attr:`~pymc_marketing.mmm.incrementality.Incrementality.mediators` --
        calls this method on every ``mu_effect``, also on one whose term does
        not read spend, since such an effect may declare a node spend drives.
        An exception raised here then propagates from the request, and a value
        that is not a valid :class:`IncrementalitySpec` is refused with a
        ``ValueError``.

        Opting in costs one line -- ``return IncrementalitySpec()`` -- because
        the spec's fields are overrides for quantities that are otherwise
        measured from the graph.

        Opting in does not make a path propagate.  The counterfactual is
        evaluated conditioned on the posterior, where a random variable keeps
        its draws whatever spend is, so a mediator written as
        ``Normal(f(spend), sigma)`` cuts the path that runs through it, and
        incrementality refuses the model by naming the variable.  Write such a
        mediator as a deterministic function of spend plus a noise term that
        does not depend on spend, and list a date-indexed noise term in
        :attr:`frozen_deterministics`.

        A ``pm.Potential`` is not a spend path.  It adds a term to the
        log-probability but does not make a variable a function of spend, so
        a variable tied to spend only through a Potential keeps its draws in
        the counterfactual and is not refused on that account.  This is right
        for a soft constraint, such as a ROAS calibration prior on a
        saturation parameter.  For a mediator, use the deterministic form
        above.

        Returns
        -------
        IncrementalitySpec or None
            ``None`` to opt out.

        See Also
        --------
        IncrementalitySpec : What has to be declared, and why.
        """
        return None

    @property
    def frozen_deterministics(self) -> list[str]:
        """Names of deterministics to take from the posterior rather than recompute.

        :attr:`MMM.frozen_deterministics` collects them from every effect. Posterior
        predictive sampling, incrementality, sensitivity sweeps and budget
        optimization then substitute the posterior draws of these deterministics
        instead of recomputing them from the graph.

        The default is empty, which is right for an effect whose contribution is a
        function of its parameters and data. Override the property for a
        contribution that is a latent path over the fitted dates, such as a random
        walk or a Gaussian process, which should be taken from the posterior as the
        MMM's HSGP terms are. A frozen deterministic no longer responds to the
        channel data, so never freeze one that depends on them: incrementality
        refuses a model in which one stands between spend and the linear predictor.

        A frozen deterministic with a ``date`` dimension is a path over the fitted
        dates. Posterior predictive sampling and sensitivity sweeps handle it on
        those dates, and incrementality on any window, because the counterfactual
        evaluation cuts it to each period's window as it cuts the data. The budget
        optimizer refuses any objective that reaches a frozen path over ``date``; an
        effect that freezes one should also override ``supports_new_dates`` to
        return ``False``, so that prediction on other dates is refused.

        A free random variable with a ``date`` dimension holds its draws over all
        fitted dates. Where its ``date`` axis meets a windowed one (spend,
        ``time_index``, date-indexed data or a frozen path) in a term the
        increment reads on each window, incrementality evaluates every period on
        the full date axis and warns, which is correct but slower than a window.
        A variable that only adds to the linear predictor keeps the windows for a
        total, since a total reads the predictor on the full axis only; a request
        for the direct or mediated path reads it on each window. To keep the
        windows, list a date-indexed Deterministic of the variable's own path,
        taken before it meets that axis and so not reading the channel data, such
        as the cumulative sum of a random walk's steps. A listed path is cut to
        each window before the graph reads it, so a sum, cumulative sum or mean
        over ``date`` taken after it covers only the window: list the variable
        itself only when the graph reads it date by date up to that point. A
        deterministic that only renames the variable, such as
        ``Deterministic(name, rv)``, or a chain of them, is frozen as the variable
        itself, so it holds every read of the variable: incrementality leaves it
        out, with a warning, when the variable is over ``date`` and the graph also
        reads it without going through the rename.
        When PyMC clones the model, it keeps only one of the two names of a
        deterministic that only renames another deterministic
        (pymc-devs/pymc#8608). Incrementality refuses to freeze either name of
        such a pair when a response reads it, and the budget optimizer refuses
        such a model whether the rename is frozen or not. Write such a rename as
        an expression, such as ``Deterministic(name, other + 0)``. Only a
        dimension named ``date`` counts: incrementality does not notice a
        variable over the fitted dates declared under another dimension name and
        can read it at the wrong dates, so declare such a variable over ``date``
        or list its path here.
        """
        return []

    def check_scenario_use(self, mmm: Model) -> None:
        """Warn if this effect misreads the placeholder spend of budget scenarios.

        Called before the budget optimizer sets scenario data on the model.
        The default does nothing; override it in effects whose configuration
        suits evaluation but not scenarios.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.
        """

    def check_lift_tests(self, mmm: Model, df_lift_test: pd.DataFrame) -> None:
        """Warn if lift tests added to the MMM overlap data this effect uses.

        Called by :meth:`MMM.add_lift_test_measurements` before the lift
        likelihood is added. The default does nothing; override it in effects
        that already use the same experiments, so they are not counted twice.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.
        df_lift_test : pd.DataFrame
            The lift tests being added.
        """

    def idata_groups(self) -> dict[str, xr.Dataset]:
        """Return supplementary data groups to store in DataTree.

        Override in subclasses that need to persist large DataFrames or
        other non-JSON-serializable data alongside the model.

        Each entry is stored as a top-level group in the DataTree
        netCDF file during ``save()`` and is available to custom
        deserializers via ``DeserializationContext(idata=...)``.

        Returns
        -------
        dict[str, xr.Dataset]
            Group name to xarray Dataset mapping.
        """
        return {}

    def __eq__(self, other: object) -> bool:
        """Compare two effects by their serialized form and ``idata_groups``.

        Pydantic's default ``__eq__`` compares ``model_dump()`` dicts, which
        raises for array-like fields such as a ``pd.DataFrame`` because their
        ``==`` is elementwise. The serialized form is JSON-safe, and data an
        effect persists outside it is compared through ``idata_groups()``.
        """
        if not isinstance(other, MuEffect):
            return NotImplemented
        if self.__class__ is not other.__class__:
            return False
        if serialization.serialize(self) != serialization.serialize(other):
            return False
        self_groups, other_groups = self.idata_groups(), other.idata_groups()
        return self_groups.keys() == other_groups.keys() and all(
            self_groups[name].equals(other_groups[name]) for name in self_groups
        )


def fitted_dates_only_effects(effects: Iterable[Any]) -> list[tuple[str, Any]]:
    """Return the effects that take only the dates the MMM was fitted on, with names.

    Such an effect sets ``supports_new_dates`` to ``False``. A duck-typed effect that
    does not declare it takes any dates.

    Parameters
    ----------
    effects : iterable
        The MMM's mu effects.

    Returns
    -------
    list of tuple of (str, object)
        A name and the effect, for each such effect in ``effects``. The name is the
        effect's class, followed by its ``prefix`` when it has one.
    """
    named = []
    for effect in effects:
        if getattr(effect, "supports_new_dates", True):
            continue
        name = type(effect).__name__
        prefix = getattr(effect, "prefix", None)
        named.append((name if prefix is None else f"{name} {prefix!r}", effect))
    return named


class DataVarMuEffect(MuEffect, ABC):
    """MuEffect that reads its data from the xarray Dataset.

    Subclasses only need to implement ``create_effect``.
    ``create_data`` and ``set_data`` are provided by default.

    Each dataset column in ``data_vars`` is registered once as ``pm.Data`` under
    its dataset name.  Multiple effects referencing the same column share that
    node when the existing node is a data variable with matching dims and
    shape.  A name that already belongs to a different kind of variable, or to
    a data variable with different dims or shape, raises ``ValueError``.
    Inside ``create_effect``, read inputs with ``model[var_name]``.

    Parameters
    ----------
    data_vars : list[str]
        Names of the data variables in ``mmm.xarray_dataset`` to register
        as PyMC data variables.  At least one variable is required.
    prefix : str
        Prefix for effect variable names.
    """

    data_vars: Annotated[list[str], Field(min_length=1)]
    prefix: str

    def create_data(self, mmm: Model) -> None:
        """Register each data variable as ``pm.Data``.

        Reuses an existing data node when the name, dims, and shape match the
        dataset column. Raises if the name is reserved by MMM or taken by a
        different variable.

        Parameters
        ----------
        mmm : Model
            The MMM model instance.
        """
        model = mmm.model
        for var_name in self.data_vars:
            da = mmm.xarray_dataset[var_name]
            existing = model.named_vars.get(var_name)
            if existing is None:
                pmd.Data(var_name, da.values, dims=da.dims, model=model)
                continue
            if var_name in getattr(mmm, "_library_data_names", frozenset()):
                raise ValueError(
                    f"Cannot register dataset column {var_name!r} as pm.Data: "
                    "that name is registered by MMM itself; rename the dataset column."
                )
            if existing not in model.data_vars:
                raise ValueError(
                    f"Cannot register dataset column {var_name!r} as pm.Data: "
                    "a non-data variable with that name already exists in the model."
                )
            existing_dims = tuple(model.named_vars_to_dims.get(var_name, ()))
            existing_shape = tuple(existing.get_value(borrow=True).shape)
            if existing_dims != tuple(da.dims) or existing_shape != tuple(da.shape):
                raise ValueError(
                    f"Cannot reuse pm.Data {var_name!r}: existing dims/shape "
                    f"{existing_dims}/{existing_shape} do not match dataset column "
                    f"{tuple(da.dims)}/{tuple(da.shape)}."
                )

    @abstractmethod
    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the additive effect in the model."""

    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Update ``pm.Data`` variables from a new prediction dataset.

        Each variable of ``data_vars`` present in ``X`` is written in the dim
        order of its ``pm.Data`` node, so the layout of the variable in *X* does
        not matter; a node registered without ``dims`` is written as *X* lays it
        out. On every dim other than ``date`` that carries labels in both ``X``
        and the model, the values are matched to the model's coordinates by
        label, so those labels may run in any order. Other dims are written by
        position. Variables absent from ``X`` keep their current values.

        Parameters
        ----------
        mmm : Model
            The MMM model instance.
        model : pm.Model
            The PyMC model.
        X : xr.Dataset
            The new prediction dataset.

        Raises
        ------
        ValueError
            If a variable in ``X`` has dim labels the model does not have, or
            lacks labels the model has.
        """
        for var_name in self.data_vars:
            if var_name not in X.data_vars:
                continue
            da = X[var_name]
            if dims := model.named_vars_to_dims.get(var_name):
                da = da.transpose(*dims)
            coords = {
                dim: np.asarray(model.coords[dim]).tolist()
                for dim in da.dims
                if dim != Dim.DATE
                and dim in da.indexes
                and model.coords.get(dim) is not None
            }
            reject_unknown_coords(da, coords, label=repr(var_name))
            reject_missing_coords(da, coords, label=repr(var_name))
            pm.set_data({var_name: da.reindex(coords).values}, model=model)


class MediaMuEffect(DataVarMuEffect):
    """Effect that applies a media transformation to a data variable.

    Parameters
    ----------
    data_vars : list[str]
        Names of the media data variables in ``mmm.xarray_dataset``.
        Typically a single element, e.g. ``["media_product"]``.
    media_transformation : MediaTransformation
        Transformation combining adstock and saturation with configurable order.
        Its ``dims`` must include the channel dimension plus any extra dims
        (e.g. ``("product", "channel")``). Adstock and saturation priors
        without explicit ``dims`` get these dims, i.e. one parameter per cell.
    channel_dim : str, optional
        Name of the channel dimension to aggregate over.
        Default is ``"channel"``.
    prefix : str
        Prefix for effect variable names.
    """

    media_transformation: InstanceOf[MediaTransformation]
    channel_dim: str = "channel"

    model_config = {"arbitrary_types_allowed": True}

    @property
    def effect_dims(self) -> tuple[str, ...]:
        """Dimensions of this effect (``media_transformation.dims`` minus the channel dimension)."""
        return tuple(d for d in self.media_transformation.dims if d != self.channel_dim)

    def create_data(self, mmm: Model) -> None:
        """Set prior dims and register data variables.

        Parameters
        ----------
        mmm : Model
            The MMM model instance.
        """
        prior_dims = self.media_transformation.dims
        self.media_transformation.adstock = (
            self.media_transformation.adstock.with_default_prior_dims(prior_dims)
        )
        self.media_transformation.saturation = (
            self.media_transformation.saturation.with_default_prior_dims(prior_dims)
        )
        super().create_data(mmm)

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Apply the media transformation, sum over the channel dimension.

        Parameters
        ----------
        mmm : Model
            The MMM model instance.

        Returns
        -------
        XTensorVariable
            The media contribution with dims ``("date", *effect_dims)``.
        """
        var_name = self.data_vars[0]
        data = mmm.model[var_name]
        effect = self.media_transformation(data, dim=Dim.DATE)
        return pmd.Deterministic(
            effect_contribution_name(self.prefix),
            effect.sum(dim=self.channel_dim),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict."""
        return {
            "data_vars": self.data_vars,
            "channel_dim": self.channel_dim,
            "media_transformation": self.media_transformation.to_dict(),
            "prefix": self.prefix,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaMuEffect":
        """Reconstruct from a dict."""
        work = {k: v for k, v in data.items() if k != Key.TYPE}
        return cls(
            data_vars=work["data_vars"],
            channel_dim=work.get("channel_dim", "channel"),
            media_transformation=serialization.deserialize(
                work["media_transformation"]
            ),
            prefix=work["prefix"],
        )


class ControlMuEffect(DataVarMuEffect):
    """Effect that applies a user-configurable prior to each control variable.

    Parameters
    ----------
    data_vars : list[str]
        Names of the control data variables in ``mmm.xarray_dataset``.
    prefix : str
        Prefix for effect variable names.
    prior : Prior, optional
        Prior distribution for the control coefficients.
        Default is ``Prior("Normal", mu=0, sigma=2)``.
    """

    prior: VariableFactory = Prior("Normal", mu=0, sigma=2)

    model_config = {"arbitrary_types_allowed": True}

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create coefficients for each control variable and sum contributions.

        Parameters
        ----------
        mmm : Model
            The MMM model instance.

        Returns
        -------
        XTensorVariable
            The total control contribution summed over all variables.
        """
        model = mmm.model
        contributions = []
        for var_name in self.data_vars:
            data = model[var_name]
            coef = self.prior.create_variable(
                f"{self.prefix}_{var_name}_coef",
                xdist=True,
            )
            contributions.append(data * coef)
        total = cast(XTensorVariable, sum(contributions))
        # Sum over any dims not in {"date", *mmm.dims} (e.g. "control")
        extra_dims = [d for d in set(total.dims) if d not in {Dim.DATE, *mmm.dims}]
        if extra_dims:
            total = total.sum(dim=extra_dims)
        return pmd.Deterministic(
            effect_contribution_name(self.prefix),
            total,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict."""
        return {
            "data_vars": self.data_vars,
            "prefix": self.prefix,
            "prior": self.prior.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ControlMuEffect":
        """Reconstruct from a dict."""
        from pymc_extras.deserialize import deserialize

        work = {k: v for k, v in data.items() if k != Key.TYPE}
        prior_data = work["prior"]
        if Key.TYPE in prior_data:
            prior = serialization.deserialize(prior_data)
        else:
            prior = deserialize(prior_data)
        return cls(
            data_vars=work["data_vars"],
            prefix=work["prefix"],
            prior=prior,
        )


class FourierEffect(MuEffect):
    """Fourier seasonality additive effect for MMM."""

    fourier: InstanceOf[FourierBase]
    date_dim_name: str = Field("date")

    @property
    def contribution_var_name(self) -> str:
        """Fourier effects register ``f"{fourier.prefix}_contribution"``."""
        return f"{self.fourier.prefix}_contribution"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict. ``__type__`` is injected by the registry wrapper."""
        return {
            "fourier": self.fourier.to_dict(),
            "date_dim_name": self.date_dim_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FourierEffect":
        """Reconstruct from a dict, using registry for nested Fourier type."""
        from pymc_marketing.serialization import serialization

        work = {k: v for k, v in data.items() if k != Key.TYPE}
        fourier_data = work["fourier"]
        if Key.TYPE in fourier_data:
            fourier = serialization.deserialize(fourier_data)
        else:
            from pymc_extras.deserialize import deserialize

            fourier = deserialize(fourier_data)
        return cls(fourier=fourier, date_dim_name=work.get("date_dim_name", "date"))

    def create_data(self, mmm: Model) -> None:
        """Create the required data in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance
        """
        model = mmm.model

        # Get dates from model coordinates
        dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )

        # Add weekday data to the model
        pmd.Data(
            f"{self.fourier.prefix}_day",
            self.fourier._get_days_in_period(dates).to_numpy(),
            dims=self.date_dim_name,
        )

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the Fourier effect in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance

        Returns
        -------
        XTensorVariable
            The Fourier effect
        """
        model = mmm.model

        # Apply the Fourier transformation to data
        day_data = model[f"{self.fourier.prefix}_day"]

        # Call apply to create the components deterministic (unsummed basis * betas)
        fourier_dim = self.fourier.prefix
        fourier_components = pmd.Deterministic(
            f"{self.fourier.prefix}_components",
            self.fourier.apply(day_data, sum=False).transpose(
                self.date_dim_name, ..., fourier_dim
            ),
        )

        return pmd.Deterministic(
            f"{self.fourier.prefix}_contribution",
            fourier_components.sum(dim=fourier_dim),
        )

    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Set the data for new predictions.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance
        model : pm.Model
            The PyMC model
        X : xr.Dataset
            The dataset for prediction
        """
        # Get dates from the new dataset
        new_dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )

        # Update the data
        new_data = {
            f"{self.fourier.prefix}_day": self.fourier._get_days_in_period(
                new_dates
            ).to_numpy()
        }
        pm.set_data(new_data=new_data, model=model)


class LinearTrendEffect(MuEffect):
    """Wrapper for LinearTrend to use with MMM's MuEffect protocol.

    This class adapts the LinearTrend component to be used as an additive effect
    in the MMM model.

    Parameters
    ----------
    trend : LinearTrend
        The LinearTrend instance to wrap.
    prefix : str
        The prefix to use for variables in the model.
    date_dim_name : str
        The name of the date dimension in the model.

    Examples
    --------
    Out of sample predictions:

    .. note::

        No new changepoints are used for the out of sample predictions. The trend
        effect is linearly extrapolated from the last changepoint.

    .. plot::
        :include-source: True
        :context: reset

        import pandas as pd
        import numpy as np

        import matplotlib.pyplot as plt

        import pymc as pm
        import pymc.dims as pmd

        from pymc_marketing.mmm.linear_trend import LinearTrend
        from pymc_marketing.mmm.additive_effect import LinearTrendEffect

        seed = sum(map(ord, "LinearTrend out of sample"))
        rng = np.random.default_rng(seed)


        class MockMMM:
            pass


        dates = pd.date_range("2025-01-01", periods=52, freq="W")
        coords = {"date": dates}
        model = pm.Model(coords=coords)

        mock_mmm = MockMMM()
        mock_mmm.dims = ()
        mock_mmm.model = model

        effect = LinearTrendEffect(
            trend=LinearTrend(n_changepoints=8),
            prefix="trend",
        )

        with mock_mmm.model:
            effect.create_data(mock_mmm)
            pmd.Deterministic(
                "effect",
                effect.create_effect(mock_mmm),
                dims="date",
            )

            idata = pm.sample_prior_predictive(random_seed=rng)

        idata["posterior"] = idata.prior

        n_new = 10 + 1
        new_dates = pd.date_range(
            dates.max(),
            periods=n_new,
            freq="W",
        )


        with mock_mmm.model:
            mock_mmm.model.set_dim("date", n_new, new_dates)

            effect.set_data(mock_mmm, mock_mmm.model, None)

            pm.sample_posterior_predictive(
                idata,
                var_names=["effect"],
                random_seed=rng,
                extend_inferencedata=True,
            )

        draw = rng.choice(range(idata.posterior.sizes["draw"]))
        sel = dict(chain=0, draw=draw)

        before = idata.posterior["effect"].sel(sel).to_series()
        after = idata.posterior_predictive["effect"].sel(sel).to_series()

        ax = before.plot(color="C0")
        after.plot(color="C0", linestyle="dashed", ax=ax)
        plt.show()

    """

    trend: InstanceOf[LinearTrend]
    prefix: str
    date_dim_name: str = Field("date")
    linear_trend_first_date: Any = Field(default=None, exclude=True)
    linear_trend_last_date: Any = Field(default=None, exclude=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict. ``__type__`` is injected by the registry wrapper."""
        return {
            "trend": self.trend.to_dict(),
            "prefix": self.prefix,
            "date_dim_name": self.date_dim_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearTrendEffect":
        """Reconstruct from a dict, using registry for nested LinearTrend."""
        from pymc_marketing.serialization import serialization

        work = {k: v for k, v in data.items() if k != Key.TYPE}
        trend_data = work["trend"]
        if Key.TYPE in trend_data:
            trend = serialization.deserialize(trend_data)
        else:
            from pymc_extras.deserialize import deserialize

            trend_dict = trend_data.copy()
            if trend_dict.get("priors"):
                trend_dict["priors"] = {
                    k: deserialize(v) for k, v in trend_dict["priors"].items()
                }
            trend = LinearTrend.model_validate(trend_dict)
        return cls(
            trend=trend,
            prefix=work["prefix"],
            date_dim_name=work.get("date_dim_name", "date"),
        )

    def create_data(self, mmm: Model) -> None:
        """Create the required data in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.
        """
        model: pm.Model = mmm.model

        # Create time index data (normalized between 0 and 1)
        dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )
        self.linear_trend_first_date = dates[0]
        self.linear_trend_last_date = dates.max()
        t = (dates - self.linear_trend_first_date).days.astype(float)

        pmd.Data(f"{self.prefix}_t", t, dims=self.date_dim_name)

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the trend effect in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.

        Returns
        -------
        XTensorVariable
            The trend effect in the model.
        """
        model: pm.Model = mmm.model

        # Get the time data
        t_name = f"{self.prefix}_t"
        t = model[t_name]

        # Scale by the training span, fixed when the model is built. The
        # maximum of the data would follow ``set_data`` to the prediction
        # dates, which must instead map past 1 so that the trend continues
        # from the last changepoint (#1569, #3298).
        t_max = float((self.linear_trend_last_date - self.linear_trend_first_date).days)
        scale = t_max if t_max > 0 else 1.0
        trend_effect = self.trend.apply(t / scale, t_max=t_max / scale)

        return pmd.Deterministic(
            effect_contribution_name(self.prefix),
            trend_effect,
        )

    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Set the data for new predictions.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.
        model : pm.Model
            The PyMC model.
        X : xr.Dataset
            The dataset for prediction.
        """
        # Create normalized time index for new data
        new_dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )
        t = (new_dates - self.linear_trend_first_date).days.astype(float)

        # Update the data
        pm.set_data({f"{self.prefix}_t": t}, model=model)


class EventAdditiveEffect(MuEffect):
    """Event effect class for the MMM.

    Parameters
    ----------
    df_events : pd.DataFrame
        The DataFrame containing the event data.
            * `name`: name of the event. Used as the model coordinates.
            * `start_date`: start date of the event
            * `end_date`: end date of the event
    prefix : str
        The prefix to use for the event effect and associated variables.
    effect : EventEffect
        The event effect to apply.
    reference_date : str
        The arbitrary reference date to calculate distance from events in days. Default
        is "2025-01-01".
    date_dim_name : str
        The name of the date dimension in the model. Default is "date".
    period_days : int, optional
        Number of days covered by each model date. ``None`` (default) evaluates
        the basis once per model date, at the date label. Set it (for example
        ``period_days=7`` for weekly data) to evaluate the basis on every day of
        the period and sum the daily values, so each period gets the effect of
        all its days. This works with any basis and handles multi-day events.
    period_anchor : Literal["start", "end"]
        Whether the model date labels the first day of the period (``"start"``)
        or the last day (``"end"``, as with pandas ``"W"`` / ``"W-SUN"`` labels).
        Only used when ``period_days`` is set. Default is ``"start"``.

    """

    df_events: InstanceOf[pd.DataFrame]
    prefix: str
    effect: EventEffect
    reference_date: str = "2025-01-01"
    date_dim_name: str = "date"
    period_days: int | None = Field(default=None, ge=1)
    period_anchor: Literal["start", "end"] = "start"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict with ``__type__`` key.

        The ``df_events`` DataFrame is NOT included in the dict; instead a
        ``df_events_group`` key stores the idata group path where it lives.
        """
        return {
            "prefix": self.prefix,
            "reference_date": self.reference_date,
            "date_dim_name": self.date_dim_name,
            "effect": self.effect.to_dict(),
            "df_events_group": f"supplementary_data_{self.prefix}",
            "period_days": self.period_days,
            "period_anchor": self.period_anchor,
        }

    def model_post_init(self, context: Any, /) -> None:
        """Post initialization of the model."""
        if missing_columns := set(["start_date", "end_date", "name"]).difference(
            self.df_events.columns
        ):
            raise ValueError(f"Columns {missing_columns} are missing in df_events.")

        self.effect.basis.prefix = self.prefix

    @property
    def start_dates(self) -> pd.Series:
        """The start dates of the events."""
        return pd.to_datetime(self.df_events["start_date"])

    @property
    def end_dates(self) -> pd.Series:
        """The end dates of the events."""
        return pd.to_datetime(self.df_events["end_date"])

    @property
    def period_dim(self) -> str:
        """Name of the within-period day dimension that is summed out."""
        return f"{self.prefix}_period_day"

    @property
    def period_offsets(self) -> npt.NDArray[np.int64] | None:
        """Day offsets from the date label to each day of its period."""
        if self.period_days is None:
            return None
        if self.period_anchor == "start":
            return np.arange(self.period_days)
        return np.arange(-self.period_days + 1, 1)

    def create_data(self, mmm: Model) -> None:
        """Create the required data in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.

        """
        model: pm.Model = mmm.model

        model_dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )

        model.add_coord(self.prefix, self.df_events["name"].to_numpy())

        if "days" not in model:
            pmd.Data(
                "days",
                days_from_reference(model_dates, self.reference_date),
                dims=self.date_dim_name,
            )

        pmd.Data(
            f"{self.prefix}_start_diff",
            days_from_reference(self.start_dates, self.reference_date),
            dims=self.prefix,
        )
        pmd.Data(
            f"{self.prefix}_end_diff",
            days_from_reference(self.end_dates, self.reference_date),
            dims=self.prefix,
        )

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the event effect in the model.

        Parameters
        ----------
        mmm : MMM
            The MMM model instance.

        Returns
        -------
        XTensorVariable
            The average event effect in the model.

        """
        model: pm.Model = mmm.model

        days = model["days"]
        sum_dims: tuple[str, ...] = (self.prefix,)
        if (offsets := self.period_offsets) is not None:
            # Evaluate the basis on every day of each period, then sum them.
            days = days + ptx.as_xtensor(offsets, dims=(self.period_dim,))
            sum_dims = (self.prefix, self.period_dim)

        start_ref = days - model[f"{self.prefix}_start_diff"]
        end_ref = days - model[f"{self.prefix}_end_diff"]

        def create_basis_matrix(start_ref, end_ref):
            return ptx.math.where(
                (start_ref >= 0) & (end_ref <= 0),
                0,
                ptx.math.where(
                    ptx.math.abs(start_ref) < ptx.math.abs(end_ref), start_ref, end_ref
                ),
            )

        X = create_basis_matrix(start_ref, end_ref)
        event_effect = self.effect.apply(X, name=self.prefix)

        return pmd.Deterministic(
            self.contribution_var_name,
            event_effect.sum(dim=sum_dims),
        )

    @property
    def contribution_var_name(self) -> str:
        """Event effects register ``f"{prefix}_total_effect"``."""
        return f"{self.prefix}_total_effect"

    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Set the data for new predictions."""
        new_dates = _get_datetime_coords(
            model.coords[self.date_dim_name], self.date_dim_name
        )

        new_data = {
            "days": days_from_reference(new_dates, self.reference_date),
        }
        pm.set_data(new_data=new_data, model=model)

    def idata_groups(self) -> dict[str, xr.Dataset]:
        """Return the events DataFrame as a supplementary idata group."""
        return {
            f"supplementary_data_{self.prefix}": xr.Dataset.from_dataframe(
                self.df_events.reset_index(drop=True)
            ),
        }


def _deserialize_event_additive_effect(
    data: dict[str, Any],
    context: Any,
) -> EventAdditiveEffect:
    from pymc_marketing.serialization import SerializationError, serialization

    group_name = data["df_events_group"]

    if context is None or context.idata is None:
        raise SerializationError(
            f"Cannot deserialize EventAdditiveEffect: no DataTree "
            f"provided. The df_events DataFrame is stored in idata group "
            f"'{group_name}' and requires a DeserializationContext with idata."
        )

    try:
        ds = context.idata[group_name]
        if hasattr(ds, "dataset"):
            ds = ds.dataset
        df_events = ds.to_dataframe().reset_index()
    except (KeyError, AttributeError) as e:
        raise SerializationError(
            f"Cannot read supplementary data group '{group_name}' from DataTree: {e}"
        ) from e

    effect_data = data["effect"]
    if Key.TYPE in effect_data:
        effect = serialization.deserialize(effect_data)
    else:
        effect = EventEffect.from_dict(effect_data.get("data", effect_data))

    return EventAdditiveEffect(
        df_events=df_events,
        effect=effect,
        prefix=data["prefix"],
        reference_date=data.get("reference_date", "2025-01-01"),
        date_dim_name=data.get("date_dim_name", "date"),
        period_days=data.get("period_days"),
        period_anchor=data.get("period_anchor", "start"),
    )


def _register_event_additive_effect() -> None:
    from pymc_marketing.serialization import serialization

    serialization.register(
        f"{EventAdditiveEffect.__module__}.{EventAdditiveEffect.__qualname__}",
        EventAdditiveEffect,
        deserializer=_deserialize_event_additive_effect,
    )


_register_event_additive_effect()
