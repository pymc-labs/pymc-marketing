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

"""Composable model terms for building ``pymc.dims`` subgraphs from xarray data.

``pymc_marketing.terms`` provides a small set of built-in pieces.
``Parameter``/``Intercept``, ``Dot``, ``Transform``, ``Named``, ``Ref``, and ``SumOver`` compose arithmetically.
``expression.named(name)`` records an expression as a deterministic and ``expression.sum(dim)`` reduces a dimension.
**This module is not a full
modeling toolkit** --- it does not ship complete hierarchical,
domain-specific, or observation-model wrappers.  It is a **thin, expressive
core** that lets you build what you need by subclassing ``ModelTerm`` and
reusing the same helpers and operators that built-ins use.  If a term is
missing from this package, that is the intended path: write a custom term,
compose it with ``+`` / ``*`` / ``-``, and the framework handles coords,
data registration, tensor construction, and prediction updates.

The framework is ``pymc.dims``-native.  ``create_variable()`` returns an
``XTensorVariable`` (dimensional tensor).  Built-in terms use ``pmd.Data``
for shared data and ``pmd.Normal`` with ``xdist=True`` for variables.
Custom terms should use ``pymc.dims`` and ``pytensor.xtensor`` throughout
to ensure compatibility during composition.

Extending
---------
This module is designed so that **the parts you do not find here are the
parts you are meant to write.**  ``ModelTerm`` is the extension base;
subclass it, implement five lifecycle methods, and the result composes
with the built-ins via ``+`` / ``*`` / ``-`` --- no framework changes
required.

Lifecycle (per term)
^^^^^^^^^^^^^^^^^^^^
- ``get_coords(ds)`` -- return coordinates from data variables (outside model)
- ``add_coords(ds)`` -- add model-only coordinates, if not in dataset (inside model context)
- ``register_data(ds)`` -- register ``pmd.Data`` shared variables (inside model)
- ``create_variable()`` -- build a dimensional tensor **inside** a ``pm.Model`` context
- ``set_data(ds, model)`` -- update shared variables for prediction

``register_data`` calls ``add_coords`` before ``register_data`` on each
``ModelTerm``, so dynamic coordinates are handled automatically.

Rules
^^^^^
- ``get_coords`` should be **pure** (no model context).
- Guard ``pmd.Data`` registration with ``if name not in model`` to share
  data between terms.
- ``create_variable`` must return a dims-compatible (xtensor) tensor.
- Each RV name must be unique across the full expression tree.
- ``build_param`` accepts ``VariableFactory``, ``ModelTerm``, ``xr.DataArray``,
  or numeric literal.  ``Prior.create_variable`` is called with ``xdist=True``.

Serialization
^^^^^^^^^^^^^
Built-in terms serialize through :mod:`pymc_marketing.serialization`
(``to_dict`` / ``from_dict`` are registered), so recipes stored in
``model_config`` survive ``fit()`` (attrs are JSON-serialized at sampling
time) and ``save()`` / ``load()``.

Custom terms do not need subclassing to participate (the protocol stays
open); serialization has two routes:

- **Dataclass terms** are the low-ceremony route: because all term
  containers are dataclasses, this is the recommended form for custom
  terms (see :mod:`pymc_marketing.serialization`).
- **Non-dataclass terms** implement ``to_dict`` / ``from_dict`` and
  register with ``@serialization.register`` (pydantic classes can inherit
  ``SerializableBaseModel`` to get both automatically). Serializing a
  composition that contains an unknown term raises
  :class:`~pymc_marketing.serialization.SerializationError`.

Children of composed terms (``Sum``, ``Product``, ``Transform``) may be
terms, ``VariableFactory`` (``Prior``, ...), ``xr.DataArray``,
``DeferredFactory``, or numeric literals. ``Transform`` functions serialize
by name and are resolved with ``pymc_extras.prior._get_transform``:
``pytensor.xtensor.math`` / ``pytensor.xtensor.linalg`` functions, or
transforms registered with ``pymc_extras.prior.register_tensor_transform``.

``Parameter`` and ``Intercept``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
These are the same kind of term: a named free parameter whose shape
comes from the prior (scalar when no ``dims``; dimensional when the prior
carries ``dims``).  ``Intercept`` is a convenience alias with ``name``
defaulting to ``"intercept"``; use ``Parameter`` when the role is not an
intercept (e.g. a cohort scale or product effect).  When the prior
carries ``dims``, coordinates are automatically extracted from the dataset
during ``collect_coords``.

Example: custom gather term
^^^^^^^^^^^^^^^^^^^^^^^^^^^
Copy this into your project as a starting point for cohort / index /
group gathers:

.. code-block:: python

    @dataclass
    class Indexed(ModelTerm):
        base: Any
        index_var: str

        def get_coords(self, ds):
            return get_coords(self.base, ds)

        def register_data(self, ds):
            register_data(self.base, ds=ds)
            model = pm.modelcontext(None)
            if self.index_var not in model:
                pmd.Data(
                    self.index_var, ds[self.index_var], dims=ds[self.index_var].dims
                )

        def create_variable(self):
            base_val = build_param(self.base)
            model = pm.modelcontext(None)
            idx = model[self.index_var]
            return base_val[idx]

        def set_data(self, ds, model=None):
            set_data(self.base, ds=ds, model=model)
            if self.index_var in ds:
                pm.set_data({self.index_var: ds[self.index_var].values}, model=model)

Usage (custom + built-ins composed in one expression):

.. code-block:: python

    import pytensor.xtensor as ptx
    from pymc_extras.prior import Prior
    from pymc_marketing.terms import (
        Dot,
        Parameter,
        Transform,
        build_param,
        collect_coords,
        get_coords,
        register_data,
        set_data,
    )

    mu = Indexed(
        Parameter("alpha_scale", prior=Prior("HalfNormal", dims="cohort")),
        "cohort_idx",
    ) * Transform(
        -Dot(var_name="covars", name="coef_alpha", prior=Prior("Normal", dims="covar")),
        ptx.math.exp,
    )
    coords = collect_coords(mu, ds=ds)
    with pm.Model(coords=coords) as model:
        register_data(mu, ds=ds)
        alpha = build_param(mu)

Examples
--------
Built-ins cover the common pieces.  The explicit four-step lifecycle
(``collect_coords`` / ``register_data`` / ``build_param`` / ``set_data``)
works the same for built-ins and custom terms --- no hidden helpers.

.. code-block:: python

    import pymc.dims as pmd
    import pytensor.xtensor as ptx
    from pymc_extras.prior import Prior
    from pymc_marketing.terms import (
        Dot,
        Intercept,
        Transform,
        build_param,
        collect_coords,
        register_data,
    )

    mu = Intercept(name="mu") + Dot(var_name="x", prior=Prior("Normal", dims="feature"))
    sigma = Transform(Intercept(name="sigma"), func=ptx.math.exp)

    coords = collect_coords(mu, sigma, ds=ds)

    with pm.Model(coords=coords) as model:
        register_data(mu, ds=ds)
        register_data(sigma, ds=ds)
        pmd.Normal(
            "y_obs", mu=build_param(mu), sigma=build_param(sigma), observed=ds["y"]
        )

.. code-block:: python

    from pymc_marketing.terms import (
        Parameter,
        Dot,
        collect_coords,
        register_data,
        build_param,
    )

    mu = Parameter("baseline", prior=Prior("Normal", dims="product")) + Dot(
        var_name="x", prior=Prior("Normal", dims="feature")
    )
    coords = collect_coords(mu, ds=ds)
    with pm.Model(coords=coords) as model:
        register_data(mu, ds=ds)
        build_param(mu)

.. code-block:: python

    from pymc_marketing.terms import (
        Dot,
        Intercept,
        collect_coords,
        register_data,
        build_param,
    )

    alpha_branch = Dot(
        var_name="x", name="alpha_coef", prior=Prior("Normal", dims="feature")
    )
    beta_branch = Dot(
        var_name="x", name="beta_coef", prior=Prior("Normal", dims="feature")
    )
    mu = alpha_branch + Intercept(name="offset")
    # beta_branch can be used in a separate expression tree

Gotchas
-------
- ``create_variable()`` should return a dimensional tensor
  (via ``pmd.Normal`` with ``xdist=True``, or ``pytensor.xtensor``).
  Mixing non-xtensor output (e.g., regular ``pm.Normal``) with xtensor
  output in a ``Sum`` will fail when ``build_param`` composes them.
- Two ``Dot`` terms referencing the same ``var_name`` will share the
  ``pmd.Data`` variable automatically (duplicate registration is skipped).
- Two ``Dot`` terms with the same ``var_name`` will also create identically
  named beta variables (``{var_name}_beta``), causing a PyMC "already
  exists" error. Pass a distinct ``name`` to each ``Dot`` to give the
  coefficients different variable names while still sharing the same
  ``pmd.Data`` (e.g. separate alpha and beta coefficient branches on the
  same covariate matrix).
- ``build_param`` is not idempotent --- call it once to create PyMC
  variables, then sample. Calling it a second time tries to create
  variables with the same name, causing a PyMC error. ``Named`` is a
  named wrapper with the same constraint: build once, reference
  afterwards with ``Ref`` (which is freely reusable inside multiple
  ``Named`` expressions).
- Changing the number of observations in ``set_data`` requires rebuilding
  the model. This is a ``pmd.Data`` constraint (dimensional shared variables
  have fixed dimension sizes), not a framework limitation.
- Model-internal coordinates that are not in the dataset can be added
  by overriding ``add_coords``:

  .. code-block:: python

      def add_coords(self, ds):
          model = pm.modelcontext(None)
          unique = list(dict.fromkeys(ds[self.data_source].values))
          model.add_coords({self.data_source: unique})
- Serialization contract: see the "Serialization" section above.
- ``Named`` builds a ``pmd.Deterministic``, so its expression leaves must
  be dims-native: ``Parameter`` / ``Prior`` or ``pytensor.xtensor``
  expressions. Plain-tensor leaves will fail when the deterministic is
  built.
- Terms-built expressions are dimensional (``XTensorVariable``). Consumers
  that require plain pytensor tensors --- custom ``pm.Distribution``
  subclasses, and the predictive distributions of the CLV models --- need an
  explicit ``allow_xtensor_conversion`` at the boundary; see
  ``_as_plain_tensor``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytensor.xtensor as ptx
import xarray as xr
from pymc_extras.deserialize import DeserializableError
from pymc_extras.deserialize import deserialize as pymc_extras_deserialize
from pymc_extras.prior import (
    CUSTOM_TRANSFORMS,
    Prior,
    UnknownTransformError,
    VariableFactory,
    _get_transform,
)
from pytensor.xtensor.type import XTensorVariable, as_xtensor

from pymc_marketing.names import Key
from pymc_marketing.serialization import (
    DeferredFactory,
    SerializationError,
    serialization,
)

__all__ = [
    "Bart",
    "Data",
    "Dot",
    "Equation",
    "GPDataTerm",
    "HSGPPeriodicTerm",
    "HSGPTerm",
    "Intercept",
    "ModelTerm",
    "Named",
    "Observed",
    "Parameter",
    "Product",
    "Ref",
    "SoftPlusHSGPTerm",
    "Sum",
    "SumOver",
    "Transform",
    "build_param",
    "collect_coords",
    "collect_terms",
    "data_vars",
    "frozen_deterministics",
    "get_coords",
    "register_data",
    "sample_vars",
    "set_data",
]


def _as_plain_tensor(x: Any) -> pt.TensorVariable:
    """Adapt a terms-built (xtensor) expression for plain-tensor consumers.

    Built terms produce dimensional (``XTensorVariable``) tensors. Plain
    pytensor consumers --- custom ``pm.Distribution`` subclasses whose
    ``logp`` uses plain pytensor ops --- forbid implicit xtensor-to-tensor
    conversion, so the conversion has to be explicit at the boundary.
    """
    return cast(
        "pt.TensorVariable", pt.as_tensor_variable(x, allow_xtensor_conversion=True)
    )


def _func_name(func: Callable) -> str:
    """Resolve a transform function to its serializable name.

    Scans the same modules, in the same order, as
    ``pymc_extras.prior._get_transform`` so serialized names round-trip.
    """
    name = next(
        (key for key, registered in CUSTOM_TRANSFORMS.items() if registered is func),
        None,
    )
    if name is None:
        for module in (ptx.math, ptx.linalg, ptx):
            name = next(
                (attr for attr in dir(module) if getattr(module, attr, None) is func),
                None,
            )
            if name is not None:
                break
    if name is None:
        raise SerializationError(
            f"Function {func!r} is not serializable. Use a "
            "pytensor.xtensor.math function, or register it with "
            "pymc_extras.prior.register_tensor_transform."
        )
    if _resolve_func(name) is not func:
        raise SerializationError(
            f"{func!r} would serialize as {name!r}, which resolves to "
            f"{_resolve_func(name)!r} (shadowed by a registered transform)."
        )
    return name


def _resolve_func(name: str) -> Callable:
    """Resolve a serialized transform function name to a live callable."""
    try:
        func = _get_transform(name, xdist=True)
    except UnknownTransformError as err:
        raise SerializationError(
            f"Unknown serialized function {name!r}. Use a "
            "pytensor.xtensor.math function, or register it with "
            "pymc_extras.prior.register_tensor_transform."
        ) from err
    if name.startswith("_") and name not in CUSTOM_TRANSFORMS:
        # The underscore rule only guards module-scan noise (dunder and
        # non-function attributes); explicitly registered names opt out.
        raise SerializationError(
            f"Serialized function name {name!r} is private or a dunder "
            "attribute, not a serializable transform. Register it with "
            "pymc_extras.prior.register_tensor_transform to use it by name."
        )
    if not callable(func):
        raise SerializationError(
            f"Serialized transform {name!r} resolved to {func!r}, which is "
            "not callable."
        )
    return func


def _serialize_child(value: Any) -> Any:
    """Serialize a child of a composed term to a JSON-safe value.

    Numeric literals (bools, ints, floats, numpy scalars) become
    ``{"__literal__": value}`` wrappers; registered terms serialize
    through the type registry; pymc-extras objects (``Prior``,
    ``Censored``, ...), ``xr.DataArray``, and ``DeferredFactory``
    serialize via their own ``to_dict``.
    """
    if isinstance(value, (bool, int, float)):
        return {Key.LITERAL: value}
    if isinstance(value, np.bool_):
        return {Key.LITERAL: bool(value)}
    if isinstance(value, np.number):
        return {Key.LITERAL: value.item()}
    if serialization.is_registered(value):
        return serialization.serialize(value)
    if isinstance(value, (VariableFactory, xr.DataArray, DeferredFactory)):
        return value.to_dict()
    raise SerializationError(
        f"Cannot serialize term child of type {type(value).__name__}. "
        "Register it with @serialization.register and implement "
        "to_dict/from_dict, or use a supported child type "
        "(VariableFactory, xr.DataArray, DeferredFactory, numeric literal)."
    )


def _deserialize_child(value: Any) -> Any:
    """Deserialize a serialized term child back to a live object."""
    if isinstance(value, dict):
        if Key.LITERAL in value:
            return value[Key.LITERAL]
        if value.get(Key.DEFERRED) or Key.TYPE in value:
            return serialization.deserialize(value)
        try:
            return pymc_extras_deserialize(value)
        except DeserializableError as err:
            raise SerializationError(
                f"Cannot deserialize term child: {value}. If it is a custom "
                "factory, register it with "
                "pymc_extras.deserialize.register_deserialization "
                "(with a to_dict/from_dict counterpart to "
                "@serialization.register)."
            ) from err
    return value


def _addends(value: Any) -> list[Any]:
    """Return the addends of ``value``, flattening a ``Sum``."""
    return list(value.terms) if isinstance(value, Sum) else [value]


class _TermOps:
    """Arithmetic operators shared by terms, sums and products.

    ``+`` and ``-`` produce a flat :class:`Sum` (except ``0 + term``, which
    returns the term): a ``Sum`` operand of ``+``, or the left operand of
    ``-``, contributes its own terms rather than nesting. The right operand of ``-`` is negated as a whole, so a ``Sum``
    there enters as one ``Product``. ``*`` and unary ``-`` produce a
    :class:`Product`. ``named`` and ``sum`` wrap an expression in :class:`Named`
    and :class:`SumOver`. Defining the operators once here keeps ``ModelTerm``,
    ``Sum`` and ``Product`` from drifting apart.
    """

    def __add__(self, other: Any) -> Sum:
        """Compose additively with another term."""
        return Sum(_addends(self) + _addends(other))

    def __radd__(self, other: Any) -> Sum | _TermOps:
        """Compose additively from the left; ``0 + term`` returns the term."""
        if isinstance(other, int) and other == 0:
            return self
        return Sum(_addends(other) + _addends(self))

    def __sub__(self, other: Any) -> Sum:
        """Compose additively with the negation of another term."""
        return Sum([*_addends(self), -other])

    def __rsub__(self, other: Any) -> Sum:
        """Compose additively from the left with the negation of this term."""
        return Sum([*_addends(other), -self])

    def __mul__(self, other: Any) -> Product:
        """Compose multiplicatively with another term."""
        return Product(self, other)

    def __rmul__(self, other: Any) -> Product:
        """Compose multiplicatively from the left."""
        return Product(other, self)

    def __neg__(self) -> Product:
        """Return the negation of this term."""
        return Product(-1, self)

    def named(self, name: str, dims: str | Sequence[str] | None = None) -> Named:
        """Record this expression as a named deterministic model variable.

        Parameters
        ----------
        name : str
            Model variable name.
        dims : str or sequence of str, optional
            Output dimension order; defaults to the expression's own order.

        Returns
        -------
        Named
            A term whose value is this expression, recorded under ``name``.
        """
        return Named(name=name, expr=self, dims=dims)

    def sum(self, dim: str) -> SumOver:
        """Sum this expression over one named dimension.

        Parameters
        ----------
        dim : str
            Dimension to reduce.

        Returns
        -------
        SumOver
            A term whose value is this expression summed over ``dim``.
        """
        return SumOver(self, dim=dim)


@dataclass
class ModelTerm(_TermOps):
    """Base class for composable model terms.

    Subclass ``ModelTerm`` to define reusable PyMC subgraph recipes.
    Custom terms compose with the built-ins (``Parameter``, ``Intercept``,
    ``Dot``, ``Transform``, ``Named``, ``Ref``) via ``+``, ``*``, and ``-``
    and use the same
    helpers (``collect_coords``, ``register_data``, ``build_param``,
    ``set_data``) --- no framework changes required.  See the module
    docstring **Extending** section for the full contract and an example.
    """

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Return coordinates needed for this term."""
        return {}

    @property
    def data_vars(self) -> tuple[str, ...]:
        """Dataset variables this term reads as shared data.

        Empty for terms that only build free variables. A term that reads
        data (e.g. :class:`Dot`) overrides this, and
        :func:`data_vars` collects the names from a whole recipe so a model
        builder knows which variables to register.
        """
        return ()

    @property
    def frozen_deterministics(self) -> tuple[str, ...]:
        """Deterministics this term freezes for out-of-sample evaluation.

        Empty by default. A term with a deterministic that reduces over a
        dimension (e.g. a mean over the time dimension) overrides this, and
        :func:`frozen_deterministics` collects the names from a whole recipe
        so a caller can replace them with :func:`deterministics_to_flat`.
        """
        return ()

    def add_coords(self, ds: xr.Dataset) -> None:
        """Add coordinates to the model during ``register_data``.

        Called automatically by the ``register_data`` helper. The active
        model is available via ``pm.modelcontext(None)``. Override this
        to add coordinates that are not discoverable from the dataset
        alone (e.g., unique group labels from a data column).

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing the data variables.
        """

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data variables as ``pmd.Data``."""

    def create_variable(self) -> XTensorVariable | pt.TensorVariable | None:
        """Build the term's tensor contribution.

        Must be called within a ``pm.Model`` context. Override this to
        produce a tensor. Not all terms need to produce a variable —
        data reference terms may only implement ``register_data`` and
        ``set_data``.

        Returns
        -------
        XTensorVariable or pt.TensorVariable or None
        """
        return None

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data variables for out-of-sample prediction.

        Parameters
        ----------
        ds : xr.Dataset
            New dataset containing updated values.
        model : pm.Model, optional
            The PyMC model to update.
        """

    @property
    def sample_vars(self) -> tuple[str, ...]:
        """Names of unobserved variables re-sampled in predictive mode.

        Members of the sixth lifecycle step. When the registered data are
        swapped for out-of-sample prediction, variables listed here are
        re-sampled rather than frozen from the trace, so the term's
        out-of-sample contribution stays conditioned on the new data. The
        default of ``()`` (nothing re-sampled) is correct for terms that
        depend only on free parameters.
        """
        return ()


@serialization.register
@dataclass
class Sum(_TermOps):
    """Container for additive composition via ``+``.

    Created when terms are composed with the ``+`` operator.

    Parameters
    ----------
    terms : list
        The terms to sum together.
    """

    terms: list[Any]

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from all terms."""
        coords: dict[str, Any] = {}
        for term in self.terms:
            coords.update(get_coords(term, ds))
        return coords

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data for all terms.

        Delegates to the module-level ``register_data`` helper which
        calls ``add_coords`` on each term before registering data.
        """
        register_data(self, ds=ds)

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data for all terms."""
        for term in self.terms:
            set_data(term, ds=ds, model=model)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the sum and its children."""
        return {"terms": [_serialize_child(term) for term in self.terms]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sum:
        """Reconstruct a sum from its serialized form."""
        return cls(terms=[_deserialize_child(term) for term in data["terms"]])


@serialization.register
@dataclass
class Product(_TermOps):
    """Container for multiplicative composition via ``*``.

    Created when terms are composed with the ``*`` operator.

    Parameters
    ----------
    left : Any
        Left operand.
    right : Any
        Right operand.
    """

    left: Any
    right: Any

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from both operands."""
        return {
            **get_coords(self.left, ds),
            **get_coords(self.right, ds),
        }

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data for both operands."""
        register_data(self, ds=ds)

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data for both operands."""
        set_data(self.left, ds=ds, model=model)
        set_data(self.right, ds=ds, model=model)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the product and both operands."""
        return {
            "left": _serialize_child(self.left),
            "right": _serialize_child(self.right),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Product:
        """Reconstruct a product from its serialized form."""
        return cls(
            left=_deserialize_child(data["left"]),
            right=_deserialize_child(data["right"]),
        )


@serialization.register
@dataclass
class Parameter(ModelTerm):
    """Named free parameter (scalar or dimensional via ``prior.dims``).

    ``Parameter`` is the general-purpose leaf for free random variables.
    ``Intercept`` is a convenience alias that defaults ``name`` to
    ``"intercept"``; both share the same lifecycle.

    Each parameter in the same ``pm.Model`` must have a unique ``name``.
    Two parameters with the same name (even in different expression trees,
    e.g., a ``mu`` expression and a ``sigma`` expression) will clash when
    ``build_param`` creates the variables.

    Parameters
    ----------
    name : str
        Name for the PyMC variable (required).
    prior : VariableFactory
        Prior distribution for the parameter. Any ``VariableFactory``
        (``Prior``, ``Censored``, ``Scaled``, custom) is accepted.
        When the prior carries ``dims`` (e.g. ``Prior(..., dims="cohort")``),
        ``get_coords`` will extract those coordinates from the dataset.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.terms import (
            Parameter,
            Dot,
            Intercept,
            collect_coords,
            register_data,
            build_param,
        )

        # scalar
        mu = Parameter("mu") + Dot(var_name="x", prior=Prior("Normal", dims="feature"))

        # dimensional (cohort)
        alpha = Parameter("alpha_scale", prior=Prior("HalfNormal", dims="cohort"))

        # same concept, GLM sugar
        intercept = Intercept("intercept")  # defaults to name="intercept"
    """

    name: str
    prior: VariableFactory = field(default_factory=lambda: Prior("Normal"))

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from ``prior.dims`` present in the dataset."""
        dims = getattr(self.prior, "dims", None)
        if dims is None:
            return {}
        if isinstance(dims, str):
            dims = (dims,)
        dims = cast("tuple[str, ...]", dims)
        return {d: ds.coords[d].values.tolist() for d in dims if d in ds.coords}

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Build a free parameter variable."""
        return self.prior.create_variable(self.name, xdist=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parameter name and prior."""
        return {"name": self.name, "prior": _serialize_child(self.prior)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Parameter:
        """Reconstruct a parameter from its serialized form."""
        prior = data.get("prior")
        return cls(
            name=data["name"],
            prior=_deserialize_child(prior) if prior is not None else Prior("Normal"),
        )


@serialization.register
@dataclass
class Intercept(Parameter):
    """GLM-style intercept term; same as :class:`Parameter` with a default name.

    ``Intercept`` is provided for familiar GLM notation.  It is identical
    to ``Parameter`` in behavior and lifecycle.  Use ``Parameter`` when the
    role is not an intercept (e.g. a cohort scale or product effect).

    Parameters
    ----------
    name : str
        Name for the PyMC variable.  Defaults to ``"intercept"``.
    prior : VariableFactory
        Prior distribution.  Any ``VariableFactory`` is accepted.
    """

    name: str = "intercept"
    prior: VariableFactory = field(default_factory=lambda: Prior("Normal"))


@serialization.register
@dataclass(kw_only=True)
class Dot(ModelTerm):
    """Linear predictor term: ``data @ beta``.

    Registers the data variable as ``pmd.Data`` for out-of-sample prediction.

    Parameters
    ----------
    var_name : str
        Name of the data variable in the dataset.
    prior : VariableFactory
        Prior for the beta coefficients. Any ``VariableFactory`` is
        accepted. The coefficient's dims decide what the dot product
        contracts: giving the prior the **last** dim of the data variable
        contracts that axis and leaves the leading dims
        (``Dot(var_name="x", prior=Prior("Normal", dims="feature"))`` over
        an ``(obs, feature)`` variable yields ``(obs,)``), while a prior
        **without** dims broadcasts over that last axis, giving one
        coefficient per element and keeping it in the result
        (``Dot(var_name="market_size", prior=Prior("Normal"))`` over a
        ``(product,)`` variable yields ``(product,)``).
    name : str, optional
        Name for the coefficient variable. Defaults to ``{var_name}_beta``.
        Provide a distinct ``name`` to reference the same ``var_name`` from
        multiple terms (e.g. separate alpha and beta coefficient branches)
        without colliding on the coefficient variable name.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.terms import (
            Dot,
            Intercept,
            collect_coords,
            register_data,
            build_param,
        )

        # basic
        mu = Intercept("mu") + Dot(var_name="x", prior=Prior("Normal", dims="feature"))

        # two branches on the same data, distinct coefficient names
        alpha_branch = Dot(
            var_name="x", name="alpha_coef", prior=Prior("Normal", dims="feature")
        )
        beta_branch = Dot(
            var_name="x", name="beta_coef", prior=Prior("Normal", dims="feature")
        )
    """

    var_name: str
    prior: VariableFactory
    name: str | None = None

    def __post_init__(self):
        """Set the default coefficient name to ``{var_name}_beta``."""
        if self.name is None:
            self.name = f"{self.var_name}_beta"

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Extract coordinates from the data variable."""
        return {
            cast("str", k): v.values.tolist()
            for k, v in ds[self.var_name].coords.items()
        }

    def register_data(self, ds: xr.Dataset) -> None:
        """Register the data variable as ``pmd.Data``."""
        model = pm.modelcontext(None)
        if self.var_name not in model:
            pmd.Data(self.var_name, ds[self.var_name])

    @property
    def data_vars(self) -> tuple[str, ...]:
        """The wrapped data variable."""
        return (self.var_name,)

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update ``pmd.Data`` for prediction."""
        if self.var_name in ds:
            da = ds[self.var_name]
            coords = {dim: ds[dim].values for dim in da.dims if dim in ds.coords}
            pm.set_data({self.var_name: da.values}, model=model, coords=coords)

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Build ``data @ beta`` tensor."""
        model = pm.modelcontext(None)
        data = model[self.var_name]
        beta = self.prior.create_variable(self.name, xdist=True)
        return data @ beta

    def to_dict(self) -> dict[str, Any]:
        """Serialize the data variable, coefficient prior, and name."""
        return {
            "var_name": self.var_name,
            "prior": _serialize_child(self.prior),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Dot:
        """Reconstruct a dot term from its serialized form."""
        return cls(
            var_name=data["var_name"],
            prior=_deserialize_child(data["prior"]),
            name=data.get("name"),
        )


@serialization.register
@dataclass
class Transform(ModelTerm):
    """Apply a pytensor function to a term's output.

    Delegates coordinates, data registration, and data updating to the
    inner expression. Covers link functions and arbitrary transformations
    without a separate link system.

    Parameters
    ----------
    inner : Any
        Inner expression accepted by ``build_param``
        (``ModelTerm``, ``Sum``, ``float``, ``Prior``, etc.).
    func : Callable
        A pytensor function applied to ``build_param(inner)``.
        E.g., ``pytensor.xtensor.math.exp``, ``ptx.math.sigmoid``.

    Examples
    --------
    .. code-block:: python

        import pytensor.xtensor as ptx

        sigma = Transform(Intercept(name="sigma"), func=ptx.math.exp)

    ``inner`` may be any expression, including custom ``ModelTerm``
    subclasses and composed trees:

    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.terms import Dot, Transform

        effect = Transform(
            Dot(var_name="x", prior=Prior("Normal", dims="feature")),
            func=ptx.math.softplus,
        )
    """

    inner: Any
    func: Callable

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from the inner expression."""
        return get_coords(self.inner, ds)

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data for the inner expression."""
        register_data(self.inner, ds=ds)

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Build ``func(build_param(inner))``."""
        return self.func(build_param(self.inner))

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data for the inner expression."""
        set_data(self.inner, ds=ds, model=model)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inner expression and the applied function."""
        return {
            "inner": _serialize_child(self.inner),
            "func": _func_name(self.func),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transform:
        """Reconstruct a transform from its serialized form."""
        return cls(
            inner=_deserialize_child(data["inner"]),
            func=_resolve_func(data["func"]),
        )


@serialization.register
@dataclass
class Named(ModelTerm):
    """Compose an expression into a named deterministic variable.

    The inner expression is built lazily within the model context:
    ``build_param`` produces the value and ``pmd.Deterministic`` stores it
    under ``name``. Coordinates, data registration, and data updating
    delegate to the inner expression. Useful for naming intermediate
    effects (scales, link outputs) that should appear in the posterior.

    The expression leaves must be dims-native: ``Parameter`` / ``Prior``
    or ``pytensor.xtensor`` expressions.

    Parameters
    ----------
    name : str
        Name of the deterministic variable.
    expr : Any
        Inner expression accepted by ``build_param``.
    dims : str or sequence of str, optional
        Dimensions for the deterministic variable. These **align** the
        built value onto ``dims`` (``pmd.Deterministic`` transposes), so
        they must be a permutation of the inner value's dims, not a new
        declaration - a value without those dims raises ``ValueError``.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.terms import Named, Parameter, Ref

        scale = Named(
            "scale",
            Parameter("scale_raw", prior=Prior("HalfNormal", dims="product")),
            dims="product",
        )

        # an effect that references another built variable: build once with
        # ``Named``, reference afterwards with ``Ref``
        effect = Named(
            "effect",
            Ref("scale") * Parameter("kappa", prior=Prior("Normal", dims="product")),
            dims="product",
        )
    """

    name: str
    expr: Any
    dims: str | Sequence[str] | None = None

    def __post_init__(self):
        """Normalize ``dims`` to a tuple, mirroring ``Prior``."""
        if self.dims is None:
            return
        if isinstance(self.dims, str):
            self.dims = (self.dims,)
        elif not isinstance(self.dims, tuple):
            self.dims = tuple(self.dims)

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from the inner expression.

        ``Named`` does not declare its own coords: ``dims`` aligns the
        built value onto an existing permutation, so coordinates arrive
        from the inner expression's leaves.
        """
        return get_coords(self.expr, ds)

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data for the inner expression."""
        register_data(self.expr, ds=ds)

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data for the inner expression."""
        set_data(self.expr, ds=ds, model=model)

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Build the named deterministic from the inner expression.

        A ``VariableFactory`` passed *directly* as ``expr`` gets a derived
        name (``<name>_param``) instead of ``build_param``'s default, so
        several ``Named`` terms do not collide. A factory nested inside a
        composition does not get that treatment - wrap it in a
        ``Parameter`` (which names itself) instead of relying on the
        derived name.
        """
        return pmd.Deterministic(
            self.name,
            build_param(self.expr, name=f"{self.name}_param"),
            dims=self.dims,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the name, expression, and dims."""
        data: dict[str, Any] = {
            "name": self.name,
            "expr": _serialize_child(self.expr),
        }
        if self.dims is not None:
            data["dims"] = self.dims
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Named:
        """Reconstruct a named term from its serialized form."""
        return cls(
            name=data["name"],
            expr=_deserialize_child(data["expr"]),
            dims=data.get("dims"),
        )


@serialization.register
@dataclass
class SumOver(ModelTerm):
    """Sum an expression over one named dimension.

    Usually created with ``expression.sum(dim)``.

    Parameters
    ----------
    inner : Any
        Expression accepted by ``build_param``; its value must carry ``dim``.
    dim : str
        Dimension to reduce.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.terms import Dot

        contribution = Dot(var_name="x", prior=Prior("Normal", dims="feature"))
        total = contribution.sum("obs")
    """

    inner: Any
    dim: str

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        """Collect coordinates from the inner expression."""
        return get_coords(self.inner, ds)

    def register_data(self, ds: xr.Dataset) -> None:
        """Register shared data for the inner expression."""
        register_data(self.inner, ds=ds)

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Build the inner expression and sum it over ``dim``."""
        value: Any = build_param(self.inner)
        dims = tuple(getattr(value, "dims", ()))
        if self.dim not in dims:
            raise ValueError(
                f"Cannot sum over {self.dim!r}; the expression has dimensions {dims}."
            )
        return cast("XTensorVariable", value.sum(dim=self.dim))

    def set_data(self, ds: xr.Dataset, model: pm.Model | None = None) -> None:
        """Update shared data for the inner expression."""
        set_data(self.inner, ds=ds, model=model)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inner expression and reduced dimension."""
        return {"inner": _serialize_child(self.inner), "dim": self.dim}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SumOver:
        """Reconstruct a dimension sum from its serialized form."""
        return cls(inner=_deserialize_child(data["inner"]), dim=data["dim"])


@serialization.register
@dataclass
class Ref(ModelTerm):
    """Reference an already-built named variable in the active model.

    Lets an effect expression composed outside the model depend on another
    built effect (e.g. ``a`` on the ``a_scale`` deterministic) without
    recreating its variables. ``Ref`` resolves at **build time** and
    requires the referenced term to be built earlier in traversal order -
    build once with ``Named``, reference afterwards with ``Ref``.

    ``Ref`` contributes no coordinates of its own: coordinates must come
    from the other leaves in the composition or be supplied by the
    enclosing model.

    Parameters
    ----------
    name : str
        Name of the referenced variable.

    Examples
    --------
    .. code-block:: python

        scale = Named("scale", Parameter("raw", prior=Prior("HalfNormal")))
        effect = Named("effect", Ref("scale") * other_term)
    """

    name: str

    def create_variable(self) -> XTensorVariable | pt.TensorVariable:
        """Resolve the referenced variable from the active model.

        Raises
        ------
        ValueError
            If the variable is not built yet, or if it is not
            dims-native (referencing plain-tensor variables built by
            non-terms model code fails later inside pytensor, so it is
            rejected here with the offending name).
        """
        model = pm.modelcontext(None)
        try:
            variable = model[self.name]
        except KeyError:
            available = ", ".join(sorted(model.named_vars))
            raise ValueError(
                f"Ref({self.name!r}) cannot resolve: {self.name!r} is not "
                "built yet. Terms build during build_param in traversal "
                f"order, so a term referencing {self.name!r} must come "
                f"after the term that builds it. Available named vars: "
                f"{available}."
            ) from None

        if not isinstance(variable, pmd.XTensorVariable):
            raise ValueError(
                f"Ref({self.name!r}) resolved to {variable!r}, which is not "
                "dims-native. Ref must reference a dims-native variable "
                "(built by terms or pmd distributions) - plain-tensor "
                "variables cannot compose into pytensor.xtensor "
                "expressions."
            )
        return variable

    def to_dict(self) -> dict[str, Any]:
        """Serialize the referenced name."""
        return {"name": self.name}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Ref:
        """Reconstruct a reference from its serialized form."""
        return cls(name=data["name"])


def get_coords(param: Any, ds: xr.Dataset) -> dict[str, Any]:
    """Extract coordinates from a term or term composition.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term(s) to extract coordinates from.
    ds : xr.Dataset
        Dataset containing the data variables.

    Returns
    -------
    dict[str, Any]
        Coordinates dict for ``pm.Model`` (or ``pmd`` distributions).
    """
    if isinstance(param, (int, float)):
        return {}
    if isinstance(param, ModelTerm):
        return param.get_coords(ds)
    if isinstance(param, Sum):
        return param.get_coords(ds)
    if isinstance(param, Product):
        return param.get_coords(ds)
    return {}


def register_data(param: Any, *, ds: xr.Dataset) -> None:
    """Register shared data variables as ``pmd.Data`` in the active model.

    Calls ``add_coords`` before ``register_data`` on each ``ModelTerm``.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term(s) containing data variables to register.
    ds : xr.Dataset
        Dataset containing the data values.
    """
    if isinstance(param, (int, float)):
        return
    if isinstance(param, ModelTerm):
        param.add_coords(ds)
        param.register_data(ds)
    if isinstance(param, Sum):
        for term in param.terms:
            register_data(term, ds=ds)
    if isinstance(param, Product):
        register_data(param.left, ds=ds)
        register_data(param.right, ds=ds)


def build_param(
    param: Any, name: str = "param"
) -> XTensorVariable | pt.TensorVariable | int | float:
    """Build a tensor parameter from a term, composition, variable factory, or constant.

    Must be called within a ``pm.Model`` context.

    Parameters
    ----------
    param : ModelTerm | Sum | Product | VariableFactory | int | float | xr.DataArray
        The term(s) or variable factory to build into a tensor.
    name : str
        Variable name used when building standalone ``VariableFactory``
        objects. Terms handle their own naming internally.

    Returns
    -------
    XTensorVariable or pt.TensorVariable or float
        The parameter tensor: ``XTensorVariable`` when dimensional, a plain
        ``pt.TensorVariable`` for non-dims-native terms, or a constant.
    """
    if isinstance(param, (int, float)):
        return param
    if isinstance(param, xr.DataArray):
        return as_xtensor(param.values, dims=cast("Sequence[str]", param.dims))
    if isinstance(param, ModelTerm):
        return cast("XTensorVariable | pt.TensorVariable", param.create_variable())
    if isinstance(param, Sum):
        result: XTensorVariable | pt.TensorVariable | int | float = 0
        for term in param.terms:
            result = result + build_param(term)
        return result
    if isinstance(param, Product):
        return build_param(param.left) * build_param(param.right)
    if isinstance(param, VariableFactory):
        return param.create_variable(name, xdist=True)
    raise TypeError(f"Cannot build param from {type(param)}")


def set_data(param: Any, *, ds: xr.Dataset, model: pm.Model) -> None:
    """Update shared data variables for out-of-sample prediction.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term(s) to update.
    ds : xr.Dataset
        New dataset for prediction.
    model : pm.Model
        The PyMC model to update.
    """
    if isinstance(param, (int, float)):
        return
    if isinstance(param, ModelTerm):
        param.set_data(ds, model=model)
    if isinstance(param, Sum):
        param.set_data(ds, model=model)
    if isinstance(param, Product):
        param.set_data(ds, model=model)


def collect_terms(params: list[Any]) -> list[ModelTerm]:
    """Collect all ``ModelTerm`` instances from a list of parameter specifications.

    Parameters
    ----------
    params : list
        List of parameter specs (terms, term lists, compositions, constants).

    Returns
    -------
    list[ModelTerm]
        Flattened list of all individual term instances.
    """
    result: list[ModelTerm] = []
    for p in params:
        if isinstance(p, ModelTerm):
            result.append(p)
        elif isinstance(p, Sum):
            result.extend(collect_terms(p.terms))
        elif isinstance(p, Product):
            result.extend(collect_terms([p.left, p.right]))
    return result


def data_vars(param: Any) -> list[str]:
    """List the dataset variables a term tree reads, at any depth.

    A term that reads shared data declares it through
    :attr:`ModelTerm.data_vars` (``Dot`` declares the variable it wraps).
    This walks compositions and term wrappers such as ``Named`` and
    ``Transform``, so a covariate nested inside a recipe is still found.
    Order is first-seen and names are unique.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term tree to inspect.

    Returns
    -------
    list[str]
        Names of the dataset variables the tree reads.

    Examples
    --------
    .. code-block:: python

        recipe = Parameter(
            "p_base", prior=Prior("Beta", alpha=1.5, beta=20)
        ) * Transform(Dot(var_name="market_size", prior=Prior("Normal")), ptx.math.exp)
        data_vars(recipe)
        # ['market_size']
    """
    found: list[str] = []

    def walk(node: Any) -> None:
        for name in getattr(node, "data_vars", ()):
            if name not in found:
                found.append(name)
        if isinstance(node, Sum):
            for term in node.terms:
                walk(term)
        elif isinstance(node, Product):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ModelTerm):
            # wrappers (Named.expr, Transform.inner) hold the real recipe
            for inner in _inner_specs(node):
                walk(inner)

    walk(param)
    return found


def frozen_deterministics(param: Any) -> list[str]:
    """Collect the frozen-deterministic names a term tree declares, at any depth.

    A term whose deterministic reduces over a dimension declares it through
    :attr:`ModelTerm.frozen_deterministics` (``SoftPlusHSGPTerm`` declares
    ``{name}_f_mean``). This walks compositions and term wrappers such as
    ``Named`` and ``Transform``, so the names are found in a whole recipe.
    Order is first-seen and names are unique.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term tree to inspect.

    Returns
    -------
    list[str]
        Deterministic names to replace with :func:`deterministics_to_flat`.

    Examples
    --------
    .. code-block:: python

        recipe = SoftPlusHSGPTerm(name="tvp") * media_term
        frozen_deterministics(recipe)
        # ['tvp_f_mean']
    """
    found: list[str] = []

    def walk(node: Any) -> None:
        for name in getattr(node, "frozen_deterministics", ()):
            if name not in found:
                found.append(name)
        if isinstance(node, Sum):
            for term in node.terms:
                walk(term)
        elif isinstance(node, Product):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ModelTerm):
            # wrappers (Named.expr, Transform.inner) hold the real recipe
            for inner in _inner_specs(node):
                walk(inner)

    walk(param)
    return found


def sample_vars(param: Any) -> list[str]:
    """Collect the re-sampled variable names a term tree declares, at any depth.

    A term whose contribution must be recomputed on out-of-sample data
    declares it through :attr:`ModelTerm.sample_vars` (the ``Bart`` term
    declares its ensemble variable). This walks compositions and term
    wrappers such as ``Named`` and ``Transform``, so a nested term's
    variables are found in a whole recipe. Order is first-seen and names
    are unique.

    Parameters
    ----------
    param : ModelTerm, Sum, Product, int, or float
        The term tree to inspect.

    Returns
    -------
    list[str]
        Names of the unobserved variables to re-sample in predictive mode.

    Examples
    --------
    .. code-block:: python

        recipe = Named("f", Bart(var_name="X"))
        sample_vars(recipe)
        # ['bart']
    """
    found: list[str] = []

    def walk(node: Any) -> None:
        for name in getattr(node, "sample_vars", ()):
            if name not in found:
                found.append(name)
        if isinstance(node, Sum):
            for term in node.terms:
                walk(term)
        elif isinstance(node, Product):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ModelTerm):
            # wrappers (Named.expr, Transform.inner) hold the real recipe
            for inner in _inner_specs(node):
                walk(inner)

    walk(param)
    return found


def _inner_specs(term: ModelTerm) -> list[Any]:
    """Return the expressions a wrapper term delegates to, if any.

    Wrapper terms hold their recipe under ``expr`` (``Named``) or ``inner``
    (``Transform``). A custom wrapper can either use one of those names or
    declare its own data variables through :attr:`ModelTerm.data_vars`.
    """
    for attribute in ("expr", "inner"):
        inner = getattr(term, attribute, None)
        if inner is not None:
            return [inner]
    return []


def collect_coords(*params: Any, ds: xr.Dataset) -> dict[str, Any]:
    """Collect coordinates from multiple parameter expressions.

    Convenience wrapper for collecting coordinates from several independent
    term trees (e.g., a ``mu`` expression and a ``sigma`` expression).

    Parameters
    ----------
    *params : Any
        One or more ``ModelTerm``, ``Sum``, ``Product``, or compositions.
    ds : xr.Dataset
        Dataset containing the data variables.

    Returns
    -------
    dict[str, Any]
        Combined coordinates dict for ``pm.Model``.

    Examples
    --------
    .. code-block:: python

        coords = collect_coords(mu, sigma, ds=ds)
        coords["obs"] = ds.coords["obs"].values.tolist()

        with pm.Model(coords=coords) as model:
            ...
    """
    coords: dict[str, Any] = {}
    for param in params:
        coords.update(get_coords(param, ds))
    return coords


# Observed equations: the graph-level machinery for likelihood statements.
# Imported last: the submodules resolve names from this (partially
# initialized) module, which is why they sit below every definition above.
# The supporting internals (Binding, BuildContext, walk, ...) stay importable
# from their private modules, pymc_marketing.terms._graph and _data.
from pymc_marketing.terms._graph import (  # noqa: E402
    Data,
    Equation,
)
from pymc_marketing.terms._observed import Observed  # noqa: E402

# The BART term wraps the optional pymc_bart dependency; importing it here
# (not from the package root) keeps `import pymc_marketing` working without
# pymc-bart installed and registers its serializer as a side effect.
from pymc_marketing.terms.bart import Bart  # noqa: E402

# Gaussian process terms: importing them last resolves their recipe
# vocabulary from this (partially initialized) module, and registering their
# deserializers as a side effect of the import.
from pymc_marketing.terms.gp import (  # noqa: E402
    GPDataTerm,
    HSGPPeriodicTerm,
    HSGPTerm,
    SoftPlusHSGPTerm,
)
