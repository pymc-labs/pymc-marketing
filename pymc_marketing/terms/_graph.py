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

"""Lazy stochastic equations composed with the shared model-term lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from numbers import Integral
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import xarray as xr
from pymc_extras.prior import Prior, VariableFactory
from pytensor.graph.basic import Variable
from xarray.indexes import PandasIndex

from pymc_marketing.mmm.components.base import Transformation
from pymc_marketing.mmm.fourier import FourierBase
from pymc_marketing.mmm.link import LinkFunction, get_link_spec
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import (
    Dot,
    ModelTerm,
    Named,
    Parameter,
    Product,
    Sum,
    build_param,
    get_coords,
    register_data,
)
from pymc_marketing.terms._data import _align_labels, _dates

if TYPE_CHECKING:
    from pymc_marketing.terms._media import MediaTransform

_ACTIVE_CONTEXT: ContextVar[BuildContext | None] = ContextVar(
    "equation_build_context", default=None
)


def _dimensions(dims: str | Sequence[str]) -> tuple[str, ...]:
    result = (dims,) if isinstance(dims, str) else tuple(dims)
    if any(not isinstance(dim, str) or not dim for dim in result):
        raise ValueError("Dimensions must be nonempty strings.")
    if len(result) != len(set(result)):
        raise ValueError("Dimensions must be unique.")
    return result


def _name(value: Any, field: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string.")


def _data_name_conflict(name: str) -> ValueError:
    return ValueError(
        f"Data({name!r}) registers a model data container named {name!r}, which another model variable also claims. "
        "Rename that equation, parameter or term, for example with Equation(name=...)."
    )


def _copy_recipe_value(value: Any) -> Any:
    if isinstance(value, Prior):
        return copy_prior(value)
    if isinstance(value, VariableFactory):
        clone = copy(value)
        for name, item in _attributes(value).items():
            object.__setattr__(clone, name, _copy_recipe_value(item))
        return clone
    if isinstance(value, dict):
        return {key: _copy_recipe_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_copy_recipe_value(item) for item in value)
    if isinstance(value, list):
        return [_copy_recipe_value(item) for item in value]
    if isinstance(value, Variable):
        return value
    return deepcopy(value)


def copy_prior(prior: Prior) -> Prior:
    """Copy a distribution recipe without losing its named core dimensions.

    Parameters
    ----------
    prior : Prior
        Distribution recipe, possibly containing nested priors.

    Returns
    -------
    Prior
        Independent recipe preserving distribution, parameters, dimensions, core dimensions, centering, and transform.

    Notes
    -----
    ``Prior.deepcopy`` currently serializes through a representation without ``core_dims``.
    Reconstructing the semantic fields also deliberately excludes the runtime ``dim_handler``.
    """
    if not isinstance(prior, Prior):
        raise TypeError("Expected a Prior distribution recipe.")
    return Prior(
        prior.distribution,
        dims=prior.dims,
        core_dims=prior.core_dims,
        centered=prior.centered,
        transform=prior.transform,
        **{key: _copy_recipe_value(value) for key, value in prior.parameters.items()},
    )


class GraphTerm(ModelTerm):
    """A lazy graph node using the shared ``ModelTerm`` algebra.

    Subclasses declare symbolic dependencies and implement ``_build(context)``.
    Build-time values belong to the context, never to the reusable specification.
    """

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def dependencies(self) -> tuple[Any, ...]:
        """Return the symbolic expressions on which this node depends."""
        return ()

    def _build(self, context: BuildContext) -> Any:
        raise NotImplementedError

    def _specification_state(self) -> Any:
        """Return semantic configuration for structural mutation detection."""
        return vars(self)

    def create_variable(self) -> Any:
        """Resolve this node through the active identity-aware build context."""
        context = _ACTIVE_CONTEXT.get()
        if context is None:
            raise RuntimeError(
                "Graph terms must be built through BuildContext.build()."
            )
        return context.build(self)

    def __rshift__(self, transformation: Transformation) -> MediaTransform:
        """Apply a configured adstock or saturation to this expression along ``date``.

        ``Data("spend") >> GeometricAdstock(l_max=8) >> LogisticSaturation()``
        applies stages left to right; each ``>>`` creates one ``MediaTransform``.
        """
        if not isinstance(transformation, Transformation):
            return NotImplemented
        from pymc_marketing.terms import _media

        return _media.MediaTransform(self, transformation)


class Data(GraphTerm):
    """Reference a raw, mutable named variable in the model dataset.

    Parameters
    ----------
    var_name : str
        Dataset variable name; no scaling is applied by this term.

    Notes
    -----
    The model data container is named ``var_name`` and is shared with ``Dot`` terms that read the same variable.
    An equation observing the same variable therefore needs its own ``name``.
    Inputs are registered as ``float64`` in original units; the source dataset's values and dtype are unchanged.
    Integer inputs must lie in ``[-2**53, 2**53]`` to convert exactly; explicit casts remain part of the graph.
    """

    def __init__(self, var_name: str) -> None:
        _name(var_name, "var_name")
        self.var_name = var_name

    def _build(self, context: BuildContext) -> Any:
        return context.data(self.var_name)


@dataclass(frozen=True)
class Binding:
    """Effective name, observations, and dimensions for an equation.

    Parameters
    ----------
    name : str
        Unique model variable name.
    observed : str, optional
        Dataset observation variable, or ``None`` for a latent equation.
    dims : tuple of str
        Named dimensions of the equation output.
    """

    name: str
    observed: str | None
    dims: tuple[str, ...]

    def __post_init__(self) -> None:
        _name(self.name, "name")
        _name(self.observed, "observed", optional=True)
        object.__setattr__(self, "dims", _dimensions(self.dims))


class Equation(GraphTerm):
    """Declare a stochastic equation without constructing any PyMC variables.

    Parameters
    ----------
    mu : object, optional
        Convenience expression for the likelihood's ``mu`` parameter.
    likelihood : Prior, optional
        Distribution recipe, defaulting to the identity-link Normal likelihood.
    name : str, optional
        Model variable name, defaulting to ``observed``.
    observed : str, optional
        Dataset observation variable; ``None`` declares a latent equation.
    dims : tuple of str, optional
        Output dimensions. When omitted, an observed equation uses the dimensions
        of its observation variable, otherwise the likelihood dimensions, otherwise
        it is a scalar. Parameter expressions never widen the output.
    parameters : mapping of str to object, optional
        Arbitrary symbolic distribution parameters, including non-``mu`` parameterizations.
        A parameter cannot also be specified in ``likelihood`` or through ``mu``.

    Notes
    -----
    Prediction conditioning holds supplied observations fixed without updating posterior parameter draws.
    It is a forward-prediction policy, not posterior inference with new evidence.
    Missing training observations are rejected rather than automatically imputed.
    """

    def __init__(
        self,
        *,
        mu: Any = None,
        likelihood: Prior | None = None,
        name: str | None = None,
        observed: str | None = None,
        dims: str | Sequence[str] | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        if likelihood is None:
            likelihood = get_link_spec(LinkFunction.IDENTITY).default_likelihood(())
            likelihood.dims = None
        if parameters is not None and not isinstance(parameters, Mapping):
            raise TypeError("parameters must be a mapping of distribution parameters.")
        self.likelihood = likelihood
        self.name = name
        self.observed = observed
        self.dims = None if dims is None else _dimensions(dims)
        self.parameters = dict(parameters or {})
        if mu is not None:
            if "mu" in self.parameters:
                raise ValueError("mu is specified both directly and in parameters.")
            self.parameters["mu"] = mu
        self._validate()

    @property
    def mu(self) -> Any:
        """Return the convenience mean expression, when present."""
        return self.parameters.get("mu")

    @mu.setter
    def mu(self, value: Any) -> None:
        if "mu" in self.likelihood.parameters:
            raise ValueError("mu is already specified in the likelihood recipe.")
        self.parameters["mu"] = value

    def _validate(self) -> None:
        _name(self.name, "name", optional=True)
        _name(self.observed, "observed", optional=True)
        if not isinstance(self.likelihood, Prior):
            raise TypeError("likelihood must be a Prior distribution recipe.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping of distribution parameters.")
        for key in self.parameters:
            _name(key, "Parameter names")
        overlap = self.parameters.keys() & self.likelihood.parameters.keys()
        if overlap:
            raise ValueError(
                f"Parameters are specified in both equation and likelihood: {sorted(overlap)}."
            )
        if "observed" in self.parameters or "observed" in self.likelihood.parameters:
            raise ValueError(
                "Specify observations through Equation.observed or Binding, not parameters."
            )

    def dependencies(self) -> tuple[Any, ...]:
        """Return the symbolic distribution-parameter expressions."""
        return tuple(self.parameters.values())

    def _build(self, context: BuildContext) -> Any:
        self._validate()
        builder = context.equation_builders.get(id(self))
        if builder is not None:
            return builder(self, context)
        binding = context.register_equation(self)
        if context.prediction and binding.name in context.condition_on:
            if binding.observed is None:
                raise ValueError(
                    f"Cannot condition on latent equation {binding.name!r}."
                )
            observed = context._observations(binding)
            return pmd.Deterministic(binding.name, observed, dims=binding.dims)

        prior = context._recipe(self.likelihood)
        if binding.observed is not None and (prior.transform or not prior.centered):
            raise ValueError(
                "Observed equations do not support transformed or noncentered likelihood recipes."
            )
        prior.parameters.update(
            {
                parameter: context.build(expression, name=f"{binding.name}_{parameter}")
                for parameter, expression in self.parameters.items()
            }
        )
        prior.dims = binding.dims
        if not context.prediction and binding.observed is not None:
            prior.parameters["observed"] = context._observations(binding)
        value = prior.create_variable(binding.name, xdist=True)
        if count := context._history_for(binding):
            if binding.observed is None:
                raise ValueError(
                    f"Observation-indexed latent equation {binding.name!r} cannot regenerate an unobserved history."
                )
            history = context._observation_array(binding).isel(date=slice(0, count))
            context._finite(history, binding.observed)
            prefix = pmd.as_xtensor(history)
            future = value.isel(date=slice(count, None))
            return pmd.concat([prefix, future], dim=Dim.DATE)
        return value


def _attributes(value: Any) -> dict[str, Any]:
    result = dict(vars(value)) if hasattr(value, "__dict__") else {}
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            result.setdefault(field.name, getattr(value, field.name))
    # A custom builder can declare symbolic operands directly on its
    # class. Traverse and bind those same operands on the lifecycle clone.
    if isinstance(value, ModelTerm) and not isinstance(value, GraphTerm):
        for cls in type(value).__mro__:
            if cls is ModelTerm:
                break
            for name, child in vars(cls).items():
                if (
                    isinstance(child, (ModelTerm, Sum, Product))
                    and name not in result
                    and getattr(type(value), name, None) is child
                ):
                    result[name] = child
    return result


def _children(value: Any) -> tuple[Any, ...]:
    if isinstance(value, GraphTerm):
        return value.dependencies()
    if isinstance(value, (ModelTerm, Sum, Product)):
        return tuple(_attributes(value).values())
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return ()


def walk(root: Any, stop: Callable[[Any], bool] | None = None) -> Iterator[Any]:
    """Yield each unique symbolic node, rejecting true dependency cycles.

    Parameters
    ----------
    root : object
        Graph term, shared term composition, or container of expressions.
    stop : callable, optional
        Return true to yield a node without traversing its dependencies.

    Yields
    ------
    object
        Each ``ModelTerm``, ``Sum``, or ``Product`` once, in dependency-first order.

    Raises
    ------
    ValueError
        If an expression depends on itself, directly or through other nodes.
    """
    yield from _walk(root, stop=stop)


def _walk(root: Any, stop: Callable[[Any], bool] | None = None) -> Iterator[Any]:
    visited: set[int] = set()
    active: set[int] = set()

    def visit(value: Any) -> Iterator[Any]:
        children = () if stop is not None and stop(value) else _children(value)
        symbolic = isinstance(value, (ModelTerm, Sum, Product))
        if not symbolic and not children:
            return
        key = id(value)
        if key in active:
            raise ValueError("Cycle detected in equation dependencies.")
        if key in visited:
            return
        active.add(key)
        for child in children:
            yield from visit(child)
        active.remove(key)
        visited.add(key)
        if symbolic:
            yield value

    yield from visit(root)


def _symbolic_children(value: Any) -> Iterator[Any]:
    for child in _children(value):
        if isinstance(child, (ModelTerm, Sum, Product)):
            yield child
        else:
            yield from _symbolic_children(child)


def total_lookback(root: Any, stop: Callable[[Any], bool] | None = None) -> int:
    """Return the most training rows any dependency path needs before a forecast.

    Parameters
    ----------
    root : object
        Graph term, shared term composition, or container of expressions.
    stop : callable, optional
        Return true for nodes whose dependencies need no history.

    Returns
    -------
    int
        Largest sum of ``required_history`` along one dependency path. An adstock
        with ``l_max=3`` feeding one with ``l_max=2`` needs ``2 + 1`` rows, even
        when other terms sit between them.

    Raises
    ------
    ValueError
        If a term declares a ``required_history`` that is not a nonnegative integer.
    """
    totals: dict[int, int] = {}
    for node in walk(root, stop=stop):
        own = getattr(node, "required_history", 0)
        if isinstance(own, bool) or not isinstance(own, Integral) or own < 0:
            raise ValueError("Term required_history must be a nonnegative integer.")
        upstream = (
            0
            if stop is not None and stop(node)
            else max(
                (totals[id(child)] for child in _symbolic_children(node)), default=0
            )
        )
        totals[id(node)] = int(own) + upstream
    return max(totals.values(), default=0)


class _Reference(ModelTerm):
    """Route a cloned lifecycle's child operations through its owning context."""

    def __init__(self, context: BuildContext, original: Any) -> None:
        self.context = context
        self.original = original

    def get_coords(self, ds: xr.Dataset) -> dict[str, Any]:
        return self.context._coords(self.original)

    def add_coords(self, ds: xr.Dataset) -> None:
        self.context._add_coords(self.original)

    def register_data(self, ds: xr.Dataset) -> None:
        self.context._register(self.original)

    def create_variable(self) -> Any:
        return self.context.build(self.original)


class BuildContext:
    """Build a shared-term equation graph once per symbolic identity.

    Parameters
    ----------
    ds : xarray.Dataset
        Labeled model data, including any fixed prediction-history prefix.
    bindings : mapping, optional
        Equation identities (``id(equation)`` or equation objects) mapped to effective bindings.
    prediction : bool, default False
        Build generated or held-fixed outputs instead of observed likelihoods.
    condition_on : sequence of str, default ()
        Effective equation names whose observations are held fixed during prediction.
    history_length : int, default 0
        Number of measured historical rows prepended to a prediction dataset.
    default_dims : tuple of str, default ()
        Dimensions for latent equations without explicit or likelihood dimensions.
    allow_constant_date_subset : bool, default False
        Select array constants to covered dataset dates before registering wrapper coordinates.
        Ordinary model and prior construction retain exact date-label alignment.

    Attributes
    ----------
    variables : dict
        Symbolic identity to built value; an equation may store its anonymous history-spliced expression.
    equations : dict
        Built equation identities to original equation specifications.
    equation_names : dict
        Equation identities to their names. Most equations build a named PyMC output; one an
        extension builds itself, such as an equation observing a latent, may not have one.
    data_variables : set of str
        Dataset variables registered as mutable ``float64`` model data containers of the same name.

    Notes
    -----
    Operates inside an active ``pm.Model``.
    Shared terms retain their lifecycle on one shallow clone per identity.
    Child references bind to this context.
    Priors are independent distribution recipes; only a shared ``Parameter`` object establishes parameter identity.
    Declared numeric inputs use ``float64`` views before any shared-term lifecycle runs.
    Observations are frozen from the raw dataset without input conversion or the integer precision guard.
    Neither input registration nor observation registration changes ``ds``.
    """

    def __init__(
        self,
        ds: xr.Dataset,
        *,
        bindings: Mapping[Any, Binding] | None = None,
        prediction: bool = False,
        condition_on: Sequence[str] = (),
        history_length: int = 0,
        default_dims: tuple[str, ...] = (),
        allow_constant_date_subset: bool = False,
    ) -> None:
        if not isinstance(ds, xr.Dataset):
            raise TypeError("BuildContext requires an xarray.Dataset.")
        if (
            isinstance(history_length, bool)
            or not isinstance(history_length, int)
            or history_length < 0
        ):
            raise ValueError("history_length must be a nonnegative integer.")
        if history_length and (
            Dim.DATE not in ds.dims or history_length >= ds.sizes[Dim.DATE]
        ):
            raise ValueError("Prediction history must leave at least one future date.")
        if isinstance(condition_on, str) or any(
            not isinstance(name, str) for name in condition_on
        ):
            raise TypeError("condition_on must be a sequence of equation names.")
        self.ds = ds
        self.prediction = prediction
        self.condition_on = frozenset(condition_on)
        self.history_length = history_length
        self.default_dims = _dimensions(default_dims)
        self._allow_constant_date_subset = allow_constant_date_subset
        self.model = pm.modelcontext(None)
        self.variables: dict[int, Any] = {}
        self.equations: dict[int, Equation] = {}
        self.equation_names: dict[int, str] = {}
        self.data_variables: set[str] = set()
        # Equations an extension builds itself, such as one joint likelihood for
        # several equations, keyed by equation identity
        self.equation_builders: dict[int, Callable[[Equation, BuildContext], Any]] = {}
        self._registered_inputs: dict[Variable, str] = {}
        self._input_arrays: dict[str, xr.DataArray] = {}
        self._registration_datasets: dict[int, xr.Dataset] = {}
        self._labeled_constants: dict[Variable, xr.DataArray] = {}
        self._shared_data_aliases: set[str] = set()
        self._bindings: dict[int, Binding] = {}
        for equation, binding in (bindings or {}).items():
            if not isinstance(binding, Binding):
                raise TypeError("Each effective binding must be a Binding.")
            key = equation if isinstance(equation, int) else id(equation)
            if key in self._bindings and specification_key(
                self._bindings[key]
            ) != specification_key(binding):
                raise ValueError(
                    "One equation cannot have conflicting effective bindings."
                )
            self._bindings[key] = binding
        self._clones: dict[int, Any] = {}
        self._references: dict[int, _Reference] = {}
        self._building: set[int] = set()
        self._phase_active: set[tuple[str, int]] = set()
        self._phase_done: set[tuple[str, int]] = set()
        self._coordinate_cache: dict[int, dict[str, Any]] = {}
        self._names: dict[str, Any] = {}
        self._suggested_names: dict[int, str] = {}
        self._fourier_terms: dict[int, tuple[FourierBase, Any]] = {}

    def binding(self, equation: Equation) -> Binding:
        """Return the effective metadata for an equation without building it."""
        key = id(equation)
        if key not in self._bindings:
            dims = equation.dims
            if dims is None and equation.observed in self.ds:
                dims = tuple(self.ds[equation.observed].dims)
            if dims is None:
                dims = equation.likelihood.dims
            if dims is None:
                dims = self.default_dims
            self._bindings[key] = Binding(
                name=equation.name
                or equation.observed
                or self._suggested_names.get(key, "equation"),
                observed=equation.observed,
                dims=_dimensions(dims),
            )
        return self._bindings[key]

    def register_equation(self, equation: Equation) -> Binding:
        """Record ``equation`` in this build, claim its name and dims, and return its binding."""
        binding = self.binding(equation)
        self.equations[id(equation)] = equation
        self.equation_names[id(equation)] = binding.name
        self._claim_name(binding.name, equation)
        self._ensure_dims(binding.dims)
        return binding

    def _claim_name(self, name: str, owner: Any) -> None:
        _name(name, "Model variable name")
        previous = self._names.get(name)
        if previous is not None and previous is not owner:
            raise ValueError(
                f"Model variable name {name!r} is owned by two different graph nodes."
            )
        if previous is None and name in self.model.named_vars:
            if name in self.data_variables:
                raise _data_name_conflict(name)
            raise ValueError(
                f"Model variable name {name!r} already exists in the model."
            )
        self._names[name] = owner

    def _add_model_coords(self, coords: Mapping[str, Any]) -> None:
        for dim, labels in coords.items():
            existing = self.model.coords.get(dim)
            if existing is None:
                self.model.add_coord(dim, values=labels)
            elif not pd.Index(existing, tupleize_cols=False).equals(
                pd.Index(labels, tupleize_cols=False)
            ):
                raise ValueError(
                    f"Coordinate labels for dimension {dim!r} do not match the model."
                )

    def _ensure_dims(self, dims: Sequence[str]) -> None:
        self._add_model_coords(
            {dim: self.ds.coords[dim].values for dim in dims if dim in self.ds.coords}
        )
        missing = set(dims).difference(self.model.coords)
        if missing:
            raise ValueError(f"Missing coordinates for dimensions {sorted(missing)}.")

    @staticmethod
    def _finite(value: xr.DataArray, name: str) -> None:
        try:
            finite = np.isfinite(value.values).all()
        except TypeError as error:
            raise ValueError(
                f"Data variable {name!r} must contain finite numeric values."
            ) from error
        if not finite:
            raise ValueError(
                f"Data variable {name!r} contains missing or nonfinite observations."
            )

    @staticmethod
    def _canonical_input(
        value: xr.DataArray, name: str, *, copy: bool = False
    ) -> xr.DataArray:
        """Validate raw input precision and return finite canonical ``float64`` values."""
        if value.dtype.kind not in "biuf":
            raise ValueError(
                f"Input data variable {name!r} must contain finite real numeric values."
            )
        if value.dtype.kind in "iu" and value.size:
            values = value.values
            if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
                raise ValueError(
                    f"Integer input data variable {name!r} must lie in "
                    "[-2**53, 2**53] for exact float64 conversion."
                )
        value = value.astype("float64", copy=copy)
        BuildContext._finite(value, name)
        return value

    def _input_array(self, var_name: str) -> xr.DataArray:
        """Return a finite, exact-integer-safe floating view without changing raw data."""
        if var_name not in self._input_arrays:
            if var_name not in self.ds:
                raise ValueError(f"Required data variable {var_name!r} is missing.")
            self._input_arrays[var_name] = self._canonical_input(
                self.ds[var_name], var_name
            )
        return self._input_arrays[var_name]

    def _registration_dataset(self, term: Any) -> xr.Dataset:
        """Float active declared inputs without reopening cached fitted dependencies."""
        key = id(term)
        if key not in self._registration_datasets:
            names = set(self._input_arrays)

            def cached(node: Any) -> bool:
                return self._conditioned(node) or id(node) in self.variables

            for node in _walk(term, stop=cached):
                if cached(node):
                    continue
                if isinstance(node, Data):
                    names.add(node.var_name)
                elif isinstance(node, ModelTerm):
                    names.update(node.data_vars)
            self._registration_datasets[key] = (
                self.ds.assign(
                    {name: self._input_array(name) for name in sorted(names)}
                )
                if names
                else self.ds
            )
        return self._registration_datasets[key]

    def data(self, var_name: str) -> Any:
        """Register and return an unscaled, finite, mutable ``float64`` input named ``var_name``.

        A shared term that already registered the same dataset variable (``Dot``) shares its container.
        """
        if var_name in self.data_variables:
            return self.model[var_name]
        array = self._input_array(var_name)
        self._ensure_dims(array.dims)
        if var_name in self._names:
            raise _data_name_conflict(var_name)
        if var_name in self.model.named_vars:
            variable = self.model[var_name]
            if self._registered_inputs.get(variable) != var_name:
                raise _data_name_conflict(var_name)
        else:
            variable = pmd.Data(var_name, array)
            self._registered_inputs[variable] = var_name
        self.data_variables.add(var_name)
        return variable

    def _history_for(self, binding: Binding) -> int:
        """Return the measured prefix needed by downstream consumers of this equation."""
        return (
            self.history_length if self.prediction and Dim.DATE in binding.dims else 0
        )

    def _observation_array(self, binding: Binding) -> xr.DataArray:
        if binding.observed not in self.ds:
            raise ValueError(
                f"Required observations {binding.observed!r} for equation {binding.name!r} are missing."
            )
        array = self.ds[binding.observed]
        if set(array.dims) != set(binding.dims):
            raise ValueError(
                f"Observation dimensions for {binding.name!r} must be {binding.dims}."
            )
        return array.transpose(*binding.dims)

    def _observations(self, binding: Binding) -> Any:
        """Freeze raw observations separately from floating mutable inputs."""
        observed = binding.observed
        if observed is None:
            raise ValueError("Cannot read observations for a latent equation.")
        array = self._observation_array(binding)
        self._finite(array, observed)
        return pmd.as_xtensor(array.copy(deep=True))

    def _recipe(self, value: Any) -> Any:
        """Copy a recipe, matching labeled ``DataArray`` parameters of ``Prior`` to the data.

        Parameters labeled along a dataset dimension are reordered to the dataset's
        labels, so their meaning never depends on position. Unlabeled arrays and
        other distribution factories keep their own conventions.
        """
        return self._aligned(_copy_recipe_value(value))

    def _select_constant_dates(self, value: xr.DataArray) -> xr.DataArray:
        """Select only covered constant dates, preserving the dataset's labeled order."""
        if Dim.DATE not in self.ds.dims:
            raise ValueError(
                "Date-indexed deterministic constants require labeled scenario dates."
            )
        if Dim.DATE not in value.coords or value.coords[Dim.DATE].dims != (Dim.DATE,):
            raise ValueError(
                "Date-indexed deterministic constants require labeled scenario and constant dates."
            )
        labels = _dates(self.ds.get_index(Dim.DATE)).as_unit("us")
        given = _dates(value.get_index(Dim.DATE)).as_unit("us")
        if not given.is_unique or not labels.isin(given).all():
            raise ValueError(
                "A deterministic constant does not cover the requested 'date' labels."
            )
        return value.assign_coords(date=given).sel(date=labels)

    def _aligned(self, value: Any) -> Any:
        if type(value) is Prior:
            value.parameters.update(
                {
                    name: self._constant(item)
                    if isinstance(item, xr.DataArray)
                    else self._aligned(item)
                    for name, item in value.parameters.items()
                }
            )
            return value
        if isinstance(value, xr.DataArray):
            if self._allow_constant_date_subset and Dim.DATE in value.dims:
                value = self._select_constant_dates(value)
            dims = [
                dim for dim in value.dims if dim in value.coords and dim in self.ds.dims
            ]
            return _align_labels(value, self.ds, dims=dims) if dims else value
        if isinstance(value, dict):
            return {key: self._aligned(item) for key, item in value.items()}
        return value

    def _constant(self, value: xr.DataArray) -> Variable:
        """Freeze a labeled array and retain the provenance of its exact graph leaf."""
        array = self._aligned(value).copy(deep=True)
        self._add_model_coords(self._coords(array))
        variable = pmd.as_xtensor(array)
        self._labeled_constants[variable] = array
        return variable

    def _fourier_term(self, fourier: FourierBase) -> Any:
        """Return the one graph node that evaluates ``fourier`` on the data dates."""
        key = id(fourier)
        if key not in self._fourier_terms:
            from pymc_marketing.terms import _media

            self._fourier_terms[key] = (fourier, _media.FourierTerm(fourier))
        return self._fourier_terms[key][1]

    def _bound_value(self, value: Any) -> Any:
        if isinstance(value, FourierBase):
            value = self._fourier_term(value)
        if isinstance(value, (ModelTerm, Sum, Product, xr.DataArray)):
            key = id(value)
            if key not in self._references:
                self._references[key] = _Reference(self, value)
            return self._references[key]
        if isinstance(value, VariableFactory):
            return self._recipe(value)
        if isinstance(value, dict):
            return {key: self._bound_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._bound_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._bound_value(item) for item in value)
        return value

    def _clone(self, term: Any) -> Any:
        key = id(term)
        if key not in self._clones:
            clone = copy(term)
            self._clones[key] = clone
            for name, value in _attributes(term).items():
                object.__setattr__(clone, name, self._bound_value(value))
        return self._clones[key]

    def _start_phase(self, phase: str, term: Any) -> bool:
        key = (phase, id(term))
        if key in self._phase_active:
            raise ValueError("Cycle detected in model-term lifecycle dependencies.")
        if key in self._phase_done:
            return False
        self._phase_active.add(key)
        return True

    def _coords(self, term: Any) -> dict[str, Any]:
        if isinstance(term, xr.DataArray):
            value = self._aligned(term)
            return {
                dim: value.coords[dim].values
                for dim in value.dims
                if dim in value.coords and value.coords[dim].dims == (dim,)
            }
        if isinstance(term, GraphTerm):
            return {}
        key = id(term)
        if key in self.variables:
            # A cached graph supplies its dimensions without rebuilding its parameter recipes.
            return {
                dim: self.ds.coords[dim].values
                if dim in self.ds.coords
                else self.model.coords[dim]
                for dim in getattr(self.variables[key], "dims", ())
                if dim in self.ds.coords or self.model.coords.get(dim) is not None
            }
        if self._start_phase("coords", term):
            try:
                self._coordinate_cache[key] = get_coords(
                    self._clone(term), self._registration_dataset(term)
                )
            finally:
                self._phase_active.remove(("coords", key))
            self._phase_done.add(("coords", key))
        return self._coordinate_cache[key]

    def _add_coords(self, term: Any) -> None:
        if (
            isinstance(term, GraphTerm)
            or not isinstance(term, ModelTerm)
            or id(term) in self.variables
        ):
            return
        if self._start_phase("add_coords", term):
            try:
                self._clone(term).add_coords(self._registration_dataset(term))
            finally:
                self._phase_active.remove(("add_coords", id(term)))
            self._phase_done.add(("add_coords", id(term)))

    def _register(self, term: Any) -> None:
        if isinstance(term, GraphTerm) or id(term) in self.variables:
            return
        if self._start_phase("register", term):
            # Prediction can replay a registration outside build(), before
            # any expression uses it. Its graph children still belong here.
            token = (
                _ACTIVE_CONTEXT.set(self) if _ACTIVE_CONTEXT.get() is not self else None
            )
            try:
                if isinstance(term, Dot):
                    if term.var_name not in self.ds:
                        raise ValueError(
                            f"Required data variable {term.var_name!r} is missing."
                        )
                    self._finite(self.ds[term.var_name], term.var_name)
                    if term.var_name in self._names or (
                        term.var_name in self.model.named_vars
                        and term.var_name not in self._shared_data_aliases
                        and term.var_name not in self.data_variables
                    ):
                        raise ValueError(
                            f"Data variable name {term.var_name!r} is already owned by another model variable."
                        )
                self._add_model_coords(self._coords(term))
                before = set(self.model.data_vars)
                if isinstance(term, ModelTerm):
                    self._add_coords(term)
                    self._clone(term).register_data(self._registration_dataset(term))
                else:
                    register_data(
                        self._clone(term), ds=self._registration_dataset(term)
                    )
                if isinstance(term, ModelTerm):
                    declared = set(term.data_vars)
                    added = set(self.model.data_vars).difference(
                        before, self._registered_inputs
                    )
                    unbound = []
                    bound: set[str] = set()
                    # One declared column can back several containers. Its
                    # provenance alone does not prove a raw, unmodified alias.
                    sole = next(iter(declared)) if len(declared) == 1 else None
                    for variable in added:
                        raw = sole or variable.name
                        if raw is not None and raw in declared:
                            self._registered_inputs[variable] = raw
                            bound.add(raw)
                        else:
                            unbound.append(variable)
                    remaining = declared.difference(bound)
                    if len(remaining) == len(unbound) == 1:
                        # The lifecycle declaration uniquely owns its new container,
                        # even when the registered name differs from the raw column.
                        self._registered_inputs[unbound[0]] = next(iter(remaining))
                if isinstance(term, Dot):
                    self._shared_data_aliases.add(term.var_name)
            finally:
                if token is not None:
                    _ACTIVE_CONTEXT.reset(token)
                self._phase_active.remove(("register", id(term)))
            self._phase_done.add(("register", id(term)))

    def _conditioned(self, value: Any) -> bool:
        if not self.prediction or not isinstance(value, Equation):
            return False
        binding = self._bindings.get(id(value))
        name = binding.name if binding is not None else value.name or value.observed
        return name in self.condition_on

    def build(self, expression: Any, name: str = "param") -> Any:
        """Build an expression once by identity while activating recursive shared terms."""
        if pm.modelcontext(None) is not self.model:
            raise RuntimeError(
                "BuildContext must be used in the model where it was created."
            )
        if isinstance(expression, Variable):
            return expression
        if isinstance(expression, np.generic):
            expression = expression.item()
        if isinstance(expression, FourierBase):
            expression = self._fourier_term(expression)
        if isinstance(expression, xr.DataArray):
            return self._constant(expression)
        if not isinstance(expression, (ModelTerm, Sum, Product)):
            recipe = (
                self._recipe(expression)
                if isinstance(expression, VariableFactory)
                else self._aligned(expression)
            )
            if isinstance(recipe, VariableFactory):
                self._claim_name(name, object())
            token = _ACTIVE_CONTEXT.set(self)
            try:
                return build_param(recipe, name=name)
            finally:
                _ACTIVE_CONTEXT.reset(token)
        key = id(expression)
        if key in self._building:
            raise ValueError("Cycle detected in equation dependencies.")
        if key in self.variables:
            return self.variables[key]
        self._suggested_names.setdefault(key, name)
        if not self._building:
            for _ in _walk(expression, stop=self._conditioned):
                pass
        self._building.add(key)
        token = _ACTIVE_CONTEXT.set(self)
        try:
            if isinstance(expression, GraphTerm):
                value = expression._build(self)
            else:
                if isinstance(expression, (Parameter, Dot, Named)):
                    variable_name = expression.name
                    if variable_name is None:
                        raise ValueError("Parameters and coefficients must have names.")
                    self._claim_name(variable_name, expression)
                if isinstance(expression, Dot):
                    if expression.var_name not in self.ds:
                        raise ValueError(
                            f"Required data variable {expression.var_name!r} is missing."
                        )
                    self._finite(self.ds[expression.var_name], expression.var_name)
                self._register(expression)
                value = build_param(self._clone(expression), name=name)
            self.variables[key] = value
            return value
        finally:
            _ACTIVE_CONTEXT.reset(token)
            self._building.remove(key)


def specification_key(
    *objects: Any, derived_fields: Mapping[type, set[str]] | None = None
) -> Any:
    """Fingerprint semantic configuration and symbolic sharing topology.

    Parameters
    ----------
    *objects : object
        Equation graphs and their configuration objects.
    derived_fields : mapping, optional
        Validated memoized values on private copies, by type. The underlying settings remain part of the key.

    Returns
    -------
    tuple
        Comparable structural representation suitable for detecting deep specification mutations.

    Notes
    -----
    Includes Prior core dimensions and semantic callable identity (for example ``Transform.func``).
    Graph terms can override ``_specification_state`` to omit callbacks, model references, and build-time caches.
    """
    seen: dict[int, int] = {}
    retained: list[Any] = []

    def declared(value: Any, state: Any) -> Any:
        if (
            derived_fields
            and isinstance(state, dict)
            and (memoized := derived_fields.get(type(value)))
        ):
            return {name: item for name, item in state.items() if name not in memoized}
        return state

    def column(value: pd.Index | pd.Series) -> Any:
        if isinstance(value.dtype, pd.CategoricalDtype):
            return (
                "category",
                value.dtype.ordered,
                freeze(value.dtype.categories),
                freeze(value.array.codes),
            )
        if isinstance(value.dtype, pd.api.extensions.ExtensionDtype):
            # Keep the validity mask separate from the values. NumPy conversion
            # alone can conflate a valid NaN with NA, or round an integer.
            if pd.api.types.is_integer_dtype(value.dtype):
                data = value.to_numpy(dtype=object)
            else:
                data = value.to_numpy(copy=False)
            return repr(value.dtype), freeze(data), freeze(value.array.isna())
        return str(value.dtype), freeze(value.to_numpy(copy=False))

    def freeze(value: Any) -> Any:
        if value is None or isinstance(value, (str, bytes, bool, int, float, complex)):
            return (type(value).__qualname__, value)
        if isinstance(value, np.generic):
            return (str(value.dtype), value.tobytes())
        if isinstance(
            value, (FunctionType, BuiltinFunctionType, MethodType, type, np.ufunc)
        ):
            return ("callable", id(value))
        if isinstance(value, Variable):
            return ("tensor", id(value))
        key = id(value)
        if key in seen:
            return ("reference", seen[key])
        seen[key] = len(seen)
        # Hooks and xarray accessors may create temporary containers; retain them so ids cannot be recycled.
        retained.append(value)
        kind = (type(value).__module__, type(value).__qualname__)
        if isinstance(value, partial):
            return (
                kind,
                freeze(value.func),
                freeze(value.args),
                freeze(value.keywords),
            )
        if isinstance(value, Prior):
            return (
                kind,
                freeze(value.distribution),
                freeze(value.dims),
                freeze(value.core_dims),
                value.centered,
                freeze(value.transform),
                freeze(value.parameters),
            )
        if isinstance(value, GraphTerm):
            return (kind, freeze(declared(value, value._specification_state())))
        # Lookup and copying change pandas' private managers and index caches,
        # not the labeled values that configure a term.
        if isinstance(value, pd.RangeIndex):
            return (kind, value.name, value.start, value.stop, value.step)
        if isinstance(value, pd.MultiIndex):
            return (
                kind,
                tuple(value.names),
                getattr(value, "sortorder", None),
                tuple(freeze(level) for level in value.levels),
                tuple(freeze(code) for code in value.codes),
            )
        if isinstance(value, pd.Index):
            return (kind, value.name, getattr(value, "freq", None), column(value))
        if isinstance(value, pd.Series):
            return (
                kind,
                value.name,
                freeze(value.index),
                column(value),
                value.flags.allows_duplicate_labels,
                freeze(value.attrs),
            )
        if isinstance(value, pd.DataFrame):
            return (
                kind,
                freeze(value.index),
                freeze(value.columns),
                tuple(column(series) for _, series in value.items()),
                value.flags.allows_duplicate_labels,
                freeze(value.attrs),
            )
        if isinstance(value, xr.Dataset):
            return (kind, freeze(dict(value.data_vars)), freeze(dict(value.coords)))
        if isinstance(value, xr.DataArray):
            indexes = value.xindexes
            coords = []
            for name, coord in value.coords.items():
                index = indexes.get(name)
                # The label values alone lose category definitions, order and frequency.
                labels = (
                    index.to_pandas_index()
                    if isinstance(index, PandasIndex)
                    else coord.values
                )
                coords.append((name, coord.dims, freeze(labels)))
            return (kind, value.dims, freeze(value.values), tuple(coords))
        if isinstance(value, np.ndarray):
            payload = (
                freeze(value.tolist()) if value.dtype.hasobject else value.tobytes()
            )
            return (kind, value.shape, str(value.dtype), payload)
        if isinstance(value, Mapping):
            return (
                kind,
                tuple((freeze(key), freeze(item)) for key, item in value.items()),
            )
        if isinstance(value, (tuple, list)):
            return (kind, tuple(freeze(item) for item in value))
        if isinstance(value, (set, frozenset)):
            return (kind, tuple(sorted((freeze(item) for item in value), key=repr)))
        state = declared(value, _attributes(value))
        if state:
            return (
                kind,
                freeze(
                    {
                        key: item
                        for key, item in state.items()
                        if key not in {"on_change", "dim_handler"}
                    }
                ),
            )
        if callable(value):
            return (kind, id(value))
        return (kind, repr(value))

    return tuple(freeze(value) for value in objects)
