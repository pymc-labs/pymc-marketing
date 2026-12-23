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
"""Equations as a JSON table of nodes in which each shared term appears once.

Every term (``ModelTerm``, ``Sum``, ``Product``, graph terms, and Fourier seasonality
components) becomes one node ``{"__type__": ..., "fields": ...}``; a field holding
another term stores ``{"$ref": node_id}``, so a term shared by several equations
stays one object after loading. Configuration values are stored inline: ``Prior``
recipes keep the labels of their ``DataArray`` parameters, transformations store
their priors the same way, and other registered objects use their own ``to_dict``.

Node classes are resolved only through ``pymc_marketing.serialization``: a class must
be registered to be saved or loaded. Dataclass terms are rebuilt from their init
fields; other terms from their public attributes, passed back as keyword arguments.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from functools import partial
from types import MethodType
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from pymc_extras.prior import Prior, VariableFactory

from pymc_marketing.experimental.terms._frozen_transform import FrozenTransform
from pymc_marketing.experimental.terms._latent import LatentState, LatentStateSpace
from pymc_marketing.mmm.components.base import Transformation
from pymc_marketing.mmm.fourier import FourierBase
from pymc_marketing.names import Key
from pymc_marketing.names.mmm import SCMKey
from pymc_marketing.serialization import (
    DeferredFactory,
    SerializationError,
    serialization,
)
from pymc_marketing.terms import (
    ModelTerm,
    Product,
    Sum,
    _deserialize_child,
    _func_name,
    _resolve_func,
    _serialize_child,
)
from pymc_marketing.terms._graph import (
    Data,
    Equation,
    GraphTerm,
    _attributes,
    specification_key,
    walk,
)
from pymc_marketing.terms._media import MediaTransform

FORMAT = "pymc_marketing.experimental.SCM/1"


def _standalone(*_: Any) -> Any:
    raise SerializationError(
        "Experimental graph terms are saved only as part of a model; use SCM.save."
    )


# String keys make the saved ``__type__`` stable against module moves; the
# derived keys would point at private module paths.
for _key, _term in (
    ("pymc_marketing.terms.Data", Data),
    ("pymc_marketing.terms.Equation", Equation),
    ("pymc_marketing.terms.MediaTransform", MediaTransform),
    ("pymc_marketing.experimental.terms.LatentStateSpace", LatentStateSpace),
    ("pymc_marketing.experimental.terms.LatentState", LatentState),
):
    serialization.register(
        _key, _term, serializer=_standalone, deserializer=_standalone
    )

_STATESPACE_MODULE = "pymc_extras.statespace"


def _statespace_class(name: str) -> type:
    """Resolve a saved statespace model class, only from ``pymc_extras.statespace``."""
    import pymc_extras.statespace as statespace
    from pymc_extras.statespace.core import PyMCStateSpace

    cls = getattr(statespace, name, None)
    if not (isinstance(cls, type) and issubclass(cls, PyMCStateSpace)):
        raise SerializationError(
            f"{name!r} is not a model class of {_STATESPACE_MODULE}."
        )
    return cls


def _node_fields(term: Any) -> dict[str, Any]:
    if isinstance(term, FourierBase):
        return {**term.model_dump(mode="json"), "prior": term.prior}
    if is_dataclass(term) and not isinstance(term, GraphTerm):
        return {
            field.name: getattr(term, field.name)
            for field in fields(term)
            if field.init
        }
    return {key: value for key, value in vars(term).items() if not key.startswith("_")}


def _encode_labels(index: pd.Index) -> dict[str, Any]:
    if isinstance(index, pd.DatetimeIndex):
        labels: dict[str, Any] = {
            "datetime": True,
            "values": [label.isoformat() for label in index],
        }
        if index.freq is not None:
            if pd.tseries.frequencies.to_offset(index.freqstr) != index.freq:
                raise SerializationError(
                    "Cannot encode a custom datetime frequency without losing its settings."
                )
            labels[SCMKey.FREQUENCY] = index.freqstr
        return labels
    return {"datetime": False, "values": index.tolist()}


def _encode_array(array: xr.DataArray) -> dict[str, Any]:
    return {
        "values": array.values.tolist(),
        "dtype": str(array.dtype),
        "dims": list(array.dims),
        "coords": {
            dim: _encode_labels(array.get_index(dim))
            for dim in array.dims
            if dim in array.coords
        },
    }


def _decode_array(data: Mapping[str, Any]) -> xr.DataArray:
    coords = {
        dim: pd.DatetimeIndex(labels["values"], freq=labels.get(SCMKey.FREQUENCY))
        if labels["datetime"]
        else labels["values"]
        for dim, labels in data["coords"].items()
    }
    return xr.DataArray(
        np.asarray(data["values"], dtype=data["dtype"]),
        dims=data["dims"],
        coords=coords,
    )


class _Writer:
    def __init__(self) -> None:
        self.ids: dict[int, str] = {}
        self.nodes: dict[str, dict[str, Any]] = {}

    def node(self, term: Any) -> dict[str, str]:
        key = id(term)
        if key not in self.ids:
            if not serialization.is_registered(term):
                raise SerializationError(
                    f"Cannot save term {type(term).__name__}; register its class with "
                    "@serialization.register."
                )
            identifier = f"n{len(self.ids)}"
            self.ids[key] = identifier
            encoded = {}
            for name, value in _node_fields(term).items():
                try:
                    encoded[name] = self.value(value)
                except SerializationError as error:
                    raise SerializationError(
                        f"Cannot save {type(term).__name__}.{name}: {error}"
                    ) from error
            self.nodes[identifier] = {
                Key.TYPE: serialization.key_for(term.__class__),
                "fields": encoded,
            }
        return {"$ref": self.ids[key]}

    def value(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (ModelTerm, Sum, Product, FourierBase)):
            return self.node(value)
        if type(value) is Prior:
            return {
                "$prior": {
                    "distribution": value.distribution,
                    "parameters": {
                        name: self.value(item)
                        for name, item in value.parameters.items()
                    },
                    "dims": self.value(value.dims),
                    "core_dims": self.value(value.core_dims),
                    "centered": value.centered,
                    "transform": value.transform,
                }
            }
        if isinstance(value, xr.DataArray):
            return {"$array": _encode_array(value)}
        if isinstance(value, np.ndarray):
            return {"$ndarray": {"values": value.tolist(), "dtype": str(value.dtype)}}
        if isinstance(value, Transformation):
            if not serialization.is_registered(value):
                raise SerializationError(
                    f"Register {type(value).__name__} with @serialization.register."
                )
            data = serialization.serialize(value)
            data["priors"] = {
                name: self.value(item) for name, item in value.function_priors.items()
            }
            return {"$transformation": data}
        if isinstance(value, (VariableFactory, DeferredFactory)):
            return {"$value": _serialize_child(value)}
        if isinstance(value, tuple):
            return {"$tuple": [self.value(item) for item in value]}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, Mapping):
            if not all(isinstance(key, str) for key in value):
                raise SerializationError("Saved mappings need string keys.")
            mapping = {}
            for key, item in value.items():
                try:
                    mapping[key] = self.value(item)
                except SerializationError as error:
                    raise SerializationError(
                        f"Cannot save field {key!r}: {error}"
                    ) from error
            return {"$map": mapping}
        if isinstance(value, type) and value.__module__.startswith(_STATESPACE_MODULE):
            if _statespace_class(value.__name__) is not value:
                raise SerializationError(
                    f"Save statespace models exported by {_STATESPACE_MODULE}; got {value!r}."
                )
            return {"$statespace": value.__name__}
        if isinstance(value, FrozenTransform):
            return {"$func": value.registered_name()}
        if callable(value) and not isinstance(value, type):
            return {"$func": _func_name(value)}
        raise SerializationError(f"Cannot save a value of type {type(value).__name__}.")


class _Reader:
    def __init__(self, nodes: Mapping[str, Any]) -> None:
        self.nodes = nodes
        self.built: dict[str, Any] = {}
        self.active: set[str] = set()

    def node(self, identifier: str) -> Any:
        if identifier in self.built:
            return self.built[identifier]
        if identifier in self.active:
            raise SerializationError("The saved model contains a dependency cycle.")
        if identifier not in self.nodes:
            raise SerializationError(f"The saved model has no node {identifier!r}.")
        entry = self.nodes[identifier]
        cls = serialization.lookup(entry[Key.TYPE])
        if not issubclass(cls, (ModelTerm, Sum, Product, FourierBase)):
            raise SerializationError(f"{entry[Key.TYPE]!r} is not a model term.")
        self.active.add(identifier)
        try:
            term = cls(
                **{name: self.value(item) for name, item in entry["fields"].items()}
            )
        finally:
            self.active.remove(identifier)
        self.built[identifier] = term
        return term

    def value(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if not isinstance(value, dict):
            return value
        if len(value) != 1:
            raise SerializationError(f"Unrecognized saved value {value!r}.")
        ((tag, payload),) = value.items()
        if tag == "$ref":
            return self.node(payload)
        if tag == "$prior":
            return Prior(
                payload["distribution"],
                dims=self.value(payload["dims"]),
                core_dims=self.value(payload["core_dims"]),
                centered=payload["centered"],
                transform=payload["transform"],
                **{
                    name: self.value(item)
                    for name, item in payload["parameters"].items()
                },
            )
        if tag == "$array":
            return _decode_array(payload)
        if tag == "$ndarray":
            return np.asarray(payload["values"], dtype=payload["dtype"])
        if tag == "$transformation":
            priors = {
                name: self.value(item) for name, item in payload["priors"].items()
            }
            cls = serialization.lookup(payload[Key.TYPE])
            return cls.from_dict({**payload, "priors": priors})  # type: ignore[attr-defined]
        if tag == "$value":
            return _deserialize_child(payload)
        if tag == "$tuple":
            return tuple(self.value(item) for item in payload)
        if tag == "$map":
            return {key: self.value(item) for key, item in payload.items()}
        if tag == "$func":
            return _resolve_func(payload)
        if tag == "$statespace":
            return _statespace_class(payload)
        raise SerializationError(f"Unrecognized saved value tag {tag!r}.")


def spec_to_dict(roots: Sequence[Equation]) -> dict[str, Any]:
    """Serialize equations to a JSON-safe node table, sharing terms by identity.

    Parameters
    ----------
    roots : sequence of Equation
        Observed equations of one model, in declaration order.

    Returns
    -------
    dict
        ``{"format", "roots", "nodes"}``, JSON-serializable.

    Raises
    ------
    SerializationError
        If a term or value cannot be saved, for example a ``Transform`` of a lambda.
    """
    writer = _Writer()
    return {
        "format": FORMAT,
        "roots": [writer.node(root)["$ref"] for root in roots],
        "nodes": writer.nodes,
    }


def is_scm_spec(value: object) -> bool:
    """Recognize the supported recipe marker without constructing any model objects."""
    return isinstance(value, Mapping) and value.get("format") == FORMAT


def spec_from_dict(data: Mapping[str, Any]) -> tuple[Equation, ...]:
    """Rebuild equations from a node table written by ``spec_to_dict``.

    Parameters
    ----------
    data : mapping
        Saved node table.

    Returns
    -------
    tuple of Equation
        Root equations; terms referenced from several places are one object.

    Raises
    ------
    SerializationError
        If the format is unknown or a node is invalid.
    """
    if not is_scm_spec(data):
        raise SerializationError(
            f"Unsupported saved model format {data.get('format')!r}; expected {FORMAT!r}."
        )
    reader = _Reader(data["nodes"])
    roots = tuple(reader.node(identifier) for identifier in data["roots"])
    if not all(isinstance(root, Equation) for root in roots):
        raise SerializationError("Saved model roots must be equations.")
    return roots


def _omitted_state(term: Any) -> dict[str, Any]:
    """Collect state the constructor must reproduce without explicit recipe fields."""
    state = _attributes(term)
    if isinstance(term, LatentStateSpace):
        # The Kalman system is regenerated by its registered class and model_kwargs.
        state.pop("_statespace", None)
    for name in _node_fields(term):
        state.pop(name, None)

    # Compare reconstructed values, not the identity of transient wrappers,
    # the receiver instance itself or the dtype of a JSON scalar.
    def normalize(value: Any) -> Any:
        if isinstance(value, MethodType):
            owner = value.__self__
            return (value.__func__, type(term) if owner is term else owner)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, partial):
            return (
                partial,
                normalize(value.func),
                normalize(value.args),
                normalize(value.keywords),
            )
        if isinstance(value, (tuple, list)):
            return (type(value), tuple(map(normalize, value)))
        if isinstance(value, dict):
            return (
                dict,
                tuple((normalize(key), normalize(item)) for key, item in value.items()),
            )
        return value

    return {key: normalize(value) for key, value in state.items()}


def checked_spec(roots: Sequence[Equation]) -> dict[str, Any]:
    """Exercise the actual JSON codec, including shared identities and term reconstruction."""
    try:
        # Use the store's JSON conventions on both sides: tuples become lists and
        # unbounded priors may explicitly represent an infinite endpoint.
        encoded = json.loads(json.dumps(spec_to_dict(roots)))
        rebuilt = spec_from_dict(encoded)
        if json.loads(json.dumps(spec_to_dict(rebuilt))) != encoded:
            raise SerializationError(
                "The reconstructed SCM has a different equation recipe or sharing topology."
            )
        for original, restored in zip(walk(roots), walk(rebuilt), strict=True):
            state = _omitted_state(original)
            if specification_key(state) != specification_key(_omitted_state(restored)):
                raise SerializationError(
                    f"Cannot restore {type(original).__name__} state {sorted(state)} from its constructor fields."
                )
    except (TypeError, ValueError, KeyError) as error:
        raise SerializationError(
            f"Cannot round-trip the SCM equation recipe: {error}"
        ) from error
    return encoded
