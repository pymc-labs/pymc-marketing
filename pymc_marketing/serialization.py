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
"""Unified serialization infrastructure for pymc-marketing.

This module provides the ``TypeRegistry``, ``Serializable`` protocol,
``SerializableBaseModel``, ``DeferredFactory``, and ``DeserializationContext``
that replace the scattered serialization patterns across MMM components.

Every serializable object produces a JSON-safe dict with a ``__type__`` key
(the key its class is registered under, by default the fully-qualified class
path). The ``TypeRegistry`` dispatches deserialization from that key alone.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import BaseModel, Field

from pymc_marketing.names import Key


class SerializationError(Exception):
    """Raised when serialization or deserialization fails."""


@runtime_checkable
class Serializable(Protocol):
    """Structural protocol for serializable objects."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this object to a JSON-safe dictionary."""
        ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Reconstruct an instance from a dictionary."""
        ...


@dataclass
class DeserializationContext:
    """Runtime state passed to custom deserializers.

    Attributes
    ----------
    idata : xr.DataTree or None
        The DataTree object being loaded from, used by deserializers
        that need to read supplementary data groups (e.g., EventAdditiveEffect
        reads df_events from a named idata group).
    """

    idata: Any = None


def _import_from_dotted_path(path: str) -> Any:
    """Import an object from a fully-qualified dotted path."""
    module_path, _, attr_name = path.rpartition(".")
    if not module_path:
        raise ImportError(f"Cannot import from path: {path!r}")
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def _class_path(cls: type) -> str:
    """Return the fully-qualified path of ``cls``, its default registry key."""
    return f"{cls.__module__}.{cls.__qualname__}"


class DeferredFactory(BaseModel):
    """Serializable recipe for creating objects with non-serializable state.

    Instead of storing a live object (e.g., a Prior with PyTensor tensor
    parameters), store the factory function path and its scalar arguments.
    Call ``resolve()`` at build_model() time to create the actual object.
    """

    factory: str = Field(
        ..., description="Fully-qualified dotted path to the factory function"
    )
    kwargs: dict[str, Any] = Field(
        default_factory=dict, description="Scalar keyword arguments for the factory"
    )

    def resolve(self) -> Any:
        """Import the factory function and call it with kwargs."""
        fn = _import_from_dotted_path(self.factory)
        return fn(**self.kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the deferred factory to a dict."""
        return {
            Key.DEFERRED: True,
            "factory": self.factory,
            "kwargs": self.kwargs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeferredFactory:
        """Reconstruct a DeferredFactory from a dict."""
        return cls(factory=data["factory"], kwargs=data.get("kwargs", {}))


@dataclass
class _RegistryEntry:
    cls: type
    serializer: Any = None
    deserializer: Any = None


class TypeRegistry:
    """Centralized registry for serializable types.

    Replaces scattered ``register_deserialization`` calls, ``RegistrationMeta``
    metaclasses, ``singledispatch`` handlers, and lookup dicts.

    Usage::

        # As a bare decorator (type_key auto-derived):
        @serialization.register
        class MyClass:
            def to_dict(self): ...
            @classmethod
            def from_dict(cls, data): ...


        # With explicit type_key + custom deserializer:
        serialization.register("mod.MyClass", MyClass, deserializer=my_deser_fn)
    """

    def __init__(self) -> None:
        self._registry: dict[str, _RegistryEntry] = {}
        # Class -> key written under ``__type__``; see ``key_for``.
        self._keys: dict[type, str] = {}
        # Class -> name of the attribute that holds a shared coupled
        # parent; see ``parent_attr``.
        self._parent_attrs: dict[type, str] = {}

    def register(
        self,
        cls_or_key: type | str | None = None,
        cls: type | None = None,
        *,
        serializer: Any = None,
        deserializer: Any = None,
        parent_attr: str | None = None,
    ):
        """Register a class for serialization/deserialization.

        ``parent_attr`` marks the class as a thin reference to a shared
        coupled parent object (R2D2 splits, ``Splitable.split`` refs,
        user factories): on load, the merge canonicalizes each ref's
        parent by its serialized form so refs that shared one parent at
        save time share one after ``save()`` / ``load()``.
        Subclasses inherit the parent attribute of a registered parent
        class.


        Can be used as a bare decorator, a decorator factory, or a direct call.

        The first key a class is registered under is the key written under
        ``__type__``; keys registered later are only read. A string key thus
        gives a class a key that survives moving its module, and the old module
        path can be added afterwards so that previously saved dicts still load:

        .. code-block:: python

            serialization.register("my_package.MyEffect", MyEffect)
            serialization.register("old_package.old_module.MyEffect", MyEffect)

        ``serializer`` and ``deserializer`` belong to the key they are registered
        under: :meth:`serialize` uses the ``serializer`` of the written key (a
        custom serializer writes ``__type__`` itself; use :meth:`key_for`), and a
        dict is loaded with the ``deserializer`` of its ``__type__``. Registering
        a key for another class makes it load that class, and the previous class
        stops writing it.

        The automatic registration of :class:`SerializableBaseModel` subclasses
        does not count: to add a read-only key to such a class and keep writing
        its class path, call ``serialization.register(MyEffect)`` first.
        Subclasses do not inherit the key of a registered parent class.
        """
        if cls_or_key is None:
            return lambda c: self.register(
                c,
                serializer=serializer,
                deserializer=deserializer,
                parent_attr=parent_attr,
            )

        if isinstance(cls_or_key, type):
            actual_cls = cls_or_key
            type_key = _class_path(actual_cls)
        elif isinstance(cls_or_key, str):
            type_key = cls_or_key
            if cls is None:
                raise TypeError(
                    f"When registering with a string key ({type_key!r}), "
                    "the class must be provided as the second argument."
                )
            actual_cls = cls
        else:
            raise TypeError(
                f"First argument must be a class or string, got {type(cls_or_key)}"
            )

        self._add(
            type_key,
            actual_cls,
            serializer=serializer,
            deserializer=deserializer,
            parent_attr=parent_attr,
        )
        self._keys.setdefault(actual_cls, type_key)
        return actual_cls

    def _add(
        self,
        type_key: str,
        cls: type,
        *,
        serializer: Any = None,
        deserializer: Any = None,
        parent_attr: str | None = None,
    ) -> None:
        """Make ``type_key`` load ``cls`` without choosing the key ``cls`` is written under."""
        if parent_attr is not None:
            self._parent_attrs.setdefault(cls, parent_attr)
        previous = self._registry.get(type_key)
        if (
            previous is not None
            and previous.cls is not cls
            and self._keys.get(previous.cls) == type_key
        ):
            # ``type_key`` now loads ``cls``; the previous class must not keep
            # writing a key that loads another class.
            del self._keys[previous.cls]
        self._registry[type_key] = _RegistryEntry(
            cls=cls, serializer=serializer, deserializer=deserializer
        )

        # Inject __type__ into to_dict() unless a custom serializer handles it,
        # or the class already inherits a wrapped to_dict.
        if serializer is None:
            resolved = getattr(cls, "to_dict", None)
            if resolved is not None and not getattr(resolved, "_type_injected", False):
                original_to_dict = resolved  # resolved through MRO

                def _wrapped_to_dict(
                    instance, _orig=original_to_dict
                ) -> dict[str, Any]:
                    type_key = self.key_for(instance.__class__)
                    return {Key.TYPE: type_key, **_orig(instance)}

                _wrapped_to_dict._type_injected = True  # type: ignore[attr-defined]
                cls.to_dict = _wrapped_to_dict  # type: ignore[attr-defined]

    def key_for(self, cls: type) -> str:
        """Return the key written under ``__type__`` for instances of ``cls``.

        Parameters
        ----------
        cls : type
            Class of the object to serialize.

        Returns
        -------
        str
            The first key ``cls`` was registered under with :meth:`register`,
            unless that key has since been registered for another class;
            otherwise its fully-qualified class path.
        """
        return self._keys.get(cls, _class_path(cls))

    def is_registered(self, obj: Any) -> bool:
        """Check whether an object's type is registered in the registry."""
        return self.key_for(obj.__class__) in self._registry

    def parent_attr(self, cls: type) -> str | None:
        """Return the registered coupled-parent attribute of ``cls``.

        A class registered with ``parent_attr=...`` is a thin reference
        to a shared parent object carried on that attribute (R2D2
        splits, ``Splitable.split`` refs, user factories). Subclasses
        inherit the parent attribute of a registered parent class.

        Returns
        -------
        str or None
            The attribute name, or None when ``cls`` is not a coupled
            ref.
        """
        for klass in cls.__mro__:
            attr = self._parent_attrs.get(klass)
            if attr is not None:
                return attr
        return None

    def serialize(self, obj: Serializable) -> dict[str, Any]:
        """Serialize an object to a JSON-safe dict with ``__type__`` key."""
        type_key = self.key_for(obj.__class__)
        if type_key not in self._registry:
            raise KeyError(
                f"Type {type_key!r} is not registered in the TypeRegistry. "
                f"Use @serialization.register to register it."
            )

        entry = self._registry[type_key]
        if entry.serializer is not None:
            return entry.serializer(obj)
        # The injected ``to_dict`` reads keys from the registry that first
        # wrapped the class, which need not be this one.
        return {**obj.to_dict(), Key.TYPE: type_key}

    def deserialize(
        self,
        data: dict[str, Any],
        context: DeserializationContext | None = None,
    ) -> Any:
        """Deserialize a dict back to an object.

        Two-tier dispatch:
        1. If ``__deferred__`` is True, return an unresolved ``DeferredFactory``.
        2. Otherwise, look up the class by ``__type__`` and call ``cls.from_dict(data)``.
        """
        if not isinstance(data, dict):
            raise SerializationError(
                f"Expected a dict for deserialization, got {type(data).__name__}"
            )

        if data.get(Key.DEFERRED):
            return DeferredFactory.from_dict(data)

        type_key = data.get(Key.TYPE)
        if type_key is None:
            raise SerializationError(
                "Dict is missing '__type__' key. Cannot determine which class "
                "to deserialize to. Ensure the object was serialized with "
                "serialization.serialize() or a to_dict() that includes '__type__'."
            )

        entry = self._entry(type_key)

        if entry.deserializer is not None:
            return entry.deserializer(data, context)

        return entry.cls.from_dict(data)  # type: ignore[attr-defined]

    def lookup(self, type_key: str) -> type:
        """Return the class registered under ``type_key``.

        Parameters
        ----------
        type_key : str
            Key stored under ``__type__``: the fully qualified class path unless
            the class was registered under a custom key.

        Returns
        -------
        type
            The registered class.

        Raises
        ------
        SerializationError
            If no class is registered under ``type_key``.
        """
        return self._entry(type_key).cls

    def _entry(self, type_key: str) -> _RegistryEntry:
        if type_key not in self._registry:
            raise SerializationError(
                f"Unknown type {type_key!r}. The class may not have been "
                f"registered with @serialization.register, or the module defining "
                f"it may not have been imported. "
                f"Registered types: {sorted(self._registry.keys())}"
            )
        return self._registry[type_key]

    def serialize_model_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Serialize a model_config dict to JSON-safe values.

        Parameters
        ----------
        config : dict
            Raw model configuration dictionary with live objects
            (Priors, R2D2 splits, numpy arrays, etc.).

        Returns
        -------
        dict
            JSON-safe dict suitable for ``json.dumps``.
        """
        return {k: self._serialize_config_value(v) for k, v in config.items()}

    def _serialize_config_value(self, value: Any) -> Any:
        """Serialize a single config value."""
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (int, float, str, bool, type(None))):
            return value
        if isinstance(value, (list, tuple)):
            return [self._serialize_config_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self._serialize_config_value(v) for k, v in value.items()}

        from pymc_extras.prior import Prior

        if isinstance(value, Prior):
            # ``Prior.to_dict`` writes every attribute (``dims``, ``centered``,
            # ``transform``, ...) and encodes nested parameters in the format
            # ``Prior.from_dict`` reads back. The model id uses the same encoding.
            # Its output can still hold numpy scalars (for example ``np.int64``
            # or ``np.float32``) that ``json`` cannot encode, so convert them.
            return self._serialize_config_value(value.to_dict())

        if self.is_registered(value):
            return self.serialize(value)

        if hasattr(value, "to_dict"):
            base = value.to_dict()
            if isinstance(base, dict):
                return {k: self._serialize_config_value(v) for k, v in base.items()}
            return base

        return value

    def deserialize_model_config(self, data: dict[str, Any]) -> dict[str, Any]:
        """Deserialize a model_config dict back to live objects.

        Parameters
        ----------
        data : dict
            JSON-parsed model configuration dict, as produced by
            :meth:`serialize_model_config`.

        Returns
        -------
        dict
            Dict with live objects (Priors, R2D2 splits, etc.).
        """
        config = {k: self._deserialize_config_value(v) for k, v in data.items()}
        return _merge_shared_decompositions(config)

    def _deserialize_config_value(self, value: Any) -> Any:
        """Deserialize a single config value."""
        import numpy as np

        if isinstance(value, dict):
            if Key.TYPE in value:
                return self.deserialize(value)

            if isinstance(value.get("dist"), str):
                prior = self._deserialize_prior_spec(value)
                if prior is not None:
                    return prior

            return {k: self._deserialize_config_value(v) for k, v in value.items()}

        if isinstance(value, list):
            result = [self._deserialize_config_value(v) for v in value]
            if result and all(isinstance(v, (int, float)) for v in result):
                return np.array(result)
            return result

        return value

    def _deserialize_prior_spec(self, data: dict[str, Any]) -> Any | None:
        """Deserialize a Prior spec dict."""
        from pymc_extras.deserialize import DeserializableError, deserialize

        try:
            return deserialize(data)
        except DeserializableError as err:
            if err.__cause__ is not None:
                raise
            return None


def _merge_shared_decompositions(config: dict[str, Any]) -> dict[str, Any]:
    """Merge identical coupled parents after deserialization.

    Registry-driven: any registered class that declared
    ``parent_attr=...`` is a thin reference to a shared parent object
    (R2D2 splits, ``Splitable.split`` refs, user factories). JSON has
    no object identity, so each ref deserializes its own copy of the
    parent. This walk canonicalizes each parent by its serialized form
    and reattaches refs to the first copy, restoring the sharing the
    saved model had; without it the loaded model rebuilds independent
    latents and is silently different (issue #3057).

    Note: two parents with identical serialized configs are
    indistinguishable after serialization. Configs that intend two
    separate-but-identical parents must be avoided (or the sharing
    made explicit). This is the same semantic as the original
    R2D2-only merge this walk replaces.
    """
    import json

    parents: dict[str, Any] = {}

    def visit_parent(parent: Any) -> Any:
        # Walk the parent first so nested refs merge before keying,
        # then canonicalize by serialized form. Registered parents use
        # the registry form; plain parents (no registry entry) use
        # their own to_dict.
        walk(parent)
        form = (
            serialization.serialize(parent)
            if serialization.is_registered(parent)
            else parent.to_dict()
        )
        key = json.dumps(form, sort_keys=True, default=str)
        if key not in parents:
            parents[key] = parent
        return parents[key]

    def set_field(obj: Any, name: str, value: Any) -> None:
        if getattr(obj, name) is value:
            return
        try:
            setattr(obj, name, value)
        except dataclasses.FrozenInstanceError:
            # Frozen dataclasses (e.g. term compositions) are updated
            # in place via object.__setattr__ so identity is preserved
            # and `replace()`'s pitfalls are avoided.
            object.__setattr__(obj, name, value)

    def descend(obj: Any, skip: str | None) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            # Term compositions (Sum, Product, Parameter, Dot, Transform)
            # carry coupled refs in their fields; descend so shared
            # parents merge instead of duplicating per field.
            for dc_field in fields(obj):
                if dc_field.name == skip:
                    continue
                current = getattr(obj, dc_field.name)
                new = walk(current)
                set_field(obj, dc_field.name, new)
            return obj
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            walked_items = [walk(v) for v in obj]
            if all(
                item is walked_item
                for item, walked_item in zip(obj, walked_items, strict=True)
            ):
                return obj
            return walked_items
        if hasattr(obj, "parameters"):
            for k, v in obj.parameters.items():
                obj.parameters[k] = walk(v)
            return obj
        return obj

    def walk(obj: Any) -> Any:
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            return obj
        ref_attr = serialization.parent_attr(type(obj))
        if ref_attr is not None:
            parent = getattr(obj, ref_attr, None)
            if parent is not None and not isinstance(parent, (str, bytes, dict, list)):
                set_field(obj, ref_attr, visit_parent(parent))
            return descend(obj, skip=ref_attr)
        return descend(obj, skip=None)

    return walk(config)


serialization = TypeRegistry()


class SerializableBaseModel(BaseModel):
    """Base model that auto-implements Serializable for Pydantic BaseModel subclasses.

    - Provides default ``to_dict()`` / ``from_dict()`` via
      ``model_dump(mode="json")`` / ``model_validate()``.
    - Auto-registers concrete subclasses in the module-level ``serialization``
      via ``__init_subclass__`` (no decorator needed) under their fully-qualified
      class path. That key is read, but it does not pin the ``__type__`` that
      ``to_dict()`` writes: register a stable key with
      ``serialization.register("my_package.MyModel", MyModel)`` so that saved
      dicts still load after the module moves.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-register concrete subclasses in the module-level serialization."""
        super().__init_subclass__(**kwargs)
        if not inspect.isabstract(cls):
            # ``_add`` rather than ``register`` so that a later explicit
            # ``serialization.register`` call still picks the written key.
            serialization._add(_class_path(cls), cls)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict via Pydantic model_dump. ``__type__`` is injected by the registry wrapper."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Reconstruct from a dict via Pydantic model_validate."""
        filtered = {k: v for k, v in data.items() if k != Key.TYPE}
        return cls.model_validate(filtered)
