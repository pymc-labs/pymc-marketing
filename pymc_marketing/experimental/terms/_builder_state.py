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
"""Detect live configuration in custom builders that run again on new inputs.

This is a contract for declarative extensions, not a sandbox for arbitrary Python.
Unlike a symbolic Transform, a builder can register new variables on each build.
Deepcopy owns its fields but does not copy its class, methods or imported operations.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping
from dis import get_instructions
from functools import cached_property
from inspect import getattr_static, isbuiltin, isfunction
from itertools import chain
from sys import stdlib_module_names
from types import CellType, CodeType, GetSetDescriptorType, MemberDescriptorType
from typing import Any, cast

import numpy as np
import pymc.dims as pmd
from pydantic import BaseModel
from pytensor.graph.basic import Variable
from pytensor.tensor.elemwise import Elemwise
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms._frozen_transform import _check_op
from pymc_marketing.terms import ModelTerm, Product, Sum, build_param
from pymc_marketing.terms._graph import _attributes


def library_class(cls: type) -> bool:
    """Library implementations have their own snapshot rules, unlike custom builders."""
    module = cls.__module__.partition(".")[0]
    return module in stdlib_module_names or module in {
        "numpy",
        "pandas",
        "pydantic",
        "pymc",
        "pymc_extras",
        "pymc_marketing",
        "pytensor",
        "scipy",
        "xarray",
    }


_BUILTINS = frozenset(
    "abs all any bool complex dict enumerate filter float frozenset hash int isinstance issubclass "
    "iter len list map max min next object print range reversed round set slice sorted str sum super tuple zip".split()
)


def operation(value: Any) -> bool:
    """Allow explicit operations, not namespaces, dynamic lookups or global generators."""
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    if isinstance(value, np.ufunc):
        # A Python callback wrapped with frompyfunc has only an object loop.
        return any("O" not in signature for signature in value.types)
    if isinstance(value, Elemwise):
        _check_op(value)
        return True
    if value is NotImplemented or value is np.where:
        return True
    # Decorators and bound methods can copy __module__. Only trust a Python
    # function's executing namespace or a native builtin, not a generic routine.
    if isfunction(value):
        module = value.__globals__.get("__name__", "")
    elif isbuiltin(value) or isinstance(value, type):
        module = getattr(value, "__module__", None) or ""
    else:
        return False
    if module == "builtins":
        return value.__name__ in _BUILTINS or (
            isinstance(value, type) and issubclass(value, BaseException)
        )
    if isinstance(value, type):
        return module.startswith("pymc.dims.distributions.") or value in (
            Variable,
            XTensorVariable,
        )
    return module in {
        "math",
        "pymc.dims.math",
        "pytensor.tensor.math",
        "pytensor.tensor.special",
        "pytensor.xtensor.math",
    } or value in (as_xtensor, build_param, cast, pmd.Deterministic, pmd.concat)


def _constant(value: Any) -> bool:
    if type(value) in (tuple, frozenset):
        return all(_constant(item) for item in value)
    return (
        value is None
        or type(value) in (str, bytes, int, float, bool, complex)
        # Structured scalars can have writable fields even without Python objects.
        or (isinstance(value, np.generic) and value.dtype.kind not in "OV")
    )


def _metadata(base: type, name: str, member: Any) -> bool:
    """Exclude class metadata and construction hooks, not operators used on replay."""
    if name.startswith("__"):
        if isinstance(member, GetSetDescriptorType):
            return True
        if name == "__repr__" and isfunction(member):
            # Records generate formatting helpers. A user-defined repr can
            # select settings even through str(obj) and must be checked.
            return member.__globals__.get("__name__") in {
                "collections",
                "dataclasses",
                "reprlib",
            }
        if hasattr(base, "__pydantic_validator__"):
            if name.startswith("__pydantic_") or name == "__signature__":
                return True
            if name == "__hash__" and isfunction(member):
                # Frozen Pydantic records supply their own hash implementation.
                return member.__globals__.get("__name__", "").startswith("pydantic.")
        if (
            name == "__subclasshook__"
            and getattr(getattr(member, "__func__", member), "__module__", None)
            == "typing"
        ):
            return True
        return name in {
            "__module__",
            "__doc__",
            "__firstlineno__",
            "__static_attributes__",
            "__annotations__",
            "__annotations_cache__",
            "__classdictcell__",
            "__slots__",
            "__slotnames__",
            "__abstractmethods__",
            "__dataclass_fields__",
            "__dataclass_params__",
            "__match_args__",
            "__type_params__",
            "__orig_bases__",
            "__parameters__",
            "__protocol_attrs__",
            "__non_callable_proto_members__",
            "__class_vars__",
            "__private_attributes__",
            "__annotate__",
            "__annotate_func__",
            "__init__",
            "__init_subclass__",
            "__post_init__",
            "__class_getitem__",
            "__set_name__",
            "__new__",
            "__replace__",
            "__setattr__",
            "__delattr__",
            "__getstate__",
            "__setstate__",
        }
    if name == "_abc_impl":
        return True
    if issubclass(base, BaseModel) and (
        member is cast(type[BaseModel], base).model_config
        or name in {"model_fields", "model_computed_fields", "model_post_init"}
    ):
        return True
    if issubclass(base, tuple) and hasattr(base, "_fields"):
        # NamedTuple's generated accessors only describe the tuple elements.
        return name in base._fields or name in {
            "_fields",
            "_field_defaults",
            "_make",
            "_asdict",
            "_replace",
        }
    return False


class BuilderBindings:
    """Remember the shared bindings that cannot be owned by copying a term."""

    def __init__(self) -> None:
        self._reads: list[tuple[Mapping[str, Any] | CellType | type, str, Any]] = []
        self.derived_fields: dict[type, set[str]] = {}

    def check(self) -> None:
        """Refuse to rebuild a fitted graph with a different declaration or operation."""
        for source, name, original in self._reads:
            if isinstance(source, CellType):
                try:
                    current = source.cell_contents
                except ValueError:  # del cleared the original closure variable
                    current = self
            elif isinstance(source, type):
                current = getattr_static(source, name, self)
            else:
                current = source.get(name, self)
            if current is not original:
                raise RuntimeError(
                    f"Custom builder binding {name!r} changed since fitting. "
                    "Restore the original binding or fit a new result."
                )

    def _external_read(
        self, code: CodeType, namespace: Mapping[str, Any]
    ) -> str | None:
        """Inspect namespace reads, including nested functions and generators."""
        for instruction in get_instructions(code):
            name = instruction.argval
            if instruction.opname == "IMPORT_NAME":
                return f"import {name}"
            if instruction.opname in {
                "LOAD_GLOBAL",
                "LOAD_NAME",
                "LOAD_FROM_DICT_OR_GLOBALS",
            }:
                value = namespace.get(name)
                if not operation(value):
                    return name
                self._reads.append((namespace, name, value))
        for item in code.co_consts:
            # Python 3.14 stores deferred annotations beside the executable code.
            if isinstance(item, CodeType) and item.co_name != "__annotate__":
                if setting := self._external_read(item, namespace):
                    return setting
        return None

    def _external_setting(self, method: Any) -> str | None:
        if isinstance(method, property):
            method = method.fget
        elif isinstance(method, cached_property):
            method = method.func
        elif isinstance(method, (staticmethod, classmethod)):
            method = method.__func__
        if not isfunction(method):
            return "class attribute"
        code = method.__code__
        # A builtin can be shadowed by a new global between fitting and replay.
        namespace = ChainMap(method.__globals__, cast(Any, method).__builtins__)
        if setting := self._external_read(code, namespace):
            return setting
        for key, cell in zip(code.co_freevars, method.__closure__ or (), strict=True):
            if key == "__class__":
                # super().field bypasses the owned operand installed on
                # the instance. Calling an inherited method is still safe.
                for instruction in get_instructions(code):
                    if instruction.opname == "LOAD_SUPER_ATTR" and any(
                        isinstance(
                            vars(base).get(instruction.argval),
                            (ModelTerm, Sum, Product),
                        )
                        for base in cell.cell_contents.__mro__[1:]
                    ):
                        return f"super().{instruction.argval}"
                continue
            if not operation(cell.cell_contents):
                return key
            self._reads.append((cell, key, cell.cell_contents))
        defaults = chain(
            method.__defaults__ or (), (method.__kwdefaults__ or {}).values()
        )
        if any(not (_constant(value) or operation(value)) for value in defaults):
            return "mutable method default"
        return None

    def fields(self, value: Any) -> dict[str, Any]:
        """Check builders and composed helpers, including inherited methods."""
        fields = _attributes(value)
        if isinstance(value, BaseModel):
            # Pydantic holds these outside the public field dictionary.
            fields["__pydantic_extra__"] = value.__pydantic_extra__
            fields["__pydantic_private__"] = value.__pydantic_private__
        for base in type(value).__mro__:
            if library_class(base):
                continue
            namespace = vars(base)
            for name, member in namespace.items():
                if name in fields and not isinstance(
                    member, (property, cached_property)
                ):
                    continue
                if _metadata(base, name, member):
                    continue
                if isinstance(member, MemberDescriptorType):
                    if hasattr(value, name):
                        fields[name] = getattr(value, name)
                    continue
                if _constant(member) or operation(member):
                    # An inherited declaration can be shadowed on the concrete
                    # class without changing the base where it was defined.
                    cls = type(value)
                    if getattr_static(cls, name) is member:
                        self._reads.append((cls, name, member))
                    else:
                        self._reads.append((namespace, name, member))
                    continue
                setting = self._external_setting(member)
                if isinstance(member, cached_property):
                    self.derived_fields.setdefault(type(value), set()).add(name)
                if setting is not None:
                    raise ValueError(
                        f"Cannot snapshot {base.__name__}.{name}: external setting {setting!r} "
                        "or unsupported operation. Store settings on the term instance, "
                        "import a supported operation explicitly or use a symbolic Transform."
                    )
        return fields
