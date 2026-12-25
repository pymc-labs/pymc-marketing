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
"""Snapshot a declarative graph without serializing it or cloning a fitted PyMC model."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import copy, deepcopy
from dis import get_instructions
from inspect import isdatadescriptor, isfunction, isroutine
from itertools import chain
from types import CodeType, ModuleType
from typing import Any
from weakref import ReferenceType, ref

import numpy as np
import pandas as pd
import xarray as xr
from pymc_extras.prior import CUSTOM_TRANSFORMS, Prior, VariableFactory
from pytensor.graph.basic import Variable

from pymc_marketing.experimental.terms._frozen_transform import FrozenTransform
from pymc_marketing.experimental.terms._latent import LatentStateSpace
from pymc_marketing.mmm.components.base import Transformation
from pymc_marketing.mmm.fourier import FourierBase
from pymc_marketing.terms import ModelTerm, Product, Sum, Transform
from pymc_marketing.terms._graph import Equation, _attributes, copy_prior, walk

type _Node = ModelTerm | Product | Sum
type Aliases = dict[int, tuple[ReferenceType[_Node], _Node]]


def _library_symbol(value: Any) -> bool:
    """Distinguish imported numerical operations from external configuration."""
    if isinstance(value, ModuleType):
        module = value.__name__
    elif isinstance(value, type) or isroutine(value):
        module = getattr(value, "__module__", None) or ""
    else:
        return isinstance(value, np.ufunc)
    return module.partition(".")[0] in {
        "builtins",
        "math",
        "numpy",
        "pandas",
        "pymc",
        "pymc_extras",
        "pymc_marketing",
        "pytensor",
        "scipy",
        "xarray",
    }


def _constant(value: Any) -> bool:
    if isinstance(value, tuple | frozenset):
        return all(_constant(item) for item in value)
    return value is None or isinstance(
        value, (str, bytes, int, float, complex, np.generic)
    )


def _global_reads(code: CodeType) -> Iterator[str]:
    """Include nested functions and generators, but not same-named instance attributes."""
    for instruction in get_instructions(code):
        if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}:
            yield instruction.argval
    for item in code.co_consts:
        if isinstance(item, CodeType):
            yield from _global_reads(item)


def _external_setting(method: Any) -> str | None:
    if isinstance(method, property):
        method = method.fget
    elif isinstance(method, (staticmethod, classmethod)):
        method = method.__func__
    if not isfunction(method):
        if not (
            isdatadescriptor(method) or _constant(method) or _library_symbol(method)
        ):
            return "mutable class attribute"
        return None

    code = method.__code__
    for key in _global_reads(code):
        if key in {"globals", "eval", "exec", "__import__"} or (
            key in method.__globals__ and not _library_symbol(method.__globals__[key])
        ):
            return key
    for key, cell in zip(code.co_freevars, method.__closure__ or (), strict=True):
        if key != "__class__" and not _library_symbol(cell.cell_contents):
            return key
    defaults = chain(method.__defaults__ or (), (method.__kwdefaults__ or {}).values())
    if any(not (_constant(value) or _library_symbol(value)) for value in defaults):
        return "mutable method default"
    return None


def _check_extension(cls: type, fields: Mapping[str, Any]) -> None:
    """Reject external settings on custom builders, which run again at prediction."""
    for base in cls.__mro__:
        if _library_symbol(base):
            continue
        for name, member in vars(base).items():
            if name.startswith("__") or name in fields:
                continue
            setting = _external_setting(member)
            if setting is not None:
                raise ValueError(
                    f"Cannot snapshot {cls.__name__}.{name}: external setting {setting!r}. "
                    "Store settings on the term instance or use a symbolic Transform."
                )


def _prepare(value: Any, memo: dict[int, Any], seen: set[int]) -> None:
    """Seed one deepcopy memo with the exceptions to ordinary Python copying."""
    if value is None or isinstance(value, (str, bytes, int, float, np.generic, type)):
        return
    key = id(value)
    if key in seen:
        return
    seen.add(key)
    if isinstance(value, (xr.Dataset, xr.DataArray)):
        memo[key] = value.copy(deep=True).load()
    elif isinstance(value, (np.ndarray, pd.Index)):
        return
    elif isinstance(value, Variable):
        raise ValueError(
            "Cannot snapshot external PyTensor variables. Use a Data term or a labeled constant."
        )
    elif type(value) is Prior:
        if value.transform in CUSTOM_TRANSFORMS:
            raise ValueError(
                "Cannot snapshot a Prior that looks up a custom transform at build time. "
                "Apply Transform to the parameter instead."
            )
        # Prior.__deepcopy__ loses core_dims. The recipe copier also leaves out
        # runtime dim handlers from any previous build.
        _prepare(value.parameters, memo, seen)
        memo[key] = copy_prior(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            _prepare(item, memo, seen)
    elif isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            _prepare(item, memo, seen)
    elif callable(value) and not isinstance(
        value, (ModelTerm, Transformation, FourierBase, VariableFactory)
    ):
        if not _library_symbol(value):
            raise ValueError(
                "Cannot snapshot a callback outside Transform. "
                "Use a symbolic Transform or store its evaluated values in a labeled input."
            )
    else:
        state = _attributes(value)
        if isinstance(
            value, (ModelTerm, Transformation, FourierBase, VariableFactory)
        ) and not _library_symbol(type(value)):
            _check_extension(type(value), state)
        if isinstance(value, Transform):
            # One graph per Transform: a single callable can be used on two
            # different dimension layouts. Never copy or retain its Python scope.
            state.pop("func")
            clone = copy(value)
            memo[key] = clone
            clone.func = FrozenTransform(value.func)
            for name, item in state.items():
                _prepare(item, memo, seen)
                object.__setattr__(clone, name, deepcopy(item, memo))
            return
        if isinstance(value, LatentStateSpace):
            # Reconstruct the system matrices from their declaration, not from
            # the training graph or its random generators.
            system = state.pop("_statespace")
            memo[id(system)] = value.model(
                **{"verbose": False, **deepcopy(value.model_kwargs)}
            )
        for item in state.values():
            _prepare(item, memo, seen)


def snapshot(roots: tuple[Equation, ...]) -> tuple[tuple[Equation, ...], Aliases]:
    """Preserve sharing and remember source identities without keeping the caller's graph alive."""
    memo: dict[int, Any] = {}
    _prepare(roots, memo, set())
    owned = deepcopy(roots, memo)
    aliases: Aliases = {}
    for node in walk(roots):
        clone = memo.get(id(node))
        if clone is None or clone is node:
            raise ValueError(f"Cannot snapshot {type(node).__name__} independently.")
        aliases[id(node)] = ref(node), clone
    return owned, aliases
