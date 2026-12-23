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

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from datetime import date, datetime, time, timedelta
from inspect import getattr_static
from random import Random
from types import ModuleType
from typing import Any, cast
from weakref import ReferenceType, ref

import numpy as np
import pandas as pd
import xarray as xr
from pymc_extras.prior import CUSTOM_TRANSFORMS, Prior, VariableFactory
from pytensor.graph.basic import Variable
from xarray.indexes import PandasIndex, PandasMultiIndex

from pymc_marketing.experimental.terms._builder_state import (
    BuilderBindings,
    _constant,
    library_class,
    operation,
)
from pymc_marketing.experimental.terms._frozen_transform import FrozenTransform
from pymc_marketing.experimental.terms._latent import LatentStateSpace
from pymc_marketing.mmm.components.base import Transformation
from pymc_marketing.mmm.fourier import FourierBase
from pymc_marketing.terms import ModelTerm, Product, Sum, Transform
from pymc_marketing.terms._graph import (
    Equation,
    GraphTerm,
    _attributes,
    copy_prior,
    walk,
)

type _Node = ModelTerm | Product | Sum
type Aliases = dict[int, tuple[ReferenceType[_Node], _Node]]


def _data_label(item: Any) -> bool:
    if type(item) in (tuple, frozenset):
        return all(_data_label(part) for part in item)
    return (
        _constant(item)
        or item is pd.NA
        or item is pd.NaT
        or type(item) in (date, datetime, time, timedelta, pd.Timestamp, pd.Timedelta)
    )


def _check_array(values: np.ndarray) -> None:
    """Object arrays and pandas indexes can keep Python objects even after a deep copy."""
    if not values.dtype.hasobject:
        return
    for item in values.flat:
        if isinstance(item, np.void):
            item = item.item()
        if not _data_label(item):
            raise ValueError(
                "Cannot snapshot a Python object stored in an array. "
                "Store scalar data in arrays and put helpers on the term instance."
            )


def _check_column(column: pd.Index | pd.Series) -> None:
    """Check object labels without materializing numeric data or repeated categories."""
    if isinstance(column, pd.MultiIndex):
        for level in column.levels:
            _check_column(level)
    elif isinstance(column.dtype, pd.CategoricalDtype):
        _check_column(column.dtype.categories)
    elif pd.api.types.is_object_dtype(column.dtype):
        _check_array(column.to_numpy(copy=False))


def _copy_index(index: pd.Index, memo: dict[int, Any]) -> pd.Index:
    """Detach labels, including any category dictionaries shared by pandas."""
    key = id(index)
    if key in memo:
        return memo[key]
    owned: pd.Index
    if isinstance(index, pd.CategoricalIndex):
        labels = _copy_index(index.categories, memo)
        owned = index.rename_categories(cast(Sequence[Any], labels))
    elif isinstance(index, pd.MultiIndex):
        multi = index.copy(deep=True)
        for position, level in enumerate(index.levels):
            if isinstance(level, pd.CategoricalIndex):
                labels = _copy_index(level, memo)
                # A list would discard the categorical dtype; pandas accepts
                # the index directly although its stub only allows sequences.
                multi = multi.set_levels(cast(Any, labels), level=position)
        owned = multi
    else:
        owned = index.copy(deep=True)
    memo[key] = owned
    return owned


def _copy_labeled(
    value: xr.DataArray | xr.Dataset, memo: dict[int, Any]
) -> xr.DataArray | xr.Dataset:
    """Own values and rebuild pandas-backed indexes with independent category metadata."""
    owned = value.copy(deep=True).load()
    for index, group in value.xindexes.group_by_index():
        if not isinstance(index, PandasIndex):
            continue
        labels = index.to_pandas_index()
        _check_column(labels)
        replacement: PandasIndex
        if isinstance(index, PandasMultiIndex):
            replacement = PandasMultiIndex(
                _copy_index(labels, memo), index.dim, dict(index.level_coords_dtype)
            )
        elif isinstance(labels, pd.CategoricalIndex):
            replacement = PandasIndex(
                _copy_index(labels, memo), index.dim, index.coord_dtype
            )
        else:
            continue
        variables = dict(replacement.create_variables(owned.coords.variables))
        if isinstance(index, PandasMultiIndex) and index.dim not in group:
            # create_variables calls the primary coordinate after the dimension,
            # even if rename_dims kept its original name.
            (primary,) = group.keys() - variables.keys()
            coord = variables.pop(index.dim)
            coord.attrs = owned.coords[primary].attrs
            coord.encoding = owned.coords[primary].encoding
            variables[primary] = coord
        coords = xr.Coordinates(
            variables, indexes=dict.fromkeys(variables, replacement)
        )
        owned = owned.drop_indexes(list(variables)).assign_coords(coords)
    return owned


def _prepare(
    value: Any, memo: dict[int, Any], seen: set[int], bindings: BuilderBindings
) -> None:
    """Seed one deepcopy memo with the exceptions to ordinary Python copying."""
    if (
        value is None
        or type(value) in (str, bytes, bool, int, float, complex)
        or (isinstance(value, np.generic) and not value.dtype.hasobject)
    ):
        return
    if isinstance(value, type):
        if value is Prior or not library_class(value):
            raise ValueError(
                "Cannot snapshot a class namespace. Store its settings on the term instance."
            )
        return
    key = id(value)
    if key in seen:
        return
    seen.add(key)
    state = None if library_class(type(value)) else bindings.fields(value)
    if isinstance(value, (xr.Dataset, xr.DataArray)):
        owned = _copy_labeled(value, memo)
        memo[key] = owned
        arrays = (
            owned.variables.values()
            if isinstance(owned, xr.Dataset)
            else (owned, *owned.coords.values())
        )
        for array in arrays:
            if pd.api.types.is_object_dtype(array.dtype) or getattr(
                array.dtype, "hasobject", False
            ):
                _check_array(array.values)
            if array.attrs:
                _prepare(array.attrs, memo, seen, bindings)
                array.attrs = deepcopy(array.attrs, memo)
        if isinstance(owned, xr.Dataset) and owned.attrs:
            _prepare(owned.attrs, memo, seen, bindings)
            owned.attrs = deepcopy(owned.attrs, memo)
    elif isinstance(value, (np.ndarray, np.void)):
        _check_array(np.asarray(value))
    elif isinstance(value, pd.Index):
        _check_column(value)
        _copy_index(value, memo)
    elif isinstance(value, (pd.Series, pd.DataFrame)):
        _check_column(value.index)
        _prepare(value.attrs, memo, seen, bindings)
        # pandas copies the codes but can share both the table axes and the
        # category labels stored inside a dtype, including mutable metadata.
        table: pd.DataFrame | pd.Series
        if isinstance(value, pd.DataFrame):
            _check_column(value.columns)
            table = value.copy(deep=True)
            table.columns = _copy_index(value.columns, memo)
            for position, (_, column) in enumerate(value.items()):
                _check_column(column)
                if isinstance(column.dtype, pd.CategoricalDtype):
                    labels = _copy_index(column.dtype.categories, memo)
                    table.isetitem(position, column.array.rename_categories(labels))
        else:
            _check_column(value)
            if isinstance(value.dtype, pd.CategoricalDtype):
                labels = _copy_index(value.dtype.categories, memo)
                table = value.cat.rename_categories(cast(Sequence[Any], labels))
                table = table.set_flags(
                    allows_duplicate_labels=cast(
                        pd.Series, value
                    ).flags.allows_duplicate_labels
                )
            else:
                table = value.copy(deep=True)
        memo[key] = table
        table.index = _copy_index(value.index, memo)
        if value.attrs:
            table.attrs = deepcopy(value.attrs, memo)
    elif isinstance(
        value,
        (Random, np.random.Generator, np.random.RandomState, np.random.BitGenerator),
    ):
        raise ValueError(
            "Cannot snapshot a random generator. Store realized values on the term instance."
        )
    elif isinstance(value, ModuleType):
        raise ValueError(
            "Cannot snapshot a module namespace. Store its settings on the term instance."
        )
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
        _prepare(value.parameters, memo, seen, bindings)
        memo[key] = copy_prior(value)
    elif isinstance(value, Mapping):
        if isinstance(value, defaultdict):
            _prepare(value.default_factory, memo, seen, bindings)
        for name, item in value.items():
            _prepare(name, memo, seen, bindings)
            _prepare(item, memo, seen, bindings)
    elif isinstance(value, (tuple, list, deque, set, frozenset)):
        for item in value:
            _prepare(item, memo, seen, bindings)
    elif (
        state is None
        and callable(value)
        and not isinstance(
            value, (ModelTerm, Transformation, FourierBase, VariableFactory)
        )
    ):
        if not operation(value):
            raise ValueError(
                "Cannot snapshot a callback outside Transform. "
                "Use SCM.fit for callbacks such as a state-space prior function. "
                "For a pure expression, use a symbolic Transform or store its evaluated values in a labeled input."
            )
    else:
        if state is None:
            state = _attributes(value)
        if isinstance(value, Transform):
            # One graph per Transform: a single callable can be used on two
            # different dimension layouts. Never copy or retain its Python scope.
            state.pop("func")
            clone = copy(value)
            memo[key] = clone
            clone.func = FrozenTransform(value.func)
            for name, item in state.items():
                _prepare(item, memo, seen, bindings)
                object.__setattr__(clone, name, deepcopy(item, memo))
            return
        if isinstance(value, LatentStateSpace):
            # Reconstruct the system matrices from their declaration, not from
            # the training graph or its random generators.
            system = state.pop("_statespace")
            factory = state.pop("model")
            memo[id(system)] = factory(
                **{"verbose": False, **deepcopy(value.model_kwargs)}
            )
    if state:
        for item in state.values():
            _prepare(item, memo, seen, bindings)


def _own_class_operands(term: ModelTerm, memo: dict[int, Any]) -> None:
    """Shadow the class declarations that the term lifecycle treats as operands."""
    instance = vars(term)
    for name, operand in _attributes(term).items():
        if (
            name in instance
            or not isinstance(operand, (ModelTerm, Product, Sum))
            or getattr_static(type(term), name, None) is not operand
        ):
            continue
        clone = deepcopy(term, memo)
        child = deepcopy(operand, memo)
        if clone is not term and child is not operand:
            object.__setattr__(clone, name, child)
            if vars(clone).get(name) is child and getattr(clone, name) is child:
                continue
        raise ValueError(f"Cannot snapshot {type(term).__name__}.{name} independently.")


def snapshot(
    roots: tuple[Equation, ...],
) -> tuple[tuple[Equation, ...], Aliases, BuilderBindings]:
    """Preserve sharing and remember source identities without keeping the caller's graph alive."""
    memo: dict[int, Any] = {}
    bindings = BuilderBindings()
    _prepare(roots, memo, set(), bindings)
    nodes = tuple(walk(roots))
    for node in nodes:
        if isinstance(node, ModelTerm) and not isinstance(node, GraphTerm):
            # One memo is shared with any direct equation use of these operands.
            _own_class_operands(node, memo)
    owned = deepcopy(roots, memo)
    owned_ids = {id(node) for node in walk(owned)}
    aliases: Aliases = {}
    for node in nodes:
        key = id(node)
        clone = memo.get(key)
        if clone is None or key in owned_ids or id(clone) not in owned_ids:
            raise ValueError(f"Cannot snapshot {type(node).__name__} independently.")
        aliases[key] = ref(node), clone
    return owned, aliases, bindings
