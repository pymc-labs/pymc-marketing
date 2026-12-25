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
"""Shared proofs for preserving a full ordered date axis across PyTensor graphs."""

from collections.abc import Callable, Collection, Mapping
from functools import cache
from typing import Any, cast

import numpy as np
from pytensor.compile.builders import SymbolicOp
from pytensor.compile.ops import DeepCopyOp, ViewOp
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.tensor.basic import Nonzero
from pytensor.tensor.elemwise import CAReduce, DimShuffle, Elemwise
from pytensor.tensor.shape import Shape, Shape_i, SpecifyShape
from pytensor.tensor.type_other import MakeSlice
from pytensor.xtensor.basic import Rename, TensorFromXTensor, XTensorFromTensor
from pytensor.xtensor.indexing import Index
from pytensor.xtensor.math import Dot
from pytensor.xtensor.reduction import XReduce
from pytensor.xtensor.shape import Transpose
from pytensor.xtensor.type import XTensorVariable
from pytensor.xtensor.vectorization import XBlockwise, XElemwise

from pymc_marketing.names.mmm import Dim


def _constant_index_value(index: Variable) -> Any:
    """Read index constants through only the known conversion and Boolean nonzero ops."""
    if isinstance(index, Constant):
        return index.data
    owner = index.owner
    if owner is None:
        return None
    if isinstance(owner.op, MakeSlice) and all(
        isinstance(item, Constant) for item in owner.inputs
    ):
        return slice(*(cast(Constant, item).data for item in owner.inputs))
    if isinstance(owner.op, (XTensorFromTensor, TensorFromXTensor)):
        return _constant_index_value(owner.inputs[0])
    if isinstance(owner.op, Nonzero):
        value = _constant_index_value(owner.inputs[0])
        if value is not None:
            value = np.asarray(value)
            if value.ndim == 1 and value.dtype.kind == "b":
                return np.flatnonzero(value)
    return None


def _full_date_index(index: Variable, length: int) -> bool:
    """Prove identity using the index's Boolean, integer, or slice semantics."""
    value = _constant_index_value(index)
    if isinstance(value, slice):
        return value.indices(length) == (0, length, 1)
    if value is None:
        return False
    value = np.asarray(value)
    if value.shape != (length,):
        return False
    if value.dtype.kind == "b":
        return bool(value.all())
    positions = np.arange(length)
    if value.dtype.kind == "i":
        return bool(np.all((value == positions) | (value == positions - length)))
    if value.dtype.kind == "u":
        return np.array_equal(value, positions)
    return False


def _fixed_shape_proof(boundaries: Collection[Variable]) -> Callable[[Variable], bool]:
    """Share the conservative shape-only exemption across both history proofs."""

    @cache
    def has_fixed_shape(value: Variable) -> bool:
        if value in boundaries:
            return True
        owner = value.owner
        if owner is not None and isinstance(owner.op, Index):
            original, *indexers = owner.inputs
            return has_fixed_shape(original) and all(
                _constant_index_value(index) is not None for index in indexers
            )
        shape = getattr(value.type, "shape", None)
        if shape is not None and all(size is not None for size in shape):
            return True
        if value.owner is None or not isinstance(
            value.owner.op,
            (
                DeepCopyOp,
                ViewOp,
                Elemwise,
                DimShuffle,
                XElemwise,
                XReduce,
                Rename,
                Transpose,
                TensorFromXTensor,
                XTensorFromTensor,
            ),
        ):
            return False
        return all(has_fixed_shape(item) for item in value.owner.inputs)

    return has_fixed_shape


def _tensor_date_axis(
    value: Variable, axis_of: Callable[[Variable], int | None]
) -> int | None:
    """Infer one operation's date axis without caching or proving source provenance."""
    if isinstance(value, XTensorVariable):
        return value.dims.index(Dim.DATE) if Dim.DATE in value.dims else None
    owner = value.owner
    if owner is None:
        return None
    op = owner.op
    if isinstance(op, (TensorFromXTensor, SpecifyShape, ViewOp, DeepCopyOp)):
        return axis_of(owner.inputs[0])
    if isinstance(op, Elemwise):
        axes = {
            axis + value.ndim - item.ndim
            for item in owner.inputs
            if (axis := axis_of(item)) is not None
        }
        return axes.pop() if len(axes) == 1 else None
    if isinstance(op, DimShuffle):
        axis = axis_of(owner.inputs[0])
        if axis is not None and axis in op.new_order:
            return op.new_order.index(axis)
        return None
    if isinstance(op, CAReduce):
        original = owner.inputs[0]
        axis = axis_of(original)
        if axis is None or op.axis is None:
            return None
        reduced = {item % original.ndim for item in op.axis}
        return None if axis in reduced else axis - sum(item < axis for item in reduced)
    return None


def _date_axis_proof(
    sources: Collection[Variable],
    blockers: Collection[Variable],
    boundaries: Collection[Variable],
    length: int,
    *,
    adstock_inputs: Mapping[Variable, Variable] | None = None,
    history: bool = False,
) -> tuple[Callable[[Variable], bool], Callable[[Variable], bool]]:
    """Track full ordered date axes, optionally forbidding date-reduced history factors."""
    has_fixed_shape = _fixed_shape_proof(boundaries)

    @cache
    def depends_on_dates(value: Variable) -> bool:
        if value in sources:
            return True
        owner = value.owner
        if value in blockers or owner is None:
            return False
        # Only value-independent shapes cut dated ancestry.
        if isinstance(owner.op, (Shape, Shape_i)) and has_fixed_shape(owner.inputs[0]):
            return False
        return any(depends_on_dates(item) for item in owner.inputs)

    @cache
    def expanded(node: Apply) -> list[Variable]:
        # Prove order on the actual inner expression, not just its output shape.
        # This lets normalizations preserve a window but never excuses a reversal.
        return cast(SymbolicOp, node.op).fgraph.bind(node.inputs)

    @cache
    def tensor_date_axis(value: Variable) -> int | None:
        if value.owner is not None and isinstance(value.owner.op, SymbolicOp):
            return tensor_date_axis(expanded(value.owner)[cast(int, value.index)])
        return _tensor_date_axis(value, tensor_date_axis)

    @cache
    def tensor_preserves_dates(value: Variable, axis: int) -> bool:
        if tensor_date_axis(value) != axis or value.owner is None:
            return False
        owner = value.owner
        op = owner.op
        if isinstance(op, SymbolicOp):
            return tensor_preserves_dates(expanded(owner)[cast(int, value.index)], axis)
        if isinstance(op, TensorFromXTensor):
            return preserves_dates(owner.inputs[0])
        if isinstance(op, (DimShuffle, CAReduce, SpecifyShape, ViewOp, DeepCopyOp)):
            original = owner.inputs[0]
            original_axis = tensor_date_axis(original)
            return original_axis is not None and tensor_preserves_dates(
                original, original_axis
            )
        if isinstance(op, Elemwise):
            ordered = False
            for item in owner.inputs:
                original_axis = axis - value.ndim + item.ndim
                if original_axis < 0:
                    continue
                if tensor_preserves_dates(item, original_axis):
                    ordered = True
                elif getattr(item.type, "shape", ())[original_axis] != 1:
                    return False
            return ordered
        return False

    @cache
    def preserves_dates(value: Variable) -> bool:
        if value in sources:
            return True
        if not isinstance(value, XTensorVariable) or Dim.DATE not in value.dims:
            return False
        if adstock_inputs is not None and value in adstock_inputs:
            return preserves_dates(adstock_inputs[value])
        owner = value.owner
        if owner is None:
            return False
        if not history and isinstance(owner.op, XTensorFromTensor):
            return tensor_preserves_dates(owner.inputs[0], value.dims.index(Dim.DATE))
        dated = [
            item
            for item in owner.inputs
            if isinstance(item, XTensorVariable) and Dim.DATE in item.dims
        ]
        if not dated:
            return False
        op = owner.op
        if isinstance(op, Index):
            original, *indexers = owner.inputs
            original = cast(XTensorVariable, original)
            for dim, index in zip(original.dims, indexers, strict=False):
                if dim == Dim.DATE:
                    if not _full_date_index(index, length):
                        return False
                elif Dim.DATE in getattr(index, "dims", ()) or depends_on_dates(index):
                    return False
            return preserves_dates(original)
        if isinstance(op, (XReduce, Dot)):
            safe = Dim.DATE not in op.dims
        elif isinstance(op, Rename):
            original = cast(XTensorVariable, owner.inputs[0])
            safe = original.dims.index(Dim.DATE) == value.dims.index(Dim.DATE)
        elif isinstance(op, XBlockwise):
            safe = all(Dim.DATE not in dims for group in op.core_dims for dims in group)
        else:
            safe = isinstance(op, (XElemwise, Transpose, ViewOp, DeepCopyOp))
        return (
            safe
            and all(preserves_dates(item) for item in dated)
            and (
                not history
                or all(
                    not depends_on_dates(item)
                    for item in owner.inputs
                    if not isinstance(item, XTensorVariable)
                    or Dim.DATE not in item.dims
                )
            )
        )

    return depends_on_dates, preserves_dates
