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
from numbers import Integral
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import pytensor.tensor as pt
from pytensor.compile.builders import OpFromGraph, SymbolicOp
from pytensor.compile.ops import DeepCopyOp, ViewOp
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.replace import clone_replace
from pytensor.graph.rewriting import rewrite_graph
from pytensor.graph.traversal import ancestors, toposort
from pytensor.scan.op import Scan
from pytensor.tensor.basic import Join, Nonzero
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import CAReduce, DimShuffle, Elemwise
from pytensor.tensor.shape import Shape, Shape_i, SpecifyShape
from pytensor.tensor.subtensor import AdvancedSubtensor, IncSubtensor, Subtensor
from pytensor.tensor.type_other import MakeSlice
from pytensor.xtensor.basic import Rename, TensorFromXTensor, XTensorFromTensor
from pytensor.xtensor.indexing import Index
from pytensor.xtensor.math import Dot
from pytensor.xtensor.reduction import XReduce
from pytensor.xtensor.shape import Concat, Transpose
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


def _shape_axis(value: Variable) -> tuple[Variable, int] | None:
    """Identify a scalar axis extent, before or after PyTensor's shape rewrites."""
    owner = value.owner
    if owner is None:
        return None
    if isinstance(owner.op, Shape_i):
        return owner.inputs[0], owner.op.i
    if isinstance(owner.op, Subtensor) and len(owner.inputs) == 2:
        shape = owner.inputs[0].owner
        if (
            shape is not None
            and isinstance(shape.op, Shape)
            and isinstance((index := _constant_index_value(owner.inputs[1])), Integral)
        ):
            original = shape.inputs[0]
            return original, index % original.ndim
    return None


def _shift_axis(value: Variable, original: int | None) -> int | None:
    """Locate a proven shift after indexing away other dimensions."""
    if isinstance(value, XTensorVariable):
        return value.dims.index(Dim.DATE) if Dim.DATE in value.dims else None
    if value.owner is None:
        return original
    op = value.owner.op
    if isinstance(op, Join):
        return op.axis
    if isinstance(op, AdvancedSubtensor):
        # Contiguous advanced indices occupy the first indexed slot.
        # Separated indices move their joint vector dimension to the front.
        slots = [
            i for i, index in enumerate(op.idx_list) if not isinstance(index, slice)
        ]
        return slots[0] if slots[-1] - slots[0] + 1 == len(slots) else 0
    return original


class _LagTrace(NamedTuple):
    """Locate a declared finite lag among a builder's separate publications."""

    extent: Variable
    length: int
    rows: int

    def reports(
        self,
        candidates: set[Variable],
        inputs: set[Variable],
        axes: dict[Variable, int],
        returned: Variable,
    ) -> dict[Variable, bool]:
        """Map lookback boundaries to whether their date order is proved."""
        expanded: dict[Variable, Variable] = {}
        shifts: dict[Variable, Variable] = {}
        unsafe: set[Variable] = set()

        @cache
        def axis_of(value: Variable) -> int | None:
            if value in axes:
                return axes[value]
            if value in shifts:
                return _shift_axis(value, axis_of(shifts[value]))
            return _tensor_date_axis(value, axis_of)

        sources = inputs.intersection(axes) | {self.extent}
        depends, ordered = _date_axis_proof(
            sources,
            inputs,
            inputs,
            self.length,
            temporal_inputs=shifts,
            registered_axes=axes,
            history=True,
            purpose="report",
        )

        @cache
        def full_axis(value: Variable) -> int | None:
            # Slicing can preserve the axis number but shorten the window.
            # Only fold shapes whose complete row order has been proved.
            if ordered(value):
                return axis_of(value)
            node = value.owner
            if node is not None and isinstance(node.op, (Index, Subtensor)):
                axis = full_axis(node.inputs[0])
                if axis is not None and self._slice(node, axis, full_axis) == slice(
                    0, self.length, 1
                ):
                    return axis_of(value)
            return None

        # Propagate the axis only through previously proved shifts, so
        # successive unnamed gathers also have a well-defined input axis.
        for node in toposort(candidates, blockers=inputs):
            # Inspect wrapped expressions at their actual operands. Only
            # rebuild descendants of wrappers; leave the fitted graph intact.
            if isinstance(node.op, OpFromGraph) and not isinstance(node.op, SymbolicOp):
                values = node.op.fgraph.bind([expanded.get(v, v) for v in node.inputs])
                expanded.update(zip(node.outputs, values, strict=True))
                continue
            if expanded:
                if any(v in expanded for v in node.inputs):
                    clone = node.clone_with_new_inputs(
                        [expanded.get(v, v) for v in node.inputs]
                    )
                    expanded.update(zip(node.outputs, clone.outputs, strict=True))
                continue
            if isinstance(node.op, Blockwise):
                # A contraction can mix dates into a new row axis. A known
                # shift on a separate report cannot certify this operation.
                for item, signature in zip(
                    node.inputs, node.op.inputs_sig, strict=True
                ):
                    axis = axis_of(item)
                    if axis is None or axis < item.ndim - len(signature):
                        continue
                    dimension = signature[axis - item.ndim]
                    for output, result in zip(
                        node.outputs, node.op.outputs_sig, strict=True
                    ):
                        if dimension not in result:
                            unsafe.add(output)
                continue
            if isinstance(node.op, Scan) and node.op.info.tap_array:
                # A recurrent sequence is a separate temporal boundary even
                # if a different publication contains an identifiable gather.
                sequences = node.op.outer_seqs(node.inputs)
                if sequences and any(depends(seq) for seq in sequences):
                    source = self._scan_source(node, sequences, full_axis, sources)
                    ordered_outputs = node.op.outer_nitsot_outs(node.outputs)
                    for output in node.outputs:
                        if source is None or output not in ordered_outputs:
                            unsafe.add(output)
                        else:
                            shifts[output] = source
                continue
            masked = node.op == pt.switch
            if not masked and not isinstance(
                node.op, (Index, AdvancedSubtensor, Concat, Join, IncSubtensor)
            ):
                continue
            source = self._shift_input(node, full_axis, depends)
            if source is not None:
                shifts[node.outputs[0]] = source
                axis = cast(int, axis_of(source))
                if not masked and self._other_indices_depend(node, axis, depends):
                    unsafe.add(node.outputs[0])

        if expanded:
            reports = {v: expanded.get(v, v) for v in candidates}
            inner_steps = self.reports(
                set(reports.values()),
                inputs,
                {expanded.get(v, v): axis for v, axis in axes.items()},
                expanded.get(returned, returned),
            )
            return {
                v: inner_steps[inner]
                for v, inner in reports.items()
                if inner in inner_steps
            }

        # Requiring a prefix and being safe to trim are separate questions.
        # A dependent station selector, for instance, invalidates the latter
        # even when the gather on date is a genuine bounded delay.
        steps: dict[Variable, bool] = {}
        if shifts or unsafe:
            # Stop each path at the preceding publication. Scaling a named
            # lag is not another lag, but applying a second gather is.
            boundaries = sources | candidates
            for value in candidates:
                if value in sources:
                    continue
                boundaries.remove(value)
                for item in ancestors([value], blockers=boundaries):
                    if item in unsafe:
                        steps[value] = False
                        break
                    if item in shifts and item not in boundaries:
                        steps[value] = ordered(value)
                        if not unsafe or not steps[value]:
                            break
                boundaries.add(value)
        # Once a step has been identified, require positive evidence for
        # other steps too. An unordered return can be a report of position,
        # scale or rank rather than another kernel.
        if not steps:
            # A declared lookback requires a prefix, but cannot prove order.
            # Enforce the same proof for a lone return and a sibling report:
            # stripping the prefix after a reversal would relabel past rows.
            if returned in candidates and not ordered(returned):
                candidates = candidates.intersection(
                    ancestors([returned], blockers=inputs)
                )
            for value in candidates:
                if depends(value) and not ordered(value):
                    steps[value] = False
        return steps

    def _scan_source(
        self,
        node: Apply,
        sequences: list[Variable],
        axis_of: Callable[[Variable], int | None],
        sources: set[Variable],
    ) -> Variable | None:
        """Prove a full, forward sequence for a declared recurrent operation."""
        steps = node.inputs[0]
        if (
            len(sequences) != 1
            or cast(Scan, node.op).info.as_while
            or self._position(steps, axis_of) != self.length
        ):
            return None
        # Scan inserts full-length slices for the taps and step count.
        # Neither an explicitly reversed sequence nor a partial tap is full.
        source = sequences[0]
        while source.owner is not None and isinstance(source.owner.op, Subtensor):
            if len(source.owner.op.idx_list) != 1 or self._slice(
                source.owner, 0, axis_of
            ) != slice(0, self.length, 1):
                return None
            source = source.owner.inputs[0]
        if axis_of(source) != 0:
            return None
        # State initialization and non-sequences cannot import observations
        # outside the ordered sequence. The step count sizes the buffers.
        if any(
            value is not steps and value in sources
            for value in ancestors(node.inputs[2:], blockers=sources | {steps})
        ):
            return None
        return source

    @staticmethod
    def _other_indices_depend(
        node: Apply, axis: int, depends: Callable[[Variable], bool]
    ) -> bool:
        """Check selectors on the remaining axes independently of a time shift."""
        if isinstance(node.op, (Concat, Join, IncSubtensor)):
            tail = (
                node.inputs[1] if isinstance(node.op, IncSubtensor) else node.inputs[-1]
            )
            if _LagTrace._other_indices_depend(cast(Apply, tail.owner), axis, depends):
                return True
            if not isinstance(node.op, IncSubtensor):
                return False
        if isinstance(node.op, Index):
            slots = {axis}
        else:
            slot = node.op.idx_list[axis]
            slots = (
                {slot.start, slot.stop, slot.step}
                if isinstance(slot, slice)
                else {slot}
            )
        offset = 2 if isinstance(node.op, IncSubtensor) else 1
        return any(
            i not in slots
            and (Dim.DATE in getattr(index, "dims", ()) or depends(index))
            for i, index in enumerate(node.inputs[offset:])
        )

    def _shift_input(
        self,
        owner: Apply,
        axis_of: Callable[[Variable], int | None],
        depends: Callable[[Variable], bool],
    ) -> Variable | None:
        first, *rest = owner.inputs
        op = owner.op
        if isinstance(op, (Index, AdvancedSubtensor)):
            axis = axis_of(first)
            if axis is None:
                return None
            if isinstance(op, Index):
                slot = axis
            elif axis < len(op.idx_list) and isinstance(op.idx_list[axis], int):
                slot = op.idx_list[axis]
            else:
                return None
            if slot < len(rest) and self._delays(rest[slot], axis_of):
                return first
            return None

        # A conditional can replace the wrapped part of a rotation with
        # independent padding. Prove the mask from the extent, never data.
        guard = None
        if op == pt.switch:
            yes, no = rest
            keep = depends(yes)
            if keep == depends(no):
                return None
            joined = (yes if keep else no).owner
            if joined is None:
                return None
            if isinstance(joined.op, AdvancedSubtensor):
                # Negative indices may wrap at the start of a gather. Only
                # disregard those rows when independent padding masks them.
                original = joined.inputs[0]
                axis = axis_of(original)
                if axis is None or axis >= len(joined.op.idx_list):
                    return None
                slot = joined.op.idx_list[axis]
                mask_values = self._position(first, axis_of)
                if (
                    not isinstance(slot, int)
                    or mask_values is None
                    or mask_values.ndim != original.ndim
                    or mask_values.size != self.length
                    or mask_values.shape[axis] != self.length
                    or _shift_axis(joined.outputs[0], axis) != axis
                    or self._other_indices_depend(joined, axis, depends)
                    or not self._delays(
                        joined.inputs[1 + slot],
                        axis_of,
                        mask_values.reshape(-1) == keep,
                    )
                ):
                    return None
                return original
            if not isinstance(joined.op, Join) or len(joined.inputs) != 2:
                return None
            guard = first, keep
            owner = joined
            op = owner.op
            first = owner.inputs[0]

        # A padded shift of k rows ends with the original first n-k rows.
        # Its initial conditions must not wrap future values into the past.
        write = isinstance(op, IncSubtensor)
        tail = (owner.inputs[1] if write else owner.inputs[-1]).owner
        if tail is None or not isinstance(tail.op, (Index, Subtensor)):
            return None
        original = tail.inputs[0]
        axis = axis_of(original)
        if axis is None:
            return None
        if isinstance(op, Concat):
            if op.dim != Dim.DATE:
                return None
        elif not write and op.axis != axis:
            return None
        leading = self._slice(tail, axis, axis_of)
        if leading is None or leading.start != 0:
            return None
        width = self.length - leading.stop
        if not 0 < width <= self.rows:
            return None
        if write and self._slice(owner, axis, axis_of) != slice(width, self.length, 1):
            return None
        if guard is not None:
            mask, keep = guard
            prefix = first.owner
            if (
                prefix is None
                or not isinstance(prefix.op, Subtensor)
                or prefix.inputs[0] is not original
                or self._slice(prefix, axis, axis_of)
                != slice(self.length - width, self.length, 1)
                or self._other_indices_depend(owner, axis, depends)
            ):
                return None
            selected = self._position(mask, axis_of)
            if (
                selected is None
                or selected.size != self.length
                or selected.shape[axis] != self.length
                or not np.array_equal(
                    selected.reshape(-1) == keep, np.arange(self.length) >= width
                )
            ):
                return None
            return original

        def operand(item: Variable) -> Variable:
            if item.owner is not None and isinstance(item.owner.op, TensorFromXTensor):
                return item.owner.inputs[0]
            return item

        @cache
        def initial(value: Variable) -> bool:
            if not depends(value) or (write and operand(value) is operand(original)):
                return True
            node = value.owner
            if node is None:
                return False
            if isinstance(node.op, (Index, Subtensor)):
                # Accept only initial rows of the same ordered operand,
                # not a tail, permutation or statistic of the full window.
                return (
                    operand(node.inputs[0]) is operand(original)
                    and (prefix := self._slice(node, axis, axis_of)) is not None
                    and prefix.start == 0
                    and prefix.stop <= width
                    and not self._other_indices_depend(node, axis, depends)
                )
            return isinstance(
                node.op,
                (
                    XElemwise,
                    Elemwise,
                    ViewOp,
                    DeepCopyOp,
                    TensorFromXTensor,
                    XTensorFromTensor,
                ),
            ) and all(initial(item) for item in node.inputs)

        padding = (first,) if write else owner.inputs[:-1]
        return original if all(initial(item) for item in padding) else None

    def _slice(
        self, node: Apply, axis: int, axis_of: Callable[[Variable], int | None]
    ) -> slice | None:
        """Read a unit-step slice, allowing bounds expressed in date-extent arithmetic."""
        offset = 2 if isinstance(node.op, IncSubtensor) else 1
        indices = node.inputs[offset:]
        if isinstance(node.op, Index):
            if axis >= len(indices):
                return None
            index = indices[axis]
            literal = _constant_index_value(index)
            if isinstance(literal, slice):
                if literal.step not in (None, 1):
                    return None
                return slice(*literal.indices(self.length))
            if index.owner is None or not isinstance(index.owner.op, MakeSlice):
                return None
            bounds = index.owner.inputs
        else:
            if axis >= len(node.op.idx_list):
                return None
            slots = node.op.idx_list[axis]
            if not isinstance(slots, slice):
                return None
            bounds = [
                indices[i] if i is not None else None
                for i in (slots.start, slots.stop, slots.step)
            ]
        values: list[int | None] = []
        for bound in bounds:
            if bound is None or (isinstance(bound, Constant) and bound.data is None):
                values.append(None)
            elif (number := self._position(bound, axis_of)) is not None:
                values.append(int(number))
            else:
                return None
        start, stop, step = values
        if step not in (None, 1):
            return None
        return slice(*slice(start, stop, step).indices(self.length))

    def _position(
        self, index: Variable, axis_of: Callable[[Variable], int | None]
    ) -> Any:
        """Fold index arithmetic using only date extents and constants."""
        if (literal := _constant_index_value(index)) is not None:
            return literal
        size = pt.constant(np.int64(self.length))
        sizes = {self.extent: size}
        for value in ancestors([index], blockers=[self.extent]):
            extent = _shape_axis(value)
            if extent is not None and axis_of(extent[0]) == extent[1]:
                sizes[value] = size
        if any(
            item.owner is None and item not in sizes and not isinstance(item, Constant)
            for item in ancestors([index], blockers=sizes)
        ):
            return None
        tensor = (
            index.values
            if isinstance(index, XTensorVariable)
            else pt.as_tensor_variable(index)
        )
        (folded,) = rewrite_graph(
            clone_replace([tensor], replace=sizes, rebuild_strict=False),
            include=("lower_xtensor", "canonicalize"),
        )
        return _constant_index_value(folded)

    def _delays(
        self,
        index: Variable,
        axis_of: Callable[[Variable], int | None],
        active: np.ndarray | None = None,
    ) -> bool:
        """Prove that a position vector only reads current or bounded earlier rows."""
        length = self.length
        if getattr(index, "ndim", None) != 1 or np.dtype(index.dtype).kind not in "iu":
            return False
        positions = self._position(index, axis_of)
        if positions is None or positions.shape != (length,):
            return False
        if int(positions.min()) < -length or int(positions.max()) >= length:
            return False
        rows = np.arange(length)
        offsets = rows - (positions.astype(np.intp, copy=False) % length)
        if active is not None:
            offsets = offsets[active]
            if not offsets.size or not np.array_equal(active, rows >= offsets.max()):
                return False
        return bool(offsets.min() >= 0 and 0 < offsets.max() <= self.rows)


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
    if isinstance(op, Subtensor):
        axis = axis_of(owner.inputs[0])
        if axis is None or (
            axis < len(op.idx_list) and not isinstance(op.idx_list[axis], slice)
        ):
            return None
        return axis - sum(not isinstance(index, slice) for index in op.idx_list[:axis])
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
    temporal_inputs: Mapping[Variable, Variable] | None = None,
    registered_axes: Mapping[Variable, int | None] | None = None,
    history: bool = False,
    purpose: Literal["score", "report"] = "score",
) -> tuple[Callable[[Variable], bool], Callable[[Variable], bool]]:
    """Track date dependence and order for scoring or reporting."""
    has_fixed_shape = _fixed_shape_proof(boundaries)

    @cache
    def depends_on_dates(value: Variable) -> bool:
        if value in sources:
            return True
        owner = value.owner
        if value in blockers or owner is None:
            return False
        # Optimizer plans specify their combined shape explicitly. In a
        # forecast, adding another output can add a prefix, so the date
        # extent is not an invariant numerical factor for a report.
        if isinstance(owner.op, (Shape, Shape_i)) and has_fixed_shape(owner.inputs[0]):
            if purpose != "report":
                return False
            axis = tensor_date_axis(owner.inputs[0])
            if axis is None:
                # A broadcast outer product can have multiple dated axes.
                # Failure to prove a unique axis is not proof of independence.
                return depends_on_dates(owner.inputs[0])
            return isinstance(owner.op, Shape) or owner.op.i == axis
        if purpose == "report" and (extent := _shape_axis(value)) is not None:
            original, index = extent
            if has_fixed_shape(original):
                axis = tensor_date_axis(original)
                if axis is None:
                    return depends_on_dates(original)
                return axis == index
        return any(depends_on_dates(item) for item in owner.inputs)

    @cache
    def expanded(node: Apply) -> list[Variable]:
        # Prove order on the actual inner expression, not just its output shape.
        # This lets normalizations preserve a window but never excuses a reversal.
        return cast(SymbolicOp, node.op).fgraph.bind(node.inputs)

    @cache
    def tensor_date_axis(value: Variable) -> int | None:
        if (
            value in sources
            and registered_axes is not None
            and value in registered_axes
        ):
            return registered_axes[value]
        if temporal_inputs is not None and value in temporal_inputs:
            return _shift_axis(value, tensor_date_axis(temporal_inputs[value]))
        if value.owner is not None and isinstance(value.owner.op, SymbolicOp):
            return tensor_date_axis(expanded(value.owner)[cast(int, value.index)])
        return _tensor_date_axis(value, tensor_date_axis)

    @cache
    def tensor_preserves_dates(value: Variable, axis: int) -> bool:
        if value in sources:
            return tensor_date_axis(value) == axis
        if tensor_date_axis(value) != axis or value.owner is None:
            return False
        if temporal_inputs is not None and value in temporal_inputs:
            original = temporal_inputs[value]
            original_axis = tensor_date_axis(original)
            return original_axis is not None and tensor_preserves_dates(
                original, original_axis
            )
        owner = value.owner
        op = owner.op
        if isinstance(op, SymbolicOp):
            return tensor_preserves_dates(expanded(owner)[cast(int, value.index)], axis)
        if isinstance(op, TensorFromXTensor):
            return preserves_dates(owner.inputs[0])
        if isinstance(op, Subtensor):
            original = owner.inputs[0]
            original_axis = tensor_date_axis(original)
            return (
                original_axis is not None
                and (
                    original_axis >= len(op.idx_list)
                    or op.idx_list[original_axis] == slice(None)
                )
                and not any(depends_on_dates(index) for index in owner.inputs[1:])
                and tensor_preserves_dates(original, original_axis)
            )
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
                    if history and depends_on_dates(item):
                        return False
                    continue
                if tensor_preserves_dates(item, original_axis):
                    ordered = True
                elif getattr(item.type, "shape", ())[original_axis] != 1 or (
                    history and depends_on_dates(item)
                ):
                    return False
            return ordered
        return False

    @cache
    def preserves_dates(value: Variable) -> bool:
        if value in sources:
            return True
        if not isinstance(value, XTensorVariable):
            # A tensor's debug name is not a PyMC registration. Only
            # unregistered intermediates may inherit a proven input axis.
            if registered_axes is not None and value in registered_axes:
                axis = registered_axes[value]
            elif purpose == "report":
                axis = tensor_date_axis(value)
            else:
                return False
            return axis is not None and tensor_preserves_dates(value, axis)
        if Dim.DATE not in value.dims:
            return False
        if temporal_inputs is not None and value in temporal_inputs:
            return preserves_dates(temporal_inputs[value])
        owner = value.owner
        if owner is None:
            return False
        if isinstance(owner.op, XTensorFromTensor):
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
