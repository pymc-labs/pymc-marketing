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
"""Capture value-only Transform expressions for private fitted model replay."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from typing import cast

from pytensor.basic import as_symbolic
from pytensor.compile.builders import OpFromGraph, SymbolicOp
from pytensor.compile.ops import FromFunctionOp
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import (
    Constant,
    Variable,
    clone_get_equiv,
    equal_computations,
)
from pytensor.graph.op import HasMultipleInnerGraph, Op
from pytensor.graph.rewriting import rewrite_graph
from pytensor.graph.traversal import graph_inputs, toposort
from pytensor.scalar.basic import ScalarType
from pytensor.scan.op import Scan
from pytensor.tensor.random.op import RNGConsumerOp
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.type import TensorType
from pytensor.tensor.type_other import NoneTypeT, SliceType
from pytensor.xtensor.type import XTensorType

from pymc_marketing import terms
from pymc_marketing.serialization import SerializationError


def _check_op(op: Op, *, wrapped: bool = False) -> None:
    if isinstance(op, RNGConsumerOp):
        raise ValueError(
            f"Cannot freeze Transform: random operation {op} uses RNG state."
        )
    if (
        not type(op).__module__.startswith("pytensor.")
        or isinstance(op, FromFunctionOp)
        or op.destroy_map
        or (
            isinstance(op, OpFromGraph)
            and (
                op.pullback_overrides is not None
                or op.pushforward_overrides is not None
            )
        )
        or (
            isinstance(op, HasMultipleInnerGraph)
            and not isinstance(op, SymbolicOp)
            and (wrapped or not isinstance(op, (OpFromGraph, Scan)))
        )
    ):
        raise ValueError(
            f"Cannot freeze Transform: operation {op} is opaque, stateful or has custom derivatives."
        )
    if isinstance(op, SymbolicOp):
        # Native SymbolicOps (e.g. softmax) construct an immutable inner graph
        # from input types. Only allow the same value-only operations inside.
        for node in toposort(op.inner_outputs, blockers=op.inner_inputs):
            _check_op(node.op, wrapped=True)
    for attr in ("core_op", "scalar_op", "binary_op"):
        inner = getattr(op, attr, None)
        if isinstance(inner, Op):
            _check_op(inner, wrapped=True)


def _capture(func: Callable, placeholder: Variable) -> Variable:
    try:
        output = as_symbolic(func(placeholder))
    except (TypeError, ValueError, AttributeError, NotImplementedError) as err:
        raise ValueError(
            "Cannot freeze Transform: callable must build an expression from a symbolic input."
        ) from err
    return _detach([placeholder], [output])[0]


def _detach(
    inputs: list[Variable],
    outputs: list[Variable],
    *,
    non_sequences: dict[Variable, Variable] | None = None,
) -> list[Variable]:
    """Clone a value graph with owned constants, including those inside nested operations."""
    memo = {var: var for var in inputs}
    for leaf in graph_inputs(outputs, blockers=inputs):
        if leaf in memo:
            continue
        if isinstance(leaf.type, RandomType):
            raise ValueError(
                "Cannot freeze Transform: expression depends on RNG state."
            )
        if isinstance(leaf, SharedVariable):
            raise ValueError(
                f"Cannot freeze Transform: expression depends on shared variable {leaf}."
            )
        if not isinstance(leaf, Constant):
            raise ValueError(
                f"Cannot freeze Transform: expression depends on external graph input {leaf}."
            )
        if not isinstance(
            leaf.type, (TensorType, XTensorType, ScalarType, NoneTypeT, SliceType)
        ):
            raise ValueError(
                f"Cannot freeze Transform: unsupported constant type {leaf.type}."
            )
        owned = leaf.type.make_constant(deepcopy(leaf.data), name=leaf.name)
        if non_sequences is not None and isinstance(
            leaf.type, (TensorType, XTensorType)
        ):
            # PyTensor interns frozen inner graphs by value. Re-freezing with
            # equal constants can retain the original caller-owned array.
            memo[leaf] = leaf.type()
            non_sequences[memo[leaf]] = owned
        else:
            memo[leaf] = owned

    for node in toposort(outputs, blockers=inputs):
        op = node.op
        _check_op(op)
        args = [memo[var] for var in node.inputs]
        if isinstance(op, Scan):
            graph = op.fgraph.unfreeze()
            constants: dict[Variable, Variable] = {}
            body = _detach(graph.inputs, graph.outputs, non_sequences=constants)
            scan = Scan(
                [*graph.inputs, *constants],
                body,
                replace(op.info, n_non_seqs=op.info.n_non_seqs + len(constants)),
                mode=op.mode,
                name=op.name,
                truncate_gradient=op.truncate_gradient,
                allow_gc=op.allow_gc,
            )
            result = scan.make_node(*args, *constants.values()).outputs
        elif isinstance(op, OpFromGraph) and not isinstance(op, SymbolicOp):
            # Inline pure subexpressions (including einsum) at their actual
            # inputs. Native SymbolicOps retain their analytical derivatives.
            result = _detach(args, op.fgraph.bind(args), non_sequences=non_sequences)
        else:
            result = node.clone_with_new_inputs(args).outputs
        memo.update(zip(node.outputs, result, strict=True))
    return [memo[var] for var in outputs]


class FrozenTransform:
    """Capture a callable once and substitute new inputs into its value graph.

    Parameters
    ----------
    func : Callable
        Transform applied to a detached symbolic stand-in on the first build.
    """

    def __init__(self, func: Callable) -> None:
        self._func: Callable | None = func
        self._graph: tuple[Variable, Variable] | None = None
        self._name: str | None = None

    def __call__(self, inner: Variable | int | float) -> Variable:
        """Build once, then replay without invoking the original callable."""
        value = as_symbolic(inner)
        if self._graph is None:
            func = cast(Callable, self._func)
            typ = value.type
            if isinstance(typ, XTensorType):
                typ = typ.clone(shape=(None,) * typ.ndim)
            elif isinstance(typ, TensorType):
                typ = typ.clone(
                    shape=tuple(1 if axis else None for axis in typ.broadcastable)
                )
            placeholder = typ()
            output = _capture(func, placeholder)
            try:
                name = terms._func_name(func)
            except SerializationError:
                name = None  # Runtime transforms need not resolve to a recipe.
            self._name = name
            self._graph = (placeholder, output)
            self._func = None
        placeholder, output = self._graph
        # Rebuild nodes when input types specialize to new lengths rather than
        # forcing a prediction value back to the training shape.
        memo = clone_get_equiv(
            [placeholder],
            [output],
            copy_inputs=False,
            memo={placeholder: value},
            strict=False,
        )
        return cast(Variable, memo[output])

    def registered_name(self) -> str:
        """Return the registered recipe name only if it still builds this graph."""
        if self._name is None or self._graph is None:
            raise SerializationError(
                "Frozen Transform is not serializable without a captured registered recipe."
            )
        name = self._name
        func = terms._resolve_func(name)
        placeholder, frozen = self._graph
        fresh = placeholder.type()
        message = f"Registered Transform {name!r} no longer builds the captured graph."
        try:
            current = _capture(func, fresh)
            if frozen.type == current.type:
                if equal_computations([frozen], [current], [placeholder], [fresh]):
                    return name
                # Some native dimension-aware ops only compare by identity.
                lowered = cast(
                    list[Variable],
                    rewrite_graph(
                        [frozen, current], include=("lower_xtensor",), clone=True
                    ),
                )
                if equal_computations(lowered[:1], lowered[1:], [placeholder], [fresh]):
                    return name
        except (
            TypeError,
            ValueError,
            LookupError,
            AttributeError,
            NameError,
            NotImplementedError,
        ) as err:
            raise SerializationError(message) from err
        raise SerializationError(message)
