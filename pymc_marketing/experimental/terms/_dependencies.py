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
"""Follow symbolic dependencies and declared references within an SCM."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cache
from graphlib import TopologicalSorter
from numbers import Integral
from typing import TYPE_CHECKING, Any

from pytensor.graph.basic import Variable
from pytensor.graph.traversal import ancestors

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.terms import Data, Equation, ModelTerm, Product, Ref, Sum
from pymc_marketing.terms._graph import (
    Binding,
    BuildContext,
    GraphTerm,
    _children,
    _symbolic_children,
    walk,
)
from pymc_marketing.terms.gp import GPDataTerm

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._context import SCMContext


_SYMBOLIC = (ModelTerm, Sum, Product)
_BRANCHES = (*_SYMBOLIC, Mapping, tuple, list)


class _RegisteredInput(GraphTerm):
    """Replay a shared container's registration, without its consuming expression."""

    def __init__(
        self,
        registered: str,
        owner: ModelTerm,
        sources: tuple[ModelTerm, ...],
        callbacks: Mapping[int, ModelTerm],
        shared: bool,
    ) -> None:
        self.registered = registered
        self.owner = owner
        self.sources = sources
        self.callbacks = callbacks
        self.shared = shared

    def dependencies(self) -> tuple[ModelTerm, ...]:
        """Keep the upstream declarations used to register this input."""
        return self.sources

    @property
    def data_vars(self) -> tuple[str, ...]:
        # A nested registration is replayed even if only an outer name
        # was selected. Do not include children used only by create_variable.
        if not self.callbacks:
            return self.owner.data_vars
        return _inspection._input_names((self.owner, *self.callbacks.values()))

    def _build(self, context: BuildContext) -> Any:
        if self.registered not in context.model.named_vars:
            for source in self.sources:
                context.build(source)
            if id(self.owner) not in context._registration_datasets:
                dataset = context._registration_dataset(self)
                context._registration_datasets[id(self.owner)] = dataset
                for child in self.callbacks:
                    context._registration_datasets.setdefault(child, dataset)
            context._register(self.owner)
        # A separate Data declaration may have established at fit time
        # that a later Dot can safely share this registered container.
        if self.shared:
            return context.data(self.registered)
        return context.model[self.registered]


def _path_history(
    outputs: list[Variable],
    lags: dict[Variable, tuple[int, int]],
    blocked: set[Variable],
) -> int:
    """Count each declaration once on each path, including paths joining mid-kernel."""
    boundaries = blocked.union(lags)

    def preceding(values: Iterable[Variable]) -> Iterator[Variable]:
        # Collapse ordinary operations between consecutive lookback boundaries.
        return (v for v in ancestors(values, blockers=boundaries) if v in lags)

    @cache
    def parents(source: Variable) -> tuple[Variable, ...]:
        if source in blocked or source.owner is None:
            return ()
        return tuple(preceding(source.owner.inputs))

    # In a cascade with bypasses, remembering every downstream choice
    # creates exponentially many states. Only retain a paid declaration if
    # there is another publication of it somewhere upstream of this step.
    upstream: dict[Variable, int] = {}
    if any(marker for _, marker in lags.values()):
        graph = TopologicalSorter({source: parents(source) for source in lags})
        for source in graph.static_order():
            mask = 0
            for parent in parents(source):
                mask |= lags[parent][1] | upstream[parent]
            upstream[source] = mask

    # Only declarations with multiple publications need a bit. A path that
    # reaches an earlier stage has paid for it; a different incoming branch
    # still pays its own lookback, even at the same merge.
    pending = [(value, 0, 0) for value in preceding(outputs)]
    reached: dict[tuple[Variable, int], int] = {}
    longest = 0
    while pending:
        source, paid, distance = pending.pop()
        rows, marker = lags[source]
        if not paid & marker:
            distance += rows
            paid |= marker
        if paid:
            paid &= upstream[source]
        key = source, paid
        if reached.get(key, -1) >= distance:
            continue
        reached[key] = distance
        longest = max(longest, distance)
        pending.extend((parent, paid, distance) for parent in parents(source))
    return longest


class Dependencies:
    """Resolve named declarations and traverse their effective dependencies.

    Parameters
    ----------
    roots : tuple of Equation
        Equations from which to collect declarations.
    bindings : mapping
        Effective equation bindings keyed by identity.
    """

    def __init__(
        self, roots: tuple[Equation, ...], bindings: Mapping[int, Binding]
    ) -> None:
        self._terms = _inspection.terms(roots, bindings)
        self.artifacts: dict[str, ModelTerm] = {}
        self._fitted: SCMContext | None = None
        self._data: dict[str, GraphTerm] = {}
        for node in walk(roots):
            if isinstance(node, Data):
                # Separate Data declarations of the same raw name share one container.
                self._data.setdefault(node.var_name, node)

    def register_raw(self, name: str) -> None:
        """Resolve a raw reference on demand, in the current build's dataset."""
        if name not in self._data:
            self._data[name] = Data(name)

    def register_inputs(self, fitted: SCMContext) -> None:
        """Expose raw containers separately from the expressions that consume them."""
        self._fitted = fitted
        for name in fitted.data_variables:
            self.register_raw(name)
        # A parent can publish a container before invoking a child callback.
        # Callback completion order then reverses the actual dependency.
        for variable in fitted.model.data_vars:
            name = str(variable.name)
            owner = fitted.data_registrations.get(name)
            # GP indices have their own fitted anchor and replay protocol.
            if owner is not None and not isinstance(owner, GPDataTerm):
                self._data[name] = _RegisteredInput(
                    name,
                    owner,
                    self._sources(owner),
                    fitted.registration_children.get(id(owner), {}),
                    shared=name in fitted.data_variables,
                )

    def input_nodes(self, containers: Iterable[Variable]) -> Iterator[Any]:
        """Resolve active raw containers to their registration and upstream inputs."""
        names = sorted(str(value.name) for value in containers)
        return self.walk(
            tuple(self._data[name] for name in names if name in self._data),
            # Equations contribute their effective value. Their mechanisms
            # are selected separately by the prediction or scoring policy.
            stop=lambda node: isinstance(node, Equation),
        )

    def registration_ancestry(
        self,
        nodes: tuple[Any, ...],
        blockers: set[Variable],
        *,
        origin: SCMContext | None = None,
    ) -> set[Variable]:
        """Recover the symbolic paths severed by eager data registration."""
        fitted = self._fitted
        if fitted is None or not fitted.registration_terms:
            return set()
        roots = {
            value
            for node in nodes
            if isinstance(node, _RegisteredInput)
            for key in (id(node.owner), *node.callbacks)
            for value in fitted.registration_terms.get(key, ())
        }
        if not roots:
            return set()
        reached = set(ancestors(roots, blockers=blockers))
        for node in nodes:
            source = (
                origin
                if origin is not None and id(node) in origin.variables
                else fitted
            )
            if any(value in reached for value in source.temporal_sources(node)):
                raise ValueError(
                    "A data registration cannot materialize a temporal dependency. "
                    "Register raw inputs and apply the temporal operation symbolically in create_variable."
                )
        return reached

    def _sources(self, node: Any) -> tuple[ModelTerm, ...]:
        if self._fitted is None:
            return ()
        existing = tuple(
            self._data[name]
            for name in self._fitted.registration_inputs.get(id(node), ())
            if name in self._data
        )
        # A fresh scoring callback may consume a registration from the
        # fitted graph, not a local publication of the same name.
        callbacks = self._fitted.registration_children.get(id(node), {})
        borrowed = tuple(
            child for child in callbacks.values() if isinstance(child, _RegisteredInput)
        )
        eager = tuple(
            source
            for key in (id(node), *callbacks)
            for source in self._fitted.registration_terms.get(key, {}).values()
        )
        return existing + borrowed + eager

    def registration_symbols(self, term: ModelTerm) -> dict[str, Variable] | None:
        """Return non-data names consulted by this registration at fit time."""
        if self._fitted is None:
            return None
        return self._fitted.registration_symbols.get(id(term))

    def target(self, ref: Ref) -> ModelTerm | None:
        """Return a declared target, leaving other names to PyMC's lookup."""
        declared = self._terms.get(ref.name)
        return declared if declared is not None else self._data.get(ref.name)

    def _edges(self, node: Any) -> tuple[Any, ...]:
        if isinstance(node, Data):
            registered = self._data.get(node.var_name)
            if isinstance(registered, _RegisteredInput):
                return (registered,)
        if isinstance(node, Ref):
            target = self.target(node)
            if target is None:
                target = self.artifacts.get(node.name)
            return () if target is None else (target,)
        if isinstance(node, ModelTerm) and (sources := self._sources(node)):
            return (*_children(node), *sources)
        return _children(node)

    def children(self, node: Any) -> Iterable[Any]:
        """Yield the direct symbolic dependencies, flattening expression containers."""
        return _symbolic_children(self._edges(node))

    def _postorder(
        self, roots: Any, stop: Callable[[Any], bool] | None
    ) -> Iterator[tuple[Any, tuple[Any, ...]]]:
        if not isinstance(roots, _BRANCHES):
            return

        def frame(node: Any) -> tuple[Any, tuple[Any, ...], Iterator[Any]]:
            children = () if stop is not None and stop(node) else self._edges(node)
            return node, children, iter(children)

        active = {id(roots): 0}
        visited: set[int] = set()
        stack = [frame(roots)]
        while stack:
            node, children, remaining = stack[-1]
            for child in remaining:
                if not isinstance(child, _BRANCHES):
                    continue
                key = id(child)
                if key in active:
                    # Retain the Ref itself for replay, stopping only at the
                    # inferred back-edge to an already active builder.
                    if any(
                        isinstance(parent, Ref) and self.target(parent) is None
                        for parent, _, _ in stack[active[key] :]
                    ):
                        continue
                    raise ValueError("Cycle detected in equation dependencies.")
                if key not in visited:
                    active[key] = len(stack)
                    stack.append(frame(child))
                    break
            else:
                stack.pop()
                key = id(node)
                del active[key]
                visited.add(key)
                yield node, children

    def walk(
        self, roots: Any, stop: Callable[[Any], bool] | None = None
    ) -> Iterator[Any]:
        """Yield symbolic nodes once by identity, in dependency-first order.

        Keep each symbolic node matched by ``stop`` but do not follow its dependencies.
        """
        for node, _ in self._postorder(roots, stop):
            if isinstance(node, _SYMBOLIC):
                yield node

    def lookback(self, roots: Any, stop: Callable[[Any], bool] | None = None) -> int:
        """Return the largest sum of declared lookbacks along one dependency path.

        A cut removes upstream requirements without changing the cut node's own lag.
        """
        totals: dict[int, int] = {}
        fitted = self._fitted
        lags: dict[Variable, tuple[int, int]] = {}
        next_marker = 1
        blocked: set[Variable] = set()
        for node, children in self._postorder(roots, stop):
            own = (
                getattr(node, "required_history", 0)
                if isinstance(node, _SYMBOLIC)
                else 0
            )
            if isinstance(own, bool) or not isinstance(own, Integral) or own < 0:
                raise ValueError("Term required_history must be a nonnegative integer.")
            upstream = max((totals.get(id(child), 0) for child in children), default=0)
            totals[id(node)] = int(own) + upstream
            if fitted is None:
                continue
            value = fitted.variables.get(id(node))
            if isinstance(value, Variable):
                if own:
                    sources = fitted.history_sources(node)
                    marker = 0
                    if len(sources) > 1:
                        marker = next_marker
                        next_marker <<= 1
                    for source in sources:
                        lags[source] = int(own), marker
                if stop is not None and stop(node):
                    blocked.add(value)

        declared = totals.get(id(roots), 0)
        if fitted is None or not lags:
            return declared
        # After building, count actual paths even without an explicit Ref.
        # Building a child does not mean its value feeds the parent's lag.
        outputs = []
        for root in roots:
            value = (
                fitted.model.named_vars.get(root.name)
                if isinstance(root, Ref)
                else fitted.variables.get(id(root))
            )
            if not isinstance(value, Variable):
                return declared
            outputs.append(value)
        if stop is None:
            # Model inspection covers every declared path, including lags
            # published separately from an equation's pointwise return.
            outputs.extend(lags)
        return _path_history(outputs, lags, blocked)
