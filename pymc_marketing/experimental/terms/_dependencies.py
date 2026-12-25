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
from numbers import Integral
from typing import Any

from pymc_marketing.experimental.terms import _inspection
from pymc_marketing.terms import Data, Equation, ModelTerm, Product, Ref, Sum
from pymc_marketing.terms._graph import Binding, _children, _symbolic_children, walk

_SYMBOLIC = (ModelTerm, Sum, Product)
_BRANCHES = (*_SYMBOLIC, Mapping, tuple, list)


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
        self._data: dict[str, Data] = {}
        for node in walk(roots):
            if isinstance(node, Data):
                # Separate Data declarations of the same raw name share one container.
                self._data.setdefault(node.var_name, node)

    def target(self, ref: Ref) -> ModelTerm | None:
        """Return a declared target, leaving other names to PyMC's lookup."""
        declared = self._terms.get(ref.name)
        return declared if declared is not None else self._data.get(ref.name)

    def _edges(self, node: Any) -> tuple[Any, ...]:
        if isinstance(node, Ref):
            target = self.target(node)
            if target is None:
                target = self.artifacts.get(node.name)
            return () if target is None else (target,)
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

        active = {id(roots)}
        visited: set[int] = set()
        stack = [frame(roots)]
        while stack:
            node, children, remaining = stack[-1]
            for child in remaining:
                if not isinstance(child, _BRANCHES):
                    continue
                key = id(child)
                if key in active:
                    raise ValueError("Cycle detected in equation dependencies.")
                if key not in visited:
                    active.add(key)
                    stack.append(frame(child))
                    break
            else:
                stack.pop()
                key = id(node)
                active.remove(key)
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
        return totals.get(id(roots), 0)
