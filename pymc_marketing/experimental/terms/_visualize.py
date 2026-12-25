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
"""Draw declarative SCM dependencies rather than the compiled PyMC graph."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import count
from typing import TYPE_CHECKING, Any, Literal

from pytensor.graph.traversal import ancestors

from pymc_marketing.experimental.terms._dependencies import (
    Dependencies,
    _RegisteredInput,
)
from pymc_marketing.experimental.terms._selection import bind_producers
from pymc_marketing.terms import (
    Data,
    Dot,
    Equation,
    ModelTerm,
    Named,
    Parameter,
    Product,
    Ref,
    Sum,
    SumOver,
    Transform,
)
from pymc_marketing.terms._graph import walk
from pymc_marketing.terms._media import MediaTransform

if TYPE_CHECKING:
    import graphviz
    from pytensor.graph.basic import Variable

    from pymc_marketing.experimental.terms._scm import SCM


class _DiagramDependencies(Dependencies):
    """Trace a generated reference to the publication, not its builder's return."""

    def __init__(self, scm: SCM) -> None:
        super().__init__(scm.equations, scm._bindings)
        self.publications: dict[str, tuple[ModelTerm, ...]] = {}
        self.coefficients: dict[str, Ref] = {}
        self._registrations: dict[str, tuple[ModelTerm, ...]] = {}
        self._callbacks: dict[int, tuple[ModelTerm, ...]] = {}
        self._late_inputs: dict[str, set[str]] = {}
        fitted = scm._context
        if fitted is None:
            return
        bind_producers(fitted, self)
        # Replaying a callback requires every input it reads. Drawing a
        # publication only needs the references available at that point.
        if fitted.registration_terms or fitted.registration_reads:
            order = {name: i for i, name in enumerate(fitted.model.named_vars)}
            for name in fitted.data_registrations:
                target = self.target(Ref(name))
                if not isinstance(target, _RegisteredInput):
                    continue
                reads: dict[Variable, int] = {}
                raw: dict[str, int] = {}
                owners: set[int] = set()
                for key in (id(target.owner), *target.callbacks):
                    positions = fitted.registration_reads.get(key, {})
                    for value, position in positions.items():
                        if value in fitted.model.data_vars:
                            label = str(value.name)
                            raw[label] = min(position, raw.get(label, position))
                    for value, owner in fitted.registration_terms.get(key, {}).items():
                        owners.add(id(owner))
                        # For opaque PyMC lookups, only the earliest possible
                        # read is known. A Ref records its actual first read.
                        position = positions.get(value, order[str(value.name)] + 1)
                        reads[value] = min(position, reads.get(value, position))
                # Raw references contribute both a dependency and a callback
                # input. A separately declared column remains independently available.
                late = {
                    label
                    for label, position in raw.items()
                    if position > order[name] and label not in target.owner.data_vars
                }
                if late:
                    # An alias contributes its owner's declared columns as
                    # well as the registered edge. Earlier alias edges still
                    # expose their own inputs through the normal traversal.
                    self._late_inputs[name] = late.union(
                        column
                        for source in target.sources
                        if isinstance(source, _RegisteredInput)
                        and source.registered in late
                        for column in source.data_vars
                        if column not in target.owner.data_vars and column not in raw
                    )
                if not reads and not late:
                    continue
                sources = [
                    source for source in target.sources if id(source) not in owners
                ]
                # The callback as a whole sees all its reads. A registration
                # it publishes partway through sees only preceding reads.
                refs = [
                    (Ref(str(value.name)), position)
                    for value, position in reads.items()
                ]
                self._callbacks[id(target.owner)] = (
                    *sources,
                    *(ref for ref, _ in refs),
                )
                self._registrations[name] = (
                    *(
                        source
                        for source in sources
                        if not (isinstance(source, Data) and source.var_name in late)
                        and not (
                            isinstance(source, _RegisteredInput)
                            and source.registered in late
                        )
                    ),
                    *(ref for ref, position in refs if position <= order[name]),
                )
        self.coefficients = {
            name: Ref(name)
            for name, owner in fitted.producers.items()
            if isinstance(owner, Dot) and name == owner.name
        }
        names = {
            node.name
            for node in walk(scm.equations)
            if isinstance(node, Ref)
            and self.target(node) is None
            and node.name in self.artifacts
        }
        names.update(
            source.name
            for sources in self._callbacks.values()
            for source in sources
            if isinstance(source, Ref)
            and self.target(source) is None
            and source.name in self.artifacts
        )
        if not names:
            return
        # Stop at declared boundaries, including equations that can be held.
        # An owner may publish several independent values before using them.
        boundaries: dict[Variable, ModelTerm] = {
            fitted.variables[id(node)]: node
            for node in walk(scm.equations)
            if isinstance(node, (Equation, Parameter, Named, Dot))
            and id(node) in fitted.variables
        }
        for name, coefficient in self.coefficients.items():
            boundaries[fitted.model[name]] = coefficient
        for variable in fitted.model.data_vars:
            source = self.target(Ref(str(variable.name)))
            if source is not None:
                boundaries[variable] = source
        for name in names:
            self.publications[name] = tuple(
                boundaries[value]
                for value in ancestors([fitted.model[name]], blockers=boundaries)
                if value in boundaries
            )

    def inputs(self, node: ModelTerm) -> tuple[str, ...]:
        """Exclude later raw references from an earlier registered output."""
        if isinstance(node, _RegisteredInput) and (
            late := self._late_inputs.get(node.registered)
        ):
            return tuple(name for name in node.data_vars if name not in late)
        return node.data_vars

    def _sources(self, node: Any) -> tuple[ModelTerm, ...]:
        if id(node) in self._callbacks:
            return self._callbacks[id(node)]
        return super()._sources(node)

    def _edges(self, node: Any) -> tuple[Any, ...]:
        if isinstance(node, Ref) and node.name in self.publications:
            return self.publications[node.name]
        if isinstance(node, _RegisteredInput):
            return self._registrations.get(node.registered, node.sources)
        return super()._edges(node)


def _term_label(term: ModelTerm | Sum | Product) -> str:
    label = type(term).__name__
    if isinstance(term, _RegisteredInput):
        label = f"{term.registered}\nregistered input"
    elif isinstance(term, Named):
        label = f"{term.name}\n{label}"
    elif isinstance(term, SumOver):
        label = f"{label}({term.dim})"
    elif isinstance(term, Transform):
        function = getattr(term.func, "__name__", type(term.func).__name__)
        label = f"{label}({function})"
    elif isinstance(term, MediaTransform):
        label = type(term.transformation).__name__
    try:
        lookback = getattr(term, "required_history", 0)
    except ValueError:
        # A temporal operation can be drawable without supporting forecast history.
        return label
    return f"{label}\nlookback: {lookback}" if lookback else label


def graph(
    scm: SCM, level: Literal["equation", "term"], condition_on: Sequence[str]
) -> graphviz.Digraph:
    """Draw the structural dependencies of an SCM.

    Parameters
    ----------
    scm : SCM
        The model to inspect. An unbuilt model uses its declared names.
    level : {"equation", "term"}
        Collapse expression nodes or show the individual operations and wrappers.
    condition_on : sequence of str
        Names or observation variables of built equations to hold fixed.

    Returns
    -------
    graphviz.Digraph
        A directed graph from inputs and parameters to the mechanisms that use them.
    """
    if level not in ("equation", "term"):
        raise ValueError("level must be 'equation' or 'term'.")
    if scm.model is None:
        if condition_on:
            raise RuntimeError("Call build_model before graphing with condition_on.")
        held_ids: set[int] = set()
    else:
        held_names = set(scm._condition_names(condition_on))
        held_ids = {
            key for key, binding in scm._bindings.items() if binding.name in held_names
        }

    try:
        import graphviz
    except ImportError as error:
        raise ImportError(
            "SCM.graph() requires the optional 'graphviz' package. Install it with `pip install graphviz`."
        ) from error

    diagram = graphviz.Digraph(graph_attr={"rankdir": "LR"})
    ids = count()
    data_ids: dict[str, str] = {}

    def add_node(label: str, **attrs: str) -> str:
        # DOT treats colons in edge endpoints as ports. Names belong only in labels.
        key = f"n{next(ids)}"
        label = graphviz.nohtml(graphviz.escape(label).replace("\n", r"\n"))
        diagram.node(key, label=label, **attrs)
        return key

    def data_node(name: str) -> str:
        if name not in data_ids:
            data_ids[name] = add_node(name, shape="note")
        return data_ids[name]

    coefficient_ids: dict[str, str] = {}

    def coefficient_node(name: str) -> str:
        if name not in coefficient_ids:
            coefficient_ids[name] = add_node(name, shape="ellipse")
        return coefficient_ids[name]

    # Each node contributes either itself or the visible sources feeding its collapsed expression.
    frontier: dict[int, dict[str, None]] = {}
    publications: dict[str, dict[str, None]] = {}
    dependencies = _DiagramDependencies(scm)

    for node in dependencies.walk(
        scm.equations, stop=lambda term: id(term) in held_ids
    ):
        key = id(node)
        if isinstance(node, Data):
            frontier[key] = {data_node(node.var_name): None}
            continue
        if isinstance(node, Ref):
            if node.name in dependencies.coefficients:
                frontier[key] = {coefficient_node(node.name): None}
                continue
            if node.name in publications:
                frontier[key] = publications[node.name]
                continue
            if node.name not in dependencies.publications:
                producer = dependencies.target(node)
                if producer is None:
                    target = add_node(
                        f"{node.name}\nreference", shape="ellipse", style="dashed"
                    )
                    frontier[key] = {target: None}
                else:
                    frontier[key] = frontier[id(producer)]
                continue

        sources: dict[str, None] = {}
        held = key in held_ids
        if not held:
            for child in dependencies.children(node):
                sources.update(frontier[id(child)])
            if isinstance(node, ModelTerm):
                sources.update(
                    (data_node(name), None) for name in dependencies.inputs(node)
                )

        if isinstance(node, Dot):
            coefficient = (
                coefficient_node(node.name)
                if node.name
                else add_node("unnamed coefficient", shape="ellipse")
            )
            sources[coefficient] = None

        if isinstance(node, Equation):
            binding = scm._bindings.get(key)
            if binding is None:
                observed = node.observed
                name = node.name or observed or "unnamed equation"
            else:
                name, observed = binding.name, binding.observed
            if held:
                status, style = "held", "dashed"
            elif observed is None:
                status, style = f"{node.likelihood.distribution}, latent", "solid"
            else:
                status, style = f"{node.likelihood.distribution}, observed", "filled"
            if observed is not None and observed != name:
                status = f"{status}: {observed}"
            target = add_node(f"{name}\n{status}", shape="box", style=style)
        elif isinstance(node, Ref):
            if sources and level == "equation":
                publications[node.name] = frontier[key] = sources
                continue
            target = add_node(node.name, shape="ellipse")
            publications[node.name] = {target: None}
        elif isinstance(node, Parameter):
            target = add_node(node.name, shape="ellipse")
        elif level == "term":
            target = add_node(_term_label(node), shape="box")
        else:
            frontier[key] = sources
            continue

        for source in sources:
            diagram.edge(source, target)
        frontier[key] = {target: None}

    return diagram
