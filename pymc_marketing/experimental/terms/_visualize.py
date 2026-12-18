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
from typing import TYPE_CHECKING, Literal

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
from pymc_marketing.terms._media import MediaTransform

if TYPE_CHECKING:
    import graphviz

    from pymc_marketing.experimental.terms._scm import SCM


def _term_label(term: ModelTerm | Sum | Product) -> str:
    label = type(term).__name__
    if isinstance(term, Named):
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

    # Each node contributes either itself or the visible sources feeding its collapsed expression.
    frontier: dict[int, dict[str, None]] = {}
    dependencies = scm._dependencies()
    for node in dependencies.walk(
        scm.equations, stop=lambda term: id(term) in held_ids
    ):
        key = id(node)
        if isinstance(node, Data):
            frontier[key] = {data_node(node.var_name): None}
            continue

        sources: dict[str, None] = {}
        held = key in held_ids
        if not held:
            for child in dependencies.children(node):
                sources.update(frontier[id(child)])
            if isinstance(node, ModelTerm):
                sources.update((data_node(name), None) for name in node.data_vars)

        if isinstance(node, Dot):
            coefficient = add_node(node.name or "unnamed coefficient", shape="ellipse")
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
        elif isinstance(node, Parameter):
            target = add_node(node.name, shape="ellipse")
        elif isinstance(node, Ref):
            if dependencies.target(node) is not None:
                # A resolved reference is the same expression, not a second variable.
                frontier[key] = sources
                continue
            target = add_node(
                f"{node.name}\nreference", shape="ellipse", style="dashed"
            )
        elif level == "term":
            target = add_node(_term_label(node), shape="box")
        else:
            frontier[key] = sources
            continue

        for source in sources:
            diagram.edge(source, target)
        frontier[key] = {target: None}

    return diagram
