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
"""Read SCM declarations and built-model metadata without constructing a graph."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING

from pymc_marketing.terms import Data, Dot, Equation, ModelTerm, Named, Parameter, Ref
from pymc_marketing.terms._graph import Binding, walk

if TYPE_CHECKING:
    import pymc as pm

    from pymc_marketing.experimental.terms._scm import SCM


def _input_names(nodes: Iterable[object]) -> tuple[str, ...]:
    names: dict[str, None] = {}
    for node in nodes:
        if isinstance(node, Data):
            names[node.var_name] = None
        if isinstance(node, ModelTerm):
            for name in node.data_vars:
                names[name] = None
    return tuple(names)


def inputs(roots: tuple[Equation, ...]) -> tuple[str, ...]:
    """List unique raw data names in dependency order, not registered aliases."""
    return _input_names(walk(roots))


def _term_name(term: ModelTerm, binding: Binding | None) -> str | None:
    if isinstance(term, Equation):
        return binding.name if binding is not None else term.name or term.observed
    if isinstance(term, (Named, Parameter)):
        return term.name
    return None


def terms(
    roots: tuple[Equation, ...], bindings: Mapping[int, Binding]
) -> Mapping[str, ModelTerm]:
    """Index user terms by name, raising if distinct objects claim the same name."""
    named: dict[str, ModelTerm] = {}
    for node in walk(roots):
        if not isinstance(node, ModelTerm):
            continue
        name = _term_name(node, bindings.get(id(node)))
        if name is not None:
            if name in named:
                raise ValueError(
                    f"Model variable name {name!r} is owned by two different graph nodes."
                )
            named[name] = node
    return MappingProxyType(named)


def _parameter_names(
    nodes: Iterable[object], model: pm.Model | None
) -> tuple[str, ...]:
    if model is not None:
        return tuple(str(rv.name) for rv in model.free_RVs)

    names: dict[str, None] = {}
    for node in nodes:
        if isinstance(node, (Parameter, Dot)) or (
            isinstance(node, Equation) and node.observed is None
        ):
            if node.name is not None:
                names[node.name] = None
        if isinstance(node, ModelTerm):
            for name in node.sample_vars:
                names[name] = None
    return tuple(names)


def parameters(roots: tuple[Equation, ...], model: pm.Model | None) -> tuple[str, ...]:
    """List declared parameter names, or the actual free RVs of a built model."""
    return _parameter_names(walk(roots), model)


def _deterministic_names(
    nodes: Iterable[object], model: pm.Model | None
) -> tuple[str, ...]:
    if model is not None:
        return tuple(str(variable.name) for variable in model.deterministics)

    names: dict[str, None] = {}
    for node in nodes:
        if isinstance(node, Named):
            names[node.name] = None
        if isinstance(node, ModelTerm):
            for name in node.frozen_deterministics:
                names[name] = None
    return tuple(names)


def deterministics(
    roots: tuple[Equation, ...], model: pm.Model | None
) -> tuple[str, ...]:
    """List declared deterministic names, or the actual deterministics after build."""
    return _deterministic_names(walk(roots), model)


def _equation_line(equation: Equation, binding: Binding | None) -> str:
    name = _term_name(equation, binding) or "<unnamed>"
    observed = binding.observed if binding is not None else equation.observed
    dims = binding.dims if binding is not None else equation.dims
    if dims is None and observed is None:
        dims = equation.likelihood.dims or ()
    source = f"observed={observed!r}" if observed is not None else "latent"
    dimensions = "inferred from observations" if dims is None else repr(dims)
    return (
        f"  {name} ~ {equation.likelihood.distribution} ({source}; dims={dimensions})"
    )


def _labels_summary(labels: Sequence[object] | None) -> str:
    if labels is None:
        return "unlabeled"
    first = ", ".join(repr(label) for label in islice(labels, 3))
    if len(labels) > 3:
        return f"[{first}, ...] ({len(labels)} labels)"
    return f"[{first}]"


def _names_summary(names: Iterable[str]) -> str:
    return ", ".join(names) or "(none)"


def _shared_names(scm: SCM, nodes: tuple[object, ...]) -> Iterable[str]:
    # Count effective uses by identity, including those reached through Ref.
    dependencies = scm._dependencies()
    uses = Counter(map(id, scm.equations))
    for node in nodes:
        if isinstance(node, Ref):
            continue
        for child in dependencies.children(node):
            target = dependencies.target(child) if isinstance(child, Ref) else None
            uses[id(target if target is not None else child)] += 1
    for node in nodes:
        if isinstance(node, ModelTerm) and uses[id(node)] > 1:
            if isinstance(node, Data):
                yield f"Data({node.var_name!r})"
            else:
                yield (
                    _term_name(node, scm._bindings.get(id(node))) or type(node).__name__
                )


def describe(scm: SCM) -> str:
    """Summarize declared equations and known dimensions without building the model."""
    roots = scm.equations
    nodes = tuple(walk(roots))
    model = scm.model
    bindings = scm._bindings
    state = "built model" if model is not None else "declarations, not built"
    try:
        history = str(scm.required_history)
    except ValueError as error:
        history = f"unavailable ({error})"
    lines = [
        f"SCM ({state})",
        f"Inputs: {_names_summary(_input_names(nodes))}",
        f"Outputs: {_names_summary(scm.outputs)}",
        f"Parameters: {_names_summary(_parameter_names(nodes, model))}",
        f"Deterministics: {_names_summary(_deterministic_names(nodes, model))}",
        f"Shared terms: {_names_summary(_shared_names(scm, nodes))}",
        f"Required history: {history}",
        "Equations:",
    ]
    lines.extend(
        _equation_line(node, bindings.get(id(node)))
        for node in nodes
        if isinstance(node, Equation)
    )
    if model is not None and model.coords:
        coords = _names_summary(
            f"{name}={_labels_summary(labels)}" for name, labels in model.coords.items()
        )
        lines.append(f"Coordinates: {coords}")
    return "\n".join(lines)
