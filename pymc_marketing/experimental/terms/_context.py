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
"""SCM-specific reference binding, without changing ordinary PyMC term composition."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import islice
from typing import TYPE_CHECKING, Any

import xarray as xr
from pymc.util import treedict
from pytensor.graph.basic import Variable
from pytensor.graph.traversal import ancestors

from pymc_marketing.experimental.terms._date_axis import _LagTrace
from pymc_marketing.experimental.terms._dependencies import (
    Dependencies,
    _RegisteredInput,
)
from pymc_marketing.experimental.terms._temporal import requires_cadence
from pymc_marketing.names.mmm import Dim
from pymc_marketing.terms import Data, ModelTerm, Ref
from pymc_marketing.terms._graph import (
    Binding,
    BuildContext,
    GraphTerm,
    _attributes,
    _children,
    _symbolic_children,
)
from pymc_marketing.terms._media import MediaTransform

if TYPE_CHECKING:
    from pymc_marketing.experimental.terms._selection import Selection


def _registered_values(value: Any) -> Iterator[Variable]:
    """Find symbolic values retained by a registration, not its deferred children."""
    if isinstance(value, Variable):
        yield value
    elif isinstance(value, (tuple, list, Mapping)):
        for child in _children(value):
            yield from _registered_values(child)


class _InputRegistry(treedict):
    """Observe PyMC name lookups, including eager reads through model.named_vars."""

    reads: dict[str, bool] | None = None
    hidden: frozenset[str] = frozenset()
    symbols: dict[str, Variable] | None = None

    def __contains__(self, key: object) -> bool:
        present = key not in self.hidden and (
            super().__contains__(key)
            or (self.symbols is not None and key in self.symbols)
        )
        if self.reads is not None and isinstance(key, str):
            self.reads.setdefault(key, present)
        return present

    def __getitem__(self, key: str) -> Any:
        if (self.reads is not None or self.hidden) and key not in self:
            raise KeyError(key)
        if self.symbols and not super().__contains__(key):
            return self.symbols[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default


class SCMContext(BuildContext):
    """Resolve references to structural expressions before falling back to PyMC artifacts."""

    def __init__(
        self,
        ds: xr.Dataset,
        dependencies: Dependencies,
        *,
        trace_registrations: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(ds, **kwargs)
        # A fresh scoring expression has no fitted registration trace to replay.
        self._trace_registrations = trace_registrations or not self.prediction
        self._registry = _InputRegistry(self.model.named_vars)
        self.model.named_vars = self._registry
        self._absent: dict[int, frozenset[str]] = {}
        self._published_inputs: dict[int, frozenset[str]] = {}
        self.dependencies = dependencies
        self.producers: dict[str, ModelTerm] = {}
        self.data_registrations: dict[str, ModelTerm] = {}
        self.registration_inputs: dict[int, tuple[str, ...]] = {}
        self.registration_symbols: dict[int, dict[str, Variable]] = {}
        self.registration_terms: dict[int, dict[Variable, ModelTerm]] = {}
        self.registration_reads: dict[int, dict[Variable, int]] = {}
        self._registration_operands: dict[int, dict[int, Variable]] = {}
        self.bind_registration_value: Callable[[int, Variable], Variable] | None = None
        self._active_builders: Mapping[int, Any] = {}
        self.registration_children: dict[int, dict[int, ModelTerm]] = {}
        self.reused_inputs: dict[int, list[ModelTerm]] = {}
        self._entry_order: dict[int, tuple[int, int]] = {}
        self._nested_registration = False
        self._registering: int | None = None
        self._first_inputs: dict[str, int] = {}
        self._binding_selection: tuple[SCMContext, Selection] | None = None
        self.registration_values: dict[Variable, tuple[_RegisteredInput, Variable]] = {}
        self.posterior_inputs: dict[str, Variable] = {}
        self.joint_factors: dict[str, list[str]] = {}
        self.history_equations: set[str] | None = None

    def _history_for(self, binding: Binding) -> int:
        if (
            self.history_equations is not None
            and binding.name not in self.history_equations
        ):
            return 0
        return super()._history_for(binding)

    def factor_members(self) -> dict[str, list[str]]:
        """Map each observed factor to its equations without splitting joint likelihoods."""
        return {
            rv.name: self.joint_factors.get(rv.name, [rv.name])
            for rv in self.model.observed_RVs
        }

    def posterior_leaf(self, fitted: "SCMContext", name: str) -> Variable:
        """Expose a shared posterior draw without importing the training graph."""
        if name not in self.posterior_inputs:
            # PyMC substitutes the matching draw via freeze_vars. The ownerless
            # clone keeps the original dtype and dimensions, not the prior.
            leaf = fitted.model[name].clone()
            self.model.add_named_variable(
                leaf, dims=fitted.model.named_vars_to_dims.get(name)
            )
            self.model.deterministics.append(leaf)
            self.posterior_inputs[name] = leaf
        return self.posterior_inputs[name]

    def registration_order(self) -> Iterable[Variable]:
        """Replay outer callbacks before the children they originally invoked."""
        data = self.model.data_vars
        if not self._nested_registration:
            return data

        def position(item: tuple[int, Variable]) -> tuple[int, int]:
            index, value = item
            owner = self.data_registrations.get(str(value.name))
            return self._entry_order.get(id(owner), (index, 0))

        return (value for _, value in sorted(enumerate(data), key=position))

    def bind_prediction(self, fitted: "SCMContext", selection: "Selection") -> None:
        """Replay active callbacks in fitted order with their effective dependencies."""
        # Leave a frozen owner's registration runnable. Resolve the posterior
        # leaf on demand if another registration actually builds that term.
        self.producers.update(selection.owners)
        self._binding_selection = fitted, selection
        active = {
            id(node): node for node in selection.nodes if not selection.stopped(node)
        }
        self._active_builders = active
        inputs = {
            node.var_name if isinstance(node, Data) else node.registered
            for node in selection.nodes
            if isinstance(node, (Data, _RegisteredInput))
        }
        selected_callbacks = {
            id(node.owner): node
            for node in selection.nodes
            if isinstance(node, _RegisteredInput)
        }
        for position, variable in enumerate(fitted.registration_order()):
            # A callback which only reused a container has no publication
            # to mark its place. Run it before the next fitted data entry.
            for term in fitted.reused_inputs.get(position, ()):
                if id(term) in active:
                    self._register(term)
            name = str(variable.name)
            # If Data was first created *inside* a selected callback, entering
            # that callback must still see the name as absent. Selecting just
            # the raw input must not activate its consumer.
            if (first := fitted._first_inputs.get(name)) is not None:
                if first in selected_callbacks:
                    self.build(selected_callbacks[first])
                elif first in active:
                    self._register(active[first])
            owner = fitted.data_registrations.get(name)
            if name in inputs or (owner is not None and id(owner) in active):
                target = self.dependencies.target(Ref(name))
                if isinstance(target, (Data, _RegisteredInput)):
                    self.build(target)
        # A later registration is already present now, but was absent when
        # an earlier expression tested for it. Preserve that lookup result
        # without hiding the input from any of its actual consumers.
        if fitted._absent:
            self._published_inputs = fitted._published_inputs
            registered = {str(value.name) for value in self.model.data_vars}
            self._absent = {
                key: missing
                for key, names in fitted._absent.items()
                if (missing := names.intersection(registered))
            }
        self._binding_selection = None
        for key, name in selection.frozen.items():
            self.variables[key] = self.posterior_leaf(fitted, name)

    def build_outputs(self, roots: tuple[Ref, ...], nodes: tuple[Any, ...]) -> None:
        """Materialize selected names without treating them as expression operands."""
        # A may publish an input to B, call B, then read B's publication.
        # Neither declaration postorder nor requested output order captures
        # that sequence. Replay the referenced names in fitted publication order.
        pending = {
            node.name
            for node in nodes
            if isinstance(node, Ref)
            and self.dependencies.target(node) is None
            and node.name not in self.model.named_vars
        }
        if pending:
            for name, owner in self.producers.items():
                if name in pending and name not in self.model.named_vars:
                    self.build(owner)
        for root in roots:
            target = self.dependencies.target(root)
            if target is not None:
                self.build(target)
            if root.name not in self.model.named_vars:
                raise ValueError(f"Prediction did not produce output {root.name!r}.")

    def temporal_sources(
        self, node: Any, *, length: int | None = None
    ) -> dict[Variable, bool]:
        """Return date-dependent steps and whether their report order is known."""
        value = self.variables.get(id(node))
        if not isinstance(value, Variable):
            return {}
        if not requires_cadence(node, value) and not getattr(
            node, "required_history", 0
        ):
            return {}
        return {
            source: ordered
            for source, ordered in self.history_sources(node, length=length).items()
            if Dim.DATE
            in getattr(
                source, "dims", self.model.named_vars_to_dims.get(source.name, ())
            )
        }

    def operand(self, term: ModelTerm, child: Any) -> Any:
        """Return the operand seen by a builder, including eager scenario bindings."""
        if operands := self._registration_operands.get(id(term)):
            if id(child) in operands:
                return operands[id(child)]
        return self.variables.get(id(child))

    def history_sources(
        self, term: ModelTerm, *, length: int | None = None
    ) -> dict[Variable, bool]:
        """Anchor one declared lookback after pointwise inputs, before downstream scaling."""
        value = self.variables[id(term)]
        reports = {
            self.model[name]
            for name, owner in self.producers.items()
            if owner is term
            and name in self.model.named_vars
            and Dim.DATE in self.model.named_vars_to_dims.get(name, ())
            and self.model[name] in self.model.deterministics
        }
        if not reports and (
            Dim.DATE not in getattr(value, "dims", ()) or type(term) is MediaTransform
        ):
            return {value: True}
        # The declaration belongs to the return unless the builder publishes
        # a separate identifiable lag. Never infer a lag from unknown order.
        inputs = (
            set(self.model.data_vars)
            | set(self.model.free_RVs)
            | set(self._labeled_constants)
        )
        inputs.update(
            child_value
            for child in _symbolic_children(term)
            if isinstance((child_value := self.operand(term, child)), Variable)
        )
        # A Ref can read an earlier publication in this same callback. That
        # does not make the publication an input to its own calculation.
        inputs.difference_update(reports)
        if Dim.DATE in getattr(value, "dims", ()):
            reports.add(value)
        axes = {
            item: dims.index(Dim.DATE)
            for item in inputs | reports
            if Dim.DATE
            in (
                dims := getattr(
                    item, "dims", self.model.named_vars_to_dims.get(item.name, ())
                )
            )
        }
        trace = _LagTrace(
            self.model.dim_lengths[Dim.DATE],
            # A clipped lag and identity coincide on one row. Distinguish
            # them before checking whether the actual grid has a cadence.
            max(2, self.ds.sizes[Dim.DATE] if length is None else length),
            getattr(term, "required_history", 0),
        )
        return trace.reports(reports, inputs, axes, value) or {value: True}

    def _remember_symbol(self, key: int, name: str, symbol: Variable) -> None:
        # A deterministic or observation may be read eagerly. Its builder
        # must see the scenario inputs and cuts, not the training graph.
        if symbol in self.model.deterministics or symbol in self.model.observed_RVs:
            owner = self.producers.get(name)
            if owner is not None and id(owner) != key:
                self.registration_terms.setdefault(key, {})[symbol] = owner
                if self._registering == key:
                    # At a Ref read, this is the position of the next
                    # publication. A name lookup discovered on callback
                    # exit has no such timing evidence.
                    self.registration_reads.setdefault(key, {}).setdefault(
                        symbol, len(self.model.named_vars)
                    )
        else:
            self.registration_symbols.setdefault(key, {})[name] = symbol

    def _register(self, term: Any) -> None:
        if self._binding_selection is not None and id(term) in self._active_builders:
            # A builder can publish a parameter before entering its child.
            # Replay the publisher first, outside the child's lifecycle guard.
            fitted, _ = self._binding_selection
            for name in fitted.registration_symbols.get(id(term), ()):
                producer = self.producers.get(name)
                if (
                    producer is not None
                    and producer is not term
                    and name not in self.model.named_vars
                ):
                    self.build(producer)
        # One registration can publish several containers per input. The
        # innermost callback owns them, even inside a composite registration.
        before = len(self.model.data_vars)
        parent = self._registering
        outer_reads = self._registry.reads
        reads: dict[str, bool] | None = None
        if (
            isinstance(term, ModelTerm)
            and id(term) not in self._entry_order
            and type(term).register_data is not ModelTerm.register_data
        ):
            # Publication order alone loses the start of an enclosing
            # callback if it first invokes a child, then registers its data.
            self._entry_order[id(term)] = (before, len(self._entry_order))
            self._nested_registration |= parent is not None
            if self._trace_registrations:
                reads = {}
        self._registering = id(term)
        self._registry.reads = reads
        outer_symbols = self._registry.symbols
        # A data-only replay never calls create_variable. Reuse the symbolic
        # references retained for that phase, not their priors or mechanisms.
        # Active builders must instead receive the effective scenario values.
        self._registry.symbols = (
            self.dependencies.registration_symbols(term)
            if self.prediction and id(term) not in self._active_builders
            else None
        )
        try:
            super()._register(term)
        finally:
            self._registry.symbols = outer_symbols
            self._registry.reads = outer_reads
            self._registering = parent
        if (
            self._trace_registrations
            and isinstance(term, ModelTerm)
            and id(term) in self._clones
        ):
            # Selecting an outer container runs its entire registration.
            # Record actual callback invocations, not expression children.
            if parent is not None:
                group = self.registration_children.setdefault(parent, {})
                group[id(term)] = term
                if nested := self.registration_children.get(id(term)):
                    group.update(nested)
            if id(term) in self.registration_inputs:
                return
            if reads:
                for name, present in reads.items():
                    if (
                        present
                        and (symbol := self.model.named_vars.get(name)) is not None
                        and symbol not in self.model.data_vars
                    ):
                        self._remember_symbol(id(term), name, symbol)
            # An earlier container can be reused under an alias. Trace the
            # actual variables kept by the callback, not all registrations
            # whose values or dataset columns happen to match.
            if reads and len(self.model.data_vars) == before:
                self.reused_inputs.setdefault(before, []).append(term)
            earlier = set(reads) if reads else set()
            # Symbolic operands retained for create_variable do not make
            # their upstream inputs part of an independent data container.
            terms = self.registration_terms.get(id(term), {})
            rebound = self._registration_operands.get(id(term), {})
            retained = (
                set(
                    ancestors(
                        _registered_values(_attributes(self._clones[id(term)])),
                        blockers=(*self.model.basic_RVs, *terms, *rebound.values()),
                    )
                )
                if (before or terms) and reads is not None
                else set()
            )
            if terms:
                symbolic = retained.intersection(terms)
                symbolic.update(
                    self.variables[key]
                    for key, effective in rebound.items()
                    if effective in retained and self.variables[key] in terms
                )
                for symbol in symbolic:
                    # Data-only replay needs the operand type, but cannot
                    # evaluate its training graph on behalf of this callback.
                    self.registration_symbols.setdefault(id(term), {})[
                        str(symbol.name)
                    ] = symbol.clone()
                    del terms[symbol]
            for child in self.registration_children.get(id(term), ()):
                earlier.update(self.registration_inputs.get(child, ()))
            self.registration_inputs[id(term)] = tuple(
                str(variable.name)
                for variable in islice(self.model.data_vars, before)
                if variable.name in earlier or variable in retained
            )
        created = len(self.model.data_vars) - before
        # Calendar data can be registered even without any raw columns.
        if created and isinstance(term, ModelTerm):
            for variable in islice(reversed(self.model.data_vars), created):
                # A Data child built inside the callback is a raw input in
                # its own right. Selecting it must not replay its consumer.
                if variable.name not in self.data_variables:
                    self.data_registrations.setdefault(str(variable.name), term)

    def _build_reference(self, target: ModelTerm) -> Any:
        """Track a referenced expression as a unit, not as nested registration calls."""
        if (
            self._registering is None
            or isinstance(target, Data)
            or id(target) in self.variables
        ):
            return self.build(target)
        # A first lookup can build an entire producer. Its own registrations
        # belong to that producer, not to the callback retaining its result.
        parent, reads = self._registering, self._registry.reads
        before = len(self.model.data_vars)
        self._registering = self._registry.reads = None
        try:
            result = self.build(target)
        finally:
            self._registering, self._registry.reads = parent, reads
        # First use still occurred *inside* the callback. Keep this ordering
        # separate from whether replay actually needs the reference's inputs.
        if reads is not None:
            for variable in islice(self.model.data_vars, before, None):
                name = str(variable.name)
                if name in self.data_variables or name in self.data_registrations:
                    self._first_inputs.setdefault(name, parent)
                # The trace was paused, but registration order still follows
                # callback entry, not publication, for jointly selected data.
                if name in self.data_registrations:
                    self._nested_registration = True
        return result

    def build(self, expression: Any, name: str = "param") -> Any:
        """Reuse a declared term's effective value, including any measured prefix."""
        if self._registering is not None and (
            self.registration_values or self.bind_registration_value is not None
        ):
            # Fresh callbacks can read a fitted container eagerly. Its
            # scenario value must be available before Python sees it.
            original = self.variables.get(id(expression))
            if isinstance(original, Variable):
                effective = original
                if bound := self.registration_values.get(original):
                    registration, effective = bound
                    children = self.registration_children.setdefault(
                        self._registering, {}
                    )
                    children[id(registration)] = registration
                elif self.bind_registration_value is not None:
                    effective = self.bind_registration_value(
                        self._registering, original
                    )
                if effective is not original:
                    operands = self._registration_operands.setdefault(
                        self._registering, {}
                    )
                    operands[id(expression)] = effective
                    return effective
        if self._binding_selection is not None:
            fitted, selection = self._binding_selection
            if (leaf := selection.frozen.get(id(expression))) is not None:
                return self.posterior_leaf(fitted, leaf)
        before = len(self.model.named_vars)
        before_inputs = len(self.model.data_vars)
        if isinstance(expression, Ref) and id(expression) not in self.variables:
            target = self.dependencies.target(expression)
            if isinstance(target, _RegisteredInput):
                # The enclosing callback may already have published this
                # container. Re-entering its proxy would create a false cycle.
                if expression.name not in self.model.named_vars:
                    self.build(target)
            elif (
                self._registry.symbols
                and expression.name in self._registry.symbols
                and (target is None or id(target) not in self.variables)
            ):
                return expression._validate_variable(self._registry[expression.name])
            elif target is not None:
                # model[ref.name] would return the unspliced random variable instead.
                self.variables[id(expression)] = expression._validate_variable(
                    self._build_reference(target)
                )
            elif expression.name not in self.model.named_vars:
                producer = self.producers.get(expression.name)
                if producer is None and self.prediction and not self._active_builders:
                    # Isolated registration replay may resolve a chain of
                    # publications without building the consumer itself.
                    producer = self.dependencies.artifacts.get(expression.name)
                if producer is not None:
                    self.build(producer)
        # Scope reads to the innermost expression, independently of its
        # register_data callback and any nested build_param calls.
        registry = self._registry
        outer_reads, outer_hidden = registry.reads, registry.hidden
        registry.hidden = self._absent.get(id(expression), _InputRegistry.hidden)
        reads: dict[str, bool] | None = (
            {}
            if not self.prediction
            and isinstance(expression, ModelTerm)
            and not isinstance(expression, GraphTerm)
            and id(expression) not in self.variables
            else None
        )
        registry.reads = reads
        try:
            result = super().build(expression, name)
        finally:
            registry.reads, registry.hidden = outer_reads, outer_hidden
        # A nested builder can publish a previously absent input. Expose it
        # to its caller at the same point, even when the child is cached.
        if self._registering is not None and outer_reads is not None:
            # Cached builds bypass name lookup. An eager conversion in
            # register_data can also erase the symbolic edge to this input.
            if isinstance(result, Variable) and result in self.model.data_vars:
                name = str(result.name)
                outer_reads.setdefault(name, True)
                # A shared Ref can be cached inside an earlier symbolic
                # expression. Its explicit raw read still belongs here.
                source = (
                    self.dependencies.target(expression)
                    if isinstance(expression, Ref)
                    and name not in self.data_registrations
                    else expression
                )
                if isinstance(expression, (Data, Ref)):
                    self.registration_reads.setdefault(
                        self._registering, {}
                    ).setdefault(result, len(self.model.named_vars))
                if isinstance(source, Data):
                    children = self.registration_children.setdefault(
                        self._registering, {}
                    )
                    children[id(source)] = source
                    if len(self.model.data_vars) > before_inputs:
                        self._first_inputs[source.var_name] = self._registering
                elif (
                    isinstance(expression, Ref)
                    and (producer := self.data_registrations.get(name)) is not None
                    and id(producer) != self._registering
                ):
                    # A retained reference may have created this container
                    # after callback entry. Its explicit use still needs the
                    # registration, not the entire retained expression.
                    children = self.registration_children.setdefault(
                        self._registering, {}
                    )
                    children[id(producer)] = producer
                    children.update(self.registration_children.get(id(producer), {}))
            elif isinstance(expression, Ref) and isinstance(result, Variable):
                self._remember_symbol(self._registering, expression.name, result)
        elif self.prediction:
            if outer_hidden and (
                published := self._published_inputs.get(id(expression))
            ):
                registry.hidden = outer_hidden.difference(published)
        elif outer_reads and (added := len(self.model.data_vars) - before_inputs):
            revealed = frozenset(
                str(value.name)
                for value in islice(reversed(self.model.data_vars), added)
                if outer_reads.get(str(value.name)) is False
            )
            if revealed:
                self._published_inputs[id(expression)] = revealed
        if self._trace_registrations and isinstance(expression, ModelTerm):
            if reads:
                missing = frozenset(
                    key for key, present in reads.items() if not present
                )
                if missing:
                    self._absent[id(expression)] = missing
            # Nested builds finish first. Attribute each new name to its innermost
            # producer, not to the root or to a guessed prefix.
            created = len(self.model.named_vars) - before
            if created:
                for key in islice(reversed(self.model.named_vars), created):
                    self.producers.setdefault(key, expression)
        return result
