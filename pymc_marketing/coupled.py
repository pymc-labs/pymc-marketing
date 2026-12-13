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
"""Coupled priors: one shared parent latent, many thin references.

A coupled prior lets several parts of a model consume one shared
latent variable instead of building independent copies. The parent
object owns the variables (built once per ``pm.Model``); each child
is a thin ``VariableFactory`` reference that builds on top of it.

:class:`CoupledRef` is the base class for children. It owns the parts
every coupled ref needs and that are easy to get wrong:

- ``__deepcopy__`` preserves the parent reference, so a model config
  deepcopied at sampling time keeps one parent instead of silently
  producing two models.
- The parent is built lazily, once per model, on the first child that
  needs it.
- ``to_dict`` / ``from_dict`` embed the parent, and the serialization
  merge restores parent identity on load, so ``save()`` / ``load()``
  roundtrips to the same statistical model.

Register the ref class with ``parent_attr=...`` so the load-path merge
finds the parent attribute (see :mod:`pymc_marketing.serialization`).

References
----------
.. [1] :mod:`pymc_marketing.r2d2` ships the first coupled prior in
       this package; its children (``R2D2Split``, ``R2D2Sigma``)
       subclass :class:`CoupledRef`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import pymc as pm
import pytensor.tensor as pt

from pymc_marketing.names import Key
from pymc_marketing.serialization import SerializationError, serialization

__all__ = ["CoupledRef"]


def _serialize_parent(parent: Any) -> dict[str, Any]:
    """Serialize a coupled parent: registry form when registered."""
    if serialization.is_registered(parent):
        return serialization.serialize(parent)
    return parent.to_dict()


@dataclass
class CoupledRef:
    """Base class for thin references to a shared coupled parent.

    A coupled parent owns the model variables; refs are factories that
    build on top of it. Subclasses are dataclasses declaring the
    parent as a dataclass field named ``_parent_attr`` (default
    ``"parent"``), plus a ``dims`` property if the ref exposes its own
    dims. A ref that only views a parent output declares which output
    through ``_output_key``; one that transforms it overrides
    :meth:`_build`, which receives the output.

    What the base class provides:

    - ``__deepcopy__`` that preserves the parent reference across the
      config deepcopies performed at sampling time.
    - Lazy parent construction: the first ``create_variable`` call in
      a model asks the parent to build itself (once per model) before
      the child builds on top.
    - Serialization: ``to_dict`` writes the parent under
      ``_parent_attr`` and the remaining dataclass fields; the
      serialization merge canonicalizes identical parents on load, so
      refs that shared one parent at save time share one after
      ``load()``.

    A ref that only views one of the parent's outputs needs no
    methods at all: it declares the parent field and which output to
    view through ``_output_key``. The parent serves outputs through
    ``_output(model, key)``; the base class resolves them and passes
    them to the hook, so subclasses never touch the model.

    Registering the subclass with
    ``serialization.register(parent_attr=...)`` lets the library load
    path merge its parents.

    Examples
    --------
    A pure view of a parent output: no methods, just data.

    >>> @dataclass
    ... class SigmaRef(CoupledRef):
    ...     _parent_attr: ClassVar[str] = "parent"
    ...     parent: MyParent
    ...
    ...     @property
    ...     def _output_key(self):
    ...         return "sigma"

    A ref that builds a distribution from the parent's output
    overrides only ``_build``, which receives the output:

    >>> @dataclass
    ... class NoisyRef(CoupledRef):
    ...     _parent_attr: ClassVar[str] = "parent"
    ...     parent: MyParent
    ...
    ...     @property
    ...     def _output_key(self):
    ...         return "sigma"
    ...
    ...     def _build(self, output, name, xdist):
    ...         return pmd.Normal(name, mu=0, sigma=output, dims=self.dims)

    """

    #: Name of the dataclass field that holds the shared parent.
    _parent_attr: ClassVar[str] = "parent"

    #: Class of an unregistered parent, used to rebuild it from its
    #: plain ``to_dict`` form. None when the parent is registered and
    #: loads through the registry.
    _parent_cls: ClassVar[Any] = None

    @property
    def _parent(self) -> Any:
        """The shared parent object this ref points at."""
        return getattr(self, self._parent_attr)

    @property
    def _output_key(self) -> str | None:
        """Which of the parent's outputs this ref views.

        Served by the parent through ``_output(model, key)``.
        Subclasses override to pick from their own fields.
        """
        return None

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> CoupledRef:
        """Copy the ref while preserving the parent reference.

        A deepcopy must never duplicate the parent: two parents in one
        model is exactly the silent two-models bug this class exists to
        prevent. The parent keeps its identity; the other fields are
        deep-copied.
        """
        kwargs = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == self._parent_attr:
                kwargs[f.name] = value
            else:
                kwargs[f.name] = copy.deepcopy(value, memo)
        return type(self)(**kwargs)

    def create_variable(self, name: str, xdist: bool = False) -> pt.TensorVariable:
        """Build the ref's variable on top of the shared parent.

        The parent is asked to build itself first; it no-ops if it has
        already built for the active model.

        Parameters
        ----------
        name : str
            Name for the variable created by this ref.
        xdist : bool
            Whether the parent should build in xdist mode.

        Returns
        -------
        pt.TensorVariable
        """
        model = pm.modelcontext(None)
        self._ensure_parent(model)
        return self._build(self._parent._output(model, self._output_key), name, xdist)

    def _ensure_parent(self, model: pm.Model) -> None:
        """Make sure the parent has built its variables for ``model``."""
        self._parent._ensure_built(model)

    def _build(
        self, output: pt.TensorVariable, name: str, xdist: bool
    ) -> pt.TensorVariable:
        """Build the ref's variable from the parent's ``output``.

        The default is a pure view: return the parent's output as-is,
        under the name this ref was created with. Subclasses override
        to wrap it in a distribution or transform; they receive the
        output and never touch the model.
        """
        return output

    def to_dict(self) -> dict[str, Any]:
        """Serialize: the parent embedded, the other fields as-is.

        Registered parents serialize through the registry; plain
        parents (no ``__type__``) serialize through their own
        ``to_dict``. Internal fields (``repr=False``, e.g. build state)
        are left out.
        """
        data: dict[str, Any] = {}
        for f in fields(self):
            if f.name == self._parent_attr or f.repr is False:
                continue
            data[f.name] = getattr(self, f.name)
        data[self._parent_attr] = _serialize_parent(self._parent)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoupledRef:
        """Deserialize a ref written by :meth:`to_dict`."""
        parent = data[cls._parent_attr]
        if isinstance(parent, dict):
            if Key.TYPE in parent:
                parent = serialization.deserialize(parent)
            elif cls._parent_cls is not None:
                parent = cls._parent_cls.from_dict(parent)
            else:
                raise SerializationError(
                    f"{cls.__name__} parent dict has no '{Key.TYPE}' key "
                    "and the ref class does not declare _parent_cls"
                )
        kwargs = {
            k: v for k, v in data.items() if k not in (cls._parent_attr, Key.TYPE)
        }
        kwargs[cls._parent_attr] = parent
        return cls(**kwargs)
