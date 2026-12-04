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
"""Testing utilities for save/load roundtrips of model configs.

Composes pymc.testing
primitives with pymc_marketing.serialization so that a whole class of
save/load correctness checks collapses into one call:

.. code-block:: python

    from pymc_marketing.testing import assert_config_roundtrip


    def test_r2d2_save_load():
        config = make_r2d2_config()
        assert_config_roundtrip(config, build_model)

Properties checked:

1. The config survives ``serialize_model_config`` /
   ``deserialize_model_config`` (JSON-roundtrippable).
2. Sharing is restored on load: refs of one coupled parent point at
   a single parent object (the "two models" bug, issue #3057).
3. The rebuilt model is exactly equivalent to the original
   (``pymc.testing.assert_equivalent_model``: full fgraph comparison,
   no sampling needed, milliseconds).

The module is structure-driven, not class-driven: any object with a
``decomposition`` or ``params`` attribute is treated as a thin ref of
a coupled parent. The library merge
(``serialization._merge_shared_decompositions``) only knows the R2D2
classes, so ``assert_config_roundtrip`` applies a generic merge after
deserialization until the library walk is registry-driven.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pymc as pm

from pymc.testing import assert_equivalent_model

from pymc_marketing.serialization import serialization

_PARENT_ATTRS = ("decomposition", "params")


def _get_parent(ref) -> Any | None:
    """Return the coupled parent of a thin-ref wrapper, if any."""
    for attr in _PARENT_ATTRS:
        parent = getattr(ref, attr, None)
        if parent is not None and not isinstance(parent, (str, bytes, dict, list)):
            return parent
    return None


def _walk_tree(obj, fn):
    """Visit config tree.

    Calls ``fn`` on every object that looks like a thin-ref wrapper
    (has a ``decomposition`` or ``params`` attribute), regardless of
    whether it is a dataclass, and descends into dataclass fields,
    dicts, lists, and Prior ``parameters`` dicts.
    """
    if isinstance(obj, (str, bytes, int, float, bool)) or obj is None:
        return
    if _get_parent(obj) is not None:
        fn(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            _walk_tree(getattr(obj, field.name), fn)
    elif isinstance(obj, dict):
        for value in obj.values():
            _walk_tree(value, fn)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _walk_tree(value, fn)
    else:
        parameters = getattr(obj, "parameters", None)
        if isinstance(parameters, dict):
            for value in parameters.values():
                _walk_tree(value, fn)


def _set_attr(obj, name, value):
    try:
        setattr(obj, name, value)
    except dataclasses.FrozenInstanceError:
        # Frozen dataclasses (e.g. term compositions): update in place
        # so identity is preserved and __post_init__ does not re-run.
        object.__setattr__(obj, name, value)


def merge_shared_parents(config: dict[str, Any]) -> dict[str, Any]:
    """Restore parent sharing after deserialization, generically.

    Canonicalizes the parent of every thin-ref wrapper by its
    serialized form and reattaches refs to the first copy. JSON has no
    object identity, so without this pass each repeated parent dict
    deserializes to an independent object and the loaded model is
    statistically different from the saved one (silent when variable
    names differ per call site, loud as a duplicate-name ValueError
    otherwise).

    Note: two parents with identical serialized configs are
    indistinguishable after serialization. Configs that intend two
    separate-but-identical decompositions must be avoided (or the
    sharing made explicit). This is the same semantic as the library's
    R2D2-only merge.
    """
    seen: dict[str, Any] = {}

    def visit(obj):
        parent = _get_parent(obj)
        if parent is None:
            return
        attr = next(a for a in _PARENT_ATTRS if getattr(obj, a, None) is not None)
        key = json.dumps(serialization.serialize(parent), sort_keys=True, default=str)
        if key in seen:
            _set_attr(obj, attr, seen[key])
        else:
            seen[key] = parent

    _walk_tree(config, visit)
    return config


def assert_sharing(config: dict[str, Any]) -> None:
    """Assert refs of one coupled parent share a single parent object.

    The regression test for the two-models bug: without the identity
    merge, identical parent dicts deserialize to distinct objects.
    """
    seen: dict[str, Any] = {}

    def visit(obj):
        parent = _get_parent(obj)
        if parent is None:
            return
        key = json.dumps(serialization.serialize(parent), sort_keys=True, default=str)
        if key in seen:
            # bare assert is the API of pymc.testing-style helpers
            assert parent is seen[key], (  # noqa: S101
                "Shared parents deserialized to distinct objects: "
                "sharing was lost on load (two-models bug)"
            )
        else:
            seen[key] = parent

    _walk_tree(config, visit)


def split_deserialize(data: dict[str, Any]) -> dict[str, Any]:
    """Deserialize config values WITHOUT the identity merge.

    Negative-test helper reproducing the generic-load-path bug
    (pymc-marketing issue #3057): each thin ref gets its own copy of
    the parent.
    """
    return {
        key: serialization._deserialize_config_value(value)
        for key, value in data.items()
    }


def assert_config_roundtrip(
    config: dict[str, Any],
    build_model: Callable[[dict[str, Any]], pm.Model],
    *,
    json_roundtrip: bool = True,
) -> dict[str, Any]:
    """Assert a model config survives save/load as the SAME model.

    Parameters
    ----------
    config : dict
        Model config with live objects (Priors, coupled factory refs).
    build_model : callable
        Takes a config dict, returns the ``pm.Model`` built inside a
        model context (return it from inside the ``with`` block; the
        graph is already built when the context exits). Called once
        with the original config and once with the loaded config; the
        two parent objects must be independent (they are, for configs
        deserialized from dicts).
    json_roundtrip : bool
        Push the serialized config through ``json.loads(json.dumps())``
        before deserializing, proving the config is JSON-safe (it must
        be, since it is stored in model attrs). Default True.

    Returns the loaded config for further assertions.
    """
    saved = serialization.serialize_model_config(config)
    if json_roundtrip:
        saved = json.loads(json.dumps(saved))
    # deserialize_model_config only merges R2D2 parents (issue #3057
    # tracks routing); the generic merge covers every coupled factory.
    loaded = serialization.deserialize_model_config(saved)
    loaded = merge_shared_parents(loaded)

    model_original = build_model(config)
    model_loaded = build_model(loaded)
    assert_equivalent_model(model_original, model_loaded)
    assert_sharing(loaded)
    return loaded
