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
   a single parent object (the "two models" bug, issue #3057). This
   is done by the real load path: register the ref class with
   ``serialization.register(parent_attr=...)`` so the
   ``_merge_shared_decompositions`` walk in
   ``pymc_marketing.serialization`` canonicalizes its parent.
3. The rebuilt model is exactly equivalent to the original
   (``pymc.testing.assert_equivalent_model``: full fgraph comparison,
   no sampling needed, milliseconds).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pymc as pm

from pymc.testing import assert_equivalent_model

from pymc_marketing.serialization import serialization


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
        Ref classes must be registered with
        ``serialization.register(parent_attr=...)`` so sharing
        survives the real load path (``deserialize_model_config``).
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

    Returns
    -------
    dict
        The loaded config for further assertions.

    Notes
    -----
    Models whose graph contains xtensor reductions (e.g. an R2D2
    split summed over dims) compare unequal in
    ``assert_equivalent_model`` until pymc-devs/pytensor#2742 is
    fixed (``XReduce`` lacks ``__props__``); ``tests/conftest.py``
    applies the workaround shim.
    """
    saved = serialization.serialize_model_config(config)
    if json_roundtrip:
        saved = json.loads(json.dumps(saved))
    loaded = serialization.deserialize_model_config(saved)

    model_original = build_model(config)
    model_loaded = build_model(loaded)
    assert_equivalent_model(model_original, model_loaded)
    return loaded
