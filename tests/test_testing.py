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
"""Tests for pymc_marketing.testing save/load roundtrip utilities.

Covers two coupled prior factories:

- R2D2 (in-package): r2d2.split("control") and r2d2.error_sigma share
  one decomposition; save/load must keep that sharing.
- BetaPrime (test-local prototype): a = m * k, b = (1 - m) * k derived
  from shared latents; exercises the structure-driven merge on a
  factory the library merge does not know about.

The XReduce shim below works around pymc-devs/pytensor#2742 (missing
__props__ makes identical xtensor reductions compare unequal in
assert_equivalent_model). Remove it once that fix ships.
"""

import numpy as np
import pymc as pm
import pymc.dims as pmd
import pytest
from pymc.testing import assert_equivalent_model
from pymc_extras.deserialize import deserialize
from pymc_extras.prior import Prior

from pymc_marketing.r2d2 import R2D2
from pymc_marketing.serialization import serialization
from pymc_marketing.testing import (
    assert_config_roundtrip,
    assert_sharing,
    merge_shared_parents,
    split_deserialize,
)

try:
    from pytensor.xtensor.reduction import XReduce

    _needs_shim = getattr(XReduce, "__props__", None) is None
except ImportError:  # pragma: no cover
    _needs_shim = False

if _needs_shim:

    def _xreduce_eq(self, other):
        return self is other or (
            type(self) is type(other)
            and (self.binary_op, self.dims) == (other.binary_op, other.dims)
        )

    def _xreduce_hash(self):
        return hash((type(self), self.binary_op, self.dims))

    XReduce.__eq__ = _xreduce_eq
    XReduce.__hash__ = _xreduce_hash


class BetaPrime:
    """Minimal coupled factory: a = m * k, b = (1 - m) * k.

    Test-local version of the pymc-marketing sandbox prototype. The
    latents m and k are what the sampler walks; a and b are named
    Deterministics that downstream code and the likelihood see.
    """

    def __init__(self, m: Prior, k: Prior):
        self.m = m
        self.k = k
        self._a = None
        self._b = None
        self._built_model_id = None

    @property
    def dims(self):
        return ()

    def create_variable(self, name: str, xdist: bool = False):
        model = pm.modelcontext(None)
        if self._built_model_id == id(model):
            return self._a
        m = self.m.create_variable(f"{name}_m", xdist=xdist)
        k = self.k.create_variable(f"{name}_k", xdist=xdist)
        self._a = pm.Deterministic(f"{name}_a", m * k)
        self._b = pm.Deterministic(f"{name}_b", (1 - m) * k)
        self._built_model_id = id(model)
        return self._a

    def to_dict(self) -> dict:
        return {"m": self.m.to_dict(), "k": self.k.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "BetaPrime":
        return cls(m=deserialize(data["m"]), k=deserialize(data["k"]))


class BetaPrimeRef:
    """Thin single-output VariableFactory reference (R2D2Split-style)."""

    def __init__(self, params: BetaPrime, which: str):
        self.params = params
        self._which = which

    @property
    def dims(self):
        return ()

    def create_variable(self, name: str, xdist: bool = False):
        self.params.create_variable(name, xdist=xdist)
        return self.params._a if self._which == "a" else self.params._b

    def to_dict(self) -> dict:
        return {"params": self.params.to_dict(), "which": self._which}

    @classmethod
    def from_dict(cls, data: dict) -> "BetaPrimeRef":
        params = data["params"]
        if isinstance(params, dict):
            params = serialization.deserialize(params)
        return cls(params=params, which=data["which"])


serialization.register(BetaPrime)
serialization.register(BetaPrimeRef)


def make_beta_prime_config():
    bp = BetaPrime(
        m=Prior("Beta", alpha=2.0, beta=2.0),
        k=Prior("LogNormal", mu=np.log(3.0), sigma=2.0),
    )
    return {"a": BetaPrimeRef(bp, "a"), "b": BetaPrimeRef(bp, "b")}


def build_beta_prime_model(config):
    with pm.Model() as model:
        a = config["a"].create_variable("alpha")
        b = config["b"].create_variable("beta")
        pm.Normal("y", mu=a, sigma=b)
    return model


def make_r2d2_config():
    r2d2 = R2D2(
        r2=Prior("Beta", mu=0.8, sigma=0.2),
        total_sigma=Prior("LogNormal", mu=0.0, sigma=1.0),
        dims={"control": "control"},
    )
    return {"gamma": r2d2.split("control"), "sigma": r2d2.error_sigma}


def build_r2d2_model(config):
    with pm.Model(coords={"control": ["a", "b", "c"]}) as model:
        beta = config["gamma"].create_variable("gamma_control")
        sigma = config["sigma"].create_variable("sigma")
        pmd.Normal("y", mu=beta.sum(), sigma=sigma)
    return model


@pytest.mark.parametrize(
    "make_config,build",
    [
        (make_beta_prime_config, build_beta_prime_model),
        (make_r2d2_config, build_r2d2_model),
    ],
    ids=["beta_prime", "r2d2"],
)
def test_config_roundtrip(make_config, build):
    loaded = assert_config_roundtrip(make_config(), build)
    assert_sharing(loaded)


@pytest.mark.parametrize(
    "make_config,build",
    [
        (make_beta_prime_config, build_beta_prime_model),
        (make_r2d2_config, build_r2d2_model),
    ],
    ids=["beta_prime", "r2d2"],
)
def test_split_deserialize_loses_sharing_and_diverges(make_config, build):
    """Without the identity merge, sharing is lost and the model differs.

    R2D2 fails loudly (duplicate variable name, the issue #3057
    failure); BetaPrime builds but with a different variable
    inventory. Both divergences must be caught by model comparison.
    """
    config = make_config()
    saved = serialization.serialize_model_config(config)
    broken = split_deserialize(saved)

    parents = [
        getattr(ref, "decomposition", None) or getattr(ref, "params", None)
        for ref in broken.values()
    ]
    assert parents[0] is not parents[1]

    with pytest.raises((AssertionError, ValueError)):
        model_broken = build(broken)
        model_original = build(make_config())
        assert_equivalent_model(model_original, model_broken)


def test_merge_is_idempotent():
    config = make_beta_prime_config()
    saved = serialization.serialize_model_config(config)
    loaded = serialization.deserialize_model_config(saved)
    once = merge_shared_parents(loaded)
    twice = merge_shared_parents(dict(once))
    assert twice["a"].params is twice["b"].params
    assert_sharing(twice)
