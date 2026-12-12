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
"""Tests for the CoupledRef base and a Splitable prototype.

The prototype (one shared parent prior cut into labeled slices across
terms) lives here, like the BetaPrime coupled factory in
test_testing.py: it proves the CoupledRef base is not R2D2-shaped
without shipping a new modeling API. It exercises the parts R2D2
never does: plain (unregistered) parents, label selection against
model coords, and per-split dims.
"""

import copy
import json
from dataclasses import dataclass, field

import numpy as np
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as ptx
import pytest
from pymc_extras.deserialize import deserialize
from pymc_extras.prior import Prior

from pymc_marketing.coupled import CoupledRef
from pymc_marketing.serialization import serialization
from pymc_marketing.testing import assert_config_roundtrip

COVARIATES = ["a", "b", "c", "d"]


@dataclass
class Splitable:
    """Prototype: one parent prior whose values split across terms."""

    prior: Prior
    name: str = "splitable"

    _built_model_id: int | None = field(default=None, init=False, repr=False)

    def __deepcopy__(self, memo=None):
        """Preserve identity: the parent is the one latent."""
        return self

    def split(self, name: str, **selection) -> "SplitRef":
        """Create a thin reference to a labeled slice of the parent."""
        return SplitRef(parent=self, name=name, selection=selection)

    @property
    def dim(self) -> str:
        """The single dim of the parent prior."""
        dims = self.prior.dims
        return dims[0] if isinstance(dims, tuple) else dims

    def _ensure_built(self, model: pm.Model) -> None:
        """Build the parent variable once for ``model``."""
        if self._built_model_id == id(model):
            return
        self.prior.create_variable(self.name, xdist=True)
        self._built_model_id = id(model)

    def create_variable(self, name: str | None = None, xdist: bool = True):
        """Build (or return) the parent variable."""
        model = pm.modelcontext(None)
        self._ensure_built(model)
        return model[self.name]

    def _output(self, model: pm.Model, key: str | None):
        """Serve the parent variable."""
        return model[self.name]

    def to_dict(self) -> dict:
        """Serialize to a plain dict (no registry entry)."""
        return {"prior": self.prior.to_dict(), "name": self.name}

    @classmethod
    def from_dict(cls, data: dict) -> "Splitable":
        """Deserialize from a plain dict."""
        prior = data["prior"]
        if isinstance(prior, dict):
            prior = deserialize(prior)
        return cls(prior=prior, name=data["name"])


@serialization.register(parent_attr="parent")
@dataclass
class SplitRef(CoupledRef):
    """Prototype ref: a labeled slice of a ``Splitable`` parent."""

    _parent_cls = Splitable

    parent: Splitable
    name: str
    selection: dict[str, list[str]]

    def __post_init__(self) -> None:
        """The split must name the parent dim; labels wait for coords."""
        if self.parent.dim not in self.selection:
            raise ValueError(
                f"split must select the parent dim {self.parent.dim!r}. "
                f"Example: s.split({self.name!r}, {self.parent.dim}=[...])"
            )

    @property
    def dims(self) -> tuple[str, ...]:
        """The split's own dim."""
        return (self.name,)

    def _build(self, parent_var, name: str, xdist: bool):
        """Slice the parent output and rename to this split's dim."""
        model = pm.modelcontext(None)
        parent_dim = self.parent.dim
        labels = [str(label) for label in self.selection[parent_dim]]

        coords = [str(c) for c in model.coords.get(parent_dim, ())]
        missing = [label for label in labels if label not in coords]
        if missing:
            raise ValueError(
                f"split {self.name!r} selects labels {missing} that are "
                f"not coordinates of dim {parent_dim!r}. Available: {coords}"
            )
        if self.name in model.coords:
            given = [str(c) for c in model.coords[self.name]]
            if given != labels:
                raise ValueError(
                    f"split {self.name!r} selects {labels}, but dim "
                    f"{self.name!r} already has coordinates {given}"
                )
        else:
            model.add_coord(self.name, labels)

        positions = [coords.index(label) for label in labels]
        parent_rv = model[self.parent.name]
        child = ptx.as_xtensor(
            parent_rv.isel(**{parent_dim: positions}).values,
            dims=(self.name,),
        )
        return pmd.Deterministic(name, child, dims=(self.name,))


def make_config() -> dict:
    """Config with one Splitable and two splits over disjoint labels."""
    s = Splitable(Prior("Normal", mu=0, sigma=1, dims="covariate"))
    return {
        "s": s,
        "a": s.split("term_a", covariate=["a", "b"]),
        "b": s.split("term_b", covariate=["c", "d"]),
    }


def build_model(config: dict) -> pm.Model:
    """Build the model the config describes; return it inside its context."""
    with pm.Model(coords={"covariate": COVARIATES}) as model:
        config["a"].create_variable("a_coef")
        config["b"].create_variable("b_coef")
    return model


def test_two_splits_share_one_parent_variable() -> None:
    model = build_model(make_config())
    assert "splitable" in model.named_vars
    assert set(model.named_vars) >= {"a_coef", "b_coef"}


def test_split_values_match_the_parent() -> None:
    s = Splitable(Prior("Normal", mu=0, sigma=1, dims="covariate"))
    a = s.split("term_a", covariate=["a", "b"])
    b = s.split("term_b", covariate=["c", "d"])
    with pm.Model(coords={"covariate": COVARIATES}):
        parent = s.create_variable()
        a_var = a.create_variable("a_coef")
        b_var = b.create_variable("b_coef")
        parent_draw, a_draw, b_draw = pm.draw([parent, a_var, b_var], random_seed=0)
    np.testing.assert_array_equal(a_draw, parent_draw[:2])
    np.testing.assert_array_equal(b_draw, parent_draw[2:])


def test_split_registers_its_own_coords() -> None:
    model = build_model(make_config())
    assert list(model.coords["term_a"]) == ["a", "b"]
    assert list(model.coords["term_b"]) == ["c", "d"]


def test_deepcopy_never_duplicates_the_parent() -> None:
    """Deepcopying any part of a config keeps one parent object."""
    config = make_config()
    copied = copy.deepcopy(config)
    assert copied["a"].parent is copied["b"].parent
    assert copied["a"].parent is copied["s"]
    assert copied["a"].parent is config["a"].parent

    copied_ref = copy.deepcopy(config["a"])
    assert copied_ref.parent is config["a"].parent


def test_library_load_path_restores_sharing() -> None:
    """The registry-driven merge fixes the two-models bug on load."""
    saved = serialization.serialize_model_config(make_config())
    saved = json.loads(json.dumps(saved))
    loaded = serialization.deserialize_model_config(saved)
    a, b = loaded["a"], loaded["b"]
    assert isinstance(a, SplitRef) and isinstance(b, SplitRef)
    assert a.parent is b.parent


def test_config_roundtrip_builds_the_same_model() -> None:
    assert_config_roundtrip(make_config(), build_model)


@pytest.mark.parametrize(
    "selection, match",
    [
        ({"covariate": ["a", "x"]}, "not coordinates"),
        ({}, "must select the parent dim"),
    ],
)
def test_invalid_selection_raises(selection: dict, match: str) -> None:
    s = Splitable(Prior("Normal", mu=0, sigma=1, dims="covariate"))
    with (
        pm.Model(coords={"covariate": COVARIATES}),
        pytest.raises(ValueError, match=match),
    ):
        ref = s.split("term_a", **selection)
        ref.create_variable("a_coef")


def test_split_conflicting_coords_raises() -> None:
    s = Splitable(Prior("Normal", mu=0, sigma=1, dims="covariate"))
    ref = s.split("term_a", covariate=["a", "b"])
    with pm.Model(coords={"covariate": COVARIATES, "term_a": ["c", "d"]}):
        with pytest.raises(ValueError, match="already has coordinates"):
            ref.create_variable("a_coef")


def test_split_selection_must_come_from_parent_dim() -> None:
    s = Splitable(Prior("Normal", mu=0, sigma=1, dims="covariate"))
    with pytest.raises(ValueError, match="must select the parent dim"):
        s.split("term_a")
