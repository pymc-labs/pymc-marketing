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
"""Save, load, and specification round-trip contracts of the experimental SCM."""

import json
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from shutil import copytree

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Censored, Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.experimental.terms._serialize import spec_from_dict, spec_to_dict
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, YearlyFourier
from pymc_marketing.serialization import SerializationError, serialization
from pymc_marketing.special_priors import LaplacePrior
from pymc_marketing.terms import (
    Data,
    Dot,
    Equation,
    Intercept,
    ModelTerm,
    Parameter,
    Sum,
    Transform,
)

SAMPLE_KWARGS = {
    "draws": 30,
    "tune": 40,
    "chains": 1,
    "cores": 1,
    "random_seed": 17,
    "progressbar": False,
    "compute_convergence_checks": False,
}
DATES = pd.date_range("2025-01-06", periods=14, freq="W-MON")
FUTURE_DATES = pd.date_range(DATES[-1], periods=4, freq="W-MON")[1:]
CHANNELS = ["tv", "search"]


def _training() -> xr.Dataset:
    rng = np.random.default_rng(5)
    return xr.Dataset(
        {
            "spend": (("date", "channel"), rng.uniform(size=(len(DATES), 2))),
            "controls": (("date", "control"), rng.normal(size=(len(DATES), 1))),
            "sales": ("date", rng.normal(3, 0.3, len(DATES))),
            "orders": ("date", rng.poisson(2, len(DATES))),
            "lift": ("study", [0.5, 0.7]),
        },
        coords={
            "date": DATES,
            "channel": CHANNELS,
            "control": ["price"],
            "study": ["a", "b"],
        },
    )


def _future() -> xr.Dataset:
    rng = np.random.default_rng(6)
    return xr.Dataset(
        {
            "spend": (("date", "channel"), rng.uniform(size=(len(FUTURE_DATES), 2))),
            "controls": (("date", "control"), rng.normal(size=(len(FUTURE_DATES), 1))),
        },
        coords={"date": FUTURE_DATES, "channel": CHANNELS, "control": ["price"]},
    )


def _recipe() -> tuple[Equation, ...]:
    # Labels deliberately in the reverse of the data order.
    sigma = xr.DataArray([1.0, 2.0], dims="channel", coords={"channel": CHANNELS[::-1]})
    slope = Parameter("slope", Prior("Normal", sigma=0.5))
    contribution = (
        Data("spend")
        >> GeometricAdstock(l_max=2)
        >> LogisticSaturation(priors={"beta": Prior("HalfNormal", sigma=sigma)})
    ).named("channel_contribution")
    seasonality = YearlyFourier(
        n_order=1, prior=LaplacePrior(mu=0, b=Prior("HalfNormal"), dims="fourier")
    )
    sales = Equation(
        observed="sales",
        mu=Intercept(prior=Prior("Normal", mu=3))
        + contribution.sum("channel")
        + Dot(var_name="controls", prior=Prior("Normal", dims="control"))
        + seasonality,
        likelihood=Prior("Normal", sigma=Prior("HalfNormal")),
    )
    # Seasonality and media are shared with sales, so they must stay shared on load.
    orders = Equation(
        observed="orders",
        mu=Transform(slope * contribution.sum("channel") + seasonality, pmd.math.exp),
        likelihood=Prior("Poisson"),
    )
    lift = Equation(observed="lift", mu=slope, likelihood=Prior("Normal", sigma=0.2))
    return sales, orders, lift


@pytest.fixture(scope="module")
def fitted() -> SCM:
    scm = SCM(*_recipe())
    scm.fit(_training(), **SAMPLE_KWARGS)
    return scm


@pytest.fixture(scope="module")
def saved_directory(fitted: SCM, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("scm-io") / "model.zarr"
    fitted.save(path)
    return path


@pytest.fixture
def model_metadata(saved_directory: Path, tmp_path: Path) -> Path:
    return copytree(saved_directory, tmp_path / saved_directory.name) / "zarr.json"


def test_preflight_is_data_free_and_preserves_shared_terms_without_zarr(monkeypatch):
    monkeypatch.setitem(sys.modules, "zarr", None)
    slope = Parameter("effect", Prior("Normal", dims="group"))
    mean = (slope * Data("dose")).named("mean_response")
    scm = SCM(
        Equation(observed="reading", mu=mean), Equation(observed="other", mu=mean)
    )
    scm.check_serializable()
    assert scm.model is None and scm.idata is None
    assert scm.terms["mean_response"] is mean
    assert scm.equations[0].mu is scm.equations[1].mu


@pytest.mark.parametrize("upper", [10.0, np.inf])
def test_preflight_preserves_censored_limits_and_dimension_labels(upper):
    prior = Censored(Prior("Normal", dims="group"), lower=0, upper=upper)
    scm = SCM(Equation(observed="y", mu=Parameter("location", prior)))
    scm.check_serializable()
    (rebuilt,) = spec_from_dict(json.loads(json.dumps(spec_to_dict(scm.equations))))
    assert rebuilt.mu.prior.dims == ("group",)
    assert rebuilt.mu.prior.upper == upper
    assert rebuilt.mu.prior.lower == 0


def test_preflight_identifies_nested_unregistered_function_without_requiring_a_fit():
    term = Transform(Data("probe"), lambda x: x * 2)
    scm = SCM(Equation(observed="y", mu=term))
    with pytest.raises(
        SerializationError,
        match=r"Equation.parameters.*'mu'.*Transform.func.*not serializable",
    ):
        scm.check_serializable()
    scm.validate(xr.Dataset({"y": 2.0, "probe": 1.0}))


def test_preflight_rejects_configuration_lost_by_registered_constructor():
    @dataclass
    class Scaled(ModelTerm):
        scale: float = field(default=1.0, init=False)

        def create_variable(self):
            return self.scale

    serialization.register("tests.experimental.PreflightScaled", Scaled)
    term = Scaled()
    term.scale = 7.0
    scm = SCM(Equation(observed="y", mu=term))
    with pytest.raises(SerializationError, match=r"Scaled.*scale"):
        scm.check_serializable()


def test_explicit_array_recipe_preserves_declared_and_absent_frequency():
    @dataclass
    class CalendarSetting(ModelTerm):
        setting: xr.DataArray

        def create_variable(self):
            return int(self.setting.get_index("step").freq is not None)

    serialization.register("tests.experimental.CalendarSetting", CalendarSetting)
    setting = xr.DataArray([1, 2, 3], dims="step", coords={"step": DATES[:3]})
    for labels in (DATES[:3], pd.DatetimeIndex(DATES[:3].values)):
        term = CalendarSetting(setting.assign_coords(step=labels))
        scm = SCM(Equation(observed="y", mu=term))
        scm.check_serializable()
        (rebuilt,) = spec_from_dict(json.loads(json.dumps(spec_to_dict(scm.equations))))
        assert rebuilt.mu.setting.get_index("step").freq == labels.freq
        assert rebuilt.mu.create_variable() == term.create_variable()


def test_preflight_distinguishes_bound_callbacks_from_lost_private_state():
    @dataclass
    class Adjusted(ModelTerm):
        offset: float

        def __post_init__(self):
            self._scale = self.offset / 2
            self.callback = self.adjust
            self._distribution = partial(pm.Normal.dist, mu=self.offset)
            self._index = {self.offset: pd.Index(["left", "right"])}
            self._calendar = pd.date_range("2025-01-01", periods=3, freq="D")
            self._callbacks = [self.adjust, pm.Normal.dist]
            self._bounds = (self.offset / 2, self.offset * 2)

        def adjust(self):
            return self._scale * self.offset

        def create_variable(self):
            return self.callback()

    serialization.register("tests.experimental.PreflightAdjusted", Adjusted)
    term = Adjusted(np.float64(2.0))
    scm = SCM(Equation(observed="y", mu=term))
    scm.check_serializable()
    term._scale = 3.0
    with pytest.raises(SerializationError, match=r"Adjusted.*_scale"):
        scm.check_serializable()
    term._scale = term.offset / 2
    # The same timestamps need not have the same frequency metadata.
    term._calendar.freq = None
    with pytest.raises(SerializationError, match=r"Adjusted.*_calendar"):
        scm.check_serializable()


def test_spec_round_trip_rebuilds_the_same_joint_model() -> None:
    roots = _recipe()
    restored = spec_from_dict(json.loads(json.dumps(spec_to_dict(roots))))

    original = SCM(*roots).build_model(_training())
    rebuilt = SCM(*restored).build_model(_training())

    assert rebuilt.named_vars_to_dims == original.named_vars_to_dims
    assert [rv.name for rv in rebuilt.free_RVs] == [rv.name for rv in original.free_RVs]
    rng = np.random.default_rng(0)
    point = {
        name: value + rng.normal(scale=0.3, size=np.shape(value))
        for name, value in original.initial_point().items()
    }
    np.testing.assert_allclose(
        rebuilt.compile_logp()(point), original.compile_logp()(point), rtol=1e-12
    )


@pytest.mark.parametrize("suffix", [".zarr", ".zarr.zip"])
def test_loaded_model_forecasts_like_the_fitted_one(
    fitted: SCM, tmp_path: Path, request: pytest.FixtureRequest, suffix: str
) -> None:
    if suffix == ".zarr":
        path = request.getfixturevalue("saved_directory")
        attributes = json.loads((path / "zarr.json").read_text())["attributes"]
        assert attributes["spec"]["format"] == "pymc_marketing.experimental.SCM/1"
        assert {"spec", "versions", "logp_check"} <= attributes.keys()
    else:
        path = tmp_path / "model.zarr.zip"
        fitted.save(path)

    options = {
        "var_names": ["sales", "channel_contribution"],
        "random_seed": 4,
        "progressbar": False,
    }
    with SCM.load(path) as loaded:
        xr.testing.assert_allclose(
            loaded.sample_posterior_predictive(_future(), **options),
            fitted.sample_posterior_predictive(_future(), **options),
        )
        assert sorted(loaded.idata.children) == [
            "observed_data",
            "posterior",
            "sample_stats",
        ]


def test_load_rejects_intercept_prior_drift_unless_check_is_disabled(
    fitted: SCM, model_metadata: Path
) -> None:
    content = json.loads(model_metadata.read_text())
    spec = content["attributes"]["spec"]
    intercept = next(
        node
        for node in spec["nodes"].values()
        if node["__type__"].endswith("terms.Intercept")
    )
    intercept["fields"]["prior"]["$prior"]["parameters"]["mu"] = 5
    model_metadata.write_text(json.dumps(content))

    path = model_metadata.parent
    with pytest.raises(ValueError, match="saved log-density for aggregate"):
        SCM.load(path)
    with SCM.load(path, check=False) as loaded:
        xr.testing.assert_identical(
            loaded.idata["posterior"].to_dataset(),
            fitted.idata["posterior"].to_dataset(),
        )


def _set_saved_format(model_metadata: Path, saved_format: str) -> None:
    content = json.loads(model_metadata.read_text())
    content["attributes"]["spec"]["format"] = saved_format
    model_metadata.write_text(json.dumps(content))


def test_load_rejects_legacy_gam_format_without_numerical_check(
    model_metadata: Path,
) -> None:
    _set_saved_format(model_metadata, "pymc_marketing.experimental.GAM/1")

    with pytest.raises(
        SerializationError, match=r"Unsupported saved model format .*GAM/1"
    ):
        SCM.load(model_metadata.parent, check=False)


def test_load_rejects_unknown_scm_format(model_metadata: Path) -> None:
    _set_saved_format(model_metadata, "pymc_marketing.experimental.SCM/99")

    match = r"Unsupported saved model format .*SCM/99"
    with pytest.raises(SerializationError, match=match):
        SCM.load(model_metadata.parent)
    with pytest.raises(SerializationError, match=match):
        SCM.load(model_metadata.parent, check=False)


def test_save_rejects_unsaveable_terms_and_paths(fitted: SCM, tmp_path: Path) -> None:
    with pytest.raises(SerializationError):
        serialization.serialize(Sum([Data("spend")]))
    with pytest.raises(ValueError, match="zarr"):
        fitted.save(tmp_path / "model.nc")


def test_numpy_prior_arrays_survive_json_round_trip_with_their_log_density():
    location = Parameter(
        "location",
        Prior("Normal", mu=np.asarray(1.5), sigma=np.asarray(0.5)),
    )
    roots = (
        Equation(
            observed="y",
            mu=location + 0.25,
            likelihood=Prior("Normal", sigma=1),
        ),
    )
    restored = spec_from_dict(json.loads(json.dumps(spec_to_dict(roots))))
    data = xr.Dataset({"y": 0.4})
    point = {"location": 1.1}
    expected = (
        -0.5 * ((1.1 - 1.5) / 0.5) ** 2
        - np.log(0.5)
        - 0.5 * np.log(2 * np.pi)
        - 0.5 * (0.4 - 1.35) ** 2
        - 0.5 * np.log(2 * np.pi)
    )

    for equations in (roots, restored):
        model = SCM(*equations).build_model(data)
        np.testing.assert_allclose(model.compile_logp()(point), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param(lambda spec: {"$ref": spec["roots"][0]}, id="dependency-cycle"),
        pytest.param(lambda spec: {"$ref": "missing-node"}, id="missing-node"),
        pytest.param(lambda spec: {"$unknown": None}, id="unknown-value-tag"),
        pytest.param(
            lambda spec: {"$ref": spec["roots"][0], "$map": {}},
            id="ambiguous-value-tags",
        ),
    ],
)
def test_spec_rejects_corrupted_parameter_references(invalid_value):
    spec = spec_to_dict((Equation(observed="y", mu=Parameter("location")),))
    root = spec["nodes"][spec["roots"][0]]
    root["fields"]["parameters"]["$map"]["mu"] = invalid_value(spec)

    with pytest.raises(SerializationError):
        spec_from_dict(spec)


def test_spec_rejects_a_registered_non_term_class():
    spec = spec_to_dict((Equation(observed="y", mu=Parameter("location")),))
    spec["nodes"][spec["roots"][0]]["__type__"] = (
        "pymc_marketing.special_priors.LaplacePrior"
    )

    with pytest.raises(SerializationError):
        spec_from_dict(spec)


def test_spec_round_trips_a_term_registered_under_a_string_key():
    class StableParameter(Parameter):
        pass

    serialization.register("tests.experimental.StableParameter", StableParameter)
    spec = spec_to_dict((Equation(observed="y", mu=StableParameter("location")),))
    root = spec["nodes"][spec["roots"][0]]
    mu_node = spec["nodes"][root["fields"]["parameters"]["$map"]["mu"]["$ref"]]

    assert mu_node["__type__"] == "tests.experimental.StableParameter"
    (restored,) = spec_from_dict(json.loads(json.dumps(spec)))
    assert type(restored.mu) is StableParameter


def test_spec_rejects_a_non_equation_root():
    spec = spec_to_dict((Equation(observed="y", mu=Data("x")),))
    root = spec["nodes"][spec["roots"][0]]
    spec["roots"] = [root["fields"]["parameters"]["$map"]["mu"]["$ref"]]

    with pytest.raises(SerializationError):
        spec_from_dict(spec)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({1: 2.0}, id="non-string-mapping-key"),
        pytest.param(object(), id="unsupported-value"),
    ],
)
def test_spec_rejects_values_without_a_lossless_representation(value):
    with pytest.raises(SerializationError):
        spec_to_dict((Equation(observed="y", mu=value),))


def test_load_rejects_a_zarr_store_without_a_model_spec(model_metadata: Path) -> None:
    content = json.loads(model_metadata.read_text())
    del content["attributes"]["spec"]
    model_metadata.write_text(json.dumps(content))

    with pytest.raises(ValueError, match=r"not a model saved by SCM\.save"):
        SCM.load(model_metadata.parent)
