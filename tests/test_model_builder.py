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
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import graphviz
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.deserialize import DeserializableError
from pymc_extras.prior import Prior
from rich.table import Table

import pymc_marketing.serialization as serialization_module
from pymc_marketing.data.idata.io import load_idata
from pymc_marketing.hsgp_kwargs import HSGPKwargs
from pymc_marketing.model_builder import (
    DifferentModelError,
    ModelBuilder,
    ModelIO,
    RegressionModelBuilder,
    create_sample_kwargs,
)
from pymc_marketing.r2d2 import R2D2
from pymc_marketing.serialization import serialization


@pytest.fixture(scope="module")
def toy_X():
    x = np.linspace(start=0, stop=1, num=100)
    return pd.DataFrame({"input": x})


@pytest.fixture(scope="module")
def toy_y(toy_X):
    rng = np.random.default_rng(42)
    y = 5 * toy_X["input"] + 3
    y = y + rng.normal(0, 1, size=len(toy_X))
    y = pd.Series(y, name="different name than output")
    return y


@pytest.fixture(scope="module")
def fitted_regression_model_instance(toy_X, toy_y, mock_pymc_sample):
    sampler_config = {
        "draws": 100,
        "tune": 100,
        "chains": 2,
        "target_accept": 0.95,
    }
    model_config = {
        "a": {"loc": 0, "scale": 10, "dims": ("numbers",)},
        "b": {"loc": 0, "scale": 10},
        "obs_error": 2,
    }
    model = RegressionModelBuilderTest(
        model_config=model_config,
        sampler_config=sampler_config,
        test_parameter="test_parameter",
    )
    model.fit(
        toy_X,
        toy_y,
        chains=1,
        draws=100,
        tune=100,
    )
    return model


@pytest.fixture(scope="module")
def not_fitted_regression_model_instance():
    sampler_config = {"draws": 100, "tune": 100, "chains": 2, "target_accept": 0.95}
    model_config = {
        "a": {"loc": 0, "scale": 10, "dims": ("numbers",)},
        "b": {"loc": 0, "scale": 10},
        "obs_error": 2,
    }
    return RegressionModelBuilderTest(
        model_config=model_config,
        sampler_config=sampler_config,
        test_parameter="test_paramter",
    )


@pytest.fixture(scope="module")
def toy_data(toy_X, toy_y):
    """Create a combined dataset for DataRegressionModelBuilderTest."""
    data = toy_X.copy()
    data["output"] = toy_y
    return data


@pytest.fixture(scope="module")
def fitted_base_model_instance(toy_data, mock_pymc_sample):
    sampler_config = {
        "draws": 100,
        "tune": 100,
        "chains": 2,
        "target_accept": 0.95,
    }
    model_config = {
        "mu_loc": 0,
        "mu_scale": 1,
        "sigma_scale": 1,
    }
    model = ModelBuilderTest(
        model_config=model_config,
        sampler_config=sampler_config,
        test_parameter="test_parameter",
    )
    model.fit(
        chains=1,
        draws=100,
        tune=100,
    )
    return model


class RegressionModelBuilderTest(RegressionModelBuilder):
    """Test class for RegressionModelBuilder with X and y data arguments."""

    def __init__(self, model_config=None, sampler_config=None, test_parameter=None):
        self.test_parameter = test_parameter
        super().__init__(model_config=model_config, sampler_config=sampler_config)

    _model_type = "test_model"
    version = "0.1"

    def build_model(self, X: pd.DataFrame, y: pd.Series):
        coords = {"numbers": np.arange(len(X))}

        with pm.Model(coords=coords) as self.model:
            x = pm.Data("x", X["input"].values)
            y_data = pm.Data("y_data", y)

            # prior parameters
            a_loc = self.model_config["a"]["loc"]
            a_scale = self.model_config["a"]["scale"]
            b_loc = self.model_config["b"]["loc"]
            b_scale = self.model_config["b"]["scale"]
            obs_error = self.model_config["obs_error"]

            # priors
            a = pm.Normal(
                "a",
                a_loc,
                sigma=a_scale,
                dims=self.model_config["a"]["dims"],
            )
            b = pm.Normal("b", b_loc, sigma=b_scale)
            obs_error = pm.HalfNormal("σ_model_fmc", obs_error)

            # observed data
            pm.Normal("output", a + b * x, obs_error, shape=x.shape, observed=y_data)

    def create_idata_attrs(self):
        attrs = super().create_idata_attrs()
        attrs["test_parameter"] = json.dumps(self.test_parameter)

        return attrs

    @property
    def output_var(self):
        return "output"

    def _data_setter(self, X: pd.DataFrame, y: pd.Series | None = None):
        with self.model:
            pm.set_data({"x": X["input"].values})
            if y is not None:
                y = y.values if isinstance(y, pd.Series) else y
                pm.set_data({"y_data": y})

    @property
    def _serializable_model_config(self):
        return self.model_config

    @property
    def default_model_config(self) -> dict:
        return {
            "a": {"loc": 0, "scale": 10, "dims": ("numbers",)},
            "b": {"loc": 0, "scale": 10},
            "obs_error": 2,
        }

    @property
    def default_sampler_config(self) -> dict:
        return {
            "draws": 1_000,
            "tune": 1_000,
            "chains": 3,
            "target_accept": 0.95,
        }


class ModelBuilderTest(ModelBuilder):
    """Test class for ModelBuilder base class."""

    def __init__(self, model_config=None, sampler_config=None, test_parameter=None):
        self.test_parameter = test_parameter
        super().__init__(model_config=model_config, sampler_config=sampler_config)

    _model_type = "base_test_model"
    version = "0.1"

    def build_model(self, **kwargs):
        # This is a simple model for testing the ModelBuilder base class
        with pm.Model() as self.model:
            # Very simple model to avoid compilation issues
            pm.Normal("test", 0, 1)

    def build_from_idata(self, idata: xr.DataTree) -> None:
        self.build_model()

    def create_idata_attrs(self):
        attrs = super().create_idata_attrs()
        attrs["test_parameter"] = json.dumps(self.test_parameter)
        return attrs

    @property
    def _serializable_model_config(self):
        return self.model_config

    @property
    def default_model_config(self) -> dict:
        return {"mu_loc": 0, "mu_scale": 1, "sigma_scale": 1}

    @property
    def default_sampler_config(self) -> dict:
        return {
            "draws": 1_000,
            "tune": 1_000,
            "chains": 3,
            "target_accept": 0.95,
        }

    @property
    def output_var(self) -> str:
        return "output"

    def fit(self, **kwargs):
        """Override fit method for ModelBuilderTest."""
        if not hasattr(self, "model"):
            self.build_model()

        sampler_kwargs = create_sample_kwargs(
            self.sampler_config,
            kwargs.get("progressbar"),
            kwargs.get("random_seed"),
            **kwargs,
        )
        with self.model:
            idata = pm.sample(**sampler_kwargs)

        if self.idata:
            self.idata.update(idata)
        else:
            self.idata = idata

        self.set_idata_attrs(self.idata)
        return self.idata


@pytest.mark.parametrize(
    "model_class,expected_type,test_config",
    [
        (RegressionModelBuilderTest, "test_model", {"obs_error": 3}),
        (ModelBuilderTest, "base_test_model", {"obs_error": 3}),
        (RegressionModelBuilderTest, "test_model", {"mu_loc": 5}),
    ],
)
def test_model_configuration(model_class, expected_type, test_config):
    """Test model and sampler configuration for all model types."""
    default = model_class()
    assert default.model_config == default.default_model_config
    assert default.sampler_config == default.default_sampler_config
    assert default._model_type == expected_type

    nondefault = model_class(model_config=test_config, sampler_config={"draws": 42})
    assert nondefault.model_config != nondefault.default_model_config
    assert nondefault.sampler_config != nondefault.default_sampler_config
    assert nondefault.model_config == default.model_config | test_config
    assert nondefault.sampler_config == default.sampler_config | {"draws": 42}


def test_model_config_warns_on_unused_keys():
    """Unknown model_config keys should warn so typos are not silently ignored."""
    with pytest.warns(UserWarning, match="not used by the model"):
        ModelBuilderTest(model_config={"mu_loc": 5, "typo_key": 1})


def test_model_config_no_warning_for_valid_keys(recwarn):
    """No unused-key warning is raised when every key is a valid default key."""
    ModelBuilderTest(model_config={"mu_loc": 5})
    assert not [w for w in recwarn if "not used by the model" in str(w.message)]


def test_model_config_no_warning_for_skipped_keys(recwarn):
    """No unused-key warning for keys listed in _skipped_config_keys."""

    class SkippedKeysModel(ModelBuilderTest):
        _skipped_config_keys = {"extra_a", "extra_b"}

    SkippedKeysModel(model_config={"extra_a": 1, "extra_b": 2})
    assert not [w for w in recwarn if "not used by the model" in str(w.message)]


def test_model_config_warns_on_non_skipped_keys():
    """Keys not in defaults or _skipped_config_keys still warn."""

    class SkippedKeysModel(ModelBuilderTest):
        _skipped_config_keys = {"extra_a"}

    with pytest.warns(UserWarning, match="not used by the model"):
        SkippedKeysModel(model_config={"extra_a": 1, "typo_key": 2})


@pytest.mark.parametrize(
    "test_case,model_class,method,expected_error,args",
    [
        (
            "save_without_fit",
            RegressionModelBuilderTest,
            "save",
            "The model hasn't been fit yet",
            ["test"],
        ),
    ],
)
def test_error_handling(test_case, model_class, method, expected_error, args):
    """Test various error conditions."""
    model = model_class()
    with pytest.raises(RuntimeError, match=expected_error):
        getattr(model, method)(*args)


def test_model_io_comprehensive():
    """Comprehensive test of ModelIO mixin functionality."""
    # Test with different model types
    regression_model = RegressionModelBuilderTest(test_parameter="test_parameter")
    base_model = ModelBuilderTest(test_parameter="test_parameter")

    # Test that all have unique IDs
    ids = [regression_model.id, base_model.id]
    assert len(set(ids)) == 2

    # Test that all have proper model types and versions
    assert regression_model._model_type == "test_model"
    assert base_model._model_type == "base_test_model"
    assert regression_model.version == "0.1"
    assert base_model.version == "0.1"

    # Test attrs creation
    attrs = regression_model.create_idata_attrs()
    required_keys = {"id", "model_type", "version", "sampler_config", "model_config"}
    assert all(key in attrs for key in required_keys)
    assert attrs["model_type"] == "test_model"
    assert attrs["version"] == "0.1"
    assert attrs["test_parameter"] == '"test_parameter"'

    # Test set_idata_attrs
    with pm.Model() as simple_model:
        pm.Normal("test", 0, 1)

    fake_idata = pm.sample_prior_predictive(
        draws=10, model=simple_model, random_seed=1234
    )
    fake_idata["/posterior"] = fake_idata["/prior"].to_dataset()

    result_idata = regression_model.set_idata_attrs(fake_idata)
    assert result_idata.attrs["id"] == regression_model.id
    assert result_idata.attrs["model_type"] == regression_model._model_type
    assert result_idata.attrs["version"] == regression_model.version

    # Test error when no idata provided
    with pytest.raises(RuntimeError, match=r"No idata provided to set attrs on"):
        regression_model.set_idata_attrs(None)


@pytest.mark.parametrize(
    "method_name",
    ["sample_prior_predictive", "sample_posterior_predictive", "predict_posterior"],
)
def test_pred_alias_no_longer_accepted(
    fitted_regression_model_instance, toy_X, method_name
):
    """X_pred used to be a deprecated alias for X. After deprecation removal,
    X is a required positional argument, so passing only X_pred raises TypeError.
    """
    method = getattr(fitted_regression_model_instance, method_name)
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'X'"):
        method(X_pred=toy_X)


def test_data_validation_comprehensive():
    """Comprehensive test of data validation in RegressionModelBuilder."""
    model = RegressionModelBuilderTest()

    # Test _validate_data method
    X = np.array([[1, 2], [3, 4]])
    y = np.array([1, 2])

    # Test with X and y
    X_valid, y_valid = model._validate_data(X, y)
    assert isinstance(X_valid, np.ndarray)
    assert isinstance(y_valid, np.ndarray)

    # Test with only X
    X_valid_only = model._validate_data(X)
    assert isinstance(X_valid_only, np.ndarray)

    # Test with pandas DataFrame and Series
    X_df = pd.DataFrame(X, columns=["a", "b"])
    y_series = pd.Series(y)
    X_valid_df, y_valid_series = model._validate_data(X_df, y_series)
    assert isinstance(X_valid_df, np.ndarray)
    assert isinstance(y_valid_series, np.ndarray)

    # Test output variable conflict
    X_with_output = pd.DataFrame({"input": [1, 2, 3]})
    X_with_output["output"] = pd.Series([1, 2, 3])

    with pytest.raises(ValueError, match=r"X includes a column named 'output'"):
        model.fit(X_with_output, pd.Series([1, 2, 3]))


def test_graphviz_and_requires_model():
    """Test graphviz functionality and requires_model decorator."""
    model = RegressionModelBuilderTest()

    # Test that graphviz and table fail before model is built
    with pytest.raises(RuntimeError, match=r"The model hasn't been built yet"):
        model.graphviz()

    with pytest.raises(RuntimeError, match=r"The model hasn't been built yet"):
        model.table()

    # Test that they work after model is built
    model.build_model(pd.DataFrame({"input": [1, 2, 3]}), pd.Series([1, 2, 3]))
    assert isinstance(model.graphviz(), graphviz.graphs.Digraph)
    assert isinstance(model.table(), Table)


def test_model_config_formatting_comprehensive():
    """Comprehensive test of model config formatting."""
    model = RegressionModelBuilderTest()

    # Test with empty config
    empty_config = {}
    formatted = model._model_config_formatting(empty_config)
    assert formatted == {}

    # Test with nested dicts but no lists
    simple_config = {"a": {"b": "c"}}
    formatted = model._model_config_formatting(simple_config)
    assert formatted == simple_config

    # Test with mixed types (original test)
    model_config = {
        "a": {
            "loc": [0, 0],
            "scale": 10,
            "dims": [
                "x",
            ],
        },
    }
    converted_model_config = model._model_config_formatting(model_config)
    np.testing.assert_equal(converted_model_config["a"]["dims"], ("x",))
    np.testing.assert_equal(converted_model_config["a"]["loc"], np.array([0, 0]))

    # Test with mixed types (edge cases)
    mixed_config = {"a": {"dims": ["x", "y"], "loc": [1, 2], "scale": 10}}
    formatted = model._model_config_formatting(mixed_config)
    assert formatted["a"]["dims"] == ("x", "y")
    assert isinstance(formatted["a"]["loc"], np.ndarray)
    assert formatted["a"]["scale"] == 10


def test_idata_accessors_comprehensive():
    """Comprehensive test of idata accessor properties."""
    model = RegressionModelBuilderTest()

    # Test that accessors fail when no idata is available
    with pytest.raises(RuntimeError, match=r"The model hasn't been fit yet"):
        model.posterior

    with pytest.raises(RuntimeError, match=r"The model hasn't been sampled yet"):
        model.prior

    with pytest.raises(RuntimeError, match=r"The model hasn't been sampled yet"):
        model.prior_predictive

    with pytest.raises(RuntimeError, match=r"The model hasn't been fit yet"):
        model.posterior_predictive

    with pytest.raises(
        RuntimeError, match="Call the 'sample_posterior_predictive' method"
    ):
        model.predictions

    # Test fit_result accessor
    with pytest.raises(RuntimeError, match=r"The model hasn't been fit yet"):
        model.fit_result


def test_save_input_params(fitted_regression_model_instance):
    assert (
        fitted_regression_model_instance.idata.attrs["test_parameter"]
        == '"test_parameter"'
    )


def test_has_pymc_marketing_version(fitted_regression_model_instance):
    assert "pymc_marketing_version" in fitted_regression_model_instance.posterior.attrs


def test_base_model_save_load(fitted_base_model_instance):
    """Test save/load functionality for BaseRegressionModelBuilderTest."""
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
    fitted_base_model_instance.save(temp.name)

    test_builder2 = ModelBuilderTest.load(temp.name)

    assert set(fitted_base_model_instance.idata.groups) == set(
        test_builder2.idata.groups
    )
    assert fitted_base_model_instance.id == test_builder2.id
    assert fitted_base_model_instance.model_config == test_builder2.model_config
    assert fitted_base_model_instance.sampler_config == test_builder2.sampler_config
    temp.close()


def test_save_forwards_backend_kwargs(fitted_regression_model_instance, tmp_path):
    """An unknown ``engine`` reaches the xarray backend."""
    with pytest.raises(ValueError, match="engine"):
        fitted_regression_model_instance.save(
            tmp_path / "model.nc", engine="not-a-backend"
        )


@pytest.mark.parametrize("path_factory", [str, Path], ids=["str", "path"])
@pytest.mark.parametrize("suffix", [".nc", ".zarr"], ids=["netcdf", "zarr"])
def test_save_with_kwargs_integration(
    fitted_regression_model_instance, tmp_path, path_factory, suffix
):
    """Test save function with actual kwargs (integration test)"""

    file_path = tmp_path / f"model_results{suffix}"
    path_arg = path_factory(file_path)

    # Test with specific groups - this tests that kwargs are passed through
    fitted_regression_model_instance.save(path_arg, groups=["posterior"])

    # Verify file was created successfully
    assert file_path.exists()

    # Verify we can read the file and it contains the expected groups
    loaded_idata = load_idata(path_arg)

    assert loaded_idata is not None
    assert "/posterior" in loaded_idata.groups
    # Should only have posterior since we specified groups=["posterior"]
    assert "/fit_data" not in loaded_idata.groups


def test_save_kwargs_backward_compatibility(fitted_regression_model_instance):
    """Test that save function still works without kwargs (backward compatibility)"""
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
    temp_path = temp.name
    temp.close()

    try:
        # Test without any kwargs (original behavior)
        fitted_regression_model_instance.save(temp_path)

        # Verify file was created and can be loaded
        assert os.path.exists(temp_path)
        loaded_model = RegressionModelBuilderTest.load(temp_path)
        assert loaded_model.idata is not None
        assert "/posterior" in loaded_model.idata.groups

    finally:
        # Clean up
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.parametrize("suffix", [".nc", ".zarr"], ids=["netcdf", "zarr"])
def test_a_loaded_model_can_be_saved_over_its_file(
    fitted_regression_model_instance, tmp_path, suffix
):
    # the loaded model holds no handle on the file: saving over it works, and loading reads the new contents
    path = tmp_path / f"model{suffix}"
    fitted_regression_model_instance.save(path)
    loaded = RegressionModelBuilderTest.load(path)
    posterior = loaded.idata["posterior"].to_dataset()
    loaded.idata["posterior"] = xr.DataTree(posterior * 2)
    # a Zarr store is only overwritten when asked to
    loaded.save(path, **({"mode": "w"} if suffix == ".zarr" else {}))
    again = RegressionModelBuilderTest.load(path)
    xr.testing.assert_allclose(again.idata["posterior"].to_dataset(), posterior * 2)


def test_empty_sampler_config_fit(toy_X, toy_y, mock_pymc_sample):
    sampler_config = {}
    model_builder = RegressionModelBuilderTest(sampler_config=sampler_config)
    model_builder.idata = model_builder.fit(
        X=toy_X, y=toy_y, chains=1, draws=100, tune=100
    )
    assert model_builder.idata is not None
    assert "/posterior" in model_builder.idata.groups


def test_fit(fitted_regression_model_instance):
    rng = np.random.default_rng(42)
    assert fitted_regression_model_instance.idata is not None
    assert "/posterior" in fitted_regression_model_instance.idata.groups
    assert fitted_regression_model_instance.idata.posterior.sizes["draw"] == 100

    prediction_data = pd.DataFrame({"input": rng.uniform(low=0, high=1, size=100)})
    fitted_regression_model_instance.predict(prediction_data)
    post_pred = fitted_regression_model_instance.sample_posterior_predictive(
        prediction_data, extend_idata=True, combined=True
    )
    assert (
        post_pred[fitted_regression_model_instance.output_var].shape[0]
        == prediction_data.input.shape[0]
    )


def test_fit_no_t(toy_X, mock_pymc_sample):
    model_builder = RegressionModelBuilderTest()
    model_builder.idata = model_builder.fit(X=toy_X, chains=1, draws=100, tune=100)
    assert model_builder.model is not None
    assert model_builder.idata is not None
    assert "/posterior" in model_builder.idata.groups


def test_set_fit_result(toy_X, toy_y):
    model = RegressionModelBuilderTest()
    model.build_model(X=toy_X, y=toy_y)
    model.idata = None
    fake_fit = pm.sample_prior_predictive(draws=50, model=model.model, random_seed=1234)
    fake_fit["/posterior"] = fake_fit["/prior"].to_dataset()
    model.fit_result = fake_fit
    with pytest.warns(UserWarning, match="Overriding pre-existing fit_result"):
        model.fit_result = fake_fit
    model.idata = None
    model.fit_result = fake_fit


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Permissions for temp files not granted on windows CI.",
)
def test_predict(fitted_regression_model_instance):
    rng = np.random.default_rng(42)
    x_pred = rng.uniform(low=0, high=1, size=100)
    prediction_data = pd.DataFrame({"input": x_pred})
    pred = fitted_regression_model_instance.predict(prediction_data)
    # Perform elementwise comparison using numpy
    assert isinstance(pred, np.ndarray)
    assert len(pred) > 0


@pytest.mark.parametrize("combined", [True, False])
def test_sample_posterior_predictive(fitted_regression_model_instance, combined):
    rng = np.random.default_rng(42)
    n_pred = 100
    x_pred = rng.uniform(low=0, high=1, size=n_pred)
    prediction_data = pd.DataFrame({"input": x_pred})
    pred = fitted_regression_model_instance.sample_posterior_predictive(
        prediction_data, combined=combined, extend_idata=True
    )
    chains = fitted_regression_model_instance.idata.posterior.sizes["chain"]
    draws = fitted_regression_model_instance.idata.posterior.sizes["draw"]
    expected_shape = (n_pred, chains * draws) if combined else (chains, draws, n_pred)
    assert pred[fitted_regression_model_instance.output_var].shape == expected_shape
    assert np.issubdtype(
        pred[fitted_regression_model_instance.output_var].dtype, np.floating
    )


def test_id():
    model_builder = RegressionModelBuilderTest()
    # Model ID now uses JSON serialization for deterministic hashing
    config_json = json.dumps(model_builder._serializable_model_config, sort_keys=True)
    expected_id = hashlib.sha256(
        config_json.encode()
        + model_builder.version.encode()
        + model_builder._model_type.encode()
    ).hexdigest()[:16]

    assert model_builder.id == expected_id


@pytest.mark.parametrize("name", ["prior_predictive", "posterior_predictive"])
def test_sample_xxx_predictive_keeps_second(
    fitted_regression_model_instance, toy_X, name: str
) -> None:
    rng = np.random.default_rng(42)
    method_name = f"sample_{name}"
    method = getattr(fitted_regression_model_instance, method_name)

    X_pred = toy_X

    kwargs = {
        "X": X_pred,
        "combined": False,
        "extend_idata": True,
        "random_seed": rng,
    }
    first_sample = method(**kwargs)
    second_sample = method(**kwargs)

    with pytest.raises(AssertionError):
        xr.testing.assert_allclose(first_sample, second_sample)

    sample = getattr(fitted_regression_model_instance, name)
    xr.testing.assert_allclose(sample, second_sample)


def test_prediction_kwarg(fitted_regression_model_instance, toy_X):
    result = fitted_regression_model_instance.sample_posterior_predictive(
        toy_X,
        extend_idata=True,
        predictions=True,
    )
    assert "predictions" in fitted_regression_model_instance.idata
    assert "predictions_constant_data" in fitted_regression_model_instance.idata

    assert isinstance(result, xr.Dataset)


@pytest.fixture(scope="module")
def model_with_prior_predictive(toy_X) -> RegressionModelBuilderTest:
    model = RegressionModelBuilderTest()
    model.sample_prior_predictive(toy_X)
    return model


def test_sample_prior_predictive_groups(model_with_prior_predictive):
    assert "prior" in model_with_prior_predictive.idata
    assert "prior_predictive" in model_with_prior_predictive.idata


def test_sample_prior_predictive_has_pymc_marketing_version(
    model_with_prior_predictive,
):
    assert "pymc_marketing_version" in model_with_prior_predictive.prior.attrs
    assert (
        "pymc_marketing_version" in model_with_prior_predictive.prior_predictive.attrs
    )


@pytest.mark.parametrize("combined", [True, False])
def test_sample_prior_predictive_returns_dataset_with_attrs(toy_X, combined):
    model = RegressionModelBuilderTest()
    result = model.sample_prior_predictive(toy_X, combined=combined)
    assert isinstance(result, xr.Dataset)
    assert "pymc_marketing_version" in result.attrs
    assert "inference_library" in result.attrs
    assert "inference_library_version" in result.attrs


def test_sample_prior_predictive_var_names_without_observed(toy_X):
    model = RegressionModelBuilderTest()
    result = model.sample_prior_predictive(toy_X, samples=10, var_names=["a", "b"])
    assert sorted(result.data_vars) == ["a", "b"]
    assert "pymc_marketing_version" in result.attrs
    assert "prior_predictive" not in model.idata.children
    assert sorted(model.idata["prior"].data_vars) == ["a", "b"]


def test_sample_prior_predictive_var_names_without_observed_drops_old_group(toy_X):
    model = RegressionModelBuilderTest()
    model.sample_prior_predictive(toy_X, samples=10)
    assert "prior_predictive" in model.idata.children
    model.sample_prior_predictive(toy_X, samples=10, var_names=["a"])
    assert "prior_predictive" not in model.idata.children
    assert list(model.idata["prior"].data_vars) == ["a"]


def test_sample_prior_predictive_var_names_without_observed_no_extend_idata(toy_X):
    model = RegressionModelBuilderTest()
    model.sample_prior_predictive(toy_X, samples=10)
    before = model.idata.copy()
    result = model.sample_prior_predictive(
        toy_X, samples=10, var_names=["a"], extend_idata=False
    )
    assert list(result.data_vars) == ["a"]
    assert model.idata.identical(before)


def test_prior_predictive_accessor_message_after_var_names_without_observed(toy_X):
    model = RegressionModelBuilderTest()
    model.sample_prior_predictive(toy_X, samples=10, var_names=["a"])
    with pytest.raises(RuntimeError, match="must include an observed variable"):
        model.prior_predictive


def test_sample_prior_predictive_var_names_with_observed(toy_X):
    model = RegressionModelBuilderTest()
    result = model.sample_prior_predictive(toy_X, samples=10, var_names=["a", "output"])
    assert list(result.data_vars) == ["output"]


@pytest.mark.parametrize("combined", [True, False])
def test_sample_posterior_predictive_returns_dataset_with_attrs(
    fitted_regression_model_instance, toy_X, combined
):
    result = fitted_regression_model_instance.sample_posterior_predictive(
        toy_X, combined=combined, extend_idata=False
    )
    assert isinstance(result, xr.Dataset)
    assert "inference_library" in result.attrs
    assert "inference_library_version" in result.attrs


def test_fit_after_prior_keeps_prior(
    model_with_prior_predictive,
    toy_X,
    toy_y,
    mock_pymc_sample,
):
    model_with_prior_predictive.fit(X=toy_X, y=toy_y, chains=1, draws=100, tune=100)
    assert "prior" in model_with_prior_predictive.idata
    assert "prior_predictive" in model_with_prior_predictive.idata


def test_second_fit(toy_X, toy_y, mock_pymc_sample):
    model = RegressionModelBuilderTest()

    model.fit(X=toy_X, y=toy_y, chains=1, draws=100, tune=100)
    assert "posterior" in model.idata
    id_before = id(model.idata)
    assert "fit_data" in model.idata

    model.fit(X=toy_X, y=toy_y, chains=1, draws=100, tune=100)
    id_after = id(model.idata)

    assert id_before != id_after


class InsufficientModel(RegressionModelBuilder):
    def __init__(
        self, model_config=None, sampler_config=None, new_parameter=None
    ) -> None:
        super().__init__(model_config=model_config, sampler_config=sampler_config)
        self.new_parameter = new_parameter

    def build_model(self, X: pd.DataFrame, y: pd.Series, model_config=None) -> None:
        with pm.Model() as self.model:
            intercept = pm.Normal("intercept")
            sigma = pm.HalfNormal("sigma")

            pm.Normal("output", mu=intercept, sigma=sigma, observed=y)

    @property
    def output_var(self) -> str:
        return "output"

    @property
    def default_model_config(self) -> dict:
        return {}

    @property
    def default_sampler_config(self) -> dict:
        return {}

    def _generate_and_preprocess_model_data(
        self,
        X,
        y,
    ) -> None:
        pass

    def _serializable_model_config(self) -> dict[str, int | float | dict]:
        return {}

    def _data_setter(
        self,
        X,
        y,
    ) -> None:
        pass


def test_insufficient_attrs() -> None:
    model = InsufficientModel()

    X_pred = [1, 2, 3]

    match = r"__init__ has parameters that are not in the attrs"
    with pytest.raises(ValueError, match=match):
        model.sample_prior_predictive(X=X_pred)


def test_abstract_methods():
    """Test that abstract methods are properly enforced."""
    # Test that we can't instantiate ModelBuilder directly
    with pytest.raises(TypeError):
        ModelBuilder(data=None)

    # Test that we can't instantiate RegressionModelBuilder directly
    with pytest.raises(TypeError):
        RegressionModelBuilder()


def test_incorrect_set_idata_attrs_override() -> None:
    class IncorrectSetAttrs(InsufficientModel):
        def create_idata_attrs(self) -> dict:
            return {"new_parameter": self.new_parameter}

    model = IncorrectSetAttrs()

    X_pred = [1, 2, 3]

    match = r"Missing required keys in attrs"
    with pytest.raises(ValueError, match=match):
        model.sample_prior_predictive(X=X_pred)


@pytest.mark.parametrize(
    "sampler_config, fit_kwargs, expected",
    [
        (
            {},
            {
                "progressbar": None,
                "random_seed": None,
            },
            {
                "progressbar": True,
            },
        ),
        (
            {
                "random_seed": 52,
                "progressbar": False,
            },
            {
                "progressbar": None,
                "random_seed": None,
            },
            {
                "progressbar": False,
                "random_seed": 52,
            },
        ),
        (
            {
                "random_seed": 52,
                "progressbar": True,
            },
            {
                "progressbar": False,
                "random_seed": 42,
            },
            {
                "progressbar": False,
                "random_seed": 42,
            },
        ),
    ],
    ids=[
        "no_sampler_config/defaults",
        "use_sampler_config",
        "override_sampler_config",
    ],
)
def test_create_sample_kwargs(sampler_config, fit_kwargs, expected) -> None:
    sampler_config_before = sampler_config.copy()
    assert create_sample_kwargs(sampler_config, **fit_kwargs) == expected

    # Doesn't override
    assert sampler_config_before == sampler_config


def create_int_seed():
    return 42


def create_rng_seed():
    return np.random.default_rng(42)


@pytest.mark.parametrize(
    "create_random_seed",
    [
        create_int_seed,
        create_rng_seed,
    ],
    ids=["int", "rng"],
)
def test_fit_random_seed_reproducibility(toy_X, toy_y, create_random_seed) -> None:
    sampler_config = {
        "chains": 1,
        "draws": 10,
        "tune": 5,
    }
    model = RegressionModelBuilderTest(sampler_config=sampler_config)

    idata = model.fit(toy_X, toy_y, random_seed=create_random_seed())
    idata2 = model.fit(toy_X, toy_y, random_seed=create_random_seed())

    assert idata.posterior.equals(idata2.posterior)

    sizes = idata.posterior.sizes
    assert sizes["chain"] == 1
    assert sizes["draw"] == 10


def test_fit_sampler_config_seed_reproducibility(toy_X, toy_y) -> None:
    sampler_config = {
        "chains": 1,
        "draws": 10,
        "tune": 5,
        "random_seed": 42,
    }
    model = RegressionModelBuilderTest(sampler_config=sampler_config)

    idata = model.fit(toy_X, toy_y)
    idata2 = model.fit(toy_X, toy_y)

    assert idata.posterior.equals(idata2.posterior)


def test_fit_sampler_config_with_rng(toy_X, toy_y, mock_pymc_sample) -> None:
    sampler_config = {
        "chains": 1,
        "draws": 10,
        "tune": 5,
        "random_seed": np.random.default_rng(42),
    }
    model = RegressionModelBuilderTest(sampler_config=sampler_config)

    idata = model.fit(toy_X, toy_y)
    assert isinstance(idata, xr.DataTree)


def test_unmatched_index(toy_X, toy_y) -> None:
    model = RegressionModelBuilderTest()
    toy_X = toy_X.copy()
    toy_X.index = toy_X.index + 1
    match = r"Index of X and y must match"
    with pytest.raises(ValueError, match=match):
        model.fit(toy_X, toy_y)


def test_approximate_fit_variational(toy_X, toy_y) -> None:
    """Ensure the deprecated approximate_fit still runs real VI and warns."""
    model = RegressionModelBuilderTest(sampler_config={"draws": 20, "chains": 1})

    with pytest.warns(FutureWarning, match="approximate_fit` is deprecated"):
        idata = model.approximate_fit(
            toy_X,
            toy_y,
            progressbar=False,
            random_seed=42,
            fit_kwargs={"n": 200, "method": "advi"},
            sample_kwargs={"draws": 20},
        )

    assert idata is not None
    assert "/posterior" in idata.groups
    assert idata.posterior.sizes["draw"] == 20
    assert idata.posterior.sizes["chain"] == 1
    assert "fit_data" in idata


def test_fit_method_advi(toy_X, toy_y) -> None:
    """`fit(method="advi")` is the supported replacement for approximate_fit."""
    model = RegressionModelBuilderTest(sampler_config={"draws": 20, "chains": 1})

    idata = model.fit(
        toy_X,
        toy_y,
        progressbar=False,
        random_seed=42,
        method="advi",
        n=200,
        sample_kwargs={"draws": 20},
    )

    assert "/posterior" in idata.groups
    assert idata.posterior.sizes["draw"] == 20
    assert idata.posterior.sizes["chain"] == 1
    assert "fit_data" in idata
    assert model.is_fitted_


@pytest.fixture(scope="module")
def stale_idata(fitted_regression_model_instance) -> xr.DataTree:
    idata = fitted_regression_model_instance.idata.copy()
    idata.attrs["version"] = "0.0.1"

    return idata


@pytest.fixture(scope="module")
def different_configuration_idata(fitted_regression_model_instance) -> xr.DataTree:
    idata = fitted_regression_model_instance.idata.copy()

    model_config = json.loads(idata.attrs["model_config"])
    model_config["a"] = {"loc": 1, "scale": 15, "dims": ("numbers",)}
    idata.attrs["model_config"] = json.dumps(model_config)

    return idata


@pytest.mark.parametrize(
    "fixture_name, match",
    [
        pytest.param(
            "stale_idata",
            re.escape("The model version (0.0.1)"),
            id="different version",
        ),
        pytest.param(
            "different_configuration_idata", "The model id", id="different id"
        ),
    ],
)
def test_load_from_idata_errors(request, fixture_name, match) -> None:
    idata = request.getfixturevalue(fixture_name)
    with pytest.raises(DifferentModelError, match=match):
        RegressionModelBuilderTest.load_from_idata(idata, check=True)


class XarrayModel(RegressionModelBuilder):
    """Multivariate Regression model."""

    def build_model(self, X, y, **kwargs):
        if isinstance(X, xr.Dataset):
            X = X["x"]

        coords = {
            "country": ["A", "B"],
            "date": [0, 1],
        }
        with pm.Model(coords=coords) as self.model:
            x = pm.Data("X", X.values, dims=("country", "date"))
            y = pm.Data("y", y.values, dims=("country", "date"))

            alpha = pm.Normal("alpha", 0, 1, dims=("country",))
            beta = pm.Normal("beta", 0, 1, dims=("country",))

            mu = alpha + beta * x

            sigma = pm.HalfNormal("sigma")

            pm.Normal("output", mu=mu, sigma=sigma, observed=y)

    def _data_setter(self, X, y=None):
        pass

    @property
    def _serializable_model_config(self):
        return {}

    @property
    def output_var(self):
        return "output"

    @property
    def default_model_config(self):
        return {}

    @property
    def default_sampler_config(self):
        return {}


@pytest.fixture
def xarray_X() -> xr.Dataset:
    return (
        pd.DataFrame(
            {
                "x": [1, 2, 3, 4],
                "date": [0, 1, 0, 1],
                "country": ["A", "A", "B", "B"],
            }
        )
        .set_index(["country", "date"])
        .to_xarray()
    )


@pytest.fixture
def xarray_y(xarray_X) -> xr.DataArray:
    alpha = xr.DataArray(
        [1, 2],
        dims=["country"],
        coords={"country": ["A", "B"]},
    )
    beta = xr.DataArray([1, 2], dims=["country"], coords={"country": ["A", "B"]})

    return (alpha + beta * xarray_X["x"]).rename("name other than output")


@pytest.mark.parametrize("X_is_array", [False, True], ids=["DataArray", "Dataset"])
def test_xarray_model_builder(X_is_array, xarray_X, xarray_y, mock_pymc_sample) -> None:
    model = XarrayModel()

    X = xarray_X if X_is_array else xarray_X["x"]

    model.fit(X, xarray_y)

    xr.testing.assert_equal(
        model.idata.fit_data.to_dataset(),
        pd.DataFrame(
            {
                "x": [1, 2, 3, 4],
                "output": [2, 3, 8, 10],
            },
            index=pd.MultiIndex.from_tuples(
                [("A", 0), ("A", 1), ("B", 0), ("B", 1)], names=["country", "date"]
            ),
        ).to_xarray(),
    )


def test_check_X_y_and_check_array_fallback(monkeypatch):
    """Test fallback functions for check_X_y and check_array."""
    import importlib.util
    import sys

    # Hide sklearn for this test only, and run a separate copy of the module: reloading the real one
    # would replace its classes, such as DifferentModelError, for every later test
    for name in ("sklearn", "sklearn.utils", "sklearn.utils.validation"):
        monkeypatch.setitem(sys.modules, name, None)
    spec = importlib.util.find_spec("pymc_marketing.model_builder")
    mb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mb)
    assert (
        mb.check_X_y.__module__ == "pymc_marketing.model_builder"
    )  # the fallback, not sklearn's

    X = np.array([[1, 2], [3, 4]])
    y = np.array([1, 2])
    X2, y2 = mb.check_X_y(X, y)
    assert np.array_equal(X, X2)
    assert np.array_equal(y, y2)
    X3 = mb.check_array(X)
    assert np.array_equal(X, X3)


def test_create_idata_attrs_default_to_dict_and_hsgp_kwargs():
    """Test default function in create_idata_attrs."""

    class DummyModel(ModelIO):
        _model_type = "dummy"
        version = "0.1"
        sampler_config = {}
        model_config = {}

        @property
        def _serializable_model_config(self):
            return self.model_config

        def build_from_idata(self, idata):
            pass

    class ObjWithToDict:
        def to_dict(self):
            return {"foo": "bar"}

    m = DummyModel()
    m.model_config = {"obj": ObjWithToDict()}
    attrs = m.create_idata_attrs()
    import json

    assert json.loads(attrs["model_config"])["obj"] == {"foo": "bar"}

    m.model_config = {"hsgp": HSGPKwargs(input_dim=1, L=1.0, m=1)}
    attrs = m.create_idata_attrs()
    assert "hsgp" in json.loads(attrs["model_config"])


def test_load_from_idata_check_false(fitted_regression_model_instance):
    """Covers line 503: if not check: return model."""
    idata = fitted_regression_model_instance.idata
    model = RegressionModelBuilderTest.load_from_idata(idata, check=False)
    assert isinstance(model, RegressionModelBuilderTest)


def test_load_from_idata_without_fit_data_warns(fitted_regression_model_instance):
    idata = fitted_regression_model_instance.idata.copy()
    assert "fit_data" in idata
    del idata["fit_data"]
    with pytest.warns(UserWarning, match="fit_data used for training"):
        model = RegressionModelBuilderTest.load_from_idata(idata)
    assert isinstance(model, RegressionModelBuilderTest)
    assert model.idata is idata
    assert not hasattr(model, "model")


def test_fit_result_setter_else_branch():
    """Covers line 707: else branch in fit_result setter."""
    model = RegressionModelBuilderTest()
    # Create idata with no 'posterior'
    idata = xr.DataTree.from_dict(
        {"/prior": xr.Dataset({"a": (("chain", "draw", "dim_2"), np.ones((1, 1, 1)))})}
    )
    model.idata = idata
    model.fit_result = idata
    assert hasattr(model.idata, "posterior")


def test_predict_keyerror_output_var_missing():
    """Covers line 1009: KeyError in predict if output_var missing."""
    model = RegressionModelBuilderTest()
    model.build_model(pd.DataFrame({"input": [1, 2, 3]}), pd.Series([1, 2, 3]))
    # Patch sample_posterior_predictive to return missing output_var
    model.sample_posterior_predictive = lambda *a, **k: {"not_output": np.ones(3)}
    with pytest.raises(KeyError):
        model.predict(pd.DataFrame({"input": [1, 2, 3]}))


def test_predict_proba_calls_predict_posterior(monkeypatch):
    """Covers line 1137: predict_proba calls predict_posterior."""
    model = RegressionModelBuilderTest()
    called = {}

    def fake_predict_posterior(*a, **k):
        called["yes"] = True
        return "ok"

    model.predict_posterior = fake_predict_posterior
    result = model.predict_proba(np.array([[1, 2, 3]]))
    assert called["yes"]
    assert result == "ok"


def test_predict_posterior_keyerror_output_var_missing():
    """Test KeyError in predict_posterior if output_var missing."""
    model = RegressionModelBuilderTest()
    model.build_model(pd.DataFrame({"input": [1, 2, 3]}), pd.Series([1, 2, 3]))
    # Patch sample_posterior_predictive to return missing output_var
    model.sample_posterior_predictive = lambda *a, **k: {"not_output": np.ones(3)}
    with pytest.raises(KeyError):
        model.predict_posterior(pd.DataFrame({"input": [1, 2, 3]}))


class TestJsonDefaultRegistryDispatch:
    """Verify _json_default tries serialization.serialize() before duck-typing."""

    def test_registered_type_serialized_via_registry(self):
        """A type registered in TypeRegistry should serialize with __type__ key."""
        from pymc_marketing.serialization import serialization

        @serialization.register
        class _DummyRegistered:
            def to_dict(self):
                return {
                    "__type__": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
                    "value": 42,
                }

            @classmethod
            def from_dict(cls, data):
                return cls()

        class FakeModel:
            _model_type = "test"
            version = "0.0.1"
            sampler_config = {}
            id = "test123"

            @property
            def _serializable_model_config(self):
                return {"component": _DummyRegistered()}

        model = FakeModel()
        attrs = ModelIO.create_idata_attrs(model)
        config = json.loads(attrs["model_config"])
        assert "__type__" in config["component"]

    def test_unregistered_type_falls_through(self):
        """An unregistered type with to_dict() still works via duck-typing fallback."""

        class _UnregisteredWithToDict:
            def to_dict(self):
                return {"value": 99}

        class FakeModel:
            _model_type = "test"
            version = "0.0.1"
            sampler_config = {}
            id = "test123"

            @property
            def _serializable_model_config(self):
                return {"component": _UnregisteredWithToDict()}

        model = FakeModel()
        attrs = ModelIO.create_idata_attrs(model)
        config = json.loads(attrs["model_config"])
        assert config["component"] == {"value": 99}
        assert "__type__" not in config["component"]


class TestModelConfigFormattingTypeDetection:
    """Verify _model_config_formatting routes __type__ dicts through serialization."""

    def test_type_key_deserialized_via_registry(self):
        """A dict with __type__ key should be deserialized via serialization."""
        from pymc_marketing.serialization import serialization

        @serialization.register
        class _DummyConfigType:
            def __init__(self, value=42):
                self.value = value

            def to_dict(self):
                return {
                    "__type__": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
                    "value": self.value,
                }

            @classmethod
            def from_dict(cls, data):
                return cls(value=data.get("value", 42))

        model_config = {
            "component": {
                "__type__": f"{_DummyConfigType.__module__}.{_DummyConfigType.__qualname__}",
                "value": 42,
            }
        }
        result = ModelIO._model_config_formatting(model_config)
        assert isinstance(result["component"], _DummyConfigType)
        assert result["component"].value == 42

    def test_plain_scalars_unchanged(self):
        """Non-dict values pass through unchanged."""
        model_config = {"n_obs": 100, "name": "test"}
        result = ModelIO._model_config_formatting(model_config)
        assert result == {"n_obs": 100, "name": "test"}


class TestModelConfigFormattingClassForm:
    """Wrapper factories serialized as ``class``/``data`` must be rebuilt.

    ``Censored`` is not in the TypeRegistry, so it serializes via ``to_dict()``
    rather than the ``__type__`` path. Without a dedicated branch it comes back
    as a plain dict and fails later on ``.create_variable``.
    """

    def test_censored_rebuilt_from_class_form(self):
        from pymc_extras.prior import Censored, Prior

        prior = Censored(Prior("Normal", mu=0, sigma=1), lower=0)
        model_config = json.loads(json.dumps({"likelihood": prior.to_dict()}))

        result = ModelIO._model_config_formatting(model_config)

        assert isinstance(result["likelihood"], Censored)
        assert result["likelihood"] == prior

    def test_non_prior_mapping_with_class_key_unchanged(self):
        """A plain config mapping is not misrouted to the deserializer."""
        model_config = {"settings": {"class": "premium", "tier": 2}}
        result = ModelIO._model_config_formatting(model_config)
        assert result["settings"] == {"class": "premium", "tier": 2}

    def test_non_prior_mapping_with_class_and_data_keys_unchanged(self):
        """An undeserializable ``class``/``data`` pair falls back to recursion.

        Without the guard this raises ``DeserializableError`` and makes the
        whole model unloadable, rather than leaving an unrelated config
        mapping alone.
        """
        model_config = {"settings": {"class": "premium", "data": {"tier": 2}}}
        result = ModelIO._model_config_formatting(model_config)
        assert result["settings"] == {"class": "premium", "data": {"tier": 2}}

    def test_matched_deserializer_failure_is_not_swallowed(self):
        """A spec that matches a deserializer but fails to build must raise.

        ``deserialize`` wraps any error from a matched deserializer in
        ``DeserializableError``, so a blanket ``except`` would silently leave
        the raw dict in ``model_config`` and fail later in ``build_model``
        with an opaque ``AttributeError``.
        """
        model_config = {"x": {"dist": "Nrmal", "kwargs": {"mu": 0, "sigma": 1}}}

        with pytest.raises(DeserializableError):
            ModelIO._model_config_formatting(model_config)

    def test_matched_class_deserializer_failure_is_not_swallowed(self):
        """Same for the ``class``/``data`` branch: a malformed ``Censored``.

        ``_is_censored_type`` matches on the exact ``class`` name, so this is
        a real failure rather than an unrelated config mapping.
        """
        model_config = {"x": {"class": "Censored", "data": {"bogus": 1}}}

        with pytest.raises(DeserializableError):
            ModelIO._model_config_formatting(model_config)

    def test_special_prior_rebuilt_from_dist_form(self):
        """The ``dist`` branch picks up ``special_priors`` registrations.

        ``Prior.from_dict`` raises ``KeyError`` on these; ``deserialize``
        dispatches to the registered deserializer.
        """
        from pymc_marketing.special_priors import LogNormalPrior

        prior = LogNormalPrior(mu=0, sigma=1)
        model_config = json.loads(json.dumps({"x": prior.to_dict()}))

        result = ModelIO._model_config_formatting(model_config)

        assert isinstance(result["x"], LogNormalPrior)


def _saved_shared_decompositions_config():
    """Saved config with two thin refs of one shared parent (issue #3057).

    Generic ModelBuilder path: JSON has no object identity, so each
    ref deserializes its own parent copy. The merge walk in
    ``_model_config_formatting`` canonicalizes them so ``load()``
    rebuilds the model as saved; without it a generic-path model with
    two refs fails with a duplicate variable name.
    """
    r2d2 = R2D2(
        r2=Prior("Beta", mu=0.8, sigma=0.2),
        total_sigma=Prior("LogNormal", mu=0.0, sigma=1.0),
        dims={"control": "control"},
    )
    return json.loads(
        json.dumps(
            serialization.serialize_model_config(
                {"gamma": r2d2.split("control"), "sigma": r2d2.error_sigma}
            )
        )
    )


def test_shared_decompositions_identity_restored_on_load():
    """Both refs deserialize to the SAME parent object instance."""
    out = ModelIO._model_config_formatting(_saved_shared_decompositions_config())

    assert out["gamma"].decomposition is out["sigma"].decomposition


def test_shared_decompositions_sharing_lost_without_merge(monkeypatch):
    """With the merge walk disabled the refs get independent parents.

    Pins the regression: the fix in ``_model_config_formatting`` is
    the merge call, not some incidental behavior.
    """
    monkeypatch.setattr(
        serialization_module,
        "_merge_shared_decompositions",
        lambda config: config,
    )

    out = ModelIO._model_config_formatting(_saved_shared_decompositions_config())

    assert out["gamma"].decomposition is not out["sigma"].decomposition


def test_to_pandas(to_eager_backend):
    from pymc_marketing.model_builder import _to_pandas

    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = _to_pandas(to_eager_backend(df))
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df, check_dtype=False)


def test_to_pandas_rejects_lazy_frames(to_lazy_backend):
    from pymc_marketing.model_builder import _to_pandas

    with pytest.raises(TypeError, match=r"Lazy frames .* are not supported"):
        _to_pandas(to_lazy_backend(pd.DataFrame({"a": [1, 2, 3]})))


def test_to_pandas_series_and_pass_through():
    from pymc_marketing.model_builder import _to_pandas

    pl = pytest.importorskip("polars")
    series = _to_pandas(pl.Series("y", [1.0, 2.0]))
    pd.testing.assert_series_equal(series, pd.Series([1.0, 2.0], name="y"))

    array = np.arange(3)
    assert _to_pandas(array) is array
    assert _to_pandas(None) is None
