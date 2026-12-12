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
import warnings
from collections.abc import Callable
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc.testing import mock_sample
from pymc_extras.prior import Prior
from xarray import Dataset

from pymc_marketing.clv.models import (
    BetaGeoModel,
    CLVModel,
    ModifiedBetaGeoModel,
    ParetoNBDModel,
)

# Dataframe libraries the Narwhals-based CLV utilities are tested against.
BACKENDS = ["pandas", "pandas_pyarrow", "polars", "polars_lazy", "pyarrow", "duckdb"]


@pytest.fixture(params=BACKENDS)
def to_backend(request) -> Callable[[pd.DataFrame], Any]:
    """Convert a pandas frame into the native frame of the parametrised backend."""
    name = request.param

    def convert(df: pd.DataFrame):
        if name == "pandas":
            return df
        if name == "pandas_pyarrow":
            # What pd.read_parquet(..., dtype_backend="pyarrow") returns.
            pytest.importorskip("pyarrow")
            return df.convert_dtypes(dtype_backend="pyarrow")
        if name in ("polars", "polars_lazy"):
            pl = pytest.importorskip("polars")
            out = pl.from_pandas(df)
            return out.lazy() if name == "polars_lazy" else out
        pa = pytest.importorskip("pyarrow")
        table = pa.Table.from_pandas(df, preserve_index=False)
        if name == "pyarrow":
            return table
        duckdb = pytest.importorskip("duckdb")
        return duckdb.from_arrow(table)

    convert.backend_name = name  # type: ignore[attr-defined]
    return convert


def collect_sorted(result, by: str | list[str] = "customer_id") -> pd.DataFrame:
    """Materialise any native frame into a pandas frame sorted by ``by``."""
    frame = nw.from_native(result)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    result = frame.sort(by).to_pandas().reset_index(drop=True)
    if any(isinstance(dtype, pd.ArrowDtype) for dtype in result.dtypes):
        # Compare values, not the PyArrow dtypes of the pandas_pyarrow backend.
        result = frame.sort(by).to_arrow().replace_schema_metadata(None).to_pandas()
    return result


@pytest.fixture(scope="module")
def cdnow_trans() -> pd.DataFrame:
    """Load CDNOW_ample transaction data into a Pandas dataframe.

    Data source: https://www.brucehardie.com/datasets/
    """
    df = pd.read_csv("data/cdnow_transactions.csv")
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df


@pytest.fixture(scope="module")
def test_summary_data() -> pd.DataFrame:
    df = pd.read_csv("data/clv_quickstart.csv")
    df["customer_id"] = df.index
    df["future_spend"] = df["monetary_value"]
    return df


def set_model_fit(model: CLVModel, fit: xr.DataTree | Dataset):
    if isinstance(fit, xr.DataTree):
        if "/posterior" in fit.groups:
            pass
        elif "/prior" in fit.groups:
            ds = fit["/prior"].to_dataset()
            fit = xr.DataTree.from_dict({"/posterior": ds})
        else:
            raise ValueError(
                f"Cannot fit model. Expected /posterior or /prior group, "
                f"got {fit.groups}"
            )
    else:
        fit = xr.DataTree.from_dict({"/posterior": fit})
    if not hasattr(model, "model"):
        model.build_model()
    model.idata = fit

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="The group fit_data is not defined in the DataTree scheme",
        )
        model.idata["/fit_data"] = model.data.to_xarray()
    model.set_idata_attrs(fit)


def set_idata(model):
    """Part of basic fit method for CLVModel."""
    model.set_idata_attrs(model.idata)
    fit_data = model.create_fit_data_group()
    if fit_data is not None:
        model.idata["/fit_data"] = fit_data


def assert_save_load_roundtrip(model: CLVModel, tmp_path) -> None:
    """Save a fitted CLV model, load it back and check nothing was lost."""
    save_path = tmp_path / "test_model"
    model.save(save_path)
    loaded = type(model).load(save_path)

    assert isinstance(loaded, type(model))
    pd.testing.assert_frame_equal(model.data, loaded.data, check_names=False)
    assert model.model_config == loaded.model_config
    assert model.sampler_config == loaded.sampler_config
    assert model.idata == loaded.idata


def create_mock_fit(params: dict[str, float]):
    """This is a mock of the fit method for the CLVModel.

    It create a fake InferenceData object that is centered around the given parameters.

    """

    def mock_fit(model, chains, draws, rng):
        posterior_ds = xr.Dataset(
            {
                param: (
                    ["chain", "draw"],
                    rng.normal(value, 1e-3, size=(chains, draws)),
                )
                for param, value in params.items()
            }
        )
        model.idata = xr.DataTree.from_dict({"/posterior": posterior_ds})
        set_idata(model)

    return mock_fit


def mock_fit_map(self, fit_kwargs=None, map_kwargs=None):
    """Stand in for `ModelFitter._fit_map`, which takes its kwargs as dicts."""
    merged = {**(fit_kwargs or {}), **(map_kwargs or {})}
    # `draws`/`chains` are fixed below; anything else is harmless to `mock_sample`.
    passthrough = {k: v for k, v in merged.items() if k not in ("draws", "chains")}
    idata = mock_sample(**passthrough, chains=1, draws=1, model=self.model)

    return idata.sel(chain=[0], draw=[0])


# TODO: This fixture is used in the plotting and utils test modules.
#       Consider creating a MockModel class to replace this and other fitted model fixtures.
@pytest.fixture(scope="module")
def fitted_bg(test_summary_data) -> BetaGeoModel:
    rng = np.random.default_rng(13)

    model_config = {
        # Narrow Gaussian centered at MLE params from lifetimes BetaGeoFitter
        "a": Prior("DiracDelta", c=1.85034151),
        "alpha": Prior("DiracDelta", c=1.86428187),
        "b": Prior("DiracDelta", c=3.18105431),
        "r": Prior("DiracDelta", c=0.16385072),
    }
    model = BetaGeoModel(
        model_config=model_config,
    )
    model.build_model(data=test_summary_data)
    fake_fit = pm.sample_prior_predictive(draws=50, model=model.model, random_seed=rng)
    # posterior group required to pass L80 assert check
    fake_fit["/posterior"] = fake_fit["/prior"].to_dataset()
    set_model_fit(model, fake_fit)

    return model


# TODO: This fixture is used in the plotting and utils test modules.
#       Consider creating a MockModel class to replace this and other fitted model fixtures.
@pytest.fixture(scope="module")
def fitted_mbg(test_summary_data) -> ModifiedBetaGeoModel:
    rng = np.random.default_rng(13)

    model_config = {
        # Narrow Gaussian centered at MLE params from lifetimes BetaGeoFitter
        "a": Prior("DiracDelta", c=1.85034151),
        "alpha": Prior("DiracDelta", c=1.86428187),
        "b": Prior("DiracDelta", c=3.18105431),
        "r": Prior("DiracDelta", c=0.16385072),
    }
    model = ModifiedBetaGeoModel(
        model_config=model_config,
    )
    model.build_model(data=test_summary_data)
    fake_fit = pm.sample_prior_predictive(draws=50, model=model.model, random_seed=rng)
    # posterior group required to pass L80 assert check
    fake_fit["/posterior"] = fake_fit["/prior"].to_dataset()
    set_model_fit(model, fake_fit)

    return model


# TODO: This fixture is used in the plotting and utils test modules.
#       Consider creating a MockModel class to replace this and other fitted model fixtures.
@pytest.fixture(scope="module")
def fitted_pnbd(test_summary_data) -> ParetoNBDModel:
    rng = np.random.default_rng(45)

    model_config = {
        # Narrow Gaussian centered at MLE params from lifetimes ParetoNBDFitter
        "r": Prior("DiracDelta", c=0.560),
        "alpha": Prior("DiracDelta", c=10.591),
        "s": Prior("DiracDelta", c=0.550),
        "beta": Prior("DiracDelta", c=9.756),
    }
    pnbd_model = ParetoNBDModel(
        model_config=model_config,
    )
    pnbd_model.build_model(data=test_summary_data)

    # Mock an idata object for tests requiring a fitted model
    # TODO: This is quite slow. Check similar fixtures in the model tests to speed this up.
    fake_fit = pm.sample_prior_predictive(
        draws=50,
        model=pnbd_model.model,
        random_seed=rng,
    )
    # posterior group required to pass L80 assert check
    fake_fit["/posterior"] = fake_fit["/prior"].to_dataset()
    set_model_fit(pnbd_model, fake_fit)

    return pnbd_model


@pytest.fixture(scope="module")
def map_fitted_bg(test_summary_data) -> BetaGeoModel:
    """A model whose idata has the single (chain, draw) shape of a `fit(method="map")` fit."""
    rng = np.random.default_rng(13)

    model_config = {
        # Narrow Gaussian centered at MLE params from lifetimes BetaGeoFitter
        "a": Prior("DiracDelta", c=1.85034151),
        "alpha": Prior("DiracDelta", c=1.86428187),
        "b": Prior("DiracDelta", c=3.18105431),
        "r": Prior("DiracDelta", c=0.16385072),
    }
    model = BetaGeoModel(
        model_config=model_config,
    )
    model.build_model(data=test_summary_data)
    fake_fit = pm.sample_prior_predictive(draws=1, model=model.model, random_seed=rng)
    # posterior group required to pass L80 assert check
    fake_fit["/posterior"] = fake_fit["/prior"].to_dataset()
    set_model_fit(model, fake_fit)

    return model


@pytest.fixture(params=["bg_model", "mbg_model", "pnbd_model"])
def fitted_model(request, fitted_bg, fitted_mbg, fitted_pnbd):
    fitted_models = {
        "bg_model": fitted_bg,
        "mbg_model": fitted_mbg,
        "pnbd_model": fitted_pnbd,
    }
    return fitted_models[request.param]
