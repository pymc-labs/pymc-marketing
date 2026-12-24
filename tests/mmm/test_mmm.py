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
import copy
import io
import json
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytest
import xarray as xr
from pydantic import ValidationError
from pymc.model_graph import fast_eval
from pymc_extras.prior import Censored, Prior
from pytensor.graph.traversal import ancestors
from pytensor.xtensor.type import XTensorVariable, as_xtensor
from scipy import stats
from scipy.optimize import OptimizeResult

from pymc_marketing.data.idata.mmm_wrapper import MMMIDataWrapper
from pymc_marketing.hsgp_kwargs import HSGPKwargs
from pymc_marketing.mmm import (
    CovFunc,
    DelayedAdstock,
    GeometricAdstock,
    LogisticSaturation,
    RootSaturation,
    SoftPlusHSGP,
    TimeSliceCrossValidator,
)
from pymc_marketing.mmm.additive_effect import (
    ControlMuEffect,
    DataVarMuEffect,
    EventAdditiveEffect,
    IncrementalitySpec,
    LinearTrendEffect,
    MediaMuEffect,
    MuEffect,
)
from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.events import EventEffect, GaussianBasis, HalfGaussianBasis
from pymc_marketing.mmm.lift_test import (
    UnalignedValuesError,
    _swap_columns_and_last_index_level,
)
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.media_transformation import MediaTransformation
from pymc_marketing.mmm.mmm import (
    COST_PER_TARGET_SPEND_GROUP,
    MMM,
    BudgetOptimizerWrapper,
    _calibration_frame_from_record,
)
from pymc_marketing.mmm.plot import MMMPlotSuite
from pymc_marketing.mmm.plotting import MMMPlotSuiteFacade
from pymc_marketing.mmm.scaling import (
    DataDerivedScaling,
    FixedScaling,
    Scaling,
)
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.model_builder import DifferentModelError
from pymc_marketing.serialization import serialization
from pymc_marketing.special_priors import LogNormalPrior
from tests.mmm.conftest import (
    LatentDemandEffect,
    SpendPathEffect,
    SubsetDimsEffect,
    _build_funnel_mmm,
    _funnel_effect,
)


@pytest.fixture
def target_column():
    return "y_named"


@pytest.fixture
def mmm(target_column):
    return MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        target_column=target_column,
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
    )


@pytest.fixture
def df(target_column) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=3, freq="W-MON").rename("date")
    df = pd.DataFrame(
        {
            ("A", "C1"): [1, 2, 3.0],
            ("B", "C1"): [4, 5, 6.0],
            ("A", "C2"): [7, 8, 9.0],
            ("B", "C2"): [10, 11, 12.0],
        },
        index=dates,
    )
    df.columns.names = ["country", "channel"]

    y = pd.DataFrame(
        {
            ("A", target_column): [1, 2, 3],
            ("B", target_column): [4, 5, 6],
        },
        index=dates,
    )
    y.columns.names = ["country", "channel"]

    return pd.concat(
        [
            df.stack("country", future_stack=True),
            y.stack("country", future_stack=True),
        ],
        axis=1,
    ).reset_index()


@pytest.fixture
def fit_mmm(df, mmm, target_column, mock_pymc_sample):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    mmm.fit(X, y)

    return mmm


@pytest.mark.parametrize("method", ["map", "demz"])
def test_fit_non_nuts_methods_use_sampling_model(
    df, mmm, target_column, method, mocker
):
    """Every fit path must run against the model from `_get_sampling_model`.

    MMM overrides that hook with `freeze_dims_and_data`, so `map` and `demz` going
    through `self.model` directly would silently skip the frozen graph.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    seen: dict[str, pm.Model] = {}
    original = mmm._get_sampling_model

    def record() -> pm.Model:
        seen["model"] = original()
        return seen["model"]

    mocker.patch.object(mmm, "_get_sampling_model", side_effect=record)

    if method == "map":
        find_map = mocker.spy(pm, "find_MAP")
        extra: dict = {}
    else:
        # `pm.sample` takes its model from the context, so the assertion has to happen
        # while that context is still open.
        sampled: dict[str, pm.Model] = {}
        original_sample = pm.sample

        def sample(*args, **kwargs):
            sampled["model"] = pm.modelcontext(None)
            return original_sample(*args, **kwargs)

        mocker.patch.object(pm, "sample", side_effect=sample)
        extra = {
            "draws": 5,
            "tune": 5,
            "chains": 1,
            "compute_convergence_checks": False,
        }

    idata = mmm.fit(X, y, method=method, random_seed=42, progressbar=False, **extra)

    if method == "map":
        assert find_map.call_args.kwargs["model"] is seen["model"]
    else:
        assert sampled["model"] is seen["model"]
    # The hook freezes dims and data, so the sampled graph is never `self.model`.
    assert seen["model"] is not mmm.model
    assert "/posterior" in idata.groups


def test_target_column():
    mmm_default = MMM(
        date_column="date",
        channel_columns=["C"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    assert mmm_default.target_column == "y"

    mmm_custom = MMM(
        date_column="date",
        channel_columns=["C"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        target_column="epsilon",
    )
    assert mmm_custom.target_column == "epsilon"


class TestGeometricAdstockHalfLife:
    """The half-life parametrisation propagates through the MMM."""

    def _mmm(self, target_column, **kwargs):
        return MMM(
            date_column="date",
            channel_columns=["C1", "C2"],
            dims=("country",),
            target_column=target_column,
            adstock=GeometricAdstock(l_max=2, parametrization="halflife"),
            saturation=LogisticSaturation(),
            **kwargs,
        )

    def test_builds_halflife_variable(self, df, target_column) -> None:
        mmm = self._mmm(target_column)

        assert "adstock_halflife" in mmm.model_config
        assert "adstock_alpha" not in mmm.model_config

        mmm.build_model(df.drop(columns=[target_column]), df[target_column])

        assert "adstock_halflife" in mmm.model.named_vars
        assert "adstock_alpha" not in mmm.model.named_vars
        assert mmm.model.named_vars_to_dims["adstock_halflife"] == (
            "country",
            "channel",
        )

    def test_model_config_overrides_halflife(self, target_column) -> None:
        prior = Prior("Gamma", mu=5, sigma=1, dims=("country", "channel"))
        mmm = self._mmm(target_column, model_config={"adstock_halflife": prior})

        assert mmm.adstock.function_priors["halflife"] == prior

    def test_alpha_in_model_config_warns(self, target_column) -> None:
        with pytest.warns(UserWarning, match="adstock_alpha"):
            self._mmm(
                target_column,
                model_config={"adstock_alpha": Prior("Beta", alpha=1, beta=3)},
            )

    def test_save_load_roundtrip(
        self, df, target_column, tmp_path, mock_pymc_sample
    ) -> None:
        mmm = self._mmm(target_column)
        mmm.fit(df.drop(columns=[target_column]), df[target_column])

        file = str(tmp_path / "halflife.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        assert loaded.adstock.parametrization == "halflife"
        assert loaded.adstock == mmm.adstock
        assert "adstock_halflife" in loaded.model.named_vars


class TestDelayedAdstockHalfLife:
    """The half-life parametrisation propagates through the MMM.

    ``theta`` is shared by both parametrisations, so it must reach the model
    either way.
    """

    def _mmm(self, target_column, **kwargs):
        return MMM(
            date_column="date",
            channel_columns=["C1", "C2"],
            dims=("country",),
            target_column=target_column,
            adstock=DelayedAdstock(l_max=2, parametrization="halflife"),
            saturation=LogisticSaturation(),
            **kwargs,
        )

    def test_builds_halflife_variable(self, df, target_column) -> None:
        mmm = self._mmm(target_column)

        assert "adstock_halflife" in mmm.model_config
        assert "adstock_theta" in mmm.model_config
        assert "adstock_alpha" not in mmm.model_config

        mmm.build_model(df.drop(columns=[target_column]), df[target_column])

        assert "adstock_halflife" in mmm.model.named_vars
        assert "adstock_theta" in mmm.model.named_vars
        assert "adstock_alpha" not in mmm.model.named_vars
        assert mmm.model.named_vars_to_dims["adstock_halflife"] == (
            "country",
            "channel",
        )

    def test_model_config_overrides_halflife(self, target_column) -> None:
        prior = Prior("LogNormal", mu=1, sigma=0.3, dims=("country", "channel"))
        mmm = self._mmm(target_column, model_config={"adstock_halflife": prior})

        assert mmm.adstock.function_priors["halflife"] == prior

    def test_alpha_in_model_config_warns(self, target_column) -> None:
        with pytest.warns(UserWarning, match="adstock_alpha"):
            self._mmm(
                target_column,
                model_config={"adstock_alpha": Prior("Beta", alpha=1, beta=3)},
            )

    def test_save_load_roundtrip(
        self, df, target_column, tmp_path, mock_pymc_sample
    ) -> None:
        mmm = self._mmm(target_column)
        mmm.fit(df.drop(columns=[target_column]), df[target_column])

        file = str(tmp_path / "delayed_halflife.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        assert loaded.adstock.parametrization == "halflife"
        assert loaded.adstock == mmm.adstock
        assert "adstock_halflife" in loaded.model.named_vars


def test_reserved_dims():
    other_kwargs = {
        "date_column": "date",
        "channel_columns": ["C"],
        "adstock": GeometricAdstock(l_max=2),
        "saturation": LogisticSaturation(),
    }
    # Calling MMM without a reserved dim is fine
    MMM(**other_kwargs, dims=("calendar",))

    for reserved_dim in ("date", "channel", "control", "fourier_mode"):
        with pytest.raises(ValueError, match=r".* reserved for internal use"):
            MMM(**other_kwargs, dims=(reserved_dim,))


def test_simple_fit(fit_mmm):
    assert isinstance(fit_mmm.posterior, xr.Dataset)
    cd = fit_mmm.idata.constant_data
    if hasattr(cd, "dataset"):
        cd = cd.dataset
    assert isinstance(cd, xr.Dataset)


def test_fit_records_the_target_inputs_as_constant_data(fit_mmm):
    """target_data and target_scale stay in constant_data, and the likelihood
    observes their quotient.

    pymc >= 6.5 keeps every ancestor of an observed value out of
    constant_data, so the likelihood has to observe the scaled target as data
    of its own rather than as an expression of the two containers.
    """
    constant_data = fit_mmm.idata.constant_data
    assert {"target_data", "target_scale"} <= set(constant_data.data_vars)
    assert "target_scaled" not in constant_data.data_vars

    expected = constant_data["target_data"] / constant_data["target_scale"]
    observed = fit_mmm.idata.observed_data[fit_mmm.output_var]
    xr.testing.assert_allclose(
        observed.transpose(*expected.dims), expected, check_dim_order=False
    )


def test_scale_target_sets_nan_and_inf_to_zero():
    from pymc_marketing.mmm.mmm import _scale_target

    target = xr.DataArray(
        [[0.0, 1.0, 2.0], [0.0, 3.0, 4.0]],
        dims=("date", "geo"),
        coords={"geo": ["zero", "zero_scale", "ok"]},
    )
    scale = xr.DataArray([0.0, 0.0, 2.0], dims="geo", coords={"geo": target.geo})

    scaled = _scale_target(target, scale)

    np.testing.assert_array_equal(scaled.values, [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    assert scaled.dims == target.dims


def test_new_data_updates_the_scaled_target(fit_mmm, df, target_column):
    """Setting new data through the MMM moves target_data and the observed
    scaled target together."""
    fitted = fit_mmm.model["target_data"].get_value().copy()
    new = df.copy()
    new[target_column] = new[target_column] * 10
    model = fit_mmm._set_xarray_data(
        fit_mmm._posterior_predictive_data_transformation(
            new.drop(columns=[target_column]), new[target_column]
        ),
        model=fit_mmm.model,
        clone_model=True,
    )

    target = model["target_data"].get_value()
    scale = model["target_scale"].get_value()
    np.testing.assert_allclose(target, fitted * 10)
    np.testing.assert_allclose(model["target_scaled"].get_value(), target / scale)


def test_fit_with_dataset_embedded_target(single_dim_data):
    """Fit with an xr.Dataset that already contains the target variable.

    Exercises the guard in :meth:`MMM.build_model` that reads ``_target``
    from the canonical dataset rather than from the raw ``y`` parameter.
    """
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    X_df, y = single_dim_data
    dataset = to_mmm_dataset(
        X_df,
        y,
        date_column="date",
        channel_columns=["channel_1", "channel_2", "channel_3"],
    )
    assert "_target" in dataset.data_vars

    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X=dataset, y=None)

    assert "_target" in mmm.xarray_dataset.data_vars
    assert "_channel" in mmm.xarray_dataset.data_vars
    assert "date" in mmm.xarray_dataset.coords
    assert "channel" in mmm.xarray_dataset.coords
    assert mmm.xarray_dataset["_target"].dims == ("date",)
    assert mmm.xarray_dataset["_target"].shape == (14,)
    assert mmm.model is not None
    assert hasattr(mmm, "model_coords")
    assert "date" in mmm.model_coords
    # Additional assertions for coverage
    assert mmm.model_coords["date"].shape == (14,)
    assert len(mmm.model_coords) >= 1
    assert str(mmm.model_coords["date"].dtype).startswith("datetime64")
    assert mmm.xarray_dataset["_target"].dtype.kind in ["f", "i"]  # float or int
    assert mmm.xarray_dataset["_channel"].shape == (14, 3)  # 14 dates, 3 channels
    # Even more assertions for coverage
    assert mmm.xarray_dataset["_target"].size == 14
    assert mmm.xarray_dataset["_channel"].size == 42  # 14 * 3
    assert mmm.xarray_dataset.nbytes > 0
    assert len(mmm.xarray_dataset.data_vars) >= 2  # _target and _channel at least
    assert len(mmm.xarray_dataset.coords) >= 2  # date and channel at least
    # Check that we can access the actual values
    assert not mmm.xarray_dataset["_target"].isnull().any()
    assert not mmm.xarray_dataset["_channel"].isnull().any()


class _SegmentEffect(DataVarMuEffect):
    """Reads a ``(date, geo, segment)`` variable, which a long frame cannot hold.

    Defined at module level so that ``MMM.load`` can import it by ``__type__``.
    """

    def create_effect(self, mmm):  # type: ignore[override]
        coef = pmd.Normal(f"{self.prefix}_coef", 0, 1, dims=("segment",))
        return pmd.Deterministic(
            f"{self.prefix}_contribution",
            (coef * mmm.model[self.data_vars[0]]).sum("segment"),
        )


class TestFitWithXarrayInput:
    """Regression tests for #3227: ``fit`` accepts the documented xarray inputs.

    ``fit`` must take the same ``xr.Dataset`` forms as ``build_model`` (a target
    embedded as ``target`` / ``_target``, or a separate ``y`` DataArray) and an
    ``xr.DataArray`` of media with ``y``, and store ``fit_data`` in the same wide
    layout as for a ``DataFrame`` so that ``save`` / ``load`` keep working.
    """

    CHANNELS = ["tv", "radio"]
    CONTROLS = ["price"]

    @pytest.fixture(params=[(), ("geo",)], ids=["national", "panel"])
    def inputs(self, request) -> dict:
        """Media, controls and target as xarray objects, and the same data as a DataFrame.

        The ``geo`` labels are sorted, so the DataFrame path and the Dataset path
        agree on the coordinate order.
        """
        dims = request.param
        rng = np.random.default_rng(3227)
        dates = pd.date_range("2024-01-01", periods=8, freq="W-MON")
        coords = {"date": dates, **({"geo": ["east", "north"]} if dims else {})}
        sizes = [len(values) for values in coords.values()]
        media = xr.DataArray(
            rng.uniform(0.5, 1.5, (*sizes, len(self.CHANNELS))),
            dims=(*coords, "channel"),
            coords={**coords, "channel": self.CHANNELS},
        )
        control = xr.DataArray(
            rng.uniform(0.0, 1.0, (*sizes, len(self.CONTROLS))),
            dims=(*coords, "control"),
            coords={**coords, "control": self.CONTROLS},
        )
        target = media.sum("channel") + 1.0
        X_df = (
            xr.merge([media.to_dataset("channel"), control.to_dataset("control")])
            .to_dataframe()
            .reset_index()
        )
        y = target.to_series().reset_index(drop=True).rename("y")
        return {
            "dims": dims,
            "media": media,
            "control": control,
            "target": target,
            "X_df": X_df,
            "y": y,
        }

    def _mmm(
        self, dims, control_columns, *, date_column="date", target_column="y"
    ) -> MMM:
        return MMM(
            date_column=date_column,
            target_column=target_column,
            channel_columns=self.CHANNELS,
            control_columns=control_columns,
            dims=dims,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )

    def _X_without_target(self, inputs, X_type):
        """``X`` of the given type (``dataset``, ``dataarray`` or ``dataframe``)."""
        if X_type == "dataset":
            return xr.Dataset({"media": inputs["media"], "_control": inputs["control"]})
        if X_type == "dataarray":
            return inputs["media"]
        return inputs["X_df"]

    @pytest.mark.parametrize("form", ["target", "_target", "separate_y"])
    def test_fit_with_dataset_stores_dataframe_layout(
        self, inputs, form, mock_pymc_sample
    ):
        X = xr.Dataset({"media": inputs["media"], "_control": inputs["control"]})
        y = None
        if form == "separate_y":
            y = inputs["target"]
        else:
            X[form] = inputs["target"]
        mmm = self._mmm(inputs["dims"], self.CONTROLS)

        mmm.fit(X, y)

        # The model trains on the real target, not on a placeholder.
        np.testing.assert_allclose(mmm.y, inputs["target"].values)
        expected = self._mmm(inputs["dims"], self.CONTROLS).create_fit_data(
            inputs["X_df"], inputs["y"]
        )
        xr.testing.assert_allclose(mmm.idata.fit_data.to_dataset(), expected)

    def test_fit_with_dataarray_stores_dataframe_layout(self, inputs, mock_pymc_sample):
        mmm = self._mmm(inputs["dims"], None)

        mmm.fit(inputs["media"], inputs["target"])

        np.testing.assert_allclose(mmm.y, inputs["target"].values)
        expected = self._mmm(inputs["dims"], None).create_fit_data(
            inputs["X_df"].drop(columns=self.CONTROLS), inputs["y"]
        )
        xr.testing.assert_allclose(mmm.idata.fit_data.to_dataset(), expected)

    @pytest.mark.parametrize("X_type", ["dataset", "dataarray", "dataframe"])
    def test_fit_without_target_raises_value_error(
        self, inputs, X_type, mock_pymc_sample
    ):
        """``X`` with neither an embedded target nor ``y`` is a user error.

        ``fit`` must not train on a placeholder target of zeros instead.
        """
        X = self._X_without_target(inputs, X_type)
        controls = None if X_type == "dataarray" else self.CONTROLS
        mmm = self._mmm(inputs["dims"], controls)

        with pytest.raises(ValueError, match="target"):
            mmm.fit(X)

    @pytest.mark.parametrize("X_type", ["dataset", "dataarray", "dataframe"])
    def test_create_fit_data_without_target_raises_value_error(self, inputs, X_type):
        """``create_fit_data`` rejects ``X`` without a target when ``y`` is omitted."""
        X = self._X_without_target(inputs, X_type)
        controls = None if X_type == "dataarray" else self.CONTROLS
        mmm = self._mmm(inputs["dims"], controls)

        with pytest.raises(ValueError, match="target"):
            mmm.create_fit_data(X)

    @pytest.mark.parametrize("X_type", ["dataset", "dataframe"])
    def test_fit_with_output_var_named_column_raises_value_error(
        self, inputs, X_type, mock_pymc_sample
    ):
        """A column named like the output variable is rejected with ``y`` omitted too."""
        if X_type == "dataset":
            X = xr.Dataset(
                {
                    "media": inputs["media"],
                    "_control": inputs["control"],
                    "target": inputs["target"],
                    "y": inputs["target"],
                }
            )
        else:
            X = inputs["X_df"].assign(target=inputs["y"].to_numpy(), y=0.0)
        mmm = self._mmm(inputs["dims"], self.CONTROLS, target_column="target")

        with pytest.raises(ValueError, match="conflicts with the target"):
            mmm.fit(X)

    @staticmethod
    def _unsorted_panel_dataset(
        media_dims: tuple[str, ...] = ("date", "geo", "channel"),
    ) -> xr.Dataset:
        """Panel Dataset with unsorted ``geo`` labels and media on ``media_dims``."""
        rng = np.random.default_rng(3227)
        dates = pd.date_range("2024-01-01", periods=8, freq="W-MON")
        geos = ["north", "east"]
        channels = TestFitWithXarrayInput.CHANNELS
        media = xr.DataArray(
            rng.uniform(0.5, 1.5, (len(dates), len(geos), len(channels))),
            dims=("date", "geo", "channel"),
            coords={"date": dates, "geo": geos, "channel": channels},
        )
        control = xr.DataArray(
            rng.uniform(0.0, 1.0, (len(dates), len(geos), 1)),
            dims=("date", "geo", "control"),
            coords={"date": dates, "geo": geos, "control": ["price"]},
        )
        return xr.Dataset(
            {
                "media": media.transpose(*media_dims),
                "_control": control,
                "target": media.sum("channel") + 1,
            }
        )

    def test_fit_with_dataset_keeps_label_order_in_dataframe_layout(
        self, mock_pymc_sample
    ):
        """``fit_data`` is laid out on ``(date, geo)`` and keeps the model's label order."""
        mmm = self._mmm(("geo",), self.CONTROLS)

        mmm.fit(self._unsorted_panel_dataset(media_dims=("geo", "channel", "date")))

        fit_data = mmm.idata.fit_data.to_dataset()
        assert set(fit_data.data_vars) == {*self.CHANNELS, *self.CONTROLS, "y"}
        assert {name: var.dims for name, var in fit_data.data_vars.items()} == {
            name: ("date", "geo") for name in fit_data.data_vars
        }
        assert list(fit_data.coords["geo"].values) == ["north", "east"]
        assert list(mmm.model.coords["geo"]) == ["north", "east"]

    @pytest.mark.parametrize("fit_from", ["dataset", "dataframe"])
    def test_load_keeps_posterior_paired_with_unsorted_dataset_labels(
        self, fit_from, tmp_path, mock_pymc_sample
    ):
        """A loaded model predicts like the saved one for unsorted ``geo`` labels.

        The model is built from a Dataset whose ``geo`` labels are not sorted,
        so its posterior keeps that order, while ``load`` rebuilds the model from
        ``fit_data`` as a DataFrame. Posterior draws are matched by position, so
        the rebuilt model must use the posterior's label order.
        """
        ds = self._unsorted_panel_dataset()
        mmm = self._mmm(("geo",), self.CONTROLS)
        if fit_from == "dataset":
            mmm.fit(ds)
        else:
            df = (
                xr.merge(
                    [
                        ds["media"].to_dataset("channel"),
                        ds["_control"].to_dataset("control"),
                        ds["target"].rename("y"),
                    ]
                )
                .to_dataframe()
                .reset_index()
            )
            mmm.build_model(ds)
            mmm.fit(df.drop(columns="y"), df["y"])
        file = str(tmp_path / "unsorted_geo.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        # The training data follows the posterior's labels too, not only the coords.
        xr.testing.assert_allclose(loaded.xarray_dataset, mmm.xarray_dataset)

        X_new = ds[["media", "_control"]]
        kwargs = {
            "var_names": ["channel_contribution", "y"],
            "extend_idata": False,
            "progressbar": False,
            "random_seed": 0,
        }
        xr.testing.assert_allclose(
            loaded.sample_posterior_predictive(X_new, **kwargs),
            mmm.sample_posterior_predictive(X_new, **kwargs),
        )

    @pytest.mark.parametrize("date_column", ["date", "week"])
    def test_fit_with_dataset_save_load_roundtrip(
        self, inputs, date_column, tmp_path, mock_pymc_sample
    ):
        X = xr.Dataset(
            {
                "media": inputs["media"],
                "_control": inputs["control"],
                "target": inputs["target"],
            }
        )
        mmm = self._mmm(inputs["dims"], self.CONTROLS, date_column=date_column)
        mmm.fit(X)

        file = str(tmp_path / "dataset_fit.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        assert mmm.idata.fit_data["y"].dims == (date_column, *inputs["dims"])
        xr.testing.assert_allclose(loaded.xarray_dataset, mmm.xarray_dataset)
        xr.testing.assert_equal(loaded.idata.posterior, mmm.idata.posterior)

    @pytest.mark.parametrize("date_column", ["date", "week"])
    def test_build_from_idata_reads_the_legacy_fit_data_layout(
        self, inputs, date_column, mock_pymc_sample
    ):
        """``fit_data`` with one row dim and the date as a variable still loads.

        Files written before ``fit_data`` had ``(date, *dims)`` coordinates store
        the flat frame passed to ``fit``.
        """
        mmm = self._mmm(inputs["dims"], self.CONTROLS, date_column=date_column)
        X_df = inputs["X_df"].rename(columns={"date": date_column})
        mmm.fit(X_df, inputs["y"])
        legacy = pd.concat([X_df, inputs["y"]], axis=1).to_xarray()
        idata = mmm.idata.copy()
        idata["fit_data"] = xr.DataTree(legacy)

        rebuilt = self._mmm(inputs["dims"], self.CONTROLS, date_column=date_column)
        rebuilt.build_from_idata(idata)

        xr.testing.assert_allclose(rebuilt.xarray_dataset, mmm.xarray_dataset)
        pd.testing.assert_frame_equal(rebuilt.X, X_df, check_names=False)

    @pytest.mark.parametrize("date_column", ["date", "week"])
    @pytest.mark.parametrize("fit_from", ["dataframe", "dataset"])
    def test_load_sets_x_to_the_long_fit_frame(
        self, inputs, fit_from, date_column, tmp_path, mock_pymc_sample
    ):
        """A loaded model exposes ``X`` as the long frame of ``fit_data``.

        ``build_from_idata`` rebuilds the model from an ``xr.Dataset``, but ``X``
        keeps the frame that ``load`` has always set, whatever ``fit`` was given.
        """
        X_df = inputs["X_df"].rename(columns={"date": date_column})
        mmm = self._mmm(inputs["dims"], self.CONTROLS, date_column=date_column)
        if fit_from == "dataset":
            mmm.fit(
                xr.Dataset(
                    {
                        "media": inputs["media"],
                        "_control": inputs["control"],
                        "target": inputs["target"],
                    }
                )
            )
        else:
            mmm.fit(X_df, inputs["y"])

        file = str(tmp_path / "x_after_load.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        # netCDF stores the dates at nanosecond resolution.
        pd.testing.assert_frame_equal(
            loaded.X, X_df.astype({date_column: "datetime64[ns]"})
        )

    def test_load_leaves_extra_dim_mu_effect_data_out_of_x(
        self, tmp_path, mock_pymc_sample
    ):
        """``X`` after load has one row per date and geo, without extra-dim data.

        ``promo`` is on ``(date, geo, segment)``: a long frame could only hold it
        by repeating every other column along ``segment``.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)
        df = self._fit_frame(ds, "date")
        mmm.fit(df.drop(columns="y"), df["y"])

        file = str(tmp_path / "x_extra_dim.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        pd.testing.assert_frame_equal(
            loaded.X,
            df.drop(columns="y")
            .sort_values(["date", "geo"], ignore_index=True)
            .astype({"date": "datetime64[ns]"}),
        )

    def test_build_from_idata_raises_when_posterior_labels_differ(
        self, mock_pymc_sample
    ):
        """A posterior whose ``geo`` labels differ from ``fit_data`` cannot be loaded.

        Posterior draws are matched to the model by position, so a silent
        reindex would pair them with the wrong labels.
        """
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.fit(self._unsorted_panel_dataset())
        idata = xr.DataTree.from_dict(
            {
                "/posterior": mmm.idata.posterior.sel(geo=["north"]).to_dataset(),
                "/fit_data": mmm.idata.fit_data.to_dataset(),
            }
        )

        with pytest.raises(ValueError, match=r"'geo' labels of the data .* posterior"):
            self._mmm(("geo",), self.CONTROLS).build_from_idata(idata)

    def _dataset_with_promo(self, promo_dims: tuple[str, ...]) -> xr.Dataset:
        """Unsorted panel Dataset plus a ``promo`` variable on ``promo_dims``."""
        ds = self._unsorted_panel_dataset()
        coords = {
            "date": ds["date"].values,
            "geo": ds["geo"].values,
            "segment": ["s3", "s1", "s2"],
        }
        rng = np.random.default_rng(2938)
        promo = xr.DataArray(
            rng.normal(size=[len(coords[dim]) for dim in promo_dims]),
            dims=promo_dims,
            coords={dim: coords[dim] for dim in promo_dims},
        )
        return ds.assign(promo=promo)

    def _fit_frame(self, ds: xr.Dataset, date_column: str) -> pd.DataFrame:
        """``ds`` as a long frame of media, controls and target, without ``promo``."""
        return (
            xr.merge(
                [
                    ds["media"].to_dataset("channel"),
                    ds["_control"].to_dataset("control"),
                    ds["target"].rename("y"),
                ]
            )
            .to_dataframe()
            .reset_index()
            .rename(columns={"date": date_column})
        )

    @pytest.mark.parametrize("date_column", ["date", "week"])
    @pytest.mark.parametrize("fit_from", ["dataset", "dataframe"])
    @pytest.mark.parametrize(
        "promo_dims, effect",
        [
            (("date", "geo"), ControlMuEffect(data_vars=["promo"], prefix="promo")),
            (("date",), ControlMuEffect(data_vars=["promo"], prefix="promo")),
            (("geo",), ControlMuEffect(data_vars=["promo"], prefix="promo")),
            (
                ("date", "geo", "segment"),
                _SegmentEffect(data_vars=["promo"], prefix="promo"),
            ),
        ],
        ids=["date-geo", "date-only", "geo-only", "extra-dim"],
    )
    def test_save_load_keeps_mu_effect_data(
        self, promo_dims, effect, fit_from, date_column, tmp_path, mock_pymc_sample
    ):
        """``MMM.load`` rebuilds a model whose mu_effect reads data missing from X (#2938).

        The effect data only exists in the Dataset the model was built from, so
        ``fit_data`` must store it with its own dims and ``load`` must put it back.
        """
        ds = self._dataset_with_promo(promo_dims)
        mmm = self._mmm(("geo",), self.CONTROLS, date_column=date_column)
        mmm.add_mu_effect(effect)
        if fit_from == "dataset":
            mmm.fit(ds)
        else:
            mmm.build_model(ds)
            df = self._fit_frame(ds, date_column)
            mmm.fit(df.drop(columns="y"), df["y"])

        stored = mmm.idata.fit_data["promo"]
        assert stored.dims == tuple(
            date_column if dim == "date" else dim for dim in promo_dims
        )

        file = str(tmp_path / "mu_effect_data.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        xr.testing.assert_allclose(loaded.xarray_dataset, mmm.xarray_dataset)
        assert {dim: list(v) for dim, v in loaded.model.coords.items()} == {
            dim: list(v) for dim, v in mmm.model.coords.items()
        }
        dims = loaded.model.named_vars_to_dims["promo"]
        got = xr.DataArray(
            loaded.model["promo"].eval(),
            dims=dims,
            coords={dim: list(loaded.model.coords[dim]) for dim in dims},
        )
        xr.testing.assert_allclose(got, ds["promo"].transpose(*dims).reindex_like(got))

    @pytest.mark.parametrize(
        "promo_dims, effect",
        [
            (("date",), ControlMuEffect(data_vars=["promo"], prefix="promo")),
            (
                ("date", "geo", "segment"),
                _SegmentEffect(data_vars=["promo"], prefix="promo"),
            ),
        ],
        ids=["date-only", "extra-dim"],
    )
    def test_save_load_keeps_mu_effect_data_with_string_dates(
        self, promo_dims, effect, tmp_path, mock_pymc_sample
    ):
        """mu_effect data loads with its values when the ``date`` labels are strings.

        Effect data off the ``(date, *dims)`` layout used to be restored as all
        NaN, because its string dates did not match the converted dates.
        """
        ds = self._dataset_with_promo(promo_dims)
        ds = ds.assign_coords(
            date=ds.indexes["date"].strftime("%Y-%m-%d").to_numpy(dtype=object)
        )
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(effect)
        mmm.fit(ds)

        file = str(tmp_path / "string_dates.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        got = loaded.model["promo"].eval()
        assert not np.isnan(got).any()
        np.testing.assert_allclose(got, mmm.model["promo"].eval())

    @pytest.mark.parametrize("date_column", ["date", "week"])
    def test_save_load_keeps_mu_effect_data_from_fit_frame(
        self, date_column, tmp_path, mock_pymc_sample
    ):
        """``MMM.load`` rebuilds a model whose mu_effect data is a column of X (#2938).

        Case 1 of the issue: ``promo`` is on ``(date, geo)`` and the frame passed
        to ``fit`` holds it, so ``fit_data`` stores it from that frame.
        """
        ds = self._dataset_with_promo(("date", "geo"))
        mmm = self._mmm(("geo",), self.CONTROLS, date_column=date_column)
        mmm.add_mu_effect(ControlMuEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)
        promo = ds["promo"].to_dataframe().reset_index()
        df = self._fit_frame(ds, date_column).merge(
            promo.rename(columns={"date": date_column}), on=[date_column, "geo"]
        )
        # X holds the same promo as the built model, so nothing warns.
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            mmm.fit(df.drop(columns="y"), df["y"])

        assert mmm.idata.fit_data["promo"].dims == (date_column, "geo")

        file = str(tmp_path / "mu_effect_frame.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        xr.testing.assert_allclose(loaded.xarray_dataset, mmm.xarray_dataset)
        dims = loaded.model.named_vars_to_dims["promo"]
        got = xr.DataArray(
            loaded.model["promo"].eval(),
            dims=dims,
            coords={dim: list(loaded.model.coords[dim]) for dim in dims},
        )
        xr.testing.assert_allclose(got, ds["promo"].transpose(*dims).reindex_like(got))

    @pytest.mark.parametrize("fit_from", ["dataset", "dataframe"])
    def test_loaded_model_predicts_like_the_saved_one_with_mu_effect_data(
        self, fit_from, tmp_path, mock_pymc_sample
    ):
        """A loaded model predicts on new mu_effect data like the saved one (#2938).

        ``promo`` has an extra ``segment`` dim, so ``load`` must restore it with
        that dim for ``set_data`` to write the new values. The new data has fewer
        dates than the training data, so stale ``promo`` values would not fit.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        if fit_from == "dataset":
            mmm.fit(ds)
        else:
            mmm.build_model(ds)
            df = self._fit_frame(ds, "date")
            mmm.fit(df.drop(columns="y"), df["y"])
        file = str(tmp_path / "predict_after_load.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        # Four dates after the training data, with new values.
        new_dates = pd.date_range(ds["date"].values[-1], periods=5, freq="W-MON")[1:]
        X_new = ds[["media", "_control", "promo"]].isel(date=slice(4)) * 2
        X_new = X_new.assign_coords(date=new_dates)
        kwargs = {
            "var_names": ["promo_contribution", "y"],
            "extend_idata": False,
            "progressbar": False,
            "random_seed": 0,
        }
        expected = mmm.sample_posterior_predictive(X_new, **kwargs)
        got = loaded.sample_posterior_predictive(X_new, **kwargs)

        assert got.sizes["date"] == 4
        xr.testing.assert_allclose(got, expected)

    def test_save_load_keeps_mu_effect_data_with_string_dates_in_fit_frame(
        self, tmp_path, mock_pymc_sample
    ):
        """mu_effect data is stored when X holds the dates as strings.

        The model is built from a Dataset with datetime dates and fit on a frame
        with the same dates as strings, so the labels only differ in type.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)
        df = self._fit_frame(ds, "date")
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            mmm.fit(df.drop(columns="y"), df["y"])

        assert "promo" in mmm.idata.fit_data
        file = str(tmp_path / "string_dates_frame.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        got = loaded.model["promo"].eval()
        assert not np.isnan(got).any()
        np.testing.assert_allclose(got, mmm.model["promo"].eval())

    def test_load_keeps_the_posterior_order_of_a_mu_effect_dim(
        self, tmp_path, mock_pymc_sample
    ):
        """An extra mu_effect dim follows the posterior's label order after load.

        The model is built with ``segment`` unsorted and fit on a Dataset with
        ``segment`` sorted, so ``fit_data`` and the posterior disagree on order.
        Posterior draws are matched by position, so the rebuilt model must use
        the posterior's order.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)
        mmm.fit(ds.reindex(segment=["s1", "s2", "s3"]))

        file = str(tmp_path / "segment_order.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        posterior_order = list(mmm.idata.posterior.indexes["segment"])
        assert posterior_order == ["s3", "s1", "s2"]
        assert list(loaded.model.coords["segment"]) == posterior_order
        dims = loaded.model.named_vars_to_dims["promo"]
        got = xr.DataArray(
            loaded.model["promo"].eval(),
            dims=dims,
            coords={dim: list(loaded.model.coords[dim]) for dim in dims},
        )
        xr.testing.assert_allclose(got, ds["promo"].transpose(*dims).reindex_like(got))

    def test_fit_data_takes_mu_effect_data_from_dataset_x(self, mock_pymc_sample):
        """``fit_data`` stores the mu_effect data of the Dataset passed to fit.

        The model is built from one Dataset and fit on another with the same
        labels, as the DataFrame branch prefers the columns of X. The posterior
        is fit on the built data, so this warns.
        """
        ds_build = self._dataset_with_promo(("date", "geo", "segment"))
        ds_fit = ds_build.assign(promo=ds_build["promo"] * 2)
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds_build)

        with pytest.warns(UserWarning, match=r"\['promo'\] passed to fit differs"):
            mmm.fit(ds_fit)

        xr.testing.assert_allclose(
            mmm.idata.fit_data.to_dataset()["promo"],
            ds_fit["promo"].transpose("date", "geo", "segment"),
        )

    def test_create_fit_data_keeps_mu_effect_data_without_a_built_model(self):
        """``create_fit_data`` stores the mu_effect data of X before the model is built."""
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))

        fit_data = mmm.create_fit_data(ds)

        xr.testing.assert_allclose(
            fit_data["promo"], ds["promo"].transpose("date", "geo", "segment")
        )

    def test_save_load_keeps_mu_effect_data_built_with_string_dates(
        self, tmp_path, mock_pymc_sample
    ):
        """mu_effect data is stored when the built model holds string dates.

        The model is built from a Dataset with string dates, which keep their
        type, and fit on a frame with the same dates as datetimes.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        df = self._fit_frame(ds, "date")
        ds = ds.assign_coords(
            date=ds.indexes["date"].strftime("%Y-%m-%d").to_numpy(dtype=object)
        )
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            mmm.fit(df.drop(columns="y"), df["y"])

        assert "promo" in mmm.idata.fit_data
        file = str(tmp_path / "built_string_dates.nc")
        mmm.save(file)
        loaded = MMM.load(file)

        got = loaded.model["promo"].eval()
        assert not np.isnan(got).any()
        np.testing.assert_allclose(got, mmm.model["promo"].eval())

    def test_fit_data_keeps_mu_effect_data_on_non_date_labels(self, mock_pymc_sample):
        """mu_effect data is stored when the ``date`` labels are not dates.

        ``"W00"`` does not parse as a date, so the labels are matched as given
        rather than all turned into ``NaT``, which made ``fit`` fail.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        ds = ds.assign_coords(date=[f"W{i:02d}" for i in range(ds.sizes["date"])])
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            mmm.fit(ds.drop_vars(["promo", "segment"]))

        xr.testing.assert_allclose(
            mmm.idata.fit_data.to_dataset()["promo"],
            ds["promo"].transpose("date", "geo", "segment"),
        )

    @pytest.mark.parametrize(
        "relabel, warns",
        [
            (lambda ds: ds.isel(date=slice(None, None, -1)), False),
            (
                lambda ds: ds.assign_coords(date=[f"W{i:02d}" for i in range(1, 9)]),
                True,
            ),
        ],
        ids=["same-labels-reversed", "other-labels"],
    )
    def test_fit_compares_mu_effect_data_on_non_date_labels_as_given(
        self, relabel, warns, mock_pymc_sample
    ):
        """X's mu_effect data on ``"W00"``-style labels is compared label by label.

        Turned into ``NaT``, every label matched every other: reversed labels
        warned and other labels did not.
        """
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        ds = ds.assign_coords(date=[f"W{i:02d}" for i in range(ds.sizes["date"])])
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)

        if warns:
            with pytest.warns(UserWarning, match=r"\['promo'\] passed to fit differs"):
                mmm.fit(relabel(ds))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                mmm.fit(relabel(ds))

    def test_fit_warns_when_mu_effect_data_labels_differ(self, mock_pymc_sample):
        """``fit_data`` skips mu_effect data whose labels differ from the fit data."""
        ds = self._dataset_with_promo(("date", "geo", "segment"))
        mmm = self._mmm(("geo",), self.CONTROLS)
        mmm.add_mu_effect(_SegmentEffect(data_vars=["promo"], prefix="promo"))
        mmm.build_model(ds)
        df = self._fit_frame(ds, "date").query("geo == 'north'")

        with pytest.warns(
            UserWarning, match=r"'geo' labels of the built model"
        ) as record:
            mmm.fit(df.drop(columns="y"), df["y"])

        assert "promo" not in mmm.idata.fit_data
        # The warning points at the caller of fit, not at library code.
        (warning,) = [w for w in record if "mu_effect data" in str(w.message)]
        assert warning.filename == __file__

        # create_fit_data is public: a direct call points at its caller too.
        with pytest.warns(UserWarning, match=r"'geo' labels") as record:
            mmm.create_fit_data(df.drop(columns="y"), df["y"])
        (warning,) = [w for w in record if "mu_effect data" in str(w.message)]
        assert warning.filename == __file__


def test_fit_with_dataframe_embedded_target_column(simple_mmm_data, mock_pymc_sample):
    """``fit`` reads the ``target_column`` of ``X`` when ``y`` is omitted (#3227).

    ``build_model`` documents this form; ``fit`` must not replace the column by a
    placeholder target of zeros.
    """
    X = simple_mmm_data["X"].assign(target=simple_mmm_data["y"].to_numpy())
    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        target_column="target",
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.fit(X)

    np.testing.assert_allclose(mmm.y, X["target"].to_numpy())
    np.testing.assert_allclose(
        mmm.idata.fit_data["target"].values, X["target"].to_numpy()
    )


def test_sample_prior_predictive(mmm: MMM, target_column, df: pd.DataFrame):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    mmm.sample_prior_predictive(X, y)

    assert isinstance(mmm.prior, xr.Dataset)
    assert isinstance(mmm.prior_predictive, xr.Dataset)


class TestMultidimMMMEdgeCases:
    @staticmethod
    def _build_basic_mmm() -> MMM:
        return MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            adstock=GeometricAdstock(l_max=10),
            saturation=LogisticSaturation(),
        )

    def test_single_row_dataframe(self, simple_mmm_data):
        """Single-row inputs should still build a numerically valid model."""
        X = simple_mmm_data["X"].head(1).copy()
        y = simple_mmm_data["y"].head(1).copy()
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        assert int(mmm.xarray_dataset.sizes["date"]) == 1
        assert np.isfinite(np.asarray(mmm.scalers["_channel"].values)).all()
        assert np.isfinite(np.asarray(mmm.scalers["_target"].values)).all()

    @pytest.mark.parametrize(
        "zero_columns",
        [["channel_1"], ["channel_1", "channel_2"]],
    )
    def test_all_zeros_in_channel_yields_zero_scale_and_finite_scaled_data(
        self, simple_mmm_data, zero_columns
    ):
        """All-zero channel(s) must give zero scalers and a finite scaled tensor.

        The scalers themselves are computed from the raw data and can legally
        be ``0``. What matters is that the in-graph ``channel_data /
        channel_scale`` is clamped to a finite value by the NaN/Inf guard in
        ``MMM.build_model``, otherwise the likelihood receives ``NaN``.
        """
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy()
        for column in zero_columns:
            X[column] = 0.0

        mmm = self._build_basic_mmm()
        mmm.build_model(X, y)

        channel_scales = np.asarray(mmm.scalers["_channel"].values)
        assert np.isfinite(channel_scales).all()
        for column in zero_columns:
            col_idx = mmm.channel_columns.index(column)
            assert channel_scales[col_idx] == pytest.approx(0.0)

        scaled = fast_eval(mmm.channel_data_scaled)
        assert np.isfinite(scaled).all()
        for column in zero_columns:
            col_idx = mmm.channel_columns.index(column)
            np.testing.assert_array_equal(scaled[..., col_idx], 0.0)

    def test_scaled_channel_selects_by_name(self, simple_mmm_data):
        """scaled_channel returns the same slice as isel by channel_columns index."""
        mmm = self._build_basic_mmm()
        mmm.build_model(simple_mmm_data["X"], simple_mmm_data["y"])

        by_name = fast_eval(mmm.scaled_channel("channel_2"))
        by_index = fast_eval(mmm.channel_data_scaled.isel(channel=1))

        np.testing.assert_allclose(by_name, by_index)

        with pytest.raises(ValueError, match="not in model channel coords"):
            mmm.scaled_channel("missing_channel")

        unbuilt = self._build_basic_mmm()
        with pytest.raises(ValueError, match="Model was not built"):
            unbuilt.scaled_channel("channel_1")

    def test_scaled_channel_for_reordered_dataset(self, simple_mmm_data):
        """A Dataset in another channel order still yields the named channel."""
        X_df = simple_mmm_data["X"]
        y = simple_mmm_data["y"]
        dates = pd.DatetimeIndex(X_df["date"])
        channel_columns = ["channel_1", "channel_2", "channel_3"]
        dataset_order = ["channel_3", "channel_1", "channel_2"]
        t = np.arange(len(dates), dtype=float)
        media = np.column_stack(
            [
                t + 1.0,
                t**2 + 1.0,
                np.full(len(dates), 7.0),
            ]
        )
        X = xr.Dataset(
            {"media": (["date", "channel"], media)},
            coords={"date": dates, "channel": dataset_order},
        )

        mmm = self._build_basic_mmm()
        mmm.build_model(X, y)

        assert list(mmm.model_coords["channel"]) == channel_columns

        got = fast_eval(mmm.scaled_channel("channel_1"))
        expected = X["media"].sel(channel="channel_1") / mmm.scalers["_channel"].sel(
            channel="channel_1"
        )
        np.testing.assert_allclose(got, expected.values)

    def test_mu_effects_share_one_pm_data_node(self, simple_mmm_data):
        """MMM.build_model registers shared DataVarMuEffect inputs once."""
        X_df = simple_mmm_data["X"]
        y = simple_mmm_data["y"]
        dates = pd.DatetimeIndex(X_df["date"])
        channels = ["channel_1", "channel_2", "channel_3"]
        shared_aux = np.linspace(0.1, 1.0, len(dates))

        X = xr.Dataset(
            {
                "media": (["date", "channel"], X_df[channels].values),
                "shared_aux": (["date"], shared_aux),
            },
            coords={"date": dates, "channel": channels},
        )

        class SharedEffectA(DataVarMuEffect):
            data_vars: list[str] = ["shared_aux"]
            prefix: str = "aux_a"

            def create_effect(self, mmm):  # type: ignore
                return pm.Deterministic(
                    f"{self.prefix}_contrib", mmm.model["shared_aux"]
                )

        class SharedEffectB(DataVarMuEffect):
            data_vars: list[str] = ["shared_aux"]
            prefix: str = "aux_b"

            def create_effect(self, mmm):  # type: ignore
                return pm.Deterministic(
                    f"{self.prefix}_contrib", 2.0 * mmm.model["shared_aux"]
                )

        mmm = (
            MMM(
                date_column="date",
                channel_columns=channels,
                target_column="target",
                adstock=GeometricAdstock(l_max=4),
                saturation=LogisticSaturation(),
            )
            .add_mu_effect(SharedEffectA())
            .add_mu_effect(SharedEffectB())
        )
        mmm.build_model(X, y)

        shared = mmm.model["shared_aux"]
        assert shared in mmm.model.data_vars
        assert [v for v in mmm.model.data_vars if v.name == "shared_aux"] == [shared]

    def test_media_mu_effect_priors_take_transformation_dims(self, simple_mmm_data):
        """MMM.build_model gives a MediaMuEffect one parameter per channel of its dim."""
        X_df = simple_mmm_data["X"]
        y = simple_mmm_data["y"]
        dates = pd.DatetimeIndex(X_df["date"])
        channels = ["channel_1", "channel_2", "channel_3"]
        extra_channels = ["extra_1", "extra_2"]
        X = xr.Dataset(
            {
                "media": (["date", "channel"], X_df[channels].values),
                "extra_media": (
                    ["date", "extra_channel"],
                    np.ones((len(dates), len(extra_channels))),
                ),
            },
            coords={
                "date": dates,
                "channel": channels,
                "extra_channel": extra_channels,
            },
        )
        mmm = MMM(
            date_column="date",
            channel_columns=channels,
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        ).add_mu_effect(
            MediaMuEffect(
                data_vars=["extra_media"],
                media_transformation=MediaTransformation(
                    adstock=GeometricAdstock(l_max=4, prefix="extra_adstock"),
                    saturation=LogisticSaturation(prefix="extra_saturation"),
                    adstock_first=True,
                    dims=("extra_channel",),
                ),
                channel_dim="extra_channel",
                prefix="extra",
            )
        )

        mmm.build_model(X, y)

        parameters = (
            "extra_adstock_alpha",
            "extra_saturation_lam",
            "extra_saturation_beta",
        )
        dims = mmm.model.named_vars_to_dims
        assert {name: dims[name] for name in parameters} == dict.fromkeys(
            parameters, ("extra_channel",)
        )

    def test_mu_effect_column_named_like_mmm_data_raises(self, simple_mmm_data):
        """An effect cannot reuse a data node registered by MMM itself."""
        X_df = simple_mmm_data["X"]
        y = simple_mmm_data["y"]
        dates = pd.DatetimeIndex(X_df["date"])
        channels = ["channel_1", "channel_2", "channel_3"]
        X = xr.Dataset(
            {
                "media": (["date", "channel"], X_df[channels].values),
                "channel_data": (["date"], np.linspace(0.1, 1.0, len(dates))),
            },
            coords={"date": dates, "channel": channels},
        )

        class CollidingEffect(DataVarMuEffect):
            data_vars: list[str] = ["channel_data"]
            prefix: str = "collide"

            def create_effect(self, mmm):  # type: ignore
                return pm.Deterministic(
                    f"{self.prefix}_contrib", mmm.model["channel_data"]
                )

        mmm = MMM(
            date_column="date",
            channel_columns=channels,
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        ).add_mu_effect(CollidingEffect())

        with pytest.raises(ValueError, match="registered by MMM itself"):
            mmm.build_model(X, y)

    def test_mu_effect_column_named_like_target_data_raises(self, simple_mmm_data):
        """An effect cannot silently reuse MMM's scaled target data node."""
        X_df = simple_mmm_data["X"]
        y = simple_mmm_data["y"]
        dates = pd.DatetimeIndex(X_df["date"])
        channels = ["channel_1", "channel_2", "channel_3"]
        X = xr.Dataset(
            {
                "media": (["date", "channel"], X_df[channels].values),
                "target_data": (["date"], np.linspace(0.1, 1.0, len(dates))),
            },
            coords={"date": dates, "channel": channels},
        )

        class CollidingEffect(DataVarMuEffect):
            data_vars: list[str] = ["target_data"]
            prefix: str = "collide"

            def create_effect(self, mmm):  # type: ignore
                return pm.Deterministic(
                    f"{self.prefix}_contrib", mmm.model["target_data"]
                )

        mmm = MMM(
            date_column="date",
            channel_columns=channels,
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        ).add_mu_effect(CollidingEffect())

        with pytest.raises(ValueError, match="registered by MMM itself"):
            mmm.build_model(X, y)

    def test_heterogeneous_zero_slice_channel_scaled_tensor_is_finite(self):
        """Per-dim channel scaling with one zero slice must not produce Inf.

        Mirrors :meth:`test_heterogeneous_zero_slice_target_scaled_tensor_is_finite`
        for the channel path: with ``DataDerivedScaling(dims=())`` the channel
        scaler keeps the ``geo`` dim. When one geo's channel column is
        all-zero, that slice's scaler is ``0`` and the un-guarded division
        would yield ``NaN`` / ``Inf``.
        """
        dates = pd.date_range("2024-01-01", periods=6, freq="W-MON")
        rows = []
        for date in dates:
            for geo in ("A", "B"):
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "channel_1": 1.0 if geo == "A" else 0.0,
                        "channel_2": 2.0 if geo == "A" else 0.0,
                        "y": 3.0 if geo == "A" else 5.0,
                    }
                )
        df = pd.DataFrame(rows)
        X = df[["date", "geo", "channel_1", "channel_2"]]
        y = df["y"]

        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            dims=("geo",),
            target_column="y",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            scaling=Scaling(
                target=DataDerivedScaling(dims=(), method="max"),
                channel=DataDerivedScaling(dims=(), method="max"),
            ),
        )
        mmm.build_model(X, y)

        channel_scaler = np.asarray(mmm.scalers["_channel"].values)
        assert mmm.scalers["_channel"].dims == ("geo", "channel")
        assert (channel_scaler == 0).any(), (
            "Test setup expects at least one zero-channel geo slice"
        )

        scaled = fast_eval(mmm.channel_data_scaled)
        assert np.isfinite(scaled).all()

    def test_target_all_zeros_with_max_scaling(self, simple_mmm_data):
        """All-zero target must yield a zero scaler and a finite scaled tensor.

        Locks in the NaN/Inf guard around ``_target / _target_scale`` in
        ``MMM.build_model`` (otherwise ``0 / 0`` would propagate ``NaN``
        into the likelihood).
        """
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy()
        y[:] = 0.0
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        assert np.asarray(mmm.scalers["_target"].values).item() == pytest.approx(0.0)

        scaled = fast_eval(mmm.target_data_scaled)
        assert np.isfinite(scaled).all()
        np.testing.assert_array_equal(scaled, 0.0)

    def test_heterogeneous_zero_slice_target_scaled_tensor_is_finite(self):
        """Per-dim target scaling with one zero slice must not produce Inf.

        With ``DataDerivedScaling(dims=())`` the scaler keeps the ``geo``
        dim. When one geo's target is all-zero, that slice's scaler is ``0``
        and ``_target / _target_scale`` would be ``0/0 = NaN`` (or ``+inf``
        for a non-zero numerator) without the guard added in ``build_model``.
        """
        dates = pd.date_range("2024-01-01", periods=6, freq="W-MON")
        rows = []
        for date in dates:
            for geo in ("A", "B"):
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "channel_1": 1.0 if geo == "A" else 0.0,
                        "channel_2": 2.0 if geo == "A" else 0.0,
                        "y": 3.0 if geo == "A" else 0.0,
                    }
                )
        df = pd.DataFrame(rows)
        X = df[["date", "geo", "channel_1", "channel_2"]]
        y = df["y"]

        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            dims=("geo",),
            target_column="y",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            scaling=Scaling(
                target=DataDerivedScaling(dims=(), method="max"),
                channel=DataDerivedScaling(dims=(), method="max"),
            ),
        )
        mmm.build_model(X, y)

        target_scaler = np.asarray(mmm.scalers["_target"].values)
        assert mmm.scalers["_target"].dims == ("geo",)
        assert (target_scaler == 0).any(), (
            "Test setup expects at least one zero-target geo to exercise the guard"
        )

        scaled_target = fast_eval(mmm.target_data_scaled)
        assert np.isfinite(scaled_target).all()
        # Slices with a zero-target are clamped to 0 by the guard.
        zero_geo_idx = int(np.argmax(target_scaler == 0))
        np.testing.assert_array_equal(scaled_target[:, zero_geo_idx], 0.0)

    @pytest.mark.parametrize("bad_value", [np.inf, -np.inf], ids=["+inf", "-inf"])
    @pytest.mark.parametrize("source", ["y", "X column", "X Dataset"])
    def test_infinite_target_raises(self, simple_mmm_data, bad_value, source):
        """An infinite target is rejected rather than fitted as zeros.

        The clamp in ``build_model`` turns an infinite target into 0, and
        ``+inf`` also makes the ``max`` scale infinite, which zeroes the
        whole target (#2973).
        """
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy()
        y.iloc[1] = bad_value
        mmm = self._build_basic_mmm()

        with pytest.raises(ValueError, match="1 infinite value"):
            if source == "y":
                mmm.build_model(X, y)
            elif source == "X column":
                mmm.build_model(X.assign(target=y.to_numpy()))
            else:
                channels = ["channel_1", "channel_2", "channel_3"]
                X_ds = xr.Dataset(
                    {
                        "media": (["date", "channel"], X[channels].to_numpy()),
                        "target": (["date"], y.to_numpy()),
                    },
                    coords={"date": pd.DatetimeIndex(X["date"]), "channel": channels},
                )
                mmm.build_model(X_ds)

    def test_nan_in_channel_is_handled_without_non_finite_scales(self, simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy()
        X.loc[X.index[0], "channel_1"] = np.nan
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        assert np.isfinite(np.asarray(mmm.scalers["_channel"].values)).all()
        assert np.isfinite(np.asarray(mmm.scalers["_target"].values)).all()

    @pytest.mark.parametrize("inf_value", [np.inf, -np.inf], ids=["+inf", "-inf"])
    def test_inf_in_channel_yields_finite_scaled_tensor(
        self, simple_mmm_data, inf_value
    ):
        """+/-inf in a channel input must be clamped to a finite scaled tensor.

        ``max(x)`` over a column containing ``inf`` is itself ``inf``, so the
        per-channel scaler is ``inf`` and the un-guarded ``x / inf`` would
        produce ``0`` for finite entries and ``NaN`` for the ``inf`` entry.
        The NaN/Inf guard in ``MMM.build_model`` clamps both, so the scaled
        tensor remains finite end-to-end (PR #2487 review item 8).
        """
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy()
        X.loc[X.index[0], "channel_1"] = inf_value
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        scaled = fast_eval(mmm.channel_data_scaled)
        assert np.isfinite(scaled).all()

    def test_mismatched_X_y_lengths_raises_clear_error(self, simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].to_numpy()[:-1]
        mmm = self._build_basic_mmm()

        with pytest.raises(ValueError, match=r"y length must match X"):
            mmm.build_model(X, y)

    def test_unnamed_y_series_builds_model(self, simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy().rename(None)
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        assert "_target" in mmm.xarray_dataset
        assert int(mmm.xarray_dataset.sizes["date"]) == X["date"].nunique()

    def test_y_series_with_target_column_name_builds_model(self, simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy().rename("target")
        mmm = self._build_basic_mmm()

        mmm.build_model(X, y)

        assert "_target" in mmm.xarray_dataset
        assert int(mmm.xarray_dataset.sizes["date"]) == X["date"].nunique()

    def test_y_series_with_mismatched_name_raises_clear_error(self, simple_mmm_data):
        X = simple_mmm_data["X"].copy()
        y = simple_mmm_data["y"].copy().rename("not_target")
        mmm = self._build_basic_mmm()

        with pytest.raises(
            ValueError, match=r"y has name 'not_target'.*target_column is 'target'"
        ):
            mmm.build_model(X, y)


def test_save_load_roundtrip_with_unnamed_y_series(
    simple_mmm_data, mock_pymc_sample, tmp_path
):
    """Unnamed ``y`` at fit time is normalized; save/load still round-trips fit_data.

    :meth:`MMM.create_fit_data` names the target by ``target_column`` in
    ``idata.fit_data``; :meth:`MMM.load` rebuilds from that group, so the
    original call-time series name does not need to match.
    """
    X = simple_mmm_data["X"].copy()
    y = simple_mmm_data["y"].copy().rename(None)

    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        target_column="target",
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
    )
    mmm.fit(X, y)

    file = str(tmp_path / "unnamed_y_roundtrip.nc")
    mmm.save(file)
    loaded = MMM.load(file)

    assert loaded.target_column == "target"
    assert "target" in loaded.idata.fit_data.data_vars
    assert loaded.model is not None
    assert int(loaded.idata.fit_data.sizes["date"]) == int(
        mmm.idata.fit_data.sizes["date"]
    )


def _labeled_y_with_shuffled_X(case):
    """MMM, ``X`` in a different row order than ``y``, and ``y`` on ``date``."""
    dates = pd.date_range("2024-01-01", periods=6, freq="W-MON")
    if case == "no_dims":
        date_column, dims = "date", ()
        X = pd.DataFrame({date_column: dates})
        y = xr.DataArray(np.arange(1.0, 7.0), coords={"date": dates}, dims="date")
        X = X.iloc[::-1]
    else:
        date_column, dims = "date_week", ("geo",)
        index = pd.MultiIndex.from_product([dates, ["A", "B"]])
        X = pd.DataFrame(
            {date_column: index.get_level_values(0), "geo": index.get_level_values(1)}
        )
        y = xr.DataArray(
            np.arange(12.0).reshape(6, 2),
            coords={"date": dates, "geo": ["A", "B"]},
            dims=("date", "geo"),
        )
        X = X.sort_values(["geo", date_column])
    X = X.reset_index(drop=True).assign(
        C1=np.linspace(1, 2, len(X)), C2=np.linspace(2, 3, len(X))
    )
    mmm = MMM(
        date_column=date_column,
        channel_columns=["C1", "C2"],
        target_column="y",
        dims=dims,
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    return mmm, X, y


@pytest.mark.parametrize(
    "case, to_y",
    [
        ("no_dims", lambda y: y),
        ("panel_date_week", lambda y: y),
        ("panel_date_week", lambda y: y.to_series()),
        ("panel_date_week", lambda y: y.rename("y").to_series().to_frame()),
    ],
    ids=[
        "no_dims",
        "panel_date_week",
        "panel_date_week_multiindex_series",
        "panel_date_week_multiindex_frame",
    ],
)
def test_create_fit_data_joins_labeled_y_by_date(case, to_y):
    """A ``y`` with ``date`` labels is stored by label, as ``build_model`` uses it."""
    mmm, X, y = _labeled_y_with_shuffled_X(case)

    fit_data = mmm.create_fit_data(X, to_y(y))

    stored = fit_data["y"].rename({mmm.date_column: "date"})
    xr.testing.assert_equal(stored, y.rename("y").transpose(*stored.dims))


@pytest.mark.parametrize("case", ["no_dims", "panel_date_week"])
def test_load_restores_labeled_y_with_shuffled_X(case, mock_pymc_sample, tmp_path):
    """``MMM.load`` rebuilds the model on ``y``, not on ``y`` in the row order of X."""
    mmm, X, y = _labeled_y_with_shuffled_X(case)
    mmm.fit(X, y)
    file = str(tmp_path / "model.nc")
    mmm.save(file)

    loaded = MMM.load(file)

    np.testing.assert_array_equal(loaded.xarray_dataset["_target"].values, y.values)


def test_create_fit_data_raises_when_labeled_y_misses_a_date_of_X():
    mmm, X, y = _labeled_y_with_shuffled_X("no_dims")

    with pytest.raises(ValueError, match="no label in y"):
        mmm.create_fit_data(X, y.isel(date=slice(1, None)))


@pytest.mark.parametrize(
    "mismatch", ["tz_aware_X_dates", "int_geo_in_y", "str_dates_in_y"]
)
def test_create_fit_data_names_the_join_when_label_types_differ(mismatch):
    """Labels of different types in X and y raise a message about the join."""
    case = "panel_date_week" if mismatch == "int_geo_in_y" else "no_dims"
    mmm, X, y = _labeled_y_with_shuffled_X(case)
    if mismatch == "tz_aware_X_dates":
        X["date"] = X["date"].dt.tz_localize("UTC")
    elif mismatch == "int_geo_in_y":
        y = y.assign_coords(geo=[0, 1])
    else:
        y = y.assign_coords(date=y["date"].dt.strftime("%Y-%m-%d").values)

    with pytest.raises(ValueError, match=r"Cannot join y to X on \["):
        mmm.create_fit_data(X, y)


@pytest.mark.parametrize(
    "case, make_bad_y, match",
    [
        ("no_dims", lambda y: y.isel(date=slice(1, None)), "no label in y"),
        (
            "panel_date_week",
            lambda y: y.expand_dims(extra=["e1", "e2"]),
            "Provided dims",
        ),
    ],
    ids=["create_fit_data_raises", "build_model_raises"],
)
def test_fit_after_failed_fit_builds_the_model_from_the_new_y(
    case, make_bad_y, match, mock_pymc_sample
):
    """A fit that fails does not leave its model behind for the next fit."""
    mmm, X, y = _labeled_y_with_shuffled_X(case)
    with pytest.raises(ValueError, match=match):
        mmm.fit(X, make_bad_y(y))

    mmm.fit(X, y)

    assert [rv.name for rv in mmm.model.observed_RVs] == ["y"]
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, y.values)
    np.testing.assert_array_equal(mmm.idata.fit_data["y"].values, y.values)


def test_create_fit_data_raises_when_labeled_y_lacks_a_dim_of_X():
    mmm, X, y = _labeled_y_with_shuffled_X("panel_date_week")

    with pytest.raises(ValueError, match="Cannot align y with X"):
        mmm.create_fit_data(X, y.isel(geo=0, drop=True))


def test_create_fit_data_raises_when_labeled_y_has_a_dim_X_lacks():
    mmm, X, y = _labeled_y_with_shuffled_X("panel_date_week")

    with pytest.raises(ValueError, match="Cannot align y with X"):
        mmm.create_fit_data(X, y.expand_dims(extra=["e1", "e2"]))


@pytest.mark.parametrize(
    "to_y",
    [lambda y: y.rename(date="date_week"), lambda y: y.drop_vars(["date", "geo"])],
    ids=["labels_on_date_column", "unlabeled"],
)
def test_create_fit_data_raises_when_y_has_several_dims_and_no_date_labels(to_y):
    """``build_model`` cannot pair such a ``y`` with the rows of ``X`` either."""
    mmm, X, y = _labeled_y_with_shuffled_X("panel_date_week")

    with pytest.raises(ValueError, match="no 'date' labels"):
        mmm.create_fit_data(X, to_y(y))


@pytest.mark.parametrize("categorical_geo", [False, True], ids=["str", "categorical"])
def test_create_fit_data_gives_unlabeled_dim_of_y_the_labels_of_X(categorical_geo):
    """A dim of y without labels takes the labels of X in ``build_model``'s order."""
    mmm, X, y = _labeled_y_with_shuffled_X("panel_date_week")
    if categorical_geo:
        # The category order differs from the sorted order of the labels.
        X["geo"] = pd.Categorical(X["geo"], categories=["B", "A"])
    y = y.drop_vars("geo")
    mmm.build_model(X, y)

    fit_data = mmm.create_fit_data(X, y)

    built = mmm.xarray_dataset["_target"].transpose("date", "geo")
    stored = fit_data["y"].rename({mmm.date_column: "date"}).transpose("date", "geo")
    np.testing.assert_array_equal(stored.values, built.values)
    np.testing.assert_array_equal(stored["geo"].values, built["geo"].values)


def test_create_fit_data_joins_labeled_y_on_string_dates():
    """String dates in X match the datetime labels of y, as in ``build_model``."""
    mmm, X, y = _labeled_y_with_shuffled_X("no_dims")
    X["date"] = X["date"].dt.strftime("%Y-%m-%d")

    fit_data = mmm.create_fit_data(X, y)

    np.testing.assert_array_equal(fit_data["y"].values, y.values)


@pytest.mark.parametrize("path_factory", [str, Path], ids=["str", "path"])
def test_save_load_zarr_roundtrip(fit_mmm: MMM, tmp_path, path_factory):
    """Roundtrip via MMM.save() / MMM.load() using a .zarr store.

    TODO: Remove this coverage once we require ``arviz>=1.0``.

    arviz.InferenceData.to_zarr() / from_zarr() only support zarr<3.
    Passing a path ending in .zarr dispatches to the xarray-native Zarr
    backend, which works with zarr>=3, bypassing the ArviZ version guard.
    """
    store = tmp_path / "model.zarr"
    path_arg = path_factory(store)

    fit_mmm.save(path_arg)
    loaded = MMM.load(path_arg)

    assert isinstance(loaded, MMM)
    assert loaded == fit_mmm


def test_save_load_equality(fit_mmm: MMM, tmp_path):
    """Test that save/load produces an equivalent MMM instance.

    Tests the __eq__ method which validates ALL configuration aspects:
    - Core configuration (date, channels, target, dims, scaling)
    - Transformations (adstock, saturation, adstock_first)
    - Time-varying effects (HSGPs if present)
    - Additive effects (mu_effects)
    - Causal graph configuration
    - Model and sampler configuration
    """
    file = tmp_path / "test_equality.nc"
    original_mmm = fit_mmm

    # Save the model
    original_mmm.save(file)

    # Load the model
    loaded_mmm = MMM.load(file)

    # Test that loaded model equals original (using __eq__)
    assert loaded_mmm == original_mmm, (
        "Loaded MMM should be equal to original. "
        "Check __eq__ method for which properties don't match."
    )

    # Also verify key properties individually
    assert loaded_mmm.id == original_mmm.id
    assert loaded_mmm.date_column == original_mmm.date_column
    assert loaded_mmm.channel_columns == original_mmm.channel_columns
    assert loaded_mmm.target_column == original_mmm.target_column
    assert loaded_mmm.dims == original_mmm.dims
    assert loaded_mmm.adstock_first == original_mmm.adstock_first
    assert loaded_mmm.yearly_seasonality == original_mmm.yearly_seasonality
    assert loaded_mmm.sampler_config == original_mmm.sampler_config

    # Clean up


def test_save_original_scale_vars_stored_in_attrs(fit_mmm: MMM, tmp_path):
    """save() persists original_scale_vars in idata.attrs."""
    fit_mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    file = str(tmp_path / "test.nc")
    fit_mmm.save(file)

    loaded = MMM.load(file)
    assert "original_scale_vars" in loaded.idata.attrs
    import json

    stored = json.loads(loaded.idata.attrs["original_scale_vars"])
    assert "channel_contribution" in stored


def test_save_load_restores_original_scale_deterministic(
    mmm: MMM, df, target_column, mock_pymc_sample, tmp_path
):
    """save/load round-trip preserves *_original_scale Deterministics in named_vars.

    add_original_scale_contribution_variable is called before fit() so the variable
    is captured in idata.posterior; save() persists the base names in idata.attrs;
    load() re-adds the Deterministic to the rebuilt model graph.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    mmm.build_model(X, y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])
    mmm.fit(X, y)

    assert "channel_contribution_original_scale" in mmm.idata.posterior

    file = str(tmp_path / "test.nc")
    mmm.save(file)

    loaded = MMM.load(file)
    assert "channel_contribution_original_scale" in loaded.model.named_vars


def test_save_load_restores_lift_test_likelihood_and_diagnostic(
    mmm: MMM, df, target_column, mock_pymc_sample, monkeypatch, tmp_path
):
    from pymc_extras.prior import Prior

    df = df.assign(country=df["country"].map({"A": "001", "B": "002"}))
    X = df.drop(columns=[target_column])
    y = df[target_column]
    mmm.build_model(X, y)
    calibration = pd.DataFrame(
        {
            "country": ["001"],
            "channel": ["C1"],
            "x": [1.0],
            "delta_x": [1.0],
            "delta_y": [-0.2],
            "sigma": [0.5],
            "experiment_date": pd.to_datetime(["2025-01-07"]).tz_localize(
                "Europe/London"
            ),
            "test_month": pd.period_range("2025-01", periods=1, freq="M"),
        }
    )
    mmm.add_lift_test_measurements(
        calibration,
        likelihood=Prior("StudentT", nu=4),
        name="geo_lift",
    )
    # Rebuilding creates a fresh graph and must forget calibration metadata
    # from the previous graph before the same calibration is attached again.
    mmm.build_model(X, y)
    mmm.add_lift_test_measurements(
        calibration,
        likelihood=Prior("StudentT", nu=4),
        name="geo_lift",
    )
    mmm.fit(X, y)

    # Adding calibration after a fit updates the graph, while the existing
    # posterior remains unchanged until the model is fit again.
    mmm.add_lift_test_measurements(calibration, name="late_lift")
    assert "lift_test_calibrations" in mmm.idata.attrs
    assert len(json.loads(mmm.idata.attrs["lift_test_calibrations"])) == 1
    mmm.fit(X, y)

    assert "lift_test_calibrations" in mmm.idata.attrs
    assert "geo_lift_model_estimated_lift" in mmm.idata.posterior
    assert "geo_lift_model_estimated_lift_original_scale" in mmm.idata.posterior
    path = str(tmp_path / "lift-calibrated.nc")
    mmm.save(path)

    loaded = MMM.load(path)
    assert "geo_lift" in loaded.model
    assert "geo_lift_model_estimated_lift" in loaded.model.named_vars
    assert len(loaded._lift_test_calibrations) == 2
    restored_calibration = loaded._lift_test_calibrations[0]
    restored_df = pd.read_json(
        io.StringIO(restored_calibration["data"]), orient="split", dtype=False
    )
    assert restored_df["country"].tolist() == ["001"]
    assert restored_df["country"].dtype == calibration["country"].dtype
    assert "experiment_date" not in restored_df
    assert "test_month" not in restored_df
    assert restored_df["delta_y"].tolist() == [-0.2]
    assert restored_calibration["format_version"] == 1
    assert restored_calibration["likelihood"]["dist"] == "StudentT"
    assert restored_calibration["likelihood"]["kwargs"]["nu"] == 4
    assert restored_calibration["name"] == "geo_lift"

    stale_version_idata = copy.deepcopy(mmm.idata)
    stale_version_idata.attrs["version"] = "0.0.1"
    with pytest.raises(DifferentModelError, match="does not match the model version"):
        MMM.load_from_idata(stale_version_idata, check=True)
    assert stale_version_idata.attrs["version"] == "0.0.1"

    naive_date_idata = copy.deepcopy(mmm.idata)
    naive_date_calibrations = json.loads(
        naive_date_idata.attrs["lift_test_calibrations"]
    )
    naive_date_df = calibration.drop(columns="test_month").assign(
        collection_date=pd.to_datetime(["2025-01-07"])
    )
    naive_date_calibrations[0]["data"] = naive_date_df.to_json(
        orient="split", date_format="iso"
    )
    naive_date_calibrations[0]["dtypes"]["collection_date"] = str(
        naive_date_df["collection_date"].dtype
    )
    naive_date_idata.attrs["lift_test_calibrations"] = json.dumps(
        naive_date_calibrations
    )
    restored_frames = []

    def capture_lift_tests(self, df_lift_test, **kwargs):
        restored_frames.append(df_lift_test)

    with monkeypatch.context() as context:
        context.setattr(MMM, "add_lift_test_measurements", capture_lift_tests)
        MMM.load_from_idata(naive_date_idata, check=False)
    assert (
        restored_frames[0]["collection_date"].dtype
        == naive_date_df["collection_date"].dtype
    )

    mismatched_id_idata = copy.deepcopy(mmm.idata)
    mismatched_id_idata.attrs["id"] = "different-model-id"
    with pytest.raises(DifferentModelError, match="model id in the DataTree"):
        MMM.load_from_idata(mismatched_id_idata, check=True)
    assert mismatched_id_idata.attrs["id"] == "different-model-id"


def test_mmm_explicit_gamma_lift_likelihood(mmm: MMM, df, target_column):
    """Gamma likelihood validation accepts a full MMM's extra value variables."""
    from pymc_extras.prior import Prior

    df = df.assign(country=df["country"].map({"A": "001", "B": "002"}))
    X = df.drop(columns=[target_column])
    y = df[target_column]
    mmm.build_model(X, y)
    calibration = pd.DataFrame(
        {
            "country": ["001"],
            "channel": ["C1"],
            "x": [1.0],
            "delta_x": [1.0],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )

    mmm.add_lift_test_measurements(calibration, likelihood=Prior("Gamma"))

    assert np.isfinite(mmm.model.compile_logp()(mmm.model.initial_point()))


def test_build_from_idata_fallback_infers_original_scale_from_posterior(
    mmm: MMM, df, target_column, mock_pymc_sample, tmp_path
):
    """Fallback path restores *_original_scale Deterministics from idata.posterior.

    Simulates loading a model artifact saved *before* the fix, i.e. idata has
    channel_contribution_original_scale in posterior but no original_scale_vars
    attr.  build_from_idata() must infer the variable from posterior and still
    re-add the Deterministic to the model graph.
    """

    X = df.drop(columns=[target_column])
    y = df[target_column]

    mmm.build_model(X, y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])
    mmm.fit(X, y)

    assert "channel_contribution_original_scale" in mmm.idata.posterior

    file = str(tmp_path / "test.nc")
    mmm.save(file)

    # Simulate a pre-fix artifact by stripping the attr before loading.
    loaded_idata = xr.open_datatree(file)
    assert "original_scale_vars" in loaded_idata.attrs
    del loaded_idata.attrs["original_scale_vars"]
    assert "original_scale_vars" not in loaded_idata.attrs

    stripped_file = str(tmp_path / "test_stripped.nc")
    loaded_idata.to_netcdf(stripped_file)

    loaded = MMM.load(stripped_file)
    assert "channel_contribution_original_scale" in loaded.model.named_vars


def test_save_load_equality_with_all_effects(mock_pymc_sample, tmp_path):
    """Test save/load roundtrip with all MuEffects and HSGP time-varying effects.

    This test ensures that an MMM with:
    - Multiple MuEffects (FourierEffect, LinearTrendEffect)
    - Time-varying intercept (HSGP)
    - Time-varying media (HSGP)

    ...can be saved and loaded while maintaining complete equality via __eq__.
    """
    from pymc_marketing.mmm.additive_effect import FourierEffect, LinearTrendEffect
    from pymc_marketing.mmm.fourier import YearlyFourier
    from pymc_marketing.mmm.linear_trend import LinearTrend

    # Create test data
    date_range = pd.date_range("2023-01-01", periods=100, freq="W")
    np.random.seed(42)

    df = pd.DataFrame(
        {
            "date": date_range,
            "channel_1": np.random.randint(100, 500, size=len(date_range)),
            "channel_2": np.random.randint(100, 500, size=len(date_range)),
            "target": np.random.randint(500, 1500, size=len(date_range)),
        }
    )

    # Create MMM with time-varying effects
    mmm = (
        MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            target_column="target",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            time_varying_media=True,
        )
        .add_mu_effect(
            FourierEffect(
                fourier=YearlyFourier(n_order=3, prefix="yearly"),
            ),
        )
        .add_mu_effect(
            LinearTrendEffect(
                trend=LinearTrend(n_changepoints=5),
                prefix="trend",
            )
        )
    )

    # Fit the model
    X = df[["date", "channel_1", "channel_2"]]
    y = df["target"]
    mmm.fit(X, y)

    # Save the model
    file = tmp_path / "test_all_effects_equality.nc"
    mmm.save(file)

    # Load the model
    loaded_mmm = MMM.load(file)

    # Test that loaded model equals original (using __eq__)
    assert loaded_mmm == mmm, (
        "Loaded MMM with all effects should equal original. "
        "Check __eq__ method for which properties don't match."
    )

    # Verify specific properties
    assert loaded_mmm.id == mmm.id
    assert len(loaded_mmm.mu_effects) == len(mmm.mu_effects) == 2
    assert isinstance(loaded_mmm.mu_effects[0], FourierEffect)
    assert isinstance(loaded_mmm.mu_effects[1], LinearTrendEffect)

    # Verify HSGP serialization - skip for now as it's a separate issue
    # TODO: Fix HSGP serialization separately
    # assert loaded_mmm.time_varying_intercept is not None
    # assert loaded_mmm.time_varying_media is not None
    # if hasattr(loaded_mmm.time_varying_intercept, "to_dict"):
    #     assert (
    #         loaded_mmm.time_varying_intercept.to_dict()
    #         == mmm.time_varying_intercept.to_dict()
    #     )
    # if hasattr(loaded_mmm.time_varying_media, "to_dict"):
    #     assert (
    #         loaded_mmm.time_varying_media.to_dict()
    #         == mmm.time_varying_media.to_dict()
    #     )

    # Clean up


def _make_minimal_mmm_idata():
    """Build a minimal InferenceData with valid v1 MMM attrs for testing."""
    import json

    from pymc_marketing.serialization import serialization

    posterior = xr.Dataset({"x": xr.DataArray(np.random.randn(4, 100))})
    idata = xr.DataTree.from_dict({"/posterior": posterior})

    adstock = GeometricAdstock(l_max=4)
    saturation = LogisticSaturation()

    idata.attrs["id"] = "test123"
    idata.attrs["model_type"] = "MMM"
    idata.attrs["version"] = "0.0.1"
    idata.attrs["sampler_config"] = json.dumps({})
    idata.attrs["model_config"] = json.dumps({})
    idata.attrs["__serialization_version__"] = "1"
    idata.attrs["date_column"] = "date"
    idata.attrs["target_column"] = "target"
    idata.attrs["channel_columns"] = json.dumps(["x1"])
    idata.attrs["control_columns"] = json.dumps([])
    idata.attrs["adstock"] = json.dumps(serialization.serialize(adstock))
    idata.attrs["saturation"] = json.dumps(serialization.serialize(saturation))
    idata.attrs["adstock_first"] = json.dumps(True)
    idata.attrs["yearly_seasonality"] = json.dumps(None)
    idata.attrs["time_varying_intercept"] = json.dumps(False)
    idata.attrs["time_varying_media"] = json.dumps(False)
    idata.attrs["scaling"] = json.dumps(None)
    idata.attrs["dims"] = json.dumps([])
    idata.attrs["dag"] = json.dumps(None)
    idata.attrs["treatment_nodes"] = json.dumps(None)
    idata.attrs["outcome_node"] = json.dumps(None)
    idata.attrs["mu_effects"] = json.dumps([])
    idata.attrs["cost_per_unit"] = json.dumps(None)
    return idata


class TestRegistryDeserialization:
    """Verify the load side uses serialization.deserialize() for components."""

    def test_deserialization_error_raises_not_warns(self):
        """MuEffect deserialization failures should raise, not silently warn."""
        import json

        from pymc_marketing.serialization import SerializationError

        idata = _make_minimal_mmm_idata()
        idata.attrs["mu_effects"] = json.dumps(
            [{"__type__": "nonexistent.module.FakeEffect", "value": 1}]
        )

        date_range = pd.date_range("2023-01-01", periods=14, freq="W")
        X_df = pd.DataFrame(
            {
                "date": date_range,
                "x1": np.random.uniform(100, 500, size=len(date_range)),
                "target": np.random.randint(500, 1500, size=len(date_range)),
            }
        )
        fit_data = xr.Dataset.from_dataframe(X_df)
        idata["/fit_data"] = fit_data

        mmm = MMM(
            date_column="date",
            channel_columns=["x1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )

        with pytest.raises((SerializationError, KeyError)):
            mmm.build_from_idata(idata)


class _CustomEffectWithSuppData(MuEffect):
    """MuEffect with supplementary data for testing the generic idata_groups path."""

    df: pd.DataFrame = pd.DataFrame()
    prefix: str = "custom_supp"

    model_config = {"arbitrary_types_allowed": True}

    def create_data(self, mmm):
        pass

    def create_effect(self, mmm):
        # Full date length, not `pt.zeros(1)`: a contribution carrying the
        # `date` dim has to match the model's date coord. A length-1 stand-in
        # only survived while nothing forced `mu` to be evaluated.
        return as_xtensor(pt.zeros(len(mmm.model.coords["date"])), dims=["date"])

    def set_data(self, mmm, model, X):
        pass

    def to_dict(self):
        return {
            "prefix": self.prefix,
            "df_group": f"supplementary_data_{self.prefix}",
        }

    def idata_groups(self):
        return {
            f"supplementary_data_{self.prefix}": xr.Dataset.from_dataframe(
                self.df.reset_index(drop=True)
            ),
        }


def _deserialize_custom_supp_effect(data, context):
    ds = context.idata[data["df_group"]]
    if hasattr(ds, "dataset"):
        ds = ds.dataset
    df = ds.to_dataframe().reset_index(drop=True)
    return _CustomEffectWithSuppData(prefix=data["prefix"], df=df)


class TestSerializationIntegration:
    """End-to-end save/load tests using the new TypeRegistry-based system."""

    @pytest.fixture
    def minimal_fit_data(self):
        """Minimal single-channel X/y for inline fit tests."""
        date_range = pd.date_range("2023-01-01", periods=14, freq="W")
        np.random.seed(42)
        X = pd.DataFrame(
            {
                "date": date_range,
                "ch1": np.random.uniform(100, 500, size=len(date_range)),
            }
        )
        y = pd.Series(np.random.randint(500, 1500, size=len(date_range)), name="target")
        return X, y

    def _base_mmm(self, **kwargs):
        return MMM(
            date_column="date",
            channel_columns=["ch1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            **kwargs,
        )

    def test_full_roundtrip_basic(
        self, simple_fitted_mmm, minimal_fit_data, tmp_path, mock_pymc_sample
    ):
        """Basic and non-default adstock/saturation roundtrips preserve types, config, and version tag."""
        from pymc_marketing.mmm.components.adstock import DelayedAdstock
        from pymc_marketing.mmm.components.saturation import TanhSaturation

        fname = tmp_path / "model.nc"
        simple_fitted_mmm.save(str(fname))
        loaded = type(simple_fitted_mmm).load(str(fname))

        assert type(loaded.adstock) is type(simple_fitted_mmm.adstock)
        assert type(loaded.saturation) is type(simple_fitted_mmm.saturation)
        assert loaded.channel_columns == simple_fitted_mmm.channel_columns
        assert loaded.date_column == simple_fitted_mmm.date_column
        assert loaded.target_column == simple_fitted_mmm.target_column
        assert loaded.adstock_first == simple_fitted_mmm.adstock_first

        loaded_idata = xr.open_datatree(fname)
        assert "__serialization_version__" in loaded_idata.attrs
        assert loaded_idata.attrs["__serialization_version__"] == "1"

        # non-default adstock/saturation types preserve the concrete class
        X, y = minimal_fit_data
        mmm2 = MMM(
            date_column="date",
            channel_columns=["ch1"],
            target_column="target",
            adstock=DelayedAdstock(l_max=3),
            saturation=TanhSaturation(),
        )
        mmm2.fit(X, y)
        fname2 = tmp_path / "delayed_model.nc"
        mmm2.save(str(fname2))
        loaded2 = MMM.load(str(fname2))
        assert isinstance(loaded2.adstock, DelayedAdstock)
        assert loaded2.adstock.l_max == 3
        assert isinstance(loaded2.saturation, TanhSaturation)

    @pytest.mark.parametrize(
        "beta_prior",
        [
            Prior("Normal", mu=0, sigma=1, dims="channel", transform="abs"),
            Prior(
                "HalfNormal",
                sigma=Prior("Normal", transform="exp"),
                dims="channel",
            ),
            Prior(
                "Normal",
                mu=0,
                sigma=Prior("HalfNormal"),
                dims="channel",
                centered=False,
                transform="abs",
            ),
        ],
        ids=["transform", "nested-transform", "non-centered-transform"],
    )
    def test_roundtrip_preserves_prior_transform(
        self, minimal_fit_data, tmp_path, mock_pymc_sample, beta_prior
    ):
        """Regression test for #3225: a transformed prior survives save/load."""
        X, y = minimal_fit_data
        mmm = self._base_mmm(model_config={"saturation_beta": beta_prior})
        mmm.fit(X, y)

        fname = tmp_path / "model.nc"
        mmm.save(str(fname))
        loaded = MMM.load(str(fname))

        assert loaded == mmm
        assert sorted(rv.name for rv in loaded.model.free_RVs) == sorted(
            rv.name for rv in mmm.model.free_RVs
        )

    def test_roundtrip_with_tvp(self, minimal_fit_data, tmp_path, mock_pymc_sample):
        """Save/load with time-varying parameters (HSGP) preserves HSGP config."""
        X, y = minimal_fit_data
        hsgp = SoftPlusHSGP.parameterize_from_data(
            X=np.arange(X.shape[0]), dims=("date",)
        )
        mmm = self._base_mmm(time_varying_intercept=hsgp)
        mmm.fit(X, y)

        fname = tmp_path / "tvp_model.nc"
        mmm.save(str(fname))
        loaded = MMM.load(str(fname))

        assert isinstance(loaded.time_varying_intercept, SoftPlusHSGP)
        assert loaded.time_varying_intercept.to_dict() == hsgp.to_dict()

    def test_roundtrip_with_mu_effects(
        self, minimal_fit_data, tmp_path, mock_pymc_sample
    ):
        """FourierEffect, EventAdditiveEffect, and a custom MuEffect all survive a single roundtrip."""
        from pymc_extras.prior import Prior

        from pymc_marketing.mmm.additive_effect import FourierEffect, MuEffect
        from pymc_marketing.mmm.events import EventEffect, GaussianBasis
        from pymc_marketing.mmm.fourier import YearlyFourier
        from pymc_marketing.serialization import serialization

        @serialization.register
        class _TestCustomEffect(MuEffect):
            my_param: float = 1.0
            prefix: str = "custom"
            date_dim_name: str = "date"

            def create_data(self, mmm):
                pass

            def create_effect(self, mmm):
                import pytensor.tensor as pt
                from pytensor.xtensor.type import as_xtensor

                n_obs = mmm.model.dim_lengths["date"]
                return as_xtensor(pt.zeros(n_obs), dims=["date"])

            def set_data(self, mmm, model, X):
                pass

        df_events = pd.DataFrame(
            {
                "start_date": pd.to_datetime(["2023-02-01", "2023-03-01"]),
                "end_date": pd.to_datetime(["2023-02-08", "2023-03-08"]),
                "name": ["promo_a", "promo_b"],
            }
        )

        X, y = minimal_fit_data
        mmm = (
            self._base_mmm()
            .add_mu_effect(
                FourierEffect(fourier=YearlyFourier(n_order=3, prefix="yearly"))
            )
            .add_events(
                df_events,
                prefix="promos",
                effect=EventEffect(
                    basis=GaussianBasis(),
                    effect_size=Prior("Normal"),
                    dims=("promos",),
                ),
            )
            .add_mu_effect(_TestCustomEffect(my_param=42.0))
        )
        mmm.fit(X, y)

        fname = tmp_path / "mu_effects_model.nc"
        mmm.save(str(fname))

        raw_idata = xr.open_datatree(fname)
        assert hasattr(raw_idata, "supplementary_data_promos")

        loaded = MMM.load(str(fname))
        assert len(loaded.mu_effects) == 3

        fourier_effect = loaded.mu_effects[0]
        assert isinstance(fourier_effect, FourierEffect)
        assert isinstance(fourier_effect.fourier, YearlyFourier)
        assert fourier_effect.fourier.n_order == 3

        event_effect = loaded.mu_effects[1]
        assert isinstance(event_effect, EventAdditiveEffect)
        assert list(event_effect.df_events["name"]) == ["promo_a", "promo_b"]
        assert event_effect.prefix == "promos"
        assert "start_date" in event_effect.df_events.columns
        assert "end_date" in event_effect.df_events.columns

        custom_effect = loaded.mu_effects[2]
        assert isinstance(custom_effect, _TestCustomEffect)
        assert custom_effect.my_param == 42.0

    @pytest.fixture
    def _custom_supp_effect_registered(self):
        """Register custom deserializer for _CustomEffectWithSuppData, then clean up."""
        type_key = (
            f"{_CustomEffectWithSuppData.__module__}."
            f"{_CustomEffectWithSuppData.__qualname__}"
        )
        serialization.register(
            type_key,
            _CustomEffectWithSuppData,
            deserializer=_deserialize_custom_supp_effect,
        )
        yield
        serialization._registry.pop(type_key, None)

    def test_roundtrip_with_custom_effect_and_supplementary_data(
        self,
        minimal_fit_data,
        tmp_path,
        mock_pymc_sample,
        _custom_supp_effect_registered,
    ):
        """A custom MuEffect with idata_groups() survives save/load round-trip."""
        df = pd.DataFrame({"key": [1, 2, 3]})
        X, y = minimal_fit_data
        mmm = self._base_mmm().add_mu_effect(
            _CustomEffectWithSuppData(df=df, prefix="custom_supp")
        )
        mmm.fit(X, y)

        fname = tmp_path / "custom_supp_data.nc"
        mmm.save(fname)

        raw_idata = xr.open_datatree(fname)
        assert hasattr(raw_idata, "supplementary_data_custom_supp")

        loaded = MMM.load(str(fname))
        effect = loaded.mu_effects[0]
        assert isinstance(effect, _CustomEffectWithSuppData)
        assert list(effect.df["key"]) == [1, 2, 3]


def test_single_channel():
    # Regression test for https://github.com/pymc-labs/pymc-marketing/issues/1630
    target_column = "y"
    mmm = MMM(
        date_column="date_week",
        channel_columns=["x1"],
        target_column=target_column,
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
        control_columns=[
            "event_1",
            "event_2",
            "t",
        ],
    )
    rng = np.random.default_rng(319)
    X = pd.DataFrame(
        {
            "date_week": range(7),
            "x1": rng.uniform(size=7),
            "event1": rng.binomial(n=1, p=0.5, size=7),
            "event2": rng.binomial(n=1, p=0.5, size=7),
            "t": rng.uniform(size=7),
        }
    )
    y = pd.Series(rng.uniform(size=7), index=X.index, name="y")
    mmm.build_model(X, y)
    assert mmm.model["channel_contribution"].dims == ("date", "channel")
    assert mmm.model["channel_contribution"].eval().shape == (7, 1)


@pytest.fixture
def single_dim_data():
    """
    Generate a simple single-dimension (no extra dims) synthetic dataset.

    - date: 2023-01-01 to 2023-01-14 (14 days)
    - 2 channels: 'channel_1', 'channel_2'
    - target = sum of channels + random noise
    """
    date_range = pd.date_range("2023-01-01", periods=14)
    np.random.seed(42)

    # Generate random channel data
    channel_1 = np.random.randint(100, 500, size=len(date_range))
    channel_2 = np.random.randint(100, 500, size=len(date_range))
    channel_3 = np.nan

    df = pd.DataFrame(
        {
            "date": date_range,
            "channel_1": channel_1,
            "channel_2": channel_2,
            "channel_3": channel_3,
        }
    )
    # Target is sum of channels with noise
    df["target"] = (
        df["channel_1"]
        + df["channel_2"]
        + np.random.randint(100, 300, size=len(date_range))
    )
    X = df[["date", "channel_1", "channel_2", "channel_3"]].copy()

    return X, df["target"].copy()


@pytest.fixture
def multi_dim_data():
    """
    Generate a multi-dimensional dataset (e.g., includes 'country' dimension).

    - date: 2023-01-01 to 2023-01-07 (7 days)
    - countries: ["Venezuela", "Colombia", "Chile"]
    - 2 channels: 'channel_1', 'channel_2'
    - target = sum of channels + random noise
    """
    date_range = pd.date_range("2023-01-01", periods=7)
    countries = ["Venezuela", "Colombia", "Chile"]
    np.random.seed(123)

    records = []
    for country in countries:
        for date in date_range:
            channel_1 = np.random.randint(100, 500)
            channel_2 = np.random.randint(100, 500)
            channel_3 = np.nan
            target = channel_1 + channel_2 + np.random.randint(50, 150)
            records.append((date, country, channel_1, channel_2, channel_3, target))

    df = pd.DataFrame(
        records,
        columns=["date", "country", "channel_1", "channel_2", "channel_3", "target"],
    )

    X = df[["date", "country", "channel_1", "channel_2", "channel_3"]].copy()

    return X, df["target"].copy()


@pytest.mark.parametrize(
    "fixture_name, dims",
    [
        pytest.param("single_dim_data", (), id="Marginal model"),
        pytest.param("multi_dim_data", ("country",), id="Country model"),
    ],
)
@pytest.mark.parametrize(
    "time_varying_intercept, time_varying_media, yearly_seasonality",
    [
        pytest.param(False, False, None, id="no tvps or fourier"),
        pytest.param(False, False, 4, id="no tvps with fourier"),
        pytest.param(True, False, None, id="tvp intercept only, no fourier"),
        pytest.param(False, True, 4, id="tvp media only with fourier"),
        pytest.param(True, True, 4, id="tvps and fourier"),
    ],
)
def test_fit(
    request,
    fixture_name,
    time_varying_intercept,
    time_varying_media,
    yearly_seasonality,
    dims,
    mock_pymc_sample,
):
    """Test that building the model works with different configurations (single-dim)."""
    X, y = request.getfixturevalue(fixture_name)

    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=dims,
        adstock=adstock,
        saturation=saturation,
        yearly_seasonality=yearly_seasonality,
        time_varying_intercept=time_varying_intercept,
        time_varying_media=time_varying_media,
    )

    seed = sum(map(ord, "Fitting the MMMM"))
    random_seed = np.random.default_rng(seed)

    idata = mmm.fit(X, y, random_seed=random_seed)

    def normalization(data):
        return data.div(data.max())

    def unstack(data, name):
        if not name:
            return data

        return data.unstack(name)

    actual = mmm.target_data_scaled.eval()
    expected = (
        mmm.xarray_dataset._target.to_series()
        .pipe(normalization)
        .pipe(unstack, name=None if not dims else dims[0])
        .values
    )

    np.testing.assert_allclose(actual, expected)

    # Assertions
    assert hasattr(mmm, "model"), "Model attribute should be set after build_model."
    assert isinstance(mmm.model, pm.Model), "mmm.model should be a PyMC Model instance."
    for dim in dims:
        assert dim in mmm.model.coords, (
            f"Extra dimension '{dim}' should be in model coords."
        )

    # Basic checks to confirm presence of key variables
    var_names = mmm.model.named_vars.keys()
    assert "channel_data" in var_names
    assert "target_data" in var_names
    if time_varying_intercept:
        assert "intercept_latent_process" in var_names
    if time_varying_media:
        assert "media_temporal_latent_multiplier" in var_names
    if yearly_seasonality is not None:
        assert "fourier_contribution" in var_names

    assert isinstance(idata, xr.DataTree), "fit should return a DataTree object."
    assert hasattr(mmm, "idata"), (
        "MMM instance should store the inference data as 'idata'."
    )

    # Check presence of posterior group
    assert hasattr(mmm.idata, "posterior"), (
        "InferenceData should have a posterior group."
    )

    for dim in dims:
        assert dim in mmm.idata.posterior.dims, (
            f"Extra dimension '{dim}' should be in posterior dims."
        )

    # Check presence of fit_data group
    assert hasattr(mmm.idata, "fit_data"), "InferenceData should have a fit_data group."

    np.testing.assert_equal(
        mmm.idata.fit_data.coords["date"].values, mmm.model.coords["date"]
    )
    if mmm.dims:
        for dim in mmm.dims:
            np.testing.assert_equal(
                mmm.idata.fit_data.coords[dim].values, mmm.model.coords[dim]
            )


def test_sample_posterior_predictive_new_data(single_dim_data, mock_pymc_sample):
    """
    Test that sampling from the posterior predictive with new/unseen data
    properly creates a 'posterior_predictive' group in the InferenceData.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    X_new = X.iloc[-5:]

    y_train = y.iloc[:-5]
    _ = y.iloc[-5:]

    # Build a small model
    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=adstock,
        saturation=saturation,
    )

    # Fit with a fixed seed for reproducibility
    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=42)

    mmm.sample_posterior_predictive(X_train, extend_idata=True, random_seed=42)

    def no_null_values(ds):
        return ds.y.isnull().mean()

    np.testing.assert_allclose(no_null_values(mmm.idata.posterior_predictive), 0)

    # Sample posterior predictive on new data
    out_of_sample_idata = mmm.sample_posterior_predictive(
        X_new, extend_idata=False, random_seed=42
    )

    # Check that posterior_predictive group was added
    assert hasattr(mmm.idata, "posterior_predictive"), (
        "After calling sample_posterior_predictive with new data, "
        "there should be a 'posterior_predictive' group in the inference data."
    )

    np.testing.assert_allclose(no_null_values(out_of_sample_idata), 0)

    # Check the shape of that group. We expect the new date dimension to match X_new length
    # plus no addition if we didn't set include_last_observations (which is False by default).
    assert "date" in out_of_sample_idata.dims, (
        "posterior_predictive should have a 'date' dimension."
    )
    assert out_of_sample_idata.coords["date"].values.shape == X_new.date.values.shape, (
        "The 'date' dimension in posterior_predictive should match new data length."
    )


def test_sample_posterior_predictive_same_data(single_dim_data, mock_pymc_sample):
    """
    Test that when we pass the SAME data used for training to sample_posterior_predictive:
      1) It does NOT overwrite the 'posterior' group.
      2) The deterministic variable (e.g. 'channel_contribution') from the
         posterior predictive matches the same data in the posterior group.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    y_train = y.iloc[:-5]

    # Build a small model
    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=adstock,
        saturation=saturation,
    )

    # Fit with a fixed random seed
    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=123)

    # Just to confirm: 'posterior' group should exist before posterior predictive
    assert hasattr(mmm.idata, "posterior"), (
        "We expect a 'posterior' group after fitting."
    )

    # Sample posterior predictive with the SAME data
    out_of_sample_idata = mmm.sample_posterior_predictive(
        X_train,
        # y_train,
        extend_idata=False,
        combined=False,
        random_seed=123,
        include_last_observations=False,
        var_names=["channel_contribution", "intercept_contribution"],
    )

    # 1) Check that the 'posterior' group still exists
    assert hasattr(mmm.idata, "posterior"), (
        "The existing 'posterior' group should not be overwritten "
        "by posterior predictive sampling."
    )

    # 2) Compare 'channel_contribution' in the posterior vs. posterior_predictive
    # They should have the same shape if the data is the same
    assert (
        mmm.idata.posterior.channel_contribution.mean(dim=["draw", "chain"]).shape
        == out_of_sample_idata.channel_contribution.mean(dim=["draw", "chain"]).shape
    ), (
        "Shapes of posterior and posterior_predictive 'channel_contribution' "
        "must match when using the same data."
    )

    # They should be equal (or very close) because it's the same deterministic
    # transformation for the same data and the same random draws.
    assert np.allclose(
        mmm.idata.posterior.channel_contribution.mean(dim=["draw", "chain"]),
        out_of_sample_idata.channel_contribution.mean(dim=["draw", "chain"]),
        atol=1e-4,
    ), (
        "When passing identical data for posterior predictive, "
        "'channel_contribution' should match exactly (or within floating tolerance) "
        "the values in the 'posterior' group."
    )


@pytest.mark.parametrize("clone_model", [True, False])
def test_sample_posterior_predictive_clone_model(
    single_dim_data, mock_pymc_sample, clone_model
):
    """
    Test that sampling from the posterior predictive works with both clone_model
    values when no deterministics are frozen, and that clone_model=False sets the
    new data on the original model in place.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    X_new = X.iloc[-5:]
    y_train = y.iloc[:-5]

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=42)

    # The clone_model=False branch is only reachable without frozen deterministics.
    assert mmm.frozen_deterministics == []

    out_of_sample_idata = mmm.sample_posterior_predictive(
        X_new, extend_idata=False, clone_model=clone_model, random_seed=42
    )

    assert out_of_sample_idata.coords["date"].values.shape == X_new.date.values.shape

    # clone_model=True samples on a copy and leaves the original model untouched,
    # while clone_model=False sets the new data on the original model.
    expected_dates = X_train.date if clone_model else X_new.date
    np.testing.assert_array_equal(
        np.asarray(mmm.model.coords["date"]), expected_dates.to_numpy()
    )


class _ZeroEffect(MuEffect):
    """A zero contribution on any dates, with no data of its own."""

    prefix: str = "zero"

    def create_data(self, mmm) -> None:
        """No data of its own."""

    def create_effect(self, mmm):
        """Zero on every date of the model."""
        return as_xtensor(pt.zeros(mmm.model.dim_lengths["date"]), dims=("date",))

    def set_data(self, mmm, model, X) -> None:
        """No data of its own."""


class _FittedDatesOnlyEffect(_ZeroEffect):
    """``_ZeroEffect``, declared to take only the dates the MMM was fitted on.

    Its contribution is registered and taken from the posterior, a frozen path over
    ``date`` as a latent baseline's is.
    """

    prefix: str = "fitted_dates_only"

    @property
    def supports_new_dates(self) -> bool:
        """Only the fitted dates."""
        return False

    @property
    def frozen_deterministics(self) -> list[str]:
        """The contribution."""
        return [self.contribution_var_name]

    def create_effect(self, mmm) -> XTensorVariable:
        """Zero on every date of the model, registered as the contribution."""
        return pmd.Deterministic(self.contribution_var_name, super().create_effect(mmm))


class _UnprefixedFittedDatesOnlyEffect(MuEffect):
    """``_FittedDatesOnlyEffect`` without a prefix."""

    @property
    def supports_new_dates(self) -> bool:
        """Only the fitted dates."""
        return False

    def create_data(self, mmm) -> None:
        """No data of its own."""

    def create_effect(self, mmm):
        """Zero on every date of the model."""
        return as_xtensor(pt.zeros(mmm.model.dim_lengths["date"]), dims=("date",))

    def set_data(self, mmm, model, X) -> None:
        """No data of its own."""


class _DuckTypedZeroEffect:
    """``_ZeroEffect`` without ``MuEffect``, as the additive-effect module allows.

    It declares neither ``supports_new_dates`` nor ``frozen_deterministics``.
    """

    prefix = "duck"

    def to_dict(self) -> dict:
        """Serialize the effect, which fitting insists on."""
        return {}

    def create_data(self, mmm) -> None:
        """No data of its own."""

    def create_effect(self, mmm):
        """Zero on every date of the model."""
        return as_xtensor(pt.zeros(mmm.model.dim_lengths["date"]), dims=("date",))

    def set_data(self, mmm, model, X) -> None:
        """No data of its own."""


serialization.register(
    f"{_DuckTypedZeroEffect.__module__}.{_DuckTypedZeroEffect.__qualname__}",
    _DuckTypedZeroEffect,
    deserializer=lambda data: _DuckTypedZeroEffect(),
)


class _FrozenZeroEffect(_ZeroEffect):
    """``_ZeroEffect`` whose contribution is taken from the posterior."""

    @property
    def frozen_deterministics(self) -> list[str]:
        """The contribution."""
        return [self.contribution_var_name]


@pytest.mark.parametrize(
    "effects, refused",
    [
        pytest.param(
            [_FittedDatesOnlyEffect(), _ZeroEffect(), _DuckTypedZeroEffect()],
            "_FittedDatesOnlyEffect 'fitted_dates_only' takes",
            id="one-effect",
        ),
        pytest.param(
            [_FittedDatesOnlyEffect(), _UnprefixedFittedDatesOnlyEffect()],
            "_FittedDatesOnlyEffect 'fitted_dates_only', "
            "_UnprefixedFittedDatesOnlyEffect take",
            id="two-effects",
        ),
    ],
)
def test_sample_posterior_predictive_refuses_new_dates_for_effects_without_them(
    single_dim_data, mock_pymc_sample, effects, refused
):
    """Effects with ``supports_new_dates=False`` take only the fitted dates.

    The error names each of them, by class and prefix when it has one, and no
    other effect.
    """
    X, y = single_dim_data
    X_train, y_train = X.iloc[:-5], y.iloc[:-5]
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    mmm.fit(X_train, y_train, draws=50, chains=1, random_seed=42)

    in_sample = mmm.sample_posterior_predictive(
        X_train, extend_idata=False, random_seed=42
    )

    assert in_sample.sizes["date"] == len(X_train)
    with pytest.raises(
        NotImplementedError,
        match=rf"^{refused} only the 9 dates the MMM was fitted on, 2023-01-01 to "
        r"2023-01-09, so prediction on any other set of dates is not supported\.$",
    ):
        mmm.sample_posterior_predictive(X.iloc[-5:], extend_idata=False)


def _mmm_with_effects(*effects) -> MMM:
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    return mmm


BUDGET_ENTRY_POINTS = [
    "budget_optimizer",
    "optimize_budget",
    "wrapper",
    "create_optimization_model",
]


def _optimize_budget(
    entry_point: str, mmm: MMM, start_date: str, end_date: str, **kwargs
):
    """Allocate a budget of 10 through any of the ways to build an optimizer.

    ``"wrapper"`` and ``"create_optimization_model"`` build the ``BudgetOptimizer``
    directly, from a ``BudgetOptimizerWrapper`` or from the optimization model and
    the MMM's frozen deterministics.
    """
    if entry_point == "budget_optimizer":
        optimizer = mmm.budget_optimizer(start_date, end_date, **kwargs)
    elif entry_point == "create_optimization_model":
        model = mmm.create_optimization_model(start_date, end_date)
        layout = mmm.window_layout(model, start_date)
        optimizer = BudgetOptimizer(
            model=model,
            idata=mmm.idata,
            num_periods=layout.decisions,
            carry_in_periods=layout.carry_in,
            adstock_periods=layout.carry_over,
            frozen_deterministics=mmm.frozen_deterministics,
            **kwargs,
        )
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            wrapper = BudgetOptimizerWrapper(
                model=mmm, start_date=start_date, end_date=end_date
            )
        if entry_point == "optimize_budget":
            return wrapper.optimize_budget(budget=10.0, **kwargs)
        optimizer = BudgetOptimizer(
            model=wrapper, num_periods=wrapper.num_periods, **kwargs
        )
    return optimizer.allocate_budget(total_budget=10.0)


@pytest.mark.parametrize("entry_point", BUDGET_ENTRY_POINTS)
@pytest.mark.parametrize(
    "start_date, end_date",
    [
        pytest.param("2023-01-10", "2023-01-14", id="later-dates"),
        pytest.param("2023-01-03", "2023-01-06", id="fitted-dates"),
    ],
)
def test_budget_objective_with_an_effect_on_the_fitted_dates_only_raises(
    single_dim_data, mock_pymc_sample, entry_point, start_date, end_date
):
    """The total response reaches the effect's contribution, a frozen path over dates.

    The optimizer refuses the objective on any window, including one within the
    fitted dates, however it is built.
    """
    X, y = single_dim_data
    mmm = _mmm_with_effects(_FittedDatesOnlyEffect())
    mmm.fit(X.iloc[:9], y.iloc[:9], draws=50, chains=1, random_seed=42)

    with pytest.raises(
        NotImplementedError,
        match=r"^response_variable 'total_response_original_scale' includes "
        r"'fitted_dates_only_effect_contribution', a frozen path over 'date' that "
        r"exists only on the dates the model was fitted on, so it cannot be "
        r"optimized on a window\. The default objective, "
        r"'total_media_contribution_original_scale', does not include it\.$",
    ):
        _optimize_budget(
            entry_point,
            mmm,
            start_date,
            end_date,
            response_variable="total_response_original_scale",
        )


@pytest.mark.parametrize("entry_point", BUDGET_ENTRY_POINTS)
@pytest.mark.parametrize(
    "effects, response_variable",
    [
        pytest.param(
            [_FittedDatesOnlyEffect()],
            "total_media_contribution_original_scale",
            id="default-objective",
        ),
        pytest.param(
            [_ZeroEffect()], "total_response_original_scale", id="effect-on-any-dates"
        ),
    ],
)
def test_budget_objectives_without_an_effect_on_the_fitted_dates_only(
    single_dim_data, mock_pymc_sample, entry_point, effects, response_variable
):
    """Only an objective that includes an effect on the fitted dates only is refused.

    The default objective is built from the channel contribution alone, and an
    effect that takes any dates can be evaluated on the optimizer's window.
    """
    X, y = single_dim_data
    mmm = _mmm_with_effects(*effects)
    mmm.fit(X.iloc[:9], y.iloc[:9], draws=50, chains=1, random_seed=42)

    result = _optimize_budget(
        entry_point,
        mmm,
        "2023-01-10",
        "2023-01-14",
        response_variable=response_variable,
    )

    np.testing.assert_allclose(result.budgets.sum(), 10.0)


def test_budget_objective_through_an_hsgp_intercept_is_optimized(
    single_dim_data, mock_pymc_sample
):
    """The HSGP intercept's frozen mean has no ``date`` dim, so it is not refused.

    The total response reaches it through ``mu``, which the zero effect makes the
    model register, but it is one value per draw rather than a path over dates.
    """
    X, y = single_dim_data
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=True,
    ).add_mu_effect(_ZeroEffect())
    mmm.fit(X.iloc[:9], y.iloc[:9], draws=50, chains=1, random_seed=42)

    result = mmm.budget_optimizer(
        "2023-01-10", "2023-01-14", response_variable="total_response_original_scale"
    ).allocate_budget(total_budget=10.0)

    assert mmm.frozen_deterministics == SoftPlusHSGP.deterministics_to_replace(
        "intercept_latent_process"
    )
    np.testing.assert_allclose(result.budgets.sum(), 10.0)


class _BuildPerFold:
    """Return a built copy of an MMM for each fold, as a model factory does."""

    def __init__(self, mmm: MMM) -> None:
        self.mmm = mmm

    def build_model(self, X, y) -> MMM:
        mmm = copy.deepcopy(self.mmm)
        mmm.build_model(X, y)
        return mmm


@pytest.mark.parametrize(
    "as_passed",
    [
        pytest.param(lambda mmm: mmm, id="mmm"),
        pytest.param(_BuildPerFold, id="factory"),
    ],
)
def test_time_slice_cross_validation_refuses_an_effect_on_the_fitted_dates_only(
    single_dim_data, monkeypatch, as_passed
):
    """Each fold predicts on its test dates, so the validator refuses before fitting."""
    X, y = single_dim_data
    fitted = []
    monkeypatch.setattr(MMM, "fit", lambda self, *args, **kwargs: fitted.append(self))
    cv = TimeSliceCrossValidator(n_init=9, forecast_horizon=2, date_column="date")

    with pytest.raises(
        NotImplementedError,
        match=r"^Time-slice cross-validation predicts on each fold's test dates, but "
        r"the contribution of _FittedDatesOnlyEffect 'fitted_dates_only' exists only "
        r"on the dates each fold's MMM is fitted on\.$",
    ):
        cv.run(X, y, mmm=as_passed(_mmm_with_effects(_FittedDatesOnlyEffect())))

    assert fitted == []


def test_frozen_deterministics_include_the_mu_effects():
    """An effect's names join the MMM's own, such as its HSGP intercept's."""
    mmm = (
        MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
        )
        .add_mu_effect(_ZeroEffect())
        .add_mu_effect(_DuckTypedZeroEffect())
        .add_mu_effect(_FrozenZeroEffect(prefix="frozen"))
    )

    assert mmm.frozen_deterministics == [
        *SoftPlusHSGP.deterministics_to_replace("intercept_latent_process"),
        "frozen_effect_contribution",
    ]


class _FrozenPathEffect(_FrozenZeroEffect):
    """A random walk over the model's dates, taken from the posterior."""

    prefix: str = "path"

    def create_effect(self, mmm):
        """The walk, registered as the contribution."""
        steps = pmd.Normal(f"{self.prefix}_steps", sigma=0.1, dims="date")
        return pmd.Deterministic(self.contribution_var_name, steps.cumsum("date"))


@pytest.mark.parametrize(
    "max_batch_elements",
    [
        pytest.param(None, id="one-block"),
        # Every draw is over the budget, so each is a block of its own.
        pytest.param(1, id="a-block-per-draw"),
    ],
)
def test_monthly_incrementality_cuts_a_frozen_path(
    simple_mmm_data, mock_pymc_sample, monkeypatch, max_batch_elements
):
    """A path frozen over the fitted dates is cut to each month's window.

    It does not depend on spend, so it adds nothing to the increment. Without
    carryover, each channel's increment on a month is its contribution summed over
    that month, and the check that the increment is complete still passes. The
    same holds when the counterfactual is streamed one block of draws at a time,
    each block cutting the path from its own draws.
    """
    X, y = simple_mmm_data["X"], simple_mmm_data["y"]
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=1),
        saturation=LogisticSaturation(),
    ).add_mu_effect(_FrozenPathEffect())
    mmm.fit(X, y, draws=50, chains=1, random_seed=42)
    if max_batch_elements is not None:
        monkeypatch.setattr(
            CounterfactualEvaluator, "MAX_BATCH_ELEMENTS", max_batch_elements
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*completeness", category=UserWarning)
        incremental = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )

    contribution = (
        mmm.idata.posterior["channel_contribution"]
        * mmm.idata.constant_data["target_scale"]
    )
    month_ends = contribution.indexes["date"].to_period("M").end_time.normalize()
    expected = contribution.assign_coords(date=month_ends).groupby("date").sum()
    assert incremental.indexes["date"].equals(expected.indexes["date"])
    np.testing.assert_allclose(incremental, expected.transpose(*incremental.dims))


class _DateLevelEffect(_ZeroEffect):
    """A free random variable over the model's dates, added to ``mu``."""

    prefix: str = "level"
    reduce: bool = False
    freeze: bool = False

    @property
    def frozen_deterministics(self) -> list[str]:
        """The free random variable itself, when asked to freeze it."""
        return [f"{self.prefix}_draws"] if self.freeze else []

    def create_effect(self, mmm):
        """One free value per date, or their mean on every date when reduced."""
        level = pmd.Normal(f"{self.prefix}_draws", sigma=0.1, dims="date")
        if self.reduce:
            zeros = as_xtensor(pt.zeros(mmm.model.dim_lengths["date"]), dims=("date",))
            level = zeros + level.mean("date")
        return pmd.Deterministic(self.contribution_var_name, level)


@pytest.fixture
def fit_mmm_with_effect(simple_mmm_data, mock_pymc_sample):
    """Fit an MMM carrying the effects it is given."""

    def fit(*effects):
        X, y = simple_mmm_data["X"], simple_mmm_data["y"]
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            adstock=GeometricAdstock(l_max=1),
            saturation=LogisticSaturation(),
        )
        for effect in effects:
            mmm.add_mu_effect(effect)
        mmm.fit(X, y, draws=50, chains=1, random_seed=42)
        return mmm

    return fit


class _FrozenRenamedDateLevelEffect(_DateLevelEffect):
    """``_DateLevelEffect`` with its contribution frozen.

    The contribution is a Deterministic that only renames the free variable.
    """

    @property
    def frozen_deterministics(self) -> list[str]:
        """The contribution, a view of the free random variable."""
        return [self.contribution_var_name]


@pytest.mark.parametrize(
    "max_batch_elements",
    [
        pytest.param(None, id="one-block"),
        # Every draw is over the budget, so each is a block of its own.
        pytest.param(1, id="a-block-per-draw"),
    ],
)
@pytest.mark.parametrize(
    "make_effect",
    [
        pytest.param(_DateLevelEffect, id="unfrozen"),
        pytest.param(lambda: _DateLevelEffect(freeze=True), id="frozen"),
        # A Deterministic that only renames the variable; PyMC drops the view when
        # it clones the model, and freezing it used to raise ``KeyError``.
        pytest.param(_FrozenRenamedDateLevelEffect, id="frozen-renamed"),
    ],
)
def test_monthly_incrementality_on_a_date_variable(
    fit_mmm_with_effect, monkeypatch, make_effect, max_batch_elements
):
    """A free random variable over the dates gives each month's contribution.

    It only adds to the linear predictor, which a total does not read on windows,
    so the months keep their windows whether it is frozen or not, and nothing
    warns about the full date axis.  It does not depend on spend and there is no
    carryover, so each channel's increment on a month is its contribution summed
    over that month.
    """
    mmm = fit_mmm_with_effect(make_effect())
    if max_batch_elements is not None:
        monkeypatch.setattr(
            CounterfactualEvaluator, "MAX_BATCH_ELEMENTS", max_batch_elements
        )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*not cut to evaluation windows", category=UserWarning
        )
        incremental = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        split = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly"
        )

    contribution = (
        mmm.idata.posterior["channel_contribution"]
        * mmm.idata.constant_data["target_scale"]
    )
    month_ends = contribution.indexes["date"].to_period("M").end_time.normalize()
    expected = contribution.assign_coords(date=month_ends).groupby("date").sum()
    assert incremental.indexes["date"].equals(expected.indexes["date"])
    np.testing.assert_allclose(incremental, expected.transpose(*incremental.dims))
    assert json.loads(split.attrs["assumptions"])["evaluation"] == "window"


def test_monthly_incrementality_evaluates_a_reduced_date_variable(
    fit_mmm_with_effect,
):
    """Reduced over date, the variable never meets a window's date axis.

    The periods keep their windows rather than the full date axis.
    """
    mmm = fit_mmm_with_effect(_DateLevelEffect(reduce=True))

    incremental = mmm.incrementality.compute_incremental_contribution(
        frequency="monthly"
    )
    split = mmm.incrementality.split_incremental_contribution_over_time(
        frequency="monthly"
    )

    assert np.isfinite(incremental).all()
    assert json.loads(split.attrs["assumptions"])["evaluation"] == "window"


class _ScaledByDateLevelEffect(_ZeroEffect):
    """A free random variable over the dates that scales the channel contribution.

    With ``walk``, the variable holds the steps of a random walk, and the walk, their
    cumulative sum over ``date``, is a Deterministic whether frozen or not.  With
    ``renames``, the variable reaches spend through that many Deterministics that
    only rename it, and the last of them is the one frozen.  With
    ``second_reader``, the cumulative sum of the free variable reaches spend too,
    without going through the renames.  With ``renames_unread``, only a
    ``report`` Deterministic reads the renames, and spend reads the free variable
    directly.  With ``classic``, the variable is declared with ``pymc`` and wrapped
    with ``as_xtensor``, over ``dims="date"`` or, without ``classic_dims``, over a
    bare ``shape``, and the renames are ``pm.Deterministic`` before ``as_xtensor``.
    With ``classic_contribution``, the contribution is registered with
    ``pm.Deterministic``.  With ``scalar``, the variable is one value for every date,
    declared with ``pymc.dims`` or, with ``classic``, with ``pymc``.
    """

    prefix: str = "scaled"
    walk: bool = False
    freeze: bool = False
    renames: int = 0
    second_reader: bool = False
    renames_unread: bool = False
    classic: bool = False
    classic_dims: bool = True
    classic_contribution: bool = False
    scalar: bool = False

    def incrementality_spec(self) -> IncrementalitySpec:
        """Opt in: the effect reads the channel contribution."""
        return IncrementalitySpec()

    @property
    def frozen_deterministics(self) -> list[str]:
        """The path where the variable meets spend, when asked to freeze it.

        The variable itself without ``walk``, and the walk with it: frozen steps
        would be cut to each window before their cumulative sum is taken.
        """
        if not self.freeze:
            return []
        if self.renames:
            return [f"{self.prefix}_rename_{self.renames}"]
        return [f"{self.prefix}_walk" if self.walk else f"{self.prefix}_level"]

    def create_effect(self, mmm):
        """The channel contribution, times one free value per date or their walk.

        With ``scalar``, times one free value for every date.
        """
        name = f"{self.prefix}_level"
        if self.scalar:
            level = (
                as_xtensor(pm.Normal(name, mu=1.0, sigma=0.5), dims=())
                if self.classic
                else pmd.Normal(name, mu=1.0, sigma=0.5)
            )
        elif self.classic and self.classic_dims:
            draws = pm.Normal(name, mu=1.0, sigma=0.5, dims="date")
            for index in range(1, self.renames + 1):
                draws = pm.Deterministic(
                    f"{self.prefix}_rename_{index}", draws, dims="date"
                )
            level = as_xtensor(draws, dims=("date",))
        elif self.classic:
            n_dates = mmm.model.dim_lengths["date"]
            draws = pm.Normal(name, mu=1.0, sigma=0.5, shape=n_dates)
            level = as_xtensor(draws, dims=("date",))
        else:
            level = pmd.Normal(name, mu=1.0, sigma=0.5, dims="date")
        free = level
        if self.walk:
            level = pmd.Deterministic(f"{self.prefix}_walk", level.cumsum("date"))
        if not self.classic:
            for index in range(1, self.renames + 1):
                level = pmd.Deterministic(f"{self.prefix}_rename_{index}", level)
        if self.renames_unread:
            pmd.Deterministic(f"{self.prefix}_report", level * 2)
            level = free
        if self.second_reader:
            level = level + free.cumsum("date")
        contribution = mmm.model["channel_contribution"].sum("channel")
        if self.classic_contribution:
            classic = pm.Deterministic(
                self.contribution_var_name, (level * contribution).values, dims="date"
            )
            return as_xtensor(classic, dims=("date",))
        return pmd.Deterministic(self.contribution_var_name, level * contribution)


def _scaled_mmm(**effect) -> MMM:
    """The 18-month MMM the scaled-level tests share, carrying the effect asked for."""
    return MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=6),
        saturation=LogisticSaturation(),
    ).add_mu_effect(_ScaledByDateLevelEffect(**effect))


@pytest.fixture
def scaled_data():
    """18 months of month-start data: one yearly window spans every date."""
    from tests.mmm.conftest import _make_mmm_data

    return _make_mmm_data(periods=18, freq="MS", n_channels=3, seed=99)


@pytest.mark.parametrize("walk", [False, True], ids=["level", "random-walk"])
def test_yearly_incrementality_on_a_variable_that_scales_spend(
    mock_pymc_sample, scaled_data, walk
):
    """Unfrozen, a variable that scales spend gives the increments of its frozen path.

    The first year's window spans every fitted date and the second is padded to the
    same length, so no shape fails.  Unfrozen, the variable holds its draws over all
    fitted dates and every period is evaluated on the full date axis, with the
    horizon the probe measured.  Frozen at the path where it meets spend, it is cut
    to each window.
    """
    data = scaled_data

    def yearly(freeze: bool) -> tuple[xr.DataArray, xr.Dataset]:
        mmm = _scaled_mmm(walk=walk, freeze=freeze)
        mmm.fit(data["X"], data["y"], draws=50, chains=1, random_seed=42)
        incrementality = mmm.incrementality
        return (
            incrementality.compute_incremental_contribution(frequency="yearly"),
            incrementality.split_incremental_contribution_current_future(
                frequency="yearly"
            ),
        )

    with pytest.warns(UserWarning, match="full date axis"):
        unfrozen, unfrozen_split = yearly(freeze=False)
    frozen, frozen_split = yearly(freeze=True)

    np.testing.assert_allclose(unfrozen, frozen.transpose(*unfrozen.dims))
    xr.testing.assert_allclose(unfrozen_split, frozen_split)
    assert (
        unfrozen_split.attrs["effective_horizon"]
        == frozen_split.attrs["effective_horizon"]
    )
    assert json.loads(unfrozen_split.attrs["assumptions"])["evaluation"] == "full_axis"
    assert "'scaled_level'" in unfrozen_split.attrs["warnings"]


@pytest.mark.parametrize("renames", [1, 2], ids=["renamed", "chained"])
def test_monthly_incrementality_on_a_frozen_renaming_deterministic_that_scales_spend(
    fit_mmm_with_effect, renames
):
    """Freezing a Deterministic that renames the variable is freezing the variable.

    The variable multiplies the channel contribution, so the increments read its
    values on each window's own dates.  The months keep their windows.
    """
    frozen = fit_mmm_with_effect(_ScaledByDateLevelEffect(freeze=True))
    renamed = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(freeze=True, renames=renames)
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*full date axis", category=UserWarning
        )
        expected = frozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        actual = renamed.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        split = renamed.incrementality.split_incremental_contribution_over_time(
            frequency="monthly"
        )

    np.testing.assert_allclose(actual, expected.transpose(*actual.dims))
    assert json.loads(split.attrs["assumptions"])["evaluation"] == "window"


def test_monthly_incrementality_leaves_out_a_frozen_rename_read_another_way(
    fit_mmm_with_effect,
):
    """Freezing the rename would cut the cumulative sum's read of the variable too.

    The rename is left out with a warning, so the increments are those of freezing
    nothing.
    """
    unfrozen = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(renames=1, second_reader=True)
    )
    frozen = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(freeze=True, renames=1, second_reader=True)
    )

    with warnings.catch_warnings():
        # Also silences the full-axis warning pytest.warns re-emits for the left-out
        # variable.
        warnings.simplefilter("ignore", UserWarning)
        expected = unfrozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        with pytest.warns(
            UserWarning,
            match=r"^frozen_deterministics includes 'scaled_rename_1' \(a view of "
            r"'scaled_level'\), but the responses also read the variable without "
            r"going through the rename\..* freeze the variable itself instead: "
            r"'scaled_level'\.  Otherwise, see MuEffect\.frozen_deterministics for "
            r"the paths to freeze\.$",
        ):
            actual = frozen.incrementality.compute_incremental_contribution(
                frequency="monthly"
            )

    np.testing.assert_allclose(actual, expected.transpose(*actual.dims))


def test_monthly_incrementality_refuses_a_frozen_rename_of_a_deterministic(
    fit_mmm_with_effect,
):
    """The rename only renames the walk, and a clone keeps one of the two names."""
    mmm = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(freeze=True, walk=True, renames=1)
    )

    with pytest.raises(
        ValueError,
        match=r"^frozen_deterministics includes 'scaled_rename_1' \(with "
        r"'scaled_walk'\): one of each pair only renames the other Deterministic",
    ):
        mmm.incrementality.compute_incremental_contribution(frequency="monthly")


@pytest.mark.parametrize("entry_point", BUDGET_ENTRY_POINTS)
@pytest.mark.parametrize("freeze", [False, True], ids=["unfrozen", "frozen"])
def test_budget_optimizer_refuses_a_rename_of_a_deterministic(
    single_dim_data, mock_pymc_sample, entry_point, freeze
):
    """A rename of the walk is refused however the optimizer is built.

    The MMM routes build it on a clone, where the two names share one variable.
    """
    X, y = single_dim_data
    mmm = _mmm_with_effects(
        _ScaledByDateLevelEffect(walk=True, renames=1, freeze=freeze)
    )
    mmm.fit(X.iloc[:9], y.iloc[:9], draws=50, chains=1, random_seed=42)

    with pytest.raises(
        ValueError,
        # BudgetOptimizer is a pydantic model, so the error arrives as a ValidationError.
        match=r"The model has Deterministics where one only renames the other: "
        r"'scaled_rename_1' and 'scaled_walk'\.",
    ):
        _optimize_budget(entry_point, mmm, "2023-01-10", "2023-01-14")


@pytest.mark.parametrize("walk", [False, True], ids=["level", "random-walk"])
def test_monthly_incrementality_on_a_frozen_rename_no_response_reads(
    fit_mmm_with_effect, walk
):
    """A frozen rename that only a report reads is left out of the evaluation.

    On the evaluator's clone a rename of the variable would stand for every read
    of it, so it would cut the read that scales spend to the windows.  A rename of
    the walk is not refused either, although a clone keeps one of the two names.
    """
    unfrozen = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(walk=walk, renames=1, renames_unread=True)
    )
    frozen = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(walk=walk, freeze=True, renames=1, renames_unread=True)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = unfrozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        actual = frozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )

    np.testing.assert_allclose(actual, expected.transpose(*actual.dims))


def test_monthly_incrementality_on_a_frozen_classic_rename(fit_mmm_with_effect):
    """A ``pm.Deterministic`` renaming a ``pymc`` variable stands for that variable.

    Frozen, it is cut to each window, and the increments are those of the variable
    evaluated on the full date axis.
    """
    unfrozen = fit_mmm_with_effect(_ScaledByDateLevelEffect(classic=True, renames=1))
    frozen = fit_mmm_with_effect(
        _ScaledByDateLevelEffect(classic=True, renames=1, freeze=True)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = unfrozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        actual = frozen.incrementality.compute_incremental_contribution(
            frequency="monthly"
        )
        split = frozen.incrementality.split_incremental_contribution_over_time(
            frequency="monthly"
        )

    np.testing.assert_allclose(actual, expected.transpose(*actual.dims))
    assert json.loads(split.attrs["assumptions"])["evaluation"] == "window"


@pytest.mark.parametrize(
    "scalar, freeze, evaluation",
    [
        pytest.param(False, False, "full_axis", id="unfrozen"),
        pytest.param(False, True, "window", id="frozen"),
        pytest.param(True, False, "window", id="scalar"),
    ],
)
def test_yearly_incrementality_reads_a_classic_variable_like_its_pymc_dims_twin(
    mock_pymc_sample, scaled_data, scalar, freeze, evaluation
):
    """A level declared with ``pymc`` gives the increments of the ``pymc.dims`` one.

    Both models are evaluated on the same posterior, fitted once with the
    ``pymc.dims`` level, so the comparison is exact.  Unfrozen, the classic level is
    found as a path over the fitted dates and every period runs on the full date
    axis; frozen, it is cut to each window (#3398).  A scalar level has no axes, so
    it needs no ``dims`` and every period keeps its window.
    """
    data = scaled_data
    reference = _scaled_mmm(scalar=scalar, freeze=freeze)
    reference.fit(data["X"], data["y"], draws=50, chains=1, random_seed=42)
    classic = _scaled_mmm(scalar=scalar, freeze=freeze, classic=True)
    classic.build_model(data["X"], data["y"])
    classic.idata = reference.idata

    def yearly(mmm: MMM) -> tuple[xr.DataArray, xr.Dataset]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return (
                mmm.incrementality.compute_incremental_contribution(frequency="yearly"),
                mmm.incrementality.split_incremental_contribution_current_future(
                    frequency="yearly"
                ),
            )

    expected, expected_split = yearly(reference)
    result, result_split = yearly(classic)

    np.testing.assert_allclose(result, expected.transpose(*result.dims))
    xr.testing.assert_allclose(result_split, expected_split)
    assert json.loads(result_split.attrs["assumptions"])["evaluation"] == evaluation


def test_incrementality_refuses_a_classic_variable_without_dims(
    mock_pymc_sample, scaled_data
):
    """A ``pymc`` level over the dates declared by ``shape`` alone is refused.

    It is stored with a generated axis name, so its date axis cannot be found, and
    a windowed evaluation would read it at the wrong dates without an error.
    """
    mmm = _scaled_mmm(classic=True, classic_dims=False)
    mmm.fit(scaled_data["X"], scaled_data["y"], draws=50, chains=1, random_seed=42)

    with pytest.raises(
        ValueError,
        match=r"^The posterior variables \['scaled_level'\] are declared with pymc "
        r"and have axes but no dims",
    ):
        mmm.incrementality.compute_incremental_contribution(frequency="yearly")


def test_incrementality_refuses_a_classic_contribution(mock_pymc_sample, scaled_data):
    """A contribution registered with ``pm.Deterministic`` is refused by name."""
    mmm = _scaled_mmm(classic_contribution=True)
    mmm.fit(scaled_data["X"], scaled_data["y"], draws=50, chains=1, random_seed=42)

    with pytest.raises(
        ValueError,
        match=r"^The response variables \['scaled_effect_contribution'\] are not "
        r"pymc.dims variables",
    ):
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")


def test_budget_optimizer_refuses_a_classic_response(single_dim_data, mock_pymc_sample):
    """A response registered with ``pm.Deterministic`` is refused by name."""
    X, y = single_dim_data
    mmm = _mmm_with_effects(_ScaledByDateLevelEffect(classic_contribution=True))
    mmm.fit(X.iloc[:9], y.iloc[:9], draws=50, chains=1, random_seed=42)

    # BudgetOptimizer is a pydantic model, so the error arrives as a ValidationError.
    with pytest.raises(
        ValueError,
        match=r"'scaled_effect_contribution' is not a pymc.dims variable",
    ):
        _optimize_budget(
            "budget_optimizer",
            mmm,
            "2023-01-10",
            "2023-01-14",
            response_variable="scaled_effect_contribution",
        )


def test_no_full_axis_warning_where_the_mode_uses_the_full_axis_anyway(
    mock_pymc_sample,
):
    """Under ``ConvMode.Before`` every period is on the full date axis already.

    The uncut variable then changes nothing, so it is not warned about.
    """
    from tests.mmm.conftest import _make_mmm_data

    data = _make_mmm_data(periods=18, freq="MS", n_channels=3, seed=99)
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=6, mode=ConvMode.Before),
        saturation=LogisticSaturation(),
    ).add_mu_effect(_ScaledByDateLevelEffect())
    mmm.fit(data["X"], data["y"], draws=50, chains=1, random_seed=42)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*not cut to evaluation windows", category=UserWarning
        )
        incremental = mmm.incrementality.compute_incremental_contribution(
            frequency="yearly"
        )

    assert np.isfinite(incremental).all()


def test_direct_path_on_a_date_variable_in_the_predictor(funnel_mmm_data):
    """A path request reads the linear predictor on each window, unlike a total.

    The variable only adds to the predictor, so the direct path evaluates every
    period on the full date axis, and gives the increments of the variable frozen
    and cut to each window.
    """
    from tests.mmm.conftest import _build_funnel_mmm, _funnel_effect

    def direct(freeze: bool) -> xr.DataArray:
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            "identity",
            effects=[_funnel_effect(), _DateLevelEffect(freeze=freeze)],
        )
        return mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", paths="direct"
        )

    with pytest.warns(UserWarning, match="full date axis"):
        unfrozen = direct(freeze=False)
    frozen = direct(freeze=True)

    np.testing.assert_allclose(unfrozen, frozen.transpose(*unfrozen.dims))


def test_sample_posterior_predictive_same_data_with_include_last_observations(
    single_dim_data, mock_pymc_sample
):
    """
    Test that using include_last_observations=True with training data (overlapping dates)
    raises a ValueError with a clear error message.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    y_train = y.iloc[:-5]

    # Build and fit the model
    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=adstock,
        saturation=saturation,
    )

    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=123)

    # Try to use include_last_observations=True with the same training data
    # This should raise a ValueError
    with pytest.raises(
        ValueError,
        match=r"Cannot use include_last_observations=True when input dates overlap with training dates",
    ):
        mmm.sample_posterior_predictive(
            X_train,  # Same training data
            include_last_observations=True,  # This should trigger the error
            extend_idata=False,
            random_seed=123,
        )


def test_sample_posterior_predictive_partial_overlap_with_include_last_observations(
    single_dim_data, mock_pymc_sample
):
    """
    Test that even partial date overlap with include_last_observations=True raises ValueError.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    y_train = y.iloc[:-5]

    # Build and fit the model
    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=adstock,
        saturation=saturation,
    )

    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=123)

    # Create data that partially overlaps with training data
    # Take the last 3 training dates + 3 new future dates
    overlap_data = X.iloc[-8:-2]  # This will include some training dates

    # This should raise a ValueError due to partial overlap
    with pytest.raises(
        ValueError,
        match=r"Cannot use include_last_observations=True when input dates overlap with training dates",
    ):
        mmm.sample_posterior_predictive(
            overlap_data,
            include_last_observations=True,
            extend_idata=False,
            random_seed=123,
        )


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(("date",), id="hsgp-dims=date"),
        pytest.param(("date", "channel"), id="hsgp-dims=date,channel"),
    ],
)
def test_time_varying_media_with_custom_hsgp_single_dim(single_dim_data, hsgp_dims):
    """Ensure passing an HSGP instance to time_varying_media works (single-dim)."""
    X, y = single_dim_data

    # Build HSGP using the new API
    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=hsgp_dims,
    )

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=hsgp,
    )

    mmm.build_model(X, y)

    # Check latent multiplier exists with the expected dims
    var_name = "media_temporal_latent_multiplier"
    assert var_name in mmm.model.named_vars
    latent_dims = mmm.model.named_vars_to_dims[var_name]
    assert latent_dims == hsgp_dims

    # Channel contribution should always be date x channel
    assert mmm.model.named_vars_to_dims["channel_contribution"] == ("date", "channel")


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(("date",), id="hsgp-dims=date"),
    ],
)
def test_time_varying_intercept_with_custom_hsgp_single_dim(single_dim_data, hsgp_dims):
    """Ensure passing an HSGP instance to time_varying_intercept works (single/multi-dim)."""
    X, y = single_dim_data

    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=hsgp_dims,
    )

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp,
    )

    mmm.build_model(X, y)

    var_name = "intercept_latent_process"
    assert var_name in mmm.model.named_vars
    latent_dims = mmm.model.named_vars_to_dims[var_name]
    assert latent_dims == hsgp_dims


@pytest.mark.parametrize(
    "cov_func",
    ["expquad", "matern32", "matern52"],
    ids=["expquad", "matern32", "matern52"],
)
def test_time_varying_media_with_custom_hsgp_single_dim_kernels(
    single_dim_data, cov_func
) -> None:
    """Ensure MMM builds when HSGP uses different kernels for media TVP (single-dim)."""
    X, y = single_dim_data

    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=("date", "channel"),
        cov_func=cov_func,
    )

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=hsgp,
    )

    mmm.build_model(X, y)

    var_name = "media_temporal_latent_multiplier"
    assert var_name in mmm.model.named_vars
    assert mmm.model.named_vars_to_dims[var_name] == ("date", "channel")
    # channel contribution dims are stable
    assert mmm.model.named_vars_to_dims["channel_contribution"] == ("date", "channel")


@pytest.mark.parametrize(
    "cov_func",
    ["expquad", "matern32", "matern52"],
    ids=["expquad", "matern32", "matern52"],
)
def test_time_varying_intercept_with_custom_hsgp_single_dim_kernels(
    single_dim_data, cov_func
) -> None:
    """Ensure MMM builds when HSGP uses different kernels for intercept TVP (single-dim)."""
    X, y = single_dim_data

    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=("date",),
        cov_func=cov_func,
    )

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp,
    )

    mmm.build_model(X, y)

    var_name = "intercept_latent_process"
    assert var_name in mmm.model.named_vars
    assert mmm.model.named_vars_to_dims[var_name] == ("date",)


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(("date", "country"), id="hsgp-dims=date,country"),
        pytest.param(
            ("date", "country", "channel"), id="hsgp-dims=date,country,channel"
        ),
    ],
)
def test_time_varying_media_with_custom_hsgp_multi_dim(df, target_column, hsgp_dims):
    """Ensure passing an HSGP instance to time_varying_media works (multi-dim)."""
    X = df.drop(columns=[target_column])
    y = df[target_column]

    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=hsgp_dims,
    )

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        target_column=target_column,
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=hsgp,
    )

    mmm.build_model(X, y)

    var_name = "media_temporal_latent_multiplier"
    assert var_name in mmm.model.named_vars
    latent_dims = mmm.model.named_vars_to_dims[var_name]
    assert latent_dims == hsgp_dims

    # Channel contribution should always be date x country x channel
    assert mmm.model.named_vars_to_dims["channel_contribution"] == (
        "date",
        "country",
        "channel",
    )


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(("date", "country"), id="hsgp-dims=date,country"),
        pytest.param(("date",), id="hsgp-dims=date"),
    ],
)
def test_time_varying_intercept_with_custom_hsgp_multi_dim(
    df, target_column, hsgp_dims
):
    """Ensure passing an HSGP instance to time_varying_intercept works (multi-dim)."""
    X = df.drop(columns=[target_column])
    y = df[target_column]

    hsgp = SoftPlusHSGP.parameterize_from_data(
        X=np.arange(X.shape[0]),
        dims=hsgp_dims,
    )

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        target_column=target_column,
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp,
    )

    mmm.build_model(X, y)

    var_name = "intercept_latent_process"
    assert var_name in mmm.model.named_vars
    latent_dims = mmm.model.named_vars_to_dims[var_name]
    assert latent_dims == hsgp_dims


def test_time_varying_intercept_with_batch_baseline(df, target_column):
    # Regression test for https://github.com/pymc-labs/pymc-marketing/issues/1514
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        target_column=target_column,
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
        model_config={"intercept": Prior("Normal", dims=("date", "country"))},
        time_varying_intercept=True,
    )
    X = df.drop(columns=[target_column])
    y = df[target_column]
    mmm.build_model(X, y)
    assert mmm.model["intercept_baseline"].dims == ("date", "country")
    assert mmm.model["intercept_contribution"].dims == ("date", "country")
    coords = mmm.model.coords
    assert mmm.model["intercept_contribution"].eval(mode="FAST_COMPILE").shape == (
        len(coords["date"]),
        len(coords["country"]),
    )


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(
            [
                "date",
            ],
            id="hsgp-dims=date",
        ),
        pytest.param(["date", "channel"], id="hsgp-dims=date,channel"),
    ],
)
def test_time_varying_media_with_custom_hsgp_single_dim_save_load(
    single_dim_data, hsgp_dims, tmp_path
):
    """
    Ensure saved MMM with HSGP instance passed to time_varying_media can .save() and .load() (single-dim).
    """
    X, y = single_dim_data

    data = {
        "m": 72,
        "X_mid": 6.5,
        "dims": hsgp_dims,
        "transform": None,
        "demeaned_basis": False,
        "ls": {
            "dist": "Weibull",
            "kwargs": {"alpha": 0.5, "beta": 90.08328710020781},
            "transform": "reciprocal",
        },
        "eta": {"dist": "Exponential", "kwargs": {"lam": 2.995732273553991}},
        "L": 41.6,
        "centered": False,
        "drop_first": True,
        "cov_func": CovFunc.ExpQuad,
    }

    hsgp = SoftPlusHSGP.from_dict(data.copy())  # .from_dict() modifies data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=hsgp,
    )

    mmm.fit(X, y)

    file = tmp_path / "test_hsgp_media.nc"
    mmm.save(file)
    loaded = MMM.load(file)

    loaded_dict = loaded.time_varying_media.to_dict()
    loaded_dict.pop("__type__", None)
    expected = {**data, "dims": tuple(data["dims"])}
    assert loaded_dict == expected


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(
            [
                "date",
            ],
            id="hsgp-dims=date",
        ),
    ],
)
def test_time_varying_intercept_with_custom_hsgp_single_dim_save_load(
    single_dim_data, hsgp_dims, tmp_path
):
    """
    Ensure MMM with an HSGP instance passed to time_varying_intercept can .save() and .load() (single-dim).
    """
    X, y = single_dim_data

    data = {
        "m": 72,
        "X_mid": 6.5,
        "dims": hsgp_dims,
        "transform": None,
        "demeaned_basis": False,
        "ls": {
            "dist": "Weibull",
            "kwargs": {"alpha": 0.5, "beta": 90.08328710020781},
            "transform": "reciprocal",
        },
        "eta": {"dist": "Exponential", "kwargs": {"lam": 2.995732273553991}},
        "L": 41.6,
        "centered": False,
        "drop_first": True,
        "cov_func": CovFunc.ExpQuad,
    }

    hsgp = SoftPlusHSGP.from_dict(data.copy())  # .from_dict() modifies data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp,
    )

    mmm.fit(X, y)

    file = tmp_path / "test_hsgp_intercept.nc"
    mmm.save(file)
    loaded = MMM.load(file)

    loaded_dict = loaded.time_varying_intercept.to_dict()
    loaded_dict.pop("__type__", None)
    expected = {**data, "dims": tuple(data["dims"])}
    assert loaded_dict == expected


@pytest.mark.parametrize(
    "hsgp_dims",
    [
        pytest.param(["date", "country"], id="hsgp-dims=date,country"),
        pytest.param(
            ["date", "country", "channel"], id="hsgp-dims=date,country,channel"
        ),
    ],
)
def test_time_varying_media_with_custom_hsgp_multi_dim_save_load(
    df, target_column, hsgp_dims, tmp_path
):
    """
    Ensure MMM with an HSGP instance passed to time_varying_media can .save() and .load() (multi-dim).
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    data = {
        "m": 28,
        "X_mid": 2.5,
        "dims": hsgp_dims,
        "transform": None,
        "demeaned_basis": False,
        "ls": {
            "dist": "Weibull",
            "kwargs": {"alpha": 0.5, "beta": 90.08328710020781},
            "transform": "reciprocal",
        },
        "eta": {"dist": "Exponential", "kwargs": {"lam": 2.995732273553991}},
        "L": 16.0,
        "centered": False,
        "drop_first": True,
        "cov_func": CovFunc.ExpQuad,
    }
    hsgp = SoftPlusHSGP.from_dict(data.copy())  # .from_dict() modifies data

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        target_column=target_column,
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=hsgp,
    )
    mmm.fit(X, y)

    file = tmp_path / "test_hsgp_intercept_multi_dim.nc"
    mmm.save(file)
    loaded = MMM.load(file)

    loaded_dict = loaded.time_varying_media.to_dict()
    loaded_dict.pop("__type__", None)
    expected = {**data, "dims": tuple(data["dims"])}
    assert loaded_dict == expected


def test_sample_posterior_predictive_no_overlap_with_include_last_observations(
    single_dim_data, mock_pymc_sample
):
    """
    Test that include_last_observations=True works correctly when there's no date overlap.
    """
    X, y = single_dim_data
    X_train = X.iloc[:-5]
    X_new = X.iloc[-5:]  # Non-overlapping future dates
    y_train = y.iloc[:-5]

    # Build and fit the model
    adstock = GeometricAdstock(l_max=2)
    saturation = LogisticSaturation()

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=adstock,
        saturation=saturation,
    )

    mmm.build_model(X_train, y_train)
    mmm.fit(X_train, y_train, draws=200, tune=100, chains=1, random_seed=123)

    # This should work fine since dates don't overlap
    try:
        result = mmm.sample_posterior_predictive(
            X_new,  # Non-overlapping dates
            include_last_observations=True,  # Should work fine
            extend_idata=False,
            random_seed=123,
        )

        # Verify that the result includes the expected dates
        # (should be l_max training dates + new prediction dates, then sliced to remove l_max)
        expected_dates = X_new["date"].values
        np.testing.assert_array_equal(result.coords["date"].values, expected_dates)

    except ValueError as e:
        pytest.fail(f"Unexpected error when using non-overlapping dates: {e}")


@pytest.fixture
def df_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start_date": ["2025-01-01", "2024-12-25"],
            "end_date": ["2025-01-02", "2024-12-31"],
            "name": ["New Years", "Christmas Holiday"],
        }
    ).assign(random_column="random_value", another_extra_column="extra_value")


@pytest.fixture
def mock_mmm():
    coords = {"date": pd.date_range("2023-01-01", periods=7)}
    model = pm.Model(coords=coords)

    class MMM:
        pass

    mmm = MMM()
    mmm.model = model
    mmm.dims = ()

    return mmm


@pytest.fixture
def create_event_effect() -> Callable[[str], EventEffect]:
    def create(
        prefix: str = "holiday",
        sigma_dims: str | None = None,
        effect_size: Prior | None = None,
        dims: tuple[str] | str | None = None,
    ):
        basis = GaussianBasis()
        return EventEffect(
            basis=basis,
            effect_size=Prior("Normal"),
            dims=dims or (prefix,),
        )

    return create


@pytest.fixture
def event_effect(create_event_effect) -> EventEffect:
    return create_event_effect()


def test_create_effect_mu_effect(
    mock_mmm,
    df_events,
    event_effect,
) -> None:
    effect = EventAdditiveEffect(
        df_events=df_events,
        prefix="holiday",
        effect=event_effect,
    )

    with mock_mmm.model:
        effect.create_data(mock_mmm)

    assert mock_mmm.model.coords["holiday"] == ("New Years", "Christmas Holiday")

    for named_var in ["days", "holiday_start_diff", "holiday_end_diff"]:
        assert named_var in mock_mmm.model.named_vars

    with mock_mmm.model:
        mu = effect.create_effect(mock_mmm)

    assert isinstance(mu, XTensorVariable)

    for named_vars in ["holiday_sigma", "holiday_effect_size", "holiday_total_effect"]:
        assert named_vars in mock_mmm.model.named_vars

    coords = {"date": pd.date_range("2023-01-07", periods=7)}
    with pm.Model(coords=coords) as new_model:
        pm.Data("days", np.arange(7), dims="date")
        effect.set_data(None, new_model, None)  # type: ignore

    np.testing.assert_allclose(
        fast_eval(new_model["days"]),
        np.array([-725, -724, -723, -722, -721, -720, -719]),
    )


def test_mmm_with_events(
    df_events,
    create_event_effect,
    mmm,
    df,
    target_column,
    mock_pymc_sample,
) -> None:
    mmm.add_events(
        df_events,
        prefix="holiday",
        effect=create_event_effect(prefix="holiday"),
    )
    assert len(mmm.mu_effects) == 1

    df_events_with_country = df_events.copy()
    df_events_with_country["country"] = "A"
    mmm.add_events(
        df_events_with_country,
        prefix="another_event_type",
        effect=create_event_effect(
            prefix="another_event_type", dims=("country", "another_event_type")
        ),
    )
    assert len(mmm.mu_effects) == 2

    X = df.drop(columns=[target_column])
    y = df[target_column]
    mmm.build_model(X, y)

    seed = sum(map(ord, "Adding events"))
    random_seed = np.random.default_rng(seed)

    mmm.fit(X, y, random_seed=random_seed)

    assert "holiday_total_effect" in mmm.posterior
    assert "another_event_type_total_effect" in mmm.posterior
    # Each effect names the contribution it registered (#3357)
    for effect in mmm.mu_effects:
        assert effect.contribution_var_name in mmm.posterior

    # Events are not downstream of the channel data, so the default objective
    # does not warn that a mu_effect carries media response
    start_date = X["date"].max() + pd.Timedelta(weeks=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*routes part of the media response")
        mmm.budget_optimizer(start_date, start_date + pd.Timedelta(weeks=2))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*was not found in the posterior")
        decomposition = mmm.compute_counterfactual_contributions_dataset()
    assert {"holiday_total_effect", "another_event_type_total_effect"} <= set(
        decomposition.data_vars
    )
    # Under the identity link the parts add up to the linear predictor
    total = decomposition.to_dataarray().sum("variable")
    expected = mmm.posterior["mu"] * mmm.idata.constant_data["target_scale"]
    xr.testing.assert_allclose(total.transpose(*expected.dims), expected)

    kwargs = dict(
        extend_idata=False,
        var_names=["holiday_total_effect", "another_event_type_total_effect"],
        random_seed=random_seed,
    )

    in_sample = mmm.sample_posterior_predictive(X, **kwargs)
    np.testing.assert_array_equal(
        in_sample.coords["date"].to_numpy(),
        X["date"].unique(),
    )

    X_new = X.copy()
    diff = (X_new["date"].max() - X_new["date"].min()).days + 7
    X_new["date"] += pd.Timedelta(days=diff)

    out_of_sample = mmm.sample_posterior_predictive(X_new, **kwargs)

    np.testing.assert_array_equal(
        out_of_sample.coords["date"].to_numpy(),
        X_new["date"].unique(),
    )

    less_effect_for_out_of_sample = np.abs(in_sample.sum()) > np.abs(
        out_of_sample.sum()
    )

    assert less_effect_for_out_of_sample.to_pandas().all()


@pytest.mark.parametrize(
    "basis_factory, expected_zero",
    [
        pytest.param(lambda: GaussianBasis(), False, id="gaussian"),
        pytest.param(
            lambda: HalfGaussianBasis(mode="after", include_event=True),
            False,
            id="halfgaussian-after",
        ),
        pytest.param(
            lambda: HalfGaussianBasis(mode="before", include_event=True),
            True,
            id="halfgaussian-before",
        ),
    ],
)
def test_mmm_with_events_bases(
    df_events, mmm, df, basis_factory, expected_zero, target_column
):
    basis = basis_factory()
    effect = EventEffect(basis=basis, effect_size=Prior("Normal"), dims=("holiday",))

    mmm.add_events(
        df_events=df_events,
        prefix="holiday",
        effect=effect,
    )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    mmm.build_model(X, y)
    mmm.sample_prior_predictive(X, y)  # type: ignore

    da = mmm.prior["holiday_total_effect"]
    assert "date" in da.dims

    if expected_zero:
        np.testing.assert_allclose(da, 0)
    else:
        assert np.any(np.abs(da.values) > 0)


def test_root_saturation_mmm_has_a_finite_logp_at_the_initial_point(
    simple_mmm_data,
) -> None:
    """Check that an MMM with RootSaturation has a finite logp and gradient.

    The adstocked input reaching the saturation is ``("channel", "date")``, so
    this exercises a per-channel ``alpha`` against a channel-first input.
    """
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=RootSaturation(),
    )
    mmm.build_model(simple_mmm_data["X"], simple_mmm_data["y"])
    point = mmm.model.initial_point()

    assert np.isfinite(mmm.model.compile_logp()(point))
    assert np.all(np.isfinite(mmm.model.compile_dlogp()(point)))


@pytest.mark.parametrize(
    "adstock, saturation, dims",
    [
        pytest.param(
            GeometricAdstock(l_max=2).set_dims_for_all_priors("country"),
            LogisticSaturation(),
            (),
            id="adstock",
        ),
        pytest.param(
            GeometricAdstock(l_max=2),
            LogisticSaturation().set_dims_for_all_priors("country"),
            (),
            id="saturation",
        ),
        pytest.param(
            GeometricAdstock(l_max=2).set_dims_for_all_priors("media"),
            LogisticSaturation(),
            (),
            id="adstock-wrong-media",
        ),
        pytest.param(
            GeometricAdstock(l_max=2),
            LogisticSaturation().set_dims_for_all_priors("media"),
            (),
            id="saturation-wrong-media",
        ),
        pytest.param(
            GeometricAdstock(l_max=2),
            LogisticSaturation().set_dims_for_all_priors(("media", "product")),
            ("country",),
            id="wrong-extra-dim",
        ),
    ],
)
def test_check_for_incompatible_dims(adstock, saturation, dims) -> None:
    kwargs = dict(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
    )
    with pytest.raises(ValueError):
        MMM(
            adstock=adstock,
            saturation=saturation,
            dims=dims,
            **kwargs,  # type: ignore
        )


@pytest.mark.parametrize("method", ["mean", "max"])
def test_different_target_scaling(method, multi_dim_data, mock_pymc_sample) -> None:
    X, y = multi_dim_data
    scaling = {"target": {"method": method, "dims": ()}}
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    assert mmm.scaling.target == DataDerivedScaling(method=method, dims=())
    mmm.fit(X, y)
    assert mmm.xarray_dataset._target.dims == ("date", "country")
    assert mmm.scalers._target.dims == ("country",)

    def max_abs(df: pd.DataFrame) -> pd.DataFrame:
        return df.div(df.max())

    def mean(df: pd.DataFrame) -> pd.DataFrame:
        return df.div(df.mean())

    normalization = {"mean": mean, "max": max_abs}[method]

    actual = mmm.target_data_scaled.eval()
    expected = (
        mmm.xarray_dataset._target.to_series()
        .unstack("country")
        .pipe(normalization)
        .values
    )

    np.testing.assert_allclose(actual, expected)


def test_target_scaling_raises() -> None:
    scaling = {"target": {"method": "mean", "dims": ("country",)}}
    match = r"Target scaling dims"
    with pytest.raises(ValueError, match=match):
        MMM(
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            scaling=scaling,
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2", "channel_3"],
        )


@pytest.mark.parametrize("dims", [(), ("country",)], ids=["country-level", "global"])
def test_target_scaling_and_contributions(
    multi_dim_data,
    dims,
    mock_pymc_sample,
) -> None:
    X, y = multi_dim_data

    scaling = {"target": {"method": "mean", "dims": dims}}
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )

    var_names = ["channel_contribution", "intercept_contribution", "y"]
    mmm.build_model(X, y)
    mmm.add_original_scale_contribution_variable(var=var_names)

    for var in var_names:
        new_var_name = f"{var}_original_scale"
        assert new_var_name in mmm.model.named_vars

    try:
        mmm.fit(X, y)
    except Exception as e:
        pytest.fail(f"Unexpected error: {e}")


@pytest.mark.parametrize(
    "dims, expected_dims",
    [
        ((), ("country", "channel")),
        (("country",), ("channel",)),
        (("channel",), ("country",)),
    ],
    ids=["country-channel", "country", "channel"],
)
def test_channel_scaling(multi_dim_data, dims, expected_dims, mock_pymc_sample) -> None:
    X, y = multi_dim_data

    scaling = {"channel": {"method": "mean", "dims": dims}}
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )

    mmm.fit(X, y)

    assert mmm.scalers._channel.dims == expected_dims


def test_scaling_dict_doesnt_mutate() -> None:
    scaling = {}
    dims = ("country",)
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=dims,
    )

    assert scaling == {}
    assert mmm.scaling == Scaling(
        target=DataDerivedScaling(method="max", dims=dims),
        channel=DataDerivedScaling(method="max", dims=dims),
    )


def test_fixed_scaling_scalar(multi_dim_data) -> None:
    """Fixed scalar scaling produces a uniform scaler across all levels."""
    X, y = multi_dim_data

    fixed_channel = 5_000.0
    fixed_target = 25_000.0

    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=fixed_target),
        channel=FixedScaling(dims=("country",), value=fixed_channel),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)

    assert float(mmm.scalers._target) == fixed_target
    assert float(mmm.scalers._channel) == fixed_channel


def test_fixed_scaling_per_country(multi_dim_data) -> None:
    """Per-country fixed scaling assigns different target values per level."""
    X, y = multi_dim_data

    target_values = {"Venezuela": 10_000, "Colombia": 20_000, "Chile": 30_000}

    scaling = Scaling(
        target=FixedScaling(dims=(), value=target_values),
        channel=FixedScaling(dims=("country",), value=5_000.0),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)

    for country in ["Venezuela", "Colombia", "Chile"]:
        assert float(mmm.scalers._target.sel(country=country)) == target_values[country]
    assert float(mmm.scalers._channel) == 5_000.0


def test_fixed_scaling_per_channel(multi_dim_data) -> None:
    """Per-channel fixed scaling assigns different values per channel."""
    X, y = multi_dim_data

    channel_values = {
        "channel_1": 1_000,
        "channel_2": 2_000,
        "channel_3": 3_000,
    }

    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(dims=("country",), value=channel_values),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)

    for ch in ["channel_1", "channel_2", "channel_3"]:
        assert float(mmm.scalers._channel.sel(channel=ch)) == channel_values[ch]
    assert float(mmm.scalers._target) == 25_000.0


def test_fixed_scaling_stable_across_data_changes(multi_dim_data) -> None:
    """Fixed scales are the same regardless of the data distribution."""
    X, y = multi_dim_data
    fixed_target = 42_000.0
    fixed_channel = 7_000.0

    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=fixed_target),
        channel=FixedScaling(dims=("country",), value=fixed_channel),
    )

    mmm1 = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm1.build_model(X, y)

    X_shifted = X.copy()
    X_shifted["channel_1"] = X_shifted["channel_1"] * 10
    y_shifted = y * 3

    mmm2 = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm2.build_model(X_shifted, y_shifted)

    np.testing.assert_equal(mmm1.scalers._target.values, mmm2.scalers._target.values)
    np.testing.assert_equal(mmm1.scalers._channel.values, mmm2.scalers._channel.values)


def test_fixed_scaling_dict_wrong_remaining_dims(multi_dim_data) -> None:
    """Dict-valued fixed scaling with multiple remaining dims is rejected."""
    X, y = multi_dim_data

    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(
            dims=(),
            value={"channel_1": 1_000, "channel_2": 2_000, "channel_3": 3_000},
        ),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    with pytest.raises(ValueError, match=r"exactly one remaining dimension.*DataArray"):
        mmm.build_model(X, y)


def test_fixed_scaling_dataarray_broadcasts_country_only(multi_dim_data) -> None:
    """Per-country fixed media scale broadcasts over channel (e.g. population)."""
    X, y = multi_dim_data
    countries = ["Venezuela", "Colombia", "Chile"]
    da = xr.DataArray(
        [1_000.0, 2_000.0, 3_000.0],
        dims="country",
        coords={"country": countries},
    )
    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(dims=(), value=da),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)
    for cty in countries:
        for ch in ["channel_1", "channel_2", "channel_3"]:
            assert float(mmm.scalers._channel.sel(country=cty, channel=ch)) == float(
                da.sel(country=cty)
            )


def _model_scale_by_label(mmm: MMM, name: str) -> xr.DataArray:
    """Label the values the model registered for ``name`` with the model's coords."""
    dims = mmm.model.named_vars_to_dims.get(name, ())
    return xr.DataArray(
        mmm.model[name].get_value(),
        dims=dims,
        coords={dim: list(mmm.model.coords[dim]) for dim in dims},
    )


@pytest.mark.parametrize(
    "data_fixture, dims, variable, channel_columns, make_value",
    [
        pytest.param(
            "multi_dim_data",
            ("country",),
            "target",
            ["channel_1", "channel_2", "channel_3"],
            lambda: xr.DataArray(
                [10_000.0, 20_000.0, 30_000.0],
                dims="country",
                coords={"country": ["Venezuela", "Colombia", "Chile"]},
            ),
            id="target-country-unsorted",
        ),
        pytest.param(
            "multi_dim_data",
            ("country",),
            "target",
            ["channel_1", "channel_2", "channel_3"],
            lambda: xr.DataArray(
                [30_000.0, 40_000.0, 10_000.0, 20_000.0],
                dims="country",
                coords={"country": ["Chile", "Peru", "Venezuela", "Colombia"]},
            ),
            id="target-country-extra-label-ignored",
        ),
        pytest.param(
            "single_dim_data",
            (),
            "channel",
            ["channel_1", "channel_2", "channel_3"],
            lambda: xr.DataArray(
                [3_000.0, 2_000.0, 1_000.0],
                dims="channel",
                coords={"channel": ["channel_3", "channel_2", "channel_1"]},
            ),
            id="national-channel-reversed",
        ),
        pytest.param(
            "multi_dim_data",
            ("country",),
            "channel",
            ["channel_1", "channel_2", "channel_3"],
            lambda: xr.DataArray(
                np.arange(9, dtype=float).reshape(3, 3) + 100.0,
                dims=("channel", "country"),
                coords={
                    "channel": ["channel_2", "channel_3", "channel_1"],
                    "country": ["Venezuela", "Chile", "Colombia"],
                },
            ),
            id="channel-country-grid-transposed-and-shuffled",
        ),
        pytest.param(
            "multi_dim_data",
            ("country",),
            "channel",
            ["channel_2", "channel_1", "channel_3"],
            lambda: (
                FixedScaling.from_long_dataframe(
                    dims=(),
                    df=pd.DataFrame(
                        {
                            "country": np.repeat(["Venezuela", "Colombia", "Chile"], 3),
                            "channel": ["channel_2", "channel_1", "channel_3"] * 3,
                            "scale": 100.0 * np.arange(1, 10),
                        }
                    ),
                    value_col="scale",
                    dim_cols=["country", "channel"],
                ).value
            ),
            id="from-long-dataframe-channel-columns-order",
        ),
    ],
)
def test_fixed_scaling_dataarray_model_uses_scale_by_label(
    request, data_fixture, dims, variable, channel_columns, make_value
) -> None:
    """The model divides each cell by the user's scale for that cell's labels.

    Regression test for issue #3223: a DataArray-valued FixedScaling whose
    label or dimension order differs from the model's coordinates was applied
    by position, so cells received each other's scale.  The scale stored on
    ``mmm.scalers``, which ``get_scales_as_xarray`` and the lift-test scaling
    read, has to match by label as well.
    """
    X, y = request.getfixturevalue(data_fixture)
    value = make_value()
    fixed = FixedScaling(dims=(), value=value)
    scalar = FixedScaling(dims=dims, value=5_000.0)
    scaling = (
        Scaling(target=fixed, channel=scalar)
        if variable == "target"
        else Scaling(target=scalar, channel=fixed)
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=channel_columns,
        dims=dims,
    )
    mmm.build_model(X, y)

    for got in (
        _model_scale_by_label(mmm, f"{variable}_scale"),
        mmm.scalers[f"_{variable}"],
    ):
        expected = (
            value.sel({dim: got.coords[dim].values for dim in value.dims})
            .broadcast_like(got)
            .transpose(*got.dims)
        )
        np.testing.assert_allclose(got.values, expected.values)


@pytest.mark.parametrize(
    "make_value, match",
    [
        pytest.param(
            lambda: xr.DataArray(
                [1_000.0, 2_000.0],
                dims="country",
                coords={"country": ["Venezuela", "Colombia"]},
            ),
            r"missing[^.]*'Chile'",
            id="missing",
        ),
        pytest.param(
            lambda: xr.DataArray(
                [500.0],
                dims="country",
                coords={"country": ["NowhereLand"]},
            ),
            r"missing[^.]*'Chile'[^.]*'Colombia'[^.]*'Venezuela'",
            id="unknown-only",
        ),
        pytest.param(
            lambda: xr.DataArray(
                [1_000.0, 2_000.0, 3_000.0, 4_000.0],
                dims="country",
                coords={"country": ["Venezuela", "Colombia", "Chile", "Chile"]},
            ),
            "duplicate",
            id="duplicate",
        ),
        pytest.param(
            lambda: xr.DataArray([1_000.0, 2_000.0, 3_000.0], dims="country"),
            "coordinate",
            id="unlabeled",
        ),
    ],
)
def test_fixed_scaling_dataarray_invalid_labels_raise(
    multi_dim_data, make_value, match
) -> None:
    """A DataArray scale that cannot be matched to the model by label fails clearly."""
    X, y = multi_dim_data
    scaling = Scaling(
        target=FixedScaling(dims=(), value=make_value()),
        channel=FixedScaling(dims=("country",), value=5_000.0),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    with pytest.raises(ValueError, match=match):
        mmm.build_model(X, y)


def test_fixed_scaling_target_dict_missing_country(multi_dim_data) -> None:
    """Target fixed dict keys must match panel coordinates (checked at build)."""
    X, y = multi_dim_data
    scaling = Scaling(
        target=FixedScaling(
            dims=(),
            value={"Venezuela": 10_000.0, "Colombia": 20_000.0},
        ),
        channel=FixedScaling(dims=("country",), value=5_000.0),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    with pytest.raises(ValueError, match=r"missing keys.*Chile"):
        mmm.build_model(X, y)


@pytest.fixture
def two_panel_dim_data():
    """Minimal panel with country and product dimensions."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=3)
    countries = ["A", "B"]
    products = ["P1", "P2"]
    rows = []
    for d in dates:
        for c in countries:
            for p in products:
                rows.append(
                    {
                        "date": d,
                        "country": c,
                        "product": p,
                        "ch1": float(rng.integers(50, 150)),
                        "ch2": float(rng.integers(50, 150)),
                    }
                )
    X = pd.DataFrame(rows)
    y = pd.Series(rng.random(len(X)) * 500 + 100, name="target")
    return X, y


def test_fixed_scaling_dataarray_three_dims_country_product_channel(
    two_panel_dim_data,
) -> None:
    """Fixed channel scale indexed by country × product × channel."""
    X, y = two_panel_dim_data
    countries = ["A", "B"]
    products = ["P1", "P2"]
    channels = ["ch1", "ch2"]
    rng = np.random.default_rng(0)
    vals = rng.random((2, 2, 2)) * 500 + 100.0
    da = xr.DataArray(
        vals,
        dims=("country", "product", "channel"),
        coords={"country": countries, "product": products, "channel": channels},
    )
    scaling = Scaling(
        target=FixedScaling(dims=("country", "product"), value=50_000.0),
        channel=FixedScaling(dims=(), value=da),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=channels,
        dims=("country", "product"),
    )
    mmm.build_model(X, y)
    np.testing.assert_allclose(
        mmm.scalers._channel.values,
        da.broadcast_like(mmm.scalers._channel).values,
    )


def test_multidimensional_fixed_scaling_dataarray_idata_roundtrip(
    multi_dim_data,
) -> None:
    """A DataArray-valued FixedScaling survives the idata attrs round-trip.

    Distinct values per cell and unsorted labels, so a model built from the
    restored scaling must match by label rather than by position.
    """
    X, y = multi_dim_data
    countries = ["Chile", "Venezuela", "Colombia"]
    channels = ["channel_3", "channel_1", "channel_2"]
    da = xr.DataArray(
        100.0 * np.arange(1, 10, dtype=float).reshape(3, 3),
        dims=("country", "channel"),
        coords={"country": countries, "channel": channels},
    )
    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(dims=(), value=da),
    )
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=scaling,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)
    attrs = mmm.create_idata_attrs()
    kwargs = MMM.attrs_to_init_kwargs(attrs)
    restored = kwargs["scaling"]
    assert isinstance(restored.channel, FixedScaling)
    assert isinstance(restored.channel.value, xr.DataArray)
    xr.testing.assert_equal(restored.channel.value, da)

    loaded = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=restored,
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    loaded.build_model(X, y)
    used = _model_scale_by_label(loaded, "channel_scale")
    expected = da.sel(
        country=used.coords["country"].values, channel=used.coords["channel"].values
    ).transpose(*used.dims)
    np.testing.assert_allclose(used.values, expected.values)


def test_fixed_scaling_dict_missing_key(multi_dim_data) -> None:
    """Missing labels in a dict-valued fixed scale raise at init, not build_model."""
    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(
            dims=("country",),
            value={"channel_1": 1_000, "channel_2": 2_000},
        ),
    )
    with pytest.raises(ValueError, match=r"missing keys.*channel_3"):
        MMM(
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            scaling=scaling,
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            dims=("country",),
        )


def test_fixed_scaling_dict_extra_key(multi_dim_data) -> None:
    """Extra labels in a dict-valued fixed scale raise at init, not build_model."""
    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=25_000.0),
        channel=FixedScaling(
            dims=("country",),
            value={
                "channel_1": 1_000,
                "channel_2": 2_000,
                "channel_3": 3_000,
                "channel_99": 9_000,
            },
        ),
    )
    with pytest.raises(ValueError, match=r"unexpected keys.*channel_99"):
        MMM(
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            scaling=scaling,
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            dims=("country",),
        )


def test_multidimensional_budget_optimizer_wrapper(fit_mmm, mock_pymc_sample):
    """Test the BudgetOptimizerWrapper functionality."""
    start_date = "2025-01-01"
    end_date = "2025-01-31"

    # Create the wrapper
    optimizer = BudgetOptimizerWrapper(
        model=fit_mmm, start_date=start_date, end_date=end_date
    )

    # Test basic attributes
    assert hasattr(optimizer, "model_class")
    assert hasattr(optimizer, "zero_data")
    assert hasattr(optimizer, "num_periods")
    assert optimizer.model_class == fit_mmm

    # Test attribute delegation
    assert optimizer.date_column == fit_mmm.date_column
    assert optimizer.channel_columns == fit_mmm.channel_columns
    assert optimizer.dims == fit_mmm.dims

    fit_mmm.plot_suite = "new"
    from pymc_marketing.mmm.summary import BudgetSummaryFactory

    assert optimizer.summary is BudgetSummaryFactory

    # Create a budget bounds DataArray
    budget = 1000
    countries = fit_mmm.xarray_dataset.country.values
    channels = fit_mmm.channel_columns
    budget_bounds = xr.DataArray(
        np.array([[[0, budget]] * len(channels)] * len(countries)),
        coords=[countries, channels, ["low", "high"]],
        dims=["country", "channel", "bound"],
    )

    # Run a real optimization
    allocation_xarray, scipy_opt_result = optimizer.optimize_budget(
        budget=budget, budget_bounds=budget_bounds
    )

    # Check the results
    assert set(allocation_xarray.dims) == set(
        (*fit_mmm.dims, "channel")
    )  # Check dims excluding 'date'
    assert allocation_xarray.shape == (
        len(countries),
        len(channels),
    )  # Check shape based on dims
    assert isinstance(scipy_opt_result, OptimizeResult)


@pytest.fixture
def df_lift_test() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "channel": ["channel_1", "channel_1"],
            "country": ["Venezuela", "Colombia"],
            "x": [1, 2],
            "delta_x": [1, 1],
            "delta_y": [1, 1],
            "sigma": [1, 1],
            "date": pd.to_datetime(["2023-01-02", "2023-01-04"]),
        }
    )


@pytest.mark.parametrize(
    "saturation_dims",
    [
        pytest.param((), id="scalar"),
        pytest.param(("channel",), id="vector"),
        pytest.param(("country", "channel"), id="matrix"),
    ],
)
@pytest.mark.parametrize(
    "target_scaling_dims",
    [
        pytest.param(("country",), id="through-country (default)"),
        pytest.param((), id="by-country"),
    ],
)
@pytest.mark.parametrize(
    "channel_scaling_dims",
    [
        pytest.param(("country",), id="through-country (default)"),
        pytest.param((), id="by-country"),
    ],
)
def test_add_lift_test_measurements(
    multi_dim_data,
    df_lift_test,
    saturation_dims,
    target_scaling_dims,
    channel_scaling_dims,
    mock_pymc_sample,
) -> None:
    X, y = multi_dim_data
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation().set_dims_for_all_priors(dims=saturation_dims),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        scaling=Scaling(
            channel=DataDerivedScaling(method="max", dims=channel_scaling_dims),
            target=DataDerivedScaling(method="max", dims=target_scaling_dims),
        ),
        dims=("country",),
    )
    mmm.build_model(X, y)

    name = "lift_measurements"
    assert name not in mmm.model

    mmm.add_lift_test_measurements(
        df_lift_test,
        name=name,
    )

    assert name in mmm.model

    try:
        mmm.fit(X, y)
    except Exception as e:
        pytest.fail(f"Sampling failed with error: {e}")


def test_add_lift_test_measurements_accepts_noisy_signed_estimate() -> None:
    X = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=12, freq="W"),
            "channel_1": np.arange(1, 13, dtype=float),
            "channel_2": np.arange(12, 0, -1, dtype=float),
        }
    )
    y = pd.Series(np.arange(20, 32, dtype=float), name="target")
    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="target",
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(X, y)

    mmm.add_lift_test_measurements(
        pd.DataFrame(
            {
                "channel": ["channel_1"],
                "x": [2.0],
                "delta_x": [1.0],
                "delta_y": [-0.5],
                "sigma": [0.5],
            }
        )
    )

    observed = mmm.model.rvs_to_values[mmm.model["lift_measurements"]].eval()
    assert observed.item() < 0
    assert np.isfinite(
        mmm.model.compile_logp(vars=[mmm.model["lift_measurements"]])(
            mmm.model.initial_point()
        )
    )
    assert "lift_measurements_model_estimated_lift" in mmm.model


def test_lift_calibration_metadata_preserves_small_sigma_before_fit(
    mmm: MMM, df, target_column
) -> None:
    X = df.drop(columns=[target_column])
    mmm.build_model(X, df[target_column])
    calibration = pd.DataFrame(
        {
            "country": ["A"],
            "channel": ["C1"],
            "x": [1.0],
            "delta_x": [1.0],
            "delta_y": [0.123456789012345],
            "sigma": [3.3e-11],
            "test_month": pd.period_range("2025-01", periods=1, freq="M"),
        }
    )
    mmm.add_lift_test_measurements(calibration)
    saved = json.loads(mmm.create_idata_attrs()["lift_test_calibrations"])[0]
    restored = pd.read_json(
        io.StringIO(saved["data"]), orient="split", precise_float=True
    )
    assert saved["format_version"] == 1
    assert "test_month" not in restored
    assert restored["delta_y"].iloc[0] == pytest.approx(0.123456789012345, abs=1e-15)
    assert restored["sigma"].iloc[0] == pytest.approx(3.3e-11, rel=1e-12)


def test_unserializable_lift_date_fails_before_graph_changes(
    mmm: MMM, df, target_column
) -> None:
    mmm.build_model(df.drop(columns=[target_column]), df[target_column])
    calibration = pd.DataFrame(
        {
            "country": ["A"],
            "channel": ["C1"],
            "x": [1.0],
            "delta_x": [1.0],
            "delta_y": [0.2],
            "sigma": [0.5],
            "date": pd.period_range("2025-01", periods=1, freq="M"),
        }
    )
    initial_vars = set(mmm.model.named_vars)
    # pandas refuses the Period column in to_json: before 3.1 with an
    # OverflowError, from 3.1 with a ValueError.
    with pytest.raises(
        (OverflowError, ValueError),
        match=r"Maximum recursion level|Unable to serialize object to JSON",
    ):
        mmm.add_lift_test_measurements(calibration)
    assert set(mmm.model.named_vars) == initial_vars
    assert mmm._lift_test_calibrations == []


def _mmm_for_calibration(
    model_config: dict | None = None,
    link: str = "log",
    mu_effects: tuple[MuEffect, ...] = (),
    **mmm_kwargs,
) -> tuple[MMM, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(3128)
    n = 12
    dates = pd.date_range("2025-01-05", periods=n, freq="W")
    X = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "geo": geo,
                    "C1": rng.uniform(50, 150, n),
                    "C2": rng.uniform(20, 80, n),
                }
            )
            for geo in ("a", "b")
        ],
        ignore_index=True,
    )
    y = pd.Series(rng.uniform(500, 900, 2 * n), name="y")
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("geo",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        link=link,
        model_config=model_config,
        **mmm_kwargs,
    )
    for effect in mu_effects:
        mmm.add_mu_effect(effect)
    mmm.build_model(X, y)
    return mmm, X, y


def _roas_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "channel": ["C1", "C2", "C1"],
            "geo": ["a", "a", "b"],
            "roas": [2.0, 3.0, 1.5],
            "sigma": [0.5, 0.5, 0.4],
        }
    )


def _steady_state_rows(**columns) -> pd.DataFrame:
    """Lift tests at dates past the ``l_max=2`` warm-up of ``_mmm_for_calibration``."""
    dates = pd.date_range("2025-01-05", periods=12, freq="W")
    return pd.DataFrame(
        {
            "channel": ["C1", "C2", "C1", "C2"],
            "geo": ["a", "b", "b", "a"],
            "date": dates[[3, 5, 6, 11]],
            "x": [100.0, 40.0, 80.0, 50.0],
            "delta_x": [50.0, 20.0, -30.0, 10.0],
            "delta_y": [30.0, 10.0, -15.0, 5.0],
            "sigma": [10.0, 5.0, 8.0, 5.0],
            **columns,
        }
    )


def _lognormal(sigma_dims=("geo",)) -> Prior:
    return Prior(
        "LogNormal",
        sigma=Prior("HalfNormal", sigma=0.5, dims=sigma_dims),
        dims=("date", "geo"),
    )


@pytest.mark.parametrize(
    ("central_tendency", "sigma_dims", "mmm_kwargs"),
    [
        pytest.param("median", ("geo",), {}, id="median"),
        pytest.param("mean", ("geo",), {}, id="mean"),
        pytest.param("mean", ("date", "geo"), {}, id="mean-date-varying-sigma"),
        pytest.param(
            "mean", ("geo",), {"time_varying_media": True}, id="time-varying-media"
        ),
        pytest.param(
            "mean",
            ("geo",),
            {"scaling": {"target": {"method": "max", "dims": ()}}},
            id="target-scale-per-geo",
        ),
    ],
)
def test_log_link_lift_matches_spend_counterfactual(
    central_tendency, sigma_dims, mmm_kwargs
) -> None:
    """The lift is the change in the response when the spend is held at x + delta_x, not x."""
    mmm, _, _ = _mmm_for_calibration(
        model_config={"likelihood": _lognormal(sigma_dims)}, **mmm_kwargs
    )
    rows = _steady_state_rows()
    mmm.add_lift_test_measurements(rows, central_tendency=central_tendency)
    # Different on every date and cell, so that a value read at another one shows.
    rng = np.random.default_rng(5)
    point = {
        name: np.asarray(value) + rng.uniform(0.05, 0.4, np.shape(value))
        for name, value in mmm.model.initial_point().items()
    }
    lift, lift_original = _compile(
        mmm,
        "lift_measurements_model_estimated_lift",
        "lift_measurements_model_estimated_lift_original_scale",
    )(point)

    spend = _channel_spend(mmm)
    response = _response_under(mmm, point)
    ratio = _mean_scale_ratio(mmm, point, central_tendency)
    expected = []
    for row in rows.itertuples():
        before, after = spend.copy(), spend.copy()
        cell = {"channel": row.channel, "geo": row.geo}
        before.loc[cell] = row.x
        after.loc[cell] = row.x + row.delta_x
        change = (response(after) - response(before)) * ratio
        expected.append(float(change.sel(date=row.date, geo=row.geo)))

    np.testing.assert_allclose(lift, expected, rtol=1e-8)
    scale = mmm.scalers._target
    np.testing.assert_allclose(
        lift_original,
        [
            value * float(scale.sel(geo=geo) if "geo" in scale.dims else scale)
            for value, geo in zip(expected, rows["geo"], strict=True)
        ],
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    ("likelihood", "change", "kwargs", "error", "match"),
    [
        pytest.param(
            _lognormal(),
            lambda rows: rows.drop(columns="date"),
            {},
            KeyError,
            "'date' column is required",
            id="no-date",
        ),
        pytest.param(
            _lognormal(),
            lambda rows: rows.assign(date=rows["date"] + pd.Timedelta(weeks=52)),
            {},
            UnalignedValuesError,
            r"columns: \['date'\]",
            id="date-outside-the-model",
        ),
        pytest.param(
            Censored(_lognormal(), lower=1e-6),
            lambda rows: rows,
            {},
            ValueError,
            "wrapped likelihood",
            id="wrapped-likelihood",
        ),
        pytest.param(
            Prior("LogNormal", sigma=0.2, dims=("date", "geo")),
            lambda rows: rows,
            {},
            ValueError,
            "Give sigma a prior",
            id="fixed-sigma",
        ),
        pytest.param(
            _lognormal(),
            lambda rows: rows,
            {"central_tendency": "mode"},
            ValueError,
            "central_tendency must be",
            id="unknown-central-tendency",
        ),
    ],
)
def test_log_link_lift_refusals_leave_the_graph_unchanged(
    likelihood, change, kwargs, error, match
) -> None:
    mmm, _, _ = _mmm_for_calibration(model_config={"likelihood": likelihood})
    initial_vars = set(mmm.model.named_vars)
    initial_coords = set(mmm.model.coords)

    with pytest.raises(error, match=match):
        mmm.add_lift_test_measurements(change(_steady_state_rows()), **kwargs)

    assert set(mmm.model.named_vars) == initial_vars
    assert set(mmm.model.coords) == initial_coords
    assert mmm._lift_test_calibrations == []


@pytest.mark.parametrize(
    "likelihood",
    [
        Censored(_lognormal(), lower=1e-6),
        Prior("LogNormal", sigma=0.2, dims=("date", "geo")),
    ],
    ids=["wrapped-likelihood", "fixed-sigma"],
)
def test_log_link_median_lift_needs_no_mean_scale(likelihood) -> None:
    mmm, _, _ = _mmm_for_calibration(model_config={"likelihood": likelihood})
    mmm.add_lift_test_measurements(_steady_state_rows(), central_tendency="median")
    assert "lift_measurements" in mmm.model.named_vars


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.assign(date=rows["date"].dt.strftime("%Y-%m-%d")),
        lambda rows: rows.assign(date=rows["date"].dt.date),
        lambda rows: rows.set_axis([0, 0, 1, 1]),
    ],
    ids=["string", "datetime.date", "repeated-index"],
)
def test_log_link_lift_accepts_dates_from_a_file(change) -> None:
    rows = _steady_state_rows()
    mmm, _, _ = _mmm_for_calibration()
    mmm.add_lift_test_measurements(rows, name="expected")
    mmm.add_lift_test_measurements(change(rows), name="given")
    expected, given = _compile(
        mmm, "expected_model_estimated_lift", "given_model_estimated_lift"
    )(_shifted_point(mmm))
    np.testing.assert_array_equal(given, expected)
    first, second = mmm._lift_test_calibrations
    assert first["data"] == second["data"]


def test_lift_test_name_in_use_leaves_the_graph_unchanged() -> None:
    mmm, _, _ = _mmm_for_calibration()
    mmm.add_lift_test_measurements(_steady_state_rows())
    initial = [v.name for v in mmm.model.deterministics]
    with pytest.raises(ValueError, match="already has a variable 'lift_measurements'"):
        mmm.add_lift_test_measurements(_steady_state_rows())
    assert [v.name for v in mmm.model.deterministics] == initial
    assert len(mmm._lift_test_calibrations) == 1


def test_log_link_lift_accepts_gamma_likelihood() -> None:
    """The lift depends on the Normal intercept, and is positive all the same."""
    mmm, _, _ = _mmm_for_calibration()
    mmm.add_lift_test_measurements(
        _steady_state_rows(
            delta_x=[50.0, 20.0, 30.0, 10.0], delta_y=[30.0, 10.0, 15.0, 5.0]
        ),
        likelihood=Prior("Gamma"),
    )
    assert np.isfinite(mmm.model.compile_logp()(mmm.model.initial_point()))


@pytest.mark.parametrize("central_tendency", ["mean", "median"])
def test_identity_lift_ignores_central_tendency(central_tendency) -> None:
    """Also where the mean scale has no factor, under a wrapped likelihood."""
    likelihood = Censored(
        Prior("Normal", sigma=Prior("HalfNormal", sigma=2), dims=("date", "geo")),
        lower=0,
    )
    mmm, _, _ = _mmm_for_calibration(
        link="identity", model_config={"likelihood": likelihood}
    )
    rows = _steady_state_rows().drop(columns="date")
    mmm.add_lift_test_measurements(rows, central_tendency=central_tendency)

    point = _shifted_point(mmm)
    lift, lam, beta = _compile(
        mmm,
        "lift_measurements_model_estimated_lift",
        "saturation_lam",
        "saturation_beta",
    )(point)
    cell = {dim: xr.DataArray(rows[dim], dims="row") for dim in ("channel", "geo")}

    def of_each_row(values: xr.DataArray) -> np.ndarray:
        return values.sel({d: c for d, c in cell.items() if d in values.dims}).values

    lam, beta = (
        of_each_row(_labelled(mmm, value, mmm.model.named_vars_to_dims[name]))
        for name, value in (("saturation_lam", lam), ("saturation_beta", beta))
    )
    scale = of_each_row(mmm.scalers._channel)

    def curve(x):
        return beta * np.tanh(lam * x / scale / 2)

    np.testing.assert_allclose(
        lift, curve(rows["x"] + rows["delta_x"]) - curve(rows["x"]), rtol=1e-10
    )
    assert "central_tendency" not in mmm._lift_test_calibrations[0]


def test_log_link_lift_round_trips(mock_pymc_sample, tmp_path) -> None:
    mmm, X, y = _mmm_for_calibration()
    mmm.add_lift_test_measurements(_steady_state_rows(), central_tendency="median")
    mmm.fit(X, y)
    path = str(tmp_path / "log_lift.nc")
    mmm.save(path)

    loaded = MMM.load(path)

    assert loaded._lift_test_calibrations == mmm._lift_test_calibrations
    assert loaded._lift_test_calibrations[0]["central_tendency"] == "median"
    point = _shifted_point(mmm)
    name = "lift_measurements_model_estimated_lift"
    np.testing.assert_allclose(
        _compile(loaded, name)(point)[0], _compile(mmm, name)(point)[0]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*calibration.*")
        loaded.save(str(tmp_path / "again.nc"))


@pytest.mark.parametrize(
    ("central_tendency", "sigma_dims"),
    [
        pytest.param("mean", ("geo",), id="mean-per-geo-sigma"),
        pytest.param("mean", ("date", "geo"), id="mean-date-varying-sigma"),
        pytest.param("median", ("geo",), id="median"),
    ],
)
def test_log_link_cost_per_target_calibration_matches_incrementality(
    mock_pymc_sample, central_tendency, sigma_dims
) -> None:
    """Under link='log' the calibrated ratio is the all-time spend counterfactual.

    For a channel no ``mu_effect`` reads, removing its term from ``mu`` equals
    zeroing its spend, so every calibration row must be centred on
    ``incrementality.contribution_over_spend(frequency="all_time")`` at the same
    ``central_tendency``, draw for draw.  On the mean scale that includes the
    ``exp(sigma**2 / 2)`` factor per cell of ``y_sigma``; with a date-varying
    ``y_sigma`` the factor has to multiply the increment inside the date mean,
    which a factor applied after the mean gets wrong.
    """
    mmm, X, y = _mmm_for_calibration(
        model_config={
            "likelihood": Prior(
                "LogNormal",
                sigma=Prior("HalfNormal", sigma=0.5, dims=sigma_dims),
                dims=("date", "geo"),
            ),
        }
    )
    rows = _roas_rows()
    mmm.add_cost_per_target_calibration(
        data=X,
        calibration_data=rows,
        name_prefix="roas_calibration",
        target_column="roas",
        target_per_cost=True,
        central_tendency=central_tendency,
    )
    mmm.fit(X, y, random_seed=1)

    loglik = pm.compute_log_likelihood(
        mmm.idata.copy(),
        var_names=["roas_calibration"],
        model=mmm.model,
        progressbar=False,
    )["log_likelihood"]["roas_calibration"]
    roas = mmm.incrementality.contribution_over_spend(
        frequency="all_time", central_tendency=central_tendency
    )
    centre = roas.sel(
        channel=xr.DataArray(rows["channel"].to_numpy(), dims="row"),
        geo=xr.DataArray(rows["geo"].to_numpy(), dims="row"),
    ).transpose("chain", "draw", "row")
    expected = stats.norm.logpdf(
        rows["roas"].to_numpy(), loc=centre.values, scale=rows["sigma"].to_numpy()
    )

    np.testing.assert_allclose(loglik.values, expected, rtol=1e-8)


@pytest.mark.parametrize(
    "likelihood", [None, Prior("LogNormal")], ids=["normal", "lognormal"]
)
def test_log_link_cost_per_target_calibration_registers_increment_once(
    mock_pymc_sample, tmp_path, likelihood
) -> None:
    """Two calibrations share one increment node, which survives save/load.

    Both likelihoods depend on that registered node, the first one included:
    the LogNormal check runs before it is registered, and the term is built
    on it afterwards.
    """
    mmm, X, y = _mmm_for_calibration()
    rows = _roas_rows()
    cpt_rows = rows.assign(cost_per_target=1 / rows["roas"])

    mmm.add_cost_per_target_calibration(
        data=X,
        calibration_data=rows,
        name_prefix="roas_calibration",
        target_column="roas",
        target_per_cost=True,
        likelihood=likelihood,
    )
    increment = mmm.model["channel_incremental_contribution"]
    mmm.add_cost_per_target_calibration(
        data=X,
        calibration_data=cpt_rows,
        name_prefix="cpt_calibration",
        central_tendency="median",
        likelihood=likelihood,
    )

    assert mmm.model["channel_incremental_contribution"] is increment
    assert {"roas_calibration", "cpt_calibration"} <= {
        rv.name for rv in mmm.model.observed_RVs
    }
    for name in ("roas_calibration", "cpt_calibration"):
        assert increment in set(ancestors([mmm.model[name]]))

    mmm.fit(X, y, random_seed=1)
    assert "channel_incremental_contribution" in mmm.idata.posterior
    path = tmp_path / "log_link_calibrated.nc"
    mmm.save(str(path))
    loaded = MMM.load(str(path))
    # No `_original_scale` suffix, so build_from_idata does not try to rebuild
    # the node through add_original_scale_contribution_variable; the posterior
    # round-trips untouched.
    assert set(loaded.idata.posterior.data_vars) == set(mmm.idata.posterior.data_vars)


def test_log_link_mean_scale_calibration_needs_a_sampled_sigma() -> None:
    """A fixed LogNormal sigma has no model variable to build the mean factor from.

    The default ``central_tendency="mean"`` refuses before touching the graph
    and leads with the safe remedy (give sigma a prior); ``"median"`` still
    calibrates.
    """
    mmm, X, _ = _mmm_for_calibration(
        model_config={
            "likelihood": Prior("LogNormal", sigma=0.2, dims=("date", "geo")),
        }
    )
    rows = _roas_rows()
    kwargs = dict(
        data=X,
        calibration_data=rows,
        name_prefix="roas_calibration",
        target_column="roas",
        target_per_cost=True,
    )
    initial_vars = set(mmm.model.named_vars)
    with pytest.raises(ValueError, match="Give sigma a prior"):
        mmm.add_cost_per_target_calibration(**kwargs)
    assert set(mmm.model.named_vars) == initial_vars

    mmm.add_cost_per_target_calibration(**kwargs, central_tendency="median")
    assert "roas_calibration" in {rv.name for rv in mmm.model.observed_RVs}


@pytest.mark.parametrize(
    ("rows", "exc", "match"),
    [
        pytest.param(
            _roas_rows().drop(columns="sigma"),
            KeyError,
            "sigma",
            id="missing-sigma-column",
        ),
        pytest.param(
            _roas_rows().assign(channel=["C1", "C9", "C1"]),
            UnalignedValuesError,
            "not aligned",
            id="unknown-channel",
        ),
        pytest.param(
            _roas_rows().assign(geo=["a", "a", "z"]),
            UnalignedValuesError,
            "not aligned",
            id="unknown-geo",
        ),
        pytest.param(
            _roas_rows().assign(roas=["2.0", "abc", "1.5"]),
            ValueError,
            "could not convert",
            id="non-numeric-value",
        ),
        pytest.param(
            _roas_rows().assign(roas=[1.0, np.nan, 1.5]),
            ValueError,
            "'roas'.*finite real numeric",
            id="nonfinite-target",
        ),
        pytest.param(
            _roas_rows().assign(sigma=[0.1, np.inf, 0.2]),
            ValueError,
            "'sigma'.*finite real numeric",
            id="nonfinite-sigma",
        ),
        pytest.param(
            _roas_rows().assign(sigma=[0.1, 0.0, 0.2]),
            ValueError,
            "'sigma'.*strictly positive",
            id="zero-sigma",
        ),
        pytest.param(
            _roas_rows().assign(sigma=[0.1, -0.1, 0.2]),
            ValueError,
            "'sigma'.*strictly positive",
            id="negative-sigma",
        ),
    ],
)
def test_add_cost_per_target_calibration_bad_rows_fail_before_graph_changes(
    rows, exc, match
) -> None:
    """A bad calibration table is refused before the increment node is registered."""
    mmm, X, _ = _mmm_for_calibration()
    initial_vars = set(mmm.model.named_vars)
    initial_coords = dict(mmm.model.coords)
    with pytest.raises(exc, match=match):
        mmm.add_cost_per_target_calibration(
            data=X,
            calibration_data=rows,
            name_prefix="roas_calibration",
            target_column="roas",
            target_per_cost=True,
        )
    assert set(mmm.model.named_vars) == initial_vars
    assert mmm.model.coords == initial_coords


@pytest.mark.parametrize("link", ["identity", "log"])
def test_add_cost_per_target_calibration_lognormal_matches_density(
    mock_pymc_sample, link
) -> None:
    """``likelihood=Prior("LogNormal")`` observes the table value in ROAS units.

    The term is centred on ``log`` of the same ratio the ``Normal`` default
    uses, with the table's ``sigma / roas`` as the log-scale width, so the
    log likelihood is the LogNormal density of ``observed_data`` at that
    centre.
    """
    mmm, X, y = _mmm_for_calibration(
        link=link,
        model_config=(
            {
                "likelihood": Prior(
                    "LogNormal",
                    sigma=Prior("HalfNormal", sigma=0.5, dims=("geo",)),
                    dims=("date", "geo"),
                )
            }
            if link == "log"
            else None
        ),
    )
    rows = _roas_rows()
    mmm.add_cost_per_target_calibration(
        data=X,
        calibration_data=rows,
        name_prefix="roas_calibration",
        target_column="roas",
        target_per_cost=True,
        likelihood=Prior("LogNormal"),
    )
    mmm.fit(X, y, random_seed=1)

    np.testing.assert_allclose(
        mmm.idata.observed_data["roas_calibration"].values, rows["roas"].to_numpy()
    )
    loglik = pm.compute_log_likelihood(
        mmm.idata.copy(),
        var_names=["roas_calibration"],
        model=mmm.model,
        progressbar=False,
    )["log_likelihood"]["roas_calibration"]
    roas = mmm.incrementality.contribution_over_spend(
        frequency="all_time", central_tendency="mean"
    )
    centre = roas.sel(
        channel=xr.DataArray(rows["channel"].to_numpy(), dims="row"),
        geo=xr.DataArray(rows["geo"].to_numpy(), dims="row"),
    ).transpose("chain", "draw", "row")
    observed = rows["roas"].to_numpy()
    expected = stats.lognorm.logpdf(
        observed, s=rows["sigma"].to_numpy() / observed, scale=centre.values
    )
    np.testing.assert_allclose(loglik.values, expected, rtol=1e-8)


@pytest.mark.parametrize(
    ("likelihood", "rows", "match"),
    [
        pytest.param(
            Prior("Gamma"),
            _roas_rows(),
            "Gamma distribution is not supported",
            id="gamma",
        ),
        pytest.param(
            Prior("StudentT"), _roas_rows(), "requires a `nu` parameter", id="no-nu"
        ),
        pytest.param(
            Prior("Normal", sigma=1.0),
            _roas_rows(),
            "Do not pass `sigma` in `likelihood`",
            id="sigma-in-prior",
        ),
        pytest.param(
            Prior("LogNormal"),
            _roas_rows().assign(roas=[2.0, 0.0, 1.5]),
            "LogNormal calibration requires positive calibration values",
            id="lognormal-zero-target",
        ),
        pytest.param(
            Prior("Normal", tau=4.0),
            _roas_rows(),
            "Do not pass `tau` in `likelihood`",
            id="tau-in-prior",
        ),
        pytest.param(
            Prior("StudentT", nu=4, centered=False),
            _roas_rows(),
            "Do not pass `centered=False` in `likelihood`",
            id="non-centered",
        ),
        pytest.param(
            Prior("StudentT", nu=Prior("Gamma", alpha=2, beta=0.1, dims="geo")),
            _roas_rows(),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-dims",
        ),
        pytest.param(
            Prior("LogNormal"),
            _roas_rows(),
            "positive model-implied ratio.*initial point",
            id="lognormal-zero-spend",
        ),
    ],
)
@pytest.mark.parametrize("link", ["identity", "log"])
def test_add_cost_per_target_calibration_bad_likelihood_fails_before_graph_changes(
    likelihood, rows, match, link
) -> None:
    """A refused likelihood leaves the model untouched, increment node included.

    The zero-spend case rebuilds the model on a channel with no spend, so its
    contribution, and with it the ROAS ratio, is zero at the initial point.
    """
    mmm, X, y = _mmm_for_calibration(link=link)
    if "initial point" in match:
        X = X.assign(C2=0.0)
        mmm.build_model(X, y)
    initial_vars = set(mmm.model.named_vars)
    initial_coords = dict(mmm.model.coords)
    with pytest.raises(ValueError, match=match):
        mmm.add_cost_per_target_calibration(
            data=X,
            calibration_data=rows,
            name_prefix="roas_calibration",
            target_column="roas",
            target_per_cost=True,
            likelihood=likelihood,
        )
    assert set(mmm.model.named_vars) == initial_vars
    assert mmm.model.coords == initial_coords


def test_log_link_censored_likelihood_refuses_mean_scale_calibration(
    mock_pymc_sample,
) -> None:
    """Censoring moves the observed mean off ``exp(mu + sigma**2 / 2)``.

    ``"mean"`` is refused before any graph change.  The message says that
    observed-outcome calibration is unsupported and that ``"median"`` pairs
    the values with the latent-median lift, so a caller cannot turn the
    refusal into a silent miscalibration by following it;
    ``contribution_over_spend(central_tendency="mean")`` refuses the same
    model.  ``"median"`` still calibrates the latent-median lift and matches
    that method draw for draw.  The cap sits inside the scaled target range
    (the likelihood observes ``y / target_scale``), so the censoring binds.
    """
    mmm, X, y = _mmm_for_calibration(
        model_config={
            "likelihood": Censored(
                Prior(
                    "LogNormal",
                    sigma=Prior("HalfNormal", sigma=0.5, dims=("geo",)),
                    dims=("date", "geo"),
                ),
                upper=0.95,
            ),
        }
    )
    rows = _roas_rows()
    kwargs = dict(
        data=X,
        calibration_data=rows,
        name_prefix="roas_calibration",
        target_column="roas",
        target_per_cost=True,
    )
    initial_vars = set(mmm.model.named_vars)
    with pytest.raises(
        ValueError,
        match=r"not supported for a wrapped likelihood.*appropriate only when",
    ):
        mmm.add_cost_per_target_calibration(**kwargs)
    assert set(mmm.model.named_vars) == initial_vars

    mmm.add_cost_per_target_calibration(**kwargs, central_tendency="median")
    mmm.fit(X, y, random_seed=1)

    with pytest.raises(ValueError, match="wrapped likelihood"):
        mmm.incrementality.contribution_over_spend(
            frequency="all_time", central_tendency="mean"
        )
    loglik = pm.compute_log_likelihood(
        mmm.idata.copy(),
        var_names=["roas_calibration"],
        model=mmm.model,
        progressbar=False,
    )["log_likelihood"]["roas_calibration"]
    roas = mmm.incrementality.contribution_over_spend(
        frequency="all_time", central_tendency="median"
    )
    centre = roas.sel(
        channel=xr.DataArray(rows["channel"].to_numpy(), dims="row"),
        geo=xr.DataArray(rows["geo"].to_numpy(), dims="row"),
    ).transpose("chain", "draw", "row")
    expected = stats.norm.logpdf(
        rows["roas"].to_numpy(), loc=centre.values, scale=rows["sigma"].to_numpy()
    )
    np.testing.assert_allclose(loglik.values, expected, rtol=1e-8)


@pytest.mark.parametrize(
    ("link", "name_prefix", "match"),
    [
        pytest.param(
            "log", "channel_incremental_contribution", "reserved", id="log-increment"
        ),
        pytest.param(
            "identity",
            "channel_contribution_original_scale",
            "reserved",
            id="identity-increment",
        ),
        pytest.param("log", "mu", "name of a model variable", id="deterministic"),
        pytest.param("log", "y", "name of a model variable", id="observed-target"),
    ],
)
def test_add_cost_per_target_calibration_taken_name_prefix_fails_before_graph_changes(
    link, name_prefix, match
) -> None:
    """A ``name_prefix`` that is, or will be, a model variable is refused.

    The increment node's name is reserved under both links before it is
    registered; any other existing variable is a collision, not a calibration
    to skip.  Either way the graph and coords are untouched.
    """
    mmm, X, _ = _mmm_for_calibration(link=link)
    initial = set(mmm.model.named_vars), set(mmm.model.coords)
    with pytest.raises(ValueError, match=match):
        mmm.add_cost_per_target_calibration(
            data=X,
            calibration_data=_roas_rows(),
            name_prefix=name_prefix,
            target_column="roas",
            target_per_cost=True,
        )
    assert (set(mmm.model.named_vars), set(mmm.model.coords)) == initial


def test_cost_per_target_taken_ratio_name_fails_before_graph_changes() -> None:
    """A taken ratio name is refused with the other names, before any graph change.

    Otherwise the increment node and the ``_cpt`` coord are added before the
    ratio's own registration fails.
    """
    mmm, X, _ = _mmm_for_calibration(link="identity")
    with mmm.model:
        pm.Data("cpt_model_estimated_ratio", np.zeros(1))
    initial = set(mmm.model.named_vars), set(mmm.model.coords)
    with pytest.raises(ValueError, match="would register the ratio"):
        mmm.add_cost_per_target_calibration(
            data=X,
            calibration_data=_roas_rows(),
            name_prefix="cpt",
            target_column="roas",
            target_per_cost=True,
        )
    assert (set(mmm.model.named_vars), set(mmm.model.coords)) == initial


def test_add_lift_test_measurements_no_model() -> None:
    adstock = GeometricAdstock(l_max=4)
    saturation = LogisticSaturation()
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        control_columns=["control_1", "control_2"],
        adstock=adstock,
        saturation=saturation,
    )
    with pytest.raises(RuntimeError, match=r"The model has not been built yet."):
        mmm.add_lift_test_measurements(
            pd.DataFrame(),
        )


def test_add_calibration_test_measurements(multi_dim_data):
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Spend data: same structure as X (use X directly for simplicity)
    spend_df = X.copy()

    # Calibration rows map to dims+channel; provide targets and sigma
    # Pick two concrete rows present in coords
    countries = mmm.model.coords["country"]
    channels = ["channel_1", "channel_2"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1]],
            "channel": [channels[0], channels[1]],
            "cost_per_target": [30.0, 45.0],
            "sigma": [2.0, 3.0],
        }
    )

    assert "cost_per_target" not in mmm.model.named_vars

    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )

    assert "channel_contribution_original_scale" in mmm.model.named_vars
    assert "cost_per_target" not in mmm.model.named_vars

    obs_names = [rv.name for rv in mmm.model.observed_RVs]
    assert "cpt_calibration" in obs_names


def test_add_roas_calibration_target_per_cost(multi_dim_data):
    """`target_per_cost=True` calibrates contribution/spend (ROAS) instead of CPT."""
    X, y = multi_dim_data

    def build_calibrated_model(target_per_cost: bool) -> MMM:
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            dims=("country",),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(X, y)
        mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

        countries = mmm.model.coords["country"]
        roas_df = pd.DataFrame(
            {
                "country": [countries[0], countries[1]],
                "channel": ["channel_1", "channel_2"],
                "roas": [3.5, 2.0],
                "sigma": [0.3, 0.2],
            }
        )

        mmm.add_cost_per_target_calibration(
            data=X.copy(),
            calibration_data=roas_df,
            name_prefix="roas_calibration",
            target_column="roas",
            target_per_cost=target_per_cost,
        )
        return mmm

    mmm = build_calibrated_model(target_per_cost=True)

    obs_names = [rv.name for rv in mmm.model.observed_RVs]
    assert "roas_calibration" in obs_names

    assert "_roas_calibration" in mmm.model.coords
    assert mmm.model.dim_lengths["_roas_calibration"].eval() == 2

    # The flag must reach the likelihood: the same calibration values scored as
    # target-per-cost vs cost-per-target give different logps, so an identical
    # model built with the flag flipped must not match.
    mmm_cpt = build_calibrated_model(target_per_cost=False)

    def calibration_logp(mmm_: MMM) -> float:
        model = mmm_.model
        logp_fn = model.compile_logp(vars=[model["roas_calibration"]])
        return logp_fn(model.initial_point())

    assert calibration_logp(mmm) != pytest.approx(calibration_logp(mmm_cpt))


def test_add_cost_per_target_calibration_missing_target_column(multi_dim_data) -> None:
    """A missing target column raises a clear KeyError."""
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(X, y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    countries = mmm.model.coords["country"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0]],
            "channel": ["channel_1"],
            "cost_per_target": [30.0],
            "sigma": [2.0],
        }
    )

    with pytest.raises(KeyError, match="'roas' column missing in calibration_data"):
        mmm.add_cost_per_target_calibration(
            data=X.copy(),
            calibration_data=calibration_df,
            target_column="roas",
            target_per_cost=True,
        )


def test_add_cost_per_target_calibration_requires_model(multi_dim_data) -> None:
    X, _ = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    spend_df = X.copy()
    calibration_df = pd.DataFrame(
        {
            "country": [spend_df["country"].iloc[0]],
            "channel": ["channel_1"],
            "cost_per_target": [30.0],
            "sigma": [2.0],
        }
    )

    with pytest.raises(
        RuntimeError, match=r"Model must be built before adding calibration."
    ):
        mmm.add_cost_per_target_calibration(
            data=spend_df,
            calibration_data=calibration_df,
            name_prefix="cpt_calibration",
        )


def test_add_cost_per_target_calibration_registers_original_scale_contribution(
    multi_dim_data, mock_pymc_sample, tmp_path
) -> None:
    """Under the identity link the calibration registers its own target.

    Without a prior ``add_original_scale_contribution_variable`` call it adds
    ``channel_contribution_original_scale`` and centres the row on
    ``mean(spend) / mean(channel_contribution_original_scale)``.  Because that
    is the same node the explicit call builds, ``save`` lists it and ``load``
    rebuilds it.
    """
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X, y)

    spend_df = X.copy()
    country = mmm.model.coords["country"][0]
    calibration_df = pd.DataFrame(
        {
            "country": [country],
            "channel": ["channel_1"],
            "cost_per_target": [30.0],
            "sigma": [2.0],
        }
    )

    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )
    mmm.fit(X, y, random_seed=1)

    contribution = mmm.idata.posterior["channel_contribution_original_scale"].sel(
        country=country, channel="channel_1"
    )
    spend = spend_df.loc[spend_df["country"] == country, "channel_1"].mean()
    centre = (spend / contribution.mean("date")).transpose("chain", "draw")
    expected = stats.norm.logpdf(30.0, loc=centre.values, scale=2.0)
    loglik = pm.compute_log_likelihood(
        mmm.idata.copy(),
        var_names=["cpt_calibration"],
        model=mmm.model,
        progressbar=False,
    )["log_likelihood"]["cpt_calibration"]

    np.testing.assert_allclose(
        loglik.isel(_cpt_calibration=0).transpose("chain", "draw").values,
        expected,
        rtol=1e-8,
    )

    path = tmp_path / "identity_calibrated.nc"
    mmm.save(str(path))
    loaded = MMM.load(str(path))
    assert "channel_contribution" in json.loads(
        loaded.idata.attrs["original_scale_vars"]
    )
    assert "channel_contribution_original_scale" in loaded.model.named_vars


def test_add_cost_per_target_calibration_missing_dim_column(multi_dim_data) -> None:
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X, y)

    spend_df = X.copy()
    calibration_df = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "cost_per_target": [40.0],
            "sigma": [2.5],
        }
    )

    with pytest.raises(
        KeyError,
        match=r"The country column is required in calibration_data to map to model dims.",
    ):
        mmm.add_cost_per_target_calibration(
            data=spend_df,
            calibration_data=calibration_df,
            name_prefix="cpt_calibration",
        )


def test_time_varying_media_with_lift_test(
    multi_dim_data, df_lift_test, mock_pymc_sample
) -> None:
    X, y = multi_dim_data
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_media=True,
    )
    mmm.build_model(X=X, y=y)
    try:
        mmm.add_lift_test_measurements(df_lift_test)
    except Exception as e:
        pytest.fail(
            f"add_lift_test_measurements for time_varying_media model failed with error {e}"
        )

    try:
        mmm.fit(X, y)
    except Exception as e:
        pytest.fail(f"Sampling failed with error: {e}")


def test_add_lift_test_measurements_missing_channel_column(multi_dim_data) -> None:
    """Test that KeyError is raised when 'channel' column is missing from lift test data."""
    X, y = multi_dim_data
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )
    mmm.build_model(X, y)

    # Create lift test data without 'channel' column
    df_lift_test_missing_channel = pd.DataFrame(
        {
            "country": ["Venezuela", "Colombia"],
            "x": [1, 2],
            "delta_x": [1, 1],
            "delta_y": [1, 1],
            "sigma": [1, 1],
            "date": pd.to_datetime(["2023-01-02", "2023-01-04"]),
        }
    )

    with pytest.raises(
        KeyError,
        match=r"The 'channel' column is required to map the lift measurements to the model.",
    ):
        mmm.add_lift_test_measurements(df_lift_test_missing_channel)


def test_add_lift_test_measurements_missing_multiple_dimension_columns() -> None:
    """Test that KeyError is raised when multiple dimension columns are missing from lift test data."""
    # Create multi-dimensional data with multiple dimensions
    date_range = pd.date_range("2023-01-01", periods=7)
    countries = ["Venezuela", "Colombia"]
    products = ["Product_A", "Product_B"]

    records = []
    for country in countries:
        for product in products:
            for date in date_range:
                channel_1 = np.random.randint(100, 500)
                channel_2 = np.random.randint(100, 500)
                target = channel_1 + channel_2 + np.random.randint(50, 150)
                records.append((date, country, product, channel_1, channel_2, target))

    df = pd.DataFrame(
        records,
        columns=["date", "country", "product", "channel_1", "channel_2", "target"],
    )

    X = df[["date", "country", "product", "channel_1", "channel_2"]].copy()
    y = df["target"].copy()

    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=("country", "product"),
    )
    mmm.build_model(X, y)

    # Create lift test data missing both dimension columns
    df_lift_test_missing_dims = pd.DataFrame(
        {
            "channel": ["channel_1", "channel_1"],
            "x": [1, 2],
            "delta_x": [1, 1],
            "delta_y": [1, 1],
            "sigma": [1, 1],
            "date": pd.to_datetime(["2023-01-02", "2023-01-04"]),
        }
    )

    # Should raise KeyError for the first missing dimension (country)
    with pytest.raises(
        KeyError,
        match=r"The country column is required to map the lift measurements to the model.",
    ):
        mmm.add_lift_test_measurements(df_lift_test_missing_dims)


def test_add_lift_test_measurements_missing_single_dimension_from_multiple() -> None:
    """Test that KeyError is raised when one dimension column is missing from multi-dimensional lift test data."""
    # Create multi-dimensional data with multiple dimensions
    date_range = pd.date_range("2023-01-01", periods=7)
    countries = ["Venezuela", "Colombia"]
    products = ["Product_A", "Product_B"]

    records = []
    for country in countries:
        for product in products:
            for date in date_range:
                channel_1 = np.random.randint(100, 500)
                channel_2 = np.random.randint(100, 500)
                target = channel_1 + channel_2 + np.random.randint(50, 150)
                records.append((date, country, product, channel_1, channel_2, target))

    df = pd.DataFrame(
        records,
        columns=["date", "country", "product", "channel_1", "channel_2", "target"],
    )

    X = df[["date", "country", "product", "channel_1", "channel_2"]].copy()
    y = df["target"].copy()

    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=("country", "product"),
    )
    mmm.build_model(X, y)

    # Create lift test data missing only 'product' column
    df_lift_test_missing_product = pd.DataFrame(
        {
            "channel": ["channel_1", "channel_1"],
            "country": ["Venezuela", "Colombia"],
            "x": [1, 2],
            "delta_x": [1, 1],
            "delta_y": [1, 1],
            "sigma": [1, 1],
            "date": pd.to_datetime(["2023-01-02", "2023-01-04"]),
        }
    )

    # Should raise KeyError for the missing 'product' dimension
    with pytest.raises(
        KeyError,
        match=r"The product column is required to map the lift measurements to the model.",
    ):
        mmm.add_lift_test_measurements(df_lift_test_missing_product)


@pytest.mark.parametrize(
    "saturation_dims",
    [
        pytest.param((), id="scalar"),
        pytest.param(("channel",), id="vector"),
    ],
)
def test_add_lift_test_measurements_no_dimensions_success(
    saturation_dims,
    single_dim_data,
    mock_pymc_sample,
) -> None:
    """Test that lift test measurements work correctly when no dimensions are specified."""
    X, y = single_dim_data
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation().set_dims_for_all_priors(dims=saturation_dims),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=(),  # No dimensions
    )
    mmm.build_model(X, y)

    # Create lift test data with only required columns (no dimension columns)
    df_lift_test_no_dims = pd.DataFrame(
        {
            "channel": ["channel_1", "channel_1"],
            "x": [1, 2],
            "delta_x": [1, 1],
            "delta_y": [1, 1],
            "sigma": [1, 1],
        }
    )

    # Should work without errors since no dimensions are required
    try:
        mmm.add_lift_test_measurements(df_lift_test_no_dims)
        assert "lift_measurements" in mmm.model
    except Exception as e:
        pytest.fail(
            f"add_lift_test_measurements should work with no dimensions, but failed with error: {e}"
        )

    try:
        mmm.fit(X, y)
    except Exception as e:
        pytest.fail(f"Sampling failed with error: {e}")


@pytest.fixture
def df_lift_test_for_transform() -> pd.DataFrame:
    """Create a lift test DataFrame for testing transform functions."""
    return pd.DataFrame(
        {
            "channel": ["channel_1", "channel_1", "channel_2"],
            "country": ["Venezuela", "Colombia", "Chile"],
            "x": np.random.randint(100, 500),
            "delta_x": np.random.randint(10, 50, size=3),
            "delta_y": np.random.randint(100, 500, size=3),
            "sigma": np.random.randint(10, 50, size=3),
        }
    )


@pytest.mark.parametrize(
    "scaling_method, scaling_dims",
    [
        pytest.param("max", ("country",), id="max-scaling-across-country"),
        pytest.param("max", (), id="max-scaling-by-country"),
        pytest.param("mean", ("country",), id="mean-scaling-across-country"),
        pytest.param("mean", (), id="mean-scaling-by-country"),
    ],
)
def test_make_channel_transform_multi_dim(
    multi_dim_data,
    df_lift_test_for_transform,
    scaling_method,
    scaling_dims,
) -> None:
    """Test _make_channel_transform function with multi-dimensional data."""
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            channel=DataDerivedScaling(method=scaling_method, dims=scaling_dims),
            target=DataDerivedScaling(method="max", dims=()),
        ),
    )

    mmm.build_model(X.drop(columns=["channel_3"]), y)

    # Get the channel transform function
    channel_transform = mmm._make_channel_transform(df_lift_test_for_transform)

    # Replicate the tranforms of mmm.lift_test.scale_channel_lift_measurements
    index_cols = [*list(mmm.dims), "channel"]
    df_original = df_lift_test_for_transform.loc[
        :, [*index_cols, "x", "delta_x"]
    ].set_index(index_cols, append=True)
    df_to_rescale = (
        df_original.pipe(_swap_columns_and_last_index_level)
        .reindex(mmm.channel_columns, axis=1)
        .fillna(0)
    )

    # Apply the transform
    result = channel_transform(df_to_rescale.values)

    # Verify the result has the expected shape
    assert result.shape == df_to_rescale.values.shape

    # Verify the scaling is applied correctly
    if scaling_method == "max":
        for idx, channel in enumerate(df_to_rescale.columns):
            if scaling_dims == ("country",):
                # Through-country scaling: max across all countries for each channel
                assert np.all(
                    result[:, idx] == df_to_rescale.values[:, idx] / X[channel].max()
                )
            else:
                # By-country scaling: max for each country-channel combination
                for row_idx, (_, country, _) in enumerate(df_to_rescale.index):
                    assert result[row_idx, idx] == (
                        df_to_rescale.values[row_idx, idx]
                        / X.loc[X["country"] == country, channel].max()
                    )
    else:
        for idx, channel in enumerate(df_to_rescale.columns):
            if scaling_dims == ("country",):
                # Through-country scaling: mean across all countries for each channel
                assert np.all(
                    result[:, idx] == df_to_rescale.values[:, idx] / X[channel].mean()
                )
            else:
                # By-country scaling: mean for each country-channel combination
                for row_idx, (_, country, _) in enumerate(df_to_rescale.index):
                    assert result[row_idx, idx] == (
                        df_to_rescale.values[row_idx, idx]
                        / X.loc[X["country"] == country, channel].mean()
                    )


@pytest.mark.parametrize(
    "scaling_method",
    ["max", "mean"],
    ids=["max-scaling", "mean-scaling"],
)
def test_make_channel_transform_single_dim(
    single_dim_data,
    df_lift_test_for_transform,
    scaling_method,
) -> None:
    """Test _make_channel_transform function with single-dimensional data."""
    X, y = single_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=(),  # No extra dimensions
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            channel=DataDerivedScaling(method=scaling_method, dims=()),
            target=DataDerivedScaling(method="max", dims=()),
        ),
    )

    mmm.build_model(X.drop(columns=["channel_3"]), y)

    # Get the channel transform function
    channel_transform = mmm._make_channel_transform(
        df_lift_test_for_transform.drop(columns=["country"])
    )

    # Replicate the tranforms of mmm.lift_test.scale_channel_lift_measurements
    index_cols = [*list(mmm.dims), "channel"]
    df_original = df_lift_test_for_transform.loc[
        :, [*index_cols, "x", "delta_x"]
    ].set_index(index_cols, append=True)
    df_to_rescale = (
        df_original.pipe(_swap_columns_and_last_index_level)
        .reindex(mmm.channel_columns, axis=1)
        .fillna(0)
    )

    # Apply the transform
    result = channel_transform(df_to_rescale.values)

    # Verify the result has the expected shape
    assert result.shape == df_to_rescale.values.shape

    # Verify the scaling is applied correctly
    if scaling_method == "max":
        for idx, channel in enumerate(df_to_rescale.columns):
            assert np.all(
                result[:, idx] == df_to_rescale.values[:, idx] / X[channel].max()
            )

    else:  # mean scaling
        for idx, channel in enumerate(df_to_rescale.columns):
            assert np.all(
                result[:, idx] == df_to_rescale.values[:, idx] / X[channel].mean()
            )


@pytest.mark.parametrize(
    "scaling_method, scaling_dims",
    [
        pytest.param("max", ("country",), id="max-scaling-through-country"),
        pytest.param("max", (), id="max-scaling-by-country"),
        pytest.param("mean", ("country",), id="mean-scaling-through-country"),
        pytest.param("mean", (), id="mean-scaling-by-country"),
    ],
)
def test_make_target_transform_multi_dim(
    multi_dim_data,
    df_lift_test_for_transform,
    scaling_method,
    scaling_dims,
) -> None:
    """Test _make_target_transform function with multi-dimensional data."""
    X, y = multi_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            channel=DataDerivedScaling(method="max", dims=()),
            target=DataDerivedScaling(method=scaling_method, dims=scaling_dims),
        ),
    )

    mmm.build_model(X, y)

    # Get the target transform function
    target_transform = mmm._make_target_transform(df_lift_test_for_transform)

    # Test with sample input data (delta_y values)
    input_data = df_lift_test_for_transform[
        "delta_y"
    ].values  # delta_y values from lift test

    # Apply the transform
    result = target_transform(input_data).flatten()

    # Verify the result has the expected shape (2D array)
    assert result.shape == input_data.shape

    # Verify the scaling is applied correctly
    if scaling_method == "max":
        if scaling_dims == ("country",):
            # Through-country scaling: max across all countries
            assert np.all(result == input_data / y.max())
        else:
            # per country scaling
            for idx, country in enumerate(df_lift_test_for_transform["country"].values):
                assert (
                    result[idx]
                    == input_data[idx] / y.loc[X["country"] == country].max()
                )
    else:  # mean scaling
        if scaling_dims == ("country",):
            # Through-country scaling: mean across all countries
            assert np.all(result == input_data / y.mean())
        else:
            # per country scaling
            for idx, country in enumerate(df_lift_test_for_transform["country"].values):
                assert (
                    result[idx]
                    == input_data[idx] / y.loc[X["country"] == country].mean()
                )


@pytest.mark.parametrize(
    "scaling_method",
    ["max", "mean"],
    ids=["max-scaling", "mean-scaling"],
)
def test_make_target_transform_single_dim(
    single_dim_data,
    df_lift_test_for_transform,
    scaling_method,
) -> None:
    """Test _make_target_transform function with single-dimensional data."""
    X, y = single_dim_data

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=(),  # No extra dimensions
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            channel=DataDerivedScaling(method=scaling_method, dims=()),
            target=DataDerivedScaling(method=scaling_method, dims=()),
        ),
    )

    mmm.build_model(X, y.reset_index(drop=True))

    # Get the target transform function
    target_transform = mmm._make_target_transform(df_lift_test_for_transform)

    # Test with sample input data (delta_y values)
    input_data = df_lift_test_for_transform[
        "delta_y"
    ].values  # delta_y values from lift test

    # Apply the transform
    result = target_transform(input_data).flatten()

    # Verify the result has the expected shape (2D array)
    assert result.shape == input_data.shape

    # Verify the scaling is applied correctly
    if scaling_method == "max":
        assert np.all(result == input_data / y.max())
    else:  # mean scaling
        assert np.all(result == input_data / y.mean())


def test_mmm_equality():
    """Test MMM.__eq__() method for comparing instances.

    Tests that __eq__ correctly compares all configuration attributes:
    - Core configuration (date, channels, target, dims, scaling)
    - Transformations (adstock, saturation, adstock_first)
    - Time-varying effects (time_varying_intercept, time_varying_media)
    - Additive effects (mu_effects)
    - Causal graph (dag, treatment_nodes, outcome_node)
    - Control columns and seasonality settings
    - Model and sampler configuration
    - Model ID (content-based hash)
    """
    # Create two identical MMM instances
    mmm1 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        control_columns=["control_1"],
        yearly_seasonality=2,
        adstock_first=True,
    )

    mmm2 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        control_columns=["control_1"],
        yearly_seasonality=2,
        adstock_first=True,
    )

    # Test: Identical configurations should be equal
    assert mmm1 == mmm2
    assert mmm1.id == mmm2.id

    # Test: Different date_column
    mmm3 = MMM(
        date_column="date_column",  # Different
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
    )
    assert mmm1 != mmm3

    # Test: Different channel_columns
    mmm4 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_3"],  # Different
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
    )
    assert mmm1 != mmm4

    # Test: Different target_column
    mmm5 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="revenue",  # Different
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
    )
    assert mmm1 != mmm5

    # Test: Different dims
    mmm6 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("country",),  # Different
    )
    assert mmm1 != mmm6

    # Test: Different adstock transformation
    mmm7 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=10),  # Different l_max
        saturation=LogisticSaturation(),
        dims=("geo",),
    )
    assert mmm1 != mmm7

    # Test: Different saturation transformation
    mmm8 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(
            priors={"lam": Prior("Normal", mu=0.5, sigma=0.2)}
        ),  # Different priors
        dims=("geo",),
    )
    assert mmm1 != mmm8

    # Test: Different adstock_first
    mmm9 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        adstock_first=False,  # Different
    )
    assert mmm1 != mmm9

    # Test: Different control_columns
    mmm10 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        control_columns=["control_2"],  # Different
    )
    assert mmm1 != mmm10

    # Test: Different yearly_seasonality
    mmm11 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        yearly_seasonality=4,  # Different
    )
    assert mmm1 != mmm11

    # Test: Different scaling configuration
    mmm12 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        scaling=Scaling(
            target=DataDerivedScaling(method="mean", dims=("geo",)),  # Different method
            channel=DataDerivedScaling(method="max", dims=("geo",)),
        ),
    )
    assert mmm1 != mmm12

    # Test: Different time_varying_intercept
    mmm13 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        time_varying_intercept=True,  # Different
    )
    assert mmm1 != mmm13

    # Test: Different time_varying_media
    mmm14 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dims=("geo",),
        time_varying_media=True,  # Different
    )
    assert mmm1 != mmm14

    # Test: Comparison with non-MMM object
    assert mmm1 != "not an MMM"
    assert mmm1 != 42
    assert mmm1 != None  # noqa: E711

    # Test: With custom HSGP for time-varying effects
    # Use parameterize_from_data to properly initialize HSGP
    X_dummy = np.arange(10)
    hsgp1 = SoftPlusHSGP.parameterize_from_data(X=X_dummy, dims=("date",))
    hsgp2 = SoftPlusHSGP.parameterize_from_data(X=X_dummy, dims=("date",))

    mmm15 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp1,
    )

    mmm16 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp2,
    )

    # Should be equal if HSGP configs match
    assert mmm15 == mmm16

    # Test: Different HSGP config (different input data creates different params)
    X_dummy_different = np.arange(20)  # Different length
    hsgp3 = SoftPlusHSGP.parameterize_from_data(X=X_dummy_different, dims=("date",))
    mmm17 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        time_varying_intercept=hsgp3,
    )
    assert mmm15 != mmm17

    # Test: With causal graph configuration
    dag = """
    digraph {
        channel_1 -> sales;
        channel_2 -> sales;
        control_1 -> sales;
    }
    """

    mmm18 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dag=dag,
        treatment_nodes=["channel_1", "channel_2"],
        outcome_node="sales",
    )

    mmm19 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dag=dag,
        treatment_nodes=["channel_1", "channel_2"],
        outcome_node="sales",
    )

    assert mmm18 == mmm19

    # Test: Different DAG
    dag_different = """
    digraph {
        channel_1 -> sales;
    }
    """

    mmm20 = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="sales",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        dag=dag_different,  # Different
        treatment_nodes=["channel_1"],
        outcome_node="sales",
    )

    assert mmm18 != mmm20


def test_mmm_equality_compares_mu_effects_with_their_own_eq():
    """A mu effect that defines ``__eq__`` is compared with it, not ``model_dump()``."""

    class CaseInsensitiveEffect(MuEffect):
        name: str

        def create_data(self, mmm):
            pass

        def create_effect(self, mmm):
            raise NotImplementedError

        def set_data(self, mmm, model, X):
            pass

        def __eq__(self, other):
            return (
                isinstance(other, CaseInsensitiveEffect)
                and self.name.lower() == other.name.lower()
            )

    def mmm_with_effect(name):
        return MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2"],
            target_column="sales",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
        ).add_mu_effect(CaseInsensitiveEffect(name=name))

    assert mmm_with_effect("TV") == mmm_with_effect("tv")
    assert mmm_with_effect("TV") != mmm_with_effect("radio")


class TestPydanticValidation:
    """Test suite specifically for Pydantic validation in multidimensional MMM."""

    def test_empty_channel_columns_raises_validation_error(self):
        """Test that empty channel_columns raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=[],  # Empty list should fail
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
            )

        # Check that the error message mentions the constraint
        error_msg = str(exc_info.value)
        assert "at least 1 item" in error_msg or "min_length" in error_msg

    def test_invalid_yearly_seasonality_raises_validation_error(self):
        """Test that yearly_seasonality <= 0 raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                yearly_seasonality=0,  # Should be > 0
            )

        error_msg = str(exc_info.value)
        assert "greater than 0" in error_msg

    def test_negative_yearly_seasonality_raises_validation_error(self):
        """Test that negative yearly_seasonality raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                yearly_seasonality=-1,
            )

        error_msg = str(exc_info.value)
        assert "greater than 0" in error_msg

    def test_invalid_adstock_type_raises_validation_error(self):
        """Test that invalid adstock type raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock="not_an_adstock",  # Invalid type
                saturation=LogisticSaturation(),
            )

        error_msg = str(exc_info.value)
        assert "AdstockTransformation" in error_msg

    def test_invalid_saturation_type_raises_validation_error(self):
        """Test that invalid saturation type raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation="not_a_saturation",  # Invalid type
            )

        error_msg = str(exc_info.value)
        assert "SaturationTransformation" in error_msg

    def test_empty_control_columns_raises_validation_error(self):
        """Test that empty control_columns list raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                control_columns=[],  # Empty list should fail when not None
            )

        error_msg = str(exc_info.value)
        assert "at least 1 item" in error_msg or "min_length" in error_msg

    def test_invalid_scaling_type_raises_validation_error(self):
        """Test that invalid scaling type raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                scaling="invalid_scaling",  # Should be Scaling object or dict
            )

        error_msg = str(exc_info.value)
        assert "Scaling" in error_msg or "dict" in error_msg

    def test_valid_scaling_dict_accepted(self):
        """Test that valid scaling dict is accepted and converted."""
        scaling_dict = {
            "channel": {"method": "max", "dims": ()},
            "target": {"method": "max", "dims": ()},
        }
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            scaling=scaling_dict,
        )
        assert isinstance(mmm.scaling, Scaling)
        assert isinstance(mmm.scaling.channel, DataDerivedScaling)
        assert isinstance(mmm.scaling.target, DataDerivedScaling)
        assert mmm.scaling.channel.method == "max"
        assert mmm.scaling.target.method == "max"
        assert mmm.scaling.channel.dims == ()
        assert mmm.scaling.target.dims == ()

    def test_valid_scaling_object_accepted(self):
        """Test that valid Scaling object is accepted."""
        scaling_obj = Scaling(
            target=DataDerivedScaling(method="max", dims=()),
            channel=DataDerivedScaling(method="max", dims=()),
        )
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            scaling=scaling_obj,
        )
        assert mmm.scaling == scaling_obj

    def test_dims_type_validation(self):
        """Test that dims validates as tuple of strings."""
        # Valid dims
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            dims=("country", "product"),
        )
        assert mmm.dims == ("country", "product")

        # Test with single dimension
        mmm2 = MMM(
            date_column="date",
            channel_columns=["channel_1"],
            target_column="target",
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            dims=("country",),
        )
        assert mmm2.dims == ("country",)

    def test_invalid_boolean_types_raise_validation_error(self):
        """Test that non-boolean values for boolean fields raise ValidationError."""
        with pytest.raises(ValidationError):
            MMM(
                date_column="date",
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                time_varying_intercept="yes",  # Should be boolean
            )

    def test_missing_required_fields_raise_validation_error(self):
        """Test that missing required fields raise ValidationError."""
        # Missing date_column
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                channel_columns=["channel_1"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
            )
        error_msg = str(exc_info.value)
        assert "date_column" in error_msg

        # Missing channel_columns
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
            )
        error_msg = str(exc_info.value)
        assert "channel_columns" in error_msg

    def test_all_parameters_with_valid_values(self):
        """Test initialization with all parameters set to valid values."""
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="revenue",
            adstock=GeometricAdstock(l_max=10),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            time_varying_media=True,
            dims=("country", "product"),
            scaling=Scaling(
                target=DataDerivedScaling(method="mean", dims=("country",)),
                channel=DataDerivedScaling(method="max", dims=("country", "channel")),
            ),
            model_config={"intercept": Prior("Normal", mu=0, sigma=2)},
            sampler_config={"draws": 1000, "chains": 4},
            control_columns=["holiday", "promotion"],
            yearly_seasonality=4,
            adstock_first=False,
        )

        # Verify all values were set correctly
        assert mmm.date_column == "date"
        assert mmm.channel_columns == ["channel_1", "channel_2", "channel_3"]
        assert mmm.target_column == "revenue"
        assert isinstance(mmm.adstock, GeometricAdstock)
        assert isinstance(mmm.saturation, LogisticSaturation)
        assert mmm.time_varying_intercept is True
        assert mmm.time_varying_media is True
        assert mmm.dims == ("country", "product")
        assert isinstance(mmm.scaling, Scaling)
        assert mmm.control_columns == ["holiday", "promotion"]
        assert mmm.yearly_seasonality == 4
        assert mmm.adstock_first is False

    def test_validation_error_provides_helpful_messages(self):
        """Test that validation errors provide clear, actionable messages."""
        with pytest.raises(ValidationError) as exc_info:
            MMM(
                date_column="date",
                channel_columns="not_a_list",  # Should be a list
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
            )

        # The error should mention that channel_columns should be a list
        error_msg = str(exc_info.value)
        assert "channel_columns" in error_msg
        assert "list" in error_msg.lower()


def test_mmm_linear_trend_different_dimensions_original_scale(
    multi_dim_data,
) -> None:
    X, y = multi_dim_data

    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        scaling={"target": {"method": "max", "dims": ()}},
    )
    trend = LinearTrend(
        n_changepoints=2,
        include_intercept=False,
        priors={
            "delta": Prior("Normal", dims="changepoint"),
        },
        dims=("geo",),
    )

    # Create the wrapper
    trend_effect = LinearTrendEffect(trend=trend, prefix="trend")
    mmm.add_mu_effect(trend_effect)

    mmm.build_model(X, y)

    mmm.add_original_scale_contribution_variable(var=["trend_effect_contribution"])

    mmm.sample_prior_predictive(
        X,
        var_names=["trend_effect_contribution_original_scale", "y"],
    )

    prior = mmm.prior
    variable = prior.trend_effect_contribution_original_scale

    assert variable.dims == ("chain", "draw", "date", "country")
    assert variable.sizes == {
        "chain": 1,
        "draw": 500,
        "date": 7,
        "country": 3,
    }


def test_set_xarray_data_preserves_dtypes(multi_dim_data, mock_pymc_sample):
    """Test that _set_xarray_data preserves the original data types from the model."""
    X, y = multi_dim_data

    # Build and fit the model
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        control_columns=None,  # Testing without control columns first
    )

    mmm.build_model(X, y)

    # Store original dtypes from the model
    original_channel_dtype = mmm.model.named_vars["channel_data"].type.dtype
    original_target_dtype = mmm.model.named_vars["target_data"].type.dtype

    # Create new data with different dtypes
    X_new = X.copy()
    # Convert channel columns to float32 (different from typical float64)
    for col in ["channel_1", "channel_2", "channel_3"]:
        X_new[col] = X_new[col].astype(np.float32)

    # Transform to xarray dataset without target (prediction scenario)
    dataset_xarray = mmm._posterior_predictive_data_transformation(
        X=X_new,
        y=None,  # Don't pass y for prediction
        include_last_observations=False,
    )

    # Verify that the input data has different dtypes
    assert dataset_xarray._channel.dtype == np.float32

    # Apply _set_xarray_data
    model = mmm._set_xarray_data(dataset_xarray, model=mmm.model.copy())

    # Check that the data in the model has been converted to the original dtypes
    assert model.named_vars["channel_data"].get_value().dtype == original_channel_dtype

    # Also verify the data shapes are preserved
    assert model.named_vars["channel_data"].get_value().shape == (
        len(X_new[mmm.date_column].unique()),
        len(mmm.xarray_dataset.coords["country"]),
        len(mmm.channel_columns),
    )

    # Now test with target data - create properly structured y data
    # Combine X and y to create a proper DataFrame structure
    df_with_target = X_new.copy()
    df_with_target["target"] = y.values  # Add target column

    # Convert target to float32 to test dtype conversion
    df_with_target["target"] = df_with_target["target"].astype(np.float32)

    # Extract y as a properly indexed Series
    y_new = df_with_target.set_index(["date", "country"])["target"]

    # Transform to xarray dataset with target
    dataset_xarray_with_target = mmm._posterior_predictive_data_transformation(
        X=X_new,
        y=y_new,
        include_last_observations=False,
    )

    # Verify that the target has different dtype
    assert dataset_xarray_with_target._target.dtype == np.float32

    # Apply _set_xarray_data with target
    model_with_target = mmm._set_xarray_data(
        dataset_xarray_with_target,
        model=mmm.model.copy(),
    )

    # Check that target dtype is preserved
    assert (
        model_with_target.named_vars["target_data"].get_value().dtype
        == original_target_dtype
    )
    assert model_with_target.named_vars["target_data"].get_value().shape == (
        len(X_new[mmm.date_column].unique()),
        len(mmm.xarray_dataset.coords["country"]),
    )


def test_integer_channel_data_is_cast_to_float(multi_dim_data):
    """Integer channel data is cast to float at construction time (GH #2340)."""
    X, y = multi_dim_data

    # Verify the fixture actually produces integer channel columns
    assert X["channel_1"].dtype.kind == "i", "Fixture should produce int channel data"

    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=("country",),
    )
    mmm.build_model(X, y)

    # xarray dataset should have float channel data
    assert np.issubdtype(mmm.xarray_dataset["_channel"].dtype, np.floating)

    # The PyTensor pm.Data node should also be float
    channel_data_var = mmm.model["channel_data"]
    assert np.issubdtype(np.dtype(channel_data_var.type.dtype), np.floating)


def test_set_xarray_data_with_control_columns_preserves_dtypes(multi_dim_data):
    """Test that _set_xarray_data preserves dtypes when control columns are present."""
    X, y = multi_dim_data

    # Add control columns with specific dtypes
    X["control_1"] = np.random.randn(len(X)).astype(np.float64)
    X["control_2"] = np.random.randn(len(X)).astype(np.float64)

    # Build model with control columns
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        control_columns=["control_1", "control_2"],
    )

    mmm.build_model(X, y)

    # Store original dtypes
    original_channel_dtype = mmm.model.named_vars["channel_data"].type.dtype
    original_control_dtype = mmm.model.named_vars["control_data"].type.dtype
    original_target_dtype = mmm.model.named_vars["target_data"].type.dtype

    # Create new data with different dtypes
    X_new = X.copy()
    # Convert all numeric columns to float32
    for col in X_new.select_dtypes(include=[np.number]).columns:
        X_new[col] = X_new[col].astype(np.float32)

    # First test without target (prediction scenario)
    dataset_xarray = mmm._posterior_predictive_data_transformation(
        X=X_new,
        y=None,
        include_last_observations=False,
    )

    # Apply _set_xarray_data
    model = mmm._set_xarray_data(dataset_xarray, model=mmm.model.copy())

    # Check that data types are preserved
    assert model.named_vars["channel_data"].get_value().dtype == original_channel_dtype
    assert model.named_vars["control_data"].get_value().dtype == original_control_dtype

    # Now test with target data - create properly structured y data
    df_with_target = X_new.copy()
    df_with_target["target"] = y.values
    df_with_target["target"] = df_with_target["target"].astype(np.float32)

    # Extract y as a properly indexed Series
    y_new = df_with_target.set_index(["date", "country"])["target"]

    # Transform to xarray dataset with target
    dataset_xarray_with_target = mmm._posterior_predictive_data_transformation(
        X=X_new,
        y=y_new,
        include_last_observations=False,
    )

    # Apply _set_xarray_data with target
    model_with_target = mmm._set_xarray_data(
        dataset_xarray_with_target, model=mmm.model.copy()
    )

    # Check that all data types are preserved
    assert (
        model_with_target.named_vars["channel_data"].get_value().dtype
        == original_channel_dtype
    )
    assert (
        model_with_target.named_vars["control_data"].get_value().dtype
        == original_control_dtype
    )
    assert (
        model_with_target.named_vars["target_data"].get_value().dtype
        == original_target_dtype
    )


def test_set_xarray_data_without_target_preserves_dtypes(multi_dim_data):
    """Test that _set_xarray_data preserves dtypes when target is not provided."""
    X, y = multi_dim_data

    # Build the model
    mmm = MMM(
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
    )

    mmm.build_model(X, y)

    # Store original dtype
    original_channel_dtype = mmm.model.named_vars["channel_data"].type.dtype

    # Create new data without target
    X_new = X.copy()
    for col in ["channel_1", "channel_2", "channel_3"]:
        X_new[col] = X_new[col].astype(np.float32)

    # Transform to xarray dataset without y
    dataset_xarray = mmm._posterior_predictive_data_transformation(
        X=X_new,
        y=None,  # No target provided
        include_last_observations=False,
    )

    # Apply _set_xarray_data
    model = mmm._set_xarray_data(dataset_xarray, model=mmm.model.copy())

    # Check that channel data type is preserved
    assert model.named_vars["channel_data"].get_value().dtype == original_channel_dtype

    # Target data should remain unchanged from the original model
    # (no new target data was provided)


@pytest.mark.parametrize(
    "date_col_name",
    ["date_week", "period"],
    ids=["date_week", "period"],
)
def test_mmm_with_arbitrary_date_column_names_single_dim(
    single_dim_data, date_col_name, mock_pymc_sample
):
    """Test that MMM works with arbitrary date column names (single dimension data).

    This test validates the fix for hardcoded 'date' references by:
    1. Taking existing test data with 'date' column
    2. Renaming the date column to various arbitrary names
    3. Verifying MMM can build and fit models successfully
    4. Checking that internal coordinates use 'date' consistently
    """
    X_single, y_single = single_dim_data

    # Rename the date column to test arbitrary names
    X_renamed = X_single.rename(columns={"date": date_col_name})

    mmm = MMM(
        date_column=date_col_name,  # Use the renamed column
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # This should work without any manual renaming
    mmm.build_model(X_renamed, y_single)

    # Verify internal coordinates use 'date' consistently
    assert "date" in mmm.model.coords, (
        f"Internal model coordinates should use 'date', not '{date_col_name}'"
    )
    assert "date" in mmm.xarray_dataset.coords, (
        f"Internal xarray coordinates should use 'date', not '{date_col_name}'"
    )

    # Verify model can be fitted
    idata = mmm.fit(X_renamed, y_single, draws=50, tune=25, chains=1)
    assert isinstance(idata, xr.DataTree)

    # Test posterior predictive sampling
    pred_data = mmm.sample_posterior_predictive(
        X_renamed, extend_idata=False, random_seed=42
    )
    assert "date" in pred_data.dims, (
        "Posterior predictive should use 'date' coordinate internally"
    )


@pytest.mark.parametrize(
    "date_col_name",
    ["date_week", "period"],
    ids=["date_week", "period"],
)
def test_mmm_with_arbitrary_date_column_names_multi_dim(
    multi_dim_data, date_col_name, mock_pymc_sample
):
    """Test that MMM works with arbitrary date column names (multi-dimensional data).

    This test validates complex features work with arbitrary date column names.
    """
    X_multi, y_multi = multi_dim_data

    # Rename the date column
    X_renamed = X_multi.rename(columns={"date": date_col_name})

    mmm_multi = MMM(
        date_column=date_col_name,  # Use the renamed column
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        time_varying_intercept=True,  # Add complexity to test more code paths
        yearly_seasonality=2,
    )

    # Build and fit the model
    mmm_multi.build_model(X_renamed, y_multi)

    # Verify internal coordinates use 'date' consistently
    assert "date" in mmm_multi.model.coords
    assert "date" in mmm_multi.xarray_dataset.coords
    assert "country" in mmm_multi.model.coords  # Should preserve other dims

    # Verify model can be fitted with complex features
    idata_multi = mmm_multi.fit(X_renamed, y_multi, draws=50, tune=25, chains=1)
    assert isinstance(idata_multi, xr.DataTree)

    # Test that time-varying features work with arbitrary date names
    assert "intercept_latent_process" in mmm_multi.model.named_vars
    assert "fourier_contribution" in mmm_multi.model.named_vars

    # Test posterior predictive with new data having the same arbitrary date column name
    X_new = X_renamed.copy()
    diff_days = (X_new[date_col_name].max() - X_new[date_col_name].min()).days + 7
    X_new[date_col_name] += pd.Timedelta(days=diff_days)

    pred_data_multi = mmm_multi.sample_posterior_predictive(
        X_new, extend_idata=False, random_seed=42
    )
    assert "date" in pred_data_multi.dims
    assert "country" in pred_data_multi.dims


def test_date_column_validation_with_arbitrary_names(single_dim_data):
    """Test that proper validation occurs with arbitrary date column names."""
    X, y = single_dim_data

    # Test that specifying wrong date column name raises appropriate error
    X_renamed = X.rename(columns={"date": "week_ending"})

    mmm = MMM(
        date_column="wrong_column_name",  # This column doesn't exist
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Should raise an error because 'wrong_column_name' is not in the DataFrame
    with pytest.raises(ValueError, match=r"date_column 'wrong_column_name' not found"):
        mmm.build_model(X_renamed, y)


@pytest.mark.parametrize(
    "date_col_name",
    ["date_start", "end_date"],
    ids=["date_start", "end_date"],
)
def test_mixed_date_column_scenarios_variations(
    single_dim_data, date_col_name, mock_pymc_sample
):
    """Test edge cases with date column names that contain 'date' but aren't exactly 'date'."""
    X, y = single_dim_data

    X_test = X.rename(columns={"date": date_col_name})

    mmm = MMM(
        date_column=date_col_name,
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X_test, y)

    # Verify scaling operations work correctly
    scales = mmm.get_scales_as_xarray()
    assert "channel_scale" in scales
    assert "target_scale" in scales

    # Verify the model builds successfully
    assert hasattr(mmm, "model")
    assert hasattr(mmm, "xarray_dataset")


def test_arbitrary_date_column_with_control_variables(
    single_dim_data, mock_pymc_sample
):
    """Test that the fix works with control columns and arbitrary date column names."""
    X, y = single_dim_data

    # Scenario: Ensure the fix works with control columns
    X_with_controls = X.rename(columns={"date": "time_stamp"})
    X_with_controls["control_1"] = np.random.normal(0, 1, len(X_with_controls))
    X_with_controls["control_2"] = np.random.normal(0, 1, len(X_with_controls))

    mmm_controls = MMM(
        date_column="time_stamp",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        control_columns=["control_1", "control_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm_controls.build_model(X_with_controls, y)

    # Verify control data was processed correctly
    assert "_control" in mmm_controls.xarray_dataset
    assert "control_data" in mmm_controls.model.named_vars

    idata = mmm_controls.fit(X_with_controls, y, draws=50, tune=25, chains=1)
    assert isinstance(idata, xr.DataTree)


@pytest.mark.parametrize(
    "model_config, expected_config, expected_rv",
    [
        pytest.param(
            {"intercept_tvp_config": {"ls_lower": 0.1, "ls_upper": None}},
            None,
            dict(
                name="intercept_latent_process_raw_ls_raw",
                kind="WeibullBetaRV",
            ),
            id="weibull",
        ),
        pytest.param(
            {"intercept_tvp_config": {"ls_lower": 1, "ls_upper": 10}},
            None,
            dict(name="intercept_latent_process_raw_ls", kind="InvGammaRV"),
            id="inversegamma",
        ),
    ],
)
def test_specify_time_varying_configuration(
    single_dim_data,
    model_config,
    expected_config,
    expected_rv,
) -> None:
    X, y = single_dim_data
    expected_config = expected_config or model_config

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        control_columns=["control_1", "control_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        model_config=model_config,
        time_varying_intercept=True,
    )

    assert isinstance(mmm.model_config["intercept_tvp_config"], dict)
    assert (
        mmm.model_config["intercept_tvp_config"]
        == expected_config["intercept_tvp_config"]
    )

    mmm.build_model(X, y)

    assert (
        mmm.model[expected_rv["name"]].owner.op.core_op.__class__.__name__
        == expected_rv["kind"]
    )


class TestTimeVaryingConfigFormats:
    """Test time-varying coefficient configuration formats for API harmonization."""

    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Create minimal sample data for testing."""
        n = 20
        dates = pd.date_range("2024-01-01", periods=n, freq="W")
        rng = np.random.default_rng(12345)
        X = pd.DataFrame(
            {
                "date": dates,
                "channel_1": rng.random(n),
                "channel_2": rng.random(n),
            }
        )
        y = pd.Series(rng.random(n), name="target")
        return X, y

    def test_intercept_tvp_with_hsgp_kwargs_instance(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test time_varying_intercept=True with HSGPKwargs in model_config."""
        X, y = sample_data
        model_config = {
            "intercept_tvp_config": HSGPKwargs(
                m=50, L=None, eta_lam=1.0, ls_mu=5.0, ls_sigma=10.0, cov_func=None
            ),
        }
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            model_config=model_config,
        )
        mmm.build_model(X, y)
        assert "intercept_latent_process" in mmm.model.named_vars

    def test_intercept_tvp_with_hsgp_kwargs_dict(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test time_varying_intercept=True with dict in HSGPKwargs format."""
        X, y = sample_data
        model_config = {
            "intercept_tvp_config": {
                "m": 50,
                "L": None,
                "eta_lam": 1.0,
                "ls_mu": 5.0,
                "ls_sigma": 10.0,
                "cov_func": None,
            },
        }
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_intercept=True,
            model_config=model_config,
        )
        mmm.build_model(X, y)
        assert "intercept_latent_process" in mmm.model.named_vars

    def test_media_tvp_with_hsgp_kwargs_instance(
        self, sample_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Test time_varying_media=True with HSGPKwargs in model_config."""
        X, y = sample_data
        model_config = {
            "media_tvp_config": HSGPKwargs(
                m=50, L=None, eta_lam=1.0, ls_mu=5.0, ls_sigma=10.0, cov_func=None
            ),
        }
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            time_varying_media=True,
            model_config=model_config,
        )
        mmm.build_model(X, y)
        assert "media_temporal_latent_multiplier" in mmm.model.named_vars


def test_multidimensional_mmm_serializes_and_deserializes_dag_and_nodes(
    single_dim_data, mock_pymc_sample
):
    dag = """
    digraph {
        channel_1 -> y;
        control_1 -> channel_1;
        control_1 -> y;
    }
    """
    treatment_nodes = ["channel_1"]
    outcome_node = "y"

    X, y = single_dim_data
    y = y.rename("y")

    mmm = MMM(
        date_column="date",
        target_column="y",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dag=dag,
        treatment_nodes=treatment_nodes,
        outcome_node=outcome_node,
    )

    mmm.fit(X=X, y=y)

    mmm.save("test_model_multi")
    loaded_mmm = MMM.load("test_model_multi")

    assert loaded_mmm.dag == dag
    assert loaded_mmm.treatment_nodes == treatment_nodes
    assert loaded_mmm.outcome_node == outcome_node

    os.remove("test_model_multi")


def test_multidimensional_mmm_causal_attributes_default_treatment_nodes():
    dag = """
    digraph {
        channel_1 -> target;
        channel_2 -> target;
        control_1 -> channel_1;
        control_1 -> target;
    }
    """
    outcome_node = "target"

    with pytest.warns(
        UserWarning, match=r"No treatment nodes provided, using channel columns"
    ):
        mmm = MMM(
            date_column="date",
            target_column="target",
            channel_columns=["channel_1", "channel_2"],
            control_columns=["control_1", "control_2"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            dag=dag,
            outcome_node=outcome_node,
        )

    assert mmm.treatment_nodes == ["channel_1", "channel_2"]
    assert mmm.outcome_node == "target"


def test_multidimensional_mmm_adjustment_set_updates_control_columns():
    dag = """
    digraph {
        channel_1 -> target;
        control_1 -> channel_1;
        control_1 -> target;
    }
    """
    treatment_nodes = ["channel_1"]
    outcome_node = "target"

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        control_columns=["control_1", "control_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dag=dag,
        treatment_nodes=treatment_nodes,
        outcome_node=outcome_node,
    )

    assert mmm.control_columns == ["control_1"]


def test_multidimensional_mmm_missing_dag_does_not_initialize_causal_graph():
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    assert mmm.dag is None
    assert not hasattr(mmm, "causal_graphical_model")


def test_multidimensional_mmm_only_dag_provided_does_not_initialize_graph():
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dag="digraph {channel_1 -> target;}",
    )

    assert mmm.treatment_nodes is None
    assert mmm.outcome_node is None
    assert not hasattr(mmm, "causal_graphical_model")


def test_default_model_config_dims_include_self_dims():
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    cfg = mmm.default_model_config

    # Keys from MMM.default_model_config we want to validate here
    keys_to_check = [
        "intercept",
        "likelihood",
        "gamma_control",
        "gamma_fourier",
    ]

    for key in keys_to_check:
        assert key in cfg, f"{key} missing in default_model_config"
        prior = cfg[key]

        # Prior may be a distribution or a container (e.g., likelihood with nested sigma prior)
        # In both cases, the top-level prior should expose dims that at least include model dims
        assert hasattr(prior, "dims"), f"{key} prior does not have dims attribute"

        dims = prior.dims if isinstance(prior.dims, tuple) else (prior.dims,)
        # Ensure all model dims are present (allowing additional dims like control/fourier_mode)
        for d in mmm.dims:
            assert d in dims, f"{key} dims {dims} must include model dims {mmm.dims}"


def test_calibration_spend_reindexing_in_posterior_predictive(
    multi_dim_data, mock_pymc_sample
):
    """Test that calibration spend data is properly reindexed during posterior predictive sampling.

    This test covers the previously uncovered lines in _set_xarray_data that handle
    reindexing and dtype conversion of calibration spend data.
    """
    X, y = multi_dim_data

    # Create MMM model
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Create spend data with same structure as X
    spend_df = X.copy()
    # Add some variation to make it different from channel data
    for col in ["channel_1", "channel_2", "channel_3"]:
        spend_df[col] = spend_df[col] * 1.5

    # Create calibration data
    countries = mmm.model.coords["country"]
    channels = ["channel_1", "channel_2"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1]],
            "channel": [channels[0], channels[1]],
            "cost_per_target": [30.0, 45.0],
            "sigma": [2.0, 3.0],
        }
    )

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Add calibration
    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )

    # Fit the model
    mmm.fit(X, y, draws=50, tune=25, chains=1)

    # Create new data with different dates for posterior predictive
    # This will trigger the reindexing logic in _set_xarray_data
    X_new = X.copy()

    # Shift dates to future
    date_shift = pd.Timedelta(days=14)
    X_new["date"] = X_new["date"] + date_shift

    # Also test with some missing countries to ensure fill_value=0 works
    # Remove one country to test reindexing with missing dimensions
    X_new = X_new[X_new["country"] != countries[-1]]

    # Add some NaN values to test fillna functionality
    X_new.loc[X_new.index[0], "channel_1"] = np.nan

    # Sample posterior predictive - this will call _set_xarray_data internally
    # and execute the uncovered lines for spend data reindexing
    idata_pred = mmm.sample_posterior_predictive(
        X_new,
        extend_idata=False,
        random_seed=42,
    )

    # Verify the posterior predictive was successful
    # When extend_idata=False, it returns an xarray Dataset directly
    assert "y" in idata_pred

    # Verify that sampling succeeds without explicit spend data containers
    assert "channel_contribution_original_scale" in mmm.model.named_vars

    # Additional test: verify with include_last_observations=True
    # to test a different code path
    X_future = X.copy()
    X_future["date"] = X_future["date"] + pd.Timedelta(days=30)  # Non-overlapping dates

    idata_pred_with_last = mmm.sample_posterior_predictive(
        X_future,
        include_last_observations=True,
        extend_idata=False,
        random_seed=42,
    )

    # When extend_idata=False, it returns an xarray Dataset directly
    assert "y" in idata_pred_with_last


def test_calibration_spend_with_different_dtypes(multi_dim_data, mock_pymc_sample):
    """Test that calibration spend data dtype conversion works correctly.

    This specifically tests the dtype conversion logic in the uncovered lines.
    """
    X, y = multi_dim_data

    # Create MMM model
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Create spend data with float32 dtype (different from model's float64)
    spend_df = X.copy()
    for col in ["channel_1", "channel_2", "channel_3"]:
        spend_df[col] = spend_df[col].astype(np.float32) * 1.5

    # Create calibration data
    countries = mmm.model.coords["country"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1], countries[2]],
            "channel": ["channel_1", "channel_2", "channel_3"],
            "cost_per_target": [25.0, 35.0, 40.0],
            "sigma": [1.5, 2.5, 2.0],
        }
    )

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Add calibration
    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )

    # Fit the model
    mmm.fit(X, y, draws=50, tune=25, chains=1)

    # Create new data with float32 to test dtype conversion
    X_new = X.copy()
    X_new["date"] = X_new["date"] + pd.Timedelta(days=7)
    for col in ["channel_1", "channel_2", "channel_3"]:
        X_new[col] = X_new[col].astype(np.float32)

    # Sample posterior predictive
    idata_pred = mmm.sample_posterior_predictive(
        X_new,
        extend_idata=False,
        random_seed=42,
    )

    # Verify success
    # When extend_idata=False, it returns an xarray Dataset directly
    assert "y" in idata_pred


def test_calibration_duplicate_name_warns(multi_dim_data, mock_pymc_sample):
    """Test that re-registering calibration potentials warns and skips."""
    X, y = multi_dim_data

    # Create MMM model
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Create spend data
    spend_df = X.copy()
    for col in ["channel_1", "channel_2", "channel_3"]:
        spend_df[col] = spend_df[col] * 1.5

    # Create calibration data
    countries = mmm.model.coords["country"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1], countries[2]],
            "channel": ["channel_1", "channel_2", "channel_3"],
            "cost_per_target": [25.0, 35.0, 40.0],
            "sigma": [1.5, 2.5, 2.0],
        }
    )

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Add calibration first time
    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )

    # Re-registering should warn and skip (idempotent)
    with pytest.warns(
        UserWarning, match="Cost-per-target potentials with name 'cpt_calibration'"
    ):
        mmm.add_cost_per_target_calibration(
            data=spend_df,
            calibration_data=calibration_df,
            name_prefix="cpt_calibration",
        )


def test_calibration_shape_mismatch_error(multi_dim_data, mock_pymc_sample):
    """Test that spend data with mismatched shape raises a ValueError."""
    X, y = multi_dim_data

    # Create MMM model
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Create spend data with different shape (remove some countries)
    spend_df = X.copy()
    # Remove one country to create shape mismatch
    spend_df = spend_df[spend_df["country"] != "Chile"].copy()
    for col in ["channel_1", "channel_2", "channel_3"]:
        spend_df[col] = spend_df[col] * 1.5

    # Create calibration data
    countries = mmm.model.coords["country"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1], countries[2]],
            "channel": ["channel_1", "channel_2", "channel_3"],
            "cost_per_target": [25.0, 35.0, 40.0],
            "sigma": [1.5, 2.5, 2.0],
        }
    )

    # This should raise a shape mismatch error
    with pytest.raises(
        ValueError,
        match=r"Spend data coordinates for dim 'country' do not match model coords",
    ):
        mmm.add_cost_per_target_calibration(
            data=spend_df,
            calibration_data=calibration_df,
            name_prefix="cpt_calibration",
        )


def test_calibration_coordinate_label_mismatch_error(multi_dim_data, mock_pymc_sample):
    """Test that spend data with mismatched coord labels raises a ValueError.

    Keeps the shape identical to the model but replaces one coordinate label with
    a new label not present in model coords, so the label-equality guard triggers.
    """
    X, y = multi_dim_data

    # Create MMM model
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    # Build the model
    mmm.build_model(X, y)

    # Add original scale contribution variable first (required before calibration)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    # Create spend data with the same shape but mismatched coordinate labels
    spend_df = X.copy()
    model_countries = list(mmm.model.coords["country"])
    # Replace all rows of one existing country with a new label not in model coords
    wrong_label = str(model_countries[-1]) + "_WRONG"
    spend_df.loc[spend_df["country"] == model_countries[-1], "country"] = wrong_label
    for col in ["channel_1", "channel_2", "channel_3"]:
        spend_df[col] = spend_df[col] * 1.5

    # Calibration data uses the original model coords
    calibration_df = pd.DataFrame(
        {
            "country": [model_countries[0], model_countries[1], model_countries[2]],
            "channel": ["channel_1", "channel_2", "channel_3"],
            "cost_per_target": [25.0, 35.0, 40.0],
            "sigma": [1.5, 2.5, 2.0],
        }
    )

    # Expect label mismatch error (not just shape mismatch)
    with pytest.raises(
        ValueError,
        match=r"Spend data coordinates for dim 'country' do not match model coords:",
    ):
        mmm.add_cost_per_target_calibration(
            data=spend_df,
            calibration_data=calibration_df,
            name_prefix="cpt_calibration",
        )


def test_cost_per_target_calibration_non_alphabetical_channels(
    multi_dim_data, mock_pymc_sample
):
    """Regression test: add_cost_per_target_calibration should work when
    channel_columns are not in alphabetical order.

    _create_xarray_from_pandas alphabetically sorts the channel coordinate,
    but the model coords preserve the user-provided order.  The calibration
    method must reindex to match before comparing.
    """
    X, y = multi_dim_data

    non_alpha_channels = ["channel_2", "channel_1", "channel_3"]

    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=non_alpha_channels,
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    mmm.build_model(X, y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    spend_df = X.copy()

    countries = mmm.model.coords["country"]
    calibration_df = pd.DataFrame(
        {
            "country": [countries[0], countries[1]],
            "channel": [non_alpha_channels[0], non_alpha_channels[1]],
            "cost_per_target": [30.0, 45.0],
            "sigma": [2.0, 3.0],
        }
    )

    mmm.add_cost_per_target_calibration(
        data=spend_df,
        calibration_data=calibration_df,
        name_prefix="cpt_calibration",
    )

    assert "channel_contribution_original_scale" in mmm.model.named_vars
    obs_names = [rv.name for rv in mmm.model.observed_RVs]
    assert "cpt_calibration" in obs_names


class TestAddOriginalScaleContributionVariable:
    """Tests for add_original_scale_contribution_variable method."""

    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Create sample data for testing."""
        rng = np.random.default_rng(42)
        n_dates = 20
        dates = pd.date_range("2023-01-01", periods=n_dates, freq="W")
        X = pd.DataFrame(
            {
                "date": dates,
                "x1": rng.uniform(0.1, 1.0, n_dates),
                "x2": rng.uniform(0.1, 1.0, n_dates),
            }
        )
        y = pd.Series(rng.uniform(100, 500, n_dates), name="y")
        return X, y

    def test_multiple_contributions(self, sample_data) -> None:
        """Test adding multiple contribution variables at once."""
        X, y = sample_data
        mmm = MMM(
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            date_column="date",
            channel_columns=["x1", "x2"],
            target_column="y",
            yearly_seasonality=3,
        )
        mmm.build_model(X, y)
        mmm.add_original_scale_contribution_variable(
            var=["channel_contribution", "fourier_contribution"]
        )

        assert "channel_contribution_original_scale" in mmm.model.named_vars
        assert "fourier_contribution_original_scale" in mmm.model.named_vars

        channel_dims = mmm.model.named_vars_to_dims[
            "channel_contribution_original_scale"
        ]
        fourier_dims = mmm.model.named_vars_to_dims[
            "fourier_contribution_original_scale"
        ]
        assert channel_dims == ("date", "channel")
        assert fourier_dims == ("date", "fourier_mode")

    def test_yearly_seasonality_contribution(self, sample_data) -> None:
        """Test adding yearly_seasonality_contribution_original_scale."""
        X, y = sample_data
        mmm = MMM(
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            date_column="date",
            channel_columns=["x1", "x2"],
            target_column="y",
            yearly_seasonality=3,
        )
        mmm.build_model(X, y)
        mmm.add_original_scale_contribution_variable(
            var=["yearly_seasonality_contribution"]
        )

        assert "yearly_seasonality_contribution_original_scale" in mmm.model.named_vars
        dims = mmm.model.named_vars_to_dims[
            "yearly_seasonality_contribution_original_scale"
        ]
        assert dims == ("date",)

    def test_intercept_contribution_with_tvp(self, sample_data) -> None:
        """Test adding intercept_contribution_original_scale with time-varying intercept."""
        X, y = sample_data
        mmm = MMM(
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            date_column="date",
            channel_columns=["x1", "x2"],
            target_column="y",
            time_varying_intercept=True,
        )
        mmm.build_model(X, y)
        mmm.add_original_scale_contribution_variable(var=["intercept_contribution"])

        assert "intercept_contribution_original_scale" in mmm.model.named_vars
        dims = mmm.model.named_vars_to_dims["intercept_contribution_original_scale"]
        assert dims == ("date",)

    def test_with_geo_dims(self, multi_dim_data) -> None:
        """Test adding contribution variables with geo dimensions."""
        X, y = multi_dim_data
        mmm = MMM(
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            dims=("country",),
            yearly_seasonality=2,
        )
        mmm.build_model(X, y)
        mmm.add_original_scale_contribution_variable(
            var=["channel_contribution", "fourier_contribution"]
        )

        channel_dims = mmm.model.named_vars_to_dims[
            "channel_contribution_original_scale"
        ]
        fourier_dims = mmm.model.named_vars_to_dims[
            "fourier_contribution_original_scale"
        ]
        assert channel_dims == ("date", "country", "channel")
        assert fourier_dims == ("date", "country", "fourier_mode")


class TestDataProperty:
    """Tests for the MMM.data property."""

    def test_data_property_raises_when_no_idata(self) -> None:
        """Test that accessing .data before fitting raises ValueError."""
        mmm = MMM(
            date_column="date",
            channel_columns=["C1", "C2"],
            target_column="target",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )

        with pytest.raises(ValueError, match="idata does not exist"):
            _ = mmm.data

    def test_data_property_returns_wrapper(self, fit_mmm) -> None:
        """Test that .data returns MMMIDataWrapper with correct schema."""
        wrapper = fit_mmm.data

        assert isinstance(wrapper, MMMIDataWrapper)
        assert wrapper.idata is fit_mmm.idata
        assert wrapper.schema is not None
        # fit_mmm has dims=("country",), no controls, no seasonality, no time-varying
        assert wrapper.schema.custom_dims == ("country",)

    def test_data_property_without_custom_dims(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Test schema receives empty tuple when dims is empty."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            dims=(),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        wrapper = mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        assert wrapper.schema.custom_dims == ()

    def test_data_property_with_controls(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Test schema receives has_controls=True when control_columns set."""
        X, y = single_dim_data
        # Add a control column
        X = X.copy()
        X["control_var"] = np.random.rand(len(X))

        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            control_columns=["control_var"],
            target_column="target",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        wrapper = mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        # Verify control_data variable exists in schema
        assert "control_data" in wrapper.schema.groups["constant_data"].variables

    def test_data_property_with_seasonality(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Test schema receives has_seasonality=True when yearly_seasonality set."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            yearly_seasonality=2,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        wrapper = mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        # Verify dayofyear variable exists in schema (indicator of seasonality)
        assert "dayofyear" in wrapper.schema.groups["constant_data"].variables

    def test_data_property_with_time_varying_intercept(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Test schema receives time_varying=True when time_varying_intercept=True."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            time_varying_intercept=True,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        wrapper = mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        # Verify time_index variable exists in schema (indicator of time-varying)
        assert "time_index" in wrapper.schema.groups["constant_data"].variables

    def test_data_property_with_time_varying_media(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Test schema receives time_varying=True when time_varying_media=True."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            time_varying_media=True,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        wrapper = mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        # Verify time_index variable exists in schema (indicator of time-varying)
        assert "time_index" in wrapper.schema.groups["constant_data"].variables


class TestChannelCoordinateOrdering:
    """Regression tests for #2417: channel coordinates must preserve
    the user-provided channel_columns order, not be alphabetically sorted."""

    NON_ALPHA_CHANNELS = ["Z_tv", "A_social", "M_radio"]

    @pytest.fixture
    def shuffled_channel_data(self):
        n = 14
        dates = pd.date_range("2023-01-01", periods=n, freq="W")
        geos = ["G1", "G2"]
        rows = []
        rng = np.random.default_rng(42)
        for geo in geos:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        **{
                            ch: rng.integers(100, 500) for ch in self.NON_ALPHA_CHANNELS
                        },
                    }
                )
        df = pd.DataFrame(rows)
        y = pd.Series(rng.integers(200, 800, size=len(df)), name="target")
        return df, y

    @pytest.fixture
    def shuffled_mmm(self):
        return MMM(
            date_column="date",
            channel_columns=list(self.NON_ALPHA_CHANNELS),
            dims=("geo",),
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )

    def test_xarray_dataset_preserves_channel_order(
        self, shuffled_mmm, shuffled_channel_data
    ):
        """Regression test for #2417: xarray_dataset channel coordinate must
        match channel_columns order after xr.merge."""
        X, y = shuffled_channel_data
        shuffled_mmm.build_model(X=X, y=y)

        channels = self.NON_ALPHA_CHANNELS
        assert sorted(channels) != channels, "precondition: channels must not be sorted"

        actual = list(shuffled_mmm.xarray_dataset.coords["channel"].values)
        assert actual == channels

    def test_model_coords_preserves_channel_order(
        self, shuffled_mmm, shuffled_channel_data
    ):
        """Regression test for #2417: model_coords['channel'] must match
        channel_columns order, not alphabetical."""
        X, y = shuffled_channel_data
        shuffled_mmm.build_model(X=X, y=y)

        channels = self.NON_ALPHA_CHANNELS
        assert sorted(channels) != channels, "precondition: channels must not be sorted"

        actual = list(shuffled_mmm.model_coords["channel"])
        assert actual == channels

    def test_idata_preserves_channel_order(
        self, shuffled_mmm, shuffled_channel_data, mock_pymc_sample
    ):
        """Regression test for #2417: InferenceData posterior channel coordinate
        must match channel_columns order."""
        X, y = shuffled_channel_data
        shuffled_mmm.fit(X=X, y=y)

        channels = self.NON_ALPHA_CHANNELS
        assert sorted(channels) != channels, "precondition: channels must not be sorted"

        posterior_channels = list(shuffled_mmm.idata.posterior.coords["channel"].values)
        assert posterior_channels == channels

    def test_data_wrapper_channels_preserves_order(
        self, shuffled_mmm, shuffled_channel_data, mock_pymc_sample
    ):
        """Regression test for #2417: MMMIDataWrapper.channels must match
        channel_columns order."""
        X, y = shuffled_channel_data
        shuffled_mmm.fit(X=X, y=y)

        channels = self.NON_ALPHA_CHANNELS
        assert sorted(channels) != channels, "precondition: channels must not be sorted"

        wrapper = shuffled_mmm.data
        assert isinstance(wrapper, MMMIDataWrapper)
        assert wrapper.channels == channels

    def test_posterior_predictive_data_transformation_preserves_channel_order(
        self, shuffled_mmm, shuffled_channel_data, mock_pymc_sample
    ):
        """Regression test for #2417: _posterior_predictive_data_transformation
        must return a dataset with channel coordinates in user-provided order."""
        X, y = shuffled_channel_data
        shuffled_mmm.fit(X=X, y=y)

        channels = self.NON_ALPHA_CHANNELS
        assert sorted(channels) != channels

        dataset = shuffled_mmm._posterior_predictive_data_transformation(X=X)
        actual = list(dataset.coords["channel"].values)
        assert actual == channels

        future_dates = pd.date_range(
            "2023-05-01", periods=X["date"].nunique(), freq="W"
        )
        X_future = X.copy()
        X_future["date"] = np.tile(future_dates, len(X) // len(future_dates))
        dataset_with_last = shuffled_mmm._posterior_predictive_data_transformation(
            X=X_future, include_last_observations=True
        )
        actual_with_last = list(dataset_with_last.coords["channel"].values)
        assert actual_with_last == channels

    def test_posterior_predictive_data_transformation_preserves_values(
        self, mock_pymc_sample
    ):
        """Regression test for #2417: channel VALUES must be mapped to the
        correct channel LABELS after _posterior_predictive_data_transformation.
        Uses distinct spend levels per channel so a swap is detectable."""
        channels = self.NON_ALPHA_CHANNELS
        n = 14
        dates = pd.date_range("2023-01-01", periods=n, freq="W")
        geos = ["G1", "G2"]
        rng = np.random.default_rng(99)
        rows = []
        for geo in geos:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "Z_tv": rng.integers(800, 1200),
                        "A_social": rng.integers(1, 10),
                        "M_radio": rng.integers(100, 300),
                    }
                )
        df = pd.DataFrame(rows)
        y = pd.Series(rng.integers(200, 800, size=len(df)), name="target")

        mmm = MMM(
            date_column="date",
            channel_columns=list(channels),
            dims=("geo",),
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X=df, y=y)

        dataset = mmm._posterior_predictive_data_transformation(X=df)
        z_tv_mean = float(dataset._channel.sel(channel="Z_tv").mean())
        a_social_mean = float(dataset._channel.sel(channel="A_social").mean())
        assert z_tv_mean > a_social_mean * 10, (
            f"Z_tv mean ({z_tv_mean:.1f}) should be >> A_social mean "
            f"({a_social_mean:.1f}); values are likely swapped"
        )

    def test_posterior_predictive_data_transformation_preserves_control_order(
        self, mock_pymc_sample
    ):
        """Regression test for #2417: control coordinate order must be
        preserved through _posterior_predictive_data_transformation."""
        channels = ["Z_tv", "A_social"]
        controls = ["Z_ctrl", "A_ctrl"]
        n = 14
        dates = pd.date_range("2023-01-01", periods=n, freq="W")
        geos = ["G1", "G2"]
        rng = np.random.default_rng(42)
        rows = []
        for geo in geos:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "Z_tv": rng.integers(100, 500),
                        "A_social": rng.integers(100, 500),
                        "Z_ctrl": rng.integers(50, 100),
                        "A_ctrl": rng.integers(1, 5),
                    }
                )
        df = pd.DataFrame(rows)
        y = pd.Series(rng.integers(200, 800, size=len(df)), name="target")

        mmm = MMM(
            date_column="date",
            channel_columns=channels,
            control_columns=controls,
            dims=("geo",),
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X=df, y=y)

        dataset = mmm._posterior_predictive_data_transformation(X=df)
        assert sorted(controls) != controls, "precondition: controls not alphabetical"
        assert list(dataset.coords["channel"].values) == channels
        assert list(dataset.coords["control"].values) == controls


class TestDatasetInputCoordinateOrder:
    """Regression tests for #3139.

    Prediction paths write new data into the model positionally, in
    ``channel_columns`` / ``control_columns`` order. A model built from an
    ``xr.Dataset`` whose ``channel`` and ``control`` coordinates run in another
    order must still pair each fitted parameter with its own channel's or
    control's data.
    """

    CHANNELS = ["x1", "x2"]
    CONTROLS = ["a", "b"]

    @staticmethod
    def _dataset(dates: pd.DatetimeIndex) -> xr.Dataset:
        """Distinct data per label, coordinates in the reverse of the constructor's."""
        t = np.arange(len(dates), dtype=float)
        return xr.Dataset(
            {
                "_channel": (
                    ("date", "channel"),
                    np.column_stack([t + 10.0, t + 1.0]),
                ),
                "_control": (("date", "control"), np.tile([2.0, 1.0], (len(dates), 1))),
            },
            coords={"date": dates, "channel": ["x2", "x1"], "control": ["b", "a"]},
        )

    @pytest.fixture
    def dates(self) -> pd.DatetimeIndex:
        return pd.date_range("2024-01-07", periods=30, freq="W-SUN")

    @pytest.fixture
    def fitted_mmm(self, dates) -> MMM:
        ds = self._dataset(dates).assign(
            _target=("date", np.linspace(5.0, 10.0, len(dates)))
        )
        mmm = MMM(
            date_column="date",
            target_column="y",
            channel_columns=self.CHANNELS,
            control_columns=self.CONTROLS,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(ds)
        with mmm.model:
            idata = pm.sample_prior_predictive(draws=5, random_seed=0)
        idata["/posterior"] = idata["/prior"].to_dataset()
        mmm.idata = idata
        return mmm

    @pytest.mark.parametrize("as_frame", [False, True], ids=["dataset", "dataframe"])
    def test_sample_posterior_predictive_pairs_parameters_with_their_data(
        self, fitted_mmm, dates, as_frame
    ):
        new_data = self._dataset(dates)
        X = (
            pd.concat(
                [new_data["_channel"].to_pandas(), new_data["_control"].to_pandas()],
                axis=1,
            ).reset_index()
            if as_frame
            else new_data
        )

        fitted_mmm.sample_posterior_predictive(X, progressbar=False, random_seed=0)

        written = fitted_mmm.idata["posterior_predictive_constant_data"]
        for dim, var, source in [
            ("channel", "channel_data", "_channel"),
            ("control", "control_data", "_control"),
        ]:
            # Posterior draws are substituted by position, so position i of the
            # data must hold the label the parameter at position i was fit to.
            fit_labels = list(fitted_mmm.idata.posterior.coords[dim].values)
            np.testing.assert_array_equal(
                written[var].transpose("date", dim).values,
                new_data[source].sel({dim: fit_labels}).values,
                err_msg=dim,
            )

    def test_create_optimization_model_pairs_parameters_with_their_data(
        self, fitted_mmm, dates
    ):
        fit_labels = {
            dim: list(fitted_mmm.model.coords[dim]) for dim in ("channel", "control")
        }

        opt_model = fitted_mmm.create_optimization_model(dates[10], dates[15])

        # Row 0 is a carry-in date, where both channels and controls hold their
        # observed values. Before #3139 the channels lined up by accident (the
        # carry-in spend was copied in the model's own order); the controls did
        # not.
        observed = self._dataset(dates).sel(date=dates[8])
        np.testing.assert_array_equal(
            opt_model["channel_data"].get_value()[0],
            observed["_channel"].sel(channel=fit_labels["channel"]).values,
        )
        np.testing.assert_array_equal(
            opt_model["control_data"].get_value()[0],
            observed["_control"].sel(control=fit_labels["control"]).values,
        )


class TestDatasetInputDimOrder:
    """Regression tests for #3224.

    The dims of a Dataset variable are named, so their order must not matter. A
    model built from an ``xr.Dataset`` whose media, controls or target are laid
    out in another order than ``("date", *dims, "channel")`` must still predict
    on, and carry in, each value at its own labels.
    """

    CHANNELS = ["tv", "radio"]
    CONTROLS = ["price", "promo"]
    N_DATES = 12

    @classmethod
    def _dataset(cls, n_geos: int) -> xr.Dataset:
        """Distinct values per cell, every variable in the canonical layout."""
        rng = np.random.default_rng(0)
        coords = {
            "date": pd.date_range("2024-01-01", periods=cls.N_DATES, freq="W-MON"),
            "geo": [f"g{i}" for i in range(n_geos)],
        }
        media = xr.DataArray(
            rng.uniform(0.5, 1.5, (cls.N_DATES, n_geos, len(cls.CHANNELS))),
            dims=("date", "geo", "channel"),
            coords={**coords, "channel": cls.CHANNELS},
        )
        control = xr.DataArray(
            rng.uniform(0.0, 1.0, (cls.N_DATES, n_geos, len(cls.CONTROLS))),
            dims=("date", "geo", "control"),
            coords={**coords, "control": cls.CONTROLS},
        )
        target = media.sum("channel") + control.sum("control")
        return xr.Dataset({"media": media, "_control": control, "target": target})

    @classmethod
    def _model(cls, X: xr.Dataset) -> MMM:
        """Build from X; prior draws stand in for the posterior (no sampling)."""
        mmm = MMM(
            date_column="date",
            target_column="y",
            channel_columns=cls.CHANNELS,
            control_columns=cls.CONTROLS,
            dims=("geo",),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(X)
        with mmm.model:
            idata = pm.sample_prior_predictive(draws=4, random_seed=1)
        idata["/posterior"] = idata["/prior"].to_dataset()
        mmm.idata = idata
        return mmm

    @staticmethod
    def _data_by_label(model: pm.Model, name: str) -> xr.DataArray:
        """The current value of a ``pm.Data`` node, labelled by its declared dims."""
        dims = model.named_vars_to_dims[name]
        return xr.DataArray(
            model[name].get_value(),
            dims=dims,
            coords={dim: np.asarray(model.coords[dim]) for dim in dims},
        )

    # (variable, layout, number of geos). With two geos the swapped axes have
    # the same length as the two channels or controls, so a positional write
    # does not raise and silently transposes the data instead.
    LAYOUTS = {
        "media_geo_first": ("media", ("geo", "date", "channel"), 3),
        "media_channel_before_geo_same_length": (
            "media",
            ("date", "channel", "geo"),
            2,
        ),
        "control_date_last": ("_control", ("control", "geo", "date"), 3),
        "control_before_geo_same_length": (
            "_control",
            ("date", "control", "geo"),
            2,
        ),
        "target_geo_first": ("target", ("geo", "date"), 3),
    }

    @pytest.mark.parametrize("layout", list(LAYOUTS))
    def test_predicting_on_training_dataset_reproduces_in_sample(self, layout):
        var, dims, n_geos = self.LAYOUTS[layout]
        X = self._dataset(n_geos)
        X[var] = X[var].transpose(*dims)
        mmm = self._model(X)

        names = ["channel_contribution", "control_contribution"]
        pred = mmm.sample_posterior_predictive(
            X,
            var_names=names,
            combined=False,
            extend_idata=False,
            progressbar=False,
            random_seed=2,
        )

        for name in names:
            in_sample = mmm.idata.posterior[name]
            np.testing.assert_allclose(
                pred[name].values,
                in_sample.transpose(*pred[name].dims).values,
                err_msg=name,
            )

    # On `main` the square media layout passes by accident (the carry-in copy
    # and `_set_xarray_data` transpose the spend twice, which restores it), so
    # it cannot detect the bug. It is kept so that it passes here for the right
    # reason: the spend is written by label.
    @pytest.mark.parametrize("layout", list(LAYOUTS))
    def test_create_optimization_model_holds_observed_values(self, layout):
        var, dims, n_geos = self.LAYOUTS[layout]
        observed = self._dataset(n_geos)
        X = observed.copy()
        X[var] = X[var].transpose(*dims)
        mmm = self._model(X)
        dates = observed.coords["date"].to_index()

        opt_model = mmm.create_optimization_model(dates[6], dates[8])

        # The window and its carry-over lie inside the training data, so the
        # controls hold their observed values throughout and the spend does on
        # the carry-in dates before the window.
        channel_data = self._data_by_label(opt_model, "channel_data")
        carry_in = dates[dates < dates[6]].intersection(channel_data.date.to_index())
        assert len(carry_in) == 2
        np.testing.assert_allclose(
            channel_data.sel(date=carry_in).values,
            observed["media"].sel(date=carry_in).transpose(*channel_data.dims).values,
        )
        control_data = self._data_by_label(opt_model, "control_data")
        np.testing.assert_allclose(
            control_data.values,
            observed["_control"]
            .sel(date=control_data.date.values)
            .transpose(*control_data.dims)
            .values,
        )


class TestCustomDimLabelAlignment:
    """Regression tests for #3222.

    Prediction writes new data into the model by position. A ``DataFrame`` input
    comes out with its custom-dim labels sorted, while an ``xr.Dataset`` keeps its
    own order, so the prediction input has to be aligned to the model's labels
    first, or each geo silently receives another geo's data.
    """

    GEOS = ["north", "east", "south"]  # not sorted: east, north, south
    SEGMENTS = ["b", "a"]  # not sorted; an effect-only dim, not a panel dim
    CHANNELS = ["tv", "radio"]
    CONTROLS = ["price"]

    @pytest.fixture
    def dataset(self) -> xr.Dataset:
        """Panel data on unsorted geos, with values that differ by geo."""
        dates = pd.date_range("2024-01-01", periods=8, freq="W-MON")
        rng = np.random.default_rng(0)
        n_dates, n_geos = len(dates), len(self.GEOS)
        level = np.array([1.0, 10.0, 100.0])[None, :]
        media = level[..., None] * rng.uniform(0.5, 1.5, (n_dates, n_geos, 2))
        # The first date holds the largest spend and target, so a model built on
        # the first dates has the same data-derived scales as one built on all.
        media[0] = 2.0 * level[0][:, None]
        control = level[..., None] * rng.uniform(0.5, 1.5, (n_dates, n_geos, 1))
        promo = (
            level[..., None]
            * np.array([1.0, 3.0])
            * rng.uniform(0.5, 1.5, (n_dates, n_geos, len(self.SEGMENTS)))
        )
        return xr.Dataset(
            {
                "media": (("date", "geo", "channel"), media),
                "_control": (("date", "geo", "control"), control),
                "promo": (("date", "geo", "segment"), promo),
                "target": (("date", "geo"), media.sum(axis=-1)),
            },
            coords={
                "date": dates,
                "geo": self.GEOS,
                "segment": self.SEGMENTS,
                "channel": self.CHANNELS,
                "control": self.CONTROLS,
            },
        )

    @staticmethod
    def _as_frame(ds: xr.Dataset) -> pd.DataFrame:
        """Return the same channels, controls and target as a long DataFrame."""
        return pd.concat(
            [
                ds["media"].to_dataset("channel").to_dataframe(),
                ds["_control"].to_dataset("control").to_dataframe(),
                ds["target"].to_dataframe(name="y"),
            ],
            axis=1,
        ).reset_index()

    def _mmm_with_known_posterior(self, X, mu_effects=()) -> MMM:
        """Build the model and use prior draws as the posterior."""
        mmm = MMM(
            date_column="date",
            target_column="y",
            channel_columns=self.CHANNELS,
            control_columns=self.CONTROLS,
            dims=("geo",),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        for effect in mu_effects:
            mmm.add_mu_effect(effect)
        mmm.build_model(X)
        with mmm.model:
            idata = pm.sample_prior_predictive(draws=4, random_seed=1)
        idata["/posterior"] = idata["/prior"].to_dataset()
        mmm.idata = idata
        return mmm

    def _inputs(self, dataset: xr.Dataset) -> dict:
        return {
            "dataset": dataset,
            "sorted_dataset": dataset.sortby("geo"),
            "dataframe": self._as_frame(dataset),
        }

    @pytest.mark.parametrize(
        "build_from, predict_with",
        [
            ("dataset", "dataframe"),
            ("dataframe", "dataset"),
            ("dataset", "sorted_dataset"),
        ],
        ids=["dataset_then_dataframe", "dataframe_then_dataset", "reordered_dataset"],
    )
    def test_sample_posterior_predictive_reproduces_in_sample_by_label(
        self, dataset, build_from, predict_with
    ):
        inputs = self._inputs(dataset)
        mmm = self._mmm_with_known_posterior(inputs[build_from])

        pred = mmm.sample_posterior_predictive(
            inputs[predict_with],
            var_names=["channel_contribution", "control_contribution"],
            combined=False,
            progressbar=False,
            random_seed=0,
        )

        # Predicting on the training data must give back the in-sample values of
        # every geo, whatever the order of the labels in the input.
        for var in ["channel_contribution", "control_contribution"]:
            in_sample = mmm.idata.posterior[var]
            np.testing.assert_allclose(
                pred[var].transpose(*in_sample.dims).sel(geo=self.GEOS).values,
                in_sample.sel(geo=self.GEOS).values,
                err_msg=var,
            )
        written_target = mmm.idata.posterior_predictive_constant_data["target_data"]
        np.testing.assert_allclose(
            written_target.transpose("date", "geo").sel(geo=self.GEOS).values,
            dataset["target"].sel(geo=self.GEOS).values,
        )

    @pytest.mark.parametrize("reordered", ["dataframe", "sorted_dataset"])
    def test_include_last_observations_aligns_custom_dims_by_label(
        self, dataset, reordered
    ):
        n_train = 5
        future = self._inputs(dataset.isel(date=slice(n_train, None)))
        mmm = self._mmm_with_known_posterior(dataset.isel(date=slice(None, n_train)))
        # Same seed and same scales: the model on all dates draws the same
        # parameters, so its in-sample values on the last dates are the truth.
        full = self._mmm_with_known_posterior(dataset)

        pred = mmm.sample_posterior_predictive(
            future[reordered],
            include_last_observations=True,
            var_names=["channel_contribution"],
            extend_idata=False,
            combined=False,
            progressbar=False,
            random_seed=0,
        )["channel_contribution"]

        in_sample = full.idata.posterior["channel_contribution"].isel(
            date=slice(n_train, None)
        )
        np.testing.assert_allclose(
            pred.transpose(*in_sample.dims).sel(geo=self.GEOS).values,
            in_sample.sel(geo=self.GEOS).values,
        )

    def test_mu_effect_data_vars_align_by_label(self, dataset):
        class PromoEffect(DataVarMuEffect):
            data_vars: list[str] = ["promo"]
            prefix: str = "promo"

            def create_effect(self, mmm):  # type: ignore
                contribution = pmd.Deterministic(
                    f"{self.prefix}_contribution", 0.1 * mmm.model["promo"]
                )
                return contribution.sum("segment")

        mmm = self._mmm_with_known_posterior(dataset, mu_effects=[PromoEffect()])

        # `geo` is a panel dim, `segment` only belongs to the effect's data.
        pred = mmm.sample_posterior_predictive(
            dataset.sortby("geo").sortby("segment"),
            var_names=["promo_contribution"],
            extend_idata=False,
            combined=False,
            progressbar=False,
            random_seed=0,
        )

        in_sample = mmm.idata.posterior["promo_contribution"]
        labels = {"geo": self.GEOS, "segment": self.SEGMENTS}
        np.testing.assert_allclose(
            pred["promo_contribution"].transpose(*in_sample.dims).sel(labels).values,
            in_sample.sel(labels).values,
        )

    def test_missing_labels_are_zero_filled_by_label(self, dataset):
        """Pin the existing contract: geos absent from X are filled with zeros.

        This already holds on main. It guards the rewritten label alignment, and
        is not a regression test.
        """
        mmm = self._mmm_with_known_posterior(self._as_frame(dataset))
        subset = ["south", "north"]

        pred = mmm.sample_posterior_predictive(
            dataset.sel(geo=subset),
            var_names=["channel_contribution"],
            extend_idata=False,
            combined=False,
            progressbar=False,
            random_seed=0,
        )["channel_contribution"]

        in_sample = mmm.idata.posterior["channel_contribution"]
        np.testing.assert_allclose(
            pred.transpose(*in_sample.dims).sel(geo=subset).values,
            in_sample.sel(geo=subset).values,
        )
        np.testing.assert_array_equal(pred.sel(geo="east").values, 0.0)

    @pytest.mark.parametrize(
        "geos",
        [["north", "east", "south", "west"], ["north", "east", "west"]],
        ids=["extra_label", "relabelled"],
    )
    def test_labels_unknown_to_the_model_raise(self, dataset, geos):
        mmm = self._mmm_with_known_posterior(dataset)
        X = dataset.reindex(geo=geos, fill_value=1.0)

        with pytest.raises(ValueError, match=r"does not have.*west"):
            mmm.sample_posterior_predictive(X, extend_idata=False, progressbar=False)


class TestComputeMeanContributionsOverTime:
    """Tests for compute_mean_contributions_over_time method."""

    def test_channels_only(self, single_dim_data, mock_pymc_sample) -> None:
        """Channels + intercept only (no controls, no seasonality)."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        result = mmm.compute_mean_contributions_over_time()

        assert isinstance(result, pd.DataFrame)
        n_dates = X["date"].nunique()
        assert result.shape[0] == n_dates
        expected_columns = ["date", "channel_1", "channel_2", "channel_3", "intercept"]
        assert result.columns.tolist() == expected_columns

    def test_with_controls_and_seasonality(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Full model with controls and yearly seasonality."""
        X, y = single_dim_data
        X = X.copy()
        X["ctrl"] = np.random.default_rng(0).uniform(size=len(X))
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            control_columns=["ctrl"],
            target_column="target",
            yearly_seasonality=2,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        result = mmm.compute_mean_contributions_over_time()

        assert isinstance(result, pd.DataFrame)
        expected_columns = [
            "date",
            "channel_1",
            "channel_2",
            "channel_3",
            "ctrl",
            "yearly_seasonality",
            "intercept",
        ]
        assert result.columns.tolist() == expected_columns

    def test_multi_dimensional(self, multi_dim_data, mock_pymc_sample) -> None:
        """Extra panel dimensions (e.g. country) produce additional columns."""
        X, y = multi_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            dims=("country",),
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        result = mmm.compute_mean_contributions_over_time()

        assert isinstance(result, pd.DataFrame)
        assert "country" in result.columns
        assert "date" in result.columns
        n_dates = X["date"].nunique()
        n_countries = X["country"].nunique()
        assert result.shape[0] == n_dates * n_countries
        for ch in ["channel_1", "channel_2", "channel_3"]:
            assert ch in result.columns
        assert "intercept" in result.columns

    def test_original_scale_values(self, single_dim_data, mock_pymc_sample) -> None:
        """Verify values match manual target_scale multiplication."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        result = mmm.compute_mean_contributions_over_time()

        target_scale = mmm.idata.constant_data["target_scale"].values
        scaled_channel = mmm.idata.posterior["channel_contribution"].mean(
            dim=("chain", "draw")
        )
        expected_channel = (scaled_channel * target_scale).values

        actual_channel = result[["channel_1", "channel_2", "channel_3"]].values
        np.testing.assert_allclose(actual_channel, expected_channel, rtol=1e-6)

    def test_with_time_varying_intercept(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Time-varying intercept produces a per-date intercept column."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            time_varying_intercept=True,
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        result = mmm.compute_mean_contributions_over_time()

        assert isinstance(result, pd.DataFrame)
        assert "intercept" in result.columns
        n_dates = X["date"].nunique()
        assert result.shape[0] == n_dates

        target_scale = mmm.idata.constant_data["target_scale"].values
        scaled_intercept = mmm.idata.posterior["intercept_contribution"].mean(
            dim=("chain", "draw")
        )
        expected_intercept = (scaled_intercept * target_scale).values

        np.testing.assert_allclose(
            result["intercept"].values, expected_intercept, rtol=1e-6
        )

    def test_no_target_scale_dim_in_output(
        self, single_dim_data, mock_pymc_sample
    ) -> None:
        """Synthetic target_scale dimensions must not leak into the DataFrame."""
        X, y = single_dim_data
        mmm = MMM(
            date_column="date",
            channel_columns=["channel_1", "channel_2", "channel_3"],
            target_column="target",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X, y)

        ts = mmm.idata.constant_data["target_scale"]
        mmm.idata.constant_data["target_scale"] = ts.expand_dims("target_scale_dim_0")

        result = mmm.compute_mean_contributions_over_time()

        leak_cols = [c for c in result.columns if "target_scale" in c]
        assert leak_cols == [], f"Unexpected columns: {leak_cols}"

    def test_raises_without_idata(self) -> None:
        """Method raises ValueError before fitting."""
        mmm = MMM(
            date_column="date",
            channel_columns=["ch"],
            target_column="y",
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        with pytest.raises(ValueError, match="idata"):
            mmm.compute_mean_contributions_over_time()


class TestChannelOrderingIntegration:
    """End-to-end integration regression test for issues #2323 and #2417.

    Exercises the complete pipeline with non-alphabetical channel and control
    names from a single data setup: build -> fit -> predict -> optimize -> ROAS.
    """

    CHANNELS = ["Z_tv", "A_social", "M_radio"]
    CONTROLS = ["Z_ctrl", "A_ctrl"]

    @pytest.fixture(scope="class")
    def integration_model(self, mock_pymc_sample):
        """Build and fit an MMM with non-alphabetical channels/controls
        and distinct per-channel spend levels."""
        n = 14
        dates = pd.date_range("2023-01-01", periods=n, freq="W")
        geos = ["G1", "G2"]
        rng = np.random.default_rng(42)

        rows = []
        for geo in geos:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "Z_tv": rng.integers(800, 1200),
                        "A_social": rng.integers(1, 10),
                        "M_radio": rng.integers(100, 300),
                        "Z_ctrl": rng.integers(50, 100),
                        "A_ctrl": rng.integers(1, 5),
                    }
                )
        df = pd.DataFrame(rows)
        y = pd.Series(rng.integers(200, 800, size=len(df)), name="target")

        mmm = MMM(
            date_column="date",
            channel_columns=list(self.CHANNELS),
            control_columns=list(self.CONTROLS),
            dims=("geo",),
            target_column="target",
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )
        mmm.fit(X=df, y=y, progressbar=False)
        mmm.sample_posterior_predictive(
            X=df, extend_idata=True, combined=True, progressbar=False
        )

        return mmm, df, y

    def test_precondition_channels_not_alphabetical(self, integration_model):
        """Guard: channels and controls must not be alphabetically sorted."""
        mmm, _, _ = integration_model
        assert sorted(self.CHANNELS) != self.CHANNELS
        assert sorted(self.CONTROLS) != self.CONTROLS
        assert list(mmm.channel_columns) == self.CHANNELS
        assert list(mmm.control_columns) == self.CONTROLS

    def test_build_preserves_channel_order(self, integration_model):
        """xarray_dataset, model_coords, and idata must preserve user order
        for both channels and controls."""
        mmm, _, _ = integration_model
        assert list(mmm.xarray_dataset.coords["channel"].values) == self.CHANNELS
        assert list(mmm.model_coords["channel"]) == self.CHANNELS
        assert list(mmm.idata.posterior.coords["channel"].values) == self.CHANNELS
        assert list(mmm.xarray_dataset.coords["control"].values) == self.CONTROLS

    def test_prediction_transform_preserves_order(self, integration_model):
        """_posterior_predictive_data_transformation must preserve user order
        for both channels and controls, with and without include_last_observations."""
        mmm, df, _y = integration_model

        dataset = mmm._posterior_predictive_data_transformation(X=df)
        assert list(dataset.coords["channel"].values) == self.CHANNELS
        assert list(dataset.coords["control"].values) == self.CONTROLS

        future_dates = pd.date_range(
            "2023-05-01", periods=df["date"].nunique(), freq="W"
        )
        df_future = df.copy()
        df_future["date"] = np.tile(future_dates, len(df) // len(future_dates))
        dataset_with_last = mmm._posterior_predictive_data_transformation(
            X=df_future, include_last_observations=True
        )
        assert list(dataset_with_last.coords["channel"].values) == self.CHANNELS
        assert list(dataset_with_last.coords["control"].values) == self.CONTROLS

    def test_prediction_transform_values_match_channels(self, integration_model):
        """Channel and control VALUES must be mapped to the correct LABELS.
        Z_tv spend (800-1200) must be >> A_social spend (1-10); if alphabetical
        sorting swapped them, this assertion fails."""
        mmm, df, _y = integration_model

        dataset = mmm._posterior_predictive_data_transformation(X=df)

        z_tv_mean = float(dataset._channel.sel(channel="Z_tv").mean())
        a_social_mean = float(dataset._channel.sel(channel="A_social").mean())
        assert z_tv_mean > a_social_mean * 10, (
            f"Z_tv ({z_tv_mean:.1f}) should be >> A_social ({a_social_mean:.1f}); "
            "values are likely swapped due to alphabetical sorting"
        )

        z_ctrl_mean = float(dataset._control.sel(control="Z_ctrl").mean())
        a_ctrl_mean = float(dataset._control.sel(control="A_ctrl").mean())
        assert z_ctrl_mean > a_ctrl_mean * 5, (
            f"Z_ctrl ({z_ctrl_mean:.1f}) should be >> A_ctrl ({a_ctrl_mean:.1f}); "
            "values are likely swapped due to alphabetical sorting"
        )

    def test_optimizer_asymmetric_bounds_respected(self, integration_model):
        """Regression for #2323: asymmetric bounds must apply to the correct
        channels. Z_tv (first in user order) gets the tightest upper bound;
        if bounds were applied alphabetically, it would get A_social's looser bound."""
        mmm, _, _ = integration_model
        channels = list(mmm.channel_columns)
        geos = list(mmm.model_coords["geo"])

        wrapper = BudgetOptimizerWrapper(
            model=mmm,
            start_date="2023-04-01",
            end_date="2023-06-01",
        )

        total = 100.0
        n_ch = len(channels)
        bounds_dict = {
            ch: (0.0, total * (i + 1) / n_ch) for i, ch in enumerate(channels)
        }
        bounds_da = xr.DataArray(
            [[list(bounds_dict[ch]) for ch in channels] for _ in geos],
            dims=["geo", "channel", "bound"],
            coords={"geo": geos, "channel": channels, "bound": ["lower", "upper"]},
        )

        optimal_budgets, result = wrapper.optimize_budget(
            budget=total, budget_bounds=bounds_da
        )
        assert result.success
        for ch in channels:
            vals = optimal_budgets.sel(channel=ch).values
            lo, hi = bounds_dict[ch]
            assert np.all(vals >= lo - 1e-6) and np.all(vals <= hi + 1e-6), (
                f"{ch} allocation {vals} outside bounds [{lo}, {hi}]"
            )

    def test_roas_channel_coordinate_order(self, integration_model):
        """ROAS result from incrementality module must have user-ordered
        channel coordinates."""
        mmm, _, _ = integration_model
        roas = mmm.incrementality.contribution_over_spend(frequency="all_time").rename(
            "roas"
        )
        assert list(roas.coords["channel"].values) == self.CHANNELS

    def test_roas_matches_ground_truth(self, integration_model):
        """ROAS from contribution_over_spend must equal
        incremental_contribution / spend per channel."""
        mmm, _, _ = integration_model
        roas = mmm.incrementality.contribution_over_spend(frequency="all_time").rename(
            "roas"
        )

        incremental = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", counterfactual_spend_factor=0.0
        )
        spend = mmm.data.aggregate_time(
            period="all_time", method="sum"
        ).get_channel_spend()
        expected_roas = incremental / xr.where(spend == 0, np.nan, spend)
        xr.testing.assert_allclose(roas, expected_roas)

    def test_sample_posterior_predictive_channel_order(self, integration_model):
        """After sample_posterior_predictive, the data set into the model
        must use user-ordered channel and control coordinates."""
        mmm, df, _ = integration_model
        idata = mmm.sample_posterior_predictive(
            X=df,
            extend_idata=False,
            combined=True,
            progressbar=False,
            # Sample variables with channel/control dims
            var_names=[mmm.output_var, "channel_contribution", "control_contribution"],
        )
        assert (
            list(idata.coords["channel"])
            == list(mmm.model.coords["channel"])
            == self.CHANNELS
        )
        assert (
            list(idata.coords["control"])
            == list(mmm.model.coords["control"])
            == self.CONTROLS
        )


def test_add_original_scale_contribution_variable_idempotent(multi_dim_data):
    """Issue #2367: calling add_original_scale_contribution_variable twice
    should not create duplicate nodes."""
    X, y = multi_dim_data
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(X, y)

    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])
    assert "channel_contribution_original_scale" in mmm.model.named_vars

    with pytest.warns(
        UserWarning, match=r"channel_contribution_original_scale already in the model"
    ):
        mmm.add_original_scale_contribution_variable(var=["channel_contribution"])
    assert "channel_contribution_original_scale" in mmm.model.named_vars


def test_iterative_workflow(multi_dim_data, mock_pymc_sample):
    """Issue #2226: calling sample_posterior_predictive() multiple times should not fail."""
    mmm = MMM(
        date_column="date",
        target_column="target",
        channel_columns=["channel_1", "channel_2", "channel_3"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )

    X, y = multi_dim_data
    full_pp_sizes = {"chain": 1, "draw": 10, "date": 7, "country": 3}
    full_cd_sizes = {"date": 7, "country": 3, "channel": 3}
    reduced_X = X[::10]
    reduced_y = y[::10]
    reduced_pp_sizes = full_pp_sizes | {"date": 3}
    reduced_cd_sizes = full_cd_sizes | {"date": 3}

    # Test loses most of its meaning if these are not different
    assert full_pp_sizes != reduced_pp_sizes
    assert full_cd_sizes != reduced_cd_sizes

    mmm.fit(X, y, chains=1, draws=10)
    mmm.sample_posterior_predictive(X)
    assert dict(mmm.idata.posterior_predictive.sizes) == full_pp_sizes
    assert dict(mmm.idata.posterior_predictive_constant_data.sizes) == full_cd_sizes

    # Second call should succeed (not raise)
    mmm.sample_posterior_predictive(X)
    assert dict(mmm.idata.posterior_predictive.sizes) == full_pp_sizes
    assert dict(mmm.idata.posterior_predictive_constant_data.sizes) == full_cd_sizes

    # Call with new shapes
    mmm.sample_posterior_predictive(reduced_X)
    assert dict(mmm.idata.posterior_predictive.sizes) == reduced_pp_sizes
    assert dict(mmm.idata.posterior_predictive_constant_data.sizes) == reduced_cd_sizes

    # Fit with new shapes
    mmm.fit(reduced_X, reduced_y)
    mmm.sample_posterior_predictive(reduced_X)
    assert dict(mmm.idata.posterior_predictive.sizes) == reduced_pp_sizes
    assert dict(mmm.idata.posterior_predictive_constant_data.sizes) == reduced_cd_sizes

    # Should still work with different shapes
    mmm.sample_posterior_predictive(X)
    assert dict(mmm.idata.posterior_predictive.sizes) == full_pp_sizes
    assert dict(mmm.idata.posterior_predictive_constant_data.sizes) == full_cd_sizes


# ---------------------------------------------------------------------------
# Task 3: plot_suite property and updated .plot property
# ---------------------------------------------------------------------------


def test_mmm_plot_suite_defaults_to_legacy(fit_mmm):
    """MMM.plot_suite property defaults to 'legacy'."""
    assert fit_mmm.plot_suite == "legacy"


def test_mmm_plot_suite_setter_rejects_invalid(fit_mmm):
    """MMM.plot_suite setter raises ValueError for unknown values."""
    mmm = copy.copy(fit_mmm)
    with pytest.raises(ValueError, match="plot_suite must be"):
        mmm.plot_suite = "invalid"


def test_mmm_plot_legacy_returns_legacy_suite(fit_mmm):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = fit_mmm.plot
    assert isinstance(result, MMMPlotSuite)


def test_mmm_plot_legacy_emits_future_warning(fit_mmm):
    fit_mmm._plot_suite_warned = False  # reset flag
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit_mmm.plot
    assert any(issubclass(warning.category, FutureWarning) for warning in w)
    assert any("2.0.0" in str(warning.message) for warning in w)


def test_mmm_plot_legacy_warns_only_once(fit_mmm):
    fit_mmm._plot_suite_warned = False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit_mmm.plot
        fit_mmm.plot
    future_warnings = [x for x in w if issubclass(x.category, FutureWarning)]
    assert len(future_warnings) == 1


def test_mmm_plot_new_returns_facade(fit_mmm):
    mmm = copy.copy(fit_mmm)
    mmm.plot_suite = "new"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = mmm.plot
    assert isinstance(result, MMMPlotSuiteFacade)
    future_warnings = [x for x in w if issubclass(x.category, FutureWarning)]
    assert len(future_warnings) == 0


@pytest.fixture
def lognormal_likelihood_mmm() -> MMM:
    return MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="y",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        model_config={
            "likelihood": LogNormalPrior(
                std=Prior("HalfNormal", sigma=0.5), dims=("date",)
            ),
        },
    )


@pytest.fixture
def lognormal_likelihood_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 20
    dates = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    X = pd.DataFrame(
        {
            "date": dates,
            "channel_1": rng.integers(10, 100, n),
            "channel_2": rng.integers(10, 100, n),
        }
    )
    y = pd.Series(rng.uniform(50, 500, n), name="y")
    return X, y


@pytest.mark.parametrize("bad_value", [0.0, -1.0], ids=["zero", "negative"])
def test_build_model_lognormal_likelihood_nonpositive_target_raises(
    lognormal_likelihood_mmm, lognormal_likelihood_data, bad_value
):
    X, y = lognormal_likelihood_data
    y.iloc[3] = bad_value
    with pytest.raises(ValueError, match="strictly positive"):
        lognormal_likelihood_mmm.build_model(X, y)


def test_sample_posterior_predictive_lognormal_likelihood_warns_on_zero_draws(
    lognormal_likelihood_mmm, lognormal_likelihood_data, mock_pymc_sample
):
    X, y = lognormal_likelihood_data
    mmm = lognormal_likelihood_mmm
    mmm.fit(X, y, chains=1, draws=10, tune=10, random_seed=42)

    # Force a non-positive response-scale mean out of sample. The logp guard
    # cannot fire on the forward path, so draws collapse to exp(-inf) = 0.
    # mu is a registered Deterministic, so the forward pass reads it from the
    # posterior and an edited intercept would not reach the likelihood.
    mmm.idata.posterior["mu"].values[...] = -10.0

    with pytest.warns(UserWarning, match="exactly zero"):
        mmm.sample_posterior_predictive(X, extend_idata=False, random_seed=42)


def test_sample_posterior_predictive_lognormal_likelihood_healthy_no_warning(
    lognormal_likelihood_mmm, lognormal_likelihood_data, mock_pymc_sample
):
    X, y = lognormal_likelihood_data
    mmm = lognormal_likelihood_mmm
    mmm.fit(X, y, chains=1, draws=10, tune=10, random_seed=42)

    # Guarantee a positive mu regardless of what the mocked sampler drew. Set
    # the stored mu itself, which is what the forward pass reads.
    mmm.idata.posterior["mu"].values[...] = 10.0

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = mmm.sample_posterior_predictive(X, extend_idata=False, random_seed=42)

    assert not any("exactly zero" in str(r.message) for r in records)
    assert (result[mmm.output_var].values > 0).all()


def _lognormal_likelihood_mmm_with_intercept(intercept_mu: float) -> MMM:
    return MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="y",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        model_config={
            "likelihood": LogNormalPrior(
                std=Prior("HalfNormal", sigma=0.5), dims=("date",)
            ),
            "intercept": Prior("Normal", mu=intercept_mu, sigma=0.1),
        },
    )


def test_sample_prior_predictive_lognormal_likelihood_warns_on_zero_draws(
    lognormal_likelihood_data,
):
    X, y = lognormal_likelihood_data
    # A strongly negative intercept prior drives the response-scale mean below
    # zero for essentially every prior draw, collapsing draws to exp(-inf) = 0.
    mmm = _lognormal_likelihood_mmm_with_intercept(intercept_mu=-10.0)

    with pytest.warns(UserWarning, match="exactly zero") as records:
        mmm.sample_prior_predictive(X, y, samples=50, random_seed=42)

    assert any("prior-predictive" in str(r.message) for r in records)


def test_sample_prior_predictive_lognormal_likelihood_warns_on_nan_draws(
    lognormal_likelihood_data,
):
    X, y = lognormal_likelihood_data
    # A std prior entirely below zero makes the log-scale sigma NaN for every
    # draw, so y is NaN rather than zero; that must be reported too.
    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="y",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        model_config={
            "likelihood": LogNormalPrior(
                std=Prior("Normal", mu=-5.0, sigma=0.1), dims=("date",)
            ),
            "intercept": Prior("Normal", mu=10.0, sigma=0.1),
        },
    )

    with pytest.warns(UserWarning, match="non-finite") as records:
        result = mmm.sample_prior_predictive(X, y, samples=50, random_seed=42)

    assert np.isnan(result[mmm.output_var].values).all()
    assert any("non-positive 'std'" in str(r.message) for r in records)


def test_sample_prior_predictive_lognormal_likelihood_without_target(
    lognormal_likelihood_mmm, lognormal_likelihood_data
):
    # Regression: the base class defaults a missing y to zeros, which
    # validate_observed rejects, breaking the standard pre-fit
    # prior-predictive call for this likelihood. The ones placeholder that
    # replaces them must be announced, since a later fit on the same
    # instance would reuse the built model and train on it (#2956).
    X, _ = lognormal_likelihood_data
    mmm = lognormal_likelihood_mmm

    with pytest.warns(UserWarning, match="placeholder target of ones"):
        result = mmm.sample_prior_predictive(X, samples=50, random_seed=42)

    assert mmm.output_var in result
    assert result[mmm.output_var].sizes["sample"] == 50
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, 1.0)


def test_sample_prior_predictive_lognormal_likelihood_healthy_no_warning(
    lognormal_likelihood_data,
):
    X, y = lognormal_likelihood_data
    mmm = _lognormal_likelihood_mmm_with_intercept(intercept_mu=10.0)

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = mmm.sample_prior_predictive(X, y, samples=50, random_seed=42)

    assert not any("exactly zero" in str(r.message) for r in records)
    assert (result[mmm.output_var].values > 0).all()


def test_sample_prior_predictive_lognormal_likelihood_dataset_without_target(
    lognormal_likelihood_mmm, lognormal_likelihood_data
):
    # Regression: the ones placeholder was built as np.ones(len(X)), but for
    # an xr.Dataset len(X) counts data variables, not observations.
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    X, _ = lognormal_likelihood_data
    dataset = to_mmm_dataset(
        X, None, date_column="date", channel_columns=["channel_1", "channel_2"]
    )
    assert "_target" not in dataset.data_vars
    mmm = lognormal_likelihood_mmm

    with pytest.warns(UserWarning, match="placeholder target of ones"):
        result = mmm.sample_prior_predictive(dataset, samples=50, random_seed=42)

    assert mmm.output_var in result
    assert result[mmm.output_var].sizes["sample"] == 50
    assert mmm.xarray_dataset["_target"].dims == ("date",)
    assert mmm.xarray_dataset["_target"].shape == (len(X),)
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, 1.0)


def test_sample_prior_predictive_lognormal_likelihood_dataset_embedded_target(
    lognormal_likelihood_mmm, lognormal_likelihood_data
):
    # Regression: a Dataset X that already embeds the target had it silently
    # overwritten by the ones placeholder; the placeholder warning must not
    # fire either, since a real target is present.
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    X, y = lognormal_likelihood_data
    dataset = to_mmm_dataset(
        X, y, date_column="date", channel_columns=["channel_1", "channel_2"]
    )
    assert "_target" in dataset.data_vars
    mmm = lognormal_likelihood_mmm

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = mmm.sample_prior_predictive(dataset, samples=50, random_seed=42)

    assert not any("placeholder" in str(r.message) for r in records)

    assert mmm.output_var in result
    assert result[mmm.output_var].sizes["sample"] == 50
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, y.values)


def test_sample_prior_predictive_dataset_embedded_target_normal_likelihood(
    lognormal_likelihood_data,
):
    # The embedded-target handling applies to every likelihood: without it
    # the base class supplies a zeros y alongside the Dataset's own target,
    # which `to_mmm_dataset` rejects as "not both".
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    X, y = lognormal_likelihood_data
    dataset = to_mmm_dataset(
        X, y, date_column="date", channel_columns=["channel_1", "channel_2"]
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="y",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
    )

    result = mmm.sample_prior_predictive(dataset, samples=50, random_seed=42)

    assert mmm.output_var in result
    assert result[mmm.output_var].sizes["sample"] == 50
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, y.values)


def test_sample_prior_predictive_lognormal_likelihood_dataframe_embedded_target(
    lognormal_likelihood_mmm, lognormal_likelihood_data
):
    # Regression: a DataFrame carrying `target_column` with y=None hit the
    # placeholder branch, and the ones y then made `to_mmm_dataset` ignore
    # the column, silently dropping the real target.
    X, y = lognormal_likelihood_data
    X = X.assign(y=y.values)
    mmm = lognormal_likelihood_mmm

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = mmm.sample_prior_predictive(X, samples=50, random_seed=42)

    assert not any("placeholder" in str(r.message) for r in records)
    assert result[mmm.output_var].sizes["sample"] == 50
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, y.values)


def test_sample_prior_predictive_dataframe_embedded_target_normal_likelihood(
    lognormal_likelihood_data,
):
    # DataFrame twin of the Dataset case: the base class's zeros y would
    # otherwise take precedence over `target_column`.
    X, y = lognormal_likelihood_data
    X = X.assign(y=y.values)
    mmm = MMM(
        date_column="date",
        channel_columns=["channel_1", "channel_2"],
        target_column="y",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
    )

    result = mmm.sample_prior_predictive(X, samples=50, random_seed=42)

    assert result[mmm.output_var].sizes["sample"] == 50
    np.testing.assert_array_equal(mmm.xarray_dataset["_target"].values, y.values)


def test_fit_after_placeholder_prior_predictive_warns(
    lognormal_likelihood_mmm, lognormal_likelihood_data, mock_pymc_sample
):
    # `fit` reuses the model that `sample_prior_predictive` built on the ones
    # placeholder (#2956), so the posterior is fit to ones; warn where that
    # wrong answer appears, not only where the placeholder was substituted.
    X, y = lognormal_likelihood_data
    mmm = lognormal_likelihood_mmm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mmm.sample_prior_predictive(X, samples=10, random_seed=42)

    with pytest.warns(UserWarning, match="fit to the placeholder"):
        mmm.fit(X, y, chains=1, draws=10, tune=10, random_seed=42)


def test_fit_after_prior_predictive_with_target_does_not_warn(
    lognormal_likelihood_mmm, lognormal_likelihood_data, mock_pymc_sample
):
    X, y = lognormal_likelihood_data
    mmm = lognormal_likelihood_mmm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mmm.sample_prior_predictive(X, y, samples=10, random_seed=42)

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        mmm.fit(X, y, chains=1, draws=10, tune=10, random_seed=42)

    assert not any("placeholder" in str(r.message) for r in records)


# Calibration round trips exercise the rebuilt numerical graph, not sampling
# convergence. The mocked sampling fixture supplies valid parameter draws.
def _cpt_persistence_inputs(
    link="identity", labeled=False, dims=("geo",), extras=False
):
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    dates = pd.date_range("2025-01-05", periods=6, freq="W")
    geos = ["001", "002"] if dims else ["001"]
    X = pd.concat(
        [
            pd.DataFrame(
                {
                    "week": dates,
                    **({"geo": geo} if dims else {}),
                    "zeta": np.arange(1, 7, dtype=float) + i,
                    "alpha": np.arange(6, 0, -1, dtype=float) + i,
                    **({"promo": np.tile([0.0, 1.0], 3) + i} if extras else {}),
                }
            )
            for i, geo in enumerate(geos)
        ],
        ignore_index=True,
    )
    y = pd.Series(30 + 2 * X.zeta + X.alpha, name="target")
    spend = X.assign(zeta=11 * X.zeta, alpha=7 * X.alpha)
    control_columns = ["promo"] if extras else None
    mmm = MMM(
        date_column="week",
        target_column="target",
        channel_columns=["zeta", "alpha"],
        control_columns=control_columns,
        dims=dims,
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        link=link,
    )
    if extras:
        mmm.add_mu_effect(
            LinearTrendEffect(trend=LinearTrend(n_changepoints=2), prefix="trend")
        )
    if labeled:
        options = dict(
            date_column="week",
            dims=dims,
            channel_columns=["zeta", "alpha"],
            control_columns=control_columns,
        )
        X = to_mmm_dataset(X, y, **options)
        spend = to_mmm_dataset(spend, **options)
        if dims:
            X = X.sel(geo=["002", "001"])
            spend = spend.sel(geo=["002", "001"])
        y = None
    mmm.build_model(X, y)
    rows = pd.DataFrame(
        {
            **({"geo": ["002", "001"]} if dims else {}),
            "channel": ["alpha", "zeta"],
            "estimate": [2.0, 1.2345678901234567],
            "sigma": [0.3, 0.4],
        }
    )
    return mmm, X, y, spend, rows


def _attach_cpt(
    mmm, spend, rows, name="external", roas=False, central="mean", likelihood=None
):
    return mmm.add_cost_per_target_calibration(
        data=spend,
        calibration_data=rows,
        name_prefix=name,
        target_column="estimate",
        target_per_cost=roas,
        central_tendency=central,
        likelihood=likelihood,
    )


def test_add_cost_per_target_calibration_rejects_label_target_column():
    mmm, _, _, spend, rows = _cpt_persistence_inputs()
    rows["geo"] = [2.0, 1.5]
    names = set(mmm.model.named_vars)
    with pytest.raises(ValueError, match="target_column 'geo' collides"):
        mmm.add_cost_per_target_calibration(
            data=spend, calibration_data=rows, target_column="geo"
        )
    assert set(mmm.model.named_vars) == names


def test_add_cost_per_target_calibration_rejects_non_finite_spend():
    mmm, _, _, spend, rows = _cpt_persistence_inputs()
    spend.loc[0, "zeta"] = np.inf
    names = set(mmm.model.named_vars)
    coords = dict(mmm.model.coords)
    with pytest.raises(ValueError, match="Spend data must contain finite values"):
        _attach_cpt(mmm, spend, rows)
    assert set(mmm.model.named_vars) == names
    assert mmm.model.coords == coords


def test_add_cost_per_target_calibration_reorders_spend_by_label():
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    mmm, _, _, spend, rows = _cpt_persistence_inputs()
    options = dict(date_column="week", dims=("geo",), channel_columns=["zeta", "alpha"])
    reordered = (
        to_mmm_dataset(spend, **options)
        .isel(date=slice(None, None, -1))
        .sel(geo=["002", "001"])
    )
    # `to_mmm_dataset` lays channels out in `channel_columns` order already, so
    # only the date and geo reorders are exercised here.
    _attach_cpt(mmm, reordered, rows)
    reference, _, _, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(reference, spend, rows)
    point = reference.model.initial_point()
    np.testing.assert_allclose(
        mmm.model.compile_logp()(point),
        reference.model.compile_logp()(point),
        rtol=1e-11,
    )


def _assert_cpt_roundtrip(mmm, path):
    """Save and load a fitted model; assert the rebuilt graph matches the original."""
    point = mmm.model.initial_point()
    points = [point, {k: np.asarray(v) + 0.17 for k, v in point.items()}]
    original_logp = mmm.model.compile_logp()
    original_grad = mmm.model.compile_dlogp()
    mmm.save(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = MMM.load(path)
    assert not any("already in the model, skipping" in str(w.message) for w in caught)
    assert not [
        w
        for w in caught
        if "rebuilt model lacks" in str(w.message)
        or COST_PER_TARGET_SPEND_GROUP in str(w.message)
    ]
    assert {v.name for v in loaded.model.observed_RVs} == {
        v.name for v in mmm.model.observed_RVs
    }
    assert loaded._cost_per_target_calibrations == mmm._cost_per_target_calibrations
    for key, stored in mmm._cost_per_target_spend.items():
        assert loaded._cost_per_target_spend[key].equals(stored)
    restored_logp = loaded.model.compile_logp()
    restored_grad = loaded.model.compile_dlogp()
    observed_logps = [
        (
            loaded.model.compile_logp(vars=[loaded.model[rv.name]]),
            mmm.model.compile_logp(vars=[rv]),
        )
        for rv in mmm.model.observed_RVs
    ]
    for p in points:
        np.testing.assert_allclose(
            restored_logp(p), original_logp(p), rtol=1e-11, atol=1e-8
        )
        np.testing.assert_allclose(
            restored_grad(p), original_grad(p), rtol=1e-11, atol=1e-8
        )
        for restored, original in observed_logps:
            np.testing.assert_allclose(restored(p), original(p), rtol=1e-11, atol=1e-8)
    return loaded


@pytest.mark.parametrize(
    "link,central,roas,mixed,labeled,prefix,suffix,dims",
    [
        ("identity", "mean", False, True, False, "external", ".nc", ("geo",)),
        ("log", "mean", True, False, False, "external", ".nc", ("geo",)),
        ("log", "median", True, False, False, "external", ".nc", ("geo",)),
        ("identity", "mean", False, False, True, "external", ".nc", ("geo",)),
        ("identity", "mean", False, False, False, "y_original_scale", ".nc", ("geo",)),
        ("identity", "mean", True, False, False, "external", ".zarr", ("geo",)),
        ("identity", "mean", False, False, False, "external", ".nc", ()),
    ],
    ids=[
        "mixed",
        "log-mean",
        "log-median",
        "label-order",
        "suffix-prefix",
        "zarr",
        "no-dims",
    ],
)
def test_cost_per_target_persistence_roundtrip(
    mock_pymc_sample,
    tmp_path,
    link,
    central,
    roas,
    mixed,
    labeled,
    prefix,
    suffix,
    dims,
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs(link, labeled, dims)
    _attach_cpt(mmm, spend, rows, prefix, roas, central)
    if mixed:
        _attach_cpt(mmm, spend, rows, "second", True)
        mmm.add_lift_test_measurements(
            pd.DataFrame(
                {
                    "geo": ["001"],
                    "channel": ["zeta"],
                    "x": [1.0],
                    "delta_x": [1.0],
                    "delta_y": [0.5],
                    "sigma": [0.3],
                }
            ),
            name="lift_external",
        )
    mmm.fit(X, y)
    loaded = _assert_cpt_roundtrip(mmm, str(tmp_path / f"calibrated{suffix}"))
    assert set(mmm.idata[COST_PER_TARGET_SPEND_GROUP].data_vars) == {
        r["spend_var"] for r in mmm._cost_per_target_calibrations
    }
    for dim in mmm.dims:
        assert loaded.model.coords[dim] == mmm.model.coords[dim]
    assert loaded.model.coords["channel"] == ("zeta", "alpha")


@pytest.mark.parametrize("method", ["mcmc", "map"])
def test_cost_per_target_persistence_roundtrip_with_controls_and_mu_effect(
    mock_pymc_sample, tmp_path, method
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs(extras=True)
    _attach_cpt(mmm, spend, rows, roas=True)
    mmm.fit(X, y, method=method)
    loaded = _assert_cpt_roundtrip(mmm, str(tmp_path / "calibrated.nc"))
    assert {"control_contribution", "trend_effect_contribution"} <= set(
        loaded.model.named_vars
    )


@pytest.mark.parametrize(
    "likelihood",
    [
        Prior("LogNormal"),
        Prior("StudentT", nu=4),
        Prior("StudentT", nu=Prior("Gamma", alpha=2, beta=0.1)),
    ],
    ids=["lognormal", "studentt", "studentt-prior-nu"],
)
def test_cost_per_target_persistence_roundtrip_likelihood(
    mock_pymc_sample, tmp_path, likelihood
):
    """The calibration family is recorded with the model and rebuilt on load."""
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows, roas=True, likelihood=likelihood)
    mmm.fit(X, y)
    (record,) = mmm._cost_per_target_calibrations
    assert record["format_version"] == 2
    assert record["likelihood"] == likelihood.to_dict()
    if isinstance(likelihood.parameters.get("nu"), Prior):
        assert "external_nu" in mmm.idata.posterior

    loaded = _assert_cpt_roundtrip(mmm, str(tmp_path / "calibrated.nc"))
    assert loaded._cost_per_target_calibrations == mmm._cost_per_target_calibrations


def test_cost_per_target_persistence_owns_inputs_and_resets():
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    # Irrelevant, non-serializable values must not enter the persisted inputs.
    rows["unused"] = [object(), object()]
    _attach_cpt(mmm, spend, rows)
    record = copy.deepcopy(mmm._cost_per_target_calibrations)
    stored_spend = mmm._cost_per_target_spend["external"].copy()
    rows.loc[:, "estimate"] = 99
    spend.loc[:, "zeta"] = 999
    assert mmm._cost_per_target_calibrations == record
    assert mmm._cost_per_target_spend["external"].equals(stored_spend)
    assert record[0]["spend_var"] == "external"
    frame = _calibration_frame_from_record(record[0])
    assert list(frame.columns) == ["channel", "geo", "estimate", "sigma"]
    np.testing.assert_allclose(frame["estimate"], [2.0, 1.2345678901234567], rtol=1e-14)
    assert "unused" not in frame.columns
    with pytest.warns(UserWarning, match="already exist"):
        _attach_cpt(mmm, spend, rows)
    assert mmm._cost_per_target_calibrations == record
    mmm.build_model(X, y)
    assert mmm._cost_per_target_calibrations == []
    assert mmm._cost_per_target_spend == {}


def test_cost_per_target_persistence_dedupes_equal_spend():
    mmm, _, _, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows, "cpt")
    _attach_cpt(mmm, spend.copy(), rows, "roas", roas=True)
    _attach_cpt(mmm, spend.assign(zeta=spend.zeta + 1), rows, "other")
    assert list(mmm._cost_per_target_spend) == ["cpt", "other"]
    assert [r["spend_var"] for r in mmm._cost_per_target_calibrations] == [
        "cpt",
        "cpt",
        "other",
    ]


def test_cost_per_target_persistence_ignores_auxiliary_spend_coords(mock_pymc_sample):
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    options = dict(date_column="week", dims=("geo",), channel_columns=["zeta", "alpha"])
    plain = to_mmm_dataset(spend, **options)
    north = plain.assign_coords(region=("geo", ["north", "north"]))
    south = plain.assign_coords(region=("geo", ["south", "south"]))
    _attach_cpt(mmm, north, rows, "north")
    _attach_cpt(mmm, south, rows, "south", roas=True)
    # Value-identical spend is one array regardless of auxiliary coordinates.
    assert list(mmm._cost_per_target_spend) == ["north"]
    assert set(mmm._cost_per_target_spend["north"].coords) == {"date", "geo", "channel"}
    mmm.fit(X, y)
    assert list(mmm.idata[COST_PER_TARGET_SPEND_GROUP].data_vars) == ["north"]


def test_cost_per_target_persistence_fit_snapshot(mock_pymc_sample, tmp_path):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.fit(X, y)
    fitted_metadata = mmm.idata.attrs["cost_per_target_calibrations"]
    assert list(mmm.idata[COST_PER_TARGET_SPEND_GROUP].data_vars) == ["external"]
    _attach_cpt(mmm, spend.assign(zeta=spend.zeta + 1), rows, "late")
    path = str(tmp_path / "snapshot.nc")
    with pytest.warns(
        UserWarning, match="differs from the calibration recorded at fit time"
    ):
        mmm.save(path)
    assert mmm.idata.attrs["cost_per_target_calibrations"] == fitted_metadata
    assert list(mmm.idata[COST_PER_TARGET_SPEND_GROUP].data_vars) == ["external"]
    assert "late" not in MMM.load(path).model
    mmm.fit(X, y)
    assert list(mmm.idata[COST_PER_TARGET_SPEND_GROUP].data_vars) == [
        "external",
        "late",
    ]
    path = str(tmp_path / "refitted.nc")
    mmm.save(path)
    loaded = MMM.load(path)
    assert "late" in loaded.model
    assert len(loaded._cost_per_target_calibrations) == 2
    mmm.build_model(X, y)
    mmm.fit(X, y)
    assert COST_PER_TARGET_SPEND_GROUP not in mmm.idata.children
    legacy = copy.deepcopy(loaded.idata)
    del legacy.attrs["cost_per_target_calibrations"]
    del legacy[COST_PER_TARGET_SPEND_GROUP]
    with pytest.warns(
        UserWarning, match=r"terms \['external', 'late'\] that the rebuilt model lacks"
    ):
        assert MMM.load_from_idata(legacy)._cost_per_target_calibrations == []
    bad = copy.deepcopy(loaded.idata)
    records = json.loads(bad.attrs["cost_per_target_calibrations"])
    records[0]["format_version"] = 99
    bad.attrs["cost_per_target_calibrations"] = json.dumps(records)
    with pytest.raises(
        ValueError, match="Unsupported cost-per-target calibration format version"
    ):
        MMM.load_from_idata(bad)


_ABSENT = object()


def _cpt_record(**overrides):
    """A valid record of the format ``add_cost_per_target_calibration`` writes, with overrides."""
    record = {
        "format_version": 2,
        "name_prefix": "a",
        "target_column": "estimate",
        "target_per_cost": False,
        "central_tendency": "mean",
        "likelihood": {"dist": "Normal"},
        "spend_var": "external",
        "data": json.dumps(
            {
                "columns": ["channel", "geo", "estimate", "sigma"],
                "index": [0],
                "data": [["zeta", "001", 1.0, 0.1]],
            }
        ),
        "dtypes": {},
    }
    record.update(overrides)
    for key in [key for key, value in record.items() if value is _ABSENT]:
        del record[key]
    return json.dumps([record])


@pytest.mark.parametrize(
    "payload",
    [
        "{}",
        "[{}]",
        "[1]",
        "not json",
        _cpt_record(format_version=1, likelihood=_ABSENT),
        _cpt_record(spend_var=_ABSENT),
        _cpt_record(spend_var="ghost"),
        _cpt_record(likelihood=_ABSENT),
        _cpt_record(likelihood={"dist": "Garbage"}),
        _cpt_record(likelihood="x"),
        _cpt_record(likelihood={"dist": "Gamma"}),
        _cpt_record(likelihood={"dist": "Normal", "transform": "exp"}),
        _cpt_record(likelihood=Prior("StudentT", nu=Prior("Normal")).to_dict()),
        _cpt_record(paths="mediated"),
    ],
    ids=[
        "dict",
        "empty-record",
        "scalar",
        "not-json",
        "format-1",
        "no-spend-var",
        "ghost-spend",
        "no-likelihood",
        "unknown-likelihood",
        "non-prior-likelihood",
        "unsupported-likelihood",
        "transformed-likelihood",
        "real-line-nu",
        "unknown-paths",
    ],
)
def test_cost_per_target_persistence_rejects_malformed_metadata(
    mock_pymc_sample, payload
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.fit(X, y)
    idata = copy.deepcopy(mmm.idata)
    idata.attrs["cost_per_target_calibrations"] = payload
    with pytest.raises(
        ValueError, match="Invalid cost-per-target calibration metadata"
    ):
        MMM.load_from_idata(idata)


_LIFT_ROW = pd.DataFrame(
    {
        "geo": ["001"],
        "channel": ["zeta"],
        "x": [1.0],
        "delta_x": [1.0],
        "delta_y": [0.5],
        "sigma": [0.3],
    }
)


@pytest.mark.parametrize(
    "likelihood",
    [
        Prior("StudentT", nu=4, centered=False),
        Prior("StudentT", nu=Prior("Normal", mu=5, sigma=1)),
    ],
    ids=["non-centered", "real-line-nu"],
)
def test_lift_test_persistence_names_a_refused_saved_likelihood(
    mock_pymc_sample, likelihood
):
    """A saved lift record whose Prior the checks now refuse fails as metadata.

    The record names the calibration and points at the attribute to repair,
    instead of telling the caller to stop passing an argument they never
    passed.
    """
    mmm, X, y, _, _ = _cpt_persistence_inputs()
    mmm.add_lift_test_measurements(_LIFT_ROW, name="lift_external")
    mmm.fit(X, y)
    idata = copy.deepcopy(mmm.idata)
    records = json.loads(idata.attrs["lift_test_calibrations"])
    records[0]["likelihood"] = likelihood.to_dict()
    idata.attrs["lift_test_calibrations"] = json.dumps(records)
    with pytest.raises(
        ValueError,
        match=r"Invalid lift-test calibration metadata for 'lift_external'.*"
        r"lift_test_calibrations",
    ):
        MMM.load_from_idata(idata)


def test_lift_test_persistence_refuses_an_unknown_record_version(mock_pymc_sample):
    """A record written by a later release is named, not replayed as this one's."""
    mmm, X, y, _, _ = _cpt_persistence_inputs()
    mmm.add_lift_test_measurements(_LIFT_ROW, name="lift_external")
    mmm.fit(X, y)
    idata = copy.deepcopy(mmm.idata)
    records = json.loads(idata.attrs["lift_test_calibrations"])
    assert records[0]["format_version"] == 1
    records[0]["format_version"] = 3
    idata.attrs["lift_test_calibrations"] = json.dumps(records)
    with pytest.raises(
        ValueError,
        match=r"Unsupported lift-test calibration format version: 3.*"
        r"lift_test_calibrations",
    ):
        MMM.load_from_idata(idata)


def test_lift_test_persistence_restores_a_transformed_likelihood(
    mock_pymc_sample, tmp_path
):
    """A lift likelihood with a ``transform`` saves and loads with its density.

    Files saved before the calibration likelihoods became configurable can
    hold one; it only renames the observed variable to ``<name>_raw``.
    """
    mmm, X, y, _, _ = _cpt_persistence_inputs()
    mmm.add_lift_test_measurements(
        _LIFT_ROW, likelihood=Prior("Normal", transform="exp"), name="lift_external"
    )
    assert "lift_external_raw" in {rv.name for rv in mmm.model.observed_RVs}
    mmm.fit(X, y)
    loaded = _assert_cpt_roundtrip(mmm, str(tmp_path / "lift_transform.nc"))
    assert "lift_external_raw" in {rv.name for rv in loaded.model.observed_RVs}


def test_cost_per_target_persistence_missing_spend_group_warns(
    mock_pymc_sample, tmp_path
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.fit(X, y)
    path = str(tmp_path / "slim.nc")
    mmm.save(path, groups=["posterior", "fit_data", "constant_data", "observed_data"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = MMM.load(path)
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    assert [m for m in messages if COST_PER_TARGET_SPEND_GROUP in m]
    assert not [m for m in messages if "rebuilt model lacks" in m]
    assert "external" not in loaded.model.named_vars
    assert loaded._cost_per_target_calibrations == []


def test_cost_per_target_persistence_loaded_model_posterior_predictive(
    mock_pymc_sample, tmp_path
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.fit(X, y)
    path = str(tmp_path / "calibrated.nc")
    mmm.save(path)
    loaded = MMM.load(path)
    X_new = X.assign(week=X.week + pd.Timedelta(weeks=6))
    predictive = loaded.sample_posterior_predictive(X_new, extend_idata=False)
    assert "y" in predictive.data_vars
    assert predictive.sizes["date"] == 6


def test_build_from_idata_warns_on_unrestored_observed_terms(mock_pymc_sample):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows, "cpt")
    mmm.fit(X, y)
    legacy = copy.deepcopy(mmm.idata)
    del legacy.attrs["cost_per_target_calibrations"]
    del legacy[COST_PER_TARGET_SPEND_GROUP]
    with pytest.warns(UserWarning, match=r"\['cpt'\]"):
        loaded = MMM.load_from_idata(legacy)
    assert "cpt" not in loaded.model.named_vars
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MMM.load_from_idata(copy.deepcopy(mmm.idata))
    assert not [w for w in caught if "rebuilt model lacks" in str(w.message)]


def _late_lift_rows():
    return pd.DataFrame(
        {
            "geo": ["001"],
            "channel": ["zeta"],
            "x": [1.0],
            "delta_x": [1.0],
            "delta_y": [0.5],
            "sigma": [0.3],
        }
    )


def test_save_warns_when_calibration_changed_since_fit(mock_pymc_sample, tmp_path):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    mmm.fit(X, y)
    _attach_cpt(mmm, spend, rows)
    mmm.add_lift_test_measurements(_late_lift_rows(), name="late_lift")
    with pytest.warns(
        UserWarning, match="lift-test and cost-per-target calibration differs"
    ):
        mmm.save(str(tmp_path / "late.nc"))
    mmm.fit(X, y)
    mmm.build_model(X, y)
    with pytest.warns(
        UserWarning, match="differs from the calibration recorded at fit time"
    ):
        mmm.save(str(tmp_path / "rebuilt.nc"))


def test_save_does_not_warn_after_load(mock_pymc_sample, tmp_path):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.add_lift_test_measurements(_late_lift_rows(), name="lift_external")
    mmm.fit(X, y)
    first = str(tmp_path / "first.nc")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*recorded at fit time.*")
        mmm.save(first)
        MMM.load(first).save(str(tmp_path / "second.nc"))


def test_save_warns_when_same_name_calibration_changed(mock_pymc_sample, tmp_path):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows, "cpt")
    _attach_cpt(mmm, spend, rows, "roas", roas=True)
    mmm.fit(X, y)
    # Re-added in the other order, the shared spend is stored under "roas"
    # rather than "cpt"; the calibration itself is unchanged.
    mmm.build_model(X, y)
    _attach_cpt(mmm, spend, rows, "roas", roas=True)
    _attach_cpt(mmm, spend, rows, "cpt")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*recorded at fit time.*")
        mmm.save(str(tmp_path / "reordered.nc"))
    changes = {
        "spend": (spend.assign(zeta=spend.zeta + 1), rows),
        "rows": (spend, rows.assign(estimate=rows.estimate + 1)),
    }
    for change, (cpt_spend, cpt_rows) in changes.items():
        mmm.build_model(X, y)
        _attach_cpt(mmm, cpt_spend, cpt_rows, "cpt")
        _attach_cpt(mmm, spend, rows, "roas", roas=True)
        with pytest.warns(UserWarning, match="cost-per-target calibration differs"):
            mmm.save(str(tmp_path / f"{change}.nc"))


def test_save_does_not_warn_after_load_of_millisecond_lift_dates(
    mock_pymc_sample, tmp_path
):
    mmm, X, y, _, _ = _cpt_persistence_inputs()
    mmm.add_lift_test_measurements(
        _late_lift_rows().assign(date=pd.Timestamp("2025-01-05")), name="lift"
    )
    mmm.fit(X, y)
    legacy = copy.deepcopy(mmm.idata)
    records = json.loads(legacy.attrs["lift_test_calibrations"])
    # Earlier releases wrote lift-test dates in pandas' default milliseconds.
    records[0]["data"] = _calibration_frame_from_record(records[0]).to_json(
        orient="split", date_format="iso", double_precision=15
    )
    legacy.attrs["lift_test_calibrations"] = json.dumps(records)
    loaded = MMM.load_from_idata(legacy)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*recorded at fit time.*")
        loaded.save(str(tmp_path / "resaved.nc"))


def test_fit_refuses_new_dates_with_cost_per_target_calibration(
    mock_pymc_sample, tmp_path
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    _attach_cpt(mmm, spend, rows)
    mmm.fit(X, y)
    path = str(tmp_path / "calibrated.nc")
    mmm.save(path)
    loaded = MMM.load(path)
    shift = pd.Timedelta(weeks=6)
    X_new = X.assign(week=X.week + shift)
    fitted = loaded.idata
    # fit reuses the loaded graph, whose spend covers the old dates only; a
    # model saved from such a fit could not be loaded again.
    with pytest.raises(ValueError, match="X has 'date' labels other than"):
        loaded.fit(X_new, y)
    assert loaded.idata is fitted
    loaded.build_model(X_new, y)
    _attach_cpt(loaded, spend.assign(week=spend.week + shift), rows)
    loaded.fit(X_new, y)
    path = str(tmp_path / "refitted.nc")
    loaded.save(path)
    refitted = MMM.load(path)
    assert "external" in refitted.model
    assert refitted.model.coords["date"] == loaded.model.coords["date"]
    assert refitted.model.coords["date"] != mmm.model.coords["date"]


def test_cost_per_target_persistence_normalizes_numeric_objects():
    from decimal import Decimal

    mmm, _, _, spend, rows = _cpt_persistence_inputs()
    rows["estimate"] = rows["estimate"].map(lambda v: Decimal(str(v)))
    rows["sigma"] = rows["sigma"].astype(str)
    _attach_cpt(mmm, spend, rows)
    record = mmm._cost_per_target_calibrations[0]
    frame = _calibration_frame_from_record(record)
    np.testing.assert_allclose(frame["estimate"], [2.0, 1.2345678901234567], rtol=1e-14)
    np.testing.assert_allclose(frame["sigma"], [0.3, 0.4])
    assert record["dtypes"]["estimate"] == "float64"


@pytest.mark.parametrize(
    "labels",
    [
        [np.int64(1), np.int64(2)],
        [np.float32(1), np.float32(2)],
        [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")],
    ],
    ids=["numpy-integer", "numpy-float", "pandas-timestamp"],
)
def test_cost_per_target_persistence_object_selectors(
    mock_pymc_sample, tmp_path, labels
):
    mmm, X, y, spend, rows = _cpt_persistence_inputs()
    mapping = dict(zip(["001", "002"], labels, strict=True))
    X["geo"] = X["geo"].map(mapping)
    spend["geo"] = spend["geo"].map(mapping)
    # Explicit object dtype retains NumPy/pandas scalar objects, as accepted
    # by the calibration API before persistence was added.
    rows["geo"] = pd.Series([labels[1], labels[0]], dtype=object)
    mmm.build_model(X, y)
    _attach_cpt(mmm, spend, rows, roas=np.bool_(True))
    mmm.fit(X, y)
    point = mmm.model.initial_point()
    points = [point, {k: np.asarray(v) + 0.17 for k, v in point.items()}]
    original_logp = mmm.model.compile_logp()
    original_grad = mmm.model.compile_dlogp()
    path = str(tmp_path / "object-selectors.nc")
    mmm.save(path)
    loaded = MMM.load(path)
    np.testing.assert_array_equal(loaded.model.coords["geo"], mmm.model.coords["geo"])
    assert loaded._cost_per_target_calibrations[0]["target_per_cost"] is True
    loaded_logp = loaded.model.compile_logp()
    loaded_grad = loaded.model.compile_dlogp()
    for p in points:
        np.testing.assert_allclose(
            loaded_logp(p), original_logp(p), rtol=1e-11, atol=1e-8
        )
        np.testing.assert_allclose(
            loaded_grad(p), original_grad(p), rtol=1e-11, atol=1e-8
        )


# Total-effect calibration. A lift test on a channel whose spend also feeds a
# mu_effect measures the direct and the mediated path together. The oracle
# tests below compare the calibrated quantity with mu evaluated again after the
# counterfactual spend is set on the channel_data container.

_FUNNEL_CHANNELS = ["channel_1", "channel_2"]


@serialization.register
class _LinearMediatorEffect(SpendPathEffect):
    """``beta`` times the spend summed over channels, standing in for a mediated path."""

    prefix: str = "mediator"

    def create_effect(self, mmm):
        """Add ``beta * scaled spend`` to the linear predictor."""
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return self._contribution(beta * self._spend(mmm))


class _HaloEffect(MuEffect):
    """``gamma`` times the summed ``channel_contribution``: spend through a node.

    It never reads ``channel_data``, only a term computed from it, as the halo
    and spillover effects of the example notebooks do. It does not opt in to
    incrementality.
    """

    prefix: str = "halo"

    def create_data(self, mmm) -> None:
        """No data of its own to register."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own to update."""

    def create_effect(self, mmm):
        """Add ``gamma * sum_c channel_contribution`` to the linear predictor."""
        gamma = pmd.HalfNormal(f"{self.prefix}_gamma", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            gamma * mmm.model["channel_contribution"].sum(dim="channel"),
        )


class _FirstChannelEffect(_HaloEffect):
    """``gamma`` times the scaled spend of the first channel only.

    The channel is selected by position from the model's spend, as the funnel
    effect of the case-study notebooks selects its upper channels.
    """

    prefix: str = "first"

    def create_effect(self, mmm):
        """Add ``gamma * scaled spend of channel_1`` to the linear predictor."""
        gamma = pmd.HalfNormal(f"{self.prefix}_gamma", sigma=1.0)
        upper = mmm.channel_data_scaled.isel(channel=[0]).rename({"channel": "upper"})
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution", gamma * upper.sum(dim="upper")
        )


class _FirstContributionEffect(_HaloEffect):
    """``gamma`` times the contribution of the first channel, selected by position."""

    prefix: str = "first_halo"

    def create_effect(self, mmm):
        """Add ``gamma`` times the contribution of ``channel_1``."""
        gamma = pmd.HalfNormal(f"{self.prefix}_gamma", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            gamma * mmm.model["channel_contribution"].isel(channel=[0]).sum("channel"),
        )


class _ConstantEffect(_ZeroEffect):
    """A term that is a plain number, with no graph."""

    def create_effect(self, mmm):
        """Add zero to the linear predictor."""
        return 0.0


def _funnel_calibration_mmm(data, effects, link="identity") -> MMM:
    """Build, without fitting, an MMM on the ``funnel_mmm_data`` fixture."""
    mmm = MMM(
        channel_columns=_FUNNEL_CHANNELS,
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
        link=link,
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mmm.build_model(X=data["X"], y=data["y"])
    return mmm


def _spend_reading_mmm(model: str, funnel_mmm_data) -> MMM:
    """Build the model the oracle tests call *model*; a ``mu_effect`` of each reads spend."""
    if model == "geo-log":
        # The mediator sums spend over the geos, so a test in one geo also
        # moves the other and a lift read from the wrong cell shows. The
        # likelihood scale has the geo dim, and so does the mean-scale ratio.
        mmm, _, _ = _mmm_for_calibration(
            model_config={
                "likelihood": Prior(
                    "LogNormal",
                    sigma=Prior("HalfNormal", sigma=0.5, dims=("geo",)),
                    dims=("date", "geo"),
                ),
            },
            mu_effects=(SubsetDimsEffect(prefix="shared"),),
        )
        return mmm
    return _funnel_calibration_mmm(
        funnel_mmm_data,
        [_HaloEffect() if model == "halo" else _funnel_effect()],
        link="log" if model == "funnel-log" else "identity",
    )


@pytest.fixture
def funnel_calibration_mmm(funnel_mmm_data) -> MMM:
    return _funnel_calibration_mmm(funnel_mmm_data, [_funnel_effect()])


def _mediated_mmm() -> tuple[MMM, pd.DataFrame, pd.Series]:
    """Build an MMM with a mediator from a frame, so that it can be fitted and saved."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=12, freq="W-MON")
    X = pd.DataFrame(
        {"date": dates, **{c: rng.uniform(1.0, 5.0, 12) for c in _FUNNEL_CHANNELS}}
    )
    y = pd.Series(rng.normal(10.0, 1.0, 12), name="y")
    mmm = MMM(
        channel_columns=_FUNNEL_CHANNELS,
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
    )
    mmm.add_mu_effect(_LinearMediatorEffect())
    mmm.build_model(X, y)
    return mmm, X, y


def _shifted_point(mmm) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) + 0.1 for k, v in mmm.model.initial_point().items()}


def _compile(mmm, *names):
    """Compile model variables as a function of a point of the value variables."""
    outputs = mmm.model.replace_rvs_by_values([mmm.model[name] for name in names])
    return mmm.model.compile_fn(
        outputs, inputs=mmm.model.value_vars, on_unused_input="ignore", point_fn=True
    )


def _labelled(mmm, values, dims) -> xr.DataArray:
    return xr.DataArray(
        values, dims=dims, coords={dim: pd.Index(mmm.model.coords[dim]) for dim in dims}
    )


def _channel_spend(mmm) -> xr.DataArray:
    channel_data = mmm.model["channel_data"]
    return _labelled(mmm, channel_data.get_value(), channel_data.type.dims)


def _response_under(mmm, point):
    """Return ``spend -> response`` at *point*, recomputing ``mu`` from the channel data."""
    channel_data = mmm.model["channel_data"]
    mu_fn = _compile(mmm, "mu")

    def response(spend: xr.DataArray) -> xr.DataArray:
        observed = channel_data.get_value()
        channel_data.set_value(spend.values)
        try:
            (mu,) = mu_fn(point)
        finally:
            channel_data.set_value(observed)
        return _labelled(
            mmm,
            np.exp(mu) if mmm.link == "log" else mu,
            mmm.model.named_vars_to_dims["mu"],
        )

    return response


def _mean_scale_ratio(mmm, point, central_tendency) -> xr.DataArray | float:
    """``exp(sigma**2 / 2)`` on the dims of the likelihood scale, or 1 where the scales agree."""
    if mmm.link != "log" or central_tendency == "median":
        return 1.0
    (sigma,) = _compile(mmm, "y_sigma")(point)
    return np.exp(
        _labelled(mmm, sigma, mmm.model.named_vars_to_dims.get("y_sigma", ())) ** 2 / 2
    )


def _window_lift_table(mmm, **columns) -> pd.DataFrame:
    """Two tests: one with a cooldown, one that runs to the last date without one.

    *columns* gives the counterfactual spend, and ``delta_y`` where the spend
    in the data is not above it.
    """
    dates = pd.DatetimeIndex(mmm.model.coords["date"])
    return pd.DataFrame(
        {
            "channel": list(mmm.model.coords["channel"])[:2],
            **{dim: list(mmm.model.coords[dim])[:2] for dim in mmm.dims},
            "start_date": [dates[2], dates[-3]],
            "end_date": [dates[4], dates[-1]],
            "measurement_end": [dates[7], pd.NaT],
            "delta_y": [1.0, 0.5],
            "sigma": [0.3, 0.3],
            **columns,
        }
    )


def _window_lift_oracle(mmm, table, point, central_tendency) -> np.ndarray:
    """Lift of each test from a recompute of ``mu``, with its window selected by label.

    The response under the spend in the data minus the response under the
    counterfactual spend of the row.
    """
    spend = _channel_spend(mmm)
    response = _response_under(mmm, point)
    observed = response(spend)
    ratio = _mean_scale_ratio(mmm, point, central_tendency)
    lifts = []
    for _, row in table.iterrows():
        cell = {dim: row[dim] for dim in mmm.dims}
        window = {
            "date": slice(row["start_date"], row["end_date"]),
            "channel": row["channel"],
            **cell,
        }
        counterfactual = spend.copy()
        if "counterfactual_spend_factor" in row:
            counterfactual.loc[window] = (
                counterfactual.loc[window] * row["counterfactual_spend_factor"]
            )
        else:
            counterfactual.loc[window] = counterfactual.loc[window] - row["delta_x"]
        change = (observed - response(counterfactual)) * ratio
        measured_end = (
            row["end_date"]
            if pd.isna(row["measurement_end"])
            else row["measurement_end"]
        )
        measured = slice(row["start_date"], measured_end)
        lifts.append(float(change.sel(date=measured, **cell).sum()))
    return np.array(lifts)


@pytest.mark.parametrize(
    "model, change, central_tendency",
    [
        ("funnel", {"counterfactual_spend_factor": [0.0, 0.5]}, "mean"),
        ("funnel", {"delta_x": [0.1, -0.05], "delta_y": [1.0, -0.5]}, "mean"),
        ("halo", {"counterfactual_spend_factor": [0.0, 0.5]}, "mean"),
        ("funnel-log", {"counterfactual_spend_factor": [0.0, 0.5]}, "mean"),
        ("funnel-log", {"counterfactual_spend_factor": [0.0, 0.5]}, "median"),
        ("geo-log", {"counterfactual_spend_factor": [0.0, 0.5]}, "mean"),
    ],
    ids=["factor", "delta-x", "halo", "log-mean", "log-median", "geo-log-mean"],
)
def test_window_lift_matches_counterfactual_oracle(
    funnel_mmm_data, model, change, central_tendency
):
    mmm = _spend_reading_mmm(model, funnel_mmm_data)
    table = _window_lift_table(mmm, **change)
    mmm.add_lift_test_measurements(table, central_tendency=central_tendency)

    point = _shifted_point(mmm)
    lift, lift_original = _compile(
        mmm,
        "lift_measurements_model_estimated_lift",
        "lift_measurements_model_estimated_lift_original_scale",
    )(point)
    expected = _window_lift_oracle(mmm, table, point, central_tendency)

    np.testing.assert_allclose(lift, expected, rtol=1e-10)
    target_scale = float(mmm.model["target_scale"].get_value())
    np.testing.assert_allclose(lift_original, expected * target_scale)
    # delta_y and sigma enter the likelihood in the model's scaled target units.
    term = mmm.model.compile_logp(vars=[mmm.model["lift_measurements"]])
    np.testing.assert_allclose(
        term(point),
        stats.norm.logpdf(
            table["delta_y"] / target_scale, expected, table["sigma"] / target_scale
        ).sum(),
        rtol=1e-10,
    )
    assert mmm._lift_test_calibrations[0]["central_tendency"] == central_tendency
    # The cooldown of the first test carries part of its lift, so the oracle
    # tells a lift summed to end_date from one summed to measurement_end.
    no_cooldown = _window_lift_oracle(
        mmm, table.assign(measurement_end=table["end_date"]), point, central_tendency
    )
    assert not np.isclose(expected[0], no_cooldown[0])


def test_window_lift_tests_refuse_a_model_with_unordered_dates(funnel_mmm_data):
    """A window is a slice of positions, which is empty on such a model."""
    data = {
        key: funnel_mmm_data[key].isel(date=slice(None, None, -1)) for key in ("X", "y")
    }
    mmm = _funnel_calibration_mmm(data, [])
    with pytest.raises(ValueError, match="increasing order"):
        mmm.add_lift_test_measurements(
            _window_lift_table(mmm, counterfactual_spend_factor=[0.0, 0.0])
        )


def test_window_lift_of_a_go_dark_test_that_is_in_the_data(funnel_mmm_data):
    """The data holds the dark weeks, so the row gives the plan they replaced."""
    X = funnel_mmm_data["X"].copy(deep=True)
    plan = float(X["media"].isel(channel=0).mean())
    X["media"].values[8:12, 0] = 0.0
    mmm = _funnel_calibration_mmm(
        {"X": X, "y": funnel_mmm_data["y"]}, [_funnel_effect()]
    )
    dates = pd.DatetimeIndex(mmm.model.coords["date"])
    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "start_date": [dates[8]],
            "end_date": [dates[11]],
            "measurement_end": [dates[14]],
            "delta_x": [-plan],
            "delta_y": [-1.0],
            "sigma": [0.3],
        }
    )
    mmm.add_lift_test_measurements(table)

    lift = _compile(mmm, "lift_measurements_model_estimated_lift")
    point = _shifted_point(mmm)
    (at_point,) = lift(point)
    np.testing.assert_allclose(
        at_point, _window_lift_oracle(mmm, table, point, "mean"), rtol=1e-10
    )
    # Dark minus plan is a loss, and it moves with the parameters: the test
    # carries information about them, which a lift of zero would not.
    assert at_point[0] < 0
    (elsewhere,) = lift({k: np.asarray(v) + 0.4 for k, v in point.items()})
    assert not np.isclose(at_point[0], elsewhere[0], rtol=1e-3)

    # Compared with no spend, a window without spend has nothing to measure.
    holdout = table.drop(columns="delta_x").assign(
        counterfactual_spend_factor=0.0, delta_y=1.0
    )
    with pytest.raises(ValueError, match="no spend in the window"):
        mmm.add_lift_test_measurements(holdout, name="holdout")
    assert "holdout" not in mmm.model.named_vars


def test_window_lift_warns_when_delta_y_opposes_the_difference_in_spend(
    funnel_calibration_mmm,
):
    """A loss measured against no spend is a row written the other way round."""
    mmm = funnel_calibration_mmm
    table = _window_lift_table(
        mmm, counterfactual_spend_factor=[0.0, 0.0], delta_y=[-1.0, 0.5]
    )
    with pytest.warns(UserWarning, match=r"Lift tests \[0\] have a 'delta_y'"):
        mmm.add_lift_test_measurements(table)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*have a 'delta_y'.*")
        mmm.add_lift_test_measurements(
            table.assign(delta_y=[1.0, 0.5]), name="consistent"
        )


def test_steady_state_table_refused_on_mediated_model(funnel_calibration_mmm):
    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.raises(ValueError, match=r"reads the spend of \['channel_1'\]"):
        funnel_calibration_mmm.add_lift_test_measurements(table, paths="total")
    assert "lift_measurements" not in funnel_calibration_mmm.model.named_vars

    funnel_calibration_mmm.add_lift_test_measurements(table, paths="direct")
    assert funnel_calibration_mmm._lift_test_calibrations[0]["paths"] == "direct"


def test_steady_state_table_warns_and_stays_direct_by_default(funnel_mmm_data):
    """Earlier releases calibrated the saturation curve whatever the model."""
    mmm = _funnel_calibration_mmm(funnel_mmm_data, [_FirstChannelEffect()])
    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.warns(FutureWarning, match="a future release will refuse it"):
        mmm.add_lift_test_measurements(table)
    assert mmm._lift_test_calibrations[0]["paths"] == "direct"

    # No effect reads channel_2, so its curve is its whole response.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mmm.add_lift_test_measurements(
            table.assign(channel="channel_2"), name="unread", paths="total"
        )
        mmm.add_lift_test_measurements(
            table.assign(channel="channel_2"), name="unread_default"
        )
    assert [record["paths"] for record in mmm._lift_test_calibrations[1:]] == [
        "total",
        "total",
    ]


@pytest.mark.parametrize(
    "mutate, kwargs, error, match",
    [
        (
            lambda t: t.drop(columns="counterfactual_spend_factor"),
            {},
            KeyError,
            "exactly one of",
        ),
        (lambda t: t.assign(delta_x=1.0), {}, KeyError, "exactly one of"),
        (
            lambda t: t.assign(end_date=pd.Timestamp("1999-01-04")),
            {},
            ValueError,
            "must be a date of the model",
        ),
        (
            lambda t: t.assign(measurement_end=t["start_date"]),
            {},
            ValueError,
            "start_date <= end_date <= measurement_end",
        ),
        (
            lambda t: t.assign(counterfactual_spend_factor=-1.0),
            {},
            ValueError,
            "non-negative",
        ),
        (lambda t: t.drop(columns="sigma"), {}, KeyError, "sigma"),
        (
            lambda t: t.drop(columns="counterfactual_spend_factor").assign(
                delta_x=100.0
            ),
            {},
            ValueError,
            "counterfactual spend would be negative",
        ),
        (
            lambda t: t.assign(counterfactual_spend_factor=1.0),
            {},
            ValueError,
            "equals the model's spend",
        ),
        (
            lambda t: t.drop(columns="counterfactual_spend_factor").assign(delta_x=0.0),
            {},
            ValueError,
            "equals the model's spend",
        ),
        (lambda t: t.iloc[:0], {}, ValueError, "has no rows"),
        (lambda t: t.assign(x=1.0), {}, ValueError, "both 'x' and 'start_date'"),
        (
            lambda t: t,
            {"likelihood": Prior("Gamma")},
            ValueError,
            "not supported for total-effect",
        ),
        (lambda t: t, {"paths": "direct"}, ValueError, "describes total-effect tests"),
        (lambda t: t, {"paths": "mediated"}, ValueError, "paths must be"),
        (
            lambda t: t,
            {"central_tendency": "mode"},
            ValueError,
            "central_tendency must be",
        ),
    ],
    ids=[
        "no-change",
        "two-changes",
        "unknown-date",
        "order",
        "negative-factor",
        "no-sigma",
        "negative-spend",
        "factor-of-one",
        "no-difference",
        "no-rows",
        "both-formats",
        "gamma",
        "direct-paths",
        "unknown-paths",
        "unknown-central-tendency",
    ],
)
def test_window_table_validation(funnel_calibration_mmm, mutate, kwargs, error, match):
    mmm = funnel_calibration_mmm
    table = mutate(_window_lift_table(mmm, counterfactual_spend_factor=[0.0, 0.0]))
    with pytest.raises(error, match=match):
        mmm.add_lift_test_measurements(table, **kwargs)
    assert "lift_measurements" not in mmm.model.named_vars
    assert mmm._lift_test_calibrations == []


def _funnel_cpt_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "channel": _FUNNEL_CHANNELS,
            "cost_per_target": [2.0, 3.0],
            "sigma": [0.5, 0.7],
        }
    )


@pytest.mark.parametrize(
    "model, central_tendency, rows",
    [
        ("funnel", "median", slice(None)),
        ("halo", "median", slice(None)),
        ("funnel-log", "median", slice(None)),
        ("funnel-log", "mean", slice(None)),
        ("funnel", "median", slice(1)),
    ],
    ids=["funnel", "halo", "log-median", "log-mean", "one-channel"],
)
def test_cost_per_target_total_matches_counterfactual_oracle(
    funnel_mmm_data, model, central_tendency, rows
):
    mmm = _spend_reading_mmm(model, funnel_mmm_data)
    table = _funnel_cpt_table().iloc[rows]
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=table,
        central_tendency=central_tendency,
        paths="total",
    )
    assert mmm._cost_per_target_calibrations[0]["format_version"] == 3
    # The direct increment node is registered, as under paths="direct".
    direct_node = (
        "channel_incremental_contribution"
        if mmm.link == "log"
        else "channel_contribution_original_scale"
    )
    assert direct_node in mmm.model.named_vars

    point = _shifted_point(mmm)
    spend = _channel_spend(mmm)
    response = _response_under(mmm, point)
    observed = response(spend)
    scale = float(mmm.model["target_scale"].get_value()) * _mean_scale_ratio(
        mmm, point, central_tendency
    )
    ratios = []
    for channel in table["channel"]:
        without = spend.copy()
        without.loc[{"channel": channel}] = 0.0
        increment = (observed - response(without)) * scale
        ratios.append(float(spend.sel(channel=channel).mean() / increment.mean()))

    term = mmm.model.compile_logp(vars=[mmm.model["cpt_calibration"]])
    np.testing.assert_allclose(
        term(point),
        stats.norm.logpdf(table["cost_per_target"], ratios, table["sigma"]).sum(),
        rtol=1e-10,
    )
    # The posterior holds the ratio that the likelihood compares with the table.
    (registered,) = _compile(mmm, "cpt_calibration_model_estimated_ratio")(point)
    np.testing.assert_allclose(registered, ratios, rtol=1e-10)

    # The direct path, the response with the channel's term minus the response
    # without it, gives another ratio, so a calibration that fell back to it
    # would not match the oracle.
    mu, contribution = _compile(mmm, "mu", "channel_contribution")(point)
    inverse = np.exp if mmm.link == "log" else np.asarray
    direct = (inverse(mu)[:, None] - inverse(mu[:, None] - contribution)) * float(scale)
    direct_ratios = spend.values.mean(axis=0) / direct.mean(axis=0)
    assert not np.allclose(ratios, direct_ratios[: len(ratios)], rtol=1e-3)


@pytest.mark.parametrize(
    "likelihood, target_per_cost",
    [(None, False), (None, True), (Prior("LogNormal"), False)],
    ids=["cost-per-target", "target-per-cost", "lognormal"],
)
def test_cost_per_target_registers_the_ratio_it_calibrates(
    funnel_calibration_mmm, funnel_mmm_data, likelihood, target_per_cost
):
    """Under ``paths="direct"`` it is the ratio of the registered increment node."""
    mmm = funnel_calibration_mmm
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_funnel_cpt_table(),
        likelihood=likelihood,
        target_per_cost=target_per_cost,
        paths="direct",
    )
    ratio, increment = _compile(
        mmm,
        "cpt_calibration_model_estimated_ratio",
        "channel_contribution_original_scale",
    )(_shifted_point(mmm))
    cost_per_target = _channel_spend(mmm).values.mean(axis=0) / increment.mean(axis=0)
    np.testing.assert_allclose(
        ratio, 1 / cost_per_target if target_per_cost else cost_per_target, rtol=1e-10
    )


@pytest.mark.parametrize(
    "effects", [[], [_ConstantEffect()]], ids=["no-effect", "constant-term"]
)
def test_cost_per_target_total_keeps_direct_graph_when_no_effect_reads_spend(
    funnel_mmm_data, effects
):
    mmm = _funnel_calibration_mmm(funnel_mmm_data, effects)
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"], calibration_data=_funnel_cpt_table()
    )
    record = mmm._cost_per_target_calibrations[0]
    assert (record["paths"], record["format_version"]) == ("total", 2)
    # The direct increment node is registered and shared between calibrations.
    assert "channel_contribution_original_scale" in mmm.model.named_vars


def test_cost_per_target_default_paths_warns_when_an_effect_reads_spend(
    funnel_calibration_mmm, funnel_mmm_data
):
    """Earlier releases calibrated the direct path on such a model."""
    spend, table = funnel_mmm_data["X_df"], _funnel_cpt_table()
    with pytest.warns(FutureWarning, match="total effect by default"):
        funnel_calibration_mmm.add_cost_per_target_calibration(
            data=spend, calibration_data=table
        )
    assert funnel_calibration_mmm._cost_per_target_calibrations[0]["paths"] == "total"

    # A stated choice does not warn, and neither does a model in which the two
    # paths are the same.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*total effect by default.*")
        funnel_calibration_mmm.add_cost_per_target_calibration(
            data=spend, calibration_data=table, name_prefix="stated", paths="total"
        )
        _funnel_calibration_mmm(funnel_mmm_data, []).add_cost_per_target_calibration(
            data=spend, calibration_data=table
        )


@pytest.mark.parametrize(
    "effects, expected",
    [
        ([], set()),
        ([_FirstChannelEffect()], {0}),
        ([_FirstContributionEffect()], {0}),
        ([_HaloEffect()], {0, 1}),
        ([_FirstChannelEffect(), _HaloEffect()], {0, 1}),
    ],
    ids=[
        "no-effect",
        "selected-channel",
        "selected-contribution",
        "summed-contribution",
        "both",
    ],
)
def test_channels_whose_spend_an_effect_reads(funnel_mmm_data, effects, expected):
    mmm = _funnel_calibration_mmm(funnel_mmm_data, effects)
    assert mmm._spend_read_channels == expected


@pytest.mark.parametrize("likelihood", [None, Prior("LogNormal")])
def test_cost_per_target_on_a_channel_no_effect_reads_is_the_direct_likelihood(
    funnel_mmm_data, likelihood
):
    """The default does not warn there, whatever the likelihood."""
    spend, table = funnel_mmm_data["X_df"], _funnel_cpt_table().iloc[[1]]
    logps, records = {}, {}
    for paths in (None, "direct"):
        mmm = _funnel_calibration_mmm(funnel_mmm_data, [_FirstChannelEffect()])
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            mmm.add_cost_per_target_calibration(
                data=spend, calibration_data=table, likelihood=likelihood, paths=paths
            )
        logps[paths] = mmm.model.compile_logp()
        (records[paths],) = mmm._cost_per_target_calibrations
        point = _shifted_point(mmm)
    assert (records[None]["paths"], records[None]["format_version"]) == ("total", 2)
    np.testing.assert_allclose(logps[None](point), logps["direct"](point), rtol=1e-12)


def test_cost_per_target_warning_names_the_channels_an_effect_reads(funnel_mmm_data):
    """One read channel puts the whole call on the counterfactual."""
    mmm = _funnel_calibration_mmm(funnel_mmm_data, [_FirstChannelEffect()])
    with pytest.warns(FutureWarning, match=r"reads the spend of \['channel_1'\], so"):
        mmm.add_cost_per_target_calibration(
            data=funnel_mmm_data["X_df"], calibration_data=_funnel_cpt_table()
        )
    record = mmm._cost_per_target_calibrations[0]
    assert (record["paths"], record["format_version"]) == ("total", 3)


def test_cost_per_target_lognormal_cannot_calibrate_a_total(
    funnel_calibration_mmm, funnel_mmm_data
):
    """The total increment has no fixed sign, so LogNormal has no ratio to log."""
    mmm = funnel_calibration_mmm
    arguments = dict(
        data=funnel_mmm_data["X_df"],
        calibration_data=_funnel_cpt_table(),
        likelihood=Prior("LogNormal"),
    )
    with pytest.raises(ValueError, match="LogNormal needs a positive model ratio"):
        mmm.add_cost_per_target_calibration(**arguments, paths="total")
    assert "cpt_calibration" not in mmm.model.named_vars
    assert "channel_contribution_original_scale" not in mmm.model.named_vars
    assert mmm._cost_per_target_calibrations == []

    # Earlier releases fitted the direct path here, so the default keeps it.
    with pytest.warns(FutureWarning, match="calibrates the direct path"):
        mmm.add_cost_per_target_calibration(**arguments)
    record = mmm._cost_per_target_calibrations[0]
    assert (record["paths"], record["format_version"]) == ("direct", 2)


def test_copied_model_still_calibrates_the_total_effect(
    funnel_calibration_mmm, funnel_mmm_data
):
    """A copy has other variables, and still knows that an effect reads spend."""
    copied = copy.deepcopy(funnel_calibration_mmm)
    copied.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_funnel_cpt_table(),
        paths="total",
    )
    assert copied._cost_per_target_calibrations[0]["format_version"] == 3


def test_cost_per_target_calibration_rejects_unknown_paths(
    funnel_calibration_mmm, funnel_mmm_data
):
    with pytest.raises(ValueError, match="paths must be"):
        funnel_calibration_mmm.add_cost_per_target_calibration(
            data=funnel_mmm_data["X_df"],
            calibration_data=_funnel_cpt_table(),
            paths="mediated",
        )
    assert "cpt_calibration" not in funnel_calibration_mmm.model.named_vars


@pytest.mark.parametrize("method", ["lift", "cpt"])
def test_total_effect_refuses_random_spend_path(funnel_mmm_data, method):
    mmm = _funnel_calibration_mmm(
        funnel_mmm_data, [LatentDemandEffect(prefix="latent")]
    )
    with pytest.raises(NotImplementedError, match="latent_demand"):
        if method == "lift":
            mmm.add_lift_test_measurements(
                _window_lift_table(mmm, counterfactual_spend_factor=[0.0, 0.0])
            )
        else:
            mmm.add_cost_per_target_calibration(
                data=funnel_mmm_data["X_df"], calibration_data=_funnel_cpt_table()
            )
    # The direct path is still available.
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_funnel_cpt_table(),
        paths="direct",
    )


def test_log_link_steady_state_table_on_mediated_channel(funnel_mmm_data):
    """No earlier release fitted it, so it is refused where the identity link warns."""
    mmm = _funnel_calibration_mmm(funnel_mmm_data, [_funnel_effect()], link="log")
    rows = pd.DataFrame(
        {
            "channel": _FUNNEL_CHANNELS[:1],
            **{dim: list(mmm.model.coords[dim])[:1] for dim in mmm.dims},
            "date": pd.DatetimeIndex(mmm.model.coords["date"])[[5]],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.raises(ValueError, match="or pass paths='direct'"):
        mmm.add_lift_test_measurements(rows)
    mmm.add_lift_test_measurements(rows, paths="direct")
    assert "lift_measurements" in mmm.model.named_vars


def test_total_effect_calibrations_round_trip(mock_pymc_sample, tmp_path):
    mmm, X, y = _mediated_mmm()
    mmm.add_lift_test_measurements(
        _window_lift_table(mmm, counterfactual_spend_factor=[0.0, 0.0]),
        central_tendency="median",
    )
    mmm.add_cost_per_target_calibration(
        data=X, calibration_data=_funnel_cpt_table(), paths="total"
    )
    mmm.fit(X, y)

    path = str(tmp_path / "total.nc")
    mmm.save(path)
    with warnings.catch_warnings():
        # The replay states the saved `paths`, so it does not warn about the default.
        warnings.filterwarnings("error", message=".*total effect by default.*")
        loaded = MMM.load(path)

    assert loaded._lift_test_calibrations == mmm._lift_test_calibrations
    assert loaded._lift_test_calibrations[0]["paths"] == "total"
    assert loaded._cost_per_target_calibrations == mmm._cost_per_target_calibrations
    point = mmm.model.initial_point()
    np.testing.assert_allclose(
        loaded.model.compile_logp()(point), mmm.model.compile_logp()(point)
    )
    # The calibrated ratio is a posterior variable, and the replay registers it.
    assert mmm.idata.posterior["cpt_calibration_model_estimated_ratio"].dims == (
        "chain",
        "draw",
        "_cpt_calibration",
    )
    assert "cpt_calibration_model_estimated_ratio" in loaded.model.named_vars

    # Fewer dates than the model was fitted on: nothing in either calibration
    # has the length of the fitted date axis.
    X_new = X.iloc[:5].assign(date=X["date"].iloc[:5] + pd.Timedelta(weeks=len(X)))
    predictive = loaded.sample_posterior_predictive(X_new, extend_idata=False)
    assert predictive.sizes["date"] == 5


def test_calibration_records_without_paths_load_as_direct(mock_pymc_sample, tmp_path):
    """A file saved before ``paths`` existed calibrated the direct path.

    That also holds on a model with a mediator, where the default would refuse
    the lift table and calibrate another cost-per-target increment.
    """
    mmm, X, y = _mediated_mmm()
    mmm.add_lift_test_measurements(
        pd.DataFrame(
            {
                "channel": ["channel_1"],
                "x": [1.0],
                "delta_x": [0.5],
                "delta_y": [0.2],
                "sigma": [0.1],
            }
        ),
        paths="direct",
    )
    mmm.add_cost_per_target_calibration(
        data=X, calibration_data=_funnel_cpt_table(), paths="direct"
    )
    mmm.fit(X, y)
    legacy = copy.deepcopy(mmm.idata)
    for attr in ("lift_test_calibrations", "cost_per_target_calibrations"):
        (record,) = json.loads(legacy.attrs[attr])
        del record["paths"]
        legacy.attrs[attr] = json.dumps([record])

    loaded = MMM.load_from_idata(legacy)

    assert loaded._lift_test_calibrations[0]["paths"] == "direct"
    assert loaded._cost_per_target_calibrations[0]["paths"] == "direct"
    np.testing.assert_allclose(
        loaded.model.compile_logp()(mmm.model.initial_point()),
        mmm.model.compile_logp()(mmm.model.initial_point()),
    )
    # The replayed records carry `paths`; that is not a changed calibration.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*recorded at fit time.*")
        loaded.save(str(tmp_path / "resaved.nc"))


def _mmm_with_lift_on_fitted_dates(
    table: str, add_after_fit: bool = False
) -> tuple[MMM, pd.DataFrame, str]:
    """Fit an MMM whose lift test reads the graph at positions of the fitted dates.

    ``one_date`` and ``three_dates`` are steady-state tables under time-varying
    media, ``log_link`` one under the log link; ``window`` is a table of tests
    over windows.
    """
    if table == "window":
        mmm, X, y = _mediated_mmm()
        df_lift_test = _window_lift_table(mmm, counterfactual_spend_factor=[0.0, 0.0])
    else:
        _, X, y = _mediated_mmm()
        mmm = MMM(
            channel_columns=_FUNNEL_CHANNELS,
            date_column="date",
            target_column="y",
            adstock=GeometricAdstock(l_max=3),
            saturation=LogisticSaturation(),
            time_varying_media=table != "log_link",
            link="log" if table == "log_link" else "identity",
        )
        mmm.build_model(X, y)
        # One date is a slice of the date axis; three unevenly spaced ones are not.
        positions = [10] if table == "one_date" else [5, 6, 10]
        df_lift_test = pd.DataFrame(
            {
                "channel": _FUNNEL_CHANNELS[0],
                "date": X["date"].iloc[positions].to_numpy(),
                "x": 1.0,
                "delta_x": 0.5,
                "delta_y": 0.2,
                "sigma": 0.1,
            }
        )
    if add_after_fit:
        mmm.fit(X, y)
        mmm.add_lift_test_measurements(df_lift_test)
    else:
        mmm.add_lift_test_measurements(df_lift_test)
        mmm.fit(X, y)
    return mmm, X, "lift_measurements_model_estimated_lift"


def _later_dates(X: pd.DataFrame, n: int = 4) -> pd.DataFrame:
    return X.iloc[:n].assign(date=X["date"].iloc[:n] + pd.Timedelta(weeks=len(X)))


@pytest.mark.parametrize("table", ["three_dates", "log_link", "window"])
def test_fit_refuses_new_dates_with_lift_on_fitted_dates(table, mock_pymc_sample):
    """A model saved from this fit could not replay the tests on load."""
    mmm, X, _ = _mmm_with_lift_on_fitted_dates(table)
    y = pd.Series(np.full(len(X), 10.0), name="y")
    X_new = X.assign(date=X["date"] + pd.Timedelta(weeks=len(X)))
    with pytest.raises(ValueError, match="X has 'date' labels other than"):
        mmm.fit(X_new, y)


@pytest.mark.parametrize(
    ("table", "include_last_observations"),
    [
        ("one_date", False),
        ("three_dates", False),
        ("three_dates", True),
        ("log_link", False),
        ("window", False),
    ],
)
def test_posterior_predictive_on_other_dates_keeps_fitted_lift(
    table, include_last_observations, mock_pymc_sample
):
    mmm, X, lift = _mmm_with_lift_on_fitted_dates(table)
    kwargs = {
        "extend_idata": False,
        "combined": False,
        "include_last_observations": include_last_observations,
    }

    predictive = mmm.sample_posterior_predictive(_later_dates(X), **kwargs)

    assert predictive.sizes["date"] == 4
    assert np.isfinite(predictive["y"]).all()
    assert np.isfinite(predictive["lift_measurements"]).all()

    names = [lift, f"{lift}_original_scale"]
    lifts = mmm.sample_posterior_predictive(
        _later_dates(X), var_names=["y", *names], **kwargs
    )
    for name in names:
        np.testing.assert_allclose(
            lifts[name].transpose("chain", "draw", ...),
            mmm.idata.posterior[name].transpose("chain", "draw", ...),
        )


@pytest.mark.parametrize("table", ["three_dates", "log_link", "window"])
def test_posterior_predictive_on_other_spend_keeps_fitted_lift(table, mock_pymc_sample):
    """The lift describes the fitted data, also when only the spend of ``X`` differs."""
    mmm, X, lift = _mmm_with_lift_on_fitted_dates(table)
    scenario = X.assign(**{channel: 2 * X[channel] for channel in _FUNNEL_CHANNELS})

    for X_new in (scenario, pd.concat([scenario, _later_dates(X)])):
        predictive = mmm.sample_posterior_predictive(
            X_new, extend_idata=False, combined=False, var_names=[lift]
        )
        np.testing.assert_allclose(
            predictive[lift].transpose("chain", "draw", ...),
            mmm.idata.posterior[lift].transpose("chain", "draw", ...),
        )


@pytest.mark.parametrize("table", ["three_dates", "log_link", "window"])
def test_posterior_predictive_of_a_loaded_model_keeps_fitted_lift(
    table, mock_pymc_sample, tmp_path
):
    """The replayed tests are the ones the model was fitted with."""
    mmm, X, lift = _mmm_with_lift_on_fitted_dates(table)
    path = str(tmp_path / "lift.nc")
    mmm.save(path)

    predictive = MMM.load(path).sample_posterior_predictive(
        _later_dates(X), extend_idata=False, combined=False, var_names=[lift]
    )

    np.testing.assert_allclose(
        predictive[lift].transpose("chain", "draw", ...),
        mmm.idata.posterior[lift].transpose("chain", "draw", ...),
    )


def test_posterior_predictive_on_other_dates_keeps_user_freeze_vars(mock_pymc_sample):
    mmm, X, lift = _mmm_with_lift_on_fitted_dates("three_dates")

    with patch.object(
        pm, "sample_posterior_predictive", wraps=pm.sample_posterior_predictive
    ) as spy:
        mmm.sample_posterior_predictive(
            _later_dates(X), extend_idata=False, freeze_vars="intercept_contribution"
        )

    assert spy.call_args.kwargs["freeze_vars"] == ["intercept_contribution", lift]


@pytest.mark.parametrize("table", ["one_date", "log_link", "window"])
def test_posterior_predictive_on_other_dates_with_lift_added_after_fit(
    table, mock_pymc_sample
):
    """Such a lift has no posterior draws to keep, so it is left out."""
    mmm, X, lift = _mmm_with_lift_on_fitted_dates(table, add_after_fit=True)
    X_later = _later_dates(X)

    for kwargs in (
        {"var_names": "lift_measurements"},
        {"var_names": [f"{lift}_original_scale"]},
        {"sample_vars": ["y", "lift_measurements"]},
    ):
        with pytest.raises(ValueError, match="added or changed after the fit"):
            mmm.sample_posterior_predictive(X_later, extend_idata=False, **kwargs)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*after the fit.*")
        for kwargs in ({"var_names": "y"}, {"sample_vars": ["y"]}):
            predictive = mmm.sample_posterior_predictive(
                X_later, extend_idata=False, **kwargs
            )
            assert np.isfinite(predictive["y"]).all()
        in_sample = mmm.sample_posterior_predictive(X, extend_idata=False)
        assert np.isfinite(in_sample["lift_measurements"]).all()

    with pytest.warns(UserWarning, match="left out of these draws"):
        predictive = mmm.sample_posterior_predictive(X_later, extend_idata=False)
    assert list(predictive.data_vars) == ["y"]
    with pytest.warns(UserWarning, match="left out of these draws"):
        assert np.isfinite(mmm.predict(X_later, extend_idata=False)).all()


@pytest.mark.parametrize("dates", ["as_many_later", "first_five"])
def test_posterior_predictive_needs_every_fitted_date_first(dates, mock_pymc_sample):
    """The positions of a lift without draws hold only after all the fitted dates."""
    mmm, X, lift = _mmm_with_lift_on_fitted_dates("one_date", add_after_fit=True)
    X_new = X.iloc[:5] if dates == "first_five" else _later_dates(X, len(X))
    with pytest.raises(ValueError, match="added or changed after the fit"):
        mmm.sample_posterior_predictive(X_new, extend_idata=False, var_names=[lift])


def test_posterior_predictive_on_other_dates_computes_a_lift_without_dates(
    mock_pymc_sample,
):
    """A steady-state lift under the identity link reads no date, so any date will do."""
    _, X, y = _mediated_mmm()
    mmm = MMM(
        channel_columns=_FUNNEL_CHANNELS,
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(X, y)
    mmm.fit(X, y)
    mmm.add_lift_test_measurements(
        pd.DataFrame(
            {
                "channel": _FUNNEL_CHANNELS[:1],
                "x": [1.0],
                "delta_x": [0.5],
                "delta_y": [0.2],
                "sigma": [0.1],
            }
        )
    )
    predictive = mmm.sample_posterior_predictive(_later_dates(X), extend_idata=False)
    assert np.isfinite(predictive["lift_measurements"]).all()


def test_posterior_predictive_on_other_dates_keeps_every_fitted_lift(mock_pymc_sample):
    mmm, X, y = _mediated_mmm()
    names = ("first", "second")
    for name, factor in zip(names, (0.0, 0.5), strict=True):
        mmm.add_lift_test_measurements(
            _window_lift_table(mmm, counterfactual_spend_factor=[factor, factor]),
            name=name,
        )
    mmm.fit(X, y)
    lifts = [f"{name}_model_estimated_lift" for name in names]
    predictive = mmm.sample_posterior_predictive(
        _later_dates(X), extend_idata=False, combined=False, var_names=lifts
    )
    for lift in lifts:
        np.testing.assert_allclose(
            predictive[lift].transpose("chain", "draw", ...),
            mmm.idata.posterior[lift].transpose("chain", "draw", ...),
        )


def test_posterior_predictive_on_other_dates_with_lift_changed_after_fit(
    mock_pymc_sample,
):
    """The posterior holds the lift of the table the model was fitted with."""
    mmm, X, lift = _mmm_with_lift_on_fitted_dates("three_dates")
    rows = pd.DataFrame(
        {
            "channel": _FUNNEL_CHANNELS[0],
            "date": X["date"].iloc[[5, 6, 10]].to_numpy(),
            "x": 2.0,
            "delta_x": 0.5,
            "delta_y": 0.2,
            "sigma": 0.1,
        }
    )
    mmm.build_model(X, pd.Series(np.full(len(X), 10.0), name="y"))
    mmm.add_lift_test_measurements(rows)

    with pytest.raises(ValueError, match="added or changed after the fit"):
        mmm.sample_posterior_predictive(
            _later_dates(X), extend_idata=False, var_names=[lift]
        )


@pytest.mark.parametrize(
    "channel, start, end, measure_end, factor",
    [("channel_1", 6, 8, 11, 0.0), ("channel_1", 6, 8, 10, 1.5)],
    ids=["go-dark", "increase"],
)
def test_window_lift_matches_incrementality(
    funnel_mmm_data, channel, start, end, measure_end, factor
):
    """The window lift is Incrementality's total, summed to ``measurement_end``."""
    base = _build_funnel_mmm(funnel_mmm_data, "identity")
    dates = pd.DatetimeIndex(funnel_mmm_data["X"]["date"].values)
    table = pd.DataFrame(
        {
            "channel": [channel],
            "start_date": [dates[start]],
            "end_date": [dates[end]],
            "measurement_end": [dates[measure_end]],
            "counterfactual_spend_factor": [factor],
            "delta_y": [1.0 if factor <= 1 else -1.0],
            "sigma": [1.0],
        }
    )
    calibrated = _build_funnel_mmm(funnel_mmm_data, "identity")
    calibrated.add_lift_test_measurements(table)
    name = "lift_measurements_model_estimated_lift_original_scale"
    lift = pm.compute_deterministics(
        base.idata.posterior,
        var_names=[name],
        model=calibrated.model,
        merge_dataset=False,
        progressbar=False,
    )[name].isel({"_lift_measurements_dim": 0})

    split = base.incrementality.split_incremental_contribution_over_time(
        frequency="all_time",
        start_date=dates[start],
        end_date=dates[end],
        counterfactual_spend_factor=factor,
    ).sel(channel=channel)
    through = split.sel(realization_date=slice(dates[start], dates[measure_end])).sum(
        "realization_date"
    )
    # Incrementality reports actual minus counterfactual for a factor of one or
    # below, and counterfactual minus actual above it; the lift is always
    # actual minus counterfactual.
    sign = -1.0 if factor > 1 else 1.0
    np.testing.assert_allclose(lift.values, (sign * through).values, rtol=1e-9)

    # The total differs from the direct path: a regression to direct-only
    # would show here rather than as a numerical mismatch.
    direct = base.incrementality.compute_incremental_contribution(
        frequency="all_time",
        start_date=dates[start],
        end_date=dates[end],
        counterfactual_spend_factor=factor,
        paths="direct",
    ).sel(channel=channel)
    assert not np.allclose(np.abs(lift.values), np.abs(direct.values), rtol=1e-3)


def test_cost_per_target_total_matches_incrementality(funnel_mmm_data):
    """The total ratio equals ``spend_over_contribution(all_time)``, draw for draw."""
    base = _build_funnel_mmm(funnel_mmm_data, "identity")
    calibrated = _build_funnel_mmm(funnel_mmm_data, "identity")
    with calibrated.model:
        pmd.Deterministic(
            "total_increment", calibrated._total_channel_increment({0, 1})
        )
    increment = pm.compute_deterministics(
        base.idata.posterior,
        var_names=["total_increment"],
        model=calibrated.model,
        merge_dataset=False,
        progressbar=False,
    )["total_increment"]

    spend = funnel_mmm_data["X_df"][_FUNNEL_CHANNELS].mean()
    ours = xr.DataArray(
        spend.to_numpy(), dims="channel", coords={"channel": _FUNNEL_CHANNELS}
    ) / increment.mean("date")
    reference = base.incrementality.spend_over_contribution(
        frequency="all_time", central_tendency="median", paths="total"
    )
    np.testing.assert_allclose(
        ours.transpose("chain", "draw", "channel").to_numpy(),
        reference.transpose("chain", "draw", "channel").to_numpy(),
        rtol=1e-9,
    )
