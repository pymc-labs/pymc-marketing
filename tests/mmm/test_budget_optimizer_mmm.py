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
import re
import warnings
from types import SimpleNamespace

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pytensor import function
from pytensor.compile.mode import Mode
from pytensor.graph.traversal import ancestors
from pytensor.xtensor import as_xtensor
from scipy.optimize import approx_fprime

from pymc_marketing.mmm import (
    GeometricAdstock,
    LogisticSaturation,
    PowerPriceResponse,
    TieredPriceResponse,
    merge_models_and_idata,
)
from pymc_marketing.mmm.additive_effect import LinearTrendEffect, MuEffect
from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer, BuildMergedModel
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.mmm import (
    MMM,
    BudgetOptimizerWrapper,
)
from pymc_marketing.mmm.plotting import BudgetPlots
from pymc_marketing.mmm.summary import BudgetSummaryFactory
from pymc_marketing.mmm.utility import average_response
from pymc_marketing.version import __version__


@pytest.fixture(scope="module")
def dummy_df():
    n = 10
    # Data is not needed for optimization of this model
    df = pd.DataFrame(
        data={
            "date_week": pd.date_range(start="2024-01-01", periods=n, freq="W"),
            "channel_1": np.linspace(0, 1, num=n),
            "channel_2": np.linspace(0, 1, num=n),
            # Dim
            "geo": ["A", "B"] * (n // 2),
            "event_1": np.concatenate([np.zeros(n - 1), [1]]),
            "event_2": np.concatenate([[1], np.zeros(n - 1)]),
            "t": range(n),
        }
    )

    y = pd.Series(np.ones(n), name="y")

    df_kwargs = {
        "date_column": "date_week",
        "channel_columns": ["channel_1", "channel_2"],
        "dims": ("geo",),
        "control_columns": ["event_1", "event_2", "t"],
        "target_column": "y",
    }

    return df_kwargs, df, y


@pytest.fixture(scope="module")
def fitted_mmm(dummy_df, mock_pymc_sample):
    """Create and fit a model once for all tests."""
    df_kwargs, X_dummy, y_dummy = dummy_df

    mmm = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        **df_kwargs,
    )

    mmm.build_model(X=X_dummy, y=y_dummy)

    # Fit the model once
    mmm.fit(
        X=X_dummy,
        y=y_dummy,
        chains=2,
        target_accept=0.8,
        tune=50,
        draws=50,
        progressbar=False,
        random_seed=42,
    )

    # Sample posterior predictive
    mmm.sample_posterior_predictive(
        X=X_dummy,
        extend_idata=True,
        combined=True,
        progressbar=False,
        random_seed=42,
    )

    return mmm


@pytest.fixture(scope="module")
def fitted_mmm_tvp(dummy_df, mock_pymc_sample):
    """Create and fit a model with time_varying_media=True."""
    df_kwargs, X_dummy, y_dummy = dummy_df

    mmm = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        time_varying_media=True,
        **df_kwargs,
    )

    mmm.build_model(X=X_dummy, y=y_dummy)
    mmm.fit(
        X=X_dummy,
        y=y_dummy,
        chains=2,
        target_accept=0.8,
        tune=50,
        draws=50,
        progressbar=False,
        random_seed=42,
    )
    mmm.sample_posterior_predictive(
        X=X_dummy,
        extend_idata=True,
        combined=True,
        progressbar=False,
        random_seed=42,
    )
    return mmm


def _build_fitted_mmm_shuffled(channels, dims=("geo",)):
    """Build and fit a real MMM with the given non-alphabetical channels."""
    n = 10
    data = {"date_week": pd.date_range("2023-01-01", periods=n, freq="W")}
    if dims:
        data["geo"] = ["G1", "G2"] * (n // 2)
    for ch in channels:
        data[ch] = np.linspace(0, 1, num=n)
    df = pd.DataFrame(data)
    y = pd.Series(np.ones(n), name="y")

    mmm = MMM(
        date_column="date_week",
        channel_columns=channels,
        dims=dims,
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        target_column="y",
    )
    mmm.build_model(X=df, y=y)
    mmm.fit(X=df, y=y, chains=2, tune=50, draws=50, progressbar=False)
    mmm.sample_posterior_predictive(
        X=df, extend_idata=True, combined=True, progressbar=False
    )
    return mmm


@pytest.fixture(
    scope="module",
    params=[
        ["Z_tv", "A_social"],
        ["Z_tv", "M_radio", "A_social", "D_print", "B_search"],
    ],
    ids=["2ch_shuffled", "5ch_shuffled"],
)
def fitted_mmm_shuffled(request, mock_pymc_sample):
    """Real multidimensional MMM with non-alphabetical channel names."""
    return _build_fitted_mmm_shuffled(request.param, dims=("geo",))


@pytest.fixture(
    scope="module",
    params=[
        ["Z_tv", "A_social"],
        ["Z_tv", "M_radio", "A_social", "D_print", "B_search"],
    ],
    ids=["2ch_shuffled", "5ch_shuffled"],
)
def fitted_mmm_shuffled_1d(request, mock_pymc_sample):
    """Real MMM (no geo dim) with non-alphabetical channel names for dict bounds."""
    return _build_fitted_mmm_shuffled(request.param, dims=())


compile_kwargs = pytest.mark.parametrize(
    "compile_kwargs",
    [
        None,  # Default
        # {"mode": "JAX"},  # JAX backend
        # {"mode": "NUMBA"},  # Numba backend
    ],
    ids=[
        "default",
        # "jax_backend",
        # "numba_backend",
    ],
)


@compile_kwargs
def test_optimize_budget_forwards_constraints(dummy_df, fitted_mmm, compile_kwargs):
    """`optimize_budget` forwards `constraints` to the BudgetOptimizer.

    An infeasible custom constraint must surface as a failed optimization,
    proving the constraint reached the optimizer through the wrapper.
    """
    from pymc_marketing.mmm.budget_optimizer import MinimizeException
    from pymc_marketing.mmm.constraints import Constraint

    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        compile_kwargs=compile_kwargs,
    )

    # sum(budgets) == 1e6 is unreachable with budget=1 and default (0, 1) bounds.
    infeasible = Constraint(
        key="too_much",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            budgets_sym.sum() - 1e6
        ),
        constraint_type="eq",
    )

    with pytest.raises(MinimizeException):
        optimizable_model.optimize_budget(budget=1, constraints=[infeasible])


@compile_kwargs
def test_budget_optimizer_no_mask(dummy_df, fitted_mmm, compile_kwargs):
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizable_model.optimize_budget(
        budget=1,
        budgets_to_optimize=None,  # No mask provided
    )

    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.shape == (2, 2)  # 2 channels, 2 geos
    assert result.success
    assert optimal_budgets.attrs.get("pymc_marketing_version") == __version__


@compile_kwargs
def test_budget_optimizer_correct_mask(dummy_df, fitted_mmm, compile_kwargs):
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    budgets_to_optimize = xr.DataArray(
        np.array([[True, False], [True, True]]),
        dims=["channel", "geo"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
        },
    )

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizable_model.optimize_budget(
        budget=1,
        budgets_to_optimize=budgets_to_optimize,
    )

    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.shape == (2, 2)  # 2 channels, 2 geos
    assert result.success


@pytest.mark.parametrize("mask", (False, True))
def test_budget_optimizer_time_varying_media(dummy_df, fitted_mmm_tvp, mask):
    """Regression test for #2104: optimizer must work with time_varying_media=True."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    if mask:
        budgets_to_optimize = xr.DataArray(
            np.array([[True, False], [True, True]]),
            dims=["channel", "geo"],
            coords={"channel": ["channel_1", "channel_2"], "geo": ["A", "B"]},
        )
    else:
        budgets_to_optimize = None

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm_tvp,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
    )

    optimal_budgets, result = optimizable_model.optimize_budget(
        budget=1,
        budgets_to_optimize=budgets_to_optimize,
        return_if_fail=True,
    )

    assert optimizable_model.num_periods == 10
    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.sizes == {"geo": 2, "channel": 2}
    assert result.success


@compile_kwargs
def test_budget_optimizer_incorrect_mask(dummy_df, fitted_mmm, compile_kwargs):
    df_kwargs, X_dummy, y_dummy = dummy_df

    # Simulate a case where the model has no information for one channel-geo combination
    # by creating a new model with modified data
    X_modified = X_dummy.copy()
    X_modified.loc[X_modified["geo"] == "A", "channel_2"] = 0.0

    # Create a new model with modified data (channel_2 in geo A has no spend)
    mmm_modified = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        **df_kwargs,
    )
    mmm_modified.build_model(X=X_modified, y=y_dummy)
    mmm_modified.fit(
        X=X_modified,
        y=y_dummy,
        chains=2,
        target_accept=0.8,
        tune=50,
        draws=50,
        progressbar=False,
    )
    mmm_modified.sample_posterior_predictive(
        X=X_modified,
        extend_idata=True,
        combined=True,
        progressbar=False,
    )

    # Create a mask that tries to optimize all channels including the zero one
    budgets_to_optimize = xr.DataArray(
        np.array([[True, True], [True, True]]),
        dims=["channel", "geo"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
        },
    )

    optimizable_model = BudgetOptimizerWrapper(
        model=mmm_modified,
        start_date=X_modified["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_modified["date_week"].max() + pd.Timedelta(weeks=10),
        compile_kwargs=compile_kwargs,
    )

    msg = (
        "budgets_to_optimize mask contains True values at coordinates where the model has no "
        "information."
    )
    with pytest.raises(ValueError, match=msg):
        optimizable_model.optimize_budget(
            budget=1,
            budgets_to_optimize=budgets_to_optimize,
        )


@compile_kwargs
def test_time_distribution_by_geo_only(dummy_df, fitted_mmm, compile_kwargs):
    """Test time distribution factors that vary by geo only (same for all channels in a geo).

    Note: Even though the factors only vary by geo, we must specify all budget dimensions
    (channel and geo). The BudgetOptimizer validates that budget_distribution_over_period
    has dims ("date", *budget_dims) where budget_dims includes all dimensions from channel_data
    except "date".
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),  # 4 weeks
        compile_kwargs=compile_kwargs,
    )

    # First, let's try with only geo dimension to demonstrate it fails
    time_factors_geo_only = xr.DataArray(
        np.array(
            [
                [0.7, 0.1],  # date 0: geo A front-loaded, geo B back-loaded
                [0.2, 0.2],  # date 1
                [0.1, 0.3],  # date 2
                [0.0, 0.4],  # date 3
            ]
        ),
        dims=["date", "geo"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
        },
    )

    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    # This should raise ValueError because we need all budget dimensions
    with pytest.raises(
        ValueError,
        match=r"budget_distribution_over_period must have dims.*but got",
    ):
        BudgetOptimizer(
            model=optimizable_model,
            num_periods=4,
            budget_distribution_over_period=time_factors_geo_only,
            response_variable="total_media_contribution_original_scale",
            compile_kwargs=compile_kwargs,
        )

    # Now create the correct format with all dimensions (even though channels have same values)
    # Create time distribution factors that vary by geo only
    # Geo A: front-loaded, Geo B: back-loaded
    time_factors_data = np.array(
        [
            # date 0
            [
                [0.7, 0.7],  # geo A: channel_1, channel_2 (same values)
                [0.1, 0.1],  # geo B: channel_1, channel_2 (same values)
            ],
            # date 1
            [
                [0.2, 0.2],  # geo A: channel_1, channel_2
                [0.2, 0.2],  # geo B: channel_1, channel_2
            ],
            # date 2
            [
                [0.1, 0.1],  # geo A: channel_1, channel_2
                [0.3, 0.3],  # geo B: channel_1, channel_2
            ],
            # date 3
            [
                [0.0, 0.0],  # geo A: channel_1, channel_2
                [0.4, 0.4],  # geo B: channel_1, channel_2
            ],
        ]
    )

    budget_distribution_over_period = xr.DataArray(
        time_factors_data,
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    # Create the budget optimizer directly with time factors
    optimizer = BudgetOptimizer(
        model=optimizable_model,
        num_periods=4,
        budget_distribution_over_period=budget_distribution_over_period,
        response_variable="total_media_contribution_original_scale",
        # No custom utility function needed with fitted model!
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizer.allocate_budget(
        total_budget=100,
    )

    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.shape == (2, 2)  # 2 channels, 2 geos
    assert result.success
    assert np.abs(optimal_budgets.sum().item() - 100) < 1e-6


@compile_kwargs
def test_time_distribution_with_zero_bounds(dummy_df, fitted_mmm, compile_kwargs):
    """Test time distribution with some channels having zero budget bounds."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),  # 4 weeks
        compile_kwargs=compile_kwargs,
    )

    # Create time distribution factors for all channel-geo combinations
    budget_distribution_over_period = xr.DataArray(
        np.array(
            [
                # date 0
                [
                    [0.7, 0.1],  # geo A: channel_1, channel_2
                    [0.25, 0.4],
                ],  # geo B: channel_1, channel_2
                # date 1
                [
                    [0.2, 0.2],  # geo A
                    [0.25, 0.3],
                ],  # geo B
                # date 2
                [
                    [0.1, 0.3],  # geo A
                    [0.25, 0.2],
                ],  # geo B
                # date 3
                [
                    [0.0, 0.4],  # geo A
                    [0.25, 0.1],
                ],  # geo B
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    # Set budget bounds: channel_2 in geo A gets zero budget
    budget_bounds = xr.DataArray(
        np.array(
            [
                # channel_1: normal bounds for both geos
                [[[0, 50], [0, 50]]],
                # channel_2: zero for geo A, normal for geo B
                [[[0, 0], [0, 50]]],
            ]
        ).squeeze(),
        dims=["channel", "geo", "bound"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
            "bound": ["lower", "upper"],
        },
    )

    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    # Create the budget optimizer with time factors
    optimizer = BudgetOptimizer(
        model=optimizable_model,
        num_periods=4,
        budget_distribution_over_period=budget_distribution_over_period,
        response_variable="total_media_contribution_original_scale",
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizer.allocate_budget(
        total_budget=50,
        budget_bounds=budget_bounds,
    )

    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.shape == (2, 2)  # 2 channels, 2 geos
    assert result.success

    # Check that channel_2 in geo A has zero budget
    assert optimal_budgets.sel(channel="channel_2", geo="A").item() == 0.0

    # Check total budget constraint
    assert np.abs(optimal_budgets.sum().item() - 50) < 1e-6


@compile_kwargs
def test_budget_distribution_over_period_wrong_dims_multidimensional(
    dummy_df, fitted_mmm, compile_kwargs
):
    """Test that time distribution factors with wrong dimensions raise error in multidimensional case."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
        compile_kwargs=compile_kwargs,
    )

    # Create time factors with missing geo dimension
    budget_distribution_over_period = xr.DataArray(
        [
            [0.25, 0.25],  # date 0
            [0.25, 0.25],  # date 1
            [0.25, 0.25],  # date 2
            [0.25, 0.25],
        ],  # date 3
        coords={
            "date": [0, 1, 2, 3],
            "channel": ["channel_1", "channel_2"],
        },
        dims=["date", "channel"],
    )

    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    with pytest.raises(
        ValueError, match="budget_distribution_over_period must have dims"
    ):
        BudgetOptimizer(
            model=optimizable_model,
            num_periods=4,
            budget_distribution_over_period=budget_distribution_over_period,
            response_variable="total_media_contribution_original_scale",
            compile_kwargs=compile_kwargs,
        )


def _merged_mmm_windows(tmp_path, fitted_mmm, prefixes):
    """Merge one optimization window per saved copy of ``fitted_mmm``."""
    mmms = []
    for prefix in prefixes:
        path = tmp_path / f"{prefix}.nc"
        fitted_mmm.save(str(path))
        mmms.append(MMM.load(str(path)))

    # Derive horizon from fixture's fit_data
    date_col = mmms[0].date_column
    last_date = pd.to_datetime(mmms[0].idata.fit_data[date_col].values).max()
    start_date = last_date + pd.Timedelta(days=7)
    end_date = start_date + pd.Timedelta(weeks=4)
    pymc_models = [mmm.create_optimization_model(start_date, end_date) for mmm in mmms]

    merged_model, merged_idata = merge_models_and_idata(
        models=pymc_models,
        idatas=[mmm.idata for mmm in mmms],
        prefixes=prefixes,
        merge_on="channel_data",
    )
    # All copies span the same dates, so the first layout describes the merge.
    layout = mmms[0].window_layout(pymc_models[0], start_date)
    return merged_model, merged_idata, layout


def test_merged_mmms_with_budget_optimizer_and_prefixed_variables(tmp_path, fitted_mmm):
    prefixes = ["model1", "model2", "model3"]
    merged_model, merged_idata, layout = _merged_mmm_windows(
        tmp_path, fitted_mmm, prefixes
    )

    posterior_vars = set(merged_idata.posterior.data_vars)
    for p in prefixes:
        assert f"{p}_total_media_contribution_original_scale" in posterior_vars
        assert f"{p}_channel_contribution" in posterior_vars

    for d in ("geo", "channel"):
        assert d in merged_idata.posterior.dims

    merged_idata["posterior/channel_contribution"] = merged_idata.posterior[
        "model1_channel_contribution"
    ].copy()

    response_var = "model1_total_media_contribution_original_scale"
    optimizer = BudgetOptimizer(
        model=merged_model,
        idata=merged_idata,
        num_periods=layout.decisions,
        carry_in_periods=layout.carry_in,
        adstock_periods=layout.carry_over,
        response_variable=response_var,
    )
    size = int(optimizer.budgets_to_optimize.sum().item())
    resp = optimizer.extract_response_distribution(response_var)
    eval_fun = function([optimizer._budgets_flat], resp)
    out = eval_fun(np.zeros(size, dtype=float))
    assert np.all(np.isfinite(np.asarray(out)))


def test_merged_mmms_prefixed_channel_contribution_defaults_to_full_mask(
    tmp_path, fitted_mmm
):
    merged_model, merged_idata, layout = _merged_mmm_windows(
        tmp_path, fitted_mmm, ["model1", "model2"]
    )

    assert "channel_contribution" not in merged_idata.posterior.data_vars

    optimizer = BudgetOptimizer(
        model=merged_model,
        idata=merged_idata,
        num_periods=layout.decisions,
        carry_in_periods=layout.carry_in,
        adstock_periods=layout.carry_over,
        response_variable="model1_total_media_contribution_original_scale",
    )

    mask = optimizer.budgets_to_optimize
    assert mask.dims == tuple(optimizer._budget_dims)
    for dim in optimizer._budget_dims:
        assert list(mask.coords[dim].values) == optimizer._budget_coords[dim]
    assert mask.dtype == bool
    np.testing.assert_array_equal(
        mask.values,
        np.ones_like(mask.values, dtype=bool),
    )


def test_build_merged_model_with_budget_optimizer_and_prefixed_variables(
    tmp_path, fitted_mmm
):
    # Clone the fitted fixture into three independent instances via save/load
    p1 = tmp_path / "mmm1.nc"
    p2 = tmp_path / "mmm2.nc"
    p3 = tmp_path / "mmm3.nc"
    fitted_mmm.save(str(p1))
    fitted_mmm.save(str(p2))
    fitted_mmm.save(str(p3))
    m1 = MMM.load(str(p1))
    m2 = MMM.load(str(p2))
    m3 = MMM.load(str(p3))

    # Derive horizon from fixture's fit_data
    date_col = m1.date_column
    last_date = pd.to_datetime(m1.idata.fit_data[date_col].values).max()
    start_date = last_date + pd.Timedelta(days=7)
    end_date = start_date + pd.Timedelta(weeks=4)
    w1 = BudgetOptimizerWrapper(model=m1, start_date=start_date, end_date=end_date)
    w2 = BudgetOptimizerWrapper(model=m2, start_date=start_date, end_date=end_date)
    w3 = BudgetOptimizerWrapper(model=m3, start_date=start_date, end_date=end_date)

    merged_wrapper = BuildMergedModel(
        models=[w1, w2, w3],
        prefixes=["model1", "model2", "model3"],
        merge_on="channel_data",
    )

    posterior_vars = set(merged_wrapper.idata.posterior.data_vars)
    for p in ("model1", "model2", "model3"):
        assert f"{p}_total_media_contribution_original_scale" in posterior_vars
        assert f"{p}_channel_contribution" in posterior_vars

    for d in ("geo", "channel"):
        assert d in merged_wrapper.idata.posterior.dims

    if "channel_contribution" not in merged_wrapper.idata.posterior:
        merged_wrapper.idata.posterior["channel_contribution"] = (
            merged_wrapper.idata.posterior["model1_channel_contribution"].copy()
        )

    response_var = "model1_total_media_contribution_original_scale"
    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    optimizer = BudgetOptimizer(
        num_periods=merged_wrapper.num_periods,
        model=merged_wrapper,
        response_variable=response_var,
    )
    size = int(optimizer.budgets_to_optimize.sum().item())
    resp = optimizer.extract_response_distribution(response_var)
    eval_fun = function([optimizer._budgets_flat], resp)
    out = eval_fun(np.zeros(size, dtype=float))
    assert np.all(np.isfinite(np.asarray(out)))


def test_budget_optimizer_prefixed_channel_contribution_defaults_to_full_mask(
    tmp_path, fitted_mmm
):
    p1 = tmp_path / "mmm1.nc"
    p2 = tmp_path / "mmm2.nc"
    fitted_mmm.save(str(p1))
    fitted_mmm.save(str(p2))

    m1 = MMM.load(str(p1))
    m2 = MMM.load(str(p2))

    date_col = m1.date_column
    last_date = pd.to_datetime(m1.idata.fit_data[date_col].values).max()
    start_date = last_date + pd.Timedelta(days=7)
    end_date = start_date + pd.Timedelta(weeks=4)

    w1 = BudgetOptimizerWrapper(model=m1, start_date=start_date, end_date=end_date)
    w2 = BudgetOptimizerWrapper(model=m2, start_date=start_date, end_date=end_date)

    merged_wrapper = BuildMergedModel(
        models=[w1, w2],
        prefixes=["model1", "model2"],
        merge_on="channel_data",
    )

    assert "channel_contribution" not in merged_wrapper.idata.posterior.data_vars

    optimizer = BudgetOptimizer(
        num_periods=merged_wrapper.num_periods,
        model=merged_wrapper,
        response_variable="model1_total_media_contribution_original_scale",
    )

    mask = optimizer.budgets_to_optimize
    assert mask.dims == tuple(optimizer._budget_dims)
    for dim in optimizer._budget_dims:
        assert list(mask.coords[dim].values) == optimizer._budget_coords[dim]
    assert mask.dtype == bool
    np.testing.assert_array_equal(
        mask.values,
        np.ones_like(mask.values, dtype=bool),
    )


def test_build_merged_model_raises_with_no_models():
    with pytest.raises(ValueError, match="Need at least 1 model"):
        BuildMergedModel(models=[], prefixes=None, merge_on="channel_data")


def test_build_merged_model_raises_when_prefixes_length_mismatch():
    dummy_model_1 = object()
    dummy_model_2 = object()
    with pytest.raises(
        ValueError, match=r"Number of prefixes \(1\) must match number of models \(2\)"
    ):
        BuildMergedModel(
            models=[dummy_model_1, dummy_model_2],
            prefixes=["a"],
            merge_on="channel_data",
        )


def test_single_model_idata_thinning_and_prefixes(fitted_mmm):
    # Use fitted fixture and wrap for a short horizon
    date_col = fitted_mmm.date_column
    start_date = pd.to_datetime(
        fitted_mmm.idata.fit_data[date_col].values
    ).max() + pd.Timedelta(weeks=1)
    end_date = start_date + pd.Timedelta(weeks=4)
    w = BudgetOptimizerWrapper(
        model=fitted_mmm, start_date=start_date, end_date=end_date
    )

    original_draws = fitted_mmm.idata.posterior.sizes["draw"]
    merged = BuildMergedModel(
        models=[w], prefixes=None, merge_on="channel_data", use_every_n_draw=2
    )

    assert merged.prefixes == ["model1"]
    thinned = merged.idata.posterior.sizes["draw"]
    expected = (original_draws + 2 - 1) // 2
    assert thinned == expected
    assert "model1_total_media_contribution_original_scale" in set(
        merged.idata.posterior.data_vars
    )


def test_merge_idata_assigns_missing_group(tmp_path, fitted_mmm):
    # Save the fitted model twice to create independent MMM instances
    p1 = tmp_path / "mmm_a.nc"
    p2 = tmp_path / "mmm_b.nc"
    fitted_mmm.save(str(p1))
    fitted_mmm.save(str(p2))

    m1 = MMM.load(str(p1))
    m2 = MMM.load(str(p2))

    # Ensure observed_data exists only in m2
    if "observed_data" in m1.idata:
        del m1.idata["observed_data"]

    if "observed_data" not in m2.idata:
        # Minimal observed_data group aligned to fit_data date coordinate
        date_col = m2.date_column
        dates_da = m2.idata.fit_data[date_col]
        obs = xr.Dataset(
            {"y": (date_col, np.zeros(dates_da.sizes[date_col], dtype=float))},
            coords={date_col: dates_da},
        )
        m2.idata["/observed_data"] = obs

    # Wrap and merge
    date_col = m1.date_column
    start_date = pd.to_datetime(
        m1.idata.fit_data[date_col].values
    ).max() + pd.Timedelta(weeks=1)
    end_date = start_date + pd.Timedelta(weeks=4)
    w1 = BudgetOptimizerWrapper(model=m1, start_date=start_date, end_date=end_date)
    w2 = BudgetOptimizerWrapper(model=m2, start_date=start_date, end_date=end_date)

    merged = BuildMergedModel(
        models=[w1, w2], prefixes=["a", "b"], merge_on="channel_data"
    )
    assert "observed_data" in merged.idata


def test_model_property_persistent_and_lazy_build(fitted_mmm):
    date_col = fitted_mmm.date_column
    start_date = pd.to_datetime(
        fitted_mmm.idata.fit_data[date_col].values
    ).max() + pd.Timedelta(weeks=1)
    end_date = start_date + pd.Timedelta(weeks=4)
    w = BudgetOptimizerWrapper(
        model=fitted_mmm, start_date=start_date, end_date=end_date
    )
    merged = BuildMergedModel(models=[w], prefixes=None, merge_on="channel_data")

    # Lazy build via known num_periods
    m_lazy = merged.model
    assert merged._persistent_merged_model is not None
    assert m_lazy is merged._persistent_merged_model

    # Reuse persistent model if requesting the same horizon
    m1 = merged._set_predictors_for_optimization(merged.num_periods)  # type: ignore[arg-type]
    m2 = merged._set_predictors_for_optimization(merged.num_periods)  # type: ignore[arg-type]
    assert m1 is m2 is merged._persistent_merged_model


def test_model_property_single_model_training_fallback():
    # Minimal wrapper exposing only .model and .idata; no num_periods
    class SimpleWrapper:
        def __init__(self):
            with pm.Model() as m:
                pm.Normal("beta", 0.0, 1.0)
            self.model = m
            self.idata = az.from_dict({"posterior": {"beta": np.random.randn(1, 10)}})

    w = SimpleWrapper()
    merged = BuildMergedModel(models=[w], prefixes=None, merge_on=None)

    # With no persistent model and no num_periods, falls back to training model
    assert merged.model is w.model


@compile_kwargs
def test_time_distribution_channel_specific_pattern(
    dummy_df, fitted_mmm, compile_kwargs
):
    """Test channel-specific time distribution patterns."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
        compile_kwargs=compile_kwargs,
    )

    # Different patterns for each channel-geo combination
    budget_distribution_over_period = xr.DataArray(
        np.array(
            [
                # date 0
                [
                    [1.0, 0.0],  # geo A: channel_1 all front, channel_2 all back
                    [0.6, 0.0],
                ],  # geo B: channel_1 mostly front, channel_2 mostly back
                # date 1
                [
                    [0.0, 0.0],  # geo A
                    [0.3, 0.1],
                ],  # geo B
                # date 2
                [
                    [0.0, 0.0],  # geo A
                    [0.1, 0.3],
                ],  # geo B
                # date 3
                [
                    [0.0, 1.0],  # geo A
                    [0.0, 0.6],
                ],  # geo B
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    # Set specific budget bounds
    budget_bounds = xr.DataArray(
        np.array(
            [
                # channel_1: higher bounds
                [[[0, 80], [0, 80]]],
                # channel_2: lower bounds
                [[[0, 20], [0, 20]]],
            ]
        ).squeeze(),
        dims=["channel", "geo", "bound"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
            "bound": ["lower", "upper"],
        },
    )

    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    optimizer = BudgetOptimizer(
        model=optimizable_model,
        num_periods=4,
        budget_distribution_over_period=budget_distribution_over_period,
        response_variable="total_media_contribution_original_scale",
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizer.allocate_budget(
        total_budget=80,
        budget_bounds=budget_bounds,
    )

    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.shape == (2, 2)
    assert result.success

    # Check bounds are respected
    assert (optimal_budgets.sel(channel="channel_1") <= 80).all()
    assert (optimal_budgets.sel(channel="channel_2") <= 20).all()

    # Check total budget
    assert np.abs(optimal_budgets.sum().item() - 80) < 1e-6


@compile_kwargs
def test_time_distribution_validation_multidim(dummy_df, fitted_mmm, compile_kwargs):
    """Test validation of time distribution factors in multidimensional case."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
        compile_kwargs=compile_kwargs,
    )

    # Test 1: Factors don't sum to 1
    bad_factors = xr.DataArray(
        np.array(
            [
                # date 0
                [
                    [0.5, 0.25],  # geo A: channel_1 bad, channel_2 ok
                    [0.25, 0.5],
                ],  # geo B: channel_1 ok, channel_2 bad
                # date 1
                [[0.5, 0.25], [0.25, 0.5]],
                # date 2
                [[0.5, 0.25], [0.25, 0.5]],
                # date 3
                [[0.5, 0.25], [0.25, 0.5]],
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    with pytest.raises(
        ValueError, match="budget_distribution_over_period must sum to 1"
    ):
        BudgetOptimizer(
            model=optimizable_model,
            num_periods=4,
            budget_distribution_over_period=bad_factors,
            response_variable="total_media_contribution_original_scale",
            compile_kwargs=compile_kwargs,
        )

    # Test 2: Wrong number of periods
    wrong_periods_factors = xr.DataArray(
        np.array(
            [
                # only 2 dates
                [[0.5, 0.5], [0.5, 0.5]],
                [[0.5, 0.5], [0.5, 0.5]],
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    with pytest.raises(
        ValueError,
        match=r"budget_distribution_over_period .date. dimension must have length 4",
    ):
        BudgetOptimizer(
            model=optimizable_model,
            num_periods=4,
            budget_distribution_over_period=wrong_periods_factors,
            response_variable="total_media_contribution_original_scale",
            compile_kwargs=compile_kwargs,
        )


@compile_kwargs
def test_time_distribution_total_spend_preserved(dummy_df, fitted_mmm, compile_kwargs):
    """Test that total spend is the same with and without time distribution patterns."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])

    # Set up common parameters
    num_periods = 4
    total_budget = 100

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=num_periods),
        compile_kwargs=compile_kwargs,
    )

    # Run optimization WITHOUT time distribution pattern
    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    optimizer_no_pattern = BudgetOptimizer(
        model=optimizable_model,
        num_periods=num_periods,
        budget_distribution_over_period=None,  # No pattern
        response_variable="total_media_contribution_original_scale",
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets_no_pattern, result_no_pattern = (
        optimizer_no_pattern.allocate_budget(
            total_budget=total_budget,
        )
    )

    # Run optimization WITH time distribution pattern
    # Create a flighting pattern (e.g., 60% first period, 30% second, 10% third, 0% fourth)
    budget_distribution_over_period = xr.DataArray(
        np.array(
            [
                # date 0
                [[0.6, 0.6], [0.6, 0.6]],  # All channels/geos: 60%
                # date 1
                [[0.3, 0.3], [0.3, 0.3]],  # All channels/geos: 30%
                # date 2
                [[0.1, 0.1], [0.1, 0.1]],  # All channels/geos: 10%
                # date 3
                [[0.0, 0.0], [0.0, 0.0]],  # All channels/geos: 0%
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    optimizer_with_pattern = BudgetOptimizer(
        model=optimizable_model,
        num_periods=num_periods,
        budget_distribution_over_period=budget_distribution_over_period,
        response_variable="total_media_contribution_original_scale",
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets_with_pattern, result_with_pattern = (
        optimizer_with_pattern.allocate_budget(
            total_budget=total_budget,
        )
    )

    # Both optimizations should succeed
    assert result_no_pattern.success
    assert result_with_pattern.success

    # Sample response distributions for both allocations
    response_no_pattern = optimizable_model.sample_response_distribution(
        allocation_strategy=optimal_budgets_no_pattern,
        include_carryover=False,  # Don't zero out dates for budget comparison
    )

    response_with_pattern = optimizable_model.sample_response_distribution(
        allocation_strategy=optimal_budgets_with_pattern,
        budget_distribution_over_period=budget_distribution_over_period,
        include_carryover=False,  # Don't zero out dates for budget comparison
    )

    # Print the flat pattern on response distributions
    print("\nResponse without pattern:")
    for channel in fitted_mmm.channel_columns:
        print(f"{channel} distribution by date:")
        print(response_no_pattern[channel].values)

    print("\nResponse with pattern:")
    for channel in fitted_mmm.channel_columns:
        print(f"{channel} distribution by date:")
        print(response_with_pattern[channel].values)

    # Extract channel spend from both response distributions
    # Access channel columns directly from the sampled allocation
    channel_columns = fitted_mmm.channel_columns

    # Calculate total spend for each pattern
    total_spend_no_pattern = 0
    total_spend_with_pattern = 0

    for channel in channel_columns:
        # Sum across all dimensions (date, geo)
        total_spend_no_pattern += response_no_pattern[channel].sum().item()
        total_spend_with_pattern += response_with_pattern[channel].sum().item()

    # Check that total spend is the same (within tolerance)
    # The tolerance accounts for numerical precision differences
    assert np.abs(total_spend_no_pattern - total_spend_with_pattern) < 0.1, (
        f"Total spend differs between patterns: "
        f"no pattern={total_spend_no_pattern}, "
        f"with pattern={total_spend_with_pattern}"
    )

    # Also verify that the optimal budgets sum to the total budget
    assert np.abs(optimal_budgets_no_pattern.sum().item() - total_budget) < 1e-6
    assert np.abs(optimal_budgets_with_pattern.sum().item() - total_budget) < 1e-6


@compile_kwargs
def test_time_distribution_with_carryover_total_spend_preserved(
    dummy_df, fitted_mmm, compile_kwargs
):
    """Test that total spend is preserved when using both carryover and time distribution patterns."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])

    # Set up common parameters
    num_periods = 4
    total_budget = 100

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=num_periods),
        compile_kwargs=compile_kwargs,
    )

    # Create a flighting pattern (e.g., 60% first period, 30% second, 10% third, 0% fourth)
    budget_distribution_over_period = xr.DataArray(
        np.array(
            [
                # date 0
                [[0.6, 0.6], [0.6, 0.6]],  # All channels/geos: 60%
                # date 1
                [[0.3, 0.3], [0.3, 0.3]],  # All channels/geos: 30%
                # date 2
                [[0.1, 0.1], [0.1, 0.1]],  # All channels/geos: 10%
                # date 3
                [[0.0, 0.0], [0.0, 0.0]],  # All channels/geos: 0%
            ]
        ),
        dims=["date", "geo", "channel"],
        coords={
            "date": [0, 1, 2, 3],
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    # Create an optimal budget allocation
    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

    optimizer = BudgetOptimizer(
        model=optimizable_model,
        num_periods=num_periods,
        budget_distribution_over_period=budget_distribution_over_period,
        response_variable="total_media_contribution_original_scale",
        compile_kwargs=compile_kwargs,
    )

    optimal_budgets, result = optimizer.allocate_budget(
        total_budget=total_budget,
    )

    assert result.success

    # Test without carryover
    response_no_carryover = optimizable_model.sample_response_distribution(
        allocation_strategy=optimal_budgets,
        budget_distribution_over_period=budget_distribution_over_period,
        include_carryover=False,
    )

    # Test WITH carryover
    response_with_carryover = optimizable_model.sample_response_distribution(
        allocation_strategy=optimal_budgets,
        budget_distribution_over_period=budget_distribution_over_period,
        include_carryover=True,
    )

    # Extract channel spend
    channel_1_allocation = optimal_budgets.sel(channel="channel_1").sum().item()
    channel_1_spend_no_carryover = response_no_carryover["channel_1"].sum().item()
    channel_1_spend_with_carryover = response_with_carryover["channel_1"].sum().item()

    # Both scenarios should preserve total spend = allocation * num_periods
    assert (
        np.abs(channel_1_allocation * num_periods - channel_1_spend_no_carryover) < 0.1
    ), "Without carryover: spend should be allocation * num_periods"

    assert (
        np.abs(channel_1_allocation * num_periods - channel_1_spend_with_carryover)
        < 0.1
    ), "With carryover: spend should still be allocation * num_periods"


@compile_kwargs
def test_budget_distribution_carryover_interaction_issue(
    dummy_df, fitted_mmm, compile_kwargs
):
    """Test that budget distribution and carryover interaction preserves total spend correctly."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])

    # Set up a simple scenario
    num_periods = 4

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=num_periods),
        compile_kwargs=compile_kwargs,
    )

    # Create a simple allocation strategy - allocate 10 per channel per geo
    # Total allocation = 10 * 2 channels * 2 geos = 40
    allocation_strategy = xr.DataArray(
        np.full((2, 2), 10.0),
        dims=["channel", "geo"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
        },
    )

    # Create a simple uniform budget distribution
    budget_distribution = xr.DataArray(
        np.full((num_periods, 2, 2), 1.0 / num_periods),
        dims=["date", "geo", "channel"],
        coords={
            "date": list(range(num_periods)),
            "geo": ["A", "B"],
            "channel": ["channel_1", "channel_2"],
        },
    )

    # Test without carryover
    response_no_carryover = optimizable_model.sample_response_distribution(
        allocation_strategy=allocation_strategy,
        budget_distribution_over_period=budget_distribution,
        include_carryover=False,
        noise_level=0.0,  # No noise to see exact values
    )

    # Test with carryover
    response_with_carryover = optimizable_model.sample_response_distribution(
        allocation_strategy=allocation_strategy,
        budget_distribution_over_period=budget_distribution,
        include_carryover=True,
        noise_level=0.0,  # No noise to see exact values
    )

    # Extract channel 1 spend
    channel_1_allocation = (
        allocation_strategy.sel(channel="channel_1").sum().item()
    )  # Should be 20
    channel_1_spend_no_carryover = response_no_carryover["channel_1"].sum().item()
    channel_1_spend_with_carryover = response_with_carryover["channel_1"].sum().item()

    # The key invariant: total spend should always equal allocation * num_periods
    # regardless of whether carryover is included or not
    assert (
        np.abs(channel_1_spend_no_carryover - channel_1_allocation * num_periods) < 0.1
    ), "Without carryover: total spend should equal allocation * num_periods"

    assert (
        np.abs(channel_1_spend_with_carryover - channel_1_allocation * num_periods)
        < 0.1
    ), "With carryover: total spend should still equal allocation * num_periods"


@compile_kwargs
def test_sample_response_distribution_includes_total_allocation(
    dummy_df, fitted_mmm, compile_kwargs
):
    """total_allocation == allocation * num_periods, regardless of include_carryover."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])

    num_periods = 4
    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=num_periods),
        compile_kwargs=compile_kwargs,
    )

    allocation_strategy = xr.DataArray(
        np.full((2, 2), 10.0),
        dims=["channel", "geo"],
        coords={
            "channel": ["channel_1", "channel_2"],
            "geo": ["A", "B"],
        },
    )

    for include_carryover in [False, True]:
        result = optimizable_model.sample_response_distribution(
            allocation_strategy=allocation_strategy,
            include_carryover=include_carryover,
        )
        assert "total_allocation" in result, (
            f"total_allocation missing from output with include_carryover={include_carryover}"
        )
        expected = allocation_strategy * optimizable_model.num_periods
        xr.testing.assert_allclose(result["total_allocation"], expected)
        assert result.attrs.get("pymc_marketing_version") == __version__


def test_evaluate_response_distribution_feeds_budget_plots_and_summary(
    dummy_df, fitted_mmm
):
    """The data_export guide's recipe feeds BudgetPlots and BudgetSummaryFactory (issue #3004).

    The samples hold only the contribution the plan causes.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])

    start_date = X_dummy["date_week"].max() + pd.Timedelta(weeks=1)
    optimizer = fitted_mmm.budget_optimizer(
        start_date=start_date,
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
    )
    result = optimizer.allocate_budget(total_budget=100)
    name = "channel_contribution_original_scale"

    def recipe(plan):
        # Same steps as the "Budget allocation samples" section of data_export.md.
        response = optimizer.evaluate_response_distribution(plan, name)
        baseline = optimizer.evaluate_response_distribution(plan * 0, name)
        increment = (response - baseline).sel(date=slice(start_date, None))
        return increment.to_dataset(name=name).assign(
            allocation=plan, total_allocation=plan * optimizer.num_periods
        )

    samples = recipe(result.budgets)
    assert samples.date.min() >= np.datetime64(start_date)

    # Historical spend before the window must not count toward the plan: the
    # contribution vanishes with the plan.
    tiny = recipe(result.budgets * 1e-6)[name].sum("date")
    full = samples[name].sum("date")
    assert float(abs(tiny).max()) < 1e-3 * float(abs(full).max())

    expected = (
        (full / samples["total_allocation"]).mean("sample").to_series().rename("roas")
    )
    roas = BudgetSummaryFactory.allocation_roas(samples=samples)
    merged = roas.merge(expected.reset_index(), on=list(expected.index.names))
    np.testing.assert_allclose(merged["mean"], merged["roas"], rtol=1e-6)

    for summary in (
        BudgetSummaryFactory.allocation_roas(samples=samples),
        BudgetSummaryFactory.contribution_over_time(samples=samples),
    ):
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) > 0
        assert set(summary["channel"]) == {"channel_1", "channel_2"}

    BudgetPlots().allocation_roas(samples=samples)
    BudgetPlots().contribution_over_time(samples=samples)
    plt.close("all")


@compile_kwargs
@pytest.mark.parametrize(
    "callback",
    [
        False,  # Default no callback
        True,  # With callback
    ],
    ids=[
        "no_callback",
        "with_callback",
    ],
)
def test_multidimensional_optimize_budget_callback_parametrized(
    dummy_df, fitted_mmm, callback, compile_kwargs
):
    """Test callback functionality through BudgetOptimizerWrapper.optimize_budget interface."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        compile_kwargs=compile_kwargs,
    )

    # Test the BudgetOptimizerWrapper interface
    result = optimizable_model.optimize_budget(
        budget=100,
        callback=callback,
    )

    # The result always unpacks to two elements; callback_info holds the iterations
    optimal_budgets, opt_result = result

    if callback:
        callback_info = result.callback_info

        # Validate callback info
        assert isinstance(callback_info, list)
        assert len(callback_info) > 0

        # Each iteration should have required keys
        for iter_info in callback_info:
            assert "x" in iter_info
            assert "fun" in iter_info
            assert "jac" in iter_info

        # Check that objective values are finite
        objectives = [iter_info["fun"] for iter_info in callback_info]
        assert all(np.isfinite(obj) for obj in objectives)

    else:
        assert result.callback_info is None

    # Common validations
    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.dims == (
        "geo",
        "channel",
    )  # Multidimensional has geo dimension
    assert len(optimal_budgets.coords["channel"]) == len(fitted_mmm.channel_columns)

    # Budget should sum to total (within tolerance)
    assert np.abs(optimal_budgets.sum().item() - 100) < 1e-6

    # Check optimization result
    assert hasattr(opt_result, "success")
    assert hasattr(opt_result, "x")
    assert hasattr(opt_result, "fun")


def test_pre_price_response_positional_call_still_binds_callback(dummy_df, fitted_mmm):
    """The nine-argument positional form that predates price_response binds its
    last argument to callback; price_response is keyword-only."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    wrapper = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
    )

    result = wrapper.optimize_budget(
        100.0, None, None, average_response, (), None, None, None, True
    )

    assert isinstance(result.callback_info, list)
    assert len(result.callback_info) > 0
    assert result.implied_delivery is None


def test_float_channel_data_optimized(simple_fitted_mmm):
    """Budget optimizer should produce identical allocations regardless of channel_data dtype."""
    total_budget = 5000.0

    wrapper = BudgetOptimizerWrapper(
        model=simple_fitted_mmm, start_date="2025-01-06", end_date="2025-02-03"
    )
    optimizer = BudgetOptimizer(
        model=wrapper,
        num_periods=wrapper.num_periods,
        response_variable="total_media_contribution_original_scale",
    )
    budget_bounds = {
        ch: (0.0, total_budget) for ch in simple_fitted_mmm.channel_columns
    }
    optimal_budgets, _result = optimizer.allocate_budget(
        total_budget=total_budget,
        budget_bounds=budget_bounds,
    )

    float_alloc = optimal_budgets.values
    equal_share = total_budget / len(float_alloc)

    # Precondition: the float model (which has working gradients) must
    # actually deviate from the equal split, otherwise the comparison is
    # vacuous.
    assert not np.allclose(float_alloc, equal_share, atol=0.01), (
        f"Float model stayed at equal split {float_alloc} — "
        f"test is inconclusive because there is no asymmetry to detect."
    )


def test_dataarray_bounds_respect_channel_ordering(fitted_mmm_shuffled):
    """Regression test for #2323: DataArray bounds must reindex to match
    internal coordinate ordering regardless of user-provided channel order."""
    mmm = fitted_mmm_shuffled
    channels = list(mmm.channel_columns)
    geos = ["G1", "G2"]

    assert sorted(channels) != channels

    wrapper = BudgetOptimizerWrapper(
        model=mmm, start_date="2023-04-01", end_date="2023-06-01"
    )

    total = 100.0
    n_ch = len(channels)
    bounds_dict = {ch: (0.0, total * (i + 1) / n_ch) for i, ch in enumerate(channels)}

    bounds_da = xr.DataArray(
        [[list(bounds_dict[ch]) for ch in channels] for _ in geos],
        dims=["geo", "channel", "bound"],
        coords={"geo": geos, "channel": channels, "bound": ["lower", "upper"]},
    )

    optimal_budgets, _result = wrapper.optimize_budget(
        budget=total, budget_bounds=bounds_da
    )

    for ch in channels:
        vals = optimal_budgets.sel(channel=ch).values
        lo, hi = bounds_dict[ch]
        assert np.all(vals >= lo - 1e-6) and np.all(vals <= hi + 1e-6), (
            f"{ch} allocation {vals} outside bounds [{lo}, {hi}]"
        )


def test_dict_bounds_respect_channel_ordering(fitted_mmm_shuffled_1d):
    """Regression test for #2323: dict bounds must apply to correct channels
    regardless of alphabetical ordering (single-dim budget)."""
    mmm = fitted_mmm_shuffled_1d
    channels = list(mmm.channel_columns)

    assert sorted(channels) != channels

    wrapper = BudgetOptimizerWrapper(
        model=mmm, start_date="2023-04-01", end_date="2023-06-01"
    )

    total = 100.0
    n_ch = len(channels)
    bounds = {ch: (0.0, total * (i + 1) / n_ch) for i, ch in enumerate(channels)}

    optimal_budgets, _result = wrapper.optimize_budget(
        budget=total, budget_bounds=bounds
    )

    for ch in channels:
        val = optimal_budgets.sel(channel=ch).item()
        lo, hi = bounds[ch]
        assert lo - 1e-6 <= val <= hi + 1e-6, (
            f"{ch}={val:.4f} outside bounds [{lo}, {hi}]"
        )


@pytest.fixture(scope="module")
def fitted_mmm_asymmetric(mock_pymc_sample):
    """MMM with 3 geos and 2 channels to expose dimension ordering bugs."""
    n = 15
    df = pd.DataFrame(
        {
            "date_week": pd.date_range("2023-01-01", periods=n, freq="W"),
            "channel_1": np.linspace(0, 1, num=n),
            "channel_2": np.linspace(0, 1, num=n),
            "geo": ["G1", "G2", "G3"] * (n // 3),
        }
    )
    y = pd.Series(np.ones(n), name="y")

    mmm = MMM(
        date_column="date_week",
        channel_columns=["channel_1", "channel_2"],
        dims=("geo",),
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        target_column="y",
    )
    mmm.build_model(X=df, y=y)
    mmm.fit(X=df, y=y, chains=2, tune=50, draws=50, progressbar=False)
    mmm.sample_posterior_predictive(
        X=df, extend_idata=True, combined=True, progressbar=False
    )
    return mmm


def test_optimize_budget_asymmetric_dims_no_mask(fitted_mmm_asymmetric):
    """Regression test for #2448: n_geos != n_channels must not cause IndexError."""
    mmm = fitted_mmm_asymmetric
    wrapper = BudgetOptimizerWrapper(
        model=mmm, start_date="2023-05-01", end_date="2023-07-01"
    )
    optimal_budgets, _result = wrapper.optimize_budget(budget=1)
    assert isinstance(optimal_budgets, xr.DataArray)
    assert set(optimal_budgets.dims) == {"geo", "channel"}
    assert optimal_budgets.sizes["geo"] == 3
    assert optimal_budgets.sizes["channel"] == 2


def test_optimize_budget_asymmetric_dims_with_mask(fitted_mmm_asymmetric):
    """Regression test for #2448: user-supplied mask with swapped dim order."""
    mmm = fitted_mmm_asymmetric
    wrapper = BudgetOptimizerWrapper(
        model=mmm, start_date="2023-05-01", end_date="2023-07-01"
    )
    budgets_to_optimize = xr.DataArray(
        np.array([[True, True, True], [True, False, True]]),
        dims=["channel", "geo"],
        coords={"channel": ["channel_1", "channel_2"], "geo": ["G1", "G2", "G3"]},
    )
    optimal_budgets, _result = wrapper.optimize_budget(
        budget=1, budgets_to_optimize=budgets_to_optimize
    )
    assert isinstance(optimal_budgets, xr.DataArray)
    assert set(optimal_budgets.dims) == {"geo", "channel"}
    assert optimal_budgets.sizes["geo"] == 3
    assert optimal_budgets.sizes["channel"] == 2


def test_budget_optimizer_plot_legacy_returns_mmm_plot_suite(fitted_mmm, dummy_df):
    """In legacy mode, BudgetOptimizerWrapper.plot returns the legacy MMMPlotSuite."""
    from pymc_marketing.mmm.plot import MMMPlotSuite

    _df_kwargs, X_dummy, _y_dummy = dummy_df
    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
    )
    optimizable_model.model_class.plot_suite = "legacy"
    optimizable_model.model_class._plot_suite_warned = False
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = optimizable_model.plot
    assert isinstance(result, MMMPlotSuite)


def test_budget_optimizer_plot_new_returns_budget_plots(fitted_mmm, dummy_df):
    """In new mode, BudgetOptimizerWrapper.plot returns BudgetPlots."""
    from pymc_marketing.mmm.plotting.budget import BudgetPlots

    _df_kwargs, X_dummy, _y_dummy = dummy_df
    optimizable_model = BudgetOptimizerWrapper(
        model=fitted_mmm,
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
    )
    optimizable_model.model_class.plot_suite = "new"
    result = optimizable_model.plot
    assert isinstance(result, BudgetPlots)


def test_create_optimization_model_returns_valid_model(fitted_mmm, dummy_df):
    """New API: create_optimization_model returns a usable PyMC model."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    start = X_dummy["date_week"].max() + pd.Timedelta(weeks=1)
    end = start + pd.Timedelta(weeks=4)
    pymc_model = fitted_mmm.create_optimization_model(start, end)
    assert isinstance(pymc_model, pm.Model)
    assert "channel_data" in pymc_model.named_vars_to_dims


def test_budget_optimizer_new_api(dummy_df, fitted_mmm):
    """New API: mmm.budget_optimizer() returns a working BudgetOptimizer."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    start = X_dummy["date_week"].max() + pd.Timedelta(weeks=1)
    end = start + pd.Timedelta(weeks=4)
    optimizer = fitted_mmm.budget_optimizer(start_date=start, end_date=end)
    assert isinstance(optimizer, BudgetOptimizer)
    _, result = optimizer.allocate_budget(total_budget=100)
    assert result.success


def _shared_spend_optimizer(mmm, last_date, idata, decision_dim="channel", **kwargs):
    """Optimize one ``(date, decision_dim)`` spend broadcast over every geo (#3213).

    The pattern of the Pareto optimization notebook: the decision variable is a
    shared container with fewer dims than the model's own ``channel_data``,
    which is replaced by its broadcast.  A *decision_dim* other than
    ``"channel"`` labels the same channels under another dim name.
    """
    num_periods = 4
    opt_model = mmm.create_optimization_model(
        start_date=last_date + pd.Timedelta(weeks=1),
        end_date=last_date + pd.Timedelta(weeks=num_periods),
    )
    channels = list(opt_model.coords["channel"])
    if decision_dim != "channel":
        opt_model.add_coord(decision_dim, channels)
    with opt_model:
        shared = pmd.Data(
            "shared_channel_data",
            np.zeros((len(opt_model.coords["date"]), len(channels))),
            dims=("date", decision_dim),
        )
        broadcast = (
            shared.rename({decision_dim: "channel"})
            .expand_dims(geo=len(opt_model.coords["geo"]))
            .transpose("date", "geo", "channel")
        )
    lags = mmm.effective_carryover_lags()
    return BudgetOptimizer(
        model=pm.do(opt_model, {"channel_data": broadcast}),
        idata=idata,
        num_periods=num_periods,
        carry_in_periods=lags,
        adstock_periods=lags,
        channel_data_var="shared_channel_data",
        **kwargs,
    )


def _with_dark_cells(mmm, informed):
    """``mmm``'s posterior with ``channel_contribution`` zeroed where *informed* is 0.

    *informed* is indexed ``(geo, channel)``; a zeroed cell is one the posterior
    has no information about, as if it never had spend.
    """
    posterior = mmm.idata["posterior"].to_dataset()
    factor = xr.DataArray(
        informed,
        dims=("geo", "channel"),
        coords={"geo": posterior["geo"].values, "channel": posterior["channel"].values},
    )
    contribution = posterior["channel_contribution"] * factor
    return xr.DataTree.from_dict(
        {"/posterior": posterior.assign(channel_contribution=contribution)}
    )


DARK_B_CHANNEL_2 = "cells [('B', 'channel_2')] (dims ['geo', 'channel'])"
"""How the uninformed-reach warning names the one dark cell of ``[[1, 1], [1, 0]]``."""


def _uninformed_reach_warnings(build):
    """Run *build*, returning its result and the uninformed-reach warnings it raised.

    Each is blamed on the line in this file that built or rebound the optimizer,
    past the ``pymc_marketing`` and pydantic frames in between.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = build()
    reach = [
        w for w in caught if "have no information in the posterior" in str(w.message)
    ]
    assert [w.filename for w in reach] == [__file__] * len(reach)
    return result, [str(w.message) for w in reach]


@pytest.mark.parametrize(
    "informed, expected, uninformed_reach",
    [
        pytest.param([[1, 1], [1, 1]], [True, True], None, id="every-cell-informed"),
        pytest.param(
            [[1, 1], [1, 0]], [True, True], DARK_B_CHANNEL_2, id="dark-in-one-geo"
        ),
        pytest.param([[1, 0], [1, 0]], [True, False], None, id="dark-in-every-geo"),
    ],
)
def test_a_shared_spend_container_gets_an_auto_mask_over_its_own_dims(
    dummy_df, fitted_mmm, informed, expected, uninformed_reach
):
    """Without ``budgets_to_optimize`` the mask is the posterior's, over the decision dims.

    The contribution is ``(geo, channel)`` and the decision ``(channel,)``, which
    used to fail on a transpose (#3213).  A shared channel feeds every geo, so it
    is informed when any geo is, with a warning naming the geo it reaches
    without information; only a channel dark everywhere is left out of the
    decision vector, at zero.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    optimizer, reach = _uninformed_reach_warnings(
        lambda: _shared_spend_optimizer(
            fitted_mmm,
            X_dummy["date_week"].max(),
            _with_dark_cells(fitted_mmm, informed),
        )
    )

    assert optimizer.budgets_to_optimize.dims == ("channel",)
    assert optimizer.budgets_to_optimize.values.tolist() == expected
    if uninformed_reach is None:
        assert reach == []
    else:
        assert len(reach) == 1
        assert uninformed_reach in reach[0]

    allocation, result = optimizer.allocate_budget(total_budget=100.0)
    assert result.success
    assert allocation.dims == ("channel",)
    np.testing.assert_allclose(float(allocation.sum()), 100.0)
    assert (allocation.values[~np.array(expected)] == 0).all()


def test_a_shared_spend_container_accepts_a_mask_its_posterior_informs(
    dummy_df, fitted_mmm
):
    """A user mask is checked against the same projection the auto mask uses.

    A shared channel dark in one geo is still informed by the other, so asking
    to optimize it is accepted, with the same warning; leaving it out raises no
    warning, and a channel dark in every geo is still refused.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    channels = list(fitted_mmm.channel_columns)

    def build(informed, selected):
        mask = xr.DataArray(selected, dims="channel", coords={"channel": channels})
        return _uninformed_reach_warnings(
            lambda: _shared_spend_optimizer(
                fitted_mmm,
                X_dummy["date_week"].max(),
                _with_dark_cells(fitted_mmm, informed),
                budgets_to_optimize=mask,
            )
        )

    optimizer, reach = build([[1, 1], [1, 0]], [True, True])
    assert optimizer.budgets_to_optimize.values.tolist() == [True, True]
    assert len(reach) == 1
    assert DARK_B_CHANNEL_2 in reach[0]

    _, reach = build([[1, 1], [1, 0]], [True, False])
    assert reach == []

    with pytest.raises(ValueError, match="no information"):
        build([[1, 0], [1, 0]], [True, True])


def test_a_rebind_checks_a_shared_spend_mask_like_construction(dummy_df, fitted_mmm):
    """``set_posterior`` holds a user mask to the same projection.

    New draws where the shared channel is dark in one geo are bound, with the
    warning; draws where it is dark in every geo are refused.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    mask = xr.DataArray(
        [True, True],
        dims="channel",
        coords={"channel": list(fitted_mmm.channel_columns)},
    )
    optimizer = _shared_spend_optimizer(
        fitted_mmm,
        X_dummy["date_week"].max(),
        fitted_mmm.idata,
        budgets_to_optimize=mask,
    )
    dark_in_one_geo = _with_dark_cells(fitted_mmm, [[1, 1], [1, 0]])

    _, reach = _uninformed_reach_warnings(
        lambda: optimizer.set_posterior(dark_in_one_geo)
    )

    assert optimizer.idata is dark_in_one_geo
    assert len(reach) == 1
    assert DARK_B_CHANNEL_2 in reach[0]
    with pytest.raises(ValueError, match="no information"):
        optimizer.set_posterior(_with_dark_cells(fitted_mmm, [[1, 0], [1, 0]]))


def test_a_decision_variable_on_other_dims_needs_an_explicit_mask(dummy_df, fitted_mmm):
    """No broadcast relates a ``(media,)`` decision to a ``(geo, channel)`` contribution.

    The auto mask is refused with an error naming the fix, rather than a
    transpose failure, and an explicit mask is still checked against every
    contribution cell, as it was before the projection existed.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    last_date = X_dummy["date_week"].max()

    with pytest.raises(ValueError, match=r"Pass budgets_to_optimize over \['media'\]"):
        _shared_spend_optimizer(
            fitted_mmm, last_date, fitted_mmm.idata, decision_dim="media"
        )

    mask = xr.DataArray(
        [True, True], dims="media", coords={"media": list(fitted_mmm.channel_columns)}
    )
    with pytest.raises(ValueError, match="no information"):
        _shared_spend_optimizer(
            fitted_mmm,
            last_date,
            _with_dark_cells(fitted_mmm, [[1, 0], [1, 0]]),
            decision_dim="media",
            budgets_to_optimize=mask,
        )


def test_wrapper_optimize_budget_forwards_price_response(dummy_df, fitted_mmm):
    """The issue's suggested API is wrapper.optimize_budget(..., price_response=...), and
    a curved, attested response with a (geo, channel) reference goes through the panel
    wrapper: every spent cell's next unit costs more than its average unit."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    fitted_mmm.add_original_scale_contribution_variable(["channel_contribution"])
    with pytest.warns(DeprecationWarning):
        wrapper = BudgetOptimizerWrapper(
            model=fitted_mmm,
            start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
            end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
        )
    result = wrapper.optimize_budget(
        budget=10.0, price_response=PowerPriceResponse(elasticity=0.0)
    )
    assert result.implied_price is not None

    reference = xr.DataArray(
        np.full((2, 2), 5.0),
        dims=("geo", "channel"),
        coords={"geo": ["A", "B"], "channel": ["channel_1", "channel_2"]},
    )
    priced = wrapper.optimize_budget(
        budget=10.0,
        price_response=PowerPriceResponse(
            elasticity=0.3, reference_spend=reference, assume_delivery_units=True
        ),
    )
    spent = priced.implied_price.notnull()
    assert bool(spent.any())
    assert bool(
        (priced.implied_marginal_price > priced.implied_price).where(spent, True).all()
    )


class _MediatedEffect(MuEffect):
    """Extra response reaching the target through a mediator, favouring one channel.

    Reads ``channel_data_scaled``, so it is downstream of ``channel_data`` and
    ``pm.do`` on the budgets moves it. But it lands in ``mu``, *not* in
    ``channel_contribution`` -- which is precisely what the media-only
    objective cannot see.
    """

    prefix: str = "mediated"

    def to_dict(self) -> dict:
        """Serialize the effect."""
        return {"prefix": self.prefix}

    def create_data(self, mmm) -> None:
        """No data of its own."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own."""

    def create_effect(self, mmm):
        """Concave mediated response, weighted onto channel_1 only."""
        spend = mmm.channel_data_scaled
        # Michaelis-Menten rather than sqrt: concave, but with a finite
        # derivative at zero spend, so the solver is well behaved at a bound.
        saturated = spend / (1.0 + spend)
        weights = as_xtensor(np.array([4.0, 0.0]), dims=["channel"])
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            (saturated * weights).sum(dim="channel"),
        )


@pytest.fixture(scope="module")
def fitted_mmm_mediated(dummy_df, mock_pymc_sample):
    """A fitted model whose response partly travels through a mu effect."""
    df_kwargs, X_dummy, y_dummy = dummy_df

    mmm = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        **df_kwargs,
    ).add_mu_effect(_MediatedEffect())

    mmm.build_model(X=X_dummy, y=y_dummy)
    mmm.fit(
        X=X_dummy,
        y=y_dummy,
        chains=2,
        target_accept=0.8,
        tune=50,
        draws=50,
        progressbar=False,
        random_seed=42,
    )
    return mmm


def test_mediated_response_changes_the_allocation(dummy_df, fitted_mmm_mediated):
    """The objective that sees the mu effect allocates differently.

    #2890 measured this on a real funnel model: scored against the media-only
    objective, the optimizer is blind to everything the mediator carries and
    underspends whatever drives it. Here channel_1 is the only channel feeding
    the mediator, so the funnel-aware objective must send it more budget.
    """
    _df_kwargs, X_dummy, _y_dummy = dummy_df

    def allocate(response_variable):
        wrapper = BudgetOptimizerWrapper(
            model=fitted_mmm_mediated,
            start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
            end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        )
        budgets, result = wrapper.optimize_budget(
            budget=10, response_variable=response_variable
        )
        assert result.success
        return budgets

    media_only = allocate("total_media_contribution_original_scale")
    funnel_aware = allocate("total_response_original_scale")

    assert not np.allclose(media_only.to_numpy(), funnel_aware.to_numpy(), atol=1e-6), (
        "the two objectives produced the same plan, so the mu effect was invisible"
    )

    ch1 = {"channel": "channel_1"}
    assert funnel_aware.sel(**ch1).sum() > media_only.sel(**ch1).sum(), (
        "the objective that sees the mediator should fund the channel driving it"
    )


@pytest.fixture(scope="module")
def fitted_mmm_trend(dummy_df, mock_pymc_sample):
    """A fitted model with a mu effect that is *not* downstream of the budgets.

    `LinearTrendEffect` stands for the whole family -- events, Fourier,
    controls -- whose contributions the media objective correctly excludes.
    """
    df_kwargs, X_dummy, y_dummy = dummy_df

    mmm = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        **df_kwargs,
    ).add_mu_effect(
        LinearTrendEffect(trend=LinearTrend(n_changepoints=2), prefix="trend")
    )

    mmm.build_model(X=X_dummy, y=y_dummy)
    mmm.fit(
        X=X_dummy,
        y=y_dummy,
        chains=2,
        target_accept=0.8,
        tune=50,
        draws=50,
        progressbar=False,
        random_seed=42,
    )
    return mmm


class TestDefaultObjectiveWarning:
    """A model routing media response through an effect must not do so silently.

    The optimizer's reachability check only fires for declared levers, so a
    model with a mediating effect and no levers would otherwise misconfigure
    silently -- the exact failure this objective exists to prevent.
    """

    @staticmethod
    def _window(X_dummy):
        return {
            "start_date": X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
            "end_date": X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        }

    @pytest.fixture(params=["budget_optimizer", "optimize_budget"])
    def call_entry_point(self, request, dummy_df):
        """Both public paths resolve the objective, so both must behave alike."""
        _df_kwargs, X_dummy, _y_dummy = dummy_df
        window = self._window(X_dummy)

        def call(mmm, **kwargs):
            if request.param == "budget_optimizer":
                return mmm.budget_optimizer(**window, **kwargs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                wrapper = BudgetOptimizerWrapper(model=mmm, **window)
            return wrapper.optimize_budget(budget=10, **kwargs)

        return call

    @staticmethod
    def _assert_no_objective_warning(call, *args, **kwargs):
        """Assert our warning is absent, ignoring unrelated ones.

        `simplefilter("error")` would also trip on warnings this guard has
        nothing to do with, such as the optimizer's default-bounds notice.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call(*args, **kwargs)
        offending = [w for w in caught if "undercounts that path" in str(w.message)]
        assert not offending, f"unexpected objective warning: {offending}"

    def test_warns_when_the_objective_is_left_unset(
        self, fitted_mmm_mediated, call_entry_point
    ):
        with pytest.warns(UserWarning, match="undercounts that path"):
            call_entry_point(fitted_mmm_mediated)

    def test_silent_when_the_objective_is_chosen_explicitly(
        self, fitted_mmm_mediated, call_entry_point
    ):
        """Passing the default explicitly is a deliberate choice, not a mistake."""
        for chosen in (
            "total_media_contribution_original_scale",
            "total_response_original_scale",
        ):
            self._assert_no_objective_warning(
                call_entry_point, fitted_mmm_mediated, response_variable=chosen
            )

    def test_warning_points_at_the_caller(self, fitted_mmm_mediated, call_entry_point):
        """stacklevel has to blame the user's call, not the library internals."""
        with pytest.warns(UserWarning, match="undercounts that path") as record:
            call_entry_point(fitted_mmm_mediated)

        # pytest.warns records every warning of the call, not only the one it
        # matched, so pick ours out rather than trusting the first record.
        ours = next(w for w in record if "undercounts that path" in str(w.message))
        assert ours.filename == __file__, (
            f"warning blamed {ours.filename}, not the caller"
        )

    def test_explicit_none_resolves_rather_than_failing_validation(
        self, dummy_df, fitted_mmm_mediated
    ):
        """`response_variable=None` is an omission, not a value to pass through.

        Without this it reaches BudgetOptimizer as None and fails Pydantic type
        validation, reporting a type error rather than the real problem.
        """
        _df_kwargs, X_dummy, _y_dummy = dummy_df
        with pytest.warns(UserWarning, match="undercounts that path"):
            optimizer = fitted_mmm_mediated.budget_optimizer(
                **self._window(X_dummy), response_variable=None
            )
        assert optimizer.response_variable == "total_media_contribution_original_scale"

    def test_silent_without_mu_effects(self, dummy_df, fitted_mmm):
        """A plain media model has nothing the default objective misses."""
        _df_kwargs, X_dummy, _y_dummy = dummy_df
        self._assert_no_objective_warning(
            fitted_mmm.budget_optimizer, **self._window(X_dummy)
        )

    def test_silent_for_effects_that_do_not_carry_media_response(
        self, dummy_df, fitted_mmm_trend
    ):
        """A trend effect is not downstream of the budgets, so the default is right.

        Warning here would tell every existing events or trend user that their
        already-correct objective undercounts.
        """
        _df_kwargs, X_dummy, _y_dummy = dummy_df
        self._assert_no_objective_warning(
            fitted_mmm_trend.budget_optimizer, **self._window(X_dummy)
        )


class TestFunnelEffectPropagation:
    """The optimizer's intervention on ``channel_data`` reaches a funnel ``MuEffect``.

    The conftest ``FunnelEffect`` reads ``mmm.channel_data_scaled``, chains a second
    adstock/saturation behind the model's own and brings a date-indexed ``pm.Data``
    (``lf_budget``). The optimizer is built on the in-sample window with each
    channel's historical spend pattern as ``budget_distribution_over_period``, so
    the historical plan is a point of the decision space at which every quantity
    has a posterior counterpart, and ``total_response_original_scale`` (registered
    because the model has mu effects) is the objective that counts the mediated
    path. Both compile modes are exercised: the default one and the C/VM linker.

    The tests go through the public ``evaluate_plan``: it wraps the exact
    callable handed to SLSQP (objective and gradient from one compiled
    function), so what is pinned here is still what the solver sees, on the
    labels a caller works with. Only the finite-difference check below stays on
    the private callable, because it differentiates the flat vector function.
    """

    @pytest.fixture(scope="class", params=["default", "cvm"])
    @staticmethod
    def setup(request, funnel_identity_fitted_mmm):
        """Two optimizers on the training window: funnel-aware and direct-only."""
        mmm = funnel_identity_fitted_mmm
        dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
        lags = mmm.effective_carryover_lags()
        # The window plus the effective carry-over (the model's own l_max plus
        # the extra lags the effect declares) is exactly the training range, so
        # the effect's own lf_budget lines up with channel_data.
        opt_model = mmm.create_optimization_model(dates[0], dates[-(lags + 1)])
        assert (pd.DatetimeIndex(opt_model.coords["date"]) == dates).all()

        spend = mmm.xarray_dataset["_channel"]
        pattern = spend / spend.sum("date")
        mean_plan = spend.mean("date")
        compile_kwargs = (
            {"mode": Mode(linker="cvm")} if request.param == "cvm" else None
        )

        def build(response_variable):
            return BudgetOptimizer(
                model=opt_model,
                idata=mmm.idata,
                num_periods=len(dates),
                adstock_periods=0,
                response_variable=response_variable,
                budget_distribution_over_period=pattern,
                compile_kwargs=compile_kwargs,
            )

        total = build("total_response_original_scale")
        direct = build("total_media_contribution_original_scale")
        x0 = total.optimization_variables.pack(mean_plan)
        np.testing.assert_array_equal(x0, direct.optimization_variables.pack(mean_plan))
        return SimpleNamespace(
            mmm=mmm,
            total=total,
            direct=direct,
            x0=x0,
            mean_plan=mean_plan,
            compile_kwargs=compile_kwargs,
        )

    def test_mediated_contribution_depends_on_the_budgets(self, setup):
        """The decision vector is an ancestor of the mediated contribution."""
        mediated = setup.total.extract_response_distribution(
            "funnel_effect_contribution"
        )
        assert setup.total.optimization_variables.flat in set(ancestors([mediated]))

    def test_objective_at_the_historical_plan_is_the_in_sample_posterior_mean(
        self, setup
    ):
        """The fixed pattern reproduces history and the effect's data are the training data.

        Any other window, or an effect data variable left at the wrong length or
        values, would break this equality.
        """
        utility = setup.total.evaluate_plan(setup.mean_plan).utility
        posterior_mean = float(
            setup.mmm.idata.posterior["total_response_original_scale"].mean()
        )
        np.testing.assert_allclose(utility, posterior_mean, rtol=1e-6)

    @pytest.mark.parametrize("scale", [1.0, 1.25], ids=["historical", "perturbed"])
    def test_gradient_matches_finite_differences(self, setup, scale):
        """The compiled gradient through the chained adstock/saturation is right.

        Flat on purpose: `approx_fprime` differentiates the vector function, so
        this goes through the compiled callable rather than the labelled
        `evaluate_plan` wrapper around it.
        """
        x = setup.x0 * np.linspace(scale, 2 - scale, setup.x0.size)
        _, gradient = setup.total._objective_and_grad(x)
        finite_differences = approx_fprime(
            x, lambda z: setup.total._objective_and_grad(z)[0], 1e-6
        )
        np.testing.assert_allclose(gradient, finite_differences, rtol=1e-4)

    def test_the_two_objectives_differ_by_the_mediated_gradient(self, setup):
        """Direct-only and funnel-aware objectives differ exactly by the mediated term.

        The mediated contribution rises with every channel's spend, so the
        funnel-aware utility has the larger marginal in every cell, by exactly
        the marginal mediated response.
        """
        total = setup.total.evaluate_plan(setup.mean_plan).utility_gradient
        direct = setup.direct.evaluate_plan(setup.mean_plan).utility_gradient
        mediated_marginal = total["channel_data"] - direct["channel_data"]

        # The fixture registers no original-scale mediated variable, so scale
        # the linear-predictor contribution by hand.
        target_scale = float(setup.mmm.idata.constant_data["target_scale"])
        mediated = setup.total.extract_response_distribution(
            "funnel_effect_contribution"
        )
        mediated_mean = mediated.sum(dim=["date"]).mean(dim="sample") * target_scale
        mediated_fn = function(
            [setup.total.optimization_variables.flat],
            mediated_mean,
            **(setup.compile_kwargs or {}),
        )
        mediated_gradient = approx_fprime(
            setup.x0, lambda z: float(mediated_fn(z)), 1e-6
        )

        assert (mediated_marginal > 0).all()
        np.testing.assert_allclose(
            setup.total.optimization_variables.pack(mediated_marginal),
            mediated_gradient,
            rtol=1e-4,
        )


class TestLegacyWrapperNumPeriods:
    """The deprecated wrapper's window, not the caller's ``num_periods``, sizes the model.

    ``BudgetOptimizerWrapper.optimization_model`` ignores the ``num_periods``
    it is handed and rebuilds from the wrapper's own date range, so a caller
    who passes a different number gets a channel tensor that disagrees with
    the model's date axis. That used to be tolerated silently whenever nothing
    else in the graph was date-indexed; now it is said at construction, with
    the number to pass instead.
    """

    def test_a_different_num_periods_is_refused_with_the_right_number(
        self, dummy_df, fitted_mmm
    ):
        _df_kwargs, X_dummy, _y_dummy = dummy_df
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            wrapper = BudgetOptimizerWrapper(
                model=fitted_mmm,
                start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
                end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=4),
            )
        assert wrapper.num_periods == 4

        with pytest.raises(ValueError, match=r"num_periods=4") as info:
            BudgetOptimizer(
                model=wrapper,
                num_periods=3,
                response_variable="total_media_contribution_original_scale",
            )
        assert "BudgetOptimizerWrapper" in str(info.value)


class TestMonetarySpendVariables:
    """A second money tensor competes with media for the same budget.

    A funnel's lower-funnel spend is a decision, not an input: it is money, so
    it belongs in the same pot as the media budgets rather than beside them.
    `LeverVariable` cannot carry it -- a lever is optimized in its own units and
    deliberately sits outside the budget-sum constraint -- so it rides the media
    path over a different node instead.
    """

    # Large enough that media has saturated and the lower funnel is worth
    # funding. At a small budget media wins outright and the split is a corner,
    # which would not tell us the two are being traded off at all.
    TOTAL = 200.0

    def _optimizer(self, mmm, **kwargs):
        dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
        t0 = dates[-1]
        kwargs.setdefault("response_variable", "total_response_original_scale")
        return mmm.budget_optimizer(
            start_date=t0 + pd.Timedelta(weeks=1),
            end_date=t0 + pd.Timedelta(weeks=8),
            **kwargs,
        )

    def test_the_budget_is_shared_with_the_media_spend(
        self, funnel_identity_fitted_mmm
    ):
        """The claim: one pot, split between media and the lower funnel.

        `constraints.py` is untouched by this feature. The default sum
        constraint totals every variable that reports a `budget_contribution`,
        so a second monetary variable joins it by being one -- which is what
        that seam was built for.
        """
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm, spend_vars=["lf_budget"]
        )

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        assert result.scipy_result.success, result.scipy_result.message
        # Summed off the result alone: it records which of its allocations are
        # money, so the check does not depend on the test knowing which keys of
        # `optimized_vars` are spend rather than levers.
        spent = float(result.budgets.sum()) + sum(
            float(allocation.sum())
            for allocation in result.spend_var_allocations.values()
        )
        np.testing.assert_allclose(spent, self.TOTAL, rtol=1e-6)

    def test_the_split_is_interior(self, funnel_identity_fitted_mmm):
        """Both are funded, so the two are genuinely traded off.

        A corner solution would satisfy the sum constraint just as well while
        telling us nothing about whether the second variable moves the
        objective at all.
        """
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm, spend_vars=["lf_budget"]
        )

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        allocations = result.spend_var_allocations
        assert set(allocations) == {"lf_budget"}
        assert float(allocations["lf_budget"].sum()) > 0.0
        assert (result.budgets > 0).all()

    def test_evaluate_plan_labels_every_decision_variable(
        self, funnel_identity_fitted_mmm
    ):
        """A two-variable decision vector comes back keyed, not positional.

        The single-variable case hides the point of returning a dict: here the
        media gradient is over ``channel``, the spend variable's node has only
        a date dim so its entry is 0-d, and the flat layout a caller used to
        slice by hand is exactly what the keys replace.
        """
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm, spend_vars=["lf_budget"]
        )
        result = optimizer.allocate_budget(total_budget=self.TOTAL)
        plan = {
            "channel_data": result.budgets,
            "lf_budget": result.spend_var_allocations["lf_budget"],
        }

        evaluation = optimizer.evaluate_plan(plan, total_budget=self.TOTAL)

        gradient = evaluation.utility_gradient
        assert set(gradient) == {"channel_data", "lf_budget"}
        assert gradient["channel_data"].dims == ("channel",)
        assert gradient["lf_budget"].shape == ()
        # The optimum is feasible and scores exactly what the solver reported.
        assert evaluation.feasible(atol=1e-6)
        np.testing.assert_allclose(
            evaluation.objective, result.scipy_result.fun, rtol=1e-9
        )
        np.testing.assert_allclose(
            optimizer.optimization_variables.pack(gradient),
            -optimizer._objective_and_grad(optimizer.optimization_variables.pack(plan))[
                1
            ],
        )

    def test_declaring_no_spend_variables_reports_none(
        self, funnel_identity_fitted_mmm
    ):
        """The media budgets alone are not reported as a spend variable."""
        optimizer = self._optimizer(funnel_identity_fitted_mmm, spend_vars=[])

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        assert result.spend_var_names == []
        assert result.spend_var_allocations == {}
        np.testing.assert_allclose(float(result.budgets.sum()), self.TOTAL, rtol=1e-6)

    def test_a_spend_variable_the_objective_cannot_see_is_refused(
        self, funnel_identity_fitted_mmm
    ):
        """Worse than an unreachable lever: it spends and returns nothing.

        The default objective counts the direct path only, so the mediated
        lower-funnel spend is invisible to it. Left to run, the solver would
        fund it out of the media budget and get no response back.
        """
        with pytest.raises(ValueError, match=r"spend_vars \['lf_budget'\]"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                response_variable="total_media_contribution_original_scale",
            )

    def test_a_repeated_spend_variable_is_refused(self, funnel_identity_fitted_mmm):
        """Two variables of one name would share a slot in the flat vector.

        `variable_slice` looks up by name, so the second would read the first's
        segment and the budget allocated to it would go nowhere. The container
        refuses the layout before it is built; this pins that, because the
        failure it prevents is silent.
        """
        with pytest.raises(ValueError, match="Duplicate variable names"):
            self._optimizer(
                funnel_identity_fitted_mmm, spend_vars=["lf_budget", "lf_budget"]
            )

    def test_a_spend_variable_opens_on_its_own_prior_spend(
        self, funnel_identity_fitted_mmm
    ):
        """Carry-in is per variable, read from each node's own history.

        The leading block for a spend variable comes from that variable's data,
        not the channel variable's, so a spend decided over different dims than
        media still gets a correctly shaped warm start rather than a shape
        error at substitution time.
        """
        mmm = funnel_identity_fitted_mmm
        optimizer = self._optimizer(mmm, spend_vars=["lf_budget"])

        assert optimizer.carry_in_periods == mmm.effective_carryover_lags()
        spend = next(
            variable
            for variable in optimizer.optimization_variables.variables
            if variable.name == "lf_budget"
        )
        expected = np.asarray(mmm.model["lf_budget"].get_value())[
            -optimizer.carry_in_periods :
        ]
        np.testing.assert_allclose(spend.carry_in_values, expected)

    def test_spend_vars_may_not_name_the_media_variable(
        self, funnel_identity_fitted_mmm
    ):
        """Naming it twice would give the media budget two disjoint slices."""
        with pytest.raises(ValueError, match="already optimized"):
            self._optimizer(funnel_identity_fitted_mmm, spend_vars=["channel_data"])

    @staticmethod
    def _variable(optimizer, name):
        return next(
            variable
            for variable in optimizer.optimization_variables.variables
            if variable.name == name
        )

    def test_a_misspelled_spend_variable_says_so(self, funnel_identity_fitted_mmm):
        """Carry-in is on for this path, so the name used to be read first.

        The node was dereferenced while building the argument list, before
        `from_model` validated anything, so a typo surfaced as a bare
        `KeyError` naming nothing the caller could act on.
        """
        with pytest.raises(ValueError, match="not a variable with named dims"):
            self._optimizer(funnel_identity_fitted_mmm, spend_vars=["lf_bugdet"])

    def test_a_spend_variable_must_be_a_data_node(self, funnel_identity_fitted_mmm):
        """A dimensioned node with no stored value cannot carry prior spend."""
        with pytest.raises(ValueError, match="not a shared variable"):
            self._optimizer(
                funnel_identity_fitted_mmm, spend_vars=["channel_contribution"]
            )

    def test_the_default_spend_var_scale_is_one(self, funnel_identity_fitted_mmm):
        """Declaring no scale means the node is read as raw money."""
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm, spend_vars=["lf_budget"]
        )

        scales = self._variable(optimizer, "lf_budget").channel_scales
        assert float(np.asarray(scales)) == 1.0

    def test_a_declared_scale_reaches_the_variable(self, funnel_identity_fitted_mmm):
        """A node stored in scaled units has to be told its scale.

        `channel_scales` exists on the media variable because `channel_data` is
        stored scaled; a second monetary node can be stored the same way. Left
        pinned at 1.0 with no way to set it, the optimizer treats one stored
        unit as one dollar and the allocation is wrong with nothing raised.
        """
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            spend_var_scales={"lf_budget": 1000.0},
        )

        scales = self._variable(optimizer, "lf_budget").channel_scales
        assert float(np.asarray(scales)) == 1000.0

    def test_a_scale_for_an_undeclared_name_is_refused(
        self, funnel_identity_fitted_mmm
    ):
        """Dropping the key silently is the failure the scale exists to prevent.

        A scale keyed on a name that is not optimized has no effect, so the run
        succeeds and answers in the wrong units.
        """
        with pytest.raises(ValueError, match="not in spend_vars"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                spend_var_scales={"lf_bugdet": 1000.0},
            )

    def test_the_budget_is_still_shared_in_money_when_scaled(
        self, funnel_identity_fitted_mmm
    ):
        """The constraint stays in money whatever the storage units are.

        The scale converts money into the node's units inside `to_model`. If it
        leaked into `budget_contribution`, the sum constraint would total
        dollars against stored units and the split would be meaningless.
        """
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            spend_var_scales={"lf_budget": 1000.0},
        )

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        assert result.scipy_result.success, result.scipy_result.message
        spent = float(result.budgets.sum()) + sum(
            float(allocation.sum())
            for allocation in result.spend_var_allocations.values()
        )
        np.testing.assert_allclose(spent, self.TOTAL, rtol=1e-6)

    def test_a_bare_string_is_not_read_character_by_character(
        self, funnel_identity_fitted_mmm
    ):
        """`spend_vars="lf_budget"` must not be read as ["l", "f", "_", ...]."""
        with pytest.raises((ValueError, TypeError)) as info:
            self._optimizer(funnel_identity_fitted_mmm, spend_vars="lf_budget")

        assert "'l'" not in str(info.value), (
            "a bare string was iterated character by character"
        )

    def test_a_bare_price_response_with_spend_vars_is_refused(
        self, funnel_identity_fitted_mmm
    ):
        """Media and a spend variable draw from one pot through one constraint; pricing
        one on a curve and the other at a constant, silently, is the failure mode."""
        with pytest.raises(ValueError, match="name every variable"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response=PowerPriceResponse(
                    elasticity=0.2, assume_delivery_units=True
                ),
            )

    def test_a_price_response_for_an_unknown_variable_is_refused(
        self, funnel_identity_fitted_mmm
    ):
        with pytest.raises(ValueError, match=r"price_response names \['nope'\]"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response={"nope": PowerPriceResponse(elasticity=0.2)},
            )

    def test_a_dict_must_name_every_monetary_variable(self, funnel_identity_fitted_mmm):
        """The bare-object refusal promises that the dict form names every variable,
        including the ones staying at a constant price. Omitting one reproduces the
        hazard by omission: media at a constant, the spend variable on a curve, both in
        one pot. An explicit identity response is how "constant" is said."""
        curve = PowerPriceResponse(
            elasticity=0.2,
            reference_spend=xr.DataArray(1.0),
            assume_delivery_units=True,
        )
        with pytest.raises(ValueError, match=r"leaves \['channel_data'\] unpriced"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response={"lf_budget": curve},
            )
        with pytest.raises(ValueError, match=r"leaves \['lf_budget'\] unpriced"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response={"channel_data": PowerPriceResponse(elasticity=0.0)},
            )

    def test_a_schedule_on_a_spend_variable_settles_on_its_breakpoint(
        self, funnel_identity_fitted_mmm
    ):
        """A spend variable's bounds cannot be set, so a commitment on one is held by the
        schedule alone: decided over date alone, its one cell comes back on the breakpoint
        and its report prices the next unit at the incremental rate in every period."""
        mmm = funnel_identity_fitted_mmm
        base = self._optimizer(mmm, spend_vars=["lf_budget"]).allocate_budget(
            total_budget=self.TOTAL
        )
        breakpoint_ = 0.85 * float(base.spend_var_allocations["lf_budget"])
        optimizer = self._optimizer(
            mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": TieredPriceResponse(rate_multipliers=[1.0]),
                "lf_budget": TieredPriceResponse(
                    breakpoints=[breakpoint_], rate_multipliers=[1.0, 1.8]
                ),
            },
        )
        result = optimizer.allocate_budget(total_budget=self.TOTAL)
        assert result.scipy_result.success, result.scipy_result.message
        assert float(result.spend_var_allocations["lf_budget"]) == breakpoint_
        marginal = result.delivery_reports["lf_budget"]["implied_marginal_price"]
        np.testing.assert_allclose(marginal, 1.8, rtol=1e-12)

    def test_a_curved_spend_variable_needs_the_attestation_then_a_reference(
        self, funnel_identity_fitted_mmm
    ):
        """A spend variable is a money node, so a curved response on it needs the same
        attestation as one on media, and then a reference_spend, since no historical
        cost_per_unit table describes a spend variable."""
        constant_media = PowerPriceResponse(elasticity=0.0)
        with pytest.raises(
            ValueError, match=r"lf_budget.*a declaration, not evidence"
        ) as info:
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response={
                    "channel_data": constant_media,
                    "lf_budget": PowerPriceResponse(elasticity=0.2),
                },
            )
        assert "assume_delivery_units=True" in str(info.value)
        with pytest.raises(ValueError, match=r"lf_budget.*reference_spend is required"):
            self._optimizer(
                funnel_identity_fitted_mmm,
                spend_vars=["lf_budget"],
                price_response={
                    "channel_data": constant_media,
                    "lf_budget": PowerPriceResponse(
                        elasticity=0.2, assume_delivery_units=True
                    ),
                },
            )
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": constant_media,
                "lf_budget": PowerPriceResponse(
                    elasticity=0.2,
                    assume_delivery_units=True,
                    reference_spend=xr.DataArray(1.0),
                ),
            },
        )
        result = optimizer.allocate_budget(total_budget=self.TOTAL)
        assert result.scipy_result.success, result.scipy_result.message
        assert np.isfinite(result.spend_var_allocations["lf_budget"]).all()
        spent = result.budgets > 0
        assert np.all(result.implied_price.where(spent).fillna(1.0) == 1.0)

    def test_every_priced_variable_reports_on_the_result(
        self, funnel_identity_fitted_mmm
    ):
        """The issue's acceptance, end to end: with spend_vars and a price_response dict,
        every priced decision variable has a labelled report on the result, over its own
        dims, satisfying the money identity without a special case for media. The spend
        variable reads its own elasticity, not media's."""
        gamma = 0.2
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": PowerPriceResponse(elasticity=0.0),
                "lf_budget": PowerPriceResponse(
                    elasticity=gamma,
                    assume_delivery_units=True,
                    reference_spend=xr.DataArray(1.0),
                ),
            },
        )

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        assert result.scipy_result.success, result.scipy_result.message
        reports = result.delivery_reports
        assert list(reports) == ["channel_data", "lf_budget"]
        assert reports["lf_budget"].implied_price.dims == ("date",)
        allocations = {"channel_data": result.budgets, **result.spend_var_allocations}
        for name, report in reports.items():
            paid = xr.where(
                report.implied_price.isnull(),
                0.0,
                report.implied_delivery * report.implied_price,
            )
            xr.testing.assert_allclose(paid.sum("date"), report.spend.sum("date"))
            xr.testing.assert_allclose(
                report.spend.sum("date"), allocations[name] * optimizer.num_periods
            )
        spend = reports["lf_budget"]
        np.testing.assert_allclose(
            (spend.implied_marginal_price / spend.implied_price).values,
            1 / (1 - gamma),
        )

    def test_an_unspent_spend_variable_reports_nan_prices(
        self, funnel_identity_fitted_mmm, monkeypatch
    ):
        """A spend variable held at zero bought nothing, so its report has zero
        delivery and nan prices, the same convention as an unspent media cell."""
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": PowerPriceResponse(elasticity=0.0),
                "lf_budget": PowerPriceResponse(
                    elasticity=0.2,
                    assume_delivery_units=True,
                    reference_spend=xr.DataArray(1.0),
                ),
            },
        )
        (spend,) = (
            variable
            for variable in optimizer.optimization_variables.variables
            if variable.name == "lf_budget"
        )
        # allocate_budget takes bounds for media only; pin the spend variable here.
        monkeypatch.setattr(
            spend, "default_bounds", lambda total: [(0.0, 0.0)] * spend.size
        )

        result = optimizer.allocate_budget(total_budget=self.TOTAL)

        assert result.scipy_result.success, result.scipy_result.message
        np.testing.assert_allclose(
            result.spend_var_allocations["lf_budget"], 0.0, atol=1e-9
        )
        report = result.delivery_reports["lf_budget"]
        np.testing.assert_allclose(report["implied_delivery"], 0.0, atol=1e-9)
        assert report["implied_price"].isnull().all()
        assert report["implied_marginal_price"].isnull().all()

    def test_delivery_reports_at_a_plan_follow_its_labels(
        self, funnel_identity_fitted_mmm
    ):
        """The solution, written in the opposite channel order, reports exactly as the
        result does: the plan is aligned by label, not read by position."""
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": PowerPriceResponse(elasticity=0.0),
                "lf_budget": PowerPriceResponse(
                    elasticity=0.2,
                    assume_delivery_units=True,
                    reference_spend=xr.DataArray(1.0),
                ),
            },
        )
        result = optimizer.allocate_budget(total_budget=self.TOTAL)
        assert result.scipy_result.success, result.scipy_result.message
        media = result.budgets.values
        assert not np.allclose(media, media[::-1]), (
            "fixture drifted: reversing equal budgets would not test alignment"
        )

        reports = optimizer.delivery_reports(
            {
                "channel_data": result.budgets.isel(channel=slice(None, None, -1)),
                **result.spend_var_allocations,
            }
        )

        assert list(reports) == list(result.delivery_reports)
        for name, report in reports.items():
            xr.testing.assert_allclose(report, result.delivery_reports[name])

    def test_a_plan_spending_negative_money_is_refused(
        self, funnel_identity_fitted_mmm
    ):
        """Negative money buys nothing, so its report would not add up: delivery times
        price sums to zero against a negative spend. A rounding error below zero, as a
        plan read off a solution can carry, is still reported."""
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": PowerPriceResponse(elasticity=0.0),
                "lf_budget": PowerPriceResponse(
                    elasticity=0.2,
                    assume_delivery_units=True,
                    reference_spend=xr.DataArray(1.0),
                ),
            },
        )
        variables = optimizer.optimization_variables
        plan = variables.unpack(variables.x0(self.TOTAL))

        with pytest.raises(ValueError, match="negative money on 'lf_budget'"):
            optimizer.delivery_reports({**plan, "lf_budget": -plan["lf_budget"]})

        report = optimizer.delivery_reports(
            {**plan, "lf_budget": xr.DataArray(-1e-15)}
        )["lf_budget"]
        assert report["implied_price"].isnull().all()

    def test_no_price_response_means_no_delivery_reports(
        self, funnel_identity_fitted_mmm
    ):
        optimizer = self._optimizer(
            funnel_identity_fitted_mmm, spend_vars=["lf_budget"]
        )
        result = optimizer.allocate_budget(total_budget=self.TOTAL)
        assert result.delivery_reports == {}
        plan = {"channel_data": result.budgets, **result.spend_var_allocations}
        assert optimizer.delivery_reports(plan) == {}

    def test_an_identity_spend_variable_response_needs_nothing(
        self, funnel_identity_fitted_mmm
    ):
        """elasticity=0 passes money through unbent: no attestation, no reference."""
        self._optimizer(
            funnel_identity_fitted_mmm,
            spend_vars=["lf_budget"],
            price_response={
                "channel_data": PowerPriceResponse(elasticity=0.0),
                "lf_budget": PowerPriceResponse(elasticity=0.0),
            },
        )


def test_mmm_budget_optimizer_set_posterior_is_local_to_the_optimizer(
    dummy_df, fitted_mmm
):
    """``mmm.budget_optimizer(...)`` rebinds like any optimizer; the MMM keeps its idata."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    optimizer = fitted_mmm.budget_optimizer(
        start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
        end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
    )
    baseline, _ = optimizer.allocate_budget(total_budget=4.0)

    posterior = fitted_mmm.idata["posterior"].to_dataset()
    tilt = xr.DataArray(
        [3.0, 0.2], dims="channel", coords={"channel": posterior["channel"]}
    )
    updated = xr.DataTree.from_dict(
        {
            "/posterior": posterior.assign(
                saturation_beta=posterior["saturation_beta"] * tilt
            )
        }
    )
    mmm_idata_before = fitted_mmm.idata

    optimizer.set_posterior(updated)
    rebound, result = optimizer.allocate_budget(total_budget=4.0)

    assert result.success
    assert not np.allclose(rebound.values, baseline.values)
    assert fitted_mmm.idata is mmm_idata_before
    xr.testing.assert_identical(
        fitted_mmm.idata["posterior"].to_dataset()["saturation_beta"],
        posterior["saturation_beta"],
    )


def _future_window(mmm, n_plan: int = 4):
    """Return a window right after training and its dates after training ends."""
    dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
    start = dates.max() + pd.Timedelta(weeks=1)
    end = start + pd.Timedelta(weeks=n_plan - 1)
    future = pd.date_range(
        start, periods=n_plan + mmm.effective_carryover_lags(), freq="W"
    )
    return start, end, future


def _planned_frame(future, geos=("A", "B")) -> pd.DataFrame:
    """Planned controls for ``fitted_mmm``, distinct per row so misalignment shows."""
    df = pd.DataFrame(
        [(date, geo) for date in future for geo in geos], columns=["date_week", "geo"]
    )
    df["event_1"] = 1.0
    df["event_2"] = 2.0
    df["t"] = 100.0 + np.arange(len(df))
    return df


def _control_data(model: pm.Model) -> xr.DataArray:
    dims = model.named_vars_to_dims["control_data"]
    return xr.DataArray(
        model["control_data"].get_value(),
        dims=dims,
        coords={dim: list(model.coords[dim]) for dim in dims},
    )


ZERO_FILL_WARNING = "Pass control_data with the values you expect"


class TestControlData:
    """Planned control values for the optimization window (#3125)."""

    def test_dataframe_sets_controls_after_training_only(self, fitted_mmm):
        start, end, future = _future_window(fitted_mmm)
        planned = _planned_frame(future)

        baseline = _control_data(fitted_mmm.create_optimization_model(start, end))
        actual = _control_data(
            fitted_mmm.create_optimization_model(start, end, control_data=planned)
        )

        expected = (
            planned.set_index(["date_week", "geo"])
            .to_xarray()
            .to_dataarray(dim="control")
            .sel(
                geo=actual.coords["geo"].values, control=actual.coords["control"].values
            )
        )
        np.testing.assert_array_equal(
            actual.sel(date=future).transpose("date", "geo", "control").values,
            expected.transpose("date_week", "geo", "control").values,
        )
        carry_in = actual.coords["date"] < future[0]
        assert int(carry_in.sum()) > 0
        xr.testing.assert_equal(actual.sel(date=carry_in), baseline.sel(date=carry_in))

    def test_dataarray_matches_dataframe(self, fitted_mmm):
        start, end, future = _future_window(fitted_mmm)
        planned = _planned_frame(future)
        as_array = (
            planned.set_index(["date_week", "geo"])
            .to_xarray()
            .to_dataarray(dim="control")
            .rename(date_week="date")
            .transpose("control", "geo", "date")
        )

        from_frame = fitted_mmm.create_optimization_model(
            start, end, control_data=planned
        )
        from_array = fitted_mmm.create_optimization_model(
            start, end, control_data=as_array
        )

        np.testing.assert_array_equal(
            from_array["control_data"].get_value(),
            from_frame["control_data"].get_value(),
        )

    def test_budget_optimizer_forwards_control_data(self, fitted_mmm):
        start, end, future = _future_window(fitted_mmm)
        planned = _planned_frame(future)

        optimizer = fitted_mmm.budget_optimizer(start, end, control_data=planned)
        model = fitted_mmm.create_optimization_model(start, end, control_data=planned)

        np.testing.assert_array_equal(
            optimizer.model["control_data"].get_value(),
            model["control_data"].get_value(),
        )

    def test_dates_after_the_window_are_ignored(self, fitted_mmm):
        start, end, future = _future_window(fitted_mmm)
        longer = future.append(
            pd.date_range(future[-1] + pd.Timedelta(weeks=1), periods=3, freq="W")
        )

        exact = fitted_mmm.create_optimization_model(
            start, end, control_data=_planned_frame(future)
        )
        extended = fitted_mmm.create_optimization_model(
            start, end, control_data=_planned_frame(longer)
        )

        np.testing.assert_array_equal(
            extended["control_data"].get_value(), exact["control_data"].get_value()
        )

    @pytest.mark.parametrize(
        "mutate, match",
        [
            pytest.param(
                lambda df, future, last: pd.concat(
                    [df, df.iloc[[0]].assign(date_week=last)], ignore_index=True
                ),
                "which the training data covers",
                id="covers-training-dates",
            ),
            pytest.param(
                lambda df, future, last: df[df["date_week"] != future[-1]],
                "no value, or NaN",
                id="missing-carry-over-date",
            ),
        ],
    )
    def test_invalid_dates_raise(self, fitted_mmm, mutate, match):
        start, end, future = _future_window(fitted_mmm)
        last = pd.DatetimeIndex(fitted_mmm.xarray_dataset.coords["date"].values).max()
        planned = mutate(_planned_frame(future), future, last)

        with pytest.raises(ValueError, match=match):
            fitted_mmm.create_optimization_model(start, end, control_data=planned)

    def test_fractional_plan_survives_integer_controls(self):
        dates = pd.date_range("2024-01-07", periods=12, freq="W")
        X = pd.DataFrame(
            {
                "date": dates,
                "channel_1": 1.0,
                "event": np.arange(12) % 2,
                "price": np.ones(12, dtype=int),
            }
        )
        mmm = MMM(
            date_column="date",
            target_column="y",
            channel_columns=["channel_1"],
            control_columns=["event", "price"],
            adstock=GeometricAdstock(l_max=2),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(X, pd.Series(np.linspace(5, 10, 12)))
        start, end, future = _future_window(mmm, n_plan=2)
        planned = pd.DataFrame({"date": future, "event": 0.5, "price": 1.02})

        model = mmm.create_optimization_model(start, end, control_data=planned)

        controls = _control_data(model).sel(date=future)
        np.testing.assert_allclose(controls.sel(control="event"), 0.5)
        np.testing.assert_allclose(controls.sel(control="price"), 1.02)

    def test_window_inside_training_raises(self, fitted_mmm):
        dates = pd.DatetimeIndex(fitted_mmm.xarray_dataset.coords["date"].values)
        _, _, future = _future_window(fitted_mmm)

        with pytest.raises(ValueError, match="control_data does not apply"):
            fitted_mmm.create_optimization_model(
                dates[2], dates[4], control_data=_planned_frame(future)
            )

    def test_model_without_controls_raises(self, log_link_fitted_mmm):
        start, end, future = _future_window(log_link_fitted_mmm)

        with pytest.raises(ValueError, match="has no control_columns"):
            log_link_fitted_mmm.create_optimization_model(
                start, end, control_data=pd.DataFrame({"date": future, "x": 0.0})
            )

    def test_log_link_warns_when_future_controls_are_zero_filled(
        self, log_link_control_fitted_mmm
    ):
        start, end, _ = _future_window(log_link_control_fitted_mmm)

        with pytest.warns(UserWarning, match=ZERO_FILL_WARNING):
            log_link_control_fitted_mmm.create_optimization_model(start, end)

    @pytest.mark.parametrize(
        "fixture, window, with_control_data",
        [
            ("log_link_control_fitted_mmm", "future", True),
            ("log_link_control_fitted_mmm", "in_sample", False),
            ("fitted_mmm", "future", False),
        ],
    )
    def test_no_zero_fill_warning(self, request, fixture, window, with_control_data):
        mmm = request.getfixturevalue(fixture)
        start, end, future = _future_window(mmm)
        if window == "in_sample":
            dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
            start, end = dates[4], dates[6]
        control_data = (
            pd.DataFrame({"date": future, "control_1": 0.5})
            if with_control_data
            else None
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mmm.create_optimization_model(start, end, control_data=control_data)

        assert not [w for w in caught if ZERO_FILL_WARNING in str(w.message)]

    def test_log_link_objective_follows_planned_controls(
        self, log_link_control_fitted_mmm
    ):
        mmm = log_link_control_fitted_mmm
        start, end, future = _future_window(mmm)
        plan = xr.DataArray(
            [1.0, 1.0], dims="channel", coords={"channel": ["channel_1", "channel_2"]}
        )

        def response(control_data):
            optimizer = mmm.budget_optimizer(start, end, control_data=control_data)
            return optimizer.evaluate_response_distribution(plan)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            default = response(None)
        zeros = response(pd.DataFrame({"date": future, "control_1": 0.0}))
        raised = response(pd.DataFrame({"date": future, "control_1": 0.5}))

        xr.testing.assert_allclose(zeros, default)
        assert not np.allclose(raised.values, zeros.values)


def test_wrapper_deprecation_links_the_budget_samples_guide(dummy_df, fitted_mmm):
    """The deprecation warning links the guide section that replaces the wrapper."""
    _df_kwargs, X_dummy, _y_dummy = dummy_df
    url = (
        "https://www.pymc-marketing.io/en/stable/guide/mmm/data_export.html"
        "#budget-allocation-samples"
    )

    with pytest.warns(DeprecationWarning, match=re.escape(url)):
        BudgetOptimizerWrapper(
            model=fitted_mmm,
            start_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=1),
            end_date=X_dummy["date_week"].max() + pd.Timedelta(weeks=10),
        )


def test_a_dict_schedule_reaches_every_geo(dummy_df, fitted_mmm):
    """A dict keyed by channel gives the same breakpoint to that channel in every geo,
    and each geo's cell is settled on its own. A warning about such a cell names it by
    its geo and its channel."""
    _, X_dummy, _ = dummy_df
    start = X_dummy["date_week"].max() + pd.Timedelta(weeks=1)
    end = X_dummy["date_week"].max() + pd.Timedelta(weeks=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base = fitted_mmm.budget_optimizer(start, end).allocate_budget(total_budget=1.0)
        level = float(base.budgets.sel(channel="channel_1").mean())
        schedule = TieredPriceResponse(
            breakpoints={"channel_1": [level]},
            rate_multipliers={"channel_1": [1.0, 3.0]},
        )
        optimizer = fitted_mmm.budget_optimizer(start, end, price_response=schedule)
        result = optimizer.allocate_budget(total_budget=1.0)
    media = optimizer.optimization_variables.variables[0]
    edges = xr.DataArray(
        media.price_response.edges[0], dims=media.dims, coords=media.coords
    )
    assert (edges.sel(channel="channel_1") == level).all()
    assert edges.sel(channel="channel_2").isnull().all()
    assert result.scipy_result.success
    channel_1 = result.budgets.sel(channel="channel_1").values
    assert (channel_1 == level).any(), "fixture drifted"
    near = np.abs(channel_1 / level - 1.0) < 1e-6
    np.testing.assert_array_equal(channel_1[near], level)
    upper = xr.DataArray(
        [level / 2, 1.0], dims="channel", coords={"channel": ["channel_1", "channel_2"]}
    ).broadcast_like(result.budgets)
    bounds = xr.concat([xr.zeros_like(upper), upper], dim="bound").assign_coords(
        bound=["lower", "upper"]
    )
    with pytest.warns(UserWarning, match="every breakpoint is above") as record:
        optimizer.allocate_budget(
            total_budget=1.0, budget_bounds=bounds, return_if_fail=True
        )
    message = next(
        str(w.message) for w in record if "every breakpoint" in str(w.message)
    )
    first_capped = next(cell for cell in media.flat_labels() if "channel_1" in cell)
    assert f"{first_capped} (breakpoint" in message
