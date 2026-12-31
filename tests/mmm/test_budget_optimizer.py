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
import ast
import inspect
import warnings
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from pydantic import ValidationError
from pytensor.compile import UnusedInputError
from pytensor.graph.traversal import ancestors
from scipy.optimize import OptimizeResult
from xarray import DataArray

import pymc_marketing.mmm.budget_optimizer as budget_optimizer_module
import pymc_marketing.mmm.price_schedule as price_schedule_module
from pymc_marketing.mmm import MMM, WindowLayout
from pymc_marketing.mmm.additive_effect import MuEffect
from pymc_marketing.mmm.budget_optimizer import (
    BudgetOptimizationResult,
    BudgetOptimizer,
    CustomModelWrapper,
    MinimizeException,
    optimizer_xarray_builder,
)
from pymc_marketing.mmm.components.adstock import GeometricAdstock
from pymc_marketing.mmm.components.saturation import LogisticSaturation
from pymc_marketing.mmm.constraints import Constraint, build_default_sum_constraint
from pymc_marketing.mmm.optimization_variables import FLAT_DIM
from pymc_marketing.mmm.price_response import (
    PriceResponse,
    ResolvedPriceResponse,
    TieredPriceResponse,
)
from pymc_marketing.mmm.price_schedule import (
    BreakpointSettler,
    entries_leaving_breakpoints,
)
from pymc_marketing.mmm.utility import (
    _check_samples_dimensionality,
    diversification_ratio,
)
from pymc_marketing.pytensor_utils import ConditionedModel


@pytest.fixture(scope="module")
def dummy_df():
    n = 10
    df = pd.DataFrame(
        data={
            "date_week": pd.date_range(start=pd.Timestamp.today(), periods=n, freq="W"),
            "channel_1": np.linspace(0, 1, num=n),
            "channel_2": np.linspace(0, 1, num=n),
            "event_1": np.concatenate([np.zeros(n - 1), [1]]),
            "event_2": np.concatenate([[1], np.zeros(n - 1)]),
            "t": range(n),
        }
    )

    y = pd.Series(np.ones(n), name="y")

    df_kwargs = {
        "date_column": "date_week",
        "channel_columns": ["channel_1", "channel_2"],
        "control_columns": ["event_1", "event_2", "t"],
    }

    return df_kwargs, df, y


@pytest.fixture(scope="module")
def dummy_idata(dummy_df) -> xr.DataTree:
    df_kwargs, _df, _y = dummy_df

    channels = df_kwargs["channel_columns"]
    chain_coord = [0, 1]
    draw_coord = [0, 1]
    date_coord = [0, 1]

    return xr.DataTree.from_dict(
        {
            "/posterior": xr.Dataset(
                {
                    "saturation_lam": xr.DataArray(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]],
                        dims=["chain", "draw", "channel"],
                        coords={
                            "chain": chain_coord,
                            "draw": draw_coord,
                            "channel": channels,
                        },
                    ),
                    "saturation_beta": xr.DataArray(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]],
                        dims=["chain", "draw", "channel"],
                        coords={
                            "chain": chain_coord,
                            "draw": draw_coord,
                            "channel": channels,
                        },
                    ),
                    "adstock_alpha": xr.DataArray(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]],
                        dims=["chain", "draw", "channel"],
                        coords={
                            "chain": chain_coord,
                            "draw": draw_coord,
                            "channel": channels,
                        },
                    ),
                    "channel_contribution": xr.DataArray(
                        np.array(
                            [
                                [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                                [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                            ]
                        ),
                        dims=["chain", "draw", "channel", "date"],
                        coords={
                            "chain": chain_coord,
                            "draw": draw_coord,
                            "channel": channels,
                            "date": date_coord,
                        },
                    ),
                }
            ),
        }
    )


@pytest.fixture(scope="module")
def mmm_wrapper(dummy_df, dummy_idata) -> CustomModelWrapper:
    """Build an MMM, then wrap it for the BudgetOptimizer protocol."""
    df_kwargs, X_dummy, y_dummy = dummy_df
    mmm = MMM(
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        **df_kwargs,
    )
    mmm.build_model(X=X_dummy, y=y_dummy)
    return CustomModelWrapper(
        base_model=mmm.model,
        idata=dummy_idata,
        channels=df_kwargs["channel_columns"],
    )


@pytest.mark.parametrize(
    argnames="total_budget, budget_bounds, x0, parameters, minimize_kwargs, expected_optimal, expected_response",
    argvalues=[
        (
            100,
            None,
            None,
            {
                "saturation_params": {
                    "lam": np.array(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]
                    ),  # dims: chain, draw, channel
                    "beta": np.array(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]]
                    ),  # dims: chain, draw, channel
                },
                "adstock_params": {
                    "alpha": np.array(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]]
                    )  # dims: chain, draw, channel
                },
                "channel_contribution": np.array(
                    [
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                    ]
                ),  # dims: chain, draw, channel, date
            },
            None,
            {"channel_1": 58.97600120944057, "channel_2": 41.02399879055943},
            44.94,
        ),
        # set x0 manually
        (
            100,
            None,
            np.array([50, 50]),
            {
                "saturation_params": {
                    "lam": np.array(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]
                    ),  # dims: chain, draw, channel
                    "beta": np.array(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]]
                    ),  # dims: chain, draw, channel
                },
                "adstock_params": {
                    "alpha": np.array(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]]
                    )  # dims: chain, draw, channel
                },
                "channel_contribution": np.array(
                    [
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                    ]
                ),  # dims: chain, draw, channel, date
            },
            None,
            {"channel_1": 58.97600120944057, "channel_2": 41.02399879055943},
            44.94,
        ),
        # custom minimize kwargs
        (
            100,
            optimizer_xarray_builder(
                np.array([[0, 50], [0, 50]]),
                channel=["channel_1", "channel_2"],
                bound=["lower", "upper"],
            ),
            None,
            {
                "saturation_params": {
                    "lam": np.array(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]
                    ),  # dims: chain, draw, channel
                    "beta": np.array(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]]
                    ),  # dims: chain, draw, channel
                },
                "adstock_params": {
                    "alpha": np.array(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]]
                    )  # dims: chain, draw, channel
                },
                "channel_contribution": np.array(
                    [
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                    ]
                ),  # dims: chain, draw, channel, date
            },
            {
                "method": "SLSQP",
                "options": {"ftol": 1e-8, "maxiter": 1_002},
            },
            {"channel_1": 50.0, "channel_2": 50.0},
            44.92,
        ),
        # Zero budget case
        (
            0,
            optimizer_xarray_builder(
                np.array([[0, 50], [0, 50]]),
                channel=["channel_1", "channel_2"],
                bound=["lower", "upper"],
            ),
            None,
            {
                "saturation_params": {
                    "lam": np.array(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]
                    ),  # dims: chain, draw, channel
                    "beta": np.array(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]]
                    ),  # dims: chain, draw, channel
                },
                "adstock_params": {
                    "alpha": np.array(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]]
                    )  # dims: chain, draw, channel
                },
                "channels": ["channel_1", "channel_2"],
                "channel_contribution": np.array(
                    [
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                        [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
                    ]
                ),  # dims: chain, draw, channel, date
            },
            None,
            {"channel_1": 0.0, "channel_2": 0.0},
            0.0,
        ),
    ],
    ids=[
        "default_minimizer_kwargs",
        "manually_set_x0",
        "custom_minimizer_kwargs",
        "zero_total_budget",
    ],
)
def test_allocate_budget(
    total_budget,
    budget_bounds,
    x0,
    parameters,
    minimize_kwargs,
    expected_optimal,
    expected_response,
    mmm_wrapper,
):
    """Regression test for the post-migration optimization target.

    The old MMM tests optimized ``total_contribution`` (scaled and including
    non-media effects such as intercept). The multidimensional path now
    optimizes ``total_media_contribution_original_scale`` (media-only, original
    units), so the expected allocation/response values intentionally differ.
    """
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    # Allocate Budget
    optimal_budgets, optimization_res = optimizer.allocate_budget(
        total_budget=total_budget,
        budget_bounds=budget_bounds,
        x0=x0,
        minimize_kwargs=minimize_kwargs,
    )

    # Assert Results
    assert optimal_budgets.to_dataframe(name="_").to_dict()["_"] == pytest.approx(
        expected_optimal, abs=1e-12
    )
    assert -optimization_res.fun == pytest.approx(expected_response, abs=1e-2, rel=1e-2)


def test_a_reordered_idata_matches_the_plain_one(mmm_wrapper, dummy_idata):
    """A posterior stored in another channel order scores the same plan.

    The graphs read draws by position in the model's coord order, so an
    optimizer built from a reordered posterior must match one built from the
    plain one.
    """
    reordered_idata = xr.DataTree.from_dict(
        {"/posterior": dummy_idata["/posterior"].to_dataset().isel(channel=[1, 0])}
    )
    reordered_wrapper = CustomModelWrapper(
        base_model=mmm_wrapper.base_model,
        idata=reordered_idata,
        channels=mmm_wrapper.channel_columns,
    )

    def build(wrapper):
        return BudgetOptimizer(
            model=wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

    plan = xr.DataArray(
        [30.0, 70.0],
        dims="channel",
        coords={"channel": list(mmm_wrapper.channel_columns)},
    )
    plain = build(mmm_wrapper).evaluate_plan(plan).objective
    reordered = build(reordered_wrapper).evaluate_plan(plan).objective

    np.testing.assert_allclose(reordered, plain, rtol=1e-12)


def test_budget_optimizer_clear_error_on_missing_response_variable(mmm_wrapper):
    """An unknown ``response_variable`` must raise a clear error listing the
    posterior variables available on the wrapped model."""
    with pytest.raises(ValueError, match=r"response_variable.*does_not_exist"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=4,
            response_variable="does_not_exist",
        )


def test_non_empty_constraints_skips_default(mmm_wrapper):
    """A non-empty ``constraints`` means the caller is in charge: no default."""
    custom = [
        Constraint(
            key="cap",
            constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
                budgets_sym.sum() - total_budget_sym
            ),
            constraint_type="eq",
        )
    ]
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        response_variable="total_media_contribution_original_scale",
        constraints=custom,
    )
    assert "default" not in optimizer._constraints
    assert "cap" in optimizer._constraints


def test_constraint_instance_round_trips_into_constraints(mmm_wrapper):
    """A ``Constraint`` passed via ``constraints`` lands in ``_constraints`` by key."""
    cap = Constraint(
        key="cap",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            budgets_sym.sum() - total_budget_sym
        ),
        constraint_type="ineq",
    )
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        response_variable="total_media_contribution_original_scale",
        constraints=[cap],
    )
    # Stored object is the same instance, not a copy.
    assert optimizer._constraints["cap"] is cap


def test_constraints_empty_list_matches_default(mmm_wrapper):
    """An explicit empty list behaves like the default empty tuple."""
    opt_default = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        response_variable="total_media_contribution_original_scale",
    )
    opt_empty_list = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        response_variable="total_media_contribution_original_scale",
        constraints=[],
    )
    assert (
        set(opt_default._constraints) == set(opt_empty_list._constraints) == {"default"}
    )


def test_set_constraints_is_reentrant(mmm_wrapper):
    """Re-calling ``set_constraints`` clears prior state and recompiles."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        response_variable="total_media_contribution_original_scale",
    )
    assert set(optimizer._constraints) == {"default"}

    cap = Constraint(
        key="cap",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            budgets_sym.sum() - total_budget_sym
        ),
        constraint_type="ineq",
    )
    optimizer.set_constraints([cap])

    # Old "default" is gone, only the new constraint remains, recompiled.
    assert set(optimizer._constraints) == {"cap"}
    assert len(optimizer._compiled_constraints) == 1


def test_duplicate_constraint_keys_raise(mmm_wrapper):
    """Two constraints sharing a key must raise, not silently clobber."""
    fun = lambda budgets_sym, total_budget_sym, optimizer: budgets_sym.sum()  # noqa: E731
    dup = [
        Constraint(key="cap", constraint_fun=fun, constraint_type="ineq"),
        Constraint(key="cap", constraint_fun=fun, constraint_type="ineq"),
    ]
    with pytest.raises(ValueError, match="Duplicate constraint key"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=4,
            response_variable="total_media_contribution_original_scale",
            constraints=dup,
        )


@patch("pymc_marketing.mmm.budget_optimizer.minimize")
def test_allocate_budget_custom_minimize_args(
    minimize_mock,
    mmm_wrapper,
) -> None:
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    total_budget = 100
    budget_bounds = {"channel_1": (0.0, 50.0), "channel_2": (0.0, 50.0)}
    minimize_kwargs = {
        "method": "SLSQP",
        "options": {"ftol": 1e-8, "maxiter": 1_002},
    }

    # The mocked minimize returns a Mock result.x, which fails the optimization
    # variables' shape validation when unpacking -- after minimize was called.
    with pytest.raises(ValueError, match=r"expected shape"):
        optimizer.allocate_budget(
            total_budget, budget_bounds, minimize_kwargs=minimize_kwargs
        )

    kwargs = minimize_mock.call_args_list[0].kwargs

    np.testing.assert_array_equal(actual=kwargs["x0"], desired=np.array([50.0, 50.0]))
    assert kwargs["bounds"] == [(0.0, 50.0), (0.0, 50.0)]
    assert kwargs["method"] == minimize_kwargs["method"]
    assert kwargs["options"] == minimize_kwargs["options"]


@patch("pymc_marketing.mmm.budget_optimizer.minimize")
def test_allocate_budget_partial_options_keep_default_maxiter(
    minimize_mock,
    mmm_wrapper,
) -> None:
    """Setting only ``ftol`` in ``options`` keeps the default iteration limit.

    Without it, SLSQP falls back to SciPy's limit of 100 iterations.
    """
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    # The mocked minimize returns a Mock result.x, which fails the optimization
    # variables' shape validation when unpacking -- after minimize was called.
    with pytest.raises(ValueError, match=r"expected shape"):
        optimizer.allocate_budget(
            total_budget=100,
            budget_bounds={"channel_1": (0.0, 50.0), "channel_2": (0.0, 50.0)},
            minimize_kwargs={"options": {"ftol": 1e-6}},
        )

    options = minimize_mock.call_args.kwargs["options"]
    assert options["ftol"] == 1e-6
    assert (
        options.get("maxiter")
        == BudgetOptimizer.DEFAULT_MINIMIZE_KWARGS["options"]["maxiter"]
    )


@patch("pymc_marketing.mmm.budget_optimizer.minimize")
def test_allocate_budget_tol_replaces_the_default_ftol(
    minimize_mock,
    mmm_wrapper,
) -> None:
    """A top-level ``tol`` reaches SLSQP instead of the default ``ftol``.

    SciPy maps ``tol`` to ``ftol`` only when ``options`` has no ``ftol``.
    """
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    with pytest.raises(ValueError, match=r"expected shape"):
        optimizer.allocate_budget(
            total_budget=100,
            budget_bounds={"channel_1": (0.0, 50.0), "channel_2": (0.0, 50.0)},
            minimize_kwargs={"tol": 1e-6},
        )

    kwargs = minimize_mock.call_args.kwargs
    assert kwargs["tol"] == 1e-6
    assert "ftol" not in kwargs["options"]
    assert (
        kwargs["options"]["maxiter"]
        == BudgetOptimizer.DEFAULT_MINIMIZE_KWARGS["options"]["maxiter"]
    )


@pytest.mark.filterwarnings("ignore:delta_grad == 0.0:UserWarning")
def test_allocate_budget_with_another_scipy_method(mmm_wrapper):
    """Choosing another SciPy method does not inherit SLSQP-only default options.

    ``trust-constr`` takes no ``ftol`` option, so passing only ``method``
    must still run with that method's own defaults.
    """
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    budget_bounds = {"channel_1": (0.0, 10.0), "channel_2": (0.0, 10.0)}

    reference = optimizer.allocate_budget(
        total_budget=10.0, budget_bounds=budget_bounds
    )
    result = optimizer.allocate_budget(
        total_budget=10.0,
        budget_bounds=budget_bounds,
        minimize_kwargs={"method": "trust-constr"},
    )

    assert result.scipy_result.success
    np.testing.assert_allclose(
        result.budgets.values, reference.budgets.values, atol=1e-3
    )


@pytest.mark.parametrize(
    "total_budget, budget_bounds, parameters, constraints",
    [
        (
            100,
            optimizer_xarray_builder(
                np.array([[0, 50], [0, 50]]),
                channel=["channel_1", "channel_2"],
                bound=["lower", "upper"],
            ),
            {
                "saturation_params": {
                    "lam": np.array(
                        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]
                    ),  # dims: chain, draw, channel
                    "beta": np.array(
                        [[[0.5, 1.0], [0.5, 1.0]], [[0.5, 1.0], [0.5, 1.0]]]
                    ),  # dims: chain, draw, channel
                },
                "adstock_params": {
                    "alpha": np.array(
                        [[[0.5, 0.7], [0.5, 0.7]], [[0.5, 0.7], [0.5, 0.7]]]
                    )  # dims: chain, draw, channel
                },
                "channels": ["channel_1", "channel_2"],
            },
            # New-style custom constraint: channel_1 must be >= 60, which is infeasible
            [
                Constraint(
                    key="channel_1_min_constraint",
                    constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
                        budgets_sym[0] - 60
                    ),
                    constraint_type="ineq",
                ),
            ],
        ),
    ],
)
def test_allocate_budget_infeasible_constraints(
    total_budget,
    budget_bounds,
    parameters,
    constraints,
    mmm_wrapper,
):
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        response_variable="total_media_contribution_original_scale",
        constraints=constraints,
        num_periods=30,
    )

    with pytest.raises(MinimizeException, match=r"Optimization failed"):
        optimizer.allocate_budget(total_budget, budget_bounds)


def mean_response_eq_constraint_fun(
    budgets_sym, total_budget_sym, optimizer, target_response
):
    """
    Enforces mean_response(budgets_sym) = target_response,
    i.e. returns (mean_resp - target_response).
    """
    resp_dist = optimizer.extract_response_distribution(
        "total_media_contribution_original_scale"
    )
    mean_resp = _check_samples_dimensionality(resp_dist).mean()
    return mean_resp - target_response


def minimize_budget_utility(samples, budgets):
    """
    A trivial "utility" that just tries to minimize total budget.
    Since the BudgetOptimizer by default *maximizes* the utility,
    we use the negative sign to effectively force minimization.
    """
    return -budgets.sum()


@pytest.mark.parametrize(
    "total_budget,target_response",
    [
        (10, 5.0),
    ],
    ids=["budget=10->resp=5"],
)
def test_allocate_budget_custom_response_constraint(
    mmm_wrapper,
    total_budget,
    target_response,
):
    """
    Checks that a custom constraint can enforce the model's mean response
    to equal a target value, while we minimize the total budget usage.
    """

    def constraint_wrapper(budgets_sym, total_budget_sym, optimizer):
        return mean_response_eq_constraint_fun(
            budgets_sym, total_budget_sym, optimizer, target_response
        )

    constraints = [
        Constraint(
            key="target_response_constraint",
            constraint_fun=constraint_wrapper,
            constraint_type="eq",
        )
    ]

    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        response_variable="total_media_contribution_original_scale",
        utility_function=minimize_budget_utility,
        constraints=constraints,
        num_periods=30,
    )

    _allocation, res = optimizer.allocate_budget(
        total_budget=total_budget,
        budget_bounds=None,
    )

    resp_dist_sym = optimizer.extract_response_distribution(
        "total_media_contribution_original_scale"
    )
    resp_mean_sym = _check_samples_dimensionality(resp_dist_sym).mean()
    test_fn = pytensor.function([optimizer._budgets_flat], resp_mean_sym)
    final_resp = test_fn(res.x)

    np.testing.assert_allclose(final_resp, target_response, rtol=1e-2)


@pytest.mark.parametrize(
    "callback, total_budget",
    [
        # Basic cases
        (False, 100),  # Default behavior - no callback
        (True, 100),  # With callback
    ],
    ids=[
        "default_no_callback",
        "basic_with_callback",
    ],
)
def test_callback_functionality_parametrized(
    mmm_wrapper,
    callback,
    total_budget,
):
    """Test callback functionality with various parameter combinations."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    result = optimizer.allocate_budget(
        total_budget=total_budget,
        callback=callback,
    )

    # The result always unpacks to two elements regardless of callback
    assert isinstance(result, BudgetOptimizationResult)
    assert len(list(result)) == 2

    if callback:
        optimal_budgets, opt_result = result
        callback_info = result.callback_info

        # Verify callback info structure
        assert isinstance(callback_info, list)
        assert len(callback_info) > 0

        # Check first iteration
        first_iter = callback_info[0]
        assert "x" in first_iter
        assert "fun" in first_iter
        assert "jac" in first_iter

        # Check data types
        assert isinstance(first_iter["x"], np.ndarray)
        assert isinstance(first_iter["fun"], float | np.float64 | np.float32)
        assert isinstance(first_iter["jac"], np.ndarray)

        # Check dimensions
        assert first_iter["x"].shape == first_iter["jac"].shape

        # Check constraints (default constraint should be present)
        assert "constraint_info" in first_iter
        assert [c["key"] for c in first_iter["constraint_info"]] == ["default"]
        assert set(result.constraint_history) == {"default"}
        assert len(result.constraint_history["default"]) == len(callback_info)

        # Verify all iterations have same structure
        for iter_info in callback_info:
            assert set(iter_info.keys()) == set(first_iter.keys())

    else:
        # Unpack without callback
        optimal_budgets, opt_result = result
        assert result.callback_info is None
        assert result.constraint_history == {}

    # Common checks
    assert isinstance(optimal_budgets, xr.DataArray)
    assert hasattr(opt_result, "x")
    assert hasattr(opt_result, "success")

    # Check budget allocation sums to total
    assert np.abs(optimal_budgets.sum().item() - total_budget) < 1e-3


def test_constraint_history_keyed_by_constraint(mmm_wrapper):
    """Constraint diagnostics can be read by key instead of by position.

    The custom floor is never active (the equality pins the sum at the total
    budget), so this checks the keying, not the solver: every key is present,
    every key has one entry per iteration, and each entry is the same object
    as its positional counterpart.
    """

    def spend_floor(budgets_sym, total_budget_sym, optimizer):
        return budgets_sym.sum() - 10.0

    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
        constraints=[
            Constraint(
                key="spend_floor",
                constraint_type="ineq",
                constraint_fun=spend_floor,
            ),
            build_default_sum_constraint(),
        ],
    )
    result = optimizer.allocate_budget(total_budget=100.0, callback=True)

    history = result.constraint_history
    assert set(history) == {"spend_floor", "default"}
    for key, entries in history.items():
        assert len(entries) == len(result.callback_info)
        assert all(entry["key"] == key for entry in entries)

    # Regrouped entries are the same objects as the positional ones, found
    # by key rather than by the compile order this view exists to hide.
    last_iter = {
        info["key"]: info for info in result.callback_info[-1]["constraint_info"]
    }
    assert history["spend_floor"][-1] is last_iter["spend_floor"]
    assert history["default"][-1] is last_iter["default"]
    assert history["spend_floor"][-1]["type"] == "ineq"
    assert history["default"][-1]["type"] == "eq"
    assert np.isclose(history["default"][-1]["value"], 0.0, atol=1e-6)


def test_diversification_ratio_through_optimizer(mmm_wrapper):
    """The docstring recipe runs through BudgetOptimizer and actually optimizes.

    The utility sees the response as ``(sample, date, channel)``; reducing
    over ``date`` gives the ``(sample, channel)`` shape the ratio needs.

    ``total_budget=10`` is deliberate: at 100 the fixture's saturation is so
    flat that the gradient at the equal split is already within SLSQP's
    tolerance, and the solver stops at the initial guess, which every
    assertion here would then satisfy for free.
    """
    total_budget = 10.0
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="channel_contribution",
        utility_function=lambda samples, budgets: diversification_ratio(
            samples.sum(dim="date"), budgets
        ),
    )
    result = optimizer.allocate_budget(total_budget=total_budget)

    assert result.scipy_result.success
    assert np.isfinite(result.scipy_result.fun)
    np.testing.assert_allclose(result.budgets.sum(), total_budget, atol=1e-3)

    # The solution is not the initial guess (the equal split), and the
    # utility there is genuinely higher than at the initial guess.
    x0 = xr.full_like(result.budgets, total_budget / result.budgets.size)
    assert not np.allclose(result.budgets.values, x0.values)
    assert result.scipy_result.fun < optimizer.evaluate_plan(x0).objective
    # The objective is the negated utility, and DR is bounded below by 1.
    assert -result.scipy_result.fun >= 1.0 - 1e-6


def test_allocate_budget_result_object(mmm_wrapper):
    """allocate_budget returns a BudgetOptimizationResult with stable attributes."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    result = optimizer.allocate_budget(total_budget=100)

    assert isinstance(result, BudgetOptimizationResult)
    assert isinstance(result.budgets, xr.DataArray)
    assert hasattr(result.scipy_result, "x")
    assert result.optimized_vars == {}
    assert result.callback_info is None

    # Iteration contract: exactly (budgets, scipy_result)
    unpacked = list(result)
    assert len(unpacked) == 2
    assert unpacked[0] is result.budgets
    assert unpacked[1] is result.scipy_result


class TestEvaluatePlan:
    """Scoring a labelled plan through the public API.

    The compiled objective is the same callable SLSQP is handed; what this
    class pins is the contract around it -- which sign each output carries,
    what the gradient is labelled with, and which inputs are refused.
    """

    CHANNELS = ("channel_1", "channel_2")

    def _optimizer(self, mmm_wrapper, **kwargs):
        kwargs.setdefault(
            "response_variable", "total_media_contribution_original_scale"
        )
        return BudgetOptimizer(model=mmm_wrapper, num_periods=30, **kwargs)

    def _plan(self, *values):
        return xr.DataArray(
            list(values), dims=["channel"], coords={"channel": list(self.CHANNELS)}
        )

    def test_objective_is_the_value_the_solver_minimises(self, mmm_wrapper):
        """`objective` is on the solver's scale, so the two are comparable.

        Pinned against `scipy_result.fun` rather than against a recomputed
        number: if the method ever returned the utility under this name, an
        optimum would compare unequal to itself.
        """
        optimizer = self._optimizer(mmm_wrapper)
        result = optimizer.allocate_budget(total_budget=100)

        evaluation = optimizer.evaluate_plan(result.budgets)

        np.testing.assert_allclose(
            evaluation.objective, result.scipy_result.fun, rtol=1e-9
        )
        np.testing.assert_allclose(
            evaluation.utility, -result.scipy_result.fun, rtol=1e-9
        )

    def test_gradient_is_labelled_and_packs_back(self, mmm_wrapper):
        """The gradient comes back on the decision variables' own labels.

        Repacking it reproduces the flat gradient the solver is handed, which
        is what makes the labelled form usable for a decomposition: nothing was
        reordered or dropped on the way out.
        """
        optimizer = self._optimizer(mmm_wrapper)
        plan = self._plan(30.0, 70.0)

        evaluation = optimizer.evaluate_plan(plan)

        gradient = evaluation.objective_gradient
        assert set(gradient) == {"channel_data"}
        assert gradient["channel_data"].dims == ("channel",)
        _, flat_gradient = optimizer._objective_and_grad(
            optimizer.optimization_variables.pack(plan)
        )
        np.testing.assert_array_equal(
            optimizer.optimization_variables.pack(gradient), flat_gradient
        )
        np.testing.assert_array_equal(
            optimizer.optimization_variables.pack(evaluation.utility_gradient),
            -flat_gradient,
        )

    def test_a_raw_array_is_refused(self, mmm_wrapper):
        """A raw vector is refused because a short one would not be.

        The compiled objective runs with `trust_input=True`: a length-1 vector
        for a two-cell decision space broadcasts and returns the objective of a
        different plan, with no error. Labels make that unrepresentable.
        """
        optimizer = self._optimizer(mmm_wrapper)

        with pytest.raises(TypeError, match="labelled plan"):
            optimizer.evaluate_plan(np.array([30.0, 70.0]))

    def test_a_plan_naming_an_unknown_channel_is_refused(self, mmm_wrapper):
        """An extra channel must not be dropped on the way in.

        `reindex` removes a label the model does not have and leaves no NaN
        behind, so the plan would be scored -- objective, gradient and, if the
        budget happened to match the retained channels, feasibility -- as
        though that spend were not in it. The caller would get a plausible
        answer to a question they did not ask.
        """
        optimizer = self._optimizer(mmm_wrapper)
        plan = xr.DataArray(
            [30.0, 70.0, 999.0],
            dims=["channel"],
            coords={"channel": [*self.CHANNELS, "legacy_print"]},
        )

        # The dangerous one: the retained cells sum to exactly the budget, so
        # a plan that actually spends 1099 would have been reported feasible
        # at 100 once the extra channel was dropped.
        with pytest.raises(ValueError, match="coordinates the model does not have"):
            optimizer.evaluate_plan(plan, total_budget=100.0)

        with pytest.raises(ValueError, match="coordinates the model does not have"):
            optimizer.evaluate_plan(plan)

        with pytest.raises(ValueError, match="coordinates the model does not have"):
            optimizer.evaluate_response_distribution(plan)

    def test_a_plan_without_coordinate_labels_is_refused(self, mmm_wrapper):
        """Dims alone are not labels, and the difference is silent.

        `reindex` has nothing to align an unlabelled dim by, so it stamps the
        model's coordinates onto the values in the order they arrive. The same
        two numbers written channel-first and channel-last would then score as
        two different plans, through an API whose whole premise is that plans
        are labelled.
        """
        optimizer = self._optimizer(mmm_wrapper)
        coordless = xr.DataArray([30.0, 70.0], dims=["channel"])

        with pytest.raises(ValueError, match="carry no coordinates"):
            optimizer.evaluate_plan(coordless)

        with pytest.raises(ValueError, match="carry no coordinates"):
            optimizer.evaluate_response_distribution(coordless)

        with pytest.raises(ValueError, match="carry no coordinates"):
            optimizer.delivery_reports(coordless)

        # Named entries say which one is at fault, since a mapping may carry
        # several and only one of them be unlabelled.
        with pytest.raises(ValueError, match="'channel_data'"):
            optimizer.evaluate_plan({"channel_data": coordless})

    def test_a_positional_warm_start_still_works(self, mmm_wrapper):
        """The check belongs to the public plan API, not to packing.

        `allocate_budget` has always taken a positional `x0`, and a warm start
        is not a plan being scored: nothing is reported about it, so there is
        no wrong answer to hand back. Pinned so the tightening above cannot
        creep down into `MediaVariable.pack`.
        """
        optimizer = self._optimizer(mmm_wrapper)

        result = optimizer.allocate_budget(
            total_budget=100,
            budget_bounds={channel: (0, 100) for channel in self.CHANNELS},
            x0=xr.DataArray([30.0, 70.0], dims=["channel"]),
        )

        assert result.scipy_result.success

    def test_a_plan_missing_an_optimized_cell_is_refused(self, mmm_wrapper):
        """A plan that does not price every optimized cell is an error, not a guess."""
        optimizer = self._optimizer(mmm_wrapper)
        partial = xr.DataArray(
            [30.0], dims=["channel"], coords={"channel": ["channel_1"]}
        )

        with pytest.raises(ValueError, match="values missing"):
            optimizer.evaluate_plan(partial)

    def test_constraint_residuals_require_a_total_budget(self, mmm_wrapper):
        """Residuals are measured against the named budget, not ambient state.

        `_total_budget` is a shared variable holding 0.0 until the first
        `allocate_budget`, so a residual read off whatever it happens to hold
        would call a feasible plan infeasible by the whole budget, depending on
        call history the caller cannot see.
        """
        optimizer = self._optimizer(mmm_wrapper)
        plan = self._plan(30.0, 70.0)

        assert optimizer.evaluate_plan(plan).constraint_residuals is None

        residuals = optimizer.evaluate_plan(
            plan, total_budget=100.0
        ).constraint_residuals

        assert residuals["default"]["constraint_type"] == "eq"
        np.testing.assert_allclose(residuals["default"]["value"], 0.0, atol=1e-9)

    def test_measuring_constraints_leaves_the_shared_total_budget_alone(
        self, mmm_wrapper
    ):
        """Scoring a plan must not redefine the budget for later readers."""
        optimizer = self._optimizer(mmm_wrapper)
        optimizer.allocate_budget(total_budget=100)

        optimizer.evaluate_plan(self._plan(10.0, 10.0), total_budget=20.0)

        assert float(optimizer._total_budget.get_value()) == 100.0

    def test_feasible_reads_the_constraint_type(self, mmm_wrapper):
        """An equality is feasible near zero; an inequality is feasible from zero up."""
        optimizer = self._optimizer(mmm_wrapper)
        optimizer.set_constraints(
            [
                build_default_sum_constraint("default"),
                Constraint(
                    key="channel_1_floor",
                    constraint_type="ineq",
                    constraint_fun=lambda budgets, total, opt: (
                        opt.optimization_variables.variable_slice("channel_data").isel(
                            {FLAT_DIM: 0}
                        )
                        - 40.0
                    ),
                ),
            ]
        )

        on_budget_below_floor = self._plan(30.0, 70.0)
        on_budget_above_floor = self._plan(60.0, 40.0)
        over_budget = self._plan(60.0, 60.0)

        assert not optimizer.evaluate_plan(
            on_budget_below_floor, total_budget=100.0
        ).feasible()
        assert optimizer.evaluate_plan(
            on_budget_above_floor, total_budget=100.0
        ).feasible()
        assert not optimizer.evaluate_plan(over_budget, total_budget=100.0).feasible()

    def test_feasible_without_residuals_says_what_is_missing(self, mmm_wrapper):
        """Feasibility is undefined without the budget the constraints use."""
        optimizer = self._optimizer(mmm_wrapper)

        with pytest.raises(ValueError, match="total_budget"):
            optimizer.evaluate_plan(self._plan(30.0, 70.0)).feasible()

    def test_the_shared_budget_is_restored_when_a_constraint_raises(self, mmm_wrapper):
        """The restore is a `finally`, so a failed measurement must not leak either.

        The happy path is covered above; this is the path the `finally` exists
        for. A constraint that raises would otherwise leave the optimizer
        holding a budget nobody asked for, and the next `feasible()` or
        `callback=True` run would measure against it.
        """
        optimizer = self._optimizer(mmm_wrapper)
        optimizer.allocate_budget(total_budget=100)

        def explode(_x):
            raise RuntimeError("constraint blew up")

        optimizer._compiled_constraints[0]["fun"] = explode

        with pytest.raises(RuntimeError, match="constraint blew up"):
            optimizer.evaluate_plan(self._plan(10.0, 10.0), total_budget=20.0)

        assert float(optimizer._total_budget.get_value()) == 100.0


class TestEvaluateResponseDistribution:
    """The posterior response under a plan, not its reduction to a utility."""

    def _plan(self):
        return xr.DataArray(
            [30.0, 70.0],
            dims=["channel"],
            coords={"channel": ["channel_1", "channel_2"]},
        )

    def test_it_is_the_extracted_graph_evaluated_at_the_plan(self, mmm_wrapper):
        """The public evaluation is the graph a caller would compile by hand."""
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )
        plan = self._plan()

        response = optimizer.evaluate_response_distribution(plan)

        graph = optimizer.extract_response_distribution(
            "total_media_contribution_original_scale"
        )
        expected = pytensor.function(
            [optimizer.optimization_variables.flat], graph.values
        )(optimizer.optimization_variables.pack(plan))
        assert isinstance(response, xr.DataArray)
        assert response.dims == ("sample",)
        np.testing.assert_allclose(response.to_numpy(), expected)

    def test_it_follows_set_posterior(self, mmm_wrapper, dummy_idata):
        """A cached response function must not outlive the posterior it was compiled on.

        The first `set_posterior` moves the draws from constants into shared
        variables and recompiles; a function compiled before that still holds
        the construction-time draws, and would keep reporting them silently.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )
        plan = self._plan()
        before = optimizer.evaluate_response_distribution(plan)

        doubled = dummy_idata.copy()
        doubled["posterior"]["saturation_beta"] = (
            doubled["posterior"]["saturation_beta"] * 2
        )
        optimizer.set_posterior(doubled)

        after = optimizer.evaluate_response_distribution(plan)
        assert not np.allclose(after.to_numpy(), before.to_numpy())

    @pytest.mark.parametrize(
        "variable",
        [
            "total_media_contribution_original_scale",
            "channel_contribution",
        ],
        ids=["objective-response", "ad-hoc"],
    )
    def test_a_later_rebind_reuses_the_objective_and_ad_hoc_functions(
        self, mmm_wrapper, dummy_idata, variable
    ):
        """After the first rebind, a draw swap reuses every response function.

        The objective's own response and an ad-hoc response compiled after the
        switch both read the shared draws of the optimizer's conditioned model.
        Both follow a later ``set_posterior`` without recompiling, and both
        report the newer draws.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )
        plan = self._plan()
        posterior = dummy_idata["posterior"].to_dataset()

        optimizer.set_posterior(_scaled(posterior, 2.0))
        before = optimizer.evaluate_response_distribution(plan, variable)
        compiled = optimizer._response_functions[variable][0]

        optimizer.set_posterior(_scaled(posterior, 4.0))
        after = optimizer.evaluate_response_distribution(plan, variable)

        assert optimizer._response_functions[variable][0] is compiled
        assert not np.allclose(after.to_numpy(), before.to_numpy())

    def test_a_raw_array_is_refused_here_too(self, mmm_wrapper):
        """The two sibling methods agree on their own contract.

        A correctly sized array packs without complaint, so the only thing
        standing between a caller and another plan's posterior -- built in
        coordinate order rather than flat order -- is this guard.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

        with pytest.raises(TypeError, match="labelled plan"):
            optimizer.evaluate_response_distribution(np.array([30.0, 70.0]))

    def test_a_non_default_variable_comes_back_labelled(self, mmm_wrapper):
        """A per-channel response is labelled with the model's own coords.

        The compiled function returns a bare array, so without the coords a
        caller selecting `channel="channel_2"` would be reading position 1 and
        hoping.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

        response = optimizer.evaluate_response_distribution(
            self._plan(), "channel_contribution"
        )

        assert set(response.dims) == {"sample", "date", "channel"}
        assert list(response.coords["channel"].values) == ["channel_1", "channel_2"]
        # Spending only on channel_1 leaves channel_2's contribution at zero,
        # which is what makes the labels worth checking.
        one_channel = optimizer.evaluate_response_distribution(
            xr.DataArray(
                [100.0, 0.0],
                dims=["channel"],
                coords={"channel": ["channel_1", "channel_2"]},
            ),
            "channel_contribution",
        )
        assert float(one_channel.sel(channel="channel_2").sum()) == 0.0
        assert float(one_channel.sel(channel="channel_1").sum()) > 0.0

    def test_a_response_the_plan_cannot_reach_warns_but_still_evaluates(
        self, mmm_wrapper
    ):
        """A plan-independent quantity is answered, and the caller is told once.

        The decision vector is an unused input of that graph, and compiling
        with PyTensor's default `on_unused_input` would refuse it outright
        rather than return the plan-independent value. Answering it silently
        is the other failure: a media quantity wired to its own copy of the
        spend looks exactly like this, and comparing two plans would report no
        difference with nothing to explain why.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

        with pytest.warns(UserWarning, match="does not depend on the decision"):
            response = optimizer.evaluate_response_distribution(
                self._plan(), "target_scale"
            )

        assert np.isfinite(response.to_numpy()).all()

        # The compiled function is cached per variable, so a second call against
        # the same posterior is answered without warning again.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            again = optimizer.evaluate_response_distribution(
                self._plan(), "target_scale"
            )
        np.testing.assert_allclose(again.to_numpy(), response.to_numpy())

    def test_a_reachable_response_does_not_warn(self, mmm_wrapper):
        """The warning has to stay quiet on the path everyone takes."""
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            optimizer.evaluate_response_distribution(self._plan())

    def test_compile_kwargs_can_override_the_unused_input_default(self, mmm_wrapper):
        """`on_unused_input` is a default here, not a fixed argument.

        `compile_kwargs` is documented as forwarded to PyTensor's `function()`.
        Passing the same key used to collide -- `TypeError: got multiple values
        for keyword argument` -- which reads as a bug in unrelated code rather
        than as the setting taking effect.
        """
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
            compile_kwargs={"on_unused_input": "raise"},
        )

        # The caller asked for strictness, so the plan-independent variable is
        # refused -- by PyTensor, on the caller's terms.
        with (
            pytest.warns(UserWarning, match="does not depend on the decision"),
            pytest.raises(UnusedInputError),
        ):
            optimizer.evaluate_response_distribution(self._plan(), "target_scale")

        # ... and the reachable path is unaffected by the override.
        assert np.isfinite(
            optimizer.evaluate_response_distribution(self._plan()).to_numpy()
        ).all()


def test_budget_optimizer_mu_effects_deprecated(mmm_wrapper):
    """Passing mu_effects warns and is ignored."""
    with pytest.warns(DeprecationWarning, match="no longer accepts mu_effects"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
            mu_effects=[],
        )


@pytest.mark.parametrize(
    "budget_distribution_over_period, num_periods, should_error, error_message",
    [
        # Valid case: uniform distribution
        (
            {
                "channel_1": [0.25, 0.25, 0.25, 0.25],
                "channel_2": [0.25, 0.25, 0.25, 0.25],
            },
            4,
            False,
            None,
        ),
        # Invalid case: factors don't sum to 1
        (
            {"channel_1": [0.3, 0.3, 0.3, 0.3], "channel_2": [0.25, 0.25, 0.25, 0.25]},
            4,
            True,
            "budget_distribution_over_period must sum to 1 along the .date. dimension",
        ),
        # Invalid case: wrong number of periods
        (
            {"channel_1": [0.5, 0.5], "channel_2": [0.5, 0.5]},
            4,
            True,
            "budget_distribution_over_period .date. dimension must have length 4",
        ),
    ],
    ids=[
        "valid_uniform",
        "invalid_sum",
        "invalid_periods",
    ],
)
def test_budget_distribution_over_period(
    mmm_wrapper,
    budget_distribution_over_period,
    num_periods,
    should_error,
    error_message,
):
    """Test that budget_distribution_over_period correctly distributes budget over time."""
    channels = mmm_wrapper.channel_columns

    if budget_distribution_over_period is not None:
        budget_distribution_over_period_array = np.array(
            [budget_distribution_over_period[ch] for ch in channels]
        )
        budget_distribution_over_period_factors = xr.DataArray(
            budget_distribution_over_period_array,
            coords={
                "channel": channels,
                "date": list(range(len(budget_distribution_over_period["channel_1"]))),
            },
            dims=["channel", "date"],
        )
    else:
        budget_distribution_over_period_factors = None

    if should_error:
        with pytest.raises(ValueError, match=error_message):
            BudgetOptimizer(
                model=mmm_wrapper,
                num_periods=num_periods,
                budget_distribution_over_period=budget_distribution_over_period_factors,
                response_variable="total_media_contribution_original_scale",
            )
    else:
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=num_periods,
            budget_distribution_over_period=budget_distribution_over_period_factors,
            response_variable="total_media_contribution_original_scale",
        )

        # Check that the time distribution factors were stored correctly
        if budget_distribution_over_period_factors is not None:
            assert optimizer._budget_distribution_over_period_tensor is not None
            # The tensor is now pre-processed and has shape (num_periods, num_optimized_budgets)
            num_optimized = optimizer.budgets_to_optimize.sum().item()
            expected_shape = (num_periods, num_optimized)
            assert (
                optimizer._budget_distribution_over_period_tensor.type.shape
                == expected_shape
            )
        else:
            assert optimizer._budget_distribution_over_period_tensor is None


def test_budget_distribution_over_period_wrong_dims(mmm_wrapper):
    """Test that budget_distribution_over_period with wrong dimensions raises error."""
    budget_distribution_over_period = xr.DataArray(
        [0.25, 0.25, 0.25, 0.25],
        coords={"date": list(range(4))},
        dims=["date"],
    )

    with pytest.raises(
        ValueError, match=r"budget_distribution_over_period must have dims"
    ):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=4,
            budget_distribution_over_period=budget_distribution_over_period,
            response_variable="total_media_contribution_original_scale",
        )


def test_budget_distribution_over_period_applied_correctly(mmm_wrapper):
    """Test that budget distribution factors are correctly applied to budgets."""
    channels = mmm_wrapper.channel_columns

    budget_distribution_over_period_data = {
        "channel_1": [0.7, 0.2, 0.1, 0.0],
        "channel_2": [0.4, 0.3, 0.2, 0.1],
    }
    budget_distribution_over_period_array = np.array(
        [budget_distribution_over_period_data[ch] for ch in channels]
    )
    budget_distribution_over_period_factors = xr.DataArray(
        budget_distribution_over_period_array,
        coords={
            "channel": channels,
            "date": list(range(4)),
        },
        dims=["channel", "date"],
    )

    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=4,
        budget_distribution_over_period=budget_distribution_over_period_factors,
        response_variable="total_media_contribution_original_scale",
    )

    # Verify that the time distribution factors tensor was created correctly
    assert optimizer._budget_distribution_over_period_tensor is not None

    # Verify the values match what we provided (stored tensor is pre-processed and transposed)
    stored_values = optimizer._budget_distribution_over_period_tensor.eval()
    # The stored tensor has shape (num_periods, num_optimized_budgets)
    # and the original has shape (channels, periods), so we need to transpose
    np.testing.assert_array_almost_equal(
        stored_values, budget_distribution_over_period_array.T
    )


def test_budget_distribution_over_period_integration(mmm_wrapper):
    """Integration test: verify budget allocation with time distribution factors."""
    channels = mmm_wrapper.channel_columns

    num_periods = 4
    budget_distribution_over_period_data = {
        "channel_1": [0.7, 0.2, 0.1, 0.0],
        "channel_2": [0.25, 0.25, 0.25, 0.25],
    }
    budget_distribution_over_period_array = np.array(
        [budget_distribution_over_period_data[ch] for ch in channels]
    )
    budget_distribution_over_period_factors = xr.DataArray(
        budget_distribution_over_period_array,
        coords={
            "channel": channels,
            "date": list(range(num_periods)),
        },
        dims=["channel", "date"],
    )

    optimizer_with_factors = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=num_periods,
        budget_distribution_over_period=budget_distribution_over_period_factors,
        response_variable="total_media_contribution_original_scale",
    )

    optimizer_without_factors = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=num_periods,
        budget_distribution_over_period=None,
        response_variable="total_media_contribution_original_scale",
    )

    # Both should allocate budget successfully
    total_budget = 100
    budget_bounds = None

    result_with_factors, _ = optimizer_with_factors.allocate_budget(
        total_budget=total_budget,
        budget_bounds=budget_bounds,
    )

    result_without_factors, _ = optimizer_without_factors.allocate_budget(
        total_budget=total_budget,
        budget_bounds=budget_bounds,
    )

    # Both should sum to the total budget
    assert np.abs(result_with_factors.sum().item() - total_budget) < 1e-6
    assert np.abs(result_without_factors.sum().item() - total_budget) < 1e-6

    # Results should potentially be different due to time distribution
    # (though in practice they might be similar depending on the model)
    assert isinstance(result_with_factors, xr.DataArray)
    assert isinstance(result_without_factors, xr.DataArray)
    assert result_with_factors.dims == ("channel",)
    assert result_without_factors.dims == ("channel",)


def test_custom_protocol_model_budget_optimizer_works(mock_pymc_sample):
    """Validate the optimizer works with the built-in CustomModelWrapper.

    This serves as an example for users wanting to plug in their own PyMC models via
    ``CustomModelWrapper``, which satisfies the OptimizerCompatibleModelWrapper protocol.
    """
    # 1) Build and fit a tiny custom PyMC model
    rng = np.random.default_rng(0)
    num_obs = 12
    channels = ["C1", "C2", "C3"]
    X = rng.uniform(0.0, 1.0, size=(num_obs, len(channels)))
    true_beta = np.array([0.8, 0.4, 0.2])
    y = DataArray((X @ true_beta) + rng.normal(0.0, 0.05, size=num_obs), dims=("date",))

    coords = {"date": np.arange(num_obs), "channel": channels}
    with pm.Model(coords=coords) as train_model:
        pmd.Data("channel_data", X, dims=("date", "channel"))
        beta = pmd.Normal("beta", 0.0, 1.0, dims="channel")
        mu = (train_model["channel_data"] * beta).sum(dim="channel")
        pmd.Deterministic("total_media_contribution_original_scale", mu.sum(), dims=())
        pmd.Deterministic(
            "channel_contribution",
            train_model["channel_data"] * beta,
            dims=("date", "channel"),
        )
        sigma = pmd.HalfNormal("sigma", 0.2)
        pmd.Normal("y", mu=mu, sigma=sigma, observed=y, dims="date")

        idata = pm.sample(50, tune=50, chains=1, progressbar=False, random_seed=1)

    # 2) Wrap the model with CustomModelWrapper
    wrapper = CustomModelWrapper(
        base_model=train_model,
        idata=idata,
        channels=channels,
    )

    # Ensure the wrapper produces correctly shaped optimization models
    opt_model = wrapper._set_predictors_for_optimization(num_periods=6)
    assert tuple(opt_model.named_vars_to_dims["channel_data"]) == ("date", "channel")
    assert list(opt_model.coords["channel"]) == channels
    assert len(opt_model.coords["date"]) == 6

    # 3) Optimize budgets over a small future horizon
    optimizer = BudgetOptimizer(model=wrapper, num_periods=6)

    # Use dict bounds (single budget dimension)
    bounds = {c: (0.0, 50.0) for c in channels}

    optimal_budgets, result = optimizer.allocate_budget(
        total_budget=100.0, budget_bounds=bounds
    )

    # Assertions: types, dims, success, sum constraint
    assert isinstance(optimal_budgets, xr.DataArray)
    assert optimal_budgets.dims == ("channel",)
    assert list(optimal_budgets.coords["channel"].values) == channels
    assert result.success
    assert np.isclose(optimal_budgets.sum().item(), 100.0)


def test_shuffled_mask_labels_match_model_coords(mmm_wrapper):
    """A mask in a different coord order than the model must not shift labels.

    The mask is consumed positionally by the forward map (scatter into the
    model's tensor layout) and also supplies the labels for the inverse map,
    so it is reindexed to the model's coordinate order at construction. This
    pins the inverse map to the forward map: with per-channel bounds that make
    the optimum distinguishable, the value attributed to a channel must be the
    one its own bounds produced.
    """
    channels = list(mmm_wrapper.channel_columns)  # model order: channel_1, channel_2
    shuffled = list(reversed(channels))

    mask = xr.DataArray(
        np.ones(len(shuffled), dtype=bool),
        dims=("channel",),
        coords={"channel": shuffled},
    )
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        budgets_to_optimize=mask,
        response_variable="total_media_contribution_original_scale",
    )
    # The mask is realigned to the model's coordinate order.
    assert list(optimizer.budgets_to_optimize.coords["channel"].values) == channels

    # channel_1 is capped at 5, channel_2 must take the remaining 95.
    bounds = optimizer_xarray_builder(
        np.array([[0.0, 5.0], [0.0, 95.0]]),
        channel=channels,
        bound=["lower", "upper"],
    )
    result = optimizer.allocate_budget(total_budget=100.0, budget_bounds=bounds)

    assert float(result.budgets.sel(channel="channel_1")) <= 5.0 + 1e-6
    np.testing.assert_allclose(
        float(result.budgets.sel(channel="channel_2")), 95.0, atol=1e-4
    )


def test_partial_mask_result_is_invariant_to_coord_order(mmm_wrapper):
    """A partial mask must select the same cells however its coords are ordered.

    With a partial mask the label shift and the positional selection shift can
    cancel in the labelled output while the model optimizes the *other*
    channel's curve -- the reported allocation looks right but the objective
    behind it is wrong. Optimizing the same intent written in two coord orders
    must agree on both the allocation and the objective value.
    """
    channels = list(mmm_wrapper.channel_columns)  # [channel_1, channel_2]

    def optimize(coord_order):
        # Intent in every ordering: optimize channel_2 only.
        mask = xr.DataArray(
            np.array([c == "channel_2" for c in coord_order]),
            dims=("channel",),
            coords={"channel": coord_order},
        )
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            budgets_to_optimize=mask,
            response_variable="total_media_contribution_original_scale",
        )
        bounds = optimizer_xarray_builder(
            np.array([[0.0, 100.0], [0.0, 100.0]]),
            channel=channels,
            bound=["lower", "upper"],
        )
        return optimizer.allocate_budget(total_budget=100.0, budget_bounds=bounds)

    in_model_order = optimize(channels)
    in_shuffled_order = optimize(list(reversed(channels)))

    xr.testing.assert_allclose(in_model_order.budgets, in_shuffled_order.budgets)
    np.testing.assert_allclose(
        in_model_order.scipy_result.fun, in_shuffled_order.scipy_result.fun, rtol=1e-8
    )
    # And the intent was honoured: the frozen channel got nothing.
    np.testing.assert_allclose(
        float(in_shuffled_order.budgets.sel(channel="channel_1")), 0.0, atol=1e-8
    )


def test_mask_missing_model_coords_raises(mmm_wrapper):
    """A mask that does not cover the model's coordinates is rejected.

    Reindexing such a mask would leave NaN, which `astype(bool)` would quietly
    turn into True -- optimizing a cell the user never named.
    """
    mask = xr.DataArray(
        np.array([True]),
        dims=("channel",),
        coords={"channel": ["channel_1"]},  # model also has channel_2
    )
    with pytest.raises(ValidationError, match="does not cover every model coordinate"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            budgets_to_optimize=mask,
            response_variable="total_media_contribution_original_scale",
        )


def test_integer_mask_is_coerced_to_bool(mmm_wrapper):
    """A 0/1 mask works: reindexing makes it float, so it is cast back."""
    mask = xr.DataArray(
        np.array([1, 0]),
        dims=("channel",),
        coords={"channel": list(mmm_wrapper.channel_columns)},
    )
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        budgets_to_optimize=mask,
        response_variable="total_media_contribution_original_scale",
    )
    assert optimizer.budgets_to_optimize.dtype == bool
    assert optimizer._variables.size == 1  # only channel_1 optimized


def test_allocate_budget_x0_dataarray(mmm_wrapper):
    """A labelled x0 warm start gives the same result as the flat vector."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )

    x0_flat = np.array([70.0, 30.0])
    x0_labelled = xr.DataArray(
        x0_flat,
        dims=("channel",),
        coords={"channel": ["channel_1", "channel_2"]},
    )

    result_flat = optimizer.allocate_budget(total_budget=100, x0=x0_flat)
    result_labelled = optimizer.allocate_budget(total_budget=100, x0=x0_labelled)
    result_dict = optimizer.allocate_budget(
        total_budget=100, x0={"channel_data": x0_labelled}
    )

    xr.testing.assert_allclose(result_flat.budgets, result_labelled.budgets)
    xr.testing.assert_allclose(result_flat.budgets, result_dict.budgets)


def test_shuffled_distribution_matches_model_order(mmm_wrapper):
    """A shuffled mask and distribution pair must not swap temporal profiles.

    The mask is realigned to the model's coordinate order, so the distribution
    has to be too: they are combined positionally, and aligning only one hands
    each channel another channel's spending profile.
    """
    channels = list(mmm_wrapper.channel_columns)  # [channel_1, channel_2]
    profile = {"channel_1": [0.8, 0.2], "channel_2": [0.2, 0.8]}

    def build(order):
        return BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=2,
            response_variable="total_media_contribution_original_scale",
            budgets_to_optimize=xr.DataArray(
                np.ones(2, dtype=bool), dims=("channel",), coords={"channel": order}
            ),
            budget_distribution_over_period=xr.DataArray(
                np.array([[profile[c][t] for c in order] for t in range(2)]),
                dims=("date", "channel"),
                coords={"date": [0, 1], "channel": order},
            ),
        )

    in_model_order = build(channels)._budget_distribution_over_period_tensor
    in_shuffled_order = build(
        list(reversed(channels))
    )._budget_distribution_over_period_tensor
    np.testing.assert_allclose(
        in_model_order.values.eval(), in_shuffled_order.values.eval()
    )


def test_mask_with_unknown_coords_raises(mmm_wrapper):
    """A mask naming a channel the model does not have is rejected.

    Reindexing drops unknown labels silently, so the cell would vanish and its
    budget be redistributed while the user believed it was considered.
    """
    mask = xr.DataArray(
        np.ones(3, dtype=bool),
        dims=("channel",),
        coords={"channel": [*mmm_wrapper.channel_columns, "channel_typo"]},
    )
    with pytest.raises(ValidationError, match="coordinates the model does not have"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            budgets_to_optimize=mask,
            response_variable="total_media_contribution_original_scale",
        )


def test_cost_per_unit_missing_coord_raises(mmm_wrapper):
    """cost_per_unit missing a model coordinate is caught, not turned into NaN."""
    cost = xr.DataArray(
        np.ones((30, 1)),
        dims=("date", "channel"),
        coords={"date": range(30), "channel": ["channel_1"]},  # channel_2 missing
    )
    with pytest.raises(ValidationError, match="does not cover every model coordinate"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            cost_per_unit=cost,
            response_variable="total_media_contribution_original_scale",
        )


def test_unknown_kwarg_raises(mmm_wrapper):
    """An unknown field name raises instead of being silently dropped.

    Regression for the ``custom_constraints`` -> ``constraints`` rename: a
    stale keyword used to be ignored, leaving the optimizer with only the
    default sum constraint and no error.
    """
    with pytest.raises(ValidationError, match="custom_constraints"):
        BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
            custom_constraints=[],
        )


def test_budget_bounds_missing_coord_raises(mmm_wrapper):
    """A bounds DataArray missing a model coordinate raises instead of NaN bounds."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    bounds = optimizer_xarray_builder(
        np.array([[0.0, 50.0]]), channel=["channel_1"], bound=["lower", "upper"]
    )
    with pytest.raises(ValueError, match="does not cover every model coordinate"):
        optimizer.allocate_budget(total_budget=100.0, budget_bounds=bounds)


def test_default_bounds_come_from_the_media_variable(mmm_wrapper):
    """With no user bounds, the variable's own defaults are used."""
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    with pytest.warns(UserWarning, match="No budget bounds provided"):
        result = optimizer.allocate_budget(total_budget=100.0)
    assert result.scipy_result.success
    np.testing.assert_allclose(float(result.budgets.sum()), 100.0, rtol=1e-6)


class _LeverEffect(MuEffect):
    """Test-only effect registering an optimizable pm.Data node.

    Deliberately a plain MuEffect: this PR wires levers by variable *name*, so
    the optimizer needs no knowledge of effect classes.
    """

    prefix: str = "promo"

    def create_data(self, mmm) -> None:
        model = mmm.model
        model.add_coord(self.prefix, ["evt1", "evt2"])
        pmd.Data(f"{self.prefix}_data", np.full(2, 0.10), dims=self.prefix)

    def create_effect(self, mmm):
        model = mmm.model
        data = model[f"{self.prefix}_data"]
        coef = pmd.HalfNormal(f"{self.prefix}_coef", sigma=1.0, dims=self.prefix)
        contribution = pmd.Deterministic(
            f"{self.prefix}_effect_contribution", data * coef, dims=self.prefix
        )
        # An objective that sees both blocks. The stock media objective is
        # media only, so a lever declared against it is (correctly) rejected by
        # the reachability guard.
        pmd.Deterministic(
            "joint_objective",
            model["channel_contribution"].sum() + contribution.sum(),
        )
        return contribution.sum(dim=self.prefix)

    def set_data(self, mmm, model, X) -> None:
        pass


def _fit_mmm_with_lever(mock_pymc_sample):
    date_range = pd.date_range("2023-01-01", periods=14, freq="W")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "date": date_range,
            "ch1": rng.uniform(100, 500, size=len(date_range)),
            "ch2": rng.uniform(100, 500, size=len(date_range)),
        }
    )
    y = pd.Series(rng.uniform(500, 1500, size=len(date_range)), name="target")
    mmm = MMM(
        date_column="date",
        channel_columns=["ch1", "ch2"],
        target_column="target",
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    ).add_mu_effect(_LeverEffect())
    mmm.fit(X, y, random_seed=0)
    return mmm, date_range


def test_optimizable_vars_co_optimized_with_media(mock_pymc_sample):
    """A named pm.Data node is optimized alongside the budgets, in one solve."""
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    optimizer = mmm.budget_optimizer(
        start_date=date_range[-1] + pd.Timedelta(weeks=1),
        end_date=date_range[-1] + pd.Timedelta(weeks=4),
        optimizable_vars={"promo_data": [(0.0, 1.0), (0.0, 1.0)]},
        response_variable="joint_objective",
    )
    # One joint flat vector: media entries first, then the lever.
    assert optimizer._variables.slices["promo_data"] == slice(
        optimizer.budgets_to_optimize.sum().item(),
        optimizer.budgets_to_optimize.sum().item() + 2,
    )
    # The lever really is wired into the graph the objective is built from.
    assert optimizer._budgets_flat in ancestors([optimizer._pymc_model["promo_data"]])

    result = optimizer.allocate_budget(total_budget=100.0)
    assert result.scipy_result.success
    # Media still sums to the budget: the lever does not draw from the pot.
    np.testing.assert_allclose(float(result.budgets.sum()), 100.0, rtol=1e-6)
    # The lever's optimum comes back labelled.
    promo = result.optimized_vars["promo_data"]
    assert list(promo.coords["promo"].values) == ["evt1", "evt2"]
    assert ((promo.values >= 0.0) & (promo.values <= 1.0)).all()


def test_optimizable_vars_warm_start_at_current_value(mock_pymc_sample):
    """With maxiter=0 the solver returns x0, exposing the seeding convention."""
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    optimizer = mmm.budget_optimizer(
        start_date=date_range[-1] + pd.Timedelta(weeks=1),
        end_date=date_range[-1] + pd.Timedelta(weeks=4),
        optimizable_vars={"promo_data": [(0.0, 1.0), (0.0, 1.0)]},
        response_variable="joint_objective",
    )
    result = optimizer.allocate_budget(
        total_budget=100.0,
        minimize_kwargs={"options": {"maxiter": 0}},
        return_if_fail=True,
    )
    # Media spreads the budget uniformly; the lever starts at its model value.
    np.testing.assert_allclose(result.scipy_result.x[:2], [50.0, 50.0])
    np.testing.assert_allclose(result.scipy_result.x[2:], 0.10)


def test_optimizable_vars_unreachable_response_raises(mock_pymc_sample):
    """A lever the response variable cannot reach is rejected at construction."""
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    with pytest.raises(ValidationError, match="does not depend on optimizable_vars"):
        mmm.budget_optimizer(
            start_date=date_range[-1] + pd.Timedelta(weeks=1),
            end_date=date_range[-1] + pd.Timedelta(weeks=4),
            optimizable_vars={"promo_data": None},
            # channel_contribution is media only, so it cannot reach the lever.
            response_variable="channel_contribution",
        )


@pytest.mark.parametrize(
    "entry, match",
    [
        ({"not_a_variable": None}, "not a variable with named dims"),
        ({"promo_data": [(0.0, 1.0)]}, "bounds pairs"),
    ],
    ids=["unknown_name", "bounds_length_mismatch"],
)
def test_optimizable_vars_validation_raises(mock_pymc_sample, entry, match):
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    with pytest.raises(ValidationError, match=match):
        mmm.budget_optimizer(
            start_date=date_range[-1] + pd.Timedelta(weeks=1),
            end_date=date_range[-1] + pd.Timedelta(weeks=4),
            optimizable_vars=entry,
            response_variable="joint_objective",
        )


class TestDateAxisMustMatchTheBlocks:
    """``carry_in + num_periods + adstock_periods`` has to equal the model's date axis.

    The substituted channel tensor is exactly that long, so a disagreement
    with the model's other date-indexed data only surfaces as a pytensor shape
    error inside scipy, several frames deep, and with no mention of what was
    miscounted. A model from ``create_optimization_model`` carries a leading
    block of history, which is the easiest way to get this wrong.
    """

    N_PERIODS = 8

    def test_forgetting_the_leading_block_is_caught_at_construction(
        self, funnel_identity_fitted_mmm
    ):
        mmm = funnel_identity_fitted_mmm
        lags = mmm.effective_carryover_lags()
        # The window opens right after training, so the leading block is there.
        t0 = pd.Timestamp(mmm.xarray_dataset.coords["date"].values[-1])
        model = mmm.create_optimization_model(
            start_date=t0 + pd.Timedelta(weeks=1),
            end_date=t0 + pd.Timedelta(weeks=self.N_PERIODS),
        )
        assert len(model.coords["date"]) == lags + self.N_PERIODS + lags
        n_decisions = self.N_PERIODS

        with pytest.raises(ValueError, match="Date length mismatch") as info:
            BudgetOptimizer(
                model=model,
                idata=mmm.idata,
                num_periods=n_decisions,
                adstock_periods=lags,
                response_variable="total_response_original_scale",
            )

        message = str(info.value)
        for block in ("carry_in_periods (0)", f"num_periods ({n_decisions})"):
            assert block in message
        assert f"adstock_periods ({lags})" in message
        assert "create_optimization_model" in message
        assert "mmm.window_layout(" in message

    def test_window_layout_counts_the_history_the_model_has(
        self, funnel_identity_fitted_mmm
    ):
        """A window that opens near the start of training has a short carry-in.

        ``create_optimization_model`` can only prepend the history the training
        data holds, so taking ``effective_carryover_lags()`` for the carry-in
        miscounts it. ``window_layout`` reads it off the model's date axis, and
        the optimizer accepts the three blocks it returns.
        """
        mmm = funnel_identity_fitted_mmm
        dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
        lags = mmm.effective_carryover_lags()
        # Two weeks of history before the window, fewer than a full carry-in.
        assert lags > 2
        start = dates[2]
        model = mmm.create_optimization_model(start, dates[-(lags + 1)])

        layout = mmm.window_layout(model, start)

        assert layout == WindowLayout(
            carry_in=2, decisions=len(dates) - 2 - lags, carry_over=lags
        )
        optimizer = BudgetOptimizer(
            model=model,
            idata=mmm.idata,
            num_periods=layout.decisions,
            carry_in_periods=layout.carry_in,
            adstock_periods=layout.carry_over,
            frozen_deterministics=mmm.frozen_deterministics,
            response_variable="total_media_contribution_original_scale",
        )
        assert optimizer.num_periods == layout.decisions

    def test_window_layout_counts_no_history_after_a_gap(
        self, funnel_identity_fitted_mmm
    ):
        """A window that does not follow the training dates gets no carry-in.

        The last training dates are not the spend just before such a window, so
        ``create_optimization_model`` prepends none and the adstock starts cold.
        ``window_layout`` counts a carry-in of 0 where taking
        ``effective_carryover_lags()`` would count a full one. A later
        *start_date* then counts a planned date as carry-in, and only that date
        coming after the training data reveals it.
        """
        mmm = funnel_identity_fitted_mmm
        lags = mmm.effective_carryover_lags()
        training_end = pd.Timestamp(mmm.xarray_dataset.coords["date"].values[-1])
        # Three weeks between the last training date and the window.
        start = training_end + pd.Timedelta(weeks=3)
        with pytest.warns(UserWarning, match="not contiguous"):
            model = mmm.create_optimization_model(
                start, start + pd.Timedelta(weeks=self.N_PERIODS - 1)
            )

        layout = mmm.window_layout(model, start)

        assert layout == WindowLayout(
            carry_in=0, decisions=self.N_PERIODS, carry_over=lags
        )
        optimizer = BudgetOptimizer(
            model=model,
            idata=mmm.idata,
            num_periods=layout.decisions,
            carry_in_periods=layout.carry_in,
            adstock_periods=layout.carry_over,
            frozen_deterministics=mmm.frozen_deterministics,
            response_variable="total_media_contribution_original_scale",
        )
        assert optimizer.num_periods == layout.decisions

        with pytest.raises(
            ValueError, match="later than the one this model was built with"
        ):
            mmm.window_layout(model, start + pd.Timedelta(weeks=1))

    @pytest.mark.parametrize(
        "weeks_after_training", [1, -13], ids=["after_training", "inside_training"]
    )
    def test_window_layout_refuses_a_later_start_date(
        self, funnel_identity_fitted_mmm, weeks_after_training
    ):
        """A start_date later than the model's would turn decisions into carry-in.

        The three blocks would still add up to the date axis, so
        ``BudgetOptimizer`` could not catch it (#3491). With a full carry-in, the
        model has more dates before the later start_date than
        ``create_optimization_model`` prepends, whether the window opens after
        training or inside it.
        """
        mmm = funnel_identity_fitted_mmm
        lags = mmm.effective_carryover_lags()
        training_end = pd.Timestamp(mmm.xarray_dataset.coords["date"].values[-1])
        start = training_end + pd.Timedelta(weeks=weeks_after_training)
        model = mmm.create_optimization_model(
            start, start + pd.Timedelta(weeks=self.N_PERIODS - 1)
        )

        assert mmm.window_layout(model, start) == WindowLayout(
            carry_in=lags, decisions=self.N_PERIODS, carry_over=lags
        )
        with pytest.raises(
            ValueError, match="later than the one this model was built with"
        ):
            mmm.window_layout(model, start + pd.Timedelta(weeks=2))

    def test_the_private_window_layout_name_warns(self, funnel_identity_fitted_mmm):
        """The private name released up to 1.5.0 still works, with a warning."""
        mmm = funnel_identity_fitted_mmm
        dates = pd.DatetimeIndex(mmm.xarray_dataset.coords["date"].values)
        start = dates[2]
        model = mmm.create_optimization_model(
            start, dates[-(mmm.effective_carryover_lags() + 1)]
        )

        with pytest.warns(FutureWarning, match=r"MMM\.window_layout"):
            layout = mmm._window_layout(model, start)
        assert layout == mmm.window_layout(model, start)

    def test_a_model_with_no_coordinate_values_is_measured_from_the_tensor(self):
        """Dims declared without coords leave ``model.coords[date]`` as ``None``.

        The length that matters is the channel tensor's, which is what ``do``
        replaces, so that is what is measured; and a consistent model passes.
        """
        n_dates, channels = 6, ["a", "b"]
        with pm.Model(coords={"channel": channels}) as model:
            # A length without values: the dims API accepts it, and
            # ``model.coords["date"]`` is then ``None``.
            model.add_coord("date", length=n_dates)
            channel_data = pmd.Data(
                "channel_data", np.ones((n_dates, 2)), dims=("date", "channel")
            )
            beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
            pmd.Deterministic(
                "channel_contribution", channel_data * beta, dims=("date", "channel")
            )
            pmd.Deterministic(
                "total_media_contribution_original_scale",
                (channel_data * beta).sum(),
                dims=(),
            )
        assert model.coords["date"] is None
        prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1)
        idata = xr.DataTree.from_dict({"posterior": prior.prior})

        optimizer = BudgetOptimizer(
            model=model, idata=idata, num_periods=4, adstock_periods=2
        )
        assert optimizer.num_periods == 4

        with pytest.raises(ValueError, match="Date length mismatch"):
            BudgetOptimizer(model=model, idata=idata, num_periods=5, adstock_periods=2)


def test_price_response_and_channel_scales_compose_through_the_optimizer(mmm_wrapper):
    """The ordering fix, reached through BudgetOptimizer's own wiring rather than a
    hand-built MediaVariable: with channel_scales set, the node receives
    implied_delivery / channel_scales, while implied_delivery itself -- the delivery the
    money buys -- does not depend on the scales at all. A CustomModelWrapper has no
    fitted price artifact, so the response opts out with an explicit reference."""
    from pytensor import function

    from pymc_marketing.mmm import PowerPriceResponse

    channels = list(mmm_wrapper.channel_columns)
    reference = xr.DataArray(
        [50.0, 50.0], dims=("channel",), coords={"channel": channels}
    )
    response = PowerPriceResponse(
        elasticity=0.3, reference_spend=reference, assume_delivery_units=True
    )
    scales = np.array([2.0, 5.0])

    def node_input_and_report(channel_scales):
        optimizer = BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            channel_scales=channel_scales,
            price_response=response,
            response_variable="total_media_contribution_original_scale",
        )
        variables = optimizer.optimization_variables
        media = variables.variables[0]
        x = np.array([30.0, 70.0])
        node = function(
            [variables.flat], media.to_model(variables.variable_slice(media.name))
        )(x)
        return node[: optimizer.num_periods], media.delivery_report(x)[
            "implied_delivery"
        ].values

    node_unscaled, delivery_unscaled = node_input_and_report(1.0)
    node_scaled, delivery_scaled = node_input_and_report(scales)

    np.testing.assert_allclose(delivery_scaled, delivery_unscaled, rtol=1e-12)
    np.testing.assert_allclose(node_scaled, delivery_scaled / scales, rtol=1e-12)
    np.testing.assert_allclose(node_unscaled, delivery_unscaled, rtol=1e-12)


def test_price_gate_names_a_missing_channel_dim_rather_than_a_missing_table():
    """A model whose media dim is not called ``channel`` cannot be matched against the
    fitted cost_per_unit table's columns, so no reference can be derived. That is a
    different fact from "no table", and the refusal has to say which one it is, or the
    user goes and sets a table they already have. Not reachable through MMM (its channel
    data always carries a ``channel`` dim); reachable through any custom model with the
    attr set. Without the attestation the refusal is about the attestation."""
    from pymc_marketing.mmm import PowerPriceResponse

    n_dates, media = 6, ["a", "b"]
    with pm.Model(coords={"media": media}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, 2)), dims=("date", "media")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="media")
        pmd.Deterministic(
            "total_media_contribution_original_scale",
            (channel_data * beta).sum(),
            dims=(),
        )
    prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1)
    idata = xr.DataTree.from_dict({"posterior": prior.prior})
    table = pd.DataFrame(
        {"date": pd.date_range("2025-01-05", periods=3, freq="7D"), "a": 2.0, "b": 3.0}
    )
    idata.attrs["cost_per_unit"] = table.to_json(orient="split", date_format="iso")

    def build(response):
        return BudgetOptimizer(
            model=model,
            idata=idata,
            num_periods=4,
            adstock_periods=2,
            price_response=response,
        )

    with pytest.raises(ValueError, match="a declaration, not evidence") as info:
        build(PowerPriceResponse(elasticity=0.3))
    assert "every optimized channel" in str(info.value)
    with pytest.raises(ValueError, match=r"no 'channel' dim") as info:
        build(PowerPriceResponse(elasticity=0.3, assume_delivery_units=True))
    assert "no usable historical cost_per_unit table" not in str(info.value)
    assert "set_cost_per_unit" not in str(info.value)
    assert "['media']" in str(info.value)


def _channel_model(channels, n_dates=6, node="channel_data"):
    """A ``(date, channel)`` data node feeding the default response; prior draws stand in for the posterior."""
    with pm.Model(coords={"channel": channels}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            node, np.ones((n_dates, len(channels))), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        pmd.Deterministic(
            "total_media_contribution_original_scale",
            (channel_data * beta).sum(),
            dims=(),
        )
    prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1)
    return model, prior.prior


def _frozen_path_optimizer(response_variable: str) -> BudgetOptimizer:
    """An optimizer on ``_channel_model``'s graph plus two frozen deterministics.

    ``path`` is a random walk over ``date``, as a latent path over the fitted dates
    is, and ``total_response_original_scale`` adds it to the media contribution.
    ``level`` is the walk's mean over ``date``, without a ``date`` dim as an HSGP's
    frozen mean is, and ``response_with_level`` adds that instead.
    """
    channels, n_dates = ["a", "b"], 6
    with pm.Model(coords={"channel": channels}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, len(channels))), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        media = pmd.Deterministic(
            "total_media_contribution_original_scale", (channel_data * beta).sum()
        )
        steps = pmd.Normal("steps", sigma=0.1, dims="date")
        path = pmd.Deterministic("path", steps.cumsum("date"))
        level = pmd.Deterministic("level", path.mean("date"))
        pmd.Deterministic("total_response_original_scale", media + path.sum("date"))
        pmd.Deterministic("response_with_level", media + level)
    prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1).prior
    return BudgetOptimizer(
        model=model,
        idata=xr.DataTree.from_dict({"posterior": prior}),
        num_periods=4,
        adstock_periods=2,
        frozen_deterministics=["path", "level"],
        response_variable=response_variable,
    )


def test_objective_reaching_a_frozen_path_over_date_raises():
    """The path's draws are on the fitted dates, which no window lines up with."""
    with pytest.raises(
        NotImplementedError,
        match=r"^response_variable 'total_response_original_scale' includes 'path', "
        r"a frozen path over 'date' that exists only on the dates the model was "
        r"fitted on, so it cannot be optimized on a window\. The default objective, "
        r"'total_media_contribution_original_scale', does not include it\.$",
    ):
        _frozen_path_optimizer("total_response_original_scale")


def _renamed_path_optimizer(
    *,
    path_renames_walk: bool = False,
    objective_reads_path: bool = False,
    frozen: tuple[str, ...] = ("path",),
    do_copy: bool = False,
) -> BudgetOptimizer:
    """An optimizer on a model where ``path`` is a Deterministic that only renames another variable.

    ``path`` renames the free ``steps``, or with *path_renames_walk* the Deterministic
    ``walk`` of their cumulative sum.  ``report`` reads ``path``; the objective
    reads ``steps`` directly, or through ``path`` with *objective_reads_path*.  The
    media response saturates, so the allocation is interior.  *frozen* is
    ``frozen_deterministics``.  With *do_copy* the optimizer is built on
    ``pm.do(model, {})``.
    """
    channels, n_dates = ["a", "b"], 6
    with pm.Model(coords={"channel": channels}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, len(channels))), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        media = pmd.Deterministic(
            "total_media_contribution_original_scale",
            pmd.math.log1p(channel_data * beta).sum(),
        )
        steps = pmd.Normal("steps", sigma=0.1, dims="date")
        inner = (
            pmd.Deterministic("walk", steps.cumsum("date"))
            if path_renames_walk
            else steps
        )
        path = pmd.Deterministic("path", inner)
        pmd.Deterministic("report", path * 2)
        read = path if objective_reads_path else steps
        pmd.Deterministic("total_response_original_scale", media + read.sum("date"))
    prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1).prior
    return BudgetOptimizer(
        model=pm.do(model, {}) if do_copy else model,
        idata=xr.DataTree.from_dict({"posterior": prior}),
        num_periods=4,
        adstock_periods=2,
        frozen_deterministics=list(frozen),
        response_variable="total_response_original_scale",
    )


@pytest.mark.parametrize(
    "objective_reads_path", [False, True], ids=["steps", "through-path"]
)
def test_objective_on_a_frozen_rename_of_a_free_variable_is_optimized(
    objective_reads_path,
):
    """``path`` only renames ``steps``, and the objective reads ``steps`` with or without it.

    Freezing ``path`` holds ``steps`` at its posterior draws, which conditioning
    does anyway, so the allocation is the one without it, even though ``path`` is
    over ``date``.
    """
    frozen = _renamed_path_optimizer(objective_reads_path=objective_reads_path)
    unfrozen = _renamed_path_optimizer(
        objective_reads_path=objective_reads_path, frozen=()
    )

    result = frozen.allocate_budget(total_budget=10.0)
    expected = unfrozen.allocate_budget(total_budget=10.0)

    np.testing.assert_allclose(result.budgets.sum(), 10.0)
    np.testing.assert_allclose(result.budgets, expected.budgets)


@pytest.mark.parametrize(
    "frozen", [pytest.param((), id="unfrozen"), pytest.param(("path",), id="frozen")]
)
def test_a_rename_of_a_deterministic_is_refused_before_cloning(frozen):
    """Cloning registers ``path`` and ``walk`` on one variable, frozen or not."""
    with pytest.raises(
        ValueError,
        # BudgetOptimizer is a pydantic model, so the error arrives as a ValidationError.
        match=r"The model has Deterministics where one only renames the other: "
        r"'path' and 'walk'\.",
    ):
        _renamed_path_optimizer(path_renames_walk=True, frozen=frozen)


def test_a_rename_on_a_do_copy_is_refused_without_a_direction():
    """``pm.do`` registers the pair under ``path``'s name, so the listing is reversed.

    The message lists the two names without saying which one renames the other.
    """
    with pytest.raises(
        ValueError,
        match=r"The model has Deterministics where one only renames the other: "
        r"'walk' and 'path'\.",
    ):
        _renamed_path_optimizer(path_renames_walk=True, frozen=(), do_copy=True)


@pytest.mark.parametrize(
    "response_variable",
    [
        pytest.param("total_media_contribution_original_scale", id="clear-of-path"),
        pytest.param("response_with_level", id="frozen-without-date"),
    ],
)
def test_objective_clear_of_frozen_paths_over_date_is_optimized(response_variable):
    """Only a frozen path over ``date`` is refused, not a frozen mean without one."""
    optimizer = _frozen_path_optimizer(response_variable)

    result = optimizer.allocate_budget(total_budget=10.0)

    np.testing.assert_allclose(result.budgets.sum(), 10.0)


def _split_json_table(prices: dict) -> str:
    """A historical cost_per_unit table as MMM stores it in ``idata.attrs``."""
    dates = pd.date_range("2025-01-05", periods=3, freq="7D")
    return pd.DataFrame({"date": dates, **prices}).to_json(
        orient="split", date_format="iso"
    )


class ResolvedHalfPrice(ResolvedPriceResponse):
    """Delivers two units per unit of money: linear, no breakpoints, the ABC's default hooks."""

    def __init__(self, dims, shape):
        self.dims = dims
        self.is_identity = False
        self.money_scale = np.ones(shape)
        self.curved = np.zeros(shape, dtype=bool)

    def to_delivery(self, spend, base_price=None):
        units = 2.0 * ptx.math.maximum(spend, 0.0)
        return units if base_price is None else units / base_price

    def implied_marginal_price(self, spend, base_price=None):
        price = 0.0 * spend + 0.5
        return price if base_price is None else price * base_price


class HalfPrice(PriceResponse):
    @property
    def adds_curvature(self) -> bool:
        return False

    def resolve(
        self,
        *,
        dims,
        coords,
        mask,
        date_dim,
        derived_reference,
        label,
        num_periods=None,
    ):
        template, _ = self._layout(dims, coords, mask)
        return ResolvedHalfPrice(tuple(dims), template.shape)


def test_price_gate_does_not_refuse_a_map_that_adds_no_curvature():
    """The gate keys on curvature, not on identity: a family that is linear in money
    (#3067's bracket schedule) rescales the axis without bending it, so it needs no
    attestation. Written against the ABC alone, with its default curved_cells and the
    base implied_price, on an idata with no table at all, so nothing could anchor a
    reference either."""
    model, posterior = _channel_model(["a", "b"])
    optimizer = BudgetOptimizer(
        model=model,
        idata=xr.DataTree.from_dict({"posterior": posterior}),
        num_periods=4,
        adstock_periods=2,
        price_response=HalfPrice(),
    )
    media = optimizer.optimization_variables.variables[0]
    assert isinstance(media.price_response, ResolvedHalfPrice)
    report = media.delivery_report(np.array([3.0, 5.0]))
    np.testing.assert_allclose(report["implied_price"].values, 0.5)


def test_inference_data_root_attrs_reach_the_price_gate():
    """_to_datatree used to rebuild the tree from its groups and drop the root attrs, so a
    priced model handed over as a legacy InferenceData could derive no reference.
    arviz >= 1.2 has no InferenceData class (it is a DataTree), so the stand-in below is the
    duck type the branch exists for: groups() plus one attribute per group. With the attrs
    carried, the attested response reads the table and the next error is about the missing
    channel_spend array, which is the true state of this idata."""

    class LegacyInferenceData:
        def __init__(self, posterior, attrs):
            self.posterior = posterior
            self.attrs = attrs

        def groups(self):
            return ["posterior"]

    from pymc_marketing.mmm import PowerPriceResponse

    model, posterior = _channel_model(["a", "b"])
    idata = LegacyInferenceData(
        posterior=posterior,
        attrs={"cost_per_unit": _split_json_table({"a": 2.0, "b": 3.0})},
    )

    with pytest.raises(ValueError, match="channel_spend") as info:
        BudgetOptimizer(
            model=model,
            idata=idata,
            num_periods=4,
            adstock_periods=2,
            price_response=PowerPriceResponse(
                elasticity=0.3, assume_delivery_units=True
            ),
        )
    assert "no usable historical cost_per_unit table" not in str(info.value)


def test_price_gate_matches_non_string_channel_labels_against_the_table():
    """The table's JSON columns, the model's channel coords and a dict elasticity's keys are
    compared as strings, so integer labels priced by the table get a derived reference and
    an unpriced one is still named. The priced run then stops at the missing channel_spend,
    the true state of this idata. The attestation refusal names every curved channel."""
    from pymc_marketing.mmm import PowerPriceResponse

    model, posterior = _channel_model([1, 2])
    idata = xr.DataTree.from_dict({"posterior": posterior})
    idata.attrs["cost_per_unit"] = _split_json_table({1: 2.0})

    def build(elasticity, **kwargs):
        return BudgetOptimizer(
            model=model,
            idata=idata,
            num_periods=4,
            adstock_periods=2,
            price_response=PowerPriceResponse(elasticity=elasticity, **kwargs),
        )

    with pytest.raises(ValueError, match="a declaration, not evidence") as info:
        build(0.3)
    assert "channels ['1', '2']" in str(info.value)
    for elasticity in (0.3, {2: 0.3}):
        with pytest.raises(ValueError, match="reference_spend is required") as info:
            build(elasticity, assume_delivery_units=True)
        assert "channels ['2']" in str(info.value)
    only_priced = xr.DataArray(
        [0.3, 0.0], dims=("channel",), coords={"channel": [1, 2]}
    )
    for elasticity in (only_priced, {1: 0.3}, {"1": 0.3}):
        with pytest.raises(ValueError, match="channel_spend") as info:
            build(elasticity, assume_delivery_units=True)
        assert "reference_spend is required" not in str(info.value)


def test_the_table_anchors_no_reference_for_a_custom_node():
    """MMM writes the historical cost_per_unit table for its channel_data node. A custom
    channel_data_var that shares its channel labels is not tied to it, so a curved response
    there needs the attestation and then a reference, as a spend variable does. A flat
    response bends nothing and passes without either."""
    from pymc_marketing.mmm import PowerPriceResponse

    model, posterior = _channel_model(["a", "b"], node="media_spend")
    idata = xr.DataTree.from_dict({"posterior": posterior})
    idata.attrs["cost_per_unit"] = _split_json_table({"a": 2.0, "b": 3.0})

    def build(response):
        return BudgetOptimizer(
            model=model,
            idata=idata,
            num_periods=4,
            adstock_periods=2,
            channel_data_var="media_spend",
            price_response=response,
        )

    with pytest.raises(
        ValueError, match=r"media_spend.*a declaration, not evidence"
    ) as info:
        build(PowerPriceResponse(elasticity=0.3))
    assert "assume_delivery_units=True" in str(info.value)
    assert "no historical table describes this node" in str(info.value)
    with pytest.raises(
        ValueError, match=r"media_spend.*reference_spend is required"
    ) as info:
        build(PowerPriceResponse(elasticity=0.3, assume_delivery_units=True))
    assert "describes MMM's 'channel_data' node only" in str(info.value)
    assert "set_cost_per_unit" not in str(info.value)

    reference = xr.DataArray(
        [50.0, 80.0], dims=("channel",), coords={"channel": ["a", "b"]}
    )
    attested = build(
        PowerPriceResponse(
            elasticity=0.3, assume_delivery_units=True, reference_spend=reference
        )
    )
    resolved = attested.optimization_variables.variables[0].price_response
    np.testing.assert_array_equal(resolved.reference_spend, [50.0, 80.0])
    build(PowerPriceResponse(elasticity=0.0))


def test_pinned_cell_warning_on_a_national_budget_warns_instead_of_raising():
    """A channel_data node over date alone has a 0-d mask and a 0-d ``curved``. NumPy indexes a
    0-d array with a 0-d boolean as one cell, so a priced national budget the bounds hold at
    zero gets the warning instead of an IndexError."""
    from pymc_marketing.mmm import PowerPriceResponse

    n_dates = 6
    with pm.Model() as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data("channel_data", np.ones(n_dates), dims=("date",))
        beta = pmd.Normal("beta", 1.0, 0.1)
        pmd.Deterministic(
            "total_media_contribution_original_scale",
            (channel_data * beta).sum(),
            dims=(),
        )
    prior = pm.sample_prior_predictive(draws=4, model=model, random_seed=1)
    optimizer = BudgetOptimizer(
        model=model,
        idata=xr.DataTree.from_dict({"posterior": prior.prior}),
        num_periods=4,
        adstock_periods=2,
        price_response=PowerPriceResponse(
            elasticity=0.3,
            reference_spend=xr.DataArray(50.0),
            assume_delivery_units=True,
        ),
    )
    assert optimizer.optimization_variables.variables[0].mask.ndim == 0
    bounds = xr.DataArray(
        [0.0, 0.0], dims=("bound",), coords={"bound": ["lower", "upper"]}
    )
    with pytest.warns(UserWarning, match="held at zero by budget_bounds"):
        result = optimizer.allocate_budget(total_budget=0.0, budget_bounds=bounds)
    # Every variable is fixed by its bounds, so SLSQP returns before it evaluates anything.
    assert result.scipy_result.success, result.scipy_result.message
    assert float(result.budgets) == 0.0


def test_budget_optimizer_has_no_marketing_imports():
    """The optimizer stays a graph-level tool: levers are wired by name only."""
    banned = ("pymc_marketing.mmm.additive_effect", "pymc_marketing.mmm.mmm")
    tree = ast.parse(inspect.getsource(budget_optimizer_module))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    offenders = [m for m in imported if any(m.startswith(b) for b in banned)]
    assert not offenders, (
        f"budget_optimizer must not import marketing modules: {offenders}"
    )


def test_custom_constraint_can_bind_a_lever(mock_pymc_sample):
    """A lever is constrainable through the public variables accessor.

    Levers stay out of the default budget-sum constraint, so the only way to
    bound one jointly is a custom constraint reaching its segment of the flat
    vector. That has to be possible without private attributes.
    """
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    cap = 0.4

    total_lever_cap = Constraint(
        key="max_total_lever",
        constraint_type="ineq",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            cap - optimizer.optimization_variables.variable_slice("promo_data").sum()
        ),
    )

    optimizer = mmm.budget_optimizer(
        start_date=date_range[-1] + pd.Timedelta(weeks=1),
        end_date=date_range[-1] + pd.Timedelta(weeks=4),
        optimizable_vars={"promo_data": [(0.0, 1.0), (0.0, 1.0)]},
        response_variable="joint_objective",
        constraints=[total_lever_cap, build_default_sum_constraint()],
    )
    result = optimizer.allocate_budget(total_budget=100.0)

    assert result.scipy_result.success
    # The lever cap binds: unconstrained, both entries would climb to 1.0.
    assert float(result.optimized_vars["promo_data"].sum()) <= cap + 1e-6
    # And the budget constraint is still honoured alongside it.
    np.testing.assert_allclose(float(result.budgets.sum()), 100.0, rtol=1e-6)


def test_spend_var_allocations_excludes_levers():
    """Only money is reported as money.

    ``optimized_vars`` carries both kinds, and a lever's units are its own: a
    discount depth added to a budget means nothing. Asserted on a result built
    by hand, because the discriminating case needs a lever *and* a spend
    variable present at once -- with only one kind present, returning
    everything would look correct.
    """
    result = BudgetOptimizationResult(
        budgets=xr.DataArray([1.0, 2.0], dims=("channel",)),
        scipy_result=OptimizeResult(success=True),
        optimized_vars={
            "lf_budget": xr.DataArray(7.0),
            "discount_depth": xr.DataArray(0.2),
        },
        spend_var_names=["lf_budget"],
    )

    assert set(result.spend_var_allocations) == {"lf_budget"}
    assert float(result.spend_var_allocations["lf_budget"]) == 7.0


def _scaled(posterior: xr.Dataset, beta_scale) -> xr.DataTree:
    scaled = posterior.assign(
        saturation_beta=lambda ds: ds["saturation_beta"] * beta_scale
    )
    return xr.DataTree.from_dict({"/posterior": scaled})


@pytest.mark.parametrize("unit_scale", [1e6, 1e8])
def test_allocate_budget_is_invariant_to_response_units(
    mmm_wrapper, dummy_idata, unit_scale
):
    """The default solver settings give the same allocation in any response units.

    Multiplying ``saturation_beta`` by ``unit_scale`` multiplies the media
    response, and so the objective, by that constant, as reporting the target
    in dollars instead of millions of dollars would. The optimum does not move,
    so the default ``minimize_kwargs`` must converge to it in both units and
    report the objective, its gradient and, when SciPy reports them, the
    multipliers in the rescaled units.
    """
    total_budget = 10.0
    budget_bounds = {
        "channel_1": (0.0, total_budget),
        "channel_2": (0.0, total_budget),
    }
    posterior = dummy_idata["posterior"].to_dataset()

    def optimizer_for(beta_scale):
        return BudgetOptimizer(
            model=CustomModelWrapper(
                base_model=mmm_wrapper.base_model,
                idata=_scaled(posterior, beta_scale),
                channels=mmm_wrapper.channel_columns,
            ),
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

    reference_optimizer = optimizer_for(1.0)
    # A tight solve in the original units locates the optimum.
    optimum = reference_optimizer.allocate_budget(
        total_budget=total_budget,
        budget_bounds=budget_bounds,
        minimize_kwargs={"options": {"ftol": 1e-12}},
    )
    reference = reference_optimizer.allocate_budget(
        total_budget=total_budget, budget_bounds=budget_bounds
    )
    rescaled = optimizer_for(unit_scale).allocate_budget(
        total_budget=total_budget, budget_bounds=budget_bounds
    )

    np.testing.assert_allclose(
        reference.budgets.values, optimum.budgets.values, atol=1e-3
    )
    np.testing.assert_allclose(
        rescaled.budgets.values, reference.budgets.values, atol=1e-3
    )
    assert rescaled.scipy_result.fun == pytest.approx(
        unit_scale * reference.scipy_result.fun, rel=1e-6
    )
    np.testing.assert_allclose(
        rescaled.scipy_result.jac, unit_scale * reference.scipy_result.jac, rtol=1e-4
    )
    # SLSQP reports the KKT multipliers from SciPy 1.16.
    if "multipliers" in reference.scipy_result:
        np.testing.assert_allclose(
            rescaled.scipy_result.multipliers,
            unit_scale * reference.scipy_result.multipliers,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "unit_scale, total_budget",
    [
        pytest.param(1e8, 20.0, id="1e8-units"),
        pytest.param(1e12, 0.0, id="1e12-units-no-total"),
    ],
)
def test_allocate_budget_meets_a_response_floor_in_any_response_units(
    mmm_wrapper, dummy_idata, unit_scale, total_budget
):
    """The least spend that reaches a response floor does not depend on the response units.

    SLSQP compares the summed constraint violation with ``ftol`` in the
    constraint's own units, so a floor of ``unit_scale * 30`` response units
    left the default solve unable to certify the optimum it had reached
    (#3397). Multiplying ``saturation_beta`` and the floor by ``unit_scale``
    changes the units only: the plan is the optimum a tight solve finds in
    the original units, the floor holds to a relative ``1e-8``, the
    constraint history reads the floor in the caller's units, and the
    multipliers, spend per response unit, are divided by ``unit_scale``. A
    minimum-spend problem has no use for ``total_budget``, so ``0`` with
    explicit bounds must work as well.
    """
    budget_bounds = {"channel_1": (0.0, 20.0), "channel_2": (0.0, 20.0)}
    posterior = dummy_idata["posterior"].to_dataset()

    def solve(beta_scale, minimize_kwargs=None):
        optimizer = BudgetOptimizer(
            model=CustomModelWrapper(
                base_model=mmm_wrapper.base_model,
                idata=_scaled(posterior, beta_scale),
                channels=mmm_wrapper.channel_columns,
            ),
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
            utility_function=lambda samples, budgets: -budgets.sum(),
            constraints=[_response_floor_constraint(30.0 * beta_scale)],
        )
        result = optimizer.allocate_budget(
            total_budget=total_budget,
            budget_bounds=budget_bounds,
            minimize_kwargs=minimize_kwargs,
            callback=True,
        )
        return optimizer, result

    _, optimum = solve(1.0, {"options": {"ftol": 1e-12}})
    _, reference = solve(1.0)
    optimizer, rescaled = solve(unit_scale)

    np.testing.assert_allclose(
        reference.budgets.values, optimum.budgets.values, rtol=1e-6
    )
    np.testing.assert_allclose(
        rescaled.budgets.values, reference.budgets.values, rtol=1e-6
    )
    residuals = optimizer.evaluate_plan(
        rescaled.budgets, total_budget=total_budget
    ).constraint_residuals
    assert residuals is not None
    assert residuals["response_floor"]["value"] >= -1e-8 * 30.0 * unit_scale
    np.testing.assert_allclose(
        rescaled.constraint_history["response_floor"][-1]["jac"],
        unit_scale * reference.constraint_history["response_floor"][-1]["jac"],
        rtol=1e-4,
    )
    # SLSQP reports the KKT multipliers from SciPy 1.16.
    if "multipliers" in reference.scipy_result:
        np.testing.assert_allclose(
            rescaled.scipy_result.multipliers,
            reference.scipy_result.multipliers / unit_scale,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "minimize_kwargs, channel_1_bounds, floor_read",
    [
        pytest.param(None, (0.0, 100.0), -0.09, id="default"),
        pytest.param({"options": {"ftol": 1e-9}}, (0.0, 100.0), -9.0, id="ftol"),
        pytest.param(None, (50.0, 50.0), -9.0, id="default-fixed-entry"),
    ],
)
def test_the_constraints_slsqp_reads(
    mmm_wrapper, monkeypatch, minimize_kwargs, channel_1_bounds, floor_read
):
    """Only the default tolerance divides a constraint by its scale.

    The budget sum is built with ``scale=1``, so SLSQP reads it in money
    whatever the tolerance: ``-97`` at a plan of ``[1, 2]`` against a total
    of 100. A floor of 10 on ``channel_1`` has no scale of its own: under the
    default tolerance SLSQP reads it divided by its steepest entry times that
    entry's size, ``1 * 100``, so ``-0.09``. A ``ftol`` the caller passes is
    absolute in each constraint's own units, so with one SLSQP reads ``-9``.
    So it does when the bounds fix ``channel_1``: an entry the solve cannot
    move does not count towards the scale.
    """
    real_minimize = budget_optimizer_module.minimize
    seen: list[list[dict]] = []

    def recorded_minimize(*args, **kwargs):
        seen.append(kwargs["constraints"])
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(budget_optimizer_module, "minimize", recorded_minimize)
    floor = Constraint(
        key="floor",
        constraint_type="ineq",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            budgets_sym.isel(channel=0) - 10.0
        ),
    )
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
        constraints=[floor, build_default_sum_constraint()],
    )
    optimizer.allocate_budget(
        total_budget=100.0,
        budget_bounds={"channel_1": channel_1_bounds, "channel_2": (0.0, 100.0)},
        minimize_kwargs=minimize_kwargs,
    )

    assert seen
    plan = np.array([1.0, 2.0])
    for constraints in seen:
        read = {c["key"]: float(c["fun"](plan)) for c in constraints}
        assert read == pytest.approx({"floor": floor_read, "default": -97.0})


@pytest.mark.parametrize(
    "jacobian, size, expected",
    [
        pytest.param([2.0, -3.0], [10.0, 20.0], 60.0, id="steepest-entry-times-size"),
        pytest.param([0.01, -0.02], [10.0, 20.0], 1.0, id="floored-at-one"),
        pytest.param([5.0, 1.0], [0.0, 20.0], 20.0, id="zero-size-entry"),
        pytest.param([np.nan, 1.0], [10.0, 20.0], 1.0, id="not-finite"),
    ],
)
def test_constraint_scale_from_jacobian(jacobian, size, expected):
    """The largest move one entry across its size makes in the constraint, at least one."""
    scale = price_schedule_module.constraint_scale_from_jacobian(
        np.array(jacobian), np.array(size)
    )
    assert scale == expected


def test_entry_sizes_without_a_total_uses_the_money_bounds():
    """A minimum-spend problem may pass no total, so money takes its size from its bounds."""
    variables = _hand_optimizer().optimization_variables
    size = price_schedule_module.entry_sizes(
        variables, np.array([0.0, 0.0]), np.array([20.0, 35.0]), 0.0
    )
    np.testing.assert_array_equal(size, [20.0, 35.0])


@pytest.mark.parametrize("scale", [0.0, np.nan, True, "2"])
def test_constraint_refuses_a_scale_that_is_not_positive_and_finite(scale):
    with pytest.raises(ValueError, match="scale"):
        Constraint(
            key="floor",
            constraint_type="ineq",
            constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
                budgets_sym.sum()
            ),
            scale=scale,
        )


def test_allocate_budget_reports_multipliers_in_each_constraints_units(mmm_wrapper):
    """The multipliers come back per unit of each constraint as written.

    SciPy lists the equality multipliers first. The cap is declared first and
    written in thousandths of a money unit, so its scale is ``1000 * 100``
    while the budget sum's is 1: pairing the scales in declaration order
    would put both multipliers off by a factor of ``1e5``. A solve with a
    caller ``ftol`` divides nothing and gives the reference.
    """
    cap = Constraint(
        key="cap",
        constraint_type="ineq",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            1000.0 * (40.0 - budgets_sym.isel(channel=0))
        ),
    )
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
        constraints=[cap, build_default_sum_constraint()],
    )
    budget_bounds = {"channel_1": (0.0, 100.0), "channel_2": (0.0, 100.0)}

    default = optimizer.allocate_budget(total_budget=100.0, budget_bounds=budget_bounds)
    unscaled = optimizer.allocate_budget(
        total_budget=100.0,
        budget_bounds=budget_bounds,
        minimize_kwargs={"options": {"ftol": 1e-12}},
    )

    # Unconstrained, channel_1 would take 59 of the 100.
    np.testing.assert_allclose(default.budgets.values, [40.0, 60.0], atol=1e-6)
    np.testing.assert_allclose(unscaled.budgets.values, [40.0, 60.0], atol=1e-6)
    # SLSQP reports the KKT multipliers from SciPy 1.16.
    if "multipliers" in unscaled.scipy_result:
        np.testing.assert_allclose(
            default.scipy_result.multipliers,
            unscaled.scipy_result.multipliers,
            rtol=1e-4,
        )


def _steep_channel_optimizer(**kwargs) -> tuple[BudgetOptimizer, list[str]]:
    """Optimizer where ``c1`` is about 1e5 times steeper than ``c2`` and ``c3`` at x0.

    ``c1`` saturates on the way to the optimum, so the default solve rescales
    the objective at ``x0`` and then solves once more from the first solution.
    """
    channels = ["c1", "c2", "c3"]
    n_dates = 10
    X = pd.DataFrame(
        {
            "date_week": pd.date_range("2024-01-01", periods=n_dates, freq="W"),
            **{channel: np.linspace(0, 1, n_dates) for channel in channels},
        }
    )
    mmm = MMM(
        date_column="date_week",
        channel_columns=channels,
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(X=X, y=pd.Series(np.ones(n_dates), name="y"))
    coords = {"chain": [0], "draw": [0], "channel": channels}
    dims = ("chain", "draw", "channel")
    posterior = xr.Dataset(
        {
            "saturation_lam": xr.DataArray(
                [[[1.0, 0.05, 0.08]]], dims=dims, coords=coords
            ),
            "saturation_beta": xr.DataArray(
                [[[1e9, 1.0, 1.0]]], dims=dims, coords=coords
            ),
            "adstock_alpha": xr.DataArray(
                [[[0.5, 0.6, 0.7]]], dims=dims, coords=coords
            ),
        }
    )
    optimizer = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=mmm.model,
            idata=xr.DataTree.from_dict({"/posterior": posterior}),
            channels=channels,
        ),
        num_periods=8,
        response_variable="total_media_contribution_original_scale",
        **kwargs,
    )
    return optimizer, channels


def test_allocate_budget_converges_when_one_channel_is_far_steeper_at_x0(monkeypatch):
    """The default rescaling does not stop early in the flatter channels.

    A scale fixed at ``x0`` would stop SLSQP before it splits the rest of the
    budget between ``c2`` and ``c3``. At the optimum, ``c1`` and ``c3`` have
    equal marginal responses and ``c2`` gets nothing. The second solve is kept,
    and the iteration and evaluation counts include both solves.
    """
    optimizer, channels = _steep_channel_optimizer()
    real_minimize = budget_optimizer_module.minimize
    solves: list[OptimizeResult] = []

    def recorded_minimize(*args, **kwargs):
        solve = real_minimize(*args, **kwargs)
        solves.append(OptimizeResult(solve))
        return solve

    monkeypatch.setattr(budget_optimizer_module, "minimize", recorded_minimize)

    result = optimizer.allocate_budget(
        total_budget=60.0,
        budget_bounds={channel: (0.0, 60.0) for channel in channels},
    )

    assert result.scipy_result.success
    np.testing.assert_allclose(result.budgets.values, [42.141, 0.0, 17.859], atol=1e-2)
    assert len(solves) == 2
    first, polish = solves
    assert result.scipy_result.nit == first.nit + polish.nit
    assert result.scipy_result.nfev == first.nfev + polish.nfev
    assert result.scipy_result.njev == first.njev + polish.njev
    # KKT, in objective units with the kept solve's scale: the budget multiplier
    # equals the common marginal response of the funded channels.
    if "multipliers" in result.scipy_result:
        np.testing.assert_allclose(
            result.scipy_result.multipliers[0],
            result.scipy_result.jac[[0, 2]],
            rtol=1e-3,
        )


def test_the_second_solve_reads_the_constraints_as_the_first_did(monkeypatch):
    """The second solve changes the objective's scale, not the constraints'.

    The cap on ``c1`` is written in thousandths of a money unit and has no
    scale of its own, so both solves read it divided by the scale taken at
    the start: at the solution they read the same value.
    """
    cap = Constraint(
        key="cap",
        constraint_type="ineq",
        constraint_fun=lambda budgets_sym, total_budget_sym, optimizer: (
            1000.0 * (59.0 - budgets_sym.isel(channel=0))
        ),
    )
    optimizer, channels = _steep_channel_optimizer(
        constraints=[cap, build_default_sum_constraint()]
    )
    real_minimize = budget_optimizer_module.minimize
    seen: list[list[dict]] = []

    def recorded_minimize(*args, **kwargs):
        seen.append(kwargs["constraints"])
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(budget_optimizer_module, "minimize", recorded_minimize)
    result = optimizer.allocate_budget(
        total_budget=60.0,
        budget_bounds={channel: (0.0, 60.0) for channel in channels},
    )

    assert len(seen) == 2
    first, second = (
        {c["key"]: float(c["fun"](result.scipy_result.x)) for c in constraints}
        for constraints in seen
    )
    assert second == first


def test_allocate_budget_keeps_the_first_solve_when_the_second_fails(monkeypatch):
    """A failed second solve does not discard a successful first one.

    The allocation is the first solve's, the result is a success, and the
    iteration and evaluation counts include both solves.
    """
    optimizer, channels = _steep_channel_optimizer()
    real_minimize = budget_optimizer_module.minimize
    solves: list[OptimizeResult] = []

    def minimize_with_failing_polish(*args, **kwargs):
        solve = real_minimize(*args, **kwargs)
        solves.append(OptimizeResult(solve))
        if len(solves) == 2:
            solve.success = False
            solve.message = "Iteration limit reached"
        return solve

    monkeypatch.setattr(
        budget_optimizer_module, "minimize", minimize_with_failing_polish
    )

    result = optimizer.allocate_budget(
        total_budget=60.0,
        budget_bounds={channel: (0.0, 60.0) for channel in channels},
    )

    assert len(solves) == 2
    first, polish = solves
    assert result.scipy_result.success
    np.testing.assert_allclose(result.budgets.values, first.x)
    assert result.scipy_result.nit == first.nit + polish.nit
    assert result.scipy_result.nfev == first.nfev + polish.nfev
    assert result.scipy_result.njev == first.njev + polish.njev


def test_set_posterior_rebinds_without_recompile(mmm_wrapper, dummy_idata):
    """``set_posterior`` swaps the draws under the compiled objective.

    The first call moves the draws into shared variables, which recompiles
    once; every later call keeps the compiled objective object.  After each
    swap the optimizer must agree with a fresh optimizer built on that
    posterior.  The second posterior also has a different number of draws.

    The budget is large enough that the optimum is interior: at a vertex the
    allocation only encodes which channel wins, so a wrong rebind would go
    unnoticed by the allocation assertion.
    """
    total_budget = 60.0
    posterior = dummy_idata["posterior"].to_dataset()
    first = _scaled(posterior.isel(draw=[0]), [3.0, 0.5])
    second = _scaled(posterior, [0.5, 3.0])

    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    assert optimizer._shared_posterior is None  # constants until asked
    constant_objective = optimizer._objective_and_grad
    baseline, _ = optimizer.allocate_budget(total_budget=total_budget)

    def fresh(idata):
        return BudgetOptimizer(
            model=CustomModelWrapper(
                base_model=mmm_wrapper.base_model,
                idata=idata,
                channels=mmm_wrapper.channel_columns,
            ),
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        ).allocate_budget(total_budget=total_budget)

    optimizer.set_posterior(first)
    assert optimizer._objective_and_grad is not constant_objective  # one recompile
    shared_objective = optimizer._objective_and_grad
    assert optimizer.idata is first
    rebound, rebound_res = optimizer.allocate_budget(total_budget=total_budget)
    expected, expected_res = fresh(first)
    np.testing.assert_allclose(rebound.values, expected.values, rtol=1e-6)
    assert rebound_res.fun == pytest.approx(expected_res.fun, rel=1e-6)
    assert not np.allclose(rebound.values, baseline.values)

    optimizer.set_posterior(second)
    assert optimizer._objective_and_grad is shared_objective  # no recompile
    rebound, rebound_res = optimizer.allocate_budget(total_budget=total_budget)
    expected, expected_res = fresh(second)
    np.testing.assert_allclose(rebound.values, expected.values, rtol=1e-6)
    assert rebound_res.fun == pytest.approx(expected_res.fun, rel=1e-6)


def test_set_posterior_custom_constraint_follows_rebind(mmm_wrapper, dummy_idata):
    """A constraint built from ``extract_response_distribution`` reads the new draws."""

    def mean_response_floor(budgets_sym, total_budget_sym, optimizer):
        response = optimizer.extract_response_distribution(
            "total_media_contribution_original_scale"
        )
        return response.mean() - 1.0

    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
        constraints=[
            Constraint(
                key="floor", constraint_type="ineq", constraint_fun=mean_response_floor
            ),
            build_default_sum_constraint(),
        ],
    )
    x = np.array([1.0, 1.0])

    def compiled_floor():
        return next(c for c in optimizer._compiled_constraints if c["key"] == "floor")

    floor = compiled_floor()
    before = float(floor["fun"](x))

    posterior = dummy_idata["posterior"].to_dataset()
    optimizer.set_posterior(_scaled(posterior, 4.0))
    floor = compiled_floor()
    after_first = float(floor["fun"](x))
    assert after_first != pytest.approx(before)

    optimizer.set_posterior(_scaled(posterior, 8.0))
    assert compiled_floor() is floor
    assert float(floor["fun"](x)) != pytest.approx(after_first)


def _two_response_optimizer(posterior, *, constraints=None):
    """An optimizer whose objective reads ``beta`` and whose inspection reads ``gamma``."""
    channels = ["a", "b"]
    n_dates = 3
    with pm.Model(coords={"channel": channels}) as base_model:
        base_model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, 2)), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", dims="channel")
        gamma = pmd.Normal("gamma", dims="channel")
        pmd.Deterministic(
            "total_media_contribution_original_scale",
            (channel_data * beta).sum(),
        )
        pmd.Deterministic("inspection", (channel_data * gamma).sum())

    return BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=base_model,
            idata=xr.DataTree.from_dict({"/posterior": posterior}),
            channels=channels,
        ),
        num_periods=n_dates,
        response_variable="total_media_contribution_original_scale",
        constraints=constraints or [],
    )


def _two_response_posterior(*, beta=(1.0, 1.0), gamma=None):
    data_vars = {
        "beta": (("chain", "draw", "channel"), np.asarray(beta, float)[None, None]),
    }
    if gamma is not None:
        data_vars["gamma"] = (
            ("chain", "draw", "channel"),
            np.asarray(gamma, float)[None, None],
        )
    return xr.Dataset(data_vars, coords={"channel": ["a", "b"]})


def test_set_posterior_ignores_a_stale_public_inspection():
    """A public inspection extraction must not pin its variables on the first rebind.

    ``extract_response_distribution("inspection")`` returns a graph on constant
    draws before the first rebind.  That rebind builds a fresh conditioned
    model and recompiles only the objective and the current constraints from
    it, so a posterior without ``gamma`` is accepted.
    """
    optimizer = _two_response_optimizer(_two_response_posterior(gamma=(1.0, 1.0)))
    optimizer.extract_response_distribution("inspection")
    thinned = xr.DataTree.from_dict({"/posterior": _two_response_posterior()})

    optimizer.set_posterior(thinned)

    assert optimizer.idata is thinned


def test_set_posterior_ignores_a_replaced_custom_constraint():
    """A custom constraint replaced by ``set_constraints`` leaves no stale extraction.

    The constraint extracts ``inspection``, which reads ``gamma``.  After
    ``set_constraints`` replaces it, the first rebind must not rebuild the
    dropped graph, so a posterior without ``gamma`` is accepted.
    """

    def inspection_floor(budgets_sym, total_budget_sym, optimizer):
        return optimizer.extract_response_distribution("inspection").mean() - 1.0

    optimizer = _two_response_optimizer(
        _two_response_posterior(gamma=(1.0, 1.0)),
        constraints=[
            Constraint(
                key="inspection_floor",
                constraint_type="ineq",
                constraint_fun=inspection_floor,
            )
        ],
    )
    optimizer.set_constraints([build_default_sum_constraint()])
    thinned = xr.DataTree.from_dict({"/posterior": _two_response_posterior()})

    optimizer.set_posterior(thinned)

    assert optimizer.idata is thinned


def test_shared_rebind_after_eviction_updates_the_objective(monkeypatch):
    """An ad-hoc response that evicts the objective's graph must not leave it stale.

    With a cache of one entry, an ad-hoc response that reads ``gamma`` evicts
    the objective's graph from the conditioned model's cache.  The objective
    compiled before the eviction still reads the shared draws, so the next
    rebinds must reach it: it has to match a fresh optimizer built on the
    final draws.
    """
    optimizer = _two_response_optimizer(_two_response_posterior(gamma=(1.0, 1.0)))
    plan = xr.DataArray([30.0, 70.0], dims=["channel"], coords={"channel": ["a", "b"]})
    optimizer.set_posterior(
        xr.DataTree.from_dict(
            {"/posterior": _two_response_posterior(beta=(2.0, 2.0), gamma=(1.0, 1.0))}
        )
    )

    monkeypatch.setattr("pymc_marketing.pytensor_utils._GRAPH_CACHE_SIZE", 1)
    optimizer.evaluate_response_distribution(plan, "inspection")

    optimizer.set_posterior(
        xr.DataTree.from_dict(
            {"/posterior": _two_response_posterior(beta=(3.0, 3.0), gamma=(1.0, 1.0))}
        )
    )
    final = _two_response_posterior(beta=(4.0, 4.0), gamma=(1.0, 1.0))
    optimizer.set_posterior(xr.DataTree.from_dict({"/posterior": final}))

    fresh = _two_response_optimizer(final)
    assert optimizer.evaluate_plan(plan).objective == pytest.approx(
        fresh.evaluate_plan(plan).objective
    )


def test_set_posterior_accepts_bare_posterior_dataset(mmm_wrapper, dummy_idata):
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    optimizer.set_posterior(dummy_idata["posterior"].to_dataset().isel(draw=[1]))
    assert isinstance(optimizer.idata, xr.DataTree)
    assert optimizer.idata["posterior"].sizes["draw"] == 1


def test_set_posterior_keeps_the_auto_detected_mask(mmm_wrapper, dummy_idata):
    """The mask is fixed at construction; a posterior implying another is solved on it.

    The mask defines the decision vector the graphs were compiled for, so a
    rebind never re-derives it.  Changing the mask means building a new
    optimizer, which is what a caller who wants the other decision problem
    does anyway.
    """
    posterior = dummy_idata["posterior"].to_dataset()

    def with_contributions(per_channel):
        contribution = posterior["channel_contribution"] * xr.DataArray(
            per_channel, dims="channel", coords={"channel": posterior["channel"]}
        )
        return xr.DataTree.from_dict(
            {"/posterior": posterior.assign(channel_contribution=contribution)}
        )

    def optimizer_on(idata):
        return BudgetOptimizer(
            model=CustomModelWrapper(
                base_model=mmm_wrapper.base_model,
                idata=idata,
                channels=mmm_wrapper.channel_columns,
            ),
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
        )

    optimizer = optimizer_on(with_contributions([1.0, 0.0]))
    assert optimizer.budgets_to_optimize.values.tolist() == [True, False]

    swapped = with_contributions([0.0, 1.0])
    optimizer.set_posterior(swapped)
    assert optimizer.idata is swapped
    assert optimizer.budgets_to_optimize.values.tolist() == [True, False]  # pinned
    allocation, _ = optimizer.allocate_budget(total_budget=60.0)
    assert allocation.values.tolist() == [60.0, 0.0]  # the old decision vector

    # A fresh optimizer on the same posterior picks the other cell.
    assert optimizer_on(swapped).budgets_to_optimize.values.tolist() == [False, True]


def test_set_posterior_requires_every_bound_variable(mmm_wrapper, dummy_idata):
    """A posterior missing a bound variable is refused and nothing is committed.

    This is the first call, which recompiles: a failure part-way through must
    not leave a half-populated shared posterior behind, or every later call
    would take the rebind-only path and swap variables the compiled objective
    never reads.
    """
    total_budget = 60.0
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    construction_idata = optimizer.idata
    constant_objective = optimizer._objective_and_grad
    compiled_constraints = optimizer._compiled_constraints
    baseline, baseline_res = optimizer.allocate_budget(total_budget=total_budget)

    posterior = dummy_idata["posterior"].to_dataset()
    without_beta = xr.DataTree.from_dict(
        {"/posterior": posterior.drop_vars("saturation_beta")}
    )
    with pytest.raises(KeyError, match="saturation_beta"):
        optimizer.set_posterior(without_beta)

    # Nothing changed: no holder, same idata, same compiled graphs.
    assert optimizer._shared_posterior is None
    assert optimizer.idata is construction_idata
    assert optimizer._objective_and_grad is constant_objective
    assert optimizer._compiled_constraints is compiled_constraints
    after, after_res = optimizer.allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(after.values, baseline.values)
    assert after_res.fun == pytest.approx(baseline_res.fun)

    # And the next call takes the first-call path again, so the compiled
    # objective really does follow the new draws.
    good = _scaled(posterior, [3.0, 0.5])
    optimizer.set_posterior(good)
    assert optimizer._shared_posterior is not None
    assert optimizer.idata is good
    rebound, rebound_res = optimizer.allocate_budget(total_budget=total_budget)
    expected, expected_res = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=mmm_wrapper.base_model,
            idata=good,
            channels=mmm_wrapper.channel_columns,
        ),
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    ).allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(rebound.values, expected.values, rtol=1e-6)
    assert rebound_res.fun == pytest.approx(expected_res.fun, rel=1e-6)
    assert not np.allclose(rebound.values, baseline.values)


def test_a_failing_recompile_rolls_back_the_whole_rebind(
    mmm_wrapper, dummy_idata, monkeypatch
):
    """A first rebind whose recompile raises leaves nothing behind.

    The recompile against the fresh conditioned model raises before any draw is
    rebound.  The objective, the constraints and the response cache must all
    return to their construction state, and a retry must take the first-rebind
    path again.
    """
    total_budget = 60.0
    optimizer = BudgetOptimizer(
        model=mmm_wrapper,
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    construction_idata = optimizer.idata
    constant_objective = optimizer._objective_and_grad
    constraints = optimizer._constraints
    compiled_constraints = optimizer._compiled_constraints

    posterior = dummy_idata["posterior"].to_dataset()
    new = _scaled(posterior, 2.0)

    def boom(self):
        raise RuntimeError("recompile failed")

    monkeypatch.setattr(BudgetOptimizer, "_compile_objective_and_grad", boom)
    with pytest.raises(RuntimeError, match="recompile failed"):
        optimizer.set_posterior(new)
    monkeypatch.undo()

    assert optimizer._shared_posterior is None
    assert optimizer.idata is construction_idata
    assert optimizer._objective_and_grad is constant_objective
    assert optimizer._constraints is constraints
    assert optimizer._compiled_constraints is compiled_constraints

    optimizer.set_posterior(new)
    assert optimizer._shared_posterior is not None
    assert optimizer._objective_and_grad is not constant_objective
    rebound, rebound_res = optimizer.allocate_budget(total_budget=total_budget)
    expected, expected_res = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=mmm_wrapper.base_model,
            idata=new,
            channels=mmm_wrapper.channel_columns,
        ),
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    ).allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(rebound.values, expected.values, rtol=1e-6)
    assert rebound_res.fun == pytest.approx(expected_res.fun, rel=1e-6)


def test_set_posterior_accepts_a_posterior_without_channel_contribution(
    mmm_wrapper, dummy_idata
):
    """A posterior thinned to the free RVs the graphs read is accepted.

    Without ``channel_contribution`` the new posterior implies nothing about
    the auto-detected mask, so there is nothing to compare, and the
    posterior-derived mask in use is kept.
    """
    posterior = dummy_idata["posterior"].to_dataset()
    narrow = posterior.assign(
        channel_contribution=posterior["channel_contribution"]
        * xr.DataArray(
            [1.0, 0.0], dims="channel", coords={"channel": posterior["channel"]}
        )
    )
    optimizer = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=mmm_wrapper.base_model,
            idata=xr.DataTree.from_dict({"/posterior": narrow}),
            channels=mmm_wrapper.channel_columns,
        ),
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    assert optimizer._mask_auto_detected
    assert optimizer.budgets_to_optimize.values.tolist() == [True, False]

    thinned = _scaled(narrow.drop_vars("channel_contribution"), 4.0)
    optimizer.set_posterior(thinned)
    assert optimizer.idata is thinned
    assert optimizer.budgets_to_optimize.values.tolist() == [True, False]  # kept


def test_an_ad_hoc_evaluation_before_the_first_rebind_does_not_pin_it():
    """An ad-hoc evaluation on constant draws leaves the first rebind free.

    ``noise_thing`` reads ``gamma``, which the objective does not.  Before the
    first rebind its graph bakes the draws in as constants, and the first
    rebind drops it with them, so a posterior thinned to the objective's
    variables is accepted and evaluated, as on ``main``.
    """
    optimizer, plan, posterior = _ad_hoc_response_optimizer()
    optimizer.evaluate_response_distribution(plan, "noise_thing")

    thinned = xr.DataTree.from_dict(
        {
            "/posterior": posterior.assign(beta=posterior["beta"] * 2.0).drop_vars(
                "gamma"
            )
        }
    )
    optimizer.set_posterior(thinned)

    assert optimizer.idata is thinned
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan).to_numpy(), 800.0
    )


def test_an_ad_hoc_evaluation_after_the_first_rebind_follows_and_pins_its_draws():
    """After the first rebind an ad-hoc function reads the shared draws.

    It follows a later swap without being rebuilt, and the variables it reads
    are bound like the objective's, as on ``main``: a posterior without
    ``gamma`` is refused and leaves the optimizer, its objective and the ad-hoc
    function on the previous draws.
    """
    optimizer, plan, posterior = _ad_hoc_response_optimizer()
    optimizer.set_posterior(xr.DataTree.from_dict({"/posterior": posterior}))
    before = optimizer.evaluate_response_distribution(plan, "noise_thing")

    shifted = xr.DataTree.from_dict(
        {"/posterior": posterior.assign(gamma=posterior["gamma"] + 5.0)}
    )
    optimizer.set_posterior(shifted)
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan, "noise_thing").to_numpy(),
        before.to_numpy() + 5.0,
    )

    thinned = xr.DataTree.from_dict({"/posterior": posterior.drop_vars("gamma")})
    with pytest.raises(KeyError, match="gamma"):
        optimizer.set_posterior(thinned)

    assert optimizer.idata is shifted
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan, "noise_thing").to_numpy(),
        before.to_numpy() + 5.0,
    )
    assert optimizer.evaluate_plan(plan).objective == pytest.approx(-400.0)


def _ad_hoc_response_optimizer(constraints=None):
    """The model, posterior and plan of the ad-hoc response tests.

    ``noise_thing`` reads ``gamma``, which the objective does not.  With every
    ``beta`` at one, the objective's response at ``plan`` is 400.
    """
    n_dates = 4
    channels = ["a", "b"]
    with pm.Model(coords={"channel": channels}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, 2)), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        gamma = pmd.Normal("gamma", 0.0, 1.0)
        pmd.Deterministic(
            "total_media_contribution_original_scale", (channel_data * beta).sum()
        )
        pmd.Deterministic("noise_thing", gamma + (channel_data * beta).sum())

    posterior = xr.Dataset(
        {
            "beta": (("chain", "draw", "channel"), np.ones((2, 2, 2))),
            "gamma": (("chain", "draw"), np.ones((2, 2))),
        },
        coords={"channel": channels},
    )
    optimizer = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=model,
            idata=xr.DataTree.from_dict({"/posterior": posterior}),
            channels=channels,
        ),
        num_periods=n_dates,
        response_variable="total_media_contribution_original_scale",
        constraints=constraints if constraints is not None else [],
    )
    plan = xr.DataArray([30.0, 70.0], dims=["channel"], coords={"channel": channels})
    return optimizer, plan, posterior


def _response_floor_constraint(floor):
    """An inequality constraint that reads the posterior: mean response minus ``floor``."""

    def response_floor(budgets_sym, total_budget_sym, optimizer):
        response = optimizer.extract_response_distribution(
            "total_media_contribution_original_scale"
        )
        return response.mean() - floor

    return Constraint(
        key="response_floor", constraint_type="ineq", constraint_fun=response_floor
    )


@pytest.mark.parametrize("original_rebound", [False, True])
def test_a_shallow_copy_follows_its_own_posterior(original_rebound):
    """A copy owns its binding, so a rebind moves only its own draws.

    pydantic's ``model_copy`` shares private attributes by default, which would
    leave both optimizers on one conditioned model: the clone would optimize the
    old draws while reporting the new ones, and the original would move to a
    posterior its ``idata`` does not hold.  The constraint reads the posterior
    too, so a copy that recompiled only its objective would keep evaluating it
    on the original's draws.  The original may still bake its draws in, or
    already read shared ones.
    """
    optimizer, plan, posterior = _ad_hoc_response_optimizer(
        constraints=[_response_floor_constraint(100.0), build_default_sum_constraint()]
    )
    if original_rebound:
        optimizer.set_posterior(xr.DataTree.from_dict({"/posterior": posterior}))
    scaled = xr.DataTree.from_dict(
        {"/posterior": posterior.assign(beta=posterior["beta"] * 3.0)}
    )

    clone = optimizer.model_copy()
    # The copy's constraints close over its own total budget, also before its
    # first rebind: the plan meets a total of 100 on the copy.
    residuals = clone.evaluate_plan(plan, total_budget=100.0).constraint_residuals
    assert residuals is not None
    assert residuals["default"]["value"] == pytest.approx(0.0)
    clone.set_posterior(scaled)

    np.testing.assert_allclose(
        clone.evaluate_response_distribution(plan).to_numpy(), 1200.0
    )
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan).to_numpy(), 400.0
    )
    clone_eval = clone.evaluate_plan(plan, total_budget=100.0)
    original_eval = optimizer.evaluate_plan(plan, total_budget=100.0)
    assert clone_eval.objective == pytest.approx(-1200.0)
    assert original_eval.objective == pytest.approx(-400.0)
    residuals = clone_eval.constraint_residuals
    assert residuals is not None
    assert residuals["response_floor"]["value"] == pytest.approx(1100.0)
    residuals = original_eval.constraint_residuals
    assert residuals is not None
    assert residuals["response_floor"]["value"] == pytest.approx(300.0)


def _fail_once_after_the_conditioned_rebind(monkeypatch, error):
    """Make the next ``ConditionedModel.set_posterior`` write the draws, then raise.

    Only that call fails, so the optimizer's own rollback can rebind.
    """
    original = ConditionedModel.set_posterior
    failed = []

    def rebind_then_fail(self, idata):
        original(self, idata)
        if not failed:
            failed.append(True)
            raise error("after the conditioned rebind")

    monkeypatch.setattr(ConditionedModel, "set_posterior", rebind_then_fail)


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError, id="exception"),
        pytest.param(KeyboardInterrupt, id="interrupt"),
    ],
)
def test_a_failed_first_rebind_leaves_the_optimizer_as_built(error, monkeypatch):
    """A failure after the first rebind wrote the new draws leaves the constant graphs.

    The objective and the response functions keep the construction draws and
    ``idata`` is unchanged.  The next rebind takes the first-rebind path again,
    so it evaluates the new draws rather than keeping the constant graphs.
    """
    optimizer, plan, posterior = _ad_hoc_response_optimizer()
    before_idata = optimizer.idata
    old = optimizer.evaluate_response_distribution(plan)
    new = xr.DataTree.from_dict({"/posterior": posterior * 2.0})

    with monkeypatch.context() as patch:
        _fail_once_after_the_conditioned_rebind(patch, error)
        with pytest.raises(error, match="after the conditioned rebind"):
            optimizer.set_posterior(new)

    assert optimizer.idata is before_idata
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan).to_numpy(), old.to_numpy()
    )
    assert optimizer.evaluate_plan(plan).objective == pytest.approx(-400.0)

    optimizer.set_posterior(new)

    assert optimizer.idata is new
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan).to_numpy(), 2.0 * old.to_numpy()
    )
    assert optimizer.evaluate_plan(plan).objective == pytest.approx(-800.0)


def test_a_failed_later_rebind_puts_the_previous_draws_back(monkeypatch):
    """A failure after a later rebind wrote the new draws restores the previous ones.

    The later rebind swaps the draws in place, so the optimizer has to write
    the previous ones back: the objective, the ad-hoc function and ``idata``
    all report the last successful rebind.
    """
    optimizer, plan, posterior = _ad_hoc_response_optimizer()
    optimizer.set_posterior(xr.DataTree.from_dict({"/posterior": posterior}))
    before_idata = optimizer.idata
    before = optimizer.evaluate_response_distribution(plan)
    before_adhoc = optimizer.evaluate_response_distribution(plan, "noise_thing")

    with monkeypatch.context() as patch:
        _fail_once_after_the_conditioned_rebind(patch, RuntimeError)
        with pytest.raises(RuntimeError, match="after the conditioned rebind"):
            optimizer.set_posterior(
                xr.DataTree.from_dict({"/posterior": posterior * 2.0})
            )

    assert optimizer.idata is before_idata
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan).to_numpy(), before.to_numpy()
    )
    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan, "noise_thing").to_numpy(),
        before_adhoc.to_numpy(),
    )
    assert optimizer.evaluate_plan(plan).objective == pytest.approx(-400.0)


def test_a_one_shot_evaluation_follows_a_reordered_rebind():
    """A reordered rebind is realigned before an ad-hoc graph reads it.

    The ad-hoc graph is extracted after the rebind, from the stored posterior.
    A posterior stored as ``(b, a)`` used to read ``beta`` by position.
    That gave 640 for ``noise_thing`` where the objective gave 960.
    """
    n_dates = 4
    channels = ["a", "b"]
    with pm.Model(coords={"channel": channels}) as model:
        model.add_coord("date", length=n_dates)
        channel_data = pmd.Data(
            "channel_data", np.ones((n_dates, 2)), dims=("date", "channel")
        )
        beta = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        gamma = pmd.Normal("gamma", 0.0, 1.0)
        pmd.Deterministic(
            "total_media_contribution_original_scale", (channel_data * beta).sum()
        )
        pmd.Deterministic("noise_thing", gamma + (channel_data * beta).sum())

    posterior = xr.Dataset(
        {
            "beta": (
                ("chain", "draw", "channel"),
                np.array([1.0, 3.0])[None, None],
            ),
            "gamma": (("chain", "draw"), np.zeros((1, 1))),
        },
        coords={"channel": channels},
    )
    optimizer = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=model,
            idata=xr.DataTree.from_dict({"/posterior": posterior}),
            channels=channels,
        ),
        num_periods=n_dates,
        response_variable="total_media_contribution_original_scale",
    )
    optimizer.set_posterior(
        xr.DataTree.from_dict({"/posterior": posterior.isel(channel=[1, 0])})
    )
    plan = xr.DataArray([30.0, 70.0], dims=["channel"], coords={"channel": channels})

    np.testing.assert_allclose(
        optimizer.evaluate_response_distribution(plan, "noise_thing").values,
        optimizer.evaluate_response_distribution(plan).values,
    )


def test_set_posterior_fallback_mask_is_not_compared(mmm_wrapper, dummy_idata):
    """A mask that fell back to every cell at construction stays every cell.

    When the construction posterior had no ``channel_contribution``, the mask
    is the all-ones fallback.  A later posterior that does carry the variable
    is solved on that mask like any other rebind.
    """
    posterior = dummy_idata["posterior"].to_dataset()
    without = posterior.drop_vars("channel_contribution")
    narrower = posterior.assign(
        channel_contribution=posterior["channel_contribution"]
        * xr.DataArray(
            [1.0, 0.0], dims="channel", coords={"channel": posterior["channel"]}
        )
    )
    optimizer = BudgetOptimizer(
        model=CustomModelWrapper(
            base_model=mmm_wrapper.base_model,
            idata=xr.DataTree.from_dict({"/posterior": without}),
            channels=mmm_wrapper.channel_columns,
        ),
        num_periods=30,
        response_variable="total_media_contribution_original_scale",
    )
    assert optimizer._mask_auto_detected
    assert optimizer.budgets_to_optimize.values.tolist() == [True, True]

    optimizer.set_posterior(xr.DataTree.from_dict({"/posterior": narrower}))
    assert optimizer.budgets_to_optimize.values.tolist() == [True, True]  # pinned


def test_set_posterior_first_call_is_validated_like_later_calls(
    mmm_wrapper, dummy_idata
):
    """The first call goes through the same alignment and checks as every later one.

    The compile runs on the construction posterior and the new draws arrive
    through the validated rebind path, so a reordered ``channel`` axis is
    realigned on the first call too, and a resized axis is refused with a
    full rollback instead of being bound and failing later inside pytensor.
    """
    total_budget = 60.0
    posterior = dummy_idata["posterior"].to_dataset()
    ordered = _scaled(posterior, [3.0, 0.5])
    reordered = xr.DataTree.from_dict(
        {"/posterior": ordered["posterior"].to_dataset().isel(channel=[1, 0])}
    )
    assert reordered["posterior"]["channel"].values.tolist() == [
        "channel_2",
        "channel_1",
    ]

    def optimizer(**kwargs):
        return BudgetOptimizer(
            model=mmm_wrapper,
            num_periods=30,
            response_variable="total_media_contribution_original_scale",
            **kwargs,
        )

    reference, _ = optimizer().allocate_budget(total_budget=total_budget)

    first = optimizer()
    first.set_posterior(ordered)
    expected, expected_res = first.allocate_budget(total_budget=total_budget)
    assert not np.allclose(expected.values, reference.values)

    on_first_call = optimizer()
    on_first_call.set_posterior(reordered)
    got, got_res = on_first_call.allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(got.values, expected.values, rtol=1e-6)
    assert got_res.fun == pytest.approx(expected_res.fun, rel=1e-6)

    on_second_call = optimizer()
    on_second_call.set_posterior(ordered)
    on_second_call.set_posterior(reordered)
    got, got_res = on_second_call.allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(got.values, expected.values, rtol=1e-6)
    assert got_res.fun == pytest.approx(expected_res.fun, rel=1e-6)

    # A user-supplied mask bypasses the mask gate, so this is the shape check
    # in SharedPosterior doing the refusing -- and the rollback holding.
    mask = xr.DataArray(
        [True, True], dims="channel", coords={"channel": posterior["channel"]}
    )
    with_mask = optimizer(budgets_to_optimize=mask)
    construction_idata = with_mask.idata
    constant_objective = with_mask._objective_and_grad
    one_channel = xr.DataTree.from_dict({"/posterior": posterior.isel(channel=[0])})
    with pytest.raises(ValueError, match=r"channel labels"):
        with_mask.set_posterior(one_channel)
    assert with_mask._shared_posterior is None
    assert with_mask.idata is construction_idata
    assert with_mask._objective_and_grad is constant_objective
    after, _ = with_mask.allocate_budget(total_budget=total_budget)
    np.testing.assert_allclose(after.values, reference.values)


def _check(
    right,
    left=None,
    *,
    x=(5.0, 3.0, 2.0),
    low=(0.0, 0.0, 0.0),
    high=(10.0, 10.0, 10.0),
    pinned=(True, False, False),
    equalities=((1.0, 1.0, 1.0),),
    active=(),
    size=(10.0, 10.0, 10.0),
):
    right = np.asarray(right, dtype=float)
    return entries_leaving_breakpoints(
        right=right,
        left=right if left is None else np.asarray(left, dtype=float),
        x=np.asarray(x, dtype=float),
        low=np.asarray(low, dtype=float),
        high=np.asarray(high, dtype=float),
        pinned=np.asarray(pinned),
        equalities=[np.asarray(row, dtype=float) for row in equalities],
        active_inequalities=[np.asarray(row, dtype=float) for row in active],
        size=np.asarray(size, dtype=float),
    )


@pytest.mark.parametrize(
    "kwargs, up, down",
    [
        pytest.param(
            dict(right=[-0.5, -1.0, -1.0], left=[-1.5, -1.0, -1.0]),
            False,
            False,
            id="belongs-on-it",
        ),
        pytest.param(
            dict(right=[-1.2, -1.0, -1.0], left=[-1.5, -1.0, -1.0]),
            True,
            False,
            id="next-unit-gains-20-percent",
        ),
        pytest.param(
            dict(right=[-0.5, -1.0, -1.0], left=[-0.8, -1.0, -1.0]),
            False,
            True,
            id="last-unit-loses",
        ),
        pytest.param(
            dict(
                right=[-0.5, -1.0, -1.0],
                left=[-0.8, -1.0, -1.0],
                active=((1.0, 0.0, 0.0),),
            ),
            False,
            False,
            id="held-by-a-constraint",
        ),
        pytest.param(
            dict(right=[-1.00005, -1.0, -1.0], left=[-1.5, -1.0, -1.0]),
            False,
            False,
            id="gain-below-the-tolerance",
        ),
        pytest.param(
            dict(
                right=[-1.2, -1.0, -1.0],
                left=[-1.5, -1.0, -1.0],
                low=(0.0, 0.0, -np.inf),
                high=(10.0, 10.0, np.inf),
                size=(10.0, 10.0, 1.0),
            ),
            True,
            False,
            id="unbounded-lever",
        ),
        pytest.param(
            dict(
                right=[-1.2, -1.0, -1.0],
                left=[-1.5, -1.0, -1.0],
                active=((-1.0, 0.01, 0.0),),
            ),
            True,
            False,
            id="partial-move-under-a-ratio",
        ),
        pytest.param(
            dict(
                right=[-1.2, -1.0, -1e12],
                left=[-1.5, -1.0, -1e12],
                x=(5.0, 3.0, 1.0),
                high=(10.0, 10.0, 1.0),
                equalities=((1.0, 1.0, 0.0),),
                size=(10.0, 10.0, 1.0),
            ),
            True,
            False,
            id="steep-lever-on-its-bound",
        ),
        pytest.param(
            dict(right=[0.0, 0.0, 0.0], left=[0.0, 0.0, 0.0]),
            False,
            False,
            id="every-slope-zero",
        ),
    ],
)
def test_leaving_breakpoints(kwargs, up, down):
    """A cell on a breakpoint belongs there when the free entries' common marginal return
    lies between its two slopes; the linear program answers that under any active
    constraints. A steep lever held on its bound must not shrink the media cells' costs
    below the solver's tolerances, and a partial move under a ratio still counts."""
    leaving = _check(**kwargs)
    assert leaving is not None
    released_up, released_down = leaving
    assert bool(released_up[0]) is up
    assert bool(released_down[0]) is down
    assert not released_up[1:].any() and not released_down[1:].any()


HAND_CHANNELS = ["a", "b"]


def _hand_optimizer(price_response=None, beta=(100.0, 100.0), **kwargs):
    """Two channels small enough to solve by hand.

    The response is ``beta * (1 - exp(-0.1 * channel_data))`` summed over 6 dates, with one
    posterior draw, ``num_periods=4`` and ``adstock_periods=2``, so the objective is
    ``-400 * sum_c (1 - exp(-0.1 * u_c))``. With ``a`` priced 1 then 2 above 4: at a total of
    9, ``a``'s slope below the breakpoint, ``0.1 exp(-0.4) = 0.0670``, beats ``b``'s ``0.0607``
    at 5, which beats ``a``'s slope above, ``0.0335``, so ``a`` belongs on 4; at 20 it belongs
    above, at 7.37902.
    """
    with pm.Model(coords={"channel": HAND_CHANNELS}) as model:
        model.add_coord("date", length=6)
        data = pmd.Data("channel_data", np.ones((6, 2)), dims=("date", "channel"))
        beta_rv = pmd.Normal("beta", 1.0, 0.1, dims="channel")
        pmd.Deterministic(
            "total_media_contribution_original_scale",
            (beta_rv * (1 - pmd.math.exp(-0.1 * data))).sum(),
            dims=(),
        )
    posterior = xr.Dataset(
        {
            "beta": xr.DataArray(
                np.array(beta)[None, None, :],
                dims=("chain", "draw", "channel"),
                coords={"chain": [0], "draw": [0], "channel": HAND_CHANNELS},
            )
        }
    )
    return BudgetOptimizer(
        model=model,
        idata=xr.DataTree.from_dict({"posterior": posterior}),
        num_periods=4,
        adstock_periods=2,
        price_response=price_response,
        **kwargs,
    )


A_ON_FOUR = TieredPriceResponse(
    breakpoints={"a": [4.0]}, rate_multipliers={"a": [1.0, 2.0]}
)
OPTIMUM_AT_20 = (2.0 - 0.2 + np.log(0.5)) / 0.15


def _hand_bounds(low, high):
    return xr.DataArray(
        np.column_stack([low, high]),
        dims=("channel", "bound"),
        coords={"channel": HAND_CHANNELS, "bound": ["lower", "upper"]},
    )


def _record_minimize(monkeypatch, fail=None, edit=None):
    """Wrap scipy's minimize: record each call's bounds and result, and fail or edit chosen calls.

    ``fail(index, bounds)`` marks a call failed, with a message naming its index.
    """
    real = budget_optimizer_module.minimize
    calls: list[tuple[list, OptimizeResult]] = []

    def recorded(*args, **kwargs):
        result = real(*args, **kwargs)
        index = len(calls)
        if fail is not None and fail(index, kwargs["bounds"]):
            result.success = False
            result.message = f"forced at call {index}"
        if edit is not None:
            edit(index, result)
        calls.append((list(kwargs["bounds"]), OptimizeResult(result)))
        return result

    monkeypatch.setattr(budget_optimizer_module, "minimize", recorded)
    return calls


def _not_the_callers(total):
    """A failure rule for the first call whose bounds are not the caller's: the first pass."""
    caller = [(0.0, float(total))] * 2

    def fail(index, bounds):
        return [tuple(map(float, b)) for b in bounds] != caller and not fail.done

    fail.done = False

    def once(index, bounds):
        hit = fail(index, bounds)
        fail.done = fail.done or hit
        return hit

    return once


def _caller_bounds(total):
    caller = [(0.0, float(total))] * 2
    return lambda index, bounds: [tuple(map(float, b)) for b in bounds] == caller


def _always_up(**kwargs):
    """A check that always lets the first entry go up, whatever it is shown."""
    up = np.zeros(kwargs["x"].size, dtype=bool)
    up[0] = True
    return up, np.zeros_like(up)


class TestExactPasses:
    def test_a_cell_that_belongs_on_its_breakpoint_is_returned_on_it(self, monkeypatch):
        optimizer = _hand_optimizer(A_ON_FOUR)
        calls = _record_minimize(monkeypatch)
        result = optimizer.allocate_budget(total_budget=9.0, callback=True)

        assert result.scipy_result.success
        assert result.scipy_result["breakpoint_status"] == "certified"
        assert result.budgets.sel(channel="a").item() == 4.0
        np.testing.assert_allclose(
            result.budgets.sel(channel="b").item(), 5.0, atol=1e-8
        )
        tags = [entry["solve"] for entry in result.callback_info]
        assert list(dict.fromkeys(tags)) == [0, 1, 2]
        assert result.scipy_result.nit == sum(r.nit for _, r in calls)
        np.testing.assert_allclose(
            result.scipy_result.jac,
            [-400 * 0.1 * np.exp(-0.4) / 2, -400 * 0.1 * np.exp(-0.5)],
            rtol=1e-6,
        )
        assert (
            result.scipy_result.fun == optimizer.evaluate_plan(result.budgets).objective
        )
        report = result.delivery_reports["channel_data"]
        xr.testing.assert_identical(
            report, optimizer.delivery_reports(result.budgets)["channel_data"]
        )
        np.testing.assert_allclose(
            report["implied_marginal_price"].sel(channel="a").values, 2.0
        )

    def test_a_time_shaped_plan_settles_on_its_breakpoint(self):
        """Under a budget_distribution_over_period each period's knot is the breakpoint
        times that period's share of the plan, while the passes cut pieces in budget
        units; the two agree, so the cell comes back on its breakpoint and its next unit
        costs the incremental rate in every period it spends."""
        shape = xr.DataArray(
            [[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]],
            dims=("channel", "date"),
            coords={"channel": HAND_CHANNELS, "date": list(range(4))},
        )
        result = _hand_optimizer(
            A_ON_FOUR, budget_distribution_over_period=shape
        ).allocate_budget(total_budget=9.0)
        assert result.scipy_result["breakpoint_status"] == "certified"
        assert result.budgets.sel(channel="a").item() == 4.0
        np.testing.assert_allclose(
            result.implied_marginal_price.sel(channel="a").values, 2.0, rtol=1e-12
        )

    def test_a_cell_that_belongs_above_its_breakpoint(self):
        result = _hand_optimizer(A_ON_FOUR).allocate_budget(
            total_budget=20.0, callback=True
        )
        assert result.scipy_result.success
        np.testing.assert_allclose(
            result.budgets.values, [OPTIMUM_AT_20, 20.0 - OPTIMUM_AT_20], atol=1e-4
        )
        assert {entry["solve"] for entry in result.callback_info} == {0, 1}

    def test_a_response_floor_in_large_units_settles_like_one_in_small_units(self):
        """The least spend that reaches a response floor puts ``a`` on its breakpoint.

        The response is ``400 * sum_c (1 - exp(-0.1 * u_c))``. At ``b = 7`` its
        marginal response per unit of money, ``40 exp(-0.7) = 19.9``, lies between
        ``a``'s slopes below and above 4, ``40 exp(-0.4) = 26.8`` and ``13.4``, so the
        floor reached at ``a = 4``, ``b = 7`` costs least. With the response and the
        floor in units ``1e12`` times larger, the passes end the same way on the same
        plan: neither the solves nor the check that lets a cell leave its breakpoint
        may depend on the constraint's units.
        """
        floor = 400.0 * ((1.0 - np.exp(-0.4)) + (1.0 - np.exp(-0.7)))

        def settle(scale):
            return _hand_optimizer(
                A_ON_FOUR,
                beta=(100.0 * scale, 100.0 * scale),
                utility_function=lambda samples, budgets: -budgets.sum(),
                constraints=[_response_floor_constraint(floor * scale)],
            ).allocate_budget(total_budget=20.0)

        reference = settle(1.0)
        rescaled = settle(1e12)

        assert reference.scipy_result["breakpoint_status"] in {"certified", "settled"}
        assert (
            rescaled.scipy_result["breakpoint_status"]
            == reference.scipy_result["breakpoint_status"]
        )
        for result in (reference, rescaled):
            assert result.budgets.sel(channel="a").item() == 4.0
            np.testing.assert_allclose(
                result.budgets.sel(channel="b").item(), 7.0, atol=1e-6
            )

    @pytest.mark.parametrize(
        "budget_bounds",
        [None, _hand_bounds([0.0, 0.0], [1e12, 1e12])],
        ids=["default-bounds", "bounds-far-above-the-total"],
    )
    def test_a_cell_started_on_the_wrong_piece_is_let_go(
        self, monkeypatch, budget_bounds
    ):
        """The check lets a pinned cell go to the piece on the side that gains, once: the
        pass after the release finds the optimum off the breakpoint, so no closing pass
        follows. Bounds far above the total do not change how close to a bound a cell
        must be to count as held there: that is measured against the total."""

        def misplace(index, result):
            if index == 0:
                result.x = np.array([3.0, 17.0])

        _record_minimize(monkeypatch, edit=misplace)
        result = _hand_optimizer(A_ON_FOUR).allocate_budget(
            total_budget=20.0, budget_bounds=budget_bounds, callback=True
        )
        assert result.scipy_result.success
        np.testing.assert_allclose(
            result.budgets.values, [OPTIMUM_AT_20, 20.0 - OPTIMUM_AT_20], atol=1e-4
        )
        assert {entry["solve"] for entry in result.callback_info} == {0, 1, 2}

    @pytest.mark.parametrize(
        "minimize_kwargs",
        [None, {"options": {"ftol": 1e-12}}],
        ids=["rescaled", "ftol"],
    )
    def test_a_failed_pass_returns_the_first_solve_with_a_warning(
        self, monkeypatch, minimize_kwargs
    ):
        """The first solve's plan sits on the blended map; scipy_result reports the exact
        objective at it, which is what makes fun and evaluate_plan agree."""
        optimizer = _hand_optimizer(A_ON_FOUR)
        calls = _record_minimize(monkeypatch, fail=_not_the_callers(9.0))
        with pytest.warns(UserWarning, match="was not settled on its breakpoints"):
            result = optimizer.allocate_budget(
                total_budget=9.0, minimize_kwargs=minimize_kwargs
            )
        first = calls[0][1]
        assert result.scipy_result.success
        assert result.scipy_result["breakpoint_status"] == "unsettled"
        np.testing.assert_array_equal(result.budgets.values, first.x)
        exact = optimizer.evaluate_plan(result.budgets).objective
        assert result.scipy_result.fun == exact
        variables = optimizer.optimization_variables
        with variables.conditioned_on(np.zeros(2), np.full(2, 9.0)):
            blended = optimizer.evaluate_plan(result.budgets).objective
        assert abs(blended - exact) > 1e-3

    def test_a_release_that_buys_nothing_stops(self, monkeypatch):
        """A check that keeps letting the same cell go is stopped by the progress rule:
        a settled plan, not a failure, held on its breakpoint by a closing solve."""
        monkeypatch.setattr(
            price_schedule_module, "entries_leaving_breakpoints", _always_up
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*not settled.*")
            result = _hand_optimizer(A_ON_FOUR).allocate_budget(
                total_budget=9.0, callback=True
            )
        assert result.scipy_result.success
        assert result.scipy_result["breakpoint_status"] == "settled"
        assert len({entry["solve"] for entry in result.callback_info}) <= 4
        assert result.budgets.sel(channel="a").item() == 4.0

    def test_a_release_that_buys_nothing_on_the_last_pass_still_closes(
        self, monkeypatch
    ):
        """The progress rule may fire on the last pass the limit allows; the closing solve
        that holds the new arrivals still runs, so the plan is settled, not unsettled."""
        monkeypatch.setattr(
            price_schedule_module, "entries_leaving_breakpoints", _always_up
        )
        monkeypatch.setattr(
            budget_optimizer_module,
            "BreakpointSettler",
            partial(BreakpointSettler, max_passes=2),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*not settled.*")
            result = _hand_optimizer(A_ON_FOUR).allocate_budget(total_budget=9.0)
        assert result.scipy_result["breakpoint_status"] == "settled"
        assert result.budgets.sel(channel="a").item() == 4.0

    def test_arrivals_on_the_last_pass_are_still_held(self, monkeypatch):
        """A pass that leaves a cell at its breakpoint, with nothing that would gain by
        leaving, needs one more solve to hold it there. On the last pass the limit allows
        that solve still runs, so the plan is certified with the cell on its breakpoint."""
        monkeypatch.setattr(
            budget_optimizer_module,
            "BreakpointSettler",
            partial(BreakpointSettler, max_passes=1),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*not settled.*")
            result = _hand_optimizer(A_ON_FOUR).allocate_budget(total_budget=9.0)
        assert result.scipy_result["breakpoint_status"] == "certified"
        assert result.budgets.sel(channel="a").item() == 4.0

    def test_knots_that_break_a_constraint_leave_the_plan_unsettled(self):
        """Every entry is held, but a constraint fails at the knots: they are neither
        returned nor certified, and the run ends unsettled on the last solve's plan."""
        both = TieredPriceResponse(
            breakpoints={"a": [4.0], "b": [5.0]},
            rate_multipliers={"a": [1.0, 2.0], "b": [1.0, 2.0]},
        )
        optimizer = _hand_optimizer(both)
        first = OptimizeResult(
            x=np.array([4.0, 5.0]) * (1.0 + 1e-12),
            success=True,
            nit=1,
            nfev=1,
            njev=1,
        )
        broken = {"type": "ineq", "fun": lambda x: -1.0, "jac": lambda x: np.zeros(2)}

        def no_solve(*args):
            pytest.fail("every entry is held, so no solve is left to run")

        settler = BreakpointSettler(
            variables=optimizer.optimization_variables,
            objective_and_grad=optimizer._objective_and_grad,
            constraints=[broken],
            solve=no_solve,
            low=np.array([4.0, 5.0]),
            high=np.array([9.0, 9.0]),
            total_budget=9.0,
            ftol=1e-6,
            rescale=False,
        )
        with pytest.warns(UserWarning, match="not settled on its breakpoints"):
            result = settler.settle(first)
        assert result["breakpoint_status"] == "unsettled"
        np.testing.assert_array_equal(result.x, first.x)

    def test_a_failed_first_solve_is_recovered_by_the_passes(self, monkeypatch):
        _record_minimize(monkeypatch, fail=_caller_bounds(9.0))
        result = _hand_optimizer(A_ON_FOUR).allocate_budget(total_budget=9.0)
        assert result.scipy_result.success
        assert result.budgets.sel(channel="a").item() == 4.0

    @pytest.mark.parametrize("which", ["every-call", "first-and-first-pass"])
    def test_when_no_solve_succeeds_the_first_solve_is_the_failure_reported(
        self, monkeypatch, which
    ):
        def fail_rule():
            if which == "every-call":
                return lambda index, bounds: True
            pass_failed = _not_the_callers(9.0)
            return lambda index, bounds: index == 0 or pass_failed(index, bounds)

        _record_minimize(monkeypatch, fail=fail_rule())
        with pytest.raises(MinimizeException, match="forced at call 0"):
            _hand_optimizer(A_ON_FOUR).allocate_budget(total_budget=9.0)
        monkeypatch.undo()
        calls = _record_minimize(monkeypatch, fail=fail_rule())
        result = _hand_optimizer(A_ON_FOUR).allocate_budget(
            total_budget=9.0, return_if_fail=True
        )
        assert not result.scipy_result.success
        assert result.scipy_result.message == "forced at call 0"
        np.testing.assert_array_equal(result.budgets.values, calls[0][1].x)

    def test_every_entry_held_is_not_solved_again(self, monkeypatch):
        """With every cell held on its breakpoint by its lower bound and the breakpoints
        adding up to the total, no solve is left: the plan comes back on the breakpoints
        exactly, and no call fixes every variable."""
        both = TieredPriceResponse(
            breakpoints={"a": [4.0], "b": [5.0]},
            rate_multipliers={"a": [1.0, 2.0], "b": [1.0, 2.0]},
        )
        bounds = _hand_bounds([4.0, 5.0], [9.0, 9.0])
        calls = _record_minimize(monkeypatch)
        result = _hand_optimizer(both).allocate_budget(
            total_budget=9.0, budget_bounds=bounds
        )
        assert result.scipy_result.success
        np.testing.assert_array_equal(result.budgets.values, [4.0, 5.0])
        assert result.scipy_result["breakpoint_status"] == "certified"
        assert all(
            [tuple(map(float, b)) for b in call_bounds] == [(4.0, 9.0), (5.0, 9.0)]
            for call_bounds, _ in calls
        )
        monkeypatch.undo()
        _record_minimize(monkeypatch, fail=lambda index, bounds: True)
        with pytest.raises(MinimizeException):
            _hand_optimizer(both).allocate_budget(
                total_budget=9.0, budget_bounds=bounds
            )
        failed = _hand_optimizer(both).allocate_budget(
            total_budget=9.0, budget_bounds=bounds, return_if_fail=True
        )
        assert not failed.scipy_result.success

    def test_breakpoints_out_of_reach_change_nothing(self, monkeypatch):
        """Nothing in reach: the run is today's, down to scipy_result and the number of
        times the objective is evaluated."""

        def counted(optimizer):
            evaluations = []
            objective = optimizer._objective_and_grad

            def count(x):
                evaluations.append(1)
                return objective(x)

            optimizer._objective_and_grad = count
            return optimizer, evaluations

        far = TieredPriceResponse(
            breakpoints={"a": [50.0]}, rate_multipliers={"a": [1.0, 2.0]}
        )
        calls = _record_minimize(monkeypatch)
        optimizer, scheduled_evaluations = counted(_hand_optimizer(far))
        with pytest.warns(
            UserWarning, match="every breakpoint is above the upper bound"
        ):
            scheduled = optimizer.allocate_budget(total_budget=9.0)
        scheduled_calls = list(calls)
        calls.clear()
        optimizer, plain_evaluations = counted(_hand_optimizer())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            plain = optimizer.allocate_budget(total_budget=9.0)
        assert [b for b, _ in scheduled_calls] == [b for b, _ in calls]
        assert len(scheduled_evaluations) == len(plain_evaluations)
        np.testing.assert_array_equal(scheduled.budgets.values, plain.budgets.values)
        assert "breakpoint_status" not in scheduled.scipy_result
        np.testing.assert_allclose(
            scheduled.scipy_result.fun, plain.scipy_result.fun, rtol=1e-14
        )
        np.testing.assert_allclose(
            scheduled.scipy_result.jac, plain.scipy_result.jac, rtol=1e-14
        )

    def test_breakpoints_above_the_bounds_warn_per_cell(self):
        """A breakpoint above a cell's upper bound is named; one on the bound is not, and
        neither is a channel held at zero on purpose."""
        schedule = TieredPriceResponse(
            breakpoints={"a": [50.0], "b": [5.0]},
            rate_multipliers={"a": [1.0, 2.0], "b": [1.0, 2.0]},
        )
        with pytest.warns(UserWarning, match="every breakpoint is above") as record:
            _hand_optimizer(schedule).allocate_budget(total_budget=9.0)
        message = next(
            str(w.message) for w in record if "every breakpoint" in str(w.message)
        )
        assert "cells a (breakpoint 50" in message and "b (" not in message
        assert "50" in message and "upper bound 9" in message
        assert "num_periods=4" in message
        on_the_bound = _hand_bounds([0.0, 0.0], [4.0, 9.0])
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*every breakpoint.*")
            _hand_optimizer(A_ON_FOUR).allocate_budget(
                total_budget=9.0, budget_bounds=on_the_bound
            )
            _hand_optimizer(schedule).allocate_budget(
                total_budget=9.0,
                budget_bounds=_hand_bounds([0.0, 0.0], [50.0, 0.0]),
            )

    def test_another_method_returns_the_first_solve_with_a_warning(self, monkeypatch):
        calls = _record_minimize(monkeypatch)
        with pytest.warns(UserWarning, match="method='trust-constr'"):
            result = _hand_optimizer(A_ON_FOUR).allocate_budget(
                total_budget=9.0, minimize_kwargs={"method": "trust-constr"}
            )
        assert result.scipy_result.success
        assert result.scipy_result["breakpoint_status"] == "skipped"
        assert all(
            [tuple(map(float, b)) for b in call_bounds] == [(0.0, 9.0)] * 2
            for call_bounds, _ in calls
        )
        np.testing.assert_allclose(
            result.budgets.sel(channel="a").item(), 4.0, rtol=1e-2
        )

    def test_exact_passes_after_set_posterior(self):
        """The rebuilt graphs read the same per-solve state the map's hooks set."""
        optimizer = _hand_optimizer(A_ON_FOUR)
        optimizer.set_posterior(_hand_optimizer(beta=(50.0, 50.0)).idata)
        result = optimizer.allocate_budget(total_budget=9.0)
        assert result.scipy_result.success
        assert result.budgets.sel(channel="a").item() == 4.0


def test_exact_passes_with_a_lever(mock_pymc_sample):
    """A lever has no map: its entries are free entries of the check, sized in its own
    units. The media cell that belongs on its breakpoint still comes back on it."""
    mmm, date_range = _fit_mmm_with_lever(mock_pymc_sample)
    window = dict(
        start_date=date_range[-1] + pd.Timedelta(weeks=1),
        end_date=date_range[-1] + pd.Timedelta(weeks=4),
        optimizable_vars={"promo_data": [(0.0, 1.0), (0.0, 1.0)]},
        response_variable="joint_objective",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base = mmm.budget_optimizer(**window).allocate_budget(total_budget=100.0)
    breakpoint_ = 0.9 * float(base.budgets.sel(channel="ch1"))
    schedule = TieredPriceResponse(
        breakpoints={"ch1": [breakpoint_]}, rate_multipliers={"ch1": [1.0, 1.6]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = mmm.budget_optimizer(
            **window, price_response=schedule
        ).allocate_budget(total_budget=100.0)
    assert result.scipy_result.success
    assert float(result.budgets.sel(channel="ch1")) == breakpoint_, "fixture drifted"
    promo = result.optimized_vars["promo_data"].values
    assert ((promo >= 0.0) & (promo <= 1.0)).all()


# Deliberate exercise of deprecated or experimental paths trips these
# warnings in most tests here; the warnings themselves are asserted
# explicitly where they are the subject of a test.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:CustomModelWrapper is deprecated:DeprecationWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:No budget bounds provided. Using default bounds:UserWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:_set_predictors_for_optimization is deprecated:DeprecationWarning"
    ),
]
