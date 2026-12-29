# Budget Optimization

## Table of Contents
- [Setup](#setup)
- [Budget Bounds](#budget-bounds)
- [Running Optimization](#running-optimization)
- [Response Sampling](#response-sampling)
- [Plotting Results](#plotting-results)
- [Advanced Patterns](#advanced-patterns)

## Setup

Budget optimization goes through `mmm.budget_optimizer(...)`, which builds the optimization model from a fitted MMM over a future date range and returns a configured `BudgetOptimizer` (`BudgetOptimizerWrapper` is deprecated -- use `mmm.budget_optimizer` instead):

```python
import pandas as pd

# Define optimization window (typically future periods)
last_date = pd.Timestamp(X[date_column].max())
start_date = last_date + pd.Timedelta(weeks=1)
end_date = start_date + pd.Timedelta(weeks=12)

# Original-scale channel contributions must be in the graph before the
# optimization model is built
mmm.add_original_scale_contribution_variable(["channel_contribution"])

optimizer = mmm.budget_optimizer(
    start_date=start_date,
    end_date=end_date,
)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `start_date` | `str \| pd.Timestamp` | First date of the optimization window (inclusive) |
| `end_date` | `str \| pd.Timestamp` | Last date of the optimization window (inclusive) |
| `budgets_to_optimize` | `xr.DataArray \| None` | Boolean mask of the budget cells to optimize (see [Advanced Patterns](#advanced-patterns)) |
| `cost_per_unit` | `pd.DataFrame \| xr.DataArray \| None` | Cost-per-unit conversion factors for non-monetary channels |
| `control_data` | `pd.DataFrame \| xr.DataArray \| None` | Planned control values on the window dates |
| `compile_kwargs` | `dict \| None` | Extra keyword arguments for PyTensor's `function()` |

Additional keyword arguments are forwarded to `BudgetOptimizer` itself, e.g. `constraints` and `budget_distribution_over_period`.

## Budget Bounds

Budget bounds constrain per-channel (and optionally per-geo) allocation. They are specified as `xr.DataArray` objects and passed to `allocate_budget`:

### Single-Geo Bounds

```python
import numpy as np
import xarray as xr

budget_bounds = xr.DataArray(
    data=np.array([
        [0.5, 1.5],   # tv: 50%-150% of equal share
        [0.3, 2.0],   # radio: 30%-200%
        [0.5, 1.5],   # social
    ]) * equal_share_per_channel,
    dims=["channel", "bound"],
    coords={
        "channel": channel_columns,
        "bound": ["lower", "upper"],
    },
)
```

### Multidimensional Bounds (Channel x Geo)

```python
n_channels = len(channel_columns)
n_geos = len(geos)

budget_bounds = xr.DataArray(
    data=np.stack([
        np.full((n_channels, n_geos), 0.0),       # lower bounds
        np.full((n_channels, n_geos), max_budget),  # upper bounds
    ], axis=-1),
    dims=["channel", "geo", "bound"],
    coords={
        "channel": channel_columns,
        "geo": geos,
        "bound": ["lower", "upper"],
    },
)
```

### Using the Builder Helper

```python
import numpy as np
from pymc_marketing.mmm.budget_optimizer import optimizer_xarray_builder

budget_bounds = optimizer_xarray_builder(
    value=np.array([
        [0.5 * equal_share, 1.5 * equal_share],   # tv
        [0.3 * equal_share, 2.0 * equal_share],   # radio
        [0.5 * equal_share, 1.5 * equal_share],   # social
    ]),
    channel=channel_columns,
    bound=["lower", "upper"],
)
```

## Running Optimization

```python
result = optimizer.allocate_budget(
    total_budget=budget_per_period,
    budget_bounds=budget_bounds,
    minimize_kwargs={
        "method": "SLSQP",
        "options": {"ftol": 1e-4, "maxiter": 10_000},
    },
)
allocation = result.budgets
```

| Parameter | Description |
|-----------|-------------|
| `total_budget` | Total budget per period to allocate |
| `budget_bounds` | `xr.DataArray` with lower/upper bounds |
| `minimize_kwargs` | Arguments passed to `scipy.optimize.minimize` |

The result is a `BudgetOptimizationResult` whose `budgets` attribute is an `xr.DataArray` with the optimal spend per channel (and per geo if multidimensional); `scipy_result` holds the raw scipy optimization result, and the result also unpacks as `allocation, opt_result = optimizer.allocate_budget(...)`.

## Response Sampling

Evaluate the posterior response under the optimal allocation with `evaluate_response_distribution`. It returns the deterministic posterior response at the plan (the posterior's chain and draw stacked into a `sample` dimension), not fresh predictive noise:

```python
name = "channel_contribution_original_scale"
response = optimizer.evaluate_response_distribution(allocation, name)
baseline = optimizer.evaluate_response_distribution(allocation * 0, name)
increment = (response - baseline).sel(date=slice(start_date, None))
samples = increment.to_dataset(name=name).assign(
    allocation=allocation,
    total_allocation=allocation * optimizer.num_periods,
)
```

| Input | Description |
|-------|-------------|
| `plan` | The optimized allocation (a labelled `xr.DataArray`) |
| `response_variable` | Model variable to evaluate; defaults to the optimizer's objective |

Subtracting the response to the zero plan keeps only the contribution the plan causes, and the date slice drops the carry-in dates before `start_date`. Summarize with `az.hdi(response, dim=["sample"])`.

## Plotting Results

### Contribution by Channel Over Time

```python
fig, ax = mmm.plot.allocated_contribution_by_channel_over_time(samples)
```

### Budget Allocation Summary

```python
fig, axes = mmm.plot.budget_allocation(samples=samples)
```

This produces a bar chart comparing allocated spend and channel contributions per channel:
- Optimal allocation per channel
- Channel-level contribution breakdown

## Advanced Patterns

### Fixing Certain Channels

Optimize only a subset of channels while keeping others at fixed budgets:

```python
budgets_to_optimize = xr.DataArray(
    data=[True, True, False],  # only optimize tv and radio; fix social
    dims=["channel"],
    coords={"channel": channel_columns},
)

optimizer = mmm.budget_optimizer(
    start_date=start_date,
    end_date=end_date,
    budgets_to_optimize=budgets_to_optimize,
)
result = optimizer.allocate_budget(
    total_budget=budget_per_period,
    budget_bounds=budget_bounds,
    minimize_kwargs={"method": "SLSQP", "options": {"ftol": 1e-4, "maxiter": 10_000}},
)
```

### Custom Budget Distribution Over Time

By default, the budget is distributed equally across periods. Use `budget_distribution_over_period` (passed to `BudgetOptimizer`) for custom temporal patterns (flighting):

```python
import xarray as xr

n_periods = 12
time_weights = np.linspace(1.5, 0.5, n_periods)
time_weights /= time_weights.sum()

# For single-geo models: dims=("date", "channel")
budget_distribution = xr.DataArray(
    data=np.tile(time_weights[:, None], (1, len(channel_columns))),
    dims=["date", "channel"],
    coords={"channel": channel_columns},
)

optimizer = mmm.budget_optimizer(
    start_date=start_date,
    end_date=end_date,
    budget_distribution_over_period=budget_distribution,
)
result = optimizer.allocate_budget(
    total_budget=budget_per_period,
    budget_bounds=budget_bounds,
    minimize_kwargs={"method": "SLSQP", "options": {"ftol": 1e-4, "maxiter": 10_000}},
)
```

Values along the `date` dimension must sum to 1 for each combination of other dimensions. Because the distribution is fixed on the optimizer, both the optimization objective and `evaluate_response_distribution` see the same temporal pattern.

### Budget Sweep

Evaluate how optimal response changes across different total budgets by re-running `allocate_budget` on the same optimizer:

```python
import numpy as np

budget_levels = np.linspace(50_000, 500_000, 10)
sweep_results = []

for budget in budget_levels:
    result = optimizer.allocate_budget(
        total_budget=budget,
        budget_bounds=budget_bounds,
        minimize_kwargs={"method": "SLSQP", "options": {"ftol": 1e-4, "maxiter": 10_000}},
    )
    response = optimizer.evaluate_response_distribution(result.budgets)
    sweep_results.append({
        "budget": budget,
        "allocation": result.budgets,
        "expected_response": float(response.mean()),
    })
```

Plot the efficient frontier (budget vs. expected response) to identify the point of diminishing returns.

### Custom Constraints

For constraints beyond simple bounds (e.g., minimum spend ratios between channels), pass `Constraint` objects to `BudgetOptimizer` via `mmm.budget_optimizer(...)`:

```python
from pymc_marketing.mmm.constraints import Constraint, build_default_sum_constraint

# tv must be at least 2x radio: tv - 2*radio >= 0
def tv_ge_2x_radio(budgets_sym, total_budget_sym, optimizer):
    tv_idx = list(channel_columns).index("tv")
    radio_idx = list(channel_columns).index("radio")
    return budgets_sym[tv_idx] - 2 * budgets_sym[radio_idx]

constraint = Constraint(
    key="tv_ge_2x_radio",
    constraint_type="ineq",
    constraint_fun=tv_ge_2x_radio,
)

optimizer = mmm.budget_optimizer(
    start_date=start_date,
    end_date=end_date,
    constraints=[constraint, build_default_sum_constraint()],
)
result = optimizer.allocate_budget(
    total_budget=budget_per_period,
    budget_bounds=budget_bounds,
    minimize_kwargs={"method": "SLSQP", "options": {"ftol": 1e-4, "maxiter": 10_000}},
)
```

When `constraints` is non-empty, the default sum-equals-total-budget constraint is not added automatically; pass `build_default_sum_constraint()` explicitly to keep it.

### In-Sample Uplift Estimation

Estimate what would have happened with a different historical allocation by reweighting spend:

```python
X_counterfactual = X.copy()
X_counterfactual["tv"] = X_counterfactual["tv"] * 1.2   # 20% more TV
X_counterfactual["radio"] = X_counterfactual["radio"] * 0.8  # 20% less radio

response_cf = mmm.sample_posterior_predictive(
    X_counterfactual, extend_idata=False, random_seed=42,
)

uplift = (
    response_cf["posterior_predictive"]["y"].mean(dim=("chain", "draw"))
    - mmm.idata["posterior_predictive"]["y"].mean(dim=("chain", "draw"))
)
```

---

## See Also

- [media_deep_dive.md](media_deep_dive.md) -- ROAS and saturation analysis (informs budget decisions)
- [model_fit.md](model_fit.md) -- Model must be well-diagnosed before optimization
- [liftest_calibration.md](liftest_calibration.md) -- Calibration improves optimization reliability
