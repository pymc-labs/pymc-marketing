#   Copyright 2022 - 2027 The PyMC Labs Developers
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
"""Compare two MMMs and stress-test a weekly allocation on synthetic data.

Run with PyMC-Marketing 1.6.1 and nutpie. The final line is a JSON report.
All four fits use independent model instances. No files or services are needed.
"""

import json

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.mmm import (
    MMM,
    GeometricAdstock,
    LogisticSaturation,
    MichaelisMentenSaturation,
)

CHANNELS = ["tv", "search"]


def fit(curve, x_train, y_train):
    """Stop before scoring or allocating if a fit fails its sampling checks."""
    model = MMM(
        date_column="date",
        channel_columns=CHANNELS,
        target_column="y",
        adstock=GeometricAdstock(l_max=2),
        saturation=curve(),
    )
    model.fit(
        X=x_train,
        y=y_train,
        chains=4,
        tune=1500,
        draws=1500,
        nuts_sampler="nutpie",
        target_accept=0.95,
        random_seed=42,
        progressbar=False,
    )
    post = model.idata.posterior.dataset[[rv.name for rv in model.model.free_RVs]]
    rhat = az.rhat(post).to_dataarray().max(skipna=False).item()
    ess = [
        az.ess(post, method=m).to_dataarray().min(skipna=False).item()
        for m in ("bulk", "tail")
    ]
    divergences = model.idata.sample_stats["diverging"].sum().item()
    if divergences or not (rhat < 1.01 and all(e >= 400 for e in ess)):
        raise RuntimeError(
            f"{curve.__name__} on {len(x_train)} weeks failed checks. {divergences=}, {rhat=}, {ess=}"
        )
    return model


def validation_rmse(curve, X, y, split):
    """Predict the next weeks conditional on spend, preserving adstock history."""
    model = fit(curve, X.iloc[:split], y.iloc[:split])
    model.add_original_scale_contribution_variable(["y"])
    forecast = model.sample_posterior_predictive(
        X=X.iloc[split:],
        include_last_observations=True,
        extend_idata=False,
        var_names=["y_original_scale"],
        random_seed=42,
    )
    prediction = forecast["y_original_scale"].mean("sample", skipna=False)
    np.testing.assert_array_equal(prediction.date.values, X.date.iloc[split:].values)
    error = prediction.values - y.iloc[split:].values
    if not np.isfinite(error).all():
        raise ValueError("Non-finite validation error")
    return float(np.sqrt(np.mean(error**2)))


def main():
    """Compare the same proposed plan with the same baseline under both curves."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.uniform(0, 200, (156, 2)), columns=CHANNELS)
    X["date"] = pd.date_range("2022-01-03", periods=len(X), freq="7D")
    media = (X[CHANNELS] + 0.4 * X[CHANNELS].shift(fill_value=0)) / 1.4
    y = (500 + (media / (60 + media)) @ [250, 150] + rng.normal(0, 10, len(X))).rename(
        "y"
    )

    curves = (LogisticSaturation, MichaelisMentenSaturation)
    errors = {curve: validation_rmse(curve, X, y, len(X) - 13) for curve in curves}
    selected = min(errors, key=errors.get)

    # A flat weekly schedule for 13 weeks, with inclusive endpoints.
    start = X.date.max() + pd.Timedelta(weeks=1)
    current = xr.DataArray([100.0, 100.0], dims="channel", coords={"channel": CHANNELS})
    bounds = {c: (50.0, 150.0) for c in CHANNELS}
    gains = {}
    for curve in sorted(curves, key=errors.get):
        model = fit(curve, X, y)
        model.add_original_scale_contribution_variable(["channel_contribution"])
        optimizer = model.budget_optimizer(
            start_date=start, end_date=start + pd.Timedelta(weeks=12)
        )
        if curve is selected:
            result = optimizer.allocate_budget(
                total_budget=float(current.sum()), budget_bounds=bounds
            )
            plan = result.budgets
            np.testing.assert_allclose(plan.sum(), current.sum())
            for channel, (low, high) in bounds.items():
                if not low <= plan.sel(channel=channel).item() <= high:
                    raise ValueError(f"Allocation outside bounds for {channel}")

        # Pair the two plans within each posterior draw, including carryover.
        gain = optimizer.evaluate_response_distribution(
            plan
        ) - optimizer.evaluate_response_distribution(current)
        if not np.isfinite(gain).all():
            raise ValueError("Non-finite gain")
        gains[curve.__name__] = gain.quantile([0.05, 0.5, 0.95]).values.tolist()

    report = {
        "validation_rmse": {curve.__name__: value for curve, value in errors.items()},
        "selected_curve": selected.__name__,
        "current_weekly_spend": current.to_series().to_dict(),
        "proposed_weekly_spend": plan.to_series().to_dict(),
        "media_gain_p05_p50_p95": gains,
    }
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
