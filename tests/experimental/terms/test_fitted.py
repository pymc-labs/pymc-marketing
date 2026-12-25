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
"""Independent SCM fits keep their own labeled data and training state."""

from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, FittedSCM, Problem, Scenario
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.terms import Data, Equation, Parameter, Ref
from pymc_marketing.terms.gp import SoftPlusHSGPTerm


def test_fitted_results_survive_source_and_export_mutation(tmp_path: Path) -> None:
    signal = Data("signal")
    gain = Parameter("gain", Prior("Normal", sigma=2))
    offset = Parameter("offset", Prior("Normal"))
    mean = (gain * signal + gain + offset).named("expected")
    source = SCM(
        Equation(observed="reading", mu=mean, likelihood=Prior("Normal", sigma=0.5))
    )
    evidence = (
        xr.Dataset(
            {
                "signal": ("station", [-1.0, 0.0, 1.0]),
                "reading": ("station", [0.2, 1.4, 3.2]),
            },
            coords={"station": ["east", "west", "south"]},
        ),
        xr.Dataset(
            {"signal": ("station", [2.0, 3.0]), "reading": ("station", [-2.7, -4.1])},
            coords={"station": ["shore", "inland"]},
        ),
    )
    original_model = source.build_model(evidence[0])
    draws = {
        "draws": 8,
        "tune": 20,
        "chains": 2,
        "cores": 1,
        "progressbar": False,
        "compute_convergence_checks": False,
    }
    fits = []
    for seed, train in enumerate(evidence, start=47):
        fits.append(source.fit_result(train, random_seed=seed, **draws))
        assert source.model is original_model and source.idata is None

    missing_observations = evidence[1].drop_vars("reading")
    with pytest.raises(ValueError, match="missing observations 'reading'"):
        source.fit_result(missing_observations, **draws)
    assert source.model is original_model and source.idata is None
    with pytest.raises(ValueError, match="return_inferencedata"):
        source.fit_result(evidence[1], return_inferencedata=False, **draws)
    assert source.model is original_model and source.idata is None
    assert original_model.coords["station"] == ("east", "west", "south")
    assert source.terms["expected"] is mean

    with pytest.raises(ValueError, match="missing observations 'reading'"):
        source.build_model(missing_observations)
    assert source.model is None and source.idata is None

    posterior = [fit.idata["posterior"].to_dataset().copy(deep=True) for fit in fits]
    gain.prior = Prior("Normal", mu=20, sigma=2)
    mean.expr = -100 * signal
    plans = []
    expected = []
    for fit, train, samples in zip(fits, evidence, posterior, strict=True):
        assert isinstance(fit, FittedSCM)
        for name in ("model", "fit", "build_model"):
            assert not hasattr(fit, name)
        with pytest.raises(AttributeError):
            fit.idata = xr.DataTree()

        original = train.copy(deep=True)
        train["signal"].values[:] = -100
        train["reading"].values[:] = 100
        train.coords["station"] = range(train.sizes["station"])
        exported_data = fit.training_data
        exported_data["signal"].values[:] = 500
        exported_data.coords["station"] = range(exported_data.sizes["station"])
        fit.idata["posterior"]["gain"].values[:] = -500
        template = fit.prediction_template(var_names="expected")
        template.coords["station"] = range(template.sizes["station"])
        template["signal"].values[:] = 500

        original_signal = original[["signal"]]
        xr.testing.assert_identical(
            fit.prediction_template(var_names="expected"),
            xr.full_like(original_signal, float("nan")),
        )
        xr.testing.assert_identical(fit.training_data, original)
        idata = fit.idata
        xr.testing.assert_equal(idata["observed_data"]["reading"], original["reading"])
        xr.testing.assert_identical(idata["posterior"].to_dataset(), samples)
        plan = original_signal + 0.5
        plans.append(plan)
        forecast = samples["gain"] * (plan["signal"] + 1) + samples["offset"]
        expected.append(forecast)
        fit.validate_prediction(plan, var_names="expected")
        prediction = fit.sample_posterior_predictive(
            plan, var_names="expected", random_seed=13, progressbar=False
        )["expected"]
        xr.testing.assert_allclose(prediction, forecast.transpose(*prediction.dims))

    first, _ = fits
    plan = plans[0]
    forecast = expected[0].stack(sample=("chain", "draw"))
    with pytest.raises(ValueError, match=r"labels.*station"):
        first.validate_prediction(plans[1], var_names="expected")

    first.terms["expected"].name = "renamed"
    detached = first.terms
    scores = first.compile(
        {
            "detached": 2 * detached["expected"],
            "explicit": 2 * Ref("expected"),
            "original": (2 * mean).named("new_expected"),
            "shared": 2 * (gain * signal + detached["gain"] + Ref("offset")),
        }
    ).evaluate(plan)
    for score in scores.data_vars.values():
        xr.testing.assert_allclose(score, 2 * forecast.transpose(*score.dims))

    foreign = Parameter("gain", Prior("Normal", sigma=2))
    with pytest.raises(ValueError, match=r"(?i)stochastic|fitted"):
        first.compile(2 * foreign)

    target_plan = xr.full_like(plan, 1.25)
    target = (posterior[0]["gain"].mean() * 2.25 + posterior[0]["offset"].mean()).item()
    problem = Problem(
        model=first,
        terms=(mean + 0.0).named("solver_response"),
        objective=lambda e, u: (
            -((e(u)["term"].mean("sample") - target) ** 2).sum("station")
        ),
        bounds={"signal": (-2.0, 3.0)},
    )
    result = problem.solve(plan, options={"ftol": 1e-12})
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, target_plan, atol=1e-6)

    path = tmp_path / "fit.zarr"
    first.check_serializable()
    first.save(path)
    with SCM.load(path) as restored:
        restored_prediction = restored.sample_posterior_predictive(
            plan, var_names="expected", random_seed=13, progressbar=False
        )["expected"]
        joint = expected[0]
        xr.testing.assert_allclose(
            restored_prediction, joint.transpose(*restored_prediction.dims)
        )
        pd.testing.assert_frame_equal(
            restored.diagnostics.summary(kind="stats").sort_index(),
            first.diagnostics.summary(kind="stats").sort_index(),
        )


def test_snapshot_keeps_its_own_gp_basis_and_measured_history() -> None:
    dates = pd.date_range("2026-03-01", periods=10, freq="7D").as_unit("us")
    train = xr.Dataset(
        {
            "dose": ("date", [1.0, 2.0, 4.0, 5.0, 8.0, 12.0, 16.0, 3.0]),
            "reading": ("date", [1.0, 2.0, 3.0, 5.0, 7.0, 6.0, 11.0, 14.0]),
        },
        coords={"date": dates[:8]},
    )
    trend = SoftPlusHSGPTerm(
        name="curve", m=5, L=20, demeaned_basis=True, eta=1.0, ls=2.0
    )
    kernel = GeometricAdstock(l_max=2, normalize=False, priors={"alpha": 0.5})
    expected = ((Data("dose") >> kernel) * trend).named("expected")
    source = SCM(
        Equation(observed="reading", mu=expected, likelihood=Prior("Normal", sigma=1))
    )
    fit = source.fit_result(
        train,
        draws=6,
        tune=10,
        chains=1,
        cores=1,
        random_seed=17,
        progressbar=False,
        compute_convergence_checks=False,
    )
    future = xr.Dataset({"dose": ("date", [8.0, 4.0])}, coords={"date": dates[8:]})
    history = train[["dose"]].isel(date=slice(-1, None)).copy(deep=True)
    train.dose.values[-1] = 100.0
    kernel.function_priors["alpha"] = 0.9
    trend.L = 120.0
    source.build_model(train)
    pred = fit.sample_posterior_predictive(
        future, var_names=["expected", "curve", "curve_f_mean"], progressbar=False
    )
    oracle = pred.curve * (
        future.dose + 0.5 * future.dose.shift(date=1, fill_value=3.0)
    )
    xr.testing.assert_allclose(pred.expected, oracle.transpose(*pred.expected.dims))
    xr.testing.assert_allclose(pred.curve_f_mean, fit.idata.posterior.curve_f_mean)
    score = fit.compile(expected, Scenario(future, history=history)).evaluate(future)
    xr.testing.assert_allclose(
        score.term.unstack("sample").transpose(*pred.expected.dims), pred.expected
    )
