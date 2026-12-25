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
"""Draw-wise oracles for replaying a fitted GP on new dates."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM, Problem
from pymc_marketing.terms import (
    Data,
    Equation,
    Named,
    build_param,
    collect_coords,
    register_data,
)
from pymc_marketing.terms.gp import HSGPPeriodicTerm, HSGPTerm, SoftPlusHSGPTerm

PREDICT_KWARGS = {"random_seed": 17, "progressbar": False}


def _problem_objective(
    evaluate: Callable[[Mapping[str, XTensorVariable]], Mapping[str, XTensorVariable]],
    u: Mapping[str, XTensorVariable],
) -> XTensorVariable:
    return evaluate(u)["response"].sum("date").sum("site").mean("sample")


@pytest.mark.parametrize(
    "term_cls",
    [HSGPTerm, HSGPPeriodicTerm, SoftPlusHSGPTerm],
    ids=["hsgp", "periodic", "softplus"],
)
def test_gp_forecast_replays_training_model(
    term_cls: type[HSGPTerm] | type[HSGPPeriodicTerm], tmp_path: Path
) -> None:
    dates = pd.date_range("2025-03-03", periods=9, freq="7D").as_unit("ns")
    sites = ["west", "east"]
    driver = np.linspace(0.5, 2.0, len(dates))[:, None] * np.array([1.0, 0.7])
    train = xr.Dataset(
        {
            "driver": (("date", "site"), driver),
            "y": (("date", "site"), driver * np.cos(np.arange(len(dates)))[:, None]),
        },
        coords={"date": dates, "site": sites},
    )
    term: HSGPTerm | HSGPPeriodicTerm
    if term_cls is HSGPPeriodicTerm:
        term = HSGPPeriodicTerm(
            name="curve",
            dims="site",
            m=4,
            ls=2.0,
            demeaned_basis=True,
            scale=1.0,
            period=7.0,
        )
    else:
        term = term_cls(
            name="curve", dims="site", m=4, ls=2.0, demeaned_basis=True, eta=1.0, L=14.0
        )
    expression = Named("response", term * Data("driver"))
    scm = SCM(
        Equation(observed="y", mu=expression, likelihood=Prior("Normal", sigma=0.6))
    )
    idata = scm.fit(
        train,
        chains=1,
        cores=1,
        draws=12,
        tune=24,
        compute_convergence_checks=False,
        **PREDICT_KWARGS,
    )
    fitted_model = scm.model
    assert fitted_model is not None
    fitted_index = fitted_model[term.index_var].get_value().copy()
    posterior = idata["posterior"].to_dataset().copy(deep=True)
    center = 1.0 if isinstance(term, SoftPlusHSGPTerm) else 0.0
    np.testing.assert_allclose(posterior["curve"].mean("date"), center, atol=1e-8)

    # Build a separate ordinary GP on the training data before updating its index.
    # The SCM and PyMC forecasts below condition on exactly the same sampled draws.
    reference_term = replace(term)
    with pm.Model(coords=collect_coords(reference_term, ds=train)) as reference_model:
        register_data(reference_term, ds=train)
        build_param(reference_term)

    overlapping_dates = pd.date_range(dates[-2], periods=4, freq="7D").as_unit("ns")
    overlapping = xr.Dataset(
        {
            "driver": (
                ("date", "site"),
                [[0.8, 1.6], [1.1, 0.9], [1.8, 2.0], [1.2, 0.7]],
            )
        },
        coords={"date": overlapping_dates, "site": sites},
    )
    single = overlapping.isel(date=slice(-1, None))
    for scenario in (overlapping, single):
        original = scenario.copy(deep=True)
        prediction = scm.sample_posterior_predictive(
            scenario, var_names=["curve", "response"], **PREDICT_KWARGS
        )
        reference_term.set_data(scenario, model=reference_model)
        # The GP index has no named dimension; set the output labels separately.
        reference_model.set_dim(
            "date", scenario.sizes["date"], coord_values=scenario.date.values
        )
        expected = pm.sample_posterior_predictive(
            idata,
            model=reference_model,
            var_names=["curve"],
            freeze_vars=list(reference_term.frozen_deterministics),
            predictions=True,
            **PREDICT_KWARGS,
        )["predictions"].to_dataset()["curve"]
        xr.testing.assert_allclose(
            prediction["curve"], expected.transpose(*prediction["curve"].dims)
        )
        xr.testing.assert_allclose(
            prediction["response"],
            (expected * scenario.driver).transpose(*prediction["response"].dims),
        )
        xr.testing.assert_identical(scenario, original)

    assert float(prediction["curve"].std("draw").max()) > 1e-4
    # SoftPlus exercises the inherited HSGP anchor guard; periodic has its own.
    if term_cls is not HSGPTerm:
        before_anchor = single.assign_coords(date=dates[:1] - pd.Timedelta(weeks=1))
        with pytest.raises(ValueError, match="before the training anchor"):
            scm.sample_posterior_predictive(
                before_anchor, var_names="response", **PREDICT_KWARGS
            )

    if isinstance(term, SoftPlusHSGPTerm):
        path = tmp_path / "gp.zarr"
        scm.save(path)
        loaded = SCM.load(path).sample_posterior_predictive(
            single, var_names=["curve", "response"], **PREDICT_KWARGS
        )
        xr.testing.assert_allclose(loaded, prediction)

        problem = Problem(
            model=scm,
            terms={"response": expression},
            dates=single.indexes["date"],
            objective=_problem_objective,
            bounds={"driver": (0.0, 3.0)},
        )
        evaluated = problem.evaluate(single)["response"]
        forecast = prediction["response"].stack(sample=("chain", "draw"))
        xr.testing.assert_allclose(evaluated, forecast.transpose(*evaluated.dims))

    assert scm.model is fitted_model
    assert scm.idata is idata
    np.testing.assert_array_equal(
        fitted_model[term.index_var].get_value(), fitted_index
    )
    np.testing.assert_array_equal(fitted_model.coords["date"], dates)
    xr.testing.assert_identical(idata["posterior"].to_dataset(), posterior)
