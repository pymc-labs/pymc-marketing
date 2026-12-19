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
"""Sampler diagnostics on a fitted, undated SCM."""

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import Equation, Parameter


@pytest.fixture(scope="module")
def fitted_scm() -> tuple[SCM, xr.DataTree]:
    level = Parameter("level", Prior("Normal", dims="station"))
    offset = Parameter("offset", Prior("Normal"))
    scm = SCM(
        Equation(
            observed="reading", mu=level + offset, likelihood=Prior("Normal", sigma=1)
        )
    )
    observations = xr.Dataset(
        {"reading": ("station", [0.5, 1.5])}, coords={"station": ["west", "east"]}
    )
    idata = scm.fit(
        observations,
        draws=16,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm, idata


@pytest.fixture
def isolated_fit(
    fitted_scm: tuple[SCM, xr.DataTree], monkeypatch: pytest.MonkeyPatch
) -> tuple[SCM, xr.DataTree]:
    scm, fitted_idata = fitted_scm
    idata = fitted_idata.copy(deep=True)
    monkeypatch.setattr(scm, "idata", idata)
    return scm, idata


def test_diagnostics_report_and_summary(isolated_fit: tuple[SCM, xr.DataTree]) -> None:
    scm, idata = isolated_fit
    posterior = idata["posterior"].to_dataset()
    chain, draw = posterior["chain"], posterior["draw"]
    diverging = (chain == chain[0]) & draw.isin(draw.values[:3])
    reached_limit = (chain == chain[-1]) & (draw == draw[-1])
    energy = xr.DataArray(
        np.arange(draw.size, dtype=float), dims="draw", coords={"draw": draw}
    ).broadcast_like(diverging)
    idata["sample_stats"] = xr.DataTree(
        xr.Dataset(
            {
                "diverging": diverging,
                "divergences": diverging.cumsum("draw"),
                "reached_max_treedepth": reached_limit,
                "energy": energy,
            }
        )
    )
    original = idata.copy(deep=True)

    report = scm.diagnostics.check(var_names=["level"])
    assert report.divergences == 3
    assert report.divergence_rate == pytest.approx(3 / (chain.size * draw.size))
    assert report.max_treedepth_hits == 1
    assert report.bfmi is not None
    assert report.bfmi.dims == ("chain",)
    xr.testing.assert_identical(report.bfmi["chain"], chain)
    assert np.isfinite(report.bfmi).all().item()
    for metric in (report.rhat, report.ess_bulk, report.ess_tail):
        assert metric is not None
        assert set(metric.data_vars) == {"level"}
        xr.testing.assert_identical(metric["station"], posterior["station"])
        assert np.isfinite(metric["level"]).all().item()

    summary = scm.diagnostics.summary(var_names=["level"], kind="stats")
    expected = az.summary(original, var_names=["level"], kind="stats")
    pd.testing.assert_frame_equal(summary, expected)
    assert scm.idata is idata
    xr.testing.assert_identical(idata, original)


def test_diagnostics_single_chain_without_sampler_stats(
    isolated_fit: tuple[SCM, xr.DataTree],
) -> None:
    scm, idata = isolated_fit
    single_chain = idata["posterior"].to_dataset().isel(chain=[0])
    idata["posterior"] = xr.DataTree(single_chain)
    if "sample_stats" in idata.children:
        del idata["sample_stats"]

    report = scm.diagnostics.check()
    assert report.rhat is None
    for metric in (report.ess_bulk, report.ess_tail):
        assert metric is not None
        assert np.isfinite(metric["level"]).all().item()
    assert report.bfmi is None
    assert report.divergences is None
    assert report.divergence_rate is None
    assert report.max_treedepth_hits is None


def test_nonfinite_values_and_cumulative_counts_are_not_successes(
    isolated_fit: tuple[SCM, xr.DataTree],
) -> None:
    scm, idata = isolated_fit
    draws = idata["posterior"]["offset"]
    bad = xr.zeros_like(draws)
    bad[0, 0] = np.nan
    idata["sample_stats"] = xr.DataTree(
        xr.Dataset({"divergences": xr.zeros_like(draws), "reached_max_treedepth": bad})
    )
    idata["posterior"]["offset"] = draws + bad

    report = scm.diagnostics.check("offset")
    assert report.divergences is None and report.divergence_rate is None
    assert report.max_treedepth_hits is None
    for metric in (report.rhat, report.ess_bulk, report.ess_tail):
        assert metric is not None
        assert np.isnan(metric["offset"].item())


@pytest.mark.parametrize("method", ["check", "summary"])
@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_diagnostics_require_posterior_draws(
    isolated_fit: tuple[SCM, xr.DataTree], method: str, empty: bool
) -> None:
    scm, idata = isolated_fit
    if empty:
        posterior = idata["posterior"].to_dataset().isel(draw=slice(0))
        idata["posterior"] = xr.DataTree(posterior)
    else:
        del idata["posterior"]

    with pytest.raises(ValueError, match=r"(?i)posterior"):
        getattr(scm.diagnostics, method)()
