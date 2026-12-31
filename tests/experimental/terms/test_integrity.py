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
"""Integrity checks on real SCM/1 artifacts."""

from pathlib import Path
from shutil import copytree

import pytest
import xarray as xr
import zarr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import Data, Equation, Parameter


@pytest.fixture(scope="module")
def fitted() -> SCM:
    mean = Parameter("slope", Prior("Normal", mu=2, sigma=1)) * Data("dose")
    scm = SCM(
        Equation(
            name="low",
            observed="low_obs",
            mu=mean - 1.0,
            likelihood=Prior("Normal", sigma=1),
        ),
        Equation(
            name="high",
            observed="high_obs",
            mu=mean + 2.0,
            likelihood=Prior("Normal", sigma=1),
        ),
    )
    observations = [2.0, 3.5, 6.0]
    scm.fit(
        xr.Dataset(
            {
                "dose": ("unit", [1.0, 2.0, 3.0]),
                "low_obs": ("unit", observations),
                "high_obs": ("unit", observations),
            },
            coords={"unit": ["a", "b", "c"]},
        ),
        draws=8,
        tune=20,
        chains=1,
        cores=1,
        random_seed=29,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm


@pytest.fixture(scope="module")
def saved_artifact(fitted: SCM, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("scm-integrity") / "model.zarr"
    fitted.save(path)
    return path


@pytest.fixture
def artifact(saved_artifact: Path, tmp_path: Path) -> Path:
    return copytree(saved_artifact, tmp_path / "model.zarr")


def _assert_posterior_matches(loaded: SCM, fitted: SCM) -> None:
    assert loaded.idata is not None and fitted.idata is not None
    xr.testing.assert_identical(
        loaded.idata["posterior"].to_dataset(), fitted.idata["posterior"].to_dataset()
    )


def test_factorwise_check_rejects_swapped_equation_means(
    artifact: Path, fitted: SCM
) -> None:
    with SCM.load(artifact) as loaded:
        _assert_posterior_matches(loaded, fitted)

    root = zarr.open_group(artifact, mode="r+")
    spec = root.attrs["spec"]
    low, high = (
        spec["nodes"][identifier]["fields"]["parameters"]["$map"]
        for identifier in spec["roots"]
    )
    low["mu"], high["mu"] = high["mu"], low["mu"]
    root.attrs["spec"] = spec

    with pytest.raises(ValueError):
        SCM.load(artifact)
    with SCM.load(artifact, check=False) as loaded:
        _assert_posterior_matches(loaded, fitted)

    # The same two densities still sum to the original joint density.
    # A legacy aggregate-only SCM/1 artifact therefore passes its numerical check.
    checkpoint = root.attrs["logp_check"]
    del checkpoint["factors"]
    root.attrs["logp_check"] = checkpoint
    with SCM.load(artifact) as loaded:
        _assert_posterior_matches(loaded, fitted)


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize(
    "damage", ["missing-posterior", "missing-rv", "duplicate-draw"]
)
def test_load_rejects_malformed_posterior(
    artifact: Path, damage: str, check: bool
) -> None:
    root = zarr.open_group(artifact, mode="r+")
    if damage == "missing-posterior":
        del root["posterior"]
    elif damage == "missing-rv":
        del root["posterior"]["slope"]
    else:
        draw = root["posterior"]["draw"]
        draw[1] = draw[0]

    with pytest.raises(ValueError):
        SCM.load(artifact, check=check)


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize(
    "damage",
    ["sample-position", "factor-membership", "factor-vector-shape", "nonnumeric-logp"],
)
def test_load_rejects_malformed_checkpoint(
    artifact: Path, damage: str, check: bool
) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    if damage == "sample-position":
        checkpoint["draw"][0] = root["posterior"]["draw"].shape[0]
    elif damage == "factor-membership":
        checkpoint["factors"]["low"]["members"] = ["high"]
    elif damage == "factor-vector-shape":
        logp = checkpoint["factors"]["low"]["logp"]
        checkpoint["factors"]["low"]["logp"] = [logp]
    else:
        checkpoint["logp"][0] = "not a density"
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError):
        SCM.load(artifact, check=check)


def test_legacy_aggregate_density_mismatch_can_be_skipped(
    artifact: Path, fitted: SCM
) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    del checkpoint["factors"]
    checkpoint["logp"][0] += 10.0
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError):
        SCM.load(artifact)
    with SCM.load(artifact, check=False) as loaded:
        _assert_posterior_matches(loaded, fitted)
