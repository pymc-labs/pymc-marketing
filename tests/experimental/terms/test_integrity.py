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

    with pytest.raises(ValueError, match=r"saved log-density for factor '(low|high)'"):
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


def test_load_rejects_missing_posterior_group(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    del root["posterior"]

    with pytest.raises(ValueError, match="requires a posterior group"):
        SCM.load(artifact, check=False)


def test_load_rejects_missing_posterior_rv(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    del root["posterior"]["slope"]

    with pytest.raises(ValueError, match=r"posterior is missing free RVs: \['slope'\]"):
        SCM.load(artifact, check=False)


def test_load_rejects_duplicate_posterior_draw_labels(artifact: Path) -> None:
    draw = zarr.open_group(artifact, mode="r+")["posterior"]["draw"]
    draw[1] = draw[0]

    match = "duplicate or missing 'draw' labels"
    with pytest.raises(ValueError, match=match):
        SCM.load(artifact)
    with pytest.raises(ValueError, match=match):
        SCM.load(artifact, check=False)


def test_load_rejects_out_of_range_checkpoint_draw(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    checkpoint["draw"][0] = root["posterior"]["draw"].shape[0]
    root.attrs["logp_check"] = checkpoint

    match = "in-bounds integer 'draw' positions"
    with pytest.raises(ValueError, match=match):
        SCM.load(artifact)
    with pytest.raises(ValueError, match=match):
        SCM.load(artifact, check=False)


def test_load_rejects_incorrect_checkpoint_factor_membership(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    checkpoint["factors"]["low"]["members"] = ["high"]
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError, match="factor membership for 'low' does not match"):
        SCM.load(artifact, check=False)


def test_load_rejects_nonvector_checkpoint_factor_density(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    factor = checkpoint["factors"]["low"]
    factor["logp"] = [factor["logp"]]
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError, match="factor 'low' log-density must be a vector"):
        SCM.load(artifact, check=False)


def test_load_rejects_nonnumeric_checkpoint_density(artifact: Path) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    checkpoint["logp"][0] = "not a density"
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError, match="aggregate log-density must be a vector"):
        SCM.load(artifact, check=False)


def test_legacy_aggregate_density_mismatch_can_be_skipped(
    artifact: Path, fitted: SCM
) -> None:
    root = zarr.open_group(artifact, mode="r+")
    checkpoint = root.attrs["logp_check"]
    del checkpoint["factors"]
    checkpoint["logp"][0] += 10.0
    root.attrs["logp_check"] = checkpoint

    with pytest.raises(ValueError, match="saved log-density for aggregate"):
        SCM.load(artifact)
    with SCM.load(artifact, check=False) as loaded:
        _assert_posterior_matches(loaded, fitted)
