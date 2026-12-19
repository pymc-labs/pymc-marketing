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
"""Storage lifetime and replacement contracts for fitted SCMs."""

import os
import shutil
import stat
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
import xarray as xr
import zarr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import Dot, Equation

SUFFIXES = [".zarr", ".zarr.zip"]


@pytest.fixture(scope="module")
def fitted() -> SCM:
    data = xr.Dataset(
        {
            "x": (("case", "feature"), [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            "y": ("case", [1.0, -0.5, 0.6]),
        },
        coords={"case": ["third", "first", "second"], "feature": ["height", "width"]},
    )
    scm = SCM(
        Equation(
            observed="y",
            mu=Dot(var_name="x", name="slope", prior=Prior("Normal", dims="feature")),
            likelihood=Prior("Normal", sigma=1.0),
        )
    )
    scm.fit(
        data,
        draws=8,
        tune=12,
        chains=1,
        cores=1,
        random_seed=17,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm


def _slope(scm: SCM) -> xr.DataArray:
    assert scm.idata is not None
    return scm.idata["posterior"]["slope"]


def _archive_is_open(path: Path) -> bool:
    psutil = pytest.importorskip("psutil")
    resolved = path.resolve()
    return any(
        Path(file.path).resolve() == resolved for file in psutil.Process().open_files()
    )


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_undated_store_roundtrip_and_metadata_copies(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"model{suffix}"
    if suffix == ".zarr":
        path.mkdir()
    else:
        path.touch()
    tags = ["reviewed"]
    fitted.save(path, metadata=MappingProxyType({"study": {"tags": tags}}))
    tags.append("unsaved")
    alias = tmp_path / f"current{suffix}"
    alias.symlink_to(path, target_is_directory=path.is_dir())
    with pytest.raises(ValueError, match="symbolic link"):
        fitted.save(alias, metadata={"revision": 2})
    with SCM.load(alias) as loaded:
        xr.testing.assert_equal(_slope(loaded), _slope(fitted))
        expected = {"study": {"tags": ["reviewed"]}}
        assert loaded.metadata == expected
        returned = loaded.metadata
        returned["study"]["tags"].append("local edit")
        returned["new key"] = True
        assert loaded.metadata == expected

    assert loaded.idata is None


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("spec", [None, "foreign", {"format": "future/2"}])
def test_save_preserves_unrelated_zarr_data(
    fitted: SCM, tmp_path: Path, suffix: str, spec: object
) -> None:
    directory = tmp_path / "measurements.zarr"
    data = xr.Dataset({"readings": ("sample", [4, 8, 15, 16])})
    if spec is not None:
        data.attrs["spec"] = spec
    data.to_zarr(directory, consolidated=False)
    path = directory
    if suffix == ".zarr.zip":
        path = Path(shutil.make_archive(str(directory), "zip", directory))

    def contents() -> dict[Path, bytes]:
        if path.is_file():
            return {path: path.read_bytes()}
        return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}

    original = contents()
    with pytest.raises(ValueError, match="not a supported SCM artifact"):
        fitted.save(path)
    assert contents() == original


@pytest.mark.skipif(os.name != "posix", reason="POSIX access bits")
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_private_reservation_and_read_only_store(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"private{suffix}"
    if suffix == ".zarr":
        path.mkdir()
        mode = 0o700
    else:
        path.touch()
        mode = 0o600
    path.chmod(mode)
    for revision in (1, 2):
        fitted.save(path, metadata={"revision": revision})
        assert stat.S_IMODE(path.stat().st_mode) == mode
    path.chmod(mode & ~0o200)
    try:
        with pytest.raises(PermissionError, match="read-only"):
            fitted.save(path)
        with SCM.load(path) as restored:
            assert restored.metadata == {"revision": 2}
    finally:
        path.chmod(mode)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_save_preserves_non_zarr_files(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"other{suffix}"
    if suffix == ".zarr":
        path.mkdir()
        content = path / "zarr.json"
    else:
        content = path
    content.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Refusing to replace"):
        fitted.save(path)
    assert content.read_bytes() == b"[]"


@pytest.mark.parametrize("after_publish", [False, True])
def test_interrupt_during_replacement_restores_original(
    fitted: SCM, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_publish: bool
) -> None:
    path = tmp_path / "model.zarr"
    fitted.save(path, metadata={"revision": 1})
    rename = Path.rename

    def interrupt(source: Path, destination: Path) -> Path:
        result = rename(source, destination)
        if (destination if after_publish else source) == path:
            patch.undo()
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(KeyboardInterrupt):
            fitted.save(path, metadata={"revision": 2})
    with SCM.load(path) as restored:
        assert restored.metadata == {"revision": 1}
        xr.testing.assert_equal(_slope(restored), _slope(fitted))
    assert set(tmp_path.iterdir()) == {path}


def test_linked_manifest_cannot_authorize_directory_replacement(
    fitted: SCM, tmp_path: Path
) -> None:
    model = tmp_path / "model.zarr"
    fitted.save(model)
    directory = tmp_path / "measurements.zarr"
    directory.mkdir()
    raw = directory / "observations"
    raw.write_bytes(b"untouched")
    manifest = directory / "zarr.json"
    manifest.symlink_to(model / "zarr.json")

    with pytest.raises(ValueError, match="linked Zarr metadata"):
        fitted.save(directory)
    assert raw.read_bytes() == b"untouched"
    assert manifest.is_symlink()


def test_load_rejects_relabelled_slope_even_without_numerical_check(
    fitted: SCM, tmp_path: Path
) -> None:
    path = tmp_path / "model.zarr"
    fitted.save(path)
    feature = zarr.open_group(path, mode="r+")["posterior"]["feature"]
    feature[:] = feature[:][::-1]

    with pytest.raises(ValueError, match="feature"):
        SCM.load(path, check=False)


def test_owned_zip_context_and_failed_rebuild_release_the_archive(
    fitted: SCM, tmp_path: Path
) -> None:
    path = tmp_path / "model.zarr.zip"
    fitted.save(path)

    with SCM.load(path, check=False) as loaded:
        assert _archive_is_open(path)
    assert not _archive_is_open(path)
    assert loaded.idata is None

    with SCM.load(path, check=False) as loaded:
        with pytest.raises(ValueError, match="missing observations 'y'"):
            loaded.build_model(xr.Dataset())
        assert not _archive_is_open(path)
        assert loaded.idata is None


def test_failed_load_rebuild_releases_owned_zip(fitted: SCM, tmp_path: Path) -> None:
    directory = tmp_path / "model.zarr"
    fitted.save(directory)
    del zarr.open_group(directory, mode="r+")["fit_data"]["y"]
    path = Path(shutil.make_archive(str(tmp_path / "broken.zarr"), "zip", directory))

    # Keep the error traceback alive so dropping it cannot hide a leaked store.
    with pytest.raises(ValueError, match="missing observations 'y'") as error:
        SCM.load(path, check=False)
    assert not _archive_is_open(path), error.value


def test_closing_loaded_scm_leaves_caller_zip_open(fitted: SCM, tmp_path: Path) -> None:
    path = tmp_path / "model.zarr.zip"
    fitted.save(path)

    with zarr.storage.ZipStore(path, mode="r") as store:
        loaded = SCM.load(store, check=False)
        xr.testing.assert_equal(_slope(loaded), _slope(fitted))
        loaded.close()
        assert loaded.idata is None
        assert _archive_is_open(path)
        np.testing.assert_array_equal(
            zarr.open_group(store, mode="r")["posterior"]["slope"][:],
            _slope(fitted).values,
        )


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_two_open_readers_see_old_draws_after_replacement(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"model{suffix}"
    fitted.save(path)
    old_slope = _slope(fitted)
    new_slope = old_slope + 1

    with SCM.load(path, check=False) as second:
        with SCM.load(path, check=False) as first:
            with SCM.load(path, check=False) as writer:
                assert writer.idata is not None
                writer.idata["posterior"]["slope"] = new_slope
                writer.save(path, metadata={"revision": 2})

            xr.testing.assert_equal(_slope(first), old_slope)
        xr.testing.assert_equal(_slope(second), old_slope)

    with SCM.load(path, check=False) as replacement:
        xr.testing.assert_equal(_slope(replacement), new_slope)
        assert replacement.metadata == {"revision": 2}


def test_resaving_lazy_zip_over_its_own_path(fitted: SCM, tmp_path: Path) -> None:
    path = tmp_path / "model.zarr.zip"
    fitted.save(path)

    with SCM.load(path, check=False) as reader:
        reader.save(path, metadata={"copied": True})
        xr.testing.assert_equal(_slope(reader), _slope(fitted))

    with SCM.load(path) as replacement:
        xr.testing.assert_equal(_slope(replacement), _slope(fitted))
        assert replacement.metadata == {"copied": True}


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_invalid_metadata_does_not_replace_artifact(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"model{suffix}"
    fitted.save(path, metadata={"revision": 1})

    with pytest.raises(ValueError, match="metadata"):
        fitted.save(path, metadata={"bad": [object()]})

    with SCM.load(path, check=False) as restored:
        assert restored.metadata == {"revision": 1}
        xr.testing.assert_equal(_slope(restored), _slope(fitted))


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_failed_store_write_keeps_previous_artifact(
    fitted: SCM, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"model{suffix}"
    fitted.save(path, metadata={"revision": 1})

    with SCM.load(path, check=False) as writer:
        assert writer.idata is not None
        writer.idata["observed_data"].attrs["unsupported"] = object()
        with pytest.raises(TypeError, match=r"attribute|JSON serializable"):
            writer.save(path, metadata={"revision": 2})

    with SCM.load(path, check=False) as restored:
        assert restored.metadata == {"revision": 1}
        xr.testing.assert_equal(_slope(restored), _slope(fitted))
    assert set(tmp_path.iterdir()) == {path}
