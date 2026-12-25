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
"""Manage local Zarr stores for SCM artifacts."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import warnings
import zipfile
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import xarray as xr

from pymc_marketing.data.idata.io import require_zarr
from pymc_marketing.experimental.terms._serialize import is_scm_spec
from pymc_marketing.names.mmm import SCMKey

if TYPE_CHECKING:
    from contextlib import ExitStack

    from zarr.storage import ZipStore


def store_path(path: str | Path) -> tuple[Path, bool]:
    """Normalize a store path and report whether it is a ZIP archive."""
    path = Path(path)
    if path.name.endswith(".zarr.zip"):
        return path, True
    if path.suffix == ".zarr":
        return path, False
    raise ValueError("Use a '.zarr' directory or a '.zarr.zip' file.")


def _store_stat(path: Path, zipped: bool) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    mode = info.st_mode
    if stat.S_ISLNK(mode):
        raise ValueError(f"Refusing a symbolic link as a store path: {path!s}")
    if not (stat.S_ISREG(mode) if zipped else stat.S_ISDIR(mode)):
        expected = "file" if zipped else "directory"
        raise ValueError(f"Expected a Zarr {expected} at {path!s}.")
    return info


def check_destination(path: Path, zipped: bool) -> int | None:
    """Check replacement eligibility and retain the existing store's access bits."""
    import zarr

    info = _store_stat(path, zipped)
    if info is None:
        return None
    mode = info.st_mode & 0o777
    if not mode & 0o222 or not os.access(path, os.W_OK):
        raise PermissionError(f"Refusing to replace a read-only store at {path!s}.")
    # Callers may reserve a unique destination with mkstemp or mkdtemp.
    empty = info.st_size == 0 if zipped else not any(path.iterdir())
    if empty:
        return mode
    # A linked v3 or v2 manifest says nothing about the directory we would remove.
    if not zipped and any(
        (path / name).is_symlink() for name in ("zarr.json", ".zgroup", ".zattrs")
    ):
        raise ValueError(f"Refusing to replace {path!s} with linked Zarr metadata.")
    try:
        with (
            zarr.storage.ZipStore(path, mode="r")
            if zipped
            else zarr.storage.LocalStore(path, read_only=True)
        ) as store:
            group = zarr.open_group(store, mode="r", use_consolidated=False)
            spec = group.attrs.get(SCMKey.SPEC)
    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        KeyError,
        zipfile.BadZipFile,
        zlib.error,
    ) as err:
        raise ValueError(f"Refusing to replace a non-Zarr store at {path!s}.") from err
    if not is_scm_spec(spec):
        raise ValueError(
            f"Refusing to replace {path!s}: not a supported SCM artifact. "
            "Choose a new destination."
        )
    return mode


def _replace_directory(staged: Path, path: Path) -> None:
    backup_dir = Path(tempfile.mkdtemp(dir=path.parent, prefix=".scm-backup-"))
    backup = backup_dir / path.name
    try:
        path.rename(backup)
        staged.rename(path)
    except BaseException as err:
        # An interruption can arrive just after either rename succeeds.
        try:
            if backup.exists():
                if not staged.exists():
                    path.rename(staged)
                backup.rename(path)
            backup_dir.rmdir()
        except BaseException as rollback_err:
            if backup.exists():
                rollback_err.add_note(f"The previous store is preserved at {backup!s}.")
            raise rollback_err from err
        raise
    else:
        try:
            shutil.rmtree(backup_dir)
        except OSError as err:
            warnings.warn(
                f"Saved {path!s}, but could not remove the backup at {backup_dir!s}: {err}",
                RuntimeWarning,
                skip_file_prefixes=(os.path.dirname(__file__),),
            )


def write_store(tree: xr.DataTree, path: Path, zipped: bool) -> None:
    """Stage a complete store on the destination filesystem before publishing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".scm-stage-") as work:
        staged = Path(work) / "store.zarr"
        tree.to_zarr(staged, mode="w", consolidated=False)
        if zipped:
            archive_path = Path(work) / "store.zarr.zip"
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                for file in staged.rglob("*"):
                    if file.is_file():
                        archive.write(file, file.relative_to(staged).as_posix())
            staged = archive_path
        # The destination may have changed since preflight. Never publish over
        # a foreign store or widen access to a privately reserved destination.
        mode = check_destination(path, zipped)
        if mode is not None:
            staged.chmod(mode)
        if zipped:
            staged.replace(path)
        elif mode is not None:
            _replace_directory(staged, path)
        else:
            staged.rename(path)


def open_store(path: str | Path | ZipStore, stack: ExitStack) -> xr.DataTree:
    """Open a store, detaching directories and registering lazy ZIP resources."""
    require_zarr()
    from zarr.storage import ZipStore

    if isinstance(path, ZipStore):
        if not path.read_only:
            raise ValueError("Pass a read-only ZipStore (mode='r').")
        store = path
    else:
        path, zipped = store_path(path)
        # A stable alias is safe for reading; never redirect a write through one.
        path = path.resolve(strict=True)
        if _store_stat(path, zipped) is None:
            raise FileNotFoundError(path)
        if not zipped:
            with xr.open_datatree(path, engine="zarr", consolidated=False) as tree:
                return tree.load()
        store = ZipStore(path, mode="r")
        stack.callback(store.close)

    tree = xr.open_datatree(store, engine="zarr", consolidated=False)
    stack.callback(tree.close)
    return tree
