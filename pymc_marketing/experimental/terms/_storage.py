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

import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import xarray as xr

from pymc_marketing.data.idata.io import require_zarr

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


def _store_exists(path: Path, zipped: bool) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(mode):
        raise ValueError(f"Refusing a symbolic link as a store path: {path!s}")
    if not (stat.S_ISREG(mode) if zipped else stat.S_ISDIR(mode)):
        expected = "file" if zipped else "directory"
        raise ValueError(f"Expected a Zarr {expected} at {path!s}.")
    return True


def _check_existing_store(path: Path, zipped: bool) -> bool:
    import zarr

    if not _store_exists(path, zipped):
        return False
    # Callers may reserve a unique destination with mkstemp or mkdtemp.
    empty = path.stat().st_size == 0 if zipped else not any(path.iterdir())
    if empty:
        return True
    try:
        if zipped:
            with zarr.storage.ZipStore(path, mode="r") as store:
                zarr.open_group(store, mode="r", use_consolidated=False)
        else:
            group = zarr.open_group(path, mode="r", use_consolidated=False)
            group.store.close()
    except (FileNotFoundError, ValueError, KeyError, zipfile.BadZipFile) as err:
        raise ValueError(f"Refusing to replace a non-Zarr store at {path!s}.") from err
    return True


def _replace_directory(staged: Path, path: Path) -> None:
    backup_dir = Path(tempfile.mkdtemp(dir=path.parent, prefix=f".{path.name}.backup-"))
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
        shutil.rmtree(backup_dir)


def write_store(tree: xr.DataTree, path: Path, zipped: bool) -> None:
    """Stage a complete store on the destination filesystem before publishing it."""
    _store_exists(path, zipped)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=f".{path.name}.stage-"
    ) as work:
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
            _check_existing_store(path, zipped)
            archive_path.replace(path)
        elif _check_existing_store(path, zipped):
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
        if not _store_exists(path, zipped):
            raise FileNotFoundError(path)
        if not zipped:
            with xr.open_datatree(path, engine="zarr", consolidated=False) as tree:
                return tree.load()
        store = ZipStore(path, mode="r")
        stack.callback(store.close)

    tree = xr.open_datatree(store, engine="zarr", consolidated=False)
    stack.callback(tree.close)
    return tree
