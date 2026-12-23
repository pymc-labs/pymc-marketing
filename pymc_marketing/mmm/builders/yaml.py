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
"""Builder for MMM projects."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.data.idata.io import load_idata
from pymc_marketing.mmm.builders.factories import build, naming, resolve
from pymc_marketing.mmm.builders.schema import CalibrationStep, MMMYamlConfig
from pymc_marketing.mmm.data_conversion import (
    _dataset_has_target,
    _validate_extra_vars,
    has_embedded_target,
    to_mmm_dataset,
)
from pymc_marketing.mmm.mmm import MMM
from pymc_marketing.names.mmm import Dim


def _load_df(path: str | Path) -> pd.DataFrame:
    """
    Read a DataFrame from *path* based on extension.

    Currently supports: .parquet, .csv, .txt
    """
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"Unrecognised tabular format: {path}")


def _apply_and_validate_calibration_steps(
    model: MMM,
    steps: list[CalibrationStep] | None,
) -> None:
    for step in steps or []:
        if not hasattr(model, step.method_name):
            raise AttributeError(f"MMM has no calibration method '{step.method_name}'.")

        method = getattr(model, step.method_name)
        if not callable(method):
            raise TypeError(f"Attribute '{step.method_name}' is not callable on MMM.")

        resolved_kwargs = {}
        for key, value in (step.params or {}).items():
            with naming(f"{step.method_name}.{key}"):
                resolved_kwargs[key] = resolve(value)

        if step.method_name == "add_lift_test_measurements":
            if "dist" in resolved_kwargs:
                raise ValueError(
                    "Use `likelihood` for YAML lift-test configuration; `dist` is "
                    "only supported as a deprecated Python API argument."
                )
            if isinstance(resolved_kwargs.get("likelihood"), str):
                resolved_kwargs["likelihood"] = Prior(resolved_kwargs["likelihood"])

        try:
            method(**resolved_kwargs)
        except Exception as err:  # pragma: no cover - re-raise with context
            raise RuntimeError(
                f"Failed to apply calibration step '{step.method_name}' "
                f"from YAML configuration: \n {err}"
            ) from err


_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _raise_if_lfs_pointer(path: Path) -> None:
    """Raise a clear error when ``path`` is an un-pulled Git LFS pointer file.

    Without this check, xarray fails with a generic "did not find a match in any
    of xarray's currently installed IO backends" error that does not mention LFS.
    Directories (Zarr stores) are skipped: an LFS pointer is always a single file.
    """
    if not path.is_file():
        return
    with open(path, "rb") as f:
        head = f.read(len(_LFS_POINTER_PREFIX))
    if head == _LFS_POINTER_PREFIX:
        raise FileNotFoundError(
            f"{path} is a Git LFS pointer, not the netCDF file it stands for. "
            "Install Git LFS and run `git lfs pull` to download it "
            "(see CONTRIBUTING.md)."
        )


def build_mmm_from_yaml(
    config_path: str | Path,
    *,
    X: pd.DataFrame | xr.Dataset | None = None,
    y: pd.DataFrame | pd.Series | None = None,
    model_kwargs: dict | None = None,
) -> MMM:
    """
    Build an MMM model from *config_path*.

    The configuration keys:

    - `model` (required): MMM initialization parameters
    - `effects` (optional): list of additive effects in the model
    - `extra_vars` (optional): columns passed through as xarray data variables
    - `data` (optional): paths to X and y data
    - `original_scale_vars` (optional): list of original scale variables
    - `idata_path` (optional): path to inference data

    Parameters
    ----------
    config_path : str | Path
        YAML file with model configuration.
    X : pandas.DataFrame or xarray.Dataset, optional
        Pre-loaded covariate matrix.  If omitted, the loader tries to read it
        from a path in the YAML under `data.X_path`.  When ``extra_vars`` is
        set in the YAML and *X* is a DataFrame, it is converted to an
        ``xarray.Dataset`` before ``build_model``.
    y : pandas.DataFrame | pandas.Series, optional
        Pre-loaded target vector.  If omitted, the loader tries to read it
        from a path in the YAML under `data.y_path`.  When *X* is an
        ``xarray.Dataset`` that already contains ``_target`` (or ``target``),
        *y* may be omitted.
    model_kwargs : dict, optional
        Additional keyword arguments for the model.
        They override any defaults specified in the YAML config.

    Returns
    -------
    model : MMM
    """
    config_path = Path(config_path)
    cfg = MMMYamlConfig.from_yaml_file(config_path)

    # 1 -- build MMM shell (no effects yet)
    model_spec = cfg.model.model_dump(by_alias=True)
    model_spec["kwargs"] = {**model_spec.get("kwargs", {}), **(model_kwargs or {})}

    model = build(model_spec)

    # 2 -- resolve covariates / target
    data_cfg = cfg.data
    if X is None:
        if data_cfg is None or data_cfg.X_path is None:
            raise ValueError("X not provided and no `data.X_path` found in YAML.")
        X = _load_df(data_cfg.X_path)
    target_column = model_spec["kwargs"].get("target_column")
    if y is None:
        if not has_embedded_target(X, target_column):
            if data_cfg is None or data_cfg.y_path is None:
                raise ValueError("y not provided and no `data.y_path` found in YAML.")
            y = _load_df(data_cfg.y_path)
    elif isinstance(X, xr.Dataset) and _dataset_has_target(X):
        raise ValueError(
            "X already contains a target variable ('_target' or 'target'); "
            "pass either a Dataset with a target or a separate y, not both."
        )

    date_column = model_spec["kwargs"].get("date_column")
    if isinstance(X, pd.DataFrame) and date_column:
        if date_column in X.columns:
            X = X.assign(**{date_column: pd.to_datetime(X[date_column])})
        else:
            raise ValueError(
                f"Date column '{date_column}' specified in config not found "
                f"in either X or y data."
            )
    elif isinstance(X, xr.Dataset) and date_column and Dim.DATE not in X.coords:
        raise ValueError(
            f"Date column '{date_column}' specified in config but Dataset "
            f"input is missing a 'date' coordinate."
        )

    extra_vars = cfg.extra_vars or []
    kwargs_from_spec = model_spec["kwargs"]
    channel_columns = kwargs_from_spec.get("channel_columns", [])
    control_columns = kwargs_from_spec.get("control_columns")
    dims = tuple(kwargs_from_spec.get("dims") or ())

    if extra_vars and isinstance(X, pd.DataFrame):
        X = to_mmm_dataset(
            X,
            y,
            date_column=date_column,
            dims=dims,
            channel_columns=channel_columns,
            control_columns=control_columns,
            extra_vars=extra_vars,
            target_column=target_column,
        )
        y = None
    elif extra_vars and isinstance(X, xr.Dataset):
        _validate_extra_vars(X, extra_vars)

    # 3 -- effects (preserve order)
    for eff_spec in cfg.effects or []:
        effect = build(eff_spec.model_dump(by_alias=True))
        model.add_mu_effect(effect)

    # 4 -- build PyMC graph (must precede idata loading)
    model.build_model(X, y)

    # 5 -- add original scale contribution variables
    original_scale_vars = cfg.original_scale_vars or []
    if original_scale_vars:
        model.add_original_scale_contribution_variable(var=original_scale_vars)

    # 6 -- apply calibration steps (if any)
    _apply_and_validate_calibration_steps(model, cfg.calibration)

    # 7 -- attach inference data
    if cfg.idata_path is not None:
        idata_path = Path(cfg.idata_path)
        if os.path.exists(idata_path):
            _raise_if_lfs_pointer(idata_path)
            # read into memory and close the file, as ModelBuilder.load does
            with load_idata(idata_path) as tree:
                model.idata = tree.load()

    return model
