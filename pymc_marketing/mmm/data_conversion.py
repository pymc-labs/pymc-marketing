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
"""Data conversion utilities for MMM.

Normalises various input types (``pd.DataFrame``, ``xr.Dataset``,
``xr.DataArray``) into the canonical ``xr.Dataset`` format that the
MMM class uses internally.

Public vs. internal variable names
-----------------------------------
.. list-table::
    :header-rows: 1

    * - Public name
      - Internal name
      - Description
    * - ``media``
      - ``_channel``
      - Media channel spend data
    * - ``target``
      - ``_target``
      - Response/target variable
    * - ``_control``
      - ``_control``
      - Control variable data

The media and the controls **cannot** be named ``channel`` or ``control``:
xarray stores a variable that shares its name with one of its dimensions as a
coordinate (and raises if labels for that dimension are also passed in
``coords``), so the model never sees it. Use ``media`` (or ``_channel``) for
the media and ``_control`` for the controls.

The dims of each variable may be in any order. The output lays out
``_channel`` as ``("date", *dims, "channel")``, ``_control`` as
``("date", *dims, "control")`` and ``_target`` as ``("date", *dims)``; a
variable that lacks one of these dims, or carries another, keeps its other
dims in place. Other data variables keep their own layout.

Examples
--------
.. code-block:: python

    import xarray as xr
    import pandas as pd
    from pymc_marketing.mmm.data_conversion import to_mmm_dataset

    # From a DataFrame
    df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=10, freq="W"),
            "tv": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "digital": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        }
    )
    y = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], name="sales")

    ds = to_mmm_dataset(
        df,
        y,
        date_column="date",
        channel_columns=["tv", "digital"],
        target_column="sales",
    )
    # ds has variables _channel and _target
"""

from functools import singledispatch

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.names.mmm import DatasetVar, Dim


def to_mmm_dataset(
    X: pd.DataFrame | xr.Dataset | xr.DataArray,
    y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
    *,
    date_column: str,
    dims: tuple[str, ...] = (),
    channel_columns: list[str],
    control_columns: list[str] | None = None,
    extra_vars: list[str] | None = None,
    target_column: str | None = None,
) -> xr.Dataset:
    """Normalise X (and optionally y) to a single canonical ``xr.Dataset``.

    This is the **sole** entry point for data normalisation in the MMM
    pipeline.  It handles all supported input type combinations and returns
    a dataset with the canonical underscore-prefixed variable names
    (``_channel``, ``_target``, ``_control``).

    Parameters
    ----------
    X
        Feature data.  A ``pd.DataFrame`` is wide: the *date_column*, a column
        per entry in *dims*, and one per channel, control and extra variable.
        An ``xr.Dataset`` holds the variables listed in
        :mod:`~pymc_marketing.mmm.data_conversion` on a ``date`` coordinate:
        ``media`` (or ``_channel``), ``target`` (or ``_target``) and
        ``_control``; any other data variable is passed through.  An
        ``xr.DataArray`` holds the media alone, unnamed or named ``media`` or
        ``_channel``.
    y
        Target variable.  When *X* is already an ``xr.Dataset`` that contains
        a ``target`` / ``_target`` data variable this may be omitted.
    date_column
        Name of the date column in a ``pd.DataFrame`` input.
    dims
        Extra dimension names (e.g. ``("geo",)``).
    channel_columns
        Names of the media-channel columns.  For ``xr.Dataset`` and
        ``xr.DataArray`` input, the labels of the ``channel`` coordinate: the
        result follows this order, and labels not listed are dropped.
    control_columns
        Names of control-variable columns.  For ``xr.Dataset`` input, the
        labels of the ``control`` coordinate, ordered and filtered the same way.
    extra_vars
        Column names to carry as additional data variables (for custom
        ``DataVarMuEffect`` effects). Each becomes a variable indexed by
        ``date`` and any panel ``dims``.
    target_column
        Name of the target column in a ``pd.DataFrame`` when *y* is
        omitted.  Ignored when *y* is supplied or when *X* already carries
        a target variable.

    Returns
    -------
    xr.Dataset
        Dataset with variables ``_channel``, (optional) ``_target``,
        (optional) ``_control``, any ``extra_vars``, and coordinates for
        each dimension.  Whatever the dim order of the input, ``_channel``
        is laid out ``("date", *dims, "channel")``, ``_control``
        ``("date", *dims, "control")`` and ``_target`` ``("date", *dims)``
        (a variable lacking one of these dims, or carrying another, keeps its
        other dims in place); other variables keep their own layout.

    Raises
    ------
    KeyError
        If a label in *channel_columns* or *control_columns* is absent from the
        ``channel`` or ``control`` coordinate of an ``xr.Dataset`` input, or a
        name in *extra_vars* is absent from the data.
    ValueError
        If an ``xr.Dataset`` input lacks a required variable or coordinate:
        ``_channel``, ``date`` and ``channel`` always, and ``_control`` with a
        labelled ``control`` coordinate when *control_columns* is set; if *y*
        is passed and *X* already has a ``target`` / ``_target`` data variable;
        or if *y* has no ``date`` coordinate for a panel ``xr.Dataset`` or
        ``xr.DataArray`` *X*. Also if two rows of a ``pd.DataFrame`` *X* share
        the date and every column of *dims*, for example a ``brand`` column
        missing from *dims*, or if an ``xr.Dataset`` or ``xr.DataArray`` *X*
        repeats a label of ``date`` or of a dim in *dims*.
    """
    # 1. Coerce date column to datetime for DataFrame inputs.
    if isinstance(X, pd.DataFrame) and date_column in X.columns:
        X = X.assign(**{date_column: pd.to_datetime(X[date_column])})
        _validate_unique_rows(X, date_column, dims)

    # 2. Normalise X.
    ds = _to_mmm_xarray(
        X,
        date_column=date_column,
        dims=dims,
        channel_columns=channel_columns,
        control_columns=control_columns,
        extra_vars=extra_vars,
    )
    if not isinstance(X, pd.DataFrame):
        _validate_unique_labels(ds, dims)

    # 3. Normalise y and merge into the dataset.
    if y is not None:
        if _dataset_has_target(ds):
            raise ValueError(
                "X already contains a target variable ('_target' or 'target'); "
                "pass either a Dataset with a target or a separate y, not both."
            )
        y_da = _to_mmm_target(y)
        if Dim.DATE not in y_da.coords:
            if isinstance(X, pd.DataFrame):
                y_da = _reshape_flat_target(
                    y_da,
                    X,
                    date_column=date_column,
                    dims=dims,
                )
            elif dims:
                raise ValueError(
                    f"y has no 'date' coordinate but X is a panel Dataset with "
                    f"dims {dims!r}. Pass y with a MultiIndex matching the panel, "
                    "or pass a DataFrame so the target can be reshaped."
                )
        ds[DatasetVar.TARGET] = y_da
    elif not _dataset_has_target(ds) and isinstance(X, pd.DataFrame):
        if target_column and target_column in X.columns:
            y_da = _to_mmm_target(X[target_column])
            if Dim.DATE not in y_da.coords:
                y_da = _reshape_flat_target(
                    y_da,
                    X,
                    date_column=date_column,
                    dims=dims,
                )
            ds[DatasetVar.TARGET] = y_da

    return _to_canonical_layout(ds, dims)


def _validate_unique_rows(
    X: pd.DataFrame, date_column: str, dims: tuple[str, ...]
) -> None:
    # Rows that share a date and dims would otherwise be dropped silently,
    # e.g. a brand column the model does not list in dims (#1753).
    keys = [date_column, *(dim for dim in dims if dim in X.columns)]
    repeated = X.duplicated(subset=keys)
    if repeated.any():
        count = int(repeated.sum())
        examples = X.loc[repeated, keys].drop_duplicates().head(3).astype(str)
        missing = [dim for dim in dims if dim not in X.columns]
        hint = (
            "add the column that tells these rows apart to dims, drop exact "
            "copies with drop_duplicates(), or combine the rows first"
        )
        if missing:
            hint = f"dims {missing} have no column in the data. Otherwise, {hint}"
        raise ValueError(
            f"{count} {'row repeats' if count == 1 else 'rows repeat'} a "
            f"{tuple(keys)!r} combination of an earlier row, e.g. "
            f"{examples.to_dict('records')}. Each combination must appear "
            f"once: {hint}."
        )


def _validate_unique_labels(ds: xr.Dataset, dims: tuple[str, ...]) -> None:
    # A repeated label would make the model treat one date (or dim label) as
    # two, e.g. fit_data saved from rows the old code deduplicated (#1753).
    for dim in (Dim.DATE, *dims):
        if dim in ds.indexes and not ds.indexes[dim].is_unique:
            index = ds.indexes[dim]
            repeated = index[index.duplicated()].unique()[:3].astype(str).tolist()
            raise ValueError(
                f"The {dim!r} coordinate repeats labels, e.g. {repeated}. "
                "Each label must appear once."
            )


def _dataset_has_target(ds: xr.Dataset) -> bool:
    return DatasetVar.TARGET in ds.data_vars or "target" in ds.data_vars


def has_embedded_target(
    X: pd.DataFrame | xr.Dataset | xr.DataArray, target_column: str | None
) -> bool:
    """Return whether ``X`` carries the target, so that ``y`` may be omitted.

    Parameters
    ----------
    X : pd.DataFrame or xr.Dataset or xr.DataArray
        Feature data.
    target_column : str or None
        Name of the target column in a ``pd.DataFrame``.

    Returns
    -------
    bool
        ``True`` for an ``xr.Dataset`` with a ``target`` / ``_target`` data
        variable, or a ``pd.DataFrame`` with a *target_column* column.
    """
    if isinstance(X, xr.Dataset):
        return _dataset_has_target(X)
    if isinstance(X, pd.DataFrame):
        return bool(target_column) and target_column in X.columns
    return False


@singledispatch
def _to_mmm_xarray(X, /, **params) -> xr.Dataset:
    raise TypeError(
        f"Unsupported X type: {type(X)}. "
        f"Supported: xr.Dataset, xr.DataArray, pd.DataFrame."
    )


@_to_mmm_xarray.register(xr.Dataset)
def _(X, /, **params) -> xr.Dataset:
    rename = {}
    for public, internal in [
        ("media", DatasetVar.CHANNEL),
        ("channel", DatasetVar.CHANNEL),
        ("target", DatasetVar.TARGET),
        ("control", DatasetVar.CONTROL),
    ]:
        if public in X.data_vars and public != internal:
            rename[public] = internal
    if rename:
        X = X.rename(rename)

    _validate_mmm_structure(X, **params)
    _validate_extra_vars(X, params.get("extra_vars"))

    # The model takes its coordinate order from this dataset, while prediction
    # writes new data positionally in channel_columns / control_columns order,
    # so the two have to agree (#3139). The DataFrame branch does the same.
    channel_columns = params["channel_columns"]
    control_columns = params.get("control_columns") or None
    _validate_coord_labels(X, Dim.CHANNEL, channel_columns)
    if control_columns is not None:
        _validate_coord_labels(X, Dim.CONTROL, control_columns)
    return _reindex_to_user_order(X, channel_columns, control_columns)


@_to_mmm_xarray.register(xr.DataArray)
def _(X, /, **params) -> xr.Dataset:
    name = X.name or "media"
    return _to_mmm_xarray(X.to_dataset(name=name), **params)


@_to_mmm_xarray.register(pd.DataFrame)
def _(X, /, **params) -> xr.Dataset:
    date_column = params["date_column"]
    dims = params.get("dims", ())
    channel_columns = params["channel_columns"]
    control_columns = params.get("control_columns")

    datasets = []
    channel_ds = _pandas_to_xarray_dataarray(
        X, date_column, dims, channel_columns, Dim.CHANNEL
    )
    datasets.append(channel_ds)

    if control_columns:
        control_ds = _pandas_to_xarray_dataarray(
            X, date_column, dims, control_columns, Dim.CONTROL
        )
        datasets.append(control_ds)

    extra_vars = params.get("extra_vars")
    if extra_vars:
        datasets.append(
            xr.Dataset(_pandas_columns_to_dataarrays(X, date_column, dims, extra_vars))
        )

    ds = xr.merge(datasets).fillna(0)
    ds = _reindex_to_user_order(ds, channel_columns, control_columns)
    return ds


@singledispatch
def _to_mmm_target(y, /) -> xr.DataArray:
    raise TypeError(
        f"Unsupported y type: {type(y)}. "
        f"Supported: xr.DataArray, pd.Series, pd.DataFrame, np.ndarray."
    )


@_to_mmm_target.register(pd.DataFrame)
def _(y, /) -> xr.DataArray:
    if y.shape[1] != 1:
        raise ValueError(
            f"y as DataFrame must have exactly one column, got {y.shape[1]}"
        )
    return _to_mmm_target(y.squeeze(axis=1))


@_to_mmm_target.register(xr.DataArray)
def _(y, /) -> xr.DataArray:
    return y


@_to_mmm_target.register(pd.Series)
def _(y, /) -> xr.DataArray:
    if isinstance(y.index, pd.MultiIndex):
        return y.to_xarray()
    return xr.DataArray(y.values, dims=(Dim.DATE,))


@_to_mmm_target.register(np.ndarray)
def _(y, /) -> xr.DataArray:
    return xr.DataArray(y, dims=(Dim.DATE,))


def _reshape_flat_target(
    y_da: xr.DataArray,
    X: pd.DataFrame,
    *,
    date_column: str,
    dims: tuple[str, ...],
) -> xr.DataArray:
    """Reshape a flat y DataArray using X's dimension columns for proper indexing.

    Uses pandas MultiIndex + sort_index to ensure correct alignment with
    xarray's sorted coordinate order.  The date column is normalised to
    the canonical name ``"date"`` to match ``_to_mmm_xarray``.

    ``to_mmm_dataset`` rejects rows that repeat a date and *dims*
    combination before this runs, so no row is dropped here.
    """
    dim_cols = [d for d in dims if d in X.columns]
    idx_cols = [date_column, *dim_cols]
    y_df = pd.DataFrame(
        {DatasetVar.TARGET: y_da.values, **{col: X[col].values for col in idx_cols}}
    )
    y_df = y_df.rename(columns={date_column: Dim.DATE})
    index_cols = [Dim.DATE, *dim_cols]
    y_df = y_df.drop_duplicates(subset=index_cols, keep="first")
    return y_df.set_index(index_cols).sort_index().to_xarray()[DatasetVar.TARGET]


def _validate_extra_vars(X: xr.Dataset, extra_vars: list[str] | None) -> None:
    if not extra_vars:
        return
    missing = [name for name in extra_vars if name not in X.data_vars]
    if missing:
        raise KeyError(
            f"Columns {missing} are declared but absent from the data. "
            f"Present: {sorted(map(str, X.data_vars))}."
        )


def _validate_mmm_structure(X: xr.Dataset, **params) -> None:
    if DatasetVar.CHANNEL not in X.data_vars:
        raise ValueError(
            "Dataset missing required variable '_channel' (or 'media'). "
            "Provide a 'media' or '_channel' data variable. "
            "Note: 'channel' cannot be used as a data variable name because "
            "xarray promotes it to a dimension coordinate."
        )

    if Dim.DATE not in X.coords:
        raise ValueError("Dataset missing required coordinate 'date'.")

    if Dim.CHANNEL not in X.indexes:
        raise ValueError(
            "Dataset missing required coordinate 'channel'. "
            "Ensure your media variable has a 'channel' dimension."
        )

    control_columns = params.get("control_columns")
    if control_columns and DatasetVar.CONTROL not in X.data_vars:
        raise ValueError(
            f"control_columns={control_columns} but dataset is missing "
            f"'_control' data variable. Note: 'control' cannot be used as a "
            f"data variable name because xarray promotes it to a dimension "
            f"coordinate. Use '_control' instead."
        )

    if control_columns and Dim.CONTROL not in X.indexes:
        raise ValueError(
            "Dataset missing required coordinate 'control'. Ensure your "
            "'_control' variable has a 'control' dimension labelled with the "
            "control_columns."
        )


def _validate_coord_labels(X: xr.Dataset, dim: str, labels: list[str]) -> None:
    # `reindex` fills a missing label with NaN, which `build_model` then
    # zero-fills, so an absent channel or control would be fit as all zeros.
    present = X.indexes[dim]
    missing = [label for label in labels if label not in present]
    if missing:
        raise KeyError(
            f"{missing} are declared in {dim}_columns but absent from the "
            f"dataset's {dim!r} coordinate. "
            f"Present: {sorted(present.tolist(), key=str)}."
        )


def _validate_dims_in_dataframe(
    df: pd.DataFrame,
    dims: tuple[str, ...],
    date_column: str,
) -> list[str]:
    if date_column not in df.columns:
        raise ValueError(f"date_column '{date_column}' not found in DataFrame")
    return [dim for dim in dims if dim in df.columns]


def _validate_metrics(
    data: pd.DataFrame,
    metric_list: list[str],
) -> list[str]:
    return [m for m in metric_list if m in data.columns]


def _process_dataframe(
    df: pd.DataFrame,
    date_column: str,
    valid_dims: list[str],
    valid_metrics: list[str],
    metric_coordinate_name: str,
) -> xr.Dataset:
    df_long = df.melt(
        id_vars=[date_column, *valid_dims],
        value_vars=valid_metrics,
        var_name=metric_coordinate_name,
        value_name=f"_{metric_coordinate_name}",
    )
    df_long = df_long.drop_duplicates(
        subset=[date_column, *valid_dims, metric_coordinate_name]
    )
    df_long = df_long.rename(columns={date_column: Dim.DATE})
    if valid_dims:
        ds = df_long.set_index(
            [Dim.DATE, *valid_dims, metric_coordinate_name]
        ).to_xarray()
    else:
        ds = df_long.set_index([Dim.DATE, metric_coordinate_name]).to_xarray()
    return ds.reindex({metric_coordinate_name: valid_metrics})


def _reindex_to_user_order(
    dataset: xr.Dataset,
    channel_columns: list[str],
    control_columns: list[str] | None = None,
) -> xr.Dataset:
    dataset = dataset.reindex(channel=channel_columns)
    if control_columns is not None:
        dataset = dataset.reindex(control=control_columns)
    return dataset


def _to_canonical_layout(ds: xr.Dataset, dims: tuple[str, ...]) -> xr.Dataset:
    # The model registers these variables with the layout they have here, and
    # prediction writes new data into them by position in this layout, so the
    # two have to agree whatever order the input's dims are in (#3224).
    lead = (Dim.DATE, *dims)
    for var, tail in (
        (DatasetVar.CHANNEL, (Dim.CHANNEL,)),
        (DatasetVar.CONTROL, (Dim.CONTROL,)),
        (DatasetVar.TARGET, ()),
    ):
        if var in ds.data_vars:
            ds[var] = ds[var].transpose(*lead, ..., *tail, missing_dims="ignore")
    return ds


def _pandas_to_xarray_dataarray(
    data: pd.DataFrame,
    date_column: str,
    dims: tuple[str, ...],
    metric_list: list[str],
    metric_coordinate_name: str,
) -> xr.Dataset:
    valid_dims = _validate_dims_in_dataframe(data, dims, date_column)
    valid_metrics = _validate_metrics(data, metric_list)
    return _process_dataframe(
        data, date_column, valid_dims, valid_metrics, metric_coordinate_name
    )


def _pandas_columns_to_dataarrays(
    data: pd.DataFrame,
    date_column: str,
    dims: tuple[str, ...],
    column_names: list[str],
) -> dict[str, xr.DataArray]:
    """Convert named columns into date-indexed (or panel) data variables."""
    missing = [name for name in column_names if name not in data.columns]
    if missing:
        raise KeyError(
            f"Columns {missing} are declared but absent from the data. "
            f"Present: {sorted(map(str, data.columns))}."
        )

    dim_cols = [dim for dim in dims if dim in data.columns]
    index_cols = [Dim.DATE, *dim_cols]
    result: dict[str, xr.DataArray] = {}
    for name in column_names:
        pivot = data[[date_column, *dim_cols, name]].drop_duplicates(
            subset=[date_column, *dim_cols], keep="first"
        )
        pivot = pivot.rename(columns={date_column: Dim.DATE})
        result[name] = pivot.set_index(index_cols).sort_index()[name].to_xarray()
    return result
