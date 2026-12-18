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
"""Tests for MMM data conversion utilities."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pymc_marketing.mmm.data_conversion import to_mmm_dataset


class TestToMmmDatasetXInputTypes:
    """to_mmm_dataset handles all supported X input types."""

    def test_dataframe_x_with_series_y(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=5, freq="W"),
                "channel_1": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        y = pd.Series([10, 20, 30, 40, 50], name="target")
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert "_channel" in ds.data_vars
        assert "_target" in ds.data_vars
        assert "date" in ds.coords

    def test_x_as_dataarray(self):
        da = xr.DataArray(
            [[1, 2], [3, 4]],
            dims=("date", "channel"),
            coords={
                "date": pd.date_range("2023-01-01", periods=2, freq="W"),
                "channel": ["tv", "digital"],
            },
            name="media",
        )
        ds = to_mmm_dataset(da, date_column="date", channel_columns=["tv", "digital"])
        assert "_channel" in ds.data_vars
        assert ds.sizes["channel"] == 2

    def test_x_as_dataarray_without_name_defaults_to_media(self):
        da = xr.DataArray(
            [[1]],
            dims=("date", "channel"),
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
            },
        )
        ds = to_mmm_dataset(da, date_column="date", channel_columns=["tv"])
        assert "_channel" in ds.data_vars

    def test_x_as_dataset_renames_media_to_channel(self):
        ds_in = xr.Dataset(
            {"media": xr.DataArray([[1]], dims=("date", "channel"))},
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
            },
        )
        ds_out = to_mmm_dataset(ds_in, date_column="date", channel_columns=["tv"])
        assert "_channel" in ds_out.data_vars
        assert "media" not in ds_out.data_vars

    def test_x_as_dataset_renames_control_to_control(self):
        ds_in = xr.Dataset(
            {
                "_channel": xr.DataArray([[1]], dims=("date", "channel")),
                "control": xr.DataArray([1.0], dims=("date",)),
            },
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
            },
        )
        ds_out = to_mmm_dataset(ds_in, date_column="date", channel_columns=["tv"])
        assert "_control" in ds_out.data_vars
        assert "control" not in ds_out.data_vars

    def test_x_as_dataset_reordered_to_user_order(self):
        # Regression for #3139: the model's coordinate order is the fit data's,
        # and prediction writes data positionally in channel_columns /
        # control_columns order, so the two must agree. Undeclared labels are
        # dropped, as undeclared DataFrame columns are.
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        ds_in = xr.Dataset(
            {
                "_channel": (
                    ("date", "channel"),
                    [[3.0, 1.0, 9.0], [4.0, 2.0, 9.0]],
                ),
                "_control": (("date", "control"), [[20.0, 10.0], [21.0, 11.0]]),
            },
            coords={
                "date": dates,
                "channel": ["x2", "x1", "x3"],
                "control": ["b", "a"],
            },
        )
        ds_out = to_mmm_dataset(
            ds_in,
            date_column="date",
            channel_columns=["x1", "x2"],
            control_columns=["a", "b"],
        )
        assert list(ds_out.coords["channel"].values) == ["x1", "x2"]
        assert list(ds_out.coords["control"].values) == ["a", "b"]
        np.testing.assert_array_equal(
            ds_out["_channel"].values, [[1.0, 3.0], [2.0, 4.0]]
        )
        np.testing.assert_array_equal(
            ds_out["_control"].values, [[10.0, 20.0], [11.0, 21.0]]
        )


class TestToMmmDatasetYInputTypes:
    """to_mmm_dataset handles all supported y input types."""

    def test_y_as_dataframe(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = pd.DataFrame({"target": [10, 20, 30]})
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert "_target" in ds.data_vars
        assert ds["_target"].values.tolist() == [10, 20, 30]

    def test_y_as_numpy_array(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = np.array([10.0, 20.0, 30.0])
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert "_target" in ds.data_vars
        assert ds["_target"].values.tolist() == [10.0, 20.0, 30.0]

    def test_y_as_xarray_dataarray(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = xr.DataArray([10.0, 20.0, 30.0], dims=("date",))
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert "_target" in ds.data_vars

    def test_y_is_none(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        ds = to_mmm_dataset(X, date_column="date", channel_columns=["channel_1"])
        assert "_target" not in ds.data_vars

    def test_target_column_extracts_when_y_omitted(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
                "sales": [10.0, 20.0, 30.0],
            }
        )
        ds = to_mmm_dataset(
            X,
            date_column="date",
            channel_columns=["channel_1"],
            target_column="sales",
        )
        assert ds["_target"].values.tolist() == [10.0, 20.0, 30.0]

    def test_target_column_extracts_panel_target_when_y_omitted(self):
        geos = ["g1", "g2"]
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        rows = []
        for date in dates:
            for geo in geos:
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "channel_1": float(len(rows)),
                        "sales": float(10 + len(rows)),
                    }
                )
        X = pd.DataFrame(rows)
        ds = to_mmm_dataset(
            X,
            date_column="date",
            dims=("geo",),
            channel_columns=["channel_1"],
            target_column="sales",
        )
        assert ds["_target"].dims == ("date", "geo")
        np.testing.assert_array_equal(
            ds["_target"].values,
            X.pivot(index="date", columns="geo", values="sales").values,
        )

    def test_dataset_with_target_and_y_raises(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="W")
        ds_in = xr.Dataset(
            {
                "media": xr.DataArray(
                    [[1.0], [2.0], [3.0]],
                    dims=("date", "channel"),
                    coords={"date": dates, "channel": ["channel_1"]},
                ),
                "_target": xr.DataArray(
                    [10.0, 20.0, 30.0], dims=("date",), coords={"date": dates}
                ),
            }
        )
        y = pd.Series([99.0, 99.0, 99.0])
        with pytest.raises(ValueError, match="not both"):
            to_mmm_dataset(
                ds_in,
                y,
                date_column="date",
                channel_columns=["channel_1"],
            )

    def test_panel_dataset_flat_y_raises(self):
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        geos = ["g1", "g2"]
        ds_in = xr.Dataset(
            {
                "media": xr.DataArray(
                    np.arange(4, dtype=float).reshape(2, 2, 1),
                    dims=("date", "geo", "channel"),
                    coords={"date": dates, "geo": geos, "channel": ["channel_1"]},
                )
            }
        )
        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(ValueError, match="no 'date' coordinate"):
            to_mmm_dataset(
                ds_in,
                y,
                date_column="date",
                dims=("geo",),
                channel_columns=["channel_1"],
            )

    def test_y_as_dataframe_multi_column_raises(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=2, freq="W"),
                "channel_1": [1.0, 2.0],
            }
        )
        y = pd.DataFrame({"a": [10, 20], "b": [30, 40]})
        with pytest.raises(ValueError, match="must have exactly one column"):
            to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])


class TestToMmmDatasetWithDims:
    """to_mmm_dataset handles extra dimension (panel) columns."""

    def test_panel_data_with_extra_dim(self):
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        X = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "country": ["US", "US", "UK", "UK"],
                "channel_1": [1.0, 2.0, 3.0, 4.0],
            }
        )
        y = pd.Series([10, 20, 30, 40])
        ds = to_mmm_dataset(
            X,
            y,
            date_column="date",
            dims=("country",),
            channel_columns=["channel_1"],
        )
        assert "_channel" in ds.data_vars
        assert "country" in ds.coords
        assert ds.sizes["country"] == 2

    def test_with_control_columns(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
                "price_index": [1.0, 1.1, 0.9],
            }
        )
        y = pd.Series([10, 20, 30])
        ds = to_mmm_dataset(
            X,
            y,
            date_column="date",
            channel_columns=["channel_1"],
            control_columns=["price_index"],
        )
        assert "_control" in ds.data_vars
        assert "control" in ds.coords

    def test_dataframe_with_extra_columns_deduplicates_date(self):
        X = pd.DataFrame(
            {
                "date": ["2023-01-01", "2023-01-01", "2023-01-08"],
                "market": ["US", "UK", "US"],
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = pd.Series([10, 20, 30])
        ds = to_mmm_dataset(
            X,
            y,
            date_column="date",
            channel_columns=["channel_1"],
        )
        assert "_target" in ds.data_vars
        assert ds.sizes["date"] == 2  # deduplicated


class TestToMmmDatasetDateCoercion:
    """to_mmm_dataset coerces date columns to datetime for DataFrame inputs."""

    def test_string_dates_are_coerced(self):
        X = pd.DataFrame(
            {
                "date": ["2023-01-01", "2023-01-08", "2023-01-15"],
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = pd.Series([10, 20, 30])
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert np.issubdtype(ds.coords["date"].values.dtype, np.datetime64)

    def test_non_standard_date_format(self):
        X = pd.DataFrame(
            {
                "date": ["01/01/2023", "01/08/2023", "01/15/2023"],
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        y = pd.Series([10, 20, 30])
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        assert np.issubdtype(ds.coords["date"].values.dtype, np.datetime64)

    @pytest.mark.parametrize(
        "dates",
        [
            pytest.param(["2023-01-01", "2023-01-08", "2023-01-15"], id="str"),
            pytest.param([0, 1, 2], id="int64"),
        ],
    )
    def test_input_dataframe_is_not_mutated(self, dates):
        X = pd.DataFrame({"date": dates, "channel_1": [1.0, 2.0, 3.0]})
        X_before = X.copy()
        y = pd.Series([10, 20, 30])

        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])

        assert np.issubdtype(ds.coords["date"].values.dtype, np.datetime64)
        pd.testing.assert_frame_equal(X, X_before)


class TestToMmmDatasetMultiIndex:
    """to_mmm_dataset handles MultiIndex Series inputs for panel data."""

    def test_multiindex_series_as_y(self):
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        X = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "country": ["US", "US", "UK", "UK"],
                "channel_1": [1.0, 2.0, 3.0, 4.0],
            }
        )
        idx = pd.MultiIndex.from_tuples(
            [(d, c) for d in dates for c in ["US", "UK"]],
            names=["date", "country"],
        )
        y = pd.Series([10, 20, 30, 40], index=idx, name="sales")
        ds = to_mmm_dataset(
            X,
            y,
            date_column="date",
            dims=("country",),
            channel_columns=["channel_1"],
        )
        assert "_target" in ds.data_vars
        assert ds["_target"].dims == ("date", "country")
        assert ds["_target"].shape == (2, 2)


class TestToMmmDatasetValidation:
    """to_mmm_dataset raises clear errors for invalid inputs.

    These error messages are part of the public API contract for users
    constructing xr.Dataset inputs by hand.
    """

    def test_dataset_missing_channel_variable_raises(self):
        ds = xr.Dataset(
            {"other": xr.DataArray([1], dims=("date",))},
            coords={"date": ["2023-01-01"]},
        )
        with pytest.raises(ValueError, match="_channel"):
            to_mmm_dataset(ds, date_column="date", channel_columns=["tv"])

    def test_dataset_missing_date_coord_raises(self):
        ds = xr.Dataset(
            {"_channel": xr.DataArray([[1]], dims=("a", "channel"))},
            coords={"channel": ["tv"]},
        )
        with pytest.raises(ValueError, match="date"):
            to_mmm_dataset(ds, date_column="date", channel_columns=["tv"])

    def test_dataset_missing_channel_coord_raises(self):
        ds = xr.Dataset(
            {"_channel": xr.DataArray([1], dims=("date",))},
            coords={"date": ["2023-01-01"]},
        )
        with pytest.raises(ValueError, match="channel"):
            to_mmm_dataset(ds, date_column="date", channel_columns=["tv"])

    def test_dataset_missing_control_variable_raises(self):
        ds = xr.Dataset(
            {"_channel": xr.DataArray([[1]], dims=("date", "channel"))},
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
            },
        )
        with pytest.raises(ValueError, match="_control"):
            to_mmm_dataset(
                ds,
                date_column="date",
                channel_columns=["tv"],
                control_columns=["price"],
            )

    @pytest.mark.parametrize(
        "control",
        [
            xr.DataArray([1.0], dims=("date",)),
            xr.DataArray([[1.0]], dims=("date", "control")),
        ],
        ids=["no_control_dim", "unlabelled_control_dim"],
    )
    def test_dataset_control_without_control_coord_raises(self, control):
        ds = xr.Dataset(
            {
                "_channel": xr.DataArray([[1]], dims=("date", "channel")),
                "_control": control,
            },
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
            },
        )
        with pytest.raises(ValueError, match="coordinate 'control'"):
            to_mmm_dataset(
                ds,
                date_column="date",
                channel_columns=["tv"],
                control_columns=["price"],
            )

    @pytest.mark.parametrize(
        "channel_columns, control_columns, missing",
        [
            (["tv", "radio"], ["price"], "radio"),
            (["tv"], ["price", "promo"], "promo"),
        ],
        ids=["channel", "control"],
    )
    def test_dataset_missing_declared_label_raises(
        self, channel_columns, control_columns, missing
    ):
        # Reindexing to the declared order would otherwise fill the absent
        # label with NaN, which build_model then zero-fills silently.
        ds = xr.Dataset(
            {
                "_channel": xr.DataArray([[1.0]], dims=("date", "channel")),
                "_control": xr.DataArray([[1.0]], dims=("date", "control")),
            },
            coords={
                "date": pd.date_range("2023-01-01", periods=1, freq="W"),
                "channel": ["tv"],
                "control": ["price"],
            },
        )
        with pytest.raises(KeyError, match=missing):
            to_mmm_dataset(
                ds,
                date_column="date",
                channel_columns=channel_columns,
                control_columns=control_columns,
            )

    def test_dataframe_missing_date_column_raises(self):
        X = pd.DataFrame({"channel_1": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="date_column"):
            to_mmm_dataset(X, date_column="date", channel_columns=["channel_1"])


class TestToMmmDatasetUnsupportedTypes:
    """to_mmm_dataset raises TypeError for completely unsupported inputs."""

    def test_unsupported_x_type_raises(self):
        with pytest.raises(TypeError, match="Unsupported X type"):
            to_mmm_dataset([1, 2, 3], date_column="date", channel_columns=["tv"])

    def test_unsupported_y_type_raises(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="W"),
                "channel_1": [1.0, 2.0, 3.0],
            }
        )
        with pytest.raises(TypeError, match="Unsupported y type"):
            to_mmm_dataset(
                X,
                y="not_a_valid_type",
                date_column="date",
                channel_columns=["channel_1"],
            )


class TestToMmmDatasetExtraVars:
    """to_mmm_dataset carries extra_vars as named data variables."""

    def test_extra_vars_on_dataframe(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=4, freq="W"),
                "channel_1": [1.0, 2.0, 3.0, 4.0],
                "lower_spend": [10.0, 11.0, 12.0, 13.0],
            }
        )
        ds = to_mmm_dataset(
            X,
            date_column="date",
            channel_columns=["channel_1"],
            extra_vars=["lower_spend"],
        )
        assert "lower_spend" in ds.data_vars
        assert ds["lower_spend"].dims == ("date",)

    def test_extra_vars_with_control_columns(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=4, freq="W"),
                "channel_1": [1.0, 2.0, 3.0, 4.0],
                "control_1": [5.0, 6.0, 7.0, 8.0],
                "lower_spend": [10.0, 11.0, 12.0, 13.0],
            }
        )
        ds = to_mmm_dataset(
            X,
            date_column="date",
            channel_columns=["channel_1"],
            control_columns=["control_1"],
            extra_vars=["lower_spend"],
        )
        assert "_control" in ds.data_vars
        assert "lower_spend" in ds.data_vars

    def test_extra_vars_dedupes_on_index_keys_not_values(self):
        """Extra vars dedupe on date/dim keys, like channel and target paths."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2025-01-01", "2025-01-01", "2025-01-08", "2025-01-08"]
                ),
                "market": ["us", "uk", "us", "uk"],
                "upper_spend": [1.0, 2.0, 3.0, 4.0],
                "lower_spend": [10.0, 20.0, 30.0, 40.0],
            }
        )
        y = pd.Series([5.0, 6.0, 7.0, 8.0])

        ds = to_mmm_dataset(
            df,
            y,
            date_column="date",
            dims=(),
            channel_columns=["upper_spend"],
            extra_vars=["lower_spend"],
        )

        assert ds.sizes == {"date": 2, "channel": 1}
        assert ds["lower_spend"].dims == ("date",)

    def test_extra_vars_panel_fillna_ragged_panel(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="W")
        X = pd.DataFrame(
            {
                "date": [dates[0], dates[0], dates[1], dates[2]],
                "geo": ["g1", "g2", "g1", "g1"],
                "channel_1": [1.0, 2.0, 3.0, 4.0],
                "lower_spend": [10.0, 11.0, 12.0, 13.0],
            }
        )
        ds = to_mmm_dataset(
            X,
            date_column="date",
            dims=("geo",),
            channel_columns=["channel_1"],
            extra_vars=["lower_spend"],
        )
        assert not ds["lower_spend"].isnull().any()

    def test_missing_extra_var_raises_key_error(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=2, freq="W"),
                "channel_1": [1.0, 2.0],
            }
        )
        with pytest.raises(KeyError, match="lower_spend"):
            to_mmm_dataset(
                X,
                date_column="date",
                channel_columns=["channel_1"],
                extra_vars=["lower_spend"],
            )

    def test_dataset_extra_vars_validated(self):
        ds = xr.Dataset(
            {
                "_channel": xr.DataArray(
                    [[1.0, 2.0], [3.0, 4.0]],
                    dims=("date", "channel"),
                    coords={
                        "date": pd.date_range("2023-01-01", periods=2, freq="W"),
                        "channel": ["tv", "digital"],
                    },
                ),
            }
        )
        with pytest.raises(KeyError, match="lower_spend"):
            to_mmm_dataset(
                ds,
                date_column="date",
                channel_columns=["tv", "digital"],
                extra_vars=["lower_spend"],
            )


class TestToMmmDatasetLayout:
    """Regression tests for #3224.

    The model registers the media, controls and target with the layout they
    have in the returned dataset, and prediction writes new data into it in
    ``("date", *dims, <coordinate>)`` order, so the returned variables take that
    layout whatever order the input's dims are in.
    """

    @staticmethod
    def _dataset() -> xr.Dataset:
        rng = np.random.default_rng(0)
        coords = {
            "date": pd.date_range("2023-01-01", periods=4, freq="W"),
            "geo": ["a", "b", "c"],
        }
        return xr.Dataset(
            {
                "media": xr.DataArray(
                    rng.uniform(size=(4, 3, 2)),
                    dims=("date", "geo", "channel"),
                    coords={**coords, "channel": ["tv", "radio"]},
                ),
                "_control": xr.DataArray(
                    rng.uniform(size=(4, 3, 2)),
                    dims=("date", "geo", "control"),
                    coords={**coords, "control": ["price", "promo"]},
                ),
                "target": xr.DataArray(
                    rng.uniform(size=(4, 3)), dims=("date", "geo"), coords=coords
                ),
            }
        )

    @pytest.mark.parametrize(
        "layouts",
        [
            pytest.param(
                {
                    "media": ("geo", "date", "channel"),
                    "_control": ("control", "geo", "date"),
                    "target": ("geo", "date"),
                },
                id="date_not_first",
            ),
            pytest.param(
                {
                    "media": ("date", "channel", "geo"),
                    "_control": ("date", "control", "geo"),
                },
                id="coordinate_before_geo",
            ),
        ],
    )
    def test_dataset_variables_take_canonical_layout(self, layouts):
        expected = self._dataset()
        X = expected.copy()
        for name, dims in layouts.items():
            X[name] = X[name].transpose(*dims)

        ds = to_mmm_dataset(
            X,
            date_column="date",
            dims=("geo",),
            channel_columns=["tv", "radio"],
            control_columns=["price", "promo"],
        )

        for name, source, canonical in [
            ("_channel", "media", ("date", "geo", "channel")),
            ("_control", "_control", ("date", "geo", "control")),
            ("_target", "target", ("date", "geo")),
        ]:
            assert ds[name].dims == canonical, name
            np.testing.assert_array_equal(
                ds[name].values, expected[source].values, err_msg=name
            )

    @pytest.mark.parametrize(
        "name, transform, expected_dims",
        [
            pytest.param(
                "_control",
                lambda da: da.isel(geo=0, drop=True).transpose("control", "date"),
                ("date", "control"),
                id="missing_panel_dim",
            ),
            pytest.param(
                "media",
                lambda da: da.expand_dims(product=["p1", "p2"]).transpose(
                    "product", "date", "geo", "channel"
                ),
                ("date", "geo", "product", "channel"),
                id="extra_dim",
            ),
        ],
    )
    def test_layout_only_reorders_dims(self, name, transform, expected_dims):
        X = self._dataset()
        X[name] = transform(X[name])

        ds = to_mmm_dataset(
            X,
            date_column="date",
            dims=("geo",),
            channel_columns=["tv", "radio"],
            control_columns=["price", "promo"],
        )

        internal = {"media": "_channel"}.get(name, name)
        assert ds[internal].dims == expected_dims

    def test_multiindex_y_with_dim_level_first_takes_canonical_layout(self):
        dates = pd.date_range("2023-01-01", periods=2, freq="W")
        X = pd.DataFrame(
            {
                "date": list(dates) * 3,
                "country": ["US"] * 2 + ["UK"] * 2 + ["DE"] * 2,
                "channel_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        y = X.set_index(["country", "date"])["channel_1"].mul(10).rename("sales")

        ds = to_mmm_dataset(
            X,
            y,
            date_column="date",
            dims=("country",),
            channel_columns=["channel_1"],
        )

        assert ds["_target"].dims == ("date", "country")
        xr.testing.assert_equal(
            ds["_target"], ds["_channel"].sel(channel="channel_1", drop=True) * 10
        )


class TestTzAwareDateColumn:
    """gh-3292: a tz-aware date column used to zero out the fitted target."""

    def test_tz_aware_dates_warn_and_align_the_target(self):
        X = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=5, freq="W", tz="UTC"),
                "channel_1": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        y = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], name="target")
        with pytest.warns(UserWarning, match="time-zone aware"):
            ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        target = ds["_target"].values
        assert not np.all(np.isnan(target))
        assert np.allclose(target, [10.0, 20.0, 30.0, 40.0, 50.0])

    def test_all_nan_target_from_a_dataset_raises(self):
        # gh-3292: a Dataset that already carries an all-NaN target (a saved
        # alignment gone wrong) would fit zeros silently; the conversion
        # refuses instead of letting build_model clamp it.
        X = xr.Dataset(
            {
                "_channel": (("date", "channel"), np.ones((5, 1))),
                "_target": (("date",), np.full(5, np.nan)),
            },
            coords={
                "date": pd.date_range("2025-01-01", periods=5, freq="W"),
                "channel": ["channel_1"],
            },
        )
        with pytest.raises(ValueError, match="entirely NaN"):
            to_mmm_dataset(X, y=None, date_column="date", channel_columns=["channel_1"])

    def test_all_nan_target_from_a_misaligned_series_keeps_values(self):
        # gh-3292, positional case: a plain Series y keeps its values even
        # when its index disagrees with the date column of X, because
        # _to_mmm_target drops a non-MultiIndex Series index. The guard
        # fires for the label-aligned input forms instead (the Dataset
        # path above and the panel path below).
        X = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=5, freq="W"),
                "channel_1": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        y = pd.Series(
            [10.0, 20.0, 30.0, 40.0, 50.0],
            index=pd.date_range("2030-01-01", periods=5, freq="W"),
            name="target",
        )
        ds = to_mmm_dataset(X, y, date_column="date", channel_columns=["channel_1"])
        # The conversion keeps the values and the caller-visible dates.
        # Sanity-check that this input still carries its values here.
        assert np.allclose(ds["_target"].values, [10.0, 20.0, 30.0, 40.0, 50.0])

    def test_all_nan_target_from_a_misaligned_panel_series_raises(self):
        # gh-3292, panel case: y is a MultiIndex Series whose dates do not
        # match the date column of X. The merge aligns by label and fills
        # the target with NaN, which used to fit an all-zero grid silently;
        # the conversion raises at the point the target lands in the
        # dataset.
        dates = pd.date_range("2025-01-01", periods=2, freq="W")
        X = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "country": ["US", "US", "UK", "UK"],
                "channel_1": [1.0, 2.0, 3.0, 4.0],
            }
        )
        wrong_dates = pd.date_range("2030-01-01", periods=2, freq="W")
        idx = pd.MultiIndex.from_tuples(
            [(d, c) for d in wrong_dates for c in ["US", "UK"]],
            names=["date", "country"],
        )
        y = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx, name="sales")
        with pytest.raises(ValueError, match="entirely NaN"):
            to_mmm_dataset(
                X,
                y,
                date_column="date",
                dims=("country",),
                channel_columns=["channel_1"],
            )
