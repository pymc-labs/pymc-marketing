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
"""Unit tests for OriginalScaleIndex."""

import warnings

import numpy as np
import pytest
import xarray as xr
from xarray.indexes import PandasIndex

from pymc_marketing.mmm.original_scale_index import (
    OriginalScaleIndex,
    restore_pandas_indexes,
)


@pytest.fixture()
def x() -> np.ndarray:
    return np.linspace(0, 1, 5)


@pytest.fixture()
def channels() -> np.ndarray:
    return np.array(["TV", "Radio"])


@pytest.fixture()
def channel_scale(channels) -> xr.DataArray:
    return xr.DataArray(
        [5000.0, 1200.0],
        dims=["channel"],
        coords={"channel": channels},
    )


@pytest.fixture()
def curve(x, channels, channel_scale) -> xr.DataArray:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(1, 20, len(channels), len(x)))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "channel", "x"],
        coords={"chain": [0], "draw": np.arange(20), "channel": channels, "x": x},
    )
    return da.drop_indexes(["x", "channel"]).set_xindex(
        ["x", "channel"], OriginalScaleIndex, channel_scale=channel_scale
    )


def test_set_xindex_creates_original_scale_index(curve) -> None:
    assert isinstance(curve.xindexes["channel"], OriginalScaleIndex)
    assert isinstance(curve.xindexes["x"], OriginalScaleIndex)
    assert curve.xindexes["x"] is curve.xindexes["channel"]


def test_x_original_property(curve, x, channel_scale) -> None:
    idx = curve.xindexes["channel"]
    # x_original should have dims (x, channel) with original-domain values
    xo = idx.x_original
    assert set(xo.dims) == {"x", "channel"}
    np.testing.assert_allclose(xo.sel(channel="TV").values, x * 5000.0)
    np.testing.assert_allclose(xo.sel(channel="Radio").values, x * 1200.0)


@pytest.mark.parametrize("channel,expected_scale", [("TV", 5000.0), ("Radio", 1200.0)])
def test_sel_channel_returns_original_domain_x(
    curve, x, channel, expected_scale
) -> None:
    result = curve.sel(channel=channel)
    np.testing.assert_allclose(result.coords["x"].values, x * expected_scale)


def test_sel_channel_removes_channel_dim(curve) -> None:
    result = curve.sel(channel="TV")
    assert "channel" not in result.dims


def test_sel_channel_x_index_is_pandas_index_after_selection(curve) -> None:
    result = curve.sel(channel="TV")
    assert isinstance(result.xindexes["x"], PandasIndex)


def test_sel_unknown_channel_raises(curve) -> None:
    with pytest.raises(KeyError, match="not all values found"):
        curve.sel(channel="Unknown")


def test_isel_x_slice_returns_new_original_scale_index(curve) -> None:
    result = curve.isel(x=slice(0, 3))
    assert isinstance(result.xindexes["channel"], OriginalScaleIndex)
    assert result.sizes["x"] == 3


def test_isel_channel_scalar_drops_index(curve, x) -> None:
    result = curve.isel(channel=0)
    assert "channel" not in result.xindexes
    # Positional selection keeps the scaled axis; .sel gives the spend axis.
    np.testing.assert_allclose(result.coords["x"].values, x)


def test_equals_same_index(x, channel_scale) -> None:
    idx1 = OriginalScaleIndex._from_x_and_scale(x, channel_scale)
    idx2 = OriginalScaleIndex._from_x_and_scale(x.copy(), channel_scale.copy())
    assert idx1.equals(idx2)


def test_equals_different_scales(x, channels) -> None:
    scale1 = xr.DataArray(
        [5000.0, 1200.0], dims=["channel"], coords={"channel": channels}
    )
    scale2 = xr.DataArray(
        [9999.0, 1200.0], dims=["channel"], coords={"channel": channels}
    )
    idx1 = OriginalScaleIndex._from_x_and_scale(x, scale1)
    idx2 = OriginalScaleIndex._from_x_and_scale(x, scale2)
    assert not idx1.equals(idx2)


def test_repr_pins_exact_format(curve) -> None:
    assert repr(curve.xindexes["channel"]) == (
        "OriginalScaleIndex(scale_dims=['channel'], n_x=5)"
    )


def test_az_hdi_preserves_original_scale_index(curve) -> None:
    az = pytest.importorskip("arviz")
    hdi = az.hdi(curve)
    assert isinstance(hdi.xindexes["channel"], OriginalScaleIndex)


def test_az_hdi_sel_channel_gives_original_domain_x(curve, x) -> None:
    az = pytest.importorskip("arviz")
    hdi = az.hdi(curve)
    scales = {"TV": 5000.0, "Radio": 1200.0}
    for ch, scale in scales.items():
        hdi_ch = hdi.sel(channel=ch)
        np.testing.assert_allclose(hdi_ch.coords["x"].values, x * scale)


def test_restore_pandas_indexes_allows_pandas_export(curve, x) -> None:
    """The helper restores default indexes so pandas exports work again."""
    restored = restore_pandas_indexes(curve)
    frame = restored.to_dataframe(name="curve")
    assert "x" in frame.index.names
    assert "channel" in frame.index.names
    # Coordinate labels survive: the full curve's x stays the scaled axis
    # (original-domain x appears after selecting a channel).
    np.testing.assert_allclose(
        np.sort(np.unique(frame.index.get_level_values("x"))), np.sort(x)
    )
    assert isinstance(restored.xindexes["x"], PandasIndex)
    assert isinstance(restored.xindexes["channel"], PandasIndex)


def test_restore_pandas_indexes_passes_plain_data_through() -> None:
    plain = xr.DataArray(
        np.arange(6.0), dims="x", coords={"x": np.linspace(0.0, 1.0, 6)}
    )
    result = restore_pandas_indexes(plain)
    assert result.identical(plain)
    # Already-restored data stays untouched
    assert restore_pandas_indexes(result).identical(plain)


def test_to_series_uses_original_domain_x(curve, x) -> None:
    tv = curve.isel(chain=0).sel(channel="TV")
    series = tv.to_series()
    x_in_series = series.index.get_level_values("x")
    expected = x * 5000.0
    np.testing.assert_allclose(np.sort(np.unique(x_in_series)), np.sort(expected))


def test_from_variables_raises_without_x(channels, channel_scale) -> None:
    variables = {"channel": xr.Variable("channel", channels)}
    with pytest.raises(ValueError, match="requires an 'x' variable"):
        OriginalScaleIndex.from_variables(
            variables, options={"channel_scale": channel_scale}
        )


def test_reordered_channel_scale_selects_the_right_data() -> None:
    """A channel_scale in a different order must not flip which channel's data sel returns."""
    channels = np.array(["TV", "Radio"])
    x = np.linspace(0, 1, 3)
    data = xr.DataArray(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        dims=["channel", "x"],
        coords={"channel": channels, "x": x},
    )
    scale = xr.DataArray(
        [1200.0, 5000.0],  # Radio, TV order: opposite of the data
        dims=["channel"],
        coords={"channel": np.array(["Radio", "TV"])},
    )
    curve = data.drop_indexes(["x", "channel"]).set_xindex(
        ["x", "channel"], OriginalScaleIndex, channel_scale=scale
    )
    tv = curve.sel(channel="TV")
    np.testing.assert_allclose(tv.values, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(tv.coords["x"].values, x * 5000.0)


def test_channel_scale_missing_label_raises() -> None:
    """A scale-dim label on the data that channel_scale does not cover raises."""
    channels = np.array(["TV", "Radio"])
    x = np.linspace(0, 1, 3)
    data = xr.DataArray(
        np.ones((2, 3)),
        dims=["channel", "x"],
        coords={"channel": channels, "x": x},
    )
    scale = xr.DataArray(
        [5000.0],
        dims=["channel"],
        coords={"channel": np.array(["TV"])},
    )
    with pytest.raises(KeyError, match="not all values found"):
        data.drop_indexes(["x", "channel"]).set_xindex(
            ["x", "channel"], OriginalScaleIndex, channel_scale=scale
        )


def test_channel_scale_surplus_label_is_dropped() -> None:
    """A channel_scale label the data does not have is dropped at construction."""
    channels = np.array(["TV", "Radio"])
    x = np.linspace(0, 1, 3)
    data = xr.DataArray(
        np.ones((2, 3)),
        dims=["channel", "x"],
        coords={"channel": channels, "x": x},
    )
    scale = xr.DataArray(
        [5000.0, 1200.0, 100.0],
        dims=["channel"],
        coords={"channel": np.array(["TV", "Radio", "Print"])},
    )
    curve = data.drop_indexes(["x", "channel"]).set_xindex(
        ["x", "channel"], OriginalScaleIndex, channel_scale=scale
    )
    np.testing.assert_allclose(curve.sel(channel="TV").coords["x"].values, x * 5000.0)


def test_from_variables_raises_without_channel_scale(x) -> None:
    variables = {"x": xr.Variable("x", x)}
    with pytest.raises(ValueError, match="requires 'channel_scale'"):
        OriginalScaleIndex.from_variables(variables, options={})


def test_panel_2d_scale_sel_both_dims_gives_original_domain_x(x) -> None:
    """Panel model: channel_scale has dims ('country', 'channel')."""
    countries = np.array(["US", "UK"])
    channels = np.array(["TV", "Radio"])
    scale_data = np.array([[5000.0, 1200.0], [3000.0, 800.0]])
    channel_scale = xr.DataArray(
        scale_data,
        dims=["country", "channel"],
        coords={"country": countries, "channel": channels},
    )
    da = xr.DataArray(
        np.ones((len(countries), len(channels), len(x))),
        dims=["country", "channel", "x"],
        coords={"country": countries, "channel": channels, "x": x},
    )
    da = da.drop_indexes(["x", "channel", "country"]).set_xindex(
        ["x", "channel", "country"], OriginalScaleIndex, channel_scale=channel_scale
    )

    result = da.sel(channel="TV", country="US")
    np.testing.assert_allclose(result.coords["x"].values, x * 5000.0)

    result_uk_radio = da.sel(channel="Radio", country="UK")
    np.testing.assert_allclose(result_uk_radio.coords["x"].values, x * 800.0)


def test_panel_2d_scale_partial_sel_returns_original_scale_index(x) -> None:
    """Selecting only one dim of a 2-D scale preserves the index for the remaining dim."""
    countries = np.array(["US", "UK"])
    channels = np.array(["TV", "Radio"])
    scale_data = np.array([[5000.0, 1200.0], [3000.0, 800.0]])
    channel_scale = xr.DataArray(
        scale_data,
        dims=["country", "channel"],
        coords={"country": countries, "channel": channels},
    )
    da = xr.DataArray(
        np.ones((len(countries), len(channels), len(x))),
        dims=["country", "channel", "x"],
        coords={"country": countries, "channel": channels, "x": x},
    )
    da = da.drop_indexes(["x", "channel", "country"]).set_xindex(
        ["x", "channel", "country"], OriginalScaleIndex, channel_scale=channel_scale
    )

    partial = da.sel(channel="TV")
    assert "country" in partial.dims
    assert isinstance(partial.xindexes.get("x"), OriginalScaleIndex)

    result = partial.sel(country="US")
    np.testing.assert_allclose(result.coords["x"].values, x * 5000.0)


def test_sel_channel_list_keeps_original_scale_index(curve) -> None:
    result = curve.sel(channel=["TV", "Radio"])
    assert result.sizes["channel"] == 2
    assert isinstance(result.xindexes["channel"], OriginalScaleIndex)
    # List selection keeps the scaled domain: the original domain is a
    # different axis per channel.
    np.testing.assert_allclose(result.coords["x"].values, np.linspace(0, 1, 5))


def test_sel_channel_slice_works(curve) -> None:
    """Slices on scale dims resolve through PandasIndex (monotonic labels)."""
    channels_sorted = np.array(["Radio", "TV"])
    channel_scale = xr.DataArray(
        [1200.0, 5000.0], dims=["channel"], coords={"channel": channels_sorted}
    )
    da = xr.DataArray(
        np.ones((2, 5)),
        dims=["channel", "x"],
        coords={"channel": channels_sorted, "x": np.linspace(0, 1, 5)},
    )
    curve_sorted = da.drop_indexes(["x", "channel"]).set_xindex(
        ["x", "channel"], OriginalScaleIndex, channel_scale=channel_scale
    )
    result = curve_sorted.sel(channel=slice("Radio", "TV"))
    assert list(result.coords["channel"].values) == ["Radio", "TV"]
    assert isinstance(result.xindexes["channel"], OriginalScaleIndex)


def test_isel_channel_list_keeps_original_scale_index(curve) -> None:
    result = curve.isel(channel=[0, 1])
    assert result.sizes["channel"] == 2
    assert isinstance(result.xindexes["channel"], OriginalScaleIndex)


def test_isel_channel_slice_keeps_original_scale_index(curve) -> None:
    result = curve.isel(channel=slice(0, 2))
    assert result.sizes["channel"] == 2
    assert isinstance(result.xindexes["channel"], OriginalScaleIndex)


def test_isel_x_scalar_drops_index(curve) -> None:
    result = curve.isel(x=2)
    assert "x" not in result.dims
    assert "channel" not in result.xindexes
    np.testing.assert_allclose(result.coords["x"].values, 0.5)


def test_isel_fully_reduced_returns_scalar(curve) -> None:
    result = curve.isel(channel=0, x=2)
    assert "channel" not in result.dims
    assert "x" not in result.dims
    np.testing.assert_allclose(result.coords["x"].values, 0.5)


def test_groupby_channel_works(curve) -> None:
    groups = dict(list(curve.groupby("channel")))
    assert set(groups) == {"TV", "Radio"}
    # NOTE: groups keep scaled x because groupby reduces via a one-element
    # list; see the Notes section of OriginalScaleIndex.
    np.testing.assert_allclose(groups["TV"].coords["x"].values, np.linspace(0, 1, 5))


def test_sel_combined_x_slice_is_spend_domain(curve, x) -> None:
    combined = curve.sel(channel="TV", x=slice(0, 2500))
    chained = curve.sel(channel="TV").sel(x=slice(0, 2500))
    np.testing.assert_allclose(combined.coords["x"].values, [0.0, 1250.0, 2500.0])
    np.testing.assert_allclose(combined.values, chained.values)
    assert isinstance(combined.xindexes["x"], PandasIndex)


def test_sel_combined_x_list_is_spend_domain(curve) -> None:
    result = curve.sel(channel="TV", x=[1250.0, 5000.0])
    np.testing.assert_allclose(result.coords["x"].values, [1250.0, 5000.0])
    assert isinstance(result.xindexes["x"], PandasIndex)


def test_sel_combined_scalar_x_raises(curve) -> None:
    with pytest.raises(NotImplementedError, match="Chain the selection"):
        curve.sel(channel="TV", x=2500.0)


def test_sel_x_scalar_without_scale_dims_raises(curve) -> None:
    with pytest.raises(NotImplementedError, match="scale dimensions"):
        curve.sel(x=2500.0)


def test_sel_x_slice_without_scale_dims_raises(curve) -> None:
    with pytest.raises(NotImplementedError, match="scale dimensions"):
        curve.sel(x=slice(0, 2500))


def test_sel_x_slice_with_partially_resolved_scale_dims_raises(curve) -> None:
    with pytest.raises(NotImplementedError, match="unresolved"):
        curve.sel(channel=["TV", "Radio"], x=slice(0, 2500))


def test_sel_x_scalar_after_scale_dims_is_spend_domain(curve, x) -> None:
    tv = curve.sel(channel="TV")
    result = tv.sel(x=2500.0)
    np.testing.assert_allclose(result.coords["x"].values, 2500.0)
    np.testing.assert_allclose(result.values, tv.isel(x=2).values)


def test_sel_x_nearest_after_scale_dims(curve) -> None:
    tv = curve.sel(channel="TV")
    result = tv.sel(x=2600.0, method="nearest")
    np.testing.assert_allclose(result.coords["x"].values, 2500.0)


def test_drop_indexes_escape_hatch(curve) -> None:
    raw = curve.drop_indexes(["channel", "x"])
    result = raw.sel(x=0.5)
    np.testing.assert_allclose(result.coords["x"].values, 0.5)


def test_create_variables_keeps_passed_attrs(curve) -> None:
    idx = curve.xindexes["channel"]
    passed = {"x": xr.Variable("x", np.linspace(0, 1, 5), attrs={"units": "scaled"})}
    result = idx.create_variables(passed)
    assert result["x"].attrs == {"units": "scaled"}
    assert "channel" in result


def test_sel_channel_reorder_keeps_labels_with_data(curve) -> None:
    result = curve.sel(channel=["Radio", "TV"])
    assert list(result.coords["channel"].values) == ["Radio", "TV"]
    np.testing.assert_allclose(result.values[:, :, 0], curve.values[:, :, 1])


def test_isel_x_scalar_then_sel_channel(curve) -> None:
    result = curve.isel(x=2).sel(channel="TV")
    np.testing.assert_allclose(result.values, curve.values[:, :, 0, 2])


def test_partial_sel_keeps_one_index_and_labels_with_data(x) -> None:
    countries = np.array(["US", "UK"])
    channels = np.array(["TV", "Radio"])
    channel_scale = xr.DataArray(
        [[5000.0, 1200.0], [3000.0, 800.0]],
        dims=["country", "channel"],
        coords={"country": countries, "channel": channels},
    )
    da = xr.DataArray(
        np.ones((2, 2, len(x))),
        dims=["country", "channel", "x"],
        coords={"country": countries, "channel": channels, "x": x},
    )
    da = da.drop_indexes(["x", "channel", "country"]).set_xindex(
        ["x", "channel", "country"], OriginalScaleIndex, channel_scale=channel_scale
    )
    partial = da.sel(channel="TV")
    assert partial.xindexes["x"] is partial.xindexes["country"]
    result = partial.isel(x=slice(0, 3)).sel(country="UK")
    np.testing.assert_allclose(result.coords["x"].values, x[:3] * 3000.0)


def test_scalar_isel_leaves_no_index_on_the_scalar_coord(curve) -> None:
    squeezed = curve.sel(channel=["TV"]).squeeze("channel", drop=True)
    assert "channel" not in squeezed.xindexes
    assert "x" not in curve.isel(x=2).drop_vars("x").coords


def test_rename_managed_coord_raises(curve) -> None:
    with pytest.raises(NotImplementedError, match="rename"):
        curve.rename(x="spend")
    assert isinstance(curve.rename(draw="d").xindexes["channel"], OriginalScaleIndex)


def test_channel_scale_dim_missing_from_set_xindex_raises(x, channels) -> None:
    """A channel_scale dim not passed to set_xindex gets a clear error."""
    channel_scale = xr.DataArray(
        [[5000.0, 1200.0], [3000.0, 800.0]],
        dims=["country", "channel"],
        coords={"country": ["US", "UK"], "channel": channels},
    )
    da = xr.DataArray(
        np.ones((len(channels), len(x))),
        dims=["channel", "x"],
        coords={"channel": channels, "x": x},
    )
    with pytest.raises(ValueError, match="were not passed to set_xindex"):
        da.drop_indexes(["x", "channel"]).set_xindex(
            ["x", "channel"], OriginalScaleIndex, channel_scale=channel_scale
        )


def test_vectorized_sel_raises(curve) -> None:
    """Vectorized selection on a scale dim is refused with guidance."""
    with pytest.raises(NotImplementedError, match="vectorized"):
        curve.sel(channel=xr.DataArray(["TV", "Radio"], dims="pt"))


def test_numpydoc_renders_selection_semantics_and_limitations() -> None:
    """Non-standard sections are folded into Notes so numpydoc keeps their text."""
    numpydoc = pytest.importorskip("numpydoc.docscrape")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc = numpydoc.ClassDoc(OriginalScaleIndex)
    unknown = [str(w.message) for w in caught if "Unknown section" in str(w.message)]
    assert unknown == []
    text = str(doc)
    # Selection-semantics rules and the known-limitations list both survive.
    assert "groupby" in text
    assert "to_dataframe" in text
    assert "Vectorized selection" in text
