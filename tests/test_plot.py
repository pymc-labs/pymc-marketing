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
from collections.abc import Generator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pymc_marketing.mmm.original_scale_index import OriginalScaleIndex
from pymc_marketing.plot import (
    drop_scalar_coords,
    plot_curve,
    plot_hdi,
    plot_samples,
    random_samples,
    selections,
    set_subplot_kwargs_defaults,
)


@pytest.fixture
def auto_close_figures() -> Generator[None]:
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "coords, expected",
    [
        ({}, [{}]),
        ({"channel": [1, 2, 3]}, [{"channel": 1}, {"channel": 2}, {"channel": 3}]),
        (
            {"channel": [1, 2], "country": ["A", "B"]},
            [
                {"channel": 1, "country": "A"},
                {"channel": 1, "country": "B"},
                {"channel": 2, "country": "A"},
                {"channel": 2, "country": "B"},
            ],
        ),
    ],
)
def test_selections(coords, expected) -> None:
    assert list(selections(coords)) == expected


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [
            range(1),
            range(10),
        ]
    )
    return pd.DataFrame(
        np.random.randn(10, 1),
        index=index,
        columns=["y"],
    )


def test_random_samples(sample_frame) -> None:
    rng = np.random.default_rng(0)
    n = 5
    idx = random_samples(rng, n=n, n_chains=1, n_draws=10)

    assert len(idx) == n
    assert idx == [
        (0, 4),
        (0, 7),
        (0, 2),
        (0, 3),
        (0, 5),
    ]
    df_sub = sample_frame.loc[idx, :]
    assert len(df_sub) == n


@pytest.fixture(scope="module")
def mock_curve() -> xr.DataArray:
    coords = {
        "chain": np.arange(1),
        "draw": np.arange(15),
        "geo": np.arange(5),
        "day": np.arange(31),
    }
    return xr.DataArray(
        np.ones((1, 15, 5, 31)),
        coords=coords,
    )


@pytest.mark.parametrize(
    "plot_func, same_axes, legend",
    [
        pytest.param(plot_samples, True, True, id="legend-same_axes-plot_samples"),
        pytest.param(plot_hdi, True, True, id="legend-same_axes-plot_hdi"),
        pytest.param(
            plot_samples, False, True, id="legend-different_axes-plot_samples"
        ),
        pytest.param(plot_samples, True, False, id="no_legend-same_axes-plot_samples"),
        pytest.param(plot_hdi, True, False, id="no_legend-same_axes-plot_hdi"),
        pytest.param(plot_hdi, False, False, id="no_legend-different_axes-plot_hdi"),
    ],
)
def test_plot_functions(mock_curve, plot_func, same_axes: bool, legend: bool) -> None:
    fig, axes = plot_func(
        mock_curve,
        non_grid_names={"day"},
        same_axes=same_axes,
        legend=legend,
    )

    assert axes.size == (1 if same_axes else mock_curve.sizes["geo"])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_curve_datetime_axis() -> None:
    # A datetime coordinate must be drawn with the matplotlib date converter so the
    # sample lines and the HDI band share the same x units. Without x_compat=True,
    # pandas draws the lines in period ordinals while the band uses matplotlib date
    # ordinals, which mangles the x-axis tick labels. See issue #2682.
    dates = pd.date_range("2023-01-01", periods=25, freq="D")
    curve = xr.DataArray(
        np.random.randn(1, 15, 25),
        coords={"chain": [0], "draw": np.arange(15), "date": dates},
        dims=("chain", "draw", "date"),
        name="curve",
    )

    fig, axes = plot_curve(curve, "date", n_samples=5)
    ax = np.ravel(axes)[0]
    fig.canvas.draw()

    line_x = ax.get_lines()[0].get_xdata()
    assert all(isinstance(x, pd.Timestamp) for x in line_x)
    plt.close(fig)


@pytest.mark.parametrize(
    "non_grid_names",
    [pytest.param("day", id="string"), pytest.param({"day"}, id="set")],
)
def test_plot_curve_non_grid_names_type(mock_curve, non_grid_names) -> None:
    fig, axes = plot_curve(mock_curve, non_grid_names)

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_curve_supply_axes_same_axes(mock_curve) -> None:
    _, ax = plt.subplots()
    axes = np.array([ax])

    fig, modified_axes = plot_curve(
        mock_curve,
        non_grid_names={"day"},
        axes=axes,
        same_axes=True,
    )

    np.testing.assert_equal(axes, modified_axes)
    plt.close(fig)


def test_plot_curve_custom_colors(mock_curve) -> None:
    colors = ["red", "blue", "green", "yellow", "purple"]

    fig, axes = plot_curve(mock_curve, non_grid_names={"day"}, colors=colors)

    for ax, color in zip(axes, colors, strict=True):
        for line in ax.get_lines():
            assert line.get_color() == color

    plt.close(fig)


def test_plot_curve_custom_sel_to_string(mock_curve) -> None:
    def custom_sel_to_string(sel):
        return ", ".join(f"{key}: {value}" for key, value in sel.items())

    fig, axes = plot_curve(
        mock_curve,
        non_grid_names={"day"},
        sel_to_string=custom_sel_to_string,
    )

    titles = [ax.get_title() for ax in axes]

    assert titles == [
        "geo: 0",
        "geo: 1",
        "geo: 2",
        "geo: 3",
        "geo: 4",
    ]

    plt.close(fig)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"n_samples": 3}, id="n_samples"),
        pytest.param({"hdi_probs": [0.5, 0.9]}, id="hdi_probs"),
    ],
)
def test_plot_curve_exposed_parameters(mock_curve, kwargs) -> None:
    fig, axes = plot_curve(
        mock_curve,
        non_grid_names={"day"},
        **kwargs,
    )

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.fixture(scope="module")
def mock_curve_combined(mock_curve) -> xr.DataArray:
    return mock_curve.stack(sample=("chain", "draw"))


@pytest.mark.parametrize(
    "plot_func", [plot_curve, plot_samples, plot_hdi], ids=lambda f: f.__name__
)
@pytest.mark.parametrize(
    "same_axes", [True, False], ids=["same_axes", "different_axes"]
)
def test_plot_functions_combined_sample(
    mock_curve_combined, plot_func, same_axes: bool
) -> None:
    fig, axes = plot_func(
        mock_curve_combined, non_grid_names={"day"}, same_axes=same_axes
    )

    assert axes.size == (1 if same_axes else mock_curve_combined.sizes["geo"])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_curve_combined_sample_n_samples(mock_curve_combined) -> None:
    fig, axes = plot_curve(
        mock_curve_combined, non_grid_names={"day"}, n_samples=3, hdi_probs=[0.5, 0.9]
    )

    assert axes.size == mock_curve_combined.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.fixture(scope="module")
def mock_curve_multi_dim() -> xr.DataArray:
    coords = {
        "chain": np.arange(1),
        "draw": np.arange(15),
        "brand": np.arange(3),
        "geo": np.arange(5),
        "day": np.arange(31),
    }
    return xr.DataArray(
        np.ones((1, 15, 3, 5, 31)),
        coords=coords,
    )


def test_plot_curve_color_dim_faceting(
    mock_curve_multi_dim, auto_close_figures
) -> None:
    fig, axes = plot_curve(mock_curve_multi_dim, {"day"}, color_dim="brand")

    assert axes.size == mock_curve_multi_dim.sizes["geo"]
    assert isinstance(fig, plt.Figure)


def test_plot_curve_color_dim_same_axes(
    mock_curve_multi_dim, auto_close_figures
) -> None:
    fig, axes = plot_curve(
        mock_curve_multi_dim, {"day"}, color_dim="brand", same_axes=True
    )

    assert axes.size == 1
    assert isinstance(fig, plt.Figure)


def test_plot_curve_color_dim_legend(mock_curve_multi_dim, auto_close_figures) -> None:
    _, axes = plot_curve(mock_curve_multi_dim, {"day"}, color_dim="brand")

    leg = axes[0].get_legend()
    assert leg is not None
    labels = [t.get_text() for t in leg.texts]
    assert labels == ["0", "1", "2"]


def test_plot_curve_color_dim_hdi_only(
    mock_curve_multi_dim, auto_close_figures
) -> None:
    _, axes = plot_curve(mock_curve_multi_dim, {"day"}, color_dim="brand", n_samples=0)

    assert axes.size == mock_curve_multi_dim.sizes["geo"]

    leg = axes[0].get_legend()
    assert leg is not None
    labels = [t.get_text() for t in leg.texts]
    assert labels == ["0", "1", "2"]


def test_plot_curve_color_dim_custom_colors(
    mock_curve_multi_dim, auto_close_figures
) -> None:
    colors = ["red", "green", "blue"]

    _, axes = plot_curve(
        mock_curve_multi_dim, {"day"}, color_dim="brand", colors=colors
    )

    ax = axes.flat[0]
    colored_lines = [line for line in ax.get_lines() if line.get_color() in colors]
    assert len(colored_lines) >= 3


def test_plot_curve_color_dim_no_legend(
    mock_curve_multi_dim, auto_close_figures
) -> None:
    _, axes = plot_curve(mock_curve_multi_dim, {"day"}, color_dim="brand", legend=False)

    leg = axes[0].get_legend()
    assert leg is None


def test_plot_curve_n_samples_zero(mock_curve) -> None:
    fig, axes = plot_curve(mock_curve, non_grid_names={"day"}, n_samples=0)

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_curve_n_samples_zero_multi_hdi(mock_curve) -> None:
    fig, axes = plot_curve(
        mock_curve, non_grid_names={"day"}, n_samples=0, hdi_probs=[0.5, 0.8, 0.95]
    )

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_hdi_multiple_hdi_probs(mock_curve) -> None:
    fig, axes = plot_hdi(mock_curve, non_grid_names={"day"}, hdi_prob=[0.5, 0.8, 0.95])

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_hdi_empty_hdi_prob_list(mock_curve) -> None:
    fig, axes = plot_hdi(mock_curve, non_grid_names={"day"}, hdi_prob=[])

    assert axes.size == mock_curve.sizes["geo"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.fixture
def mock_curve_with_scalars() -> xr.DataArray:
    coords = {
        "x": [1, 2, 3],
        "y": [10, 20, 30],
        "scalar1": 42,  # Scalar coordinate
        "scalar2": 3.14,  # Another scalar coordinate
    }
    data = np.random.rand(3, 3)
    return xr.DataArray(data, coords=coords, dims=["x", "y"])


def test_drop_scalar_coords(mock_curve_with_scalars) -> None:
    original_curve = mock_curve_with_scalars.copy(deep=True)  # Make a deep copy
    curve = drop_scalar_coords(mock_curve_with_scalars)

    # Ensure scalar coordinates are removed
    assert "scalar1" not in curve.coords
    assert "scalar2" not in curve.coords

    # Ensure other coordinates are still present
    assert "x" in curve.coords
    assert "y" in curve.coords

    # Ensure data shape is unchanged
    assert curve.shape == (3, 3)

    # Ensure the original DataArray was not modified
    xr.testing.assert_identical(mock_curve_with_scalars, original_curve)


@pytest.fixture
def curve_with_original_scale_index() -> xr.DataArray:
    """Curve with OriginalScaleIndex attached, mimicking sample_saturation_curve(original_scale_index=True)."""
    channels = np.array(["x1", "x2"])
    x = np.linspace(0, 1, 10)
    channel_scale = xr.DataArray(
        [5000.0, 1200.0], dims=["channel"], coords={"channel": channels}
    )
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 50, len(channels), len(x)))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "channel", "x"],
        coords={"chain": [0, 1], "draw": np.arange(50), "channel": channels, "x": x},
    )
    return da.drop_indexes(["x", "channel"]).set_xindex(
        ["x", "channel"], OriginalScaleIndex, channel_scale=channel_scale
    )


def test_drop_scalar_coords_with_original_scale_index(
    curve_with_original_scale_index,
) -> None:
    """drop_scalar_coords must not crash or drop x/channel when OriginalScaleIndex is present."""
    curve = drop_scalar_coords(curve_with_original_scale_index)
    assert "x" in curve.coords
    assert "channel" in curve.coords
    assert isinstance(curve.xindexes["channel"], OriginalScaleIndex)


def test_plot_curve_with_original_scale_index(
    curve_with_original_scale_index, auto_close_figures
) -> None:
    """plot_curve uses original-domain x values when OriginalScaleIndex is present."""
    x_scaled = np.linspace(0, 1, 10)
    channel_scales = {"x1": 5000.0, "x2": 1200.0}
    fig, axes = plot_curve(curve_with_original_scale_index, non_grid_names={"x"})
    assert isinstance(fig, plt.Figure)
    assert axes.size == curve_with_original_scale_index.sizes["channel"]
    # Channels appear in coordinate order: x1, x2
    for ax, (ch, scale) in zip(axes.flat, channel_scales.items(), strict=True):
        lines = ax.get_lines()
        assert len(lines) > 0, f"No lines plotted for channel {ch}"
        np.testing.assert_allclose(
            lines[0].get_xdata(),
            x_scaled * scale,
            err_msg=f"channel {ch}: x data should be original-domain (scaled by {scale})",
        )
    plt.close(fig)


@pytest.mark.parametrize(
    "plot_func", [plot_curve, plot_samples, plot_hdi], ids=lambda f: f.__name__
)
def test_plot_functions_combined_sample_with_original_scale_index(
    curve_with_original_scale_index, plot_func, auto_close_figures
) -> None:
    """Combined-sample input carrying OriginalScaleIndex must unstack and plot."""
    combined = curve_with_original_scale_index.stack(sample=("chain", "draw"))
    fig, axes = plot_func(combined, non_grid_names={"x"})
    assert axes.size == combined.sizes["channel"]
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_curve_without_original_scale_index(auto_close_figures) -> None:
    """plot_curve shows scaled 0-1 x values when no OriginalScaleIndex is attached."""
    channels = np.array(["x1", "x2"])
    x = np.linspace(0, 1, 10)
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 50, len(channels), len(x)))
    curve = xr.DataArray(
        data,
        dims=["chain", "draw", "channel", "x"],
        coords={"chain": [0, 1], "draw": np.arange(50), "channel": channels, "x": x},
    )
    fig, axes = plot_curve(curve, non_grid_names={"x"})
    assert isinstance(fig, plt.Figure)
    for ax in axes.flat:
        lines = ax.get_lines()
        assert len(lines) > 0
        np.testing.assert_allclose(
            lines[0].get_xdata(),
            x,
            err_msg="x data should be scaled 0-1 when no OriginalScaleIndex is attached",
        )
    plt.close(fig)


@pytest.mark.parametrize(
    "subplot_kwargs, total_size, expected",
    [
        ({"ncols": 4}, 9, {"ncols": 4, "nrows": 3}),
        ({"nrows": 4}, 9, {"nrows": 4, "ncols": 3}),
        ({"ncols": 4}, 8, {"ncols": 4, "nrows": 2}),
        ({"ncols": 1}, 5, {"ncols": 1, "nrows": 5}),
        ({"ncols": 3}, 1, {"ncols": 3, "nrows": 1}),
        ({}, 4, {"ncols": 4, "nrows": 1}),
    ],
)
def test_set_subplot_kwargs_defaults(subplot_kwargs, total_size, expected) -> None:
    set_subplot_kwargs_defaults(subplot_kwargs, total_size)
    assert subplot_kwargs == expected


def test_set_subplot_kwargs_defaults_rejects_both() -> None:
    with pytest.raises(ValueError):
        set_subplot_kwargs_defaults({"ncols": 2, "nrows": 2}, total_size=4)
