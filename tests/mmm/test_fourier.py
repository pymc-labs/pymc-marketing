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
import datetime
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pydantic import ValidationError
from pymc_extras.deserialize import (
    DESERIALIZERS,
    register_deserialization,
)
from pymc_extras.prior import Prior
from xarray import DataArray

from pymc_marketing.mmm.fourier import (
    FourierBase,
    MonthlyFourier,
    WeeklyFourier,
    WindowedYearlyFourier,
    YearlyFourier,
    generate_fourier_modes,
)
from pymc_marketing.serialization import serialization as type_registry


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_prior_without_dims(seasonality) -> None:
    prior = Prior("Normal")
    periodicity = seasonality(n_order=2, prior=prior)

    assert periodicity.prior.dims == (periodicity.prefix,)
    assert prior.dims is None


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_prior_doesnt_have_prefix(seasonality) -> None:
    prior = Prior("Normal", dims="hierarchy")
    with pytest.raises(ValueError, match=r"Prior distribution must have"):
        seasonality(n_order=2, prior=prior)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_nodes(seasonality) -> None:
    periodicity = seasonality(n_order=2)

    assert periodicity.nodes == ["sin_1", "sin_2", "cos_1", "cos_2"]


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_sample_prior(seasonality) -> None:
    n_order = 2
    periodicity = seasonality(n_order=n_order)
    prior = periodicity.sample_prior(samples=10)

    assert prior.sizes == {
        "chain": 1,
        "draw": 10,
        periodicity.prefix: n_order * 2,
    }


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_sample_curve(seasonality) -> None:
    n_order = 2
    periodicity = seasonality(n_order=n_order)
    prior = periodicity.sample_prior(samples=10)
    curve = periodicity.sample_curve(prior)

    assert curve.sizes == {
        "chain": 1,
        "draw": 10,
        "day": np.ceil(periodicity.days_in_period) + 1,
    }


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_sample_curve_use_dates(seasonality) -> None:
    n_order = 2
    periodicity = seasonality(n_order=n_order)
    prior = periodicity.sample_prior(samples=10)
    curve = periodicity.sample_curve(prior, use_dates=True)

    assert curve.sizes == {
        "chain": 1,
        "draw": 10,
        "date": np.ceil(periodicity.days_in_period) + 1,
    }


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_sample_curve_same_size(seasonality) -> None:
    n_order = 2
    periodicity = seasonality(n_order=n_order)
    prior = periodicity.sample_prior(samples=10)
    curve_without_dates = periodicity.sample_curve(prior, use_dates=False)
    curve_with_dates = periodicity.sample_curve(prior, use_dates=True)

    assert curve_without_dates.shape == curve_with_dates.shape


def create_mock_variable(coords):
    shape = [len(values) for values in coords.values()]

    return xr.DataArray(
        np.ones(shape),
        coords=coords,
    )


@pytest.fixture
def mock_parameters() -> xr.Dataset:
    n_chains = 1
    n_draws = 250

    return xr.Dataset(
        {
            "fourier_beta": create_mock_variable(
                coords={
                    "chain": np.arange(n_chains),
                    "draw": np.arange(n_draws),
                    "fourier": ["sin_1", "sin_2", "cos_1", "cos_2"],
                }
            ).rename("fourier_beta"),
            "another_larger_variable": create_mock_variable(
                coords={
                    "chain": np.arange(n_chains),
                    "draw": np.arange(n_draws),
                    "additional_dim": np.arange(10),
                }
            ).rename("another_larger_variable"),
        },
    )


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_sample_curve_additional_dims(mock_parameters, seasonality) -> None:
    periodicity = seasonality(n_order=2)
    curve = periodicity.sample_curve(mock_parameters)

    assert curve.sizes == {
        "chain": 1,
        "draw": 250,
        "day": np.ceil(periodicity.days_in_period) + 1,
    }


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_additional_dimension(seasonality) -> None:
    prior = Prior("Normal", dims=("fourier", "additional_dim", "yet_another_dim"))
    periodicity = YearlyFourier(n_order=2, prior=prior)

    coords = {
        "additional_dim": range(2),
        "yet_another_dim": range(3),
    }
    prior = periodicity.sample_prior(samples=10, coords=coords)
    curve = periodicity.sample_curve(prior)

    assert curve.sizes == {
        "chain": 1,
        "draw": 10,
        "additional_dim": 2,
        "yet_another_dim": 3,
        "day": np.ceil(periodicity.days_in_period) + 1,
    }


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_plot_curve(seasonality) -> None:
    prior = Prior("Normal", dims=("fourier", "additional_dim"))
    periodicity = seasonality(n_order=2, prior=prior)

    coords = {"additional_dim": range(4)}
    prior = periodicity.sample_prior(samples=10, coords=coords)
    curve = periodicity.sample_curve(prior)

    subplot_kwargs = {"ncols": 2}
    fig, axes = periodicity.plot_curve(curve, subplot_kwargs=subplot_kwargs)

    assert isinstance(fig, plt.Figure)
    assert axes.shape == (2, 2)


@pytest.mark.parametrize("n_order", [0, -1, -100])
@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_bad_negative_order(n_order, seasonality) -> None:
    with pytest.raises(
        ValueError,
        match=f"1 validation error for {seasonality.__name__}\\nn_order\\n  Input should be greater than 0",
    ):
        seasonality(n_order=n_order)


@pytest.mark.parametrize(
    argnames="n_order",
    argvalues=[2.5, 100.001, "m", None],
    ids=["neg_float", "neg_float_2", "str", "None"],
)
@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_bad_non_integer_order(n_order, seasonality) -> None:
    with pytest.raises(
        ValueError,
        match=f"1 validation error for {seasonality.__name__}\nn_order\n  Input should be a valid integer",
    ):
        seasonality(n_order=n_order)


@pytest.mark.parametrize(
    "periods, n_order, expected_shape",
    [
        (np.linspace(start=0.0, stop=1.0, num=50), 10, (50, 10 * 2)),
        (np.linspace(start=-1.0, stop=1.0, num=70), 9, (70, 9 * 2)),
        (np.ones(shape=1), 1, (1, 1 * 2)),
    ],
)
@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_fourier_modes_shape(periods, n_order, expected_shape, seasonality) -> None:
    result = generate_fourier_modes(DataArray(periods, dims=("date",)), n_order)
    assert result.eval().shape == expected_shape


@pytest.mark.parametrize(
    "periods, n_order",
    [
        (np.linspace(start=0.0, stop=1.0, num=50), 10),
        (np.linspace(start=-1.0, stop=1.0, num=70), 9),
        (np.ones(shape=1), 1),
    ],
)
def test_fourier_modes_range(periods, n_order):
    fourier_modes = generate_fourier_modes(
        periods=DataArray(periods, dims=("date",)), n_order=n_order
    ).eval()

    assert fourier_modes.min() >= -1.0
    assert fourier_modes.max() <= 1.0


@pytest.mark.parametrize(
    "periods, n_order",
    [
        (np.linspace(start=-1.0, stop=1.0, num=100), 10),
        (np.linspace(start=-10.0, stop=2.0, num=170), 60),
        (np.linspace(start=-15, stop=5.0, num=160), 20),
    ],
)
def test_fourier_modes_frequency_integer_range(periods, n_order):
    fourier_modes = generate_fourier_modes(
        periods=DataArray(periods, dims=("date",)), n_order=n_order
    ).eval()
    assert (fourier_modes[:, :n_order].mean(axis=0) < 1e-10).all()
    assert (fourier_modes[:-1, n_order:].mean(axis=0) < 1e-10).all()

    assert fourier_modes[fourier_modes > 0].shape
    assert fourier_modes[fourier_modes < 0].shape
    assert fourier_modes[fourier_modes == 0].shape
    assert fourier_modes[fourier_modes == 1].shape


@pytest.mark.parametrize(
    "periods, n_order",
    [
        (np.linspace(start=0.0, stop=1.0, num=100), 10),
        (np.linspace(start=0.0, stop=2.0, num=170), 60),
        (np.linspace(start=0.0, stop=5.0, num=160), 20),
        (np.linspace(start=-9.0, stop=1.0, num=100), 10),
        (np.linspace(start=-80.0, stop=2.0, num=170), 60),
        (np.linspace(start=-100.0, stop=-5.0, num=160), 20),
    ],
)
def test_fourier_modes_pythagoras(periods, n_order):
    fourier_modes = generate_fourier_modes(
        periods=DataArray(periods, dims=("date",)), n_order=n_order
    ).eval()
    norm = fourier_modes[:, :n_order] ** 2 + fourier_modes[:, n_order:] ** 2

    assert (abs(norm - 1) < 1e-10).all()


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_apply_sum_kwarg(seasonality) -> None:
    n_order = 3
    fourier = seasonality(n_order=n_order)
    dayofyear = DataArray(np.arange(365), dims=("date",))

    with pm.Model():
        res = fourier.apply(dayofyear, sum=False)
        assert res.dims == ("date", "fourier")

    with pm.Model():
        res = fourier.apply(dayofyear, sum=True)
        assert res.dims == ("date",)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_error_with_prefix_and_variable_name(seasonality) -> None:
    name = "variable_name"
    with pytest.raises(ValueError, match=r"Variable name cannot"):
        seasonality(n_order=2, prefix=name, variable_name=name)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_change_name(seasonality) -> None:
    variable_name = "variable_name"
    fourier = seasonality(n_order=2, variable_name=variable_name)
    prior = fourier.sample_prior(samples=10)
    assert variable_name in prior


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_serialization_to_json(seasonality) -> None:
    fourier = seasonality(n_order=2)
    fourier.model_dump_json()


@pytest.fixture
def yearly_fourier() -> YearlyFourier:
    prior = Prior("Laplace", mu=0, b=1, dims="fourier")
    return YearlyFourier(n_order=2, prior=prior)


@pytest.fixture
def monthly_fourier() -> MonthlyFourier:
    prior = Prior("Laplace", mu=0, b=1, dims="fourier")
    return MonthlyFourier(n_order=2, prior=prior)


@pytest.fixture
def weekly_fourier() -> WeeklyFourier:
    prior = Prior("Laplace", mu=0, b=1, dims="fourier")
    return WeeklyFourier(n_order=2, prior=prior)


def test_get_default_start_date_none_yearly(yearly_fourier: YearlyFourier):
    current_year = datetime.datetime.now().year
    expected_start_date = datetime.datetime(year=current_year, month=1, day=1)
    actual_start_date = yearly_fourier.get_default_start_date()
    assert actual_start_date == expected_start_date


def test_get_default_start_date_none_monthly(monthly_fourier: MonthlyFourier):
    now = datetime.datetime.now()
    expected_start_date = datetime.datetime(year=now.year, month=now.month, day=1)
    actual_start_date = monthly_fourier.get_default_start_date()
    assert actual_start_date == expected_start_date


def test_get_default_start_date_none_weekly(weekly_fourier: WeeklyFourier):
    now = datetime.datetime.now()
    expected_start_date = datetime.datetime.fromisocalendar(
        year=now.year, week=now.isocalendar().week, day=1
    )
    actual_start_date = weekly_fourier.get_default_start_date()
    assert actual_start_date == expected_start_date


def test_get_default_start_date_str_yearly(yearly_fourier: YearlyFourier):
    start_date_str = "2023-02-01"
    actual_start_date = yearly_fourier.get_default_start_date(start_date=start_date_str)
    assert actual_start_date == start_date_str


def test_get_default_start_date_datetime_yearly(yearly_fourier: YearlyFourier):
    start_date_dt = datetime.datetime(2023, 3, 1)
    actual_start_date = yearly_fourier.get_default_start_date(start_date=start_date_dt)
    assert actual_start_date == start_date_dt


def test_get_default_start_date_invalid_type_yearly(yearly_fourier: YearlyFourier):
    invalid_start_date = 12345  # Invalid type again
    with pytest.raises(TypeError) as exc_info:
        yearly_fourier.get_default_start_date(start_date=invalid_start_date)
    assert "start_date must be a datetime.datetime object, a string, or None" in str(
        exc_info.value
    )


def test_get_default_start_date_invalid_type_monthly(monthly_fourier: MonthlyFourier):
    invalid_start_date = [2023, 1, 1]
    with pytest.raises(TypeError) as exc_info:
        monthly_fourier.get_default_start_date(start_date=invalid_start_date)
    assert "start_date must be a datetime.datetime object, a string, or None" in str(
        exc_info.value
    )


def test_fourier_base_instantiation():
    with pytest.raises(TypeError) as exc_info:
        FourierBase(
            n_order=2,
            prior=Prior("Laplace", mu=0, b=1, dims="fourier"),
        )
    assert "Can't instantiate abstract class FourierBase" in str(exc_info.value)


class ArbitraryCode:
    def __init__(self, dims: tuple[str, ...]) -> None:
        self.dims = dims

    def create_variable(self, name: str, xdist: bool = False):
        if xdist:
            return pmd.Normal(name, dims=self.dims)
        else:
            return pm.Normal(name, dims=self.dims)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_fourier_arbitrary_prior(seasonality) -> None:
    prior = ArbitraryCode(dims=("fourier",))
    fourier = seasonality(n_order=4, prior=prior)

    x = DataArray(np.arange(10), dims=("date",))
    with pm.Model():
        y = fourier.apply(x)

    assert y.eval().shape == (10,)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_fourier_arbitrary_prior_sample_prior(seasonality) -> None:
    prior = ArbitraryCode(dims=("fourier",))
    fourier = seasonality(n_order=4, prior=prior)

    prior_samples = fourier.sample_prior(samples=10)

    assert prior_samples[fourier.variable_name].shape == (1, 10, 2 * 4)


@pytest.mark.parametrize(
    argnames="seasonality",
    argvalues=[YearlyFourier, MonthlyFourier, WeeklyFourier],
    ids=[
        "yearly",
        "monthly",
        "weekly",
    ],
)
def test_fourier_dims_modified(seasonality) -> None:
    prior = ArbitraryCode(dims=())
    YearlyFourier(n_order=4, prior=prior)
    assert prior.dims == "fourier"


class SerializableArbitraryCode(ArbitraryCode):
    def to_dict(self):
        return {"dims": self.dims, "msg": "Hello, World!"}


def test_fourier_serializable_arbitrary_prior() -> None:
    prior = SerializableArbitraryCode(dims=("fourier",))
    fourier = YearlyFourier(n_order=4, prior=prior)

    assert fourier.model_dump(mode="json") == {
        "n_order": 4,
        "days_in_period": 365.25,
        "prefix": "fourier",
        "prior": {"dims": ["fourier"], "msg": "Hello, World!"},
        "variable_name": "fourier_beta",
    }


@pytest.mark.parametrize(
    "name, cls, days_in_period",
    [
        ("YearlyFourier", YearlyFourier, 365.25),
        ("MonthlyFourier", MonthlyFourier, 30.4375),
        ("WeeklyFourier", WeeklyFourier, 7),
    ],
    ids=["YearlyFourier", "MonthlyFourier", "WeeklyFourier"],
)
def test_fourier_to_dict(name, cls, days_in_period) -> None:
    fourier = cls(n_order=4)
    assert fourier.to_dict() == {
        "__type__": f"{cls.__module__}.{cls.__qualname__}",
        "class": name,
        "data": {
            "n_order": 4,
            "days_in_period": days_in_period,
            "prefix": "fourier",
            "prior": {
                "dist": "Laplace",
                "kwargs": {"b": 1, "mu": 0},
                "dims": ["fourier"],
            },
            "variable_name": "fourier_beta",
        },
    }


@pytest.fixture
def serialization() -> None:
    register_deserialization(
        is_type=lambda data: data.keys() == {"dims", "msg"},
        deserialize=lambda data: SerializableArbitraryCode(dims=data["dims"]),
    )

    yield

    DESERIALIZERS.pop()


@pytest.mark.parametrize(
    "name, cls",
    [
        ("YearlyFourier", YearlyFourier),
        ("MonthlyFourier", MonthlyFourier),
        ("WeeklyFourier", WeeklyFourier),
    ],
    ids=["YearlyFourier", "MonthlyFourier", "WeeklyFourier"],
)
def test_fourier_deserialization(serialization, name, cls) -> None:
    data = {
        "class": name,
        "data": {
            "n_order": 4,
            "prior": {"dims": ["fourier"], "msg": "Hello, World!"},
        },
    }
    fourier = cls.from_dict(data)

    assert isinstance(fourier, cls)
    assert fourier.n_order == 4
    assert fourier.prefix == "fourier"
    assert fourier.variable_name == "fourier_beta"
    assert isinstance(fourier.prior, SerializableArbitraryCode)


class TestFourierRoundtrips:
    @pytest.mark.parametrize(
        "cls_name",
        ["YearlyFourier", "MonthlyFourier", "WeeklyFourier"],
    )
    def test_fourier_roundtrip_all_parameters(self, cls_name):
        import pymc_marketing.mmm.fourier as fourier_mod

        cls = getattr(fourier_mod, cls_name)
        original = cls(
            n_order=5,
            prefix="custom_fourier",
            prior=Prior("Laplace", mu=0.5, b=2.0),
        )
        data = type_registry.serialize(original)
        restored = type_registry.deserialize(data)

        assert type(restored) is cls
        assert restored.n_order == 5
        assert restored.prefix == "custom_fourier"
        assert restored.days_in_period == cls(n_order=1).days_in_period
        assert restored == original


@pytest.mark.parametrize(
    "type_key",
    [
        "pymc_marketing.mmm.fourier.YearlyFourier",
        "pymc_marketing.mmm.fourier.MonthlyFourier",
        "pymc_marketing.mmm.fourier.WeeklyFourier",
    ],
    ids=lambda s: s.rsplit(".", 1)[-1],
)
def test_fourier_type_registered(type_key):
    assert type_key in type_registry._registry, f"{type_key} not registered"


def _make_component_data(
    *, n_draws: int = 10, has_hierarchy: bool = False, seed: int = 42
) -> tuple[YearlyFourier, xr.Dataset, xr.DataArray]:
    """Create a YearlyFourier with prior and component data for plot tests."""
    rng = np.random.default_rng(seed)
    prior = Prior("Normal", dims=("fourier",))
    yearly = YearlyFourier(n_order=2, prior=prior)

    coords: dict = {}
    if has_hierarchy:
        prior = Prior("Normal", dims=("fourier", "hierarchy"))
        yearly = YearlyFourier(n_order=2, prior=prior)
        coords["hierarchy"] = ["A", "B"]

    prior_samples = yearly.sample_prior(samples=n_draws, coords=coords, random_seed=rng)
    components = yearly.sample_curve(prior_samples, sum=False)
    return yearly, prior_samples, components


@pytest.fixture
def auto_close_figures():
    """Fixture that closes all matplotlib figures after each test."""
    yield
    plt.close("all")


class TestPlotDecomposition:
    def test_invalid_curve_missing_prefix(self, auto_close_figures) -> None:
        yearly = YearlyFourier(n_order=2)
        mock = xr.DataArray(np.ones((10,)), dims=["day"], coords={"day": np.arange(10)})
        with pytest.raises(ValueError, match="must have a 'fourier' dimension"):
            yearly.plot_decomposition(mock)

    def test_legend(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data()
        _, axes = yearly.plot_decomposition(components)

        leg = axes[0].get_legend()
        assert leg is not None
        labels = [t.get_text() for t in leg.texts]
        assert labels == ["sin_1", "sin_2", "cos_1", "cos_2"]

    def test_no_legend(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data()
        _, axes = yearly.plot_decomposition(components, legend=False)

        leg = axes[0].get_legend()
        assert leg is None

    def test_figure_and_axes_types(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data()
        fig, axes = yearly.plot_decomposition(components)

        assert isinstance(fig, plt.Figure)
        assert axes.size >= 1

    def test_hierarchy_faceting(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data(has_hierarchy=True)

        _, axes = yearly.plot_decomposition(components)

        assert axes.size == 2, "Should create 2 subplots for hierarchy A, B"
        for ax in axes.flat:
            leg = ax.get_legend()
            assert leg is not None
            labels = [t.get_text() for t in leg.texts]
            assert labels == ["sin_1", "sin_2", "cos_1", "cos_2"]

    def test_same_axes(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data(has_hierarchy=True)

        _, axes = yearly.plot_decomposition(components, same_axes=True)

        assert axes.size == 1

    def test_custom_colors(self, auto_close_figures) -> None:
        yearly, _, components = _make_component_data()
        colors = ["red", "green", "blue", "yellow"]

        _, axes = yearly.plot_decomposition(components, colors=colors)

        leg = axes[0].get_legend()
        assert leg is not None
        labels = [t.get_text() for t in leg.texts]
        assert labels == ["sin_1", "sin_2", "cos_1", "cos_2"]


class TestWindowedYearlyFourier:
    def test_windowed_wrap_and_non_wrap_windows_are_valid(self):
        wrap = WindowedYearlyFourier(n_order=2, start_date="11-01", end_date="02-28")
        assert wrap.days_in_period == 365.25
        assert wrap.window_sigma == 3.0
        assert wrap.window_width_days == pytest.approx(119.25)

        short = WindowedYearlyFourier(n_order=2, start_date="06-01", end_date="06-28")
        assert short.window_width_days == pytest.approx(27.0)

    def test_windowed_missing_dates_error_includes_example(self):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(n_order=2)
        message = str(exc_info.value)
        assert 'start_date="11-01"' in message
        assert 'end_date="02-28"' in message

    @pytest.mark.parametrize("field", ["start_date", "end_date"])
    def test_windowed_rejects_feb29(self, field):
        kwargs = {"start_date": "11-01", "end_date": "02-28", field: "02-29"}
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(n_order=2, **kwargs)
        message = str(exc_info.value)
        assert 'expected "MM-DD" like "11-01", got "02-29"' in message
        assert '"02-28"' in message
        assert '"03-01"' in message

    def test_windowed_rejects_equal_start_and_end(self):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(n_order=2, start_date="06-01", end_date="06-01")
        message = str(exc_info.value)
        assert "must differ" in message
        assert 'start_date="11-01"' in message
        assert 'end_date="02-28"' in message
        assert "YearlyFourier" in message

    @pytest.mark.parametrize(
        "bad_date",
        [
            "02-30",
            "04-31",
            "13-01",
            "00-10",
            "1-01",
            "2024-01-01",
            "01/01",
            "",
            " 01-01",
            101,
            None,
        ],
    )
    def test_windowed_rejects_bad_month_day(self, bad_date):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(n_order=2, start_date=bad_date, end_date="02-28")
        message = str(exc_info.value)
        # Every rejection shows a valid example and the offending value
        assert 'like "11-01"' in message
        assert f"got {bad_date!r}" in message

    @pytest.mark.parametrize(
        "bad_sigma", [0.0, -1.0, float("nan"), float("inf"), True, "7"]
    )
    def test_windowed_rejects_bad_window_sigma(self, bad_sigma):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(
                n_order=2,
                start_date="11-01",
                end_date="02-28",
                window_sigma=bad_sigma,
            )
        message = str(exc_info.value)
        assert "window_sigma=3.0" in message
        assert f"got {bad_sigma!r}" in message

    def test_windowed_rejects_sigma_over_half_width(self):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(
                n_order=2,
                start_date="06-01",
                end_date="06-28",
                window_sigma=20.0,
            )
        message = str(exc_info.value)
        assert "must be <= 13.50 days" in message
        assert "try window_sigma=3.0" in message
        assert "got 20 days" in message

    def test_windowed_warns_sigma_over_quarter_width(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            WindowedYearlyFourier(
                n_order=2,
                start_date="06-01",
                end_date="06-28",
                window_sigma=10.0,
            )
        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        message = str(caught[0].message)
        assert "exceeds a quarter" in message
        assert "try window_sigma=3.0" in message

    def test_windowed_no_warning_for_default_sigma(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            WindowedYearlyFourier(n_order=2, start_date="06-01", end_date="06-28")

    def test_windowed_rejects_non_yearly_days_in_period(self):
        with pytest.raises(ValidationError) as exc_info:
            WindowedYearlyFourier(
                n_order=2,
                start_date="11-01",
                end_date="02-28",
                days_in_period=30.4375,
            )
        assert "days_in_period=365.25" in str(exc_info.value)

    def test_windowed_mask_and_phase_geometry(self):
        fourier = WindowedYearlyFourier(
            n_order=3,
            start_date="11-01",
            end_date="02-28",
            window_sigma=2.0,
        )
        # 1-based dayofyear: start, end, window centre, mid-June, 10d before start
        days = DataArray([305.0, 59.0, 364.625, 166.0, 295.0], dims=("date",))
        phase, mask = fourier._local_phase_and_mask(days)
        phase, mask = phase.eval(), mask.eval()

        assert phase[0] == pytest.approx(0.0)
        assert phase[1] == pytest.approx(1.0)
        assert phase[2] == pytest.approx(0.5)
        assert mask[0] == pytest.approx(0.5)
        assert mask[1] == pytest.approx(0.5)
        assert mask[2] > 0.99
        # Far outside the window (mid-June) the mask is near zero
        assert mask[3] < 1e-6
        # 10 days before the start, sigma=2 gives expit(-5) ~ 0.007
        assert mask[4] < 0.01

    def test_windowed_mask_continuous_across_start_seam(self):
        fourier = WindowedYearlyFourier(
            n_order=3,
            start_date="11-01",
            end_date="02-28",
            window_sigma=2.0,
        )
        # Half a day either side of the start date (dayofperiod 305)
        days = DataArray([304.5, 305.5], dims=("date",))
        phase, mask = fourier._local_phase_and_mask(days)
        phase, mask = phase.eval(), mask.eval()

        # Signed phase varies continuously: no jump from ~1 back to 0
        assert phase[1] - phase[0] == pytest.approx(1 / fourier.window_width_days)
        assert abs(mask[1] - mask[0]) < 0.2

    def test_windowed_year_boundary_continuity(self):
        fourier = WindowedYearlyFourier(n_order=3, start_date="11-01", end_date="02-28")
        # Dec 31 (dayofyear 365) and Jan 1 (dayofyear 1) of a non-leap year.
        # Derivation of the bound: on the 365.25-day cycle Dec 31 -> Jan 1
        # spans 365.25 - 364 = 1.25 days, so the local phase advances by
        # 1.25 / W. Each mode sin/cos(2*pi*k*phase) has |derivative| <= 2*pi*k
        # in phase, and both dates sit >= 58 days inside the window, so the
        # mask tail 1 - mask <= expit(-58/3) ~ 4e-9 changes modes negligibly.
        width = fourier.window_width_days
        days = DataArray([365.0, 1.0], dims=("date",))
        phase, mask = fourier._local_phase_and_mask(days)
        phase, mask = phase.eval(), mask.eval()

        assert phase[1] - phase[0] == pytest.approx(1.25 / width)
        assert mask.min() > 1 - 1e-8

        modes = generate_fourier_modes(
            DataArray(phase, dims=("date",)), n_order=3
        ).eval()
        masked = modes * mask[:, None]
        tail = 1 / (1 + math.exp(58 / 3))
        for diff, k in zip(
            np.abs(masked[1] - masked[0]), [1, 2, 3, 1, 2, 3], strict=True
        ):
            assert diff <= 2 * math.pi * k * 1.25 / width + tail

    def test_windowed_fixed_coefficients_inside_vs_outside(self):
        fourier = WindowedYearlyFourier(n_order=3, start_date="11-01", end_date="02-28")
        # Fixed coefficients, no sampling: masked basis evaluated directly.
        beta = np.array([0.8, -0.3, 0.15, 0.4, 0.25, -0.1])
        dates = pd.date_range("2023-01-01", periods=365, freq="D")
        dayofyear = DataArray(dates.dayofyear.to_numpy(dtype=float), dims=("date",))
        phase, mask = fourier._local_phase_and_mask(dayofyear)
        phase, mask = phase.eval(), mask.eval()
        modes = generate_fourier_modes(
            DataArray(phase, dims=("date",)), n_order=3
        ).eval()
        effect = (modes * mask[:, None]) @ beta

        month_day = dates.strftime("%m-%d").to_numpy()
        inside = (month_day >= "11-01") | (month_day <= "02-28")
        # >= 10 days from both edges (Mar 10 is 10d after Feb 28,
        # Oct 22 is 10d before Nov 1)
        far_outside = (month_day >= "03-10") & (month_day <= "10-22")

        mean_inside = np.abs(effect[inside]).mean()
        mean_outside = np.abs(effect[far_outside]).mean()
        # Sampled with sigma=3: inside 0.589, far outside 4.7e-4 (ratio 8e-4)
        assert mean_inside > 0.5
        assert mean_outside < 2e-3 * mean_inside

        summer = np.isin(dates.month.to_numpy(), [6, 7, 8])
        assert np.abs(effect[summer]).mean() < 1e-9 * mean_inside

    def test_windowed_daily_gram_condition_number(self):
        # Deterministic (no sampling): on a daily grid the masked basis
        # stays near-orthogonal for any window width. Sampled values are
        # 1.30 for the wrap window and 1.56 for the short window (sigma=3);
        # assert both stay below 2.0.
        for start_date, end_date in [("11-01", "02-28"), ("06-01", "06-28")]:
            fourier = WindowedYearlyFourier(
                n_order=3, start_date=start_date, end_date=end_date
            )
            days = DataArray(np.arange(1, 366, dtype=float), dims=("date",))
            phase, mask = fourier._local_phase_and_mask(days)
            modes = generate_fourier_modes(
                DataArray(np.asarray(phase.eval(), dtype=float), dims=("date",)),
                n_order=3,
            ).eval()
            basis = modes * np.asarray(mask.eval(), dtype=float)[:, None]
            gram = basis.T @ basis
            assert np.linalg.cond(gram) < 2.0

    def test_windowed_edge_fade_below_one_percent(self):
        fourier = WindowedYearlyFourier(n_order=3, start_date="11-01", end_date="02-28")
        # mask = expit(sd / sigma) with sigma=3 (default): it equals 1% at
        # sd = -3 * ln(99) ~ -13.8 days, and 3.4% at exactly -10 days.
        # Day-of-period (non-leap) -> days outside the nearest edge:
        # Oct 18 / Mar 14 are 14d out, Oct 12 / Mar 20 are 20d out,
        # Oct 22 / Mar 10 are 10d out.
        days = DataArray([291.0, 73.0, 285.0, 79.0, 295.0, 69.0], dims=("date",))
        _, mask = fourier._local_phase_and_mask(days)
        mask = np.asarray(mask.eval(), dtype=float).ravel()

        for value, distance in zip(mask, [14, 14, 20, 20, 10, 10], strict=True):
            expected = 1 / (1 + math.exp(distance / 3))
            assert value == pytest.approx(expected)
        assert mask[:4].max() < 0.01
        assert mask[4:].min() > 0.01  # 10 days out is still 3.4%, above 1%

    def test_windowed_default_start_date_is_window_start(self):
        fourier = WindowedYearlyFourier(n_order=2, start_date="11-01", end_date="02-28")
        expected = datetime.datetime(year=datetime.datetime.now().year, month=11, day=1)
        assert fourier.get_default_start_date() == expected

    def test_windowed_sample_prior_and_curve_shapes(self):
        fourier = WindowedYearlyFourier(n_order=2, start_date="11-01", end_date="02-28")
        prior = fourier.sample_prior(samples=10)
        assert prior.sizes == {"chain": 1, "draw": 10, "fourier": 4}

        curve = fourier.sample_curve(prior)
        assert curve.sizes == {"chain": 1, "draw": 10, "day": 367}

        curve_dates = fourier.sample_curve(prior, use_dates=True)
        assert curve_dates.sizes == {"chain": 1, "draw": 10, "date": 367}
        first_date = pd.Timestamp(curve_dates.date.values[0])
        assert (first_date.month, first_date.day) == (11, 1)

        components = fourier.sample_curve(prior, sum=False)
        assert components.sizes["fourier"] == 4

    def test_windowed_curve_near_zero_outside_window(self, mock_parameters):
        fourier = WindowedYearlyFourier(n_order=2, start_date="11-01", end_date="02-28")
        curve = fourier.sample_curve(
            mock_parameters, use_dates=True, start_date="2023-01-01"
        )
        values = curve.mean(dim=("chain", "draw")).values
        months = pd.DatetimeIndex(curve.date.values).month.to_numpy()

        inside = np.abs(values[np.isin(months, [11, 12, 1, 2])]).max()
        outside = np.abs(values[np.isin(months, [6, 7, 8])]).max()
        assert inside > 0.5
        assert outside < 1e-3 * inside

    def test_windowed_plot_curve_and_decomposition(self, auto_close_figures):
        rng = np.random.default_rng(42)
        fourier = WindowedYearlyFourier(n_order=2, start_date="11-01", end_date="02-28")
        prior = fourier.sample_prior(samples=10, random_seed=rng)
        curve = fourier.sample_curve(prior, use_dates=True)
        fig, _ = fourier.plot_curve(curve)
        assert isinstance(fig, plt.Figure)

        components = fourier.sample_curve(prior, sum=False)
        fig, _ = fourier.plot_decomposition(components)
        assert isinstance(fig, plt.Figure)

    def test_windowed_serialization_roundtrip(self):
        original = WindowedYearlyFourier(
            n_order=3,
            start_date="11-01",
            end_date="02-28",
            window_sigma=5.0,
            prefix="custom_fourier",
            prior=Prior("Laplace", mu=0.5, b=2.0),
        )
        data = type_registry.serialize(original)
        restored = type_registry.deserialize(data)

        assert type(restored) is WindowedYearlyFourier
        assert restored.start_date == "11-01"
        assert restored.end_date == "02-28"
        assert restored.window_sigma == pytest.approx(5.0)
        assert restored == original
        assert WindowedYearlyFourier.from_dict(original.to_dict()) == original
        assert (
            "pymc_marketing.mmm.fourier.WindowedYearlyFourier"
            in type_registry._registry
        )
