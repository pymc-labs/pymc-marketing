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
"""Fourier seasonality transformations.

This modules provides Fourier seasonality transformations for use in
Marketing Mix Models. The Fourier seasonality is a set of sine and cosine
functions that can be used to model periodic patterns in the data.

There are three types of Fourier seasonality transformations available:

- Yearly Fourier: A yearly seasonality with a period of 365.25 days
- Monthly Fourier: A monthly seasonality with a period of 365.25 / 12 days
- Weekly Fourier: A weekly seasonality with a period of 7 days

.. plot::
    :context: close-figs

    import matplotlib.pyplot as plt
    import numpy as np
    import arviz as az
    from pymc_marketing.mmm import YearlyFourier
    from pymc_extras.prior import Prior

    seed = sum(map(ord, "Yearly"))
    rng = np.random.default_rng(seed)

    prior = Prior(
        "Normal",
        mu=[0.5, 0, -1, 0],
        sigma=Prior("Gamma", mu=0.10, sigma=0.1, dims="fourier"),
        dims=("hierarchy", "fourier"),
    )
    yearly = YearlyFourier(n_order=2, prior=prior)
    coords = {"hierarchy": ["A", "B"]}
    prior = yearly.sample_prior(coords=coords, random_seed=rng)
    curve = yearly.sample_curve(prior)
    fig, _ = yearly.plot_curve(curve, subplot_kwargs={"ncols": 1})
    fig.suptitle("Yearly Fourier Seasonality")
    plt.show()

This is the same curve from the figure above, but now decomposed into
its individual sine and cosine components by passing ``sum=False`` to
:meth:`~FourierBase.sample_curve`:

.. plot::
    :context: close-figs

    # Reuse yearly and prior from the previous example
    components = yearly.sample_curve(prior, sum=False)

    fig, _ = yearly.plot_decomposition(components)
    fig.suptitle(
        "Yearly Fourier seasonality decomposed into basis functions"
    )
    plt.show()

Examples
--------
Use yearly fourier seasonality for custom Marketing Mix Model.

.. code-block:: python

    import pandas as pd
    import pymc as pm

    from pymc_marketing.mmm import YearlyFourier

    yearly = YearlyFourier(n_order=3)

    dates = pd.date_range("2023-01-01", periods=52, freq="W-MON")

    dayofyear = dates.dayofyear.to_numpy()

    with pm.Model() as model:
        fourier_trend = yearly.apply(dayofyear)

Plot the prior fourier seasonality trend.

.. plot::
    :context: close-figs

    import matplotlib.pyplot as plt

    from pymc_marketing.mmm import YearlyFourier

    yearly = YearlyFourier(n_order=3)
    prior = yearly.sample_prior()
    curve = yearly.sample_curve(prior)
    yearly.plot_curve(curve)
    plt.show()

Change the prior distribution of the fourier seasonality.

.. code-block:: python

    from pymc_marketing.mmm import YearlyFourier
    from pymc_extras.prior import Prior

    prior = Prior("Normal", mu=0, sigma=0.10)
    yearly = YearlyFourier(n_order=6, prior=prior)

Even make it hierarchical...

.. code-block:: python

    from pymc_marketing.mmm import YearlyFourier
    from pymc_extras.prior import Prior

    # "fourier" is the default prefix!
    prior = Prior(
        "Laplace",
        mu=Prior("Normal", dims="fourier"),
        b=Prior("HalfNormal", sigma=0.1, dims="fourier"),
        dims=("fourier", "hierarchy"),
    )
    yearly = YearlyFourier(n_order=3, prior=prior)

All the plotting will still work! Just pass any coords.

.. plot::
    :context: close-figs

    import matplotlib.pyplot as plt

    from pymc_marketing.mmm import YearlyFourier
    from pymc_extras.prior import Prior

    # "fourier" is the default prefix!
    prior = Prior(
        "Laplace",
        mu=Prior("Normal", dims="fourier"),
        b=Prior("HalfNormal", sigma=0.1, dims="fourier"),
        dims=("fourier", "hierarchy"),
    )
    yearly = YearlyFourier(n_order=3, prior=prior)

    coords = {"hierarchy": ["A", "B", "C"]}
    prior = yearly.sample_prior(coords=coords)
    curve = yearly.sample_curve(prior)
    yearly.plot_curve(curve)
    plt.show()

Out of sample predictions with fourier seasonality by changing the day of year
used in the model.

.. code-block:: python

    import pandas as pd
    import pymc as pm

    from pymc_marketing.mmm import YearlyFourier

    periods = 52 * 3
    dates = pd.date_range("2022-01-01", periods=periods, freq="W-MON")

    training_dates = dates[: 52 * 2]
    testing_dates = dates[52 * 2 :]

    yearly = YearlyFourier(n_order=3)

    coords = {
        "date": training_dates,
    }
    with pm.Model(coords=coords) as model:
        dayofyear = pm.Data(
            "dayofyear",
            training_dates.dayofyear.to_numpy(),
            dims="date",
        )

        trend = pm.Deterministic(
            "trend",
            yearly.apply(dayofyear),
            dims="date",
        )

        idata = pm.sample_prior_predictive().prior

    with model:
        pm.set_data(
            {"dayofyear": testing_dates.dayofyear.to_numpy()},
            coords={"date": testing_dates},
        )

        out_of_sample = pm.sample_posterior_predictive(
            idata,
            var_names=["trend"],
        ).posterior_predictive["trend"]


Use yearly and monthly fourier seasonality together.

By default, the prefix of the fourier seasonality is set to "fourier". However,
the prefix can be changed upon initialization in order to avoid variable name
conflicts.

.. code-block:: python

    import pandas as pd
    import pymc as pm

    from pymc_marketing.mmm import (
        MonthlyFourier,
        YearlyFourier,
    )

    yearly = YearlyFourier(n_order=6, prefix="yearly")
    monthly = MonthlyFourier(n_order=3, prefix="monthly")

    dates = pd.date_range("2023-01-01", periods=52, freq="W-MON")
    dayofyear = dates.dayofyear.to_numpy()

    coords = {
        "date": dates,
    }

    with pm.Model(coords=coords) as model:
        yearly_trend = yearly.apply(dayofyear)
        monthly_trend = monthly.apply(dayofyear)

        trend = pm.Deterministic(
            "trend",
            yearly_trend + monthly_trend,
            dims="date",
        )

    with model:
        prior_samples = pm.sample_prior_predictive().prior

"""

import datetime
import math
import re
import warnings
from abc import abstractmethod
from collections.abc import Iterable, Mapping
from typing import Annotated, Any, Self

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytensor.xtensor as ptx
import xarray as xr
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)
from pymc_extras.deserialize import deserialize
from pymc_extras.prior import Prior, VariableFactory
from pymc_extras.prior import sample_prior as sample_prior_variable
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.constants import DAYS_IN_MONTH, DAYS_IN_WEEK, DAYS_IN_YEAR
from pymc_marketing.mmm.dims import XTensorLike
from pymc_marketing.names import Key
from pymc_marketing.names.mmm import Dim
from pymc_marketing.plot import (
    SelToString,
    plot_curve,
    plot_hdi,
    plot_samples,
)
from pymc_marketing.serialization import serialization

X_NAME: str = "day"
NON_GRID_NAMES: frozenset[str] = frozenset({X_NAME})


def generate_fourier_modes(
    periods: XTensorLike,
    n_order: int,
    fourier_dim: str = "fourier_mode",
) -> XTensorVariable:
    """Create fourier modes for a given period.

    Parameters
    ----------
    periods : XTensorLike
        Periods to generate fourier modes for.
    n_order : int
        Number of fourier modes to generate.

    Returns
    -------
    XTensorVariable
        Fourier modes.

    """
    periods = as_xtensor(periods)
    multiples = as_xtensor(pt.arange(1, n_order + 1), dims=(fourier_dim,))

    x = 2 * np.pi * periods
    values = x * multiples

    return ptx.concat(
        [
            ptx.math.sin(values),
            ptx.math.cos(values),
        ],
        dim=fourier_dim,
    )


def _parse_month_day(month_day: str) -> tuple[int, int]:
    """Parse a ``"MM-DD"`` string into a ``(month, day)`` pair."""
    month, day = month_day.split("-")
    return int(month), int(day)


def _month_day_to_dayofyear0(month_day: str) -> float:
    """Map a ``"MM-DD"`` string to its 0-based day-of-year in a non-leap year."""
    month, day = _parse_month_day(month_day)
    reference = datetime.date(2001, 1, 1)
    return float((datetime.date(2001, month, day) - reference).days)


def _check_month_day(month_day: str) -> str:
    """Validate a ``"MM-DD"`` recurring month-day against a non-leap year."""
    if month_day == "02-29":
        raise ValueError(
            'expected "MM-DD" like "11-01", got "02-29": February 29 does '
            'not occur every year; use "02-28" or "03-01" instead'
        )
    month, day = _parse_month_day(month_day)
    try:
        datetime.date(2001, month, day)
    except ValueError:
        raise ValueError(
            f'expected a valid month-day like "11-01", got {month_day!r}'
        ) from None
    return month_day


class FourierBase(BaseModel):
    """Base class for Fourier seasonality transformations.

    Parameters
    ----------
    n_order : int
        Number of fourier modes to use.
    days_in_period : float
        Number of days in a period.
    prefix : str, optional
        Alternative prefix for the fourier seasonality, by default None or
        "fourier"
    prior : Prior | VariableFactory, optional
        Prior distribution or VariableFactory for the fourier seasonality beta parameters, by
        default `Prior("Laplace", mu=0, b=1)`
    variable_name : str, optional
        Name of the variable that multiplies the fourier modes. By default None,
        in which case it is set to the `{prefix}_beta`.

    """

    n_order: int = Field(..., gt=0)
    days_in_period: float = Field(..., gt=0)
    prefix: str = Field("fourier")
    prior: InstanceOf[Prior] | InstanceOf[VariableFactory] = Field(
        Prior("Laplace", mu=0, b=1)
    )
    variable_name: str | None = Field(None)
    model_config = ConfigDict(extra="forbid")

    def model_post_init(self, __context: Any) -> None:
        """Model post initialization for a Pydantic model."""
        if self.variable_name is None:
            self.variable_name = f"{self.prefix}_beta"

        if not self.prior.dims and isinstance(self.prior, Prior):
            self.prior = self.prior.deepcopy()
            self.prior.dims = self.prefix
        elif not self.prior.dims:
            self.prior.dims = self.prefix

    @model_validator(mode="after")
    def _check_variable_name(self) -> Self:
        if self.variable_name == self.prefix:
            raise ValueError("Variable name cannot be the same as the prefix")
        return self

    @model_validator(mode="after")
    def _check_prior_has_right_dimensions(self) -> Self:
        if self.prefix not in self.prior.dims:
            raise ValueError(f"Prior distribution must have dimension {self.prefix}")
        return self

    @field_serializer("prior", when_used="json")
    def serialize_prior(prior: Any) -> dict[str, Any]:
        """Serialize the prior distribution.

        Parameters
        ----------
        prior : VariableFactory | Prior
            The prior distribution to serialize.

        Returns
        -------
        dict[str, Any]
            The serialized prior distribution.

        """
        return prior.to_dict()

    @property
    def nodes(self) -> list[str]:
        """Fourier node names for model coordinates."""
        return [
            f"{func}_{i}" for func in ["sin", "cos"] for i in range(1, self.n_order + 1)
        ]

    def get_default_start_date(
        self,
        start_date: str | datetime.datetime | None = None,
    ) -> str | datetime.datetime:
        """Get the start date for the Fourier curve.

        If `start_date` is provided, validate its type.
        Otherwise, provide the default start date based on the subclass implementation.

        Parameters
        ----------
        start_date : str or datetime.datetime, optional
            Provided start date. Can be a string or a datetime object.

        Returns
        -------
        str or datetime.datetime
            The validated start date.

        Raises
        ------
        TypeError
            If `start_date` is neither a string nor a datetime object.
        """
        if start_date is None:
            return self._get_default_start_date()
        elif isinstance(start_date, str) | isinstance(start_date, datetime.datetime):
            return start_date
        else:
            raise TypeError(
                "start_date must be a datetime.datetime object, a string, or None"
            )

    @abstractmethod
    def _get_default_start_date(self) -> datetime.datetime:
        """Provide the default start date. Must be implemented by subclasses.

        Returns
        -------
        datetime.datetime
            The default start date.
        """
        pass  # pragma: no cover

    @abstractmethod
    def _get_days_in_period(self, dates: pd.DatetimeIndex) -> pd.Index:
        """Return the relevant day within the characteristic periodicity.

        Returns
        -------
        int or float
            The relevant period within the characteristic periodicity
        """
        pass

    def apply(
        self,
        dayofperiod: XTensorLike,
        sum: bool = True,
    ) -> XTensorVariable:
        """Apply fourier seasonality to day of year.

        Must be used within a PyMC model context.

        Parameters
        ----------
        dayofperiod : XTensorLike
            Day of year or weekday
        sum : bool, default True
            Whether to sum the fourier contributions.

        Returns
        -------
        XTensorVariable
            Fourier seasonality

        Examples
        --------
        Save the per-component result before summing through the prefix
        dimension by passing ``sum=False`` and registering a Deterministic
        on the un-summed tensor.

        .. code-block:: python

            import pandas as pd

            import pymc as pm
            import pymc.dims as pmd

            from pymc_marketing.mmm import YearlyFourier

            fourier = YearlyFourier(n_order=3)

            dates = pd.date_range("2023-01-01", periods=52, freq="W-MON")

            coords = {"date": dates}
            with pm.Model(coords=coords) as model:
                dayofyear = pmd.Data(
                    "dayofyear", dates.dayofyear.to_numpy(), dims=("date",)
                )
                components = fourier.apply(dayofyear, sum=False)
                pmd.Deterministic(
                    "fourier_trend", components, dims=("date", fourier.prefix)
                )

        """
        periods = dayofperiod / self.days_in_period

        model = pm.modelcontext(None)
        model.add_coord(self.prefix, self.nodes)

        beta = self.prior.create_variable(self.variable_name, xdist=True)

        fourier_modes = generate_fourier_modes(
            periods=periods, n_order=self.n_order, fourier_dim=self.prefix
        )

        result = fourier_modes * beta
        if sum:
            return result.sum(dim=self.prefix)
        else:
            return result

    def sample_prior(self, coords: dict | None = None, **kwargs) -> xr.Dataset:
        """Sample the prior distributions.

        Parameters
        ----------
        coords : dict, optional
            Coordinates for the prior distribution, by default None
        kwargs
            Additional keywords for sample_prior_predictive

        Returns
        -------
        xr.Dataset
            Prior distribution.

        """
        coords = coords or {}
        coords[self.prefix] = self.nodes
        if "samples" in kwargs:
            kwargs["draws"] = kwargs.pop("samples")
        kwargs.setdefault("xdist", True)
        return sample_prior_variable(
            self.prior, coords=coords, name=self.variable_name, **kwargs
        )

    def sample_curve(
        self,
        parameters: xr.DataTree | xr.Dataset,
        use_dates: bool = False,
        start_date: str | datetime.datetime | None = None,
        sum: bool = True,
    ) -> xr.DataArray:
        """Create full period of the Fourier seasonality.

        Parameters
        ----------
        parameters : xr.DataTree | xr.Dataset
            Inference data or dataset containing the Fourier parameters.
            Can be posterior or prior.
        use_dates : bool, optional
            If True, use datetime coordinates for the x-axis. Defaults to False.
        start_date : datetime.datetime, optional
            Starting date for the Fourier curve. If not provided and use_dates is True,
            it will be derived from the current year or month. Defaults to None.
        sum : bool, default True
            Whether to sum the Fourier components. If ``False``, returns
            individual components along the ``{prefix}`` dimension
            (e.g. ``"fourier"``).

        Returns
        -------
        xr.DataArray
            Full period of the Fourier seasonality.

        """
        full_period = np.arange(self.days_in_period + 1)

        coords: dict[str, npt.NDArray[Any]] = {}
        date_dim: str
        if use_dates:
            date_dim = Dim.DATE
            start_date = self.get_default_start_date(start_date=start_date)
            date_range = pd.date_range(
                start=start_date,
                periods=int(np.ceil(self.days_in_period) + 1),
                freq="D",
            )
            coords[date_dim] = date_range.to_numpy()
            dayofperiod = self._get_days_in_period(date_range).to_numpy()

        else:
            date_dim = "day"
            coords[date_dim] = full_period
            dayofperiod = full_period

        for key, values in parameters[self.variable_name].coords.items():
            if key in {"chain", "draw", self.prefix}:
                continue
            coords[key] = values.to_numpy()

        with pm.Model(coords=coords):
            name = f"{self.prefix}_trend"
            pmd.Deterministic(
                name,
                self.apply(as_xtensor(dayofperiod, dims=(date_dim,)), sum=sum),
            )

            return pm.sample_posterior_predictive(
                parameters,
                var_names=[name],
            ).posterior_predictive[name]

    def plot_curve(
        self,
        curve: xr.DataArray,
        n_samples: int = 10,
        hdi_probs: float | list[float] | None = None,
        random_seed: np.random.Generator | None = None,
        subplot_kwargs: dict | None = None,
        sample_kwargs: dict | None = None,
        hdi_kwargs: dict | None = None,
        axes: npt.NDArray[plt.Axes] | None = None,
        same_axes: bool = False,
        colors: Iterable[str] | None = None,
        legend: bool | None = None,
        sel_to_string: SelToString | None = None,
    ) -> tuple[plt.Figure, npt.NDArray[plt.Axes]]:
        """Plot the seasonality for one full period.

        Parameters
        ----------
        curve : xr.DataArray
            Sampled full period of the fourier seasonality.
        n_samples : int, optional
            Number of samples
        hdi_probs : float | list[float], optional
            HDI probabilities. Defaults to None which uses arviz default for
            stats.ci_prob which is 94%
        random_seed : int | random number generator, optional
            Random number generator. Defaults to None
        subplot_kwargs : dict, optional
            Keyword arguments for the subplot, by default None
        sample_kwargs : dict, optional
            Keyword arguments for the plot_full_period_samples method, by default None
        hdi_kwargs : dict, optional
            Keyword arguments for the plot_full_period_hdi method, by default None
        axes : npt.NDArray[plt.Axes], optional
            Matplotlib axes, by default None
        same_axes : bool, optional
            Use the same axes for all plots, by default False
        colors : Iterable[str], optional
            Colors for the different plots, by default None
        legend : bool, optional
            Show the legend, by default None
        sel_to_string : SelToString, optional
            Function to convert the selection to a string, by default None

        Returns
        -------
        tuple[plt.Figure, npt.NDArray[plt.Axes]]
            Matplotlib figure and axes.

        """
        if Dim.DATE in curve.coords:
            x_coord_name = Dim.DATE
        elif "day" in curve.coords:
            x_coord_name = "day"
        else:
            raise ValueError("Curve must have either 'day' or 'date' as a coordinate")

        return plot_curve(
            curve,
            non_grid_names={x_coord_name},
            n_samples=n_samples,
            hdi_probs=hdi_probs,
            random_seed=random_seed,
            subplot_kwargs=subplot_kwargs,
            sample_kwargs=sample_kwargs,
            hdi_kwargs=hdi_kwargs,
            axes=axes,
            same_axes=same_axes,
            colors=colors,
            legend=legend,
            sel_to_string=sel_to_string,
        )

    def plot_decomposition(
        self,
        curve: xr.DataArray,
        n_samples: int = 10,
        hdi_probs: float | list[float] | None = None,
        random_seed: np.random.Generator | None = None,
        subplot_kwargs: dict | None = None,
        sample_kwargs: dict | None = None,
        hdi_kwargs: dict | None = None,
        axes: npt.NDArray[plt.Axes] | None = None,
        same_axes: bool = False,
        colors: Iterable[str] | None = None,
        legend: bool | None = None,
        sel_to_string: SelToString | None = None,
    ) -> tuple[plt.Figure, npt.NDArray[plt.Axes]]:
        """Plot the decomposition of the Fourier seasonality into individual components.

        Parameters
        ----------
        curve : xr.DataArray
            Sampled curve with individual components. Must have the
            ``{prefix}`` dimension (e.g. ``"fourier"``), as returned by
            :meth:`sample_curve` with ``sum=False``.
        n_samples : int, optional
            Number of sample curves to show per component.
        hdi_probs : float or list of float, optional
            HDI probability levels for the component bands.
        random_seed : np.random.Generator, optional
            Random seed for sample selection.
        subplot_kwargs : dict, optional
            Keyword arguments for the subplot layout.
        sample_kwargs : dict, optional
            Keyword arguments for sample line plotting.
        hdi_kwargs : dict, optional
            Keyword arguments for HDI band plotting.
        axes : npt.NDArray[plt.Axes], optional
            Pre-existing axes to plot on.
        same_axes : bool, optional
            Plot all component groups on the same axes. Default False.
        colors : Iterable[str], optional
            Colors for the component curves.
        legend : bool, optional
            Show legend. Default True.
        sel_to_string : SelToString, optional
            Function to convert selection dict to title string.

        Returns
        -------
        tuple[plt.Figure, npt.NDArray[plt.Axes]]
            Matplotlib figure and axes.

        """
        if Dim.DATE in curve.coords:
            x_coord_name = Dim.DATE
        elif "day" in curve.coords:
            x_coord_name = "day"
        else:
            raise ValueError("Curve must have either 'day' or 'date' as a coordinate")

        if self.prefix not in curve.dims:
            raise ValueError(
                f"Curve must have a '{self.prefix}' dimension. "
                "Use sample_curve(..., sum=False) to get individual components."
            )

        if legend is None:
            legend = True

        return plot_curve(
            curve,
            non_grid_names={x_coord_name},
            color_dim=self.prefix,
            same_axes=same_axes,
            axes=axes,
            n_samples=n_samples,
            hdi_probs=hdi_probs,
            random_seed=random_seed,
            subplot_kwargs=subplot_kwargs,
            sample_kwargs=sample_kwargs,
            hdi_kwargs=hdi_kwargs,
            colors=colors,
            legend=legend,
            sel_to_string=sel_to_string,
        )

    def plot_curve_hdi(
        self,
        curve: xr.DataArray,
        hdi_kwargs: dict | None = None,
        subplot_kwargs: dict[str, Any] | None = None,
        plot_kwargs: dict[str, Any] | None = None,
        axes: npt.NDArray[plt.Axes] | None = None,
    ) -> tuple[plt.Figure, npt.NDArray[plt.Axes]]:
        """Plot full period of the fourier seasonality.

        Parameters
        ----------
        curve : xr.DataArray
            The curve to plot.
        hdi_kwargs : dict, optional
            Keyword arguments for the az.hdi function. Defaults to None.
        plot_kwargs : dict, optional
            Keyword arguments for the fill_between function. Defaults to None.
        subplot_kwargs : dict, optional
            Keyword arguments for plt.subplots
        axes : npt.NDArray[plt.Axes], optional
            The exact axes to plot on. Overrides any subplot_kwargs

        Returns
        -------
        tuple[plt.Figure, npt.NDArray[plt.Axes]]

        """
        if Dim.DATE in curve.coords:
            x_coord_name = Dim.DATE
        elif "day" in curve.coords:
            x_coord_name = "day"
        else:
            raise ValueError("Curve must have either 'day' or 'date' as a coordinate")

        return plot_hdi(
            curve,
            non_grid_names={x_coord_name},
            hdi_kwargs=hdi_kwargs,
            subplot_kwargs=subplot_kwargs,
            plot_kwargs=plot_kwargs,
            axes=axes,
        )

    def plot_curve_samples(
        self,
        curve: xr.DataArray,
        n: int = 10,
        rng: np.random.Generator | None = None,
        plot_kwargs: dict[str, Any] | None = None,
        subplot_kwargs: dict[str, Any] | None = None,
        axes: npt.NDArray[plt.Axes] | None = None,
    ) -> tuple[plt.Figure, npt.NDArray[plt.Axes]]:
        """Plot samples from the curve.

        Parameters
        ----------
        curve : xr.DataArray
            Samples from the curve.
        n : int, optional
            Number of samples to plot, by default 10
        rng : np.random.Generator, optional
            Random number generator, by default None
        plot_kwargs : dict, optional
            Keyword arguments for the plot function, by default None
        subplot_kwargs : dict, optional
            Keyword arguments for the subplot, by default None
        axes : npt.NDArray[plt.Axes], optional
            Matplotlib axes, by default None

        Returns
        -------
        tuple[plt.Figure, npt.NDArray[plt.Axes]]
            Matplotlib figure and axes.

        """
        if Dim.DATE in curve.coords:
            x_coord_name = Dim.DATE
        elif "day" in curve.coords:
            x_coord_name = "day"
        else:
            raise ValueError("Curve must have either 'day' or 'date' as a coordinate")

        return plot_samples(
            curve,
            non_grid_names={x_coord_name},
            n=n,
            rng=rng,
            axes=axes,
            subplot_kwargs=subplot_kwargs,
            plot_kwargs=plot_kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the Fourier seasonality.

        Returns
        -------
        dict[str, Any]
            Serialized Fourier seasonality

        """
        return {
            "class": self.__class__.__name__,
            "data": self.model_dump(mode="json"),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Deserialize the Fourier seasonality.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized Fourier seasonality

        Returns
        -------
        FourierBase
            Deserialized Fourier seasonality

        """
        inner = data.get("data", data)
        if Key.TYPE in inner:
            inner = {k: v for k, v in inner.items() if k != Key.TYPE}
        inner["prior"] = deserialize(inner["prior"])
        return cls(**inner)


@serialization.register
class YearlyFourier(FourierBase):
    """Yearly fourier seasonality.

    .. plot::
        :context: close-figs

        import arviz as az
        import matplotlib.pyplot as plt
        import numpy as np

        from pymc_marketing.mmm import YearlyFourier
        from pymc_extras.prior import Prior

        seed = sum(map(ord, "Yearly"))
        rng = np.random.default_rng(seed)

        mu = np.array([0, 0, -1, 0])
        b = 0.15
        dist = Prior("Laplace", mu=mu, b=b, dims="fourier")
        yearly = YearlyFourier(n_order=2, prior=dist)
        prior = yearly.sample_prior(random_seed=rng)
        curve = yearly.sample_curve(prior)

        _, axes = yearly.plot_curve(curve)
        axes[0].set(title="Yearly Fourier Seasonality")
        plt.show()

    n_order : int
        Number of fourier modes to use.
    prefix : str, optional
        Alternative prefix for the fourier seasonality, by default None or
        "fourier"
    prior : Prior | VariableFactory, optional
        Prior distribution or VariableFactory for the fourier seasonality beta parameters, by
        default `Prior("Laplace", mu=0, b=1)`
    name : str, optional
        Name of the variable that multiplies the fourier modes, by default None
    variable_name : str, optional
        Name of the variable that multiplies the fourier modes, by default None

    """

    days_in_period: float = DAYS_IN_YEAR

    def _get_default_start_date(self) -> datetime.datetime:
        """Get the default start date for yearly seasonality.

        Returns January 1st of the current year.

        """
        current_year = datetime.datetime.now().year
        return datetime.datetime(year=current_year, month=1, day=1)

    def _get_days_in_period(self, dates: pd.DatetimeIndex) -> pd.Index:
        """Return the dayofyear within the yearly periodicity.

        Returns
        -------
        int or float
            The relevant period within the characteristic periodicity
        """
        return dates.dayofyear


@serialization.register
class WindowedYearlyFourier(FourierBase):
    """Yearly Fourier seasonality restricted to a recurring calendar window.

    The Fourier modes are evaluated on a local phase that runs from 0 at
    ``start_date`` to 1 at ``end_date`` across the window, and multiplied
    by a smooth sigmoid mask based on the signed distance to the window
    interval. The mask is 0.5 at both edge dates and decays outside the
    window, so the effect fades smoothly instead of cutting off abruptly.
    A window that wraps the year end (``start_date > end_date``, e.g.
    ``"11-01"`` to ``"02-28"``) is valid and treated as crossing January 1.

    .. plot::
        :context: close-figs

        import matplotlib.pyplot as plt
        import numpy as np

        from pymc_marketing.mmm import WindowedYearlyFourier
        from pymc_extras.prior import Prior

        seed = sum(map(ord, "WindowedYearly"))
        rng = np.random.default_rng(seed)

        mu = np.array([0.5, 0, -0.25, 0, 0.25, 0])
        dist = Prior("Laplace", mu=mu, b=0.15, dims="fourier")
        windowed = WindowedYearlyFourier(
            n_order=3, start_date="11-01", end_date="02-28", prior=dist
        )
        prior = windowed.sample_prior(random_seed=rng)
        curve = windowed.sample_curve(prior, use_dates=True)

        _, axes = windowed.plot_curve(curve)
        axes[0].set(title="Windowed Yearly Fourier Seasonality (Nov-Feb)")
        plt.show()

    Parameters
    ----------
    n_order : int
        Number of fourier modes to use.
    start_date : str
        First date of the active window as a recurring month-day ``"MM-DD"``
        in a non-leap year. ``"02-29"`` is not supported.
    end_date : str
        Last date of the active window as a recurring month-day ``"MM-DD"``
        in a non-leap year. The mask is centred on this date. Must differ
        from ``start_date``; values earlier in the calendar than
        ``start_date`` wrap across the year end.
    window_sigma : float, default 3.0
        Width of the sigmoid fade at the window edges, in days. Must be
        positive and no larger than half the window width; a warning is
        issued when it exceeds a quarter of the window width.
    days_in_period : float, default 365.25
        Fixed at ``DAYS_IN_YEAR``; the month-day geometry is defined on the
        yearly cycle.
    prefix : str, optional
        Alternative prefix for the fourier seasonality, by default None or
        "fourier"
    prior : Prior | VariableFactory, optional
        Prior distribution or VariableFactory for the fourier seasonality beta parameters, by
        default `Prior("Laplace", mu=0, b=1)`
    variable_name : str, optional
        Name of the variable that multiplies the fourier modes, by default None

    Notes
    -----
    - Dates after February in leap years are shifted by one day relative to
      their non-leap month-day position, as with ``YearlyFourier``.
    - Narrow windows sampled at low frequency (e.g. a 27-day window with
      weekly data) see very few distinct phases per year; prefer a small
      ``n_order`` in that case.

    """

    days_in_period: float = DAYS_IN_YEAR
    start_date: Annotated[
        str, StringConstraints(strict=True, pattern=r"^\d{2}-\d{2}$")
    ] = Field(description='Start of the active window as a recurring month-day "MM-DD"')
    end_date: Annotated[
        str, StringConstraints(strict=True, pattern=r"^\d{2}-\d{2}$")
    ] = Field(description='End of the active window as a recurring month-day "MM-DD"')
    window_sigma: float = Field(
        3.0,
        strict=True,
        gt=0,
        allow_inf_nan=False,
        description="Width of the sigmoid fade at the window edges, in days",
    )

    @model_validator(mode="before")
    @classmethod
    def _require_window_dates(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and (
            "start_date" not in data or "end_date" not in data
        ):
            raise ValueError(
                'start_date and end_date are required, e.g. start_date="11-01", '
                'end_date="02-28"'
            )
        return data

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _validate_month_day_format(cls, value: Any) -> Any:
        if not isinstance(value, str) or re.fullmatch(r"\d{2}-\d{2}", value) is None:
            raise ValueError(f'expected "MM-DD" like "11-01", got {value!r}')
        return value

    @field_validator("start_date", "end_date", mode="after")
    @classmethod
    def _validate_month_day(cls, value: str) -> str:
        return _check_month_day(value)

    @field_validator("window_sigma", mode="before")
    @classmethod
    def _validate_window_sigma_value(cls, value: Any) -> Any:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value))
            or float(value) <= 0
        ):
            raise ValueError(
                "window_sigma must be a positive finite number of days "
                f"like window_sigma=3.0, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        if self.days_in_period != DAYS_IN_YEAR:
            raise ValueError(
                f"days_in_period must be {DAYS_IN_YEAR} for WindowedYearlyFourier, "
                f"e.g. days_in_period={DAYS_IN_YEAR}, got {self.days_in_period}"
            )
        if self.start_date == self.end_date:
            raise ValueError(
                'start_date and end_date must differ, e.g. start_date="11-01", '
                'end_date="02-28" for a year-end window; use YearlyFourier '
                "for a full-year seasonality"
            )
        width = self.window_width_days
        if self.window_sigma > width / 2:
            suggestion = min(3.0, width / 4)
            raise ValueError(
                f"window_sigma must be <= {width / 2:.2f} days (half the "
                f"{width:.2f}-day window from {self.start_date!r} to "
                f"{self.end_date!r}); try window_sigma={suggestion}, "
                f"got {self.window_sigma:g} days"
            )
        if self.window_sigma > width / 4:
            suggestion = min(3.0, width / 4)
            warnings.warn(
                f"window_sigma ({self.window_sigma:g} days) exceeds a quarter "
                f"of the window width ({width:.2f} days); try "
                f"window_sigma={suggestion} or smaller, otherwise the mask "
                f"will dominate the seasonal shape and leak outside the window",
                UserWarning,
                stacklevel=2,
            )
        return self

    @property
    def _start_dayofyear0(self) -> float:
        """0-based day-of-year of ``start_date`` in a non-leap year."""
        return _month_day_to_dayofyear0(self.start_date)

    @property
    def _end_dayofyear0(self) -> float:
        """0-based day-of-year of ``end_date`` in a non-leap year."""
        return _month_day_to_dayofyear0(self.end_date)

    @property
    def window_width_days(self) -> float:
        """Width of the active window in days on the 365.25-day cycle."""
        return float((self._end_dayofyear0 - self._start_dayofyear0) % DAYS_IN_YEAR)

    def _local_phase_and_mask(
        self, dayofperiod: XTensorLike
    ) -> tuple[XTensorVariable, XTensorVariable]:
        """Signed local phase and sigmoid mask for a day-of-period input.

        The phase is 0 at ``start_date`` and 1 at ``end_date`` and varies
        continuously across both edges; the mask is the sigmoid of the
        signed distance to the window interval divided by ``window_sigma``.
        """
        period = float(DAYS_IN_YEAR)
        width = self.window_width_days
        start0 = self._start_dayofyear0

        x0 = as_xtensor(dayofperiod) - 1.0
        u = ptx.math.mod(x0 - start0, period)
        signed = ptx.math.switch(u < (period + width) / 2, u, u - period)
        signed_distance = ptx.math.switch(
            u <= width,
            ptx.math.minimum(u, width - u),
            -ptx.math.minimum(u - width, period - u),
        )
        mask = ptx.math.expit(signed_distance / self.window_sigma)
        phase = signed / width
        return phase, mask

    def apply(
        self,
        dayofperiod: XTensorLike,
        sum: bool = True,
    ) -> XTensorVariable:
        """Apply windowed fourier seasonality to day of year.

        Must be used within a PyMC model context. The mask is applied to
        each fourier mode before multiplication by the beta parameters, so
        ``sum=False`` components are already windowed.

        Parameters
        ----------
        dayofperiod : XTensorLike
            Day of year (1-based), as returned by ``_get_days_in_period``
        sum : bool, default True
            Whether to sum the fourier contributions.

        Returns
        -------
        XTensorVariable
            Fourier seasonality

        """
        phase, mask = self._local_phase_and_mask(dayofperiod)

        model = pm.modelcontext(None)
        model.add_coord(self.prefix, self.nodes)

        beta = self.prior.create_variable(self.variable_name, xdist=True)

        modes = generate_fourier_modes(
            periods=phase, n_order=self.n_order, fourier_dim=self.prefix
        )

        result = modes * mask * beta
        return result.sum(dim=self.prefix) if sum else result

    def _get_default_start_date(self) -> datetime.datetime:
        """Get the default start date for windowed yearly seasonality.

        Returns the window ``start_date`` in the current year, so a
        year-wrapping window plots contiguously.

        """
        month, day = _parse_month_day(self.start_date)
        current_year = datetime.datetime.now().year
        return datetime.datetime(year=current_year, month=month, day=day)

    def _get_days_in_period(self, dates: pd.DatetimeIndex) -> pd.Index:
        """Return the dayofyear within the yearly periodicity.

        Returns
        -------
        int or float
            The relevant period within the characteristic periodicity
        """
        return dates.dayofyear


@serialization.register
class MonthlyFourier(FourierBase):
    """Monthly fourier seasonality.

    .. plot::
        :context: close-figs

        import arviz as az
        import matplotlib.pyplot as plt
        import numpy as np

        from pymc_marketing.mmm import MonthlyFourier
        from pymc_extras.prior import Prior

        seed = sum(map(ord, "Monthly"))
        rng = np.random.default_rng(seed)

        mu = np.array([0, 0, 0.5, 0])
        b = 0.075
        dist = Prior("Laplace", mu=mu, b=b, dims="fourier")
        monthly = MonthlyFourier(n_order=2, prior=dist)
        prior = monthly.sample_prior(samples=100)
        curve = monthly.sample_curve(prior)

        _, axes = monthly.plot_curve(curve)
        axes[0].set(title="Monthly Fourier Seasonality")
        plt.show()

    n_order : int
        Number of fourier modes to use.
    prefix : str, optional
        Alternative prefix for the fourier seasonality, by default None or
        "fourier"
    prior : Prior | VariableFactory, optional
        Prior distribution or VariableFactory for the fourier seasonality beta parameters, by
        default `Prior("Laplace", mu=0, b=1)`
    name : str, optional
        Name of the variable that multiplies the fourier modes, by default None
    variable_name : str, optional
        Name of the variable that multiplies the fourier modes, by default None

    """

    days_in_period: float = DAYS_IN_MONTH

    def _get_default_start_date(self) -> datetime.datetime:
        """Get the default start date for monthly seasonality.

        Returns the first day of the current month.
        """
        now = datetime.datetime.now()
        return datetime.datetime(year=now.year, month=now.month, day=1)

    def _get_days_in_period(self, dates: pd.DatetimeIndex) -> pd.Index:
        """Return the dayofyear within the yearly periodicity.

        Returns
        -------
        int or float
            The relevant period within the characteristic periodicity
        """
        return dates.dayofyear


@serialization.register
class WeeklyFourier(FourierBase):
    """Weekly fourier seasonality.

    .. plot::
        :context: close-figs

        import arviz as az
        import matplotlib.pyplot as plt
        import numpy as np

        from pymc_marketing.mmm import WeeklyFourier
        from pymc_extras.prior import Prior

        seed = sum(map(ord, "Weekly"))
        rng = np.random.default_rng(seed)

        mu = np.array([0, 0, 0.5, 0])
        b = 0.075
        dist = Prior("Laplace", mu=mu, b=b, dims="fourier")
        weekly = WeeklyFourier(n_order=2, prior=dist)
        prior = weekly.sample_prior(samples=100)
        curve = weekly.sample_curve(prior)

        _, axes = weekly.plot_curve(curve)
        axes[0].set(title="Weekly Fourier Seasonality")
        plt.show()

    n_order : int
        Number of fourier modes to use.
    prefix : str, optional
        Alternative prefix for the fourier seasonality, by default None or
        "fourier"
    prior : Prior | VariableFactory, optional
        Prior distribution or VariableFactory for the fourier seasonality beta parameters, by
        default `Prior("Laplace", mu=0, b=1)`
    name : str, optional
        Name of the variable that multiplies the fourier modes, by default None
    variable_name : str, optional
        Name of the variable that multiplies the fourier modes, by default None

    """

    days_in_period: float = DAYS_IN_WEEK

    def _get_default_start_date(self) -> datetime.datetime:
        """Get the default start date for weekly seasonality.

        Returns the first day of the current month.
        """
        now = datetime.datetime.now()
        return datetime.datetime.fromisocalendar(
            year=now.year, week=now.isocalendar().week, day=1
        )

    def _get_days_in_period(self, dates: pd.DatetimeIndex) -> pd.Index:
        """Return dayofyear associated with dates.

        With no gaps, a pure weekly Fourier basis sin(2π k t/7) will evaluate the same whether
        you pass t=dayofyear or t=weekday, because the sine/cos only depend on t mod 7.
        However, there are empirical reasons to prefer this representation,
        since it avoids divergences when used in combination with tvp.

        Returns
        -------
        int or float
            The relevant period within the characteristic periodicity
        """
        return dates.dayofyear
