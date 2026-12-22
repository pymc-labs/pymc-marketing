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
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pytensor.tensor import TensorVariable
from scipy.stats import nbinom

from pymc_marketing.clv import (
    plot_cohorts,
    plot_customer_exposure,
    plot_expected_purchases_over_time,
    plot_expected_purchases_ppc,
    plot_frequency_recency_matrix,
    plot_probability_alive_matrix,
    plot_transaction_cohorts,
    simultaneous_band,
)
from pymc_marketing.clv.plotting import _compact_count, _plot_expected_purchases_ecdf


class MockModel:
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self._model_type = None

    def _mock_posterior(self, data: pd.DataFrame) -> xr.DataArray:
        n_customers = len(data)
        n_chains = 4
        n_draws = 10
        chains = np.arange(n_chains)
        draws = np.arange(n_draws)
        return xr.DataArray(
            data=np.ones((n_customers, n_chains, n_draws)),
            coords={"customer_id": data["customer_id"], "chain": chains, "draw": draws},
            dims=["customer_id", "chain", "draw"],
        )

    def expected_probability_alive(self, data: np.ndarray | pd.Series):
        return self._mock_posterior(data)

    def expected_purchases(
        self,
        data: pd.DataFrame,
        *,
        future_t: np.ndarray | pd.Series | TensorVariable,
    ):
        return self._mock_posterior(data)

    def expected_purchases_new_customer(
        self,
        data: pd.DataFrame,
    ):
        return self._mock_posterior(data)


@pytest.fixture
def mock_model(test_summary_data) -> MockModel:
    return MockModel(test_summary_data)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"colors": ["blue", "red"]},
        {"labels": ["Customer Recency", "Customer T"]},
    ],
)
def test_plot_customer_exposure(test_summary_data, kwargs) -> None:
    ax: plt.Axes = plot_customer_exposure(test_summary_data, **kwargs)

    assert isinstance(ax, plt.Axes)


def test_plot_customer_exposure_with_ax(test_summary_data) -> None:
    ax = plt.subplot()
    plot_customer_exposure(test_summary_data, ax=ax)

    assert ax.get_title() == "Customer Exposure"
    assert ax.get_xlabel() == "Time since first purchase"
    assert ax.get_ylabel() == "Customer"


@pytest.mark.parametrize(
    "kwargs",
    [
        # More labels or colors
        {"labels": [0, 1, 2]},
        {"colors": ["blue", "red", "green"]},
        # Negative Values
        {"padding": -1},
        {"linewidth": -1},
        {"size": -1},
    ],
)
def test_plot_customer_exposure_invalid_args(test_summary_data, kwargs) -> None:
    with pytest.raises(ValueError):
        plot_customer_exposure(test_summary_data, **kwargs)


def test_plot_frequency_recency_matrix(mock_model) -> None:
    ax: plt.Axes = plot_frequency_recency_matrix(mock_model)

    assert isinstance(ax, plt.Axes)


def test_plot_frequency_recency_matrix_bounds(mock_model) -> None:
    max_recency = 10
    max_frequency = 10
    ax: plt.Axes = plot_frequency_recency_matrix(
        mock_model, max_recency=max_recency, max_frequency=max_frequency
    )

    assert isinstance(ax, plt.Axes)


def test_plot_frequency_recency_matrix_with_ax(mock_model) -> None:
    ax = plt.subplot()
    plot_frequency_recency_matrix(mock_model, ax=ax)

    assert ax.get_xlabel() == "Customer's Historical Frequency"
    assert ax.get_ylabel() == "Customer's Recency"


def test_plot_probability_alive_matrix(mock_model) -> None:
    ax: plt.Axes = plot_probability_alive_matrix(mock_model)

    assert isinstance(ax, plt.Axes)


def test_plot_probability_alive_matrix_bounds(mock_model) -> None:
    max_recency = 10
    max_frequency = 10
    ax: plt.Axes = plot_probability_alive_matrix(
        mock_model, max_recency=max_recency, max_frequency=max_frequency
    )

    assert isinstance(ax, plt.Axes)


def test_plot_probability_alive_matrix_with_ax(mock_model) -> None:
    ax = plt.subplot()
    plot_probability_alive_matrix(mock_model, ax=ax)

    assert ax.get_xlabel() == "Customer's Historical Frequency"
    assert ax.get_ylabel() == "Customer's Recency"


@pytest.mark.parametrize(
    "plot_cumulative, set_index_date, subplot",
    [(True, False, None), (False, True, plt.subplot())],
)
def test_plot_expected_purchases_over_time(
    mock_model, cdnow_trans, plot_cumulative, set_index_date, subplot
) -> None:
    ax = plot_expected_purchases_over_time(
        model=mock_model,
        purchase_history=cdnow_trans,
        customer_id_col="id",
        datetime_col="date",
        plot_cumulative=plot_cumulative,
        set_index_date=set_index_date,
        t=10,
        t_start_eval=8,
        ax=subplot,
    )

    assert isinstance(ax, plt.Axes)

    # clear any existing pyplot figures
    plt.clf()


def test_plot_expected_purchases_ppc_exceptions(fitted_model):
    with pytest.raises(
        NameError, match=r"Specify 'prior' or 'posterior' for 'ppc' parameter."
    ):
        plot_expected_purchases_ppc(fitted_model, ppc="ppc")

    with pytest.raises(
        ValueError, match=r"Specify 'hist' or 'ecdf' for 'plot_type' parameter."
    ):
        plot_expected_purchases_ppc(fitted_model, plot_type="bar")

    with pytest.raises(ValueError, match=r"sequence of two matplotlib Axes"):
        plot_expected_purchases_ppc(
            fitted_model, plot_type="ecdf", ax=plt.subplots(1, 1)[1]
        )

    with pytest.raises(ValueError, match=r"sequence of two matplotlib Axes"):
        plot_expected_purchases_ppc(
            fitted_model, plot_type="ecdf", ax=plt.subplots(2, 2)[1]
        )

    # anything that is not a two-element container of Axes, sized or not
    for bad_ax in (42, plt.figure(), set(plt.subplots(2, 1)[1]), [1, 2]):
        with pytest.raises(ValueError, match=r"sequence of two matplotlib Axes"):
            plot_expected_purchases_ppc(fitted_model, plot_type="ecdf", ax=bad_ax)

    with pytest.raises(ValueError, match=r"single matplotlib Axes"):
        plot_expected_purchases_ppc(fitted_model, ax=plt.subplots(2, 1)[1])

    with pytest.raises(ValueError, match=r"distinct observed purchase count"):
        _plot_expected_purchases_ecdf(
            observed=np.ones(10),
            ppc=np.ones(10),
            title_prefix="Posterior Predictive",
            random_seed=45,
        )

    plt.close("all")


def test_simultaneous_band_coverage():
    # ECDFs of fresh uniform samples should fall wholly inside the band at about the nominal rate
    rng = np.random.default_rng(0)
    n, z = 100, np.linspace(0.02, 0.98, 49)
    lower, upper = simultaneous_band(z, n, prob=0.9, n_simulations=2000, rng=rng)
    ecdfs = np.stack(
        [
            np.searchsorted(np.sort(rng.uniform(size=n)), z, side="right") / n
            for _ in range(4000)
        ]
    )
    coverage = ((ecdfs >= lower) & (ecdfs <= upper)).all(axis=1).mean()
    assert 0.87 < coverage < 0.93


def test_simultaneous_band_contains_its_own_simulations():
    # Integer counts make the simulated levels tie, so the quantile can land on one exactly; the band
    # must still hold at least `prob` of the ECDFs it was simulated from (same seed, same draws).
    n, z = 20, nbinom.cdf(np.arange(15), 2, 0.4)
    lower, upper = simultaneous_band(
        z, n, prob=0.95, n_simulations=500, rng=np.random.default_rng(1)
    )
    rng = np.random.default_rng(1)
    ecdfs = np.stack(
        [
            np.searchsorted(np.sort(rng.uniform(size=n)), z, side="right") / n
            for _ in range(500)
        ]
    )
    assert ((ecdfs >= lower) & (ecdfs <= upper)).all(axis=1).mean() >= 0.95


def test_plot_expected_purchases_ecdf_warns_on_small_ppc():
    with pytest.warns(UserWarning, match=r"predictive samples per observation"):
        _plot_expected_purchases_ecdf(
            observed=np.arange(10),
            ppc=np.arange(10),
            title_prefix="Posterior Predictive",
            random_seed=45,
        )

    plt.close("all")


@pytest.mark.parametrize(
    "ppc, max_purchases, samples, use_ax",
    [("prior", 10, 100, False), ("posterior", 20, 50, True)],
)
def test_plot_expected_purchases_ppc(fitted_model, ppc, max_purchases, samples, use_ax):
    subplot = plt.subplots(1, 1)[1] if use_ax else None
    ax = plot_expected_purchases_ppc(
        model=fitted_model,
        ppc=ppc,
        max_purchases=max_purchases,
        samples=samples,
        ax=subplot,
    )

    # the default plot_type is 'hist', which returns a single Axes
    assert isinstance(ax, plt.Axes)
    if use_ax:
        assert ax is subplot

    # clear any existing pyplot figures
    plt.close("all")


@pytest.mark.parametrize("ppc", ["prior", "posterior"])
@pytest.mark.parametrize("use_ax", [False, True])
def test_plot_expected_purchases_ppc_ecdf(fitted_model, ppc, use_ax):
    subplots = plt.subplots(2, 1)[1] if use_ax else None
    ax_ecdf, ax_diff = plot_expected_purchases_ppc(
        model=fitted_model,
        ppc=ppc,
        plot_type="ecdf",
        samples=100,
        ax=subplots,
        confidence_level=0.9,
        num_trials=50,
    )

    assert isinstance(ax_ecdf, plt.Axes)
    assert isinstance(ax_diff, plt.Axes)
    if use_ax:
        assert (ax_ecdf, ax_diff) == tuple(subplots)
    else:
        assert ax_ecdf.figure is ax_diff.figure

    # 'confidence_level' reached the band through **kwargs, rather than being silently swallowed
    assert "90% simultaneous band" in [
        text.get_text() for text in ax_ecdf.get_legend().get_texts()
    ]

    observed = (
        fitted_model.idata.observed_data["recency_frequency"]
        .sel(obs_var="frequency")
        .values.ravel()
    )
    grid = np.arange(observed.min(), observed.max() + 1)

    # the ECDF panel plots the observed ECDF, on one point per attainable purchase count
    assert np.array_equal(ax_ecdf.lines[0].get_xdata(), grid)
    np.testing.assert_allclose(
        ax_ecdf.lines[0].get_ydata(), [(observed <= point).mean() for point in grid]
    )

    # the band spans the same grid as the curve it is drawn around
    band_x = ax_ecdf.collections[0].get_paths()[0].vertices[:, 0]
    assert (band_x.min(), band_x.max()) == (grid.min(), grid.max())

    # the difference panel is the same ECDF minus a reference CDF, on the same grid
    assert np.array_equal(ax_diff.lines[0].get_xdata(), grid)
    reference = ax_ecdf.lines[0].get_ydata() - ax_diff.lines[0].get_ydata()
    assert np.all(np.diff(reference) >= 0)
    assert reference.min() >= 0.0
    assert reference.max() <= 1.0

    # clear any existing pyplot figures
    plt.close("all")


def test_plot_expected_purchases_ppc_ecdf_map_fit(map_fitted_bg):
    """A point-estimate fit has a single posterior draw, so the reference CDF has to come from
    extra predictive draws per customer rather than from the posterior."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax_ecdf, ax_diff = plot_expected_purchases_ppc(
            model=map_fitted_bg,
            plot_type="ecdf",
        )

    # the reference CDF must not fall back to one predictive sample per customer
    assert not [w for w in caught if "predictive samples" in str(w.message)]
    assert isinstance(ax_ecdf, plt.Axes)
    assert isinstance(ax_diff, plt.Axes)

    plt.close("all")


def test_plot_expected_purchases_ppc_ecdf_ignores_max_purchases(fitted_model):
    with pytest.warns(UserWarning, match=r"'max_purchases' is ignored"):
        plot_expected_purchases_ppc(
            model=fitted_model,
            plot_type="ecdf",
            max_purchases=20,
        )

    plt.close("all")


@pytest.fixture(scope="module")
def sbg_cohort_data() -> pd.DataFrame:
    """Contractual sBG data whose cohort labels are segments, not dates."""
    return pd.read_csv("data/sbg_cohorts.csv")


@pytest.fixture
def dated_cohort_data() -> pd.DataFrame:
    """Summary data with staggered monthly cohorts, as produced by an sBG study."""
    rng = np.random.default_rng(42)
    frames = []
    for offset, cohort in enumerate(["2025-01", "2025-02", "2025-03"]):
        T = 6 - offset
        frames.append(
            pd.DataFrame(
                {
                    "customer_id": range(offset * 100, (offset + 1) * 100),
                    "cohort": cohort,
                    "recency": rng.integers(1, T + 1, 100),
                    "T": T,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_plot_cohorts_retention_values_are_exact():
    # last activity at ages 0, 1, 1 and 3 within a single four-period cohort
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "cohort": ["A"] * 4,
            "recency": [0, 1, 1, 3],
            "T": [4] * 4,
        }
    )

    ax = plot_cohorts(data)

    # retained at age a == customers whose last activity falls strictly after a
    assert [text.get_text() for text in ax.texts] == ["3", "1", "1", "0"]

    plt.close("all")


@pytest.mark.parametrize("show_pct", [False, True])
def test_plot_cohorts_summary_data(sbg_cohort_data, show_pct) -> None:
    ax = plot_cohorts(sbg_cohort_data, show_pct=show_pct)

    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Cohort Age"
    assert ax.get_ylabel() == "Cohort"
    expected_title = (
        "Cohort Retention Rate (%)" if show_pct else "Cohort Customer Counts"
    )
    assert ax.get_title() == expected_title

    plt.close("all")


def test_plot_cohorts_sbg_retention_starts_at_full_cohort(sbg_cohort_data) -> None:
    """sBG *recency* is one-indexed, so no customer has churned by age 0."""
    ax = plot_cohorts(sbg_cohort_data, show_pct=True)

    first_column = [text.get_text() for text in ax.texts][::8]

    assert first_column == ["100", "100"]

    plt.close("all")


def test_plot_cohorts_derives_cohorts_from_T() -> None:
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "recency": [3, 1, 2, 0],
            "T": [4, 4, 3, 2],
        }
    )

    ax = plot_cohorts(data)

    # empty cells carry no label; a larger T means an earlier acquisition: T=4 is cohort 0, T=3 cohort 1, T=2 cohort 2
    assert [text.get_text() for text in ax.get_yticklabels()] == ["0", "1", "2"]
    assert [text.get_text() for text in ax.texts] == [
        *["2", "1", "1", "0"],
        *["1", "1", "0"],
        *["0", "0"],
    ]

    plt.close("all")


def test_plot_cohorts_stops_at_shortest_T() -> None:
    # customer 2 joined late and was last seen at age 3, the end of their own T
    data = pd.DataFrame({"cohort": ["A", "A"], "recency": [5, 3], "T": [6, 3]})

    ax = plot_cohorts(data, show_pct=True)

    # ages 3-5 are unobserved for customer 2, so they are left out, not shown as churn
    assert [text.get_text() for text in ax.texts] == ["100", "100", "100"]

    plt.close("all")


def test_plot_cohorts_calendar_groups_dates_by_period() -> None:
    data = pd.DataFrame(
        {
            "cohort": pd.to_datetime(["2025-01-03", "2025-01-20", "2025-02-07"]),
            "recency": [2, 1, 1],
            "T": [3, 3, 2],
        }
    )

    ax = plot_cohorts(data, x_axis="calendar", time_unit="month")

    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "2025-01",
        "2025-02",
    ]
    assert [text.get_text() for text in ax.texts] == [
        *["2", "1", "0"],
        *["1", "0"],
    ]

    plt.close("all")


def test_plot_cohorts_fmt_and_label_size() -> None:
    data = pd.DataFrame({"cohort": ["A"] * 3, "recency": [0, 1, 2], "T": [3] * 3})

    ax = plot_cohorts(data, show_pct=True, fmt=".1f", annot_kws={"fontsize": 6})

    assert [text.get_text() for text in ax.texts] == ["66.7", "33.3", "0.0"]
    assert {text.get_fontsize() for text in ax.texts} == {6}

    plt.close("all")


def test_plot_cohorts_rejects_time_unit_on_age_axis(sbg_cohort_data) -> None:
    with pytest.raises(ValueError, match=r"Unsupported time_unit"):
        plot_cohorts(sbg_cohort_data, time_unit="M")


def test_plot_cohorts_warns_on_homogeneous_T() -> None:
    data = pd.DataFrame(
        {"customer_id": [1, 2, 3], "recency": [0, 1, 2], "T": [3, 3, 3]}
    )

    with pytest.warns(UserWarning, match=r"same 'T'"):
        ax = plot_cohorts(data)

    assert len(ax.get_yticklabels()) == 1

    plt.close("all")


def test_plot_cohorts_dated_cohorts(dated_cohort_data) -> None:
    ax = plot_cohorts(dated_cohort_data, show_pct=True)

    # summary data is always drawn on cohort age, with rows in label order
    assert ax.get_xlabel() == "Cohort Age"
    assert [text.get_text() for text in ax.get_xticklabels()] == [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
    ]
    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "2025-01",
        "2025-02",
        "2025-03",
    ]

    plt.close("all")


def test_plot_transaction_cohorts_counts_active_customers(cdnow_trans) -> None:
    """Cells are the share of each cohort with a purchase in that period."""
    ax = plot_transaction_cohorts(
        cdnow_trans, "id", "date", time_unit="month", x_axis="cohort_age", show_pct=True
    )

    month = cdnow_trans["date"].dt.to_period("M")
    cohort = month.groupby(cdnow_trans["id"]).transform("min")
    active = pd.DataFrame(
        {
            "id": cdnow_trans["id"],
            "cohort": cohort,
            "age": (month - cohort).apply(lambda x: x.n),
        }
    )
    active = active.drop_duplicates()
    expected = (
        active.groupby(["cohort", "age"]).size().unstack()
        / active.groupby("cohort")["id"].nunique().to_numpy()[:, None]
        * 100
    )

    values = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(expected.shape)
    np.testing.assert_allclose(values, expected.to_numpy())
    assert np.all(values[:, 0] == 100)
    # Customers lapse and return, so a cohort's activity can rise again.
    assert np.any(np.diff(values[:, 1:], axis=1) > 0)

    plt.close("all")


@pytest.mark.parametrize("time_unit", ["week", "month"])
def test_plot_transaction_cohorts_time_units(cdnow_trans, time_unit) -> None:
    ax = plot_transaction_cohorts(
        cdnow_trans,
        "id",
        "date",
        time_unit=time_unit,
    )

    cohorts = [text.get_text() for text in ax.get_yticklabels()]

    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Time Period"
    # CDNOW customers were all acquired in the first quarter of 1997
    assert all(label.startswith(("1996-12", "1997-0")) for label in cohorts)
    if time_unit == "month":
        assert cohorts == ["1997-01", "1997-02", "1997-03"]
    else:
        assert len(cohorts) > 3

    plt.close("all")


def test_plot_transaction_cohorts_backends_agree(cdnow_trans, to_backend) -> None:
    expected = plot_transaction_cohorts(cdnow_trans, "id", "date", time_unit="month")
    result = plot_transaction_cohorts(
        to_backend(cdnow_trans), "id", "date", time_unit="month"
    )

    def labels(ax, axis):
        return [text.get_text() for text in getattr(ax, f"get_{axis}ticklabels")()]

    assert (
        labels(result, "y")
        == labels(expected, "y")
        == ["1997-01", "1997-02", "1997-03"]
    )
    assert labels(result, "x") == labels(expected, "x")
    np.testing.assert_array_equal(
        result.collections[0].get_array(), expected.collections[0].get_array()
    )

    plt.close("all")


def test_plot_transaction_cohorts_colour_scale_skips_age_zero(cdnow_trans) -> None:
    ax = plot_transaction_cohorts(
        cdnow_trans, "id", "date", time_unit="month", x_axis="cohort_age", show_pct=True
    )
    values = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(3, -1)
    assert ax.collections[0].norm.vmax == np.nanmax(values[:, 1:]) < 100

    custom = plot_transaction_cohorts(
        cdnow_trans, "id", "date", time_unit="month", vmax=50
    )
    assert custom.collections[0].norm.vmax == 50

    plt.close("all")


def test_plot_transaction_cohorts_matches_manual_count() -> None:
    # Weeks start on Monday: 2024-01-01 is a Monday, 2024-01-07 a Sunday.
    transactions = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 3],
            "date": pd.to_datetime(
                ["2024-01-01", "2024-01-15", "2024-01-07", "2024-01-08", "2024-01-08"]
            ),
        }
    )
    ax = plot_transaction_cohorts(
        transactions, "customer_id", "date", time_unit="week", x_axis="cohort_age"
    )

    # The log ends in week 3. Cohort week 1 holds customers 1 (weeks 1 and 3) and 2
    # (weeks 1 and 2); cohort week 2 holds customer 3 (week 2 only).
    values = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(2, 3)
    np.testing.assert_array_equal(values, [[2, 1, 1], [1, 0, np.nan]])

    plt.close("all")


def test_plot_transaction_cohorts_week_start() -> None:
    transactions = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 3],
            "date": pd.to_datetime(
                ["2024-01-01", "2024-01-15", "2024-01-07", "2024-01-08", "2024-01-08"]
            ),
        }
    )
    ax = plot_transaction_cohorts(
        transactions,
        "customer_id",
        "date",
        time_unit="week",
        week_start="sunday",
        x_axis="cohort_age",
    )

    # Sunday weeks: customer 1 buys in the weeks of 2023-12-31 and 2024-01-14;
    # customers 2 and 3 buy only in the week of 2024-01-07.
    cohorts = [text.get_text() for text in ax.get_yticklabels()]
    assert cohorts == ["2023-12-31/2024-01-06", "2024-01-07/2024-01-13"]
    values = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(2, 3)
    np.testing.assert_array_equal(values, [[1, 0, 1], [2, 0, np.nan]])

    plt.close("all")


def test_plot_cohorts_summary_data_backends_agree(sbg_cohort_data, to_backend) -> None:
    expected = plot_cohorts(sbg_cohort_data, show_pct=True)
    result = plot_cohorts(to_backend(sbg_cohort_data), show_pct=True)

    np.testing.assert_array_equal(
        result.collections[0].get_array(), expected.collections[0].get_array()
    )

    plt.close("all")


def test_plot_cohorts_annotates_small_matrices_only(cdnow_trans, sbg_cohort_data):
    small = plot_cohorts(sbg_cohort_data)
    assert len(small.texts) == 16
    plt.close("all")

    large = plot_transaction_cohorts(
        cdnow_trans,
        "id",
        "date",
        time_unit="week",
    )
    assert len(large.texts) == 0
    plt.close("all")

    forced = plot_transaction_cohorts(
        cdnow_trans,
        "id",
        "date",
        time_unit="week",
        annot=True,
    )
    assert len(forced.texts) > 0
    plt.close("all")


def test_plot_cohorts_with_ax(sbg_cohort_data) -> None:
    ax = plt.subplot()

    assert plot_cohorts(sbg_cohort_data, ax=ax, title="Custom", ylabel="Segment") is ax
    assert ax.get_title() == "Custom"
    assert ax.get_ylabel() == "Segment"

    plt.close("all")


def test_plot_transaction_cohorts_numbers_fit_cells(cdnow_trans) -> None:
    ax = plot_transaction_cohorts(
        cdnow_trans, "id", "date", time_unit="month", show_pct=True
    )
    renderer = ax.figure.canvas.get_renderer()
    ax.figure.canvas.draw()
    n_rows, n_cols = 3, len(ax.get_xticklabels())
    box = ax.get_window_extent(renderer)
    assert (
        max(text.get_window_extent(renderer).width for text in ax.texts)
        < box.width / n_cols
    )
    assert (
        max(text.get_window_extent(renderer).height for text in ax.texts)
        < box.height / n_rows
    )
    plt.close("all")


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (999, "999"),
        (1_211, "1,211"),
        (9_999, "9,999"),
        (10_000, "10k"),
        (118_500, "118k"),
        (999_499, "999k"),
        (999_500, "1.0M"),
        (2_000_000, "2.0M"),
        (9_949_999, "9.9M"),
        (12_400_000, "12M"),
        (np.nan, ""),
    ],
)
def test_compact_count(value, expected) -> None:
    assert _compact_count(value) == expected


def test_plot_cohorts_counts_use_compact_labels() -> None:
    # Every customer is retained through both ages: 12,000 in cohort a, 1,500 in b.
    data = pd.DataFrame(
        {"cohort": ["a"] * 12_000 + ["b"] * 1_500, "recency": 2, "T": 2}
    )
    ax = plot_cohorts(data)
    assert [text.get_text() for text in ax.texts] == ["12k", "12k", "1,500", "1,500"]
    plt.close("all")


def test_plot_transaction_cohorts_grows_own_figure(cdnow_trans) -> None:
    default_width = plt.rcParams["figure.figsize"][0]
    ax = plot_transaction_cohorts(cdnow_trans, "id", "date", time_unit="month")
    # 18 monthly columns of three-digit counts need more than the default width.
    assert ax.figure.get_size_inches()[0] > default_width
    sizes = {text.get_fontsize() for text in ax.texts}
    assert len(sizes) == 1
    assert sizes.pop() >= 0.999 * plt.rcParams["font.size"]
    # Only the width grows.
    assert ax.figure.get_size_inches()[1] == plt.rcParams["figure.figsize"][1]
    plt.close("all")

    fig, own = plt.subplots(figsize=(4, 3))
    plot_transaction_cohorts(cdnow_trans, "id", "date", time_unit="month", ax=own)
    assert tuple(fig.get_size_inches()) == (4, 3)
    plt.close("all")


def test_plot_cohorts_labels_grow_in_large_cells(sbg_cohort_data) -> None:
    ax = plot_cohorts(sbg_cohort_data, show_pct=True)
    sizes = {text.get_fontsize() for text in ax.texts}
    assert len(sizes) == 1
    assert plt.rcParams["font.size"] < sizes.pop() <= 1.4 * plt.rcParams["font.size"]
    plt.close("all")


def test_plot_cohorts_calendar_axis(dated_cohort_data) -> None:
    data = dated_cohort_data.assign(cohort=pd.to_datetime(dated_cohort_data["cohort"]))
    ax = plot_cohorts(data, x_axis="calendar", time_unit="month")

    assert ax.get_xlabel() == "Time Period"
    assert {text.get_rotation() for text in ax.get_xticklabels()} == {30}
    assert plot_cohorts(data).get_xticklabels()[0].get_rotation() == 0
    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "2025-01",
        "2025-02",
        "2025-03",
    ]
    assert [text.get_text() for text in ax.get_xticklabels()] == [
        f"2025-{month:02d}" for month in range(1, 7)
    ]
    # Each later cohort starts one month to the right of the one before.
    values = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(3, 6)
    assert [int(np.argmax(~np.isnan(row))) for row in values] == [0, 1, 2]

    by_age = plot_cohorts(data)
    np.testing.assert_array_equal(
        np.sort(values[~np.isnan(values)]),
        np.sort(np.ma.compressed(by_age.collections[0].get_array())),
    )
    plt.close("all")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            {"x_axis": "calendar", "time_unit": "month"},
            r"needs a cohort column of date or datetime dtype",
        ),
        ({"x_axis": "calendar"}, r"needs time_unit"),
        ({"x_axis": "quarterly"}, r"'x_axis' must be one of"),
        ({"x_axis": "calendar", "time_unit": "M"}, r"Unsupported time_unit"),
    ],
)
def test_plot_cohorts_calendar_invalid(dated_cohort_data, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        plot_cohorts(dated_cohort_data, **kwargs)


def test_plot_transaction_cohorts_calendar_labels_do_not_overlap(cdnow_trans) -> None:
    ax = plot_transaction_cohorts(
        cdnow_trans, "id", "date", time_unit="month", show_pct=True
    )
    ax.apply_aspect()
    n_cols = len(ax.get_xticklabels())
    cell_width = ax.get_position().width * ax.figure.get_size_inches()[0] * 72 / n_cols
    # Neighbouring labels slanted 30 degrees sit cell_width * sin(30) apart, which must
    # cover a line of text.
    line_height = 1.2 * ax.get_xticklabels()[0].get_fontsize()
    assert cell_width * np.sin(np.radians(30)) >= 0.99 * line_height
    plt.close("all")


def test_plot_cohorts_draws_each_chart_on_its_own_figure(sbg_cohort_data) -> None:
    first = plot_cohorts(sbg_cohort_data)
    second = plot_cohorts(sbg_cohort_data, square=False)
    assert first.figure is not second.figure
    assert first.get_aspect() == 1.0
    assert second.get_aspect() == "auto"
    plt.close("all")


def test_plot_cohorts_missing_cohort_col(sbg_cohort_data) -> None:
    with pytest.raises(ValueError, match=r"not a column of the provided data"):
        plot_cohorts(sbg_cohort_data, cohort_col="segment")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"x_axis": "quarterly"}, r"'x_axis' must be one of"),
        ({"time_unit": "M"}, r"Unsupported time_unit"),
    ],
)
def test_plot_transaction_cohorts_invalid_arguments(cdnow_trans, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        plot_transaction_cohorts(cdnow_trans, "id", "date", **kwargs)


def test_plot_cohorts_requires_summary_columns() -> None:
    with pytest.raises(ValueError, match=r"missing \['recency', 'T'\]"):
        plot_cohorts(pd.DataFrame({"customer_id": [1, 2]}))


def _calendar_cohorts(cohort) -> pd.DataFrame:
    return pd.DataFrame(
        {"cohort": cohort, "recency": [2] * len(cohort), "T": [2] * len(cohort)}
    )


def test_plot_cohorts_calendar_keeps_local_dates(to_backend) -> None:
    if to_backend.backend_name == "duckdb":
        pytest.skip(
            "DuckDB keeps the time zone in the connection, not the column: "
            "wall-clock periods follow the session zone rather than Europe/Berlin"
        )
    # Midnight in Berlin is still January in UTC; the cohort is February.
    zoned = pd.to_datetime(["2025-02-01 00:00"]).tz_localize("Europe/Berlin")
    dated = pd.Series(zoned.date, dtype="date32[pyarrow]")
    for cohort in (zoned, dated):
        ax = plot_cohorts(
            to_backend(_calendar_cohorts(cohort)), x_axis="calendar", time_unit="month"
        )
        assert [text.get_text() for text in ax.get_yticklabels()] == ["2025-02"]
        plt.close("all")


def test_plot_cohorts_calendar_fills_skipped_periods() -> None:
    data = _calendar_cohorts(pd.to_datetime(["2025-01-01", "2025-04-01"]))

    ax = plot_cohorts(data, x_axis="calendar", time_unit="month")

    assert [text.get_text() for text in ax.get_xticklabels()] == [
        "2025-01",
        "2025-02",
        "2025-03",
        "2025-04",
        "2025-05",
    ]
    plt.close("all")


def test_plot_cohorts_calendar_week_start() -> None:
    data = _calendar_cohorts(pd.to_datetime(["2025-01-05"]))

    ax = plot_cohorts(data, x_axis="calendar", time_unit="week", week_start="sunday")

    assert ax.get_yticklabels()[0].get_text() == "2025-01-05/2025-01-11"
    plt.close("all")


def test_plot_transaction_cohorts_large_tables_fill_the_axes(cdnow_trans) -> None:
    ax = plot_transaction_cohorts(cdnow_trans, "id", "date")

    # hundreds of daily columns: no square strip, no grid lines over the cells
    assert ax.get_aspect() == "auto"
    assert ax.collections[0].get_linewidths()[0] == 0
    ticks = ax.collections[0].colorbar.get_ticks()
    np.testing.assert_array_equal(ticks, np.round(ticks))
    plt.close("all")


def test_plot_cohorts_tall_table_is_not_widened() -> None:
    data = pd.DataFrame(
        {
            "cohort": np.repeat([f"segment {i:02d}" for i in range(20)], 2),
            "recency": [1, 5] * 20,
            "T": [5] * 40,
        }
    )

    ax = plot_cohorts(data)

    # square cells are already as tall as the axes allow, so a wider figure adds nothing
    assert ax.figure.get_size_inches()[0] == plt.rcParams["figure.figsize"][0]
    plt.close("all")


def test_plot_cohorts_ignores_missing_T() -> None:
    data = pd.DataFrame({"recency": [1, 0, 1], "T": [3, 2, np.nan]})

    ax = plot_cohorts(data)

    assert [text.get_text() for text in ax.get_yticklabels()] == ["0", "1"]
    plt.close("all")


def test_plot_cohorts_time_unit_groups_dates_on_age_axis() -> None:
    data = pd.DataFrame(
        {
            "cohort": pd.to_datetime(["2025-01-03", "2025-01-20", "2025-02-07"]),
            "recency": [2, 1, 1],
            "T": [3, 3, 2],
        }
    )

    ax = plot_cohorts(data, time_unit="month")

    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "2025-01",
        "2025-02",
    ]
    plt.close("all")


def test_plot_cohorts_calendar_accepts_period_cohorts() -> None:
    data = _calendar_cohorts(pd.PeriodIndex(["2025-01", "2025-03"], freq="M"))

    ax = plot_cohorts(data, x_axis="calendar", time_unit="month")

    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "2025-01",
        "2025-03",
    ]
    plt.close("all")


def test_plot_cohorts_integer_fmt_with_empty_cells() -> None:
    data = pd.DataFrame(
        {"cohort": ["A", "A", "B"], "recency": [1, 2, 1], "T": [3, 3, 2]}
    )

    ax = plot_cohorts(data, fmt="d")

    assert [text.get_text() for text in ax.texts] == ["2", "1", "0", "1", "0"]
    plt.close("all")


def test_plot_cohorts_on_subfigure_keeps_caller_text(sbg_cohort_data) -> None:
    fig = plt.figure()
    ax = fig.subfigures(1, 2)[0].subplots()
    note = ax.text(0, 0, "note", fontsize=20)

    plot_cohorts(sbg_cohort_data, ax=ax)

    assert note.get_fontsize() == 20
    # arviz-darkgrid and similar styles would draw a grid through the empty cells
    assert not any(line.get_visible() for line in ax.get_xgridlines())
    plt.close("all")


def test_plot_cohorts_skips_nan_T_in_polars() -> None:
    pl = pytest.importorskip("polars")
    data = pl.DataFrame({"recency": [1.0, 0.0, 1.0], "T": [3.0, 2.0, float("nan")]})

    ax = plot_cohorts(data)

    assert [text.get_text() for text in ax.get_yticklabels()] == ["0", "1"]
    plt.close("all")


def test_plot_cohorts_tall_table_not_widened_without_square_cells() -> None:
    data = pd.DataFrame(
        {
            "cohort": np.repeat([f"segment {i:02d}" for i in range(40)], 2),
            "recency": [1, 5] * 40,
            "T": [5] * 80,
        }
    )

    ax = plot_cohorts(data, square=False, annot=True)

    # the cells are short, not narrow; a wider figure would not enlarge the labels
    assert ax.figure.get_size_inches()[0] == plt.rcParams["figure.figsize"][0]
    plt.close("all")
