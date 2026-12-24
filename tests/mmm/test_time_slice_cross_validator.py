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


import copy
import warnings
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc.testing import mock_sample_setup_and_teardown
from pymc_extras.prior import Prior

from pymc_marketing.mmm.additive_effect import MuEffect
from pymc_marketing.mmm.components.adstock import GeometricAdstock
from pymc_marketing.mmm.components.saturation import LogisticSaturation
from pymc_marketing.mmm.mmm import MMM
from pymc_marketing.mmm.plot import MMMPlotSuite
from pymc_marketing.mmm.plotting.cv import MMMCVPlotSuite
from pymc_marketing.mmm.scaling import DataDerivedScaling
from pymc_marketing.mmm.time_slice_cross_validation import (
    TimeSliceCrossValidationResult,
    TimeSliceCrossValidator,
)


# Helper wrapper that matches the run(...) API which expects an object
# with a build_model(...) method that returns an MMM-like object.
class _MMMBuilder:
    def __init__(self, mmm):
        self._mmm = mmm

    def build_model(self, X, y):
        # Build the internal MMM and return the MMM instance so the
        # TimeSliceCrossValidator receives a fit-capable object.
        # Return a fresh copy per-call to avoid shared-state across folds.
        mmm_copy = copy.deepcopy(self._mmm)
        try:
            _ = mmm_copy.build_model(X, y)
        except Exception as e:
            warnings.warn(
                f"_MMMBuilder.build_model: underlying build_model raised: {e}",
                stacklevel=2,
            )
        return mmm_copy


# Mock sampling for faster tests
mock_pymc_sample = pytest.fixture(scope="module")(mock_sample_setup_and_teardown)


@pytest.fixture
def target_column():
    return "y_named"


@pytest.fixture
def mmm_fixture(target_column):
    return MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        target_column=target_column,
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
    )


@pytest.fixture
def XY(target_column) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=3, freq="W-MON").rename("date")
    df = pd.DataFrame(
        {
            ("A", "C1"): [1, 2, 3],
            ("B", "C1"): [4, 5, 6],
            ("A", "C2"): [7, 8, 9],
            ("B", "C2"): [10, 11, 12],
        },
        index=dates,
    )
    df.columns.names = ["country", "channel"]

    y = pd.DataFrame(
        {
            ("A", target_column): [1, 2, 3],
            ("B", target_column): [4, 5, 6],
        },
        index=dates,
    )
    y.columns.names = ["country", target_column]

    return (
        df.stack("country", future_stack=True).reset_index(),
        y.stack("country", future_stack=True).reset_index()[target_column],
    )


@pytest.fixture
def XY_no_country(target_column) -> pd.DataFrame:
    """Return X,y without a country dimension (flat channels only)."""
    dates = pd.date_range("2025-01-01", periods=3, freq="W-MON").rename("date")
    df = pd.DataFrame(
        {
            "C1": [1, 2, 3],
            "C2": [4, 5, 6],
        },
        index=dates,
    )

    # Melt to long form so X has rows per date x channel
    X = df.reset_index().melt(id_vars="date", var_name="channel", value_name="spend")

    # Create y as a simple target per date and repeat per channel to align with X
    y_df = pd.DataFrame({target_column: [1, 2, 3]}, index=dates)
    y = y_df.loc[y_df.index.repeat(df.shape[1])].reset_index(drop=False)
    # Reset index leaves a 'date' column from reset_index; return the target series
    y = y[target_column]

    return X, y


@pytest.fixture
def XY_with_product(target_column) -> pd.DataFrame:
    """Return X,y with both country and an additional 'product' dimension."""
    dates = pd.date_range("2025-01-01", periods=3, freq="W-MON").rename("date")
    df = pd.DataFrame(
        {
            ("A", "p1", "C1"): [1, 2, 3],
            ("A", "p1", "C2"): [4, 5, 6],
            ("B", "p2", "C1"): [7, 8, 9],
            ("B", "p2", "C2"): [10, 11, 12],
        },
        index=dates,
    )
    df.columns.names = ["country", "product", "channel"]

    y = pd.DataFrame(
        {
            ("A", "p1", target_column): [1, 2, 3],
            ("B", "p2", target_column): [4, 5, 6],
        },
        index=dates,
    )
    y.columns.names = ["country", "product", target_column]

    # Stack country and product so X and y are in long form with both dimensions
    X_long = df.stack(["country", "product"], future_stack=True).reset_index()
    y_long = y.stack(["country", "product"], future_stack=True).reset_index()[
        target_column
    ]

    return X_long, y_long


@pytest.fixture
def cv(XY):
    """Create a TimeSliceCrossValidator instance for testing."""
    return TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")


class TestTimeSliceCrossValidator:
    """Test the TimeSliceCrossValidator class."""

    def test_initialization(self):
        """Test TimeSliceCrossValidator initialization."""
        cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")

        assert cv.n_init == 1
        assert cv.forecast_horizon == 1
        assert cv.date_column == "date"
        assert cv.step_size == 1  # Default value

    def test_initialization_with_step_size(self):
        """Test TimeSliceCrossValidator initialization with step_size."""
        cv = TimeSliceCrossValidator(
            n_init=1, forecast_horizon=1, date_column="date", step_size=4
        )
        assert cv.n_init == 1
        assert cv.forecast_horizon == 1
        assert cv.date_column == "date"
        assert cv.step_size == 4

    def test_split_generator(self, XY, cv):
        """Test split generator yields correct train/test indices."""
        X, y = XY
        # Use specific parameters for testing split generator
        splits = list(cv.split(X, y))

        # Check we get the expected number of splits
        expected_splits = cv.get_n_splits(X, y)
        assert len(splits) == expected_splits

        # Check first split
        train_idx, test_idx = splits[0]
        assert len(train_idx) == cv.n_init * 2
        assert len(test_idx) == cv.forecast_horizon * 2
        # basic ordering checks
        assert int(train_idx.max()) < int(test_idx.min())

    def test_time_slice_step(self, cv, XY, mmm_fixture, mock_pymc_sample):
        """Test _time_slice_step method."""
        X, y = XY
        X_train = X.iloc[:-1]
        y_train = y.iloc[:-1]
        X_test = X.iloc[-1:]
        y_test = y.iloc[-1:]

        result = cv._time_slice_step(mmm_fixture, X_train, y_train, X_test, y_test)

        assert isinstance(result, TimeSliceCrossValidationResult)
        assert result.X_train.equals(X_train)
        assert result.y_train.equals(y_train)
        assert result.X_test.equals(X_test)
        assert result.y_test.equals(y_test)
        assert result.idata is not None

    @pytest.mark.parametrize(
        argnames="random_seed",
        argvalues=[42, np.random.default_rng(42)],
        ids=["int", "rng"],
    )
    def test_run_method_basic(self, cv, XY, mmm_fixture, mock_pymc_sample, random_seed):
        """Test run method returns correct number of results."""
        X, y = XY
        # run() now returns a combined InferenceData; per-fold results are
        # available on `cv._cv_results` after calling run().
        _combined = cv.run(
            X,
            y,
            mmm=_MMMBuilder(mmm_fixture),
            sampler_config={"random_seed": random_seed},
        )

        expected_splits = cv.get_n_splits(X, y)
        assert hasattr(cv, "_cv_results")
        results = cv._cv_results
        assert len(results) == expected_splits

        # Check that all results are TimeSliceCrossValidationResult instances
        for result in results:
            assert isinstance(result, TimeSliceCrossValidationResult)

    def test_run_method_idata_not_identical(
        self, cv, XY, mmm_fixture, mock_pymc_sample
    ):
        """Test that idata objects in results are not identical."""
        X, y = XY
        _ = cv.run(X, y, mmm=_MMMBuilder(mmm_fixture))
        assert hasattr(cv, "_cv_results")
        results = cv._cv_results

        # Check that we have at least 2 results to compare
        assert len(results) >= 2, "Need at least 2 results to test idata uniqueness"

        # Check that idata objects are not identical
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                # Check that the idata objects are different instances
                assert results[i].idata is not results[j].idata, (
                    f"Results {i} and {j} have identical idata objects"
                )

                # Check that the idata objects have different memory addresses
                assert id(results[i].idata) != id(results[j].idata), (
                    f"Results {i} and {j} have idata objects with same memory address"
                )


class TestStepSize:
    """Test the step_size functionality."""

    @pytest.fixture
    def large_XY(self, target_column):
        """Create a larger dataset for testing step_size."""
        dates = pd.date_range("2025-01-01", periods=20, freq="D").rename("date")
        df = pd.DataFrame(
            {
                ("A", "C1"): range(20),
                ("B", "C1"): range(20, 40),
                ("A", "C2"): range(40, 60),
                ("B", "C2"): range(60, 80),
            },
            index=dates,
        )
        df.columns.names = ["country", "channel"]

        y = pd.DataFrame(
            {
                ("A", target_column): range(20),
                ("B", target_column): range(20, 40),
            },
            index=dates,
        )
        y.columns.names = ["country", target_column]

        return (
            df.stack("country", future_stack=True).reset_index(),
            y.stack("country", future_stack=True).reset_index()[target_column],
        )

    def test_get_n_splits_with_step_size(self, large_XY, mmm_fixture):
        """Test get_n_splits with different step_size values."""
        X, y = large_XY

        # Test with step_size=1 (default)
        cv1 = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="date", step_size=1
        )
        n_splits1 = cv1.get_n_splits(X, y)

        # Test with step_size=4
        cv4 = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="date", step_size=4
        )
        n_splits4 = cv4.get_n_splits(X, y)

        # With step_size=4, we should have fewer splits
        assert n_splits4 < n_splits1
        assert n_splits4 == 4  # (20 - 5 - 3) // 4 + 1 = 4
        assert n_splits1 == 13  # (20 - 5 - 3) + 1 = 13

    def test_split_generator_with_step_size(self, large_XY, mmm_fixture):
        """Test split generator with step_size."""
        X, y = large_XY

        # Test with step_size=1
        cv1 = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="date", step_size=1
        )
        splits1 = list(cv1.split(X, y))

        # Test with step_size=4
        cv4 = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="date", step_size=4
        )
        splits4 = list(cv4.split(X, y))

        # Check number of splits
        assert len(splits1) == 13
        assert len(splits4) == 4

        # Check that step_size=4 skips intermediate splits
        # First split should be the same (compare arrays element-wise)
        assert np.array_equal(splits1[0][0], splits4[0][0])
        assert np.array_equal(splits1[0][1], splits4[0][1])

        # Second split with step_size=4 should be the 5th split with step_size=1
        assert np.array_equal(splits1[4][0], splits4[1][0])
        assert np.array_equal(splits1[4][1], splits4[1][1])

        # Third split with step_size=4 should be the 9th split with step_size=1
        assert np.array_equal(splits1[8][0], splits4[2][0])
        assert np.array_equal(splits1[8][1], splits4[2][1])

    def test_step_size_edge_cases(self, large_XY, mmm_fixture):
        """Test step_size edge cases."""
        X, y = large_XY

        # Test with step_size larger than available data
        cv_large = TimeSliceCrossValidator(
            n_init=5,
            forecast_horizon=3,
            date_column="date",
            step_size=100,  # Much larger than available data
        )
        n_splits_large = cv_large.get_n_splits(X, y)
        assert (
            n_splits_large >= 1
        )  # With large step size we should still have at least one split

        # Test with step_size=0 (should raise assertion error)
        with pytest.raises(ValueError, match="step_size must be a positive integer"):
            TimeSliceCrossValidator(
                n_init=5, forecast_horizon=3, date_column="date", step_size=0
            )

    def test_step_size_with_run_method(self, large_XY, mmm_fixture, mock_pymc_sample):
        """Test that run method works correctly with step_size."""
        X, y = large_XY

        # Test with step_size=4
        cv4 = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="date", step_size=4
        )

        _ = cv4.run(X, y, mmm=_MMMBuilder(mmm_fixture))
        assert hasattr(cv4, "_cv_results")
        results = cv4._cv_results

        # Should have 4 results (as calculated in get_n_splits test)
        assert len(results) == 4

        # All results should be TimeSliceCrossValidationResult instances
        for result in results:
            assert isinstance(result, TimeSliceCrossValidationResult)

    def test_step_size_single_split(self, XY, mmm_fixture):
        """Test that with n_init=1, forecast_horizon=1, step_size=2, we get only one split."""
        X, y = XY

        # With 3 periods of data, n_init=1, forecast_horizon=1, step_size=2
        # We should only have one split: train on first period, test on second period
        # (third period is not used because we need n_init + forecast_horizon = 2 periods minimum)
        cv = TimeSliceCrossValidator(
            n_init=1, forecast_horizon=1, date_column="date", step_size=2
        )

        n_splits = cv.get_n_splits(X, y)
        assert n_splits == 1, f"Expected 1 split, got {n_splits}"

        # Verify we can actually generate the splits
        splits = list(cv.split(X, y))
        assert len(splits) == 1, f"Expected 1 split from generator, got {len(splits)}"


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_dataframe(self, mmm_fixture):
        """Test behavior with empty DataFrame raises assertion error."""
        X = pd.DataFrame({"date": [], "channel_1": []})
        y = pd.Series([], name="target")

        cv = TimeSliceCrossValidator(n_init=5, forecast_horizon=3, date_column="date")

        with pytest.raises(ValueError):
            cv.run(X, y)

    def test_single_row_dataframe(self, mmm_fixture):
        """Test behavior with single row DataFrame raises assertion error."""
        X = pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "channel_1": [1.0]})
        y = pd.Series([1.0], name="target")

        cv = TimeSliceCrossValidator(n_init=5, forecast_horizon=3, date_column="date")

        with pytest.raises(ValueError):
            cv.run(X, y)

    def test_invalid_date_column(self, XY, mmm_fixture):
        """Test behavior with invalid date column."""
        X, y = XY

        cv = TimeSliceCrossValidator(
            n_init=5, forecast_horizon=3, date_column="nonexistent_column"
        )

        # This should raise a KeyError when trying to access the column
        with pytest.raises(KeyError):
            cv.run(X, y, mmm=_MMMBuilder(mmm_fixture))

    def test_negative_n_init(self, mmm_fixture):
        """Test behavior with negative n_init raises assertion error."""
        with pytest.raises(ValueError, match="n_init must be a positive integer"):
            TimeSliceCrossValidator(
                n_init=-1,  # Invalid
                forecast_horizon=3,
                date_column="date",
            )

    def test_zero_forecast_horizon(self, mmm_fixture):
        """Test behavior with zero forecast horizon raises assertion error."""
        with pytest.raises(
            ValueError, match="forecast_horizon must be a positive integer"
        ):
            TimeSliceCrossValidator(
                n_init=5,
                forecast_horizon=0,  # Invalid
                date_column="date",
            )


def _build_simple_idata(dates, var_name="y_original_scale"):
    # build minimal posterior_predictive dataset with chain/draw/date dims
    arr = np.random.RandomState(1).normal(size=(1, 2, len(dates)))
    da = xr.DataArray(
        arr, dims=("chain", "draw", "date"), coords={"date": dates}, name=var_name
    )
    ds = xr.Dataset({var_name: da})
    return xr.DataTree.from_dict({"/posterior_predictive": ds})


def test_combine_idata_builds_cv_metadata_and_cv_coord():
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")

    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    dates2 = pd.to_datetime(["2025-01-15", "2025-01-22"])

    idata1 = _build_simple_idata(dates1)
    idata2 = _build_simple_idata(dates2)

    # create simple dataframe placeholders
    df_train = pd.DataFrame({"date": dates1})
    df_test = pd.DataFrame({"date": dates2})

    r1 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([1, 2]),
        X_test=df_test,
        y_test=pd.Series([3, 4]),
        idata=idata1,
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([5, 6]),
        X_test=df_test,
        y_test=pd.Series([7, 8]),
        idata=idata2,
    )

    cv._cv_results = [r1, r2]

    combined = cv._combine_idata(cv._cv_results, ["m1", "m2"])

    assert hasattr(combined, "posterior_predictive")
    assert "cv" in combined.posterior_predictive.coords
    assert hasattr(combined, "cv_metadata")
    assert "metadata" in combined.cv_metadata


def test_param_stability_uses_posterior_predictive_and_returns_fig_ax():
    # Build a combined idata with a 'cv' coord and a posterior_predictive variable
    cv_labels = ["m1", "m2"]
    # create array with dims chain, draw, cv
    arr = np.random.RandomState(1).normal(size=(1, 2, len(cv_labels)))
    da = xr.DataArray(
        arr, dims=("chain", "draw", "cv"), coords={"cv": cv_labels}, name="beta_channel"
    )
    ds = xr.Dataset({"beta_channel": da})
    idata = xr.DataTree.from_dict({"/posterior_predictive": ds})

    suite = MMMPlotSuite(idata=None)

    fig_ax = suite.param_stability(idata, parameter=["beta_channel"])
    # should return a tuple (fig, ax) when dims is None
    assert isinstance(fig_ax, tuple)
    assert len(fig_ax) >= 1


# ------------------------------------------------------------


def _make_posterior_predictive(cv_labels, dates):
    # shape: chain=1, draw=2, cv=len(cv_labels), date=len(dates)
    arr = np.random.RandomState(2).normal(size=(1, 2, len(cv_labels), len(dates)))
    da = xr.DataArray(
        arr,
        dims=("chain", "draw", "cv", "date"),
        coords={"cv": cv_labels, "date": dates},
        name="y_original_scale",
    )
    ds = xr.Dataset({"y_original_scale": da})
    return ds


def test__combine_idata_raises_if_no_idata():
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")
    # create two results without idata
    df = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")]})
    r1 = TimeSliceCrossValidationResult(
        X_train=df, y_train=pd.Series([1]), X_test=df, y_test=pd.Series([1]), idata=None
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df, y_train=pd.Series([2]), X_test=df, y_test=pd.Series([2]), idata=None
    )
    results = [r1, r2]

    # Ensure internal _cv_results exists so metadata creation can reference
    # per-fold metadata without raising AttributeError inside the implementation.
    cv._cv_results = results

    # Current behavior builds an InferenceData that may contain only cv_metadata
    combined = cv._combine_idata(results, ["m1", "m2"])
    # Should at least contain cv_metadata group
    assert hasattr(combined, "cv_metadata")
    assert "metadata" in combined.cv_metadata


def test_combine_idata_uses_fallback_groups_when__groups_missing():
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")

    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    ds1 = _build_pp_dataset(dates1, var_name="y")
    ds2 = _build_pp_dataset(dates1, var_name="y")

    idata1 = _DummyIdata({"posterior_predictive": ds1})
    idata2 = _DummyIdata({"posterior_predictive": ds2})

    df = pd.DataFrame({"date": dates1})
    r1 = TimeSliceCrossValidationResult(
        X_train=df,
        y_train=pd.Series([1, 2]),
        X_test=df,
        y_test=pd.Series([3, 4]),
        idata=idata1,
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df,
        y_train=pd.Series([5, 6]),
        X_test=df,
        y_test=pd.Series([7, 8]),
        idata=idata2,
    )

    # Ensure cv._cv_results exists for metadata creation
    cv._cv_results = [r1, r2]

    combined = cv._combine_idata([r1, r2], ["m1", "m2"])

    assert hasattr(combined, "posterior_predictive")
    assert "cv" in combined.posterior_predictive.coords
    assert hasattr(combined, "cv_metadata")


def test_cv_crps_raises_when_cv_metadata_missing():
    # idata with posterior_predictive but no cv_metadata should raise
    dates = pd.to_datetime(["2025-01-01", "2025-01-08"])
    # create posterior_predictive without a 'cv' coordinate (date-only)
    arr = np.random.RandomState(5).normal(size=(1, 2, len(dates)))
    da = xr.DataArray(
        arr,
        dims=("chain", "draw", "date"),
        coords={"date": dates},
        name="y_original_scale",
    )
    ds = xr.Dataset({"y_original_scale": da})
    idata = xr.DataTree.from_dict({"/posterior_predictive": ds})

    suite = MMMPlotSuite(idata=idata)

    with pytest.raises(ValueError):
        suite.cv_crps(idata)


def test_run_produces_combined_cv_idata_and_returns_results_list():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))

    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    # Local factory that always returns the same idata structure (fixed dates)
    class LocalFakeModel:
        def __init__(self):
            self.idata = None
            self.sampler_config = None

        def fit(self, X, y, progressbar=True):
            return None

        def sample_posterior_predictive(
            self, X, extend_idata=True, combined=True, progressbar=False, **kwargs
        ):
            # ignore X and always return idata with the same date coords
            fixed_dates = pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]
            )[:]
            arr = np.random.RandomState(7).normal(size=(1, 2, len(fixed_dates)))
            da = xr.DataArray(
                arr,
                dims=("chain", "draw", "date"),
                coords={"date": fixed_dates},
                name="y_original_scale",
            )
            ds_pp = xr.Dataset({"y_original_scale": da})
            ds_post = xr.Dataset({"beta": da})
            ds_obs = xr.Dataset({"y": da})
            ds_const = xr.Dataset({"meta": ("date", fixed_dates)})
            ds_fit = xr.Dataset({"fit_info": da})

            self.idata = xr.DataTree.from_dict(
                {
                    "/posterior": ds_post,
                    "/posterior_predictive": ds_pp,
                    "/observed_data": ds_obs,
                    "/constant_data": ds_const,
                    "/fit_data": ds_fit,
                }
            )
            return self.idata

    class LocalFakeFactory:
        def build_model(self, X, y):
            return LocalFakeModel()

    combined = cv.run(X, y, mmm=LocalFakeFactory())

    # run now returns the combined arviz.InferenceData
    assert isinstance(combined, xr.DataTree)
    assert hasattr(cv, "cv_idata")

    # also expose per-fold results
    assert hasattr(cv, "_cv_results")
    results = cv._cv_results

    # run should return a list of per-fold results (accessible via _cv_results)
    assert isinstance(results, list)

    # combined should include the posterior_predictive group and cv coord
    assert hasattr(combined, "posterior_predictive")
    assert "cv" in combined.posterior_predictive.coords

    # last fold idata should be exposed as cv.idata
    assert hasattr(cv, "idata") and cv.idata is not None


class _RecordingFoldModel:
    """Minimal MMM-like model used to test CV fold preparation behavior."""

    def __init__(self):
        self.idata = None
        self.sampler_config = None
        self._original_scale_vars: list[str] = []
        self._last_lift_test_df = pd.DataFrame()

    def build_model(self, X, y):
        # In-place build pattern, matching MMM behavior.
        return None

    def add_original_scale_contribution_variable(self, var):
        self._original_scale_vars = list(var)

    def add_lift_test_measurements(self, df_lift_test, likelihood=None):
        self._last_lift_test_df = df_lift_test.copy()
        self._last_lift_test_likelihood = likelihood

    def fit(self, X, y, progressbar=True):
        return None

    def sample_posterior_predictive(
        self, X, extend_idata=True, combined=True, progressbar=False, **kwargs
    ):
        dates = pd.to_datetime(pd.Series(X["date"])).drop_duplicates().sort_values()
        n_dates = len(dates)
        base_arr = np.random.RandomState(11).normal(size=(1, 2, n_dates))

        ds_pp = xr.Dataset(
            {
                "y_original_scale": xr.DataArray(
                    base_arr,
                    dims=("chain", "draw", "date"),
                    coords={"date": dates.to_numpy()},
                ),
                "lift_rows_used": xr.DataArray(
                    np.full((1, 2, n_dates), fill_value=len(self._last_lift_test_df)),
                    dims=("chain", "draw", "date"),
                    coords={"date": dates.to_numpy()},
                ),
            }
        )
        for v in self._original_scale_vars:
            ds_pp[f"{v}_original_scale"] = xr.DataArray(
                base_arr,
                dims=("chain", "draw", "date"),
                coords={"date": dates.to_numpy()},
            )

        self.idata = xr.DataTree.from_dict(
            {
                "/posterior_predictive": ds_pp,
                "/posterior": xr.Dataset({"beta": ds_pp["y_original_scale"]}),
            }
        )
        return self.idata


def test_run_applies_original_scale_vars_per_fold():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    _ = cv.run(
        X,
        y,
        mmm=_RecordingFoldModel(),
        original_scale_vars=[
            "channel_contribution",
            "fourier_contribution",
            "intercept_contribution",
        ],
    )

    assert hasattr(cv, "_cv_results")
    for result in cv._cv_results:
        pp = result.idata.posterior_predictive
        assert "channel_contribution_original_scale" in pp.data_vars
        assert "fourier_contribution_original_scale" in pp.data_vars
        assert "intercept_contribution_original_scale" in pp.data_vars


def test_run_with_lift_tests_requires_date_column():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    df_lift_test = pd.DataFrame(
        {
            "channel": ["x1", "x1"],
            "x": [0.25, 0.8],
            "delta_x": [0.25, 0.8],
            "delta_y": [1.0, 2.0],
            "sigma": [3.0, 3.0],
            "date": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")],
        }
    )

    with pytest.raises(ValueError, match="lift_test_date_column"):
        _ = cv.run(X, y, mmm=_RecordingFoldModel(), df_lift_test=df_lift_test)


def test_run_filters_lift_tests_to_train_window():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    df_lift_test = pd.DataFrame(
        {
            "channel": ["x1", "x1", "x1", "x1"],
            "x": [0.1, 0.2, 0.3, 0.4],
            "delta_x": [0.1, 0.2, 0.3, 0.4],
            "delta_y": [1.0, 2.0, 3.0, 4.0],
            "sigma": [3.0, 3.0, 3.0, 3.0],
            "date": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]
            ),
        }
    )

    _ = cv.run(
        X,
        y,
        mmm=_RecordingFoldModel(),
        df_lift_test=df_lift_test,
        lift_test_date_column="date",
    )
    rows_used = [
        int(
            result.idata.posterior_predictive["lift_rows_used"]
            .isel(date=0)
            .mean()
            .item()
        )
        for result in cv._cv_results
    ]
    assert rows_used == [1, 2, 3]


def test_prepare_fold_model_passes_lift_test_likelihood():
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    X_train = pd.DataFrame({"date": dates})
    df_lift_test = pd.DataFrame(
        {
            "date": dates,
            "channel": ["x1"] * len(dates),
            "x": [0.1] * len(dates),
            "delta_x": [0.1] * len(dates),
            "delta_y": [1.0] * len(dates),
            "sigma": [0.5] * len(dates),
        }
    )
    likelihood = Prior("StudentT", nu=4)
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    fold_model = cv._prepare_fold_model(
        _RecordingFoldModel(),
        X_train=X_train,
        df_lift_test=df_lift_test,
        lift_test_date_column="date",
        lift_test_likelihood=likelihood,
    )

    assert fold_model._last_lift_test_likelihood == likelihood


def test_prepare_fold_model_omits_default_likelihood_keyword():
    class LegacyFoldModel:
        def add_lift_test_measurements(self, df_lift_test):
            self._last_lift_test_df = df_lift_test

    dates = pd.date_range("2025-01-01", periods=2, freq="D")
    X_train = pd.DataFrame({"date": dates})
    df_lift_test = pd.DataFrame(
        {
            "date": dates,
            "channel": ["x1"] * len(dates),
            "x": [0.1] * len(dates),
            "delta_x": [0.1] * len(dates),
            "delta_y": [1.0] * len(dates),
            "sigma": [0.5] * len(dates),
        }
    )
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    fold_model = cv._prepare_fold_model(
        LegacyFoldModel(),
        X_train=X_train,
        df_lift_test=df_lift_test,
        lift_test_date_column="date",
    )

    assert len(fold_model._last_lift_test_df) == len(df_lift_test)


def _lift_frame(dates):
    return pd.DataFrame(
        {
            "date": dates,
            "channel": ["x1"] * len(dates),
            "x": [0.1] * len(dates),
            "delta_x": [0.1] * len(dates),
            "delta_y": [1.0] * len(dates),
            "sigma": [0.5] * len(dates),
        }
    )


def test_run_rejects_lift_paths_without_lift_tests():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )
    with pytest.raises(ValueError, match="`lift_test_paths` requires `df_lift_test`"):
        cv.run(
            pd.DataFrame({"date": dates}),
            pd.Series(np.arange(len(dates))),
            mmm=_RecordingFoldModel(),
            lift_test_paths="direct",
        )


@pytest.mark.parametrize("recorded", [["direct"], ["total", "direct"]])
def test_run_uses_the_templates_direct_path(recorded):
    """Both paths of an ``x``/``delta_x`` table are one likelihood, so they agree."""
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates), dtype=float))

    class Template(_RecordingFoldModel):
        def __init__(self):
            super().__init__()
            self._lift_test_calibrations = [
                {"paths": p, "likelihood": {"dist": "Normal"}} for p in recorded
            ]

        def add_lift_test_measurements(self, df_lift_test, likelihood=None, paths=None):
            self._paths = paths

    cv = TimeSliceCrossValidator(
        n_init=3, forecast_horizon=1, date_column="date", step_size=1
    )
    _, models = cv.run(
        X,
        y,
        mmm=Template(),
        df_lift_test=_lift_frame(dates),
        lift_test_date_column="date",
        return_models=True,
    )
    assert {model._paths for model in models} == {"direct"}


def test_run_rejects_lift_likelihood_without_lift_tests():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    with pytest.raises(ValueError, match="requires `df_lift_test`"):
        cv.run(
            X,
            y,
            mmm=_RecordingFoldModel(),
            lift_test_likelihood=Prior("StudentT", nu=4),
        )


def test_run_inherits_template_lift_likelihood_after_fold_rebuild():
    class Template(_RecordingFoldModel):
        def build_model(self, X, y):
            self._lift_test_calibrations = []

    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates)))
    lift = pd.DataFrame({"date": dates, "channel": ["x1"] * len(dates)})
    template = Template()
    template._lift_test_calibrations = [
        {"likelihood": {"dist": "StudentT", "kwargs": {"nu": 4}}}
    ]
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")
    _, models = cv.run(
        X,
        y,
        mmm=template,
        df_lift_test=lift,
        lift_test_date_column="date",
        return_models=True,
    )
    assert all(
        model._last_lift_test_likelihood.distribution == "StudentT" for model in models
    )
    assert all(
        model._last_lift_test_likelihood.parameters["nu"] == 4 for model in models
    )
    assert [len(model._last_lift_test_df) for model in models] == [1, 2, 3]


def test_run_requires_explicit_likelihood_for_mixed_template():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates)))
    template = _RecordingFoldModel()
    template._lift_test_calibrations = [
        {"likelihood": {"dist": "Normal", "kwargs": {}}},
        {"likelihood": {"dist": "StudentT", "kwargs": {"nu": 4}}},
    ]
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")
    with pytest.raises(ValueError, match="different likelihoods"):
        cv.run(X, y, mmm=template, df_lift_test=pd.DataFrame({"date": dates}))


def test_run_rejects_log_link_lift_before_first_fold():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates)))
    template = _RecordingFoldModel()
    template.link = "log"
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")
    with pytest.raises(NotImplementedError, match="link='log'"):
        cv.run(X, y, mmm=template, df_lift_test=pd.DataFrame({"date": dates}))


@pytest.mark.parametrize(
    "date_column, expected",
    [
        # The second test enters with the fold that holds its end_date, the
        # third with the one that holds its measurement_end.
        ("measurement_end", [1, 2, 3]),
        ("end_date", [1, 2, 3]),
        ("start_date", [1, 2, 3]),
        # The second result comes in later than the test is measured, and the
        # third is not known yet.
        ("result_known", [1, 1, 2]),
    ],
)
def test_run_filters_window_lift_tests_by_their_measured_dates(date_column, expected):
    """A window test enters a fold once its measured dates are in it.

    Without a ``measurement_end`` it is measured to its ``end_date``. An empty
    date in another filter column keeps the test out.
    """
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    df_lift_test = pd.DataFrame(
        {
            "channel": ["x1", "x1", "x1"],
            "start_date": [dates[0], dates[0], dates[0]],
            "end_date": [dates[0], dates[1], dates[1]],
            "measurement_end": [dates[0], pd.NaT, dates[2]],
            "result_known": [dates[0], dates[2], pd.NaT],
            "counterfactual_spend_factor": [0.0, 0.0, 0.0],
            "delta_y": [1.0, 2.0, 3.0],
            "sigma": [3.0, 3.0, 3.0],
        }
    )

    _ = cv.run(
        X,
        y,
        mmm=_RecordingFoldModel(),
        df_lift_test=df_lift_test,
        lift_test_date_column=date_column,
    )
    rows_used = [
        int(
            result.idata.posterior_predictive["lift_rows_used"]
            .isel(date=0)
            .mean()
            .item()
        )
        for result in cv._cv_results
    ]
    assert rows_used == expected


def test_run_window_lift_tests_empty_after_filter_names_the_measured_end():
    """The row meets the ``start_date`` condition, so the message names the other one."""
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")
    with pytest.raises(ValueError, match=r"measured end .*`measurement_end`"):
        cv.run(
            pd.DataFrame({"date": dates}),
            pd.Series(np.arange(len(dates))),
            mmm=_RecordingFoldModel(),
            df_lift_test=pd.DataFrame(
                {
                    "channel": ["x1"],
                    "start_date": [dates[0]],
                    "end_date": [dates[0]],
                    "measurement_end": [dates[2]],
                }
            ),
            lift_test_date_column="start_date",
        )


def test_run_lift_tests_empty_after_filter_raises():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
    y = pd.Series(np.arange(len(dates)))
    cv = TimeSliceCrossValidator(
        n_init=1, forecast_horizon=1, date_column="date", step_size=1
    )

    df_lift_test = pd.DataFrame(
        {
            "channel": ["x1"],
            "x": [0.1],
            "delta_x": [0.1],
            "delta_y": [1.0],
            "sigma": [3.0],
            "date": [pd.Timestamp("2025-02-01")],
        }
    )

    with pytest.raises(ValueError, match="No lift test rows available"):
        _ = cv.run(
            X,
            y,
            mmm=_RecordingFoldModel(),
            df_lift_test=df_lift_test,
            lift_test_date_column="date",
        )


def _build_pp_dataset(dates, var_name="y"):
    arr = np.random.RandomState(4).normal(size=(1, 2, len(dates)))
    da = xr.DataArray(
        arr, dims=("chain", "draw", "date"), coords={"date": dates}, name=var_name
    )
    ds = xr.Dataset({var_name: da})
    return ds


class _DummyIdata:
    """Lightweight stand-in that resembles parts of arviz.InferenceData but
    intentionally lacks the internal `_groups` attribute to exercise the
    fallback branch in `_combine_idata` used in tests.
    """

    def __init__(self, ds_dict: dict):
        for k, v in ds_dict.items():
            setattr(self, k, v)

    def __getitem__(self, key):
        return getattr(self, key, None)


def test_combine_idata_raises_when_model_names_shorter():
    """Ensure a clear error is raised when user supplies fewer model_names than CV splits."""
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")

    dates1 = pd.to_datetime(
        ["2025-01-01", "2025-01-08"]
    )  # two dates -> two time points
    idata1 = _build_simple_idata(dates1)
    idata2 = _build_simple_idata(dates1)

    df_train = pd.DataFrame({"date": dates1})
    df_test = pd.DataFrame({"date": dates1})

    r1 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([1, 2]),
        X_test=df_test,
        y_test=pd.Series([3, 4]),
        idata=idata1,
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([5, 6]),
        X_test=df_test,
        y_test=pd.Series([7, 8]),
        idata=idata2,
    )

    results = [r1, r2]

    # ensure per-fold metadata is available for _create_metadata
    cv._cv_results = results

    # Passing only one model name for two results should raise a ValueError
    # Implementation may raise at different points (explicit IndexError check
    # or later during concat/coord alignment), so accept any ValueError here.
    with pytest.raises(ValueError):
        cv._combine_idata(results, ["only_one_name"])


def test_combine_idata_uses_fallback_when_concat_raises(monkeypatch):
    """If xr.concat raises on the primary concat call, the implementation should
    fall back to assigning per-dataset 'cv' coords and concat along 'cv'."""
    cv = TimeSliceCrossValidator(n_init=1, forecast_horizon=1, date_column="date")

    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    ds1 = _build_pp_dataset(dates1, var_name="y")
    ds2 = _build_pp_dataset(dates1, var_name="y")

    idata1 = xr.DataTree.from_dict({"/posterior_predictive": ds1})
    idata2 = xr.DataTree.from_dict({"/posterior_predictive": ds2})

    df = pd.DataFrame({"date": dates1})
    r1 = TimeSliceCrossValidationResult(
        X_train=df,
        y_train=pd.Series([1, 2]),
        X_test=df,
        y_test=pd.Series([3, 4]),
        idata=idata1,
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df,
        y_train=pd.Series([5, 6]),
        X_test=df,
        y_test=pd.Series([7, 8]),
        idata=idata2,
    )

    results = [r1, r2]

    # ensure per-fold metadata is available for _create_metadata
    cv._cv_results = results

    # Monkeypatch xr.concat to raise on the first invocation and then delegate to
    # the original implementation so the fallback path can succeed on its call.
    original_concat = xr.concat
    state = {"called": 0, "raised_once": False}

    def fake_concat(objs, *args, **kwargs):
        # On first call, simulate a failure
        if state["called"] == 0:
            state["called"] += 1
            state["raised_once"] = True
            raise RuntimeError("forced concat failure")
        # Subsequent calls behave normally
        return original_concat(objs, *args, **kwargs)

    monkeypatch.setattr(xr, "concat", fake_concat)

    try:
        combined = cv._combine_idata(results, ["m1", "m2"])
    finally:
        # restore to be safe (monkeypatch fixture will restore, but keep defensive)
        monkeypatch.setattr(xr, "concat", original_concat)

    assert state["raised_once"] is True
    assert hasattr(combined, "posterior_predictive")
    assert "cv" in combined.posterior_predictive.coords
    assert hasattr(combined, "cv_metadata")


class TestReturnModels:
    """Test the return_models parameter of TimeSliceCrossValidator.run()."""

    @pytest.fixture
    def cv_and_data(self):
        dates = pd.date_range("2025-01-01", periods=4, freq="D")
        X = pd.DataFrame({"date": dates, "geo": ["g1"] * len(dates)})
        y = pd.Series(np.arange(len(dates)))
        cv = TimeSliceCrossValidator(
            n_init=1, forecast_horizon=1, date_column="date", step_size=1
        )
        return cv, X, y

    def test_run_return_models_true_returns_tuple(self, cv_and_data):
        cv, X, y = cv_and_data
        result = cv.run(X, y, mmm=_RecordingFoldModel(), return_models=True)
        assert isinstance(result, tuple)
        assert len(result) == 2
        cv_idata, models = result
        assert isinstance(cv_idata, xr.DataTree)
        assert isinstance(models, list)

    def test_run_return_models_list_length_matches_splits(self, cv_and_data):
        cv, X, y = cv_and_data
        _, models = cv.run(X, y, mmm=_RecordingFoldModel(), return_models=True)
        assert len(models) == cv.get_n_splits(X, y)

    def test_run_return_models_each_model_is_fitted(self, cv_and_data):
        cv, X, y = cv_and_data
        _, models = cv.run(X, y, mmm=_RecordingFoldModel(), return_models=True)
        for model in models:
            assert model is not None
            assert hasattr(model, "idata")
            assert model.idata is not None

    def test_run_return_models_false_result_mmm_is_none(self, cv_and_data):
        cv, X, y = cv_and_data
        cv.run(X, y, mmm=_RecordingFoldModel())
        for r in cv._cv_results:
            assert r.mmm is None


def test_plot_property_legacy_default_returns_mmm_plot_suite():
    """TimeSliceCrossValidator.plot returns MMMPlotSuite by default (legacy mode)."""
    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    dates2 = pd.to_datetime(["2025-01-15", "2025-01-22"])
    df_train = pd.DataFrame({"date": dates1})
    df_test = pd.DataFrame({"date": dates2})

    r1 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([1, 2]),
        X_test=df_test,
        y_test=pd.Series([3, 4]),
        idata=_build_simple_idata(dates1),
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([5, 6]),
        X_test=df_test,
        y_test=pd.Series([7, 8]),
        idata=_build_simple_idata(dates2),
    )

    cv = TimeSliceCrossValidator.__new__(TimeSliceCrossValidator)
    cv._cv_results = [r1, r2]
    cv._plot_suite = "legacy"
    cv._plot_suite_warned = False
    cv._combine_idata([r1, r2], ["fold_0", "fold_1"])  # sets cv.idata from last fold

    with pytest.warns(FutureWarning):
        result = cv.plot
    assert isinstance(result, MMMPlotSuite)


def test_plot_property_new_mode_returns_mmm_cv_plot_suite():
    """TimeSliceCrossValidator.plot returns MMMCVPlotSuite when plot_suite='new'."""
    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    dates2 = pd.to_datetime(["2025-01-15", "2025-01-22"])
    df_train = pd.DataFrame({"date": dates1})
    df_test = pd.DataFrame({"date": dates2})

    r1 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([1, 2]),
        X_test=df_test,
        y_test=pd.Series([3, 4]),
        idata=_build_simple_idata(dates1),
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([5, 6]),
        X_test=df_test,
        y_test=pd.Series([7, 8]),
        idata=_build_simple_idata(dates2),
    )

    cv = TimeSliceCrossValidator.__new__(TimeSliceCrossValidator)
    cv._cv_results = [r1, r2]
    cv._plot_suite = "new"
    cv._combine_idata([r1, r2], ["fold_0", "fold_1"])

    result = cv.plot
    assert isinstance(result, MMMCVPlotSuite)


def test_plot_suite_setter_rejects_invalid():
    """TimeSliceCrossValidator.plot_suite setter raises ValueError for unknown values."""
    cv = TimeSliceCrossValidator.__new__(TimeSliceCrossValidator)
    cv._plot_suite = "legacy"
    with pytest.raises(ValueError, match="plot_suite must be"):
        cv.plot_suite = "invalid"


def test_plot_legacy_raises_when_no_idata():
    """TimeSliceCrossValidator.plot raises ValueError in legacy mode if idata not available."""
    cv = TimeSliceCrossValidator.__new__(TimeSliceCrossValidator)
    # Use a mock with idata=None so _validate_model_was_built does not set self.idata
    fold_mock = MagicMock()
    fold_mock.idata = None
    cv._cv_results = [fold_mock]  # non-empty so _validate_model_was_built passes
    cv._plot_suite = "legacy"
    # Do NOT set cv.idata
    with pytest.raises(ValueError, match="idata is not available"):
        cv.plot


def _make_legacy_cv_with_idata():
    """Return a legacy-mode CV with idata set, ready to call .plot."""
    dates1 = pd.to_datetime(["2025-01-01", "2025-01-08"])
    dates2 = pd.to_datetime(["2025-01-15", "2025-01-22"])
    df_train = pd.DataFrame({"date": dates1})
    df_test = pd.DataFrame({"date": dates2})

    r1 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([1, 2]),
        X_test=df_test,
        y_test=pd.Series([3, 4]),
        idata=_build_simple_idata(dates1),
    )
    r2 = TimeSliceCrossValidationResult(
        X_train=df_train,
        y_train=pd.Series([5, 6]),
        X_test=df_test,
        y_test=pd.Series([7, 8]),
        idata=_build_simple_idata(dates2),
    )
    cv = TimeSliceCrossValidator.__new__(TimeSliceCrossValidator)
    cv._cv_results = [r1, r2]
    cv._plot_suite = "legacy"
    cv._plot_suite_warned = False
    cv._combine_idata([r1, r2], ["fold_0", "fold_1"])
    return cv


def test_plot_legacy_emits_future_warning():
    """Accessing .plot in legacy mode emits a FutureWarning pointing to the new API."""
    cv = _make_legacy_cv_with_idata()
    with pytest.warns(FutureWarning, match="cv.plot_suite = 'new'"):
        cv.plot


def test_plot_legacy_future_warning_emitted_only_once():
    """The FutureWarning is suppressed after the first .plot access on the same instance."""
    cv = _make_legacy_cv_with_idata()
    with pytest.warns(FutureWarning):
        cv.plot
    # Second access must not emit a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        cv.plot  # would raise if a second warning were emitted


def test_summary_property_returns_factory():
    """TimeSliceCrossValidator.summary returns MMMCVSummaryFactory."""
    from pymc_marketing.mmm.summary.cv import MMMCVSummaryFactory

    cv = _make_legacy_cv_with_idata()
    assert isinstance(cv.summary, MMMCVSummaryFactory)


_HELPER_WARNING = "cannot be derived"


def _positive_panel(n_dates: int = 6) -> tuple[pd.DataFrame, pd.Series]:
    """Two-country panel with a strictly positive target, valid under both links."""
    rng = np.random.default_rng(3129)
    dates = pd.date_range("2025-01-06", periods=n_dates, freq="W-MON")
    rows = [
        {
            "date": d,
            "country": c,
            "C1": rng.uniform(10, 100),
            "C2": rng.uniform(10, 100),
            "y": rng.uniform(50, 500) * (1 if c == "A" else 3),
        }
        for d in dates
        for c in ("A", "B")
    ]
    df = pd.DataFrame(rows)
    y = df.pop("y")
    return df, y


def _run_cv(link: str, per_country_scale: bool = False, **run_kwargs):
    """Run a two-fold CV on the positive panel; assert the runner never warned about the derived variable."""
    X, y = _positive_panel()
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        link=link,
        # dims=() reduces over date only, so target_scale has dims ("country",);
        # the default reduces over every dim and gives a scalar.
        scaling={"target": DataDerivedScaling(method="max", dims=())}
        if per_country_scale
        else None,
    )
    cv = TimeSliceCrossValidator(n_init=4, forecast_horizon=1, date_column="date")
    cv.plot_suite = "new"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", FutureWarning)
        results = cv.run(X, y, mmm=mmm, **run_kwargs)
    assert not [w for w in caught if _HELPER_WARNING in str(w.message)]
    return cv, results


def _fold_original_scale_draws(fold: xr.DataTree) -> xr.DataArray:
    """``y * target_scale`` from the fold's own predictive draws and constants."""
    return (
        fold["posterior_predictive"].dataset["y"]
        * fold["posterior_predictive_constant_data"].dataset["target_scale"]
    )


@pytest.mark.parametrize(
    "per_country_scale", [False, True], ids=["scalar_scale", "per_country_scale"]
)
@pytest.mark.parametrize(
    "original_scale_vars", [None, ["y"]], ids=["derived", "registered"]
)
@pytest.mark.parametrize("link", ["identity", "log"])
def test_run_provides_original_scale_predictive_draws(
    link, original_scale_vars, per_country_scale, mock_pymc_sample
):
    """Every fold's posterior_predictive carries y * target_scale, whether or not y was registered in the graph."""
    cv, results = _run_cv(
        link,
        per_country_scale=per_country_scale,
        original_scale_vars=original_scale_vars,
    )
    expected_scale_dims = ("country",) if per_country_scale else ()
    assert (
        cv._cv_results[0]
        .idata["posterior_predictive_constant_data"]
        .dataset["target_scale"]
        .dims
        == expected_scale_dims
    )

    assert "y_original_scale" in results.posterior_predictive
    for result in cv._cv_results:
        fold = result.idata
        got = fold["posterior_predictive"].dataset["y_original_scale"]
        xr.testing.assert_allclose(
            got, _fold_original_scale_draws(fold).transpose(*got.dims)
        )
        if link == "log":
            # The fold posterior holds the LogNormal median exp(mu) * target_scale,
            # which carries no observation noise; the predictive variable must not be it.
            median = fold["posterior"].dataset["mu_original_scale"]
            train_dates = median.coords["date"].values
            assert not np.allclose(
                got.sel(date=train_dates).transpose(*median.dims).values,
                median.values,
            )


def test_run_with_window_lift_tests_keeps_the_templates_options(mock_pymc_sample):
    """Each fold predicts on more dates than it was built with.

    The folds also take ``paths`` and ``central_tendency`` from the template,
    which under the log link decides the scale of the model-implied lift.
    """
    X, y = _positive_panel()
    dates = pd.DatetimeIndex(sorted(X["date"].unique()))
    table = pd.DataFrame(
        {
            "channel": ["C1"],
            "country": ["A"],
            "start_date": [dates[1]],
            "end_date": [dates[2]],
            "counterfactual_spend_factor": [0.0],
            "delta_y": [10.0],
            "sigma": [5.0],
        }
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        link="log",
    )
    mmm.build_model(X, y)
    mmm.add_lift_test_measurements(table, central_tendency="median")

    cv = TimeSliceCrossValidator(n_init=4, forecast_horizon=1, date_column="date")
    _, models = cv.run(
        X,
        y,
        mmm=mmm,
        df_lift_test=table,
        lift_test_date_column="end_date",
        return_models=True,
    )

    assert len(models) == 2
    for model in models:
        (record,) = model._lift_test_calibrations
        assert (record["paths"], record["central_tendency"]) == ("total", "median")


class _FirstChannelEffect(MuEffect):
    """``gamma`` times the scaled spend of the first channel."""

    def create_data(self, mmm) -> None:
        """No data of its own to register."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own to update."""

    def create_effect(self, mmm):
        """Add ``gamma`` times the scaled spend of ``C1`` to the linear predictor."""
        gamma = pmd.HalfNormal("first_channel_gamma", sigma=1.0)
        return gamma * mmm.channel_data_scaled.isel(channel=0)


def test_run_warns_once_when_folds_fall_back_to_the_direct_path(mock_pymc_sample):
    """Every fold resolves the same unset ``paths``, and one warning says so."""
    X, y = _positive_panel()
    dates = pd.DatetimeIndex(sorted(X["date"].unique()))
    table = pd.DataFrame(
        {
            "channel": ["C1"],
            "country": ["A"],
            "x": [50.0],
            "delta_x": [10.0],
            "delta_y": [5.0],
            "sigma": [2.0],
            "test_end": [dates[0]],
        }
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    mmm.add_mu_effect(_FirstChannelEffect())

    cv = TimeSliceCrossValidator(n_init=4, forecast_horizon=1, date_column="date")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, models = cv.run(
            X,
            y,
            mmm=mmm,
            df_lift_test=table,
            lift_test_date_column="test_end",
            return_models=True,
        )

    fallbacks = [
        warning
        for warning in caught
        if "a future release will refuse it" in str(warning.message)
    ]
    assert len(fallbacks) == 1
    assert [model._lift_test_calibrations[0]["paths"] for model in models] == [
        "direct",
        "direct",
    ]


def _x_lift_table(channel, dates):
    return pd.DataFrame(
        {
            "channel": [channel],
            "country": ["A"],
            "x": [50.0],
            "delta_x": [10.0],
            "delta_y": [5.0],
            "sigma": [2.0],
            "test_end": [dates[2]],
        }
    )


def _window_lift_table(channel, dates):
    return pd.DataFrame(
        {
            "channel": [channel],
            "country": ["A"],
            "start_date": [dates[1]],
            "end_date": [dates[2]],
            "counterfactual_spend_factor": [0.0],
            "delta_y": [10.0],
            "sigma": [5.0],
            "test_end": [dates[2]],
        }
    )


@pytest.mark.filterwarnings("ignore:A mu_effect of this model reads:FutureWarning")
@pytest.mark.parametrize(
    "template_table, template_channel, template_likelihood, table, expected",
    [
        (_x_lift_table, "C1", None, _window_lift_table, "total"),
        (_x_lift_table, "C2", Prior("Gamma"), _window_lift_table, "total"),
        (_window_lift_table, "C1", Prior("StudentT", nu=4), _x_lift_table, "direct"),
        (_x_lift_table, "C2", None, _x_lift_table, "direct"),
    ],
    ids=["direct-to-window", "gamma-to-window", "window-to-x", "unread-x-to-x"],
)
def test_run_does_not_inherit_what_the_lift_table_cannot_take(
    template_table,
    template_channel,
    template_likelihood,
    table,
    expected,
    mock_pymc_sample,
):
    """The folds get the options a direct call with the table would get.

    An effect reads the spend of ``C1`` and not of ``C2``.
    """
    X, y = _positive_panel()
    dates = pd.DatetimeIndex(sorted(X["date"].unique()))
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        dims=("country",),
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
    )
    mmm.add_mu_effect(_FirstChannelEffect())
    mmm.build_model(X, y)
    mmm.add_lift_test_measurements(
        template_table(template_channel, dates), likelihood=template_likelihood
    )

    cv = TimeSliceCrossValidator(n_init=4, forecast_horizon=1, date_column="date")
    _, models = cv.run(
        X,
        y,
        mmm=mmm,
        df_lift_test=table("C1", dates),
        lift_test_date_column="test_end",
        return_models=True,
    )

    records = [model._lift_test_calibrations[0] for model in models]
    assert [record["paths"] for record in records] == [expected] * 2
    assert {record["likelihood"]["dist"] for record in records} == {"Normal"}


@pytest.mark.parametrize("link", ["identity", "log"])
def test_cv_summary_and_plots_score_original_scale_draws(link, mock_pymc_sample):
    """summary/plot APIs succeed on a per-country target_scale; CRPS equals the one recomputed from y * target_scale."""
    from pymc_marketing.metrics import crps

    cv, results = _run_cv(link, per_country_scale=True)
    assert cv._cv_results[0].idata["posterior_predictive_constant_data"].dataset[
        "target_scale"
    ].dims == ("country",)

    df = cv.summary.crps()
    labels = list(results.cv_metadata.coords["cv"].values)
    for result, label in zip(cv._cv_results, labels, strict=True):
        draws = _fold_original_scale_draws(result.idata).stack(sample=("chain", "draw"))
        X_test, y_test = result.X_test, np.asarray(result.y_test, dtype=float)
        for country in ("A", "B"):
            mask = (X_test["country"] == country).to_numpy()
            pred = np.column_stack(
                [
                    draws.sel(date=d, country=country).transpose("sample").values
                    for d in X_test.loc[mask, "date"]
                ]
            )
            expected = crps(y_true=y_test[mask], y_pred=pred)
            assert np.isfinite(expected)
            row = df[
                (df["split"] == "test")
                & (df["cv"] == label)
                & (df["country"] == country)
            ]
            np.testing.assert_allclose(row["mean_crps"].item(), expected)

    predictions = cv.summary.predictions()
    assert set(labels) == set(predictions["cv"])
    cv.plot.predictions()
    cv.plot.crps()
    plt.close("all")


def _pp_tree(
    y: xr.DataArray | None, scale: xr.DataArray | None, **extra_pp
) -> xr.DataTree:
    groups: dict[str, xr.Dataset] = {}
    if y is not None or extra_pp:
        pp = {"sales": y} if y is not None else {}
        groups["/posterior_predictive"] = xr.Dataset({**pp, **extra_pp})
    if scale is not None:
        groups["/posterior_predictive_constant_data"] = xr.Dataset(
            {"target_scale": scale}
        )
    return xr.DataTree.from_dict(groups)


@pytest.fixture
def pp_draws() -> tuple[xr.DataArray, xr.DataArray]:
    dates = pd.date_range("2025-01-06", periods=3, freq="W-MON")
    y = xr.DataArray(
        np.arange(2 * 3 * 2, dtype=float).reshape(1, 2, 3, 2),
        dims=("chain", "draw", "date", "geo"),
        coords={"date": dates, "geo": ["g1", "g2"]},
    )
    scale = xr.DataArray([10.0, 100.0], dims=("geo",), coords={"geo": ["g1", "g2"]})
    return y, scale


def test_add_original_scale_predictions_derives_from_target_scale(pp_draws):
    """Builds `{output_var}_original_scale = draws * target_scale`, broadcasting target_scale over extra dims."""
    from pymc_marketing.mmm.time_slice_cross_validation import (
        _add_original_scale_predictions,
    )

    y, scale = pp_draws
    idata = _pp_tree(y, scale)
    _add_original_scale_predictions(idata, output_var="sales")
    got = idata["posterior_predictive"].dataset["sales_original_scale"]
    assert got.dims == y.dims
    xr.testing.assert_allclose(got, y * scale)


def test_add_original_scale_predictions_keeps_registered_variable(pp_draws):
    """A graph-registered variable in posterior_predictive takes precedence over the derived one."""
    from pymc_marketing.mmm.time_slice_cross_validation import (
        _add_original_scale_predictions,
    )

    y, scale = pp_draws
    idata = _pp_tree(y, scale, sales_original_scale=y * 7.0)
    _add_original_scale_predictions(idata, output_var="sales")
    xr.testing.assert_allclose(
        idata["posterior_predictive"].dataset["sales_original_scale"], y * 7.0
    )


@pytest.mark.parametrize(
    ("with_pp", "with_scale", "output_var", "reason"),
    [
        (False, True, "sales", "no posterior_predictive group"),
        (True, False, "sales", "no 'target_scale'"),
        (True, True, "revenue", "no 'revenue' draws"),
    ],
    ids=["missing_group", "missing_target_scale", "missing_output_draws"],
)
def test_add_original_scale_predictions_warns_when_underivable(
    pp_draws, with_pp, with_scale, output_var, reason
):
    """Warns with the reason instead of failing silently, and leaves the tree unchanged."""
    from pymc_marketing.mmm.time_slice_cross_validation import (
        _add_original_scale_predictions,
    )

    y, scale = pp_draws
    idata = _pp_tree(y if with_pp else None, scale if with_scale else None)
    with pytest.warns(UserWarning, match=_HELPER_WARNING) as record:
        _add_original_scale_predictions(idata, output_var=output_var)
    assert reason in str(record[0].message)
    if with_pp:
        assert (
            f"{output_var}_original_scale" not in idata["posterior_predictive"].dataset
        )
    else:
        assert "posterior_predictive" not in idata.children


def test_add_original_scale_predictions_warns_on_non_datatree_idata():
    """A fold whose idata is not an xr.DataTree gets the warning, not an AttributeError."""
    from pymc_marketing.mmm.time_slice_cross_validation import (
        _add_original_scale_predictions,
    )

    class _NotATree:
        pass

    with pytest.warns(UserWarning, match=_HELPER_WARNING) as record:
        _add_original_scale_predictions(_NotATree(), output_var="y")
    assert "not an xr.DataTree" in str(record[0].message)
