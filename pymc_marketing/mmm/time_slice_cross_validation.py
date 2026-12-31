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
"""Time-slice cross-validation utilities for PyMC-Marketing MMM.

This module provides the TimeSliceCrossValidator which can run rolling
time-slice cross-validation for media-mix models built with the library.
The validator does not retain a fitted MMM instance; models may be
constructed per-fold from a YAML configuration or supplied to ``run()``.
"""

import copy
import json
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
import pymc.dims as pmd
import xarray as xr
from pymc_extras.prior import Prior
from tqdm.auto import tqdm

from pymc_marketing.mmm.additive_effect import fitted_dates_only_effects
from pymc_marketing.mmm.builders.yaml import build_mmm_from_yaml
from pymc_marketing.mmm.incrementality import CentralTendency
from pymc_marketing.mmm.lift_test import CalibrationPaths
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.mmm.plot import MMMPlotSuite
from pymc_marketing.mmm.plotting.cv import MMMCVPlotSuite
from pymc_marketing.mmm.summary.cv import MMMCVSummaryFactory
from pymc_marketing.mmm.types import MMMBuilder
from pymc_marketing.names.mmm import (
    Calibration,
    Dim,
    Group,
    Var,
    original_scale_name,
)
from pymc_marketing.serialization import serialization


@dataclass
class TimeSliceCrossValidationResult:
    """Container for the results of one time-slice CV step.

    Attributes
    ----------
    X_train : pd.DataFrame
        Feature matrix used for training in this fold.
    y_train : pd.Series
        Target variable used for training in this fold.
    X_test : pd.DataFrame
        Feature matrix used for testing in this fold.
    y_test : pd.Series
        Target variable used for testing in this fold.
    idata : xr.DataTree
        DataTree object containing posterior samples and predictions
        from the fitted model for this fold.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    idata: xr.DataTree
    mmm: MMMBuilder | None = None


def _add_original_scale_predictions(idata: xr.DataTree, output_var: str) -> None:
    """Add ``{output_var}_original_scale = {output_var} * target_scale`` to ``posterior_predictive``.

    The CV summaries and plots need these original-scale predictive draws under
    every link. A fold that registered ``y`` with
    ``add_original_scale_contribution_variable`` already carries them and is
    left alone; otherwise they are derived from the fold's
    ``posterior_predictive_constant_data["target_scale"]``. (The log link's
    noise-free median is a different quantity, ``posterior["mu_original_scale"]``.)
    Warns when the draws or ``target_scale`` are missing.

    Parameters
    ----------
    idata : xr.DataTree
        Fold inference data after ``sample_posterior_predictive``. Mutated in place.
    output_var : str
        Name of the observed variable (``MMM.output_var``).
    """
    name = original_scale_name(output_var)
    pp = None
    target_scale = None
    if isinstance(idata, xr.DataTree):
        if "posterior_predictive" in idata.children:
            pp = idata["posterior_predictive"].dataset
        if pp is not None and name in pp:
            return
        if "posterior_predictive_constant_data" in idata.children:
            target_scale = idata["posterior_predictive_constant_data"].dataset.get(
                Var.TARGET_SCALE
            )

    if not isinstance(idata, xr.DataTree):
        missing = "idata is not an xr.DataTree"
    elif pp is None:
        missing = "no posterior_predictive group"
    elif output_var not in pp:
        missing = f"no '{output_var}' draws in posterior_predictive"
    elif target_scale is None:
        missing = "no 'target_scale' in posterior_predictive_constant_data"
    else:
        draws = (pp[output_var] * target_scale).transpose(*pp[output_var].dims)
        idata["posterior_predictive"] = pp.assign({name: draws})
        return

    # helper -> _time_slice_step -> run -> the user's cv.run(...) call.
    warnings.warn(
        f"Fold idata has no posterior_predictive['{name}'] and it cannot be "
        f"derived ({missing}). cv.summary.predictions()/crps() and "
        "cv.plot.predictions()/crps() require it.",
        UserWarning,
        stacklevel=4,
    )


class TimeSliceCrossValidator:
    """Time-Slice Cross Validator for Media Mix Models (MMM).

    Provides a scikit-learn-style API for performing rolling time-slice
    cross-validation on media mix models. This is useful for evaluating
    model stability and out-of-sample prediction performance.

    Parameters
    ----------
    n_init : int
        Number of initial time periods to use for the first training fold.
        Must be a positive integer.
    forecast_horizon : int
        Number of time periods to forecast in each fold.
        Must be a positive integer.
    date_column : str
        Name of the column in X containing date values.
    step_size : int, optional
        Number of time periods to step forward between consecutive folds.
        Default is 1. Must be a positive integer.
    sampler_config : dict, optional
        Configuration dictionary for the PyMC sampler. Can include keys like
        'tune', 'draws', 'chains', 'random_seed', 'target_accept', etc.
        Can be overridden per-run via the ``run()`` method.

    Attributes
    ----------
    n_init : int
        Number of initial training periods.
    forecast_horizon : int
        Number of forecast periods per fold.
    date_column : str
        Name of the date column.
    step_size : int
        Step size between folds.
    sampler_config : dict or None
        Sampler configuration dictionary.

    See Also
    --------
    pymc_marketing.mmm.MMM : The Media Mix Model class.
    pymc_marketing.mmm.plotting.cv.MMMCVPlotSuite : Plotting utilities for CV results.

    Notes
    -----
    This validator does not retain a fitted MMM instance; models are
    constructed per-fold from a YAML configuration or supplied to ``run()``.

    Each fold stores its full DataTree, which can consume significant
    memory for large models with many folds.

    Examples
    --------
    Basic usage with a YAML configuration:

    >>> cv = TimeSliceCrossValidator(
    ...     n_init=100,
    ...     forecast_horizon=10,
    ...     date_column="date",
    ...     step_size=5,
    ... )
    >>> combined_idata = cv.run(X, y, yaml_path="model_config.yml")

    Passing an MMM instance directly (``build_model`` is called in-place
    per fold, each fold receives a deep copy):

    >>> cv = TimeSliceCrossValidator(
    ...     n_init=100,
    ...     forecast_horizon=10,
    ...     date_column="date",
    ... )
    >>> combined_idata = cv.run(X, y, mmm=mmm)

    With custom sampler configuration:

    >>> cv = TimeSliceCrossValidator(
    ...     n_init=158,
    ...     forecast_horizon=10,
    ...     date_column="date",
    ...     step_size=50,
    ...     sampler_config={
    ...         "tune": 500,
    ...         "draws": 200,
    ...         "chains": 4,
    ...         "random_seed": 123,
    ...     },
    ... )
    >>> combined_idata = cv.run(X, y, mmm=mmm_builder)
    """

    def __init__(
        self,
        n_init: int,
        forecast_horizon: int,
        date_column: str,
        step_size: int = 1,
        sampler_config: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(step_size, int) or step_size <= 0:
            raise ValueError("step_size must be a positive integer")
        if not isinstance(n_init, int) or n_init <= 0:
            raise ValueError("n_init must be a positive integer")
        if not isinstance(forecast_horizon, int) or forecast_horizon <= 0:
            raise ValueError("forecast_horizon must be a positive integer")
        self.n_init = n_init
        self.forecast_horizon = forecast_horizon
        self.date_column = date_column
        self.step_size = step_size
        # Optional sampler configuration that will be applied to the MMM prior to fitting
        # Can be provided here at construction or passed to run() to override per-run.
        self.sampler_config = sampler_config
        self._plot_suite: Literal["legacy", "new"] = "legacy"
        self._plot_suite_warned: bool = False

    @property
    def plot_suite(self) -> Literal["legacy", "new"]:
        """Which plot suite to use: 'legacy' (default) or 'new'."""
        return self._plot_suite

    @plot_suite.setter
    def plot_suite(self, value: Literal["legacy", "new"]) -> None:
        if value not in ("legacy", "new"):
            raise ValueError(f"plot_suite must be 'legacy' or 'new', got {value!r}")
        self._plot_suite = value
        if value == "legacy":
            self._plot_suite_warned = False

    @property
    def plot(self) -> MMMPlotSuite | MMMCVPlotSuite:
        """Plotting suite for cross-validation results."""
        self._validate_model_was_built()
        if self.plot_suite == "legacy":
            if not hasattr(self, "idata") or self.idata is None:
                raise ValueError(
                    "idata is not available. Ensure TimeSliceCrossValidator.run() "
                    "completed successfully."
                )
            if not self._plot_suite_warned:
                warnings.warn(
                    "The legacy MMMPlotSuite will be removed in pymc-marketing 2.0.0. "
                    "Set cv.plot_suite = 'new' to opt in to the new namespace-based API. "
                    "See the migration guide: "
                    "https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_plot_suite_migration_guide.html",
                    FutureWarning,
                    stacklevel=2,
                )
                self._plot_suite_warned = True
            return MMMPlotSuite(idata=self.idata)
        if not hasattr(self, "cv_idata"):
            raise ValueError(
                "cv_idata is not available. Ensure TimeSliceCrossValidator.run() "
                "completed successfully."
            )
        return MMMCVPlotSuite(self.cv_idata)

    @property
    def summary(self) -> MMMCVSummaryFactory:
        """Summary factory for cross-validation results.

        Returns a factory for tabular CV summaries (predictions, parameter
        stability, CRPS) suitable for JSON export to frontends.

        Returns
        -------
        MMMCVSummaryFactory
            Factory bound to the CV DataTree from ``run()``.

        Examples
        --------
        .. code-block:: python

            cv_idata = cv.run(X, y, mmm=mmm)

            df_pred = cv.summary.predictions()
            df_stab = cv.summary.param_stability(var_names=["alpha"])
            df_crps = cv.summary.crps()

            records = df_pred.to_dict(orient="records")

        See Also
        --------
        MMMCVPlotSuite.summary : Same factory when accessed via ``cv.plot``
        """
        self._validate_model_was_built()
        if not hasattr(self, "cv_idata"):
            raise ValueError(
                "cv_idata is not available. Ensure TimeSliceCrossValidator.run() "
                "completed successfully."
            )
        return MMMCVSummaryFactory(self.cv_idata)

    def _validate_model_was_built(self) -> None:
        """Validate that at least one CV run has produced results.

        Ensures `self._cv_results` exists and is non-empty. If an
        DataTree is present on the last result, expose it as
        `self.idata` for backward compatibility.
        """
        if not hasattr(self, "_cv_results") or not self._cv_results:
            raise ValueError(
                "No CV results available. Run `TimeSliceCrossValidator.run(...)` first."
            )
        last_result = self._cv_results[-1]
        if hasattr(last_result, "idata") and last_result.idata is not None:
            # make idata accessible for compatibility
            self.idata = last_result.idata

    def _create_metadata(self, cv_coord: pd.Index) -> xr.Dataset:
        """Build a cv_metadata Dataset that stores per-fold metadata.

        The dataset stores per-fold metadata as Python objects (DataFrames/Series)
        under a single DataArray named 'metadata' indexed by the same 'cv' labels.
        Consumers can access fold metadata via ``cv_idata.cv_metadata.metadata.sel(cv=...)``.

        Parameters
        ----------
        cv_coord : pd.Index
            The coordinate index for the 'cv' dimension.

        Returns
        -------
        xr.Dataset
            Dataset containing per-fold metadata.
        """
        metadata_list = []
        for r in self._cv_results:
            meta = {
                "X_train": getattr(r, "X_train", None),
                "y_train": getattr(r, "y_train", None),
                "X_test": getattr(r, "X_test", None),
                "y_test": getattr(r, "y_test", None),
            }
            metadata_list.append(meta)

        # Create an object-dtype array so xarray can hold arbitrary Python objects
        meta_arr = np.empty((len(metadata_list),), dtype=object)
        for i, m in enumerate(metadata_list):
            meta_arr[i] = m

        ds_meta = xr.Dataset(
            {Var.METADATA: (Dim.CV, meta_arr)},
            coords={Dim.CV: cv_coord},
        )

        # persist on instance for convenience
        self.cv_metadata = metadata_list

        return ds_meta

    def _combine_idata(
        self,
        results: list[TimeSliceCrossValidationResult],
        model_names: list[str],
    ) -> xr.DataTree:
        """Combine DataTree objects from multiple CV results.

        Parameters
        ----------
        results : list of TimeSliceCrossValidationResult
            List of CV results from each fold.
        model_names : list of str
            Names for each CV fold.

        Returns
        -------
        xr.DataTree
            Combined DataTree with folds concatenated along 'cv' coordinate.

        Raises
        ------
        ValueError
            If no DataTree objects were produced during CV.
        """
        cv_idata: xr.DataTree | None = None
        if results:
            # try to discover available groups from the first idata
            first_idata = results[0].idata
            try:
                groups = list(first_idata._groups)
            except Exception:
                # fallback to common groups
                groups = [
                    "posterior",
                    "posterior_predictive",
                    "observed_data",
                    "sample_stats",
                    "prior",
                ]

            combined_kwargs: dict = {}
            # Ensure we pass a concrete list[str] into pd.Index to satisfy type checkers
            cv_coord = pd.Index([str(n) for n in model_names], name=Dim.CV)

            for group in groups:
                # collect available datasets for this group
                ds_list = []
                for r in results:
                    if r.idata is None:
                        continue
                    try:
                        ds = r.idata[group]
                    except Exception:
                        ds = None
                    if ds is not None:
                        ds_list.append(ds)

                if not ds_list:
                    continue

                # concatenate along new cv coordinate, making sure each dataset
                # gets the cv coordinate labels
                try:
                    combined_ds = xr.concat(ds_list, dim=cv_coord)
                except Exception:
                    # if concat fails, try to align then concat without coords
                    combined_ds = xr.concat(
                        [
                            d.dataset.assign_coords({Dim.CV: [n]})
                            for d, n in zip(ds_list, model_names, strict=False)
                        ],
                        dim=Dim.CV,
                    )

                combined_kwargs[group] = combined_ds

            # Build a cv_metadata Dataset that stores per-fold metadata
            ds_meta = self._create_metadata(cv_coord)
            combined_kwargs[Group.CV_METADATA] = ds_meta

            if combined_kwargs:
                cv_idata = xr.DataTree.from_dict(
                    {"/" + k: v for k, v in combined_kwargs.items()}
                )
                # persist for plot helpers
                self.cv_idata = cv_idata
        # Also expose the last fold's idata (if any) for compatibility
        if results:
            last = results[-1]
            if hasattr(last, "idata") and last.idata is not None:
                self.idata = last.idata
        # Always return the combined xr.DataTree. If none could be
        # constructed (e.g. folds did not produce idata), raise an error so the
        # caller knows something went wrong.
        if cv_idata is None:
            raise ValueError(
                "No DataTree objects were produced during CV; ensure models produce idata."
            )
        return cv_idata

    def _fit_mmm(
        self,
        mmm: Any,
        X: pd.DataFrame,
        y: pd.Series,
        sampler_config: dict[str, Any] | None = None,
    ) -> Any:
        """Fit the MMM model.

        Parameters
        ----------
        mmm : object
            MMM instance to fit.
        X : pd.DataFrame
            Feature matrix.
        y : pd.Series
            Target variable.
        sampler_config : dict, optional
            Sampler configuration to apply before fitting.

        Returns
        -------
        object
            The fitted MMM instance.
        """
        # Determine which sampler config to apply (explicit override takes precedence)
        effective_sampler_config = (
            sampler_config if sampler_config is not None else self.sampler_config
        )
        if effective_sampler_config is not None:
            # Set the sampler config on the model prior to fitting
            mmm.sampler_config = effective_sampler_config

        _ = mmm.fit(X, y)
        return mmm

    def _prepare_fold_model(
        self,
        mmm: Any,
        X_train: pd.DataFrame,
        original_scale_vars: list[str] | None = None,
        df_lift_test: pd.DataFrame | None = None,
        lift_test_date_column: str | None = None,
        lift_test_likelihood: Prior | type[pmd.DimDistribution] | None = None,
        lift_test_paths: CalibrationPaths | None = None,
        lift_test_central_tendency: CentralTendency | None = None,
    ) -> Any:
        """Prepare a fold-local MMM before fitting.

        Parameters
        ----------
        mmm : object
            Fold-local MMM instance.
        X_train : pd.DataFrame
            Training feature matrix for this fold.
        original_scale_vars : list[str], optional
            Contribution variables to register in original scale via
            ``add_original_scale_contribution_variable`` before fitting.
        df_lift_test : pd.DataFrame, optional
            Lift test measurements. If provided, they are filtered to
            observations available up to the end of the training window.
        lift_test_date_column : str, optional
            Date column in ``df_lift_test`` used for leakage-safe filtering.
        lift_test_likelihood : Prior, optional
            Likelihood passed to ``MMM.add_lift_test_measurements`` for each
            fold. Defaults to the lift-test method's signed Normal likelihood.
        lift_test_paths : {"total", "direct"}, optional
            ``paths`` passed to ``MMM.add_lift_test_measurements`` for each
            fold. Defaults to the method's default.
        lift_test_central_tendency : {"median", "mean"}, optional
            ``central_tendency`` passed to ``MMM.add_lift_test_measurements``
            for each fold. Defaults to the method's default.

        Returns
        -------
        object
            Prepared MMM instance.

        Raises
        ------
        ValueError
            If lift tests are provided without a date column configuration,
            if the date column is missing from ``df_lift_test``, or if no
            fold-eligible lift rows remain after filtering.
        """
        if original_scale_vars is not None:
            mmm.add_original_scale_contribution_variable(var=original_scale_vars)

        if df_lift_test is not None:
            if lift_test_date_column is None:
                raise ValueError(
                    "`lift_test_date_column` is required when `df_lift_test` is provided."
                )
            if lift_test_date_column not in df_lift_test.columns:
                raise ValueError(
                    f"`lift_test_date_column` ('{lift_test_date_column}') "
                    "must be a column in `df_lift_test`."
                )

            train_end = pd.to_datetime(X_train[self.date_column]).max()
            # An empty date compares as False, so its row is not in the fold.
            in_fold = pd.to_datetime(df_lift_test[lift_test_date_column]) <= train_end
            filtered_by = f"`{lift_test_date_column}`"
            if {Calibration.START_DATE, Calibration.END_DATE} <= set(
                df_lift_test.columns
            ):
                # A window test needs every date it is measured over in the fold:
                # to its measurement_end, or its end_date when that is empty.
                end_date = pd.to_datetime(df_lift_test[Calibration.END_DATE])
                measured_end = pd.to_datetime(
                    df_lift_test.get(Calibration.MEASUREMENT_END, end_date)
                ).fillna(end_date)
                measured = measured_end <= train_end
                if lift_test_date_column in (
                    Calibration.START_DATE,
                    Calibration.END_DATE,
                    Calibration.MEASUREMENT_END,
                ):
                    # None of these is later than the measured end, and the model
                    # refuses a row without a start_date or an end_date.
                    in_fold = measured
                else:
                    in_fold &= measured
                filtered_by += (
                    " and the measured end (`measurement_end`, or `end_date` when "
                    "that is empty)"
                )
            fold_lift_df = df_lift_test.loc[in_fold].copy()

            if fold_lift_df.empty:
                raise ValueError(
                    "No lift test rows available for the fold after filtering by "
                    f"{filtered_by} <= train end ({train_end})."
                )

            # Only the options that were set, so that a model whose method
            # does not take one of them still works with its default.
            options = dict(
                likelihood=lift_test_likelihood,
                paths=lift_test_paths,
                central_tendency=lift_test_central_tendency,
            )
            mmm.add_lift_test_measurements(
                df_lift_test=fold_lift_df,
                **{key: value for key, value in options.items() if value is not None},
            )

        return mmm

    def _time_slice_step(
        self,
        mmm: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        sampler_config: dict[str, Any] | None = None,
    ) -> TimeSliceCrossValidationResult:
        """Run one CV step and return results.

        Parameters
        ----------
        mmm : object
            MMM instance to fit.
        X_train : pd.DataFrame
            Training feature matrix.
        y_train : pd.Series
            Training target variable.
        X_test : pd.DataFrame
            Test feature matrix.
        y_test : pd.Series
            Test target variable.
        sampler_config : dict, optional
            Sampler configuration to apply before fitting.

        Returns
        -------
        TimeSliceCrossValidationResult
            Results container with fitted model data and predictions.

        Raises
        ------
        NotImplementedError
            If a mu effect of ``mmm`` takes only the dates the MMM was fitted on
            (``supports_new_dates=False``). This is raised before fitting.
        """
        if effects := fitted_dates_only_effects(getattr(mmm, "mu_effects", ())):
            names = ", ".join(name for name, _ in effects)
            raise NotImplementedError(
                "Time-slice cross-validation predicts on each fold's test dates, but "
                f"the contribution of {names} exists only on the dates each fold's "
                "MMM is fitted on."
            )

        # Fit the model for this fold. sampler_config can override the validator-level config.
        mmm = self._fit_mmm(mmm, X_train, y_train, sampler_config=sampler_config)

        # Combine train and test data for posterior predictions
        X_combined = pd.concat([X_train, X_test], ignore_index=True)

        # Remove existing posterior_predictive groups if they exist to avoid conflicts
        # when extending idata with new predictions
        if mmm.idata is not None:
            if "posterior_predictive" in mmm.idata:
                del mmm.idata["posterior_predictive"]
            if "posterior_predictive_constant_data" in mmm.idata:
                del mmm.idata["posterior_predictive_constant_data"]

        # Run posterior predictions on combined data with extend_idata=True
        _ = mmm.sample_posterior_predictive(
            X=X_combined,
            include_last_observations=False,
            extend_idata=True,
            progressbar=False,
        )
        if mmm.idata is not None:
            _add_original_scale_predictions(
                mmm.idata, output_var=getattr(mmm, "output_var", Var.Y)
            )

        return TimeSliceCrossValidationResult(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            idata=mmm.idata,
        )

    def get_n_splits(self, X: pd.DataFrame, y: pd.Series | None = None) -> int:
        """Return the number of possible rolling splits.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix containing the date column.
        y : pd.Series, optional
            Target variable. Not used but included for scikit-learn API
            compatibility.

        Returns
        -------
        int
            Number of cross-validation splits that can be generated.
        """
        total_dates = len(X[self.date_column].unique())
        # Calculate how many splits we can make with the given step_size
        # We need at least n_init + forecast_horizon dates for one split
        # With step_size, we can make splits at positions: 0, step_size, 2*step_size, ...
        # The last possible split position is: total_dates - n_init - forecast_horizon
        # So the number of splits is: floor((total_dates - n_init - forecast_horizon) / step_size) + 1

        max_splits = (
            total_dates - self.n_init - self.forecast_horizon
        ) // self.step_size + 1
        return max(0, max_splits)

    def split(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """Generate train/test indices for each time-slice split.

        This implementation selects rows by date masks so that all coordinate
        levels (e.g., multiple geos) for the selected date ranges are included
        in each fold. It returns integer positions suitable for use with
        ``DataFrame.iloc``.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix containing the date column.
        y : pd.Series, optional
            Target variable. Not used but included for scikit-learn API
            compatibility.

        Yields
        ------
        train_idx : np.ndarray
            Integer indices for training rows in this fold.
        test_idx : np.ndarray
            Integer indices for test rows in this fold.

        Raises
        ------
        ValueError
            If no splits are possible with the given parameters.

        Examples
        --------
        >>> cv = TimeSliceCrossValidator(
        ...     n_init=10, forecast_horizon=5, date_column="date"
        ... )
        >>> for train_idx, test_idx in cv.split(X, y):
        ...     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        ...     y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        """
        n_splits = self.get_n_splits(X, y)
        if n_splits <= 0:
            raise ValueError(
                "No splits possible with the given n_init, forecast_horizon and step_size"
            )

        # unique sorted dates
        udates = np.unique(pd.to_datetime(X[self.date_column].to_numpy()))

        for i in range(n_splits):
            start_date = udates[i * self.step_size + self.n_init]
            end_date = udates[
                i * self.step_size + self.n_init + self.forecast_horizon - 1
            ]

            # boolean masks selecting rows for train and test ranges (preserve all geos)
            train_mask = pd.to_datetime(X[self.date_column]) < start_date
            test_mask = (pd.to_datetime(X[self.date_column]) >= start_date) & (
                pd.to_datetime(X[self.date_column]) <= end_date
            )

            train_idx = np.flatnonzero(train_mask.to_numpy())
            test_idx = np.flatnonzero(test_mask.to_numpy())

            yield train_idx, test_idx

    @overload
    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sampler_config: dict[str, Any] | None = ...,
        yaml_path: str | None = ...,
        mmm: MMMBuilder | None = ...,
        model_names: list[str] | None = ...,
        original_scale_vars: list[str] | None = ...,
        df_lift_test: pd.DataFrame | None = ...,
        lift_test_date_column: str | None = ...,
        lift_test_likelihood: Prior | type[pmd.DimDistribution] | None = ...,
        lift_test_paths: CalibrationPaths | None = ...,
        lift_test_central_tendency: CentralTendency | None = ...,
        return_models: Literal[False] = ...,
    ) -> xr.DataTree: ...

    @overload
    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sampler_config: dict[str, Any] | None = ...,
        yaml_path: str | None = ...,
        mmm: MMMBuilder | None = ...,
        model_names: list[str] | None = ...,
        original_scale_vars: list[str] | None = ...,
        df_lift_test: pd.DataFrame | None = ...,
        lift_test_date_column: str | None = ...,
        lift_test_likelihood: Prior | type[pmd.DimDistribution] | None = ...,
        lift_test_paths: CalibrationPaths | None = ...,
        lift_test_central_tendency: CentralTendency | None = ...,
        return_models: Literal[True] = ...,
    ) -> tuple[xr.DataTree, list[MMMBuilder]]: ...

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sampler_config: dict[str, Any] | None = None,
        yaml_path: str | None = None,
        mmm: MMMBuilder | None = None,
        model_names: list[str] | None = None,
        original_scale_vars: list[str] | None = None,
        df_lift_test: pd.DataFrame | None = None,
        lift_test_date_column: str | None = None,
        lift_test_likelihood: Prior | type[pmd.DimDistribution] | None = None,
        lift_test_paths: CalibrationPaths | None = None,
        lift_test_central_tendency: CentralTendency | None = None,
        return_models: bool = False,
    ) -> xr.DataTree | tuple[xr.DataTree, list[MMMBuilder]]:
        """Run the complete time-slice cross-validation loop.

        Executes cross-validation by iterating through all folds, fitting a model
        for each training set, and generating predictions on the combined
        train+test data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix containing the date column and predictor variables.
        y : pd.Series
            Target variable.
        sampler_config : dict, optional
            Sampler configuration to override the validator-level configuration
            for all folds in this run. If provided, takes precedence over the
            configuration passed at construction time.
        yaml_path : str, optional
            Path to a YAML configuration file for building the MMM model per fold.
            Mutually exclusive with ``mmm``.
        mmm : object, optional
            An MMM instance or a builder/factory object with a
            ``build_model(X, y)`` method.  If ``build_model`` returns a new
            model object (factory pattern), that object is used for the fold.
            If it returns ``None`` (in-place pattern, as with the library's
            ``MMM`` class), the instance itself is used after deep-copying.
            Mutually exclusive with ``yaml_path``.
        model_names : list of str, optional
            Names to assign to each CV fold in the combined DataTree.
            If provided, length must match the number of splits. If not provided,
            names are generated from each model's ``_model_name`` attribute or
            as ``'Iteration {i}'``.
        original_scale_vars : list of str, optional
            Contribution variables to register with
            ``add_original_scale_contribution_variable(var=...)`` on each
            fold-local model after build and before fit. ``"y"`` is not
            needed for the CV summaries and plots: for every fold fitted with
            the library's ``MMM`` the runner provides
            ``posterior_predictive["y_original_scale"]`` itself (see Returns),
            under either link.
        df_lift_test : pd.DataFrame, optional
            Lift-test measurements to apply on each fold-local model.
            Rows are filtered leakage-safely per fold using
            ``lift_test_date_column`` and the fold training end date.
        lift_test_date_column : str, optional
            Name of the date column in ``df_lift_test``. Required when
            ``df_lift_test`` is provided. A row enters a fold once this date
            is in the fold's training dates, and no fold while the date is
            empty. A test in a table of test windows (``start_date``, ...)
            enters a fold once the end of its measurement is in the training
            dates: its ``measurement_end``, or its ``end_date`` when that is
            empty. For such a test, a column other than the window's own dates
            is a second condition, for example the date its result is known.
        lift_test_likelihood : Prior, optional
            Serializable lift-test sampling model used for every fold. Defaults
            to the likelihood of the template MMM's lift tests in the format
            of ``df_lift_test`` (test windows, or ``x``/``delta_x``) when they
            agree on one, and to ``Prior("Normal")`` when it has none in that
            format, whatever the likelihood of its other lift tests; tests in
            that format with different likelihoods raise. The template's lift
            rows are replaced by date-filtered ``df_lift_test`` rows in each
            fold.
        lift_test_paths : {"total", "direct"}, optional
            ``paths`` passed to ``MMM.add_lift_test_measurements`` for every
            fold. Defaults to ``"direct"`` for an ``x``/``delta_x`` table when
            the template MMM has such a table calibrated on it, and to the
            method's default otherwise: ``"total"``, or ``"direct"`` with a
            ``FutureWarning`` for an ``x``/``delta_x`` table with a test on a
            channel whose spend a ``mu_effect`` reads; the first fold that
            falls back warns, and the later folds take the same path.
        lift_test_central_tendency : {"median", "mean"}, optional
            ``central_tendency`` passed to ``MMM.add_lift_test_measurements``
            for every fold; it only matters for a table of test windows.
            Defaults to the template MMM's when its window tests agree on one,
            and to the method's default, ``"mean"``, when it has none; window
            tests with different values raise.
        return_models : bool, optional
            If ``True``, return the fitted MMM instances for each fold
            alongside the combined DataTree. Default is ``False``.

        Returns
        -------
        xr.DataTree
            Combined DataTree where each fold is concatenated along a new
            coordinate named 'cv'. Includes a 'cv_metadata' group with per-fold
            train/test data. ``posterior_predictive["y_original_scale"]`` holds
            the predictive draws ``y * target_scale`` under both links (a
            ``UserWarning`` is emitted for folds where it cannot be derived).
            Returned when ``return_models`` is ``False`` (the default).
        tuple[xr.DataTree, list[MMMBuilder]]
            A tuple of the combined DataTree and a list of fitted MMM
            instances (one per fold). Returned when ``return_models`` is
            ``True``.

        Raises
        ------
        ValueError
            If neither ``yaml_path`` nor ``mmm`` is provided.
            If ``model_names`` length doesn't match the number of splits.
            If no DataTree objects are produced during CV.
        NotImplementedError
            If the MMM has a mu effect that takes only the dates the MMM was fitted
            on (``supports_new_dates=False``), since each fold predicts on its test
            dates. This is raised before the first fold is fitted.

        See Also
        --------
        split : Generate train/test indices for cross-validation.
        get_n_splits : Return the number of splits.

        Notes
        -----
        Per-fold results are also stored in ``self._cv_results`` after calling
        this method. The derived ``posterior_predictive["y_original_scale"]``
        has the size of ``posterior_predictive["y"]``, so it adds one
        predictive-draw array per fold to the memory noted in the class
        docstring.

        Examples
        --------
        Using a YAML configuration:

        >>> cv = TimeSliceCrossValidator(
        ...     n_init=100, forecast_horizon=10, date_column="date"
        ... )
        >>> combined_idata = cv.run(X, y, yaml_path="model_config.yml")

        Using an MMM instance directly:

        >>> cv = TimeSliceCrossValidator(
        ...     n_init=100, forecast_horizon=10, date_column="date"
        ... )
        >>> combined_idata = cv.run(
        ...     X,
        ...     y,
        ...     mmm=mmm,
        ...     original_scale_vars=[
        ...         "channel_contribution",
        ...         "fourier_contribution",
        ...         "intercept_contribution",
        ...     ],
        ... )

        Using leakage-safe lift tests in CV:

        >>> combined_idata = cv.run(
        ...     X,
        ...     y,
        ...     mmm=mmm,
        ...     df_lift_test=df_lift_test,
        ...     lift_test_date_column="date",
        ... )

        Using a model builder object:

        >>> cv = TimeSliceCrossValidator(
        ...     n_init=100, forecast_horizon=10, date_column="date"
        ... )
        >>> combined_idata = cv.run(X, y, mmm=mmm_builder)

        Returning fitted models alongside the combined DataTree:

        >>> combined_idata, models = cv.run(X, y, mmm=mmm, return_models=True)
        """
        if lift_test_likelihood is not None and df_lift_test is None:
            raise ValueError("`lift_test_likelihood` requires `df_lift_test`.")
        if lift_test_paths is not None and df_lift_test is None:
            raise ValueError("`lift_test_paths` requires `df_lift_test`.")
        if lift_test_central_tendency is not None and df_lift_test is None:
            raise ValueError("`lift_test_central_tendency` requires `df_lift_test`.")

        if df_lift_test is not None:
            windowed = Calibration.START_DATE in df_lift_test.columns
            if not windowed and getattr(mmm, "link", None) == LinkFunction.LOG:
                raise NotImplementedError(
                    "Lift-test calibration with the 'x'/'delta_x' table is not "
                    "supported with link='log': the saturation difference is on the "
                    "log-median scale, while delta_y is a level change. Describe the "
                    "tests by their windows ('start_date', 'end_date')."
                )

            # What the template chose for a table of the other format can be
            # refused for this one.
            template_records = [
                record
                for record in getattr(mmm, "_lift_test_calibrations", [])
                if (Calibration.START_DATE in record.get("dtypes", ())) == windowed
            ]

            def template_option(key: str, label: str, argument: str) -> Any:
                """Return what the template's lift tests have under *key*, if they agree."""
                values = [record[key] for record in template_records if key in record]
                if len({json.dumps(value, sort_keys=True) for value in values}) > 1:
                    raise ValueError(
                        f"The template has lift tests with different {label}; "
                        f"pass `{argument}` explicitly."
                    )
                return values[0] if values else None

            # "total" is not a choice to pass on: it is all a window table can
            # have, and an x/delta_x table has it when no effect reads its
            # channels, where both paths are the same likelihood.
            if lift_test_paths is None and any(
                record.get(Calibration.PATHS) == "direct" for record in template_records
            ):
                lift_test_paths = "direct"
            if lift_test_central_tendency is None:
                lift_test_central_tendency = template_option(
                    Calibration.CENTRAL_TENDENCY,
                    "`central_tendency`",
                    "lift_test_central_tendency",
                )
            if lift_test_likelihood is None:
                likelihood = template_option(
                    "likelihood", "likelihoods", "lift_test_likelihood"
                )
                if likelihood is not None:
                    lift_test_likelihood = serialization.deserialize_model_config(
                        {"likelihood": likelihood}
                    )["likelihood"]

        # Upfront validation of model_names length
        n_splits = self.get_n_splits(X, y)
        if model_names is not None and len(model_names) != n_splits:
            raise ValueError(
                f"`model_names` length ({len(model_names)}) must match the number "
                f"of CV splits ({n_splits})."
            )

        results: list[TimeSliceCrossValidationResult] = []
        # Preserve the user-provided `model_names` parameter separately so we
        # don't shadow it with the accumulator used to collect generated names.
        user_model_names = model_names
        model_name_labels: list[str] = []
        for _i, (train_idx, test_idx) in enumerate(tqdm(self.split(X, y))):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

            # Optionally (re)build the model from yaml using the training fold
            fold_mmm: Any
            if yaml_path is not None:
                fold_mmm = build_mmm_from_yaml(
                    config_path=yaml_path, X=X_train, y=y_train
                )
            elif mmm is not None:
                # Deep-copy so fitted state does not leak between folds.
                fold_mmm = copy.deepcopy(mmm)
                built = fold_mmm.build_model(X_train, y_train)
                # If build_model returns a new object (builder/factory pattern),
                # use it; otherwise the model was built in-place (MMM pattern).
                if built is not None:
                    fold_mmm = built
            else:
                raise ValueError(
                    "Either provide an `mmm` instance to run(...) or a `yaml_path` to build the model per-fold."
                )

            fold_mmm = self._prepare_fold_model(
                fold_mmm,
                X_train=X_train,
                original_scale_vars=original_scale_vars,
                df_lift_test=df_lift_test,
                lift_test_date_column=lift_test_date_column,
                lift_test_likelihood=lift_test_likelihood,
                lift_test_paths=lift_test_paths,
                lift_test_central_tendency=lift_test_central_tendency,
            )
            # An unset `paths` becomes "direct" only through the fallback that
            # warns. The later folds hold this fold's rows, so they take the
            # same path without repeating the warning.
            fold_records = getattr(fold_mmm, "_lift_test_calibrations", None)
            if (
                df_lift_test is not None
                and lift_test_paths is None
                and fold_records
                and fold_records[-1].get(Calibration.PATHS) == "direct"
            ):
                lift_test_paths = "direct"

            # determine name for this fold
            if user_model_names is not None:
                # Length was validated upfront, so direct indexing is safe
                fold_name = user_model_names[_i]
            else:
                base_name = (
                    getattr(fold_mmm, "_model_name", None)
                    or getattr(mmm, "_model_name", None)
                    or "Iteration"
                )
                # produce human-friendly default
                if base_name == "Iteration":
                    fold_name = f"Iteration {_i}"
                else:
                    fold_name = f"{base_name}_{_i}"
            model_name_labels.append(fold_name)

            result = self._time_slice_step(
                fold_mmm,
                X_train,
                y_train,
                X_test,
                y_test,
                sampler_config=sampler_config,
            )
            if return_models:
                result.mmm = fold_mmm
            results.append(result)
        # Persist results on the instance so plotting helpers can access them
        self._cv_results = results
        # Build a combined DataTree. We combine each fold's
        # datasets along a new coordinate named 'cv' where each label is the
        # fold name determined above.
        cv_idata = self._combine_idata(results, model_name_labels)

        if return_models:
            models = [r.mmm for r in results]
            return cv_idata, models

        return cv_idata
