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
"""Multidimensional Marketing Mix Model (MMM).

Examples
--------
Basic MMM fit:

.. code-block:: python

    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.mmm import MMM
    import pandas as pd

    X = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=8, freq="W-MON"),
            "C1": [100, 120, 90, 110, 105, 115, 98, 102],
            "C2": [80, 70, 95, 85, 90, 88, 92, 94],
        }
    )
    y = pd.Series([230, 260, 220, 240, 245, 255, 235, 238], name="y")

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
    )
    mmm.fit(X, y)

    # Optional: posterior predictive and plots
    mmm.sample_posterior_predictive(X)
    _ = mmm.plot.contributions_over_time(var=["channel_contribution"])

Multi-dimensional (panel) with dims:

.. code-block:: python

    X = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-13"] * 2,
            "country": ["A", "A", "B", "B"],
            "C1": [100, 120, 90, 110],
            "C2": [80, 70, 95, 85],
        }
    )
    y = pd.Series([230, 260, 220, 240], name="y")

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
        dims=("country",),
    )
    mmm.fit(X, y)

Fixed scaling for stable production refreshes (e.g. population per country for
impressions) can use a scalar, a one-dimensional ``dict`` keyed by the single
remaining coordinate after reduction, or an :class:`xarray.DataArray` that
broadcasts to the full ``country`` × ``channel`` grid — see
:class:`~pymc_marketing.mmm.scaling.FixedScaling`.

.. code-block:: python

    import xarray as xr
    from pymc_marketing.mmm.scaling import FixedScaling, Scaling

    pop_scale = xr.DataArray(
        [1e6, 2e6],
        dims="country",
        coords={"country": ["A", "B"]},
    )
    scaling = Scaling(
        target=FixedScaling(dims=("country",), value=50_000.0),
        channel=FixedScaling(dims=(), value=pop_scale),
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
        dims=("country",),
        scaling=scaling,
    )
    # mmm.fit(X, y)

Time-varying parameters and seasonality:

.. code-block:: python

    from pymc_marketing.mmm import SoftPlusHSGP

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
        time_varying_intercept=True,
        time_varying_media=True,  # or SoftPlusHSGP(...)
        yearly_seasonality=4,
    )
    mmm.fit(X, y)

Controls (additional regressors):

.. code-block:: python

    X["price_index"] = [1.0, 1.02, 0.99, 1.01]
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        control_columns=["price_index"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
    )
    mmm.fit(X, y)

Events:

.. code-block:: python

    from pymc_extras.prior import Prior
    from pymc_marketing.mmm.events import EventEffect, GaussianBasis
    import pandas as pd

    df_events = pd.DataFrame(
        {
            "name": ["Promo", "Holiday"],
            "start_date": pd.to_datetime(["2025-02-01", "2025-03-20"]),
            "end_date": pd.to_datetime(["2025-02-03", "2025-03-25"]),
        }
    )
    effect = EventEffect(
        basis=GaussianBasis(
            priors={"sigma": Prior("Gamma", mu=7, sigma=1, dims="event")}
        ),
        effect_size=Prior("Normal", mu=0, sigma=1, dims="event"),
        dims=("event",),
    )

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=10),
        saturation=LogisticSaturation(),
    )
    mmm.add_events(df_events=df_events, prefix="event", effect=effect)
    mmm.fit(X, y)

Save, load, and plot:

.. code-block:: python

    mmm.save("mmm.nc")
    loaded = MMM.load("mmm.nc")
    _ = loaded.plot.posterior_predictive()

Notes
-----
- X must include `date`, the `channel_columns`, and any extra `dims` columns.
- ``y`` may be a :class:`pandas.Series` aligned with ``X``. An unnamed series is
  accepted and treated as ``target_column``; if ``y.name`` is set, it must match
  ``target_column``.
- Call `add_events` before fitting/building.
"""

from __future__ import annotations

import io
import json
import warnings
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, Self, cast

import arviz as az
import numpy as np
import numpy.typing as npt
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as ptx
import xarray as xr
from pydantic import ConfigDict, Field, InstanceOf, StrictBool, validate_call
from pymc.model.transform.optimization import freeze_dims_and_data
from pymc.sampling.forward import observed_dependent_deterministics
from pymc.util import RandomState
from pymc_extras.deserialize import DeserializableError
from pymc_extras.prior import Prior
from pytensor.graph.basic import Variable
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import ancestors
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.data.idata.mmm_wrapper import MMMIDataWrapper
from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.data.idata.utils import (
    subsample_draws,
    sum_contributions_over_time,
)
from pymc_marketing.hsgp_kwargs import HSGPKwargs
from pymc_marketing.mmm import SoftPlusHSGP
from pymc_marketing.mmm.additive_effect import (
    EventAdditiveEffect,
    MuEffect,
    fitted_dates_only_effects,
    safe_to_datetime,
)
from pymc_marketing.mmm.budget_optimizer import (
    DEFAULT_RESPONSE_VARIABLE,
    OptimizerCompatibleModelWrapper,
)
from pymc_marketing.mmm.causal import CausalGraphModel
from pymc_marketing.mmm.components.adstock import AdstockTransformation
from pymc_marketing.mmm.components.saturation import SaturationTransformation
from pymc_marketing.mmm.constraints import Constraint
from pymc_marketing.mmm.data_conversion import (
    _to_mmm_target,
    has_embedded_target,
    to_mmm_dataset,
)
from pymc_marketing.mmm.decomposition import (
    identity_counterfactual_component,
    log_counterfactual_remove_component,
)
from pymc_marketing.mmm.dims import XTensorLike
from pymc_marketing.mmm.evaluator_cache import EvaluatorCache
from pymc_marketing.mmm.events import EventEffect
from pymc_marketing.mmm.fourier import YearlyFourier
from pymc_marketing.mmm.hsgp import HSGPBase
from pymc_marketing.mmm.incrementality import CentralTendency, Incrementality
from pymc_marketing.mmm.lift_test import (
    _LIFT_LIKELIHOODS,
    CalibrationPaths,
    _add_cost_per_target_likelihood,
    _add_lift_likelihood,
    _gather_cost_per_target_means,
    _resolve_likelihood,
    _validate_calibration_paths,
    _validate_cost_per_target_likelihood,
    _validate_likelihood_prior,
    _validate_positive_cost_per_target_means,
    _validate_window_lift_data,
    add_lift_measurements_to_likelihood_from_saturation,
    assert_is_subset,
    exact_row_indices,
    scale_lift_measurements,
    validate_cost_per_target_rows,
)
from pymc_marketing.mmm.link import (
    BASELINE_PART,
    LinkFunction,
    LinkSpec,
    get_link_spec,
)
from pymc_marketing.mmm.optimization_variables import reject_unknown_coords
from pymc_marketing.mmm.plot import MMMPlotSuite
from pymc_marketing.mmm.plotting import MMMPlotSuiteFacade
from pymc_marketing.mmm.plotting.budget import BudgetPlots
from pymc_marketing.mmm.scaling import (
    DataDerivedScaling,
    FixedScaling,
    Scaling,
    VariableScaling,
    panel_channel_fixed_scaling_remaining_dims,
    validate_fixed_scaling_keys,
)
from pymc_marketing.mmm.sensitivity_analysis import SensitivityAnalysis
from pymc_marketing.mmm.spend_reach import _PKG_PREFIX
from pymc_marketing.mmm.tvp import create_hsgp_from_config, infer_time_index
from pymc_marketing.mmm.utility import UtilityFunctionType, average_response
from pymc_marketing.mmm.utils import (
    _shift_by_periods,
    add_noise_to_channel_allocation,
    align_planned_controls,
    create_zero_dataset,
    infer_frequency,
    planned_controls_to_dataarray,
    validate_planned_control_dates,
)
from pymc_marketing.model_builder import RegressionModelBuilder, SamplingMethod
from pymc_marketing.model_config import parse_model_config
from pymc_marketing.model_graph import deterministics_to_flat
from pymc_marketing.names import Key
from pymc_marketing.names.mmm import (
    ORIGINAL_SCALE_SUFFIX,
    RESERVED_DIMS,
    Attr,
    Calibration,
    DatasetVar,
    Dim,
    Var,
    cost_per_target_ratio_name,
    lift_test_dim_name,
    original_scale_name,
)
from pymc_marketing.pytensor_utils import _positions_read, blocked_between
from pymc_marketing.serialization import (
    DeserializationContext,
    SerializationError,
    serialization,
)
from pymc_marketing.special_priors import LogNormalPrior
from pymc_marketing.version import __version__

if TYPE_CHECKING:
    from pymc_marketing.mmm.budget_optimizer import (
        BudgetOptimizationResult,
        BudgetOptimizer,
    )
    from pymc_marketing.mmm.price_response import PriceResponse


def _deserialize_cost_per_unit(json_str: str) -> pd.DataFrame:
    """Deserialize a cost_per_unit JSON string, normalizing tz-aware dates.

    ``pd.read_json(orient="split")`` may parse ISO dates as tz-aware (UTC).
    Since the model internally uses tz-naive dates, we strip timezone info
    to ensure consistent reindexing after a save/load round-trip.
    """
    df = pd.read_json(io.StringIO(json_str), orient="split")
    if "date" in df.columns:
        dt_accessor = df["date"].dt
        if hasattr(dt_accessor, "tz") and dt_accessor.tz is not None:
            df["date"] = dt_accessor.tz_localize(None)
    return df


def _calibration_frame_to_record(df: pd.DataFrame) -> dict[str, Any]:
    """Persist calibration rows as the ``data``/``dtypes`` pair of a calibration record.

    This is the convention of the lift-test records in ``idata.attrs``; the
    ``dtypes`` map restores column dtypes that JSON cannot carry.
    """
    return {
        "data": df.to_json(
            orient="split", date_format="iso", date_unit="ns", double_precision=15
        ),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
    }


def _calibration_frame_from_record(record: dict[str, Any]) -> pd.DataFrame:
    """Rebuild the rows written by :func:`_calibration_frame_to_record`."""
    df = pd.read_json(
        io.StringIO(record["data"]),
        orient="split",
        dtype=False,
        convert_dates=False,
        precise_float=True,
    )
    for column, dtype in record["dtypes"].items():
        if dtype.startswith("datetime64"):
            if "," in dtype:
                timezone = dtype.split(",", maxsplit=1)[1].strip(" ]")
                df[column] = pd.to_datetime(df[column], utc=True).dt.tz_convert(
                    timezone
                )
            else:
                df[column] = pd.to_datetime(df[column]).astype(dtype)
        else:
            df[column] = df[column].astype(dtype)
    return df


def _canonical_calibration_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return calibration records in a form that compares by content.

    JSON turns tuples into lists, and earlier releases wrote lift-test dates
    in milliseconds rather than nanoseconds, so the rows are re-encoded: two
    records holding the same calibration compare equal. A record saved before
    ``paths`` existed calibrated the direct path.
    """
    return [
        {
            Calibration.PATHS: "direct",
            **record,
            **_calibration_frame_to_record(_calibration_frame_from_record(record)),
        }
        for record in json.loads(json.dumps(records))
    ]


def _label_indexer(labels: pd.Index, reference: pd.Index) -> np.ndarray | None:
    """Return the position in ``labels`` of each label of ``reference``.

    ``None`` unless ``labels`` holds exactly the labels of ``reference``,
    each once, in any order.
    """
    if len(labels) != len(reference) or not labels.is_unique:
        return None
    indexer = labels.get_indexer(reference)
    return None if (indexer < 0).any() else indexer


def _dates_or_labels(labels: pd.Index) -> pd.Index:
    """Return ``labels`` as dates when every label parses as one, else unchanged.

    Dates let string dates match datetime dates. Labels that are not dates, such
    as ``"W01"``, would all become ``NaT`` and match each other, so they are
    kept as given.
    """
    with warnings.catch_warnings():
        # pandas warns that it cannot infer a format for labels that are not dates.
        warnings.simplefilter("ignore", UserWarning)
        dates = pd.to_datetime(labels, errors="coerce")
    return labels if dates.hasnans else dates


def _calibrations_by_name(
    records: list[dict[str, Any]], key: str, spend: Mapping[Any, xr.DataArray]
) -> dict[str, tuple[dict[str, Any], xr.DataArray | None]]:
    """Key calibration records by name, each with the spend array it points to.

    A shared spend array is named after the first calibration that used it, so
    ``spend_var`` depends on the order calibrations were added in; the array
    itself is what the likelihood consumes and takes its place here.
    """
    return {
        record[key]: (
            {field: value for field, value in record.items() if field != "spend_var"},
            spend.get(record["spend_var"]) if "spend_var" in record else None,
        )
        for record in _canonical_calibration_records(records)
    }


def _scale_target(target: xr.DataArray, target_scale: xr.DataArray) -> xr.DataArray:
    """Return the target the likelihood observes: ``target / target_scale``.

    NaN (0/0 when a target slice is all zero) and +/-inf (a non-zero value
    over a zero scale, which per-dim ``DataDerivedScaling`` with heterogeneous
    slices can produce) are set to 0, so the likelihood receives finite values.

    It runs in NumPy rather than in the model graph so that the likelihood
    observes data, not an expression of ``target_data`` and ``target_scale``:
    pymc >= 6.5 records no ancestor of an observed value in ``constant_data``,
    and both inputs have to stay there.
    """
    scaled = target / target_scale
    return scaled.where(np.isfinite(scaled), 0.0).transpose(*target.dims)


def _reject_infinite_target(target: npt.NDArray) -> None:
    """Raise if the canonical ``_target`` holds an infinite value.

    Runs on ``xarray_dataset["_target"]``, which :func:`to_mmm_dataset` builds
    from every place the target can come from (``y``, a ``target_column`` of a
    DataFrame ``X``, a ``target`` / ``_target`` variable of a Dataset ``X``).
    An infinite target reaches the clamp in ``build_model``, which rewrites it
    to 0, and ``+inf`` also makes a ``max`` scale infinite, which zeroes its
    whole slice.

    NaN is not rejected: ``fillna(0)`` has already run, and it also fills the
    cells a sparse panel leaves empty, which come back as NaN when a saved
    model is rebuilt from ``fit_data``.
    """
    n_infinite = int(np.count_nonzero(np.isinf(target)))
    if n_infinite:
        raise ValueError(
            f"The target has {n_infinite} infinite value(s). "
            "build_model would fit each of them as 0, and +inf "
            "also makes a 'max' target scale infinite, which "
            "zeroes its whole slice. Drop or replace them before "
            "fitting."
        )


COST_PER_TARGET_SPEND_GROUP = "cost_per_target_spend"
"""DataTree group holding the spend arrays of cost-per-target calibrations.

One data variable per distinct spend array, named by the ``name_prefix`` of the
first calibration that used it; the records in
``idata.attrs["cost_per_target_calibrations"]`` point at them via ``spend_var``.
"""

_CPT_METADATA_RECOVERY_HINT = (
    "To reach the posterior anyway, open the file with "
    "`pymc_marketing.data.idata.load_idata`, repair or delete "
    "`idata.attrs['cost_per_target_calibrations']`, and pass the result to "
    "`MMM.load_from_idata`; a deleted record loads without its likelihood."
)

_LIFT_METADATA_RECOVERY_HINT = (
    "To reach the posterior anyway, open the file with "
    "`pymc_marketing.data.idata.load_idata`, repair or delete the record in "
    "`idata.attrs['lift_test_calibrations']`, and pass the result to "
    "`MMM.load_from_idata`; a deleted record loads without its likelihood."
)


def _parse_cost_per_target_record(
    record: dict[str, Any], dims: tuple[str, ...]
) -> dict[str, Any]:
    """Validate one saved calibration record; see :func:`_parse_cost_per_target_records`."""
    if record.get("format_version") not in (2, 3):
        raise ValueError(
            "Unsupported cost-per-target calibration format version: "
            f"{record.get('format_version')!r}"
        )
    # Records saved before `paths` existed calibrated the direct path.
    paths = record.get(Calibration.PATHS, "direct")
    _validate_calibration_paths(paths)
    name_prefix, target_column, spend_var = (
        record["name_prefix"],
        record["target_column"],
        record["spend_var"],
    )
    if not all(isinstance(v, str) for v in (name_prefix, target_column, spend_var)):
        raise ValueError("name_prefix, target_column and spend_var must be strings")
    if not isinstance(record["target_per_cost"], bool):
        raise ValueError("target_per_cost must be a boolean")
    central_tendency = record[Calibration.CENTRAL_TENDENCY]
    if central_tendency not in ("mean", "median"):
        raise ValueError(
            f"central_tendency must be 'mean' or 'median', got {central_tendency!r}"
        )
    try:
        likelihood = serialization.deserialize_model_config(
            {"likelihood": record["likelihood"]}
        )["likelihood"]
    except (SerializationError, DeserializableError) as error:
        raise ValueError(f"likelihood: {error}") from error
    if not isinstance(likelihood, Prior):
        raise ValueError(f"likelihood must be a Prior, got {record['likelihood']!r}")
    _validate_cost_per_target_likelihood(likelihood)
    rows = _calibration_frame_from_record(record)
    if missing := {"channel", "sigma", target_column, *dims} - set(rows.columns):
        raise ValueError(f"measurement rows lack columns {sorted(missing)}")
    return {
        "name_prefix": name_prefix,
        "target_column": target_column,
        "target_per_cost": record["target_per_cost"],
        Calibration.CENTRAL_TENDENCY: central_tendency,
        "likelihood": likelihood,
        Calibration.PATHS: paths,
        "spend_var": spend_var,
        "rows": rows,
    }


def _parse_cost_per_target_records(
    raw: str, dims: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Validate the ``cost_per_target_calibrations`` attribute of a saved model.

    Returns one dict per calibration with the keyword arguments of
    :meth:`MMM.add_cost_per_target_calibration` other than the spend
    (``name_prefix``, ``target_column``, ``target_per_cost``,
    ``central_tendency``, ``likelihood``), the ``spend_var`` naming the spend
    array in the :data:`COST_PER_TARGET_SPEND_GROUP` group, and the
    measurement ``rows``. Everything derived from the attribute string is
    checked here, so the caller only sees ``ValueError`` for corrupt metadata.
    """
    try:
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError("expected a list of calibration records")
        return [_parse_cost_per_target_record(record, dims) for record in records]
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(
            f"Invalid cost-per-target calibration metadata: {error}. "
            f"{_CPT_METADATA_RECOVERY_HINT}"
        ) from error


_EVALUATOR_CACHE_ATTR = "_incrementality_evaluators"
"""Instance attribute holding the compiled incrementality evaluators of an MMM.

Not the accessor's own name, which the stored cache would shadow.
"""


class WindowLayout(NamedTuple):
    """The three blocks an optimization model's date axis divides into.

    Returned by :meth:`MMM.window_layout`.  Only ``decisions`` is optimized.
    ``carry_in`` holds spend already made before the window, so the adstock
    does not start cold, and ``carry_over`` the zero-spend periods that catch
    the tail the decisions produce after the window closes.  The three must
    together cover the axis exactly; that is the invariant
    :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer` re-checks for
    callers who set the three numbers by hand.

    Attributes
    ----------
    carry_in : int
        Leading periods before the window's start date, held at the model's
        own channel data.  ``BudgetOptimizer``'s ``carry_in_periods``.
    decisions : int
        Periods whose spend is optimized.  ``BudgetOptimizer``'s
        ``num_periods``.
    carry_over : int
        Trailing zero-spend periods, :meth:`MMM.effective_carryover_lags`
        long.  ``BudgetOptimizer``'s ``adstock_periods``.
    """

    carry_in: int
    decisions: int
    carry_over: int


class MMM(RegressionModelBuilder):
    r"""Marketing Mix Model class for estimating the impact of marketing channels on a target variable.

    Given a target variable :math:`y_{t}` (e.g. sales or conversions), media
    variables :math:`x_{m, t}` (e.g. impressions, clicks, or costs), and a set
    of control covariates :math:`z_{c, t}` (e.g. holidays, pricing), we
    consider a Bayesian linear model of the form:

    .. math::
        y_{t} = \alpha + \sum_{m=1}^{M}\beta_{m}\,f_{m}\!\bigl(
        \{x_{m,s}\}_{s \leq t}\bigr) + \sum_{c=1}^{C}\gamma_{c}\,
        z_{c, t} + \varepsilon_{t},

    where :math:`\alpha` is the intercept, :math:`f_{m}` is a media
    transformation function that maps the history of channel :math:`m`
    up to time :math:`t` to a scalar contribution, capturing adstock
    (carry-over) and saturation effects, and
    :math:`\varepsilon_{t} \sim \mathcal{N}(0, \sigma^{2})`.

    The model supports :math:`K \geq 0` additional panel dimensions (e.g.
    geography, brand) specified via the ``dims`` parameter.  When
    :math:`K > 0`, every variable — the target, media inputs, controls — and
    all parameters (:math:`\alpha`, :math:`\beta_{m}`, :math:`\gamma_{c}`,
    :math:`\sigma`, and the parameters of :math:`f_{m}`) are implicitly
    indexed over the Cartesian product of those dimensions.  For example, with
    ``dims=("geo",)`` each parameter is geo-specific —
    :math:`y_{t,g}`, :math:`\alpha_{g}`, :math:`\beta_{m,g}`, etc. — but
    they share hierarchical priors so that information is partially pooled
    across geographies.  When ``dims=("geo", "brand")``, every quantity is
    indexed by :math:`(t, g, b)`.  The equation above is written for a
    single slice of these dimensions; the full model is their product over
    all dimension combinations.

    Notes
    -----
    1. Before fitting, the target variable and media channels are scaled
       (by default dividing by the signed per-slice maximum, see
       :class:`~pymc_marketing.mmm.scaling.DataDerivedScaling`).  Control
       variables are **not** scaled automatically — apply your own
       preprocessing if needed.

    2. Yearly seasonality can be added as Fourier modes via the
       ``yearly_seasonality`` parameter.

    3. The model can be calibrated with:

       * Custom priors for any parameter via ``model_config``.
       * Lift-test measurements added through
         :meth:`add_lift_test_measurements`.


    For details on a vanilla implementation in PyMC see [2]_.

    Attributes
    ----------
    date_column : str
        The name of the column representing the date in the dataset.
    channel_columns : list[str]
        A list of column names representing the marketing channels.
    target_column : str, optional
        The name of the column representing the target variable in the
        dataset.  Defaults to ``"y"``.
    adstock : AdstockTransformation
        The adstock transformation to apply to the channel data.
    saturation : SaturationTransformation
        The saturation transformation to apply to the channel data.
    time_varying_intercept : bool or HSGPBase
        Whether to use a time-varying intercept in the model, or an
        ``HSGPBase`` instance specifying dims and priors.
    time_varying_media : bool or HSGPBase
        Whether to use time-varying effects for media channels, or an
        ``HSGPBase`` instance specifying dims and priors.
    dims : tuple[str, ...] or None
        Additional panel dimensions for the model (e.g. ``("geo",)``).
        One categorical column per dimension must be present in the dataset.
        Data must be rectangular across these dimensions (i.e. the same
        dates for every combination).
    scaling : Scaling or dict or None
        Scaling methods for the target variable and the marketing channels.
        Defaults to ``DataDerivedScaling(method="max")`` for both, a signed
        maximum rather than a maximum of absolute values.
    model_config : dict or None
        Configuration settings for the model priors and likelihood.
    sampler_config : dict or None
        Configuration settings for the sampler.
    control_columns : list[str] or None
        Column names of control covariates to include in the model.

        Unlike the target and the channels, control columns are used as they
        are, without scaling. This is deliberate: a control enters the model
        linearly, so its scale is absorbed by its coefficient, and you may want
        to transform it yourself first. The ``gamma_control`` prior is stated on
        the scaled target, though, and one prior is shared by every control, so
        a control far outside the 0-1 range, such as a row index or a price,
        gets a much wider effective prior than a 0/1 event dummy. Put such
        columns on a comparable scale yourself (for example, divide each by its
        maximum absolute value), give ``gamma_control`` a ``sigma`` per control,
        or model a trend with a
        :class:`~pymc_marketing.mmm.additive_effect.LinearTrendEffect` instead
        of a time-index column.
    yearly_seasonality : int or None
        Number of Fourier modes for yearly seasonality.
    adstock_first : bool
        Whether to apply adstock before saturation (default ``True``).

    References
    ----------
    .. [1] Jin, Yuxue, et al. "Bayesian methods for media mix modeling
       with carryover and shape effects." (2017).
    .. [2] Orduz, J. `"Media Effect Estimation with PyMC: Adstock,
       Saturation & Diminishing Returns"
       <https://juanitorduz.github.io/pymc_mmm/>`_.
    """

    _model_type: str = "MMMM (Multi-Dimensional Marketing Mix Model)"
    version: str = "0.0.2"
    output_var = Var.Y

    @validate_call
    def __init__(
        self,
        *,
        date_column: str = Field(..., description="Column name of the date variable."),
        channel_columns: list[str] = Field(
            min_length=1, description="Column names of the media channel variables."
        ),
        target_column: str = Field("y", description="The name of the target column."),
        adstock: InstanceOf[AdstockTransformation] = Field(
            ..., description="Type of adstock transformation to apply."
        ),
        saturation: InstanceOf[SaturationTransformation] = Field(
            ...,
            description="The saturation transformation to apply to the channel data.",
        ),
        time_varying_intercept: Annotated[
            StrictBool | InstanceOf[HSGPBase],
            Field(
                description=(
                    "Whether to use a time-varying intercept, or pass an HSGP instance "
                    "(e.g., SoftPlusHSGP) specifying dims and priors."
                ),
            ),
        ] = False,
        time_varying_media: Annotated[
            StrictBool | InstanceOf[HSGPBase],
            Field(
                description=(
                    "Whether to use time-varying media effects, or pass an HSGP instance "
                    "(e.g., SoftPlusHSGP) specifying dims and priors."
                ),
            ),
        ] = False,
        dims: tuple[str, ...] | None = Field(
            None, description="Additional dimensions for the model."
        ),
        scaling: InstanceOf[Scaling] | dict | None = Field(
            None, description="Scaling configuration for the model."
        ),
        model_config: dict | None = Field(
            None, description="Configuration settings for the model."
        ),
        sampler_config: dict | None = Field(
            None, description="Configuration settings for the sampler."
        ),
        control_columns: Annotated[
            list[str] | None,
            Field(
                min_length=1,
                description="A list of control variables to include in the model.",
            ),
        ] = None,
        yearly_seasonality: Annotated[
            int | None,
            Field(
                gt=0,
                description="The number of yearly seasonalities to include in the model.",
            ),
        ] = None,
        adstock_first: Annotated[
            bool,
            Field(strict=True, description="Apply adstock before saturation?"),
        ] = True,
        dag: str | None = Field(
            None,
            description="Optional DAG provided as a string Dot format for causal identification.",
        ),
        treatment_nodes: list[str] | tuple[str] | None = Field(
            None,
            description="Column names of the variables of interest to identify causal effects on outcome.",
        ),
        outcome_node: str | None = Field(
            None, description="Name of the outcome variable."
        ),
        link: Literal["identity", "log"] = Field(
            default="identity",
            description=(
                "Link function relating the linear predictor to the "
                "response scale. 'identity' (default) gives an additive "
                "model; 'log' gives a multiplicative model via LogNormal "
                "likelihood."
            ),
        ),
        cost_per_unit: InstanceOf[pd.DataFrame] | None = Field(
            default=None,
            description=(
                "Cost per unit conversion factors for non-spend channels. "
                "Wide-format DataFrame where rows are (date, *custom_dims) "
                "combinations and columns are channel names containing cost "
                "values. Not all model channels need to appear; missing "
                "channels default to 1.0 (already in spend units)."
            ),
        ),
    ) -> None:
        """Define the constructor method."""
        self.link = LinkFunction(link)
        if self.link == LinkFunction.LOG:
            warnings.warn(
                "The 'log' link is experimental and under active "
                "development. Its API and behavior may change in future "
                "releases without deprecation warnings.",
                UserWarning,
                stacklevel=2,
            )
        self._link_spec: LinkSpec = get_link_spec(self.link)

        self.control_columns = control_columns
        self.time_varying_intercept = time_varying_intercept
        self.time_varying_media = time_varying_media
        self.date_column = date_column
        self.adstock_first = adstock_first

        dims = dims if dims is not None else ()
        if invalid_dims := RESERVED_DIMS & set(dims):
            raise ValueError(
                f"Dims {sorted(invalid_dims)} are reserved for internal use"
            )

        self.dims = dims

        # Track whether the user explicitly configured channel scaling so
        # that saturations requiring unscaled input (e.g. LogSaturation) can
        # warn only when overriding a deliberate choice, not the default.
        if isinstance(scaling, dict):
            self._channel_scaling_explicit = "channel" in scaling
        else:
            self._channel_scaling_explicit = scaling is not None

        if isinstance(scaling, dict):
            scaling = deepcopy(scaling)

            if "channel" not in scaling:
                scaling["channel"] = DataDerivedScaling(method="max", dims=self.dims)
            if "target" not in scaling:
                scaling["target"] = DataDerivedScaling(method="max", dims=self.dims)

            scaling = Scaling(**scaling)

        self.scaling: Scaling = scaling or Scaling(
            target=DataDerivedScaling(method="max", dims=self.dims),
            channel=DataDerivedScaling(method="max", dims=self.dims),
        )

        if set(self.scaling.target.dims).difference([*self.dims, Dim.DATE]):
            raise ValueError(
                f"Target scaling dims {self.scaling.target.dims} must contain {self.dims} and 'date'"
            )

        if set(self.scaling.channel.dims).difference(
            [*self.dims, Dim.CHANNEL, Dim.DATE]
        ):
            raise ValueError(
                f"Channel scaling dims {self.scaling.channel.dims} must contain {self.dims}, 'channel', and 'date'"
            )

        rem_ch = panel_channel_fixed_scaling_remaining_dims(
            self.dims,
            cast(tuple[str, ...], self.scaling.channel.dims),
        )
        if (
            isinstance(self.scaling.channel, FixedScaling)
            and isinstance(self.scaling.channel.value, dict)
            and len(rem_ch) == 1
            and rem_ch[0] == Dim.CHANNEL
        ):
            validate_fixed_scaling_keys(
                self.scaling.channel, channel_columns, "channel"
            )

        model_config = model_config if model_config is not None else {}
        sampler_config = sampler_config
        model_config = parse_model_config(
            model_config,  # type: ignore
            hsgp_kwargs_fields=["intercept_tvp_config", "media_tvp_config"],
        )

        self.adstock, self.saturation = adstock, saturation
        del adstock, saturation
        if model_config is not None:
            # self.default_model_config accesses self.adstock and self.saturation
            self.adstock = self.adstock.with_updated_priors(
                {**self.default_model_config, **model_config}
            )
            self.saturation = self.saturation.with_updated_priors(
                {**self.default_model_config, **model_config}
            )
        self.adstock = self.adstock.with_default_prior_dims((*self.dims, Dim.CHANNEL))
        self.saturation = self.saturation.with_default_prior_dims(
            (*self.dims, Dim.CHANNEL)
        )

        self._check_compatible_media_dims()

        self.date_column = date_column
        self.target_column = target_column
        self.channel_columns = channel_columns
        self.yearly_seasonality = yearly_seasonality

        # Causal graph configuration
        self.dag = dag
        self.treatment_nodes = treatment_nodes
        self.outcome_node = outcome_node

        # Initialize causal graph if provided
        if self.dag is not None and self.outcome_node is not None:
            if self.treatment_nodes is None:
                self.treatment_nodes = self.channel_columns
                warnings.warn(
                    "No treatment nodes provided, using channel columns as treatment nodes.",
                    stacklevel=2,
                )
            self.causal_graphical_model = CausalGraphModel.build_graphical_model(
                graph=self.dag,
                treatment=self.treatment_nodes,
                outcome=self.outcome_node,
            )

            self.control_columns = self.causal_graphical_model.compute_adjustment_sets(
                control_columns=self.control_columns,
                channel_columns=self.channel_columns,
            )

            # Only apply yearly seasonality adjustment if an adjustment set was computed
            if hasattr(self.causal_graphical_model, "adjustment_set") and (
                self.causal_graphical_model.adjustment_set is not None
            ):
                if (
                    "yearly_seasonality"
                    not in self.causal_graphical_model.adjustment_set
                ):
                    warnings.warn(
                        "Yearly seasonality excluded as it's not required for adjustment.",
                        stacklevel=2,
                    )
                    self.yearly_seasonality = None

        self._cost_per_unit_input = cost_per_unit
        self._plot_suite: Literal["legacy", "new"] = "legacy"
        self._plot_suite_warned: bool = False
        # True only while the built model's observed target is the ones
        # placeholder that `sample_prior_predictive` substitutes for a missing
        # `y` under a LogNormalPrior likelihood; see `fit`.
        self._target_is_placeholder: bool = False
        # Label order of custom dims that `build_from_idata` imposes on the
        # rebuilt data, so that the model matches the loaded posterior by label.
        self._custom_dim_order: dict[str, pd.Index] = {}

        super().__init__(model_config=model_config, sampler_config=sampler_config)

        if self.yearly_seasonality is not None:
            self.yearly_fourier = YearlyFourier(
                n_order=self.yearly_seasonality,
                prefix=Dim.FOURIER_MODE,
                prior=self.model_config["gamma_fourier"],
                variable_name="gamma_fourier",
            )

        self.mu_effects: list[MuEffect] = []
        # Positions of the channels whose spend a mu_effect's term depends on,
        # set by build_model.
        self._spend_read_channels: frozenset[int] = frozenset()
        self._lift_test_calibrations: list[dict[str, Any]] = []
        self._cost_per_target_calibrations: list[dict[str, Any]] = []
        self._cost_per_target_spend: dict[str, xr.DataArray] = {}

    def add_mu_effect(
        self: Self,
        mu_effect: MuEffect,
    ) -> Self:
        """Include MuEffect in model.

        Parameters
        ----------
        mu_effect : MuEffect
            Any MuEffect Protocol to include in the model.

        Returns
        -------
        The instance for chaining.

        Examples
        --------
        Add LinearTrend to the MMM.

        .. code-block:: python

            from pymc_marketing.mmm import MMM, LinearTrend
            from pymc_marketing.mmm.additive_effect import LinearTrendEffect

            mmm = MMM(...).add_mu_effect(
                LinearTrendEffect(
                    trend=LinearTrend(n_changepoints=10),
                    prefix="linear_trend",
                )
            )

        """
        self.mu_effects.append(mu_effect)
        return self

    def __eq__(self, other: object) -> bool:
        """Compare two MMM instances for equivalence.

        Compares all configuration attributes including:
        - Core configuration (date, channels, target, dims, scaling)
        - Transformations (adstock, saturation, adstock_first)
        - Time-varying effects (time_varying_intercept, time_varying_media)
        - Additive effects (mu_effects)
        - Causal graph (dag, treatment_nodes, outcome_node)
        - Control columns and seasonality settings
        - Model and sampler configuration
        - Model ID (which validates full config consistency)

        Parameters
        ----------
        other : object
            The other object to compare with.

        Returns
        -------
        bool
            True if all configuration attributes are equal, False otherwise.

        Notes
        -----
        cost_per_unit is intentionally excluded: it is a unit-conversion
        factor (metadata), not a structural model parameter.

        """
        if not isinstance(other, MMM):
            return False

        # Core configuration
        if (
            self.date_column != other.date_column
            or self.channel_columns != other.channel_columns
            or self.target_column != other.target_column
            or self.dims != other.dims
            or self.control_columns != other.control_columns
            or self.adstock_first != other.adstock_first
            or self.link != other.link
        ):
            return False

        # Transformations - compare by type and serialized form
        if self.adstock.__class__ is not other.adstock.__class__:
            return False
        if hasattr(self.adstock, "to_dict"):
            if self.adstock.to_dict() != other.adstock.to_dict():
                return False

        if self.saturation.__class__ is not other.saturation.__class__:
            return False
        if hasattr(self.saturation, "to_dict"):
            if self.saturation.to_dict() != other.saturation.to_dict():
                return False

        # Time-varying effects
        if (
            self.time_varying_intercept.__class__
            is not other.time_varying_intercept.__class__
        ):
            return False
        if isinstance(self.time_varying_intercept, HSGPBase):
            if (
                self.time_varying_intercept.to_dict()
                != other.time_varying_intercept.to_dict()
            ):
                return False
        else:
            if self.time_varying_intercept != other.time_varying_intercept:
                return False

        if self.time_varying_media.__class__ is not other.time_varying_media.__class__:
            return False
        if isinstance(self.time_varying_media, HSGPBase):
            if self.time_varying_media.to_dict() != other.time_varying_media.to_dict():
                return False
        else:
            if self.time_varying_media != other.time_varying_media:
                return False

        # Additive effects (mu_effects)
        if len(self.mu_effects) != len(other.mu_effects):
            return False
        # Length check above ensures zip lengths match, suppressing B905 warning
        for self_effect, other_effect in zip(self.mu_effects, other.mu_effects):  # noqa: B905
            if self_effect != other_effect:
                return False

        # Causal graph
        if (
            self.dag != other.dag
            or self.treatment_nodes != other.treatment_nodes
            or self.outcome_node != other.outcome_node
        ):
            return False

        # Seasonality
        if self.yearly_seasonality != other.yearly_seasonality:
            return False

        # Scaling configuration
        if self.scaling.__class__ is not other.scaling.__class__:
            return False
        if hasattr(self.scaling, "model_dump"):
            if self.scaling.model_dump() != other.scaling.model_dump():
                return False

        # Model and sampler config (validated by ID comparison)
        if self.sampler_config != other.sampler_config:
            return False

        # Final validation: model IDs must match
        # This is a content-based hash that validates the entire config
        if self.id != other.id:
            return False

        return True

    def _check_compatible_media_dims(self) -> None:
        allowed_dims = set(self.dims).union({Dim.CHANNEL})

        if not set(self.adstock.combined_dims).issubset(allowed_dims):
            raise ValueError(
                f"Adstock effect dims {self.adstock.combined_dims} must contain {allowed_dims}"
            )

        if not set(self.saturation.combined_dims).issubset(allowed_dims):
            raise ValueError(
                f"Saturation effect dims {self.saturation.combined_dims} must contain {allowed_dims}"
            )

    @classmethod
    def _parse_cost_per_unit_df(
        cls,
        df: pd.DataFrame,
        channels: list[str],
        dates: pd.DatetimeIndex | np.ndarray,
        custom_dims: tuple[str, ...] = (),
        custom_dim_coords: dict[str, np.ndarray] | None = None,
    ) -> xr.DataArray:
        """Convert a cost_per_unit DataFrame to an xr.DataArray.

        The DataFrame is wide-format: rows are ``(date, *custom_dims)``
        combinations, and columns include channel names with cost values.
        Channels not present in the DataFrame default to 1.0 (assumed
        already in spend units).

        Parameters
        ----------
        df : pd.DataFrame
            Wide-format DataFrame.  Must contain a ``"date"`` column and
            one column per custom dimension.  Remaining columns are
            interpreted as channel names.
        channels : list of str
            All channel names the model knows about.
        dates : pd.DatetimeIndex or np.ndarray
            Expected date coordinates.
        custom_dims : tuple of str, optional
            Names of custom dimensions (e.g. ``("geo",)``).
        custom_dim_coords : dict[str, np.ndarray] or None, optional
            Coordinate values for each custom dimension.

        Returns
        -------
        xr.DataArray
            Dims ``("date", "channel")`` when no custom dims, or
            ``("date", *custom_dims, "channel")`` otherwise.
            Matches ``channel_data``'s dim convention (channel last).
            Missing channels are filled with 1.0.

        Raises
        ------
        ValueError
            If ``"date"`` column is missing, if custom dim columns are
            missing, if unknown channel columns are present, if no channel
            columns are present, if any values are non-positive, or if
            ``reindex`` against the model's coordinates produces NaN values.
        """
        if "date" not in df.columns:
            raise ValueError("cost_per_unit DataFrame must contain a 'date' column.")

        dim_cols = ["date", *custom_dims]
        missing_dims = set(dim_cols) - set(df.columns)
        if missing_dims:
            raise ValueError(
                f"cost_per_unit DataFrame missing dim columns: {missing_dims}"
            )

        value_cols = [c for c in df.columns if c not in dim_cols]
        unknown_channels = set(value_cols) - set(channels)
        if unknown_channels:
            raise ValueError(
                f"cost_per_unit DataFrame contains unknown channels: "
                f"{unknown_channels}. Model channels are: {channels}"
            )

        if not value_cols:
            raise ValueError(
                "cost_per_unit DataFrame has no channel columns. "
                f"Expected at least one of: {channels}"
            )

        numeric_values = df[value_cols]
        if numeric_values.isnull().any().any() or (numeric_values <= 0).any().any():
            raise ValueError(
                "cost_per_unit values must be positive "
                "(no NaN, zero, or negative values)."
            )

        df_indexed = df.set_index(dim_cols)
        ds = df_indexed.to_xarray()

        dim_order = [Dim.DATE, *custom_dims]
        coord_dict: dict[str, Any] = {Dim.DATE: dates}
        if custom_dim_coords:
            coord_dict.update(custom_dim_coords)

        full_shape = tuple(len(coord_dict[d]) for d in dim_order)
        channel_arrays = []
        for ch in channels:
            if ch in ds:
                reindexed = ds[ch].reindex(coord_dict)
                if reindexed.isnull().any():
                    nan_positions = reindexed.where(reindexed.isnull(), drop=True)
                    raise ValueError(
                        f"cost_per_unit reindex produced NaN values for channel "
                        f"'{ch}'. This typically means the DataFrame's date (or "
                        f"custom dim) values don't exactly match the model's "
                        f"coordinates (e.g. timezone mismatch, missing dates, or "
                        f"subset of dates). NaN positions:\n{nan_positions.coords}"
                    )
                channel_arrays.append(reindexed.values)
            else:
                channel_arrays.append(np.ones(full_shape))

        result = xr.DataArray(
            np.stack(channel_arrays, axis=len(dim_order)),
            dims=(*dim_order, Dim.CHANNEL),
            coords={**coord_dict, Dim.CHANNEL: channels},
        )

        return result.transpose(Dim.DATE, *custom_dims, Dim.CHANNEL)

    def _build_cost_per_unit_array(self, df: pd.DataFrame) -> xr.DataArray:
        """Parse cost_per_unit DataFrame using coordinates from the fitted model."""
        custom_dims = tuple(self.data.custom_dims)
        return self._parse_cost_per_unit_df(
            df=df,
            channels=self.data.channels,
            dates=self.data.dates,
            custom_dims=custom_dims,
            custom_dim_coords={
                dim: self.data.idata.constant_data.coords[dim].values
                for dim in custom_dims
            }
            if custom_dims
            else None,
        )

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
    def default_sampler_config(self) -> dict:
        """Default sampler configuration."""
        return {}

    def _data_setter(self, X, y=None): ...

    def add_events(
        self: Self,
        df_events: pd.DataFrame,
        prefix: str,
        effect: EventEffect,
    ) -> Self:
        """Add event effects to the model.

        This must be called before building the model.

        Parameters
        ----------
        df_events : pd.DataFrame
            The DataFrame containing the event data.
                * `name`: name of the event. Used as the model coordinates.
                * `start_date`: start date of the event
                * `end_date`: end date of the event
        prefix : str
            The prefix to use for the event effect and associated variables.
        effect : EventEffect
            The event effect to apply.

        Returns
        -------
        The instance for chaining.

        Raises
        ------
        ValueError
            If the event effect dimensions do not contain the prefix and model dimensions.

        """
        if not set(effect.dims).issubset((prefix, *self.dims)):
            raise ValueError(
                f"Event effect dims {effect.dims} must contain {prefix} and {self.dims}"
            )

        event_effect = EventAdditiveEffect(
            df_events=df_events,
            prefix=prefix,
            effect=effect,
        )
        self.mu_effects.append(event_effect)

        return self

    @property
    def _serializable_model_config(self) -> dict[str, Any]:
        def serialize_value(value):
            """Recursively serialize values to JSON-compatible types."""
            if isinstance(value, np.ndarray):
                return value.tolist()
            elif isinstance(value, dict):
                return {k: serialize_value(v) for k, v in value.items()}
            elif isinstance(value, (list, tuple)):
                return [serialize_value(v) for v in value]
            else:
                try:
                    return serialization.serialize(value)
                except (KeyError, TypeError):
                    pass
                if hasattr(value, "to_dict"):
                    return value.to_dict()
                return value

        serializable_config = {}
        for key, value in self.model_config.items():
            serializable_config[key] = serialize_value(value)

        return serializable_config

    @classmethod
    def _model_config_formatting(cls, model_config: dict) -> dict:
        return serialization.deserialize_model_config(model_config)

    def create_idata_attrs(self) -> dict[str, str]:
        """Return the idata attributes for the model."""
        attrs = super().create_idata_attrs()
        attrs[Attr.MODEL_CONFIG] = json.dumps(
            serialization.serialize_model_config(self.model_config)
        )
        attrs[Attr.SERIALIZATION_VERSION] = "1"
        attrs["dims"] = json.dumps(self.dims)
        attrs["date_column"] = self.date_column
        attrs[Attr.ADSTOCK] = json.dumps(serialization.serialize(self.adstock))
        attrs[Attr.SATURATION] = json.dumps(serialization.serialize(self.saturation))
        attrs["adstock_first"] = json.dumps(self.adstock_first)
        attrs["control_columns"] = json.dumps(self.control_columns)
        attrs["channel_columns"] = json.dumps(self.channel_columns)
        attrs["yearly_seasonality"] = json.dumps(self.yearly_seasonality)
        attrs[Attr.TIME_VARYING_INTERCEPT] = json.dumps(
            serialization.serialize(self.time_varying_intercept)
            if isinstance(self.time_varying_intercept, HSGPBase)
            else self.time_varying_intercept
        )
        attrs[Attr.TIME_VARYING_MEDIA] = json.dumps(
            serialization.serialize(self.time_varying_media)
            if isinstance(self.time_varying_media, HSGPBase)
            else self.time_varying_media
        )
        attrs["target_column"] = self.target_column
        attrs[Attr.LINK] = self.link.value
        attrs["scaling"] = json.dumps(serialization.serialize(self.scaling))
        attrs[Attr.LIFT_TEST_CALIBRATIONS] = json.dumps(self._lift_test_calibrations)
        attrs[Attr.COST_PER_TARGET_CALIBRATIONS] = json.dumps(
            self._cost_per_target_calibrations
        )
        attrs["dag"] = json.dumps(getattr(self, "dag", None))
        attrs["treatment_nodes"] = json.dumps(getattr(self, "treatment_nodes", None))
        attrs["outcome_node"] = json.dumps(getattr(self, "outcome_node", None))

        mu_effects_list = [
            serialization.serialize(effect) for effect in self.mu_effects
        ]
        attrs[Attr.MU_EFFECTS] = json.dumps(mu_effects_list)

        if self._cost_per_unit_input is not None:
            cpu_df = self._cost_per_unit_input
            if (
                "date" in cpu_df.columns
                and hasattr(cpu_df["date"].dt, "tz")
                and cpu_df["date"].dt.tz is not None
            ):
                warnings.warn(
                    "cost_per_unit contains timezone-aware dates. Timezone info "
                    "will be stripped during serialization. Use tz-naive dates "
                    "for a consistent save/load round-trip.",
                    UserWarning,
                    stacklevel=2,
                )
            attrs[Attr.COST_PER_UNIT] = cpu_df.to_json(
                orient="split", date_format="iso"
            )
        else:
            attrs[Attr.COST_PER_UNIT] = json.dumps(None)

        return attrs

    def _warn_if_calibration_changed_since_fit(self, idata: xr.DataTree) -> None:
        """Warn when the live calibration differs from the one recorded at fit time.

        Compares each lift-test and cost-per-target record of the model with the
        record of the same name in the fit-time ``idata.attrs``, and each
        cost-per-target spend array with the one its record points to in the
        ``cost_per_target_spend`` group, so a calibration re-added under the
        same name with other inputs is caught. A model restored by
        :meth:`build_from_idata` replays those inputs and does not warn on
        re-save.
        """
        saved_spend = (
            idata[COST_PER_TARGET_SPEND_GROUP].to_dataset()
            if COST_PER_TARGET_SPEND_GROUP in idata.children
            else xr.Dataset()
        )
        changed = []
        for label, attr, key, records in (
            (
                "lift-test",
                Attr.LIFT_TEST_CALIBRATIONS,
                "name",
                self._lift_test_calibrations,
            ),
            (
                "cost-per-target",
                Attr.COST_PER_TARGET_CALIBRATIONS,
                "name_prefix",
                self._cost_per_target_calibrations,
            ),
        ):
            live = _calibrations_by_name(records, key, self._cost_per_target_spend)
            saved = _calibrations_by_name(
                json.loads(idata.attrs.get(attr, "[]")), key, saved_spend
            )
            if live.keys() != saved.keys() or any(
                record != saved[name][0]
                or (spend is None) != (saved[name][1] is None)
                or (spend is not None and not spend.equals(saved[name][1]))
                for name, (record, spend) in live.items()
            ):
                changed.append(label)
        if changed:
            warnings.warn(
                f"The model's {' and '.join(changed)} calibration differs from the "
                "calibration recorded at fit time; the saved file carries the "
                "fit-time records. Refit before saving to persist the current "
                "calibration.",
                UserWarning,
                stacklevel=3,
            )

    def _store_effect_idata_groups(self, idata: xr.DataTree, *, replace: bool) -> None:
        """Write each mu effect's supplementary groups, from ``idata_groups``, to idata.

        Parameters
        ----------
        idata : xr.DataTree
            The idata the groups are written to.
        replace : bool
            Whether a group already in ``idata`` is replaced. Fitting replaces an
            earlier fit's groups. Saving writes only the missing ones, so the file
            holds the data the effects were fitted with even if it has changed since.
        """
        for effect in self.mu_effects:
            # A duck-typed effect, which the additive-effect module allows, may not
            # define the hook.
            for group_name, ds in getattr(effect, "idata_groups", dict)().items():
                if group_name in idata.children:
                    if not replace:
                        continue
                    del idata[group_name]
                # A group built from an effect's frame can share its memory, and an
                # edit of the frame in place would then change what was fitted.
                idata[f"/{group_name}"] = ds.copy(deep=True)

    def save(self, fname: str, **kwargs) -> None:
        """Save the model, including supplementary idata groups from mu_effects.

        The groups that fitting stored are saved as they are, so they hold the data
        the effects were fitted with; a missing one is taken from its effect now.
        Warns when calibration was added, removed or changed since the last fit,
        because the file carries the calibration recorded at fit time.
        """
        if self.idata is None or "posterior" not in self.idata:
            raise RuntimeError("The model hasn't been fit yet, call .fit() first")
        self._warn_if_calibration_changed_since_fit(self.idata)

        self._store_effect_idata_groups(self.idata, replace=False)

        # Persist the base names of any *_original_scale Deterministics so they
        # can be faithfully re-added by build_from_idata on load.
        suffix = ORIGINAL_SCALE_SUFFIX
        original_scale_vars = [
            name[: -len(suffix)]
            for name in self.model.named_vars
            if name.endswith(suffix)
            and (
                name[: -len(suffix)].endswith("_contribution")
                or name[: -len(suffix)] == self.output_var
            )
        ]
        self.idata.attrs[Attr.ORIGINAL_SCALE_VARS] = json.dumps(original_scale_vars)

        super().save(fname, **kwargs)

    @classmethod
    def load_from_idata(cls, idata: xr.DataTree, check: bool = True) -> MMM:
        """Load from DataTree, auto-migrating old formats."""
        from pymc_marketing.serialization_migration import (
            CURRENT_VERSION,
            migrate_idata,
        )

        version = int(idata.attrs.get(Attr.SERIALIZATION_VERSION, "0"))
        if version < CURRENT_VERSION:
            warnings.warn(
                f"Loading a model saved with serialization format v{version}. "
                f"Migrating to v{CURRENT_VERSION}. Re-save the model to avoid "
                "this warning in the future.",
                DeprecationWarning,
                stacklevel=2,
            )
            migrate_idata(idata)

        return super().load_from_idata(idata, check=check)  # type: ignore[return-value]

    @classmethod
    def attrs_to_init_kwargs(cls, attrs: dict[str, str]) -> dict[str, Any]:
        """Convert the idata attributes to the model initialization kwargs."""

        def _deser(raw: str):
            data = json.loads(raw)
            if isinstance(data, dict) and Key.TYPE in data:
                return serialization.deserialize(data)
            return data

        return {
            "model_config": cls._model_config_formatting(
                json.loads(attrs[Attr.MODEL_CONFIG])
            ),
            "date_column": attrs["date_column"],
            "control_columns": json.loads(attrs["control_columns"]),
            "channel_columns": json.loads(attrs["channel_columns"]),
            "adstock": _deser(attrs[Attr.ADSTOCK]),
            "saturation": _deser(attrs[Attr.SATURATION]),
            "adstock_first": json.loads(attrs.get("adstock_first", "true")),
            "link": attrs.get(Attr.LINK, "identity"),
            "yearly_seasonality": json.loads(attrs["yearly_seasonality"]),
            "time_varying_intercept": _deser(
                attrs.get(Attr.TIME_VARYING_INTERCEPT, "false")
            ),
            "target_column": attrs["target_column"],
            "time_varying_media": _deser(attrs.get(Attr.TIME_VARYING_MEDIA, "false")),
            "sampler_config": json.loads(attrs[Attr.SAMPLER_CONFIG]),
            "dims": tuple(json.loads(attrs.get("dims", "[]"))),
            "scaling": _deser(attrs.get("scaling", "null")),
            "dag": json.loads(attrs.get("dag", "null")),
            "treatment_nodes": json.loads(attrs.get("treatment_nodes", "null")),
            "outcome_node": json.loads(attrs.get("outcome_node", "null")),
            "cost_per_unit": (
                _deserialize_cost_per_unit(attrs[Attr.COST_PER_UNIT])
                if attrs.get(Attr.COST_PER_UNIT) and attrs[Attr.COST_PER_UNIT] != "null"
                else None
            ),
        }

    @property
    def plot(self) -> MMMPlotSuite | MMMPlotSuiteFacade:
        """Access the plot suite for visualizing MMM results."""
        self._validate_model_was_built()
        self._validate_idata_exists()
        if self.plot_suite == "legacy":
            if not self._plot_suite_warned:
                warnings.warn(
                    "The legacy MMMPlotSuite will be removed in pymc-marketing 2.0.0. "
                    "Set mmm.plot_suite = 'new' to opt in to the new namespace-based API. "
                    "See the migration guide: "
                    "https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_plot_suite_migration_guide.html",
                    FutureWarning,
                    stacklevel=2,
                )
                self._plot_suite_warned = True
            # TODO: We would like to validate the data here for the plot suite using data.validate_or_raise()
            # However the schema is not very flexible and the plot suite is (too) flexible.
            return MMMPlotSuite(data=self.data)
        return MMMPlotSuiteFacade(data=self.data)

    @property
    def plot_interactive(self):  # type: ignore[no-any-return]
        """Access interactive Plotly plotting functionality.

        Returns a factory for creating interactive plots using Plotly.
        Automatically integrates with Component 2 (MMMSummaryFactory)
        to fetch data and apply faceting for custom dimensions.

        Returns
        -------
        MMMPlotlyFactory
            Factory for creating interactive plots

        Examples
        --------
        .. code-block:: python

            # Interactive posterior predictive plot
            fig = mmm.plot_interactive.posterior_predictive()
            fig.show()

            # Contributions with faceting
            fig = mmm.plot_interactive.contributions(facet_col="country")
            fig.show()

            # ROAS bar chart
            fig = mmm.plot_interactive.roas()
            fig.show()

            # Saturation curves
            fig = mmm.plot_interactive.saturation_curves()
            fig.show()

            # Adstock curves
            fig = mmm.plot_interactive.adstock_curves()
            fig.show()

            # Waterfall and channel share (from summary data)
            fig = mmm.plot_interactive.waterfall()
            fig = mmm.plot_interactive.channel_share()
            fig.show()

        See Also
        --------
        MMMPlotSuite : Static matplotlib plotting functionality
        MMMPlotlyFactory : Interactive plotting class documentation
        MMM.summary : Tabular export for custom frontends
        """
        try:
            from pymc_marketing.mmm.plot_interactive import MMMPlotlyFactory
        except ImportError:
            raise ImportError(
                "Plotly is required for interactive plotting. "
                "Install it with: pip install pymc-marketing[plotly]"
            )

        self._validate_model_was_built()
        self._validate_idata_exists()

        return MMMPlotlyFactory(summary=self.summary)

    @property
    def data(self) -> Any:  # type: ignore[no-any-return]
        """Get data wrapper for DataTree access and manipulation.

        Returns a fresh wrapper on each access. The wrapper is lightweight
        and wraps the current state of self.idata.

        Validation is explicit - call `.validate()` or `.validate_or_raise()`
        to check idata structure after modifications.

        Returns
        -------
        MMMIDataWrapper
            Wrapper providing validated access and transformations

        Examples
        --------
        .. code-block:: python

            # Access observed data
            observed = mmm.data.get_target()

            # Get contributions in original scale
            contributions = mmm.data.get_contributions(original_scale=True)

            # Validate after modifications
            mmm.add_original_scale_contribution_variable(["channel_contribution"])
            mmm.data.validate_or_raise()

            # Filter, then aggregate spend over time
            monthly_spend = (
                mmm.data.filter_dates("2024-01-01", "2024-12-31")
                .aggregate_time("monthly")
                .get_channel_spend()
            )

            # Contributions are decomposed per date, then summed per period
            monthly_contributions = mmm.data.filter_dates(
                "2024-01-01", "2024-12-31"
            ).get_contributions(period="monthly")
        """
        self._validate_idata_exists()

        return MMMIDataWrapper.from_mmm(self)

    @validate_call
    def compute_counterfactual_contributions_dataset(
        self,
        central_tendency: Literal["median", "mean"] = "median",
        period: Frequency = "original",
    ) -> xr.Dataset:
        r"""Full-posterior counterfactual contributions as an :class:`xr.Dataset`.

        For each component :math:`j` with value :math:`v_j(t)` in the
        linear predictor, the per-draw contribution is:

        .. math::

            \text{contribution}_j^{(d)}(t)
            = \text{inv}\bigl(\mu^{(d)}(t)\bigr) \cdot s
            - \text{inv}\bigl(\mu^{(d)}(t) - v_j^{(d)}(t)\bigr) \cdot s

        where :math:`\text{inv}` is the inverse link function,
        :math:`s` is ``target_scale``, and :math:`d` indexes a
        posterior draw.  The difference is taken **inside** each draw and
        only afterwards averaged, i.e. the estimand is
        :math:`\mathbb{E}\bigl[\text{inv}(\mu) \cdot s
        - \text{inv}(\mu - v_j) \cdot s\bigr]`, *not*
        :math:`\mathbb{E}[\text{inv}(\mu)] \cdot s
        - \mathbb{E}[\text{inv}(\mu - v_j)] \cdot s`.  By linearity of
        expectation the two posterior means coincide, but only the
        per-draw form yields correct credible intervals.

        **Identity link** (:math:`\text{inv} = \text{id}`):

        .. math::

            \text{contribution}_j^{(d)}(t) = v_j^{(d)}(t) \cdot s

        **Log link** (:math:`\text{inv} = \exp`):

        .. math::

            \text{contribution}_j^{(d)}(t)
            = \bigl[\exp\!\bigl(\mu^{(d)}(t)\bigr)
            - \exp\!\bigl(\mu^{(d)}(t) - v_j^{(d)}(t)\bigr)\bigr] \cdot s

        Here :math:`\exp(\mu)` is the **conditional median** of the
        ``LogNormal`` response, not its mean.  With
        ``central_tendency="mean"`` each per-draw contribution is
        multiplied by :math:`\exp(\sigma^2 / 2)` (the LogNormal
        mean/median ratio), giving a counterfactual on the
        conditional-mean scale :math:`\mathbb{E}[y \mid \mu, \sigma]`.
        The factor cancels in component *shares* and does not change the
        budget-optimisation optimum, but it does shift absolute
        contributions.

        Note also that :math:`\mathbb{E}[\cdot]` above denotes averaging
        over posterior draws, not the likelihood expectation.

        The returned dataset retains the full ``(chain, draw)``
        dimensions so that downstream code can compute arbitrary
        summaries (HDI, quantiles, etc.).

        With a ``period``, the per-date, per-draw contributions above are
        summed over the dates :math:`t \in T` of each period:

        .. math::

            \text{contribution}_j^{(d)}(T)
            = \sum_{t \in T} \bigl[\text{inv}\bigl(\mu^{(d)}(t)\bigr)
            - \text{inv}\bigl(\mu^{(d)}(t) - v_j^{(d)}(t)\bigr)\bigr] \cdot s

        The decomposition runs on the original dates and the sum comes
        afterwards.  Under the log link the order matters:
        :math:`\exp(\sum_t \mu_t) - \exp(\sum_t \mu_t - \sum_t v_t)` is not
        :math:`\sum_t [\exp(\mu_t) - \exp(\mu_t - v_t)]`, so decomposing
        time-aggregated data (e.g. after
        :meth:`MMMIDataWrapper.aggregate_time`) is wrong.  Under the
        identity link both orders agree.  A time-invariant intercept is added
        to :math:`\mu` in every period, so it is counted once per date of the
        period, as :meth:`MMMIDataWrapper.get_contributions` with a
        ``period`` does.

        This is the **counterfactual** decomposition: per-component
        ``what-if-removed`` lifts that, under the log link, do *not* sum
        to :math:`\hat y` (interactions are counted by every component
        they touch), per date and therefore per period as well.  For a
        **conserving** decomposition whose components sum exactly to
        :math:`\hat y`, see :meth:`MMMIDataWrapper.get_contributions`.

        Parameters
        ----------
        central_tendency : {"median", "mean"}, default "median"
            Response summary the counterfactual is expressed on.  Under the
            identity link the two coincide for most likelihoods, but not for
            ``TruncatedNormal``, where clipping shifts the mean off ``mu``.
            For the log link, ``"median"`` uses :math:`\exp(\mu)` and
            ``"mean"`` applies the :math:`\exp(\sigma^2 / 2)` correction.
            A wrapped likelihood (``Censored``, ``Scaled``) is refused under
            ``"mean"`` on either link, because the wrapper moves the observed
            mean off any ``mu``-based quantity.
            Applied per date, before any ``period`` sum.
        period : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}, default "original"
            Time period to sum the per-date contributions over, per draw.
            ``"original"`` keeps every date, ``"all_time"`` removes the
            ``date`` dim. A period shorter than the spacing of the dates
            (e.g. ``"weekly"`` on monthly data) leaves empty periods, which
            are ``NaN``.

        Returns
        -------
        xr.Dataset
            One data variable per component (channels, controls,
            ``yearly_seasonality``, any ``mu_effects``, ``intercept``).
            Dimensions are ``(chain, draw, date, ...)`` where ``...`` are
            any extra model dimensions (e.g. ``geo``).  With a ``period``,
            ``date`` holds the last calendar day of each period (a Sunday for
            ``"weekly"``), which can fall after the last observed date;
            ``"all_time"`` has no ``date`` dim.  Under the identity link a
            time-invariant ``intercept`` has no ``date`` dim with
            ``"original"`` and the ``date`` dim of the periods otherwise.

        Raises
        ------
        ValueError
            If ``central_tendency`` or ``period`` is not one of the listed
            values (a :class:`pydantic.ValidationError`, raised before any
            computation), if the model has not been fitted (no ``idata``),
            or if ``central_tendency="mean"`` with a wrapped likelihood.

        Examples
        --------
        .. code-block:: python

            mmm.fit(X, y)
            ds = mmm.compute_counterfactual_contributions_dataset()

            # Posterior mean (same as compute_mean_contributions_over_time)
            ds.mean(("chain", "draw"))

            # 94 % HDI per component
            import arviz as az

            az.hdi(ds)

            # Per quarter and for the whole window, with credible intervals.
            # Decompose first, sum afterwards: do not aggregate the data over
            # time and decompose the result.
            quarterly = mmm.compute_counterfactual_contributions_dataset(
                period="quarterly"
            )
            az.hdi(quarterly)
            total = mmm.compute_counterfactual_contributions_dataset(period="all_time")

        See Also
        --------
        compute_mean_contributions_over_time :
            Convenience wrapper returning the posterior-mean as a
            ``pd.DataFrame``.
        """
        self._validate_idata_exists()

        idata: xr.DataTree = cast(xr.DataTree, self.idata)
        posterior: xr.Dataset = idata["/posterior"].dataset
        target_scale: xr.DataArray = idata.constant_data[Var.TARGET_SCALE].squeeze(
            drop=True
        )

        counterfactual_fn: Callable[[xr.DataArray], xr.DataArray]

        if self.link == LinkFunction.LOG:
            mu_total: xr.DataArray = posterior[Var.MU]

            def _log_counterfactual(component: xr.DataArray) -> xr.DataArray:
                return log_counterfactual_remove_component(
                    mu_total=mu_total,
                    component=component,
                    target_scale=target_scale,
                )

            counterfactual_fn = _log_counterfactual
        else:

            def _identity_counterfactual(component: xr.DataArray) -> xr.DataArray:
                return identity_counterfactual_component(
                    component=component,
                    target_scale=target_scale,
                )

            counterfactual_fn = _identity_counterfactual

        parts: dict[str, xr.DataArray] = {}

        channel_da: xr.DataArray = posterior[Var.CHANNEL_CONTRIBUTION]
        for ch in channel_da.coords[Dim.CHANNEL].values:
            ch_comp = channel_da.sel(channel=ch).drop_vars(Dim.CHANNEL, errors="ignore")
            parts[str(ch)] = counterfactual_fn(ch_comp)

        if Var.CONTROL_CONTRIBUTION in posterior:
            control_da: xr.DataArray = posterior[Var.CONTROL_CONTRIBUTION]
            for ctrl in control_da.coords[Dim.CONTROL].values:
                ctrl_comp = control_da.sel(control=ctrl).drop_vars(
                    Dim.CONTROL, errors="ignore"
                )
                parts[str(ctrl)] = counterfactual_fn(ctrl_comp)

        if Var.YEARLY_SEASONALITY_CONTRIBUTION in posterior:
            parts["yearly_seasonality"] = counterfactual_fn(
                posterior[Var.YEARLY_SEASONALITY_CONTRIBUTION]
            )

        for mu_effect in self.mu_effects:
            var_name = mu_effect.contribution_var_name
            label = (
                var_name[: -len("_contribution")]
                if var_name.endswith("_contribution")
                else var_name
            )
            if var_name in posterior:
                parts[label] = counterfactual_fn(posterior[var_name])
            else:
                warnings.warn(
                    f"mu_effect contribution '{var_name}' was not found in the "
                    f"posterior, so it is excluded from the decomposition. Its "
                    f"effect is still present in 'mu'.",
                    UserWarning,
                    stacklevel=2,
                )

        parts[BASELINE_PART] = counterfactual_fn(posterior[Var.INTERCEPT_CONTRIBUTION])

        dataset = xr.Dataset(parts)

        if central_tendency == "mean":
            dataset = self._link_spec.to_mean_scale(
                dataset,
                posterior,
                self.model_config["likelihood"],
                target_scale,
                self.output_var,
            )

        # Decompose per date first, then sum over the dates of each period: under
        # the log link the inverse link is nonlinear in mu, so the other order is
        # wrong. A time-invariant intercept is counted once per observed date.
        return sum_contributions_over_time(dataset, period)

    @validate_call
    def compute_mean_contributions_over_time(
        self,
        central_tendency: Literal["median", "mean"] = "median",
        period: Frequency = "original",
    ) -> pd.DataFrame:
        r"""Posterior-mean counterfactual contributions as a DataFrame.

        Convenience wrapper around
        :meth:`compute_counterfactual_contributions_dataset` that
        averages over ``(chain, draw)`` and returns a flat
        ``pd.DataFrame``.

        Each column answers a counterfactual question: *"how much would
        the predicted* :math:`\hat y(t)` *decrease if we removed this
        component?"*

        Formally, for component :math:`j` with value :math:`v_j(t)` in
        the linear predictor:

        .. math::

            \text{contribution}_j(t)
            = \mathbb{E}\bigl[\text{inv}(\mu) \cdot s
            - \text{inv}(\mu - v_j) \cdot s\bigr]

        where :math:`\text{inv}` is the inverse link function and
        :math:`s` is ``target_scale``.  The difference is formed per
        draw before averaging; by linearity of expectation this equals
        :math:`\mathbb{E}[\text{inv}(\mu)] \cdot s
        - \mathbb{E}[\text{inv}(\mu - v_j)] \cdot s` for the posterior
        mean returned here, while keeping the full-posterior form
        (see :meth:`compute_counterfactual_contributions_dataset`)
        correct for credible intervals.

        For **identity-link** (additive) models this reduces to
        :math:`\mathbb{E}[v_j] \cdot s`, and the columns sum exactly
        to :math:`\hat y(t)`.

        For **log-link** (multiplicative) models this computes a genuine
        per-component counterfactual.  Because interaction effects are
        counted by every component that participates in them, the columns
        sum to *more* than :math:`\hat y(t)`, per date and per ``period``
        alike.  This is an expected property of per-component
        counterfactuals in a multiplicative model, not a defect.  Under the
        log link :math:`\exp(\mu)` is the conditional **median**; pass
        ``central_tendency="mean"`` for the conditional-mean scale (see
        :meth:`compute_counterfactual_contributions_dataset`).

        With a ``period`` each row holds the per-date contributions summed
        over the dates of the period.  The decomposition runs on the
        original dates and the sum comes afterwards, which the log link
        requires (see :meth:`compute_counterfactual_contributions_dataset`).

        This method does **not** require
        :meth:`add_original_scale_contribution_variable` to have been
        called.

        Parameters
        ----------
        central_tendency : {"median", "mean"}, default "median"
            Forwarded to
            :meth:`compute_counterfactual_contributions_dataset`.
        period : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}, default "original"
            Forwarded to
            :meth:`compute_counterfactual_contributions_dataset`; one row per
            period (x extra dims) instead of one per date.

        Returns
        -------
        pd.DataFrame
            Wide-format DataFrame with one row per observation (date x extra
            dims), or per period (x extra dims) with a ``period``.  Columns
            include:

            - ``date`` -- date coordinate; the last calendar day of each
              period with a ``period``, absent with ``"all_time"``
            - Extra dimension columns (e.g. ``geo``) when the model is
              multidimensional
            - One column per channel (named after channel coordinate labels)
            - One column per control variable (if present)
            - ``yearly_seasonality`` (if yearly seasonality is enabled)
            - One column per ``mu_effect`` (if present)
            - ``intercept``

        Raises
        ------
        ValueError
            If ``central_tendency`` or ``period`` is not one of the listed
            values (a :class:`pydantic.ValidationError`, raised before any
            computation), or if the model has not been fitted (no ``idata``).

        Examples
        --------
        .. code-block:: python

            mmm.fit(X, y)
            contributions_df = mmm.compute_mean_contributions_over_time()

            # One row per month (x extra dims); one row per extra dim with
            # period="all_time"
            monthly_df = mmm.compute_mean_contributions_over_time(period="monthly")

        See Also
        --------
        compute_counterfactual_contributions_dataset :
            Full posterior as an ``xr.Dataset`` (retains chain/draw dims).
        add_original_scale_contribution_variable :
            Pre-compute original-scale deterministics inside the model graph.
        MMMIDataWrapper.get_contributions :
            Full posterior contributions as an ``xr.Dataset``.
        """
        self._validate_idata_exists()

        dataset: xr.Dataset = self.compute_counterfactual_contributions_dataset(
            central_tendency=central_tendency, period=period
        )
        posterior_mean = dataset.mean(("chain", "draw"))
        if not posterior_mean.dims:
            # period="all_time" without extra dims: a single row
            return posterior_mean.to_pandas().to_frame().T.reset_index(drop=True)
        return posterior_mean.to_dataframe().reset_index()

    @property
    def summary(self) -> Any:  # type: ignore[no-any-return]
        """Access summary DataFrame generation functionality.

        Returns a factory for creating summary DataFrames from the model's
        DataTree with configurable defaults for HDI levels and output format.

        Returns a fresh factory on each access. The factory includes both
        data and model, enabling all summary methods including transformation curves.

        Returns
        -------
        MMMSummaryFactory
            Factory providing methods for different summary types

        Examples
        --------
        .. code-block:: python

            # Get contribution summary (default: pandas, 94% HDI)
            df = mmm.summary.contributions()

            # Get ROAS summary
            df = mmm.summary.roas()

            # Get saturation curves (requires model - provided automatically)
            df = mmm.summary.saturation_curves(n_points=50)

            # Get adstock curves
            df = mmm.summary.adstock_curves(max_lag=15)

            # Get posterior predictive with custom settings
            df = mmm.summary.posterior_predictive(
                hdi_probs=[0.80, 0.94], frequency="monthly", output_format="polars"
            )

            # Create factory with different defaults (direct instantiation)
            from pymc_marketing.mmm.summary import MMMSummaryFactory

            polars_factory = MMMSummaryFactory(
                mmm.data, model=mmm, hdi_probs=[0.50, 0.94], output_format="polars"
            )
            df = polars_factory.contributions()  # Uses configured defaults

            # Get change over time
            df = mmm.summary.change_over_time()

            # Frontend-ready export (library-agnostic JSON)
            records = mmm.summary.contributions().to_dict(orient="records")

            # Decomposition and diagnostics summaries
            df = mmm.summary.waterfall()
            df = mmm.summary.channel_share_hdi()
            df = mmm.summary.prior_predictive()
            df = mmm.summary.residuals_over_time()
            df = mmm.summary.residuals_distribution()
            df = mmm.summary.prior_vs_posterior()
            df = mmm.summary.saturation_scatterplot()
            df = mmm.summary.sensitivity_analysis()

            # JSON-safe export (ISO dates, native Python types)
            from pymc_marketing.mmm.summary import dataframe_to_json_records

            records = dataframe_to_json_records(mmm.summary.contributions())

        See Also
        --------
        MMMSummaryFactory : Factory class documentation
        pymc_marketing.mmm.summary : Module with all factory functions
        dataframe_to_json_records : JSON-serializable record export helper
        """
        from pymc_marketing.mmm.summary import MMMSummaryFactory

        self._validate_idata_exists()
        return MMMSummaryFactory(self.data, model=self)  # Pass both data and model

    @property
    def default_model_config(self) -> dict:
        """Define the default model configuration."""
        base_config = {
            "intercept": self._link_spec.default_intercept(self.dims),
            "likelihood": self._link_spec.default_likelihood(self.dims),
            "gamma_control": Prior(
                "Normal", mu=0, sigma=2, dims=(*self.dims, Dim.CONTROL)
            ),
            "gamma_fourier": Prior(
                "Laplace", mu=0, b=1, dims=(*self.dims, Dim.FOURIER_MODE)
            ),
        }

        if self.time_varying_intercept:
            base_config["intercept_tvp_config"] = HSGPKwargs(
                m=200,
                L=None,
                eta_lam=1,
                ls_mu=5,
                ls_sigma=10,
                cov_func=None,
            )
        if self.time_varying_media:
            base_config["media_tvp_config"] = HSGPKwargs(
                m=200,
                L=None,
                eta_lam=1,
                ls_mu=5,
                ls_sigma=10,
                cov_func=None,
            )

        return {
            **base_config,
            **self.adstock.model_config,
            **self.saturation.model_config,
        }

    @property
    def frozen_deterministics(self) -> list[str]:
        """Deterministic variables that must be frozen at posterior values.

        These are Deterministics whose computation involves a reduction over
        a dimension (e.g. date) whose size may change during out-of-sample
        evaluation.  Recomputing them with a different dimension size would
        give wrong results; instead their posterior values should be
        substituted directly.

        They include the names each mu effect declares through
        :attr:`MuEffect.frozen_deterministics`.
        """
        names: list[str] = []
        if self.time_varying_intercept:
            names.extend(
                SoftPlusHSGP.deterministics_to_replace("intercept_latent_process")
            )
        if self.time_varying_media:
            names.extend(
                SoftPlusHSGP.deterministics_to_replace(
                    "media_temporal_latent_multiplier"
                )
            )
        for effect in self.mu_effects:
            # A duck-typed effect, which the additive-effect module allows, may not
            # define the hook.
            names.extend(getattr(effect, "frozen_deterministics", []))
        return names

    def _validate_idata_exists(self) -> None:
        """Validate that the idata exists."""
        if not hasattr(self, "idata") or self.idata is None:
            raise ValueError("idata does not exist. Build the model first and fit.")

    def _reindex_dataset_to_user_order(self, dataset: xr.Dataset) -> xr.Dataset:
        """Restore user-provided coordinate ordering after xr.merge.

        ``xr.merge`` alphabetically sorts coordinates. This method restores
        the original user-provided ordering for channel and control
        coordinates, which is critical because ``pm.set_data`` performs
        positional (not label-based) assignment.
        """
        dataset = dataset.reindex(channel=self.channel_columns)
        if self.control_columns is not None:
            dataset = dataset.reindex(control=self.control_columns)
        return dataset

    def _reindex_custom_dims(self, dataset: xr.Dataset) -> xr.Dataset:
        """Put custom dims in the label order set by :meth:`build_from_idata`.

        A no-op unless a loaded posterior fixed the order in
        ``self._custom_dim_order``.

        Raises
        ------
        ValueError
            If the labels of a custom dim differ from those of the posterior.
        """
        for dim, labels in self._custom_dim_order.items():
            present = dataset.indexes[dim]
            if set(present) != set(labels):
                raise ValueError(
                    f"Cannot rebuild the model: the {dim!r} labels of the data "
                    f"({present.tolist()}) differ from those of the posterior "
                    f"({labels.tolist()})."
                )
            dataset = dataset.reindex({dim: labels})
        return dataset

    def _generate_and_preprocess_model_data(
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
    ):
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError(
                    f"y as DataFrame must have exactly one column, got {y.shape[1]}"
                )
            y = y.squeeze(axis=1)

        if (
            isinstance(y, np.ndarray)
            and isinstance(X, pd.DataFrame)
            and len(y) != len(X)
        ):
            raise ValueError(
                "y length must match X when passed as ndarray"
                f" (got len(y)={len(y)} and len(X)={len(X)})"
            )

        if (
            isinstance(y, pd.Series)
            and y.name is not None
            and y.name != self.target_column
        ):
            raise ValueError(
                f"y has name '{y.name}' but the model's target_column is "
                f"'{self.target_column}'. Pass an unnamed Series or rename "
                f"it to '{self.target_column}'."
            )

        self.X = X

        self.xarray_dataset = to_mmm_dataset(
            X,
            y,
            date_column=self.date_column,
            dims=self.dims,
            channel_columns=self.channel_columns,
            control_columns=self.control_columns,
            extra_vars=self._effect_extra_vars(X),
            target_column=self.target_column,
        ).fillna(0)
        self.xarray_dataset = self._reindex_custom_dims(self.xarray_dataset)

        self.xarray_dataset[DatasetVar.CHANNEL] = self.xarray_dataset[
            DatasetVar.CHANNEL
        ].astype(float)
        # Integer control columns (0/1 flags) would otherwise make `control_data`
        # an int node, and later values written into it would be truncated.
        if DatasetVar.CONTROL in self.xarray_dataset:
            self.xarray_dataset[DatasetVar.CONTROL] = self.xarray_dataset[
                DatasetVar.CONTROL
            ].astype(float)

        self.model_coords = {
            dim: self.xarray_dataset.coords[dim].values
            for dim in self.xarray_dataset.coords.dims
        }

        if bool(self.time_varying_intercept) or bool(self.time_varying_media):
            dates = pd.DatetimeIndex(self.xarray_dataset.coords[Dim.DATE].values)
            self._time_index = xr.DataArray(np.arange(len(dates)), dims=(Dim.DATE,))
            self._time_resolution = (dates[1] - dates[0]).days

    @property
    def y(self) -> npt.NDArray[np.floating]:
        """Return the target values as a numpy array.

        Backwards-compatible accessor for the ``_target`` variable in
        the internal ``xr.Dataset``, laid out ``("date", *dims)``.
        """
        self._validate_model_was_built()
        return cast(
            npt.NDArray[np.floating],
            self.xarray_dataset[DatasetVar.TARGET].values,
        )

    def forward_pass(
        self,
        x: XTensorLike,
        dims: tuple[str, ...],
    ) -> XTensorVariable:
        """Transform channel input into target contributions of each channel.

        This method handles the ordering of the adstock and saturation
        transformations.

        This method must be called from without a pm.Model context but not
        necessarily in the instance's model. A dim named "channel" is required
        associated with the number of columns of `x`.

        Parameters
        ----------
        x : XTensorLike
            The channel input which could be spends or impressions

        Returns
        -------
        The contributions associated with the channel input

        Examples
        --------
        .. code-block:: python

            mmm = MMM(
                date_column="date_week",
                channel_columns=["channel_1", "channel_2"],
                target_column="target",
            )

        """
        first, second = (
            (self.adstock, self.saturation)
            if self.adstock_first
            else (self.saturation, self.adstock)
        )

        return second.apply(x=first.apply(x=x, core_dim=Dim.DATE), core_dim=Dim.DATE)

    def _compute_scales(self) -> None:
        """Compute and save scaling factors for channels and target."""
        self.scalers = xr.Dataset()

        self.scalers[DatasetVar.CHANNEL] = self._compute_scale_for_variable(
            self.xarray_dataset[DatasetVar.CHANNEL],
            self.scaling.channel,
        )
        self.scalers[DatasetVar.TARGET] = self._compute_scale_for_variable(
            self.xarray_dataset[DatasetVar.TARGET],
            self.scaling.target,
        )

        # Scale-sensitive saturations (e.g. LogSaturation) must see raw spend
        # so their coefficients keep their intended interpretation. Forcing the
        # channel scale to one feeds raw data to the forward pass (because
        # ``channel_data / 1 == channel_data``) and keeps every downstream
        # consumer of ``channel_scale`` -- including the budget optimizer --
        # consistent without any special-casing.
        if getattr(self.saturation, "requires_unscaled_input", False):
            if self._channel_scaling_explicit:
                warnings.warn(
                    f"Saturation {type(self.saturation).__name__} requires "
                    "unscaled channel inputs, so the channel scaling you "
                    "configured is ignored and channel_scale is set to 1. "
                    "This preserves the elasticity interpretation of the "
                    "coefficients, which would otherwise change under "
                    "multiplicative rescaling of the inputs.",
                    UserWarning,
                    stacklevel=2,
                )
            self.scalers[DatasetVar.CHANNEL] = xr.ones_like(
                self.scalers[DatasetVar.CHANNEL]
            )

    def _compute_scale_for_variable(
        self,
        data: xr.DataArray,
        scaling: VariableScaling,
    ) -> xr.DataArray:
        """Compute or construct a scale array for a single variable.

        Parameters
        ----------
        data : xr.DataArray
            The raw data variable from :attr:`xarray_dataset`.
        scaling : VariableScaling
            The scaling configuration for this variable.

        Returns
        -------
        xr.DataArray
            Scale factors with the reduction dims removed.
        """
        reduce_dims = (Dim.DATE, *scaling.dims)

        if isinstance(scaling, FixedScaling):
            scale = self._build_fixed_scale(data, scaling, reduce_dims)
        else:
            method_fn = getattr(data, scaling.method)
            scale = method_fn(dim=reduce_dims)

        return scale

    def _build_fixed_scale(
        self,
        data: xr.DataArray,
        scaling: FixedScaling,
        reduce_dims: tuple[str, ...],
    ) -> xr.DataArray:
        """Build a scale DataArray from a FixedScaling configuration."""
        if isinstance(scaling.value, dict):
            return self._build_fixed_scale_from_dict(data, scaling, reduce_dims)
        if isinstance(scaling.value, xr.DataArray):
            return self._align_fixed_scale_dataarray(data, scaling.value, reduce_dims)
        return xr.DataArray(float(scaling.value))

    def _build_fixed_scale_from_dict(
        self,
        data: xr.DataArray,
        scaling: FixedScaling,
        reduce_dims: tuple[str, ...],
    ) -> xr.DataArray:
        value_map = cast(dict[str, float], scaling.value)
        remaining_dims = [d for d in data.dims if d not in reduce_dims]
        if len(remaining_dims) != 1:
            raise ValueError(
                f"dict-valued fixed scaling requires exactly one remaining dimension "
                f"after reduction over {reduce_dims!r}; got {remaining_dims!r}. "
                f"Use an xarray.DataArray with dims {tuple(remaining_dims)!r} for "
                f"multi-dimensional fixed scales."
            )

        dim_name = remaining_dims[0]
        coords = data.coords[dim_name].values
        coord_labels = {str(c) for c in coords}
        provided_keys = set(value_map.keys())
        missing = coord_labels - provided_keys
        extra = provided_keys - coord_labels
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing keys: {sorted(missing)}")
            if extra:
                parts.append(f"unexpected keys: {sorted(extra)}")
            raise ValueError(
                f"Fixed scaling dict keys for dimension "
                f"'{dim_name}' do not match coordinate labels. "
                f"{'; '.join(parts)}. "
                f"Expected: {sorted(coord_labels)}."
            )

        values = np.array([value_map[str(c)] for c in coords])
        return xr.DataArray(
            values,
            dims=(dim_name,),
            coords={dim_name: coords},
        )

    def _align_fixed_scale_dataarray(
        self,
        data: xr.DataArray,
        user_scale: xr.DataArray,
        reduce_dims: tuple[str, ...],
    ) -> xr.DataArray:
        """Match a user-supplied scale grid to the reduced data grid by label.

        Parameters
        ----------
        data : xr.DataArray
            The raw data variable from :attr:`xarray_dataset`.
        user_scale : xr.DataArray
            The ``FixedScaling.value`` array. Its dimensions must be a subset of
            the dimensions left after reducing ``data`` over ``reduce_dims``.
        reduce_dims : tuple of str
            Dimensions reduced away by the scaling.

        Returns
        -------
        xr.DataArray
            Scale factors on the reduced data grid, in its label and dimension
            order, so that position-based consumers such as ``pmd.Data`` see
            the value the user gave for each label.

        Raises
        ------
        ValueError
            If ``user_scale`` has a dimension the reduced grid lacks, a
            dimension without coordinate labels, duplicate labels, or lacks a
            label of the reduced grid.

        Notes
        -----
        Labels the reduced grid does not have are ignored, unlike
        :func:`~pymc_marketing.mmm.optimization_variables.align_to_model_coords`
        and the ``dict`` form of :class:`FixedScaling`, which reject them. A
        stored scale table may cover more cells than the data of any one
        model (e.g. a table over every geo used for a model fitted on a
        subset), and such tables were accepted before label matching was
        added.
        """
        template = data.max(dim=reduce_dims, skipna=True).astype(float)
        scale = user_scale.astype(float)
        unexpected = [dim for dim in scale.dims if dim not in template.dims]
        if unexpected:
            raise ValueError(
                f"Fixed scaling DataArray dims {unexpected} do not align with the "
                f"data grid after reduction over {reduce_dims!r}; expected a subset "
                f"of {template.dims}."
            )
        indexers: dict[Hashable, pd.Index] = {}
        for dim in scale.dims:
            if dim not in scale.indexes:
                raise ValueError(
                    f"Fixed scaling DataArray has no coordinate labels on dimension "
                    f"'{dim}'; add coordinates so values can be matched to the "
                    "model by label."
                )
            labels = scale.indexes[dim]
            if not labels.is_unique:
                duplicated = labels[labels.duplicated()].unique().tolist()
                raise ValueError(
                    f"Fixed scaling DataArray has duplicate labels {duplicated} "
                    f"on dimension '{dim}'."
                )
            model_labels = template.indexes[dim]
            missing = model_labels.difference(labels, sort=False)
            if len(missing):
                raise ValueError(
                    "Fixed scaling DataArray does not align with the data grid: "
                    f"missing labels {missing.tolist()} on dimension '{dim}'. "
                    f"Got labels: {labels.tolist()}; expected: "
                    f"{model_labels.tolist()}."
                )
            indexers[dim] = model_labels
        return xr.zeros_like(template, dtype=float) + scale.sel(indexers)

    def get_scales_as_xarray(self) -> dict[str, xr.DataArray]:
        """Return the saved scaling factors as xarray DataArrays.

        Returns
        -------
        dict[str, xr.DataArray]
            A dictionary containing the scaling factors for channels and target.

        Examples
        --------
        .. code-block:: python

            mmm = MMM(
                date_column="date_week",
                channel_columns=["channel_1", "channel_2"],
                target_column="target",
            )
            mmm.build_model(X, y)
            mmm.get_scales_as_xarray()

        """
        if not hasattr(self, "scalers"):
            raise ValueError(
                "Scales have not been computed yet. Build the model first."
            )

        return {
            Var.CHANNEL_SCALE: self.scalers._channel,
            Var.TARGET_SCALE: self.scalers._target,
        }

    def _validate_model_was_built(self) -> None:
        """Validate that the model was built."""
        if not hasattr(self, "model"):
            raise ValueError(
                "Model was not built. Build the model first using MMM.build_model()"
            )

    def scaled_channel(self, channel: str) -> XTensorVariable:
        """Return scaled spend for a single channel by name.

        Indexes ``channel_data_scaled`` by the model's ``channel`` coordinate,
        which is the axis of the tensor and follows ``channel_columns`` for
        every input type.

        Parameters
        ----------
        channel : str
            Channel name present on the model's ``channel`` coordinate.

        Returns
        -------
        XTensorVariable
            Scaled channel spend with the ``channel`` dimension dropped.

        Raises
        ------
        ValueError
            If the model has not been built or *channel* is not in the
            model's ``channel`` coordinate.
        """
        self._validate_model_was_built()
        channels = list(self.model_coords[Dim.CHANNEL])
        try:
            channel_idx = channels.index(channel)
        except ValueError as err:
            raise ValueError(
                f"Channel {channel!r} not in model channel coords {channels!r}."
            ) from err
        return self.channel_data_scaled.isel(channel=channel_idx)

    def _validate_contribution_variable(self, var: str) -> None:
        """Validate that the variable ends with "_contribution" and is in the model."""
        if not (var.endswith("_contribution") or var == self.output_var):
            raise ValueError(
                f"Variable {var} must end with '_contribution' or be {self.output_var}"
            )

        if var not in self.model.named_vars:
            raise ValueError(f"Variable {var} is not in the model")

    def add_original_scale_contribution_variable(
        self: Self,
        var: list[str],
    ) -> Self:
        """Add ``pmd.Deterministic`` nodes that map model variables to original scale.

        Each ``{var}_original_scale`` is the link's ``original_scale_transform``
        of the variable (identity: ``variable * target_scale``; log:
        ``exp(variable) * target_scale``), except for the output variable.
        The likelihood observes ``target / target_scale`` under every link, so
        ``y`` already lives on the response scale and ``y_original_scale`` is
        ``y * target_scale`` whatever the link: the predictive draws of the
        target in its original units, with observation noise. Read them from
        ``posterior_predictive`` (or ``prior``, after
        :meth:`sample_prior_predictive`). The copy in ``posterior`` is a
        forward draw taken while computing the fit-time Deterministics and is
        not reproducible across fits. The noise-free prediction on the
        original scale is ``mu_original_scale`` (registered by
        :meth:`build_model` under ``link="log"``, where it is the LogNormal
        median; use ``mmm.data.to_original_scale("mu")`` under either link).

        .. warning::
            For **log-link** models, applying this to an individual component
            (e.g. ``channel_contribution``) yields ``exp(variable) *
            target_scale`` -- a bare *multiplicative factor* on the response
            scale, **not** that component's incremental contribution to
            :math:`y`.  Because components combine multiplicatively under the
            log link, a single component has no standalone additive
            contribution.  For per-component contributions use
            :meth:`compute_counterfactual_contributions_dataset` (or the
            conserving :meth:`MMMIDataWrapper.get_contributions`).

        Parameters
        ----------
        var : list[str]
            The variables to add the original scale contribution variable.

        Examples
        --------
        .. code-block:: python

            model.add_original_scale_contribution_variable(
                var=["channel_contribution", "total_media_contribution", "y"]
            )

        """
        self._validate_model_was_built()

        if self.link == LinkFunction.LOG:
            non_output_vars = [v for v in var if v != self.output_var]
            if non_output_vars:
                warnings.warn(
                    "Under link='log', the *_original_scale variables for "
                    f"per-component inputs {non_output_vars} are multiplicative "
                    "factors exp(variable) * target_scale, not additive "
                    "contributions to y. For contributions use "
                    "compute_counterfactual_contributions_dataset() or "
                    "MMMIDataWrapper.get_contributions().",
                    UserWarning,
                    stacklevel=2,
                )

        target_scale = self.model[Var.TARGET_SCALE]

        with self.model:
            for v in var:
                self._validate_contribution_variable(v)
                name = original_scale_name(v)

                if name in self.model.named_vars:
                    warnings.warn(
                        f"{name} already in the model, skipping.",
                        stacklevel=2,
                    )
                    continue

                # The likelihood observes target / target_scale under every
                # link, so the output variable is already on the response
                # scale: no inverse link, unlike the linear-predictor terms.
                if v == self.output_var:
                    value = self.model[v] * target_scale
                else:
                    value = self._link_spec.original_scale_transform(
                        self.model[v], target_scale
                    )

                pmd.Deterministic(
                    name, value.transpose(Dim.DATE, ..., missing_dims="ignore")
                )

        return self

    def _get_sampling_model(self) -> pm.Model:
        return freeze_dims_and_data(self.model)

    def fit(  # type: ignore[override]
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
        *,
        method: SamplingMethod = "mcmc",
        progressbar: bool | None = None,
        random_seed: RandomState | None = None,
        sample_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> xr.DataTree:
        """Fit the model and inject cost_per_unit metadata if provided.

        Delegates to the parent ``fit()`` and then injects the parsed
        ``cost_per_unit`` DataArray into ``idata.constant_data``.

        Parameters
        ----------
        X : pd.DataFrame or xr.Dataset or xr.DataArray
            Training input samples, in any form :meth:`build_model` accepts:

            - a :class:`pd.DataFrame` with the ``target_column`` column and no ``y``;
            - a :class:`pd.DataFrame` and a separate ``y``;
            - an :class:`xr.Dataset` with a ``"target"`` (or ``"_target"``)
              variable and no ``y``;
            - an :class:`xr.Dataset` or :class:`xr.DataArray` and ``y`` as an
              :class:`xr.DataArray` on ``date`` and ``dims``.

            ``idata.fit_data`` holds one variable per column of ``X`` (per channel
            and control for xarray input) plus the target under
            ``target_column``, on ``(date_column, *dims)``. The data that
            mu_effects read is stored with its own dims, which can differ. A
            variable on other dims makes
            ``idata.fit_data.to_dataset().to_dataframe()`` repeat every other
            variable along them. See :meth:`create_fit_data`.
        y : pd.Series or xr.DataArray or np.ndarray or None
            Target values. Required unless ``X`` carries the target.
        method : str
            Method used to fit the model. One of ``"mcmc"``, ``"map"``, ``"demz"``,
            ``"advi"`` or ``"fullrank_advi"``.
        progressbar : bool, optional
            Whether to show the progress bar.
        random_seed : RandomState, optional
            Random seed for reproducibility.
        sample_kwargs : dict, optional
            Only used by the variational methods; forwarded to ``Approximation.sample``
            (e.g. ``{"draws": 1_000}``).
        **kwargs : Any
            Additional keyword arguments passed to the sampler.

        Returns
        -------
        xr.DataTree
            Inference data of the fitted model.

        Raises
        ------
        ValueError
            If the model carries cost-per-target calibration, or lift tests
            over windows or under time-varying media or the log link, and ``X``
            has dates or dimension labels other than those the model was built with; the built model is reused, and its
            calibration covers only those.

        Notes
        -----
        Calibration added with :meth:`add_lift_test_measurements` or
        :meth:`add_cost_per_target_calibration` is recorded with the posterior:
        the rows and options in ``idata.attrs``, and the cost-per-target spend
        in the ``cost_per_target_spend`` group, one variable per distinct spend
        array. :meth:`build_from_idata` replays them when the model is loaded.

        Each mu effect's supplementary groups, from its ``idata_groups``, are stored
        too, replacing those of an earlier fit, so the idata holds the data the
        effects were fitted with.
        """
        # A refit replaces the posterior and can move its coordinate labels, which
        # the evaluator's shared binding would refuse; build against it from scratch.
        self._clear_incrementality_evaluator_cache()
        if hasattr(self, "model") and self._target_is_placeholder:
            warnings.warn(
                "The model was built by `sample_prior_predictive` with a "
                "placeholder target of ones because no `y` was given, and "
                "`fit` reuses an existing model without refreshing its observed "
                "target (see issue #2956). The posterior will be fit to the "
                "placeholder, not to `y`. Build the model with the real target "
                "first, or fit a fresh instance.",
                UserWarning,
                stacklevel=2,
            )
        idata = super().fit(
            X,
            y,
            method=method,
            progressbar=progressbar,
            random_seed=random_seed,
            sample_kwargs=sample_kwargs,
            **kwargs,
        )
        # Snapshot the calibration spend alongside the records that
        # ``set_idata_attrs`` just wrote, replacing any group left by an
        # earlier fit so the file never carries spend of a calibration that is
        # no longer in the graph.
        if COST_PER_TARGET_SPEND_GROUP in idata.children:
            del idata[COST_PER_TARGET_SPEND_GROUP]
        if self._cost_per_target_spend:
            idata[f"/{COST_PER_TARGET_SPEND_GROUP}"] = xr.Dataset(
                self._cost_per_target_spend
            )
        self._store_effect_idata_groups(idata, replace=True)
        if self._cost_per_unit_input is not None:
            self.set_cost_per_unit(self._cost_per_unit_input)
        return idata

    def build_model(  # type: ignore[override]
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
        **kwargs,
    ) -> None:
        """Build a probabilistic model using PyMC for marketing mix modeling.

        The model incorporates channels, control variables, and Fourier components, applying
        adstock and saturation transformations to the channel data. The final model is
        constructed with multiple factors contributing to the response variable.

        Parameters
        ----------
        X : pd.DataFrame, xr.Dataset, or xr.DataArray
            The input data for the model.

            - :class:`pd.DataFrame`: the ``date_column``, a column per entry in
              ``dims``, the ``channel_columns`` and, when set, the
              ``control_columns``; the ``target_column`` too when ``y`` is omitted.
            - :class:`xr.Dataset`: a coordinate named ``date``, whatever
              ``date_column`` is, and a coordinate per entry in ``dims``. The media
              go in a ``"media"`` (or ``"_channel"``) variable with a ``channel``
              dimension labelled with ``channel_columns``; the target in a
              ``"target"`` (or ``"_target"``) variable unless ``y`` is given; and,
              when ``control_columns`` is set, the controls in a ``"_control"``
              variable with a ``control`` dimension labelled with
              ``control_columns``. The dims of each variable may be in any
              order; the media, controls and target are laid out
              ``("date", *dims, "channel")``, ``("date", *dims, "control")`` and
              ``("date", *dims)`` before the model is built. Other data variables
              are carried through, with missing values set to 0, for
              :class:`~pymc_marketing.mmm.additive_effect.DataVarMuEffect` effects
              to read by name.
            - :class:`xr.DataArray`: the media alone, laid out like the
              ``"media"`` variable above, unnamed or named ``"media"`` or
              ``"_channel"``.

            The media and the controls cannot be named ``"channel"`` or
            ``"control"``: xarray stores a variable that shares its name with one
            of its dimensions as a coordinate (and raises if labels for that
            dimension are also passed in ``coords``), so the model never sees it.
            The ``channel`` coordinate is put in ``channel_columns`` order, and the
            ``control`` coordinate in ``control_columns`` order; labels not listed
            there are dropped. See
            :func:`~pymc_marketing.mmm.data_conversion.to_mmm_dataset`.

        y : pd.Series, pd.DataFrame, np.ndarray, xr.DataArray, or None
            The target/response variable for the modeling. Required when ``X`` is
            an :class:`xr.DataArray`. May be omitted when a :class:`pd.DataFrame`
            ``X`` has the ``target_column`` column or an :class:`xr.Dataset` ``X``
            has a ``"target"`` (or ``"_target"``) variable. Passing ``y`` with such
            a Dataset raises; with such a DataFrame, ``y`` is used instead of the
            column. Alongside a panel :class:`xr.Dataset` or
            :class:`xr.DataArray`, ``y`` needs its ``date`` and ``dims`` labels,
            e.g. as an :class:`xr.DataArray` with those coordinates.

        **kwargs : dict
            Additional keyword arguments that might be required by underlying methods or utilities.

        Notes
        -----
        Sets the following attributes on the instance:

        - ``model``: a :class:`pymc.Model` containing all defined stochastic
          and deterministic variables.

        Examples
        --------
        Initialize model with custom configuration

        .. code-block:: python

            from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
            from pymc_marketing.mmm.mmm import MMM
            from pymc_extras.prior import Prior

            custom_config = {
                "intercept": Prior("Normal", mu=0, sigma=2),
                "saturation_beta": Prior("Gamma", mu=1, sigma=3),
                "saturation_lambda": Prior("Beta", alpha=3, beta=1),
                "adstock_alpha": Prior("Beta", alpha=1, beta=3),
                "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=2)),
                "gamma_control": Prior("Normal", mu=0, sigma=2, dims="control"),
                "gamma_fourier": Prior("Laplace", mu=0, b=1, dims="fourier_mode"),
            }

            model = MMM(
                date_column="date_week",
                channel_columns=["x1", "x2"],
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                control_columns=[
                    "event_1",
                    "event_2",
                    "t",
                ],
                yearly_seasonality=2,
                model_config=custom_config,
            )

        """
        # A rebuild replaces the graph every compiled incrementality evaluator was built from, so none is reusable.
        self._clear_incrementality_evaluator_cache()
        # Calibration rows belong to a particular graph. A rebuild creates a
        # fresh graph, so callers must re-add any lift tests they want to use.
        self._lift_test_calibrations = []
        self._cost_per_target_calibrations = []
        self._cost_per_target_spend = {}
        self._generate_and_preprocess_model_data(
            X=X,
            y=y,
        )
        self._target_is_placeholder = False

        likelihood = self.model_config["likelihood"]
        if DatasetVar.TARGET in self.xarray_dataset.data_vars:
            # Link-independent: every link and likelihood would fit an
            # infinite target as 0 after the clamp below.
            _reject_infinite_target(self.xarray_dataset[DatasetVar.TARGET].values)
            self._link_spec.validate_target(
                self.xarray_dataset[DatasetVar.TARGET].values
            )
            # LogNormalPrior observes the raw target on the strictly positive
            # support, which the link-level validate_target cannot know about.
            if isinstance(likelihood, LogNormalPrior):
                likelihood.validate_observed(
                    self.xarray_dataset[DatasetVar.TARGET].values
                )
        LinkSpec.validate_likelihood_compatibility(self.link, likelihood)

        if self.link == LinkFunction.LOG and self.mu_effects:
            warnings.warn(
                "With link='log', MuEffect components that are additive on "
                "the linear predictor become multiplicative factors on y "
                "(via exp). Verify that your mu_effects are intended for "
                "use in a multiplicative model.",
                UserWarning,
                stacklevel=2,
            )

        # Compute and save scales
        self._compute_scales()

        with pm.Model(coords=self.model_coords) as self.model:
            if self.yearly_seasonality:
                self.model.add_coord(
                    self.yearly_fourier.prefix, self.yearly_fourier.nodes
                )

            _channel_scale = pmd.Data(Var.CHANNEL_SCALE, self.scalers._channel)
            _target_scale = pmd.Data(Var.TARGET_SCALE, self.scalers._target)

            _channel_data = pmd.Data(Var.CHANNEL_DATA, self.xarray_dataset._channel)

            pmd.Data(Var.TARGET_DATA, self.xarray_dataset._target)

            # Scale `channel_data`. The switches guard against
            # NaN (0/0 when a channel/target is all-zero) and against +/-inf
            # (non-zero numerator over a zero scale, which can arise under
            # per-dim ``DataDerivedScaling`` with heterogeneous slices).
            # Both are clamped to 0 so the likelihood receives finite inputs.
            channel_data_ = _channel_data / _channel_scale
            channel_data_ = pmd.math.switch(
                pmd.math.logical_or(
                    pmd.math.isnan(channel_data_), pmd.math.isinf(channel_data_)
                ),
                0.0,
                channel_data_,
            )
            channel_data_.name = "channel_data_scaled"
            ## TODO: Find a better way to save it or access it in the pytensor graph.
            self.channel_data_scaled = channel_data_

            # The likelihood observes the scaled target as data of its own,
            # with the same guards as above applied by `_scale_target`. An
            # expression of `target_data` and `target_scale` would make them
            # ancestors of the observed value, which pymc >= 6.5 keeps out of
            # `constant_data`. `_set_xarray_data` updates both containers, so
            # set a new target through the MMM, not with `pm.set_data`.
            target_data_scaled = pmd.Data(
                Var.TARGET_SCALED,
                _scale_target(self.xarray_dataset._target, self.scalers._target),
            )
            ## TODO: Find a better way to save it or access it in the pytensor graph.
            self.target_data_scaled = target_data_scaled

            # The likelihood observes this, not `_target`, so the support check
            # has to run here rather than next to `validate_target` above: the
            # scale can be negative and `_scale_target` rewrites NaN/inf to
            # zero, so the raw target's values are not the ones being fitted.
            # `validate_likelihood_support` evaluates the variable only if the
            # likelihood has a support to check, so the default `Normal` pays
            # nothing.
            #
            # An all-zero target is the placeholder that `fit` and
            # `sample_prior_predictive` substitute when no `y` is given
            # (`model_builder.py:1546`, `:1772`). It has no support to respect,
            # and failing it would break building a model in order to look at
            # its prior, so skip the check rather than reject the placeholder.
            if np.any(self.xarray_dataset[DatasetVar.TARGET].values != 0):
                LinkSpec.validate_likelihood_support(
                    self.model_config["likelihood"],
                    target_data_scaled,
                    target_scale=self.scalers[DatasetVar.TARGET].values,
                )

            # DataVarMuEffect inputs may be shared by several effects, but must
            # never reuse data nodes that MMM registered for its own internals.
            # Snapshot before the effect loop so names registered by an earlier
            # effect remain eligible for sharing with a later one.
            self._library_data_names = frozenset(self.model.named_vars)
            for mu_effect in self.mu_effects:
                mu_effect.create_data(self)

            if self.time_varying_intercept or self.time_varying_media:
                time_index = pmd.Data(Var.TIME_INDEX, self._time_index)

            # Add intercept logic
            if self.time_varying_intercept:
                intercept_baseline = self.model_config["intercept"].create_variable(
                    Var.INTERCEPT_BASELINE, xdist=True
                )

                if isinstance(self.time_varying_intercept, HSGPBase):
                    # Register internal time index and build latent process
                    self.time_varying_intercept.register_data(time_index)
                    intercept_latent_process = (
                        self.time_varying_intercept.create_variable(
                            "intercept_latent_process", xdist=True
                        )
                    )
                else:
                    intercept_latent_process = create_hsgp_from_config(
                        X=time_index,
                        dims=(Dim.DATE, *self.dims),
                        config=self.model_config["intercept_tvp_config"],
                    ).create_variable("intercept_latent_process", xdist=True)

                intercept = pmd.Deterministic(
                    Var.INTERCEPT_CONTRIBUTION,
                    (intercept_baseline * intercept_latent_process).transpose(
                        Dim.DATE, ...
                    ),
                )

            else:
                intercept = self.model_config["intercept"].create_variable(
                    name=Var.INTERCEPT_CONTRIBUTION, xdist=True
                )

            # Add media logic
            if self.time_varying_media:
                baseline_channel_contribution = pmd.Deterministic(
                    "baseline_channel_contribution",
                    (
                        self.forward_pass(
                            x=channel_data_, dims=(*self.dims, Dim.CHANNEL)
                        )
                    ).transpose(Dim.DATE, ...),
                )

                if isinstance(self.time_varying_media, HSGPBase):
                    # Register internal time index and build latent process
                    self.time_varying_media.register_data(time_index)
                    media_latent_process = self.time_varying_media.create_variable(
                        "media_temporal_latent_multiplier", xdist=True
                    )
                else:
                    media_latent_process = create_hsgp_from_config(
                        X=time_index,
                        dims=(Dim.DATE, *self.dims),
                        config=self.model_config["media_tvp_config"],
                    ).create_variable("media_temporal_latent_multiplier", xdist=True)

                channel_contribution = (
                    baseline_channel_contribution * media_latent_process
                )
            else:
                channel_contribution = self.forward_pass(
                    x=channel_data_, dims=(*self.dims, Dim.CHANNEL)
                )

            channel_contribution = pmd.Deterministic(
                Var.CHANNEL_CONTRIBUTION,
                channel_contribution.transpose(Dim.DATE, ...),
            )

            # Add other contributions and likelihood
            mu_var = intercept + channel_contribution.sum(dim=Dim.CHANNEL)

            if self.control_columns is not None and len(self.control_columns) > 0:
                gamma_control = self.model_config["gamma_control"].create_variable(
                    name="gamma_control", xdist=True
                )

                control_data_ = pmd.Data(Var.CONTROL_DATA, self.xarray_dataset._control)

                control_contribution = pmd.Deterministic(
                    Var.CONTROL_CONTRIBUTION,
                    control_data_ * gamma_control,
                )

                mu_var += control_contribution.sum(dim=Dim.CONTROL)

            if self.yearly_seasonality is not None:
                dayofyear = pmd.Data(
                    Var.DAYOFYEAR,
                    pd.to_datetime(self.model_coords[Dim.DATE]).dayofyear.to_numpy(),
                    dims=Dim.DATE,
                )

                # Fourier doesn't work with XTensorVariable / DataArray dayofyear yet
                fourier_dim = self.yearly_fourier.prefix
                fourier_contributions = pmd.Deterministic(
                    "fourier_contribution",
                    self.yearly_fourier.apply(dayofyear, sum=False).transpose(
                        Dim.DATE, ..., fourier_dim
                    ),
                )

                yearly_seasonality_contribution = pmd.Deterministic(
                    Var.YEARLY_SEASONALITY_CONTRIBUTION,
                    fourier_contributions.sum(dim=fourier_dim),
                )

                mu_var += yearly_seasonality_contribution

            terms = []
            for mu_effect in self.mu_effects:
                term = mu_effect.create_effect(self)
                terms.append(term)
                mu_var += term
            # A total-effect calibration needs to know which channels' spend
            # reaches mu through an effect, whether it reads channel_data or a
            # node computed from it such as channel_contribution. The answer
            # is kept as positions, because a copy of the MMM has other
            # variables than these terms. A term that is a plain number has no
            # graph to search. The scaled spend and channel_contribution keep
            # each channel in its own column: adstock and saturation act on a
            # channel alone.
            self._spend_read_channels = _positions_read(
                [term for term in terms if isinstance(term, Variable)],
                _channel_data,
                [self.channel_data_scaled, self.model[Var.CHANNEL_CONTRIBUTION]],
                Dim.CHANNEL,
                len(self.model.coords[Dim.CHANNEL]),
            )

            if self.link == LinkFunction.LOG:
                mu_var = pmd.Deterministic(Var.MU, mu_var.transpose(Dim.DATE, ...))
            else:
                # Registered rather than merely named, because the identity-link
                # mean correction is pointwise in mu and reconstructing it by
                # summing the contribution Deterministics is not safe:
                # MuEffect.create_effect is only required to return its term,
                # not to register one.
                #
                # Not transposed, unlike the log branch, which would change the
                # dims order the likelihood sees, so "date" stays wherever the
                # linear predictor already put it rather than moving to front.
                mu_var = pmd.Deterministic(Var.MU, mu_var)

            self._link_spec.create_media_contribution_deterministic(
                mu_var=mu_var,
                channel_contribution=channel_contribution,
                target_scale=_target_scale,
            )

            # `total_media_contribution_original_scale` is built from the
            # `channel_contribution` tensor alone, so any response routed
            # through a mu effect -- a funnel mediator, a promotional lever --
            # is invisible to it, and a budget optimized against it undervalues
            # whatever drives that effect. Registered only when the model has
            # effects, so plain media models keep their posterior unchanged.
            if self.mu_effects:
                self._link_spec.create_total_response_deterministic(
                    mu_var=mu_var,
                    target_scale=_target_scale,
                )

            self.model_config["likelihood"].create_likelihood_variable(
                name=self.output_var,
                mu=mu_var,
                observed=target_data_scaled,
                xdist=True,
            )

    def _validate_date_overlap_with_include_last_observations(
        self, X: xr.Dataset, include_last_observations: bool
    ) -> None:
        if not include_last_observations:
            return

        training_dates = safe_to_datetime(self.model_coords[Dim.DATE], Dim.DATE)
        input_dates = safe_to_datetime(X.coords[Dim.DATE].values, Dim.DATE)

        overlapping_dates = set(training_dates).intersection(set(input_dates))

        if overlapping_dates:
            overlapping_dates_str = ", ".join(
                sorted([str(d.date()) for d in overlapping_dates])
            )
            raise ValueError(
                f"Cannot use include_last_observations=True when input dates overlap with training dates. "
                f"Overlapping dates found: {overlapping_dates_str}. "
                f"Either set include_last_observations=False or use input dates that don't overlap with training data."
            )

    def _effect_extra_vars(
        self, X: pd.DataFrame | xr.Dataset | xr.DataArray
    ) -> list[str] | None:
        """Columns of a DataFrame ``X`` that mu_effects read as data variables.

        ``xr.Dataset`` inputs keep all their data variables, so this only
        matters for DataFrames, whose extra columns are otherwise dropped.
        """
        if not isinstance(X, pd.DataFrame):
            return None
        return [name for name in self._effect_data_vars() if name in X.columns] or None

    def _effect_data_vars(self) -> list[str]:
        """Names that mu_effects read as data variables, minus the MMM's own columns."""
        reserved = {
            self.date_column,
            self.target_column,
            *self.dims,
            *self.channel_columns,
            *(self.control_columns or []),
        }
        names = [
            var_name
            for effect in self.mu_effects
            for var_name in getattr(effect, "data_vars", [])
            if var_name not in reserved
        ]
        return list(dict.fromkeys(names))

    def _add_effect_data(self, fit_data: xr.Dataset) -> xr.Dataset:
        """Add the mu_effect data of the built model to ``fit_data``.

        Effects read their data from ``self.xarray_dataset``, which can hold
        variables that the ``X`` passed to ``fit`` does not, such as a variable
        with an extra dim. :meth:`build_from_idata` needs them to rebuild the
        model, so they are stored with their own dims.
        """
        built = getattr(self, "xarray_dataset", None)
        if built is None:
            return fit_data
        self._warn_if_effect_data_differs(fit_data, built)
        names = [
            name
            for name in self._effect_data_vars()
            if name in built and name not in fit_data
        ]
        if not names:
            return fit_data
        effect_data = built[names]
        if self.date_column != Dim.DATE and Dim.DATE in effect_data.sizes:
            effect_data = effect_data.rename({Dim.DATE: self.date_column})
        date = self.date_column
        if date in effect_data.sizes and date in fit_data.sizes:
            # Either side can hold the dates as strings: match them as dates
            # and keep the labels of fit_data.
            labels = fit_data.indexes[date]
            as_dates = _dates_or_labels(labels)
            effect_dates = _dates_or_labels(effect_data.indexes[date])
            if set(as_dates) == set(effect_dates):
                effect_data = (
                    effect_data.assign_coords({date: effect_dates})
                    .sel({date: as_dates})
                    .assign_coords({date: labels})
                )
        for dim in set(effect_data.sizes) & set(fit_data.sizes):
            if set(effect_data.indexes[dim]) != set(fit_data.indexes[dim]):
                warnings.warn(
                    f"mu_effect data {names} is not stored in fit_data: the "
                    f"{dim!r} labels of the built model differ from those of "
                    "the data passed to fit, so MMM.load cannot rebuild the model.",
                    UserWarning,
                    skip_file_prefixes=(_PKG_PREFIX,),
                )
                return fit_data
        return xr.merge([fit_data, effect_data], join="left")

    def _warn_if_effect_data_differs(
        self, fit_data: xr.Dataset, built: xr.Dataset
    ) -> None:
        """Warn when X holds mu_effect data that differs from the built model's.

        ``fit`` does not write ``X`` into a model that is already built, so the
        posterior is fit on the built data, while ``fit_data`` stores ``X``. Only
        mu_effect data is compared here. Channels, controls and the target are
        not.
        """
        differ = []
        for name in self._effect_data_vars():
            if name not in built or name not in fit_data:
                continue
            stored = fit_data[name]
            if self.date_column != Dim.DATE and self.date_column in stored.dims:
                stored = stored.rename({self.date_column: Dim.DATE})
            stored, ref = (
                da.assign_coords({Dim.DATE: _dates_or_labels(da.indexes[Dim.DATE])})
                if Dim.DATE in da.dims
                else da
                for da in (stored, built[name])
            )
            same_labels = set(stored.dims) == set(ref.dims) and all(
                set(stored.indexes[dim]) == set(ref.indexes[dim])
                for dim in ref.dims
                if dim in ref.indexes
            )
            # The built data went through fillna(0), X did not.
            if not same_labels or not np.allclose(
                stored.fillna(0).transpose(*ref.dims).reindex_like(ref).values,
                ref.values,
            ):
                differ.append(name)
        if differ:
            warnings.warn(
                f"mu_effect data {differ} passed to fit differs from the data the "
                "model was built on. fit does not rebuild a built model, so the "
                "posterior is fit on the built values of these variables, while "
                "fit_data stores the values passed to fit. The model that "
                "MMM.load rebuilds can differ from the fitted one.",
                UserWarning,
                skip_file_prefixes=(_PKG_PREFIX,),
            )

    def _posterior_predictive_data_transformation(
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
        include_last_observations: bool = False,
    ) -> xr.Dataset:
        ds = to_mmm_dataset(
            X,
            y,
            date_column=self.date_column,
            dims=self.dims,
            channel_columns=self.channel_columns,
            control_columns=self.control_columns,
            extra_vars=self._effect_extra_vars(X),
            target_column=self.target_column,
        )

        self._validate_date_overlap_with_include_last_observations(
            ds, include_last_observations
        )

        # pm.set_data assigns by position, so put each custom dim in the model's
        # label order: a DataFrame comes out of to_mmm_dataset with sorted labels,
        # while a Dataset keeps its own order. Labels the model was not fit on
        # are refused; labels missing from X are filled with zeros.
        model_coords = {
            dim: self.xarray_dataset.coords[dim].values.tolist()
            for dim in self.dims
            if dim in ds.indexes
        }
        reject_unknown_coords(ds, model_coords, label="X")
        ds = ds.reindex(model_coords, fill_value=0)

        if y is None and DatasetVar.TARGET not in ds.data_vars:
            target_dtype = self.xarray_dataset._target.dtype
            n_dates = ds.sizes[Dim.DATE]
            shape = (n_dates, *[ds.sizes[dim] for dim in self.dims])
            coords = {Dim.DATE: ds.coords[Dim.DATE].values}
            for dim in self.dims:
                coords[dim] = (
                    ds.coords[dim].values
                    if dim in ds.indexes
                    else self.xarray_dataset.coords[dim].values
                )
            ds[DatasetVar.TARGET] = xr.DataArray(
                np.zeros(shape, dtype=target_dtype),
                dims=(Dim.DATE, *self.dims),
                coords=coords,
            )

        if include_last_observations:
            last_obs = self.xarray_dataset.isel(date=slice(-self.adstock.l_max, None))
            ds = xr.merge([last_obs, ds], join="outer", compat="no_conflicts").fillna(0)

        return self._reindex_dataset_to_user_order(ds)

    def _set_xarray_data(
        self,
        dataset_xarray: xr.Dataset,
        *,
        model: pm.Model,
        clone_model: bool = True,
    ) -> pm.Model:
        """Set xarray data into the model (inplace).

        Parameters
        ----------
        dataset_xarray : xr.Dataset
            Input data for channels and other variables.
        model : pm.Model
            The model to set data on.
            If you don't want to mutate the original model, call model.copy() before passing it.

        Returns
        -------
        pm.Model
            The model with updated data.
        """
        # Get channel data and handle dtype conversion
        channel_values = dataset_xarray._channel.transpose(
            Dim.DATE, *self.dims, Dim.CHANNEL
        )
        if Var.CHANNEL_DATA in model.named_vars:
            original_dtype = model.named_vars[Var.CHANNEL_DATA].type.dtype
            channel_values = channel_values.astype(original_dtype)

        data = {Var.CHANNEL_DATA: channel_values}
        coords = self.model.coords.copy()
        coords[Dim.DATE] = dataset_xarray[Dim.DATE].to_numpy()

        if DatasetVar.CONTROL in dataset_xarray:
            control_values = dataset_xarray[DatasetVar.CONTROL].transpose(
                Dim.DATE, *self.dims, Dim.CONTROL
            )
            if Var.CONTROL_DATA in model.named_vars:
                original_dtype = model.named_vars[Var.CONTROL_DATA].type.dtype
                control_values = control_values.astype(original_dtype)
            data[Var.CONTROL_DATA] = control_values
            coords[Dim.CONTROL] = dataset_xarray[Dim.CONTROL].to_numpy()
        if self.yearly_seasonality is not None:
            data[Var.DAYOFYEAR] = dataset_xarray[Dim.DATE].dt.dayofyear.to_numpy()

        if self.time_varying_intercept or self.time_varying_media:
            data[Var.TIME_INDEX] = infer_time_index(
                pd.Series(dataset_xarray[Dim.DATE]),
                pd.Series(self.model_coords[Dim.DATE]),
                self._time_resolution,
            )

        if DatasetVar.TARGET in dataset_xarray:
            target_values = dataset_xarray._target.transpose(Dim.DATE, *self.dims)
            # Get the original dtype from the model's shared variable
            if Var.TARGET_DATA in model.named_vars:
                original_dtype = model.named_vars[Var.TARGET_DATA].type.dtype
                # Convert to the original dtype to avoid precision loss errors
                data[Var.TARGET_DATA] = target_values.astype(original_dtype)
            else:
                data[Var.TARGET_DATA] = target_values
            if Var.TARGET_SCALED in model.named_vars:
                scaled_dtype = model.named_vars[Var.TARGET_SCALED].type.dtype
                data[Var.TARGET_SCALED] = _scale_target(
                    target_values, self.scalers._target
                ).astype(scaled_dtype)

        pm.set_data(data, coords=coords, model=model)

        return model

    def effective_carryover_lags(self) -> int:
        """Periods over which a change in spend can still move the response.

        The model's own ``adstock.l_max`` bounds the direct path, but an effect
        that chains a further adstock behind it -- a funnel mediator, say --
        keeps moving for longer, and declares how much longer through
        ``incrementality_spec().additional_carryover_lags``. That declaration
        already sizes the incrementality module's evaluation windows; sizing the
        optimization window from ``l_max`` alone truncates the same tail, so the
        objective undercounts the carry-over every plan produces.

        Declarations only, never a probe: this runs at model-build time, where
        measuring reach is neither available nor affordable. An effect that
        declares nothing contributes nothing, which reproduces the previous
        behaviour rather than guessing on its behalf.

        An effect that returns ``None`` to opt out is skipped. Anything an
        effect's ``incrementality_spec`` raises propagates: it means the effect
        cannot answer a question about itself, and sizing the window from a
        swallowed error would truncate the tail exactly as before, with nothing
        to show why.

        Returns
        -------
        int
            ``adstock.l_max`` plus the widest additional carryover declared by
            any registered effect.
        """
        declared = 0
        for effect in self.mu_effects:
            spec = effect.incrementality_spec()
            if spec is None:
                # Opted out. Skip this effect only: another effect's declaration
                # must still widen the window.
                continue
            lags = spec.additional_carryover_lags
            if lags:
                declared = max(declared, int(lags))
        return int(getattr(self.adstock, "l_max", 0)) + declared

    def window_layout(
        self,
        pymc_model: pm.Model,
        start_date: str | pd.Timestamp,
        date_dim: str = Dim.DATE,
    ) -> WindowLayout:
        """Split an optimization model's date axis into its three blocks.

        Only the date axis is read off *pymc_model*; the carry-over comes from
        this MMM's own adstock and effects. The two therefore have to describe
        the same window -- pass the model
        :meth:`create_optimization_model` returned for *start_date*, not one
        built from different parameters.  The three blocks add up to the axis
        whatever *start_date* is, so ``BudgetOptimizer`` cannot catch a
        mismatch; a later *start_date* is refused here when the date axis
        reveals it (see Raises).

        Derived in one place so the three numbers cannot drift apart: the
        leading dates are whatever
        :func:`~pymc_marketing.mmm.utils.create_zero_dataset` was able to
        prepend -- it clips against the training index, and prepends none when
        a gap separates the window from the training dates, so asking is the
        only way to know -- and the trailing block is
        :meth:`effective_carryover_lags`, leaving the decisions in between.
        :meth:`budget_optimizer` sets ``BudgetOptimizer``'s three period counts
        from it; call it to build a ``BudgetOptimizer`` on the same window
        yourself.

        Parameters
        ----------
        pymc_model : pymc.Model
            A model built by :meth:`create_optimization_model`.
        start_date : str or pd.Timestamp
            First date of the decision window, as passed to that method.
        date_dim : str, default "date"
            Name of the model's date dimension.

        Returns
        -------
        WindowLayout
            Carry-in, decision and carry-over period counts.

        Raises
        ------
        ValueError
            If the model has no *date_dim* coordinate, the window leaves no
            room for a decision once both flanking blocks are taken out, or
            *start_date* is later than the one the model was built with:
            :meth:`create_optimization_model` puts at most
            :meth:`effective_carryover_lags` training dates before the window,
            so more dates before *start_date*, or one after the training data,
            reveal it.  A later *start_date* can go unnoticed when the model's
            carry-in is shorter than that and the window opens inside the
            training data (clipped at its start, or started cold).  An earlier
            *start_date* is not detected.

        Examples
        --------
        Build by hand the optimizer :meth:`budget_optimizer` builds:

        .. code-block:: python

            from pymc_marketing.mmm import BudgetOptimizer

            model = mmm.create_optimization_model("2025-01-06", "2025-03-31")
            layout = mmm.window_layout(model, "2025-01-06")
            optimizer = BudgetOptimizer(
                model=model,
                idata=mmm.idata,
                num_periods=layout.decisions,
                carry_in_periods=layout.carry_in,
                adstock_periods=layout.carry_over,
                frozen_deterministics=mmm.frozen_deterministics,
                response_variable="total_media_contribution_original_scale",
            )
        """
        if date_dim not in pymc_model.coords:
            raise ValueError(
                f"The optimization model has no {date_dim!r} coordinate, so "
                "num_periods cannot be inferred. Pass date_dim= naming the model's "
                "date dimension, or build the BudgetOptimizer directly with an "
                "explicit num_periods."
            )
        model_dates = pd.DatetimeIndex(list(pymc_model.coords[date_dim]))
        # Leading dates hold spend that already happened, so they are neither
        # decisions nor carry-over. Counting them as either would spread the
        # budget over history.
        start = pd.Timestamp(start_date)
        before_start = model_dates[model_dates < start]
        carry_in = len(before_start)
        carry_over = self.effective_carryover_lags()
        # create_optimization_model prepends at most carry_over training dates,
        # so a longer carry-in, or one reaching past training, holds planned
        # dates. The blocks still add up, so BudgetOptimizer cannot tell.
        training_end = self._training_end()
        planned = before_start[before_start > training_end]
        if len(planned) or carry_in > carry_over:
            reason = (
                f"{planned[0].date()}, a model date before it, comes after the "
                f"training data, which ends {training_end.date()}"
                if len(planned)
                else f"the model has {carry_in} dates before it, but "
                f"create_optimization_model prepends at most {carry_over}"
            )
            raise ValueError(
                f"start_date {start.date()} is later than the one this model "
                f"was built with: {reason}. Pass the start_date given to "
                "create_optimization_model."
            )
        decisions = len(model_dates) - carry_in - carry_over
        if decisions <= 0:
            raise ValueError(
                f"The optimization window covers {len(model_dates) - carry_in} "
                f"periods, which does not exceed the carry-over of {carry_over} "
                "periods. Widen the window between start_date and end_date."
            )
        return WindowLayout(
            carry_in=carry_in, decisions=decisions, carry_over=carry_over
        )

    def _window_layout(
        self,
        pymc_model: pm.Model,
        start_date: str | pd.Timestamp,
        date_dim: str = Dim.DATE,
    ) -> WindowLayout:
        """Warn that this name is deprecated, then call :meth:`window_layout`."""
        warnings.warn(
            "MMM._window_layout is deprecated and will be removed in a future "
            "release; use MMM.window_layout.",
            FutureWarning,
            stacklevel=2,
        )
        return self.window_layout(pymc_model, start_date, date_dim=date_dim)

    def _training_end(self) -> pd.Timestamp:
        """Return the last date of the training data."""
        return pd.DatetimeIndex(self.xarray_dataset.coords[Dim.DATE].values).max()

    def _window_dates_after_training(
        self, window_controls: xr.DataArray
    ) -> tuple[pd.Timestamp, pd.DatetimeIndex]:
        """Return the last training date and the window dates after it.

        Those are the dates :func:`~pymc_marketing.mmm.utils.create_zero_dataset`
        zero-fills, because the training data has no observed value there.
        """
        training_end = self._training_end()
        window_dates = pd.DatetimeIndex(window_controls.coords[Dim.DATE].values)
        return training_end, window_dates[window_dates > training_end]

    def _future_control_values(
        self,
        control_data: pd.DataFrame | xr.DataArray,
        window_controls: xr.DataArray,
    ) -> xr.DataArray:
        """Align planned control values to the window dates after training ends.

        Only those dates are taken from *control_data*: every earlier date of
        the window keeps its observed value, so *control_data* may not cover
        any date the training data covers.  Every control column is required on
        every one of those dates, because a gap would otherwise fall back to the
        zero fill this argument exists to replace.

        Parameters
        ----------
        control_data : pd.DataFrame or xr.DataArray
            Planned control values, as passed to
            :meth:`create_optimization_model`.
        window_controls : xr.DataArray
            The window's ``_control`` variable, from
            :func:`~pymc_marketing.mmm.utils.create_zero_dataset`.

        Returns
        -------
        xr.DataArray
            The planned values on the window dates after training ends, in the
            dims and coordinate order of *window_controls*.

        Raises
        ------
        ValueError
            If *control_data* is malformed (missing or unlabelled index
            columns or coordinates, duplicate rows or labels), names unknown
            or misses known controls or dim labels, covers training dates, or
            leaves a needed date without a value.
        TypeError
            If *control_data* is neither a DataFrame nor a DataArray.
        """
        planned = planned_controls_to_dataarray(
            control_data,
            date_column=self.date_column,
            dims=self.dims,
            control_columns=list(self.control_columns or []),
        )
        # The window keeps the observed controls wherever the training data
        # reaches (`preserve_observed`), so planned values apply only after it.
        training_end, future = self._window_dates_after_training(window_controls)
        validate_planned_control_dates(
            pd.DatetimeIndex(planned.indexes[Dim.DATE]), training_end, future
        )
        return align_planned_controls(planned, window_controls, future)

    def _warn_zero_filled_future_controls(self, window_controls: xr.DataArray) -> None:
        """Warn when a log-link window has controls zero-filled after training ends.

        Under ``link="log"`` the media response is
        ``exp(baseline + media) - exp(baseline)``, so the controls inside the
        baseline scale the forecast lift, and with a non-flat spend pattern
        they also change which weeks are worth spending in.  An identity-link
        model is unaffected: its controls cancel out of the default objective.
        """
        if self.link != LinkFunction.LOG or not self.control_columns:
            return
        _, future = self._window_dates_after_training(window_controls)
        if future.empty:
            return
        warnings.warn(
            f"The controls are 0 on the {len(future)} window dates after the "
            f"training data ends ({future[0].date()} to {future[-1].date()}). "
            "Under link='log' the controls scale the forecast media response, "
            "so this changes the forecast lift and can change the allocation. "
            "Pass control_data with the values you expect the controls to take.",
            UserWarning,
            skip_file_prefixes=(_PKG_PREFIX,),
        )

    def create_optimization_model(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        control_data: pd.DataFrame | xr.DataArray | None = None,
    ) -> pm.Model:
        """Return a PyMC model configured for the given optimization window.

        Builds a zero-spend dataset over ``[start_date, end_date]`` (at the
        model's own date frequency) and transforms it using the same
        preprocessing pipeline as :meth:`sample_posterior_predictive`.  The
        resulting model has ``channel_data`` set to zeros of the correct shape
        and can be passed directly to :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer`.

        The date axis is the carry-in dates before ``start_date``, the plan
        dates, and the carry-over dates after ``end_date``;
        :meth:`window_layout` counts the three.  On every date the
        training data covers, the controls take their observed values.  On the
        dates after it they are 0 unless *control_data* gives their planned
        values.

        A :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer` built on
        the model should take the MMM's ``frozen_deterministics``, as
        :meth:`budget_optimizer` passes them. It then refuses an objective that
        reaches one over ``date``, a path that exists only on the dates the MMM
        was fitted on.

        Parameters
        ----------
        start_date : str or pd.Timestamp
            First date of the optimization window (inclusive).
        end_date : str or pd.Timestamp
            Last date of the optimization window (inclusive).
        control_data : pd.DataFrame or xr.DataArray or None, optional
            Planned values of the controls on the window dates after the
            training data ends, through the end of the carry-over.  Either a
            DataFrame with the date column, one column per dim and one column
            per control (like ``X``; other columns such as the channels are
            ignored), or a DataArray with dims ``("date", *dims, "control")``
            and a labelled coordinate for each.  Every control column and every
            one of those dates is required; other dates after the training
            data are ignored, and dates the training data covers raise, since
            they keep their observed values.  Under ``link="log"``, leaving it out
            when the window extends past the training data issues a warning,
            because the zero-filled controls then shape the forecast.

        Returns
        -------
        pymc.Model
            A cloned PyMC model ready for budget optimization.

        Raises
        ------
        ValueError
            If *control_data* does not match the model's controls and dims, or
            does not cover exactly the dates described above.

        Examples
        --------
        .. code-block:: python

            dates = pd.date_range("2025-01-05", "2025-04-27", freq="W-SUN")
            planned = pd.DataFrame({"date": dates, "event_1": 0.0, "price": 1.02})
            model = mmm.create_optimization_model(
                "2025-01-05", "2025-03-30", control_data=planned
            )
        """
        carryover_lags = self.effective_carryover_lags()
        zero_data = create_zero_dataset(
            model=self,
            start_date=start_date,
            end_date=end_date,
            include_carryover=True,
            preserve_observed=True,
            carry_in_periods=carryover_lags,
            carryover_periods=carryover_lags,
        )

        if control_data is not None:
            if DatasetVar.CONTROL not in zero_data:
                raise ValueError(
                    "control_data was passed, but this model has no control_columns."
                )
            planned = self._future_control_values(
                control_data, zero_data[DatasetVar.CONTROL]
            )
            zero_data[DatasetVar.CONTROL].loc[
                {Dim.DATE: planned.coords[Dim.DATE].values}
            ] = planned.values
        elif DatasetVar.CONTROL in zero_data:
            self._warn_zero_filled_future_controls(zero_data[DatasetVar.CONTROL])

        dataset_xarray = self._posterior_predictive_data_transformation(
            X=zero_data,
            include_last_observations=False,
        )

        pymc_model = self._set_xarray_data(
            dataset_xarray=dataset_xarray,
            model=self.model.copy(),
        )

        for mu_effect in self.mu_effects:
            mu_effect.check_scenario_use(self)
            mu_effect.set_data(self, pymc_model, dataset_xarray)

        return pymc_model

    def _effects_carry_media_response(self) -> bool:
        """Report whether a mu effect routes media response around the default.

        Non-emptiness of ``mu_effects`` is the wrong predicate: an events,
        trend, Fourier or control effect is not downstream of the channel data,
        so ``total_media_contribution_original_scale`` is exactly right for
        those models and warning about them would be false. What matters is
        graph reachability -- whether an effect's contribution has the channel
        data among its ancestors, as a funnel mediator does.

        An effect that does not name its contribution cannot be checked, and is
        treated as though it might carry response: a spurious warning is
        recoverable, a silently undercounted objective is not.
        """
        if not self.mu_effects or self.model is None:
            return False
        if Var.CHANNEL_DATA not in self.model.named_vars:
            return False
        media = self.model[Var.CHANNEL_DATA]
        for effect in self.mu_effects:
            try:
                name = effect.contribution_var_name
            except NotImplementedError:
                return True
            if name not in self.model.named_vars:
                return True
            if media in set(ancestors([self.model[name]])):
                return True
        return False

    def _resolve_response_variable(self, response_variable: str | None) -> str:
        """Resolve the objective, warning when the default cannot see the effects.

        The default is built from the channel contribution alone, so a model
        whose response partly travels through a ``MuEffect`` optimizes against a
        quantity that misses it -- silently, and in a direction nothing reports.
        Only warns when the caller expressed no preference: an explicit
        ``response_variable`` is a deliberate choice and is returned untouched,
        which is the path both entry points take when a caller names one --
        :meth:`budget_optimizer` and
        :meth:`BudgetOptimizerWrapper.optimize_budget`.
        """
        if response_variable is not None:
            return response_variable
        if self._effects_carry_media_response():
            warnings.warn(
                "This model routes part of the media response through a "
                f"mu_effect, which {DEFAULT_RESPONSE_VARIABLE!r}, the default "
                "objective, is not built from. Optimizing against it "
                "undercounts that path, so budgets driving it are undervalued. "
                "Pass response_variable='total_response_original_scale' to "
                "score against the full response, or pass the default "
                "explicitly to silence this warning.",
                UserWarning,
                stacklevel=3,
            )
        return DEFAULT_RESPONSE_VARIABLE

    def budget_optimizer(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        *,
        budgets_to_optimize: xr.DataArray | None = None,
        cost_per_unit: pd.DataFrame | xr.DataArray | None = None,
        control_data: pd.DataFrame | xr.DataArray | None = None,
        compile_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> BudgetOptimizer:
        """Create a :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer` for a future window.

        This is the recommended entry point for budget optimization with the
        multidimensional MMM.  It handles building the optimization model and
        setting ``num_periods``, ``carry_in_periods`` and ``adstock_periods``
        from :meth:`window_layout`.  When ``budgets_to_optimize`` is not supplied,
        :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer` auto-detects
        the optimizable cells from the posterior.

        Parameters
        ----------
        start_date : str or pd.Timestamp
            First date of the optimization window (inclusive).
        end_date : str or pd.Timestamp
            Last date of the optimization window (inclusive).
        budgets_to_optimize : xr.DataArray or None, optional
            Boolean mask defining which budget cells to optimize.  Passed straight
            through to :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer`;
            when ``None`` the optimizer optimizes every cell with a non-zero mean
            ``channel_contribution`` in the posterior.
        cost_per_unit : pd.DataFrame or xr.DataArray or None, optional
            Cost-per-unit conversion factors for non-monetary channels.
        control_data : pd.DataFrame or xr.DataArray or None, optional
            Planned values of the controls on the window dates after the
            training data ends.  See :meth:`create_optimization_model`.
        compile_kwargs : dict or None, optional
            Extra keyword arguments for PyTensor's ``function()``.
        **kwargs
            Additional arguments forwarded to
            :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer`, for
            example ``price_response`` (see
            :class:`~pymc_marketing.mmm.price_response.PowerPriceResponse`).

        Returns
        -------
        BudgetOptimizer
            A configured optimizer ready for :meth:`BudgetOptimizer.allocate_budget`.

        Raises
        ------
        NotImplementedError
            If the objective, ``response_variable``, reaches a frozen deterministic
            over ``date``, a path that exists only on the dates the MMM was fitted
            on, as ``total_response_original_scale`` does with the contribution of a
            mu effect that freezes one. The optimizer refuses it on any window,
            including one within the fitted dates.
        """
        from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

        pymc_model = self.create_optimization_model(
            start_date, end_date, control_data=control_data
        )

        # Honour a caller-supplied date_dim rather than assuming "date": this is
        # the method that feeds BudgetOptimizer's configurable date_dim field.
        date_dim = kwargs.get("date_dim", "date")
        layout = self.window_layout(pymc_model, start_date, date_dim=date_dim)

        # budgets_to_optimize is intentionally passed through untouched. When it is
        # None, BudgetOptimizer auto-detects the optimizable cells from the posterior;
        # duplicating that rule here would only re-derive the same mask and then send
        # it back through the optimizer's validation branch.
        # `.get`, not `not in`: an explicit `response_variable=None` has to
        # resolve the same way an omitted one does, rather than reaching
        # BudgetOptimizer as None and failing type validation. Resolving here
        # rather than in BudgetOptimizer because only this layer knows the
        # model has effects.
        kwargs["response_variable"] = self._resolve_response_variable(
            kwargs.get("response_variable")
        )

        return BudgetOptimizer(
            model=pymc_model,
            idata=self.idata,
            num_periods=layout.decisions,
            adstock_periods=layout.carry_over,
            carry_in_periods=layout.carry_in,
            channel_scales=getattr(self, "_channel_scales", 1.0),
            budgets_to_optimize=budgets_to_optimize,
            cost_per_unit=cost_per_unit,
            compile_kwargs=compile_kwargs,
            frozen_deterministics=self.frozen_deterministics,
            **kwargs,
        )

    def sample_prior_predictive(  # type: ignore[override]
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
        samples: int | None = None,
        extend_idata: bool = True,
        combined: bool = True,
        **kwargs,
    ) -> xr.Dataset:
        """Sample from the model's prior predictive distribution.

        Delegates to
        :meth:`RegressionModelBuilder.sample_prior_predictive` and
        additionally warns when a
        :class:`~pymc_marketing.special_priors.LogNormalPrior` likelihood
        produces exactly-zero or non-finite draws, the symptoms of a
        non-positive response-scale mean or ``std`` under the prior. See
        :meth:`_warn_on_degenerate_lognormal_draws`.

        When ``y`` is omitted and ``X`` already carries the target, as an
        :class:`xarray.Dataset` embedding a ``target`` / ``_target`` variable
        or a :class:`pandas.DataFrame` with the model's ``target_column``,
        the model is built from ``X`` alone before delegating:
        ``to_mmm_dataset`` reads the embedded target only when no separate
        ``y`` is given, and the base class's zeros default would otherwise
        supply one. With a LogNormalPrior likelihood and no target anywhere,
        a strictly positive placeholder target of ones is used instead of
        the base class's zeros default, which the likelihood's
        ``validate_observed`` would reject before any draws are produced.
        That path emits a ``UserWarning`` and marks the instance, so that a
        later :meth:`fit` on it, which reuses the built model and would
        train on the placeholder rather than the real target, warns again
        (see issue #2956).
        """
        placeholder_target = False
        if y is None and has_embedded_target(X, self.target_column):
            if not hasattr(self, "model"):
                self.build_model(X)
        elif (
            y is None
            and not hasattr(self, "model")
            and isinstance(self.model_config["likelihood"], LogNormalPrior)
        ):
            # The base class only builds when no model exists, so the
            # placeholder is needed only then. Observed values enter prior
            # sampling only through the max target scale, so ones
            # (scale = 1) is an inert placeholder.
            if isinstance(X, xr.Dataset | xr.DataArray):
                target_dims = (Dim.DATE, *self.dims)
                y = xr.DataArray(
                    np.ones([X.sizes[d] for d in target_dims]),
                    dims=target_dims,
                    coords={d: X.coords[d] for d in target_dims},
                )
            else:
                y = np.ones(len(X))
            placeholder_target = True
            warnings.warn(
                "No target was provided, so the model is being built with a "
                "placeholder target of ones to satisfy the LogNormalPrior "
                "likelihood. A later `fit` on this instance reuses the built "
                "model and would train on that placeholder instead of the real "
                "target (see issue #2956). Pass `y` to `sample_prior_predictive`, "
                "or create a fresh model before fitting.",
                UserWarning,
                stacklevel=2,
            )
        prior_predictive_samples = super().sample_prior_predictive(
            X,
            y=y,
            samples=samples,
            extend_idata=extend_idata,
            combined=combined,
            **kwargs,
        )
        if placeholder_target:
            # Set after delegating: build_model, which runs inside the base
            # call, resets the flag.
            self._target_is_placeholder = True
        self._warn_on_degenerate_lognormal_draws(
            prior_predictive_samples, group_label="prior-predictive"
        )
        return prior_predictive_samples

    def _validate_mu_effects_support_dates(self, dataset: xr.Dataset) -> None:
        """Refuse dates other than the fitted ones when a mu effect takes only those.

        Parameters
        ----------
        dataset : xr.Dataset
            The data to predict on, as the model will receive it.

        Raises
        ------
        NotImplementedError
            If the dates of ``dataset`` are not the dates the MMM was fitted on and
            a mu effect has ``supports_new_dates=False``.
        """
        names = [name for name, _ in fitted_dates_only_effects(self.mu_effects)]
        if not names:
            return

        fitted_dates = safe_to_datetime(self.model_coords[Dim.DATE], Dim.DATE)
        dates = safe_to_datetime(dataset.coords[Dim.DATE].values, Dim.DATE)
        if dates.equals(fitted_dates):
            return

        verb = "takes" if len(names) == 1 else "take"
        raise NotImplementedError(
            f"{', '.join(names)} {verb} only the {len(fitted_dates)} dates the MMM "
            f"was fitted on, {fitted_dates[0]:%Y-%m-%d} to "
            f"{fitted_dates[-1]:%Y-%m-%d}, so prediction on any other set of dates "
            "is not supported."
        )

    def _lift_tests_on_fitted_dates(self) -> list[dict[str, Any]]:
        """Return the records of lift tests that read the graph at fitted-date positions."""
        return [
            record
            for record in self._lift_test_calibrations
            if self.time_varying_media
            or self._link_spec.lift_needs_baseline
            or Calibration.START_DATE in record["dtypes"]
        ]

    def _keep_fitted_lifts(self, dataset: xr.Dataset, kwargs: dict[str, Any]) -> None:
        """Make a posterior predictive call take the lifts of the fitted dates from the posterior.

        A lift test over a window, or under time-varying media or the log link,
        reads the graph at the positions of its dates. Its model-implied lift describes the fitted
        data, so it keeps its posterior draws whatever *dataset* holds. A test
        added or changed after the fit has none. Its lift can only be computed
        while the dates of *dataset* start with the fitted ones; on other dates
        it is left out of a call that does not name it.

        Parameters
        ----------
        dataset : xr.Dataset
            The data to predict on, as the model will receive it.
        kwargs : dict
            The arguments of ``pm.sample_posterior_predictive``, updated in place.

        Raises
        ------
        ValueError
            If the call names a lift that has no posterior draws, and the dates of
            *dataset* do not start with the fitted ones.
        """
        records = self._lift_tests_on_fitted_dates()
        if not records or self.idata is None or "posterior" not in self.idata:
            return

        def as_list(names: str | Sequence[str] | None) -> list[str]:
            return [names] if isinstance(names, str) else list(names or ())

        sample_vars = as_list(kwargs.get("sample_vars"))
        fitted_records = {
            record["name"]: record
            for record in _canonical_calibration_records(
                json.loads(self.idata.attrs.get(Attr.LIFT_TEST_CALIBRATIONS, "[]"))
            )
        }
        lifts, unfitted = [], []
        for record in _canonical_calibration_records(records):
            name = record["name"]
            lift = f"{name}_model_estimated_lift"
            if (
                lift in self.idata.posterior
                and fitted_records.get(name, record) == record
            ):
                lifts.append(lift)
            else:
                unfitted.append(name)

        if lifts:
            kwargs["freeze_vars"] = list(
                dict.fromkeys(
                    [
                        *as_list(kwargs.get("freeze_vars")),
                        *(lift for lift in lifts if lift not in sample_vars),
                    ]
                )
            )

        fitted_dates = safe_to_datetime(self.model_coords[Dim.DATE], Dim.DATE)
        dates = safe_to_datetime(dataset.coords[Dim.DATE].values, Dim.DATE)
        if not unfitted or dates[: len(fitted_dates)].equals(fitted_dates):
            return

        reason = (
            f"The lift tests {unfitted} were added or changed after the fit, so "
            "their model-implied lift has no posterior draws, and it cannot be "
            "computed on dates other than the fitted ones."
        )
        unavailable = {
            variable
            for name in unfitted
            for variable in (
                name,
                f"{name}_raw",
                f"{name}_model_estimated_lift",
                original_scale_name(f"{name}_model_estimated_lift"),
            )
        }
        # PyMC returns var_names, or sample_vars without them, or else every
        # observed variable and the deterministics that depend on one.
        requested = as_list(kwargs.get("var_names")) or sample_vars
        if named := sorted(unavailable.intersection(requested)):
            raise ValueError(f"{reason} Fit again, or do not ask for {named}.")
        if not requested:
            kwargs["var_names"] = [
                variable.name
                for variable in (
                    *self.model.observed_RVs,
                    *observed_dependent_deterministics(self.model),
                )
                if variable.name not in unavailable
            ]
            warnings.warn(
                f"{reason} They are left out of these draws; fit again to include them.",
                UserWarning,
                stacklevel=3,
            )

    def sample_posterior_predictive(
        self,
        X: pd.DataFrame | xr.Dataset | None = None,  # type: ignore
        extend_idata: bool = True,  # type: ignore
        combined: bool = True,  # type: ignore
        include_last_observations: bool = False,  # type: ignore
        clone_model: bool = True,  # type: ignore
        **sample_posterior_predictive_kwargs,  # type: ignore
    ) -> xr.Dataset:
        """Sample from the model's posterior predictive distribution.

        Parameters
        ----------
        X : pd.DataFrame or xr.Dataset
            Input data for prediction, with the same structure as the training
            data (see :meth:`build_model`); the dims of an ``xr.Dataset``
            variable may be in any order. The labels of the custom ``dims`` (for
            example ``geo``) are matched to the model's labels by name, so the
            channels, controls and target in ``X`` may list them in any order.
            Labels absent from ``X`` are filled with zeros; pass every label to
            avoid silent zero contributions.
        extend_idata : bool, optional
            Whether to add predictions to the inference data object. Defaults to True.
        combined : bool, optional
            Combine chain and draw dimensions into a single sample dimension. Defaults to True.
        include_last_observations : bool, optional
            Whether to include the last observations of the training data for continuity
            (useful for adstock transformations). Defaults to False.
        clone_model : bool, optional
            Whether to clone the model. Defaults to True.
        **sample_posterior_predictive_kwargs
            Additional arguments for `pm.sample_posterior_predictive`.

        Returns
        -------
        xr.Dataset
            Posterior predictive samples.

        Raises
        ------
        ValueError
            If ``X`` is ``None``, or has custom-dim labels the model was not fit on.
            Also if ``X`` does not start with the fitted dates and ``var_names`` or
            ``sample_vars`` names a lift test over a window, or under time-varying
            media or the log link, that was added or changed after the fit.
        NotImplementedError
            If ``X`` is not on the dates the MMM was fitted on and a mu effect takes
            only those dates (``supports_new_dates=False``). With
            ``include_last_observations=True`` the dates always differ.

        Notes
        -----
        The model-implied lift of a test over a window, or under time-varying
        media or the log link, describes the fitted data, so it keeps its
        posterior draws whatever ``X`` is. A test added or changed after the fit has no draws to keep: when
        ``X`` does not start with the fitted dates, it is left out with a warning.
        """
        # Update model data with xarray
        if X is None:
            raise ValueError("X values must be provided")
        dataset_xarray = self._posterior_predictive_data_transformation(
            X=X,
            include_last_observations=include_last_observations,
        )
        self._validate_mu_effects_support_dates(dataset_xarray)
        self._keep_fitted_lifts(dataset_xarray, sample_posterior_predictive_kwargs)
        if names := self.frozen_deterministics:
            # This always clone
            model = deterministics_to_flat(self.model, names=names)
        elif clone_model:
            model = self.model.copy()
        else:
            model = self.model
        model = self._set_xarray_data(
            dataset_xarray=dataset_xarray,
            model=model,
        )

        for mu_effect in self.mu_effects:
            mu_effect.set_data(self, model, dataset_xarray)

        # Sample from posterior predictive
        post_pred = pm.sample_posterior_predictive(
            self.idata,
            model=model,
            **sample_posterior_predictive_kwargs,
        )

        if extend_idata and self.idata is not None:
            if "posterior_predictive" in self.idata:
                del self.idata["posterior_predictive"]
            if "posterior_predictive_constant_data" in self.idata:
                del self.idata["posterior_predictive_constant_data"]
            self.idata["/posterior_predictive"] = post_pred.posterior_predictive
            self.idata["/posterior_predictive_constant_data"] = post_pred.constant_data

        group = "posterior_predictive"
        posterior_predictive_samples = az.extract(
            post_pred, group, combined=combined, keep_dataset=True
        )

        if include_last_observations:
            # Remove extra observations used for adstock continuity
            posterior_predictive_samples = posterior_predictive_samples.isel(
                date=slice(self.adstock.l_max, None)
            )

        self._warn_on_degenerate_lognormal_draws(
            posterior_predictive_samples, group_label="posterior-predictive"
        )

        return posterior_predictive_samples

    def _warn_on_degenerate_lognormal_draws(
        self, predictive_samples: xr.Dataset, group_label: str
    ) -> None:
        """Warn when LogNormalPrior forward draws are exactly zero or non-finite.

        The ``mu > 0`` and ``std > 0`` check in the LogNormalPrior likelihood
        only protects log-probability evaluation. In compiled forward-sampling
        graphs pymc rewrites the check to a ``-inf`` log-mean, so a
        non-positive response-scale mean (for example a negative intercept,
        a prior that puts mass below zero, or counterfactual ``X`` that
        pushes the linear predictor below zero) silently yields
        ``exp(-inf) = 0`` draws, and a non-positive ``std`` draw makes the
        log-scale sigma NaN so the draw is NaN. A genuine LogNormal draw is
        finite and never exactly zero except through float underflow of an
        extremely negative log-scale draw, so either signature almost always
        indicates this failure mode. Called from both
        :meth:`sample_posterior_predictive` and :meth:`sample_prior_predictive`
        (``stacklevel=3`` assumes exactly that one intermediate frame).

        Parameters
        ----------
        predictive_samples : xr.Dataset
            Extracted forward draws containing ``self.output_var``.
        group_label : str
            Label naming the sampling path in the warning message, e.g.
            ``"posterior-predictive"`` or ``"prior-predictive"``.
        """
        if not isinstance(self.model_config["likelihood"], LogNormalPrior):
            return
        if self.output_var not in predictive_samples:
            return
        y_draws = predictive_samples[self.output_var].values
        n_zero = int(np.count_nonzero(y_draws == 0))
        n_nonfinite = int(np.count_nonzero(~np.isfinite(y_draws)))
        if not (n_zero or n_nonfinite):
            return
        warnings.warn(
            f"{n_zero} of {y_draws.size} {group_label} draws "
            f"({n_zero / y_draws.size:.1%}) of '{self.output_var}' are exactly "
            f"zero and {n_nonfinite} ({n_nonfinite / y_draws.size:.1%}) are "
            "non-finite. With a LogNormalPrior likelihood, exact zeros almost "
            "always mean the model produced a non-positive response-scale mean "
            "'mu' for those draws, and non-finite draws mean it produced a "
            "non-positive 'std': forward sampling rewrites the mu > 0 and "
            "std > 0 check to a -inf log-mean instead of raising an error, so "
            "the draw becomes exp(-inf) = 0, or NaN when the log-scale sigma "
            "is itself NaN. (Rarely, a finite but extremely negative log-scale "
            "draw can also underflow to exactly zero.) Check for a negative "
            "intercept, a 'std' prior with mass below zero, or input data that "
            "pushes the linear predictor below zero before using these "
            "predictions.",
            UserWarning,
            stacklevel=3,
        )

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def sample_saturation_curve(
        self,
        max_value: float = Field(
            1.0, gt=0, description="Maximum value for curve (in scaled space)."
        ),
        num_points: int = Field(100, gt=0, description="Number of points."),
        num_samples: int | None = Field(
            500, gt=0, description="Number of posterior samples to use."
        ),
        random_state: RandomState | None = None,
        original_scale: bool = Field(
            True, description="Whether to return curve in original scale."
        ),
        idata: InstanceOf[xr.DataTree] | None = Field(
            None, description="Optional DataTree to sample from."
        ),
    ) -> xr.DataArray:
        """Sample saturation curves from posterior parameters.

        This method samples the saturation transformation curves using posterior
        parameters from the fitted model. It allows visualization of the
        diminishing returns relationship between media spend and contribution.

        Parameters
        ----------
        max_value : float, optional
            Maximum value for the curve x-axis, in scaled space (consistent with
            model internals). By default 1.0. This represents the maximum spend
            level in scaled units. To convert from original scale, divide by
            channel_scale:
            ``max_scaled = original_max / mmm.data.get_channel_scale().mean()``
        num_points : int, optional
            Number of points between 0 and max_value to evaluate the curve at.
            By default 100. Higher values give smoother curves but take longer.
        num_samples : int or None, optional
            Number of posterior samples to use for generating curves. By default 500.
            Samples are drawn randomly from the full posterior (across all chains
            and draws). Using fewer samples speeds up computation and reduces memory
            usage while still capturing posterior uncertainty. If None, all posterior
            samples are used without subsampling.
        random_state : int, np.random.Generator, or None, optional
            Random state for reproducible subsampling. Can be an integer seed,
            a numpy Generator instance, or None for non-reproducible sampling.
            Only used when num_samples is not None and less than total available
            samples.
        original_scale : bool, optional
            Whether to return curve y-values in original scale. If True (default),
            y-axis values (contribution) are multiplied by target_scale to convert
            from scaled to original units. If False, values remain in scaled space
            as used internally by the model. Note that x-axis values always remain
            in scaled space consistent with the max_value parameter.
        idata : xr.DataTree or None, optional
            Optional DataTree to sample from. If None (default), uses
            self.idata. This allows sampling curves from different posterior
            distributions, such as from a different model or a subset of samples.

        Returns
        -------
        xr.DataArray
            Sampled saturation curves with dimensions:

            - Simple model: ``(chain, draw, x, channel)``
            - Panel model: ``(chain, draw, x, *custom_dims, channel)``

            When subsampling (``num_samples`` < total posterior draws), the
            ``chain`` dimension has size 1 and ``draw`` has size ``num_samples``.
            When all samples are used, the original chain/draw structure from
            the posterior is preserved. The "x" coordinate represents spend
            levels in scaled space (consistent with max_value). Y-values are
            in original scale when original_scale=True, otherwise in scaled space.

        Raises
        ------
        ValueError
            If called before model is fitted (idata doesn't exist) and no idata provided
        ValueError
            If original_scale=True but scale factors not found in constant_data

        Examples
        --------
        Sample curves with default parameters (original scale):

        >>> curves = mmm.sample_saturation_curve()
        >>> set(curves.dims) >= {"chain", "draw", "x"}
        True

        Sample curves using all posterior samples:

        >>> curves_all = mmm.sample_saturation_curve(num_samples=None)

        Sample curves in scaled space:

        >>> curves_scaled = mmm.sample_saturation_curve(original_scale=False)

        Sample curves with custom max value and reproducible sampling:

        >>> channel_scale = mmm.data.get_channel_scale()
        >>> max_original = 10000  # $10,000
        >>> max_scaled = max_original / float(channel_scale.mean())
        >>> curves = mmm.sample_saturation_curve(
        ...     max_value=max_scaled, num_points=200, num_samples=1000, random_state=42
        ... )

        Sample curves from a different DataTree:

        >>> external_idata = az.from_netcdf("other_model.nc")
        >>> curves = mmm.sample_saturation_curve(idata=external_idata)


        Notes
        -----
        - The max_value parameter is always in **scaled space**, consistent with how
          the model operates internally. This matches the pattern of other MMM methods.
        - For panel models, curves are generated for each combination of custom
          dimensions (e.g., each country) and channel.
        - The returned array includes "chain" and "draw" dimensions for
          uncertainty quantification, consistent with the ArviZ convention.
          Use ``.mean(dim=["chain", "draw"])`` for point estimates and
          ``.quantile()`` for credible intervals.
        - Posterior samples are drawn randomly without replacement when num_samples
          is less than the total available samples, otherwise all samples are used.
        """
        # Use provided idata or fall back to self.idata
        if idata is None:
            self._validate_idata_exists()
            idata = cast(xr.DataTree, self.idata)

        # Validate that posterior exists (model was fitted, not just prior sampled)
        if not hasattr(idata, "posterior") or idata.posterior is None:
            raise ValueError(
                "posterior not found in idata. "
                "The model must be fitted (call .fit()) before sampling saturation curves."
            )

        # Subsample posterior if needed
        parameters = subsample_draws(
            idata.posterior.dataset,
            num_samples=num_samples,
            random_state=random_state,
        )

        # Sample curve using transformation's method
        curve = self.saturation.sample_curve(
            parameters=parameters,
            max_value=max_value,
            num_points=num_points,
        )

        # Convert to original scale if requested
        if original_scale:
            # Scale y values (contribution) to original target units
            # Note: x coordinates remain in scaled space (same as max_value input)
            # since converting to original scale would require per-channel scaling
            # which complicates plotting and interpretation
            target_scale = MMMIDataWrapper(idata).get_target_scale()
            # Multiply by target_scale since saturation affects target variable
            curve = curve * target_scale

        return curve

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def sample_adstock_curve(
        self,
        amount: float = Field(
            1.0, gt=0, description="Amount to apply the adstock transformation to."
        ),
        num_samples: int | None = Field(
            500, gt=0, description="Number of posterior samples to use."
        ),
        random_state: RandomState | None = None,
        idata: InstanceOf[xr.DataTree] | None = Field(
            None, description="Optional DataTree to sample from."
        ),
    ) -> xr.DataArray:
        """Sample adstock curves from posterior parameters.

        This method samples the adstock transformation curves using posterior
        parameters from the fitted model. It allows visualization of the
        carryover effect of media exposure over time.

        Parameters
        ----------
        amount : float, optional
            Amount to apply the adstock transformation to. By default 1.0.
            This represents an impulse of spend at time 0, and the curve
            shows how this effect decays over subsequent time periods.
        num_samples : int or None, optional
            Number of posterior samples to use for generating curves. By default 500.
            Samples are drawn randomly from the full posterior (across all chains
            and draws). Using fewer samples speeds up computation and reduces memory
            usage while still capturing posterior uncertainty. If None, all posterior
            samples are used without subsampling.
        random_state : int, np.random.Generator, or None, optional
            Random state for reproducible subsampling. Can be an integer seed,
            a numpy Generator instance, or None for non-reproducible sampling.
            Only used when num_samples is not None and less than total available
            samples.
        idata : xr.DataTree or None, optional
            Optional DataTree to sample from. If None (default), uses
            self.idata. This allows sampling curves from different posterior
            distributions, such as from a different model or a subset of samples.

        Returns
        -------
        xr.DataArray
            Sampled adstock curves with dimensions:

            - Simple model: ``(chain, draw, time since exposure, channel)``
            - Panel model: ``(chain, draw, time since exposure, *custom_dims, channel)``

            When subsampling (``num_samples`` < total posterior draws), the
            ``chain`` dimension has size 1 and ``draw`` has size ``num_samples``.
            When all samples are used, the original chain/draw structure is preserved.
            The "time since exposure" coordinate represents time periods from 0
            to l_max (the maximum lag for the adstock transformation).

        Raises
        ------
        ValueError
            If called before model is fitted (idata doesn't exist) and no idata provided
        ValueError
            If idata exists but no posterior (model not fitted)

        Examples
        --------
        Sample curves with default parameters:

        >>> curves = mmm.sample_adstock_curve()
        >>> set(curves.dims) >= {"chain", "draw", "time since exposure"}
        True

        Sample curves using all posterior samples:

        >>> curves_all = mmm.sample_adstock_curve(num_samples=None)

        Sample curves with custom amount and reproducible sampling:

        >>> curves = mmm.sample_adstock_curve(
        ...     amount=100.0, num_samples=1000, random_state=42
        ... )

        Sample curves from a different DataTree:

        >>> external_idata = az.from_netcdf("other_model.nc")
        >>> curves = mmm.sample_adstock_curve(idata=external_idata)

        Notes
        -----
        - The adstock curve shows the carryover effect of a single impulse of
          media exposure over time, unlike saturation curves which show
          diminishing returns.
        - For panel models, curves are generated for each combination of custom
          dimensions (e.g., each country) and channel.
        - The returned array includes "chain" and "draw" dimensions for
          uncertainty quantification, consistent with the ArviZ convention.
          Use ``.mean(dim=["chain", "draw"])`` for point estimates and
          ``.quantile()`` for credible intervals.
        - Posterior samples are drawn randomly without replacement when num_samples
          is less than the total available samples.
        """
        # Use provided idata or fall back to self.idata
        if idata is None:
            self._validate_idata_exists()
            idata = cast(xr.DataTree, self.idata)

        # Validate that posterior exists
        if not hasattr(idata, "posterior") or idata.posterior is None:
            raise ValueError(
                "posterior not found in idata. "
                "The model must be fitted (call .fit()) before sampling adstock curves."
            )

        # Subsample posterior if needed
        parameters = subsample_draws(
            idata.posterior.dataset,
            num_samples=num_samples,
            random_state=random_state,
        )

        # Sample curve using transformation's method
        curve = self.adstock.sample_curve(
            parameters=parameters,
            amount=amount,
        )

        return curve

    @property
    def sensitivity(self) -> SensitivityAnalysis:
        """Access sensitivity analysis functionality.

        Returns a SensitivityAnalysis instance that can be used to run
        counterfactual sweeps on the model.

        Returns
        -------
        SensitivityAnalysis
            An instance configured with this MMM model.

        Examples
        --------
        .. code-block:: python

            mmm.sensitivity.run_sweep(
                var_input="channel_data",
                sweep_values=np.linspace(0.5, 2.0, 10),
                var_names="channel_contribution",
                sweep_type="multiplicative",
            )

        """
        # Provide the underlying PyMC model, the model's inference data, and dims
        return SensitivityAnalysis(
            pymc_model=self.model,
            idata=self.idata,
            dims=self.dims,
            frozen_deterministics=self.frozen_deterministics,
        )

    @property
    def incrementality(self) -> Incrementality:
        """Access incrementality and counterfactual analysis functionality.

        Returns an Incrementality instance for computing incremental contributions,
        ROAS, and CAC using counterfactual analysis with proper adstock carryover
        handling.

        Returns
        -------
        Incrementality
            An instance configured with this MMM model for computing
            incremental contributions, ROAS, and CAC.

        Examples
        --------
        Compute incremental contributions:

        >>> incremental = mmm.incrementality.compute_incremental_contribution(
        ...     start_date="2024-01-01",
        ...     end_date="2024-03-31",
        ...     frequency="weekly",
        ... )
        """
        self._validate_idata_exists()
        return Incrementality(model=self, idata=self.idata)

    def _incrementality_evaluator_cache(self) -> EvaluatorCache:
        """Return the cache of compiled incrementality evaluators, creating it on first use.

        Every :class:`~pymc_marketing.mmm.incrementality.Incrementality` built on
        this model shares it.  It is never serialized, starts empty on a deep
        copy (a shallow copy shares it, as it shares the PyMC model), and
        :meth:`_clear_incrementality_evaluator_cache` drops it.  Creation
        goes through ``dict.setdefault``, so two threads making the first call
        at once still share one cache.
        """
        cache = self.__dict__.get(_EVALUATOR_CACHE_ATTR)
        if cache is None:
            cache = self.__dict__.setdefault(_EVALUATOR_CACHE_ATTR, EvaluatorCache())
        return cache

    def _clear_incrementality_evaluator_cache(self) -> None:
        """Drop every compiled incrementality evaluator.

        A rebuild or refit invalidates the compiled graphs and the fit-time values they were built against.
        A later incrementality call then compiles a fresh evaluator.
        """
        self.__dict__.pop(_EVALUATOR_CACHE_ATTR, None)

    def _make_channel_transform(
        self, df_lift_test: pd.DataFrame
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create a function for transforming the channel data into the same scale as in the model.

        Parameters
        ----------
        df_lift_test : pd.DataFrame
            Lift test measurements.

        Returns
        -------
        Callable[[np.ndarray], np.ndarray]
            The function for scaling the channel data.
        """
        # The transformer will be passed a np.ndarray of data corresponding to this index.
        index_cols = [*list(self.dims), "channel"]
        # We reconstruct the input dataframe following the transformations performed within
        # `lift_test.scale_channel_lift_measurements()``.
        input_df = (
            df_lift_test.loc[:, [*index_cols, "x", "delta_x"]]
            .set_index(index_cols, append=True)
            .stack()
            .unstack(level=-2)
            .reindex(self.channel_columns, axis=1)  # type: ignore
            .fillna(0)
        )

        def channel_transform(input: np.ndarray) -> np.ndarray:
            """Transform lift test channel data to the same scale as in the model."""
            # reconstruct the df corresponding to the input np.ndarray.
            reconstructed = (
                pd.DataFrame(data=input, index=input_df.index, columns=input_df.columns)
                .stack()
                .unstack(level=-2)
            )
            return (
                (
                    # Scale the data according to the scaler coords.
                    reconstructed.to_xarray() / self.scalers._channel
                )
                .to_dataframe()
                .fillna(0)
                .stack()
                .unstack(level=-2)
                .loc[input_df.index, :]
                .values
            )

        # Finally return the scaled data as a np.ndarray corresponding to the input index order.
        return channel_transform

    def _make_target_transform(
        self, df_lift_test: pd.DataFrame
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create a function for transforming the target measurements into the same scale as in the model.

        Parameters
        ----------
        df_lift_test : pd.DataFrame
            Lift test measurements.

        Returns
        -------
        Callable[[np.ndarray], np.ndarray]
            The function for scaling the target data.
        """
        # These are the same order as in the original lift test measurements.
        index_cols = [*list(self.dims), "channel"]
        input_idx = df_lift_test.set_index(index_cols, append=True).index

        def target_transform(input: np.ndarray) -> np.ndarray:
            """Transform lift test measurements and sigma to the same scale as in the model."""
            # Reconstruct the input df column with the correct index.
            reconstructed = pd.DataFrame(
                data=input, index=input_idx, columns=["target"]
            )
            return (
                (
                    # Scale the measurements.
                    reconstructed.to_xarray() / self.scalers._target
                )
                .to_dataframe()
                .loc[input_idx, :]
                .values
            )

        # Finally, return the scaled measurements as a np.ndarray corresponding to
        # the input index order.
        return target_transform

    def add_lift_test_measurements(
        self: Self,
        df_lift_test: pd.DataFrame,
        likelihood: Prior | type[pmd.DimDistribution] | None = None,
        name: str = "lift_measurements",
        *,
        dist: type[pmd.DimDistribution] | None = None,
        paths: CalibrationPaths | None = None,
        central_tendency: CentralTendency = "mean",
    ) -> Self:
        """Add lift tests to the model.

        The model for the difference of a channel's saturation curve is created
        from `x` and `x + delta_x` for each channel. This random variable is
        then conditioned using the empirical lift, `delta_y`, and `sigma` of the lift test
        with the specified ``likelihood``.

        The pseudo-code for the lift test is as follows:

        .. code-block:: python

            model_estimated_lift = saturation_curve(x + delta_x) - saturation_curve(x)
            empirical_lift = delta_y
            likelihood(model_estimated_lift, sigma=sigma, observed=empirical_lift)

        Under ``link="log"`` that difference is a change in the log of the
        response, while ``delta_y`` is a change in the response. The model lift
        is then the change in the response at the row's ``date``, with every
        other term of ``mu`` held fixed:

        .. code-block:: python

            baseline = mu[date] - channel_contribution[date, channel]
            model_estimated_lift = exp(baseline + saturation_curve(x + delta_x)) - exp(
                baseline + saturation_curve(x)
            )
            model_estimated_lift *= exp(sigma[date] ** 2 / 2)  # central_tendency="mean"

        The same change in spend moves the response more in a strong week than
        in a weak one, so each row needs its date. The lift scales with the
        baseline, so these tests also inform the intercept, the seasonality, the
        controls and the other channels at their dates.

        A lift test on a channel whose spend also feeds a ``mu_effect`` (a
        funnel mediator, for example) measures the direct and the mediated
        path together, while the saturation curve is the direct path alone.
        Calibrating the curve to such a test double counts the mediated part.
        With the default ``paths="total"``, describe each test by its window
        and by the spend it is compared with instead; the model then computes
        what the test measured:

        .. code-block:: python

            mu_counterfactual = mu(counterfactual spend in the test's window and cell)
            response_change = inverse_link(mu) - inverse_link(mu_counterfactual)
            model_estimated_lift = sum(response_change, over the measurement window)
            likelihood(model_estimated_lift, sigma=sigma, observed=delta_y)

        The model's spend is the spend that ran. A test that ran in a cell and
        on dates of the model is already in that spend, so its counterfactual
        is what would have been spent without the test. A holdout study leaves
        the spend as it was and measures what it earned, so its counterfactual
        is no spend.

        Both sides are compared in the model's scaled target units: ``delta_y``
        and ``sigma`` are divided by the target scale of the test's cell, and
        ``<name>_model_estimated_lift_original_scale`` holds the lift in the
        units of ``delta_y``. The Notes of
        :meth:`add_cost_per_target_calibration` say what the total effect
        covers, what it leaves out and what it costs at every gradient step,
        which here is one more evaluation of the model per test.

        The ``x``/``delta_x`` table is a steady-state point on the saturation
        curve, with no window and no carryover. It is accepted under
        ``paths="total"`` only for a channel whose spend no ``mu_effect``
        reads, where the curve is the whole response to the channel, and it is
        what ``paths="direct"`` calibrates.

        The model has to be built before adding the lift tests.
        Lift tests can be added after a fit, but they only affect posterior
        inference after the model is fit again. Posterior metadata is refreshed
        by fitting, so adding measurements without refitting leaves the existing
        posterior unchanged.

        A window table, and any table under ``link="log"`` or time-varying media,
        refers to the model's dates by position. :meth:`fit` reuses a built
        model, so it refuses ``X`` with other dates while such a table is
        present; to fit new data, call :meth:`build_model` with it and add the
        tests again. For the same reason the model-implied lift
        describes the tests only on the fitted data, and
        :meth:`sample_posterior_predictive` keeps its posterior draws.

        Parameters
        ----------
        df_lift_test : pd.DataFrame
            DataFrame with lift test results with at least the following columns:
                * `DIM_NAME`: dimension name. One column per dimension in `mmm.dims`.
                * `channel`: channel name. Must be present in `channel_columns`.
                * `x`: x axis value of the lift test.
                * `delta_x`: change in x axis value of the lift test.
                * `delta_y`: change in y axis value of the lift test.
                * `sigma`: standard deviation of the lift test.

            ``x`` and ``delta_x`` are in the units of the channel data, which
            are delivery units and not spend for a channel converted by
            ``cost_per_unit``; ``delta_y`` and ``sigma`` are in original
            target units.

            The ``date`` column is required under ``link="log"`` and for
            time-varying media, and must hold dates of the model. ``delta_y`` is
            then the lift in one period at that date, with the spend at steady
            state. The total of a test that ran for several weeks is not that
            lift, and its mean per week includes the weeks in which carryover
            was still building up. Describe such a test by its window, below.
            Other columns are ignored when saving calibration metadata.

            A table of tests over windows replaces ``x`` and ``delta_x`` with:
                * `start_date`, `end_date`: first and last date of the test,
                  both dates of the model.
                * `measurement_end`: optional, last date the lift is summed
                  over, for a cooldown; defaults to `end_date`, also in a row
                  that leaves it empty.
                * exactly one of `delta_x` and `counterfactual_spend_factor`,
                  which give the counterfactual spend, the spend the test is
                  compared with. `delta_x` is the model's spend minus the
                  counterfactual spend in each period of the window, in the
                  units of the channel data: what a scale-up test added per
                  period, or minus the planned spend per period for a go-dark
                  test, whose window has no spend in the model's data.
                  `counterfactual_spend_factor` multiplies the model's spend
                  in the window to give the counterfactual spend: 0 for a
                  holdout study, which measures what the spend that ran
                  earned, or 0.5 for a test that doubled the spend. The
                  counterfactual spend may not be negative and has to differ
                  from the model's spend in the window.
                * `delta_y`: the target under the model's spend minus the
                  target under the counterfactual spend, summed over
                  `start_date` to `measurement_end`. For a factor at or below
                  one this is the sign of ``compute_incremental_contribution``
                  in :class:`~pymc_marketing.mmm.incrementality.Incrementality`.
                  The method warns when the sign of `delta_y` is opposite to
                  the difference in spend.
                * `sigma`: standard error of `delta_y`.

            ``delta_x`` is one number per test. A counterfactual plan that
            varied over the window is described by its mean per period, which
            is a poor description of a flighted plan.

            The window must lie inside the model's dates; a date outside them
            is refused. A ``start_date`` column marks the table as one of test
            windows, so a table that has both ``x`` and ``start_date`` is
            refused: drop or rename the columns of the format you do not mean.
        likelihood : Prior, optional
            Serializable likelihood prior, by default ``Prior("Normal")``.
            The lift-test standard errors are used as its ``sigma`` parameter.
            Supported distributions are ``Normal``, ``StudentT``, and ``Gamma``.
            Use ``Prior("StudentT", nu=...)`` for a heavier-tailed sampling
            model. A Prior-valued ``nu`` adds a free variable named from ``name``
            (for example ``lift_measurements_nu``) to the posterior. Lift
            estimates retain their signs. ``nu`` is the only parameter the
            ``Prior`` takes, since the lift data and model determine the
            others; they, ``dims`` (on the ``Prior`` or inside ``nu``) and
            ``centered=False`` are rejected, as is a ``nu`` that is a
            non-positive constant or has a prior that can go negative. A ``transform``
            only renames the observed variable to ``<name>_raw``.
        dist : pymc.dims.DimDistribution, optional
            Deprecated alias for selecting a distribution by class. Prefer a
            ``Prior`` passed to ``likelihood``.
        name : str, optional
            The name of the likelihood of the lift test contribution(s),
            by default "lift_measurements". Name change required if calling
            this method multiple times.
        paths : {"total", "direct"}, optional
            Which response the tests measured. ``"total"``, the default, is
            what an experiment measures, the direct path plus every
            ``mu_effect`` that reads the channel's spend; ``"direct"``
            calibrates the saturation curve alone and takes only the
            ``x``/``delta_x`` table. Earlier releases calibrated the
            saturation curve whatever the model. With ``paths`` unset, an
            ``x``/``delta_x`` table with a test on a channel whose spend a
            ``mu_effect`` reads still does, and emits a ``FutureWarning``; a
            future release will refuse it, as ``paths="total"`` and
            ``link="log"`` do now. The name follows the ``paths`` argument of
            :class:`~pymc_marketing.mmm.incrementality.Incrementality`.
        central_tendency : {"median", "mean"}, default ``"mean"``
            Scale of ``delta_y``. ``"mean"`` is the scale of
            an experiment, the change in the expected response; under the log
            link it multiplies the median-scale change by ``exp(sigma**2 /
            2)``, as :meth:`add_cost_per_target_calibration` does, and it
            needs the likelihood ``sigma`` to be a model variable. A wrapped
            likelihood (``Censored``) is refused under ``"mean"``. Ignored for
            the ``x``/``delta_x`` table under the identity link.

        Raises
        ------
        RuntimeError
            If the model has not been built yet.
        KeyError
            If the 'channel' column or any of the model dimensions is not present
            in df_lift_test, a window table lacks a required column, or the
            ``x``/``delta_x`` table has no ``date`` under ``link="log"``.
        UnalignedValuesError
            If a channel, a dimension label or, where it is used, a ``date`` of
            the ``x``/``delta_x`` table is not in the model.
        ValueError
            If the model already has a variable called ``name``; if ``paths`` is
            neither ``"total"`` nor ``"direct"``; if the table
            has both ``x`` and ``start_date``; if a window table is given with
            ``paths="direct"``; if the ``x``/``delta_x`` table is given with
            ``paths="total"`` and has a test on a channel whose spend a
            ``mu_effect`` reads;
            or if a window table has no rows, its dates are not model dates in
            order, a counterfactual spend is negative or equal to the model's
            spend in the window, or the likelihood is ``Gamma``; or if
            ``central_tendency="mean"`` cannot be built for the model's
            likelihood.
        NotImplementedError
            If a window table is given and a random variable lies on a path from
            spend to ``mu``.

        Examples
        --------
        Build the model first then add lift test measurements.

        .. code-block:: python

            import pandas as pd
            import numpy as np

            from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation

            from pymc_marketing.mmm.mmm import MMM

            model = MMM(
                date_column="date",
                channel_columns=["x1", "x2"],
                target_column="target",
                adstock=GeometricAdstock(l_max=8),
                saturation=LogisticSaturation(),
                yearly_seasonality=2,
                dims=("geo",),
            )

            X = pd.DataFrame(
                {
                    "date": np.tile(
                        pd.date_range(start="2025-01-01", end="2025-05-01", freq="W"), 2
                    ),
                    "x1": np.random.rand(34),
                    "x2": np.random.rand(34),
                    "target": np.random.rand(34),
                    "geo": 17 * ["FIN"] + 17 * ["SWE"],
                }
            )
            y = X["target"]

            model.build_model(X.drop(columns=["target"]), y)

            df_lift_test = pd.DataFrame(
                {
                    "channel": ["x1", "x1"],
                    "geo": ["FIN", "SWE"],
                    "x": [1, 1],
                    "delta_x": [0.1, 0.2],
                    "delta_y": [0.1, 0.1],
                    "sigma": [0.1, 0.1],
                }
            )

            model.add_lift_test_measurements(df_lift_test)

        A model with ``link="log"`` also needs the date each row refers to:

        .. code-block:: python

            log_link_model.add_lift_test_measurements(
                df_lift_test.assign(date=pd.Timestamp("2025-03-02"))
            )

        In a funnel model, where a ``mu_effect`` reads ``x1``'s spend, give
        each test its window and the spend it is compared with. Here a holdout
        study measured what four weeks of ``x1``'s spend in FIN earned,
        counted over four more weeks of carryover:

        .. code-block:: python

            df_holdout = pd.DataFrame(
                {
                    "channel": ["x1"],
                    "geo": ["FIN"],
                    "start_date": [pd.Timestamp("2025-02-02")],
                    "end_date": [pd.Timestamp("2025-02-23")],
                    "measurement_end": [pd.Timestamp("2025-03-23")],
                    "counterfactual_spend_factor": [0.0],
                    "delta_y": [0.4],
                    "sigma": [0.1],
                }
            )

            funnel_model.add_lift_test_measurements(df_holdout, name="holdout")

        Had ``x1`` gone dark in FIN in those weeks, the data would have no
        spend in the window. Such a test is described by the spend it
        replaced, ``"delta_x": [-0.5]`` for a plan of 0.5 per week, and its
        ``delta_y`` is negative.

        """
        if not hasattr(self, "model"):
            raise RuntimeError(
                "The model has not been built yet. Please, build the model first."
            )

        windowed = Calibration.START_DATE in df_lift_test.columns
        if windowed and "x" in df_lift_test.columns:
            raise ValueError(
                "df_lift_test has both 'x' and 'start_date', so it reads as a "
                "steady-state table and as a table of test windows. Drop or "
                "rename the columns of the format you do not mean: 'x' for a "
                "table of test windows, 'start_date' for a steady-state table."
            )
        if "channel" not in df_lift_test.columns:
            raise KeyError(
                "The 'channel' column is required to map the lift measurements to the model."
            )

        for dim in self.dims:
            if dim not in df_lift_test.columns:
                raise KeyError(
                    f"The {dim} column is required to map the lift measurements to the model."
                )

        if name in self.model.named_vars:
            raise ValueError(
                f"The model already has a variable {name!r}. Pass another `name` to "
                "add more lift tests."
            )

        needs_baseline = not windowed and self._link_spec.lift_needs_baseline
        if needs_baseline and Dim.DATE not in df_lift_test.columns:
            raise KeyError(
                "The 'date' column is required to map the lift measurements to a "
                f"model with link={self.link.value!r}: the same change in spend "
                "moves the response by a different amount on each date."
            )

        default_paths = paths is None
        if paths is None:
            paths = "total"
        _validate_calibration_paths(paths)
        if central_tendency not in ("mean", "median"):
            raise ValueError(
                f"central_tendency must be 'median' or 'mean', got {central_tendency!r}"
            )
        if windowed and paths == "direct":
            raise ValueError(
                "A lift table with test windows ('start_date') describes "
                "total-effect tests. paths='direct' takes the steady-state "
                "table with 'x' and 'delta_x'."
            )
        channels = self.model.coords[Dim.CHANNEL]
        mediated = sorted(
            {str(channels[position]) for position in self._spend_read_channels}
            & set(df_lift_test["channel"].astype(str))
        )
        if not windowed and paths == "total" and mediated:
            reason = (
                f"A mu_effect of this model reads the spend of {mediated}, so a "
                "lift test on these channels measures more than the saturation "
                "curve that the 'x'/'delta_x' table calibrates."
            )
            advice = (
                "Describe each test by its window ('start_date', 'end_date', "
                "optional 'measurement_end') and the spend it is compared with "
                "('delta_x' per period or 'counterfactual_spend_factor'), so the "
                "model computes the total effect"
            )
            # Earlier releases took no such table where the lift needs a baseline,
            # so there is no fit to keep working.
            if not default_paths or needs_baseline:
                raise ValueError(
                    f"{reason} {advice}, or pass paths='direct' to calibrate "
                    "the direct path only."
                )
            # Earlier releases fitted this likelihood, so it stays for a release.
            warnings.warn(
                f"{reason} This call calibrates the direct path, as earlier "
                f"releases did, and a future release will refuse it. {advice}, "
                "or pass paths='direct' to keep this likelihood.",
                FutureWarning,
                stacklevel=2,
            )
            paths = "direct"

        likelihood = _resolve_likelihood(likelihood, dist)

        mean_ratio = None
        rows: dict[str, XTensorVariable] = {}
        if windowed:
            df_lift_test, spend_change = self._validate_window_lift_tests(
                df_lift_test, likelihood
            )
            self._refuse_random_spend_paths("lift-test calibration")
            # Built before the graph changes, so a model that cannot give the
            # mean scale (a wrapped likelihood, a fixed LogNormal sigma) is
            # refused without leaving a node behind.
            mean_ratio = (
                self._link_spec.mean_ratio_tensor(
                    self.model, self.model_config["likelihood"], self.output_var
                )
                if central_tendency == "mean"
                else None
            )
            measurement_columns = [
                Calibration.START_DATE,
                Calibration.END_DATE,
                Calibration.MEASUREMENT_END,
                spend_change,
                "delta_y",
                "sigma",
            ]
        else:
            measurement_columns = [
                "x",
                "delta_x",
                "delta_y",
                "sigma",
                *(["date"] if "date" in df_lift_test.columns else []),
            ]
            if needs_baseline:
                # Tables of weekly tests put together can repeat index labels.
                df_lift_test = df_lift_test.reset_index(drop=True).assign(
                    date=lambda df: pd.to_datetime(df[Dim.DATE])
                )
                # Both refuse the call, so they come before the graph changes: a
                # label that is not in the model, a model without a mean scale.
                rows = {
                    dim: as_xtensor(index, dims=(lift_test_dim_name(name),))
                    for dim, index in exact_row_indices(
                        df_lift_test[[Dim.DATE, *self.dims, Dim.CHANNEL]], self.model
                    ).items()
                }
                if central_tendency == "mean":
                    mean_ratio = self._link_spec.mean_ratio_tensor(
                        self.model, self.model_config["likelihood"], self.output_var
                    )

        # Validate persistence before changing the PyMC graph. Only columns
        # consumed by lift calibration belong in the saved model.
        columns = list(dict.fromkeys(["channel", *self.dims, *measurement_columns]))
        calibration = {
            "format_version": 2 if windowed else 1,
            Calibration.PATHS: paths,
            **(
                {Calibration.CENTRAL_TENDENCY: central_tendency}
                if windowed or needs_baseline
                else {}
            ),
            **_calibration_frame_to_record(df_lift_test.loc[:, columns]),
            "likelihood": serialization.serialize_model_config(
                {"likelihood": likelihood}
            )["likelihood"],
            "name": name,
        }
        json.dumps(calibration)

        for mu_effect in self.mu_effects:
            mu_effect.check_lift_tests(self, df_lift_test)

        # Function to scale "delta_y", and "sigma" to same scale as target in model.
        target_transform = self._make_target_transform(df_lift_test)

        # The likelihood and its primary diagnostic use model-scaled target
        # units. Also retain a companion in the units supplied by the user.
        target_scale_factor = 1 / target_transform(np.ones(len(df_lift_test))).reshape(
            -1
        )

        if windowed:
            _add_lift_likelihood(
                self.model,
                self._window_lift(
                    df_lift_test, spend_change, name=name, mean_ratio=mean_ratio
                ),
                delta_y=target_transform(df_lift_test["delta_y"].to_numpy()).reshape(
                    -1
                ),
                sigma=target_transform(df_lift_test["sigma"].to_numpy()).reshape(-1),
                likelihood=likelihood,
                name=name,
            )
        else:
            # Function to scale "x" and "delta_x" to the same scale as their
            # respective channels.
            channel_transform = self._make_channel_transform(df_lift_test)

            df_lift_test_scaled = scale_lift_measurements(
                df_lift_test=df_lift_test,
                channel_col="channel",
                channel_columns=self.channel_columns,  # type: ignore
                channel_transform=channel_transform,
                target_transform=target_transform,
                dim_cols=list(self.dims),
            )
            # This is coupled with the name of the
            # latent process Deterministic
            time_varying_var_name = (
                "media_temporal_latent_multiplier" if self.time_varying_media else None
            )

            def steady_state_lift(
                response_before: XTensorVariable, response_after: XTensorVariable
            ) -> XTensorVariable:
                baseline = (
                    self.model[Var.MU].isel(rows, missing_dims="ignore")
                    - self.model[Var.CHANNEL_CONTRIBUTION].isel(rows)
                    if needs_baseline
                    else None
                )
                lift = self._link_spec.steady_state_lift(
                    response_before, response_after, baseline
                )
                if mean_ratio is None:
                    return lift
                return lift * mean_ratio.isel(rows, missing_dims="ignore")

            add_lift_measurements_to_likelihood_from_saturation(
                df_lift_test=df_lift_test_scaled,
                saturation=self.saturation,
                time_varying_var_name=time_varying_var_name,
                model=self.model,
                likelihood=likelihood,
                name=name,
                lift_function=steady_state_lift,
            )

        with self.model:
            pmd.Deterministic(
                original_scale_name(f"{name}_model_estimated_lift"),
                self.model[f"{name}_model_estimated_lift"]
                * as_xtensor(target_scale_factor, dims=(lift_test_dim_name(name),)),
            )

        self._lift_test_calibrations.append(calibration)

        return self

    def _validate_window_lift_tests(
        self, df_lift_test: pd.DataFrame, likelihood: Prior
    ) -> tuple[pd.DataFrame, str]:
        """Check a table of total-effect lift tests and normalize its dates.

        Returns the table with ``start_date``, ``end_date`` and
        ``measurement_end`` as dates, the last one filled with ``end_date``
        where the table gives none, and the name of the column that gives its
        counterfactual spend. Every check runs before the graph changes.
        """
        if df_lift_test.empty:
            raise ValueError("df_lift_test has no rows.")
        changes = [
            column
            for column in ("delta_x", Calibration.COUNTERFACTUAL_SPEND_FACTOR)
            if column in df_lift_test
        ]
        if len(changes) != 1:
            raise KeyError(
                "A lift table with test windows needs exactly one of 'delta_x' "
                "(the model's spend minus the counterfactual spend, per period "
                "of the window) and 'counterfactual_spend_factor' (the model's "
                "spend in the window times it is the counterfactual spend; 0 "
                "for a holdout study)."
            )
        spend_change = changes[0]
        assert_is_subset(
            {Calibration.END_DATE, "delta_y", "sigma"}, set(df_lift_test.columns)
        )
        _validate_window_lift_data(df_lift_test, likelihood, spend_change)
        if (
            spend_change == Calibration.COUNTERFACTUAL_SPEND_FACTOR
            and (df_lift_test[spend_change] < 0).any()
        ):
            raise ValueError("'counterfactual_spend_factor' must be non-negative.")

        df_lift_test = df_lift_test.copy()
        model_dates = pd.DatetimeIndex(self.model.coords[Dim.DATE])
        # A window is a slice of positions, which is empty on unordered dates.
        if not model_dates.is_monotonic_increasing:
            raise ValueError(
                "Lift tests over windows need the model's dates in increasing order."
            )
        # Without a cooldown the lift is summed to end_date.
        end_date = pd.to_datetime(df_lift_test[Calibration.END_DATE])
        df_lift_test[Calibration.MEASUREMENT_END] = pd.to_datetime(
            df_lift_test.get(Calibration.MEASUREMENT_END, end_date)
        ).fillna(end_date)
        for column in (
            Calibration.START_DATE,
            Calibration.END_DATE,
            Calibration.MEASUREMENT_END,
        ):
            dates = pd.to_datetime(df_lift_test[column])
            if not dates.isin(model_dates).all():
                raise ValueError(
                    f"Every '{column}' must be a date of the model; got "
                    f"{sorted(set(dates[~dates.isin(model_dates)].astype(str)))}."
                )
            df_lift_test[column] = dates
        if (
            (df_lift_test[Calibration.START_DATE] > df_lift_test[Calibration.END_DATE])
            | (
                df_lift_test[Calibration.END_DATE]
                > df_lift_test[Calibration.MEASUREMENT_END]
            )
        ).any():
            raise ValueError(
                "Each lift test needs start_date <= end_date <= measurement_end."
            )

        # Raises UnalignedValuesError for a channel or dim label the model lacks.
        indexers = self._window_lift_indexers(df_lift_test)
        media = self.model[Var.CHANNEL_DATA]
        spend = xr.DataArray(media.get_value(), dims=media.type.dims)
        opposite_sign = []
        for row, (window, _), change, delta_y in zip(
            df_lift_test.index,
            indexers,
            df_lift_test[spend_change],
            df_lift_test["delta_y"],
            strict=True,
        ):
            observed = spend.isel(window)
            counterfactual = (
                observed * change
                if spend_change == Calibration.COUNTERFACTUAL_SPEND_FACTOR
                else observed - change
            )
            if (counterfactual < 0).any():
                raise ValueError(
                    f"Lift test {row!r}: 'delta_x' is larger than the spend in "
                    "the window, so the counterfactual spend would be negative. "
                    "'delta_x' is the model's spend minus the counterfactual "
                    "spend, per period."
                )
            difference = observed - counterfactual
            if not (difference != 0).any():
                # A window without spend is what a go-dark test leaves in the data.
                hint = (
                    ""
                    if (observed != 0).any()
                    else " The channel has no spend in the window. For a go-dark "
                    "test that ran on these dates, give the spend it replaced as "
                    "a negative 'delta_x'."
                )
                raise ValueError(
                    f"Lift test {row!r}: the counterfactual spend equals the "
                    "model's spend in the window, so the model-implied lift is "
                    f"zero whatever the parameters.{hint}"
                )
            if float(difference.sum()) * delta_y < 0:
                opposite_sign.append(row)
        if opposite_sign:
            warnings.warn(
                f"Lift tests {opposite_sign} have a 'delta_y' whose sign is "
                "opposite to their difference in spend: the model's data has "
                "more spend than the counterfactual and 'delta_y' is negative, "
                "or the reverse. 'delta_y' is the target under the model's spend "
                "minus the target under the counterfactual spend. Check the "
                "direction of these rows unless the channel is expected to "
                "lower the target.",
                UserWarning,
                stacklevel=3,
            )
        return df_lift_test, spend_change

    def _window_lift_indexers(
        self, df_lift_test: pd.DataFrame
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Return, per lift test, where its spend changes and where its lift is summed.

        Both are positions on the model's coordinates, for ``isel``: the
        test's channel and cell on ``[start_date, end_date]``, and its cell
        on ``[start_date, measurement_end]``.
        """
        dates = pd.DatetimeIndex(self.model.coords[Dim.DATE])
        cells = exact_row_indices(df_lift_test[["channel", *self.dims]], self.model)
        start, end, measured_end = (
            dates.get_indexer(pd.DatetimeIndex(df_lift_test[column]))
            for column in (
                Calibration.START_DATE,
                Calibration.END_DATE,
                Calibration.MEASUREMENT_END,
            )
        )
        indexers = []
        for i in range(len(df_lift_test)):
            cell = {dim: int(cells[dim][i]) for dim in self.dims}
            indexers.append(
                (
                    {
                        Dim.DATE: slice(int(start[i]), int(end[i]) + 1),
                        Dim.CHANNEL: int(cells["channel"][i]),
                        **cell,
                    },
                    {Dim.DATE: slice(int(start[i]), int(measured_end[i]) + 1), **cell},
                )
            )
        return indexers

    def _window_lift(
        self,
        df_lift_test: pd.DataFrame,
        spend_change: str,
        *,
        name: str,
        mean_ratio: XTensorVariable | None,
    ) -> XTensorVariable:
        """Model-implied total lift of each test, in model-scaled target units.

        For each test, the response under the model's spend minus the response
        under the test's counterfactual spend, ``inv(mu) - inv(mu_counterfactual)``,
        summed over the test's cell and measurement window. ``mu_counterfactual``
        is ``mu`` recomputed from the channel data with the counterfactual
        spend set in the test's window; see
        :meth:`_mu_under_spend`. *mean_ratio* takes the lift from the median
        to the mean scale where the link needs it (``exp(sigma**2 / 2)`` under
        the log link). The caller divides ``delta_y`` and ``sigma`` by the
        target scale of each test's cell, so both sides are in the same units.
        """
        media = self.model[Var.CHANNEL_DATA]
        inverse = self._link_spec.inverse_link
        response = inverse(self.model[Var.MU])
        lift_dim = lift_test_dim_name(name)
        lifts = []
        for (window, measured), change in zip(
            self._window_lift_indexers(df_lift_test),
            df_lift_test[spend_change],
            strict=True,
        ):
            spend = media.isel(window)
            counterfactual = (
                spend * change
                if spend_change == Calibration.COUNTERFACTUAL_SPEND_FACTOR
                else spend - change
            )
            lift = response - inverse(self._mu_under_spend(spend.set(counterfactual)))
            if mean_ratio is not None:
                # Before the cell is picked, because the ratio can carry model dims.
                lift = lift * mean_ratio
            lifts.append(lift.isel(measured).sum().expand_dims(lift_dim))
        return ptx.concat(lifts, dim=lift_dim)

    def _channel_increment(self) -> XTensorVariable:
        """Return the per-channel increment, registered or not.

        The node registered under :attr:`LinkSpec.channel_increment_var` when
        there is one, otherwise the unregistered tensor: the identity link's
        is ``channel_contribution_original_scale``, the same tensor
        :meth:`add_original_scale_contribution_variable` builds, the log
        link's is ``channel_incremental_contribution`` on the median scale.
        A calibration checks what it can on this tensor and registers it with
        :meth:`_register_channel_increment` only once nothing is left to
        refuse, so a refused calibration leaves no node behind.
        """
        name = self._link_spec.channel_increment_var
        if name in self.model.named_vars:
            return self.model[name]
        return self._link_spec.channel_incremental_contribution(
            mu_var=self.model[Var.MU],
            channel_contribution=self.model[Var.CHANNEL_CONTRIBUTION],
            target_scale=self.model[Var.TARGET_SCALE],
        ).transpose(Dim.DATE, ...)

    def _register_channel_increment(
        self, increment: XTensorVariable
    ) -> XTensorVariable:
        """Register *increment* from :meth:`_channel_increment` and return the node.

        Returns the node already registered under the same name, if any, so
        that every calibration's likelihood depends on that one node.
        """
        name = self._link_spec.channel_increment_var
        if name in self.model.named_vars:
            return self.model[name]
        with self.model:
            return pmd.Deterministic(name, increment)

    def _refuse_random_spend_paths(self, calibration: str) -> None:
        """Refuse a total-effect calibration that a random variable would cut.

        The counterfactual response is a copy of the graph from ``channel_data``
        to ``mu``. A random variable on that path, such as a mediator written
        ``Normal(f(spend), sigma)``, has no value of its own in the copy, so
        the calibration cannot be built.
        """
        blocked = blocked_between(
            self.model, self.model[Var.CHANNEL_DATA], [self.model[Var.MU]]
        )
        if blocked:
            names = sorted(str(var.name) for var in blocked)
            raise NotImplementedError(
                f"Total-effect {calibration} needs every path from channel spend "
                f"to mu to be deterministic, but it passes through the random "
                f"variable(s) {names}. The counterfactual recomputes mu from all "
                "of the channel data, so this also applies to a channel the "
                "variable does not depend on. Write a mediator as a deterministic "
                "function of spend plus a noise term that does not depend on "
                "spend, or calibrate with paths='direct'."
            )

    def _mu_under_spend(self, spend: XTensorVariable) -> XTensorVariable:
        """Return ``mu`` recomputed with *spend* in place of the channel data.

        Every node between the channel data and ``mu`` is recomputed, so a
        change in spend moves the direct path and every ``mu_effect`` that
        reads spend, with their carryover; nothing else is copied. *spend* is
        in the units of the channel data. Build it by indexing the channel data
        (``channel_data.isel(...).set(...)``) and not from an array of its
        shape, so that the graph still evaluates when the data is replaced by
        other dates, as in a prediction.
        """
        return graph_replace(
            self.model[Var.MU], {self.model[Var.CHANNEL_DATA]: spend}, strict=False
        )

    def _total_channel_increment(self, channels: Collection[int]) -> XTensorVariable:
        r"""Per-channel increment of the whole response from zeroing that channel.

        For each channel position in *channels*, the response with the
        observed spend minus the response with that channel's spend set to
        zero in every cell and on every date, on the original scale of the
        target: :math:`s\,(\text{inv}(\mu_t) - \text{inv}(\mu^{(-c)}_t))`. It is
        the counterfactual :class:`~pymc_marketing.mmm.incrementality.Incrementality`
        evaluates over the whole window, built inside the model so that a
        calibration can constrain it. The other channels are zero.
        """
        media = self.model[Var.CHANNEL_DATA]
        inverse = self._link_spec.inverse_link
        observed = inverse(self.model[Var.MU])
        increments = [
            (
                observed
                - inverse(
                    self._mu_under_spend(media.isel({Dim.CHANNEL: index}).set(0.0))
                )
                if index in channels
                else ptx.zeros_like(observed)
            ).expand_dims(Dim.CHANNEL)
            for index in range(len(self.model.coords[Dim.CHANNEL]))
        ]
        increment = ptx.concat(increments, dim=Dim.CHANNEL)
        return (increment * self.model[Var.TARGET_SCALE]).transpose(Dim.DATE, ...)

    def add_cost_per_target_calibration(
        self: Self,
        data: pd.DataFrame | xr.Dataset | xr.DataArray,
        calibration_data: pd.DataFrame,
        name_prefix: str = "cpt_calibration",
        *,
        target_column: str = "cost_per_target",
        target_per_cost: bool = False,
        central_tendency: Literal["median", "mean"] = "mean",
        likelihood: Prior | None = None,
        paths: CalibrationPaths | None = None,
    ) -> Self:
        r"""Calibrate cost-per-target (or ROAS) with an observed likelihood on the ratio.

        By default this computes cost-per-target as
        ``mean(spend) / mean(contribution)`` over the date dimension and adds
        one observed likelihood term per calibration row, centred on that
        ratio :math:`r` and matched to the table's ``sigma``, the standard
        error of the calibration value :math:`t` in the units the table
        states it in. ``likelihood`` picks the family:

        ==============  =================  ================  ============  ==================================
        ``likelihood``  ``mu``             ``sigma``         ``observed``  penalty as :math:`r \to 0`
        ==============  =================  ================  ============  ==================================
        ``Normal``      :math:`r`          :math:`\sigma`    :math:`t`     capped at :math:`t^2 / (2\sigma^2)`
        ``StudentT``    :math:`r`          :math:`\sigma`    :math:`t`     capped lower; needs ``nu``
        ``LogNormal``   :math:`\log r`     :math:`\sigma/t`  :math:`t`     grows as :math:`(\log(r/t))^2`
        ==============  =================  ================  ============  ==================================

        A ``Normal`` on a ratio is bounded on one side.  Its negative log
        density tends to :math:`t^2 / (2\sigma^2)` as the ratio goes to zero,
        8 nats at :math:`\sigma = t/4`, so a cost-per-target calibration is a
        floor on ROAS but not a ceiling: once the sales likelihood gains more
        than that from inflating a channel, the calibration no longer holds
        it, and tightening ``sigma`` only raises the cap.  ``StudentT`` caps
        lower on purpose; it is the choice when the experiment itself may be
        wrong.  ``LogNormal`` measures the error on the log scale, so a 2x
        miss costs the same in either direction and the cost keeps growing
        as :math:`(\log(r/t))^2`.

        Near the target the families charge similar amounts: at
        :math:`\sigma = t/4` a 25% miss costs 0.50 nats under ``Normal``,
        0.56 under ``StudentT(nu=4)`` and 0.40 (over) or 0.66 (under) under
        ``LogNormal``.  At the same width the ``Normal`` charges more than
        ``LogNormal`` for every ratio above the target and less for every
        ratio below it, since :math:`\log x \le x - 1`.

        Pick the family by the error the experiment reports.  A ROAS read off
        a lift test, an incremental outcome with a Normal standard error over
        a spend the test knows, has an additive error: the ``Normal`` on a
        ROAS table is then the sampling model, it pulls harder than
        ``LogNormal`` against an overstated channel, and its cap as the ROAS
        goes to zero is what the experiment says about zero.  A CPA :math:`t`
        from such a test has the same error on the ROAS scale, so invert it
        to a ROAS :math:`1/t` with standard error :math:`\sigma / t^2` and
        calibrate that with the ``Normal``; see the examples.  The
        conversion is exact for the delta-method standard error of
        :math:`\text{spend} / \Delta y` with :math:`\Delta y` Normal and the
        spend known, and close while :math:`\sigma / t` is about 0.3 or less;
        a CPA reported as bootstrap replicates or posterior draws is inverted
        draw by draw (the mean and standard deviation of the reciprocals).
        ``LogNormal`` is the model for a value reported with a relative,
        asymmetric or log-scale interval, a CPA included, where a CPA-table
        ``Normal`` would be capped on the side an overstated channel moves
        toward.  Its width :math:`\sigma / t` is the first-order translation
        of the table's standard error into a relative one, accurate while
        :math:`\sigma / t` is about 0.3 or less: at 0.5 the ratios within 1.96
        widths of the target run from :math:`0.38\,t` to :math:`2.66\,t`,
        against :math:`0.02\,t` to :math:`1.98\,t` under the ``Normal``.  A
        log-scale standard error :math:`s` is entered exactly as
        :math:`\sigma = s\,t`.  ``LogNormal`` also assumes contributions that
        stay positive, as positive-support channel priors keep them: each
        mean is floored at :math:`10^{-12}` before the log, so the log-scale
        penalty keeps growing until a mean reaches that floor, and a negative
        contribution costs a large finite penalty with no gradient.

        Set ``target_per_cost=True`` to flip the ratio to
        ``mean(contribution) / mean(spend)``, which is ROAS when the target is
        revenue (or conversions per dollar when the target is conversions).
        Under ``Normal`` and ``StudentT`` the direction decides which side is
        capped (a ROAS table is a ceiling without a floor); under
        ``LogNormal`` the two directions give the same term while the
        contributions stay positive, so the flag only says how the table is
        written.

        The numerator and denominator are meaned separately because the ratio of
        means is the definition of the aggregate cost-per-target (or ROAS) over
        the period; averaging per-date ratios would estimate a different
        quantity.

        The ratio :math:`r` is registered as
        ``<name_prefix>_model_estimated_ratio``, one entry per row of
        ``calibration_data`` in its order.  It is in the units of the table,
        on the scale of ``central_tendency`` and for the path that ``paths``
        calibrates, so its posterior is what to compare with the calibration
        values to check a fit.

        The model side of the ratio is the per-channel level change on the
        original scale of the target: the response with the channel's term in
        the linear predictor minus the response without it,
        :math:`\Delta_{t,c} = s\,(\text{inv}(\mu_t) - \text{inv}(\mu_t - m_{t,c}))`
        where :math:`s` is the model's target scale (``target_scale``, a
        constant per cell, not the spend).  It is registered on first use and
        shared by later calibrations:

        * ``link="identity"``: :math:`\Delta_{t,c} = s\,m_{t,c}`, the tensor
          :meth:`add_original_scale_contribution_variable` registers as
          ``channel_contribution_original_scale`` (reused when present).
        * ``link="log"``: :math:`\Delta_{t,c} = s\,(e^{\mu_t} - e^{\mu_t - m_{t,c}})`,
          registered as ``channel_incremental_contribution`` on the
          conditional-median scale, like every other original-scale node under
          this link.  ``channel_contribution_original_scale`` is not used: under
          the log link it is the factor :math:`s\,e^{m_{t,c}}`, not a level
          change.

        The calibrated ratio equals
        ``mmm.incrementality.contribution_over_spend(frequency="all_time",
        central_tendency=central_tendency, paths=paths)`` draw for draw
        (for ``paths="direct"``, when every ``mu_effect`` that reads spend is
        a mediator; see the Notes), wherever that method accepts the model and
        the scale.  It asks every ``mu_effect`` that reads spend to opt in
        with ``incrementality_spec``, which this calibration does not, and it
        refuses ``"mean"`` under the identity link with a ``TruncatedNormal``
        likelihood, where this calibration uses the latent-mean change; see
        ``central_tendency``.  Three properties of that ratio to match against
        the calibration values:

        * **Full window.** ``data`` covers the model's dates, so the ratio
          averages over the whole fitted window, while an experiment run over
          part of it (a peak quarter, say) measures that part.  Both means run
          over exactly the fitted dates: the carryover of spend near the last
          date that would land after it is not counted, while that spend is,
          so the model's cost per target is an upper bound on the lifetime
          one (a ROAS a lower bound), as ``contribution_over_spend`` reports
          it.  Under the log
          link :math:`\Delta_{t,c}` scales with the baseline :math:`e^{\mu_t}`,
          so seasonality moves a window's ratio away from the full-window one
          more than under the identity link.
        * **One channel at a time.** Under the log link the per-channel
          increments do not add up to ``total_media_contribution_original_scale``,
          which removes every channel at once: for non-negative contributions
          :math:`\sum_c (1 - e^{-m_c}) \ge 1 - e^{-\sum_c m_c}`.  Do not
          calibrate per-channel values obtained by splitting a total-media
          figure.
        * **Total effect.** A channel whose spend also feeds a ``mu_effect``
          (a funnel mediator, for example) moves the response through that
          effect as well, and an experiment on it measures both paths.  With
          the default ``paths="total"`` the increment of such a channel is the
          response with the observed spend minus the response with the
          channel's spend set to zero in every cell, both computed from the
          whole linear predictor:
          :math:`\Delta_{t,c} = s\,(\text{inv}(\mu_t) - \text{inv}(\mu^{(-c)}_t))`.
          ``paths="direct"`` calibrates the ``channel_contribution`` term
          alone, which double counts the mediated part of a total-effect
          experiment.  Where no ``mu_effect`` reads the spend of a calibrated
          channel the two paths are the same and the direct graph is used.
          The Notes say what the total effect covers, what it leaves out and
          what it costs.

        Parameters
        ----------
        data : pd.DataFrame | xr.Dataset | xr.DataArray
            Spend in original units, laid out like the training ``X``: a
            DataFrame with the ``date_column``, one column per model dim and one
            per channel; an ``xr.Dataset`` with the spend in a ``_channel`` (or
            ``media``) variable; or an ``xr.DataArray`` of the spend alone. An
            xarray input is on ``date``, the model ``dims`` and ``channel``.
            Its dates and dimension labels must be exactly the model's and it
            must hold every model channel; labels are matched by value and
            reordered to the model's coordinate order. Missing values count as
            zero spend.
        calibration_data : pd.DataFrame
            DataFrame with rows specifying calibration targets. Must include:

            - ``channel``: channel name in ``self.channel_columns``
            - the column named by the ``target_column`` argument (default
              ``"cost_per_target"``): the CPT (or ROAS) value to calibrate to
            - ``sigma``: standard error of that value, in the same units;
              larger means a weaker pull. Must be positive, as must the value
              under ``LogNormal``.

            and one column per dimension in ``self.dims``.
        name_prefix : str
            Name of the observed likelihood variable; its rows sit on the
            ``_<name_prefix>`` coordinate.
        target_column : str
            Column in ``calibration_data`` holding the calibration values.
            Defaults to ``"cost_per_target"``.
        target_per_cost : bool
            If ``False`` (default), calibrate ``mean(spend) / mean(contribution)``
            (cost-per-target). If ``True``, calibrate
            ``mean(contribution) / mean(spend)`` (target-per-cost, e.g. ROAS).
        central_tendency : {"mean", "median"}, default ``"mean"``
            Scale of the calibration values.  ``"mean"`` is the scale of an
            experiment, which estimates the expected realized change in the
            response, :math:`E[y \mid \text{spend}] - E[y \mid \text{no spend}]`.
            Under the log link that is the median-scale :math:`\Delta` times
            :math:`e^{\sigma^2/2}`, taken per cell of the likelihood scale
            (per ``dims`` cell by default) inside the date average: a factor of
            1.03 at :math:`\sigma = 0.25`, 1.13 at 0.5 and 1.32 at 0.75.
            ``"median"`` drops the factor and matches the default scale of
            :meth:`~pymc_marketing.mmm.incrementality.Incrementality.contribution_over_spend`,
            but no experiment measures that scale.
            Under the identity link :math:`\Delta` is the same on both scales
            for every likelihood whose mean is ``mu`` (the default ``Normal``);
            under ``TruncatedNormal`` it leaves out the change in the
            truncation offset, as :meth:`compute_counterfactual_contributions_dataset`
            does.
            A wrapped likelihood (``Censored``, or any other prior wrapper
            that hides the distribution it holds) is refused under ``"mean"``
            on either link, as :meth:`compute_counterfactual_contributions_dataset`
            and ``contribution_over_spend`` refuse it: the wrapper moves the
            observed mean off any ``mu``-based quantity, so the increment
            would be the latent (pre-wrapper) lift labelled as the observed
            one.  ``"median"`` is not a substitute for an experiment there: it
            calibrates the median-scale lift of the latent response, which is
            appropriate only when the calibration values are themselves such
            latent-median quantities.  An observed experiment readout cannot
            be calibrated on such a model with this method.
        likelihood : Prior, optional
            Family of the calibration term, by default ``Prior("Normal")``;
            ``Prior("StudentT", nu=...)`` and ``Prior("LogNormal")`` are the
            alternatives (see the table above). ``nu`` is the only parameter
            it takes: the others come from the model and the table, and they,
            ``dims``, a ``transform`` and ``centered=False`` are refused.
            ``nu`` must be positive: a non-positive constant, or a prior that
            can go negative (``Normal``, ``StudentT``, ...), is refused. A
            Prior-valued ``nu`` (without dims) adds a free variable named
            ``{name_prefix}_nu`` to the posterior. The family is saved with
            the calibration record and restored by :meth:`load`.
        paths : {"total", "direct"}, optional
            Which response the calibration values measure. ``"total"``, the
            default, is what an experiment on the channel measures: the direct
            path plus every ``mu_effect`` that reads the channel's spend (see
            **Total effect** above). ``"direct"`` constrains
            ``channel_contribution`` alone. The two differ only for a channel
            whose spend a ``mu_effect`` reads. Earlier releases calibrated the
            direct path there, so leaving ``paths`` unset when such a channel
            is calibrated emits a ``FutureWarning``. ``LogNormal`` cannot
            calibrate the total effect of such a channel: with ``paths`` unset
            the call warns and calibrates the direct path, as earlier releases
            did, and with ``paths="total"`` it raises. The name follows the
            ``paths`` argument of
            :class:`~pymc_marketing.mmm.incrementality.Incrementality`.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        KeyError
            If ``calibration_data`` lacks a required column (``channel``,
            ``sigma``, ``target_column``, or one per model dim).
        UnalignedValuesError
            If a ``channel`` or dim label in ``calibration_data`` is not a
            model coordinate
            (:class:`~pymc_marketing.mmm.lift_test.UnalignedValuesError`).
        ValueError
            If ``central_tendency`` is not ``"mean"`` or ``"median"``, or
            ``paths`` not ``"total"`` or ``"direct"``; if
            ``likelihood`` sets any parameter other than ``StudentT``'s
            ``nu``, ``dims``, a ``transform`` or ``centered=False``, is a
            ``StudentT`` without ``nu`` or with a ``nu`` that carries dims or
            arrays, is a non-positive constant or a prior that can go
            negative, or is not one of the three families;
            if ``target_column`` is ``"channel"``, ``"sigma"`` or a model dim;
            if ``name_prefix`` is the name of the increment node or of any
            model variable other than a prior calibration with that prefix,
            or ``<name_prefix>_model_estimated_ratio`` is the name of a model
            variable;
            if a calibration value or ``sigma`` is not numeric, or a
            calibration value is not positive under ``LogNormal``; if
            ``likelihood`` is ``LogNormal`` and ``paths="total"`` calibrates a
            channel whose spend a ``mu_effect`` reads; if the
            spend labels differ from the model's or the spend is not finite;
            if ``central_tendency="mean"`` with a wrapped likelihood, or under
            the log link with a likelihood scale that is fixed rather than a
            model variable; or if, under ``LogNormal``, a calibrated row does
            not have a positive mean spend and a positive mean contribution at
            the model's initial point (a channel with no spend over the dates,
            or whose contribution is zero there).
        TypeError
            If ``likelihood`` is not a :class:`~pymc_extras.prior.Prior`.
        NotImplementedError
            If ``paths="total"`` and a random variable lies on a path from
            channel spend to ``mu``.

        Notes
        -----
        Every error is raised before the increment node is registered, so a
        refused call leaves the model unchanged.

        The following holds for ``paths="total"`` when a ``mu_effect`` reads
        the spend of a calibrated channel, and for a table of test windows in
        :meth:`add_lift_test_measurements`:

        * Which channels an effect reads is taken from the graph.  An effect
          that selects channels by position from the model's spend, with
          ``mmm.scaled_channel("x")`` or
          ``mmm.channel_data_scaled.isel(channel=[0, 2])``, or from
          ``channel_contribution`` in the same way, reads those channels.
          Any other read, of the whole spend or of the summed contribution
          for example, counts as every channel.  Each channel's contribution
          is taken to depend on its own spend alone, as it does with the
          library's adstock and saturation.
          When one calibrated channel is read, every channel of the call is
          calibrated on the counterfactual; calibrate the others in a call of
          their own to keep their cheaper direct graph.
        * The counterfactual response is ``mu`` recomputed from the channel
          data, so the change runs through every effect that reads
          ``channel_data`` or a node computed from it, such as
          ``channel_contribution``, with the carryover of each path.  An effect
          that keeps its own copy of the spend in a ``pm.Data`` is not moved
          and its path is left out, as it is by ``Incrementality``; read spend
          from the model (``mmm.channel_data_scaled`` or
          ``mmm.scaled_channel``) in such an effect.
        * Every path from spend to ``mu`` has to be deterministic.  A mediator
          written ``Normal(f(spend), sigma)`` is refused, also for a channel
          it does not read, because the counterfactual recomputes ``mu`` from
          all of the channel data.
        * The calibration constrains the sum of the paths.  How the sum splits
          between the direct and the mediated path is set by the mediator's
          own likelihood when the mediator is observed, and by the priors
          otherwise.
        * ``paths="direct"`` is the ``channel_contribution`` term alone.  It
          equals ``Incrementality``'s ``paths="direct"``, which holds only the
          mediators at their actual values, when every ``mu_effect`` that
          reads spend is a mediator (``role="mediator"`` in its
          ``incrementality_spec``).  A spend-reading effect with another role,
          a channel synergy for example, moves under ``Incrementality``'s
          direct path but not under this one.
        * The model is evaluated once more per calibrated channel, or per lift
          test, at every gradient step.  As a rough guide, on two years of
          weekly data with 8 channels and one mediator, a gradient took about
          6 times as long with every channel calibrated as under
          ``paths="direct"``, and about 9 times as long with 20 lift tests as
          with none.
        * A row of a table of test windows changes one channel in one cell,
          and each row is its own counterfactual.  A test that changed several
          channels or cells at once is not the sum of such rows where an
          effect pools their spend.
        * The total increment is not registered as a node.  The node that is
          registered, ``channel_contribution_original_scale`` (identity link)
          or ``channel_incremental_contribution`` (log link), is the direct
          path whatever ``paths`` is.  For a channel whose spend an effect
          reads, a ratio computed from it is not the calibrated one; read
          ``<name_prefix>_model_estimated_ratio``.
        * ``<name_prefix>_model_estimated_ratio`` uses the spend passed as
          ``data``, which covers the fitted dates.  In a
          :meth:`sample_posterior_predictive` call on new dates it divides
          that spend by the contribution on the new dates, as the observed
          variable does, so it describes the calibration on the fitted dates
          only.

        Calibration rows and options are saved in ``idata.attrs`` and the spend
        in the ``cost_per_target_spend`` group when fitting, and restored by
        :meth:`load`. Adding calibration after a fit changes the graph but not
        the saved posterior or these records; refit before saving that change
        (:meth:`save` warns when they differ).

        The spend covers the model's dates and dimension labels. :meth:`fit`
        reuses a built model, so it refuses ``X`` with other dates or labels
        while this calibration is present; to fit new data, call
        :meth:`build_model` with it, re-add the calibration with spend for its
        dates, and fit.

        Examples
        --------
        Build a model and calibrate CPT for selected (dims, channel) with the
        default ``Normal``, which reads ``sigma`` as an additive error on the
        CPA scale:

        .. code-block:: python

            # spend data in original scale with the same structure as X
            spend_df = X.copy()
            # e.g., if X contains impressions, replace with monetary spend
            # spend_df[channels] = ...

            calibration_df = pd.DataFrame(
                {
                    "channel": ["C1", "C2"],
                    "geo": ["US", "US"],  # dims columns as needed
                    "cost_per_target": [30.0, 45.0],
                    "sigma": [2.0, 3.0],
                }
            )

            mmm.add_cost_per_target_calibration(
                data=spend_df,
                calibration_data=calibration_df,
                name_prefix="cpt_calibration",
            )

        Calibrate ROAS instead. For a ROAS read off a lift test, with a Normal
        standard error on the incremental outcome, the default ``Normal`` is
        the sampling model:

        .. code-block:: python

            roas_df = pd.DataFrame(
                {
                    "channel": ["C1", "C2"],
                    "geo": ["US", "US"],
                    "roas": [3.5, 2.0],
                    "sigma": [0.3, 0.2],
                }
            )

            mmm.add_cost_per_target_calibration(
                data=spend_df,
                calibration_data=roas_df,
                name_prefix="roas_calibration",
                target_column="roas",
                target_per_cost=True,
            )

        A CPA from a lift test is calibrated as the ROAS it inverts to, with
        the default ``Normal``:

        .. code-block:: python

            cpa = calibration_df["cost_per_target"]
            roas_from_cpa = calibration_df.assign(
                roas=1 / cpa, sigma=calibration_df["sigma"] / cpa**2
            )

            mmm.add_cost_per_target_calibration(
                data=spend_df,
                calibration_data=roas_from_cpa,
                name_prefix="cpa_as_roas",
                target_column="roas",
                target_per_cost=True,
            )

        For a CPA reported with a relative or log-scale interval, measure the
        error on the log scale instead, so that the pull keeps growing however
        far the channel's ROAS moves from the experiment:

        .. code-block:: python

            from pymc_extras.prior import Prior

            mmm.add_cost_per_target_calibration(
                data=spend_df,
                calibration_data=calibration_df,
                name_prefix="cpa_lognormal",
                likelihood=Prior("LogNormal"),
            )
        """
        if not hasattr(self, "model"):
            raise RuntimeError("Model must be built before adding calibration.")
        if central_tendency not in ("median", "mean"):
            raise ValueError(
                f"central_tendency must be 'median' or 'mean', got {central_tendency!r}"
            )
        default_paths = paths is None
        if paths is None:
            paths = "total"
        _validate_calibration_paths(paths)
        if target_column in {"channel", "sigma", *self.dims}:
            raise ValueError(
                f"target_column {target_column!r} collides with a label or sigma "
                "column of calibration_data; use a distinct column for the "
                "calibration values."
            )

        # A name that is, or will be, a model variable is refused before any
        # graph change: the observed variable and the ratio this call
        # registers. Only a prior calibration with the same prefix -- its
        # observed variable plus its `_<prefix>` coord -- is skipped, and it
        # owns the ratio name, so that name is checked after the skip.
        if name_prefix == self._link_spec.channel_increment_var:
            raise ValueError(
                f"name_prefix {name_prefix!r} is reserved for the increment node "
                "this calibration registers; choose another name."
            )
        if name_prefix in self.model.named_vars:
            is_calibration = (
                name_prefix in {rv.name for rv in self.model.observed_RVs}
                and f"_{name_prefix}" in self.model.coords
            )
            if not is_calibration:
                raise ValueError(
                    f"name_prefix {name_prefix!r} is already the name of a model "
                    "variable; choose another name."
                )
            warnings.warn(
                f"Cost-per-target potentials with name '{name_prefix}' already exist. "
                "Skipping to avoid duplicates.",
                UserWarning,
                stacklevel=2,
            )
            return self
        ratio_name = cost_per_target_ratio_name(name_prefix)
        if ratio_name in self.model.named_vars:
            raise ValueError(
                f"name_prefix {name_prefix!r} would register the ratio "
                f"{ratio_name!r}, which is already the name of a model "
                "variable; choose another name."
            )

        # Validate required columns in calibration_data
        if "channel" not in calibration_data.columns:
            raise KeyError("'channel' column missing in calibration_data")
        if target_column not in calibration_data.columns:
            raise KeyError(f"{target_column!r} column missing in calibration_data")
        for dim in self.dims:
            if dim not in calibration_data.columns:
                raise KeyError(
                    f"The {dim} column is required in calibration_data to map to model dims."
                )
        # The table and likelihood checks (sigma column, channel and dim
        # labels, numeric values, likelihood contents) run before anything
        # touches the graph, so a bad table is refused before the increment
        # node is registered.
        indices, targets, sigmas, likelihood = validate_cost_per_target_rows(
            calibration_data,
            self.model,
            target_column=target_column,
            likelihood=likelihood,
        )

        # For a channel whose spend reaches mu only through channel_contribution
        # the total and direct increments are equal, draw for draw, so the
        # direct graph is kept unless an effect reads a calibrated channel.
        mediated = [
            str(self.model.coords[Dim.CHANNEL][position])
            for position in sorted(
                self._spend_read_channels & set(map(int, indices[Dim.CHANNEL]))
            )
        ]
        total = paths == "total" and bool(mediated)
        if total and likelihood.distribution == "LogNormal":
            reason = (
                "LogNormal needs a positive model ratio in every draw, and the "
                f"total increment of {mediated}, whose spend a mu_effect reads, "
                "is the difference of two runs of the model, whose sign no prior "
                "fixes."
            )
            if not default_paths:
                raise ValueError(
                    f"{reason} Use Prior('Normal') or Prior('StudentT', nu=...), "
                    "or pass paths='direct'."
                )
            # Earlier releases fitted this likelihood, so it stays for a release.
            warnings.warn(
                f"{reason} This call calibrates the direct path, as earlier "
                "releases did, and a future release will refuse it. Pass "
                "paths='direct' to keep this likelihood.",
                FutureWarning,
                stacklevel=2,
            )
            paths, total = "direct", False
        if total:
            self._refuse_random_spend_paths("cost-per-target calibration")
            if default_paths:
                warnings.warn(
                    "add_cost_per_target_calibration calibrates the total effect "
                    "by default. A mu_effect of this model reads the spend of "
                    f"{mediated}, so for these channels this is not the "
                    "direct-path likelihood that earlier releases fitted. Pass "
                    "paths='total' to keep the total effect or paths='direct' "
                    "for the earlier behaviour; either one silences this "
                    "warning, which a future release will remove.",
                    FutureWarning,
                    stacklevel=2,
                )

        channel_data_dims = self.model.named_vars_to_dims[Var.CHANNEL_DATA]

        # Prepare spend data as xarray (original units)
        spend_ds = (
            to_mmm_dataset(
                data,
                date_column=self.date_column,
                dims=self.dims,
                channel_columns=self.channel_columns,
            )
            .transpose(*channel_data_dims)
            .fillna(0)
        )

        # Only the dimension coordinates take part in the likelihood or in the
        # saved spend group; auxiliary coordinates would make value-identical
        # spend arrays look different and could not share one Dataset.
        spend_xarray = spend_ds._channel.reset_coords(drop=True)

        # The spend is combined with model tensors by dimension name, not by
        # label, so it is aligned to the model's coordinate order here. Labels
        # must match exactly; only their order may differ.
        for dim in channel_data_dims:
            model_labels = pd.Index(self.model.coords[dim])
            spend_labels = pd.Index(spend_xarray.coords[dim].values)
            indexer = _label_indexer(spend_labels, model_labels)
            if indexer is None:
                raise ValueError(
                    f"Spend data coordinates for dim {dim!r} do not match model "
                    f"coords: expected {model_labels.tolist()}, got "
                    f"{spend_labels.tolist()}"
                )
            spend_xarray = spend_xarray.isel({dim: indexer})
        if not np.isfinite(spend_xarray.values).all():
            raise ValueError(
                "Spend data must contain finite values after missing entries are "
                "filled with 0."
            )

        # Record the inputs this likelihood consumes before any graph change.
        # Label columns hold the model coordinates matched by the validator, in
        # their coordinate dtype (object Timestamp selectors become temporal
        # columns, so they compare correctly after a NetCDF load); the values
        # and sigma are the float arrays the likelihood uses. The spend array is
        # kept once per distinct array and referenced by name from the record.
        rows = pd.DataFrame(
            {
                **{
                    column: pd.Series(self.model.coords[column]).to_numpy()[
                        indices[column]
                    ]
                    for column in ("channel", *self.dims)
                },
                target_column: targets,
                "sigma": sigmas,
            }
        )
        spend_var = next(
            (
                key
                for key, stored in self._cost_per_target_spend.items()
                if stored.equals(spend_xarray)
            ),
            name_prefix,
        )
        # A total-effect record differs from a direct one only where spend
        # reaches mu off the direct path. Such a record is version 3, so that a
        # release that predates `paths` refuses it rather than replaying it as
        # a direct-path calibration; otherwise the two are the same likelihood.
        calibration = {
            "format_version": 3 if total else 2,
            Calibration.PATHS: paths,
            "name_prefix": name_prefix,
            "target_column": target_column,
            "target_per_cost": bool(target_per_cost),
            Calibration.CENTRAL_TENDENCY: central_tendency,
            "likelihood": serialization.serialize_model_config(
                {"likelihood": likelihood}
            )["likelihood"],
            "spend_var": spend_var,
            **_calibration_frame_to_record(rows),
        }
        json.dumps(calibration)

        # Built before the increment is registered, so a model that cannot give
        # the mean scale fails without changing the graph.
        mean_ratio = (
            self._link_spec.mean_ratio_tensor(
                self.model, self.model_config["likelihood"], self.output_var
            )
            if central_tendency == "mean"
            else None
        )
        # Under LogNormal the calibration can still be refused on the model
        # ratio at the initial point, so that check runs on the unregistered
        # increment and a refused call leaves no node behind. The likelihood
        # is then built on the registered node, so every calibration depends
        # on it. These are the steps of add_cost_per_target_observations with
        # the registration in between; a new family-specific check belongs in
        # both places.
        cost_value = as_xtensor(spend_xarray)
        # The total increment is a counterfactual run of mu per calibrated
        # channel, specific to these rows, so it is not registered or shared
        # with other calibrations.
        increment = (
            self._total_channel_increment(set(indices[Dim.CHANNEL]))
            if total
            else self._channel_increment()
        )
        if likelihood.distribution == "LogNormal":
            _validate_positive_cost_per_target_means(
                self.model,
                *_gather_cost_per_target_means(
                    cost_value,
                    increment if mean_ratio is None else increment * mean_ratio,
                    indices,
                    dim=f"_{name_prefix}",
                ),
            )
        if total:
            # Nothing here reads the direct increment, but the posterior
            # carries its node whichever path is calibrated.
            self._register_channel_increment(self._channel_increment())
        else:
            increment = self._register_channel_increment(increment)
        _add_cost_per_target_likelihood(
            self.model,
            cost_value,
            increment if mean_ratio is None else increment * mean_ratio,
            indices,
            targets,
            sigmas,
            likelihood,
            name_prefix=name_prefix,
            target_per_cost=target_per_cost,
        )

        self._cost_per_target_spend.setdefault(spend_var, spend_xarray.copy())
        self._cost_per_target_calibrations.append(calibration)

        return self

    def _prepare_fit(self, data: Any = None) -> None:
        """Refuse fit data whose labels the model's calibration does not cover.

        :meth:`fit` reuses a built model. The cost-per-target spend of that
        model covers the dates and dimension labels it was built with, and a
        lift test over a window, or under time-varying media or the log link,
        refers to its dates. The fit data is what :meth:`build_from_idata`
        rebuilds the model from on load, where neither could be replayed for
        other labels, so such data is refused before sampling.

        Raises
        ------
        ValueError
            If the model carries cost-per-target calibration, or lift tests
            over windows or under time-varying media or the log link, and the
            fit data has dates or dimension labels other than the model's.
        """
        super()._prepare_fit(data)
        fit_data = self.create_fit_data_group()
        tied_to_labels = (
            self._cost_per_target_calibrations or self._lift_tests_on_fitted_dates()
        )
        if not tied_to_labels or fit_data is None:
            return
        for dim, coord in ((Dim.DATE, self.date_column), *((d, d) for d in self.dims)):
            fit_labels = pd.Index(fit_data[coord].values)
            if _label_indexer(fit_labels, pd.Index(self.model.coords[dim])) is None:
                raise ValueError(
                    f"X has {dim!r} labels other than those the model holds, from "
                    "`build_model` or a prediction with `clone_model=False`. fit "
                    "reuses the built model, whose cost-per-target spend and "
                    "lift-test dates cover the labels it was built with only, so a "
                    "model saved from this fit could not be loaded. Call "
                    "`build_model(X, y)`, re-add the calibration for X, then fit."
                )

    def _validate_fit_inputs(
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: pd.Series | pd.DataFrame | xr.DataArray | np.ndarray | None = None,
    ) -> tuple[Any, Any]:
        """Check the X/y pair passed to :meth:`fit`.

        Replaces the base class's placeholder target of zeros: when ``y`` is
        omitted, ``X`` must carry the target (a ``target_column`` column in a
        DataFrame, or a ``"target"`` / ``"_target"`` variable in an
        ``xr.Dataset``), which :meth:`build_model` and :meth:`create_fit_data`
        then read. With ``y`` given, the base class checks apply unchanged.

        Raises
        ------
        ValueError
            If ``y`` is omitted and ``X`` does not carry the target, or if ``X``
            has a column or variable named like the model's output variable
            besides the target.
        """
        if y is not None:
            return super()._validate_fit_inputs(X, y)

        if not has_embedded_target(X, self.target_column):
            raise ValueError(
                "y was not provided and X does not carry the target: pass y, or "
                f"include the '{self.target_column}' column in a DataFrame X or a "
                "'target' / '_target' variable in an xr.Dataset X."
            )
        if self.output_var != self.target_column and self.output_var in X:
            raise ValueError(
                f"X includes a column named '{self.output_var}', which conflicts "
                "with the target variable."
            )
        return X, None

    def create_fit_data(
        self,
        X: pd.DataFrame | xr.Dataset | xr.DataArray,
        y: np.ndarray | pd.Series | pd.DataFrame | xr.DataArray | None = None,
    ) -> xr.Dataset:
        """Create a fit dataset aligned on date and present dimensions.

        Builds and returns an xarray ``Dataset`` that contains:

        - one data variable per column of ``X`` (for xarray input, one per channel
          and control),
        - the target variable under ``self.target_column``,
        - the data variables that mu_effects read, with their own dims, taken
          from the built model when ``X`` does not hold them, and
        - coordinates on ``(self.date_column, *dims present in X)``.

        Parameters
        ----------
        X : pd.DataFrame | xr.Dataset | xr.DataArray
            Feature data. An xarray object is normalized with
            :func:`~pymc_marketing.mmm.data_conversion.to_mmm_dataset`, as in
            :meth:`build_model`, and its media and controls are split into one
            variable per label, so the result has the same layout as for a
            DataFrame.
        y : np.ndarray | pd.Series | xr.DataArray | None, optional
            Target values. If ``None``, ``X`` must carry the target: a
            ``self.target_column`` column for a DataFrame, or a ``"target"`` (or
            ``"_target"``) variable for an ``xr.Dataset``.

        Returns
        -------
        xr.Dataset
            Dataset indexed by ``(self.date_column, *dims present in X)`` with the
            feature variables and a target variable named ``self.target_column``.
            mu_effect data keeps its own dims, which can differ from these.

        Raises
        ------
        ValueError
            - If ``self.date_column`` is missing in ``X``.
            - If ``y`` is ``None`` and ``X`` does not carry the target.
            - If ``y`` is a ``np.ndarray`` and its length does not match ``X``.
            - If ``y`` has ``date`` labels and dims other than ``date`` and the
              dims of the model present in ``X``.
            - If ``y`` has ``date`` labels and a date or a dim label of ``X`` is
              missing from ``y``.
            - If ``y`` has ``date`` labels of another type than the labels of
              ``X``, for example time-zone dates on one side only.
            - If ``y`` has no ``date`` labels and more than one dim, or a length
              other than that of ``X``.

        Notes
        -----
        - The original date column name is preserved (``self.date_column``).
        - Coordinates are assigned only for dimensions present in ``X``.
        - DataFrame input is sorted by ``(self.date_column, *dims present in X)``
          prior to conversion to xarray. xarray input keeps its label order,
          which is also the order of the model built from it.
        - A mu_effect variable on other dims, such as an extra dim, makes
          ``fit_data.to_dataframe()`` repeat every other variable along those
          dims. Select the variables on ``(self.date_column, *dims)`` before
          converting, as :meth:`build_from_idata` does for ``X``.
        - A long-format ``y`` (a MultiIndex Series or a one-column DataFrame)
          that lacks only some (date, dim) pairs does not raise: the fit data
          stores NaN for those pairs, where :meth:`build_model` uses 0. ``load``
          fills NaN with 0, so the rebuilt model still matches.
        """
        if isinstance(X, xr.Dataset | xr.DataArray):
            ds = to_mmm_dataset(
                X,
                y,
                date_column=self.date_column,
                dims=self.dims,
                channel_columns=self.channel_columns,
                control_columns=self.control_columns,
                target_column=self.target_column,
            )
            if DatasetVar.TARGET not in ds:
                raise ValueError(
                    "y was not provided and X has no 'target' / '_target' variable"
                )
            parts = [
                ds[DatasetVar.CHANNEL].to_dataset(Dim.CHANNEL),
                ds[DatasetVar.TARGET].rename(self.target_column).to_dataset(),
            ]
            if DatasetVar.CONTROL in ds:
                parts.append(ds[DatasetVar.CONTROL].to_dataset(Dim.CONTROL))
            # mu_effect data in X wins, as in the DataFrame branch. It is stored
            # as given, NaN included, while data taken from the built model went
            # through fillna(0); load fills NaN with 0 either way.
            parts.append(ds[[n for n in self._effect_data_vars() if n in ds]])
            fit_data = xr.merge(parts, combine_attrs="drop")
            if self.date_column != Dim.DATE:
                fit_data = fit_data.rename({Dim.DATE: self.date_column})
            return self._add_effect_data(
                fit_data.transpose(
                    self.date_column, *self.dims, ..., missing_dims="ignore"
                )
            )

        X_df = X.copy()

        if self.date_column not in X_df.columns:
            raise ValueError(f"'{self.date_column}' not in X columns")

        # --- Coerce y to Series ---
        if y is None:
            if self.target_column in X_df.columns:
                y_s = X_df.pop(self.target_column)
                y_s.name = self.target_column
            else:
                raise ValueError(
                    "y was not provided and the target column "
                    f"'{self.target_column}' was not found in X"
                )
        elif isinstance(y, xr.DataArray):
            y_s = y.to_series()
        elif isinstance(y, np.ndarray):
            if len(y) != len(X_df):
                raise ValueError(
                    "y length must match X when passed as ndarray"
                    f" (got len(y)={len(y)} and len(X)={len(X)})"
                )
            y_s = pd.Series(y, index=X_df.index)
        else:
            y_s = y.copy()
        y_s.name = self.target_column

        dims_in_X = [d for d in self.dims if d in X_df.columns]
        coord_cols = [self.date_column, *dims_in_X]

        # Alignment strategies
        y_da = None if y is None else _to_mmm_target(y)
        if y_da is not None and Dim.DATE in y_da.coords:
            # build_model joins a y with date labels by label, so fit_data must
            # too. Dates are converted only for the join, as build_model does.
            keys = X_df[coord_cols].assign(
                **{self.date_column: pd.to_datetime(X_df[self.date_column])}
            )
            if set(y_da.dims) != {Dim.DATE, *dims_in_X}:
                raise ValueError(
                    f"Cannot align y with X: y has dims {list(y_da.dims)}, X has "
                    f"columns {coord_cols}"
                )
            # A dim of y without labels takes the labels of X by position, in the
            # order build_model uses (category order for a categorical column).
            y_da = y_da.assign_coords(
                {
                    d: pd.factorize(X_df[d], sort=True)[1].to_numpy()
                    for d in dims_in_X
                    if d not in y_da.indexes
                }
            )
            y_labeled = (
                y_da.to_series()
                .rename(self.target_column)
                .rename_axis(index={Dim.DATE: self.date_column})
            )
            try:
                joined = keys.merge(
                    y_labeled.reset_index(),
                    on=coord_cols,
                    how="left",
                    validate="many_to_one",
                    indicator=True,
                )
            except ValueError as err:
                # For example labels of different types in X and y.
                raise ValueError(f"Cannot join y to X on {coord_cols}: {err}") from err
            if (joined["_merge"] == "left_only").any():
                raise ValueError(
                    f"A row of X has no label in y on {coord_cols}; y must cover "
                    "every date (and dim label) of X"
                )
            X_df[self.target_column] = joined[self.target_column].to_numpy()
        elif y_da is not None and y_da.ndim > 1:
            # build_model cannot pair such a y with the rows of X either.
            raise ValueError(
                f"Cannot align y with X: y has dims {list(y_da.dims)} and no 'date' "
                "labels"
            )
        elif len(y_s) == len(X_df):
            X_df[self.target_column] = y_s.to_numpy()
        else:
            raise ValueError("Cannot align y with X; incompatible indices / lengths")

        ds = X_df.sort_values(coord_cols).set_index(coord_cols).to_xarray()
        return self._add_effect_data(ds)

    def build_from_idata(self, idata: xr.DataTree) -> None:
        """Rebuild the model from a ``DataTree`` object.

        Uses the stored fit dataset in ``idata`` to reconstruct the model graph by
        calling :meth:`build_model`. This is commonly used as part of a ``load``
        workflow to restore a model prior to sampling predictive quantities.

        Parameters
        ----------
        idata : xr.DataTree
                Inference data containing the fit dataset under the ``fit_data`` group.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the labels of a custom dimension in ``fit_data`` differ from those
            of the posterior.

        Notes
        -----
        - Expects ``idata.fit_data`` to exist and contain both features and the
            target column named ``self.target_column``.
        - Sets ``self.idata`` to the provided ``idata``, enabling downstream
            methods like ``sample_posterior_predictive`` to access posterior samples.
        - The custom dimensions of the rebuilt model follow the label order of
            the posterior. Posterior draws are matched to the model by position,
            and a model fit from an ``xr.Dataset`` keeps the Dataset's order,
            while the ``fit_data`` of a DataFrame fit is sorted.
        - The model is rebuilt from an ``xr.Dataset`` made from ``fit_data``, so
            mu_effect data keeps its own dims, such as an extra dim. Dates are
            converted with ``pd.to_datetime`` for every variable. A subclass that
            overrides :meth:`build_model` receives that Dataset and no ``y``.
        - ``X`` is then set to the long frame of the ``fit_data`` variables on the
            target's dims, ``(date_column, *dims)``, without the target, whatever
            ``fit`` was given. mu_effect data on other dims is left out of it.
        - Restores lift-test calibration from ``idata.attrs`` and
            cost-per-target/ROAS calibration from ``idata.attrs`` plus the
            ``cost_per_target_spend`` group. Files written before these records
            existed, or saved with ``groups=`` that drops the spend group, load
            without those likelihoods and emit a ``UserWarning``.

        Examples
        --------
        .. code-block:: python

            mmm.build_from_idata(idata)

        """
        self.idata = idata
        if Attr.MU_EFFECTS in idata.attrs:
            mu_effects_data = json.loads(idata.attrs[Attr.MU_EFFECTS])
            ctx = DeserializationContext(idata=idata)
            self.mu_effects = [
                serialization.deserialize(effect_data, context=ctx)
                for effect_data in mu_effects_data
            ]

        # Rebuild from a Dataset, the inverse of the xarray branch of
        # create_fit_data, so mu_effect data keeps its own dims. Dates are
        # converted once, for every variable, as the DataFrame path does.
        fit_data = idata.fit_data.dataset
        if self.date_column not in fit_data.dims:
            # Older files store one row dim, with the date and dims as variables.
            index = [self.date_column, *(d for d in self.dims if d in fit_data)]
            fit_data = fit_data.to_dataframe().set_index(index).to_xarray()
        if self.date_column != Dim.DATE:
            fit_data = fit_data.rename({self.date_column: Dim.DATE})
        fit_data = fit_data.assign_coords(
            {Dim.DATE: pd.to_datetime(fit_data.indexes[Dim.DATE])}
        )
        controls = list(self.control_columns or [])
        data = {
            DatasetVar.CHANNEL: fit_data[self.channel_columns].to_dataarray(
                Dim.CHANNEL
            ),
            DatasetVar.TARGET: fit_data[self.target_column],
            **{
                name: fit_data[name]
                for name in self._effect_data_vars()
                if name in fit_data
            },
        }
        if controls:
            data[DatasetVar.CONTROL] = fit_data[controls].to_dataarray(Dim.CONTROL)
        X = xr.Dataset(data)

        if "posterior" in idata.children:
            # Every dim the posterior shares with the data, including mu_effect
            # dims such as an extra dim, follows the posterior's label order.
            self._custom_dim_order = {
                dim: idata.posterior.indexes[dim]
                for dim in X.sizes
                if dim != Dim.DATE and dim in idata.posterior.indexes
            }
        try:
            self.build_model(X)  # type: ignore
        finally:
            self._custom_dim_order = {}

        # build_model keeps the Dataset it was given as X. Expose the long frame
        # of fit_data instead, from the variables on the dims of the target.
        stored = idata.fit_data.dataset
        row_dims = set(stored[self.target_column].dims)
        frame = stored[
            [
                name
                for name, variable in stored.data_vars.items()
                if name != self.target_column and set(variable.dims) == row_dims
            ]
        ].to_dataframe()
        self.X = frame.reset_index() if self.date_column in frame.index.names else frame

        # Lift-test rows are model inputs, rather than part of fit_data. Restore
        # them after rebuilding the base MMM so their likelihood and posterior
        # model-implied-lift diagnostic are present again.
        if Attr.LIFT_TEST_CALIBRATIONS in idata.attrs:
            for calibration in json.loads(idata.attrs[Attr.LIFT_TEST_CALIBRATIONS]):
                # 1 is the x/delta_x table, 2 a table of test windows.
                if calibration.get("format_version") not in (1, 2):
                    raise ValueError(
                        "Unsupported lift-test calibration format version: "
                        f"{calibration.get('format_version')!r}. "
                        f"{_LIFT_METADATA_RECOVERY_HINT}"
                    )
                df_lift_test = _calibration_frame_from_record(calibration)
                likelihood = serialization.deserialize_model_config(
                    {"likelihood": calibration["likelihood"]}
                )["likelihood"]
                # A record saved before the likelihood checks tightened can
                # hold a Prior they now refuse; name the record, not the call.
                if isinstance(likelihood, Prior):
                    try:
                        _validate_likelihood_prior(likelihood, _LIFT_LIKELIHOODS)
                    except ValueError as error:
                        raise ValueError(
                            "Invalid lift-test calibration metadata for "
                            f"{calibration['name']!r}: {error} "
                            f"{_LIFT_METADATA_RECOVERY_HINT}"
                        ) from error
                # Records saved before `paths` existed calibrated the
                # direct path.
                self.add_lift_test_measurements(
                    df_lift_test,
                    likelihood=likelihood,
                    name=calibration["name"],
                    paths=calibration.get(Calibration.PATHS, "direct"),
                    central_tendency=calibration.get(
                        Calibration.CENTRAL_TENDENCY, "mean"
                    ),
                )

        # Cost-per-target rows and options live in attrs, the spend in its own
        # group. Metadata errors are raised by the parser; the replay below goes
        # through the public method so model-state errors keep their messages.
        records = _parse_cost_per_target_records(
            idata.attrs.get(Attr.COST_PER_TARGET_CALIBRATIONS, "[]"), self.dims
        )
        unrestored_cpt: set[str] = set()
        if records and COST_PER_TARGET_SPEND_GROUP not in idata.children:
            unrestored_cpt = {record["name_prefix"] for record in records}
            warnings.warn(
                "The saved model records cost-per-target calibration "
                f"{sorted(unrestored_cpt)} but the {COST_PER_TARGET_SPEND_GROUP!r} "
                "group holding its spend is missing (for example dropped through "
                "`save(groups=...)`); those likelihoods are not restored. Re-save "
                "the fitted model including the "
                f"{COST_PER_TARGET_SPEND_GROUP!r} group, or re-add the calibration "
                "and refit.",
                UserWarning,
                stacklevel=2,
            )
        elif records:
            spend_group = idata[COST_PER_TARGET_SPEND_GROUP].to_dataset()
            missing_spend = [
                record["spend_var"]
                for record in records
                if record["spend_var"] not in spend_group
            ]
            if missing_spend:
                raise ValueError(
                    "Invalid cost-per-target calibration metadata: spend variables "
                    f"{missing_spend} are not in the {COST_PER_TARGET_SPEND_GROUP!r} "
                    f"group. {_CPT_METADATA_RECOVERY_HINT}"
                )
            for record in records:
                self.add_cost_per_target_calibration(
                    data=spend_group[record["spend_var"]].to_dataset(
                        name=DatasetVar.CHANNEL
                    ),
                    calibration_data=record["rows"],
                    name_prefix=record["name_prefix"],
                    target_column=record["target_column"],
                    target_per_cost=record["target_per_cost"],
                    central_tendency=record[Calibration.CENTRAL_TENDENCY],
                    likelihood=record["likelihood"],
                    paths=record[Calibration.PATHS],
                )

        # Re-add any *_original_scale Deterministics that were present when the
        # model was saved.  These are added by add_original_scale_contribution_variable
        # but the PyMC model graph is not serialized, so build_model does not know
        # to recreate them.
        #
        # Primary path  : read the explicit list stored by save() in idata.attrs.
        # Fallback path : infer from idata.posterior for models saved before this
        #                 fix (original_scale_vars attr absent).
        suffix = ORIGINAL_SCALE_SUFFIX
        if Attr.ORIGINAL_SCALE_VARS in idata.attrs:
            vars_to_restore = [
                v
                for v in json.loads(idata.attrs[Attr.ORIGINAL_SCALE_VARS])
                if v in self.model.named_vars
                and (v.endswith("_contribution") or v == self.output_var)
            ]
        elif hasattr(idata, "posterior"):
            vars_to_restore = [
                v[: -len(suffix)]
                for v in idata.posterior.data_vars
                if v.endswith(suffix)
                and (
                    v[: -len(suffix)].endswith("_contribution")
                    or v[: -len(suffix)] == self.output_var
                )
                and v[: -len(suffix)] in self.model.named_vars
            ]
        else:
            vars_to_restore = []

        # Cost-per-target restoration under the identity link already registered
        # ``channel_contribution_original_scale`` (and a calibration may itself be
        # named ``<var>_original_scale``); skip those so the call below does not
        # warn about them.
        vars_to_restore = [
            var
            for var in vars_to_restore
            if original_scale_name(var) not in self.model.named_vars
        ]
        if vars_to_restore:
            self.add_original_scale_contribution_variable(var=vars_to_restore)

        # Every observed term of the fitted graph should be back. Anything left
        # over is most likely calibration whose inputs the file does not carry
        # (saved before calibration persistence, or with `groups=` that dropped
        # them), though an observed variable added by hand looks the same.
        if "observed_data" in idata.children:
            missing_terms = sorted(
                set(idata.observed_data.data_vars)
                - {rv.name for rv in self.model.observed_RVs}
                - unrestored_cpt
            )
            if missing_terms:
                warnings.warn(
                    f"The saved observed data has likelihood terms {missing_terms} "
                    "that the rebuilt model lacks. These are likely calibration "
                    "terms whose inputs were not stored with the model (files "
                    "saved before calibration persistence, or saved with "
                    "`groups=` that dropped them); those likelihoods are not "
                    "restored.",
                    UserWarning,
                    stacklevel=2,
                )

    def set_cost_per_unit(
        self,
        cost_per_unit: pd.DataFrame,
    ) -> None:
        """Set or update cost_per_unit metadata for the fitted model.

        Allows post-hoc specification of conversion factors after model
        fitting.  Computes ``channel_spend = channel_data * cost_per_unit``
        and stores it in ``idata.constant_data``.  This precomputed spend
        is used by ``get_channel_spend()`` for ROAS calculations.

        Parameters
        ----------
        cost_per_unit : pd.DataFrame
            Wide-format DataFrame.  Rows are ``(date, *custom_dims)``
            combinations; columns are channel names with cost values.
            Not all model channels need to appear; missing channels
            default to 1.0 (assumed already in spend units).

        Raises
        ------
        RuntimeError
            If model has not been fitted yet (no idata available).
        ValueError
            If date/dim values don't match the fitted data.

        Notes
        -----
        Setting a channel's historical price is what lets the budget optimizer
        derive the ``reference_spend`` of a spend-dependent
        :class:`~pymc_marketing.mmm.price_response.PowerPriceResponse` on it,
        as the on-air mean of ``channel_spend``. It does not attest that the
        channel's data are in delivery units: the table is written the same way
        at fit time and here, after the fit, without touching the model, so a
        curved response always needs ``assume_delivery_units=True``.
        """
        if not hasattr(self, "idata") or self.idata is None:
            raise RuntimeError(
                "Model must be fitted before setting cost_per_unit. "
                "Call mmm.fit() first."
            )

        if not hasattr(self.idata, "constant_data"):
            raise ValueError("DataTree missing constant_data group")

        if Var.CHANNEL_DATA not in self.idata.constant_data:
            raise ValueError(
                "DataTree constant_data is missing 'channel_data'. "
                "Cannot compute channel_spend without channel_data."
            )

        cost_per_unit_array = self._build_cost_per_unit_array(cost_per_unit)
        channel_data = self.idata.constant_data[Var.CHANNEL_DATA]
        self.idata.constant_data[Var.CHANNEL_SPEND] = channel_data * cost_per_unit_array
        self._cost_per_unit_input = cost_per_unit
        self.idata.attrs[Attr.COST_PER_UNIT] = cost_per_unit.to_json(
            orient="split", date_format="iso"
        )


class BudgetOptimizerWrapper(OptimizerCompatibleModelWrapper):
    """Wrapper for the BudgetOptimizer to handle multi-dimensional model."""

    def __init__(
        self,
        model: MMM,
        start_date: str,
        end_date: str,
        compile_kwargs: dict | None = None,
    ):
        warnings.warn(
            "BudgetOptimizerWrapper is deprecated. "
            "Use mmm.budget_optimizer(start_date, end_date, ...) instead. "
            "To build response samples for BudgetPlots or BudgetSummaryFactory "
            "from BudgetOptimizer.evaluate_response_distribution, see "
            "https://www.pymc-marketing.io/en/stable/guide/mmm/data_export.html"
            "#budget-allocation-samples",
            DeprecationWarning,
            stacklevel=2,
        )
        self.model_class = model
        self.start_date = start_date
        self.end_date = end_date
        # Compute the number of periods to allocate budget for
        self.zero_data = create_zero_dataset(
            model=self.model_class,
            start_date=start_date,
            end_date=end_date,
            include_carryover=True,
        )
        self.num_periods = len(self.zero_data.coords[Dim.DATE]) - self.adstock.l_max
        self.compile_kwargs = compile_kwargs
        # Adding missing dependencies for compatibility with BudgetOptimizer
        self._channel_scales = 1.0

    @property
    def plot(self) -> BudgetPlots | MMMPlotSuite | MMMPlotSuiteFacade:
        """Access budget plotting functionality."""
        if self.model_class.plot_suite == "new":
            return BudgetPlots()
        return self.model_class.plot

    @property
    def summary(self) -> Any:
        """Access budget summary DataFrame generation functionality.

        Stateless namespace mirroring :attr:`plot` but returning tabular
        summaries with HDI statistics for frontend export.

        Returns
        -------
        BudgetSummaryFactory
            Factory with ``allocation_roas`` and ``contribution_over_time``.

        Examples
        --------
        .. code-block:: python

            samples = optimizer.sample_response_distribution(...)
            df = optimizer.summary.allocation_roas(samples=samples)
            records = df.to_dict(orient="records")

        See Also
        --------
        BudgetPlots.summary : Same factory via ``optimizer.plot.summary``
        """
        from pymc_marketing.mmm.summary import BudgetSummaryFactory

        if self.model_class.plot_suite == "new":
            return BudgetSummaryFactory
        raise AttributeError(
            "Budget summary export requires plot_suite='new' on the wrapped MMM."
        )

    def __getattr__(self, name):
        """Delegate attribute access to the wrapped MMM model."""
        try:
            # First, try to get the attribute from the wrapper itself
            return object.__getattribute__(self, name)
        except AttributeError:
            # If not found, delegate to the wrapped model
            try:
                return getattr(self.model_class, name)
            except AttributeError as e:
                # Raise an AttributeError if the attribute is not found in either
                raise AttributeError(
                    f"'{type(self).__name__}' object and its wrapped 'MMM' object have no attribute '{name}'"
                ) from e

    def optimization_model(self, num_periods: int) -> pm.Model:
        """Return a PyMC model configured for ``num_periods`` optimisation steps.

        Uses the wrapper's pre-built zero data (which includes carryover
        periods) to produce a model consistent with the old
        ``_set_predictors_for_optimization`` path.

        Parameters
        ----------
        num_periods : int
            Number of optimisation periods (accepted for backward compatibility,
            not used directly).

        Returns
        -------
        pymc.Model
            A cloned PyMC model ready for budget optimization.
        """
        dataset_xarray = self.model_class._posterior_predictive_data_transformation(
            X=self.zero_data,
            include_last_observations=False,
        )
        pymc_model = self.model_class._set_xarray_data(
            dataset_xarray=dataset_xarray,
            model=self.model_class.model.copy(),
        )
        for mu_effect in self.model_class.mu_effects:
            mu_effect.check_scenario_use(self.model_class)
            mu_effect.set_data(self.model_class, pymc_model, dataset_xarray)
        return pymc_model

    def _set_predictors_for_optimization(self, num_periods: int) -> pm.Model:
        """Return the respective PyMC model (deprecated). Use :meth:`optimization_model` instead."""
        warnings.warn(
            "_set_predictors_for_optimization is deprecated. "
            "Use optimization_model() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.optimization_model(num_periods)

    def _parse_cost_per_unit_for_optimizer(
        self,
        df: pd.DataFrame,
    ) -> xr.DataArray:
        """Parse a cost_per_unit DataFrame for the optimization window.

        Delegates to the model class's ``_parse_cost_per_unit_df()`` with coordinates
        appropriate for the optimization window rather than training data.

        Parameters
        ----------
        df : pd.DataFrame
            Wide-format DataFrame with ``"date"`` column and channel columns.

        Returns
        -------
        xr.DataArray
            Dims ``("date", *custom_dims, "channel")`` with ``date`` length
            ``num_periods``.
        """
        channels = self.model_class.channel_columns
        custom_dims = tuple(self.model_class.dims)
        dates = pd.DatetimeIndex(df["date"].unique()).sort_values()

        custom_dim_coords = None
        if custom_dims:
            idata = self.model_class.idata
            custom_dim_coords = {
                dim: idata.constant_data.coords[dim].values  # type: ignore[union-attr]
                for dim in custom_dims
            }

        return self.model_class._parse_cost_per_unit_df(
            df=df,
            channels=channels,
            dates=dates,
            custom_dims=custom_dims,
            custom_dim_coords=custom_dim_coords,
        )

    def optimize_budget(
        self,
        budget: float | int,
        budget_bounds: xr.DataArray | None = None,
        response_variable: str | None = None,
        utility_function: UtilityFunctionType = average_response,
        constraints: Sequence[Constraint] = (),
        budgets_to_optimize: xr.DataArray | None = None,
        budget_distribution_over_period: xr.DataArray | None = None,
        cost_per_unit: pd.DataFrame | xr.DataArray | None = None,
        callback: bool = False,
        *,
        price_response: PriceResponse | dict[str, PriceResponse] | None = None,
        **allocate_budget_kwargs,
    ) -> BudgetOptimizationResult:
        """Optimize the budget allocation for the model.

        Parameters
        ----------
        budget : float | int
            Total budget to allocate.
        budget_bounds : xr.DataArray | None
            Budget bounds per channel.
        response_variable : str, optional
            Response variable to optimize. Defaults to
            ``"total_media_contribution_original_scale"``, which is built from
            the channel contribution alone. Pass
            ``"total_response_original_scale"`` for a model with ``mu_effects``,
            whose contributions the default cannot see; leaving this unset on
            such a model warns.
        utility_function : UtilityFunctionType
            Utility function to maximize.
        constraints : Sequence[Constraint], optional
            Constraints for the optimizer. Each element must be a
            :class:`~pymc_marketing.mmm.constraints.Constraint`. If empty (the
            default, ``()``), a default sum-equals-total-budget constraint is
            added automatically. If non-empty, the caller is in charge: no
            default is added. Pass
            :func:`~pymc_marketing.mmm.constraints.build_default_sum_constraint`
            explicitly to keep the sum constraint alongside custom ones.
        budgets_to_optimize : xr.DataArray | None
            Mask defining which budgets to optimize.
        budget_distribution_over_period : xr.DataArray | None
            Fixed temporal distribution of each budget cell across periods.
            Must have dims ``("date", *budget_dims)`` where ``"date"``
            has length ``num_periods``. Values must sum to 1 along
            ``"date"`` for every combination of the remaining dims
            (i.e., ``budget_distribution_over_period.sum(dim="date")``
            must be all ones). Each value is the fraction of that
            cell's total budget assigned to the corresponding period.
            If None, budget is distributed uniformly
            (``1 / num_periods`` per period).
        cost_per_unit : pd.DataFrame or xr.DataArray or None, optional
            Cost per unit conversion factors for the **optimization period**.
            Converts budgets from monetary units (e.g., dollars) to the
            model's native channel units (e.g., impressions).

            - pd.DataFrame: Wide-format with a ``"date"`` column matching the
              optimization window dates, plus one column per channel.
              Missing channels default to 1.0 (no conversion).
            - xr.DataArray: Must have dims ``("date", *budget_dims)`` where
              ``date`` has length ``num_periods``.

            If None, no conversion is applied (budgets are assumed to be in
            the model's native units).

            **This is independent of the historical cost_per_unit.**
        callback : bool
            Whether to track optimization progress; when True the returned
            result's ``callback_info`` attribute holds per-iteration information.
        price_response : PriceResponse or dict[str, PriceResponse] or None, optional
            Spend-dependent price of a delivered unit; see
            :class:`~pymc_marketing.mmm.price_response.PowerPriceResponse`. Forwarded to
            :class:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer`.
        **allocate_budget_kwargs
            Additional arguments for :meth:`~pymc_marketing.mmm.budget_optimizer.BudgetOptimizer.allocate_budget`.

        Returns
        -------
        BudgetOptimizationResult
            Result object with ``budgets``, ``scipy_result``, ``optimized_vars``
            and ``callback_info`` attributes. Iterating it yields
            ``(budgets, scipy_result)``, so two-element unpacking keeps working.

        Raises
        ------
        TypeError
            If ``cost_per_unit`` is neither a DataFrame nor a DataArray.
        NotImplementedError
            If ``response_variable`` reaches a frozen deterministic over ``date``, a
            path that exists only on the dates the MMM was fitted on, as
            ``total_response_original_scale`` does with the contribution of a mu
            effect that freezes one. The optimizer refuses it.
        """
        from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

        cost_per_unit_da = None
        if cost_per_unit is not None:
            if isinstance(cost_per_unit, pd.DataFrame):
                cost_per_unit_da = self._parse_cost_per_unit_for_optimizer(
                    cost_per_unit
                )
            elif isinstance(cost_per_unit, xr.DataArray):
                cost_per_unit_da = cost_per_unit
            else:
                raise TypeError(
                    "cost_per_unit must be a pd.DataFrame or xr.DataArray, "
                    f"got {type(cost_per_unit)}"
                )

        if cost_per_unit is None and self.data.cost_per_unit is not None:
            warnings.warn(
                "Model has cost_per_unit set (channel_spend in constant_data), "
                "but cost_per_unit was not passed to optimize_budget. ",
                UserWarning,
                stacklevel=2,
            )

        response_variable = self.model_class._resolve_response_variable(
            response_variable
        )

        allocator = BudgetOptimizer(
            num_periods=self.num_periods,
            utility_function=utility_function,
            response_variable=response_variable,
            constraints=constraints,
            budgets_to_optimize=budgets_to_optimize,
            budget_distribution_over_period=budget_distribution_over_period,
            cost_per_unit=cost_per_unit_da,
            price_response=price_response,
            model=self,
            compile_kwargs=self.compile_kwargs,
        )

        return allocator.allocate_budget(
            total_budget=budget,
            budget_bounds=budget_bounds,
            callback=callback,
            **allocate_budget_kwargs,
        )

    def _apply_budget_distribution_pattern(
        self,
        data_with_noise: xr.Dataset,
        budget_distribution: xr.DataArray,
    ) -> xr.Dataset:
        if np.issubdtype(budget_distribution.coords[Dim.DATE].dtype, np.integer):
            unique_dates = (
                pd.DatetimeIndex(data_with_noise.coords[Dim.DATE].values)
                .unique()
                .sort_values()
            )
            date_mapping = {i: date for i, date in enumerate(unique_dates)}
            new_coords = dict(budget_distribution.coords)
            new_coords[Dim.DATE] = [
                date_mapping[i] for i in budget_distribution.coords[Dim.DATE].values
            ]
            _budget_distribution = xr.DataArray(
                budget_distribution.values,
                dims=budget_distribution.dims,
                coords=new_coords,
            )
        else:
            _budget_distribution = budget_distribution

        result = data_with_noise.copy()
        result[DatasetVar.CHANNEL] = data_with_noise[DatasetVar.CHANNEL] * (
            _budget_distribution * self.num_periods
        )
        return result

    def _apply_carryover_effect(
        self,
        data_with_noise: xr.Dataset,
    ) -> xr.Dataset:
        dates = pd.DatetimeIndex(data_with_noise.coords[Dim.DATE].values)
        inferred_freq = infer_frequency(dates)
        if inferred_freq is None:
            warnings.warn(
                "Could not infer frequency. Using weekly ('W').",
                UserWarning,
                stacklevel=2,
            )
            inferred_freq = "W"

        cutoff_date = _shift_by_periods(dates.max(), -self.adstock.l_max, inferred_freq)

        result = data_with_noise.copy()
        result[DatasetVar.CHANNEL] = data_with_noise[DatasetVar.CHANNEL].where(
            data_with_noise.coords[Dim.DATE] <= cutoff_date, 0
        )
        return result

    def sample_response_distribution(
        self,
        allocation_strategy: xr.DataArray,
        noise_level: float = 0.001,
        additional_var_names: list[str] | None = None,
        include_last_observations: bool = False,
        include_carryover: bool = True,
        budget_distribution_over_period: xr.DataArray | None = None,
    ) -> xr.Dataset:
        """Generate synthetic dataset and sample posterior predictive based on allocation.

        Parameters
        ----------
        allocation_strategy : xr.DataArray
            The allocation strategy for the channels.
        noise_level : float
            The relative level of noise to add to the data allocation.
        additional_var_names : list[str] | None
            Additional variable names to include in the posterior predictive sampling.
        include_last_observations : bool
            Whether to include the last observations for continuity.
        include_carryover : bool
            Whether to include carryover effects.
        budget_distribution_over_period : xr.DataArray | None
            Fixed temporal distribution of each budget cell across periods.
            Must have dims ``("date", *budget_dims)`` where ``"date"``
            has length ``num_periods``. Values must sum to 1 along
            ``"date"`` for every combination of the remaining dims
            (i.e., ``budget_distribution_over_period.sum(dim="date")``
            must be all ones). If provided, multiplies the allocation
            by this distribution to create the per-period spending
            pattern.

        Returns
        -------
        xr.Dataset
            The posterior predictive samples based on the synthetic dataset.

        Raises
        ------
        NotImplementedError
            If a mu effect takes only the dates the MMM was fitted on
            (``supports_new_dates=False``), since this samples the posterior
            predictive on the window's dates, as prediction on any other dates is.
        """
        data = create_zero_dataset(
            model=self,
            start_date=self.start_date,
            end_date=self.end_date,
            channel_xr=allocation_strategy.to_dataset(dim=Dim.CHANNEL),
            include_carryover=include_carryover,
        )

        data_with_noise = add_noise_to_channel_allocation(
            df=data,
            channels=self.channel_columns,
            rel_std=noise_level,
            seed=42,
        )

        # Apply budget distribution pattern if provided
        if budget_distribution_over_period is not None:
            data_with_noise = self._apply_budget_distribution_pattern(
                data_with_noise=data_with_noise,
                budget_distribution=budget_distribution_over_period,
            )

        if include_carryover:
            data_with_noise = self._apply_carryover_effect(data_with_noise)

        if Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE not in self.model.named_vars:
            raise ValueError(
                "'channel_contribution_original_scale' is not in the model. "
                "Call `mmm.add_original_scale_contribution_variable(['channel_contribution'])` "
                "before calling `sample_response_distribution`."
            )

        constant_data = xr.merge(
            [
                allocation_strategy.to_dataset(name=Var.ALLOCATION),
                (allocation_strategy * self.num_periods).to_dataset(
                    name=Var.TOTAL_ALLOCATION
                ),
            ]
        )
        _dataset = data_with_noise[DatasetVar.CHANNEL].to_dataset(dim=Dim.CHANNEL)

        var_names = [
            self.output_var,
            Var.CHANNEL_CONTRIBUTION,
            Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE,
            Var.TOTAL_MEDIA_CONTRIBUTION_ORIGINAL_SCALE,
        ]
        if additional_var_names is not None:
            var_names.extend(additional_var_names)

        response = (
            self.sample_posterior_predictive(
                X=data_with_noise,
                extend_idata=False,
                include_last_observations=include_last_observations,
                var_names=var_names,
                progressbar=False,
            )
            .merge(constant_data)
            .merge(_dataset)
        )
        response.attrs["pymc_marketing_version"] = __version__
        return response
