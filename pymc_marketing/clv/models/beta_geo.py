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
"""Beta-Geometric Negative Binomial Distribution (BG/NBD) model for a non-contractual customer population across continuous time."""  # noqa: E501

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.xtensor as ptx
import xarray
from pymc.util import RandomState
from pymc_extras.prior import Prior, VariableFactory
from scipy.special import betaln, expit, hyp2f1

from pymc_marketing.clv.distributions import BetaGeoNBD
from pymc_marketing.clv.models.basic import CLVModel
from pymc_marketing.clv.utils import to_xarray
from pymc_marketing.model_config import ModelConfig
from pymc_marketing.names.clv import NEW_CUSTOMER_VARS, Col, Dim, NewCustomerVar, Var
from pymc_marketing.serialization import serialization
from pymc_marketing.terms import (
    Dot,
    ModelTerm,
    Named,
    Parameter,
    Product,
    Ref,
    Sum,
    Transform,
    _as_plain_tensor,
    _deserialize_child,
    build_param,
    collect_coords,
    collect_terms,
    data_vars,
    register_data,
)


@serialization.register
@dataclass
class _Covariates(Named):
    """A covariate recipe carrying the DataFrame columns it consumes."""

    cols: Sequence[str] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the named recipe with its columns."""
        return {**super().to_dict(), "cols": list(self.cols)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Covariates:
        """Reconstruct a covariate recipe from its serialized form."""
        return cls(
            name=data["name"],
            expr=_deserialize_child(data["expr"]),
            dims=data.get("dims"),
            cols=data.get("cols", ()),
        )


def _covariate_dataset(
    data: pd.DataFrame,
    *,
    purchase_cols: Sequence[str],
    dropout_cols: Sequence[str],
) -> xarray.Dataset:
    """Build the single dataset all covariate terms share."""
    # dtype=float with na_value: mixed float/bool frames (e.g. pd.get_dummies
    # output) and nullable pandas dtypes would otherwise become object arrays
    # PyMC cannot consume ("Unsupported dtype for TensorType: object").
    # Missing values become NaN and are rejected in ``build_model``.
    data_vars = {}
    if purchase_cols:
        data_vars["purchase_data"] = (
            (Dim.CUSTOMER_ID, Dim.PURCHASE_COVARIATE),
            data[purchase_cols].to_numpy(dtype=float, na_value=np.nan),
        )
    if dropout_cols:
        data_vars["dropout_data"] = (
            (Dim.CUSTOMER_ID, Dim.DROPOUT_COVARIATE),
            data[dropout_cols].to_numpy(dtype=float, na_value=np.nan),
        )
    return xarray.Dataset(
        data_vars,
        coords={
            Dim.CUSTOMER_ID: data[Col.CUSTOMER_ID].to_numpy(),
            Dim.PURCHASE_COVARIATE: list(purchase_cols),
            Dim.DROPOUT_COVARIATE: list(dropout_cols),
        },
    )


def create_purchase_covariates(
    purchase_covariate_cols: Sequence[str],
    *,
    scale_prior: VariableFactory | None = None,
    coefficient_prior: VariableFactory | None = None,
) -> _Covariates:
    """Create the standard BG/NBD purchase-rate covariate recipe.

    Composes ``alpha = alpha_scale * exp(-X @ beta)`` outside the model.
    The columns become part of the returned term, so passing this recipe
    replaces the deprecated ``purchase_covariate_cols`` config key.

    Parameters
    ----------
    purchase_covariate_cols : sequence of str
        DataFrame columns for the covariates.
    scale_prior : VariableFactory, optional
        Prior for ``alpha_scale``. Defaults to ``Prior("Weibull", alpha=2, beta=10)``.
    coefficient_prior : VariableFactory, optional
        Prior for the coefficients. Defaults to ``Prior("Normal", mu=0, sigma=1)``
        with ``dims="purchase_covariate"``.

    Returns
    -------
    _Covariates
        The ``alpha`` recipe with the columns embedded.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.clv.models.beta_geo import create_purchase_covariates

        alpha = create_purchase_covariates(["income", "age"])
        model = BetaGeoModel(model_config={"alpha": alpha})
    """
    cols = list(purchase_covariate_cols)
    scale = scale_prior or Prior("Weibull", alpha=2, beta=10)
    # copy.deepcopy works for any VariableFactory (LaplacePrior, Scaled),
    # not just pymc_extras.Prior
    coefficient = copy.deepcopy(coefficient_prior or Prior("Normal", mu=0, sigma=1))
    if hasattr(coefficient, "dims"):
        coefficient.dims = Dim.PURCHASE_COVARIATE
    expr = Parameter(Var.ALPHA_SCALE, prior=scale) * Transform(
        -Dot(
            var_name="purchase_data",
            name=Var.PURCHASE_COEFFICIENT_ALPHA,
            prior=coefficient,
        ),
        func=ptx.math.exp,
    )
    return _Covariates("alpha", expr, dims=Dim.CUSTOMER_ID, cols=cols)


def _dropout_exp_dot(coefficient: VariableFactory, name: str) -> Transform:
    """Shared ``exp(dropout_data @ beta)`` factor of the a/b recipe expressions."""
    return Transform(
        Dot(var_name="dropout_data", name=name, prior=coefficient),
        func=ptx.math.exp,
    )


def create_dropout_covariates(
    dropout_covariate_cols: Sequence[str],
    *,
    a_prior: VariableFactory | None = None,
    b_prior: VariableFactory | None = None,
    phi_prior: VariableFactory | None = None,
    kappa_prior: VariableFactory | None = None,
    coefficient_prior: VariableFactory | None = None,
) -> tuple[ModelTerm, ModelTerm]:
    """Create the standard BG/NBD dropout covariate recipes.

    By default the recipes reproduce the pooled structure of the deprecated
    ``dropout_covariate_cols`` config key: ``phi_dropout`` and
    ``kappa_dropout`` are free variables, ``a_scale = phi_dropout *
    kappa_dropout`` and ``b_scale = (1 - phi_dropout) * kappa_dropout`` are
    deterministics, and ``a = a_scale * exp(X @ beta_a)`` / ``b = b_scale *
    exp(X @ beta_b)``. The columns become part of the returned terms, so
    passing these recipes replaces the deprecated ``dropout_covariate_cols``
    config key.

    Pass ``a_prior`` / ``b_prior`` for the nested form instead: independent
    ``a_scale`` and ``b_scale`` free variables. The two prior styles are
    mutually exclusive: passing ``a_prior``/``b_prior`` together with
    ``phi_prior``/``kappa_prior`` raises ``ValueError`` because one style
    would be silently ignored.

    Parameters
    ----------
    dropout_covariate_cols : sequence of str
        DataFrame columns for the covariates.
    a_prior : VariableFactory, optional
        Prior for ``a_scale`` in the nested form. Defaults to
        ``Prior("Beta", alpha=2, beta=3)``.
    b_prior : VariableFactory, optional
        Prior for ``b_scale`` in the nested form. Defaults to
        ``Prior("Beta", alpha=3, beta=2)``.
    phi_prior : VariableFactory, optional
        Prior for ``phi_dropout`` in the pooled form. Defaults to
        ``Prior("Uniform", lower=0, upper=1)``.
    kappa_prior : VariableFactory, optional
        Prior for ``kappa_dropout`` in the pooled form. Defaults to
        ``Prior("Pareto", alpha=1, m=1)``.
    coefficient_prior : VariableFactory, optional
        Prior for the coefficients. Defaults to ``Prior("Normal", mu=0, sigma=1)``
        with ``dims="dropout_covariate"``.

    Returns
    -------
    tuple of ModelTerm
        The ``a`` and ``b`` recipes, in that order: ``_Covariates`` when
        columns are given (or the nested form is requested), ``Named``
        parameters otherwise.
    """
    cols = list(dropout_covariate_cols)
    nested = a_prior is not None or b_prior is not None
    pooled = phi_prior is not None or kappa_prior is not None
    if nested and pooled:
        raise ValueError(
            "Pass either a_prior/b_prior (nested form) or "
            "phi_prior/kappa_prior (pooled form) to create_dropout_covariates, "
            "not both: the nested and pooled prior styles are mutually "
            "exclusive and the other style would be silently ignored."
        )
    if nested:
        # nested form: independent a_scale / b_scale
        a_scale = a_prior or Prior("Beta", alpha=2, beta=3)
        b_scale = b_prior or Prior("Beta", alpha=3, beta=2)
        coefficient = copy.deepcopy(coefficient_prior or Prior("Normal", mu=0, sigma=1))
        if hasattr(coefficient, "dims"):
            coefficient.dims = Dim.DROPOUT_COVARIATE
        a_expr = Parameter(Var.A_SCALE, prior=a_scale) * _dropout_exp_dot(
            coefficient, Var.DROPOUT_COEFFICIENT_A
        )
        b_expr = Parameter(Var.B_SCALE, prior=b_scale) * _dropout_exp_dot(
            coefficient, Var.DROPOUT_COEFFICIENT_B
        )
        return (
            _Covariates("a", a_expr, dims=Dim.CUSTOMER_ID, cols=cols),
            _Covariates("b", b_expr, dims=Dim.CUSTOMER_ID, cols=cols),
        )

    # pooled form (default): matches the deprecated dropout_covariate_cols path
    coefficient = copy.deepcopy(coefficient_prior or Prior("Normal", mu=0, sigma=1))
    if hasattr(coefficient, "dims"):
        coefficient.dims = Dim.DROPOUT_COVARIATE
    phi = Parameter(
        "phi_dropout", prior=phi_prior or Prior("Uniform", lower=0, upper=1)
    )
    kappa = Parameter(
        "kappa_dropout", prior=kappa_prior or Prior("Pareto", alpha=1, m=1)
    )
    if cols:
        a_expr = Named(Var.A_SCALE, phi * kappa) * _dropout_exp_dot(
            coefficient, Var.DROPOUT_COEFFICIENT_A
        )
        b_expr = Named(
            Var.B_SCALE, (1 - Ref("phi_dropout")) * Ref("kappa_dropout")
        ) * _dropout_exp_dot(coefficient, Var.DROPOUT_COEFFICIENT_B)
        return (
            _Covariates("a", a_expr, dims=Dim.CUSTOMER_ID, cols=cols),
            _Covariates("b", b_expr, dims=Dim.CUSTOMER_ID, cols=cols),
        )
    return (
        Named("a", phi * kappa),
        Named("b", (1 - Ref("phi_dropout")) * Ref("kappa_dropout")),
    )


def _is_recipe(value: Any) -> bool:
    """Return whether a config value composes terms, so counts as a recipe."""
    return isinstance(value, (ModelTerm, Sum, Product))


def _named_recipe(key: str, value: Any) -> ModelTerm:
    """Name a recipe so the built variable carries the parameter name.

    ``Parameter`` / ``Named`` values already called ``key`` pass through;
    everything else is wrapped in ``Named(key, value)`` so predictions find
    the parameter under its config key (fit_result["alpha"], not
    fit_result["alpha_scale"]).
    """
    if isinstance(value, (Parameter, Named)) and value.name == key:
        return value
    return Named(key, value)


def _default_purchase_recipe(config: ModelConfig) -> ModelTerm:
    """Build the default ``alpha`` recipe from the model configuration."""
    cols = list(config.get("purchase_covariate_cols") or [])
    if cols:
        return create_purchase_covariates(
            cols,
            scale_prior=config["alpha"],
            coefficient_prior=config.get(Var.PURCHASE_COEFFICIENT),
        )
    return Parameter("alpha", prior=config["alpha"])


def _default_nested_dropout_recipes(config: ModelConfig) -> dict[str, ModelTerm]:
    """Build the default nested (``a``/``b``) dropout recipes from the model configuration."""
    cols = list(config.get("dropout_covariate_cols") or [])
    if cols:
        a, b = create_dropout_covariates(
            cols,
            a_prior=config["a"],
            b_prior=config["b"],
            coefficient_prior=config.get(Var.DROPOUT_COEFFICIENT),
        )
        return {"a": a, "b": b}
    return {
        "a": Parameter("a", prior=config["a"]),
        "b": Parameter("b", prior=config["b"]),
    }


def _default_hierarchical_dropout_recipes(config: ModelConfig) -> dict[str, ModelTerm]:
    """Build the default hierarchical (``phi``/``kappa``) dropout recipes from the model configuration."""
    cols = list(config.get("dropout_covariate_cols") or [])
    a, b = create_dropout_covariates(
        cols,
        phi_prior=config["phi_dropout"],
        kappa_prior=config["kappa_dropout"],
        coefficient_prior=config.get(Var.DROPOUT_COEFFICIENT),
    )
    return {"a": a, "b": b}


def _validate_modeling_dataset(
    ds: xarray.Dataset,
    *,
    purchase_cols: Sequence[str],
    dropout_cols: Sequence[str],
    data_bound: set[str],
) -> None:
    """Check a dataset has the variables the recipes need.

    Parameters
    ----------
    ds : xr.Dataset
        The modeling dataset.
    purchase_cols : sequence of str
        Effective purchase covariate columns.
    dropout_cols : sequence of str
        Effective dropout covariate columns.
    data_bound : set of str
        Data variable names bound by the recipes (``Dot.var_name`` values).

    Raises
    ------
    ValueError
        If required variables or coordinates are missing, if the dataset
        provides covariate data no recipe binds, or if the covariate
        coordinate labels do not match the effective columns.
    """
    required = {Col.CUSTOMER_ID, Col.T, Col.RECENCY, Col.FREQUENCY}
    if purchase_cols:
        required.add("purchase_data")
    if dropout_cols:
        required.add("dropout_data")
    missing = required - (set(ds.data_vars) | set(ds.coords))
    if missing:
        raise ValueError(
            "The dataset is missing required variables: "
            f"{sorted(missing)}. 'customer_id' must be a coordinate; "
            "'T', 'recency', and 'frequency' must be variables with the "
            "'customer_id' dimension."
        )
    if Dim.CUSTOMER_ID not in ds.coords:
        raise ValueError("The dataset must have 'customer_id' as a coordinate.")
    if (
        not purchase_cols
        and "purchase_data" in ds.data_vars
        and "purchase_data" not in data_bound
    ):
        raise ValueError(
            "The dataset provides 'purchase_data' but no purchase covariate "
            "columns are configured. Pass a purchase covariate recipe "
            "(create_purchase_covariates) or the deprecated "
            "'purchase_covariate_cols' config key."
        )
    if (
        not dropout_cols
        and "dropout_data" in ds.data_vars
        and "dropout_data" not in data_bound
    ):
        raise ValueError(
            "The dataset provides 'dropout_data' but no dropout covariate "
            "columns are configured. Pass a dropout covariate recipe "
            "(create_dropout_covariates) or the deprecated "
            "'dropout_covariate_cols' config key."
        )
    for dim, cols in (
        (Dim.PURCHASE_COVARIATE, purchase_cols),
        (Dim.DROPOUT_COVARIATE, dropout_cols),
    ):
        if not cols:
            continue
        if dim not in ds.coords:
            raise ValueError(
                f"The dataset is missing the {dim!r} coordinate required by "
                f"the configured covariate columns {list(cols)}."
            )
        if list(ds.coords[dim].values) != list(cols):
            raise ValueError(
                f"The dataset's {dim!r} coordinate labels {list(ds.coords[dim].values)} "
                f"do not match the configured covariate columns {list(cols)}."
            )


def _dataset_to_dataframe(
    ds: xarray.Dataset,
    *,
    purchase_cols: Sequence[str],
    dropout_cols: Sequence[str],
) -> pd.DataFrame:
    """Reconstruct the modeling DataFrame from a modeling dataset.

    Prediction methods and serialization operate on DataFrames; the
    covariate columns are unwound from the ``purchase_data`` /
    ``dropout_data`` variables using their covariate coordinates.
    """
    data: dict[str, Any] = {
        Dim.CUSTOMER_ID: np.asarray(ds.coords[Dim.CUSTOMER_ID]),
        Col.T: np.asarray(ds[Col.T]),
        Col.RECENCY: np.asarray(ds[Col.RECENCY]),
        Col.FREQUENCY: np.asarray(ds[Col.FREQUENCY]),
    }
    for col, var, dim in [
        *[(col, "purchase_data", Dim.PURCHASE_COVARIATE) for col in purchase_cols],
        *[(col, "dropout_data", Dim.DROPOUT_COVARIATE) for col in dropout_cols],
    ]:
        data[col] = np.asarray(ds[var].sel({dim: col}))
    # Carry over remaining customer-level variables (e.g. extra user
    # columns such as dates) so the round-trip preserves them.
    for name in map(str, ds.data_vars):
        if name in data:
            continue
        if ds[name].dims != (Dim.CUSTOMER_ID,):
            continue
        data[name] = np.asarray(ds[name])
    return pd.DataFrame(data)


class BetaGeoModel(CLVModel):
    r"""Beta-Geometric Negative Binomial Distribution (BG/NBD) model for a non-contractual customer population across continuous time.

    First introduced by Fader, Hardie & Lee [1]_, with additional predictive methods
    and enhancements in [2]_,[3]_, [4]_ and [5]_

    The BG/NBD model assumes dropout probabilities for the customer population are Beta distributed,
    and time between transactions follows a Gamma distribution while the customer is still active.

    This model requires data to be summarized by *recency*, *frequency*, and *T* for each customer,
    using `clv.rfm_summary()` or equivalent. Modeling assumptions require *T >= recency*.

    Predictive methods have been adapted from the *BetaGeoFitter* class in the legacy ``lifetimes`` library
    (see https://github.com/CamDavidsonPilon/lifetimes/).

    Parameters
    ----------
    data : ~pandas.DataFrame
        DataFrame containing the following columns:

        * ``customer_id``: Unique customer identifier
        * ``frequency``: Number of repeat purchases
        * ``recency``: Time between the first and the last purchase
        * ``T``: Time between the first purchase and the end of the observation period
    model_config : dict, optional
        Dictionary of model prior parameters. ``alpha``, ``a``, ``b``, and
        ``r`` accept term recipes composed with
        ``create_purchase_covariates`` and ``create_dropout_covariates``
        (the covariate columns become part of the recipe); the deprecated
        ``purchase_covariate_cols`` / ``dropout_covariate_cols`` keys and
        the nested ``phi_dropout`` / ``kappa_dropout`` priors still work.
        Defaults: ``alpha`` ``Prior("Weibull", alpha=2, beta=10)``, ``r``
        ``Prior("Weibull", alpha=2, beta=1)``, ``a`` and ``b`` pooled from
        ``phi_dropout`` * ``kappa_dropout``.
    sampler_config : dict, optional
        Dictionary of sampler parameters. Defaults to *None*.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.clv import BetaGeoModel, rfm_summary

        # customer identifiers and purchase datetimes
        # are all that's needed to start modeling
        data = [
            [1, "2024-01-01"],
            [1, "2024-02-06"],
            [2, "2024-01-01"],
            [3, "2024-01-02"],
            [3, "2024-01-05"],
            [4, "2024-01-16"],
            [4, "2024-02-05"],
            [5, "2024-01-17"],
            [5, "2024-01-18"],
            [5, "2024-01-19"],
        ]
        raw_data = pd.DataFrame(data, columns=["id", "date"])
        raw_data["date"] = pd.to_datetime(raw_data["date"])

        # preprocess data
        rfm_df = rfm_summary(raw_data, "id", "date")

        # model_config and sampler_configs are optional
        model = BetaGeoModel(
            model_config={
                "r": Prior("Weibull", alpha=2, beta=1),
                "alpha": Prior("HalfFlat"),
                "a": Prior("Beta", alpha=2, beta=3),
                "b": Prior("Beta", alpha=3, beta=2),
            },
            sampler_config={
                "draws": 1000,
                "tune": 1000,
                "chains": 2,
                "cores": 2,
            },
        )

        # The default 'mcmc' fit_method provides informative predictions
        # and reliable performance on small datasets
        model.fit(data=rfm_df)
        print(model.fit_summary())

        # Maximum a Posteriori can quickly fit a model to large datasets,
        # but will give limited insights into predictive uncertainty.
        model.fit(fit_method="map")
        print(model.fit_summary())

        # Predict number of purchases for current customers
        # over the next 10 time periods
        expected_purchases = model.expected_purchases(future_t=10)

        # Predict probability customers are still active
        probability_alive = model.expected_probability_alive()

        # Predict number of purchases for a new customer over 't' time periods
        expected_purchases_new_customer = model.expected_purchases_new_customer(t=10)

    References
    ----------
    .. [1] Fader, P. S., Hardie, B. G., & Lee, K. L. (2005). “Counting your customers
           the easy way: An alternative to the Pareto/NBD model." Marketing science,
           24(2), 275-284. http://brucehardie.com/papers/018/fader_et_al_mksc_05.pdf
    .. [2] Fader, P. S., Hardie, B. G., & Lee, K. L. (2008). "Computing
           P (alive) using the BG/NBD model." http://www.brucehardie.com/notes/021/palive_for_BGNBD.pdf.
    .. [3] Fader, P. S. & Hardie, B. G. (2013) "Overcoming the BG/NBD Model's #NUM!
           Error Problem." http://brucehardie.com/notes/027/bgnbd_num_error.pdf.
    .. [4] Fader, P. S. & Hardie, B. G. (2019) "A Step-by-Step Derivation of the BG/NBD
           Model." https://www.brucehardie.com/notes/039/bgnbd_derivation__2019-11-06.pdf
    .. [5] Fader, Peter & G. S. Hardie, Bruce (2007).
           "Incorporating Time-Invariant Covariates into the Pareto/NBD and BG/NBD Models".
           https://www.brucehardie.com/notes/019/time_invariant_covariates.pdf

    """  # noqa: E501

    _model_type = "BG/NBD"  # Beta-Geometric Negative Binomial Distribution
    _skipped_config_keys = {
        "a",
        "b",
        "purchase_covariate_cols",
        "dropout_covariate_cols",
        Var.PURCHASE_COEFFICIENT,
        Var.DROPOUT_COEFFICIENT,
    }

    def __init__(
        self,
        *,
        model_config: dict | None = None,
        sampler_config: dict | None = None,
    ):
        super().__init__(
            model_config=model_config,
            sampler_config=sampler_config,
        )
        self._warn_deprecated_covariate_config()
        self._resolve_parameter_recipes()

    _DEPRECATED_CONFIG_KEYS = {
        "purchase_covariate_cols": (
            "Pass a term recipe instead, e.g. model_config={'alpha': "
            "create_purchase_covariates(['cov'])}. The columns become part "
            "of the term and are serialized with it."
        ),
        "dropout_covariate_cols": (
            "Pass term recipes instead, e.g. model_config={'a': recipe_a, "
            "'b': recipe_b} from create_dropout_covariates(['cov']). The "
            "default recipes match this pooled structure, and any custom "
            "phi_prior=/kappa_prior= also move into that recipe call. The "
            "columns become part of the terms and are serialized with them."
        ),
        Var.PURCHASE_COEFFICIENT: (
            "Pass coefficient_prior= to create_purchase_covariates instead; "
            "the prior becomes part of the serialized recipe."
        ),
        Var.DROPOUT_COEFFICIENT: (
            "Pass coefficient_prior= to create_dropout_covariates instead; "
            "the prior becomes part of the serialized recipe."
        ),
    }

    def _warn_deprecated_covariate_config(self) -> None:
        """Warn when deprecated covariate configuration keys are in ``model_config``."""
        for key, guidance in self._DEPRECATED_CONFIG_KEYS.items():
            if key in self.model_config:
                warnings.warn(
                    f"{key!r} in model_config is deprecated and will be removed "
                    f"in a future release. {guidance}",
                    DeprecationWarning,
                    stacklevel=3,
                )

    def _resolve_parameter_recipes(self) -> dict[str, ModelTerm]:
        """Resolve the parameter terms from the current ``model_config``.

        Runs on every ``_parameter_spec`` access (and once eagerly in
        ``__init__`` to surface configuration errors at creation), so config
        changes after instantiation are honored at build time.
        """
        config = self.model_config
        spec: dict[str, ModelTerm] = {}

        alpha = config["alpha"]
        if _is_recipe(alpha):
            if config.get("purchase_covariate_cols"):
                raise ValueError(
                    "Pass either an 'alpha' term recipe or "
                    "'purchase_covariate_cols', not both: the recipe carries "
                    "its own columns, and the legacy key would be ignored."
                )
            spec["alpha"] = _named_recipe("alpha", alpha)
        else:
            spec["alpha"] = _default_purchase_recipe(config)

        a, b = config.get("a"), config.get("b")
        a_is_recipe, b_is_recipe = _is_recipe(a), _is_recipe(b)
        if a_is_recipe != b_is_recipe:
            raise ValueError("Provide both 'a' and 'b' term recipes or neither.")
        if a_is_recipe:
            if config.get("dropout_covariate_cols"):
                raise ValueError(
                    "Pass either 'a'/'b' term recipes or "
                    "'dropout_covariate_cols', not both: the recipes carry "
                    "their own columns, and the legacy key would be ignored."
                )
            spec["a"] = _named_recipe("a", a)
            spec["b"] = _named_recipe("b", b)
            a_cols = getattr(spec["a"], "cols", ())
            b_cols = getattr(spec["b"], "cols", ())
            if list(a_cols) != list(b_cols):
                raise ValueError(
                    "'a' and 'b' recipes consume different covariate columns "
                    f"({list(a_cols)} != {list(b_cols)}): the model reads one "
                    "shared dropout_data variable, so both recipes must use "
                    "the same columns."
                )
        elif "a" in config and "b" in config:
            spec.update(_default_nested_dropout_recipes(config))
        else:
            spec.update(_default_hierarchical_dropout_recipes(config))

        r = config["r"]
        spec["r"] = _named_recipe("r", r) if _is_recipe(r) else Parameter("r", prior=r)
        return spec

    @property
    def default_model_config(self) -> ModelConfig:
        """Default model configuration.

        The coefficient priors are part of the parameter recipes (and their
        serialization); the deprecated ``purchase_coefficient`` /
        ``dropout_coefficient`` keys still feed the legacy covariate path.
        """
        return {
            "alpha": Prior("Weibull", alpha=2, beta=10),
            "r": Prior("Weibull", alpha=2, beta=1),
            "phi_dropout": Prior("Uniform", lower=0, upper=1),
            "kappa_dropout": Prior("Pareto", alpha=1, m=1),
        }

    @property
    def _parameter_spec(self) -> dict[str, ModelTerm]:
        """Ordered parameter terms for ``build_model``, from the current config."""
        return self._resolve_parameter_recipes()

    @property
    def purchase_covariate_cols(self) -> list[str]:
        """Purchase covariate column names from the recipe or model_config."""
        recipe = self._parameter_spec["alpha"]
        if isinstance(recipe, _Covariates):
            return list(recipe.cols)
        return list(self.model_config.get("purchase_covariate_cols", []))

    @property
    def dropout_covariate_cols(self) -> list[str]:
        """Dropout covariate column names from the recipes or model_config."""
        spec = self._parameter_spec
        for name in ("a", "b"):
            recipe = spec[name]
            if isinstance(recipe, _Covariates) and recipe.cols:
                return list(recipe.cols)
        return list(self.model_config.get("dropout_covariate_cols", []))

    @property
    def covariate_cols(self) -> list[str]:
        """All covariate column names."""
        return self.purchase_covariate_cols + self.dropout_covariate_cols

    def _validate_data(self, data: pd.DataFrame) -> None:
        """Validate BG/NBD-specific data requirements."""
        super()._validate_data(data)
        self._validate_cols(
            data,
            required_cols=[
                Col.CUSTOMER_ID,
                Col.FREQUENCY,
                Col.RECENCY,
                Col.T,
                *self.covariate_cols,
            ],
            must_be_unique=[Col.CUSTOMER_ID],
        )

    def build_model(self, data: pd.DataFrame | xarray.Dataset) -> None:  # type: ignore[override]
        """Build the model.

        The parameter terms are composed outside the model context (see
        ``_resolve_parameter_recipes``); this method only registers their
        data, builds the variables, and attaches the likelihood.

        Parameters
        ----------
        data : pd.DataFrame or xr.Dataset
            Input data with customer_id, frequency, recency, and T columns.
            A dataset may be passed instead. It must provide ``T``,
            ``recency``, and ``frequency`` variables with the
            ``customer_id`` coordinate, plus ``purchase_data`` /
            ``dropout_data`` variables when the recipes use covariates
            (covariate coordinates must match the configured columns). A
            DataFrame is reconstructed from the dataset, so prediction
            methods keep working on columns.

        Raises
        ------
        ValueError
            If the dataset is missing required variables, provides
            covariate data without configured columns, or its covariate
            coordinates do not match the configured columns.
        """
        spec = self._parameter_spec
        terms = collect_terms(list(spec.values()))
        data_bound: set[str] = set()
        for term in spec.values():
            data_bound.update(data_vars(term))

        if isinstance(data, xarray.Dataset):
            # deep copy so later edits to the caller's Dataset stay out of the model
            ds = data.copy(deep=True)
            _validate_modeling_dataset(
                ds,
                purchase_cols=self.purchase_covariate_cols,
                dropout_cols=self.dropout_covariate_cols,
                data_bound=data_bound,
            )
            self.data = _dataset_to_dataframe(
                ds,
                purchase_cols=self.purchase_covariate_cols,
                dropout_cols=self.dropout_covariate_cols,
            )
            self._validate_data(self.data)
        else:
            self._validate_data(data)
            self.data = data
            self._check_dataframe_recipe_support(data_bound)
            ds = _covariate_dataset(
                self.data,
                purchase_cols=self.purchase_covariate_cols,
                dropout_cols=self.dropout_covariate_cols,
            )
        # Fail fast on missing values in recipe-bound data: NaNs here would
        # only surface as "All initialization points failed" deep in the
        # sampler otherwise.
        for var_name in sorted(data_bound):
            if var_name in ds.data_vars and bool(ds[var_name].isnull().any()):
                raise ValueError(
                    f"The data variable {var_name!r} bound by a parameter "
                    "recipe contains missing values (NaN). Fill or drop them "
                    "before building the model."
                )
        # Persist the dataset the recipes actually bound so it survives
        # serialization (see ``create_fit_data_group``). A DataFrame build
        # without recipe-bound data keeps the base (old-shape) fit_data, so
        # plain models round-trip exactly as before this change.
        self._modeling_data = (
            ds if data_bound or isinstance(data, xarray.Dataset) else None
        )

        coords = {
            Dim.PURCHASE_COVARIATE: self.purchase_covariate_cols,
            Dim.DROPOUT_COVARIATE: self.dropout_covariate_cols,
            Dim.CUSTOMER_ID: self.data[Col.CUSTOMER_ID],
            Dim.OBS_VAR: [Col.RECENCY, Col.FREQUENCY],
        }
        coords = {**coords, **collect_coords(*terms, ds=ds)}

        with pm.Model(coords=coords) as self.model:
            for term in terms:
                register_data(term, ds=ds)

            built = {name: build_param(term) for name, term in spec.items()}

            BetaGeoNBD(
                name=Var.RECENCY_FREQUENCY,
                alpha=_as_plain_tensor(built["alpha"]),
                a=_as_plain_tensor(built["a"]),
                b=_as_plain_tensor(built["b"]),
                r=_as_plain_tensor(built["r"]),
                T=self.data[Col.T],
                observed=np.stack(
                    (self.data[Col.RECENCY], self.data[Col.FREQUENCY]), axis=1
                ),
                dims=[Dim.CUSTOMER_ID, Dim.OBS_VAR],
            )

    def _check_dataframe_recipe_support(self, data_bound: set[str]) -> None:
        """Raise for recipes the DataFrame path cannot data-bind.

        The DataFrame path can construct exactly two data variables: from
        the purchase covariate columns (``purchase_data``) and the dropout
        covariate columns (``dropout_data``). Any other recipe-bound
        variable requires an ``xr.Dataset`` passed to ``build_model``.
        """
        can_provide = {
            "purchase_data": bool(self.purchase_covariate_cols),
            "dropout_data": bool(self.dropout_covariate_cols),
        }
        for var_name in sorted(data_bound):
            if not can_provide.get(var_name, False):
                raise ValueError(
                    f"A recipe binds the data variable {var_name!r} which cannot "
                    "be constructed from a DataFrame. Pass the covariate columns "
                    "(create_purchase_covariates / create_dropout_covariates), or "
                    "an xr.Dataset to build_model."
                )

    def _check_recipes_predictable(self) -> None:
        """Raise for parameter recipes without a predictive evaluation."""
        for name, recipe in self._parameter_spec.items():
            if isinstance(recipe, (Parameter, _Covariates)):
                continue
            if not data_vars(recipe):
                continue
            raise NotImplementedError(
                f"Predictive methods are not implemented for the {name!r} recipe "
                f"({type(recipe).__name__}). Use the default recipes, "
                "create_purchase_covariates, or create_dropout_covariates."
            )

    def _extract_predictive_variables(
        self,
        data: pd.DataFrame,
        customer_varnames: Sequence[str] = (),
    ) -> xarray.Dataset:
        """
        Extract predictive variables from the data.

        Utility function assigning default customer arguments for predictive methods and converting to xarrays.
        """
        self._check_recipes_predictable()
        self._validate_cols(
            data,
            required_cols=[
                Col.CUSTOMER_ID,
                *customer_varnames,
                *self.purchase_covariate_cols,
                *self.dropout_covariate_cols,
            ],
            must_be_unique=[Col.CUSTOMER_ID],
        )

        customer_id = data[Col.CUSTOMER_ID]
        model_coords = self.model.coords
        if self.purchase_covariate_cols:
            purchase_xarray = xarray.DataArray(
                data[self.purchase_covariate_cols],
                dims=[Dim.CUSTOMER_ID, Dim.PURCHASE_COVARIATE],
                coords=[customer_id, list(model_coords[Dim.PURCHASE_COVARIATE])],
            )
            alpha_scale = self.fit_result[Var.ALPHA_SCALE]
            purchase_coefficient_alpha = self.fit_result[Var.PURCHASE_COEFFICIENT_ALPHA]
            alpha = alpha_scale * np.exp(
                -xarray.dot(
                    purchase_xarray,
                    purchase_coefficient_alpha,
                    dim=Dim.PURCHASE_COVARIATE,
                )
            )
            alpha.name = "alpha"
        else:
            alpha = self.fit_result["alpha"]

        if self.dropout_covariate_cols:
            dropout_xarray = xarray.DataArray(
                data[self.dropout_covariate_cols],
                dims=[Dim.CUSTOMER_ID, Dim.DROPOUT_COVARIATE],
                coords=[customer_id, list(model_coords[Dim.DROPOUT_COVARIATE])],
            )
            a_scale = self.fit_result[Var.A_SCALE]
            dropout_coefficient_a = self.fit_result[Var.DROPOUT_COEFFICIENT_A]
            a = a_scale * np.exp(
                xarray.dot(
                    dropout_xarray, dropout_coefficient_a, dim=Dim.DROPOUT_COVARIATE
                )
            )
            a.name = "a"

            dropout_coefficient_b = self.fit_result[Var.DROPOUT_COEFFICIENT_B]
            b_scale = self.fit_result[Var.B_SCALE]
            b = b_scale * np.exp(
                xarray.dot(
                    dropout_xarray, dropout_coefficient_b, dim=Dim.DROPOUT_COVARIATE
                )
            )
            b.name = "b"
        else:
            a = self.fit_result["a"]
            b = self.fit_result["b"]

        r = self.fit_result["r"]

        customer_vars = to_xarray(
            data[Col.CUSTOMER_ID],
            *[data[customer_varname] for customer_varname in customer_varnames],
        )
        if len(customer_varnames) == 1:
            customer_vars = [customer_vars]

        return xarray.combine_by_coords(
            (
                a,
                b,
                alpha,
                r,
                *customer_vars,
            ),
            compat="override",
        )

    def expected_purchases(
        self,
        data: pd.DataFrame | None = None,
        *,
        future_t: int | np.ndarray | pd.Series | None = None,
    ) -> xarray.DataArray:
        r"""Compute the expected number of future purchases across *future_t* time periods given *recency*, *frequency*, and *T* for each customer.

        The *data* parameter is only required for out-of-sample customers.

        Adapted from equation (10) in [1]_, and the legacy ``lifetimes`` library:
        https://github.com/CamDavidsonPilon/lifetimes/blob/41e394923ad72b17b5da93e88cfabab43f51abe2/lifetimes/fitters/beta_geo_fitter.py#L201

        Parameters
        ----------
        future_t : int, array_like
            Number of time periods to predict expected purchases.
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:

            * `customer_id`: Unique customer identifier
            * `frequency`: Number of repeat purchases
            * `recency`: Time between the first and the last purchase
            * `T`: Time between first purchase and end of observation period; model assumptions require T >= recency

        References
        ----------
        .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005a),
            "Counting Your Customers the Easy Way: An Alternative to the
            Pareto/NBD Model," Marketing Science, 24 (2), 275-84.
            https://www.brucehardie.com/papers/bgnbd_2004-04-20.pdf

        """  # noqa: E501
        if data is None:
            data = self.data

        if future_t is not None:
            data = data.assign(**{Col.FUTURE_T: future_t})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.FREQUENCY, Col.RECENCY, Col.T, Col.FUTURE_T]
        )
        a = dataset["a"]
        b = dataset["b"]
        alpha = dataset["alpha"]
        r = dataset["r"]
        x = dataset[Col.FREQUENCY]
        t_x = dataset[Col.RECENCY]
        T = dataset[Col.T]
        t = dataset[Col.FUTURE_T]

        numerator = 1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(
            r + x,
            b + x,
            a + b + x - 1,
            t / (alpha + T + t),
        )
        numerator *= (a + b + x - 1) / (a - 1)
        denominator = 1 + (x > 0) * (a / (b + x - 1)) * (
            (alpha + T) / (alpha + t_x)
        ) ** (r + x)

        return (numerator / denominator).transpose(
            "chain", "draw", Dim.CUSTOMER_ID, missing_dims="ignore"
        )

    def expected_probability_alive(
        self,
        data: pd.DataFrame | None = None,
    ) -> xarray.DataArray:
        r"""Compute the probability a customer with history *frequency*, *recency*, and *T* is currently active.

        The *data* parameter is only required for out-of-sample customers.

        Adapted from page (2) in Bruce Hardie's notes [1]_, and the legacy ``lifetimes`` library:
        https://github.com/CamDavidsonPilon/lifetimes/blob/41e394923ad72b17b5da93e88cfabab43f51abe2/lifetimes/fitters/beta_geo_fitter.py#L260

        Parameters
        ----------
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:

            * ``customer_id``: Unique customer identifier
            * ``frequency``: Number of repeat purchases
            * ``recency``: Time between the first and the last purchase
            * ``T``: Time between first purchase and end of observation period, model assumptions require T >= recency

        References
        ----------
        .. [1] Fader, P. S., Hardie, B. G., & Lee, K. L. (2008). Computing
               P (alive) using the BG/NBD model. http://www.brucehardie.com/notes/021/palive_for_BGNBD.pdf.

        """
        if data is None:
            data = self.data

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.FREQUENCY, Col.RECENCY, Col.T]
        )
        a = dataset["a"]
        b = dataset["b"]
        alpha = dataset["alpha"]
        r = dataset["r"]
        x = dataset[Col.FREQUENCY]
        t_x = dataset[Col.RECENCY]
        T = dataset[Col.T]

        log_div = (r + x) * np.log((alpha + T) / (alpha + t_x)) + np.log(
            a / (b + np.maximum(x, 1) - 1)
        )

        return xarray.where(x == 0, 1.0, expit(-log_div)).transpose(
            "chain", "draw", Dim.CUSTOMER_ID, missing_dims="ignore"
        )

    def expected_probability_no_purchase(
        self,
        t: int,
        data: pd.DataFrame | None = None,
    ) -> xarray.DataArray:
        r"""Compute the probability a customer with history frequency, recency, and T
        will have 0 purchases in the period (T, T+t].

        The data parameter is only required for out-of-sample customers.

        Adapted from Section 5.3, Equation 34 in Bruce Hardie's notes [1]_.

        Parameters
        ----------
        data : ~pandas.DataFrame
            Optional dataframe containing the following columns:

            * ``customer_id``: Unique customer identifier
            * ``frequency``: Number of repeat purchases
            * ``recency``: Time between the first and the last purchase
            * ``T``: Time between first purchase and end of observation period, model assumptions require T >= recency

        t : int
            Days after T which defines the range (T, T+t].

        References
        ----------
        .. [1] Fader, P. S. & Hardie, B. G. (2019) "A Step-by-Step Derivation of the
                BG/NBD Model." https://www.brucehardie.com/notes/039/bgnbd_derivation__2019-11-06.pdf
        """  # noqa: D205
        if data is None:
            data = self.data

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.FREQUENCY, Col.RECENCY, Col.T]
        )
        a = dataset["a"]
        b = dataset["b"]
        alpha = dataset["alpha"]
        r = dataset["r"]
        x = dataset[Col.FREQUENCY]
        t_x = dataset[Col.RECENCY]
        T = dataset[Col.T]

        E = alpha + t_x
        F = alpha + T + t
        M = alpha + T

        beta_rep = betaln(a, b + x)
        K_E = betaln(a + 1, b + x - 1) - (r + x) * np.log(E)
        K_F = beta_rep - (r + x) * np.log(F)
        K_M = beta_rep - (r + x) * np.log(M)

        K1 = np.maximum(K_E, K_F)
        K2 = np.maximum(K_E, K_M)

        numer = np.exp(K_E - K1) + np.exp(K_F - K1)
        denom = np.exp(K_E - K2) + np.exp(K_M - K2)

        prob_no_deposits = np.exp(K1 - K2) * numer / denom

        return prob_no_deposits.transpose(
            "chain", "draw", Dim.CUSTOMER_ID, missing_dims="ignore"
        )

    def expected_purchases_new_customer(
        self,
        data: pd.DataFrame | None = None,
        *,
        t: int | np.ndarray | pd.Series | None = None,
    ) -> xarray.DataArray:
        r"""Compute the expected number of purchases for a new customer across *t* time periods.

        Adapted from equation (9) in [1]_, and the legacy ``lifetimes`` library:
        https://github.com/CamDavidsonPilon/lifetimes/blob/41e394923ad72b17b5da93e88cfabab43f51abe2/lifetimes/fitters/beta_geo_fitter.py#L328

        Parameters
        ----------
        t : array_like
            Number of time periods over which to estimate purchases.

        References
        ----------
        .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005a),
            "Counting Your Customers the Easy Way: An Alternative to the
            Pareto/NBD Model," Marketing Science, 24 (2), 275-84.
            http://www.brucehardie.com/notes/021/palive_for_BGNBD.pdf

        """
        # TODO: This is extraneous now, but needed for future covariate support.
        if data is None:
            data = self.data

        if t is not None:
            data = data.assign(**{Col.NEW_CUSTOMER_T: t})

        dataset = self._extract_predictive_variables(
            data, customer_varnames=[Col.NEW_CUSTOMER_T]
        )
        a = dataset["a"]
        b = dataset["b"]
        alpha = dataset["alpha"]
        r = dataset["r"]
        t = dataset[Col.NEW_CUSTOMER_T]

        first_term = (a + b - 1) / (a - 1)
        second_term = 1 - (alpha / (alpha + t)) ** r * hyp2f1(
            r, b, a + b - 1, t / (alpha + t)
        )

        return (first_term * second_term).transpose(
            "chain", "draw", Dim.CUSTOMER_ID, missing_dims="ignore"
        )

    def distribution_new_customer(
        self,
        data: pd.DataFrame | None = None,
        *,
        T: int | np.ndarray | pd.Series | None = None,
        random_seed: RandomState | None = None,
        var_names: Sequence[NewCustomerVar] = NEW_CUSTOMER_VARS,
        n_samples: int = 1000,
    ) -> xarray.Dataset:
        """Compute posterior predictive samples of dropout, purchase rate and frequency/recency of new customers.

        In a model with covariates, if `data` is not specified, the dataset used for fitting will be used and
        a prediction will be computed for a *new customer* with each set of covariates.
        *This is not a conditional prediction for observed customers!*

        Parameters
        ----------
        data : ~pandas.DataFrame, Optional
            DataFrame containing the following columns:

            * `customer_id`: Unique customer identifier
            * `T`: Time between the first purchase and the end of the observation period

            If not provided, predictions will be ran with data used to fit model.
        T : array_like, optional
            time between the first purchase and the end of the observation period.
            Not needed if `data` parameter is provided with a `T` column.
        random_seed : ~numpy.random.RandomState, optional
            Random state to use for sampling.
        var_names : sequence of str, optional
            Names of the variables to sample from. Defaults to ["dropout", "purchase_rate", "recency_frequency"].
        n_samples : int, optional
            Number of samples to generate. Defaults to 1000

        """
        if data is None:
            data = self.data

        if T is not None:
            data = data.assign(**{Col.T: T})

        dataset = self._extract_predictive_variables(data, customer_varnames=[Col.T])
        T = dataset[Col.T].values
        # Delete "T" so we can pass dataset directly to `sample_posterior_predictive`
        del dataset[Col.T]

        if dataset.sizes["chain"] == 1 and dataset.sizes["draw"] == 1:
            # For map fit add a dummy draw dimension
            dataset = dataset.squeeze("draw").expand_dims(draw=range(n_samples))

        coords = self.model.coords.copy()  # type: ignore
        coords[Dim.CUSTOMER_ID] = data[Col.CUSTOMER_ID]

        with pm.Model(coords=coords) as pred_model:
            if self.purchase_covariate_cols:
                alpha = pm.Flat("alpha", dims=[Dim.CUSTOMER_ID])
            else:
                alpha = pm.Flat("alpha")

            if self.dropout_covariate_cols:
                a = pm.Flat("a", dims=[Dim.CUSTOMER_ID])
                b = pm.Flat("b", dims=[Dim.CUSTOMER_ID])
            else:
                a = pm.Flat("a")
                b = pm.Flat("b")

            r = pm.Flat("r")

            pm.Beta(
                Var.DROPOUT,
                alpha=a,
                beta=b,
                dims=pred_model.named_vars_to_dims.get("a"),
            )
            pm.Gamma(
                Var.PURCHASE_RATE,
                alpha=r,
                beta=alpha,
                dims=pred_model.named_vars_to_dims.get("alpha"),
            )

            BetaGeoNBD(
                name=Var.RECENCY_FREQUENCY,
                a=a,
                b=b,
                r=r,
                alpha=alpha,
                T=T,
                dims=[Dim.CUSTOMER_ID, Dim.OBS_VAR],
            )

            return pm.sample_posterior_predictive(
                dataset,
                var_names=var_names,
                random_seed=random_seed,
                predictions=True,
            ).predictions

    def distribution_new_customer_dropout(
        self,
        data: pd.DataFrame | None = None,
        *,
        random_seed: RandomState | None = None,
    ) -> xarray.Dataset:
        """Sample the Beta distribution for the population-level dropout rate.

        This is the probability that a new customer will "drop out" and make no further purchases.

        Parameters
        ----------
        random_seed : RandomState, optional
            Random state to use for sampling.

        Returns
        -------
        xarray.Dataset
            Dataset containing the posterior samples for the population-level dropout rate.

        """
        return self.distribution_new_customer(
            data=data,
            random_seed=random_seed,
            var_names=[Var.DROPOUT],
        )[Var.DROPOUT]

    def distribution_new_customer_purchase_rate(
        self,
        data: pd.DataFrame | None = None,
        *,
        random_seed: RandomState | None = None,
    ) -> xarray.Dataset:
        """Sample the Gamma distribution for the population-level purchase rate.

        This is the purchase rate for a new customer and determines the time between
        purchases for any new customer.

        Parameters
        ----------
        random_seed : RandomState, optional
            Random state to use for sampling.

        Returns
        -------
        xarray.Dataset
            Dataset containing the posterior samples for the population-level purchase rate.

        """
        return self.distribution_new_customer(
            data=data,
            random_seed=random_seed,
            var_names=[Var.PURCHASE_RATE],
        )[Var.PURCHASE_RATE]

    def distribution_new_customer_recency_frequency(
        self,
        data: pd.DataFrame | None = None,
        *,
        T: int | np.ndarray | pd.Series | None = None,
        random_seed: RandomState | None = None,
        n_samples: int = 1000,
    ) -> xarray.Dataset:
        """BG/NBD process representing purchases across the customer population.

        This is the distribution of purchase frequencies given 'T' observation periods for each customer.

        Parameters
        ----------
        data : ~pandas.DataFrame, optional
            DataFrame containing the following columns:

            * `customer_id`: Unique customer identifier
            * `T`: Time between the first purchase and the end of the observation period.
            * All covariate columns specified when model was initialized.

            If not provided, the method will use the fit dataset.
        T : array_like, optional
            Number of observation periods for each customer. If not provided, T values from fit dataset will be used.
            Not required if `data` Dataframe contains a `T` column.
        random_seed : ~numpy.random.RandomState, optional
            Random state to use for sampling.
        n_samples : int, optional
            Number of samples to generate. Defaults to 1000.

        Returns
        -------
        ~xarray.Dataset
            Dataset containing the posterior samples for the customer population.

        """
        return self.distribution_new_customer(
            data=data,
            T=T,
            random_seed=random_seed,
            var_names=[Var.RECENCY_FREQUENCY],
            n_samples=n_samples,
        )[Var.RECENCY_FREQUENCY]
