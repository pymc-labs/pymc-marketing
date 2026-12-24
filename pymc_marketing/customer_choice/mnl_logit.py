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
"""Multinomial Logit for Product Preference Analysis."""

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pymc.util import RandomState
from pymc_extras.prior import Prior

from pymc_marketing.customer_choice._choice_data_mixin import ChoiceDataMixin
from pymc_marketing.model_builder import (
    ModelBuilder,
    SamplingMethod,
)
from pymc_marketing.model_config import parse_model_config
from pymc_marketing.names.customer_choice import Attr, Dim, Var
from pymc_marketing.version import __version__


@dataclass(frozen=True)
class MNLogitPreprocessedData:
    """Arrays and metadata built from choice data before a model is created.

    Attributes
    ----------
    X : np.ndarray
        Alternative-specific covariates of shape
        ``(n_obs, n_alts, n_covariates)``.
    F : np.ndarray or None
        Fixed covariates of shape ``(n_obs, n_fixed_covariates)``, or ``None``
        when the utility equations have no fixed covariates.
    y : np.ndarray
        Encoded choices of shape ``(n_obs,)``.
    alternatives : list of str
        Alternative names in utility-equation order.
    fixed_covar : np.ndarray
        Unique fixed-covariate names taken from the utility equations.
    coords : dict
        Coordinates for the PyMC model.
    """

    X: np.ndarray
    F: np.ndarray | None
    y: np.ndarray
    alternatives: list[str]
    fixed_covar: np.ndarray
    coords: dict[str, Sequence[str] | Sequence[int]]


class MNLogit(ChoiceDataMixin, ModelBuilder):
    """
    Multinomial Logit class.

    Class to perform a multinomial logit analysis with the
    specific intent of determining the product attribute
    effects on consumer preference.

    Parameters
    ----------
    choice_df : pd.DataFrame, optional
        Deprecated. Pass the choice data to :meth:`fit` instead.
        A wide DataFrame where each row is a choice scenario.
        Product-specific attributes are stored in columns, and the dependent variable identifies the chosen product.

    utility_equations : list of formula strings
        Formulas specifying how to model the utility of each product alternative.
        The formulas use Wilkinson style notation.
        The target product is specified as a function of the alternative-specific attributes.
        Individual-specific attributes may be added after a ``|``::

            target_product ~ target_attribute1 + target_attribute2 | individual_attribute

    depvar : str
        The name of the dependent variable in the choice_df.

    covariates : list of str
        Covariate names (e.g., ['X1', 'X2']).

    model_config : dict, optional
        Model configuration. If None, the default config is used.

    sampler_config : dict, optional
        Sampler configuration. If None, the default config is used.

    Examples
    --------
    The format of `choice_df`:

        +------------+------------+------------+------------+------------+
        | Depvar     | alt_1_X1   | alt_1_X2   | alt_2_X1   | alt_2_X2   |
        +============+============+============+============+============+
        | alt_1      | 2.4        | 4.5        | 5.4        | 6.7        |
        +------------+------------+------------+------------+------------+
        | alt_2      | 3.5        | 6.7        | 2.3        | 8.9        |
        +------------+------------+------------+------------+------------+

    Example `utility_equations` list:

    .. code-block:: python

        utility_equations = [
            "alt_1 ~ X1_alt1 + X2_alt1 | income",
            "alt_2 ~ X1_alt2 + X2_alt2 | income",
            "alt_3 ~ X1_alt3 + X2_alt3 | income",
        ]

    Create the model with its settings and pass the choice data to ``fit``:

    .. code-block:: python

        mnl = MNLogit(
            utility_equations=utility_equations,
            depvar="depvar",
            covariates=["X1", "X2"],
        )
        mnl.fit(choice_df)

    """

    #: Deterministics on these models span the full (obs, alts) panel, so the
    #: vectorized recompute would spike transient memory. Keep them streaming
    #: draw-by-draw out of the sampler instead.
    _recompute_deterministics = False

    _model_type = "Multinomial Logit Model"
    version = "0.2.0"

    #: Name of the ``pm.Data`` container holding the fixed covariates.
    _fixed_data_name = Var.F

    #: Attribute holding the design matrix stored by :meth:`build_model`.
    _X_data_name = "X"

    def __init__(
        self,
        choice_df: pd.DataFrame | None = None,
        utility_equations: list[str] | None = None,
        depvar: str | None = None,
        covariates: list[str] | None = None,
        model_config: dict | None = None,
        sampler_config: dict | None = None,
    ):
        """Initialize the model.

        Raises
        ------
        TypeError
            If the deprecated first positional argument is neither ``None``
            nor a :class:`pandas.DataFrame`.
        ValueError
            If any of ``utility_equations``, ``depvar`` or ``covariates`` is None.
        """
        self._raise_if_choice_df_not_dataframe(
            choice_df, ("utility_equations", "depvar", "covariates")
        )
        if utility_equations is None or depvar is None or covariates is None:
            self._raise_missing_settings(
                utility_equations=utility_equations,
                depvar=depvar,
                covariates=covariates,
            )
        self._warn_if_choice_df_at_init(choice_df)

        self.choice_df: pd.DataFrame | None = None
        self.depvar: str = depvar
        self.covariates: list[str] = covariates
        self._set_choice_inputs(choice_df, utility_equations)

        model_config = model_config or {}
        model_config = parse_model_config(model_config)

        super().__init__(model_config=model_config, sampler_config=sampler_config)

    @property
    def default_model_config(self) -> dict:
        """Default model configuration.

        This is a Categorical likelihood, Normal intercept,
        and a Normal vector of beta coefficients

        Returns
        -------
        dict
            The default model configuration.

        """
        alphas = Prior("Normal", mu=0, sigma=5, dims=Dim.ALTS)
        betas = Prior("Normal", mu=0, sigma=1, dims=Dim.ALT_COVARIATES)
        betas_fixed = Prior(
            "Normal", mu=0, sigma=1, dims=(Dim.ALTS, Dim.FIXED_COVARIATES)
        )

        return {
            "alphas_": alphas,
            "betas": betas,
            "betas_fixed_": betas_fixed,
            "likelihood": Prior(
                "Categorical",
                p=0,
                dims=Dim.OBS,
            ),
        }

    @property
    def default_sampler_config(self) -> dict:
        """Default sampler configuration."""
        return {}

    @property
    def output_var(self) -> str:
        """The output variable of the model."""
        return Var.Y

    @property
    def _serializable_model_config(self) -> dict[str, int | float | dict]:  # type: ignore
        result: dict[str, int | float | dict] = {
            "alphas_": self.model_config["alphas_"].to_dict(),
            "likelihood": self.model_config["likelihood"].to_dict(),
            "betas": self.model_config["betas"].to_dict(),
            "betas_fixed_": self.model_config["betas_fixed_"].to_dict(),
        }

        return result

    @classmethod
    def load_from_idata(cls, idata: xr.DataTree, check: bool = True) -> "MNLogit":
        """Create the model from a DataTree, migrating the legacy ``betas_fixed`` key.

        Releases before 1.3.0 saved the ``betas_fixed_`` prior under the key
        ``betas_fixed``, and the saved model ``id`` hashes that key. Such a file
        loads with the prior under ``betas_fixed_``, and its ``id`` is computed
        again from the migrated configuration.

        Parameters
        ----------
        idata : xr.DataTree
            The DataTree to load the model from. The attrs of a legacy file are
            updated in place.
        check : bool, optional
            Whether to check that the model id matches the id in the DataTree.
            Defaults to True.

        Returns
        -------
        MNLogit
            The loaded model.

        Warns
        -----
        DeprecationWarning
            If the saved ``model_config`` uses the legacy key ``betas_fixed``.
        """
        model_config = json.loads(idata.attrs[Attr.MODEL_CONFIG])
        if "betas_fixed" in model_config and "betas_fixed_" not in model_config:
            warnings.warn(
                "The saved model_config uses the legacy key 'betas_fixed'. "
                "It is loaded as 'betas_fixed_'. "
                "Save the model again to update the file.",
                DeprecationWarning,
                stacklevel=2,
            )
            model_config["betas_fixed_"] = model_config.pop("betas_fixed")
            idata.attrs[Attr.MODEL_CONFIG] = json.dumps(model_config)
            # The saved id hashes the legacy key, so compute it again.
            idata.attrs[Attr.ID] = cls(**cls.idata_to_init_kwargs(idata)).id
        return super().load_from_idata(idata, check=check)  # type: ignore[return-value]

    def parse_formula(
        self, df: pd.DataFrame, formula: str, depvar: str
    ) -> tuple[str, str, str]:
        """Parse the three-part structure of a formula specification.

        Splits the formula into target, alternative-specific covariates, and
        fixed covariates. Ensures that the target variable appears in the
        dependent variable column and that all specified covariates exist
        in the input dataframe.
        """
        target, covariates = formula.split("~")
        target = target.strip()

        if "|" in covariates:
            alt_covariates, fixed_covariates = covariates.split("|")
        else:
            alt_covariates, fixed_covariates = covariates, ""
        alt_covariates = alt_covariates.strip()
        fixed_covariates = fixed_covariates.strip()

        if target not in df[depvar].unique():
            raise ValueError(
                f"Target '{target}' not found in dependent variable '{depvar}'."
            )

        for f in fixed_covariates.split("+"):
            if f.strip() and f.strip() not in df.columns:
                raise ValueError(
                    f"Fixed covariate '{f.strip()}' not found in dataframe columns."
                )

        for a in alt_covariates.split("+"):
            if a.strip() and a.strip() not in df.columns:
                raise ValueError(
                    f"Alternative covariate '{a.strip()}' not found in dataframe columns."
                )

        return target, alt_covariates, fixed_covariates

    def prepare_X_matrix(
        self, df: pd.DataFrame, utility_formulas: list[str], depvar: str
    ) -> tuple[np.ndarray, np.ndarray | None, list[str], np.ndarray]:
        """Prepare the X matrix for the utility equations.

        The X matrix is a tensor with dimensions:
        (N observations) x (Alternatives) x (Covariates).
        Assumes that the utility formulas specify an equal number of covariates
        per alternative; these can be zero-valued if an alternative lacks a
        specific attribute.

        Utility formulas should express the relationship between the choice
        outcome (dependent variable) and the attributes of each alternative
        that incentivize that choice. The left-hand side (LHS) of each formula
        must correspond to a value of the dependent variable, while the
        right-hand side (RHS) should define an additive combination of the
        available covariates.

        We also allow the incorporation of fixed covariates that do not vary
        across alternatives. For these, an alternative-specific parameter is
        used to allow the contribution to utility to vary by alternative.
        """
        n_obs = len(df)
        n_alts = len(utility_formulas)
        n_covariates = len(utility_formulas[0].split("|")[0].split("+"))

        alts = []
        alt_covariates = []
        fixed_covariates = []
        for f in utility_formulas:
            target, alt_covar, fixed_covar = self.parse_formula(df, f, depvar)
            f = "0 + " + alt_covar
            alt_covariates.append(np.asarray(patsy.dmatrix(f, df)).T)
            alts.append(target)
            if fixed_covar:
                fixed_covariates.append(fixed_covar)

        if fixed_covariates:
            F = np.unique(fixed_covariates)[0]
            F = "0 + " + F
            F = np.asarray(patsy.dmatrix(F, df))
        else:
            F = None

        X = np.stack(alt_covariates, axis=1).T
        if X.shape != (n_obs, n_alts, n_covariates):
            raise ValueError(
                f"X has shape {X.shape}, but expected {(n_obs, n_alts, n_covariates)}."
            )
        return X, F, alts, np.unique(fixed_covariates)

    @staticmethod
    def _prepare_y_outcome(df, alternatives, depvar):
        """Encode the outcome category variable for use in the modelling.

        The order of the alterntives should map to the order of the
        utility formulas.
        """
        mode_mapping = dict(zip(alternatives, range(len(alternatives)), strict=False))
        y = df[depvar].map(mode_mapping).to_numpy()
        return y

    @staticmethod
    def _prepare_coords(
        df: pd.DataFrame,
        alternatives: list[str],
        covariates: list[str],
        f_covariates: np.ndarray,
    ) -> dict[str, Sequence[str] | Sequence[int]]:
        """Prepare coordinates for PyMC model."""
        if isinstance(f_covariates, np.ndarray) & (f_covariates.size > 0):
            f_cov = [s.strip() for s in f_covariates[0].split("+")]
        else:
            f_cov = []
        coords = {
            Dim.ALTS: alternatives,
            Dim.ALTS_PROBS: alternatives[:-1],
            Dim.ALT_COVARIATES: covariates,
            Dim.FIXED_COVARIATES: f_cov,
            Dim.OBS: range(len(df)),
        }
        return coords

    def _preprocess(
        self, choice_df: pd.DataFrame, utility_equations: list[str]
    ) -> MNLogitPreprocessedData:
        """Build the model inputs from choice data without storing them.

        Parameters
        ----------
        choice_df : pd.DataFrame
            The choice data to preprocess.
        utility_equations : list of str
            The utility equations to preprocess the data with.

        Returns
        -------
        MNLogitPreprocessedData
            The frozen preprocessing result.
        """
        X, F, alternatives, fixed_covar = self.prepare_X_matrix(
            choice_df, utility_equations, self.depvar
        )
        y = self._prepare_y_outcome(choice_df, alternatives, self.depvar)
        coords = self._prepare_coords(
            choice_df, alternatives, self.covariates, fixed_covar
        )
        return MNLogitPreprocessedData(
            X=X,
            F=F,
            y=y,
            alternatives=alternatives,
            fixed_covar=fixed_covar,
            coords=coords,
        )

    def _store_preprocessed(self, data: MNLogitPreprocessedData) -> None:
        """Store a preprocessing result under the model's public attributes."""
        self.X = data.X
        self.F: np.ndarray | None = data.F
        self.alternatives = data.alternatives
        self.fixed_covar = data.fixed_covar
        self.y = data.y
        self.coords: dict[str, Sequence[str] | Sequence[int]] = data.coords

    def preprocess_model_data(
        self, choice_df: pd.DataFrame, utility_equations: list[str]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Pre-process the model initiation inputs into a format that can be used by the PyMC model.

        The instance state is left untouched; only :meth:`build_model` stores
        the preprocessed arrays.

        Parameters
        ----------
        choice_df : pd.DataFrame
            The choice data to preprocess.
        utility_equations : list of str
            The utility equations to preprocess the data with.

        Returns
        -------
        X : np.ndarray
            Alternative-specific covariates, shape
            ``(n_obs, n_alts, n_covariates)``.
        F : np.ndarray or None
            Fixed covariates, or ``None`` when the utility equations have none.
        y : np.ndarray
            Encoded choices, shape ``(n_obs,)``.
        """
        data = self._preprocess(choice_df, utility_equations)
        return data.X, data.F, data.y

    def build_model(self, **kwargs) -> None:
        """
        Build the model from the stored choice data and utility equations.

        This is the abstract method from ModelBuilder.
        The choice data must have been provided to :meth:`fit`.

        Raises
        ------
        ValueError
            If no choice data has been provided.
        """
        data = self._preprocess(self._require_choice_df(), self.utility_equations)
        self._store_preprocessed(data)
        self.model = self.make_model(data.X, data.F, data.y)

    def make_intercepts(self) -> pt.TensorVariable:
        """Create alternative-specific intercepts with reference alternative set to zero.

        Returns
        -------
        alphas : TensorVariable
            Alternative-specific intercepts with last alternative = 0
        """
        alphas_ = self.model_config["alphas_"].create_variable(name="alphas_")
        alphas = pm.Deterministic(
            Var.ALPHAS, pt.set_subtensor(alphas_[-1], 0), dims=Dim.ALTS
        )
        return alphas

    def make_alt_coefs(self) -> pt.TensorVariable:
        """Create coefficients for alternative-specific covariates.

        Returns
        -------
        betas : TensorVariable
            Coefficients for alternative-specific covariates
        """
        betas = self.model_config["betas"].create_variable("betas")
        return betas

    def make_fixed_coefs(
        self, X_fixed: np.ndarray | None, n_obs: int | pt.TensorVariable, n_alts: int
    ) -> pt.TensorVariable:
        """Create alternative-varying coefficients for fixed (non-varying) covariates.

        Parameters
        ----------
        X_fixed : np.ndarray or None
            Fixed covariates matrix of shape (n_obs, n_fixed_covariates)
        n_obs : int or TensorVariable
            Number of observations, as a Python int or a graph value that tracks
            a mutable data container.
        n_alts : int
            Number of alternatives

        Returns
        -------
        F : TensorVariable
            Contribution to utility from fixed covariates, shape (n_obs, n_alts)
        """
        if X_fixed is None or len(X_fixed) == 0:
            F = pt.zeros((n_obs, n_alts))
        else:
            X_fixed_data = pm.Data(Var.F, X_fixed)
            betas_fixed_ = self.model_config["betas_fixed_"].create_variable(
                name="betas_fixed_"
            )
            betas_fixed = pm.Deterministic(
                Var.BETAS_FIXED,
                pt.set_subtensor(betas_fixed_[-1, :], 0),
                dims=(Dim.ALTS, Dim.FIXED_COVARIATES),
            )
            F = pm.Deterministic(
                "F_interaction", pm.math.dot(X_fixed_data, betas_fixed.T)
            )
        return F

    def make_utility(
        self,
        X_data: pt.TensorVariable,
        alphas: pt.TensorVariable,
        betas: pt.TensorVariable,
        F: pt.TensorVariable,
    ) -> pt.TensorVariable:
        """Compute systematic utility for each alternative.

        Parameters
        ----------
        X_data : TensorVariable
            Alternative-specific covariates, shape (n_obs, n_alts, n_covariates)
        alphas : TensorVariable
            Alternative-specific intercepts
        betas : TensorVariable
            Coefficients for alternative-specific covariates
        F : TensorVariable
            Contribution from fixed covariates

        Returns
        -------
        U : TensorVariable
            Systematic utility, shape (n_obs, n_alts)
        """
        U = pm.math.dot(X_data, betas)  # (n_obs, n_alts)
        U = pm.Deterministic(Var.U, F + U + alphas, dims=(Dim.OBS, Dim.ALTS))
        return U

    def make_choice_prob(self, U: pt.TensorVariable) -> pt.TensorVariable:
        """Compute choice probabilities via softmax transformation.

        Parameters
        ----------
        U : TensorVariable
            Systematic utility, shape (n_obs, n_alts)

        Returns
        -------
        p : TensorVariable
            Choice probabilities, shape (n_obs, n_alts)
        """
        p = pm.Deterministic(
            Var.P, pm.math.softmax(U, axis=1), dims=(Dim.OBS, Dim.ALTS)
        )
        return p

    def make_model(
        self,
        X: np.ndarray,
        F: np.ndarray | None,
        y: np.ndarray,
        *,
        coords: dict[str, Sequence[str] | Sequence[int]] | None = None,
    ) -> pm.Model:
        """Build Model.

        Parameters
        ----------
        X : np.ndarray
            Alternative-specific covariates, shape (n_obs, n_alts, n_covariates)
        F : np.ndarray or None
            Fixed covariates, shape (n_obs, n_fixed_covariates)
        y : np.ndarray
            Observed choices, shape (n_obs,)
        coords : dict, optional
            Coordinates for the PyMC model. Defaults to the stored coordinates.

        Returns
        -------
        model : pm.Model
            PyMC model
        """
        n_alts = X.shape[1]
        if coords is None:
            coords = self.coords

        with pm.Model(coords=coords) as model:
            # Create parameters
            alphas = self.make_intercepts()
            betas = self.make_alt_coefs()

            # Instantiate data
            X_data = pm.Data(Var.X, X, dims=(Dim.OBS, Dim.ALTS, Dim.ALT_COVARIATES))
            observed = pm.Data(Var.Y, y, dims=Dim.OBS)

            # Handle fixed covariates. The row count is taken from the data
            # container so a swapped data set with a different number of rows
            # keeps a compatible shape.
            F_contrib = self.make_fixed_coefs(F, X_data.shape[0], n_alts)

            # Compute utility and probabilities
            U = self.make_utility(X_data, alphas, betas, F_contrib)
            p = self.make_choice_prob(U)

            # Likelihood
            _ = pm.Categorical(Var.LIKELIHOOD, p=p, observed=observed, dims=Dim.OBS)

        return model

    def create_idata_attrs(self) -> dict[str, str]:
        """Create attributes for DataTree."""
        attrs = super().create_idata_attrs()
        attrs[Attr.COVARIATES] = json.dumps(self.covariates)
        attrs[Attr.DEPVAR] = json.dumps(self.depvar)
        # The choice data is persisted in the fit_data group rather than duplicated here.
        # The base class still requires one attr per __init__ argument, so keep the key.
        attrs["choice_df"] = json.dumps(None)
        attrs[Attr.UTILITY_EQUATIONS] = json.dumps(self.utility_equations)
        return attrs

    def sample_prior_predictive(  # type: ignore[override]
        self,
        choice_df: pd.DataFrame | None = None,
        utility_equations: list[str] | None = None,
        samples: int = 500,
        extend_idata: bool = True,
        **kwargs,
    ) -> xr.DataTree:
        """
        Sample from prior predictive distribution.

        Parameters
        ----------
        choice_df : pd.DataFrame, optional
            New choice data. If None, uses the choice data already set on the model.
        utility_equations : list[str], optional
            New utility equations. If None, uses the equations already set on the model.
        samples : int, optional
            Number of prior samples
        extend_idata : bool, optional
            Whether to add to self.idata
        **kwargs
            Additional arguments for pm.sample_prior_predictive

        Returns
        -------
        xr.DataTree
            Prior predictive samples

        Raises
        ------
        ValueError
            If no choice data has been provided, or if the model was already
            built and the passed choice data or utility equations differ from
            the ones it was built with.
        """
        self._set_choice_inputs(choice_df, utility_equations)

        if not hasattr(self, "model"):
            self.build_model()

        with self.model:
            prior_pred = pm.sample_prior_predictive(draws=samples, **kwargs)
            prior_pred["prior"].attrs["pymc_marketing_version"] = __version__
            prior_pred["prior_predictive"].attrs["pymc_marketing_version"] = __version__
            self.set_idata_attrs(prior_pred)

        if extend_idata:
            if self.idata is not None:
                self.idata.update(prior_pred)
            else:
                self.idata = prior_pred

        return prior_pred

    def fit(  # type: ignore[override]
        self,
        choice_df: pd.DataFrame | None = None,
        utility_equations: list[str] | None = None,
        *,
        method: SamplingMethod = "mcmc",
        progressbar: bool | None = None,
        random_seed: RandomState | None = None,
        sample_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> xr.DataTree:
        """
        Fit the discrete choice model.

        Parameters
        ----------
        choice_df : pd.DataFrame, optional
            New choice data. If None, uses the choice data already set on the model.
        utility_equations : list[str], optional
            New utility equations. If None, uses the equations already set on the model.
        method : str
            Method used to fit the model. One of ``"mcmc"``, ``"map"``, ``"demz"``,
            ``"advi"`` or ``"fullrank_advi"``.
        progressbar : bool, optional
            Show progress bar during sampling
        random_seed : RandomState, optional
            Random seed for reproducibility
        sample_kwargs : dict, optional
            Only used by the variational methods; forwarded to ``Approximation.sample``.
        **kwargs
            Additional arguments passed to the underlying PyMC routine

        Returns
        -------
        xr.DataTree
            Fitted model with posterior samples

        Raises
        ------
        ValueError
            If no choice data has been provided, or if the model was already
            built with different choice data or utility equations.
        """
        self._set_choice_inputs(choice_df, utility_equations)

        return super().fit(
            method=method,
            progressbar=progressbar,
            random_seed=random_seed,
            sample_kwargs=sample_kwargs,
            **kwargs,
        )

    def sample_posterior_predictive(  # type: ignore[override]
        self,
        choice_df: pd.DataFrame | None = None,
        extend_idata: bool = True,
        **kwargs,
    ) -> xr.DataTree:
        """
        Sample from posterior predictive distribution.

        Parameters
        ----------
        choice_df : pd.DataFrame, optional
            New choice data for prediction. If None, uses training data.
        extend_idata : bool, optional
            Whether to add to self.idata
        **kwargs
            Additional arguments for pm.sample_posterior_predictive

        Returns
        -------
        xr.DataTree
            Posterior predictive samples

        Raises
        ------
        ValueError
            If no choice data has been provided.
        """
        self._require_choice_df()

        if self.idata is None:
            raise RuntimeError("self.idata must be initialized before extending")

        with self._prediction_model_data(choice_df):
            with self.model:
                post_pred = pm.sample_posterior_predictive(
                    self.idata, var_names=[Var.LIKELIHOOD, Var.P], **kwargs
                )

        if extend_idata:
            self.idata.update(post_pred)

        return post_pred

    def sample(
        self,
        sample_prior_predictive_kwargs: dict | None = None,
        fit_kwargs: dict | None = None,
        sample_posterior_predictive_kwargs: dict | None = None,
    ) -> Self:
        """Sample all the things.

        Run all of the sample methods in the sequence:

        - :meth:`sample_prior_predictive`
        - :meth:`fit`
        - :meth:`sample_posterior_predictive`

        Parameters
        ----------
        sample_prior_predictive_kwargs : dict, optional
            The keyword arguments for the sample_prior_predictive method.
        fit_kwargs : dict, optional
            The keyword arguments for the fit method.
        sample_posterior_predictive_kwargs : dict, optional
            The keyword arguments for the sample_posterior_predictive method.

        Returns
        -------
        Self
            The model instance.

        """
        sample_prior_predictive_kwargs = sample_prior_predictive_kwargs or {}
        fit_kwargs = fit_kwargs or {}
        sample_posterior_predictive_kwargs = sample_posterior_predictive_kwargs or {}

        if (
            self.choice_df is None
            and sample_prior_predictive_kwargs.get("choice_df") is None
        ):
            raise ValueError(
                "Choice data is required to build the model. Pass it to "
                "`fit(choice_df)` first, or to `sample_prior_predictive_kwargs` "
                "when calling `sample`."
            )

        self.sample_prior_predictive(
            extend_idata=True, **sample_prior_predictive_kwargs
        )
        self.fit(**fit_kwargs)
        self.sample_posterior_predictive(
            extend_idata=True, **sample_posterior_predictive_kwargs
        )
        return self

    def apply_intervention(
        self, new_choice_df, new_utility_equations=None
    ) -> xr.DataTree:
        """Apply one of two types of intervention.

        The first type of intervention assumes we have a fitted model.
        It samples from the posterior predictive distribution after adjusting one or more observable attributes.
        The adjusted attributes are passed in through the new_choice_df.
        The second type of intervention removes a product entirely from the market place.
        It models the market share which accrues to each product in the adjusted market.

        Raises
        ------
        ValueError
            If no choice data has been provided.
        """
        self._require_choice_df()

        if not hasattr(self, "model"):
            self.sample()
        if new_utility_equations is None:
            with self._prediction_model_data(new_choice_df):
                with self.model:
                    # use the updated values and predict outcomes and probabilities:
                    idata_new_policy = pm.sample_posterior_predictive(
                        self.idata,
                        var_names=[Var.P, Var.LIKELIHOOD],
                        return_inferencedata=True,
                        extend_inferencedata=False,
                        random_seed=100,
                    )

            self.intervention_idata = idata_new_policy
        else:
            data = self._preprocess(new_choice_df, new_utility_equations)
            new_model = self.make_model(data.X, data.F, data.y, coords=data.coords)
            with new_model:
                idata_new_policy = pm.sample_prior_predictive()
                idata_new_policy.update(
                    pm.sample(
                        target_accept=0.99,
                        tune=2000,
                        idata_kwargs={"log_likelihood": True},
                        random_seed=101,
                    ),
                )
                idata_new_policy.update(
                    pm.sample_posterior_predictive(
                        idata_new_policy, var_names=[Var.P, Var.LIKELIHOOD]
                    ),
                )

            self.intervention_idata = idata_new_policy

        return idata_new_policy

    @staticmethod
    def calculate_share_change(idata, new_idata) -> pd.DataFrame:
        """Calculate difference in market share due to market intervention."""
        mean_dims = ("chain", "draw", Dim.OBS)
        expected = idata["posterior_predictive"].mean(dim=mean_dims)[Var.P]
        expected_new = new_idata["posterior_predictive"].mean(dim=mean_dims)[Var.P]
        shares_df = pd.DataFrame(
            {"product": expected[Dim.ALTS], "policy_share": expected}
        )
        shares_df_new = pd.DataFrame(
            {"product": expected_new[Dim.ALTS], "new_policy_share": expected_new}
        )
        shares_df = shares_df.merge(
            shares_df_new, left_on="product", right_on="product", how="left"
        )
        shares_df.fillna(0, inplace=True)
        shares_df["relative_change"] = (
            shares_df["new_policy_share"] - shares_df["policy_share"]
        ) / shares_df["policy_share"]
        shares_df.set_index("product", inplace=True)
        return shares_df

    @staticmethod
    def plot_change(
        change_df, title="Change due to Intervention", figsize=(8, 4)
    ) -> plt.Figure:
        """Plot change induced by a market intervention."""
        fig, ax = plt.subplots(figsize=figsize)
        ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
        ax.axvline(x=1, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(-0.2, 1.2)

        upperbound = change_df[["policy_share", "new_policy_share"]].max().max() + 0.05
        ax.text(
            -0.05, upperbound, "BEFORE", fontsize=12, color="black", fontweight="bold"
        )
        ax.text(
            0.95, upperbound, "AFTER", fontsize=12, color="black", fontweight="bold"
        )

        for mode in change_df.index:
            # Color depending on the evolution
            value_before = change_df[change_df.index == mode]["policy_share"].item()
            value_after = change_df[change_df.index == mode]["new_policy_share"].item()

            # Red if the value has decreased, green otherwise
            if value_before > value_after:
                color = "red"
            else:
                color = "green"

            # Add the line to the plot
            ax.plot(
                [0, 1],
                change_df.loc[mode][["policy_share", "new_policy_share"]],
                marker="o",
                label=mode,
                color=color,
            )

        for mode in change_df.index:
            for metric in ["policy_share", "new_policy_share"]:
                y_position = np.round(change_df.loc[mode][metric], 2)
                if metric == "policy_share":
                    x_position = 0 - 0.12
                else:
                    x_position = 1 + 0.02
                ax.text(
                    x_position,
                    y_position,
                    f"{mode}, {y_position}",
                    fontsize=8,  # Text size
                    color="black",  # Text color
                )
        ax.set_xticks([])
        ax.set_ylabel("Share of Market %")
        ax.set_xlabel("Before/After")
        ax.set_title(title)
        return fig
