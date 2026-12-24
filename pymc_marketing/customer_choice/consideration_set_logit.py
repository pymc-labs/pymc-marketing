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
"""Consideration Set Mixed Logit with optional random consideration intercepts."""

import json
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar, TypedDict

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.tensor.variable import TensorVariable

from pymc_marketing.customer_choice.mixed_logit import MixedLogit
from pymc_marketing.names.customer_choice import Dim, Group, Var


class _ConsiderationInstrumentsRequired(TypedDict):
    Z_tilde: np.ndarray


class ConsiderationInstruments(_ConsiderationInstrumentsRequired, total=False):
    """Typed dict for consideration instrument inputs.

    Attributes
    ----------
    Z_tilde : np.ndarray
        Mean-centred instruments, shape (N, J) or (N, J, K_z). Required.
    z_instrument_names : list[str]
        Names for the K_z instrument dimensions. Length must equal K_z.
        Optional; defaults to ``["z_0", "z_1", ...]``.
    """

    z_instrument_names: list[str]


class ConsiderationSetMixedLogit(MixedLogit):
    """
    Consideration Set Mixed Logit with optional random consideration intercepts.

    Extends :class:`MixedLogit` with a two-stage structure that separates
    *who gets considered* from *who is preferred conditional on consideration*:

    Stage 1 (Consideration):
        pi_nj = sigmoid([gamma_0j +] sum_k gamma_zjk * z_tilde_njk  [+ eta_n])

    Stage 2 (Choice):
        P(j | n) = softmax(log(pi_nj) + V_nj)

    where V_nj is the standard mixed logit utility from the parent class.

    The consideration instruments Z must satisfy an exclusion restriction:
    they must be structurally separate from the utility covariates X. This
    is the discrete choice analogue of K != V in transformer attention.

    Parameters
    ----------
    choice_df : pd.DataFrame
        Wide DataFrame where each row is a choice scenario.
    utility_equations : list of str
        Utility formulas in Wilkinson notation (see MixedLogit).
    depvar : str
        Name of the dependent variable column.
    covariates : list of str
        Base covariate names (e.g., ['price', 'time']).
    consideration_instruments : ConsiderationInstruments
        TypedDict that must contain ``'Z_tilde'``: np.ndarray of shape
        (N, J) for a single instrument per alternative, or (N, J, K_z)
        for multiple instruments per alternative. Mean-centring is the
        caller's responsibility. At ``z_tilde = 0``, ``pi = sigmoid(0) = 0.5``.
        Optionally contains ``'z_instrument_names'``: list of str of
        length K_z for labelling the instrument dimensions.
        The training instruments are saved under a ``_consideration`` child node
        of ``fit_data`` and restored automatically by :meth:`load`.
    consideration_intercept : bool, optional
        If True, adds alternative-specific intercepts gamma_0j to the
        consideration stage, as the variable and ``model_config`` key
        ``gamma_consider_0``. Default False. When True, gamma_0j and
        alpha_j (utility intercept) are not jointly identifiable
        without further constraints; use informative priors or fix
        one set of intercepts.
    random_consideration : bool, optional
        If True, adds a random intercept eta_n to the consideration
        stage, capturing unobserved individual-level variation in
        "visibility" across all alternatives. Default False.
    model_config : dict, optional
        Model configuration with Prior specifications.
    sampler_config : dict, optional
        Sampler configuration for pm.sample().
    group_id : str, optional
        Column name for group identifier (panel data).
    instrumental_vars : dict, optional
        Instrumental variables for price endogeneity (inherited).
    non_centered : bool, optional
        Non-centered parameterization for random coefficients.

    Notes
    -----
    Identification design:

    - By default (consideration_intercept=False), there is no
      consideration intercept: gamma_0j is aliased with alpha_j.
      The utility intercept alpha_j absorbs both baseline preference
      and baseline consideration for each alternative.

    - When consideration_intercept=True, gamma_0j is estimated
      separately. This requires care: gamma_0j and alpha_j compete
      to explain baseline alternative-specific effects. Use
      informative priors or constrain one set to zero.

    - Z_tilde is mean-centred: at average screening (z_tilde = 0),
      pi = sigmoid(0) = 0.5. Only the deviation from population-mean
      screening drives consideration. This is the exclusion restriction.

    - When random_consideration=True, the random intercept eta_n has
      zero mean (not identifiable separately from alpha_j). Only
      sigma_consider is identified, capturing between-individual
      dispersion in consideration probability.
    """

    _model_type = "Consideration Set Mixed Logit"
    version = "0.1.0"

    _fit_data_nodes: ClassVar[frozenset[str]] = frozenset({Group.CONSIDERATION})
    _multi_instrument: bool
    _z_instrument_names: list[str] | None

    def __init__(
        self,
        choice_df: pd.DataFrame,
        utility_equations: list[str],
        depvar: str,
        covariates: list[str],
        consideration_instruments: ConsiderationInstruments,
        consideration_intercept: bool = False,
        random_consideration: bool = False,
        model_config: dict | None = None,
        sampler_config: dict | None = None,
        group_id: str | None = None,
        instrumental_vars: dict | None = None,
        non_centered: bool = True,
    ):
        self.consideration_intercept = consideration_intercept
        self.random_consideration = random_consideration

        # Backward compatibility: the consideration intercept key was "gamma_0",
        # which is also the name of MixedLogit's price intercept.
        if model_config is not None and "gamma_0" in model_config:
            warnings.warn(
                "The model_config key 'gamma_0' for the consideration intercept "
                "is deprecated. Use 'gamma_consider_0' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            model_config = dict(model_config)
            legacy_prior = model_config.pop("gamma_0")
            model_config.setdefault("gamma_consider_0", legacy_prior)

        # Validate Z_tilde
        if Var.Z_TILDE not in consideration_instruments:
            raise ValueError(
                "consideration_instruments must contain 'Z_tilde' key "
                "with a mean-centred (N, J) or (N, J, K_z) array."
            )

        consideration_instruments = self._validate_consideration_instruments(
            consideration_instruments,
            expected_n_rows=len(choice_df),
            expected_n_alts=len(utility_equations),
        )
        # Own copy, so later edits to the caller's array can't change the saved Z_tilde.
        consideration_instruments[Var.Z_TILDE] = np.array(
            consideration_instruments[Var.Z_TILDE], copy=True
        )
        self._store_consideration_instruments(consideration_instruments)

        super().__init__(
            choice_df=choice_df,
            utility_equations=utility_equations,
            depvar=depvar,
            covariates=covariates,
            model_config=model_config,
            sampler_config=sampler_config,
            group_id=group_id,
            instrumental_vars=instrumental_vars,
            non_centered=non_centered,
        )

    @property
    def default_model_config(self) -> dict:
        """Default model configuration including consideration stage priors."""
        config = super().default_model_config

        # Consideration instrument slopes
        if self._multi_instrument:
            # gamma_z: (alts, z_instruments) — each mode has its own
            # sensitivity to each instrument
            config["gamma_z"] = Prior(
                "Normal", mu=0, sigma=2, dims=(Dim.ALTS, Dim.Z_INSTRUMENTS)
            )
        else:
            # gamma_z: (alts,) — one slope per alternative
            config["gamma_z"] = Prior("Normal", mu=0, sigma=2, dims=Dim.ALTS)

        # Optional consideration intercepts (one per alternative)
        if self.consideration_intercept:
            config["gamma_consider_0"] = Prior("Normal", mu=0, sigma=2, dims=Dim.ALTS)

        # Random consideration intercept priors
        if self.random_consideration:
            config["sigma_consider_eta"] = Prior("HalfNormal", sigma=2)
            config["z_consider_eta"] = Prior(
                "Normal", mu=0, sigma=1, dims=Dim.INDIVIDUALS
            )

        return config

    @property
    def _serializable_model_config(self) -> dict[str, int | float | dict]:
        result = super()._serializable_model_config
        result["gamma_z"] = self.model_config["gamma_z"].to_dict()
        if self.consideration_intercept:
            result["gamma_consider_0"] = self.model_config["gamma_consider_0"].to_dict()
        if self.random_consideration:
            result["sigma_consider_eta"] = self.model_config[
                "sigma_consider_eta"
            ].to_dict()
            result["z_consider_eta"] = self.model_config["z_consider_eta"].to_dict()
        return result

    def make_consideration_probs(
        self,
        Z_data: TensorVariable,
        n_obs: int,
        n_alts: int,
        grp_idx: np.ndarray | TensorVariable | None = None,
    ) -> tuple[TensorVariable, TensorVariable]:
        """Compute consideration probabilities via independent sigmoid per alternative.

        Parameters
        ----------
        Z_data : TensorVariable
            Mean-centred consideration instruments, shape (n_obs, n_alts) for
            single instrument or (n_obs, n_alts, n_z_instruments) for multiple.
        n_obs : int
            Number of observations.
        n_alts : int
            Number of alternatives.
        grp_idx : array-like or None
            Group index mapping observations to individuals (panel data).

        Returns
        -------
        pi : TensorVariable
            Consideration probabilities, shape (n_obs, n_alts).
        log_pi : TensorVariable
            Log-consideration probabilities via the numerically stable
            identity log(sigmoid(x)) = x − softplus(x), shape (n_obs, n_alts).
        """
        gamma_z = self.model_config["gamma_z"].create_variable("gamma_z")

        # Core consideration log-odds
        if self._multi_instrument:
            # gamma_z: (J, K_z), Z_data: (N, J, K_z)
            # log_odds: (N, J) = sum_k gamma_z[j,k] * Z[n,j,k]
            log_odds = pt.sum(gamma_z[None, :, :] * Z_data, axis=2)
        else:
            # gamma_z: (J,), Z_data: (N, J)
            log_odds = gamma_z[None, :] * Z_data  # (N, J)

        # Optional: alternative-specific consideration intercepts
        if self.consideration_intercept:
            gamma_consider_0 = self.model_config["gamma_consider_0"].create_variable(
                "gamma_consider_0"
            )
            log_odds = gamma_consider_0[None, :] + log_odds  # (N, J)

        # Optional: random consideration intercept per individual
        if self.random_consideration:
            sigma_eta = self.model_config["sigma_consider_eta"].create_variable(
                "sigma_consider_eta"
            )

            if self.non_centered:
                z_eta = self.model_config["z_consider_eta"].create_variable(
                    "z_consider_eta"
                )
                eta_individual = pm.Deterministic(
                    "eta_consider", z_eta * sigma_eta, dims=Dim.INDIVIDUALS
                )
            else:
                eta_individual = pm.Normal(
                    "eta_consider",
                    mu=0,
                    sigma=sigma_eta,
                    dims=Dim.INDIVIDUALS,
                )

            # Map individuals to observations
            if grp_idx is not None:
                eta = eta_individual[grp_idx]  # (n_obs,)
            else:
                eta = eta_individual  # (n_obs,) — one individual per obs

            log_odds = log_odds + eta[:, None]  # (N, J)

        pi = pm.Deterministic("pi", pm.math.sigmoid(log_odds), dims=(Dim.OBS, Dim.ALTS))
        # Use log-sigmoid identity: log(sigmoid(x)) = x - softplus(x)
        # This is numerically superior to log(sigmoid(x) + eps)
        log_pi = log_odds - pt.softplus(log_odds)

        return pi, log_pi

    def make_model(
        self,
        X: np.ndarray,
        F: np.ndarray | None,
        y: np.ndarray,
        observed: bool = True,
    ) -> pm.Model:
        """Build consideration set mixed logit model.

        Reuses all utility machinery from the parent ``MixedLogit``, then
        adds the consideration stage and computes
        log-consideration-adjusted choice probabilities via the bridge
        formula: ``P(j|n) = softmax(log(pi_nj) + V_nj)``.

        Parameters are identical to :meth:`MixedLogit.make_model`.
        """
        Z_tilde = self.consideration_instruments[Var.Z_TILDE]

        # Ensure z_instruments coord is present for multi-instrument models
        if self._multi_instrument and self._z_instrument_names is not None:
            self.coords[Dim.Z_INSTRUMENTS] = self._z_instrument_names

        with pm.Model(coords=self.coords) as model:
            # --- Data ---
            X_data = pm.Data(Var.X, X, dims=(Dim.OBS, Dim.ALTS, Dim.COVARIATES))
            if self._multi_instrument:
                Z_data = pm.Data(
                    "Z", Z_tilde, dims=(Dim.OBS, Dim.ALTS, Dim.Z_INSTRUMENTS)
                )
            else:
                Z_data = pm.Data("Z", Z_tilde, dims=(Dim.OBS, Dim.ALTS))
            observed_data = pm.Data(Var.Y, y, dims=Dim.OBS)

            if self.grp_idx is not None:
                grp_idx_data = pm.Data(Var.GRP_IDX, self.grp_idx, dims=Dim.OBS)
            else:
                grp_idx_data = self.grp_idx

            n_obs, n_alts = X_data.shape[0], X_data.shape[1]

            # --- Utility stage (reuse all parent methods) ---
            alphas = self.make_intercepts()
            betas_non_random = self.make_non_random_coefs()
            betas_random, _ = self.make_random_coefs(
                n_obs, grp_idx_data, self.non_centered
            )
            B_full = self.make_beta_matrix(betas_non_random, betas_random, n_obs)
            W_contrib = self.make_fixed_coefs(F, n_obs, n_alts)
            price_error_contrib = self.make_control_function(n_obs, n_alts)
            U = self.make_utility(
                X_data, B_full, alphas, W_contrib, price_error_contrib
            )

            # --- Consideration stage ---
            _pi, log_pi = self.make_consideration_probs(
                Z_data, n_obs, n_alts, grp_idx_data
            )

            # --- Bridge: log-consideration-adjusted choice probability ---
            U_avail = U + log_pi
            U_c = U_avail - U_avail.max(axis=1, keepdims=True)
            p = pm.Deterministic(
                Var.P, pm.math.softmax(U_c, axis=1), dims=(Dim.OBS, Dim.ALTS)
            )

            # --- Likelihood ---
            if observed:
                _ = pm.Categorical(
                    Var.LIKELIHOOD, p=p, observed=observed_data, dims=Dim.OBS
                )
            else:
                _ = pm.Categorical(Var.LIKELIHOOD, p=p, dims=Dim.OBS)

        return model

    def _validate_consideration_instruments(
        self,
        consideration_instruments: ConsiderationInstruments,
        expected_n_rows: int | None = None,
        expected_n_alts: int | None = None,
    ) -> ConsiderationInstruments:
        """Validate consideration instruments and return them with normalised names.

        Parameters
        ----------
        consideration_instruments : ConsiderationInstruments
            Must contain 'Z_tilde' key. May contain 'z_instrument_names'.
        expected_n_rows : int, optional
            If provided, ``Z_tilde.shape[0]`` must equal this value.
        expected_n_alts : int, optional
            If provided, ``Z_tilde.shape[1]`` must equal this value.

        Returns
        -------
        ConsiderationInstruments
            A new dict with the instrument names normalised. ``Z_tilde`` is not
            copied.

        Raises
        ------
        ValueError
            If Z_tilde is not numeric, not 2-D or 3-D, has a mismatched row or
            alternative count, z_instrument_names length mismatches K_z, or the
            new dimensionality is incompatible with an already-built model.
        """
        Z = consideration_instruments[Var.Z_TILDE]

        if not np.issubdtype(Z.dtype, np.number):
            raise ValueError(f"Z_tilde must be numeric, got dtype {Z.dtype}.")

        if Z.ndim not in (2, 3):
            raise ValueError(
                f"Z_tilde must be 2-D (N, J) or 3-D (N, J, K_z), got {Z.ndim}-D."
            )

        if expected_n_rows is not None and Z.shape[0] != expected_n_rows:
            raise ValueError(
                f"Z_tilde has {Z.shape[0]} rows but choice_df has {expected_n_rows}."
            )

        if expected_n_alts is not None and Z.shape[1] != expected_n_alts:
            raise ValueError(
                f"Z_tilde has {Z.shape[1]} alternatives along axis 1 but the "
                f"model has {expected_n_alts} alternatives."
            )

        new_multi = Z.ndim == 3
        normalized: ConsiderationInstruments = {**consideration_instruments}
        if new_multi:
            k_z = Z.shape[2]
            names = consideration_instruments.get("z_instrument_names")
            if names is not None and len(names) != k_z:
                raise ValueError(
                    f"z_instrument_names has {len(names)} entries but Z_tilde has "
                    f"{k_z} instrument(s) along axis 2."
                )
            normalized["z_instrument_names"] = list(
                names if names is not None else [f"z_{k}" for k in range(k_z)]
            )
        else:
            normalized.pop("z_instrument_names", None)

        if hasattr(self, "model") and self._multi_instrument != new_multi:
            old_dim = "3-D" if self._multi_instrument else "2-D"
            new_dim = "3-D" if new_multi else "2-D"
            raise ValueError(
                f"Cannot switch Z_tilde dimensionality after model has been built "
                f"(built with {old_dim}, new array is {new_dim}). "
                "Rebuild the model with the new dimensionality."
            )

        return normalized

    def _store_consideration_instruments(
        self, consideration_instruments: ConsiderationInstruments
    ) -> None:
        """Store validated instruments and refresh the derived instrument state."""
        Z = consideration_instruments[Var.Z_TILDE]
        self._multi_instrument = Z.ndim == 3
        if self._multi_instrument:
            self._z_instrument_names = list(
                consideration_instruments["z_instrument_names"]
            )
        else:
            self._z_instrument_names = None
        self.consideration_instruments = consideration_instruments

    @contextmanager
    def _prediction_model_data(
        self,
        choice_df: pd.DataFrame | None,
        consideration_instruments: ConsiderationInstruments | None = None,
    ) -> Iterator[None]:
        """Point the model at prediction data, including a new Z, and restore on exit."""
        prediction_Z = (
            None
            if consideration_instruments is None
            else consideration_instruments[Var.Z_TILDE]
        )
        try:
            with super()._prediction_model_data(choice_df):
                if prediction_Z is not None:
                    with self.model:
                        pm.set_data({"Z": prediction_Z})
                yield
        finally:
            if prediction_Z is not None:
                with self.model:
                    pm.set_data({"Z": self.consideration_instruments[Var.Z_TILDE]})

    def sample_posterior_predictive(  # type: ignore[override]  # consideration_instruments param extends parent signature
        self,
        choice_df: pd.DataFrame | None = None,
        consideration_instruments: ConsiderationInstruments | None = None,
        extend_idata: bool = True,
        **kwargs,
    ) -> xr.DataTree:
        """Sample from posterior predictive, updating consideration instruments if needed.

        Parameters
        ----------
        choice_df : pd.DataFrame, optional
            New choice data for prediction. If None, uses training data.
            When provided, ``consideration_instruments`` must also be
            supplied with a Z_tilde whose first dimension matches the
            new DataFrame.
        consideration_instruments : ConsiderationInstruments, optional
            New consideration instruments. If None, uses training instruments.
        extend_idata : bool, optional
            Whether to add to self.idata.
        **kwargs
            Additional arguments for pm.sample_posterior_predictive.

        Returns
        -------
        xr.DataTree
            Posterior predictive samples.
        """
        if consideration_instruments is not None:
            expected_rows = (
                len(choice_df)
                if choice_df is not None
                else len(self._require_choice_df())
            )
            consideration_instruments = self._validate_consideration_instruments(
                consideration_instruments,
                expected_n_rows=expected_rows,
                expected_n_alts=len(self.utility_equations),
            )

        if self.idata is None:
            raise RuntimeError("self.idata must be initialized before extending")

        with self._prediction_model_data(choice_df, consideration_instruments):
            with self.model:
                post_pred = pm.sample_posterior_predictive(
                    self.idata, var_names=[Var.LIKELIHOOD, Var.P], **kwargs
                )

        if extend_idata:
            self.idata.update(post_pred)

        return post_pred

    def apply_intervention(  # type: ignore[override]  # new_consideration_instruments param extends parent signature
        self,
        new_choice_df: pd.DataFrame,
        new_utility_equations: list[str] | None = None,
        new_consideration_instruments: ConsiderationInstruments | None = None,
        fit_kwargs: dict | None = None,
        random_seed: int | None = None,
    ) -> xr.DataTree:
        """Apply intervention, optionally updating consideration instruments.

        Parameters
        ----------
        new_choice_df : pd.DataFrame
            New dataset reflecting changes.
        new_utility_equations : list[str] or None
            Updated utility specifications (triggers refit if provided).
        new_consideration_instruments : ConsiderationInstruments or None
            Updated consideration instruments. If None, reuses current.
            When ``new_choice_df`` has a different number of rows from
            the training data, this must be provided with matching shape.
        fit_kwargs : dict or None
            Keyword arguments for sampling if refitting.
        random_seed : int, optional
            Random seed for posterior-predictive sampling in the no-refit
            branch. When ``new_utility_equations`` is provided (refit
            branch), the seed passed in ``fit_kwargs`` governs sampling.

        Returns
        -------
        xr.DataTree
            Posterior or predictive distribution under intervention.
        """
        if not hasattr(self, "model") or self.idata is None:
            raise RuntimeError(
                "apply_intervention requires a fitted model. "
                "Call .fit() before applying an intervention."
            )

        if new_consideration_instruments is not None:
            new_consideration_instruments = self._validate_consideration_instruments(
                new_consideration_instruments,
                expected_n_rows=len(new_choice_df),
                expected_n_alts=len(self.utility_equations),
            )

        if fit_kwargs is None:
            fit_kwargs = {
                "target_accept": 0.97,
                "tune": 2000,
                "idata_kwargs": {"log_likelihood": True},
            }

        if new_utility_equations is None:
            with self._prediction_model_data(
                new_choice_df, new_consideration_instruments
            ):
                with self.model:
                    idata_new_policy = pm.sample_posterior_predictive(
                        self.idata,
                        var_names=[Var.P, Var.LIKELIHOOD],
                        return_inferencedata=True,
                        extend_inferencedata=False,
                        random_seed=random_seed,
                    )

            self.intervention_idata = idata_new_policy
        else:
            training_instruments = self.consideration_instruments
            try:
                if new_consideration_instruments is not None:
                    self._store_consideration_instruments(new_consideration_instruments)
                new_X, new_F, new_y = self.preprocess_model_data(
                    new_choice_df, new_utility_equations
                )
                new_model = self.make_model(new_X, new_F, new_y)

                with new_model:
                    idata_new_policy = pm.sample_prior_predictive()
                    idata_new_policy.update(pm.sample(**fit_kwargs))
                    idata_new_policy.update(
                        pm.sample_posterior_predictive(
                            idata_new_policy, var_names=[Var.P, Var.LIKELIHOOD]
                        ),
                    )
            finally:
                self._training_arrays()
                if new_consideration_instruments is not None:
                    self._store_consideration_instruments(training_instruments)

            self.intervention_idata = idata_new_policy

        return idata_new_policy

    @classmethod
    def attrs_to_init_kwargs(cls, attrs: Mapping[str, Any]) -> dict[str, Any]:
        """Restore consideration-stage settings from serialized attributes."""
        init_kwargs = super().attrs_to_init_kwargs(attrs)
        init_kwargs["consideration_intercept"] = json.loads(
            attrs["consideration_intercept"]
        )
        init_kwargs["random_consideration"] = json.loads(attrs["random_consideration"])
        return init_kwargs

    @classmethod
    def _consideration_instruments_from_idata(
        cls, idata: xr.DataTree
    ) -> ConsiderationInstruments:
        """Restore the stored training array and its instrument names."""
        consideration_node = idata[Group.FIT_DATA].children.get(Group.CONSIDERATION)
        if consideration_node is None:
            raise ValueError(
                "Cannot load ConsiderationSetMixedLogit because fit_data is missing "
                "the required Z_tilde array. Files saved by earlier versions do not "
                "hold it, so fit the model again and save it."
            )
        Z_tilde = consideration_node.dataset[Var.Z_TILDE].values
        instruments: ConsiderationInstruments = {Var.Z_TILDE: Z_tilde}
        if Z_tilde.ndim == 3:
            instruments["z_instrument_names"] = consideration_node.dataset[
                Dim.Z_INSTRUMENTS
            ].values.tolist()
        return instruments

    @classmethod
    def idata_to_init_kwargs(cls, idata: xr.DataTree) -> dict[str, Any]:
        """Restore all constructor arguments before the model is constructed.

        Raises
        ------
        ValueError
            If ``fit_data`` or the stored ``Z_tilde`` array is missing.
        """
        init_kwargs = super().idata_to_init_kwargs(idata)
        init_kwargs["consideration_instruments"] = (
            cls._consideration_instruments_from_idata(idata)
        )
        return init_kwargs

    def create_fit_data_group(self) -> xr.Dataset | xr.DataTree:
        """Add the training consideration array to the inherited ``fit_data``."""
        fit_data = super().create_fit_data_group()
        Z_tilde = self.consideration_instruments[Var.Z_TILDE]
        dims = (Dim.OBS, Dim.ALTS, Dim.Z_INSTRUMENTS)[: Z_tilde.ndim]
        coords = (
            {Dim.Z_INSTRUMENTS: self._z_instrument_names} if Z_tilde.ndim == 3 else None
        )
        consideration = xr.Dataset({Var.Z_TILDE: (dims, Z_tilde)}, coords=coords)
        node = (
            fit_data
            if isinstance(fit_data, xr.DataTree)
            else xr.DataTree(dataset=fit_data)
        )
        node[Group.CONSIDERATION] = xr.DataTree(dataset=consideration)
        return node

    def create_idata_attrs(self) -> dict[str, str]:
        """Create attributes for the DataTree.

        ``Z_tilde`` is stored in the ``fit_data/_consideration`` child node and
        restored automatically by :meth:`load`. The ``consideration_instruments``
        attr stays ``null`` because :meth:`ModelBuilder.set_idata_attrs` requires
        a key for every constructor argument.
        """
        attrs = super().create_idata_attrs()
        attrs["consideration_intercept"] = json.dumps(self.consideration_intercept)
        attrs["random_consideration"] = json.dumps(self.random_consideration)
        attrs["consideration_instruments"] = json.dumps(None)
        return attrs
