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
"""Joint inference, prediction, and persistence for explicit observed equations."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor
import xarray as xr
from pytensor.graph.basic import Variable
from pytensor.graph.traversal import ancestors

from pymc_marketing.data.idata.io import require_zarr
from pymc_marketing.experimental.terms import _inspection, _visualize
from pymc_marketing.experimental.terms._context import SCMContext
from pymc_marketing.experimental.terms._dependencies import Dependencies
from pymc_marketing.experimental.terms._diagnostics import Diagnostics
from pymc_marketing.experimental.terms._evaluation import (
    Evaluator,
    _Term,
    bind_evaluation,
)
from pymc_marketing.experimental.terms._history import (
    check_report_window,
    explicit_window,
    prediction_window,
)
from pymc_marketing.experimental.terms._integrity import logp_check, verify_artifact
from pymc_marketing.experimental.terms._interventions import (
    Assignment,
    Intervention,
    normalize_assignments,
)
from pymc_marketing.experimental.terms._latent import Marginalization
from pymc_marketing.experimental.terms._replay import frozen_names, replay_gp
from pymc_marketing.experimental.terms._scenario import Scenario, callback_data
from pymc_marketing.experimental.terms._selection import (
    Selection,
    bind_producers,
    check_replayable,
)
from pymc_marketing.experimental.terms._serialize import checked_spec, spec_from_dict
from pymc_marketing.experimental.terms._storage import (
    check_destination,
    open_store,
    store_path,
    write_store,
)
from pymc_marketing.experimental.terms._temporal import fitted_cadence
from pymc_marketing.names import Group
from pymc_marketing.names.mmm import Dim, SCMKey
from pymc_marketing.serialization import SerializationError
from pymc_marketing.terms import ModelTerm
from pymc_marketing.terms._data import validate_dataset
from pymc_marketing.terms._graph import (
    Binding,
    BuildContext,
    Equation,
    specification_key,
    walk,
)
from pymc_marketing.terms.gp import GPDataTerm
from pymc_marketing.version import __version__

if TYPE_CHECKING:
    from graphviz import Digraph
    from zarr.storage import ZipStore

    from pymc_marketing.experimental.terms._builder_state import BuilderBindings
    from pymc_marketing.experimental.terms._fitted import FittedSCM


@dataclass(frozen=True)
class _Prediction:
    """Everything needed for one forward simulation, without sampling it."""

    model: pm.Model
    posterior: xr.Dataset
    outputs: list[str]
    resample: list[str]
    frozen: list[str]
    history_length: int

    def sample(self, **kwargs: Any) -> xr.Dataset:
        """Simulate a resolved selection without extending the fitted posterior."""
        managed = {
            "model",
            "var_names",
            "sample_vars",
            "freeze_vars",
            "return_inferencedata",
            "extend_inferencedata",
            "predictions",
        }
        if conflicts := managed & kwargs.keys():
            raise ValueError(
                f"Prediction manages these arguments: {sorted(conflicts)}."
            )
        result = pm.sample_posterior_predictive(
            self.posterior,
            model=self.model,
            var_names=self.outputs,
            sample_vars=self.resample,
            freeze_vars=self.frozen,
            predictions=True,
            **kwargs,
        )["predictions"].to_dataset()
        if self.history_length and Dim.DATE in result.dims:
            result = result.isel(date=slice(self.history_length, None))
        return result


def _unknown_name(kind: str, name: str, choices: Sequence[str]) -> ValueError:
    matches = get_close_matches(name, choices, n=1)
    hint = f" Did you mean {matches[0]!r}?" if matches else ""
    return ValueError(
        f"Unknown {kind} {name!r}.{hint} Available names: {', '.join(sorted(choices))}."
    )


class SCM:
    """Fit, forecast, and save a Bayesian Structural Causal Model (SCM).

    Compose equations from parameters, data, response curves, seasonality, and other ``ModelTerm`` expressions.
    Equations can depend on other equations and share parameters in one joint model.
    Different likelihoods and expressions for any distribution parameter, not only ``mu``, are supported.
    ``Ref(name)`` can refer to a declared equation, named expression or parameter in any root order.
    It has the same upstream dependencies as using that term directly, including held values and measured history.
    Declare custom inputs with ``data_vars`` or ``Data`` and dependencies on other builders with ``Ref``.
    List columns read directly by ``register_data`` in ``data_vars`` to allow independent output selection.
    Do not infer dependencies from the presence of unrelated variables in the model.
    Do not both evaluate and retain the same tensor in ``register_data``: Python evaluation hides the dependency.
    To reuse a reference, keep the ``Ref`` declaration and resolve it again in ``create_variable``.
    Register shared data only: evaluating a random variable here is not a posterior draw.
    Keep stochastic expressions symbolic in ``create_variable``.
    Preserve coordinate roles, lookup indexes and coordinate dtypes for inputs to fixed latents and measured history.
    Native graph builders see typed coordinates. Declared numeric inputs to ``register_data`` use ``float64``.
    Predictions and fresh scoring expressions use the scenario's base input roles throughout its supplied windows.
    Scoring a fitted registration replays its training roles on the new values.
    To persist a custom term, expose shared operands as constructor fields rather than class defaults.
    The recipe stores dimension labels and standard datetime frequencies, not arbitrary index metadata.
    Give independent temporal operations separate terms with their own ``required_history``.
    Keep temporal operations symbolic in ``create_variable``.
    A declared lookback sets the prefix length, but does not establish that a transformation preserves date order.
    If order cannot be established, the model refuses to trim history from that result.

    Parameters
    ----------
    *equations : Equation
        Observed equations forming one joint model. Each names its observation
        variable through ``observed``; ``name`` defaults to that variable.
        Terms shared between equations are identified by object identity.

    Notes
    -----
    Equations can use the observed states of a :class:`LatentStateSpace`. Fitting
    integrates its states out with a Kalman filter, and ``sample_prior_predictive``
    draws them forward from the prior.

    Each input is an ``xarray.Dataset`` whose dimensions carry unique labels.
    Use a ``Scenario`` to share fixed inputs, held observations and optional windows.
    ``Data(name)`` terms reference dataset variables; nothing
    is scaled, centered, or expanded. Each parameter and input keeps its own
    dimensions, and equation outputs take the dimensions of their observations.

    Predictors must have their fitted dimensions, in any order. A scalar cannot silently replace an array.
    Prediction may change the ``date`` axis. Every other fitted coordinate must keep
    exactly the same labels, in any order; coordinates used only by omitted outputs
    are restored from fitting. Temporal terms declare ``required_history`` as a
    nonnegative integer, and forecasts prepend the largest total along any
    dependency path in training rows when the future dates immediately follow
    training at the fitted cadence.
    Unconditioned observed equations and ``date``-indexed latent equations are
    regenerated; all other free parameters are frozen to posterior draws.

    Modifying the equations, their priors, the exposed model, or the posterior after
    fitting is unsupported; call ``fit`` again instead.

    Causal interpretation depends on the assumptions encoded by the equations.
    Prediction is forward simulation, not automatic causal identification, intervention, or counterfactual inference.

    Examples
    --------
    .. code-block:: python

        from pymc_extras.prior import Prior
        from pymc_marketing.experimental.terms import SCM
        from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
        from pymc_marketing.terms import Data, Equation, Intercept

        response = (
            Data("spend")
            >> GeometricAdstock(l_max=8)
            >> LogisticSaturation(priors={"beta": Prior("HalfNormal", sigma=2)})
        )
        sales = Equation(
            observed="sales",
            mu=Intercept(prior=Prior("Normal", sigma=2)) + response.sum("channel"),
            likelihood=Prior("Normal", sigma=Prior("HalfNormal", sigma=2)),
        )
        scm = SCM(sales)
        # train: xr.Dataset with spend(date, channel) and sales(date)
        # prior = scm.sample_prior_predictive(train)
        # scm.fit(train)
        # scm.save("model.zarr")
        # scm = SCM.load("model.zarr")
        # scm.sample_posterior_predictive(future)
    """

    def __init__(self, *equations: Equation) -> None:
        self._roots = tuple({id(root): root for root in equations}.values())
        self._validate_roots()
        observations: dict[str, list[str]] = {}
        for node in walk(self._roots):
            if isinstance(node, Equation) and node.observed is not None:
                observations.setdefault(node.observed, []).append(
                    node.name or node.observed
                )
        for column, names in observations.items():
            if len(names) > 1:
                warnings.warn(
                    f"Equations {names} share observations {column!r}. "
                    "Each contributes a likelihood; check that repeated use of this evidence is intentional.",
                    UserWarning,
                    skip_file_prefixes=(__file__,),
                )
        self.model: pm.Model | None = None
        self.idata: xr.DataTree | None = None
        self._context: SCMContext | None = None
        self._training_data: xr.Dataset | None = None
        self._bindings: dict[int, Binding] = {}
        self._fitted_key: Any = None
        self._builder_bindings: BuilderBindings | None = None
        self._metadata: dict[str, Any] = {}
        self._source: ExitStack | None = None

    @property
    def diagnostics(self) -> Diagnostics:
        """Inspect the current fit, sampler health and predictive errors by equation."""
        return Diagnostics(self)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a detached copy of the analysis metadata loaded with this fit."""
        return deepcopy(self._metadata)

    def close(self) -> None:
        """Release the source of a loaded fit and invalidate its posterior.

        This is idempotent and has no effect on a fit sampled in memory.
        Use ``with SCM.load(path) as scm:`` to close automatically.
        """
        if self._source is not None:
            source, self._source = self._source, None
            self.idata = None
            self._fitted_key = None
            source.close()

    def __enter__(self) -> SCM:
        """Use a loaded fit within a managed lifetime."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release a loaded fit, including when analysis fails."""
        self.close()

    @property
    def equations(self) -> tuple[Equation, ...]:
        """Return the distinct observed equations in declaration order."""
        return self._roots

    @property
    def inputs(self) -> tuple[str, ...]:
        """Raw predictor names, in dependency order, excluding observations used only as outcomes."""
        return _inspection.inputs(self._roots)

    @property
    def outputs(self) -> tuple[str, ...]:
        """Default prediction targets, in root declaration order."""
        return tuple(cast(str, root.name or root.observed) for root in self._roots)

    @property
    def parameters(self) -> tuple[str, ...]:
        """Declared parameter names, or all free variables once the model has been built."""
        return _inspection.parameters(self._roots, self.model)

    @property
    def deterministics(self) -> tuple[str, ...]:
        """Named expressions, including generated deterministics once the model has been built."""
        return _inspection.deterministics(self._roots, self.model)

    @property
    def terms(self) -> Mapping[str, ModelTerm]:
        """Read-only lookup of named terms and bound equations, preserving each object's identity.

        Use the terms of a loaded model rather than reusing parameters from a different fit.
        """
        return _inspection.terms(self._roots, self._bindings)

    @property
    def required_history(self) -> int:
        """Maximum lookback over all paths, zero for models without historical dependencies.

        References to names published by custom builders contribute their upstream history after building.
        """
        dependencies = self._dependencies()
        if self._context is not None:
            bind_producers(self._context, dependencies)
        return dependencies.lookback(self._roots)

    def describe(self) -> str:
        """Summarize equations, inputs, parameters, history and known dimensions without building the model."""
        return _inspection.describe(self)

    def graph(
        self,
        level: Literal["equation", "term"] = "equation",
        *,
        condition_on: Sequence[str] = (),
    ) -> Digraph:
        """Draw the structural dependencies, not the underlying tensor operations.

        Parameters
        ----------
        level : {"equation", "term"}
            Collapse expressions into their equations or expand individual terms.
        condition_on : sequence of str, default ()
            After building, show the selected observations as fixed inputs, cutting their incoming edges.

        Returns
        -------
        graphviz.Digraph
            A graph for display or rendering with the optional ``graphviz`` package.
        """
        return _visualize.graph(self, level, condition_on)

    def _validate_roots(self) -> None:
        if not self._roots or any(
            not isinstance(root, Equation) for root in self._roots
        ):
            raise TypeError("SCM requires one or more Equation instances.")
        if any(root.observed is None for root in self._roots):
            raise ValueError("Each equation given to SCM must name its observations.")
        names = [root.name or root.observed for root in self._roots]
        if len(set(names)) != len(names):
            raise ValueError("Equation names must be distinct.")

    def _key(self) -> Any:
        bindings = self._builder_bindings
        return (
            specification_key(
                self._roots,
                derived_fields=bindings.derived_fields if bindings else None,
            ),
            tuple(id(node) for node in walk(self._roots)),
        )

    def _dependencies(self) -> Dependencies:
        """Resolve declared names and fitted equation bindings in the same graph."""
        return Dependencies(self._roots, self._bindings)

    def _new_model(
        self,
        data: xr.Dataset,
        dependencies: Dependencies,
        *,
        selection: Selection | None = None,
        history_length: int = 0,
        history_equations: set[str] | None = None,
        simulate_latents: bool = False,
    ) -> tuple[pm.Model, SCMContext]:
        # A caller may already be inside a PyMC model, including this SCM's fitted one.
        model = pm.Model(
            model=None, coords={dim: data.coords[dim].values for dim in data.dims}
        )
        with model:
            context = SCMContext(
                data,
                dependencies,
                bindings=self._bindings if selection is not None else None,
                prediction=selection is not None,
                condition_on=()
                if selection is None
                else tuple(
                    selection.bindings[key].name
                    for key in selection.held | selection.assigned.keys()
                ),
                history_length=history_length,
            )
            if selection is not None:
                context.history_equations = history_equations
                fitted = cast(SCMContext, self._context)
                for key, assignment in selection.assigned.items():
                    value = assignment.align(data, history_length)
                    binding = context.register_equation(fitted.equations[key])
                    context.variables[key] = pmd.Deterministic(
                        binding.name, pmd.as_xtensor(value), dims=binding.dims
                    )
                for node in selection.nodes:
                    if isinstance(node, GPDataTerm) and not selection.stopped(node):
                        replay_gp(fitted, context, node)
                context.bind_prediction(fitted, selection)
                context.build_outputs(selection.roots, selection.nodes)
            else:
                latents = Marginalization(self._roots)
                if not simulate_latents:
                    latents.attach(context)
                for root in self._roots:
                    context.build(root)
                if not simulate_latents:
                    context.joint_factors = latents.build(context)
        return model, context

    def _training_model(
        self, data: xr.Dataset, *, simulate_latents: bool = False
    ) -> tuple[xr.Dataset, pm.Model, SCMContext]:
        self._validate_roots()
        data = validate_dataset(data).copy(deep=True)
        dependencies = Dependencies(self._roots, {})
        # Detect effective cycles before marginalization replaces observed equations
        # with data and builds their offsets in a second pass.
        for node in dependencies.walk(self._roots):
            if (
                isinstance(node, Equation)
                and node.observed is not None
                and node.observed not in data
            ):
                raise ValueError(
                    f"Training data are missing observations {node.observed!r}."
                )
        model, context = self._new_model(
            data, dependencies, simulate_latents=simulate_latents
        )
        if data.sizes.get(Dim.DATE, 0) >= 3 and any(
            context.temporal_sources(node) for node in dependencies.walk(self._roots)
        ):
            fitted_cadence(data)
        return data, model, context

    def validate(self, data: xr.Dataset) -> None:
        """Check training data and equation construction without sampling or replacing an existing fit.

        Parameters
        ----------
        data : xarray.Dataset
            Labeled observations and inputs as for ``fit``. Invalid data raise the same errors as ``build_model``.
        """
        self._training_model(data)

    def build_model(self, data: xr.Dataset) -> pm.Model:
        """Build a fresh joint model, invalidating any earlier fit even if building fails.

        Parameters
        ----------
        data : xarray.Dataset
            Inputs and observations for every equation, with labeled dimensions.

        Returns
        -------
        pymc.Model
            The joint model, also stored as ``model``.
        """
        self.close()
        self._metadata = {}
        self.model = self.idata = self._context = self._training_data = None
        self._bindings = {}
        self._fitted_key = None
        data, model, context = self._training_model(data)
        self.model, self._context, self._training_data = model, context, data
        self._bindings = {
            identity: context.binding(equation)
            for identity, equation in context.equations.items()
        }
        return model

    def sample_prior_predictive(
        self,
        data: xr.Dataset,
        *,
        draws: int = 500,
        var_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> xr.DataTree:
        """Sample parameters and equations from the prior on training-shaped data.

        Parameters
        ----------
        data : xarray.Dataset
            Inputs and observations for every equation, as for ``fit``. The
            observations set each equation's dimensions and are returned for comparison.
        draws : int, default 500
            Number of prior draws.
        var_names : sequence of str, optional
            Variables to sample. Defaults to every parameter, named deterministic,
            and equation.
        **kwargs : Any
            Arguments for ``pymc.sample_prior_predictive`` such as ``random_seed``.

        Returns
        -------
        xarray.DataTree
            ``prior``, ``prior_predictive``, and ``observed_data`` groups. Nothing is
            stored on this object, and an existing fit is left untouched.

        Notes
        -----
        Latent state-space terms are drawn forward from the prior here rather than
        filtered, so the draws never depend on the observations. Their state paths
        are in the ``prior`` group as ``{latent}_latent``.
        """
        if conflicts := {"model", "return_inferencedata"} & kwargs.keys():
            raise ValueError(
                f"Prior predictive sampling manages these arguments: {sorted(conflicts)}."
            )
        _, model, _ = self._training_model(data, simulate_latents=True)
        result = pm.sample_prior_predictive(
            draws=draws, model=model, var_names=var_names, **kwargs
        )
        if "constant_data" in result.children:
            result = result.drop_nodes("constant_data")
        return result

    def fit(self, data: xr.Dataset, **kwargs: Any) -> xr.DataTree:
        """Build from this call's data and sample the joint posterior.

        Parameters
        ----------
        data : xarray.Dataset
            Inputs and observations for every equation.
        **kwargs : Any
            Arguments for ``pymc.sample``; the model is managed here.

        Returns
        -------
        xarray.DataTree
            Posterior and sampler diagnostics, also stored as ``idata``.
        """
        if "model" in kwargs or kwargs.get("return_inferencedata") is False:
            raise ValueError(
                "fit manages the model and requires return_inferencedata=True."
            )
        model = self.build_model(data)
        kwargs["return_inferencedata"] = True
        key = self._key()
        idata = pm.sample(model=model, **kwargs)
        self.idata, self._fitted_key = idata, key
        return idata

    def fit_result(self, data: xr.Dataset, **kwargs: Any) -> FittedSCM:
        """Fit an independent snapshot without building or replacing this SCM's model.

        Parameters
        ----------
        data : xarray.Dataset
            Labeled observations and inputs for all equations.
        **kwargs : Any
            Arguments forwarded to :func:`pymc.sample` as in :meth:`fit`.

        Returns
        -------
        FittedSCM
            A read-only fit with its own training data, posterior and prediction state.
            Use :meth:`fit` instead to update this instance and return an inference tree.

        Notes
        -----
        A ``Transform`` must be a pure symbolic expression of its argument and constants.
        Its graph is captured while building the snapshot, including values read from Python closures.
        External shared tensors and callbacks that cannot be isolated are unsupported.
        Custom builders must store settings on the instance and use supported operations.
        Access symbolic operands through the instance, not directly through a class or ``super()``.
        Construct helpers before fitting, not during a build. Initialization hooks are not checked for replay.
        Use ``fit`` for callbacks such as a function that builds a state-space covariance prior.
        The snapshot raises ``ValueError`` for detected external state.
        Indirect access to external settings, including through evaluated strings, is unsupported and may go undetected.
        Rebinding an imported operation or constant class declaration invalidates replay with ``RuntimeError``.
        Use :meth:`fit` for live settings or custom transformations with class-level prior dictionaries.
        Saving still requires a registered, reproducible recipe.
        """
        from pymc_marketing.experimental.terms._fitted import FittedSCM

        return FittedSCM(self, data, **kwargs)

    def compile(
        self,
        terms: _Term | Mapping[str, _Term],
        data: xr.Dataset | Scenario | None = None,
        *,
        dates: pd.DatetimeIndex | None = None,
        history: xr.Dataset | None = None,
        continuation: xr.Dataset | None = None,
        vary: Sequence[str] | None = None,
    ) -> Evaluator:
        """Compile deterministic expressions on paired posterior draws, without a solver.

        Parameters
        ----------
        terms : term or mapping of str to term
            One deterministic expression (returned as ``term``), or a mapping of output names to expressions.
            Reuse fitted parameter objects or references to their registered names.
        data : xarray.Dataset or Scenario, optional
            Labeled input values and dimensions, defaulting to training data.
            A scenario supplies all roles and windows, including any observations to hold.
        dates : pandas.DatetimeIndex, optional
            Supply instead of ``data`` for another calendar using fitted input shapes.
            No calendar is needed for undated expressions.
        history : xarray.Dataset, optional
            Explicit preceding rows, fixed and excluded from returned scores.
        continuation : xarray.Dataset, optional
            Explicit following rows, fixed and included in returned scores.
        vary : sequence of str, optional
            Raw inputs supplied to each evaluation. The default varies all selected raw inputs.
            Other inputs stay fixed at their supplied values. Pass ``()`` for a fixed scenario.
            Each custom ``register_data`` callback may depend on one varying input, registered unchanged.
            If a callback declares several inputs, register the varying one under its own name.
            Use a separate single-input callback for a renamed alias so its source is unambiguous.
            The callback author must guarantee this for every plan, not just for the fitted and supplied values.
            For example, squaring a binary input looks unchanged at those values but changes other plans.
            Apply transformations symbolically or keep the inputs fixed to replay preprocessing on the supplied data.

        Returns
        -------
        Evaluator
            A reusable evaluator. Neither history nor subsequent rows are added automatically.
        """
        return Evaluator(
            bind_evaluation(
                self,
                terms,
                data,
                dates=dates,
                history=history,
                continuation=continuation,
                vary=vary,
            )
        )

    def check_serializable(self) -> None:
        """Check that the equation recipe survives a JSON round trip before fitting.

        No model is built and no store is opened. This checks registered terms and transforms,
        not backend availability, training data, or the numerical equivalence of a future fit.

        Raises
        ------
        SerializationError
            If the equation graph cannot be encoded or reconstructed without losing configuration.
        """
        self._checked_spec()

    def _checked_spec(self) -> dict[str, Any]:
        _check_storable(self._roots)
        return checked_spec(self._roots)

    def _stored_posterior(self) -> xr.Dataset:
        idata = cast(xr.DataTree, self.idata)
        if "posterior" not in idata.children:
            raise ValueError("An SCM artifact requires a posterior group.")
        posterior = idata["posterior"].to_dataset()
        required = frozen_names(cast(SCMContext, self._context))
        if missing := set(required).difference(posterior.data_vars):
            raise ValueError(f"Missing frozen posterior variables: {sorted(missing)}.")
        return posterior

    def save(
        self, path: str | Path, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        """Save the fitted model as a Zarr store.

        Parameters
        ----------
        path : str or Path
            ``*.zarr`` for a directory store or ``*.zarr.zip`` for a single file.
            Use a new or empty destination, or replace a supported SCM artifact in its entirety.
        metadata : mapping, optional
            Analysis notes with string keys and finite JSON values, separate from the model recipe.
            By default retain any metadata from ``load``. Pass ``{}`` to omit it.

        Raises
        ------
        RuntimeError
            If the model is not fitted or its specification changed since fitting.
        ValueError
            If the suffix is invalid or a nonempty destination is not a supported SCM artifact.
        PermissionError
            If an existing destination is read-only.
        SerializationError
            If a term cannot be saved, such as a ``Transform`` of a lambda. Register
            the function with ``pymc_extras.prior.register_tensor_transform`` instead.

        Notes
        -----
        The root ``zarr.json`` records the shared equation graph, library versions and
        log densities at a few posterior draws, including each observed factor.
        A marginalized state-space likelihood is checked jointly, not once per equation.
        The model is rebuilt from the recipe and training data; it is never pickled.

        Writes finish in a sibling location before publication. ZIP replacement is atomic.
        If the filesystem prevents replacing an open ZIP, save to a new path or close its readers first.
        Replacing a directory uses a backup and rollback, not an atomic exchange;
        synchronize writers and new readers if they can overlap.
        """
        self._check_fitted("saving")
        path, zipped = store_path(path)
        require_zarr(writing=True)
        check_destination(path, zipped)
        spec = self._checked_spec()
        notes = self._metadata if metadata is None else _analysis_metadata(metadata)
        posterior = self._stored_posterior()
        idata = cast(xr.DataTree, self.idata)
        if Group.FIT_DATA in idata.children:
            raise ValueError(f"{Group.FIT_DATA!r} is reserved for SCM training data.")
        tree = xr.DataTree.from_dict(
            {
                f"/{Group.FIT_DATA}": _portable_strings(
                    cast(xr.Dataset, self._training_data)
                ),
                **{
                    f"/{name}": _portable_strings(node.to_dataset())
                    for name, node in idata.children.items()
                    if name != "constant_data"
                },
            }
        )
        context = cast(SCMContext, self._context)
        tree.attrs = {
            SCMKey.SPEC: spec,
            SCMKey.VERSIONS: _versions(),
            SCMKey.LOGP_CHECK: logp_check(
                context.model, posterior, context.factor_members()
            ),
            SCMKey.METADATA: notes,
        }
        write_store(tree, path, zipped)

    @classmethod
    def load(cls, path: str | Path | ZipStore, *, check: bool = True) -> SCM:
        """Rebuild a fitted model from a store written by ``save``.

        Parameters
        ----------
        path : str, Path or zarr.storage.ZipStore
            A ``*.zarr`` directory, ``*.zarr.zip`` file, or borrowed read-only ZIP store.
            Keep a borrowed store open while using the result; SCM never closes it.
        check : bool, default True
            Compare the rebuilt joint and available factor log densities to the saved draws.
            Disabling this numerical comparison does not disable structural validation.

        Returns
        -------
        SCM
            A fitted model. Directory reads are detached from future replacements.
            ZIP posterior arrays are lazy: use ``with SCM.load(path) as scm:`` or
            call ``close()`` to release the source when finished.

        Raises
        ------
        SerializationError
            If the equation recipe is unsupported or invalid.
        ValueError
            If the artifact is incomplete, inconsistent or fails a numerical check.
        """
        with ExitStack() as stack:
            tree = open_store(path, stack)
            attrs = tree.attrs
            spec = attrs.get(SCMKey.SPEC)
            if not isinstance(spec, dict) or Group.FIT_DATA not in tree.children:
                raise ValueError(f"{path!r} is not a model saved by SCM.save.")
            versions = attrs.get(SCMKey.VERSIONS)
            if not isinstance(versions, dict) or not all(
                isinstance(versions.get(name), str) for name in _versions()
            ):
                raise ValueError("Missing or invalid library versions in SCM artifact.")
            try:
                roots = spec_from_dict(spec)
            except (KeyError, TypeError, ValueError) as error:
                raise SerializationError(
                    f"Invalid SCM equation recipe: {error}"
                ) from error
            _check_storable(roots)
            scm = cls(*roots)
            training = _native_strings(tree[Group.FIT_DATA].to_dataset().load())
            model = scm.build_model(training)
            scm._metadata = _analysis_metadata(attrs.get(SCMKey.METADATA, {}))
            scm.idata = xr.DataTree.from_dict(
                {
                    f"/{name}": _native_strings(node.to_dataset())
                    for name, node in tree.children.items()
                    if name != Group.FIT_DATA
                }
            )
            posterior = scm._stored_posterior()
            try:
                verify_artifact(
                    model,
                    posterior,
                    cast(SCMContext, scm._context).factor_members(),
                    attrs.get(SCMKey.LOGP_CHECK),
                    check=check,
                )
            except ValueError as error:
                raise ValueError(
                    f"{error} Saved with {versions}, loading with {_versions()}."
                ) from error
            scm._fitted_key = scm._key()
            scm.idata.set_close(scm.close)
            scm._source = stack.pop_all()
            return scm

    def _check_fitted(self, operation: str) -> None:
        if self.idata is None or self._context is None or self._training_data is None:
            raise RuntimeError(f"Call fit before {operation}.")
        if self._builder_bindings is not None:
            self._builder_bindings.check()
        if self.model is not self._context.model or self._fitted_key != self._key():
            raise RuntimeError(
                f"The fitted model specification changed; call fit again before {operation}."
            )

    def _resolve_equation(self, selector: str, *, observed_only: bool) -> Binding:
        choices = [
            binding
            for binding in self._bindings.values()
            if not observed_only or binding.observed is not None
        ]
        matches = [b for b in choices if selector in (b.name, b.observed)]
        if not matches:
            raise _unknown_name(
                "observed equation" if observed_only else "intervention target",
                selector,
                [b.name for b in choices],
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous observation {selector!r} matches equations {[b.name for b in matches]}. "
                "Use a unique equation name."
            )
        return matches[0]

    def _condition_names(
        self, condition_on: Sequence[str], *, vary: Sequence[str] | None = None
    ) -> tuple[str, ...]:
        if isinstance(condition_on, str) or not isinstance(condition_on, Sequence):
            raise TypeError(
                "condition_on must be a sequence of equation or observation names."
            )
        if any(not isinstance(selector, str) for selector in condition_on):
            raise TypeError("condition_on entries must be strings.")
        held = [
            self._resolve_equation(name, observed_only=True) for name in condition_on
        ]
        if vary and (
            varying := {cast(str, b.observed) for b in held}.intersection(vary)
        ):
            raise ValueError(f"Held observations cannot vary: {sorted(varying)}.")
        return tuple(dict.fromkeys(b.name for b in held))

    def _scenario_cuts(
        self, scenario: Scenario
    ) -> tuple[tuple[str, ...], dict[str, Intervention]]:
        """Bind the declarations already owned by a scenario."""
        return self._resolve_cuts(
            scenario.condition_on,
            scenario._interventions,
            vary=scenario.vary,
            history=scenario._history,
        )

    def _resolve_cuts(
        self,
        condition_on: Sequence[str],
        values: Mapping[str, xr.DataArray],
        *,
        vary: Sequence[str] | None = None,
        history: xr.Dataset | None = None,
    ) -> tuple[tuple[str, ...], dict[str, Intervention]]:
        """Resolve the same cut points for a template, prediction or score."""
        held = self._condition_names(condition_on, vary=vary)
        assigned: dict[str, Intervention] = {}
        for selector, value in values.items():
            binding = self._resolve_equation(selector, observed_only=False)
            if binding.name in held:
                raise ValueError(
                    f"Equation {binding.name!r} cannot be both held with condition_on and replaced by an intervention."
                )
            if binding.name in assigned:
                raise ValueError(
                    f"Multiple interventions target equation {binding.name!r}."
                )
            if vary and (binding.name in vary or binding.observed in vary):
                raise ValueError(
                    f"Intervention target {binding.name!r} (observation {binding.observed!r}) cannot vary."
                )
            assigned[binding.name] = Intervention(binding, value, history)
        return held, assigned

    def _prediction_data(
        self,
        data: xr.Dataset,
        required: Iterable[str],
        *,
        time_references: Iterable[str] = (),
        observations: Sequence[str] = (),
    ) -> xr.Dataset:
        """Align labels and validate only the inputs read by this scenario, before concatenation."""
        if not isinstance(data, xr.Dataset):
            raise TypeError("Data must be an xarray.Dataset with labeled variables.")
        if self._context is None or self._training_data is None:
            raise RuntimeError("Call fit before posterior prediction.")
        training = self._training_data
        fitted = {
            dim: pd.Index(labels, name=dim, tupleize_cols=False)
            for dim, labels in self._context.model.coords.items()
            if dim != Dim.DATE and labels is not None
        }
        for dim, labels in fitted.items():
            if dim in data.coords and data.coords[dim].dims != (dim,):
                raise ValueError(
                    f"Prediction coordinate {dim!r} must label its own dimension."
                )
            if dim not in data.coords:
                if dim in data.sizes:
                    raise ValueError(
                        f"Prediction arrays using {dim!r} must provide coordinate labels."
                    )
                data = data.assign_coords({dim: labels})
        data = validate_dataset(data)
        numeric = set(required)
        active = numeric.union(time_references)
        # Promote only requested auxiliary predictors before alignment. Extra
        # indexes on their values must not compete with fitted dimension labels.
        auxiliary = active.intersection(data.coords).difference(data.dims)
        if auxiliary:
            if indexed := auxiliary.intersection(data.xindexes):
                data = data.drop_indexes(sorted(indexed))
            data = data.reset_coords(sorted(auxiliary))
        for dim, old in fitted.items():
            new = data.get_index(dim)
            if len(old) != len(new) or not old.isin(new).all():
                missing = old[~old.isin(new)][:5].tolist()
                extra = new[~new.isin(old)][:5].tolist()
                raise ValueError(
                    f"Prediction labels for {dim!r} must match training. "
                    f"Missing labels (up to 5): {missing}; unexpected labels (up to 5): {extra}."
                )
            if not old.equals(new):
                data = data.reindex({dim: old})

        # A registered container can have a different name from the raw column.
        # Always align on the declaration, never on a PyMC variable of the same name.
        updates: dict[str, xr.DataArray] = {}
        for name in sorted(active):
            if name not in data:
                raise ValueError(f"Required data variable {name!r} is missing.")
            value = data[name]
            # A new deterministic wrapper may introduce inputs not present at fit.
            dims = (
                training[name].dims if name in training else tuple(sorted(value.dims))
            )
            if set(value.dims) != set(dims):
                raise ValueError(
                    f"Input {name!r} must have fitted dimensions {dims}, got {value.dims}. "
                    "Supply all fitted dimensions explicitly; inputs are not broadcast."
                )
            if value.dims != dims:
                value = value.transpose(*dims)
            if (
                name not in numeric
                and name in training
                and training[name].dtype.kind == "M"
            ):
                if value.dtype.kind != "M" or np.isnat(value.values).any():
                    raise ValueError(
                        f"Time reference {name!r} needs finite datetime values."
                    )
            else:
                validated = BuildContext._canonical_input(value, name)
                # Builders can use typed coordinates for lookup and discrete
                # observations as measurements. Data gets its own floating view.
                if name not in observations and name not in auxiliary:
                    value = validated
            if name in data.data_vars and (
                value.dims != data[name].dims or value.dtype != data[name].dtype
            ):
                updates[name] = value
        return data.assign(updates) if updates else data

    def _selection(
        self,
        var_names: str | Sequence[str] | None,
        *,
        condition_on: Sequence[str] = (),
        interventions: Mapping[str, Assignment] | None = None,
        scenario: Scenario | None = None,
    ) -> Selection:
        """Resolve outputs and conditions before preparing any data or posterior arrays."""
        self._check_fitted("posterior prediction")
        fitted = cast(SCMContext, self._context)
        outputs = (
            list(self.outputs)
            if var_names is None
            else [var_names]
            if isinstance(var_names, str)
            else list(var_names)
        )
        if not outputs:
            raise ValueError("Request at least one prediction variable.")
        available = set(fitted.model.named_vars).union(fitted.equation_names.values())
        for name in outputs:
            if not isinstance(name, str):
                raise TypeError("Prediction variable names must be strings.")
            if name not in available:
                raise _unknown_name("prediction variable", name, sorted(available))
        if scenario is None:
            held, assignments = self._resolve_cuts(
                condition_on, normalize_assignments(interventions, copy=False)
            )
        else:
            held, assignments = self._scenario_cuts(scenario)
        return Selection(
            fitted,
            self._dependencies(),
            list(dict.fromkeys(outputs)),
            held,
            assignments,
        )

    def _prediction_inputs(self, data: xr.Dataset, selection: Selection) -> xr.Dataset:
        """Distinguish predictors, clock references and observations at held boundaries."""
        data = self._prediction_data(
            data,
            selection.inputs,
            time_references=selection.time_references,
            observations=tuple(cast(str, b.observed) for b in selection.observations),
        )
        self._validate_observations(data, selection.observations)
        if Dim.DATE not in data.dims and selection._uses_dates(
            cast(SCMContext, self._context)
        ):
            raise ValueError("Provide dates for the selected prediction variables.")
        return data

    @staticmethod
    def _validate_observations(data: xr.Dataset, bindings: Iterable[Binding]) -> None:
        for binding in bindings:
            name = cast(str, binding.observed)
            if name not in data:
                raise ValueError(
                    f"Required observations {name!r} for equation {binding.name!r} are missing."
                )
            if set(data[name].dims) != set(binding.dims):
                raise ValueError(
                    f"Observation dimensions for {binding.name!r} must be {binding.dims}."
                )
            BuildContext._finite(data[name], name)

    def prediction_template(
        self,
        *,
        dates: pd.DatetimeIndex | Sequence[str] | None = None,
        var_names: str | Sequence[str] | None = None,
        condition_on: Sequence[str] = (),
        interventions: Mapping[str, Assignment] | None = None,
    ) -> xr.Dataset:
        """Create a labeled, unfilled dataset for the selected prediction.

        Parameters
        ----------
        dates : pandas.DatetimeIndex or sequence of date strings, optional
            Supply the requested dates only when a selected mechanism or output uses ``date``.
        var_names : str or sequence of str, optional
            Outputs to predict. Defaults to all root equations.
        condition_on : sequence of str, default ()
            Observed equations to hold fixed. Reached holds require the observation instead of its predictors.
        interventions : mapping of str to scalar or xarray.DataArray, optional
            Replacements as for ``Scenario``. Omit inputs used only by the replaced equations.
            Pass the same assignments to the scenario, not as fields in the returned dataset.

        Returns
        -------
        xarray.Dataset
            Predictors, time references and held observations with their fitted dimensions and coordinate roles.
            Fill missing values before prediction. Supply any history and continuation separately.
            Dataset-wide ``fillna`` skips coordinates. Replace auxiliary coordinates using their fitted dtype.
            For example, assign integer flags with ``template.coords["flag"] = ("unit", flags)``.
            If replacement removes a lookup index, restore it with ``set_xindex``.
            Use ``validate_prediction`` on the resulting scenario to check the full window and assignment labels.
        """
        selection = self._selection(
            var_names, condition_on=condition_on, interventions=interventions
        )
        return selection.template(
            cast(SCMContext, self._context),
            cast(xr.Dataset, self._training_data),
            dates,
        )

    def validate_prediction(
        self,
        data: xr.Dataset | Scenario,
        *,
        var_names: str | Sequence[str] | None = None,
        condition_on: Sequence[str] = (),
        include_last_observations: bool | None = None,
    ) -> None:
        """Check forecast inputs and posterior availability without sampling or replacing the fit.

        Parameters
        ----------
        data : xarray.Dataset or Scenario
            Labeled prediction inputs as for ``sample_posterior_predictive``.
        var_names : str or sequence of str, optional
            Requested variables. Defaults to the root equations.
        condition_on : sequence of str, default ()
            Observed equations to hold at supplied values.
        include_last_observations : bool, optional
            Use measured history where required by a temporal dependency (default for datasets).
            Omit for a scenario, which supplies its own windows.
        """
        self._prepare_prediction(
            data, var_names, condition_on, include_last_observations
        )

    def sample_posterior_predictive(
        self,
        data: xr.Dataset | Scenario,
        *,
        var_names: str | Sequence[str] | None = None,
        condition_on: Sequence[str] = (),
        include_last_observations: bool | None = None,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Forward-simulate the fitted equations on explicit inputs.

        Parameters
        ----------
        data : xarray.Dataset or Scenario
            Prediction inputs. Observation variables of generated equations may be omitted.
            A scenario supplies the conditions and any fixed windows; only the base and continuation are reported.
        var_names : str or sequence of str, optional
            Model variables to return, including deterministics. Defaults to the root equations.
            Only the inputs and upstream mechanisms required by these variables are evaluated.
            Undated latent equations retain fitted draws.
            Changing their inputs or intervening upstream raises an error.
            Date-indexed latent equations generate fresh draws, even on the training grid.
        condition_on : sequence of str, default ()
            Equation or observation names whose supplied observations are held fixed;
            every other observed equation is generated.
        include_last_observations : bool, optional
            For datasets, prepend only the training history required by reachable temporal terms by default.
            Omit for a scenario. Historical rows are excluded from returned draws.
            Keep static inputs upstream of such terms at their fitted values.
            Setting this to False drops the prefix but not the cadence requirement of temporal operations.
            Other dated variables may use irregular dates.
        **kwargs : Any
            Arguments for ``pymc.sample_posterior_predictive`` such as ``random_seed``.

        Returns
        -------
        xarray.Dataset
            Predictive draws in declared units for the supplied dates only.
            The fitted model, training data, and posterior are not mutated.
        """
        plan = self._prepare_prediction(
            data, var_names, condition_on, include_last_observations
        )
        return plan.sample(**kwargs)

    def _prepare_prediction(
        self,
        data: xr.Dataset | Scenario,
        var_names: str | Sequence[str] | None,
        condition_on: Sequence[str],
        include_last_observations: bool | None,
    ) -> _Prediction:
        if isinstance(data, Scenario):
            if condition_on or include_last_observations is not None:
                raise ValueError(
                    "A Scenario already defines condition_on and history. "
                    "Omit condition_on and include_last_observations."
                )
            selection = self._selection(var_names, scenario=data)
        else:
            selection = self._selection(var_names, condition_on=condition_on)
        return self._prepare_selected(data, selection, include_last_observations)

    def _prepare_selected(
        self,
        data: xr.Dataset | Scenario,
        selection: Selection,
        include_last_observations: bool | None,
    ) -> _Prediction:
        """Bind inputs after selectors have been resolved to model identities."""
        fitted = cast(SCMContext, self._context)
        supplied = data._data if isinstance(data, Scenario) else data
        if isinstance(data, Scenario):
            base = self._prediction_inputs(supplied, selection)
            data, history_length, history_equations = explicit_window(
                fitted, selection, data, base
            )
            data = callback_data(data, supplied)
        else:
            data = callback_data(self._prediction_inputs(data, selection), supplied)
            data, history_length, history_equations = prediction_window(
                fitted,
                selection,
                data,
                True
                if include_last_observations is None
                else include_last_observations,
            )
        # Validate what the mechanism will actually see, including any tail.
        latent_inputs = selection.validate_latents(data, fitted)
        model, context = self._new_model(
            data,
            selection.dependencies,
            selection=selection,
            history_length=history_length,
            history_equations=history_equations,
        )
        # Identical raw values can yield different calibrated inputs when
        # a callback reads coordinate roles or other dataset metadata.
        for name, latent in latent_inputs.items():
            if (
                name not in model.named_vars
                or model[name].dtype != fitted.model[name].dtype
                or model.named_vars_to_dims.get(name)
                != fitted.model.named_vars_to_dims.get(name)
                or not np.array_equal(
                    model[name].get_value(borrow=True),
                    fitted.model[name].get_value(borrow=True),
                )
            ):
                raise ValueError(
                    f"Cannot reuse latent equation {latent!r} with changed registered input {name!r}."
                )
        resample = selection.innovations()
        # One builder may also register parameters used only by sibling
        # outputs. Stop at the actual trace inputs, not redrawn innovations.
        frozen = {rv: str(rv.name) for rv in model.free_RVs if rv.name not in resample}
        frozen.update((value, name) for name, value in context.posterior_inputs.items())
        frozen.update(
            (model[name], name)
            for name in selection.normalizers
            if name in model.named_vars
        )
        keep = []
        if frozen or history_length:
            outputs = [model[name] for name in selection.outputs]
            if history_length:
                candidates = set(model.data_vars)
                candidates.update(
                    value
                    for value in context.variables.values()
                    if isinstance(value, Variable)
                )
                selected: set[Variable] = set()
            for value in ancestors(outputs, blockers=frozen):
                if value in frozen:
                    keep.append(frozen[value])
                elif history_length and value in candidates:
                    selected.add(value)
            if history_length:
                check_report_window(context, selection, selected)
            # PyMC collects ownerless function inputs even behind a frozen
            # deterministic. Only compiled outputs need those extra inputs;
            # siblings and outputs copied directly from the trace do not.
            if remaining := set(context.posterior_inputs).difference(keep):
                leaves = {context.posterior_inputs[name]: name for name in remaining}
                compiled = [value for value in outputs if value not in frozen]
                keep.extend(leaves[v] for v in ancestors(compiled) if v in leaves)
        if self.idata is None:
            raise RuntimeError("Call fit before posterior prediction.")
        posterior = self.idata["posterior"].to_dataset()
        if missing := set(keep).difference(posterior.data_vars):
            raise ValueError(
                f"Fitted parameters are absent from the posterior: {sorted(missing)}. Refit including them."
            )
        for name in keep:
            if Dim.DATE in posterior[name].dims:
                dates = data.get_index(Dim.DATE)
                fitted_dates = posterior.get_index(Dim.DATE)
                if not dates.isin(fitted_dates).all():
                    raise ValueError(
                        f"Parameter {name!r} needs an Equation to predict new dates."
                    )
                if not dates.equals(fitted_dates):
                    posterior = posterior.sel(date=dates)
                break
        if keep:
            trace = posterior[keep]
        else:
            # PyMC takes sample indexes from the first trace variable. Broadcast the
            # draw index over chains instead of materializing an unrelated posterior.
            index = posterior["draw"].expand_dims(chain=posterior["chain"])
            trace = index.to_dataset(name="")
        return _Prediction(
            model, trace, selection.outputs, resample, keep, history_length
        )


def _check_storable(roots: Sequence[Equation]) -> None:
    try:
        check_replayable(walk(roots))
    except NotImplementedError as error:
        raise SerializationError(str(error)) from error


def _analysis_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    """Accept only mappings whose meaning survives a strict JSON round trip."""
    if not isinstance(value, Mapping):
        raise TypeError("SCM metadata must be a mapping with string keys.")
    data = dict(value)
    try:
        decoded = json.loads(json.dumps(data, allow_nan=False))
    except (ValueError, TypeError) as error:
        raise ValueError("SCM metadata must contain finite JSON values.") from error
    if decoded != data:
        raise ValueError("SCM metadata must contain string keys and JSON values.")
    return decoded


def _convert_strings(dataset: xr.Dataset, kind: str, dtype: Any) -> xr.Dataset:
    converted = {
        name: variable.astype(dtype)
        for name, variable in dataset.variables.items()
        if variable.dtype.kind == kind
    }
    return dataset.assign_coords(
        {name: value for name, value in converted.items() if name in dataset.coords}
    ).assign(
        {name: value for name, value in converted.items() if name in dataset.data_vars}
    )


def _portable_strings(dataset: xr.Dataset) -> xr.Dataset:
    """Store text as Zarr v3's specified variable-length strings, not fixed-width."""
    return _convert_strings(dataset, "U", object)


def _native_strings(dataset: xr.Dataset) -> xr.Dataset:
    """Turn the variable-length strings Zarr returns into Python ``str`` objects."""
    return _convert_strings(dataset, "T", object)


def _versions() -> dict[str, str]:
    return {
        "pymc_marketing": __version__,
        "pymc": pm.__version__,
        "pytensor": pytensor.__version__,
    }
