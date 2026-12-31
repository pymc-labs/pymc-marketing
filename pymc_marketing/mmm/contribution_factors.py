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
"""Historical contribution factors: specification, graph and persistence boundaries."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import xarray as xr
from pymc.model.fgraph import clone_model, fgraph_from_model, model_from_fgraph
from pymc.model.transform.optimization import freeze_dims_and_data
from pymc.sampling.forward import observed_dependent_deterministics
from pymc.util import get_random_generator
from pymc_extras.prior import Prior
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting import rewrite_graph
from pytensor.graph.traversal import ancestors
from pytensor.tensor import constant
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.math import exp
from pytensor.xtensor.vectorization import XRV

from pymc_marketing.mmm.data_conversion import to_mmm_dataset
from pymc_marketing.mmm.link import WRAPPER_LIKELIHOODS, LinkFunction
from pymc_marketing.mmm.spend_reach import resolve_channel_dependent_effects
from pymc_marketing.names.mmm import (
    ORIGINAL_SCALE_SUFFIX,
    Attr,
    DatasetVar,
    Dim,
    Var,
    contribution_factor_name,
)
from pymc_marketing.serialization import serialization

if TYPE_CHECKING:
    from pytensor.graph.basic import Variable
    from pytensor.xtensor.type import XTensorVariable

    from pymc_marketing.mmm.mmm import MMM


def _validate_factor_spec(
    name: str,
    channels: Collection[str],
    quantity: str,
    density: Prior,
    *,
    central_tendency: Literal["mean", "median"],
    channel_columns: Collection[str],
    reserved_names: Collection[str],
) -> dict[str, Any]:
    """Normalize a scalar specification without changing a model graph."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("name must be an identifier starting with a letter")
    factor_suffix = contribution_factor_name("")
    if name.endswith((ORIGINAL_SCALE_SUFFIX, factor_suffix)) or {
        name,
        contribution_factor_name(name),
    }.intersection(reserved_names):
        raise ValueError(
            f"Contribution factor name {name!r} is already in use or reserved"
        )
    if (
        isinstance(channels, str)
        or not isinstance(channels, Collection)
        or len(channels) == 0
    ):
        raise ValueError("channels must be a nonempty one-dimensional collection")
    channels = list(channels)
    if any(not isinstance(c, str) for c in channels) or len(set(channels)) != len(
        channels
    ):
        raise ValueError("channels must contain distinct channel names")
    if set(channels).difference(channel_columns):
        raise ValueError("channels contains unknown channel names")
    if quantity not in ("total", "share"):
        raise ValueError("quantity must be 'total' or 'share'")
    if central_tendency not in ("mean", "median"):
        raise ValueError(
            f"central_tendency must be 'mean' or 'median', got {central_tendency!r}"
        )
    if (
        not isinstance(density, Prior)
        or density.dims
        or density.transform
        or not density.centered
    ):
        raise ValueError("density must be a centered scalar Prior without a transform")
    if any(
        not isinstance(v, (int, float, np.number)) or not np.isfinite(v)
        for v in density.parameters.values()
    ):
        raise ValueError("density parameters must be fixed finite scalars")
    distribution = density.pymc_distribution.dist(**density.parameters)
    if distribution.ndim or not distribution.dtype.startswith("float"):
        raise ValueError("density must be a scalar continuous distribution")
    if density.preliz.support != (-np.inf, np.inf):
        raise ValueError("density must have support over the full real line")
    pm.logp(distribution, 1.0).eval()
    return {
        "name": name,
        "channels": channels,
        "quantity": quantity,
        "central_tendency": central_tendency,
        **serialization.serialize_model_config({"density": density}),
    }


def _ordered_training_cells(dataset: xr.Dataset) -> xr.Dataset:
    """Order by dimension names and labels for comparison."""
    return (
        dataset.reset_coords(drop=True)
        .sortby(sorted(dataset.indexes))
        .transpose(*sorted(dataset.dims))
    )


def _clone_at_training_data(mmm: MMM) -> pm.Model:
    """Restore MMM and effect inputs on a model clone."""
    model = clone_model(mmm.model)
    mmm._set_training_data(model)
    return model


def _is_static_numeric_parameter(value: Any, dims: tuple[str, ...]) -> bool:
    """Check that a parameter is fixed and can be reused on new date grids."""
    if hasattr(value, "create_variable"):
        return False
    if type(value) is xr.DataArray:
        parameter_dims = value.dims
        value = value.data
    else:
        # Prior assigns positional array parameters to the trailing dimensions.
        parameter_dims = dims[::-1][: value.ndim] if type(value) is np.ndarray else ()
    if type(value) not in (int, float, np.ndarray) and not isinstance(value, np.number):
        return False
    values = np.asarray(value)
    return (
        values.dtype.kind in "iuf"
        and values.ndim == len(parameter_dims)
        and set(parameter_dims).issubset(dims)
        and Dim.DATE not in parameter_dims
        and bool(np.isfinite(values).all())
    )


@dataclass
class ContributionFactorState:
    """Store factor definitions and the inputs of the training contribution graph."""

    specs: list[dict[str, Any]] = field(default_factory=list)
    mask: xr.DataArray | None = None
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    frozen_graph: list[XTensorVariable] | None = None
    mean_ratio: XTensorVariable | None = None

    def validate_reference(self, mmm: MMM, X: Any, y: Any) -> None:
        """Compare labeled cells before reusing the built model in fit."""
        if not self.specs:
            return
        candidate = to_mmm_dataset(
            X,
            y,
            date_column=mmm.date_column,
            dims=mmm.dims,
            channel_columns=mmm.channel_columns,
            control_columns=mmm.control_columns,
            extra_vars=mmm._effect_extra_vars(X),
            target_column=mmm.target_column,
        )
        built = mmm.xarray_dataset
        if DatasetVar.TARGET in candidate and self.mask is not None:
            # When omitted from fit inputs, effect data comes from the built graph.
            names = [DatasetVar.CHANNEL, DatasetVar.TARGET]
            if mmm.control_columns:
                names.append(DatasetVar.CONTROL)
            names.extend(
                name
                for name in mmm._effect_data_vars()
                if name in candidate and name in built
            )
            target = DatasetVar.TARGET
            # Compare the original targets, including NaNs. Other inputs use
            # the same zero filling as build_model.
            candidate = candidate[names].fillna(0).assign({target: candidate[target]})
            built = built[names].assign({target: built[target].where(self.mask)})
            if _ordered_training_cells(candidate).equals(
                _ordered_training_cells(built)
            ):
                return
        raise ValueError(
            "Contribution factors refer to the original training cells. "
            "Fit on the original data or build a fresh MMM and add new factors."
        )

    def _factor_potential_names(self) -> set[str]:
        """Return the Potential names registered by these factors."""
        return {contribution_factor_name(spec["name"]) for spec in self.specs}

    def validate_prediction(
        self, mmm: MMM, dates: np.ndarray, kwargs: dict[str, Any]
    ) -> None:
        """Keep forecast-specific draws out of requested historical factors."""
        if not self.specs or np.array_equal(dates, mmm.model_coords[Dim.DATE]):
            return

        model = mmm.model

        def names(key: str) -> Collection[str] | None:
            value = kwargs.get(key)
            return (value,) if isinstance(value, str) else value

        sampled = names("sample_vars")
        frozen = names("freeze_vars") or ()
        blockers = {
            model[name]
            for name in (*frozen, *mmm.frozen_deterministics)
            if name in model
        }
        if mmm.idata is not None and "posterior" in mmm.idata:
            # PyMC reuses fitted RV draws unless explicitly asked to resample.
            blockers.update(
                rv
                for rv in model.free_RVs
                if rv.name in mmm.idata.posterior and rv.name not in (sampled or ())
            )
        date_rvs = {
            rv
            for rv in model.free_RVs
            if rv not in blockers
            and Dim.DATE in model.named_vars_to_dims.get(rv.name, ())
        }
        if not date_rvs:
            return

        requested = names("var_names")
        if requested is None:
            requested = sampled
        if requested is None:
            outputs = model.observed_RVs + observed_dependent_deterministics(model)
        else:
            outputs = [model[name] for name in requested if name in model]
        dependencies = set(ancestors(outputs, blockers=blockers)) - blockers
        requested_factors = [
            model[spec["name"]]
            for spec in self.specs
            if model[spec["name"]] in dependencies
        ]
        resampled = date_rvs.intersection(
            ancestors(requested_factors, blockers=blockers)
        )
        if resampled:
            resampled_names = ", ".join(sorted(repr(rv.name) for rv in resampled))
            raise ValueError(
                f"Cannot recompute historical contribution factors with forecast draws "
                f"of {resampled_names} on dates different from training. "
                "Request sales without the factor, read it from the fitted posterior, "
                "or include the saved factor in freeze_vars."
            )

    @contextmanager
    def predicting(self, mmm: MMM) -> Iterator[None]:
        """Hide only PyMC's redundant warning for classified contribution factors."""
        expected = self._factor_potential_names()
        only_factors = (
            bool(expected) and {v.name for v in mmm.model.potentials} == expected
        )
        with warnings.catch_warnings():
            if only_factors:
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        "The effect of Potentials on other parameters is ignored "
                        "during posterior predictive sampling.*"
                    ),
                    category=UserWarning,
                )
            yield

    def _capture_training_inputs(
        self, mmm: MMM, dependencies: Collection[Variable]
    ) -> dict[str, np.ndarray]:
        """Restore training values for new Data dependencies."""
        names = [
            v.name
            for v in mmm.model.data_vars
            if v in dependencies and v.name not in self.inputs
        ]
        if not names:
            return self.inputs
        reference = _clone_at_training_data(mmm)
        return self.inputs | {name: reference[name].get_value() for name in names}

    def _validate_model(self, mmm: MMM) -> None:
        """Check the built attribution graph, allowing spend-independent effects."""
        if resolve_channel_dependent_effects(mmm):
            raise ValueError(
                "Contribution factors do not support spend-dependent MuEffects"
            )
        # The resolver deliberately skips unlocatable custom effects. A factor
        # cannot promise direct attribution for an effect it cannot inspect.
        for effect in mmm.mu_effects:
            try:
                name = effect.contribution_var_name
            except (AttributeError, NotImplementedError) as err:
                raise ValueError(
                    "Contribution factors require inspectable MuEffects"
                ) from err
            if name not in mmm.model.named_vars:
                raise ValueError(
                    "Contribution factors require inspectable MuEffects; "
                    f"contribution node {name!r} was not found"
                )

    def add_contribution_factor(
        self,
        mmm: MMM,
        name: str,
        channels: Collection[str],
        quantity: str,
        density: Prior,
        *,
        central_tendency: Literal["mean", "median"],
    ) -> None:
        """Validate everything before attaching nodes or committing definitions."""
        self._validate_model(mmm)
        spec = _validate_factor_spec(
            name,
            channels,
            quantity,
            density,
            central_tendency=central_tendency,
            channel_columns=mmm.channel_columns,
            reserved_names=set(mmm.model.named_vars)
            | set(mmm.model.coords)
            | {"chain", "draw", "sample"},
        )
        if getattr(mmm, "_target_is_placeholder", False):
            raise ValueError(
                "Contributions require real observed outcomes, not a placeholder target"
            )
        target_scale = mmm.scalers[DatasetVar.TARGET].values
        if not np.all(np.isfinite(target_scale)) or not np.all(target_scale > 0):
            raise ValueError(
                "Original-unit contributions require finite positive target scaling"
            )
        if self.mask is None or not bool(self.mask.any()):
            raise ValueError("Contributions require finite observed training outcomes")
        denominator = float(
            mmm.xarray_dataset[DatasetVar.TARGET].where(self.mask, 0).sum()
        )
        if quantity == "share" and (not np.isfinite(denominator) or denominator <= 0):
            raise ValueError(
                "Shares require a finite positive sum of observed training outcomes"
            )
        self._register_factor(mmm, spec, density, self.mask, denominator)

    @staticmethod
    def _contribution_sources(mmm: MMM) -> list[XTensorVariable]:
        """Select the attribution expressions used on the training grid."""
        channel = mmm.model[Var.CHANNEL_CONTRIBUTION]
        target_scale = mmm.model[Var.TARGET_SCALE]
        if mmm.link == LinkFunction.LOG:
            return [channel, mmm.model[Var.MU], target_scale]
        return [mmm._link_spec.original_scale_transform(channel, target_scale)]

    def _freeze_training_graph(
        self,
        mmm: MMM,
        sources: list[XTensorVariable],
    ) -> tuple[list[XTensorVariable], dict[str, np.ndarray]]:
        """Share the model's RVs and fix Data and dimension lengths at training values."""
        # Effects can read PyMC's dimension lengths directly, outside the Data
        # graph. Use the original coordinates even if a forecast resized the model.
        replacements = {
            length: constant(len(mmm.model_coords[dim]), dtype=length.dtype)
            for dim, length in mmm.model.dim_lengths.items()
            if dim in mmm.model_coords and isinstance(length, SharedVariable)
        }
        inputs = self._capture_training_inputs(mmm, set(ancestors(sources)))
        replacements.update(
            {
                mmm.model[name]: mmm.model[name].type.constant_type(
                    type=mmm.model[name].type, data=value
                )
                for name, value in inputs.items()
            }
        )
        replacements.update({v: v for v in mmm.model.free_RVs})
        frozen = graph_replace(sources, replace=replacements, strict=False)
        return frozen, inputs

    def _mean_ratio(self, mmm: MMM) -> XTensorVariable | None:
        """Get the correction from a standard declarative LogNormal scale."""
        likelihood_prior = mmm.model_config["likelihood"]
        if mmm.link != LinkFunction.LOG or isinstance(
            likelihood_prior, WRAPPER_LIKELIHOODS
        ):
            return mmm._link_spec.mean_ratio_tensor(
                mmm.model, likelihood_prior, mmm.output_var
            )

        unsupported = (
            "LogNormal mean contribution factors require a standard LogNormal Prior "
            "with a centered sigma Prior, fixed numeric parameters that do not vary "
            "by date, and dimensions declared on the MMM. Use a standard sigma "
            "Prior with no transform or the built-in transform='exp', or use "
            "central_tendency='median' if the belief describes the median."
        )
        if (
            type(likelihood_prior) is not Prior
            or likelihood_prior.distribution != "LogNormal"
            or not likelihood_prior.centered
            or likelihood_prior.transform is not None
            or set(likelihood_prior.parameters).difference({"sigma", "tau"})
        ):
            raise ValueError(unsupported)
        prior = likelihood_prior.parameters.get("sigma")
        if type(prior) is Prior:
            dims = prior.dims or ()
            if (
                set(likelihood_prior.parameters) != {"sigma"}
                or not prior.centered
                or prior.transform not in (None, "exp")
                or not set(dims).issubset((Dim.DATE, *mmm.dims))
                or any(
                    not _is_static_numeric_parameter(value, dims)
                    for value in prior.parameters.values()
                )
            ):
                raise ValueError(unsupported)
        elif any(
            hasattr(value, "create_variable")
            or not isinstance(value, (int, float, np.number, np.ndarray, xr.DataArray))
            for value in likelihood_prior.parameters.values()
        ):
            raise ValueError(unsupported)

        # Keep the fixed-scale diagnostic and make sure a variable of the same
        # name did not come from an unrelated effect.
        sigma_name = f"{mmm.output_var}_sigma"
        if sigma_name not in mmm.model:
            raise ValueError(
                "LogNormal mean contribution factors require a modeled likelihood "
                "scale. Give sigma a prior or use central_tendency='median' if the "
                "belief describes the median."
            )
        likelihood = mmm.model[mmm.output_var].owner
        sigma = mmm.model[sigma_name]
        if (
            likelihood is None
            or not isinstance(likelihood.op, XRV)
            or sigma is not likelihood.op.dist_params(likelihood)[-1]
        ):
            raise ValueError(
                f"'{sigma.name}' must be the modeled scale of the sales "
                "likelihood for mean contributions. Give sigma a prior "
                "or use central_tendency='median'."
            )
        if type(prior) is not Prior:
            raise ValueError(unsupported)
        mean_ratio = mmm._link_spec.mean_ratio_tensor(
            mmm.model, likelihood_prior, mmm.output_var
        )
        if prior.transform is None and sigma in mmm.model.free_RVs:
            return mean_ratio
        if prior.transform == "exp" and f"{sigma.name}_raw" in mmm.model:
            raw = mmm.model[f"{sigma.name}_raw"]
            transformed = sigma.owner.inputs[0].owner
            # User-registered transforms can override even the built-in name.
            if (
                raw in mmm.model.free_RVs
                and transformed is not None
                and transformed.op == exp(raw).owner.op
                and transformed.inputs == [raw]
            ):
                return mean_ratio
        raise ValueError(unsupported)

    def _register_factor(
        self,
        mmm: MMM,
        spec: dict[str, Any],
        density: Prior,
        mask: xr.DataArray,
        denominator: float,
    ) -> None:
        """Register one scalar aggregate and differentiable log-density factor."""
        sources, inputs = self.frozen_graph, self.inputs
        mean_ratio = self.mean_ratio
        if spec["central_tendency"] == "mean" and mean_ratio is None:
            mean_ratio = self._mean_ratio(mmm)
        if sources is None:
            sources, inputs = self._freeze_training_graph(
                mmm, self._contribution_sources(mmm)
            )
        indices = pd.Index(mmm.model_coords[Dim.CHANNEL]).get_indexer(spec["channels"])
        contribution = sources[0].isel(channel=indices)
        if mmm.link == LinkFunction.LOG:
            _, mu, target_scale = sources
            contribution = mmm._link_spec.channel_incremental_contribution(
                mu, contribution.sum(dim=Dim.CHANNEL), target_scale
            )
        if spec["central_tendency"] == "mean" and mean_ratio is not None:
            contribution = contribution * mean_ratio
        total = contribution.where(as_xtensor(mask), 0).sum()
        value = total / denominator if spec["quantity"] == "share" else total
        # TODO: When https://github.com/pymc-devs/pymc/issues/8506 is resolved,
        # reassess both steps against the supported PyMC API. We substitute value
        # variables for RVs and explicitly lower the XTensor logp before registering
        # the Potential because conditional_logp does not lower it for gradients.
        # Remove or replace either step only after verifying that the contribution
        # factor's log density and gradient match the current implementation.
        # If upstream closes the issue without a usable replacement, keep the
        # workaround and document why.
        value_aggregate = mmm.model.replace_rvs_by_values([value])[0]
        logp = rewrite_graph(
            pm.logp(
                density.pymc_distribution.dist(**density.parameters),
                value_aggregate.values,
            ),
            include=("lower_xtensor",),
        )
        with mmm.model:
            pmd.Deterministic(spec["name"], value)
            pm.Potential(contribution_factor_name(spec["name"]), logp)
        self.inputs = inputs
        self.frozen_graph = sources
        self.mean_ratio = mean_ratio
        self.specs.append(spec)

    def to_attrs(self) -> dict[str, str]:
        """Store factor definitions as model metadata."""
        if not self.specs:
            return {}
        return {
            Attr.CONTRIBUTION_FACTORS: json.dumps(
                {Attr.VERSION: 1, "specs": self.specs}
            )
        }

    @staticmethod
    def specs_from_idata(idata: xr.DataTree) -> list[dict[str, Any]]:
        """Read factor definitions from model metadata."""
        if Attr.CONTRIBUTION_FACTORS not in idata.attrs:
            return []
        metadata = json.loads(idata.attrs[Attr.CONTRIBUTION_FACTORS])
        if metadata.get(Attr.VERSION) != 1:
            raise ValueError("Unsupported contribution-factor serialization version")
        return metadata["specs"]

    def replay(self, mmm: MMM, specs: list[dict[str, Any]]) -> None:
        """Recreate each saved factor using the same validation as a new factor."""
        for spec in specs:
            density = serialization.deserialize_model_config(
                {"density": spec["density"]}
            )["density"]
            self.add_contribution_factor(
                mmm,
                spec["name"],
                spec["channels"],
                spec["quantity"],
                density,
                central_tendency=spec["central_tendency"],
            )

    def sample(self, mmm: MMM, *, prior_predictive: bool, **kwargs: Any) -> xr.DataTree:
        """Sample the historical effective prior and optionally simulate sales."""
        config = self._sampling_config(mmm, kwargs)
        self._validate_sampling_model(mmm.model)
        frozen = freeze_dims_and_data(_clone_at_training_data(mmm))
        predictive_parameters = (
            self._predictive_parameters(frozen, mmm.output_var, config)
            if prior_predictive
            else None
        )
        with self._without_sales_likelihood(frozen, mmm.output_var):
            result = pm.sample(**config)
        if predictive_parameters is not None:
            result["prior_predictive"] = self._sample_prior_predictive(
                mmm, frozen, result, predictive_parameters, config
            )
        return self._package_prior_result(result)

    @staticmethod
    def _sampling_config(mmm: MMM, overrides: dict[str, Any]) -> dict[str, Any]:
        """Merge sampler settings and check the model and output options."""
        config = {**mmm.sampler_config, **overrides}
        if "model" in config or config.get("return_inferencedata") is False:
            raise ValueError(
                "sample_effective_prior controls its model and requires inference-data output"
            )
        return config

    def _validate_sampling_model(self, model: pm.Model) -> None:
        """Check that only the expected Potentials and likelihood are present."""
        if {v.name for v in model.potentials} != self._factor_potential_names() or len(
            model.observed_RVs
        ) != 1:
            raise ValueError(
                "Effective-prior sampling requires only contribution factors "
                "and the sales likelihood; additional likelihoods/Potentials are unsupported"
            )

    @staticmethod
    def _predictive_parameters(
        model: pm.Model, output_var: str, config: dict[str, Any]
    ) -> list[str]:
        """Find the likelihood parameters and check that sampling will include them."""
        dependencies = set(ancestors([model[output_var]]))
        predictive_parameters = [rv.name for rv in model.free_RVs if rv in dependencies]
        if (var_names := config.get("var_names")) is not None:
            missing = set(predictive_parameters).difference(var_names)
            if missing:
                raise ValueError(
                    "Effective prior predictive sampling requires draws for "
                    f"{sorted(missing)}. Include them in var_names or set "
                    "prior_predictive=False."
                )
        return predictive_parameters

    @staticmethod
    def _without_sales_likelihood(model: pm.Model, output_var: str) -> pm.Model:
        """Remove the sales observation and Deterministics that need its draws."""
        fgraph, memo = fgraph_from_model(model)
        sales = memo[model[output_var]]
        sales_outputs = {sales}
        sales_outputs.update(
            memo[det] for det in model.deterministics if sales in ancestors([memo[det]])
        )
        for index in reversed(range(len(fgraph.outputs))):
            if fgraph.outputs[index] in sales_outputs:
                fgraph.remove_output(index)
        sampling_model = model_from_fgraph(fgraph, mutate_fgraph=True)
        if sampling_model.observed_RVs:
            raise ValueError(
                "Effective-prior sampling must not retain observed likelihoods"
            )
        return sampling_model

    def _sample_prior_predictive(
        self,
        mmm: MMM,
        model: pm.Model,
        result: xr.DataTree,
        predictive_parameters: list[str],
        config: dict[str, Any],
    ) -> xr.Dataset:
        """Simulate sales in the model's scaled units from the frozen likelihood."""
        # All free RVs in the likelihood graph must come from the MCMC trace.
        # Draw new observation noise from the frozen historical likelihood.
        with self.predicting(mmm):
            return pm.sample_posterior_predictive(
                result,
                model=model,
                sample_vars=[mmm.output_var],
                freeze_vars=predictive_parameters,
                random_seed=get_random_generator(config.get("random_seed")),
                progressbar=config.get("progressbar", True),
            ).posterior_predictive.dataset

    @staticmethod
    def _package_prior_result(result: xr.DataTree) -> xr.DataTree:
        """Label MCMC draws and diagnostics as effective-prior groups."""
        result["prior"] = result.posterior.dataset
        result = result.drop_nodes("posterior")
        if "sample_stats" in result:
            result["sample_stats_prior"] = result.sample_stats.dataset
            result = result.drop_nodes("sample_stats")
        result.attrs[Attr.SAMPLING_TARGET] = (
            "parameter priors multiplied by historical contribution factors"
        )
        return result
