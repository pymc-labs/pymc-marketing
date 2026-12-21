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
from pymc.model.fgraph import clone_model
from pymc.model.transform.optimization import freeze_dims_and_data
from pymc.util import get_random_generator
from pymc_extras.prior import Prior
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting import rewrite_graph
from pytensor.graph.traversal import ancestors
from pytensor.xtensor import as_xtensor

from pymc_marketing.mmm.data_conversion import to_mmm_dataset
from pymc_marketing.mmm.link import LinkFunction
from pymc_marketing.mmm.spend_reach import resolve_channel_dependent_effects
from pymc_marketing.names.mmm import (
    CONTRIBUTION_FACTOR_SUFFIX,
    ORIGINAL_SCALE_SUFFIX,
    Attr,
    DatasetVar,
    Dim,
    Group,
    Var,
    contribution_factor_name,
)
from pymc_marketing.serialization import serialization

if TYPE_CHECKING:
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
    if name.endswith((ORIGINAL_SCALE_SUFFIX, CONTRIBUTION_FACTOR_SUFFIX)) or {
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
    mmm._set_xarray_data(mmm.xarray_dataset, model=model)
    for effect in mmm.mu_effects:
        effect.set_data(mmm, model, mmm.xarray_dataset)
    return model


@dataclass
class ContributionFactorState:
    """Store factor definitions and the inputs of the training contribution graph."""

    specs: list[dict[str, Any]] = field(default_factory=list)
    mask: xr.DataArray | None = None
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    frozen_graph: list[XTensorVariable] | None = None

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
        self, mmm: MMM, sources: list[XTensorVariable]
    ) -> dict[str, np.ndarray]:
        """Copy only mutable ancestors of the contribution graph."""
        dependencies = set(ancestors(sources))
        dataset = mmm.xarray_dataset
        historical = {
            Var.CHANNEL_DATA: dataset[DatasetVar.CHANNEL],
            Var.TARGET_DATA: dataset[DatasetVar.TARGET],
            **mmm.get_scales_as_xarray(),
        }
        if mmm.control_columns:
            historical[Var.CONTROL_DATA] = dataset[DatasetVar.CONTROL]
        if (
            mmm.yearly_seasonality is not None
            and mmm.model[Var.DAYOFYEAR] in dependencies
        ):
            historical[Var.DAYOFYEAR] = dataset[Dim.DATE].dt.dayofyear
        if mmm.time_varying_intercept or mmm.time_varying_media:
            historical[Var.TIME_INDEX] = mmm._time_index
        reference = mmm.model
        if mmm.link == LinkFunction.LOG and mmm.mu_effects:
            reference = _clone_at_training_data(mmm)
        return {
            v.name: np.array(
                historical[v.name]
                if v.name in historical
                else reference[v.name].get_value(borrow=True),
                dtype=v.dtype,
                copy=True,
            )
            for v in mmm.model.data_vars
            if v in dependencies
        }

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

    def _freeze_training_contribution_graph(
        self, mmm: MMM
    ) -> tuple[list[XTensorVariable], dict[str, np.ndarray]]:
        """Share the model's RVs and fix Data at training values."""
        channel = mmm.model[Var.CHANNEL_CONTRIBUTION]
        target_scale = mmm.model[Var.TARGET_SCALE]
        if mmm.link == LinkFunction.LOG:
            sources = [channel, mmm.model[Var.MU], target_scale]
        else:
            sources = [mmm._link_spec.original_scale_transform(channel, target_scale)]
        inputs = self._capture_training_inputs(mmm, sources)
        replacements = {
            mmm.model[k]: mmm.model[k].type.constant_type(
                type=mmm.model[k].type, data=v
            )
            for k, v in inputs.items()
        }
        replacements.update({v: v for v in mmm.model.free_RVs})
        frozen = graph_replace(sources, replace=replacements, strict=False)
        return frozen, inputs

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
        if sources is None:
            sources, inputs = self._freeze_training_contribution_graph(mmm)
        indices = pd.Index(mmm.model_coords[Dim.CHANNEL]).get_indexer(spec["channels"])
        contribution = sources[0].isel(channel=indices)
        if mmm.link == LinkFunction.LOG:
            _, mu, target_scale = sources
            contribution = mmm._link_spec.channel_incremental_contribution(
                mu, contribution.sum(dim=Dim.CHANNEL), target_scale
            )
            if spec["central_tendency"] == "mean":
                mean_ratio = mmm._link_spec.mean_ratio_tensor(
                    mmm.model, mmm.model_config["likelihood"], mmm.output_var
                )
                if mean_ratio is not None:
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

    def attach_mask(self, idata: xr.DataTree) -> None:
        """Store missingness independently of zero-filled targets."""
        if self.specs:
            idata[Group.CONTRIBUTION_FACTOR_DATA] = xr.Dataset(
                {Var.OBSERVED_MASK: self.mask}
            )
        elif Group.CONTRIBUTION_FACTOR_DATA in idata.children:
            del idata[Group.CONTRIBUTION_FACTOR_DATA]

    @classmethod
    def from_idata(cls, idata: xr.DataTree) -> ContributionFactorState:
        """Read the definitions and training mask required to recreate factors."""
        metadata = json.loads(idata.attrs.get(Attr.CONTRIBUTION_FACTORS, "{}"))
        if metadata and metadata.get(Attr.VERSION) != 1:
            raise ValueError("Unsupported contribution-factor serialization version")
        specs = metadata.get("specs", [])
        if not specs:
            return cls()

        group_name = Group.CONTRIBUTION_FACTOR_DATA
        mask_name = Var.OBSERVED_MASK
        if group_name not in idata.children:
            missing = f"the {group_name!r} group"
        elif mask_name not in idata[group_name].data_vars:
            missing = f"the {mask_name!r} variable in the {group_name!r} group"
        else:
            return cls(specs=specs, mask=idata[group_name][mask_name])
        raise ValueError(
            f"Cannot restore contribution factors without {missing}. "
            f"Re-save the model including the {group_name!r} group, or omit groups=."
        )

    def restore_training_target(self, dataset: xr.Dataset) -> xr.Dataset:
        """Apply the original target missingness and label order before building."""
        if self.mask is None:
            return dataset
        mask = self.mask
        target = dataset[DatasetVar.TARGET]
        if (
            mask.dtype != bool
            or set(mask.dims) != set(target.dims)
            or any(
                not mask.indexes[dim]
                .sort_values()
                .equals(target.indexes[dim].sort_values())
                for dim in mask.dims
            )
        ):
            raise ValueError(
                "The contribution-factor mask must match the training target"
            )
        dataset = dataset.sel({dim: mask.indexes[dim] for dim in mask.dims})
        return dataset.assign(
            {DatasetVar.TARGET: dataset[DatasetVar.TARGET].where(mask)}
        )

    def replay(self, mmm: MMM) -> None:
        """Recreate each saved factor using the same validation as a new factor."""
        for spec in self.specs:
            # Earlier version-1 records stored the density under "prior".
            density_spec = spec["density"] if "density" in spec else spec["prior"]
            density = serialization.deserialize_model_config({"density": density_spec})[
                "density"
            ]
            mmm._contribution_factors.add_contribution_factor(
                mmm,
                spec["name"],
                spec["channels"],
                spec["quantity"],
                density,
                central_tendency=spec.get("central_tendency", "mean"),
            )

    def sample(self, mmm: MMM, *, prior_predictive: bool, **kwargs: Any) -> xr.DataTree:
        """Sample the historical effective prior and optionally simulate sales."""
        config = self._sampling_config(mmm, kwargs)
        self._validate_sampling_model(mmm.model)
        frozen = self._frozen_historical_model(mmm)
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

    def _frozen_historical_model(self, mmm: MMM) -> pm.Model:
        """Clone the model and fix its mutable inputs at training values."""
        # Reset standard MMM inputs on a clone. User-added RVs, Data, and
        # Deterministics remain intact; fitted results and configuration are shared
        # read-only, with no rebuild or deep copy of the MMM needed.
        sampling_copy = _clone_at_training_data(mmm)
        fixed_inputs = {
            name: scale.to_numpy() for name, scale in mmm.get_scales_as_xarray().items()
        }
        if mmm.time_varying_intercept or mmm.time_varying_media:
            fixed_inputs[Var.TIME_INDEX] = mmm._time_index.to_numpy()
        pm.set_data({**fixed_inputs, **self.inputs}, model=sampling_copy)
        return freeze_dims_and_data(sampling_copy)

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
        """Replace the sales observation with a constant on the historical grid."""
        output = model[output_var]
        fixed = output.type.constant_type(
            type=output.type,
            data=np.zeros(
                tuple(len(model.coords[d]) for d in output.dims), dtype=output.dtype
            ),
        )
        sampling_model = pm.do(
            model, {output_var: fixed}, make_interventions_shared=False
        )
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
        """Simulate sales from the frozen likelihood and return original units."""
        # All free RVs in the likelihood graph must come from the MCMC trace.
        # Draw new observation noise from the frozen historical likelihood.
        with self.predicting(mmm):
            predictive = pm.sample_posterior_predictive(
                result,
                model=model,
                sample_vars=[mmm.output_var],
                freeze_vars=predictive_parameters,
                random_seed=get_random_generator(config.get("random_seed")),
                progressbar=config.get("progressbar", True),
            ).posterior_predictive.dataset
        return predictive * mmm.scalers[DatasetVar.TARGET]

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
