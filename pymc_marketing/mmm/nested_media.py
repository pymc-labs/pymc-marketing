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
"""Media effect of one channel whose spend is split across campaigns of different efficiency."""

import json
import warnings
from copy import deepcopy
from typing import Any, cast

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor
import pytensor.xtensor as ptx
import xarray as xr
from pydantic import InstanceOf, model_validator
from pymc_extras.prior import Censored, Prior, Scaled
from pytensor.xtensor.type import XTensorVariable, as_xtensor

from pymc_marketing.mmm.additive_effect import DataVarMuEffect, Model
from pymc_marketing.mmm.components.saturation import SaturationTransformation
from pymc_marketing.mmm.lift_test import add_saturation_observations
from pymc_marketing.names import Key
from pymc_marketing.names.mmm import Dim, Var, effect_contribution_name
from pymc_marketing.serialization import serialization
from pymc_marketing.special_priors import (
    GroupedZeroSumTransform,
    SpecialPrior,
    WeightedReflection,
)


def level(spend: xr.DataArray) -> xr.DataArray:
    """Return the spend-weighted mean spend over the dates, where a unit of spend typically sits; 0 without spend."""
    spend = spend.astype(float)
    total = spend.sum(Dim.DATE)
    return (spend**2).sum(Dim.DATE) / total.where(total > 0, 1)


def keep_dims(prior: Any, dims: tuple[str, ...]) -> None:
    """Drop every dim not in ``dims`` from a prior and from the priors inside it, in place.

    Raises when a prior holds values along a dropped dim, such as a sigma per channel: those cannot move.
    """
    if isinstance(prior, Censored):
        keep_dims(prior.distribution, dims)
    if isinstance(prior, Scaled):
        keep_dims(prior.dist, dims)
    if not isinstance(prior, Prior | SpecialPrior):
        return
    parameters = prior.parameters
    for parameter in parameters.values():
        keep_dims(parameter, dims)
    if prior.dims is not None:
        own = (prior.dims,) if isinstance(prior.dims, str) else prior.dims
        dropped = [d for d in own if d not in dims]
        if dropped and any(np.ndim(v) > 0 for v in parameters.values()):
            # such as a sigma per channel, which has no entry for the split channel
            raise ValueError(
                f"the saturation priors hold values along {dropped}, which the campaigns cannot take: "
                "pass saturation="
            )
        prior.dims = tuple(d for d in own if d in dims)


class NestedMediaEffect(DataVarMuEffect):
    r"""Contribution of one channel's campaigns, each with its own efficiency, pooled towards the channel.

    .. warning::

        Experimental: the API and the model may change.

    "Campaign" stands for any split of one channel: ad set, creative, publisher.
    In week :math:`t` campaign :math:`c` contributes :math:`w_{ct} \, m_c \, S(x_{ct} / (w_{ct} L))`, where
    :math:`x_{ct}` is its spend, :math:`S` the saturation curve the campaigns share and :math:`L` the channel's level.
    The level :math:`\sum_t x_t^2 / \sum_t x_t` is a spend-weighted mean spend over the dates, of a campaign or of the
    channel's total, in each of the model's dims (such as geo).
    The weight :math:`w_{ct} = \text{level}_c \, s_{ct} / \sum_k \text{level}_k \, s_{kt}` is the campaign's share of
    the channel's audience that week, where :math:`s_{ct}` is 1 when the campaign runs, that is spends, and 0 when it
    does not.
    The weights of a week sum to one, so campaigns running together share one channel ceiling instead of adding
    theirs, and a campaign running alone reaches all of it, times its multiplier.
    Each campaign's curve is the channel's curve at its weight: its shape is built, not learned.
    Which campaigns run is data, from the spend; missing spend counts as not running.
    In a week where no campaign runs, such as the budget optimizer's horizon, every campaign counts as running, with
    its reference weight :math:`\text{level}_c / \sum_k \text{level}_k`.
    The multiplier :math:`m_c = e^{d_c} / \sum_k r_k e^{d_k}` has a mean of one weighted by :math:`r`, the campaigns'
    shares of the levels summed over the model's dims.
    The deviations :math:`d` sum to zero weighted by :math:`r`, with the pooling scale ``sigma``: where the data say
    nothing, :math:`m_c = 1` and every campaign has the channel's efficiency.
    The zero sum leaves the largest campaign the least room: its deviation's prior sd is
    :math:`\sigma \sqrt{1 - r_c^2 / \sum_k r_k^2}`, about :math:`0.3 \sigma` at a 70/20/10 split.
    With the model's dims the multipliers are shared and normalised over the pooled shares, so within one geo the
    campaigns' weighted mean multiplier, and the channel's ceiling, need not be one.
    The curve's input is the spend over the channel's level, 1 at its spend-weighted mean spend, not over its maximum
    as for ``channel_columns``, so priors taken from a channel-level fit sit on another scale.
    The bounds and the interior optimum above need a concave saturation curve, such as Michaelis-Menten.

    Which campaigns run is the flight plan: the weights depend on it, not on how the spend is split, so for a given
    plan the channel's response rises with every campaign's spend.
    The budget optimizer scores every campaign as running, so its allocation is scored as the model predicts it when
    every campaign gets some spend: give it floors, such as half of each campaign's reference share of the channel
    budget; a campaign whose reference share is 0 in a geo, because it never ran there, gets no response there.
    The budget optimizer spreads each campaign's budget evenly over the window, with every campaign running every
    week; ``budget_distribution_over_period`` applies to ``channel_columns`` only.
    A campaign the optimizer leaves at zero does not run when the plan is predicted, so the others take its audience
    and the prediction differs from the optimizer's score; floors keep the two aligned.
    The campaigns are those of the training data: spend on a campaign, or in a geo, where it never ran raises, and a
    new campaign needs a refit.
    Any spend counts as running, so a trickle of spend takes audience from the campaigns running with it: set spend
    that does not mean a campaign ran to zero.
    Starting a weak campaign takes audience from the others, so a campaign's contribution is its part of the
    channel's response, not what the channel would lose without it.
    In a budget optimization window over training dates, which campaigns run is the observed flighting, so the
    optimizer's spend on a campaign in weeks it did not run is wasted: optimize a window after the training data.
    A warning says so; it does not fire when the window is the whole training period.
    The spend enters the curve as it is: the effect has no adstock.
    ``mmm.add_original_scale_contribution_variable(["<prefix>_child_contribution"])`` adds the campaigns'
    contributions in the target's units.

    Parameters
    ----------
    spend : str
        The spend, a variable of the dataset over (date, the model's dims, ``child_dim``).
    child_dim : str
        The dim of the campaigns. Each effect needs its own.
    covariates : str, optional
        A table of the dataset over ``child_dim`` and the dims of ``gamma``, whose columns shift the deviations; it
        needs ``gamma``.
        Tables of two effects may share a covariate dim only with the same labels: otherwise the build raises.
        New data with ``include_last_observations=True`` must keep the training table.
    gamma : Prior, optional
        Prior of the covariate coefficients, over the covariate dim; it needs ``covariates``.
    saturation : SaturationTransformation, optional
        The curve the campaigns share. Its priors default to the model's dims, and may not have others.
        By default the MMM's saturation, its priors without the channels' dim, which raises if they hold values along
        it; they were set for spend over its maximum, while the curve here takes spend over its level.
    prefix : str
        Prefix of the effect's variables.
    sigma : Prior
        Prior of the pooling scale of the deviations.
    lift_tests : pandas.DataFrame, optional
        Lift tests of single campaigns, in original units, as ``add_saturation_observations`` takes them.
        A test changes a running campaign's spend, so ``x`` and ``x + delta_x`` are positive: a test that switches
        the campaign on or off also changes which campaigns run, and measures something else.
        Lift tests are read at the reference weight, so they suit a test run while every campaign was running.
    """

    spend: str
    child_dim: str
    covariates: str | None = None
    gamma: InstanceOf[Prior] | None = None
    saturation: InstanceOf[SaturationTransformation] | None = None
    prefix: str = "nested_media"
    sigma: InstanceOf[Prior] = Prior("HalfNormal", sigma=0.5)
    lift_tests: InstanceOf[pd.DataFrame] | None = None

    @model_validator(mode="before")
    @classmethod
    def _data_vars(cls, data: Any) -> Any:
        """Read the dataset's spend and covariates, as DataVarMuEffect does its data_vars."""
        if isinstance(data, dict):
            names = [data.get("spend"), data.get("covariates")]
            data = {**data, "data_vars": [name for name in names if name is not None]}
        return data

    @model_validator(mode="after")
    def _covariates_with_gamma(self) -> "NestedMediaEffect":
        if (self.covariates is None) != (self.gamma is None):
            raise ValueError("covariates and gamma go together")
        return self

    def model_post_init(self, context: Any, /) -> None:
        """Warn that the effect is experimental."""
        super().model_post_init(context)
        warnings.warn(
            "NestedMediaEffect is experimental and its API may change; use with caution.",
            UserWarning,
            stacklevel=2,
        )

    def create_data(self, mmm: Model) -> None:
        """Register the spend, which campaigns run, and the levels and weights derived from them."""
        # spend and covariates may have been renamed since validation
        self.data_vars = [n for n in (self.spend, self.covariates) if n is not None]
        raw = getattr(mmm, "X", None)  # before the MMM fills missing values with zeros
        if isinstance(raw, xr.Dataset):
            if np.isinf(raw[self.spend]).any():
                raise ValueError(f"{self.spend!r} holds infinite values")
            if self.covariates is not None and raw[self.covariates].isnull().any():
                raise ValueError(
                    f"{self.covariates!r} misses values: a {self.child_dim} without a row, or a covariate "
                    "dim shared with another table under other labels"
                )
        if self.gamma is not None:  # with covariates
            gamma_dims = self.gamma.dims or ()
            if set(mmm.xarray_dataset[self.covariates].dims) != {
                self.child_dim,
                *gamma_dims,
            }:
                raise ValueError(
                    f"{self.covariates!r} must have the dims {self.child_dim!r} and gamma's, {gamma_dims}"
                )
        # float, so that prediction and the budget optimizer can set float values
        for name in self.data_vars:
            values = mmm.xarray_dataset[name].astype(pytensor.config.floatX)
            pmd.Data(name, values, dims=values.dims)
        super().create_data(mmm)
        spend = mmm.xarray_dataset[self.spend].astype(pytensor.config.floatX)
        if (
            set(spend.dims) != {Dim.DATE, *mmm.dims, self.child_dim}
            or (spend < 0).any()
            or (spend.sum([Dim.DATE, self.child_dim]) == 0).any()
        ):
            raise ValueError(
                f"{self.spend!r} must be non-negative over ({Dim.DATE!r}, *{mmm.dims}, {self.child_dim!r}), "
                f"with spend in every {mmm.dims}"
            )
        campaign_level = level(spend)
        pooled = campaign_level.sum(list(mmm.dims))
        if (pooled == 0).any():
            warnings.warn(
                f"{self.child_dim} {pooled[self.child_dim].values[(pooled == 0).values].tolist()} never spend "
                "in the training data: they get no weight, and their multipliers follow the prior",
                UserWarning,
                stacklevel=2,
            )
        dims = mmm.model.named_vars_to_dims[self.spend]
        for name, value in {
            "level": campaign_level,
            "channel_level": level(spend.sum(self.child_dim)),
            "share": pooled / pooled.sum(),
            "live": (spend > 0).astype(float).transpose(*dims),
            # every campaign running: the reference mix
            "reference_weight": campaign_level / campaign_level.sum(self.child_dim),
        }.items():
            pmd.Data(f"{self.prefix}_{name}", value, dims=value.dims)

    def set_data(self, mmm: Model, model: pm.Model, X: xr.Dataset) -> None:
        """Update the spend and which campaigns run, from it."""
        if self.covariates in X.data_vars and X[self.covariates].isnull().any():
            raise ValueError(f"{self.covariates!r} misses values")
        training = mmm.xarray_dataset.indexes[Dim.DATE]
        if (
            self.spend in X.data_vars
        ):  # missing spend counts as not running, as in training
            X = X.assign({self.spend: X[self.spend].fillna(0)})
        if (
            self.spend not in X.data_vars
        ):  # the spend is unchanged, so is which campaigns run
            if not X.indexes[Dim.DATE].equals(training):
                raise ValueError(
                    f"X covers other dates than the training data, so it needs {self.spend!r}"
                )
        elif not (np.isfinite(X[self.spend]).all() and (X[self.spend] >= 0).all()):
            raise ValueError(f"{self.spend!r} must be finite and non-negative")
        elif ((X[self.spend] > 0) & (level(mmm.xarray_dataset[self.spend]) == 0)).any():
            raise ValueError(
                f"{self.spend!r} has spend where a {self.child_dim} never ran in the training data"
            )
        else:
            # an optimization window opens with the carry-in: the training dates its adstock starts from
            carry_in = getattr(mmm, "effective_carryover_lags", lambda: 0)()
            overlap = X.indexes[Dim.DATE][carry_in:].intersection(training)
            running = X[self.spend].sel({Dim.DATE: overlap}) > 0
            if (
                not X.indexes[Dim.DATE].equals(training)
                and (running.any(self.child_dim) & ~running.all(self.child_dim)).any()
            ):
                warnings.warn(
                    f"X covers training dates on which some {self.child_dim} did not run: a budget "
                    "optimization over them keeps that, so its spend on those weeks is wasted",
                    UserWarning,
                    stacklevel=2,
                )
        super().set_data(mmm, model, X)
        pm.set_data(
            {f"{self.prefix}_live": (model[self.spend].get_value() > 0).astype(float)},
            model=model,
        )

    def weights(self, model: pm.Model) -> XTensorVariable:
        """Return each campaign's weekly share of the channel's audience; every campaign's when none runs.

        The weights depend on the data only, so the model computes them without storing them in the trace;
        ``effect.weights(mmm.model).values.eval()`` evaluates them.
        """
        p = self.prefix
        covered = model[f"{p}_level"] * model[f"{p}_live"]
        total = covered.sum(self.child_dim)
        return ptx.math.where(
            total > 0,
            covered / ptx.math.where(total > 0, total, 1),
            model[f"{p}_reference_weight"],
        ).transpose(*model.named_vars_to_dims[self.spend])

    def create_effect(self, mmm: Model) -> XTensorVariable:
        """Create the campaign multipliers and contributions, and return the channel's contribution."""
        model, p = mmm.model, self.prefix
        share = model[f"{p}_share"]
        n = len(model.coords[self.child_dim])
        if n == 1:  # one campaign: no deviation, so its multiplier is 1
            deviation = as_xtensor(
                np.zeros(1, dtype=share.dtype), dims=(self.child_dim,)
            )
        else:  # deviations that sum to zero weighted by level share
            free_dim = f"{p}_deviation_free"
            model.add_coord(free_dim, range(n - 1))
            raw = Prior(
                "Normal",
                mu=0,
                sigma=self.sigma.create_variable(f"{p}_sigma", xdist=True),
                centered=False,
                dims=(free_dim,),
            ).create_variable(f"{p}_deviation_raw", xdist=True)
            grouped = GroupedZeroSumTransform(
                self.child_dim, free_dim, np.zeros(n, dtype=int)
            )
            deviation = WeightedReflection(grouped, share.get_value())(
                grouped.backward(raw)
            )
        deviation = pmd.Deterministic(f"{p}_deviation", deviation)
        if self.gamma is not None:
            covariates = model[self.covariates]
            deviation = deviation + (
                covariates * self.gamma.create_variable(f"{p}_gamma", xdist=True)
            ).sum([d for d in covariates.dims if d != self.child_dim])
        # the multipliers have a mean of one weighted by level share
        multiplier = pmd.Deterministic(
            f"{p}_multiplier",
            pmd.math.exp(
                deviation
                - pmd.math.logsumexp(
                    pmd.math.log(share) + deviation, dim=self.child_dim
                )
            ),
        )
        if self.saturation is not None:
            saturation = self.saturation.with_default_prior_dims(tuple(mmm.dims))
        else:  # the MMM's, its priors without the channels' dim
            saturation = deepcopy(
                cast(SaturationTransformation, getattr(mmm, "saturation", None))
            )
            for prior in saturation.function_priors.values():
                keep_dims(prior, tuple(mmm.dims))
        saturation.prefix = f"{p}_saturation"
        other: set[str] = set()  # a prior's dims cover those of the priors inside it
        for prior in saturation.function_priors.values():
            prior_dims = getattr(prior, "dims", None) or ()
            other |= {prior_dims} if isinstance(prior_dims, str) else set(prior_dims)
        other -= set(mmm.dims)
        # also a prior type whose dims cannot be dropped, such as MaskedPrior
        if other:
            raise ValueError(
                f"the saturation priors may only have the model's dims {mmm.dims}, got {sorted(other)}: "
                "pass saturation= with priors over them"
            )
        weight = self.weights(model)
        channel_level = model[f"{p}_channel_level"]
        axis = ptx.math.where(weight > 0, weight * channel_level, 1.0)
        contribution = pmd.Deterministic(
            f"{p}_child_contribution",
            weight
            * multiplier
            * saturation.apply(model[self.spend] / axis, core_dim=Dim.DATE),
        )
        if self.lift_tests is not None:
            lift, ran = self.lift_tests, level(mmm.xarray_dataset[self.spend])
            at_test = ran.sel({d: xr.DataArray(lift[d].to_numpy()) for d in ran.dims})
            if (at_test == 0).any() or not (
                (lift["x"] > 0) & (lift["x"] + lift["delta_x"] > 0)
            ).all():
                raise ValueError(
                    f"lift tests must keep a {self.child_dim} that ran there running: x and x + delta_x positive"
                )

            add_saturation_observations(
                self.lift_tests,
                variable_mapping={
                    **saturation.variable_mapping,
                    "weight": f"{p}_reference_weight",
                    "channel_level": f"{p}_channel_level",
                    "multiplier": f"{p}_multiplier",
                    "scale": Var.TARGET_SCALE,
                },
                saturation_function=lambda x, weight, channel_level, multiplier, scale, **params: (
                    scale
                    * weight
                    * multiplier
                    * saturation.function(x / (weight * channel_level), **params)
                ),
                name=f"{p}_lift_measurements",
            )
        return pmd.Deterministic(
            effect_contribution_name(p), contribution.sum(self.child_dim)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the effect."""
        return {
            **self.model_dump(
                mode="json",
                include={"spend", "child_dim", "covariates", "prefix"},
            ),
            "saturation": self.saturation and self.saturation.to_dict(),
            "sigma": self.sigma.to_dict(),
            "gamma": self.gamma and self.gamma.to_dict(),
            "lift_tests": None
            if self.lift_tests is None
            else {
                **json.loads(
                    self.lift_tests.to_json(
                        orient="split",
                        index=False,
                        date_format="iso",
                        double_precision=15,
                    )
                ),
                "dtypes": self.lift_tests.dtypes.astype(str).to_dict(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NestedMediaEffect":
        """Rebuild the effect from :meth:`to_dict`."""
        from pymc_extras.deserialize import deserialize

        work = {k: v for k, v in data.items() if k != Key.TYPE}
        return cls(
            **{
                **work,
                "saturation": (saturation := work["saturation"])
                and serialization.deserialize(saturation),
                "sigma": deserialize(work["sigma"]),
                "gamma": work["gamma"] and deserialize(work["gamma"]),
                "lift_tests": (lift := work["lift_tests"])
                and pd.DataFrame(lift["data"], columns=lift["columns"]).astype(
                    lift["dtypes"]
                ),
            }
        )
