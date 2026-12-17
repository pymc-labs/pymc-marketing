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
import json
import warnings

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytest
import xarray as xr
from pydantic import ValidationError
from pymc_extras.prior import Censored, Prior, Scaled

from pymc_marketing.mmm import (
    MMM,
    GeometricAdstock,
    LogisticSaturation,
    MichaelisMentenSaturation,
)
from pymc_marketing.mmm.nested_media import NestedMediaEffect
from pymc_marketing.special_priors import LogNormalPrior

pytestmark = pytest.mark.filterwarnings(
    "ignore:NestedMediaEffect is experimental:UserWarning"
)

CAMPAIGNS = ["a", "b", "c"]
N_DATES = 40


def make_data(
    spend: np.ndarray, campaigns=CAMPAIGNS, geos=None, **extra
) -> tuple[xr.Dataset, xr.DataArray]:
    """Return X with one plain channel and the campaign spend, and y.

    `spend` is over (date, campaign), or (date, geo, campaign) with `geos`.
    """
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=spend.shape[0], freq="W-MON")
    dims = ("date", "campaign") if geos is None else ("date", "geo", "campaign")
    lead = (len(dates),) if geos is None else (len(dates), len(geos))
    coords = {"date": dates, "channel": ["search"], "campaign": campaigns}
    if geos is not None:
        coords["geo"] = geos
    X = xr.Dataset(
        {
            "media": ((*dims[:-1], "channel"), rng.uniform(50, 100, (*lead, 1))),
            "campaign_data": (dims, spend),
            **extra,
        },
        coords=coords,
    )
    y = xr.DataArray(rng.uniform(500, 1000, lead), dims=dims[:-1], name="y")
    return X, y.assign_coords({d: coords[d] for d in dims[:-1]})


def build(
    X: xr.Dataset,
    y: xr.DataArray,
    mmm_saturation=None,
    **effect_kwargs,
) -> MMM:
    mmm = MMM(
        channel_columns=["search"],
        date_column="date",
        target_column="y",
        dims=("geo",) if "geo" in X.dims else (),
        adstock=GeometricAdstock(l_max=2),
        # the campaigns' too, by default
        saturation=mmm_saturation or MichaelisMentenSaturation(),
    ).add_mu_effect(
        NestedMediaEffect(
            **{"spend": "campaign_data", "child_dim": "campaign", **effect_kwargs}
        )
    )
    mmm.build_model(X=X, y=y)
    return mmm


def at_initial_point(mmm: MMM, *names: str, **values) -> list[np.ndarray]:
    """Evaluate model variables at the initial point, where every campaign multiplier is exactly 1.

    `values` override value variables of the point.
    """
    model = mmm.model
    outs = model.replace_rvs_by_values([model[n] for n in names])
    fn = model.compile_fn(
        [getattr(o, "values", o) for o in outs],
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    return fn({**model.initial_point(), **values})


def weights_of(model: pm.Model) -> np.ndarray:
    """Evaluate the weekly weights, which depend on data only."""
    effect = NestedMediaEffect(spend="campaign_data", child_dim="campaign")
    return effect.weights(model).values.eval()


def flighted_spend(rng: np.random.Generator) -> np.ndarray:
    """Spend with campaigns switching on and off, including weeks where only one runs."""
    spend = rng.uniform(20, 80, (N_DATES, 3)) * np.array([3.0, 1.0, 0.5])
    spend[:10, 1:] = 0  # only `a` live
    spend[10:20, 2] = 0  # `a` and `b`
    spend[30:35] = 0  # no spend at all
    return spend


def channel_curve(mmm: MMM, x: np.ndarray) -> np.ndarray:
    """The channel's Michaelis-Menten curve at the initial point, at spend `x` relative to the channel level."""
    alpha, lam, level = at_initial_point(
        mmm,
        "nested_media_saturation_alpha",
        "nested_media_saturation_lam",
        "nested_media_channel_level",
    )
    return alpha * x / level / (lam + x / level)


def test_the_effect_warns_that_it_is_experimental():
    with pytest.warns(UserWarning, match="NestedMediaEffect is experimental"):
        NestedMediaEffect(spend="campaign_data", child_dim="campaign")


def test_multipliers_have_a_mean_of_one_weighted_by_level_share():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y)
    with mmm.model:
        prior = pm.sample_prior_predictive(100, random_seed=2).prior
    share = mmm.model["nested_media_share"].get_value()
    level = mmm.model["nested_media_level"].get_value()
    np.testing.assert_allclose(share, level / level.sum())
    np.testing.assert_allclose(
        (prior["nested_media_multiplier"] * share).sum("campaign"), 1.0, atol=1e-12
    )
    np.testing.assert_allclose(
        (prior["nested_media_deviation"] * share).sum("campaign"), 0.0, atol=1e-12
    )
    assert float(prior["nested_media_multiplier"].std()) > 0.01  # not trivially one


def test_weights_are_the_levels_of_the_running_campaigns_normalised():
    spend = flighted_spend(np.random.default_rng(1))
    spend[20:25, 2] = 0.5  # a trickle runs too
    X, y = make_data(spend)
    mmm = build(X, y)
    weights = weights_of(mmm.model)
    level = (spend**2).sum(0) / spend.sum(0)
    covered = level * (spend > 0)
    live = covered.sum(1) > 0
    np.testing.assert_allclose(
        weights[live], covered[live] / covered[live].sum(1, keepdims=True)
    )
    np.testing.assert_allclose(weights.sum(1), 1.0)
    np.testing.assert_array_equal(weights[:10], [[1.0, 0.0, 0.0]] * 10)  # `a` alone


def test_campaigns_running_together_get_the_reference_weights_whatever_the_split():
    # what the budget optimizer assumes, so its view of a plan is the model's prediction of it
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend)
    mmm = build(X, y)
    level = (spend**2).sum(0) / spend.sum(0)
    plan = np.random.default_rng(2).uniform(0.001, 3.0, (N_DATES, 3)) * level
    mmm.mu_effects[0].set_data(
        mmm, mmm.model, X.assign(campaign_data=(("date", "campaign"), plan))
    )
    np.testing.assert_allclose(
        weights_of(mmm.model),
        np.tile(level / level.sum(), (N_DATES, 1)),
    )


def test_more_spend_on_a_running_campaign_raises_the_channel():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend)
    mmm = build(X, y)
    level = (spend**2).sum(0) / spend.sum(0)
    plan = np.tile(0.1 * level, (N_DATES, 1))
    plan[:, 2] *= np.linspace(
        0.01, 30, N_DATES
    )  # the weakest campaign, from a trickle up
    mmm.mu_effects[0].set_data(
        mmm, mmm.model, X.assign(campaign_data=(("date", "campaign"), plan))
    )
    (contribution,) = at_initial_point(mmm, "nested_media_effect_contribution")
    assert np.all(np.diff(contribution) > 0)


def test_a_week_without_spend_counts_every_campaign_as_live():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend)
    weights = weights_of(build(X, y).model)
    level = (spend**2).sum(0) / spend.sum(0)
    np.testing.assert_allclose(weights[30:35], np.tile(level / level.sum(), (5, 1)))


def test_proportional_spend_follows_the_channel_curve_exactly():
    rng = np.random.default_rng(3)
    total = rng.uniform(50, 300, N_DATES)
    spend = total[:, None] * np.array([0.6, 0.3, 0.1])
    X, y = make_data(spend)
    mmm = build(X, y)
    (contribution,) = at_initial_point(mmm, "nested_media_effect_contribution")
    np.testing.assert_allclose(contribution, channel_curve(mmm, total), rtol=1e-10)
    np.testing.assert_allclose(
        weights_of(mmm.model),
        np.tile([0.6, 0.3, 0.1], (N_DATES, 1)),
    )


def test_campaigns_running_together_share_one_channel_ceiling():
    # trained on one campaign at a time, then all three run at their levels in the same weeks
    spend = np.zeros((N_DATES, 3))
    for c in range(3):
        spend[c::3, c] = 100.0 * (c + 1)
    X, y = make_data(spend)
    mmm = build(X, y)
    level = (spend**2).sum(0) / spend.sum(0)
    concurrent = X.assign(
        campaign_data=(("date", "campaign"), np.tile(level, (N_DATES, 1)))
    )
    mmm.mu_effects[0].set_data(mmm, mmm.model, concurrent)
    (contribution,) = at_initial_point(mmm, "nested_media_effect_contribution")
    # at its level each campaign sits at the same point of its curve, so the channel gets exactly its own curve
    np.testing.assert_allclose(
        contribution, channel_curve(mmm, np.full(N_DATES, level.sum()))
    )


def test_any_mix_stays_under_the_channel_curve_at_equal_efficiency():
    spend = flighted_spend(np.random.default_rng(4))
    X, y = make_data(spend)
    mmm = build(X, y)
    (contribution,) = at_initial_point(mmm, "nested_media_effect_contribution")
    assert np.all(contribution <= channel_curve(mmm, spend.sum(1)) + 1e-12)


def test_new_dates_without_spend_raise():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y)
    later = X.assign_coords(date=X.date + pd.Timedelta(weeks=N_DATES))
    with pytest.raises(ValueError, match="needs 'campaign_data'"):
        mmm.mu_effects[0].set_data(mmm, mmm.model, later.drop_vars("campaign_data"))


def test_set_data_recomputes_the_weights_and_keeps_them_without_spend():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend)
    mmm = build(X, y)
    effect, model = mmm.mu_effects[0], mmm.model
    before = weights_of(model)
    effect.set_data(mmm, model, X.drop_vars("campaign_data"))
    np.testing.assert_array_equal(weights_of(model), before)
    effect.set_data(mmm, model, X.assign(campaign_data=X["campaign_data"] * 0))
    level = model["nested_media_level"].get_value()
    np.testing.assert_allclose(
        weights_of(model),
        np.tile(level / level.sum(), (N_DATES, 1)),
    )


def test_a_single_campaign_has_no_deviation_and_a_multiplier_of_one():
    spend = np.random.default_rng(5).uniform(10, 50, (N_DATES, 1))
    X, y = make_data(spend, campaigns=["only"])
    mmm = build(X, y)
    assert "nested_media_sigma" not in mmm.model.named_vars
    (multiplier,) = at_initial_point(mmm, "nested_media_multiplier")
    np.testing.assert_array_equal(multiplier, [1.0])
    np.testing.assert_array_equal(weights_of(mmm.model), 1.0)


@pytest.mark.parametrize(
    "spend, match",
    [
        (
            np.c_[np.full(N_DATES, 10.0), np.full(N_DATES, -1.0), np.ones(N_DATES)],
            "non-negative",
        ),
        (
            np.c_[np.full(N_DATES, 10.0), np.full(N_DATES, np.inf), np.ones(N_DATES)],
            "holds infinite values",
        ),
        (np.zeros((N_DATES, 3)), "with spend in every"),
    ],
    ids=["negative", "infinite", "no_spend"],
)
def test_invalid_training_spend_raises(spend, match):
    X, y = make_data(spend)
    with pytest.raises(ValueError, match=match):
        build(X, y)


def test_a_campaign_that_never_spends_warns_and_gets_no_weight():
    # as in an early cross-validation fold, before the campaign starts
    spend = flighted_spend(np.random.default_rng(1))
    spend[:, 1] = 0
    X, y = make_data(spend)
    with pytest.warns(UserWarning, match=r"campaign \['b'\] never spend"):
        mmm = build(X, y)
    np.testing.assert_array_equal(weights_of(mmm.model)[:, 1], 0)
    contribution, multiplier = at_initial_point(
        mmm, "nested_media_child_contribution", "nested_media_multiplier"
    )
    np.testing.assert_array_equal(contribution[:, 1], 0)
    assert np.all(np.isfinite(multiplier))


def test_integer_spend_is_registered_as_float():
    spend = np.round(flighted_spend(np.random.default_rng(1))).astype(int)
    X, y = make_data(spend)
    mmm = build(X, y)
    assert mmm.model["campaign_data"].dtype == pytensor.config.floatX
    mmm.mu_effects[0].set_data(
        mmm, mmm.model, X.assign(campaign_data=X["campaign_data"] + 0.5)
    )
    np.testing.assert_allclose(mmm.model["campaign_data"].get_value(), spend + 0.5)


def test_missing_spend_in_new_data_counts_as_not_running():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y)
    new = X["campaign_data"].copy()
    new[20:25, 1] = np.nan
    mmm.mu_effects[0].set_data(mmm, mmm.model, X.assign(campaign_data=new))
    np.testing.assert_array_equal(weights_of(mmm.model)[20:25, 1], 0.0)


def test_negative_spend_in_new_data_raises_before_anything_changes():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y)
    effect, model = mmm.mu_effects[0], mmm.model
    before = model["campaign_data"].get_value().copy()
    with pytest.raises(ValueError, match="non-negative"):
        effect.set_data(mmm, model, X.assign(campaign_data=X["campaign_data"] - 1000))
    with pytest.raises(ValueError, match="finite"):
        effect.set_data(mmm, model, X.assign(campaign_data=X["campaign_data"] * np.inf))
    np.testing.assert_array_equal(model["campaign_data"].get_value(), before)


def test_integer_campaign_ids_build():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend, campaigns=[101, 202, 303])
    mmm = build(X, y)
    assert list(mmm.model.coords["campaign"]) == [101, 202, 303]
    np.testing.assert_allclose(weights_of(mmm.model).sum(1), 1.0)


def test_the_order_of_the_spend_dims_does_not_matter():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend)
    transposed = X.assign(
        campaign_data=X["campaign_data"].transpose("campaign", "date")
    )
    weights = weights_of(build(X, y).model)
    other = weights_of(build(transposed, y).model)
    np.testing.assert_allclose(other.T, weights)


def test_geo_levels_and_weights_are_per_geo():
    rng = np.random.default_rng(6)
    spend = rng.uniform(10, 60, (N_DATES, 2, 3))
    spend[:, 1, 2] = 0  # campaign `c` never ran in the second geo
    X, y = make_data(spend, geos=["north", "south"])
    mmm = build(X, y)
    weights = weights_of(mmm.model)
    assert (
        "nested_media_weight" not in mmm.model.named_vars
    )  # data only: not in the trace
    assert mmm.mu_effects[0].weights(mmm.model).dims == ("date", "geo", "campaign")
    level = (spend**2).sum(0) / np.where(spend.sum(0) > 0, spend.sum(0), 1)
    np.testing.assert_allclose(mmm.model["nested_media_level"].get_value(), level)
    np.testing.assert_allclose(weights.sum(-1), 1.0)
    np.testing.assert_array_equal(weights[:, 1, 2], 0.0)
    # spend where the campaign never ran has no level to score it with
    elsewhere = X["campaign_data"].copy()
    elsewhere[:, 1, 2] = 50.0
    with pytest.raises(ValueError, match="never ran in the training data"):
        mmm.mu_effects[0].set_data(mmm, mmm.model, X.assign(campaign_data=elsewhere))
    (contribution,) = at_initial_point(mmm, "nested_media_child_contribution")
    assert np.all(np.isfinite(contribution))
    np.testing.assert_array_equal(contribution[:, 1, 2], 0.0)


def covariate_table(values, labels=("log_cpc",)) -> tuple:
    return (
        ("campaign", "covariate"),
        np.asarray(values, dtype=float).reshape(3, len(labels)),
    )


def test_covariates_shift_the_deviations():
    spend = flighted_spend(np.random.default_rng(1))
    X, y = make_data(spend, covariates=covariate_table([-0.5, 0.0, 0.5]))
    X = X.assign_coords(covariate=["log_cpc"])
    mmm = build(
        X,
        y,
        covariates="covariates",
        gamma=Prior("Normal", dims="covariate"),
    )
    assert mmm.model.named_vars_to_dims["nested_media_gamma"] == ("covariate",)
    (multiplier,) = at_initial_point(
        mmm, "nested_media_multiplier", nested_media_gamma=np.array([1.0])
    )
    # the deviations are 0 at the initial point, so the log multipliers differ by the covariates
    np.testing.assert_allclose(np.diff(np.log(multiplier)), [0.5, 0.5])


def test_a_covariate_table_missing_a_campaign_raises():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    table = xr.DataArray(
        [[-3.0], [-3.5]],
        dims=("campaign", "covariate"),
        coords={"campaign": ["a", "b"], "covariate": ["log_cpc"]},
    )
    with pytest.raises(ValueError, match="'covariates' misses values"):
        build(
            X.assign(covariates=table),
            y,
            covariates="covariates",
            gamma=Prior("Normal", dims="covariate"),
        )


def test_the_saturation_defaults_to_the_mmms_over_the_models_dims():
    rng = np.random.default_rng(6)
    X, y = make_data(rng.uniform(10, 60, (N_DATES, 2, 3)), geos=["north", "south"])
    mmm = build(X, y)  # the MMM's priors are over (geo, channel)
    for name in ("nested_media_saturation_alpha", "nested_media_saturation_lam"):
        assert mmm.model.named_vars_to_dims[name] == ("geo",)
    own = build(X, y, saturation=LogisticSaturation())
    assert "nested_media_saturation_beta" in own.model.named_vars


@pytest.mark.parametrize(
    "lam, dims",
    [
        (
            Prior(
                "Gamma",
                mu=Prior("HalfNormal", sigma=2, dims="channel"),
                sigma=1,
                dims=("geo", "channel"),
            ),
            ("geo",),
        ),
        (Prior("HalfNormal", dims="channel"), ()),  # shared by the geos, as in the MMM
        (LogNormalPrior(mean=1, std=1, dims=("geo", "channel")), ("geo",)),
        (Scaled(Prior("HalfNormal", dims=("geo", "channel")), factor=2.0), ("geo",)),
        (Censored(Prior("Normal", dims=("geo", "channel")), lower=0), ("geo",)),
        (LogNormalPrior(mean=1, std=1, dims="geo"), ("geo",)),  # dims as a string
        (2.0, None),
    ],
    ids=[
        "hierarchical",
        "channel_only",
        "lognormal",
        "scaled",
        "censored",
        "string_dims",
        "fixed",
    ],
)
def test_the_default_saturation_takes_any_mmm_prior(lam, dims):
    rng = np.random.default_rng(6)
    X, y = make_data(rng.uniform(10, 60, (N_DATES, 2, 3)), geos=["north", "south"])
    priors = {"lam": lam}
    mmm = build(X, y, mmm_saturation=MichaelisMentenSaturation(priors=priors))
    model_dims = mmm.model.named_vars_to_dims
    assert model_dims["nested_media_saturation_alpha"] == ("geo",)
    if dims is not None:
        assert model_dims["nested_media_saturation_lam"] == dims
    with mmm.model:
        assert np.isfinite(pm.draw(mmm.model["nested_media_effect_contribution"])).all()


@pytest.mark.filterwarnings("ignore:Implicit conversion of array-like:UserWarning")
def test_mmm_saturation_values_per_channel_raise():
    rng = np.random.default_rng(6)
    X, y = make_data(rng.uniform(10, 60, (N_DATES, 2, 3)), geos=["north", "south"])
    lam = Prior("HalfNormal", sigma=np.array([0.1]), dims="channel")
    with pytest.raises(ValueError, match="cannot take: pass saturation="):
        build(X, y, mmm_saturation=MichaelisMentenSaturation(priors={"lam": lam}))


def test_new_covariates_are_float_and_complete():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    X = X.assign(covariates=(("campaign", "covariate"), np.array([[0], [1], [1]])))
    X = X.assign_coords(covariate=["is_brand"])
    mmm = build(X, y, covariates="covariates", gamma=Prior("Normal", dims="covariate"))
    effect = mmm.mu_effects[0]
    effect.set_data(mmm, mmm.model, X.assign(covariates=X["covariates"] * 0.5))
    np.testing.assert_allclose(
        mmm.model["covariates"].get_value().ravel(), [0, 0.5, 0.5]
    )
    with pytest.raises(ValueError, match="'covariates' misses values"):
        effect.set_data(
            mmm, mmm.model, X.assign(covariates=X["covariates"].where(False))
        )


def test_a_shared_covariate_dim_with_other_labels_raises():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    X = X.assign(
        covariates=xr.DataArray(
            [[0.0], [1.0], [2.0]],
            dims=("campaign", "covariate"),
            coords={"covariate": ["log_cpc"]},
        ),
        other_covariates=xr.DataArray(
            [[1.0]],
            dims=("other_campaign", "covariate"),
            coords={"covariate": ["log_ctr"]},
        ),
    )
    with pytest.raises(ValueError, match="shared with another table"):
        build(X, y, covariates="covariates", gamma=Prior("Normal", dims="covariate"))


def test_renaming_the_spend_after_construction_is_read():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    effect = NestedMediaEffect(spend="other", child_dim="campaign").model_copy(
        update={"spend": "campaign_data"}
    )
    mmm = MMM(
        channel_columns=["search"],
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=2),
        saturation=MichaelisMentenSaturation(),
    ).add_mu_effect(effect)
    mmm.build_model(X=X, y=y)
    assert effect.data_vars == ["campaign_data"]


def test_saturation_priors_with_other_dims_raise():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    saturation = MichaelisMentenSaturation(
        priors={"lam": Prior("HalfNormal", sigma=1, dims="channel"), "alpha": 2.0}
    )
    with pytest.raises(
        ValueError, match=r"only have the model's dims.*pass saturation="
    ):
        build(X, y, saturation=saturation)


@pytest.mark.parametrize(
    "fields",
    [{"covariates": "covariates"}, {"gamma": Prior("Normal", dims="covariate")}],
    ids=["covariates_without_gamma", "gamma_without_covariates"],
)
def test_covariates_and_gamma_go_together(fields):
    with pytest.raises(ValidationError, match="covariates and gamma go together"):
        NestedMediaEffect(spend="campaign_data", child_dim="campaign", **fields)


@pytest.mark.parametrize(
    "table, gamma",
    [
        (
            covariate_table([0, 1, 2]),
            Prior("Normal"),
        ),  # gamma without the covariate dim
        (None, Prior("Normal", dims="covariate")),  # a table over (date, campaign)
    ],
    ids=["gamma_dims", "table_dims"],
)
def test_the_covariate_table_has_the_dims_of_gamma(table, gamma):
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    X = X.assign(covariates=X["campaign_data"] if table is None else table)
    if table is not None:
        X = X.assign_coords(covariate=["log_cpc"])
    with pytest.raises(ValueError, match="must have the dims"):
        build(X, y, covariates="covariates", gamma=gamma)


LIFT = pd.DataFrame(
    {
        "campaign": ["b"],
        "x": [40.0],
        "delta_x": [20.0],
        "delta_y": [5.0],
        "sigma": [1.0],
    }
)


@pytest.mark.parametrize(
    "lift_tests",
    [
        LIFT.rename(columns={"campaign": "social_campaign"}),
        LIFT.rename(columns={"campaign": "social_campaign"}).iloc[:0],
    ],
    ids=["one_test", "empty"],
)
def test_to_dict_round_trips(lift_tests):
    effect = NestedMediaEffect(
        prefix="social",
        child_dim="social_campaign",
        spend="social_spend",
        covariates="social_covariates",
        sigma=Prior("HalfNormal", sigma=0.3),
        gamma=Prior("Normal", dims="covariate"),
        lift_tests=lift_tests,
    )
    rebuilt = NestedMediaEffect.from_dict(effect.to_dict())
    assert rebuilt.to_dict() == effect.to_dict()
    pd.testing.assert_frame_equal(
        rebuilt.lift_tests, effect.lift_tests, check_index_type=False
    )


def test_to_dict_is_json_with_a_date_column_in_the_lift_tests():
    effect = NestedMediaEffect(
        spend="campaign_data",
        child_dim="campaign",
        lift_tests=LIFT.assign(date=pd.Timestamp("2024-03-04")),
    )
    rebuilt = NestedMediaEffect.from_dict(json.loads(json.dumps(effect.to_dict())))
    pd.testing.assert_frame_equal(rebuilt.lift_tests, effect.lift_tests)


def fake_fit(mmm: MMM, X: xr.Dataset, y: xr.DataArray) -> MMM:
    """Fit by prior sampling, as tests/mmm/conftest.py's mock_fit does."""
    mmm.build_model(X=X, y=y)
    with mmm.model:
        idata = pm.sample_prior_predictive(20, random_seed=7)
    idata["/posterior"] = idata["/prior"].to_dataset()
    idata["/fit_data"] = mmm.create_fit_data(X, y)
    mmm.idata = idata
    mmm.set_idata_attrs(idata=idata)
    return mmm


@pytest.mark.filterwarnings("ignore:The group fit_data is not defined:UserWarning")
def test_lift_tests_are_observed_and_survive_save_and_load(tmp_path):
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y, lift_tests=LIFT)
    assert "nested_media_lift_measurements" in [v.name for v in mmm.model.observed_RVs]
    fake_fit(mmm, X, y)
    mmm.save(tmp_path / "mmm.nc")
    loaded = MMM.load(tmp_path / "mmm.nc")
    assert loaded.mu_effects[0].to_dict() == mmm.mu_effects[0].to_dict()
    assert "nested_media_lift_measurements" in [
        v.name for v in loaded.model.observed_RVs
    ]
    np.testing.assert_allclose(
        weights_of(loaded.model),
        weights_of(mmm.model),
    )


def test_the_lift_is_the_campaigns_curve_at_its_reference_weight():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = build(X, y, lift_tests=LIFT)
    estimated, alpha, lam, level, scale = at_initial_point(
        mmm,
        "nested_media_lift_measurements_model_estimated_lift",
        "nested_media_saturation_alpha",
        "nested_media_saturation_lam",
        "nested_media_channel_level",
        "target_scale",
    )
    weight = mmm.model["nested_media_reference_weight"].get_value()[1]

    def curve(x):
        u = x / (weight * level)
        return scale * weight * alpha * u / (lam + u)

    np.testing.assert_allclose(estimated, curve(60.0) - curve(40.0))


@pytest.mark.parametrize(
    "lift, match",
    [
        (LIFT.assign(x=0.0), "keep a campaign that ran there running"),
        (LIFT.assign(delta_x=-40.0), "keep a campaign that ran there running"),
    ],
    ids=["switched_on", "switched_off"],
)
def test_invalid_lift_tests_raise(lift, match):
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    with pytest.raises(ValueError, match=match):
        build(X, y, lift_tests=lift)


@pytest.mark.filterwarnings("ignore:campaign \\['b'\\] never spend:UserWarning")
def test_a_lift_test_of_a_campaign_that_never_ran_raises():
    spend = flighted_spend(np.random.default_rng(1))
    spend[:, 1] = 0  # `b`, the campaign LIFT tests
    X, y = make_data(spend)
    with pytest.raises(ValueError, match="keep a campaign that ran there running"):
        build(X, y, lift_tests=LIFT)


@pytest.mark.filterwarnings("ignore:The group fit_data is not defined:UserWarning")
def test_an_optimization_window_over_training_flighting_warns():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = fake_fit(build(X, y), X, y)
    with pytest.warns(UserWarning, match="spend on those weeks is wasted"):
        mmm.create_optimization_model(X.date.values[3], X.date.values[8])


@pytest.mark.filterwarnings("ignore:The group fit_data is not defined:UserWarning")
def test_the_optimizer_sees_every_campaign_live_after_the_training_data():
    X, y = make_data(flighted_spend(np.random.default_rng(1)))
    mmm = fake_fit(build(X, y), X, y)
    start = X.date.values[-1] + pd.Timedelta(weeks=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mmm.create_optimization_model(start, start + pd.Timedelta(weeks=3))
    assert not [
        w for w in caught if "wasted" in str(w.message)
    ]  # the carry-in is history
    level = model["nested_media_level"].get_value()
    weights = weights_of(model)
    np.testing.assert_allclose(weights, np.tile(level / level.sum(), (len(weights), 1)))
