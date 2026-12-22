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
"""Tests for contribution factors and effective-prior sampling."""

import copy
import json
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc.blocking import DictToArrayBijection, RaveledVars
from pymc.testing import mock_sample, mock_sample_setup_and_teardown
from pymc_extras.prior import CUSTOM_TRANSFORMS, Censored, Prior
from pytensor import shared
from pytensor.xtensor import as_xtensor
from scipy.stats import norm

from pymc_marketing.data.idata import MMMIDataWrapper
from pymc_marketing.mmm import (
    MMM,
    GeometricAdstock,
    LinearTrend,
    LogisticSaturation,
    TimeSliceCrossValidator,
)
from pymc_marketing.mmm.additive_effect import (
    ControlMuEffect,
    EventAdditiveEffect,
    LinearTrendEffect,
    MuEffect,
)
from pymc_marketing.mmm.events import EventEffect, GaussianBasis
from pymc_marketing.mmm.scaling import DataDerivedScaling, Scaling
from pymc_marketing.special_priors import LogNormalPrior


def make_model(dims=(), *, date_column="date", **kwargs):
    return MMM(
        date_column=date_column,
        channel_columns=["search", "tiktok"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dims=dims,
        **kwargs,
    )


@pytest.fixture
def data():
    X = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=5),
            "search": [1.0, 3.0, 2.0, 4.0, 5.0],
            "tiktok": [2.0, 4.0, 3.0, 5.0, 6.0],
        }
    )
    return X, pd.Series([10.0, 20.0, np.nan, 30.0, 40.0])


@pytest.fixture
def built_model(data):
    m = make_model()
    m.build_model(*data)
    return m


@pytest.fixture
def mock_pymc_sample():
    # Scope the sampling mock to the tests that request it so MCMC still runs elsewhere.
    yield from mock_sample_setup_and_teardown()


def evaluate(model, expressions, point=None):
    expressions = [v.values if hasattr(v, "values") else v for v in expressions]
    fn = model.compile_fn(
        model.replace_rvs_by_values(expressions),
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    return fn(model.initial_point() if point is None else point)


@pytest.fixture
def labeled_panel():
    dates = pd.date_range("2025-01-01", periods=5)
    coords = {
        "date": dates,
        "region": ["A", "B"],
        "product": ["p", "q"],
        "channel": ["tiktok", "search"],
    }
    ds = xr.Dataset(
        {
            "_channel": xr.DataArray(
                np.arange(40).reshape(2, 2, 5, 2) + 1.0,
                dims=("channel", "product", "date", "region"),
                coords=coords,
            ),
            "_target": xr.DataArray(
                np.arange(20).reshape(2, 5, 2) + 20.0,
                dims=("region", "date", "product"),
                coords={d: coords[d] for d in ["region", "date", "product"]},
            ),
        }
    )
    ds["_target"].loc[{"region": "B", "product": "q", "date": dates[2]}] = np.nan
    channels = ds["_channel"].to_series().unstack("channel").reset_index()
    targets = ds["_target"].to_series().rename("y").reset_index()
    frame = channels.merge(targets, on=["date", "region", "product"])
    return ds, frame.drop(columns="y"), frame["y"]


# Aggregation and factor density


@pytest.mark.parametrize("panel", [False, True])
def test_aggregation_logdensity_and_unchanged_likelihood(data, panel):
    X, y = data
    if panel:
        X = pd.concat(
            [X.assign(country="A"), X.assign(country="B", search=X.search * 2)],
            ignore_index=True,
        )
        y = pd.concat([y, y * 7], ignore_index=True)
    m = make_model(
        dims=("country",) if panel else (),
        scaling=Scaling(
            target=DataDerivedScaling(method="max", dims=()),
            channel=DataDerivedScaling(method="max", dims=()),
        ),
    )
    m.build_model(X, y)
    point = m.model.initial_point()
    base_logp = m.model.compile_logp()(point)
    likelihood = evaluate(m.model, [m.model.logp(vars=m.model.observed_RVs)], point)[0]
    m.add_original_scale_contribution_variable(["channel_contribution"])
    contributions = evaluate(
        m.model, [m.model["channel_contribution_original_scale"]], point
    )[0]
    if panel:
        mask = (
            X.assign(observed=y.notna().to_numpy())
            .set_index(["date", "country"])["observed"]
            .to_xarray()
            .transpose("date", "country")
            .values
        )
    else:
        mask = y.notna().to_numpy()
    expected_channel = np.where(mask[..., None], contributions, 0).sum(
        axis=tuple(range(contributions.ndim - 1))
    )
    denominator = np.nansum(y)
    for name, channels, scale in [
        ("all_share", ["search", "tiktok"], "share"),
        ("individual", ["tiktok"], "total"),
        ("nested", ["tiktok"], "share"),
    ]:
        m.add_contribution_factor(
            name, channels, scale, Prior("Normal", mu=0.3, sigma=2)
        )
    actual = evaluate(
        m.model, [m.model[n] for n in ["all_share", "individual", "nested"]], point
    )
    expected = [
        expected_channel.sum() / denominator,
        expected_channel[1],
        expected_channel[1] / denominator,
    ]
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(
        m.model.compile_logp()(point) - base_logp, norm.logpdf(expected, 0.3, 2).sum()
    )
    np.testing.assert_allclose(
        evaluate(m.model, [m.model.logp(vars=m.model.observed_RVs)], point)[0],
        likelihood,
    )
    # No extra RV, repeated likelihood, renormalization, or duplicated full array.
    assert len(m.model.potentials) == 3
    assert len(m.model.observed_RVs) == 1


def test_log_link_joint_removal_matches_original_scale_and_density(data):
    X, y = data
    y = y.fillna(25.0)
    m = make_model(link="log", model_config={"intercept": Prior("Normal", mu=0.4)})
    m.build_model(X, y)
    model = m.model
    point = model.initial_point()
    base_logp = model.compile_logp()(point)
    mu, media, scale, sigma, singleton = evaluate(
        model,
        [model[n] for n in ("mu", "channel_contribution", "target_scale", "y_sigma")]
        + [m._channel_increment()],
        point,
    )
    assert np.all(media > 0)
    median = scale * (np.exp(mu) - np.exp(mu - media.sum(axis=-1)))
    density = Prior("Normal", mu=10, sigma=100)
    m.add_contribution_factor(
        "media_median",
        ["search", "tiktok"],
        "total",
        density,
        central_tendency="median",
    )
    m.add_contribution_factor("media_share", ["search", "tiktok"], "share", density)
    for channel in m.channel_columns:
        m.add_contribution_factor(
            f"{channel}_median", [channel], "total", density, central_tendency="median"
        )

    names = ("media_median", "media_share", "search_median", "tiktok_median")
    actual = evaluate(model, [model[n] for n in names], point)
    expected = [median.sum(), (median * np.exp(sigma**2 / 2)).sum() / y.sum()]
    np.testing.assert_allclose(actual[:2], expected)
    np.testing.assert_allclose(actual[2:], singleton.sum(axis=0))
    assert actual[0] < sum(actual[2:])

    logp = model.compile_logp()(point)
    assert np.isfinite(logp)
    assert np.isfinite(model.compile_dlogp()(point)).all()
    np.testing.assert_allclose(logp - base_logp, norm.logpdf(actual, 10, 100).sum())


def test_xarray_two_dimensions_and_missing_cells(labeled_panel):
    """Label alignment, rather than axis position, defines pooled training cells."""
    ds, _, _ = labeled_panel
    m = make_model(dims=("region", "product"))
    m.build_model(ds)
    m.add_contribution_factor("pooled", ["search"], "share", Prior("Normal"))
    source = m.model["channel_contribution"] * m.model["target_scale"]
    contributions = xr.DataArray(
        evaluate(m.model, [source])[0],
        dims=source.dims,
        coords={d: np.asarray(m.model.coords[d]) for d in source.dims},
    )
    expected = (
        contributions.sel(channel="search").where(np.isfinite(ds["_target"]), 0).sum()
        / ds["_target"].sum()
    )
    np.testing.assert_allclose(evaluate(m.model, [m.model["pooled"]])[0], expected)


@pytest.mark.parametrize(
    "density",
    [
        Prior("Normal", mu=0.3, sigma=0.1),
        Prior("StudentT", nu=4, mu=0.3, sigma=0.1),
        Prior("Laplace", mu=0.3, b=0.1),
        Prior("SkewNormal", mu=0.3, sigma=0.1, alpha=2),
        Prior("AsymmetricLaplace", mu=0.3, b=10, kappa=1.5),
    ],
)
def test_density_gradient_matches_finite_differences(built_model, density):
    m = built_model
    original = m.model.compile_logp()
    m.add_contribution_factor("belief", ["search"], "share", density=density)
    logp = m.model.compile_logp()
    gradient = m.model.compile_dlogp()
    point = m.model.initial_point()
    point = {v.name: point[v.name] for v in m.model.value_vars}
    flat = DictToArrayBijection.map(point)
    for shift in (-0.3, 0.2):
        values = flat.data.copy() + shift
        current = DictToArrayBijection.rmap(RaveledVars(values, flat.point_map_info))
        expected = []
        for j in range(len(values)):
            plus = values.copy()
            plus[j] += 1e-5
            minus = values.copy()
            minus[j] -= 1e-5
            expected.append(
                (
                    logp(
                        DictToArrayBijection.rmap(
                            RaveledVars(plus, flat.point_map_info)
                        )
                    )
                    - logp(
                        DictToArrayBijection.rmap(
                            RaveledVars(minus, flat.point_map_info)
                        )
                    )
                )
                / 2e-5
            )
        np.testing.assert_allclose(gradient(current), expected, rtol=2e-5, atol=2e-5)
        share = evaluate(m.model, [m.model["belief"]], current)[0]
        expected_logp = pm.logp(
            density.pymc_distribution.dist(**density.parameters), share
        ).eval()
        np.testing.assert_allclose(logp(current) - original(current), expected_logp)


@pytest.mark.parametrize("quantity", ["share", "total"])
def test_factor_uses_density_without_upper_clipping(built_model, quantity):
    m = built_model
    original = m.model.compile_logp()
    point = m.model.initial_point()
    # Shares relative to observed revenue can exceed one: retain that value.
    point["saturation_beta_log__"] = np.full_like(
        point["saturation_beta_log__"], np.log(10.0)
    )
    m.add_contribution_factor(
        "belief", ["search", "tiktok"], quantity, Prior("Normal", mu=3, sigma=0.5)
    )
    aggregate = evaluate(m.model, [m.model["belief"]], point)[0]
    assert aggregate > 1
    np.testing.assert_allclose(
        m.model.compile_logp()(point) - original(point),
        norm.logpdf(aggregate, loc=3, scale=0.5),
    )


def test_contribution_factor_has_finite_logp_and_gradient_at_initial_point(built_model):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    point = m.model.initial_point()
    m.model.check_start_vals(point)
    assert np.isfinite(m.model.compile_logp()(point))
    assert np.isfinite(m.model.compile_dlogp()(point)).all()


# Validation and model compatibility


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"name": "bad name"}, "identifier"),
        ({"name": "mu"}, "already in use"),
        ({"name": "channel_contribution_original_scale"}, "already in use"),
        ({"channels": []}, "nonempty"),
        ({"channels": "search"}, "nonempty"),
        ({"channels": ["search", "search"]}, "distinct"),
        ({"channels": ["missing"]}, "unknown"),
        ({"quantity": "average"}, "quantity"),
        ({"density": Prior("Normal", mu=[0.2, 0.3], sigma=1)}, "fixed finite scalars"),
        (
            {"density": Prior("Normal", mu=Prior("Normal"), sigma=1)},
            "fixed finite scalars",
        ),
        ({"density": Prior("Normal", dims="channel")}, "scalar Prior"),
        ({"density": Prior("Normal", transform="exp")}, "scalar Prior"),
        ({"density": Prior("Uniform", lower=0, upper=0.05)}, "full real line"),
        ({"density": Prior("Beta", alpha=2, beta=5)}, "full real line"),
        ({"density": Prior("LogNormal", mu=-1, sigma=0.5)}, "full real line"),
        ({"density": Prior("HalfNormal", sigma=0.5)}, "full real line"),
        ({"density": Prior("Poisson", mu=2)}, "scalar continuous"),
        ({"density": Prior("Gamma", alpha=0.5, beta=1)}, "full real line"),
        ({"density": Prior("Gamma", alpha=2, beta=1)}, "full real line"),
        ({"density": Prior("Weibull", alpha=0.5, beta=1)}, "full real line"),
        ({"density": Prior("Normal", mu=0.2, sigma=-1)}, "sigma"),
    ],
)
def test_invalid_input_does_not_mutate_graph(built_model, kwargs, match):
    m = built_model
    names = set(m.model.named_vars)
    values = {
        "name": "belief",
        "channels": ["search"],
        "quantity": "share",
        "density": Prior("Normal", mu=0.3, sigma=0.1),
    } | kwargs
    with pytest.raises(ValueError, match=match):
        m.add_contribution_factor(**values)
    assert set(m.model.named_vars) == names
    assert m._contribution_factors.specs == []


def test_duplicates_and_unsupported_models(data):
    m = make_model()
    with pytest.raises(ValueError, match="built"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="already in use"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_log_link_rejected_central_tendencies_leave_graph_unchanged(data):
    X, y = data
    m = make_model(
        link="log", model_config={"likelihood": Prior("LogNormal", sigma=0.2)}
    )
    m.build_model(X, y.fillna(25.0))
    names = set(m.model.named_vars)
    factor = ("search_belief", ["search"], "total", Prior("Normal"))

    with pytest.raises(ValueError, match="central_tendency"):
        m.add_contribution_factor(*factor, central_tendency="mode")
    with pytest.raises(ValueError, match="Give sigma a prior"):
        m.add_contribution_factor(*factor)

    assert set(m.model.named_vars) == names
    assert not m.model.potentials
    assert not m._contribution_factors.specs
    assert m._contribution_factors.frozen_graph is None

    m.add_contribution_factor(*factor, central_tendency="median")
    assert evaluate(m.model, [m.model["search_belief"]])[0] > 0


def test_unrelated_sigma_data_is_not_the_log_likelihood_scale(data):
    X, y = data
    X = X.assign(y_sigma=0.1)
    m = make_model(
        link="log", model_config={"likelihood": Prior("LogNormal", sigma=0.4)}
    )
    m.add_mu_effect(ControlMuEffect(prefix="external", data_vars=["y_sigma"]))
    m.build_model(X, y.fillna(25.0))
    names = set(m.model.named_vars)
    factor = ("belief", ["search"], "share", Prior("Normal"))

    with pytest.raises(ValueError, match="modeled scale of the sales likelihood"):
        m.add_contribution_factor(*factor)

    assert set(m.model.named_vars) == names
    assert not m.model.potentials
    assert not m._contribution_factors.specs
    m.add_contribution_factor(*factor, central_tendency="median")
    aggregate = m.model["belief"]
    before = evaluate(m.model, [aggregate])[0]
    pm.set_data({"y_sigma": np.full(len(X), 0.8)}, model=m.model)
    np.testing.assert_allclose(evaluate(m.model, [aggregate])[0], before)


@pytest.mark.parametrize(
    "kind",
    [
        "conditional_scalar",
        "conditional_data",
        "alternate_scale_name",
        "aliased_date",
        "sigma_subclass",
        "likelihood_subclass",
        "symbolic_parameter",
        "hierarchical",
        "nested_factory",
        "custom_transform",
        "shadowed_exp",
        "fixed_date_parameters",
    ],
)
def test_log_mean_rejects_custom_noise_atomically(data, kind, monkeypatch):
    class ConditionalScale:
        dims = ()

        def create_variable(self, name, *, xdist=False):
            model = pm.modelcontext(None)
            return pmd.HalfNormal(name, sigma=model["scale_covariate"].mean())

        def to_dict(self):
            return {"class": "ConditionalScale"}

    class DataScale(ConditionalScale):
        def create_variable(self, name, *, xdist=False):
            return pmd.HalfNormal(name, sigma=pmd.Data("scale_input", 0.2))

    class DelegatedScale(ConditionalScale):
        def create_variable(self, name, *, xdist=False):
            return pmd.HalfNormal(f"{name}_latent", sigma=0.2)

    class AliasedScale(ConditionalScale):
        def create_variable(self, name, *, xdist=False):
            model = pm.modelcontext(None)
            model.add_coord("scale_slot", length=model.dim_lengths["date"])
            raw = pmd.Normal(f"{name}_raw", mu=-1, sigma=0.3, dims="scale_slot")
            return pmd.Deterministic(
                name, as_xtensor(pm.math.exp(raw.values), dims=("date",))
            )

    class CustomPrior(Prior):
        pass

    X, y = data
    X = X.assign(scale_covariate=np.linspace(0.05, 0.15, len(X)))
    y = y.fillna(25.0)
    transform_name = "exp" if kind == "shadowed_exp" else "scale_from_data"
    with monkeypatch.context() as patch_transform:
        if kind in ("custom_transform", "shadowed_exp"):

            def scale_from_data(raw):
                covariate = pm.modelcontext(None)["scale_covariate"]
                return pmd.math.exp(raw) * covariate.mean()

            patch_transform.setitem(CUSTOM_TRANSFORMS, transform_name, scale_from_data)
        factories = {
            "conditional_scalar": ConditionalScale,
            "conditional_data": DataScale,
            "alternate_scale_name": DelegatedScale,
            "aliased_date": AliasedScale,
            "sigma_subclass": lambda: CustomPrior("HalfNormal"),
            "likelihood_subclass": lambda: Prior("HalfNormal"),
            "symbolic_parameter": lambda: Prior(
                "HalfNormal", sigma=as_xtensor(shared(0.2))
            ),
            "hierarchical": lambda: Prior("HalfNormal", sigma=Prior("HalfNormal")),
            "nested_factory": lambda: Prior("HalfNormal", sigma=DataScale()),
            "custom_transform": lambda: Prior("Normal", transform=transform_name),
            "shadowed_exp": lambda: Prior("Normal", transform=transform_name),
            "fixed_date_parameters": lambda: Prior(
                "HalfNormal",
                sigma=xr.DataArray(np.full(len(X), 0.2), dims="date"),
                dims="date",
            ),
        }
        likelihood_cls = CustomPrior if kind == "likelihood_subclass" else Prior
        m = make_model(
            link="log",
            model_config={
                "likelihood": likelihood_cls("LogNormal", sigma=factories[kind]())
            },
        )
        m.add_mu_effect(
            ControlMuEffect(prefix="external", data_vars=["scale_covariate"])
        )
        m.build_model(X, y)

    # Ordinary forward sampling is available before adding any factor.
    with m.model:
        m.idata = pm.sample_prior_predictive(draws=2, random_seed=42)
    names = set(m.model.named_vars)
    idata = m.idata
    previous = idata.copy(deep=True)
    state = m._contribution_factors
    inputs = state.inputs
    factor = ("belief", ["search"], "total", Prior("Normal", sigma=100))

    with pytest.raises(ValueError, match=r"standard LogNormal Prior.*median"):
        m.add_contribution_factor(*factor)

    assert set(m.model.named_vars) == names
    assert not m.model.potentials
    assert not state.specs
    assert state.inputs is inputs
    assert state.frozen_graph is None
    assert state.mean_ratio is None
    assert m.idata is idata
    xr.testing.assert_identical(idata, previous)

    with pytest.warns(UserWarning, match="Discarded stale prior"):
        m.add_contribution_factor(*factor, central_tendency="median")
    assert evaluate(m.model, [m.model["belief"]])[0] > 0


@pytest.mark.parametrize("clone_model", [True, False])
@pytest.mark.parametrize("scale_kind", ["direct", "transformed"])
def test_date_sigma_resampling_preserves_historical_factor(
    data, mock_pymc_sample, clone_model, scale_kind
):
    X, y = data
    y = y.fillna(25.0)
    if scale_kind == "transformed":
        sigma_prior = Prior("Normal", mu=-1, sigma=0.2, dims="date", transform="exp")
        scale_rv = "y_sigma_raw"
    else:
        sigma_prior = Prior("HalfNormal", dims="date")
        scale_rv = "y_sigma"
    m = make_model(
        link="log",
        model_config={"likelihood": Prior("LogNormal", sigma=sigma_prior)},
    )
    m.build_model(X, y)
    m.add_contribution_factor("mean_belief", ["search"], "share", Prior("Normal"))
    m.add_contribution_factor(
        "median_belief", ["search"], "share", Prior("Normal"), central_tendency="median"
    )
    with m.model:
        pmd.Deterministic("reported_belief", 100 * m.model["mean_belief"])
    m.fit(X, y, draws=3, chains=1, random_seed=33)
    posterior = m.idata.posterior.to_dataset().copy(deep=True)
    future = X.assign(date=X["date"] + pd.Timedelta(days=31), search=X["search"] * 2)
    opts = dict(
        clone_model=clone_model,
        combined=False,
        extend_idata=False,
        progressbar=False,
        random_seed=61,
    )
    reuse = m.sample_posterior_predictive(
        future, var_names=["y", "mean_belief"], **opts
    )
    np.testing.assert_array_equal(reuse["date"], future["date"])
    xr.testing.assert_allclose(reuse["mean_belief"], posterior["mean_belief"])

    # In-place prediction can leave the live model on the forecast dates.
    # The resampling check still refers to the original training dates.
    active_dates = m.model.coords["date"]
    active_channels = m.model["channel_data"].get_value()
    for prediction_data, request in (
        (future, {"var_names": ["y", "mean_belief"], "sample_vars": scale_rv}),
        (future.iloc[:-1], {"sample_vars": [scale_rv, "mean_belief"]}),
        (future, {"var_names": "reported_belief", "sample_vars": [scale_rv]}),
    ):
        with pytest.raises(
            ValueError, match=f"historical contribution factors.*{scale_rv}"
        ):
            m.sample_posterior_predictive(prediction_data, **opts, **request)
        np.testing.assert_array_equal(m.model.coords["date"], active_dates)
        np.testing.assert_array_equal(
            m.model["channel_data"].get_value(), active_channels
        )

    if scale_kind != "direct":
        # Recomputing the transform keeps the fitted raw draws. Freezing the
        # transform also protects the aggregate if the raw RV is resampled.
        for request in (
            {"sample_vars": ["y_sigma", "mean_belief"]},
            {"sample_vars": [scale_rv, "mean_belief"], "freeze_vars": ["y_sigma"]},
        ):
            reused_scale = m.sample_posterior_predictive(
                future, var_names=["y", "mean_belief"], **opts, **request
            )
            xr.testing.assert_allclose(
                reused_scale["mean_belief"], posterior["mean_belief"]
            )

    # On the training grid a fresh sigma draw can be paired with each training cell.
    same_grid = m.sample_posterior_predictive(
        X, var_names=["y", "mean_belief"], sample_vars=[scale_rv], **opts
    )
    np.testing.assert_array_equal(same_grid["date"], X["date"])
    assert not np.allclose(same_grid["mean_belief"], posterior["mean_belief"])

    # A shifted forecast can return only sales, a median factor, or a saved
    # mean factor alongside forecast sales.
    forecast = m.sample_posterior_predictive(
        future, var_names=["y", "median_belief"], sample_vars=[scale_rv], **opts
    )
    np.testing.assert_array_equal(forecast["date"], future["date"])
    np.testing.assert_allclose(forecast["median_belief"], posterior["median_belief"])
    forecast = m.sample_posterior_predictive(
        future.iloc[:-1],
        var_names=["y", "mean_belief"],
        sample_vars=[scale_rv],
        freeze_vars="mean_belief",
        **opts,
    )
    np.testing.assert_array_equal(forecast["date"], future["date"].iloc[:-1])
    np.testing.assert_allclose(forecast["mean_belief"], posterior["mean_belief"])
    xr.testing.assert_equal(m.idata.posterior.to_dataset(), posterior)


@pytest.mark.parametrize("link", ["identity", "log"])
def test_date_intercept_resampling_respects_factor_dependencies(
    data, mock_pymc_sample, link
):
    X, y = data
    y = y.fillna(25.0)
    intercept = "intercept_contribution"
    beliefs = ["mean_belief", "median_belief"]
    m = make_model(
        link=link,
        model_config={"intercept": Prior("Normal", mu=-0.5, sigma=0.3, dims="date")},
    )
    m.build_model(X, y)
    for central_tendency, name in zip(("mean", "median"), beliefs, strict=True):
        m.add_contribution_factor(
            name,
            ["search"],
            "share",
            Prior("Normal"),
            central_tendency=central_tendency,
        )

    m.fit(X, y, draws=3, chains=1, random_seed=33)
    posterior = m.idata.posterior.to_dataset()
    future = X.assign(date=X["date"] + pd.Timedelta(days=31))
    opts = dict(
        sample_vars=[intercept],
        clone_model=False,
        combined=False,
        extend_idata=False,
        progressbar=False,
        random_seed=61,
    )

    if link == "log":
        for name, grid in zip(beliefs, (future, future.iloc[:-1]), strict=True):
            with pytest.raises(
                ValueError, match=rf"historical contribution factors.*{intercept}"
            ):
                m.sample_posterior_predictive(grid, var_names=["y", name], **opts)
            np.testing.assert_array_equal(m.model.coords["date"], X["date"])

        same_dates = m.sample_posterior_predictive(X, var_names=beliefs, **opts)
        for name in beliefs:
            assert not np.allclose(same_dates[name], posterior[name])

    # Identity-link contributions are independent of the intercept. Log-link
    # contributions may be returned on the shorter grid using their fitted draws.
    shorter = m.sample_posterior_predictive(
        future.iloc[:-1],
        var_names=["y", *beliefs],
        freeze_vars=beliefs if link == "log" else None,
        **opts,
    )
    np.testing.assert_array_equal(shorter["date"], future["date"].iloc[:-1])
    for name in beliefs:
        xr.testing.assert_allclose(shorter[name], posterior[name])


@pytest.mark.parametrize("dims", [(), ("market",)], ids=["scalar", "market"])
def test_undated_sigma_can_be_resampled_with_mean_factor(data, mock_pymc_sample, dims):
    X, y = data
    y = y.fillna(25.0)
    sigma = 0.4
    if dims:
        X = pd.concat([X.assign(market="A"), X.assign(market="B")], ignore_index=True)
        y = pd.concat([y, y], ignore_index=True)
        sigma = xr.DataArray([0.4, 0.5], dims=dims)
    m = make_model(
        dims=dims,
        link="log",
        model_config={
            "likelihood": Prior(
                "LogNormal", sigma=Prior("HalfNormal", sigma=sigma, dims=dims)
            )
        },
    )
    m.build_model(X, y)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    m.fit(X, y, draws=3, chains=1, random_seed=33)
    future = X.loc[X["date"] < X["date"].max()].assign(
        date=lambda frame: frame["date"] + pd.Timedelta(days=31)
    )
    forecast = m.sample_posterior_predictive(
        future,
        var_names=["y", "belief"],
        sample_vars=["y_sigma"],
        combined=False,
        extend_idata=False,
        progressbar=False,
        random_seed=61,
    )
    np.testing.assert_array_equal(forecast["date"], future["date"].unique())
    assert not np.allclose(forecast["belief"], m.idata.posterior["belief"])


def test_scalar_factor_prediction_with_adstock_history(data, mock_pymc_sample):
    X, y = data
    m = make_model()
    m.build_model(X, y)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    fitted = m.fit(X, y, draws=3, chains=1, random_seed=33)
    future = X.assign(date=X["date"] + pd.Timedelta(days=len(X)))
    opts = dict(
        include_last_observations=True,
        combined=False,
        extend_idata=False,
        progressbar=False,
        random_seed=61,
    )
    scalar = m.sample_posterior_predictive(future, var_names=["belief"], **opts)
    xr.testing.assert_allclose(scalar["belief"], fitted.posterior["belief"])
    mixed = m.sample_posterior_predictive(future, var_names=["y", "belief"], **opts)
    xr.testing.assert_allclose(mixed["belief"], scalar["belief"])
    np.testing.assert_array_equal(mixed["date"], future["date"])


def test_wrapped_identity_likelihood_requires_median_contribution(data):
    likelihood = Censored(Prior("Normal", sigma=1), upper=0.95)
    m = make_model(model_config={"likelihood": likelihood})
    m.build_model(*data)
    names = set(m.model.named_vars)
    factor = ("belief", ["search"], "total", Prior("Normal"))

    with pytest.raises(ValueError, match="not supported for a wrapped likelihood"):
        m.add_contribution_factor(*factor)

    assert set(m.model.named_vars) == names
    assert not m.model.potentials
    assert not m._contribution_factors.specs
    m.add_contribution_factor(*factor, central_tendency="median")
    assert evaluate(m.model, [m.model["belief"]])[0] > 0


@pytest.mark.parametrize("target", [np.zeros(5), -np.ones(5), np.full(5, np.nan)])
def test_invalid_denominator(data, target):
    m = make_model()
    m.build_model(data[0], pd.Series(target))
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match=r"finite positive|finite observed"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


@pytest.mark.parametrize(
    "name", ["date", "channel", "y_original_scale", "belief_factor"]
)
def test_reserved_names_leave_graph_unchanged(built_model, name):
    m = built_model
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match=r"in use|reserved"):
        m.add_contribution_factor(name, ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names
    assert not m.model.potentials


@pytest.mark.parametrize("name", ["chain", "draw", "sample"])
def test_sampling_dimension_names_are_reserved(built_model, name):
    m = built_model
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="reserved"):
        m.add_contribution_factor(name, ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names
    assert not m._contribution_factors.specs


@pytest.mark.parametrize("channels", [np.array(["search"]), pd.Index(["search"])])
def test_channel_collections(built_model, channels):
    m = built_model
    m.add_contribution_factor("belief", channels, "share", Prior("Normal"))
    assert np.isfinite(evaluate(m.model, [m.model["belief"]])[0])
    assert "channel_contribution_original_scale" not in m.model.named_vars


def test_trend_effect_supported_before_factors(data):
    m = make_model()
    m.add_mu_effect(
        LinearTrendEffect(trend=LinearTrend(n_changepoints=2), prefix="trend")
    )
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert np.isfinite(evaluate(m.model, [m.model["belief"]])[0])


@pytest.mark.parametrize(
    "prefix, match",
    [
        ("indirect", r"contribution node .* was not found"),
        (None, "inspectable MuEffects"),
    ],
)
def test_unregistered_custom_effect_rejected_without_mutation(data, prefix, match):
    class DirectSpendEffect(MuEffect):
        prefix: str | None = "indirect"

        def create_data(self, mmm):
            pass

        def create_effect(self, mmm):
            return 0.2 * mmm.model["channel_data"].sum("channel")

        def set_data(self, mmm, model, X):
            pass

    m = make_model()
    m.add_mu_effect(DirectSpendEffect(prefix=prefix))
    m.build_model(*data)
    names = set(m.model.named_vars)
    before = evaluate(m.model, [m.model.logp()])
    with pytest.raises(ValueError, match=match):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names
    assert m._contribution_factors.specs == []
    np.testing.assert_allclose(evaluate(m.model, [m.model.logp()]), before)


def test_spend_dependent_effect_rejected(funnel_identity_fitted_mmm):
    m = copy.deepcopy(funnel_identity_fitted_mmm)
    m.idata = None
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="spend-dependent"):
        m.add_contribution_factor("belief", ["channel_1"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_total_rejects_zero_target_scaling(data):
    m = make_model()
    m.build_model(data[0], np.zeros(len(data[0])))
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="positive target scaling"):
        m.add_contribution_factor("total", ["search"], "total", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_factor_rejects_positive_placeholder_target(data):
    m = make_model(model_config={"likelihood": LogNormalPrior(std=0.1)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.sample_prior_predictive(data[0], samples=2, random_seed=123)
    assert m._target_is_placeholder
    with pytest.raises(ValueError, match="placeholder target"):
        m.add_contribution_factor("total", ["search"], "total", Prior("Normal"))


# Training-data lifecycle


def test_frozen_reference_after_data_update(data):
    X, y = data
    m = make_model()
    m.build_model(X, y)
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    before = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )
    # Change both dates and data, as prediction and optimizer windows do.
    with m.model:
        pm.set_data(
            {"channel_data": np.full((8, 2), 1000.0), "target_data": np.full(8, 999.0)},
            coords={"date": pd.date_range("2026-01-01", periods=8)},
        )
    after = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )
    np.testing.assert_allclose(after, before)
    # Adding another component after prediction must still use training inputs.
    m.add_contribution_factor(
        "second", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    np.testing.assert_allclose(evaluate(m.model, [m.model["second"]])[0], before[0])


def test_training_graph_is_captured_only_once(built_model):
    m = built_model
    state = m._contribution_factors
    assert not state.inputs
    assert state.frozen_graph is None

    with pytest.raises(ValueError, match="unknown channel"):
        m.add_contribution_factor("invalid", ["unknown"], "total", Prior("Normal"))
    assert not state.inputs
    assert state.frozen_graph is None

    m.add_contribution_factor("first", ["search"], "total", Prior("Normal"))
    graph, inputs = state.frozen_graph, state.inputs
    assert graph is not None
    assert inputs
    m.add_contribution_factor("second", ["tiktok"], "total", Prior("Normal"))
    assert state.frozen_graph is graph
    assert state.inputs is inputs


def test_first_factor_after_data_update_uses_training_inputs(data):
    X, y = data
    m = make_model(time_varying_media=True)
    m.build_model(X, y)
    contribution, scale = evaluate(
        m.model, [m.model["channel_contribution"], m.model["target_scale"]]
    )
    expected = (contribution[y.notna(), 0] * scale).sum()

    future = pd.date_range("2026-01-01", periods=8)
    changes = {
        "channel_data": np.full((8, 2), 1000.0),
        "target_data": np.full(8, 999.0),
        "channel_scale": np.array([3.0, 7.0]),
        "target_scale": np.array(0.0),
        "time_index": np.arange(100, 108),
    }
    pm.set_data(changes, coords={"date": future}, model=m.model)
    m.add_contribution_factor("belief", ["search"], "total", Prior("Normal"))

    np.testing.assert_allclose(evaluate(m.model, [m.model["belief"]])[0], expected)
    np.testing.assert_array_equal(m.model.coords["date"], future)
    for name, values in changes.items():
        np.testing.assert_array_equal(m.model[name].get_value(), values)


def test_log_link_first_factor_uses_historical_effect_data(data):
    X, y = data
    X = X.assign(external=np.arange(len(X), dtype=float))
    m = make_model(link="log")
    m.add_mu_effect(
        ControlMuEffect(
            data_vars=["external"], prefix="macro", prior=Prior("Normal", mu=0.2)
        )
    )
    m.build_model(X, y.fillna(25.0))
    model = m.model
    mu, media, scale = evaluate(
        model, [model[n] for n in ("mu", "channel_contribution", "target_scale")]
    )
    expected = (scale * (np.exp(mu) - np.exp(mu - media.sum(axis=-1)))).sum()

    pm.set_data({"external": X.external.to_numpy() + 3}, model=model)
    m.add_contribution_factor(
        "media", m.channel_columns, "total", Prior("Normal"), central_tendency="median"
    )

    actual, live_mu = evaluate(model, [model["media"], model["mu"]])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(live_mu - mu, 0.6)


@pytest.mark.parametrize("change", ["spend", "target", "missingness", "date"])
def test_fit_rejects_changed_training_cells(data, change, mock_pymc_sample):
    X, y = data
    m = make_model()
    m.build_model(X, y)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    original_model = m.model
    if change == "spend":
        X = X.assign(search=X.search * 2)
    elif change == "target":
        y = y + 10
    elif change == "missingness":
        y = y.fillna(0)
    else:
        X = X.assign(date=X.date + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="original training cells"):
        m.fit(X, y)
    assert m.idata is None
    assert m.model is original_model


def test_explicit_rebuild_clears_factors_and_refit_clears_saved_state(
    data, mock_pymc_sample
):
    X, y = data
    m = make_model()
    m.build_model(X, y)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    fitted = m.fit(X, y)
    assert "contribution_factors" in fitted.attrs

    X = X.assign(search=X.search * 2)
    m.build_model(X, y.fillna(0))
    assert not m._contribution_factors.specs
    assert "belief" not in m.model.named_vars
    assert not m.model.potentials
    refitted = m.fit(X, y.fillna(0))
    assert "contribution_factors" not in refitted.attrs


def test_post_fit_addition_rejected(data, mock_pymc_sample):
    m = make_model()
    m.fit(*data)
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="before fitting"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_time_slice_cv_rejects_rebinding_historical_factors(data, built_model):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    cv = TimeSliceCrossValidator(n_init=3, forecast_horizon=1, date_column="date")
    with pytest.raises(ValueError, match="time-slice cross-validation"):
        cv.run(*data, mmm=m)
    assert "belief" in m.model.named_vars


def test_factor_rebuild_invalidates_compiled_evaluator_cache(data, built_model):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    previous = m._incrementality_evaluator_cache()
    m.build_model(*data)
    assert m._incrementality_evaluator_cache() is not previous


# Persistence


def test_ordinary_save_omits_factor_state(data, tmp_path, mock_pymc_sample):
    m = make_model()
    m.fit(*data)
    path = tmp_path / "ordinary.nc"
    m.save(path)
    loaded = MMM.load(path)
    assert "contribution_factors" not in loaded.idata.attrs
    assert not loaded.model.potentials


@pytest.mark.parametrize("groups", [None, ["posterior", "fit_data"]])
def test_save_load_restore_original_missingness(
    data, tmp_path, mock_pymc_sample, groups
):
    X, y = data
    y = y.copy()
    y.iloc[1] = 0.0
    m = make_model()
    m.build_model(X, y)
    point = m.model.initial_point()
    observed = y.notna().to_numpy()
    contribution, target_scale = evaluate(
        m.model, [m.model["channel_contribution"], m.model["target_scale"]], point
    )
    totals = (contribution[observed] * target_scale).sum(axis=0)
    expected = [totals.sum(), totals[0] / y.sum()]
    expected_logp = norm.logpdf(expected, loc=[50, 0.25], scale=[10, 0.15])
    m.add_contribution_factor(
        "media_total",
        ["search", "tiktok"],
        "total",
        density=Prior("Normal", mu=50, sigma=10),
    )
    m.add_contribution_factor(
        "search_share",
        ["search"],
        "share",
        density=Prior("Normal", mu=0.25, sigma=0.15),
    )
    m.fit(X, y)
    assert "contribution_factor_data" not in m.idata.children
    path = tmp_path / "belief.nc"
    m.save(path, groups=groups)
    loaded = MMM.load(path)

    def check_factors(model):
        assert [p.name for p in model.potentials] == [
            "media_total_factor",
            "search_share_factor",
        ]
        aggregates = evaluate(
            model, [model["media_total"], model["search_share"]], point
        )
        logp = evaluate(model, model.logp(vars=model.potentials, sum=False), point)
        np.testing.assert_allclose(aggregates, expected)
        np.testing.assert_allclose(logp, expected_logp)

    check_factors(m.model)
    check_factors(loaded.model)
    loaded.build_from_idata(loaded.idata)
    check_factors(loaded.model)
    assert np.isfinite(loaded.model.compile_dlogp()(point)).all()
    np.testing.assert_array_equal(loaded.idata.fit_data.y, y)
    model = loaded.model
    with pytest.raises(ValueError, match="original training cells"):
        loaded.fit(X, y.fillna(0))
    loaded.fit(X, y)
    assert loaded.model is model
    np.testing.assert_array_equal(loaded.idata.fit_data.y, y)


def test_log_link_panel_factors_freeze_training_inputs_and_round_trip(
    labeled_panel, tmp_path, mock_pymc_sample
):
    _, X, y = labeled_panel
    X = X.assign(promo=np.linspace(0.5, 2, len(X)))
    y = y.fillna(25.0)
    m = make_model(
        link="log",
        dims=("region", "product"),
        control_columns=["promo"],
        scaling={"target": {"method": "max", "dims": ()}},
    )
    m.build_model(X, y)
    model = m.model
    point = model.initial_point()
    point["gamma_control"] = np.full_like(point["gamma_control"], 0.35)
    point["y_sigma_log__"] = np.log([[0.25, 0.5], [0.75, 1.0]])
    mu, media, scale, sigma = evaluate(
        model,
        [model[n] for n in ("mu", "channel_contribution", "target_scale", "y_sigma")],
        point,
    )
    assert np.unique(scale).size > 1
    median = scale * (np.exp(mu) - np.exp(mu - media.sum(axis=-1)))
    expected = [(median * np.exp(sigma**2 / 2)).sum(), median.sum()]
    density = Prior("Normal", mu=50, sigma=100)

    names = ("channel_data", "channel_scale", "control_data", "target_scale")
    training = {name: model[name].get_value() for name in names}
    dates = m.model_coords["date"].copy()
    future = dates + np.timedelta64(365, "D")
    # Replace live inputs before the first freeze and again before the next factor.
    live = {name: np.full_like(values, 4.0) for name, values in training.items()}
    pm.set_data(live, coords={"date": future}, model=model)
    m.add_contribution_factor("media_mean", m.channel_columns, "total", density)

    live["control_data"] *= 2
    pm.set_data(live, model=model)
    m.add_contribution_factor(
        "media_median", m.channel_columns, "total", density, central_tendency="median"
    )
    factor_names = ("media_mean", "media_median")
    np.testing.assert_allclose(
        evaluate(model, [model[n] for n in factor_names], point), expected
    )
    np.testing.assert_array_equal(model.coords["date"], future)
    for name, values in live.items():
        np.testing.assert_array_equal(model[name].get_value(), values)

    m.fit(X, y, random_seed=123)
    np.testing.assert_array_equal(model.coords["date"], dates)
    for name, values in training.items():
        np.testing.assert_array_equal(model[name].get_value(), values)
    path = tmp_path / "log-link-factors.nc"
    m.save(path)
    loaded = MMM.load(path)
    np.testing.assert_allclose(
        evaluate(loaded.model, [loaded.model[n] for n in factor_names], point),
        expected,
    )
    logp = loaded.model.logp(vars=loaded.model.potentials, sum=False)
    np.testing.assert_allclose(
        evaluate(loaded.model, logp, point), norm.logpdf(expected, 50, 100)
    )


def test_dataset_with_unused_data_round_trips_with_factor(
    data, tmp_path, mock_pymc_sample
):
    X, y = data
    m = make_model()
    ds = xr.Dataset(
        {
            "_channel": (("date", "channel"), X[m.channel_columns].to_numpy()),
            "_target": ("date", y.to_numpy()),
            "notes": ("date", ["unused"] * len(X)),
        },
        coords={"date": X.date, "channel": m.channel_columns},
    )
    m.build_model(ds)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    m.fit(ds)
    expected = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )

    path = tmp_path / "selected-groups.nc"
    m.save(path, groups=["posterior", "fit_data"])
    loaded = MMM.load(path)
    assert "notes" not in loaded.idata.fit_data.data_vars
    assert [potential.name for potential in loaded.model.potentials] == [
        "belief_factor"
    ]
    np.testing.assert_allclose(
        evaluate(
            loaded.model,
            [loaded.model["belief"], loaded.model.logp(vars=loaded.model.potentials)],
        ),
        expected,
    )


@pytest.mark.parametrize(
    "layout",
    [
        ("date", "region", "product", "channel"),
        ("region", "channel", "date", "product"),
        ("channel", "product", "date", "region"),
    ],
)
@pytest.mark.parametrize("permute_labels", [False, True])
def test_equivalent_named_axes_fit_and_persist(
    labeled_panel,
    layout,
    permute_labels,
    tmp_path,
    mock_pymc_sample,
):
    """Both reference identity and frozen input values respect dimension names."""
    ds, X, y = labeled_panel
    if permute_labels:
        ds = ds.sel(region=["B", "A"], product=["q", "p"])
    original = ds.transpose(*layout)
    m = make_model(dims=("region", "product"))
    m.build_model(original)
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    expected = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )
    m.fit(original.transpose("product", "date", "region", "channel"))
    np.testing.assert_allclose(
        evaluate(m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]),
        expected,
    )
    # Sample generation is mocked; the valid wide fit_data, graph round-trip,
    # missing-cell mask and named frozen inputs are persisted and restored for real.
    m.fit(X, y)
    path = tmp_path / "named-axes.nc"
    m.save(path)
    loaded = MMM.load(path)
    assert len(loaded.model.potentials) == 1
    np.testing.assert_allclose(
        evaluate(
            loaded.model,
            [loaded.model["belief"], loaded.model.logp(vars=loaded.model.potentials)],
        ),
        expected,
    )
    loaded.fit(original)
    assert len(loaded.model.potentials) == 1
    np.testing.assert_allclose(
        evaluate(loaded.model, [loaded.model["belief"]])[0], expected[0]
    )
    assert np.isfinite(loaded.model.compile_dlogp()(loaded.model.initial_point())).all()
    with pytest.raises(ValueError, match="original training"):
        loaded.fit(original.assign(_channel=original._channel + 1))


def test_unknown_factor_version_preserves_existing_model(data, built_model):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    model = m.model
    before = evaluate(model, [model["belief"], model.logp()])
    broken = xr.DataTree.from_dict({"fit_data": m.create_fit_data(*data)})
    broken.attrs.update(m.create_idata_attrs())
    metadata = json.loads(broken.attrs["contribution_factors"])
    metadata["version"] = 2
    broken.attrs["contribution_factors"] = json.dumps(metadata)
    with pytest.raises(
        ValueError, match="Unsupported contribution-factor serialization version"
    ):
        m.build_from_idata(broken)
    assert m.model is model
    assert m.idata is None
    np.testing.assert_allclose(
        evaluate(m.model, [m.model["belief"], m.model.logp()]), before
    )


def test_load_factors_from_unbalanced_panel_without_posterior(
    labeled_panel, tmp_path, mock_pymc_sample
):
    ds, X, y = labeled_panel
    ds["_channel"] = ds["_channel"].where(ds["_target"].notnull())
    m = make_model(dims=("region", "product"))
    m.build_model(ds.sel(region=["B", "A"], product=["q", "p"]))
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    expected = evaluate(m.model, [m.model["belief"]])[0]
    m.fit(X.loc[y.notna()], y.dropna())
    path = tmp_path / "without-posterior.nc"
    m.save(str(path), groups=["fit_data"])
    loaded = MMM.load(str(path))
    assert loaded.idata.fit_data.y.isnull().sum().item() == 1
    np.testing.assert_array_equal(loaded.model_coords["region"], ["B", "A"])
    np.testing.assert_array_equal(loaded.model_coords["product"], ["q", "p"])
    np.testing.assert_allclose(
        evaluate(loaded.model, [loaded.model["belief"]])[0], expected
    )


def test_factor_reference_with_supplementary_effect_data(
    data, tmp_path, mock_pymc_sample
):
    X, y = data
    X = X.assign(external=np.arange(len(X), dtype=float))
    m = make_model()
    m.add_mu_effect(ControlMuEffect(data_vars=["external"], prefix="macro"))
    m.build_model(X, y)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    expected = evaluate(m.model, [m.model["belief"]])[0]
    with pytest.raises(ValueError, match="original training cells"):
        m.fit(X.assign(external=100.0), y)
    m.fit(X, y)
    path = tmp_path / "supplementary-data.nc"
    m.save(str(path))
    loaded = MMM.load(str(path))
    np.testing.assert_allclose(
        evaluate(loaded.model, [loaded.model["belief"]])[0], expected
    )
    names = ("channel_data", "target_scaled", "external")
    training = {name: loaded.model[name].get_value() for name in names}
    future = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=len(X) + 1),
            "search": 100.0,
            "tiktok": 200.0,
            "external": 300.0,
        }
    )
    loaded.sample_posterior_predictive(
        future, clone_model=False, extend_idata=False, random_seed=123
    )
    np.testing.assert_array_equal(loaded.model.coords["date"], future.date)
    assert not loaded.model["target_scaled"].get_value().any()

    def sample(**kwargs):
        model = pm.modelcontext(None)
        np.testing.assert_array_equal(model.coords["date"], X.date)
        for name, values in training.items():
            np.testing.assert_array_equal(model[name].eval(), values)
        np.testing.assert_allclose(evaluate(model, [model["belief"]])[0], expected)
        return mock_sample(**kwargs)

    with patch("pymc.sample", side_effect=sample):
        loaded.sample_effective_prior(prior_predictive=False)
        np.testing.assert_array_equal(loaded.model.coords["date"], future.date)
        refit = loaded.fit(X, y)
    np.testing.assert_array_equal(refit.fit_data.y, y)
    np.testing.assert_array_equal(refit.fit_data.date, X.date)


@pytest.mark.parametrize(
    ("link", "add_after_data_change"),
    [("log", False), ("log", True), ("identity", False)],
)
def test_event_calendars_keep_sales_and_contribution_factors_aligned(
    data, tmp_path, link, add_after_data_change
):
    X, y = data
    if link == "log":
        y = y.fillna(25.0)
    dates = pd.DatetimeIndex(X.date)
    future = pd.DataFrame(
        {"date": pd.date_range(dates[1], periods=7), "search": 8.0, "tiktok": 10.0}
    )
    event_date = dates[2]
    references = {"holidays": dates[0], "promotions": dates[2]}

    def build(second_reference):
        m = make_model(link=link)
        for prefix, reference in zip(
            references, [dates[0], second_reference], strict=True
        ):
            m.add_mu_effect(
                EventAdditiveEffect(
                    df_events=pd.DataFrame(
                        {
                            "name": [prefix],
                            "start_date": [event_date],
                            "end_date": [event_date],
                        }
                    ),
                    prefix=prefix,
                    reference_date=reference.date().isoformat(),
                    effect=EventEffect(
                        basis=GaussianBasis(
                            priors={"sigma": Prior("Gamma", mu=1, sigma=0.2)}
                        ),
                        effect_size=Prior("Normal", mu=0.5, sigma=0.3),
                        dims=prefix,
                    ),
                )
            )
        m.build_model(X, y)
        return m

    control = build(dates[0])
    m = build(references["promotions"])
    point = control.model.initial_point()
    changed_point = {
        **point,
        "saturation_beta_log__": point["saturation_beta_log__"] + 0.15,
    }
    effect_names = [f"{prefix}_total_effect" for prefix in references]
    observed = y.notna().to_numpy()
    control_likelihood = control.model.compile_logp(vars=control.model.observed_RVs)
    expected = []
    for sample_point in [point, changed_point]:
        intercept, media, scale, *events = evaluate(
            control.model,
            [
                control.model[name]
                for name in [
                    "intercept_contribution",
                    "channel_contribution",
                    "target_scale",
                    *effect_names,
                ]
            ],
            sample_point,
        )
        distance = (dates - event_date).days
        for prefix, contribution in zip(references, events, strict=True):
            sigma = np.exp(sample_point[f"{prefix}_sigma_log__"])
            size = sample_point[f"{prefix}_effect_size"]
            np.testing.assert_allclose(
                contribution, size * norm.pdf(distance, scale=sigma)
            )
        baseline = intercept + sum(events)
        mu = baseline + media.sum(axis=-1)
        difference = (
            np.exp(mu) - np.exp(baseline) if link == "log" else media.sum(axis=-1)
        )
        expected.append(
            (sample_point, events, mu, (scale * difference[observed]).sum())
        )
    assert expected[0][-1] != pytest.approx(expected[1][-1])

    def assert_historical(model, *, sales):
        np.testing.assert_array_equal(model.coords["date"], dates)
        np.testing.assert_array_equal(model["target_data"].eval(), y.fillna(0.0))
        np.testing.assert_array_equal(model["days"].eval(), (dates - dates[0]).days)
        np.testing.assert_array_equal(
            model["promotions_days"].eval(), (dates - dates[2]).days
        )
        assert [factor.name for factor in model.potentials] == ["belief_factor"]
        factor_logp = model.compile_logp(vars=model.potentials)
        if sales:
            sales_logp = model.compile_logp(vars=model.observed_RVs)
        else:
            assert not model.observed_RVs
        for sample_point, events, mu, total in expected:
            *effects, actual_mu, actual_total = evaluate(
                model,
                [model[name] for name in [*effect_names, "mu", "belief"]],
                sample_point,
            )
            np.testing.assert_allclose(effects, events)
            np.testing.assert_allclose(actual_mu, mu)
            np.testing.assert_allclose(actual_total, total)
            np.testing.assert_allclose(
                factor_logp(sample_point), norm.logpdf(total, loc=100, scale=150)
            )
            if sales:
                np.testing.assert_allclose(
                    sales_logp(sample_point), control_likelihood(sample_point)
                )

    if add_after_data_change:
        # Follow the prediction setters before a posterior exists.
        future_data = m._posterior_predictive_data_transformation(
            X=future, include_last_observations=False
        )
        m._set_xarray_data(dataset_xarray=future_data, model=m.model)
        for effect in m.mu_effects:
            effect.set_data(m, m.model, future_data)
    m.add_contribution_factor(
        "belief",
        m.channel_columns,
        "total",
        Prior("Normal", mu=100, sigma=150),
        central_tendency="median",
    )
    np.testing.assert_array_equal(m._contribution_factors.mask, observed)

    def check_effective_prior():
        live_model = m.model
        fitted_idata = m.idata
        live_dates = live_model.coords["date"]
        live_inputs = {
            variable.name: variable.get_value().copy()
            for variable in live_model.data_vars
        }

        def sample_prior(**kwargs):
            prior_model = pm.modelcontext(None)
            assert_historical(prior_model, sales=False)
            return xr.DataTree.from_dict(
                {
                    "posterior": xr.Dataset(
                        {"belief": (("chain", "draw"), [[expected[0][-1]]])}
                    )
                }
            )

        with patch("pymc.sample", side_effect=sample_prior) as sample:
            result = m.sample_effective_prior(prior_predictive=False)
        sample.assert_called_once()
        assert result.prior.belief.item() == expected[0][-1]
        assert m.model is live_model and m.idata is fitted_idata
        assert m.model.coords["date"] == live_dates
        for name, values in live_inputs.items():
            np.testing.assert_array_equal(m.model[name].get_value(), values)

    def sample(**kwargs):
        assert_historical(pm.modelcontext(None), sales=True)
        return mock_sample(**kwargs)

    def forecast(clone_model):
        prediction = m.sample_posterior_predictive(
            future,
            var_names=effect_names,
            clone_model=clone_model,
            extend_idata=False,
            combined=False,
            random_seed=123,
        )
        np.testing.assert_array_equal(prediction.date, future.date)
        for prefix in references:
            sigma = m.posterior[f"{prefix}_sigma"]
            size = m.posterior[f"{prefix}_effect_size"]
            offsets = xr.DataArray(
                (future.date - event_date).dt.days.to_numpy(), dims="date"
            )
            expected_event = (
                size
                * np.exp(-0.5 * (offsets / sigma) ** 2)
                / (np.sqrt(2 * np.pi) * sigma)
            )
            xr.testing.assert_allclose(
                prediction[f"{prefix}_total_effect"],
                expected_event.transpose("chain", "draw", "date").assign_coords(
                    date=prediction.date
                ),
            )

    check_effective_prior()
    with patch("pymc.sample", side_effect=sample) as sampler:
        m.fit(X, y, draws=3, tune=2, chains=1, random_seed=123)
        forecast(clone_model=True)
        np.testing.assert_array_equal(m.model.coords["date"], dates)
        forecast(clone_model=False)
        np.testing.assert_array_equal(m.model.coords["date"], future.date)
        np.testing.assert_allclose(
            evaluate(m.model, [m.model["belief"]], point)[0], expected[0][-1]
        )
        check_effective_prior()
        refit = m.fit(X, y, draws=3, tune=2, chains=1, random_seed=123)
    assert sampler.call_count == 2
    np.testing.assert_array_equal(refit.fit_data.date, dates)
    np.testing.assert_array_equal(refit.fit_data.y, y)
    path = tmp_path / "event-factor.nc"
    m.save(str(path))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="The saved posterior may have used a shared event calendar"
        )
        loaded = MMM.load(str(path))
    np.testing.assert_array_equal(loaded.idata.fit_data.y, y)
    np.testing.assert_array_equal(loaded._contribution_factors.mask, observed)
    assert_historical(loaded.model, sales=True)


@pytest.mark.parametrize("initial_reversed", [False, True])
@pytest.mark.parametrize("input_format", ["dataset", "frame", "string_dates_dataset"])
def test_fit_and_load_preserve_original_temporal_sequence(
    labeled_panel, initial_reversed, input_format, tmp_path, mock_pymc_sample
):
    ds, X, y = labeled_panel
    if input_format == "string_dates_dataset":
        ds = ds.assign_coords(date=ds.indexes["date"].strftime("%Y-%m-%d"))
    if initial_reversed:
        ds = ds.isel(date=slice(None, None, -1)).sel(
            region=["B", "A"], product=["q", "p"]
        )
    m = make_model(dims=("region", "product"), date_column="week")
    m.build_model(ds)
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    dates = m.model_coords["date"].copy()
    expected = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )
    if input_format == "frame":
        X = X.drop(columns="date").assign(week=X.date.dt.strftime("%Y-%m-%d"))
        m.fit(X.iloc[::-1], y.iloc[::-1])
    else:
        m.fit(ds.isel(date=slice(None, None, -1)))
    np.testing.assert_array_equal(m.model_coords["date"], dates)
    np.testing.assert_array_equal(m.model_coords["region"], ds.region.values)
    np.testing.assert_array_equal(m.model_coords["product"], ds.product.values)
    np.testing.assert_allclose(
        evaluate(m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]),
        expected,
    )
    path = tmp_path / "date-order.nc"
    np.testing.assert_array_equal(m.idata.fit_data.week, dates)
    m.save(path, groups=["fit_data"])
    loaded = MMM.load(path)
    np.testing.assert_array_equal(
        loaded.model_coords["date"], pd.to_datetime(dates).to_numpy()
    )
    np.testing.assert_allclose(
        evaluate(
            loaded.model,
            [loaded.model["belief"], loaded.model.logp(vars=loaded.model.potentials)],
        ),
        expected,
    )


# Prediction and optimization


def test_registering_factor_discards_stale_prior_before_fit_and_save(
    data, built_model, mock_pymc_sample, tmp_path
):
    m = built_model
    m.sample_prior_predictive(*data, samples=4, random_seed=123)
    m.idata["custom_group"] = xr.Dataset({"value": 1})
    previous = m.idata.copy(deep=True)
    stale_groups = {"prior", "prior_predictive"}
    assert stale_groups <= m.idata.children.keys()

    with pytest.raises(ValueError, match="unknown channel"):
        m.add_contribution_factor("belief", ["unknown"], "share", Prior("Normal"))
    xr.testing.assert_identical(m.idata, previous)

    with pytest.warns(UserWarning, match="Discarded stale prior"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    xr.testing.assert_identical(m.idata, previous.drop_nodes(stale_groups))

    m.fit(*data)
    assert "belief" in m.idata.posterior
    assert not stale_groups.intersection(m.idata.children)
    path = tmp_path / "mmm.nc"
    m.save(path)
    with xr.open_datatree(path) as saved:
        assert "belief" in saved.posterior
        assert not stale_groups.intersection(saved.children)


@pytest.mark.parametrize("extra_potential", [False, True])
def test_predictive_warning_is_specific_to_unclassified_potentials(
    data, built_model, mock_pymc_sample, extra_potential
):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    if extra_potential:
        with m.model:
            pm.Potential("unclassified", pm.math.constant(0.0))
    with pytest.raises(ValueError, match="Use sample_effective_prior"):
        m.sample_prior_predictive(*data, samples=2, random_seed=123)
    m.fit(*data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        m.sample_posterior_predictive(data[0], extend_idata=False, random_seed=123)
    assert (
        any("The effect of Potentials" in str(w.message) for w in caught)
        == extra_potential
    )


def test_public_prediction_optimizer_and_effective_prior(
    data, built_model, mock_pymc_sample
):
    m = built_model
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    m.fit(*data)
    point = m.model.initial_point()
    before = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)], point
    )
    future = data[0].assign(
        date=pd.date_range("2026-01-01", periods=5), search=100.0, tiktok=200.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.sample_posterior_predictive(future, extend_idata=False, random_seed=123)
        result = m.budget_optimizer("2026-01-01", "2026-01-03").allocate_budget(
            total_budget=30.0
        )
    assert result is not None
    np.testing.assert_allclose(
        evaluate(
            m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)], point
        ),
        before,
    )
    posterior = m.idata.posterior.dataset.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = m.sample_effective_prior(
            draws=3,
            tune=3,
            chains=1,
            cores=1,
            random_seed=123,
            progressbar=False,
            compute_convergence_checks=False,
        )
    assert "prior" in draws
    assert draws.prior_predictive[m.output_var].sizes["draw"] == 3
    xr.testing.assert_equal(
        m.idata.posterior.dataset[list(posterior.data_vars)], posterior
    )


# Effective-prior sampling


def test_effective_prior_removes_sales_likelihood_retains_factors(built_model):
    m = built_model
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )

    def inspect_model(**kwargs):
        prior_model = pm.modelcontext(None)
        assert not prior_model.observed_RVs
        point = prior_model.initial_point()
        assert np.isfinite(prior_model.compile_dlogp()(point)).all()
        actual = prior_model.compile_logp()(point)
        parameter_logp = evaluate(
            prior_model, [prior_model.logp(vars=prior_model.free_RVs)], point
        )[0]
        share = evaluate(prior_model, [prior_model["belief"]], point)[0]
        np.testing.assert_allclose(
            actual - parameter_logp, norm.logpdf(share, 0.3, 0.1)
        )
        return xr.DataTree.from_dict(
            {"posterior": xr.Dataset({"belief": (("chain", "draw"), [[share]])})}
        )

    with patch("pymc.sample", side_effect=inspect_model):
        result = m.sample_effective_prior(prior_predictive=False)
    assert "prior" in result and "posterior" not in result
    assert "prior_predictive" not in result


def test_effective_prior_panel_target_and_predictive_parameter_preservation(
    labeled_panel,
):
    ds, _, _ = labeled_panel
    m = make_model(
        dims=("region", "product"),
        model_config={"likelihood": Prior("Normal", sigma=0.001)},
        scaling={"target": {"method": "max", "dims": ()}},
    )
    m.build_model(ds)
    m.add_original_scale_contribution_variable(["channel_contribution"])
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    point = m.model.initial_point()
    before = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)], point
    )

    def check_sampling_target(**kwargs):
        sampling = pm.modelcontext(None)
        assert not sampling.observed_RVs
        np.testing.assert_allclose(
            evaluate(
                sampling,
                [sampling["belief"], sampling.logp(vars=sampling.potentials)],
                point,
            ),
            before,
        )
        # Forward draws here supply test values, not an effective-prior approximation.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            forward = pm.sample_prior_predictive(draws=4, random_seed=123)
        forward["posterior"] = forward.prior.dataset
        return forward.drop_nodes("prior")

    seed = [89, 123]
    with patch("pymc.sample", side_effect=check_sampling_target):
        result = m.sample_effective_prior(random_seed=seed, progressbar=False)
        replay = m.sample_effective_prior(random_seed=seed, progressbar=False)
    outcomes = result.prior_predictive[m.output_var]
    assert set(outcomes.dims) == {"chain", "draw", "date", "region", "product"}
    for dim in ("date", "region", "product"):
        xr.testing.assert_equal(outcomes[dim], ds[dim])
    scale = ds["_target"].max("date")
    residuals = outcomes - result.prior.mu
    # The likelihood adds small noise around each sampled mean on the model scale.
    assert float(np.abs(residuals).max()) < 0.005
    assert float(np.abs(residuals).max()) > 0.0005
    xr.testing.assert_identical(outcomes, replay.prior_predictive[m.output_var])
    wrapper = MMMIDataWrapper(result)
    xr.testing.assert_allclose(wrapper.get_target_scale(), scale)
    xr.testing.assert_allclose(wrapper.get_predictive_target("prior"), outcomes * scale)


def test_effective_prior_rejects_target_override(built_model):
    m = built_model
    with pytest.raises(ValueError, match="controls its model"):
        m.sample_effective_prior(model=m.model)


def test_effective_prior_predictive_rejects_partial_parameter_traces(built_model):
    m = built_model
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    with patch("pymc.sample") as sample:
        with pytest.raises(ValueError, match=r"y_sigma.*prior_predictive=False"):
            m.sample_effective_prior(var_names=["belief"])
        sample.assert_not_called()


def test_effective_prior_preserves_user_parameters_and_deterministics(built_model):
    m = built_model
    m.add_original_scale_contribution_variable(["y"])
    with m.model:
        extra = pmd.Normal("extra_parameter", mu=1, sigma=2)
        pmd.Deterministic("extra_squared", extra**2)
        pmd.Deterministic("target_total", m.model["y_original_scale"].sum())
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))

    def inspect(**kwargs):
        sampling = pm.modelcontext(None)
        assert "extra_parameter" in {v.name for v in sampling.free_RVs}
        assert "extra_squared" in sampling.named_vars
        assert "y_original_scale" not in sampling.named_vars
        assert "target_total" not in sampling.named_vars
        assert not sampling.observed_RVs
        return xr.DataTree.from_dict({"posterior": xr.Dataset()})

    with patch("pymc.sample", side_effect=inspect):
        m.sample_effective_prior(prior_predictive=False)
    assert "target_total" in m.model.named_vars


@pytest.mark.parametrize("extra_term", ["potential", "observation"])
def test_effective_prior_rejects_additional_calibration_terms(built_model, extra_term):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    with m.model:
        if extra_term == "potential":
            pm.Potential("external_calibration", pm.math.constant(0.0))
        else:
            pm.Normal("external_observation", observed=0.0)
    model = m.model
    names = set(model.named_vars)
    with pytest.raises(ValueError, match="additional likelihoods/Potentials"):
        m.sample_effective_prior()
    assert m.model is model
    assert set(model.named_vars) == names
    assert m.idata is None


def test_effective_prior_returns_prior_sampling_diagnostics(built_model):
    m = built_model
    m.add_original_scale_contribution_variable(["channel_contribution", "y"])
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    # A short real chain checks the sampling result contract, not convergence.
    result = m.sample_effective_prior(
        draws=8,
        tune=8,
        chains=1,
        cores=1,
        progressbar=False,
        compute_convergence_checks=False,
        random_seed=123,
    )
    assert "posterior" not in result
    # The positive channel-effect priors also exclude negative shares when
    # the additional weighting density itself has real-line support.
    assert bool((result.prior.belief >= 0).all())
    assert "sample_stats" not in result
    assert result.prior.sizes["draw"] == 8
    assert result.prior_predictive[m.output_var].sizes["draw"] == 8
    assert "channel_contribution_original_scale" in result.prior
    assert "y_original_scale" not in result.prior
    wrapper = MMMIDataWrapper(result)
    expected = result.prior_predictive[m.output_var] * m.scalers["_target"]
    xr.testing.assert_allclose(wrapper.get_predictive_target("prior"), expected)
    assert result.sample_stats_prior.sizes["draw"] == 8
    assert "diverging" in result.sample_stats_prior
    assert np.isfinite(result.prior.belief).all()
    assert m.idata is None


def test_effective_prior_merges_sampler_defaults(data):
    config = {"nuts_sampler": "numpyro", "draws": 777, "target_accept": 0.99}
    m = make_model(sampler_config=config)
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    with patch(
        "pymc.sample", return_value=xr.DataTree.from_dict({"posterior": xr.Dataset()})
    ) as sample:
        m.sample_effective_prior(prior_predictive=False, draws=12, random_seed=42)
    assert sample.call_args.kwargs == {**config, "draws": 12, "random_seed": 42}
    assert m.sampler_config == config


@pytest.mark.slow
def test_effective_prior_matches_independent_importance_weighting(built_model):
    """Prior-only MCMC agrees with forward draws weighted by the supplied density."""
    m = built_model
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.1, sigma=0.015)
    )
    with m.model, warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The effect of Potentials.*")
        forward = pm.sample_prior_predictive(
            draws=200_000, var_names=["belief"], random_seed=731
        )
    shares = forward.prior.belief.values.ravel()
    order = np.argsort(shares)
    weights = norm.pdf(shares[order], loc=0.1, scale=0.015)
    cdf = (weights.cumsum() - 0.5 * weights) / weights.sum()
    probabilities = [0.05, 0.25, 0.5, 0.75, 0.95]
    expected = np.interp(probabilities, cdf, shares[order])
    effective = m.sample_effective_prior(
        draws=1000,
        tune=1000,
        chains=2,
        cores=1,
        target_accept=0.95,
        random_seed=732,
        progressbar=False,
    )
    actual = np.quantile(effective.prior.belief.values, probabilities)
    # This tolerance accommodates Monte Carlo error while excluding unweighted
    # parameter-prior draws and sales-conditioned posterior draws.
    np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0)
    assert not effective.sample_stats_prior.diverging.any()


def test_effective_prior_restores_historical_inputs_after_public_prediction(
    data, built_model, mock_pymc_sample
):
    m = built_model
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    with m.model:
        extra_data = pmd.Data("user_data", np.array(3.0))
        pmd.Deterministic(
            "historical_user_sum", m.model["channel_data"].sum() + extra_data
        )
    expected = data[0][["search", "tiktok"]].to_numpy().sum() + 3.0
    m.fit(*data)
    future = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=8),
            "search": 100.0,
            "tiktok": 200.0,
        }
    )
    m.sample_posterior_predictive(
        future, clone_model=False, extend_idata=False, random_seed=123
    )
    live_model = m.model
    fitted_idata = m.idata

    def inspect(**kwargs):
        sampling = pm.modelcontext(None)
        assert len(sampling.coords["date"]) == len(data[0])
        np.testing.assert_allclose(
            evaluate(sampling, [sampling["historical_user_sum"]])[0], expected
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            prior = pm.sample_prior_predictive(draws=2, random_seed=123).prior.dataset
        return xr.DataTree.from_dict({"posterior": prior})

    with patch("pymc.sample", side_effect=inspect):
        result = m.sample_effective_prior(random_seed=123, progressbar=False)
    np.testing.assert_array_equal(
        result.prior_predictive[m.output_var].date, data[0]["date"]
    )
    assert m.model is live_model
    assert m.idata is fitted_idata
    np.testing.assert_array_equal(m.model.coords["date"], future["date"])


def test_effective_prior_without_factors_uses_training_inputs_after_prediction(
    data, mock_pymc_sample
):
    X, y = data
    # The training graph uses positional time indices even on an irregular grid.
    X = X.assign(date=X.date + pd.to_timedelta([0, 0, 1, 2, 2], unit="D"))
    m = make_model(time_varying_media=True)
    m.fit(X, y)
    names = (
        "channel_data",
        "target_data",
        "channel_scale",
        "target_scale",
        "time_index",
    )
    training = [m.model[name].get_value() for name in names]
    changes = {
        "channel_data": np.full((len(X), 2), 100.0),
        "channel_scale": np.array([3.0, 7.0]),
        "target_scale": np.array(2.0),
        "time_index": np.arange(len(X)) + 100,
    }
    pm.set_data(changes, model=m.model)
    future = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=8),
            "search": 100.0,
            "tiktok": 200.0,
        }
    )
    predicted = m.sample_posterior_predictive(
        future, clone_model=False, extend_idata=False, random_seed=123
    )
    np.testing.assert_array_equal(predicted.date, future.date)
    live_dates = m.model.coords["date"]

    def inspect(**kwargs):
        sampling = pm.modelcontext(None)
        np.testing.assert_array_equal(sampling.coords["date"], X.date)
        for name, expected in zip(names, training, strict=True):
            np.testing.assert_array_equal(sampling[name].eval(), expected)
        prior = pm.sample_prior_predictive(draws=2, random_seed=123).prior.dataset
        return xr.DataTree.from_dict({"posterior": prior})

    with patch("pymc.sample", side_effect=inspect):
        result = m.sample_effective_prior(random_seed=123, progressbar=False)
    np.testing.assert_array_equal(result.prior_predictive[m.output_var].date, X.date)
    np.testing.assert_array_equal(m.model.coords["date"], live_dates)
    for name, expected in changes.items():
        np.testing.assert_array_equal(m.model[name].get_value(), expected)


def test_effective_prior_with_permuted_control_axes(labeled_panel):
    ds, _, _ = labeled_panel
    ds["_control"] = xr.DataArray(
        np.arange(20, dtype=float).reshape(2, 2, 5, 1),
        dims=("product", "region", "date", "control"),
        coords={
            **{d: ds.coords[d] for d in ("product", "region", "date")},
            "control": ["promo"],
        },
    )
    m = make_model(dims=("region", "product"), control_columns=["promo"])
    m.build_model(ds)
    training = m.model["control_data"].get_value()
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    expected = evaluate(m.model, [m.model["belief"]])[0]

    def sample(**kwargs):
        model = pm.modelcontext(None)
        np.testing.assert_array_equal(model["control_data"].eval(), training)
        np.testing.assert_allclose(evaluate(model, [model["belief"]])[0], expected)
        return xr.DataTree.from_dict({"posterior": xr.Dataset()})

    with patch("pymc.sample", side_effect=sample):
        m.sample_effective_prior(prior_predictive=False)


class LengthDependentEffect(MuEffect):
    prefix: str = "calendar"
    vector: bool

    def create_data(self, mmm):
        pass

    def create_effect(self, mmm):
        from pytensor.tensor import arange
        from pytensor.xtensor import as_xtensor

        length = mmm.model.dim_lengths["date"]
        effect = (
            as_xtensor(0.1 * arange(length), dims=("date",))
            if self.vector
            else as_xtensor(0.25 * length)
        )
        return pmd.Deterministic(self.contribution_var_name, effect)

    def set_data(self, mmm, model, X):
        pass


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_factor_keeps_training_dim_lengths_during_forecast(
    data, mock_pymc_sample, vector
):
    from pytensor.tensor import grad

    X, y = data
    y = y.fillna(25.0)
    effect = LengthDependentEffect(vector=vector)
    m = make_model(link="log")
    m.add_mu_effect(effect)
    m.build_model(X, y)
    m.add_contribution_factor(
        "belief",
        ["search"],
        "share",
        Prior("Normal", mu=0.3, sigma=10.0),
        central_tendency="median",
    )
    fitted = m.fit(X, y, draws=3, chains=1, random_seed=61)
    model = m.model
    point = model.initial_point()
    logp = model.logp(vars=model.potentials)
    intercept = model.rvs_to_values[model["intercept_contribution"]]
    # d(log-density)/d(intercept) checks that the factor still uses the fitted RV.
    gradient = grad(logp, intercept).values
    check_factor = model.compile_fn(
        [logp, gradient], inputs=model.value_vars, on_unused_input="ignore"
    )
    share = evaluate(model, [model["belief"]], point)[0]
    expected = [norm.logpdf(share, 0.3, 10.0), -(share - 0.3) * share / 100.0]
    np.testing.assert_allclose(check_factor(point), expected)

    effect_name = effect.contribution_var_name
    for clone_model in (True, False):
        for length in (len(X), len(X) - 2, len(X) + 2):
            dates = pd.date_range("2026-01-01", periods=length)
            future = pd.DataFrame(
                {"date": dates, "search": np.arange(length) + 1.0, "tiktok": 3.0}
            )
            prediction = m.sample_posterior_predictive(
                future,
                var_names=["y", "belief", effect_name],
                sample_vars=["belief", effect_name],
                clone_model=clone_model,
                extend_idata=False,
                combined=False,
                random_seed=61,
            )
            np.testing.assert_array_equal(prediction.date, dates)
            np.testing.assert_allclose(
                prediction[effect_name],
                np.broadcast_to(
                    0.1 * np.arange(length) if vector else 0.25 * length,
                    prediction[effect_name].shape,
                ),
            )
            xr.testing.assert_allclose(prediction.belief, fitted.posterior.belief)
            np.testing.assert_allclose(check_factor(point), expected)

    if not vector:
        plan = m.create_optimization_model("2025-01-08", "2025-01-11")
        assert plan.dim_lengths["date"].eval() != len(X)
        np.testing.assert_allclose(evaluate(plan, [plan["belief"]], point)[0], share)

    refit = m.fit(X, y, draws=3, chains=1, random_seed=61)
    np.testing.assert_array_equal(model.coords["date"], X.date)
    xr.testing.assert_allclose(refit.posterior.belief, fitted.posterior.belief)
    np.testing.assert_allclose(check_factor(point), expected)


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_first_factor_recovers_dim_lengths_after_prefit_resize(data, vector):
    X, y = data
    y = y.fillna(25.0)
    m = make_model(link="log")
    m.add_mu_effect(LengthDependentEffect(vector=vector))
    m.build_model(X, y)
    model = m.model
    point = model.initial_point()
    mu, media, scale = evaluate(
        model, [model[n] for n in ("mu", "channel_contribution", "target_scale")], point
    )
    expected = (scale * (np.exp(mu) - np.exp(mu - media[:, 0]))).sum()

    dates = pd.date_range("2026-01-01", periods=len(X) + 2)
    future = pd.DataFrame({"date": dates, "search": 6.0, "tiktok": 3.0})
    forecast_data = m._posterior_predictive_data_transformation(
        future, include_last_observations=False
    )
    m._set_xarray_data(dataset_xarray=forecast_data, model=model)
    m.add_contribution_factor(
        "belief", ["search"], "total", Prior("Normal"), central_tendency="median"
    )

    np.testing.assert_array_equal(model.coords["date"], dates)
    np.testing.assert_allclose(evaluate(model, [model["belief"]], point)[0], expected)
