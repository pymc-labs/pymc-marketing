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
"""Statistical and lifecycle contract for fixed-training contribution factors."""

import copy
import warnings

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from scipy.stats import norm

from pymc_marketing.mmm.scaling import DataDerivedScaling, Scaling
from tests.mmm.contribution_factors_helpers import data as data
from tests.mmm.contribution_factors_helpers import (
    evaluate,
    make_model,
)
from tests.mmm.contribution_factors_helpers import labeled_panel as labeled_panel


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
def test_invalid_input_does_not_mutate_graph(data, kwargs, match):
    m = make_model()
    m.build_model(*data)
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
    log_model = make_model(link="log")
    log_model.build_model(data[0], data[1].fillna(1))
    with pytest.raises(ValueError, match="identity-link"):
        log_model.add_contribution_factor("other", ["search"], "share", Prior("Normal"))


@pytest.mark.parametrize("target", [np.zeros(5), -np.ones(5), np.full(5, np.nan)])
def test_invalid_denominator(data, target):
    m = make_model()
    m.build_model(data[0], pd.Series(target))
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match=r"finite positive|finite observed"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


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
    "name", ["date", "channel", "y_original_scale", "belief_factor"]
)
def test_reserved_names_leave_graph_unchanged(data, name):
    m = make_model()
    m.build_model(*data)
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match=r"in use|reserved"):
        m.add_contribution_factor(name, ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names
    assert not m.model.potentials


@pytest.mark.parametrize("channels", [np.array(["search"]), pd.Index(["search"])])
def test_channel_collections(data, channels):
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", channels, "share", Prior("Normal"))
    assert np.isfinite(evaluate(m.model, [m.model["belief"]])[0])
    assert "channel_contribution_original_scale" not in m.model.named_vars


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
def test_density_gradient_matches_finite_differences(data, density):
    from pymc.blocking import DictToArrayBijection, RaveledVars

    m = make_model()
    m.build_model(*data)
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
def test_factor_uses_density_without_upper_clipping(data, quantity):
    m = make_model()
    m.build_model(*data)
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


def test_trend_effect_supported_before_factors(data):
    from pymc_marketing.mmm import LinearTrend
    from pymc_marketing.mmm.additive_effect import LinearTrendEffect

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
    from pymc_marketing.mmm.additive_effect import MuEffect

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


@pytest.mark.parametrize("name", ["chain", "draw", "sample"])
def test_sampling_dimension_names_are_reserved(data, name):
    m = make_model()
    m.build_model(*data)
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="reserved"):
        m.add_contribution_factor(name, ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names
    assert not m._contribution_factors.specs


def test_total_rejects_zero_target_scaling(data):
    m = make_model()
    m.build_model(data[0], np.zeros(len(data[0])))
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="positive target scaling"):
        m.add_contribution_factor("total", ["search"], "total", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_factor_rejects_positive_placeholder_target(data):
    from pymc_marketing.special_priors import LogNormalPrior

    m = make_model(model_config={"likelihood": LogNormalPrior(std=0.1)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.sample_prior_predictive(data[0], samples=2, random_seed=123)
    assert m._target_is_placeholder
    with pytest.raises(ValueError, match="placeholder target"):
        m.add_contribution_factor("total", ["search"], "total", Prior("Normal"))


@pytest.mark.parametrize("extra_potential", [False, True])
def test_predictive_warning_is_specific_to_unclassified_potentials(
    data, mock_pymc_sample, extra_potential
):
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    if extra_potential:
        with m.model:
            pm.Potential("unclassified", pm.math.constant(0.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        m.sample_prior_predictive(*data, samples=2, random_seed=123)
    messages = [str(w.message) for w in caught]
    assert sum("not the effective prior" in msg for msg in messages) == 1
    assert any("The effect of Potentials" in msg for msg in messages) == extra_potential
    m.fit(*data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        m.sample_posterior_predictive(data[0], extend_idata=False, random_seed=123)
    assert (
        any("The effect of Potentials" in str(w.message) for w in caught)
        == extra_potential
    )


@pytest.mark.parametrize("inspection", ["graphviz", "table", "networkx"])
def test_documented_xtensor_potential_inspection_limitation(data, inspection):
    from pytensor.graph.utils import MissingInputError

    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    inspect = {
        "graphviz": m.graphviz,
        "table": m.table,
        "networkx": lambda: pm.model_to_networkx(m.model),
    }
    with pytest.raises(MissingInputError):
        inspect[inspection]()
    point = m.model.initial_point()
    m.model.check_start_vals(point)
    assert np.isfinite(m.model.compile_logp()(point))
    assert np.isfinite(m.model.compile_dlogp()(point)).all()


def test_debug_limitation_also_occurs_with_plain_pymc_potential(data, capsys):
    with pm.Model() as plain:
        value = pm.Normal("value")
        pm.Potential("belief", pm.logp(pm.Normal.dist(), value))
    with pytest.raises(TypeError, match="does not support iteration"):
        plain.debug()
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    with pytest.raises(TypeError, match="does not support iteration"):
        m.model.debug()
    capsys.readouterr()
