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

import json

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.mmm import MMM
from tests.mmm.contribution_factors_helpers import data as data
from tests.mmm.contribution_factors_helpers import (
    evaluate,
    make_model,
)
from tests.mmm.contribution_factors_helpers import labeled_panel as labeled_panel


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


def test_training_graph_is_captured_only_once(data):
    m = make_model()
    m.build_model(*data)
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
    assert "contribution_factor_data" in fitted.children

    X = X.assign(search=X.search * 2)
    m.build_model(X, y.fillna(0))
    assert not m._contribution_factors.specs
    assert "belief" not in m.model.named_vars
    assert not m.model.potentials
    refitted = m.fit(X, y.fillna(0))
    assert "contribution_factors" not in refitted.attrs
    assert "contribution_factor_data" not in refitted.children


def test_ordinary_save_omits_factor_state_and_load_accepts_legacy_empty_attrs(
    data, tmp_path, mock_pymc_sample
):
    m = make_model()
    m.fit(*data)
    path = tmp_path / "ordinary.nc"
    m.save(path)
    loaded = MMM.load(path)
    assert "contribution_factors" not in loaded.idata.attrs
    assert "contribution_factor_data" not in loaded.idata.children

    loaded.idata.attrs["contribution_factors"] = json.dumps({"version": 1, "specs": []})
    legacy_path = tmp_path / "legacy-empty-factors.nc"
    loaded.idata.to_netcdf(legacy_path)
    legacy = MMM.load(legacy_path)
    assert not legacy.model.potentials
    assert "contribution_factors" not in legacy.fit(*data).attrs


def test_save_load_restore_original_missingness(data, tmp_path, mock_pymc_sample):
    from scipy.stats import norm

    X, y = data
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
    # The original mask must survive even when fit_data stores missing targets as zeros.
    m.idata["fit_data"]["y"] = m.idata.fit_data["y"].fillna(0)
    path = tmp_path / "belief.nc"
    m.save(path)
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
    np.testing.assert_array_equal(
        loaded.idata.contribution_factor_data.observed_mask, observed
    )
    model = loaded.model
    with pytest.raises(ValueError, match="original training cells"):
        loaded.fit(X, y.fillna(0))
    loaded.fit(X, y)
    assert loaded.model is model
    np.testing.assert_array_equal(
        loaded.idata.contribution_factor_data.observed_mask, observed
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
    groups = ["posterior", "fit_data"]
    m.save(path, groups=groups)
    with pytest.raises(
        ValueError,
        match=r"without the 'contribution_factor_data' group.*Re-save.*omit groups=",
    ):
        MMM.load(path)

    m.save(path, groups=[*groups, "contribution_factor_data"])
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


def test_post_fit_addition_rejected(data, mock_pymc_sample):
    m = make_model()
    m.fit(*data)
    names = set(m.model.named_vars)
    with pytest.raises(ValueError, match="before fitting"):
        m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    assert set(m.model.named_vars) == names


def test_time_slice_cv_rejects_rebinding_historical_factors(data):
    from pymc_marketing.mmm import TimeSliceCrossValidator

    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    cv = TimeSliceCrossValidator(n_init=3, forecast_horizon=1, date_column="date")
    with pytest.raises(ValueError, match="time-slice cross-validation"):
        cv.run(*data, mmm=m)
    assert "belief" in m.model.named_vars


@pytest.mark.parametrize(
    ("corruption", "match"),
    [
        ("missing_group", r"without the 'contribution_factor_data' group"),
        ("missing_mask", r"without the 'observed_mask' variable"),
        ("unknown_version", "Unsupported contribution-factor serialization version"),
    ],
)
def test_failed_load_restoration_preserves_existing_model(data, corruption, match):
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    model = m.model
    before = evaluate(model, [model["belief"], model.logp()])
    broken = xr.DataTree.from_dict({"fit_data": m.create_fit_data(*data)})
    broken.attrs.update(m.create_idata_attrs())
    if corruption == "missing_mask":
        broken["contribution_factor_data"] = xr.Dataset({"other": True})
    elif corruption == "unknown_version":
        metadata = json.loads(broken.attrs["contribution_factors"])
        metadata["version"] = 2
        broken.attrs["contribution_factors"] = json.dumps(metadata)
    with pytest.raises(ValueError, match=match):
        m.build_from_idata(broken)
    assert m.model is model
    assert m.idata is None
    np.testing.assert_allclose(
        evaluate(m.model, [m.model["belief"], m.model.logp()]), before
    )


def test_replay_accepts_legacy_prior_spec(data):
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor(
        "belief", ["search"], "share", density=Prior("Normal", mu=0.3)
    )
    saved = xr.DataTree.from_dict({"fit_data": m.create_fit_data(*data)})
    saved.attrs.update(m.create_idata_attrs())
    m._contribution_factors.attach_mask(saved)
    metadata = json.loads(saved.attrs["contribution_factors"])
    spec = metadata["specs"][0]
    spec["prior"] = spec.pop("density")
    saved.attrs["contribution_factors"] = json.dumps(metadata)

    loaded = make_model()
    loaded.build_from_idata(saved)

    assert loaded._contribution_factors.specs == m._contribution_factors.specs
    assert [potential.name for potential in loaded.model.potentials] == [
        "belief_factor"
    ]


def test_factor_mask_order_matches_denominator_on_load(
    labeled_panel, tmp_path, mock_pymc_sample
):
    ds, X, y = labeled_panel
    m = make_model(dims=("region", "product"))
    m.build_model(ds.sel(region=["B", "A"], product=["q", "p"]))
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    expected = evaluate(m.model, [m.model["belief"]])[0]
    m.fit(X, y)
    path = tmp_path / "without-posterior.nc"
    m.save(str(path), groups=["fit_data", "contribution_factor_data"])
    loaded = MMM.load(str(path))
    np.testing.assert_allclose(
        evaluate(loaded.model, [loaded.model["belief"]])[0], expected
    )


def test_factor_rebuild_invalidates_compiled_evaluator_cache(data):
    m = make_model()
    m.build_model(*data)
    m.add_contribution_factor("belief", ["search"], "share", Prior("Normal"))
    previous = m._incrementality_evaluator_cache()
    m.build_model(*data)
    assert m._incrementality_evaluator_cache() is not previous


def test_factor_reference_with_supplementary_effect_data(
    data, tmp_path, mock_pymc_sample
):
    from unittest.mock import patch

    from pymc_marketing.mmm.additive_effect import ControlMuEffect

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
    future = X.assign(date=pd.date_range("2026-01-01", periods=len(X)), external=100.0)
    loaded.sample_posterior_predictive(
        future, clone_model=False, extend_idata=False, random_seed=123
    )

    def sample(**kwargs):
        model = pm.modelcontext(None)
        np.testing.assert_allclose(
            evaluate(model, [model["external"]])[0], X.external.to_numpy()
        )
        np.testing.assert_allclose(evaluate(model, [model["belief"]])[0], expected)
        return xr.DataTree.from_dict({"posterior": xr.Dataset()})

    with patch("pymc.sample", side_effect=sample):
        loaded.sample_effective_prior(prior_predictive=False)


@pytest.mark.parametrize("initial_reversed", [False, True])
@pytest.mark.parametrize("use_frame", [False, True])
def test_fit_and_load_preserve_original_temporal_sequence(
    labeled_panel, initial_reversed, use_frame, tmp_path, mock_pymc_sample
):
    ds, X, y = labeled_panel
    if initial_reversed:
        ds = ds.isel(date=slice(None, None, -1)).sel(
            region=["B", "A"], product=["q", "p"]
        )
    m = make_model(dims=("region", "product"))
    m.build_model(ds)
    m.add_contribution_factor(
        "belief", ["search"], "share", Prior("Normal", mu=0.3, sigma=0.1)
    )
    dates = m.model_coords["date"].copy()
    expected = evaluate(
        m.model, [m.model["belief"], m.model.logp(vars=m.model.potentials)]
    )
    if use_frame:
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
    m.save(path, groups=["fit_data", "contribution_factor_data"])
    loaded = MMM.load(path)
    np.testing.assert_array_equal(loaded.model_coords["date"], dates)
    np.testing.assert_allclose(
        evaluate(
            loaded.model,
            [loaded.model["belief"], loaded.model.logp(vars=loaded.model.potentials)],
        ),
        expected,
    )
