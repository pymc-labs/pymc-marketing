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
"""Tests for masked (unbalanced-panel) likelihoods in the MMM.

The panel grid stays rectangular, but a :class:`MaskedPrior` likelihood
observes only the active cells: a geo that launches late, or a brand that
enters a geo panel mid-way, contributes no observation for its pre-launch
cells instead of a fitted zero.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.mmm import MMM
from pymc_marketing.special_priors import MaskedPrior
from tests.mmm.conftest import mock_fit, seed

DATES = pd.date_range("2025-01-06", periods=4, freq="W-MON")
GEOS = ["A", "B"]
# Geo A is observed in weeks 1-3, geo B in weeks 2-4 (staggered entry).
MASK_VALS = np.array(
    [
        [True, False],
        [True, True],
        [True, True],
        [False, True],
    ]
)

SPEND = {
    ("A", 0): (100, 80),
    ("A", 1): (120, 70),
    ("A", 2): (90, 95),
    ("A", 3): (110, 85),
    ("B", 0): (95, 75),
    ("B", 1): (80, 60),
    ("B", 2): (95, 75),
    ("B", 3): (85, 65),
}
TARGET = {
    ("A", 0): 230,
    ("A", 1): 260,
    ("A", 2): 220,
    ("A", 3): 240,
    ("B", 0): 215,
    ("B", 1): 200,
    ("B", 2): 240,
    ("B", 3): 215,
}


def _mask(geo_order=GEOS):
    order = [GEOS.index(geo) for geo in geo_order]
    return xr.DataArray(
        MASK_VALS[:, order],
        dims=("date", "geo"),
        coords={"date": DATES, "geo": list(geo_order)},
    )


def _frame(*, garbage_masked_cells=False, garbage_spend=False):
    """Panel frame over observed cells, or the full grid with masked garbage.

    Garbage rows carry zero spend (as absent rows do after zero-filling), so
    only their target is garbage unless ``garbage_spend`` is set; spend in a
    masked cell legitimately carries into later active cells via adstock.
    """
    rows = []
    for geo in GEOS:
        for week, date in enumerate(DATES):
            active = MASK_VALS[week, GEOS.index(geo)]
            if not active and not garbage_masked_cells:
                continue
            c1, c2 = SPEND[(geo, week)] if active else (0, 0)
            if not active and garbage_spend:
                c1, c2 = 99999, 99999
            rows.append(
                {
                    "date": date,
                    "geo": geo,
                    "C1": c1,
                    "C2": c2,
                    "y": TARGET[(geo, week)] if active else 100000,
                }
            )
    return pd.DataFrame(rows)


def _mmm(mask):
    return MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dims=("geo",),
        model_config={
            "likelihood": MaskedPrior(
                Prior(
                    "Normal",
                    sigma=Prior("HalfNormal", sigma=2),
                    dims=("date", "geo"),
                ),
                mask,
            )
        },
    )


def _logp_at(mmm, point):
    return float(np.asarray(mmm.model.compile_logp()(point)).ravel()[0])


def test_masked_likelihood_builds_without_response_scale_warning():
    df = _frame()
    mmm = _mmm(_mask())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mmm.build_model(df.drop(columns="y"), df["y"].rename("y"))

    assert not any("response-scale" in str(w.message) for w in caught)
    assert "y_active" in mmm.model.named_vars
    active_coord = next(
        name for name in mmm.model.coords if name.startswith("non_null_dims:")
    )
    assert len(mmm.model.coords[active_coord]) == int(MASK_VALS.sum())


def test_masked_cells_do_not_affect_logp_or_scales():
    clean = _mmm(_mask())
    df = _frame()
    clean.build_model(df.drop(columns="y"), df["y"].rename("y"))

    garbage = _mmm(_mask())
    df_garbage = _frame(garbage_masked_cells=True)
    garbage.build_model(df_garbage.drop(columns="y"), df_garbage["y"].rename("y"))

    point = clean.model.initial_point()
    assert _logp_at(garbage, point) == _logp_at(clean, point)
    xr.testing.assert_equal(garbage.scalers["_target"], clean.scalers["_target"])
    xr.testing.assert_equal(garbage.scalers["_channel"], clean.scalers["_channel"])


def test_masked_spend_does_not_affect_scales():
    clean = _mmm(_mask())
    df = _frame()
    clean.build_model(df.drop(columns="y"), df["y"].rename("y"))

    garbage = _mmm(_mask())
    df_garbage = _frame(garbage_masked_cells=True, garbage_spend=True)
    garbage.build_model(df_garbage.drop(columns="y"), df_garbage["y"].rename("y"))

    xr.testing.assert_equal(garbage.scalers["_target"], clean.scalers["_target"])
    xr.testing.assert_equal(garbage.scalers["_channel"], clean.scalers["_channel"])


def test_mask_label_order_is_aligned_by_label():
    canonical = _mmm(_mask())
    df = _frame()
    canonical.build_model(df.drop(columns="y"), df["y"].rename("y"))

    reversed_mask = _mmm(_mask(geo_order=["B", "A"]))
    reversed_mask.build_model(df.drop(columns="y"), df["y"].rename("y"))

    point = canonical.model.initial_point()
    assert _logp_at(reversed_mask, point) == _logp_at(canonical, point)


def test_mask_unknown_label_raises():
    df = _frame()
    mask = xr.DataArray(
        MASK_VALS,
        dims=("date", "geo"),
        coords={"date": DATES, "geo": ["A", "C"]},
    )
    mmm = _mmm(mask)
    with pytest.raises(ValueError, match="do not match the data labels"):
        mmm.build_model(df.drop(columns="y"), df["y"].rename("y"))


def test_mask_wrong_dim_order_raises():
    df = _frame()
    mask = xr.DataArray(
        MASK_VALS.T,
        dims=("geo", "date"),
        coords={"geo": GEOS, "date": DATES},
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dims=("geo",),
        model_config={
            "likelihood": MaskedPrior(
                Prior(
                    "Normal",
                    sigma=Prior("HalfNormal", sigma=2),
                    dims=("geo", "date"),
                ),
                mask,
            )
        },
    )
    with pytest.raises(ValueError, match="must have mask dims"):
        mmm.build_model(df.drop(columns="y"), df["y"].rename("y"))


def test_new_brand_panel_builds_with_staggered_entry():
    dates = DATES[:3]
    geos = ["A", "B"]
    brands = ["old", "new"]
    # The new brand enters geo A in week 2 and geo B in week 3.
    observed = np.array(
        [
            [[True, False], [True, False]],
            [[True, True], [True, False]],
            [[True, True], [True, True]],
        ]
    )  # (date, geo, brand)
    mask = xr.DataArray(
        observed,
        dims=("date", "geo", "brand"),
        coords={"date": dates, "geo": geos, "brand": brands},
    )

    rows = []
    for week, date in enumerate(dates):
        for gi, geo in enumerate(geos):
            for bi, brand in enumerate(brands):
                if not observed[week, gi, bi]:
                    continue
                rows.append(
                    {
                        "date": date,
                        "geo": geo,
                        "brand": brand,
                        "C1": 100 + 10 * week + gi,
                        "C2": 80 + 5 * week + bi,
                        "y": 200 + 10 * week + gi + bi,
                    }
                )
    df = pd.DataFrame(rows)

    mmm = MMM(
        date_column="date",
        channel_columns=["C1", "C2"],
        adstock=GeometricAdstock(l_max=2),
        saturation=LogisticSaturation(),
        dims=("geo", "brand"),
        model_config={
            "likelihood": MaskedPrior(
                Prior(
                    "Normal",
                    sigma=Prior("HalfNormal", sigma=2),
                    dims=("date", "geo", "brand"),
                ),
                mask,
            )
        },
    )
    mmm.build_model(df.drop(columns="y"), df["y"].rename("y"))

    assert "y_active" in mmm.model.named_vars
    active_coord = next(
        name for name in mmm.model.coords if name.startswith("non_null_dims:")
    )
    assert len(mmm.model.coords[active_coord]) == int(observed.sum())


def test_mock_fit_posterior_predictive_and_contributions():
    df = _frame()
    mmm = _mmm(_mask())
    mock_fit(mmm, df.drop(columns="y"), df["y"].rename("y"), random_seed=seed, draws=5)

    full_grid = _frame(garbage_masked_cells=True)
    mmm.sample_posterior_predictive(full_grid.drop(columns="y"))
    posterior_predictive = mmm.idata.posterior_predictive
    assert "y_active" in posterior_predictive.data_vars

    contributions = mmm.summary.contributions()
    assert not contributions.empty


def test_save_load_roundtrip_preserves_masked_likelihood(tmp_path):
    df = _frame()
    mmm = _mmm(_mask())
    mock_fit(mmm, df.drop(columns="y"), df["y"].rename("y"), random_seed=seed, draws=5)

    path = tmp_path / "masked_mmm.nc"
    mmm.save(path)
    loaded = MMM.load(path)

    assert "y_active" in loaded.model.named_vars
    mask = loaded._likelihood_mask()
    assert mask is not None
    assert tuple(mask.dims) == ("date", "geo")
    assert int(np.asarray(mask.values, dtype=bool).sum()) == int(MASK_VALS.sum())
