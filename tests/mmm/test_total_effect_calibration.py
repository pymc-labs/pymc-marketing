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
"""Total-effect calibration of lift tests and cost-per-target in funnel models.

A lift test on a channel whose spend also feeds a ``mu_effect`` measures the
direct and the mediated path together. The checks here compare the calibrated
quantity with a brute-force oracle: ``mu`` evaluated again after the
counterfactual spend is set on the ``channel_data`` container.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pymc.dims as pmd
import pytest
import scipy.stats as st
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.additive_effect import IncrementalitySpec, MuEffect
from pymc_marketing.mmm.mmm import MMM, _parse_cost_per_target_records
from pymc_marketing.serialization import serialization
from tests.mmm.conftest import (
    LatentDemandEffect,
    _build_funnel_mmm,
    _funnel_effect,
)

CHANNELS = ["channel_1", "channel_2"]


@serialization.register
class LinearMediatorEffect(MuEffect):
    """``beta * spend`` of the first channel, standing in for a mediated path."""

    prefix: str = "mediator"

    def create_data(self, mmm) -> None:
        """No data of its own to register."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own to update."""

    def incrementality_spec(self) -> IncrementalitySpec:
        """Opt in: the term moves with spend."""
        return IncrementalitySpec()

    def create_effect(self, mmm):
        """Add ``beta * scaled spend of channel_1`` to the linear predictor."""
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            beta * mmm.scaled_channel(CHANNELS[0]),
        )


@serialization.register
class HaloEffect(MuEffect):
    """``gamma`` times the summed ``channel_contribution``: spend through a node.

    It never reads ``channel_data``, only a term computed from it, as the halo
    and spillover effects of the example notebooks do.
    """

    prefix: str = "halo"

    def create_data(self, mmm) -> None:
        """No data of its own to register."""

    def set_data(self, mmm, model, X) -> None:
        """No data of its own to update."""

    def create_effect(self, mmm):
        """Add ``gamma * sum_c channel_contribution`` to the linear predictor."""
        gamma = pmd.HalfNormal(f"{self.prefix}_gamma", sigma=1.0)
        return pmd.Deterministic(
            f"{self.prefix}_effect_contribution",
            gamma * mmm.model["channel_contribution"].sum(dim="channel"),
        )


def _build(data, effects, link="identity"):
    mmm = MMM(
        channel_columns=CHANNELS,
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
        link=link,
    )
    for effect in effects:
        mmm.add_mu_effect(effect)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mmm.build_model(X=data["X"], y=data["y"])
    return mmm


@pytest.fixture
def funnel_mmm(funnel_mmm_data):
    return _build(funnel_mmm_data, [_funnel_effect()])


@pytest.fixture
def plain_mmm(funnel_mmm_data):
    return _build(funnel_mmm_data, [])


def _point(mmm):
    point = mmm.model.initial_point()
    return {k: np.asarray(v) + 0.1 for k, v in point.items()}


def _evaluate(mmm, var, point):
    """Evaluate a model variable at *point* of the value variables."""
    (output,) = mmm.model.replace_rvs_by_values(
        [mmm.model[var] if isinstance(var, str) else var]
    )
    fn = mmm.model.compile_fn(
        output,
        inputs=mmm.model.value_vars,
        on_unused_input="ignore",
        point_fn=True,
    )
    return np.asarray(fn(point))


def _mu_under(mmm, spend, point):
    """``mu`` at *point* with *spend* on the channel data container."""
    channel_data = mmm.model["channel_data"]
    observed = channel_data.get_value()
    channel_data.set_value(spend)
    try:
        return _evaluate(mmm, "mu", point)
    finally:
        channel_data.set_value(observed)


def _window_table(dates, **change):
    return pd.DataFrame(
        {
            "channel": CHANNELS,
            "date_start": [dates[6], dates[12]],
            "date_end": [dates[8], dates[13]],
            "measurement_end": [dates[11], dates[16]],
            **change,
            "delta_y": [-1.0, -0.5],
            "sigma": [0.3, 0.3],
        }
    )


@pytest.mark.parametrize(
    "change",
    [{"spend_factor": [0.0, 0.5]}, {"delta_x": [0.1, -0.05]}],
    ids=["spend_factor", "delta_x"],
)
def test_window_lift_matches_counterfactual_oracle(funnel_mmm, change):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    table = _window_table(dates, **change)
    funnel_mmm.add_lift_test_measurements(table)

    point = _point(funnel_mmm)
    lift = _evaluate(funnel_mmm, "lift_measurements_model_estimated_lift", point)
    lift_original = _evaluate(
        funnel_mmm, "lift_measurements_model_estimated_lift_original_scale", point
    )

    observed_mu = _evaluate(funnel_mmm, "mu", point)
    spend = funnel_mmm.model["channel_data"].get_value()
    target_scale = float(funnel_mmm.model["target_scale"].get_value())
    expected = []
    for i, row in table.iterrows():
        counterfactual = spend.copy()
        test = (dates >= row["date_start"]) & (dates <= row["date_end"])
        if "spend_factor" in row:
            counterfactual[test, i] *= row["spend_factor"]
        else:
            counterfactual[test, i] += row["delta_x"]
        measured = (dates >= row["date_start"]) & (dates <= row["measurement_end"])
        diff = _mu_under(funnel_mmm, counterfactual, point) - observed_mu
        expected.append(diff[measured].sum())
        # Carryover: the change outlives the spend window.
        assert np.abs(diff[measured & ~test]).sum() > 0

    np.testing.assert_allclose(lift, expected, rtol=1e-10)
    np.testing.assert_allclose(lift_original, np.array(expected) * target_scale)


def test_window_lift_includes_mediated_path(funnel_mmm):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    funnel_mmm.add_lift_test_measurements(_window_table(dates, spend_factor=[0.0, 0.0]))
    point = _point(funnel_mmm)
    lift = _evaluate(funnel_mmm, "lift_measurements_model_estimated_lift", point)

    # The direct-path change alone, from channel_contribution.
    spend = funnel_mmm.model["channel_data"].get_value()
    observed = _evaluate(funnel_mmm, "channel_contribution", point)
    channel_data = funnel_mmm.model["channel_data"]
    direct = []
    for i, (start, end, measure_end) in enumerate(
        [(dates[6], dates[8], dates[11]), (dates[12], dates[13], dates[16])]
    ):
        counterfactual = spend.copy()
        counterfactual[(dates >= start) & (dates <= end), i] = 0.0
        channel_data.set_value(counterfactual)
        try:
            moved = _evaluate(funnel_mmm, "channel_contribution", point)
        finally:
            channel_data.set_value(spend)
        measured = (dates >= start) & (dates <= measure_end)
        direct.append((moved - observed)[measured, i].sum())

    # Going dark lowers the response more than the direct path alone says.
    assert np.all(lift < np.array(direct))


def test_steady_state_table_refused_on_mediated_model(funnel_mmm):
    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.raises(ValueError, match="reads channel spend"):
        funnel_mmm.add_lift_test_measurements(table)
    assert "lift_measurements" not in funnel_mmm.model.named_vars

    funnel_mmm.add_lift_test_measurements(table, paths="direct")
    assert funnel_mmm._lift_test_calibrations[0]["paths"] == "direct"


def test_steady_state_table_is_total_without_mediator(plain_mmm, funnel_mmm_data):
    table = pd.DataFrame(
        {
            "channel": CHANNELS,
            "x": [1.0, 1.0],
            "delta_x": [0.5, 0.5],
            "delta_y": [0.2, 0.2],
            "sigma": [0.1, 0.1],
        }
    )
    plain_mmm.add_lift_test_measurements(table)
    direct = _build(funnel_mmm_data, [])
    direct.add_lift_test_measurements(table, paths="direct")

    point = _point(plain_mmm)
    np.testing.assert_allclose(
        plain_mmm.model.compile_logp()(point), direct.model.compile_logp()(point)
    )


def test_window_table_refused_for_direct_paths(funnel_mmm):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    with pytest.raises(ValueError, match="describes total-effect tests"):
        funnel_mmm.add_lift_test_measurements(
            _window_table(dates, spend_factor=[0.0, 0.0]), paths="direct"
        )


@pytest.mark.parametrize(
    "mutate, error, match",
    [
        (lambda t: t.drop(columns="spend_factor"), KeyError, "exactly one of"),
        (lambda t: t.assign(delta_x=1.0), KeyError, "exactly one of"),
        (
            lambda t: t.assign(date_end=pd.Timestamp("1999-01-04")),
            ValueError,
            "must be a date of the model",
        ),
        (
            lambda t: t.assign(measurement_end=t["date_start"]),
            ValueError,
            "date_start <= date_end <= measurement_end",
        ),
        (lambda t: t.assign(spend_factor=-1.0), ValueError, "non-negative"),
        (lambda t: t.drop(columns="sigma"), KeyError, "sigma"),
    ],
    ids=[
        "no-change",
        "two-changes",
        "unknown-date",
        "order",
        "negative-factor",
        "no-sigma",
    ],
)
def test_window_table_validation(funnel_mmm, mutate, error, match):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    table = mutate(_window_table(dates, spend_factor=[0.0, 0.0]))
    with pytest.raises(error, match=match):
        funnel_mmm.add_lift_test_measurements(table)
    assert "lift_measurements" not in funnel_mmm.model.named_vars


def test_window_negative_counterfactual_spend_refused(funnel_mmm):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    with pytest.raises(ValueError, match="counterfactual spend negative"):
        funnel_mmm.add_lift_test_measurements(
            _window_table(dates, delta_x=[-100.0, 0.0])
        )


def test_window_positive_support_likelihood_refused(funnel_mmm):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    table = _window_table(dates, delta_x=[0.1, 0.1]).assign(delta_y=[1.0, 1.0])
    with pytest.raises(ValueError, match="not supported for total-effect"):
        funnel_mmm.add_lift_test_measurements(table, likelihood=Prior("Gamma"))


def _cpt_table():
    return pd.DataFrame(
        {
            "channel": CHANNELS,
            "cost_per_target": [2.0, 3.0],
            "sigma": [0.5, 0.7],
        }
    )


def _cpt_oracle_logp(mmm, point, target_scale_name="target_scale"):
    """The Normal calibration term of ``_cpt_table`` from brute-force ``mu`` runs."""
    spend = mmm.model["channel_data"].get_value()
    target_scale = float(mmm.model[target_scale_name].get_value())
    inverse = np.exp if mmm.link == "log" else (lambda mu: mu)
    observed = inverse(_evaluate(mmm, "mu", point))
    ratios = []
    for i in range(len(CHANNELS)):
        without = spend.copy()
        without[:, i] = 0.0
        increment = (observed - inverse(_mu_under(mmm, without, point))) * target_scale
        ratios.append(spend[:, i].mean() / increment.mean())
    table = _cpt_table()
    return st.norm.logpdf(table["cost_per_target"], ratios, table["sigma"]).sum()


@pytest.mark.parametrize(
    "effect_factory",
    [lambda: _funnel_effect(), lambda: HaloEffect()],
    ids=["funnel-reads-channel-data", "halo-reads-channel-contribution"],
)
def test_cost_per_target_total_matches_counterfactual_oracle(
    funnel_mmm_data, effect_factory
):
    mmm = _build(funnel_mmm_data, [effect_factory()])
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_cpt_table(),
        central_tendency="median",
    )
    assert mmm._cost_per_target_calibrations[0]["format_version"] == 3
    # The direct increment node is registered, as under paths="direct".
    assert "channel_contribution_original_scale" in mmm.model.named_vars
    point = _point(mmm)

    expected = _cpt_oracle_logp(mmm, point)
    term = mmm.model.compile_logp(vars=[mmm.model["cpt_calibration"]])
    np.testing.assert_allclose(term(point), expected, rtol=1e-10)

    # The direct-path calibration of the same table constrains a smaller
    # increment, so it gives a different term.
    direct = _build(funnel_mmm_data, [effect_factory()])
    direct.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_cpt_table(),
        central_tendency="median",
        paths="direct",
    )
    assert direct._cost_per_target_calibrations[0]["format_version"] == 2
    direct_term = direct.model.compile_logp(vars=[direct.model["cpt_calibration"]])
    assert not np.isclose(direct_term(point), expected)


def test_cost_per_target_total_matches_counterfactual_oracle_log_link(
    funnel_mmm_data,
):
    mmm = _build(funnel_mmm_data, [_funnel_effect()], link="log")
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_cpt_table(),
        central_tendency="median",
    )
    point = _point(mmm)
    term = mmm.model.compile_logp(vars=[mmm.model["cpt_calibration"]])
    np.testing.assert_allclose(term(point), _cpt_oracle_logp(mmm, point), rtol=1e-10)


def test_cost_per_target_total_keeps_direct_graph_without_mediator(
    plain_mmm, funnel_mmm_data
):
    plain_mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"], calibration_data=_cpt_table()
    )
    record = plain_mmm._cost_per_target_calibrations[0]
    assert (record["paths"], record["format_version"]) == ("total", 2)
    # The direct increment node is registered and shared, as before.
    assert "channel_contribution_original_scale" in plain_mmm.model.named_vars


@pytest.mark.parametrize("method", ["lift", "cpt"])
def test_total_effect_refuses_random_spend_path(funnel_mmm_data, method):
    mmm = _build(funnel_mmm_data, [LatentDemandEffect(prefix="latent")])
    dates = pd.DatetimeIndex(mmm.model.coords["date"])
    with pytest.raises(NotImplementedError, match="latent_demand"):
        if method == "lift":
            mmm.add_lift_test_measurements(_window_table(dates, spend_factor=[0, 0]))
        else:
            mmm.add_cost_per_target_calibration(
                data=funnel_mmm_data["X_df"], calibration_data=_cpt_table()
            )
    # The direct path is still available.
    mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"], calibration_data=_cpt_table(), paths="direct"
    )


def test_paths_must_be_total_or_direct(funnel_mmm, funnel_mmm_data):
    with pytest.raises(ValueError, match="paths must be"):
        funnel_mmm.add_cost_per_target_calibration(
            data=funnel_mmm_data["X_df"],
            calibration_data=_cpt_table(),
            paths="mediated",
        )
    with pytest.raises(ValueError, match="paths must be"):
        funnel_mmm.add_lift_test_measurements(
            _window_table(pd.DatetimeIndex(funnel_mmm.model.coords["date"])),
            paths="mediated",
        )


def test_cost_per_target_record_without_paths_reads_as_direct(
    plain_mmm, funnel_mmm_data
):
    plain_mmm.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"], calibration_data=_cpt_table()
    )
    record = dict(plain_mmm._cost_per_target_calibrations[0])
    del record["paths"]
    (parsed,) = _parse_cost_per_target_records(json.dumps([record]), ())
    assert parsed["paths"] == "direct"


def test_total_effect_calibrations_round_trip(mock_pymc_sample, tmp_path):
    rng = np.random.default_rng(7)
    n = 30
    dates = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    X = pd.DataFrame({"date": dates, **{c: rng.uniform(1.0, 5.0, n) for c in CHANNELS}})
    y = pd.Series(rng.normal(10.0, 1.0, n), name="y")
    mmm = MMM(
        channel_columns=CHANNELS,
        date_column="date",
        target_column="y",
        adstock=GeometricAdstock(l_max=3),
        saturation=LogisticSaturation(),
    )
    mmm.add_mu_effect(LinearMediatorEffect())
    mmm.build_model(X, y)
    mmm.add_lift_test_measurements(_window_table(dates, spend_factor=[0.0, 0.0]))
    mmm.add_cost_per_target_calibration(data=X, calibration_data=_cpt_table())
    mmm.fit(X, y)

    path = str(tmp_path / "total.nc")
    mmm.save(path)
    loaded = MMM.load(path)

    assert [c["paths"] for c in loaded._lift_test_calibrations] == ["total"]
    assert loaded._cost_per_target_calibrations == mmm._cost_per_target_calibrations
    point = mmm.model.initial_point()
    np.testing.assert_allclose(
        loaded.model.compile_logp()(point), mmm.model.compile_logp()(point)
    )


def test_effect_reading_channel_contribution_is_spend_reading(funnel_mmm_data):
    mmm = _build(funnel_mmm_data, [HaloEffect()])
    assert mmm._spend_reaches_mu_off_direct_path()

    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.raises(ValueError, match="reads channel spend"):
        mmm.add_lift_test_measurements(table)

    dates = pd.DatetimeIndex(mmm.model.coords["date"])
    mmm.add_lift_test_measurements(_window_table(dates, spend_factor=[0.0, 0.0]))
    point = _point(mmm)
    lift = _evaluate(mmm, "lift_measurements_model_estimated_lift", point)

    observed_mu = _evaluate(mmm, "mu", point)
    spend = mmm.model["channel_data"].get_value()
    expected = []
    for i, (start, end, measure_end) in enumerate(
        [(dates[6], dates[8], dates[11]), (dates[12], dates[13], dates[16])]
    ):
        counterfactual = spend.copy()
        counterfactual[(dates >= start) & (dates <= end), i] = 0.0
        diff = _mu_under(mmm, counterfactual, point) - observed_mu
        expected.append(diff[(dates >= start) & (dates <= measure_end)].sum())
    np.testing.assert_allclose(lift, expected, rtol=1e-10)


def test_model_without_spend_reading_effect_is_not_off_direct(plain_mmm):
    assert not plain_mmm._spend_reaches_mu_off_direct_path()


@pytest.mark.parametrize("central_tendency", ["mean", "median"])
def test_window_lift_log_link_matches_counterfactual_oracle(
    funnel_mmm_data, central_tendency
):
    mmm = _build(funnel_mmm_data, [_funnel_effect()], link="log")
    dates = pd.DatetimeIndex(mmm.model.coords["date"])
    mmm.add_lift_test_measurements(
        _window_table(dates, spend_factor=[0.0, 0.0]),
        central_tendency=central_tendency,
    )
    point = _point(mmm)
    lift = _evaluate(mmm, "lift_measurements_model_estimated_lift", point)

    spend = mmm.model["channel_data"].get_value()
    observed_response = np.exp(_evaluate(mmm, "mu", point))
    ratio = (
        np.exp(float(_evaluate(mmm, "y_sigma", point)) ** 2 / 2)
        if central_tendency == "mean"
        else 1.0
    )
    expected = []
    for i, (start, end, measure_end) in enumerate(
        [(dates[6], dates[8], dates[11]), (dates[12], dates[13], dates[16])]
    ):
        counterfactual = spend.copy()
        counterfactual[(dates >= start) & (dates <= end), i] = 0.0
        diff = np.exp(_mu_under(mmm, counterfactual, point)) - observed_response
        expected.append(ratio * diff[(dates >= start) & (dates <= measure_end)].sum())
    np.testing.assert_allclose(lift, expected, rtol=1e-10)
    assert mmm._lift_test_calibrations[0]["central_tendency"] == central_tendency


def test_steady_state_table_refused_under_log_link(funnel_mmm_data):
    mmm = _build(funnel_mmm_data, [], link="log")
    table = pd.DataFrame(
        {
            "channel": ["channel_1"],
            "x": [1.0],
            "delta_x": [0.5],
            "delta_y": [0.2],
            "sigma": [0.1],
        }
    )
    with pytest.raises(NotImplementedError, match="windows"):
        mmm.add_lift_test_measurements(table)


def test_window_lift_central_tendency_validated(funnel_mmm):
    dates = pd.DatetimeIndex(funnel_mmm.model.coords["date"])
    with pytest.raises(ValueError, match="central_tendency must be"):
        funnel_mmm.add_lift_test_measurements(
            _window_table(dates, spend_factor=[0.0, 0.0]), central_tendency="mode"
        )
    assert "lift_measurements" not in funnel_mmm.model.named_vars


@pytest.mark.parametrize(
    "channel, start, end, measure_end, factor",
    [
        ("channel_1", 6, 8, 11, 0.0),
        ("channel_1", 6, 8, 8, 0.0),
        ("channel_2", 12, 13, 16, 0.5),
        ("channel_1", 6, 8, 10, 1.5),
        ("channel_1", 20, 22, 23, 0.0),
    ],
    ids=["go-dark", "no-cooldown", "half", "increase", "ends-at-data-end"],
)
def test_window_lift_matches_incrementality(
    funnel_mmm_data, channel, start, end, measure_end, factor
):
    """The window lift is Incrementality's total, summed to ``measurement_end``."""
    import pymc as pm

    base = _build_funnel_mmm(funnel_mmm_data, "identity")
    dates = pd.DatetimeIndex(funnel_mmm_data["X"]["date"].values)
    table = pd.DataFrame(
        {
            "channel": [channel],
            "date_start": [dates[start]],
            "date_end": [dates[end]],
            "measurement_end": [dates[measure_end]],
            "spend_factor": [factor],
            "delta_y": [1.0],
            "sigma": [1.0],
        }
    )
    calibrated = _build_funnel_mmm(funnel_mmm_data, "identity")
    calibrated.add_lift_test_measurements(table)
    name = "lift_measurements_model_estimated_lift_original_scale"
    lift = pm.compute_deterministics(
        base.idata.posterior,
        var_names=[name],
        model=calibrated.model,
        merge_dataset=False,
        progressbar=False,
    )[name].isel({"_lift_measurements_dim": 0})

    split = base.incrementality.split_incremental_contribution_over_time(
        frequency="all_time",
        start_date=dates[start],
        end_date=dates[end],
        counterfactual_spend_factor=factor,
    ).sel(channel=channel)
    through = split.sel(realization_date=slice(dates[start], dates[measure_end])).sum(
        "realization_date"
    )
    # Incrementality reports actual minus counterfactual for a factor of one or
    # below, and counterfactual minus actual above it; the lift is always
    # counterfactual minus actual.
    sign = 1.0 if factor > 1 else -1.0
    np.testing.assert_allclose(lift.values, (sign * through).values, rtol=1e-9)

    # The total differs from the direct path: a regression to direct-only
    # would show here rather than as a numerical mismatch.
    direct = base.incrementality.compute_incremental_contribution(
        frequency="all_time",
        start_date=dates[start],
        end_date=dates[end],
        counterfactual_spend_factor=factor,
        paths="direct",
    ).sel(channel=channel)
    assert not np.allclose(np.abs(lift.values), np.abs(direct.values), rtol=1e-3)


def test_cost_per_target_total_matches_incrementality(funnel_mmm_data):
    """The total ratio equals ``spend_over_contribution(all_time)``, draw for draw."""
    import pymc as pm

    base = _build_funnel_mmm(funnel_mmm_data, "identity")
    calibrated = _build_funnel_mmm(funnel_mmm_data, "identity")
    calibrated.add_cost_per_target_calibration(
        data=funnel_mmm_data["X_df"],
        calibration_data=_cpt_table(),
        central_tendency="median",
    )
    with calibrated.model:
        pmd.Deterministic(
            "total_increment", calibrated._total_channel_increment(CHANNELS)
        )
    increment = pm.compute_deterministics(
        base.idata.posterior,
        var_names=["total_increment"],
        model=calibrated.model,
        merge_dataset=False,
        progressbar=False,
    )["total_increment"]

    spend = funnel_mmm_data["X_df"][CHANNELS].mean()
    ours = xr.DataArray(
        spend.to_numpy(), dims="channel", coords={"channel": CHANNELS}
    ) / increment.mean("date")
    reference = base.incrementality.spend_over_contribution(
        frequency="all_time", central_tendency="median", paths="total"
    )
    np.testing.assert_allclose(
        ours.transpose("chain", "draw", "channel").to_numpy(),
        reference.transpose("chain", "draw", "channel").to_numpy(),
        rtol=1e-9,
    )
