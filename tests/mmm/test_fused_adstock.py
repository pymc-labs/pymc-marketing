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
"""Numerical and integration tests for FusedGeometricAdstockOp."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from pymc.logprob.utils import ParameterValueError
from pymc_extras.prior import Prior
from pytensor.graph import rewrite_graph
from pytensor.xtensor import as_xtensor

from pymc_marketing.mmm import (
    MMM,
    FusedGeometricAdstockOp,
    GeometricAdstock,
    HillSaturation,
    InverseScaledLogisticSaturation,
    LogisticSaturation,
    MediaTransformation,
    MichaelisMentenSaturation,
    fused_geometric_adstock,
)
from pymc_marketing.mmm.fused_ops import FusedGeometricAdstockGradXOp
from pymc_marketing.mmm.transformers import ConvMode, geometric_adstock
from pymc_marketing.serialization import serialization

COMPILE_MODES = ["FAST_RUN", "NUMBA"]


def _pack_point(model: pm.Model, point: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [point[v.name].reshape(-1) for v in model.continuous_value_vars]
    )


def _unpack_grad(model: pm.Model, grad_vec: np.ndarray) -> dict[str, np.ndarray]:
    ip = model.initial_point()
    out: dict[str, np.ndarray] = {}
    offset = 0
    for v in model.continuous_value_vars:
        sh = ip[v.name].shape
        sz = int(np.prod(sh, dtype=np.int64)) if sh else 1
        out[v.name] = grad_vec[offset : offset + sz].reshape(sh)
        offset += sz
    return out


def _central_fd_grad(
    fn, vals: list[np.ndarray], idx: int, eps: float = 3e-6
) -> np.ndarray:
    """Compute central finite-difference gradient of scalar ``fn(*vals)`` wrt ``vals[idx]``."""
    target = vals[idx].astype(np.float64, copy=True)
    grad = np.zeros_like(target, dtype=np.float64)
    flat = target.reshape(-1)
    gflat = grad.reshape(-1)
    for i in range(flat.size):
        orig = flat[i]
        flat[i] = orig + eps
        args_pos = [*vals[:idx], target.copy(), *vals[idx + 1 :]]
        f_pos = float(fn(*args_pos))
        flat[i] = orig - eps
        args_neg = [*vals[:idx], target.copy(), *vals[idx + 1 :]]
        f_neg = float(fn(*args_neg))
        flat[i] = orig
        gflat[i] = (f_pos - f_neg) / (2.0 * eps)
    return grad


def _ref_adstock_xtensor(
    x_np: np.ndarray,
    alpha_np: np.ndarray,
    *,
    x_dims: tuple[str, ...],
    alpha_dims: tuple[str, ...],
    time_dim: str,
    l_max: int,
    normalize: bool,
    mode: ConvMode,
):
    x_pt = pt.tensor(dtype="float64", shape=(None,) * x_np.ndim, name="x")
    a_pt = pt.tensor(dtype="float64", shape=(None,) * alpha_np.ndim, name="alpha")
    y_xt = geometric_adstock(
        as_xtensor(x_pt, dims=x_dims),
        alpha=as_xtensor(a_pt, dims=alpha_dims),
        l_max=l_max,
        dim=time_dim,
        normalize=normalize,
        mode=mode,
        fused=False,
    )
    y_lowered = rewrite_graph(
        y_xt.transpose(*x_dims).values, include=("lower_xtensor",)
    )
    return x_pt, a_pt, y_lowered


@pytest.mark.parametrize("compile_mode", COMPILE_MODES)
@pytest.mark.parametrize(
    "layout",
    [
        "1d_t",
        "2d_tc",
        "2d_ct",
        "3d_gct",
        "3d_tgc",
        "3d_gtc_mid",
        "3d_bcast_alpha_c",
        "3d_bcast_alpha_g",
        "3d_bcast_scalar_alpha",
        "4d_tbgc",
    ],
)
def test_fused_adstock_layouts_forward_vjp_and_fd(
    compile_mode: str,
    layout: str,
) -> None:
    """Forward (< 1e-13), autodiff VJP (< 1e-12), and central FD (< 1e-8) across all tensor layouts."""
    _assert_adstock_layout_case(
        compile_mode=compile_mode,
        normalize=True,
        conv_mode=ConvMode.After,
        layout=layout,
        check_fd=True,
    )


@pytest.mark.parametrize("compile_mode", COMPILE_MODES)
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "conv_mode", [ConvMode.After, ConvMode.Before, ConvMode.Overlap]
)
@pytest.mark.parametrize("layout", ["3d_gct", "3d_tgc"])
def test_fused_adstock_modes_and_normalization_exact_match(
    compile_mode: str,
    normalize: bool,
    conv_mode: ConvMode,
    layout: str,
) -> None:
    """Forward (< 1e-13), autodiff VJP (< 1e-12), and central FD (< 1e-8) across ConvModes & normalize."""
    _assert_adstock_layout_case(
        compile_mode=compile_mode,
        normalize=normalize,
        conv_mode=conv_mode,
        layout=layout,
        check_fd=(compile_mode == "NUMBA"),
    )


def _assert_adstock_layout_case(
    *,
    compile_mode: str,
    normalize: bool,
    conv_mode: ConvMode,
    layout: str,
    check_fd: bool,
) -> None:
    rng = np.random.default_rng(1234)
    l_max = 7

    if layout == "1d_t":
        x_np = rng.uniform(0.0, 2.0, size=(19,))
        a_np = np.array(0.63)
        x_dims, a_dims, time_axis = ("t",), (), -1
    elif layout == "2d_tc":
        x_np = rng.uniform(0.0, 2.0, size=(19, 4))
        a_np = rng.uniform(0.05, 0.92, size=(4,))
        x_dims, a_dims, time_axis = ("t", "c"), ("c",), 0
    elif layout == "2d_ct":
        x_np = rng.uniform(0.0, 2.0, size=(4, 19))
        a_np = rng.uniform(0.05, 0.92, size=(4,))
        x_dims, a_dims, time_axis = ("c", "t"), ("c",), -1
    elif layout == "3d_gct":
        x_np = rng.uniform(0.0, 2.0, size=(3, 4, 19))
        a_np = rng.uniform(0.05, 0.92, size=(3, 4))
        x_dims, a_dims, time_axis = ("g", "c", "t"), ("g", "c"), -1
    elif layout == "3d_tgc":
        x_np = rng.uniform(0.0, 2.0, size=(19, 3, 4))
        a_np = rng.uniform(0.05, 0.92, size=(3, 4))
        x_dims, a_dims, time_axis = ("t", "g", "c"), ("g", "c"), 0
    elif layout == "3d_gtc_mid":
        x_np = rng.uniform(0.0, 2.0, size=(3, 19, 4))
        a_np = rng.uniform(0.05, 0.92, size=(3, 4))
        x_dims, a_dims, time_axis = ("g", "t", "c"), ("g", "c"), 1
    elif layout == "3d_bcast_alpha_c":
        x_np = rng.uniform(0.0, 2.0, size=(3, 4, 19))
        a_np = rng.uniform(0.05, 0.92, size=(4,))
        x_dims, a_dims, time_axis = ("g", "c", "t"), ("c",), -1
    elif layout == "3d_bcast_alpha_g":
        x_np = rng.uniform(0.0, 2.0, size=(19, 3, 4))
        a_np = rng.uniform(0.05, 0.92, size=(3, 1))
        x_dims, a_dims, time_axis = ("t", "g", "c"), ("g",), 0
    elif layout == "3d_bcast_scalar_alpha":
        x_np = rng.uniform(0.0, 2.0, size=(3, 4, 19))
        a_np = np.array(0.42)
        x_dims, a_dims, time_axis = ("g", "c", "t"), (), -1
    else:  # 4d_tbgc
        x_np = rng.uniform(0.0, 2.0, size=(15, 2, 3, 2))
        a_np = rng.uniform(0.05, 0.92, size=(1, 3, 2))
        x_dims, a_dims, time_axis = ("t", "b", "g", "c"), ("g", "c"), 0

    w_np = rng.normal(size=x_np.shape)

    # Reference convolve1d graph
    a_ref_np = a_np.squeeze() if layout in ("3d_bcast_alpha_g", "4d_tbgc") else a_np
    x_ref_pt, a_ref_pt, y_ref_pt = _ref_adstock_xtensor(
        x_np,
        a_ref_np,
        x_dims=x_dims,
        alpha_dims=a_dims,
        time_dim="t",
        l_max=l_max,
        normalize=normalize,
        mode=conv_mode,
    )
    w_ref_pt = pt.as_tensor_variable(w_np)
    loss_ref = (y_ref_pt * w_ref_pt).sum()
    gx_ref_pt, ga_ref_pt = pt.grad(loss_ref, [x_ref_pt, a_ref_pt])
    ref_fn = pytensor.function(
        [x_ref_pt, a_ref_pt], [y_ref_pt, gx_ref_pt, ga_ref_pt], mode="FAST_RUN"
    )
    y_ref, gx_ref, ga_ref = ref_fn(x_np, a_ref_np)

    # Fused Op graph
    x_pt = pt.tensor(dtype="float64", shape=x_np.shape, name="x_f")
    a_pt = pt.tensor(dtype="float64", shape=a_np.shape, name="a_f")
    y_pt = FusedGeometricAdstockOp(
        l_max=l_max, normalize=normalize, mode=conv_mode, time_axis=time_axis
    )(x_pt, a_pt)
    loss_pt = (y_pt * pt.as_tensor_variable(w_np)).sum()
    gx_pt, ga_pt = pt.grad(loss_pt, [x_pt, a_pt])
    fused_fn = pytensor.function([x_pt, a_pt], [y_pt, gx_pt, ga_pt], mode=compile_mode)
    y_fused, gx_fused, ga_fused = fused_fn(x_np, a_np)

    assert np.max(np.abs(y_fused - y_ref)) < 1e-13
    assert np.max(np.abs(gx_fused - gx_ref)) < 1e-12
    assert np.max(np.abs(ga_fused.reshape(ga_ref.shape) - ga_ref)) < 1e-12

    if check_fd:
        loss_only_fn = pytensor.function([x_pt, a_pt], loss_pt, mode=compile_mode)
        fd_ga = _central_fd_grad(loss_only_fn, [x_np, a_np], idx=1)
        fd_gx = _central_fd_grad(loss_only_fn, [x_np, a_np], idx=0)
        assert np.max(np.abs(ga_fused - fd_ga)) < 1e-8
        assert np.max(np.abs(gx_fused - fd_gx)) < 1e-8


@pytest.mark.parametrize(
    "compile_mode,normalize,alpha_edge,l_max",
    [
        ("FAST_RUN", False, 0.0, 1),
        ("FAST_RUN", True, 0.0, 8),
        ("FAST_RUN", False, 1.0, 8),
        ("FAST_RUN", True, 1.0, 25),
        ("FAST_RUN", True, 0.5, 25),
        ("NUMBA", False, 0.0, 1),
        ("NUMBA", True, 0.0, 8),
        ("NUMBA", False, 1e-12, 8),
        ("NUMBA", True, 1e-12, 8),
        ("NUMBA", False, 0.5, 1),
        ("NUMBA", True, 0.5, 25),
        ("NUMBA", False, 1.0, 8),
        ("NUMBA", True, 1.0, 25),
    ],
)
def test_fused_adstock_edge_cases(
    compile_mode: str,
    normalize: bool,
    alpha_edge: float,
    l_max: int,
) -> None:
    """Edge values: alpha=0, alpha=1, l_max=1, l_max > T, impulse & zero spend."""
    rng = np.random.default_rng(99)
    t_len, n_ch = 16, 3
    x_np = rng.uniform(0.0, 5.0, size=(t_len, n_ch))
    x_np[:, 0] = 0.0  # all-zero channel
    x_np[:, 1] = 0.0
    x_np[0, 1] = 1.0  # single impulse
    a_np = np.full((n_ch,), alpha_edge, dtype=np.float64)
    w_np = rng.normal(size=(t_len, n_ch))

    x_ref_pt, a_ref_pt, y_ref_pt = _ref_adstock_xtensor(
        x_np,
        a_np,
        x_dims=("t", "c"),
        alpha_dims=("c",),
        time_dim="t",
        l_max=l_max,
        normalize=normalize,
        mode=ConvMode.After,
    )
    loss_ref = (y_ref_pt * pt.as_tensor_variable(w_np)).sum()
    gx_ref_pt = pt.grad(loss_ref, x_ref_pt)
    y_ref, gx_ref = pytensor.function(
        [x_ref_pt, a_ref_pt], [y_ref_pt, gx_ref_pt], mode="FAST_RUN"
    )(x_np, a_np)

    x_pt = pt.tensor(dtype="float64", shape=(t_len, n_ch))
    a_pt = pt.tensor(dtype="float64", shape=(n_ch,))
    y_pt = FusedGeometricAdstockOp(l_max=l_max, normalize=normalize, time_axis=0)(
        x_pt, a_pt
    )
    loss_pt = (y_pt * pt.as_tensor_variable(w_np)).sum()
    gx_pt, ga_pt = pt.grad(loss_pt, [x_pt, a_pt])
    fn = pytensor.function([x_pt, a_pt], [y_pt, gx_pt, ga_pt], mode=compile_mode)
    y_f, gx_f, ga_f = fn(x_np, a_np)

    assert np.all(np.isfinite(y_f))
    assert np.all(np.isfinite(gx_f))
    assert np.all(np.isfinite(ga_f))
    assert np.max(np.abs(y_f - y_ref)) < 1e-13
    assert np.max(np.abs(gx_f - gx_ref)) < 1e-12

    if 0.0 < alpha_edge < 1.0:
        loss_fn = pytensor.function([x_pt, a_pt], loss_pt, mode=compile_mode)
        fd_ga = _central_fd_grad(loss_fn, [x_np, a_np], idx=1)
        assert np.max(np.abs(ga_f - fd_ga)) < 1e-8


def test_fused_adstock_xtensor_broadcasting_and_invalid_core_dim_parity() -> None:
    """XTensor helper broadcasts new alpha dims and matches baseline ValueError if alpha carries core dim."""
    rng = np.random.default_rng(21)
    x_xt = as_xtensor(rng.uniform(0.1, 2.0, size=(12, 3)), dims=("date", "channel"))
    alpha_geo_xt = as_xtensor(
        rng.uniform(0.1, 0.8, size=(2, 3)), dims=("geo", "channel")
    )
    y_f = geometric_adstock(
        x_xt, alpha=alpha_geo_xt, l_max=5, dim="date", normalize=True, fused=True
    )
    y_r = geometric_adstock(
        x_xt, alpha=alpha_geo_xt, l_max=5, dim="date", normalize=True, fused=False
    )
    np.testing.assert_allclose(
        y_f.transpose("date", "geo", "channel").eval(),
        y_r.transpose("date", "geo", "channel").eval(),
        rtol=0,
        atol=1e-13,
    )

    alpha_tv_xt = as_xtensor(
        rng.uniform(0.1, 0.8, size=(12, 3)), dims=("date", "channel")
    )
    for fused in (False, True):
        with pytest.raises(ValueError, match="invalid core dims"):
            geometric_adstock(
                x_xt,
                alpha=alpha_tv_xt,
                l_max=5,
                dim="date",
                normalize=True,
                fused=fused,
            )


def test_python_fallback_without_numba_mode() -> None:
    """Pure Python/NumPy ``FAST_COMPILE`` execution works without Numba lowering."""
    rng = np.random.default_rng(11)
    x_np = rng.uniform(0.1, 2.0, size=(3, 4, 15))
    a_np = rng.uniform(0.1, 0.9, size=(3, 4))
    w_np = rng.normal(size=x_np.shape)

    x_pt = pt.tensor(dtype="float64", shape=x_np.shape)
    a_pt = pt.tensor(dtype="float64", shape=a_np.shape)
    y_pt = FusedGeometricAdstockOp(l_max=5, normalize=True, time_axis=-1)(x_pt, a_pt)
    ga_pt = pt.grad((y_pt * pt.as_tensor_variable(w_np)).sum(), a_pt)

    py_fn = pytensor.function([x_pt, a_pt], [y_pt, ga_pt], mode="FAST_COMPILE")
    nb_fn = pytensor.function([x_pt, a_pt], [y_pt, ga_pt], mode="NUMBA")
    y_py, ga_py = py_fn(x_np, a_np)
    y_nb, ga_nb = nb_fn(x_np, a_np)
    assert np.max(np.abs(y_py - y_nb)) < 1e-14
    assert np.max(np.abs(ga_py - ga_nb)) < 1e-14


def test_bad_alpha_raises_parameter_value_error() -> None:
    """Out-of-domain alpha (< 0 or > 1) raises ParameterValueError in fused helper."""
    x = np.ones((10, 2))
    for bad_alpha in [-0.1, 1.2]:
        y = fused_geometric_adstock(x, alpha=bad_alpha, l_max=4, time_axis=0)
        with pytest.raises(ParameterValueError):
            y.eval()


def test_geometric_adstock_component_fused_roundtrip_and_curves() -> None:
    """GeometricAdstock(fused=True) preserves repr, serialization, curves, and halflife."""
    ad_default = GeometricAdstock(l_max=8)
    assert ad_default.fused is False
    assert "fused" not in ad_default.to_dict()

    ad_fused = GeometricAdstock(
        l_max=8,
        normalize=True,
        parametrization="halflife",
        priors={"halflife": Prior("InverseGamma", alpha=3, beta=2, dims="channel")},
        fused=True,
    )
    d = serialization.serialize(ad_fused)
    restored = serialization.deserialize(d)
    assert isinstance(restored, GeometricAdstock)
    assert restored.fused is True
    assert restored == ad_fused
    assert restored != ad_default

    coords = {"channel": ["A", "B", "C"]}
    prior = restored.sample_prior(coords=coords, draws=10, random_seed=0)
    curve = restored.sample_curve(prior, progressbar=False)
    assert curve.sizes["channel"] == 3
    assert curve.sizes["time since exposure"] == 8

    shares = restored.cumulative_weights(prior, horizon=3, progressbar=False)
    assert np.all((shares.values >= 0.0) & (shares.values <= 1.0))


@pytest.mark.parametrize(
    "sat_cls",
    [
        LogisticSaturation,
        InverseScaledLogisticSaturation,
        HillSaturation,
        MichaelisMentenSaturation,
    ],
)
def test_mmm_multigeo_logp_and_dlogp_exact_match_vs_baseline(sat_cls) -> None:
    """Multi-geo MMM logp and dlogp match baseline convolve1d to < 1e-12 in NUMBA mode."""
    rng = np.random.default_rng(42)
    g_len, t_len, c_len = 3, 35, 4
    dates = pd.date_range("2024-01-01", periods=t_len, freq="W-MON")
    rows = []
    for g in range(g_len):
        for t_idx, d in enumerate(dates):
            row: dict[str, object] = {"date": d, "geo": f"geo_{g}"}
            for c in range(c_len):
                row[f"ch_{c}"] = float(rng.exponential(50.0))
            row["ctrl_0"] = float(rng.normal())
            row["y"] = float(
                200.0
                + 20.0 * np.sin(2.0 * np.pi * t_idx / 52.0)
                + rng.normal(0.0, 10.0)
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    X = df.drop(columns=["y"])
    y = df["y"]

    def _build(fused: bool) -> MMM:
        m = MMM(
            date_column="date",
            channel_columns=[f"ch_{c}" for c in range(c_len)],
            control_columns=["ctrl_0"],
            target_column="y",
            adstock=GeometricAdstock(l_max=8, fused=fused),
            saturation=sat_cls(),
            yearly_seasonality=2,
            dims=("geo",),
        )
        m.build_model(X, y)
        return m

    mmm_base = _build(fused=False)
    mmm_fused = _build(fused=True)

    sm_base = mmm_base._get_sampling_model()
    sm_fused = mmm_fused._get_sampling_model()

    fn_base = sm_base.logp_dlogp_function(mode="NUMBA", ravel_inputs=True)
    fn_fused = sm_fused.logp_dlogp_function(mode="NUMBA", ravel_inputs=True)
    fn_base.set_extra_values({})
    fn_fused.set_extra_values({})

    # Verify FusedGeometricAdstockOp is active and GradXOp is pruned when spend X is constant
    fgraph_ops = {
        type(n.op) for n in fn_fused._pytensor_function.maker.fgraph.apply_nodes
    }
    assert FusedGeometricAdstockOp in fgraph_ops
    assert FusedGeometricAdstockGradXOp not in fgraph_ops

    ip_base = sm_base.initial_point()
    for _ in range(5):
        point = {
            name: rng.normal(loc=0.0, scale=0.35, size=val.shape).astype(val.dtype)
            for name, val in ip_base.items()
        }
        lp_b, g_b = fn_base(_pack_point(sm_base, point))
        lp_f, g_f = fn_fused(_pack_point(sm_fused, point))
        assert abs(float(lp_f) - float(lp_b)) < 1e-12
        gb_dict = _unpack_grad(sm_base, g_b)
        gf_dict = _unpack_grad(sm_fused, g_f)
        for name in ip_base:
            assert np.max(np.abs(gf_dict[name] - gb_dict[name])) < 1e-12


@pytest.mark.parametrize("adstock_first", [True, False])
def test_media_transformation_fused_matches_baseline(adstock_first: bool) -> None:
    """MediaTransformation with GeometricAdstock(fused=True) matches baseline for both orderings."""
    rng = np.random.default_rng(314)
    x_np = rng.uniform(0.05, 2.0, size=(20, 3))
    coords = {"date": np.arange(20), "channel": ["c0", "c1", "c2"]}

    def _compile_mt(fused: bool):
        mt = MediaTransformation(
            adstock=GeometricAdstock(l_max=6, fused=fused).set_dims_for_all_priors(
                "channel"
            ),
            saturation=HillSaturation().set_dims_for_all_priors("channel"),
            adstock_first=adstock_first,
            dims=("channel",),
        )
        with pm.Model(coords=coords) as model:
            out = mt(as_xtensor(x_np, dims=("date", "channel")), dim="date")
            mu = out.transpose("date", "channel").values
            pm.Normal("obs", mu=mu, sigma=1.0, observed=np.zeros_like(x_np))
        fn = model.logp_dlogp_function(mode="NUMBA", ravel_inputs=True)
        fn.set_extra_values({})
        return model, fn

    m0, fn0 = _compile_mt(False)
    m1, fn1 = _compile_mt(True)
    ip0 = m0.initial_point()
    point = {
        name: rng.normal(scale=0.3, size=val.shape).astype(val.dtype)
        for name, val in ip0.items()
    }
    lp0, g0 = fn0(_pack_point(m0, point))
    lp1, g1 = fn1(_pack_point(m1, point))
    assert abs(float(lp1) - float(lp0)) < 1e-12
    g0_dict = _unpack_grad(m0, g0)
    g1_dict = _unpack_grad(m1, g1)
    for name in ip0:
        assert np.max(np.abs(g1_dict[name] - g0_dict[name])) < 1e-12
