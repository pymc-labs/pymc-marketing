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
"""Fused Geometric Adstock PyTensor Op with analytic VJP and Numba lowering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytensor.tensor as pt
from pymc.logprob.utils import CheckParameterValue
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.scalar.basic import upcast
from pytensor.tensor.type import tensor
from pytensor.tensor.variable import TensorVariable
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable

try:
    from numba.np.unsafe.ndarray import to_fixed_tuple
    from pytensor.link.numba.dispatch import basic as numba_basic
    from pytensor.link.numba.dispatch.basic import (
        default_hash_key_from_props,
        register_funcify_and_cache_key,
    )

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional runtime dependency
    _HAS_NUMBA = False

_ALPHA_CHECK_OP = CheckParameterValue(
    msg="0 < alpha <= 1", can_be_replaced_by_ninf=False
)
_VALID_MODES = ("After", "Before", "Overlap")
_MODE_TO_CODE = {"After": 0, "Before": 1, "Overlap": 2}


def _mode_offset(l_max: int, mode_code: int) -> int:
    if mode_code == 0:
        return 0
    return l_max - 1 if mode_code == 1 else (l_max - 1) - (l_max // 2)


def _promote_float_dtype(*dtypes: str) -> str:
    dt = upcast(*dtypes)
    return str(pytensor.config.floatX) if np.dtype(dt).kind != "f" else str(dt)


def _static_broadcast_dim(s1: int | None, s2: int | None) -> int | None:
    if s1 == 1:
        return s2
    if s2 == 1:
        return s1
    if s1 is not None and s2 is not None and s1 != s2:
        raise ValueError(f"Incompatible batch shapes in fused adstock op: {s1} vs {s2}")
    return s1 if s1 is not None else s2


def _check_alpha_tensor(alpha: TensorVariable) -> TensorVariable:
    sh = alpha.type.shape
    checked = _ALPHA_CHECK_OP(alpha, ((alpha >= 0) & (alpha <= 1)).all())
    return pt.specify_shape(checked, sh) if any(s is not None for s in sh) else checked


# --- Vectorized NumPy fallback kernels (used by Op.perform) ---


def _np_prepare_tb(x: np.ndarray, alpha: np.ndarray, time_axis: int):
    ax = time_axis % x.ndim
    perm = (ax, *[i for i in range(x.ndim) if i != ax])
    inv_perm = tuple(int(i) for i in np.argsort(perm))
    x_t = x if ax == 0 else np.transpose(x, perm)
    t_len, x_batch = x_t.shape[0], x_t.shape[1:]
    out_batch = np.broadcast_shapes(x_batch, alpha.shape)
    b_total = int(np.prod(out_batch, dtype=np.int64)) if out_batch else 1
    if x_batch != out_batch:
        x_t = np.broadcast_to(x_t, (t_len, *out_batch))
    x_tb = np.ascontiguousarray(x_t).reshape(t_len, b_total)
    alpha_b = np.ascontiguousarray(
        alpha if alpha.shape == out_batch else np.broadcast_to(alpha, out_batch)
    ).reshape(b_total)
    return x_tb, alpha_b, out_batch, t_len, ax, perm, inv_perm


def _np_to_tb(arr: np.ndarray, ax: int, perm: tuple[int, ...], t_len: int, b_tot: int):
    return (arr if ax == 0 else np.transpose(arr, perm)).reshape(t_len, b_tot)


def _np_sum_to_shape(
    arr: np.ndarray, target_shape: tuple[int, ...], dtype: np.dtype
) -> np.ndarray:
    padded = (1,) * (arr.ndim - len(target_shape)) + target_shape
    if arr.shape != padded:
        axes = tuple(
            i
            for i, (sa, st) in enumerate(zip(arr.shape, padded, strict=True))
            if st == 1 and sa != 1
        )
        if axes:
            arr = arr.sum(axis=axes, keepdims=True, dtype=np.float64)
    return arr.astype(dtype, copy=False).reshape(target_shape)


def _np_lag_corr_tb(
    src_tb: np.ndarray,
    alpha_b: np.ndarray,
    l_max: int,
    normalize: bool,
    mode_code: int,
    adjoint: bool = False,
) -> np.ndarray:
    t_len, b_total = src_tb.shape
    out_tb = np.zeros((t_len, b_total), dtype=np.float64)
    if t_len > 0 and b_total > 0:
        a64 = alpha_b.astype(np.float64)
        w = np.empty((l_max, b_total), dtype=np.float64)
        w[0, :] = 1.0
        for k in range(1, l_max):
            w[k, :] = w[k - 1, :] * a64
        if normalize:
            w /= w.sum(axis=0, keepdims=True)
        offset = _mode_offset(l_max, mode_code)
        for k in range(l_max):
            t0, t1 = max(0, k - offset), min(t_len, t_len + k - offset)
            if t0 < t1:
                s0, s1 = t0 + offset - k, t1 + offset - k
                if adjoint:
                    out_tb[s0:s1, :] += w[k, :][None, :] * src_tb[t0:t1, :]
                else:
                    out_tb[t0:t1, :] += w[k, :][None, :] * src_tb[s0:s1, :]
    return out_tb


def _np_grad_alpha_tb(
    x_tb: np.ndarray,
    alpha_b: np.ndarray,
    u_tb: np.ndarray,
    gu_tb: np.ndarray,
    l_max: int,
    normalize: bool,
    mode_code: int,
) -> np.ndarray:
    t_len, b_total = x_tb.shape
    da_b = np.zeros(b_total, dtype=np.float64)
    if t_len > 0 and b_total > 0:
        a64 = alpha_b.astype(np.float64)
        vk = np.ones(b_total, dtype=np.float64)
        sw = np.ones(b_total, dtype=np.float64)
        dsw = np.zeros(b_total, dtype=np.float64)
        offset = _mode_offset(l_max, mode_code)
        for k in range(1, l_max):
            dvk = float(k) * vk
            t0, t1 = max(0, k - offset), min(t_len, t_len + k - offset)
            if t0 < t1:
                s0, s1 = t0 + offset - k, t1 + offset - k
                da_b += dvk * (gu_tb[t0:t1, :] * x_tb[s0:s1, :]).sum(
                    axis=0, dtype=np.float64
                )
            vk = vk * a64
            sw += vk
            dsw += dvk
        if normalize:
            da_b = (da_b - dsw * (gu_tb * u_tb).sum(axis=0, dtype=np.float64)) / sw
    return da_b


# --- PyTensor Op Definitions ---


class _BaseFusedAdstockOp(Op):
    __props__ = ("l_max", "normalize", "mode", "time_axis")

    def __init__(
        self,
        l_max: int,
        normalize: bool = False,
        mode: Any = "After",
        time_axis: int = -1,
    ) -> None:
        if isinstance(l_max, bool) or not isinstance(l_max, int | np.integer):
            raise TypeError(f"l_max must be an integer, got {l_max!r}")
        if l_max <= 0:
            raise ValueError(f"l_max must be greater than 0, got {l_max}")
        if isinstance(time_axis, bool) or not isinstance(time_axis, int | np.integer):
            raise TypeError(f"time_axis must be an integer, got {time_axis!r}")
        mode_str = str(getattr(mode, "value", mode))
        if mode_str not in _VALID_MODES:
            raise ValueError(
                f"Wrong Mode: {mode!r}, expected one of {', '.join(_VALID_MODES)}"
            )
        self.l_max = int(l_max)
        self.normalize = bool(normalize)
        self.mode = mode_str
        self.time_axis = int(time_axis)

    @property
    def mode_code(self) -> int:
        """Integer code for ``self.mode``."""
        return _MODE_TO_CODE[self.mode]

    @staticmethod
    def _cast_vars(*raw_vars: Any) -> list[TensorVariable]:
        vs = [pt.as_tensor_variable(v) for v in raw_vars]
        dt = _promote_float_dtype(*(v.dtype for v in vs))
        return [v.astype(dt) for v in vs]


class FusedGeometricAdstockGradAlphaOp(_BaseFusedAdstockOp):
    """Analytic reverse-mode VJP wrt ``alpha`` for :class:`FusedGeometricAdstockOp`."""

    def make_node(self, x, alpha, y, dy) -> Apply:
        """Create Apply node for ``dalpha``."""
        vc = self._cast_vars(x, alpha, y, dy)
        return Apply(self, vc, [vc[1].type()])

    def infer_shape(self, node, input_shapes):
        """Infer output shape matching ``alpha``."""
        return [input_shapes[1]]

    def perform(self, node, inputs, outputs) -> None:
        """Evaluate ``dalpha`` in Python/NumPy."""
        x, alpha, y, dy = inputs
        x_tb, a_b, out_b, t_len, ax, perm, _ = _np_prepare_tb(x, alpha, self.time_axis)
        y_tb = _np_to_tb(y, ax, perm, t_len, a_b.shape[0])
        dy_tb = _np_to_tb(dy, ax, perm, t_len, a_b.shape[0])
        da_b = _np_grad_alpha_tb(
            x_tb, a_b, y_tb, dy_tb, self.l_max, self.normalize, self.mode_code
        )
        outputs[0][0] = _np_sum_to_shape(da_b.reshape(out_b), alpha.shape, alpha.dtype)


class FusedGeometricAdstockGradXOp(_BaseFusedAdstockOp):
    """Analytic reverse-mode VJP wrt ``x`` for :class:`FusedGeometricAdstockOp`."""

    def make_node(self, x, alpha, dy) -> Apply:
        """Create Apply node for ``dx``."""
        vc = self._cast_vars(x, alpha, dy)
        return Apply(self, vc, [vc[0].type()])

    def infer_shape(self, node, input_shapes):
        """Infer output shape matching ``x``."""
        return [input_shapes[0]]

    def perform(self, node, inputs, outputs) -> None:
        """Evaluate ``dx`` in Python/NumPy."""
        x, alpha, dy = inputs
        _, a_b, out_b, t_len, ax, perm, inv = _np_prepare_tb(x, alpha, self.time_axis)
        dy_tb = _np_to_tb(dy, ax, perm, t_len, a_b.shape[0])
        dx_tb = _np_lag_corr_tb(
            dy_tb, a_b, self.l_max, self.normalize, self.mode_code, adjoint=True
        )
        x_b = x.shape[:ax] + x.shape[ax + 1 :]
        dx_t = _np_sum_to_shape(dx_tb.reshape((t_len, *out_b)), (t_len, *x_b), x.dtype)
        outputs[0][0] = (
            dx_t if ax == 0 else np.ascontiguousarray(np.transpose(dx_t, inv))
        ).reshape(x.shape)


class FusedGeometricAdstockOp(_BaseFusedAdstockOp):
    """Fused Geometric Adstock PyTensor Op with analytic VJP and Numba lowering."""

    def make_node(self, x, alpha) -> Apply:
        """Create Apply node for fused geometric adstock."""
        x_var = pt.as_tensor_variable(x)
        if x_var.ndim < 1:
            raise ValueError(f"Input x must have ndim >= 1, got {x_var.ndim}")
        if self.time_axis < -x_var.ndim or self.time_axis >= x_var.ndim:
            raise ValueError(
                f"time_axis={self.time_axis} out of bounds for x.ndim={x_var.ndim}"
            )
        ax_pos, batch_ndim = self.time_axis % x_var.ndim, x_var.ndim - 1
        alpha_raw = pt.as_tensor_variable(alpha)
        if alpha_raw.ndim > batch_ndim:
            raise ValueError(
                f"Parameter alpha has ndim={alpha_raw.ndim}, expected <= {batch_ndim}"
            )
        dtype = _promote_float_dtype(x_var.dtype, alpha_raw.dtype)
        x_var, alpha_var = x_var.astype(dtype), alpha_raw.astype(dtype)
        if alpha_var.ndim < batch_ndim:
            alpha_var = pt.shape_padleft(alpha_var, batch_ndim - alpha_var.ndim)
        x_batch = x_var.type.shape[:ax_pos] + x_var.type.shape[ax_pos + 1 :]
        out_batch = tuple(
            _static_broadcast_dim(a, b)
            for a, b in zip(x_batch, alpha_var.type.shape, strict=True)
        )
        out_shape = (*out_batch[:ax_pos], x_var.type.shape[ax_pos], *out_batch[ax_pos:])
        return Apply(self, [x_var, alpha_var], [tensor(dtype=dtype, shape=out_shape)])

    def infer_shape(self, node, input_shapes):
        """Infer symbolic output shape."""
        x_sh, a_sh = input_shapes
        ax = self.time_axis % len(x_sh)
        x_b = x_sh[:ax] + x_sh[ax + 1 :]
        b_out = tuple(pt.maximum(sx, sa) for sx, sa in zip(x_b, a_sh, strict=True))
        return [(*b_out[:ax], x_sh[ax], *b_out[ax:])]

    def perform(self, node, inputs, outputs) -> None:
        """Evaluate fused geometric adstock in Python/NumPy."""
        x, alpha = inputs
        x_tb, a_b, out_b, t_len, ax, _, inv = _np_prepare_tb(x, alpha, self.time_axis)
        y_tb = _np_lag_corr_tb(
            x_tb, a_b, self.l_max, self.normalize, self.mode_code, adjoint=False
        )
        arr_t = y_tb.astype(x.dtype, copy=False).reshape((t_len, *out_b))
        outputs[0][0] = (
            arr_t if ax == 0 else np.ascontiguousarray(np.transpose(arr_t, inv))
        )

    def pullback(self, inputs, outputs, output_grads):
        """Compute reverse-mode VJP wrt ``(x, alpha)``."""
        x, alpha = inputs
        (y,), (dy,) = outputs, output_grads
        kw = {
            "l_max": self.l_max,
            "normalize": self.normalize,
            "mode": self.mode,
            "time_axis": self.time_axis,
        }
        return [
            FusedGeometricAdstockGradXOp(**kw)(x, alpha, dy),
            FusedGeometricAdstockGradAlphaOp(**kw)(x, alpha, y, dy),
        ]


# --- Numba nopython Lowering (active when Numba is installed) ---

if _HAS_NUMBA:

    @numba_basic.numba_njit(fastmath=False)
    def _nb_1d_tb(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr).reshape((-1, 1))

    @numba_basic.numba_njit(fastmath=False)
    def _nb_1d_alpha(alpha: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(alpha).reshape((1,)).astype(np.float64)

    @numba_basic.numba_njit(fastmath=False)
    def _nb_out_shapes(
        t_len: int, xb_sh: tuple[int, ...], a_sh: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, int]:
        k_dims = len(xb_sh)
        out_b = np.empty(k_dims, dtype=np.int64)
        out_sh = np.empty(k_dims + 1, dtype=np.int64)
        out_sh[0] = t_len
        b_tot = 1
        for i in range(k_dims):
            sx, sa = xb_sh[i], a_sh[i]
            so = sa if sa > sx else sx
            if (sx != so and sx != 1) or (sa != so and sa != 1):
                raise ValueError("Incompatible batch shapes")
            out_b[i] = so
            out_sh[i + 1] = so
            b_tot *= so
        return out_b, out_sh, b_tot

    @numba_basic.numba_njit(fastmath=False)
    def _nb_reduce_tb(
        grad_tb: np.ndarray, b_sh: tuple[int, ...], out_b: np.ndarray
    ) -> np.ndarray:
        t_len, b_tot = grad_tb.shape
        k_dims = out_b.shape[0]
        same = True
        cols = 1
        for i in range(k_dims):
            cols *= b_sh[i]
            if b_sh[i] != out_b[i]:
                same = False
        if same:
            return grad_tb
        out = np.zeros((t_len, cols), dtype=np.float64)
        for b in range(b_tot):
            rem, fp, st = b, 0, 1
            for i in range(k_dims - 1, -1, -1):
                os, ps = out_b[i], b_sh[i]
                coord = rem % os
                rem //= os
                if ps != 1:
                    fp += coord * st
                st *= ps
            for t in range(t_len):
                out[t, fp] += grad_tb[t, b]
        return out

    @numba_basic.numba_njit(fastmath=False)
    def _nb_core_lag_pass(
        src_tb: np.ndarray,
        alpha_b: np.ndarray,
        l_max: int,
        normalize: bool,
        offset: int,
        adjoint: bool,
    ) -> np.ndarray:
        t_len, b_tot = src_tb.shape
        out_tb = np.zeros((t_len, b_tot), dtype=np.float64)
        if t_len == 0 or b_tot == 0:
            return out_tb
        w = np.empty((l_max, b_tot), dtype=np.float64)
        for b in range(b_tot):
            w[0, b] = 1.0
        for k in range(1, l_max):
            for b in range(b_tot):
                w[k, b] = w[k - 1, b] * alpha_b[b]
        if normalize:
            for b in range(b_tot):
                sw = 0.0
                for k in range(l_max):
                    sw += w[k, b]
                invs = 1.0 / sw
                for k in range(l_max):
                    w[k, b] *= invs
        for k in range(l_max):
            t0 = k - offset if k - offset > 0 else 0
            t1 = t_len + k - offset if k - offset < 0 else t_len
            delta = offset - k
            if adjoint:
                for t in range(t0, t1):
                    s = t + delta
                    for b in range(b_tot):
                        out_tb[s, b] += w[k, b] * float(src_tb[t, b])
            else:
                for t in range(t0, t1):
                    s = t + delta
                    for b in range(b_tot):
                        out_tb[t, b] += w[k, b] * float(src_tb[s, b])
        return out_tb

    @numba_basic.numba_njit(fastmath=False)
    def _nb_core_grad_alpha(
        x_tb: np.ndarray,
        alpha_b: np.ndarray,
        y_tb: np.ndarray,
        dy_tb: np.ndarray,
        l_max: int,
        normalize: bool,
        offset: int,
    ) -> np.ndarray:
        t_len, b_tot = x_tb.shape
        d_alpha = np.zeros(b_tot, dtype=np.float64)
        if t_len == 0 or b_tot == 0:
            return d_alpha
        w = np.ones(b_tot, dtype=np.float64)
        sw = np.ones(b_tot, dtype=np.float64)
        dsw = np.zeros(b_tot, dtype=np.float64)
        c_row = np.empty(b_tot, dtype=np.float64)
        for k in range(1, l_max):
            fk = float(k)
            for b in range(b_tot):
                c_row[b] = 0.0
            t0 = k - offset if k - offset > 0 else 0
            t1 = t_len + k - offset if k - offset < 0 else t_len
            delta = offset - k
            for t in range(t0, t1):
                s = t + delta
                for b in range(b_tot):
                    c_row[b] += float(dy_tb[t, b]) * float(x_tb[s, b])
            for b in range(b_tot):
                dvk = fk * w[b]
                d_alpha[b] += dvk * c_row[b]
                vk = w[b] * alpha_b[b]
                w[b] = vk
                sw[b] += vk
                dsw[b] += dvk
        if normalize:
            ydot = np.zeros(b_tot, dtype=np.float64)
            for t in range(t_len):
                for b in range(b_tot):
                    ydot[b] += float(dy_tb[t, b]) * float(y_tb[t, b])
            for b in range(b_tot):
                d_alpha[b] = (d_alpha[b] - dsw[b] * ydot[b]) / sw[b]
        return d_alpha

    def _op_meta(op: _BaseFusedAdstockOp, node):
        x_ndim = node.inputs[0].type.ndim
        dt = np.dtype(node.outputs[0].type.dtype)
        ax = op.time_axis % x_ndim
        perm = (ax, *[i for i in range(x_ndim) if i != ax])
        inv = tuple(int(i) for i in np.argsort(perm))
        key = default_hash_key_from_props(op, x_ndim=x_ndim, dtype=str(dt), ver=2)
        return x_ndim, x_ndim - 1, dt, ax, perm, inv, key

    def _make_prep_ax0(x_ndim: int, k_dims: int):
        @numba_basic.numba_njit(fastmath=False)
        def _prep(x_t, alpha):
            t_len = x_t.shape[0]
            out_b, out_sh, b_tot = _nb_out_shapes(t_len, x_t.shape[1:], alpha.shape)
            sh_tup = to_fixed_tuple(out_sh, x_ndim)
            b_tup = to_fixed_tuple(out_b, k_dims)
            x_exp = x_t if x_t.shape == sh_tup else np.broadcast_to(x_t, sh_tup)
            a_exp = alpha if alpha.shape == b_tup else np.broadcast_to(alpha, b_tup)
            x_tb = np.ascontiguousarray(x_exp).reshape((t_len, b_tot))
            a_b = np.ascontiguousarray(a_exp).reshape((b_tot,)).astype(np.float64)
            return t_len, out_b, sh_tup, b_tot, x_tb, a_b

        return _prep

    @register_funcify_and_cache_key(FusedGeometricAdstockOp)
    def _numba_funcify_fwd(op: FusedGeometricAdstockOp, node, **kwargs):
        x_ndim, k_dims, dt, ax, perm, inv, key = _op_meta(op, node)
        l_max, norm, off = op.l_max, op.normalize, _mode_offset(op.l_max, op.mode_code)
        if k_dims == 0:

            @numba_basic.numba_njit(fastmath=False)
            def impl_1d(x, alpha):
                y = _nb_core_lag_pass(
                    _nb_1d_tb(x), _nb_1d_alpha(alpha), l_max, norm, off, False
                )
                return y.reshape(x.shape).astype(dt)

            return impl_1d, key

        prep = _make_prep_ax0(x_ndim, k_dims)

        @numba_basic.numba_njit(fastmath=False)
        def _ax0(x_t, alpha):
            _, _, sh_tup, _, x_tb, a_b = prep(x_t, alpha)
            y_tb = _nb_core_lag_pass(x_tb, a_b, l_max, norm, off, False)
            return y_tb.reshape(sh_tup).astype(dt)

        if ax == 0:
            return _ax0, key

        @numba_basic.numba_njit(fastmath=False)
        def _perm(x, alpha):
            return np.ascontiguousarray(
                np.transpose(_ax0(np.transpose(x, perm), alpha), inv)
            )

        return _perm, key

    @register_funcify_and_cache_key(FusedGeometricAdstockGradAlphaOp)
    def _numba_funcify_grad_alpha(op: FusedGeometricAdstockGradAlphaOp, node, **kwargs):
        x_ndim, k_dims, dt, ax, perm, _, key = _op_meta(op, node)
        l_max, norm, off = op.l_max, op.normalize, _mode_offset(op.l_max, op.mode_code)
        if k_dims == 0:

            @numba_basic.numba_njit(fastmath=False)
            def impl_1d(x, alpha, y, dy):
                a_b = _nb_1d_alpha(alpha)
                da = _nb_core_grad_alpha(
                    _nb_1d_tb(x), a_b, _nb_1d_tb(y), _nb_1d_tb(dy), l_max, norm, off
                )
                return da.astype(dt).reshape(alpha.shape)

            return impl_1d, key

        prep = _make_prep_ax0(x_ndim, k_dims)

        @numba_basic.numba_njit(fastmath=False)
        def _ax0(x_t, alpha, y_t, dy_t):
            t_len, out_b, _, b_tot, x_tb, a_b = prep(x_t, alpha)
            y_tb = np.ascontiguousarray(y_t).reshape((t_len, b_tot))
            dy_tb = np.ascontiguousarray(dy_t).reshape((t_len, b_tot))
            da_b = _nb_core_grad_alpha(x_tb, a_b, y_tb, dy_tb, l_max, norm, off)
            da_red = _nb_reduce_tb(da_b.reshape((1, b_tot)), alpha.shape, out_b)
            return da_red.astype(dt).reshape(alpha.shape)

        if ax == 0:
            return _ax0, key

        @numba_basic.numba_njit(fastmath=False)
        def _perm(x, alpha, y, dy):
            y_p, dy_p = np.transpose(y, perm), np.transpose(dy, perm)
            return _ax0(np.transpose(x, perm), alpha, y_p, dy_p)

        return _perm, key

    @register_funcify_and_cache_key(FusedGeometricAdstockGradXOp)
    def _numba_funcify_grad_x(op: FusedGeometricAdstockGradXOp, node, **kwargs):
        _, k_dims, dt, ax, perm, inv, key = _op_meta(op, node)
        l_max, norm, off = op.l_max, op.normalize, _mode_offset(op.l_max, op.mode_code)
        if k_dims == 0:

            @numba_basic.numba_njit(fastmath=False)
            def impl_1d(x, alpha, dy):
                dx = _nb_core_lag_pass(
                    _nb_1d_tb(dy), _nb_1d_alpha(alpha), l_max, norm, off, True
                )
                return dx.reshape(x.shape).astype(dt)

            return impl_1d, key

        @numba_basic.numba_njit(fastmath=False)
        def _ax0(x_t, alpha, dy_t):
            t_len = dy_t.shape[0]
            out_b, _, b_tot = _nb_out_shapes(t_len, x_t.shape[1:], alpha.shape)
            b_tup = to_fixed_tuple(out_b, k_dims)
            a_exp = alpha if alpha.shape == b_tup else np.broadcast_to(alpha, b_tup)
            dy_tb = np.ascontiguousarray(dy_t).reshape((t_len, b_tot))
            a_b = np.ascontiguousarray(a_exp).reshape((b_tot,)).astype(np.float64)
            dx_tb = _nb_core_lag_pass(dy_tb, a_b, l_max, norm, off, True)
            return (
                _nb_reduce_tb(dx_tb, x_t.shape[1:], out_b).astype(dt).reshape(x_t.shape)
            )

        if ax == 0:
            return _ax0, key

        @numba_basic.numba_njit(fastmath=False)
        def _perm(x, alpha, dy):
            dx_t = _ax0(np.transpose(x, perm), alpha, np.transpose(dy, perm))
            return np.ascontiguousarray(np.transpose(dx_t, inv))

        return _perm, key


# --- XTensor / Tensor Alignment & High-Level Helper ---


def _align_xtensor_inputs(
    x: XTensorVariable, alpha: XTensorVariable, dim: str
) -> tuple[TensorVariable, TensorVariable, tuple[str, ...], int]:
    if dim not in x.dims:
        raise ValueError(f"dim={dim!r} not found in x.dims={x.dims}")
    batch_dims = tuple(dict.fromkeys([*(d for d in x.dims if d != dim), *alpha.dims]))
    if x.dims == (dim, *batch_dims):
        x_val, out_dims, time_axis = x.values, (dim, *batch_dims), 0
    elif x.dims == (*batch_dims, dim):
        x_val, out_dims, time_axis = x.values, (*batch_dims, dim), -1
    else:
        x_perm = x.transpose(dim, *(d for d in batch_dims if d in x.dims))
        x_val = x_perm.values
        for idx, b_dim in enumerate(batch_dims, start=1):
            if b_dim not in x_perm.dims:
                x_val = pt.expand_dims(x_val, axis=idx)
        out_dims, time_axis = (dim, *batch_dims), 0

    present_a = [d for d in batch_dims if d in alpha.dims]
    a_val = (alpha.transpose(*present_a) if present_a else alpha).values
    for idx, b_dim in enumerate(batch_dims):
        if b_dim not in alpha.dims:
            a_val = pt.expand_dims(a_val, axis=idx)
    return x_val, a_val, out_dims, time_axis


def fused_geometric_adstock(
    x: Any,
    alpha: Any = 0.0,
    l_max: int = 12,
    *,
    dim: str | None = None,
    normalize: bool = False,
    mode: Any = "After",
    time_axis: int = -1,
    check_alpha: bool = True,
) -> TensorVariable | XTensorVariable:
    """Apply fused geometric adstock to an ``XTensorVariable`` or ``TensorVariable``."""
    if dim is not None or isinstance(x, XTensorVariable):
        if dim is None:
            raise ValueError("`dim` is required when `x` is an XTensorVariable.")
        x_xt, alpha_xt = as_xtensor(x), as_xtensor(alpha)
        if check_alpha:
            alpha_xt = as_xtensor(
                _check_alpha_tensor(alpha_xt.values), dims=alpha_xt.dims
            )
        if dim in alpha_xt.dims:
            from pymc_marketing.mmm.transformers import geometric_adstock

            return geometric_adstock(
                x_xt,
                alpha=alpha_xt,
                l_max=l_max,
                dim=dim,
                normalize=normalize,
                mode=mode,
                fused=False,
            )
        x_val, a_val, out_dims, ax = _align_xtensor_inputs(x_xt, alpha_xt, dim)
        out_val = FusedGeometricAdstockOp(
            l_max=l_max, normalize=normalize, mode=mode, time_axis=ax
        )(x_val, a_val)
        return as_xtensor(out_val, dims=out_dims)

    x_t, a_t = pt.as_tensor_variable(x), pt.as_tensor_variable(alpha)
    if check_alpha:
        a_t = _check_alpha_tensor(a_t)
    return FusedGeometricAdstockOp(
        l_max=l_max, normalize=normalize, mode=mode, time_axis=time_axis
    )(x_t, a_t)


__all__ = [
    "FusedGeometricAdstockGradAlphaOp",
    "FusedGeometricAdstockGradXOp",
    "FusedGeometricAdstockOp",
    "fused_geometric_adstock",
]
