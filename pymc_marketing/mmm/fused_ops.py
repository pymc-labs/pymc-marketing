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

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytensor.xtensor as ptx
from pytensor.graph.basic import Apply, Variable
from pytensor.graph.op import Op
from pytensor.graph.replace import _vectorize_node
from pytensor.link.numba.dispatch import basic as numba_basic
from pytensor.link.numba.dispatch.basic import (
    default_hash_key_from_props,
    register_funcify_and_cache_key,
)
from pytensor.scalar.basic import upcast
from pytensor.tensor.type import tensor
from pytensor.tensor.variable import TensorVariable
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.type import XTensorVariable

_VALID_MODES = ("After", "Before", "Overlap")
_SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def compute_mode_offset(l_max: int, mode: str) -> int:
    """Return the lag-window index offset for a convolution mode.

    Parameters
    ----------
    l_max : int
        Maximum lag length (number of convolution taps).
    mode : str
        Convolution mode name: ``"After"``, ``"Before"``, or ``"Overlap"``.

    Returns
    -------
    int
        Offset ``delta`` such that output index ``t`` reads input index
        ``t + delta - k`` at lag ``k``.
    """
    offsets = {
        "After": 0,
        "Before": l_max - 1,
        "Overlap": (l_max - 1) - (l_max // 2),
    }
    return offsets[mode]


def promote_float_dtype(*dtypes: str) -> str:
    """Promote input dtypes to a floating-point dtype.

    Parameters
    ----------
    *dtypes : str
        One or more NumPy/PyTensor dtype names.

    Returns
    -------
    str
        Upcast floating-point dtype name, defaulting to
        ``pytensor.config.floatX`` when all inputs are non-floating.
    """
    dt = upcast(*dtypes)
    return str(pytensor.config.floatX) if np.dtype(dt).kind != "f" else str(dt)


@numba_basic.numba_njit(fastmath=False, final_function=True)
def compute_geometric_weights(  # pragma: no cover
    alpha_b: np.ndarray,
    l_max: int,
    normalize: bool,
) -> np.ndarray:
    """Compute geometric decay weights for each flattened batch element.

    Parameters
    ----------
    alpha_b : np.ndarray
        1-D array of retention rates with shape ``(B,)`` and dtype ``float64``.
    l_max : int
        Maximum lag length.
    normalize : bool
        If ``True``, divide each batch column by its sum across lags.

    Returns
    -------
    np.ndarray
        Weight matrix with shape ``(l_max, B)`` and dtype ``float64``.
    """
    b_tot = alpha_b.shape[0]
    weights = np.empty((l_max, b_tot), dtype=np.float64)
    for b in range(b_tot):
        weights[0, b] = 1.0
    for k in range(1, l_max):
        for b in range(b_tot):
            weights[k, b] = weights[k - 1, b] * alpha_b[b]
    if normalize:
        for b in range(b_tot):
            total = 0.0
            for k in range(l_max):
                total += weights[k, b]
            inv_total = 1.0 / total
            for k in range(l_max):
                weights[k, b] *= inv_total
    return weights


@numba_basic.numba_njit(fastmath=False, final_function=True)
def geometric_adstock_forward_kernel(  # pragma: no cover
    x_tb: np.ndarray,
    alpha_b: np.ndarray,
    l_max: int,
    normalize: bool,
    offset: int,
) -> np.ndarray:
    """Evaluate geometric adstock over a 2-D ``(time, batch)`` array.

    Parameters
    ----------
    x_tb : np.ndarray
        Contiguous 2-D input array of shape ``(T, B)``.
    alpha_b : np.ndarray
        1-D retention-rate array of shape ``(B,)`` and dtype ``float64``.
    l_max : int
        Maximum lag length.
    normalize : bool
        Whether weights are normalized across lags.
    offset : int
        Index offset returned by :func:`compute_mode_offset`.

    Returns
    -------
    np.ndarray
        Adstocked output array of shape ``(T, B)`` and dtype ``float64``.
    """
    t_len, b_tot = x_tb.shape
    out_tb = np.zeros((t_len, b_tot), dtype=np.float64)
    if t_len == 0 or b_tot == 0:
        return out_tb

    weights = compute_geometric_weights(alpha_b, l_max, normalize)
    for k in range(l_max):
        t0 = k - offset if k - offset > 0 else 0
        t1 = t_len + k - offset if k - offset < 0 else t_len
        delta = offset - k
        for t in range(t0, t1):
            src_idx = t + delta
            for b in range(b_tot):
                out_tb[t, b] += weights[k, b] * float(x_tb[src_idx, b])
    return out_tb


@numba_basic.numba_njit(fastmath=False, final_function=True)
def geometric_adstock_grad_alpha_kernel(  # pragma: no cover
    x_tb: np.ndarray,
    alpha_b: np.ndarray,
    y_tb: np.ndarray,
    dy_tb: np.ndarray,
    l_max: int,
    normalize: bool,
    offset: int,
) -> np.ndarray:
    """Evaluate the reverse-mode VJP with respect to ``alpha``.

    Parameters
    ----------
    x_tb : np.ndarray
        Contiguous 2-D forward input of shape ``(T, B)``.
    alpha_b : np.ndarray
        1-D retention-rate array of shape ``(B,)`` and dtype ``float64``.
    y_tb : np.ndarray
        Contiguous 2-D forward output of shape ``(T, B)``.
    dy_tb : np.ndarray
        Contiguous 2-D upstream gradient of shape ``(T, B)``.
    l_max : int
        Maximum lag length.
    normalize : bool
        Whether weights are normalized across lags.
    offset : int
        Index offset returned by :func:`compute_mode_offset`.

    Returns
    -------
    np.ndarray
        1-D gradient with respect to ``alpha_b`` of shape ``(B,)`` and dtype
        ``float64``.
    """
    t_len, b_tot = x_tb.shape
    d_alpha = np.zeros(b_tot, dtype=np.float64)
    if t_len == 0 or b_tot == 0:
        return d_alpha

    w = np.ones(b_tot, dtype=np.float64)
    sw = np.ones(b_tot, dtype=np.float64)
    dsw = np.zeros(b_tot, dtype=np.float64)
    lag_dot = np.empty(b_tot, dtype=np.float64)

    for k in range(1, l_max):
        fk = float(k)
        for b in range(b_tot):
            lag_dot[b] = 0.0
        t0 = k - offset if k - offset > 0 else 0
        t1 = t_len + k - offset if k - offset < 0 else t_len
        delta = offset - k
        for t in range(t0, t1):
            src_idx = t + delta
            for b in range(b_tot):
                lag_dot[b] += float(dy_tb[t, b]) * float(x_tb[src_idx, b])
        for b in range(b_tot):
            dvk = fk * w[b]
            d_alpha[b] += dvk * lag_dot[b]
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


def build_numba_cache_key(op: _BaseFusedAdstockOp, node: Apply) -> str:
    """Build a Numba compilation cache key tied to op properties and source.

    Parameters
    ----------
    op : _BaseFusedAdstockOp
        Op instance being compiled.
    node : Apply
        PyTensor Apply node providing input and output static types.

    Returns
    -------
    str
        SHA-256 hex digest suitable for PyTensor's Numba cache.
    """
    return default_hash_key_from_props(
        op,
        x_ndim=node.inputs[0].type.ndim,
        x_dtype=str(node.inputs[0].type.dtype),
        alpha_dtype=str(node.inputs[1].type.dtype),
        out_dtype=str(node.outputs[0].type.dtype),
        src=_SOURCE_HASH,
    )


class _BaseFusedAdstockOp(Op):
    """Base PyTensor Op shared by forward and ``alpha``-gradient adstock Ops.

    Parameters
    ----------
    l_max : int
        Maximum lag length (must be positive).
    normalize : bool, optional
        Whether to normalize the geometric weights across lags, by default False.
    mode : str or ConvMode, optional
        Convolution boundary mode (``"After"``, ``"Before"``, or ``"Overlap"``),
        by default ``"After"``.
    """

    __props__ = ("l_max", "normalize", "mode")

    def __init__(
        self,
        l_max: int,
        normalize: bool = False,
        mode: Any = "After",
    ) -> None:
        if isinstance(l_max, bool) or not isinstance(l_max, int | np.integer):
            raise TypeError(f"l_max must be an integer, got {l_max!r}")
        if l_max <= 0:
            raise ValueError(f"l_max must be greater than 0, got {l_max}")
        mode_str = str(getattr(mode, "value", mode))
        if mode_str not in _VALID_MODES:
            raise ValueError(
                f"Wrong Mode: {mode!r}, expected one of {', '.join(_VALID_MODES)}"
            )
        self.l_max = int(l_max)
        self.normalize = bool(normalize)
        self.mode = mode_str


class FusedGeometricAdstockGradAlphaOp(_BaseFusedAdstockOp):
    """Analytic reverse-mode VJP with respect to ``alpha``.

    Expects time on axis 0 of ``x``, ``y``, and ``dy`` with shape ``(T, *batch)``
    and ``alpha`` already broadcast to ``(*batch)``.
    """

    def make_node(self, x: Any, alpha: Any, y: Any, dy: Any) -> Apply:  # type: ignore[override]
        """Create Apply node for ``dalpha``."""
        inputs = [pt.as_tensor_variable(v) for v in (x, alpha, y, dy)]
        return Apply(self, inputs, [inputs[1].type()])

    def infer_shape(self, node: Apply, input_shapes: list[tuple[Any, ...]]) -> list:
        """Infer output shape matching ``alpha``."""
        return [input_shapes[1]]

    def perform(
        self, node: Apply, inputs: Sequence[Any], outputs: Sequence[list[Any]]
    ) -> None:
        """Evaluate ``dalpha`` using the compiled Numba kernel."""
        x, alpha, y, dy = inputs
        t_len, b_tot = x.shape[0], alpha.size
        x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
        y_tb = np.ascontiguousarray(y).reshape((t_len, b_tot))
        dy_tb = np.ascontiguousarray(dy).reshape((t_len, b_tot))
        a_b = np.ascontiguousarray(alpha, dtype=np.float64).reshape((b_tot,))
        offset = compute_mode_offset(self.l_max, self.mode)
        da_b = geometric_adstock_grad_alpha_kernel(
            x_tb, a_b, y_tb, dy_tb, self.l_max, self.normalize, offset
        )
        outputs[0][0] = da_b.astype(alpha.dtype, copy=False).reshape(alpha.shape)


class FusedGeometricAdstockOp(_BaseFusedAdstockOp):
    """Fused Geometric Adstock PyTensor Op with analytic VJP and Numba lowering.

    Expects ``x`` with time on axis 0 and shape ``(T, *batch)``, and ``alpha``
    already broadcast to ``(*batch)``. Broadcasting and axis alignment are
    handled symbolically by :func:`align_xtensor_inputs`.
    """

    def make_node(self, x: Any, alpha: Any) -> Apply:  # type: ignore[override]
        """Create Apply node for fused geometric adstock."""
        x_var = pt.as_tensor_variable(x)
        if x_var.ndim < 1:
            raise ValueError(f"Input x must have ndim >= 1, got {x_var.ndim}")
        alpha_var = pt.as_tensor_variable(alpha)
        expected_alpha_ndim = x_var.ndim - 1
        if alpha_var.ndim != expected_alpha_ndim:
            raise ValueError(
                f"Parameter alpha has ndim={alpha_var.ndim}, "
                f"expected {expected_alpha_ndim} to match x batch dims"
            )
        out_batch: list[int | None] = []
        for sx, sa in zip(x_var.type.shape[1:], alpha_var.type.shape, strict=True):
            if sx is not None and sa is not None and sx != sa:
                raise ValueError(
                    f"Incompatible batch shapes in fused adstock op: {sx} vs {sa}"
                )
            out_batch.append(sx if sx is not None else sa)
        dtype = promote_float_dtype(x_var.dtype, alpha_var.dtype)
        x_var, alpha_var = x_var.astype(dtype), alpha_var.astype(dtype)
        out_shape = (x_var.type.shape[0], *out_batch)
        return Apply(self, [x_var, alpha_var], [tensor(dtype=dtype, shape=out_shape)])

    def infer_shape(self, node: Apply, input_shapes: list[tuple[Any, ...]]) -> list:
        """Infer symbolic output shape matching ``x``."""
        return [input_shapes[0]]

    def perform(
        self, node: Apply, inputs: Sequence[Any], outputs: Sequence[list[Any]]
    ) -> None:
        """Evaluate fused geometric adstock using the compiled Numba kernel."""
        x, alpha = inputs
        if x.shape[1:] != alpha.shape:
            raise ValueError(
                f"Incompatible batch shapes in fused adstock op: "
                f"{x.shape[1:]} vs {alpha.shape}"
            )
        t_len, b_tot = x.shape[0], alpha.size
        x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
        a_b = np.ascontiguousarray(alpha, dtype=np.float64).reshape((b_tot,))
        offset = compute_mode_offset(self.l_max, self.mode)
        y_tb = geometric_adstock_forward_kernel(
            x_tb, a_b, self.l_max, self.normalize, offset
        )
        outputs[0][0] = y_tb.astype(x.dtype, copy=False).reshape(x.shape)

    def pullback(
        self,
        inputs: Sequence[Variable],
        outputs: Sequence[Variable],
        output_grads: Sequence[Variable],
    ) -> list[Variable]:
        """Compute reverse-mode VJP with respect to ``(x, alpha)``.

        The gradient with respect to ``x`` is the forward operator applied to
        time-reversed ``dy`` and reversed back, avoiding a separate Op and
        preserving higher-order derivatives with respect to ``x``.
        """
        x, alpha = inputs
        (y,), (dy,) = outputs, output_grads
        dy_rev = cast(TensorVariable, dy)[::-1]
        dx_rev = cast(TensorVariable, self(dy_rev, alpha))
        dx = dx_rev[::-1]
        dalpha = cast(
            Variable,
            FusedGeometricAdstockGradAlphaOp(
                l_max=self.l_max,
                normalize=self.normalize,
                mode=self.mode,
            )(x, alpha, y, dy),
        )
        return [dx, dalpha]


@_vectorize_node.register(FusedGeometricAdstockOp)
def _vectorize_fused_adstock(
    op: FusedGeometricAdstockOp,
    node: Apply,
    x: TensorVariable,
    alpha: TensorVariable,
) -> list[TensorVariable]:
    """Vectorize :class:`FusedGeometricAdstockOp` by folding new batch dims after time."""
    k = x.ndim - node.inputs[0].type.ndim
    ka = alpha.ndim - node.inputs[1].type.ndim
    n = max(k, ka)
    if n == 0:
        return [cast(TensorVariable, op(x, alpha))]
    x = pt.shape_padleft(x, n - k)
    alpha = pt.shape_padleft(alpha, n - ka)
    x, alpha_b = pt.broadcast_arrays(x, pt.shape_padaxis(alpha, n))
    alpha = alpha_b[(slice(None),) * n + (0,)]
    perm = (n, *range(n), *range(n + 1, x.ndim))
    inv_perm = tuple(int(i) for i in np.argsort(perm))
    out = cast(TensorVariable, op(x.transpose(perm), alpha))
    return [out.transpose(inv_perm)]


@register_funcify_and_cache_key(FusedGeometricAdstockOp)
def _numba_funcify_fwd(op: FusedGeometricAdstockOp, node: Apply, **kwargs):
    """Lower :class:`FusedGeometricAdstockOp` to a Numba nopython function."""
    dt = np.dtype(node.outputs[0].type.dtype)
    l_max = op.l_max
    norm = op.normalize
    offset = compute_mode_offset(l_max, op.mode)
    key = build_numba_cache_key(op, node)

    if dt == np.float64:

        @numba_basic.numba_njit(fastmath=False)
        def impl_f64(x, alpha):  # pragma: no cover
            if x.shape[1:] != alpha.shape:
                raise ValueError("Incompatible batch shapes in fused adstock op")
            t_len = x.shape[0]
            b_tot = alpha.size
            x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
            a_b = np.ascontiguousarray(alpha).reshape((b_tot,))
            y_tb = geometric_adstock_forward_kernel(x_tb, a_b, l_max, norm, offset)
            return y_tb.reshape(x.shape)

        return impl_f64, key

    @numba_basic.numba_njit(fastmath=False)
    def impl_cast(x, alpha):  # pragma: no cover
        if x.shape[1:] != alpha.shape:
            raise ValueError("Incompatible batch shapes in fused adstock op")
        t_len = x.shape[0]
        b_tot = alpha.size
        x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
        a_b = np.ascontiguousarray(alpha).reshape((b_tot,)).astype(np.float64)
        y_tb = geometric_adstock_forward_kernel(x_tb, a_b, l_max, norm, offset)
        return y_tb.reshape(x.shape).astype(dt)

    return impl_cast, key


@register_funcify_and_cache_key(FusedGeometricAdstockGradAlphaOp)
def _numba_funcify_grad_alpha(
    op: FusedGeometricAdstockGradAlphaOp, node: Apply, **kwargs
):
    """Lower :class:`FusedGeometricAdstockGradAlphaOp` to a Numba nopython function."""
    dt = np.dtype(node.outputs[0].type.dtype)
    l_max = op.l_max
    norm = op.normalize
    offset = compute_mode_offset(l_max, op.mode)
    key = build_numba_cache_key(op, node)

    if dt == np.float64:

        @numba_basic.numba_njit(fastmath=False)
        def impl_f64(x, alpha, y, dy):  # pragma: no cover
            t_len = x.shape[0]
            b_tot = alpha.size
            x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
            y_tb = np.ascontiguousarray(y).reshape((t_len, b_tot))
            dy_tb = np.ascontiguousarray(dy).reshape((t_len, b_tot))
            a_b = np.ascontiguousarray(alpha).reshape((b_tot,))
            da_b = geometric_adstock_grad_alpha_kernel(
                x_tb, a_b, y_tb, dy_tb, l_max, norm, offset
            )
            return da_b.reshape(alpha.shape)

        return impl_f64, key

    @numba_basic.numba_njit(fastmath=False)
    def impl_cast(x, alpha, y, dy):  # pragma: no cover
        t_len = x.shape[0]
        b_tot = alpha.size
        x_tb = np.ascontiguousarray(x).reshape((t_len, b_tot))
        y_tb = np.ascontiguousarray(y).reshape((t_len, b_tot))
        dy_tb = np.ascontiguousarray(dy).reshape((t_len, b_tot))
        a_b = np.ascontiguousarray(alpha).reshape((b_tot,)).astype(np.float64)
        da_b = geometric_adstock_grad_alpha_kernel(
            x_tb, a_b, y_tb, dy_tb, l_max, norm, offset
        )
        return da_b.astype(dt).reshape(alpha.shape)

    return impl_cast, key


def align_xtensor_inputs(
    x: XTensorVariable,
    alpha: XTensorVariable,
    dim: str,
) -> tuple[TensorVariable, TensorVariable, tuple[str, ...]]:
    """Broadcast and align XTensor inputs so ``dim`` is axis 0.

    Parameters
    ----------
    x : XTensorVariable
        Input media tensor containing ``dim``.
    alpha : XTensorVariable
        Retention-rate tensor without ``dim``.
    dim : str
        Name of the time dimension along which adstock is applied.

    Returns
    -------
    x_val : TensorVariable
        Underlying tensor for ``x`` transposed and broadcast to
        ``(dim, *batch_dims)``.
    alpha_val : TensorVariable
        Underlying tensor for ``alpha`` transposed and broadcast to
        ``(*batch_dims)``.
    out_dims : tuple of str
        Dimension names ``(dim, *batch_dims)`` of the returned output.

    Raises
    ------
    ValueError
        If ``dim`` is not present in ``x.dims``.
    """
    if dim not in x.dims:
        raise ValueError(f"dim={dim!r} not found in x.dims={x.dims}")
    x_bcast, alpha_bcast = ptx.broadcast(x, alpha, exclude=(dim,))
    batch_dims = tuple(d for d in x_bcast.dims if d != dim)
    out_dims = (dim, *batch_dims)
    x_aligned = x_bcast.transpose(*out_dims)
    alpha_aligned = alpha_bcast.transpose(*batch_dims) if batch_dims else alpha_bcast
    return x_aligned.values, alpha_aligned.values, out_dims


def fused_geometric_adstock(
    x: XTensorVariable,
    alpha: XTensorVariable,
    l_max: int = 12,
    *,
    dim: str,
    normalize: bool = False,
    mode: Any = "After",
) -> XTensorVariable:
    """Apply fused geometric adstock to aligned ``XTensorVariable`` inputs.

    Parameters
    ----------
    x : XTensorVariable
        Input media tensor containing ``dim``.
    alpha : XTensorVariable
        Checked retention-rate tensor with values in ``[0, 1]`` and without
        ``dim``.
    l_max : int, optional
        Maximum lag length, by default 12.
    dim : str
        Name of the time dimension along which to apply adstock.
    normalize : bool, optional
        Whether to normalize the geometric weights, by default False.
    mode : str or ConvMode, optional
        Convolution boundary mode (``"After"``, ``"Before"``, or ``"Overlap"``),
        by default ``"After"``.

    Returns
    -------
    XTensorVariable
        Adstocked tensor with dimensions ``(dim, *batch_dims)``.
    """
    x_val, alpha_val, out_dims = align_xtensor_inputs(x, alpha, dim)
    out_val = FusedGeometricAdstockOp(
        l_max=l_max,
        normalize=normalize,
        mode=mode,
    )(x_val, alpha_val)
    return as_xtensor(out_val, dims=out_dims)


__all__ = [
    "FusedGeometricAdstockGradAlphaOp",
    "FusedGeometricAdstockOp",
    "align_xtensor_inputs",
    "build_numba_cache_key",
    "compute_geometric_weights",
    "compute_mode_offset",
    "fused_geometric_adstock",
    "geometric_adstock_forward_kernel",
    "geometric_adstock_grad_alpha_kernel",
    "promote_float_dtype",
]
