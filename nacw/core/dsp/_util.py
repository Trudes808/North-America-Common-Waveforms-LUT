"""Internal helpers shared by the DSP primitives (not part of the public API).

Batch convention: every primitive takes arrays of shape `(..., N)`; internally the leading axes are flattened to
one batch axis `(B, N)` with `flat()` and restored with `unflat()`. Per-row parameters are scalars or arrays of
the batch shape, turned into `(B,)` device arrays by `per_row()`.

FFT lengths that set a grid come from `fft_len(n)` on both backends (SciPy's rule), so the grid is the same on the host
and the device; linear convolutions take each backend's fastest length (`conv_len`), which changes only rounding.

FFTs go through `fft_of(x)`: `scipy.fft` on NumPy and `cupyx.scipy.fft` on CuPy. On this platform (CuPy 14.3,
CUDA 13) `cupy.fft.ifft` / `irfft` first offer the transform to nvmath-python, whose plan fails with
CUFFT_INTERNAL_ERROR on every call (about 5 ms and a warning each time) before CuPy falls back to its own plan;
`cupyx.scipy.fft` goes straight to cuFFT and returns identical values.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import HAVE_CUPY, on_gpu, xp_of

if HAVE_CUPY:
    import cupy as _cp
else:  # pragma: no cover
    _cp = None


def conv_len(n: int, F) -> int:
    """The padded FFT length of a LINEAR convolution or correlation (zero-padded past the support, so the result does
    not depend on the length except in rounding): each backend's own fastest length, `F.next_fast_len(n)` of the FFT
    module `F` (`fft_of`). On the host this is SciPy's rule, exactly `fft_len`; on the device cupyx's 7-smooth rule,
    which cuFFT runs 1.0x to 1.6x faster than the 11-smooth length (measured, phase 8S). Where a length sets a grid
    (a periodogram's bins) use `fft_len`, the same on both backends."""
    return int(F.next_fast_len(int(n)))


_DEVICE_CONST: "OrderedDict" = None


def device_const(key, make_host, max_entries: int = 32):
    """A constant table on the current CuPy device, made once per key from `make_host()` (a NumPy array) and kept
    (least recently used first out, at most `max_entries`): host-built index tables, windows and filters are uploaded
    once instead of on every call. The caller must not modify the returned array."""
    global _DEVICE_CONST
    from collections import OrderedDict
    import cupy as cp
    if _DEVICE_CONST is None:
        _DEVICE_CONST = OrderedDict()
    k = (key, cp.cuda.runtime.getDevice())
    a = _DEVICE_CONST.get(k)
    if a is None:
        a = cp.asarray(make_host())
        _DEVICE_CONST[k] = a
        while len(_DEVICE_CONST) > max_entries:
            _DEVICE_CONST.popitem(last=False)
    else:
        _DEVICE_CONST.move_to_end(k)
    return a


def fft_of(a):
    """scipy.fft or cupyx.scipy.fft, matching `a`."""
    if on_gpu(a):
        import cupyx.scipy.fft as f
        return f
    import scipy.fft as f
    return f


@lru_cache(maxsize=4096)
def fft_len(n: int, real: bool = False) -> int:
    """The FFT length for `n` samples, the same on both backends: SciPy's `next_fast_len(n, real)` (11-smooth for
    complex transforms, 5-smooth with `real=True`). `cupyx.scipy.fft.next_fast_len` picks 7-smooth lengths and so a
    different length for many n (3 990 000 -> 3 991 680 on SciPy, 4 000 000 on CuPy); where the length sets a
    frequency grid (a periodogram's bins) that moved device measurements against the host. The host keeps exactly the
    length it always had; cuFFT on 11-smooth lengths was measured at 1.0x to 1.6x the time of the 7-smooth length
    (CuPy 14.3, CUDA 13, GB10; phase 8S)."""
    import scipy.fft as sf
    return int(sf.next_fast_len(int(n), real=bool(real)))


def flat(x):
    """`(..., N)` -> `((B, N) view or copy, batch_shape)`."""
    if x.ndim == 0:
        return x.reshape(1, 1), ()
    shape = x.shape[:-1]
    return x.reshape((int(np.prod(shape, dtype=np.int64)), x.shape[-1])), shape


def unflat(y, batch_shape):
    """`(B, ...)` -> `(*batch_shape, ...)`."""
    return y.reshape(tuple(batch_shape) + tuple(y.shape[1:]))


def per_row(v, B: int, xp, dtype=np.float64):
    """A scalar or an array of the batch shape as a `(B,)` array of `dtype` in `xp` (no copy when possible)."""
    if np.isscalar(v) or (hasattr(v, "ndim") and v.ndim == 0):
        return xp.full((B,), v, dtype=dtype)
    a = xp.asarray(v, dtype=dtype).reshape(-1)
    if a.size == 1:
        return xp.full((B,), a.reshape(()), dtype=dtype) if xp is np else xp.broadcast_to(a, (B,)).copy()
    if a.size != B:
        raise ValueError(f"per-row parameter has {a.size} values for a batch of {B}")
    return a


def is_scalar(v) -> bool:
    return np.isscalar(v) or (hasattr(v, "ndim") and v.ndim == 0) or (hasattr(v, "size") and v.size == 1)


def scalar(v) -> float:
    """A host float from a scalar-like value (a device scalar costs one sync)."""
    return float(v.reshape(()) if hasattr(v, "reshape") else v)


def db(x, xp=None):
    xp = xp or xp_of(x)
    return 10.0 * xp.log10(xp.maximum(x, 1e-30))


def next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(int(n), 1))))


def as_index(a, xp):
    return a.astype(xp.int64, copy=False)


@lru_cache(maxsize=64)
def _window_host(name, n: int) -> np.ndarray:
    import scipy.signal as sps
    return sps.get_window(name, n, fftbins=True)


def window(name, n: int, xp, dtype=np.float32):
    """A scipy.signal.get_window window (periodic, as Welch uses) in namespace `xp`."""
    key = name if isinstance(name, (str, tuple)) else None
    if key is None:                                  # an explicit array
        return xp.asarray(name, dtype=dtype)
    w = _window_host(key, int(n)).astype(dtype)
    return w if xp is np else xp.asarray(w)


def gather_rows(x, idx):
    """`x[b, idx[b, j]]` for a `(B, N)` array and `(B, K)` indices (clipped into range)."""
    xp = xp_of(x)
    return xp.take_along_axis(x, xp.clip(idx, 0, x.shape[-1] - 1), axis=-1)


def float_order_key(v, xp):
    """uint32 keys whose unsigned order is the order of the float32 values (for packed sort keys)."""
    b = v.astype(xp.float32).view(xp.uint32)
    neg = (b >> 31).astype(bool)
    return xp.where(neg, ~b, b | xp.uint32(0x80000000))


def key_to_float(k, xp):
    k = k.astype(xp.uint32)
    pos = (k >> 31).astype(bool)
    return xp.where(pos, k & xp.uint32(0x7FFFFFFF), ~k).view(xp.float32)
