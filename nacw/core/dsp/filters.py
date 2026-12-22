"""FIR design and batched filtering on NumPy or CuPy.

    h = lowpass_taps(97, 20e3, fs=48e3, xp=xp_of(x))     # scipy.signal.firwin, float32, on x's backend
    y = fir_filter(x, h)                                  # == np.convolve(row, h, "same") for every row
    p_s = smooth_box(p, w)                                # == ndimage.uniform_filter1d(row, w, mode="nearest")

Taps are designed on the host (they are tiny), once per parameter set, and kept on the device.
`fir_filter` uses overlap-add FFT convolution (`scipy.signal.oaconvolve` / `cupyx.scipy.signal.oaconvolve`
over the last axis of the whole batch), which measured as fast or faster than one whole-row FFT on both
backends for 65..257 taps and 16k..256k samples (GPU 20-35 % faster, CPU up to 1.8x); the two agree to 6e-7
relative and both equal np.convolve to float32 round-off relative to the largest output sample. Taps longer
than the row use the whole-row FFT (np.convolve's "same" length differs from SciPy's there). `smooth_box` is a
running mean from a float64 cumulative sum, so long float32 rows do not lose precision to cancellation.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import signal_of, xp_of
from ._util import conv_len, fft_of, flat, unflat


# ------------------------------------------------------------------------------------------------ design
@lru_cache(maxsize=256)
def _lowpass_host(n_taps: int, cutoff, fs: float, window, dtype: str) -> np.ndarray:
    import scipy.signal as sps
    h = sps.firwin(int(n_taps), cutoff, fs=fs, window=window).astype(np.dtype(dtype))
    h.setflags(write=False)
    return h


_LOWPASS_DEV: dict = {}


def lowpass_taps(n_taps: int, cutoff: float, fs: float, window="hamming", xp=np, dtype=np.float32):
    """`scipy.signal.firwin(n_taps, cutoff, fs=fs, window=window)` (unit DC gain) in namespace `xp`. Designed once per
    parameter set (cached on the host, and on the device per device: no design and no upload per call)."""
    key = (int(n_taps), float(cutoff) if np.isscalar(cutoff) else tuple(np.asarray(cutoff, dtype=float).ravel()),
           float(fs), window if isinstance(window, (str, tuple)) else tuple(np.asarray(window).ravel()),
           np.dtype(dtype).str)
    h = _lowpass_host(*key)
    if xp is np:
        return h.copy()
    import cupy as cp
    dkey = key + (cp.cuda.runtime.getDevice(),)
    d = _LOWPASS_DEV.get(dkey)
    if d is None:
        d = _LOWPASS_DEV[dkey] = cp.asarray(h)
    return d


def rrc_taps(beta: float, sps: int, span: int = 10, xp=np, dtype=np.float32):
    """Root-raised-cosine pulse, `2 * span * sps + 1` taps, unit energy (the synth package's `rrc`)."""
    n = np.arange(-span * sps, span * sps + 1, dtype=np.float64)
    t = n / sps
    h = np.empty_like(t)
    zero = np.abs(t) < 1e-12
    sing = (beta > 0) & (np.abs(np.abs(t) - 1 / (4 * beta if beta > 0 else 1)) < 1e-9) & ~zero
    reg = ~zero & ~sing
    tr = t[reg]
    h[reg] = (np.sin(np.pi * tr * (1 - beta)) + 4 * beta * tr * np.cos(np.pi * tr * (1 + beta))) / \
        (np.pi * tr * (1 - (4 * beta * tr) ** 2))
    h[zero] = 1 - beta + 4 * beta / np.pi
    if beta > 0:
        h[sing] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    h = (h / np.sqrt(np.sum(h * h))).astype(dtype)
    return h if xp is np else xp.asarray(h)


def gaussian_taps(bt: float, sps: int, span: int = 4, xp=np, dtype=np.float32):
    """Gaussian frequency pulse of GFSK / GMSK (bandwidth-time product `bt`), `2 * span * sps + 1` taps,
    normalised to unit sum (the synth package's `gaussian_pulse`)."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    g = np.sqrt(np.pi) / alpha * np.exp(-(np.pi * t / alpha) ** 2)
    g = (g / g.sum()).astype(dtype)
    return g if xp is np else xp.asarray(g)


# ------------------------------------------------------------------------------------------------ filtering
def fir_filter(x, h, mode: str = "same", max_bytes: int = 1 << 30, method: str = "auto"):
    """Convolve every row of `(..., N)` x with taps `h` (`(L,)`, or `(..., L)` broadcastable to x's batch):
    `np.convolve(row, h, mode)` for mode "same" / "full" / "valid", float32 / complex64 out. `method="auto"`
    uses overlap-add (`oaconvolve`) when the taps are not longer than the row, else one whole-row FFT
    (`method="fft"` forces it). The batch is processed in pieces of at most `max_bytes` of transform buffer."""
    xp = xp_of(x)
    h = xp.asarray(h)
    cplx = xp.iscomplexobj(x) or xp.iscomplexobj(h)
    x2, bshape = flat(x)
    B, N = x2.shape
    L = h.shape[-1]
    if N == 0 or L == 0:
        raise ValueError("empty input or taps")
    if mode not in ("same", "full", "valid"):
        raise ValueError(mode)
    h2 = h.reshape(-1, L)
    if h2.shape[0] not in (1, B):
        h2 = xp.broadcast_to(h, tuple(bshape) + (L,)).reshape(B, L)
    odt = xp.complex64 if cplx else xp.float32
    if method == "auto" and L <= N:
        sig = signal_of(x2)
        xs = x2.astype(odt, copy=False)
        hs = h2.astype(odt if cplx and xp.iscomplexobj(h2) else xp.float32, copy=False)
        n_out = {"same": N, "full": N + L - 1, "valid": N - L + 1}[mode]
        out = xp.empty((B, n_out), dtype=odt)
        step = max(1, int(max_bytes // max(16 * (N + L), 1)))
        for i in range(0, B, step):
            hh = hs if hs.shape[0] == 1 else hs[i: i + step]
            out[i: i + step] = sig.oaconvolve(xs[i: i + step], hh, mode=mode, axes=-1)
        return unflat(out, bshape)
    F = fft_of(x2)
    nfull = N + L - 1
    nfft = conv_len(nfull, F)
    if mode == "same":
        a, n_out = (L - 1) // 2, N
        if L > N:                                    # np.convolve returns max(N, L) samples
            a, n_out = (N - 1) // 2, L
    elif mode == "full":
        a, n_out = 0, nfull
    else:
        a, n_out = min(N, L) - 1, max(N, L) - min(N, L) + 1
    out = xp.empty((B, n_out), dtype=odt)
    per_row_bytes = nfft * 8 * (2 if cplx else 1)
    step = max(1, int(max_bytes // max(per_row_bytes, 1)))
    if cplx:
        H = F.fft(h2.astype(xp.complex64), n=nfft, axis=-1)
    else:
        H = F.rfft(h2.astype(xp.float32), n=nfft, axis=-1)
    for i in range(0, B, step):
        xs = x2[i: i + step]
        Hs = H if H.shape[0] == 1 else H[i: i + step]
        if cplx:
            y = F.ifft(F.fft(xs.astype(xp.complex64), n=nfft, axis=-1) * Hs, axis=-1)
        else:
            y = F.irfft(F.rfft(xs.astype(xp.float32), n=nfft, axis=-1) * Hs, n=nfft, axis=-1)
        out[i: i + step] = y[:, a: a + n_out]
    return unflat(out, bshape)


def smooth_box(x, w: int, mode: str = "nearest", total: bool = False, max_bytes: int = 1 << 28):
    """Running mean of every row over a window of `w` samples centred like `scipy.ndimage.uniform_filter1d`
    (and `np.convolve(row, ones(w) / w, "same")`): output i averages `x[i - w // 2 : i - w // 2 + w]`.
    Edges: `mode="nearest"` repeats the edge sample (ndimage), `"constant"` pads with zeros (np.convolve).
    Computed from a float64 cumulative sum (rows in pieces of at most `max_bytes` of float64 work space);
    `total=True` returns the window sum instead of the mean."""
    xp = xp_of(x)
    w = int(w)
    if w <= 1:
        return x.copy()
    x2, bshape = flat(x)
    B, N = x2.shape
    step = max(1, int(max_bytes // max(16 * (N + w + 1), 1)))
    if B > step:
        out = xp.empty_like(x2)
        for i in range(0, B, step):
            out[i: i + step] = smooth_box(x2[i: i + step], w, mode, total, max_bytes)
        return unflat(out, bshape)
    lp, rp = w // 2, (w - 1) // 2
    if mode == "nearest":
        left = xp.broadcast_to(x2[:, :1], (B, lp))
        right = xp.broadcast_to(x2[:, -1:], (B, rp))
    elif mode == "constant":
        left = xp.zeros((B, lp), dtype=x2.dtype)
        right = xp.zeros((B, rp), dtype=x2.dtype)
    else:
        raise ValueError(mode)
    xpad = xp.concatenate([left, x2, right], axis=1)
    acc = xp.complex128 if xp.iscomplexobj(x2) else xp.float64
    c = xp.cumsum(xpad, axis=1, dtype=acc)
    c = xp.concatenate([xp.zeros((B, 1), dtype=acc), c], axis=1)
    s = c[:, w: w + N] - c[:, :N]
    if not total:
        s = s / w
    return unflat(s.astype(x2.dtype), bshape)


def moving_sum(x, w, n_valid=None):
    """`sum(x[..., n : n + w])` for every start n (the 'valid' moving sum, length N - w + 1), float64
    accumulation. `w` may be a per-row array, in which case every row has length N - min(w) + 1 and positions
    past a row's own N - w are zero."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    acc = xp.complex128 if xp.iscomplexobj(x2) else xp.float64
    c = xp.concatenate([xp.zeros((B, 1), dtype=acc), xp.cumsum(x2, axis=1, dtype=acc)], axis=1)
    if np.isscalar(w) or getattr(w, "ndim", 1) == 0:
        w = int(w)
        return unflat(c[:, w:] - c[:, : N - w + 1], bshape)
    wr = xp.asarray(w, dtype=xp.int64).reshape(-1)
    wmin = int(wr.min())
    n_out = N - wmin + 1
    j = xp.arange(n_out, dtype=xp.int64)[None, :]
    hi = j + wr[:, None]
    ok = hi <= N
    s = xp.take_along_axis(c, xp.minimum(hi, N), axis=1) - c[:, :n_out]
    s = xp.where(ok, s, 0)
    return unflat(s, bshape)

