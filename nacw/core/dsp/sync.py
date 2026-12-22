"""Carrier and symbol synchronisation helpers for the decoders, batched.

    off = carrier_offset_psd_centroid(y, fs, on=mask)       # legacy carrier_offset, per row
    y0, off = center(y, fs, on=mask)                         # legacy center: remove it when >= 1e-3 fs
    ph, metric = symbol_timing_energy(f, sps)                # best sampling phase per row
    bits, n = slice_bits(f, sps, phase, start, n_bits)       # legacy slice_bits with per-row phase / start
    soft = slice_all_phases(f, sps)                          # (B, sps, n_sym) mid-bit means for every phase
    soft = normalize_outer(soft)                             # legacy _lmr_symbols_all_phases scaling (outer = 3)

`on` masks replace the legacy segment lists: the samples where `on` is True are concatenated per row (as
`np.concatenate([y[a:b] for a, b in segs])` did). `segments_mask` turns the padded `(start, end, count)` of
`bursts.find_segments` into such a mask.
"""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from ._util import flat, per_row, unflat
from .resample import mix
from .segments import compact, runs_to_mask
from .spectral import psd_welch


def segments_mask(start, end, count, n: int):
    """`(..., N)` mask of the padded segments `[start, end)` (first `count` of every row)."""
    xp = xp_of(start)
    s2, bshape = flat(start)
    e2, _ = flat(end)
    B, K = s2.shape
    c = count.reshape(-1)
    ok = xp.arange(K)[None, :] < c[:, None]
    if xp is not np:                          # unused slots as empty runs: no boolean indexing, no read-back
        rows = xp.broadcast_to(xp.arange(B, dtype=xp.int64)[:, None], (B, K)).reshape(-1)
        s_ = xp.where(ok, s2, 0).astype(xp.int64).reshape(-1)
        e_ = xp.where(ok, e2, 0).astype(xp.int64).reshape(-1)
        return unflat(runs_to_mask(rows, s_, e_, (B, n), xp), bshape)
    rows = xp.broadcast_to(xp.arange(B, dtype=xp.int64)[:, None], (B, K))[ok]
    return unflat(runs_to_mask(rows, s2[ok].astype(xp.int64), e2[ok].astype(xp.int64), (B, n), xp), bshape)


def carrier_offset_psd_centroid(y, fs: float, on=None, max_frac: float = 0.45):
    """Centroid of the spectral excess over the median (the legacy `decode_waveforms.carrier_offset`) of every
    row of `(..., N)` y, over the samples where `on` is True (all samples by default): Welch with
    nperseg = min(1024, 2^floor(log2(n / 4))), constant detrend, |f| <= max_frac fs, excess below 20 % of its
    maximum zeroed. 0 for rows with fewer than 256 samples or no excess. Rows with different useful lengths are
    grouped by segment length (one batched Welch per distinct length; the row lengths are copied to the host
    once to choose the FFT sizes)."""
    xp = xp_of(y)
    y2, bshape = flat(y)
    B, N = y2.shape
    if on is None:
        z, n = y2, xp.full(B, N, dtype=xp.int64)
    else:
        z, n = compact(y2, on.reshape(B, N))
    nh = to_host(n)                                   # segment lengths decide FFT sizes: one small host copy
    out = xp.zeros(B, dtype=xp.float64)
    nseg = np.where(nh >= 256, np.minimum(1024, 1 << np.floor(np.log2(np.maximum(nh, 4) / 4)).astype(np.int64)), 0)
    for ns in np.unique(nseg[nseg > 0]):
        rows = np.flatnonzero(nseg == ns)
        ri = xp.asarray(rows)
        f, P = psd_welch(z[ri], fs, nperseg=int(ns), detrend="constant", n_valid=n[ri], onesided=False)
        keep = xp.abs(f) <= max_frac * fs
        f, P = f[keep].astype(xp.float64), P[:, keep].astype(xp.float64)
        ex = P - xp.median(P, axis=1, keepdims=True)
        ex = xp.where(ex < 0.2 * ex.max(axis=1, keepdims=True), 0.0, ex)
        tot = ex.sum(axis=1)
        out[ri] = xp.where(tot > 0, (ex * f[None, :]).sum(axis=1) / xp.where(tot > 0, tot, 1.0), 0.0)
    return unflat(out, bshape)


def center(y, fs: float, on=None, max_frac: float = 0.45):
    """The legacy `decode_waveforms.center` per row: estimate the carrier offset and mix it to 0 Hz when it is at
    least 1e-3 fs (rows below that are returned unchanged). Returns `(y_centred complex64, offset (...))`."""
    xp = xp_of(y)
    off = carrier_offset_psd_centroid(y, fs, on, max_frac)
    shift = xp.where(xp.abs(off) < 1e-3 * fs, 0.0, -off)
    return mix(y, shift, fs), off


def symbol_timing_energy(x, sps: int, metric: str = "power"):
    """Sampling phase (0 .. sps - 1) that maximises the eye opening of every row of `(..., N)` x: the mean of
    |x|^2 ("power") or |x| ("abs") at that phase over all whole symbols. Returns `(phase (...), metric (..., sps))`."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    sps = int(sps)
    n_sym = N // sps
    if n_sym == 0:
        return unflat(xp.zeros(B, dtype=xp.int64), bshape), unflat(xp.zeros((B, sps)), bshape)
    v = x2[:, : n_sym * sps].reshape(B, n_sym, sps)
    a = xp.abs(v).astype(xp.float64)
    m = (a * a if metric == "power" else a).mean(axis=1)
    return unflat(xp.argmax(m, axis=1), bshape), unflat(m, bshape)


def _mid_means(f2, sps: int, idx0, n_sym: int, xp):
    """Mean over the middle half [sps // 4, sps - sps // 4) of n_sym symbol periods starting at idx0 (B,)."""
    B, N = f2.shape
    k = xp.arange(n_sym, dtype=xp.int64)[None, :, None] * sps
    j = xp.arange(sps // 4, sps - sps // 4, dtype=xp.int64)[None, None, :]
    pos = idx0[:, None, None] + k + j
    ok = pos < N
    v = xp.take_along_axis(f2, xp.clip(pos, 0, N - 1).reshape(B, -1), axis=1).reshape(pos.shape)
    return xp.where(ok, v, 0).mean(axis=2)


def _mid_means_at(f2, sps: int, p: int, n_sym: int, xp):
    """_mid_means with one start `p` for every row: when every period lies inside the rows, the middle halves are a
    strided view of f2, copied to the layout _mid_means gathers into (B, n_sym, sps - 2 (sps // 4)) and averaged over
    the same axis, so the means are the same numbers without the index arrays and the gather; else _mid_means."""
    B, N = f2.shape
    a, b = sps // 4, sps - sps // 4
    if n_sym <= 0 or p < 0 or p + (n_sym - 1) * sps + b > N:
        return _mid_means(f2, sps, xp.full(B, int(p), dtype=xp.int64), n_sym, xp)
    v = f2[:, p: p + n_sym * sps].reshape(B, n_sym, sps)[:, :, a:b]
    return xp.ascontiguousarray(v).mean(axis=2)


def slice_bits(f, sps: int, phase=0, start=0, n_bits: int | None = None, invert=False, soft: bool = False):
    """The legacy `slice_bits` on every row of `(..., N)` f: the mean over the middle half of each bit period
    starting at `start + phase` (both per row), bit = mean > 0. Returns `(bits (..., n_bits) uint8, count (...))`
    where count = min(n_bits, (N - start - phase) // sps) per row and bits past it are 0; `soft=True` returns the
    means instead of bits. `n_bits=None` takes the longest row."""
    xp = xp_of(f)
    f2, bshape = flat(f)
    B, N = f2.shape
    sps = int(sps)
    idx0 = per_row(start, B, xp, xp.int64) + per_row(phase, B, xp, xp.int64)
    avail = xp.maximum((N - idx0) // sps, 0)
    if n_bits is None:
        n_bits = int(avail.max()) if B else 0
    n = xp.minimum(avail, n_bits)
    m = _mid_means(f2, sps, idx0, int(n_bits), xp)
    valid = xp.arange(int(n_bits))[None, :] < n[:, None]
    if soft:
        return unflat(xp.where(valid, m, 0).astype(xp.float32 if f2.dtype == xp.float32 else m.dtype), bshape), unflat(n, bshape)
    bits = (m > 0).astype(xp.uint8)
    inv = per_row(invert, B, xp, bool)
    bits = xp.where(inv[:, None], 1 - bits, bits)
    return unflat(xp.where(valid, bits, 0).astype(xp.uint8), bshape), unflat(n, bshape)


def slice_all_phases(f, sps: int, step: int = 1, n_sym: int | None = None):
    """Mid-bit means of every row of `(..., N)` f for the phases 0, step, 2 step, ... < sps: `(..., P, n_sym)`
    with n_sym = (N - sps) // sps by default (the legacy _lmr_symbols_all_phases count, complete for every
    phase)."""
    xp = xp_of(f)
    f2, bshape = flat(f)
    B, N = f2.shape
    phases = np.arange(0, sps, max(1, int(step)))
    if n_sym is None:
        n_sym = max((N - sps) // sps, 0)
    out = xp.stack([_mid_means_at(f2, sps, int(p), int(n_sym), xp) for p in phases], axis=1)
    return unflat(out.astype(f2.dtype if f2.dtype in (xp.float32, xp.float64) else xp.float32), bshape)


def normalize_outer(s, q: float = 92.0, level: float = 3.0):
    """Scale soft symbols so the q-th percentile of |s| along the last axis sits at `level` (the legacy 4FSK
    normalisation, outer symbols at +-3). Rows whose percentile is 0 are returned as NaN (the legacy code drops
    that phase)."""
    xp = xp_of(s)
    outer = xp.percentile(xp.abs(s), q, axis=-1, keepdims=True)
    return xp.where(outer > 0, s * (level / xp.where(outer > 0, outer, 1)), np.nan)
