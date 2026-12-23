"""Power spectra of many short pieces of one recording and sums over ranges of their bins, batched (phase 12G).

    P = piece_spectra(iq, starts, lengths, nfft, segments, xp)   # (J, nfft) float64: one averaged spectrum per piece
    s = range_sum(P, row, a, b)                                  # P[row, a:b].sum() per entry
    q = block_means(P, row, lo, count, c)                        # means of runs of c bins from bin lo, count of them
    tot, i, line, x, y = excess(P, row, a, b, floor)             # the power above a floor in P[row, a:b] and where it lies

`iq` is a core.capture.CaptureIQ; `xp` is numpy or cupy. NumPy is the reference: every piece is transformed on its own. On CuPy all
pieces of a call are transformed together. A row's result depends on its own samples only, whatever else is in the batch: cuFFT gives
the same rows for every batch size (tests/dsp/test_box_spectra.py), segments are added in one order, and every sum over a range is one serial
loop in one GPU thread (no reduction tree whose shape would follow the batch, no atomic additions).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import on_gpu, xp_of
from ._util import device_const, fft_of
from .spectral import _power64

SUM_BLOCK = 256
WINDOW_ENERGY = 0.375             # of np.hanning(m), per sample of m - 1 (exact: the sum of its squares is 3 (m - 1) / 8)


# ------------------------------------------------------------------------------------------------ kernels
@lru_cache(maxsize=1)
def _kernels():
    import cupy as cp
    hann = cp.ElementwiseKernel(
        "raw int64 m, raw float32 whole, int64 width", "float32 w",
        """
        long long j = i % width, M = m[i / width];
        w = M == width ? whole[j] : j < M ? 0.5f + 0.5f * cospif((float)((double)(1 - M + 2 * j) / (double)(M - 1))) : 0.0f;
        """, "nacw_hann_rows")
    rsum = cp.ElementwiseKernel(
        "raw float64 P, int64 row, int64 a, int64 b, int64 width", "float64 s",
        """
        double t = 0;
        for (long long k = row * width + a; k < row * width + b; ++k) t += P[k];
        s = t;
        """, "nacw_range_sum")
    bsum = cp.ElementwiseKernel(
        "raw float64 P, raw float64 T, int64 row, int64 a, int64 b, int64 width, int64 block", "float64 s",
        """
        const long long o = row * width, q = row * (width / block);
        long long u = (a + block - 1) / block, v = b / block, k;
        double t = 0;
        if (u < v) {
            for (k = a; k < u * block; ++k) t += P[o + k];
            for (k = u; k < v; ++k) t += T[q + k];
            for (k = v * block; k < b; ++k) t += P[o + k];
        } else for (k = a; k < b; ++k) t += P[o + k];
        s = t;
        """, "nacw_block_range_sum")
    exc = cp.ElementwiseKernel(
        "raw float64 P, int64 row, int64 a, int64 b, float64 floor_, int64 width", "float64 tot, int64 at, float64 line, int64 x, int64 y",
        """
        long long o = row * width + a, n = b - a, k;
        double t = 0, top = -1, c = 0;
        at = 0;
        for (k = 0; k < n; ++k) { double e = P[o + k] - floor_; e = e > 0 ? e : 0; t += e; if (e > top) { top = e; at = k; } }
        tot = t;
        line = 0;
        for (k = at > 0 ? at - 1 : 0; k < at + 2 && k < n; ++k) { double e = P[o + k] - floor_; line += e > 0 ? e : 0; }
        x = n; y = n;
        for (k = 0; k < n && t > 0; ++k) {
            double e = P[o + k] - floor_;
            c += e > 0 ? e : 0;
            if (x == n && c / t >= 0.05) x = k;
            if (c / t >= 0.95) { y = k; break; }
        }
        """, "nacw_excess")
    return hann, rsum, exc, bsum


# ------------------------------------------------------------------------------------------------ spectra
@lru_cache(maxsize=256)
def _hanning(m: int) -> np.ndarray:
    return np.hanning(m).astype(np.float32)


def _windowed(x, m, xp):
    """The rows of x (B, nfft; zero past m[b]) times np.hanning(m[b])."""
    if xp is np:
        for r, k in enumerate(m):
            x[r, :k] *= _hanning(int(k))
        return x
    N = x.shape[1]
    whole = device_const(("nacw_hanning", N), lambda: _hanning(N))                 # the long pieces' window, the same one in every batch
    x *= whole if min(m) == N else _kernels()[0](xp.asarray(np.asarray(m, dtype=np.int64)), whole, np.int64(N), size=x.size).reshape(x.shape)
    return x


def transform(x, xp):
    """FFT of every row; NumPy transforms each row alone (its FFT over several rows is not bit for bit that of each row)."""
    F = fft_of(x)
    if xp is np:
        return np.stack([F.fft(r) for r in x])
    return F.fft(x, axis=-1)


def power(X):
    """|X|^2 in float64."""
    return _power64(X, xp_of(X))


def places(start: int, n: int, nfft: int, segments: int) -> tuple[list[int], int]:
    """(first samples, length) of the at most `segments` transforms spread over a piece [start, start + n)."""
    k = 1 if n <= nfft else min(segments, max(1, n // nfft))
    m = min(n, nfft)
    return [int(s) for s in np.linspace(start, start + n - m, k).astype(int)], m


def piece_spectra(iq, starts, lengths, nfft: int, segments: int, xp):
    """Power per bin (fft-shifted, per unit of window energy) of every piece [start, start + length), averaged over up to `segments`
    Hann-windowed transforms of nfft samples (a shorter piece: one transform, zero-padded)."""
    todo = [places(int(s), int(n), nfft, segments) for s, n in zip(starts, lengths)]
    acc = xp.zeros((len(todo), nfft), dtype=xp.float64)
    for k in range(max((len(p) for p, _ in todo), default=0)):
        rows = [r for r, (p, _) in enumerate(todo) if len(p) > k]
        m = [todo[r][1] for r in rows]
        p = power(transform(_windowed(iq.read_rows([todo[r][0][k] for r in rows], m, nfft, xp), m, xp), xp))
        if len(rows) == len(todo):
            acc += p
        else:
            acc[xp.asarray(rows)] += p
        del p
    acc /= xp.asarray([len(p) * WINDOW_ENERGY * (m - 1) for p, m in todo], dtype=xp.float64)[:, None]
    return xp.fft.fftshift(acc, axes=-1)


# ------------------------------------------------------------------------------------------------ sums over bins
def range_sum(P, row, a, b):
    """P[row, a:b].sum() of every (row, a, b) (host arrays or lists): (n,) float64 on P's backend; 0 for an empty range. On the device the sums of
    all runs of SUM_BLOCK bins are made first, so that a range of a whole spectrum is a loop of a thousand additions, not of 262,144."""
    row, a, b = (np.asarray(v, dtype=np.int64) for v in (row, a, b))
    if not on_gpu(P):
        return np.array([P[r, i:j].sum() if j > i else 0.0 for r, i, j in zip(row, a, b)], dtype=np.float64)
    xp = xp_of(P)
    N = P.shape[1]
    if N % SUM_BLOCK:
        return _kernels()[1](P, xp.asarray(row), xp.asarray(a), xp.asarray(b), np.int64(N))
    at = xp.arange(P.size // SUM_BLOCK, dtype=xp.int64) * SUM_BLOCK
    T = _kernels()[1](P, np.int64(0), at, at + SUM_BLOCK, np.int64(N))
    return _kernels()[3](P, T, xp.asarray(row), xp.asarray(a), xp.asarray(b), np.int64(N), np.int64(SUM_BLOCK))


def block_means(P, row, lo, count, c: int):
    """(R, max(count)) means of the runs of c bins of P[row[r]] that begin at bin lo[r]; +inf past count[r]."""
    xp = xp_of(P)
    row, lo, count = (np.asarray(v, dtype=np.int64) for v in (row, lo, count))
    K = int(count.max(initial=0))
    if not on_gpu(P):
        out = np.full((len(lo), K), np.inf)
        for r, (q, i, n) in enumerate(zip(row, lo, count)):
            out[r, :n] = P[q, i: i + n * c].reshape(-1, c).mean(axis=1)
        return out
    k = xp.arange(K, dtype=xp.int64)[None, :]
    a = xp.asarray(lo)[:, None] + k * c
    r = xp.asarray(row)[:, None]
    here = k < xp.asarray(count)[:, None]
    s = _kernels()[1](P, r, a, xp.where(here, a + c, a), np.int64(P.shape[1]))
    return xp.where(here, s / c, xp.inf)


def low_percentile(q, count, pct: float):
    """np.percentile(q[r, :count[r]], pct) of every row (rows padded with +inf): (J,) float64; 0 for an empty row."""
    xp = xp_of(q)
    count = np.asarray(count, dtype=np.int64)
    if not on_gpu(q):
        return np.array([np.percentile(v[:n], pct) if n else 0.0 for v, n in zip(q, count)])
    if q.shape[1] == 0:
        return xp.zeros(len(count))
    v = xp.sort(q, axis=-1)
    at = (pct / 100.0) * np.maximum(count - 1, 0)
    i = np.floor(at).astype(np.int64)
    j = np.minimum(i + 1, np.maximum(count - 1, 0))
    r = xp.arange(len(count))
    lo, hi = v[r, xp.asarray(i)], v[r, xp.asarray(j)]
    return xp.where(xp.asarray(count > 0), lo + (hi - lo) * xp.asarray(at - i), 0.0)


def excess(P, row, a, b, floor):
    """Of e = max(P[row, a:b] - floor, 0), per entry: its sum, the place of its largest bin (from a), the sum of the three bins about that
    place, and the first places where its running sum reaches 5 % and 95 % of the whole (floor: (n,) on P's backend)."""
    row, a, b = (np.asarray(v, dtype=np.int64) for v in (row, a, b))
    if on_gpu(P):
        xp = xp_of(P)
        return _kernels()[2](P, xp.asarray(row), xp.asarray(a), xp.asarray(b), floor, np.int64(P.shape[1]))
    out = []
    for r, i, j, f in zip(row, a, b, floor):
        e = np.maximum(P[r, i:j] - f, 0.0)
        tot = float(e.sum())
        at = int(e.argmax()) if len(e) else 0
        cs = np.cumsum(e) / tot if tot > 0 else e
        out.append((tot, at, float(e[max(0, at - 1): at + 2].sum()), int(np.searchsorted(cs, 0.05)), int(np.searchsorted(cs, 0.95))))
    return tuple(np.array(v) for v in zip(*out)) if out else tuple(np.zeros(0) for _ in range(5))


def padded_nfft(n: int, smallest: int, largest: int) -> int:
    """The transform length of a piece of n samples: the next power of two, within [smallest, largest]."""
    return int(min(largest, max(smallest, 1 << math.ceil(math.log2(max(n, 2))))))
