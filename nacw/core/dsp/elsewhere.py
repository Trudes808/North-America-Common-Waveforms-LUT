"""A bound on something repeated (a guard interval, a training field), held against what the same signal gives at distances where nothing of the format repeats.

The figures of such searches, |sum of J correlations|^2 over their spread, have the chance exp(-e) if the J correlations are independent. Those of noise are. Those of a signal that comes back
are not: a keyed train, a frame sent without gaps, noise repeated with a period hold far fewer independent values than samples, a chance sum of the first period is there again in every other one,
and the figure of a search over them is a number of periods too large. How much too large is a property of the signal and of the grid the sums are taken on, not of the distance asked about. So it is
measured: the same sums on the same grid at `lags`, other distances near the format's own, every start of the grid. An exponential has the mean 1 and, over N places, a largest value near ln N.

    divisor(figures, log_n)    what the figure asked about has to be divided by: the mean over those places (at least 1), times what the largest of them, so divided, exceeds ln N by (at least 1)
    own=(sums, spread, away, n)      the same at the format's own distance, at the starts `away` from the one found: a signal may repeat there and nowhere near it (a frame period that divides it), and then
                               does so all over the grid, while of the format's own signal nothing repeats there but what is the same at every start (whitening a spectrum of carriers leaves an
                               echo at their distance), which is taken off. The mean of |sum|^2 over its spread, less one standard deviation of a mean of n, counts if it is larger

It costs a signal of the format next to nothing: beside its own distance and place it is noise to itself (measured: docs/dev/reports/2026-12-28_bounds_on_dependent_samples.md).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import xp_of


@lru_cache(maxsize=32)
def lags(count: int = 64, least: int = 40, most: int = 2600, avoid: tuple = ()) -> tuple:
    """`count` offsets from a format's own distance, samples, on both sides, of no pattern (the golden section), none within 3 samples of a multiple of one of `avoid`."""
    out: list = []
    k = 0
    while len(out) < count:
        k += 1
        d = least + int((most - least) * (k * 0.6180339887498949 % 1.0))
        if all(abs(d - g * round(d / g)) > 3 for g in avoid) and d not in map(abs, out):
            out.append(d if len(out) % 2 else -d)
        if k > 100 * count:
            raise ValueError("no room for so many")
    return tuple(out)


def away_from(starts, found, width: float, period: float):
    """(K, starts) True where a start lies further than `width` from the one found, (K,), on a grid that is itself again after `period`."""
    xp = xp_of(starts)
    d = xp.abs(starts[None, :] - found[:, None]) % period
    return xp.minimum(d, period - d) > width


def own_figure(sums, spread, away, n: float):
    """((K, starts) |sum - its mean over the starts `away`|^2 / spread, 0 at the others; (K,) its mean there less one standard deviation of a mean of n)."""
    xp = xp_of(sums)
    count = xp.maximum(away.sum(axis=1, keepdims=True), 1)
    f = xp.abs(sums - (sums * away).sum(axis=1, keepdims=True) / count) ** 2 / xp.maximum(spread, 1e-30) * away
    return f, f.sum(axis=1) / count[:, 0] - 1.0 / math.sqrt(max(n, 1.0))


def divisor(figures: list, log_n: float, own: tuple | None = None):
    """`figures`: arrays (K, starts) of a figure that is exponential with mean 1 for independent samples, one per lag; log_n: ln of the places in all of them; `own`: module docstring.
    (K,) host values >= 1."""
    from ..backend import to_host
    xp = xp_of(figures[0])
    mean = xp.maximum(xp.stack([f.mean(axis=1) for f in figures]).mean(axis=0), 1.0)
    top = xp.stack([f.max(axis=1) for f in figures]).max(axis=0)
    if own is not None:
        f, there = own_figure(*own)
        mean = xp.maximum(mean, there)
        top = xp.maximum(top, f.max(axis=1))
    return to_host(mean * xp.maximum(top / mean / log_n, 1.0))


def self_likeness(x, lo: int, hi: int):
    """(B,) host: the largest normalised autocorrelation of real rows (B, n) at lags of lo to hi samples: near 1 for whatever comes back, however long its period, if hi - lo holds one of its multiples."""
    from ..backend import to_host
    from ._util import fft_of
    xp = xp_of(x)
    B, n = x.shape
    nf = 1 << int(math.ceil(math.log2(2 * n)))
    F = fft_of(x)
    X = F.rfft(x.astype(xp.float32), nf, axis=1)
    r = F.irfft(X.real ** 2 + X.imag ** 2, nf, axis=1)[:, lo:hi]
    c = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(x.astype(xp.float64) ** 2, axis=1)], axis=1)
    L = xp.arange(lo, hi)
    e = xp.sqrt(xp.maximum(c[:, n - L] * (c[:, -1:] - c[:, L]), 1e-30))
    return to_host((r / e).max(axis=1)).astype(np.float64)
