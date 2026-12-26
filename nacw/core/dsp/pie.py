"""Pulse-interval encoded commands of an RFID reader (EPC Gen2): the notches of a carrier's envelope over rows of samples, and the symbols between them.

    lows = notches(X, nv, fs)        # per row, host: (first quiet sample, first loud sample after it) in microseconds; one pass over all rows on NumPy or CuPy, one transfer
    frames(lows[r])                  # per row: the commands (host: a few hundred intervals)

A notch is where the envelope, averaged over SMOOTH_S, lies under half of its largest value (averaged over HOLD_S) within REF_S around: PR-ASK's reversals and ASK's gaps look the same to it.
"""
from __future__ import annotations

import numpy as np

from ..backend import on_gpu, to_host
from . import fsk_rows as fr
from .fsk import lowpass
from .resample import resample_to

FS = 4e6
CUT_HZ = 450e3
SMOOTH_S, HOLD_S, REF_S = 1.25e-6, 2.5e-6, 60e-6
SHORT_US = 1.2                                  # a notch or a stretch of carrier shorter than this is noise (the standard's shortest notch is 2 us)
DELIMITER_US, TARI_US, RTCAL, TRCAL = (11.2, 13.8), (5.8, 26.0), (2.42, 3.08), (1.05, 3.05)
MAX_BITS = 600


def running_max(a, size: int, xp):
    """The largest value within size // 2 of every sample of the rows (size odd; zeros outside), by doubling: 10 passes for a window of 481 instead of 481 comparisons a sample."""
    h = size // 2
    m, k = xp.pad(a, ((0, 0), (h, h))), 1
    while 2 * k <= size:
        m, k = xp.maximum(m[:, :-k], m[:, k:]), 2 * k                   # m[i]: the largest of k samples from i on
    return xp.maximum(m[:, : m.shape[1] - (size - k)], m[:, size - k:]) if size > k else m


def notches(X, nv, fs: float) -> tuple[list[np.ndarray], np.ndarray]:
    """([(K, 2) microseconds] per row, carrier offset of each row in cycles a sample of FS)."""
    nv = np.asarray(nv, dtype=np.int64)
    if on_gpu(X[0]):
        import cupy as xp
        from cupyx.scipy import ndimage as nd
        y, n, fs1 = fr.resample_rows(X, nv, fs, FS)
        y = fr.lowpass_rows(y, n, fs1, CUT_HZ)
    else:
        xp, nd = np, __import__("scipy.ndimage", fromlist=["ndimage"])
        rows = [lowpass(resample_to(np.asarray(x)[: int(k)], fs, FS, method="poly")[0], FS, CUT_HZ) for x, k in zip(X, nv)]
        n, fs1 = np.array([len(r) for r in rows]), FS
        y = np.zeros((len(rows), int(n.max())), dtype=np.complex64)
        for i, r in enumerate(rows):
            y[i, : len(r)] = r
    a = xp.abs(y)
    ref = running_max(nd.uniform_filter1d(a, int(round(HOLD_S * fs1)), axis=1, mode="constant"), int(2 * REF_S * fs1) + 1, xp)
    a = nd.uniform_filter1d(a, int(round(SMOOTH_S * fs1)), axis=1, mode="constant")
    low = (a < 0.5 * ref) & (xp.arange(y.shape[1])[None, :] < xp.asarray(n)[:, None])
    d = xp.diff(xp.pad(low.astype(xp.int8), ((0, 0), (1, 1))), axis=1)
    r0, s = xp.nonzero(d == 1)                                  # row by row, so the n-th start and the n-th end belong together
    _, e = xp.nonzero(d == -1)
    f = xp.angle((y[:, 1:] * xp.conj(y[:, :-1])).sum(axis=1)) / (2 * np.pi)
    r0, s, e, f = (to_host(v) for v in (r0, s, e, f))
    at = np.searchsorted(r0, np.arange(len(n) + 1))
    return [_tidy(np.stack([s[i:j], e[i:j]], axis=1) * (1e6 / fs1)) for i, j in zip(at[:-1], at[1:])], f


def _tidy(lows: np.ndarray) -> np.ndarray:
    """Notches a moment of carrier apart are one; then the short ones go."""
    if len(lows) < 2:
        return lows
    new = np.concatenate([[True], lows[1:, 0] - lows[:-1, 1] >= SHORT_US])
    first = np.flatnonzero(new)
    last = np.concatenate([first[1:] - 1, [len(lows) - 1]])
    out = np.stack([lows[first, 0], lows[last, 1]], axis=1)
    return out[out[:, 1] - out[:, 0] >= SHORT_US]


def frames(lows: np.ndarray, end_us: float) -> list[dict]:
    """The commands among one row's notches: a delimiter, Tari, RTcal, TRcal or none, then symbols of either length, each notch where a symbol ends, and the carrier on afterwards."""
    out: list[dict] = []
    if len(lows) < 4:
        return out
    w = lows[:, 1] - lows[:, 0]
    up = lows[:, 1]                                             # a symbol runs from one end of a notch to the next
    skip = -1
    gap = np.diff(up)
    t, c, d = gap[:-2], gap[1:-1], gap[2:]                      # what follows notch i: Tari, RTcal, then TRcal or the first symbol (noise holds thousands of notches a second)
    tol = np.maximum(0.08 * t, 0.8)
    fits = ((w[:-3] >= DELIMITER_US[0]) & (w[:-3] <= DELIMITER_US[1]) & (t >= TARI_US[0]) & (t <= TARI_US[1]) & (c >= RTCAL[0] * t) & (c <= RTCAL[1] * t)
            & ((d > c + tol) & (d >= TRCAL[0] * c) & (d <= TRCAL[1] * c) | (np.abs(d - t) <= tol) | (np.abs(d - (c - t)) <= tol)))
    for i in np.flatnonzero(fits):
        if i <= skip:
            continue
        tari, rtcal = gap[i], gap[i + 1]
        tol = max(0.08 * tari, 0.8)
        third = up[i + 3] - up[i + 2]
        full = third > rtcal + tol and TRCAL[0] <= third / rtcal <= TRCAL[1]
        k = i + 3 if full else i + 2
        d = np.diff(up[k: k + MAX_BITS + 1])
        ok = (np.abs(d - tari) <= tol) | (np.abs(d - (rtcal - tari)) <= tol)
        nb = len(ok) if ok.all() else int(np.argmin(ok))
        last = k + nb
        quiet = (lows[last + 1, 0] if last + 1 < len(lows) else end_us) - up[last]
        pw = w[i + 1: last + 1]
        if nb < 4 or quiet < 1.05 * (rtcal - tari) or pw.max() > 0.62 * tari + 1.0 or np.ptp(pw) > max(0.25 * tari, 1.5):
            continue
        out.append({"t0": float(lows[i, 0]), "t1": float(up[last]), "tari": float(tari), "rtcal": float(rtcal), "trcal": float(third) if full else None,
                    "bits": (d[:nb] > 0.5 * rtcal).astype(np.uint8)})
        skip = last
    return out
