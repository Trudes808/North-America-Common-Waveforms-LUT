"""The two-sided Welch PSD of the LTE carrier search (lte_downlink.lte_candidates), for many rows on the device.

`welch_twosided_rows(X, fs, nperseg)` computes, for every row of X (R, n) (complex64, one length), what
`core.dsp.spectral.scipy_welch_twosided` (= `scipy.signal.welch(x, fs, nperseg=nperseg, return_onesided=False)`)
computes for that row on the host: the same segments (ShortTimeFFT's padding, k_offset and hop, noverlap nperseg // 2),
the same per-segment mean removal, the same scaled periodic Hann window, complex128 FFTs, |S|^2 averaged over the
segments, the result rounded to float32 as SciPy rounds it (cast to the input's complex type). Only the order of the
float64 sums differs (rounding below 1e-15 relative, hidden by the final float32 rounding in all but rare cases).
Rows are processed in chunks of segments (bounded memory), every row's arithmetic its own.

Phase 8F2: the host Welch of 2^21 samples per box was 150 ms of the 160 ms per emission the LTE verifier spent on the
device engine (the carrier front ends and searches are ~4 ms a carrier).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import xp_of


@lru_cache(maxsize=16)
def _sft(nperseg: int, fs: float):
    """(hop, m, m_mid, f (host), window conj (host float64)) of scipy's ShortTimeFFT for welch's defaults."""
    from scipy.signal import ShortTimeFFT, get_window
    noverlap = nperseg // 2
    sft = ShortTimeFFT(get_window("hann_periodic", nperseg), nperseg - noverlap, fs, fft_mode="twosided", mfft=nperseg,
                       scale_to="psd", phase_shift=None)
    f = np.asarray(sft.f)
    w = np.ascontiguousarray(sft.win.conj())
    f.setflags(write=False)
    w.setflags(write=False)
    return int(sft.hop), int(sft.m_num), int(sft.m_num_mid), f, w


def welch_twosided_rows(X, fs: float, nperseg: int, seg_chunk: int = 4096):
    """(f (host, nperseg), P (R, nperseg) float32 on X's backend): scipy_welch_twosided of every row of X (R, n)."""
    xp = xp_of(X)
    R, n = X.shape
    nperseg = int(nperseg)
    hop, m, m_mid, f, w = _sft(nperseg, float(fs))
    noverlap = nperseg // 2
    p1, k_offset = (n - noverlap) // hop, nperseg // 2
    n1 = p1 * hop
    k0 = -m_mid + k_offset
    k1 = k0 + n1 + m
    i0, i1 = max(k0, 0), min(k1, n)
    left = -min(k0, 0)
    x1 = xp.zeros((R, left + (i1 - i0) + max(k1 - n, 0)), dtype=xp.complex64)
    x1[:, left: left + (i1 - i0)] = X[:, i0:i1].astype(xp.complex64, copy=False)
    nseg = len(range(0, n1, hop))
    wc = xp.asarray(w) if xp is not np else w
    acc = xp.zeros((R, m), dtype=xp.float64)
    j = xp.arange(m, dtype=xp.int64)
    for s0 in range(0, nseg, seg_chunk):
        s1 = min(nseg, s0 + seg_chunk)
        idx = (xp.arange(s0, s1, dtype=xp.int64) * hop)[:, None] + j[None, :]
        seg = x1[:, idx]                                                   # (R, segments, m) complex64
        seg = seg - xp.mean(seg, axis=-1, keepdims=True)
        S = xp.fft.fft(seg * wc, m, axis=-1)                               # complex128, as scipy.fft on the host
        acc += (S.real ** 2 + S.imag ** 2).sum(axis=1)
    P = acc / nseg if nseg > 1 else acc
    return f, P.astype(xp.float32)


__all__ = ["welch_twosided_rows"]
