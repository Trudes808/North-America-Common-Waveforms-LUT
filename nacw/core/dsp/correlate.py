"""Correlation of a batch against template banks, and sync-word search in soft and hard bit streams.

    c = xcorr_bank(x, templates)                 # (B, T, N - L + 1) normalised |correlation| (0..1)
    idx, val = top_peaks(c, k=4, min_separation=100)
    d = differential(x, lag=sps)                 # x[n + lag] conj(x[n]): removes a carrier offset
    s = soft_pattern_search(soft, pattern)       # (B, [P,] N - n + 1) cosine similarity, the legacy _sync_corr
    hit, err = hard_pattern_search(bits, pattern, max_err=2)

Everything is FFT correlation over the whole row (cupyx.scipy.fft on the GPU), processed in pieces of at most
`max_bytes` of spectrum buffer, so a bank of long templates against a large batch stays within memory.
"""
from __future__ import annotations

import numpy as np

from ..backend import xp_of
from ._util import fft_of, flat, unflat
from .filters import moving_sum
from .peaks import select_greedy
from .segments import compact


def _bank(t, xp):
    t = xp.asarray(t)
    return t[None, :] if t.ndim == 1 else t


def xcorr_bank(x, templates, normalize: bool = True, lengths=None, max_bytes: int = 1 << 29):
    """Sliding correlation of every row of `(..., N)` x with every template of `(T, L)` (or `(L,)`):
    `c[..., t, n] = |sum_k x[n + k] conj(tmpl[t, k])|` for n = 0 .. N - L, divided (normalize=True) by
    `||tmpl_t|| * sqrt(sum_k |x[n + k]|^2)` over the template's own length, so a perfect match is 1.
    Templates shorter than L are given zero-padded with their `lengths` (T,). Returns `(..., T, N - L + 1)`
    float32 (one template: the T axis is kept)."""
    xp = xp_of(x)
    F = fft_of(x)
    tm = _bank(templates, xp)
    T, L = tm.shape
    x2, bshape = flat(x)
    B, N = x2.shape
    if N < L:
        raise ValueError("rows shorter than the templates")
    W = N - L + 1
    cplx = bool(xp.iscomplexobj(x2) or xp.iscomplexobj(tm))
    nfft = int(F.next_fast_len(N))
    dt = xp.complex64 if cplx else xp.float32
    if cplx:
        Tf = xp.conj(F.fft(tm.astype(xp.complex64), n=nfft, axis=-1))
    else:
        Tf = xp.conj(F.rfft(tm.astype(xp.float32), n=nfft, axis=-1))
    out = xp.empty((B, T, W), dtype=xp.float32)
    per = nfft * 8 * 2
    tb = max(1, min(T, int(max_bytes // max(per, 1))))
    bb = max(1, int(max_bytes // max(per * tb, 1)))
    lens = [L] * T if lengths is None else [int(v) for v in np.asarray(lengths).reshape(-1)]
    groups = {}                                       # template length -> template indices (host, tiny)
    for i, ln in enumerate(lens):
        groups.setdefault(ln, []).append(i)
    if normalize:
        tn = xp.sqrt((xp.abs(tm.astype(xp.complex64 if cplx else xp.float32)) ** 2).sum(axis=-1)).astype(xp.float32)
    for b0 in range(0, B, bb):
        xs = x2[b0: b0 + bb].astype(dt)
        X = F.fft(xs, n=nfft, axis=-1) if cplx else F.rfft(xs, n=nfft, axis=-1)
        if normalize:
            pw = (xp.abs(xs) ** 2).astype(xp.float32)
            # sqrt of the window energy for every template length in use: (n_lengths, rows, W)
            win = {ln: xp.sqrt(xp.maximum(moving_sum(pw, ln)[:, :W], 0)).astype(xp.float32) for ln in groups}
        for t0 in range(0, T, tb):
            P = X[:, None, :] * Tf[None, t0: t0 + tb, :]
            r = F.ifft(P, axis=-1) if cplx else F.irfft(P, n=nfft, axis=-1)
            del P
            c = out[b0: b0 + bb, t0: t0 + tb]
            xp.abs(r[..., :W], out=c)
            del r
            if normalize:
                if len(groups) == 1:                  # one template length: one in-place pass
                    den = win[L if lengths is None else lens[0]][:, None, :] * tn[None, t0: t0 + tb, None]
                    c /= xp.where(den > 0, den, np.inf)
                    continue
                for ln, members in groups.items():
                    sel = [i - t0 for i in members if t0 <= i < t0 + tb]
                    if not sel:
                        continue
                    si = xp.asarray(sel)
                    den = win[ln][:, None, :] * tn[si + t0][None, :, None]
                    c[:, si] = c[:, si] / xp.where(den > 0, den, np.inf)
    return unflat(out, bshape)


def top_peaks(c, k: int, min_separation: int = 1, threshold=None):
    """The k largest values of every row of `(..., M)` c, strongest first, each at least `min_separation`
    samples from the ones before it (and >= threshold when given). Returns `(idx (..., k) int64 -1 padded,
    value (..., k) NaN padded)`."""
    xp = xp_of(c)
    c2, bshape = flat(c)
    valid = xp.isfinite(c2) if threshold is None else (c2 >= threshold)
    idx, cnt = select_greedy(c2, valid, int(k), sep=float(min_separation))
    val = xp.where(idx >= 0, xp.take_along_axis(c2, xp.maximum(idx, 0), axis=1), np.nan)
    return unflat(idx, bshape), unflat(val, bshape)


def differential(x, lag: int = 1):
    """`x[..., n + lag] * conj(x[..., n])`: a constant carrier offset becomes a constant phase, so correlating
    the differential signal with the differential template tolerates offsets up to fs / (2 lag)."""
    xp = xp_of(x)
    return x[..., lag:] * xp.conj(x[..., :-lag])


def _real_xcorr(s, pats, F, xp, dt):
    """Valid-mode real correlation of rows of s (B, N) with patterns (P, n): (B, P, N - n + 1)."""
    B, N = s.shape
    P, n = pats.shape
    nfft = int(F.next_fast_len(N))
    S = F.rfft(s.astype(dt), n=nfft, axis=-1)
    Pf = xp.conj(F.rfft(pats.astype(dt), n=nfft, axis=-1))
    r = F.irfft(S[:, None, :] * Pf[None, :, :], n=nfft, axis=-1)
    return r[..., : N - n + 1]


def soft_pattern_search(soft, pattern, eps: float = 1e-9):
    """Cosine similarity (1 = exact, scale invariant) of a pattern (`(n,)`, or a bank `(P, n)`) against every
    window of every row of `(..., N)` soft symbols: the legacy P25 / DMR `_sync_corr`,
    `corr(s, p) / (sqrt(sum_window s^2 * sum p^2) + eps)`. Returns `(..., N - n + 1)` (or `(..., P, N - n + 1)`
    for a bank). Computed in the input's precision (float64 for float64 input)."""
    xp = xp_of(soft)
    F = fft_of(soft)
    single = np.ndim(pattern) == 1
    pats = _bank(pattern, xp)
    s2, bshape = flat(soft)
    B, N = s2.shape
    P, n = pats.shape
    if N < n:
        return unflat(xp.zeros((B, 0) if single else (B, P, 0)), bshape)
    dt = xp.float64 if s2.dtype == xp.float64 else xp.float32
    c = _real_xcorr(s2, pats, F, xp, dt)
    e = moving_sum(s2.astype(dt) ** 2, n)                                       # (B, N - n + 1)
    pe = (pats.astype(dt) ** 2).sum(axis=-1)                                     # (P,)
    out = c / (xp.sqrt(xp.maximum(e, 0)[:, None, :] * pe[None, :, None]) + eps)
    out = out.astype(dt)
    return unflat(out[:, 0] if single else out, bshape)


def hard_pattern_search(bits, pattern, max_err: int = 0):
    """Positions where a bit pattern (`(m,)` or a bank `(P, m)`) occurs in every row of `(..., N)` 0/1 bits
    with at most `max_err` bit errors (the legacy `find_pattern`, batched). Returns `(hit, n_err)`, both
    `(..., N - m + 1)` (or `(..., P, N - m + 1)`): hit bool, n_err int16 Hamming distance. Exact: the +-1
    correlation is an integer, recovered by rounding the float32 FFT result."""
    xp = xp_of(bits)
    F = fft_of(bits)
    single = np.ndim(pattern) == 1
    pats = _bank(pattern, xp)
    b2, bshape = flat(bits)
    B, N = b2.shape
    P, m = pats.shape
    if N < m:
        z = xp.zeros((B, 0) if single else (B, P, 0))
        return unflat(z.astype(bool), bshape), unflat(z.astype(xp.int16), bshape)
    sx = b2.astype(xp.float32) * 2 - 1
    sp = pats.astype(xp.float32) * 2 - 1
    c = xp.rint(_real_xcorr(sx, sp, F, xp, xp.float32)).astype(xp.int32)
    n_err = ((m - c) // 2).astype(xp.int16)
    hit = n_err <= max_err
    if single:
        hit, n_err = hit[:, 0], n_err[:, 0]
    return unflat(hit, bshape), unflat(n_err, bshape)


def mask_positions(mask, k: int | None = None):
    """Column indices of the True entries of every row of `(..., M)` mask, padded with -1: `(pos (..., K),
    count (...))`. `k=None` sizes K from the data (one host sync)."""
    xp = xp_of(mask)
    m2, bshape = flat(mask)
    B, M = m2.shape
    cols = xp.broadcast_to(xp.arange(M, dtype=xp.int64)[None, :], (B, M))
    pos, cnt = compact(cols, m2, k, fill=-1)
    return unflat(pos, bshape), unflat(cnt, bshape)
