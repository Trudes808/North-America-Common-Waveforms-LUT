"""OFDM cyclic-prefix structure of a batch: the legacy `measure_descriptors.ofdm_cp`, batched.

    r = cp_autocorr(y, fs, bw)          # bw scalar or per row
    r.tu_s, r.scs_hz, r.ts_s, r.cp_s    # (B,), NaN where not found
    r.peaks["tu_s"]                     # (B, 4) the strongest autocorrelation peaks
    r.row(i)                            # the legacy dict of row i

An OFDM signal correlates with itself at the useful-symbol lag Tu (the cyclic prefix repeats the end of every
symbol). Per row: |R(tau)| / R(0) from one batched FFT; the block-median baseline over tau in
[3 / bw, max_tu]; peaks of the excess (height 0.012, distance lo / 2); and, for a peak at least 4x its
baseline, the symbol period Ts from the strongest line of the CP metric |sum_W y[n + k] conj(y[n + k + L])|
between 1 / (1.6 Tu) and 1 / (1.0005 Tu). Rows may have different bandwidths (so different search ranges) and
different lags; the per-row ranges are handled with valid lengths, and the CP-metric spectra are grouped by
segment length.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_of, flat, next_pow2, per_row, unflat
from .filters import moving_sum
from .peaks import find_peaks, select_greedy
from .spectral import baseline, find_lines, legacy_nperseg, psd_welch


@dataclass
class OfdmCP:
    measured: object                      # (...,) bool
    peaks: dict = field(default_factory=dict)      # tu_s, scs_hz, height, excess, ratio: (..., 4); n: (...,)
    tu_s: object = None                   # (...,) best peak (NaN when none)
    scs_hz: object = None
    ts_s: object = None                   # (...,) symbol period from the CP metric (NaN when not found)
    cp_s: object = None
    cp_snr_db: object = None

    def row(self, i) -> dict:
        """The legacy ofdm_cp dict of row i (rounded like the legacy code)."""
        h = lambda a: to_host(a).reshape(-1)  # noqa: E731
        if not bool(h(self.measured)[i]):
            return {"measured": False}
        out = {"measured": True, "peaks": []}
        n = int(h(self.peaks["n"])[i])
        P = {k: to_host(v).reshape(-1, to_host(v).shape[-1])[i] for k, v in self.peaks.items() if k != "n"}
        for j in range(n):
            out["peaks"].append({"tu_s": float(P["tu_s"][j]), "scs_hz": float(P["scs_hz"][j]),
                                 "height": round(float(P["height"][j]), 4), "excess": round(float(P["excess"][j]), 4),
                                 "ratio": round(float(P["ratio"][j]), 1)})
        if n == 0:
            return out
        if np.isfinite(h(self.ts_s)[i]):
            out.update({"tu_s": float(h(self.tu_s)[i]), "scs_hz": float(h(self.scs_hz)[i]), "ts_s": float(h(self.ts_s)[i]),
                        "cp_s": float(h(self.cp_s)[i]), "cp_snr_db": float(round(float(h(self.cp_snr_db)[i]), 1))})
        elif round(float(P["ratio"][0]), 1) >= 4.0:
            out.update({"tu_s": float(h(self.tu_s)[i]), "scs_hz": float(h(self.scs_hz)[i])})
        return out


_ABS2 = None


def _abs2_kernel():
    """|x|^2 of complex64 as float32 in one pass, each product and the sum rounded separately (no fused
    multiply-add), i.e. the value `X.real * X.real + X.imag * X.imag` has."""
    global _ABS2
    if _ABS2 is None:
        import cupy as cp
        _ABS2 = cp.ElementwiseKernel("complex64 x", "float32 p",
                                     "p = __fadd_rn(__fmul_rn(x.real(), x.real()), __fmul_rn(x.imag(), x.imag()))",
                                     "nacw_abs2_rn")
    return _ABS2


@lru_cache(maxsize=1)
def _padded_kernel():
    """Every row without its mean, zeros after its n samples up to the transform length."""
    import cupy as cp
    return cp.ElementwiseKernel("raw complex64 x, raw float64 re, raw float64 im, int64 n, int64 m", "complex64 y", """
        const long long b = i / m, j = i - b * m;
        y = j < n ? x[b * n + j] - complex<float>((float)re[b], (float)im[b]) : complex<float>(0.0f, 0.0f);""", "nacw_padded_unmean")


def cp_autocorr(y, fs: float, bw=None, max_tu_s: float = 6e-3, max_n: int = 1 << 22) -> OfdmCP:
    """Cyclic-prefix autocorrelation metric of every row of `(..., N)` y (see the module docstring). `bw` (the
    emission's bandwidth, scalar or per row) sets the shortest lag searched, 3 / bw; None searches from
    max(3 / fs, 1 us)."""
    if bw is None:
        bw = fs
    xp = xp_of(y)
    F = fft_of(y)
    y2, bshape = flat(y)
    B, n = y2.shape
    U = lambda v: unflat(v, bshape)  # noqa: E731
    nanB = xp.full(B, np.nan)
    empty = {k: U(xp.full((B, 4), np.nan)) for k in ("tu_s", "scs_hz", "height", "excess", "ratio")}
    empty["n"] = U(xp.zeros(B, dtype=xp.int64))
    if n < 4096:
        return OfdmCP(U(xp.zeros(B, dtype=bool)), empty, U(nanB), U(nanB), U(nanB), U(nanB), U(nanB))
    if n > max_n:
        s = (n - max_n) // 2
        y2 = y2[:, s: s + max_n]
        n = max_n
    y2 = y2.astype(xp.complex64, copy=False)
    hi = int(min(max_tu_s * fs, n // 2 - 1))
    if xp is np:                                   # the legacy arithmetic (bit-exact with ofdm_cp)
        nfft = next_pow2(2 * n)
        X = F.fft(y2 - y2.mean(axis=1, keepdims=True), n=nfft, axis=1)
        R = F.ifft((X.real * X.real + X.imag * X.imag).astype(xp.complex64), axis=1)[:, : n // 2]
        del X
        R0 = xp.abs(R[:, :1])
        r = (xp.abs(R) / xp.where(R0 > 0, R0, 1)).astype(xp.float32)
    else:
        # GPU: the same autocorrelation with the smallest wrap-free length (lags < n / 2 need n + n / 2 points),
        # |X|^2 in one pass, and the inverse as a real FFT of that real spectrum (R = conj(rfft(|X|^2)) / nfft;
        # |R| / |R(0)| does not see the scale or the conjugate). Only the lags searched are kept.
        nfft = next_pow2(n + n // 2)
        y2 = xp.ascontiguousarray(y2)
        from .row_gpu import row_sums_of
        re, im = row_sums_of("", ("(double)y[i].real()", "(double)y[i].imag()"), {"y": y2}, n, B)
        X = _padded_kernel()(y2, re / n, im / n, np.int64(n), np.int64(nfft), size=B * nfft).reshape(B, nfft)
        X = F.fft(X, axis=1, overwrite_x=True)
        p = _abs2_kernel()(X)
        del X
        Rh = F.rfft(p, axis=1)[:, : max(hi + 1, 1)]
        del p
        R0 = xp.abs(Rh[:, :1])
        r = (xp.abs(Rh) / xp.where(R0 > 0, R0, 1)).astype(xp.float32)
        del Rh
    bwr = per_row(bw, B, xp)
    lo = (xp.maximum(3.0 / xp.maximum(bwr, 1.0), 1e-6) * fs).astype(xp.int64) + 1
    measured = (R0[:, 0] > 0) & (hi > lo + 8)
    L = xp.maximum(hi - lo, 0)
    Lmax = int(L.max())
    if Lmax <= 8:
        return OfdmCP(U(measured), empty, U(nanB), U(nanB), U(nanB), U(nanB), U(nanB))
    j = xp.arange(Lmax, dtype=xp.int64)[None, :]
    seg = xp.take_along_axis(r, xp.clip(lo[:, None] + j, 0, r.shape[1] - 1), axis=1)
    seg = xp.where(j < L[:, None], seg, 0).astype(xp.float32)
    base = baseline(seg, xp.maximum(8, L // 200), n_valid=xp.maximum(L, 1))
    excess = seg - base
    pk = find_peaks(excess, height=0.012, distance=xp.maximum(3, lo // 2), n_valid=L) & measured[:, None]
    idx, cnt = select_greedy(excess, pk, 4, tie="last")          # strongest excess first, top 4
    ok = idx >= 0
    ic = xp.maximum(idx, 0)
    lag = (lo[:, None] + ic).astype(xp.float64)
    take = lambda a: xp.take_along_axis(a, ic, axis=1)  # noqa: E731
    sv, bv, ev = take(seg).astype(xp.float64), take(base).astype(xp.float64), take(excess).astype(xp.float64)
    peaks = {"tu_s": xp.where(ok, lag / fs, np.nan), "scs_hz": xp.where(ok, fs / lag, np.nan),
             "height": xp.where(ok, sv, np.nan), "excess": xp.where(ok, ev, np.nan),
             "ratio": xp.where(ok, sv / xp.maximum(bv, 1e-6), np.nan), "n": cnt}
    tu = peaks["tu_s"][:, 0]
    scs = peaks["scs_hz"][:, 0]
    # the legacy test is on the ratio rounded to 0.1
    strong = ok[:, 0] & (xp.rint(peaks["ratio"][:, 0] * 10) / 10 >= 4.0)
    ts = xp.full(B, np.nan)
    cp_snr = xp.full(B, np.nan)
    rows = xp.nonzero(strong)[0]
    if rows.shape[0]:
        tuh = tu[rows]
        Lg = xp.rint(tuh * fs).astype(xp.int64)
        W = xp.maximum(4, Lg // 16)
        if xp is np:
            ys = y2[rows]
            cols = xp.arange(n, dtype=xp.int64)[None, :]
            partner = xp.take_along_axis(ys, xp.minimum(cols + Lg[:, None], n - 1), axis=1)
            prod = xp.where(cols < (n - Lg)[:, None], ys * xp.conj(partner), 0).astype(xp.complex64)
            c = xp.abs(moving_sum(prod, W)).astype(xp.float32)               # valid length n - L - W + 1 per row
            nv = n - Lg - W + 1
            cc = xp.arange(c.shape[1], dtype=xp.int64)[None, :]
            inr = cc < nv[:, None]
            mean = xp.where(inr, c, 0).sum(axis=1, dtype=xp.float64) / xp.maximum(nv, 1)
            c = xp.where(inr, c - mean[:, None].astype(xp.float32), 0).astype(xp.float32)
        else:
            from .row_gpu import lag_metric
            c, nvh = lag_metric(y2, to_host(rows), to_host(Lg), to_host(W))
            nv = xp.asarray(nvh)
        nvh = to_host(nv)
        nps = np.array([legacy_nperseg(int(v)) for v in nvh])
        for npg in np.unique(nps[nps > 0]):
            g = np.flatnonzero(nps == npg)
            gi = xp.asarray(g)
            f, P = psd_welch(c[gi], fs, nperseg=int(npg), n_valid=nv[gi], onesided=True, db=True)
            fr, sn, ct = find_lines(f, P, 1.0 / (1.6 * tuh[gi]), 1.0 / (1.0005 * tuh[gi]), min_snr_db=6.0, max_lines=1)
            got = ct > 0
            ts[rows[gi]] = xp.where(got, 1.0 / fr[:, 0], np.nan)
            cp_snr[rows[gi]] = xp.where(got, sn[:, 0], np.nan)
    cp = ts - tu
    return OfdmCP(U(measured), {k: U(v) for k, v in peaks.items()}, U(xp.where(ok[:, 0], tu, np.nan)),
                  U(xp.where(ok[:, 0], scs, np.nan)), U(ts), U(cp), U(cp_snr))
