"""Envelope, burst-shape and spectral-shape features of a batch: the parts of the legacy stage-1 measurement
(`stage1_lut.measure`) that had no batched primitive.

    per, h, n = envelope_periods(on, fs, p)                      # autocorrelation peaks of the on/off envelope
    st = envelope_stats(a, p, on, noise_lin)                     # per-burst envelope CV, kurtosis, PAPR, SNR medians
    dep, abv, nd, na = gap_depth(pw, fs, b.start_s, b.dur_s, b.count, t0, noise_lin)
    cv, n = on_cv(pw, fs, b.start_s, b.dur_s, b.count, t0)
    mm = modulation_moments(a, p, on)                            # env_cv, env_kurt, papr over the on-samples
    sh = spectral_shape(f, P_db, bw, noise_psd_lin)              # edge drop, carrier line, flatness, SNR, OBW, centroid
    hd = hd_sidebands(f, P_db, fs)                               # NRSC-5 hybrid sidebands against the floor

Every function works on `(B, N)` rows of one rate; per-row parameters are `(B,)` arrays. Outputs are `(B,)` arrays
(NaN or a count of 0 where the legacy code returns nothing); rounding to the legacy decimals is the caller's job, so
the values can also be used unrounded. Per-burst loops of the legacy code become segment sums (float64), one global
sort per set of segments for medians and percentiles (ragged.py), and padded per-row medians.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import on_gpu, xp_of
from ._util import fft_of
from .peaks import find_peaks, select_greedy
from .ragged import ragged_median, segment_percentile, sort_masked, sorted_segments, top_percentiles
from .segments import pad_ragged, row_counts, run_labels, runs, segment_sum

ENV_GRID_S = 10e-6


def _db32(x, xp):
    """The legacy `_db` of float32 values, in float32."""
    return (xp.float32(10.0) * xp.log10(xp.maximum(x.astype(xp.float32), xp.float32(1e-30)))).astype(xp.float32)


class SegmentSums:
    """Segment sums of one `(B, N)` array, possibly overlapping segments: a cached float64 cumulative sum on
    NumPy, one warp per segment on CuPy (segments.segment_sum)."""

    def __init__(self, x):
        self.x = x
        self.xp = xp_of(x)
        self._c = None

    def __call__(self, row, start, end):
        xp = self.xp
        if row.shape[0] == 0:
            return xp.zeros(0, dtype=xp.float64)
        if on_gpu(self.x):
            return segment_sum(self.x, row, start, end)
        if self._c is None:
            B, N = self.x.shape
            self._c = np.concatenate([np.zeros((B, 1)), np.cumsum(self.x, axis=1, dtype=np.float64)], axis=1)
        return self._c[row, end] - self._c[row, start]


def _padded_median(values, row, n_rows: int, fill=np.inf):
    """np.median of every row's values (flat, grouped by row): `(B,)` float64, NaN for rows without values."""
    xp = xp_of(values)
    cnt = xp.bincount(row, minlength=n_rows).astype(xp.int64) if row.shape[0] else xp.zeros(n_rows, dtype=xp.int64)
    if row.shape[0] == 0:
        return xp.full(n_rows, np.nan), cnt
    pad, _ = pad_ragged(values.astype(xp.float64), row, cnt, None, fill=fill)
    return ragged_median(xp.sort(pad, axis=1), cnt), cnt


# ------------------------------------------------------------------------------------------------ periods
def envelope_periods(on, fs: float, p=None, min_lag: float = 50e-6, max_lag: float = 0.5, max_periods: int = 6,
                     grid_s: float = ENV_GRID_S):
    """The legacy `envelope_periods` of every row: autocorrelation peaks of the on/off envelope (blended 50/50
    with the normalised dB power envelope when `p` is given) on a `grid_s` grid. Returns `(period_s (B, k), height
    (B, k), count (B,))`, strongest first, NaN padded."""
    xp = xp_of(on)
    B, N = on.shape
    K = int(max_periods)
    period = xp.full((B, K), np.nan)
    height = xp.full((B, K), np.nan)
    count = xp.zeros(B, dtype=xp.int64)
    step = max(1, int(round(grid_s * fs)))
    env = on[:, ::step].astype(xp.float32)
    if p is not None:
        pw = _db32(p[:, ::step], xp)
        mn = pw.min(axis=1, keepdims=True)
        mx = pw.max(axis=1, keepdims=True)
        den = xp.maximum(mx - mn, xp.float32(1e-6))
        env = (xp.float32(0.5) * env + (xp.float32(0.5) * (pw - mn)) / den).astype(xp.float32)
    fs_e = fs / step
    mean = env.mean(axis=1, keepdims=True, dtype=xp.float32)
    env = (env - mean).astype(xp.float32)
    n = env.shape[1]
    if n < 64:
        return period, height, count
    lo, hi = int(min_lag * fs_e), int(min(max_lag, n / fs_e / 3) * fs_e)
    if hi <= lo + 4:
        return period, height, count
    F = fft_of(env)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    X = F.rfft(env, n=nfft, axis=1)
    R = F.irfft((X.real * X.real + X.imag * X.imag).astype(xp.float32), n=nfft, axis=1)[:, :n]
    del X
    R0 = R[:, 0]
    ok = (R0 > 0) & xp.any(env != 0, axis=1)
    r = R / xp.where(R0 > 0, R0, 1)[:, None]
    seg = r[:, lo:hi].astype(xp.float64)
    pk = find_peaks(seg, height=0.12, prominence=0.08, distance=max(2, int(0.5 * lo))) & ok[:, None]
    idx, cnt = select_greedy(seg, pk, K, tie="last")
    good = idx >= 0
    ic = xp.maximum(idx, 0)
    period = xp.where(good, (lo + ic) / fs_e, np.nan)
    height = xp.where(good, xp.take_along_axis(seg, ic, axis=1), np.nan)
    return period, height, cnt


# ------------------------------------------------------------------------------------------------ per-burst envelope
def envelope_stats(a, p, on, noise_lin, min_run: int = 16, max_runs: int = 400) -> dict:
    """The legacy `envelope_stats` of every row (a = |y| float32, p = |y|^2 float32, `on` the burst mask, noise per
    sample): over the first `max_runs` runs of `on` of at least `min_run` samples whose SNR rho = (p_on - n0) / n0
    is >= 1, the medians of the envelope CV, its noise-corrected value, the kurtosis, the PAPR (99.9th percentile
    over the mean) and rho, and the largest rho. Returns (B,) arrays: cv, cv_corr, kurt, papr_db, rho_median,
    rho_max (NaN without such runs) and n."""
    xp = xp_of(a)
    B, N = a.shape
    nl = xp.asarray(noise_lin, dtype=xp.float64).reshape(-1)
    r = runs(on)
    L = r.end - r.start
    k = (L >= min_run) & (row_counts(on) >= 64)[r.row]
    row, s, e = r.row[k], r.start[k], r.end[k]
    L = (e - s).astype(xp.float64)
    if xp is np:
        sa, sp = segment_sum(a, row, s, e), segment_sum(p, row, s, e)
    else:                                                     # `a` may be the complex band: |y| is formed in the kernel
        from .seg_gpu import segment_sums_of
        amp = "(double)abs(a[i])" if xp.iscomplexobj(a) else "(double)a[i]"
        sa, sp = segment_sums_of("", (amp, "(double)p[i]"), {"a": a, "p": p}, row * N + s, e - s)
    ma = sa / xp.maximum(L, 1)
    p_on = sp / xp.maximum(L, 1)
    rho = (p_on - nl[row]) / xp.maximum(nl[row], 1e-30)
    acc = rho >= 1.0
    # the first max_runs accepted runs of every row
    ca = xp.cumsum(acc.astype(xp.int64))
    first = xp.zeros(B, dtype=xp.int64)
    if row.shape[0]:
        nrow = xp.bincount(row, minlength=B).astype(xp.int64)
        start_idx = xp.cumsum(nrow) - nrow
        before = xp.where(start_idx > 0, ca[xp.maximum(start_idx - 1, 0)], 0)
        first = before
        rank = ca - first[row]
        acc &= rank <= max_runs
    row, s, e, L, ma, p_on, rho = row[acc], s[acc], e[acc], L[acc], ma[acc], p_on[acc], rho[acc]
    out = {}
    if row.shape[0] == 0:
        nan = xp.full(B, np.nan)
        return {"cv": nan, "cv_corr": nan, "kurt": nan, "papr_db": nan, "rho_median": nan, "rho_max": nan,
                "n": xp.zeros(B, dtype=xp.int64)}
    # second pass: central moments around every run's mean
    if xp is np:
        lab = run_labels(row, s, e, (B, N), xp)
        inr = lab >= 0
        labc = xp.maximum(lab, 0)
        dev = xp.where(inr, a.reshape(-1).astype(xp.float64) - ma[labc], 0.0).reshape(B, N)
        d2 = dev * dev
        m2 = segment_sum(d2, row, s, e) / L
        m4 = segment_sum(d2 * d2, row, s, e) / L
        del dev, d2
    else:
        m2, m4 = segment_sums_of(f"const double d = {amp} - ma[q], d2 = d * d;", ("d2", "d2 * d2"), {"a": a, "ma": ma}, row * N + s, e - s)
        m2, m4 = m2 / L, m4 / L
    std = xp.sqrt(m2)
    cv = std / xp.maximum(ma, 1e-9)
    cvc = xp.sqrt(xp.maximum(cv * cv - 1.0 / (2.0 * rho), 0.0))
    kurt = m4 / xp.maximum(m2 * m2, 1e-18) - 3.0
    p999 = segment_percentile(p.astype(xp.float32), row, s, e, 99.9)
    papr = _db32(p999, xp).astype(xp.float64) - _db32(p_on.astype(xp.float32), xp).astype(xp.float64)
    out["cv"], n = _padded_median(cv, row, B)
    out["cv_corr"], _ = _padded_median(cvc, row, B)
    out["kurt"], _ = _padded_median(kurt, row, B)
    out["papr_db"], _ = _padded_median(papr, row, B)
    out["rho_median"], _ = _padded_median(rho, row, B)
    rmax = xp.full(B, -np.inf)
    xp.maximum.at(rmax, row, rho)
    out["rho_max"] = xp.where(n > 0, rmax, np.nan)
    out["n"] = n
    return out


# ------------------------------------------------------------------------------------------------ fine-burst shape
def _burst_bounds(start_s, dur_s, count, t0, fs, limit, rounding):
    xp = xp_of(start_s)
    B, K = start_s.shape
    j = xp.arange(K, dtype=xp.int64)[None, :]
    n = xp.minimum(count, limit)
    valid = j < n[:, None]
    st = xp.where(valid, start_s, 0.0).astype(xp.float64)
    du = xp.where(valid, dur_s, 0.0).astype(xp.float64)
    t0 = xp.asarray(t0, dtype=xp.float64).reshape(-1)[:, None]
    if rounding:
        i0 = xp.rint((st - t0) * fs).astype(xp.int64)
        i1 = i0 + xp.maximum(xp.rint(du * fs).astype(xp.int64), 1)
    else:
        i0 = ((st - t0) * fs).astype(xp.int64)
        i1 = i0 + xp.maximum((du * fs).astype(xp.int64), 1)
    return i0, i1, valid, n


def gap_depth(pw, fs: float, start_s, dur_s, count, t0, noise_lin, max_gap_s: float = 50e-6, max_bursts: int = 3000,
              sums: SegmentSums | None = None):
    """The legacy `_gap_depth` of every row: over the gaps between consecutive bursts (the first `max_bursts`)
    shorter than `max_gap_s`, the median of (burst level - gap level) dB and of (gap 10th percentile - noise) dB.
    Returns `(depth_db, above_db, n_depth, n_above)` (B,), unrounded, NaN where empty (the legacy defaults 0.0 /
    99.0 are the caller's)."""
    xp = xp_of(pw)
    B, N = pw.shape
    sums = sums or SegmentSums(pw)
    i0, i1, valid, n = _burst_bounds(start_s, dur_s, count, t0, fs, max_bursts, False)
    K = i0.shape[1]
    if K < 2:
        nan = xp.full(B, np.nan)
        z = xp.zeros(B, dtype=xp.int64)
        return nan, nan, z, z
    g0, g1 = i1[:, :-1], i0[:, 1:]
    pv = valid[:, 1:] & (count >= 3)[:, None]
    pv &= (g1 - g0 >= 1) & ((g1 - g0) / fs <= max_gap_s) & (g1 <= N)
    rows = xp.broadcast_to(xp.arange(B, dtype=xp.int64)[:, None], g0.shape)
    prow, pg0, pg1 = rows[pv], g0[pv], g1[pv]
    bs = xp.minimum(i0[:, :-1][pv], N)
    be = xp.minimum(i1[:, :-1][pv], N)
    burst = sums(prow, bs, be) / xp.where(be > bs, be - bs, np.nan)
    gap = sums(prow, pg0, pg1) / (pg1 - pg0)
    srt = sorted_segments(pw.astype(xp.float32), prow, pg0, pg1)
    p10, p0 = segment_percentile(pw, prow, pg0, pg1, [10, 0], sorted_=srt)
    floor = xp.where(pg1 - pg0 >= 3, p10, p0).astype(xp.float64)
    with np.errstate(invalid="ignore"):
        okd = (burst > 0) & (gap > 0)
    nlr = xp.asarray(noise_lin, dtype=xp.float64).reshape(-1)
    depth = 10.0 * xp.log10(xp.where(okd, burst, 1.0) / xp.where(okd, gap, 1.0))
    above = 10.0 * xp.log10(xp.maximum(floor, 1e-30) / xp.where(nlr[prow] > 0, nlr[prow], 1.0))
    dmed, nd = _padded_median(depth[okd], prow[okd], B)
    oka = okd & (nlr[prow] > 0)
    amed, na = _padded_median(above[oka], prow[oka], B)
    return dmed, amed, nd, na


def on_cv(pw, fs: float, start_s, dur_s, count, t0, max_bursts: int = 2000, amp=None):
    """The legacy `_on_cv`: median over the first `max_bursts` bursts of the CV of sqrt(power) inside the burst
    (bursts of at least 3 samples that end inside the row). Returns `(cv (B,), n (B,))`, NaN where none."""
    xp = xp_of(pw)
    B, N = pw.shape
    i0, i1, valid, n = _burst_bounds(start_s, dur_s, count, t0, fs, max_bursts, True)
    ok = valid & (i1 - i0 >= 3) & (i1 <= N) & (i0 >= 0)
    rows = xp.broadcast_to(xp.arange(B, dtype=xp.int64)[:, None], i0.shape)
    r, s, e = rows[ok], i0[ok], i1[ok]
    if xp is np or amp is not None:
        a = xp.sqrt(pw) if amp is None else amp
        a64 = a.astype(xp.float64)
        sa = SegmentSums(a64)(r, s, e)
        sa2 = SegmentSums(a64 * a64)(r, s, e)
    else:
        from .seg_gpu import segment_sums_of
        sa, sa2 = segment_sums_of("const double v = (double)sqrtf(p[i]);", ("v", "v * v"), {"p": pw}, r * N + s, e - s)
    L = (e - s).astype(xp.float64)
    m = sa / L
    var = xp.maximum(sa2 / L - m * m, 0.0)
    cv = xp.sqrt(var) / xp.maximum(m, 1e-9)
    return _padded_median(cv, r, B)


# ------------------------------------------------------------------------------------------------ modulation
def modulation_moments(a, p, on, max_n: int = 1 << 21) -> dict:
    """Envelope statistics over the on-samples of every row (the first `max_n`): env_cv (std / mean of |y|),
    env_kurt (excess kurtosis), papr_db (99.9th percentile of |y|^2 over its mean, dB). Returns (B,) arrays plus
    `sel` (the samples used, (B, C): no row uses a sample from column C on) and `n`. On CuPy C is where the last row has its `max_n` samples, so a
    recording that is on all the time costs its first 2 Mi samples, not its length; `a` may be the complex band there (|y| is formed in the kernel)."""
    xp = xp_of(a)
    if xp is not np:
        return _modulation_moments_device(a, p, on, max_n)
    sel = on & (xp.cumsum(on, axis=1) <= max_n)
    n = sel.sum(axis=1).astype(xp.int64)
    nn = xp.maximum(n, 1).astype(xp.float64)
    af = a.astype(xp.float64)
    ma = xp.where(sel, af, 0.0).sum(axis=1) / nn
    d = xp.where(sel, af - ma[:, None], 0.0)
    d2 = d * d
    var = d2.sum(axis=1) / nn
    m4 = (d2 * d2).sum(axis=1) / nn
    del d, d2
    std = xp.sqrt(var)
    pm = xp.where(sel, p.astype(xp.float64), 0.0).sum(axis=1) / nn
    p999 = top_percentiles(p.astype(xp.float32), sel, (99.9,))[0]
    papr = _db32(p999, xp).astype(xp.float64) - _db32(pm.astype(xp.float32), xp).astype(xp.float64)
    return {"env_cv": std / xp.maximum(ma, 1e-9), "env_kurt": m4 / xp.maximum(var * var, 1e-18) - 3.0,
            "papr_db": papr, "sel": sel, "n": n}


def _modulation_moments_device(a, p, on, max_n: int) -> dict:
    import cupy as cp
    from .row_gpu import first_columns, row_sums_of
    B, N = a.shape
    cut = first_columns(on, max_n)
    C = int(cut.max())
    whole = bool((cut == N).all())
    arrays = {"a": a, "p": p, "on": on, "cut": cp.asarray(cut)}
    amp = "abs(a[i])" if cp.iscomplexobj(a) else "a[i]"
    gate = f"const bool s = on[i] && j < cut[b]; const double v = s ? (double)({amp}) : 0.0;"
    n, sa, sp = row_sums_of(gate, ("s ? 1.0 : 0.0", "v", "s ? (double)p[i] : 0.0"), arrays, C, B, N)
    nn = cp.maximum(n, 1.0)
    ma = sa / nn
    s2, s4 = row_sums_of(gate + " const double d = s ? v - ma[b] : 0.0, d2 = d * d;", ("d2", "d2 * d2"), {**arrays, "ma": ma}, C, B, N)
    var, m4 = s2 / nn, s4 / nn
    std = cp.sqrt(var)
    p999 = top_percentiles(p.astype(cp.float32, copy=False), on, (99.9,), None if whole else cut)[0]
    papr = _db32(p999, cp).astype(cp.float64) - _db32((sp / nn).astype(cp.float32), cp).astype(cp.float64)
    sel = on[:, :C]
    if not (cut == C).all():
        sel = sel & (cp.arange(C, dtype=cp.int64)[None, :] < arrays["cut"][:, None])
    return {"env_cv": std / cp.maximum(ma, 1e-9), "env_kurt": m4 / cp.maximum(var * var, 1e-18) - 3.0,
            "papr_db": papr, "sel": sel, "n": n.astype(cp.int64)}


def _masked_median32(P, m):
    if on_gpu(P) and P.shape[1] >= 4096:
        from .order_stats import select_ranks
        xp = xp_of(P)
        v, n = select_ranks(P, m, lambda n: np.stack([(n - 1) // 2, n // 2], axis=1))
        n = xp.asarray(n)
        return xp.where(n > 0, xp.where(n % 2 == 1, v[:, 0], (v[:, 0] + v[:, 1]) / xp.float32(2)), xp.float32(np.nan)), n
    s, c = sort_masked(P, m)
    return ragged_median(s, c), c


def _masked_mean(P, m):
    xp = xp_of(P)
    c = m.sum(axis=1)
    return xp.where(m, P.astype(xp.float64), 0.0).sum(axis=1) / xp.maximum(c, 1), c


def baseline64(P, w: int):
    """The legacy `_baseline` of every row of a float32 dB spectrum, kept in float64 as `np.interp` returns it
    (`spectral.baseline` rounds its result to the input dtype): float32 block medians, float64 interpolation."""
    from .spectral import _interp_blocks
    xp = xp_of(P)
    B, M = P.shape
    w = max(8, int(w))
    nb = max(1, M // w)
    if nb * w > M:
        med, w_eff = xp.median(P, axis=1)[:, None], M
    else:
        med, w_eff = xp.median(P[:, : nb * w].reshape(B, nb, w), axis=2), w
    return _interp_blocks(med, xp.full(B, w_eff, dtype=xp.int64), M, xp)


def spectral_shape(f, P, bw, noise_psd_lin) -> dict:
    """The spectral part of the legacy `modulation_features` for every row of a two-sided dB spectrum `P` (B, F)
    over `f` (F,), with the emission bandwidth `bw` and the noise density `noise_psd_lin` per row. Returns (B,)
    arrays: ok (enough bins in band and at the edges), edge_drop_db, carrier_line_db, carrier_offset_hz,
    psd_flatness_db, med_in_db, mean_in_lin, obw99_hz, centroid_hz (NaN when nothing is above the noise)."""
    xp = xp_of(P)
    B, F = P.shape
    f = xp.asarray(f, dtype=xp.float64)
    af = xp.abs(f)[None, :]
    bwr = xp.asarray(bw, dtype=xp.float64).reshape(-1)[:, None]
    n0 = xp.asarray(noise_psd_lin, dtype=xp.float64).reshape(-1)
    inb = af <= 0.5 * bwr
    e_in = (af >= 0.3 * bwr) & (af <= 0.42 * bwr)
    e_out = (af >= 0.56 * bwr) & (af <= 0.68 * bwr)
    ok = (inb.sum(axis=1) > 8) & (e_in.sum(axis=1) > 2) & (e_out.sum(axis=1) > 2)
    med_in, _ = _masked_median32(P, inb)
    mi, _ = _masked_mean(P, e_in)
    mo, _ = _masked_mean(P, e_out)
    edge = (mi.astype(xp.float32) - mo.astype(xp.float32)).astype(xp.float64)        # float32 means, as legacy
    k = xp.argmax(xp.where(inb, P, xp.float32(-1e9)), axis=1)
    base = baseline64(P, max(8, F // 100))
    Pk = xp.take_along_axis(P, k[:, None], axis=1)[:, 0].astype(xp.float64)
    carrier = Pk - xp.take_along_axis(base, k[:, None], axis=1)[:, 0].astype(xp.float64)
    m4 = af <= 0.4 * bwr
    mm, c4 = _masked_mean(P, m4)
    var = xp.where(m4, (P.astype(xp.float64) - mm[:, None]) ** 2, 0.0).sum(axis=1) / xp.maximum(c4, 1)
    lin_all = (xp.float32(10.0) ** (P / xp.float32(10.0))).astype(xp.float32)
    mean_in, _ = _masked_mean(lin_all, inb)
    win = af <= 1.25 * bwr
    lin = xp.where(win, xp.maximum(lin_all - n0[:, None].astype(xp.float32), xp.float32(0.0)), xp.float32(0.0)).astype(xp.float32)
    first = xp.argmax(win, axis=1)
    nwin = win.sum(axis=1)
    last = first + nwin - 1
    if on_gpu(P):
        tot = lin.sum(axis=1, dtype=xp.float32)
        num = (lin.astype(xp.float64) * f[None, :]).sum(axis=1)
    else:   # NumPy: the legacy float32 pairwise sums over exactly the window slice, row by row (cheap, exact)
        tot = np.zeros(B, dtype=np.float32)
        num = np.zeros(B, dtype=np.float64)
        for i in range(B):
            if nwin[i] > 0:
                sl = lin[i, first[i]: last[i] + 1]
                tot[i] = sl.sum()
                num[i] = np.sum(f[first[i]: last[i] + 1] * sl)
    c = (xp.cumsum(lin, axis=1, dtype=xp.float32) / xp.where(tot > 0, tot, xp.float32(1.0))[:, None]).astype(xp.float32)
    i_lo = xp.minimum(first + ((c < 0.005) & win).sum(axis=1), last)
    i_hi = xp.minimum(first + ((c < 0.995) & win).sum(axis=1), last)
    obw = f[i_hi] - f[i_lo]
    cen = num / xp.where(tot > 0, tot, 1).astype(xp.float64)
    has = tot > 0
    return {"ok": ok, "edge_drop_db": edge, "carrier_line_db": carrier, "carrier_offset_hz": f[k],
            "psd_flatness_db": xp.sqrt(var), "med_in_db": med_in.astype(xp.float64), "mean_in_lin": mean_in,
            "obw99_hz": xp.where(has, obw, np.nan), "centroid_hz": xp.where(has, cen, np.nan)}


def hd_sidebands(f, P, fs: float):
    """The legacy `hd_sidebands` on every row of the two-sided dB spectrum P (B, F): median level of the NRSC-5
    sidebands (135..195 kHz) and of the analog part (|f| <= 60 kHz) over the floor (235..270 kHz), and the
    sidebands' flatness. Returns None when not measurable at this rate, else (sideband_db, flatness_db, analog_db)."""
    xp = xp_of(P)
    if fs < 560e3:
        return None
    fh = np.abs(np.asarray(f if not on_gpu(f) else f.get(), dtype=np.float64))
    sb = (fh >= 135e3) & (fh <= 195e3)
    ref = (fh >= 235e3) & (fh <= 270e3)
    ana = fh <= 60e3
    if sb.sum() < 4 or ref.sum() < 4 or ana.sum() < 4:
        return None

    def med(cols):
        s = xp.sort(P[:, xp.asarray(np.flatnonzero(cols))], axis=1)
        n = s.shape[1]
        a, b = s[:, (n - 1) // 2], s[:, n // 2]
        return ((a + b) * xp.float32(0.5)).astype(xp.float32)

    msb, mref, mana = med(sb), med(ref), med(ana)
    Ps = P[:, xp.asarray(np.flatnonzero(sb))].astype(xp.float64)
    flat = xp.sqrt(((Ps - Ps.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
    return (msb - mref).astype(xp.float32), flat, (mana - mref).astype(xp.float32)
