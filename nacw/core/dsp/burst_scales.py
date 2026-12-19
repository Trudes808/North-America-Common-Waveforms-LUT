"""Burst detection at several time scales of one power series, sharing the work the scales have in common.

The stage-1 measurement segments the tight band of every emission at three scales (coarse: 4 us smoothing and a
6 us merge gap; packet: 8 us and 100 us; frame: 8 us and 2 ms) and the wide band at a fourth (fine). Each call of
`bursts.detect_bursts` repeats the same steps: smoothing, the 99.5th percentile, thresholds, hysteresis, the peak
filter and the 50 % edge moves, and only then merges runs closer than its gap and drops short ones. Here:

* one smoothing per distinct width: `ndimage.uniform_filter1d` itself on NumPy (bit-exact with the legacy code),
  a direct-sum CUDA kernel on CuPy (each thread sums its first window in float64 and slides it over 64 outputs).
  A float64 cumulative sum shared by all widths (`smooth_from_cumsum`) was the first design: on long rows of
  high power its partial sums reach 1e15 and their rounding flips float32 smoothed samples near the thresholds,
  which moved burst counts by one at 12 dB, so it is kept only as a reference;
* scales with the same smoothing width, margins and noise level share everything up to the merge (packet and
  frame always; coarse too when 3 / fs >= 8 us, i.e. fs <= 375 kHz, which is most narrowband emissions);
* each scale then only merges and filters its runs, and the burst mask is built only for the scales that ask.

    out = detect_burst_scales(p, fs, noise_lin, {"coarse": dict(smooth_s=..., merge_gap_s=..., ...), ...},
                              t_offset=t0, masks=("coarse",))
    out["coarse"].row(i), out["packet"].duty, out["coarse"].on

Every scale's result is the `bursts.Bursts` that `bursts.detect_bursts` returns for the same parameters (the
running mean differs from `smooth_box` in the last float64 bits only). `out.stats` says what was shared.
"""
from __future__ import annotations

import numpy as np

from ..backend import xp_of
from ._util import flat, per_row, unflat
from .bursts import Bursts, _first_in_runs, _f32_below, _streak, round7
from .ragged import segment_median_fast, top_percentiles
from .segments import pad_ragged, row_percentiles, runs, runs_to_mask, segment_max, segment_sum


class ScaleResults(dict):
    """{scale name: Bursts}, with `.stats` describing the shared work."""

    stats: dict


def _db(x, xp):
    return 10.0 * xp.log10(xp.maximum(x, 1e-30))


def smooth_from_cumsum(p, c, w: int):
    """`ndimage.uniform_filter1d(row, w, mode="nearest")` of every row of `(B, N)` float32 `p`, from its float64
    cumulative sum with a leading zero `c` (B, N + 1). Not used by `detect_burst_scales` (see the module docstring:
    the partial sums of long rows lose the last float32 bits); kept as the shared-cumsum reference."""
    xp = xp_of(p)
    B, N = p.shape
    if w <= 1:
        return p
    lp = w // 2
    i = xp.arange(N, dtype=xp.int64)
    lo = i - lp
    hi = lo + w
    lo_c = xp.clip(lo, 0, N)
    hi_c = xp.clip(hi, 0, N)
    s = c[:, hi_c] - c[:, lo_c]
    nl = xp.clip(-lo, 0, w).astype(xp.float64)
    nr = xp.clip(hi - N, 0, w).astype(xp.float64)
    if int(lp) > 0 or w - 1 - lp > 0:
        s = s + nl[None, :] * p[:, :1].astype(xp.float64) + nr[None, :] * p[:, -1:].astype(xp.float64)
    return (s / w).astype(xp.float32)


_BOX_SRC = r"""
extern "C" __global__ void box_nearest(const float* x, float* y, long long B, long long N, int w, int C) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long per_row = (N + C - 1) / C;
    if (t >= B * per_row) return;
    long long b = t / per_row;
    long long i0 = (t - b * per_row) * C;
    const float* row = x + b * N;
    float* out = y + b * N;
    long long lp = w / 2;
    double s = 0.0;
    for (int k = 0; k < w; k++) {
        long long j = i0 - lp + k;
        j = j < 0 ? 0 : (j >= N ? N - 1 : j);
        s += (double)row[j];
    }
    long long i1 = i0 + C < N ? i0 + C : N;
    for (long long i = i0; i < i1; i++) {
        out[i] = (float)(s / (double)w);
        long long jo = i - lp, jn = i - lp + w;
        jo = jo < 0 ? 0 : (jo >= N ? N - 1 : jo);
        jn = jn < 0 ? 0 : (jn >= N ? N - 1 : jn);
        s += (double)row[jn] - (double)row[jo];
    }
}
"""
_BOX_MOD = None


def smooth_nearest(p, w: int):
    """`ndimage.uniform_filter1d(row, w, mode="nearest")` of every row of a `(B, N)` float32 array: ndimage itself on
    NumPy (the legacy operation, bit-exact); on CuPy a kernel that sums each thread's first window in float64 and
    slides it over 64 outputs (the exact mean up to ~64 float64 roundings, rounded once to float32)."""
    if w <= 1:
        return p
    xp = xp_of(p)
    if xp is np:
        from scipy import ndimage
        return ndimage.uniform_filter1d(p, int(w), axis=1, mode="nearest")
    import cupy as cp
    global _BOX_MOD
    if _BOX_MOD is None:
        _BOX_MOD = cp.RawModule(code=_BOX_SRC)
    x = cp.ascontiguousarray(p, dtype=cp.float32)
    B, N = x.shape
    y = cp.empty_like(x)
    C = 64
    n_thr = B * ((N + C - 1) // C)
    k = _BOX_MOD.get_function("box_nearest")
    k(((n_thr + 255) // 256,), (256,), (x, y, cp.int64(B), cp.int64(N), cp.int32(int(w)), cp.int32(C)))
    return y


def _runs_stage(ps, nl, w, min_margin_db, peak_margin_db, xp):
    """Everything of the legacy detect_bursts before the merge: (row, a, b, peak, thr_db) of the refined runs."""
    B, N = ps.shape
    given = nl > 0
    if bool(given.all()):
        p995 = top_percentiles(ps, None, (99.5,))[0].astype(xp.float32)        # exact, without sorting whole rows
        p20 = xp.zeros(B, dtype=xp.float32)
    else:
        p20, p995 = (v.astype(xp.float32) for v in row_percentiles(ps, (20, 99.5)))
    p99_db32 = (xp.float32(10.0) * xp.log10(xp.maximum(p995, xp.float32(1e-30)))).astype(xp.float32)
    nd64 = 10.0 * xp.log10(xp.maximum(nl, 1e-30))
    thr64 = nd64 + xp.maximum(min_margin_db, xp.minimum(12.0, 0.4 * (p99_db32.astype(xp.float64) - nd64)))
    nd32 = (xp.float32(10.0) * xp.log10(xp.maximum(p20, xp.float32(1e-30)))).astype(xp.float32)
    marg32 = (xp.float32(0.4) * (p99_db32 - nd32)).astype(xp.float32)
    marg32 = xp.where(marg32 < 12.0, marg32, xp.float32(12.0))
    marg32 = xp.where(marg32 > min_margin_db, marg32, xp.float32(min_margin_db))
    thr32 = (nd32 + marg32).astype(xp.float32)
    ten = xp.float32(10.0)
    thr_db = xp.where(given, thr64, thr32.astype(xp.float64))
    thr_lin = xp.where(given, 10.0 ** (thr64 / 10.0), (ten ** (thr32 / ten)).astype(xp.float64))
    off_lin = xp.where(given, 10.0 ** ((thr64 - 3) / 10.0), (ten ** ((thr32 - xp.float32(3.0)) / ten)).astype(xp.float64))
    if peak_margin_db > 0:
        peak_lin = xp.where(given, 10.0 ** ((nd64 + peak_margin_db) / 10.0),
                            (ten ** ((nd32 + xp.float32(peak_margin_db)) / ten)).astype(xp.float64))
    else:
        peak_lin = xp.zeros(B, dtype=xp.float64)
    above_low = ps > _f32_below(off_lin, xp)[:, None]
    rl = runs(above_low)
    del above_low
    mx = segment_max(ps, rl.row, rl.start, rl.end)
    keep = mx > _f32_below(thr_lin, xp)[rl.row]
    row, s, e = rl.row[keep], rl.start[keep], rl.end[keep]
    pk = mx[keep].astype(xp.float64)
    okp = pk >= peak_lin[row]
    row, s, e, pk = row[okp], s[okp], e[okp], pk[okp]
    L = e - s
    med = segment_median_fast(ps, row, s, e).astype(xp.float64)
    half = xp.where(L >= 3, 0.5 * med, 0.5 * pk).astype(xp.float32)
    ext_l = _streak(ps, row, s - 1, -1, xp.minimum(w, s), half, xp)
    ext_r = _streak(ps, row, e, +1, xp.minimum(w, N - e), half, xp)
    f_off = _first_in_runs(ps, row, s, e, half, False, xp)
    l_off = _first_in_runs(ps, row, s, e, half, True, xp)
    first_ge = xp.where(f_off >= 0, s + f_off, e)
    last_ge = xp.where(l_off >= 0, e - 1 - l_off, -1)
    a = xp.where(ext_l > 0, s - ext_l, xp.where(first_ge < e, first_ge, e - 1))
    b_shrink = xp.where(last_ge >= a + 1, last_ge + 1, xp.where(a < s - 1, s, a + 1))
    b = xp.where(ext_r > 0, e + ext_r, b_shrink)
    return row, a, b, pk, thr_db


def _merge_stage(ps, row, a, b, pk, merge_gap, min_len, want_mask, xp):
    """The legacy merge (consecutive runs closer than the gap; `end = b` of the last run), the length filter, the
    mean level and, when asked, the burst mask."""
    B, N = ps.shape
    R = row.shape[0]
    if R:
        starts_group = xp.ones(R, dtype=bool)
        starts_group[1:] = (row[1:] != row[:-1]) | ((a[1:] - b[:-1]) > merge_gap)
        gid = xp.cumsum(starts_group) - 1
        first = xp.nonzero(starts_group)[0]
        G = int(first.shape[0])
        last = xp.concatenate([first[1:] - 1, xp.asarray([R - 1], dtype=first.dtype)])
        grow, ga, gb = row[first], a[first], b[last]
        gpk = xp.full(G, -np.inf, dtype=xp.float64)
        xp.maximum.at(gpk, gid, pk)
    else:
        grow = ga = gb = xp.zeros(0, dtype=xp.int64)
        gpk = xp.zeros(0, dtype=xp.float64)
    okl = (gb - ga) >= min_len
    grow, ga, gb, gpk = grow[okl], ga[okl], gb[okl], gpk[okl]
    mean_lin = segment_sum(ps, grow, ga, gb) / xp.maximum(gb - ga, 1)
    on = runs_to_mask(grow, ga, gb, (B, N), xp) if want_mask else None
    if on is not None:
        duty = on.mean(axis=1)
    else:                                   # merged bursts are disjoint: duty = covered samples / N
        cov = xp.zeros(B, dtype=xp.float64)
        if grow.shape[0]:
            xp.add.at(cov, grow, xp.maximum(gb - ga, 0).astype(xp.float64))
        duty = cov / float(N)
    return grow, ga, gb, _db(mean_lin, xp), _db(gpk, xp), duty, on


def _pack(grow, ga, gb, mdb, pdb, thr_db, duty, on, B, fs, toff, bshape, max_bursts, xp) -> Bursts:
    cnt = xp.bincount(grow, minlength=B).astype(xp.int64) if grow.shape[0] else xp.zeros(B, dtype=xp.int64)
    K = max_bursts if max_bursts is not None else (int(cnt.max()) if B else 0)
    A, cnt_k = pad_ragged(ga, grow, cnt, K, fill=-1)
    Bp, _ = pad_ragged(gb, grow, cnt, K, fill=-1)
    Mp, _ = pad_ragged(mdb, grow, cnt, K, fill=np.nan)
    Pp, _ = pad_ragged(pdb, grow, cnt, K, fill=np.nan)
    valid = A >= 0
    st = xp.where(valid, round7(toff[:, None] + A / fs, xp), np.nan)
    du = xp.where(valid, round7((Bp - A) / fs, xp), np.nan)
    U = lambda v: None if v is None else unflat(v, bshape)  # noqa: E731
    out = Bursts(U(A), U(Bp), U(st), U(du), U(Mp), U(Pp), U(cnt_k), U(duty), U(thr_db), U(on), float(fs))
    # the same bursts flat, grouped by row (no padding): row, start_s, dur_s, mean_db, peak_db
    out.flat = (grow, round7(toff[grow] + ga / fs, xp), round7((gb - ga) / fs, xp), mdb, pdb)
    return out


def detect_burst_scales(p, fs: float, noise_lin, scales: dict, t_offset=0.0, masks=(), max_bursts: int | None = None,
                        max_samples: int = 1 << 25) -> ScaleResults:
    """`bursts.detect_bursts(p, fs, noise_lin, t_offset=t_offset, **params)` for every `{name: params}` in `scales`,
    sharing the cumulative sum, the smoothing, thresholds and run edges between scales that have them in common
    (see the module docstring). `masks` names the scales whose `on` mask is built (the others get `on=None`; their
    duty is exact all the same). Rows are processed in pieces of at most `max_samples` samples."""
    xp = xp_of(p)
    p2, bshape = flat(p)
    p2 = p2.astype(xp.float32, copy=False)
    B, N = p2.shape
    nl = per_row(noise_lin, B, xp)
    toff = per_row(t_offset, B, xp)
    plan = {}
    for name, kw in scales.items():
        w = max(1, int(round(kw["smooth_s"] * fs)))
        key = (w, float(kw.get("min_margin_db", 6.0)), float(kw.get("peak_margin_db", 0.0)))
        gap = int(round(kw["merge_gap_s"] * fs))
        min_len = max(int(kw.get("min_len_samples", 1)), int(round(kw["min_len_s"] * fs)))
        plan[name] = (key, gap, min_len)
    keys = sorted({k for k, _, _ in plan.values()})
    widths = sorted({k[0] for k in keys})
    stats = {"scales": len(scales), "run_stages": len(keys), "smoothings": sum(1 for w in widths if w > 1),
             "masks": len([m for m in masks if m in scales])}
    step = max(1, int(max_samples // max(N, 1)))
    parts = {name: [] for name in scales}
    for r0 in range(0, B, step):
        pr = p2[r0: r0 + step]
        smoothed = {w: smooth_nearest(pr, w) for w in widths}
        staged = {k: _runs_stage(smoothed[k[0]], nl[r0: r0 + step], k[0], k[1], k[2], xp) for k in keys}
        for name, (key, gap, min_len) in plan.items():
            row, a, b, pk, thr_db = staged[key]
            res = _merge_stage(smoothed[key[0]], row, a, b, pk, gap, min_len, name in masks, xp)
            parts[name].append((r0, res, thr_db))
    out = ScaleResults()
    for name in scales:
        pl = parts[name]
        if len(pl) == 1:
            _, (grow, ga, gb, mdb, pdb, duty, on), thr_db = pl[0]
        else:
            grow = xp.concatenate([r[0] + r0 for r0, r, _ in pl])
            ga, gb, mdb, pdb = (xp.concatenate([r[i] for _, r, _ in pl]) for i in (1, 2, 3, 4))
            duty = xp.concatenate([r[5] for _, r, _ in pl])
            on = xp.concatenate([r[6] for _, r, _ in pl]) if name in masks else None
            thr_db = xp.concatenate([t for _, _, t in pl])
        out[name] = _pack(grow, ga, gb, mdb, pdb, thr_db, duty, on, B, fs, toff, bshape, max_bursts, xp)
    out.stats = stats
    return out
