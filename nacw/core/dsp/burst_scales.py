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

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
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


def _levels(p20, p995, nl, min_margin_db, peak_margin_db, xp):
    """(threshold in dB, the same linear, the release level 3 dB below, the level a run's peak must reach) of every row, in the legacy dtypes: float64
    where the noise level is given, float32 where it comes from the row's 20th percentile."""
    B, given = nl.shape[0], nl > 0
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
    return thr_db, thr_lin, off_lin, peak_lin


def _runs_stage(ps, nl, w, min_margin_db, peak_margin_db, xp):
    """Everything of the legacy detect_bursts before the merge: (row, a, b, peak, thr_db) of the refined runs. Host arrays on both backends (see _runs_stage_device)."""
    B, N = ps.shape
    if xp is not np:
        return _runs_stage_device(ps, nl, w, min_margin_db, peak_margin_db)
    if bool((nl > 0).all()):
        p995 = top_percentiles(ps, None, (99.5,))[0].astype(xp.float32)        # exact, without sorting whole rows
        p20 = xp.zeros(B, dtype=xp.float32)
    else:
        p20, p995 = (v.astype(xp.float32) for v in row_percentiles(ps, (20, 99.5)))
    thr_db, thr_lin, off_lin, peak_lin = _levels(p20, p995, nl, min_margin_db, peak_margin_db, xp)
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
    return (row, *_moved_edges(s, e, ext_l, ext_r, f_off, l_off, xp), pk, thr_db)


@lru_cache(maxsize=1)
def _edge_kernel():
    """The 50 % edges of one run: how far the samples beside it stay at half its level (at most w), and its own first and last sample there (-1: none)."""
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw float32 ps, int64 row, int64 s, int64 e, float32 med, float64 pk, int64 w, int64 N", "int64 left, int64 right, int64 first, int64 last", """
        const float* x = &ps[row * N];
        const float half = (float)(e - s >= 3 ? 0.5 * (double)med : 0.5 * pk);
        const long long ml = w < s ? w : s, mr = w < N - e ? w : N - e, L = e - s;
        long long j = 0;
        while (j < ml && x[s - 1 - j] >= half) j++;
        left = j;
        for (j = 0; j < mr && x[e + j] >= half; j++) {}
        right = j;
        for (j = 0; j < L && !(x[s + j] >= half); j++) {}
        first = j < L ? j : -1;
        for (j = 0; j < L && !(x[e - 1 - j] >= half); j++) {}
        last = j < L ? j : -1;""", "nacw_run_edges")


def _runs_stage_device(ps, nl, w, min_margin_db, peak_margin_db):
    """_runs_stage on CuPy (phase 13S): the samples are read there, and so are the runs that pass both
    thresholds picked; those are few, and their table is a host table from there on: one kernel launch costs what NumPy needs for all of it, and this step made some sixty."""
    import cupy as cp
    B, N = ps.shape
    nl = to_host(nl)
    if (nl > 0).all():
        p995, p20 = to_host(top_percentiles(ps, None, (99.5,))[0]), np.zeros(B, dtype=np.float32)
    else:
        p20, p995 = (to_host(v).astype(np.float32) for v in row_percentiles(ps, (20, 99.5)))
    thr_db, thr_lin, off_lin, peak_lin = _levels(p20, p995, nl, min_margin_db, peak_margin_db, np)
    rl = runs(ps > cp.asarray(_f32_below(off_lin, np))[:, None])
    if rl.n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, np.zeros(0), thr_db
    mx = segment_max(ps, rl.row, rl.start, rl.end)               # of a noisy band there may be a million, of which a few hundred pass
    keep = cp.flatnonzero((mx > cp.asarray(_f32_below(thr_lin, np))[rl.row]) & (mx.astype(cp.float64) >= cp.asarray(peak_lin)[rl.row]))
    row, s, e, pk = (to_host(v[keep]) for v in (rl.row, rl.start, rl.end, mx))
    pk = pk.astype(np.float64)
    if row.size == 0:
        return row, s, e, pk, thr_db
    d = [cp.asarray(v) for v in (row, s, e)]
    med = segment_median_fast(ps, *d)
    ext_l, ext_r, f_off, l_off = (to_host(v) for v in _edge_kernel()(cp.ascontiguousarray(ps), *d, med, cp.asarray(pk), np.int64(w), np.int64(N)))
    return (row, *_moved_edges(s, e, ext_l, ext_r, f_off, l_off, np), pk, thr_db)


def _moved_edges(s, e, ext_l, ext_r, f_off, l_off, xp):
    """The legacy 50 % edges: out by the samples beside the run at half its level or more, else in to its first / last such sample."""
    first_ge = xp.where(f_off >= 0, s + f_off, e)
    last_ge = xp.where(l_off >= 0, e - 1 - l_off, -1)
    a = xp.where(ext_l > 0, s - ext_l, xp.where(first_ge < e, first_ge, e - 1))
    b_shrink = xp.where(last_ge >= a + 1, last_ge + 1, xp.where(a < s - 1, s, a + 1))
    return a, xp.where(ext_r > 0, e + ext_r, b_shrink)


def _merge_stage(row, a, b, pk, merge_gap, min_len):
    """The legacy merge (consecutive runs closer than the gap; `end = b` of the last run) and the length filter, on host tables: (row, a, b, peak)."""
    R = row.shape[0]
    if R:
        starts_group = np.ones(R, dtype=bool)
        starts_group[1:] = (row[1:] != row[:-1]) | ((a[1:] - b[:-1]) > merge_gap)
        first = np.flatnonzero(starts_group)
        last = np.append(first[1:] - 1, R - 1)
        row, a, b, pk = row[first], a[first], b[last], np.maximum.reduceat(pk, first)
    ok = (b - a) >= min_len
    return row[ok], a[ok], b[ok], pk[ok]


def _finish_scales(ps, merged: dict, masks, xp) -> dict:
    """{scale: (row, a, b, mean level dB, peak dB, duty, mask or None)} of the merged bursts of the scales that share the smoothed series `ps`: one
    pass over the samples for the mean levels of all of them."""
    B, N = ps.shape
    names = list(merged)
    n = [merged[k][0].shape[0] for k in names]
    row, a, b = (np.concatenate([merged[k][i] for k in names]) for i in range(3))
    if xp is np:                                           # scale by scale, as the reference adds
        total = np.concatenate([segment_sum(ps, *merged[k][:3]) for k in names])
    else:
        total = to_host(segment_sum(ps, xp.asarray(row), xp.asarray(a), xp.asarray(b)))
    mean_db = _db(total / np.maximum(b - a, 1), np)
    out, i = {}, 0
    for k, m in zip(names, n):
        r, ga, gb, pk = merged[k]
        on = runs_to_mask(xp.asarray(r), xp.asarray(ga), xp.asarray(gb), (B, N), xp) if k in masks else None
        # merged bursts are disjoint: duty = covered samples / N
        duty = np.bincount(r, weights=np.maximum(gb - ga, 0), minlength=B) / float(N) if on is None or xp is not np else on.mean(axis=1)
        out[k] = (r, ga, gb, mean_db[i: i + m], _db(pk, np), duty, on)
        i += m
    return out


@dataclass
class FlatBursts:
    """One scale's bursts as a flat host table, grouped by row: `flat` = (row, start_s, dur_s, mean_db, peak_db); duty and threshold per row; the mask."""

    flat: tuple
    duty: object
    thr_db: object
    on: object


def _pack(grow, ga, gb, mdb, pdb, thr_db, duty, on, B, fs, toff, bshape, max_bursts, padded, xp):
    # the same bursts flat, grouped by row (no padding): row, start_s, dur_s, mean_db, peak_db
    flat_ = (grow, round7(toff[grow] + ga / fs, np), round7((gb - ga) / fs, np), mdb, pdb)
    if not padded:
        return FlatBursts(flat_, duty, thr_db, on)
    cnt = np.bincount(grow, minlength=B).astype(np.int64)
    K = max_bursts if max_bursts is not None else (int(cnt.max()) if B else 0)
    A, cnt_k = pad_ragged(ga, grow, cnt, K, fill=-1)
    Bp, _ = pad_ragged(gb, grow, cnt, K, fill=-1)
    Mp, _ = pad_ragged(mdb, grow, cnt, K, fill=np.nan)
    Pp, _ = pad_ragged(pdb, grow, cnt, K, fill=np.nan)
    valid = A >= 0
    st = np.where(valid, round7(toff[:, None] + A / fs, np), np.nan)
    du = np.where(valid, round7((Bp - A) / fs, np), np.nan)
    U = lambda v: None if v is None else unflat(xp.asarray(v), bshape)  # noqa: E731
    out = Bursts(U(A), U(Bp), U(st), U(du), U(Mp), U(Pp), U(cnt_k), U(duty), U(thr_db), U(on), float(fs))
    out.flat = tuple(xp.asarray(v) for v in flat_)
    return out


def detect_burst_scales(p, fs: float, noise_lin, scales: dict, t_offset=0.0, masks=(), max_bursts: int | None = None,
                        max_samples: int = 1 << 25, padded: bool = True) -> ScaleResults:
    """`bursts.detect_bursts(p, fs, noise_lin, t_offset=t_offset, **params)` for every `{name: params}` in `scales`,
    sharing the cumulative sum, the smoothing, thresholds and run edges between scales that have them in common
    (see the module docstring). `masks` names the scales whose `on` mask is built (the others get `on=None`; their
    duty is exact all the same). Rows are processed in pieces of at most `max_samples` samples. `padded=False` gives the flat host tables only
    (FlatBursts), which is what stage 1 reads."""
    xp = xp_of(p)
    p2, bshape = flat(p)
    p2 = p2.astype(xp.float32, copy=False)
    B, N = p2.shape
    nl = per_row(noise_lin, B, xp)
    toff = to_host(per_row(t_offset, B, xp))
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
        for w in widths:
            merged = {name: _merge_stage(*staged[key][:4], gap, min_len) for name, (key, gap, min_len) in plan.items() if key[0] == w}
            for name, res in _finish_scales(smoothed[w], merged, masks, xp).items():
                parts[name].append((r0, res, staged[plan[name][0]][4]))
    out = ScaleResults()
    for name in scales:
        pl = parts[name]
        grow = np.concatenate([r[0] + r0 for r0, r, _ in pl])
        ga, gb, mdb, pdb, duty = (np.concatenate([r[i] for _, r, _ in pl]) for i in (1, 2, 3, 4, 5))
        on = (pl[0][1][6] if len(pl) == 1 else xp.concatenate([r[6] for _, r, _ in pl])) if name in masks else None
        out[name] = _pack(grow, ga, gb, mdb, pdb, np.concatenate([v for _, _, v in pl]), duty, on, B, fs, toff, bshape, max_bursts, padded, xp)
    out.stats = stats
    return out
