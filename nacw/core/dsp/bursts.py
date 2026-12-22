"""Burst detection and burst timing statistics on a batch, without loops over bursts.

    b = detect_bursts(p, fs, noise_lin, smooth_s=4e-6, merge_gap_s=6e-6, min_len_s=2e-6, min_len_samples=4,
                      peak_margin_db=7.0)          # p: (B, N) power; noise_lin: scalar or (B,)
    b.start_s, b.dur_s, b.mean_db, b.peak_db       # (B, K), NaN padded; b.count (B,); b.on (B, N); b.duty (B,)
    b.row(i)                                       # the legacy [[start_s, dur_s, mean_db, peak_db], ...] of row i
    ts = timing_stats(b)                           # interval / gap histograms, PRI candidates, per duration class
    ts.row(i)                                      # the legacy timing_stats dict of row i

`detect_bursts` reproduces `measure_descriptors.detect_bursts` step for step: running-mean smoothing; noise
level (given, or the 20th percentile) and 99.5th percentile set the threshold; hysteresis 3 dB below it; runs
whose peak is below the peak margin are dropped; each run's edges move to the 50 % level of its median (up to
one smoothing window outward, then inward); runs closer than the merge gap join; short ones are dropped. The
legacy per-burst loops become: run-length encoding (`segments.runs`), per-run max and median (scatter max,
one global sort), edge moves by gathering at most one smoothing window beside every run and by per-run first /
last above-half positions, and gap merging as a cumulative sum over "starts a new burst" flags. The legacy
merge rule `merged.end = b` (not max) only ever compares consecutive runs, so it vectorises exactly.

Threshold arithmetic follows the legacy dtypes: float64 when the noise level is given, float32 when it comes
from the 20th percentile (NumPy keeps float32 scalars there). Start times and durations are rounded like the
legacy lists (`rint(x * 1e7) / 1e7`), mean and peak levels are not rounded (`row()` rounds them to 0.1 dB with
Python's round, as the legacy code does).

`find_segments` reproduces the decoders' simpler `decode_waveforms.find_bursts` (fixed margin over the 10th
percentile, gap bridging, whole-record fallbacks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ._util import flat, per_row, unflat
from .filters import smooth_box
from .peaks import select_greedy
from .segments import pad_ragged, row_percentiles, runs, runs_to_mask, segment_max, segment_median, segment_sum

_MAX_GATHER = 1 << 24          # elements of the run-edge gather done at once


def round7(x, xp):
    """NumPy's round(x, 7) (what the legacy burst lists hold)."""
    return xp.rint(x * 1e7) / 1e7


@dataclass
class Bursts:
    """Bursts of a batch, padded to K per row. Sample indices are of the input rows; times include t_offset."""

    a: object            # (..., K) int64 first sample, -1 padding
    b: object            # (..., K) int64 one past the last sample
    start_s: object      # (..., K) float64 legacy-rounded start time (NaN padding)
    dur_s: object        # (..., K) float64 legacy-rounded duration
    mean_db: object      # (..., K) float64 mean smoothed power (dB, unrounded)
    peak_db: object      # (..., K) float64 peak smoothed power (dB, unrounded)
    count: object        # (...,) int64
    duty: object         # (...,) float64 fraction of samples inside bursts
    thr_db: object       # (...,) float64 on-threshold
    on: object           # (..., N) bool, the burst mask
    fs: float = 0.0

    @property
    def power(self):
        """Mean power of every burst in dB (the legacy third column); alias of mean_db."""
        return self.mean_db

    def row(self, i) -> list[list[float]]:
        """The legacy list `[[start_s, dur_s, mean_db, peak_db], ...]` of row i (host copy)."""
        n = int(to_host(self.count)[i])
        st, du = to_host(self.start_s)[i], to_host(self.dur_s)[i]
        mn, pk = to_host(self.mean_db)[i], to_host(self.peak_db)[i]
        return [[float(st[k]), float(du[k]), round(float(mn[k]), 1), round(float(pk[k]), 1)] for k in range(n)]


def _db(x, xp):
    return 10.0 * xp.log10(xp.maximum(x, 1e-30))


def _f32_below(t, xp):
    """The largest float32 <= t (float64 t), so that `v32 > t` <=> `v32 > _f32_below(t)` for float32 v."""
    t32 = t.astype(xp.float32)
    return xp.where(t32.astype(xp.float64) > t, xp.nextafter(t32, xp.float32(-np.inf)), t32)


def _streak(ps, row, origin, direction: int, n_max, half, xp):
    """Number of consecutive samples ps[row, origin + direction * j], j = 0, 1, ..., that are >= half, capped at
    n_max (per run). Gathers at most max(n_max) samples per run, in pieces of _MAX_GATHER elements."""
    R = row.shape[0]
    N = ps.shape[1]
    out = xp.zeros(R, dtype=xp.int64)
    if R == 0:
        return out
    wmax = int(n_max.max())
    if wmax <= 0:
        return out
    step = max(1, _MAX_GATHER // wmax)
    j = xp.arange(wmax, dtype=xp.int64)[None, :]
    for s0 in range(0, R, step):
        sl = slice(s0, s0 + step)
        pos = origin[sl, None] + direction * j
        inb = j < n_max[sl, None]
        v = ps[row[sl, None], xp.clip(pos, 0, N - 1)]
        ok = inb & (v >= half[sl, None])
        out[sl] = xp.where(~ok, j, wmax).min(axis=1)          # first False: length of the leading True run
    return out


def _first_in_runs(ps, row, s, e, half, from_end: bool, xp):
    """Offset (from the run start, or back from the run end) of the first sample >= half inside every run, -1
    when there is none. Gathers a window of 64 samples per run, then 4x wider windows for the few runs not
    resolved yet, so memory stays O(runs x window) instead of O(samples)."""
    R = row.shape[0]
    N = ps.shape[1]
    res = xp.full(R, -1, dtype=xp.int64)
    todo = xp.arange(R, dtype=xp.int64)
    W = 64
    L_all = e - s
    while todo.shape[0]:
        L = L_all[todo]
        Wn = min(W, int(L.max()))
        step = max(1, _MAX_GATHER // max(Wn, 1))
        j = xp.arange(Wn, dtype=xp.int64)[None, :]
        done = xp.zeros(todo.shape[0], dtype=bool)
        for s0 in range(0, todo.shape[0], step):
            t = todo[s0: s0 + step]
            pos = (e[t, None] - 1 - j) if from_end else (s[t, None] + j)
            v = ps[row[t, None], xp.clip(pos, 0, N - 1)]
            ok = (j < L_all[t, None]) & (v >= half[t, None])
            anyok = ok.any(axis=1)
            first = xp.argmax(ok, axis=1)
            res[t[anyok]] = first[anyok]
            done[s0: s0 + step] = anyok | (Wn >= L_all[t])
        todo = todo[~done]
        W *= 4
    return res


def _detect_rows(p2, fs, nl, w, merge_gap, min_len, min_margin_db, peak_margin_db, xp):
    """detect_bursts on a (B, N) chunk. Returns flat bursts (row, a, b, mean_db, peak_db) and per-row thr_db,
    duty and the burst mask."""
    B, N = p2.shape
    ps = smooth_box(p2, w, mode="nearest") if w > 1 else p2

    # ---- thresholds (legacy dtypes: float64 with a given noise level, float32 from the percentile)
    p20, p995 = (v.astype(xp.float32) for v in row_percentiles(ps, (20, 99.5)))
    p99_db32 = (xp.float32(10.0) * xp.log10(xp.maximum(p995, xp.float32(1e-30)))).astype(xp.float32)
    given = nl > 0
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

    # ---- hysteresis: runs above the low threshold that contain a sample above the high one, i.e. whose
    #      maximum is above it (the same maximum is the run's peak below)
    above_low = ps > _f32_below(off_lin, xp)[:, None]
    rl = runs(above_low)
    del above_low
    mx = segment_max(ps, rl.row, rl.start, rl.end)
    keep = mx > _f32_below(thr_lin, xp)[rl.row]
    row, s, e = rl.row[keep], rl.start[keep], rl.end[keep]

    # ---- peak filter (float32 maxima against the legacy-dtype threshold)
    pk = mx[keep].astype(xp.float64)
    okp = pk >= peak_lin[row]
    row, s, e, pk = row[okp], s[okp], e[okp], pk[okp]

    # ---- 50 % edges: out by up to one smoothing window, else in to the first / last sample above half
    L = e - s
    med = segment_median(ps, row, s, e).astype(xp.float64)
    half = xp.where(L >= 3, 0.5 * med, 0.5 * pk).astype(xp.float32)       # exact: halves of float32 values
    ext_l = _streak(ps, row, s - 1, -1, xp.minimum(w, s), half, xp)
    ext_r = _streak(ps, row, e, +1, xp.minimum(w, N - e), half, xp)
    f_off = _first_in_runs(ps, row, s, e, half, False, xp)
    l_off = _first_in_runs(ps, row, s, e, half, True, xp)
    first_ge = xp.where(f_off >= 0, s + f_off, e)
    last_ge = xp.where(l_off >= 0, e - 1 - l_off, -1)
    a = xp.where(ext_l > 0, s - ext_l, xp.where(first_ge < e, first_ge, e - 1))
    b_shrink = xp.where(last_ge >= a + 1, last_ge + 1, xp.where(a < s - 1, s, a + 1))
    b = xp.where(ext_r > 0, e + ext_r, b_shrink)

    # ---- merge runs closer than the gap (consecutive runs of a row; the legacy rule compares each run with
    #      the end of the run just before it), drop short bursts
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
    on = runs_to_mask(grow, ga, gb, (B, N), xp)
    duty = on.mean(axis=1)
    return grow, ga, gb, _db(mean_lin, xp), _db(gpk, xp), thr_db, duty, on


def detect_bursts(p, fs: float, noise_lin, smooth_s: float, merge_gap_s: float, min_len_s: float, t_offset=0.0,
                  min_margin_db: float = 6.0, min_len_samples: int = 1, peak_margin_db: float = 0.0,
                  max_bursts: int | None = None, max_samples: int = 1 << 25) -> Bursts:
    """On/off segmentation of every row of a power series `(..., N)` against its noise level (see the module
    docstring). `noise_lin` (linear power per sample, <= 0 for "use the 20th percentile") and `t_offset` may be
    per-row. `max_bursts` fixes K (longer rows are truncated); None sizes K from the data. Rows are processed in
    pieces of at most `max_samples` samples to bound device memory."""
    xp = xp_of(p)
    p2, bshape = flat(p)
    p2 = p2.astype(xp.float32, copy=False)
    B, N = p2.shape
    w = max(1, int(round(smooth_s * fs)))
    nl = per_row(noise_lin, B, xp)
    toff = per_row(t_offset, B, xp)
    gap = int(round(merge_gap_s * fs))
    min_len = max(int(min_len_samples), int(round(min_len_s * fs)))
    step = max(1, int(max_samples // max(N, 1)))
    parts = []
    for r0 in range(0, B, step):
        res = _detect_rows(p2[r0: r0 + step], fs, nl[r0: r0 + step], w, gap, min_len, min_margin_db, peak_margin_db, xp)
        parts.append((r0,) + res)
    if len(parts) == 1:
        _, grow, ga, gb, mdb, pdb, thr_db, duty, on = parts[0]
    else:
        grow = xp.concatenate([pt[1] + pt[0] for pt in parts])
        ga, gb, mdb, pdb = (xp.concatenate([pt[i] for pt in parts]) for i in (2, 3, 4, 5))
        thr_db, duty, on = (xp.concatenate([pt[i] for pt in parts]) for i in (6, 7, 8))
    cnt = xp.bincount(grow, minlength=B).astype(xp.int64) if grow.shape[0] else xp.zeros(B, dtype=xp.int64)
    K = max_bursts if max_bursts is not None else (int(cnt.max()) if B else 0)     # one host sync
    A, cnt_k = pad_ragged(ga, grow, cnt, K, fill=-1)
    Bp, _ = pad_ragged(gb, grow, cnt, K, fill=-1)
    Mp, _ = pad_ragged(mdb, grow, cnt, K, fill=np.nan)
    Pp, _ = pad_ragged(pdb, grow, cnt, K, fill=np.nan)
    valid = A >= 0
    st = xp.where(valid, round7(toff[:, None] + A / fs, xp), np.nan)
    du = xp.where(valid, round7((Bp - A) / fs, xp), np.nan)
    U = lambda v: unflat(v, bshape)  # noqa: E731
    return Bursts(U(A), U(Bp), U(st), U(du), U(Mp), U(Pp), U(cnt_k), U(duty), U(thr_db), U(on), float(fs))


# ------------------------------------------------------------------------------------------------ decoder segments
def _segments_tail_device(row, s, e, head, gend, min_len: int, whole, B: int, N: int, max_segments):
    """The end of `find_segments` / `find_segments_hysteresis` on CuPy without reading back: runs (R,) in row-major
    order, `head` marks the first run of every gap-bridged group and `gend` its end; groups shorter than min_len are
    dropped, a row left without one (or `whole`) is the one segment [0, N); padded with -1 to K (max_segments, or the
    largest count: one read). Equal to the host code's result (tests)."""
    import cupy as xp
    ga, gb = s, gend
    valid = head & ((gb - ga) >= min_len)
    cvx = xp.concatenate([xp.zeros(1, dtype=xp.int64), xp.cumsum(valid.astype(xp.int64))])
    bnd = xp.searchsorted(row, xp.arange(B + 1, dtype=xp.int64))          # runs of row b: bnd[b] .. bnd[b + 1]
    cnt = cvx[bnd[1:]] - cvx[bnd[:-1]]
    whole = whole | (cnt == 0)
    count = xp.where(whole, 1, cnt).astype(xp.int64)
    K = int(max_segments) if max_segments is not None else (int(count.max()) if B else 0)
    A = xp.full((B, K + 1), -1, dtype=xp.int64)
    E = xp.full((B, K + 1), -1, dtype=xp.int64)
    if row.shape[0]:
        pos = cvx[:-1] - cvx[bnd[row]]                                     # valid groups before this one in its row
        keep = valid & ~whole[row] & (pos < K)
        tgt = xp.where(keep, pos, K)
        A[row, tgt] = ga
        E[row, tgt] = gb
    if K:
        A[:, 0] = xp.where(whole, 0, A[:, 0])
        E[:, 0] = xp.where(whole, N, E[:, 0])
    return A[:, :K], E[:, :K], xp.minimum(count, K)


def find_segments(y, fs: float, smooth_s: float, min_len_s: float, margin_db: float = 8.0, gap_s: float = 0.0,
                  max_segments: int | None = None, power: bool = False):
    """`decode_waveforms.find_bursts` on every row of `(..., N)` y (IQ or a real amplitude, squared like the
    legacy code; `power=True` takes y as power already): on-segments
    `[start, end)` against the 10th-percentile floor plus `margin_db`, gaps shorter than `gap_s` bridged,
    segments shorter than `min_len_s` dropped; a row whose envelope never clears the threshold, that is on more
    than 90 % of the time, or that keeps no segment is one segment `[0, N)`. Returns `(start (..., K),
    end (..., K), count (...))`, -1 padded."""
    xp = xp_of(y)
    y2, bshape = flat(y)
    B, N = y2.shape
    p = y2.astype(xp.float32) if power else (xp.abs(y2) ** 2).astype(xp.float32)
    w = max(1, int(round(smooth_s * fs)))
    if w > 1:
        p = smooth_box(p, w, mode="constant")
    floor, p999 = (v.astype(xp.float64) for v in row_percentiles(p, (10, 99.9)))
    thr = floor * 10 ** (margin_db / 10)
    on = p > thr[:, None].astype(xp.float32)
    whole = (p999 <= thr) | (on.mean(axis=1) > 0.9)
    r = runs(on)
    row, s, e = r.row, r.start, r.end
    g = int(round(gap_s * fs))
    R = row.shape[0]
    if xp is not np:                       # the same rule with flags instead of compactions: no read beyond runs()
        head = xp.ones(R, dtype=bool)
        partial = xp.zeros(R, dtype=bool)
        if R > 1:
            newrow = row[1:] != row[:-1]
            if g > 0:
                near = ((s[1:] - e[:-1]) <= g - 1) & ~newrow
                head[1:] = newrow | ~(near & (s[1:] + g <= N))
                partial[:-1] = near & (s[1:] + g > N)
            else:
                head[1:] = xp.ones(R - 1, dtype=bool)
        gid = xp.cumsum(head.astype(xp.int64)) - 1
        last = xp.searchsorted(gid, gid, side="right") - 1                  # last run of each run's group
        gend = xp.where(partial[last], xp.maximum(e[last], N - g), e[last])
        A, E, c = _segments_tail_device(row, s, e, head, gend, int(min_len_s * fs), whole, B, N, max_segments)
        return unflat(A, bshape), unflat(E, bshape), unflat(c, bshape)
    if R:
        newrow = xp.ones(R, dtype=bool)
        newrow[1:] = row[1:] != row[:-1]
        bridged = xp.zeros(R, dtype=bool)
        partial = xp.zeros(R, dtype=bool)            # run r's look-ahead sees run r + 1 but hits the record end
        if g > 0:
            near = ((s[1:] - e[:-1]) <= g - 1) & ~newrow[1:]
            bridged[1:] = near & (s[1:] + g <= N)
            partial[:-1] = near & (s[1:] + g > N)
        starts_group = newrow | ~bridged
        first = xp.nonzero(starts_group)[0]
        last = xp.concatenate([first[1:] - 1, xp.asarray([R - 1], dtype=first.dtype)])
        # the legacy scan walks into the gap until its look-ahead window reaches the end: it stops at N - g
        gend = xp.where(partial[last], xp.maximum(e[last], N - g), e[last])
        grow, ga, gb = row[first], s[first], gend
    else:
        grow = ga = gb = xp.zeros(0, dtype=xp.int64)
    min_len = int(min_len_s * fs)
    ok = (gb - ga) >= min_len
    grow, ga, gb = grow[ok], ga[ok], gb[ok]
    cnt = xp.bincount(grow, minlength=B).astype(xp.int64) if grow.shape[0] else xp.zeros(B, dtype=xp.int64)
    whole = whole | (cnt == 0)
    # whole-record rows: one segment [0, N)
    keep = ~whole[grow] if grow.shape[0] else xp.zeros(0, dtype=bool)
    wr = xp.nonzero(whole)[0].astype(xp.int64)
    grow = xp.concatenate([grow[keep], wr])
    ga = xp.concatenate([ga[keep], xp.zeros_like(wr)])
    gb = xp.concatenate([gb[keep], xp.full_like(wr, N)])
    order = xp.argsort(grow * (N + 1) + ga, kind="stable")
    grow, ga, gb = grow[order], ga[order], gb[order]
    cnt = xp.bincount(grow, minlength=B).astype(xp.int64)
    A, c = pad_ragged(ga, grow, cnt, max_segments, fill=-1)
    E, _ = pad_ragged(gb, grow, cnt, max_segments, fill=-1)
    return unflat(A, bshape), unflat(E, bshape), unflat(c, bshape)


# ------------------------------------------------------------------------------------------------ timing statistics
def _log_edges(lo: float, hi: float, per_decade: int) -> np.ndarray:
    return np.logspace(math.log10(lo), math.log10(hi), int(per_decade * math.log10(hi / lo)) + 1)


def log_hist_peaks(v, valid, lo: float, hi: float, n_ref, per_decade: int = 60, min_count: int = 3,
                   min_share: float = 0.03, max_peaks: int = 6, tie: str = "higher"):
    """The legacy `_log_hist_peaks` on every row of `(B, M)` values `v` (entries where `valid`): peaks of a
    log-spaced histogram, strongest first, at least 3 bins apart, each with the median of the values in its
    3-bin window. Returns `(value, count, share)` arrays `(B, max_peaks)` (NaN / 0 padding) and the number of
    peaks (B,). Among bins with equal counts the higher bin is taken first (the legacy order there follows
    NumPy's unstable argsort). `tie="legacy"` reproduces that order exactly: the histograms (small) are copied
    to the host and ranked by `np.argsort(h)[::-1]` row by row, as the legacy code ranks them."""
    xp = xp_of(v)
    B, M = v.shape
    if M == 0:                                       # no values in any row (e.g. one-burst duration classes)
        return (xp.full((B, max_peaks), np.nan), xp.zeros((B, max_peaks), dtype=xp.int64),
                xp.full((B, max_peaks), np.nan), xp.zeros(B, dtype=xp.int64))
    edges_h = _log_edges(lo, hi, per_decade)
    edges = xp.asarray(edges_h) if xp is not np else edges_h
    nb = len(edges_h) - 1
    sel = valid & (v > lo) & (v < hi)
    nsel = sel.sum(axis=1)
    n_ref = per_row(n_ref, B, xp)
    # bins: [e_i, e_i+1), last bin closed, values outside the edges dropped (np.histogram)
    idx = xp.searchsorted(edges, v, side="right") - 1
    idx = xp.where(v == edges[-1], nb - 1, idx)
    inh = sel & (idx >= 0) & (idx < nb)
    flat_idx = (xp.arange(B, dtype=xp.int64)[:, None] * nb + idx)[inh]
    h = xp.bincount(flat_idx, minlength=B * nb).reshape(B, nb) if flat_idx.shape[0] else xp.zeros((B, nb), dtype=xp.int64)
    need = xp.maximum(min_count, (min_share * n_ref).astype(xp.int64))
    cand = (h >= need[:, None]) & (nsel >= min_count)[:, None]
    if tie == "legacy":
        hh = to_host(h)
        order = np.argsort(hh, axis=1)[:, ::-1]                 # the legacy ranking, row by row
        prio = np.empty(hh.shape, dtype=np.float64)
        np.put_along_axis(prio, order, np.broadcast_to(np.arange(nb, 0, -1, dtype=np.float64), hh.shape), axis=1)
        pk, npk = select_greedy(prio if xp is np else xp.asarray(prio), cand, max_peaks, sep=3.0, tie="last")
    else:
        pk, npk = select_greedy(h.astype(xp.float64), cand, max_peaks, sep=3.0, tie="last")
    okp = pk >= 0
    pkc = xp.maximum(pk, 0)
    cnt = xp.where(okp, xp.take_along_axis(h, pkc, axis=1), 0)
    # value: median of the selected values in [edges[i-1], edges[min(i+2, nb)])
    vs = xp.sort(xp.where(sel, v, np.inf), axis=1)
    e_lo = edges[xp.maximum(pkc - 1, 0)]
    e_hi = edges[xp.minimum(pkc + 2, nb)]
    n_lo = (vs[:, :, None] < e_lo[:, None, :]).sum(axis=1)
    n_hi = (vs[:, :, None] < e_hi[:, None, :]).sum(axis=1)
    m = n_hi - n_lo
    i1 = xp.clip(n_lo + (m - 1) // 2, 0, max(M - 1, 0))
    i2 = xp.clip(n_lo + m // 2, 0, max(M - 1, 0))
    med = (xp.take_along_axis(vs, i1, axis=1) + xp.take_along_axis(vs, i2, axis=1)) / 2
    value = xp.where(m > 0, med, edges[pkc])
    value = xp.where(okp, value, np.nan)
    share = xp.where(okp, xp.rint(cnt / xp.maximum(n_ref, 1)[:, None] * 1e3) / 1e3, np.nan)
    return value, cnt, share, npk


def _ragged_percentile(sorted_v, n, q: float, xp):
    """np.percentile (method "linear") of the first n[b] entries of every sorted row, with NumPy's arithmetic:
    index (n - 1) * (q / 100), weight = index - floor(index), and `_lerp`'s two-sided formula."""
    vi = (n - 1).astype(xp.float64) * (q / 100.0)
    prev = xp.floor(vi)
    top = vi >= (n - 1).astype(xp.float64)
    lo = xp.where(top, n - 1, prev.astype(xp.int64))
    hi = xp.where(top, n - 1, prev.astype(xp.int64) + 1)
    lo = xp.clip(lo, 0, None)
    hi = xp.clip(hi, 0, None)
    a = xp.take_along_axis(sorted_v, lo[:, None], axis=1)[:, 0]
    b = xp.take_along_axis(sorted_v, hi[:, None], axis=1)[:, 0]
    a = xp.where(n > 0, a, 0.0)                     # empty rows hold +inf padding
    b = xp.where(n > 0, b, 0.0)
    t = vi - prev
    d = b - a
    out = xp.where(t >= 0.5, b - d * (1 - t), a + d * t)
    out = xp.where(top, a, out)
    return xp.where(n > 0, out, np.nan)


def _lag_diffs(st, n, max_k: int, xp):
    """starts[k:] - starts[:-k] for k = 1 .. min(max_k, n) - 1 of every row, concatenated: (B, M) values and a
    validity mask."""
    B, K = st.shape
    vals, oks = [], []
    j = xp.arange(K, dtype=xp.int64)[None, :]
    for k in range(1, min(max_k, K)):
        d = xp.zeros((B, K), dtype=xp.float64)
        d[:, : K - k] = st[:, k:] - st[:, : K - k]
        ok = (j + k < n[:, None]) & (k < xp.minimum(max_k, n))[:, None]
        vals.append(d)
        oks.append(ok)
    if not vals:
        return xp.zeros((B, 0)), xp.zeros((B, 0), dtype=bool)
    return xp.concatenate(vals, axis=1), xp.concatenate(oks, axis=1)


@dataclass
class TimingStats:
    """Batched `timing_stats`. Histogram-peak fields are dicts of (B, P) arrays: value, count, share (+ dur, n for
    the per-duration-class peaks) and a peak count per row."""

    n: object
    dur: dict = field(default_factory=dict)          # p10, p50, p90, min, max: (B,)
    pri: dict = field(default_factory=dict)
    pri_multi: dict = field(default_factory=dict)
    gap: dict = field(default_factory=dict)
    pri_by_dur: dict = field(default_factory=dict)

    @staticmethod
    def _peaks(d, i):
        k = int(to_host(d["k"])[i])
        out = []
        for j in range(k):
            r = {"value": float(to_host(d["value"])[i, j]), "count": int(to_host(d["count"])[i, j]),
                 "share": float(to_host(d["share"])[i, j])}
            if "dur" in d:
                r = {"dur": float(to_host(d["dur"])[i, j]), "n": int(to_host(d["n"])[i, j]), **r}
            out.append(r)
        return out

    def row(self, i) -> dict:
        """The legacy timing_stats dict of row i (host copy)."""
        n = int(to_host(self.n)[i])
        out = {"n": n}
        if n == 0:
            return out
        for key in ("p10", "p50", "p90"):
            out[f"dur_{key}"] = float(to_host(self.dur[key])[i])
        out["dur_min"], out["dur_max"] = float(to_host(self.dur["min"])[i]), float(to_host(self.dur["max"])[i])
        if n >= 3:
            out["pri"] = self._peaks(self.pri, i)
            out["pri_multi"] = self._peaks(self.pri_multi, i)
            out["gap"] = self._peaks(self.gap, i)
            out["pri_by_dur"] = self._peaks(self.pri_by_dur, i)
        return out


def timing_stats(bursts=None, start_s=None, dur_s=None, count=None, n_ref=None, max_lag: float = 0.5,
                 tie: str = "higher") -> TimingStats:
    """`measure_descriptors.timing_stats` on every row: burst-length percentiles; peaks of the consecutive
    start-to-start intervals (pri), of the intervals to up to 29 later bursts (pri_multi), of the end-to-start
    gaps (gap), and of the intervals within each burst-duration class (pri_by_dur: a beacon among random
    packets). Takes a `Bursts` or padded `start_s`, `dur_s`, `count`. `tie="legacy"` ranks histogram bins with equal
    counts in the legacy (NumPy argsort) order, see `log_hist_peaks`."""
    if bursts is not None:
        start_s, dur_s, count = bursts.start_s, bursts.dur_s, bursts.count
    xp = xp_of(start_s)
    st, bshape = flat(start_s)
    du, _ = flat(dur_s)
    n = count.reshape(-1).astype(xp.int64)
    B, K = st.shape
    st = st.astype(xp.float64)
    du = du.astype(xp.float64)
    j = xp.arange(K, dtype=xp.int64)[None, :]
    valid = j < n[:, None]
    nref = n.astype(xp.float64) if n_ref is None else per_row(n_ref, B, xp)
    if K == 0:                                       # no row has a burst: pad to one column
        st = xp.full((B, 1), np.nan)
        du = xp.full((B, 1), np.nan)
        K = 1
        j = xp.arange(K, dtype=xp.int64)[None, :]
        valid = j < n[:, None]
    ts = TimingStats(n=unflat(n, bshape))
    ds = xp.sort(xp.where(valid, du, np.inf), axis=1)
    for q in (10, 50, 90):
        ts.dur[f"p{q}"] = _ragged_percentile(ds, n, q, xp)
    ts.dur["min"] = xp.where(n > 0, ds[:, 0] if K else np.nan, np.nan)
    ts.dur["max"] = xp.where(n > 0, xp.take_along_axis(ds, xp.maximum(n - 1, 0)[:, None], axis=1)[:, 0] if K else np.nan, np.nan)
    ge3 = n >= 3

    def pack(value, cnt, share, k, extra=None):
        d = {"value": value, "count": cnt, "share": share, "k": xp.where(ge3, k, 0)}
        if extra:
            d.update(extra)
        return d

    if K >= 2:
        d1 = xp.zeros((B, K - 1), dtype=xp.float64) if K > 1 else xp.zeros((B, 0))
        d1[:] = st[:, 1:] - st[:, :-1]
        ok1 = (j[:, 1:] < n[:, None]) & ge3[:, None]
        ts.pri = pack(*log_hist_peaks(d1, ok1, 2e-7, max_lag, nref, tie=tie))
        dm, okm = _lag_diffs(st, n, 30, xp)
        okm &= ge3[:, None]
        n_multi = okm.sum(axis=1)
        ts.pri_multi = pack(*log_hist_peaks(dm, okm, 2e-7, max_lag, n_multi, min_share=0.02, tie=tie))
        ends = st + du
        gaps = st[:, 1:] - ends[:, :-1]
        okg = ok1 & (gaps > 0)
        ts.gap = pack(*log_hist_peaks(gaps, okg, 2e-7, max_lag, nref, min_count=3, tie=tie))
        ts.pri_by_dur = _pri_by_dur(st, du, n, ge3, max_lag, xp, tie)
    else:
        empty = {"value": xp.zeros((B, 0)), "count": xp.zeros((B, 0), dtype=xp.int64), "share": xp.zeros((B, 0)), "k": xp.zeros(B, dtype=xp.int64)}
        ts.pri = ts.pri_multi = ts.gap = dict(empty)
        ts.pri_by_dur = dict(empty, dur=xp.zeros((B, 0)), n=xp.zeros((B, 0), dtype=xp.int64))
    for key in ("pri", "pri_multi", "gap", "pri_by_dur"):
        d = getattr(ts, key)
        setattr(ts, key, {k: unflat(v, bshape) for k, v in d.items()})
    ts.dur = {k: unflat(v, bshape) for k, v in ts.dur.items()}
    return ts


def _pri_by_dur(st, du, n, ge3, max_lag, xp, tie: str = "higher"):
    """Duration classes (sorted durations, a new class when a duration exceeds 1.3x the first of the current
    class), then interval peaks within every class of >= 4 bursts; top 8 by count."""
    B, K = st.shape
    j = xp.arange(K, dtype=xp.int64)[None, :]
    valid = j < n[:, None]
    order = xp.argsort(xp.where(valid, du, np.inf), axis=1, kind="stable")
    ds = xp.take_along_axis(xp.where(valid, du, np.inf), order, axis=1)
    # class starts by chaining: next start = first sorted index with ds > 1.3 * ds[current start]
    is_start = xp.zeros((B, K), dtype=bool)
    cur = xp.zeros(B, dtype=xp.int64)
    active = n > 0
    rows = xp.arange(B)
    for _ in range(K):
        if not bool(active.any()):
            break
        is_start[rows[active], cur[active]] = True
        ref = ds[rows, xp.minimum(cur, K - 1)]
        nxt = (ds <= (1.3 * ref)[:, None]).sum(axis=1)
        active = active & (nxt < n)
        cur = xp.where(active, nxt, cur)
    cls_sorted = xp.cumsum(is_start, axis=1) - 1
    cls = xp.empty_like(cls_sorted)
    xp.put_along_axis(cls, order, cls_sorted, axis=1)
    cls = xp.where(valid, cls, -1)
    C = int(cls.max()) + 1 if K else 0
    P = 2
    if C <= 0:
        z = xp.zeros((B, 0))
        return {"value": z, "count": xp.zeros((B, 0), dtype=xp.int64), "share": z, "k": xp.zeros(B, dtype=xp.int64),
                "dur": z, "n": xp.zeros((B, 0), dtype=xp.int64)}
    # members of every (row, class) in time order
    key = xp.where(valid, cls * K + j, C * K + j)
    o2 = xp.argsort(key, axis=1, kind="stable")
    cls_o = xp.take_along_axis(cls, o2, axis=1)
    st_o = xp.take_along_axis(st, o2, axis=1)
    vrow = (xp.arange(B, dtype=xp.int64)[:, None] * C + cls_o)[cls_o >= 0]
    vst = st_o[cls_o >= 0]
    csize = xp.bincount(vrow, minlength=B * C).astype(xp.int64)
    Sv, _ = pad_ragged(vst, vrow, csize, fill=np.nan)                       # (B*C, Kc)
    dd, okd = _lag_diffs(Sv, csize, 8, xp)
    okd &= (csize >= 4)[:, None] & xp.repeat(ge3, C)[:, None]
    value, cnt, share, k = log_hist_peaks(dd, okd, 1e-4, max_lag, csize, min_count=3, min_share=0.3, max_peaks=P, tie=tie)
    # class median duration: middle of the class's block of sorted durations
    first = xp.argmax(is_start[:, None, :] & (cls_sorted[:, None, :] == xp.arange(C)[None, :, None]), axis=2)  # (B, C)
    cs = csize.reshape(B, C)
    i1 = xp.clip(first + (cs - 1) // 2, 0, K - 1)
    i2 = xp.clip(first + cs // 2, 0, K - 1)
    dmed = (xp.take_along_axis(ds, i1, axis=1) + xp.take_along_axis(ds, i2, axis=1)) / 2
    # gather (row, class, peak) entries, stable sort by -count, top 8
    value = value.reshape(B, C * P)
    cnt = cnt.reshape(B, C * P)
    share = share.reshape(B, C * P)
    okp = (xp.arange(P)[None, None, :] < k.reshape(B, C)[:, :, None]).reshape(B, C * P)
    durx = xp.repeat(dmed, P, axis=1)
    nx = xp.repeat(cs, P, axis=1)
    sortkey = xp.where(okp, -cnt, 1)
    o3 = xp.argsort(sortkey, axis=1, kind="stable")[:, :8]
    take = lambda a: xp.take_along_axis(a, o3, axis=1)  # noqa: E731
    kk = xp.minimum(okp.sum(axis=1), 8)
    return {"value": take(value), "count": take(cnt), "share": take(share), "k": xp.where(ge3, kk, 0),
            "dur": take(durx), "n": take(nx)}
