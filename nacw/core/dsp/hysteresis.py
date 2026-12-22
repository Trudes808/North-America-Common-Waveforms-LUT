"""Burst segments with hysteresis: a burst is a run above a LOW threshold that somewhere rises above the HIGH one.

`find_segments` (nacw.core.dsp.bursts, the legacy decoder rule) cuts at one threshold, the 10th-percentile floor +
8 dB. A packet whose smoothed power sits just under that line (on LE 1M advertising that is about 7-9 dB SNR) crosses
it only at its noise peaks: it is cut into fragments shorter than a sync word and lost, while at lower SNR the record
never crosses the line, is searched whole, and verifies again. Verification was therefore not monotonic in SNR (19 of
20 at 5 dB, 3 of 20 at 8 dB, 20 of 20 at 10 dB on bluetooth_le). With hysteresis the packet is kept from where it
rises above floor + low_db to where it falls below it, as soon as one point of it clears floor + high_db; noise alone
seldom clears the high line, so the burst count on air does not grow with spurious segments.

    st, en, cnt = find_segments_hysteresis(y, fs, smooth_s=4e-6, min_len_s=40e-6, high_db=8.0, low_db=3.0, gap_s=2e-6)

Same contract as find_segments: rows of `(..., N)`, `(start, end, count)` -1 padded; a row that never clears the high
line, that is on more than 90 % of the time, or that keeps no segment is one segment `[0, N)`.
"""
from __future__ import annotations

import numpy as np

from ..backend import xp_of
from ._util import flat, unflat
from .filters import smooth_box
from .segments import pad_ragged, row_percentiles, runs, segment_max


def find_segments_hysteresis(y, fs: float, smooth_s: float, min_len_s: float, high_db: float = 8.0, low_db: float = 3.0,
                             gap_s: float = 0.0, max_segments: int | None = None, power: bool = False):
    xp = xp_of(y)
    y2, bshape = flat(y)
    B, N = y2.shape
    p = y2.astype(xp.float32) if power else (xp.abs(y2) ** 2).astype(xp.float32)
    w = max(1, int(round(smooth_s * fs)))
    if w > 1:
        p = smooth_box(p, w, mode="constant")
    floor, p999 = (v.astype(xp.float64) for v in row_percentiles(p, (10, 99.9)))
    hi = (floor * 10 ** (high_db / 10)).astype(xp.float32)
    lo = (floor * 10 ** (low_db / 10)).astype(xp.float32)
    above = p > lo[:, None]
    whole = (p999 <= hi.astype(xp.float64)) | ((p > hi[:, None]).mean(axis=1) > 0.9)
    r = runs(above)
    row, s, e = r.row, r.start, r.end
    if row.shape[0]:
        keep = segment_max(p, row, s, e) > hi[row]
        if xp is np:
            row, s, e = row[keep], s[keep], e[keep]
        else:                                          # one read (the count), not one per array
            ki = xp.nonzero(keep)[0]
            row, s, e = row[ki], s[ki], e[ki]
    g = int(round(gap_s * fs))
    R = row.shape[0]
    if xp is not np:                                   # flags instead of compactions (bursts._segments_tail_device)
        from .bursts import _segments_tail_device
        head = xp.ones(R, dtype=bool)
        if R > 1:
            head[1:] = (row[1:] != row[:-1]) | ((s[1:] - e[:-1]) > g)
        gid = xp.cumsum(head.astype(xp.int64)) - 1
        last = xp.searchsorted(gid, gid, side="right") - 1
        A, E, c = _segments_tail_device(row, s, e, head, e[last], int(min_len_s * fs), whole, B, N, max_segments)
        return unflat(A, bshape), unflat(E, bshape), unflat(c, bshape)
    if R:
        start_group = xp.ones(R, dtype=bool)
        start_group[1:] = (row[1:] != row[:-1]) | ((s[1:] - e[:-1]) > g)
        first = xp.nonzero(start_group)[0]
        last = xp.concatenate([first[1:] - 1, xp.asarray([R - 1], dtype=first.dtype)])
        grow, ga, gb = row[first], s[first], e[last]
    else:
        grow = ga = gb = xp.zeros(0, dtype=xp.int64)
    ok = (gb - ga) >= int(min_len_s * fs)
    grow, ga, gb = grow[ok], ga[ok], gb[ok]
    cnt = xp.bincount(grow, minlength=B).astype(xp.int64) if grow.shape[0] else xp.zeros(B, dtype=xp.int64)
    whole = whole | (cnt == 0)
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
