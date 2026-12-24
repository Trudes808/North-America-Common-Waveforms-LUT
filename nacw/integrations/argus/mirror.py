"""The receiver's image, asked of frequency-mode snippets (phase 18I): images.compare where only cut-outs of the band were delivered.

pipeline.images decides from the spectrum X of the whole band whether what lies at -f is the mirrored copy of what lies at +f: X(-k) = a conj(X(k)). It needs X at two
places only, and each was delivered if both were detected, as a snippet of its own: mixed by its own offset, low-passed, decimated by its own factor, begun at its own
sample. All four are known (stream.Snip), so each snippet's spectrum is computed on the band's own bins (stream._czt: phase, start and pass band undone), under one
Hann window over one stretch of time, and the statistic is the same number as before, with the same thresholds:

    share = |sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2)

What differs is over which times and frequencies the sums run:

  * Both places, or nothing. Only frequencies of the channel that both sides hold, at least MIN_BAND of it, and only times at which both were on. What a neighbour
    folded into counts as not held (stream._decide); where that leaves no answer, the one snippet a side that holds most of the channel is read as it came. What
    folded in there is the copy of nothing: it lowers the share, so it can hide an image and never make one. Nothing the stream filled with noise is ever read.
  * The first instant is the first one both sides hold, inside the find: a detector's box may begin a row later than the packet. It holds MIN_BT independent
    values at least: two unrelated emissions reach the share of 0.5 by chance with 2^-(n - 1).
  * A find that goes on where nothing was delivered at the mirrored place has power there that is no copy of anything known: it counts against the image.

A place whose mirrored side was not delivered has no answer; the caller is told which (`missing`).
"""
from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.channelizer import CHUNK
from ...core.dsp.box_spectra import places as spread

TAB = 65                      # points of _czt's table of gains (stream.PTS)
PTS = 33                      # points across a channel at which it is decided what was delivered
MIN_BAND = 0.5                # of the channel, held at both places
MIN_BT = 32.0                 # independent values of a comparison, at least
_OF_TAB = np.rint(np.linspace(0, PTS - 1, TAB)).astype(int)
_ALL = np.ones(TAB, bool)
PLACES = 4                    # an emission that goes on is asked at so many stretches of at most CHUNK samples, as in pipeline.images


class Held:
    """What the stream's snippets hold: for a stretch of time and a band, which pieces of it came from which snippet."""

    def __init__(self, st, folded: bool = False):
        self.folded = folded                                       # read the snippets as they came, one a side
        rows = [(s, a, b, use) for s in st.snips if s.iq is not None for a, b, use in ([(0, s.n, np.ones(TAB, bool))] if folded else s.parts) if use.any()]
        self.rows = rows
        self.t0 = np.array([s.s0 + a * s.D for s, a, b, _ in rows], np.int64)
        self.t1 = np.array([s.s0 + b * s.D for s, a, b, _ in rows], np.int64)
        self.nu = np.array([s.nu for s, *_ in rows])
        self.half = np.array([s.half if s.fold is not None else 0.5 for s, *_ in rows])

    def near(self, n0: int, n1: int, f: np.ndarray) -> list[tuple]:
        """[(row, first sample, last + 1, which of the frequencies f it holds)]"""
        if not self.rows:
            return []
        mid, reach = 0.5 * (f[0] + f[-1]), 0.5 * abs(f[-1] - f[0])
        out = []
        for r in np.flatnonzero((self.t0 < n1) & (self.t1 > n0) & (np.abs((self.nu - mid + 0.5) % 1.0 - 0.5) < self.half + reach)):
            has = weights(self.rows[r][0], self.rows[r][3], f) > 0
            if has.any():
                out.append((int(r), max(int(self.t0[r]), n0), min(int(self.t1[r]), n1), has))
        if self.folded and out:
            out = [max(out, key=lambda x: (x[2] - x[1]) * int(x[3].sum()))]
        return out


def key_of(st) -> tuple:
    return st.stats["snippets"], st.stats["released"]


def weights(s, use, f: np.ndarray) -> np.ndarray:
    """The gain that undoes a snippet's low-pass at the frequencies f (cycles per sample); 0 where the snippet is not used."""
    if s.fold is None:                                             # the band as it came
        return np.ones(len(f))
    n = len(use)
    x = (f - s.nu + 0.5) % 1.0 - 0.5
    at = np.clip(np.rint((x / s.half + 1.0) * 0.5 * (n - 1)), 0, n - 1).astype(int)
    return np.where((np.abs(x) <= s.half) & use[at], s.eq[at], 0.0)


def stretches(own: list, other: list, n0: int, n1: int) -> tuple[list, list]:
    """([(first, last + 1, frequencies both hold)], [(first, last + 1, frequencies the find's own side holds)] where the other side does not)."""
    cuts = sorted({n0, n1, *(x for r in own + other for x in r[1:3])})
    both, alone = [], []
    least = MIN_BAND * PTS
    for a, b in zip(cuts, cuts[1:]):
        m, q = (np.any([r[3] for r in side if r[1] <= a and r[2] >= b] or [np.zeros(PTS, bool)], axis=0) for side in (own, other))
        for out, mask in ((both, m & q),) if (m & q).sum() >= least else ((alone, m),) if m.sum() >= least else ():
            if out and out[-1][1] == a and (out[-1][2] & mask).sum() >= least:
                out[-1] = (out[-1][0], b, out[-1][2] & mask)
            else:
                out.append((a, b, mask))
    return both, alone


def _spread(parts: list) -> list[tuple]:
    """At most PLACES pieces of at most CHUNK samples of these stretches, the longest first: [(first, length, frequencies, how much of the whole each stands for)]."""
    out = []
    for a, b, mask in sorted(parts, key=lambda p: p[0] - p[1])[:PLACES]:
        at, m = spread(a, b - a, CHUNK, PLACES)
        out += [(x, m, mask) for x in at]
    out = sorted(out, key=lambda p: -p[1])[:PLACES]
    scale = sum(b - a for a, b, _ in parts) / max(sum(m for _, m, _ in out), 1)
    return [(*p, scale) for p in out]


def compare(st, places: list[tuple], until: list | None = None, missing: set | None = None) -> list[tuple[float, float] | None]:
    """pipeline.images.compare for a SnippetStream `st`: for (t0, t1, offset, width) the power at fc + offset over that at fc - offset in dB, and the share of the power
    there that is the mirrored copy of the other side. `until`: the end of each find; the stretch asked about may move up to it. The indices of the places
    whose mirrored side was not delivered are added to `missing`."""
    if st._held_index is None or st._held_index[0] != key_of(st):
        st._held_index = (key_of(st), Held(st), Held(st, True))
    out: list = [None] * len(places)
    gone: set = set()
    _compare(st, st._held_index[1], places, range(len(places)), until, gone, out)
    if gone:
        again, gone = sorted(gone), set()
        _compare(st, st._held_index[2], places, again, until, gone, out)
    if missing is not None:
        missing |= gone
    return out


def _compare(st, h: Held, places: list, which, until: list | None, missing: set, out: list) -> None:
    jobs = []                                                      # (place, both sides?, first, length, frequencies, first bin of the find's side, bins, scale)
    for i in which:
        t0, t1, off, w = places[i]
        if not (abs(off) > 0.5 * w and abs(off) + 0.5 * w <= 0.5 * st.rate and t1 > t0):
            continue
        n0, n1 = int(math.ceil(t0 * st.rate)), int(t1 * st.rate)
        end = n1 if until is None else max(n1, int(until[i] * st.rate))
        f = (off + np.linspace(-0.5 * w, 0.5 * w, PTS)) / st.rate
        own = h.near(n0, end, f)
        both, alone = stretches(own, h.near(n0, end, -f), n0, end)
        least = lambda m: MIN_BT * st.rate / (w * m.mean())        # noqa: E731   samples
        good = [p for p in both if p[1] - p[0] >= least(p[2])]
        if not good:
            missing.add(i)
            continue
        if until is not None and end > n1:                         # one stretch as long as asked for, the first that is; else the longest
            a, b, m = next((p for p in good if p[1] - p[0] >= n1 - n0), None) or max(good, key=lambda p: p[1] - p[0])
            pieces = [(True, a, min(b - a, n1 - n0, CHUNK), m, 1.0)]
        else:
            pieces = [(True, *p) for p in _spread(good)] + [(False, *p) for p in _spread([p for p in alone if p[1] - p[0] >= 64])]
        k = max(2, int(w / st.rate * CHUNK))
        b0 = int(round(off / st.rate * CHUNK - 0.5 * k))
        jobs += [(i, two, a, n, m, b0, k, scale) for two, a, n, m, scale in pieces]
    if jobs:
        _sums(st, h, jobs, out)


def _sums(st, h: Held, jobs: list, out: list) -> None:
    """The spectra of every job's one or two sides, in batches of one transform length, and the four sums of each: one transfer."""
    ch = st._ch
    xp = ch.xp
    by: dict[int, list] = defaultdict(list)                        # transform length -> [(job, its rows of _czt)]: a job's two sides go together
    for j, (i, two, a, n, m, b0, k, _) in enumerate(jobs):
        rows, longest = [], 0
        for side in (0, 1) if two else (0,):
            first = b0 if side == 0 else -(b0 + k - 1)             # the mirrored bins, from the lowest
            f = (first + np.linspace(0, k - 1, TAB)) / CHUNK
            on = (m if side == 0 else m[::-1])[_OF_TAB]
            for r, *_ in h.near(a, a + n, f):
                s, u, v, use = h.rows[r]
                m0, m1 = max(u, -(-(a - s.s0) // s.D)), min(v, -(-(a + n - s.s0) // s.D))
                eq = np.where(on, weights(s, use, f), 0.0)
                if m1 > m0 and eq.any():
                    rows.append((side, (SimpleNamespace(iq=s.iq, D=s.D, nu=s.nu, s0=s.s0, eq=eq, fold=s.fold), m0, m1, first, k, _ALL), (a, n)))
                    longest = max(longest, m1 - m0)
        by[max(1 << (10 if xp is np else 14), 1 << math.ceil(math.log2(longest + k)))].append((j, rows, longest))
    order, sums = [], []
    for L, js in by.items():
        step = max(1, (1 << 23) // L)
        for q in range(0, len(js), step):
            here = js[q: q + step]
            rows = [(side * len(here) + x, z, span) for x, (_, rs, _) in enumerate(here) for side, z, span in rs]
            whole = max(h[2] for h in here) + max(jobs[h[0]][6] for h in here)                 # (the transform holds the longest cut and the most bins of its batch)
            X = _stack(xp, ch.spectra([z for _, z, _ in rows], max(L, 1 << math.ceil(math.log2(whole))), [span for *_, span in rows]), [r for r, *_ in rows], 2 * len(here))
            up, down = X[: len(here)], X[len(here):]
            k = xp.asarray(np.array([jobs[j][6] for j, *_ in here]))[:, None]
            down = xp.take_along_axis(down, xp.maximum(k - 1 - xp.arange(X.shape[1])[None, :], 0), axis=1)            # (past a job's own bins `up` is 0)
            c = (up * down).sum(axis=1)
            sums.append(xp.stack([(up.real ** 2 + up.imag ** 2).sum(axis=1), (X[len(here):].real ** 2 + X[len(here):].imag ** 2).sum(axis=1), c.real, c.imag]))
            order += [j for j, *_ in here]
    got = np.zeros((len(jobs), 4))
    got[order] = to_host(xp.concatenate(sums, axis=1)).T
    own, alone, other, both = (defaultdict(float) for _ in range(4))
    for (i, two, *_, scale), (u, d, cr, ci) in zip(jobs, got):
        if two:
            own[i] += scale * float(u)
            other[i] += scale * float(d)
            both[i] += scale * math.hypot(float(cr), float(ci))    # each stretch by itself: the image's phase may drift
        else:
            alone[i] += scale * float(u)
    for i in other:
        if own[i] > 0 and other[i] > 0:
            out[i] = (10 * math.log10(own[i] / other[i]), min(1.0, both[i] ** 2 / ((own[i] + alone[i]) * other[i])))


def _stack(xp, Y, rows: list, n: int):
    """(n, bins): the rows of Y added up by `rows`; two snippets that each hold a part of a channel share one."""
    if rows == list(range(n)):
        return Y
    X = xp.zeros((n, Y.shape[1]), xp.complex64)
    left = list(enumerate(rows))
    while left:
        now = {r: y for y, r in reversed(left)}                    # the first of each row
        X[xp.asarray(np.array(list(now)))] += Y[xp.asarray(np.array(list(now.values())))]
        left = [(y, r) for y, r in left if now[r] != y]
    return X


__all__ = ["compare"]
