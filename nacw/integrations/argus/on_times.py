"""When was each detection of a time-only snippet on?

A time-only snippet is the whole band while anything is on, and says of each detection in it only between which frequencies it lies: the detector's box had a
start and an end, the message drops them (docs/ARGUS_BRIDGE.md asks for them). The look-up reads a box's duration (a 0.4 ms packet is not a carrier), so it is
measured again here: the power in the box's columns, row by row on the detector's own grid.
"""
from __future__ import annotations

import numpy as np

from ...core.backend import to_host, xp_of

ON_DB = 4.0                                  # above the quiet rows of the same columns
MOSTLY = 0.4                                 # of the rows
ALWAYS_DB = 6.0
QUIET = 10.0                                 # percentile of the rows taken for quiet


def on_times(iq, edges: list, nfft: int) -> list[tuple[int, int]]:
    """[(first sample, last + 1)] of each box, edges [(f_lo, f_hi)] in cycles per sample from the band's centre. Boxes with the same edges are
    different bursts on one channel, in time order: each gets a run of its own. A box that is on throughout gets the whole snippet: one whose
    quiet rows are still ALWAYS_DB above the band's own noise floor (an OFDM carrier is loud and less loud from symbol to symbol, never off)."""
    xp = xp_of(iq)
    n, rows = len(iq), len(iq) // nfft
    if rows < 4 or not edges:
        return [(0, n)] * len(edges)
    if xp is np:
        from scipy.fft import fft
    else:
        from cupyx.scipy.fft import fft
    lo = np.clip(np.floor((np.array([e[0] for e in edges]) + 0.5) * nfft), 0, nfft - 1).astype(int)
    hi = np.clip(np.ceil((np.array([e[1] for e in edges]) + 0.5) * nfft), lo + 1, nfft).astype(int)
    win = xp.asarray(np.hanning(nfft).astype(np.float32))          # (a strong burst beside the box must not leak into its rows)
    step, out, mean = max(1, (1 << 24) // nfft), [], 0.0
    for r in range(0, rows, step):
        X = fft(iq[r * nfft: min(rows, r + step) * nfft].reshape(-1, nfft) * win, axis=1)
        P = X.real ** 2 + X.imag ** 2
        P = xp.concatenate([P[:, nfft // 2:], P[:, : nfft // 2]], axis=1)
        mean += P.sum(axis=0, dtype=xp.float64)
        c = xp.concatenate([xp.zeros((len(P), 1), xp.float64), xp.cumsum(P, axis=1, dtype=xp.float64)], axis=1)
        out.append(c[:, xp.asarray(hi)] - c[:, xp.asarray(lo)])
    P = np.maximum(to_host(xp.concatenate(out)), 1e-30)            # rows x boxes
    floor = float(np.percentile(to_host(mean), 25)) / rows * (hi - lo)       # of each box's columns: a quarter of the band is taken for empty
    quiet = np.percentile(P, QUIET, axis=0)
    always = quiet > floor * 10 ** (ALWAYS_DB / 10)
    on = P > np.maximum(quiet, 1e-12) * 10 ** (ON_DB / 10)
    same: dict = {}
    for i in range(len(edges)):
        same.setdefault((lo[i], hi[i]), []).append(i)
    got = [(0, n)] * len(edges)
    for ids in same.values():
        k = ids[0]
        if always[k]:
            continue
        d = np.flatnonzero(np.diff(np.concatenate([[False], on[:, k], [False]]).astype(np.int8)))
        runs = [[a, b] for a, b in zip(d[::2], d[1::2])]
        for a in range(len(runs) - 1, 0, -1):                      # one quiet row does not end a burst
            if runs[a][0] - runs[a - 1][1] <= 1:
                runs[a - 1][1] = runs.pop(a)[1]
        if not runs:
            continue
        if len(ids) == 1 and on[:, k].mean() >= MOSTLY:            # one box over a channel that is on most of the time (a TDD carrier pauses
            runs = [[runs[0][0], runs[-1][1]]]                     # for its uplink): the box spans it
        best = sorted(sorted(runs, key=lambda r: -float(P[r[0]: r[1], k].sum()))[: len(ids)])
        for j, i in enumerate(ids):
            a, b = best[min(j, len(best) - 1)]
            got[i] = (a * nfft, n if b == rows else b * nfft)
    return got


__all__ = ["on_times"]
