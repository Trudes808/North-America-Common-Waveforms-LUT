"""What the verifiers of the aircraft links share: known symbols of a batch of channels turned into events and one bound (known_symbol.py finds them)."""
from __future__ import annotations

import math

import numpy as np

from ..dsp import fsk_rows as fr
from ..dsp import known_symbol as ks
from ..dsp import recent
from ..types import Event


def bound(events: list, search: dict) -> float | None:
    """log10 of the chance of the best event alone, every place, symbol and offset of the search paid for. Not a product over the events: noise that repeats at the frame's own period would bring one
    chance match back in every frame."""
    ps = [e.log10_p for e in events if e.log10_p is not None]
    return min(0.0, min(ps) + math.log10(max(float(search.get("n", 1.0)), 1.0))) if ps else None


KEPT = recent.RecentResults(size=256)


class KeptRows(fr.DeviceRows):
    """DeviceRows whose results are kept per cut (core/dsp/recent.py): the tracks of a look ask for the same channels of a raster again and again, and such a channel is searched whole."""

    def verify_rows(self, X, fs, rows):
        keys = [recent.cut_key(row, self.bandwidth_hz, self.oversample) for row in rows]
        out: list = [None] * len(rows)
        first: dict = {}
        for i, k in enumerate(keys):
            got = KEPT.get(k[0], (self.waveform_id, *k[1])) if k is not None else None
            if got is not None:
                out[i] = recent.copy_result(got)
            else:
                first.setdefault((id(k[0]), k[1]) if k is not None else i, []).append(i)
        ask = [ids[0] for ids in first.values()]
        if ask:
            for ids, r in zip(first.values(), super().verify_rows([X[i] for i in ask], fs, [rows[i] for i in ask])):
                k = keys[ids[0]]
                if k is not None and not r.evidence.startswith("error"):
                    KEPT.put(k[0], (self.waveform_id, *k[1]), recent.copy_result(r))
                for i in ids:
                    out[i] = r if i == ids[0] else recent.copy_result(r)
        return out


def spans(hits: list, bank: ks.Bank, reach_s: float) -> list[tuple[float, float]]:
    """(start, stop) seconds of what each reference symbol speaks for: itself, and on to the next one when that follows within reach_s."""
    order = sorted(range(len(hits)), key=lambda i: hits[i].pos)
    out: list = [None] * len(hits)
    for a, b in zip(order, order[1:] + [None]):
        t0, t1 = hits[a].pos / bank.fs, (hits[a].pos + bank.n) / bank.fs
        if b is not None and 0 < hits[b].pos / bank.fs - t0 <= reach_s:
            t1 = hits[b].pos / bank.fs
        out[a] = (t0, t1)
    return out


def symbol_events(hits: list, ps: list, bank: ks.Bank, fc: float, width: float, reach_s: float, kind: str, keep: float = -4.0) -> list[Event]:
    """One event per symbol whose own chance is below 10^keep."""
    return [Event(a, b, fc - 0.5 * width, fc + 0.5 * width, kind=kind, log10_p=float(p), stats={"generation": bank.names[h.k], "rho": round(h.rho, 3)})
            for h, p, (a, b) in zip(hits, ps, spans(hits, bank, reach_s)) if p <= keep]


def edges(z: np.ndarray, fs: float) -> tuple[float, float]:
    """(first, last) sample of the burst around the middle of `z`: where the power, over 24 samples, stays above a quarter of the middle's."""
    p = np.convolve(np.abs(z) ** 2, np.ones(24) / 24, mode="same")
    m = len(z) // 2
    ref = 0.25 * float(np.median(p[max(m - 64, 0): m + 64]))
    off = np.flatnonzero(p < ref)
    lo, hi = off[off < m], off[off > m]
    return float(lo[-1] + 1 if len(lo) else 0), float(hi[0] if len(hi) else len(z))

