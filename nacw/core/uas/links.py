"""What the verifiers of the aircraft links share: known symbols of a batch of channels turned into events and one bound (known_symbol.py finds them)."""
from __future__ import annotations

import math

import numpy as np

from ..backend import xp_of
from ..dsp import known_symbol as ks
from ..types import Event


def bound(events: list, search: dict) -> float | None:
    """log10 of the chance of the best event alone, every place, symbol and offset of the search paid for. Not a product over the events: noise that repeats at the frame's own period would bring one
    chance match back in every frame."""
    ps = [e.log10_p for e in events if e.log10_p is not None]
    return min(0.0, min(ps) + math.log10(max(float(search.get("n", 1.0)), 1.0))) if ps else None


def rows_of(X, rows) -> np.ndarray:
    return np.array([int(row.n_valid or len(X[r])) for r, row in enumerate(rows)], dtype=np.int64)


def lone(z: np.ndarray, bank: ks.Bank) -> float:
    """How much of the band the energy of a window fills (1: all of it, evenly)."""
    X = ks.carriers_of(z[bank.pre: bank.pre + bank.n], bank)
    return ks.effective(np.abs(X) ** 2) / len(X)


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


__all__ = ["bound", "rows_of", "lone", "spans", "symbol_events", "edges", "xp_of"]
