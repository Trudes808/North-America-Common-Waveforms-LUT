"""Remember the last few results of an expensive per-band computation on one IQ source.

The cascade hands stage 2 one Emission per detector track, each cut from the whole capture in the track's band. Tracks
come in frequency order, so neighbouring tracks on one channel ask for the same band of the same capture: a verifier
that searches a channel blind over the whole record (Bluetooth BR/EDR, LE connections) can return the band's result
again instead of searching again.

    RECENT = RecentResults(size=2)
    r = RECENT.get(em.source, key)                  # key: (t0, t1, centres, ...) — anything the result depends on
    if r is None:
        r = compute(); RECENT.put(em.source, key, r)

The source is held by a weak reference and compared by identity, so a result never outlives its capture or answers for
another source that reused its id. Callers copy what the cascade mutates (VerifyResult.handoff) before returning it.

Phase 8F1: the Bluetooth verifiers keep their results per CUT (one row of a stage call: the emission's source and time
window, the carrier, the cut's band and length, the stage engine), not per verify() call, so the base carrier loop,
the grouped ladder's batched rows and the live loop's direct calls all share them (`cut_key`, `copy_result`).
"""
from __future__ import annotations

import dataclasses
import weakref
from collections import OrderedDict


class RecentResults:
    def __init__(self, size: int = 2):
        self.size = int(size)
        self._d: OrderedDict = OrderedDict()

    def get(self, source, key: tuple):
        k = (id(source),) + tuple(key)
        e = self._d.get(k)
        if e is None or e[0]() is not source:
            return None
        self._d.move_to_end(k)
        return e[1]

    def put(self, source, key: tuple, value) -> None:
        try:
            ref = weakref.ref(source)
        except TypeError:                       # a source without weak references is not cached
            return
        self._d[(id(source),) + tuple(key)] = (ref, value)
        while len(self._d) > self.size:
            self._d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()


def cut_key(row, bandwidth_hz: float, oversample: float) -> tuple | None:
    """(source, key) of the cut a StageRow holds: its emission's source and time window, the carrier, the band and
    oversampling it was cut with, its valid length and the stage engine (core.stage_engine.array_kind: a host result
    never answers the device engine). None for a row without an emission (a test calling verify_rows on bare arrays):
    not cached. Two rows with one key hold the same samples (Emission.extract_cached cuts [t0, t1) of the source at fc)."""
    em = getattr(row, "em", None)
    if em is None or getattr(em, "source", None) is None:
        return None
    from ..stage_engine import array_kind
    return em.source, (em.t0, em.t1, float(row.fc), float(bandwidth_hz), float(oversample), int(row.n_valid or 0), array_kind())


def copy_result(r):
    """A VerifyResult as a caller may change it (place() replaces its events, the base loop sets attempted and the
    handoff's fc_hz / fs_hz, the cascade deletes the handoff's in-process keys): its dicts and event list copied, the
    arrays and hit lists they hold shared."""
    return dataclasses.replace(r, handoff=dict(r.handoff), measurements=dict(r.measurements), search=dict(r.search),
                               events=None if r.events is None else list(r.events),
                               **({"places": list(r.places)} if getattr(r, "places", None) else {}))
