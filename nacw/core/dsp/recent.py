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
"""
from __future__ import annotations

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
