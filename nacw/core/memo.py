"""Results remembered on an IQ source: work that depends only on the source and its arguments is done once.

A stage often repeats the work another call already did on the same recording: LTE-M runs the LTE downlink verifier
and demodulator on the very emission lte_downlink was just given (the same box, the same window), and every track of
one carrier asks for the carrier centres of its box. `source_memo(source, name)` is a small LRU dict kept on the
source object itself (a CaptureIQ, a live WindowSource, a SnippetSource), so a result lives exactly as long as the IQ
it was computed from and is never served for another recording or another window of the live loop.

Results handed out of a memo are copies of the containers callers edit (`copy_result`): the cascade drops a
verifier's in-process handoff entries after stage 3, the file pipeline places and restricts events, and the live loop
reads `seconds`; the arrays inside (front ends, searches) are shared and must be treated as read-only, as they
already are between a verifier and its demodulator.
"""
from __future__ import annotations

import copy
import dataclasses
from collections import OrderedDict

_ATTR = "_nacw_memo"


def source_memo(source, name: str, size: int = 8) -> "Memo":
    """The memo `name` of an IQ source (created on first use; at most `size` results, least recently used dropped).
    A source that cannot hold an attribute gets a fresh, unshared memo (nothing is remembered). One memo per stage engine
    (core.stage_engine.array_kind, phase 8P): a result computed from host arrays is never served to the device engine
    or the reverse."""
    from .stage_engine import array_kind
    name = f"{name}@{array_kind()}"
    memos = getattr(source, _ATTR, None)
    if memos is None:
        memos = {}
        try:
            setattr(source, _ATTR, memos)
        except (AttributeError, TypeError):
            return Memo(size)
    m = memos.get(name)
    if m is None:
        m = memos[name] = Memo(size)
    return m


class Memo:
    """A bounded LRU mapping (see source_memo)."""

    def __init__(self, size: int):
        self.size = max(1, int(size))
        self._d: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return self._d[key]
        self.misses += 1
        return None

    def put(self, key, value) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.size:
            self._d.popitem(last=False)

    def __contains__(self, key) -> bool:
        return key in self._d

    def __len__(self) -> int:
        return len(self._d)


def copy_result(r, **changes):
    """A copy of a VerifyResult / DemodResult whose dicts, lists and events can be edited without touching `r` (the
    arrays they hold are shared). `changes` are set on the copy (e.g. seconds)."""
    if r is None:
        return None
    kw = {}
    for f in dataclasses.fields(r):
        v = getattr(r, f.name)
        if isinstance(v, dict):
            kw[f.name] = dict(v)
        elif isinstance(v, list):
            kw[f.name] = [copy.copy(e) if dataclasses.is_dataclass(e) else e for e in v]
    kw.update(changes)
    return dataclasses.replace(r, **kw)
