"""Placing what a stage found in the recording (phase 5F): core.types.Event lists from the positions a receiver
already has (a hit's sample, the burst around it, the burst's carrier offset).

    i = burst_index(fe.start, fe.end, sample)          # the burst [start, end) holding a sample (-1: none)
    ev = burst_event(fe, i, fs, f_centre, width_hz, kind="packet", log10_p=..., bits=...)

Times are relative to the band cut the receiver was given (the stage bases move them into the source); frequencies
are absolute (the cut's centre plus the offset the receiver measured). An event spans the burst it was found in:
where its energy was, which is what a detector box can be compared with.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .types import Event


def burst_index(start, end, sample: int) -> int:
    """Index of the burst [start, end) that holds `sample`, -1 when none does (start / end sorted, host arrays)."""
    start = np.asarray(start)
    if start.size == 0:
        return -1
    i = int(np.searchsorted(start, int(sample), side="right")) - 1
    return i if i >= 0 and int(sample) < int(np.asarray(end)[i]) else -1


def span_event(t0: float, t1: float, f_centre: float, width_hz: float, kind: str = "packet", **kw) -> Event:
    """An event over [t0, t1) s whose energy lies within width_hz around f_centre (absolute Hz)."""
    return Event(float(t0), float(t1), float(f_centre) - 0.5 * float(width_hz), float(f_centre) + 0.5 * float(width_hz), kind=kind, **kw)


def distinct(events: list, word=lambda e: e.group) -> list:
    """The events with equal content once (`word`: the hash of the word its check covers, Event.group by default; None: it stands for itself). A word sent again with the same bits is no
    new evidence: another transmitter that repeats itself passes a check once by chance and then every time."""
    return list({word(e) if word(e) is not None else id(e): e for e in events}.values())


ALIKE = 0.2                                # two readings of one word at a bit error rate of 0.1 differ in 18 % of their bits, two random words of 64 bits or more in 50 +- 6 %


def alike(words: list, share: float = ALIKE) -> list:
    """One key a word (arrays of bits, or bytes): the hash of the first word before it that has its length and differs in at most `share` of its bits, else its own. For words that no
    check has passed: a copy that noise has flipped a bit of is a copy (`distinct` compares keys only). Two short frames of one sender that differ in a counter count once by it too."""
    first: list = []
    out = []
    for w in words:
        b = np.unpackbits(np.frombuffer(w, dtype=np.uint8)) if isinstance(w, (bytes, bytearray)) else np.asarray(w).astype(np.uint8)
        k = next((k for f, k in first if len(f) == len(b) and np.count_nonzero(f != b) <= share * len(b)), None)
        if k is None:
            k = hash((len(b), b.tobytes()))
            first.append((b, k))
        out.append(k)
    return out


def constant(frame: bytes, check: int = 4) -> bool:
    """Whether the octets of a frame before its check are all alike: it says nothing, and a right check behind it is no evidence of a format."""
    return len(set(frame[:-check])) < 2


def copies(events: list) -> int:
    """How many of the events are copies of another by Event.group: taken off a search's "tried", where a word sent again is no further try either."""
    return len(events) - len(distinct(events))


def distinct_checks(events: list, packet) -> list:
    """`distinct` for packets of several checks (`packet`: an event's packet): the first check of every word (stats["word"]) stays, and a packet's sync term (log10_p) moves to
    the first of its checks that is left when the one that carried it goes."""
    first = {id(e) for e in distinct(events[::-1], lambda e: e.stats.get("word"))}
    kept = [e for e in events if id(e) in first]
    sync = {packet(e): e.log10_p for e in events if e.log10_p is not None}
    has = {packet(e) for e in kept if e.log10_p is not None}
    out = []
    for e in kept:
        k = packet(e)
        if k in sync and k not in has:
            e = replace(e, log10_p=sync[k])
            has.add(k)
        out.append(e)
    return out


def burst_event(start, end, fs: float, i: int, sample: int, f_centre: float, width_hz: float, kind: str = "packet",
                min_s: float = 0.0, **kw) -> Event:
    """The event of a hit at `sample` (at fs): the burst i around it (from the hit to at least min_s after it when the
    hit lies in no burst)."""
    if i >= 0:
        a, b = int(start[i]), int(end[i])
    else:
        a, b = int(sample), int(sample) + int(round(min_s * fs))
    return span_event(a / fs, max(b, a + 1) / fs, f_centre, width_hz, kind, **kw)
