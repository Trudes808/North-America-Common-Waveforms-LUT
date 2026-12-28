"""Late work reads the signal it was due on (docs/dev/reports/2026-12-28_live_loop_many_ids.md, "Lateness").

A loop that keeps up does the work of a frame at that frame. One that is behind does it when the stream has got further, and until 2026-12-28 most of its jobs then read the newest signal instead:
another box of the entry, a window that ends later, a spectrum of other seconds. What was found then hung on how busy the machine was.

Here every job is given the stream time it was due at: the first frame after which it could have been done (`_first_time`: the frames within the IQ horizon are remembered with what they
brought), and is done as of then (`_at`): `self.now` is that time, an entry's detections are those that had come, a band's cover and its boxes are those of that frame. Back-offs and the times
written to the ledger follow from it. So a job done late is the job a loop that keeps up would have done, and what follows from it is due when it would have been.

  * The samples must still be there. A frame whose window the ring buffer no longer holds whole is passed over for the next one that will do. An entry whose newest box is gone altogether is not
    measured: it says so and waits to be seen again (`_gone`); checks of such a box are dropped.
  * What the budget decides is order: which of the waiting jobs is done first. Jobs that change each other's subject (two entries that become one) can still end differently.
  * Intake._sweep_window does the same for the channel searches of one batch, each of which has a frame of its own."""
from __future__ import annotations

import bisect
import copy
import math
from collections import deque
from contextlib import contextmanager

GONE = "its signal was gone before it was worked: waits to be seen again"
REMEMBER = 1024                    # frames (5 s of 21 ms frames: 240)


class AsOf:
    """entry -> the newest detection of it that had come at the time the loop works at."""

    def __init__(self, live):
        self.live, self.of = live, {}

    def __setitem__(self, k: str, d) -> None:
        q, now = self.of.setdefault(k, deque(maxlen=REMEMBER)), self.live.now
        if q and q[-1][0] > now:                           # (work as of an earlier time: a newer one is known)
            return
        if q and q[-1][0] == now:
            q.pop()
        q.append((now, d))
        while len(q) > 1 and q[1][0] < self.live._held_from():
            q.popleft()

    def get(self, k: str, default=None):
        q = self.of.get(k)
        if not q:
            return default
        now = self.live.now
        return next((d for t, d in reversed(q) if t <= now + 1e-12), q[0][1])

    def __contains__(self, k: str) -> bool:
        return k in self.of

    def __getitem__(self, k: str):
        if k not in self.of:
            raise KeyError(k)
        return self.get(k)

    def pop(self, k: str, default=None):
        d = self.get(k, default)
        self.of.pop(k, None)
        return d


class LiveDue:
    """The part of LiveClassifier that works as of the time a job was due (mixed into it; see the module docstring)."""

    def _init_due(self) -> None:
        self._stream = 0.0                                 # the time the stream has reached; self.now is that of the job in work
        self._stage_at: dict[str, float] = {}              # entry -> stream time from which its present stage could be worked
        self._hold_end = -math.inf                         # ... from which work that can only describe was not held back (LiveEmitters._emit_soon)

    def _held_from(self) -> float:
        """Stream time before which no samples are held."""
        h = self.cfg.iq_horizon_s
        return -math.inf if h is None else max(self._stream, self.now) - h

    @staticmethod
    def _came(d) -> float:
        """Stream time of the frame a detection came with."""
        return d.meta.get("at", d.end)

    def _seen_of(self, eid: str) -> list:
        """An entry's detections that had come at the time the loop works at."""
        ev, n = self._evidence.get(eid) or (), self.cfg.max_evidence
        if self.now < self._stream and ev:
            ev = [x for x in ev if self._came(x) <= self.now + 1e-12] or [ev[0]]
        return ev if len(ev) <= n else list(ev)[-n:]

    def _bound_evidence(self, ev: deque) -> None:
        """What is kept of an entry's detections: `max_evidence`, and those before them that late work may still ask for (references; snippets hold their samples: `max_evidence`)."""
        most = REMEMBER if ev and ev[-1].kind == "recording" else self.cfg.max_evidence
        while len(ev) > self.cfg.max_evidence and (len(ev) > most or self._came(ev[0]) < self._held_from()):
            ev.popleft()

    @contextmanager
    def _at(self, t: float):
        """Work as of stream time t."""
        if t is None or t >= self.now:
            yield
            return
        keep = self.now
        bands = [(b, (b.cover, b.last, b.before, b.named, b.asked)) for b in self._ebands.values() if b is not None and b.past]
        for b, _ in bands:
            i = bisect.bisect_right(b.past, t, key=lambda x: x[0]) - 1
            if i >= 0:
                c = copy.copy(b.cover)
                _, c.acc, c.seen, c.on, b.last, b.before, b.named, b.asked = b.past[i]
                b.cover = c
        plays = [(w.plays[-1], w.plays[-1].end) for w in self._watched.values() if w.plays]
        for p, end in plays:
            p.end = max(min(end, t), min(p.done, end))
        self.now = t
        try:
            yield
        finally:
            self.now = keep
            for b, was in bands:
                b.cover, b.last, b.before, b.named, b.asked = was
            for p, end in plays:
                p.end = end

    def _first_time(self, since: float, ready) -> float:
        """The first frame at or after `since` as of which ready() holds; the time reached when none before it does."""
        times = self._times
        for t in list(times)[bisect.bisect_left(times, since - 1e-12):]:
            if t >= self.now:
                break
            with self._at(t):
                if ready():
                    return t
        return self.now

    def _gone(self, e) -> bool:
        """The signal of the newest box of this entry is no longer held: nothing can be said of it until it is seen again. The entry says so (`note`), and is not measured on what is left in
        its place."""
        ev = self._evidence.get(e.eid)
        if not ev or ev[-1].kind != "recording" or ev[-1].source is None or ev[-1].t0 >= self._held_from():
            if e.note == GONE:
                e.note = ""
            return False
        e.note = GONE
        return True

    # ------------------------------------------------------------------ when each kind of work was due
    def _measure_due(self, eid: str) -> float:
        e = self.ledger.entries.get(eid)
        if e is None:
            return self.now
        since = max(self._stage_at.get(eid, e.first_seen), self._hold_end if e.sighting.get("low") else -math.inf)
        return self._first_time(since, lambda: bool(ev := self._intake_evidence(eid)) and ev[-1].t0 >= self._held_from())

    def _attempt_due(self, e) -> float:
        since = max(self._stage_at.get(e.eid, e.first_seen), self._next_ok.get(e.eid, -math.inf))
        return self._first_time(since, lambda: self._ready(e) and self._whole_window(e))

    def _whole_window(self, e) -> bool:
        """The next attempt's window is held whole."""
        ws, L = self._windows(e), self._next_window(e)
        if not ws or ws[0][2] is not None and ws[0][2].kind == "snippet":
            return bool(ws)
        v = ws[0][0]
        d = self._seen_of(e.eid)[-1]
        return v.duration >= 0.999 * min(L, v.w1) or d.src_t0 + v.w0 > self._held_from() + 1e-9

    def _sib_due(self, eid: str, w: str) -> float:
        e = self.ledger.entries.get(eid)
        if e is None:
            return self.now

        def ready() -> bool:
            if not self._sib_ready(e, w):
                return False
            d, L = self._last_det.get(eid), self._sib_window(e, w)
            return d.kind == "snippet" or d.src_t0 + max(0.0, min(d.source.duration, self.now - d.src_t0, d.end - d.src_t0 + 0.5 * L) - L) >= self._held_from()
        return self._first_time(self._sib_queue.get((eid, w), self.now), ready)

    def _follow_due(self, eid: str) -> float:
        e = self.ledger.entries.get(eid)
        if e is None:
            return self.now

        def ready() -> bool:
            d = self._last_det.get(eid)
            return self._follow_ready(e) and (d.kind == "snippet" or d.src_t0 + max(0.0, min(d.source.duration, self.now - d.src_t0) - self._follow_window(e)) >= self._held_from())
        return self._first_time(self._follow_queue.get(eid, self.now), ready)

    def _emit_time(self, key: tuple) -> float:
        """When this scan, or the first of these channel searches, was due."""
        b = self._ebands[key[0]]
        if key[1] == "scan":
            return self._first_time(max(b.next_scan, b.first_t), lambda: self._emit_scan_due(b) and self._emit_view(b, max(b.frame_s, 0.01)) is not None)
        due = self._emit_due(b, key[1])
        if not due:
            return self.now
        kinds = {(s.next_ok, s.t1, self._next_len(s)): s for s in due}
        return min(self._first_time(s.next_ok, lambda s=s: self._emit_ready(b, s)) for s in kinds.values())


__all__ = ["AsOf", "GONE", "LiveDue"]
