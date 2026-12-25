"""The last best guesses, as live work (phase 15L; PLAN 3.6): file mode's last rules, asked of ledger entries.

File mode ends with three rules for the boxes every stage and every other rule left open (pipeline.artefacts.label_open): a line of the receiver or of a clock explains
the box; it is a burst in a band licensed to one service, or shared by two (pipeline.leftovers); stage 1's guess at a burst is withdrawn from a box of noise.
Here the same functions (artefacts.question, measure_boxes, answer; leftovers.guess, prefix_sigmas, named) answer for an ENTRY, by a few of its boxes. What they
name becomes its label, at most a best guess, and every later box of that shape is explained at the gate for nothing.

  * **Which entries.** Parked ones, those settled on stage 1's word alone, and pending ones no stage has anything to test on, which wait for a measurement that can
    only describe them (Intake._low: it costs ten times as much, and a stream at its limit never gets there). No waveform, no sub-channel. A stage's
    result is never touched. What the stages said stays in `Entry.was`, and the loop goes on deciding by it (`Entry.stage_level`): a guess changes no search,
    no fold, no spot check, and the measurement still comes. When stage 1 has spoken, the rules are asked again about what it said.
  * **How many boxes.** The newest two, and when they do not say the same up to `LiveConfig.guess_boxes`, each measured once, when the signal just after it is there
    too. A line, or a burst, must explain half of them (as artefacts.track_artefact asks of a track); stage 1's guess goes only when all of them are noise.
  * **What a line is.** File mode averages the whole recording. Here it is what the look has shown so far (`artefacts.Growing`): first after FIRST_S, then each time that time
    has doubled, at last every LATEST_S. FIRST_S because MIN_TRANSFORMS half-overlapping transforms of file mode's length need that long at 50 MSps, and
    because it is the shortest recording file mode's rules were proven on. With every new average the entries are asked again, from what was measured of their
    boxes: a label the longer average no longer bears is taken back.
  * **When.** After stages, searches, probes and splits; before the measurements that can only describe. Each item is bounded (TRANSFORMS transforms, or UNITS
    units of boxes: at most 128 boxes, 0.4 GB on the device) and is made as large as half the credit pays for. All of it is charged: seconds["guesses"].
  * **Snippets** (integrations.argus.stream.SnippetStream). Only samples that were delivered for the whole band are read (`holds`, `held_runs`; the stream refuses any
    other read). A time-only snippet is that: its boxes are measured, against the signal beside them where the snippet goes on that long. A step in power nobody
    saw counts as a burst for a line and as no burst for a licence. An average needs HELD_SHARE of the time: snippets of a band that is quiet most of the
    time exist only while something is on, and there every burst would look like a steady line. A frequency-mode snippet holds neither the band beside its box nor
    the time around it: none of the rules is asked."""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from ..core.capture import CaptureIQ
from ..core.dsp.box_spectra import padded_nfft
from ..core.types import Level
from . import artefacts as af
from . import leftovers as lo
from .confidence import CANDIDATE_CONF_CAP
from .images import ENTRY as COPY
from .ledger import Entry

FIRST_S, LATEST_S = 0.25, 4.0             # the first average; the longest time between two
TRANSFORMS = af.MIN_TRANSFORMS            # added per average: 32 of 2^19 samples, 17 ms on the device at 491.52 MSps
HELD_SHARE = 0.75                         # of the time: a line 20 dB up that is off for a quarter of it just fails file mode's test of steadiness (STEADY_DB)
UNITS, FIRST_UNITS = 128.0, 8.0           # of work per item of boxes at most, and what the credit must pay for before one starts. A box measured is one unit and one
UNIT_SAMPLES, ASKED = 1 << 20, 0.1        # more per UNIT_SAMPLES samples read for it; a box asked about again, ASKED;
LENGTH = 3.0                              # every transform length among the boxes, a batch of its own, LENGTH
AGREED = 2                                # boxes of an entry that are enough when they say the same
START_S = 0.005                           # an item's launches, whatever its size
MARGIN = 2.0                              # an item starts when the credit is this many times what it is expected to cost: work that can only describe must not
                                          # leave a debt that searches wait for
CUT_SAMPLES = 1 << 24                     # of the bands cut for the prefix test at once: 128 MB


class Seen:
    """What a stream has shown of a source: samples [lo, n_total), of these what it holds."""

    def __init__(self, src, lo: int, hi: int):
        self.src, self.lo, self.n_total = src, max(0, int(lo)), min(int(hi), int(src.n))
        self.rate, self.fc, self.backend = src.rate, src.fc, src.backend

    def holds(self, start: int, n: int) -> bool:
        return start >= self.lo and start + n <= self.n_total and (not hasattr(self.src, "holds") or self.src.holds(start, n))

    def runs(self) -> list[tuple[int, int]]:
        if self.n_total <= self.lo:
            return []
        return self.src.held_runs(self.lo, self.n_total) if hasattr(self.src, "held_runs") else [(self.lo, self.n_total)]

    def read_rows(self, starts, counts, width: int, xp=np):
        return self.src.read_rows(starts, counts, width, xp)


@dataclass
class Shown:
    """One play of a source in a look: seen up to `end`, averaged up to `done` (stream time)."""

    src: object
    src_t0: float
    end: float
    done: float


@dataclass
class Watched:
    """One tuned band: its plays, its average and the entries asked about."""

    column_hz: float
    facts: dict                                            # the receiver (artefacts.receiver_facts)
    plays: deque = field(default_factory=deque)
    past_s: float = 0.0                                    # seconds of plays that are over
    growing: af.Growing | None = None
    art: af.Artefacts | None = None                        # None: nothing asked yet
    version: int = 0
    next_t: float = 0.0
    asks: set = field(default_factory=set)
    fresh: dict = field(default_factory=dict)              # of these, the ones with something new to look at (in order)

    def seen_s(self) -> float:
        return self.past_s + (self.plays[-1].end - self.plays[-1].src_t0 if self.plays else 0.0)


@dataclass
class Ask:
    """An entry the last rules are asked about."""

    look: str
    todo: deque                                            # its newest boxes, not measured yet
    got: deque                                             # (f_lo, f_hi, column, seconds, measurements) of those that were
    ids: list = field(default_factory=list)                # the detections it labels
    version: int = 0                                       # the average it was last asked with
    mute: int = -1                                         # ... and one with which no rule could name a box of it
    t: float = -math.inf                                   # when a box of it was last measured
    agreed: bool = False                                   # those measured say the same

    def wants(self) -> int:
        """Boxes still to be measured."""
        return max(0, (AGREED if self.agreed or not self.got else self.got.maxlen) - len(self.got))


class LiveGuesses:
    """The part of LiveClassifier that gives the last best guesses (mixed into it; module docstring)."""

    def _init_guesses(self) -> None:
        self._watched: dict[str, Watched] = {}
        self._asks: dict[str, Ask] = {}
        self._guess_cost = {"average": 0.1, "unit": 1.5e-3}           # seconds, learned
        self._guess_moved: deque = deque(maxlen=100000)
        self._burst_records = af.burst_records(self.library)
        self._record_labels = {e["id"]: e["label"] for e in self.library.get("entries", []) if "id" in e and "label" in e}

    # ------------------------------------------------------------------ what the gate and the ledger tell it
    @staticmethod
    def _guess_reads(d) -> bool:
        return d.kind == "recording" and isinstance(d.source, CaptureIQ)

    @staticmethod
    def _guessable(e: Entry) -> bool:
        if e.waveform_id or e.kind != "detection" or e.stage_level > Level.CANDIDATE or e.was and e.library_entry == COPY:
            return False
        return e.state != "pending" or e.stage == "unmeasured" and bool(e.sighting.get("low"))

    def _guess_frame(self, dets: list, look: str | None) -> None:
        """One detector frame: what its look has shown goes up to now."""
        here = {d.look: d for d in dets if self._guess_reads(d)}
        for lk, d in here.items():
            w = self._watched.get(lk)
            if w is None:
                meta = {"global": self.cfg.receiver} if self.cfg.receiver else af.recording_meta(d.source.path) if d.source.path is not None else {}
                w = self._watched[lk] = Watched(d.bin_hz, af.receiver_facts(meta, d.source.rate, self.cfg.receiver_profile))
            if not w.plays or w.plays[-1].src is not d.source or w.plays[-1].src_t0 != d.src_t0:
                w.past_s = w.seen_s()
                w.plays.append(Shown(d.source, d.src_t0, self.now, d.src_t0))
                h = self.cfg.iq_horizon_s                  # (a play whose signal is gone is let go of, and its buffers with it)
                while h is not None and len(w.plays) > 1 and w.plays[0].end < self.now - h:
                    w.plays.popleft()
        for lk in set(here) | ({look} if look else set()):
            if lk in self._watched:
                self._watched[lk].plays[-1].end = self.now

    def _guess_ask(self, e: Entry) -> None:
        """An entry leaves the backlog (parked, or settled on stage 1's word), or no stage has anything to test on it: it is asked about, by the boxes it was
        worked with. What was measured of it already answers at once."""
        if not self.cfg.guesses or not self._guessable(e) or e.look not in self._watched:
            return
        n = max(1, self.cfg.guess_boxes)
        w, a = self._watched[e.look], self._asks.get(e.eid)
        if a is None:
            a = self._asks[e.eid] = Ask(e.look, deque((d for d in self._evidence.get(e.eid, ()) if self._guess_reads(d)), maxlen=n), deque(maxlen=n))
            w.asks.add(e.eid)
        if e.state != "pending":
            a.ids = list(dict.fromkeys([*a.ids, *self._members.get(e.eid, ()), *(d.det_id for d in self._evidence.get(e.eid, ()))]))
        if a.todo or a.got:
            a.mute = -1
            w.fresh[e.eid] = True
        if a.got and w.version:
            self._guess_decide(w, e, a)

    def _guess_seen(self, e: Entry, d) -> None:
        """A box of an entry's shape, explained at the gate."""
        a = self._asks.get(e.eid)
        if a is None:
            if not self.cfg.guesses or not self._guessable(e) or d.look not in self._watched:
                return
            n = max(1, self.cfg.guess_boxes)               # a ledger loaded from disk
            a = self._asks[e.eid] = Ask(d.look, deque(maxlen=n), deque(maxlen=n))
            self._watched[d.look].asks.add(e.eid)
        if self.cfg.keep_labels and e.state != "pending":      # (a pending entry's are its members)
            a.ids.append(d.det_id)
            if len(a.ids) % 20000 == 0:                    # (the plug-in lets go of old labels)
                a.ids = [i for i in a.ids if i in self.labels or i == d.det_id]
        if not self._guess_reads(d) or (w := self._watched.get(d.look)) is None or a.look != d.look:
            return
        if not a.wants() and (self.cfg.resweep_after_s is None or self.now - a.t < self.cfg.resweep_after_s):
            return
        a.todo.append(d)
        if a.mute != w.version:
            w.fresh[e.eid] = True

    def _guess_drop(self, eid: str) -> None:
        a = self._asks.pop(eid, None)
        if a is not None and a.look in self._watched:
            self._watched[a.look].asks.discard(eid)
            self._watched[a.look].fresh.pop(eid, None)

    def _guess_fold(self, e: Entry, into: Entry, text: tuple | None = None) -> None:
        """A guessed or parked entry that a stage's result explains after all: its boxes are that entry's."""
        a = self._asks.get(e.eid)
        if not (e.was and a is not None or e.state == "parked") or not self.cfg.keep_labels:
            return
        es = self.ledger.entries                           # (its boxes, those of its shape that other unknown entries have too included)
        self._members[e.eid] = [i for i in (a.ids if a is not None else list(self.labels)) if (lab := self.labels.get(i)) is not None and lab.explained_by[:1] == [e.eid]
                                and not any(x in es and es[x].level >= Level.VERIFIED for x in lab.explained_by[1:])]
        self._guess_moved.extend(self._members[e.eid])
        self._fold_members(e, into, text)

    def pop_guessed(self) -> list[int]:
        """The detections whose label a last rule changed since the last call."""
        out = list(dict.fromkeys(self._guess_moved))
        self._guess_moved.clear()
        return out

    # ------------------------------------------------------------------ what is due
    def _guess_due(self) -> tuple | None:
        """("average" or "boxes", look) of the next item, or None."""
        for look, w in self._watched.items():
            if not w.asks:
                continue
            if self.now >= w.next_t and w.seen_s() >= FIRST_S - 1e-9 and w.plays[-1].end > w.plays[-1].done + 1e-9:
                return "average", look
            if w.version and w.fresh and self._guess_pick(w, 0.0):
                return "boxes", look
        return None

    def _guess_estimate(self, key: tuple) -> float:
        if key[0] == "average":
            return MARGIN * self._guess_cost["average"]
        n = sum(x[3] for x in self._guess_pick(self._watched[key[1]], FIRST_UNITS))
        return MARGIN * (START_S + min(n, FIRST_UNITS) * self._guess_cost["unit"])

    def _guess_ready(self, d) -> str:
        """"now": the box and the signal beside it, as far as there will be any, are there; "wait": not yet; "gone": they never will be."""
        src = d.source
        s, n = int(round((d.t0 - d.src_t0) * src.rate)), int(round(d.dur * src.rate))
        now = min(int((self.now - d.src_t0) * src.rate), src.n)
        after = s + n + int(2 * d.row_s * src.rate) + int(np.clip(n, 256, padded_nfft(n, af.MIN_FFT, af.BOX_FFT))) + 1
        h = self.cfg.iq_horizon_s
        if n < 256 or s < 0 or s + n > src.n or (h is not None and d.t0 < self.now - h):
            return "gone"
        if now < min(after, src.n):
            return "wait"
        return "now" if not hasattr(src, "holds") or src.holds(s, n) else "gone"

    def _guess_question(self, w: Watched, e: Entry, f_lo: float, f_hi: float, column_hz: float) -> tuple | None:
        return af.question(w.art, self.library, self._burst_records, f_lo, f_hi, column_hz, *self._guess_facts(e))

    def _guess_facts(self, e: Entry) -> tuple[bool, str, bool]:
        """(stage 1 named it, its record, verified channels were found inside it)."""
        return e.stage_level > Level.DETECTED, e.stage_entry, bool(e.children and e.children.get("labelled"))

    def _guess_pick(self, w: Watched, most: float) -> list[tuple]:
        """[(entry, Ask, boxes to measure now, units)] of the entries that have something to be looked at (a new average, or a box that is ready), up to
        `most` units of work and at least one entry."""
        out, units, lengths = [], 0.0, set()
        for eid in list(w.fresh):
            if out and units >= most:
                break
            a, e = self._asks.get(eid), self.ledger.entries.get(eid)
            if a is None or e is None:
                self._guess_drop(eid)
                w.asks.discard(eid)
                w.fresh.pop(eid, None)
                continue
            if not self._guessable(e):
                w.fresh.pop(eid, None)
                continue
            now, keep, named, most_now = [], [], bool(a.got), max(a.wants(), 1)
            for d in list(a.todo)[::-1]:                   # the newest first
                how = self._guess_ready(d)
                if how == "gone":
                    continue
                keep.append(d)
                if self._guess_question(w, e, d.f_lo, d.f_hi, d.bin_hz) is None:
                    continue                               # no rule can name it by this average: perhaps by the next
                named = True
                if how == "now" and len(now) < most_now:
                    now.append(d)
            if len(keep) < len(a.todo):
                a.todo = deque(keep[::-1], maxlen=a.todo.maxlen)
            if not named:
                a.mute = w.version
                w.fresh.pop(eid, None)
            elif now or a.version != w.version and a.got:
                n = ASKED * len(a.got) + sum(1.0 + 3.0 * min(d.dur * d.source.rate, af.PSD_PLACES * af.BOX_FFT) / UNIT_SAMPLES for d in now)
                new = {padded_nfft(int(d.dur * d.source.rate), af.MIN_FFT, af.BOX_FFT) for d in now} - lengths
                n += LENGTH * len(new)
                if out and units + n > max(most, FIRST_UNITS):
                    break
                out.append((e, a, now, n))
                units += n
                lengths |= new
            elif not a.todo:
                w.fresh.pop(eid, None)
        return out

    # ------------------------------------------------------------------ the work
    def _guess_work(self, key: tuple) -> None:
        kind, look = key
        w = self._watched[look]
        t0 = time.perf_counter()
        units = self._guess_average(w) if kind == "average" else self._guess_measure(w)
        dt = time.perf_counter() - t0
        self.seconds["guesses"] += dt
        what, x = ("average", dt) if kind == "average" else ("unit", max(dt - START_S, 1e-4) / units)
        old = self._guess_cost[what]
        self._guess_cost[what] = min(old, x) if old > 3 * x else 0.7 * old + 0.3 * x

    def _guess_average(self, w: Watched) -> None:
        """Add what the look has shown since the last average, find its lines, and ask every entry again."""
        self.stats["guess_averages"] += 1
        src = w.plays[-1].src
        if w.growing is None:
            w.growing = af.Growing(src.rate, src.fc, FIRST_S, af.arrays_of(src))
        g, h = w.growing, self.cfg.iq_horizon_s
        parts, span = [], 0.0
        for p in w.plays:
            a, b = max(p.done, self.now - h if h is not None else -math.inf), min(p.end, p.src_t0 + p.src.duration)
            if b > a:
                see = Seen(p.src, int((a - p.src_t0) * p.src.rate), int((b - p.src_t0) * p.src.rate))
                parts += [(see, x, y) for x, y in see.runs() if y - x >= g.n]
                span += b - a
            p.done = p.end
        g.passed(span)
        for see, starts, seconds in spread(parts, g.n, TRANSFORMS):
            g.add(see, starts, seconds)
        w.next_t = self.now + min(max(w.seen_s(), FIRST_S), LATEST_S)
        if g.count >= af.MIN_TRANSFORMS and g.share >= HELD_SHARE:
            w.art = af.Artefacts.of_average(g.average(), self.library, column_hz=w.column_hz, **w.facts)
        elif w.art is None or not isinstance(w.art.av, af.NoAverage):
            w.art = af.Artefacts(af.NoAverage(src.rate, src.fc), [], af.Grids(self.library, w.facts["radio"], w.facts["serial"]))
        else:
            return                                         # as little as before
        w.version += 1
        w.fresh = dict.fromkeys(sorted(i for i in w.asks if i in self._asks and (self._asks[i].todo or self._asks[i].got)), True)

    def _guess_measure(self, w: Watched) -> float:
        """Measure the boxes that are ready, as many as the credit pays for, in one call per source, and ask their entries. Returns the units of work. (Boxes of
        several plays of one recording go together: what is read of each was shown in its own play, _guess_ready.)"""
        picked = self._guess_pick(w, min(UNITS, (self.credit / MARGIN - START_S) / max(self._guess_cost["unit"], 1e-5)))
        self.stats["guess_batches"] += 1
        by: dict = {}
        for e, a, now, _ in picked:
            for d in now:
                by.setdefault(id(d.source), []).append((e, a, d))
        for rows in by.values():
            src, h, t0s = rows[0][2].source, self.cfg.iq_horizon_s, [d.src_t0 for _, _, d in rows]
            see = Seen(src, int((self.now - h - min(t0s)) * src.rate) if h is not None and min(t0s) == max(t0s) else 0, int((self.now - min(t0s)) * src.rate))
            boxes = [(d.t0 - d.src_t0, d.t0 - d.src_t0 + d.dur, d.f_lo, d.f_hi, d.bin_hz, d.row_s) for _, _, d in rows]
            ms = af.measure_boxes(see, boxes, af.BOX_FFT)
            self._guess_prefix(src, rows, ms)
            self.stats["guess_boxes"] += len(rows)
            for (_, a, d), m in zip(rows, ms):
                if m:
                    a.got.append((d.f_lo, d.f_hi, d.bin_hz, d.dur, m))
                    a.t = self.now
        for e, a, now, _ in picked:
            a.todo = deque((d for d in a.todo if not any(d is x for x in now)), maxlen=a.todo.maxlen)
            a.version = w.version
            self._guess_decide(w, e, a)
            if not a.wants():
                a.todo.clear()
            if not a.todo:
                w.fresh.pop(e.eid, None)
        return max(sum(x[3] for x in picked), ASKED)

    def _guess_prefix(self, src, rows: list, ms: list) -> None:
        """The cyclic prefix of the boxes a licensed band may name (leftovers.label_licensed measures it box by box), written into their measurements."""
        want = []
        for (e, _, d), m in zip(rows, ms):
            if e.stage_level > Level.DETECTED or not m:
                continue
            rec = lo.exclusive_record(self.library, d.f_lo, d.f_hi)
            if rec is not None and lo.wants_prefix(rec, d.bw, d.dur) and lo.guess(rec, m, d.bw, d.dur):
                want.append((rec, d, m))
        i = 0
        while i < len(want):
            n = j = 0
            while i + j < len(want) and (j == 0 or n < CUT_SAMPLES):
                n += int(want[i + j][1].dur * min(src.rate, 2.4 * want[i + j][1].bw))
                j += 1
            here = want[i: i + j]
            i += j
            ask = [(d.fc, d.bw, 1.2, d.t0 - d.src_t0, d.t0 - d.src_t0 + d.dur) for _, d, _ in here]
            cut = [src.extract(*x) for x in ask] if src.backend not in ("numpy", "cupy") else src.channelizer().extract_many(ask)
            z: list = [[] for _ in here]
            for s in dict.fromkeys(s for rec, _, _ in here for s in lo.spacings(rec)):
                ids = [k for k, (rec, _, _) in enumerate(here) if s in lo.spacings(rec)]
                for k, v in zip(ids, lo.prefix_sigmas([cut[k][0] for k in ids], [cut[k][1] for k in ids], s)):
                    z[k].append((v, s))
            for (rec, _, m), v in zip(here, z):
                m["prefix"] = lo.best_prefix(sorted(v, key=lambda x: lo.spacings(rec).index(x[1])))

    def _guess_decide(self, w: Watched, e: Entry, a: Ask) -> None:
        """What the measured boxes say of the entry together (module docstring), written to it when that changed."""
        if not a.got:
            return
        lines, noise, bursts, says = {}, 0, [], set()
        for f_lo, f_hi, col, seconds, m in a.got:
            q = self._guess_question(w, e, f_lo, f_hi, col)
            if q is None:
                says.add("")
                continue
            known = m if m.get("on_db") not in (None, "") else {**m, "on_db": math.inf}        # a step nobody saw may be one
            kind, rec, why = af.answer(w.art, known, self._burst_records, f_lo, f_hi, col, seconds, *self._guess_facts(e), *q)
            burst = kind == "band" and (x := lo.exclusive_record(self.library, f_lo, f_hi)) is not None and lo.guess(x, m, f_hi - f_lo, seconds)
            says.add(x["id"] if burst else rec if kind == "line" else kind if kind == "noise" else "")
            if kind == "line":
                lines.setdefault(rec, []).append(why)
            elif kind == "noise":
                noise += 1
            elif burst:
                bursts.append((x, m))
        n, a.agreed = len(a.got), len(says) == 1
        rec, whys = max(lines.items(), key=lambda x: len(x[1]), default=("", []))
        if whys and 2 * len(whys) >= n:
            self._guess_write(e, a, "guessed_line", self._record_labels.get(rec, rec), rec, Level.CANDIDATE, min(af.GUESS, CANDIDATE_CONF_CAP), af.how_of_record(rec), whys[-1])
        elif noise == n:
            self._guess_write(e, a, "guess_withdrawn", "signal", "", Level.DETECTED, 0.0, "none", af.NOISE)
        elif bursts and 2 * len(bursts) >= n:
            x, m = max(bursts, key=lambda b: b[1].get("prefix", (0.0, 0.0))[0])
            f = lo.named(x, m, m.get("prefix", (0.0, 0.0)))
            self._guess_write(e, a, "guessed_band", f["label"], f["entry"], Level.CANDIDATE, f["confidence"], f["how"], f["evidence"])
        elif e.was:
            e.unguess()
            self.stats["guess_undone"] += 1
            self._guess_relabel(e, a)

    def _guess_write(self, e: Entry, a: Ask, stat: str, label: str, entry: str, level: Level, conf: float, how: str, why: str) -> None:
        new = (label, entry, level, conf, how)
        if e.was and new == (e.label, e.library_entry, e.level, e.confidence, e.how):
            e.evidence = why
            return
        e.guess(label, entry, level, conf, how, why)
        self._reach(e, "guessed")
        self.stats[stat] += 1
        self._guess_relabel(e, a)

    def _guess_relabel(self, e: Entry, a: Ask) -> None:
        """The boxes the entry explained before take what it says now."""
        for i in a.ids + (self._members.get(e.eid, []) if e.state == "pending" else []):
            lab = self.labels.get(i)
            if lab is None or lab.status == "own_decode" or e.eid not in lab.explained_by:
                continue
            hits = [self.ledger.entries[x] for x in lab.explained_by if x in self.ledger.entries]
            new = self._explained_label(SimpleNamespace(det_id=i), hits)
            lab.label, lab.entry_level, lab.confidence, lab.library_entry = new.label, new.entry_level, new.confidence, new.library_entry
            self._guess_moved.append(i)

    # ------------------------------------------------------------------ warm-up, summary
    def _warm_up_guesses(self, source) -> None:
        """Compile what the rules run on the device: an average, its lines, boxes of the usual lengths, a prefix. Nothing is kept."""
        if not self.cfg.guesses or not isinstance(source, CaptureIQ) or source.backend != "cupy":
            return
        try:
            see = Seen(source, 0, source.n)
            g = af.Growing(source.rate, source.fc, FIRST_S, af.arrays_of(source))
            parts = [(see, x, y) for x, y in see.runs() if y - x >= g.n]
            for s, starts, seconds in spread(parts, g.n, 8):
                g.add(s, starts, seconds)
            if parts:
                g.average()
            x, y = max(see.runs(), key=lambda r: r[1] - r[0])
            t, w = (0.5 * (x + y)) / source.rate, 0.01 * source.rate
            for k in range(12, 19):
                n = 0.9 * (1 << k) / source.rate
                if n * source.rate < 0.3 * (y - x):
                    af.measure_boxes(see, [(t, t + n, source.fc - w, source.fc + w, source.rate / 1024, 1e-5)] * 2, af.BOX_FFT)
            y, fs, _ = source.channelizer().extract(source.fc, 4e6, 1.2, t, t + 2e-4)
            lo.prefix_sigmas([y], [fs], 30e3)
        except Exception:  # noqa: BLE001  (a warm-up that fails changes nothing)
            pass

    def guess_summary(self) -> dict:
        """The entries the last rules named, by rule; and per look how long it was watched, its averages, lines and the share of its time that was held."""
        return {"entries": dict(Counter(e.how or "open" for e in (self.ledger.entries.get(i) for i in self._asks) if e is not None)),
                "looks": {k: {"seen_s": round(w.seen_s(), 3), "averages": w.version, "held": round(w.growing.share, 3) if w.growing is not None else None,
                              "lines": len(w.art.lines) if w.art is not None else 0, "asked": len(w.asks)} for k, w in self._watched.items()}}


def spread(parts: list, n: int, most: int) -> list[tuple]:
    """Where to put the transforms of n samples in the runs [(source, first, last + 1)]: [(source, first samples, seconds they stand for)]. Half-overlapping
    ones where they are few enough, else `most`, evenly."""
    room = [1 + 2 * (y - x - n) // n for _, x, y in parts]
    if not room:
        return []
    k = min(most, sum(room))
    ends = np.cumsum([y - x - n + 1 for _, x, y in parts])
    at = np.linspace(0, ends[-1] - 1, k).astype(np.int64)
    which = np.searchsorted(ends, at, side="right")
    held = sum((y - x) / see.rate for see, x, y in parts)
    out = []
    for i, (see, x, _) in enumerate(parts):
        mine = at[which == i] - (ends[i - 1] if i else 0) + x
        if len(mine):
            out.append((see, mine, held * len(mine) / k))
    return out


__all__ = ["LiveGuesses", "Seen", "spread"]
