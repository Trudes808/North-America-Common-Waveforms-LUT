"""How the live loop takes in new detections (PLAN 3.6, phase 9L): what is free first, one channel search for many boxes,
the stage-1 measurement last and only where it can change the ledger.

Measured before this was written (docs/dev/reports, phase 9L): of the 362 new box shapes of the first loops of the
100 MSps 2.4 GHz capture, 93 brought a channel the ledger did not have; the other 269 were measured (20 ms each) to
become a repeat of a held channel, a fragment folded into one, or an unknown. The box alone (centre, width, duration,
the records' bands and rasters: the look-up without a descriptor) already named the waveform for nearly all of the 93.

  * `sight` (no IQ): the look-up on the box alone. Which waveforms its geometry admits, and on which channel of each.
  * A box that admits a packet waveform with a channel raster (`LiveConfig.sweep_waveforms`) is SIGHTED: a pending
    entry placed by geometry, not measured, level DETECTED, label `signal`. It waits for a search of its channels.
  * `sweep`: the verifier (and, on a verified channel, the demodulator) of one waveform on many channels at once, each
    once for all the boxes that wait there (pipeline.grouped.run_stages_many). Windows grow (`sweep_windows_s`) until
    the channel confirms or the windows are used up; then the channel is `done` for that waveform.
  * What a sweep settles: a box that holds packets the search found (time and frequency) is those packets; its entry
    is folded into the channel's. A box whose every admitted waveform has been searched for is a sighting of the
    verified ones its geometry fits as well as any (within the look-up's own margin); if none verified it is measured.
  * `known`: the same question at the gate for a box shape no entry was seen with. Nothing new about the spot: explained,
    counted, no entry. A waveform the box admits that has not been searched for there: something new, a sweep.
  * A waveform no box waits for (pipeline.beside: every id that is not named there) is none a box admits, here or below,
    until it is found on one of the box's channels: its channels are searched beside all this.
  * A box that names no waveform any stage could test can gain a descriptor from a measurement, at best a candidate
    label: it is measured last (`low`), in bulk, when nothing else is due.

Nothing here raises a level: a folded box is an estimate that names its entry, a sighted entry is `signal` until a stage
or the look-up on its own measurement says more. Every way a detection leaves the queue is counted (LiveClassifier.stats
and intake_summary)."""
from __future__ import annotations

import bisect
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache

from ..core import registry
from ..core.tracks import Region, Track, _track_stats
from ..core.types import Classification, Emission, Level
from .accumulate import OVERLAP_S, Evidence
from .accumulate import WAVEFORM as ACC_WAVEFORM
from .accumulate import search as acc_search
from .attribution import freq_overlaps
from .beside import LIKELY, UNLIKELY
from .due import GONE
from .ledger import Entry, Footprint, Params, waveform_ceiling
from .live_emitters import BY_BAND, EMIT, Spot, spot_window

EPS = 1e-9
ASKED_MAX = 1024               # frames remembered of what asked for a channel (5 s of 21 ms frames: 240)


@dataclass
class Sighting:
    """What a box's geometry says, without IQ: the waveforms the look-up admits with their best score, the records, and
    for the packet waveforms (sweep_waveforms) the channels the box can mean."""

    waveforms: list = field(default_factory=list)          # every waveform a ladder could try, in its order
    keys: list = field(default_factory=list)               # [(waveform, channel centre Hz)] that a sweep can search
    score: dict = field(default_factory=dict)              # waveform -> the look-up's score of its record on this box
    records: dict = field(default_factory=dict)            # waveform -> its record
    named: list = field(default_factory=list)              # labels of the records that admit the box
    burst_max: dict = field(default_factory=dict)          # waveform -> longest burst its record gives (s), None: any

    def best(self, margin: float) -> list[str]:
        """The records the geometry fits as well as any (within the look-up's margin)."""
        top = max((self.score.get(w, 0.0) for w in self.waveforms), default=0.0)
        return list(dict.fromkeys(self.records[w]["id"] for w in self.waveforms if self.score.get(w, 0.0) >= top - margin))


@dataclass
class Channel:
    """What stage 2 has searched for on one channel of one waveform."""

    waveform: str
    fc: float
    n: int = 0                                             # searches made (windows used)
    window_s: float = 0.0                                  # the longest window searched
    t1: float = -math.inf                                  # stream time searched up to
    level: Level = Level.DETECTED                          # the best level found there
    eid: str = ""                                          # the entry that holds it
    next_ok: float = -math.inf                             # stream time of the next search
    done: bool = False                                     # confirmed, or the windows are used up
    waiting: set = field(default_factory=set)              # sighted entries (and the channel's own, waiting to confirm)
    last: object = None                                    # the newest detection whose geometry admits it
    asked: deque = field(default_factory=lambda: deque(maxlen=ASKED_MAX))       # (stream time, detection) of the boxes that asked, one per frame (_sweep_window)
    evidence: object = None                                # LE data: what its searches found so far (pipeline.accumulate)
    packets: list = field(default_factory=list)            # wide channels: (t0, t1) of the packets found, stream time


def _note(c: Channel, d, now: float, horizon: float | None) -> None:
    """Box `d` of the frame taken at stream time `now` admits the waveform of this channel."""
    c.last = d
    if c.asked and c.asked[-1][0] >= now:
        c.asked.pop()
    c.asked.append((now, d))
    while horizon is not None and len(c.asked) > 1 and c.asked[0][1].end < now - horizon:       # their samples are gone
        c.asked.popleft()


class Intake:
    """The part of LiveClassifier that takes in new detections (mixed into it; see the module docstring)."""

    def _init_intake(self) -> None:
        self._chan: dict[tuple, Channel] = {}              # _key(waveform, centre) -> Channel
        self._sights: dict[tuple, Sighting] = {}           # box geometry -> its sighting (the look-up depends on nothing else)
        self._band_libs: dict[tuple, dict] = {}            # tuned band -> the records whose bands it touches
        self._keys: dict[str, list] = {}                   # entry -> the channel keys it waits for
        self._sight_of: dict[str, Sighting] = {}           # entry -> its sighting
        self.why: Counter = Counter()                      # detections by what the gate did with them, and why
        self._links: dict = {}                             # the running batch's identity-linked results
        self._spot_cost = 0.015                            # seconds per spot check of a channel entry (learned)
        self._times: deque = deque(maxlen=ASKED_MAX)       # stream times at which frames were taken, within the IQ horizon
        self._top_sweep = 0.0                              # score of the best sweep listed last

    # ------------------------------------------------------------------ geometry only
    def _band_lib(self, d) -> dict:
        lo, hi = d.fc_cap - 0.5 * d.rate, d.fc_cap + 0.5 * d.rate
        if d.rate <= 0:
            lo, hi = d.f_lo, d.f_hi
        k = (round(lo), round(hi))
        if k not in self._band_libs:
            keep = [e for e in self.library.get("entries", []) if e.get("relative_to_capture_center")
                    or any(a <= hi and b >= lo for a, b in e.get("freq_ranges_hz", [(-math.inf, math.inf)]))]
            self._band_libs[k] = dict(self.library, entries=keep)
        return self._band_libs[k]

    def sight(self, d) -> Sighting:
        """The look-up on the detector box alone. Remembered per box geometry: its edges, and its duration in steps of a factor
        1.41 (the look-up is made at the step's middle), which is finer than the records' burst limits and coarse enough
        that boxes repeat (60 us for a new geometry, 2 us for a remembered one)."""
        q, key = self._box_key(d)
        s = self._sights.get(key)
        if s is None:
            if len(self._sights) > 20000:
                self._sights.clear()
            s = self._sights[key] = self._sight(d, 2.0 ** (0.5 * q))
        return s

    @staticmethod
    def _box_key(d) -> tuple:
        """(the step of its duration, a key of all the look-up on the box alone depends on)."""
        q = round(2.0 * math.log2(max(d.dur, 1e-6)))
        return q, (round(d.f_lo), round(d.f_hi), q, d.bin_hz, d.rate, d.fc_cap, d.look)

    @staticmethod
    def _box_track(d, dur: float) -> Track:
        rate, fcc = d.rate or getattr(d.source, "rate", 0.0), d.fc_cap or getattr(d.source, "fc", 0.0)
        t = Track(0, [Region(d.look, d.f_lo, d.f_hi, 0.0, dur, 0, rate, fcc, d.bin_hz, d.row_s or dur, d.frame_s or max(dur, 1e-6))])
        t.core = list(t.regions)
        _track_stats(t, 1)
        return t

    def _sight(self, d, dur: float) -> Sighting:
        from . import scheduler as S                       # decide_v2 is looked up there (the tests replace it there)
        rate, fcc = d.rate or getattr(d.source, "rate", 0.0), d.fc_cap or getattr(d.source, "fc", 0.0)
        t = self._box_track(d, dur)
        dn = self._ladder_view(S.decide_v2(t, {}, {}, self._band_lib(d), self.cfg.margin))
        out = Sighting(S.ladder_waveforms(t, dn[0], dn[1], rate, 99), named=[m.entry["label"] for m in dn[1] if m.conf >= 0.2])
        em, drop = Emission(source=_Rate(rate, fcc), f_lo=d.f_lo, f_hi=d.f_hi), set()
        for w in out.waveforms:
            m = max((m for m in dn[1] if w in (m.entry.get("waveforms") or [])), key=lambda m: m.conf, default=None)
            if m is None:
                continue
            out.score[w], out.records[w] = float(m.conf), m.entry
            out.burst_max[w] = (m.entry.get("burst_s") or {}).get("max")
            if w in self.cfg.sweep_waveforms and registry.verifier(w) is not None:
                fcs = [float(f) for f in registry.verifier(w).centres(em)]
                out.keys += [(w, f) for f in fcs]
                if not fcs:                                # no channel of it for this box (LE advertising off 37 / 38 / 39): a ladder
                    drop.add(w)                            # would skip it too
        out.waveforms = [w for w in out.waveforms if w not in drop]
        return out

    def _sweepable(self, d) -> bool:
        """Sweeps search windows of a recording (a snippet holds its own packet only: measured and tried as before)."""
        return bool(self.cfg.sweeps and self.cfg.sweep_waveforms and d.source is not None and d.kind == "recording")

    def _channel(self, w: str, fc: float) -> Channel:
        key = _key(w, fc)
        c = self._chan.get(key)
        if c is None:
            c = self._chan[key] = Channel(w, fc)
            held = self._holder(w, fc)                     # a ledger loaded from an earlier run, an entry of the measured path
            if held is not None:
                c.level, c.eid, c.done = held.level, held.eid, held.state == "settled"
        return c

    def _holder(self, w: str, fc: float) -> Entry | None:
        """The entry that holds waveform `w` on the channel at fc at VERIFIED or better."""
        c = self._chan.get(_key(w, fc))
        if c is not None and c.eid:
            e = self.ledger.entries.get(c.eid)
            if e is not None and e.waveform_id == w and e.level >= Level.VERIFIED:
                return e
        e = self.ledger.same_channel(w, fc)
        if e is not None:
            return e
        half = 0.25 * float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0)
        return next((x for x in self.ledger.overlap(fc - half, fc + half) if x.waveform_id == w and x.level >= Level.VERIFIED
                     and not x.channel and x.kind != "sibling" and abs(x.params.fc_hz - fc) <= half), None)

    # ------------------------------------------------------------------ the gate's question: anything new here?
    def known(self, d, s: Sighting | None = None) -> tuple[list[Entry], str]:
        """(entries that explain this box without a measurement, how), or ([], why not).

        A box is a re-sighting when its parameters say nothing new about its spot: every packet waveform the look-up
        admits has been searched for at least once on the box's channels; of the records that fit the box as well as any
        (within the look-up's margin) at least one is held there at VERIFIED or better by one of its waveforms, and each of the
        others is searched for to the end (Channel.done); and the box is no longer than the longest burst its record gives. A box that admits no testable waveform at all is
        a fragment of the packet channel it lies in: inside the nominal width of a held channel, or of adjacent held
        channels together (one detector bin of slack), at least channel_min_frac of a channel wide, no longer than its
        longest burst. Not inside a channel wide enough to hold other emitters' (Wi-Fi)."""
        s = self._with_found(d, s or self.sight(d))
        if s.waveforms:
            if len({w for w, _ in s.keys}) < len(set(s.waveforms)):
                return [], "admits a waveform that is not swept"
            chans = [self._channel(w, f) for w, f in s.keys]
            if any(not c.done and not c.n for c in chans):
                return [], "channel not searched yet"
            hits: dict = {}
            for rid in s.best(self.cfg.margin):
                mine = [c for c in chans if s.records[c.waveform]["id"] == rid]
                held = [self._holder(c.waveform, c.fc) for c in mine
                        if c.level >= Level.VERIFIED and self._short_enough(d, s.burst_max.get(c.waveform))]
                hits.update({h.eid: h for h in held if h is not None})
                if not any(h is not None for h in held) and any(not c.done for c in mine):
                    return [], "a waveform that fits as well is still searched for"
            return (list(hits.values()), "channel") if hits else ([], "searched, nothing there")
        out, spans = [], []
        slack = self.ledger.tol.channel_slack_bins * d.bin_hz
        for e in self.ledger.overlap(d.f_lo - slack, d.f_hi + slack, ("settled", "pending")):
            if e.level < Level.VERIFIED or not self._swept(e.waveform_id) or e.kind == "sibling" or _wide(e.waveform_id):
                continue
            rec = self._records.get(e.library_entry) or {}
            w = float((rec.get("bandwidth_hz") or {}).get("nominal") or 0.0)
            if w > 0 and d.bw >= self.ledger.tol.channel_min_frac * w and self._short_enough(d, (rec.get("burst_s") or {}).get("max")):
                spans.append((e.fc - 0.5 * w - slack, e.fc + 0.5 * w + slack))
                out.append(e)
        at = d.f_lo
        for lo, hi in sorted(spans):
            if lo <= at < hi:
                at = hi
        if at < d.f_hi or not out:
            return [], "names no waveform"
        return [min(out, key=lambda e: (abs(e.fc - d.fc), -int(e.level)))], "fragment"

    @staticmethod
    def _short_enough(d, longest: float | None) -> bool:
        return longest is None or d.dur <= 1.1 * longest + 2.0 * (d.row_s or 0.0)

    def _box_asks(self, d) -> None:
        """Every box asks for the channels it could mean, whatever explains it: which boxes an entry had counted, and so which of them asked, hung on how far the work had got (until 2026-12-28
        an explained box asked for the first detections of its entry and every sixteenth after). What the band's own search looks for is asked for by `_enlist` and `_watch`."""
        band = self._eband(d) is not None
        for w, f in self.sight(d).keys:
            if not band or w not in EMIT:
                _note(self._channel(w, f), d, self.now, self.cfg.iq_horizon_s)

    def _watch(self, d, e: Entry) -> None:
        """An explained box still says what its geometry admits: a waveform never searched for on its channel is
        queued (a stack grows this way), one searched for without success is looked at again every resweep_after_s. Asked
        for the first detections of an entry and every sixteenth after (the look-up on a geometry not seen before costs three
        times the rest of the gate, and a busy detector draws nearly every box a little differently)."""
        if e.detections > 3 and e.detections % 16:
            return
        held = self._emitter_entry(e) or self._emit_waits(d)          # those are searched for by the band's own channels (LiveEmitters)
        for w, f in self.sight(d).keys:
            if held and w in EMIT:
                continue
            c = self._channel(w, f)
            _note(c, d, self.now, self.cfg.iq_horizon_s)

    def _enlist(self, e: Entry, d, s: Sighting, emit: bool = True) -> bool:
        """Place a new pending entry by geometry: sighted (True: every waveform it admits is searched for by channel, it waits
        for those searches) or left to the measurement (False; `low` when it names no waveform a stage could test)."""
        self._sight_of[e.eid] = s
        e.sighting = {"admits": s.named[:6], "waveforms": list(s.waveforms)}
        if emit and not d.parent and self._emit_waits(d):
            self._emit_enlist(e, d)
            return True
        waves = set(s.waveforms)
        if not d.parent and self._eband(d) is not None:    # stations and cells: the band's own search answers for them, by channel
            if emit and self._emit_ask(e, d, s):
                return True
            by_band = waves & BY_BAND
            waves -= by_band
            if by_band:
                e.sighting["searched"] = sorted(by_band)
        # what can be searched for by channel is, whatever else the box admits (phase 19N: analogue voice, which cannot, sent every box about a P25 channel to the ladder on the
        # box's own centre instead); the rest is tried on the measured box after that (_resolve)
        if not s.keys or not {w for w, _ in s.keys} <= waves:
            e.sighting["low"] = not waves
            self._guess_ask(e)                             # nothing a stage could test: the last rules may say something at once
            return False
        e.stage = "sighted"
        self._keys[e.eid] = [_key(w, f) for w, f in s.keys]
        for w, f in s.keys:
            c = self._channel(w, f)
            if not c.done:
                c.waiting.add(e.eid)
            _note(c, d, self.now, self.cfg.iq_horizon_s)
        self.stats["sighted"] += 1
        self._resolve(e)                                   # its channels were searched already, and nothing of it is there
        return True

    # ------------------------------------------------------------------ sweeps: which channels are due
    def _note_time(self) -> None:
        """The stream has got to self.now: a frame was taken, or work is asked for."""
        if not self._times or self._times[-1] < self.now:
            self._times.append(self.now)
            while self.cfg.iq_horizon_s is not None and self._times[0] < self.now - self.cfg.iq_horizon_s:
                self._times.popleft()

    def _sweep_window(self, c: Channel) -> tuple | None:
        """(source, start, end, src_t0, stream time it was due) of the next search of this channel in source time, or None when its signal is not there yet (or gone).

        The search is made on the signal it was due on, however late the loop gets to it: the first frame after which the back-off was over and a window was there, with the
        newest box that had asked by then. A loop that keeps up works at that frame, so this is what it would have searched. (Until 2026-12-27 the window ended where the
        stream had got to when the work was done. What stood before a search in the queue, a waveform that is nowhere for one, and how busy the machine was decided which
        packets were looked at, and with them whether a channel was verified or confirmed.) Once the samples are gone (iq_horizon_s) the next frame that will do is taken.
        A look repeated after a rest (Channel.done) has no such frame: it reads the newest signal."""
        if c.last is None:
            return None
        if c.done or not c.asked:
            return self._window_at(c, c.last, self.now)
        self._note_time()                                  # (work may be asked for at a time no frame ended at)
        h, times = self.cfg.iq_horizon_s, self._times
        for i, (ta, d) in enumerate(c.asked):
            if h is not None and d.end < self.now - h or not c.waiting and d.end <= c.t1:
                continue
            over = d.src_t0 + d.source.duration - EPS if d.source is not None else math.inf       # the recording's end: no back-off is waited for after it
            tb = c.asked[i + 1][0] if i + 1 < len(c.asked) else math.inf
            for k in range(bisect.bisect_left(times, max(ta, min(c.next_ok, over))), len(times)):
                if times[k] >= tb:
                    break
                win = self._window_at(c, d, times[k])
                if win is not None:
                    return win
        return None

    def _window_at(self, c: Channel, d, now: float) -> tuple | None:
        """The window of a search of this channel made at stream time `now` for box `d`: it ends there (causal) and holds the box."""
        if d.source is None:
            return None
        h = self.cfg.iq_horizon_s
        if h is not None and d.end < self.now - h:
            return None
        src, dur = d.source, d.source.duration
        loc_now = min(dur, now - d.src_t0)
        ws = self._windows_of(c.waveform)
        acc = self._accumulates(c.waveform, d)
        L = min(max(ws[min(c.n, len(ws) - 1)] - (c.window_s if acc and c.n < len(ws) else 0.0), 1.5 * float(getattr(registry.verifier(c.waveform), "min_duration_s", 0.0) or 0.0)), dur)
        if loc_now < L - EPS:
            return None
        end = loc_now
        if d.t0 - d.src_t0 < end - L:                      # an old box: the window is put around it, on a grid of half
            end = max(L, min(loc_now, 0.5 * L * math.ceil((d.end - d.src_t0) / (0.5 * L))))      # windows, so that the channels of
                                                           # a batch read the same few cuts of the recording
        start = max(0.0, end - L)
        if h is not None and start < self.now - h - d.src_t0:
            if now < self.now:                             # its samples are going: a later frame has them all
                return None
            start = self.now - h - d.src_t0
        if acc:                                            # only what was not searched yet
            start = max(start, min(c.t1 - OVERLAP_S - d.src_t0, end))
        return (src, start, end, d.src_t0, now) if end - start >= 0.5 * L else None

    def _sweep_rested(self, c: Channel) -> bool:
        """The back-off after the last search is over, or the recording is: no more signal comes, and the longer window that is left reads what there is."""
        return c.next_ok <= self.now or (c.last is not None and c.last.source is not None and self.now - c.last.src_t0 >= c.last.source.duration - EPS)

    def _accumulates(self, w: str, d) -> bool:
        """The searches of this channel add up (LE data on a recording: pipeline.accumulate)."""
        return w == ACC_WAVEFORM and self.cfg.le_accumulate and self._channelizer_of(d.source) is not None

    def _windows_of(self, w: str) -> tuple:
        bw = float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0)
        ws = self.cfg.sweep_windows_wide_s if bw >= 5e6 else self.cfg.sweep_windows_narrow_s if 0 < bw < 100e3 else self.cfg.sweep_windows_s
        return self._beside_windows(w, ws) if w in self._beside else ws

    def _more_windows(self, c: Channel, dur: float) -> bool:
        """Another search of this channel would present clearly more signal than the longest so far."""
        ws = self._windows_of(c.waveform)
        if c.evidence is not None:                         # its searches add up: the recording's length does not bound them
            dur = math.inf
        if c.n >= len(ws) or min(ws[c.n], dur) < 1.5 * c.window_s:
            return False
        return True

    def _worth(self, c: Channel, seconds: float) -> bool:
        """Is another search of this channel expected to find sweep_min_per_s channels per second of work? One that is not comes behind the others, but it comes: what a machine is
        thought to need for it decides when it is made, not whether (until 2026-12-28 the channel was given up)."""
        return (not c.n or c.level >= Level.VERIFIED or self._windows_of(c.waveform) is self.cfg.sweep_windows_narrow_s or self.cost.sweep.get(c.waveform, [0])[0] < 10
                or self.cost.p_sweep(c.waveform, c.n) >= self.cfg.sweep_min_per_s * self.cost.sweep_cost(c.waveform, seconds))

    def _sweep_first(self, item: tuple) -> bool:
        """Does the best channel search listed go before this intake item? Before the re-examination of what is settled, once
        that has had check_min_share of the budget; before a measurement when it is expected to label more per second of work (a measurement labels nothing
        by itself: worth half a channel, at its learned seconds per entry)."""
        if item[0] == "recheck":
            return False
        if item[0] in ("spot", "child"):
            return self._check_s() > self.cfg.check_min_share * self._budget_total
        return self._top_sweep >= 0.5 / max(self.cost.stage1_entry_s, 1e-3)

    def _sweep_items(self, beside: bool = False) -> list[tuple]:
        """[(queue class, -score, "sweep", channel key)] of the channels due: something waits there, or a box admits a
        waveform never searched for, and the next window's signal exists. Scored as attempts are (V x P / C): V 1 for a
        channel no entry labels, 0.5 for one more waveform on a labelled one, weighted by how often it is seen. `beside`: those of the waveforms no box waits for (pipeline.beside), which are a queue of their own."""
        out = []
        held = sorted(c.fc for c in self._chan.values() if c.level >= Level.VERIFIED)
        for key, c in self._chan.items():
            if (c.waveform in self._beside) != beside:
                continue
            c.waiting = {i for i in c.waiting if i in self.ledger.entries and self.ledger.entries[i].state == "pending"}
            if c.last is None or not self._sweep_rested(c):
                continue
            refresh = c.done
            wait = self.cfg.resweep_after_s
            if wait is not None and c.evidence is not None:           # what it finds adds up: looked at again sooner, then less often
                wait = min(wait, self.cfg.le_again_s * 2 ** max(0, c.n - len(self._windows_of(c.waveform))))
            if refresh and (c.level >= Level.VERIFIED or wait is None or c.last.end <= c.t1 or self.now - c.t1 < wait):
                continue
            if not refresh and not c.waiting and c.last.end <= c.t1:
                continue                                   # nothing seen since the last look
            win = self._sweep_window(c)
            if win is None:
                continue
            kids = bool(c.waiting) and all(self.ledger.entries[i].kind == "child" for i in c.waiting)
            seen = max((self.persistence(self.ledger.entries[i]) for i in c.waiting), default=0.0)
            v = (1.0 if c.waiting and not self._labelled_at(c, held) else 0.5) * (0.5 + 0.5 * seen)
            p = self.cost.p_sweep(c.waveform, c.n, LIKELY.get(c.waveform, UNLIKELY) if beside else None)
            s = v * p / max(self.cost.sweep_cost(c.waveform, win[2] - win[1]), 1e-4)
            again = c.n > 0 and not c.waiting              # a longer look that no box waits for: behind the coexisting waveforms
            out.append((3 if refresh else 2 if kids else 1.1 if again or not self._worth(c, win[2] - win[1]) else 0, -s, "sweep", key))
        if not beside:
            self._top_sweep = max((-x[1] for x in out if x[0] == 0), default=0.0)
        return out

    @staticmethod
    def _labelled_at(c: Channel, held: list) -> bool:
        """Some packet waveform is held on this channel already (`held`: the centres of the held channels, sorted)."""
        half = 0.3 * float(getattr(registry.verifier(c.waveform), "bandwidth_hz", 0.0) or 0.0)
        i = bisect.bisect_left(held, c.fc - half)
        return i < len(held) and held[i] <= c.fc + half

    # ------------------------------------------------------------------ sweeps: the search
    def _sweep(self, keys: list[tuple]) -> int:
        """Search one waveform on these channels in one batched call and settle what waits there. Returns the channels
        searched."""
        from .grouped import run_stages_many
        from .scheduler import WindowSource
        w = keys[0][0]
        jobs, views, due, whens = [], {}, {}, []
        for key in keys:
            c = self._chan[key]
            win = self._sweep_window(c)
            if win is None:
                continue
            k = (id(win[0]), win[1], win[2], win[3])
            view = views.setdefault(k, WindowSource(win[0], win[1], win[2]))
            view.src_t0 = win[3]                           # the play its times belong to
            jobs.append((c, view, win[3]))
            due[key] = win[4]
            whens.append(win[4])
        if not jobs:
            return 0
        half = min(0.25 * float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 1e6), 0.25e6)
        if w in self._beside:
            half = self._beside_half(w, jobs[0][0].fc, half, jobs[0][1])
        ems = [Emission(source=view, f_lo=c.fc - half, f_hi=c.fc + half, snr_db=None) for c, view, _ in jobs]
        t0 = time.perf_counter()
        acc = self._accumulates(w, self._chan[keys[0]].last)
        res = self._sweep_acc(jobs, ems) if acc else run_stages_many(w, ems, None)
        dt = time.perf_counter() - t0
        share = dt / len(jobs)
        self.stats["sweeps"] += 1
        self.stats["sweep_channels"] += len(jobs)
        for t in sorted(set(whens)):                       # what was due at one frame is settled together, as of that frame, before what was due later (pipeline.due)
            ids = [i for i, x in enumerate(whens) if x == t]
            with self._at(t):
                self._swept_at(w, [jobs[i] for i in ids], [ems[i] for i in ids], [res[i] for i in ids], share, acc, due)
        return len(jobs)

    def _swept_at(self, w: str, jobs: list, ems: list, res: list, share: float, acc: bool, due: dict) -> None:
        """The results of the searches that were due at one frame: levels, what is still to be looked for, and what waited for them."""
        touched: dict = {}
        found: list = []
        self._link_batch(w, jobs, ems, res)
        order = sorted(range(len(jobs)), key=lambda i: -(res[i][1].integrity_bits if (res[i][1] is not None and res[i][1].ok) else 0.0))
        for i in order:                                    # the best decodes first: they teach the identities, and the neighbours of a
            c, view, st0 = jobs[i]                         # wide channel hear its packets
            v, d = res[i]
            at = self._named_channel(c, d)                 # 802.11b beacons say which channel their network is on
            level, hit = self._sweep_result(at, view=view, v=v, d=d, share=share, place=at is not c)
            self.cost.learn_sweep(w, share, view.duration, level >= Level.VERIFIED)
            c.n += 1
            c.window_s = c.window_s + view.duration if acc else max(c.window_s, view.duration)
            c.t1 = max(c.t1, st0 + view.w1)
            if level >= Level.VERIFIED:
                self.stats["sweep_found"] += 1
                found.append((at, view, st0, hit))
        for c, view, _ in jobs:                            # what is left to look for, knowing what the whole batch found
            if c.level == Level.CONFIRMED or (c.level == Level.VERIFIED and waveform_ceiling(w) <= Level.VERIFIED):
                c.done = True
            elif not self._more_windows(c, view.base.duration):
                c.done = True
                e = self.ledger.entries.get(c.eid)
                if e is not None and e.state == "pending" and e.stage == "swept":
                    self._settle(e, f"verified; not confirmed in {c.n} searches of the channel")
            else:
                c.next_ok = due[_key(w, c.fc)] + self.cfg.sweep_backoff_s * 2 ** (c.n - 1)       # (stream time: from the frame it was due at)
            while len(c.asked) > 1 and c.asked[1][0] <= due[_key(w, c.fc)]:
                c.asked.popleft()
            for eid in list(c.waiting):
                touched[eid] = True
            if c.done:
                c.waiting.clear()
        # (a) boxes that hold packets the searches found, wherever they wait
        if found:
            self._fold_packets(w, found)
            if self.cfg.keep_labels:
                self._basis_packets(w, found)
        # (b) boxes with nothing left to look for
        for eid in touched:
            e = self.ledger.entries.get(eid)
            if e is not None and e.stage == "sighted" and e.state == "pending":
                self._stage_at[eid] = max(self._stage_at.get(eid, -math.inf), self.now)
                self._resolve(e)

    @staticmethod
    def _sweep_acc(jobs: list, ems: list) -> list:
        """LE data: the new signal of each channel searched, and judged with everything found on that channel before."""
        out = []
        for (c, view, st0), both in zip(jobs, acc_search(ems)):
            if c.evidence is None:
                c.evidence = Evidence()
            if both is None:                               # (a cut too short, or an error the stage engine counted)
                out.append((None, None))
                continue
            c.evidence.add(both, st0 + view.w0, view.duration)
            out.append(c.evidence.judge(c.fc, st0 + view.w0))
        return out

    def _link_batch(self, w: str, jobs: list, ems: list, res: list) -> None:
        """Identity-linked evidence for the channels of a batch that did not confirm on their own (LiveClassifier._linked's rule):
        the identities the batch's own decodes confirmed count for its other channels; one demodulator call for all."""
        from ..core import stage_engine
        from ..core.blas import blas_threads
        self._links = {}
        dem = registry.demodulator(w)
        if not self.cfg.identity_links or not getattr(dem, "identity_linked", False):
            return
        from .confidence import is_confirmed
        for (c, _, _), (v, d) in zip(jobs, res):
            if d is not None and is_confirmed(d) and d.events:
                for g, info in dem.confirmed_identities(d.events, d.search).items():
                    self._known.setdefault(w, {}).setdefault(g, [info, set()])[1].add(c.eid or f"{w}@{c.fc:.0f}")
        todo = []
        for i, ((c, _, _), (v, d)) in enumerate(zip(jobs, res)):
            if v is not None and v.events and not is_confirmed(d):
                b = self._link_bound(w, v, exclude=c.eid or f"{w}@{c.fc:.0f}")
                if b is not None:
                    todo.append((i, b))
        if not todo:
            return
        t0 = time.perf_counter()
        try:
            with blas_threads(1), stage_engine.stage_scope():
                ds = [res[i][1] for i, _ in todo] if jobs[0][0].evidence is not None else \
                    dem.demod_many([ems[i] for i, _ in todo], [b[0] for _, b in todo])
        except Exception:  # noqa: BLE001
            ds = [None] * len(todo)
        self.linked_s += time.perf_counter() - t0
        for (i, b), d in zip(todo, ds):
            self._links[_key(w, jobs[i][0].fc)] = self._link_decode(w, b[0], d, b[1], b[2])

    def _named_channel(self, c: Channel, d) -> Channel:
        """The channel a result belongs to. The 802.11b receiver decodes networks tuned 5 or 10 MHz beside the search centre; their beacons
        carry their channel number (the DS Parameter Set). When no beacon names this channel, the result is that of the channel
        most of them name; without a beacon it stays here (and _sweep_result compares packet times with the neighbours')."""
        if c.waveform != "wifi_80211b_dsss" or d is None or not d.ok:
            return c
        ds = {int(k): int(n) for k, n in ((d.fields or {}).get("ds_channels") or {}).items() if str(k).isdigit() and 1 <= int(k) <= 13}
        if not ds or any(abs(2407e6 + 5e6 * k - c.fc) < 1.0 for k in ds):
            return c
        at = self._channel(c.waveform, 2407e6 + 5e6 * max(ds, key=lambda k: (ds[k], -abs(2407e6 + 5e6 * k - c.fc))))
        at.last = at.last or c.last
        self.stats["sweep_named"] += 1
        return at

    def _sweep_result(self, c: Channel, view, v, d, share: float, place: bool = False) -> tuple:
        """The ladder's reading of one channel's search, applied to the ledger. Returns (level, packets found). `place`: the result
        was searched for at another centre (_named_channel)."""
        from .confidence import ladder
        w = c.waveform
        level, conf, why = ladder(0.0, v, d)
        how = ""
        ln = self._links.pop(_key(w, c.fc), None)
        if ln is not None and (int(ln[0]), ln[1]) > (int(level), conf):
            level, conf, why, v, d = ln
            how = f"identity-linked:{w}"
        st0 = getattr(view, "src_t0", c.last.src_t0 if c.last is not None else 0.0)
        self._ask_places(w, v, view, st0, c.last.look if c.last is not None else "")
        if level >= Level.VERIFIED and level > c.level:    # what rests on the receiver's image of another emission is nothing found here
            v, d, some = self._own_finds(w, v, d, view, st0, c.last.look if c.last is not None else "")
            if some:
                level, conf, why = ladder(0.0, v, d)
                how = ""
                self.stats["copies_refused"] += level < Level.VERIFIED
        if level < Level.VERIFIED:
            return level, []
        packets = [x for x in (d.events or [])] if (d is not None and d.ok) else []
        groups = Counter(x.group for x in (v.events or [])) if v is not None else Counter()
        packets += [x for x in ((v.events or []) if v is not None else []) if x.log10_p is not None or groups[x.group] >= 2 or w not in _GROUPED]
        if _wide(w):
            spans = [(st0 + view.w0 + x.t0, st0 + view.w0 + x.t1) for x in packets]
            for o in self._chan.values():                  # the packets of the network next door, heard off centre: not a second one
                if o is not c and o.waveform == w and o.level >= Level.VERIFIED and o.packets and spans \
                        and abs(o.fc - c.fc) < registry.verifier(w).bandwidth_hz and _shared(spans, o.packets) >= 0.5:
                    self.stats["sweep_neighbours"] += 1
                    return Level.DETECTED, []
            c.packets = (c.packets + spans)[-2000:]
        if level <= c.level:
            return level, packets
        tgt = self._holder(w, c.fc)
        if tgt is None:
            tgt = self._host(c, view, packets)
        s = self._sight_of.get(tgt.eid) or (self.sight(c.last) if c.last is not None else None)
        if w in self._beside:
            rec = (self._aside(c.last).records.get(w) if c.last is not None else None) or self._beside[w][0]
        else:
            rec = (s.records.get(w) if s else None) or next((x for x in self.library.get("entries", []) if w in (x.get("waveforms") or [])), {})
        self._records.setdefault(rec.get("id", ""), rec)
        var = d.variant if (d is not None and d.ok and d.variant) else ""
        cl = Classification(label=rec.get("label", w) + (f"/{var}" if var else ""), level=level, confidence=conf, entry_id=rec.get("id", ""), variant=var,
                            waveform_id=w, attempts=[(w, level)], evidence=why, resolved_by=how)
        if v is not None:
            cl.verify.append(v)
            cl.verified_by = f"{w}: {v.evidence}"
        if d is not None:
            cl.demod.append(d)
            cl.payload, cl.encryption, cl.integrity_bits = d.payload, d.encryption, d.integrity_bits
            if d.ok:
                cl.verified_by = f"{w}: {d.evidence}"
        self._learn_identities(tgt, cl)
        tgt.attempts.append({"t": round(self.now, 4), "window_s": round(view.duration, 4), "level": level.name.lower(), "seconds": round(share, 4),
                             "waveforms": f"{w}:{level.name.lower()}", "why": "channel search: " + (why or "")[:140]})
        tgt.stage23_s += share
        self._won_view[tgt.eid] = view
        c.level, c.eid = level, tgt.eid
        if tgt.state == "pending":
            tgt.stage = "swept"
        self._verified(tgt, cl, None, place=((c.fc, float(registry.verifier(w).bandwidth_hz)), None) if place else None)
        held = self._holder(w, c.fc)
        if held is not None:
            c.eid = held.eid
            if held.state == "pending":
                c.waiting.add(held.eid)                    # verified: the next window may confirm it
        return level, packets

    def _host(self, c: Channel, view, packets: list) -> Entry:
        """The entry a newly verified channel is written to: the waiting one that holds most of its packets, else the one
        nearest to it; without any, a new entry from the box that asked for the channel."""
        rows = []
        half, near = 0.5 * float(getattr(registry.verifier(c.waveform), "bandwidth_hz", 0.0) or 0.0), c.waiting
        if c.waveform in self._beside:                     # no box waits for it: any that holds its packets and has no name yet
            near = [e.eid for e in self.ledger.overlap(c.fc - half, c.fc + half, ("pending",)) if e.level < Level.CANDIDATE and self._holds(e, view, packets)]
        for eid in near:
            e = self.ledger.entries.get(eid)
            if e is not None and (e.stage == "sighted" or near is not c.waiting and e.stage == "unmeasured"):
                rows.append((self._holds(e, view, packets), -abs(e.params.fc_hz - c.fc) - 0.1 * e.params.bw_hz, e.detections, eid))
        if rows:
            return self.ledger.entries[max(rows)[3]]
        d = c.last
        e = Entry(self.ledger.new_id(), [Footprint(d.f_lo, d.f_hi, d.bin_hz)], Params(d.fc, d.bw), stage="sighted", look=d.look, first_seen=self.now,
                  last_seen=self.now, detections=0, frames=1, parent=d.parent if d.parent in self.ledger.entries else "",
                  kind="child" if d.parent in self.ledger.entries else "detection")
        self.ledger.add(e)
        self._frame0[e.eid] = d.meta.get("look_frame", 0)
        self._evidence[e.eid] = deque([d])
        self._last_det[e.eid] = d
        self._sight_of[e.eid] = self.sight(d)
        self.stats["stacked"] += 1
        return e

    def _holds(self, e: Entry, view, packets: list) -> int:
        """How many of the entry's boxes hold one of these packets (time and frequency; padded by one row and one bin). A
        box much longer than the packets in it is another emission crossing them: at least a quarter of it must be on."""
        n = 0
        for d in self._evidence.get(e.eid, ()):
            if d.source is not view.base or d.src_t0 != view.src_t0:
                continue
            a, b = d.t0 - d.src_t0 - view.w0, d.end - d.src_t0 - view.w0
            pad, slack = d.row_s or 0.0, d.bin_hz
            on = sum(min(x.t1, b + pad) - max(x.t0, a - pad) for x in packets
                     if x.t0 < b + pad and x.t1 > a - pad and freq_overlaps(x.f_lo, x.f_hi, d.f_lo - slack, d.f_hi + slack))
            n += on >= 0.25 * (b - a)
        return n

    def _same_times(self, e: Entry, view, packets: list) -> bool:
        """One of the entry's boxes starts and ends with one of these packets (within two detector rows)."""
        for d in self._evidence.get(e.eid, ()):
            if d.source is view.base and d.src_t0 == view.src_t0:
                a, b, tol = d.t0 - d.src_t0 - view.w0, d.end - d.src_t0 - view.w0, 2.0 * (d.row_s or 0.0)
                if any(abs(x.t0 - a) <= tol and abs(x.t1 - b) <= tol for x in packets):
                    return True
        return False

    def _fold_packets(self, w: str, found: list) -> None:
        """Sighted and unmeasured entries whose newest box holds packets of a channel just verified are those packets."""
        for c, view, st0, packets in found:
            e = self.ledger.entries.get(c.eid)
            if e is None or not packets:
                continue
            half = 0.5 * float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0)
            wide = _wide(w)
            for o in self.ledger.overlap(c.fc - half, c.fc + half, ("pending",)):
                if o.eid == e.eid or o.stage not in ("sighted", "unmeasured") or o.level >= Level.CANDIDATE:
                    continue
                if wide and w not in o.sighting.get("waveforms", ()):
                    # inside a wide channel other emitters hop: a box that admits another waveform is left to its own searches,
                    # one that names nothing is a piece of a packet only when it starts and ends with it
                    if o.sighting.get("waveforms") or not self._same_times(o, view, packets):
                        continue
                elif not self._holds(o, view, packets):
                    continue
                self._fold(o, e, "folded_packets")
            if not wide:
                # and the fragments of the channel seen before it was held
                for o in self.ledger.overlap(c.fc - half, c.fc + half, ("pending",)):
                    ev = self._evidence.get(o.eid)
                    if o.stage == "unmeasured" and o.sighting.get("low") and not o.sighting.get("waveforms") and ev:
                        hits, _ = self.known(ev[-1])
                        if hits and hits[0].eid != o.eid:
                            self._fold(o, hits[0], "folded_channel")

    def _resolve(self, e: Entry) -> None:
        """A sighted entry after a search of one of its channels: folded when nothing is left to look for and a held
        channel explains it, handed to the measurement when nothing was found."""
        ev = self._seen_of(e.eid)
        s = self._sight_of.get(e.eid)
        if not ev or s is None:
            return
        hits, _ = self.known(ev[-1], s)
        hits = [h for h in hits if h.eid != e.eid]
        if hits:
            self._fold(e, max(hits, key=lambda h: (int(h.level), h.detections)), "folded_channel")
            return
        if any(not self._channel(w, f).done for w, f in s.keys):
            return
        if e.kind == "child" and len({w for w, _ in s.keys}) == len(set(s.waveforms)):
            self._drop_child(e, "channel searches found nothing: " + "|".join(s.waveforms))
            return
        e.stage = "unmeasured"
        e.sighting["searched"] = sorted({w for w, _ in s.keys} | set(e.sighting.get("searched") or ()))
        e.sighting["low"] = set(e.sighting["searched"]) >= set(s.waveforms)       # nothing left for stage 2: a descriptor at best
        self.stats["swept_nothing"] += 1
        self._guess_ask(e)

    def _searched(self, e: Entry) -> set:
        """The waveforms whose searches answer for this entry (its ladder does not repeat them): those its box admitted, searched
        for to the end, and those only its measurement named, when the channels they mean were searched for other boxes."""
        out = set(e.sighting.get("searched") or ())
        for w in e.waveforms if e.sighting else ():
            if w in self.cfg.sweep_waveforms and w not in out:
                fcs = registry.verifier(w).centres(Emission(source=_Rate(0.0, 0.0), f_lo=e.f_lo, f_hi=e.f_hi))
                if all((c := self._chan.get(_key(w, f))) is not None and (c.n or c.done) for f in fcs):
                    out.add(w)                             # (no channel of it for this box: a ladder would skip it)
        return out

    # ------------------------------------------------------------------ spot checks and warm-up, batched
    def _spot_channels(self) -> int:
        """The queued spot checks of entries held by a channel search, one batched call per waveform: does the entry's own
        verifier still find it on a window that ends at the detection? Yes: checked, no measurement (the other
        waveforms its boxes admit are looked for by the searches, _watch). No: the detection stays queued for the
        measured check (LiveClassifier._spot_check: the descriptor, then two misses in a row open a new entry). Returns the
        checks settled here (0: the next spot check is not of this kind)."""
        from ..core import stage_engine
        from ..core.blas import blas_threads
        from .scheduler import WindowSource
        jobs, rest = [], []
        share = self.cfg.check_min_share if self._top_sweep > 0 or self._any_low() else self.cfg.check_share
        left = share * self._budget_total - self._check_s()
        most = max(1, min(self.cfg.sweep_group_max, int(left / max(self._spot_cost, 1e-3))))       # what is left of the checks' share
        for d, eid in self._spots:
            e = self.ledger.entries.get(eid)
            if e is None or d.end < self._held_from():
                continue
            if len(jobs) < most and not d.meta.get("spot_missed") and (self._swept(e.waveform_id) or self._emitter_entry(e)) \
                    and e.level >= Level.VERIFIED and self._sweepable(d):
                L = max(self.cfg.spot_verify_min_s, spot_window(e.waveform_id), 1.5 * float(getattr(registry.verifier(e.waveform_id), "min_duration_s", 0.0) or 0.0))
                end = max(0.0, min(d.source.duration, self._came(d) - d.src_t0, max(d.end - d.src_t0, L)))
                if self._emitter_entry(e) and end < 0.9 * min(L, d.source.duration):
                    continue                               # a recording that just started: too little signal to miss anything
                jobs.append((d, e, WindowSource(d.source, max(0.0, end - L), end)))
            else:
                rest.append((d, eid))
        if not jobs:
            dropped = len(self._spots) - len(rest)
            self._spots.clear()
            self._spots.extend(rest)
            return dropped
        t0 = time.perf_counter()
        by: dict = {}
        for j in jobs:
            by.setdefault(j[1].waveform_id, []).append(j)
        missed = []
        for w, js in by.items():
            ems = [Emission(source=v, f_lo=e.fc - 0.25e6, f_hi=e.fc + 0.25e6) if e.channel else Emission(source=v, f_lo=d.f_lo, f_hi=d.f_hi) for d, e, v in js]
            if w == "lte_downlink" and self._emitter_entry(js[0][1]):          # on the carrier's own raster point (LiveEmitters)
                vs = [self._emit_lte(d, [Spot(w, e.fc, {}, e.fc, e.fc, 0.0)], v.w0, v.w1, decode=False)[0][1] for d, e, v in js]
            else:
                with blas_threads(1), stage_engine.stage_scope():
                    vs = registry.verifier(w).verify_many(ems, [None] * len(ems))
            for (d, e, _), v in zip(js, vs):
                self.stats["spot_verify_runs"] += 1
                if v.verified:
                    self._spot_suspect.pop(e.eid, None)
                    self.stats["spot_checks"] += 1
                    self.stats["spot_ok"] += 1
                else:
                    d.meta["spot_missed"] = True
                    missed.append((d, e.eid))
        self._spots.clear()
        self._spots.extend(missed + rest)
        self.stats["spot_batches"] += 1
        dt = time.perf_counter() - t0
        self.seconds["spot_verify"] += dt
        self._spot_cost = 0.5 * self._spot_cost + 0.5 * dt / len(jobs)
        return len(jobs)

    def _warm_up_sweeps(self, source) -> None:
        """Compile what stages 2 and 3 run on the device for the waveforms of the tuned band: the channel searches on a few
        channels at their first two windows, the others on one box of their record's width at two windows (a first LTE
        attempt spent 0.5 s compiling, and taught the scheduler that LTE costs 30 s per second of signal)."""
        from ..core import stage_engine
        from .grouped import run_stages_many
        from .scheduler import WindowSource, _min_duration
        if stage_engine.current_engine() != "device":
            return
        lo, hi, rate = source.fc - 0.45 * source.rate, source.fc + 0.45 * source.rate, _Rate(source.rate, source.fc)
        t0 = 0.0137 * source.duration                      # no window the stream will use
        seen: set = set()
        for e in self._whole.get("entries", []):
            band = next(((max(a, lo), min(b, hi)) for a, b in e.get("freq_ranges_hz", []) if a < hi and b > lo), None)
            if band is None or "bandwidth_hz" not in e:
                continue
            for w in list(e.get("waveforms") or []) + list(e.get("coexist") or []):
                ver = registry.verifier(w)
                if ver is None or w in seen:
                    continue
                seen.add(w)
                n, half = (8, 5e3) if self._swept(w) else (1, 0.5 * min(float(e["bandwidth_hz"].get("nominal", 0.0) or 0.0), band[1] - band[0]))
                mids = [band[0] + (x + 0.45) / n * (band[1] - band[0]) for x in range(n)]
                fcs = sorted({f for m in mids for f in ver.centres(Emission(source=rate, f_lo=m - half, f_hi=m + half))} | set(mids[:1])) if n > 1 else mids
                Ls = self._windows_of(w)[:2] if n > 1 else [max(self.cfg.first_window_s, 1.5 * _min_duration([w])) * self.cfg.window_growth ** k for k in (0, 1)]
                try:
                    for L in Ls:
                        view = WindowSource(source, t0, min(t0 + min(L, 0.5 * source.duration), source.duration))
                        run_stages_many(w, [Emission(source=view, f_lo=f - half, f_hi=f + half) for f in fcs[:8]], None)
                except Exception:  # noqa: BLE001  (a warm-up that fails changes nothing)
                    pass

    # ------------------------------------------------------------------ the measurement, last
    def _low(self) -> list[Entry]:
        """Unmeasured entries a measurement can at best describe, the most promising first: boxes some record admits before
        boxes none does, then the most unlabelled spectrum x sightings per second of work."""
        out = [e for e in self.ledger.entries.values() if e.state == "pending" and e.stage == "unmeasured" and e.sighting.get("low") and not self._gone(e)]
        out.sort(key=lambda e: (e.kind == "child", not e.sighting.get("admits"), self._spot_labelled(e), -e.detections, e.first_seen))
        return out

    def _any_low(self) -> bool:
        return any(e.stage == "unmeasured" and e.state == "pending" and e.sighting.get("low") and not self._gone(e) for e in self.ledger.entries.values())

    def intake_summary(self) -> dict:
        """Detections by what became of them at the gate, and the pending entries by what they wait for."""
        pend = [e for e in self.ledger.entries.values() if e.state == "pending"]
        return {"detections": dict(self.why),
                "entries_folded": {k: self.stats[k] for k in ("folded_packets", "folded_channel", "merged_into_entry", "merged_pending", "merged_on_verify",
                                                                "merged_into_carrier", "merged_into_channel", "folded_emitter")},
                "queued": dict(Counter(self._waits_for(e) for e in pend)),
                "inside_boxes": {k[5:]: self.stats[k] for k in ("emit_scans", "emit_searches", "emit_channels", "emit_found", "emit_released")},
                "measured": self.stats["measured"], "sweeps": self.stats["sweeps"], "channels_searched": self.stats["sweep_channels"]}

    def _waits_for(self, e: Entry) -> str:
        if e.stage == "sighted":
            return "sighted, waiting for the search of the channels under it" if e.sighting.get("emit") else "sighted, waiting for a search of its channel"
        if e.stage == "swept":
            return "verified, waiting for a longer search"
        if e.stage == "unmeasured":
            if self._gone(e):
                return GONE
            if not e.sighting.get("low"):
                return "unmeasured"
            return "unmeasured, its channels searched without success" if e.sighting.get("searched") else "unmeasured, names no waveform to test"
        return "measured"


def _key(w: str, fc: float) -> tuple:
    """The key of a channel: its centre to the hertz where the waveform places its channels itself; where the box's centre is
    the channel (P25, DMR) to a twentieth of the channel, so that boxes drawn a little differently ask for one search."""
    return (w, round(fc / _key_step(w)))


@lru_cache(maxsize=None)
def _key_step(w: str) -> float:
    from .scheduler import _channelized
    ver = registry.verifier(w)
    return 1.0 if _channelized(ver) else max(1.0, 0.05 * float(getattr(ver, "bandwidth_hz", 0.0) or 0.0))


def _wide(w: str) -> bool:
    """A waveform whose channel is wide enough to hold others' (Wi-Fi)."""
    return float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0) >= 5e6


def _shared(a: list, b: list) -> float:
    """The share of the packets `a` ((t0, t1), stream time) that overlap one of `b` for at least half their length."""
    b = sorted(b)
    starts = [x[0] for x in b]
    longest = max(y - x for x, y in b)
    n = 0
    for x, y in a:
        i = bisect.bisect_left(starts, x - longest)
        while i < len(b) and b[i][0] < y:
            if min(y, b[i][1]) - max(x, b[i][0]) >= 0.5 * (y - x):
                n += 1
                break
            i += 1
    return n / max(len(a), 1)


_GROUPED = ("bluetooth_le_data",)          # a packet of these counts only with another of its group (one access address)


class _Rate:
    """The two facts of a source the centre rules read."""

    def __init__(self, rate: float, fc: float):
        self.rate, self.fc = rate, fc
