"""File mode without a clock (phase 23E; since 2026-12-29 what `nacw classify` does unless it is given `--quick`): the comb asks every channel of every built waveform that a box could be.

The ladder asks the waveforms the look-up proposes for a box as the detector drew it; the emitter search asks the channels of a list of waveforms where boxes cover them. After both, `comb`
goes through what is left: for every box nothing explains yet, every waveform of every record whose bands hold it, on every channel of that waveform the box touches. Each channel is searched once,
over the whole recording, whatever the number of boxes on it, and the result goes into the pool all boxes are labelled from (pipeline.boxes). What an earlier search asked is not asked again
(pipeline.asks).

  explained   something confirmed lies in the box and the box is not clearly too wide for it (phase 21T's rule, tighten.wide_for).
  channels    `Plan`: a verifier's own centres (fixed, set, raster, or its centres()); the bands of the open boxes joined, for one that finds its carriers in the band it is given (a verify()
              of its own); else where the energy is: the box cut at the resolution of the waveform's width (subchannels.split_box), each piece of about that width at its power centroid.
              Channels of a `fixed:` or `set:` rule are known places: they are asked wherever the recording holds them.
              A verifier with a channel plan of its own (its centres() answers there and nowhere else) is asked wherever its plan holds the box, whatever the band's record lists: 802.11ax at 2.4 GHz.
  riders      a waveform a record lists under `coexist:` that is no packet of its own (a tone, a sideband) is asked where the record's main waveform was found.
  own time    what is on for as long as it is looked at (a cell, a station) is judged by a tenth of a second of its channel, and a burst of it owns too little of that. A box that nothing
              explains is asked such waveforms on its own time (`own_time`); that it is not a carrier there all the time is shown by the same channel beside the box: nothing may be found there.
  under       a confirmed box is not the end of it: a second emitter can lie under the first (a cell on an unlicensed channel that Wi-Fi holds as well). When every open box is done, the explained ones
              are asked the same way, last of all, and what is found there stands beside the name they have (`also`, `contains`), never in its place.
  order       the cheapest first; after each, the boxes it explained leave, and channels only they touched are dropped.
  price       a find on a channel pays for W x c looks: W waveforms planned for a box, c channels of this one in it, the largest product over the boxes on the channel, times ROUNDS (open boxes, riders, own time, under). So all that the
              comb asks of a box adds no more than one waveform's 10^-4 to its chance of a false name, and a false "confirmed" stays at 2^-24.
  budget      `Budget`: when the seconds are over, what is left is not asked and is listed.
  limits      in the bands of pipeline.limits nothing is asked but what the table names there, whatever records and verifiers say; what is dropped is counted (`band_limited`) and named in the box.
  no level    a waveform whose ceiling is a best guess (Verifier.ceiling: ExpressLRS, a wireless microphone's tone) is not asked: no answer of its test could name a box, and "asked, nothing shown" is no
              evidence for or against it. The box lists it in `unasked` ("<waveform>:best_guess_only").
"""
from __future__ import annotations

import bisect
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import registry
from ..core.types import Emission, Level, OutOfSpan
from . import limits
from .asks import Notes, noting
from .emitters import BURIED, PEAKS, UNBOXED, Spectrum, _apart, _judge, band_of, find_rare

OWN_TIME = "search on a box's own time"
ROUNDS = 4                    # the kinds of question a box can get here (module docstring): each pays for all
BATCH = 16                    # channels asked in one call: the budget is looked at between calls
SAME_PLACE = 0.1              # a waveform without channels is asked so that no piece lies farther than this share of its cut from a centre asked (Verifier.centre_tolerance) ...
TOLERANCE = {w: 0.25 for w in ("dmr", "flex", "itron_ert", "lora_us915", "nxdn", "p25_phase1", "p25_phase1_lsm", "p25_phase2_tdma_outbound", "pocsag")}      # ... measured on the
#                             test transmitters at 20 dB: up to 0.3 found in 6 of 6 cases and with all the check bits it has on its centre (tests/test_thorough.py). Not Wi-SUN, which loses half of its at 0.25
TOLERANCE |= {w: 0.25 for w in ("analog_video_fpv", "edacs_control", "iem_ifb_fm_stereo", "meteor_m_lrpt", "microwave_oven", "motorola_type2_control", "neptune_r900", "sensor_telemetry_433")}      # the same, 2026-12-28
TOLERANCE |= {"itron_idm": 0.2, "packet_9600_g3ruh": 0.15, "radiosonde_imet4": 0.15, "radiosonde_dfm": 0.05}      # a step of 0.05 below the farthest at which nothing is lost
PIECE_MIN, PIECE_MAX = 0.15, 1.2     # a piece of a box is worth asking from this share of the emission's stated width to this share of the cut
SPLITS_ALWAYS_ON = 3          # boxes of one band of an always-on track that are cut to find its pieces
BANDS_MAX = 4.0               # a verifier that searches a band is given at most this many of its nominal widths at once ...
BANDS_OVERLAP = 0.5           # ... overlapping by this many
ON_CARRIERS = {"fm_broadcast", "hd_radio_fm", "atsc_tv", "atsc3_tv", "noaa_weather_radio", "lte_downlink", "lte_m", "nr_fr1_dl", "nbiot", "eas_same_afsk"}      # stations and
#                             cells, and what rides on them: their channels need the rules of pipeline.emitters (a strong station's skirts, a carrier's raster)


GUESS_WORD = "best_guess_only"       # after a waveform in `unasked`


class Budget:
    """Seconds since it was made; `over()` once they are used up. None: no limit."""

    def __init__(self, seconds: float | None = None):
        self.seconds, self.t0 = seconds, time.perf_counter()

    def used(self) -> float:
        return time.perf_counter() - self.t0

    def over(self) -> bool:
        return self.seconds is not None and self.used() >= self.seconds


@dataclass
class Ask:
    """One channel of one waveform: what to cut, the open boxes that touch it, what a find on it pays for."""

    waveform: str
    entry: dict
    f: float
    f_lo: float                # the emission handed to the stages
    f_hi: float
    boxes: list = field(default_factory=list)       # indices of open boxes
    looks: int = 1
    known: bool = False        # a known place: asked without a box
    result: tuple | None = None                     # (v, d) once asked, until `keep` has read them
    asked: bool = False
    ran: bool = False                               # ... and it could be: a stage did not skip
    verified: bool = False


@dataclass
class Combed:
    """What the comb did: its asks, the emitters found on channels of their own, the figures for run.json."""

    asks: list
    emitters: list
    stats: dict
    boxes: list                # id of the region of box k
    spectrum: object = None    # the averaged spectrum the emitter rules read, made here where the emitter search had no need of one
    absent: dict = field(default_factory=dict)      # id of a region -> waveforms no piece of it is as wide as
    waited: set = field(default_factory=set)        # id of the asks the budget cut off
    limited: dict = field(default_factory=dict)     # id of a region -> waveforms pipeline.limits kept from being asked there
    guesses: dict = field(default_factory=dict)     # waveform whose ceiling is a best guess -> the bands of its records


# ------------------------------------------------------------------------------------------------ channels
def width_of(ver) -> float:
    """The width an emission of this waveform has, as its verifier states it."""
    ex = getattr(ver, "extent", None)
    return float(getattr(ex, "band_hz", 0.0) or getattr(ver, "occupied_hz", 0.0) or ver.bandwidth_hz)


def _at(ver, source, f: float) -> list[float]:
    """The centres the verifier tries for a narrow box at f."""
    w = 0.25 * width_of(ver)
    return [float(x) for x in ver.centres(Emission(source=source, f_lo=f - 0.5 * w, f_hi=f + 0.5 * w))]


def kind_of(ver, source=None, bands: list = ()) -> str:
    """How this waveform's channels are found: "fixed" (its centre rule names them), "centres" (a raster, or a plan its own centres() has), "all" (it goes through the recording by itself), "band" (it
    searches the band it is given), "energy" (it takes the centre it is given)."""
    from ..stage2_verify.base import Verifier
    rule = ver.centre_rule.split(":")[0]
    if rule in ("fixed", "set"):
        return "fixed"
    own = type(ver).centres is not Verifier.centres
    if rule in ("raster", "grid"):
        return "centres"
    if not own:
        return "band" if type(ver).verify is not Verifier.verify else "energy"
    if source is None or not bands:
        return "centres"
    probes = [lo + q * (hi - lo) for lo, hi in bands for q in (0.0713, 0.2371, 0.4397, 0.6143, 0.8317)]
    got = [(f, _at(ver, source, f)) for f in probes]
    if any(len(c) == 1 and abs(c[0] - f) < 1e-3 for f, c in got):
        return "energy"
    return "all" if len(got[0][1]) > 1 and all(c == got[0][1] for _, c in got) else "centres"


def plan_of_its_own(ver, source) -> bool:
    """Does centres() answer inside a plan only? Then the plan says where the waveform can be."""
    return ver.centre_rule.split(":")[0] == "box" and kind_of(ver) == "centres" and not any(_at(ver, source, f) for f in (3.33e6, 20.013e6, 99.77e9))


def known_places(ver) -> list[float]:
    """The channels a verifier's rule names, boxes or not (`fixed:`, `set:`)."""
    parts = ver.centre_rule.split(":")
    if parts[0] == "fixed":
        return [float(parts[1])]
    return [float(x) for x in parts[1].split(",")] if parts[0] == "set" else []


def channels_in(ver, source, bands: list) -> list[float]:
    """Every centre the verifier would try for a narrow box anywhere in the bands [(lo, hi)]."""
    if kind_of(ver) == "fixed":
        return [f for f in known_places(ver) if any(lo <= f <= hi for lo, hi in bands)]
    step, out = ver.bandwidth_hz / 8, set()
    for lo, hi in bands:
        for k in range(int((hi - lo) / step) + 1):
            out.update(_at(ver, source, min(lo + (k + 0.5) * step, hi)))
    return sorted(f for f in out if any(lo <= f <= hi for lo, hi in bands))


def guess_only(w: str) -> bool:
    """Can no result of this waveform's stages reach verified, by design?"""
    from .ledger import waveform_ceiling
    return waveform_ceiling(w) <= Level.CANDIDATE


def is_packet(ver) -> bool:
    from ..core.extent import BURST
    return getattr(getattr(ver, "extent", None), "time", "") == BURST


def tolerance(ver) -> float:
    """How far from a centre asked an emission may lie, Hz."""
    share = getattr(ver, "centre_tolerance", None)
    return ver.bandwidth_hz * (TOLERANCE.get(ver.waveform_id, SAME_PLACE) if share is None else share)


class Pieces:
    """Where the energy of a box is, at the resolution of a waveform's width: [(centre, width, resolution)], each box cut once per octave of width. A short box shows
    no finer than a few times 1 / its length."""

    def __init__(self, source):
        self.source, self.kept, self.seconds = source, {}, 0.0

    def of(self, key, box: tuple, width: float) -> list:
        from .subchannels import split_box
        t0, t1, lo, hi = box
        octave = int(math.floor(math.log2(width)))
        if (key, octave) not in self.kept:
            t = time.perf_counter()
            try:
                kids, said = split_box(self.source, lo, hi, t0, t1, None, max_children=256, width_hz=2.0 ** octave)
            except OutOfSpan:
                kids = []
            self.kept[key, octave] = [(0.5 * (k["f_lo"] + k["f_hi"]), k["f_hi"] - k["f_lo"], said["res_hz"]) for k in kids]
            self.seconds += time.perf_counter() - t
        return self.kept[key, octave]


# ------------------------------------------------------------------------------------------------ the plan
class Plan:
    """The asks of a recording: for every open box every waveform its place allows, on every channel it touches (module docstring)."""

    def __init__(self, source, library: dict, boxes: list, notes: Notes, always_on: set = frozenset()):
        self.source, self.boxes, self.notes, self.always_on, self.library = source, boxes, notes, always_on, library
        self.span = (source.fc - 0.5 * source.rate, source.fc + 0.5 * source.rate)
        self.pieces = Pieces(source)
        self.main: dict = defaultdict(list)                  # waveform -> records it stands in for itself
        self.riders: dict = defaultdict(list)                # waveform -> records it rides in
        self.guesses: dict = defaultdict(list)               # waveform that cannot verify -> the bands of its records
        self.limited: dict = defaultdict(set)                # waveform -> what pipeline.limits dropped of it: channels, or boxes where no channel was looked for
        self.limited_in: dict = defaultdict(set)             # box -> waveforms dropped there
        for e in library["entries"]:
            if e.get("kind") == "cross_track" or e.get("relative_to_capture_center"):
                continue
            if any(lo < self.span[1] and hi > self.span[0] for lo, hi in e.get("freq_ranges_hz", [])):
                co = set(e.get("coexist") or [])
                for w in dict.fromkeys([*(e.get("waveforms") or []), *co]):
                    if registry.verifier(w) is not None and w not in ON_CARRIERS and guess_only(w):
                        self.guesses[w] += e["freq_ranges_hz"]
                    elif registry.verifier(w) is not None and w not in ON_CARRIERS:
                        (self.riders if w in co and not is_packet(registry.verifier(w)) else self.main)[w].append(e)
        self.planned: dict = {}                              # waveform -> its channels, where it has a plan of its own
        everywhere: dict = defaultdict(list)
        for e in library["entries"]:
            for w in dict.fromkeys([*(e.get("waveforms") or []), *(e.get("coexist") or [])]):
                everywhere[w].append(e)
        for w, es in everywhere.items():
            ver = registry.verifier(w)
            if ver is not None and w not in ON_CARRIERS and w not in self.riders and not guess_only(w) and plan_of_its_own(ver, source):
                cs = [f for f in channels_in(ver, source, [self.span])]
                if cs:
                    self.planned[w] = cs
                    self.main[w] = es
        self._channels: dict = {}
        self._kinds: dict = {}
        self.absent: dict = defaultdict(list)                # box -> waveforms no piece of it is as wide as

    def kind(self, w: str) -> str:
        if w not in self._kinds:
            self._kinds[w] = kind_of(registry.verifier(w), self.source, self.bands(w))
        return self._kinds[w]

    def bands(self, w: str) -> list:
        if w in self.planned:
            half = 0.5 * width_of(registry.verifier(w))
            return [(f - half, f + half) for f in self.planned[w]]
        return [(max(lo, self.span[0]), min(hi, self.span[1])) for e in [*self.main.get(w, []), *self.riders.get(w, [])] for lo, hi in e["freq_ranges_hz"]
                if min(hi, self.span[1]) > max(lo, self.span[0])]

    def entry(self, w: str, f: float) -> dict:
        es = [*self.main.get(w, []), *self.riders.get(w, [])]
        here = next((e for e in es if any(lo <= f <= hi for lo, hi in e["freq_ranges_hz"])), None)
        if here is None and w in self.planned:                # its plan holds the place, its records do not: the record of its family there
            fam = [e for e in self.library["entries"] if e.get("kind") != "cross_track" and any(lo <= f <= hi for lo, hi in e.get("freq_ranges_hz", []))]
            kin = {x for e in es for x in [*(e.get("waveforms") or []), *(e.get("coexist") or [])]}
            here = max(fam, key=lambda e: len(kin & {*(e.get("waveforms") or []), *(e.get("coexist") or [])}), default=None)
            here = here if here is not None and kin & {*(here.get("waveforms") or []), *(here.get("coexist") or [])} else None
        return here or es[0]

    def holds(self, ver, f: float) -> bool:
        """Does the recording hold the channel at f, a tenth of its width at the edge aside? (Of the emission, not of the cut around it: a recording of one Wi-Fi channel is as wide as the cut.)"""
        return abs(f - self.source.fc) + 0.4 * width_of(ver) <= 0.5 * self.source.rate

    def drop(self, w: str, what, k=None) -> None:
        """An ask pipeline.limits does not allow: counted, and named in the box."""
        self.limited[w].add(what)
        if k is not None:
            self.limited_in[k].add(w)

    def asks(self, w: str, ks: list) -> list[Ask]:
        """The channels of waveform w that the boxes `ks` touch and nothing searched yet."""
        ver = registry.verifier(w)
        bands = self.bands(w)
        kind, wide = self.kind(w), width_of(ver)
        ks = [k for k in ks if any(lo < self.boxes[k][3] and hi > self.boxes[k][2] for lo, hi in bands)] if w not in BURIED else []
        if w in UNBOXED and kind not in ("fixed", "centres") and self.notes.by.get(w):      # the emitter search went through every channel it has, box or no box, over the whole recording
            return []                                         # (of the others each channel is noted: the few at the edge of the recording it leaves out are asked)
        out: dict = {}

        def add(f, k=None, half=None, known=False):
            a = out.get(f)
            if a is None:
                h = 0.5 * wide if half is None else half
                if limits.barred(w, f - h, f + h):
                    return self.drop(w, round(f), k)
                a = out[f] = Ask(w, self.entry(w, f), f, f - h, f + h, known=known)
            if k is not None and k not in a.boxes:
                a.boxes.append(k)
        if kind == "all":                                     # one ask: it goes through the recording's band by itself
            if not ks or self.notes.by.get(w):
                return []
            lo, hi = max(self.span[0], min(b[0] for b in bands)), min(self.span[1], max(b[1] for b in bands))
            if limits.barred(w, lo, hi):
                for k in ks:
                    self.drop(w, round(0.5 * (lo + hi)), k)
                return []
            return [Ask(w, self.entry(w, 0.5 * (lo + hi)), 0.5 * (lo + hi), lo, hi, list(ks))]
        if kind in ("fixed", "centres"):
            if w not in self._channels:
                self._channels[w] = self.planned.get(w) or (channels_in(ver, self.source, bands) if bands else [])
            cs = [f for f in self._channels[w] if self.holds(ver, f)]
            for k in ks:
                lo, hi = self.boxes[k][2:4]
                need = 0.5 * min(wide, hi - lo)
                for f in cs[bisect.bisect_left(cs, lo - 0.5 * wide): bisect.bisect_right(cs, hi + 0.5 * wide)]:
                    if min(hi, f + 0.5 * wide) - max(lo, f - 0.5 * wide) >= need:
                        add(f, k)
            if kind == "fixed" and w in self.main:
                for f in cs:
                    add(f, known=True)
        elif kind == "band":
            for lo, hi, on in self._joined(ks, self._allowed(w, bands, ks), ver):
                f = 0.5 * (lo + hi)
                for k in on:
                    add(f, k, 0.5 * (hi - lo))
        else:
            self._energy(ver, wide, self._allowed(w, bands, ks), ks, add)
        tol = max(tolerance(ver) if kind == "energy" else 0.0, 1.0)
        return [a for _, a in sorted(out.items()) if not self.notes.asked(w, a.f, tol)]

    def _allowed(self, w: str, bands: list, ks: list) -> list:
        """The parts of the bands pipeline.limits leaves this waveform. A box that reaches into the rest counts as one ask dropped: which channels it would be is not looked for there (that takes samples)."""
        out = limits.outside(w, bands)
        for k in ks if out != bands else []:
            lo, hi = self.boxes[k][2:4]
            if any(limits.barred(w, max(a, lo), min(b, hi)) for a, b in bands if min(b, hi) > max(a, lo)):
                self.drop(w, ("box", k), k)
        return out

    def _joined(self, ks: list, bands: list, ver) -> list:
        """The bands of boxes joined, inside the records' bands, in stretches of at most BANDS_MAX nominal widths: [(lo, hi, boxes)]."""
        runs: list = []
        for lo, hi, k in sorted((max(a, self.boxes[k][2]), min(b, self.boxes[k][3]), k) for k in ks for a, b in bands if min(b, self.boxes[k][3]) > max(a, self.boxes[k][2])):
            if runs and lo <= runs[-1][1]:
                runs[-1][1] = max(runs[-1][1], hi)
            else:
                runs.append([lo, hi])
        out, longest, lap = [], BANDS_MAX * ver.bandwidth_hz, BANDS_OVERLAP * ver.bandwidth_hz
        for lo, hi in runs:
            n = 1 if hi - lo <= longest else int(math.ceil((hi - lo - lap) / (longest - lap)))
            step = (hi - lo - longest) / (n - 1) if n > 1 else 0.0
            for i in range(n):
                a, b = (lo, hi) if n == 1 else (lo + i * step, lo + i * step + longest)
                on = [k for k in ks if self.boxes[k][2] < b and self.boxes[k][3] > a]
                if on:
                    out.append((a, b, on))
        return out

    def _energy(self, ver, wide: float, bands: list, ks: list, add) -> None:
        tol = tolerance(ver)
        cut: dict = defaultdict(list)                          # (track, band) of an always-on track -> its boxes
        for k in ks:
            tid = self.boxes[k][4]
            cut[(tid, round(self.boxes[k][2]), round(self.boxes[k][3])) if tid in self.always_on else k].append(k)
        at: dict = {}                                         # box -> centres
        for same in cut.values():
            some = same if len(same) <= SPLITS_ALWAYS_ON else [same[0], same[len(same) // 2], same[-1]]
            got = []
            for k in some:
                t0, t1 = self.boxes[k][:2]
                for lo, hi in limits.outside(ver.waveform_id, [self.boxes[k][2:4]]):       # no sample of a band the waveform is kept out of is read to cut a box
                    if hi - lo <= PIECE_MAX * ver.bandwidth_hz:
                        got.append(0.5 * (lo + hi))
                    got += [f for f, w, res in self.pieces.of((k, lo, hi), (t0, t1, lo, hi), wide) if PIECE_MIN * wide <= w <= PIECE_MAX * ver.bandwidth_hz + 2 * res]
            for k in same:
                at[k] = got
        runs: list = []                                       # pieces no more than two tolerances apart: one channel, midway
        for f in sorted(f for fs in at.values() for f in fs):
            if any(lo <= f <= hi for lo, hi in bands) and abs(f - self.source.fc) < 0.5 * self.source.rate and _at(ver, self.source, f):
                if not runs or f - runs[-1][0] > 2 * tol:
                    runs.append([f, f])
                runs[-1][1] = f
        first = [r[0] for r in runs]
        for k, fs in at.items():
            if not fs and ver.waveform_id not in self.limited_in.get(k, ()):
                self.absent[k].append(ver.waveform_id)
            for f in fs:
                i = bisect.bisect_right(first, f) - 1
                if i >= 0 and f <= runs[i][1]:
                    add(0.5 * sum(runs[i]), k)


def charge(asks: list) -> None:
    """What a find on each channel pays for: the largest W x c over the boxes on it (module docstring); a known place no box touches, every such place."""
    waves, count = defaultdict(set), defaultdict(int)
    for a in asks:
        for k in a.boxes:
            waves[k].add(a.waveform)
            count[k, a.waveform] += 1
    free = [a for a in asks if not a.boxes]
    for a in asks:
        a.looks = ROUNDS * max((len(waves[k]) * count[k, a.waveform] for k in a.boxes), default=max(len(free), 1))


# ------------------------------------------------------------------------------------------------ the comb
def explained(em, boxes: list, cells: list, ks) -> set:
    """Of the boxes `ks` those in which something confirmed lies that they are not too wide for."""
    from .tighten import wide_for
    return {k for k in ks if any(e.level == Level.CONFIRMED and not any(wide_for(e, boxes[k][:4], cells[k])) for e in em.in_box(boxes[k][:4], cells[k]))}


def comb(capiq, tracks: list, rows: list[dict], library: dict, observed, pool, found: list, sp, notes: Notes, budget: Budget, quiet: bool = True) -> Combed:
    """Ask what is left to ask of the boxes nothing explains (module docstring). Results go into `pool`; returns what was asked and found."""
    from .attribution import Support
    from .grouped import run_stages_many
    from .tighten import Emissions
    t_start = time.perf_counter()
    rare, rare_asked, n_rare, rare_limited = [], {}, 0, {}
    late_rare = budget.over()                                 # not even the seldom drawn stations and cells were asked for
    if not late_rare and any(t.regions for t in tracks):
        rare, sp2, rare_asked, rare_limited = find_rare(capiq, tracks, found, library, observed, 5)
        every = [(x.t0, x.t0 + x.dur, x.f_lo, x.f_hi, t.tid, x) for t in tracks for x in t.regions]
        n_rare = len(rare)
        rare = [e for e in rare if there_all_the_time(capiq, e, every, observed)]
        found += rare
        sp = sp or sp2
    rare_s = round(time.perf_counter() - t_start, 2)
    whole = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    boxes, cells, always, settled = [], [], set(), set()
    for t, r in zip(tracks, rows):                            # those named by their spacing (a spur comb: Track.forced_label) are asked too: that name is a guess
        if t.regions and Support.of(t, observed).always_on:
            always.add(t.tid)
            cl = r.get("_class")
            if cl is not None and cl.level == Level.CONFIRMED and t.bw <= 1.5 * width_of(registry.verifier(cl.waveform_id) or registry.demodulator(cl.waveform_id)):
                settled.add(t.tid)
        for x in t.regions:
            boxes.append((x.t0, x.t0 + x.dur, x.f_lo, x.f_hi, t.tid, x))
            cells.append((float(x.row_s), float(x.bin_hz)))
    first = {k for k, b in enumerate(boxes) if b[4] in settled}
    first |= explained(Emissions(pool, found, sp), boxes, cells, [k for k in range(len(boxes)) if k not in first])
    left = [k for k in range(len(boxes)) if k not in first]
    plan = Plan(whole, library, boxes, notes, always)
    by_wave = {w: plan.asks(w, left) for w in sorted(plan.main)}
    asks = [a for xs in by_wave.values() for a in xs]
    charge(asks)
    rate: dict = {}
    stats: dict = {"boxes": len(boxes), "explained_before": len(first), "stations_and_cells_asked": rare_asked, "stations_and_cells_unasked": late_rare, "stations_and_cells_found": len(rare), "stations_and_cells_in_bursts": n_rare - len(rare), "stations_and_cells_seconds": rare_s, "asks": {}, "found": defaultdict(int), "seconds_by_waveform": defaultdict(float)}
    open_, emitters, unasked, waited = set(left), [], defaultdict(int), set()
    file_boxes = [b[:4] for b in boxes]
    held: dict = defaultdict(list)                            # finds of a waveform that answers on neighbouring channels, until all are in

    places = False                                            # after the open boxes: the known places no box touches
    under = False                                             # the last round: the boxes something explains

    def still(a) -> bool:
        return not a.asked and id(a) not in waited and (under or places and a.known and not a.boxes or bool(open_ & set(a.boxes)))

    def price(ws) -> float:
        out = 0.0
        for w in ws:
            ver = registry.verifier(w)
            out += sum(map(still, by_wave[w])) * (rate[w] if w in rate else 0.1 * float(ver.cost) * max(ver.bandwidth_hz, 1e5) / 1e6 * whole.duration)
        return out

    def run(ws) -> None:
        nonlocal open_
        through(ws)
        hit = {k for w in ws for k in apart(w)} & open_
        if hit:
            open_ -= explained(Emissions(pool, found, sp), boxes, cells, hit)

    def through(ws) -> None:
        """The channels of these waveforms, which cut the same bands: a batch of channels for all of them, then the next batch."""
        nonlocal open_
        at: dict = defaultdict(dict)                           # channel -> waveform -> its ask
        for w in ws:
            for a in by_wave[w]:
                at[a.f, a.f_lo, a.f_hi][w] = a
        places = sorted(at)
        for i in range(0, len(places), BATCH):
            cuts: dict = {}
            hit: set = set()
            for w in ws:
                here = [at[p][w] for p in places[i: i + BATCH] if w in at[p] and still(at[p][w])]
                if not here:
                    continue
                if budget.over():
                    late = [a for x in ws for a in by_wave[x] if still(a)]
                    for a in late:
                        unasked[a.waveform] += 1
                    waited.update(map(id, late))
                    return
                t0 = time.perf_counter()
                ems = [Emission(source=whole, f_lo=a.f_lo, f_hi=a.f_hi, meta={"boxes": file_boxes, **({"spans": _spans([boxes[k] for k in a.boxes])} if a.boxes else {})}) for a in here]
                for a, e in zip(here, ems):
                    e.cache.update(cuts.get(a.f, {}))
                for a, e, (v, d) in zip(here, ems, run_stages_many(w, ems)):
                    if len(ws) > 1:
                        cuts.setdefault(a.f, {}).update({k: c for k, c in e.cache.items() if isinstance(k, tuple) and k[0] == "extract"})
                    if keep(a, v, d):
                        hit.update(a.boxes)
                dt = time.perf_counter() - t0
                stats["seconds_by_waveform"][w] += dt
                rate[w] = dt / len(here)
            if hit & open_:
                open_ -= explained(Emissions(pool, found, sp), boxes, cells, hit & open_)

    def apart(w) -> set:
        """The finds of a waveform that answers on neighbouring channels too (Verifier.same_within_hz), once all its channels are asked: the best of each neighbourhood, none beside one known
        (emitters._apart, as the emitter search has it). Returns the boxes on them."""
        near, mine = float(getattr(registry.verifier(w), "same_within_hz", 0.0)), held.pop(w, [])
        good = _apart([e for _, _, _, e in mine if all(abs(e.fc - x.fc) >= near for x in [*found, *emitters] if x.waveform == w)], near)
        out: set = set()
        for a, v, d, e in mine:
            if any(e is x for x in good) and take(a, v, d, e):
                out.update(a.boxes)
        return out

    def keep(a, v, d, source="comb") -> bool:
        if a.waveform in PEAKS and v is not None and v.verified and any(e.waveform == a.waveform and 1.0 < abs(e.fc - a.f) < 0.8 * band_of(a.waveform) for e in [*found, *emitters]):
            a.asked = a.ran = True
            return False                                      # the receiver pulls a neighbour's channel in: one emitter (as find_emitters)
        a.asked, a.ran, a.verified, a.result = True, any(x is not None and x.attempted for x in (v, d)), v is not None and v.verified, None
        e = _judge(a.waveform, v, d, a.looks, a.entry, float(v.handoff.get("fc_hz") or a.f), source) if v is not None and v.verified else None
        if e is not None and a.waveform == "iridium" and v.events:                      # as the emitter search: drawn at its bursts' own carrier
            shift = float(np.median([x.fc for x in v.events])) - e.fc
            e.fc, e.f_lo, e.f_hi = e.fc + shift, e.f_lo + shift, e.f_hi + shift
        if e is not None and source == "comb" and getattr(registry.verifier(a.waveform), "same_within_hz", 0.0):
            held[a.waveform].append((a, v, d, e))
            return False                                      # `apart` decides
        return take(a, v, d, e)

    def take(a, v, d, e) -> bool:
        if a.waveform not in BURIED:                          # (under the noise: they explain no box, as in the emitter search)
            pool.add(a.waveform, a.entry, v, d, "under" if under else "ladder", looks=a.looks)
        if e is not None:
            emitters.append(e)
            stats["found"][f"{a.waveform}:{e.level.name.lower()}"] += 1
        return e is not None

    with noting(notes):
        def cheapest_first() -> None:
            families: dict = defaultdict(list)
            for w, xs in by_wave.items():
                ver = registry.verifier(w)
                if any(map(still, xs)):
                    families[(float(ver.bandwidth_hz), float(ver.oversample)) if plan.kind(w) in ("fixed", "centres") else w].append(w)
            todo = list(families.values())
            while todo:
                ws = min(todo, key=lambda ws: (price(ws), ws))
                todo.remove(ws)
                run(ws)
        cheapest_first()
        riders = _riders(plan, pool, boxes)
        for w, ks in riders.items():
            by_wave[w] = xs = plan.asks(w, sorted(ks & open_))
            for a in xs:
                a.looks = ROUNDS * max(len(riders), 1) * max(1, max(sum(k in b.boxes for b in xs) for k in a.boxes))
            asks += xs
            run([w])
        late = own_time(whole, library, boxes, cells, sorted(open_), always, observed, found, budget, stats, plan)
        for a in late:
            if a.result is None:
                waited.add(id(a))
                unasked[a.waveform] += 1
            else:
                keep(a, *a.result, OWN_TIME)
        asks += late
        touched = {k for a in late if a.verified for k in a.boxes}
        if touched:
            open_ -= explained(Emissions(pool, found, sp), boxes, cells, touched)
        n_open, places, t0 = len(open_), True, time.perf_counter()
        by_wave = {w: [a for a in xs if a.known and not a.boxes] for w, xs in by_wave.items()}
        cheapest_first()
        stats["known_places"] = {"asked": sum(a.asked for a in asks if a.known and not a.boxes), "seconds": round(time.perf_counter() - t0, 2)}
        places, under = False, True
        by_wave = {w: [a for a in plan.asks(w, [k for k in range(len(boxes)) if k not in open_]) if a.boxes] for w in sorted(plan.main)}
        last = [a for xs in by_wave.values() for a in xs]
        charge(last)
        asks += last
        stats["asks_under_confirmed"] = len(last)
        cheapest_first()
    asked = defaultdict(int)
    for a in asks:
        asked[a.waveform] += a.asked
    stats.update(asks={w: n for w, n in sorted(asked.items()) if n}, unasked=dict(unasked), explained_by_it=len(left) - n_open, left_open=n_open, found=dict(stats["found"]),
                 seconds_by_waveform={w: round(s, 2) for w, s in stats["seconds_by_waveform"].items()}, split_seconds=round(plan.pieces.seconds, 2),
                 always_on_not_the_box=stats.get("always_on_not_the_box", 0), looks_max=max((a.looks for a in asks), default=0), waveforms_per_box_max=_most(asks), seconds=round(time.perf_counter() - t_start, 2))
    band_limited = {w: len(plan.limited.get(w, ())) + rare_limited.get(w, 0) for w in sorted({*plan.limited, *rare_limited})}
    stats.update(band_limited=band_limited, best_guess_only=sorted(plan.guesses))
    if not quiet:
        print(f"   thorough: {sum(asked.values())} channels of {len(stats['asks'])} waveforms asked in {stats['seconds']:.0f} s, {stats['explained_by_it']} more boxes explained, {n_open} left open"
              + (f"; time is up: {sum(unasked.values())} channels of {len(unasked)} waveforms not asked" if unasked else "")
              + (f"; {sum(band_limited.values())} asks dropped in the bands the mode keeps out of" if band_limited else ""), flush=True)
    # what is on for long and lies in a track that is always on: the emitter rules label that track (pipeline.emitters.label_tracks)
    lasting = [e for e in emitters if e.source == "comb" and (e.waveform in PEAKS or _lasts(e.waveform))]
    found += lasting
    if sp is None and lasting:
        sp = Spectrum(capiq)
    return Combed(asks, emitters, stats, [id(b[5]) for b in boxes], sp, {id(boxes[k][5]): ws for k, ws in plan.absent.items()}, waited,
                  {id(boxes[k][5]): sorted(ws) for k, ws in plan.limited_in.items()}, dict(plan.guesses))


# ------------------------------------------------------------------------------------------------ on its own time
NOTHING = -2.0                # log10 of what may be found of a carrier beside the box: less than this, and it is not there all the time
BESIDE = 0.5                  # ... in a stretch at least this long, against the box's own time


def own_time(source, library: dict, boxes: list, cells: list, ks: list, always_on: set, observed, found: list, budget: Budget, stats: dict, plan: Plan) -> list[Ask]:
    """Stations and cells that send in bursts (module docstring, "own time"): the runs of open boxes of one band that touch in time, each asked every waveform of its band's records that is `on for as
    long as it is looked at`, on the samples of that run alone. A find counts when the same channel holds nothing (NOTHING) in a stretch beside the run where the detector drew no box:
    a carrier that is always on, under whatever burst the box is, shows there as well. Without such a stretch (at least BESIDE of the run) it does not count. Its event is each box's own time."""
    from ..core.extent import STRETCH
    waves = []
    for e in library["entries"]:
        for w in e.get("waveforms") or [] if e.get("kind") != "cross_track" else []:
            ver = registry.verifier(w)
            if ver is not None and w not in (e.get("coexist") or []) and w not in BURIED and not guess_only(w) and getattr(getattr(ver, "extent", None), "time", "") == STRETCH:
                waves.append((w, ver, e))
    runs: list = []                                           # [t0, t1, f_lo, f_hi, [boxes]] of one track, touching in time
    of: dict = defaultdict(list)
    for k in ks:
        if boxes[k][4] not in always_on:
            of[boxes[k][4]].append(k)
    for same in of.values():
        mine: list = []
        for k in sorted(same, key=lambda k: boxes[k][0]):
            t0, t1, lo, hi = boxes[k][:4]
            r = next((r for r in mine if t0 <= r[1] + 1.5 * cells[k][0] and min(hi, r[3]) - max(lo, r[2]) >= 0.8 * max(hi - lo, r[3] - r[2])), None)
            if r is None:
                mine.append([t0, t1, lo, hi, [k]])
            else:
                r[1] = max(r[1], t1)
                r[4].append(k)
        runs += mine
    quiet_: dict = {}
    out: list[Ask] = []
    todo = []
    for t0, t1, lo, hi, on in runs:
        ws = [(w, ver, e) for w, ver, e in waves if t1 - t0 >= ver.min_duration_s and hi - lo >= 0.8 * width_of(ver) and any(a <= 0.5 * (lo + hi) <= b for a, b in e["freq_ranges_hz"])
              and not any(x.waveform == w and x.f_lo < hi and x.f_hi > lo for x in found)]
        for w in {w for w, _, _ in ws if limits.barred(w, lo, hi)}:
            for k in on:
                plan.drop(w, ("box", k), k)
        ws = [x for x in ws if not limits.barred(x[0], lo, hi)]
        for w, ver, e in ws:
            a = Ask(w, e, 0.5 * (lo + hi), lo, hi, list(on), looks=ROUNDS * len(ws))
            out.append(a)
            todo.append((a, ver, t0, t1))
    for a, ver, t0, t1 in todo:
        if budget.over():
            break
        t_start = time.perf_counter()
        lo, hi = a.f_lo, a.f_hi
        try:
            v, d = _look(source, a.waveform, lo, hi, t0, t1)
            if v.verified:
                key = (round(t0, 6), round(lo), round(hi))
                if key not in quiet_:
                    quiet_[key] = _beside(boxes, observed, source.duration, t0, t1, lo, hi)
                gap, why = quiet_[key], ""
                if gap is None or gap[1] - gap[0] < max(BESIDE * min(t1 - t0, 0.1), ver.min_duration_s):
                    why = "no stretch beside the box to tell it from a carrier that is always on"
                else:
                    o = _look(source, a.waveform, lo, hi, *gap)[0]
                    if o.verified or (o.log10_pfa or 0.0) < NOTHING:
                        why = f"the same channel shows it beside the box too (log10 Pfa {o.log10_pfa:.1f}): a carrier that is always on"
                if why:
                    stats["always_on_not_the_box"] = stats.get("always_on_not_the_box", 0) + 1
                    v, d = replace(v, verified=False, log10_pfa=None, evidence=f"{why}; {v.evidence}", events=None), None
                else:
                    v, d = (_as_boxes(r, a, ver, d, [boxes[k] for k in on_]) for r, on_ in ((v, a.boxes), (d, a.boxes)))
        except OutOfSpan:
            v, d = ver.skipped("band outside the source"), None
        a.result = (v, d)
        stats["seconds_by_waveform"][a.waveform] += time.perf_counter() - t_start
    return out


def _look(source, w: str, lo: float, hi: float, t0: float, t1: float) -> tuple:
    """(v, d) of a waveform on [lo, hi] over [t0, t1] alone: a recording of its own, cut out."""
    from ..core.backend import to_host
    from ..core.capture import SnippetSource
    from ..core.channelizer import CHUNK
    from .cascade import run_stages
    from .windows import to_recording
    f = 0.5 * (lo + hi)
    width = min(max(1.3 * (hi - lo), 2.0 * registry.verifier(w).bandwidth_hz), 2 * (0.5 * source.rate - abs(f - source.fc)))
    y, fs, ts = source.extract(f, width, 1.25, t0, t1)
    snip = SnippetSource(to_host(y), fs, source.fc + round((f - source.fc) / source.rate * CHUNK) * source.rate / CHUNK)
    v, d = run_stages(w, Emission(source=snip, f_lo=lo, f_hi=hi, t0=0.0, t1=snip.duration))
    return to_recording(v, float(ts or 0.0)), to_recording(d, float(ts or 0.0))


def there_all_the_time(source, e, boxes: list, observed) -> bool:
    """Does a station or cell found on a channel the detector seldom drew a box on show where it drew none? One that sends in bursts does not: it is no emitter whose band every box belongs to."""
    ver = registry.verifier(e.waveform)
    want = max(0.1, 1.2 * ver.min_duration_s)
    gap = _beside(boxes, observed, source.duration, 0.0, want, e.f_lo, e.f_hi, want)
    if gap is None or gap[1] - gap[0] < max(0.5 * want, ver.min_duration_s):
        return False
    half = 0.5 * max(width_of(ver), 1e5)
    try:
        v, _ = _look(source, e.waveform, e.fc - half, e.fc + half, *gap)
    except OutOfSpan:
        return False
    return v.verified or (v.log10_pfa or 0.0) < NOTHING


def _beside(boxes: list, observed, duration: float, t0: float, t1: float, lo: float, hi: float, want: float | None = None) -> tuple | None:
    """The longest stretch the detector looked at in which it drew nothing over [lo, hi], at most as long as [t0, t1] or 0.1 s; the nearest of the longest."""
    from .attribution import _intersect, _merge
    busy = _merge([(b[0] - b[5].row_s, b[1] + b[5].row_s) for b in boxes if b[2] < hi and b[3] > lo])
    free, at = [], 0.0
    for a, b in [*busy, (duration, duration + 1)]:
        if a > at:
            free.append((at, min(a, duration)))
        at = max(at, b)
    free = _intersect(free, _merge([(float(a), float(b)) for a, b in observed])) if observed else free
    want = min(t1 - t0, 0.1) if want is None else want
    best = max(free, key=lambda g: (min(g[1] - g[0], want), -abs(g[0] - t1)), default=None)
    return None if best is None else (best[0], min(best[1], best[0] + want)) if best[0] >= t1 else (max(best[0], best[1] - want), best[1])


def _as_boxes(r, a: Ask, ver, d, bs: list):
    """A result on a run's own time: a statement about the window looked at becomes one about each box of the run, with the width of the carrier where it is known to be the box's."""
    if r is None or not r.events or not any(e.window for e in r.events):
        return r
    from .emitters import LTE_WIDTHS
    out = []
    for e in r.events:
        if not e.window:
            out.append(e)
            continue
        lo, hi = e.f_lo, e.f_hi
        if a.waveform == "lte_downlink":                      # its event is the central 1.08 MHz: the carrier is as wide as its MIB says, else as the box it is centred in allows
            rb = next((x.identity["dl_bandwidth_rb"] for x in (d.events if d is not None else None) or [] if (x.identity or {}).get("dl_bandwidth_rb")), None)
            room = 2.2 * min(e.fc - a.f_lo, a.f_hi - e.fc)
            w = 180e3 * int(rb) if rb else max([x for x in LTE_WIDTHS if x <= room] or [LTE_WIDTHS[0]])
            lo, hi = e.fc - 0.5 * w, e.fc + 0.5 * w
        out += [replace(e, t0=b[0], t1=b[1], f_lo=lo, f_hi=hi) for b in bs]
    return replace(r, events=out)


def say_what_was_asked(tracks: list, rows: list[dict], by_tid: dict, combed: Combed, notes: Notes) -> None:
    """Every box's `attempts` and `unasked`: the waveforms its track's ladder tried, those the comb asked on channels it touches, those the other searches asked at its place, each with the level
    its own events in the box reach, or "refused": it was searched for there and not found, or "absent": no piece of the box is as wide as it, so there was no channel to search. A waveform that could not be asked (a cut too short, no channel at the place) is in neither list.
    `unasked` also names, with a word behind the id, what is not asked here by rule: limits.WORD, GUESS_WORD (whatever another search asked of the latter shows nothing)."""
    of: dict = {}
    for a in combed.asks:
        for k in a.boxes:
            of.setdefault(combed.boxes[k], []).append(a)
    for t, r in zip(tracks, rows):
        cl = r.get("_class")
        ran = {x.waveform_id for x in [*cl.verify, *cl.demod] if x.attempted} if cl is not None else set()
        tried = [w for w, _ in cl.attempts if w in ran] if cl is not None else []
        for b in by_tid.get(t.tid, []):
            mine = of.get(id(b.region), [])
            ws = dict.fromkeys(w for w in [*tried, *(a.waveform for a in mine if a.ran), *sorted(notes.over(float(b.region.f_lo), float(b.region.f_hi)))] if w not in combed.guesses)
            got = {w: Level(lv) for w, lv, _ in b.contains}
            for w, lv in [*b.also, (b.waveform, b.level)]:
                got[w] = max(got.get(w, Level.DETECTED), Level(lv))
            b.attempts = [(w, got[w].name.lower() if got.get(w, 0) >= Level.VERIFIED else "refused") for w in ws] + [(w, "absent") for w in combed.absent.get(id(b.region), []) if w not in ws]
            b.unasked = [w for w in dict.fromkeys(a.waveform for a in mine if id(a) in combed.waited) if got.get(w, 0) < Level.VERIFIED]
            b.attempts = [(w, lv) for w, lv in b.attempts if lv != "refused" or w not in b.unasked]      # some of its channels were left: not "searched for on every one"
            b.unasked += [f"{w}:{limits.WORD}" for w in combed.limited.get(id(b.region), []) if w not in ws]
            b.unasked += [f"{w}:{GUESS_WORD}" for w, bands in sorted(combed.guesses.items()) if any(lo < b.region.f_hi and hi > b.region.f_lo for lo, hi in bands)]


def _lasts(w: str) -> bool:
    from ..core.extent import STRETCH
    return getattr(getattr(registry.verifier(w), "extent", None), "time", "") == STRETCH


def _most(asks: list) -> int:
    waves = defaultdict(set)
    for a in asks:
        for k in a.boxes:
            waves[k].add(a.waveform)
    return max((len(x) for x in waves.values()), default=0)


def _spans(boxes: list) -> list:
    """The time of these boxes, a detector row more on each side, merged: where a verifier that chooses its segments looks."""
    from .attribution import PAD_ROWS, _merge
    return _merge([(b[0] - PAD_ROWS * b[5].row_s, b[1] + PAD_ROWS * b[5].row_s) for b in boxes])


def _riders(plan: Plan, pool, boxes: list) -> dict:
    """{waveform that rides on another: the boxes in which a verified event of its record's main waveform lies}."""
    out: dict = {}
    for w, es in plan.riders.items():
        hosts = {h for e in es for h in e.get("waveforms") or [] if h != w and h not in (e.get("coexist") or [])}
        at = [(x.t0, x.t1, x.f_lo, x.f_hi) for it in pool.items if it.waveform in hosts and it.v is not None and it.v.verified for x in it.v.events or []]
        if at:
            at.sort()
            starts, longest = [x[0] for x in at], max(x[1] - x[0] for x in at)
            ks = {k for k, b in enumerate(boxes) if any(x[1] > b[0] and x[2] < b[3] and x[3] > b[2] for x in at[bisect.bisect_left(starts, b[0] - longest): bisect.bisect_right(starts, b[1])])}
            if ks:
                out[w] = ks
    return out


__all__ = ["Budget", "Combed", "Notes", "Plan", "channels_in", "comb", "kind_of", "known_places", "say_what_was_asked"]
