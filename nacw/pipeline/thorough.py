"""File mode without a clock (phase 23E, `nacw classify --thorough`): the comb asks every channel of every built waveform that a box could be.

The ladder asks the waveforms the look-up proposes for a box as the detector drew it; the emitter search asks the channels of a list of waveforms where boxes cover them. After both, `comb`
goes through what is left: for every box nothing explains yet, every waveform of every record whose bands hold it, on every channel of that waveform the box touches. Each channel is searched once,
over the whole recording, whatever the number of boxes on it, and the result goes into the pool all boxes are labelled from (pipeline.boxes). What an earlier search asked is not asked again
(pipeline.asks).

  explained   something confirmed lies in the box and the box is not clearly too wide for it (phase 21T's rule, tighten.wide_for).
  channels    `Plan`: a verifier's own centres (fixed, set, raster, or its centres()); the bands of the open boxes joined, for one that finds its carriers in the band it is given (a verify()
              of its own); else where the energy is: the box cut at the resolution of the waveform's width (subchannels.split_box), each piece of about that width at its power centroid.
              Channels of a `fixed:` or `set:` rule are known places: they are asked wherever the recording holds them.
  riders      a waveform a record lists under `coexist:` is asked where the record's main waveform was found.
  order       the cheapest first; after each, the boxes it explained leave, and channels only they touched are dropped.
  price       a find on a channel pays for W x c looks: W waveforms planned for a box, c channels of this one in it, the largest product over the boxes on the channel. So all that the
              comb asks of a box adds no more than one waveform's 10^-4 to its chance of a false name, and a false "confirmed" stays at 2^-24.
  budget      `Budget`: when the seconds are over, what is left is not asked and is listed.
"""
from __future__ import annotations

import bisect
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

from ..core import registry
from ..core.types import Emission, Level, OutOfSpan
from .asks import Notes, noting
from .emitters import _judge

BATCH = 16                    # channels asked in one call: the budget is looked at between calls
SAME_PLACE = 0.1              # two centres closer than this share of the waveform's cut are one channel (energy places)
PIECE_MIN, PIECE_MAX = 0.15, 1.2     # a piece of a box is worth asking from this share of the emission's stated width to this share of the cut
SPLITS_ALWAYS_ON = 3          # boxes of one band of an always-on track that are cut to find its pieces
BANDS_MAX = 4.0               # a verifier that searches a band is given at most this many of its nominal widths at once ...
BANDS_OVERLAP = 0.5           # ... overlapping by this many
ON_CARRIERS = {"fm_broadcast", "hd_radio_fm", "atsc_tv", "atsc3_tv", "noaa_weather_radio", "lte_downlink", "lte_m", "nr_fr1_dl", "nbiot", "eas_same_afsk"}      # stations and
#                             cells, and what rides on them: their channels need the rules of pipeline.emitters (a strong station's skirts, a carrier's raster)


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
    result: tuple | None = None                     # (v, d) once asked


@dataclass
class Combed:
    """What the comb did: its asks, the emitters found on channels of their own, the figures for run.json."""

    asks: list
    emitters: list
    stats: dict
    boxes: list                # id of the region of box k
    waited: set = field(default_factory=set)        # id of the asks the budget cut off


# ------------------------------------------------------------------------------------------------ channels
def width_of(ver) -> float:
    """The width an emission of this waveform has, as its verifier states it."""
    ex = getattr(ver, "extent", None)
    return float(getattr(ex, "band_hz", 0.0) or getattr(ver, "occupied_hz", 0.0) or ver.bandwidth_hz)


def kind_of(ver) -> str:
    """How this waveform's channels are found: "fixed" (named by its centre rule), "centres" (a raster, or centres() of its own), "band" (it searches the band it is given), "energy"."""
    from ..stage2_verify.base import Verifier
    rule = ver.centre_rule.split(":")[0]
    if rule in ("fixed", "set"):
        return "fixed"
    if rule in ("raster", "grid") or type(ver).centres is not Verifier.centres:
        return "centres"
    return "band" if type(ver).verify is not Verifier.verify else "energy"


def known_places(ver) -> list[float]:
    """The channels a verifier's rule names, boxes or not (`fixed:`, `set:`)."""
    parts = ver.centre_rule.split(":")
    if parts[0] == "fixed":
        return [float(parts[1])]
    return [float(x) for x in parts[1].split(",")] if parts[0] == "set" else []


def channels_in(ver, source, bands: list) -> list[float] | None:
    """Every centre the verifier would try for a narrow box anywhere in the bands [(lo, hi)]; None when it tries the same whatever the box (it searches the recording's band)."""
    if kind_of(ver) == "fixed":
        return [f for f in known_places(ver) if any(lo <= f <= hi for lo, hi in bands)]
    w, step = 0.25 * width_of(ver), ver.bandwidth_hz / 8
    at = lambda f: tuple(ver.centres(Emission(source=source, f_lo=f - 0.5 * w, f_hi=f + 0.5 * w)))                         # noqa: E731
    lo, hi = min(b[0] for b in bands), max(b[1] for b in bands)
    if hi - lo > 4 * ver.bandwidth_hz and len(at(lo + step)) > 1 and at(lo + step) == at(hi - step):
        return None
    out: set = set()
    for lo, hi in bands:
        for k in range(int((hi - lo) / step) + 1):
            out.update(at(min(lo + (k + 0.5) * step, hi)))
    return sorted(f for f in out if any(lo <= f <= hi for lo, hi in bands))


class Pieces:
    """Where the energy of a box is, at the resolution of a waveform's width: [(centre, width)], each box cut once per octave of width."""

    def __init__(self, source):
        self.source, self.kept, self.seconds = source, {}, 0.0

    def of(self, key, box: tuple, width: float) -> list:
        from .subchannels import split_box
        t0, t1, lo, hi = box
        octave = int(math.floor(math.log2(width)))
        if (key, octave) not in self.kept:
            t = time.perf_counter()
            try:
                kids, _ = split_box(self.source, lo, hi, t0, t1, None, max_children=256, width_hz=2.0 ** octave)
            except OutOfSpan:
                kids = []
            self.kept[key, octave] = [(0.5 * (k["f_lo"] + k["f_hi"]), k["f_hi"] - k["f_lo"]) for k in kids]
            self.seconds += time.perf_counter() - t
        return self.kept[key, octave]


# ------------------------------------------------------------------------------------------------ the plan
class Plan:
    """The asks of a recording: for every open box every waveform its place allows, on every channel it touches (module docstring)."""

    def __init__(self, source, library: dict, boxes: list, notes: Notes, always_on: set = frozenset()):
        self.source, self.boxes, self.notes, self.always_on = source, boxes, notes, always_on
        self.span = (source.fc - 0.5 * source.rate, source.fc + 0.5 * source.rate)
        self.pieces = Pieces(source)
        self.main: dict = defaultdict(list)                  # waveform -> records it stands in for itself
        self.riders: dict = defaultdict(list)                # waveform -> records it rides in
        for e in library["entries"]:
            if e.get("kind") == "cross_track" or e.get("relative_to_capture_center"):
                continue
            if any(lo < self.span[1] and hi > self.span[0] for lo, hi in e.get("freq_ranges_hz", [])):
                co = set(e.get("coexist") or [])
                for w in dict.fromkeys([*(e.get("waveforms") or []), *co]):
                    if registry.verifier(w) is not None and w not in ON_CARRIERS:
                        (self.riders if w in co else self.main)[w].append(e)
        self._channels: dict = {}

    def bands(self, w: str) -> list:
        return [(max(lo, self.span[0]), min(hi, self.span[1])) for e in [*self.main.get(w, []), *self.riders.get(w, [])] for lo, hi in e["freq_ranges_hz"]
                if min(hi, self.span[1]) > max(lo, self.span[0])]

    def entry(self, w: str, f: float) -> dict:
        es = [*self.main.get(w, []), *self.riders.get(w, [])]
        return next((e for e in es if any(lo <= f <= hi for lo, hi in e["freq_ranges_hz"])), es[0])

    def holds(self, ver, f: float) -> bool:
        return abs(f - self.source.fc) + 0.5 * ver.bandwidth_hz <= 0.49 * self.source.rate

    def asks(self, w: str, ks: list) -> list[Ask]:
        """The channels of waveform w that the boxes `ks` touch and nothing searched yet."""
        ver = registry.verifier(w)
        kind, wide, bands = kind_of(ver), width_of(ver), self.bands(w)
        ks = [k for k in ks if any(lo < self.boxes[k][3] and hi > self.boxes[k][2] for lo, hi in bands)]
        out: dict = {}

        def add(f, k=None, half=None, known=False):
            a = out.get(f)
            if a is None:
                h = 0.5 * wide if half is None else half
                a = out[f] = Ask(w, self.entry(w, f), f, f - h, f + h, known=known)
            if k is not None and k not in a.boxes:
                a.boxes.append(k)
        if kind in ("fixed", "centres"):
            if w not in self._channels:
                self._channels[w] = channels_in(ver, self.source, bands) if bands else []
            cs = self._channels[w]
            if cs is None:                                    # it goes through the band of the recording by itself
                if not ks or self.notes.by.get(w):
                    return []
                a = Ask(w, self.entry(w, self.source.fc), self.source.fc, max(self.span[0], min(b[0] for b in bands)), min(self.span[1], max(b[1] for b in bands)), list(ks))
                return [a]
            cs = [f for f in cs if self.holds(ver, f)]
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
            for lo, hi, on in self._joined(ks, bands, ver):
                f = 0.5 * (lo + hi)
                for k in on:
                    add(f, k, 0.5 * (hi - lo))
        else:
            self._energy(ver, wide, bands, ks, add)
        tol = max(SAME_PLACE * ver.bandwidth_hz if kind == "energy" else 0.0, 1.0)
        return [a for _, a in sorted(out.items()) if not self.notes.asked(w, a.f, tol)]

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
        tol, seen = SAME_PLACE * ver.bandwidth_hz, []
        cut: dict = defaultdict(list)                          # (track, band) of an always-on track -> its boxes
        for k in ks:
            tid = self.boxes[k][4]
            cut[(tid, round(self.boxes[k][2]), round(self.boxes[k][3])) if tid in self.always_on else k].append(k)
        at: dict = {}                                         # box -> centres
        for same in cut.values():
            some = same if len(same) <= SPLITS_ALWAYS_ON else [same[0], same[len(same) // 2], same[-1]]
            got = []
            for k in some:
                t0, t1, lo, hi = self.boxes[k][:4]
                if hi - lo <= PIECE_MAX * ver.bandwidth_hz:
                    got.append(0.5 * (lo + hi))
                got += [f for f, w in self.pieces.of(k, (t0, t1, lo, hi), wide) if PIECE_MIN * wide <= w <= PIECE_MAX * ver.bandwidth_hz]
            for k in same:
                at[k] = got
        for f in sorted(f for fs in at.values() for f in fs):
            if (not seen or f - seen[-1] > tol) and any(lo <= f <= hi for lo, hi in bands) and self.holds(ver, f):
                seen.append(f)
        for k, fs in at.items():
            for f in fs:
                i = bisect.bisect_right(seen, f) - 1
                if i >= 0 and f - seen[i] <= tol:
                    add(seen[i], k)


def charge(asks: list) -> None:
    """What a find on each channel pays for: the largest W x c over the boxes on it (module docstring); a known place no box touches, every such place."""
    waves, count = defaultdict(set), defaultdict(int)
    for a in asks:
        for k in a.boxes:
            waves[k].add(a.waveform)
            count[k, a.waveform] += 1
    free = [a for a in asks if not a.boxes]
    for a in asks:
        a.looks = max((len(waves[k]) * count[k, a.waveform] for k in a.boxes), default=max(len(free), 1))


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
    whole = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    boxes, cells, always, settled = [], [], set(), set()
    for t, r in zip(tracks, rows):
        if t.forced_label:                                    # a line of the receiver's own comb, by its spacing
            continue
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
    stats: dict = {"boxes": len(boxes), "explained_before": len(first), "asks": {}, "found": defaultdict(int), "seconds_by_waveform": defaultdict(float)}
    open_, emitters, unasked, waited = set(left), [], defaultdict(int), set()

    def price(w, xs) -> float:
        ver = registry.verifier(w)
        n = sum(1 for a in xs if a.known and not a.boxes or open_ & set(a.boxes))
        return n * (rate[w] if w in rate else 0.1 * float(ver.cost) * max(ver.bandwidth_hz, 1e5) / 1e6 * whole.duration)

    def run(w, xs) -> None:
        nonlocal open_
        got = False
        todo = [a for a in xs if a.result is None]
        while todo:
            todo = [a for a in todo if a.known and not a.boxes or open_ & set(a.boxes)]        # what the last batch explained needs no more
            here, todo = todo[:BATCH], todo[BATCH:]
            if not here:
                break
            if budget.over():
                unasked[w] += len(here) + len(todo)
                waited.update(id(a) for a in here + todo)
                break
            t0 = time.perf_counter()
            file_boxes = [b[:4] for b in boxes]
            ems = [Emission(source=whole, f_lo=a.f_lo, f_hi=a.f_hi, meta={"spans": _spans([boxes[k] for k in a.boxes]), "boxes": file_boxes} if a.boxes else {"boxes": file_boxes}) for a in here]
            for a, (v, d) in zip(here, run_stages_many(w, ems)):
                a.result = (v, d)
                pool.add(w, a.entry, v, d, "ladder", looks=a.looks)
                if v is not None and v.verified:
                    e = _judge(w, v, d, a.looks, a.entry, float(v.handoff.get("fc_hz") or a.f), "comb")
                    if e is not None:
                        emitters.append(e)
                        stats["found"][f"{w}:{e.level.name.lower()}"] += 1
                        got = True
            dt = time.perf_counter() - t0
            stats["seconds_by_waveform"][w] += dt
            rate[w] = dt / len(here)
        if got:
            touched = {k for a in xs if a.result is not None and a.result[0] is not None and a.result[0].verified for k in a.boxes} & open_
            open_ -= explained(Emissions(pool, found, sp), boxes, cells, touched)

    with noting(notes):
        todo = dict(by_wave)
        while todo:
            w = min(todo, key=lambda w: (price(w, todo[w]), w))
            run(w, todo.pop(w))
        riders = _riders(plan, asks, pool, boxes)
        for w, ks in riders.items():
            xs = plan.asks(w, sorted(ks & open_))
            for a in xs:
                a.looks = max(len(riders), 1) * max(1, max(sum(k in b.boxes for b in xs) for k in a.boxes))
            asks += xs
            run(w, xs)
    asked = defaultdict(int)
    for a in asks:
        asked[a.waveform] += a.result is not None
    stats.update(asks={w: n for w, n in sorted(asked.items()) if n}, unasked=dict(unasked), explained_by_it=len(left) - len(open_), left_open=len(open_), found=dict(stats["found"]),
                 seconds_by_waveform={w: round(s, 2) for w, s in stats["seconds_by_waveform"].items()}, split_seconds=round(plan.pieces.seconds, 2),
                 looks_max=max((a.looks for a in asks), default=0), waveforms_per_box_max=_most(asks), seconds=round(time.perf_counter() - t_start, 2))
    if not quiet:
        print(f"   thorough: {sum(asked.values())} channels of {len(stats['asks'])} waveforms asked in {stats['seconds']:.0f} s, {stats['explained_by_it']} more boxes explained, {len(open_)} left open"
              + (f"; time is up: {sum(unasked.values())} channels of {len(unasked)} waveforms not asked" if unasked else ""), flush=True)
    return Combed(asks, emitters, stats, [id(b[5]) for b in boxes], waited)


def say_what_was_asked(tracks: list, rows: list[dict], by_tid: dict, combed: Combed, notes: Notes) -> None:
    """Every box's `attempts` and `unasked`: the waveforms its track's ladder tried, those the comb asked on channels it touches, those the other searches asked at its place, each with the level
    its own events in the box reach."""
    of: dict = {}
    for a in combed.asks:
        for k in a.boxes:
            of.setdefault(combed.boxes[k], []).append(a)
    for t, r in zip(tracks, rows):
        cl = r.get("_class")
        tried = [w for w, _ in cl.attempts] if cl is not None else []
        for b in by_tid.get(t.tid, []):
            mine = of.get(id(b.region), [])
            ws = dict.fromkeys([*tried, *(a.waveform for a in mine if a.result is not None), *sorted(notes.over(float(b.region.f_lo), float(b.region.f_hi)))])
            got = {w: Level(lv) for w, lv, _ in b.contains}
            for w, lv in [*b.also, (b.waveform, b.level)]:
                got[w] = max(got.get(w, Level.DETECTED), Level(lv))
            b.attempts = [(w, got[w].name.lower() if got.get(w, 0) >= Level.VERIFIED else "candidate") for w in ws]
            b.unasked = [w for w in dict.fromkeys(a.waveform for a in mine if id(a) in combed.waited) if w not in ws]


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


def _riders(plan: Plan, asks: list, pool, boxes: list) -> dict:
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
