"""File mode labels every detection box (phase 6B): a label and an evidence level for each detector region, from the
events inside that box.

Phase 5F labels a track (a detector's boxes grouped by frequency) from the events inside its own regions. A track can
hold many emissions (the 227 PPDU bursts of a Wi-Fi channel, a hopper's packets on an advertiser's channel), so here
each box is labelled on its own:

  * `ResultPool`: every whole-band stage result the ladder produced in the capture (verifier and demodulator, before
    any restriction), with the record it was tried under and its role (a ladder try or a coexisting waveform).
    run_capture fills it through cascade.apply_ladder(pool=...).
  * `box_support(region, observed)`: attribution.Support built for ONE box (the region padded by PAD_ROWS rows and
    PAD_BINS bins, the analysed time, the same ownership test). A single box is always-on only when it covers half of
    the analysed time itself, so a window event (a pilot line, a PSS fold) is never a short box's own.
  * `label_boxes(...)`: for every box, every pooled result whose events the box owns is restricted to those events
    (attribution.restrict_verify / restrict_demod: the waveform's own bound and integrity bits with the WHOLE search's
    penalty) and laddered; the best wins (level, then the track's own waveform, then a ladder waveform before a
    coexisting one, then confidence and own events); the others reaching verified are listed in `also`. Evidence of
    any pooled waveform counts, not only of those the box's own track tried: a box whose track stage 1 never named
    (a PPDU burst on a Wi-Fi channel) is labelled by the PPDUs the channel's search placed inside it. An event the
    detector split over several boxes (inside none of them whole, inside their union: `_Cover`) is owned by each piece.
  * Identity-linked evidence (Bluetooth BR/EDR LAPs, LE data links): a waveform whose demodulator names the identities
    its events confirm (Demodulator.confirmed_identities) re-scores a box's own events against the identities
    confirmed elsewhere in the recording (Verifier.bound_linked, Demodulator.check_linked; K = the number of known
    identities enters both). An identity counts for a box only when the evidence OUTSIDE the box still confirms it
    (leave the box out: the box's packet cannot vouch for itself). The better of the box's own figure and the linked
    one is taken, the linked one carrying a factor 2 (one bit) for the choice.
  * A waveform labels a box only when its own events in the box cover at least BAND_COVER_MIN of the box's width
    (round 3, band_cover): an event that is the box's own in time but narrower is the box's CONTENTS (`contains`:
    waveform, level, events), never its label (a 1 MHz packet inside a 22 MHz burst box, 12.5 kHz channels inside a
    2.7 MHz merged box).
  * Boxes without own evidence at verified or above: a box holding verified contents of a waveform other than its
    track's is reported as such ("contains", label `signal`); a box of an always-on track (a slice of a station or
    carrier, attribution.Support.always_on) takes the track's label and level ("always-on track"); a box of any other
    track takes the track's label as a candidate estimate ("track estimate", `~label`, at most CANDIDATE) when the track
    has a label, else stays `signal` (see BOX_ESTIMATE and docs of label_boxes for the choice).

Each box gets a `BoxLabel`; cascade.run_capture writes them to lut_boxes.csv, counts them per track in lut_regions.csv
(boxes_confirmed / _verified / _candidate / _detected, box_labels) and annotate() writes each region's own label.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from ..core import registry
from ..core.annotation import basis_of, figure, label_type
from ..core.library import shown_as
from ..core.sigmf_io import ESTIMATE_PREFIX
from ..core.types import DemodResult, Event, Level, VerifyResult
from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
from .attribution import (PAD_BINS, PAD_ROWS, TIME_EPS, Support, _intersect, _merge, freq_overlaps, own_channel_payload,
                          restrict_demod, restrict_verify)
from .confidence import CANDIDATE_CONF_CAP, bound, ladder
from .windows import pay

HOW_OWN = "own events"
HOW_LINKED = "identity-linked"
HOW_ALWAYS_ON = "always-on track"
HOW_TRACK = "track estimate"
HOW_NONE = "none"
HOW_INHERIT = "track label"    # --band-evidence: every box takes its track's label and level (before phase 6B)
HOW_CONTAINS = "contains"      # round 3: no waveform explains the box's band, but its time holds verified events of one
HOWS = (HOW_OWN, HOW_LINKED, HOW_ALWAYS_ON, HOW_TRACK, HOW_NONE, HOW_INHERIT, HOW_CONTAINS)

MIN_TRACK_SHARE = 0.05        # wave 3B round 3: a waveform labels a TRACK (from its boxes, or the ladder from its own events)
                               # only when the boxes holding its own evidence are at least this share of the track's
                               # airtime x bandwidth; below it the track keeps the label stage 1 and the ladder gave it
                               # and the waveform is reported as the track's minority (box_minority, label_share)
BAND_COVER_MIN = 0.3           # round 3: a waveform labels a box only when its own events in the box cover at least this
                               # fraction of the box's width (union of their bands); less, they are the box's contents.
                               # From the 100 MSps 2.4 GHz capture: 1 MHz Bluetooth events cover >= 0.5 of boxes 0.7-1.9
                               # MHz wide (the packet), 0.3-0.5 of boxes 2.0-3.2 MHz wide (149 boxes, 140 holding no other
                               # waveform, 93 one event: one packet whose mask box its skirts widen), 0.1-0.3 of 3.5-7 MHz
                               # boxes and < 0.1 of the 13-29 MHz Wi-Fi-wide ones; 0.5 would make 149 single packets contents

BOX_ESTIMATE = True          # a box without own evidence of a labelled, not always-on track: the track's label as a
                             # candidate estimate (True) or `signal` (False); chosen from the data (phase 6B report)
PACKET_TIME_MIN = 0.3        # phase 11A: in a track that is always on, a box less than half as wide as the packets is theirs only when they
                             # fill this much of its time (packets that cross a steady line are contents of the line's box)
PACKET_TRACK_SHARE = 0.3     # ... and the track itself only when its boxes that hold packets of their own are this much of its area
SLICE_MAX_WIDTH = 3.0        # phase 11A: a slice of an always-on track is at most this many times as wide as the track
LINK_CHOICE = math.log10(2.0)   # the better of own and identity-linked figures is taken: a factor 2 on the linked one
LONG_EVENT_S = 0.05          # events longer than this are checked against every box (not through the time index)


# ----------------------------------------------------------------------------------------------- the pool
@dataclass
class Pooled:
    """One whole-band result of the capture: the waveform, the record it was tried under, its role ("ladder" or
    "coexist") and the raw verifier / demodulator results (events in the source, search of the whole channel)."""

    waveform: str
    entry: dict
    role: str
    v: VerifyResult | None
    d: DemodResult | None
    looks: int = 1                                    # windows of the recording searched like this one (pipeline.windows.pay)


def _sig(r) -> tuple | None:
    if r is None or r.events is None:
        return None
    return tuple((round(e.t0, 9), round(e.t1, 9), round(e.f_lo, 1), round(e.f_hi, 1), bool(e.window)) for e in r.events)


class ResultPool:
    """The stage results of one capture, each once (a box-rule waveform returns a copy of its channel's result to
    every track on the channel and re-runs its demodulator: those are recognised by their events)."""

    def __init__(self, looks: int = 1):
        self.looks = looks                            # of every result the ladder adds (phase 11A: the windows of a long recording)
        self.items: list[Pooled] = []
        self._at: dict = {}
        self.places: list = []                        # (waveform, VerifyResult) whose search names places it does not count (phase 18I: pipeline.images)

    def add(self, waveform: str, entry: dict | None, v, d, role: str = "ladder", looks: int | None = None) -> None:
        if v is not None and v.places and not any(x is v for _, x in self.places):
            self.places.append((waveform, v))
        if not any(r is not None and r.events for r in (v, d)):
            return
        key = (waveform, _sig(v), _sig(d))
        i = self._at.get(key)
        if i is None:
            self._at[key] = len(self.items)
            self.items.append(Pooled(waveform, dict(entry or {}), role, v, d, self.looks if looks is None else looks))
        elif role == "ladder" and self.items[i].role != "ladder":
            self.items[i] = replace(self.items[i], role="ladder", entry=dict(entry or {}))

    def __len__(self) -> int:
        return len(self.items)


# ----------------------------------------------------------------------------------------------- one box
def box_support(region, observed: list[tuple[float, float]] | None, pad_rows: float = PAD_ROWS, pad_bins: float = PAD_BINS) -> Support:
    """attribution.Support of one detector region (a track of one box)."""
    t = SimpleNamespace(regions=[region], core=[region], f_lo=region.f_lo, f_hi=region.f_hi)
    return Support.of(t, observed, pad_rows, pad_bins)


@dataclass
class BoxLabel:
    """What one detector box is: its label as written ("X" confirmed, "~X" estimate, "signal"), level, confidence, the
    waveform and record behind it, how it was labelled (HOWS), its own events and the other waveforms its own events
    verify or confirm."""

    region: object
    track: int
    box: int
    label: str = "signal"
    level: Level = Level.DETECTED
    confidence: float = 0.0
    waveform: str = ""
    entry: str = ""
    how: str = HOW_NONE
    n_events: int = 0
    n_split: int = 0                                  # own events the detector split over several boxes (pieces)
    evidence: str = ""
    also: list = field(default_factory=list)          # [(waveform, Level)] other waveforms at verified or above
    owned: dict = field(default_factory=dict)         # waveform -> (own verifier events, own demodulator events), any level
    bits: float = 0.0                                 # integrity bits of the box's own (or linked) checks, when it verified
    cover: float = 0.0                                # fraction of the box's width the labelling waveform's own events cover
    covers: dict = field(default_factory=dict)        # waveform -> that fraction, every waveform with own events
    contains: list = field(default_factory=list)      # [(waveform, Level, events)]: own in time, narrower than the box
    payload: str = "not_attempted"                    # the payload state / encryption the box's demodulator read
    encryption: str = ""
    linked: dict = field(default_factory=dict)        # identity-linked: {"waveform", "known", "events"}
    log10_pfa: float | None = None                    # the false-alarm bound behind the level, from verified up (phase 20A)
    attempts: list | None = None                      # not with --quick: [(waveform, "confirmed" / "verified" by its events in the box, "refused": searched for, not found, "absent": nothing in it is as wide)]; None: not kept
    unasked: list = field(default_factory=list)       # ... and the waveforms its time budget left unasked

    def row(self, capture: str, track_label: str, track_level: str) -> dict:
        r = self.region
        level = self.level.name.lower()
        sure = self.level >= Level.VERIFIED
        return {"capture": capture, "track": self.track, "box": self.box, "frame": r.frame, "t0_s": round(r.t0, 7),
                "t1_s": round(r.t0 + r.dur, 7), "f_lo_hz": round(r.f_lo, 1), "f_hi_hz": round(r.f_hi, 1), "label": self.label,
                "level": self.level.name.lower(), "confidence": round(self.confidence, 4) if self.level > Level.DETECTED else "",
                "waveform": self.waveform, "entry": self.entry, "how": self.how, "own_events": self.n_events, "split_events": self.n_split,
                "evidence": self.evidence[:240], "also": ";".join(f"{w}:{Level(lv).name.lower()}" for w, lv in self.also),
                "contains": contains_text(self.contains), "cover": round(self.cover, 3) if self.level > Level.DETECTED else "",
                "covers": ";".join(f"{w}:{c:.3f}" for w, c in sorted(self.covers.items())),
                "track_label": track_label, "track_level": track_level,
                "annotation": r.ann_index if getattr(r, "ann_index", None) is not None else "",
                "label_type": label_type(self.label), "basis": basis_of(self.how, level, self.entry),       # phase 20A: core.annotation's words
                "log10_pfa": x if sure and (x := figure(self.log10_pfa)) is not None else "", "integrity_bits": (figure(self.bits) if sure else 0) or "",
                **({"attempts": ";".join(f"{w}:{lv}" for w, lv in self.attempts), "unasked": ";".join(self.unasked)} if self.attempts is not None else {})}


def written(label: str, level: Level) -> str:
    """A label as written: bare when CONFIRMED, "~label" below, "signal" for nothing."""
    if level <= Level.DETECTED or label in ("", "signal"):
        return "signal"
    return label if level == Level.CONFIRMED else ESTIMATE_PREFIX + label


def bare(label: str) -> str:
    return label[len(ESTIMATE_PREFIX):] if label.startswith(ESTIMATE_PREFIX) else label


# ----------------------------------------------------------------------------------------------- the event index
class _Index:
    """Every event of the pool, sorted by start time: (item, "v" | "d", event); long events kept apart."""

    def __init__(self, pool: ResultPool):
        rows = []
        self.long = []
        for i, it in enumerate(pool.items):
            for which, r in (("v", it.v), ("d", it.d)):
                for e in (r.events or []) if r is not None else []:
                    if e.window or (e.t1 - e.t0) > LONG_EVENT_S:
                        self.long.append((i, which, e))
                    else:
                        rows.append((e.t0, i, which, e))
        rows.sort(key=lambda x: x[0])
        self.t0 = [x[0] for x in rows]
        self.rows = rows

    def near(self, t0: float, t1: float, f_lo: float, f_hi: float):
        j = bisect.bisect_left(self.t0, t0 - LONG_EVENT_S)
        k = bisect.bisect_right(self.t0, t1)
        for _, i, which, e in self.rows[j:k]:
            if e.t1 >= t0 and e.f_hi >= f_lo and e.f_lo <= f_hi:
                yield i, which, e
        for i, which, e in self.long:
            if e.t1 >= t0 and e.t0 <= t1 and e.f_hi >= f_lo and e.f_lo <= f_hi:
                yield i, which, e


class _Cover:
    """The detector's boxes of the whole capture, padded, for split events: an event the detector cut into pieces (a
    packet whose box was split at a row, a PPDU split across two boxes in frequency) lies inside no single box, but its
    analysed part is covered by the union of the boxes that overlap it in frequency; each of those pieces owns it."""

    def __init__(self, tracks: list, observed):
        rs = []
        for t in tracks:
            for r in t.regions:
                pt, pf = PAD_ROWS * float(r.row_s), PAD_BINS * float(r.bin_hz)
                rs.append((r.t0 - pt, r.t0 + r.dur + pt, r.f_lo - pf, r.f_hi + pf))
        rs.sort()
        self.rs = rs
        self.t0 = [x[0] for x in rs]
        self.longest = max((x[1] - x[0] for x in rs), default=0.0)
        self.obs = _merge([(float(a), float(b)) for a, b in observed]) if observed else None
        self._memo: dict[int, bool] = {}

    def covered(self, e: Event) -> bool:
        k = id(e)
        if k not in self._memo:
            self._memo[k] = self._covered(e)
        return self._memo[k]

    def _covered(self, e: Event) -> bool:
        if e.window or e.t1 <= e.t0 or self.obs is None:
            return False
        seen = _intersect([(e.t0, e.t1)], self.obs)
        need = sum(b - a for a, b in seen)
        if need <= 0:
            return False
        i = bisect.bisect_left(self.t0, e.t0 - self.longest - TIME_EPS)
        j = bisect.bisect_right(self.t0, e.t1 + TIME_EPS)
        tiv = _merge([(a, b) for a, b, lo, hi in self.rs[i:j] if b >= e.t0 and freq_overlaps(e.f_lo, e.f_hi, lo, hi)])
        return sum(b - a for a, b in _intersect(seen, tiv)) >= need - 1e-7


def _piece_of(e: Event, box: tuple, obs) -> bool:
    """Does the padded box (t0, t1, f_lo, f_hi) hold a piece of the event: overlapping it in frequency (FREQ_OVERLAP of
    the narrower) and in analysed time."""
    if e.window or not freq_overlaps(e.f_lo, e.f_hi, box[2], box[3]):
        return False
    lo, hi = max(e.t0, box[0]), min(e.t1, box[1])
    if hi <= lo:
        return False
    return obs is None or any(min(hi, b) > max(lo, a) for a, b in obs)


# ----------------------------------------------------------------------------------------------- identities
class Identities:
    """The identities each identity-linked waveform's results confirm across the recording (stage 3, >= 24 bits net):
    {waveform: {identity: info}}, and which pooled results confirm each (for leaving a box out). A result found in one of K
    windows of a long recording confirms an identity only with log2 K bits more (phase 12G: any of the K may have found it)."""

    def __init__(self, pool: ResultPool):
        self.known: dict[str, dict] = {}
        self.by: dict[tuple, list[int]] = {}
        for i, it in enumerate(pool.items):
            dem = registry.demodulator(it.waveform)
            if dem is None or it.d is None or not it.d.events or not getattr(dem, "identity_linked", False):
                continue
            for g, info in dem.confirmed_identities(it.d.events, it.d.search, math.log2(it.looks)).items():
                self.known.setdefault(it.waveform, {}).setdefault(g, info)
                self.by.setdefault((it.waveform, g), []).append(i)

    def n(self, waveform: str) -> int:
        return len(self.known.get(waveform, {}))

    def outside(self, pool: ResultPool, waveform: str, groups: set, box_own: dict) -> dict:
        """The identities among `groups` that the evidence outside one box still confirms (box_own: pooled item ->
        the ids of the events the box owns in it)."""
        dem = registry.demodulator(waveform)
        out = {}
        mine_all = self.known.get(waveform, {})
        for g in groups:
            if g not in mine_all:
                continue
            info = mine_all[g]
            for i in self.by.get((waveform, g), []):
                mine = box_own.get(i)
                if not mine:
                    out[g] = info
                    break
                d, owed = pool.items[i].d, math.log2(pool.items[i].looks)
                rest = [e for e in d.events if e.group == g and id(e) not in mine]
                if g in dem.confirmed_identities(rest, d.search, owed):
                    out[g] = info
                    break
        return out


def _linked(it: Pooled, own_v: list, own_d: list, known: dict, n_known: int):
    """(v, d) of a box's own events of one identity-linked waveform re-scored against the known identities, or None."""
    ver, dem = registry.verifier(it.waveform), registry.demodulator(it.waveform)
    lv = [e for e in own_v if e.group in known]
    ld = [e for e in own_d if e.group in known]
    if not lv and not ld:
        return None
    v = d = None
    if it.v is not None and lv and ver is not None:
        p = ver.bound_linked(lv, it.v.search, known, n_known)
        p = None if p is None else min(0.0, p + LINK_CHOICE)
        ok = p is not None and p <= VERIFY_MAX_LOG10_PFA        # the guard is the identity confirmed elsewhere, not this channel
        v = replace(it.v, verified=ok, log10_pfa=p, score=float(len(lv)), events=list(lv), handoff=dict(it.v.handoff),
                    evidence=f"identity-linked: {len(lv)} own events of {n_known} known identities" + (f", log10 Pfa {p:.1f}" if p is not None else ""))
    if it.d is not None and ld and dem is not None:
        bits, ok, weak = dem.check_linked(ld, it.d.search, known, n_known)
        bits = max(0.0, bits - 1.0) if ok else 0.0
        d = replace(it.d, ok=ok, weak=bool(weak), integrity_bits=float(bits), n_ok=len(ld), events=list(ld), fields={},
                    evidence=f"identity-linked: {len(ld)} own checks of {n_known} known identities, {bits:.0f} integrity bits")
    return v, d


def band_cover(events: list, f_lo: float, f_hi: float, min_hz: float = 0.0) -> float:
    """The fraction of the box's width [f_lo, f_hi] the union of these events' bands covers (round 3: a waveform
    labels a box only from BAND_COVER_MIN up; a 1 MHz packet inside a 22 MHz burst box, or twelve 12.5 kHz channels in
    a 2.7 MHz merged box, are the box's contents, not its label). No box is narrower than the step the detector draws
    boxes at (min_hz: its bin, or the capture's narrowest box, box_quantum): one event narrower than that explains one
    step about its centre, so a 12.5 kHz DMR burst explains the 98 kHz box the detector drew around it; several narrow
    events add only their own widths (eight P25 channels in a 23-step box are its contents, not its label)."""
    w = f_hi - f_lo
    if w <= 0:
        return 1.0 if events else 0.0
    one = 0.0
    for e in events:
        lo, hi = float(e.f_lo), float(e.f_hi)
        if hi - lo < min_hz:
            c = 0.5 * (lo + hi)
            lo, hi = c - 0.5 * min_hz, c + 0.5 * min_hz
        one = max(one, min(hi, f_hi) - max(lo, f_lo))
    iv = sorted((max(e.f_lo, f_lo), min(e.f_hi, f_hi)) for e in events if min(e.f_hi, f_hi) > max(e.f_lo, f_lo))
    tot, cur = 0.0, None
    for a, z in iv:
        if cur is None or a > cur[1]:
            if cur is not None:
                tot += cur[1] - cur[0]
            cur = [a, z]
        else:
            cur[1] = max(cur[1], z)
    if cur is not None:
        tot += cur[1] - cur[0]
    return min(1.0, max(tot, one) / w)


# ----------------------------------------------------------------------------------------------- one emission, several waveforms
# Phase 8P. The waveforms a record marks as coexisting (`coexist:`) are parts of ONE emission with the record's main
# waveform (`waveforms:`): an FM station's analog carrier and its HD Radio sidebands (and SAME in its audio), an LTE cell
# and its LTE-M or its NB-IoT anchor in the guard band. The box rule applies this both ways:
#   * covering a box: the main waveform's own events and its coexisting waveforms' own events in the box cover it together
#     (emission_cover: the union of their bands, which is the sum of their covers where they lie side by side as the
#     analog carrier and the sidebands do, an overlap counted once), and the box takes the MAIN waveform's label at the
#     main waveform's own level;
#   * a coexisting waveform is never a competing label: where the best result of a box is a coexisting waveform and the
#     record's main waveform reaches verified in the box, the main waveform takes the box at its own level, the part
#     listed in `also` (_one_box); a box of an always-on track whose contents (events narrower than the box) are a
#     coexisting waveform of the track's own record keeps the track's label, the contents still reported (`contains`,
#     label_boxes; the track row's `coexist` column lists them as before).
def coexisting_parts(it: Pooled) -> list[str]:
    """The coexisting waveforms of a pooled result's record, when its waveform is that record's main waveform."""
    e = it.entry or {}
    if it.waveform not in (e.get("waveforms") or []):
        return []
    return [w for w in (e.get("coexist") or []) if w != it.waveform]


def emission_cover(it: Pooled, events: list, own_by_wf: dict, f_lo: float, f_hi: float, min_hz: float = 0.0) -> float:
    """The cover (band_cover) of a main waveform's own events in a box together with its record's coexisting waveforms'
    own events there (own_by_wf: waveform -> its own events in the box). 0 for a waveform that is not its record's main
    waveform, or without coexisting events in the box."""
    co = [w for w in coexisting_parts(it) if own_by_wf.get(w)]
    if not co:
        return 0.0
    return band_cover(list(events) + [x for w in co for x in own_by_wf[w]], f_lo, f_hi, min_hz)


def _merge_contents(contents: list) -> list:
    """[(waveform, Level, events)] one per waveform (best level, most events), best level first."""
    best: dict = {}
    for w, lv, n in contents:
        if w not in best or (int(lv), n) > (int(best[w][0]), best[w][1]):
            best[w] = (lv, n)
    return sorted(((w, lv, n) for w, (lv, n) in best.items()), key=lambda x: (-int(x[1]), -x[2], x[0]))


def contains_text(contents: list) -> str:
    """The `contains` column: "waveform:level:events" joined by ";" (best level first)."""
    return ";".join(f"{w}:{Level(lv).name.lower()}:{n}" for w, lv, n in contents)


# ----------------------------------------------------------------------------------------------- label the boxes
def _names_variant(w: str) -> bool:
    """Does this waveform's demodulator name a variant without a check (analogue voice, which has none: only the variant says what a land-mobile record's label found)?"""
    from ..core import registry
    return bool(getattr(registry.demodulator(w), "names_variant", False))


def _label_for(it: Pooled, d, track_cl) -> str:
    """The record label of a pooled waveform: the track's own label when the box confirms the track's waveform under
    the track's record, else the record's label with the demodulator's variant; or the text the record keeps for that waveform and variant (`shown_as`)."""
    lab = it.entry.get("label") or it.waveform
    if track_cl is not None and it.waveform == track_cl.waveform_id and it.entry.get("id") == track_cl.entry_id:
        text = bare(track_cl.label)
        if text != lab and not text.startswith(lab + "/"):
            return text
        var = text[len(lab) + 1:]
    else:
        var = d.variant if d is not None and d.variant and (d.ok or _names_variant(it.waveform)) else ""
    return shown_as(it.entry, it.waveform, var)


def label_boxes(tracks: list, rows: list[dict], pool: ResultPool | None, observed: list[tuple[float, float]] | None,
                stage1_conf: dict | None = None, estimate: bool | None = None, split: bool = True) -> dict[int, list[BoxLabel]]:
    """track id -> [BoxLabel] of its regions (in time order). `rows` are run_capture's (with `_class`, `level`,
    `estimate`); `stage1_conf` {track id: candidate confidence of the track's stage-1 record} for the estimates.

    The choice for a box without own evidence (`estimate`, default BOX_ESTIMATE): the track's label is a statement
    about the emissions the track groups; a box of a station or carrier (always-on) is a slice of that emission and
    takes the label and level; a box of any other track is a member of what stage 1 measured, so it takes the track's
    label as an estimate at CANDIDATE (the PLAN 3.6 rule: a detection that inherits a label is written `~label`), never
    verified or confirmed. `estimate=False` leaves those boxes `signal`.

    `split` (default): an event the detector cut into several boxes (its analysed part covered only by their union,
    _Cover) is owned by each of those pieces; False: only by a box that holds it whole (Support.owns)."""
    est = BOX_ESTIMATE if estimate is None else estimate
    pool = pool or ResultPool()
    idx = _Index(pool)
    ids = Identities(pool)
    cover = _Cover(tracks, observed) if split else None
    row_of = {r["track"]: r for r in rows}
    s1 = stage1_conf or {}
    quantum = box_quantum(tracks)
    out: dict[int, list[BoxLabel]] = {}
    for t in tracks:
        row = row_of.get(t.tid)
        cl = row.get("_class") if row else None
        t_level = Level[row["level"].upper()] if row and row.get("level") else Level.DETECTED
        t_label = bare(row["estimate"]) if row and row.get("estimate") not in (None, "", "signal") else ""
        tsup = Support.of(t, observed) if t.regions else None
        rec_parts = _record_parts(pool, row.get("entry", "") if row else "")   # phase 8P: the track record's coexisting waveforms
        regs = sorted(t.regions, key=lambda r: (r.t0, r.f_lo))
        labs = []
        # phase 11A: a track that is always on under a record of packets (a clock line that Bluetooth crosses): its boxes are no slices of
        # the packets' emission
        packets = bool(tsup is not None and tsup.always_on and row and _is_packets(pool, row.get("entry", "")))
        t_width = float(t.f_hi - t.f_lo)
        for k, reg in enumerate(regs):
            step = quantum.get(float(reg.bin_hz), 0.0)
            b = _one_box(reg, t.tid, k, pool, idx, ids, observed, cl, cover, step, PACKET_TIME_MIN if packets else 0.0)
            slice_ = not packets and float(reg.f_hi - reg.f_lo) <= max(SLICE_MAX_WIDTH * t_width, BOX_QUANTUM_MAX_BINS * float(reg.bin_hz))
            if b.level < Level.VERIFIED or (tsup is not None and tsup.always_on and slice_ and b.level < t_level):
                t_wave = cl.waveform_id if (cl is not None and t_level >= Level.VERIFIED) else ""
                parts_only = bool(tsup is not None and tsup.always_on and b.contains and b.contains[0][0] in rec_parts)
                beside = bool(tsup is not None and tsup.always_on and slice_ and t_level >= Level.VERIFIED and _only_narrow(b, t_wave))
                if b.contains and b.contains[0][0] != t_wave and not parts_only and not beside:
                    # round 3: nothing explains the box's band, but its time holds verified events of a waveform that
                    # is not the track's own: the box is reported as holding them (contains), never labelled by them
                    w0, lv0, n0 = b.contains[0]
                    b = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_CONTAINS,
                                evidence=f"contains {n0} {w0} event{'s' if n0 != 1 else ''} at {Level(lv0).name.lower()}, "
                                         f"covering {b.covers.get(w0, 0.0):.2f} of its width")
                elif tsup is not None and tsup.always_on and slice_ and t_level > Level.DETECTED and t_label:
                    b = replace(b, label=written(t_label, t_level), level=t_level, confidence=float(row["confidence"] or 0.0),
                                waveform=cl.waveform_id if cl else "", entry=row.get("entry", ""), how=HOW_ALWAYS_ON,
                                evidence=f"slice of an always-on track (coverage {tsup.coverage:.2f})")
                elif est and t_level > Level.DETECTED and t_label and (slice_ or packets or not (tsup is not None and tsup.always_on)):
                    conf = min(float(s1.get(t.tid, row.get("confidence") or 0.0) or 0.0), CANDIDATE_CONF_CAP)
                    b = replace(b, label=written(t_label, Level.CANDIDATE), level=Level.CANDIDATE, confidence=conf,
                                waveform="", entry=row.get("entry", ""), how=HOW_TRACK,
                                evidence=("no own evidence; " if not b.n_events else "own events below verified; ") + "the track's label as an estimate")
                else:
                    b = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_NONE)
            labs.append(b)
        out[t.tid] = labs
    return out


NARROW_PART = 0.1            # a narrow carrier over less than this much of a box's width says nothing about the rest of it


def _only_narrow(b, t_wave: str) -> bool:
    """Is all that a box holds besides its track's waveform land-mobile or paging carriers (12.5 to 25 kHz), each over less than NARROW_PART of its width? Such a box is still
    a slice of its always-on track: a P25 control channel at 769.2 MHz in a box over 734 to 783 MHz does not make it less of the LTE downlink (wave 3C). It is listed in `contains`."""
    from .emitters import PEAKS
    return all(w == t_wave or w in PEAKS and b.covers.get(w, 0.0) < NARROW_PART for w, _, _ in b.contains)


def _is_packets(pool: ResultPool, entry_id: str) -> bool:
    """Does record `entry_id`, as the pool holds it, come in bursts only: packets (temporal: bursty), or a phone's uplink (`either`: short or
    long bursts)? A trunked or paging channel (`either` as well) can be on all the time, and a microwave oven is on for half of the time and more: its on-periods are the track."""
    e = next((it.entry for it in pool.items if (it.entry or {}).get("id") == entry_id), None) if entry_id else None
    return e is not None and e["id"] != "microwave_oven" and (e.get("temporal") == "bursty" or bool(e.get("waveforms")) and set(e["waveforms"]) <= {"lte_ul", "nr_ul"})


def _time_cover(events: list, t0: float, dur: float) -> float:
    """The fraction of the box's time these events fill."""
    iv = _merge([(max(e.t0, t0), min(e.t1, t0 + dur)) for e in events if min(e.t1, t0 + dur) > max(e.t0, t0)])
    return sum(b - a for a, b in iv) / dur if dur > 0 else 1.0


def _record_parts(pool: ResultPool, entry_id: str) -> set:
    """The coexisting waveforms of record `entry_id` (as the pool holds the record: every result keeps its record)."""
    if not entry_id:
        return set()
    for it in pool.items:
        if (it.entry or {}).get("id") == entry_id:
            return set(it.entry.get("coexist") or [])
    return set()


BOX_QUANTUM_MIN_BOXES = 20          # the narrowest box sets the step only among at least this many boxes
BOX_QUANTUM_MAX_BINS = 8            # ... and never beyond this many detector columns: over 61 wide looks the narrowest box of a
                                    # look is 1 to 6 columns; where the mask floods (491.52 MSps, VHF: 46 boxes, each the whole
                                    # 489 MHz band) the narrowest box is no step, and a 12.5 kHz channel does not explain it


def box_quantum(tracks: list) -> dict[float, float]:
    """{detector bin width: the narrowest box the detector drew at that resolution in this capture}: how narrow a box
    around one emitter can be. Region.bin_hz is the mask's column, but the masks do not draw one-column boxes everywhere
    (the 2026-11-10 sweep at 25 MSps: 24.4 kHz columns, no box narrower than 97.7 kHz, 116 of 225 boxes on LMR UHF 450
    exactly that wide around 12.5 kHz channels). With fewer than BOX_QUANTUM_MIN_BOXES boxes the bin is the step;
    sub-channel regions of --split-wide carry their own resolution and are kept apart. The step is at most
    BOX_QUANTUM_MAX_BINS columns (review of phase 10W): a look whose every box is a flooded mask has no narrow box to
    learn the step from."""
    q: dict[float, list] = {}
    for t in tracks:
        for r in t.regions:
            w = float(r.f_hi - r.f_lo)
            if w > 0:
                q.setdefault(float(r.bin_hz), []).append(w)
    return {k: (min(max(k, min(ws)), BOX_QUANTUM_MAX_BINS * k) if len(ws) >= BOX_QUANTUM_MIN_BOXES else k) for k, ws in q.items()}


def _one_box(reg, tid: int, k: int, pool: ResultPool, idx: _Index, ids: Identities, observed, track_cl, cover: _Cover | None = None,
             min_hz: float | None = None, min_time: float = 0.0) -> BoxLabel:
    """The best own evidence of one box over the pool (identity-linked where it helps); with `cover`, also the events
    the detector split over this box and others. `min_time`: packets more than twice as wide as the box label it only when they
    fill this much of its time; less, they cross it, and are its contents."""
    b = BoxLabel(reg, tid, k)
    pt, pf = PAD_ROWS * float(reg.row_s), PAD_BINS * float(reg.bin_hz)
    cand: dict[int, dict] = {}
    for i, which, e in idx.near(reg.t0 - pt, reg.t0 + reg.dur + pt, reg.f_lo - pf, reg.f_hi + pf):
        cand.setdefault(i, {"v": [], "d": []})[which].append(e)
    if not cand:
        return b
    lo = min(e.t0 for c in cand.values() for es in c.values() for e in es)
    hi = max(e.t1 for c in cand.values() for es in c.values() for e in es)
    near_obs = [(a, z) for a, z in (observed or []) if z >= lo and a <= hi] if observed is not None else None
    sup = box_support(reg, near_obs if near_obs else (observed if observed is not None else None))
    own: dict[int, dict] = {}
    padded = sup.boxes[0]
    pieces = set()
    for i, c in cand.items():
        o = {"v": [], "d": []}
        for which in ("v", "d"):
            for e in c[which]:
                if sup.owns(e):
                    o[which].append(e)
                elif cover is not None and _piece_of(e, padded, sup.observed) and cover.covered(e):
                    o[which].append(e)
                    pieces.add((round(e.t0, 7), round(e.f_lo)))
        if o["v"] or o["d"]:
            own[i] = o
    if not own:
        return b
    return _judge(b, own, pieces, pool, ids, track_cl, min_hz, min_time)


def _judge(b: BoxLabel, own: dict, pieces: set, pool: ResultPool, ids: Identities, track_cl, min_hz: float | None = None, min_time: float = 0.0) -> BoxLabel:
    """The label the events `own` {pooled index: {"v": [...], "d": [...]}} of a region give it (_one_box's second half; pipeline.tighten asks it of single emissions)."""
    reg = b.region
    box_own_ids = {i: {id(e) for e in o["v"] + o["d"]} for i, o in own.items()}
    for i, o in own.items():
        w = pool.items[i].waveform
        nv, nd = b.owned.get(w, (0, 0))
        b.owned[w] = (max(nv, len(o["v"])), max(nd, len(o["d"])))
    results = []          # (rank, item, v, d, level, conf, why, how, n_events, linked, pooled index)
    contents = []         # (waveform, level, events) of the results too narrow to explain the box's band
    min_box = float(min_hz if min_hz is not None else (getattr(reg, "bin_hz", 0.0) or 0.0))
    own_by_wf: dict = {}  # waveform -> its own events in this box, over every pooled result (phase 8P: coexisting parts)
    for i, o in own.items():
        own_by_wf.setdefault(pool.items[i].waveform, []).extend(o["v"] + o["d"])
    combined: dict = {}   # waveform -> the cover of its record's whole emission (itself and its coexisting waveforms)
    for i, o in own.items():
        it = pool.items[i]
        v = it.v
        if v is not None and v.events is not None:
            v = v if len(o["v"]) == len(v.events) else restrict_verify(v, o["v"], "own box")
        d = it.d
        if d is not None and d.events is not None:
            d = d if len(o["d"]) == len(d.events) else restrict_demod(d, o["d"], "own box")
        v, d = pay(v, d, it.looks)
        level, conf, why = ladder(0.0, v, d)
        how, linked = HOW_OWN, {}
        if level < Level.CONFIRMED and ids.n(it.waveform):
            groups = {e.group for e in o["v"] + o["d"] if e.group is not None}
            known = ids.outside(pool, it.waveform, groups, box_own_ids)
            if known:
                lk = _linked(it, o["v"], o["d"], known, ids.n(it.waveform))
                if lk is not None:
                    lk = pay(*lk, it.looks)
                    l_level, l_conf, l_why = ladder(0.0, *lk)
                    if (l_level, l_conf) > (level, conf):
                        v, d = lk
                        level, conf, why, how = l_level, l_conf, l_why, HOW_LINKED
                        linked = {"waveform": it.waveform, "known": ids.n(it.waveform), "events": len(lk[0].events if lk[0] else lk[1].events)}
        n_ev = max(len(o["v"]), len(o["d"]))
        mine = 1 if (track_cl is not None and it.waveform == track_cl.waveform_id) else 0
        rank = (int(level), mine, 1 if it.role == "ladder" else 0, round(conf, 6), n_ev)
        cov = band_cover(o["v"] + o["d"], reg.f_lo, reg.f_hi, min_box)
        b.covers[it.waveform] = max(b.covers.get(it.waveform, 0.0), cov)
        cov = max(cov, emission_cover(it, o["v"] + o["d"], own_by_wf, reg.f_lo, reg.f_hi, min_box))
        combined[it.waveform] = max(combined.get(it.waveform, 0.0), cov)
        if min_time > 0:
            es = own_by_wf[it.waveform]
            crossed = reg.f_hi - reg.f_lo < 0.5 * max(e.f_hi - e.f_lo for e in es)
            if crossed and _time_cover(es, float(reg.t0), float(reg.dur)) < min_time:
                cov = 0.0
        if cov < BAND_COVER_MIN:                            # it is inside the box, not the box: contents
            if level >= Level.VERIFIED:
                contents.append((it.waveform, level, n_ev))
            continue
        results.append((rank, it, v, d, level, conf, why, how, n_ev, linked, i))
    b.contains = _merge_contents(contents)
    if not results:
        b.n_events = max((n for _, _, n in contents), default=0)
        return b
    results.sort(key=lambda x: x[0], reverse=True)
    # phase 8P: a record's coexisting waveforms are parts of its main waveform's emission, never a competing label: where
    # the best result is such a part and the record's main waveform reaches verified in the box, the main waveform takes the
    # box at its own level (the part stays listed in `also`)
    if results[0][4] >= Level.VERIFIED:
        main = next((r for r in results[1:] if r[4] >= Level.VERIFIED and results[0][1].waveform in coexisting_parts(r[1])), None)
        if main is not None:
            results.remove(main)
            results.insert(0, main)
    rank, it, v, d, level, conf, why, how, n_ev, linked, i_best = results[0]
    b.n_events = n_ev
    b.n_split = len({(round(e.t0, 7), round(e.f_lo)) for e in own[i_best]["v"] + own[i_best]["d"]} & pieces)
    b.cover = combined.get(it.waveform, b.covers.get(it.waveform, 0.0))
    if level < Level.VERIFIED:
        return b
    b.label = written(_label_for(it, d, track_cl), level)
    b.level, b.confidence, b.waveform, b.entry, b.how = level, conf, it.waveform, it.entry.get("id", ""), how
    kinds = {e.kind for e in (v.events if v is not None and v.events else []) + (d.events if d is not None and d.events else []) if e.kind}
    b.evidence = f"{n_ev} own {next(iter(kinds)) if len(kinds) == 1 else 'event'}{'s' if n_ev != 1 else ''}; {why}"
    b.linked = linked
    b.log10_pfa = bound(v, d)
    if d is not None and d.ok:
        b.bits = float(d.integrity_bits)
        b.payload = d.payload.value if hasattr(d.payload, "value") else str(d.payload)
        b.encryption = d.encryption or ""
        pe = own_channel_payload(d, own[i_best]["d"])          # a result merged over channels: the box's own channel's
        if pe is not None:
            b.payload, b.encryption = pe[0].value, pe[1]
    seen = {it.waveform}
    for r in results[1:]:
        if r[4] >= Level.VERIFIED and r[1].waveform not in seen:
            seen.add(r[1].waveform)
            b.also.append((r[1].waveform, r[4]))
    return b


# ----------------------------------------------------------------------------------------------- summaries
COUNT_LEVELS = ("confirmed", "verified", "candidate", "detected")


def track_counts(boxes: list[BoxLabel]) -> dict:
    """The per-track columns of lut_regions.csv: boxes at each level, and the box labels with counts
    ("level:label:n" joined by ";", most first)."""
    from collections import Counter
    c = Counter(b.level.name.lower() for b in boxes)
    labs = Counter((b.level.name.lower(), b.label) for b in boxes)
    order = sorted(labs.items(), key=lambda kv: (-kv[1], -int(Level[kv[0][0].upper()]), kv[0][1]))
    out = {f"boxes_{lv}": c.get(lv, 0) for lv in COUNT_LEVELS}
    out["box_labels"] = ";".join(f"{lv}:{lab}:{n}" for (lv, lab), n in order)
    return out


def summary_rows(capture: str, boxes: dict[int, list[BoxLabel]]) -> list[dict]:
    """The compact pinned summary of one capture: boxes counted by level, label and how they were labelled."""
    from collections import Counter
    c = Counter((b.level.name.lower(), b.label, b.how) for bs in boxes.values() for b in bs)
    return [{"capture": capture, "level": lv, "label": lab, "how": how, "boxes": n}
            for (lv, lab, how), n in sorted(c.items(), key=lambda kv: (-int(Level[kv[0][0].upper()]), kv[0][1], kv[0][2]))]


# ----------------------------------------------------------------------------------------------- frames the detector did not analyse
def event_coverage(pool: ResultPool, observed: list[tuple[float, float]] | None, tracks: list, as_boxes: bool = True) -> dict:
    """Where the events of the pool lie relative to the detector (phase 6B report): per waveform, the events (a
    verifier's, else its demodulator's; one per time-frequency spot across the results of a waveform) inside analysed
    time and held whole by some box ("boxed"), held only by the union of the boxes the detector split it into
    ("split"), held by no box ("no_box"), and outside the analysed frames ("unanalysed"). With
    `as_boxes`, each unanalysed event is also labelled as if it were a detection of its own (a region over the event's
    time and frequency span, pseudo-boxes of overlapping events merged): the level it would reach ("as_box")."""
    from collections import Counter
    obs = sorted(observed or [])
    starts = [a for a, _ in obs]

    def analysed(e) -> bool:
        i = bisect.bisect_right(starts, e.t1) - 1
        while i >= 0 and obs[i][1] >= e.t0:
            if min(e.t1, obs[i][1]) > max(e.t0, obs[i][0]) or (e.t1 <= e.t0 and obs[i][0] <= e.t0 <= obs[i][1]):
                return True
            i -= 1
        return False

    regs = sorted((r for t in tracks for r in t.regions), key=lambda r: r.t0)
    cover = _Cover(tracks, observed)
    r_t0 = [r.t0 for r in regs]
    longest = max((r.dur for r in regs), default=0.0)
    seen: dict[str, set] = {}
    out: dict[str, Counter] = {}
    loose: dict[str, list] = {}
    for it in pool.items:
        r = it.v if (it.v is not None and it.v.events) else it.d
        for e in (r.events or []) if r is not None else []:
            if e.window:
                continue
            key = (round(e.t0, 5), round(e.fc / 1e4))
            if key in seen.setdefault(it.waveform, set()):
                continue
            seen[it.waveform].add(key)
            c = out.setdefault(it.waveform, Counter())
            if observed is not None and not analysed(e):
                c["unanalysed"] += 1
                loose.setdefault(it.waveform, []).append(e)
                continue
            j = bisect.bisect_left(r_t0, e.t0 - longest - 1e-3)
            k = bisect.bisect_right(r_t0, e.t1 + 1e-3)
            whole = any(box_support(rg, observed).owns(e) for rg in regs[j:k] if rg.f_hi >= e.f_lo and rg.f_lo <= e.f_hi)
            c["boxed" if whole else ("split" if cover.covered(e) else "no_box")] += 1
    res = {w: dict(c) for w, c in out.items()}
    if as_boxes and loose:
        from ..core.tracks import Region
        ids = Identities(pool)
        idx = _Index(pool)
        r0 = regs[0] if regs else None
        for w, evs in loose.items():
            lv = Counter()
            merged: list[list[float]] = []
            for e in sorted(evs, key=lambda e: (e.t0, e.f_lo)):
                if merged and e.t0 <= merged[-1][1] and e.f_lo <= merged[-1][3] and e.f_hi >= merged[-1][2]:
                    m = merged[-1]
                    m[1], m[2], m[3] = max(m[1], e.t1), min(m[2], e.f_lo), max(m[3], e.f_hi)
                else:
                    merged.append([e.t0, e.t1, e.f_lo, e.f_hi])
            for a, z, lo, hi in merged:
                rg = Region("pseudo", lo, hi, a, max(z - a, 0.0), -1, getattr(r0, "rate", 0.0), getattr(r0, "fc_cap", 0.0),
                            getattr(r0, "bin_hz", 0.0), getattr(r0, "row_s", 0.0), getattr(r0, "frame_s", 0.0))
                b = _one_box(rg, -1, 0, pool, idx, ids, [(a, max(z, a))], None)
                lv[(b.level.name.lower(), b.waveform or "-")] += 1
            res[w]["as_box"] = {f"{k[0]}:{k[1]}": n for k, n in lv.most_common()}
            res[w]["pseudo_boxes"] = len(merged)
    return res


def box_event_counts(boxes: dict[int, list[BoxLabel]]) -> dict:
    """Per waveform: the boxes holding at least one of its located events (a verifier event: a sync, an L-SIG) and
    the boxes holding at least one of its passed checks (a demodulator event: a CRC, an FCS), whatever level they
    reach (phase 6B round 2 report numbers)."""
    out: dict[str, dict] = {}
    for bs in boxes.values():
        for b in bs:
            for w, (nv, nd) in b.owned.items():
                c = out.setdefault(w, {"located": 0, "checked": 0})
                c["located"] += nv > 0
                c["checked"] += nd > 0
    return out


# ----------------------------------------------------------------------------------------------- the track follows its boxes
def box_area(b: BoxLabel) -> float:
    """A box's airtime x bandwidth (s x Hz)."""
    return max(float(b.region.dur), 0.0) * max(float(b.region.f_hi - b.region.f_lo), 0.0)


def from_boxes(boxes: list[BoxLabel], track_waveform: str = "") -> dict | None:
    """What a track's own-evidence boxes say (boxes a waveform labels from their own events or identity-linked, at
    verified or above; round 3: only boxes whose band the waveform explains, BAND_COVER_MIN, so contents never count):
    the waveform whose boxes hold the most airtime x bandwidth (round 3: a few narrow packets cannot outvote a
    channel-wide signal; ties: the best level, then the track's own waveform), the best level and best box of that
    waveform, its boxes and its share of the area, and the minority waveforms {waveform: boxes}. None without such
    boxes."""
    from collections import Counter, defaultdict
    ev = [b for b in boxes if b.how in (HOW_OWN, HOW_LINKED) and b.level >= Level.VERIFIED and b.waveform]
    if not ev:
        return None
    cnt = Counter(b.waveform for b in ev)
    area: dict = defaultdict(float)
    for b in ev:
        area[b.waveform] += box_area(b)
    best_lv = {w: max(int(b.level) for b in ev if b.waveform == w) for w in cnt}
    w = max(cnt, key=lambda x: (area[x], best_lv[x], x == track_waveform, cnt[x], x))
    best = max((b for b in ev if b.waveform == w), key=lambda b: (int(b.level), b.confidence, b.bits))
    total = sum(area.values())
    whole = sum(box_area(b) for b in boxes)
    return {"waveform": w, "count": cnt[w], "n": len(ev), "level": Level(best_lv[w]), "best": best,
            "area_share": (area[w] / total) if total > 0 else 1.0,
            "track_share": (area[w] / whole) if whole > 0 else 1.0, "n_boxes": len(boxes),
            "minority": {x: n for x, n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if x != w}}


def share_text(res: dict | None, followed: bool = True) -> str:
    """The `label_share` column: boxes the waveform labels / boxes labelled by any waveform, and its share of their
    airtime x bandwidth; when the track did not follow its boxes for want of MIN_TRACK_SHARE (round 3 of wave 3B), the
    waveform, its boxes among all the track's boxes and its share of the track's airtime x bandwidth."""
    if not res:
        return ""
    if not followed:
        return (f"{res['waveform']} below the track share: {res['count']}/{res.get('n_boxes', res['n'])} boxes, "
                f"{res.get('track_share', 0.0):.3f} of the track's area (< {MIN_TRACK_SHARE})")
    return f"{res['count']}/{res['n']} boxes, {res['area_share']:.2f} of the area"


def track_contents(boxes: list[BoxLabel]) -> str:
    """The per-track `box_contains` column: every box's contents summed by waveform, "waveform:best level:boxes"."""
    best: dict = {}
    for b in boxes:
        for w, lv, _ in b.contains:
            lv0, n0 = best.get(w, (Level.DETECTED, 0))
            best[w] = (max(lv0, lv), n0 + 1)
    return ";".join(f"{w}:{Level(lv).name.lower()}:{n}" for w, (lv, n) in sorted(best.items(), key=lambda kv: (-int(kv[1][0]), -kv[1][1], kv[0])))


def minority_text(res: dict | None, followed: bool = True) -> str:
    """The `box_minority` column: the other waveforms a track's own-evidence boxes carry, "waveform:boxes" by count; when
    the track did not follow its boxes (below MIN_TRACK_SHARE), the boxes' leading waveform is a minority too."""
    if not res:
        return ""
    items = dict(res.get("minority", {}))
    if not followed:
        items = {res["waveform"]: res["count"], **items}
    return ";".join(f"{w}:{n}" for w, n in sorted(items.items(), key=lambda kv: (-kv[1], kv[0])))


def unsettled_packets(boxes: list[BoxLabel], track_waveform: str) -> bool:
    """Phase 11A: is a verified packet label of an always-on track carried by less than PACKET_TRACK_SHARE of its boxes' area?"""
    res = from_boxes(boxes, track_waveform)
    return res is None or res["waveform"] != track_waveform or res["track_share"] < PACKET_TRACK_SHARE


def retarget_estimates(boxes: list[BoxLabel], label: str, entry: str, conf: float) -> None:
    """The boxes of a track without evidence of their own (track estimate, or none) take the track's new label as a
    candidate estimate (the track's label changed to what its own-evidence boxes carry)."""
    for b in boxes:
        if b.how in (HOW_TRACK, HOW_NONE) and b.level <= Level.CANDIDATE:
            b.label, b.level, b.confidence, b.waveform, b.entry, b.how = written(label, Level.CANDIDATE), Level.CANDIDATE, min(conf, CANDIDATE_CONF_CAP), "", entry, HOW_TRACK
            b.evidence = ("no own evidence; " if not b.n_events else "own events below verified; ") + "the track's label (from its boxes) as an estimate"
