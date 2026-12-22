"""Own evidence labels, band evidence annotates (phase 5F): which of a stage's findings belong to one track.

A verifier or demodulator searches a whole channel of the recording once (the cascade caches the result per waveform
and channel), so what it finds is evidence about the channel: on 2.4 GHz a BR/EDR piconet hops through every channel,
LE links through 37 and a Wi-Fi PPDU covers 20 MHz, so a box would take the label of packets that are not its own. In
the file pipeline a track is labelled only from its OWN evidence:

  * `Support.of(track, observed)`: the track's detector regions (time x frequency boxes), padded by the detector's
    resolution (PAD_ROWS rows, PAD_BINS bins: a packet whose box the detector clipped by a row still counts), the
    detector's analysed frames (`observed`: a mask detector looks at one frame in two to four), and the track's
    coverage, the fraction of the analysed time its regions fill.
  * `owns(support, event)`: frequency, the event's band overlaps a padded region band (the track band for an
    always-on track) by at least FREQ_OVERLAP of the narrower of the two; time, the part of the event inside the
    analysed frames is covered by those regions (an event the detector never looked at is nobody's own); a "window"
    event (a statement about the whole analysed window: a pilot line, a PSS fold) is own when the track covers at least
    WINDOW_FRACTION of the analysed part of that window. A track that covers WINDOW_FRACTION of the analysed time
    (`always_on`: an FM station, an LTE or ATSC carrier, a control channel) owns every event in its band, so nothing
    changes for it.
  * `attribute(support, waveform, v, d)`: the cached results restricted to the own events, with the bound and the
    integrity bits recomputed by the waveform's own code (Verifier.bound_events, Demodulator.check_events) with the
    size of the WHOLE search; plus the level the rest (in band, outside the support) reaches on its own, which the row
    reports (`in_band`) and which never changes the track's label or level. Own == all: the results are returned
    unchanged.

The live loop (pipeline.scheduler) does not use this: there the claim is about the channel (docs/PLAN.md 3.6).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field, replace

from ..core import registry
from ..core.types import DemodResult, Event, Level, Payload, VerifyResult
from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA, Verifier
from ..stage3_demod.base import Demodulator

PAD_ROWS = 1.0            # time padding of every region, in detector rows (one each side)
PAD_BINS = 1.0            # frequency padding of every region, in detector bins (one each side)
FREQ_OVERLAP = 0.5        # an event and a region overlap in frequency by >= this fraction of the narrower of the two
WINDOW_FRACTION = 0.5     # a window event is own when the track covers >= this of its analysed part; always_on above it
TIME_EPS = 1e-9


def _merge(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1] + TIME_EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap_len(a: tuple[float, float], ivs: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(a[1], y) - max(a[0], x)) for x, y in ivs)


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def freq_overlaps(e_lo: float, e_hi: float, lo: float, hi: float, frac: float = FREQ_OVERLAP) -> bool:
    """The event band [e_lo, e_hi] and the box band [lo, hi] overlap by >= frac of the narrower of the two."""
    ov = min(e_hi, hi) - max(e_lo, lo)
    narrow = min(e_hi - e_lo, hi - lo)
    if narrow <= 0:                       # a zero-width event or box: its frequency lies inside the other
        return max(e_lo, lo) <= min(e_hi, hi)
    return ov >= frac * narrow - 1e-6


@dataclass
class Support:
    """A track's own time and frequency support (see the module docstring)."""

    boxes: list[tuple[float, float, float, float]]          # (t0, t1, f_lo, f_hi) of every region, padded
    band: tuple[float, float]                                # the track band, padded
    observed: list[tuple[float, float]]                      # the analysed time (merged)
    coverage: float                                          # fraction of the analysed time the regions fill
    pad_t: float = 0.0
    pad_f: float = 0.0
    window_fraction: float = WINDOW_FRACTION
    _cover: list = field(default_factory=list, repr=False)   # merged region time spans (unpadded) inside the analysed time
    _index: tuple | None = field(default=None, repr=False)   # boxes sorted by start (owns)
    core_boxes: list = field(default_factory=list, repr=False)   # the regions that define the track's band (not absorbed
                                                                 # edge fragments), padded: what share() counts
    looks: int = 1                                               # windows the recording was searched in (pipeline.windows.pay)

    @property
    def always_on(self) -> bool:
        return self.coverage >= self.window_fraction

    def spans(self) -> list[tuple[float, float]]:
        """The track's own time: its padded regions inside the analysed time, merged (Emission.meta["spans"] in file
        mode: a box-rule verifier that picks segments of its record, the uplinks, searches only these)."""
        return _intersect(_merge([(a, b) for a, b, _, _ in self.boxes]), self.observed)

    @classmethod
    def of(cls, t, observed: list[tuple[float, float]] | None = None, pad_rows: float = PAD_ROWS, pad_bins: float = PAD_BINS,
           window_fraction: float = WINDOW_FRACTION) -> "Support":
        """The support of a core.tracks.Track. `observed`: the analysed time intervals of the capture (None: the frames
        the track's own regions lie in, which over-states the coverage of a track absent from analysed frames)."""
        regs = list(t.regions)
        row_s = float(regs[0].row_s) if regs else 0.0
        bin_hz = float(regs[0].bin_hz) if regs else 0.0
        pt, pf = pad_rows * row_s, pad_bins * bin_hz
        if observed is None:
            fs_ = float(regs[0].frame_s) if regs else 0.0
            observed = [(r.frame * fs_, (r.frame + 1) * fs_) for r in regs] if fs_ > 0 else [(r.t0, r.t0 + r.dur) for r in regs]
        obs = _merge([(float(a), float(b)) for a, b in observed])
        cover = _intersect(_merge([(r.t0, r.t0 + r.dur) for r in regs]), obs)
        tot = sum(b - a for a, b in obs)
        cov = sum(b - a for a, b in cover) / tot if tot > 0 else 0.0
        boxes = [(r.t0 - pt, r.t0 + r.dur + pt, r.f_lo - pf, r.f_hi + pf) for r in regs]
        core = [(r.t0 - pt, r.t0 + r.dur + pt, r.f_lo - pf, r.f_hi + pf) for r in (getattr(t, "core", None) or regs)]
        return cls(boxes, (t.f_lo - pf, t.f_hi + pf), obs, min(1.0, cov), pt, pf, window_fraction, cover, core_boxes=core)

    def _near(self, t0: float, t1: float) -> list:
        """The boxes whose time span meets [t0, t1] (boxes sorted by start once; a bisection instead of a scan)."""
        if self._index is None:
            order = sorted(self.boxes)
            self._index = ([b[0] for b in order], order, max((b[1] - b[0] for b in order), default=0.0))
        starts, order, longest = self._index
        i = bisect.bisect_left(starts, t0 - longest - TIME_EPS)
        j = bisect.bisect_right(starts, t1 + TIME_EPS)
        return [b for b in order[i:j] if b[1] >= t0 - TIME_EPS]

    def area_share(self, events: list[Event]) -> float:
        """As share(), in airtime x bandwidth: the area of the track's analysed core boxes that hold at least one of these
        events over the area of all of them (each box unpadded, as pipeline.boxes.box_area). What MIN_TRACK_SHARE is
        compared with when the ladder settles a track on its own events (wave 3B round 3)."""
        seen = [b for b in (self.core_boxes or self.boxes) if _overlap_len((b[0], b[1]), self.observed) > 0]
        if not seen or not events:
            return 0.0

        def area(b):
            return max(b[1] - b[0] - 2 * self.pad_t, 0.0) * max(b[3] - b[2] - 2 * self.pad_f, 0.0)
        hit = set()
        for e in events:
            for b in self._near(e.t0, max(e.t1, e.t0)):
                if b in seen and (e.t1 > b[0] and e.t0 < b[1] if e.t1 > e.t0 else b[0] <= e.t0 <= b[1]) and freq_overlaps(e.f_lo, e.f_hi, b[2], b[3]):
                    hit.add(b)
        whole = sum(area(b) for b in set(seen))
        return sum(area(b) for b in hit) / whole if whole > 0 else 1.0

    def share(self, events: list[Event]) -> float:
        """Fraction of the track's analysed boxes that hold at least one of these (own) events, in time and in
        frequency: how much of the track a waveform explains. A track is a set of detector boxes grouped by frequency,
        so one channel's track can hold two emitters (an advertiser and a hopper crossing its channel); the ladder
        labels it with the waveform that explains most of its boxes (cascade.apply_ladder). Counted over the track's
        core regions (the edge fragments a continuous host absorbed are not counted)."""
        seen = {b for b in (self.core_boxes or self.boxes) if _overlap_len((b[0], b[1]), self.observed) > 0}
        if not seen or not events:
            return 0.0
        hit = set()
        for e in events:
            for b in self._near(e.t0, max(e.t1, e.t0)):
                if b in seen and (e.t1 > b[0] and e.t0 < b[1] if e.t1 > e.t0 else b[0] <= e.t0 <= b[1]) and freq_overlaps(e.f_lo, e.f_hi, b[2], b[3]):
                    hit.add(b)
        return len(hit) / len(seen)

    def owns(self, e: Event) -> bool:
        """Is this event the track's own evidence? (module docstring)"""
        span = (e.t0, e.t1)
        obs = _overlap_len(span, self.observed) if e.t1 > e.t0 else (1.0 if any(a <= e.t0 <= b for a, b in self.observed) else 0.0)
        if e.window:
            if not freq_overlaps(e.f_lo, e.f_hi, *self.band):
                return False
            if obs <= 0.0:
                return self.always_on
            seen = _intersect([span], self.observed)
            return sum(b - a for a, b in _intersect(seen, self._cover)) >= self.window_fraction * obs - TIME_EPS
        if self.always_on and freq_overlaps(e.f_lo, e.f_hi, *self.band):
            return True
        if obs <= 0.0:
            return False                                     # the detector never looked at it: nobody's own
        tiv = _merge([(a, b) for a, b, lo, hi in self._near(e.t0, e.t1) if freq_overlaps(e.f_lo, e.f_hi, lo, hi)])
        if not tiv:
            return False
        if e.t1 <= e.t0:
            return any(a - TIME_EPS <= e.t0 <= b + TIME_EPS for a, b in tiv)
        seen = _intersect([span], self.observed)
        covered = sum(b - a for a, b in _intersect(seen, tiv))
        return covered >= obs - 1e-7                         # the analysed part of the event lies inside the padded regions


@dataclass
class Attributed:
    """What one waveform's cached result says about one track."""

    v: VerifyResult | None                                   # restricted to the track's own events (or unchanged)
    d: DemodResult | None
    band_level: Level = Level.DETECTED                       # level the evidence outside the support reaches alone
    n_own: int = 0                                           # own / all events (verifier and demodulator together)
    n_all: int = 0
    unchanged: bool = True                                   # own == all: v and d are the cached results


def _form(obj) -> str:
    return getattr(obj, "evidence_form", "") or ""


def split_events(sup: Support, events: list[Event] | None) -> tuple[list[Event], list[Event]]:
    """(own, in band) of a result's events."""
    own, band = [], []
    for e in events or []:
        (own if sup.owns(e) else band).append(e)
    return own, band


def restrict_verify(v: VerifyResult, events: list[Event], scope: str) -> VerifyResult:
    """The verify result of a subset of its events: the waveform's bound_events with the whole search; verified only
    if the whole result verified too (a labelling guard on the whole result is not lifted by a subset)."""
    obj = registry.verifier(v.waveform_id) or Verifier()
    pfa = obj.bound_events(events, v.search) if events else None
    ok = bool(v.verified) and pfa is not None and pfa <= VERIFY_MAX_LOG10_PFA
    n_all = len(v.events or [])
    ev = (f"{scope}: {len(events)} of {n_all} {_kind(v.events)} found"
          + (f", log10 Pfa {pfa:.1f}" if pfa is not None else ", no bound") + f"; whole band: {v.evidence}")
    meas = dict(v.measurements)
    meas["events_own"], meas["events_band"] = len(events), n_all
    return replace(v, verified=ok, log10_pfa=pfa, score=float(len(events)), evidence=ev, events=list(events), measurements=meas,
                   handoff=dict(v.handoff))


def own_channel_payload(d: DemodResult, events: list[Event]) -> tuple | None:
    """(payload, encryption) of the channel that holds most of these events, for a result merged over several channels
    (Demodulator.merge_channels lists each channel's own in fields["channels"]); None for a one-channel result. A
    merged result keeps its first channel's payload, which need not be where a box's or a track's own frames are."""
    chans = [c for c in (d.fields or {}).get("channels") or [] if isinstance(c, dict) and "payload" in c]
    if len(chans) < 2 or not events:
        return None
    votes: dict[int, int] = {}
    for e in events:
        j = min(range(len(chans)), key=lambda i: abs(float(chans[i]["fc_hz"]) - e.fc))
        votes[j] = votes.get(j, 0) + 1
    c = chans[max(votes, key=lambda j: (votes[j], chans[j].get("ok", False)))]
    try:
        return Payload(c["payload"]), c.get("encryption", "")
    except ValueError:
        return None


def restrict_demod(d: DemodResult, events: list[Event], scope: str) -> DemodResult:
    """The demod result of a subset of its passed checks: the waveform's check_events with the whole search. Without an
    own pass the payload / encryption / variant read on the band are not the track's: they are cleared."""
    obj = registry.demodulator(d.waveform_id) or Demodulator()
    bits, ok, weak = obj.check_events(events, d.search) if events else (0.0, False, False)
    ok = bool(d.ok) and bool(ok)
    weak = bool(weak) or bool(d.weak)
    n_all = len(d.events or [])
    ev = f"{scope}: {len(events)} of {n_all} {_kind(d.events, 'checks')} passed, {bits:.0f} integrity bits net of the whole search; whole band: {d.evidence}"
    fields = dict(d.fields)
    fields["checks_own"], fields["checks_band"] = len(events), n_all
    out = replace(d, ok=ok, weak=weak, integrity_bits=float(bits), n_ok=len(events), evidence=ev, events=list(events), fields=fields)
    if not ok:
        out.payload, out.encryption, out.variant, out.depth = Payload.NOT_ATTEMPTED, "", "", ("D1" if events else "")
    else:
        pe = own_channel_payload(d, events)
        if pe is not None:
            out.payload, out.encryption = pe
    return out


def _kind(events: list[Event] | None, default: str = "events") -> str:
    ks = {e.kind for e in events or [] if e.kind}
    return (next(iter(ks)) + "s") if len(ks) == 1 else default


def attribute(sup: Support, v: VerifyResult | None, d: DemodResult | None) -> Attributed:
    """Restrict one waveform's cached (whole-band) results to a track's own events; the in-band rest is reduced to the
    level it reaches alone. A result without events (skipped, or a check that found nothing) is the track's as it is."""
    from .confidence import ladder
    v_ev = list(v.events or []) if v is not None else []
    d_ev = list(d.events or []) if d is not None else []
    v_own, v_band = split_events(sup, v_ev)
    d_own, d_band = split_events(sup, d_ev)
    n_own, n_all = len(v_own) + len(d_own), len(v_ev) + len(d_ev)
    if n_own == n_all:
        return Attributed(v, d, Level.DETECTED, n_own, n_all, True)
    vo = restrict_verify(v, v_own, "own regions") if (v is not None and v.events is not None and len(v_own) != len(v_ev)) else v
    do = restrict_demod(d, d_own, "own regions") if (d is not None and d.events is not None and len(d_own) != len(d_ev)) else d
    vb = restrict_verify(v, v_band, "in band") if (v is not None and v_band) else None
    db = restrict_demod(d, d_band, "in band") if (d is not None and d_band) else None
    band_level = ladder(0.0, vb, db)[0] if (vb is not None or db is not None) else Level.DETECTED
    return Attributed(vo, do, band_level, n_own, n_all, False)
