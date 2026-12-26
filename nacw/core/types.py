"""The contracts every stage shares.

One detection travels through the cascade as an `Emission`:

    stage 1 (stage1_lut)     Emission -> [Candidate, ...]      parametric look-up, cheap, every detection
    stage 2 (stage2_verify)  Emission + Candidate -> VerifyResult   waveform-specific signature, top candidates only
    stage 3 (stage3_demod)   Emission + VerifyResult -> DemodResult  demodulate and decode, verified candidates only

and leaves as a `Classification` whose `level` says how far the evidence went. Nothing here touches a GPU:
the IQ lives behind `IQSource`, whose arrays are NumPy or CuPy depending on the backend (see `backend.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Protocol, runtime_checkable


class Level(IntEnum):
    """How far the evidence for a label goes. Each level is reached only through the stage that owns it."""

    DETECTED = 0     # the detector's box, nothing more ("signal")
    CANDIDATE = 1    # stage 1: the measured parameters match a library entry
    VERIFIED = 2     # stage 2: a signature of that waveform was found (sync word, pilot structure, timing)
    CONFIRMED = 3    # stage 3: demodulated and an integrity check passed; the identification is certain


class Payload(str, Enum):
    """What stage 3 learned about the payload. `ENCRYPTED` is reserved for the protocol's own clear-text
    indicator; a payload that merely fails to parse is `ENCRYPTED_INFERRED` or `UNKNOWN`, never `ENCRYPTED`."""

    NOT_ATTEMPTED = "not_attempted"
    CLEAR = "clear"                              # decoded and readable
    ENCRYPTED = "encrypted"                      # the protocol says so in the clear (algorithm id, protected bit)
    ENCRYPTED_INFERRED = "encrypted_inferred"    # framing decodes, payload has no structure and no indicator exists
    SCRAMBLED = "scrambled"                      # conditional access (subscription broadcast)
    PROPRIETARY = "proprietary"                  # framing is open, the payload format is unpublished
    NONE = "none"                                # the waveform carries no payload (radar, beacons, tones)
    UNKNOWN = "unknown"


@runtime_checkable
class IQSource(Protocol):
    """Where an emission's samples come from: a wideband recording (any band can be cut out of it) or one
    detector snippet (only its own band is available). Stages never read files or device pointers themselves."""

    rate: float      # sample rate of the underlying IQ (Hz)
    fc: float        # RF centre of the underlying IQ (Hz)
    duration: float  # seconds available

    def extract(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        """Band-pass around the absolute frequency `f_center`, mix to 0 Hz and decimate to about
        `oversample * bw`. Returns `(iq complex64, fs, t_start_s)`; the array is on the active backend.
        Raises `OutOfSpan` when the source does not cover the requested band."""
        ...


class OutOfSpan(Exception):
    """The requested band is not inside the IQ source (a snippet cut narrower than the waveform needs)."""


@dataclass
class Emission:
    """One detected emission: a frequency box, a time window and the source to cut IQ from."""

    source: IQSource
    f_lo: float                      # detector box, absolute RF (Hz)
    f_hi: float
    t0: float = 0.0                  # window inside the source (s)
    t1: float | None = None
    snr_db: float | None = None
    track_id: int | None = None
    meta: dict = field(default_factory=dict)       # provenance: frame, channel, capture name, detector label
    cache: dict = field(default_factory=dict)      # intermediates shared between stages (discriminator output, PSD)

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def bw(self) -> float:
        return self.f_hi - self.f_lo

    def extract(self, f_center: float | None = None, bw: float | None = None, oversample: float = 2.5,
                t0: float | None = None, t1: float | None = None):
        """Cut a band for this emission; by default its own box and time window."""
        return self.source.extract(self.fc if f_center is None else f_center, self.bw if bw is None else bw,
                                   oversample, self.t0 if t0 is None else t0, self.t1 if t1 is None else t1)

    def cut_key(self, f_center: float, bw: float, oversample: float = 2.5) -> tuple:
        """The key of a cut in `cache` (extract_cached): the band, the emission's window and the stage engine."""
        from .stage_engine import array_kind
        return ("extract", float(f_center), float(bw), float(oversample), self.t0, self.t1, array_kind())

    def extract_cached(self, f_center: float, bw: float, oversample: float = 2.5, min_s: float = 0.0):
        """`extract` over the emission's own time window, remembered in `cache`: a verifier and the demodulator of
        the same waveform cut the same band once (stage 2 hands its band to stage 3 without a second extraction).

        `min_s`: the seconds of signal the asking stage needs (its `min_duration_s`). An emission over the whole
        recording (t1 None) whose source analyses only part of it (a CaptureIQ past max_samples: 0.137 s of a 491.52 MSps
        second) gets this band cut from the whole recording instead (`source.whole()`) when the analysed part is
        shorter than `min_s`; the longer cut replaces the short one under the same key, so the demodulator decodes the
        band the verifier saw. A window given explicitly (t1 set: a live detection, a snippet) is never extended.

        Phase 8P: inside a stage-2/3 call on the device engine (core.stage_engine) the source serves device arrays;
        the key carries the engine (stage_engine.array_kind), so a host cut is never handed to the device engine or
        the reverse."""
        key = self.cut_key(f_center, bw, oversample)
        if key not in self.cache:
            self.cache[key] = self.extract(f_center, bw, oversample)
        y, fs, _ = self.cache[key]
        if min_s > 0 and self.t1 is None and len(y) < min_s * fs and callable(getattr(self.source, "whole", None)):
            src = self.source.whole()
            if src is not self.source:
                self.cache[key] = src.extract(f_center, bw, oversample, self.t0, None)
        return self.cache[key]


@dataclass
class Evidence:
    """One tested fact. `verified`: measured and matching. `membership` < 1 without `verified`: measured and
    contradicting. Unmeasured facts are simply absent."""

    name: str
    weight: float = 1.0
    membership: float = 1.0
    verified: bool = False
    text: str = ""


@dataclass
class Candidate:
    """Stage 1 output: a library entry that the measured parameters are consistent with."""

    entry_id: str                                   # library entry (a waveform in a band context)
    label: str
    score: float                                    # 0..1 after band, bandwidth, timing and descriptor tests
    waveforms: list[str] = field(default_factory=list)     # stage 2 / 3 modules worth trying, most likely first
    variant: str = ""
    verified: list[Evidence] = field(default_factory=list)
    contradictions: list[Evidence] = field(default_factory=list)
    hints: dict = field(default_factory=dict)       # measured values later stages can start from (rate, centre)


@dataclass
class Event:
    """One thing a stage found, placed in the source: a packet whose sync word matched, a frame whose CRC passed, a
    field sync, or (`window`) a statement about the whole analysed window (a pilot line, a 5 ms PSS fold).

    The file pipeline attributes events to tracks (nacw.pipeline.attribution): an event whose time and frequency lie
    inside a track's detector regions is that track's own evidence; the others are evidence found in its band. What
    an event contributes is the term its stage's bound is made of: `log10_p`, a verifier's false-alarm term for this
    event alone (the p_i of its union / Poisson bound, per window searched), and `bits`, the check bits of the
    integrity check that passed on it (a CRC-24 is 24, an RS block its decode bits). `stats` holds other per-event
    numbers a waveform's own bound reads (ATSC: PN511 signs agreeing / compared in one field sync); `group` is the
    in-process key some bounds group by (a LAP, an access address, a PCI) and is never written out; `identity` is the
    network or station identity the event carried (PCI, RDS PI, NAC; never a device address, name or payload)."""

    t0: float                                      # s from the start of the source
    t1: float
    f_lo: float                                    # absolute RF (Hz): where the event's energy is
    f_hi: float
    kind: str = ""                                 # "packet", "PPDU", "MPDU", "field sync", "window", ...
    log10_p: float | None = None                   # stage 2: this event's own false-alarm term (log10)
    bits: float = 0.0                              # stage 3: check bits of the check that passed on it
    window: bool = False                           # a statement about the whole analysed window, not one burst
    group: Any = None                              # in-process grouping key of the bound (LAP, AA, PCI)
    identity: dict = field(default_factory=dict)   # network / station identity carried (never device addresses)
    stats: dict = field(default_factory=dict)      # waveform-specific per-event numbers the bound reads
    emission: tuple | None = None                  # (t0, t1, f_lo, f_hi) of the emission this is part of where that is not the span above, each None when it cannot be
                                                   # said (phase 21T; core.extent). Never part of an attribution or a bound

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    def shifted(self, dt: float) -> "Event":
        """The same event with its times moved by dt (a cut's start time in the source)."""
        from dataclasses import replace
        x = self.emission
        if x is not None:
            x = (None if x[0] is None else x[0] + dt, None if x[1] is None else x[1] + dt, *x[2:])
        return replace(self, t0=self.t0 + dt, t1=self.t1 + dt, emission=x)


@dataclass
class VerifyResult:
    """Stage 2 output. `log10_pfa` is the probability that noise or another waveform produces this result,
    as far as the verifier can bound it; it sets the confidence of a VERIFIED label. `events` lists what the search
    found, placed in the source (None: the verifier lists none), and `search` the size of the search that found them
    (windows, hypotheses, group sizes: whatever the waveform's bound needs besides the events), so the bound of any
    subset of the events can be computed with the penalty of the whole search (Verifier.bound_events)."""

    waveform_id: str
    attempted: bool = False
    verified: bool = False
    score: float = 0.0
    log10_pfa: float | None = None
    measurements: dict = field(default_factory=dict)       # carrier offset, symbol rate, sync positions, timing
    handoff: dict = field(default_factory=dict)            # what stage 3 should reuse (offsets, phase, centre)
    evidence: str = ""
    seconds: float = 0.0
    events: list[Event] | None = None                      # what was found, placed in the source
    search: dict = field(default_factory=dict)             # the size of the search, for the bound of a subset
    places: list = field(default_factory=list)             # Events the search decoded and does not count: never part of a bound, a label or a count; only
                                                           # places where pipeline.images asks what lies there (phase 18I)


@dataclass
class DemodResult:
    """Stage 3 output. `ok` means an integrity check passed that noise cannot pass by chance;
    `integrity_bits` is the total strength of the checks that passed (a CRC-24 is 24, two frames with a
    CRC-16 are 32), net of the number of alignments tried."""

    waveform_id: str
    attempted: bool = False
    ok: bool = False
    weak: bool = False                                     # a sync-only result: stays VERIFIED, not CONFIRMED
    integrity_bits: float = 0.0
    n_ok: int = 0
    n_tried: int = 0
    fields: dict = field(default_factory=dict)             # everything decoded in the clear
    payload: Payload = Payload.NOT_ATTEMPTED
    encryption: str = ""                                   # the indicator that was read, or why it was inferred
    variant: str = ""
    evidence: str = ""
    seconds: float = 0.0
    depth: str = ""                                        # D1 physical, D2 link (checks pass), D3 content, D4 payload state
    events: list[Event] | None = None                      # the checks that passed, placed in the source (bits each)
    search: dict = field(default_factory=dict)             # the size of the search ("tried"), for the bits of a subset


@dataclass
class StageRow:
    """One (emission, carrier) a stage is asked about: one row of a batch (phase 8P; Verifier.verify_rows,
    Demodulator.demod_rows). The row's samples are row r of the batch's X, its first `n_valid` samples (the rest is zero
    padding); `t_start` is the cut's start time in the source (the third value of Emission.extract_cached), which the
    caller's place() applies to the row's result."""

    em: Emission                      # box, window, meta (spans, track); its cache holds the row's cut, as for verify()
    fc: float                         # carrier centre of this row (one of Verifier.centres(em) / Demodulator.centres(em, ver))
    t_start: float = 0.0
    n_valid: int = 0
    cand: Candidate | None = None
    ver: VerifyResult | None = None   # stage 3 only: the row's own verify result (its handoff, usable_handoff)


@dataclass
class Classification:
    """What the cascade concluded about one emission."""

    label: str = "signal"
    level: Level = Level.DETECTED
    confidence: float = 0.0
    entry_id: str = ""
    waveform_id: str = ""
    variant: str = ""
    payload: Payload = Payload.NOT_ATTEMPTED
    candidates: list[Candidate] = field(default_factory=list)
    verify: list[VerifyResult] = field(default_factory=list)
    demod: list[DemodResult] = field(default_factory=list)
    evidence: str = ""
    integrity_bits: float = 0.0                            # of the demodulator result behind the level
    encryption: str = ""                                   # the protocol's indicator as read, or why not
    verified_by: str = ""                                  # "<waveform id>: <the verifier's evidence>"
    attempts: list = field(default_factory=list)           # [(waveform id, level reached)] in the order tried
    # a stage-1 tie (phase 2C): the records stage 1 could not separate, in confidence order (entry_id, label, score =
    # stage-1 confidence, waveforms; hints["stage2"] = what the later stages found for it). While the tie is open the
    # label names them all, "A|B" (written "~A|B"), and entry_id is the first one's. Kept when a later stage settles it.
    alternatives: list[Candidate] = field(default_factory=list)
    resolved_by: str | None = None                         # "stage2:<waveform id>" / "stage3:<waveform id>" that broke the tie
    # file mode (phase 5F): evidence found in the track's band outside its own regions never labels it; the waveforms
    # it verified or confirmed are listed here, [(waveform id, Level)], best level first
    in_band: list = field(default_factory=list)
    # the chosen record's coexisting waveforms (`coexist:`) tried on the track's own evidence after it settled,
    # [(waveform id, Level, identity dict)]: reported, never changing the label
    coexist: list = field(default_factory=list)

    def as_annotation(self) -> dict[str, Any]:
        """SigMF annotation fields. An estimate keeps the `~` prefix; only a CONFIRMED label is written bare. A stage-1
        tie adds nacw:alternatives (one {entry, label, confidence, waveforms, stage2} per record) and, once a later
        stage settled it, nacw:resolved_by. File mode adds nacw:in_band (waveforms verified or confirmed in the band,
        not on the track) and nacw:coexist (the record's coexisting waveforms tried on the track)."""
        bare = self.level == Level.CONFIRMED
        out = {"core:label": self.label if (bare or self.label == "signal") else "~" + self.label,
               "nacw:level": self.level.name.lower(), "nacw:confidence": round(self.confidence, 4)}
        if self.alternatives:
            out["nacw:alternatives"] = [{"entry": c.entry_id, "label": c.label, "confidence": round(c.score, 4), "waveforms": list(c.waveforms),
                                         **({"stage2": c.hints["stage2"]} if c.hints.get("stage2") else {})} for c in self.alternatives]
        if self.resolved_by:
            out["nacw:resolved_by"] = self.resolved_by
        if self.entry_id:
            out["nacw:entry"] = self.entry_id
        if self.waveform_id:
            out["nacw:waveform"] = self.waveform_id
        if self.payload != Payload.NOT_ATTEMPTED:
            out["nacw:payload"] = self.payload.value
        if self.level >= Level.VERIFIED and self.verified_by:
            out["nacw:verified_by"] = self.verified_by[:300]
        if self.level == Level.CONFIRMED:
            out["nacw:integrity_bits"] = round(self.integrity_bits, 1)
        if self.encryption:
            out["nacw:encryption"] = self.encryption[:200]
        if self.evidence:
            out["nacw:evidence"] = self.evidence
        if self.in_band:
            out["nacw:in_band"] = [{"waveform": w, "level": Level(lv).name.lower()} for w, lv in self.in_band]
        if self.coexist:
            out["nacw:coexist"] = [{"waveform": w, "level": Level(lv).name.lower(), **({"identity": dict(idn)} if idn else {})}
                                   for w, lv, idn in self.coexist]
        return out
