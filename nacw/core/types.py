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

    def extract_cached(self, f_center: float, bw: float, oversample: float = 2.5):
        """`extract` over the emission's own time window, remembered in `cache`: a verifier and the demodulator of
        the same waveform cut the same band once (stage 2 hands its band to stage 3 without a second extraction)."""
        key = ("extract", float(f_center), float(bw), float(oversample), self.t0, self.t1)
        if key not in self.cache:
            self.cache[key] = self.extract(f_center, bw, oversample)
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
class VerifyResult:
    """Stage 2 output. `log10_pfa` is the probability that noise or another waveform produces this result,
    as far as the verifier can bound it; it sets the confidence of a VERIFIED label."""

    waveform_id: str
    attempted: bool = False
    verified: bool = False
    score: float = 0.0
    log10_pfa: float | None = None
    measurements: dict = field(default_factory=dict)       # carrier offset, symbol rate, sync positions, timing
    handoff: dict = field(default_factory=dict)            # what stage 3 should reuse (offsets, phase, centre)
    evidence: str = ""
    seconds: float = 0.0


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

    def as_annotation(self) -> dict[str, Any]:
        """SigMF annotation fields. An estimate keeps the `~` prefix; only a CONFIRMED label is written bare. A stage-1
        tie adds nacw:alternatives (one {entry, label, confidence, waveforms, stage2} per record) and, once a later
        stage settled it, nacw:resolved_by."""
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
        return out
