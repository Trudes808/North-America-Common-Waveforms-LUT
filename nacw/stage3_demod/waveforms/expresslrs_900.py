"""ExpressLRS at 900 MHz, stage 3: the packets' check starts from the bind phrase, which only the two ends have, so this waveform stops at VERIFIED by design. Reported: the air rate and how many packets."""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import expresslrs_900 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class ExpressLrs900(Demodulator):
    """Air rate and packet count of an ExpressLRS link; no check is readable."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none readable: CRC-14 / CRC-16 start from the bind phrase"
    open_fields = ("air_rate_hz", "sf", "packets")
    encryption = "none in the protocol: the packets are only bound to a phrase; they are not read here"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        d.fields = {k: v.measurements[k] for k in self.open_fields if k in v.measurements}
        if v.verified:
            d.variant, d.payload, d.encryption, d.depth = f"ExpressLRS_{v.measurements['air_rate_hz']}Hz", Payload.NOT_ATTEMPTED, self.encryption, "D1"
        d.evidence = "the check needs the bind phrase: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = ExpressLrs900()
