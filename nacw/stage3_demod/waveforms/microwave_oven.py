"""Microwave oven, stage 3: there is nothing to demodulate. A magnetron carries no message and no check, so this waveform stops at VERIFIED by design; what is reported is what stage 2 measured."""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import microwave_oven as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class MicrowaveOven(Demodulator):
    """Figures of the leakage; no check exists."""

    waveform_id = WAVEFORM_ID
    name = "Microwave oven (magnetron leakage)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: a magnetron carries no message"
    open_fields = ("supply", "on_ms", "mains_hz", "wander_hz", "centre_hz", "on_periods")
    encryption = "n/a"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        if v.verified:
            d.fields = {k: v.measurements[k] for k in self.open_fields}
            d.payload, d.variant, d.depth = Payload.NONE, "", "D1"
        d.evidence = ("switched with the mains; " if v.verified else "") + "no check exists: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = MicrowaveOven()
