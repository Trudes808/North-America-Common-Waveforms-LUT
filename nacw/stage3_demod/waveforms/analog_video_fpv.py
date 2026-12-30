"""Analogue FM video, stage 3: a picture carries no check, so this waveform stops at VERIFIED by design. Reported: the television system and the figures of the pulses. **No picture and no sound is formed or
kept.**"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import analog_video_fpv as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class AnalogVideo(Demodulator):
    """Figures of an analogue video carrier; no check exists."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: analogue video carries no check"
    open_fields = ("system", "lines", "field_pulses", "swing_mhz")
    encryption = "none: clear analogue video (no picture is formed)"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        d.fields = {k: v.measurements[k] for k in self.open_fields if k in v.measurements}
        if v.verified:
            d.variant, d.payload, d.encryption, d.depth = v.handoff["system"], Payload.CLEAR, self.encryption, "D1"
        d.evidence = "analogue video has no check: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = AnalogVideo()
