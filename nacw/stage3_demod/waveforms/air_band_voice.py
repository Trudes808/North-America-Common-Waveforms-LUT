"""Air-band voice, stage 3: there is nothing to prove. Speech on an AM carrier has no check, so this waveform stops at VERIFIED by design.

What is reported is what stage 2 measured (channel, carrier offset, how long it was keyed, modulation). The audio is demodulated only as far as
those measurements need it; it is neither returned nor kept. `ok` is never True.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import air_band_voice as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class AirBandVoice(Demodulator):
    """Figures of an AM voice transmission; no check exists."""

    waveform_id = WAVEFORM_ID
    name = "Air-band AM voice"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: analogue speech carries no check"
    open_fields = ("channel_mhz", "carrier_offset_hz", "voice_stretches", "keyed_s", "modulation_rms")
    encryption = "none: clear analogue voice (the audio is not kept)"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        m = v.measurements
        d.fields = {"channel_mhz": round(fc / 1e6, 4), "voice_stretches": m.get("stretches", 0)}
        if v.verified:
            d.fields.update({k: m[k] for k in ("carrier_offset_hz", "keyed_s", "modulation_rms")})
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D1"
        d.evidence = ("AM speech, " if v.verified else "") + "no check exists in analogue voice: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = AirBandVoice()
