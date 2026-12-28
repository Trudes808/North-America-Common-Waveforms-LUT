"""Analogue wireless microphone, stage 3: there is nothing to prove. Analogue sound carries no check, and a tone alone does not verify (stage 2, TONE_VERIFIES): this waveform stops at CANDIDATE.

What is reported is what stage 2 measured of the carrier and of the line above the programme. The programme is not demodulated, returned or kept. `ok` is never True.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import wireless_mic_uhf as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
FIELDS = ("carrier_offset_hz", "occupied_hz", "deviation_p99_hz", "tone_hz", "tone_system", "tone_deviation_hz")


class WirelessMic(Demodulator):
    """Figures of the carrier; no check exists."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = s2.VERIFIER.ceiling
    integrity = "none: analogue sound carries no check"
    open_fields = FIELDS
    encryption = "none: analogue (the sound is not demodulated)"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True               # the record holds both, and digital microphones: the label says which this is

    def centres(self, em, cand=None):
        return s2.VERIFIER.centres(em, cand)

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        # (a candidate's figures are reused as a verified one's are: usable_handoff takes verified results only)
        same = ver is not None and bool(ver.events) and (ver.handoff.get("fc_hz"), ver.handoff.get("fs_hz")) == (fc, fs)
        v = ver if same or usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        if v.events:                          # the tone and every condition of stage 2, verified or only reported
            d.fields = {k: v.measurements[k] for k in FIELDS}
            d.variant = "analog_FM"
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D1"
        d.evidence = ("Analogue wireless microphone, " if v.events else "") + "no check exists in analogue sound"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = WirelessMic()
