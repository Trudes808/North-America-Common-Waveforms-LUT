"""SiriusXM terrestrial repeater (multicarrier), stage 3: there is nothing to prove. No public description of the format gives a check, so this waveform stops at VERIFIED by design.

What is reported is what stage 2 measured (channel, system, carrier offset, signal-to-noise ratio). No bit is demodulated: the service is for subscribers. `ok` is never True.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import sirius_xm_terrestrial as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class SiriusXmTerrestrial(Demodulator):
    """Figures of the signal; no public check exists."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: no public description of the format gives a check"
    open_fields = ("channel_mhz", "system", "carrier_offset_hz", "snr_db")
    encryption = "subscription service (US 9,036,720: content is decrypted in the receiver); nothing is demodulated"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        m = v.measurements
        d.fields = {"channel_mhz": round(fc / 1e6, 3), "system": m.get("system", "") if v.verified else ""}
        if v.verified:
            d.fields.update({n: m[k] for n, k in (("carrier_offset_hz", "cfo_hz"), ("snr_db", "snr_db")) if k in m})
            d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, self.encryption, "D1"
        d.evidence = (f"{m['system']} signal, " if v.verified else "") + "no public check exists: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = SiriusXmTerrestrial()
