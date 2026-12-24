"""Mode A / C replies, stage 3: a reply carries no check, so this waveform stops at VERIFIED by design.

Reported: how many replies, how many repeat the one before, how many could be altitudes (Gillham code: 5 of 16 random codes could), how many carry the
identification pulse. A reply does not say whether it answers Mode A or Mode C. The codes themselves (an aircraft's identity code or altitude) are not returned.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import ssr_mode_ac_reply_1090 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class ModeACReply(Demodulator):
    """Counts of Mode A / C replies; no check exists."""

    waveform_id = WAVEFORM_ID
    name = "SSR Mode A / C reply"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: a reply is twelve bits without redundancy between two framing pulses"
    open_fields = ("replies", "equal_to_one_before", "longest_run", "altitude_like", "spi")
    encryption = "none: Mode A / C replies are clear"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        d.fields = {k: v.measurements.get(k, 0) for k in self.open_fields}
        if v.verified:
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D1"
        d.evidence = f"{d.fields['replies']} replies; no check exists: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = ModeACReply()
