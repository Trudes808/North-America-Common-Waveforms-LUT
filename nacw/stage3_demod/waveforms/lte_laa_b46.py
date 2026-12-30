"""LTE licensed-assisted carrier, stage 3: nothing to prove. The carrier has no broadcast channel, and the checks of its control channels are masked with a device's number, which is
neither known nor looked for: the waveform stops at VERIFIED by design. What is reported is what stage 2 measured: the cell's identity, the carrier's width, the count of bursts.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level
from ...stage2_verify.waveforms import lte_laa_b46 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class LteLaa(Demodulator):
    """Figures of a licensed-assisted carrier; no check is read."""

    waveform_id = WAVEFORM_ID
    name = "LTE licensed-assisted carrier"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none read: no broadcast channel on a secondary cell, control channels masked with a device's number"
    open_fields = ("pci", "carrier_mhz", "bursts")
    encryption = "as LTE; nothing of the data is read"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    all_channels = True

    def centres(self, em, ver=None):
        done = self.verified_channels(ver)
        return done if done is not None else s2.VERIFIER.centres(em)

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        if h is None:
            h = s2.VERIFIER.verify_iq(iq, fs, fc).handoff
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        if "pci" in h:
            d.fields = {k: h[k] for k in self.open_fields}
            d.depth = "D1"
        d.evidence = "no check is read on a licensed-assisted carrier: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = LteLaa()
