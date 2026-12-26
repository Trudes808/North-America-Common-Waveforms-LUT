"""OcuSync control uplink, stage 3: no public description of its coding or of a check, so this waveform stops at VERIFIED by design.

Reported: the generation, by the root of the reference symbols, and the hops counted. No symbol is demodulated.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import dji_ocusync_uplink as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class OcuSyncUplink(Demodulator):
    """Generation and figures of an OcuSync uplink; no check is public."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none that is public"
    open_fields = ("generation", "hops", "hops_with_second_reference", "hop_ms_median")
    encryption = "not known from the signal: the coding is not public; the maker says AES-256"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.VERIFIER.centres(em)

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        d.fields = {k: v.measurements[k] for k in self.open_fields if k in v.measurements}
        if v.verified:
            d.variant, d.payload, d.depth = f"DJI_OcuSync_{v.handoff['generation']}_uplink", Payload.PROPRIETARY, "D1"
            d.encryption = self.encryption
        d.evidence = "the coding of the uplink is not public: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = OcuSyncUplink()
