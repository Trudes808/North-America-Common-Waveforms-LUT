"""ExpressLRS at 900 MHz, stage 3: the packets' check starts from the bind phrase, which only the two ends have, and stage 2 cannot say whose LoRa packets they are, so this waveform stops at CANDIDATE by design. Reported: the air rate and how many packets."""
from __future__ import annotations

import time

from ...core.types import DemodResult, Level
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
    ceiling = Level.CANDIDATE
    integrity = "none readable: CRC-14 / CRC-16 start from the bind phrase"
    open_fields = ("air_rate_hz", "sf", "packets")
    encryption = "none in the protocol: the packets are only bound to a phrase; they are not read here"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        same = ver is not None and bool(ver.events) and (ver.handoff.get("fc_hz"), ver.handoff.get("fs_hz")) == (fc, fs)      # (a candidate's figures are reused as a verified one's are)
        v = ver if same or usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        d.fields = {k: v.measurements[k] for k in self.open_fields if k in v.measurements}
        d.evidence = "the check needs the bind phrase: a best guess is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = ExpressLrs900()
