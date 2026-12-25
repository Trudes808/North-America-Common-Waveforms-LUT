"""DME, stage 3: pulse pairs carry no check, so this waveform stops at VERIFIED by design.

Reported: who sends (a ground beacon, or aircraft interrogating one), channel, pair spacing and rate, and, when the look is long enough (a beacon identifies itself about
every 30 s), the letters the beacon keys in Morse: while a dot or a dash lasts its pairs come 1350 times a second exactly. The letters name a ground facility; they are not
a check (nothing says that they were read right) and do not raise the level.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.dsp import pulse_pairs as pp
from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import dme as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
VARIANT = {"air X": "interrogator", "air Y": "interrogator", "ground X": "beacon", "ground Y": "beacon"}
IDENT_MIN_S = 1.5


class Dme(Demodulator):
    """Figures of a DME channel; no check exists."""

    waveform_id = WAVEFORM_ID
    name = "DME pulse pairs"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: pulse pairs carry no check"
    open_fields = ("channel_mhz", "sender", "pairs", "pairs_per_s", "measured_spacing_us", "pulse_width_us", "beacon_ident")
    encryption = "none: the waveform carries no message"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def centres(self, em, ver=None):
        return [f for f in super().centres(em, ver) if s2.FIRST_HZ - 1 <= f <= s2.LAST_HZ + 1]

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        m = v.measurements
        d.fields = {k: m[k] for k in self.open_fields if k in m}
        if v.verified:
            d.variant, d.payload, d.encryption, d.depth = VARIANT[v.handoff["sender"]], Payload.NONE, self.encryption, "D1"
            if d.variant == "beacon" and v.handoff["seconds"] >= IDENT_MIN_S:
                name = pp.beacon_ident(np.asarray(v.handoff["pair_times_s"]), v.handoff["seconds"])
                if name:
                    d.fields["beacon_ident"], d.depth = name, "D3"
        d.evidence = f"{m.get('pairs', 0)} pulse pairs" + (f", beacon identifies itself as {d.fields['beacon_ident']}" if "beacon_ident" in d.fields else "") + "; no check exists: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = Dme()
