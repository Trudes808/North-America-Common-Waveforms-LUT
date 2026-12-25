"""Secondary-radar interrogations, stage 3: the parity of Mode S interrogations to everybody.

The 24 parity bits of a Mode S interrogation are overlaid with the address it is meant for (3.1.2.3.3.2). For the Mode S-only all-call (UF 11) and for broadcasts that address is all ones: known, so
the parity is a check of 24 bits, tried at the two lengths P6 can have. For any other interrogation the overlay is an aircraft's address: whatever was received fits some address, so
it proves nothing. It is counted and not decoded further, and no address is worked out. Mode A, Mode C and the all-calls with P4 have no check at all.
Reported: counts by format, how many went to everybody with the right parity.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.dsp import ssr_uplink
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ssr_interrogation_1030 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class SsrInterrogation(Demodulator):
    """Parity of Mode S all-calls and broadcasts."""

    waveform_id = WAVEFORM_ID
    name = "SSR interrogation (Mode A / C / S)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "24-bit parity of Mode S interrogations to the address of all ones (all-call, broadcast), two lengths, joint with the pulse pattern and P6's keying; none for any other format"
    open_fields = ("formats", "mode_s_to_all", "mode_s_addressed")
    encryption = "none in the civil formats"
    sources = s2.VERIFIER.sources + ("junzis/pyModeS uplink.py (as a second source of the uplink parity)",)
    evidence_form = "events"
    joint_form = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        v = ver if h is not None and "_found" in h else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True)
        found = v.handoff["_found"]
        s = [x for x in found if x.kind == "S"]
        good = [x for x in s if ssr_uplink.to_everybody(x.bits)]
        d.events = [span_event(x.t, x.t + x.end_us * 1e-6, fc, s2.OCCUPIED_HZ, "interrogation", log10_p=max(x.log10_p, s2.MODE_S_FLOOR), bits=24.0, stats={"check_tries": 2}) for x in good]
        d.search = {"tried": max(len(s), 1), "windows": v.search.get("n", 1)}
        d.n_tried, d.n_ok = len(s), len(good)
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"formats": dict(Counter(x.kind for x in found)), "mode_s_to_all": len(good), "mode_s_addressed": len(s) - len(good)}
        if v.verified or d.ok:
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D2" if d.ok else "D1"
        d.evidence = f"{len(good)} of {len(s)} Mode S interrogations go to everybody and have the right parity" if s else "no Mode S interrogation: Mode A and C carry no check"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = SsrInterrogation()
