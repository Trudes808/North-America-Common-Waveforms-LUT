"""ACARS on VHF, stage 3: the block check (CRC-16 over mode ... ETX / ETB and the two characters behind it), once at the place the verifier found.

Integrity (the joint form of nacw/stage3_demod/base.py): 16 bits of the check, tried at one length (the first ETX or ETB), with the block's sync and parity term less one bit: the
generator is divisible by x + 1, so a check that passes already implies the parity of the whole block. One block of 13 characters is worth 16 + 23 + 12 - log2 of the places,
about 35 bits in a second. Nothing is corrected.
Reported: blocks by kind (downlink, uplink, ground station squitter, general response). Never the registration, the flight, the label or any text.
Encryption: the link has none; the protocol has no field that would say that a text is coded, so none is claimed.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.dsp import acars
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import acars_vhf as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class AcarsVhf(Demodulator):
    """The block check of ACARS blocks."""

    waveform_id = WAVEFORM_ID
    name = "ACARS (VHF, AM-MSK)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "block check CRC-16 (x^16+x^12+x^5+1, reflected, from 0) at the sync's place, joint with the sync and the parity of the characters"
    open_fields = ("channel_mhz", "blocks_ok", "kinds")
    encryption = "no indicator in the protocol; the link itself is clear"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        v = ver if h is not None and "_blocks" in h else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True)
        kinds, events, tried = Counter(), [], 0
        for f, b, lp in v.handoff.get("_blocks", []):
            if not b.whole:
                continue
            tried += 1
            if acars.crc(bytes(b.chars) + b.check):
                continue
            k = acars.kind(b.chars)
            kinds[k] += 1
            events.append(span_event(b.t0, b.t1, fc + f, s2.BAND_HZ, "block", log10_p=lp + s2.LOG10_2, bits=16.0, stats={"check_tries": 1, "kind": k}))
        d.events, d.search = events, {"tried": max(tried, 1), "windows": v.search.get("n", 1.0)}
        d.n_tried, d.n_ok = tried, len(events)
        d.integrity_bits, d.ok, d.weak = self.check_events(events, d.search)
        d.fields = {"channel_mhz": round(fc / 1e6, 4), "blocks_ok": len(events), "kinds": dict(kinds)}
        if d.ok:
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D3"
        d.evidence = f"{len(events)} of {tried} blocks pass the check" + (" (" + ", ".join(f"{n} {k}" for k, n in kinds.items()) + ")" if kinds else "")
        d.seconds = time.time() - t0
        return d


DEMODULATOR = AcarsVhf()
