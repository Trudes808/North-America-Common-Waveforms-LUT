"""VDL Mode 2, stage 3: descrambled data, Reed-Solomon RS(255,249) blocks, AVLC frames with their frame check.

Integrity (the joint form): per burst the blocks' check bits net of the octets corrected (nacw/core/fec/rs.decode_bits: 48 for a whole block without errors, 16 for the two
check octets of a short one), and 16 for every AVLC frame whose check sequence is right; tried with two receive filters (the sources do not say which part of the
raised cosine is the transmitter's), at the place and length the verifier read, with its term. A burst counts only
when a frame's check passes, so an all-zero word proves nothing.
Reported: how many frames went from whom to whom (aircraft, ground, all) and of which type. Never an address, never what a frame holds.
Encryption: VDL2 and AVLC have none and no field that would say so of what they carry.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import d8psk
from ...core.events import span_event
from ...core.fec import vdl2
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import vdl2_136975 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
GOOD_FCS = 0xF0B8


class Vdl2(Demodulator):
    """Reed-Solomon blocks and AVLC frame checks of VDL2 bursts."""

    waveform_id = WAVEFORM_ID
    name = "VDL Mode 2"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "RS(255,249) over GF(256) net of corrections, and CRC-16 of the AVLC frames, at the verifier's place and length, joint with its unique word"
    open_fields = ("channel_mhz", "bursts_ok", "frames_ok", "directions", "frame_types", "octets_corrected")
    encryption = "none in the link; no indicator for what it carries"
    sources = s2.VERIFIER.sources + ("szpajder/dumpvdl2 rs.c, bitstream.c, avlc.c",)
    evidence_form = "events"
    joint_form = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        v = ver if h is not None and "_hits" in h else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True)
        ways, types, events, tried, fixed, n_frames = Counter(), Counter(), [], 0, 0, 0
        root = None
        for x in v.handoff.get("_hits", []):
            good, tries = [], 0
            for y in (x["y"], None):                          # the verifier's flat filter; then, if that does not decode, the root filter a transmitter may expect
                if y is None:
                    root = root if root is not None else d8psk.symbols_front(iq[None, :], fs, s2.RATE, 0.5 * s2.RATE, 0.3 * s2.RATE, root=0.6)[0]
                s = d8psk.samples(root if y is None else y, [0 if y is None else x["row"]], np.array([x["at"] + int(round(15 * x["sps"]))]), x["symbols"] + 1, x["sps"])
                if not s[0, -1]:                              # the cut ends before the burst does
                    break
                tries += 1
                bits = s2.change_bits(s, np.array([s2.settle_turn(s[0], x["turn"])]))[0]
                bits = (bits ^ vdl2.scrambler(len(bits)))[vdl2.HEADER_BITS:]
                data, worth, k = vdl2.decode_burst(bits, x["length"])
                good = [f for f in vdl2.frames(data) if len(f) >= 11 and vdl2.fcs16(f) == GOOD_FCS] if data is not None else []
                if good:
                    break
            tried += tries
            if not good:
                continue
            for f in good:
                a, b = vdl2.frame_kind(f)
                ways[a] += 1
                types[b] += 1
            fixed += k
            n_frames += len(good)
            t = x["at"] / x["fy"]
            events.append(span_event(t, t + (16 + x["symbols"]) / s2.RATE, fc + x["turn"] * s2.RATE / (2 * np.pi), s2.CHANNEL_HZ, "burst", log10_p=x["log10_p"],
                                     bits=worth + 16.0 * len(good), stats={"check_tries": 2, "frames": len(good)}))
        d.events, d.search = events, {"tried": max(tried, 1), "windows": v.search.get("n", 1.0)}
        d.n_tried, d.n_ok = tried, len(events)
        d.integrity_bits, d.ok, d.weak = self.check_events(events, d.search)
        d.fields = {"channel_mhz": round(fc / 1e6, 4), "bursts_ok": len(events), "frames_ok": n_frames, "directions": dict(ways), "frame_types": dict(types), "octets_corrected": fixed}
        if d.ok:
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D3"
        d.evidence = f"{len(events)} of {tried} bursts decode, {n_frames} AVLC frames with the right check" + (" (" + ", ".join(f"{n} {k}" for k, n in ways.items()) + ")" if ways else "")
        d.seconds = time.time() - t0
        return d


DEMODULATOR = Vdl2()
