"""AX.25 packets at 1200 baud: the frame check sequence, and what kind of frame each is.

The frames come from stage 2 whole (octets behind a flag, bit stuffing removed); here the check decides. Integrity: the check sequence is 16 bits; it was looked at on the phase whose
tones are clearest, and on the others only if that failed (m tries: 16 - log2 m). It counts jointly with the sync term of the frame it closes (stage3_demod.base): the flag and the
address field, 31 to 42 bits, net of the bit places searched. The floor of the joint form guards against a transmitter whose sync is genuine and whose content is not; here the
address field is content, so MIN_CHECK_BITS lies at the check net of all ten phases. One frame in 1 s is worth 30 to 45 bits and confirms.

Read, as counts: frames, their control field (UI or not), hops asked and used, and for UI frames without a layer 3 (PID F0) the class of an APRS report by its first character. Call
signs, positions, texts and any other content are not returned. No encryption exists in the amateur service (47 CFR 97.113(a)(4)). Bit errors are not corrected; FX.25 is not read.
Sources: AX.25 2.2 sections 3.3 to 3.8; APRS Protocol Reference 1.0.1 chapter 5 (data type identifiers).
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import aprs_ax25_1200 as s2
from ..base import Demodulator, joint_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MIN_CHECK_BITS = 12.0
CLASSES = {**dict.fromkeys(b"!=/@", "position"), **dict.fromkeys(b"`'\x1c\x1d", "Mic-E position"), ord(">"): "status", ord(":"): "message", ord("T"): "telemetry", ord("_"): "weather",
           ord(";"): "object", ord(")"): "item", ord("$"): "raw GPS", ord("<"): "capabilities", ord("?"): "query", ord("}"): "third party", ord("{"): "user defined"}


def describe(octets, n: int) -> dict:
    """The form of one frame of n octets (check included); nothing of its content."""
    k = 1
    while 7 * k <= n - 3 and not octets[7 * k - 1] & 1 and k < 10:
        k += 1
    p = 7 * k
    ctl = int(octets[p]) if p < n - 2 else -1
    out = {"addresses": k, "used": sum(int(octets[7 * i + 6]) >> 7 for i in range(2, k)), "ui": ctl & 0xEF == 0x03, "content": None}
    if out["ui"] and p + 1 < n - 2 and octets[p + 1] == 0xF0:
        out["content"] = CLASSES.get(int(octets[p + 2]), "other") if p + 2 < n - 2 else "empty"
    return out


class Aprs(Demodulator):
    """AX.25 frames with a valid check sequence."""

    waveform_id = WAVEFORM_ID
    name = "APRS / AX.25 packet, 1200 baud AFSK"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "frame check sequence, CRC-16 0x1021 reflected from ones (16 bits less log2 of the phases tried), joint with the flag and the address field, net of the places searched"
    open_fields = ("frames", "check_ok", "ui_frames", "contents", "hops_asked", "hops_used")
    encryption = "none: not permitted in the amateur service (47 CFR 97.113(a)(4)), and the format has no indicator"
    sources = s2.VERIFIER.sources + ("APRS Protocol Reference 1.0.1",)
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        if not events:
            return 0.0, False, False
        return joint_from(events, search.get("windows", len(events)), search.get("tried", len(events)), MIN_CHECK_BITS), True, False

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_frames" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        out = [self._result(v, row.fc) for v, row in zip(vs, rows)]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, fc):
        frames = v.handoff.get("_frames", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        whole = [(f, g, lp) for f, g, lp in frames if g["closed"]]
        good = [(f, g, lp) for f, g, lp in whole if g["ok"]]
        d.n_tried, d.n_ok = sum(g["phases"] if not g["ok"] else g["tries"] for _, g, _ in whole), len(good)
        info = [describe(g["octets"], g["n"]) for _, g, _ in good]
        d.events = [span_event(g["t0"], g["t1"], fc + f, s2.OCCUPIED_HZ, "frame", bits=16.0, log10_p=lp, stats={"check_tries": g["tries"]}) for f, g, lp in good]
        d.search = {"tried": max(d.n_tried, 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"frames": len(frames), "check_ok": len(good), "ui_frames": sum(i["ui"] for i in info), "contents": dict(Counter(i["content"] for i in info if i["content"])),
                    "hops_asked": sum(max(i["addresses"] - 2, 0) for i in info), "hops_used": sum(i["used"] for i in info)}
        if not d.ok:
            d.depth = "D1" if frames else ""
            d.evidence = f"{len(frames)} address fields, {len(whole)} whole frames, no valid check sequence" if frames else "no AX.25 frame"
            return d
        aprs = sum(d.fields["contents"].values())
        d.variant, d.depth = ("APRS" if aprs else "AX.25"), "D3"
        d.payload, d.encryption = Payload.CLEAR, self.encryption
        d.evidence = (f"{len(good)} of {len(whole)} AX.25 frames pass the CRC-16 ({d.fields['ui_frames']} UI frames; " + (", ".join(f"{k} x{n}" for k, n in d.fields["contents"].items()) or "no APRS report")
                      + f"), {d.integrity_bits:.0f} integrity bits")
        return d


DEMODULATOR = Aprs()
