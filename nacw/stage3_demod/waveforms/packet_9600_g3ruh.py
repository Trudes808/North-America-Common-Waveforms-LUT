"""AX.25 packets at 9600 bit/s behind the G3RUH scrambler: the frame check sequence, the kind of each frame and its length.

Stage 2 hands over whole frames; here the check decides, as for aprs_ax25_1200. The check sequence is 16 bits, less log2 of the bit phases it was tried at (at most eight). By itself that
is under the library's 24 bits, so it counts jointly with the sync term of the frame it closes (stage3_demod.base): flag and address field, 30 to 41 bits, net of the bit places searched.
One frame confirms; a frame sent again is one check (2026-12-28). What a constant word gives: the check of an all-zero frame does not hold (the register starts from ones), and a frame of one repeated octet with a check computed for
it never comes here, stage 2 refuses its address field; flags alone verify and never confirm.

Returned: counts of frames, their kind by the control field (UI, I, S, U), their lengths. No call sign, address, position or content. No encryption exists in the amateur service (47 CFR
97.113(a)(4)). Bit errors are not corrected (one on the line is six behind the descrambler).
Sources: AX.25 2.2 sections 3.8 and 4.2 (control field), 3.12.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.events import copies, distinct, span_event
from ...core.types import DemodResult, Payload, StageRow
from ...stage2_verify.waveforms import packet_9600_g3ruh as s2
from ..base import Demodulator, joint_from, joint_term, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MIN_CHECK_BITS = 12.0


def kind(octets, n: int) -> str:
    """UI, I, S or U by the control field behind the addresses; "none" where no address is marked as the last."""
    k = next((i for i in range(1, 11) if 7 * i <= n - 3 and octets[7 * i - 1] & 1), 0)
    if not k:
        return "none"
    c = int(octets[7 * k])
    return "I" if not c & 1 else "S" if c & 3 == 1 else "UI" if c & 0xEF == 0x03 else "U"


class G3ruh(Demodulator):
    """AX.25 frames with a valid check sequence."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "frame check sequence, CRC-16 0x1021 reflected from ones (16 bits less log2 of the phases tried), joint with the flag and the address field, net of the places searched"
    open_fields = ("frames", "check_ok", "kinds", "octets")
    encryption = "none: not permitted in the amateur service (47 CFR 97.113(a)(4)), and the format has no indicator"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        if not events:
            return 0.0, False, False
        events = distinct(sorted(events, key=joint_term))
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
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, fc):
        frames = v.handoff.get("_frames", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        whole = [(f, g, lp) for f, g, lp in frames if g["closed"]]
        good = [(f, g, lp) for f, g, lp in whole if g["ok"]]
        d.n_tried, d.n_ok = sum(g["phases"] if not g["ok"] else g["tries"] for _, g, _ in whole), len(good)
        d.events = [span_event(g["t0"], g["t1"], fc + f, s2.OCCUPIED_HZ, "frame", bits=16.0, log10_p=lp, group=hash(bytes(bytearray(int(v) for v in g["octets"][: g["n"]]))), stats={"check_tries": g["tries"]}) for f, g, lp in good]
        d.search = {"tried": max(d.n_tried - copies(d.events), 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        kinds = Counter(kind(g["octets"], g["n"]) for _, g, _ in good)
        d.fields = {"frames": len(frames), "check_ok": len(good), "kinds": dict(sorted(kinds.items())), "octets": sorted(g["n"] for _, g, _ in good)}
        if not d.ok:
            d.depth = "D1" if frames else ""
            d.evidence = f"{len(frames)} address fields, {len(whole)} whole frames, no valid check sequence" if frames else "no AX.25 frame"
            return d
        d.variant, d.depth, d.payload, d.encryption = "AX.25 9600", "D3", Payload.CLEAR, self.encryption
        d.evidence = (f"{len(good)} of {len(whole)} AX.25 frames pass the CRC-16 (" + ", ".join(f"{k} x{n}" for k, n in d.fields["kinds"].items())
                      + f"; {d.fields['octets'][0]} to {d.fields['octets'][-1]} octets), {d.integrity_bits:.0f} integrity bits")
        return d


DEMODULATOR = G3ruh()
