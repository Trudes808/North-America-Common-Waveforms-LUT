"""System Fusion frames: the frame information channel (FICH) to its CRC-16, and what it says of the transmission.

The frames come from stage 2 with their symbols; the FICH of every frame of a call goes through one Viterbi decoder, four Golay words and the check (nacw/core/fec/ysf.py). Integrity: 16
bits a frame (the code's own redundancy is not counted), tried once, joint with the frame's sync term net of the places searched: one frame is worth 35 bits and confirms.
Read: frame type, call mode, data type (V/D modes, data, voice full rate), deviation, routing. The squelch code is a group number and is not returned; the data channel, which holds call
signs and positions, and the voice are not decoded.
Sources: Yaesu, Amateur Radio Digital Standards 1.0, 4; MMDVMHost YSFFICH.cpp. The standard provides no concealment (3.1).
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.events import span_event
from ...core.fec import ysf as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ysf_c4fm as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class YsfC4fm(Demodulator):
    """System Fusion FICHs with a valid CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "Yaesu System Fusion (C4FM)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "CRC-16 of the FICH behind the K = 5 rate-1/2 code and four Golay (24,12) words, tried once a frame, joint with the 40-bit frame sync net of the places searched"
    open_fields = ("frames", "check_ok", "deviation", "frame_types", "call_modes", "data_types", "routes")
    encryption = "none: the standard provides no concealment, and the amateur service permits none (47 CFR 97.113(a)(4))"
    sources = s2.VERIFIER.sources + ("MMDVMHost YSFFICH.cpp, YSFConvolution.cpp",)
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_frames" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        dec: dict = {}                      # the frames of a whole stage-2 call in one pass
        for v in vs:
            s = v.handoff["_soft"]
            if s is not None and id(s) not in dec:
                dec[id(s)] = fec.decode(s[:, 20: 20 + fec.DIBITS])
        out = [self._result(v, dec.get(id(v.handoff["_soft"]))) for v in vs]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, dec):
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[])
        frames, info = v.handoff["_frames"], []
        for h, e in frames:
            d.n_tried += 1
            if not dec[1][h["k"]]:
                continue
            d.n_ok += 1
            info.append(fec.parse(dec[0][h["k"]]))
            if not h["copy"]:
                d.events.append(span_event(e.t0, e.t1, e.fc, s2.OCCUPIED_HZ, "FICH", bits=16.0, log10_p=e.log10_p, stats={"check_tries": 1}))
        d.search = {"tried": max(d.n_tried, 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        count = lambda k: dict(Counter(i[k] for i in info))  # noqa: E731
        d.fields = {"frames": len(frames), "check_ok": d.n_ok, "deviation": v.measurements.get("deviation"), "frame_types": count("frame"), "call_modes": count("call"),
                    "data_types": count("data"), "routes": count("route")}
        if not d.ok:
            d.depth = "D1" if frames else ""
            d.evidence = f"{len(frames)} frame syncs, no FICH passes its CRC-16" if frames else "no System Fusion frame"
            return d
        d.variant, d.depth, d.payload, d.encryption = "System Fusion", "D3", Payload.CLEAR, self.encryption
        d.evidence = (f"{d.n_ok} of {d.n_tried} FICHs pass the CRC-16: " + ", ".join(f"{k} x{n}" for k, n in d.fields["data_types"].items()) + f" ({d.fields['deviation']} deviation); "
                      f"{d.integrity_bits:.0f} integrity bits")
        return d


DEMODULATOR = YsfC4fm()
