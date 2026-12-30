"""DFM frames: every one of the 33 Hamming (8, 4) codewords of a frame a codeword, at most 4 of them after one bit was corrected.

The format has no CRC; its code is its check: 4 bits of redundancy a codeword, 132 a frame. Counted are 4 bits for each different value a frame's codewords take (0 and 15 not at all), less what the
corrected bits give away: zeros and an alternation of bits are codewords throughout and count nothing. About 14 values and 50 bits in a frame of random contents. A frame is tried once, where the
sync puts it; the sync is not counted. 24 net bits confirm: one frame, or two poorer ones of different content (a frame sent again is one check: 2026-12-28, core.events.distinct).
Read: frames, bits corrected, chip rate, channel. Neither the sonde's identity nor its position or measurements are read or returned. The format has no encryption.
Sources: nacw/core/fec/dfm.py.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from ...core.events import copies, distinct
from ...core.fec import dfm as fr
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import radiosonde_dfm as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class Dfm(Demodulator):
    """DFM frames whose codewords are codewords."""

    waveform_id = WAVEFORM_ID
    name = "Graw DFM radiosonde"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = 0.23
    integrity = "Hamming (8, 4) on all 33 codewords of a frame: 4 bits for each different value among them less the corrected bits (constant or alternating contents count nothing); no CRC in the format"
    open_fields = ("frames", "frames_whole", "frames_ok", "bits_corrected", "chip_rate_hz", "channel_mhz")
    encryption = "none: the format of these sondes has none"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True               # the record holds other makers' sondes too
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(distinct(sorted(events, key=lambda e: e.bits)), search)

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
        got = v.handoff.get("_frames", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        if not got:
            d.evidence = "no DFM frame"
            return d
        whole = [(h, e) for h, e in got if h["whole"]]
        good = [(h, e, -fr.log2_p(*h["code"])) for h, e in whole if fr.log2_p(*h["code"]) < 0]
        d.n_tried, d.n_ok = len(whole), len(good)
        d.events = [replace(e, bits=b, log10_p=None, group=h["same"], stats={"corrected": h["code"][0]}) for h, e, b in good]
        d.search = {"tried": max(len(whole) - copies(d.events), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"frames": len(got), "frames_whole": len(whole), "frames_ok": len(good), "bits_corrected": sum(h["code"][0] for h, _, _ in good),
                    "channel_mhz": round((fc + float(np.median([h["dc"] for h, _ in got]))) / 1e6, 3)}
        t = np.array([h["t0"] for h, _ in got])
        k = np.round((t - t[0]) / s2.FRAME_S)
        if len(t) > 1 and k[-1] > 0 and np.abs(t - t[0] - k * s2.FRAME_S).max() < 2e-3:
            d.fields["chip_rate_hz"] = round(float(k[-1] * 2 * fr.BITS / (t[-1] - t[0])), 1)
        d.evidence = f"{len(good)} of {len(whole)} whole DFM frames of codewords throughout, {d.fields['bits_corrected']} bits corrected; {d.integrity_bits:.0f} integrity bits"
        d.depth, d.variant = "D2" if d.ok else "D1", "DFM"
        if d.ok:
            d.payload, d.encryption = Payload.CLEAR, self.encryption
        return d


DEMODULATOR = Dfm()
