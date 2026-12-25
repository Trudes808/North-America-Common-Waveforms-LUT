"""AIS bursts: the frame check sequence, the message type and the class of station.

The bursts come from stage 2 with their octets checked. Integrity: CRC-16, 16 bits, tried once a burst at the place its word gives, joint with the burst's sync term net of the places searched
(35 bits and more for one burst: it confirms).
Read: message types and, from them, the class of station (ship, base station, aid to navigation, search and rescue). The identity of the station, its position and everything
else in a message are not read out of it. AIS has no encryption and no indicator of one.
Sources: ITU-R M.1371-5 annex 2 (3.2.3 check), annex 8 (message types); ISO/IEC 13239.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ais as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
STATION = {**dict.fromkeys((1, 2, 3, 5, 18, 19, 24, 27), "ship"), **dict.fromkeys((4, 16, 17, 20, 22, 23), "base station"), 21: "aid to navigation", 9: "search and rescue aircraft"}


class Ais(Demodulator):
    """AIS messages with a valid check sequence."""

    waveform_id = WAVEFORM_ID
    name = "AIS (ITU-R M.1371)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "frame check sequence, CRC-16 0x1021 reflected from ones, tried once a burst, joint with training, flag and length net of the places searched"
    open_fields = ("bursts", "check_ok", "messages", "stations")
    encryption = "none: the format has neither encryption nor an indicator of it"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_bursts" in row.ver.handoff else None for row in rows]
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
        bursts = v.handoff.get("_bursts", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        whole = [(h, lp) for h, lp in bursts if h["closed"]]
        good = [(h, lp) for h, lp in whole if h["ok"]]
        d.n_tried, d.n_ok = len(whole), len(good)
        d.events = [span_event(max(h["t0"], 0.0), h["t1"], fc + h["dc"], s2.OCCUPIED_HZ, "burst", bits=16.0, log10_p=lp, stats={"check_tries": 1}) for h, lp in good]
        d.search = {"tried": max(d.n_tried, 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        types = Counter(h["kind"] for h, _ in good)
        d.fields = {"bursts": len(bursts), "check_ok": len(good), "messages": {str(k): n for k, n in sorted(types.items())},
                    "stations": dict(Counter(STATION.get(h["kind"], "any station") for h, _ in good))}
        if not d.ok:
            d.depth = "D1" if bursts else ""
            d.evidence = f"{len(bursts)} bursts, no valid check sequence" if bursts else "no AIS burst"
            return d
        d.variant, d.depth, d.payload, d.encryption = "AIS", "D3", Payload.CLEAR, self.encryption
        d.evidence = (f"{len(good)} of {len(whole)} AIS messages pass the CRC-16: " + ", ".join(f"type {k} x{n}" for k, n in d.fields["messages"].items()) + " from "
                      + ", ".join(f"{k} x{n}" for k, n in d.fields["stations"].items()) + f"; {d.integrity_bits:.0f} integrity bits")
        return d


DEMODULATOR = Ais()
