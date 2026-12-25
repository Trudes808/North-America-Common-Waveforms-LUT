"""MDC1200 bursts: the coded block to its check, and what kind of message it is.

The bursts and their soft bits come from stage 2; every block of a call goes through one Viterbi decoder (nacw/core/fec/mdc1200.py). The check is a CRC-16 over four octets and the
zero octet behind it, tried once a block at the place the sync word gives. Integrity: 16 bits a block (the zero octet is not counted: the decoder is told that the code ends in
zeros), jointly with the sync term of its burst (30 to 60 bits) net of the places searched: one burst is worth 35 bits and more and confirms.
Read: the operation as a class (PTT ID at the start or end of a transmission, emergency, radio check, other), whether the packet is double. The unit number is decoded with the rest
of the block and not returned.
Source: mdc-encode-decode mdc_decode.c, mdc_types.h; the operations' names from the catalogue record mdc1200.
"""
from __future__ import annotations

import time
from collections import Counter


from ...core.events import span_event
from ...core.fec import mdc1200 as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import mdc1200 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


def operation(op: int, arg: int) -> str:
    if op == 0x01:
        return "PTT ID, start" if arg & 0x80 else "PTT ID, end"
    return {0x00: "emergency", 0x63: "radio check", 0x35: "call (double packet)", 0x55: "double packet"}.get(op, "other")


class Mdc1200(Demodulator):
    """MDC1200 blocks with a valid CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "MDC1200 signalling burst"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "CRC-16 of the block behind the K = 7 rate-1/2 code, tried once a block, joint with the burst's sync word net of the places searched"
    open_fields = ("bursts", "check_ok", "operations", "double_packets")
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
        dec: dict = {}                      # the blocks of a whole stage-2 call in one pass, first and second blocks
        for v in vs:
            b = v.handoff["_blocks"]
            if b is not None and id(b) not in dec:
                o, ok = fec.decode(b.reshape(-1, fec.BLOCK))
                dec[id(b)] = (o.reshape(-1, 2, 7), ok.reshape(-1, 2))
        out = [self._result(v, row.fc, dec.get(id(v.handoff["_blocks"]))) for v, row in zip(vs, rows)]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, fc, dec):
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[])
        ops, double = Counter(), 0
        bursts = v.handoff["_bursts"]
        for f, h, lp in bursts:
            o, ok = dec[0][h["k"]], dec[1][h["k"]]
            d.n_tried += 1
            if not ok[0]:
                continue
            d.n_ok += 1
            ops[operation(int(o[0, 0]), int(o[0, 1]))] += 1
            bits, t1 = 16.0, h["t1"]
            if int(o[0, 0]) in fec.DOUBLE:
                d.n_tried += 1
                if ok[1]:
                    double, bits, t1, d.n_ok = double + 1, 32.0, h["t1"] + fec.BLOCK / s2.BAUD, d.n_ok + 1
            d.events.append(span_event(h["t0"], t1, fc + f, s2.OCCUPIED_HZ, "burst", bits=bits, log10_p=lp, stats={"check_tries": 1}))
        d.search = {"tried": max(d.n_tried, 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"bursts": len(bursts), "check_ok": len(d.events), "operations": dict(ops), "double_packets": double}
        if not d.ok:
            d.depth = "D1" if bursts else ""
            d.evidence = f"{len(bursts)} sync words, no block passes the CRC-16" if bursts else "no MDC1200 burst"
            return d
        d.variant, d.depth, d.payload, d.encryption = "MDC1200", "D3", Payload.CLEAR, self.encryption
        d.evidence = f"{len(d.events)} of {len(bursts)} MDC1200 blocks pass the CRC-16 ({', '.join(f'{k} x{n}' for k, n in ops.items())}), {d.integrity_bits:.0f} integrity bits"
        return d


DEMODULATOR = Mdc1200()
