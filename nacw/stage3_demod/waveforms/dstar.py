"""D-STAR voice transmissions: the radio header to its CRC-16, from the start of a transmission or from the copy in the slow data, and what kind of transmission it is.

Headers of a call go through one Viterbi decoder (nacw/core/fec/dstar.py). A transmission joined in its middle has no header, but radios repeat it in the slow data between two
resynchronisation patterns: its 41 octets are put together from the blocks of one superframe and checked the same way (host arithmetic, 20 data fields a superframe).
Integrity: 16 bits a check, tried once at the place its sync word gives, joint with that word's term net of the places searched. A header at the start is worth 35 bits and more. A header
from the slow data also needs nine of the superframe's ten blocks marked as pieces of one, 32 bits of fixed content that count with its check; copies of one header from the same transmission count once.
Read: whether the transmission runs through a repeater, is data or voice, is marked an emergency; which kinds of slow data it carries. The four call-sign fields, the text and the position are not
returned, and the voice is not decoded. The service permits no encryption (47 CFR 97.113(a)(4)), and the format has no indicator.
Sources: JARL, D-STAR technical requirements 2.1.1, appendix 2; MMDVMHost DStarHeader.cpp, DStarSlowData.cpp.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.events import span_event
from ...core.fec import dstar as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import dstar as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
BLOCK_BITS = 32.0                     # nine of the ten blocks of a superframe marked as a header's: 10 x 2^-36, and their lengths must add up to 41, which is not counted


class Dstar(Demodulator):
    """D-STAR radio headers with a valid CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "D-STAR (DV, GMSK 4800 bit/s)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "CRC-16 over the 39 octets of the radio header, behind its K = 3 rate-1/2 code or from the slow data of one superframe, joint with the sync word that places it"
    open_fields = ("headers", "slow_headers", "patterns", "via_repeater", "data", "emergency", "slow_data")
    encryption = "none: not permitted in the amateur service (47 CFR 97.113(a)(4)), and the format has no indicator (its scrambler is a fixed sequence)"
    sources = s2.VERIFIER.sources + ("MMDVMHost DStarHeader.cpp, DStarSlowData.cpp",)
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_words" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        dec: dict = {}                      # the headers of a whole stage-2 call in one pass
        for v in vs:
            s = v.handoff["_soft"]
            if s is not None and id(s) not in dec:
                dec[id(s)] = fec.decode(s)
        out = [self._result(v, dec.get(id(v.handoff["_soft"]))) for v in vs]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, dec):
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[])
        words, near = v.handoff["_words"], v.handoff["_near"]
        slow, flags, seen, n = Counter(), [], set(), Counter()
        for h, e in words:
            o = None
            if h["kind"] == "header":
                if dec is None or np.isnan(self._tail(v, h)):
                    continue
                d.n_tried += 1
                o = dec[0][h["k"]] if dec[1][h["k"]] else None
            else:
                bits = near[h["k"]]
                f = bits[96:].reshape(20, 96)[:, 72:]
                if (f < 0).any():
                    continue
                blocks = fec.slow_blocks(f.astype(np.uint8))
                slow.update({fec.SLOW[t] for t in (int(b[0]) >> 4 for b in blocks) if t in fec.SLOW})
                p = fec.slow_header(blocks)
                if len(p) < 41:
                    continue
                d.n_tried += 1
                o = p if fec.crc_ok(p) else None
            if o is None:
                continue
            d.n_ok += 1
            n[h["kind"]] += 1
            flags.append(int(o[0]))
            if bytes(o) not in seen:                             # a header and its copies are one check
                seen.add(bytes(o))
                d.events.append(span_event(e.t0, e.t1, e.fc, s2.OCCUPIED_HZ, "header" if h["kind"] == "header" else "header copy",
                                              bits=16.0 if h["kind"] == "header" else 16.0 + BLOCK_BITS, log10_p=e.log10_p, stats={"check_tries": 1}))
        d.search = {"tried": max(d.n_tried, 1), "windows": max(int(v.search.get("n", 1)), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"headers": n["header"], "slow_headers": n["pattern"], "patterns": sum(h["kind"] == "pattern" for h, _ in words)}
        if not d.ok:
            d.depth = "D1" if words else ""
            d.evidence = f"{len(words)} sync words, no header passes its CRC-16" if words else "no D-STAR frame"
            return d
        f = flags[0]
        d.fields.update(via_repeater=bool(f & 0x40), data=bool(f & 0x80), emergency=bool(f & 0x08), slow_data=sorted(set(slow) - {"filler"}))
        d.variant, d.depth, d.payload, d.encryption = "D-STAR", "D3", Payload.CLEAR, self.encryption
        d.evidence = (f"D-STAR radio header passes its CRC-16 ({n['header']} at the start, {n['pattern']} in the slow data), {'data' if f & 0x80 else 'voice'}, "
                      f"{'through a repeater' if f & 0x40 else 'direct'}; {d.integrity_bits:.0f} integrity bits")
        return d

    @staticmethod
    def _tail(v, h) -> float:
        """NaN when the header runs past the end of the record."""
        end = v.search.get("samples", 0) / 8
        return 0.0 if h["bit"] + 39 + fec.CODED <= end else float("nan")


DEMODULATOR = Dstar()
