"""Digital selective calls: the characters of a call to its error-check character, and what kind of call it is.

The calls and their bits come from stage 2; nacw/core/fec/dsc.py adds the two copies of every character and tries each check once, at the place the phasing gives.
Integrity: 3 bits for every different character of the call (the count of zeros in its ten bits) and 7 for the error-check character. The second copy of a character counts for nothing,
nor does a character that comes again. A call of 14 random characters is worth about 55 bits: one call confirms. Six different characters (25 bits) are asked for: with fewer the content
is constant and the call is refused. A stream of one bit value or of one character has no phasing and never comes here.
A call sent again (a distress call is sent five times) is one check (2026-12-28: core.events.distinct).
A call cut off before its error-check character stays verified.
Read: how many calls, the kind of each (distress, all ships, group, individual) and its length in characters. The rest of a call names a vessel or a coast station, a place, a time: it is
summed for the check and not returned.
Source: Recommendation ITU-R M.493-16 Annex 1, 1.1, 1.2, 4.1, 9, 10.2, Figure A1-1.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.events import copies, distinct, span_event
from ...core.fec import dsc
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import vhf_dsc_ch70 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class VhfDsc(Demodulator):
    """Calls whose every character and whose error-check character hold."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = ("3 bits for each different ten-bit character (its count of zeros) and 7 of the error-check character, each tried once a call; the repeat of a character counts for nothing, "
                 "a call of fewer than six different characters is refused")
    open_fields = ("calls", "check_ok", "kinds", "lengths")
    encryption = "none: calls are sent in clear"
    sources = ("Recommendation ITU-R M.493-16 Annex 1, 1.1, 1.2, 4.1, 9, 10.2, Figure A1-1",)
    evidence_form = "events"
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(distinct(events), search)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_calls" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        host: dict = {}                                 # the soft bits of a whole stage-2 call come over once
        for v in vs:
            b = v.handoff["_soft"]
            if b is not None and id(b) not in host:
                host[id(b)] = dsc.streams(b)
        out = [self._result(v, row.fc, host.get(id(v.handoff["_soft"]))) for v, row in zip(vs, rows)]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, fc, streams):
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[])
        kinds, lengths, constant = Counter(), Counter(), 0
        calls = v.handoff["_calls"]
        for f, g, _ in calls:
            c = dsc.read_call(streams[g["k"]])
            d.n_tried += 1
            constant += c.ecc and not c.ok
            if not c.ok:
                continue
            d.n_ok += 1
            kinds[c.kind] += 1
            lengths[c.n] += 1
            d.events.append(span_event(g["t0"], g["t1"], fc + f, s2.OCCUPIED_HZ, "call", bits=c.bits, group=c.same, stats={"check_tries": 1}))
        d.search = {"tried": max(d.n_tried - copies(d.events), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"calls": len(calls), "check_ok": d.n_ok, "kinds": dict(kinds), "lengths": dict(lengths)}
        if not d.ok:
            d.depth = "D1" if calls else ""
            d.evidence = (f"{len(calls)} phasing sequences, no call whole and with a valid error-check character" + (f" ({constant} of constant content refused)" if constant else "")
                          if calls else "no selective call")
            return d
        d.variant, d.depth, d.payload, d.encryption = "DSC", "D3", Payload.CLEAR, self.encryption
        d.evidence = f"{d.n_ok} of {len(calls)} selective calls pass every character's check and the error-check character ({', '.join(f'{k} x{n}' for k, n in kinds.items())}), {d.integrity_bits:.0f} integrity bits"
        return d


DEMODULATOR = VhfDsc()
