"""Analogue land-mobile FM voice, stage 3: there is nothing to prove, speech carries no check, and this waveform stops at VERIFIED by design. What is read is the channel's
squelch signalling: the CTCSS tone or the DCS code under the voice (nacw/core/dsp/subaudible.py), with what they were measured on. Neither proves anything: a listed tone is worth 2
bits, a code word 9 however often it repeats. Voice inversion leaves no mark that could be read, so "clear" is not claimed. No audio is returned or kept. `ok` is never True.
"""
from __future__ import annotations

import time

from ...core.dsp.subaudible import subaudible
from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import lmr_analog_nbfm as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class LmrAnalogNbfm(Demodulator):
    """CTCSS tone or DCS code of an FM voice channel; no check exists."""

    waveform_id = WAVEFORM_ID
    name = "Analogue land-mobile FM voice"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    names_variant = True               # the record holds digital systems too: the label says which this is (pipeline.boxes)
    integrity = "none: analogue speech carries no check; a DCS word is worth 9 bits, a CTCSS tone 2"
    open_fields = ("carrier_offset_hz", "transmissions", "keyed_s", "deviation_p99_hz", "ctcss_hz", "dcs_code", "dcs_same_word", "sub_audible")
    encryption = "not signalled: an inverted (scrambled) voice carries no indicator; the audio is not kept"
    sources = s2.VERIFIER.sources + ("ETSI TS 103 236 table 2 (DCS)",)
    evidence_form = "events"
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def centres(self, em, ver=None):
        return self.verified_channels(ver) or s2.VERIFIER.centres(em)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_audio" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        sub: dict = {}                      # the transmissions of a whole stage-2 call in one pass
        for v in vs:
            a = v.handoff.get("_audio")
            if a is not None and id(a) not in sub:
                sub[id(a)] = subaudible(a)
        out = [self._result(v, sub.get(id(v.handoff.get("_audio")))) for v in vs]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, sub):
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        if not v.verified:
            d.fields = {"transmissions": 0}
            d.evidence = "no speech on an FM carrier"
            return d
        m = v.measurements
        d.fields = {k: m[k] for k in ("carrier_offset_hz", "transmissions", "keyed_s", "deviation_p99_hz")}
        r = max((sub[s] for s in v.handoff["_stretches"]), key=lambda x: (x.get("ctcss_hz") is not None or x.get("dcs_code") is not None, x.get("line_db", 0.0)), default={})
        d.fields.update(ctcss_hz=r.get("ctcss_hz"), dcs_code=r.get("dcs_code"), dcs_same_word=r.get("dcs_same_word", []), sub_audible={k: r[k] for k in ("line_hz", "line_dev_hz", "line_db", "dcs_fit", "dcs_repeats") if k in r})
        d.variant = "analog_FM"
        d.payload, d.encryption, d.depth = Payload.UNKNOWN, self.encryption, "D1"
        what = f"CTCSS {r['ctcss_hz']:.1f} Hz" if r.get("ctcss_hz") else f"DCS {r['dcs_code']}" if r.get("dcs_code") else "no sub-audible tone or code"
        d.evidence = f"FM speech, {what}; no check exists in analogue voice: VERIFIED is the ceiling"
        return d


DEMODULATOR = LmrAnalogNbfm()
