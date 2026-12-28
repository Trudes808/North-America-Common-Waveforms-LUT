"""ILS localizer, stage 3: no check exists, so this waveform stops at VERIFIED by design (`ok` is never True).

What is reported is what stage 2 measured and, where the cut is long enough, the station's identification: an I and two or three letters in Morse on 1020 Hz, which name a published piece
of infrastructure. A group is read only when it stands whole between two silences. A localizer sends it six times a minute or more (Annex 10 Vol I 3.1.3.9.4), some 4 to 6 s of keying, so a cut of 16 s holds one for certain and one of 7 s may.
Shorter cuts return none. Speech on the carrier is not demodulated: nothing outside 0 to 250 Hz and 1020 Hz +- 80 Hz is looked at. The difference of the two depths is not returned either (stage 2).
"""
from __future__ import annotations

import time

from ...core.dsp import navaid
from ...core.types import DemodResult, Level, Payload
from ...stage2_verify.waveforms import ils_localizer as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
IDENT_MIN_S = 4.0                   # a shorter cut cannot hold a group and the silences around it
IDENT_MAX_S = 40.0


class IlsLocalizer(Demodulator):
    """Figures of a ILS localizer and its identification; no check exists."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    ceiling = Level.VERIFIED
    integrity = "none: tones and a Morse identification carry no check"
    open_fields = ("channel_mhz", "carrier_offset_hz", "depth_sum", "carriers", "station_ident", "ident_heard")
    encryption = "none"
    sources = s2.VERIFIER.sources
    evidence_form = "window"

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        v = ver if usable_handoff(ver, fc, fs) is not None else s2.VERIFIER.verify_iq(iq, fs, fc)
        d = DemodResult(WAVEFORM_ID, attempted=True, events=[], search={"tried": 0})
        m = v.measurements
        d.fields = {"channel_mhz": round(fc / 1e6, 3)}
        if v.verified:
            d.fields.update({k: m[k] for k in self.open_fields if k in m})
            d.payload, d.encryption, d.depth = Payload.CLEAR, self.encryption, "D1"
            if len(iq) >= IDENT_MIN_S * fs:
                d.fields.update(self._ident(iq, fs, v))
        d.evidence = (f"ILS localizer, " if v.verified else "") + "no check exists: VERIFIED is the ceiling"
        d.seconds = time.time() - t0
        return d

    @staticmethod
    def _ident(iq, fs, v) -> dict:
        c = navaid.carriers(iq[None, :], fs, s2.VERIFIER.reach_hz, max_s=IDENT_MAX_S)
        if not len(c.row):
            return {}
        r = int(abs(c.f0 - v.measurements["carrier_offset_hz"]).argmin())
        said, _ = navaid.morse_ident(c, r)
        if not said:
            return {}
        best = max(sorted(set(said)), key=said.count)
        if said.count(best) <= len(said) / 2:                 # two groups that differ: one of them was misread, or both
            return {}
        return {"station_ident": best, "ident_heard": said.count(best)}


DEMODULATOR = IlsLocalizer()
