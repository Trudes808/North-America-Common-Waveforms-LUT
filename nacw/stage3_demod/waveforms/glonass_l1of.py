"""GLONASS L1 standard-precision signal (L1OF), the proof: navigation strings whose check agrees (ICD edition 5.1, 4.7 with Table 4.13).

From the satellites stage 2 found (its handoff; its search without one): the code is followed on its channel (ca_code.prompts), the elements of 10 ms are found on the code periods, the time mark
says where a string begins, the halves of its bits must be opposite, and its eight check bits must agree without a correction (glonass_code.strings_of). All satellites are judged together.

Integrity. 8 bits a string of 2 s. Paid for: the 200 places a string may begin at (7.6 bits), one bit for every further satellite and the choice of how many are taken. One satellite alone needs 4
strings, 8 x 4 - 7.6 = 24.4 net bits: 8 s, up to 10 s from any start. Six satellites need one string each (48 - 7.6 - 5 - 2.6 = 32.7), five also (40 - 7.6 - 4 - 2.3 = 26.0): 2 s, up to 4 s from any start,
as long as the strings differ: the almanac strings are the same from every satellite, and a string of the same content counts once. The time mark (30 known elements) and the opposite halves
(85 more) are not counted: they are what a string is recognised by.
A string of zeros satisfies all eight checks, and one of ones comes near: constant, alternating and nearly empty strings are refused.

What comes out: channel numbers (infrastructure), Doppler, C/N0, counts of marks and strings. No string is kept, no field of one is read: no time, no orbit, no position."""
from __future__ import annotations

from ...core.dsp import ca_code as ca
from ...core.dsp import glonass_code as gl
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import glonass_l1of as s2
from ..base import CONFIRM_BITS, Demodulator, usable_handoff

MAX_S = 10.5                          # four strings wherever the first begins, and the pieces' ends
MIN_S = 2.1
MAX_SATELLITES = 12


class GlonassL1ofDemodulator(Demodulator):
    """Navigation strings of the satellites acquired: check only."""

    waveform_id = s2.WAVEFORM_ID
    name = "GLONASS L1OF navigation strings"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -60.0
    min_duration_s = 0.02
    integrity = "Hamming check of the navigation strings, 8 bits a string of 2 s, all satellites together, net of the 200 places a string may begin at and of the satellites asked"
    open_fields = ("channel numbers", "Doppler", "C/N0", "time marks", "strings whose check agrees")
    encryption = "none on the standard-precision code; no field is read"
    sources = ("GLONASS ICD L1, L2, edition 5.1 (2008), 3.3.2.2, 4.3.3, 4.7, Table 4.13",)
    evidence_form = "window"
    occupied_hz = 8.3345e6
    max_rows = 1

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        sats = h.get("satellites") if h is not None else None
        if sats is None:                                          # (stage 2 has searched the same band with the same search: nothing there, or a box that is something else)
            sats = [] if ver is not None and not ver.verified and (ver.measurements or {}).get("searched_ms") else s2.search(iq, fs, fc)["found"]
        sats = sats[:MAX_SATELLITES]
        T = min(len(iq) / fs, MAX_S)
        out = DemodResult(self.waveform_id, attempted=True, fields={"channels": [s["channel"] for s in sats]}, depth="D1", search={"window_s": T})
        if not sats:
            out.evidence = "no GLONASS satellite to read"
            return out
        if T < MIN_S:
            out.evidence = f"{len(sats)} GLONASS satellites; {T:.2f} s hold no string to check ({MIN_S:g} s at least)"
            return out
        got = []
        for s in sats:
            z, _, dop = ca.prompts(iq, fs, 0, s["doppler_hz"], s["phase"], T, fam=gl.FAMILY, cut=gl.cutter(s["channel"], fc))
            e, _, _, cn0 = ca.bits_of(z, gl.ELEMENT_MS)
            got.append((cn0, float(dop.mean()) if len(dop) else s["doppler_hz"], gl.strings_of(e)))
        w = gl.strings_together([g[2]["strings"] for g in sorted(got, key=lambda g: -g[0])])
        marks = sum(g[2]["marks"] for g in got)
        out.n_ok, out.n_tried, out.integrity_bits = w["passed"], w["read"], float(w["bits"])
        out.ok = w["bits"] >= CONFIRM_BITS
        out.fields.update(doppler_hz=[round(g[1], 1) for g in got], cn0_dbhz=[round(g[0], 1) for g in got], seconds=round(T, 2), time_marks=[g[2]["marks"] for g in got],
                          strings_read=[len(g[2]["strings"]) for g in got], strings_passed=[sum(ok and live for _, ok, live in g[2]["strings"]) for g in got])
        if out.ok:
            out.depth, out.payload = "D2", Payload.CLEAR
        out.evidence = (f"the check agrees in {w['passed']} of {w['read']} different navigation strings of {w['satellites']} of {len(sats)} satellites in {T:.1f} s, {marks} time marks, "
                        f"{w['bits']:.1f} net bits; no field read")
        return out


DEMODULATOR = GlonassL1ofDemodulator()
