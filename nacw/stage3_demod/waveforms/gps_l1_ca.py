"""Civil GPS L1 C/A, the proof: navigation words whose parity agrees (IS-GPS-200N 20.3.5.2, Table 20-XIV).

From the satellites stage 2 found (its handoff; its search without one): each GPS code is followed (ca_code.prompts), the 20 ms bits are found on the code periods and read
(bits_of), and the parity of the words is judged over all satellites together (words_together).

Integrity. A word of 30 bits (0.6 s) carries 6 parity bits over its 24 and the last two of the word before. Where a word begins is one of 30 places: 4.9 bits. The open polarity costs
nothing (the equations hold for both). So one satellite alone needs 5 words that follow one another, 6 x 5 - 4.9 = 25.1 net bits: 152 bits, 3.04 s, and up to 3.64 s from any start. Satellites
start their words together and arrive within one bit of each other: j satellites pay 1 bit each and log2 of how many were asked, and 1.9 s with 3 satellites or more do (two whole words of each, wherever the first begins).
A word of zeros, ones or alternating bits is refused (zeros after two zeros satisfy every equation), and a repeated word counts once, whichever satellite sends it.

What comes out: which satellites (infrastructure), Doppler, C/N0, counts of words and preambles. No word is kept, no field of one is read: no time, no orbit, no position. An SBAS satellite is
listed as acquired; its messages are not decoded."""
from __future__ import annotations

import numpy as np

from ...core.dsp import ca_code as ca
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import gps_l1_ca as s2
from ..base import CONFIRM_BITS, Demodulator, usable_handoff

MAX_S = 12.0                          # two subframes
MIN_S = 0.9
MAX_SATELLITES = 12


class GpsL1CaDemodulator(Demodulator):
    """Navigation words of the satellites acquired: parity only."""

    waveform_id = s2.WAVEFORM_ID
    name = "GPS L1 C/A navigation words"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -60.0
    min_duration_s = 0.02
    integrity = "(32,26) parity of the navigation words, 6 bits a word, all satellites together, net of the 30 places a word may begin at and of each satellite's delay"
    open_fields = ("satellites (PRN)", "Doppler", "C/N0", "words whose parity agrees", "preambles")
    encryption = "none on the civil code; no field is read"
    sources = ("IS-GPS-200N 3.3.2.4, 20.3.2, 20.3.3.1, 20.3.5.2, Table 20-XIV",)
    evidence_form = "window"
    occupied_hz = 2.046e6
    max_rows = 1

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        sats = h.get("satellites") if h is not None else None
        if sats is None:
            sats = s2.search(iq, fs)["found"]
        gps, sbas = [s for s in sats if s["prn"] <= 32][:MAX_SATELLITES], [s for s in sats if s["prn"] > 32]
        T = min(len(iq) / fs, MAX_S)
        out = DemodResult(self.waveform_id, attempted=True, fields={"prns": [s["prn"] for s in gps], "sbas_prns": [s["prn"] for s in sbas]}, depth="D1", search={"window_s": T})
        if not gps:
            out.evidence = "no GPS satellite to read" + (f" ({len(sbas)} SBAS)" if sbas else "")
            return out
        if T < MIN_S:
            out.evidence = f"{len(gps)} GPS satellites; {T:.2f} s hold no word to check ({MIN_S:g} s at least)"
            return out
        got = []
        for s in gps:
            z, t0, dop = ca.prompts(iq, fs, s["prn"], s["doppler_hz"], s["phase"], T)
            b, o, edge, cn0 = ca.bits_of(z)
            got.append({"prn": s["prn"], "bits": b, "at": t0 * 1e3 + o, "edge": edge, "cn0": cn0, "doppler": float(dop.mean()) if len(dop) else s["doppler_hz"]})
        got.sort(key=lambda g: -g["cn0"])
        w = ca.words_together([(g["bits"], g["at"]) for g in got])
        per = {g["prn"]: p for g, p in zip(got, w["per"])}
        heads = sum(ca.preambles(g["bits"], per[g["prn"]][2]) for g in got if g["prn"] in per)
        order = {g["prn"]: g for g in got}
        out.n_ok, out.n_tried, out.integrity_bits = w["passed"], w["words"], float(w["bits"])
        out.ok = w["bits"] >= CONFIRM_BITS
        out.fields.update(doppler_hz=[round(order[s["prn"]]["doppler"], 1) for s in gps], cn0_dbhz=[round(order[s["prn"]]["cn0"], 1) for s in gps], seconds=round(T, 2),
                          words_passed=[per.get(s["prn"], (0, 0))[0] for s in gps], words_read=[per.get(s["prn"], (0, 0))[1] for s in gps], preambles=heads)
        if out.ok:
            out.depth, out.payload = "D2", Payload.CLEAR
        out.evidence = (f"parity agrees in {w['passed']} of {w['words']} different navigation words of {w['satellites']} of {len(gps)} satellites in {T:.1f} s, {heads} preambles, "
                        f"{w['bits']:.1f} net bits; no field read")
        return out


DEMODULATOR = GpsL1CaDemodulator()
