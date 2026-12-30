"""Galileo E1 open service, the proof: I/NAV pages whose CRC agrees (ICD issue 2.2, 4.3.2 and 5.1.9.4).

From the satellites stage 2 found (its handoff; its search without one): the pilot E1-C is followed and gives carrier, code and polarity, the symbols of E1-B are read against it
(galileo_code.follow), the sync pattern says where a page part begins, both parts are decoded, and the page's 24 check bits must agree (pages_of). All satellites are judged together.

Integrity. 24 bits a page of 2 s. Paid for: the 500 places a page may begin at (9 bits) for every satellite, and the choice of how many are taken. One page of one satellite is not enough
(24 - 9 = 15); two are (39): two satellites with one page each (2 x 15 - 1 = 29; 2 s, up to 4 s from any start), or one satellite in 4 s, up to 6 s from any start. The sync pattern is not counted.
A page of zeros satisfies the CRC: constant, alternating and nearly empty pages are refused, and a page of the same content counts once.

What comes out: satellite numbers (infrastructure), Doppler, the pilot's C/N0, counts of page parts and pages. No page is kept, no field of one is read: no time, no orbit, no position, nothing of the
search-and-rescue or authentication fields."""
from __future__ import annotations

from ...core.dsp import galileo_code as ga
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import galileo_e1_os as s2
from ..base import CONFIRM_BITS, Demodulator, usable_handoff

MAX_S = 8.0
MIN_S = 2.05
MAX_SATELLITES = 12


class GalileoE1OsDemodulator(Demodulator):
    """I/NAV pages of the satellites acquired: CRC only."""

    waveform_id = s2.WAVEFORM_ID
    name = "Galileo E1-B I/NAV pages"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -60.0
    min_duration_s = 0.02
    integrity = "CRC-24 of the I/NAV pages, 24 bits a page of 2 s, all satellites together, net of the 500 places a page may begin at for each and of the satellites asked"
    open_fields = ("satellites (SVID)", "Doppler", "C/N0", "page parts", "pages whose CRC agrees")
    encryption = "none on the open service; no field is read"
    sources = ("Galileo OS SIS ICD, issue 2.2 (November 2025), Table 22, 4.1.4, 4.3.2, 5.1.9.4, Annex C.7, Annex D.2",)
    evidence_form = "window"
    occupied_hz = 4.092e6
    max_rows = 1

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        sats = h.get("satellites") if h is not None else None
        if sats is None:                                          # (stage 2 has searched the same band with the same search: nothing there, or a box that is something else)
            sats = [] if ver is not None and not ver.verified and (ver.measurements or {}).get("searched_ms") else s2.search(iq, fs)["found"]
        sats = sats[:MAX_SATELLITES]
        T = min(len(iq) / fs, MAX_S)
        out = DemodResult(self.waveform_id, attempted=True, fields={"svids": [s["svid"] for s in sats]}, depth="D1", search={"window_s": T})
        if not sats:
            out.evidence = "no Galileo satellite to read"
            return out
        if T < MIN_S:
            out.evidence = f"{len(sats)} Galileo satellites; {T:.2f} s hold no page to check ({MIN_S:g} s at least)"
            return out
        got = []
        for s in sats:
            f = ga.follow(iq, fs, s["svid"], s["doppler_hz"], s["phase"], T)
            got.append((f, ga.pages_of(f["symbols"])))
        w = ga.pages_together([p["pages"] for _, p in sorted(got, key=lambda g: -g[0]["cn0_dbhz"])])
        out.n_ok, out.n_tried, out.integrity_bits = w["passed"], w["read"], float(w["bits"])
        out.ok = w["bits"] >= CONFIRM_BITS
        out.fields.update(doppler_hz=[round(f["doppler_hz"], 1) for f, _ in got], cn0_dbhz=[round(f["cn0_dbhz"], 1) for f, _ in got], seconds=round(T, 2), page_parts=[p["parts"] for _, p in got],
                          pages_read=[len(p["pages"]) for _, p in got], pages_passed=[sum(ok and live for _, ok, live in p["pages"]) for _, p in got])
        if out.ok:
            out.depth, out.payload = "D2", Payload.CLEAR
        out.evidence = f"the CRC agrees in {w['passed']} of {w['read']} different I/NAV pages of {w['satellites']} of {len(sats)} satellites in {T:.1f} s, {w['bits']:.1f} net bits; no field read"
        return out


DEMODULATOR = GalileoE1OsDemodulator()
