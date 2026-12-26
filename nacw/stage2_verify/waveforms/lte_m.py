"""LTE-M (eMTC), signature on the downlink: an LTE cell that announces or carries LTE-M service.

Stage-2 verifier. LTE-M has no carrier of its own: a BL/CE device uses 6-RB narrowbands of an LTE carrier, and the cell
says so in its MIB (schedulingInfoSIB1-BR-r13 != 0: SIB1-BR is scheduled) and may repeat its PBCH for coverage
enhancement (TS 36.211 6.6.4). The LTE part is NOT re-implemented here: the cell is found and its MIB decoded by the
`lte_downlink` waveform, reached through the registry (nacw.core.registry), so this file reuses its PSS / SSS search
and its MIB decode instead of duplicating them:

  search(em, cand)    lte_downlink's verifier on the emission; when it verifies, lte_downlink's demodulator (the PBCH /
                      MIB of the cell, CRC-16 over >= 2 frames) and the PBCH-repetition test of
                      nacw/core/lte/lte_m.py on the same 1.92 MSps front end (FDD)
  VERIFIER            LteMVerifier: verified when the LTE cell verifies AND (its MIB passes with
                      schedulingInfoSIB1-BR != 0, OR the PBCH repetition test gives log10 p <= -4)

False alarm: the larger of the LTE cell's own bound (lte_downlink: the PSS 5 ms fold, Erlang tail over every carrier,
template and offset, the SSS as a condition) and the bound of the LTE-M property: 2^-(net integrity bits of the
lte_downlink MIB claim) when the MIB decided, the repetition test's exact Beta(M, 47 M) tail when that decided (the
smaller of the two when both did). On air a 5 MHz cell (PCI 95) whose MIB passes in 2 frames with 21.7 net bits is
verified as LTE-M (log10 Pfa -6.5), not confirmed (needs 24).
The repetition counts only beyond what the same test gives at places without a copy (nacw/core/lte/lte_m.py, phase 19L): in a cell with a
steady line in its middle, or a neighbour's cell in it, every two symbols are alike.
An LTE cell whose MIB says schedulingInfoSIB1-BR = 0 and that shows no PBCH repetition is not LTE-M: not verified
(tests/test_wf_lte_m.py). Uplink LTE-M (6-RB narrowband PUSCH with repetition and narrowband hopping) is not verified
here: on its own it is an LTE uplink (lte_ul), see the W2-B report.

Evidence (phase 5F): "window", as lte_downlink's: the bound is the larger of the cell's PSS-fold window bound and the
LTE-M claim (the MIB claim or the repetition test over every frame of the record), so the result is a statement about
the analysed record. The event is lte_downlink's window event (already placed in the source by its verify) with this
bound as log10_p and the cell's identity.

Sources: TS 36.211 V19.3.0 6.6.4 (PBCH repetition, Table 6.6.4-1), 6.2.7 (narrowbands); TS 36.331 V19.4.0
MasterInformationBlock (schedulingInfoSIB1-BR-r13 INTEGER (0..31), 0 = no SIB1-BR), as decoded by lte_downlink.
"""
from __future__ import annotations

import time
from dataclasses import replace

from ...core import registry
from ...core.backend import to_host
from ...core.extent import NOT_STATED, STRETCH, Extent
from ...core.lte import lte_m as LM
from ...core.types import VerifyResult
from ..base import LOG10_2, Verifier

WAVEFORM_ID = "lte_m"
REPETITION_MAX_LOG10 = -4.0
PARENT = "lte_downlink"


def _parent():
    return registry.verifier(PARENT), registry.demodulator(PARENT)


def frame_starts(res: dict) -> list[int]:
    """Frame starts (1.92 MSps samples) of a cell found by the lte_downlink search (subframe 0 PSS / SSS): its PSS
    positions minus the PSS offset in the frame (TS 36.211 6.11: FDD slot 0 symbol 6, TDD subframe 1 symbol 2)."""
    off = {"FDD": 832, "TDD": 2204}[res["duplex"]]
    return [p - off for k, p in enumerate(res["pss_pos"]) if (k + res["sf0_parity"]) % 2 == 0]


def search(em, cand=None) -> dict:
    """The parent LTE cell (verify + MIB) and the PBCH-repetition statistic of the decoded cell."""
    ver, dem = _parent()
    v = ver.verify(em, cand)
    return _finish(v, (lambda: dem.demod(em, v)) if v.verified else None)


def search_iq(iq, fs: float, fc: float) -> dict:
    """`search` on one band already cut (the lte_downlink band at its rate)."""
    ver, dem = _parent()
    v = ver.verify_iq(iq, fs, fc)
    v.handoff.setdefault("fc_hz", fc)
    v.handoff.setdefault("fs_hz", fs)
    return _finish(v, (lambda: dem.demod_iq(iq, fs, fc, v)) if v.verified else None)


def _finish(v, run_demod) -> dict:
    out = {"lte_verify": v, "lte_demod": None, "repetition": None, "sib1_br": None}
    if run_demod is None:
        return out
    return _finish_with(v, run_demod())


def _finish_with(v, d) -> dict:
    """_finish with the parent's demodulator result already in hand (search_many)."""
    out = {"lte_verify": v, "lte_demod": None, "repetition": None, "sib1_br": None}
    if d is None:
        return out
    out["lte_demod"] = d
    if d.ok:
        out["sib1_br"] = int(d.fields.get("sib1_br_scheduling", 0))
    res = v.handoff.get("_search")
    fe = v.handoff.get("_front_end")
    if res is not None and fe is not None:
        pci = d.fields.get("pci", res.get("pci"))
        cell = next((c for c in res.get("cells", []) if c.get("pci") == pci), None) or res
        if cell.get("duplex") == "FDD" and "sf0_parity" in cell and (d.fields.get("dl_bandwidth_rb") or 25) > 6:
            from ...core.lte import rows as R
            x = fe.x if R.device_engine() else to_host(fe.x)       # phase 8F2: on the device engine the test runs there
            out["repetition"] = LM.repetition_beyond_chance(x, fe.fs, [f for f in frame_starts(cell)], int(cell["pci"]),
                                                              float(cell["cfo_hz"]))
    return out


def search_many(ems, cands) -> list[dict]:
    """search() of many emissions: the parent's verify_many, then its demod_many on the verified ones (both batched
    and remembered on the device engine, phase 8F2), then each emission's LTE-M tests."""
    ver, dem = _parent()
    vs = ver.verify_many(ems, cands)
    need = [k for k, v in enumerate(vs) if v.verified]
    ds: list = [None] * len(ems)
    for k, d in zip(need, dem.demod_many([ems[k] for k in need], [vs[k] for k in need]) if need else []):
        ds[k] = d
    return [_finish_with(v, d) for v, d in zip(vs, ds)]


class LteMVerifier(Verifier):
    """An LTE cell (lte_downlink) whose MIB schedules SIB1-BR or whose PBCH is repeated."""

    waveform_id = WAVEFORM_ID
    name = "LTE-M (eMTC) on an LTE cell: MIB schedulingInfoSIB1-BR, PBCH repetition"
    bandwidth_hz = 1.08e6
    oversample = 1.8
    centre_rule = "grid:100e3"
    min_snr_db = -6.0
    min_duration_s = 0.011
    cost = 3.0
    signature = ("the LTE cell of lte_downlink (PSS / SSS) with its MIB (CRC-16, >= 2 frames) saying schedulingInfoSIB1-BR "
                 "!= 0, or its PBCH repeated per TS 36.211 6.6.4 (coherent correlation of each PBCH symbol with its copies)")
    false_alarm = ("max(LTE cell bound (lte_downlink PSS fold, Erlang tail), LTE-M property bound): the MIB claim's 2^-net "
                   "integrity bits, or the repetition test log10 P(Beta(M, 47 M) > F) <= -4 "
                   "(M original / copy symbol pairs, 48 CRS-free central subcarriers each). Measured: lte_downlink cells with "
                   "schedulingInfoSIB1-BR = 0 and no repetition never verify (tests/test_wf_lte_m.py)")
    sources = ("3GPP TS 36.211 V19.3.0 6.6.4, 6.2.7", "3GPP TS 36.331 V19.4.0 MasterInformationBlock",
               "lte_downlink (PSS / SSS / PBCH, reused through the registry)")

    evidence_form = "window"          # the LTE cell's window (PSS fold) and the record's MIB / repetition claim
    extent = Extent(NOT_STATED, 0.0, "narrowbands inside an LTE carrier: the carrier's own waveform has the band", STRETCH, "a cell sends all the time")

    def bound_events(self, events, search):
        """The window's bound when the window event is in the set, else None (lte_downlink's)."""
        ps = [e.log10_p for e in events if e.window and e.log10_p is not None]
        return min(ps) if ps else None

    @staticmethod
    def window_events(v, log10_p) -> list | None:
        """lte_downlink's window event(s) of the parent result with this waveform's bound (None when it listed none)."""
        if v.events is None:
            return None
        return [replace(e, log10_p=log10_p, kind="window") for e in v.events if e.window][:1]

    def centres(self, em, cand=None):
        return _parent()[0].centres(em, cand)

    def verify(self, em, cand=None):
        t0 = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            r = self.skipped(f"SNR {em.snr_db:.0f} dB")
            r.seconds = time.time() - t0
            return r
        try:
            s = search(em, cand)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            return VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}",
                                seconds=time.time() - t0)
        r = self.judge(s)
        r.seconds = time.time() - t0
        return r

    def verify_many(self, ems, cands=None):
        """verify() of many emissions. Host engine: verify() of each (the reference). Device engine: the parent's
        batched verify_many / demod_many (search_many), then each emission judged as verify() judges it."""
        from ...core.lte import rows as R
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        t0 = time.time()
        out: list = [None] * len(ems)
        go = []
        for i, em in enumerate(ems):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = self.skipped(f"SNR {em.snr_db:.0f} dB")
            else:
                go.append(i)
        res = R.guarded_many(self, "verify_many", len(go),
                             lambda: [self.judge(s) for s in search_many([ems[i] for i in go], [cands[i] for i in go])],
                             lambda k: self.verify(ems[go[k]], cands[go[k]]))
        for i, r in zip(go, res):
            out[i] = r
        dt = (time.time() - t0) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def verify_iq(self, iq, fs, fc):
        return self.judge(search_iq(iq, fs, fc))

    def judge(self, s: dict) -> VerifyResult:
        v, d, rep, sib = s["lte_verify"], s["lte_demod"], s["repetition"], s["sib1_br"]
        handoff = {"_search": s, "fc_hz": v.handoff.get("fc_hz"), "fs_hz": v.handoff.get("fs_hz")}
        if not v.verified:
            r = self.result(None, evidence=f"no LTE cell ({v.evidence[:120]})", handoff=handoff,
                            events=self.window_events(v, None), search=v.search)
            r.attempted = v.attempted
            return r
        meas = {"pci": v.measurements.get("pci"), "lte_log10_pfa": v.log10_pfa}
        if d is not None:
            meas.update({"mib_ok": d.ok, "sib1_br_scheduling": sib, "dl_bandwidth_rb": d.fields.get("dl_bandwidth_rb")})
        if rep is not None:
            meas.update({"pbch_repetition_pairs": rep["pairs"], "pbch_repetition_stat": round(rep["stat"], 4),
                         "pbch_repetition_log10_p": round(rep["log10_p"], 1)})
        by_mib = bool(d is not None and d.ok and sib)
        rep_p = rep.get("beyond_log10_p", rep["log10_p"]) if rep is not None else 0.0        # beyond what places without a copy give (phase 19L)
        by_rep = bool(rep is not None and rep_p <= REPETITION_MAX_LOG10)
        pci = (d.fields.get("pci") if d is not None else None) or v.measurements.get("pci")
        if not (by_mib or by_rep):
            why = (f"LTE cell PCI {pci}: " + ("MIB says schedulingInfoSIB1-BR = 0" if (d is not None and d.ok) else
                                               "MIB not decoded") + (f", PBCH repetition log10 p {rep['log10_p']:.1f}"
                                                                      if rep is not None else ", repetition not tested"))
            return self.result(None, score=v.score, evidence=why, measurements=meas, handoff=handoff,
                               events=self.window_events(v, None), search=v.search)
        ev = (f"LTE-M on LTE PCI {pci}: " + (f"MIB schedulingInfoSIB1-BR {sib}" if by_mib else "")
              + ("; " if by_mib and by_rep else "") + (f"PBCH repeated ({rep['pairs']} symbol pairs, log10 p {rep['log10_p']:.1f})"
                                                       if by_rep else "") + f"; LTE cell log10 Pfa {v.log10_pfa:.1f}")
        # the claim is the weaker of "an LTE cell is there" and "it is LTE-M": the MIB claim's net integrity bits, or the
        # repetition test's tail, whichever decided (the better of the two when both did)
        lte_m_log10 = min(-d.integrity_bits * LOG10_2 if by_mib else 0.0, rep_p if by_rep else 0.0)
        bound = max(v.log10_pfa, lte_m_log10)
        meas["lte_m_log10_p"] = round(lte_m_log10, 1)
        events = self.window_events(v, bound)
        return self.result(self.bound_events(events, v.search) if events else bound, score=v.score,
                           evidence=ev + f"; LTE-M claim log10 p {lte_m_log10:.1f}", measurements=meas, handoff=handoff,
                           events=events, search=v.search)


VERIFIER = LteMVerifier()
