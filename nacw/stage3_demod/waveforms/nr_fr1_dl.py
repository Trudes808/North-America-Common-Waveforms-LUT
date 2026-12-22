"""NR FR1 downlink: the PBCH of every SS/PBCH block -> MIB with its CRC-24C (proof), on top of the verifier's cells.

Stage-3 demodulator. It takes the verifier's grids and cells (stage2_verify/waveforms/nr_fr1_dl.py: PCI, SCS, every
SSB's symbol, subcarrier column and i_SSB') and, without searching again, decodes the PBCH of every SSB of up to
MAX_CELLS cells in one batch (nacw/core/nr/pbch.py):

  * channel from the 144 PBCH DM-RS (TS 38.211 7.4.1.4) with the dominant delay removed before interpolation, MRC,
    QPSK LLRs of the 432 PBCH REs (864 bits, TS 38.211 7.3.3);
  * TS 38.211 7.3.3.1 descrambling with c_init = PCI from c(v 864), v = the SSB index 2 LSBs (L_max 4: i_SSB' mod 4) or
    3 LSBs (L_max 8: i_SSB'), as the DM-RS decided;
  * CRC-aided SC-list polar decoding, L = 8 (nacw.core.fec.polar.decode_pbch, (512, 56), E = 864, CRC-24C);
  * TS 38.212 7.1.2 descrambling (v from the unscrambled 3rd / 2nd SFN LSBs, M = 29, c_init = PCI) and the 7.1.1
    de-interleaving G(j) -> MIB (TS 38.331) + SFN 4 LSBs, half-frame bit, k_SSB MSB.

Integrity: one decode checks the CRC-24C of its L = 8 surviving paths, so a random decode passes with probability
<= 8 x 2^-24. The claim is the largest set of n_ok SSBs (one cell) whose CRC passes AND that agree: same MIB content
(everything but the SFN and the half-frame bit), the half-frame bit equal to the DM-RS one (L_max 4), and SFNs that
advance with the frame timing implied by each SSB's index, symbol and half frame (frame starts 10 ms apart, within
20 us). integrity_bits = 24 n_ok - log2 C(8 n_tried, n_ok), n_tried the SSBs decoded (every cell): >= 2 SSBs needed
(`ok`), e.g. 2 of 10 give 48 - 11.6 = 36.4 bits. The agreement is an extra condition, not counted. A decoded payload
that is all zeros is refused (the all-zero word is a valid codeword of every linear code).

Events (phase 5F): one per SSB of the claim (its CRC-24C passed and it agrees with the others): its 4 symbols and
240 subcarriers (absolute frequency), bits 24, identity the cell (PCI, NID1, NID2); `ssb_check` turns any subset
into (24 n - log2 C(8 n_tried, n), n >= 2, False) with the SSBs decoded in the whole search (search["tried"] = 8 x
n_tried, the list paths checked).

Payload: the MIB is broadcast in the clear (CLEAR when decoded); there is no encryption indicator at the PHY (user data
is ciphered at PDCP, not reached). k_SSB > 23 says the cell has no CORESET#0 / SIB1 (typical of NSA cells). Depth:
D1 SSB identity, D4 MIB decoded. Sources: TS 38.211 V19.5.0 7.3.3, 7.4.1.4, 7.4.3; TS 38.212 V19.4.0 7.1 (local
text); TS 38.213 V19.5.0 4.1; srsRAN_4G pbch_nr.c (scrambling and payload packing, second source).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.events import span_event
from ...core.nr import pbch as P
from ...core.nr import ssb as S
from ...core.types import DemodResult, OutOfSpan, Payload
from ...stage2_verify.waveforms import nr_fr1_dl as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MAX_CELLS = s2.MAX_CELLS
MIN_SSB_OK = 2
MAX_SSB_PER_CELL = 24
FRAME_TOL_S = 20e-6


def _frame_start(ssb: dict, hrf: int) -> float:
    """Start time (s, record time) of the radio frame of an SSB: its PSS symbol minus the symbol offset its index
    names (TS 38.213 4.1) minus 5 ms for the second half frame."""
    first = S.ssb_first_symbols(ssb["case"], ssb["l_max"])
    fs_ref = 2048 * ssb["scs"]
    off = float(S.symbol_offset(first[ssb["ssb_index"]], ssb["scs"], fs_ref)) / fs_ref
    return ssb["t_s"] - off - 5e-3 * hrf


def decode_cells(fe, res: dict) -> dict:
    """PBCH of every SSB of the verified cells of one emission row: `decode_rows` for one row."""
    return decode_rows(fe, [res])[0]


def decode_rows(fe, res_list: list) -> list[dict]:
    """PBCH of every SSB of the verified cells of every emission row of a batched front end, in ONE LLR / polar batch;
    per row: the decodes, the agreement groups and the claim."""
    return decode_pairs([(fe, res) for res in res_list])


def decode_pairs(pairs: list) -> list[dict]:
    """decode_rows over (front end, search row) pairs from any number of batched front ends (phase 8F2: the verified
    rows of a whole verify_many call): the SSB REs gathered per (front end, grid), then ONE LLR / descrambling / polar
    batch for all of them; per pair: the decodes, the agreement groups and the claim (each from its own SSBs)."""
    todo = []
    for ri, (fe, res) in enumerate(pairs):
        for ci, c in enumerate(res["cells"][:MAX_CELLS]):
            for s in sorted(c["ssbs"], key=lambda d: d["log10_p"])[:MAX_SSB_PER_CELL]:
                todo.append((ri, ci, s))
    outs = [{"n_tried": sum(1 for t in todo if t[0] == ri), "decoded": [], "cells": [], "group": [], "group_cell": -1}
            for ri in range(len(pairs))]
    if not todo:
        return outs
    # SSB REs from each SSB's own grid, one gather per (front end, grid)
    fes: dict = {}
    for ri, (fe, _) in enumerate(pairs):
        fes.setdefault(id(fe), fe)
    xp = xp_of(next(iter(fes.values())).grids[0].Y)
    Ys, order = [], []
    for fid, fe in fes.items():
        for gi, g in enumerate(fe.grids):
            items = [(i, s) for i, (ri, ci, s) in enumerate(todo) if s["grid"] == gi and id(pairs[ri][0]) == fid]
            if not items:
                continue
            rows = xp.asarray(np.array([s["row"] for _, s in items]))
            syms = xp.asarray(np.array([s["sym"] for _, s in items]))
            c0 = xp.asarray(np.array([s["k0"] - S.K_SSB_PSS for _, s in items]))
            l = xp.arange(4)
            k = xp.arange(S.SSB_SC)
            Y = g.Y[rows[:, None, None], syms[:, None, None] + l[None, :, None], c0[:, None, None] + k[None, None, :]]
            Ys.append(Y)
            order += [i for i, _ in items]
    Y = xp.concatenate(Ys, axis=0) if len(Ys) > 1 else Ys[0]
    ss = [todo[i][2] for i in order]
    pci = np.array([s["pci"] for s in ss])
    ibar = np.array([s["ibar"] for s in ss])
    lsb = np.array([(s["ibar"] & 3) if s["l_max"] == 4 else (s["ibar"] & 7) for s in ss])
    llr, _ = P.pbch_llr(Y, pci, ibar)
    llr = P.descramble_llr(llr, pci, lsb)
    dec = P.polar_decode_batch(llr)
    bits, ok = np.asarray(dec.bits), np.asarray(dec.ok)
    for j, i in enumerate(order):
        ri, ci, s = todo[i]
        rec = {"cell": ci, "pci": s["pci"], "ssb_index": s["ssb_index"], "ibar": s["ibar"], "t_s": s["t_s"], "crc": bool(ok[j]),
               "t1_s": s.get("t1_s", s["t_s"]), "f_ssb_hz": s.get("f_ssb_hz", 0.0), "scs": s.get("scs", 30e3)}
        if ok[j] and bits[j].any():
            abar = P.payload_abar(bits[j], s["pci"])
            m = P.mib_fields(abar, s["l_max"])
            hrf = m["half_frame"]
            rec.update({"mib": m, "hrf": hrf, "hrf_agrees": (s["hrf"] < 0 or s["hrf"] == hrf),
                        "frame_start_s": _frame_start(s, hrf)})
        elif ok[j]:
            rec["crc"] = False
            rec["refused"] = "all-zero payload"
        outs[ri]["decoded"].append(rec)
    for ri, (_, res) in enumerate(pairs):
        _claim(outs[ri], res["cells"][:MAX_CELLS])
    return outs


def _claim(out: dict, cells: list) -> None:
    """Agreement groups per cell (same MIB content, half frame agreeing with the DM-RS, SFN advancing with the frame
    timing); the largest group of any cell is the claim."""
    best_group, best_ci = [], -1
    for ci, c in enumerate(cells):
        recs = [r for r in out["decoded"] if r["cell"] == ci and r["crc"] and r.get("hrf_agrees")]
        groups: dict = {}
        if recs:
            recs.sort(key=lambda r: r["frame_start_s"])
            for r in recs:
                placed = False
                for key, members in groups.items():
                    a = members[0]
                    kf = round((r["frame_start_s"] - a["frame_start_s"]) / 0.01)
                    resid = r["frame_start_s"] - a["frame_start_s"] - 0.01 * kf
                    if (abs(resid) < FRAME_TOL_S and P.content_key(r["mib"]) == P.content_key(a["mib"])
                            and (r["mib"]["sfn"] - a["mib"]["sfn"] - kf) % 1024 == 0):
                        members.append(r)
                        placed = True
                        break
                if not placed:
                    groups[len(groups)] = [r]
        g = max(groups.values(), key=len) if groups else []
        info = {"pci": c["pci"], "scs_hz": c["scs_hz"], "case": c["case"], "l_max": c["l_max"],
                "ssb_indices": c.get("ssb_indices"), "ssb_period_ms": c.get("ssb_period_ms"),
                "n_ssb_decoded": sum(1 for r in out["decoded"] if r["cell"] == ci),
                "crc_pass": sum(1 for r in out["decoded"] if r["cell"] == ci and r["crc"]), "n_agree": len(g),
                "log10_pfa": round(c["log10_pfa"], 1), "f_ssb_hz": c["f_ssb_hz"]}
        if g:
            a = g[0]
            info.update({"sfn": a["mib"]["sfn"], "frame_start_s": round(a["frame_start_s"], 6), "mib_hex": a["mib"]["mib_hex"],
                         "k_ssb": a["mib"]["k_ssb"], "cell_barred": a["mib"]["cell_barred"]})
        out["cells"].append(info)
        if len(g) > len(best_group):
            best_group, best_ci = g, ci
    out["group"], out["group_cell"] = best_group, best_ci


def ssb_check(events, search: dict) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of agreeing SSB decodes (24 check bits each) netted with the list paths of
    every SSB decoded in the whole search (search["tried"] = POLAR_L x SSBs decoded): 24 n - log2 C(tried, n), ok with
    >= MIN_SSB_OK. The whole result and a track's own subset both come from here."""
    n = len(events)
    if not n:
        return 0.0, False, False
    return integrity_bits(sum(float(e.bits) for e in events), max(int(search.get("tried", n)), n), n), n >= MIN_SSB_OK, False


def ssb_events(group: list, cell: dict, fc: float) -> list:
    """One Event per SSB of the claim (times relative to the cut, absolute frequencies), 24 bits each."""
    idn = {"pci": int(cell["pci"]), "nid1": int(cell["nid1"]), "nid2": int(cell["nid2"])}
    return [span_event(r["t_s"], r["t1_s"], fc + r["f_ssb_hz"], S.SSB_SC * r["scs"], "SSB", bits=24.0, identity=dict(idn))
            for r in group]


def decode_nr(iq, fs: float, fc: float, handoff: dict | None = None, band_hz: float | None = None) -> DemodResult:
    """SSB cells (from the verifier's handoff or a fresh stage-2 search) and the MIB of every SSB."""
    t0 = time.time()
    if handoff is not None and "_search" in handoff and "_front_end" in handoff:
        fe, res = handoff["_front_end"], handoff["_search"]
    else:
        fe = s2.front_end(iq, fs, fc, band_hz)
        res = s2.search(fe)[0]
    d = demod_result(res, fc, decode_cells(fe, res) if res["cells"] else None)
    d.seconds = time.time() - t0
    return d


def demod_result(res: dict, fc: float, r: dict | None) -> DemodResult:
    """The DemodResult of one search row and its decodes (decode_pairs' entry for it; None when no cell verified)."""
    d = DemodResult(WAVEFORM_ID)
    if not res["cells"]:
        b = res["best"]
        d.evidence = ("no NR cell verified" + (f" (best PCI {b['pci']}, log10 Pfa {b['log10_pfa']:.1f})" if b else ""))
        return d
    c0 = res["cells"][0]
    d.depth = "D1"
    d.variant = "NR_TDD_30kHz" if (c0["scs_hz"] == 30e3 and c0["case"] == "C") else ("NR_FDD_15kHz" if c0["scs_hz"] == 15e3 else "NR_30kHz")
    d.encryption = "not read (MIB not decoded)"
    d.n_tried = r["n_tried"]
    g, gci = r["group"], r["group_cell"]
    cell = res["cells"][gci] if g else c0
    f_abs = fc + cell["f_ssb_hz"]
    gs, dg = s2.gscn(f_abs)
    d.fields = {"pci": cell["pci"], "nid1": cell["nid1"], "nid2": cell["nid2"], "scs_hz": cell["scs_hz"],
                "ssb_case": cell["case"], "l_max": cell["l_max"], "ssb_centre_hz": round(f_abs, 1), "gscn": gs,
                "gscn_offset_hz": round(dg, 1), "ssb_period_ms": cell.get("ssb_period_ms"),
                "half_subcarrier_ssb": cell["half_shift"], "pbch_decoded": r["n_tried"],
                "pbch_crc_pass": sum(1 for x in r["decoded"] if x["crc"]), "cells": r["cells"]}
    d.n_ok = len(g)
    d.events = ssb_events(g, cell, fc)
    d.search = {"tried": P.POLAR_L * max(r["n_tried"], 1), "ssbs_decoded": r["n_tried"]}
    if g:
        a = g[0]
        d.fields.update(a["mib"])
        d.fields.update({"frame_start_s": round(a["frame_start_s"], 6), "sfn": a["mib"]["sfn"],
                         "ssb_indices": sorted({x["ssb_index"] for x in g}), "n_ssb_agree": len(g)})
        d.integrity_bits = ssb_check(d.events, d.search)[0]
    d.ok = ssb_check(d.events, d.search)[1]
    if d.ok:
        mf = d.fields
        d.depth = "D4"
        d.payload = Payload.CLEAR
        d.encryption = "none at PHY: the MIB is broadcast (user data is ciphered at PDCP, not reached)"
        d.evidence = (f"NR PCI {mf['pci']} ({mf['scs_hz'] / 1e3:.0f} kHz, case {mf['ssb_case']}): PBCH CRC-24C passes in "
                      f"{len(g)} SSBs that agree (indices {mf['ssb_indices']}, SFN {mf['sfn']}), k_SSB {mf['k_ssb']}, "
                      f"pdcch-ConfigSIB1 {mf['pdcch_config_sib1']}, {'barred' if mf['cell_barred'] else 'not barred'}, "
                      f"{d.integrity_bits:.1f} integrity bits"
                      + (f"; cells {[c['pci'] for c in r['cells']]}" if len(r["cells"]) > 1 else ""))
    else:
        d.evidence = (f"NR PCI {cell['pci']} from SSS / DM-RS; PBCH CRC passes {d.fields['pbch_crc_pass']} of "
                      f"{r['n_tried']} decodes, {len(g)} agreeing (needs {MIN_SSB_OK})")
    return d


class NrFr1Dl(Demodulator):
    """PBCH / MIB of the SS/PBCH blocks of an NR carrier (cells from the SSB verifier)."""

    waveform_id = WAVEFORM_ID
    name = "NR FR1 downlink (SS/PBCH block, PBCH MIB)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = "box"
    min_snr_db = s2.VERIFIER.min_snr_db
    cost = 4.0
    integrity = ("PBCH CRC-24C (polar (512, 56), list 8) in >= 2 SSBs of one cell that agree on the MIB and on SFN / frame "
                 "timing: 24 n_ok - log2 C(8 n_tried, n_ok) bits")
    open_fields = ("pci", "nid1", "nid2", "scs_hz", "ssb_case", "l_max", "ssb_indices", "ssb_period_ms", "ssb_centre_hz", "gscn",
                   "sfn", "half_frame", "scs_common", "k_ssb", "dmrs_type_a_position", "pdcch_config_sib1", "coreset0_index",
                   "search_space0_index", "cell_barred", "intra_freq_reselection", "frame_start_s", "cells")
    encryption = "none at PHY: the MIB is broadcast in the clear (user data is ciphered at PDCP, not reached; no PHY indicator)"
    sources = ("3GPP TS 38.211 V19.5.0 7.3.3, 7.4.1.4, 7.4.3", "3GPP TS 38.212 V19.4.0 7.1, 5.3.1", "3GPP TS 38.213 V19.5.0 4.1",
               "3GPP TS 38.331 MIB (layout as in the catalog record nr_fr1_dl and srsRAN_4G)", "srsRAN_4G pbch_nr.c (second source)")
    evidence_form = "events"          # one event per agreeing SSB decode (CRC-24C, 24 bits)
    min_checks = MIN_SSB_OK

    def check_events(self, events, search):
        """ssb_check: 24 n - log2 C(8 n_tried, n) with the whole search's decodes, ok with >= 2 SSBs."""
        return ssb_check(events, search)

    # phase 8F2: native batched stage 3 (device engine): the verified rows of many emissions decoded from their
    # verifier's front ends in ONE LLR / polar batch (decode_pairs); a row without a usable handoff searches alone.
    rows_native = True

    def demod_iq(self, iq, fs, fc, ver=None, band_hz=None):
        return decode_nr(iq, fs, fc, handoff=usable_handoff(ver, fc, fs), band_hz=band_hz)

    def demod(self, em, ver=None):
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)",
                               seconds=time.time() - t_start)
        try:
            iq, fs, fc, band, ts = s2.cut_placed(em)
        except OutOfSpan as ex:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped ({str(ex)[:80]})")
        try:
            r = self.demod_iq(iq, fs, fc, ver, band_hz=band)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        return self._finish(r, iq, fs, fc, ts, t_start)

    def _finish(self, r, iq, fs, fc, ts, t_start):
        r.attempted = True
        r.fields.setdefault("fc_hz", fc)
        self.place(r, fc, ts, len(iq), fs)
        r.seconds = time.time() - t_start
        return r

    def row_result(self, x, fs, row):
        """demod_iq on one row with the band it was cut with (demod()'s call)."""
        try:
            return self.demod_iq(x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row.fc, row.ver,
                                 band_hz=s2.VERIFIER._row_band(row))
        except Exception as ex:  # noqa: BLE001
            return self.error_result(ex)

    def demod_rows(self, X, fs, rows):
        """Stage 3 on rows (native): every row whose verify result hands over its front end and search is decoded in
        one decode_pairs batch with the others; the rest as demod_iq (a fresh search). Each equals demod_iq alone."""
        out: list = [None] * len(rows)
        batch = []
        for i, row in enumerate(rows):
            h = usable_handoff(row.ver, row.fc, fs)
            if h is not None and "_search" in h and "_front_end" in h:
                batch.append((i, h))
            else:
                out[i] = self.row_result(X[i], fs, row)
        if batch:
            todo = [(h["_front_end"], h["_search"]) for _, h in batch]
            dec = decode_pairs([p for p in todo if p[1]["cells"]])
            it = iter(dec)
            for (i, h), (fe, res) in zip(batch, todo):
                out[i] = demod_result(res, rows[i].fc, next(it) if res["cells"] else None)
        return out

    def demod_many(self, ems, vers=None):
        """demod() of many emissions: host engine, demod() of each; device engine, every emission's cut (cached by its
        verify) through run_rows (native demod_rows), each result finished as demod() finishes it."""
        from ...core.lte import rows as R
        from ...core.types import StageRow
        vers = list(vers) if vers is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.demod(em, v) for em, v in zip(ems, vers)]
        return R.guarded_many(self, "demod_many", len(ems), lambda: self._demod_many_device(ems, vers),
                              lambda i: self.demod(ems[i], vers[i]))

    def _demod_many_device(self, ems, vers):
        from ...core.lte import rows as R
        from ...core.types import StageRow
        t_start = time.time()
        out: list = [None] * len(ems)
        cut = []
        for i, (em, ver) in enumerate(zip(ems, vers)):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
                continue
            try:
                iq, fs, fc, band, ts = s2.cut_placed(em)
            except OutOfSpan as ex:
                out[i] = DemodResult(self.waveform_id, attempted=False, evidence=f"skipped ({str(ex)[:80]})")
                continue
            cut.append((i, em, ver, iq, fs, fc, ts))
        for grp in R.groups([float(c[4]) for c in cut]):
            sel = [cut[j] for j in grp]
            fs = sel[0][4]
            res = self.run_rows([c[3] for c in sel], fs, [StageRow(c[1], c[5], float(c[6]), len(c[3]), ver=c[2]) for c in sel])
            for (i, em, ver, iq, fs, fc, ts), r in zip(sel, res):
                out[i] = self._finish(r, iq, fs, fc, ts, t_start)
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out


DEMODULATOR = NrFr1Dl()
