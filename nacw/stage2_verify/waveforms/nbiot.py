"""NB-IoT downlink anchor carrier (LTE Cat-NB1 / NB2, in-band, guard-band beside an LTE carrier, or standalone),
signature: the NPSS in subframe 5 of every frame (an 11-subcarrier Zadoff-Chu root 5 over symbols 3..13 under a fixed
cover code) and the NSSS in subframe 9 of every even frame (cell-specific: 504 PCIs x 4 frame shifts).

Stage-2 verifier; the receive chain is nacw/core/lte/nbiot.py (receive_batch), batched over rows on NumPy or CuPy, with
one transfer of 15 numbers per row at the end:

  resample to the LTE rate 1.92 MSps x 2^j nearest the cut's rate; symbol timing from the cyclic prefixes folded modulo
  one subframe and the carrier offset modulo 15 kHz from their phase; in every symbol slot of every frame and at every
  subcarrier the NPSS correlation q = |sum_n X(k+n) D*(n)|^2 / sum_n |X(k+n)|^2 summed over the F frames; the best
  (subframe start j, subcarrier k) of median-over-the-11-NPSS-symbols / the same at the 9 other subframe starts; the grid
  re-aligned to that subframe; the per-symbol phase rate f_r of an off-centre anchor searched on the NPSS (100 Hz grid
  over one period) and removed; the NSSS correlation against 504 PCIs x 4 theta_f x 2 frame parities.

Bound: three tests, each with its own null; the result is verified when all three are below 1e-4 and log10 Pfa is the
largest (weakest) of them:

  NPSS, noise   each q is 11 Beta(1, 10) on noise (mean 1), dominated in convex order by a unit exponential, so a symbol's
                sum over F frames is bounded by the Gamma(F) tail; the median of 11 independent symbols reaches m only when
                6 do: log10 Pfa = log10 C(11, 6) + 6 log10 P(Gamma(F) >= F r) + log10(140 NF), r = median / null
  NPSS, coherent  the 121 NPSS REs of a frame against the whole template (cover code and per-symbol phase included): the
                fraction of the frame's energy along it is Beta(1, 120) for a direction unrelated to the template, and an
                LTE carrier's content repeats every frame (CRS, PBCH), so the frames are not taken as independent: the
                mean fraction c over frames is bounded as ONE draw: log10 Pfa = 120 log10(1 - c) + log10(G 140 NF), G the
                f_r grid
  NSSS          the same for the 132 NSSS REs of each even frame: mean fraction s of the best of 4032 hypotheses,
                log10 Pfa = 131 log10(1 - s) + log10 4032

The first alone would verify LTE carriers: their frame-periodic content lifts every frame's q a little, and summed over
100 frames that looks like signal (measured on the 734-744 MHz carrier of the OTA 700 MHz look: NPSS ratio 1.24, noise
bound -5.4; coherent fraction 0.016, NSSS fraction 0.015, both bounds 0). Measured on the three 700 MHz looks with the
anchor: coherent fraction 0.77-0.98, NSSS fraction 0.55-0.58 (bounds below -40).

Measured: PCI, the three statistics and bounds, the anchor's centre frequency, the per-symbol phase rate, n_f mod 8 of
the first analysed frame (from theta_f) for stage 3.

Sources: 3GPP TS 36.211 10.2.7.1 / 10.2.7.2 (NPSS, NSSS) as summarised in the catalog record nbiot; srsRAN_4G
lib/src/phy/sync/npss.c, nsss.c and the b_q table of lib/include/srsran/phy/sync/nsss.h (TS 36.211 Table 10.2.7.2.1-1).
On air: the guard-band anchor above the 746-756 MHz LTE carrier (755.597 MHz, PCI 319) in three 700 MHz looks.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...core.extent import STANDARD, STRETCH, Extent
from ...core.lte import nbiot as nb
from ...core.types import OutOfSpan, VerifyResult
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_gamma_tail

WAVEFORM_ID = "nbiot"
MIN_FRAMES = 4
MAX_FRAMES = 100                  # 1 s: the anchor is always on, a longer record adds nothing a verifier needs
CUT_MAX_HZ = 20e6
LOG10_C11_6 = math.log10(math.comb(11, 6))


def cut_width(em) -> float:
    """The band cut around the box: the box plus 2 MHz (a guard-band anchor sits at the edge of the LTE carrier the
    detector boxed), at most 20 MHz and what the source holds."""
    return float(min(CUT_MAX_HZ, max(1.0e6, em.bw + 2.0e6), 0.95 * em.source.rate))


def bounds(row: np.ndarray, nf: int, fs_z: float) -> dict:
    """The three log10 bounds (module docstring) of one row of receive_batch's output."""
    med, null, _, _, _, _, _, coh, _, nsb, _, _, _, nfr, F = (float(v) for v in row)
    F = int(F)
    r = med / max(null, 1e-9)
    lp_npss = min(0.0, LOG10_C11_6 + 6 * log10_gamma_tail(F, F * r) + math.log10(140 * nf))
    st, _, _ = nb.subframe_layout(nf)
    period = fs_z / math.gcd(*[int(v) for v in np.diff(st)], int(round(fs_z * 1e-3)))
    G = math.ceil(period / nb.ROT_STEP_HZ)
    c = min(max(coh, 0.0), 1.0 - 1e-12)
    lp_coh = min(0.0, 120 * math.log10(1.0 - c) + math.log10(G * 140 * nf))
    s = min(max(nsb / max(nfr * 132.0, 1.0), 0.0), 1.0 - 1e-12)
    lp_nsss = min(0.0, 131 * math.log10(1.0 - s) + math.log10(nb.NSSS_HYPS))
    return {"ratio": r, "coh": c, "nsss_frac": s, "lp_npss": lp_npss, "lp_coh": lp_coh, "lp_nsss": lp_nsss}


def search(x, fs: float, n_valid=None):
    """Stage 2 on rows x (R, N) at fs (one row: a batch of one): receive_batch (core) and the bounds. Returns (per-row
    dicts, device state). The demodulator calls it through this module when no verifier result is handed over."""
    h, st = nb.receive_batch(x, fs, n_valid, MAX_FRAMES)
    out = []
    for row in h:
        F = int(row[14])
        if F < MIN_FRAMES:
            out.append({"frames": F})
            continue
        d = bounds(row, st["NF"], st["fs_z"])             # NF, fs_z: the same in every part (one input rate)
        hyp = int(row[11])
        par, t0 = hyp // 4, hyp % 4
        k = int(row[3])
        d.update({"frames": F, "pci": int(row[12]), "parity": par, "theta0": t0,
                  "nf8_first": (2 * t0 - par + 1) % 8,              # n_f mod 8 of frame 0's NPBCH subframe
                  "f_centre_hz": (k + 5.5 - st["NF"] / 2) * nb.DF + float(row[4]), "f_r_hz": float(row[6]),
                  "o": int(row[5]), "coh0": float(row[8])})
        out.append(d)
    return out, st


search_batch = search


class NbiotVerifier(Verifier):
    """NB-IoT anchor carrier: NPSS over the frames (non-coherent and coherent), NSSS cell identity."""

    waveform_id = WAVEFORM_ID
    name = "NB-IoT downlink anchor carrier (NPSS / NSSS)"
    bandwidth_hz = 2e6                      # nominal: verify cuts the box + 2 MHz (cut_width)
    oversample = 1.0
    centre_rule = "box"
    min_snr_db = -10.0
    min_duration_s = 0.06
    cost = 3.0
    signature = ("NPSS: 11-subcarrier Zadoff-Chu root 5 under its cover code over symbols 3..13 of one subframe in every "
                 "10 ms frame, non-coherent over symbols and frames then coherent over the 121 REs after the anchor's "
                 "per-symbol phase; NSSS: 132-RE sequence of one of 504 PCIs x 4 theta_f in every second frame, 4 "
                 "subframes after the NPSS")
    false_alarm = ("the largest of: NPSS on noise, log10 C(11,6) + 6 log10 P(Gamma(F) >= F r) + log10(140 NF) (r: median "
                   "over the 11 symbols / the same in the other subframes); NPSS coherent, 120 log10(1 - c) + log10(G 140 "
                   "NF) (c: mean fraction of a frame's energy along the template, one draw: LTE content repeats every "
                   "frame); NSSS, 131 log10(1 - s) + log10 4032. Measured: LTE carriers without an anchor, NPSS ratio up "
                   "to 1.24 (its noise bound alone -5.4) with c and s <= 0.016 (bounds 0)")
    sources = ("3GPP TS 36.211 10.2.7 (NPSS, NSSS), catalog record nbiot", "srsRAN_4G npss.c, nsss.c, nsss.h (b_q table)")
    evidence_form = "window"                # the anchor is always on: the folds are statements about the whole record
    extent = Extent(STANDARD, 180e3, "one resource block (3GPP TS 36.101, 5.6F)", STRETCH, "an anchor sends all the time")
    occupied_hz = 180e3

    # phase 8F2: native rows (device engine). A row is one emission's cut (the box + 2 MHz over its window); each row is
    # analysed over its own frames (nb.receive_batch). Rows per call: ONE, measured on the 700 MHz capture's cuts (1 s
    # at 3.9 MSps, warm pool): 18.9 ms per row alone, 19.4 / 22.7 / 24.8 / 26.2 ms per row at 2 / 4 / 8 / 16 rows a
    # call (memory-bound: 7.9 x the row's bytes held per row).
    rows_native = True
    max_rows = 1
    row_bytes_factor = 8.0

    def verify(self, em, cand=None):
        t0 = time.time()
        bw = cut_width(em)
        try:
            iq, fs, ts = em.extract_cached(em.fc, bw, 1.0, min_s=self.min_duration_s)
        except OutOfSpan:
            r = self.skipped("box not inside the source")
            r.seconds = time.time() - t0
            return r
        try:
            r = self.verify_iq(iq, fs, em.fc)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        return self._finish(r, em, iq, fs, ts, bw, t0)

    def _finish(self, r, em, iq, fs, ts, bw, t0):
        r.attempted = True
        r.handoff.setdefault("fc_hz", em.fc)
        r.handoff.setdefault("fs_hz", fs)
        r.handoff["cut_hz"] = bw
        self.place(r, em.fc, float(ts or 0.0), len(iq), fs)
        r.seconds = time.time() - t0
        return r

    def est_cut_bytes(self, em) -> int:
        """Device bytes of one emission's cut (the grouped ladder's chunks): the box + 2 MHz over the window."""
        from ...core.channelizer import decimation
        rate = float(getattr(em.source, "rate", 0.0) or 0.0)
        if rate <= 0:
            return 0
        dur = (em.t1 - em.t0) if em.t1 is not None else float(getattr(em.source, "duration", 0.0) or 0.0)
        return int(dur * rate / decimation(rate, cut_width(em), 1.0)) * 8

    def verify_many(self, ems, cands=None):
        """verify() of many emissions: host engine, verify() of each; device engine, the cuts through run_rows (native
        verify_rows), each result finished as verify() finishes it."""
        from ...core.lte import rows as R
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return R.guarded_many(self, "verify_many", len(ems), lambda: self._verify_many_device(ems),
                              lambda i: self.verify(ems[i], cands[i]))

    def _verify_many_device(self, ems):
        from ...core.lte import rows as R
        from ...core.types import StageRow
        t0 = time.time()
        out: list = [None] * len(ems)
        cut = []
        for i, em in enumerate(ems):
            bw = cut_width(em)
            try:
                iq, fs, ts = em.extract_cached(em.fc, bw, 1.0, min_s=self.min_duration_s)
            except OutOfSpan:
                out[i] = self.skipped("box not inside the source")
                continue
            cut.append((i, em, iq, float(fs), ts, bw))
        for grp in R.groups([c[3] for c in cut]):
            sel = [cut[j] for j in grp]
            res = self.run_rows([c[2] for c in sel], sel[0][3], [StageRow(c[1], c[1].fc, float(c[4] or 0.0), len(c[2])) for c in sel])
            for (i, em, iq, fs, ts, bw), r in zip(sel, res):
                out[i] = self._finish(r, em, iq, fs, ts, bw, t0)
        dt = (time.time() - t0) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def verify_rows(self, X, fs, rows):
        """verify_batch over the rows (each row over its own frames: equal to verify_iq on the row alone)."""
        from ...core.backend import xp_of
        n = [int(r.n_valid or len(X[i])) for i, r in enumerate(rows)]
        xp = xp_of(X[0])
        if len(set(n)) == 1:
            Xb = xp.stack([X[i][: n[0]] for i in range(len(rows))]) if len(rows) > 1 else X[0][: n[0]][None, :]
        else:
            Xb = xp.zeros((len(rows), max(n)), dtype=xp.complex64)
            for i in range(len(rows)):
                Xb[i, : n[i]] = X[i][: n[i]]
        return self.verify_batch(Xb, fs, [r.fc for r in rows], n_valid=n)

    def verify_iq(self, iq, fs, fc):
        return self.verify_batch(iq, fs, [fc])[0]

    def verify_batch(self, x, fs: float, fcs, n_valid=None) -> list:
        """Batched stage 2: rows x (R, N) at fs (NumPy or CuPy), carriers fcs (R,), valid lengths n_valid (R,). Every
        row is analysed over its own frames (nb.receive_batch: rows of one length share a batch), so a row's result is
        the one it gives alone. One VerifyResult per row; a row's handoff holds the device state of its batch (`_state`)
        and its row in it (`_row`)."""
        x2 = x if x.ndim == 2 else x[None, :]
        res, st = search(x2, fs, n_valid)
        fcs = np.broadcast_to(np.asarray(fcs, dtype=np.float64), (x2.shape[0],))
        parts = st.get("parts") or [(np.arange(x2.shape[0]), st)]
        return [self._result_of(res[i], parts[int(st["part"][i])][1] if "part" in st else st,
                                int(st["index"][i]) if "index" in st else i, float(fcs[i])) for i in range(x2.shape[0])]

    def _result_of(self, r: dict, st: dict, i: int, fc: float) -> VerifyResult:
        F = r.get("frames", 0)
        if F < MIN_FRAMES:
            return self.result(None, evidence=f"record of {F} whole frames, the NPSS needs {MIN_FRAMES}",
                               search={"window_s": 0.0})
        fs_z, SF = st["fs_z"], st["SF"]
        w0, w1 = r["o"] / fs_z, (r["o"] + F * 10 * SF) / fs_z
        size = {"window_s": w1 - w0}
        lp = max(r["lp_npss"], r["lp_coh"], r["lp_nsss"])
        f_c = fc + r["f_centre_hz"]
        meas = {"pci": r["pci"], "npss_ratio": round(r["ratio"], 3), "npss_coherent": round(r["coh"], 3),
                "nsss_fraction": round(r["nsss_frac"], 3), "npss_log10_pfa": round(r["lp_npss"], 1),
                "coherent_log10_pfa": round(r["lp_coh"], 1), "nsss_log10_pfa": round(r["lp_nsss"], 1),
                "anchor_centre_hz": round(f_c), "anchor_offset_hz": round(r["f_centre_hz"]),
                "symbol_phase_rate_hz": round(r["f_r_hz"]), "frames": F}
        handoff = {"_state": st, "_row": i, "pci": r["pci"], "nf8_first": r["nf8_first"], "frames": F,
                   "anchor_centre_hz": f_c, "window_s": (w0, w1)}
        ev = (f"NB-IoT NPSS median {r['ratio']:.2f} x the other subframes over {F} frames (noise log10 Pfa "
              f"{r['lp_npss']:.1f}), coherent fraction {r['coh']:.2f} (log10 Pfa {r['lp_coh']:.1f}), NSSS PCI {r['pci']} "
              f"fraction {r['nsss_frac']:.2f} (log10 Pfa {r['lp_nsss']:.1f}); anchor at {f_c / 1e6:.4f} MHz")
        events = [self.window_event(f_c, w0, w1, log10_p=lp, identity={"pci": int(r["pci"])})]
        return self.result(lp, score=float(r["ratio"]), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=size)


VERIFIER = NbiotVerifier()
