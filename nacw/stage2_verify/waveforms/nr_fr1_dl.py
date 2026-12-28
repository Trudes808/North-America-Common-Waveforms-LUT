"""NR FR1 downlink, signature: SS/PBCH blocks (PSS, SSS, PBCH DM-RS) on the OFDM grid of the carrier, repeated.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions; the search itself is nacw/core/nr/ssb.py):

  cut(em)             the detector box (at least SSB_MIN_BAND_HZ wide) over the first MAX_RECORD_S of the emission
  front_end(iq, fs)   per SCS hypothesis (30 kHz above 3 GHz; 15 and 30 kHz below): Fourier resampling to nfft x SCS,
                      CP timing and fractional carrier offset of the 0.5 ms CP pattern, the FFT of every symbol; two
                      timing hypotheses (the box's dominant transmitter, and the best CP-metric peak of another timing
                      family: on air an NR cell beside an unsynchronised LTE carrier was missed without it); at 30 kHz
                      each also shifted by 15 kHz (an SSB half a subcarrier off the carrier grid, k_SSB odd)
  search(fe)          the 64 strongest PSS hypotheses of every grid (any symbol, any subcarrier position, 3 N_ID2),
                      each refined: PSS channel-window fraction, SSS (336 N_ID1) and PBCH DM-RS (8 i_SSB') coherent
                      with the PSS channel; SSBs grouped by PCI (duplicates within 2 subcarriers of one symbol
                      merged); per cell the SSB indices, half-frame bits (L_max 4), times, burst period, frame timing
                      consistency and the search-wide false-alarm bound
  VERIFIER            NrFr1DlVerifier: verified when the best cell's bound is <= 1e-4 and it holds >= 2 SSBs

False alarm. The PSS only DETECTS: it selects K_MAX candidates (symbol, column, N_ID2) per grid out of every symbol x
subcarrier position x 3 N_ID2 (the PSS is not counted in the bound: its m-sequences are cyclic shifts of one another by
43, so a real PSS correlates with the other two N_ID2 43 or 86 subcarriers away, and other structured signals may
correlate with it too). The evidence of one candidate SSB is the SSS and the PBCH DM-RS, tested coherently with the
channel phase measured on its PSS (nacw/core/nr/ssb.py): p_sss = 336 (1 - c_sss)^126 and p_dmrs = 8 P(Beta(2, 60) > F_dmrs) (the two
DM-RS symbols added in energy: the gNB restarts the carrier phase every symbol, TS 38.211 5.4),
exact tails under circular Gaussian noise for any fixed unit-modulus weights (the N_ID1 and i_SSB' searches included;
the SSS and DM-RS REs are disjoint from the PSS symbol that set the weights), combined as the product of two
independent p-values: p = t (1 + ln 1/t), t = p_sss p_dmrs. Over the N_cand candidates refined (every
grid), for a cell whose k best SSBs have p_(1) <= ... <= p_(k): log10 Pfa = min_k [k log10(N_cand p_(k)) - log10 k!]
+ log10 K (the k tried), the union bound on k chance candidates at least that good (nacw.core.nr.ssb.cell_bound).
Verified needs log10 Pfa <= -4 and >= 2 SSBs of the PCI with N_cand p <= 1e-2 each (one SSB alone never verifies).
Measured: `NrFr1DlVerifier.false_alarm`.

Events (phase 5F): one per SSB of every verified cell (one SS burst every 5-20 ms): its 4 OFDM symbols (from the CP
start of the PSS symbol) and its 240 subcarriers (absolute frequency), log10_p = its per-SSB p, identity = the cell
(PCI, NID1, NID2), stats = its PCI and SCS. `bound_events` groups any set by cell and applies cell_bound with the
N_cand of the whole search (search["log10_n_cand"]) and the >= 2 strong SSBs condition: over every SSB listed it is
the result's bound (the best verified cell's).

The block averaged over the whole recording (phase 14N, nacw/core/nr/accumulate.py): `NrFr1DlVerifier.verify_band` searches the raster positions
of a band for a cell too weak to show block by block. The file pipeline asks for it on carriers of 3700-3980 and 2496-2690 MHz the search above left
without a block (pipeline.emitters). Its result has one window event that carries the bound, never a decode: a verification at most.

Sources: TS 38.211 V19.5.0 5.3.1 (CP), 7.4.2 (PSS / SSS), 7.4.1.4 (PBCH DM-RS), 7.4.3 (SSB layout, k_SSB); TS
38.213 V19.5.0 4.1 (SSB cases A / B / C, L_max); TS 38.101-1 V19.7.0 5.4.3 (GSCN). Sequences from nacw.core.seq.nr
(checked against srsRAN_4G pss_nr.c / sss_nr.c / dmrs_pbch.c).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.events import span_event
from ...core.extent import MEASURED, STRETCH, Extent
from ...core.nr import accumulate as A
from ...core.nr import ssb as S
from ...core.types import OutOfSpan
from ..base import Verifier

WAVEFORM_ID = "nr_fr1_dl"
MAX_RECORD_S = 0.1
SSB_MIN_BAND_HZ = 8.0e6          # a 30 kHz SSB is 7.2 MHz wide
CUT_OVERSAMPLE = 1.1
K_MAX = 64                       # PSS candidates refined per grid and emission
MIN_SSB = 2
STRONG_LOG10 = -2.0              # an SSB counts towards MIN_SSB when N_cand x its p <= 1e-2
KEEP_LOG10 = -1.0                # refined candidates weaker than this never enter a cell (they cannot lower a bound)
VERIFY_LOG10 = -4.0
MAX_CELLS = 4
N_TIMINGS = 2                    # OFDM timing hypotheses per SCS (the box's dominant transmitter and one other family)


# ------------------------------------------------------------------------------------------ helpers
def scs_hypotheses(fc_hz: float) -> tuple[float, ...]:
    """30 kHz only above 3 GHz (n77 / n48: case C); below, 15 kHz (case A) and 30 kHz (case B / C)."""
    return (30e3,) if fc_hz > 3e9 else (15e3, 30e3)


def gscn(f_hz: float) -> tuple[int, float]:
    """(nearest GSCN, SS_REF - f) of an SSB centre frequency (TS 38.101-1 Table 5.4.3.1-1)."""
    f = float(f_hz)
    if f < 3000e6:
        best = None
        for M in (1, 3, 5):
            N = round((f - M * 50e3) / 1200e3)
            ref = N * 1200e3 + M * 50e3
            g = 3 * N + (M - 3) // 2
            if best is None or abs(ref - f) < abs(best[1] - f):
                best = (g, ref)
        return int(best[0]), float(best[1] - f)
    N = round((f - 3000e6) / 1.44e6)
    return int(7499 + N), float(3000e6 + N * 1.44e6 - f)


def cut(em, min_band_hz: float = SSB_MIN_BAND_HZ):
    """(iq, fs, fc, band) of the emission's box over its first MAX_RECORD_S, cached in em.cache (stage 3 reuses it)."""
    return cut_placed(em, min_band_hz)[:4]


def cut_placed(em, min_band_hz: float = SSB_MIN_BAND_HZ):
    """`cut` and the cut's start time in the source (s): (iq, fs, fc, band, t_start)."""
    band = max(float(em.bw), min_band_hz)
    t0 = float(em.t0)
    t1 = t0 + MAX_RECORD_S if em.t1 is None else min(float(em.t1), t0 + MAX_RECORD_S)
    key = ("nr_fr1_dl_cut", float(em.fc), band, t0, t1)
    if key not in em.cache:
        try:
            iq, fs, ts = em.source.extract(em.fc, band, CUT_OVERSAMPLE, t0, t1)
        except OutOfSpan:
            band = min(band, 0.95 * float(em.source.rate))
            iq, fs, ts = em.source.extract(em.fc, band, CUT_OVERSAMPLE, t0, t1)
        em.cache[key] = (iq, fs, float(em.fc), band, float(ts or 0.0))
    return em.cache[key]


# ------------------------------------------------------------------------------------------ front end and search
@dataclass
class NrFront:
    grids: list                  # NrGrid per (SCS, half shift)
    fc: float
    fs_in: float
    rows: int


def front_end(iq, fs: float, fc: float, band_hz: float | None = None) -> NrFront:
    """The symbol grids of every SCS hypothesis of a band (iq (N,) or (B, N), NumPy or CuPy). The rows of a batch share
    fs, fc, band and length (they are cut alike: verify_many groups them); each row's grids, symbol counts and timing
    are its own (phase 8F2: nr_grid / cp_cfo count per row), so a row gives what it gives alone."""
    xp = xp_of(iq)
    x = iq[None, :] if iq.ndim == 1 else iq
    x = x.astype(xp.complex64, copy=False)
    grids = []
    band = None if band_hz is None else 1.05 * float(band_hz)
    span = float(fs) if band is None else min(float(fs), band)          # columns that hold the cut band
    for scs in scs_hypotheses(fc):
        xr, fs_g, _, _ = S.to_grid_rate(x, fs, scs, band_hz=band)
        for ti, (st, cfo, met, sth) in enumerate(S.timing_hypotheses(xr, scs, fs_g, N_TIMINGS, with_host=True)):
            for half in ((False, True) if scs == 30e3 else (False,)):
                g = S.nr_grid(xr, fs_g, scs, half_shift=half, cfo_hz=cfo, start=st, resampled=True, band_hz=span,
                              start_host=sth)
                g.cp_metric = met
                g.timing = ti
                grids.append(g)
        del xr
    return NrFront(grids, float(fc), float(fs), int(x.shape[0]))


def _ssb_records(fe: NrFront):
    """Every refined candidate of every grid as a dict, plus per row the number of searched positions, of candidates
    and the CP metric of every grid. The candidates' statistics, carrier offsets and CP metrics of every grid come back
    in one read (phase 8F2; it was 13 reads per grid)."""
    xp = xp_of(fe.grids[0].Y) if fe.grids else np
    B = fe.rows
    n_pos = [0.0] * B
    n_cand = [0] * B
    cands, devs = [], []
    for g in fe.grids:
        n_valid = max(g.n_valid_bins, 0)
        for b in range(B):
            n_pos[b] += max(int(g.n_sym_rows[b]) - 3, 0) * n_valid * 3
        c = S.pss_candidates(g, K_MAX)
        for b in range(B):
            n_cand[b] += int(c.k_rows[b])
        cands.append(c)
        devs.append(S.refine_device(g, c))
    parts = [S.pack_refined(d) for d in devs if d is not None]
    rows_info = [xp.stack([xp.asarray(g.cfo_hz, dtype=xp.float64).reshape(B), xp.asarray(g.cp_metric).reshape(B).astype(xp.float64)])
                 for g in fe.grids]
    flat = [p.reshape(-1) for p in parts] + [r.reshape(-1) for r in rows_info]
    H = to_host(xp.concatenate(flat)) if flat else np.zeros(0)
    off = 0
    packed = []
    for d in devs:
        if d is None:
            packed.append(None)
            continue
        C = int(d["f"].shape[0])
        packed.append(H[off: off + len(S.REFINED_KEYS) * C].reshape(len(S.REFINED_KEYS), C))
        off += len(S.REFINED_KEYS) * C
    info = H[off:].reshape(len(fe.grids), 2, B) if fe.grids else np.zeros((0, 2, B))
    recs = []
    for gi, (g, c, d, P) in enumerate(zip(fe.grids, cands, devs, packed)):
        r = S.refined_host(d, packed=P)
        cfo = info[gi, 0]
        start = g.start_host
        case, l_max = S.ssb_case(g.scs, fe.fc)
        lpc = np.array([S.log10_product_p(a, b) for a, b in zip(r.log10_p_sss, r.log10_p_dmrs)])
        own = np.ones(len(r.row), dtype=bool)
        if c.k and len(r.row) and int(np.min(c.k_rows)) < c.k:              # a row's candidates past its own count
            own = (np.arange(len(r.row)) % c.k) < np.asarray(c.k_rows)[r.row]
        keep = np.flatnonzero((lpc <= KEEP_LOG10) & own)
        best_row = {}
        for i in np.flatnonzero(own):                                      # the best of each row is kept for the report
            if int(r.row[i]) not in best_row or lpc[i] < lpc[best_row[int(r.row[i])]]:
                best_row[int(r.row[i])] = i
        for i in sorted(set(keep.tolist()) | set(best_row.values())):
            row = int(r.row[i])
            idx, hrf = S.ibar_to_index(int(r.ibar[i]), l_max)
            t_cp = (start[row] + g.sym_cp_start[int(r.sym[i])]) / g.fs
            s3 = int(r.sym[i]) + 3                                    # the SSB's last symbol: its end
            t_end = (start[row] + g.sym_cp_start[s3] + g.cp[s3 % len(g.cp)] + g.nfft) / g.fs
            f_ssb = (int(r.k0[i]) + 64 - g.nfft // 2) * g.scs + cfo[row]
            recs.append({"row": row, "grid": gi, "scs": g.scs, "half_shift": g.half_shift, "sym": int(r.sym[i]),
                         "k0": int(r.k0[i]), "nid2": int(r.nid2[i]), "nid1": int(r.nid1[i]),
                         "pci": 3 * int(r.nid1[i]) + int(r.nid2[i]), "ibar": int(r.ibar[i]), "ssb_index": int(idx),
                         "hrf": int(hrf), "l_max": l_max, "case": case, "t_s": float(t_cp), "t1_s": float(t_end),
                         "f_ssb_hz": float(f_ssb),
                         "f_pss": float(r.f_pss[i]), "c_sss": float(r.c_sss[i]), "c_dmrs": float(r.c_dmrs[i]),
                         "log10_p": float(lpc[i]), "log10_p_pss": float(r.log10_p_pss[i]),
                         "log10_p_sss": float(r.log10_p_sss[i]), "log10_p_dmrs": float(r.log10_p_dmrs[i]), "cand": i,
                         "q": float(r.q[i])})
    return recs, n_pos, n_cand, info[:, 1, :]


def _dedupe(recs: list) -> list:
    """One SSB per place: the same row and SCS, within half a symbol in time and 2 subcarriers in frequency (the
    half-shift grid and the other timing hypothesis see the same SSB): keep the best."""
    out = []
    for r in sorted(recs, key=lambda d: d["log10_p"]):
        T = 0.5 / r["scs"]
        if any(o["row"] == r["row"] and o["scs"] == r["scs"] and abs(o["t_s"] - r["t_s"]) < T
               and abs(o["f_ssb_hz"] - r["f_ssb_hz"]) <= 2.0 * r["scs"] for o in out):
            continue
        out.append(r)
    return out


def _burst(cell: dict, ssbs: list) -> None:
    """SSB index set, period, and the half-frame timing implied by every SSB (its symbol position within the
    half-frame must be the one its index names: TS 38.213 4.1)."""
    scs, l_max, case = ssbs[0]["scs"], ssbs[0]["l_max"], ssbs[0]["case"]
    first = S.ssb_first_symbols(case, l_max)
    hf_starts = []
    for s in ssbs:
        off = float(S.symbol_offset(first[s["ssb_index"]], scs, 1.0 * 2048 * scs)) / (2048 * scs)
        hf_starts.append(s["t_s"] - off)
    hf = np.array(hf_starts)
    ref = hf[0]
    resid = ((hf - ref + 2.5e-3) % 5e-3) - 2.5e-3
    tol = 2.0 / (2048 * scs) * 8                                                  # a few samples
    cell["burst_consistent"] = int(np.sum(np.abs(resid) < max(tol, 2e-6)))
    cell["half_frame_start_s"] = float(ref % 5e-3)
    idx = sorted({s["ssb_index"] for s in ssbs})
    cell["ssb_indices"] = idx
    per = []
    for i in idx:
        ts = sorted(s["t_s"] for s in ssbs if s["ssb_index"] == i)
        per += [b - a for a, b in zip(ts, ts[1:])]
    cell["ssb_period_ms"] = round(float(np.min(per)) * 1e3, 2) if per else None


COPY_COHERENCE = 0.4             # of the broadcast symbols of two blocks, over 60 subcarriers at a time; different ones give 0.13 +- 0.03


def different(fe: NrFront, row: int, ssbs: list, pci: int) -> list[dict]:
    """The SSBs (best first) whose broadcast channel is not that of a better one. A cell's differ: the frame number and the half frame are in the payload and in its scrambling (TS 38.212 7.1.1 and
    7.1.2, TS 38.211 7.3.3.1), whatever the reference signals do. Noise or anything else that repeats at the block's own period of 20 ms brings one chance match back in every period."""
    k = np.array([i for i in range(S.SSB_SC) if i % 4 != pci % 4])
    at = []
    for s in ssbs:
        g = fe.grids[s["grid"]]
        xp = xp_of(g.Y)
        col = np.clip(s["k0"] - S.K_SSB_PSS + k, 0, g.nfft - 1)                      # (k0: the column of the PSS's first value)
        at.append(g.Y[row, xp.asarray(np.array([[s["sym"] + 1], [s["sym"] + 3]])), xp.asarray(col)[None]])
    if not at:
        return []
    v = to_host(xp_of(at[0]).stack(at)).reshape(len(ssbs), -1, 45)
    out: list = []

    def like(a, b):
        return float(np.abs((a * np.conj(b)).sum(axis=1)).sum() / max(float((np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)).sum()), 1e-30))
    for s, a in zip(ssbs, v):
        if all(like(a, b) < COPY_COHERENCE for _, b in out):
            out.append((s, a))
    return [s for s, _ in out]


def search(fe: NrFront) -> list[dict]:
    """Per emission row: {"cells": verified cells (best first), "best": the best cell (verified or not) or None,
    "n_pos": positions searched, "n_candidates": ...}. A cell: PCI, SCS, case, L_max, its SSBs (symbol, column,
    i_SSB', SSB index, time, SSB centre offset), the bound and the burst structure."""
    recs, n_pos, n_cand, cpm = _ssb_records(fe)
    recs = _dedupe(recs)
    out = []
    for row in range(fe.rows):
        log10_n = math.log10(max(n_cand[row], 1))
        rr = [r for r in recs if r["row"] == row]
        groups: dict = {}
        for r in rr:
            groups.setdefault((r["pci"], r["scs"]), []).append(r)
        cells = []
        for (pci, scs), ssbs in groups.items():
            ssbs.sort(key=lambda d: d["log10_p"])
            lp = np.array([s["log10_p"] for s in ssbs])
            bound, k = S.cell_bound(lp, log10_n)
            if bound <= VERIFY_LOG10 and int(np.sum(lp + log10_n <= STRONG_LOG10)) >= MIN_SSB:      # the blocks that carry a verdict have to be different ones
                strong = [s for s in ssbs if s["log10_p"] + log10_n <= STRONG_LOG10]
                kept = different(fe, row, strong, pci)
                if len(kept) < len(strong):
                    ssbs = kept + ssbs[len(strong):]
                    lp = np.array([s["log10_p"] for s in ssbs])
                    bound, k = S.cell_bound(lp, log10_n)
            cell = {"pci": pci, "nid1": pci // 3, "nid2": pci % 3, "scs_hz": scs, "case": ssbs[0]["case"],
                    "l_max": ssbs[0]["l_max"], "log10_pfa": bound, "k_used": k, "n_ssb": len(ssbs), "ssbs": ssbs,
                    "best_log10_p": float(lp[0]), "f_ssb_hz": ssbs[0]["f_ssb_hz"], "half_shift": ssbs[0]["half_shift"]}
            cell["n_ssb_strong"] = int(np.sum(lp + log10_n <= STRONG_LOG10))
            cell["verified"] = bool(bound <= VERIFY_LOG10 and cell["n_ssb_strong"] >= MIN_SSB)
            if cell["verified"]:
                _burst(cell, [s for s in ssbs if s["log10_p"] <= -6.0] or ssbs[:1])
            cells.append(cell)
        cells.sort(key=lambda c: c["log10_pfa"])
        ver = [c for c in cells if c["verified"]][:MAX_CELLS]
        out.append({"cells": ver, "best": cells[0] if cells else None, "n_pos": n_pos[row], "n_cand": n_cand[row],
                    "log10_n_cand": log10_n, "n_candidates": len(rr),
                    "grids": [(g.scs, g.half_shift, g.nfft, int(g.n_sym_rows[row])) for g in fe.grids],
                    "cp_metric": [float(cpm[gi, row]) for gi in range(len(fe.grids))]})
    return out


def ssb_events(res: dict, fc: float) -> list:
    """One Event per SSB of every verified cell of a search row (times relative to the cut, absolute frequencies)."""
    out = []
    for c in res["cells"]:
        idn = {"pci": int(c["pci"]), "nid1": int(c["nid1"]), "nid2": int(c["nid2"])}
        for s in c["ssbs"]:
            out.append(span_event(s["t_s"], s["t1_s"], fc + s["f_ssb_hz"], S.SSB_SC * s["scs"], "SSB", log10_p=s["log10_p"],
                                  group=(c["pci"], c["scs_hz"]), identity=dict(idn),
                                  stats={"pci": int(c["pci"]), "scs_hz": float(c["scs_hz"])}))
    return out


def cell_bounds(events, log10_n: float) -> float | None:
    """The bound of a set of SSB events: per cell (PCI, SCS) cell_bound over its SSBs' p with the whole search's
    N_cand, kept when the cell has >= MIN_SSB strong SSBs (N_cand p <= 1e-2); the best such cell. None: no cell
    qualifies (one SSB alone never verifies)."""
    groups: dict = {}
    for e in events:
        groups.setdefault((e.stats.get("pci"), e.stats.get("scs_hz")), []).append(float(e.log10_p))
    best = None
    for lps in groups.values():
        lp = np.array(sorted(lps))
        bound, _ = S.cell_bound(lp, log10_n)
        if int(np.sum(lp + log10_n <= STRONG_LOG10)) >= MIN_SSB and (best is None or bound < best):
            best = bound
    return best


# ------------------------------------------------------------------------------------------ verifier
class NrFr1DlVerifier(Verifier):
    """SS/PBCH blocks of an NR carrier: PSS + SSS + PBCH DM-RS on the symbol grid, >= 2 SSBs of one PCI."""

    waveform_id = WAVEFORM_ID
    name = "NR FR1 downlink (SS/PBCH block: PSS, SSS, PBCH DM-RS)"
    bandwidth_hz = 10.0e6
    oversample = 1.5
    centre_rule = "box"
    min_snr_db = -8.0
    min_duration_s = 0.01
    cost = 4.0
    signature = ("SS/PBCH blocks on the OFDM symbol grid of the carrier (CP timing at 15 / 30 kHz, every symbol and "
                 "subcarrier position, a 15 kHz-shifted grid at 30 kHz): PSS detection, then SSS (336 N_ID1) and PBCH DM-RS "
                 "(8 i_SSB') coherent with the PSS channel; >= 2 SSBs of one PCI")
    false_alarm = ("The PSS selects 64 candidates per grid (not counted); per candidate p = t (1 + ln 1/t), t = 336 "
                   "(1 - c_sss)^126 x 8 P(Beta(2,60) > F_dmrs), SSS and PBCH DM-RS coherent with the PSS channel phase (exact tails under circular "
                   "Gaussian noise); log10 Pfa = min_k [k log10(N_cand p_(k)) - log10 k!] + log10 K over the N_cand "
                   "candidates of every grid (SCS hypotheses, 15 kHz-shifted grid); verified at <= -4 with >= 2 SSBs of "
                   "the PCI at N_cand p <= 1e-2. Measured: see tests/test_wf_nr_fr1_dl.py and the W2-B report")
    sources = ("3GPP TS 38.211 V19.5.0 5.3.1, 7.4.1.4, 7.4.2, 7.4.3", "3GPP TS 38.213 V19.5.0 4.1",
               "3GPP TS 38.101-1 V19.7.0 5.4.3 (GSCN)", "srsRAN_4G pss_nr.c / sss_nr.c / dmrs_pbch.c (sequences, phase 3E)")

    evidence_form = "events"          # one event per SSB of the verified cells (its 4 symbols, its 240 subcarriers)
    extent = Extent(MEASURED, 0.0, "the carrier's edges in the averaged spectrum: the block does not say its carrier's width (SIB1 does)",
                    STRETCH, "a cell sends all the time")

    def bound_events(self, events, search):
        """cell_bounds: per cell, cell_bound over its SSBs with the whole search's N_cand (search["log10_n_cand"]),
        with >= MIN_SSB strong SSBs; the best cell."""
        if not events:
            return None
        whole = [float(e.log10_p) for e in events if e.window and e.log10_p is not None]          # verify_band: one event, the whole bound
        if whole:
            return min(whole)
        return cell_bounds(events, float(search.get("log10_n_cand", 0.0)))

    def verify_band(self, y, fs: float, fc: float, centres: list, t_start: float = 0.0) -> list:
        """One result per SS/PBCH block centre (absolute Hz): the block averaged over all of the band y (n,) at fs around fc (core.nr.accumulate; the
        centres share the band's one transform and are otherwise worked on alone). log10 Pfa pays for the candidates of the centre itself, not for the
        other centres. Verified at <= -4 when both halves of the periods name the cell."""
        out = []
        for r in A.search_band(y, fs, fc, centres):
            size = {"log10_n_cand": math.log10(max(r.n_cand, 1)), "n_cand": r.n_cand}
            if r.log10_pfa is None:
                out.append(self.result(None, evidence="no block to average", events=[], search=size))
                continue
            what = (f"PCI {r.pci} at 30 kHz (case C, L_max 8), index {r.ibar}, averaged in phase over {r.periods} periods of {r.period_s * 1e3:.0f} ms, "
                    f"SSB centre {r.fc / 1e6:.3f} MHz (GSCN {gscn(r.fc)[0]}), log10 Pfa {r.log10_pfa:.1f}")
            meas = {"best_pci": r.pci, "best_log10_pfa": round(r.log10_pfa, 1), "best_scs_hz": A.SCS, "candidates": r.n_cand}
            if not r.verified:
                why = "" if r.agree else "; the two halves of the periods name different cells"
                out.append(self.result(None, score=-r.log10_pfa, evidence=f"best averaged block: {what}{why}", measurements=meas, events=[], search=size))
                continue
            idn = {"pci": r.pci, "nid1": r.pci // 3, "nid2": r.pci % 3}
            half = 0.5 * S.SSB_SC * A.SCS
            ev = span_event(t_start + r.t0, t_start + r.t1, r.fc, 2 * half, "SSB", log10_p=r.log10_pfa, group=(r.pci, A.SCS), identity=dict(idn),
                            stats={"pci": r.pci, "scs_hz": A.SCS, "periods": r.periods}, window=True)
            meas.update(idn, scs_hz=A.SCS, ssb_case="C", l_max=8, ssb_indices=[r.ibar], ssb_period_ms=r.period_s * 1e3, periods=r.periods, ssb_centre_hz=r.fc,
                        gscn=gscn(r.fc)[0], clock_ppm=r.clock_ppm, averaged=True, cells=[r.pci])
            out.append(self.result(r.log10_pfa, score=-r.log10_pfa, evidence=f"NR SSB: {what}", measurements=meas, handoff={"fc_hz": r.fc, **idn, "scs_hz": A.SCS},
                                   events=[ev], search=size))
        return out

    # phase 8F2: the native batched path (device engine). A row is one emission's cut (the box, at least 8 MHz, over
    # its first MAX_RECORD_S): rows of one rate, length, band and SSB-case class share one front end and one search
    # (verify_rows, row-independent); verify_many cuts every emission and runs them through run_rows. Rows per call:
    # ONE, measured: the search is memory-bound on the device (six symbol grids of 11.5 MB per row, twelve IFFT planes
    # per grid) and a batch costs more per row than single rows (cell700 cuts, warm pool: 52 ms per row at 1 row per
    # call, 58-70 ms at 4 or 16; phase 8F2 report). The pool peak is 13.4 x the row's bytes.
    rows_native = True
    max_rows = 1
    row_bytes_factor = 13.4

    def est_cut_bytes(self, em) -> int:
        """Device bytes of one emission's cut (the grouped ladder's chunks): MAX_RECORD_S of the box band at the cut's
        rate, not the whole window."""
        from ...core.channelizer import decimation
        rate = float(getattr(em.source, "rate", 0.0) or 0.0)
        if rate <= 0:
            return 0
        dur = MAX_RECORD_S if em.t1 is None else min(MAX_RECORD_S, float(em.t1) - float(em.t0))
        return int(max(dur, 0.0) * rate / decimation(rate, max(float(em.bw), SSB_MIN_BAND_HZ), CUT_OVERSAMPLE)) * 8

    def verify(self, em, cand=None):
        import time
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            r = self.skipped(f"SNR {em.snr_db:.0f} dB")
            r.seconds = time.time() - t_start
            return r
        try:
            iq, fs, fc, band, ts = cut_placed(em)
        except OutOfSpan as ex:
            r = self.skipped(str(ex)[:80])
            r.seconds = time.time() - t_start
            return r
        if len(iq) < self.min_duration_s * fs:
            r = self.skipped(f"record shorter than {self.min_duration_s * 1e3:.0f} ms")
        else:
            try:
                r = self.verify_iq(iq, fs, fc, band_hz=band)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                from ...core.types import VerifyResult
                r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        return self._finish(r, iq, fs, fc, band, ts, t_start)

    def _finish(self, r, iq, fs, fc, band, ts, t_start):
        """What verify() does with a band's result (attempted, handoff, placed in the source, seconds)."""
        import time
        r.attempted = r.attempted or len(iq) >= self.min_duration_s * fs
        r.handoff.setdefault("fc_hz", fc)
        r.handoff.setdefault("fs_hz", fs)
        r.handoff.setdefault("band_hz", band)
        self.place(r, fc, ts, len(iq), fs)
        r.seconds = time.time() - t_start
        return r

    def verify_many(self, ems, cands=None):
        """verify() of many emissions (the grouped ladder, the live loop's steps). Host engine: verify() of each (the
        reference). Device engine: every emission cut (cut_placed), the rows of one rate through run_rows (native
        verify_rows, max_rows / MAX_BATCH_BYTES per call), each result finished as verify() finishes it."""
        import time
        from ...core.lte import rows as R
        from ...core.types import StageRow
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return R.guarded_many(self, "verify_many", len(ems), lambda: self._verify_many_device(ems, cands),
                              lambda i: self.verify(ems[i], cands[i]))

    def _verify_many_device(self, ems, cands):
        import time
        from ...core.lte import rows as R
        from ...core.types import StageRow
        t_start = time.time()
        out: list = [None] * len(ems)
        cut: list = []
        for i, em in enumerate(ems):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = self.skipped(f"SNR {em.snr_db:.0f} dB")
                continue
            try:
                iq, fs, fc, band, ts = cut_placed(em)
            except OutOfSpan as ex:
                out[i] = self.skipped(str(ex)[:80])
                continue
            if len(iq) < self.min_duration_s * fs:
                out[i] = self._finish(self.skipped(f"record shorter than {self.min_duration_s * 1e3:.0f} ms"), iq, fs, fc,
                                      band, ts, t_start)
                continue
            cut.append((i, em, iq, fs, fc, band, ts))
        for grp in R.groups([float(c[3]) for c in cut]):
            sel = [cut[j] for j in grp]
            fs = sel[0][3]
            res = self.run_rows([c[2] for c in sel], fs, [StageRow(c[1], c[4], float(c[6]), len(c[2])) for c in sel])
            for (i, em, iq, fs, fc, band, ts), r in zip(sel, res):
                out[i] = self._finish(r, iq, fs, fc, band, ts, t_start)
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    @staticmethod
    def _row_band(row):
        """The band a row was cut with (cut_placed's, cached on its emission), None for a row without one."""
        if getattr(row, "em", None) is None:
            return None
        try:
            return cut_placed(row.em)[3]
        except OutOfSpan:
            return None

    def row_result(self, x, fs, row):
        """verify_iq on one row with the band it was cut with (verify()'s call), an exception as verify()'s result."""
        try:
            return self.verify_iq(x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row.fc,
                                  band_hz=self._row_band(row))
        except Exception as ex:  # noqa: BLE001
            return self.error_result(ex)

    def verify_rows(self, X, fs, rows):
        """Stage 2 on rows (native): rows of one length, band and SSB-case class share one front end and one search
        (each row's result its own: nr_grid / cp_cfo / pss_candidates count per row); every result equals verify_iq on
        the row alone with the row's band."""
        from ...core.lte import rows as R
        out: list = [None] * len(rows)
        bands = [self._row_band(r) for r in rows]
        keys = [(int(r.n_valid or len(X[i])), bands[i], scs_hypotheses(r.fc), S.ssb_case(30e3, r.fc), S.ssb_case(15e3, r.fc))
                for i, r in enumerate(rows)]
        for grp in R.groups(keys):
            n = keys[grp[0]][0]
            Xg = R.stack([X[i][:n] for i in grp])
            fe = front_end(Xg, fs, rows[grp[0]].fc, bands[grp[0]])
            res = search(fe)
            for b, i in enumerate(grp):
                out[i] = self._result(fe, res[b], rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc, band_hz=None):
        fe = front_end(iq, fs, fc, band_hz)
        return self._result(fe, search(fe)[0], fc)

    def _result(self, fe, res, fc):
        """The VerifyResult of one row of a front end and its search row."""
        best = res["best"]
        size = {"log10_n_cand": res["log10_n_cand"], "n_cand": res["n_cand"]}
        if best is None:
            return self.result(None, evidence=f"no PSS candidate ({len(fe.grids)} grids)",
                               measurements={"grids": res["grids"]}, handoff={"_front_end": fe, "_search": res}, events=[],
                               search=size)
        meas = {"grids": res["grids"], "cp_metric": [round(v, 3) for v in res["cp_metric"]],
                "pss_positions": res["n_pos"], "candidates": res["n_cand"], "best_pci": best["pci"], "best_n_ssb": best["n_ssb"],
                "best_log10_pfa": round(best["log10_pfa"], 1), "best_scs_hz": best["scs_hz"]}
        handoff = {"_front_end": fe, "_search": res}
        if not res["cells"]:
            why = (f"best NR cell PCI {best['pci']} ({best['scs_hz'] / 1e3:.0f} kHz): {best['n_ssb_strong']} strong SSB(s) of "
                   f"{best['n_ssb']}, log10 Pfa {best['log10_pfa']:.1f}" + (" (one SSB never verifies)" if best["n_ssb_strong"] < MIN_SSB else ""))
            return self.result(None, score=-best["log10_pfa"], evidence=why, measurements=meas, handoff=handoff, events=[],
                               search=size)
        c = res["cells"][0]
        f_abs = fc + c["f_ssb_hz"]
        g, dg = gscn(f_abs)
        meas.update({"pci": c["pci"], "nid1": c["nid1"], "nid2": c["nid2"], "scs_hz": c["scs_hz"], "ssb_case": c["case"],
                     "l_max": c["l_max"], "n_ssb": c["n_ssb"], "ssb_indices": c["ssb_indices"],
                     "ssb_period_ms": c["ssb_period_ms"], "burst_consistent": c["burst_consistent"],
                     "ssb_centre_hz": round(f_abs, 1), "gscn": g, "gscn_offset_hz": round(dg, 1),
                     "half_subcarrier_ssb": c["half_shift"], "cells": [x["pci"] for x in res["cells"]]})
        handoff.update({"pci": c["pci"], "scs_hz": c["scs_hz"], "cells": [x["pci"] for x in res["cells"]]})
        ev = (f"NR SSB: PCI {c['pci']} at {c['scs_hz'] / 1e3:.0f} kHz (case {c['case']}, L_max {c['l_max']}), {c['n_ssb']} "
              f"SSBs, indices {c['ssb_indices']}, period {c['ssb_period_ms']} ms, SSB centre {f_abs / 1e6:.3f} MHz "
              f"(GSCN {g} {dg / 1e3:+.1f} kHz), log10 Pfa {c['log10_pfa']:.1f}"
              + (f"; cells {[x['pci'] for x in res['cells']]}" if len(res["cells"]) > 1 else ""))
        events = ssb_events(res, fc)
        return self.result(self.bound_events(events, size), score=-c["log10_pfa"], evidence=ev, measurements=meas,
                           handoff=handoff, events=events, search=size)


VERIFIER = NrFr1DlVerifier()
