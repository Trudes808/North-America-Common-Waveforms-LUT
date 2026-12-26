"""LoRa CSS (Semtech chirp spread spectrum: LoRaWAN US915 and every other LoRa user of 902-928 MHz), signature: runs of
consecutive symbol windows whose dechirped spectrum collapses into one bin, at one bandwidth / spreading-factor pair and
on one symbol grid; then, inside a run, the preamble (identical symbols), the sync word (two symbols offset by multiples
of 8 bins) and the start-of-frame down-chirps.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; front end: nacw/core/dsp/css.py):

  search(iq, fs)      the cut's carrier from its spectrum (the box centre when no band stands out); for every bandwidth
                      BW in 62.5 / 125 / 250 / 500 kHz the cut at 2 x BW, and for every SF 5..12 whose symbol fits the
                      record 4 times: windows of one symbol at 8 offsets of the symbol grid, folded dechirp spectra,
                      each window's p-value under noise (css.window_scores) and its purity (css.window_purity: share of
                      its power over the noise in the peak bin +-1); a HIT is a window with log10 p <= -3 and purity
                      >= 0.45; a RUN is >= 3 consecutive hits on one grid. Runs of one emission found under several grids
                      or hypotheses are one packet (the band it occupies picks the bandwidth, then the best bound); a
                      run of data symbols after a framed run's preamble / sync windows joins it. A packet counts only
                      when LoRa-structured: a frame (preamble + SFD) or >= 16 data symbols. Returns (packets, size).
  frame(...)          inside a packet: preamble (>= 4 identical symbols), sync word (the next two symbols, 8 x nibble
                      bins after the preamble bin), SFD (the next two windows dechirp as down-chirps) -> where the data
                      symbols start, for stage 3.
  VERIFIER            LoraVerifier: verified when the Poisson bound over the packets is below 1e-4.

False alarm, noise: the folded FFT bins of white Gaussian noise are i.i.d. Gamma(2); css.log10_p_window is exact for one
window and takes the union over its 2^SF bins (measured on 1.3e5 noise windows: 0.0096 of them at p <= 0.01). A packet of
n windows whose p-values multiply to pi has, at one start position and length, probability log10_gamma_tail(n, -ln pi)
(the product of n independent uniform p-values). Over the search: poisson_bound with N = sum over the hypotheses (BW, SF,
8 grid offsets) of W^2 (start positions x run lengths, W the windows of that hypothesis). The purity gate and the
structure rule only remove hits, so the bound holds as stated.
Other waveforms: a strong signal that follows the chirp for part of a window (FM with tone modulation, FSK, pulses) beats
the noise model, so the noise bound alone does not protect against it (without the two rules below 7 of the 31 other test
transmitters verified at 20 dB: BR/EDR, DMR, FLEX, FM broadcast, HD Radio, ERT, Mode S). What they do not have: (1) a
dechirped symbol is ONE tone, so most of a window's power over the noise sits in the peak bin and its neighbours (purity
0.42-0.9 for LoRa at -5 to 30 dB; most foreign hits 0.3 or less); (2) a LoRa packet is a frame (identical up-chirps, then
two down-chirps) or a long run of data symbols, whose values are random (phase 17V, lora_structured: a chirp repeated with a
period near the symbol's verified in 13 of 84 trials). Measured on the negative sets (tests/test_negative_sets.py: 0 of 31 at 20
dB, 0 of 25 noise records) and on the real ISM 900 tracks (none of the 9.6 kbit/s FSK hopper's bursts verifies).

Measured: bandwidth, SF, symbol count, carrier offset (spectrum), preamble length, sync word, SFD.

Sources: Semtech AN1200.22 (LoRa modulation basics: symbol = 2^SF / BW, chirp slope BW^2 / 2^SF); LoRa Alliance RP002-1.0.4
(US902-928 channel plan); gr-lora_sdr (EPFL, J. Tapparel; lib/modulate_impl.cc: preamble up-chirps, sync word symbols
((sw & 0xF0) >> 4) << 3 and (sw & 0x0F) << 3, 2.25 down-chirps; lib/fft_demod_impl.cc: dechirp by the conjugate base
chirp, value = argmax - 1); checked on two real transmissions (62.5 kHz SF7, sync 0x12, 32-symbol preamble).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import css
from ...core.dsp import fsk_rows as fr
from ...core.events import span_event
from ...core.extent import BURST, DECODED, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_gamma_tail, poisson_bound

WAVEFORM_ID = "lora_us915"

BWS = (62.5e3, 125e3, 250e3, 500e3)
SFS = tuple(range(5, 13))
GRID = 8                          # symbol-grid offsets tried per hypothesis
HIT_LOG10_P = -3.0                # a window is a hit at or below this
RUN_MIN = 3                       # windows in a run
WINDOW_FLOOR = -300.0             # numerical floor of a window's log10 p inside a packet bound
PRE_MIN = 4                       # identical symbols that make a preamble
PURITY_MIN = 0.45                 # css.window_purity of a hit (LoRa symbols: 5th percentile 0.42-0.44, median 0.7-0.8)
LONG_RUN = 16                     # data symbols an unframed run needs
STEPS_ALIKE_MAX = 0.6             # length of the mean step phasor of an unframed run's symbol values (lora_structured)
SYNC_WORDS = {0x34: "LoRaWAN public", 0x12: "private / plain LoRa", 0x2B: "Meshtastic"}


def ldro(sf: int, bw: float) -> bool:
    """Low-data-rate optimisation, on when a symbol lasts at least 16 ms (Semtech default; LoRaWAN mandates it)."""
    return (1 << sf) / bw >= 16e-3


def packet_log10_p_sum(n: int, sum_lp: float) -> float:
    """The bound of one packet at one start and length from its n windows and the float64 sum of their log10 p (each
    window floored at WINDOW_FLOOR on the device): P(product of n uniform p-values <= pi) = gamma tail."""
    if n <= 0:
        return 0.0
    return log10_gamma_tail(int(n), -math.log(10.0) * float(sum_lp))


def packet_log10_p(lps) -> float:
    """packet_log10_p_sum of a list of window log10 p (host)."""
    lps = np.maximum(np.asarray(lps, dtype=np.float64), WINDOW_FLOOR)
    return packet_log10_p_sum(len(lps), float(lps.sum())) if len(lps) else 0.0


def _hypotheses(n_cut: int, fs: float):
    for bw in BWS:
        if fs < css.OS * bw * 0.999:
            continue
        for sf in SFS:
            if (1 << sf) / bw * 4 * fs > n_cut:
                continue
            yield bw, sf


# window elements (rows x windows x samples) of one device pass of the run search
CHUNK_ELEMENTS = 1 << 25


def _scan(state: dict, bw: float, sf: int, nz_valid: np.ndarray):
    """Folded spectra of every window of every row on the 8 grid offsets of (bw, sf): argmax (R, G, Wmax) kept on the
    device for the frame sync and stage 3; the runs of hits returned as device arrays (hyp row, grid, start, stop, sum)."""
    xp = state["xp"]
    z, var = state["z"][bw], state["var"][bw]
    R = z.shape[0]
    M = 1 << sf
    N = css.OS * M
    W = np.maximum((nz_valid - N) // N, 0)
    Wmax = int(W.max())
    offs = xp.arange(GRID, dtype=xp.int64) * (N // GRID)
    st = (offs[:, None] + N * xp.arange(Wmax, dtype=xp.int64)[None, :]).reshape(-1)          # (G * Wmax,)
    per_row = GRID * Wmax
    step = max(1, CHUNK_ELEMENTS // max(per_row * N, 1))
    am_all = xp.empty((R, GRID, Wmax), dtype=xp.int64)
    hit_all = xp.empty((R, GRID, Wmax), dtype=bool)
    lp_all = xp.empty((R, GRID, Wmax), dtype=xp.float64)
    Wd = xp.asarray(W, dtype=xp.int64)
    valid_w = xp.arange(Wmax, dtype=xp.int64)[None, None, :] < Wd[:, None, None]
    for r0 in range(0, R, step):
        r1 = min(R, r0 + step)
        rows = xp.repeat(xp.arange(r0, r1, dtype=xp.int64), per_row)
        P = css.folded_spectra(z, sf, xp.tile(st, r1 - r0), rows)
        am, lp = css.window_scores(P)
        pur = css.window_purity(P, am, var[rows])
        am_all[r0:r1] = am.reshape(r1 - r0, GRID, Wmax)
        lp_all[r0:r1] = xp.maximum(lp.astype(xp.float64), WINDOW_FLOOR).reshape(r1 - r0, GRID, Wmax)
        hit_all[r0:r1] = ((lp <= HIT_LOG10_P) & (pur >= PURITY_MIN)).reshape(r1 - r0, GRID, Wmax)
    hit_all &= valid_w
    state["am"][(bw, sf)] = am_all
    rr, a, b, ssum = css.runs(hit_all.reshape(R * GRID, Wmax), lp_all.reshape(R * GRID, Wmax), RUN_MIN)
    return rr // GRID, rr % GRID, a, b, ssum, W


def _scan_all(state: dict, jobs: list) -> tuple[np.ndarray, np.ndarray]:
    """_scan of every hypothesis (jobs: ((bw, sf), windows per row)) on the device, the runs of all of them found in one
    pass over one flat table: (row, grid, start, stop, hypothesis) (5, k) and the float64 sums, on the host, in the order
    the hypotheses' own scans give them. Three reads for the call."""
    cp = state["xp"]
    R = jobs[0][1].shape[0]
    Wm = [int(W.max()) for _, W in jobs]
    size = np.array([R * GRID * (w + 1) for w in Wm], dtype=np.int64)       # one False past every grid row: runs end there
    off = np.concatenate([[0], np.cumsum(size)])
    hit, lps = cp.zeros(int(off[-1]), dtype=bool), cp.zeros(int(off[-1]), dtype=cp.float64)
    for ((bw, sf), W), wm, o in zip(jobs, Wm, off.tolist()):
        z, var = state["z"][bw], state["var"][bw].astype(cp.float32)
        N = css.OS << sf
        # the windows that exist, row after row: (row, grid, window) of each and its place in the flat table
        r = np.repeat(np.arange(R), GRID * W)
        k = np.concatenate([np.tile(np.arange(w), GRID) for w in W.tolist()]) if len(r) else r
        g = np.concatenate([np.repeat(np.arange(GRID), w) for w in W.tolist()]) if len(r) else r
        am_all = cp.zeros((R, GRID, wm), dtype=cp.int64)
        state["am"][(bw, sf)] = am_all
        step = max(1, CHUNK_ELEMENTS // N)
        for a in range(0, len(r), step):
            rr, gg, kk = r[a: a + step], g[a: a + step], k[a: a + step]
            t = fr._i64(rr, gg * (N // GRID) + N * kk, (rr * GRID + gg) * (wm + 1) + kk).reshape(3, -1)
            P = css.folded_spectra(z, sf, t[1], t[0])
            n = len(rr)
            am, lp, h = cp.empty(n, dtype=cp.int64), cp.empty(n, dtype=cp.float64), cp.empty(n, dtype=bool)
            css.scan_windows_gpu(P, var[t[0]], HIT_LOG10_P, PURITY_MIN, WINDOW_FLOOR, am, lp, h)
            at = t[2]
            hit[o + at], lps[o + at] = h, lp
            am_all.reshape(-1)[at - at // (wm + 1)] = am
    edge = cp.empty(int(off[-1]), dtype=bool)
    fr.kernel("lora_edges", "raw bool h", "bool e", "e = h[i] != (i > 0 && h[i - 1]);")(hit, edge)
    at = cp.asnumpy(cp.flatnonzero(edge)).astype(np.int64)
    a, b = at[0::2], at[1::2]
    keep = b - a >= RUN_MIN
    a, b = a[keep], b[keep]
    if not len(a):
        return np.zeros((5, 0), dtype=np.int64), np.zeros(0)
    ssum = cp.empty(len(a), dtype=cp.float64)
    fr.kernel("lora_sum", "raw float64 v, raw int64 t, int64 H", "float64 s", "s = 0.0; for (long long j = t[i]; j < t[H + i]; ++j) s += v[j];")(
        lps, fr._i64(a, b), len(a), ssum)
    h = np.searchsorted(off, a, side="right") - 1
    w1 = np.array(Wm, dtype=np.int64)[h] + 1
    q = (a - off[h]) // w1
    s0 = a - off[h] - q * w1
    return np.stack([q // GRID, q % GRID, s0, s0 + (b - a), h]), cp.asnumpy(ssum)


def search_batch(x, fs: float, n_valid=None, hyps=None):
    """Batched stage-2 search over rows of x ((R, N) or (N,), NumPy or CuPy) with per-row valid lengths n_valid (R,)
    (default N): (packets, state). packets[r] is the list of row r's packets (host dicts of a few numbers each, best bound
    first); state holds the device arrays stage 3 reads (`decode_batch`) and the per-row search size state["n"] (R,).
    Device work: carrier offsets, chip-rate cuts, noise levels, the folded spectra of every window of every hypothesis,
    the runs of hits, the occupied-band test of each emission and the frame sync of each packet; transferred: the runs
    (row, hypothesis, grid, start, stop, float64 sum of log10 p), one boolean per occupancy test and ten integers per
    packet."""
    x2 = x if x.ndim == 2 else x[None, :]
    xp = xp_of(x2)
    R, N0 = x2.shape
    nv = np.full(R, N0, dtype=np.int64) if n_valid is None else np.asarray(to_host(n_valid), dtype=np.int64).reshape(R)
    f_off = css.occupied_offset(x2, fs, n_valid=xp.asarray(nv))
    state = {"xp": xp, "fs": fs, "z": {}, "var": {}, "fz": {}, "am": {}, "f_off_dev": f_off, "nz": {}}
    n_search = np.zeros(R)
    found = []
    jobs = []                                            # device: (bw, sf, windows per row, noise per row) of every hypothesis
    for bw, sf in (hyps or list(_hypotheses(int(nv.max()), fs))):
        if bw not in state["z"]:
            z, fz = css.to_chip_rate_rows(x2, fs, f_off, bw, nv)
            nz = np.minimum(np.round(nv * fz / fs).astype(np.int64), z.shape[-1])
            state["z"][bw], state["fz"][bw], state["nz"][bw] = z, fz, nz
            state["var"][bw] = css.noise_variance(z, n_valid=xp.asarray(nz))
        nz = state["nz"][bw]
        N = css.OS << sf
        if int(((nz - N) // N).max()) < RUN_MIN:
            continue
        if xp is not np:
            W = np.maximum((nz - N) // N, 0)
            jobs.append(((bw, sf), W))
        else:
            row, grid, a, b, ssum, W = _scan(state, bw, sf, nz)
            hid = xp.full(row.shape, len(found), dtype=xp.int64)
            found.append(((bw, sf), xp.stack([row, grid, a, b, hid]), ssum))
        n_search += GRID * np.where(W >= RUN_MIN, W, 0).astype(np.float64) ** 2
    state["n"] = n_search
    if not found and not jobs:                           # every row too short for any hypothesis
        state["runs"], state["f_off"] = [0] * R, to_host(f_off).astype(np.float64)
        return [[] for _ in range(R)], state
    if jobs:
        ints, sums = _scan_all(state, jobs)
        keys = [j[0] for j in jobs]
    else:
        ints = np.concatenate([f[1] for f in found], axis=1)
        sums = np.concatenate([f[2] for f in found])
        keys = [f[0] for f in found]
    runs_by_row: list[list[dict]] = [[] for _ in range(R)]
    for (r, g, a, b, h), s in zip(ints.T.tolist(), sums.tolist()):
        bw, sf = keys[h]
        N = css.OS << sf
        o = g * (N // GRID)
        fz = state["fz"][bw]
        runs_by_row[r].append({"row": r, "bw": bw, "sf": sf, "fs_z": fz, "grid": int(o), "g": g, "w0": a, "w1": b,
                               "n": b - a, "sum_lp": s, "t0": (o + a * N) / fz, "t1": (o + b * N) / fz,
                               "log10_p": packet_log10_p_sum(b - a, s)})
    kept = _dedupe_batch(state, x2, fs, runs_by_row)
    _frame_batch(state, kept)
    out = []
    n_runs = []
    for r in range(R):
        pk = _link(kept[r])
        n_runs.append(len(pk))
        pk = [p for p in pk if lora_structured(p)]
        pk.sort(key=lambda p: p["log10_p"])
        out.append(pk)
    state["runs"] = n_runs
    state["f_off"] = to_host(f_off).astype(np.float64)
    return out, state


def search(iq, fs: float, hyps=None):
    """One emission: search_batch of one row. Returns (packets, size) with size["n"] the search size, size["f_off"],
    size["runs"] and the device state under size["_state"]."""
    pk, st = search_batch(iq, fs, hyps=hyps)
    return pk[0], {"n": float(st["n"][0]), "f_off": float(st["f_off"][0]), "runs": st["runs"][0], "_state": st}


def _groups(runs: list[dict]) -> list[list[dict]]:
    """Runs overlapping in time by more than half the shorter are one emission (best bound first)."""
    groups: list[list[dict]] = []
    for p in sorted(runs, key=lambda p: p["log10_p"]):
        for g in groups:
            q = g[0]
            ov = min(p["t1"], q["t1"]) - max(p["t0"], q["t0"])
            if ov > 0.5 * min(p["t1"] - p["t0"], q["t1"] - q["t0"]):
                g.append(p)
                break
        else:
            groups.append([p])
    return groups


def _dedupe_batch(state: dict, x2, fs: float, runs_by_row: list[list[dict]]) -> list[list[dict]]:
    """One run per emission. Its bandwidth is the smallest one tried that explains the emission's spectrum (a chirp of
    the same slope at half the bandwidth and SF - 2 dechirps nearly as well inside a wider LoRa signal; the occupied band
    tells them apart: the excess power density over the cut's median in the ring bw / 2 .. bw from the emission's centre
    (the centroid of the excess within +-250 kHz of the cut's centre: a line at the cut's edge does not pull it) must stay
    under a quarter of the density inside +-bw / 2), then among that bandwidth's runs the best bound (the best
    bound overall when no bandwidth explains it). All occupancy tests of the batch are one device pass."""
    xp = state["xp"]
    groups = [_groups(r) for r in runs_by_row]
    queries = []                                                     # (row, group index, bw, t0, t1)
    for r, gs in enumerate(groups):
        for gi, g in enumerate(gs):
            for bw in sorted({q["bw"] for q in g}):
                queries.append((r, gi, bw, g[0]["t0"], g[0]["t1"]))
    ok = {}
    if queries:
        nfft = 1 << max(7, int(math.ceil(math.log2(fs / 2e3))))
        C = css.band_profile(x2, fs, nfft)                            # (R, T + 1, nfft)
        T = C.shape[1] - 1
        q = np.array([(r, min(T, int(t0 * fs) // nfft), min(T, int(t1 * fs) // nfft)) for r, _, _, t0, t1 in queries])
        qd = xp.asarray(q, dtype=xp.int64)
        S = C[qd[:, 0], qd[:, 2]] - C[qd[:, 0], qd[:, 1]]               # (Q, nfft) summed power over the span
        f = xp.asarray(np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs)))
        ex = S - xp.median(S, axis=1, keepdims=True)
        pos = xp.where((xp.abs(f) <= 0.5 * max(BWS))[None, :], xp.maximum(ex, 0.0), 0.0)   # the cut's centre region only
        c = (pos * f[None, :]).sum(axis=1) / xp.maximum(pos.sum(axis=1), 1e-30)
        d = xp.abs(f[None, :] - c[:, None])
        bws = xp.asarray([b for _, _, b, _, _ in queries], dtype=xp.float64)[:, None]
        inner = d <= 0.5 * bws
        ring = (d > 0.5 * bws) & (d <= bws)
        mi = (ex * inner).sum(axis=1) / xp.maximum(inner.sum(axis=1), 1)
        mr = (ex * ring).sum(axis=1) / xp.maximum(ring.sum(axis=1), 1)
        res = (mr < 0.25 * xp.maximum(mi, 1e-30)) | (inner.sum(axis=1) == 0) | (ring.sum(axis=1) == 0) | (qd[:, 2] <= qd[:, 1])
        for (r, gi, bw, _, _), v in zip(queries, to_host(res).tolist()):
            ok[(r, gi, bw)] = bool(v)
    kept = []
    for r, gs in enumerate(groups):
        row = []
        for gi, g in enumerate(gs):
            best = g[0]
            for bw in sorted({q["bw"] for q in g}):
                if ok.get((r, gi, bw)):
                    best = min((q for q in g if q["bw"] == bw), key=lambda q: q["log10_p"])
                    break
            row.append(best)
        kept.append(row)
    return kept


def _frame_batch(state: dict, kept: list[list[dict]]) -> None:
    """Frame sync of every kept run, batched per (bw, sf) on the device, written into each run's "frame" dict:
    preamble (>= PRE_MIN identical symbols, +-1 bin, from the run's own argmax values), SFD (the first of two consecutive
    windows that dechirp as down-chirps with purity, searched in N/16 steps 1 to 3 symbols after the preamble: the
    preamble's grid can be off by up to half a symbol since identical chirps dechirp to one bin at any offset), then the
    preamble bin and the sync word read on that aligned grid. Ten integers per run come back."""
    xp = state["xp"]
    by: dict = {}
    for row in kept:
        for p in row:
            p["frame"] = {"preamble": 0}
            by.setdefault((p["bw"], p["sf"]), []).append(p)
    reads: list = []
    for (bw, sf), ps in by.items():
        M = 1 << sf
        N = css.OS * M
        z, var = state["z"][bw], state["var"][bw]
        am_all = state["am"][(bw, sf)]
        Wmax = am_all.shape[-1]
        n = len(ps)
        L = max(p["n"] for p in ps)
        meta = xp.asarray(np.array([[p["row"], p["g"], p["w0"], p["n"], p["grid"]] for p in ps], dtype=np.int64))
        rows, g, w0, ln, grid = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3], meta[:, 4]
        ar = xp.arange(L, dtype=xp.int64)[None, :]
        A = am_all[rows[:, None], g[:, None], xp.clip(w0[:, None] + ar, 0, Wmax - 1)]               # (n, L)
        inrun = ar < ln[:, None]
        # first i with PRE_MIN identical (+-1) symbols inside the run
        cond = xp.ones((n, L), dtype=bool)
        for t in range(PRE_MIN):
            sh = xp.clip(ar + t, 0, L - 1)
            cond &= (((A[xp.arange(n)[:, None], sh] - A + 1) % M) <= 2) & ((ar + t) < ln[:, None])
        has_pre = cond.any(axis=1)
        i0 = xp.argmax(cond, axis=1)
        a4 = A[xp.arange(n)[:, None], xp.clip(i0[:, None] + xp.arange(PRE_MIN)[None, :], 0, L - 1)]       # (n, PRE_MIN)
        pre_bin0 = a4[xp.arange(n), xp.argmax((a4[:, :, None] == a4[:, None, :]).sum(axis=2), axis=1)]  # their mode
        out_pre = (((A - pre_bin0[:, None] + 1) % M) > 2) | ~inrun | (ar < i0[:, None])
        out_pre &= ar >= i0[:, None]
        j0 = xp.where(out_pre.any(axis=1), xp.argmax(out_pre, axis=1), ln)
        # SFD candidates: 1 .. 3 symbols after the end of the identical symbols, N/16 steps
        step = max(1, N // 16)
        cand = xp.arange(N, 3 * N + 1, step, dtype=xp.int64)
        K = int(cand.shape[0])
        base = grid + (w0 + j0) * N
        c0 = base[:, None] + cand[None, :]                                         # (n, K)
        stw = xp.concatenate([c0, c0 + N], axis=1).reshape(-1)
        rw = xp.repeat(rows, 2 * K)
        Pd = css.folded_spectra(z, sf, stw, rw, ref=css.base_upchirp_ref(sf, xp))
        amd, lpd = css.window_scores(Pd)
        pud = css.window_purity(Pd, amd, var[rw])
        lpd = xp.where(pud >= PURITY_MIN, lpd, 0.0).reshape(n, 2, K)
        worst = lpd.max(axis=1)                                                    # (n, K)
        kbest = xp.argmin(worst, axis=1)
        sfd = has_pre & (worst[xp.arange(n), kbest] <= HIT_LOG10_P) & ((c0[xp.arange(n), kbest] - 2 * N) >= 0)
        s0 = c0[xp.arange(n), kbest]
        npre = xp.clip(j0 - i0, 1, 8)
        m = xp.arange(1, 9, dtype=xp.int64)[None, :]
        st_pre = s0[:, None] - (2 + m) * N                                         # (n, 8) preamble windows
        st_up = xp.concatenate([st_pre, (s0 - 2 * N)[:, None], (s0 - N)[:, None]], axis=1).reshape(-1)
        Pu = css.folded_spectra(z, sf, st_up, xp.repeat(rows, 10))
        amu, lpu = css.window_scores(Pu)
        amu, lpu = amu.reshape(n, 10), lpu.reshape(n, 10)
        valid_pre = (m <= npre[:, None]) & (st_pre >= 0)
        a8 = amu[:, :8]
        eq = (a8[:, :, None] == a8[:, None, :]) & valid_pre[:, None, :] & valid_pre[:, :, None]
        mode = a8[xp.arange(n), xp.argmax(eq.sum(axis=2), axis=1)]
        s1 = (amu[:, 8] - mode) % M
        s2 = (amu[:, 9] - mode) % M
        sw_ok = (s1 % 8 == 0) & (s2 % 8 == 0) & (lpu[:, 8] <= HIT_LOG10_P) & (lpu[:, 9] <= HIT_LOG10_P)
        sw = xp.where(sw_ok, ((s1 // 8) << 4) | (s2 // 8), -1)
        rep = ((A[:, 1:] == A[:, :-1]) & inrun[:, 1:]).sum(axis=1)                # repeated consecutive values
        # how alike the steps from one value to the next are (phase 17V): length of the mean of exp(2 pi j step / 2^SF)
        ph = (2.0 * math.pi / M) * (A[:, 1:] - A[:, :-1]).astype(xp.float64)
        on = inrun[:, 1:].astype(xp.float64)
        alike = xp.sqrt((xp.cos(ph) * on).sum(axis=1) ** 2 + (xp.sin(ph) * on).sum(axis=1) ** 2) / xp.maximum(on.sum(axis=1), 1.0)
        steps = xp.rint(1000.0 * alike).astype(xp.int64)
        reads.append(xp.stack([has_pre.astype(xp.int64), j0 - i0, sfd.astype(xp.int64), s0 + 2 * N + N // 4,
                               s0 - (2 + npre) * N, npre, mode, sw, rep, steps]))
    for ps, res in zip(by.values(), fr.fetch(*reads) if xp is not np else reads):       # the transfer: 10 ints per run
        for k, p in enumerate(ps):
            hp, pre, sf_ok, ds, ps0, npw, pbin, swd, nrep, nstep = (int(v) for v in res[:, k])
            p["rep_share"], p["steps_alike"] = nrep / max(p["n"] - 1, 1), nstep / 1000.0
            if not hp:
                continue
            sync = {"preamble": pre, "preamble_bin": pbin}
            if sf_ok:
                sync.update(sfd=True, data_start=ds, preamble_start=ps0, preamble_windows=npw)
                if swd >= 0:
                    sync["sync_word"] = swd
            p["frame"] = sync


def lora_structured(p: dict) -> bool:
    """What makes a run of dechirped windows a LoRa packet and not a strong signal that follows the chirp for a while: a
    frame (>= PRE_MIN identical symbols, then two down-chirp windows: the SFD), or a run of at least LONG_RUN data symbols
    (not one repeated value: at most half of its consecutive pairs equal, counted on the device in _scan's argmax; nor, phase
    17V, steps that are all alike. LoRa's payload is whitened, so the step from one symbol value to the next is uniform over
    the 2^SF bins: the mean of exp(2 pi j step / 2^SF) over n steps is longer than r with probability exp(-n r^2), 0.5 % for
    the shortest run at STEPS_ALIKE_MAX. A chirp sweeping again and again with another period falls into the next window
    about the same number of bins further on: 0.8 to 1 on the audit's sweeps)."""
    if p["frame"].get("sfd"):
        return True
    return p["n"] >= LONG_RUN and p.get("rep_share", 0.0) <= 0.5 and p.get("steps_alike", 0.0) <= STEPS_ALIKE_MAX


def _link(packets: list[dict]) -> list[dict]:
    """A run of data symbols that starts after a framed run's preamble / sync windows and at most 4 symbols past its data
    start (same BW / SF) is that frame's data: it joins the framed packet (no window of the two is shared)."""
    used: set[int] = set()
    merged: dict[int, dict] = {}
    for i, p in enumerate(packets):
        ds = p["frame"].get("data_start")
        if ds is None:
            continue
        N = css.OS * (1 << p["sf"])
        p_end = p["grid"] + p["w1"] * N
        for j, q in enumerate(packets):
            if j == i or j in used or j in merged or q["bw"] != p["bw"] or q["sf"] != p["sf"] or q["frame"].get("data_start") is not None:
                continue
            q_start = q["grid"] + q["w0"] * N
            if p_end <= q_start <= ds + 4 * N:
                used.add(j)
                n2, s2 = p["n"] + q["n"], p["sum_lp"] + q["sum_lp"]
                p = dict(p, t1=max(p["t1"], q["t1"]), n=n2, sum_lp=s2, data_run=q, log10_p=packet_log10_p_sum(n2, s2))
                break
        merged[i] = p
    return [merged.get(i, p) for i, p in enumerate(packets) if i not in used]


def packet_events(packets: list[dict], fc: float, f_off: float) -> list:
    out = []
    for k, p in enumerate(packets):
        sync = p["frame"]
        out.append(span_event(p["t0"], p["t1"], fc + f_off, p["bw"], "LoRa packet", log10_p=float(p["log10_p"]), group=k,
                              stats={"bw": p["bw"], "sf": p["sf"], "windows": int(p["n"]),
                                     "preamble": int(sync.get("preamble", 0)), "sfd": bool(sync.get("sfd", False))},
                              emission=None if sync.get("sfd") else (None, None, fc + f_off - 0.5 * p["bw"], fc + f_off + 0.5 * p["bw"])))      # (symbols alone: no first or last one)
    return out


class LoraVerifier(fr.DeviceRows, Verifier):
    """LoRa CSS: dechirped symbol runs at one BW / SF, preamble, sync word, SFD."""

    waveform_id = WAVEFORM_ID
    name = "LoRa CSS (LoRaWAN US915 and other LoRa in 902-928 MHz)"
    bandwidth_hz = 500e3
    oversample = 2.5
    centre_rule = "box"
    min_snr_db = -10.0
    cost = 6.0
    signature = ("runs of >= 3 consecutive symbol windows whose dechirped spectrum (2 samples per chip, pre- and post-wrap "
                 "halves folded) puts its power in one of 2^SF bins, at one BW (62.5 / 125 / 250 / 500 kHz) and SF (5-12), "
                 "on one symbol grid; inside a run the preamble, sync word and the 2.25 down-chirps")
    false_alarm = ("per window: union over 2^SF bins of P(Gamma(2) / mean of 2^SF - 1 other Gamma(2) > x) (exact for white "
                   "noise); per packet: gamma tail of the product of its window p-values; poisson_bound over the packets "
                   "with N = sum over BW x SF x 8 grid offsets of W^2 (starts x lengths). Other waveforms: hits need purity "
                   ">= 0.45 and a packet a frame (preamble + SFD) or >= 16 data symbols that neither repeat one value nor advance by "
                   "one step (a repeated sweep does); 0 verified of 31 other test "
                   "transmitters at 20 dB and of 25 noise records")
    sources = ("Semtech AN1200.22 LoRa modulation basics", "LoRa Alliance RP002-1.0.4 US902-928",
               "gr-lora_sdr (EPFL): modulate_impl.cc, fft_demod_impl.cc")
    evidence_form = "events"            # one event per LoRa packet (run of dechirped symbols), log10_p its own bound
    extent = Extent(DECODED, 0.0, "the spreading bandwidth the packet was dechirped at", BURST, "first preamble symbol to the last data symbol, to one symbol")

    row_bytes_factor = 12.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        cp = xp_of(X[0])
        x = cp.zeros((len(X), int(nv.max())), dtype=cp.complex64)
        for i, (y, n) in enumerate(zip(X, nv.tolist())):
            x[i, :n] = y[:n]
        return self.verify_batch(x, fs, [r.fc for r in rows], n_valid=nv)

    def verify_iq(self, iq, fs, fc):
        return self.verify_batch(iq, fs, [fc])[0]

    def verify_batch(self, x, fs: float, fcs, n_valid=None) -> list:
        """Batched stage 2: rows of x ((R, N) or (N,), NumPy or CuPy) cut at fs around carriers fcs (R,), valid lengths
        n_valid (R,): one VerifyResult per row (times relative to the row's start), the device state shared by their
        handoffs (stage 3 decodes the whole batch from it without searching again)."""
        x2 = x if x.ndim == 2 else x[None, :]
        packets, st = search_batch(x2, fs, n_valid)
        fcs = np.broadcast_to(np.asarray(fcs, dtype=np.float64), (x2.shape[0],))
        return [self._result_of(packets[r], st, r, float(fcs[r])) for r in range(x2.shape[0])]

    def _result_of(self, packets: list[dict], st: dict, r: int, fc: float):
        f_off = float(st["f_off"][r])
        batch = {} if st["xp"] is np else {"_batch": st}      # stage 3 decodes the rows of one device call together
        events = packet_events(packets, fc, f_off)
        search_size = {"n": float(st["n"][r])}
        meas = {"carrier_offset_hz": round(f_off), "packets": len(packets), "dechirp_runs": int(st["runs"][r])}
        if not packets:
            return self.result(None, 0.0, "no dechirped symbol run", meas, {"_packets": [], "f_off": f_off, "_state": st, "_row": r, **batch},
                               events=events, search=search_size)
        best = packets[0]
        fr = best["frame"]
        sw = fr.get("sync_word")
        good = [p for p in packets if poisson_bound([p["log10_p"]], search_size["n"]) <= VERIFY_MAX_LOG10_PFA]
        meas.update({"bw_hz": best["bw"], "sf": best["sf"], "symbols": int(best["n"]), "preamble_symbols": fr.get("preamble", 0),
                     "sync_word": (f"0x{sw:02X}" if sw is not None else None), "sfd": bool(fr.get("sfd", False)),
                     "t_s": round(best["t0"], 4), "verified_packets": len(good)})
        pfa = self.bound_events(events, search_size)
        ev = (f"LoRa {best['bw'] / 1e3:g} kHz SF{best['sf']}: {best['n']} dechirped symbols"
              + (f", preamble of {fr['preamble']}" if fr.get("preamble") else "")
              + (f", sync word 0x{sw:02X} ({SYNC_WORDS.get(sw, 'other')})" if sw is not None else "")
              + (", SFD" if fr.get("sfd") else "") + f"; {len(packets)} packet(s), log10 Pfa {pfa:.1f}")
        handoff = {"_packets": packets, "f_off": f_off, "packets": len(packets), "runs": st["runs"][r], "_state": st, "_row": r, **batch}
        return self.result(pfa, score=float(-pfa), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=search_size)


VERIFIER = LoraVerifier()
