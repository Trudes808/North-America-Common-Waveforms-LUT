"""LTE downlink, signature: the primary sync signal (3 Zadoff-Chu roots) repeating every 5 ms, and the SSS behind it.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions):

  front_end(iq, fs)   the central 1.08 MHz at 1.92 MSps (Fourier resampling of at most MAX_RECORD_S, unit power),
                      the normalised correlation |corr|^2 / (|x|^2 |p|^2) with the 3 PSS roots x 3 carrier-offset
                      hypotheses (-5, 0, +5 kHz), on NumPy or CuPy (nacw.core.dsp.correlate.xcorr_bank)
  search(fe)          fold: the correlation summed over K <= 16 half-frames at each offset modulo 9600 samples (5 ms),
                      normalised by the mean of the neighbouring offsets (CFAR, guard 6, 2 x 256 reference offsets);
                      per root the two best offsets are candidate cells (a carrier holds several cells, often
                      time-synchronised: 751 MHz on air has NID2 0, 1 and 2 at one offset); for each: the PSS
                      positions, the carrier offset from the phase between the two halves of the PSS, the SSS decoded
                      coherently (channel from the PSS of the same half-frame, smoothed over 9 subcarriers) and summed
                      over the half-frames for 168 NID1 x 2 frame parities x FDD / TDD -> PCI, duplex, 10 ms frame
                      timing; up to 4 verified cells, strongest PSS first
  VERIFIER            LteDownlinkVerifier: verified when the fold bound is <= 1e-4 AND the SSS decodes (z >= 6)

Evidence (phase 5F): "window". The PSS fold (CFAR-normalised over the neighbouring offsets, the largest of the K terms
dropped) and the SSS summed over the half-frames are statements about the whole analysed record (the first
MAX_RECORD_S of the cut): a verified result lists one window event over that record (search["window_s"]) on the
central 1.08 MHz, log10_p = the bound, identity = the cell (PCI, NID1, NID2, duplex). An LTE carrier is an always-on
track, which owns the window.

False alarm (the bound): under noise the normalised correlation power c of one 128-sample window is Beta(1, N-1)
(N = effective dimension, >= 62 for the PSS band), so (N-1) c / (N c_mean) is dominated by a unit exponential and the
sum of K disjoint half-frames by an Erlang(K) variable. The statistic is x = K F(m) / ref(m), F the fold at offset m,
ref the CFAR mean of the fold around m (so a coloured or bursty background is normalised away). The bound drops the
largest of the K terms (the K - 1 smallest of K exponentials sum to less than an Erlang(K - 1) variable), so one
strong PSS occurrence without its 5 ms repetition cannot verify; it keeps a 10 % margin for the estimation of ref and
the Beta tail, and counts every hypothesis searched:
    log10 Pfa = log10(15 carriers x 9 templates x 9600 offsets) + log10 P(Erlang(K - 1) > 0.9 (x - y_max)).
Typical: K = 12 half-frames (60 ms), a 10 dB carrier gives x ~ 600 (log10 Pfa < -200); -5 dB gives x ~ 170 (-40).
The legacy single-peak test (normalised correlation power 0.08: P(Beta(1, 127) > 0.08) = 2.5e-5 per window) gives
~6 chance peaks per 40 ms record over 3 roots; it is reported (`single_peaks`) but not used. The SSS is an extra
condition, not counted: the best of 672 hypotheses at z >= 6 standard deviations of the others (NID1 sharing m0 or
m1 with it excluded when a second cell is looked for). Measured rates: `LteDownlinkVerifier.false_alarm`.

lte_candidates() (the carrier centres of a merged or cut box: occupied blocks of the box PSD on the 100 kHz raster) is
the verifier's (and the demodulator's) centre rule; the legacy cap `out[:max(max_cands, 30)]` is fixed to min.

Sources: 3GPP TS 36.211 V19.3.0 4 (frame structure), 6.11.1 (PSS: Zadoff-Chu roots 25 / 29 / 34, 62 subcarriers
around DC, last symbol of slots 0 / 10 FDD, third symbol of subframes 1 / 6 TDD), 6.11.2 (SSS m-sequences, m0 / m1 of
NID1, subframe 0 / 5 swap, FDD one symbol / TDD three symbols before the PSS), 6.12 (normal CP 160 / 144 Ts = 10 / 9
samples at 1.92 MSps); 36.101 5.7.3 (100 kHz raster). Moved from the legacy decode_lte / lte_candidates.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.channels import centres_for
from ...core.dsp.correlate import xcorr_bank
from ...core.dsp.resample import resample_to
from ...core.dsp.spectral import scipy_welch_twosided
from ...core.memo import copy_result, source_memo
from ...core.types import OutOfSpan
from ..base import Verifier, log10_gamma_tail

WAVEFORM_ID = "lte_downlink"

LTE_FS = 1.92e6
LTE_N = 128
LTE_CP = 9                     # normal CP at 1.92 MSps (symbols 1-6 of a slot); symbol 0 has 10
LTE_CP0 = 10
LTE_SYM = LTE_N + LTE_CP
LTE_SLOT = 960
LTE_HALF_FRAME = 9600          # 5 ms
LTE_FRAME = 19200
PSS_ROOTS = (25, 29, 34)
SSS_LAG = {"FDD": LTE_SYM, "TDD": 3 * LTE_SYM + 1}          # PSS useful start - SSS useful start
FRAME_TO_PSS = {"FDD": 832, "TDD": 2204}                     # frame start -> PSS useful start (subframe 0 / 1)
CFO_GRID_HZ = (-5000.0, 0.0, 5000.0)                         # residual <= 2.5 kHz: <= 0.7 dB correlation loss
MAX_HALF_FRAMES = 16
MAX_RECORD_S = 0.1
CFAR_GUARD = 6
CFAR_REF = 256
X_MARGIN = 0.9
SSS_MIN_Z = 6.0
H_SMOOTH = 9                   # subcarriers averaged in the PSS channel estimate
FFT_BACKOFF = 2                # FFT windows start this many samples inside the cyclic prefix
MAX_CARRIERS = 15              # lte_candidates cap: carriers a verifier may try for one box (counted in the bound)
LEGACY_PEAK = 0.08             # the legacy single-window threshold on the normalised correlation power (reported only)
MAX_CELLS = 4                  # verified cells kept per carrier (strongest PSS first)
CENTRE_RULE = "grid:100e3"     # the 100 kHz raster around the box centre, widened by the detector resolution
PSS_BINS = np.concatenate([np.arange(-31, 0), np.arange(1, 32)])


# ------------------------------------------------------------------------------------------ PSS / SSS sequences
def lte_pss_freq(nid2: int) -> np.ndarray:
    u = PSS_ROOTS[nid2]
    n = np.arange(62)
    d = np.where(n <= 30, np.exp(-1j * np.pi * u * n * (n + 1) / 63), np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63))
    return d.astype(np.complex128)


def lte_place_center(seq62: np.ndarray, N: int) -> np.ndarray:
    """Place 62 values on subcarriers -31..-1, 1..31 of an N-point grid (bin 0 = DC)."""
    X = np.zeros(N, dtype=np.complex128)
    X[PSS_BINS % N] = seq62
    return X


def lte_pss_time(nid2: int) -> np.ndarray:
    return np.fft.ifft(lte_place_center(lte_pss_freq(nid2), LTE_N)) * math.sqrt(LTE_N)


def _mseq(taps_fn) -> np.ndarray:
    x = [0, 0, 0, 0, 1]
    for i in range(26):
        x.append(taps_fn(x, i))
    return 1 - 2 * np.array(x, dtype=np.float64)


_S = _mseq(lambda x, i: (x[i + 2] + x[i]) % 2)
_C = _mseq(lambda x, i: (x[i + 3] + x[i]) % 2)
_Z = _mseq(lambda x, i: (x[i + 4] + x[i + 2] + x[i + 1] + x[i]) % 2)


def lte_sss_m0m1(nid1: int) -> tuple[int, int]:
    qp = nid1 // 30
    q = (nid1 + qp * (qp + 1) // 2) // 30
    mp = nid1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    return m0, m1


LTE_M_TO_NID1 = {lte_sss_m0m1(n): n for n in range(168)}


def lte_sss_freq(nid1: int, nid2: int, subframe: int) -> np.ndarray:
    m0, m1 = lte_sss_m0m1(nid1)
    n = np.arange(31)
    s0 = _S[(n + m0) % 31]
    s1 = _S[(n + m1) % 31]
    c0 = _C[(n + nid2) % 31]
    c1 = _C[(n + nid2 + 3) % 31]
    z0 = _Z[(n + (m0 % 8)) % 31]
    z1 = _Z[(n + (m1 % 8)) % 31]
    d = np.zeros(62, dtype=np.complex128)
    if subframe == 0:
        d[0::2] = s0 * c0
        d[1::2] = s1 * c1 * z0
    else:
        d[0::2] = s1 * c0
        d[1::2] = s0 * c1 * z1
    return d


_SSS_BANK: dict[int, np.ndarray] = {}


def _sss_bank(nid2: int) -> np.ndarray:
    """(2, 168, 62) real SSS templates of subframe 0 / 5 for every NID1."""
    if nid2 not in _SSS_BANK:
        _SSS_BANK[nid2] = np.array([[lte_sss_freq(n1, nid2, sf).real for n1 in range(168)] for sf in (0, 5)])
    return _SSS_BANK[nid2]


def _pss_bank(fs: float) -> np.ndarray:
    """(3 roots x len(CFO_GRID_HZ), 128) time templates, root-major."""
    j = np.arange(LTE_N)
    return np.array([lte_pss_time(r) * np.exp(2j * np.pi * f * j / fs) for r in range(3) for f in CFO_GRID_HZ],
                    dtype=np.complex64)


# ------------------------------------------------------------------------------------------ carrier candidates
def lte_candidates(cap, fc_box: float, bw_box: float, max_cands: int = MAX_CARRIERS) -> list[float]:
    """Carrier centres inside a (possibly merged or cut) box: occupied blocks >= 1 MHz in the box's PSD, each
    snapped to the 100 kHz raster with its neighbours; falls back to the raster around the box centre. At most
    min(max_cands, 30) centres (the legacy code capped with max, so the limit never applied)."""
    bw = max(bw_box, 1.4e6)
    nmax = 1 << 21
    try:
        # only the first 2^21 samples enter the PSD: extract a little more than that (power-of-2 decimation keeps
        # fs below 2 x 1.3 x bw), not the whole recording
        y, fs, _ = cap.extract(fc_box, bw, oversample=1.3, t0=0.0, t1=min(cap.duration, 2.2 * nmax / (1.3 * bw)))
    except OutOfSpan:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    y = to_host(y)
    if len(y) < 4096:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    nseg = 1 << int(round(math.log2(max(fs / 15e3, 64))))
    f, P = scipy_welch_twosided(y[: min(len(y), nmax)], fs, nseg)          # scipy.signal.welch, bit for bit, batched
    f, P = np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(P) + 1e-30)
    keep = np.abs(f) <= 0.5 * bw * 1.1
    f, P = f[keep], P[keep]
    floor = float(np.percentile(P, 10))
    occ = P > floor + 6.0
    bin_hz = fs / nseg
    cands: list[float] = []
    i, n = 0, len(occ)
    while i < n:
        if occ[i]:
            j = i
            gap = 0
            while j < n and (occ[j] or gap < 10):
                gap = 0 if occ[j] else gap + 1
                j += 1
            j -= gap
            width = (j - i) * bin_hz
            if width >= 1.0e6:
                lo_edge, hi_edge = fc_box + f[i], fc_box + f[j - 1]
                centres = [0.5 * (lo_edge + hi_edge)]
                # a block wider than one carrier may be several merged carriers: standard widths from either edge
                for occ_w in (4.5e6, 9.0e6, 13.5e6, 18.0e6):
                    if width >= occ_w + 2.0e6:
                        centres += [lo_edge + occ_w / 2, hi_edge - occ_w / 2]
                for centre in centres:
                    base = round(centre / 100e3) * 100e3
                    cands += [base - 100e3, base, base + 100e3]
            i = j
        else:
            i += 1
    if not cands:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    out = []
    for c in cands:
        if all(abs(c - o) > 1.0 for o in out):
            out.append(c)
    return out[:min(max_cands, 30)]


def occupied_block(cap, fc: float, span_hz: float, t0: float = 0.0, t1: float | None = None, min_db: float = 3.0,
                   near_hz: float = 150e3) -> tuple[float, float] | None:
    """(lo, hi) absolute Hz of the occupied block of the PSD (lte_candidates' method: bins above the 10th percentile +
    `min_db`, gaps of up to 10 bins bridged) that holds the occupied bin nearest `fc` (within `near_hz`: an LTE carrier
    leaves its DC subcarrier empty), searched over `span_hz` centred on it; None when there is none. The live loop sizes a
    verified carrier's channel with it when no MIB gave the bandwidth (a weak 5 MHz carrier sits 4-6 dB above the
    floor, under lte_candidates' 6 dB)."""
    try:
        y, fs, _ = cap.extract(fc, span_hz, oversample=1.3, t0=t0, t1=t1)
    except OutOfSpan:
        return None
    y = to_host(y)
    if len(y) < 4096:
        return None
    nseg = 1 << int(round(math.log2(max(fs / 15e3, 64))))
    f, P = scipy_welch_twosided(y[: min(len(y), 1 << 21)], fs, nseg)
    f, P = np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(P) + 1e-30)
    keep = np.abs(f) <= 0.5 * span_hz
    f, P = f[keep], P[keep]
    occ = P > float(np.percentile(P, 10)) + float(min_db)
    near = np.flatnonzero(occ & (np.abs(f) <= near_hz))
    if not len(near):
        return None
    k = int(near[np.argmin(np.abs(f[near]))])
    lo, hi, gap = k, k, 0
    while lo > 0 and (occ[lo - 1] or gap < 10):
        gap = 0 if occ[lo - 1] else gap + 1
        lo -= 1
    lo += gap
    gap = 0
    while hi < len(occ) - 1 and (occ[hi + 1] or gap < 10):
        gap = 0 if occ[hi + 1] else gap + 1
        hi += 1
    hi -= gap
    return fc + float(f[lo]), fc + float(f[hi])


def carrier_candidates(em) -> list[float]:
    """lte_candidates of an emission's box, computed once per recording and box (every track of a carrier, the
    verifier and the demodulator, LTE-M through the LTE verifier, ask for the same box's centres)."""
    memo = source_memo(em.source, "lte_candidates", 256)
    key = (float(em.fc), float(em.bw))
    hit = memo.get(key)
    if hit is None:
        hit = tuple(lte_candidates(em.source, em.fc, em.bw))
        memo.put(key, hit)
    return list(hit)


# ------------------------------------------------------------------------------------------ front end and search
@dataclass
class LteFront:
    x: object                 # 1.92 MSps complex64, unit mean power (NumPy or CuPy)
    fs: float                 # its exact rate (Fourier resampling: within one sample over the record)
    c2: object                # (9, W) normalised correlation power with the PSS templates (root-major x CFO grid)


def front_end(iq, fs: float) -> LteFront:
    """The first MAX_RECORD_S of the band at 1.92 MSps and its correlation with the 9 PSS templates."""
    xp = xp_of(iq)
    n_in = min(len(iq), int(math.ceil(MAX_RECORD_S * fs)))
    x, fs_x = resample_to(iq[:n_in], fs, LTE_FS, method="fft")
    x = x.astype(xp.complex64)
    p = float(xp.mean(xp.abs(x) ** 2)) if len(x) else 0.0
    x = (x / math.sqrt(p)).astype(xp.complex64) if p > 0 else x
    if len(x) < 2 * LTE_HALF_FRAME + LTE_N:
        return LteFront(x, fs_x, xp.zeros((len(PSS_ROOTS) * len(CFO_GRID_HZ), 0), dtype=xp.float32))
    c = xcorr_bank(x, xp.asarray(_pss_bank(fs_x)))
    return LteFront(x, fs_x, (c * c).astype(xp.float32))


def _windows(x_host: np.ndarray, starts, cfo: float, fs: float) -> np.ndarray:
    """FFTs (n, 128) of the windows starting at `starts`, carrier offset removed (phase from the absolute index)."""
    st = np.asarray(starts, dtype=np.int64)
    idx = st[:, None] + np.arange(LTE_N)[None, :]
    w = x_host[idx] * np.exp(-2j * np.pi * cfo * idx / fs)
    return np.fft.fft(w, axis=1) / math.sqrt(LTE_N)


def _smooth(h: np.ndarray, w: int) -> np.ndarray:
    """Moving average over the last axis (shorter windows at the edges)."""
    k = np.ones(w)
    num = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), -1, h)
    den = np.convolve(np.ones(h.shape[-1]), k, mode="same")
    return num / den


def pss_bound(x_stat: float, y_max: float, K: int, n_hyp: int) -> float:
    """log10 Pfa of a fold statistic x over K half-frames whose largest single term is y_max: the sum of the K - 1
    smallest of K unit exponentials is stochastically below Erlang(K - 1), so dropping the largest term keeps the
    bound valid and makes one strong PSS occurrence (no 5 ms repetition) insufficient."""
    return min(0.0, math.log10(n_hyp) + log10_gamma_tail(K - 1, X_MARGIN * max(x_stat - y_max, 0.0)))


def _cell(fe: LteFront, xh: np.ndarray, t: int, m0: int, x_stat: float, y_max: float, K: int, n_hyp: int) -> list[dict]:
    """One PSS peak (template t, offset m0): its bound, positions, carrier offset and SSS decode. One cell dict, or
    two when a second SSS hypothesis (another NID1: two synchronised cells sharing NID2) also passes."""
    xp = xp_of(fe.c2)
    HF, n = LTE_HALF_FRAME, len(xh)
    nid2, cfo_hyp = t // len(CFO_GRID_HZ), CFO_GRID_HZ[t % len(CFO_GRID_HZ)]
    log10_pfa = pss_bound(x_stat, y_max, K, n_hyp)
    pos = [m0 + HF * k for k in range((n - LTE_N - m0) // HF + 1)] if n - LTE_N - m0 >= 0 else []
    c2_at = to_host(fe.c2[t, xp.asarray(np.array(pos, dtype=np.int64))]) if pos else np.zeros(0)
    cell = {"stat": x_stat, "stat_max_term": y_max, "log10_pfa": log10_pfa, "nid2": nid2, "cfo_template_hz": cfo_hyp,
            "offset": m0, "pss_pos": pos,
            "pss_c2": [round(float(v), 4) for v in c2_at], "single_peaks": int(np.sum(c2_at > LEGACY_PEAK)), "cfo_hz": 0.0,
            "sss_ok": False, "sss_z": 0.0}
    if not pos:
        return [cell]
    # carrier offset: phase between the two halves of the PSS (unambiguous within +-15 kHz)
    pss_t = lte_pss_time(nid2)
    idx = np.array(pos)[:, None] + np.arange(LTE_N)[None, :]
    wv = xh[idx] * np.conj(pss_t)[None, :]
    acc = np.sum(wv[:, 64:].sum(axis=1) * np.conj(wv[:, :64].sum(axis=1)))
    cfo = float(np.angle(acc) * fe.fs / (2 * np.pi * 64)) if abs(acc) > 0 else 0.0
    cell["cfo_hz"] = cfo
    good = [p for p in pos if p - SSS_LAG["TDD"] - FFT_BACKOFF >= 0]
    if not good:
        return [cell]
    # SSS: coherent with the PSS channel of the same half-frame, summed over the half-frames
    kb = PSS_BINS % LTE_N
    g = np.array(good)
    Yp = _windows(xh, g - FFT_BACKOFF, cfo, fe.fs)[:, kb]
    H = _smooth(Yp * np.conj(lte_pss_freq(nid2))[None, :], H_SMOOTH)
    D = _sss_bank(nid2).reshape(336, 62)
    S = np.zeros((2, 2, 168))
    for di, duplex in enumerate(("FDD", "TDD")):
        Ys = _windows(xh, g - SSS_LAG[duplex] - FFT_BACKOFF, cfo, fe.fs)[:, kb]
        sc = (np.real(Ys * np.conj(H)) @ D.T).reshape(len(g), 2, 168)           # (half-frames, sf 0 / 5, nid1)
        for par in (0, 1):
            sf = (np.arange(len(g)) + par) % 2                                      # 0: subframe 0, 1: subframe 5
            S[di, par] = sc[np.arange(len(g)), sf].sum(axis=0)
    flat = S.reshape(-1)
    order = np.argsort(flat)[::-1]
    out = []
    j0 = pos.index(good[0])
    for rank in (0, 1):
        rest = np.delete(flat, order[: rank + 1])
        z = float((flat[order[rank]] - np.mean(rest)) / (float(np.std(rest)) or 1e-30))
        di, par, nid1 = (int(v) for v in np.unravel_index(order[rank], S.shape))
        if rank == 1 and (z < SSS_MIN_Z or set(lte_sss_m0m1(nid1)) & set(lte_sss_m0m1(out[0]["nid1"]))):
            break                     # a NID1 sharing m0 or m1 with the first matches half of its SSS: not a second cell
        # pos[k] is subframe 0 (FDD) / 1 (TDD) when (k + sf0_parity) is even
        out.append(dict(cell, sss_z=z, sss_ok=bool(z >= SSS_MIN_Z), nid1=nid1, pci=3 * nid1 + nid2,
                        duplex=("FDD", "TDD")[di], sf0_parity=int((par - j0) % 2), sss_half_frames=len(good), sss_rank=rank))
    return out


def cell_verified(c: dict) -> bool:
    return c["log10_pfa"] <= -4.0 and bool(c.get("sss_ok"))


def search(fe: LteFront) -> dict | None:
    """The PSS fold (CFAR statistic of every template and offset modulo 5 ms); per root the two best offsets (at
    least 2 guards apart) are candidate cells, each with its PSS positions, carrier offset and SSS decode.
    Returns the strongest verified cell (else the strongest candidate) with `cells` = every verified cell, strongest
    PSS first (several cells share a carrier: reuse 1, often time-synchronised). None when the record holds fewer
    than 2 half-frames."""
    xp = xp_of(fe.c2)
    T, W = fe.c2.shape
    K = min(W // LTE_HALF_FRAME, MAX_HALF_FRAMES)
    if K < 2:
        return None
    HF, G, R = LTE_HALF_FRAME, CFAR_GUARD, CFAR_REF
    F = fe.c2[:, :K * HF].reshape(T, K, HF).sum(axis=1, dtype=xp.float64)
    pad = G + R
    Fp = xp.concatenate([F[:, -pad:], F, F[:, :pad]], axis=1)
    cs = xp.concatenate([xp.zeros((T, 1), dtype=xp.float64), xp.cumsum(Fp, axis=1)], axis=1)
    m = xp.arange(HF)
    outer = cs[:, m + 2 * pad + 1] - cs[:, m]
    inner = cs[:, m + pad + G + 1] - cs[:, m + pad - G]
    ref = (outer - inner) / (2 * R)
    ref = to_host(xp.maximum(ref, 1e-30))
    st = (K * to_host(F) / ref).reshape(len(PSS_ROOTS), len(CFO_GRID_HZ), HF)
    n_hyp = MAX_CARRIERS * T * HF
    best_t, per_root = st.argmax(axis=1), st.max(axis=1)
    cands = []
    for r in range(len(PSS_ROOTS)):
        row = per_root[r].copy()
        for _ in range(2):
            m0 = int(np.argmax(row))
            cands.append((float(row[m0]), r * len(CFO_GRID_HZ) + int(best_t[r, m0]), m0))
            row[(m0 + np.arange(-2 * G, 2 * G + 1)) % HF] = -np.inf
    cands.sort(key=lambda c: -c[0])
    xh = to_host(fe.x)
    first, cells = None, []
    for x_stat, t, m0 in cands:
        if first is not None and pss_bound(x_stat, 0.0, K + 1, n_hyp) > -4.0:
            break                                                    # the rest cannot verify (a looser bound already fails)
        terms = to_host(fe.c2[t, xp.asarray(m0 + HF * np.arange(K))]) * K / ref[t, m0]
        for c in _cell(fe, xh, t, m0, x_stat, float(terms.max()), K, n_hyp):
            first = first or c
            if cell_verified(c) and all(c["pci"] != o["pci"] for o in cells) and len(cells) < MAX_CELLS:
                cells.append(c)
    res = dict(cells[0] if cells else first)
    res.update({"cells": cells, "half_frames": K, "hypotheses": n_hyp})
    return res


def frame_starts(res: dict) -> list[int]:
    """Start samples (1.92 MSps) of the radio frames whose subframe-0 PSS / SSS were found (may be negative)."""
    off = FRAME_TO_PSS[res["duplex"]]
    return [p - off for k, p in enumerate(res["pss_pos"]) if (k + res["sf0_parity"]) % 2 == 0]


# ------------------------------------------------------------------------------------------ verifier
class LteDownlinkVerifier(Verifier):
    """PSS 5 ms fold (Erlang bound) + coherent SSS decode of an LTE carrier's central 1.08 MHz."""

    waveform_id = WAVEFORM_ID
    name = "LTE downlink (PSS / SSS)"
    bandwidth_hz = 1.08e6
    oversample = 1.8
    centre_rule = CENTRE_RULE
    min_snr_db = -6.0
    min_duration_s = 0.011
    cost = 2.0
    signature = ("PSS (Zadoff-Chu root 25 / 29 / 34, 62 subcarriers) folded over <= 16 half-frames at one offset modulo "
                 "5 ms (CFAR-normalised, 3 roots x 3 carrier-offset templates), then the SSS (168 NID1 x subframe 0/5 x "
                 "FDD/TDD) decoded coherently against the PSS channel at z >= 6")
    false_alarm = ("Erlang bound: log10 Pfa = log10(15 carriers x 9 templates x 9600 offsets) + log10 P(Erlang(K-1) > 0.9 "
                   "(x - largest term)), x = K x fold / CFAR mean of the fold (one PSS occurrence alone cannot verify); the "
                   "SSS (z >= 6 of 672 hypotheses) is an extra condition, not counted. Measured: 300 noise records (60 / 100 "
                   "ms): 0 verified, the bound never below 0 (largest x 45 at K 12-16), largest SSS z 4.2; the other 11 "
                   "waveforms' synthetic frames at 20 dB on the LTE channel (5 cases each, all carrier candidates): 0 "
                   "verified, lowest bound -0.5 (DECT, 5 ms TDD bursts)")
    sources = ("3GPP TS 36.211 V19.3.0 sections 4, 6.11.1, 6.11.2, 6.12", "3GPP TS 36.101 5.7.3 (100 kHz raster)")

    evidence_form = "window"          # the PSS fold and the SSS sum are statements about the whole analysed record

    def bound_events(self, events, search):
        """The window's bound when the window event is in the set (the fold is not divisible into half-frames: its CFAR
        reference and the SSS sum are measured on the whole record), else None."""
        ps = [e.log10_p for e in events if e.window and e.log10_p is not None]
        return min(ps) if ps else None

    def centres(self, em, cand=None):
        """Carrier centres from the box's PSD (merged or cut boxes hold several carriers), not the box centre."""
        return carrier_candidates(em)

    def verify(self, em, cand=None):
        """The base loop over the carrier centres, remembered per recording and emission (box, window, SNR): LTE-M
        runs this verifier (and the demodulator) on the emission lte_downlink was just given, and gets the same result
        without the search (handoff["_memo"] names it, so the demodulator's result is shared too). The result does
        not depend on `cand` (the centres come from the box's PSD)."""
        t0 = time.time()
        memo = source_memo(em.source, WAVEFORM_ID + "/verify", 8)
        key = (float(em.f_lo), float(em.f_hi), em.t0, em.t1, em.snr_db)
        hit = memo.get(key)
        if hit is None:
            hit = super().verify(em, cand)
            memo.put(key, hit)
            return copy_result(hit, handoff={**hit.handoff, "_memo": key})
        return copy_result(hit, handoff={**hit.handoff, "_memo": key}, seconds=time.time() - t0)

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        res = search(fe)
        if res is None:
            return self.result(None, evidence=f"record shorter than 2 half-frames ({len(fe.x) / fe.fs * 1e3:.1f} ms)")
        K, x, pfa = res["half_frames"], res["stat"], res["log10_pfa"]
        pss_ok = pfa <= -4.0
        meas = {"carrier_offset_hz": round(res["cfo_hz"]), "pss_stat": round(x, 1), "pss_log10_pfa": round(pfa, 1),
                "half_frames": K, "nid2": res["nid2"], "pss_offset_samples": res["offset"], "single_peaks": res["single_peaks"],
                "sss_z": round(res["sss_z"], 1)}
        if "nid1" in res:
            meas.update({"nid1": res["nid1"], "pci": res["pci"], "duplex": res["duplex"]})
            fst = frame_starts(res)
            fst = [f for f in fst if f >= 0]
            if fst:
                meas["frame_start_s"] = round(fst[0] / fe.fs, 6)
        handoff = {"_front_end": fe, "_search": res, "nid2": res["nid2"], "cfo_hz": round(res["cfo_hz"], 1),
                   "pss_pos": list(res["pss_pos"]), "fs_lte": fe.fs}
        size = {"window_s": len(fe.x) / fe.fs}                        # the record the fold and the SSS analysed
        if res["cells"]:
            pcis = [c["pci"] for c in res["cells"]]
            meas["cells"] = pcis
            handoff.update({"pci": res["pci"], "nid1": res["nid1"], "duplex": res["duplex"], "sf0_parity": res["sf0_parity"],
                            "cells": pcis})
            ev = (f"LTE PSS root {PSS_ROOTS[res['nid2']]} (NID2 {res['nid2']}) at one offset modulo 5 ms over {K} half-frames "
                  f"(x {x:.0f}, log10 Pfa {pfa:.1f}), SSS z {res['sss_z']:.1f} -> PCI {res['pci']} (NID1 {res['nid1']}, "
                  f"{res['duplex']}), CFO {res['cfo_hz']:.0f} Hz" + (f"; cells {pcis}" if len(pcis) > 1 else ""))
            idn = {"pci": int(res["pci"]), "nid1": int(res["nid1"]), "nid2": int(res["nid2"]), "duplex": res["duplex"]}
            events = [self.window_event(fc, 0.0, size["window_s"], log10_p=pfa, identity=idn)]
            return self.result(self.bound_events(events, size), score=x, evidence=ev, measurements=meas, handoff=handoff,
                               events=events, search=size)
        why = (f"PSS fold x {x:.1f} over {K} half-frames (log10 Pfa {pfa:.1f})" +
               ("" if not pss_ok else f", SSS not decoded (z {res['sss_z']:.1f} < {SSS_MIN_Z:g})"))
        return self.result(None, score=x, evidence=why, measurements=meas, handoff=handoff, search=size)


VERIFIER = LteDownlinkVerifier()
