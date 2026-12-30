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
dropped) and the SSS summed over the half-frames are one statement about the analysed record (the first MAX_RECORD_S of
the cut), and it rests on the half-frames whose PSS was there: a verified result lists one window event from the SSS
before the first of them to the end of the last PSS (found_span), on the central 1.08 MHz, log10_p = the bound of the
whole record's search, identity = the cell (PCI, NID1, NID2, duplex). An always-on carrier has them all along the record;
a burst of 20 ms owns the event because its four half-frames lie in it, a box over the empty rest of the record does not.

Bursts (file mode, em.meta["spans"]: the track's own time). A carrier that is on for 20 ms now and then need not be on in
the first MAX_RECORD_S of a recording. Where the track fills less than half of that record, its longest stretches of
MIN_BURST_S or more that begin outside it (at most MAX_BURSTS) are searched too, each a record of its own; every event's
bound then pays for the number of records searched (+ log10 of it). The band of such an event is as wide as the cell's
own reference signals are found (width_rb), because a box is named by what covers its width. A shorter record has fewer half-frames and less
to show: at K = 3 (20 ms) the two smaller terms have to sum to 30 (32 with 7 records searched; K = 16: the 15 smaller
ones to 60), and a term is at most the effective dimension, some 60 to 120; below MIN_BURST_S (K < 2) nothing can verify and the burst stays a best guess.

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

import dataclasses
import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.channels import centres_for
from ...core.dsp.correlate import xcorr_bank
from ...core.dsp.resample import resample_to
from ...core.dsp.spectral import scipy_welch_twosided
from ...core.extent import DECODED, STRETCH, Extent
from ...core.lte.crs_width import RB_HZ, WIDTHS_RB, carrier_rb
from ...core.memo import copy_result, source_memo
from ...core.types import OutOfSpan
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_gamma_tail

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
MIN_BURST_S = 0.011            # two half-frames and a symbol, as min_duration_s: a shorter stretch holds no repetition
MAX_BURSTS = 6                 # stretches of a track searched beside the first record (file mode)
FOUND_TERM = (5.0, 0.1)        # a half-frame's PSS was there: its term of the fold (unit exponential under noise) is at least this, and this share of the largest
BESIDE_HALVES = 2              # a cell whose PSS was there in so many half-frames at a time the track is off is on beside the track: an always-on carrier, not the track's bursts
BESIDE_GUARD_S = 0.005         # ... a half-frame farther than this from the track's own time (a box may be drawn that much short of what it holds)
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
def lte_candidates(cap, fc_box: float, bw_box: float, max_cands: int = MAX_CARRIERS, window: tuple | None = None) -> list[float]:
    """Carrier centres inside a (possibly merged or cut) box: occupied blocks >= 1 MHz in the box's PSD, each
    snapped to the 100 kHz raster with its neighbours; falls back to the raster around the box centre. At most
    min(max_cands, 30) centres (the legacy code capped with max, so the limit never applied). `window`: the seconds whose PSD it is (a burst's), else the recording's first."""
    bw, req = _psd_request(cap, fc_box, bw_box)
    if window is not None:
        req = (*req[:3], window[0], min(window[1], window[0] + req[4]))
    try:
        # only the first 2^21 samples enter the PSD: extract a little more than that (power-of-2 decimation keeps
        # fs below 2 x 1.3 x bw), not the whole recording
        y, fs, _ = cap.extract(*req)
    except OutOfSpan:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    y = to_host(y)
    if len(y) < 4096:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    nseg = _psd_nseg(fs)
    f, P = scipy_welch_twosided(y[: min(len(y), PSD_MAX_SAMPLES)], fs, nseg)          # scipy.signal.welch, bit for bit, batched
    return _candidates_from_psd(f, P, fc_box, bw_box, bw, fs, nseg, cap.rate, max_cands)


PSD_MAX_SAMPLES = 1 << 21
PSD_ROWS = 16                  # box PSDs per device call (carrier_candidates_many: 16 MB of samples a row)


def _psd_request(cap, fc_box: float, bw_box: float):
    """(bw, the extract arguments) of lte_candidates' PSD cut of a box."""
    bw = max(bw_box, 1.4e6)
    return bw, (fc_box, bw, 1.3, 0.0, min(cap.duration, 2.2 * PSD_MAX_SAMPLES / (1.3 * bw)))


def _psd_nseg(fs: float) -> int:
    return 1 << int(round(math.log2(max(fs / 15e3, 64))))


def _candidates_from_psd(f, P, fc_box: float, bw_box: float, bw: float, fs: float, nseg: int, rate: float,
                         max_cands: int = MAX_CARRIERS) -> list[float]:
    """The carrier centres of lte_candidates from the box's two-sided PSD (f, P as welch returns them, host)."""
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
        return centres_for(CENTRE_RULE, fc_box, bw_box, rate)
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


def _meta(em) -> dict:
    """An emission's meta, {} where it has none (a caller's own object with fc, bw and source is an emission to centres)."""
    return getattr(em, "meta", None) or {}


def carrier_candidates(em) -> list[float]:
    """lte_candidates of an emission's box, computed once per recording and box (every track of a carrier, the
    verifier and the demodulator, LTE-M through the LTE verifier, ask for the same box's centres)."""
    memo = source_memo(em.source, "lte_candidates", 256)
    w = _meta(em).get("burst")                         # set by _with_bursts: a burst's carriers are looked for while it is on
    key = (float(em.fc), float(em.bw)) + (tuple(w) if w is not None else ())
    hit = memo.get(key)
    if hit is None:
        hit = tuple(lte_candidates(em.source, em.fc, em.bw, window=w))
        memo.put(key, hit)
    return list(hit)


def carrier_candidates_many(ems) -> None:
    """carrier_candidates of many emissions' boxes into the memo, the PSDs on the device (phase 8F2, device engine):
    every box not in the memo is cut (its PSD cut, lte_candidates' request), the cuts of one rate and length go through
    one welch_twosided_rows call, and the PSDs come back in one read per call; the centres then follow from each PSD
    on the host exactly as lte_candidates finds them. Boxes whose cut fails or is short are left to lte_candidates."""
    from ...core.lte import rows as R
    from ...core.lte.welch import welch_twosided_rows
    todo: dict = {}
    for em in ems:
        if _meta(em).get("burst") is not None:         # carrier_candidates finds them one at a time, on their own seconds
            continue
        memo = source_memo(em.source, "lte_candidates", 256)
        key = (float(em.fc), float(em.bw))
        if memo.get(key) is None and (id(em.source), key) not in todo:
            todo[(id(em.source), key)] = em
    cuts = []
    for (_, key), em in todo.items():
        bw, req = _psd_request(em.source, em.fc, em.bw)
        try:
            y, fs, _ = em.source.extract(*req)
        except OutOfSpan:
            continue
        if len(y) < 4096 or xp_of(y) is np:
            continue
        cuts.append((em, key, bw, y[: min(len(y), PSD_MAX_SAMPLES)], float(fs)))
    for grp in R.groups([(c[4], int(c[3].shape[0])) for c in cuts]):
        sel = [cuts[j] for j in grp]
        fs = sel[0][4]
        nseg = _psd_nseg(fs)
        for a in range(0, len(sel), PSD_ROWS):
            part = list(range(a, min(len(sel), a + PSD_ROWS)))
            f, P = welch_twosided_rows(R.stack([sel[j][3] for j in part]), fs, nseg)
            Ph = to_host(P)
            for k, j in enumerate(part):
                em, key, bw, _, _ = sel[j]
                memo = source_memo(em.source, "lte_candidates", 256)
                memo.put(key, tuple(_candidates_from_psd(f, Ph[k], em.fc, em.bw, bw, fs, nseg, em.source.rate)))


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


# ------------------------------------------------------------------------------------------ many carriers at once (phase 8F2)
# The device engine's batched path: rows are carriers (of one or many emissions) cut alike (one rate) whose analysed
# records have one length (the first MAX_RECORD_S of each: every carrier of a box longer than 0.1 s). One Fourier
# resampling, one correlation bank, one fold and CFAR, the 6 candidate cells of every row and their PSS positions,
# carrier offset and SSS decode, all on the device; the numbers each row's cell decisions need come back in ONE read
# (search_rows), and the decisions are search()'s, on the host, in float64, from those numbers. Rounding: the device's
# own reductions (the order of float sums) only; every product and type is the host path's (complex128 where search /
# _cell use it).
N_CAND = 6                     # candidate cells of a row: the two best offsets of each root (search())


def front_end_rows(X, fs: float) -> LteFront:
    """front_end of every row of X (R, n_in) (the first MAX_RECORD_S of each carrier's cut, one length): x (R, n),
    c2 (R, 9, W). Each row normalised to its own unit mean power."""
    xp = xp_of(X)
    x, fs_x = resample_to(X, fs, LTE_FS, method="fft")
    x = x.astype(xp.complex64)
    p = xp.mean(xp.abs(x) ** 2, axis=1)                                     # (R,) float32, as float(xp.mean(...)) per row
    sc = xp.where(p > 0, xp.sqrt(p.astype(xp.float64)), 1.0).astype(xp.float32)
    x = (x / sc[:, None]).astype(xp.complex64)
    if x.shape[1] < 2 * LTE_HALF_FRAME + LTE_N:
        return LteFront(x, fs_x, xp.zeros((x.shape[0], len(PSS_ROOTS) * len(CFO_GRID_HZ), 0), dtype=xp.float32))
    c = xcorr_bank(x, xp.asarray(_pss_bank(fs_x)))
    return LteFront(x, fs_x, (c * c).astype(xp.float32))


def row_front(fe: LteFront, r: int) -> LteFront:
    """Row r of a batched front end as the one-row front end the demodulator and LTE-M read (x and fs; the correlation
    planes are not kept: nothing after the search reads them)."""
    return LteFront(fe.x[r], fe.fs, None)


@lru_cache(maxsize=1)
def _smooth_matrix() -> np.ndarray:
    """(62, 62) / (62,): _smooth(h, H_SMOOTH) as h @ M.T / den (moving sum over H_SMOOTH subcarriers, shorter at the
    edges, as np.convolve(.., 'same'))."""
    i = np.arange(62)
    M = (np.abs(i[:, None] - i[None, :]) <= H_SMOOTH // 2).astype(np.float64)
    den = np.convolve(np.ones(62), np.ones(H_SMOOTH), mode="same")
    return M, den


def search_rows(fe: LteFront) -> list:
    """search() of every row of a batched front end (front_end_rows): per row the result dict search() returns (None
    when the record holds fewer than 2 half-frames). One read of every row's candidate numbers."""
    xp = xp_of(fe.c2)
    R, T, W = fe.c2.shape
    K = min(W // LTE_HALF_FRAME, MAX_HALF_FRAMES)
    if K < 2:
        return [None] * R
    HF, G, Rf = LTE_HALF_FRAME, CFAR_GUARD, CFAR_REF
    F = fe.c2[:, :, :K * HF].reshape(R, T, K, HF).sum(axis=2, dtype=xp.float64)
    pad = G + Rf
    Fp = xp.concatenate([F[:, :, -pad:], F, F[:, :, :pad]], axis=2)
    cs = xp.concatenate([xp.zeros((R, T, 1), dtype=xp.float64), xp.cumsum(Fp, axis=2)], axis=2)
    m = xp.arange(HF)
    outer = cs[:, :, m + 2 * pad + 1] - cs[:, :, m]
    inner = cs[:, :, m + pad + G + 1] - cs[:, :, m + pad - G]
    ref = xp.maximum((outer - inner) / (2 * Rf), 1e-30)
    st = (K * F / ref).reshape(R, len(PSS_ROOTS), len(CFO_GRID_HZ), HF)
    best_t = st.argmax(axis=2)                                               # (R, 3, HF)
    per_root = st.max(axis=2)
    rr = xp.arange(R)[:, None]
    m_a = xp.argmax(per_root, axis=2)                                        # (R, 3)
    win = (m_a[..., None] + xp.arange(-2 * G, 2 * G + 1)[None, None, :]) % HF
    masked = per_root.copy()
    masked[rr[..., None], xp.arange(3)[None, :, None], win] = -xp.inf
    m_b = xp.argmax(masked, axis=2)
    roots = xp.arange(3)[None, :]
    m0 = xp.stack([m_a, m_b], axis=2).reshape(R, N_CAND)                     # root-major, as search()'s loop
    xs = xp.stack([per_root[rr, roots, m_a], masked[rr, roots, m_b]], axis=2).reshape(R, N_CAND)
    tt = (roots[..., None] * len(CFO_GRID_HZ) + xp.stack([best_t[rr, roots, m_a], best_t[rr, roots, m_b]], axis=2)).reshape(R, N_CAND)
    rc = xp.arange(R)[:, None]
    terms = fe.c2[rc[..., None], tt[..., None], m0[..., None] + HF * xp.arange(K)[None, None, :]] * K / ref[rc, tt, m0][..., None]
    y_max = terms.max(axis=2)
    cell = _cells_rows(fe, tt, m0)
    n = int(fe.x.shape[1])
    pack = xp.concatenate([xs[..., None], tt[..., None].astype(xp.float64), m0[..., None].astype(xp.float64),
                           y_max[..., None].astype(xp.float64), cell], axis=2)
    H = to_host(pack)                                                        # (R, 6, 4 + cell columns): the one read
    n_hyp = MAX_CARRIERS * T * HF
    return [_decide(H[r], K, n_hyp, n, fe.fs) for r in range(R)]


def _cells_rows(fe: LteFront, tt, m0):
    """_cell's numbers for every (row, candidate) on the device: (R, 6, 10 + P) float64 = carrier offset, positions,
    good positions, first good, then (z, flat index) of the two best SSS hypotheses, single peaks over LEGACY_PEAK,
    and the correlation power at each PSS position (P = the most positions a record of this length holds)."""
    xp = xp_of(fe.x)
    R = int(fe.x.shape[0])
    n = int(fe.x.shape[1])
    HF = LTE_HALF_FRAME
    Pm = max((n - LTE_N) // HF + 1, 1)
    k = xp.arange(Pm)
    pos = m0[..., None] + HF * k[None, None, :]                              # (R, 6, Pm)
    ok = pos <= n - LTE_N
    n_pos = ok.sum(axis=2)
    nid2 = tt // len(CFO_GRID_HZ)
    rc = xp.arange(R)[:, None, None]
    c2f = fe.c2[rc, tt[..., None], xp.minimum(pos, fe.c2.shape[2] - 1)]       # float32, as search() reads them
    single = ((c2f > np.float32(LEGACY_PEAK)) & ok).sum(axis=2)
    c2_at = xp.where(ok, c2f, 0).astype(xp.float64)
    j = xp.arange(LTE_N)
    xq = fe.x[rc[..., None], xp.minimum(pos, n - LTE_N)[..., None] + j]       # (R, 6, Pm, 128) complex64
    pss_t = xp.asarray(np.conj(np.stack([lte_pss_time(r) for r in range(3)])))          # (3, 128) complex128
    wv = xq * pss_t[nid2][:, :, None, :]                                     # complex128, as _cell's
    wv = xp.where(ok[..., None], wv, 0)
    acc = (wv[..., 64:].sum(axis=3) * xp.conj(wv[..., :64].sum(axis=3))).sum(axis=2)
    cfo = xp.where(xp.abs(acc) > 0, xp.angle(acc) * fe.fs / (2 * np.pi * 64), 0.0)
    good = ok & (pos - SSS_LAG["TDD"] - FFT_BACKOFF >= 0)
    n_good = good.sum(axis=2)
    j0 = xp.argmax(good, axis=2)                                             # pos.index(good[0])
    kb = xp.asarray(PSS_BINS % LTE_N)

    def windows(starts):                                                     # _windows at (R, 6, Pm) starts, bins kb
        st_ = xp.clip(starts, 0, n - LTE_N)
        idx = st_[..., None] + j
        w = fe.x[rc[..., None], idx] * xp.exp(-2j * np.pi * cfo[..., None, None] * idx / fe.fs)
        return (xp.fft.fft(w, axis=-1) / math.sqrt(LTE_N))[..., kb]
    pf = xp.asarray(np.conj(np.stack([lte_pss_freq(r) for r in range(3)])))           # (3, 62)
    Yp = windows(pos - FFT_BACKOFF)
    Msm, den = _smooth_matrix()
    Hc = ((Yp * pf[nid2][:, :, None, :]) @ xp.asarray(Msm).T) / xp.asarray(den)   # _smooth over the 62 subcarriers
    D = xp.asarray(np.stack([_sss_bank(r).reshape(336, 62) for r in range(3)]))      # (3, 336, 62)
    gi = xp.cumsum(good, axis=2) - 1                                         # index of each good position in the good list
    S = []
    for duplex in ("FDD", "TDD"):
        Ys = windows(pos - SSS_LAG[duplex] - FFT_BACKOFF)
        sc = xp.real(Ys * xp.conj(Hc)) @ xp.swapaxes(D[nid2], -1, -2)         # (R, 6, Pm, 336)
        sc = sc.reshape(R, N_CAND, Pm, 2, 168)
        for par in (0, 1):
            sf = (gi + par) % 2
            v = xp.take_along_axis(sc, sf[..., None, None].astype(xp.int64), axis=3)[..., 0, :]   # (R, 6, Pm, 168)
            S.append(xp.where(good[..., None], v, 0.0).sum(axis=2))
    flat = xp.stack(S, axis=2).reshape(R, N_CAND, 672)                       # [duplex, parity, nid1], as S.reshape(-1)
    i1 = xp.argmax(flat, axis=2)
    top1 = xp.take_along_axis(flat, i1[..., None], axis=2)[..., 0]
    m1 = flat.copy()
    xp.put_along_axis(m1, i1[..., None], -xp.inf, axis=2)
    i2 = xp.argmax(m1, axis=2)
    top2 = xp.take_along_axis(flat, i2[..., None], axis=2)[..., 0]
    keep1 = xp.ones(flat.shape, dtype=bool)
    xp.put_along_axis(keep1, i1[..., None], False, axis=2)
    keep2 = keep1.copy()
    xp.put_along_axis(keep2, i2[..., None], False, axis=2)

    def z(v, keep, n_rest):                                                  # (v - mean(rest)) / (std(rest) or 1e-30)
        mu = xp.where(keep, flat, 0.0).sum(axis=2) / n_rest
        sd = xp.sqrt(xp.where(keep, (flat - mu[..., None]) ** 2, 0.0).sum(axis=2) / n_rest)
        return (v - mu) / xp.where(sd > 0, sd, 1e-30)
    z1 = z(top1, keep1, 671.0)
    z2 = z(top2, keep2, 670.0)
    cols = [cfo, n_pos, n_good, j0, z1, i1, z2, i2, single]
    return xp.concatenate([xp.stack([c.astype(xp.float64) for c in cols], axis=2), c2_at], axis=2)


def _decide(h: np.ndarray, K: int, n_hyp: int, n: int, fs: float) -> dict:
    """search()'s candidate loop and _cell's decisions for one row, from its (6, columns) numbers (search_rows)."""
    HF = LTE_HALF_FRAME
    cands = sorted([(float(h[c, 0]), int(h[c, 1]), int(h[c, 2]), c) for c in range(N_CAND)], key=lambda c: -c[0])
    first, cells = None, []
    for x_stat, t, m0, c in cands:
        if first is not None and pss_bound(x_stat, 0.0, K + 1, n_hyp) > -4.0:
            break
        for cl in _cell_from(h[c], t, m0, x_stat, float(h[c, 3]), K, n_hyp, n):
            first = first or cl
            if cell_verified(cl) and all(cl["pci"] != o["pci"] for o in cells) and len(cells) < MAX_CELLS:
                cells.append(cl)
    res = dict(cells[0] if cells else first)
    res.update({"cells": cells, "half_frames": K, "hypotheses": n_hyp})
    return res


def _cell_from(v: np.ndarray, t: int, m0: int, x_stat: float, y_max: float, K: int, n_hyp: int, n: int) -> list[dict]:
    """_cell's result dicts from one candidate's device numbers (_cells_rows' columns after the 4 of search_rows)."""
    HF = LTE_HALF_FRAME
    nid2, cfo_hyp = t // len(CFO_GRID_HZ), CFO_GRID_HZ[t % len(CFO_GRID_HZ)]
    log10_pfa = pss_bound(x_stat, y_max, K, n_hyp)
    cfo, n_pos, n_good, j0, z1, i1, z2, i2, single = (float(x) for x in v[4:13])
    n_pos, n_good, j0, i1, i2 = int(n_pos), int(n_good), int(j0), int(i1), int(i2)
    pos = [m0 + HF * k for k in range((n - LTE_N - m0) // HF + 1)] if n - LTE_N - m0 >= 0 else []
    c2_at = v[13: 13 + len(pos)]
    cell = {"stat": x_stat, "stat_max_term": y_max, "log10_pfa": log10_pfa, "nid2": nid2, "cfo_template_hz": cfo_hyp,
            "offset": m0, "pss_pos": pos,
            "pss_c2": [round(float(np.float32(x)), 4) for x in c2_at], "single_peaks": int(single), "cfo_hz": 0.0,
            "sss_ok": False, "sss_z": 0.0}
    if not pos:
        return [cell]
    cell["cfo_hz"] = cfo
    if not n_good:
        return [cell]
    out = []
    for rank, (zz, ii) in enumerate(((z1, i1), (z2, i2))):
        di, par, nid1 = ii // 336, (ii // 168) % 2, ii % 168
        if rank == 1 and (zz < SSS_MIN_Z or set(lte_sss_m0m1(nid1)) & set(lte_sss_m0m1(out[0]["nid1"]))):
            break
        out.append(dict(cell, sss_z=zz, sss_ok=bool(zz >= SSS_MIN_Z), nid1=nid1, pci=3 * nid1 + nid2,
                        duplex=("FDD", "TDD")[di], sf0_parity=int((par - j0) % 2), sss_half_frames=n_good, sss_rank=rank))
    return out


def frame_starts(res: dict) -> list[int]:
    """Start samples (1.92 MSps) of the radio frames whose subframe-0 PSS / SSS were found (may be negative)."""
    off = FRAME_TO_PSS[res["duplex"]]
    return [p - off for k, p in enumerate(res["pss_pos"]) if (k + res["sf0_parity"]) % 2 == 0]


def found_halves(res: dict) -> np.ndarray:
    """The half-frames whose PSS was there (FOUND_TERM), as indices into res["pss_pos"]. The terms of the fold are the correlation powers at the cell's offset over the CFAR mean;
    `stat` is their sum over the half-frames folded."""
    c2 = np.asarray(res.get("pss_c2", ()), dtype=float)
    K = min(int(res.get("half_frames", len(c2))), len(c2))
    total = float(c2[:K].sum())
    if total <= 0:
        return np.zeros(0, dtype=int)
    term = c2 * float(res["stat"]) / total
    return np.flatnonzero(term >= max(FOUND_TERM[0], FOUND_TERM[1] * float(term.max())))


def found_span(res: dict, fs: float, n: int) -> tuple[float, float]:
    """(start, end) in seconds of the stretch the cell was found in: from the SSS before the first half-frame whose PSS was there to the end of the last such PSS (found_halves).
    The whole record when no term stands out."""
    hit = found_halves(res)
    if not len(hit):
        return 0.0, n / fs
    before = SSS_LAG[res.get("duplex", "FDD")] + LTE_CP
    return max(res["pss_pos"][int(hit[0])] - before, 0) / fs, min(res["pss_pos"][int(hit[-1])] + LTE_N, n) / fs


def found_beside(r, em) -> int:
    """Half-frames of a verified record whose PSS was there at a time the track is off (em.meta["spans"], BESIDE_GUARD_S away from it). BESIDE_HALVES of them, and the cell is on
    beside the track's own time: a box drawn over an always-on carrier (another burst on top of it, a fade) is not the carrier switching on, and what is found in it names nothing."""
    res, fe = r.handoff.get("_search"), r.handoff.get("_front_end")
    spans = _meta(em).get("spans")
    if res is None or fe is None or not r.events or not spans:
        return 0
    start = r.events[0].t0 - found_span(res, fe.fs, len(fe.x))[0]                                # where the record begins in the source
    at = [start + res["pss_pos"][int(h)] / fe.fs for h in found_halves(res)]
    return sum(1 for t in at if not any(a - BESIDE_GUARD_S <= t <= b + BESIDE_GUARD_S for a, b in spans))


def burst_windows(em, looked_s: float = MAX_RECORD_S) -> list[tuple[float, float]] | None:
    """The stretches of a track's own time (em.meta["spans"], file mode) to search beside the first record of the emission's window: the longest MAX_BURSTS of those of MIN_BURST_S
    or more that end outside it, in time order. None for a track that fills half of that record (it is on whenever it is looked at), and where no track is known."""
    spans = _meta(em).get("spans")
    if not spans:
        return None
    a0 = float(em.t0 or 0.0)
    if sum(max(0.0, min(b, a0 + looked_s) - max(a, a0)) for a, b in spans) >= 0.5 * looked_s:
        return None
    out = [(float(a), float(b)) for a, b in spans if b - a >= MIN_BURST_S and b > a0 + looked_s and (em.t1 is None or b <= em.t1)]
    return sorted(sorted(out, key=lambda s: s[0] - s[1])[:MAX_BURSTS])


def look_of(em, ver):
    """The emission as the verifier's chosen record saw it: its own window, unless that record was one of the track's bursts (handoff["burst"])."""
    w = ver.handoff.get("burst") if ver is not None else None
    return em if w is None else dataclasses.replace(em, t0=w[0], t1=w[1])


# ------------------------------------------------------------------------------------------ verifier
CUT_S = 0.105                  # the window a carrier is cut over on the device engine (MAX_RECORD_S and a margin)
VERIFY_MEMO = 8                # results remembered per recording (host engine, as before) ...
VERIFY_MEMO_DEVICE = 256       # ... and on the device engine, where one call verifies a whole ladder round (LTE-M's round
                               # finds them all; each holds its carrier's 0.1 s at 1.92 MSps, 1.5 MB)


def memo_key(em) -> tuple:
    return (float(em.f_lo), float(em.f_hi), em.t0, em.t1, em.snr_db)


def verify_memo(em):
    """The per-recording memo of verify results (core.memo.source_memo; one per stage engine)."""
    from ...core.lte import rows as R
    return source_memo(em.source, WAVEFORM_ID + "/verify", VERIFY_MEMO_DEVICE if R.device_engine() else VERIFY_MEMO)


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
    extent = Extent(DECODED, 0.0, "dl-Bandwidth of the MIB x 180 kHz (3GPP TS 36.331, 6.2.2; TS 36.101, 5.6); without one, the widest carrier the spectrum holds",
                    STRETCH, "a cell sends all the time (reference signals in every slot)")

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
        from ...core.lte import rows as R
        if R.device_engine():            # phase 8F2: one emission on the device is the one-emission case of the batch
            return R.guarded_many(self, "verify_many", 1, lambda: self._with_bursts([em], [cand], self._verify_many_device),
                                  lambda i: self.verify(em, cand))[0]
        return self._with_bursts([em], [cand], lambda es, cs: [self._verify_look(e, c) for e, c in zip(es, cs)])[0]

    def _verify_look(self, em, cand):
        """The base loop on one record (host engine), remembered."""
        t0 = time.time()
        memo = verify_memo(em)
        key = memo_key(em)
        hit = memo.get(key)
        if hit is None:
            hit = super().verify(em, cand)
            memo.put(key, hit)
            return copy_result(hit, handoff={**hit.handoff, "_memo": key})
        return copy_result(hit, handoff={**hit.handoff, "_memo": key}, seconds=time.time() - t0)

    def _with_bursts(self, ems, cands, looks):
        """`looks` (emissions, candidates -> results, one record each) on the first record of every emission and on the bursts of its track (burst_windows). Of a track of bursts: the first that verified, with the events of all that did, each paying log10(records); bound_events takes the best."""
        first = looks(ems, cands)
        wins = [burst_windows(em) for em in ems]
        for i, r in enumerate(first):                       # found while the track is off: the carrier is always on, and the track's boxes are not its bursts (as before bursts were looked at)
            if wins[i] is not None and r.verified and found_beside(r, ems[i]) >= BESIDE_HALVES:
                wins[i] = None
        subs = [(i, w) for i, ws in enumerate(wins) for w in ws or ()]
        more = [] if not subs else looks([dataclasses.replace(ems[i], t0=a, t1=b, meta={**_meta(ems[i]), "burst": (a, b)}) for i, (a, b) in subs], [cands[i] for i, _ in subs])
        out = list(first)
        for i in [i for i, ws in enumerate(wins) if ws is not None and (ws or first[i].verified)]:
            rs = [(None, first[i])] + [(w, r) for (j, w), r in zip(subs, more) if j == i]
            pay = math.log10(len(rs))
            good = []
            for w, r in rs:
                if r.verified and r.log10_pfa + pay <= VERIFY_MAX_LOG10_PFA:
                    half, n_rb = 0.5 * RB_HZ, self.width_rb(ems[i], w, r)
                    good.append((w, r, [dataclasses.replace(e, log10_p=min(e.log10_p + pay, 0.0), f_lo=min(e.f_lo, e.fc - n_rb * half), f_hi=max(e.f_hi, e.fc + n_rb * half)) for e in r.events], n_rb))
            seconds = sum(r.seconds for _, r in rs)
            if not good:
                if first[i].verified:                       # not strong enough for as many records as were searched
                    out[i] = dataclasses.replace(first[i], verified=False, log10_pfa=min(first[i].log10_pfa + pay, 0.0), seconds=seconds)
                else:
                    out[i] = dataclasses.replace(first[i], seconds=seconds)
                continue
            w, r, _, n_rb = good[0]
            events = [e for _, _, es, _ in good for e in es]
            out[i] = dataclasses.replace(r, events=events, log10_pfa=self.bound_events(events, r.search), seconds=seconds, search={**r.search, "records": len(rs)},
                                         handoff={**r.handoff, **({"burst": w} if w is not None else {})},
                                         measurements={**r.measurements, "width_rb": n_rb},
                                         evidence=f"{r.evidence}; {len(good)} of {len(rs)} records of the track's time hold a cell, its reference signals fill {n_rb} resource blocks")
        return out

    @staticmethod
    def width_rb(em, window, r) -> int:
        """Resource blocks the cell's own reference signals fill in a record that verified (core.lte.crs_width). A box takes a waveform's name when its events cover the box's width, and the PSS lies in the central
        six blocks of up to a hundred: a burst has no always-on track to take its name from. Not needed where the track is on for the whole record."""
        res, fe, fc = r.handoff["_search"], r.handoff["_front_end"], float(r.handoff["fc_hz"])
        a, b = window if window is not None else (float(em.t0 or 0.0), float(em.t0 or 0.0) + MAX_RECORD_S)
        ts0 = r.events[0].t0 - found_span(res, fe.fs, len(fe.x))[0]                                # where the verifier's cut begins in the source
        for n in [n for n in WIDTHS_RB[:0:-1] if n * RB_HZ <= 1.3 * em.bw]:
            try:
                x, fs, ts = em.source.extract(fc, 1.06 * n * RB_HZ, 1.2, a, b)
            except OutOfSpan:
                continue
            return carrier_rb(x, fs, res["pci"], res["cfo_hz"], [f / fe.fs + ts0 - float(ts or 0.0) for f in frame_starts(res)], res["duplex"], max_rb=n)
        return 6

    # ---------------------------------------------------------------------------------- many emissions (phase 8F2)
    # A row is one carrier candidate of one emission. On the device engine verify_many computes every carrier of every
    # emission it is handed that the memo does not hold, in batched calls (verify_rows: front_end_rows + search_rows, rows
    # of one analysed length), then takes each emission's carriers in order exactly as the base loop does (the first
    # verified, else the lowest bound). Each carrier is cut over the first CUT_S of the emission's window only (the part
    # the front end reads; the channelizer's shorter cut is the prefix of the long one, sample for sample, measured on
    # the 700 MHz capture), so all carriers of a call fit on the device at once. Rows per call: memory.
    rows_native = True
    max_rows = 64
    row_bytes_factor = 10.0

    def est_cut_bytes(self, em) -> int:
        """Device bytes of one emission's cuts (the grouped ladder's chunks): CUT_S of each of its carriers (MAX_CARRIERS)."""
        from ...core.channelizer import decimation
        rate = float(getattr(em.source, "rate", 0.0) or 0.0)
        if rate <= 0:
            return 0
        return int(CUT_S * rate / decimation(rate, self.bandwidth_hz, self.oversample)) * 8 * 9

    def verify_many(self, ems, cands=None):
        """verify() of many emissions. Host engine: verify() of each (the reference). Device engine: the memo's results,
        and for the others every carrier in batched calls (see above), each emission's result taken and remembered as
        verify() takes and remembers it."""
        from ...core.lte import rows as R
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return R.guarded_many(self, "verify_many", len(ems), lambda: self._with_bursts(ems, cands, self._verify_many_device),
                              lambda i: self.verify(ems[i], cands[i]))

    def _verify_many_device(self, ems, cands):
        t_start = time.time()
        out: list = [None] * len(ems)
        todo: dict = {}                                      # (source, key) -> emissions asking (the first computes)
        for i, em in enumerate(ems):
            key = memo_key(em)
            hit = verify_memo(em).get(key)
            if hit is not None:
                out[i] = copy_result(hit, handoff={**hit.handoff, "_memo": key}, seconds=0.0)
            else:
                todo.setdefault((id(em.source), key), []).append(i)
        firsts = [v[0] for v in todo.values()]
        carrier_candidates_many([ems[i] for i in firsts if not (ems[i].snr_db is not None and ems[i].snr_db < self.min_snr_db)])
        res = self._carriers_many([ems[i] for i in firsts], [cands[i] for i in firsts])
        for (_, key), idx in todo.items():
            r = res[firsts.index(idx[0])]
            verify_memo(ems[idx[0]]).put(key, r)
            for i in idx:
                out[i] = copy_result(r, handoff={**r.handoff, "_memo": key})
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def _carriers_many(self, ems, cands):
        """The base carrier loop's result for every emission, all carriers computed in batched calls (run_rows)."""
        from ...core.types import StageRow
        from ..base import _better
        out: list = [None] * len(ems)
        sts, cut = [], []
        for i, (em, cand) in enumerate(zip(ems, cands)):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = self.skipped(f"SNR {em.snr_db:.0f} dB")
                continue
            st = {"i": i, "rows": [], "short": None}
            sts.append(st)
            for fc in self.centres(em, cand):
                try:
                    iq, fs, ts = self._cut(em, fc)
                except OutOfSpan:
                    continue
                if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                    st["short"] = max(st["short"] or 0.0, len(iq) / fs if fs else 0.0)
                    continue
                st["rows"].append(len(cut))
                cut.append((em, fc, iq, fs, ts))
        results: list = [None] * len(cut)
        from ...core.lte import rows as R
        for grp in R.groups([c[3] for c in cut]):
            fs = cut[grp[0]][3]
            rs = self.run_rows([cut[j][2] for j in grp], fs, [StageRow(cut[j][0], cut[j][1], float(cut[j][4] or 0.0), len(cut[j][2]))
                                                         for j in grp])
            for j, r in zip(grp, rs):
                results[j] = r
        for st in sts:
            best = None
            for j in st["rows"]:
                em, fc, iq, fs, ts = cut[j]
                r = results[j]
                r.attempted = True
                r.handoff.setdefault("fc_hz", fc)
                r.handoff.setdefault("fs_hz", fs)
                self.place(r, fc, float(ts or 0.0), len(iq), fs)
                if best is None or _better(r, best):
                    best = r
                if r.verified:                                  # all_channels is False: the first verified ends the loop
                    best = r
                    break
            if best is None:
                best = self.skipped("box centre not on a channel of this waveform" if st["short"] is None else
                                    f"a cut of {st['short']:.3f} s, the signature needs {self.min_duration_s:g} s")
            fe = best.handoff.get("_front_end")
            if fe is not None and getattr(fe, "c2", 0) is None:  # a row of a batch: its own copy (the batch is freed)
                best.handoff["_front_end"] = LteFront(fe.x.copy(), fe.fs, None)
            out[st["i"]] = best
        return out

    def _cut(self, em, fc):
        """The carrier's cut over the first CUT_S of the emission's window (the part front_end reads), or the whole window
        when that is shorter or the short cut does not hold the analysed record."""
        t1 = em.t0 + CUT_S
        if em.t1 is None or float(em.t1) > t1:
            try:
                y, fs, ts = em.source.extract(fc, self.bandwidth_hz, self.oversample, em.t0, t1)
                if len(y) >= int(math.ceil(MAX_RECORD_S * fs)):
                    return y, fs, ts
            except OutOfSpan:
                pass
        return em.extract_cached(fc, self.bandwidth_hz, self.oversample, min_s=self.min_duration_s)

    def verify_rows(self, X, fs, rows):
        """Stage 2 on rows (native): carriers whose analysed records (the first MAX_RECORD_S) have one length share one
        front_end_rows / search_rows call; each result equals verify_iq on the row alone."""
        from ...core.lte import rows as R
        out: list = [None] * len(rows)
        n_in = [min(int(r.n_valid or len(X[i])), int(math.ceil(MAX_RECORD_S * fs))) for i, r in enumerate(rows)]
        for grp in R.groups(n_in):
            n = n_in[grp[0]]
            fe = front_end_rows(R.stack([X[i][:n] for i in grp]), fs)
            res = search_rows(fe)
            for b, i in enumerate(grp):
                out[i] = self._result_from(row_front(fe, b), res[b], rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        return self._result_from(fe, search(fe), fc)

    def _result_from(self, fe, res, fc):
        """The VerifyResult of one carrier's front end and search result."""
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
            events = [self.window_event(fc, *found_span(res, fe.fs, len(fe.x)), log10_p=pfa, identity=idn)]
            return self.result(self.bound_events(events, size), score=x, evidence=ev, measurements=meas, handoff=handoff,
                               events=events, search=size)
        why = (f"PSS fold x {x:.1f} over {K} half-frames (log10 Pfa {pfa:.1f})" +
               ("" if not pss_ok else f", SSS not decoded (z {res['sss_z']:.1f} < {SSS_MIN_Z:g})"))
        return self.result(None, score=x, evidence=why, measurements=meas, handoff=handoff, search=size)


VERIFIER = LteDownlinkVerifier()
