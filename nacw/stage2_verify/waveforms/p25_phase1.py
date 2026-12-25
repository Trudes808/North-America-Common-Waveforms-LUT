"""APCO P25 phase 1 C4FM, signature: the 48-bit frame sync 0x5575F5FF77FF at 4800 sym/s, 4-level FSK (+-600 / +-1800 Hz).

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, pattern in bluetooth_le.py):

  front_end(iq, fs)   resample to 48 kSps (10 samples per symbol), 20 kHz channel filter, bursts, carrier centring,
                      7.5 kHz filter, discriminator, the mean frequency of each burst removed (nacw.core.dsp.fsk), on
                      NumPy or CuPy
  search(fe)          mid-symbol means at the 10 sampling phases; each symbol sliced into its two dibit bits (sign: the
                      first bit, 1 for a negative level; magnitude: the second bit, 1 for an outer level, threshold =
                      the mean |frequency| of the burst symbols at that phase, which is the 1200 Hz boundary of
                      equiprobable C4FM levels); the 48 bits of the frame sync (24 outer symbols) searched with at most
                      SYNC_MAX_ERR bit errors at every symbol position and phase inside the bursts, for both polarities
                      (nacw.core.dsp.correlate.hard_pattern_search); hits of one frame merged
  VERIFIER            P25Phase1Verifier: verified when the hits are too many for chance, with the deviation of their
                      sync symbols (outer level 1000-2800 Hz) and the frame structure measured
  hit_events(fe, ..)  one core.types.Event per frame sync (phase 5F): its frame (from the sync to the next sync of the
                      same burst, or the burst's end, at most one LDU), on the burst's own carrier, OCCUPIED_HZ wide;
                      stats = sample and burst, so bound_events recounts the microslot-grid spacings of any subset

False alarm: a window matches when its 24 sign bits and 24 magnitude bits differ from the sync in at most K = 4 places.
Under noise or a foreign signal, a sign bit matches with probability r_eff = max(r, 1 - r) and a magnitude bit (always
1 in the sync) with q_eff = max(q, 1/2), r and q being the fractions of negative and of outer decisions measured in
the bursts (for an equiprobable 4-level signal or noise both are <= 1/2, and p = V(48, 4) / 2^48 = 10^-9.12; a
2-level FSK at the outer deviation gives q -> 1 and leaves only the 24 sign bits). Phase 17V: q is also measured in the
frames themselves, against each sync's own outer level (payload_outer): the band's threshold, the mean level, hides a
2-level signal (random 2-FSK at 4800 Bd verified in 8 of 124 trials). N = windows inside bursts x 10
phases x 2 polarities; P(>= k distinct hits) <= (N p)^k / k!. Timing coincidence: P25 data units are whole numbers
of 36-dibit microslots (HDU 396, LDU1 / LDU2 864, TDU 72, TDULC 216, TSDU 180 / 288 / 360 dibits), so consecutive
frames of one transmission start 360 m samples apart; for chance hits that happens within +-3 samples with probability
7 / 360 per spacing, so m aligned spacings among k - 1 multiply the bound by C(k - 1, m) (7 / 360)^m.
Measured (2026-12): on 200 noise records of 0.5 s (9.5 M windows) the best window had 7 bit errors (the bound
expects 0.5 windows <= 6); on the frames of the eleven other waveforms at 20 dB on this channel (5 cases each) the
best windows had 5 errors (POCSAG / FLEX: 2-level FSK, q = 0.74-0.86, so q_eff weakens their windows to the sign
bits; their deviation, 4.5-4.8 kHz, is also outside the outer-level range), 7 (Itron ERT), 8 (DMR: its syncs are
>= 9 sign bits from this one), >= 9 for the others; no hit with <= 4 errors anywhere.
Measurements: carrier offset, symbol rate from the spacing of the farthest hits of one burst, outer / inner
deviation and their ratio (nominal 1800 / 600 Hz = 3), sync spacings and the data units they fit, the status dibit
inside the NID. The NID BCH stays in stage 3.

Sources: TIA-102.BAAA-A 8.1 (frame sync, Table 8-1), 9.2 (symbol mapping and deviation, Table 9-1), 8.2 / 8.4 (status
symbols every 70 bits, data-unit lengths); op25 frame_sync_magics.h (P25_FRAME_SYNC_MAGIC 0x5575F5FF77FF),
p25_framer.cc (max_frame_lengths HDU 792, TDU 144, TSDU 720 bits); MMDVMHost P25Defines.h (HDR 99, LDU 216, TERM 18,
TERMLC 54, TSDU 45 bytes; status bits 70 / 71, every 72 bits).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.correlate import hard_pattern_search
from ...core.dsp.fsk import FskFront, fsk_front_end, in_bursts, lowpass, n_windows, phases_soft
from ...core.dsp.segments import run_labels, segment_mean
from ...core.dsp.sync import segments_mask
from ...core.events import span_event
from ..base import LOG10_2, Verifier, log10_poisson_tail

WAVEFORM_ID = "p25_phase1"

P25_FS = 0x5575F5FF77FF                 # frame sync, 24 dibits of +3 (01) / -3 (11)
P25_SYMBOL_RATE = 4800.0
P25_RATE = 48000.0                      # front-end rate: 10 samples per symbol
P25_SPS = 10
DIBIT_LEVEL = np.array([1.0, 3.0, -1.0, -3.0])        # dibit 00 -> +1, 01 -> +3, 10 -> -1, 11 -> -3
FS_DIBITS = np.array([(P25_FS >> (46 - 2 * i)) & 3 for i in range(24)], dtype=np.int64)
FS_SYMBOLS = DIBIT_LEVEL[FS_DIBITS]                     # +-3
FS_SIGN = (FS_SYMBOLS < 0).astype(np.uint8)            # first bit of each sync dibit
SYNC_LEN = 24                                          # symbols
SYNC_MAX_ERR = 4                                       # of the 48 bits
STATUS_PERIOD = 36                                     # a status dibit closes every 36-dibit microslot
DEV_OUTER_HZ, DEV_INNER_HZ = 1800.0, 600.0
OUTER_RANGE_HZ = (1000.0, 2800.0)
MERGE_SYM = 12                                         # hits closer than this are one frame
GRID_TOL = 3                                           # samples
P_GRID = (2 * GRID_TOL + 1) / (STATUS_PERIOD * P25_SPS)
DISC_CUT_HZ = 2.9e3                                    # post-discriminator low-pass
MODULATION = {False: "C4FM", True: "CQPSK"}
DU_DIBITS = {72: "TDU", 180: "TSDU1", 216: "TDULC", 288: "TSDU2", 360: "TSDU3", 396: "HDU", 864: "LDU"}
OCCUPIED_HZ = 8.1e3                                    # an event's band: emission designator 8K10F1E (C4FM)
MAX_FRAME_DIBITS = 864                                 # the longest data unit (LDU)


def front_end(iq, fs: float) -> FskFront:
    """48 kSps, 20 kHz channel filter, bursts (2 ms smoothing, >= 10 ms), centring, 7.5 kHz filter, discriminator,
    2.9 kHz post-discriminator low-pass (the C4FM receive filter passes 0-2880 Hz, TIA-102.BAAA-A 9.4: on the
    synthetic frames it cuts the NID bit errors at 10 dB from 7 % to 0.3 %), each burst's mean frequency removed (the
    mean, not the median: the median of a 4-level signal falls anywhere in the gap between the +-600 Hz levels)."""
    fe = fsk_front_end(iq, fs, P25_RATE, pre_cut=20e3, smooth_s=2e-3, min_len_s=10e-3, gap_s=5e-3, post_cut=7.5e3,
                       dc="none")
    fe.f = lowpass(fe.f, fe.fs, DISC_CUT_HZ)
    k = len(fe.start)
    if k:
        xp = xp_of(fe.f)
        row = xp.zeros(k, dtype=xp.int64)
        s_x, e_x = xp.asarray(fe.start), xp.asarray(fe.end)
        mean = segment_mean(fe.f[None, :].astype(xp.float64), row, s_x, e_x)
        lab = run_labels(row, s_x, e_x, (1, fe.n), xp)
        fe.f = xp.where(lab >= 0, fe.f - mean[xp.maximum(lab, 0)], 0).astype(xp.float32)
        fe.dc = to_host(mean).astype(np.float64)
    return fe


def front_end_rows(X, nv, fs: float) -> "fr.FskRows":
    """front_end over rows of lengths nv on the device (nacw.core.dsp.fsk_rows)."""
    b = fr.front_end_rows(X, nv, fs, P25_RATE, pre_cut=20e3, smooth_s=2e-3, min_len_s=10e-3, gap_s=5e-3, post_cut=7.5e3,
                          dc="none")
    b.f = fr.lowpass_rows(b.f, b.n, b.fs, DISC_CUT_HZ)
    b.subtract(b.burst_means())
    return b


def _pick(group: list[int], sample, phase, sym, pol, err) -> dict:
    g = np.asarray(group)
    best = g[err[g] == err[g].min()]
    j = int(best[len(best) // 2])
    return {"sample": int(sample[j]), "phase": int(phase[j]), "sym": int(sym[j]), "pol": int(pol[j]), "n_err": int(err[j]),
            "n_phases_hit": len(g)}


def search(fe: FskFront, soft=None) -> tuple[list[dict], int, dict]:
    """Frame-sync hits inside the bursts, one per frame: (hits, windows searched, slicer statistics). A hit is
    {sample, phase, sym, pol (+1 / -1), n_err, n_phases_hit}; sample = sym * 10 + phase at 48 kSps. The statistics
    hold q / r (fractions of outer / negative decisions per phase), the magnitude threshold per phase (Hz) and the
    soft symbols under "_soft" (backend array (10, n_sym)). `soft`: symbols from another detector, in Hz (p25_phase1_lsm)."""
    soft = phases_soft(fe.f, P25_SPS) if soft is None else soft
    xp = xp_of(soft)
    P, n_sym = int(soft.shape[0]), int(soft.shape[1])
    stats = {"q": [0.0] * P, "r": [0.5] * P, "thr_hz": [0.0] * P, "_soft": soft}
    if n_sym < SYNC_LEN + 1 or len(fe.start) == 0:
        return [], 0, stats
    k = len(fe.start)
    on = segments_mask(xp.asarray(fe.start)[None, :], xp.asarray(fe.end)[None, :], xp.asarray(np.array([k])), fe.n)[0]
    centre = xp.arange(n_sym)[None, :] * P25_SPS + xp.arange(P)[:, None] + P25_SPS // 2
    sym_on = on[xp.minimum(centre, fe.n - 1)].astype(xp.float32)
    a = xp.abs(soft)
    cnt = xp.maximum(sym_on.sum(axis=1), 1.0)
    thr = (a * sym_on).sum(axis=1) / cnt
    sign = (soft < 0).astype(xp.uint8)
    mag = (a > thr[:, None]).astype(xp.uint8)
    q = (mag * sym_on).sum(axis=1) / cnt
    r = (sign * sym_on).sum(axis=1) / cnt
    stats.update(q=[float(v) for v in to_host(q)], r=[float(v) for v in to_host(r)], thr_hz=[float(v) for v in to_host(thr)])
    bank = xp.asarray(np.stack([FS_SIGN, 1 - FS_SIGN]))
    _, es = hard_pattern_search(sign, bank)                                   # (P, 2, W)
    _, em = hard_pattern_search(mag, xp.asarray(np.ones(SYNC_LEN, dtype=np.uint8)))      # (P, W)
    tot = es.astype(xp.int32) + em.astype(xp.int32)[:, None, :]
    ph_i, pol_i, sy_i = xp.nonzero(tot <= SYNC_MAX_ERR)
    n_win = n_windows(fe.start, fe.end, P25_SPS, P, SYNC_LEN)
    if int(ph_i.shape[0]) == 0:
        return [], n_win, stats
    err = to_host(tot[ph_i, pol_i, sy_i]).astype(np.int64)
    phase, pol, sym = (to_host(v).astype(np.int64) for v in (ph_i, pol_i, sy_i))
    sample = sym * P25_SPS + phase
    keep = in_bursts(sample, SYNC_LEN * P25_SPS, fe.start, fe.end)
    phase, pol, sym, err, sample = phase[keep], pol[keep], sym[keep], err[keep], sample[keep]
    hits = _merge(sample, phase, sym, np.where(pol == 0, 1, -1), err)
    _measure_hits(hits, soft, stats["thr_hz"])
    return hits, n_win, stats


def _merge(sample, phase, sym, pol, err) -> list[dict]:
    """One hit per frame from the matching windows inside the bursts (host arrays): hits closer than MERGE_SYM merged."""
    order = np.argsort(sample, kind="stable")
    hits, group = [], []
    for j in order:
        if group and sample[j] - sample[group[0]] >= MERGE_SYM * P25_SPS:
            hits.append(_pick(group, sample, phase, sym, pol, err))
            group = []
        group.append(int(j))
    if group:
        hits.append(_pick(group, sample, phase, sym, pol, err))
    return hits


SYNC_PLANES = np.stack([np.stack([FS_SIGN, np.ones(SYNC_LEN, dtype=np.uint8)]),          # (polarity, sign / magnitude, 24)
                        np.stack([1 - FS_SIGN, np.ones(SYNC_LEN, dtype=np.uint8)])])


def search_rows(b: "fr.FskRows", s=None) -> list[tuple[list[dict], int, dict]]:
    """search of every row of a device front end: the slicer statistics of all rows in one read, one hit table, one gather
    of every hit's symbols (nacw.core.dsp.fsk_rows). Each row's result is search's. `s`: SoftRows of another detector."""
    s = b.memo["soft"] = fr.soft_rows(b.f, b.n, P25_SPS) if s is None else s
    cnt, thr, neg, above = fr.slicer_counts(s.v, fr.symbols_in_bursts(b, s, P25_SPS // 2))
    tab = fr.sync_hits(s, [s.plane("neg"), s.plane("above", thr=thr)], SYNC_PLANES, SYNC_MAX_ERR)
    cnt, thr, neg, above = fr.fetch(cnt, thr, neg, above)
    c32 = np.maximum(cnt, 1).astype(np.float32)
    q, r = above.astype(np.float32) / c32, neg.astype(np.float32) / c32
    out = []
    for i in range(b.B):
        st = {"q": [0.0] * s.P, "r": [0.5] * s.P, "thr_hz": [0.0] * s.P, "_soft": s.row(i)}
        if s.n_sym[i] < SYNC_LEN + 1 or len(b.bt.start[i]) == 0:
            out.append(([], 0, st))
            continue
        st.update(q=[float(v) for v in q[i]], r=[float(v) for v in r[i]], thr_hz=[float(v) for v in thr[i]])
        t = tab.of(i)
        sample = t.sym * P25_SPS + t.phase
        k = in_bursts(sample, SYNC_LEN * P25_SPS, b.bt.start[i], b.bt.end[i])
        out.append((_merge(sample[k], t.phase[k], t.sym[k], np.where(t.pat[k] == 0, 1, -1), t.err[k]),
                    n_windows(b.bt.start[i], b.bt.end[i], P25_SPS, s.P, SYNC_LEN), st))
    hits = [(i, h) for i, (hs, _, _) in enumerate(out) for h in hs]
    if hits:
        blk = fr.fetch(s.windows([i for i, _ in hits], [h["phase"] for _, h in hits], [h["sym"] - N_NEAR for _, h in hits],
                                 N_NEAR + SYNC_LEN + N_AFTER))[0].astype(np.float64)
        _measure_from([h for _, h in hits], blk, ~np.isnan(blk))
    return out


N_NEAR = 12                                            # symbols on each side of a sync whose levels tell 4 from 2 (payload_outer)
N_AFTER = 96                                           # symbols after the sync that measure the inner level


def _measure_hits(hits: list[dict], soft, thr: list[float], n_after: int = N_AFTER) -> None:
    """Outer level of the sync symbols, inner level of the symbols after it (Hz), the status dibit inside the NID,
    from one host copy of (hits, 24 + n_after) soft symbols."""
    if not hits:
        return
    xp = xp_of(soft)
    n_sym = int(soft.shape[1])
    ph = xp.asarray(np.array([h["phase"] for h in hits]))
    sy = xp.asarray(np.array([h["sym"] for h in hits]))
    idx = sy[:, None] + xp.arange(-N_NEAR, SYNC_LEN + n_after)[None, :]
    blk = to_host(soft[ph[:, None], xp.clip(idx, 0, n_sym - 1)]).astype(np.float64)
    _measure_from(hits, blk, to_host((idx >= 0) & (idx < n_sym)))


def _measure_from(hits: list[dict], blk: np.ndarray, valid: np.ndarray) -> None:
    """_measure_hits from the hits' symbols on the host ((hits, N_NEAR + 24 + n_after) float64, from N_NEAR symbols before
    the sync, and which of them exist)."""
    for h, s, v in zip(hits, blk, valid):
        near, near_v = np.r_[s[:N_NEAR], s[N_NEAR + SYNC_LEN: 2 * N_NEAR + SYNC_LEN]], np.r_[v[:N_NEAR], v[N_NEAR + SYNC_LEN: 2 * N_NEAR + SYNC_LEN]]
        s, v = s[N_NEAR:], v[N_NEAR:]
        outer = float(np.mean(s[:SYNC_LEN] * FS_SYMBOLS * h["pol"]) / 3.0)
        h["dev_outer_hz"] = outer
        a = np.abs(s[:SYNC_LEN])
        h["level_spread"] = float(a.std() / max(a.mean(), 1e-9))
        h["n_pay"], h["n_out"] = (int(near_v.sum()), int((np.abs(near[near_v]) >= 2.0 / 3.0 * outer).sum())) if outer > 0 else (0, 0)
        rest = s[SYNC_LEN:][v[SYNC_LEN:]] * h["pol"]
        z = rest * (3.0 / outer) if outer > 0 else rest
        inner = np.abs(rest[np.abs(z) < 2.0])
        h["dev_inner_hz"] = float(np.mean(inner)) if len(inner) >= 8 else None
        if v[STATUS_PERIOD - 1] and outer > 0:
            zs = s[STATUS_PERIOD - 1] * h["pol"] * 3.0 / outer
            h["status_dibit"] = int(np.argmin(np.abs(zs - DIBIT_LEVEL)))


# ------------------------------------------------------------------------------------------ C4FM or a linear modulation (wave 3E)
FIT_SPAN = 2                                           # symbols dropped at each end of the sync: their neighbours are not known
FIT_OFFSETS_HZ = np.arange(-120.0, 121.0, 30.0)        # carrier left over after centring
CQPSK_ROLLOFF = (0.2, 0.5, 1.0)


@lru_cache(maxsize=1)
def sync_waveforms() -> tuple[np.ndarray, np.ndarray]:
    """The frame sync as each modulation of phase 1 sends it: (C4FM templates (T, L), CQPSK templates (T, L)), complex, unit energy, at every offset of
    FIT_OFFSETS_HZ and one sample early, on time and late; L samples from FIT_SPAN symbols into the sync."""
    n, R = SYNC_LEN * P25_SPS, P25_SYMBOL_RATE
    t = (np.arange(-2 * P25_SPS, n + 2 * P25_SPS)) / P25_RATE * R               # symbols from the sync's first instant
    # C4FM: the frequency of each symbol through H(f) P(f) of TIA-102.BAAA-A 9.3, a sum over f
    f = np.linspace(0, 2880, 289)
    H = np.where(f < 1920, 1.0, 0.5 * (1 + np.cos(np.pi * (f - 1920) / 960))) * np.where(f > 0, np.pi * f / R / np.sin(np.pi * np.maximum(f, 1e-9) / R), 1.0)
    w = np.where((f == 0) | (f == 2880), 0.5, 1.0) * H * 2 * (f[1] - f[0]) / R
    k = np.arange(SYNC_LEN)
    pulse = np.array([[float((w * np.cos(2 * np.pi * f / R * (x - j - 0.5))).sum()) for j in k] for x in t])
    c4 = np.exp(2j * np.pi * np.cumsum(pulse @ FS_SYMBOLS * DEV_INNER_HZ) / P25_RATE)
    # CQPSK: the symbols' phases through a raised cosine; instant 0 lies before the first step
    ph = np.exp(1j * np.pi / 4 * np.concatenate([[0.0], np.cumsum(FS_SYMBOLS)]))
    lin = []
    for a in CQPSK_ROLLOFF:
        u = t[:, None] - np.arange(SYNC_LEN + 1)[None, :]
        d = 1 - (2 * a * u) ** 2
        near = np.abs(d) < 1e-6
        lin.append((np.where(near, np.pi / 4 * np.sinc(1 / (2 * a)), np.sinc(u) * np.cos(np.pi * a * u) / np.where(near, 1, d)) * ph[None, :]).sum(axis=1))
    at = 2 * P25_SPS + np.arange(FIT_SPAN * P25_SPS, n - FIT_SPAN * P25_SPS)

    def bank(xs):
        z = np.array([x[at + s] * np.exp(2j * np.pi * o * np.arange(len(at)) / P25_RATE) for x in xs for s in (-1, 0, 1) for o in FIT_OFFSETS_HZ])
        return z / np.linalg.norm(z, axis=1, keepdims=True)
    return bank([c4]), bank(lin)


def _fits_from(hits: list[dict], blk: np.ndarray, dc_hz: np.ndarray) -> None:
    """How much of the energy of every sync ((hits, 24 symbols x 10 samples) of the baseband, NaN outside the record; dc_hz: its carrier there) each modulation's
    waveform explains."""
    blk = blk * np.exp(-2j * np.pi * np.asarray(dc_hz)[:, None] * np.arange(blk.shape[1])[None, :] / P25_RATE)
    x = np.nan_to_num(blk[:, FIT_SPAN * P25_SPS: (SYNC_LEN - FIT_SPAN) * P25_SPS]).astype(np.complex128)
    if any(h["pol"] < 0 for h in hits):
        x = np.where(np.array([h["pol"] for h in hits])[:, None] < 0, np.conj(x), x)
    e = (np.abs(x) ** 2).sum(axis=1)
    fit = [(np.abs(x @ np.conj(b).T) ** 2).max(axis=1) for b in sync_waveforms()]
    for h, u, c, q in zip(hits, e, *fit):
        h.update(energy=float(u), e_c4fm=float(c), e_cqpsk=float(q))


def _dc_at(start, dc, sample) -> np.ndarray:
    return np.asarray(dc, dtype=np.float64)[np.maximum(np.searchsorted(start, sample, side="right") - 1, 0)]


def measure_fits(fe: FskFront, hits: list[dict]) -> None:
    if hits:
        y = fe.y
        xp = xp_of(y)
        idx = np.array([h["sample"] for h in hits])[:, None] + np.arange(SYNC_LEN * P25_SPS)[None, :]
        _fits_from(hits, to_host(y[xp.asarray(np.minimum(idx, len(y) - 1))]), _dc_at(fe.start, fe.dc, idx[:, 0]))


def modulation_fit(hits: list[dict]) -> tuple[float, float] | None:
    """(C4FM, CQPSK): the share of these syncs' energy that each waveform explains."""
    u = sum(h.get("energy", 0.0) for h in hits)
    return (sum(h["e_c4fm"] for h in hits) / u, sum(h["e_cqpsk"] for h in hits) / u) if u > 0 else None


def in_noise(h: dict) -> bool:
    """A sync-like stretch of the noise beside a weaker-deviating signal (wave 3C: NXDN at 2400 sym/s, 6 of 600 records). The slicer's threshold is
    the band's mean level, which the signal sets; the discriminator in noise exceeds it nearly always, so the 24 magnitude bits say nothing
    there. The 24 symbols of a sync are at one level: their spread is 0.13 of it at 10 dB, 0.23 at 5 dB; in noise 0.45 to 0.67."""
    return h["n_err"] >= 3 and h.get("level_spread", 0.0) > 0.40


def window_log10_p(q: float, r: float, max_err: int = SYNC_MAX_ERR) -> float:
    """log10 P(one window matches the 48 sync bits with at most max_err errors) when sign bits match with
    probability max(r, 1 - r) and magnitude bits with max(q, 1/2) (independent bits)."""
    ps = 1.0 - max(r, 1.0 - r)
    pm = 1.0 - max(q, 0.5)
    tot = 0.0
    for a in range(max_err + 1):
        pa = math.comb(SYNC_LEN, a) * ps ** a * (1 - ps) ** (SYNC_LEN - a)
        for b in range(max_err + 1 - a):
            tot += pa * math.comb(SYNC_LEN, b) * pm ** b * (1 - pm) ** (SYNC_LEN - b)
    return math.log10(max(tot, 1e-300))


def band_log10_p(st: dict, hits: list[dict] | None = None) -> float:
    """window_log10_p at the band's measured slicer statistics (search()'s third value): q_eff = max(q of the phases,
    1/2, payload_outer of the hits kept), r_eff = the largest max(r, 1 - r) of the phases. A hit's own term (its Event.log10_p) is this + log10 2."""
    return window_log10_p(max(st["q"] + [0.5, payload_outer(hits) if hits else 0.5]), max(max(v, 1 - v) for v in st["r"]))


def payload_outer(hits: list[dict]) -> float:
    """The probability with which a symbol of the frames themselves reads as an outer one (phase 17V): the fraction of the
    N_NEAR symbols on each side of every sync whose level is at least 2/3 of that sync's own outer level (2 of the 3 : 1
    scale), less one standard error, at least 1/2. Only the nearest ones: a 2-level signal of nearly the same rate drifts
    through its symbols, and farther off its transitions would pass for inner levels. C4FM data sit on four levels (TIA-102.BAAA-A 9.2), half of them inner: 1/2. A 2-level
    signal has only the one level, which its sync-like stretch shows as `outer` too: about 1, and the 24 magnitude bits of
    the sync say nothing. (The slicer's threshold is the mean level of the band, which cuts a 2-level signal in half: its q
    does not see this.) No payload at all: 1."""
    n = sum(int(h.get("n_pay", 0)) for h in hits)
    if n < SYNC_LEN:
        return 1.0
    return min(max(sum(int(h.get("n_out", 0)) for h in hits) / n - 0.5 / math.sqrt(n), 0.5), 1.0)


def frame_structure(hits: list[dict], start: np.ndarray, end: np.ndarray) -> dict:
    """Spacings (symbols) of consecutive hits inside one burst, how many lie on the 36-dibit microslot grid, the data
    units they fit, and the symbol rate from the farthest pair of one burst."""
    spac, on_grid, units, rate_pair = [], 0, {}, None
    if not hits:
        return {"spacings_sym": [], "on_grid": 0, "pairs": 0, "data_units": {}, "symbol_rate_hz": None}
    smp = np.array([h["sample"] for h in hits], dtype=np.int64)
    burst = np.searchsorted(start, smp, side="right") - 1
    pairs = 0
    for i in range(1, len(hits)):
        if burst[i] != burst[i - 1]:
            continue
        pairs += 1
        d = int(smp[i] - smp[i - 1])
        spac.append(round(d / P25_SPS, 1))
        m = round(d / (STATUS_PERIOD * P25_SPS))
        if m >= 2 and abs(d - m * STATUS_PERIOD * P25_SPS) <= GRID_TOL:
            on_grid += 1
            name = DU_DIBITS.get(m * STATUS_PERIOD, f"{m} microslots")
            units[name] = units.get(name, 0) + 1
    for b in np.unique(burst):
        sel = smp[burst == b]
        if len(sel) >= 2 and (rate_pair is None or sel[-1] - sel[0] > rate_pair[1] - rate_pair[0]):
            rate_pair = (int(sel[0]), int(sel[-1]))
    rate = None
    if rate_pair is not None and rate_pair[1] - rate_pair[0] >= 20 * P25_SPS:
        d = rate_pair[1] - rate_pair[0]
        rate = round(round(d / P25_SPS) / (d / P25_RATE), 1)
    return {"spacings_sym": spac[:16], "on_grid": on_grid, "pairs": pairs, "data_units": units, "symbol_rate_hz": rate}


def grid_spacings(hs: list[dict]) -> int:
    """frame_structure's `on_grid` from hits carrying their burst index ("burst"): consecutive hits of one burst
    whose spacing is m >= 2 microslots within +-GRID_TOL samples."""
    n = 0
    for a, b in zip(hs, hs[1:]):
        if a["burst"] != b["burst"]:
            continue
        d = int(b["sample"] - a["sample"])
        m = round(d / (STATUS_PERIOD * P25_SPS))
        if m >= 2 and abs(d - m * STATUS_PERIOD * P25_SPS) <= GRID_TOL:
            n += 1
    return n


def bound_of(hs: list[dict], n_win: int, lp: float) -> float | None:
    """The module bound over these frame syncs (sorted by sample): (2 N p)^k / k! with p = 10^lp the window
    probability measured on the whole band, x C(k - 1, m) (7 / 360)^m for the m spacings on the microslot grid."""
    k = len(hs)
    if not k:
        return None
    pfa = log10_poisson_tail(math.log10(max(n_win, 1) * 2.0) + lp, k)
    m = grid_spacings(hs)
    if m:
        pfa += math.log10(math.comb(k - 1, m)) + m * math.log10(P_GRID)
    return pfa


def frame_end(fe: FskFront, hits: list[dict], i: int, max_dibits: int = MAX_FRAME_DIBITS) -> int:
    """End sample of hit i's frame: the next hit of its burst, else the burst's end, at most max_dibits symbols."""
    h = hits[i]
    b = int(np.searchsorted(fe.start, h["sample"], side="right")) - 1
    end = int(fe.end[b]) if 0 <= b < len(fe.end) and h["sample"] < fe.end[b] else h["sample"] + 72 * P25_SPS
    if i + 1 < len(hits) and hits[i + 1]["sample"] < end:
        end = hits[i + 1]["sample"]
    return int(min(end, h["sample"] + max_dibits * P25_SPS, fe.n, h.get("end", fe.n)))


def burst_offset_hz(fe: FskFront, sample: int) -> float:
    """The carrier of the burst holding `sample` relative to the cut's centre: the front end's offset + that burst's
    mean frequency (removed by the front end)."""
    b = int(np.searchsorted(fe.start, sample, side="right")) - 1
    return float(fe.f_off) + (float(fe.dc[b]) if 0 <= b < len(fe.dc) else 0.0)


def hit_events(fe: FskFront, hits: list[dict], fc: float, lp: float, width: float = OCCUPIED_HZ) -> list:
    """One Event per frame sync (hits sorted by sample): its frame (frame_end), its burst's carrier, OCCUPIED_HZ wide,
    term 2 x 10^lp (both polarities), stats = sample, burst index, errors, polarity."""
    out = []
    for i, h in enumerate(hits):
        b = int(np.searchsorted(fe.start, h["sample"], side="right")) - 1
        a = int(h["sample"])
        out.append(span_event(a / fe.fs, max(frame_end(fe, hits, i), a + 1) / fe.fs, fc + burst_offset_hz(fe, a), width,
                              "frame sync", log10_p=lp + LOG10_2,
                              stats={"sample": a, "burst": b, "n_err": int(h["n_err"]), "pol": int(h["pol"])}))
    return out


class P25Phase1Verifier(fr.DeviceRows, Verifier):
    """P25 phase 1 C4FM: 48-bit frame sync (<= 4 bit errors) with C4FM deviation, frame structure measured."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1 (C4FM)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 6.0
    signature = ("48-bit frame sync 0x5575F5FF77FF (24 outer dibits, <= 4 of 48 bit errors) at 4800 sym/s, 4-level FSK "
                 "with outer deviation 1000-2800 Hz (nominal +-1800 / +-600 Hz); sync spacing on the 36-dibit microslot grid")
    false_alarm = ("union bound P(>= k frames) <= (N p)^k / k!, N = 24-symbol windows inside bursts x 10 phases x 2 "
                   "polarities, p = P(<= 4 of 48 bits differ) with sign bits matching w.p. max(r, 1 - r) and magnitude "
                   "bits w.p. max(q, 1/2) measured on the bursts and on the symbols around each sync against its own outer level (V(48,4) / 2^48 = 10^-9.1 for 4-level C4FM or noise); "
                   "x C(k - 1, m) (7 / 360)^m for m spacings on the microslot grid; measured: best window 7 errors on 200 "
                   "noise records of 0.5 s (9.5 M windows), 5 on POCSAG / FLEX frames (2-level FSK, q 0.74-0.86), >= 7 on "
                   "the other waveforms at 20 dB")
    sources = ("TIA-102.BAAA-A 8.1, 8.2, 9.2", "op25 frame_sync_magics.h / p25_framer.cc", "MMDVMHost P25Defines.h")

    evidence_form = "events"            # one event per frame sync (its frame, its burst's carrier); stats for the grid

    def bound_events(self, events, search):
        """bound_of over these frame syncs, with the windows of the whole search and the window probability measured
        on the whole band (search["log10_p"])."""
        hs = sorted((dict(e.stats) for e in events), key=lambda h: h["sample"])
        return bound_of(hs, int(search.get("n", 1)), float(search.get("log10_p", 0.0)))

    row_bytes_factor = 7.0           # measured: device memory a call holds per byte of its rows
    linear = False                    # the modulation this verifier takes (p25_phase1_lsm: True)

    def rows_on_device(self, X, nv, fs, rows):
        b = front_end_rows(X, nv, fs)
        return self.batch_results(b, search_rows(b), rows)

    def batch_results(self, b, found, rows):
        """The results of a device front end's rows: every sync's envelope in one read, then _result per row."""
        hits = [(i, h) for i, f in enumerate(found) for h in f[0]]
        if hits:
            _fits_from([h for _, h in hits], fr.fetch(fr.take_samples(b.y, [i for i, _ in hits], [h["sample"] for _, h in hits], b.n, SYNC_LEN * P25_SPS))[0],
                       np.concatenate([_dc_at(b.bt.start[i], b.dc[i], [h["sample"] for h in f[0]]) for i, f in enumerate(found) if f[0]]))
        out = [self._result(b.row(i), *f, rows[i].fc) for i, f in enumerate(found)]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        found = search(fe)
        measure_fits(fe, found[0])
        return self._result(fe, *found, fc)

    def _result(self, fe, hits, n_win, st, fc):
        good = [h for h in hits if OUTER_RANGE_HZ[0] <= h.get("dev_outer_hz", 0.0) <= OUTER_RANGE_HZ[1] and not in_noise(h)]
        fit, n_other = modulation_fit(good), 0
        if fit is not None and (fit[1] > fit[0]) != self.linear:     # the other modulation of phase 1: its own verifier takes it
            good, n_other = [], len(good)
        k = len(good)
        q_eff = max(st["q"] + [0.5, payload_outer(good) if good else 0.5])
        lp = band_log10_p(st, good)
        fstruct = frame_structure(good, fe.start, fe.end)
        events = hit_events(fe, good, fc, lp, self.occupied_hz or OCCUPIED_HZ)
        size = {"n": int(n_win), "log10_p": lp}
        # (2 N p)^k / k! x C(k - 1, m) (7 / 360)^m, m = fstruct["on_grid"]: bound_events of all the frame syncs
        pfa = self.bound_events(events, size) if k else None
        outer = [h["dev_outer_hz"] for h in good]
        inner = [h["dev_inner_hz"] for h in good if h.get("dev_inner_hz")]
        do = float(np.median(outer)) if outer else None
        di = float(np.median(inner)) if inner else None
        burst_dc = 0.0
        if good and len(fe.dc):
            bi = np.searchsorted(fe.start, np.array([h["sample"] for h in good]), side="right") - 1
            burst_dc = float(np.mean(fe.dc[np.clip(bi, 0, len(fe.dc) - 1)]))
        status = {}
        for h in good:
            if "status_dibit" in h:
                key = f"{h['status_dibit']:02b}"
                status[key] = status.get(key, 0) + 1
        meas = {"carrier_offset_hz": round(fe.f_off + burst_dc), "frame_syncs": k, "sync_hits": len(hits), "windows": n_win,
                "bursts": int(len(fe.start)), "symbol_rate_hz": fstruct["symbol_rate_hz"],
                "deviation_outer_hz": None if do is None else round(do), "deviation_inner_hz": None if di is None else round(di),
                "deviation_ratio": None if not (do and di) else round(do / di, 2),
                "sync_spacings_sym": fstruct["spacings_sym"], "spacings_on_microslot_grid": fstruct["on_grid"],
                "spacing_pairs": fstruct["pairs"], "data_units_by_spacing": fstruct["data_units"],
                "status_dibits_in_nid": status, "outer_fraction": round(q_eff, 3), "window_log10_p": round(lp, 2),
                "sync_errors": [h["n_err"] for h in good[:16]], "polarity": (good[0]["pol"] if good else None),
                "sync_fit_c4fm_cqpsk": None if fit is None else [round(v, 2) for v in fit]}
        if k:
            ev = (f"{k} frame syncs 5575F5FF77FF (<= {SYNC_MAX_ERR}/48 errors) in {n_win} windows x 2 polarities, deviation "
                  f"{meas['deviation_outer_hz']} / {meas['deviation_inner_hz']} Hz, {fstruct['on_grid']}/{fstruct['pairs']} "
                  f"spacings on the microslot grid, log10 Pfa {pfa:.1f}")
        elif n_other:
            ev = (f"{n_other} frame syncs 5575F5FF77FF sent as {MODULATION[not self.linear]}: that waveform explains {fit[not self.linear]:.2f} of their energy, "
                  f"{MODULATION[self.linear]} {fit[self.linear]:.2f}")
        else:
            ev = f"no P25 frame sync in {len(fe.start)} bursts ({len(hits)} hits outside the deviation range)"
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": good, "_front_end": fe, "_soft": st["_soft"], "thr_hz": st["thr_hz"],
                                    "windows": int(n_win), "hit_log10_p": lp + LOG10_2},
                           events=events, search=size)


VERIFIER = P25Phase1Verifier()
