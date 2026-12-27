"""ETSI DMR (TS 102 361-1), signature: the 48-bit burst sync patterns at 4800 sym/s 4FSK on the 30 ms slot grid.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, pattern in waveforms/bluetooth_le.py):

  front_end(iq, fs)   resample to 48 kHz (10 samples per symbol), bursts against the floor, carrier centring on the
                      bursts (PSD centroid: a detector box may be ~20 kHz off the carrier, so there is no channel
                      filter before it), 5.5 kHz filter, discriminator, the receive root-raised-cosine filter (alpha 0.2,
                      unit DC gain: with the transmit RRC of the standard the symbol pulse is a raised cosine, free of
                      ISI at the centre), then the DC of each burst removed as the midpoint of its outer levels (5th /
                      95th percentiles: the median of 4-level data moves with the data, by up to 600 Hz on air)
  search(fe)          hard decisions per symbol: sign, and "outer" (|f| in 1296-2592 Hz, the window of a +-3 symbol
                      around the nominal 1944 Hz), at every one of the 10 symbol phases over the whole record; the nine
                      sync patterns at most SYNC_MAX_ERR of these 48 bits apart; one hit per burst; hits overlapping a
                      P25 frame sync + NID are dropped (P25 has the same modulation and rate, and a window over its FS +
                      NID can come within 4 bits of a DMR sync), and hits over an NXDN frame sync word; per hit the outer deviation of its 24 sync symbols
  VERIFIER            DmrVerifier: verified when at least two hits are too many for chance; hits that sit on one 30 ms
                      slot grid (BS / MS / direct-mode family) count as timing coincidences
  hit_events(fe, ..)  one core.types.Event per kept sync (phase 5F): its 27.5 ms burst (sync at burst symbols 54-77),
                      on the burst's own carrier, OCCUPIED_HZ wide; stats = the sample, pattern and family the grid
                      statistic reads, so bound_events recomputes both bounds (grid cluster included) on any subset

Constants (each with its sources):
  * sync patterns (ETSI TS 102 361-1 table 9.2; MMDVMHost DMRDefines.h BS/MS_SOURCED_AUDIO/DATA_SYNC and
    DIRECT_SLOT1/2_AUDIO/DATA_SYNC, all eight identical; MS reverse-channel sync 77D55F7DFD77 from the catalog record
    and op25 frame_sync_magics.h). The reserved pattern DD7FF5D757DD is not used on air and not searched.
  * dibit -> symbol 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3; +3 = +1944 Hz, +1 = +648 Hz (TS 102 361-1 10.2,
    the catalog record; nacw.core.dsp.fsk4)
  * burst 264 bits = 132 symbols (27.5 ms): 108 bits, 48-bit sync (burst bits 108-155, symbols 54-77), 108 bits;
    slot = 30 ms = 144 symbols (the BS fills the 12-symbol gap with the CACH); MS bursts one per 60 ms frame.
  * P25 frame sync 5575F5FF77FF (TIA-102.BAAA; nacw stage2 / stage3 p25_phase1), used only for the veto.

False alarm. One window = the 48 hard bits (24 symbols) at one symbol position and one of the 10 phases; the model
takes its bits as fair coins (phase 17V: the 24 outer bits match with probability q, the outer fraction measured in the
bursts' own payload against the sync's level, payload_outer: 1/2 for 4FSK data, about 1 for a 2-level signal, whose syncs
are then worth their 24 sign bits only; random 2-FSK at 4800 Bd verified in 35 of 124 trials before): it matches a pattern within e = SYNC_MAX_ERR errors with p = V(48, e) / 2^48
(log10 p = -8.2 for e = 5). N = symbol positions of the whole record x 10 phases, 9 patterns. Two statistics, each
a union bound:
  any position     P(>= k hits) <= (9 N p)^k / k!                                    (log10_pattern_pfa)
  slot grid        P(>= k hits on one 30 ms grid) <= (9 N p) (n_f M p)^(k-1) / (k-1)!
                   anchor anywhere, the k - 1 others among the M = n_slots x (2 x 6 + 1) sample positions within
                   +-6 samples (0.6 symbol) of a multiple of 30 ms, each one of the n_f patterns of the anchor's
                   family (BS 2, MS 3, direct mode 4)
log10_pfa = min of the two + log10 2 (both are tested); typical: 6 BS data syncs on the grid in 1 s, -30.4; two
syncs in 0.45 s, -8.2 on the grid (-5.8 anywhere). At least MIN_HITS = 2 syncs are required (one sync alone is never verified, whatever the
record length), and at least half of the syncs must share a slot grid (bound_of). The measured outer deviation of a hit (1100-2900 Hz) gates it, a measurement not counted.
Measured (2026-12): on noise the outer bit is 1 with probability 0.30 and adjacent signs correlate by 0.09, so the
fair-coin model is conservative: no (window, pattern) pair within 10 errors among 1.9e7 (model 3.1e-5 each, ~590
expected), 5e-8 per pair within 11 (model 1.1e-4); 0 hits (<= 5 errors) in 200 noise records of 0.45 s (model
0.26); 0 hits and no verification on 5 cases each of
the other waveforms' frames at 20 dB on the DMR channel (tests/test_negative_sets.py; POCSAG / FLEX gave 134 / 54
hits before the 2592 Hz upper limit of the outer window, P25 needs the veto for some NAC / DUID pairs).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp import fsk_rows as fr
from ...core.dsp.correlate import hard_pattern_search
from ...core.dsp.filters import fir_filter, moving_sum, rrc_taps
from ...core.dsp.fsk import FskFront, fsk_front_end, phases_soft
from ...core.events import burst_index, span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ...core.fec.nxdn import FSW_SYMBOLS as NXDN_FSW
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_poisson_tail

WAVEFORM_ID = "dmr"

DMR_SYNCS = {"BS_voice": 0x755FD7DF75F7, "BS_data": 0xDFF57D75DF5D, "MS_voice": 0x7F7D5DD57DFD, "MS_data": 0xD5D7F77FD757,
             "MS_RC": 0x77D55F7DFD77, "DM_TS1_voice": 0x5D577F7757FF, "DM_TS1_data": 0xF7FDD5DDFD55,
             "DM_TS2_voice": 0x7DFFD5F55D5F, "DM_TS2_data": 0xD7557F5FF7F5}
SYNC_NAMES = tuple(DMR_SYNCS)
SYNC_FAMILY = {"BS_voice": "BS", "BS_data": "BS", "MS_voice": "MS", "MS_data": "MS", "MS_RC": "MS",
               "DM_TS1_voice": "DM", "DM_TS1_data": "DM", "DM_TS2_voice": "DM", "DM_TS2_data": "DM"}
FAMILY_SIZE = {f: sum(1 for v in SYNC_FAMILY.values() if v == f) for f in ("BS", "MS", "DM")}
DATA_SYNCS = frozenset({"BS_data", "MS_data", "DM_TS1_data", "DM_TS2_data"})        # bursts with a slot type

DMR_SYM_RATE = 4800.0
DMR_FS = 48000.0
DMR_SPS = 10
DEV_OUTER_HZ = 1944.0                 # +-3 symbols; +-1 = 648 Hz
DEV_RANGE_HZ = (1100.0, 2900.0)       # measured outer deviation of a hit (gate, not in the bound)
PRE_CUT_HZ = 24e3                     # no channel filter before centring (>= 0.48 fs): a box centre may be 20 kHz off
OUTER_WINDOW_HZ = (2.0 / 3.0 * DEV_OUTER_HZ, 4.0 / 3.0 * DEV_OUTER_HZ)   # |f| of an outer (+-3) symbol: 1296-2592 Hz
BURST_SYMBOLS = 132                   # 264 bits, 27.5 ms
SLOT_SYMBOLS = 144                    # 30 ms
CACH_SYMBOLS = 12                     # 24 bits, BS outbound only
SYNC_START_SYM = 54                   # sync = burst bits 108-155
SYNC_SYMBOLS = 24
SLOT_SAMPLES = SLOT_SYMBOLS * DMR_SPS                                                  # 1440 at 48 kHz
SYNC_MAX_ERR = 5                      # of 48 bits
GRID_TOL_SAMPLES = 6                  # +-0.6 symbol around a multiple of 30 ms
MIN_HITS = 2                          # one sync alone never verifies
OCCUPIED_HZ = 7.6e3                   # an event's band: the necessary bandwidth of emission designator 7K60FXD / FXE


def _sync_symbols(v: int) -> np.ndarray:
    """+-3 / +-1 symbols of a 48-bit pattern (dibit 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3)."""
    b = int_to_bits(v, 48)
    m = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
    return np.array([m[(int(b[2 * i]), int(b[2 * i + 1]))] for i in range(24)], dtype=np.int8)


SYNC_SYMS = np.stack([_sync_symbols(DMR_SYNCS[k]) for k in SYNC_NAMES])               # (9, 24), all +-3
assert np.all(np.abs(SYNC_SYMS) == 3)
SYNC_SIGN_BANK = (SYNC_SYMS < 0).astype(np.uint8)                                      # first bit of each dibit
# P25 phase 1 frame sync (TIA-102.BAAA; nacw p25_phase1 P25_FS): same modulation and symbol rate, all +-3 symbols. A
# window over a P25 FS + NID can come within 4 bits of a DMR sync (NAC 0x5DD, TDU: 4 bits from DM_TS1_data); DMR hits
# near a P25 frame sync are dropped (the veto), see search()
P25_FS = 0x5575F5FF77FF
P25_FS_SIGN = (_sync_symbols(P25_FS) < 0).astype(np.uint8)
P25_VETO_MAX_ERR = 6
# NXDN's frame sync word (TS 1-A 4.4.4, 10 symbols, two of them inner; wave 3C): a 9600 bit/s control channel sends its post field and the sync
# word once a frame, and 24 symbols of it with the LICH are 5 bits from MS_data every time (21 of 400 records verified). Of all places and
# settings only these two come near (tests/test_wf_nxdn.py): the word 11 symbols into a window (MS_data), and 8 (DM_TS2_voice, 6 bits). A window with
# the word at one of them is NXDN's when the word fits better than the DMR sync does (drop_nxdn). MS_data itself is 3 bits from the word, so one bit
# error of a genuine burst leaves 2: at a limit of 2 the veto cost 1 of 60 DMR records at 5 dB, at 1 none (and 0 of 9,000 NXDN records at 3 to 25 dB verify)
NXDN_VETO_MAX_ERR = 1
NXDN_VETO_AT = (11, 8)
P25_VETO_SPAN = (-24, 57)             # DMR window start - P25 FS start (symbols): the window overlaps FS + NID (57 symbols)


def _midrange(x):
    """DC of a 4-level FSK discriminator: the midpoint of its 5th and 95th percentiles (the outer +-3 levels), which,
    unlike the median, does not move with the balance of the data symbols."""
    xp = xp_of(x)
    q = xp.percentile(x, xp.asarray([5.0, 95.0]))
    return 0.5 * (q[0] + q[1])


def front_end(iq, fs: float) -> FskFront:
    """48 kHz, bursts (0.5 ms smoothing, >= 20 ms, 1 ms gaps bridged), carrier centring on the bursts (no channel filter
    before it), 5.5 kHz filter, discriminator, the receive RRC (alpha 0.2, unit DC gain), then the DC of every burst
    removed (midpoint of the outer levels, `_midrange`; the mean of the bursts' DCs outside them). The discriminator
    is kept outside the bursts: the search runs over the whole record, so a burst the detector misses near its
    threshold is still searched."""
    fe = fsk_front_end(iq, fs, DMR_FS, pre_cut=PRE_CUT_HZ, smooth_s=0.5e-3, min_len_s=0.02, gap_s=1e-3, post_cut=5.5e3, dc="none")
    xp = xp_of(fe.f)
    h = rrc_taps(0.2, DMR_SPS, 8, xp=xp)
    h = h / h.sum()
    f1 = fir_filter(fe.f, h, mode="same").astype(xp.float32)
    dcs = [_midrange(f1[s0:e0]) for s0, e0 in zip(fe.start, fe.end)]        # bursts are >= 20 ms
    glob = sum(dcs) / len(dcs) if dcs else _midrange(f1)
    f = (f1 - glob).astype(xp.float32)
    for (s0, e0), dci in zip(zip(fe.start, fe.end), dcs):
        f[s0:e0] = f1[s0:e0] - dci
    return dataclasses.replace(fe, f=f, dc=np.array([float(to_host(v)) for v in dcs], dtype=np.float64))


def _rrc_host() -> np.ndarray:
    h = rrc_taps(0.2, DMR_SPS, 8)
    return h / h.sum()


def front_end_rows(X, nv, fs: float) -> "fr.FskRows":
    """front_end over rows of lengths nv on the device (nacw.core.dsp.fsk_rows): the bursts' DCs of all rows from one sort."""
    b = fr.front_end_rows(X, nv, fs, DMR_FS, pre_cut=PRE_CUT_HZ, smooth_s=0.5e-3, min_len_s=0.02, gap_s=1e-3, post_cut=5.5e3,
                          dc="none")
    b.f = fr.fir_rows(b.f, _rrc_host(), b.n, b.n, key=("dmr rrc",))
    lo, hi = b.burst_quantiles([5.0, 95.0])
    dc = (0.5 * (lo + hi)).astype(np.float32)
    r = b.ranges()                                      # every row has a burst (find_segments: the whole record when none)
    b.subtract(dc, mode=2, glob=[np.float32(dc[r[i]: r[i + 1]].sum() / (r[i + 1] - r[i])) for i in range(b.B)])
    return b


def record_windows(fe: FskFront) -> int:
    """48-bit windows of the search: every symbol position of the record x 10 phases."""
    n_sym = max((fe.n - DMR_SPS) // DMR_SPS, 0)
    return max(n_sym - SYNC_SYMBOLS + 1, 0) * DMR_SPS


def dibit_planes(soft):
    """Hard decisions as two bit planes: sign (1 = negative symbol) and outer (1 = |s| inside the window of a +-3
    symbol, 1296-2592 Hz: above the midpoint to the +-648 Hz level, below 4/3 of the nominal 1944 Hz). The upper
    limit keeps noise (|s| median ~1700 Hz after the filters, heavy tailed) and wide-deviation FSK (POCSAG, FLEX
    +-4.5 kHz) from matching the 24 magnitude bits for free: on noise P(outer) = 0.31 per symbol."""
    xp = xp_of(soft)
    a = xp.abs(soft)
    return (soft < 0).astype(xp.uint8), ((a > OUTER_WINDOW_HZ[0]) & (a < OUTER_WINDOW_HZ[1])).astype(xp.uint8)


def search(fe: FskFront, max_err: int = SYNC_MAX_ERR) -> tuple[list[dict], dict]:
    """Sync hits over the whole record, one per burst (fewest errors, then the middle phase), with pattern name, family,
    errors, phase, symbol index and the measured outer deviation. Returns (hits, info) where info holds the windows
    searched, the record length and the soft symbols of every phase (`_soft`, backend array)."""
    soft = phases_soft(fe.f, DMR_SPS)                                        # (10, n_sym)
    P, n_sym = int(soft.shape[0]), int(soft.shape[1])
    info = {"windows": record_windows(fe), "n_samples": fe.n, "_soft": soft}
    if n_sym < SYNC_SYMBOLS + 1:
        return [], info
    xp = xp_of(soft)
    sign, mag = dibit_planes(soft)
    bank = np.concatenate([SYNC_SIGN_BANK, P25_FS_SIGN[None, :]])                            # 9 DMR + P25 FS
    _, err_s = hard_pattern_search(sign, xp.asarray(bank), max_err=SYNC_SYMBOLS)              # (P, 10, W)
    W = int(err_s.shape[-1])
    err_m = SYNC_SYMBOLS - moving_sum(mag.astype(xp.float32), SYNC_SYMBOLS)[:, :W]            # (P, W)
    tot = err_s.astype(xp.int32) + xp.rint(err_m).astype(xp.int32)[:, None, :]
    p25_sym = np.unique(to_host(xp.nonzero(tot[:, -1, :] <= P25_VETO_MAX_ERR)[1]).astype(np.int64))
    tot = tot[:, :-1, :]
    ph, pat, k = (to_host(a).astype(np.int64) for a in xp.nonzero(tot <= max_err))
    if len(k) == 0:
        return [], info
    err = to_host(tot[xp.asarray(ph), xp.asarray(pat), xp.asarray(k)]).astype(np.int64)
    hits = _merge(ph, pat, k, err, p25_sym, info)
    if hits:                                                   # outer deviation on the centre samples of the sync symbols
        f = fe.f
        c0 = np.array([h["sample"] for h in hits], dtype=np.int64)[:, None] + DMR_SPS * np.arange(SYNC_SYMBOLS)[None, :]
        c0 = np.minimum(np.concatenate([c0 + DMR_SPS // 2 - 1, c0 + DMR_SPS // 2], axis=1), fe.n - 1)
        vals = to_host(xp.abs(f[xp.asarray(c0)]).mean(axis=1))
        for h, v in zip(hits, vals):
            h["dev_hz"] = float(v)
        at = np.array([h["sym"] for h in hits])[:, None] - NEAR_SYMBOLS + np.arange(SYNC_SYMBOLS + 2 * NEAR_SYMBOLS)[None, :]
        blk = to_host(soft[xp.asarray(np.array([h["phase"] for h in hits]))[:, None], xp.asarray(np.clip(at, 0, n_sym - 1))])
        blk = np.where((at >= 0) & (at < n_sym), blk, np.nan)
        count_payload(hits, blk)
        hits = drop_nxdn(hits, blk, info)
    return hits, info


SYNC_PLANES = np.stack([np.stack([p, np.ones(SYNC_SYMBOLS, dtype=np.uint8)]) for p in list(SYNC_SIGN_BANK) + [P25_FS_SIGN]])
SYNC_PLANE_ERR = np.array([SYNC_MAX_ERR] * len(SYNC_NAMES) + [P25_VETO_MAX_ERR])         # (10, sign / outer, 24)


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], dict]]:
    """search of every row of a device front end: one packed search of both bit planes, one hit table, one gather of the
    sync symbols' centre samples. Each row's result is search's."""
    s = b.memo["soft"] = fr.soft_rows(b.f, b.n, DMR_SPS)
    tab = fr.sync_hits(s, [s.plane("neg"), s.plane("band", *OUTER_WINDOW_HZ)], SYNC_PLANES, SYNC_PLANE_ERR)
    out = []
    for i in range(b.B):
        n_sym = int(s.n_sym[i])
        info = {"windows": max(n_sym - SYNC_SYMBOLS + 1, 0) * DMR_SPS, "n_samples": int(b.n[i]), "_soft": s.row(i)}
        t = tab.of(i)
        veto = t.pat == len(SYNC_NAMES)
        hits = []
        if n_sym >= SYNC_SYMBOLS + 1 and not veto.all():
            k = ~veto
            hits = _merge(t.phase[k], t.pat[k], t.sym[k], t.err[k], np.unique(t.sym[veto]), info)
        out.append((hits, info))
    hs = [(i, h) for i, (hits, _) in enumerate(out) for h in hits]
    if hs:
        row, at = [i for i, _ in hs], np.array([h["sample"] for _, h in hs], dtype=np.int64)
        *v, blk = fr.fetch(*(fr.take_samples(b.f, row, at + DMR_SPS // 2 - d, b.n, SYNC_SYMBOLS, DMR_SPS) for d in (1, 0)),
                           s.windows(row, [h["phase"] for _, h in hs], [h["sym"] - NEAR_SYMBOLS for _, h in hs], SYNC_SYMBOLS + 2 * NEAR_SYMBOLS))
        for (_, h), x in zip(hs, np.abs(np.concatenate(v, axis=1)).mean(axis=1)):
            h["dev_hz"] = float(x)
        count_payload([h for _, h in hs], blk)
        c = np.concatenate([[0], np.cumsum([len(hits) for hits, _ in out])])
        out = [(drop_nxdn(hits, blk[c[i]: c[i + 1]], info), info) for i, (hits, info) in enumerate(out)]
    return out


def _merge(ph, pat, k, err, p25_sym, info: dict) -> list[dict]:
    """One hit per burst from the windows that match a DMR sync (host arrays: phase, pattern, symbol, errors), those near a
    P25 frame sync (symbols p25_sym) dropped."""
    if len(p25_sym):                                          # the P25 veto: no DMR hit overlapping a P25 FS + NID
        lo = np.searchsorted(p25_sym, k - P25_VETO_SPAN[1])
        hi = np.searchsorted(p25_sym, k - P25_VETO_SPAN[0], side="right")
        keep = hi <= lo
        info["p25_vetoed"] = int((~keep).sum())
        ph, pat, k, err = ph[keep], pat[keep], k[keep], err[keep]
        if len(k) == 0:
            return []
    sample = k * DMR_SPS + ph
    order = np.argsort(sample, kind="stable")
    groups, cur = [], []
    for j in order:                                           # hits of one burst: within one sync length
        if cur and sample[j] - sample[cur[0]] >= SYNC_SYMBOLS * DMR_SPS:
            groups.append(cur)
            cur = []
        cur.append(int(j))
    if cur:
        groups.append(cur)
    hits = []
    for g in groups:
        g = np.asarray(g)
        best = g[err[g] == err[g].min()]
        best = best[pat[best] == np.bincount(pat[best]).argmax()]            # the dominant pattern among the best
        j = int(best[len(best) // 2])
        hits.append({"sample": int(sample[j]), "phase": int(ph[j]), "sym": int(k[j]), "n_err": int(err[j]),
                     "sync": SYNC_NAMES[int(pat[j])], "family": SYNC_FAMILY[SYNC_NAMES[int(pat[j])]],
                     "n_phases_hit": int(len(g))})
    return hits


NEAR_SYMBOLS = 12                     # payload symbols on each side of a sync whose levels are measured (count_payload)


def count_payload(hits: list[dict], blk: np.ndarray) -> None:
    """n_pay, n_out of every hit from the symbols around its sync ((hits, 24 + 2 NEAR_SYMBOLS) float Hz, NaN outside the
    record): the payload symbols measured and those at 2/3 of the sync's own outer level or more. Only the nearest ones:
    a 2-level signal of nearly the same rate drifts through its symbols, and away from the sync its transitions would pass
    for inner levels (1.5 % off: 0.36 symbols over the sync, as much again over these)."""
    a = np.abs(np.delete(np.asarray(blk, dtype=np.float64), np.arange(NEAR_SYMBOLS, NEAR_SYMBOLS + SYNC_SYMBOLS), axis=1))
    for h, x in zip(hits, a):
        ok = ~np.isnan(x)
        h["n_pay"], h["n_out"] = int(ok.sum()), int((x[ok] >= 2.0 / 3.0 * h["dev_hz"]).sum())


def drop_nxdn(hits: list[dict], blk: np.ndarray, info: dict) -> list[dict]:
    """The hits without those with an NXDN frame sync word at NXDN_VETO_AT of their window (at most NXDN_VETO_MAX_ERR of its 20 bits wrong, at the
    hit's own level, and fewer than of the DMR sync's 48); blk: the symbols read around them (count_payload's)."""
    if not hits:
        return hits
    w = np.asarray(blk, dtype=np.float64)[:, NEAR_SYMBOLS + np.array(NXDN_VETO_AT)[:, None] + np.arange(len(NXDN_FSW))[None, :]]
    dev = np.array([h["dev_hz"] for h in hits])[:, None, None]
    e = ((w < 0) != (NXDN_FSW < 0)).sum(axis=2) + ((np.abs(w) >= 2.0 / 3.0 * dev) != (np.abs(NXDN_FSW) == 3)).sum(axis=2)
    own = np.array([h["n_err"] for h in hits])[:, None]
    bad = ((e <= NXDN_VETO_MAX_ERR) & (e < own) & ~np.isnan(w).any(axis=2)).any(axis=1)
    if bad.any():
        info["nxdn_vetoed"] = int(bad.sum())
    return [h for h, b in zip(hits, bad) if not b]


def payload_outer(hits: list[dict]) -> float:
    """The probability with which a payload symbol of these bursts reads as an outer one (phase 17V): the fraction measured,
    less one standard error, at least 1/2. 4FSK data sit on four levels (TS 102 361-1 10.2.2), half of them inner: 1/2. A
    2-level signal has one level, outer everywhere: about 1. No payload: 1."""
    n = sum(int(h.get("n_pay", 0)) for h in hits)
    if n < SYNC_SYMBOLS:
        return 1.0
    return min(max(sum(int(h.get("n_out", 0)) for h in hits) / n - 0.5 / math.sqrt(n), 0.5), 1.0)


def sync_log10_p(q: float = 0.5, max_err: int = SYNC_MAX_ERR) -> float:
    """log10 P(one window matches one pattern within max_err of its 48 bits): 24 fair sign bits, 24 outer bits that match
    with probability q (q = 1/2: log10_pattern_p(48, e))."""
    if q <= 0.5:
        return log10_pattern_p(48, max_err)
    n = SYNC_SYMBOLS
    tot = sum(math.comb(n, a) * 0.5 ** n * math.comb(n, b) * (1 - q) ** b * q ** (n - b) for a in range(max_err + 1) for b in range(max_err + 1 - a))
    return math.log10(max(tot, 1e-300))


def grid_cluster(hits: list[dict], tol: int = GRID_TOL_SAMPLES) -> tuple[list[int], str]:
    """Indices of the largest set of hits of one family lying on one 30 ms grid (within +-tol samples), and the
    family. Ties: the earliest anchor."""
    best, fam = [], ""
    for a, ha in enumerate(hits):
        members = []
        for b, hb in enumerate(hits):
            if hb["family"] != ha["family"]:
                continue
            d = hb["sample"] - ha["sample"]
            r = d - SLOT_SAMPLES * round(d / SLOT_SAMPLES)
            if abs(r) <= tol:
                members.append(b)
        if len(members) > len(best):
            best, fam = members, ha["family"]
    return best, fam


def on_grids(hits: list[dict]) -> int:
    """How many of the syncs share a 30 ms grid with another one of their family, whichever grid (the largest cluster, then
    the largest of the rest ...)."""
    rest, n = list(hits), 0
    while len(rest) >= 2:
        members, _ = grid_cluster(rest)
        if len(members) < 2:
            break
        n += len(members)
        rest = [h for i, h in enumerate(rest) if i not in set(members)]
    return n


def bounds(n_win: int, n_samples: int, k_any: int, k_grid: int, family: str, max_err: int = SYNC_MAX_ERR, lp: float | None = None) -> dict:
    """The two union bounds of the module docstring (log10) and the one reported; lp: log10 p of one window and pattern
    (sync_log10_p at the payload's outer fraction; default: fair bits)."""
    lp = log10_pattern_p(48, max_err) if lp is None else float(lp)
    n_pat = len(SYNC_NAMES)
    out = {"any": log10_poisson_tail(math.log10(max(float(n_win), 1.0) * n_pat) + lp, max(k_any, 1)) if k_any else 0.0, "grid": 0.0}
    if k_grid >= 1:
        n_slots = max(1, int(math.ceil(n_samples / SLOT_SAMPLES)))
        m = n_slots * (2 * GRID_TOL_SAMPLES + 1)
        lam1 = math.log10(max(n_win, 1) * n_pat) + lp
        lam2 = math.log10(m * FAMILY_SIZE.get(family, 4)) + lp
        out["grid"] = min(0.0, lam1 + (k_grid - 1) * lam2 - math.lgamma(k_grid) / math.log(10))
    out["pfa"] = min(0.0, min(out["any"], out["grid"]) + LOG10_2)
    return out


# ------------------------------------------------------------------------------------------ events (phase 5F)
HIT_LOG10_P = log10_pattern_p(48, SYNC_MAX_ERR) + math.log10(len(SYNC_NAMES))   # one window, any of the 9 patterns
EVENT_KEYS = ("sample", "sync", "family", "n_err")


def burst_span(fe: FskFront, sample: int, sym: int | None = None) -> tuple[int, int]:
    """[a, b) samples at fe.fs of the 27.5 ms burst whose sync starts at `sample` (sync = burst symbols 54-77),
    clipped to the record."""
    a = int(sample) - SYNC_START_SYM * DMR_SPS
    return max(a, 0), max(min(a + BURST_SYMBOLS * DMR_SPS, int(fe.n)), max(a, 0) + 1)


def burst_offset_hz(fe: FskFront, sample: int) -> float:
    """The carrier of the burst holding `sample` relative to the cut's centre: the front end's offset + that burst's DC
    (the mean of the bursts' DCs outside them, as the front end subtracts)."""
    i = burst_index(fe.start, fe.end, sample)
    if 0 <= i < len(fe.dc):
        return float(fe.f_off) + float(fe.dc[i])
    return float(fe.f_off) + (float(np.mean(fe.dc)) if len(fe.dc) else 0.0)


def hit_events(fe: FskFront, hits: list[dict], fc: float, log10_p: float = HIT_LOG10_P) -> list:
    """One Event per kept sync: its burst, its carrier, OCCUPIED_HZ wide, the any-position term (HIT_LOG10_P for fair bits), stats =
    EVENT_KEYS of the hit (DmrVerifier.bound_events reads sample / family)."""
    out = []
    for h in hits:
        a, b = burst_span(fe, h["sample"])
        out.append(span_event(a / fe.fs, b / fe.fs, fc + burst_offset_hz(fe, h["sample"]), OCCUPIED_HZ, "burst",
                              log10_p=log10_p, stats={k: h[k] for k in EVENT_KEYS if k in h}))
    return out


def bound_of(events: list, search: dict) -> float | None:
    """`bounds` over these syncs: k of them, the largest one-family 30 ms grid cluster among them, with the windows and
    record length of the whole search; None for no sync. Phase 17V: 0 (no evidence) when fewer than half of two or more syncs
    share a 30 ms grid with another: every burst of a DMR carrier sits in a slot of its frame (TS 102 361-1 4.2.2), and a
    timing of 1 in 111 is met by chance by a pair here and there, not by most."""
    if not events:
        return None
    hs = [dict(e.stats) for e in events]
    if len(hs) >= MIN_HITS and 2 * on_grids(hs) < len(hs):
        return 0.0
    members, fam = grid_cluster(hs)
    return bounds(int(search.get("n", 1)), int(search.get("n_samples", 0)), len(hs), len(members), fam,
                  lp=search.get("log10_p"))["pfa"]


class DmrVerifier(fr.DeviceRows, Verifier):
    """ETSI DMR: the nine 48-bit burst sync patterns, 4800 sym/s 4FSK, on the 30 ms slot grid."""

    waveform_id = WAVEFORM_ID
    name = "ETSI DMR (TS 102 361)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 3.0                  # verifies 30 / 30 synthetic cases at 5 dB (12.5 kHz), 30 / 30 at 2.5 dB
    min_duration_s = 0.03
    signature = (f"48-bit burst sync (BS / MS voice and data, MS RC, direct mode TS1 / TS2; <= {SYNC_MAX_ERR} of 48 dibit bits) "
                 "at 4800 sym/s 4FSK, outer deviation 1100-2900 Hz (nominal 1944), syncs on a 30 ms slot grid")
    false_alarm = ("union bounds over every 48-bit window of the record x 10 phases x 9 patterns, fair-coin bits, p = "
                   "V(48, 5) / 2^48 (the 24 outer bits: at the outer fraction of the bursts' own payload): P(>= k hits) <= (9 N p)^k / k!, and for k hits on one 30 ms grid (+-6 samples, the "
                   "anchor's family) (9 N p) (n_f M p)^(k-1) / (k-1)!; min of the two + log10 2; at least 2 syncs. "
                   "Measured: noise matches far below the model (0 of 1.9e7 window x pattern pairs within 10 errors, model 3.1e-5 "
                   "each), 0 hits in "
                   "200 noise records of 0.45 s, 0 hits on the other waveforms' frames at 20 dB (P25 FS + NID vetoed)")
    sources = ("ETSI TS 102 361-1 V2.5.1 9.1, 9.2, 10.2", "MMDVMHost DMRDefines.h (sync patterns)", "op25 frame_sync_magics.h")

    evidence_form = "events"            # one event per kept sync (its burst, its carrier); stats for the grid statistic
    extent = Extent(STANDARD, 7.6e3, "emission designator 7K60FXD (ETSI TS 102 361-1, 4FSK at 4800 sym/s)",
                    FRAMES, "bursts of 27.5 ms from their sync (TS 102 361-1); a base station's follow each other in 2.5 ms", join_s=0.005)

    def bound_events(self, events, search):
        """The module bound over these syncs (bound_of: both union bounds, the grid cluster found among them, the
        whole search's windows); a subset of fewer than MIN_HITS syncs does not verify (None)."""
        return bound_of(events, search) if len(events) >= MIN_HITS else None

    row_bytes_factor = 7.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = front_end_rows(X, nv, fs)
        out = [self._result(b.row(i), *f, rows[i].fc) for i, f in enumerate(search_rows(b))]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, info, fc):
        good = [h for h in hits if DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= DEV_RANGE_HZ[1]]
        members, fam = grid_cluster(good)
        for i, h in enumerate(good):
            h["on_grid"] = i in members
        n_win = int(info["windows"])
        k = len(good)
        q = payload_outer(good) if good else 0.5
        lp = sync_log10_p(q)
        events = hit_events(fe, good, fc, log10_p=lp + math.log10(len(SYNC_NAMES)))
        size = {"n": n_win, "n_samples": int(fe.n), "log10_p": lp}
        meas = {"carrier_offset_hz": round(fe.f_off), "sync_hits": len(hits), "syncs_kept": k, "on_grid": len(members),
                "family": fam or None, "windows": n_win, "bursts": int(len(fe.start)),
                "syncs": {n: sum(1 for h in good if h["sync"] == n) for n in SYNC_NAMES if any(h["sync"] == n for h in good)},
                "sync_errors": [h["n_err"] for h in good[:16]], "symbol_rate_hz": DMR_SYM_RATE}
        if good:
            meas["payload_outer_fraction"], meas["window_log10_p"] = round(q, 3), round(lp, 2)
            meas["deviation_hz"] = round(float(np.median([h["dev_hz"] for h in good])))
        grid = [good[i] for i in members]
        if len(grid) >= 2:
            s = np.array([h["sample"] for h in grid], dtype=np.float64)
            n = np.round((s - s[0]) / SLOT_SAMPLES)
            if n[-1] > 0:
                slope = float(np.polyfit(n, s, 1)[0]) if len(grid) > 2 else float((s[-1] - s[0]) / n[-1])
                meas["slot_period_ms"] = round(1e3 * slope / fe.fs, 4)
                meas["symbol_rate_hz"] = round(SLOT_SYMBOLS * fe.fs / slope, 1)
            lens = [int(fe.end[i] - fe.start[i]) for i in range(len(fe.start))
                    if any(fe.start[i] <= h["sample"] < fe.end[i] for h in grid)]
            if lens:
                meas["burst_ms"] = round(1e3 * float(np.median(lens)) / fe.fs, 1)
                meas["continuous"] = bool(max(lens) >= 2 * SLOT_SAMPLES)
        # bounds(n_win, fe.n, k, on grid, family)["pfa"] = bound_events of all the syncs (one sync alone is reported with
        # its bound, never verified: MIN_HITS)
        pfa = bound_of(events, size) if k else None
        if k:
            ev = (f"{k} DMR syncs (" + ", ".join(f"{n} x{c}" for n, c in meas["syncs"].items()) + f"), {len(members)} on one "
                  f"30 ms grid ({fam}), <= {SYNC_MAX_ERR} errors in {n_win} windows x 9 patterns, deviation "
                  f"{meas.get('deviation_hz')} Hz, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no DMR sync in {len(fe.start)} bursts"
        if 0 < k < MIN_HITS:
            ev += " (one sync: not verified)"
        r = self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                        handoff={"hits": good, "family": fam, "_front_end": fe, "_soft": info["_soft"]}, events=events,
                        search=size)
        r.verified = r.verified and k >= MIN_HITS
        return r


VERIFIER = DmrVerifier()
