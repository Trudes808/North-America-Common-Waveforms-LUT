"""Bluetooth BR/EDR (Classic), signature: the 64-bit sync word of the access code is a codeword of the expurgated
(64,30) block code under a PN overlay, so a window that is (nearly) a valid sync word gives the piconet's LAP blind.

  front_end(iq, fs)   resample to 4 MSps (4 samples per symbol), 0.65 MHz channel filter, bursts, discriminator, each
                      burst's own carrier offset removed (bursts more than 250 kHz off the channel dropped), NumPy or CuPy
  search(fe)          the 40-bit syndrome of every 64-bit window at the 4 bit phases and both polarities (byte tables,
                      nacw.core.fec.window_code), looked up among the syndromes of <= 3 bit errors; the corrected word
                      gives the LAP; then the 4-bit preamble and trailer around it, the 54 header bits after it and the
                      deviation of its bits are read in one gather
  VERIFIER            BluetoothClassicVerifier: verified when one sync word, an inquiry access code, or the same LAP on
                      distinct packets is too improbable for chance (bounds below)

The code (Core 6.0 Vol 2 Part B 6.3.3.1; libbtbb bluetooth_packet.c): the 24-bit LAP a0..a23 is extended by the 6-bit
Barker word 001101 (a23 = 0) or 110010 (a23 = 1), XORed with PN bits 34..63, encoded systematically with
g(D) = 0260534236651 (octal, degree 34; info bits at positions 34..63), and the 64-bit result XORed with the PN word
0x83848D96BBCC54FC. Bit k of a word here is the k-th bit on air. Because the Barker bits follow from a23, the valid sync
words are an affine subspace of dimension 24: 40 check bits (34 parity + 6 Barker), minimum distance 14 between sync
words (the spec's expurgated code). The 30-bit code alone has a weight-2 word (D^63 + 1, since g | D^63 + 1), which is
why the check is made against the 24-dimensional code, not the 30-dimensional one.

False alarm (random bits: noise, whitened payloads, OFDM through the discriminator). One window is within e errors of
a valid sync word with p_e = V(64, e) / 2^40; a hit whose 4-bit preamble (and, when a header follows, 4-bit trailer)
is exact passes with a further 2^-4 each. N = 64-bit windows inside bursts x 4 phases x 2 polarities. The three bounds,
each with a factor 16 for choosing the error / preamble / trailer tier after the fact, and a factor 3 for taking
the smallest of them:
  * one sync word:        N p_i
  * an inquiry access code (GIAC 0x9E8B33 or a DIAC 0x9E8B00-3F, 64 known LAPs): N p_i 64 / 2^24
  * k distinct packets with one LAP: C(N, k) prod p_i / 2^(24 (k-1)) (the same 24-bit LAP k times)
Distinct is said of the header as its rate-1/3 code reads it, not of the bits on the air, because noise makes the bits
of one packet's copies differ: in both headers at most 6 of the 18 triples disagree within themselves (random bits do that
with 10^-3.6), and at least 4 triples say one thing with all three bits in one packet and the other thing with all three in the other. At a bit error rate p a copy
does that with C(18, 4) (2 p^3)^4: 10^-7.3 a pair at p = 0.1 (where a sync word passes one time in ten), 10^-10.9 at
0.05. Two headers of one link that are not copies differ in 9 of 18 triples as a rule and in fewer than 4 in 0.6 % of
pairs. A packet whose header is worse, or that has none, cannot be shown to be another one: beside others it adds
nothing. So a source that repeats its content (a BLE advertiser repeating its PDU) gives no second chance.

Labelling: stage 2 searches the whole capture in the box's band, and BR/EDR hops over every channel; since phase 5F
the file pipeline labels a box only from the access codes inside its own detector regions (nacw.pipeline.attribution),
which replaced the stopgap of phase W2-D (a box labelled only when <= 1.6 MHz wide and BR/EDR on >= 10 % of the bursts
in its band). Every hit's deviation (mean |f| of its 64 sync bits) must lie in 50-290 kHz (nominal 140-175 kHz, h 0.28-0.35;
noise-only hits measure 300-440 kHz); a measurement, not counted.
Sources: Bluetooth Core Specification 6.0 Vol 2 Part B 6.3 (access code), 1.2 (LAP, IAC); libbtbb (lib/src/
bluetooth_packet.c: PN, generator, Barker, btbb_gen_syncword tables, which these constants reproduce bit for bit).
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp.fm import inst_freq
from ...core.dsp.bursts import find_segments
from ...core.dsp.fsk import FskFront, lowpass, n_windows, phases_soft
from ...core.dsp.resample import resample_to
from ...core.dsp.segments import run_labels, segment_median
from ...core.extent import BURST, STANDARD, Extent
from ...core.fec.window_code import (byte_tables, error_table, integer_xp, lookup, sliding_words, syndromes_from_bits,  # noqa: F401
                                     window_syndromes, words_at)
from ...core.ble.rows import BurstTable, RowsThroughBatch, by_length, chain_heads, group_ids, stack_rows
from ...core.dsp.recent import RecentResults, copy_result, cut_key
from ...core.events import burst_event, burst_index
from ..base import LOG10_2, Verifier, log10_ball, poisson_bound

WAVEFORM_ID = "bluetooth_classic"

BT_FS = 4e6                            # 4 samples per symbol
BT_SPS = 4
BT_SYMBOL_RATE = 1e6
N_PHASES = 4
SYNC_GEN_OCT = 0o260534236651          # g(D), degree 34
SYNC_PN = 0x83848D96BBCC54FC           # PN overlay, bit k = k-th bit on air
BARKER = {0: 0b101100, 1: 0b010011}    # a24..a29 as an integer (bit 0 = a24): 001101 for a23 = 0, 110010 for a23 = 1
GIAC = 0x9E8B33
DIAC_FIRST, DIAC_LAST = 0x9E8B00, 0x9E8B3F
N_IAC = DIAC_LAST - DIAC_FIRST + 1     # GIAC is one of the 64 reserved inquiry LAPs
SYNC_MAX_ERR = 3
CHECK_BITS = 40                        # 2^24 valid sync words among 2^64
TIER_UNION = 16                        # error tiers x preamble exact or not x trailer exact or not
HDR_BITS = 54                          # 18 header bits at rate 1/3
AFTER_SYNC = 4 + HDR_BITS              # trailer + header
HDR_MAX_BAD = 3                        # a header is decoded when at most so many of its 18 triples disagree ...
HDR_TELLS_BAD = 6                      # ... and can tell two packets apart with so many
DISTINCT_MIN_TRIPLES = 4               # triples, unanimous in both headers, that must say the opposite for a second packet to count
DEV_RANGE_HZ = (50e3, 290e3)
SLOT_S = 625e-6
CHANNELS_HZ = tuple(2402e6 + 1e6 * k for k in range(79))
MAX_BURST_OFFSET_HZ = 250e3
BURST_SMOOTH_S, BURST_MARGIN_DB, BURST_GAP_S = 4e-6, 8.0, 2e-6


# ------------------------------------------------------------------------------------------ the sync-word code
def _polymod(v: int, g: int = SYNC_GEN_OCT) -> int:
    dg = g.bit_length() - 1
    while v and v.bit_length() - 1 >= dg:
        v ^= g << (v.bit_length() - 1 - dg)
    return v


def _encode30(data: int) -> int:
    """Systematic (64,30) encoding: data bit k at position 34 + k, parity = data(D) D^34 mod g(D) at 0..33."""
    v = (int(data) & ((1 << 30) - 1)) << 34
    return v | _polymod(v)


def sync_word(lap: int) -> int:
    """The 64-bit sync word of a LAP, bit k = k-th bit on air (libbtbb's 'host order')."""
    lap = int(lap) & 0xFFFFFF
    data = (BARKER[lap >> 23 & 1] << 24) | lap
    return _encode30(data ^ (SYNC_PN >> 34)) ^ SYNC_PN


SW0 = sync_word(0)
_ROWS = tuple(sync_word(1 << i) ^ SW0 for i in range(24))        # generators of the linear (64,24) code
_LOW34 = (1 << 34) - 1


def _lin_encode(lap: int) -> int:
    c = 0
    for i in range(24):
        if lap >> i & 1:
            c ^= _ROWS[i]
    return c


def lin_syndrome(w: int) -> int:
    """40-bit syndrome of the linear code: the 40 non-LAP positions (0..33, 58..63) of w minus the codeword its LAP
    positions (34..57) imply. Zero exactly for the 2^24 words of the linear code."""
    w = int(w)
    r = w ^ _lin_encode((w >> 34) & 0xFFFFFF)
    return (r & _LOW34) | ((r >> 58) << 34)


def lap_of(word: int) -> int:
    """The LAP of a (corrected) sync word."""
    return ((int(word) ^ SW0) >> 34) & 0xFFFFFF


def is_iac(lap: int) -> bool:
    return DIAC_FIRST <= int(lap) <= DIAC_LAST


@lru_cache(maxsize=1)
def code_tables():
    """(byte tables (8, 256), sorted syndromes of <= SYNC_MAX_ERR errors, their weights, their patterns, the syndrome
    offset of the affine code, the syndrome of the all-ones word) on the host; read-only."""
    tabs = byte_tables(lin_syndrome)
    syn, wt, pat = error_table(lin_syndrome, SYNC_MAX_ERR)
    off = np.uint64(lin_syndrome(SW0))
    ones = np.uint64(lin_syndrome((1 << 64) - 1))
    for a in (tabs, syn, wt, pat):
        a.setflags(write=False)
    return tabs, syn, wt, pat, off, ones


def word_bits(word: int, n: int = 64) -> np.ndarray:
    return np.array([(int(word) >> k) & 1 for k in range(n)], dtype=np.uint8)


def preamble_bits(word: int) -> np.ndarray:
    """4 alternating bits whose last differs from the sync word's first (1010 before s0 = 1, 0101 before s0 = 0)."""
    s0 = int(word) & 1
    return np.array([s0, 1 - s0, s0, 1 - s0], dtype=np.uint8)


def trailer_bits(word: int) -> np.ndarray:
    """4 alternating bits continuing the sync word's last bit (1010 after s63 = 0, 0101 after s63 = 1)."""
    s63 = int(word) >> 63 & 1
    return np.array([1 - s63, s63, 1 - s63, s63], dtype=np.uint8)


def access_code_bits(lap: int, trailer: bool = True) -> np.ndarray:
    """Preamble + sync word (+ trailer): 72 bits, or 68 for an ID packet."""
    w = sync_word(lap)
    parts = [preamble_bits(w), word_bits(w)] + ([trailer_bits(w)] if trailer else [])
    return np.concatenate(parts)


def hop_channels(fc_box: float, bw_box: float) -> list[float]:
    """The 1 MHz hop channels a detector box can mean, nearest first: the nearest one within 0.6 MHz of the box centre,
    and its neighbour when the centre lies more than 0.25 MHz off it. (Phase W2-D gave a box wider than 1.6 MHz none:
    LE 2M and LE advertising boxes took the BR/EDR label from the band; own-evidence attribution replaced that rule.)"""
    k = int(round((fc_box - CHANNELS_HZ[0]) / 1e6))
    if not 0 <= k <= 78 or abs(fc_box - CHANNELS_HZ[k]) > 0.6e6:
        return []
    out = [CHANNELS_HZ[k]]
    d = fc_box - CHANNELS_HZ[k]
    j = k + (1 if d > 0 else -1)
    if abs(d) > 0.25e6 and 0 <= j <= 78:
        out.append(CHANNELS_HZ[j])
    return out


# ------------------------------------------------------------------------------------------ front end and search
def front_end(iq, fs: float) -> FskFront:
    """4 MSps, 0.65 MHz channel filter, bursts (4 us smoothing, >= 60 us: an ID packet is 68 us), discriminator, each
    burst's median frequency removed. No common centring: the hop channel is known to the raster, and a centroid would
    follow a stronger neighbour (a BLE advertising channel 1 MHz away moved it by 0.6 MHz on air). Bursts whose median
    lies more than MAX_BURST_OFFSET_HZ off the channel are dropped: a transmitter on the next channel, not this one
    (the spec allows +-75 kHz initial offset and +-40 kHz drift). One row of front_end_rows."""
    return front_end_rows(iq[None, :] if iq.ndim == 1 else iq, fs)[1][0]


def front_end_rows(X, fs: float) -> tuple:
    """front_end on every row of X (B, N) of one length (phase 8F1): (F, fronts), F the (B, n) discriminators of the
    batch and one FskFront per row (its own arrays when B > 1), each as front_end on the row alone; two transfers (the
    burst table; the burst medians and their keep flags)."""
    xp = xp_of(X)
    B = int(X.shape[0])
    y, fs2 = resample_to(X, fs, BT_FS, method="poly")
    y = lowpass(y, fs2, 0.65e6)
    st, en, cnt = find_segments(y, fs2, BURST_SMOOTH_S, 60e-6, margin_db=BURST_MARGIN_DB, gap_s=BURST_GAP_S)
    n = int(y.shape[-1])
    f = inst_freq(y, fs2, same_length=True)
    bt = BurstTable.of(st, en, xp.asarray(cnt).reshape(B), n)
    copy = B > 1
    if len(bt.s) == 0:
        f = xp.zeros((B, n), dtype=xp.float32)
        return f, [FskFront(y[b].copy() if copy else y[b], fs2, f[b], bt.start[b], bt.end[b], 0.0, np.zeros(0), False) for b in range(B)]
    row, s_x, e_x = xp.asarray(bt.row), xp.asarray(bt.s), xp.asarray(bt.e)
    med = segment_median(f, row, s_x, e_x)
    keep_x = xp.abs(med) <= MAX_BURST_OFFSET_HZ
    lab = run_labels(row, s_x, e_x, (B, n), xp).reshape(B, n)
    labc = xp.maximum(lab, 0)
    f = xp.where((lab >= 0) & keep_x[labc], f - med[labc], 0).astype(xp.float32)
    mk = to_host(xp.stack([med.astype(xp.float64), keep_x.astype(xp.float64)]))
    medh, keep = mk[0], mk[1].astype(bool)
    out, j = [], 0
    for b in range(B):
        k = len(bt.start[b])
        kb = keep[j: j + k]
        dcv = medh[j: j + k][kb]
        start, end = bt.start[b][kb], bt.end[b][kb]
        off = float(np.median(dcv)) if len(dcv) else 0.0
        out.append(FskFront(y[b].copy() if copy else y[b], fs2, f[b].copy() if copy else f[b], start, end, off, dcv,
                            bool(len(start) == 1 and start[0] == 0 and end[0] == n)))
        j += k
    return f, out


def _gather(soft, rows: np.ndarray, syms: np.ndarray, lo: int, hi: int):
    """soft[rows, syms + lo : syms + hi] for every hit (zeros past the record): (n_hits, hi - lo) on the backend."""
    xp = xp_of(soft)
    n_sym = soft.shape[1]
    r = xp.asarray(rows.astype(np.int64))
    idx = xp.asarray(syms.astype(np.int64))[:, None] + xp.arange(lo, hi)[None, :]
    ok = (idx >= 0) & (idx < n_sym)
    return xp.where(ok, soft[r[:, None], xp.clip(idx, 0, n_sym - 1)], 0)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Valid sync words (<= SYNC_MAX_ERR errors) inside the bursts, at every bit phase and both polarities, one per
    packet. Returns (hits, windows searched incl. phases and polarities). Each hit: sample, phase, sym, pol, n_err,
    lap, pre_err, trl_err (-1 when no header follows), id_packet, hdr (54 header-region bits as an int), hdr_bad
    (triples that disagree), dev_hz. One row of search_rows."""
    return search_rows(fe.f[None, :], [fe])[0]


HIT_COLS = ("row", "sample", "phase", "sym", "pol", "n_err", "lap", "pre_err", "trl_err", "id_packet", "has_header", "hdr",
            "hdr_bad", "burst_end")


def search_rows(F, fronts: list) -> list[tuple[list[dict], int]]:
    """search on every row of F (B, n) (the discriminators of `fronts`, one length; phase 8F1), each row as alone. On the
    backend: the syndrome search of every row's windows (window_code, integer, exact), the windows inside a burst of
    their own row (BurstTable), and the bits around every hit in one gather (corrected word, LAP, preamble / trailer
    errors, header region, header-triple disagreements, the burst's end, deviation and the weakest sync bit). One
    transfer brings the per-hit numbers back; one hit per packet and LAP is kept on the host by the single-row rule
    (dedupe_hits). Three reads of a count (windows on a syndrome, inside a burst) and that transfer."""
    tabs, syn_tab, wt_tab, pat_tab, off, ones = code_tables()
    xp = xp_of(F)
    B = int(F.shape[0])
    soft = phases_soft(F, BT_SPS)                                        # (B, 4, n_sym)
    n_sym = int(soft.shape[-1])
    out: list = [([], n_windows(fe.start, fe.end, BT_SPS, N_PHASES, 64) * 2) for fe in fronts]
    if n_sym < 64 or not any(len(fe.start) for fe in fronts):
        return out
    bits = (soft > 0).astype(xp.uint8)
    ix = integer_xp(xp, int(bits.size))                                  # the integer search on the GPU when there is one
    ibits = ix.asarray(bits)
    syn = syndromes_from_bits(ibits, tabs, int(off))                     # window_syndromes(sliding_words(bits)) ^ off
    f0, i0 = lookup(syn, syn_tab)
    f1, i1 = lookup(syn ^ ix.uint64(ones), syn_tab)
    rb, ph, sy = ix.nonzero(f0 | f1)
    if int(rb.shape[0]) == 0:
        return out
    pol = (~f0[rb, ph, sy]).astype(ix.uint8)
    idx = ix.where(pol == 0, i0[rb, ph, sy], i1[rb, ph, sy])
    w = words_at(ibits, (rb, ph, sy))
    if xp is np and ix is not np:                                        # host stages, integer search on the GPU
        rb, ph, sy, pol, idx, w = (to_host(a) for a in (rb, ph, sy, pol, idx, w))
    rb, ph, sy, pol, idx = (a.astype(xp.int64) for a in (rb, ph, sy, pol, idx))
    bt = BurstTable(*_burst_lists(fronts), n=int(F.shape[-1]))
    sample = sy * BT_SPS + ph
    k = xp.nonzero(bt.inside(rb, sample, 64 * BT_SPS, xp))[0]
    if int(k.shape[0]) == 0:
        return out
    rb, ph, sy, pol, idx, w, sample = rb[k], ph[k], sy[k], pol[k], idx[k], w[k], sample[k]
    # the bits around each hit (preamble, sync, trailer, header region), the deviation and the weakest sync bit
    lo, hi = -4, 64 + AFTER_SYNC
    gi = sy[:, None] + xp.arange(lo, hi)[None, :]
    vals = xp.where((gi >= 0) & (gi < n_sym), soft[rb[:, None], ph[:, None], xp.clip(gi, 0, n_sym - 1)], 0)
    av = xp.abs(vals[:, 4:68])
    dev = av.mean(axis=1)
    margin = av.min(axis=1)
    hb = ((vals > 0).astype(xp.int64) ^ pol[:, None])                     # (H, 126): bit j = bit lo + j around the sync
    full = xp.uint64(0xFFFFFFFFFFFFFFFF)
    word = xp.where(pol == 1, w ^ full, w)
    fixed = word ^ _dev_table(xp, "patterns", pat_tab)[idx]
    lap = ((fixed ^ xp.uint64(SW0)) >> xp.uint64(34)) & xp.uint64(0xFFFFFF)
    s0 = (fixed & xp.uint64(1)).astype(xp.int64)
    s63 = ((fixed >> xp.uint64(63)) & xp.uint64(1)).astype(xp.int64)
    alt = xp.arange(4)[None, :] % 2
    pre = xp.where(alt == 0, s0[:, None], 1 - s0[:, None])                # s0, 1 - s0, s0, 1 - s0
    trl = xp.where(alt == 0, 1 - s63[:, None], s63[:, None])              # 1 - s63, s63, 1 - s63, s63
    burst_end = bt.burst_end(rb, sample, xp)
    sync_end = sample + 64 * BT_SPS
    has_hdr = burst_end >= sync_end + (AFTER_SYNC - 4) * BT_SPS
    id_pkt = burst_end <= sync_end + 12 * BT_SPS
    pre_err = (hb[:, 0:4] != pre).sum(axis=1)
    trl_err = xp.where(has_hdr, (hb[:, 68:72] != trl).sum(axis=1), -1)
    hdr = hb[:, 72:72 + HDR_BITS]
    hdr_int = (hdr.astype(xp.uint64) << xp.arange(HDR_BITS, dtype=xp.uint64)[None, :]).sum(axis=1, dtype=xp.uint64)
    t = hdr.reshape(-1, HDR_BITS // 3, 3)
    hdr_bad = xp.where(has_hdr, ((t[:, :, 0] != t[:, :, 1]) | (t[:, :, 1] != t[:, :, 2])).sum(axis=1), -1)
    n_err = _dev_table(xp, "weights", wt_tab.astype(np.int64))[idx]
    ints = xp.stack([rb, sample, ph, sy, pol, n_err, lap.astype(xp.int64), pre_err.astype(xp.int64), trl_err.astype(xp.int64),
                     id_pkt.astype(xp.int64), has_hdr.astype(xp.int64), hdr_int.astype(xp.int64), hdr_bad.astype(xp.int64),
                     burst_end.astype(xp.int64)], axis=1)
    H = int(ints.shape[0])
    host = to_host(xp.concatenate([ints.reshape(-1).view(xp.uint8), dev.astype(xp.float32).view(xp.uint8),
                                   margin.astype(xp.float32).view(xp.uint8)]))
    nums = host[: 8 * len(HIT_COLS) * H].view(np.int64).reshape(H, len(HIT_COLS))
    devh = host[8 * len(HIT_COLS) * H: (8 * len(HIT_COLS) + 4) * H].view(np.float32)
    margh = host[(8 * len(HIT_COLS) + 4) * H:].view(np.float32)
    for b, keep in enumerate(dedupe_hits(nums, margh)):
        hits = []
        for j in keep:
            r = nums[j]
            be = int(r[13])
            hits.append({"sample": int(r[1]), "phase": int(r[2]), "sym": int(r[3]), "pol": int(r[4]), "n_err": int(r[5]),
                         "lap": int(r[6]), "pre_err": int(r[7]), "trl_err": int(r[8]), "id_packet": bool(r[9]),
                         "has_header": bool(r[10]), "hdr": int(np.uint64(r[11])), "hdr_bad": int(r[12]),
                         "dev_hz": float(devh[j]), "burst_us": round((be - int(r[1])) / BT_FS * 1e6 + 4.0, 1)})
        out[b] = (hits, out[b][1])
    return out


def dedupe_hits(nums: np.ndarray, margin: np.ndarray) -> list[list[int]]:
    """One hit per packet and LAP, per row: the single-row rule (in sample order, a hit within 32 symbols of the hit kept
    for its LAP replaces it when it has fewer errors, then a larger weakest-bit margin; else it is kept on its own),
    returned per row as indices into `nums` in the order that rule leaves its list (by the sample of each group's
    first hit). Vectorised: every hit within 32 symbols of its group's first hit joins (chain_heads); where the hit after
    a group lies within 32 symbols of the group's kept hit the walk would go on, and that (row, LAP) is walked hit by
    hit as the single-row loop does."""
    H = len(nums)
    B = int(nums[:, 0].max()) + 1 if H else 0
    out: list = [[] for _ in range(B)]
    if H == 0:
        return out
    rb, sample, lap, n_err = nums[:, 0], nums[:, 1], nums[:, 6], nums[:, 5]
    o = np.lexsort((sample, lap, rb))
    first = np.ones(H, dtype=bool)
    first[1:] = (rb[o][1:] != rb[o][:-1]) | (lap[o][1:] != lap[o][:-1])
    sep = 32 * BT_SPS
    head = chain_heads(sample[o], first, sep, np)
    g = group_ids(head, np)
    gs = np.flatnonzero(head)
    # the kept hit of each group: the fewest errors, then the largest margin, the first of equals (strictly better replaces)
    key_err, key_m = n_err[o], -margin[o].astype(np.float64)
    o2 = np.lexsort((np.arange(H), key_m, key_err, g))
    best = o2[np.r_[0, np.flatnonzero(np.diff(g[o2])) + 1]]                       # per group, in group order
    # the next hit of the same (row, LAP) after each group: does the walk continue from the kept hit?
    nxt = np.r_[gs[1:], H]
    same = np.zeros(len(gs), dtype=bool)
    same[:-1] = ~first[gs[1:]]
    walk = same & (sample[o][np.minimum(nxt, H - 1)] - sample[o][best] < sep)
    seg = np.cumsum(first) - 1                                                     # (row, LAP) segment of each sorted hit
    bad_seg = np.unique(seg[gs[walk]])
    keep_sorted = list(best[~np.isin(seg[gs], bad_seg)])
    firsts = {int(b): int(gs[i]) for i, b in enumerate(best) if not np.isin(seg[gs[i]], bad_seg)}
    pos = {int(b): int(o[firsts[int(b)]]) for b in keep_sorted}                  # list position: the group's first hit
    for sgi in bad_seg:                                                            # the single-row walk on these
        idxs = np.flatnonzero(seg == sgi)
        kept: list = []                                                            # [kept index, first index]
        for i in idxs:
            if kept and sample[o][i] - sample[o][kept[-1][0]] < sep:
                k0 = kept[-1][0]
                if (key_err[i], key_m[i]) < (key_err[k0], key_m[k0]):
                    kept[-1][0] = i
            else:
                kept.append([i, i])
        for k0, f0 in kept:
            keep_sorted.append(k0)
            pos[int(k0)] = int(o[f0])
    for k in keep_sorted:
        j = int(o[k])
        out[int(rb[j])].append((sample[pos[int(k)]], j))
    return [[j for _, j in sorted(x)] for x in out]


def _dev_table(xp, name: str, a: np.ndarray):
    """A code table (code_tables: the error patterns, their weights) on the backend (the device: once)."""
    if xp is np:
        return a
    from ...core.dsp._util import device_const
    return device_const(("bt_classic", name, SYNC_MAX_ERR), lambda: a)


def _burst_lists(fronts: list) -> tuple:
    start = [np.asarray(fe.start, dtype=np.int64) for fe in fronts]
    end = [np.asarray(fe.end, dtype=np.int64) for fe in fronts]
    row = np.concatenate([np.full(len(s), b, dtype=np.int64) for b, s in enumerate(start)]) if start else np.zeros(0, np.int64)
    return start, end, row, (np.concatenate(start) if start else row), (np.concatenate(end) if end else row)


# ------------------------------------------------------------------------------------------ bounds
def hit_log10_p(h: dict) -> float:
    """log10 P(a random window passes as this hit did): V(64, e) / 2^40, x 2^-4 for an exact preamble and again for an
    exact trailer, x TIER_UNION (the tier is chosen after the fact)."""
    lp = log10_ball(64, h["n_err"]) - CHECK_BITS * LOG10_2 + math.log10(TIER_UNION)
    if h["pre_err"] == 0:
        lp -= 4 * LOG10_2
    if h.get("trl_err", -1) == 0:
        lp -= 4 * LOG10_2
    return lp


def clear_triples(hdr: int) -> tuple[int, int]:
    """(18-bit mask of the header's triples that are 111, the same for 000)."""
    ones = zeros = 0
    for i in range(HDR_BITS // 3):
        v = hdr >> 3 * i & 7
        ones |= (v == 7) << i
        zeros |= (v == 0) << i
    return ones, zeros


def distinct_packets(hits: list[dict]) -> list[dict]:
    """The hits of one LAP that count as independent packets, best first: those whose header is clean enough (HDR_TELLS_BAD) and says the opposite of every one kept before in >= DISTINCT_MIN_TRIPLES
    triples that are unanimous in both, so that bit errors do not make a copy a second packet. Where no header is, the best hit alone."""
    kept: list[dict] = []
    said: list[tuple[int, int]] = []
    order = sorted(hits, key=hit_log10_p)
    for h in order:
        if not h["has_header"]:
            continue
        ones, zeros = clear_triples(int(h["hdr"]))
        if (ones | zeros).bit_count() < HDR_BITS // 3 - HDR_TELLS_BAD:
            continue
        if all((ones & z | zeros & o).bit_count() >= DISTINCT_MIN_TRIPLES for o, z in said):
            kept.append(h)
            said.append((ones, zeros))
    return kept or order[:1]


def log10_comb(n: float, k: int) -> float:
    n = max(float(n), float(k))
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def bound(hits: list[dict], n_win: int, max_k: int = 8) -> tuple[float | None, str, dict]:
    """The smallest of the three bounds (module docstring) + log10 3, and which one it was, and the hits by LAP."""
    good = [h for h in hits if DEV_RANGE_HZ[0] <= h["dev_hz"] <= DEV_RANGE_HZ[1]]
    by_lap: dict[int, list[dict]] = {}
    for h in good:
        by_lap.setdefault(h["lap"], []).append(h)
    if not good:
        return None, "", by_lap
    ln = math.log10(max(n_win, 1))
    best, kind = 0.0, ""
    for lap, hs in by_lap.items():
        ps = sorted(hit_log10_p(h) for h in hs)
        b1 = ln + ps[0]
        if b1 < best:
            best, kind = b1, "one sync word"
        if is_iac(lap):
            bi = ln + ps[0] + math.log10(N_IAC) - 24 * LOG10_2
            if bi < best:
                best, kind = bi, "inquiry access code"
        dp = sorted(hit_log10_p(h) for h in distinct_packets(hs))
        for k in range(2, min(len(dp), max_k) + 1):
            bk = log10_comb(n_win, k) + sum(dp[:k]) - 24 * (k - 1) * LOG10_2 + math.log10(max_k - 1)
            if bk < best:
                best, kind = bk, f"one LAP on {k} distinct packets"
    return min(0.0, best + math.log10(3)), kind, by_lap


# ------------------------------------------------------------------------------------------ events (phase 5F)
HOP_HZ = 1.0e6                         # a BR packet's energy: its 1 MHz hop channel around the burst's own carrier
HIT_KEYS = ("lap", "n_err", "pre_err", "trl_err", "has_header", "hdr", "hdr_bad", "id_packet", "dev_hz", "burst_us",
            "sample", "phase", "sym", "pol")


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "packet", bits: float = 0.0) -> list:
    """One Event per access-code hit: the burst it was found in, on the burst's own carrier (the hop channel + the
    burst's median offset: no common centring here), its own term hit_log10_p, grouped by LAP; `stats` keeps the hit's
    fields the bound and the demodulator read (never written out)."""
    out = []
    for h in hits:
        i = burst_index(fe.start, fe.end, h["sample"])
        f = fc + (float(fe.dc[i]) if 0 <= i < len(fe.dc) else 0.0)
        out.append(burst_event(fe.start, fe.end, fe.fs, i, h["sample"], f, HOP_HZ, kind, min_s=366e-6,
                               log10_p=hit_log10_p(h), bits=bits, group=h["lap"],
                               stats={k: h[k] for k in HIT_KEYS if k in h}))
    return out


def hits_of(events: list) -> list[dict]:
    """The hit dicts back from events (the bound and the per-LAP decode read them)."""
    return [dict(e.stats) for e in events]


# ------------------------------------------------------------------------------------------ the verifier
# neighbouring tracks on one channel share the band's search (core/dsp/recent.py); phase 8F1: kept per cut, so the base
# carrier loop, the batched rows and the live loop's direct calls share them
_RECENT = RecentResults(size=4)


class BluetoothClassicVerifier(RowsThroughBatch, Verifier):
    """BR/EDR access codes on one 1 MHz hop channel: the sync word as a codeword of the expurgated (64,30) code."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth BR/EDR (Classic) access code"
    bandwidth_hz = 2e6                 # the BLE verifier's cut: shared through Emission.extract_cached on 2402/2426/2480
    oversample = 2.0
    centre_rule = "box"                # snapped to the 1 MHz hop channels by centres(): no fixed-channel rule, so the
                                       # cascade tries Classic only where stage 1 names it (a fixed rule would add it to
                                       # every 2.4 GHz box, Wi-Fi included, and label them by any BR packet on that channel)
    min_snr_db = 3.0
    signature = ("64-bit sync word = codeword of the expurgated (64,30) BCH code with the PN overlay (40 check bits, <= 3 "
                 "errors), LAP recovered blind; 4-bit preamble and trailer; 1 Msym/s GFSK, deviation 50-290 kHz")
    false_alarm = ("min of N p (one sync word), N p 64 / 2^24 (inquiry access code), C(N, k) prod p / 2^(24 (k-1)) (one LAP on "
                   "k packets whose headers, as the rate-1/3 code reads them, differ); p = 16 V(64, e) / 2^40 (/ 2^4 per exact preamble / trailer); N = 64-bit windows in "
                   "bursts x 4 phases x 2 polarities; + log10 3")
    sources = ("Bluetooth Core Specification 6.0 Vol 2 Part B 6.3 (access code), 1.2 (LAP, GIAC / DIAC)",
               "libbtbb lib/src/bluetooth_packet.c (PN, generator, Barker, sync-word tables reproduced bit for bit)")

    evidence_form = "events"           # one event per access code (its burst, its carrier, its LAP, hit_log10_p)
    extent = Extent(STANDARD, 1e6, "20 dB bandwidth at most 1 MHz (Bluetooth Core, vol 2 part A)", BURST, "the packet's own burst, preamble to its last symbol")

    def centres(self, em, cand=None):
        return hop_channels(em.fc, em.bw)

    def bound_events(self, events, search):
        """The three bounds of `bound` (one sync word, an inquiry access code, one LAP on k distinct packets) over these
        events, N = the windows of the whole search."""
        if not events:
            return None
        pfa, _, _ = bound(hits_of(events), int(search.get("n", 1)))
        return pfa

    def bound_linked(self, events, search, known, n_known):
        """Identity-linked (phase 6B): the access codes among these whose LAP is one of the n_known LAPs confirmed
        elsewhere in the recording. Such a window must also match one of n_known 24-bit LAPs: each distinct packet's term
        is hit_log10_p(h) x n_known / 2^24, and k of them among the N windows of the whole search are bounded by the
        Poisson form (poisson_bound). None without such a packet."""
        by: dict = {}
        for h in hits_of(events):
            if h["lap"] in known and not is_iac(h["lap"]):
                by.setdefault(h["lap"], []).append(h)
        ps = [hit_log10_p(h) - 24 * LOG10_2 + math.log10(max(int(n_known), 1)) for hs in by.values() for h in distinct_packets(hs)]
        return poisson_bound(ps, float(search.get("n", 1))) if ps else None

    # phase 8F1: the batched contract, native. Rows of one length go through one front end and one syndrome search
    # (search_rows: on the device to one transfer of per-hit numbers); a row whose cut was searched before (_RECENT, per
    # cut) is served from it, and rows with one cut (tracks on one hop channel) are searched once
    rows_native = True
    row_bytes_factor = 6.0             # pool peak / row bytes (measured 5.7 on 0.5 s real cuts, B = 1 and 8)

    def verify_rows(self, X, fs, rows):
        out: list = [None] * len(rows)
        todo: dict = {}
        keys = []
        for i, row in enumerate(rows):
            ck = cut_key(row, self.bandwidth_hz, self.oversample)
            keys.append(ck)
            hit = _RECENT.get(*ck) if ck is not None else None
            if hit is not None:
                out[i] = copy_result(hit)
            else:
                todo.setdefault(("cut", id(ck[0])) + ck[1] if ck is not None else ("row", i), []).append(i)
        lead = [ids[0] for ids in todo.values()]
        for n, js in by_length([rows[i] for i in lead], [X[i] for i in lead]).items():
            ids = [lead[j] for j in js]
            F, fronts = front_end_rows(stack_rows(X, ids, n), fs)
            for i, fe, (hits, n_win) in zip(ids, fronts, search_rows(F, fronts)):
                r = self._result(fe, hits, n_win, rows[i].fc)
                if keys[i] is not None:
                    _RECENT.put(keys[i][0], keys[i][1], r)
                out[i] = copy_result(r)
        for ids in todo.values():
            for i in ids[1:]:
                out[i] = copy_result(out[ids[0]])
        return out

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        hits, n_win = search(fe)
        return self._result(fe, hits, n_win, fc)

    def _result(self, fe, hits, n_win, fc):
        """The VerifyResult of one row from its front end and search."""
        _, kind, by_lap = bound(hits, n_win)
        good = [h for hs in by_lap.values() for h in hs]
        good.sort(key=lambda h: h["sample"])
        events = hit_events(fe, good, fc)
        pfa = self.bound_events(events, {"n": n_win})
        share = len(good) / max(len(fe.start), 1)
        n_lap = len(by_lap)
        rep = sum(1 for hs in by_lap.values() if len(distinct_packets(hs)) >= 2)
        dev = float(np.median([h["dev_hz"] for h in good])) if good else None
        meas = {"carrier_offset_hz": round(fe.f_off), "packets": len(good), "sync_hits": len(hits), "laps": n_lap,
                "laps_repeated": rep, "inquiry_packets": sum(1 for h in good if is_iac(h["lap"])),
                "id_packets": sum(1 for h in good if h["id_packet"]), "windows": n_win, "bursts": int(len(fe.start)),
                "deviation_hz": (round(dev) if dev else None), "symbol_rate_hz": BT_SYMBOL_RATE, "bound": kind,
                "share_of_bursts": round(share, 3), "sync_errors": [h["n_err"] for h in good[:12]]}
        if good:
            ev = (f"{len(good)} BR/EDR access codes (<= {SYNC_MAX_ERR} errors), {n_lap} LAPs ({rep} on >= 2 distinct packets), "
                  f"deviation {meas['deviation_hz']} Hz, {n_win} windows, bound: {kind}, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no BR/EDR sync word in {len(fe.start)} bursts ({n_win} windows)"
        return self.result(pfa if good else None, score=float(len(good)), evidence=ev, measurements=meas,
                           handoff={"hits": good, "windows": n_win, "_front_end": fe, "channel": int(round((fc - CHANNELS_HZ[0]) / 1e6))},
                           events=events, search={"n": n_win})


VERIFIER = BluetoothClassicVerifier()
