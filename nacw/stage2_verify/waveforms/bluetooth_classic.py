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
Distinct means the 54 bits after the trailer differ in >= 8 places (or, for packets without a header, only one
counts): a source that repeats identical content (a BLE advertiser repeating its PDU) gives no second, independent
chance.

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
from ...core.dsp.fsk import FskFront, in_bursts, lowpass, n_windows, phases_soft
from ...core.dsp.resample import resample_to
from ...core.dsp.segments import run_labels, segment_median
from ...core.fec.window_code import byte_tables, error_table, integer_xp, lookup, sliding_words, window_syndromes
from ...core.dsp.recent import RecentResults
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
DISTINCT_MIN_DIFF = 8                  # header-region bits that must differ for a second packet to count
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
    (the spec allows +-75 kHz initial offset and +-40 kHz drift)."""
    xp = xp_of(iq)
    y, fs2 = resample_to(iq, fs, BT_FS, method="poly")
    y = lowpass(y, fs2, 0.65e6)
    st, en, cnt = find_segments(y, fs2, BURST_SMOOTH_S, 60e-6, margin_db=BURST_MARGIN_DB, gap_s=BURST_GAP_S)
    k = int(to_host(cnt))
    n = int(y.shape[-1])
    f = inst_freq(y, fs2, same_length=True)
    start = to_host(st)[:k].astype(np.int64)
    end = to_host(en)[:k].astype(np.int64)
    if k == 0:
        return FskFront(y, fs2, xp.zeros(n, dtype=xp.float32), start, end, 0.0, np.zeros(0), False)
    row = xp.zeros(k, dtype=xp.int64)
    s_x, e_x = xp.asarray(start), xp.asarray(end)
    med = segment_median(f[None, :], row, s_x, e_x)
    keep_x = xp.abs(med) <= MAX_BURST_OFFSET_HZ
    lab = run_labels(row, s_x, e_x, (1, n), xp)
    labc = xp.maximum(lab, 0)
    f = xp.where((lab >= 0) & keep_x[labc], f - med[labc], 0).astype(xp.float32)
    keep = to_host(keep_x).astype(bool)
    dcv = to_host(med).astype(np.float64)[keep]
    start, end = start[keep], end[keep]
    off = float(np.median(dcv)) if len(dcv) else 0.0
    return FskFront(y, fs2, f, start, end, off, dcv, bool(len(start) == 1 and start[0] == 0 and end[0] == n))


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
    (triples that disagree), dev_hz."""
    tabs, syn_tab, wt_tab, pat_tab, off, ones = code_tables()
    soft = phases_soft(fe.f, BT_SPS)                                     # (4, n_sym)
    xp = xp_of(soft)
    n_win = n_windows(fe.start, fe.end, BT_SPS, N_PHASES, 64) * 2
    if soft.shape[1] < 64 or len(fe.start) == 0:
        return [], n_win
    bits = (soft > 0).astype(xp.uint8)
    ix = integer_xp(xp, int(bits.size))                                  # the integer search on the GPU when there is one
    words = sliding_words(ix.asarray(bits))
    syn = window_syndromes(words, tabs) ^ ix.uint64(off)
    f0, i0 = lookup(syn, syn_tab)
    f1, i1 = lookup(syn ^ ix.uint64(ones), syn_tab)
    ph, sy = ix.nonzero(f0 | f1)
    if int(ph.shape[0]) == 0:
        return [], n_win
    pol = (~f0[ph, sy]).astype(ix.uint8)
    idx = ix.where(pol == 0, i0[ph, sy], i1[ph, sy])
    w = words[ph, sy]
    ph_h, sy_h, pol_h = to_host(ph).astype(np.int64), to_host(sy).astype(np.int64), to_host(pol).astype(np.int64)
    idx_h, w_h = to_host(idx).astype(np.int64), to_host(w)
    sample = sy_h * BT_SPS + ph_h
    keep = in_bursts(sample, 64 * BT_SPS, fe.start, fe.end)
    if not keep.any():
        return [], n_win
    ph_h, sy_h, pol_h, idx_h, w_h, sample = ph_h[keep], sy_h[keep], pol_h[keep], idx_h[keep], w_h[keep], sample[keep]
    # the bits around each hit (preamble, sync, trailer, header region) and the deviation, one gather
    g = _gather(soft, ph_h, sy_h, -4, 64 + AFTER_SYNC)
    vals = to_host(g)
    dev = np.abs(vals[:, 4:68]).mean(axis=1)
    bits = (vals > 0).astype(np.uint8)
    bits[pol_h == 1] ^= 1
    cand = []
    for j in range(len(sample)):
        word = int(w_h[j]) ^ ((1 << 64) - 1 if pol_h[j] else 0)
        fixed = word ^ int(pat_tab[idx_h[j]])
        b = bits[j]
        bi = np.searchsorted(fe.start, sample[j], side="right") - 1
        burst_end = int(fe.end[bi])
        sync_end = int(sample[j]) + 64 * BT_SPS
        has_hdr = burst_end >= sync_end + (AFTER_SYNC - 4) * BT_SPS
        id_pkt = burst_end <= sync_end + 12 * BT_SPS
        pre_err = int(np.sum(b[0:4] != preamble_bits(fixed)))
        trl_err = int(np.sum(b[68:72] != trailer_bits(fixed))) if has_hdr else -1
        hdr = b[72:72 + HDR_BITS]
        hdr_int = int(sum(int(v) << k for k, v in enumerate(hdr)))
        hdr_bad = int(np.sum((hdr[0::3] != hdr[1::3]) | (hdr[1::3] != hdr[2::3]))) if has_hdr else -1
        margin = float(np.min(np.abs(vals[j, 4:68])))
        cand.append({"sample": int(sample[j]), "phase": int(ph_h[j]), "sym": int(sy_h[j]), "pol": int(pol_h[j]),
                     "n_err": int(wt_tab[idx_h[j]]), "lap": lap_of(fixed), "pre_err": pre_err, "trl_err": trl_err,
                     "id_packet": bool(id_pkt), "has_header": bool(has_hdr), "hdr": hdr_int, "hdr_bad": hdr_bad,
                     "dev_hz": float(dev[j]), "burst_us": round((burst_end - int(sample[j])) / BT_FS * 1e6 + 4.0, 1),
                     "_margin": margin})
    cand.sort(key=lambda h: h["sample"])
    hits: list[dict] = []
    for h in cand:                                    # one hit per packet and LAP: adjacent phases of one packet
        prev = next((o for o in reversed(hits) if o["lap"] == h["lap"] and h["sample"] - o["sample"] < 32 * BT_SPS), None)
        if prev is None:
            hits.append(h)
        elif (h["n_err"], -h["_margin"]) < (prev["n_err"], -prev["_margin"]):
            hits[hits.index(prev)] = h
    for h in hits:
        del h["_margin"]
    return hits, n_win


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


def distinct_packets(hits: list[dict]) -> list[dict]:
    """The hits of one LAP that count as independent packets: header region differing in >= DISTINCT_MIN_DIFF bits
    from every one kept before (best hits first); packets without a header region count once."""
    kept: list[dict] = []
    no_hdr = False
    for h in sorted(hits, key=hit_log10_p):
        if not h["has_header"]:
            if not no_hdr:
                kept.append(h)
                no_hdr = True
            continue
        if all((not o["has_header"]) or bin(h["hdr"] ^ o["hdr"]).count("1") >= DISTINCT_MIN_DIFF for o in kept):
            kept.append(h)
    return kept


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
_RECENT = RecentResults(size=2)          # neighbouring tracks on one channel share the band's search (core/dsp/recent.py)


class BluetoothClassicVerifier(Verifier):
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
                   "k distinct packets); p = 16 V(64, e) / 2^40 (/ 2^4 per exact preamble / trailer); N = 64-bit windows in "
                   "bursts x 4 phases x 2 polarities; + log10 3")
    sources = ("Bluetooth Core Specification 6.0 Vol 2 Part B 6.3 (access code), 1.2 (LAP, GIAC / DIAC)",
               "libbtbb lib/src/bluetooth_packet.c (PN, generator, Barker, sync-word tables reproduced bit for bit)")

    evidence_form = "events"           # one event per access code (its burst, its carrier, its LAP, hit_log10_p)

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

    def verify(self, em, cand=None):
        """Base-class verify, remembered per (capture, time window, channels, SNR skip): the result depends on nothing
        else, so a second track on the same channel gets a copy instead of a second search."""
        key = (em.t0, em.t1, tuple(self.centres(em, cand)), em.snr_db is not None and em.snr_db < self.min_snr_db, self.engine_key())
        r = _RECENT.get(em.source, key)
        if r is None:
            r = super().verify(em, cand)
            _RECENT.put(em.source, key, r)
        return dataclasses.replace(r, handoff=dict(r.handoff), measurements=dict(r.measurements))

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        hits, n_win = search(fe)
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
