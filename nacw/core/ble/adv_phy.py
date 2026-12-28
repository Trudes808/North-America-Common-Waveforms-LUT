"""LE 1M legacy advertising on the primary channels 37 / 38 / 39: the receive chain shared by `bluetooth_le` and the
formats that ride on its packets (`ble_beacons_trackers`), so that either waveform's files plus nacw/core are enough
to lift it out.

    fe = front_end(iq, fs)                         # 8 MSps, filters, bursts (hysteresis), discriminator, per-burst DC
    hits, n_win = search(fe)                       # preamble + access address 0x8E89BED6, <= 2 errors, 2 preamble forms
    r = signature(iq, fs, fc, bound_fn)            # the bluetooth_le signature test: bound, measurements, handoff, events
    pdus, n_tried = adv_pdus(fe, hits, channel)    # [(hit index, PDU bytes = header + payload)] whose CRC-24 passes
    ev = hit_events(fe, hits, fc, ...)             # one core.types.Event per packet: its burst, its carrier (phase 5F)

Phase 8F1, rows: the same chain over the rows of a stage call (many cuts at once, on the device), each row's result
that of the row alone, and the single-row functions above are its one-row case:

    F, fronts = front_end_rows(X, fs)              # X (B, N), rows of one length
    [(hits, n_win)] = search_rows(F, fronts)       # every row's hits: one table transfer, one deviation transfer
    sigs = signatures(X, fs, rows, bound_fn)       # signature per StageRow, kept per cut for both waveforms (SIGNATURES)
    [(pdus, tried)] = pdu_rows(items)              # every row's PDUs: one gather per row, one ragged CRC, one transfer

The constants, the front end, the search and the PDU reader were bluetooth_le's stage files' (phase 2A); they moved
here unchanged and those files import them. The bound is passed in (the verifier's bound_events: the Poisson form
of the stage-2 base over the packets' HIT_LOG10_P terms, so a track's own packets are bounded by the same code).
Sources: Bluetooth Core Specification 5.4 Vol 6 Part B 2.1 (preamble, access address), 1.2 (advertising AA), 3.1.1
(CRC-24), 3.2 (whitening).
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..bits import bits_lsb_to_bytes, bytes_to_bits_lsb, int_to_bits  # noqa: F401  (bits_lsb_to_bytes: callers)
from ..events import burst_event, burst_index
from ..dsp.correlate import hard_pattern_search
from ..dsp.fm import inst_freq
from ..dsp.fsk import FskFront, hit_table, lowpass, n_windows, phases_soft
from ..dsp.hysteresis import find_segments_hysteresis
from ..dsp.recent import RecentResults, cut_key
from ..dsp.resample import resample_to
from ..dsp.segments import run_labels, segment_median
from ..dsp.sync import center, segments_mask
from ..fec.gf2 import crc_ok_ragged, crc_value, pack_bits
from .rows import BurstTable, by_length, chain_heads, group_ids, stack_rows

ADV_AA = 0x8E89BED6
ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}
FS = 8e6                              # 8 samples per bit
SPS = 8
BIT_RATE = 1e6
AA_BITS = bytes_to_bits_lsb(ADV_AA.to_bytes(4, "little"))                              # air order, LSB first
# the preamble alternates and its last bit differs from the access address's first (Core 5.4 Vol 6 Part B 2.1.1: 0xAA
# for an AA whose LSB is 0, sent LSB first: 0 1 0 1 0 1 0 1, then AA 0 1 1 0 ...); checked on air (2026-12-19: 8314
# access addresses in the ism2g4 stress capture, none with the other preamble)
PREAMBLE_BITS = np.array([(i + int(AA_BITS[0])) % 2 for i in range(8)], dtype=np.uint8)
# the pre-phase-2A test encoder (synth ble_adv_bits, used by the pinned scenes) sends the complement of that preamble
LEGACY_PREAMBLE_BITS = 1 - PREAMBLE_BITS
SYNC_BITS = np.concatenate([PREAMBLE_BITS, AA_BITS])                                      # 40 bits
SYNC_BANK = (SYNC_BITS, np.concatenate([LEGACY_PREAMBLE_BITS, AA_BITS]))
SYNC_MAX_ERR = 2
DEV_RANGE_HZ = (120e3, 420e3)
PDU_TYPES = {0: "ADV_IND", 1: "ADV_DIRECT_IND", 2: "ADV_NONCONN_IND", 3: "SCAN_REQ", 4: "SCAN_RSP", 5: "CONNECT_IND", 6: "ADV_SCAN_IND", 7: "ADV_EXT_IND"}
MAX_BODY_BITS = 16 + 8 * 255 + 24
CRC_INIT = 0x555555
CRC_POLY = 0x00065B
BURST_HIGH_DB, BURST_LOW_DB = 8.0, 4.0    # a burst rises above floor + 8 dB somewhere and lasts while above floor + 4 dB
CHANNEL_HZ = 1.0e6                        # an LE 1M packet's energy: +-500 kHz around its carrier (an event's band)
MAX_PACKET_S = 376e-6                     # the longest legacy advertising packet (a hit outside any burst spans this)
# a hit's own false-alarm term: one 40-bit window within SYNC_MAX_ERR errors of one of the 2 patterns,
# 2 x V(40, 2) / 2^40 (= stage2_verify.base.log10_pattern_p(40, 2) + log10 2)
HIT_LOG10_P = math.log10(2 * sum(math.comb(40, i) for i in range(SYNC_MAX_ERR + 1))) - 40 * math.log10(2)


# ------------------------------------------------------------------------------------------ front end and search
def front_end(iq, fs: float) -> FskFront:
    """8 MSps, 1.1 MHz channel filter, bursts (4 us smoothing, >= 40 us, hysteresis 8 / 4 dB over the floor), centring,
    0.75 MHz filter, discriminator, per-burst DC removed. The chain of nacw.core.dsp.fsk.fsk_front_end with its burst
    finder replaced by nacw.core.dsp.hysteresis: the single 8 dB line cut packets at 7-9 dB SNR into fragments shorter
    than the sync word, so verification fell from 20 / 20 at 6 dB to 3 / 20 at 8 dB (tests/test_wf_bluetooth_le.py).
    One row of front_end_rows (phase 8F1: the same arithmetic as the single-row chain it replaced)."""
    return front_end_rows(iq[None, :] if iq.ndim == 1 else iq, fs)[1][0]


def front_end_rows(X, fs: float) -> tuple:
    """front_end on every row of X (B, N), rows of one length (phase 8F1): (F, fronts), F the (B, n) discriminator of
    the batch (the search's input) and fronts one FskFront per row (its own arrays when B > 1: a row's result kept in a
    cache does not hold the batch). Each row as front_end on that row alone: every step works row by row (resampling,
    filters, the burst finder's percentiles, the centroid, the burst medians); three transfers for the batch (the burst
    table, the centroid's segment lengths, the offsets and burst medians)."""
    xp = xp_of(X)
    B = int(X.shape[0])
    y, fs2 = resample_to(X, fs, FS, method="poly")
    y = lowpass(y, fs2, 1.1e6)
    st, en, cnt = find_segments_hysteresis(y, fs2, 4e-6, 40e-6, high_db=BURST_HIGH_DB, low_db=BURST_LOW_DB, gap_s=2e-6)
    n = int(y.shape[-1])
    cnt = xp.asarray(cnt).reshape(B)
    on = segments_mask(st, en, cnt, n)
    y, off = center(y, fs2, on=on)
    y = lowpass(y, fs2, 0.75e6)
    bt = BurstTable.of(st, en, cnt, n)
    f = inst_freq(y, fs2, same_length=True)
    off = xp.asarray(off, dtype=xp.float64).reshape(B)
    if len(bt.s):
        row, s_x, e_x = xp.asarray(bt.row), xp.asarray(bt.s), xp.asarray(bt.e)
        med = segment_median(f, row, s_x, e_x)
        lab = run_labels(row, s_x, e_x, (B, n), xp).reshape(B, n)
        has = xp.asarray(np.array([len(s) > 0 for s in bt.start]))[:, None]
        f = xp.where(lab >= 0, f - med[xp.maximum(lab, 0)], xp.where(has, 0, f)).astype(xp.float32)
        om = to_host(xp.concatenate([off, med.astype(xp.float64)]))
    else:
        om = to_host(off)
    return f, _fronts(y, fs2, f, bt, om, B, n)


def _fronts(y, fs2: float, f, bt: BurstTable, om: np.ndarray, B: int, n: int, copy: bool | None = None) -> list:
    """One FskFront per row from a batched front end: bursts from the table, f_off = om[b], the burst DCs from
    om[B:] in the table's row-major order."""
    copy = B > 1 if copy is None else copy
    out, j = [], B
    for b in range(B):
        k = len(bt.start[b])
        start, end = bt.start[b], bt.end[b]
        whole = k == 1 and start[0] == 0 and end[0] == n
        out.append(FskFront(y[b].copy() if copy else y[b], fs2, f[b].copy() if copy else f[b], start, end, float(om[b]),
                            om[j: j + k].astype(np.float64), whole))
        j += k
    return out


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Preamble + access-address hits inside the bursts, one per packet, with the deviation of their AA bits.
    Returns (hits, windows searched). One row of search_rows."""
    return search_rows(fe.f[None, :], [fe])[0]


def search_rows(F, fronts: list) -> list[tuple[list[dict], int]]:
    """search on every row of F (B, n) (the discriminators of `fronts`, one length): [(hits, windows searched)] per
    row, each as search on that row alone. Both preambles are searched as a bank on every row and every bit phase in
    one integer-exact correlation; the hit table crosses once; one hit per packet is kept by the single-row rule
    (find_sync's groups 80 symbols from their first hit, the fewest errors and then the middle phase; a hit 80 symbols
    from every hit kept before it, the air preamble's first) with chain_heads, vectorised; the AA deviation of every
    kept hit in one gather and one transfer."""
    xp = xp_of(F)
    B = int(F.shape[0])
    soft = phases_soft(F, SPS)                                         # (B, 8, n_sym)
    n_sym = int(soft.shape[-1])
    nwin = [n_windows(fe.start, fe.end, SPS, SPS, len(SYNC_BITS)) for fe in fronts]
    out: list = [([], w) for w in nwin]
    hit, nerr = hard_pattern_search(soft > 0, xp.asarray(np.stack(SYNC_BANK)), max_err=SYNC_MAX_ERR)   # (B, 8, 2, M)
    tab = hit_table(hit, nerr)
    if tab is None:
        return out
    (b, ph, p, sym), err = tab
    sample = sym * SPS + ph
    bt = BurstTable(*_burst_lists(fronts), n=int(F.shape[-1]))
    keep = bt.inside(b, sample, len(SYNC_BITS) * SPS)
    b, ph, p, sym, err, sample = b[keep], ph[keep], p[keep], sym[keep], err[keep], sample[keep]
    if len(b) == 0:
        return out
    # find_sync per (row, pattern): groups of hits within 80 symbols of the group's first, the fewest errors, the middle
    o = np.lexsort((sample, p, b))
    b, ph, p, sym, err, sample = b[o], ph[o], p[o], sym[o], err[o], sample[o]
    first = np.ones(len(b), dtype=bool)
    first[1:] = (b[1:] != b[:-1]) | (p[1:] != p[:-1])
    head = chain_heads(sample, first, 80 * SPS, np)
    g = group_ids(head, np)
    gs = np.flatnonzero(head)
    is_min = err == np.minimum.reduceat(err, gs)[g]
    cm = np.cumsum(is_min)
    before = (cm - is_min)[gs]
    nmin = np.add.reduceat(is_min.astype(np.int64), gs)
    pick = is_min & ((cm - 1 - before[g]) == nmin[g] // 2)
    gsize = np.diff(np.append(gs, len(b)))[g]
    b, ph, p, sym, err, sample, gsize = (a[pick] for a in (b, ph, p, sym, err, sample, gsize))
    # across the two patterns: the air preamble's hits 80 symbols from the ones kept before; then the legacy pattern's,
    # 80 symbols from every kept hit of either
    acc = np.zeros(len(b), dtype=bool)
    m0 = p == 0
    if m0.any():
        i0 = np.flatnonzero(m0)
        f0 = np.ones(len(i0), dtype=bool)
        f0[1:] = b[i0][1:] != b[i0][:-1]
        acc[i0] = chain_heads(sample[i0], f0, 80 * SPS, np)
    i1 = np.flatnonzero(~m0)
    if len(i1):
        far = np.ones(len(i1), dtype=bool)
        a0 = np.flatnonzero(acc)
        if len(a0):
            big = int(F.shape[-1]) + 2 * 80 * SPS + 1
            k0 = b[a0] * big + sample[a0]                              # sorted: rows in order, samples in order
            k1 = b[i1] * big + sample[i1]
            j = np.searchsorted(k0, k1)
            lo = np.where(j > 0, k0[np.maximum(j - 1, 0)], -big)
            hi = np.where(j < len(k0), k0[np.minimum(j, len(k0) - 1)], np.iinfo(np.int64).max // 2)
            far = (k1 - lo >= 80 * SPS) & (hi - k1 >= 80 * SPS)
        c = i1[far]
        if len(c):
            fc_ = np.ones(len(c), dtype=bool)
            fc_[1:] = b[c][1:] != b[c][:-1]
            acc[c] = chain_heads(sample[c], fc_, 80 * SPS, np)
    b, ph, sym, err, sample, gsize = (a[acc] for a in (b, ph, sym, err, sample, gsize))
    o = np.lexsort((sample, b))
    b, ph, sym, err, sample, gsize = (a[o] for a in (b, ph, sym, err, sample, gsize))
    # the AA deviation of every kept hit: one gather, one transfer
    bi, pi, si = xp.asarray(b), xp.asarray(ph), xp.asarray(sym)
    idx = xp.minimum(si[:, None] + xp.arange(8, 40)[None, :], n_sym - 1)
    dev = to_host(xp.abs(soft[bi[:, None], pi[:, None], idx]).mean(axis=1))
    for j in range(len(b)):
        out[int(b[j])][0].append({"sample": int(sample[j]), "phase": int(ph[j]), "sym": int(sym[j]), "n_err": int(err[j]),
                                  "n_phases_hit": int(gsize[j]), "dev_hz": float(dev[j])})
    return out


def _burst_lists(fronts: list) -> tuple:
    start = [np.asarray(fe.start, dtype=np.int64) for fe in fronts]
    end = [np.asarray(fe.end, dtype=np.int64) for fe in fronts]
    row = np.concatenate([np.full(len(s), b, dtype=np.int64) for b, s in enumerate(start)]) if start else np.zeros(0, np.int64)
    return start, end, row, (np.concatenate(start) if start else row), (np.concatenate(end) if end else row)


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "packet", log10_p: float | None = None,
               bits: float = 0.0) -> list:
    """One Event per hit: the burst it was found in (times relative to the cut), on the burst's own carrier (the cut's
    centre + the common offset removed + the burst's residual DC), CHANNEL_HZ wide."""
    out = []
    for h in hits:
        i = burst_index(fe.start, fe.end, h["sample"])
        f = fc + fe.f_off + (float(fe.dc[i]) if 0 <= i < len(fe.dc) else 0.0)
        out.append(burst_event(fe.start, fe.end, fe.fs, i, h["sample"], f, CHANNEL_HZ, kind, min_s=MAX_PACKET_S,
                               log10_p=log10_p, bits=bits))
    return out


def signature(iq, fs: float, fc: float, bound_fn, search_fn=None, front_end_fn=None):
    """The bluetooth_le signature test on one band: (log10 Pfa or None, score, evidence, measurements, handoff, events,
    search). A hit counts when its AA deviation lies in DEV_RANGE_HZ; each is one event with the term HIT_LOG10_P, and
    the bound is bound_fn(events, {"n": windows searched}) (the verifier's bound_events: (2 N p)^k / k!, which is
    log10_pattern_pfa(40, 2, N, k, 2 patterns)). `search_fn` / `front_end_fn` default to this module's (a stage file
    passes its own names so tests can count them)."""
    fe = (front_end_fn or front_end)(iq, fs)
    hits, n_win = (search_fn or search)(fe)
    return signature_of(fe, hits, n_win, fc, bound_fn)


# the signature of a cut, shared by bluetooth_le and ble_beacons_trackers (the same cut: bandwidth, oversampling and
# channels agree, tests/test_wf_ble_beacons_trackers.py): whichever runs first on a cut computes it, the other reads it
SIGNATURES = RecentResults(size=4)
CUT_BANDWIDTH_HZ, CUT_OVERSAMPLE = 2e6, 2.0


def signatures(X, fs: float, rows: list, bound_fn) -> list[tuple]:
    """signature() of every row of a stage call (core.types.StageRow; X an (R, N) array or a sequence of rows): rows
    whose cut was searched before (SIGNATURES, per cut: recent.cut_key) are served from it, the others go through
    front_end_rows / search_rows in one batch per valid length (rows with one cut once). Each tuple is the row's own
    copy (events, dicts and stats copied: the beacon verifier marks its events)."""
    out: list = [None] * len(rows)
    todo: dict = {}                                      # cut key (or a row's own) -> [row indices]
    keys = []
    for i, row in enumerate(rows):
        ck = cut_key(row, CUT_BANDWIDTH_HZ, CUT_OVERSAMPLE)
        keys.append(ck)
        if ck is not None:
            hit = SIGNATURES.get(*ck)
            if hit is not None:
                out[i] = _copy_sig(hit)
                continue
            todo.setdefault((id(ck[0]),) + ck[1], []).append(i)
        else:
            todo[("row", i)] = [i]
    if todo:
        lead = [ids[0] for ids in todo.values()]
        lens = by_length([rows[i] for i in lead], [X[i] for i in lead])
        for n, js in lens.items():
            ids = [lead[j] for j in js]
            Xg = stack_rows(X, ids, n)
            F, fronts = front_end_rows(Xg, fs)
            for i, fe, (hits, n_win) in zip(ids, fronts, search_rows(F, fronts)):
                sig = signature_of(fe, hits, n_win, rows[i].fc, bound_fn)
                if keys[i] is not None:
                    SIGNATURES.put(keys[i][0], keys[i][1], sig)
                out[i] = _copy_sig(sig)
        for ids in todo.values():
            for i in ids[1:]:
                out[i] = _copy_sig(out[ids[0]])
    return out


def _copy_sig(sig: tuple) -> tuple:
    pfa, score, ev, meas, handoff, events, size = sig
    return (pfa, score, ev, dict(meas), dict(handoff), [dataclasses.replace(e, stats=dict(e.stats)) for e in events], dict(size))


def signature_of(fe: FskFront, hits: list[dict], n_win: int, fc: float, bound_fn):
    """The signature test from a front end and its search (signature's tuple)."""
    good = [h for h in hits if DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= DEV_RANGE_HZ[1]]
    k = len(good)
    events = hit_events(fe, good, fc, log10_p=HIT_LOG10_P)
    search_size = {"n": max(n_win, 1)}
    pfa = bound_fn(events, search_size) if k else 0.0
    dev = float(np.median([h["dev_hz"] for h in good])) if good else None
    meas = {"carrier_offset_hz": round(fe.f_off), "packets": k, "sync_hits": len(hits), "windows": n_win,
            "bursts": int(len(fe.start)), "deviation_hz": (round(dev) if dev else None), "bit_rate_hz": BIT_RATE,
            "sync_errors": [h["n_err"] for h in good[:12]]}
    ev = (f"{k} packets with preamble + AA 8E89BED6 (<= {SYNC_MAX_ERR} errors) in {n_win} windows, deviation "
          f"{meas['deviation_hz']} Hz, log10 Pfa {pfa:.1f}") if k else f"no access address in {len(fe.start)} bursts"
    return ((pfa if k else None), float(k), ev, meas, {"hits": good, "_front_end": fe, "channel": ADV_CHANNELS.get(fc, 37),
                                                       "windows": max(n_win, 1)},
            events, search_size)


def sources_rows(Y, fs: float, handoffs: list, front_end_rows, search_rows, front_end, search) -> list:
    """(front end, hits, windows) of every row: the verifier's (a usable handoff) or a fresh stage-2 search, the rows
    without one in one front end and search per valid length (one row alone: the stage file's front_end / search, the
    names a test counts). Both demodulators (bluetooth_le, ble_beacons_trackers) read their rows through it."""
    out: list = [None] * len(Y)
    need: dict = {}
    for i, h in enumerate(handoffs):
        if h is not None and "_front_end" in h:
            out[i] = (h["_front_end"], h.get("hits", []), int(h.get("windows", 1)))
        else:
            need.setdefault(int(Y[i].shape[-1]), []).append(i)
    for n, ids in need.items():
        if len(ids) == 1:
            fe = front_end(Y[ids[0]], fs)
            hits, n_win = search(fe)
            out[ids[0]] = (fe, hits, n_win)
            continue
        F, fronts = front_end_rows(stack_rows(Y, ids, n), fs)
        for i, fe, (hits, n_win) in zip(ids, fronts, search_rows(F, fronts)):
            out[i] = (fe, hits, n_win)
    return out


# ------------------------------------------------------------------------------------------ whitening, CRC, PDUs
def whitening_seq(channel: int, n: int) -> np.ndarray:
    """Core spec Vol 6 Part B 3.2: x^7 + x^4 + 1, position 0 = 1, positions 1..6 = channel index MSB..LSB,
    output taken from position 6."""
    return _whitening(int(channel))[:n].copy() if n <= MAX_BODY_BITS else _whitening_n(int(channel), n)


@lru_cache(maxsize=64)
def _whitening(channel: int) -> np.ndarray:
    return _whitening_n(channel, MAX_BODY_BITS)


def _whitening_n(channel: int, n: int) -> np.ndarray:
    p = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = np.zeros(n, dtype=np.uint8)
    for k in range(n):
        o = p[6]
        out[k] = o
        p = [o, p[0], p[1], p[2], p[3] ^ o, p[4], p[5]]
    return out


def crc24(bits: np.ndarray, init: int = CRC_INIT) -> np.ndarray:
    """Core spec Vol 6 Part B 3.1.1 LFSR; returns the 24 transmitted CRC bits (position 23 first)."""
    state = init
    for b in bits:
        fb = ((state >> 23) & 1) ^ int(b)
        state = ((state << 1) & 0xFFFFFF)
        if fb:
            state ^= CRC_POLY
    return int_to_bits(state, 24)


def crc_ok(pdu_bits: np.ndarray, crc_rx: np.ndarray) -> bool:
    """The same CRC as crc24, as one GF(2) product (nacw.core.fec.gf2)."""
    v = int(crc_value(pdu_bits[None, :].astype(np.uint8), CRC_POLY, 24, init=CRC_INIT)[0])
    return v == int("".join(str(int(b)) for b in crc_rx), 2)


def gather(soft, hits: list[dict], offsets: tuple[int, ...]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Hard bits after the access address for every hit and phase offset: (rows, MAX_BODY_BITS) uint8 on the host,
    one transfer. Rows are (hit index, phase offset); bits past the record are 2 ("missing")."""
    bits, rows = _gather_dev(soft, hits, offsets)
    return (to_host(bits) if bits is not None else np.zeros((0, MAX_BODY_BITS), dtype=np.uint8)), rows


def _alignments(P: int, hits: list[dict], offsets: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, list]:
    """(phase, first symbol after the AA) of every (hit, offset) alignment, hit-major (host, vectorised)."""
    ph0 = np.array([h["phase"] for h in hits], dtype=np.int64)
    sy0 = np.array([h["sym"] for h in hits], dtype=np.int64) + len(SYNC_BITS)
    o = np.asarray(offsets, dtype=np.int64)
    p = (ph0[:, None] + o[None, :]).reshape(-1)
    s = np.repeat(sy0, len(o))
    s = s - (p < 0) + (p >= P)
    p = np.where(p < 0, p + P, np.where(p >= P, p - P, p))
    rows = [(i, int(x)) for i in range(len(hits)) for x in offsets]
    return p, s, rows


def _gather_dev(soft, hits: list[dict], offsets: tuple[int, ...]):
    """gather on the backend (no transfer): (rows, MAX_BODY_BITS) uint8, 2 past the record; None without hits."""
    if not hits:
        return None, []
    xp = xp_of(soft)
    P, n_sym = soft.shape
    p, s, rows = _alignments(P, hits, offsets)
    pi, si = xp.asarray(p), xp.asarray(s)
    idx = si[:, None] + xp.arange(MAX_BODY_BITS)[None, :]
    vals = soft[pi[:, None], xp.minimum(idx, n_sym - 1)]
    return xp.where(idx < n_sym, (vals > 0).astype(xp.uint8), xp.uint8(2)), rows


def _white_table(xp):
    """(40, MAX_BODY_BITS) uint8: the whitening sequence of every channel index (on the device once)."""
    if xp is np:
        return _white_host()
    from ..dsp._util import device_const
    return device_const(("ble_adv_white", MAX_BODY_BITS), _white_host)


@lru_cache(maxsize=1)
def _white_host() -> np.ndarray:
    t = np.stack([_whitening(c) for c in range(40)])
    t.setflags(write=False)
    return t


def pdu_rows(items: list, offsets: tuple[int, ...] | None = None, check_crc: bool = True) -> list:
    """The PDU reader over the rows of a stage call (phase 8F1): items [(front end, hits, channel index)], one per row.
    Per row: [(hit index, PDU bytes)] for the first alignment of each hit (offsets in order) that is complete (bit 15
    and the PDU's last bit inside the record: check_crc False, the format markers' rule) or whose CRC-24 passes after
    de-whitening (check_crc True, adv_pdus' rule), and the alignments tried (a hit stops at its first passing one).
    Every row's alignments are gathered on the backend, the CRCs of all of them computed in one ragged product
    (nacw.core.fec.gf2.crc_ok_ragged), and one transfer brings back, per hit, which alignment passed and its PDU bytes."""
    offsets = PDU_OFFSETS if offsets is None else tuple(offsets)
    out: list = [([], 0) for _ in items]
    parts, owner = [], []
    for r, (fe, hits, ch) in enumerate(items):
        if not hits:
            continue
        soft = phases_soft(fe.f, SPS)
        bits, _ = _gather_dev(soft, hits, offsets)
        xp = xp_of(bits)
        w = _white_table(xp)[int(ch)]
        parts.append((bits, w, len(hits)))
        owner.append(r)
    if not parts:
        return out
    xp = xp_of(parts[0][0])
    m = len(offsets)
    bits = xp.concatenate([p[0] for p in parts])                                  # (A, L) alignments, hit-major
    dw = xp.concatenate([(p[0] ^ p[1][None, :]) for p in parts])
    A = int(bits.shape[0])
    L = MAX_BODY_BITS
    sh = xp.arange(8, dtype=xp.int64)
    ln = ((dw[:, 8:16].astype(xp.int64) & 1) << sh[None, :]).sum(axis=1)
    n_pdu = 16 + 8 * ln
    complete = bits[:, 15] != 2
    last = xp.take_along_axis(bits, xp.minimum(n_pdu + (23 if check_crc else -1), L - 1)[:, None], axis=1)[:, 0]
    ok = complete & (last != 2) & (n_pdu + (24 if check_crc else 0) <= L)
    if check_crc:
        ok = ok & crc_ok_ragged((dw & 1).astype(xp.uint8), n_pdu, CRC_POLY, 24, init=CRC_INIT)
    H = A // m
    okm = ok.reshape(H, m)
    anyok = okm.any(axis=1)
    k = xp.argmax(okm, axis=1)                                                    # first passing alignment
    sel = xp.arange(H, dtype=xp.int64) * m + k
    nb = (n_pdu[sel] // 8).astype(xp.int64)
    packed = pack_bits((dw[sel] & 1).astype(xp.uint8), order="lsb")              # (H, L / 8)
    meta = xp.stack([xp.where(anyok, k + 1, 0).astype(xp.int64), nb], axis=1)
    host = to_host(xp.concatenate([meta.astype(xp.uint16).view(xp.uint8).reshape(H, 4), packed], axis=1))
    kk = host[:, :4].copy().view(np.uint16)
    j = 0
    for r, (_, _, nh) in zip(owner, parts):
        pdus, tried = [], 0
        for i in range(nh):
            ki, nbi = int(kk[j + i, 0]), int(kk[j + i, 1])
            if ki:
                pdus.append((i, bytes(host[j + i, 4: 4 + nbi])))
                tried += ki
            else:
                tried += m
        out[r] = (pdus, tried)
        j += nh
    return out


PDU_OFFSETS = (0, -1, 1)                # bit phases a hit's PDU is checked at (the joint form's m = 3 per located packet)


def pdu_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "PDU") -> list:
    """Joint-form events (phase 6B round 2, stage3_demod.base.joint_from) of the PDUs whose CRC-24 passed at these hits:
    the check (24 bits, at one of len(PDU_OFFSETS) bit phases) on the packet the verifier located, with the hit's sync
    term HIT_LOG10_P (preamble + access address, <= 2 errors, 2 patterns, per window of the search). A hit with `octets`, the length of
    its PDU, is placed by it (Event.emission): the energy burst around it may hold the next packet of a dense channel as well."""
    out = hit_events(fe, hits, fc, kind=kind, log10_p=HIT_LOG10_P, bits=24.0)
    for e, h in zip(out, hits):
        e.stats["check_tries"] = len(PDU_OFFSETS)
        if "octets" in h:
            t0 = h["sample"] / fe.fs
            e.emission = (t0, t0 + (len(SYNC_BITS) + 8 * h["octets"] + 24) * SPS / FS, e.f_lo, e.f_hi)
    return out


def adv_pdus(fe: FskFront, hits: list[dict], channel: int, offsets: tuple[int, ...] = PDU_OFFSETS) -> tuple[list[tuple[int, bytes]], int]:
    """The PDUs (header + payload bytes) whose CRC-24 passes, one per hit at most, sliced at the hit's bit phase and its
    two neighbours and de-whitened with the channel's sequence; and the number of (hit, phase) alignments tried
    (a hit stops being tried once one of its alignments passes). One row of pdu_rows."""
    return pdu_rows([(fe, hits, channel)], offsets, check_crc=True)[0]
