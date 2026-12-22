"""LE 1M legacy advertising on the primary channels 37 / 38 / 39: the receive chain shared by `bluetooth_le` and the
formats that ride on its packets (`ble_beacons_trackers`), so that either waveform's files plus nacw/core are enough
to lift it out.

    fe = front_end(iq, fs)                         # 8 MSps, filters, bursts (hysteresis), discriminator, per-burst DC
    hits, n_win = search(fe)                       # preamble + access address 0x8E89BED6, <= 2 errors, 2 preamble forms
    r = signature(iq, fs, fc, bound_fn)            # the bluetooth_le signature test: bound, measurements, handoff, events
    pdus, n_tried = adv_pdus(fe, hits, channel)    # [(hit index, PDU bytes = header + payload)] whose CRC-24 passes
    ev = hit_events(fe, hits, fc, ...)             # one core.types.Event per packet: its burst, its carrier (phase 5F)

The constants, the front end, the search and the PDU reader were bluetooth_le's stage files' (phase 2A); they moved
here unchanged and those files import them. The bound is passed in (the verifier's bound_events: the Poisson form
of the stage-2 base over the packets' HIT_LOG10_P terms, so a track's own packets are bounded by the same code).
Sources: Bluetooth Core Specification 5.4 Vol 6 Part B 2.1 (preamble, access address), 1.2 (advertising AA), 3.1.1
(CRC-24), 3.2 (whitening).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import math

from ..backend import to_host, xp_of
from ..bits import bits_lsb_to_bytes, bytes_to_bits_lsb, int_to_bits
from ..events import burst_event, burst_index
from ..dsp.fm import inst_freq
from ..dsp.fsk import FskFront, find_sync, lowpass, n_windows, phases_soft
from ..dsp.hysteresis import find_segments_hysteresis
from ..dsp.resample import resample_to
from ..dsp.segments import run_labels, segment_median
from ..dsp.sync import center, segments_mask
from ..fec.gf2 import crc_value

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
    than the sync word, so verification fell from 20 / 20 at 6 dB to 3 / 20 at 8 dB (tests/test_wf_bluetooth_le.py)."""
    xp = xp_of(iq)
    y, fs2 = resample_to(iq, fs, FS, method="poly")
    y = lowpass(y, fs2, 1.1e6)
    st, en, cnt = find_segments_hysteresis(y, fs2, 4e-6, 40e-6, high_db=BURST_HIGH_DB, low_db=BURST_LOW_DB, gap_s=2e-6)
    n = int(y.shape[-1])
    on = segments_mask(st[None, :], en[None, :], xp.asarray(cnt).reshape(1), n)[0]
    y, off = center(y, fs2, on=on)
    y = lowpass(y, fs2, 0.75e6)
    k = int(to_host(cnt))
    start = to_host(st)[:k].astype(np.int64)
    end = to_host(en)[:k].astype(np.int64)
    whole = k == 1 and start[0] == 0 and end[0] == n
    f = inst_freq(y, fs2, same_length=True)
    dcv = np.zeros(k)
    if k:
        row = xp.zeros(k, dtype=xp.int64)
        s_x, e_x = xp.asarray(start), xp.asarray(end)
        med = segment_median(f[None, :], row, s_x, e_x)
        lab = run_labels(row, s_x, e_x, (1, n), xp)
        f = xp.where(lab >= 0, f - med[xp.maximum(lab, 0)], 0).astype(xp.float32)
        dcv = to_host(med).astype(np.float64)
    return FskFront(y, fs2, f, start, end, float(to_host(off)), dcv, whole)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Preamble + access-address hits inside the bursts, one per packet, with the deviation of their AA bits.
    Returns (hits, windows searched)."""
    soft = phases_soft(fe.f, SPS)
    hits = []
    for pat in SYNC_BANK:                         # the air preamble and the legacy test encoder's (counted: 2 patterns)
        for h in find_sync(soft > 0, pat, SYNC_MAX_ERR, SPS, fe.start, fe.end, min_sep_sym=80):
            if all(abs(h["sample"] - o["sample"]) >= 80 * SPS for o in hits):
                hits.append(h)
    hits.sort(key=lambda h: h["sample"])
    if hits:
        xp = xp_of(soft)
        ph = xp.asarray(np.array([h["phase"] for h in hits]))
        sy = xp.asarray(np.array([h["sym"] for h in hits]))
        idx = sy[:, None] + xp.arange(8, 40)[None, :]
        vals = to_host(xp.abs(soft[ph[:, None], xp.minimum(idx, soft.shape[1] - 1)]).mean(axis=1))
        for h, v in zip(hits, vals):
            h["dev_hz"] = float(v)
    return hits, n_windows(fe.start, fe.end, SPS, SPS, len(SYNC_BITS))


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
    xp = xp_of(soft)
    P, n_sym = soft.shape
    rows, ph, sy = [], [], []
    for i, h in enumerate(hits):
        for o in offsets:
            p, s = h["phase"] + o, h["sym"] + len(SYNC_BITS)
            if p < 0:
                p, s = p + P, s - 1
            elif p >= P:
                p, s = p - P, s + 1
            rows.append((i, o))
            ph.append(p)
            sy.append(s)
    if not rows:
        return np.zeros((0, MAX_BODY_BITS), dtype=np.uint8), rows
    pi = xp.asarray(np.array(ph))
    si = xp.asarray(np.array(sy))
    idx = si[:, None] + xp.arange(MAX_BODY_BITS)[None, :]
    valid = idx < n_sym
    vals = soft[pi[:, None], xp.minimum(idx, n_sym - 1)]
    bits = to_host(((vals > 0) & valid).astype(xp.uint8))
    lens = to_host(xp.maximum(n_sym - si, 0))
    for r in range(len(rows)):
        bits[r, int(lens[r]):] = 2                     # past the record: marks "missing"
    return bits, rows


PDU_OFFSETS = (0, -1, 1)                # bit phases a hit's PDU is checked at (the joint form's m = 3 per located packet)


def pdu_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "PDU") -> list:
    """Joint-form events (phase 6B round 2, stage3_demod.base.joint_from) of the PDUs whose CRC-24 passed at these hits:
    the check (24 bits, at one of len(PDU_OFFSETS) bit phases) on the packet the verifier located, with the hit's sync
    term HIT_LOG10_P (preamble + access address, <= 2 errors, 2 patterns, per window of the search)."""
    out = hit_events(fe, hits, fc, kind=kind, log10_p=HIT_LOG10_P, bits=24.0)
    for e in out:
        e.stats["check_tries"] = len(PDU_OFFSETS)
    return out


def adv_pdus(fe: FskFront, hits: list[dict], channel: int, offsets: tuple[int, ...] = PDU_OFFSETS) -> tuple[list[tuple[int, bytes]], int]:
    """The PDUs (header + payload bytes) whose CRC-24 passes, one per hit at most, sliced at the hit's bit phase and its
    two neighbours and de-whitened with the channel's sequence; and the number of (hit, phase) alignments tried
    (a hit stops being tried once one of its alignments passes)."""
    soft = phases_soft(fe.f, SPS)
    bits, rows = gather(soft, hits, offsets)
    w = whitening_seq(channel, MAX_BODY_BITS)
    out, tried, done = [], 0, set()
    for r, (i, _) in enumerate(rows):
        if i in done:
            continue
        tried += 1
        body = bits[r]
        if body[15] == 2:
            continue
        dw = (body ^ w).astype(np.uint8)
        hdr = bits_lsb_to_bytes(dw[:16])
        n_pdu = 16 + 8 * hdr[1]
        if n_pdu + 24 > MAX_BODY_BITS or body[n_pdu + 23] == 2:
            continue
        if not crc_ok(dw[:n_pdu], dw[n_pdu: n_pdu + 24]):
            continue
        done.add(i)
        out.append((i, bytes(bits_lsb_to_bytes(dw[:n_pdu]))))
    return out, tried
