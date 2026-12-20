"""Bluetooth LE packets beyond legacy 1M advertising: LE 1M and LE 2M packets with any access address (data channels,
connections, periodic and secondary advertising), found blind by the preamble and checked by the access address and the
CRC initialisation value they repeat.

A connection's packets (central and peripheral, every connection event) share one 32-bit access address (AA) and one
24-bit CRCInit. Neither is known to a passive receiver, but both can be read from any packet: the AA follows the
preamble, and the CRC-24 register is invertible, so running it backwards from the received CRC over the received PDU
gives the CRCInit that packet was sent with (Sniffle / Ubertooth recover it the same way). Two packets that carry the
same AA and imply the same CRCInit agree on 56 bits that a random burst matches with probability 2^-56.

    fe = le_front_end(iq, fs, rate)                 # rate 1e6 (LE 1M) or 2e6 (LE 2M): 4 samples per symbol
    pk = le_packets(fe, rate, channel)              # preamble (8 or 16 alternating bits, <= 1 error) + AA + PDU + CRC
    groups = group_by_aa(pk)                        # {AA: [packets]} with the CRCInit each implies

Data-channel PDU header (Core 6.0 Vol 6 Part B 2.4): LLID 2, NESN, SN, MD, CP, RFU, Length 8 (+ CTEInfo when CP);
whitening seeded with the channel index (as on advertising channels); CRC-24 polynomial 0x00065B.
Channel index from the RF channel: 2402 -> 37, 2404..2424 -> 0..10, 2426 -> 38, 2428..2478 -> 11..36, 2480 -> 39.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from . import adv_phy
from ..dsp.bursts import find_segments
from ..dsp.fm import inst_freq
from ..dsp.fsk import FskFront, in_bursts, lowpass, n_windows, phases_soft
from ..dsp.resample import resample_to
from ..dsp.segments import run_labels, segment_median
from ..fec.window_code import integer_xp, sliding_words

CRC_POLY = 0x00065B
ADV_AA = 0x8E89BED6
ADV_CRC_INIT = 0x555555
SPS = 4
MAX_PDU = 2 + 1 + 255                  # header, CTEInfo, payload


def channel_index(f_hz: float) -> int | None:
    """LE channel index of an RF channel centre (Hz), None off the 2 MHz raster."""
    k = int(round((f_hz - 2402e6) / 2e6))
    if not 0 <= k <= 39 or abs(f_hz - (2402e6 + 2e6 * k)) > 1e3:
        return None
    if k == 0:
        return 37
    if k == 12:
        return 38
    if k == 39:
        return 39
    return k - 1 if k < 12 else k - 2


@lru_cache(maxsize=40)
def whitening(channel: int, n: int = 8 * (MAX_PDU + 3)) -> np.ndarray:
    """x^7 + x^4 + 1, position 0 = 1, positions 1..6 = channel index MSB..LSB, output from position 6 (the advertising
    receiver's sequence, nacw/core/ble/adv_phy.py; read-only)."""
    out = adv_phy._whitening_n(int(channel), int(n))
    out.setflags(write=False)
    return out


def crc_init_from_bitwise(pdu_bits: np.ndarray, crc_bits: np.ndarray) -> int:
    """The CRCInit a packet was sent with: the CRC-24 register run backwards from the received CRC (register position 23
    first on air) over the PDU bits in reverse, one bit per step (the reference of crc_init_from)."""
    r = 0
    for b in crc_bits:
        r = (r << 1) | int(b)
    for b in pdu_bits[::-1]:
        fb = r & 1                                       # the polynomial's x^0 term: bit 0 after a step is the feedback
        r ^= CRC_POLY if fb else 0
        r = (r >> 1) | (((fb ^ int(b)) & 1) << 23)
    return r


@lru_cache(maxsize=1)
def _back_table() -> tuple:
    """The backward step is r' = (r >> 1) ^ (r & 1) Q ^ (b << 23), Q = (CRC_POLY >> 1) | 1 << 23 (CRC_POLY has its x^0 bit,
    so the XOR clears bit 0 before the shift). Eight steps: r8 = (r >> 8) ^ T[r & 0xFF] ^ (input byte << 16), T[v] the
    eight zero-input steps from v (bits 8-23 of r and the input bits never reach bit 0 within eight steps, so they
    never feed back). Integer arithmetic: the same register as the bitwise loop."""
    q = (CRC_POLY >> 1) | (1 << 23)
    t = []
    for v in range(256):
        r = v
        for _ in range(8):
            r = (r >> 1) ^ (q if r & 1 else 0)
        t.append(r)
    return tuple(t), q


def crc_init_from(pdu_bits: np.ndarray, crc_bits: np.ndarray) -> int:
    """crc_init_from_bitwise, eight bits per step (_back_table); the same integer."""
    T, q = _back_table()
    r = 0
    for b in crc_bits:
        r = (r << 1) | int(b)
    rev = np.asarray(pdu_bits, dtype=np.uint8)[::-1]
    n8 = len(rev) // 8
    if n8:
        # input bit j of a group (processed j-th) ends at register position 16 + j
        by = np.packbits(rev[: 8 * n8].reshape(n8, 8), axis=1, bitorder="little").reshape(-1).tolist()
        for v in by:
            r = (r >> 8) ^ T[r & 0xFF] ^ (v << 16)
    for b in rev[8 * n8:]:
        r = (r >> 1) ^ (q if r & 1 else 0) ^ (int(b) << 23)
    return r


def crc24(bits: np.ndarray, init: int) -> int:
    r = int(init)
    for b in bits:
        fb = ((r >> 23) & 1) ^ int(b)
        r = (r << 1) & 0xFFFFFF
        if fb:
            r ^= CRC_POLY
    return r


def le_front_end(iq, fs: float, rate: float) -> FskFront:
    """4 samples per symbol, channel filter 0.75 x rate + 0.35 MHz, bursts (>= 40 symbols' worth of the shortest packet),
    discriminator, each burst's median removed; bursts > 0.3 x rate off the channel dropped (a neighbour)."""
    xp = xp_of(iq)
    fs_out = SPS * rate
    y, fs2 = resample_to(iq, fs, fs_out, method="poly")
    y = lowpass(y, fs2, 0.75 * rate + 0.35e6)
    st, en, cnt = find_segments(y, fs2, 4e-6, 44 / rate, margin_db=8.0, gap_s=2e-6)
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
    keep_x = xp.abs(med) <= 0.3 * rate
    lab = run_labels(row, s_x, e_x, (1, n), xp)
    labc = xp.maximum(lab, 0)
    f = xp.where((lab >= 0) & keep_x[labc], f - med[labc], 0).astype(xp.float32)
    keep = to_host(keep_x).astype(bool)
    return FskFront(y, fs2, f, start[keep], end[keep], 0.0, to_host(med).astype(np.float64)[keep], False)


@dataclass
class LePacket:
    sample: int
    phase: int
    sym: int
    aa: int
    pre_err: int
    llid: int = -1
    length: int = -1
    crc_init: int | None = None          # None: the PDU runs past the burst
    pdu_type: int = -1                   # advertising-channel PDU type when the AA is the advertising one
    dev_hz: float = 0.0
    extra: dict = field(default_factory=dict)


def le_packets(fe: FskFront, rate: float, channel: int, max_pre_err: int = 1) -> tuple[list[LePacket], int]:
    """Every preamble (alternating, 8 bits at 1M / 16 at 2M, last bit unlike the AA's first, <= max_pre_err errors) inside
    a burst, with the AA after it; the matches of one packet (neighbouring phases, the preamble's own shifts) are merged
    per AA. The de-whitened PDU header and the CRCInit are read for the AAs seen on >= 2 packets and for the advertising
    AA (a shifted alignment reads a shifted, unrepeated AA). Returns (packets, windows searched: positions x phases)."""
    n_pre = 8 if rate < 1.5e6 else 16
    soft = phases_soft(fe.f, SPS)                                         # (4, n_sym)
    xp = xp_of(soft)
    n_win = n_windows(fe.start, fe.end, SPS, SPS, n_pre + 32)
    if soft.shape[1] < n_pre + 64 or len(fe.start) == 0:
        return [], n_win
    bits = (soft > 0).astype(xp.uint8)
    ix = integer_xp(xp, int(bits.size))                                  # the integer search on the GPU when there is one
    w = sliding_words(ix.asarray(bits), width=16)
    m = ix.uint64((1 << n_pre) - 1)
    alt = ix.uint64(0x5555) & m
    pre = w & m
    ok = (_popcount16(pre ^ alt) <= max_pre_err) | (_popcount16(pre ^ (alt ^ m)) <= max_pre_err)
    ph, sy = ix.nonzero(ok)
    ph, sy = to_host(ph).astype(np.int64), to_host(sy).astype(np.int64)
    sample = sy * SPS + ph
    keep = in_bursts(sample, (n_pre + 32 + 16) * SPS, fe.start, fe.end)
    ph, sy, sample = ph[keep], sy[keep], sample[keep]
    if len(sample) == 0:
        return [], n_win
    n_sym = soft.shape[1]
    # pass 1: preamble + AA bits of every match, one gather
    idx = xp.asarray(sy)[:, None] + xp.arange(n_pre + 32)[None, :]
    v1 = to_host(soft[xp.asarray(ph)[:, None], xp.minimum(idx, n_sym - 1)])
    b1 = (v1 > 0).astype(np.uint8)
    weights = (1 << np.arange(32, dtype=np.uint64)).astype(np.uint64)
    aa = (b1[:, n_pre:].astype(np.uint64) * weights).sum(axis=1).astype(np.uint64)
    a0 = b1[:, n_pre].astype(np.int64)
    want = (np.arange(n_pre)[None, :] + a0[:, None] + n_pre) % 2
    pre_err = (b1[:, :n_pre] != want).sum(axis=1)
    good = pre_err <= max_pre_err
    ph, sy, sample, aa, pre_err, dev = ph[good], sy[good], sample[good], aa[good], pre_err[good], np.abs(v1[good]).mean(axis=1)
    # merge the matches of one packet: same AA within one packet length
    order = np.lexsort((pre_err, sample, aa))
    pk: list[LePacket] = []
    for j in order:
        if pk and pk[-1].aa == int(aa[j]) and sample[j] - pk[-1].sample < (n_pre + 32) * SPS:
            continue
        pk.append(LePacket(int(sample[j]), int(ph[j]), int(sy[j]), int(aa[j]), int(pre_err[j]), dev_hz=float(dev[j])))
    count: dict[int, int] = {}
    for p in pk:
        count[p.aa] = count.get(p.aa, 0) + 1
    sel = [p for p in pk if count[p.aa] >= 2 or p.aa == ADV_AA]
    if sel:
        L = n_pre + 32 + 8 * (MAX_PDU + 3)
        idx = xp.asarray(np.array([p.sym for p in sel]))[:, None] + xp.arange(L)[None, :]
        valid = idx < n_sym
        vals = to_host(xp.where(valid, soft[xp.asarray(np.array([p.phase for p in sel]))[:, None], xp.minimum(idx, n_sym - 1)], 0))
        b = (vals > 0).astype(np.uint8)
        wh = whitening(int(channel))
        for j, p in enumerate(sel):
            burst_end = fe.end[np.searchsorted(fe.start, p.sample, side="right") - 1]
            body = b[j, n_pre + 32:] ^ wh[: L - n_pre - 32]
            hdr = int(sum(int(v) << k for k, v in enumerate(body[:16])))
            p.length = (hdr >> 8) & 0xFF
            if p.aa == ADV_AA:
                p.pdu_type = hdr & 0xF
            else:
                p.llid = hdr & 3
            cte = 8 if (p.aa != ADV_AA and (hdr >> 5) & 1) else 0
            n_pdu = 16 + cte + 8 * p.length
            end = (p.sym + n_pre + 32 + n_pdu + 24) * SPS + p.phase
            if end <= burst_end + 2 * SPS and n_pdu + 24 <= len(body) and valid[j, n_pre + 32 + n_pdu + 23]:
                p.crc_init = crc_init_from(body[:n_pdu], body[n_pdu: n_pdu + 24])
                p.extra["pdu"] = bytes(np.packbits(body[:n_pdu]))
    pk.sort(key=lambda p: p.sample)
    return pk, n_win


def _popcount16(v):
    xp = xp_of(v)
    v = v - ((v >> xp.uint64(1)) & xp.uint64(0x5555))
    v = (v & xp.uint64(0x3333)) + ((v >> xp.uint64(2)) & xp.uint64(0x3333))
    v = (v + (v >> xp.uint64(4))) & xp.uint64(0x0F0F)
    return (v + (v >> xp.uint64(8))) & xp.uint64(0x1F)


def group_by_aa(packets: list[LePacket]) -> dict[int, list[LePacket]]:
    g: dict[int, list[LePacket]] = {}
    for p in packets:
        g.setdefault(p.aa, []).append(p)
    return g


def confirmed_links(packets: list[LePacket]) -> dict[int, dict]:
    """{AA: {"packets", "crc_init", "agree"}} for every AA whose DISTINCT PDUs (header + payload differing) imply one
    CRCInit at least twice. Identical copies (an advertiser repeating its PDU, a burst whose inside happens to look like
    a preamble and repeats with it) agree trivially and count once: the agreement of different PDUs on one CRCInit is the
    check (2^-24 by chance), as is the AA they repeat. The advertising AA counts from one packet with CRCInit 0x555555."""
    out = {}
    for aa, ps in group_by_aa(packets).items():
        seen, inits = set(), []
        for p in ps:
            if p.crc_init is None or p.extra.get("pdu") in seen:
                continue
            seen.add(p.extra.get("pdu"))
            inits.append(p.crc_init)
        if not inits:
            continue
        vals, cnt = np.unique(np.array(inits, dtype=np.int64), return_counts=True)
        j = int(np.argmax(cnt))
        if aa == ADV_AA:
            n = sum(1 for x in inits if x == ADV_CRC_INIT)
            if n:
                out[aa] = {"packets": len(ps), "crc_init": ADV_CRC_INIT, "agree": n}
        elif cnt[j] >= 2:
            out[aa] = {"packets": len(ps), "crc_init": int(vals[j]), "agree": int(cnt[j])}
    return out
