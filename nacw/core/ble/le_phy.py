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
from ..dsp.fsk import FskFront, lowpass, n_windows, phases_soft
from ..dsp.resample import resample_to
from ..dsp.segments import run_labels, segment_median
from ..fec.gf2 import crc_ragged, pack_bits
from ..fec.window_code import integer_xp, sliding_words  # noqa: F401
from .rows import BurstTable, chain_heads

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
    discriminator, each burst's median removed; bursts > 0.3 x rate off the channel dropped (a neighbour). One row of
    le_front_end_rows."""
    return le_front_end_rows(iq[None, :] if iq.ndim == 1 else iq, fs, rate)[1][0]


def le_front_end_rows(X, fs: float, rate: float) -> tuple:
    """le_front_end on every row of X (B, N) of one length (phase 8F1): (F, fronts), F the (B, n) discriminators of the
    batch and one FskFront per row (its own arrays when B > 1), each as le_front_end on the row alone (row-wise
    resampling, filter, burst finder, burst medians); two transfers (the burst table, the medians and their keep flags)."""
    xp = xp_of(X)
    B = int(X.shape[0])
    fs_out = SPS * rate
    y, fs2 = resample_to(X, fs, fs_out, method="poly")
    y = lowpass(y, fs2, 0.75 * rate + 0.35e6)
    st, en, cnt = find_segments(y, fs2, 4e-6, 44 / rate, margin_db=8.0, gap_s=2e-6)
    n = int(y.shape[-1])
    f = inst_freq(y, fs2, same_length=True)
    bt = BurstTable.of(st, en, xp.asarray(cnt).reshape(B), n)
    copy = B > 1
    if len(bt.s) == 0:
        f = xp.zeros((B, n), dtype=xp.float32)
        return f, [FskFront(y[b].copy() if copy else y[b], fs2, f[b], bt.start[b], bt.end[b], 0.0, np.zeros(0), False) for b in range(B)]
    row, s_x, e_x = xp.asarray(bt.row), xp.asarray(bt.s), xp.asarray(bt.e)
    med = segment_median(f, row, s_x, e_x)
    keep_x = xp.abs(med) <= 0.3 * rate
    lab = run_labels(row, s_x, e_x, (B, n), xp).reshape(B, n)
    labc = xp.maximum(lab, 0)
    f = xp.where((lab >= 0) & keep_x[labc], f - med[labc], 0).astype(xp.float32)
    mk = to_host(xp.stack([med.astype(xp.float64), keep_x.astype(xp.float64)]))
    medh, keep = mk[0], mk[1].astype(bool)
    out, j = [], 0
    for b in range(B):
        k = len(bt.start[b])
        kb = keep[j: j + k]
        out.append(FskFront(y[b].copy() if copy else y[b], fs2, f[b].copy() if copy else f[b], bt.start[b][kb], bt.end[b][kb], 0.0,
                            medh[j: j + k][kb], False))
        j += k
    return f, out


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


class Packets(list):
    """The packets of one row whose header was read (an AA seen on >= 2 packets of the row, or the advertising AA), in
    sample order; `n_candidates` counts every packet the search kept (the single-row search returned them all: the
    others matter only by their number)."""
    n_candidates: int = 0


def candidates(pk) -> int:
    """Every packet the search kept (Packets.n_candidates; a plain list's length)."""
    return int(getattr(pk, "n_candidates", len(pk)))


def le_packets(fe: FskFront, rate: float, channel: int, max_pre_err: int = 1) -> tuple[list[LePacket], int]:
    """Every preamble (alternating, 8 bits at 1M / 16 at 2M, last bit unlike the AA's first, <= max_pre_err errors) inside
    a burst, with the AA after it; the matches of one packet (neighbouring phases, the preamble's own shifts) are merged
    per AA. The de-whitened PDU header and the CRCInit are read for the AAs seen on >= 2 packets and for the advertising
    AA (a shifted alignment reads a shifted, unrepeated AA). Returns (packets, windows searched: positions x phases):
    the packets whose header was read (Packets: n_candidates counts all). One row of le_packets_rows."""
    return le_packets_rows(fe.f[None, :], [fe], rate, [channel], max_pre_err)[0]


def le_packets_rows(F, fronts: list, rate: float, channels: list, max_pre_err: int = 1) -> list[tuple[Packets, int]]:
    """le_packets on every row of F (B, n) (the discriminators of `fronts`, one length; phase 8F1), each row as alone,
    on the backend from the preamble search to the CRCInit, with three reads of a count (the matches, those inside a
    burst, those with the AA's own preamble) and one transfer of the per-packet numbers and PDU bytes at the end:
      1. preambles: 16-bit sliding words of every phase row, popcount against the alternation (integer, exact);
      2. inside a burst of its own row (BurstTable); the preamble + AA bits of every match in one gather: AA, errors
         against the AA's own preamble, deviation;
      3. the matches of one packet merged (per row and AA, sorted by sample: a match counts when it lies a whole
         preamble + AA after the last one kept: chain_heads, the single-row loop's rule);
      4. the AAs seen twice in a row (and the advertising AA): the whole packet in one gather, de-whitened with the row's
         channel, header, the PDU's end inside the burst, and the CRCInit by the CRC-24 of the PDU (one ragged GF(2)
         product, nacw.core.fec.gf2.crc_ragged) mapped back through the register's inverse step table (crc_init_rows);
      5. one transfer: per packet the numbers and the PDU bytes (MSB-first packing, the single-row form)."""
    xp = xp_of(F)
    B = int(F.shape[0])
    n_pre = 8 if rate < 1.5e6 else 16
    soft = phases_soft(F, SPS)                                            # (B, 4, n_sym)
    n_sym = int(soft.shape[-1])
    out: list = []
    for fe in fronts:
        pk = Packets()
        out.append((pk, n_windows(fe.start, fe.end, SPS, SPS, n_pre + 32)))
    live = [b for b, fe in enumerate(fronts) if len(fe.start)]
    if n_sym < n_pre + 64 or not live:
        return out
    bits = (soft > 0).astype(xp.uint8)
    ix = integer_xp(xp, int(bits.size))                                  # the integer search on the GPU when there is one
    ok = preamble_windows(ix.asarray(bits), n_pre, max_pre_err)
    rb, ph, sy = ((to_host(a) if xp is np else xp.asarray(a)).astype(xp.int64) for a in ix.nonzero(ok))
    if int(rb.shape[0]) == 0:
        return out
    bt = BurstTable(*_burst_lists(fronts), n=int(F.shape[-1]))
    sample = sy * SPS + ph
    keep = xp.nonzero(bt.inside(rb, sample, (n_pre + 32 + 16) * SPS, xp))[0]
    rb, ph, sy, sample = rb[keep], ph[keep], sy[keep], sample[keep]
    if int(rb.shape[0]) == 0:
        return out
    # pass 1: preamble + AA bits of every match, one gather
    L1 = n_pre + 32
    idx = xp.minimum(sy[:, None] + xp.arange(L1)[None, :], n_sym - 1)
    v1 = soft[rb[:, None], ph[:, None], idx]
    b1 = (v1 > 0).astype(xp.uint8)
    aa = (b1[:, n_pre:].astype(xp.uint64) << xp.arange(32, dtype=xp.uint64)[None, :]).sum(axis=1, dtype=xp.uint64)
    a0 = b1[:, n_pre].astype(xp.int64)
    want = (xp.arange(n_pre)[None, :] + a0[:, None] + n_pre) % 2
    pre_err = (b1[:, :n_pre] != want).sum(axis=1)
    dev = xp.abs(v1).mean(axis=1)
    g = xp.nonzero(pre_err <= max_pre_err)[0]
    rb, ph, sy, sample, aa, pre_err, dev = rb[g], ph[g], sy[g], sample[g], aa[g], pre_err[g], dev[g]
    H = int(rb.shape[0])
    if H == 0:
        return out
    # merge the matches of one packet: per row and AA, in sample order (then fewest errors), one kept per packet length
    o = xp.lexsort(xp.stack([pre_err, sample, aa.astype(xp.int64), rb]))
    rb, ph, sy, sample, aa, pre_err, dev = rb[o], ph[o], sy[o], sample[o], aa[o], pre_err[o], dev[o]
    first = xp.ones(H, dtype=bool)
    first[1:] = (rb[1:] != rb[:-1]) | (aa[1:] != aa[:-1])
    kept = chain_heads(sample, first, L1 * SPS, xp)
    # packets per (row, AA) among the kept: an AA seen twice in its row (or the advertising AA) has its header read
    kc = xp.cumsum(kept.astype(xp.int64))
    gid = xp.cumsum(first.astype(xp.int64)) - 1
    gs = xp.nonzero(first)[0]
    ge = xp.concatenate([gs[1:], xp.asarray([H], dtype=gs.dtype)]) - 1
    n_in = kc[ge] - kc[gs] + kept[gs].astype(xp.int64)
    sel = kept & ((n_in[gid] >= 2) | (aa == xp.uint64(ADV_AA)))
    n_cand = xp.rint(xp.bincount(rb, weights=kept.astype(xp.float64), minlength=B)).astype(xp.int64)   # small integers: exact
    si = xp.nonzero(sel)[0]
    P = int(si.shape[0])
    rb, ph, sy, sample, aa, pre_err, dev = rb[si], ph[si], sy[si], sample[si], aa[si], pre_err[si], dev[si]
    # pass 2: the whole packet of every selected match
    Lb = 8 * (MAX_PDU + 3)
    L2 = L1 + Lb
    if P:
        ch = xp.asarray(np.array([int(c) for c in channels], dtype=np.int64))[rb]
        body = _bodies(soft, rb, ph, sy, ch, L1, Lb)                              # (P, Lb): de-whitened bits after the AA
        hdr = (body[:, :16].astype(xp.int64) << xp.arange(16, dtype=xp.int64)[None, :]).sum(axis=1)
        length = (hdr >> 8) & 0xFF
        adv = aa == xp.uint64(ADV_AA)
        cte = xp.where(~adv & (((hdr >> 5) & 1) == 1), 8, 0)
        n_pdu = 16 + cte + 8 * length
        burst_end = bt.burst_end(rb, sample, xp)
        end = (sy + L1 + n_pdu + 24) * SPS + ph
        last = (sy + L1 + n_pdu + 23) < n_sym                                     # the CRC's last bit inside the record
        complete = (end <= burst_end + 2 * SPS) & (n_pdu + 24 <= Lb) & last
        init = xp.where(complete, crc_init_rows(body, n_pdu), -1)
        packed = pack_bits(body, order="msb")                                     # (P, Lb / 8): np.packbits of the body
        nums = xp.stack([rb, sample, ph, sy, aa.astype(xp.int64), pre_err.astype(xp.int64), hdr, n_pdu, init], axis=1)
        buf = xp.concatenate([n_cand.view(xp.uint8), nums.astype(xp.int64).reshape(-1).view(xp.uint8),
                              dev.astype(xp.float64).view(xp.uint8), packed.reshape(-1)])
    else:
        buf = n_cand.view(xp.uint8)
    host = to_host(buf)
    nc = host[: 8 * B].view(np.int64)
    for b in range(B):
        out[b][0].n_candidates = int(nc[b])
    if not P:
        return out
    o1 = 8 * B
    nums = host[o1: o1 + 72 * P].view(np.int64).reshape(P, 9).tolist()
    devh = host[o1 + 72 * P: o1 + 80 * P].view(np.float64).tolist()
    pk_bytes = host[o1 + 80 * P:].reshape(P, Lb // 8)
    for j, (b, smp, p_, s_, a_, pe, hd, npdu, ini) in enumerate(nums):
        p = LePacket(smp, p_, s_, a_, pe, dev_hz=devh[j])
        p.length = (hd >> 8) & 0xFF
        if a_ == ADV_AA:
            p.pdu_type = hd & 0xF
        else:
            p.llid = hd & 3
        if ini >= 0:
            p.crc_init = ini
            p.extra["pdu"] = pk_bytes[j, : npdu // 8].tobytes()
        out[b][0].append(p)
    for b in range(B):
        out[b][0].sort(key=lambda p: p.sample)
    return out


_BODY_KERNEL = None


def _bodies(soft, rb, ph, sy, ch, L1: int, Lb: int):
    """(P, Lb) uint8: for every packet (row rb, phase ph, first symbol sy, channel index ch) the hard bits of the Lb
    symbols after its preamble and AA (L1 symbols), 0 past the record, XOR the channel's whitening: the single-row
    receiver's `(where(valid, soft, 0) > 0) ^ whitening` with its gather. On the device one kernel pass (no index
    matrices); on the host that gather."""
    xp = xp_of(soft)
    B, Pn, n_sym = soft.shape
    P = int(rb.shape[0])
    if xp is np:
        idx = sy[:, None] + L1 + np.arange(Lb)[None, :]
        vals = np.where(idx < n_sym, soft[rb[:, None], ph[:, None], np.minimum(idx, n_sym - 1)], 0)
        return (vals > 0).astype(np.uint8) ^ _white_rows(np, Lb)[ch]
    global _BODY_KERNEL
    if _BODY_KERNEL is None:
        import cupy as cp
        _BODY_KERNEL = cp.ElementwiseKernel(
            "raw float32 soft, raw int64 base, raw int64 sy, raw int64 ch, raw uint8 white, int64 L1, int64 Lb, int64 n_sym",
            "uint8 out",
            """
            long long p = i / Lb, j = i - p * Lb, k = sy[p] + L1 + j;
            unsigned char v = (k < n_sym) ? (soft[base[p] + L1 + j] > 0.0f) : 0;
            out = v ^ white[ch[p] * Lb + j];
            """, "nacw_le_bodies")
    out = xp.empty((P, Lb), dtype=xp.uint8)
    if P:
        base = (rb * Pn + ph) * n_sym + sy
        _BODY_KERNEL(xp.ascontiguousarray(soft.astype(xp.float32, copy=False)).reshape(-1), base, sy, ch,
                     xp.ascontiguousarray(_white_rows(xp, Lb)), np.int64(L1), np.int64(Lb), np.int64(n_sym), out)
    return out


def _burst_lists(fronts: list) -> tuple:
    start = [np.asarray(fe.start, dtype=np.int64) for fe in fronts]
    end = [np.asarray(fe.end, dtype=np.int64) for fe in fronts]
    row = np.concatenate([np.full(len(s), b, dtype=np.int64) for b, s in enumerate(start)]) if start else np.zeros(0, np.int64)
    return start, end, row, (np.concatenate(start) if start else row), (np.concatenate(end) if end else row)


def _white_rows(xp, n: int):
    """(40, n) uint8: the whitening sequence of every channel index, on the backend (device: once)."""
    if xp is np:
        return _white_host(n)
    from ..dsp._util import device_const
    return device_const(("le_white", n), lambda: _white_host(n))


@lru_cache(maxsize=4)
def _white_host(n: int) -> np.ndarray:
    t = np.stack([whitening(c, n) for c in range(40)])
    t.setflags(write=False)
    return t


@lru_cache(maxsize=1)
def _inverse_steps(n_max: int = 8 * MAX_PDU + 64) -> np.ndarray:
    """(n_max + 1, 24, 24) uint8: T[n] maps the CRC-24 register (bit vector, MSB first: bit 0 is x^23) after n zero-input
    steps back to where it started (the inverse of n forward steps: the backward step of _back_table, n times)."""
    _, q = _back_table()
    cols = [1 << (23 - j) for j in range(24)]                           # input bit j, as the integer register
    T = np.zeros((n_max + 1, 24, 24), dtype=np.uint8)
    for n in range(n_max + 1):
        for j, c in enumerate(cols):
            T[n, j] = [(c >> (23 - k)) & 1 for k in range(24)]
        cols = [(c >> 1) ^ (q if c & 1 else 0) for c in cols]
    T.setflags(write=False)
    return T


_INIT_KERNEL = None


def _init_kernel():
    global _INIT_KERNEL
    if _INIT_KERNEL is None:
        import cupy as cp
        _INIT_KERNEL = cp.ElementwiseKernel(
            "raw uint8 body, int64 n, int64 L", "int64 init",
            f"""
            long long base = i * L;
            long long nn = n < 0 ? 0 : (n > L - 24 ? L - 24 : n);
            unsigned int r = 0;
            for (int k = 0; k < 24; k++) r = (r << 1) | (body[base + nn + k] & 1u);
            for (long long j = nn - 1; j >= 0; j--) {{
                unsigned int fb = r & 1u;
                if (fb) r ^= {CRC_POLY}u;
                r = (r >> 1) | (((fb ^ (body[base + j] & 1u)) & 1u) << 23);
            }}
            init = r;
            """, "nacw_le_crc_init")
    return _INIT_KERNEL


def crc_init_rows(body, n_pdu):
    """The CRCInit of every row's packet (crc_init_from, every row at once on the backend): body (P, L) the de-whitened
    bits after the AA (PDU then CRC), n_pdu (P,) the PDU's bits. The register after the PDU is R = M^n init + C0(PDU)
    (C0: the CRC with a zero init, gf2.crc_ragged; M one zero-input step), so init = M^-n (R + C0), R the received
    CRC (register position 23 first on air). int64 (P,)."""
    xp = xp_of(body)
    P, L = body.shape
    n = xp.asarray(n_pdu, dtype=xp.int64)
    if xp is not np:                       # on the device: crc_init_from_bitwise's register walk, one thread per packet
        out = xp.empty(P, dtype=xp.int64)
        if P:
            _init_kernel()(xp.ascontiguousarray(body), n, np.int64(L), out)
        return out
    c0 = crc_ragged(body, n, CRC_POLY, 24, init=0)                                  # (P, 24) MSB first
    rx = xp.take_along_axis(body, xp.minimum(n[:, None] + xp.arange(24)[None, :], L - 1), axis=1)
    v = (c0 ^ rx).astype(xp.int32)
    T = _inverse_steps()
    Tx = T if xp is np else _device_inverse_steps()
    bits = (v[:, :, None] * Tx[xp.minimum(n, T.shape[0] - 1)].astype(xp.int32)).sum(axis=1) & 1  # (P, 24) MSB first
    return (bits.astype(xp.int64) << xp.arange(23, -1, -1, dtype=xp.int64)[None, :]).sum(axis=1)


def _device_inverse_steps():
    from ..dsp._util import device_const
    return device_const(("le_crc_inverse", 8 * MAX_PDU + 64), _inverse_steps)


def preamble_windows(bits, n_pre: int, max_err: int):
    """(..., n - 15) bool: the 16-bit windows (sliding_words(bits, 16)) whose first n_pre bits are within max_err of the
    alternation 0101... or of its complement (popcount of the low n_pre bits against 0x5555 or its complement). The
    same booleans from a sliding sum: with g[i] = bits[i] XOR (i mod 2), a window at k mismatches one alternation in
    S_k = sum_{j < n_pre} g[k + j] places and the other in n_pre - S_k, so the test is min(S_k, n_pre - S_k) <= max_err
    (an integer cumulative sum; no 64-bit words)."""
    xp = xp_of(bits)
    n = int(bits.shape[-1])
    M = n - 15
    if M <= 0:
        return xp.zeros(bits.shape[:-1] + (0,), dtype=bool)
    g = (bits.astype(xp.int32) ^ (xp.arange(n, dtype=xp.int32) & 1)).astype(xp.int32)
    c = xp.cumsum(g, axis=-1, dtype=xp.int32)
    c = xp.concatenate([xp.zeros(bits.shape[:-1] + (1,), dtype=xp.int32), c], axis=-1)
    S = c[..., n_pre: n_pre + M] - c[..., :M]
    return (S <= max_err) | (S >= n_pre - max_err)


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


@lru_cache(maxsize=65536)
def link_aa_allowed(aa: int) -> bool:
    """May a link (a connection, a periodic advertising train) have this access address? Core Specification Vol 6 Part B
    2.1.2: not the advertising one, nor one that differs from it in a single bit; no more than six consecutive zeros or
    ones; not four equal octets; no more than 24 transitions; at least two transitions in the most significant six bits."""
    a = int(aa) & 0xFFFFFFFF
    if bin(a ^ ADV_AA).count("1") <= 1 or len({(a >> s) & 0xFF for s in (0, 8, 16, 24)}) == 1:
        return False
    t = (a ^ (a >> 1)) & 0x7FFFFFFF                                      # bit i: bits i and i + 1 differ
    if bin(t).count("1") > 24 or bin(t >> 26).count("1") < 2:
        return False
    return "0" * 6 not in f"{t:031b}"                                    # six equal neighbours: a run of seven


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
        if aa == ADV_AA:
            n = sum(1 for x in inits if x == ADV_CRC_INIT)
            if n:
                out[aa] = {"packets": len(ps), "crc_init": ADV_CRC_INIT, "agree": n}
            continue
        if len(inits) < 2:
            continue
        cnt: dict = {}
        for x in inits:
            cnt[x] = cnt.get(x, 0) + 1
        best = max(cnt.values())                    # the smallest CRCInit among the most frequent (np.unique + argmax)
        if best >= 2:
            out[aa] = {"packets": len(ps), "crc_init": min(x for x, c in cnt.items() if c == best), "agree": best}
    return out
