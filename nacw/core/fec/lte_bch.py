"""LTE broadcast channel coding (TS 36.212 5.3.1) and the LTE pseudo-random (Gold) sequence (TS 36.211 7.2).

    c = gold_sequence(c_init, n)                 # (n,) uint8: CRS (c_init per symbol), PBCH scrambling (c_init = PCI)
    e = bch_encode(mib_bits, n_ports)            # 24 MIB bits -> CRC-16 (port mask) -> TBCC -> rate matching: (1920,) uint8
    soft = bch_derate(soft_e)                    # soft coded bits (..., 120 * r) -> (..., 120), ConvCode order (d0 d1 d2 per step)
    bits, metric = TBCC.decode(soft)             # 40 bits (24 MIB + 16 masked parity), tail-biting Viterbi
    ports = bch_crc_ports(bits)                  # the port count whose mask makes the CRC pass, or 0

Coding chain of the BCH (TS 36.212 5.3.1, A = 24): CRC-16 g(D) = D^16 + D^12 + D^5 + 1 (0x1021, register init 0,
5.1.1) over the 24 MIB bits, its 16 parity bits XORed with the transmit-antenna mask (Table 5.3.1.1-1: 1 port
0x0000, 2 ports 0xFFFF, 4 ports 0x5555 = <0,1,0,1,...> first bit first); tail-biting convolutional code K = 7,
rate 1/3, generators 133 / 171 / 165 octal (5.1.3.1; the shift register starts with the last 6 input bits); rate
matching for convolutionally coded channels (5.1.4.2): each of the three output streams d^(0..2) (D = 40 bits)
goes through the sub-block interleaver (32 columns, R = ceil(D / 32) = 2 rows, N_D = 24 leading dummy bits, the
inter-column permutation of Table 5.1.4-2), the three interleaved streams are concatenated (bit collection,
K_w = 3 x 64) and read circularly from position 0, skipping the dummy bits, to E = 1920 bits (normal CP; 1728
with the extended CP). The 120 non-dummy bits therefore repeat 16 times, 4 times inside each 480-bit, 10 ms
PBCH segment.

Gold sequence (TS 36.211 7.2): c(n) = x1(n + Nc) + x2(n + Nc) mod 2, Nc = 1600, x1(n + 31) = x1(n + 3) + x1(n),
x2(n + 31) = x2(n + 3) + x2(n + 2) + x2(n + 1) + x2(n), x1(0) = 1, x1(1..30) = 0, x2(0..30) = the bits of c_init
(LSB = x2(0)). Generated 28 bits per vector step (every bit of a step depends only on bits already known).

Second sources (the catalog lists the TBCC taps as unverified): srsRAN_4G lib/src/phy/phch/pbch.c uses
poly {0x6D, 0x4F, 0x57} with its convcoder.c shifting the newest input into the register's LSB, i.e. the taps
133 / 171 / 165 octal read with the newest input at the MSB (the convention of nacw.core.fec.viterbi.ConvCode);
its CRC masks {0..0}, {1..1}, {0,1,0,1,...}; lib/src/phy/fec/turbo/rm_conv.c the permutation RM_PERM_CC =
{1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22,
14, 30} and the same dummy-bit and circular-buffer rules; lib/src/phy/phch/sequences.c the PBCH sequence (length
1920, c_init = cell id). Checked end to end by decoding srsRAN's recorded test signal (signal.1.92M.dat: PCI 150,
2 ports) and on-air LTE carriers (see tests/test_wf_lte_downlink.py and the phase 2A report).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .gf2 import crc_value
from .viterbi import ConvCode

GOLD_NC = 1600
BCH_A = 24                       # MIB bits
BCH_L = 16                       # CRC bits
BCH_K = BCH_A + BCH_L            # 40 bits into the convolutional code
BCH_E_NORMAL_CP = 1920           # coded bits over 40 ms (4 x 480)
BCH_E_EXTENDED_CP = 1728
BCH_SEGMENT_BITS = 480           # one 10 ms segment, normal CP (240 QPSK REs)
CRC16_POLY = 0x1021
CRC_MASKS = {1: 0x0000, 2: 0xFFFF, 4: 0x5555}          # TS 36.212 Table 5.3.1.1-1
TBCC_GENERATORS = (0o133, 0o171, 0o165)                # TS 36.212 5.1.3.1
TBCC = ConvCode(7, TBCC_GENERATORS)
RM_PERM_CC = (1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
              0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30)       # TS 36.212 Table 5.1.4-2
RM_COLUMNS = 32


# ------------------------------------------------------------------------------------------ Gold sequence
@lru_cache(maxsize=16)
def _x1_host(n_total: int) -> np.ndarray:
    return _lfsr(np.array([1] + [0] * 30, dtype=np.uint8), n_total, (0, 3))


def _lfsr(init31: np.ndarray, n_total: int, taps: tuple[int, ...]) -> np.ndarray:
    """x(n + 31) = XOR of x(n + t) for t in taps, from the 31 initial bits, 28 bits per step."""
    x = np.zeros(n_total + 31 + 28, dtype=np.uint8)
    x[:31] = init31
    n = 0
    while n + 31 < n_total:
        blk = x[n + taps[0]: n + taps[0] + 28].copy()
        for t in taps[1:]:
            blk ^= x[n + t: n + t + 28]
        x[n + 31: n + 59] = blk
        n += 28
    return x[:n_total]


@lru_cache(maxsize=4096)
def _gold_host(c_init: int, n: int) -> np.ndarray:
    total = GOLD_NC + n
    x1 = _x1_host(max(total, 4096))[:total]
    x2 =_lfsr(np.array([(int(c_init) >> i) & 1 for i in range(31)], dtype=np.uint8), total, (0, 1, 2, 3))
    c = (x1[GOLD_NC:total] ^ x2[GOLD_NC:total]).astype(np.uint8)
    c.setflags(write=False)
    return c


def gold_sequence(c_init: int, n: int) -> np.ndarray:
    """The length-n pseudo-random sequence c(0..n-1) of TS 36.211 7.2 for this c_init, uint8 0/1 (a copy)."""
    return _gold_host(int(c_init), int(n)).copy()


# ------------------------------------------------------------------------------------------ CRC with the port mask
def bch_crc(a_bits) -> int:
    """CRC-16 (0x1021, init 0, no reflection) of the 24 MIB bits (a_0 first), as an integer, first parity bit at
    the MSB (p_0 is the coefficient of D^15)."""
    a = np.asarray(a_bits, dtype=np.uint8).reshape(-1, BCH_A)
    return int(crc_value(a, CRC16_POLY, 16)[0])


def bch_crc_ports(bits40, ports=(1, 2, 4)) -> int:
    """The transmit-antenna port count (1, 2 or 4) whose CRC mask makes these 40 decoded bits consistent, else 0.
    An all-zero MIB is rejected (with mask 0x0000 the all-zero word passes, and an erased input decodes to it)."""
    b = np.asarray(bits40, dtype=np.uint8).reshape(-1)
    if b.size != BCH_K or not b[:BCH_A].any():
        return 0
    rx = int("".join(str(int(v)) for v in b[BCH_A:]), 2)
    crc = bch_crc(b[:BCH_A])
    for p in ports:
        if crc ^ CRC_MASKS[p] == rx:
            return int(p)
    return 0


def bch_attach_crc(a_bits, n_ports: int) -> np.ndarray:
    """24 MIB bits -> the 40 bits into the convolutional coder (parity XORed with the port mask)."""
    a = np.asarray(a_bits, dtype=np.uint8).reshape(-1)
    p = bch_crc(a) ^ CRC_MASKS[int(n_ports)]
    return np.concatenate([a, np.array([(p >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)])


# ------------------------------------------------------------------------------------------ rate matching
@lru_cache(maxsize=8)
def rm_conv_positions(D: int = BCH_K) -> np.ndarray:
    """For each non-dummy position of the circular buffer w (in reading order), the index of the coded bit in
    ConvCode order (3 k + i for bit k of stream d^(i)). Length 3 D (120 for the BCH)."""
    R = -(-D // RM_COLUMNS)
    nd = R * RM_COLUMNS - D
    out = []
    for s in range(3):                                   # bit collection: v^(0), v^(1), v^(2)
        for j in range(RM_COLUMNS):                      # columns in permuted order, read top to bottom
            for r in range(R):
                y = r * RM_COLUMNS + RM_PERM_CC[j]
                if y >= nd:
                    out.append(3 * (y - nd) + s)
    a = np.array(out, dtype=np.int64)
    a.setflags(write=False)
    return a


def rm_conv_tx(coded, E: int) -> np.ndarray:
    """Rate matching of a convolutionally coded block (TS 36.212 5.1.4.2): coded bits in ConvCode order
    (3 D,) -> e (E,) by circular reading of the sub-block-interleaved buffer from position 0."""
    c = np.asarray(coded, dtype=np.uint8).reshape(-1)
    w = c[rm_conv_positions(len(c) // 3)]
    return np.resize(w, int(E)).astype(np.uint8)


def bch_derate(soft_e, D: int = BCH_K) -> np.ndarray:
    """Inverse rate matching with soft combining: soft values of e (..., E) with E a multiple of 3 D, e[0] at
    circular-buffer position 0 (a whole 10 ms segment always is: 480 = 4 x 120) -> (..., 3 D) in ConvCode order."""
    s = np.asarray(soft_e, dtype=np.float64)
    n = 3 * D
    if s.shape[-1] % n:
        raise ValueError(f"soft length {s.shape[-1]} is not a multiple of {n}")
    acc = s.reshape(s.shape[:-1] + (s.shape[-1] // n, n)).sum(axis=-2)
    out = np.zeros_like(acc)
    out[..., rm_conv_positions(D)] = acc
    return out


# ------------------------------------------------------------------------------------------ whole chain
def bch_encode(a_bits, n_ports: int, E: int = BCH_E_NORMAL_CP) -> np.ndarray:
    """24 MIB bits -> the E rate-matched BCH bits of one 40 ms period (before scrambling)."""
    return rm_conv_tx(TBCC.encode(bch_attach_crc(a_bits, n_ports), tail_biting=True), E)


def bch_decode(soft_coded) -> tuple[np.ndarray, float]:
    """Tail-biting Viterbi of one de-rate-matched block (120,), positive = 1. Returns (40 bits, path metric)."""
    return TBCC.decode(np.asarray(soft_coded, dtype=np.float64), tail_biting=True)


__all__ = ["gold_sequence", "bch_crc", "bch_crc_ports", "bch_attach_crc", "rm_conv_positions", "rm_conv_tx", "bch_derate",
           "bch_encode", "bch_decode", "TBCC", "TBCC_GENERATORS", "CRC_MASKS", "RM_PERM_CC", "BCH_E_NORMAL_CP",
           "BCH_SEGMENT_BITS", "BCH_A", "BCH_K", "GOLD_NC"]
