"""APCO P25 phase 1 (FDMA) error control that the shared coders do not cover: the NID BCH(63,16,23) decoder and its
DUID parity bit, the rate-1/2 trellis code of TSBKs and PDU blocks with its 98-dibit block interleave, the
TSBK / PDU-header CRC-16, and the hexbit (6-bit symbol) layouts of the HDU, LDU1 / LDU2 and TDULC words.

    bits64 = nid_encode(nac, duid)                    # BCH(63,16) codeword + the DUID parity bit (TIA table)
    nac, duid, n_err = nid_decode(bits64)             # (None, None, -1) when not within NID_MAX_ERR of a codeword
    dibits98 = trellis12_encode(block12)              # 12 octets -> 98 dibits in transmission order (interleaved)
    block12, n_diff = trellis12_decode(soft98)        # soft symbols (ideal +-1 / +-3) -> 12 octets (Viterbi)
    ok = crc16_ok(block12)                            # CRC-CCITT over octets 0-9, inverted, in octets 10-11

Codes and sources (each constant checked against a second implementation in tests/test_wf_p25_phase1.py):
  * NID: BCH(63,16,23) generator 6331 1413 6723 5453 octal (0xCD930BDD3B2B, TIA-102.BAAA-A 8.5; op25 bch.cc), roots
    alpha^1 .. alpha^22 of GF(64) with x^6 + x + 1, codeword MSB (bit 0 on air) = coefficient of x^62. The 64th
    bit is NOT an even parity bit: in the NID generator matrix (TIA-102.BAAA-A Table 19, as listed in sdrtrunk
    BCH_63_16_23_P25_Test.java) it is the XOR of the two low DUID bits, i.e. 1 for LDU1 / LDU2 and 0 for HDU, TDU,
    TSDU, PDU, TDULC, which is exactly op25 p25_framer.cc's "duid / parity check (TIA-102-BAAC)". Decoding: Berlekamp-
    Massey + Chien search over GF(64); a wrong 64th bit counts as one more error of the (64,16) code.
  * Trellis 1/2: 4-state FSM, state = previous input dibit, output = a constellation point sent as two dibits.
    Output table = op25 p25p1_fdma.cc `next_words` (from Ossmann's Wireshark P25 dissector) = MMDVMHost
    P25Trellis.cpp ENCODE_TABLE_12 mapped through its pointsToDibits; 48 data dibits + one flush dibit 00;
    interleave = MMDVMHost INTERLEAVE_TABLE (received dibit i is coded dibit INTERLEAVE_98[i]), the same
    permutation as op25's bit-level `deinterleave_tb`.
  * CRC-16: x^16 + x^12 + x^5 + 1, register 0, no reflection, result inverted (CRC-16/GSM parameters), over the
    80 message bits (op25 crc16(), MMDVMHost CCRC::checkCCITT162); passes on the 22 on-air TSBKs of sdrtrunk
    CRCP25CCITTTest.java.
  * Hexbits: HDU = 36 shortened Golay(18,6,8) words (nacw.core.fec.golay.decode_short(w, 6); P25 Golay(24,12) rows
    = op25 op25_golay.h) carrying RS(36,20,17); LDU1 / LDU2 = 24 Hamming(10,6,3) words (nacw.core.fec.hamming.H1063
    = op25 op25_hamming.h hmg1063EncTbl) carrying RS(24,12,13) / RS(24,16,9); TDULC = 12 Golay(24,12) words carrying
    RS(24,12,13). The RS codes are shortened RS(63, k) over GF(64) (x^6 + x + 1), first root alpha^1
    (nacw.core.fec.rs.ReedSolomon(6, 0x43, 1, 1, n - k)); this reproduces the three generator matrices of
    MMDVMHost RS634717.cpp (TIA-102.BAAA-A) exactly. Bit layouts: op25 op25_imbe_frame.h (hdu_codeword_bits,
    imbe_ldu_ls_data_bits), MMDVMHost P25Data.cpp, sdrtrunk LDU2Message.java (positions after the NID).
Host NumPy: a few hundred bits per frame.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .crc import crc_msb, poly_remainder
from .rs import ReedSolomon, gf
from .viterbi import viterbi_fsm

# ------------------------------------------------------------------------------------------ NID BCH(63,16,23)
NID_BCH_GEN = 0xCD930BDD3B2B            # degree 47
NID_T = 11                               # the code corrects up to 11 errors
NID_MAX_ERR = 6                          # corrections accepted (of the 64-bit word, the DUID parity bit included)
VALID_DUIDS = (0x0, 0x3, 0x5, 0x7, 0xA, 0xC, 0xF)


def nid_parity(duid: int) -> int:
    """The 64th NID bit (TIA-102.BAAA-A Table 19): XOR of the two low DUID bits (1 for LDU1 / LDU2)."""
    return ((int(duid) >> 1) ^ int(duid)) & 1


def nid_encode(nac: int, duid: int) -> np.ndarray:
    """64 NID bits: NAC (12) | DUID (4) | 47 BCH parity bits | the DUID parity bit."""
    info = ((int(nac) & 0xFFF) << 4) | (int(duid) & 0xF)
    ib = np.array([(info >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)
    rem = poly_remainder(np.concatenate([ib, np.zeros(47, dtype=np.uint8)]), NID_BCH_GEN, 47)
    rb = np.array([(rem >> (46 - i)) & 1 for i in range(47)], dtype=np.uint8)
    return np.concatenate([ib, rb, np.array([nid_parity(duid)], dtype=np.uint8)])


def bch63_decode(bits63, t_max: int = NID_T) -> tuple[np.ndarray | None, int]:
    """Decode a received BCH(63,16,23) word (63 bits, MSB = x^62). Returns (corrected bits, errors corrected) or
    (None, -1) when the word is more than t_max (<= 11) errors from a codeword."""
    f = gf(6, 0x43)
    r = np.asarray(bits63, dtype=np.uint8)[:63]
    S = []
    for i in range(1, 2 * NID_T + 1):                  # S_i = r(alpha^i), Horner from the x^62 coefficient
        a, y = f.pow_alpha(i), 0
        for b in r:
            y = f.mul(y, a) ^ int(b)
        S.append(y)
    return _bch63_from_syndromes(r, S, t_max)


def _bch63_from_syndromes(r: np.ndarray, S: list[int], t_max: int) -> tuple[np.ndarray | None, int]:
    """bch63_decode from the 22 syndromes of the word."""
    f = gf(6, 0x43)
    if not any(S):
        return r.copy(), 0
    # Berlekamp-Massey (the shared RS decoder's form): Lambda lowest order first
    lam, bpoly = [1], [1]
    L, mshift, bb = 0, 1, 1
    for k in range(2 * NID_T):
        d = S[k]
        for i in range(1, L + 1):
            if i < len(lam):
                d ^= f.mul(lam[i], S[k - i])
        if d == 0:
            mshift += 1
            continue
        coef = f.div(d, bb)
        nl = lam + [0] * max(0, len(bpoly) + mshift - len(lam))
        for i, bi in enumerate(bpoly):
            nl[i + mshift] ^= f.mul(coef, bi)
        if 2 * L <= k:
            bpoly, L, bb, mshift = lam, k + 1 - L, d, 1
        else:
            mshift += 1
        lam = nl
    while len(lam) > 1 and lam[-1] == 0:
        lam.pop()
    nerr = len(lam) - 1
    if nerr == 0 or nerr > min(int(t_max), NID_T):
        return None, -1
    pos = []
    for j in range(63):                                # position j is x^(62 - j); root of Lambda at X^-1
        xinv = f.pow_alpha(-(62 - j))
        v = 0
        for c in reversed(lam):
            v = f.mul(v, xinv) ^ c
        if v == 0:
            pos.append(j)
    if len(pos) != nerr:
        return None, -1
    out = r.copy()
    out[pos] ^= 1
    if poly_remainder(out, NID_BCH_GEN, 47) != 0:
        return None, -1
    return out, nerr


def nid_decode(bits64, max_err: int = NID_MAX_ERR) -> tuple[int | None, int | None, int]:
    """(NAC, DUID, errors) of a received 64-bit NID: the BCH word decoded, plus one error when the 64th bit
    differs from the DUID parity; (None, None, -1) when that total exceeds max_err or the DUID is not defined."""
    b = np.asarray(bits64, dtype=np.uint8)
    return _nid_from_codeword(b, *bch63_decode(b[:63], t_max=min(int(max_err), NID_T)), max_err)


@lru_cache(maxsize=1)
def _bch63_table() -> np.ndarray:
    """(22, 63): alpha^(i (62 - j)), what bit j of a received word adds to syndrome i."""
    f = gf(6, 0x43)
    return np.array([[f.pow_alpha(i * (62 - j)) for j in range(63)] for i in range(1, 2 * NID_T + 1)], dtype=np.uint8)


def nid_decode_batch(bits64, max_err: int = NID_MAX_ERR) -> list[tuple[int | None, int | None, int]]:
    """nid_decode of every row of (F, 64) bits (the same results): the syndromes of all words in one table lookup, the
    error locator only for the words that need one."""
    b = np.asarray(bits64, dtype=np.uint8).reshape(-1, 64)
    S = np.bitwise_xor.reduce(np.where(b[:, None, :63] != 0, _bch63_table()[None], 0), axis=2)
    t = min(int(max_err), NID_T)
    return [_nid_from_codeword(b[i], *_bch63_from_syndromes(b[i, :63], S[i].tolist(), t), max_err) for i in range(len(b))]


def _nid_from_codeword(b: np.ndarray, cw, e: int, max_err: int) -> tuple[int | None, int | None, int]:
    if cw is None:
        return None, None, -1
    nac = int("".join(str(int(x)) for x in cw[:12]), 2)
    duid = int("".join(str(int(x)) for x in cw[12:16]), 2)
    e += int(b[63]) != nid_parity(duid)
    if e > max_err or duid not in VALID_DUIDS:
        return None, None, -1
    return nac, duid, e


def nid_decode_bits(e: int) -> float:
    """Integrity of a NID that decoded with e errors (DUID parity bit included): the (64,16) code has 48 check
    bits; a random 64-bit word lies within e of one of its 2^16 codewords with probability <= V(64, e) / 2^48."""
    return max(0.0, 48.0 - math.log2(sum(math.comb(64, i) for i in range(int(e) + 1))))


# ------------------------------------------------------------------------------------------ rate-1/2 trellis
# TRELLIS_12[state][input] = 4-bit output (two dibits, first dibit in the high bits); op25 next_words.
TRELLIS_12 = np.array([[0x2, 0xC, 0x1, 0xF],
                       [0xE, 0x0, 0xD, 0x3],
                       [0x9, 0x7, 0xA, 0x4],
                       [0x5, 0xB, 0x6, 0x8]], dtype=np.int64)
# received dibit i of a block is coded dibit INTERLEAVE_98[i] (MMDVMHost P25Trellis.cpp INTERLEAVE_TABLE)
INTERLEAVE_98 = np.array([0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 64, 65, 72, 73, 80, 81, 88, 89, 96, 97,
                          2, 3, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43, 50, 51, 58, 59, 66, 67, 74, 75, 82, 83, 90, 91,
                          4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45, 52, 53, 60, 61, 68, 69, 76, 77, 84, 85, 92, 93,
                          6, 7, 14, 15, 22, 23, 30, 31, 38, 39, 46, 47, 54, 55, 62, 63, 70, 71, 78, 79, 86, 87, 94, 95],
                         dtype=np.int64)
DIBIT_LEVEL = np.array([1.0, 3.0, -1.0, -3.0])          # dibit 00 -> +1, 01 -> +3, 10 -> -1, 11 -> -3 (TIA Table 9-1)
_NEXT = np.tile(np.arange(4), (4, 1))                   # next state = input dibit


def bytes_to_dibits(data: bytes) -> np.ndarray:
    return np.array([(by >> s) & 3 for by in data for s in (6, 4, 2, 0)], dtype=np.int64)


def dibits_to_bytes(d) -> bytes:
    d = np.asarray(d, dtype=np.int64)
    return bytes(int((d[i] << 6) | (d[i + 1] << 4) | (d[i + 2] << 2) | d[i + 3]) for i in range(0, len(d) - 3, 4))


def trellis12_encode(block: bytes) -> np.ndarray:
    """12 octets -> 98 dibits (0..3) in transmission order: trellis coded, flushed with 00, interleaved."""
    ins = np.concatenate([bytes_to_dibits(bytes(block)[:12]), [0]])
    coded = np.zeros(98, dtype=np.int64)
    st = 0
    for k, u in enumerate(ins):
        w = int(TRELLIS_12[st, u])
        coded[2 * k], coded[2 * k + 1] = w >> 2, w & 3
        st = int(u)
    return coded[INTERLEAVE_98]


def trellis12_decode(soft98) -> tuple[bytes, int]:
    """Soft symbols of one 98-dibit block (transmission order, ideal levels +-1 / +-3) -> (12 octets, number of
    received dibits that differ from the re-encoded block). Squared-distance Viterbi over the 4-state trellis, start
    and end state 0 (the flush dibit)."""
    z = np.asarray(soft98, dtype=np.float64)[:98]
    coded = np.empty(98)
    coded[INTERLEAVE_98] = z
    pairs = coded.reshape(49, 2)
    lv0, lv1 = DIBIT_LEVEL[TRELLIS_12 >> 2], DIBIT_LEVEL[TRELLIS_12 & 3]           # (S, U)
    cost = (pairs[:, 0, None, None] - lv0[None]) ** 2 + (pairs[:, 1, None, None] - lv1[None]) ** 2
    path, _ = viterbi_fsm(cost, _NEXT, start=0, end=0)
    block = dibits_to_bytes(path[:48])
    hard = np.argmin(np.abs(z[:, None] - DIBIT_LEVEL[None, :]), axis=1)
    return block, int(np.sum(hard != trellis12_encode(block)))


def trellis12_decode_batch(soft98) -> list[tuple[bytes, int]]:
    """trellis12_decode of every row of (M, 98) soft symbols, bit for bit the same (the same float64 sums, the first of
    equal metrics kept): the 49 steps of all blocks together."""
    z = np.asarray(soft98, dtype=np.float64).reshape(-1, 98)
    M = len(z)
    coded = np.empty((M, 98))
    coded[:, INTERLEAVE_98] = z
    pairs = coded.reshape(M, 49, 2)
    lv0, lv1 = DIBIT_LEVEL[TRELLIS_12 >> 2], DIBIT_LEVEL[TRELLIS_12 & 3]
    cost = (pairs[:, :, 0, None, None] - lv0) ** 2 + (pairs[:, :, 1, None, None] - lv1) ** 2      # (M, 49, S, U)
    pm = np.full((M, 4), np.inf)
    pm[:, 0] = 0.0
    back = np.empty((49, M, 4), dtype=np.int64)                 # the state each state came from (the input is the state)
    for t in range(49):
        tot = pm[:, :, None] + cost[:, t]
        back[t] = tot.argmin(axis=1)
        pm = tot.min(axis=1)
    path = np.empty((M, 49), dtype=np.int64)
    st, ar = np.zeros(M, dtype=np.int64), np.arange(M)
    for t in range(48, -1, -1):
        path[:, t] = st
        st = back[t][ar, st]
    prev = np.concatenate([np.zeros((M, 1), dtype=np.int64), path[:, :-1]], axis=1)
    w = TRELLIS_12[prev, path]
    again = np.stack([w >> 2, w & 3], axis=2).reshape(M, 98)[:, INTERLEAVE_98]
    diff = (np.argmin(np.abs(z[:, :, None] - DIBIT_LEVEL), axis=2) != again).sum(axis=1)
    d = path[:, :48].reshape(M, 12, 4)
    by = ((d[..., 0] << 6) | (d[..., 1] << 4) | (d[..., 2] << 2) | d[..., 3]).astype(np.uint8)
    return [(by[i].tobytes(), int(diff[i])) for i in range(M)]


def crc16(msg: bytes) -> int:
    """TSBK / PDU-header CRC: CRC-CCITT of the message bits, register 0, inverted."""
    bits = np.unpackbits(np.frombuffer(bytes(msg), dtype=np.uint8))
    return crc_msb(bits, 0x1021, 16, init=0, xorout=0xFFFF)


def crc16_ok(block: bytes) -> bool:
    b = bytes(block)
    return len(b) >= 12 and crc16(b[:10]) == int.from_bytes(b[10:12], "big")


def with_crc16(msg10: bytes) -> bytes:
    m = bytes(msg10)[:10]
    return m + crc16(m).to_bytes(2, "big")


# ------------------------------------------------------------------------------------------ hexbit words
@lru_cache(maxsize=None)
def rs_code(n: int, k: int) -> ReedSolomon:
    """The P25 RS(n, k) code over GF(64) (shortened RS(63, k), first root alpha^1)."""
    return ReedSolomon(6, 0x43, 1, 1, int(n) - int(k))


def hexbits_to_bits(hb) -> np.ndarray:
    return np.array([(int(h) >> (5 - i)) & 1 for h in hb for i in range(6)], dtype=np.uint8)


def bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def bits_to_hexbits(bits) -> list[int]:
    b = np.asarray(bits, dtype=np.uint8)
    return [bits_to_int(b[i: i + 6]) for i in range(0, len(b) - 5, 6)]


def hexbits_to_bytes(hb) -> bytes:
    b = hexbits_to_bits(hb)
    return bytes(bits_to_int(b[i: i + 8]) for i in range(0, len(b) - 7, 8))


def bytes_to_hexbits(data: bytes) -> list[int]:
    return bits_to_hexbits(np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8)))
