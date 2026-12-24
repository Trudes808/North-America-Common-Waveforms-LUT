"""APCO P25 phase 2 TDMA: the inter-slot signalling words, the data unit id, the MAC blocks and the scrambling sequence.

    v, e = isch_decode(words)                          # (..., 40) bits -> 9-bit value (-1: none within ISCH_T), errors
    k, e = duid_decode(word8)                          # 0 .. 15 (-1), errors
    out = rs_decode(cw, erased, n_par)                 # GF(64) RS(63, 35) with erasures
    seed = solve_seed(block, slot, kind)               # the 44-bit scrambler seed of one scrambled MAC block, from its parity alone
    seq = scramble_bits(seed)                          # 4320 bits of a superframe

One superframe is 12 timeslots of 30 ms, each a 20-dibit ISCH and a 160-dibit burst; the slots of the two logical channels alternate, but
the last two are swapped (SLOT_CHANNEL). The ISCH before slots 2, 3, 6, 7, 10, 11 is the sync word S-ISCH, before the others an I-ISCH, a word of a (40, 9,
16) code: logical channel type (2), channel number (2), location in the superframe (2), a flag, superframe count (2).

A burst's DUID is an (8, 4, 4) word spread over dibits 0, 37, 122 and 159. SACCH = RS(52, 30, 23) and FACCH = RS(45, 26, 20) over GF(64), both RS(63, 35, 29)
shortened and with 6 and 9 of the 28 parity symbols not sent; the MAC PDU ends in a CRC-12 (LCCH: CRC-16). ESS (algorithm, key id, message
indicator) = RS(44, 16, 29): 16 symbols spread over the four 4V bursts of a logical channel (ESS-B), 28 parity symbols in the 2V burst (ESS-A).

Scrambling: the output of a 44-bit register (x^44 + x^34 + x^20 + x^15 + x^9 + x^4 + 1) whose seed is WACN (20) | system id (12) | NAC (12), the network's
colour code, which its control channel broadcasts; 320 of every 360 bits, from bit 20, are added to the bursts. A block's parity equations are
linear in the block and in the seed, so a scrambled block whose content is unknown gives its seed away: SACCH has 132 equations for 44
unknowns, and the 88 left over check the solution (solve_seed; not known from an open implementation, checked here by round trip).

Sources: op25 lib/p25p2_isch.cc (128 of the 512 words), p25p2_duid.cc, p25p2_tdma.cc (block layouts, erasures, CRC-12, ESS); sdrtrunk ISCHDecoder.java (generator and offset;
equal to op25's words, tests/test_wf_p25_phase2_tdma_outbound.py), DataUnitID.java, SacchTimeslot.java, LinearFeedbackShiftRegister.java, ScramblingSequence.java.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .rs import gf, log2_hamming_ball

S_ISCH = 0x575D57F7FF
ISCH_GEN = (0x8816CE36D7, 0x201DFD4F64, 0x100F4B1758, 0x0C00DED18E, 0x020807F7FF, 0x09048D9B72, 0x009DA3A171, 0x0058CBAA4E, 0x00343D8597)
ISCH_OFFSET = 0x184229D461
ISCH_T = 5                                 # errors corrected here (the code corrects 7)
LCH_TYPES = ("VCH", "DCH", "reserved", "LCCH")
DUID_WORDS = (0x00, 0x17, 0x2E, 0x39, 0x4B, 0x5C, 0x65, 0x72, 0x8D, 0x9A, 0xA3, 0xB4, 0xC6, 0xD1, 0xE8, 0xFF)
DUID_NAMES = {0: "4V", 3: "SACCH scrambled", 6: "2V", 9: "FACCH scrambled", 10: "DATCH scrambled", 12: "SACCH", 13: "LCCH", 15: "FACCH"}
DUID_POS = (0, 37, 122, 159)               # dibits of the burst
SLOT_CHANNEL = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0)
SLOTS, SLOT_DIBITS, ISCH_DIBITS, BURST_DIBITS = 12, 180, 20, 160
MAC_NAMES = {0: "MAC_SIGNAL", 1: "MAC_PTT", 2: "MAC_END_PTT", 3: "MAC_IDLE", 4: "MAC_ACTIVE", 6: "MAC_HANGTIME"}
# kind -> burst dibits of its hexbits in order, hexbits sent, information hexbits, first symbol of the 63 it fills
_FAST = np.r_[1:37, 38:69, 90:122, 123:159]
_SLOW = np.r_[1:37, 38:122, 123:159]
BLOCKS = {"sacch": (_SLOW, 52, 30, 5), "facch": (_FAST, 45, 26, 9)}
N_PAR = 28


def _bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


# ------------------------------------------------------------------------------------------ ISCH, DUID
def isch_word(v: int) -> int:
    c = ISCH_OFFSET
    for i, g in enumerate(ISCH_GEN):
        if v >> (8 - i) & 1:
            c ^= g
    return c


@lru_cache(maxsize=1)
def _isch_table() -> np.ndarray:
    return np.stack([_bits(isch_word(v), 40) for v in range(512)]).astype(np.int32) * 2 - 1


def isch_decode(bits, max_err: int = ISCH_T) -> tuple[np.ndarray, np.ndarray]:
    """Nearest I-ISCH word of every row of (F, 40) bits: (value or -1, its distance)."""
    b = np.asarray(bits, dtype=np.int32).reshape(-1, 40) * 2 - 1
    d = (40 - b @ _isch_table().T) // 2
    v = d.argmin(axis=1)
    e = d[np.arange(len(v)), v]
    return np.where(e <= max_err, v, -1), e


def isch_bits(e: int) -> float:
    """What an I-ISCH word at a known place that decoded after e corrections is worth: (40 - 9) - log2 V(40, e)."""
    return max(0.0, 31.0 - log2_hamming_ball(40, int(e), 2))


def isch_fields(v: int) -> dict:
    return {"lch": LCH_TYPES[v >> 7 & 3], "channel": v >> 5 & 3, "location": v >> 3 & 3, "flag": v >> 2 & 1, "count": v & 3}


def duid_decode(word: int) -> tuple[int, int]:
    d = [bin(int(word) ^ w).count("1") for w in DUID_WORDS]
    k = int(np.argmin(d))
    return (k, d[k]) if d[k] <= 1 else (-1, d[k])


# ------------------------------------------------------------------------------------------ Reed-Solomon over GF(64) with erasures
_F = gf(6, 0x43)


@lru_cache(maxsize=1)
def _mul_table() -> np.ndarray:
    return np.array([[_F.mul(a, b) for b in range(64)] for a in range(64)], dtype=np.int64)


@lru_cache(maxsize=1)
def parity_rows() -> np.ndarray:
    """(28, 63) alpha^(j (62 - i)), j = 1 .. 28: the syndromes of a word whose symbol 0 is the coefficient of x^62."""
    return np.array([[_F.pow_alpha(j * (62 - i)) for i in range(63)] for j in range(1, N_PAR + 1)], dtype=np.int64)


def syndromes(cw) -> list[int]:
    p = _mul_table()[parity_rows(), np.asarray(cw, dtype=np.int64)[None, :]]
    return [int(v) for v in np.bitwise_xor.reduce(p, axis=1)]


def rs_decode(cw, erased, max_errors: int | None = None) -> tuple[np.ndarray | None, int]:
    """Errors-and-erasures decoding of the RS(63, 35) word cw with the symbols at `erased` unknown: (corrected word, errors found outside the
    erasures) or (None, -1). Berlekamp-Massey from the erasure locator, Forney."""
    f, w = _F, np.array(cw, dtype=np.int64)
    er = sorted({int(i) for i in erased})
    w[er] = 0
    S = syndromes(w)
    r0 = len(er)
    if r0 > N_PAR:
        return None, -1
    lam = [1]
    for i in er:                                             # prod (1 + X_i x)
        X = f.pow_alpha(62 - i)
        lam = [a ^ (f.mul(X, b)) for a, b in zip(lam + [0], [0] + lam)]
    L, B, b, m = r0, list(lam), 1, 1
    for n in range(r0, N_PAR):
        d = 0
        for i in range(min(len(lam), n + 1)):
            d ^= f.mul(lam[i], S[n - i])
        if d == 0:
            m += 1
            continue
        t, c = list(lam), f.div(d, b)
        lam = lam + [0] * max(0, len(B) + m - len(lam))
        for i, x in enumerate(B):
            lam[i + m] ^= f.mul(c, x)
        if 2 * L <= n + r0:
            L, B, b, m = n + 1 + r0 - L, t, d, 1
        else:
            m += 1
    while len(lam) > 1 and lam[-1] == 0:
        lam.pop()
    deg = len(lam) - 1
    n_err = deg - r0
    if n_err < 0 or 2 * n_err > N_PAR - r0 or (max_errors is not None and n_err > max_errors):
        return None, -1
    roots = [i for i in range(63) if _poly(lam, f.pow_alpha(-(62 - i))) == 0]
    if len(roots) != deg:
        return None, -1
    om = [0] * N_PAR
    for i, a in enumerate(S):
        for j, x in enumerate(lam):
            if i + j < N_PAR:
                om[i + j] ^= f.mul(a, x)
    for i in roots:
        xi = f.pow_alpha(-(62 - i))
        den = 0
        for j in range(1, len(lam), 2):
            den ^= f.mul(lam[j], f.pow_alpha(-(62 - i) * (j - 1)))
        if den == 0:
            return None, -1
        w[i] ^= f.div(_poly(om, xi), den)                    # first root alpha^1: X^0
    if any(syndromes(w)):
        return None, -1
    return w, n_err


def _poly(p, x: int) -> int:
    y = 0
    for c in reversed(p):
        y = _F.mul(y, x) ^ c
    return y


def rs_bits(n_sent: int, k: int, erased: int, e: int) -> float:
    """What a block of n_sent symbols (k of information) that decoded with `erased` of them given up and e corrected is worth."""
    n = n_sent - erased
    return max(0.0, 6.0 * (n - k) - log2_hamming_ball(n, int(e), 64))


# ------------------------------------------------------------------------------------------ CRC
def crc12_ok(bits) -> bool:
    """x^12 + x^11 + x^7 + x^4 + x^2 + x + 1, register 0, inverted, over all but the last 12 bits."""
    r = 0
    for b in np.asarray(bits)[:-12]:
        fb = (r >> 11 & 1) ^ int(b)
        r = (r << 1 & 0xFFF) ^ (0x897 if fb else 0)
    return (r ^ 0xFFF) == int("".join(str(int(b)) for b in np.asarray(bits)[-12:]), 2)


# ------------------------------------------------------------------------------------------ scrambling
_TAPS = (43, 33, 19, 14, 8, 3)


def scramble_bits(seed: int) -> np.ndarray:
    """The 4320 bits of a superframe (bit 20 of every 360 is the first of the slot's burst)."""
    r, out = int(seed) or (1 << 44) - 1, np.empty(4320, dtype=np.uint8)
    for i in range(4320):
        out[i] = r >> 43 & 1
        fb = 0
        for t in _TAPS:
            fb ^= r >> t & 1
        r = (r << 1 & (1 << 44) - 1) | fb
    return out


@lru_cache(maxsize=1)
def _seed_matrix() -> np.ndarray:
    """(4320, 44): bit i of the sequence = row i . seed bits (MSB first)."""
    return np.stack([scramble_bits(1 << (43 - j)) for j in range(44)], axis=1)


def slot_sequence(seed: int, slot: int) -> np.ndarray:
    """The 320 bits added to the burst of timeslot 0 .. 11."""
    a = 20 + 360 * (slot % SLOTS)
    return _cached_sequence(int(seed))[a: a + 320]


@lru_cache(maxsize=64)
def _cached_sequence(seed: int) -> np.ndarray:
    return scramble_bits(seed)


def seed_fields(seed: int) -> dict:
    return {"wacn": f"{seed >> 24:05X}", "system_id": f"{seed >> 12 & 0xFFF:03X}", "nac": f"{seed & 0xFFF:03X}"}


# ------------------------------------------------------------------------------------------ the MAC blocks
def block_bits(kind: str) -> np.ndarray:
    """Positions (of the burst's 320 bits) of the block's coded bits, in the order of its hexbits."""
    d = BLOCKS[kind][0]
    return np.stack([2 * d, 2 * d + 1], axis=1).reshape(-1)


def to_word(kind: str, bits) -> np.ndarray:
    """The 63 symbols of the full code word from the coded bits (the unsent ones 0)."""
    _, n, _, at = BLOCKS[kind]
    h = (np.asarray(bits, dtype=np.int64).reshape(n, 6) << np.arange(5, -1, -1)[None, :]).sum(axis=1)
    w = np.zeros(63, dtype=np.int64)
    w[at: at + n] = h
    return w


def unsent(kind: str) -> list[int]:
    _, n, _, at = BLOCKS[kind]
    return list(range(at + n, 63))


@lru_cache(maxsize=2)
def _binary_parity(kind: str) -> np.ndarray:
    """(168, 6 n): the 28 syndromes of the block's coded bits, as bits."""
    _, n, _, at = BLOCKS[kind]
    M = np.zeros((6 * N_PAR, 6 * n), dtype=np.uint8)
    mul, H = _mul_table(), parity_rows()
    for i in range(n):
        for b in range(6):
            s = mul[H[:, at + i], 1 << (5 - b)]
            M[:, 6 * i + b] = (s[:, None] >> np.arange(5, -1, -1)[None, :] & 1).reshape(-1)
    return M


@lru_cache(maxsize=2)
def _unsent_parity(kind: str) -> np.ndarray:
    u = unsent(kind)
    M = np.zeros((6 * N_PAR, 6 * len(u)), dtype=np.uint8)
    mul, H = _mul_table(), parity_rows()
    for i, p in enumerate(u):
        for b in range(6):
            s = mul[H[:, p], 1 << (5 - b)]
            M[:, 6 * i + b] = (s[:, None] >> np.arange(5, -1, -1)[None, :] & 1).reshape(-1)
    return M


def _eliminate(A: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Row echelon form of A over GF(2) in its first n columns, and their rank."""
    A, r = A.copy(), 0
    for c in range(n):
        p = np.flatnonzero(A[r:, c])
        if not len(p):
            continue
        p = r + int(p[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        k = np.flatnonzero(A[:, c])
        k = k[k != r]
        A[k] ^= A[r]
        r += 1
        if r == len(A):
            break
    return A, r


def solve_seed(kind: str, bits, slot: int, give_up=()) -> tuple[int | None, float]:
    """The seed under which the scrambled block `bits` (coded bits as received) of timeslot `slot` is a code word, with the hexbits `give_up` taken
    as unknown: (seed, how many equations were left to check it), (None, those) when they disagree. Unknowns: the 44 seed bits, the symbols not sent
    and those given up."""
    _, n, k, _ = BLOCKS[kind]
    P, x = _binary_parity(kind), np.asarray(bits, dtype=np.uint8)
    at = 20 + 360 * (slot % SLOTS) + block_bits(kind)
    lost = [6 * i + b for i in give_up for b in range(6)]
    keep = np.setdiff1d(np.arange(6 * n), lost)
    # P (x + S seed) = unsent part + lost part
    A = np.concatenate([_unsent_parity(kind), P[:, lost], (P[:, keep].astype(np.int64) @ _seed_matrix()[at[keep]] & 1).astype(np.uint8),
                        (P[:, keep].astype(np.int64) @ x[keep] & 1).astype(np.uint8)[:, None]], axis=1)
    nu = A.shape[1] - 1 - 44
    E, r = _eliminate(A, A.shape[1] - 1)
    left = float(len(E) - r)
    if left <= 0 or E[r:, -1].any():
        return None, left
    piv = {int(np.flatnonzero(row[:-1])[0]): int(row[-1]) for row in E[:r]}
    if any(nu + j not in piv for j in range(44)):
        return None, left
    return sum(piv[nu + j] << (43 - j) for j in range(44)), left


def decode_block(kind: str, bits, order=None, steps=(0,)) -> tuple[np.ndarray | None, int, int, int]:
    """(information bits, symbols given up, symbols corrected, tries) of a descrambled block; `order`: its hexbits, least reliable first, of which `steps` say how
    many are given up at each try."""
    _, n, k, at = BLOCKS[kind]
    w = to_word(kind, bits)
    for t, g in enumerate(steps):
        lost = [at + int(i) for i in (order[:g] if order is not None else [])]
        c, e = rs_decode(w, unsent(kind) + lost)
        if c is not None and not c[:at].any():
            info = (c[at: at + k, None] >> np.arange(5, -1, -1)[None, :] & 1).reshape(-1).astype(np.uint8)
            return info, g, e, t + 1
    return None, 0, -1, len(steps)


# ------------------------------------------------------------------------------------------ ESS
ESS_B_DIBITS = np.r_[74: 86]                 # of a 4V burst: 4 hexbits
ESS_A_DIBITS = np.r_[74: 122, 123: 159]      # of a 2V burst: 28 hexbits


def ess_decode(ess_b, ess_a) -> tuple[dict | None, int, int]:
    """ESS from the four ESS-B parts ((4, 24) bits, a missing part -1) and ESS-A (168 bits): ({algid, key_id}, symbols missing, symbols corrected)."""
    b = np.asarray(ess_b, dtype=np.int64).reshape(16, 6)
    h = np.concatenate([b, np.asarray(ess_a, dtype=np.int64).reshape(28, 6)])
    lost = [19 + int(i) for i in np.flatnonzero((h < 0).any(axis=1))]
    w = np.zeros(63, dtype=np.int64)
    w[19:] = (np.maximum(h, 0) << np.arange(5, -1, -1)[None, :]).sum(axis=1)
    c, e = rs_decode(w, lost)
    if c is None or c[:19].any() or not c[19:].any():
        return None, len(lost), -1
    v = c[19: 35]
    return {"algid": int(v[0] << 2 | v[1] >> 4), "key_id": int((v[1] & 15) << 12 | v[2] << 6 | v[3])}, len(lost), e
