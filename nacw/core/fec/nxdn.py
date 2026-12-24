"""NXDN frame coding (NXDN TS 1-A v1.3 section 4.5, 4.6, 5.2): descrambling, the LICH, and the channels SACCH, FACCH1, UDCH /
FACCH2 and CAC (outbound, long and short inbound), decoded for many frames at once.

    code = CHANNELS["sacch"]                                  # a Channel: its place in the frame, puncturing, interleaver, CRC
    bits, ok = decode(code, llr)                              # (F, n) soft values as sent (positive = 0) -> (F, k) bits, CRC passed
    llr = frame_llr(soft, unit)                               # (F, 182) symbols after the sync word -> (F, 364) descrambled soft bits
    lich, parity_ok = lich_decode(llr)                        # the 7 information bits of the link information channel

One frame is 384 bits = 192 symbols: frame sync word 20 bits, LICH 16, then 60 (SACCH) + 288 (two FACCH1 of 144, or voice), or
348 (UDCH / FACCH2), or 300 (CAC, outbound, + 24 collision control + 24 post field), or 252 (CAC, inbound, + guard).

Constants, each with two sources:
  * dibit -> symbol 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3 (table 3.3-1); scrambling = the symbol's sign, by the PN sequence of
    x^9 + x^4 + 1 from register S8..S0 = 0 1110 0100, from the first symbol after the sync word (4.6): sign bits equal to
    MMDVMHost NXDNControl.cpp SCRAMBLER and dsd-fme nxdn_pn95_dibit_scrambler (seed 0xE4), tests/test_wf_nxdn.py.
  * LICH: 8 bits, each sent as the first bit of a dibit whose second bit is 1 (so all 8 symbols are outer ones); the last bit is
    the parity of the first four (dsd-fme nxdn_frame.c; MMDVMHost NXDNLICH.cpp lists the two values of the first four that have
    odd parity among those in use).
  * convolutional code K = 5, G1 = 1 + D^3 + D^4 (10011), G2 = 1 + D + D^2 + D^4 (11101), 4 tail zeros.
  * puncturing matrices and interleavers (4.5.1, 4.5.2; MMDVMHost PUNCTURE_LIST / INTERLEAVE_TABLE; dsd-fme PERM_12_5 ...):
    write rows of 12 (FACCH1: 16), read columns.
  * CRCs from a register of ones: CRC-6 0x27, CRC-12 0x80F, CRC-15 0x4CC5 (MMDVMHost NXDNCRC.cpp), CRC-16 0x1021 (dsd-fme
    crc16cac, which starts an augmented register at 0xC3EE: the same check over the 155 bits it is used on). The two inbound CAC
    formats rest on the standard alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import to_host
from .viterbi_batch import viterbi_batch

FSW = 0xCDF59
FSW_SYMBOLS = np.array([-3, 1, -3, 3, -3, -3, 3, 3, -1, 3], dtype=np.int8)
FRAME_SYMBOLS, FSW_LEN, LICH_LEN = 192, 10, 8
BODY_SYMBOLS = FRAME_SYMBOLS - FSW_LEN                       # everything after the sync word is scrambled
CONV_K, CONV_GENS = 5, (0b10011, 0b11101)
LICH_BITS = 2 * LICH_LEN


@dataclass(frozen=True)
class Channel:
    """One coded channel: `start` = its first bit after the sync word, n = coded bits sent, k = bits before coding (information,
    null bits, CRC and tail), info = bits the CRC covers."""
    name: str
    start: int
    n: int
    k: int
    info: int
    crc_bits: int
    poly: int
    puncture: tuple             # keep mask over X1 X2 X3 ... , repeated
    width: int                  # interleaver row length


_SACCH_P = (1, 1, 1, 1, 1, 0)
_FACCH1_P = (1, 0, 1, 1)
_UDCH_P = (1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1)
_top, _low = "1111111111111", "0110001110111"               # long CAC, 4.5.1.2
_LCAC_P = tuple(int(c) for ab in zip(_top, _low) for c in ab)

CHANNELS = {
    "sacch": Channel("SACCH", 16, 60, 36, 26, 6, 0x27, _SACCH_P, 12),
    "facch1_1": Channel("FACCH1", 76, 144, 96, 80, 12, 0x80F, _FACCH1_P, 16),
    "facch1_2": Channel("FACCH1", 220, 144, 96, 80, 12, 0x80F, _FACCH1_P, 16),
    "udch": Channel("UDCH / FACCH2", 16, 348, 203, 184, 15, 0x4CC5, _UDCH_P, 12),
    "cac": Channel("CAC", 16, 300, 175, 155, 16, 0x1021, _UDCH_P, 12),
    "cac_long": Channel("long CAC", 16, 252, 156, 136, 16, 0x1021, _LCAC_P, 12),
    "cac_short": Channel("short CAC", 16, 252, 126, 106, 16, 0x1021, (1,), 12),
}

# The settings in use (table 5.2-2), 7 bits: RF channel (2) | functional channel (2) | option (2) | direction (1: outbound).
# value -> (RF channel, what the frame carries, the coded channels in it, voice halves)
RF_CHANNELS = ("RCCH", "RTCH", "RDCH", "RTCH_C")
LICH_TABLE: dict[int, tuple[str, str, tuple, int]] = {}


def _fill_lich() -> None:
    for v in (0x01, 0x03, 0x05):
        LICH_TABLE[v] = ("RCCH", "CAC", ("cac",), 0)
    LICH_TABLE[0x18], LICH_TABLE[0x08] = ("RCCH", "short CAC", ("cac_short",), 0), ("RCCH", "long CAC", ("cac_long",), 0)
    for rf in (1, 2, 3):
        for d in (0, 1):
            b, name = rf << 5 | d, RF_CHANNELS[rf]
            LICH_TABLE[b | 2 << 3 | 3 << 1] = (name, "voice", ("sacch",), 2)
            LICH_TABLE[b | 2 << 3 | 2 << 1] = (name, "voice + FACCH1", ("sacch", "facch1_2"), 1)
            LICH_TABLE[b | 2 << 3 | 1 << 1] = (name, "FACCH1 + voice", ("sacch", "facch1_1"), 1)
            LICH_TABLE[b | 2 << 3] = (name, "FACCH1", ("sacch", "facch1_1", "facch1_2"), 0)
            LICH_TABLE[b] = (name, "FACCH1 (single)", ("sacch", "facch1_1", "facch1_2"), 0)
            LICH_TABLE[b | 1 << 3 | 3 << 1] = (name, "UDCH", ("udch",), 0)
            LICH_TABLE[b | 1 << 3] = (name, "FACCH2", ("udch",), 0)
            LICH_TABLE[b | 3 << 3] = (name, "idle", ("sacch",), 0)


_fill_lich()


# ------------------------------------------------------------------------------------------ scrambling, LICH
@lru_cache(maxsize=1)
def scramble_signs() -> np.ndarray:
    """(182,) +1 / -1: the factor of every symbol after the frame sync word."""
    r, out = 0x0E4, []
    for _ in range(BODY_SYMBOLS):
        out.append(-1.0 if r & 1 else 1.0)
        r = (r >> 1) | (((r >> 4) ^ r) & 1) << 8
    a = np.array(out)
    a.setflags(write=False)
    return a


def frame_llr(soft, unit) -> np.ndarray:
    """Soft bits (positive = 0) of the 182 symbols after the sync word: soft (F, 182) Hz about the carrier, unit (F,) Hz of
    a +1 symbol. First bit of a dibit = the (descrambled) sign, second = 1 for an outer level. NaN (outside the record): 0."""
    x = np.asarray(soft, dtype=np.float64) / np.maximum(np.asarray(unit, dtype=np.float64), 1e-9)[:, None]
    bad = np.isnan(x)
    x = np.where(bad, 0.0, x)
    out = np.empty((x.shape[0], 2 * x.shape[1]), dtype=np.float32)
    out[:, 0::2] = np.clip(x * scramble_signs()[None, : x.shape[1]], -2.0, 2.0)
    out[:, 1::2] = np.where(bad, 0.0, np.clip(2.0 - np.abs(x), -2.0, 2.0))
    return out


def lich_parity(v7) -> np.ndarray:
    v = np.asarray(v7, dtype=np.int64)
    return ((v >> 6) ^ (v >> 5) ^ (v >> 4) ^ (v >> 3)) & 1


def lich_decode(llr) -> tuple[np.ndarray, np.ndarray]:
    """(the 7 information bits as a number, parity holds) of every frame."""
    b = (np.asarray(llr)[:, 0:LICH_BITS:2] < 0).astype(np.int64)
    v = (b[:, :7] << np.arange(6, -1, -1)[None, :]).sum(axis=1)
    return v, lich_parity(v) == b[:, 7]


# ------------------------------------------------------------------------------------------ the coded channels
@lru_cache(maxsize=None)
def _maps(ch: Channel) -> tuple[np.ndarray, np.ndarray]:
    """(kept positions of the mother code, on-air position of every kept bit)."""
    mask = np.resize(np.array(ch.puncture, dtype=bool), 2 * ch.k)
    keep = np.flatnonzero(mask)
    assert len(keep) == ch.n, (ch.name, len(keep))
    i = np.arange(ch.n)
    rows = ch.n // ch.width
    return keep, (i % ch.width) * rows + i // ch.width


def crc_rows(bits, width: int, poly: int) -> np.ndarray:
    """CRC register (from all ones, no final inversion) of every row of (F, n) bits, first bit first."""
    b = np.asarray(bits, dtype=np.int64)
    top, mask = width - 1, (1 << width) - 1
    r = np.full(b.shape[0], mask, dtype=np.int64)
    for j in range(b.shape[1]):
        fb = (r >> top) ^ b[:, j]
        r = ((r << 1) & mask) ^ (fb * (poly & mask))
    return r


def decode(ch: Channel, llr, xp=np) -> tuple[np.ndarray, np.ndarray]:
    """Deinterleave, fill the punctured places, Viterbi (from and to state 0) and check the CRC of a channel in many frames.
    llr (F, 364) (frame_llr). Returns ((F, info) uint8 bits, (F,) bool). xp: where the Viterbi runs."""
    keep, at = _maps(ch)
    F = len(llr)
    m = np.zeros((F, 2 * ch.k), dtype=np.float32)
    m[:, keep] = np.asarray(llr)[:, ch.start + at]
    if F == 0:
        return np.zeros((0, ch.info), dtype=np.uint8), np.zeros(0, dtype=bool)
    bits, _, _ = viterbi_batch(xp.asarray(m), end=xp.full(F, ch.k, dtype=xp.int64), K=CONV_K, gens=CONV_GENS)
    bits = to_host(bits).astype(np.uint8)
    rx = (bits[:, ch.info: ch.info + ch.crc_bits].astype(np.int64) << np.arange(ch.crc_bits - 1, -1, -1)[None, :]).sum(axis=1)
    return bits[:, : ch.info], crc_rows(bits[:, : ch.info], ch.crc_bits, ch.poly) == rx


# ------------------------------------------------------------------------------------------ layer 3 (what is open)
MESSAGES = {0x01: "VCALL", 0x03: "VCALL_IV", 0x04: "VCALL_ASSGN", 0x05: "VCALL_ASSGN_DUP", 0x07: "TX_REL_EX", 0x08: "TX_REL", 0x09: "DCALL header",
            0x0B: "DCALL data", 0x0C: "DCALL_ACK", 0x0D: "DCALL_ASSGN_DUP", 0x0E: "DCALL_ASSGN", 0x0F: "HEAD_DLY", 0x10: "IDLE", 0x11: "DISC",
            0x17: "DST_ID_INFO", 0x18: "SITE_INFO", 0x19: "SRV_INFO", 0x1A: "CCH_INFO", 0x1B: "ADJ_SITE_INFO", 0x1C: "FAIL_STAT_INFO", 0x20: "REG",
            0x22: "REG_C", 0x23: "REG_COMM", 0x24: "GRP_REG", 0x28: "AUTH_INQ_REQ", 0x29: "AUTH_INQ_RESP", 0x30: "STAT_INQ_REQ", 0x31: "STAT_INQ_RESP",
            0x32: "STAT_REQ", 0x33: "STAT_RESP", 0x34: "REM_CON_REQ", 0x35: "REM_CON_RESP", 0x38: "SDCALL header", 0x39: "SDCALL data", 0x3A: "SDCALL_IV",
            0x3B: "SDCALL_RESP", 0x3F: "PROP_FORM"}
CIPHERS = {0: "none", 1: "scramble (15-bit key)", 2: "DES", 3: "AES"}          # table 6.5-24
CALL_TYPES = {0: "broadcast", 1: "group", 2: "unspecified", 4: "individual", 6: "interconnect", 7: "speed dial"}


def _val(b, i: int, n: int) -> int:
    return int("".join(str(int(x)) for x in b[i: i + n]), 2)


def message_name(bits) -> str:
    t = _val(bits, 2, 6)
    return MESSAGES.get(t, f"type 0x{t:02X}")


def parse_message(bits) -> dict:
    """What of a layer-3 message is reported: its type; of a voice call its kind, cipher type and key id; of SITE_INFO the
    site's location id (system and site code). Unit, group and other subscriber numbers are not returned."""
    t = _val(bits, 2, 6)
    out = {"type": message_name(bits)}
    if t == 0x01 and len(bits) >= 64:
        out.update(call=CALL_TYPES.get(_val(bits, 16, 3), "reserved"), cipher=_val(bits, 56, 2), key_id=_val(bits, 58, 6))
    elif t == 0x18 and len(bits) >= 32:
        out["location_id"] = f"{_val(bits, 8, 24):06X}"
    return out
