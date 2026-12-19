"""UAT (978 MHz) forward error correction: the three Reed-Solomon codes and the ground-uplink interleaver.

Layout as dump978 implements DO-282B (mutability/dump978 uat.h and fec.c, read 2026-12-19; the catalog records
uat_978_adsb / uat_978_ground_uplink cite the same files):

    field          GF(256), primitive polynomial 0x187 (x^8 + x^7 + x^2 + x + 1), first consecutive root 120, prim 1
    Basic ADS-B    RS(30,18): 18 data bytes (payload type code 0) + 12 parity bytes, 240 bits after the sync
    Long ADS-B     RS(48,34): 34 data bytes (payload type code 1-31) + 14 parity bytes, 384 bits after the sync
    ground uplink  6 blocks RS(92,72), byte-interleaved: transmitted byte i * 6 + b is byte i of block b;
                   4416 bits after the sync, 432 data bytes (6 x 72) once de-interleaved
    bits           bytes are sent MSB first; the first byte is the highest-order symbol (Karn's init_rs_char order)

Decode order (dump978 correct_adsb_frame): Long first, accepted only when the type code (first byte >> 3) is not 0;
then Basic, accepted only when it is 0. Every block of an uplink must decode. `decode_bits` of nacw.core.fec.rs
counts each decoded block's integrity net of the corrections it made.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rs import ReedSolomon, decode_bits

UAT_GF_POLY = 0x187
UAT_FCR = 120
UAT_PRIM = 1

BASIC_BYTES, BASIC_DATA = 30, 18
LONG_BYTES, LONG_DATA = 48, 34
UPLINK_BLOCKS, UPLINK_BLOCK_BYTES, UPLINK_BLOCK_DATA = 6, 92, 72
UPLINK_BYTES, UPLINK_DATA = UPLINK_BLOCKS * UPLINK_BLOCK_BYTES, UPLINK_BLOCKS * UPLINK_BLOCK_DATA     # 552, 432
BASIC_BITS, LONG_BITS, UPLINK_BITS = 8 * BASIC_BYTES, 8 * LONG_BYTES, 8 * UPLINK_BYTES               # 240, 384, 4416

RS_BASIC = ReedSolomon(8, UAT_GF_POLY, UAT_FCR, UAT_PRIM, BASIC_BYTES - BASIC_DATA)
RS_LONG = ReedSolomon(8, UAT_GF_POLY, UAT_FCR, UAT_PRIM, LONG_BYTES - LONG_DATA)
RS_UPLINK = ReedSolomon(8, UAT_GF_POLY, UAT_FCR, UAT_PRIM, UPLINK_BLOCK_BYTES - UPLINK_BLOCK_DATA)


@dataclass
class UatDecode:
    kind: str = ""                       # "basic" | "long" | "uplink" | "" (failed)
    data: bytes = b""                    # the data bytes (18 / 34 / 432)
    errors: list[int] = field(default_factory=list)    # symbol errors corrected, per block
    check_bits: float = 0.0              # integrity of the decode (sum over blocks of rs.decode_bits)
    tried: int = 0                       # RS hypotheses tried (long / basic / uplink)


# ------------------------------------------------------------------------------------------ encode
def encode_adsb(data: bytes) -> bytes:
    """18 data bytes -> the 30-byte Basic codeword, 34 -> the 48-byte Long codeword."""
    d = [int(b) for b in data]
    if len(d) == BASIC_DATA:
        return bytes(RS_BASIC.encode(d))
    if len(d) == LONG_DATA:
        return bytes(RS_LONG.encode(d))
    raise ValueError("UAT ADS-B payloads are 18 (Basic) or 34 (Long) bytes")


def encode_uplink(data: bytes) -> bytes:
    """432 data bytes -> the 552 transmitted bytes (6 RS(92,72) blocks, interleaved)."""
    if len(data) != UPLINK_DATA:
        raise ValueError("a UAT ground uplink carries 432 data bytes")
    out = bytearray(UPLINK_BYTES)
    for b in range(UPLINK_BLOCKS):
        cw = RS_UPLINK.encode(list(data[b * UPLINK_BLOCK_DATA: (b + 1) * UPLINK_BLOCK_DATA]))
        for i, v in enumerate(cw):
            out[i * UPLINK_BLOCKS + b] = v
    return bytes(out)


def deinterleave_uplink(raw: bytes) -> list[list[int]]:
    """552 received bytes -> the 6 blocks of 92 bytes (dump978 correct_uplink_frame)."""
    return [[int(raw[i * UPLINK_BLOCKS + b]) for i in range(UPLINK_BLOCK_BYTES)] for b in range(UPLINK_BLOCKS)]


# ------------------------------------------------------------------------------------------ decode
def decode_adsb(raw: bytes, allow_long: bool = True) -> UatDecode:
    """dump978 correct_adsb_frame on up to 48 received bytes: Long (type != 0) first, then Basic (type == 0)."""
    out = UatDecode()
    if allow_long and len(raw) >= LONG_BYTES:
        out.tried += 1
        fixed, e = RS_LONG.decode(list(raw[:LONG_BYTES]))
        if fixed is not None and (fixed[0] >> 3) != 0:
            return UatDecode("long", bytes(fixed[:LONG_DATA]), [e], decode_bits(LONG_BYTES, LONG_DATA, 8, e), out.tried)
    if len(raw) >= BASIC_BYTES:
        out.tried += 1
        fixed, e = RS_BASIC.decode(list(raw[:BASIC_BYTES]))
        if fixed is not None and (fixed[0] >> 3) == 0:
            return UatDecode("basic", bytes(fixed[:BASIC_DATA]), [e], decode_bits(BASIC_BYTES, BASIC_DATA, 8, e), out.tried)
    return out


def decode_uplink(raw: bytes) -> UatDecode:
    """dump978 correct_uplink_frame on 552 received bytes: every block must decode (stops at the first failure)."""
    out = UatDecode(tried=1)
    if len(raw) < UPLINK_BYTES:
        return out
    data, errs, bits = bytearray(), [], 0.0
    for blk in deinterleave_uplink(raw):
        fixed, e = RS_UPLINK.decode(blk)
        if fixed is None:
            return out
        data += bytes(fixed[:UPLINK_BLOCK_DATA])
        errs.append(e)
        bits += decode_bits(UPLINK_BLOCK_BYTES, UPLINK_BLOCK_DATA, 8, e)
    return UatDecode("uplink", bytes(data), errs, bits, 1)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """MSB-first packing (the UAT bit order)."""
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()
