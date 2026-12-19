"""CRCs and polynomial remainders over bit sequences and bytes (moved unchanged from decode_waveforms.py).

poly_remainder is the BCH / CRC syndrome of an MSB-first bit sequence; crc_msb a generic non-reflected CRC;
crc16_kermit the IEEE 802.15.4 FCS; crc16_ccitt_false and crc16_poly the byte-wise CRC-16 forms of Itron ERT.
"""
from __future__ import annotations


def poly_remainder(bits, gen: int, degree: int) -> int:
    """Remainder of the polynomial whose coefficients are `bits` (MSB first) modulo `gen` (degree `degree`)."""
    r = 0
    top = 1 << degree
    for b in bits:
        r = (r << 1) | int(b)
        if r & top:
            r ^= gen
    return r


def crc_msb(bits, gen: int, width: int, init: int = 0, xorout: int = 0) -> int:
    """Generic non-reflected CRC over a bit sequence (MSB first)."""
    r = init
    top = 1 << (width - 1)
    mask = (1 << width) - 1
    for b in bits:
        fb = ((r >> (width - 1)) & 1) ^ int(b)
        r = (r << 1) & mask
        if fb:
            r ^= gen & mask
    return r ^ xorout


def crc16_kermit(data: bytes) -> int:
    """CRC-16/KERMIT (reflected 0x1021, init 0): the IEEE 802.15.4 FCS."""
    crc = 0
    for by in data:
        crc ^= by
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc & 0xFFFF


def crc16_ccitt_false(data: bytes, init: int = 0xFFFF) -> int:
    crc = init
    for by in data:
        crc ^= by << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def crc16_poly(data: bytes, poly: int, init: int = 0) -> int:
    crc = init
    for by in data:
        crc ^= by << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc
