"""Bit and byte helpers shared by the protocol decoders and encoders (moved unchanged from decode_waveforms.py).

MSB-first integer <-> bit arrays, LSB-first byte order of byte-oriented air interfaces (BLE, 802.15.4), MSB-first
bytes (ERT, DECT), Hamming distance and an error-tolerant sliding pattern search.
"""
from __future__ import annotations

import numpy as np


def int_to_bits(v: int, n: int) -> np.ndarray:
    """MSB first."""
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_int(b) -> int:
    v = 0
    for x in b:
        v = (v << 1) | int(x)
    return v


def bytes_to_bits_lsb(data: bytes) -> np.ndarray:
    """Transmission order of byte-oriented air interfaces (LSB of each byte first)."""
    out = np.zeros(8 * len(data), dtype=np.uint8)
    for i, by in enumerate(data):
        for j in range(8):
            out[8 * i + j] = (by >> j) & 1
    return out


def bits_lsb_to_bytes(bits) -> bytes:
    out = bytearray()
    for i in range(0, len(bits) - len(bits) % 8, 8):
        v = 0
        for j in range(8):
            v |= int(bits[i + j]) << j
        out.append(v)
    return bytes(out)


def bytes_to_bits_msb(data: bytes) -> np.ndarray:
    return np.concatenate([int_to_bits(b, 8) for b in data]).astype(np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def find_pattern(bits: np.ndarray, pattern: np.ndarray, max_err: int) -> list[int]:
    """Positions where `pattern` occurs in `bits` with at most max_err bit errors (sliding, vectorised)."""
    n, m = len(bits), len(pattern)
    if n < m:
        return []
    x = bits.astype(np.int8) * 2 - 1
    p = pattern.astype(np.int8) * 2 - 1
    c = np.correlate(x, p, mode="valid")           # m - 2 * errors
    return [int(i) for i in np.flatnonzero(c >= m - 2 * max_err)]
