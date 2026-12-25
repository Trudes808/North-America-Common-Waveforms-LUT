"""HDLC framing (ISO/IEC 13239) of NRZI bit streams, many rows at once on NumPy or CuPy: AX.25 packet radio and AIS.

    f = frames(bits, count, min_bytes, max_bytes)      # bits (R, K) uint8 after NRZI decoding (a 0 is a change), count (R,): valid bits of each row

A frame lies between two flags 01111110; inside it a 0 follows every five 1s and is taken out; octets are sent least significant bit first and end in the frame check
sequence, CRC-16 0x1021 reflected from ones, complemented: the register over the frame and its check is 0xF0B8.

The check is computed as a sum over GF(2): register = I[n] + sum of T[n - 1 - i] over the ones of the frame, T and I tabulated, so that frames of different length go through
one matrix product. Flags, bit stuffing, octets and checks are found on the backend of `bits`; what comes to the host is one table of the frames and their octets.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ._util import device_const

FLAG = (0, 1, 1, 1, 1, 1, 1, 0)
RESIDUE = 0xF0B8
MAX_FRAMES = 20000


@dataclass
class Frames:
    row: np.ndarray                   # (F,)
    start: np.ndarray                 # (F,) bit after the opening flag
    end: np.ndarray                   # (F,) first bit of the closing flag, or of the row's end (closed False)
    closed: np.ndarray                # (F,) bool
    n_bytes: np.ndarray               # (F,) whole octets, check included; 0 where the bits are no multiple of eight (closed frames only)
    fcs_ok: np.ndarray                # (F,) bool
    octets: np.ndarray                # (F, W) uint8, zero past the frame

    def __len__(self) -> int:
        return len(self.row)


@lru_cache(maxsize=4)
def _tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    """T (n, 16): the register after a 1 and k zeros from zero; I (n + 1, 16): after k zeros from ones. Bits, least significant first."""
    t, i, r, q = np.zeros((n, 16), np.float32), np.zeros((n + 1, 16), np.uint8), 0x8408, 0xFFFF
    for k in range(n + 1):
        i[k] = [(q >> b) & 1 for b in range(16)]
        q = (q >> 1) ^ (0x8408 if q & 1 else 0)
        if k < n:
            t[k] = [(r >> b) & 1 for b in range(16)]
            r = (r >> 1) ^ (0x8408 if r & 1 else 0)
    return t, i


def frames(bits, count, min_bytes: int, max_bytes: int, open_ended: bool = False) -> Frames:
    """Every stretch between two neighbouring flags that holds min_bytes to max_bytes octets. `open_ended`: also what follows a row's last flag up to its end (at least
    min_bytes, no check)."""
    xp = xp_of(bits)
    R, K = bits.shape
    none = Frames(*(np.zeros(0, dtype=np.int64) for _ in range(3)), np.zeros(0, bool), np.zeros(0, np.int64), np.zeros(0, bool), np.zeros((0, max_bytes), np.uint8))
    if K < 8 * (min_bytes + 1):
        return none
    b = bits.astype(xp.uint8)
    word = xp.zeros((R, K - 7), dtype=xp.uint8)
    for j, v in enumerate(FLAG):
        word |= (b[:, j: K - 7 + j] ^ v)
    rw, ps = (to_host(v).astype(np.int64) for v in xp.nonzero(word == 0))
    count = np.asarray(count, dtype=np.int64)
    ok = ps + 8 <= count[rw]
    rw, ps = rw[ok], ps[ok]
    if not len(rw):
        return none
    nxt = np.r_[ps[1:], 0]
    same = np.r_[rw[1:] == rw[:-1], False]
    a, e, closed = ps + 8, np.where(same, nxt, count[rw]), same
    lim = 8 * max_bytes * 6 // 5 + 8
    keep = (e - a >= 8 * min_bytes) & ((closed & (e - a <= lim)) | (~closed & open_ended))
    rw, a, e, closed = rw[keep], a[keep], np.where(closed[keep], e[keep], np.minimum(e[keep], a[keep] + lim)), closed[keep]
    if not len(rw):
        return none
    # the zeros put in: a 0 behind exactly five 1s
    five = b[:, 1: K - 5].copy()
    for j in range(2, 6):
        five &= b[:, j: K - 6 + j]
    drop = xp.zeros((R, K), dtype=bool)
    drop[:, 6:] = (five == 1) & (b[:, : K - 6] == 0) & (b[:, 6:] == 0)
    cum = xp.concatenate([xp.zeros((R, 1), dtype=xp.int32), xp.cumsum(~drop, axis=1, dtype=xp.int32)], axis=1)
    n = to_host(cum[xp.asarray(rw), xp.asarray(e)] - cum[xp.asarray(rw), xp.asarray(a)]).astype(np.int64)
    keep = (n <= 8 * max_bytes) & (n >= 8 * min_bytes) & (~closed | (n % 8 == 0))
    n = np.where(closed, n, n // 8 * 8)
    rw, a, e, closed, n = (v[keep][:MAX_FRAMES] for v in (rw, a, e, closed, n))
    F = len(rw)
    if not F:
        return none
    L, W = int((e - a).max()), 8 * max_bytes
    at = xp.asarray(a)[:, None] + xp.arange(L)[None, :]
    inside = at < xp.asarray(e)[:, None]
    at = xp.minimum(at, K - 1)
    r_x = xp.asarray(rw)[:, None]
    to = cum[r_x, at] - cum[r_x, xp.asarray(a)[:, None]]
    use = inside & ~drop[r_x, at] & (to < xp.asarray(n)[:, None])
    d = xp.zeros((F, W + 1), dtype=xp.uint8)
    d[xp.arange(F)[:, None].repeat(L, axis=1), xp.where(use, to, W)] = xp.where(use, b[r_x, at], 0)
    d = d[:, :W]
    T, I = _tables(W)
    Td = device_const(("hdlc", W), lambda: T, 8) if xp is not np else T
    # align the frames at their ends: bit i of a frame of n bits takes T[n - 1 - i]
    src = xp.asarray(n)[:, None] - 1 - xp.arange(W)[None, :]
    z = xp.where(src >= 0, xp.take_along_axis(d, xp.maximum(src, 0), axis=1), 0).astype(xp.float32)
    reg = (to_host(z @ Td).astype(np.int64) & 1) ^ I[n]
    good = closed & ((reg << np.arange(16)).sum(axis=1) == RESIDUE)
    oct_ = to_host((d.reshape(F, max_bytes, 8) << xp.arange(8, dtype=xp.uint8)).sum(axis=2, dtype=xp.uint8))
    return Frames(rw, a, e, closed, n // 8, good, oct_)


def fcs(data: bytes) -> int:
    """The check sequence of a frame, bit by bit (its low octet is sent first)."""
    r = 0xFFFF
    for v in data:
        for j in range(8):
            r = (r >> 1) ^ (0x8408 if (r ^ (v >> j)) & 1 else 0)
    return r ^ 0xFFFF
