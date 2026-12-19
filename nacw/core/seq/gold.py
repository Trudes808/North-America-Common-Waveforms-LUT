"""The 3GPP pseudo-random (length-31 Gold) sequence c(n) of TS 36.211 7.2 / TS 38.211 5.2.1, batched over c_init.

    c(n) = (x1(n + Nc) + x2(n + Nc)) mod 2,   Nc = 1600
    x1(n + 31) = (x1(n + 3) + x1(n)) mod 2,                      x1(0) = 1, x1(1..30) = 0
    x2(n + 31) = (x2(n + 3) + x2(n + 2) + x2(n + 1) + x2(n)) mod 2,   sum_i x2(i) 2^i = c_init

(catalog records lte_dl CRS and nr_fr1_dl PBCH DM-RS; the same definition is implemented in srsRAN_4G
lib/src/phy/common/sequence.c.) It drives the LTE CRS, PBCH / PCFICH / PDCCH scrambling, the NR PBCH DM-RS and
PBCH scrambling, and DJI DroneID's scrambler.

x2 is linear in c_init, so c(n) = x1(n + Nc) XOR (bits(c_init) . B mod 2) with B (31, n) the x2 sequences of the 31
unit seeds: a batch of c_init values is one small GF(2) matrix product (on the GPU, one cuBLAS call). The basis is
built once on the host (cached by length) and copied to the device once.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import host_ints, ns, on_xp, readonly
from .lfsr import recurrence

NC = 1600
X1_TAPS = (0, 3)
X2_TAPS = (0, 1, 2, 3)


@lru_cache(maxsize=16)
def _basis(cap: int):
    """x1 (cap,) and the x2 basis (31, cap), both from index Nc on, as float32 0/1 (host, read-only)."""
    L = NC + cap
    x1 = np.asarray(recurrence(X1_TAPS, [1] + [0] * 30, L))[NC:].astype(np.float32)
    B = np.stack([np.asarray(recurrence(X2_TAPS, [int(i == j) for j in range(31)], L))[NC:]
                  for i in range(31)]).astype(np.float32)
    return readonly(x1), readonly(B)


def _cap(n: int) -> int:
    return max(1024, 1 << int(np.ceil(np.log2(max(int(n), 1)))))


def gold_c(c_init, n: int, offset: int = 0, xp=None):
    """c(offset) .. c(offset + n - 1) for every c_init (scalar or array of shape S) -> (*S, n) uint8 in `xp`."""
    n, offset = int(n), int(offset)
    if n < 0 or offset < 0:
        raise ValueError("n and offset must be >= 0")
    ci = host_ints(c_init)
    if np.any(ci < 0) or np.any(ci >= (1 << 31)):
        raise ValueError("c_init must lie in 0 .. 2^31 - 1")
    shape = ci.shape
    cap = _cap(offset + n)
    x1h, Bh = _basis(cap)
    X = ns(xp)
    x1 = on_xp(x1h, X, ("gold_x1", cap))[offset: offset + n]
    B = on_xp(Bh, X, ("gold_B", cap))[:, offset: offset + n]
    bits = ((ci.reshape(-1, 1) >> np.arange(31, dtype=np.int64)) & 1).astype(np.float32)
    acc = X.asarray(bits) @ B + x1[None, :]                  # exact small integers (<= 32)
    c = (acc.astype(X.int32) & 1).astype(X.uint8)
    return c.reshape(shape + (n,))


def qpsk(c):
    """QPSK of a 0/1 sequence (..., 2M): ((1 - 2c(2m)) + j (1 - 2c(2m + 1))) / sqrt(2) -> (..., M) complex64 (the
    reference-signal modulation of TS 36.211 6.10.1.1 and TS 38.211 7.4.1.4.1)."""
    X = ns(c)
    v = (1.0 - 2.0 * c.astype(X.float32)) * np.float32(1.0 / np.sqrt(2.0))
    return (v[..., 0::2] + 1j * v[..., 1::2]).astype(X.complex64)
