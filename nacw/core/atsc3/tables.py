"""The numbers of A/321 and A/322 (tables.json) and what follows from them directly."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

FS_BOOT = 6.144e6                    # A/321: 2048 x 3 kHz
FS = 6.912e6                         # A/322: 0.384 MHz x (16 + bsr_coefficient 2), the only rate used for 6 MHz channels
GUARDS = (192, 384, 512, 768, 1024, 1536, 2048, 2432, 3072, 3648, 4096, 4864)          # GI1 .. GI12, samples at FS
# US television channel centres after the repack (47 CFR 73.603): 2-4, 5-6, 7-13, 14-36; and the box rule built on them
TV_CHANNELS_HZ = tuple([57e6 + 6e6 * i for i in range(3)] + [79e6, 85e6] + [177e6 + 6e6 * i for i in range(7)] + [473e6 + 6e6 * i for i in range(23)])
CHANNEL_HZ = 6.0e6
CENTRE_RULE = "set:" + ",".join(f"{f:.0f}" for f in TV_CHANNELS_HZ) + ":1.5e6"
FFTS = (8192, 16384, 32768)
FFT_NAMES = ("8K", "16K", "32K")
PILOT_PATTERNS = tuple(f"SP{a}_{b}" for a in (3, 4, 6, 8, 12, 16, 24, 32) for b in (2, 4))
BANDWIDTHS = ("6 MHz", "7 MHz", "8 MHz", "over 8 MHz")
# preamble_structure = 5 x row + L1-Basic mode - 1; (transform, guard interval number) of the 32 rows (their pilot spacing: preamble_dx)
PREAMBLES = tuple([(0, g) for g in range(1, 8)] + [(1, g) for g in range(1, 12)]
                  + [(2, g) for g in (1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 10, 11, 12)])


@lru_cache(maxsize=1)
def tables() -> dict:
    return json.loads((Path(__file__).with_name("tables.json")).read_text())


def min_time_ms(index: int) -> tuple[float, float] | None:
    """The span the next frame of the same version starts in, ms, from the 5-bit index of bootstrap symbol 1: at least the
    indexed time and less than the next entry's (A/321); None for the index that says nothing."""
    t = tables()["min_time_ms"]
    return (float(t[index]), float(t[index + 1]) if index + 1 < len(t) else math.inf) if index < len(t) else None


def lfsr(seed: int, taps: tuple, top: int, n: int) -> np.ndarray:
    """n output bits of a Fibonacci register shifted right: bit 0 out, the parity of `taps` in at bit `top`."""
    out, r = np.zeros(n, dtype=np.uint8), seed
    for i in range(n):
        out[i] = r & 1
        fb = 0
        for t in taps:
            fb ^= r >> t & 1
        r = r >> 1 | fb << top
    return out


@lru_cache(maxsize=1)
def pilot_signs() -> np.ndarray:
    """(27649,) +-1 of the pilots by carrier: x^13 + x^4 + x^3 + x + 1, register 1 1011 at every symbol."""
    s = 1.0 - 2.0 * lfsr(0x1B, (0, 1, 3, 4), 12, 27649)
    s.setflags(write=False)
    return s


@lru_cache(maxsize=1)
def scrambler() -> np.ndarray:
    """(6312 x 8,) bits of the L1 scrambler: the randomiser of A/53 (register 0x018F, polynomial 0xD31C), eight taps a step."""
    r, out = 0x18F, []
    for _ in range(6312):
        out += [r >> k & 1 for k in (2, 3, 4, 5, 9, 12, 13, 15)]
        r = r >> 1 ^ (0xD31C if r & 1 else 0)
    b = np.array(out, dtype=np.uint8)
    b.setflags(write=False)
    return b


@lru_cache(maxsize=1)
def bch_generator() -> np.ndarray:
    """(169,) coefficients of the 12-error-correcting BCH code of the short frames, lowest power first."""
    g = np.array([1], dtype=np.int64)
    for p in tables()["bch_short"]:
        g = np.convolve(g, p) & 1
    return g[: int(np.nonzero(g)[0].max()) + 1].astype(np.uint8)


@lru_cache(maxsize=16)
def interleaver(fft: int, n_cells: int, symbol: int = 0) -> np.ndarray:
    """The frequency interleaver of symbol `symbol` of a frame: (n_cells,) h with sent[i] = cells[h[i]].
    fft: 0, 1, 2 for 8K, 16K, 32K. The offset register steps once every two symbols."""
    deg = (12, 13, 14)[fft]
    taps = ((0, 1, 4, 6), (0, 1, 4, 5, 9, 11), (0, 1, 2, 12))[fft]
    taps2 = ((0, 1, 4, 5, 9, 11), (0, 1, 2, 12), (0, 1))[fft]
    perm = tables()["fi_perm"][FFT_NAMES[fft]][symbol % 2]
    n = 2 << deg
    off = n - 1
    for _ in range(symbol // 2):
        fb = sum(off >> t & 1 for t in taps2) & 1
        off = off >> 1 | fb << deg
    addr = np.zeros(n, dtype=np.int64)
    r = 0
    for j in range(2, n):
        if j == 2:
            r = 1
        else:
            fb = sum(r >> t & 1 for t in taps) & 1
            r = r >> 1 | fb << (deg - 1)
        addr[j] = r
    a = np.zeros(n, dtype=np.int64)
    for i, p in enumerate(perm):
        a |= (addr >> i & 1) << p
    a = (a + (np.arange(n) % 2) * (n // 2)) ^ off
    h = a[a < n_cells]
    if fft == 2 and symbol % 2 == 0:                     # 32K: even symbols use the inverse of the odd ones' permutation
        inv = np.empty_like(h)
        inv[h] = np.arange(len(h))
        h = inv
    h.setflags(write=False)
    return h


def constellation(points) -> np.ndarray:
    """All 2^m points of a non-uniform constellation from the quarter the standard lists: the first bit is the sign of Q,
    the second that of I."""
    q = np.array([complex(a, b) for a, b in points])
    return np.concatenate([q, -np.conj(q), np.conj(q), -q])
