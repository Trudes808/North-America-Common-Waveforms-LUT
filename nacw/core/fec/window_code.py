"""Sliding-window syndrome search for a linear (or affine) block code on 64-bit windows, on NumPy or CuPy.

A sync word that is a codeword (Bluetooth BR/EDR's access code, any BCH sync) is found blind by computing, at every
bit position of every phase row, the syndrome of the 64-bit window that starts there and looking it up in the table
of syndromes of the correctable error patterns:

    tabs = byte_tables(lin_syndrome)               # (8, 256) uint64: the syndrome map, one byte of the window at a time
    words = sliding_words(bits)                    # (..., n - 63) uint64, bit k of word i = bits[..., i + k]
    syn = window_syndromes(words, tabs) ^ offset   # affine codes: offset = the syndrome of the code's zero word
    hit, idx = lookup(syn, sorted_syndromes)       # idx into the sorted table (its error patterns / weights)

`lin_syndrome(word: int) -> int` is the linear syndrome map (Python ints, bit k = window bit k); it is evaluated
256 x 8 times on the host, once, and the tables are cached by the caller. Every step is a vectorised integer
operation (shifts, gathers, XOR, searchsorted), so a whole capture's windows are checked without a host round trip.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..backend import xp_of


def byte_tables(lin_syndrome, width: int = 64) -> np.ndarray:
    """(width / 8, 256) uint64: row j, column b = lin_syndrome(b << 8 j). The syndrome of a word is the XOR of the
    rows indexed by its bytes (linearity)."""
    nb = width // 8
    t = np.zeros((nb, 256), dtype=np.uint64)
    for j in range(nb):
        for b in range(256):
            t[j, b] = np.uint64(int(lin_syndrome(b << (8 * j))))
    return t


def error_table(lin_syndrome, max_err: int, width: int = 64, positions=None):
    """The syndromes of every error pattern of weight <= max_err (over `positions`, default all bits), sorted:
    (syndromes uint64, weights int8, patterns uint64). Raises when two patterns share a syndrome (the code cannot
    correct that many errors)."""
    pos = list(range(width)) if positions is None else list(positions)
    syn, wt, pat = [], [], []
    for e in range(max_err + 1):
        for c in combinations(pos, e):
            err = 0
            for p in c:
                err |= 1 << p
            syn.append(int(lin_syndrome(err)))
            wt.append(e)
            pat.append(err)
    s = np.array(syn, dtype=np.uint64)
    o = np.argsort(s, kind="stable")
    s, w, p = s[o], np.array(wt, dtype=np.int8)[o], np.array(pat, dtype=np.uint64)[o]
    if len(np.unique(s)) != len(s):
        raise ValueError(f"two error patterns of weight <= {max_err} share a syndrome")
    return s, w, p


def integer_xp(xp, n: int, min_elements: int = 1 << 16):
    """The namespace for an integer search over `n` window positions of data held in `xp`: CuPy when the data is on the
    host, the library's default namespace is CuPy (a GPU, NACW_BACKEND not numpy) and the search is large enough to pay
    for one transfer of the bits; else `xp`. Shifts, XORs, table gathers, searchsorted and nonzero give the same
    integers on either, so the result does not depend on where it ran."""
    if xp is not np or n < min_elements:
        return xp
    from ..backend import default_xp
    try:
        return default_xp()
    except RuntimeError:
        return np


def sliding_words(bits, width: int = 64):
    """bits (..., n) 0/1 -> (..., n - width + 1) uint64 words, bit k of word i = bits[..., i + k] (the first bit in
    time is the least significant). width a multiple of 8, at most 64."""
    xp = xp_of(bits)
    if width % 8 or not 0 < width <= 64:
        raise ValueError("width must be a multiple of 8, at most 64")
    b = bits.astype(xp.uint64)
    n = b.shape[-1]
    m8 = n - 7
    if n < width:
        return xp.zeros(b.shape[:-1] + (0,), dtype=xp.uint64)
    b8 = xp.zeros(b.shape[:-1] + (m8,), dtype=xp.uint64)
    for k in range(8):
        b8 |= b[..., k: k + m8] << xp.uint64(k)
    m = n - width + 1
    w = xp.zeros(b.shape[:-1] + (m,), dtype=xp.uint64)
    for j in range(width // 8):
        w |= b8[..., 8 * j: 8 * j + m] << xp.uint64(8 * j)
    return w


def window_syndromes(words, tables):
    """Syndromes (uint64) of the words through the byte tables of `byte_tables`."""
    xp = xp_of(words)
    t = xp.asarray(tables)
    s = xp.zeros(words.shape, dtype=xp.uint64)
    for j in range(t.shape[0]):
        s ^= t[j][((words >> xp.uint64(8 * j)) & xp.uint64(0xFF)).astype(xp.int64)]
    return s


def lookup(syn, sorted_syndromes):
    """(found bool, index into the sorted table) for every syndrome."""
    xp = xp_of(syn)
    tab = xp.asarray(sorted_syndromes)
    i = xp.minimum(xp.searchsorted(tab, syn), tab.shape[0] - 1)
    return tab[i] == syn, i


def popcount64(v: int) -> int:
    return bin(int(v)).count("1")


# ------------------------------------------------------------------------------------------ device fast paths (phase 8F1)
_SYN_KERNEL = None


def _syn_kernel():
    global _SYN_KERNEL
    if _SYN_KERNEL is None:
        import cupy as cp
        _SYN_KERNEL = cp.ElementwiseKernel(
            "raw uint8 b8, raw uint64 tab, int64 M, int64 n8, uint64 off", "uint64 syn",
            """
            long long r = i / M;
            const unsigned char* p = &b8[r * n8 + (i - r * M)];
            unsigned long long s = off;
            for (int j = 0; j < 8; j++) s ^= tab[j * 256 + p[8 * j]];
            syn = s;
            """, "nacw_window_syndromes")
    return _SYN_KERNEL


def syndromes_from_bits(bits, tables, offset: int = 0):
    """window_syndromes(sliding_words(bits), tables) ^ offset for 64-bit windows (bits (..., n) 0/1 uint8 -> (..., n - 63)
    uint64), the same integers. On CuPy without the 64-bit words: the sliding bytes of the rows (uint8, eight shifts)
    and one kernel that XORs the eight byte tables of every window; on NumPy the reference path itself."""
    from ..backend import xp_of
    xp = xp_of(bits)
    if xp is np:
        return window_syndromes(sliding_words(bits), tables) ^ np.uint64(offset)
    shape = bits.shape
    n = int(shape[-1])
    if n < 64:
        return xp.zeros(shape[:-1] + (0,), dtype=xp.uint64)
    b = bits.reshape(-1, n).astype(xp.uint8)
    n8 = n - 7
    b8 = xp.zeros((b.shape[0], n8), dtype=xp.uint8)
    for k in range(8):
        b8 |= b[:, k: k + n8] << xp.uint8(k)
    M = n - 63
    out = xp.empty((b.shape[0], M), dtype=xp.uint64)
    from ..dsp._util import device_const
    tab = device_const(("window_code_tables", hash(np.ascontiguousarray(tables).tobytes())), lambda: np.ascontiguousarray(tables))
    _syn_kernel()(xp.ascontiguousarray(b8), tab.reshape(-1), np.int64(M), np.int64(n8), np.uint64(offset), out)
    return out.reshape(shape[:-1] + (M,))


def words_at(bits, index: tuple, width: int = 64):
    """The `width`-bit sliding words (sliding_words' value: bit k = bits[..., i + k]) at the window positions `index`
    (a tuple of index arrays over bits' leading axes and the window position), on bits' backend: (H,) uint64."""
    from ..backend import xp_of
    xp = xp_of(bits)
    *lead, pos = index
    k = xp.arange(width, dtype=xp.int64)
    v = bits[tuple(a[:, None] for a in lead) + (pos[:, None] + k[None, :],)].astype(xp.uint64)
    return (v << k.astype(xp.uint64)[None, :]).sum(axis=1, dtype=xp.uint64)
