"""The two 16200-bit LDPC codes of the L1 signalling (A/322: rate 3/15 of structure A, rate 6/15 of structure B).

`code(k)` gives the parity check matrix as index arrays, k = 3240 or 6480 information bits; `decode` runs the sum-product
algorithm on a batch of soft words, NumPy or CuPy, and says which words fulfil every parity check. A decoder answers something
to any input: its output proves nothing until the 32-bit check of the L1 block passes (l1.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import xp_of
from .tables import tables

N = 16200
LLR_MAX = 25.0


@dataclass(frozen=True)
class Code:
    k: int                          # information bits
    checks: np.ndarray              # (M, d) variables of each check, N where a row is shorter
    groups: tuple                   # ((variables,), (n, dv) their edges as flat positions in `checks`) by variable degree


def _edges(k: int):
    """(check, variable) of every one of the parity check matrix."""
    M = N - k
    ci, vi = [], []
    t = tables()
    m = np.arange(360)
    if k == 3240:                                             # structure A: 1080 checks of an inner accumulator, 11880 behind them
        a = t["ldpc_3_15_type_a"]
        m1, q1, q2 = a["m1"], a["q1"], a["q2"]
        for r, row in enumerate(t["ldpc_3_15"]):              # nine rows of information groups, three of the inner parity bits
            for x in row:
                ci.append((x + m * q1) % m1 if x < m1 else m1 + (x - m1 + m * q2) % (M - m1))
                vi.append(360 * r + m)
        j = np.arange(m1)
        p = k + 360 * (j % q1) + j // q1
        ci += [j, j[1:]]
        vi += [p, p[:-1]]
        j = np.arange(M - m1)
        ci.append(m1 + j)
        vi.append(k + m1 + 360 * (j % q2) + j // q2)
    else:                                                     # structure B: one accumulator over all checks
        q = M // 360
        for r, row in enumerate(t["ldpc_6_15"]):
            for x in row:
                ci.append((x + m * q) % M)
                vi.append(360 * r + m)
        j = np.arange(M)
        p = k + 360 * (j % q) + j // q
        ci += [j, j[1:]]
        vi += [p, p[:-1]]
    return np.concatenate(ci), np.concatenate(vi)


@lru_cache(maxsize=2)
def code(k: int) -> Code:
    ci, vi = _edges(k)
    o = np.lexsort((vi, ci))
    ci, vi = ci[o], vi[o]
    M = N - k
    deg = np.bincount(ci, minlength=M)
    first = np.concatenate([[0], np.cumsum(deg)[:-1]])
    slot = np.arange(len(ci)) - first[ci]
    checks = np.full((M, int(deg.max())), N, dtype=np.int32)
    checks[ci, slot] = vi
    flat = ci * checks.shape[1] + slot
    o = np.argsort(vi, kind="stable")
    dv = np.bincount(vi, minlength=N)
    start = np.concatenate([[0], np.cumsum(dv)[:-1]])
    groups = []
    for d in np.unique(dv):
        v = np.nonzero(dv == d)[0]
        groups.append((v, flat[o][start[v][:, None] + np.arange(d)[None, :]]))
    return Code(k, checks, tuple(groups))


@lru_cache(maxsize=4)
def _on(k: int, xp):
    c = code(k)
    return xp.asarray(c.checks), [(xp.asarray(v), xp.asarray(e)) for v, e in c.groups]


def syndrome_free(bits, k: int):
    """(B,) True where the (B, 16200) hard words fulfil every parity check."""
    xp = xp_of(bits)
    chk, _ = _on(k, xp)
    b = xp.concatenate([bits.astype(xp.uint8), xp.zeros((bits.shape[0], 1), dtype=xp.uint8)], axis=1)
    return ((b[:, chk].sum(axis=2) & 1) == 0).all(axis=1)


def decode(llr, k: int, iterations: int = 50):
    """Sum-product decoding of (B, 16200) log-likelihood ratios (positive: bit 0). Returns (bits (B, k) uint8, ok (B,) all
    checks fulfilled, iterations run). A word that is done keeps the bits it was done with."""
    xp = xp_of(llr)
    chk, groups = _on(k, xp)
    B, (M, d) = llr.shape[0], chk.shape
    L0 = xp.clip(xp.concatenate([llr, xp.full((B, 1), LLR_MAX, dtype=xp.float32)], axis=1).astype(xp.float32), -LLR_MAX, LLR_MAX)
    pad = chk == N
    c2v = xp.zeros((B, M, d), dtype=xp.float32)
    post = L0
    bits = xp.zeros((B, k), dtype=xp.uint8)
    done = xp.zeros(B, dtype=bool)
    it = 0
    for it in range(1, iterations + 1):
        v2c = xp.clip(post[:, chk] - c2v, -LLR_MAX, LLR_MAX)
        # phi(x) = -log tanh(x / 2) turns the product of tanh over the other edges into a sum
        a = xp.maximum(xp.abs(v2c), 1e-6)
        phi = xp.where(pad, 0.0, -xp.log(xp.tanh(0.5 * a)))
        neg = (v2c < 0) & ~pad
        s = xp.maximum(phi.sum(axis=2, keepdims=True) - phi, 1e-9)
        mag = -xp.log(xp.tanh(0.5 * s))
        odd = (neg.sum(axis=2, keepdims=True) - neg) & 1
        c2v = xp.where(pad, 0.0, xp.where(odd == 1, -mag, mag)).astype(xp.float32)
        flat = c2v.reshape(B, -1)
        post = L0.copy()
        for v, e in groups:
            post[:, v] += flat[:, e].sum(axis=2)
        hard = (post < 0).astype(xp.uint8)
        ok = ((hard[:, chk].sum(axis=2) & 1) == 0).all(axis=1)
        bits = xp.where(done[:, None], bits, hard[:, :k])
        done = done | ok
        if bool(done.all()):
            break
    return bits, done, it


def encode(info) -> np.ndarray:
    """(B, k) information bits -> (B, 16200) code words, host (the receiver needs it for how a change of the block moves the word)."""
    info = np.atleast_2d(np.asarray(info, dtype=np.uint8))
    k = info.shape[1]
    ci, vi = _edges(k)
    M = N - k
    m1 = tables()["ldpc_3_15_type_a"]["m1"] if k == 3240 else M
    out = np.zeros((len(info), N), dtype=np.uint8)
    out[:, :k] = info

    def sums(sel):
        s = np.zeros((len(info), M), dtype=np.uint8)
        np.bitwise_xor.at(s, (slice(None), ci[sel]), out[:, vi[sel]])
        return s
    s = sums(vi < k)
    if k == 3240:
        q1, q2 = tables()["ldpc_3_15_type_a"]["q1"], tables()["ldpc_3_15_type_a"]["q2"]
        j = np.arange(m1)
        out[:, k + 360 * (j % q1) + j // q1] = np.bitwise_xor.accumulate(s[:, :m1], axis=1)
        s = sums((vi < k + m1) & (ci >= m1))
        j = np.arange(M - m1)
        out[:, k + m1 + 360 * (j % q2) + j // q2] = s[:, m1:]
    else:
        q = M // 360
        j = np.arange(M)
        out[:, k + 360 * (j % q) + j // q] = np.bitwise_xor.accumulate(s, axis=1)
    return out
