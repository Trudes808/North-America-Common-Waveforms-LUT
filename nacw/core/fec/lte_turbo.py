"""The LTE turbo code (TS 36.212 5.1.3 and 5.1.4.1): encoder with rate matching, and a max-log-MAP decoder over a batch of blocks (host arrays).

    e = encode(bits, E)                  # (K,) information bits, the check included -> E bits of redundancy version 0
    bits, ok = decode(llr, K, good)      # (B, E) values, positive for 0 -> (B, K); `good(bits) -> (B,) bool` ends a block's iterations

Only the block sizes in QPP are known. The trellis is run in WINDOWS pieces side by side; a piece starts from the state metrics its neighbour ended with in the iteration before.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

QPP = {40: (3, 10), 512: (31, 64), 1024: (31, 64), 1408: (43, 88), 6144: (263, 480)}      # TS 36.212 table 5.1.3-3 (some rows)
COLUMNS = np.array([0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31])      # table 5.1.4-1


@lru_cache(maxsize=None)
def interleaver(K: int) -> np.ndarray:
    f1, f2 = QPP[K]
    i = np.arange(K, dtype=np.int64)
    return (f1 * i + f2 * i * i) % K


@lru_cache(maxsize=None)
def trellis() -> tuple[np.ndarray, np.ndarray]:
    """(next state, parity bit) [state, input]: g0 = 1 + D^2 + D^3 (feedback), g1 = 1 + D + D^3."""
    nxt, par = np.zeros((8, 2), int), np.zeros((8, 2), int)
    for s in range(8):
        d1, d2, d3 = s >> 2 & 1, s >> 1 & 1, s & 1
        for u in range(2):
            a = u ^ d2 ^ d3
            nxt[s, u], par[s, u] = a << 2 | d1 << 1 | d2, a ^ d1 ^ d3
    return nxt, par


def constituent(u) -> tuple[list, list, list]:
    """(parity, tail systematic, tail parity) of one encoder."""
    nxt, par = trellis()
    s, z = 0, []
    for b in u:
        z.append(int(par[s, b]))
        s = int(nxt[s, b])
    ts, tp = [], []
    for _ in range(3):
        b = (s >> 1 & 1) ^ (s & 1)                 # the input that makes the feedback zero
        ts.append(b)
        tp.append(int(par[s, b]))
        s = int(nxt[s, b])
    return z, ts, tp


@lru_cache(maxsize=None)
def matching(K: int, E: int) -> np.ndarray:
    """For each of E sent bits its place in the three streams (stream x (K + 4) + index), redundancy version 0, no buffer limit."""
    D = K + 4
    R = -(-D // 32)
    nd = 32 * R - D
    y = np.concatenate([np.full(nd, -1), np.arange(D)])
    v0 = y.reshape(R, 32)[:, COLUMNS].T.reshape(-1)
    k = np.arange(32 * R)
    v2 = y[(COLUMNS[k // R] + 32 * (k % R) + 1) % (32 * R)]
    w = np.concatenate([v0, np.stack([np.where(v0 < 0, -1, v0 + D), np.where(v2 < 0, -1, v2 + 2 * D)], axis=1).reshape(-1)])
    w = np.roll(w, -2 * R)
    w = w[w >= 0]
    return w[np.arange(E) % len(w)]


def encode(bits, E: int) -> np.ndarray:
    u = np.asarray(bits, dtype=int)
    K = len(u)
    z, ts, tp = constituent(u)
    z2, ts2, tp2 = constituent(u[interleaver(K)])
    d0 = list(u) + [ts[0], tp[1], ts2[0], tp2[1]]
    d1 = z + [tp[0], ts[2], tp2[0], ts2[2]]
    d2 = z2 + [ts[1], tp[2], ts2[1], tp2[2]]
    return np.array(d0 + d1 + d2)[matching(K, E)].astype(np.uint8)


WINDOWS = 22


def _siso(sys, par, tail, left, right):
    """One max-log-MAP pass. sys, par (B, K) with the a-priori values inside sys; `tail` (B, 8): metrics of the last state from the tail bits; left / right: the boundary metrics (B, W, 8) of the
    iteration before. Returns (posterior, left, right)."""
    B, K = sys.shape
    W, L = left.shape[1], K // left.shape[1]
    nxt, pbit = trellis()
    s = sys.reshape(B, W, L)
    p = par.reshape(B, W, L)
    g = np.stack([0.5 * (s[..., None] * (1 - 2 * u) + p[..., None] * (1 - 2 * pbit[:, u])) for u in (0, 1)], axis=-1)        # (B, W, L, state, input)
    prev = [np.array([[st for st in range(8) if nxt[st, u] == t][0] for t in range(8)]) for u in (0, 1)]
    A = np.zeros((L + 1, B, W, 8), dtype=np.float32)
    A[0] = left
    for t in range(L):
        a = A[t]
        x = np.maximum(a[..., prev[0]] + g[:, :, t][..., prev[0], 0], a[..., prev[1]] + g[:, :, t][..., prev[1], 1])
        A[t + 1] = x - x.max(axis=-1, keepdims=True)
    b = right.copy()
    b[:, -1] = tail
    out = np.zeros((B, W, L), dtype=np.float32)
    for t in range(L - 1, -1, -1):
        q0, q1 = g[:, :, t][..., 0] + b[..., nxt[:, 0]], g[:, :, t][..., 1] + b[..., nxt[:, 1]]
        out[:, :, t] = (A[t] + q0).max(axis=-1) - (A[t] + q1).max(axis=-1)
        b = np.maximum(q0, q1)
        b -= b.max(axis=-1, keepdims=True)
    nl, nr = left.copy(), right.copy()
    nl[:, 1:] = A[L][:, :-1]
    nr[:, :-1] = b[:, 1:]
    return out.reshape(B, K), nl, nr


def _tail(ts, tp) -> np.ndarray:
    """(B, 8) metrics of the state before the three tail bits."""
    nxt, pbit = trellis()
    m = np.full((len(ts), 8), -1e6, dtype=np.float32)
    m[:, 0] = 0
    for t in (2, 1, 0):
        q = np.full((len(ts), 8), -1e6, dtype=np.float32)
        for s in range(8):
            u = (s >> 1 & 1) ^ (s & 1)
            q[:, s] = m[:, nxt[s, u]] + 0.5 * (ts[:, t] * (1 - 2 * u) + tp[:, t] * (1 - 2 * pbit[s, u]))
        m = q
    return m


def decode(llr, K: int, good, iterations: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """(bits (B, K), ok (B,)). The systematic bits as received are tried first; `good` is asked once per iteration."""
    llr = np.atleast_2d(np.asarray(llr, dtype=np.float32))
    B, E = llr.shape
    D = K + 4
    d = np.zeros((B, 3 * D), dtype=np.float32)
    idx = matching(K, E)
    np.add.at(d.T, idx, llr.T)
    d /= np.maximum(np.abs(d).mean(axis=1, keepdims=True), 1e-12)
    d0, d1, d2 = d[:, :D], d[:, D: 2 * D], d[:, 2 * D:]
    bits = (d0[:, :K] < 0).astype(np.uint8)
    ok = np.asarray(good(bits), dtype=bool)
    pi = interleaver(K)
    W = WINDOWS if K % WINDOWS == 0 else 1
    t1 = _tail(np.stack([d0[:, K], d2[:, K], d1[:, K + 1]], 1), np.stack([d1[:, K], d0[:, K + 1], d2[:, K + 1]], 1))
    t2 = _tail(np.stack([d0[:, K + 2], d2[:, K + 2], d1[:, K + 3]], 1), np.stack([d1[:, K + 2], d0[:, K + 3], d2[:, K + 3]], 1))
    ed = [np.zeros((B, W, 8), dtype=np.float32) for _ in range(4)]
    for i in (0, 2):
        ed[i][:, 0] = -1e6
        ed[i][:, 0, 0] = 0
    ext = np.zeros((B, K), dtype=np.float32)
    s1, s2 = d0[:, :K], d0[:, :K][:, pi]
    for _ in range(iterations):
        on = np.flatnonzero(~ok)
        if not len(on):
            break
        x = s1[on] + ext[on]
        post, ed[0][on], ed[1][on] = _siso(x, d1[on, :K], t1[on], ed[0][on], ed[1][on])
        e1 = 0.75 * (post - x)
        x = s2[on] + e1[:, pi]
        post, ed[2][on], ed[3][on] = _siso(x, d2[on, :K], t2[on], ed[2][on], ed[3][on])
        e2 = np.empty_like(ext[on])
        e2[:, pi] = 0.75 * (post - x)
        ext[on] = e2
        b = np.empty((len(on), K), dtype=np.uint8)
        b[:, pi] = post < 0
        bits[on] = b
        ok[on] = good(b)
    return bits, ok
