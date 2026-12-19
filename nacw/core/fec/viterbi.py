"""Viterbi decoding: binary convolutional codes (terminated or tail-biting) and any finite-state trellis.

    cc = ConvCode(7, (0o133, 0o171, 0o165))        # LTE BCH / PBCH (TS 36.212 5.1.3.1), rate 1/3, tail-biting
    coded = cc.encode(bits, tail_biting=True)        # (3 * len(bits),) uint8, output streams interleaved per step
    bits, metric = cc.decode(soft, tail_biting=True) # soft: + for a 1, - for a 0 (e.g. 1 - 2 * llr sign); 0 = erasure

Generator convention: the octal generator read MSB first gives the taps on (current input, previous input, ...,
input K-1 steps back), the usual 133 / 171 convention (srsRAN's {0x6D, 0x4F, 0x57} are the same taps bit-reversed).
The tail-biting decoder runs the trellis over three copies of the received block, starting from equal metrics,
and keeps the decisions of the middle copy (wrap-around Viterbi).

    path, cost = viterbi_fsm(cost, next_state, start=0)   # any trellis: cost (T, S, U), next_state (S, U)

`viterbi_fsm` minimises the summed branch cost of an input sequence through a finite-state machine (the P25 rate-1/2
and rate-3/4 trellis codes: state = previous input symbol). Host NumPy, vectorised over states.
"""
from __future__ import annotations

import numpy as np


class ConvCode:
    def __init__(self, K: int, gens: tuple[int, ...]):
        self.K = int(K)
        self.n = len(gens)
        self.S = 1 << (self.K - 1)
        self.gens = tuple(int(g) for g in gens)
        S, K = self.S, self.K
        s = np.arange(S)
        self.next_state = np.stack([(u << (K - 2)) | (s >> 1) for u in (0, 1)], axis=1)          # (S, 2)
        out = np.zeros((S, 2, self.n), dtype=np.uint8)
        for u in (0, 1):
            reg = (u << (K - 1)) | s
            for i, g in enumerate(self.gens):
                out[:, u, i] = np.array([bin(int(r) & g).count("1") & 1 for r in reg], dtype=np.uint8)
        self.out = out                                                                         # (S, 2, n)
        # predecessors of every state: s' = (u << (K-2)) | (s >> 1)  =>  u = s' >> (K-2), s = ((s' << 1) & mask) | b
        sp = np.arange(S)
        self.pred_u = sp >> (K - 2)
        self.pred_s = np.stack([((sp << 1) & (S - 1)) | b for b in (0, 1)], axis=1)          # (S, 2)

    def encode(self, bits, tail_biting: bool = True) -> np.ndarray:
        b = np.asarray(bits, dtype=np.int64)
        K = self.K
        if tail_biting:
            st = 0
            for j in range(1, K):                                   # state = last K-1 inputs, most recent at the MSB
                st |= int(b[-j]) << (K - 1 - j)
        else:
            st = 0
            b = np.concatenate([b, np.zeros(K - 1, dtype=np.int64)])
        out = np.zeros((len(b), self.n), dtype=np.uint8)
        for t, u in enumerate(b):
            out[t] = self.out[st, u]
            st = self.next_state[st, u]
        return out.reshape(-1)

    def _forward(self, soft2d: np.ndarray, start_metrics: np.ndarray):
        """soft2d (T, n). Returns (decisions (T, S) chosen predecessor index 0/1, final metrics (S,))."""
        T = soft2d.shape[0]
        sign = 2.0 * self.out.astype(np.float64) - 1.0                                         # (S, 2, n)
        bm = np.einsum("sun,tn->tsu", sign, soft2d)                                            # (T, S, 2)
        pm = start_metrics.astype(np.float64).copy()
        dec = np.zeros((T, self.S), dtype=np.uint8)
        ps, pu = self.pred_s, self.pred_u
        for t in range(T):
            cand = pm[ps] + bm[t, ps, pu[:, None]]                                             # (S', 2)
            ch = np.argmax(cand, axis=1)
            dec[t] = ch
            pm = cand[np.arange(self.S), ch]
            pm -= pm.max()
        return dec, pm

    def _traceback(self, dec: np.ndarray, end_state: int) -> tuple[np.ndarray, int]:
        T = dec.shape[0]
        bits = np.zeros(T, dtype=np.uint8)
        s = int(end_state)
        for t in range(T - 1, -1, -1):
            bits[t] = self.pred_u[s]
            s = int(self.pred_s[s, dec[t, s]])
        return bits, s

    def decode(self, soft, tail_biting: bool = True) -> tuple[np.ndarray, float]:
        """soft (T * n,): positive = 1. Returns (decoded bits (T,) or (T - K + 1,) when terminated, path metric
        normalised by the number of coded bits: 1.0 = every coded bit agrees with full confidence)."""
        x = np.asarray(soft, dtype=np.float64).reshape(-1, self.n)
        T = x.shape[0]
        if tail_biting:
            ext = np.concatenate([x, x, x], axis=0)
            dec, pm = self._forward(ext, np.zeros(self.S))
            bits3, _ = self._traceback(dec, int(np.argmax(pm)))
            bits = bits3[T: 2 * T]
            coded = self.encode(bits, tail_biting=True)
        else:
            start = np.full(self.S, -1e18)
            start[0] = 0.0
            dec, pm = self._forward(x, start)
            bits_all, _ = self._traceback(dec, 0)
            bits = bits_all[: T - self.K + 1]
            coded = self.encode(bits, tail_biting=False)
        flat = x.reshape(-1)
        metric = float(np.sum((2.0 * coded - 1.0) * flat) / max(np.sum(np.abs(flat)), 1e-12))
        return bits, metric


def viterbi_fsm(cost, next_state, start: int | None = 0, end: int | None = None) -> tuple[np.ndarray, float]:
    """Minimum-cost input sequence through a finite-state machine. cost (T, S, U): cost of input u from state s at
    step t; next_state (S, U). start=None lets the path begin in any state; end fixes the final state.
    Returns (inputs (T,) int64, total cost)."""
    c = np.asarray(cost, dtype=np.float64)
    ns = np.asarray(next_state, dtype=np.int64)
    T, S, U = c.shape
    pm = np.zeros(S) if start is None else np.where(np.arange(S) == int(start), 0.0, np.inf)
    back_s = np.zeros((T, S), dtype=np.int64)
    back_u = np.zeros((T, S), dtype=np.int64)
    for t in range(T):
        new = np.full(S, np.inf)
        bs = np.zeros(S, dtype=np.int64)
        bu = np.zeros(S, dtype=np.int64)
        tot = pm[:, None] + c[t]                                         # (S, U)
        for u in range(U):
            tgt = ns[:, u]
            for s in range(S):                                           # S and U are tiny (4 x 4, 8 x 8)
                v = tot[s, u]
                if v < new[tgt[s]]:
                    new[tgt[s]], bs[tgt[s]], bu[tgt[s]] = v, s, u
        pm, back_s[t], back_u[t] = new, bs, bu
    s = int(np.argmin(pm)) if end is None else int(end)
    total = float(pm[s])
    out = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        out[t] = back_u[t, s]
        s = int(back_s[t, s])
    return out, total
