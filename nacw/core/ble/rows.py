"""Rows of a batched Bluetooth stage call (phase 8F1): the pieces the four Bluetooth waveforms share to run their
front ends and searches over many band cuts at once, on NumPy or CuPy, each row's result that of the row alone.

    st, en, cnt = find_segments(y, ...)            # (B, K), (B, K), (B,) on the backend (nacw.core.dsp.bursts)
    bt = BurstTable.of(st, en, cnt, n)              # one transfer: every row's bursts on the host (and flat keys)
    keep = bt.inside(row, sample, length)           # windows inside one burst of their own row (host or device)
    head = chain_heads(key, first, sep, xp)         # the greedy "a new group starts sep after the group's first" rule
    by_length(rows, X)                              # the rows of a call grouped by their valid length

Rows of one batched call have one length: a row's thresholds (burst floor percentiles), its symbol count and its
windows are those of the row alone only when no padding enters them, so the callers group rows by length (as ATSC's
verify_rows does) and run one batch per length.

`chain_heads` replaces the host loops that kept one hit per packet (`find_sync`'s grouping, the cross-pattern dedupe
of LE advertising, the merge of an LE packet's preamble matches): the elements of a sorted segment that the greedy
walk visits are the chain from the segment's first element through next(i) = the first j with x[j] >= x[i] + sep,
found for every segment at once by pointer doubling (log2 steps, no read back on the device).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of


# ------------------------------------------------------------------------------------------ bursts of many rows
@dataclass
class BurstTable:
    """Every row's bursts [start, end) (samples at the front end's rate) on the host: per row arrays (`start[b]`,
    `end[b]`) and the flat row-major arrays (`row`, `s`, `e`) the segment reductions take."""
    start: list
    end: list
    row: np.ndarray
    s: np.ndarray
    e: np.ndarray
    n: int

    @classmethod
    def of(cls, st, en, cnt, n: int) -> "BurstTable":
        """From find_segments' padded (B, K) tables: one transfer (count, starts, ends) for every row."""
        xp = xp_of(st)
        B = int(cnt.reshape(-1).shape[0])
        K = int(st.shape[-1])
        se = to_host(xp.concatenate([xp.asarray(cnt).reshape(-1).astype(xp.int64), st.reshape(-1).astype(xp.int64),
                                     en.reshape(-1).astype(xp.int64)]))
        c = se[:B]
        S = se[B: B + B * K].reshape(B, K)
        E = se[B + B * K:].reshape(B, K)
        start = [S[b, : int(c[b])].astype(np.int64) for b in range(B)]
        end = [E[b, : int(c[b])].astype(np.int64) for b in range(B)]
        row = np.concatenate([np.full(len(s), b, dtype=np.int64) for b, s in enumerate(start)]) if B else np.zeros(0, np.int64)
        return cls(start, end, row, np.concatenate(start) if B else np.zeros(0, np.int64),
                   np.concatenate(end) if B else np.zeros(0, np.int64), int(n))

    def keys(self):
        """Flat burst starts / ends as row * (n + 1) + sample (sorted: rows in order, bursts in order in a row)."""
        base = self.row * (self.n + 1)
        return base + self.s, base + self.e

    def inside(self, row, sample, length: int, xp=np):
        """True where the window [sample, sample + length) of row `row` lies inside one burst of that row (the
        rule of nacw.core.dsp.fsk.in_bursts, every row at once); host or device index arrays."""
        ks, ke = self.keys()
        if ks.shape[0] == 0:
            return xp.zeros(row.shape, dtype=bool)
        ks, ke = xp.asarray(ks), xp.asarray(ke)
        key = row * (self.n + 1) + sample
        i = xp.searchsorted(ks, key, side="right") - 1
        ok = i >= 0
        i = xp.maximum(i, 0)
        return ok & (key + int(length) <= ke[i])

    def burst_end(self, row, sample, xp=np):
        """The end of the burst of row `row` that starts at or before `sample` (the bursts' searchsorted rule of the
        single-row receivers: `end[searchsorted(start, sample, 'right') - 1]`); -1 where the row has none before."""
        ks, ke = self.keys()
        if ks.shape[0] == 0:
            return xp.full(row.shape, -1, dtype=xp.int64)
        ks, ke = xp.asarray(ks), xp.asarray(ke)
        key = row * (self.n + 1) + sample
        i = xp.searchsorted(ks, key, side="right") - 1
        rb = xp.asarray(self.row)[xp.maximum(i, 0)]
        ok = (i >= 0) & (rb == row)
        return xp.where(ok, ke[xp.maximum(i, 0)] - row * (self.n + 1), -1)


# ------------------------------------------------------------------------------------------ the greedy chain
def chain_heads(x, first, sep: int, xp=None):
    """x (H,) int64 sorted inside each segment; first (H,) bool marks each segment's first element (segments
    contiguous). Returns (H,) bool: the elements a walk visits that starts at each segment's first element and goes
    on to the first element of the same segment at least `sep` beyond the current one, i.e. the heads of the groups
    of the rule `for j in order: if sample[j] - sample[head] >= sep: new group` (and of `keep j when it is at least
    sep after the last kept`). Pointer doubling: ceil(log2 H) + 1 steps of gathers and scatters, no read back."""
    xp = xp or xp_of(x)
    H = int(x.shape[0])
    if H == 0:
        return xp.zeros(0, dtype=bool)
    x = x.astype(xp.int64)
    seg = xp.cumsum(first.astype(xp.int64)) - 1
    key = seg * (1 << 40) + x                           # segments apart (x + sep < 2^40: samples of one record)
    nxt = xp.searchsorted(key, key + int(sep), side="left")
    # the segment of nxt must be this one: compare its segment index (sentinel H past the end)
    nseg = xp.concatenate([seg, xp.asarray([-1], dtype=xp.int64)])[xp.minimum(nxt, H)]
    P = xp.concatenate([xp.where((nxt < H) & (nseg == seg), nxt, H), xp.asarray([H], dtype=xp.int64)])
    on = xp.concatenate([first.astype(bool), xp.zeros(1, dtype=bool)])
    for _ in range(int(np.ceil(np.log2(H + 1))) + 1):
        tgt = xp.where(on, P, H)
        on[tgt] = True
        P = P[P]
    return on[:H]


def group_ids(head, xp=None):
    """(H,) int64: the index of each element's group (the number of heads up to and including it, minus one)."""
    xp = xp or xp_of(head)
    return xp.cumsum(head.astype(xp.int64)) - 1


# ------------------------------------------------------------------------------------------ the per-row call
def _one_row(self, iq, fs: float, row):
    return self.verify_rows([iq], fs, [row])[0]


def _guarded_one_row():
    from ..stage_engine import guarded
    return guarded(_one_row, "verify_iq")


_ONE_ROW = None


class RowsThroughBatch:
    """Mixin for a verifier whose verify_rows keeps its results per cut (phase 8F1): `row_result`, the per-row call of
    the host engine's run_rows and of the base carrier loop (Verifier.verify), goes through verify_rows with that one
    row, so every path shares the cut cache; guarded as verify_iq is (core.stage_engine.guarded: an exception is
    counted, a device row that raises is run again on host arrays)."""

    def row_result(self, x, fs: float, row):
        global _ONE_ROW
        if _ONE_ROW is None:
            _ONE_ROW = _guarded_one_row()
        try:
            return _ONE_ROW(self, x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row)
        except Exception as ex:  # noqa: BLE001  as Verifier.row_result: one bad emission must not stop a capture (counted)
            return self.error_result(ex)


# ------------------------------------------------------------------------------------------ rows of one length
def by_length(rows: list, X) -> dict:
    """{valid length: [row indices]} in row order (StageRow.n_valid, else the row's own length)."""
    out: dict = {}
    for i, row in enumerate(rows):
        n = int(row.n_valid or len(X[i]))
        out.setdefault(n, []).append(i)
    return out


def stack_rows(X, ids: list, n: int):
    """The rows `ids` of X (an (R, N) array or a sequence of rows), each its first n samples, as one (len(ids), n) array
    on X's backend."""
    xp = xp_of(X[ids[0]])
    return xp.ascontiguousarray(xp.stack([X[i][:n] for i in ids]))


__all__ = ["BurstTable", "chain_heads", "group_ids", "by_length", "stack_rows"]
