"""Systematic Hamming-type block codes defined by their parity equations, with single-error syndrome decoding.

A code is the list of data indices each parity bit sums: word = d[0..k-1] + p[0..r-1]. The codes below are the
equations of MMDVMHost Hamming.cpp (G4KLX), which implements ETSI TS 102 361-1 Annex B and TIA-102.BAAA:

    H15113_2   Hamming(15,11,3)  DMR BPTC(196,96) rows
    H1393      Hamming(13,9,3)   DMR BPTC(196,96) columns
    H16114     Hamming(16,11,4)  DMR embedded LC (variable-length BPTC)
    H17123     Hamming(17,12,3)  DMR rate-1 data / misc
    H1063      Hamming(10,6,3)   P25 LDU1 / LDU2 hex-bit protection
    H15113_1   Hamming(15,11,3)  the other (15,11) form (DMR / NXDN tools)

Words are 0/1 sequences (lists or uint8 arrays). `decode` corrects one error when the syndrome matches a single
column, otherwise reports the word as uncorrectable. Batched forms (`syndromes_batch`) take (..., n) arrays on
NumPy or CuPy through nacw.core.fec.gf2.
"""
from __future__ import annotations

import math

import numpy as np

from .gf2 import syndromes


class HammingCode:
    def __init__(self, n: int, k: int, parity: list[list[int]], name: str = ""):
        self.n, self.k, self.r = int(n), int(k), int(n) - int(k)
        if len(parity) != self.r:
            raise ValueError("one equation per parity bit")
        self.parity = [list(p) for p in parity]
        self.name = name
        H = np.zeros((self.r, self.n), dtype=np.uint8)            # parity-check matrix: H word^T = 0
        for j, eq in enumerate(self.parity):
            for i in eq:
                H[j, i] = 1
            H[j, self.k + j] = 1
        self.H = H
        cols = {}
        for i in range(self.n):
            s = int("".join(str(int(b)) for b in H[:, i]), 2)
            cols.setdefault(s, i)
        self._col = cols                                           # syndrome -> position of a single error

    def encode(self, data) -> np.ndarray:
        d = np.asarray(data, dtype=np.uint8)[: self.k]
        p = np.array([int(np.bitwise_xor.reduce(d[eq])) if eq else 0 for eq in self.parity], dtype=np.uint8)
        return np.concatenate([d, p])

    def syndrome(self, word) -> int:
        w = np.asarray(word, dtype=np.uint8)[: self.n]
        s = (self.H.astype(np.int64) @ w.astype(np.int64)) % 2
        return int("".join(str(int(b)) for b in s), 2)

    def decode(self, word) -> tuple[np.ndarray | None, int]:
        """(corrected word, errors corrected 0 / 1) or (None, -1) when the syndrome is not a single column."""
        w = np.array(word, dtype=np.uint8)[: self.n].copy()
        s = self.syndrome(w)
        if s == 0:
            return w, 0
        i = self._col.get(s)
        if i is None:
            return None, -1
        w[i] ^= 1
        return w, 1

    def check(self, word) -> bool:
        return self.syndrome(word) == 0

    def syndromes_batch(self, words):
        """(..., n) 0/1 -> (..., r) syndromes (all zero = codeword), one GF(2) product on the words' backend."""
        return syndromes(words, self.H)

    def decode_bits(self, e: int) -> float:
        """Integrity bits of one word that decoded with e corrections: r - log2 sum_{i<=e} C(n, i), >= 0."""
        return max(0.0, self.r - math.log2(sum(math.comb(self.n, i) for i in range(int(e) + 1))))


H15113_1 = HammingCode(15, 11, [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 7, 8, 9], [0, 1, 4, 5, 7, 8, 10], [0, 2, 4, 6, 7, 9, 10]], "Hamming(15,11)_1")
H15113_2 = HammingCode(15, 11, [[0, 1, 2, 3, 5, 7, 8], [1, 2, 3, 4, 6, 8, 9], [2, 3, 4, 5, 7, 9, 10], [0, 1, 2, 4, 6, 7, 10]], "Hamming(15,11)_2")
H1393 = HammingCode(13, 9, [[0, 1, 3, 5, 6], [0, 1, 2, 4, 6, 7], [0, 1, 2, 3, 5, 7, 8], [0, 2, 4, 5, 8]], "Hamming(13,9)")
H1063 = HammingCode(10, 6, [[0, 1, 2, 5], [0, 1, 3, 5], [0, 2, 3, 4], [1, 2, 3, 4]], "Hamming(10,6)")
H16114 = HammingCode(16, 11, [[0, 1, 2, 3, 5, 7, 8], [1, 2, 3, 4, 6, 8, 9], [2, 3, 4, 5, 7, 9, 10], [0, 1, 2, 4, 6, 7, 10],
                              [0, 2, 5, 6, 8, 9, 10]], "Hamming(16,11,4)")
H17123 = HammingCode(17, 12, [[0, 1, 2, 3, 6, 7, 9], [0, 1, 2, 3, 4, 7, 8, 10], [1, 2, 3, 4, 5, 8, 9, 11], [0, 1, 4, 5, 7, 10],
                              [0, 1, 2, 5, 6, 8, 11]], "Hamming(17,12)")
