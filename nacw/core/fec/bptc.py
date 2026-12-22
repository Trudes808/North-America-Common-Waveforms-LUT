"""DMR BPTC(196,96): the block product turbo code of every DMR data / control burst (ETSI TS 102 361-1 B.1.1).

Layout (as MMDVMHost BPTC19696.cpp, G4KLX / Ian Wraith):
  * 196 coded bits = the 98 payload bits before and the 98 after the burst centre (sync / embedded field and
    slot type excluded), in transmission order.
  * de-interleave: m[a] = raw[(a * 181) mod 196].
  * m[0] is reserved R(3); m[1 + 15 r + c] is row r (0..12), column c (0..14). Rows 0-8 are Hamming(15,11)
    (`H15113_2`) words, columns 0-14 are Hamming(13,9) (`H1393`) words (rows 9-12 the column parity).
  * the 96 data bits are m[4..11] (row 0 after R(2..0)) then columns 0-10 of rows 1-8, MSB first.

`bptc_decode(raw196)` iterates column and row single-error corrections (up to 5 passes) and returns the 96 data
bits with the number of corrections and whether every row and column check holds at the end.
"""
from __future__ import annotations

import numpy as np

from .hamming import H1393, H15113_2

_IDX = (np.arange(196) * 181) % 196                         # m[a] = raw[_IDX[a]]
_DATA_POS = np.array(list(range(4, 12)) + [p for r in range(1, 9) for p in range(1 + 15 * r, 1 + 15 * r + 11)], dtype=np.int64)
assert len(_DATA_POS) == 96


def deinterleave(raw196) -> np.ndarray:
    return np.asarray(raw196, dtype=np.uint8)[_IDX]


def interleave(m196) -> np.ndarray:
    raw = np.zeros(196, dtype=np.uint8)
    raw[_IDX] = np.asarray(m196, dtype=np.uint8)
    return raw


def bptc_encode(data96) -> np.ndarray:
    """96 data bits -> 196 transmitted bits (R bits zero)."""
    m = np.zeros(196, dtype=np.uint8)
    m[_DATA_POS] = np.asarray(data96, dtype=np.uint8)[:96]
    for r in range(9):
        p = 1 + 15 * r
        m[p: p + 15] = H15113_2.encode(m[p: p + 11])
    for c in range(15):
        pos = 1 + c + 15 * np.arange(13)
        m[pos] = H1393.encode(m[pos[:9]])
    return interleave(m)


def _checks_ok(m: np.ndarray) -> bool:
    for r in range(9):
        p = 1 + 15 * r
        if not H15113_2.check(m[p: p + 15]):
            return False
    for c in range(15):
        if not H1393.check(m[1 + c + 15 * np.arange(13)]):
            return False
    return True


def _all_checks() -> np.ndarray:
    """(96, 196): the 4 parity checks of each of the 9 rows and 15 columns on the de-interleaved bits (_checks_ok's)."""
    H = np.zeros((96, 196), dtype=np.float32)
    words = [(H15113_2, 1 + 15 * r + np.arange(15)) for r in range(9)] + [(H1393, 1 + c + 15 * np.arange(13)) for c in range(15)]
    for i, (code, pos) in enumerate(words):
        H[4 * i: 4 * i + 4, pos] = code.H
    return H


_H_ALL = _all_checks()


def bptc_decode(raw196, max_passes: int = 5) -> tuple[np.ndarray, int, bool]:
    """(96 data bits, corrections made, all row / column checks satisfied after correction)."""
    m = deinterleave(raw196).copy()
    if not np.any((_H_ALL @ m.astype(np.float32)).astype(np.int64) & 1):      # every check holds: nothing to correct
        return m[_DATA_POS].copy(), 0, True
    n_fix = 0
    for _ in range(max_passes):
        fixing = False
        for c in range(15):
            pos = 1 + c + 15 * np.arange(13)
            w, e = H1393.decode(m[pos])
            if w is not None and e:
                m[pos] = w
                n_fix += 1
                fixing = True
        for r in range(9):
            p = 1 + 15 * r
            w, e = H15113_2.decode(m[p: p + 15])
            if w is not None and e:
                m[p: p + 15] = w
                n_fix += 1
                fixing = True
        if not fixing:
            break
    return m[_DATA_POS].copy(), n_fix, _checks_ok(m)
