"""The outbound frame of an EDACS control channel: 288 bits in 30 ms, two messages of 40 bits, each sent three times with the middle copy inverted.

Sources. US 5,864,762 / 5,483,670 / 4,905,302 (dotting, a Barker word, message 1, its inverse, message 1, message 2, its inverse, message 2; 40 bits = 28 + "12 bits of standard BCH code"; 30 ms),
US 4,939,746 (16 dotting + 16 Barker + 16 dotting), US 7,546,135 (288 bits at 9600 baud; the 16-bit field is five dotting bits and the 11-bit Barker word; two of three vote). The 48 bits that
follow from them, 5555 5712 5555, are the ones open receivers search for (cross-check only). The code with 12 check bits that corrects two errors in 40 is the BCH (63, 51) code shortened: its
generator is the product of the minimal polynomials of a and a^3 over GF(64), x^6 + x + 1 and x^6 + x^4 + x^2 + x + 1 (any textbook); open receivers use the same."""
from __future__ import annotations

import numpy as np

SYNC48 = np.array([int(c) for c in format(0x555557125555, "048b")], dtype=np.uint8)
FRAME, MESSAGE = 288, 40
GENERATOR = 0x1539                         # (x^6 + x + 1)(x^6 + x^4 + x^2 + x + 1)
CHECK_BITS = 12.0
MAX_VOTED = 6                              # of the 40 places of a message, how many may have one copy of three against the others


def _check_rows() -> np.ndarray:
    rows = []
    for i in range(28):
        r = 1 << (39 - i)
        for b in range(39, 11, -1):
            if r >> b & 1:
                r ^= GENERATOR << (b - 12)
        rows.append([r >> (11 - j) & 1 for j in range(12)])
    return np.array(rows, dtype=np.uint8)


CHECK = _check_rows()


def encode(m) -> np.ndarray:
    """(H, 2, 28) message bits -> (H, 288) bits on the air."""
    m = np.asarray(m, dtype=np.uint8).reshape(-1, 2, 28)
    c = np.concatenate([m, (m.astype(int) @ CHECK % 2).astype(np.uint8)], axis=2)
    return np.concatenate([np.tile(SYNC48, (len(m), 1)), np.concatenate([c, 1 - c, c], axis=2).reshape(len(m), 240)], axis=1)


def decode(bits) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, 240) bits after the sync -> per message (2 H of them): the voted 40 bits, whether its three copies agree (at most MAX_VOTED places voted), whether it then passes the BCH check as it is."""
    b = np.asarray(bits, dtype=np.uint8).reshape(-1, 3, 40).copy()
    b[:, 1] ^= 1
    s = b.sum(axis=1)
    m = (s >= 2).astype(np.uint8)
    agree = ((s == 1) | (s == 2)).sum(axis=1) <= MAX_VOTED
    ok = agree & ((m[:, :28].astype(int) @ CHECK % 2) == m[:, 28:]).all(axis=1)
    return m, agree, ok
