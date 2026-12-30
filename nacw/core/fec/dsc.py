"""The characters of digital selective calling (Recommendation ITU-R M.493-16, Annex 1) and the order in which a call sends them.

    character   ten bits: seven information bits, least significant first, then the number of zeros among them in three bits, most significant first (1.1.1, Table A1-1)
    stream      a DX and an RX character in turn. A character's second copy (RX) comes five places after the first (DX), four others between them (1.2.1)
    phasing     six DX characters 125; the RX characters 111, 110 ... 104, whose last two already lie between the first characters of the call (3.2, Figure A1-1)
    call        format specifier twice, the content, one end-of-sequence character (EOS), the error-check character (ECC), and the EOS twice more as DX only (9, 10, Figure A1-1)
    check       the ECC is the sum modulo 2 of format specifier (once), content and EOS (once) (10.2)

What the checks are worth. A character of random bits passes with 1/8: 3 bits. Its second copy is the same character and gives no further ones: the two are added before anything is looked
at, one try a character. A character that comes again in the call (a filler such as 126, an unknown position) is counted once. The ECC adds 7. The content is read here and leaves this
module only as a count, never as symbols.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host

DX = 125
RX = (111, 110, 109, 108, 107, 106, 105, 104)
FORMATS = {112: "distress", 116: "all ships", 114: "group", 120: "individual", 102: "geographic area", 123: "individual, automatic service"}      # 4.1
EOS = (117, 122, 127)                                    # 9
FIRST = 6                                                # DX places taken by the phasing
MIN_CONTENT, MAX_CONTENT = 10, 40                        # characters between the format specifier and the EOS: 13 and more in Tables A1-4.1 to A1-4.10
MIN_DISTINCT = 6                                         # fewer different characters in a call: constant content, whose check says nothing


def character(symbol: int) -> np.ndarray:
    """The ten bits of a symbol 0 to 127, in the order sent."""
    v = [(symbol >> i) & 1 for i in range(7)]
    z = 7 - sum(v)
    return np.array([*v, z >> 2 & 1, z >> 1 & 1, z & 1], dtype=np.uint8)


def symbols(bits: np.ndarray) -> np.ndarray:
    """(...,) the symbols of (..., 10) bits, -1 where the count of zeros is wrong."""
    b = np.asarray(bits).astype(np.int64)
    s = (b[..., :7] << np.arange(7)).sum(axis=-1)
    z = b[..., 7] * 4 + b[..., 8] * 2 + b[..., 9]
    return np.where(z == 7 - b[..., :7].sum(axis=-1), s, -1)


@dataclass
class Call:
    """What one call says of itself. `n` characters from the format specifier (once) to the EOS, both counted; 0: no end was found."""

    n: int = 0
    places: int = 0                    # characters of the stream from the first of the phasing to the ECC's second copy
    kind: str = ""                     # FORMATS
    checked: int = 0                   # characters read whose own check holds, of `read`
    read: int = 0
    agree: int = 0                     # ... whose two copies were the same bits
    distinct: int = 0                  # different characters from the format specifier to the EOS
    ecc: bool = False                  # every character's check and the ECC hold
    same: int = field(default=0, repr=False)      # tells copies of a call apart, in memory only

    @property
    def ok(self) -> bool:
        return self.ecc and bool(self.kind) and self.distinct >= MIN_DISTINCT

    @property
    def bits(self) -> float:
        """The integrity bits of a call that passes (module docstring)."""
        return 3.0 * self.distinct + 7.0 if self.ok else 0.0


def streams(soft, first: int = 2 * FIRST) -> np.ndarray:
    """(H, C, 10) on the host, of (H, 10 (C + first)) soft bits that begin with the phasing: the characters of the call's part of the stream."""
    v = to_host(soft)
    n = v.shape[1] // 10
    return v[:, : 10 * n].reshape(v.shape[0], n, 10)[:, first:]


def read_call(stream: np.ndarray) -> Call:
    """The call behind a phasing sequence. stream (C, 10): soft bits, > 0 for a 1, 0 where nothing was received; character 0 is the first format specifier's first copy."""
    c = Call()
    C = len(stream)
    J = min((C - 5 + 1) // 2, MAX_CONTENT + 4)             # characters both of whose copies the stream has room for
    if J < 4:
        return c
    dx, rx = stream[0: 2 * J: 2], stream[5: 5 + 2 * J: 2]
    there = (dx != 0).all(axis=1) | (rx != 0).all(axis=1)      # (the carrier's edges are known to 5 ms: the last copy may lack a bit)
    J = int(np.argmin(there)) if not there.all() else J    # up to where the carrier ends
    if J < 4:
        return c
    dx, rx = dx[:J], rx[:J]
    s = symbols(dx + rx > 0)
    late = symbols(stream[0::2] > 0)                       # the first copies alone: the EOS comes twice more there
    end = next((j for j in range(2, J - 1) if s[j] in EOS and s[j] in late[j + 2: j + 4]), None)
    c.read = J if end is None else end + 2
    c.checked = int((s[: c.read] >= 0).sum())
    c.agree = int(((dx[: c.read] > 0) == (rx[: c.read] > 0)).all(axis=1).sum())
    if s[0] == s[1]:
        c.kind = FORMATS.get(int(s[0]), "")
    if end is None:
        return c
    c.n, c.places = end, 2 * FIRST + 2 * (end + 1) + 6
    info = s[1: end + 1]                                   # the format specifier once, the content, the EOS once
    c.distinct, c.same = len(set(info.tolist()) - {-1}), hash(info.tobytes())
    c.ecc = bool((s[: end + 2] >= 0).all() and MIN_CONTENT <= end - 2 <= MAX_CONTENT and np.bitwise_xor.reduce(info) == s[end + 1])
    return c


__all__ = ["Call", "DX", "EOS", "FORMATS", "RX", "character", "read_call", "streams", "symbols"]
