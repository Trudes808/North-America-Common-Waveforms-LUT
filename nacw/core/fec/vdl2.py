"""VDL Mode 2 link-layer coding: scrambler, header code, interleaved Reed-Solomon blocks with untransmitted check octets, HDLC frames (host).

Constants from ETSI EN 301 841-1 (6.2) through the catalogue and szpajder/dumpvdl2 (decode.c, bitstream.c, rs.c, avlc.c), read for this package.
Bits are numbered in the order they are sent.
"""
from __future__ import annotations

import numpy as np

from .rs import GF2m, decode_bits, gf

GRAY = np.array([0, 1, 3, 2, 6, 7, 5, 4])                    # phase change k x 45 degrees -> three bits, first sent first
UNIQUE_WORD = np.array([0, 3, 2, 4, 0, 1, 6, 4, 1, 7, 2, 5, 6, 5, 7, 3])      # phase changes in units of 45 degrees
HEADER_BITS, LENGTH_BITS = 25, 17
H = np.array([[int(c) for c in r] for r in ("0000000011111111111110000", "0011111100001111111101000", "1100011100110000111100100", "1101101101010011001100010",
                                            "0110100111100101010100001")], dtype=np.uint8)
RS_N, RS_K, POLY, FCR = 255, 249, 0x187, 120
MAX_BITS = 0x3FFF                                             # dumpvdl2's limit; the standard allows 2^17


def scrambler(n: int) -> np.ndarray:
    """x^15 + x + 1 from 0x6959, started anew at the header of every burst."""
    s, out = 0x6959, np.zeros(n, dtype=np.uint8)
    for i in range(n):
        b = (s ^ (s >> 14)) & 1
        s = (s >> 1) | (b << 14)
        out[i] = b
    return out


def header(bits: np.ndarray) -> tuple[int, int]:
    """(length of the data in bits, bits corrected: 0 or 1) of the 25 descrambled header bits; (-1, 0) when it cannot be read. Only single errors are corrected."""
    b = np.asarray(bits, dtype=np.uint8).copy()
    syn = (H @ b) & 1
    fixed = 0
    if syn.any():
        k = np.flatnonzero((H == syn[:, None]).all(axis=0))
        if not len(k):
            return -1, 0
        b[k[0]] ^= 1
        fixed = 1
    if b[:3].any():
        return -1, 0
    return int((b[3:3 + LENGTH_BITS] * (1 << np.arange(LENGTH_BITS))).sum()), fixed


def check_octets(last: int) -> int:
    """Check octets sent for a last block of `last` data octets."""
    return 0 if last < 3 else 2 if last < 31 else 4 if last < 68 else 6


def layout(n_bits: int) -> tuple[int, int, int]:
    """(data octets, blocks, check octets in all) of a burst of n_bits data bits."""
    n = (n_bits + 7) // 8
    full, last = divmod(n, RS_K)
    return n, full + (last > 0), full * (RS_N - RS_K) + check_octets(last)


def _spread(n: int, rows: int, width: int) -> np.ndarray:
    """(n, 2) the (row, column) of every octet in the order sent: down the columns, the last row only as long as it is."""
    last = n - (rows - 1) * width
    return np.array([(r, c) for c in range(width) for r in range(rows) if r < rows - 1 or c < last], dtype=np.int64).reshape(-1, 2)


def _solve(f: GF2m, A: list[list[int]], y: list[int]) -> list[int] | None:
    n = len(y)
    M = [row[:] + [v] for row, v in zip(A, y)]
    for i in range(n):
        p = next((r for r in range(i, n) if M[r][i]), None)
        if p is None:
            return None
        M[i], M[p] = M[p], M[i]
        inv = f.inv(M[i][i])
        M[i] = [f.mul(inv, v) for v in M[i]]
        for r in range(n):
            if r != i and M[r][i]:
                k = M[r][i]
                M[r] = [a ^ f.mul(k, b) for a, b in zip(M[r], M[i])]
    return [M[i][n] for i in range(n)]


def decode_block(data, check) -> tuple[list[int] | None, int]:
    """One Reed-Solomon block: (data octets, octets corrected) or (None, -1). `check`: the 2, 4 or 6 check octets sent; the others are erasures, so r sent ones correct r / 2."""
    f = gf(8, POLY)
    nd, r = len(data), len(check)
    word = [int(x) for x in data] + [0] * (RS_K - nd) + [int(x) for x in check] + [0] * (6 - r)
    S = [f.poly_eval(word, f.pow_alpha(FCR + i)) for i in range(6)]
    if not any(S) and r == 6:
        return word[:nd], 0
    X = lambda pos: f.pow_alpha(RS_N - 1 - pos)  # noqa: E731
    holes = list(range(RS_K + r, RS_N))
    # syndromes freed of the erased places: T_i = sum_j g_j S_(i + e - j), g the locator of the erasures
    g = [1]
    for p in holes:
        g = [a ^ b for a, b in zip(g + [0], [0] + [f.mul(X(p), c) for c in g])]
    e = len(holes)
    T = [0] * (6 - e)
    for i in range(6 - e):
        for j in range(e + 1):
            T[i] ^= f.mul(g[j], S[i + e - j])
    places: list[int] = []
    if any(T):
        lam = None
        for v in range(1, r // 2 + 1):                        # Peterson: the smallest number of errors whose locator fits all of T
            A = [[T[i + v - 1 - j] for j in range(v)] for i in range(v)]
            c = _solve(f, A, [T[i + v] for i in range(v)])
            if c is None:
                continue
            if all(T[i + v] == _dot(f, c, [T[i + v - 1 - j] for j in range(v)]) for i in range(len(T) - v)):
                lam = [1] + c
                break
        if lam is None:
            return None, -1
        sent = list(range(nd)) + list(range(RS_K, RS_K + r))
        places = [p for p in sent if _eval_inv(f, lam, X(p)) == 0]
        if len(places) != len(lam) - 1:
            return None, -1
    allp = holes + places
    if allp:
        A = [[f.pow_alpha((FCR + i) * (RS_N - 1 - p)) for p in allp] for i in range(len(allp))]
        y = _solve(f, A, S[: len(allp)])
        if y is None:
            return None, -1
        for p, v in zip(allp, y):
            word[p] ^= v
        if any(f.poly_eval(word, f.pow_alpha(FCR + i)) for i in range(6)):
            return None, -1
    return word[:nd], len(places)


def _dot(f, a, b):
    s = 0
    for x, y in zip(a, b):
        s ^= f.mul(x, y)
    return s


def _eval_inv(f, lam, x):
    """lam(1 / x), lowest order first."""
    y, xi = 0, f.inv(x)
    for c in reversed(lam):
        y = f.mul(y, xi) ^ c
    return y


def decode_burst(bits: np.ndarray, n_bits: int) -> tuple[np.ndarray | None, float, int]:
    """(the data bits, check bits the blocks are worth net of corrections, octets corrected) from the descrambled bits behind the header; None when a block fails."""
    nd, rows, nc = layout(n_bits)
    if not nc or len(bits) < 8 * (nd + nc):
        return None, 0.0, 0
    octets = np.packbits(np.asarray(bits[: 8 * (nd + nc)], dtype=np.uint8), bitorder="little")
    last = nd - (rows - 1) * RS_K
    data = np.zeros((rows, RS_K), dtype=np.uint8)
    p = _spread(nd, rows, RS_K)
    data[p[:, 0], p[:, 1]] = octets[:nd]
    per = [6] * (rows - 1) + [check_octets(last)]
    crows = rows if per[-1] else rows - 1
    chk = np.zeros((max(crows, 1), 6), dtype=np.uint8)
    p = _spread(nc, crows, 6)
    chk[p[:, 0], p[:, 1]] = octets[nd: nd + nc]
    out, worth, fixed = [], 0.0, 0
    for r in range(rows):
        n = RS_K if r < rows - 1 else last
        if not per[r]:
            out += data[r, :n].tolist()
            continue
        d, k = decode_block(data[r, :n], chk[r, : per[r]])
        if d is None:
            return None, 0.0, 0
        out += d
        worth += decode_bits(n + per[r], n, 8, k)
        fixed += k
    return np.unpackbits(np.array(out, dtype=np.uint8), bitorder="little")[:n_bits], worth, fixed


def fcs16(data: bytes) -> int:
    """HDLC frame check, from ones: 0xF0B8 over a frame and its check."""
    r = 0xFFFF
    for b in data:
        r ^= b
        for _ in range(8):
            r = (r >> 1) ^ (0x8408 if r & 1 else 0)
    return r


def frames(bits: np.ndarray) -> list[bytes]:
    """The octets between flags, stuffing taken out; pieces that are no whole number of octets are dropped."""
    out, cur, ones, open_ = [], [], 0, False
    for b in np.asarray(bits).tolist():
        if b:
            ones += 1
            cur.append(1)
            continue
        if ones == 5:                                         # a stuffed zero
            ones = 0
            continue
        if ones == 6:                                         # a flag: its six ones and the zero before them are in cur
            body = cur[:-7]
            if open_ and body and len(body) % 8 == 0:
                out.append(np.packbits(np.array(body, dtype=np.uint8), bitorder="little").tobytes())
            cur, ones, open_ = [], 0, True
            continue
        if ones > 6:
            open_ = False
        cur.append(0)
        ones = 0
    return out


ADDRESS = {1: "aircraft", 4: "ground", 5: "ground", 7: "all"}


def frame_kind(f: bytes) -> tuple[str, str]:
    """(who to whom, frame type) of an AVLC frame, no address: ('aircraft to ground', 'I' | 'S' | 'XID' | 'U')."""
    def typ(b):
        v = sum((x >> 1) << (7 * i) for i, x in enumerate(b))
        return ADDRESS.get(int(f"{v:028b}"[::-1], 2) >> 24 & 7, "reserved")
    c = f[8]
    kind = "I" if not c & 1 else "S" if c & 3 == 1 else "XID" if (c >> 2) & 0x3B == 0x2B else "U"
    return f"{typ(f[4:8])} to {typ(f[:4])}", kind
