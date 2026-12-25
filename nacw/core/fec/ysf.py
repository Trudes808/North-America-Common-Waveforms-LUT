"""The frame information channel (FICH) of Yaesu System Fusion: 32 bits, CRC-16 (0x1021 from zero, complemented), four extended Golay words, rate-1/2 code of constraint length 5
(x^4 + x^3 + 1, x^4 + x^2 + x + 1), dibits interleaved 5 x 20 -> 100 dibits.
Sources: Yaesu, Amateur Radio Digital Standards 1.0 (2015) 3.2, 4; MMDVMHost YSFFICH.cpp, YSFConvolution.cpp."""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from . import golay
from .viterbi_batch import viterbi_batch

DIBITS = 100
PLACE = np.array([20 * (i % 5) + i // 5 for i in range(DIBITS)])      # dibit on the air of coded dibit i
GENS = (0o23, 0o35)


def crc_ok(bits: np.ndarray) -> np.ndarray:
    """(H, 48) bits: 32 of information and their check."""
    r = np.zeros(len(bits), dtype=np.int64)
    for j in range(32):
        r = ((r << 1) & 0xFFFF) ^ np.where(((r >> 15) & 1) ^ bits[:, j], 0x1021, 0)
    return (r ^ 0xFFFF) == (bits[:, 32:].astype(np.int64) << np.arange(15, -1, -1)).sum(axis=1)


def decode(sym) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bits (H, 32), check passed (H,), Golay corrections (H,)) of soft symbols (H, 100) in units of the levels +-1 / +-3."""
    xp = xp_of(sym)
    H = sym.shape[0]
    if not H:
        return np.zeros((0, 32), np.uint8), np.zeros(0, bool), np.zeros(0, int)
    v = xp.where(xp.isnan(sym), 0, sym)[:, xp.asarray(PLACE)]
    outer = xp.where(xp.isnan(sym), 0, 2 - xp.abs(sym))[:, xp.asarray(PLACE)]
    llr = xp.stack([v, outer], axis=2).reshape(H, 2 * DIBITS).astype(xp.float32)      # positive = 0: first bit the sign, second the outer level
    bits, _, _ = viterbi_batch(llr, DIBITS, end=xp.full(H, DIBITS), K=5, gens=GENS)
    b = to_host(bits)[:, :96].reshape(H, 4, 24).astype(np.int64)
    words = (b << np.arange(23, -1, -1)).sum(axis=2)
    out, ok, fixed = np.zeros((H, 48), np.uint8), np.ones(H, bool), np.zeros(H, int)
    for h in range(H):
        for k in range(4):
            c, e = golay.decode24(int(words[h, k]))
            if c is None:
                ok[h] = False
                break
            fixed[h] += e
            out[h, 12 * k: 12 * k + 12] = [(c >> (23 - j)) & 1 for j in range(12)]
    return out[:, :32], ok & crc_ok(out), fixed


FRAME = {0: "header", 1: "communication", 2: "terminator", 3: "test"}
CALL = {0: "group", 1: "radio id", 2: "reserved", 3: "individual"}
DATA = {0: "V/D mode 1", 1: "data full rate", 2: "V/D mode 2", 3: "voice full rate"}
ROUTE = {0: "direct", 1: "repeater, not busy", 2: "repeater, busy"}


def parse(b: np.ndarray) -> dict:
    """What the 32 bits say of the frame. The squelch code (a group number) is not taken out."""
    v = lambda a, n: int("".join(map(str, b[a: a + n])), 2)  # noqa: E731
    return {"frame": FRAME[v(0, 2)], "call": CALL[v(4, 2)], "number": v(10, 3), "last": v(13, 3), "narrow": bool(b[17]), "route": ROUTE.get(v(18, 3), "other"), "voip": bool(b[21]), "data": DATA[v(22, 2)]}
