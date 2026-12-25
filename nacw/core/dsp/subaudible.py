"""Sub-audible signalling under FM voice: a CTCSS tone, or the repeated 23-bit Golay word of a digital coded squelch (DCS).

Both are measured parameters of a channel, never its proof. What they are worth against chance:
  * a tone: a steady line in 60 to 260 Hz falls within TONE_TOL of one of the 51 tones in one case of five; that is worth 2 bits. (Its strength against noise is another matter: line_db.)
  * a code: 23 bits that repeat. The 104 codes in either polarity and at any of the 23 places in the word are 4,784 of the 2^23 words, 10.8 bits, less
    log2 4 for the timing tried: 9 bits, however often the word comes back; the repeats show that it is steady, not that it is a code.

Sources: the tones of the catalogue record `ctcss`; ETSI TS 103 236 table 2 and TIA-603 (DCS word: nine code bits, least significant first, then 0 0 1, then eleven parity
bits of the Golay code 0xAE3, 134.4 bit/s); the code list is the 83 standard codes and the 21 that radios add.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

TONES = (67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 150.0, 151.4,
         156.7, 159.8, 162.2, 165.5, 167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5, 206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1)
CODES = tuple(int(c, 8) for c in (
    "023 025 026 031 032 036 043 047 051 053 054 065 071 072 073 074 114 115 116 122 125 131 132 134 143 145 152 155 156 162 165 172 174 205 212 223 225 226 243 244 245 246 "
    "251 252 255 261 263 265 266 271 274 306 311 315 325 331 332 343 346 351 356 364 365 371 411 412 413 423 431 432 445 446 452 454 455 462 464 465 466 503 506 516 523 526 "
    "532 546 565 606 612 624 627 631 632 654 662 664 703 712 723 731 732 734 743 754").split())
DCS_BAUD, DCS_BITS, DCS_OS = 134.4, 23, 10
TONE_TOL = 0.005
TONE_DEV_HZ = (120.0, 1300.0)
TONE_DB = 14.0                        # a tone stands this far above the median of the sub-audible band
DCS_DEV_HZ = (120.0, 1300.0)
DCS_FIT = 0.75                        # share of the sub-audible energy that the repeated word explains
MIN_S = 0.35
CODE_BITS = 9.0


def dcs_word(code: int) -> np.ndarray:
    """The 23 bits of a code in the order sent."""
    d = [(code >> i) & 1 for i in range(9)] + [0, 0, 1]
    r = 0
    for b in d + [0] * 11:
        r = (r << 1) | b
        if r & 0x800:
            r ^= 0xAE3
    return np.array(d + [(r >> (10 - i)) & 1 for i in range(11)], dtype=np.uint8)


@lru_cache(maxsize=1)
def _words() -> dict:
    out: dict = {}
    for inv in (0, 1):
        for c in CODES:
            w = dcs_word(c) ^ inv
            for k in range(DCS_BITS):
                out.setdefault(int("".join(map(str, np.roll(w, k))), 2), []).append(f"{c:03o}{'I' if inv else 'N'}")
    return out


def _tone(f: np.ndarray, amp: np.ndarray, T: float) -> dict:
    band = (f >= 60) & (f <= 262)
    k = int(np.flatnonzero(band)[amp[band].argmax()])
    a, b, c = (amp[k - 1], amp[k], amp[k + 1]) if 0 < k < len(amp) - 1 else (0.0, amp[k], 0.0)
    q = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    hz = float(f[k] + q * (f[1] - f[0]))
    near = min(TONES, key=lambda t: abs(t - hz))
    far = band & (np.abs(f - hz) > 4 / T)
    db = 20 * math.log10(max(b, 1e-9) / max(float(np.median(amp[far])) if far.any() else 1e-9, 1e-9))
    ok = db >= TONE_DB and TONE_DEV_HZ[0] <= b <= TONE_DEV_HZ[1] and abs(hz - near) <= max(TONE_TOL * near, 0.15 / T)
    return {"line_hz": round(hz, 1), "line_dev_hz": round(float(b)), "line_db": round(db, 1), "ctcss_hz": near if ok else None}


def _code(x: np.ndarray, fs: float) -> dict:
    """x: the sub-audible signal of one transmission at fs, about DCS_OS samples a bit."""
    sps = fs / DCS_BAUD
    n = int(len(x) / sps) - 1
    c = np.concatenate([[0.0], np.cumsum(x)])
    best = (0.0, None, 0.0)
    for p in range(DCS_OS):
        e = (p / DCS_OS + np.arange(n + 1)) * sps
        s = np.diff(np.interp(e, np.arange(len(c)), c)) / sps
        fold = np.array([s[j::DCS_BITS].mean() for j in range(DCS_BITS)])
        fit = float((np.array([len(s[j::DCS_BITS]) for j in range(DCS_BITS)]) * fold ** 2).sum() / max(n * float((x ** 2).mean()), 1e-12))
        if fit > best[0]:
            best = (fit, fold, float(np.abs(fold).mean()))
    fit, fold, dev = best
    names = _words().get(int("".join("1" if v > 0 else "0" for v in fold), 2)) if fold is not None and n >= 2 * DCS_BITS else None
    ok = names is not None and fit >= DCS_FIT and DCS_DEV_HZ[0] <= dev <= DCS_DEV_HZ[1]
    return {"dcs_code": names[0] if ok else None, "dcs_same_word": names[1:] if ok else [], "dcs_fit": round(fit, 2), "dcs_repeats": round(n / DCS_BITS, 1)}


def subaudible(a) -> list[dict]:
    """Per stretch of nbfm.NbfmRows: the strongest line of 60 to 262 Hz (line_hz, line_dev_hz, line_db), ctcss_hz (a listed tone or None), dcs_code ("023N": octal, N as
    listed, I inverted) or None, dcs_same_word (other names of the same word), dcs_fit, dcs_repeats. Empty for a stretch shorter than MIN_S."""
    S = len(a)
    if not S:
        return []
    xp = xp_of(a.audio)
    F = fft_of(a.audio)
    N = a.audio.shape[1]
    i = xp.arange(N)[None, :]
    t0, t1 = np.ceil(a.t0 * a.fa).astype(np.int64), np.minimum(np.floor(a.t1 * a.fa).astype(np.int64), N)
    u = (i - xp.asarray(t0)[:, None]) / xp.asarray(np.maximum(t1 - t0, 1))[:, None]
    w = xp.where((u >= 0) & (u < 1), 0.5 - 0.5 * xp.cos(2 * np.pi * u), 0).astype(xp.float32)
    nf = 2 * fft_len(N, real=True)
    f = np.arange(nf // 2 + 1) * a.fa / nf
    K = int(np.searchsorted(f, 300.0))
    A = to_host(xp.abs(F.rfft(a.audio * w, nf, axis=1)[:, :K])).astype(np.float64) * 2 / np.maximum(t1 - t0, 1)[:, None] / 0.5
    D = F.rfft(a.audio, nf, axis=1)[:, :K]
    J = fft_len(int(math.ceil(DCS_OS * DCS_BAUD / (a.fa / nf))), real=True)
    J += J % 2
    low = to_host(F.irfft(D, J, axis=1) * np.float32(J / nf)).astype(np.float64)
    fl = J * a.fa / nf
    out = []
    for s in range(S):
        T = a.t1[s] - a.t0[s]
        if T < MIN_S:
            out.append({})
            continue
        r = _tone(f[:K], A[s], T)
        x = low[s, int(math.ceil((a.t0[s] + 0.02) * fl)): int((a.t1[s] - 0.02) * fl)]
        r.update(_code(x - x.mean(), fl) if r["ctcss_hz"] is None else {"dcs_code": None})
        out.append(r)
    return out
