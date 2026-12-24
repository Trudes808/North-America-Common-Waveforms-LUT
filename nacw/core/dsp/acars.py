"""ACARS blocks in the modulation of an AM carrier (dsp/am.py): minimum-shift keying at 2400 bit/s between 1200 and 2400 Hz, on NumPy or CuPy.

    m = audio(a)                    # AmRows -> the modulation of every keyed stretch, mixed from 1800 Hz to 0 and matched-filtered
    b = blocks(m)                   # SYN SYN SOH by correlation, then the characters that follow, one Block per hit (host)

The keying (TLeconte/acarsdec msk.c, whose receiver this follows in what it assumes, not in how it works): seen from 1800 Hz a bit equal to the one before moves the
phase by +90 degrees (2400 Hz), a changed one by -90 (1200 Hz), so the sample at the k-th bit, turned back by k x 90 degrees, is the bit itself. The half-cosine
of one 600 Hz half period is the matched filter. Characters are 7 bits and odd parity, least significant bit first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of
from .am import AmRows

BAUD = 2400.0
CENTRE_HZ = 1800.0
SPB = 8                               # samples a bit, about
SYN, SOH, STX, ETX, ETB, DEL, NAK = 0x16, 0x01, 0x02, 0x03, 0x17, 0x7F, 0x15
SYNC = np.array([(c >> i) & 1 for c in (SYN, SYN, SOH) for i in range(8)], dtype=np.int8)      # all three have odd parity with a parity bit of 0
MAX_CHARS = 250                       # 13 of the header, 220 of text, the check, spare
HEADER = 13                           # mode, address (7), acknowledgement, label (2), block id, STX or ETX
RHO_MIN = 0.62                        # correlation of the 24 sync bits with the samples there: 1 without noise


@dataclass
class Audio:
    carrier: np.ndarray               # (S,) index into the AmRows
    t0: np.ndarray                    # s
    t1: np.ndarray
    y: object                         # (S, M) matched filter output
    fs: float


def audio(a: AmRows) -> Audio:
    xp = xp_of(a.z)
    car = np.array([r for r, s in enumerate(a.stretches) for _ in s], dtype=np.int64)
    if not len(car):
        return Audio(car, np.zeros(0), np.zeros(0), xp.zeros((0, 0), dtype=xp.complex64), SPB * BAUD)
    sp = np.array([s for q in a.stretches for s in q], dtype=float)
    M = a.z.shape[1]
    n = xp.arange(M)[None, :]
    on = (n >= xp.asarray(np.ceil(sp[:, 0] * a.fa))[:, None]) & (n < xp.asarray(np.floor(sp[:, 1] * a.fa))[:, None])
    x = xp.where(on, a.z.real[xp.asarray(car)] - 1.0, 0).astype(xp.float32)
    F = fft_of(x)
    nf = fft_len(M)
    X = F.fft(x, nf, axis=1)
    df = a.fa / nf
    K = fft_len(int(math.ceil(SPB * BAUD / df)))                 # output samples for the whole transform
    fs = K * df
    k0 = int(round(CENTRE_HZ / df))
    lo, hi = int(150 / df) - k0, min(int(4600 / df), nf // 2 - 1) - k0
    q = np.arange(lo, hi + 1)
    f = q * df
    # transform of the matched filter cos(2 pi 600 t), |t| < 1 / 2400 s: unit gain for the keying's amplitude
    T, w = 1 / BAUD, 2 * np.pi * f
    w0 = 2 * np.pi * 600.0
    d = w0 ** 2 - w ** 2
    H = np.where(np.abs(d) > 1e-3 * w0 ** 2, 2 * w0 * np.cos(w * T) / np.where(np.abs(d) > 1e-3 * w0 ** 2, d, 1.0), T)
    Y = xp.zeros((len(car), K), dtype=xp.complex64)
    Y[:, xp.asarray(q % K)] = X[:, xp.asarray(q + k0)] * xp.asarray((H / T).astype(np.float32))
    y = F.ifft(Y, axis=1) * (K / nf)
    # the mixer was a shift by a whole number of bins: what is left of 1800 Hz
    r = CENTRE_HZ - k0 * df
    y = y * xp.exp(-2j * np.pi * r / fs * xp.arange(K))[None, :].astype(xp.complex64)
    return Audio(car, sp[:, 0], sp[:, 1], y[:, : int(M / nf * K)], fs)


@dataclass
class Block:
    stretch: int
    t0: float                         # s, first bit of the first SYN
    t1: float                         # end of the last character read
    sync_errors: int
    chars: np.ndarray                 # as received, parity bit included, from the mode character to ETX / ETB (or as far as it goes)
    bad: int                          # of them, with even parity
    whole: bool                       # ended by ETX or ETB with two check characters behind it
    check: bytes
    rho: float


def _odd(c: np.ndarray) -> np.ndarray:
    return (np.unpackbits(c[..., None].astype(np.uint8), axis=-1).sum(axis=-1) & 1) == 1


def blocks(m: Audio, max_sync_errors: int = 2) -> tuple[list[Block], np.ndarray]:
    """(blocks, windows searched per stretch): the sync at every sample, the strongest within two characters, then the characters."""
    S = len(m.carrier)
    if not S:
        return [], np.zeros(0)
    xp = xp_of(m.y)
    spb = m.fs / BAUD
    N = m.y.shape[1]
    j = np.arange(len(SYNC))
    at = np.round(j * spb).astype(np.int64)
    turn = np.exp(-0.5j * np.pi * j) * (2 * SYNC - 1)
    L = N - int(at[-1]) - 1
    win = np.maximum((m.t1 - m.t0) * m.fs, 1)
    if L < 1:
        return [], win
    c = xp.zeros((S, L), dtype=xp.complex64)
    e = xp.zeros((S, L), dtype=xp.float32)
    for k, a in enumerate(at):
        seg = m.y[:, a: a + L]
        c += seg * np.complex64(turn[k])
        e += seg.real ** 2 + seg.imag ** 2
    e = xp.maximum(e, 1e-6 * e.max())
    rho = xp.abs(c) / xp.sqrt(len(SYNC) * e)
    s_i, p_i = xp.nonzero(rho > RHO_MIN)
    s_h, p_h, r_h = to_host(s_i), to_host(p_i), to_host(rho[s_i, p_i])
    keep = []
    order = np.lexsort((-r_h, s_h))
    last: dict = {}
    for q in order:                                                 # strongest first in every stretch
        s, p = int(s_h[q]), int(p_h[q])
        if all(abs(p - o) > 12 * spb for o in last.setdefault(s, [])):
            last[s].append(p)
            keep.append((s, p, float(r_h[q])))
        if len(keep) >= 4096:
            break
    if not keep:
        return [], win
    keep.sort()
    s_k, p_k = np.array([k[0] for k in keep]), np.array([k[1] for k in keep])
    nb = len(SYNC) + 8 * (MAX_CHARS + 3)
    pos = p_k[:, None] + np.round(np.arange(nb) * spb).astype(np.int64)[None, :]
    inside = pos < np.minimum(np.floor(m.t1[s_k] * m.fs), N)[:, None]
    ph = c[xp.asarray(s_k), xp.asarray(p_k)]
    v = m.y[xp.asarray(s_k)[:, None], xp.asarray(np.minimum(pos, N - 1))]
    v = v * xp.conj(ph / xp.abs(ph))[:, None] * xp.asarray(np.exp(-0.5j * np.pi * np.arange(nb)).astype(np.complex64))[None, :]
    bits = (to_host(v.real) > 0).astype(np.uint8)
    out = []
    for r, (s, p, rh) in enumerate(keep):
        err = int((bits[r, : len(SYNC)] != SYNC).sum())
        if err > max_sync_errors:
            continue
        n = max(int(inside[r].sum()) - len(SYNC), 0) // 8
        ch = np.packbits(bits[r, len(SYNC): len(SYNC) + 8 * n].reshape(-1, 8), axis=1, bitorder="little")[:, 0]
        odd = _odd(ch)
        end = np.flatnonzero(odd & np.isin(ch & 0x7F, (ETX, ETB)) & (np.arange(n) >= HEADER - 1))
        k = int(end[0]) + 1 if len(end) else n
        whole = bool(len(end)) and k + 2 <= n
        # past the end of the carrier there is noise: without an end the characters count up to the last that keeps parity at the rate of the first
        if not len(end):
            k = min(k, MAX_CHARS)
            while k > 0 and (~odd[:k]).sum() > k / 8:
                k -= 8
            k = max(k, 0)
        out.append(Block(s, p / m.fs, (p + (len(SYNC) + 8 * (k + (3 if whole else 0))) * spb) / m.fs, err, ch[:k], int((~odd[:k]).sum()), whole,
                         bytes(ch[k: k + 2]) if whole else b"", rh))
    return out, win


def crc(data: bytes) -> int:
    """x^16 + x^12 + x^5 + 1, least significant bit first, from 0 (acarsdec, libacars): 0 over a block and its two check characters."""
    r = 0
    for b in data:
        r ^= b
        for _ in range(8):
            r = (r >> 1) ^ (0x8408 if r & 1 else 0)
    return r


def kind(ch: np.ndarray) -> str:
    """What a block is, from the characters that do not name anybody: 'squitter' (label SQ), 'general response' (label _ DEL), 'downlink' (block id a digit) or 'uplink'."""
    c = [int(x) & 0x7F for x in ch[:HEADER]]
    if len(c) < HEADER - 1:
        return "cut off"
    label = (c[9], c[10])
    if label == (ord("S"), ord("Q")):
        return "squitter"
    if label == (ord("_"), DEL):
        return "general response"
    return "downlink" if ord("0") <= c[11] <= ord("9") else "uplink"
