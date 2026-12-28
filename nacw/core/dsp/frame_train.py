"""A 2-level FSK carrier that sends frames of one fixed length back to back, each opened by the same short sync word (the control channels of trunked radio), NumPy or CuPy.

    f, f_off = discriminator(iq, fs, rate, sps, pre_cut, post_cut)      the frequency (Hz) at rate x sps samples/s about the carrier removed
    locks, n = search(f, sps, frame)                                    one lock per stretch of `frame.stretch` frames: the bit phase, the place in the frame and the polarity at which the
                                                                        sync words of the stretch have the fewest wrong bits; n = everything it was chosen from
    log10_bound(errors, frames, sync bits, n)                           n V(m b, e) / 2^(m b), m the frames that differ from one another

A sync word of 8 bits proves nothing once; at its fixed spacing in m frames it is a pattern of 8 m bits. That holds for independent bits only: a signal that repeats itself at the frame
length shows one chance match again in every frame. So only DISTINCT frames count, those whose bits after the sync differ in at least `frame.differ` places from every frame counted before
them: a rule that does not look at the sync bits, so the count of wrong ones stays binomial under the null. A lock must also be good on average (`frame.max_err` wrong bits a frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from .fsk import fsk_front_end, phases_soft


@dataclass(frozen=True)
class Frame:
    length: int                 # bits from one sync word to the next
    sync: tuple                 # the bits of the word that count, first on the air first
    max_err: float              # of them wrong a frame, on average over the distinct frames
    differ: int                 # bits two frames differ in to be counted as two
    stretch: int                # frames one lock spans at most (the clocks drift by far less than a bit over it)
    lead: int = 0               # bits of the frame before `sync` (bit synchronisation: never counted)

    @property
    def body(self) -> int:      # first bit after the sync word, from the sync's own first bit
        return len(self.sync)


def discriminator(iq, fs: float, rate: float, sps: int, pre_cut: float, post_cut: float):
    fe = fsk_front_end(iq, fs, rate * sps, pre_cut=pre_cut, smooth_s=2e-3, min_len_s=0.05, post_cut=post_cut, dc="none")
    return fe.f, float(fe.f_off)


def _sum_errors(bits, sync, n_frames: int, length: int):
    """(P, n_frames, length): wrong bits of `sync` at every place of every frame."""
    xp = xp_of(bits)
    w = n_frames * length
    out = xp.zeros((bits.shape[0], w), dtype=xp.int16)
    for j, b in enumerate(sync):
        out += bits[:, j: j + w] != bool(b)
    return out.reshape(bits.shape[0], n_frames, length)


def distinct(body: np.ndarray, differ: int) -> np.ndarray:
    """Which rows of (K, n) 0/1 differ in at least `differ` places from every row kept before them."""
    keep: list[int] = []
    for i in range(len(body)):
        if not keep or int((body[keep] != body[i]).sum(axis=1).min()) >= differ:
            keep.append(i)
    out = np.zeros(len(body), dtype=bool)
    out[keep] = True
    return out


def log10_bound(errors: int, frames: int, bits: int, n: float) -> float:
    if frames < 1:
        return 0.0
    m = frames * bits
    e = min(int(errors), m)
    lg = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) for i in range(e + 1)]
    mx = max(lg)
    ball = mx + math.log(sum(math.exp(x - mx) for x in lg))
    return min(0.0, math.log10(max(n, 1.0)) + (ball - m * math.log(2)) / math.log(10))


def search(f, sps: int, fr: Frame, step: int = 1) -> tuple[list[dict], float]:
    """Every phase (step samples apart), place and polarity, per stretch. A lock holds its frames as host arrays: `soft` (K, length) from the sync's first bit, upright (> 0 is a 1),
    `t` (K,) the samples they begin at, `err` (K,), `new` (K,) whether each is counted; `dc` the frequency removed, `dev` the mean deviation."""
    xp = xp_of(f)
    if int(f.shape[-1]) < sps * (2 * fr.length + len(fr.sync)):
        return [], 1.0
    whole = (int(f.shape[-1]) // sps - 1 - len(fr.sync)) // fr.length
    if whole < 2:
        return [], 1.0
    c = max(1, int(round(whole / fr.stretch)))
    k = whole // c
    q = xp.percentile(f[: c * k * fr.length * sps].reshape(c, -1).astype(xp.float32), xp.asarray([8.0, 92.0]), axis=1)      # the two levels of each stretch
    dc = 0.5 * (q[0] + q[1])
    soft = phases_soft(f, sps, step)                                                                                         # (P, bits)
    P = int(soft.shape[0])
    level = xp.repeat(dc, k * fr.length).astype(soft.dtype)
    n_bits = min(int(soft.shape[1]), c * k * fr.length + len(fr.sync))
    level = xp.concatenate([level, xp.full(len(fr.sync), level[-1], dtype=soft.dtype)])[:n_bits]
    soft = soft[:, :n_bits] - level[None, :]
    err = _sum_errors(soft > 0, fr.sync, c * k, fr.length)                                                                   # (P, frames, places)
    tot = err.reshape(P, c, k, fr.length).sum(axis=2)
    eye = xp.abs(soft[:, : c * k * fr.length]).reshape(P, c, -1).mean(axis=2)
    eye = 0.9 * eye / xp.maximum(eye.max(axis=0, keepdims=True), 1e-9)                                                       # of equal phases the one with the widest eye
    both = xp.stack([tot, k * len(fr.sync) - tot], axis=0) - eye[None, :, :, None]                                           # (2, P, c, places)
    best = to_host(both.transpose(2, 0, 1, 3).reshape(c, -1).argmin(axis=1))
    dc = to_host(dc)
    n = 2.0 * P * fr.length * c
    out = []
    for i, b in enumerate(best):
        pol, ph, at = np.unravel_index(int(b), (2, P, fr.length))
        a = i * k * fr.length + int(at)
        m = min(k, (n_bits - a) // fr.length)
        if m < 1:
            continue
        s = to_host(soft[ph, a: a + m * fr.length]).astype(np.float64).reshape(m, fr.length) * (-1 if pol else 1)
        e = ((s[:, : len(fr.sync)] > 0) != np.array(fr.sync, dtype=bool)).sum(axis=1)
        new = distinct((s[:, fr.body:] > 0).astype(np.uint8), fr.differ)
        out.append({"soft": s, "err": e, "new": new, "t": (a + np.arange(m) * fr.length) * sps + int(ph) * step, "inverted": bool(pol), "dc": float(dc[i]), "dev": float(np.abs(s).mean()),
                    "log10_pfa": bound(e[new], fr, n)})
    return out, n


def bound(err, fr: Frame, n: float) -> float:
    """log10 of the chance of a lock with these wrong bits in its distinct frames, 0 where it is not good enough to be looked at."""
    m = len(err)
    e = int(np.sum(err))
    return 0.0 if m < 2 or e > fr.max_err * m else log10_bound(e, m, len(fr.sync), n)
