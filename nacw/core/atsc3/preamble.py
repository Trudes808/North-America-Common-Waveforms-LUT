"""The preamble of an ATSC 3.0 frame (A/322): from the samples behind a bootstrap to L1-Basic and L1-Detail.

The bootstrap names the preamble's transform, guard interval, pilot spacing and L1-Basic mode. Its first symbol has the least number of carriers;
every dx-th carrier is a pilot of known sign and known boost.

Channel: pilots -> delays by an inverse transform; the delays that stand out of the noise are kept (over all frames of a station together), the rest is noise.
Then equalised cells with a noise variance each, soft bits, decoder.

A station too weak for one frame: L1-Basic is the same in every frame but for two fields, the 16 bits of time_offset (in symbol-aligned frames, the start of the
frame after a whole millisecond) and lls_flag. The frame period is measured, so one unknown start (6,912 values) gives all of them, and the code is
linear: a change of the block flips known bits of the word. `combine` scores every start by the agreement of the frames' soft bits (one Walsh-Hadamard
transform per pair of frames), turns the frames onto the first and decodes the sum for the best few. Every word given to the decoder is counted.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from . import l1, ldpc
from .bootstrap import LENGTH_S, whitened
from .tables import FFT_NAMES, FFTS, FS, GUARDS, PREAMBLES, interleaver, pilot_signs, tables

MARGIN = 96
STARTS_TRIED = 4                                  # starts given to the decoder by `combine`
TIME_BITS = tuple(range(11, 27))                  # time_offset in L1-Basic, highest bit first
LLS_BIT = 4


def structure(ps: int) -> dict:
    """The preamble the bootstrap's preamble_structure names, or {} for a value without one."""
    if not 0 <= ps < 5 * len(PREAMBLES):
        return {}
    f, g = PREAMBLES[ps // 5]
    t = tables()
    return {"fft": f, "guard": g, "dx": t["preamble_dx"][ps // 5], "boost": 10 ** (t["preamble_boost_db"][ps // 5] / 20), "mode": ps % 5 + 1, "row": ps // 5,
            "text": f"{FFT_NAMES[f]} GI{g}_{GUARDS[g - 1]} pilots 1/{t['preamble_dx'][ps // 5]}, L1-Basic mode {ps % 5 + 1}"}


@lru_cache(maxsize=64)
def carrier_map(row: int, reduction: int):
    """(K carriers, pilot carriers, data carriers) of a preamble symbol with that carrier reduction."""
    f = PREAMBLES[row][0]
    t = tables()
    K, full = t["carriers"][f][reduction], t["carriers"][f][0]
    taken = np.zeros(K, dtype=bool)
    c = np.array(t["continual_pilots"][FFT_NAMES[f]]) - (full - K) // 2
    taken[c[(c > 0) & (c < K)]] = True
    pil = np.arange(0, K, t["preamble_dx"][row])
    taken[pil] = True
    return K, pil, np.nonzero(~taken)[0]


def symbols(x, fs: float, frames, st: dict, index: int = 0, reduction: int = 4):
    """(F, K) carriers of preamble symbol `index` behind the bootstraps frames = [(row of x, t s, cfo Hz), ...], the transform a quarter of the guard
    interval early and that delay taken out; None for the frames whose symbol leaves the cut (kept (F,) bool)."""
    import scipy.fft as sf
    xp = xp_of(x)
    if xp is not np:
        import cupyx.scipy.fft as sf                  # noqa: F811
    n, G = FFTS[st["fft"]], GUARDS[st["guard"] - 1]
    adv = G // 4
    K = tables()["carriers"][st["fft"]][reduction]
    ns = int(math.ceil((n / FS) * fs)) + 2 * MARGIN
    want = [t + LENGTH_S + (index * (n + G) + G - adv) / FS for _, t, _ in frames]
    a = [int(math.floor(t * fs)) - MARGIN for t in want]
    N = x.shape[-1]
    kept = np.array([0 <= i and i + ns - MARGIN <= N for i in a])
    use = [k for k in range(len(frames)) if kept[k]]
    if not use:
        return None, kept
    ix = xp.asarray(np.array([a[k] for k in use]))[:, None] + xp.arange(ns)[None, :]
    seg = xp.where(ix < N, x[xp.asarray(np.array([frames[k][0] for k in use]))[:, None], xp.minimum(ix, N - 1)], 0)
    cfo = np.array([frames[k][2] for k in use])
    seg = seg * xp.exp(-2j * np.pi * xp.asarray(cfo)[:, None] * xp.arange(ns)[None, :] / fs).astype(xp.complex64)
    y, rate = whitened(seg, fs, 6.4e6, FS, white=False)
    off = np.array([(want[k] - a[k] / fs) * rate for k in use])
    i0 = np.floor(off).astype(int)
    w = y[xp.arange(len(use))[:, None], xp.asarray(i0)[:, None] + xp.arange(n)[None, :]]
    Y = sf.fft(w, axis=1) / math.sqrt(n)
    k = np.arange(K) - (K - 1) // 2
    c = Y[:, xp.asarray(k % n)]
    turn = np.exp(-2j * np.pi * k[None, :] * (off - i0 - adv)[:, None] / n)           # the window's early start back out; its fraction of a sample
    return c * xp.asarray(turn.astype(np.complex64)), kept


def channel(c, st: dict, reduction: int = 4, share=None):
    """Channel (F, K) and noise variance (F,) of the carriers from the pilots. `share`: frame -> station number (host ints): the delays kept are chosen over the
    frames of a station; None: each frame by itself."""
    import scipy.fft as sf
    xp = xp_of(c)
    if xp is not np:
        import cupyx.scipy.fft as sf                  # noqa: F811
    F = c.shape[0]
    K, pil, _ = carrier_map(st["row"], reduction)
    n = FFTS[st["fft"]]
    m = len(pil)
    h = c[:, xp.asarray(pil)] * xp.asarray(pilot_signs()[pil] / st["boost"], dtype=xp.float32)
    size = 2 * m                                       # twice the pilots: a delay between two steps keeps its energy together
    d = sf.ifft(h, size, axis=1) * size / m
    G = GUARDS[st["guard"] - 1]
    span = n / st["dx"]                                # samples the delays repeat after
    delay = np.arange(size) * span / size
    delay = np.where(delay > span / 2, delay - span, delay)
    inside = xp.asarray((delay > -min(0.75 * G, 0.5 * span)) & (delay < min(1.0 * G, 0.5 * span)))
    p = xp.abs(d) ** 2
    floor = xp.median(p, axis=1) / math.log(2)
    who = np.arange(F) if share is None else np.asarray(share)
    keep = xp.zeros((F, size), dtype=bool)
    for s in np.unique(who):
        i = np.nonzero(who == s)[0]
        q = (p[i] / floor[i][:, None]).mean(axis=0) if xp is np else (p[xp.asarray(i)] / floor[xp.asarray(i)][:, None]).mean(axis=0)
        need = 1 + 3.1 / math.sqrt(len(i)) + 5.0 / len(i)               # about one false delay in 10^3 for 1 to 8 frames
        k = (q > need) & inside
        k[xp.argmax(xp.where(inside, q, 0))] = True
        k = k | xp.roll(k, 1) | xp.roll(k, -1)
        keep[xp.asarray(i)] = k[None, :]
    if share is not None:                              # frames of a station turned onto their first and averaged: the channel stands still over a second
        z = xp.where(keep, d, 0)
        for s in np.unique(who):
            i = xp.asarray(np.nonzero(who == s)[0])
            v = z[i]
            ref = v[xp.argmax((xp.abs(v) ** 2).sum(axis=1))]
            for _ in range(3):
                g = (v * xp.conj(ref)[None, :]).sum(axis=1) / xp.maximum((xp.abs(ref) ** 2).sum(), 1e-30)
                ref = (v * xp.conj(g)[:, None]).sum(axis=0) / xp.maximum((xp.abs(g) ** 2).sum(), 1e-30)
            d[i] = g[:, None] * ref[None, :]
    k = np.arange(K)
    z = xp.where(keep, d, 0)
    # back to every carrier: sum over the kept delays only
    on = to_host(keep.any(axis=0))
    ds = np.nonzero(on)[0]
    E = xp.exp(-2j * np.pi * xp.asarray(delay[ds] / n)[:, None] * xp.asarray(k)[None, :]).astype(xp.complex64)
    H = (z[:, xp.asarray(ds)] @ E) * (m / size)
    r = c[:, xp.asarray(pil)] - H[:, xp.asarray(pil)] * xp.asarray(pilot_signs()[pil] * st["boost"], dtype=xp.float32)
    nv = xp.maximum((xp.abs(r) ** 2).mean(axis=1) / max(0.2, 1 - len(ds) / size), 1e-12)
    return H, nv


def cells(c, H, nv, st: dict, index: int = 0, reduction: int = 4):
    """Data cells of a preamble symbol in the order they were filled: (F, cells) equalised and their noise variance."""
    xp = xp_of(c)
    _, _, dat = carrier_map(st["row"], reduction)
    d = xp.asarray(dat)
    h = H[:, d]
    p = xp.maximum(xp.abs(h) ** 2, 1e-12)
    e, v = c[:, d] * xp.conj(h) / p, nv[:, None] / p
    o = np.empty(len(dat), dtype=np.int64)
    o[interleaver(st["fft"], len(dat), index)] = np.arange(len(dat))
    o = xp.asarray(o)
    return e[:, o], v[:, o].astype(xp.float32)


def basic_words(e, v, st: dict):
    """(F, 16200) soft code words of L1-Basic."""
    n = len(l1.layout(False, st["mode"], l1.BASIC_BITS)[0]) // l1.BASIC_MODES[st["mode"]][4]
    return l1.word_llr(l1.soft_bits(e[:, :n], v[:, :n], False, st["mode"]), False, st["mode"], l1.BASIC_BITS), n


@lru_cache(maxsize=2)
def _moves(mode: int) -> np.ndarray:
    """(16200,) the 17 bits (time_offset, then lls_flag lowest) whose change flips each bit of the code word, as a number."""
    _, _, data, k, _ = l1.layout(False, mode, l1.BASIC_BITS)
    _, M = l1._crc_matrix(168)
    msg = np.zeros((17, l1.BASIC_BITS), dtype=np.uint8)
    for i, b in enumerate(TIME_BITS + (LLS_BIT,)):
        msg[i, b] = 1
        msg[i, 168:] = M[b]
    outer = np.concatenate([msg, (msg.astype(int) @ l1._bch_matrix(l1.BASIC_BITS).astype(int) & 1).astype(np.uint8)], axis=1)
    info = np.zeros((17, k), dtype=np.uint8)
    info[:, data] = outer
    w = ldpc.encode(info)
    return (w.astype(np.int64) << np.arange(16, -1, -1)[:, None]).sum(axis=0)


def _hadamard(a, xp):
    """Walsh-Hadamard transform of the last axis (2^17)."""
    n = a.shape[-1]
    h = 1
    s = a.shape[:-1]
    while h < n:
        b = a.reshape(s + (n // (2 * h), 2, h))
        a = xp.stack([b[..., 0, :] + b[..., 1, :], b[..., 0, :] - b[..., 1, :]], axis=-2).reshape(s + (n,))
        h *= 2
    return a


def combine(words, index, period_s: float, mode: int) -> dict:
    """L1-Basic of one station over its frames: words (F, 16200) soft, index (F,) frame numbers from the first. Returns {"ok", "bits" (the block of the first
    frame), "tried", "aligned"}."""
    xp = xp_of(words)
    F = words.shape[0]
    step = int(round(period_s * FS / 64)) * 64                               # every part of a frame is a multiple of 64 samples
    start = np.arange(6912)
    t = np.stack([(start + step * int(i)) % 6912 for i in index])            # (F, starts)
    mv = _moves(mode)
    zeros = l1.layout(False, mode, l1.BASIC_BITS)[1]
    w = words.copy()
    w[:, xp.asarray(zeros)] = 0
    pairs = [(a, b) for a in range(F) for b in range(a + 1, F)]
    G = xp.asarray(mv)
    C = xp.stack([xp.bincount(G, weights=(w[a] * w[b]).astype(xp.float64), minlength=1 << 17) for a, b in pairs])
    C = _hadamard(C, xp).reshape(len(pairs), 1 << 16, 2)
    d = xp.asarray(np.stack([t[a] ^ t[b] for a, b in pairs]))                # (pairs, starts)
    r = xp.arange(len(pairs))[:, None]
    score = to_host(C[r, d].max(axis=2).sum(axis=0))
    same = to_host(C[:, 0].max(axis=1).sum(axis=0))
    order, seen = [(float(same), np.zeros(F, dtype=np.int64))], {(0,) * F}
    for s in np.argsort(-score):                                             # starts whose offsets differ in the same bits are one trial
        key = tuple(int(v) for v in t[:, s] ^ t[0, s])
        if key not in seen:
            seen.add(key)
            order.append((float(score[s]), t[:, s] ^ t[0, s]))
        if len(order) > STARTS_TRIED:
            break
    order.sort(key=lambda v: -v[0])
    rows = []
    for _, off in order:
        acc = w[0]
        for f in range(1, F):
            m = int(off[f])
            j = 2 * m + int(C[pairs.index((0, f)), m, 1] > C[pairs.index((0, f)), m, 0])
            flip = np.bitwise_count(mv & j) & 1
            acc = acc + w[f] * xp.asarray(1 - 2 * flip.astype(np.float32))
        rows.append(acc)
    y = xp.stack(rows)
    y[:, xp.asarray(zeros)] = ldpc.LLR_MAX
    got = l1.decode_words(y, False, mode, l1.BASIC_BITS)
    hit = np.nonzero(got["crc"])[0]
    out = {"ok": False, "tried": len(rows)}
    for i in hit:
        f = l1.parse_basic(got["bits"][i])
        off = order[i][1]
        if f["frame_length_mode"] == 1 and any((f["time_offset"] + step * int(i)) % 6912 ^ f["time_offset"] != int(o) for i, o in zip(index, off)):
            continue                                                        # the frames were not turned by the offsets the block names
        return {"ok": True, "tried": len(rows), "bits": got["bits"][i], "bch": bool(got["bch"][i]), "parity": bool(got["parity"][i]), "aligned": bool(off.any())}
    return out


def detail(x, fs: float, frame, st: dict, basic: dict, first=None) -> dict:
    """L1-Detail of one frame (row, t, cfo) whose L1-Basic is known. `first`: (cells, variances) of the preamble's first symbol when at hand."""
    xp = xp_of(x)
    mode, bits, P = basic["detail_fec_type"] + 1, 8 * basic["detail_size_bytes"], basic["preamble_num_symbols"] + 1
    if mode > 7:
        return {"ok": False, "why": "reserved coding"}
    try:
        place, _, _, k, m = l1.layout(True, mode, bits)
    except ValueError as ex:
        return {"ok": False, "why": str(ex)}
    if P > 1 and basic["papr_reduction"] & 2:
        return {"ok": False, "why": "tone reservation in the preamble is not read"}
    n = len(place) // m
    skip = len(l1.layout(False, st["mode"], l1.BASIC_BITS)[0]) // l1.BASIC_MODES[st["mode"]][4]
    e, v = [], []
    if first is not None:
        e.append(first[0][skip:])
        v.append(first[1][skip:])
    for s in range(len(e), P):
        red = 4 if s == 0 else basic["preamble_reduced_carriers"]
        c, kept = symbols(x, fs, [frame], st, s, red)
        if c is None:
            return {"ok": False, "why": "the preamble leaves the cut"}
        H, nv = channel(c, st, red)
        q, u = cells(c, H, nv, st, s, red)
        e.append(q[0, skip if s == 0 else 0:])
        v.append(u[0, skip if s == 0 else 0:])
    e, v = xp.concatenate(e), xp.concatenate(v)
    if len(e) < n:
        return {"ok": False, "why": "more cells than the preamble has"}
    rows = n // P                                                           # cells dealt over the preamble symbols, then written one column after the other
    o = np.concatenate([(np.arange(rows)[:, None] * P + np.arange(P)[None, :]).T.reshape(-1), np.arange(rows * P, n)])
    u = xp.empty(n, dtype=e.dtype)
    w = xp.empty(n, dtype=v.dtype)
    u[xp.asarray(o)] = e[:n]
    w[xp.asarray(o)] = v[:n]
    got = l1.decode_words(l1.word_llr(l1.soft_bits(u[None], w[None], True, mode), True, mode, bits), True, mode, bits)
    out = {"ok": bool(got["crc"][0]), "cells": n, "bch": bool(got["bch"][0]), "parity": bool(got["parity"][0])}
    if out["ok"]:
        out["bits"] = got["bits"][0]
    return out
