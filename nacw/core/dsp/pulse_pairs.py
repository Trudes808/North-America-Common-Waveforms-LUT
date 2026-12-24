"""Shaped pulses and their pairs on a navigation channel (DME), for many rows at once on NumPy or CuPy.

    P = shaped_pulses(X, fs)                   # one Pulses per row, on the host: maxima after the matched filter for the DME pulse
    q = pairs(P[b], spacings)                  # pairs of equal pulses at one spacing that stand alone, and how many chance would make

ICAO Annex 10 Vol I 3.5 / Rec. ITU-R M.2013 Table 1: pulses of 3.5 +- 0.5 us between half amplitudes, in pairs 12 us apart (X), 30 us (Y replies) or
36 us (Y interrogations).

The chance count is taken from the signal itself: the same kind of pair (equal levels, both strong enough) at every other spacing of 8 to 60 us. Noise
peaks, unrelated pulses and pulse trains that have nothing to do with the wanted spacing are all in it. With none seen, one is assumed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import conv_len, fft_of

PULSE_US = 3.5
PULSE_DB = 8.0                  # a pulse stands this far above the mean noise after the matched filter ...
PAIR_DB = 13.4                  # ... and the two of a pair together this far (the sum of their powers)
EQUAL_DB = 4.0
BESIDE_US = 6.0                 # half of the shortest spacing
SEP_US = 3.0                    # a pulse is the strongest within this distance
TOL_US = 0.5                    # of a spacing: 0.25 us of the transmitter (DME/N), the rest measurement at 10 dB
LAGS_US = (8.0, 60.0)
SPACINGS_US = (12.0, 30.0, 36.0)
MAX_PULSES = 40000              # per row, the strongest


def template(fs: float) -> np.ndarray:
    """The pulse, unit energy."""
    h = int(math.ceil(1.6 * PULSE_US * 1e-6 * fs))
    t = np.arange(-h, h + 1) / fs * 1e6
    g = np.exp(-math.log(2.0) * (2 * t / PULSE_US) ** 2)
    return (g / math.sqrt(float((g ** 2).sum()))).astype(np.float32)


@dataclass
class Pulses:
    t: np.ndarray                # s, peak of the matched filter (parabola)
    p: np.ndarray                # power over the noise's mean
    width_us: np.ndarray         # full width at half amplitude of the pulse itself, from how the matched filter's output falls
    beside: np.ndarray           # mean power BESIDE_US before and after the peak, over the pulse's: near 0 for a pulse of 3.5 us, near 1 inside a longer one
    df: np.ndarray               # carrier of the pulse, Hz from the cut's centre
    sweep: np.ndarray            # Hz the carrier moves from the first half of the pulse to the second
    seconds: float
    noise: float


def shaped_pulses(X, fs: float) -> list[Pulses]:
    xp = xp_of(X)
    B, N = X.shape
    g = template(fs)
    h = len(g) // 2
    if N < 4 * len(g):
        e = np.zeros(0)
        return [Pulses(e, e, e, e, e, e, N / fs, 0.0) for _ in range(B)]
    F = fft_of(X)
    nf = conv_len(N + len(g), F)
    r = F.ifft(F.fft(X, nf, axis=1) * F.fft(xp.asarray(g), nf)[None, :], axis=1)[:, h: h + N]
    p = (r.real ** 2 + r.imag ** 2).astype(xp.float32)
    n0 = np.maximum(to_host(xp.median(p[:, :: max(1, N // 200000)], axis=1)).astype(np.float64) / math.log(2.0), 1e-30)
    s = max(1, int(round(SEP_US * 1e-6 * fs)))
    pk = p > xp.asarray((n0 * 10 ** (PULSE_DB / 10)).astype(np.float32))[:, None]
    pk[:, 1:] &= p[:, 1:] >= p[:, :-1]
    pk[:, :-1] &= p[:, :-1] > p[:, 1:]
    pk[:, : h + 1] = False
    pk[:, N - h - 1:] = False
    ix = xp.flatnonzero(pk)
    w = max(1, int(round(1.75e-6 * fs)))
    flat = p.reshape(-1)
    hit, q, df = np.zeros(0, np.int64), np.zeros((7, 0)), np.zeros(0)
    move = np.zeros(0)
    far = max(1, int(round(BESIDE_US * 1e-6 * fs)))
    if int(ix.shape[0]):
        d, rf = xp.arange(-s, s + 1), r.reshape(-1)
        v = max(1, int(round(1.0e-6 * fs)))                            # a microsecond's mean: a pulse of 3.5 us keeps its phase, the noise loses most of its band
        c = xp.concatenate([xp.zeros((B, 1), dtype=xp.complex128), xp.cumsum(X.astype(xp.complex128), axis=1)], axis=1)
        xf = xp.zeros_like(X)
        xf[:, v // 2: v // 2 + N - v + 1] = (c[:, v:] - c[:, :-v]).astype(xp.complex64)
        xf = xf.reshape(-1)
        del c
        keep, lag, half = [], [], []
        for a in range(0, int(ix.shape[0]), 1 << 19):                   # bounded memory where a channel is full of pulses
            j = ix[a: a + (1 << 19)]
            j = j[flat[j[:, None] + d[None, :]].argmax(axis=1) == s]
            z = rf[j[:, None] + d[None, s - w: s + w + 1]]
            keep.append(j), lag.append((z[:, 1:] * xp.conj(z[:, :-1])).sum(axis=1))
            z = xf[j[:, None] + d[None, s - w: s + w + 1]]
            z = z[:, 1:] * xp.conj(z[:, :-1])
            half.append(z[:, w:].sum(axis=1) * xp.conj(z[:, :w].sum(axis=1)))
        ix = xp.concatenate(keep)
        q = to_host(xp.stack([flat[ix - 1], flat[ix], flat[ix + 1], flat[ix - w], flat[ix + w], flat[xp.maximum(ix - far, 0)], flat[xp.minimum(ix + far, B * N - 1)]])).astype(np.float64)
        hit, df = to_host(ix).astype(np.int64), np.angle(to_host(xp.concatenate(lag))) * fs / (2 * math.pi)
        move = np.angle(to_host(xp.concatenate(half))) * fs / (2 * math.pi)
    out = []
    for b in range(B):
        m = np.flatnonzero(hit // N == b)
        if len(m) > MAX_PULSES:
            m = np.sort(m[np.argsort(-q[1, m])[:MAX_PULSES]])
        a0, a1, a2, lo, up, fl, fu = q[:, m]
        den = a0 - 2 * a1 + a2
        off = np.where(den < 0, 0.5 * (a0 - a2) / np.where(den < 0, den, -1.0), 0.0)
        # a Gaussian of width T leaves the filter with the width sqrt(T^2 + 3.5^2) (amplitude); the fall 1.75 us either side of the peak gives it
        ratio = np.clip(np.sqrt(np.maximum(0.5 * (lo + up) - n0[b], 1e-30) / np.maximum(a1, 1e-30)), 1e-3, 0.999)
        full = 2 * (w / fs * 1e6) * np.sqrt(math.log(2.0) / -np.log(ratio))
        out.append(Pulses((hit[m] - b * N + off) / fs, a1 / n0[b], np.sqrt(np.maximum(full ** 2 - PULSE_US ** 2, 0.01)), 0.5 * (fl + fu) / np.maximum(a1, 1e-30), df[m], move[m], N / fs, float(n0[b])))
    return out


@dataclass
class Pairs:
    i: np.ndarray                # first pulse of each pair (index into Pulses)
    j: np.ndarray
    lag_us: np.ndarray
    chance: float                # pairs expected at this spacing from what is seen at all others
    alone: float                 # share of the pairs at this spacing that have no third pulse one spacing further


def _lags(p: Pulses) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(i, j, lag in us) of every two pulses within LAGS_US that would make a pair: equal, and strong enough together."""
    t = p.t * 1e6
    lo, hi = np.searchsorted(t, t + LAGS_US[0]), np.searchsorted(t, t + LAGS_US[1], side="right")
    n = hi - lo
    i = np.repeat(np.arange(len(t)), n)
    j = np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(len(i)) if len(i) else i
    a, b = p.p[i], p.p[j]
    ok = (a + b >= 10 ** (PAIR_DB / 10)) & (np.maximum(a, b) <= np.minimum(a, b) * 10 ** (EQUAL_DB / 10))
    return i[ok], j[ok], (t[j] - t[i])[ok]


def pairs(p: Pulses, spacings=SPACINGS_US) -> dict[float, Pairs]:
    """The pairs at each of `spacings`: two equal pulses that far apart with no third one as far before the first or after the second (a pulse train
    of that interval), and what chance makes of them (module docstring)."""
    i, j, lag = _lags(p)
    near = np.min([np.abs(lag - s) for s in SPACINGS_US], axis=0) < 2 * TOL_US if len(lag) else np.zeros(0, bool)
    width = LAGS_US[1] - LAGS_US[0] - 4 * TOL_US * len(SPACINGS_US)
    chance = max(int((~near).sum()), 1) / width * 2 * TOL_US
    t, lv = p.t * 1e6, p.p
    out = {}

    def at(x, ref):
        """Is there a pulse at time x no more than 6 dB below ref?"""
        k0, k1 = np.searchsorted(t, x - TOL_US), np.searchsorted(t, x + TOL_US, side="right")
        return np.array([bool((lv[a:b] > 0.25 * r).any()) for a, b, r in zip(k0, k1, ref)], dtype=bool)
    for s in spacings:
        m = np.abs(lag - s) <= TOL_US
        a, b, g = i[m], j[m], lag[m]
        n = len(a)
        if len(a):
            alone = ~at(t[a] - s, lv[a]) & ~at(t[b] + s, lv[b])
            a, b, g = a[alone], b[alone], g[alone]
            _, k = np.unique(a, return_index=True)                       # one partner per pulse
            a, b, g = a[k], b[k], g[k]
        out[s] = Pairs(a, b, g, chance, float(alone.mean()) if n else 0.0)
    return out


# ------------------------------------------------------------------------------------------ a beacon's identification
IDENT_HZ = 1350.0               # while a dot or dash is keyed the pairs come at this rate exactly, else at random (AIM 1-1-7: 1350 Hz coded tone)
MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M",
         "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z"}


def keyed_tone(t: np.ndarray, seconds: float, hop_s: float = 0.02, win_s: float = 0.04) -> np.ndarray:
    """Per hop: do the pairs around it come at IDENT_HZ (coherence of their times with that rate above 0.7, two thirds of its pairs present)?"""
    n = max(int((seconds - win_s) / hop_s) + 1, 0)
    a = np.searchsorted(t, np.arange(n) * hop_s)
    b = np.searchsorted(t, np.arange(n) * hop_s + win_s)
    c = np.concatenate([[0], np.cumsum(np.exp(2j * np.pi * np.mod(IDENT_HZ * t, 1.0)))])
    k = np.maximum(b - a, 1)
    return (np.abs(c[b] - c[a]) / k > 0.7) & (b - a > 0.67 * IDENT_HZ * win_s)


def beacon_ident(t: np.ndarray, seconds: float, hop_s: float = 0.02) -> str:
    """The letters a beacon keys in Morse, from the times of its pairs ('' when no complete group of 2 to 4 letters is in the look: one is sent about every 30 s)."""
    on = keyed_tone(t, seconds, hop_s).astype(np.int8)
    e = np.flatnonzero(np.diff(np.concatenate([[0], on, [0]])))
    s, x = e[::2], e[1::2]
    if len(s) < 3:
        return ""
    d = (x - s) * hop_s
    cut = 0.5 * (d.min() + d.max()) if d.max() > 1.8 * d.min() else (0.25 if d.max() < 0.25 else 0.0)
    dot = float(np.median(d[d <= cut])) if (d <= cut).any() else float(d.min()) / 3
    if not 0.06 <= dot <= 0.25:
        return ""
    groups, word = [], ""
    for i in range(len(s)):
        gap = (s[i] - x[i - 1]) * hop_s if i else 0.0
        if i and gap > 6.0 * dot:                                       # another repetition of the group
            groups.append(word + " ")
            word = ""
        elif i and gap > 2.0 * dot:
            word += " "
        word += "-" if d[i] > cut else "."
    groups.append(word)
    for g in groups:
        letters = [MORSE.get(c, "") for c in g.split()]
        if 2 <= len(letters) <= 4 and all(letters):
            return "".join(letters)
    return ""
