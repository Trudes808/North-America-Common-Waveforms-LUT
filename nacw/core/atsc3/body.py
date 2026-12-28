"""The OFDM body of an ATSC 3.0 frame without its bootstrap (A/322): the cyclic prefix at the lengths the standard allows.

A symbol is Tu = 8192, 16384 or 32768 samples at 6.912 MSps (1.185, 2.370, 4.741 ms) behind a guard interval of 192 to 4864 samples, a
copy of its end. No other signal of a television channel has these: LTE, NR and Wi-Fi symbols are 3 to 67 us, HD Radio's 2.9 ms.

search(x, fs): the channel's 5.8 MHz, whitened as in bootstrap.py, at 6.912 MSps; up to PIECES stretches of 0.1 s (a frame's bootstrap moves the symbol
grid, so a stretch is one hypothesis). For each of the 30 pairs (Tu, guard interval) and each start of the symbol grid, the products y(n) y*(n + Tu)
over the prefix of every symbol of the stretch. Two tests, and the weaker one is the bound:
  noise      the mean product over the prefixes less that over the rest of the symbols, against its spread: exp(-e). A signal that repeats after Tu
             everywhere (noise of that period, a carrier line) has the same mean in both and gains nothing.
  symbols    the direction of the sum of each symbol's prefix, turned at random where there is no common prefix: exp(-|sum r|^2 / sum |r|^2). One
             loud burst is one symbol and counts as one.
A stretch's chance is the weaker one times the grid starts tried; stretches of one pair multiply (they share no sample), and the pairs and the
choice of stretches (2^PIECES) are counted.

Both tests take the products of different samples, and the sums of different symbols, for independent. A signal that comes back is not like that: noise repeated every 10 ms shows a stretch of
80 symbols ten times the same chance sums, both figures are ten times what they should be, and the next stretch holds the same chance again. So a figure that would verify is held against what the
same signal gives where no prefix can be (without_prefix): the same symbol grid and guard interval, every start, at LAGS other distances up to 0.4 ms from Tu.
  size       exp(-e) is right for a figure whose mean is 1. The mean over all those places is measured, and the figure divided by it (never multiplied). The mean at Tu itself, at the starts more
             than a guard interval from the one found, is taken too: a frame period that divides Tu makes a signal repeat there and at no other distance, but at every start.
  tail       the largest figure of all those places may not lie above what an exponential of mean 1 gives; if it does, the figure is divided again by what is over.
  stretches  the largest figure at each of the other distances, stretch against stretch: stretches that hold the same signal agree on it. With r the mean correlation of K
             stretches, their sum counts as K / (1 + (K - 1) r) of them.
For noise, and for a station, all three are 1 within a few per cent.

Two conditions outside the number. A station sends without a gap and its sum of thousands of carriers is noise-like, so half of a stretch's samples hold at least STEADY of the mean
power (0.69 for noise and for OFDM). And the channel holds something but one narrow signal: the median step of its spectrum stands for at least FAINT of the power. A
narrow signal without noise leaks 2e-9 to 5e-9 of its power into the rest of the channel through the ends of the transform, and what whitening then brings up repeats with it.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host, xp_of
from ..dsp.elsewhere import away_from, lags, own_figure
from .bootstrap import whitened
from .tables import FFTS, FS, GUARDS

PIECE_S = 0.1
PIECES = 4
BAND_HZ = 5.8e6
PAIRS = tuple((f, g) for f, top in ((0, 7), (1, 11), (2, 12)) for g in range(1, top + 1))
STEP = 32                                       # grid starts tried, samples
MIN_SYMBOLS = 6
FAINT = 1e-7
ECHO = 512                                       # samples: 74 us
DOUBT = 1.0                                      # log10: a figure below this is held against the places without a prefix
STEADY = 0.35                                    # least median over mean of a stretch's sample power


# distances from Tu, samples; away from those at which pilots every 3 to 128 carriers repeat
LAGS = lags(64, 40, 2600, avoid=(8192 / 128, 8192 / 96))


def _figures(z, pw, lag: int, G: int, P: int, J: int, xp):
    """(noise, symbols, sum of r, d, starts, sum of products, sum of |r|^2): both tests of every stretch (R, size) at every start of a grid of J symbols of P samples, for a prefix of G samples `lag` before its copy."""
    p = z[:, :-lag] * xp.conj(z[:, lag:])
    L = p.shape[1]
    c = xp.concatenate([xp.zeros((len(z), 1)), xp.cumsum(p.astype(xp.complex128), axis=1)], axis=1)
    v = (xp.abs(p).astype(xp.float64) ** 2).mean(axis=1)                           # spread of one product
    return _of_sums(c, v, pw, lag, G, P, J, L, xp)


def _of_sums(c, v, pw, lag, G, P, J, L, xp):
    o = xp.arange(0, min(P, L - G - (J - 1) * P), STEP)
    i = o[None, :] + P * xp.arange(J)[:, None]                                      # (J, O) first samples of the prefixes
    s = c[:, i + G] - c[:, i]                                                       # (R, J, O)
    # equal weight to the symbols: each sum over the energies of its two stretches
    e = xp.sqrt(xp.maximum((pw[:, i + G] - pw[:, i]) * (pw[:, i + G + lag] - pw[:, i + lag]), 1e-30))
    r = s / e
    inside = s.sum(axis=1)
    rest = c[:, -1:] - inside
    d = inside / (J * G) - rest / (L - J * G)
    noise = xp.abs(d) ** 2 / xp.maximum(v[:, None] * (1.0 / (J * G) + 1.0 / (L - J * G)), 1e-30) * BAND_HZ / FS
    m = r.sum(axis=1)
    return noise, xp.abs(m) ** 2 / xp.maximum((xp.abs(r) ** 2).sum(axis=1), 1e-30), m, d, o, inside, (xp.abs(r) ** 2).sum(axis=1)


def without_prefix(z, pw, Tu: int, G: int, J: int, at) -> dict:
    """What one signal's stretches (K, size) give at LAGS instead of Tu, and at Tu away from the starts `at` (K,) that were found: {"noise", "symbols" ((K,) means of the two figures, at least 1),
    "tail" (at least 1), "alike" (0 .. 1)}."""
    xp = xp_of(z)
    P = Tu + G
    sums, tops = [], []
    for q in LAGS:
        j = min(J, (z.shape[1] - Tu - q - G) // P)
        noise, sym = _figures(z, pw, Tu + q, G, P, j, xp)[:2]
        sums.append(xp.stack([noise.mean(axis=1), sym.mean(axis=1)]))
        tops.append((noise, sym))
    mean = xp.maximum(xp.median(xp.stack(sums), axis=0), 1.0)                       # (2, K): the usual distance (a few are those of a station's pilots)
    # at Tu itself, more than a guard interval and an echo from the prefix found
    p = z[:, :-Tu] * xp.conj(z[:, Tu:])
    v = xp.maximum((xp.abs(p).astype(xp.float64) ** 2).mean(axis=1, keepdims=True), 1e-30)
    _, _, turned, _, o, inside, spread = _figures(z, pw, Tu, G, P, J, xp)
    away, n = away_from(o, xp.asarray(at), G + ECHO, P), (P - 2.0 * (G + ECHO)) / G
    for i, (s, w) in enumerate(((inside, v * J * G * FS / BAND_HZ), (turned, spread))):
        mean[i] = xp.maximum(mean[i], own_figure(s, w, away, n)[1])
    top = to_host(xp.stack([xp.minimum(a / mean[0][:, None], b / mean[1][:, None]).max(axis=1) for a, b in tops])).astype(np.float64)      # (lags, K)
    K = z.shape[0]
    alike = 0.0
    if K > 1:
        t = np.argsort(np.argsort(top, axis=0, kind="stable"), axis=0, kind="stable") - 0.5 * (len(top) - 1)      # ranks: a few distances with a large figure do not make two stretches alike
        n = np.sqrt((t ** 2).sum(axis=0))
        R = (t.T @ t) / np.maximum(np.outer(n, n), 1e-30)
        alike = float(np.clip((R.sum() - np.trace(R)) / (K * (K - 1)), 0.0, 1.0))
    expect = math.log(P * len(LAGS) * K)
    mean = to_host(mean)
    return {"noise": mean[0], "symbols": mean[1], "tail": max(1.0, float(top.max()) / expect), "alike": alike}


def search(x, fs: float) -> list[dict]:
    """Every row of (B, N): {"log10_p" (whole bound), "fft", "guard" (numbers), "coherence", "symbols", "spans" (s), "span_log10",
    "log10_noise", "log10_symbols", "log10_hyp", "cfo_hz"} of the best pair, or {"log10_p": 0.0} when the cut is too short."""
    xp = xp_of(x)
    y, rate, part = whitened(x, fs, BAND_HZ, FS, background=True)
    B, n = y.shape
    size = min(n, int(PIECE_S * FS))
    if size < MIN_SYMBOLS * (FFTS[0] + GUARDS[0]) + FFTS[0]:
        return [{"log10_p": 0.0, "log10_hyp": 0.0} for _ in range(B)]
    count = max(1, min(PIECES, n // size))
    firsts = [int(v) for v in np.linspace(0, n - size, count)]
    z = xp.stack([y[:, a: a + size] for a in firsts], axis=1).reshape(B * count, size)
    zero = xp.zeros((B * count, 1))
    z2 = xp.abs(z).astype(xp.float64) ** 2
    steady = xp.median(z2[:, ::7], axis=1) >= STEADY * z2.mean(axis=1)
    steady &= xp.repeat(part >= FAINT, count)
    pw = xp.concatenate([zero, xp.cumsum(z2, axis=1)], axis=1)
    got = []
    for f, Tu in enumerate(FFTS):
        if size < Tu + MIN_SYMBOLS * (Tu + GUARDS[0]):
            continue
        p = z[:, :-Tu] * xp.conj(z[:, Tu:])
        L = p.shape[1]
        c = xp.concatenate([zero, xp.cumsum(p.astype(xp.complex128), axis=1)], axis=1)
        v = (xp.abs(p).astype(xp.float64) ** 2).mean(axis=1)                       # spread of one product
        for g in [q for a, q in PAIRS if a == f]:
            G = GUARDS[g - 1]
            P = Tu + G
            J = (L - G) // P
            if J < MIN_SYMBOLS:
                continue
            noise, sym, m, d, o, _, _ = _of_sums(c, v, pw, Tu, G, P, J, L, xp)
            w = xp.where(steady[:, None], xp.minimum(noise, sym), 0.0)
            k = xp.argmax(w, axis=1)
            a = xp.arange(len(k))
            got.append((f, g, J, xp.stack([w[a, k], noise[a, k], sym[a, k], o[k].astype(xp.float64), xp.abs(m[a, k]) / J, -xp.angle(d[a, k])], axis=1)))
    if not got:
        return [{"log10_p": 0.0, "log10_hyp": 0.0} for _ in range(B)]
    h = to_host(xp.stack([q[3] for q in got])).reshape(len(got), B, count, 6)
    starts = np.array([math.log(FFTS[f] + GUARDS[g - 1]) for f, g, _, _ in got])
    hyp = math.log10(len(got) * 2.0 ** count)
    gain = np.maximum(h[:, :, :, 0] - starts[:, None, None], 0.0)                  # (pairs, B, stretches), natural units
    out = []
    for b in range(B):
        q = int(np.argmax(gain[:, b].sum(axis=1)))
        own = gain[q, b]
        held = None
        if own.sum() / math.log(10) - hyp > DOUBT:
            f, g, J, _ = got[q]
            rows = slice(b * count, (b + 1) * count)
            held = without_prefix(z[rows], pw[rows], FFTS[f], GUARDS[g - 1], J, h[q, b, :, 3])
            both = np.minimum(h[q, b, :, 1] / held["noise"], h[q, b, :, 2] / held["symbols"]) / held["tail"]
            own = np.where(h[q, b, :, 0] > 0, np.maximum(both - starts[q], 0.0), 0.0) / (1.0 + (count - 1) * held["alike"])
        c1 = int(np.argmax(h[q, b, :, 0]))
        f, g, J, _ = got[q]
        w, noise, sym, o, coh, ang = h[q, b, c1]
        P = FFTS[f] + GUARDS[g - 1]
        used = [c for c in range(count) if own[c] > 0] or [c1]
        t0 = [(firsts[c] + h[q, b, c, 3]) / rate for c in used]
        out.append({"log10_p": min(0.0, float(-own.sum() / math.log(10) + hyp)), "log10_hyp": hyp, "log10_pieces": [round(float(-v / math.log(10)), 2) for v in own],
                    "log10_noise": float(-noise / math.log(10)), "log10_symbols": float(-sym / math.log(10)), "fft": f, "guard": g, "coherence": float(coh),
                    "symbols": int(J), "spans": [(float(t), float(t + J * P / rate)) for t in t0], "span_log10": [float(-own[c] / math.log(10)) for c in used],
                    "cfo_hz": float(ang) / (2 * math.pi * FFTS[f] / FS),
                    "dependent": None if held is None else {"noise": round(float(held["noise"].max()), 2), "symbols": round(float(held["symbols"].max()), 2), "tail": round(held["tail"], 2), "alike": round(held["alike"], 2)}})
    return out
