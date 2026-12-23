"""Does an FM channel carry another station's programme? (phase 11L review: a weak station beside a strong one)

A find on an FM channel within `emitters.FM_SKIRT_HZ` of a station `emitters.FM_SKIRT_DB` stronger may be that station heard in its
skirts, or a weak station of its own; the level tells nothing (92.9, 93.3 and 95.9 MHz in the FM recordings of November 2026 lie
400 kHz from stations 10 to 23 dB stronger and are stations). What tells them apart is the programme: both channels are cut from
the same window and demodulated, and their audio (300 Hz to 8 kHz) is correlated near zero lag. A skirt carries the strong
station's audio, however distorted; another station does not.

`programme_correlation` returns the largest normalised correlation within MAX_LAG_S. Two unrelated programmes give a value that
falls with the window, so `verdict` judges it against its length.

Calibrated on four recordings of one site (24.576 and 50 MSps, two days; twelve stations). Largest value of 66 pairs of unrelated
stations over all windows of 0.25 / 0.5 / 1.0 s: 0.18 / 0.12 / 0.07 (99th percentile at worst 0.13 / 0.10 / 0.07). 200 kHz beside
the strongest station: at least 0.14 / 0.18 / 0.35. The stations 400 kHz beside a stronger one: at most 0.06 / 0.04 / 0.03. Beside weaker
stations a skirt sinks into noise and reads like an unrelated programme: this test only answers for skirts strong enough to be heard."""
from __future__ import annotations

import math

import numpy as np

from ..core.backend import xp_of

AUDIO_HZ = (300.0, 8000.0)
PASS_HZ, STOP_HZ = 100e3, 128e3           # the channel filter before the discriminator: the neighbour 200 kHz away stays out
MAX_LAG_S = 1e-3                          # both channels come through one receiver: no delay between them


def _fft(xp):
    if xp is np:
        from scipy import fft
        return fft
    import cupyx.scipy.fft as fft          # cupy.fft pays a refused nvmath start-up on every call here
    return fft


def _audio(X, fs: float):
    """(rows, K) complex: the audio band of the demodulated rows of X (rows, N) at fs, each row of unit energy, and the bin width."""
    xp = xp_of(X)
    F = _fft(xp)
    n = int(X.shape[-1])
    f = xp.abs(xp.asarray(np.fft.fftfreq(n, 1 / fs).astype(np.float32)))
    w = xp.clip((STOP_HZ - f) / (STOP_HZ - PASS_HZ), 0.0, 1.0)
    y = F.ifft(F.fft(X, axis=-1) * (0.5 - 0.5 * xp.cos(math.pi * w)).astype(xp.float32), axis=-1)
    b = xp.angle(y[:, 1:] * xp.conj(y[:, :-1])).astype(xp.float32)
    B = F.rfft(b, axis=-1)
    df = fs / (n - 1)
    A = B[:, int(math.ceil(AUDIO_HZ[0] / df)): int(AUDIO_HZ[1] / df) + 1]
    return A / xp.maximum(xp.sqrt((xp.abs(A) ** 2).sum(axis=-1, keepdims=True)), 1e-30), df


def programme_correlation(X, fs: float, pairs: list[tuple[int, int]]) -> list[float]:
    """For each (i, j) of `pairs`: the largest |normalised audio correlation| of rows i and j of X within MAX_LAG_S, 0 to 1. X: (rows, N)
    complex baseband, every row cut from the same window at the same rate, NumPy or CuPy; one read back for all pairs."""
    if not pairs:
        return []
    xp = xp_of(X)
    A, df = _audio(X, fs)
    i, j = (xp.asarray(np.array(v)) for v in zip(*pairs))
    C = A[i] * xp.conj(A[j])
    m = 4 * int(C.shape[-1])                                       # lags of 1 / (m df), about 30 us
    k = max(1, int(MAX_LAG_S * m * df))
    lag = xp.arange(-k, k + 1)
    ph = xp.exp(2j * math.pi * math.ceil(AUDIO_HZ[0] / df) * lag / m)      # the band starts at 300 Hz, not at bin 0
    z = _fft(xp).ifft(C, n=m, axis=-1)[:, lag % m] * m * ph
    out = xp.abs(xp.real(z)).max(axis=-1)
    return [float(v) for v in (out if xp is np else out.get())]


SAME_AT, SAME_EXP = 0.20, 0.7             # another station's programme at or above SAME_AT x (0.25 s / window) ^ SAME_EXP: 0.20, 0.12, 0.08
OWN_AT, OWN_EXP = 0.10, 0.5               # a programme of its own below OWN_AT x (0.25 s / window) ^ OWN_EXP: 0.10, 0.07, 0.05


def verdict(corr: float, window_s: float, last: bool) -> str:
    """"same" (the channel carries the other station's programme), "own", or "unclear" between the two limits: worth a longer window.
    With no longer window to come (`last`) only "same" is held against a channel."""
    r = 0.25 / max(window_s, 1e-3)
    if corr >= SAME_AT * r ** SAME_EXP:
        return "same" if last or corr >= 1.5 * SAME_AT * r ** SAME_EXP else "unclear"
    return "own" if last or corr < OWN_AT * r ** OWN_EXP else "unclear"
