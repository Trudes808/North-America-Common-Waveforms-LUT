"""What the test transmitters of the aircraft links share: OFDM symbols drawn from their carriers (wave 3J). They write sample files for the tests; nothing here talks to a radio."""
from __future__ import annotations

import numpy as np


def ofdm(values: np.ndarray, half: int, n: int, prefix: int) -> np.ndarray:
    """One symbol: `values` on the carriers -half..half (2 half + 1 of them), prefix in front."""
    X = np.zeros(n, dtype=complex)
    k = np.arange(-half, half + 1)
    X[k % n] = values
    x = np.fft.ifft(X) * n / np.sqrt(2 * half)
    return np.concatenate([x[n - prefix:], x])


def qam(rng, count: int, order: int = 4) -> np.ndarray:
    m = int(round(order ** 0.5))
    a = np.arange(m) * 2 - m + 1
    s = np.sqrt(2 * np.mean(a ** 2))
    return (rng.choice(a, count) + 1j * rng.choice(a, count)) / s


def chu(root: int, length: int) -> np.ndarray:
    """Zadoff-Chu on all carriers, the middle one empty; the phase by running sums (not the receiver's formula)."""
    step = np.exp(-2j * np.pi * root * np.arange(length) / length)
    z = np.concatenate([[1.0], np.cumprod(step[1:])])
    z[length // 2] = 0
    return z


def data(rng, half: int, order: int = 4, dc: float = 0.25) -> np.ndarray:
    v = qam(rng, 2 * half + 1, order)
    v[half] = dc
    return v
