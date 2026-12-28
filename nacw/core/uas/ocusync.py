"""DJI OcuSync: the reference symbols of the video downlink (20 MHz) and of the hopping control uplink (1.4 MHz).

OFDM with 15 kHz carriers. A reference symbol carries a Zadoff-Chu sequence over all used carriers, the middle one left out: length 1201 in the 20 MHz downlink, 73 in the uplink.
What is public: carrier spacing, cyclic prefix, lengths, and that the reference symbols of an uplink burst of 7 symbols are the first and the last (T. Binns, "random", dji/ocusync2/README, no licence
stated; N. Schiller et al., "Drone Security and the Mysterious Case of DJI's DroneID", NDSS 2023, with the project DroneSecurity, AGPL-3.0: read, not copied). The payload of either is not public.

What was measured, on the tuning files of DroneDetect V2 (docs/dev/reports, wave 3J): the roots, which are the same in every recording of an aircraft and differ between the three aircraft, and so
between the three generations as far as one aircraft of each can say; the uplink's channels, 2 MHz apart; the downlink's centres, on even steps of 2 MHz from 2402.5 MHz.

    generation   downlink root   uplink root   uplink reference symbols
    1            193             40            symbols 0 and 5, or 0, 5 and 6, a symbol of 137 samples at 1.92 MHz
    2            822             50            symbols 0 and 5, a symbol of 133.3 samples
    3            734             26            symbols 0 and 6, a symbol of 137 samples
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..dsp.known_symbol import Bank, symbol_of
from ..seq.zc import zadoff_chu

SCS = 15e3
DL_LENGTH, UL_LENGTH = 1201, 73
DL_ROOTS = {1: 193, 2: 822, 3: 734}
UL_ROOTS = {1: 40, 2: 50, 3: 26}
UL_PARTNER = {1: (5 * 137.0, 6 * 137.0), 2: (5 * 400.0 / 3,), 3: (6 * 137.0,)}      # samples at 1.92 MHz from the first reference symbol to a later one
UL_SYMBOL = {1: 137.0, 2: 400.0 / 3, 3: 137.0}
DL_HALF = 300                          # the carriers searched: the middle 9 MHz of the 18, so that a cut of 10 MHz will do
UL_HALF = 36
UL_GUARD = 7                           # carriers looked at on each side of a hop: nothing of it is there
DL_CHANNELS_HZ = tuple(2402.5e6 + 2e6 * k for k in range(39))
UL_CHANNELS_HZ = tuple(2401.5e6 + 2e6 * k for k in range(41))


def reference(length: int, root: float, half: int, n: int) -> np.ndarray:
    """One period of a reference symbol: the carriers -half..half of the Zadoff-Chu sequence centred on the middle one, which is empty."""
    k = np.arange(-half, half + 1)
    m = k + length // 2
    v = np.exp(-1j * np.pi * root * m * (m + 1) / length) if root != int(root) else np.asarray(zadoff_chu(int(root), length))[m]
    return symbol_of(k, np.where(k == 0, 0, v), n)


@lru_cache(maxsize=None)
def downlink_bank() -> Bank:
    n = 1024
    return Bank("ocusync_dl", n * SCS, np.array([reference(DL_LENGTH, u, DL_HALF, n) for u in DL_ROOTS.values()]), tuple(DL_ROOTS), DL_HALF, offsets_hz=(-3e3, 3e3), min_rho=0.04, pre=80, post=16)


@lru_cache(maxsize=None)
def uplink_bank() -> Bank:
    n = 128
    return Bank("ocusync_ul", n * SCS, np.array([reference(UL_LENGTH, u, UL_HALF, n) for u in UL_ROOTS.values()]), tuple(UL_ROOTS), UL_HALF, offsets_hz=(-5e3, 0.0, 5e3), min_rho=0.28, pre=840, post=840, level=True, guard=UL_GUARD)


def root_error(carriers: np.ndarray, length: int, root: int, span: float = 0.6, steps: int = 49) -> float:
    """How far the root that fits a received reference symbol best lies from `root`: the sequence's phase is a parabola over the carriers, so a neighbouring family (LTE's uplink reference symbols,
    71 long) fits a little beside it. Any delay is allowed for."""
    half = len(carriers) // 2
    k = np.arange(-half, half + 1)
    best = (-1.0, 0.0)
    for d in np.linspace(-span, span, steps):
        ref = np.exp(-1j * np.pi * (root + d) * k * k / length)
        z = np.where(k == 0, 0, carriers * ref.conj())
        r = float(np.abs(np.fft.fft(z, 8 * len(k))).max())
        if r > best[0]:
            best = (r, float(d))
    return best[1]


def another_chirp(z: np.ndarray, pre: int, n: int, half: int, length: int, root: int) -> bool:
    """Whether a clean Zadoff-Chu symbol of another root lies within one symbol of the window at `pre`: then the window holds a piece of that one. The second difference of a sequence's phase over
    the carriers is the same at every carrier whatever the delay, so no root is searched for."""
    at = np.arange(max(pre - n, 0), min(pre + n, len(z) - n) + 1, max(n // 16, 1))
    if not len(at):
        return False
    X = np.fft.fft(np.lib.stride_tricks.sliding_window_view(z, n)[at], axis=1)
    s = []
    for Y in (X[:, n - half:], X[:, 1: half + 1]):
        d = Y[:, 1:] * Y[:, :-1].conj()
        q = d[:, 1:] * d[:, :-1].conj()
        s.append(q / np.maximum(np.abs(q), 1e-30))
    m = np.concatenate(s, axis=1).mean(axis=1)
    i = int(np.abs(m).argmax())
    off = (np.angle(m[i]) / (2 * np.pi) + root / length + 0.5) % 1.0 - 0.5
    return bool(abs(m[i]) > 0.6 and abs(off) * length > 0.5)


def beside(z: np.ndarray, n: int, half: int, guard: int) -> tuple[float, float]:
    """(mean power of the carriers half + 2 .. half + guard on both sides, mean power of the used ones) of one window."""
    X = np.abs(np.fft.fft(z[:n])) ** 2
    out = np.concatenate([X[half + 2: half + guard + 1], X[n - half - guard: n - half - 1]])
    return float(out.mean()), float(np.concatenate([X[1: half + 1], X[n - half:]]).mean())
