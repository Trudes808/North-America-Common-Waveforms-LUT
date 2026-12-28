"""The reference transmitter of core.wifi.clocked for the test transmitters (dsrc_80211p, public_safety_4940), in memory only: clause 17 frames at 10 and 5 MHz channel spacing that
carry random octets and a right frame check sequence. The octets are no message and no header of any standard."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from . import tx

RATES = (6, 9, 12, 18, 24, 36, 48, 54)          # by their name at the 20 MHz clock


def frame(rng, octets: int, rate: int) -> np.ndarray:
    """One frame at the 20 MHz clock's 20 MSps: at clock c the same samples are 20 c MSps."""
    body = rng.integers(0, 256, octets - 4, dtype=np.uint8).tobytes()
    return tx.nonht_ppdu(body + tx.crc32(body), rate, int(rng.integers(1, 128)))


def at_rate(x: np.ndarray, clock: float, fs: float) -> np.ndarray:
    """Samples at 20 clock MSps brought to fs, a whole multiple of it."""
    up = round(fs / (20e6 * clock))
    return x if up == 1 else sps.resample_poly(x, up, 1).astype(np.complex64)


def train(rng, frames: list, clock: float, fs: float, gap_us=(60.0, 500.0)) -> np.ndarray:
    """Frames one after another with random gaps (real microseconds), at fs."""
    parts = [np.zeros(int(100e-6 * fs), np.complex64)]
    for f in frames:
        parts += [at_rate(f, clock, fs), np.zeros(int(rng.uniform(*gap_us) * 1e-6 * fs), np.complex64)]
    return np.concatenate(parts)


def case(rng, fs: float, clock: float | None = None) -> tuple:
    """(baseband, truth) of five frames of 60-400 octets, one at the lowest rate, one at the rate vehicles use, three at any; 10 MHz spacing two times out of three."""
    clock = (0.5 if rng.random() < 2 / 3 else 0.25) if clock is None else clock
    rates = [6, 12] + [int(r) for r in rng.choice(RATES, 3)]
    x = train(rng, [frame(rng, int(rng.integers(60, 400)), r) for r in rates], clock, fs)
    return x, {"width_mhz": 20.0 * clock, "n_frames": len(rates)}


def recovered(truth: dict, d) -> bool:
    return bool(d.ok and d.fields.get("width_mhz") == truth["width_mhz"] and d.n_ok <= truth["n_frames"])


__all__ = ["RATES", "frame", "at_rate", "train", "case", "recovered"]
