"""The reference transmitter of core.wifi.half_clock for the test transmitters (dsrc_80211p, public_safety_4940), in memory only: clause 17 frames whose samples are played at half the
rate, of random octets with a right frame check sequence. The octets are no message and no header of any standard."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from . import tx

RATES = (6, 9, 12, 18, 24, 36, 48, 54)          # by their name at the 20 MHz clock; the frame's own rate is half of it


def frame(rng, octets: int, rate: int) -> np.ndarray:
    """One frame at 10 MSps."""
    body = rng.integers(0, 256, octets - 4, dtype=np.uint8).tobytes()
    return tx.nonht_ppdu(body + tx.crc32(body), rate, int(rng.integers(1, 128)))


def at_rate(x: np.ndarray, fs_in: float, fs: float) -> np.ndarray:
    """x brought from fs_in to fs, a whole multiple of it."""
    up = round(fs / fs_in)
    return x if up == 1 else sps.resample_poly(x, up, 1).astype(np.complex64)


def train(rng, frames: list, fs: float, gap_us=(60.0, 500.0), fs_in: float = 10e6) -> np.ndarray:
    """Frames one after another with random gaps, at fs."""
    parts = [np.zeros(int(100e-6 * fs), np.complex64)]
    for f in frames:
        parts += [at_rate(f, fs_in, fs), np.zeros(int(rng.uniform(*gap_us) * 1e-6 * fs), np.complex64)]
    return np.concatenate(parts)


def case(rng, fs: float) -> tuple:
    """(baseband, truth) of five frames of 60-400 octets: one at the lowest rate, one at the usual rate of vehicles, three at any."""
    rates = [6, 12] + [int(r) for r in rng.choice(RATES, 3)]
    return train(rng, [frame(rng, int(rng.integers(60, 400)), r) for r in rates], fs), {"n_frames": len(rates)}


def recovered(truth: dict, d) -> bool:
    return bool(d.ok and d.fields.get("width_mhz") == 10.0 and d.n_ok <= truth["n_frames"])


__all__ = ["RATES", "frame", "at_rate", "train", "case", "recovered"]
