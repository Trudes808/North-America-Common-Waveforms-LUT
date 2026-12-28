"""Test transmitter of clause 17 OFDM frames at 10 and 5 MHz channel spacing (dsrc_80211p; public_safety_4940 is its subclass), in memory only: random octets with a right frame check
sequence. The octets are no message and no header of any standard. A case is of one width: 10 MHz two times out of three."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ...core.wifi import tx
from ._base import Synth

RATES = (6, 9, 12, 18, 24, 36, 48, 54)          # by their name at the 20 MHz clock


def frame(rng, octets: int, rate: int) -> np.ndarray:
    """One frame at the 20 MHz clock's 20 MSps: at clock c the same samples are 20 c MSps."""
    body = rng.integers(0, 256, octets - 4, dtype=np.uint8).tobytes()
    return tx.nonht_ppdu(body + tx.crc32(body), rate, int(rng.integers(1, 128)))


def at_rate(x: np.ndarray, clock: float, fs: float) -> np.ndarray:
    """Samples at 20 clock MSps brought to fs, a whole multiple of it."""
    up = round(fs / (20e6 * clock))
    return x if up == 1 else sps.resample_poly(x, up, 1).astype(np.complex64)


def burst_train(rng, frames: list, clock: float, fs: float, gap_us=(60.0, 500.0)) -> np.ndarray:
    """Frames one after another with random gaps (real microseconds), at fs."""
    parts = [np.zeros(int(100e-6 * fs), np.complex64)]
    for f in frames:
        parts += [at_rate(f, clock, fs), np.zeros(int(rng.uniform(*gap_us) * 1e-6 * fs), np.complex64)]
    return np.concatenate(parts)


class ClockedSynth(Synth):
    fs = 20e6
    bw_hz = 10e6
    max_f_off_hz = 100e3                         # 17 ppm at 5.9 GHz
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0
    shift_5mhz = 0.0                             # where a 5 MHz channel lies from the case's centre

    def frames(self, rng, clock: float | None = None):
        clock = (0.5 if rng.random() < 2 / 3 else 0.25) if clock is None else clock
        rates = [6, 12] + [int(r) for r in rng.choice(RATES, 3)]
        x = burst_train(rng, [frame(rng, int(rng.integers(60, 400)), r) for r in rates], clock, self.fs)
        if clock == 0.25 and self.shift_5mhz:
            x = (x * np.exp(2j * np.pi * self.shift_5mhz / self.fs * np.arange(len(x)))).astype(np.complex64)
        return x, {"width_mhz": 20.0 * clock, "n_frames": len(rates)}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("width_mhz") == truth["width_mhz"] and d.n_ok <= truth["n_frames"])


class DsrcSynth(ClockedSynth):
    waveform_id = "dsrc_80211p"
    fc_hz = 5900e6                               # channel 180


SYNTH = DsrcSynth()
