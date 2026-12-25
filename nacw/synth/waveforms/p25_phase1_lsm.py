"""Reference transmitter of P25 phase 1 from a simulcast site: the frames of p25_phase1 (its encoders are used), sent as differential QPSK
(CQPSK) by one to three sites at once.

A dibit is a phase step of +45 (00), +135 (01), -45 (10) or -135 degrees (11) at 4800 symbols/s; the symbols go through a Nyquist raised
cosine and a linear amplifier. Two roll-offs are drawn: 0.2 (the standard's H(f)) and 1.0 (near the spectrum measured on carriers of 851-869 MHz, which
is wider than the standard's). Further sites send the same symbols up to 40 us later, 3 to 12 dB down, with a carrier up to 20 Hz off.
"""
from __future__ import annotations

import copy

import numpy as np

from ...core import registry
from ._base import Synth, frac_delay

STEP = np.pi / 4


def raised_cosine(alpha: float, sps: int, span: int = 12) -> np.ndarray:
    t = np.arange(-span * sps, span * sps + 1) / sps
    d = 1.0 - (2 * alpha * t) ** 2
    edge = np.abs(d) < 1e-9
    h = np.sinc(t) * np.cos(np.pi * alpha * t) / np.where(edge, 1.0, d)
    return np.where(edge, np.pi / 4 * np.sinc(1 / (2 * alpha)), h)


def cqpsk(symbols: np.ndarray, fs: float, alpha: float) -> np.ndarray:
    """Symbols +-1 / +-3 as phase steps of 45 degrees each, filtered to complex baseband (fs a multiple of 4800)."""
    sps = int(round(fs / 4800.0))
    up = np.zeros(len(symbols) * sps, dtype=np.complex128)
    up[::sps] = np.exp(1j * STEP * np.cumsum(symbols))
    h = raised_cosine(alpha, sps)
    return np.convolve(up, h, mode="full")[len(h) // 2: len(h) // 2 + len(up)].astype(np.complex64)


class P25Phase1LsmSynth(Synth):
    """A control channel or a voice transmission of p25_phase1 as CQPSK from one to three sites."""

    waveform_id = "p25_phase1_lsm"
    fs = 48e3
    fc_hz = 851.0125e6
    bw_hz = 12.5e3
    duration_s = 0.5
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    alphas = (0.2, 1.0)
    max_sites = 3
    max_f_off_hz = 1000.0

    def frames(self, rng):
        sy = copy.copy(registry.synth("p25_phase1"))
        sy.modulate = lambda symbols, r: self.modulate(symbols, r)
        return sy.frames(rng)

    def check(self, truth, d):
        """p25_phase1's, and no unit or talk-group number among the fields."""
        shown = str(d.fields)
        return registry.synth("p25_phase1").check(truth, d) and not any(f"'{k}'" in shown for k in ("tgid", "group", "source", "source_id"))

    def modulate(self, symbols, rng):
        x = cqpsk(symbols, self.fs, float(rng.choice(self.alphas)))
        out = np.concatenate([x, np.zeros(64, dtype=np.complex64)])
        t = np.arange(len(out)) / self.fs
        for _ in range(int(rng.integers(0, self.max_sites))):
            d, a = rng.uniform(0, 40e-6) * self.fs, 10 ** (-rng.uniform(3, 12) / 20)
            y = frac_delay(np.concatenate([x, np.zeros(64, dtype=np.complex64)]), d)
            out = out + a * y * np.exp(1j * (2 * np.pi * rng.uniform(-20, 20) * t + rng.uniform(0, 2 * np.pi)))
        return out[: len(x)].astype(np.complex64)


SYNTH = P25Phase1LsmSynth()
