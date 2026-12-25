"""What ARGUS's snipper does to a signal (signal_snip_core.cu, ddc_extract), as far as a classifier must know it.

In frequency mode a detection is mixed to 0 Hz, low-passed with a Hamming-windowed sinc of `fir_num_taps` (129) at the FULL
rate, and decimated to about 1.25 times its width. 129 taps at the full rate make a transition some 2.5 % of the band wide
(1.3 MHz at 50 MSps) whatever the decimation. A box narrower than that is not isolated: everything within the transition folds
into it. `Fir` says how strongly each folded image comes in. The mixer's phase is a float32 product (omega x sample index), so it
is coarse late in a frame and far from the centre; `mixer_offset` gives the frequency it really mixes by, and the rest is phase noise
in the samples.

`ddc` repeats the operation exactly (it reproduces the recorded sink output, tests/test_argus_stream.py); the tools use it to
make the other snipper modes from wide recordings in memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

TAPS = 129


@dataclass(frozen=True)
class SnipperConfig:
    """The `signal_snipper:` block, where it changes the samples (the message carries none of it)."""

    oversample_percent: float = 25.0
    bandwidth_margin_hz: float = 0.0
    fir_num_taps: int = TAPS                 # 0: as long as the decimation needs (what docs/ARGUS_BRIDGE.md proposes; ARGUS has no such setting)
    mixer_float32: bool = True               # the mixer's phase is a float32 product (False: an ARGUS that computes it in double precision)

    def taps(self, bw: float, rate: float) -> int:
        """The low-pass's length for a box. With 0: its transition fits into the 12.5 % kept beside the box on each side."""
        return self.fir_num_taps | 1 if self.fir_num_taps else max(TAPS, int(3.3 * rate / (0.25 * max(bw, 1.0))) | 1)

    def keep_hz(self, bw: float, rate: float, decim: int) -> float:
        """The width kept for a box of this width; the snippet's own rate when these settings do not give its decimation."""
        k = (max(bw, 1.0) + self.bandwidth_margin_hz) * (1.0 + self.oversample_percent / 100.0)
        return k if max(1, int(rate / k)) == decim else rate / decim


@lru_cache(maxsize=8)
def _window_integral(taps: int) -> tuple:
    """(u, G(u)): the integral of the window's transform from 0 to u (cycles per sample), u in [-1.6, 1.6]."""
    mid, n = taps // 2, 64 * taps
    k = np.arange(-mid, mid + 1)
    w = np.zeros(n)
    w[k % n] = 0.54 + 0.46 * np.cos(np.pi * k / mid)
    W = np.fft.fft(w).real                                  # one period, 64 points per bin
    m = int(1.6 * n)
    u = np.arange(-m, m + 1) / n
    v = W[np.arange(-m, m + 1) % n]
    g = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]))]) / n
    return u, g - g[m]


class Fir:
    """The low-pass of one box: gain(f) of its cutoff, frequencies in cycles per full-rate sample."""

    def __init__(self, keep_hz: float, rate: float, taps: int = TAPS):
        self.c = float(np.clip(0.5 * keep_hz / rate, 1e-4, 0.4999))
        self.taps = taps | 1
        self._k = 1.0 / self._raw(np.zeros(1))[0]

    def _raw(self, f):
        u, g = _window_integral(self.taps)
        return np.interp(f + self.c, u, g) - np.interp(f - self.c, u, g)

    def gain(self, f):
        """Real gain at f (f is taken modulo the full rate, into [-0.5, 0.5))."""
        return self._k * self._raw((np.asarray(f, dtype=np.float64) + 0.5) % 1.0 - 0.5)

    def coefficients(self) -> np.ndarray:
        k = np.arange(self.taps) - self.taps // 2
        h = 2 * self.c * np.sinc(2 * self.c * k) * (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(self.taps) / (self.taps - 1)))
        return (h / h.sum()).astype(np.float32)


def mixer_phase(nu: float, a: int, b: int, xp=np):
    """The phase (radians) the snipper's mixer took off samples [a, b) of a snippet at offset `nu` (mixer_offset): a float32 product of omega and the sample's index. Late in
    a frame it moves in steps of up to a radian. The error is a sawtooth: beside every strong signal it puts images of it, 10 to 25 dB down, up to half the band away."""
    om = np.float32(-2.0 * np.pi * nu)
    return -(xp.asarray(om) * xp.arange(a, b).astype(xp.float32)).astype(xp.float32).astype(xp.float64)


def mixer_offset(f_offset_hz: float, rate: float) -> float:
    """The offset the snipper really mixes by, in cycles per full-rate sample: omega is a float32."""
    return -float(np.float32(-2.0 * np.pi * f_offset_hz / rate)) / (2.0 * np.pi)


def ddc(x, f_offset_hz: float, rate: float, bw: float, cfg: SnipperConfig = SnipperConfig(), exact_phase: bool = False):
    """(samples, decimation) of a box of width `bw` at `f_offset_hz` from the centre, from its full-rate samples `x` (NumPy or CuPy).
    `exact_phase`: with the mixer's phase as it should be instead of the float32 product."""
    from ...core.backend import xp_of
    xp = xp_of(x)
    keep = (max(bw, 1.0) + cfg.bandwidth_margin_hz) * (1.0 + cfg.oversample_percent / 100.0)
    q = max(1, int(rate / keep))
    n = xp.arange(len(x))
    if exact_phase or not cfg.mixer_float32:
        ph = -2.0 * np.pi * ((f_offset_hz / rate * n) % 1.0)
    else:
        ph = (xp.float32(np.float32(-2.0 * np.pi * f_offset_hz / rate)) * n.astype(xp.float32)).astype(xp.float32).astype(xp.float64)
    y = x * xp.exp(1j * ph).astype(xp.complex64)
    h = Fir(keep, rate, cfg.taps(bw, rate)).coefficients()
    if xp is np:
        from scipy.fft import fft, ifft, next_fast_len
    else:
        from cupyx.scipy.fft import fft, ifft, next_fast_len
    m = next_fast_len(len(x) + len(h))
    z = ifft(fft(y, m) * fft(xp.asarray(h).astype(xp.complex64), m))
    return z[len(h) // 2: len(h) // 2 + len(x)][::q].astype(xp.complex64), q
