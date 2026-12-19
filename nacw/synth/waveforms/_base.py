"""Test transmitters: what every `nacw/synth/waveforms/<id>.py` exposes as its module-level `SYNTH`.

    case = SYNTH.case(rng, snr_db=15.0)        # valid frames, random carrier and timing offsets, noise at the SNR
    case.iq, case.fs, case.fc_hz               # complex baseband centred on the waveform's nominal channel
    SYNTH.check(case.truth, demod_result)      # the identity fields were recovered

`frames(rng)` (per waveform) returns the clean, unit-amplitude baseband at `fs` and the truth dict; `case` adds
a random carrier offset (|f| <= max_f_off_hz), a random start delay (<= max_t_off_s, with a fractional-sample
part) and complex Gaussian noise whose power over `bw_hz` sits `snr_db` below the mean power of the clean signal's
on-samples (the SNR convention of the original decoder tests: the SNR of a burst while it is on). `emission(case)` wraps a case as a stage input
(SnippetSource + Emission box of `bw_hz`). `confirm_expected` says whether this phase's demodulator can reach
CONFIRMED on these frames, and the two `*_min_snr_db` the lowest test SNR (of 10 / 15 / 20 / 30 dB) at which
the round-trip test requires verification / confirmation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...core.capture import SnippetSource
from ...core.types import DemodResult, Emission


@dataclass
class Case:
    iq: np.ndarray
    fs: float
    fc_hz: float
    bw_hz: float
    truth: dict = field(default_factory=dict)
    snr_db: float = 0.0


def on_power(x: np.ndarray) -> float:
    """Mean power of the non-zero samples of a CLEAN signal (the bursts, not the gaps)."""
    on = np.abs(x) > 0
    return float(np.mean(np.abs(x[on]) ** 2)) if on.any() else 1.0


def add_noise(x: np.ndarray, fs: float, bw: float, snr_db: float, rng, p_on: float | None = None) -> np.ndarray:
    """Noise so that the signal's mean on-sample power over `bw` is snr_db above the noise in `bw`. Pass `p_on`
    (`on_power` of the clean frames) whenever x went through a fractional delay or a filter: their ringing makes every
    sample non-zero, and the on-power taken from x itself would then be the whole-record mean (a bursty signal would
    get 1 / duty cycle of extra SNR)."""
    p = on_power(x) if p_on is None else float(p_on)
    n0 = p / 10 ** (snr_db / 10) * fs / bw
    nz = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))).astype(np.complex64) / math.sqrt(2)
    return (x + nz * math.sqrt(n0)).astype(np.complex64)


def noise_only(n: int, rng) -> np.ndarray:
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)).astype(np.complex64)


def place(buf: np.ndarray, x: np.ndarray, fs: float, t0: float) -> None:
    n0 = int(t0 * fs)
    n = min(len(x), len(buf) - n0)
    if n > 0:
        buf[n0: n0 + n] += x[:n]


def frac_delay(x: np.ndarray, d_samples: float) -> np.ndarray:
    """Delay by a fraction of a sample (FFT phase ramp, circular: callers leave zero padding at the end)."""
    if abs(d_samples) < 1e-9:
        return x
    n = len(x)
    f = np.fft.fftfreq(n)
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * d_samples)).astype(np.complex64)


class Synth:
    waveform_id: str = ""
    fs: float = 1e6                 # sample rate of a case
    fc_hz: float = 0.0              # RF centre of the case (the waveform's nominal channel)
    bw_hz: float = 1e6              # SNR reference bandwidth (and the Emission box width)
    max_f_off_hz: float = 0.0       # random carrier offset range
    max_t_off_s: float = 1e-3       # random start delay range
    duration_s: float = 0.2         # typical case length (the noise-only negative cases use it)
    confirm_expected: bool = True
    verify_min_snr_db: float = 10.0
    confirm_min_snr_db: float = 15.0

    def frames(self, rng) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def case(self, rng, snr_db: float, f_off_hz: float | None = None, t_off_s: float | None = None) -> Case:
        x, truth = self.frames(rng)
        x = np.asarray(x, dtype=np.complex64)
        p_on = on_power(x)                          # before the delay: its ringing would fill the gaps
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        t = np.arange(len(x)) / self.fs
        x = (x * np.exp(2j * np.pi * f_off * t)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        return Case(add_noise(x, self.fs, self.bw_hz, snr_db, rng, p_on), self.fs, self.fc_hz, self.bw_hz, truth, snr_db)

    def check(self, truth: dict, d: DemodResult) -> bool:
        """The identity fields of `truth` were recovered (and nothing foreign)."""
        raise NotImplementedError


def emission(case: Case, bw_hz: float | None = None, snr_db: float | None = None) -> Emission:
    """A case as a stage input: the whole array as an in-memory source centred on case.fc_hz, the box of bw_hz."""
    bw = case.bw_hz if bw_hz is None else bw_hz
    src = SnippetSource(case.iq, case.fs, case.fc_hz)
    return Emission(source=src, f_lo=case.fc_hz - 0.5 * bw, f_hi=case.fc_hz + 0.5 * bw, snr_db=snr_db)


def resample_complex(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling with a small rational ratio (negative-set helper)."""
    from fractions import Fraction

    from scipy import signal as sps
    if abs(fs_in - fs_out) < 1e-6 * fs_out:
        return x.astype(np.complex64)
    fr = Fraction(fs_out / fs_in).limit_denominator(256)
    return sps.resample_poly(x, fr.numerator, fr.denominator).astype(np.complex64)
