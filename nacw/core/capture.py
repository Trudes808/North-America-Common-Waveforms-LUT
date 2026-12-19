"""Where an emission's IQ comes from: a SigMF recording on disk or one in-memory snippet.

CaptureIQ memory-maps a recording and cuts bands out of it by overlap-save FFT (moved unchanged from
measure_descriptors.py, plus `duration`); SnippetSource is the same contract over one complex array already in
memory (an ARGUS detector snippet): mix, FIR low-pass, decimate. Both satisfy core.types.IQSource.
read_iq / psd_db are the raw reader and Welch PSD of the band-only look-up (from common_waveforms_look_up.py).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .types import OutOfSpan

MAX_SAMPLES = 64 << 20          # samples of a capture analysed per track (0.26 s at 250 MSps, the whole second below 64 MSps)
CHUNK = 1 << 20                 # overlap-save FFT chunk
GUARD = 1 << 13                 # samples discarded at both ends of every chunk (brick-wall filter wrap-around)


# =========================================================================================== raw IQ
_DTYPES = {"ci16_le": ("<i2", 2, 4), "ci16": ("<i2", 2, 4), "cf32_le": ("<c8", 1, 8), "cf32": ("<c8", 1, 8),
           "cf64_le": ("<c16", 1, 16), "ci8": ("i1", 2, 2), "ci8_le": ("i1", 2, 2)}


def read_iq(path: Path, dtype: str, start: int, count: int) -> np.ndarray:
    np_t, per, bps = _DTYPES.get(dtype, _DTYPES["cf32_le"])
    n_total = path.stat().st_size // bps
    start = max(0, min(start, n_total - 1))
    count = max(0, min(count, n_total - start))
    raw = np.fromfile(path, dtype=np_t, count=count * per, offset=start * bps)
    if per == 2:
        return raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
    return raw.astype(np.complex64)


def psd_db(x: np.ndarray, nfft: int) -> np.ndarray:
    """Welch PSD (Hann, 50 % overlap), fftshifted, dB."""
    n = (len(x) - nfft) // (nfft // 2) + 1
    if n < 1:
        nfft = max(64, 1 << int(math.floor(math.log2(max(len(x), 64)))))
        n = 1
    win = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft, dtype=np.float64)
    for k in range(n):
        seg = x[k * (nfft // 2): k * (nfft // 2) + nfft]
        if len(seg) < nfft:
            break
        X = np.fft.fft(seg * win)
        acc += np.abs(X) ** 2
    acc /= max(n, 1)
    return 10 * np.log10(np.fft.fftshift(acc) + 1e-20)


# =========================================================================================== capture + band extraction
class CaptureIQ:
    """Memory-mapped access to a SigMF recording, plus cached chunk FFTs for band extraction."""

    def __init__(self, path: Path, dtype: str, rate: float, fc: float, max_samples: int = MAX_SAMPLES):
        self.path, self.dtype, self.rate, self.fc = Path(path), dtype, float(rate), float(fc)
        np_t, per, bps = _DTYPES.get(dtype, _DTYPES["cf32_le"])
        self.np_t, self.per, self.bps = np_t, per, bps
        self.n_total = self.path.stat().st_size // bps
        self.n = int(min(self.n_total, max_samples))
        self._mm = np.memmap(self.path, dtype=np_t, mode="r")
        self._ffts: dict[int, np.ndarray] = {}
        self.hop = CHUNK - 2 * GUARD
        self.n_chunks = max(1, int(math.ceil(self.n / self.hop)))

    @property
    def duration(self) -> float:
        """Seconds extract() can reach (the analysed part of the recording: at most max_samples)."""
        return self.n / self.rate

    def read(self, start: int, count: int) -> np.ndarray:
        start = max(0, min(start, self.n_total))
        count = max(0, min(count, self.n_total - start))
        if self.per == 2:
            raw = self._mm[2 * start: 2 * (start + count)]
            return raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
        return np.asarray(self._mm[start: start + count]).astype(np.complex64)

    def chunk_fft(self, k: int) -> np.ndarray:
        """FFT of chunk k: input samples [k*hop - GUARD, k*hop - GUARD + CHUNK), zero padded outside the window."""
        if k in self._ffts:
            return self._ffts[k]
        s = k * self.hop - GUARD
        buf = np.zeros(CHUNK, dtype=np.complex64)
        a, b = max(s, 0), min(s + CHUNK, self.n)
        if b > a:
            buf[a - s: b - s] = self.read(a, b - a)
        X = np.fft.fft(buf).astype(np.complex64)
        if len(self._ffts) > 96:
            self._ffts.pop(next(iter(self._ffts)))
        self._ffts[k] = X
        return X

    def extract(self, f_abs_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        """Band-pass + mix + decimate by overlap-save FFT: returns (y complex64, fs, t_start_s)."""
        q = 1
        target = oversample * bw
        while self.rate / (q * 2) >= target and q * 2 <= CHUNK // 32:
            q *= 2
        fs = self.rate / q
        M = CHUNK // q
        k_off = int(round((f_abs_center - self.fc) / self.rate * CHUNK))
        n0 = int(t0 * self.rate)
        n1 = self.n if t1 is None else int(min(t1 * self.rate, self.n))
        k_first, k_last = n0 // self.hop, max(n0, n1 - 1) // self.hop
        out = []
        for k in range(k_first, k_last + 1):
            X = np.roll(self.chunk_fft(k), -k_off)
            Y = np.concatenate([X[: M // 2], X[-M // 2:]])
            y = (np.fft.ifft(Y) / q).astype(np.complex64)
            # the bin shift mixes relative to the chunk start; rotate so the mixer phase is continuous in absolute time
            # (otherwise every chunk boundary carries a phase jump of 2 pi k_off hop / CHUNK)
            s = k * self.hop - GUARD
            y *= np.complex64(np.exp(-2j * np.pi * k_off * s / CHUNK))
            g = GUARD // q
            out.append(y[g: M - g] if M > 2 * g else y)
        y = np.concatenate(out) if out else np.zeros(0, dtype=np.complex64)
        start_sample = k_first * self.hop
        # trim to [n0, n1)
        a = (n0 - start_sample) // q
        b = a + (n1 - n0) // q
        return y[max(a, 0): max(b, 0)], fs, n0 / self.rate


# =========================================================================================== in-memory snippet
class SnippetSource:
    """An IQSource over one complex array already in memory (a detector snippet): `iq` at `rate`, centred on `fc`.

    extract() mixes the requested band to 0 Hz (mixer phase referenced to the first sample), low-passes it with a
    Kaiser-windowed sinc and decimates by the power of two CaptureIQ.extract would pick, so both return the same rate,
    length and start time for the same request. A band the snippet does not hold raises OutOfSpan."""

    TAPS_PER_DECIMATION = 32       # FIR length / decimation: transition band ~0.16 of the output rate, ~-80 dB stopband
    MAX_BLOCK = 1 << 22            # complex samples per filtering block (bounds the memory of the strided product)

    def __init__(self, iq, rate: float, fc: float):
        self.iq = np.asarray(iq, dtype=np.complex64)
        self.rate, self.fc = float(rate), float(fc)
        self.n = len(self.iq)

    @property
    def duration(self) -> float:
        return self.n / self.rate

    def extract(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        """Same contract as CaptureIQ.extract: (y complex64 at fs ~ oversample x bw, fs, t_start_s)."""
        df = f_center - self.fc
        if abs(df) + 0.5 * bw > 0.5 * self.rate * (1.0 + 1e-9):
            raise OutOfSpan(f"{f_center / 1e6:.6f} MHz +- {bw / 2e3:.1f} kHz is not inside the snippet "
                            f"({self.fc / 1e6:.6f} MHz +- {self.rate / 2e3:.1f} kHz)")
        q = 1
        target = oversample * bw
        while self.rate / (q * 2) >= target and q * 2 <= CHUNK // 32:
            q *= 2
        fs = self.rate / q
        n0 = max(int(t0 * self.rate), 0)
        n1 = self.n if t1 is None else int(min(t1 * self.rate, self.n))
        n_out = max(n1 - n0, 0) // q
        if n_out == 0:
            return np.zeros(0, dtype=np.complex64), fs, n0 / self.rate
        half = 0 if q == 1 else self.TAPS_PER_DECIMATION * q // 2
        lo, hi = n0 - half, n0 + (n_out - 1) * q + half + 1          # input samples the outputs need
        a, b = max(lo, 0), min(hi, self.n)
        x = np.zeros(hi - lo, dtype=np.complex64)                      # zero outside the snippet, as CaptureIQ pads
        x[a - lo: b - lo] = self.iq[a:b] * np.exp(-2j * np.pi * df / self.rate * np.arange(a, b)).astype(np.complex64)
        if q == 1:
            return x, fs, n0 / self.rate
        k = np.arange(2 * half + 1) - half
        h = (np.sinc(k / q) * np.kaiser(2 * half + 1, 8.0)).astype(np.float32)
        h /= h.sum()                                                   # unit gain in the passband
        win = np.lib.stride_tricks.sliding_window_view(x, 2 * half + 1)[::q]   # row j is centred on input n0 + j q
        y = np.empty(n_out, dtype=np.complex64)
        step = max(1, self.MAX_BLOCK // (2 * half + 1))
        for j in range(0, n_out, step):
            y[j: j + step] = win[j: j + step] @ h
        return y, fs, n0 / self.rate
