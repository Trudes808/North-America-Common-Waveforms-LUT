"""Where an emission's IQ comes from: a SigMF recording on disk or one in-memory snippet.

CaptureIQ memory-maps a recording and cuts bands out of it by overlap-save FFT (moved unchanged from
measure_descriptors.py, plus `duration`). With `backend="numpy"` or `"cupy"` the same `extract()` is served by a
`core.channelizer.Channelizer` on that backend (chunk spectra computed once and cached for the whole recording,
results copied to the host so callers see the same NumPy arrays), and `channelizer()` hands the channelizer itself
to batched code that keeps the bands on the device (stage1_lut.measure_batch). `backend=None` (or "legacy") is the
legacy NumPy path, unchanged. SnippetSource is the same contract over one complex array already in
memory (an ARGUS detector snippet): mix, FIR low-pass, decimate. Both satisfy core.types.IQSource.
read_iq / psd_db are the raw reader and Welch PSD of the band-only look-up (from common_waveforms_look_up.py).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .types import OutOfSpan

MAX_SAMPLES = 64 << 20          # samples of a capture analysed per track (0.26 s at 250 MSps, the whole second below 64 MSps)
LONG_MAX_SAMPLES = 1 << 30      # CaptureIQ.whole(): a recording read past max_samples, at most 2.2 s at 491.52 MSps
LONG_CACHE_BYTES = 256 << 20    # ... with a bounded chunk cache: its narrow bands are cut in one pass each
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


class Psd:
    """The Welch PSD of one piece of a recording (`psd_db`'s, in dB) as stage 1's band score reads it: its 20th percentile, runs of its bins, its axis.
    On NumPy the whole spectrum is an array; on CuPy (`psd_of_file`) it stays on the device and only the bins that are looked at cross to the host."""

    def __init__(self, p, rate: float, fc: float):
        self.p, self.n = p, int(p.shape[0])
        self.f = _axis(fc, rate, self.n)

    def floor(self) -> float:
        if isinstance(self.p, np.ndarray):
            return float(np.percentile(self.p, 20))
        s = self.p.copy()
        s.sort()
        at = (self.n - 1) * 0.2                                   # NumPy's "linear" rule
        i = int(at)
        a, b = (float(v) for v in s[i: i + 2].get()) if i + 1 < self.n else (float(s[i]),) * 2
        g = at - i
        return b - (b - a) * (1.0 - g) if g >= 0.5 else a + (b - a) * g

    def between(self, f_lo: float, f_hi: float) -> tuple[int, int]:
        """The bins [i, j) whose frequency lies in [f_lo, f_hi]."""
        i, j = int(np.searchsorted(self.f, f_lo, side="left")), int(np.searchsorted(self.f, f_hi, side="right"))
        return i, max(i, j)

    def values(self, i: int, j: int) -> np.ndarray:
        v = self.p[i:j]
        return v if isinstance(v, np.ndarray) else v.get()


@lru_cache(maxsize=16)
def _axis(fc: float, rate: float, n: int) -> np.ndarray:
    f = fc - rate / 2 + (np.arange(n) + 0.5) * (rate / n)
    f.setflags(write=False)
    return f


class Piece:
    """Samples [start, start + count) of a recording for the band score: `psd(nfft)` is their Welch PSD (Psd), `n` their number. On CuPy (`device`) the raw
    values cross to the device once and are transformed there, on NumPy they are `read_iq`'s array and `psd_db`."""

    def __init__(self, path: Path, dtype: str, start: int, count: int, rate: float, fc: float, device: bool = False):
        self.rate, self.fc, self.device = float(rate), float(fc), bool(device)
        if not device:
            self.x = read_iq(path, dtype, start, count)
            self.n = len(self.x)
            return
        import cupy as cp
        from .channelizer import file_to_device
        np_t, per, bps = _DTYPES.get(dtype, _DTYPES["cf32_le"])
        n_total = Path(path).stat().st_size // bps
        start = max(0, min(start, n_total - 1))
        self.n = max(0, min(count, n_total - start))
        if self.n == 0:
            return
        raw = file_to_device(path, start * bps, self.n * per, np.dtype(np_t))
        if per == 2:
            self.x = cp.empty(self.n, dtype=cp.complex64)
            self.x.real, self.x.imag = raw[0::2], raw[1::2]
        else:
            self.x = raw.astype(cp.complex64, copy=False)

    def psd(self, nfft: int) -> Psd:
        if not self.device:
            return Psd(psd_db(self.x, nfft), self.rate, self.fc)
        import cupy as cp
        from .dsp.spectral import _device_table
        from .dsp.welch_gpu import segment_power
        n = (self.n - nfft) // (nfft // 2) + 1                    # at least 1: the caller's nfft fits the piece
        if n < 1:
            raise ValueError(f"a transform of {nfft} samples of a piece of {self.n}")
        win = _device_table(("hanning", nfft), lambda: np.hanning(nfft).astype(np.float32))
        acc = segment_power(self.x[None, :], nfft, nfft // 2, n, win, onesided=False)[0] / n
        return Psd(10 * cp.log10(cp.fft.fftshift(acc) + 1e-20), self.rate, self.fc)


# =========================================================================================== capture + band extraction
class CaptureIQ:
    """Memory-mapped access to a SigMF recording, plus cached chunk FFTs for band extraction.

    `backend`: None / "legacy" (the legacy overlap-save code below), "numpy" or "cupy" (a Channelizer on that
    backend serves `extract`, which still returns NumPy arrays; `extract_device` returns the backend's arrays).
    `cache_bytes`: the channelizer's chunk cache (default: the whole analysed recording).
    `start` (phase 11A): the recording from this sample on, a window of a long look: sample 0, time 0 and every time this
    object takes or returns count from there (`window`)."""

    BACKENDS = (None, "legacy", "numpy", "cupy")

    def __init__(self, path: Path, dtype: str, rate: float, fc: float, max_samples: int = MAX_SAMPLES, backend: str | None = None,
                 cache_bytes: int | None = None, *, start: int = 0):
        if backend not in self.BACKENDS:
            raise ValueError(f"CaptureIQ backend {backend!r}: use None, 'legacy', 'numpy' or 'cupy'")
        self.backend = backend
        self.max_samples = int(max_samples)
        self._cache_bytes = cache_bytes
        self._whole: CaptureIQ | None = None
        self._channelizers: dict = {}
        self.path, self.dtype, self.rate, self.fc = Path(path), dtype, float(rate), float(fc)
        np_t, per, bps = _DTYPES.get(dtype, _DTYPES["cf32_le"])
        self.np_t, self.per, self.bps = np_t, per, bps
        self.start = max(0, int(start))
        self._mm = np.memmap(self.path, dtype=np_t, mode="r")[self.start * per:]
        self.n_total = max(0, self.path.stat().st_size // bps - self.start)
        self.n = int(min(self.n_total, max_samples))
        self._ffts: dict[int, np.ndarray] = {}
        self._staging: np.ndarray | None = None
        self.hop = CHUNK - 2 * GUARD
        self.n_chunks = max(1, int(math.ceil(self.n / self.hop)))

    @property
    def duration(self) -> float:
        """Seconds extract() can reach (the analysed part of the recording: at most max_samples)."""
        return self.n / self.rate

    def whole(self) -> "CaptureIQ":
        """This recording read past `max_samples`, to its end (at most LONG_MAX_SAMPLES), on the same backend: where a
        stage whose signature needs a longer window than the analysed part holds cuts its narrow band from
        (core.types.Emission.extract_cached `min_s`; the analysed part of a 1 s recording at 491.52 MSps is 0.137 s).
        Itself when nothing lies beyond the analysed part. Created once, with a bounded chunk cache: each band is cut in
        one pass over the recording and the wideband work keeps its own reader."""
        n_long = min(self.n_total, LONG_MAX_SAMPLES)
        if self.n >= n_long:
            return self
        if self._whole is None:
            self._whole = CaptureIQ(self.path, self.dtype, self.rate, self.fc, max_samples=n_long, backend=self.backend,
                                    cache_bytes=LONG_CACHE_BYTES, start=self.start)
        return self._whole

    def window(self, start: int, count: int) -> "CaptureIQ":
        """Samples [start, start + count) of this recording as a recording of their own, on the same backend (phase 11A:
        file mode goes through a look longer than MAX_SAMPLES window by window, one in memory at a time)."""
        return CaptureIQ(self.path, self.dtype, self.rate, self.fc, max_samples=int(count), backend=self.backend,
                         cache_bytes=self._cache_bytes, start=self.start + int(start))

    def read(self, start: int, count: int) -> np.ndarray:
        start = max(0, min(start, self.n_total))
        count = max(0, min(count, self.n_total - start))
        if self.per == 2:
            raw = self._mm[2 * start: 2 * (start + count)]
            return raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
        return np.asarray(self._mm[start: start + count]).astype(np.complex64)

    def read_rows(self, starts, counts, width: int, xp=np):
        """Many pieces at once (phase 12G): row r holds samples [starts[r], starts[r] + counts[r]) as `read` gives them, zeros up to `width`:
        (B, width) complex64 on `xp`. The raw values cross to the device in one copy and become complex there."""
        B = len(starts)
        if xp is np:
            out = np.zeros((B, width), dtype=np.complex64)
            for r, (s, n) in enumerate(zip(starts, counts)):
                x = self.read(int(s), int(n))
                out[r, : len(x)] = x
            return out
        size = B * width * self.per
        if self._staging is None or self._staging.size < size:              # page-locked and kept between calls: one copy, by the device
            from cupyx import empty_pinned
            self._staging = empty_pinned(size, dtype=self.np_t)
        raw = self._staging[:size].reshape(B, width * self.per)
        for r, (s, n) in enumerate(zip(starts, counts)):
            s = max(0, min(int(s), self.n_total))
            v = self._mm[self.per * s: self.per * min(s + max(0, int(n)), self.n_total)]
            raw[r, : len(v)] = v
            raw[r, len(v):] = 0
        raw = xp.asarray(raw)
        xp.cuda.get_current_stream().synchronize()                          # the next call writes over the staging
        if self.per == 1:
            return raw.astype(xp.complex64, copy=False)
        out = xp.empty((B, width), dtype=xp.complex64)
        out.real, out.imag = raw[:, 0::2], raw[:, 1::2]
        return out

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

    def channelizer(self, xp=None):
        """The `core.channelizer.Channelizer` of this recording on namespace `xp` (default: this capture's backend,
        else `backend.default_xp()`), created once per namespace with a chunk cache that holds the whole analysed
        recording (every band of a capture, and a later look at one of them, reuse the chunk spectra)."""
        from .backend import default_xp
        from .channelizer import CHUNK, DTYPES, Channelizer
        if xp is None:
            if self.backend == "cupy":
                import cupy as xp
            elif self.backend == "numpy":
                xp = np
            else:
                xp = default_xp()
        ch = self._channelizers.get(xp.__name__)
        if ch is None:
            cache = (self.n_chunks + 2) * CHUNK * 8 if self._cache_bytes is None else int(self._cache_bytes)
            dtype = self.dtype if self.dtype in DTYPES else "cf32_le"
            ch = Channelizer.from_file(self.path, dtype, self.rate, self.fc, xp=xp, max_samples=self.max_samples,
                                       cache_bytes=cache, start=self.start)
            self._channelizers[xp.__name__] = ch
        return ch

    def extract_device(self, f_abs_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        """`extract` on the channelizer's backend (CuPy arrays when the backend is "cupy"); the legacy path when the
        backend is legacy."""
        if self.backend in (None, "legacy"):
            return self.extract(f_abs_center, bw, oversample, t0, t1)
        return self.channelizer().extract(f_abs_center, bw, oversample, t0, t1)

    def free(self) -> None:
        """Drop the cached chunk spectra (legacy and channelizer, and those of whole())."""
        self._ffts.clear()
        self._staging = None
        for ch in self._channelizers.values():
            ch.free()
        self._channelizers.clear()
        if self._whole is not None:
            self._whole.free()
            self._whole = None

    def extract(self, f_abs_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        """Band-pass + mix + decimate by overlap-save FFT: returns (y complex64, fs, t_start_s). NumPy arrays, except
        inside a stage-2/3 call on the device engine (core.stage_engine) with the CuPy backend: the channelizer's own
        CuPy arrays (the same values, without the copy to the host)."""
        if self.backend not in (None, "legacy"):
            from . import stage_engine
            from .backend import to_host
            y, fs, ts = self.channelizer().extract(f_abs_center, bw, oversample, t0, t1)
            return (y if stage_engine.device_arrays() else to_host(y)), fs, ts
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


def prefetch_cuts(items) -> int:
    """Phase 8P: on the device engine, inside a stage call (core.stage_engine.device_arrays), cut every (emission, fc, bw,
    oversample) of `items` that its emission has not cut yet, one Channelizer.extract_many per recording, into the
    emission's cache under the key Emission.extract_cached reads (which then applies its own rules: min_s, whole()).
    The recording is a CaptureIQ on the CuPy backend, or a window view of one (the live loop's WindowSource: `base`,
    `w0`, `w1`, mapped as WindowSource.extract maps them). Returns the number of cuts made. On the host engine nothing
    is done: every cut is made alone, as the reference makes it (NumPy's FFT over several rows is not bit-for-bit the
    FFT of each row alone; CuPy's cuFFT gave identical rows here, phase 8P report)."""
    from . import stage_engine
    if not stage_engine.device_arrays():
        return 0
    groups: dict = {}
    for em, fc, bw, oversample in items:
        key = em.cut_key(fc, bw, oversample)
        if key in em.cache:
            continue
        src = em.source
        if isinstance(src, CaptureIQ):
            base, off, req = src, 0.0, (fc, bw, oversample, em.t0, em.t1)
        elif isinstance(getattr(src, "base", None), CaptureIQ) and hasattr(src, "w0") and hasattr(src, "w1"):
            base, off = src.base, float(src.w0)
            a = src.w0 + max(0.0, em.t0)
            b = src.w1 if em.t1 is None else min(src.w0 + em.t1, src.w1)
            req = (fc, bw, oversample, a, max(a, b))
        else:
            continue
        if base.backend != "cupy":
            continue
        groups.setdefault(id(base), (base, []))[1].append((em, key, req, off))
    n = 0
    for base, lst in groups.values():
        for (em, key, _, off), (y, fs, ts) in zip(lst, base.channelizer().extract_many([r for _, _, r, _ in lst])):
            em.cache[key] = (y, fs, ts - off)
            n += 1
    return n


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
        """Same contract as CaptureIQ.extract: (y complex64 at fs ~ oversample x bw, fs, t_start_s). Inside a stage-2/3
        call on the device engine (core.stage_engine) with the CuPy backend the cut is uploaded (one copy of the band,
        not of the snippet)."""
        y, fs, ts = self._extract(f_center, bw, oversample, t0, t1)
        from . import stage_engine
        if stage_engine.device_arrays():
            from .backend import default_xp, to_xp
            xp = default_xp()
            if xp is not np:
                y = to_xp(y, xp)
        return y, fs, ts

    def _extract(self, f_center: float, bw: float, oversample: float, t0: float, t1: float | None):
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
