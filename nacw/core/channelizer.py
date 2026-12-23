"""Channelizer: cut many bands out of one wideband capture, on NumPy or on the GPU.

The mathematics is that of the legacy `measure_descriptors.CaptureIQ.extract` (overlap-save brick-wall
filter): the capture is cut into chunks of CHUNK = 2^20 samples that overlap by 2 * GUARD (GUARD = 2^13), each
chunk is Fourier transformed once, and a band is served from every chunk spectrum by

    rotating the spectrum so the band centre sits at bin 0     (bin offset k_off = round((f - fc) / rate * CHUNK))
    keeping the M / 2 lowest and M / 2 highest bins            (M = CHUNK / q, q the power-of-two decimation)
    inverse FFT of length M, divided by q
    a phase rotation exp(-2j pi k_off s / CHUNK), s = chunk start, so the mixer is continuous in absolute time
    dropping GUARD / q samples at both ends (the brick-wall filter's wrap-around)

and the pieces of consecutive chunks are concatenated and trimmed to the requested time window. Like the
legacy code the bin rotation is cyclic: a band that runs over the capture's edge wraps around to the other
side of the spectrum (pass `strict=True` to get `OutOfSpan` instead).

What differs from the legacy class is how the work is organised:

* the chunk spectra are computed once on the active backend and kept in a bounded LRU cache of device arrays,
  so every band of a capture (and a later, second look at one of them) reuses them;
* `extract_many(requests)` serves a list of `(f_center, bw, oversample, t0, t1)` in ONE pass over the chunks;
  per chunk, all requests with the same decimation q share one gather (the bin rotation is index arithmetic,
  `(k_off + j) mod CHUNK`) and one batched inverse FFT;
* the reader memory-maps ci16_le / cf32_le (and the other legacy types) and moves each raw chunk to the device
  once, converting int16 to complex64 there; an in-memory NumPy or CuPy array works as a source too.

    ch = Channelizer.from_file("cap.sigmf-data", "ci16_le", rate=50e6, fc=2.44e9)          # device = default_xp()
    (y1, fs1, t1), (y2, fs2, t2) = ch.extract_many([(2.402e9, 2e6), (2.426e9, 2e6, 2.5, 0.0, 0.1)])
    y, fs, t0 = ch.extract(2.480e9, 2e6)                                                    # IQSource protocol

`ch.stats` counts chunk FFTs, cache hits, inverse-FFT calls and rows, and host-to-device bytes.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backend import HAVE_CUPY, default_xp, on_gpu
from .types import OutOfSpan

CHUNK = 1 << 20                 # overlap-save chunk (samples)
GUARD = 1 << 13                 # samples discarded at both ends of every chunk
HOP = CHUNK - 2 * GUARD         # new samples per chunk
MAX_SAMPLES = 64 << 20          # samples of a capture used (legacy limit: 0.26 s at 250 MSps)
MAX_Q = CHUNK // 32             # largest decimation (32 output samples per chunk)

# SigMF datatype -> (raw dtype, values per complex sample); the legacy table of common_waveforms_look_up
DTYPES = {"ci16_le": ("<i2", 2), "ci16": ("<i2", 2), "cf32_le": ("<c8", 1), "cf32": ("<c8", 1),
          "cf64_le": ("<c16", 1), "cf64": ("<c16", 1), "ci8": ("i1", 2), "ci8_le": ("i1", 2)}


def decimation(rate: float, bw: float, oversample: float = 2.5) -> int:
    """The legacy rule: the largest power of two q with rate / q >= 2 * oversample * bw ... precisely, q doubles
    while rate / (2 q) >= oversample * bw and 2 q <= CHUNK / 32."""
    q = 1
    target = oversample * bw
    while rate / (q * 2) >= target and q * 2 <= MAX_Q:
        q *= 2
    return q


@dataclass(frozen=True)
class _Plan:
    """Everything a request needs, computed exactly as the legacy extract does."""

    q: int
    fs: float
    M: int            # inverse-FFT length
    k_off: int        # bin offset of the band centre
    n0: int
    n1: int
    k_first: int
    k_last: int
    g: int            # guard samples dropped at each end of a piece (0 when the piece is not trimmed)
    L: int            # samples a chunk contributes to the concatenation
    lo: int           # output = concatenation[lo:lo + n_out]
    n_out: int
    t_start: float

    def piece(self, k: int) -> tuple[int, int, int] | None:
        """For chunk k: (first sample inside the trimmed piece, first output sample, count), or None."""
        c = k - self.k_first
        a = max(self.lo, c * self.L)
        b = min(self.lo + self.n_out, (c + 1) * self.L)
        if b <= a:
            return None
        return a - c * self.L, a - self.lo, b - a


class Channelizer:
    """Band extraction from one wideband recording or array (see the module docstring)."""

    def __init__(self, raw, rate: float, fc: float, per: int, xp=None, max_samples: int = MAX_SAMPLES,
                 cache_bytes: int = 256 << 20, max_batch_bytes: int = 256 << 20, path: Path | None = None,
                 dtype: str = ""):
        self.xp = default_xp() if xp is None else xp
        self.rate, self.fc = float(rate), float(fc)
        self._raw, self._per = raw, int(per)
        self.path, self.dtype = path, dtype
        self.n_total = len(raw) // self._per
        self.n = int(min(self.n_total, max_samples))
        self.hop = HOP
        self.n_chunks = max(1, int(math.ceil(self.n / self.hop)))
        self.cache_chunks = max(1, int(cache_bytes) // (CHUNK * 8))
        self.max_batch_bytes = int(max_batch_bytes)
        self._ffts: OrderedDict[int, object] = OrderedDict()
        self._jj: dict[int, object] = {}
        self.stats = {"chunk_ffts": 0, "cache_hits": 0, "iffts": 0, "ifft_rows": 0, "h2d_bytes": 0}

    # ------------------------------------------------------------------------------------------- constructors
    @classmethod
    def from_file(cls, path, dtype: str, rate: float, fc: float, start: int = 0, **kw) -> "Channelizer":
        """Memory-map a raw IQ file (SigMF datatypes ci16_le, cf32_le, also cf64_le, ci8 and the un-suffixed
        aliases). Only the first `max_samples` samples from sample `start` on are used, as in the legacy reader."""
        if dtype not in DTYPES:
            raise ValueError(f"unsupported IQ datatype {dtype!r} (supported: {', '.join(DTYPES)})")
        np_t, per = DTYPES[dtype]
        path = Path(path)
        mm = np.memmap(path, dtype=np_t, mode="r")[max(0, int(start)) * per:]
        return cls(mm, rate, fc, per, path=path, dtype=dtype, **kw)

    @classmethod
    def from_sigmf(cls, meta_path, **kw) -> "Channelizer":
        """Open `<stem>.sigmf-meta` / `<stem>.sigmf-data` (datatype, sample rate and the first capture's frequency)."""
        meta_path = Path(meta_path)
        meta = json.loads(meta_path.read_text())
        g = meta["global"]
        fc = float(meta.get("captures", [{}])[0].get("core:frequency", 0.0))
        data = meta_path.with_suffix(".sigmf-data")
        return cls.from_file(data, g["core:datatype"], float(g["core:sample_rate"]), fc, **kw)

    @classmethod
    def from_array(cls, iq, rate: float, fc: float, xp=None, **kw) -> "Channelizer":
        """A complex array (NumPy or CuPy, any complex dtype) as the source. A CuPy source is sliced in place
        (no transfer); a NumPy source is moved to the device chunk by chunk when the backend is CuPy."""
        if xp is None:
            xp = _xp_of(iq) if on_gpu(iq) else default_xp()
        return cls(iq, rate, fc, 1, xp=xp, dtype="array", **kw)

    # ------------------------------------------------------------------------------------------- IQSource
    @property
    def duration(self) -> float:
        return self.n / self.rate

    def extract(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None,
                strict: bool = False):
        """Band-pass around the absolute frequency `f_center`, mix to 0 Hz and decimate by the power of two that
        keeps about `oversample * bw`: returns `(y complex64, fs, t_start_s)` on the channelizer's backend."""
        return self.extract_many([(f_center, bw, oversample, t0, t1)], strict=strict)[0]

    # ------------------------------------------------------------------------------------------- planning
    def plan(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None,
             strict: bool = False) -> _Plan:
        """The legacy extract's arithmetic for one request (decimation, bin offset, chunk range, trim)."""
        q = decimation(self.rate, bw, oversample)
        fs = self.rate / q
        M = CHUNK // q
        k_off = int(round((f_center - self.fc) / self.rate * CHUNK))
        n0 = int(t0 * self.rate)
        n1 = self.n if t1 is None else int(min(t1 * self.rate, self.n))
        if strict:
            if abs(f_center - self.fc) + 0.5 * bw > 0.5 * self.rate:
                raise OutOfSpan(f"band {f_center:.6g} Hz +- {bw / 2:.6g} Hz is outside the capture "
                                f"{self.fc:.6g} Hz +- {self.rate / 2:.6g} Hz")
            if n0 < 0 or n0 >= self.n or n1 <= n0:
                raise OutOfSpan(f"time window [{t0}, {t1}) is outside the capture's {self.duration:.6g} s")
        k_first, k_last = n0 // HOP, max(n0, n1 - 1) // HOP
        g = GUARD // q
        trimmed = M > 2 * g
        L = M - 2 * g if trimmed else M
        a = (n0 - k_first * HOP) // q
        b = a + (n1 - n0) // q
        total = (k_last - k_first + 1) * L
        lo = min(max(a, 0), total)
        hi = min(max(b, 0), total)
        return _Plan(q=q, fs=fs, M=M, k_off=k_off, n0=n0, n1=n1, k_first=k_first, k_last=k_last,
                     g=g if trimmed else 0, L=L, lo=lo, n_out=max(hi - lo, 0), t_start=n0 / self.rate)

    # ------------------------------------------------------------------------------------------- extraction
    def extract_many(self, requests, strict: bool = False) -> list:
        """Serve every request `(f_center, bw[, oversample[, t0[, t1]]])` in one pass over the chunks.
        Returns `[(y, fs, t_start), ...]` in request order (y complex64 on the channelizer's backend)."""
        xp = self.xp
        plans = [self.plan(*_req(r), strict=strict) for r in requests]
        # window groups: requests with the same (q, n0, n1) have the same pieces -> one 2-D output buffer
        wgroups: dict[tuple, list[int]] = {}
        for i, p in enumerate(plans):
            wgroups.setdefault((p.q, p.n0, p.n1), []).append(i)
        groups = []                                              # (plan, request ids, output buffer, k_off on device)
        for key, ids in wgroups.items():
            p0 = plans[ids[0]]
            out = xp.empty((len(ids), p0.n_out), dtype=xp.complex64)      # the pieces tile it exactly
            koff = xp.asarray(np.array([plans[i].k_off for i in ids], dtype=np.int64))
            groups.append((p0, ids, out, koff))
        by_q: dict[int, list] = {}
        for grp in groups:
            by_q.setdefault(grp[0].q, []).append(grp)
        chunks = sorted({k for p0, _, _, _ in groups for k in range(p0.k_first, p0.k_last + 1) if p0.piece(k)})
        for k in chunks:
            X = None
            s = k * HOP - GUARD
            for q, grps in by_q.items():
                active = [(grp, pc) for grp in grps for pc in [grp[0].piece(k)] if pc is not None]
                if not active:
                    continue
                if X is None:
                    X = self.chunk_fft(k)
                self._serve(X, s, q, active)
        out = [None] * len(plans)
        for p0, ids, buf, _ in groups:
            for r, i in enumerate(ids):
                out[i] = (buf[r], plans[i].fs, plans[i].t_start)
        return out

    def _serve(self, X, s: int, q: int, active: list) -> None:
        """One chunk spectrum, all active window groups of one decimation: gather, inverse FFT, rotate, place."""
        xp = self.xp
        M = CHUNK // q
        jj = self._jj.get(q)
        host = xp is np
        itype = np.int64 if host else np.int32            # CHUNK < 2^31: 32-bit gather indices halve the traffic
        if jj is None:
            jj = xp.asarray(np.concatenate([np.arange(M // 2), np.arange(CHUNK - M // 2, CHUNK)]).astype(itype))
            self._jj[q] = jj
        koff = xp.concatenate([grp[3] for grp, _ in active]) if len(active) > 1 else active[0][0][3]
        offs = np.cumsum([0] + [len(grp[1]) for grp, _ in active])
        n_rows = int(offs[-1])
        # rows per inverse FFT: gather (8 B) + index (<= 8 B) + transform output (8 B) per bin
        step = max(1, self.max_batch_bytes // (24 * M))
        # the legacy expression, evaluated in float64 complex and rounded to complex64
        phase = xp.exp((-2j * np.pi * koff) * s / CHUNK).astype(xp.complex64)
        if not host:
            phase = phase / xp.complex64(q)              # fold 1 / q into the rotation: one fused pass per piece
        kidx = koff if host else koff.astype(itype)
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            idx = (kidx[r0:r1, None] + jj[None, :]) & (CHUNK - 1)
            Y = _ifft_rows(X[idx], xp)
            del idx
            self.stats["iffts"] += 1
            self.stats["ifft_rows"] += r1 - r0
            for (grp, (src, dst, cnt)), o0, o1 in zip(active, offs[:-1], offs[1:]):
                a, b = max(r0, int(o0)), min(r1, int(o1))
                if b <= a:
                    continue
                p0, _, buf, _ = grp
                src_v = Y[a - r0: b - r0, p0.g + src: p0.g + src + cnt]
                dst_v = buf[a - int(o0): b - int(o0), dst: dst + cnt]
                if host:                                 # legacy order of operations: (ifft / q) * phase
                    piece = src_v / q
                    piece *= phase[a:b, None]
                    dst_v[...] = piece
                else:                                    # ifft * (phase / q), written in place: one kernel
                    xp.multiply(src_v, phase[a:b, None], out=dst_v)

    # ------------------------------------------------------------------------------------------- chunks
    def chunk_fft(self, k: int):
        """FFT of chunk k (input samples [k * hop - GUARD, k * hop - GUARD + CHUNK), zero outside the data) on the
        backend, from the LRU cache when it is there."""
        X = self._ffts.get(k)
        if X is not None:
            self._ffts.move_to_end(k)
            self.stats["cache_hits"] += 1
            return X
        xp = self.xp
        s = k * HOP - GUARD
        a, b = max(s, 0), min(s + CHUNK, self.n)
        if b > a:
            x = self._read(a, b)
            if a == s and b - a == CHUNK:
                buf = x
            else:
                buf = xp.zeros(CHUNK, dtype=xp.complex64)
                buf[a - s: b - s] = x
        else:
            buf = xp.zeros(CHUNK, dtype=xp.complex64)
        X = _fft_row(buf, xp)
        if X.dtype != xp.complex64:
            X = X.astype(xp.complex64)
        self.stats["chunk_ffts"] += 1
        self._ffts[k] = X
        while len(self._ffts) > self.cache_chunks:
            self._ffts.popitem(last=False)
        return X

    def _read(self, a: int, b: int):
        """Samples [a, b) as complex64 on the backend; the raw values cross to the device once."""
        xp = self.xp
        raw = self._raw[self._per * a: self._per * b]
        if self._per == 2:
            if xp is not np and not on_gpu(raw):
                raw = np.ascontiguousarray(raw)
                self.stats["h2d_bytes"] += raw.nbytes
            raw = xp.asarray(raw)
            x = xp.empty(b - a, dtype=xp.complex64)
            x.real = raw[0::2]
            x.imag = raw[1::2]
            return x
        if xp is not np and not on_gpu(raw):
            raw = np.ascontiguousarray(raw)
            self.stats["h2d_bytes"] += raw.nbytes
        x = xp.asarray(raw)
        return x if x.dtype == xp.complex64 else x.astype(xp.complex64)

    def free(self) -> None:
        """Drop the cached chunk spectra (device memory goes back to the pool)."""
        self._ffts.clear()
        self._jj.clear()


def _req(r) -> tuple:
    """A request as the positional arguments of `plan`: a tuple / list, or an object with attributes."""
    if isinstance(r, (tuple, list)):
        if not 2 <= len(r) <= 5:
            raise ValueError(f"a band request is (f_center, bw[, oversample[, t0[, t1]]]), got {r!r}")
        return tuple(r)
    return (r.f_center, r.bw, getattr(r, "oversample", 2.5), getattr(r, "t0", 0.0), getattr(r, "t1", None))


def _fft_row(a, xp):
    """Forward FFT of one chunk, through `cupyx.scipy.fft` on CuPy for the reason given in _ifft_rows: `cupy.fft.fft` is
    offered to nvmath-python first too, and where nvmath refuses to start (phase 9L, this machine: its driver / library
    version check fails) every call pays 1.4-2.2 ms for the refusal before the same cuFFT plan runs in 0.14 ms. Identical
    values."""
    if xp is np:
        return np.fft.fft(a)
    import cupyx.scipy.fft as cfft
    return cfft.fft(a)


def _ifft_rows(a, xp):
    """Inverse FFT along the last axis, scaled by 1 / n like numpy.fft.ifft.

    On CuPy this goes through `cupyx.scipy.fft` on purpose: with nvmath-python installed (CuPy 14, CUDA 13,
    aarch64 GB10), every *scaled* `cupy.fft` transform (ifft, irfft, norm="ortho") is first offered to nvmath,
    whose plan with the fused scaling callback fails with CUFFT_INTERNAL_ERROR on every call (the failure is not
    cached), costing ~5 ms and a RuntimeWarning per call before CuPy falls back to its own plan. cupyx.scipy.fft
    uses the native cuFFT plan directly and returns the identical result."""
    if xp is np:
        return np.fft.ifft(a, axis=-1)
    import cupyx.scipy.fft as cfft
    return cfft.ifft(a, axis=-1, overwrite_x=True)


def _xp_of(a):
    if HAVE_CUPY:
        import cupy
        return cupy.get_array_module(a)
    return np
