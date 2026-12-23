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
* on CuPy the chunks are read, unpacked and transformed DEVICE_CHUNKS at a time, and the pieces of all chunks and requests of one decimation share one gather,
  one batched inverse FFT and one placing kernel (`_extract_device`, phase 13S); NumPy goes chunk by chunk, the exact reference;
* the reader memory-maps ci16_le / cf32_le (and the other legacy types) and moves each raw chunk to the device
  once, converting int16 to complex64 there; an in-memory NumPy or CuPy array works as a source too.

    ch = Channelizer.from_file("cap.sigmf-data", "ci16_le", rate=50e6, fc=2.44e9)          # device = default_xp()
    (y1, fs1, t1), (y2, fs2, t2) = ch.extract_many([(2.402e9, 2e6), (2.426e9, 2e6, 2.5, 0.0, 0.1)])
    y, fs, t0 = ch.extract(2.480e9, 2e6)                                                    # IQSource protocol

A source that is neither a file nor an array subclasses `Channelizer` and overrides `make_spectra(k, n)`, the one place chunk spectra come from
(integrations.argus.stream puts them together from snippets).

`ch.stats` counts chunk FFTs, cache hits, inverse-FFT calls and rows, and host-to-device bytes.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .backend import HAVE_CUPY, default_xp, on_gpu
from .types import OutOfSpan

CHUNK = 1 << 20                 # overlap-save chunk (samples)
GUARD = 1 << 13                 # samples discarded at both ends of every chunk
HOP = CHUNK - 2 * GUARD         # new samples per chunk
MAX_SAMPLES = 64 << 20          # samples of a capture used (legacy limit: 0.26 s at 250 MSps)
MAX_Q = CHUNK // 32             # largest decimation (32 output samples per chunk)
DEVICE_CHUNKS = 8               # chunks read and transformed at once on CuPy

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
        self._file: tuple | None = None                           # (path, byte of sample 0) of a memory-mapped source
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
        first = max(0, int(start)) * per
        mm = np.memmap(path, dtype=np_t, mode="r")[first:]
        ch = cls(mm, rate, fc, per, path=path, dtype=dtype, **kw)
        ch._file = (path, first * mm.itemsize)
        return ch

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
        if xp is not np:
            return self._extract_device(plans, wgroups)
        groups = []                                              # (plan, request ids, output buffer, k_off)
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
        """One chunk spectrum, all active window groups of one decimation: gather, inverse FFT, rotate, place (NumPy)."""
        M = CHUNK // q
        jj = self._jj.get(q)
        if jj is None:
            jj = self._jj[q] = np.concatenate([np.arange(M // 2), np.arange(CHUNK - M // 2, CHUNK)]).astype(np.int64)
        koff = np.concatenate([grp[3] for grp, _ in active]) if len(active) > 1 else active[0][0][3]
        offs = np.cumsum([0] + [len(grp[1]) for grp, _ in active])
        n_rows = int(offs[-1])
        # rows per inverse FFT: gather (8 B) + index (<= 8 B) + transform output (8 B) per bin
        step = max(1, self.max_batch_bytes // (24 * M))
        phase = _phase(koff, s)
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            Y = np.fft.ifft(X[(koff[r0:r1, None] + jj[None, :]) & (CHUNK - 1)], axis=-1)
            self.stats["iffts"] += 1
            self.stats["ifft_rows"] += r1 - r0
            for (grp, (src, dst, cnt)), o0, o1 in zip(active, offs[:-1], offs[1:]):
                a, b = max(r0, int(o0)), min(r1, int(o1))
                if b <= a:
                    continue
                p0, _, buf, _ = grp
                piece = Y[a - r0: b - r0, p0.g + src: p0.g + src + cnt] / q      # legacy order of operations: (ifft / q) * phase
                piece *= phase[a:b, None]
                buf[a - int(o0): b - int(o0), dst: dst + cnt] = piece

    def _extract_device(self, plans: list, wgroups: dict) -> list:
        """extract_many on CuPy (phase 13S). A piece is one request's share of one chunk. The pieces of all chunks and all window groups of one
        decimation go through the device together: one kernel gathers their bins, one batched inverse FFT, one kernel rotates each and writes it to its place in
        its output. Before, every chunk had its own ten kernels per decimation and one more per window group: 23,760 for one second at 491.52 MSps."""
        xp = self.xp
        bufs: list = [None] * len(plans)
        rows: dict[int, list] = {}                                # decimation -> pieces (chunk, request, address of its output, src, dst, cnt)
        for ids in wgroups.values():
            p0 = plans[ids[0]]
            buf = xp.empty((len(ids), p0.n_out), dtype=xp.complex64)      # the pieces tile it exactly
            for r, i in enumerate(ids):
                bufs[i] = buf[r]
            for k in range(p0.k_first, p0.k_last + 1):
                pc = p0.piece(k)
                if pc is not None:
                    rows.setdefault(p0.q, []).extend((k, i, buf.data.ptr + r * buf.strides[0], *pc) for r, i in enumerate(ids))
        keep = self.cache_chunks                                  # chunk spectra held at once
        chunks = sorted({p[0] for ps in rows.values() for p in ps})
        for c0 in range(0, len(chunks), keep):
            here = chunks[c0: c0 + keep]
            X = dict(zip(here, self.chunk_ffts(here)))
            for q, ps in rows.items():
                mine = sorted((p for p in ps if p[0] in X), key=lambda p: p[0]) if len(chunks) > keep else ps
                step = max(1, self.max_batch_bytes // (16 * (CHUNK // q)))
                for r0 in range(0, len(mine), step):
                    self._serve_device(X, q, mine[r0: r0 + step], plans)
        return [(bufs[i], p.fs, p.t_start) for i, p in enumerate(plans)]

    def _serve_device(self, X: dict, q: int, pieces: list, plans: list) -> None:
        import cupy as cp
        import cupyx.scipy.fft as cfft
        M, n = CHUNK // q, len(pieces)
        k, req, dst0, src, dst, cnt = (np.array(v, dtype=np.int64) for v in zip(*pieces))
        koff = np.array([plans[i].k_off for i in req], dtype=np.int64)
        g = plans[req[0]].g
        t = np.empty(n, dtype=[("X", "<u8"), ("out", "<u8"), ("koff", "<i8"), ("src", "<i8"), ("cnt", "<i8"), ("re", "<f4"), ("im", "<f4")])
        t["X"] = [X[int(c)].data.ptr for c in k]
        t["out"], t["koff"], t["src"], t["cnt"] = dst0 + 8 * dst, koff & (CHUNK - 1), g + src, cnt
        ph = _phase(koff, k * HOP - GUARD) / np.float32(q * M)    # 1 / q and the 1 / M of the inverse FFT are powers of two: exact in the rotation
        t["re"], t["im"] = ph.real, ph.imag
        table = cp.asarray(t.view(np.uint8))
        Y = cp.empty((n, M), dtype=cp.complex64)
        mod = _device_module()
        mod.get_function("nacw_gather_bins")(((n * M + 255) // 256,), (256,), (table, np.int32(M), np.int64(n), Y))
        Y = cfft.ifft(Y, axis=-1, norm="forward", overwrite_x=True)          # unscaled
        w = int(cnt.max())
        mod.get_function("nacw_place_pieces")((((w + 255) // 256) * n,), (256,), (table, Y, np.int32(M), np.int32((w + 255) // 256)))
        self.stats["iffts"] += 1
        self.stats["ifft_rows"] += n

    # ------------------------------------------------------------------------------------------- chunks
    def chunk_fft(self, k: int):
        """FFT of chunk k (input samples [k * hop - GUARD, k * hop - GUARD + CHUNK), zero outside the data) on the
        backend, from the LRU cache when it is there."""
        return self.chunk_ffts([k])[0]

    def chunk_ffts(self, ks) -> list:
        """The spectra of the chunks `ks`, taken in this order: from the LRU cache, else from `make_spectra` (up to `chunk_run` missing neighbours in one
        call on CuPy). Every band, every spectrum a caller reads and both backends come through here."""
        ks, out, i = [int(k) for k in ks], [], 0
        while i < len(ks):
            X = self._ffts.get(ks[i])                             # looked up when its turn comes: making one chunk may have made, or evicted, another
            if X is not None:
                self._ffts.move_to_end(ks[i])
                self.stats["cache_hits"] += 1
                out.append(X)
                i += 1
                continue
            n = 1
            while self.xp is not np and n < self.chunk_run and i + n < len(ks) and ks[i + n] == ks[i] + n and ks[i + n] not in self._ffts:
                n += 1
            made = self.make_spectra(ks[i], n)
            if len(made) != n:
                raise ValueError(f"make_spectra({ks[i]}, {n}) gave {len(made)} spectra")
            for k, X in zip(ks[i: i + n], made):
                X = self.xp.ascontiguousarray(X, dtype=self.xp.complex64)       # the kernels read it by address
                if X.shape != (CHUNK,):
                    raise ValueError(f"make_spectra: chunk {k} has shape {X.shape}, not ({CHUNK},)")
                self._ffts[k] = X
                self.stats["chunk_ffts"] += 1
                out.append(X)
                while len(self._ffts) > self.cache_chunks:
                    self._ffts.popitem(last=False)
            i += n
        return out

    # THE SEAM. Where the spectra come from: a subclass whose samples are not in a file or an array overrides `make_spectra` (and sets `chunk_run` = 1 when
    # making a chunk changes what it makes next) and nothing else. `chunk_fft` and `chunk_ffts` own the cache and the counts, and must not be overridden
    # (`__init_subclass__` refuses it): the extraction asks for many chunks at once and would go around an override of either one.
    chunk_run = DEVICE_CHUNKS

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        for name in ("chunk_fft", "chunk_ffts"):
            if name in cls.__dict__:
                raise TypeError(f"{cls.__name__} overrides Channelizer.{name}: override make_spectra, through which every path takes its spectra")

    def make_spectra(self, k: int, n: int):
        """The spectra of the n consecutive chunks k .. k + n - 1, not cached yet: n arrays (or the rows of one) of CHUNK complex64 on `self.xp`. Here:
        read from the recording and transformed (n is 1 on NumPy, at most `chunk_run` on CuPy)."""
        return [self._transform(k)] if self.xp is np else self._transform_device(k, n)

    def _transform(self, k: int):
        s = k * HOP - GUARD
        a, b = max(s, 0), min(s + CHUNK, self.n)
        buf = np.zeros(CHUNK, dtype=np.complex64)
        if b > a:
            buf[a - s: b - s] = self._read(a, b)
        return fft_row(buf, np)

    def _transform_device(self, k: int, n: int):
        """The spectra of chunks k .. k + n - 1 as the rows of one array: their samples cross to the device in one copy and are cut there."""
        import cupy as cp
        import cupyx.scipy.fft as cfft
        s = k * HOP - GUARD
        a = max(s, 0)
        b = max(a, min(s + (n - 1) * HOP + CHUNK, self.n))
        ints = self._per == 2 and self._raw.dtype == np.int16
        raw = self._raw_device(a, b) if ints else self._read(a, b) if b > a else cp.zeros(1, dtype=cp.complex64)
        x = cp.empty((n, CHUNK), dtype=cp.complex64)
        _device_module().get_function("nacw_cut_chunks_i16" if ints else "nacw_cut_chunks_c64")(
            (n * (CHUNK // 256),), (256,), (raw, np.int64(s - a), np.int64(HOP), np.int64(b - a), np.int64(CHUNK), x))
        return cfft.fft(x, axis=-1, overwrite_x=True)

    def _raw_device(self, a: int, b: int):
        """The raw values of samples [a, b) on the device: one copy, out of page-locked memory (three times as fast as from the mapped file here)."""
        import cupy as cp
        raw = self._raw[self._per * a: self._per * b]
        if on_gpu(raw):
            return cp.ascontiguousarray(raw)
        if raw.size == 0:
            return cp.zeros(self._per, dtype=raw.dtype)
        self.stats["h2d_bytes"] += raw.nbytes
        if self._file is not None:                                # read, not mapped: no page fault per 4 kB
            return file_to_device(self._file[0], self._file[1] + self._per * a * raw.itemsize, raw.size, raw.dtype)
        from cupyx import empty_pinned
        host = empty_pinned(raw.size, dtype=raw.dtype)            # from CuPy's pool of page-locked memory: kept between calls
        np.copyto(host, raw)
        out = cp.asarray(host)
        cp.cuda.get_current_stream().synchronize()                # host goes back to the pool
        return out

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


def file_to_device(path, offset: int, count: int, dtype):
    """`count` values of `dtype` from byte `offset` of a file, on the device: read into page-locked memory and copied once."""
    import cupy as cp
    from cupyx import empty_pinned
    host = empty_pinned(count, dtype=dtype)
    with open(path, "rb", buffering=0) as f:
        f.seek(offset)
        view, got = memoryview(host).cast("B"), 0
        while got < len(view):
            m = f.readinto(view[got:])
            if not m:
                raise OSError(f"{path}: {len(view) - got} bytes short")
            got += m
    out = cp.asarray(host)
    cp.cuda.get_current_stream().synchronize()                    # host goes back to the pool of page-locked memory
    return out


def _phase(koff, s):
    """exp(-2j pi k_off s / CHUNK), the legacy expression: evaluated in float64 complex and rounded to complex64 (host arrays)."""
    return np.exp((-2j * np.pi * koff) * s / CHUNK).astype(np.complex64)


# FFTs on CuPy go through `cupyx.scipy.fft` on purpose: with nvmath-python installed (CuPy 14, CUDA 13, aarch64 GB10), `cupy.fft` offers every transform
# to nvmath first, which refuses to start here (its driver / library version check fails) and costs 1.4 to 5 ms a call before CuPy uses its own plan.
# cupyx.scipy.fft goes straight to cuFFT and returns the identical values.
def fft_row(a, xp):
    """Forward FFT of one row on `xp`, complex64 (public: subclasses that make spectra use it too)."""
    if xp is np:
        X = np.fft.fft(a)
    else:
        import cupyx.scipy.fft as cfft
        X = cfft.fft(a)
    return X if X.dtype == xp.complex64 else X.astype(xp.complex64)


_DEVICE_SRC = r"""
#include <cupy/complex.cuh>
struct Piece { const complex<float>* X; complex<float>* out; long long koff, src, cnt; float re, im; };
extern "C" __global__ void nacw_gather_bins(const Piece* t, int M, long long n, complex<float>* Y) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n * M) return;
    const long long r = i / M;
    const int j = (int)(i - r * M);
    const long long bin = t[r].koff + (j < M / 2 ? j : CHUNK - M + j);       // the M / 2 lowest and the M / 2 highest bins about the band's centre
    Y[i] = t[r].X[bin & (CHUNK - 1)];
}
extern "C" __global__ void nacw_place_pieces(const Piece* t, const complex<float>* Y, int M, int blocks) {
    const int r = blockIdx.x / blocks;
    const long long j = (long long)(blockIdx.x - (unsigned int)r * blocks) * 256 + threadIdx.x;
    if (j >= t[r].cnt) return;
    const complex<float> v = Y[(long long)r * M + t[r].src + j];
    const float a = v.real(), b = v.imag(), c = t[r].re, d = t[r].im;                  // the complex product, rounded as cupy.multiply rounds it
    t[r].out[j] = complex<float>(__fmaf_rn(a, c, -__fmul_rn(b, d)), __fmaf_rn(b, c, __fmul_rn(a, d)));
}
template <typename T> __device__ void cut(const T* raw, long long first, long long hop, long long n, long long len, complex<float>* x) {
    const unsigned int bpc = (unsigned int)(len / 256), c = blockIdx.x / bpc;
    const long long j = (long long)(blockIdx.x - c * bpc) * 256 + threadIdx.x, i = first + c * hop + j;
    complex<float> v(0.0f, 0.0f);
    if (i >= 0 && i < n) v = complex<float>((float)raw[2 * i], (float)raw[2 * i + 1]);
    x[c * len + j] = v;
}
extern "C" __global__ void nacw_cut_chunks_i16(const short* raw, long long first, long long hop, long long n, long long len, complex<float>* x) { cut<short>(raw, first, hop, n, len, x); }
extern "C" __global__ void nacw_cut_chunks_c64(const float* raw, long long first, long long hop, long long n, long long len, complex<float>* x) { cut<float>(raw, first, hop, n, len, x); }
"""


@lru_cache(maxsize=1)
def _device_module():
    import cupy as cp
    return cp.RawModule(code=_DEVICE_SRC.replace("CHUNK", f"{CHUNK}LL"), options=("--std=c++17",))


def _xp_of(a):
    if HAVE_CUPY:
        import cupy
        return cupy.get_array_module(a)
    return np
