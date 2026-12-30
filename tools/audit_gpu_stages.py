#!/usr/bin/env python3
"""GPU readiness of stages 2 and 3, measured per waveform (phase 8A).

Every registered verifier and demodulator is run three ways on the same samples and the results compared:

    host     the band cut handed over as a NumPy array (what the pipeline does today)
    device   the same samples handed over as a CuPy array, one emission per call
    batch    a stack of emissions as rows of one CuPy array, through the waveform's batched entry point where one exists
             (BATCH below; the per-row result is compared with the same entry point run on one row on the host)

and for each way it records

    the result      verified, log10 Pfa, events; demodulator ok / weak, integrity bits, passes and tries, events; level
    the exception   a stage that fails on device arrays (also when the stage base class swallowed it into "error ...")
    the seconds     per call and per second of signal, after a warm-up call, the device synchronised around every call
    the transfers   device-to-host copies (count, bytes) and host-to-device copies, kernel launches and stream
                    synchronisations, from the CUDA driver itself (CUPTI callbacks, `Cupti`), each attributed to the
                    innermost `nacw` source line that caused it; and, independently, the explicit conversions the code
                    makes (`cupy.asnumpy`, `ndarray.get`, `float()` / `int()` / `bool()` / `.item()` / `.tolist()` of a
                    device array: `ConversionHooks`). CUPTI copies not matched by an explicit conversion are CuPy's own
                    (boolean masks, `nonzero`, `unique`, sizes it must know on the host).

The counting pass is a separate call from the timed ones (the callbacks cost microseconds each).

Sub-commands (results go to JSON lines files; `table` turns them into the report's tables):

    synth   every waveform on its own test transmitter's cases: SNRs relative to the verifier's own minimum test SNR, a
            few seeds; plus a noise-only case
                python tools/audit_gpu_stages.py synth [--waveforms ...] [--seeds 3] [--snrs -6 -3 0 6 20a] --out s.jsonl
    batch   the batched entry points (BATCH) at batch sizes --sizes
    bench   the nine stress captures as tools/bench_ladder.py runs them (stage 1 batched on CuPy), once with stage-2/3
            arrays on the host (today) and once on the device (`CaptureIQ.extract` serving `extract_device` inside
            the ladder); per waveform and stage: calls, seconds, seconds of signal, stage failures; pinned rows
            checked as the bench does. With --record, every stage call of the host run is written out for `real`.
    real    the recorded stage calls replayed on their recording, host against device, as `synth` does
    live    today's stage-2/3 seconds per waveform in the live replays of tools/evaluate_live_realtime.py (host arrays)
    table   markdown tables from the files above (a later record of the same case replaces an earlier one)

Typical use (a conversion package re-running the benchmark and the agreement checks):

    python tools/audit_gpu_stages.py bench --slow --scratch <dir> --record <dir>/calls.jsonl --out <dir>/bench.jsonl
    python tools/audit_gpu_stages.py real --calls <dir>/calls.jsonl --out <dir>/real.jsonl
    python tools/audit_gpu_stages.py synth --waveforms <ids> --out <dir>/synth.jsonl
    python tools/audit_gpu_stages.py table --inputs <dir>/*.jsonl

The tool changes no repository file: hooks are installed at run time and removed afterwards. Run it from the worktree.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import os
import statistics
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

NACW_DIR = str(ROOT / "nacw") + os.sep
SKIP_SITES = (str(ROOT / "nacw" / "core" / "backend.py"),)
CUPTI_LIBS = ("/usr/local/cuda/extras/CUPTI/lib64/libcupti.so", "/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcupti.so",
              "/usr/local/cuda/targets/sbsa-linux/lib/libcupti.so", "/usr/local/cuda/targets/x86_64-linux/lib/libcupti.so",
              "libcupti.so")


# ============================================================================================ where a call comes from
def site_of(frame, depth: int = 0) -> str:
    """'nacw/<path>:<line> <function>' of the innermost frame inside this repository's nacw package (nacw/core/backend.py
    skipped: a transfer there belongs to its caller), walking up from `frame`; '' when no nacw frame is on the stack."""
    f = frame
    while f is not None:
        fn = f.f_code.co_filename
        if fn.startswith(NACW_DIR) and fn not in SKIP_SITES:
            if depth == 0:
                return f"{fn[len(str(ROOT)) + 1:]}:{f.f_lineno} {f.f_code.co_name}"
            depth -= 1
        f = f.f_back
    return ""


# ============================================================================================ CUDA driver counters
class _CBData(ctypes.Structure):
    """CUpti_CallbackData (cupti_callbacks.h)."""
    _fields_ = [("site", ctypes.c_int), ("functionName", ctypes.c_char_p), ("functionParams", ctypes.c_void_p),
                ("functionReturnValue", ctypes.c_void_p), ("symbolName", ctypes.c_char_p), ("context", ctypes.c_void_p),
                ("contextUid", ctypes.c_uint32), ("correlationData", ctypes.c_void_p), ("correlationId", ctypes.c_uint32)]


_CBFUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p)
_DRIVER = 1


class Cupti:
    """Kernel launches, copies and synchronisations as the CUDA driver sees them, through CUPTI's callback API (ctypes; the
    library ships with the CUDA toolkit). Only the driver calls named in `kinds` raise a callback, and only between
    start() and stop(). Each is counted per kind and per `site_of` its Python caller; copies also count bytes (the
    ByteCount of cuMemcpyDtoH* / HtoD*, the third parameter)."""

    def __init__(self, lib: str | None = None):
        self.lib = None
        self.error = ""
        for p in ([lib] if lib else []) + list(CUPTI_LIBS):
            try:
                self.lib = ctypes.CDLL(p)
                self.path = p
                break
            except OSError:
                continue
        if self.lib is None:
            self.error = "libcupti not found"
            return
        self.kind_of: dict[int, str] = {}
        name = ctypes.c_char_p()
        for cbid in range(1, 1200):
            if self.lib.cuptiGetCallbackName(_DRIVER, cbid, ctypes.byref(name)) != 0 or not name.value:
                continue
            n = name.value.decode()
            k = self._kind(n)
            if k:
                self.kind_of[cbid] = k
        self.generic = {cbid for cbid, k in self.kind_of.items() if k == "copy"}
        try:                                      # the direction of a generic cuMemcpy / cuMemcpyAsync: the pointers' memory types
            self.cuda = ctypes.CDLL("libcuda.so.1")
        except OSError:
            self.cuda = None
        self.counts = Counter()
        self.bytes = Counter()
        self.sites: dict[str, Counter] = defaultdict(Counter)
        self.site_bytes: dict[str, Counter] = defaultdict(Counter)
        self.active = False
        self._cb = _CBFUNC(self._callback)
        self.sub = ctypes.c_void_p()
        rc = self.lib.cuptiSubscribe(ctypes.byref(self.sub), self._cb, None)
        if rc != 0:
            self.error = f"cuptiSubscribe returned {rc}"
            self.lib = None

    @staticmethod
    def _kind(n: str) -> str:
        if n.startswith(("cuLaunch", "cuGraphLaunch")):
            return "launch"
        if n.startswith("cuMemcpy") or n.startswith("cuMemcpyAsync"):
            if "DtoH" in n or "AtoH" in n:
                return "d2h"
            if "HtoD" in n or "HtoA" in n:
                return "h2d"
            if "DtoD" in n or "DtoA" in n or "AtoD" in n or "AtoA" in n or "Peer" in n:
                return "d2d"
            return "copy"                         # cuMemcpy / cuMemcpyAsync / 2D / 3D: direction from the pointers only
        if n.startswith(("cuStreamSynchronize", "cuCtxSynchronize", "cuEventSynchronize")):
            return "sync"
        return ""

    @property
    def ok(self) -> bool:
        return self.lib is not None

    def _callback(self, userdata, domain, cbid, data):
        if not self.active:
            return
        d = ctypes.cast(data, ctypes.POINTER(_CBData)).contents
        if d.site != 0:                           # CUPTI_API_ENTER only
            return
        k = self.kind_of.get(cbid)
        if not k:
            return
        if cbid in self.generic and d.functionParams and (d.functionName or b"").decode() in ("cuMemcpy", "cuMemcpy_v2", "cuMemcpyAsync", "cuMemcpy_ptds", "cuMemcpyAsync_ptsz"):
            k = self._direction(d.functionParams)
        site = site_of(sys._getframe(1)) or "(outside nacw)"
        self.counts[k] += 1
        self.sites[k][site] += 1
        if k in ("d2h", "h2d") and d.functionParams:
            nb = ctypes.cast(d.functionParams + 16, ctypes.POINTER(ctypes.c_size_t)).contents.value
            self.bytes[k] += int(nb)
            self.site_bytes[k][site] += int(nb)

    def _memtype(self, ptr: int) -> int:
        """CU_POINTER_ATTRIBUTE_MEMORY_TYPE of a pointer: 1 host, 2 device, 4 unified; 1 for pageable host memory the driver
        does not know (cuPointerGetAttribute fails on it)."""
        if self.cuda is None or not ptr:
            return 0
        v = ctypes.c_uint(0)
        rc = self.cuda.cuPointerGetAttribute(ctypes.byref(v), 2, ctypes.c_uint64(ptr))
        return int(v.value) if rc == 0 else 1

    def _direction(self, params: int) -> str:
        """d2h / h2d / d2d / copy of cuMemcpy(Async)(dst, src, ByteCount, ...)."""
        dst = ctypes.cast(params, ctypes.POINTER(ctypes.c_uint64)).contents.value
        src = ctypes.cast(params + 8, ctypes.POINTER(ctypes.c_uint64)).contents.value
        td, ts = self._memtype(dst), self._memtype(src)
        if ts == 2 and td == 1:
            return "d2h"
        if ts == 1 and td == 2:
            return "h2d"
        if ts == 2 and td == 2:
            return "d2d"
        return "copy"

    def _enable(self, on: int) -> None:
        for cbid in self.kind_of:
            self.lib.cuptiEnableCallback(on, self.sub, _DRIVER, cbid)

    def start(self) -> None:
        self.counts, self.bytes = Counter(), Counter()
        self.sites, self.site_bytes = defaultdict(Counter), defaultdict(Counter)
        if self.ok:
            self._enable(1)
            self.active = True

    def snapshot(self) -> dict:
        """The counts since start() or the last snapshot(), and start again (one stage of a call)."""
        out = {"counts": dict(self.counts), "bytes": dict(self.bytes),
               "sites": {k: dict(v.most_common(12)) for k, v in self.sites.items()},
               "site_bytes": {k: dict(v.most_common(12)) for k, v in self.site_bytes.items()}}
        self.counts, self.bytes = Counter(), Counter()
        self.sites, self.site_bytes = defaultdict(Counter), defaultdict(Counter)
        return out

    def stop(self) -> dict:
        if self.ok:
            self.active = False
            self._enable(0)
        return {"counts": dict(self.counts), "bytes": dict(self.bytes),
                "sites": {k: dict(v.most_common(12)) for k, v in self.sites.items()},
                "site_bytes": {k: dict(v.most_common(12)) for k, v in self.site_bytes.items()}}

    def close(self) -> None:
        if self.ok:
            self.lib.cuptiUnsubscribe(self.sub)
            self.lib = None


# ============================================================================================ explicit conversions
class ConversionHooks:
    """Counts the explicit ways code takes a device array to the host: `ndarray.get` (and through it `cupy.asnumpy` and
    nacw.core.backend.to_host), `float()`, `int()`, `bool()`, `complex()`, `.item()`, `.tolist()`, printing, and NumPy's
    `__array__` (which CuPy refuses: the call fails).
    Patched on the `cupy.ndarray` class for the duration of a `with` block; nested conversions count once."""

    NAMES = ("get", "__float__", "__int__", "__bool__", "__complex__", "item", "tolist", "__array__", "__repr__", "__str__",
             "__format__")              # cupy.ndarray has no __index__: a device scalar used as a size or index raises

    def __init__(self):
        self.counts = Counter()
        self.bytes = Counter()
        self.sites: dict[str, Counter] = defaultdict(Counter)
        self._tl = threading.local()

    @contextlib.contextmanager
    def installed(self):
        import cupy
        cls = cupy.ndarray
        saved = {n: cls.__dict__.get(n) for n in self.NAMES}
        orig = {n: getattr(cls, n) for n in self.NAMES}
        hooks = self

        def make(n):
            fn = orig[n]

            def hooked(self_, *a, **k):
                depth = getattr(hooks._tl, "d", 0)
                if depth == 0:
                    kind = "get" if n == "get" else n.strip("_")
                    hooks.counts[kind] += 1
                    nb = int(self_.nbytes) if n in ("get", "tolist", "__array__", "__repr__", "__str__", "__format__") else int(self_.itemsize)
                    hooks.bytes[kind] += nb
                    hooks.sites[kind][site_of(sys._getframe(1)) or "(outside nacw)"] += 1
                hooks._tl.d = depth + 1
                try:
                    return fn(self_, *a, **k)
                finally:
                    hooks._tl.d = depth
            hooked.__name__ = n
            return hooked
        for n in self.NAMES:
            setattr(cls, n, make(n))
        try:
            yield self
        finally:
            for n in self.NAMES:
                if saved[n] is None:
                    delattr(cls, n)
                else:
                    setattr(cls, n, saved[n])

    def summary(self) -> dict:
        return {"counts": dict(self.counts), "bytes": dict(self.bytes), "n": int(sum(self.counts.values())),
                "sites": {k: dict(v.most_common(8)) for k, v in self.sites.items()}}


# ============================================================================================ device memory
def peak_hook():
    """A CuPy memory hook that follows the bytes held from the memory pool during a `with` block and keeps their peak:
    the working set of a stage call (what bounds the rows of a batch)."""
    from cupy.cuda import memory_hook

    class PoolPeak(memory_hook.MemoryHook):
        name = "PoolPeak"

        def __init__(self):
            self.cur = 0
            self.peak = 0

        def malloc_postprocess(self, **kw):
            self.cur += int(kw.get("mem_size", 0))
            self.peak = max(self.peak, self.cur)

        def free_postprocess(self, **kw):
            self.cur -= int(kw.get("mem_size", 0))
    return PoolPeak()


# ============================================================================================ sources
class CachedSource:
    """An IQSource over another one that serves each band once and then copies of it: on the host (`device=False`, the
    source's `extract`, NumPy) or on the device (`device=True`: the source's `extract_device` when it has one, the same
    samples the host path gets; else the host cut moved over). Cutting is not what is measured here, so the first
    (warm-up) call pays it and the timed calls find the band ready, as a channelizer batch would hand it over. The
    copies keep a stage that edits its input in place from changing the next call's input. `served` lists the
    (samples, fs) of the distinct bands served since the last `reset_served()`."""

    def __init__(self, src, device: bool):
        self.src, self.device = src, bool(device)
        self.rate, self.fc = src.rate, src.fc
        self._cache: dict = {}
        self._whole = None
        self.served: dict = {}

    @property
    def duration(self) -> float:
        return self.src.duration

    def __getattr__(self, name):                  # path, dtype, n, ... of a CaptureIQ (not the memo: see clear_memo)
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.src, name)

    def extract(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        key = (float(f_center), float(bw), float(oversample), float(t0 or 0.0), None if t1 is None else float(t1))
        if key not in self._cache:
            if self.device:
                import cupy
                if hasattr(self.src, "extract_device") and getattr(self.src, "backend", None) == "cupy":
                    y, fs, ts = self.src.extract_device(f_center, bw, oversample, t0, t1)
                else:
                    y, fs, ts = self.src.extract(f_center, bw, oversample, t0, t1)
                y = cupy.asarray(y)
            else:
                y, fs, ts = self.src.extract(f_center, bw, oversample, t0, t1)
                y = np.asarray(y)
            self._cache[key] = (y, fs, ts)
        y, fs, ts = self._cache[key]
        self.served[key] = (int(y.shape[-1]), float(fs))
        return y.copy(), fs, ts

    def whole(self):
        w = getattr(self.src, "whole", None)
        if not callable(w):
            return self
        ws = w()
        if ws is self.src:
            return self
        if self._whole is None:
            self._whole = CachedSource(ws, self.device)
        return self._whole

    def reset_served(self) -> None:
        self.served = {}
        if self._whole is not None:
            self._whole.reset_served()

    def signal_s(self) -> float:
        s = sum(n / fs for n, fs in self.served.values() if fs)
        return s + (self._whole.signal_s() if self._whole is not None else 0.0)

    def clear_memo(self) -> None:
        """Drop the per-source memo (nacw/core/memo.py) so that a repeated call recomputes (LTE keeps its verifier and
        demodulator results there)."""
        for s in (self, self._whole):
            if s is not None and "_nacw_memo" in s.__dict__:
                del s.__dict__["_nacw_memo"]


# ============================================================================================ one stage call, three ways
def _sync_fn(device: bool):
    if not device:
        return lambda: None
    import cupy
    return lambda: cupy.cuda.Device().synchronize()


def summarize(v, d) -> dict:
    """The comparable part of a stage-2 / stage-3 result pair (and the level the ladder gives it at candidate 0.5)."""
    from nacw.pipeline.confidence import ladder
    out: dict = {}
    if v is not None:
        out["v"] = {"attempted": bool(v.attempted), "verified": bool(v.verified),
                    "log10_pfa": None if v.log10_pfa is None else float(v.log10_pfa), "score": _f(v.score),
                    "n_events": None if v.events is None else len(v.events), "error": _error_text(v.evidence),
                    "evidence": str(v.evidence)[:160], "meas": _numeric(v.measurements)}
    if d is not None:
        out["d"] = {"attempted": bool(d.attempted), "ok": bool(d.ok), "weak": bool(d.weak), "integrity_bits": _f(d.integrity_bits),
                    "n_ok": int(d.n_ok), "n_tried": int(d.n_tried), "n_events": None if d.events is None else len(d.events),
                    "payload": getattr(d.payload, "value", str(d.payload)), "error": _error_text(d.evidence),
                    "evidence": str(d.evidence)[:160]}
    try:
        lvl, conf, _ = ladder(0.5, v, d)
        out["level"] = lvl.name.lower()
        out["confidence"] = round(float(conf), 4)
    except Exception as ex:  # noqa: BLE001
        out["level"] = f"error {type(ex).__name__}"
    return out


def _numeric(d: dict) -> dict:
    """The top-level numbers of a measurements dict (what the evidence text and the CSV print)."""
    out = {}
    for k, x in (d or {}).items():
        if isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)):
            continue
        x = float(x)
        out[str(k)] = x if math.isfinite(x) else None
    return out


def _f(x):
    try:
        x = float(x)
    except Exception:  # noqa: BLE001  (a device scalar left in a result is itself a finding)
        return f"non-float {type(x).__name__}"
    return x if math.isfinite(x) else None


def _error_text(ev: str) -> str:
    ev = str(ev or "")
    return ev if ev.startswith("error ") else ""


@contextlib.contextmanager
def exception_recorder(objs_methods):
    """Wrap `obj.method` (instance attribute) so an exception inside it is recorded (type, message, the innermost nacw
    frame and the traceback) and re-raised: the stage base classes turn an exception in verify_iq / demod_iq into an
    "error ..." result, and the report needs the cause."""
    rec: list[dict] = []
    saved = []
    for obj, meth in objs_methods:
        if obj is None:
            continue
        own = obj.__dict__.get(meth)
        fn = getattr(obj, meth)

        def wrapped(*a, __fn=fn, __meth=meth, **k):
            try:
                return __fn(*a, **k)
            except Exception as ex:
                tb = traceback.extract_tb(ex.__traceback__)
                inner = next((f for f in reversed(tb) if f.filename.startswith(NACW_DIR)), tb[-1] if tb else None)
                rec.append({"in": __meth, "type": type(ex).__name__, "msg": str(ex)[:300],
                            "at": f"{inner.filename[len(str(ROOT)) + 1:]}:{inner.lineno} {inner.name}" if inner else "",
                            "tb": "".join(traceback.format_list(tb[-6:]))[-1500:]})
                raise
        setattr(obj, meth, wrapped)
        saved.append((obj, meth, own))
    try:
        yield rec
    finally:
        for obj, meth, own in saved:
            if own is None:
                delattr(obj, meth)
            else:
                setattr(obj, meth, own)


_RECENTS: dict = {"n_modules": -1, "objs": []}


def clear_result_caches() -> None:
    """Empty the result caches a repeated call would otherwise hit: every core.dsp.recent.RecentResults held at module
    level (Bluetooth BR/EDR and LE data keep the last band searches there, keyed by source identity and window) and the
    Wi-Fi front-end and band-cut caches (core.wifi.ofdm_verify._CACHE / _SRC, keyed by the cut array and the source):
    a repeated call must search again to be timed and counted. Constant tables (lru_cache of templates, codes, plans)
    stay warm, as they do in a long run."""
    ov = sys.modules.get("nacw.core.wifi.ofdm_verify")
    if ov is not None:
        ov.clear_cache()
    mods = [m for n, m in list(sys.modules.items()) if n.startswith("nacw.") and m is not None]
    if len(mods) != _RECENTS["n_modules"]:
        from nacw.core.dsp.recent import RecentResults
        _RECENTS["objs"] = [v for m in mods for v in list(vars(m).values()) if isinstance(v, RecentResults)]
        _RECENTS["n_modules"] = len(mods)
    for o in _RECENTS["objs"]:
        o.clear()


def call_stages(wid: str, make_em, sync, run_demod: bool = True, mid=None):
    """Stage 2, then stage 3 when stage 2 verified (or the waveform has no verifier), as cascade.run_stages calls them
    (one BLAS thread): (v, d, seconds of verify, seconds of demod, recorded exceptions, signal seconds, em)."""
    from nacw.core import registry
    from nacw.core.blas import blas_threads
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    em = make_em()
    cand = em.meta.pop("_cand", None)
    clear_result_caches()
    em.source.clear_memo()
    em.source.reset_served()
    v = d = None
    tv = td = 0.0
    with exception_recorder([(ver, "verify_iq"), (dem, "demod_iq")]) as rec, blas_threads(1):
        sync()
        t0 = time.perf_counter()
        try:
            v = ver.verify(em, cand) if ver is not None else None
        except Exception as ex:  # noqa: BLE001
            rec.append({"in": "verify", "type": type(ex).__name__, "msg": str(ex)[:300], "at": _inner(ex),
                        "tb": traceback.format_exc()[-1500:]})
        sync()
        tv = time.perf_counter() - t0
        if mid is not None:
            mid()
        if run_demod and dem is not None and (v is None or v.verified):
            t0 = time.perf_counter()
            try:
                d = dem.demod(em, v)
            except Exception as ex:  # noqa: BLE001
                rec.append({"in": "demod", "type": type(ex).__name__, "msg": str(ex)[:300], "at": _inner(ex),
                            "tb": traceback.format_exc()[-1500:]})
            sync()
            td = time.perf_counter() - t0
    return v, d, tv, td, rec, em.source.signal_s(), em


def _inner(ex) -> str:
    tb = traceback.extract_tb(ex.__traceback__)
    inner = next((f for f in reversed(tb) if f.filename.startswith(NACW_DIR)), tb[-1] if tb else None)
    return f"{inner.filename[len(str(ROOT)) + 1:]}:{inner.lineno} {inner.name}" if inner else ""


class Meter:
    """Runs one (waveform, emission) pair host and device: a warm-up call, `reps` timed calls (median), and on the
    device one counting call under Cupti and ConversionHooks."""

    def __init__(self, reps: int = 3, long_s: float = 1.0, count: bool = True, results_only: bool = False):
        self.reps, self.long_s, self.count, self.results_only = int(reps), float(long_s), bool(count), bool(results_only)
        self.cupti = None
        if count:
            self.cupti = Cupti()
            if not self.cupti.ok:
                print(f"CUPTI unavailable ({self.cupti.error}): only explicit conversions are counted", file=sys.stderr)

    def way(self, wid: str, make_em, device: bool) -> dict:
        sync = _sync_fn(device)
        out: dict = {}
        # warm-up (cuts the band, compiles kernels, builds FFT plans, fills module caches)
        v, d, tv, td, rec, sig, _ = call_stages(wid, make_em, sync)
        out["warm_s"] = round(tv + td, 4)
        out["result"] = summarize(v, d)
        out["exceptions"] = rec
        out["signal_s"] = round(sig, 6)
        if self.results_only:                     # the tolerance study: one call per way, results only
            return out
        reps = self.reps if (tv + td) < self.long_s else 1
        tvs, tds = [], []
        for _ in range(reps):
            v2, d2, tv, td, rec2, _, _ = call_stages(wid, make_em, sync)
            tvs.append(tv)
            tds.append(td)
        out["verify_s"] = round(statistics.median(tvs), 5)
        out["demod_s"] = round(statistics.median(tds), 5) if d is not None else None
        out["reps"] = reps
        out["repeat_same"] = summarize(v2, d2) == out["result"]
        if device and self.count:
            hooks = ConversionHooks()
            parts = []
            cu_ok = self.cupti is not None and self.cupti.ok
            if cu_ok:
                self.cupti.start()
            peak = peak_hook()
            with hooks.installed(), peak:
                v3, d3, tv3, td3, rec3, _, _ = call_stages(wid, make_em, sync, mid=(lambda: parts.append(self.cupti.snapshot())) if cu_ok else None)
            out["pool_peak_mb"] = round(peak.peak / 1e6, 2)
            if cu_ok:
                parts.append(self.cupti.stop())
                out["cupti_v"], out["cupti_d"] = parts[0], parts[1]
                out["cupti"] = {"counts": dict(Counter(parts[0]["counts"]) + Counter(parts[1]["counts"])),
                                "bytes": dict(Counter(parts[0]["bytes"]) + Counter(parts[1]["bytes"])),
                                "sites": {k: dict(Counter(parts[0]["sites"].get(k, {})) + Counter(parts[1]["sites"].get(k, {})))
                                          for k in set(parts[0]["sites"]) | set(parts[1]["sites"])}}
            else:
                out["cupti"] = None
            out["explicit"] = hooks.summary()
            out["counted_s"] = round(tv3 + td3, 4)
            out["counted_same"] = summarize(v3, d3) == out["result"]
        return out

    def close(self):
        if self.cupti is not None:
            self.cupti.close()


def compare(h: dict, g: dict) -> dict:
    """Host result `h` against device result `g` (summarize() dicts): what differs, and the log10 Pfa difference."""
    diffs = []
    dp = None
    hv, gv = h.get("v"), g.get("v")
    if (hv is None) != (gv is None):
        diffs.append("verify result missing on one side")
    elif hv is not None:
        for k in ("attempted", "verified", "n_events"):
            if hv[k] != gv[k]:
                diffs.append(f"v.{k} {hv[k]} -> {gv[k]}")
        if (hv["log10_pfa"] is None) != (gv["log10_pfa"] is None):
            diffs.append(f"v.log10_pfa {hv['log10_pfa']} -> {gv['log10_pfa']}")
        elif hv["log10_pfa"] is not None:
            dp = gv["log10_pfa"] - hv["log10_pfa"]
        if bool(hv["error"]) != bool(gv["error"]):
            diffs.append("v.error " + (gv["error"] or hv["error"])[:100])
    hd, gd = h.get("d"), g.get("d")
    if (hd is None) != (gd is None):
        diffs.append("demod ran on one side only")
    elif hd is not None:
        for k in ("attempted", "ok", "weak", "n_ok", "n_tried", "n_events", "payload"):
            if hd[k] != gd[k]:
                diffs.append(f"d.{k} {hd[k]} -> {gd[k]}")
        hb, gb = hd["integrity_bits"], gd["integrity_bits"]
        if isinstance(hb, float) and isinstance(gb, float) and abs(hb - gb) > 1e-6:
            diffs.append(f"d.integrity_bits {hb:.3f} -> {gb:.3f}")
        elif type(hb) is not type(gb):
            diffs.append(f"d.integrity_bits {hb} -> {gb}")
        if bool(hd["error"]) != bool(gd["error"]):
            diffs.append("d.error " + (gd["error"] or hd["error"])[:100])
    if h.get("level") != g.get("level"):
        diffs.append(f"level {h.get('level')} -> {g.get('level')}")
    meas = {}                                     # printed measurements that move (not a result difference by themselves)
    if hv is not None and gv is not None:
        for k, a in (hv.get("meas") or {}).items():
            b = (gv.get("meas") or {}).get(k)
            if a is None or b is None:
                if (a is None) != (b is None):
                    meas[k] = [a, b]
                continue
            if abs(a - b) > 1e-3 * max(1.0, abs(a)):
                meas[k] = [a, b]
    return {"same": not diffs, "diffs": diffs, "d_log10_pfa": None if dp is None else round(dp, 6), "meas_moved": meas}


# ============================================================================================ synthetic cases
def synth_cases(wid: str, snrs: list, seeds: int, base_seed: int = 7000, noise: bool = True):
    """(name, Case) of a waveform's test transmitter: for each SNR spec (a number relative to the transmitter's
    `verify_min_snr_db`, or "20a" for an absolute 20 dB) `seeds` cases; plus one noise-only case."""
    from nacw.core import registry
    sy = registry.synth(wid)
    out = []
    for spec in snrs:
        s = str(spec)
        snr = float(s[:-1]) if s.endswith("a") else float(sy.verify_min_snr_db) + float(s)
        for k in range(seeds):
            rng = np.random.default_rng(base_seed + 101 * k + int(round(snr * 10)))
            out.append((f"snr{snr:+.1f}/seed{k}", sy.case(rng, snr)))
    if noise:
        from tests._stages import noise_case
        out.append(("noise/seed0", noise_case(wid, np.random.default_rng(base_seed + 99))))
    return out


def emission_factory(case, device: bool):
    """make_em() for a synthetic case: a fresh Emission (empty cache) over one CachedSource per way."""
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    src = CachedSource(SnippetSource(case.iq, case.fs, case.fc_hz), device)
    bw = case.bw_hz

    def make():
        return Emission(source=src, f_lo=case.fc_hz - 0.5 * bw, f_hi=case.fc_hz + 0.5 * bw, snr_db=None)
    return make


def run_synth(a) -> int:
    from nacw.core import registry
    from nacw.core.backend import free_pools, gpu_available
    from tests._stages import WAVEFORMS
    wids = a.waveforms or list(WAVEFORMS)
    device = gpu_available() and not a.host_only
    meter = Meter(reps=a.reps, count=device and not a.no_count and not a.results_only, results_only=a.results_only)
    out = Path(a.out)
    done = _done_keys(out) if a.resume else set()
    with open(out, "a") as fh:
        for wid in wids:
            if registry.synth(wid) is None:
                continue
            for name, case in synth_cases(wid, a.snrs, a.seeds, base_seed=a.base_seed, noise=not a.no_noise):
                if (wid, name) in done:
                    continue
                rec = {"kind": "synth", "waveform": wid, "case": name, "snr_db": case.snr_db, "fs": case.fs,
                       "case_s": round(len(case.iq) / case.fs, 6), "load": machine_load()}
                t0 = time.time()
                rec["host"] = meter.way(wid, emission_factory(case, False), False)
                if device:
                    rec["device"] = meter.way(wid, emission_factory(case, True), True)
                    rec["cmp"] = compare(rec["host"]["result"], rec["device"]["result"])
                    free_pools()
                rec["wall_s"] = round(time.time() - t0, 2)
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                _progress(rec)
    meter.close()
    return 0


def _progress(rec: dict) -> None:
    h, g = rec.get("host", {}), rec.get("device", {})
    hr, gr = h.get("result", {}), g.get("result", {})
    cu = (g.get("cupti") or {}).get("counts", {})
    print(f"{rec['waveform']:24s} {rec.get('case', rec.get('track', ''))!s:22s} host {hr.get('level', '-'):9s} "
          f"{h.get('verify_s', 0):7.3f}+{h.get('demod_s') or 0:6.3f}s | dev {gr.get('level', '-'):9s} "
          f"{g.get('verify_s', 0):7.3f}+{g.get('demod_s') or 0:6.3f}s  d2h {cu.get('d2h', '-')} launch {cu.get('launch', '-')} "
          f"exc {len(g.get('exceptions', []))} {'' if rec.get('cmp', {}).get('same', True) else 'DIFF ' + '; '.join(rec['cmp']['diffs'])[:120]}",
          flush=True)


def _done_keys(path: Path) -> set:
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((r.get("waveform"), r.get("case", r.get("call"))))
    return keys



# ============================================================================================ real captures: the ladder, host and device
BENCH_CAPTURES = {"fm": "n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1", "cell700": "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1",
                  "ism900": "n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "adsb": "n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1",
                  "hdtv": "n320_hdtv_uhf_499-531MHz_c515M_r31p25M_g55_ch1", "wifi5g": "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0",
                  "cell850ul": "n320_cell850_uplink_825-835MHz_narrow_c830M_r10p24M_g60_ch1",
                  "ism2g4n": "n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0",
                  "ism2g4f": "n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0"}       # tools/bench_ladder.CAPTURES
SLOW_CAPTURES = ("ism2g4f",)


@contextlib.contextmanager
def device_ladder(on: bool):
    """Inside cascade.apply_ladder and cascade.add_box_labels (stages 2 / 3 of the file pipeline, coexisting waveforms and
    the box labels' re-scoring included) a CaptureIQ on the CuPy backend serves `extract` from `extract_device`: the
    stages get the channelizer's own device arrays instead of a host copy. Stage 1 (measure_all) is untouched."""
    if not on:
        yield
        return
    from nacw.core.capture import CaptureIQ
    from nacw.pipeline import cascade
    flag = threading.local()
    orig_extract = CaptureIQ.extract

    def extract(self, f_abs_center, bw, oversample=2.5, t0=0.0, t1=None):
        if getattr(flag, "on", 0) and self.backend == "cupy":
            return self.channelizer().extract(f_abs_center, bw, oversample, t0, t1)
        return orig_extract(self, f_abs_center, bw, oversample, t0, t1)

    def scoped(fn):
        def w(*a, **k):
            flag.on = getattr(flag, "on", 0) + 1
            try:
                return fn(*a, **k)
            finally:
                flag.on -= 1
        return w
    saved = (cascade.apply_ladder, cascade.add_box_labels)
    CaptureIQ.extract = extract
    cascade.apply_ladder = scoped(saved[0])
    cascade.add_box_labels = scoped(saved[1])
    try:
        yield
    finally:
        CaptureIQ.extract = orig_extract
        cascade.apply_ladder, cascade.add_box_labels = saved


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return str(x)[:80]


@contextlib.contextmanager
def stage_recorder(calls: list | None, errors: list):
    """Every cascade.run_stages call of a run: its emission (source recording, box, window, spans, SNR gate), candidate
    and result (summarize) into `calls` (None: not kept), and every exception raised inside a verify_iq / demod_iq (which
    the stage base classes turn into an "error ..." result) into `errors`."""
    from nacw.core import registry
    from nacw.pipeline import cascade
    orig = cascade.run_stages

    def run_stages(waveform_id, em, cand=None):
        v, d = orig(waveform_id, em, cand)
        for val in em.cache.values():                 # which arrays the stages were handed (the cuts they cached)
            if isinstance(val, tuple) and val and hasattr(val[0], "shape"):
                cut_types[type(val[0]).__module__.split(".")[0]] += 1
        if calls is not None:
            src = em.source
            calls.append({"waveform": waveform_id, "f_lo": em.f_lo, "f_hi": em.f_hi, "t0": em.t0, "t1": em.t1, "snr_db": em.snr_db,
                          "track": em.track_id, "spans": _jsonable(em.meta.get("spans")),
                          "cand": None if cand is None else {"entry_id": cand.entry_id, "label": cand.label, "score": float(cand.score),
                                                             "waveforms": list(cand.waveforms)},
                          "source": {"path": str(getattr(src, "path", "")), "dtype": getattr(src, "dtype", ""),
                                     "rate": float(getattr(src, "rate", 0.0)), "fc": float(getattr(src, "fc", 0.0)),
                                     "max_samples": int(getattr(src, "max_samples", 0) or 0), "backend": getattr(src, "backend", None)},
                          "result": summarize(v, d)})
        for r in (v, d):
            if r is not None and _error_text(r.evidence):
                errors.append({"waveform": waveform_id, "stage": "verify" if r is v else "demod", "evidence": r.evidence[:200]})
        return v, d
    objs = [(registry.verifier(w), "verify_iq") for w in registry.available("verify")] + \
           [(registry.demodulator(w), "demod_iq") for w in registry.available("demod")]
    cut_types = Counter()
    cascade.run_stages = run_stages
    try:
        with exception_recorder(objs) as rec:
            yield rec
            errors.append({"cut_types": dict(cut_types)})
    finally:
        cascade.run_stages = orig


def run_bench_one(look: str, ladder: str, scratch: Path, calls: list | None) -> dict:
    """One `nacw classify` run of a look (an OTA stress capture with masks M12S, or "<preprocessed root>::<name>"),
    in quick mode (what is pinned), stage 1 batched on CuPy, stages 2 / 3 on host arrays (ladder="host", today) or on device arrays ("device"), timed per
    waveform and stage as tools/bench_ladder.py times them; the pinned rows checked for the nine stress captures."""
    import tempfile

    from nacw import cli
    from nacw.core.backend import free_pools
    from nacw.stage1_lut import measure_batch as mb
    from tools import bench_ladder as bl
    from tests._helpers import ota_root
    if "::" in look:                                  # <preprocessed root>::<look name>[::<raw data root>]
        root, name, *raw = look.split("::")
        args = ["classify", root, "--select", name] + (["--data-root", raw[0]] if raw else [])
        capture = name
    else:
        capture = BENCH_CAPTURES.get(look, look)
        args = ["classify", str(ota_root() / capture), "--masks", "M12S"]
    old = os.environ.get("NACW_BACKEND")
    os.environ["NACW_BACKEND"] = "cupy"
    import cupy
    sync = (lambda: cupy.cuda.Device().synchronize())
    report = Path(tempfile.mkdtemp(prefix=f"{capture[:24]}-{ladder}-", dir=scratch))
    mb.reset_fallbacks()
    errors: list = []
    load0 = machine_load()
    try:
        with bl.instrumented(sync) as (clock, phases), device_ladder(ladder == "device"), stage_recorder(calls, errors) as exc:
            t0 = time.perf_counter()
            try:
                rc = cli.main(args + ["--quick", "--no-write", "--attempt-decode", "--quiet", "--report-dir", str(report), "--measure", "batch"])
            except Exception as ex:  # noqa: BLE001  a device array the pipeline cannot take is a finding
                rc = f"{type(ex).__name__}: {str(ex)[:200]} at {_inner(ex)}"
            total = time.perf_counter() - t0
    finally:
        if old is None:
            os.environ.pop("NACW_BACKEND", None)
        else:
            os.environ["NACW_BACKEND"] = old
        free_pools()
    pinned = capture in BENCH_CAPTURES.values()
    diffs = (bl.check_rows(capture, "batch", report) if rc == 0 else [f"classify returned {rc}"]) if pinned else []
    stages = {f"{w}/{s}": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for (w, s), r in sorted(clock.rows.items())}
    return {"kind": "bench", "mode": "quick", "capture": capture, "ladder": ladder, "rc": rc if isinstance(rc, int) else str(rc), "total_s": round(total, 2),
            "measure_s": round(phases["measure_s"], 2), "ladder_s": round(phases["ladder_s"], 2), "boxes_s": round(phases["boxes_s"], 2),
            "stages_s": round(sum(r["s"] for r in clock.rows.values()), 2), "pinned": pinned, "pinned_ok": pinned and not diffs and mb.fallback_count() == 0,
            "n_diffs": len(diffs), "diffs": diffs[:400], "fallbacks": mb.fallback_count(), "stages": stages,
            "stage_errors": [e for e in errors if "cut_types" not in e][:200], "n_stage_errors": sum(1 for e in errors if "cut_types" not in e),
            "cut_types": next((e["cut_types"] for e in errors if "cut_types" in e), {}), "exceptions": exc[:60], "n_exceptions": len(exc),
            "report": str(report), "load_before": load0, "load_after": machine_load()}


def run_bench(a) -> int:
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    looks = list(a.looks or [k for k in BENCH_CAPTURES if k not in SLOW_CAPTURES or a.slow])
    done = set()
    if a.resume and Path(a.out).exists():
        for line in Path(a.out).read_text().splitlines():
            r = json.loads(line)
            done.add((r["capture"], r["ladder"]))
    for look in looks:
        for ladder in a.ladders:
            cap = BENCH_CAPTURES.get(look, look.split("::")[1] if "::" in look else look)
            if (cap, ladder) in done:
                continue
            calls = [] if (a.record and ladder == "host") else None
            r = run_bench_one(look, ladder, scratch, calls)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            if calls is not None:
                with open(a.record, "a") as fh:
                    for c in calls:
                        c["capture"] = r["capture"]
                        fh.write(json.dumps(c, default=str) + "\n")
            top = sorted(r["stages"].items(), key=lambda kv: -kv[1]["s"])[:4]
            print(f"{r['capture'][:40]:40s} {ladder:6s} measure {r['measure_s']:6.1f} ladder {r['ladder_s']:7.1f} total {r['total_s']:7.1f} "
                  f"rc {r['rc']} pinned {'-' if not r['pinned'] else ('ok' if r['pinned_ok'] else 'DIFF ' + str(r['n_diffs']))} "
                  f"stage errors {r['n_stage_errors']} exceptions {r['n_exceptions']} cpu idle {r['load_before']['cpu_idle']} "
                  f"others {len(r['load_before']['others'])} top: " + ", ".join(f"{k} {v['s']:.1f}" for k, v in top), flush=True)
    return 0


# ============================================================================================ real captures: recorded calls replayed
def select_calls(path: Path, per_group: int, near: int, fill: int = 0) -> list[dict]:
    """The recorded calls worth replaying: per (capture, waveform) up to `per_group` that reached VERIFIED or CONFIRMED and
    up to `near` that did not verify with a bound between -8 and 0 (near the -4 threshold); each distinct emission once.
    `fill`: a group with none of those gets up to `fill` other calls in which the stage ran (attempted)."""
    seen = set()
    groups: dict = defaultdict(lambda: {"good": [], "near": [], "other": []})
    for line in path.read_text().splitlines():
        c = json.loads(line)
        key = (c["capture"], c["waveform"], round(c["f_lo"]), round(c["f_hi"]), c["t0"], c["t1"], json.dumps(c.get("spans")))
        if key in seen:
            continue
        seen.add(key)
        res = c["result"]
        g = groups[(c["capture"], c["waveform"])]
        lp = (res.get("v") or {}).get("log10_pfa")
        if res.get("level") in ("verified", "confirmed"):
            g["good"].append(c)
        elif lp is not None and -8.0 <= lp <= 0.0:
            g["near"].append(c)
        elif (res.get("v") or {}).get("attempted") or (res.get("d") or {}).get("attempted"):
            g["other"].append(c)
    out = []
    for (cap, wid), g in sorted(groups.items()):
        out += g["good"][:per_group] + g["near"][:near]
        if not g["good"] and not g["near"]:
            out += g["other"][:fill]
    return out


def real_factory(call: dict, capiq, device: bool):
    from nacw.core.types import Candidate, Emission
    src = CachedSource(capiq, device)
    spans = [tuple(x) for x in call["spans"]] if call.get("spans") else None
    c = call.get("cand")

    def make():
        cand = Candidate(c["entry_id"], c["label"], c["score"], waveforms=list(c["waveforms"])) if c else None
        meta = {"_cand": cand}
        if spans is not None:
            meta["spans"] = list(spans)
        return Emission(source=src, f_lo=call["f_lo"], f_hi=call["f_hi"], t0=call["t0"], t1=call["t1"], snr_db=call["snr_db"],
                        track_id=call["track"], meta=meta)
    return make


def run_real(a) -> int:
    from nacw.core.backend import free_pools
    from nacw.core.capture import CaptureIQ
    calls = select_calls(Path(a.calls), a.per_group, a.near, a.fill)
    if a.waveforms:
        calls = [c for c in calls if c["waveform"] in a.waveforms]
    print(f"{len(calls)} calls to replay", flush=True)
    meter = Meter(reps=a.reps, count=not a.no_count)
    out = Path(a.out)
    done = _done_keys(out) if a.resume else set()
    caps: dict = {}
    for i, c in enumerate(calls):
        name = f"{c['capture']}#{c['track']}@{c['f_lo'] / 1e6:.4f}-{c['f_hi'] / 1e6:.4f}"
        if (c["waveform"], name) in done:
            continue
        s = c["source"]
        key = s["path"]
        if key not in caps:
            for k in list(caps):                      # one recording's chunk spectra on the device at a time
                caps.pop(k).free()
            free_pools()
            caps[key] = CaptureIQ(Path(s["path"]), s["dtype"], s["rate"], s["fc"], max_samples=s["max_samples"] or (64 << 20), backend="cupy")
        capiq = caps[key]
        rec = {"kind": "real", "waveform": c["waveform"], "call": name, "capture": c["capture"], "recorded": c["result"],
               "box_hz": [c["f_lo"], c["f_hi"]], "load": machine_load()}
        t0 = time.time()
        rec["host"] = meter.way(c["waveform"], real_factory(c, capiq, False), False)
        rec["device"] = meter.way(c["waveform"], real_factory(c, capiq, True), True)
        rec["cmp"] = compare(rec["host"]["result"], rec["device"]["result"])
        rec["host_matches_recording"] = compare(c["result"], rec["host"]["result"])["same"]
        rec["wall_s"] = round(time.time() - t0, 2)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        _progress(dict(rec, case=name[-30:]))
    meter.close()
    return 0


# ============================================================================================ batched entry points
def _rows_list(x):
    return x if isinstance(x, list) else [x]


def _h(a):
    from nacw.core.backend import to_host
    return to_host(a)


def _b_atsc(X, fs, fc):
    from nacw.stage2_verify.waveforms import atsc_tv as s2
    from nacw.stage3_demod.waveforms import atsc_tv as s3
    fe = s2.front_end(X, fs)
    rs = _rows_list(s2.search(fe))
    out = []
    for b, r in enumerate(rs):
        ev = s2.field_events(fe, fs, fc, r, row=b)
        lp = s2.VERIFIER.bound_events(ev, {"log10_hyp": r["log10_hyp"]}) if r["compared"] > 0 else None
        out.append({"verified": lp is not None and lp <= -4.0, "log10_pfa": lp, "n": len(ev),
                    "_demod": (lambda b=b, r=r: s3.decode_window(fe, r["field_phase"], r["parity0"], row=b)["n_ok"])})
    return out


def _b_noaa(X, fs, fc):
    from nacw.stage2_verify.waveforms import noaa_weather_radio as s2
    r = s2.search(s2.front_end(X, fs))
    out = []
    for b in range(int(X.shape[0])):
        good, _, _ = s2.decide(r, b)
        env = float(r["log10_env"][b])
        lp = max(env, s2.LOG10_FLOOR) if good else None
        out.append({"verified": lp is not None and lp <= -4.0, "log10_pfa": lp, "n": int(r["k"][b])})
    return out


def _b_eas(X, fs, fc):
    from nacw.stage2_verify.waveforms import eas_same_afsk as s2
    from nacw.stage3_demod.waveforms import eas_same_afsk as s3
    fe = s2.front_end(X, fs, "narrow")
    ss = s2.search(fe)
    out = []
    for b in range(int(X.shape[0])):
        v = s2.VERIFIER.result_of(fe, ss, b, "narrow", fc)
        out.append({"verified": bool(v.verified), "log10_pfa": v.log10_pfa, "n": len(v.events or []),
                    "_demod": (lambda b=b: int(s3.decode_search(fe, ss, b).n_ok))})
    return out


def _b_hd(X, fs, fc):
    from nacw.stage2_verify.waveforms import hd_radio_fm as s2
    rs = _rows_list(s2.search(s2.front_end(X, fs)))
    return [{"verified": bool(r.get("ok")) and r["best"]["log10_pfa"] <= -4.0, "log10_pfa": r["best"]["log10_pfa"] if r.get("ok") else None,
             "n": int(r.get("n_sym", 0))} for r in rs]


def _b_nr(X, fs, fc):
    from nacw.stage2_verify.waveforms import nr_fr1_dl as s2
    from nacw.stage3_demod.waveforms import nr_fr1_dl as s3
    fe = s2.front_end(X, fs, fc)
    res = _rows_list(s2.search(fe))
    dec = {}

    def demod_all():
        if "o" not in dec:
            dec["o"] = s3.decode_rows(fe, res)
        return dec["o"]
    out = []
    for b, r in enumerate(res):
        best = r["best"]
        lp = min(c["log10_pfa"] for c in r["cells"]) if r["cells"] else None
        out.append({"verified": bool(r["cells"]), "log10_pfa": lp if lp is not None else (best["log10_pfa"] if best else None),
                    "n": len(r["cells"]), "_demod": (lambda b=b: len(demod_all()[b]["group"]))})
    return out


def _b_wifi(X, fs, fc):
    from nacw.core.wifi import ppdu
    fe = ppdu.front_end(X, fs)
    E = int(X.shape[0])
    if not fe.n:
        return [{"verified": False, "log10_pfa": None, "n": 0, "n_ok": 0} for _ in range(E)]
    row = _h(fe.row).astype(int)
    ok = _h(fe.service_ok).astype(bool) if fe.service_ok is not None else np.zeros(len(row), bool)
    return [{"verified": bool(ok[row == b].any()), "log10_pfa": None, "n": int((row == b).sum()), "n_ok": int(ok[row == b].sum())}
            for b in range(E)]


def _b_lte_ul(X, fs, fc):
    from nacw.core.lte import uplink as U
    rows = U.pusch_transmissions(X, fs, band_hz=0.8 * fs)
    return [{"verified": bool(r), "log10_pfa": (min(x.get("log10_p", 0.0) for x in r) if r else None), "n": len(r)} for r in rows]


# waveform -> (adapter, how the rows are cut: "verifier" = the verifier's band and oversampling as tests/test_stages_gpu.py
# cuts it, "raw" = the test transmitter's own samples; what the entry point covers)
BATCH = {"atsc_tv": (_b_atsc, "verifier", "front_end + search (+ field_events, bound); demod decode_window(row=b)"),
         "noaa_weather_radio": (_b_noaa, "verifier", "front_end + search + decide(row)"),
         "eas_same_afsk": (_b_eas, "verifier", "front_end + search + result_of(row); demod decode_search(row)"),
         "hd_radio_fm": (_b_hd, "verifier", "front_end + search (rows); stage 3 per emission"),
         "nr_fr1_dl": (_b_nr, "raw", "front_end + search; demod decode_rows (one polar batch)"),
         "wifi_ofdm_80211ag": (_b_wifi, "verifier", "ppdu.front_end only (the shared OFDM front end of 7 Wi-Fi ids)"),
         "lte_ul": (_b_lte_ul, "raw", "core.lte.uplink.pusch_transmissions (the LTE-M helper), not the verifier")}


def batch_rows(wid: str, B: int, snr_spec: str, how: str, base_seed: int = 9100):
    """(X host (B, N), fs, fc, snr) of B test-transmitter cases at one SNR, cut like the verifier cuts (or raw), trimmed
    to the shortest."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    sy, ver = registry.synth(wid), registry.verifier(wid)
    snr = float(snr_spec[:-1]) if snr_spec.endswith("a") else float(sy.verify_min_snr_db) + float(snr_spec)
    cuts, fs, fc = [], None, sy.fc_hz
    for k in range(B):
        case = sy.case(np.random.default_rng(base_seed + k), snr)
        if how == "raw":
            y, f = case.iq, case.fs
        else:
            src = SnippetSource(case.iq, case.fs, case.fc_hz)
            fc = ver.centres(type("E", (), {"fc": case.fc_hz, "bw": case.bw_hz, "source": src})())[0]
            y, f, _ = src.extract(fc, ver.bandwidth_hz, ver.oversample)
        cuts.append(np.asarray(y, dtype=np.complex64))
        fs = f
    n = min(len(c) for c in cuts)
    return np.stack([c[:n] for c in cuts]), float(fs), float(fc), snr


def _time_call(fn, sync, reps: int):
    ts = []
    out = None
    for _ in range(max(1, reps)):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out


def _row_summary(rows: list) -> list:
    return [{k: (_f(v) if k == "log10_pfa" and v is not None else v) for k, v in r.items() if not k.startswith("_")} for r in rows]


def run_batch(a) -> int:
    import cupy

    from nacw.core.backend import free_pools
    from nacw.core.blas import blas_threads
    out = Path(a.out)
    for wid in (a.waveforms or list(BATCH)):
        fn, how, what = BATCH[wid]
        for B in a.sizes:
            X, fs, fc, snr = batch_rows(wid, B, a.snr, how)
            rec = {"kind": "batch", "waveform": wid, "entry": what, "B": B, "N": int(X.shape[1]), "fs": fs, "snr_db": snr,
                   "signal_s_per_row": round(X.shape[1] / fs, 6), "load": machine_load()}
            sync_d, sync_h = _sync_fn(True), (lambda: None)
            try:
                with blas_threads(1):
                    fn(X[:1], fs, fc)                                   # host, one row per call (the pipeline today)
                    th, host_rows = 0.0, []
                    for b in range(B):
                        t, r = _time_call(lambda b=b: fn(X[b:b + 1], fs, fc), sync_h, 1)
                        th += t
                        host_rows += r
                    Xd = cupy.asarray(X)
                    fn(Xd[:1], fs, fc)                                  # device, one row per call
                    tg1, dev1_rows = 0.0, []
                    for b in range(B):
                        t, r = _time_call(lambda b=b: fn(Xd[b:b + 1], fs, fc), sync_d, 1)
                        tg1 += t
                        dev1_rows += r
                    fn(Xd, fs, fc)                                      # device, the whole batch in one call
                    tgb, devb_rows = _time_call(lambda: fn(Xd, fs, fc), sync_d, a.reps)
                    rec.update({"host_s_per_row": th / B, "dev1_s_per_row": tg1 / B, "devB_s_per_row": tgb / B})
                    if "_demod" in devb_rows[0]:                       # stage 3 from the batched front end
                        td, nb = _time_call(lambda: [r["_demod"]() for r in devb_rows], sync_d, 1)
                        th3, nh = _time_call(lambda: [r["_demod"]() for r in host_rows], sync_h, 1)
                        rec.update({"devB_demod_s_per_row": td / B, "host_demod_s_per_row": th3 / B, "demod_n_host": nh, "demod_n_devB": nb})
                    if a.count:
                        c = Cupti()
                        c.start()
                        fn(Xd, fs, fc)
                        sync_d()
                        rec["cupti_batch"] = c.stop()
                        c.start()
                        fn(Xd[:1], fs, fc)
                        sync_d()
                        rec["cupti_row"] = c.stop()
                        c.close()
                rec["host_rows"], rec["dev1_rows"], rec["devB_rows"] = _row_summary(host_rows), _row_summary(dev1_rows), _row_summary(devb_rows)
                rec["same_dev1"] = rec["host_rows"] == rec["dev1_rows"]
                rec["same_devB"] = rec["host_rows"] == rec["devB_rows"]
                rec["max_d_log10_pfa"] = max([abs(x["log10_pfa"] - y["log10_pfa"]) for x, y in zip(rec["host_rows"], rec["devB_rows"])
                                              if isinstance(x.get("log10_pfa"), float) and isinstance(y.get("log10_pfa"), float)] or [0.0])
            except Exception as ex:  # noqa: BLE001
                rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]} at {_inner(ex)}"
                rec["tb"] = traceback.format_exc()[-1500:]
            free_pools()
            with open(out, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            if "error" in rec:
                print(f"{wid:22s} B={B:3d} ERROR {rec['error']}", flush=True)
            else:
                print(f"{wid:22s} B={B:3d} N={rec['N']:8d} host {rec['host_s_per_row'] * 1e3:8.1f} ms/row  dev1 {rec['dev1_s_per_row'] * 1e3:8.1f}  "
                      f"devB {rec['devB_s_per_row'] * 1e3:8.1f}  x{rec['host_s_per_row'] / rec['devB_s_per_row']:.1f} vs host, "
                      f"x{rec['dev1_s_per_row'] / rec['devB_s_per_row']:.1f} vs dev1; same {rec['same_dev1']}/{rec['same_devB']} "
                      f"max dlog10Pfa {rec['max_d_log10_pfa']:.2g}", flush=True)
    return 0




# ============================================================================================ live replays: today's stage-2/3 cost
def run_live(a) -> int:
    """The live loop on the replay bands of tools/evaluate_live_realtime.py, the backlog worked off (budget --budget x
    real time, --loops loops), in quick mode (what is pinned), stage 1 batched on CuPy, stages 2 / 3 as they run today (host arrays); seconds per
    waveform and stage from the same timers as tools/bench_ladder.py (every Verifier.verify / Demodulator.demod call,
    the spot checks', split children's and identity-linked searches' included)."""
    import cupy

    from nacw.core.backend import free_pools
    from tools import bench_ladder as bl
    from tools import evaluate_live_realtime as lr
    os.environ["NACW_BACKEND"] = "cupy"
    sync = (lambda: cupy.cuda.Device().synchronize())
    for band in a.bands:
        stem, cap = lr.load_band(band)
        load0 = machine_load()
        with bl.instrumented(sync) as (clock, phases):
            live, res, wall, m = lr.run(stem, cap, a.budget, a.loops, "batch", split=(band == "lmr800"))
        stages = {f"{w}/{s}": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for (w, s), r in sorted(clock.rows.items())}
        rec = {"kind": "live", "band": band, "capture": stem, "budget": a.budget, "loops": a.loops, "wall_s": round(wall, 2),
               "stages_s": round(sum(r["s"] for r in clock.rows.values()), 2), "live_seconds": {k: round(v, 3) for k, v in live.seconds.items()},
               "stages": stages, "load_before": load0, "load_after": machine_load()}
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        top = sorted(stages.items(), key=lambda kv: -kv[1]["s"])[:5]
        print(f"{band:10s} wall {wall:7.1f} s  stages 2/3 {rec['stages_s']:7.1f} s  top: " + ", ".join(f"{k} {v['s']:.1f}" for k, v in top), flush=True)
        free_pools()
    return 0


# ============================================================================================ tables
def _load(paths: list) -> dict:
    """Records of the given JSON-lines files by kind; a later record of the same (waveform, case / call) replaces an
    earlier one (a re-run after a fix)."""
    by: dict = {"synth": {}, "real": {}, "batch": [], "bench": {}, "live": {}}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r.get("kind")
            if k == "synth":
                by["synth"][(r["waveform"], r["case"])] = r
            elif k == "real":
                by["real"][(r["waveform"], r["call"])] = r
            elif k == "batch":
                by["batch"].append(r)
            elif k == "bench":
                by["bench"][(r["capture"], r["ladder"])] = r
            elif k == "live":
                by["live"][r["band"]] = r
    return by


def _med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.median(v) if v else None


def _stage_s(w: dict) -> float:
    return (w.get("verify_s") or 0.0) + (w.get("demod_s") or 0.0)


def per_waveform(recs: list) -> dict:
    """The numbers of one waveform's host / device records: agreement, failures, transfers, launches, seconds."""
    dev = [r for r in recs if "device" in r]
    cu = [(r["device"].get("cupti") or {}) for r in dev]
    ex = [r for r in dev if r["device"].get("exceptions") or (r["device"]["result"].get("v") or {}).get("error")
          or (r["device"]["result"].get("d") or {}).get("error")]
    diffs = Counter()
    for r in dev:
        for d in r["cmp"]["diffs"]:
            diffs[d.split(" ")[0] if not d.startswith("level") else d] += 1
    dps = [abs(r["cmp"]["d_log10_pfa"]) for r in dev if r["cmp"].get("d_log10_pfa") is not None]
    sites = defaultdict(Counter)
    for c in cu:
        for k in ("d2h", "launch", "h2d"):
            for s, n in (c.get("sites") or {}).get(k, {}).items():
                sites[k][s] += n
    cv = [(r["device"].get("cupti_v") or {}) for r in dev if r["device"].get("cupti_v") is not None]
    cd = [(r["device"].get("cupti_d") or {}) for r in dev if r["device"].get("cupti_d") is not None and (r["device"]["result"].get("d") is not None)]
    moved = Counter(k for r in dev for k in (r["cmp"].get("meas_moved") or {}))
    timed = [r for r in dev if r["host"].get("signal_s") and "verify_s" in r["device"]]
    hs = [_stage_s(r["host"]) / r["host"]["signal_s"] for r in timed]
    ds = [_stage_s(r["device"]) / r["device"]["signal_s"] for r in timed]
    return {"n": len(recs), "n_dev": len(dev), "n_diff": sum(1 for r in dev if not r["cmp"]["same"]), "diffs": dict(diffs),
            "n_exc": len(ex), "exc": [(e["in"], e["type"], e["msg"][:90], e["at"]) for r in ex for e in r["device"].get("exceptions", [])][:4]
            + [("result", (r["device"]["result"].get("v") or {}).get("error", "")[:90] or (r["device"]["result"].get("d") or {}).get("error", "")[:90], "", "")
               for r in ex if not r["device"].get("exceptions")][:2],
            "max_dp": max(dps) if dps else None,
            "d2h": _med([c.get("counts", {}).get("d2h", 0) for c in cu]), "d2h_kb": _med([c.get("bytes", {}).get("d2h", 0) / 1e3 for c in cu]),
            "h2d": _med([c.get("counts", {}).get("h2d", 0) for c in cu]), "h2d_kb": _med([c.get("bytes", {}).get("h2d", 0) / 1e3 for c in cu]),
            "launch": _med([c.get("counts", {}).get("launch", 0) for c in cu]), "sync": _med([c.get("counts", {}).get("sync", 0) for c in cu]),
            "explicit": _med([(r["device"].get("explicit") or {}).get("n") for r in dev]),
            "host_s_sig": _med(hs), "dev_s_sig": _med(ds),
            "host_s_call": _med([_stage_s(r["host"]) for r in timed]), "dev_s_call": _med([_stage_s(r["device"]) for r in timed]),
            "d2h_v": _med([c.get("counts", {}).get("d2h", 0) for c in cv]), "d2h_v_kb": _med([c.get("bytes", {}).get("d2h", 0) / 1e3 for c in cv]),
            "launch_v": _med([c.get("counts", {}).get("launch", 0) for c in cv]),
            "d2h_d": _med([c.get("counts", {}).get("d2h", 0) for c in cd]), "d2h_d_kb": _med([c.get("bytes", {}).get("d2h", 0) / 1e3 for c in cd]),
            "launch_d": _med([c.get("counts", {}).get("launch", 0) for c in cd]), "meas_moved": dict(moved),
            "top_d2h": sites["d2h"].most_common(3), "top_launch": sites["launch"].most_common(3), "top_h2d": sites["h2d"].most_common(2),
            "levels": Counter(r["host"]["result"].get("level") for r in recs)}


def _fmt(x, f="{:.3g}"):
    return "" if x is None else f.format(x)


def _site(s: str) -> str:
    p, _, fn = s.partition(" ")
    return f"{p.replace('nacw/', '')} {fn}"


def table_text(by: dict) -> str:
    L = []
    for kind, title in (("synth", "Test-transmitter cases"), ("real", "Real emissions (recorded ladder calls)")):
        recs = defaultdict(list)
        for (w, _), r in sorted(by[kind].items()):
            recs[w].append(r)
        if not recs:
            continue
        L += [f"## {title}: host against device, per waveform", "",
              "| waveform | cases | device: exceptions | results differing | max abs dlog10 Pfa | D2H / call | D2H kB | H2D / call | "
              "launches / call | syncs | verify D2H / kB / launches | demod D2H / kB / launches | host s / signal s | device s / signal s | "
              "host / device | measurements that moved | top D2H sites (count over all counted calls) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|---|"]
        for w, rs in recs.items():
            s = per_waveform(rs)
            sp = (s["host_s_sig"] / s["dev_s_sig"]) if (s["host_s_sig"] and s["dev_s_sig"]) else None
            L.append(f"| {w} | {s['n']} | {s['n_exc']} | {s['n_diff']}" + (f" ({', '.join(f'{k} {v}' for k, v in s['diffs'].items())})" if s["diffs"] else "")
                     + f" | {_fmt(s['max_dp'])} | {_fmt(s['d2h'], '{:.0f}')} | {_fmt(s['d2h_kb'], '{:.1f}')} | {_fmt(s['h2d'], '{:.0f}')} | "
                     f"{_fmt(s['launch'], '{:.0f}')} | {_fmt(s['sync'], '{:.0f}')} | "
                     f"{_fmt(s['d2h_v'], '{:.0f}')} / {_fmt(s['d2h_v_kb'], '{:.1f}')} / {_fmt(s['launch_v'], '{:.0f}')} | "
                     f"{_fmt(s['d2h_d'], '{:.0f}')} / {_fmt(s['d2h_d_kb'], '{:.1f}')} / {_fmt(s['launch_d'], '{:.0f}')} | "
                     f"{_fmt(s['host_s_sig'])} | {_fmt(s['dev_s_sig'])} | {_fmt(sp, '{:.2f}')} | "
                     + ", ".join(f"{k} {n}" for k, n in sorted(s["meas_moved"].items(), key=lambda kv: -kv[1])[:4]) + " | "
                     + "; ".join(f"{_site(k)} {n}" for k, n in s["top_d2h"]) + " |")
        L.append("")
        exc = [(w, per_waveform(rs)["exc"]) for w, rs in recs.items()]
        exc = [(w, e) for w, e in exc if e]
        if exc:
            L += ["Device exceptions:", ""] + [f"- {w}: " + "; ".join(" ".join(str(x) for x in t if x) for t in e) for w, e in exc] + [""]
        L += ["Top launch sites per waveform (count over all counted device calls):", ""]
        for w, rs in recs.items():
            s = per_waveform(rs)
            L.append(f"- {w}: " + "; ".join(f"{_site(k)} {n}" for k, n in s["top_launch"]))
        L.append("")
    if by["batch"]:
        L += ["## Batched entry points (per row; host = one row per call, the pipeline today)", "",
              "| waveform | entry | B | samples / row | host ms / row | device 1 row ms | device batch ms / row | batch vs host | batch vs device 1 row | "
              "rows agree (1 row / batch) | max abs dlog10 Pfa | demod host / device-batch ms per row |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
        for r in by["batch"]:
            if "error" in r:
                L.append(f"| {r['waveform']} | {r['entry']} | {r['B']} | {r['N']} | error: {r['error'][:120]} |||||||")
                continue
            dm = (f"{r['host_demod_s_per_row'] * 1e3:.1f} / {r['devB_demod_s_per_row'] * 1e3:.1f}" if "devB_demod_s_per_row" in r else "")
            L.append(f"| {r['waveform']} | {r['entry']} | {r['B']} | {r['N']} | {r['host_s_per_row'] * 1e3:.1f} | {r['dev1_s_per_row'] * 1e3:.1f} | "
                     f"{r['devB_s_per_row'] * 1e3:.2f} | {r['host_s_per_row'] / r['devB_s_per_row']:.1f}x | {r['dev1_s_per_row'] / r['devB_s_per_row']:.1f}x | "
                     f"{r['same_dev1']} / {r['same_devB']} | {r['max_d_log10_pfa']:.2g} | {dm} |")
        L.append("")
    if by["bench"]:
        caps = list(dict.fromkeys(c for c, _ in by["bench"]))
        L += ["## Stress captures: stages 2 / 3 with host arrays (today) and device arrays", "",
              "| capture | ladder s host | ladder s device | host / device | pinned rows host | pinned rows device | stage errors device | "
              "cpu idle at start (host / device) | other project processes |", "|---|---:|---:|---:|---|---|---:|---|---|"]
        tot = [0.0, 0.0]
        for c in caps:
            h, g = by["bench"].get((c, "host")), by["bench"].get((c, "device"))
            if h is None or g is None:
                continue
            tot[0] += h["ladder_s"]
            tot[1] += g["ladder_s"]
            pin = lambda r: ("ok" if r["pinned_ok"] else f"{r['n_diffs']} diffs") if r["pinned"] else "-"
            L.append(f"| {c[:46]} | {h['ladder_s']:.1f} | {g['ladder_s']:.1f} | {h['ladder_s'] / max(g['ladder_s'], 1e-9):.2f} | {pin(h)} | {pin(g)} | "
                     f"{g['n_stage_errors']} | {h['load_before']['cpu_idle']} / {g['load_before']['cpu_idle']} | "
                     f"{len(h['load_before']['others'])} / {len(g['load_before']['others'])} |")
        L.append(f"| **sum** | **{tot[0]:.1f}** | **{tot[1]:.1f}** | **{tot[0] / max(tot[1], 1e-9):.2f}** | | | | | |")
        L += ["", "Per waveform and stage, summed over the captures (own seconds; calls; seconds of signal cut):", "",
              "| waveform / stage | calls | host s | device s | host / device | signal s | host s per signal s | device s per signal s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        agg = defaultdict(lambda: {"calls": 0, "h": 0.0, "g": 0.0, "sig": 0.0})
        for (c, lad), r in by["bench"].items():
            if (c, "host") not in by["bench"] or (c, "device") not in by["bench"]:
                continue
            for k, v in r["stages"].items():
                a = agg[k]
                if lad == "host":
                    a["calls"] += v["calls"]
                    a["h"] += v["s"]
                    a["sig"] += v["signal_s"]
                else:
                    a["g"] += v["s"]
        for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["h"]):
            if a["h"] < 0.05 and a["g"] < 0.05:
                continue
            L.append(f"| {k} | {a['calls']} | {a['h']:.2f} | {a['g']:.2f} | {a['h'] / max(a['g'], 1e-9):.2f} | {a['sig']:.2f} | "
                     f"{_fmt(a['h'] / a['sig'] if a['sig'] else None)} | {_fmt(a['g'] / a['sig'] if a['sig'] else None)} |")
        L.append("")
    if by["live"]:
        L += ["## Live replays, backlog worked off: stage-2/3 seconds per waveform today (host arrays)", "",
              "| band | wall s | stages 2/3 s (timed calls) | top waveforms / stages |", "|---|---:|---:|---|"]
        for band, r in by["live"].items():
            top = sorted(r["stages"].items(), key=lambda kv: -kv[1]["s"])[:6]
            L.append(f"| {band} | {r['wall_s']:.1f} | {r['stages_s']:.1f} | " + ", ".join(f"{k} {v['s']:.1f}" for k, v in top) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def run_table(a) -> int:
    text = table_text(_load(a.inputs))
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return 0


# ============================================================================================ machine state
def cpu_idle(seconds: float = 0.5) -> float:
    """Share of CPU time idle over `seconds` (/proc/stat); the load average on this machine is inflated by stuck
    processes while the CPUs are idle."""
    def read():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return v[3] + v[4], sum(v)
    a = read()
    time.sleep(seconds)
    b = read()
    return round((b[0] - a[0]) / max(b[1] - a[1], 1), 3)


def other_project_processes() -> list[str]:
    """Other project processes (pytest, nacw, evaluate_ / bench_ tools) and their working directories."""
    me = os.getpid()
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == me:
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(k in cmd for k in ("pytest", "nacw", "evaluate_", "bench_")) and "python" in cmd:
            try:
                cwd = os.readlink(p / "cwd")
            except OSError:
                cwd = "?"
            out.append(f"{p.name} {Path(cwd).name}: {cmd[:90]}")
    return out


_LOAD_CACHE: dict = {"t": 0.0, "v": None}


def machine_load() -> dict:
    """CPU idle share and the other project processes, refreshed at most every 20 s."""
    if time.time() - _LOAD_CACHE["t"] > 20 or _LOAD_CACHE["v"] is None:
        _LOAD_CACHE["v"] = {"cpu_idle": cpu_idle(0.3), "others": other_project_processes()}
        _LOAD_CACHE["t"] = time.time()
    return _LOAD_CACHE["v"]


# ============================================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="test-transmitter cases, host against device")
    s.add_argument("--waveforms", nargs="*")
    s.add_argument("--snrs", nargs="*", default=["-6", "-3", "0", "20a"],
                   help="SNRs relative to the transmitter's verify_min_snr_db; 'NNa' = NN dB absolute")
    s.add_argument("--seeds", type=int, default=2)
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--no-noise", action="store_true")
    s.add_argument("--results-only", action="store_true", help="one call per way, no timing or counting (tolerance study)")
    s.add_argument("--base-seed", type=int, default=7000)
    s.add_argument("--no-count", action="store_true")
    s.add_argument("--host-only", action="store_true")
    s.add_argument("--resume", action="store_true", help="skip (waveform, case) pairs already in --out")
    s.add_argument("--out", required=True)
    b = sub.add_parser("bench", help="the stress captures' ladder with stage-2/3 arrays on the host and on the device")
    b.add_argument("--looks", nargs="*", help=f"short names ({', '.join(BENCH_CAPTURES)}) or '<preprocessed root>::<look name>::<raw data root>'")
    b.add_argument("--slow", action="store_true", help="include the 100 MSps capture")
    b.add_argument("--ladders", nargs="*", default=["host", "device"], choices=["host", "device"])
    b.add_argument("--scratch", required=True, help="report folders of the runs")
    b.add_argument("--record", default=None, help="write every stage call of the host runs here (for `real`)")
    b.add_argument("--resume", action="store_true")
    b.add_argument("--out", required=True)
    r = sub.add_parser("real", help="recorded stage calls replayed, host against device")
    r.add_argument("--calls", required=True, help="the --record file of `bench`")
    r.add_argument("--per-group", type=int, default=6, help="verified / confirmed calls per (capture, waveform)")
    r.add_argument("--near", type=int, default=3, help="unverified calls with a bound in [-8, 0] per (capture, waveform)")
    r.add_argument("--fill", type=int, default=0, help="for a (capture, waveform) with no verified or near call: this many other calls that ran")
    r.add_argument("--waveforms", nargs="*")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--no-count", action="store_true")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--out", required=True)
    t = sub.add_parser("batch", help="batched entry points: host one row per call, device one row, device the batch")
    t.add_argument("--waveforms", nargs="*", choices=list(BATCH))
    t.add_argument("--sizes", nargs="*", type=int, default=[8, 32])
    t.add_argument("--snr", default="3", help="relative to verify_min_snr_db, or NNa absolute")
    t.add_argument("--reps", type=int, default=3)
    t.add_argument("--count", action="store_true", help="CUPTI counts of one batch call and one row call")
    t.add_argument("--out", required=True)
    tb = sub.add_parser("table", help="markdown tables from the JSON-lines files of the other sub-commands")
    tb.add_argument("--inputs", nargs="+", required=True, help="later files replace earlier records of the same case")
    tb.add_argument("--out", default=None)
    lv = sub.add_parser("live", help="today's stage-2/3 seconds per waveform in the live replays (backlog worked off)")
    lv.add_argument("--bands", nargs="*", default=["fm_sweep", "lte700", "ism100", "lmr800"])
    lv.add_argument("--budget", type=float, default=1000.0)
    lv.add_argument("--loops", type=int, default=3)
    lv.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "live":
        return run_live(a)
    if a.cmd == "table":
        return run_table(a)
    if a.cmd == "batch":
        return run_batch(a)
    if a.cmd == "synth":
        return run_synth(a)
    if a.cmd == "bench":
        return run_bench(a)
    if a.cmd == "real":
        return run_real(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
