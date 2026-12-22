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
    table   markdown tables from the files above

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
                    "evidence": str(v.evidence)[:160]}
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


def call_stages(wid: str, make_em, sync, run_demod: bool = True):
    """Stage 2, then stage 3 when stage 2 verified (or the waveform has no verifier), as cascade.run_stages calls them
    (one BLAS thread): (v, d, seconds of verify, seconds of demod, recorded exceptions, signal seconds, em)."""
    from nacw.core import registry
    from nacw.core.blas import blas_threads
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    em = make_em()
    em.source.clear_memo()
    em.source.reset_served()
    v = d = None
    tv = td = 0.0
    with exception_recorder([(ver, "verify_iq"), (dem, "demod_iq")]) as rec, blas_threads(1):
        sync()
        t0 = time.perf_counter()
        try:
            v = ver.verify(em, em.meta.get("_cand")) if ver is not None else None
        except Exception as ex:  # noqa: BLE001
            rec.append({"in": "verify", "type": type(ex).__name__, "msg": str(ex)[:300], "at": _inner(ex),
                        "tb": traceback.format_exc()[-1500:]})
        sync()
        tv = time.perf_counter() - t0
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

    def __init__(self, reps: int = 3, long_s: float = 1.0, count: bool = True):
        self.reps, self.long_s, self.count = int(reps), float(long_s), bool(count)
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
            if self.cupti is not None and self.cupti.ok:
                self.cupti.start()
            with hooks.installed():
                v3, d3, tv3, td3, rec3, _, _ = call_stages(wid, make_em, sync)
            out["cupti"] = self.cupti.stop() if (self.cupti is not None and self.cupti.ok) else None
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
    return {"same": not diffs, "diffs": diffs, "d_log10_pfa": None if dp is None else round(dp, 6)}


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
    meter = Meter(reps=a.reps, count=device and not a.no_count)
    out = Path(a.out)
    done = _done_keys(out) if a.resume else set()
    with open(out, "a") as fh:
        for wid in wids:
            if registry.synth(wid) is None:
                continue
            for name, case in synth_cases(wid, a.snrs, a.seeds, noise=not a.no_noise):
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
    s.add_argument("--no-count", action="store_true")
    s.add_argument("--host-only", action="store_true")
    s.add_argument("--resume", action="store_true", help="skip (waveform, case) pairs already in --out")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "synth":
        return run_synth(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
