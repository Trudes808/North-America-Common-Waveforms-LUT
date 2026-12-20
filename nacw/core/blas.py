"""Bound the BLAS threads around small, hot linear-algebra calls (phase 7S round 2).

NumPy and SciPy each carry their own OpenBLAS (numpy.libs/libscipy_openblas64_*, scipy.libs/libscipy_openblas*), each
with a pool of as many threads as the machine has cores. A small batched solve (the ATSC equaliser: 8 systems of
291 x 291) takes 3.7 ms on one thread and took 16.7 s with 20 threads on this machine at load 49: the threads spin
against each other and against every other process. `blas_threads(n)` sets both libraries' thread count for the
duration of a block, through the libraries' own exported setters (no extra package: threadpoolctl is not installed);
where a library or its setter cannot be found, the block runs unchanged.

    with blas_threads(1):
        x = np.linalg.solve(A, b)

The thread count changes the order of some floating-point sums inside LAPACK, so a solve on one thread may differ from
one on 20 in the last bits (7e-18 on the equaliser's taps); the callers' results that are pinned were checked to be
identical (docs/dev/reports/2026-12-20_phase7s_speed.md, round 2).
"""
from __future__ import annotations

import contextlib
import ctypes

_LIBS: list | None = None
_SETTERS = (("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
            ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
            ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
            ("openblas_get_num_threads", "openblas_set_num_threads"))


def _libs() -> list:
    """(get, set) pairs of every OpenBLAS loaded in this process (found in /proc/self/maps once NumPy is loaded)."""
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    out = []
    try:
        import numpy as np
        np.linalg.solve(np.eye(2), np.ones(2))           # make sure NumPy's BLAS is loaded
        try:
            import scipy.linalg  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        paths = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "openblas" in ln.lower() and ln.split()[-1].startswith("/")})
        for p in paths:
            lib = ctypes.CDLL(p)
            for g, s in _SETTERS:
                if hasattr(lib, g) and hasattr(lib, s):
                    get, put = getattr(lib, g), getattr(lib, s)
                    get.restype = ctypes.c_int
                    put.argtypes = [ctypes.c_int]
                    out.append((get, put))
                    break
    except Exception:  # noqa: BLE001  (no /proc, no OpenBLAS: nothing to bound)
        out = []
    _LIBS = out
    return out


@contextlib.contextmanager
def blas_threads(n: int = 1):
    """Run the block with at most `n` OpenBLAS threads in NumPy's and SciPy's BLAS; the previous counts are restored."""
    libs = _libs()
    saved = []
    for get, put in libs:
        try:
            k = int(get())
            if k > n:
                put(int(n))
                saved.append((put, k))
        except Exception:  # noqa: BLE001
            pass
    try:
        yield
    finally:
        for put, k in saved:
            put(k)
