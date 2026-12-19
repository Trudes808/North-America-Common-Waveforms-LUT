"""Array backend: the same code runs on NumPy / SciPy (CPU) and CuPy / cupyx (GPU).

Stage code never imports numpy or cupy for signal arrays directly. It asks for the namespace of the array
it was handed:

    xp = xp_of(iq)                # numpy or cupy
    sig = signal_of(iq)           # scipy.signal or cupyx.scipy.signal
    spec = xp.fft.fft(iq)

so a waveform file works on a laptop without a GPU and inside ARGUS on device memory without a copy.
`NACW_BACKEND=numpy|cupy` picks the default for arrays the library creates itself (file readers, synth).
"""
from __future__ import annotations

import os

import numpy as np

try:  # CuPy is optional: without it everything runs on the CPU
    import cupy as cp
    import cupyx.scipy.signal as _cp_signal
    HAVE_CUPY = True
except Exception:  # noqa: BLE001  (ImportError, or a CUDA runtime that will not load)
    cp = None
    _cp_signal = None
    HAVE_CUPY = False


def default_xp():
    """The namespace for arrays created by the library: CuPy when a GPU is usable, unless NACW_BACKEND says otherwise."""
    want = os.environ.get("NACW_BACKEND", "").lower()
    if want == "numpy":
        return np
    if want == "cupy" and not gpu_available():
        raise RuntimeError("NACW_BACKEND=cupy but CuPy cannot reach a GPU")
    return cp if gpu_available() else np


_GPU_OK: bool | None = None


def gpu_available() -> bool:
    global _GPU_OK
    if _GPU_OK is None:
        _GPU_OK = False
        if HAVE_CUPY:
            try:
                _GPU_OK = cp.cuda.runtime.getDeviceCount() > 0
            except Exception:  # noqa: BLE001
                _GPU_OK = False
    return _GPU_OK


def xp_of(a):
    """numpy or cupy, whichever owns `a`."""
    return cp.get_array_module(a) if HAVE_CUPY else np


def signal_of(a):
    """scipy.signal or cupyx.scipy.signal, matching `a`."""
    if HAVE_CUPY and cp.get_array_module(a) is cp:
        return _cp_signal
    import scipy.signal as sps
    return sps


def on_gpu(a) -> bool:
    return HAVE_CUPY and cp.get_array_module(a) is cp


def to_host(a) -> np.ndarray:
    """A NumPy copy of a device array (the one place a transfer happens); NumPy arrays pass through."""
    return cp.asnumpy(a) if on_gpu(a) else np.asarray(a)


def to_xp(a, xp):
    """Move `a` into the namespace `xp` (no copy when it is already there)."""
    if xp is np:
        return to_host(a)
    return xp.asarray(a)


def from_device_pointer(ptr: int, n_complex: int, owner=None, device: int = 0):
    """Wrap `n_complex` interleaved float32 I/Q pairs that already live on the GPU as a complex64 CuPy
    array, without copying. This is how an ARGUS snippet (`SignalSnippet.device_iq`, `n_iq`) enters the
    library. `owner` is any object that keeps the buffer alive for as long as the array is used."""
    if not HAVE_CUPY:
        raise RuntimeError("from_device_pointer needs CuPy")
    mem = cp.cuda.UnownedMemory(int(ptr), int(n_complex) * 8, owner, device)
    return cp.ndarray((int(n_complex),), dtype=cp.complex64, memptr=cp.cuda.MemoryPointer(mem, 0))


def free_pools():
    """Return cached device memory to the driver (between captures, or before another GPU job needs it)."""
    if HAVE_CUPY:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
