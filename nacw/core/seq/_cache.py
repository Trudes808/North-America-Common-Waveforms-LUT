"""Internal: namespace resolution and per-device caching of the host-built sequence tables (not public API).

Every generator in `nacw.core.seq` builds its table once on the host (NumPy, `functools.lru_cache`, read-only) and
hands it out in the namespace the caller asks for. `xp` may be None (NumPy), a module (numpy / cupy) or an array
whose namespace is wanted. Device copies are cached per (table, device), so a verifier that asks for the same template
on every call pays the host-to-device copy once. Cached arrays are shared: treat them as read-only.
"""
from __future__ import annotations

import types

import numpy as np

from ..backend import to_host, xp_of

_DEVICE: dict = {}


def ns(xp=None):
    """The array namespace meant by `xp` (None -> numpy, a module -> itself, an array -> its module)."""
    if xp is None:
        return np
    if isinstance(xp, types.ModuleType):
        return xp
    return xp_of(xp)


def readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def on_xp(host: np.ndarray, xp, key):
    """`host` (cached, read-only) in namespace `xp`; device copies are cached under `key`."""
    xp = ns(xp)
    if xp is np:
        return host
    k = (key, int(xp.cuda.Device().id))
    a = _DEVICE.get(k)
    if a is None:
        a = xp.asarray(host)
        _DEVICE[k] = a
    return a


def host_ints(v) -> np.ndarray:
    """Identity arguments (cell ids, roots, seeds) as a host int64 array (a device array costs one copy)."""
    return np.asarray(to_host(v) if hasattr(v, "shape") else v, dtype=np.int64)
