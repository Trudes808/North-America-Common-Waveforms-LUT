"""Zadoff-Chu sequences (the constant-amplitude zero-autocorrelation chirps of LTE / NR PSS, PRACH, uplink DM-RS).

    x_u(m) = exp(-j pi u m (m + 1 + 2q) / N_zc),   m = 0 .. N_zc - 1          (N_zc odd, as all 3GPP uses)

TS 36.211 5.5.1.1 / 5.7.2 write q = 0. The phase is reduced exactly in integers (mod 2 N_zc) before the exponential,
so long sequences (N_zc = 839) keep full float precision. For an odd N_zc and gcd(u, N_zc) = 1 the sequence has
constant amplitude in time and frequency and an ideal periodic autocorrelation; roots u and N_zc - u are complex
conjugates.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import host_ints, on_xp, readonly


@lru_cache(maxsize=1024)
def _zc_host(u: int, n_zc: int, q: int) -> np.ndarray:
    m = np.arange(n_zc, dtype=np.int64)
    r = (u * m % (2 * n_zc)) * ((m + 1 + 2 * q) % (2 * n_zc)) % (2 * n_zc)
    return readonly(np.exp(-1j * np.pi * r / n_zc).astype(np.complex64))


def zadoff_chu(u, n_zc: int, q: int = 0, xp=None):
    """Root(s) `u` (scalar or array) -> (..., n_zc) complex64 in the namespace `xp`."""
    n_zc, q = int(n_zc), int(q)
    if n_zc % 2 == 0:
        raise ValueError("this form of the Zadoff-Chu sequence needs an odd length")
    uu = host_ints(u)
    if uu.ndim == 0:
        return on_xp(_zc_host(int(uu), n_zc, q), xp, ("zc", int(uu), n_zc, q))
    out = np.stack([_zc_host(int(v), n_zc, q) for v in uu.reshape(-1)]).reshape(uu.shape + (n_zc,))
    return on_xp(readonly(out), xp, ("zc", tuple(uu.reshape(-1).tolist()), n_zc, q))
