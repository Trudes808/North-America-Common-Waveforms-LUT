"""Rows of a batched Wi-Fi stage call (phase 8F4): what the eight Wi-Fi waveforms share to run their stages over many
(emission, 20 MHz channel) rows at once, on NumPy or CuPy, each row's result that of the row alone.

    hs = host_many([a, b, c])               # many device arrays to the host in ONE transfer (NumPy: as they are)
    FRONTS                                  # the shared OFDM front end of a cut, kept per cut (ofdm_verify.front_ends)

`host_many` is the one transfer per call the device path makes at the end of a front end or a decode: arrays of any
real dtype and shape are grouped by dtype (one concatenation each), viewed as bytes, joined and copied back together;
the host gets views of that one buffer with the original dtypes and shapes (bit for bit: no conversion).
"""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of


def host_many(arrays: list) -> list:
    """Host copies of `arrays` (device or host, real dtypes) in one device-to-host transfer. NumPy arrays are returned as
    they are (np.asarray). Empty list -> []."""
    if not arrays:
        return []
    xp = None
    for a in arrays:
        if not isinstance(a, np.ndarray):
            xp = xp_of(a)
            break
    if xp is None or xp is np:
        return [np.asarray(a) for a in arrays]
    arrs = [xp.asarray(a) for a in arrays]
    groups: dict = {}                                     # dtype -> indices, widest itemsize first (aligned views)
    for i, a in enumerate(arrs):
        groups.setdefault(np.dtype(a.dtype.str), []).append(i)
    order = sorted(groups, key=lambda d: -d.itemsize)
    parts, layout = [], []
    for dt in order:
        ids = groups[dt]
        # 1-D views (SIG fields are often strided columns) go into the concatenation as they are: CuPy joins any number
        # of arrays, strided or not, in one kernel (measured with CUPTI); a contiguous copy of each would be a launch each
        flat = [arrs[i] if arrs[i].ndim == 1 else xp.ascontiguousarray(arrs[i]).reshape(-1) for i in ids]
        g = xp.ascontiguousarray(flat[0]) if len(flat) == 1 else xp.concatenate(flat)
        if g.size:
            parts.append(g.view(xp.uint8))
        layout.append((dt, ids, int(g.size) * dt.itemsize))
    buf = (parts[0] if len(parts) == 1 else xp.concatenate(parts)) if parts else None
    host = to_host(buf) if buf is not None else np.zeros(0, np.uint8)
    out: list = [None] * len(arrs)
    off = 0
    for dt, ids, nbytes in layout:
        h = host[off: off + nbytes].view(dt)
        off += nbytes
        o = 0
        for i in ids:
            s = int(arrs[i].size)
            out[i] = h[o: o + s].reshape(arrs[i].shape)
            o += s
    return out


class CutCache:
    """core.dsp.recent.RecentResults that also forgets the entries of sources that no longer exist when it stores a new
    one (a front end holds its cut's 20 MSps samples: a capture's entries must not outlive it, phase 8F4)."""

    def __init__(self, size: int):
        from ..dsp.recent import RecentResults
        self._r = RecentResults(size=size)

    def get(self, source, key: tuple):
        return self._r.get(source, key)

    def put(self, source, key: tuple, value) -> None:
        d = self._r._d
        for k in [k for k, (ref, _) in d.items() if ref() is None]:
            del d[k]
        self._r.put(source, key, value)

    def clear(self) -> None:
        self._r.clear()

    def __len__(self) -> int:
        return len(self._r._d)


__all__ = ["host_many", "CutCache"]
