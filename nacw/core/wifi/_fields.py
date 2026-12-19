"""Internal helpers for the Wi-Fi bit-field modules: field extraction and packing on (..., n) 0/1 arrays, in any
namespace (NumPy / CuPy). Not part of the public API.

Bit order: an "lsb" field of `width` bits starting at bit `start` holds its LEAST significant bit at `start`, which
is also the first bit transmitted (802.11 SIG and PLCP header fields); an "msb" field (CRCs sent c_{w-1} first)
holds its most significant bit at `start`. A "count" entry is the number of ones in the range (parity, tails).

`extract` computes every field of a layout in ONE matrix product, bits (..., n) float32 @ W (n, F): exact, since
the operands are 0/1 and powers of two below 2^24 (also under TF32, whose 10-bit mantissa holds them), so a SIG
parse costs a handful of kernel launches on the GPU instead of one reduction per field.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec.gf2 import _on_xp


def ns(values, xp=None):
    """The namespace for a pack function: `xp` if given, else that of the first array argument, else NumPy."""
    if xp is not None:
        return xp
    for v in values:
        if hasattr(v, "shape") and not isinstance(v, (np.ndarray, np.generic)):
            return xp_of(v)
    return np


def _norm(spec):
    out = []
    for item in spec:
        name, start, width = item[:3]
        kind = item[3] if len(item) > 3 else "lsb"
        if kind not in ("lsb", "msb", "count"):
            raise ValueError(f"bad field kind {kind!r}")
        if kind != "count" and width > 24:
            raise ValueError("fields wider than 24 bits are not exact in float32")
        out.append((str(name), int(start), int(width), kind))
    return tuple(out)


@lru_cache(maxsize=128)
def _weights_host(spec: tuple, n: int) -> np.ndarray:
    W = np.zeros((n, len(spec)), dtype=np.float32)
    for f, (_, start, width, kind) in enumerate(spec):
        if start + width > n:
            raise ValueError(f"field at {start}+{width} does not fit in {n} bits")
        if kind == "lsb":
            W[start: start + width, f] = 2.0 ** np.arange(width)
        elif kind == "msb":
            W[start: start + width, f] = 2.0 ** np.arange(width)[::-1]
        else:
            W[start: start + width, f] = 1.0
    W.setflags(write=False)
    return W


def extract(bits, spec) -> dict:
    """Every entry (name, start, width[, kind]) of `spec` from bits (..., n) -> dict name -> (...) int32."""
    xp = xp_of(bits)
    sp = _norm(spec)
    n = bits.shape[-1]
    W = _on_xp(_weights_host(sp, n), xp, ("wifi_fields", sp, n))
    v = (bits.astype(xp.float32) @ W).astype(xp.int32)
    return {name: v[..., i] for i, (name, _, _, _) in enumerate(sp)}


def field(bits, start: int, width: int):
    """One unsigned LSB-first field: (..., n) bits -> (...) int32."""
    return extract(bits, ((("f", start, width),)))["f"]


def batch_shape(values, xp):
    shapes = [tuple(xp.asarray(v).shape) for v in values]
    return tuple(np.broadcast_shapes(*shapes)) if shapes else ()


def pack(spec, n_bits: int, values: dict, xp, shape):
    """Bits (*shape, n_bits) uint8 with every (name, start, width) of `spec` set from `values` (LSB first);
    bits not covered stay 0. Values are scalars or arrays broadcastable to `shape`."""
    out = xp.zeros(tuple(shape) + (n_bits,), dtype=xp.uint8)
    for name, start, width in spec:
        if name not in values:
            continue
        v = xp.asarray(values[name]).astype(xp.int64)
        sh = xp.asarray(np.arange(width, dtype=np.int64))
        b = ((v[..., None] >> sh) & 1).astype(xp.uint8)
        out[..., start: start + width] = xp.broadcast_to(b, tuple(shape) + (width,))
    return out


def check_range(name: str, v, lo: int, hi: int, xp):
    """Raise ValueError if any value of `v` is outside [lo, hi] (one host sync for device arrays)."""
    a = xp.asarray(v)
    if a.size and (bool((a < lo).any()) or bool((a > hi).any())):
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
