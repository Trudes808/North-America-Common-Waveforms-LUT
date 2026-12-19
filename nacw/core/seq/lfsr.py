"""Linear-feedback shift registers over GF(2): linear recurrences, Fibonacci and Galois LFSRs, m-sequences, whitening.

Three equivalent descriptions are used by the standards; each function states its own bit order.

* Linear recurrence (the 3GPP way of writing it): x(i + L) = XOR_{t in taps} x(i + t), with the first L values
  x(0) .. x(L - 1) given. A characteristic polynomial p(x) = x^L + sum_t a_t x^t has taps = {t : a_t = 1}; e.g. the NR
  PSS m-sequence x(i + 7) = x(i + 4) + x(i) is p(x) = x^7 + x^4 + 1, taps (0, 4).
* `fibonacci(poly, state, n)`: the same recurrence written as a register. `poly` is the characteristic polynomial as an
  integer (bit L set, bit t = a_t); `state` is an L-bit integer whose MOST significant bit is the FIRST output bit
  (state bits MSB -> LSB = x(0) .. x(L - 1)).
* `galois(poly, state, n)`: the CRC-register form (as in `nacw.core.fec.gf2`): each step outputs the register's MSB,
  shifts left, and XORs `poly` (without its x^L term) when the output bit was 1. For a primitive `poly` the output is
  an m-sequence of the same polynomial (at a different phase relation to `state` than the Fibonacci form).

All generators run on the host and are cached (sequences are short and reused); `whiten` works on any backend.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import ns, on_xp, readonly
from ..backend import xp_of


@lru_cache(maxsize=512)
def _recurrence(taps: tuple, init: tuple, n: int) -> np.ndarray:
    L = len(init)
    if L == 0 or not taps:
        raise ValueError("need at least one tap and a non-empty initial state")
    if min(taps) < 0 or max(taps) >= L:
        raise ValueError("taps must lie in 0 .. L-1")
    total = max(int(n), L)
    x = np.zeros(total, dtype=np.uint8)
    x[:L] = np.asarray(init, dtype=np.uint8) & 1
    b = L - max(taps)                       # values that can be produced at once
    i = 0
    while i + L < total:
        m = min(b, total - (i + L))
        acc = x[i + taps[0]: i + taps[0] + m].copy()
        for t in taps[1:]:
            acc ^= x[i + t: i + t + m]
        x[i + L: i + L + m] = acc
        i += m
    return readonly(x[: int(n)].copy())


def recurrence(taps, init, n: int, xp=None):
    """n values of x(i + L) = XOR_{t in taps} x(i + t), x(0 .. L-1) = init. Returns (n,) uint8."""
    host = _recurrence(tuple(sorted(int(t) for t in taps)), tuple(int(v) & 1 for v in init), int(n))
    return on_xp(host, xp, ("rec", tuple(sorted(int(t) for t in taps)), tuple(int(v) & 1 for v in init), int(n)))


def _degree(poly: int) -> int:
    L = int(poly).bit_length() - 1
    if L < 1 or not (int(poly) & 1):
        raise ValueError("poly must have degree >= 1 and a constant term")
    return L


def poly_taps(poly: int) -> tuple:
    """Recurrence taps of the characteristic polynomial `poly` (bit L = x^L)."""
    L = _degree(poly)
    return tuple(t for t in range(L) if (int(poly) >> t) & 1)


def fibonacci(poly: int, state: int, n: int, xp=None):
    """Fibonacci LFSR with characteristic polynomial `poly`; `state` MSB = first output. Returns (n,) uint8."""
    L = _degree(poly)
    init = [(int(state) >> (L - 1 - i)) & 1 for i in range(L)]
    return recurrence(poly_taps(poly), init, n, xp=xp)


@lru_cache(maxsize=256)
def _galois(poly: int, state: int, n: int) -> np.ndarray:
    L = _degree(poly)
    mask = (1 << L) - 1
    p = int(poly) & mask
    r = int(state) & mask
    out = np.empty(int(n), dtype=np.uint8)
    for i in range(int(n)):
        o = (r >> (L - 1)) & 1
        out[i] = o
        r = (r << 1) & mask
        if o:
            r ^= p
    return readonly(out)


def galois(poly: int, state: int, n: int, xp=None):
    """Galois (CRC-register) LFSR: output the MSB, shift left, XOR poly on a 1. Returns (n,) uint8."""
    return on_xp(_galois(int(poly), int(state), int(n)), xp, ("gal", int(poly), int(state), int(n)))


def m_sequence(poly: int, state: int = 1, xp=None):
    """One period (2^L - 1 values) of the Fibonacci LFSR sequence of `poly` from `state` (default x(L-1) = 1,
    others 0). It is an m-sequence when `poly` is primitive (check with `is_m_sequence`)."""
    L = _degree(poly)
    return fibonacci(poly, state, (1 << L) - 1, xp=xp)


def is_m_sequence(seq) -> bool:
    """True when a 0/1 sequence of length 2^L - 1 has the two m-sequence properties: balance (2^(L-1) ones) and the
    two-valued periodic autocorrelation (N at lag 0, -1 at every other lag)."""
    s = np.asarray(seq).astype(np.int64) & 1
    N = s.size
    L = int(np.round(np.log2(N + 1)))
    if (1 << L) - 1 != N or s.sum() != (1 << (L - 1)):
        return False
    v = 1 - 2 * s
    ac = np.real(np.fft.ifft(np.abs(np.fft.fft(v)) ** 2))
    return bool(np.allclose(ac[0], N) and np.allclose(ac[1:], -1))


def whiten(bits, seq):
    """XOR of `bits` (..., n) with a whitening / scrambling sequence (n,) or (..., n) (broadcast), in the namespace
    of `bits`. Whitening and de-whitening are the same operation."""
    xp = xp_of(bits)
    s = xp.asarray(seq).astype(xp.uint8)
    n = bits.shape[-1]
    if s.shape[-1] < n:
        raise ValueError("whitening sequence shorter than the bits")
    return (bits.astype(xp.uint8) ^ s[..., :n]).astype(xp.uint8)
