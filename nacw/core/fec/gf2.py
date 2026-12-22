"""GF(2) linear algebra for frame checks: CRCs, cyclic-code syndromes and bit packing, batched on NumPy or CuPy.

A CRC over a fixed number of message bits is an affine map over GF(2): crc(m) = m M + c, with M an
(n_bits x width) 0/1 matrix and c the CRC of the all-zero message. A batch of candidate frames (every sync
hit, every bit phase, every polarity) is therefore checked in ONE matrix product, on the CPU (BLAS) or the GPU
(cuBLAS). The same holds for the syndrome of a cyclic block code (BCH, the POCSAG and P25 NID codes): the
remainder of the codeword polynomial modulo the generator is linear in the codeword bits.

Conventions (all functions):
  * `bits` are 0/1 integers (uint8 or bool) along the LAST axis; leading axes are a batch of frames.
  * Registers and remainders come back as bit vectors MSB-first: element 0 is the register's bit width-1.
    `bits_to_uint(v)` turns them into integers.
  * CRC model (the Rocksoft / "CRC catalogue" parameters): the register starts at `init`; each consumed bit b
    does  fb = msb(r) ^ b;  r = (r << 1) & mask;  if fb: r ^= poly.  `poly` is given with or without the
    leading x^width term (it is masked). After the last bit the register is reflected if `refout`, then
    XORed with `xorout`.
  * Bit order: `bits` are consumed in the order given, except with `refin=True`, where `bits` holds the message
    BYTES unpacked MSB-first (`np.unpackbits` order) and each group of 8 is consumed LSB-first (n_bits must be
    a multiple of 8). So for a byte-oriented CRC, pass `unpack_bits(bytes)` with the catalogue's refin /
    refout; for an air interface that already delivers bits in the order the CRC consumes them (BLE, Mode S)
    pass the received bits with refin=False.
  * Arithmetic: 0/1 operands in float32 (exact for fewer than 2^24 bits per frame) or float64, then mod 2. With
    CuPy and the environment variable CUPY_TF32 set to a non-zero value the float64 path is used, so a
    TF32 tensor-core GEMM can never be involved. Large batches are processed in chunks of at most
    `max_bytes` bytes of operand.
  * Tables (M, c, H) are built once on the host (lru_cache) and cached per device: no host round trip per call.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from nacw.core.backend import xp_of

DEFAULT_MAX_BYTES = 128 << 20          # operand bytes per matmul chunk


# ============================================================================================ host table builders
def _reflect(v: int, width: int) -> int:
    out = 0
    for _ in range(width):
        out = (out << 1) | (v & 1)
        v >>= 1
    return out


def _ints_to_bits(vals: list[int], width: int) -> np.ndarray:
    """Python ints -> (len(vals), width) uint8, MSB first."""
    if width <= 0:
        return np.zeros((len(vals), 0), dtype=np.uint8)
    nbytes = (width + 7) // 8
    if not vals:
        return np.zeros((0, width), dtype=np.uint8)
    buf = b"".join(int(v).to_bytes(nbytes, "big") for v in vals)
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8)).reshape(len(vals), 8 * nbytes)
    return np.ascontiguousarray(bits[:, 8 * nbytes - width:])


def _readonly(*arrs):
    for a in arrs:
        a.setflags(write=False)
    return arrs


@lru_cache(maxsize=256)
def _crc_tables_host(poly: int, width: int, n_bits: int, init: int, xorout: int, refin: bool, refout: bool):
    if width <= 0:
        raise ValueError("width must be positive")
    if n_bits < 0:
        raise ValueError("n_bits must be >= 0")
    if refin and n_bits % 8:
        raise ValueError("refin=True needs whole bytes (n_bits a multiple of 8)")
    mask = (1 << width) - 1
    top = 1 << (width - 1)
    p = poly & mask

    def step(r: int) -> int:                       # zero-input state transition
        return ((r << 1) & mask) ^ (p if r & top else 0)

    # the bit consumed at time i injects `p` and is then carried through n_bits-1-i zero-input steps
    cols = [0] * n_bits
    v = p
    for i in range(n_bits - 1, -1, -1):
        cols[i] = v
        v = step(v)
    r = init & mask
    for _ in range(n_bits):
        r = step(r)
    if refout:
        cols = [_reflect(c, width) for c in cols]
        r = _reflect(r, width)
    r ^= xorout & mask
    M = _ints_to_bits(cols, width)                 # rows in consumption order
    if refin:
        j = np.arange(n_bits)
        M = M[8 * (j // 8) + 7 - (j % 8)]          # input bit j is consumed at time u(j)
    M = np.ascontiguousarray(M)
    c = _ints_to_bits([r], width)[0].copy()
    return _readonly(M, c)


@lru_cache(maxsize=256)
def _remainder_matrix_host(gen: int, degree: int, n_bits: int) -> np.ndarray:
    """(n_bits, degree): row i = (x^(n_bits-1-i) mod g) as degree bits, MSB first."""
    if degree <= 0:
        raise ValueError("degree must be positive")
    if gen.bit_length() - 1 != degree:
        raise ValueError(f"generator 0x{gen:X} has degree {gen.bit_length() - 1}, not {degree}")
    top = 1 << degree
    rems = [0] * n_bits
    r = 1                                           # x^0 mod g
    for j in range(n_bits):                         # r = x^j mod g goes to row n_bits-1-j
        rems[n_bits - 1 - j] = r
        r <<= 1
        if r & top:
            r ^= gen
    return _readonly(_ints_to_bits(rems, degree))[0]


# ============================================================================================ device-side caching
_DEV_CACHE: dict = {}


def _tf32_requested() -> bool:
    return os.environ.get("CUPY_TF32", "0").strip() not in ("", "0")


def _on_xp(host: np.ndarray, xp, key, dtype=None):
    """`host` (cached, read-only) in namespace `xp`, converted to `dtype`; device copies are cached."""
    if xp is np and (dtype is None or host.dtype == dtype):
        return host
    dev = "cpu" if xp is np else xp.cuda.Device().id
    k = (key, np.dtype(dtype).str if dtype is not None else None, dev)
    a = _DEV_CACHE.get(k)
    if a is None:
        a = xp.asarray(host if dtype is None else host.astype(dtype))
        if xp is np:
            a.setflags(write=False)
        if len(_DEV_CACHE) > 512:
            _DEV_CACHE.pop(next(iter(_DEV_CACHE)))
        _DEV_CACHE[k] = a
    return a


def _work_dtype(xp, n: int):
    """float32 when exact (and no TF32 risk), else float64."""
    if n >= (1 << 24) or (xp is not np and _tf32_requested()):
        return np.float64
    return np.float32


def _gf2_matmul(bits, Mf, max_bytes: int):
    """(bits (..., n) 0/1) @ Mf (n, w) mod 2 -> uint8 (..., w); chunked over the flattened batch."""
    xp = xp_of(bits)
    shape = bits.shape
    n = shape[-1]
    if Mf.shape[0] != n:
        raise ValueError(f"bits have {n} columns, the matrix expects {Mf.shape[0]}")
    w = Mf.shape[1]
    b2 = bits.reshape(-1, n)
    B = b2.shape[0]
    out = xp.empty((B, w), dtype=xp.uint8)
    rows = max(1, int(max_bytes) // max(1, n * Mf.dtype.itemsize))
    for s in range(0, B, rows):
        acc = b2[s: s + rows].astype(Mf.dtype) @ Mf
        out[s: s + rows] = (acc.astype(xp.int32) & 1).astype(xp.uint8)
    return out.reshape(shape[:-1] + (w,))


# ============================================================================================ CRC
def crc_check_matrix(poly: int, width: int, n_bits: int, init: int = 0, xorout: int = 0, refin: bool = False,
                     refout: bool = False, xp=np):
    """The affine CRC map for messages of `n_bits` bits: returns `(M, c)`, M (n_bits, width) uint8 and
    c (width,) uint8, in namespace `xp`, such that  crc_bits = (bits @ M + c) mod 2  (register MSB first).
    Conventions in the module docstring. The arrays are cached and shared: do not modify them."""
    key = ("crc", poly, width, n_bits, init, xorout, bool(refin), bool(refout))
    M, c = _crc_tables_host(poly, width, n_bits, init, xorout, bool(refin), bool(refout))
    return _on_xp(M, xp, key + ("M",)), _on_xp(c, xp, key + ("c",))


def crc_batch(bits, poly: int, width: int, init: int = 0, xorout: int = 0, refin: bool = False, refout: bool = False,
              max_bytes: int = DEFAULT_MAX_BYTES):
    """CRC register of every frame: bits (..., n_bits) 0/1 -> (..., width) uint8 MSB first, on the backend of
    `bits`. One matrix product for the whole batch."""
    xp = xp_of(bits)
    n = bits.shape[-1]
    key = ("crc", poly, width, n, init, xorout, bool(refin), bool(refout))
    M, c = _crc_tables_host(poly, width, n, init, xorout, bool(refin), bool(refout))
    dt = _work_dtype(xp, n)
    r = _gf2_matmul(bits, _on_xp(M, xp, key + ("M",), dt), max_bytes)
    return r ^ _on_xp(c, xp, key + ("c",))


def crc_value(bits, poly: int, width: int, init: int = 0, xorout: int = 0, refin: bool = False, refout: bool = False,
              max_bytes: int = DEFAULT_MAX_BYTES):
    """`crc_batch` as integers: (...) uint64 (width <= 64)."""
    if width > 64:
        raise ValueError("crc_value needs width <= 64; use crc_batch")
    return bits_to_uint(crc_batch(bits, poly, width, init, xorout, refin, refout, max_bytes), "msb")


@lru_cache(maxsize=256)
def _crc_frame_tables_host(poly, width, n_msg, init, xorout, refin, refout):
    M, c = _crc_tables_host(poly, width, n_msg, init, xorout, refin, refout)
    S = np.ascontiguousarray(np.concatenate([M, np.eye(width, dtype=np.uint8)], axis=0))
    return _readonly(S)[0], c


def crc_ok(frames, n_msg: int, poly: int, width: int, init: int = 0, xorout: int = 0, refin: bool = False,
           refout: bool = False, max_bytes: int = DEFAULT_MAX_BYTES):
    """True where a frame of n_msg message bits followed by its `width` CRC bits (register MSB first, the
    form `crc_batch` returns) is consistent: frames (..., n_msg + width) -> bool (...). One matrix product."""
    xp = xp_of(frames)
    if frames.shape[-1] != n_msg + width:
        raise ValueError(f"frames have {frames.shape[-1]} bits, expected n_msg + width = {n_msg + width}")
    key = ("crcframe", poly, width, n_msg, init, xorout, bool(refin), bool(refout))
    S, c = _crc_frame_tables_host(poly, width, n_msg, init, xorout, bool(refin), bool(refout))
    r = _gf2_matmul(frames, _on_xp(S, xp, key + ("S",), _work_dtype(xp, n_msg + width)), max_bytes)
    return ~xp.any(r ^ _on_xp(c, xp, key + ("c",)), axis=-1)


@lru_cache(maxsize=64)
def _zero_input_host(poly: int, width: int, init: int, n_max: int) -> np.ndarray:
    """(n_max + 1, width) uint8: the register (MSB first, not reflected) after n zero-input steps from `init`."""
    mask = (1 << width) - 1
    top = 1 << (width - 1)
    p = poly & mask
    r = init & mask
    vals = [r]
    for _ in range(n_max):
        r = ((r << 1) & mask) ^ (p if r & top else 0)
        vals.append(r)
    Z = np.ascontiguousarray(_ints_to_bits(vals, width))
    return _readonly(Z)[0]


def crc_ragged(bits, n_bits, poly: int, width: int, init: int = 0, xorout: int = 0, refin: bool = False,
               refout: bool = False, max_bytes: int = DEFAULT_MAX_BYTES):
    """CRC register of every row's own first n_bits[p] bits: bits (P, L) 0/1 (message at the front, anything after
    it), n_bits (P,) -> (P, width) uint8 MSB first (the `crc_batch` form), in ONE matrix product for packets of any
    lengths and no read back. The message is moved to the end of the row (leading zeros leave a zero register
    unchanged), multiplied by the init-0 map of L bits, and the zero-input response of `init` after n_bits[p] steps
    (a table) is added; then refout and xorout. refin=True needs L and every n_bits a multiple of 8. Equals
    `crc_batch(bits[p, :n_bits[p]], ...)` row by row (tested)."""
    xp = xp_of(bits)
    P, L = bits.shape
    if refin and L % 8:
        raise ValueError("refin=True needs whole bytes (L a multiple of 8)")
    n = xp.minimum(xp.asarray(n_bits, dtype=xp.int64).reshape(P), L)
    j = xp.arange(L, dtype=xp.int64)[None, :]
    src = j - (L - n)[:, None]                                          # column of the message bit at column j
    shifted = xp.where(src >= 0, xp.take_along_axis(bits.astype(xp.uint8), xp.clip(src, 0, L - 1), axis=1), 0)
    M0, _ = _crc_tables_host(poly, width, L, 0, 0, bool(refin), False)
    key = ("crc0", poly, width, L, bool(refin))
    r = _gf2_matmul(shifted.astype(xp.uint8), _on_xp(M0, xp, key + ("M",), _work_dtype(xp, L)), max_bytes)
    Z = _on_xp(_zero_input_host(int(poly), int(width), int(init), int(L)), xp, ("crcZ", poly, width, init, L))
    r = r ^ Z[n]
    if refout:
        r = r[:, ::-1]
    if xorout:
        r = r ^ _on_xp(_ints_to_bits([int(xorout) & ((1 << width) - 1)], width)[0], xp, ("crcx", xorout, width))
    return xp.ascontiguousarray(r).astype(xp.uint8)


def crc_ok_ragged(bits, n_msg, poly: int, width: int, init: int = 0, xorout: int = 0, refin: bool = False,
                  refout: bool = False, max_bytes: int = DEFAULT_MAX_BYTES):
    """True where row p's n_msg[p] message bits are followed by their CRC (register MSB first, the `crc_ok` form):
    bits (P, L) with L >= n_msg + width -> (P,) bool, every packet length in one call, no read back."""
    xp = xp_of(bits)
    P, L = bits.shape
    n = xp.asarray(n_msg, dtype=xp.int64).reshape(P)
    reg = crc_ragged(bits, n, poly, width, init, xorout, refin, refout, max_bytes)
    idx = xp.clip(n[:, None] + xp.arange(width, dtype=xp.int64)[None, :], 0, L - 1)
    got = xp.take_along_axis(bits.astype(xp.uint8), idx, axis=1)
    return ~xp.any(reg ^ got, axis=1) & ((n + width) <= L)


# ============================================================================================ cyclic codes
def bch_syndrome_matrix(generator: int, n: int, k: int, xp=np):
    """Parity-check matrix H (n-k, n) uint8 of the cyclic (n, k) code with generator polynomial `generator`
    (degree n-k, given with its leading term): for a codeword c (MSB first, c[0] the coefficient of x^(n-1)),
    (c @ H.T) mod 2 is the remainder c(x) mod g(x) as n-k bits MSB first, the legacy `poly_remainder`. Zero
    for every codeword. Works for any cyclic code (BCH, POCSAG BCH(31,21), P25 NID BCH(63,16), CRCs as codes).
    The array is cached and shared: do not modify it."""
    if not 0 < k < n:
        raise ValueError("need 0 < k < n")
    R = _remainder_matrix_host(int(generator), n - k, n)
    return _on_xp(np.ascontiguousarray(R.T), xp, ("bchH", int(generator), n, k))


def syndromes(bits, H, max_bytes: int = DEFAULT_MAX_BYTES):
    """(bits @ H.T) mod 2: bits (..., n) 0/1, H (r, n) 0/1 (any backend; moved to the backend of `bits`)
    -> (..., r) uint8. All-zero rows mean every parity check is satisfied."""
    xp = xp_of(bits)
    Ht = xp.asarray(H).T
    n = bits.shape[-1]
    return _gf2_matmul(bits, xp.ascontiguousarray(Ht.astype(_work_dtype(xp, n))), max_bytes)


def poly_remainder_batch(bits, gen: int, degree: int, max_bytes: int = DEFAULT_MAX_BYTES):
    """Remainder of the polynomial with coefficients `bits` (MSB first, any length) modulo `gen` (degree
    `degree`, leading term included): (..., n) -> (..., degree) uint8 MSB first. Equals the legacy
    `poly_remainder` bit-serial loop (Mode S parity: gen 0x1FFF409, degree 24)."""
    xp = xp_of(bits)
    n = bits.shape[-1]
    R = _remainder_matrix_host(int(gen), int(degree), n)
    return _gf2_matmul(bits, _on_xp(R, xp, ("rem", int(gen), int(degree), n), _work_dtype(xp, n)), max_bytes)


# ============================================================================================ packed bits
def _shifts(xp, n: int, msb: bool, dtype):
    """Shift amounts n-1..0 (msb) or 0..n-1 (lsb). Built ascending and reversed: cupy.arange rejects a
    negative step with an unsigned dtype (OverflowError on CuPy 14.3)."""
    a = xp.arange(n, dtype=dtype)
    return a[::-1] if msb else a


def _check_order(order: str) -> bool:
    if order not in ("msb", "lsb"):
        raise ValueError("order must be 'msb' or 'lsb'")
    return order == "msb"


def pack_bits(bits, order: str = "msb"):
    """Bits (..., n) 0/1 -> bytes (..., ceil(n/8)) uint8; the last byte is zero-padded. `order="msb"` puts
    bit 0 of each group of 8 in the byte's MSB (np.packbits), "lsb" in its LSB (air order of byte
    interfaces such as BLE and 802.15.4)."""
    msb = _check_order(order)
    xp = xp_of(bits)
    shape = bits.shape
    n = shape[-1]
    nb = (n + 7) // 8
    b = bits.astype(xp.uint8)
    if nb * 8 != n:
        b = xp.concatenate([b, xp.zeros(shape[:-1] + (nb * 8 - n,), dtype=xp.uint8)], axis=-1)
    b = b.reshape(shape[:-1] + (nb, 8))
    sh = _shifts(xp, 8, msb, xp.uint8)
    return (b << sh).sum(axis=-1, dtype=xp.uint8)


def unpack_bits(packed, n_bits: int | None = None, order: str = "msb"):
    """Bytes (..., nb) uint8 -> bits (..., n_bits) uint8 (default all nb*8), inverse of `pack_bits`."""
    msb = _check_order(order)
    xp = xp_of(packed)
    p = packed.astype(xp.uint8)
    sh = _shifts(xp, 8, msb, xp.uint8)
    b = (p[..., None] >> sh) & xp.uint8(1)
    b = b.reshape(p.shape[:-1] + (p.shape[-1] * 8,))
    return b if n_bits is None else b[..., :n_bits]


def bits_to_uint(bits, order: str = "msb"):
    """Bits (..., w) 0/1, w <= 64 -> (...) uint64. "msb": bits[..., 0] is the most significant bit."""
    msb = _check_order(order)
    xp = xp_of(bits)
    w = bits.shape[-1]
    if w > 64:
        raise ValueError("at most 64 bits per integer")
    sh = _shifts(xp, w, msb, xp.uint64)
    return (bits.astype(xp.uint64) << sh).sum(axis=-1, dtype=xp.uint64)


def uint_to_bits(v, n_bits: int, order: str = "msb", xp=None):
    """Integers (...) (Python int or array, < 2^64) -> bits (..., n_bits) uint8; inverse of `bits_to_uint`.
    `xp` picks the namespace for a Python int (default NumPy); an array keeps its own."""
    msb = _check_order(order)
    if n_bits > 64:
        raise ValueError("at most 64 bits per integer")
    if isinstance(v, (int, np.integer)):
        xp = xp or np
        v = xp.asarray(np.uint64(v))
    else:
        xp = xp_of(v)
    v = v.astype(xp.uint64)
    sh = _shifts(xp, n_bits, msb, xp.uint64)
    return ((v[..., None] >> sh) & xp.uint64(1)).astype(xp.uint8)


__all__ = ["crc_check_matrix", "crc_batch", "crc_value", "crc_ok", "crc_ragged", "crc_ok_ragged", "bch_syndrome_matrix", "syndromes",
           "poly_remainder_batch", "pack_bits", "unpack_bits", "bits_to_uint", "uint_to_bits", "DEFAULT_MAX_BYTES"]
