"""Constellation mappers and max-log soft demappers (BPSK .. 256-QAM, IEEE 802.11 and 3GPP bit orders), pi/2-BPSK,
QBPSK detection and differential PSK (DBPSK, DQPSK, pi/4-DQPSK, 8DPSK), batched on NumPy or CuPy.

    sym  = map_bits(bits, "64qam", order="ieee80211")     # (..., n*6) 0/1 -> (..., n) complex64, unit energy
    llr  = demap_soft(sym_eq, "64qam", noise_var=nv)       # (..., n*6) float32, > 0 means bit 0
    bits = demap_hard(sym_eq, "64qam")                     # (..., n*6) uint8, nearest point
    q    = qbpsk_metric(sym_eq, sc=data_sc)                # (...) in [-1, 1], > 0: QBPSK (HT-SIG / VHT-SIG-A2)
    z    = diff_detect(y)                                  # y[n] conj(y[n-1])
    llr  = dpsk_soft(z, "bt_edr_8dpsk", noise_var=nv)      # (..., (n-1)*3)

Conventions
-----------
* Bits are 0/1 integers along the LAST axis, m bits per symbol in transmission order b0, b1, ..., b(m-1) (b0 is
  the first bit of the symbol's group, as the standards number them). Leading axes are a batch. LLRs come out
  in the same order.
* Label index: wherever an integer stands for a bit group (`constellation()`, DPSK phase tables), b0 is its MOST
  significant bit: index = sum_j b_j 2^(m-1-j).
* LLR = log P(b=0 | y) / P(b=1 | y): positive means 0, so the hard decision is `llr < 0`. Max-log:
  LLR = (min_{x: b=1} |y - x|^2 - min_{x: b=0} |y - x|^2) / N0, with N0 = `noise_var` = E|n|^2 the complex
  (I + Q) noise variance per symbol on the scale of the unit-energy constellation, i.e. after equalisation
  noise_var = 1 / SNR. `noise_var` is a scalar, one value per row (shape y.shape[:-1]) or one per symbol (shape
  y.shape). For BPSK this is the exact LLR (e.g. 3GPP BPSK: 2 sqrt(2) (Re y + Im y) / N0, the srsRAN formula).
* Every QAM label map used here is separable (I bits only move I, Q bits only move Q), so the max-log LLR of an
  I bit is computed from Re y alone over the sqrt(M) levels of the I axis: exactly the 2-D max-log value
  (the Q term is the same under both hypotheses and cancels). Tests check it against brute force over all M
  points.
* Unit average energy: normalisation 1 (BPSK), 1/sqrt(2), 1/sqrt(10), 1/sqrt(42), 1/sqrt(170).
* float32 / complex64 throughout; constant tables are built once on the host and cached per device.

Bit orders (`order=`)
---------------------
"ieee80211"  IEEE 802.11 17.3.5.8 (and the HT / VHT / HE clauses that reuse it): BPSK b0: 0 -> -1, 1 -> +1.
             QPSK .. 256-QAM: the first half of the group (b0 .. b(m/2-1)) sets I, the second half sets Q; each
             axis is Gray coded with its first bit as the most significant: level = 2 G(c) - (L - 1), G the
             Gray-to-binary map, L = 2^(m/2) (16-QAM I: 00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3).
"3gpp"       3GPP TS 36.211 7.1 / TS 38.211 5.1: BPSK (1 - 2 b0)(1 + j)/sqrt(2) (on the diagonal, unlike
             802.11). QPSK .. 256-QAM: bits interleaved, b0 -> I sign, b1 -> Q sign, b2 -> I next level, b3 -> Q,
             ...; per axis level = t(c0)(2^(k-1) - t(c1)(2^(k-2) - ... (2 - t(c(k-1))))), t(b) = 1 - 2b
             (16-QAM: [(1-2b0)(2-(1-2b2)) + j(1-2b1)(2-(1-2b3))]/sqrt(10)).

Sources and how each mapping was verified (the bit orders are not in the project catalog)
-----------------------------------------------------------------------------------------
* 802.11 BPSK, QPSK, 16-QAM, 64-QAM: gr-ieee802-11 (bastibl, maint-3.10) lib/constellations_impl.cc
  (`d_constellation[i]`) with lib/utils.cc `split_symbols`, which builds the table index from a bit group as
  `out |= bit_k << k`: the FIRST bit is the index's LEAST significant bit, so table[i] has b_k = (i >> k) & 1.
  The 64-QAM decision_maker (bit 0 = re > 0, bit 1 = |re| < 4 level, ...) agrees.
* 802.11 256-QAM (and BPSK .. 64-QAM again, QBPSK): cloud9477 gr-ieee80211 lib/cloud80211phy.cc
  `C8P_QAM_TAB_256QAM` etc. with `bitsToChips` (`chip |= bit_i << i`: first bit = LSB, same as above); its
  `procSymQamToLlr` (bit 0 from Re, bit 1 from 8 - |Re|, ..., bits 4..7 from Im) confirms first half on I.
* 3GPP BPSK .. 64-QAM: srsRAN_4G lib/src/phy/modem/lte_tables.c (`set_*table`, levels from lte_tables.h)
  indexed by `srsran_bit_pack` (lib/src/phy/utils/bit.c: first bit -> MOST significant bit of the index), so
  table[i] has b_k = (i >> (m-1-k)) & 1.
* 3GPP 256-QAM: the loop in srsRAN_4G `set_256QAMtable` (identical to srsRAN_Project
  modulation_mapper_lut_impl.cpp `modulator_table_s`), same index convention.
  The test file holds all these tables transcribed with their own index convention and compares point by point.
* pi/2-BPSK (TS 38.211 5.1.1): srsRAN_Project lib/phy/upper/channel_modulation/modulation_mapper_lut_impl.cpp
  (`cf_table_even` / `cf_table_odd`, selected by the bit index within the codeword, origin 0) and
  demodulation_mapper_impl.cpp (odd symbols demapped as BPSK of (Im y, -Re y)).
* QBPSK: cloud80211phy.cc `C8P_QAM_TAB_QBPSK` = {-j, +j} for bit 0, 1 (802.11 BPSK rotated by +90 degrees).
* DPSK phase-change tables (index = bit group, first bit in time = MSB; phase of y[n] conj(y[n-1])):
    80211b_dbpsk     0 -> 0, 1 -> pi.
    80211b_dqpsk     00 -> 0, 01 -> +pi/2, 11 -> pi, 10 -> -pi/2 (= 3 pi/2).
                     Both from github.com/sinhavikashk/Wifi-SSID-Detection-using-SDR src/wifi_dsss_rx.m (the
                     802.11b receiver the catalog cites): DBPSK `real(d) < 0 -> 1`; `DQ = [0 0; 0 1; 1 1; 1 0]`
                     for phase changes 0, +90, 180, -90 degrees, (d0, d1) in transmit order. That receiver uses
                     the DQPSK table for the CCK phi1 term (which 802.11 defines with the same DQPSK encoding
                     table as the 2 Mb/s Barker mode) and validates frames by FCS; it has no 2 Mb/s Barker path,
                     so the table is confirmed through CCK only.
    bt_edr_pi4dqpsk  00 -> pi/4, 01 -> 3pi/4, 11 -> -3pi/4, 10 -> -pi/4.
    bt_edr_8dpsk     000 -> 0, 001 -> pi/4, 011 -> pi/2, 010 -> 3pi/4, 110 -> pi, 111 -> -3pi/4, 101 -> -pi/2,
                     100 -> -pi/4.
                     Both from the Bluetooth Core Specification 6.0, Vol 2 Part A (Radio) 3.2.1.2, Tables 3.3 /
                     3.4 (bluetooth.com HTML, downloaded): S_k = S_(k-1) exp(j phi_k), b_(2k-1) / b_(3k-2) first.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import xp_of
from ._util import per_row

SCHEMES = {"bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}
ORDERS = ("ieee80211", "3gpp")

_PI = math.pi
DPSK_TABLES = {
    "80211b_dbpsk": (0.0, _PI),
    "80211b_dqpsk": (0.0, _PI / 2, -_PI / 2, _PI),
    "bt_edr_pi4dqpsk": (_PI / 4, 3 * _PI / 4, -_PI / 4, -3 * _PI / 4),
    "bt_edr_8dpsk": (0.0, _PI / 4, 3 * _PI / 4, _PI / 2, -_PI / 4, -_PI / 2, _PI, -3 * _PI / 4),
}


# ============================================================================================ host tables
def bits_per_symbol(scheme: str) -> int:
    try:
        return SCHEMES[scheme.lower()]
    except KeyError:
        raise ValueError(f"unknown scheme {scheme!r}; one of {sorted(SCHEMES)}") from None


def _check_order(order: str) -> str:
    o = order.lower()
    if o not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    return o


def _gray_decode(c) -> int:
    """Gray code (tuple of bits, first = MSB) -> binary value."""
    v, acc = 0, 0
    for b in c:
        acc ^= int(b)
        v = (v << 1) | acc
    return v


def _level_80211(c) -> int:
    L = 1 << len(c)
    return 2 * _gray_decode(c) - (L - 1)


def _level_3gpp(c) -> int:
    k = len(c)
    r = 1 - 2 * int(c[-1])
    for i in range(k - 2, -1, -1):
        r = (1 - 2 * int(c[i])) * ((1 << (k - 1 - i)) - r)
    return r


def _readonly(*arrs):
    for a in arrs:
        a.setflags(write=False)
    return arrs


@lru_cache(maxsize=32)
def _spec(scheme: str, order: str):
    """Per (scheme, order): (points (M,) complex64 indexed MSB-first, axes, norm).

    axes: tuple of (projection, bit_positions, levels_int (L,), labels (L, k) uint8 indexed by the axis label c
    (first axis bit = MSB), pos2lab (L, k) uint8 labels sorted by level). projection is "re", "im" or "diag"
    (Re(y conj(1+j))/sqrt(2)). Levels are integers; divide by `norm` for unit energy."""
    m = bits_per_symbol(scheme)
    order = _check_order(order)
    if m == 1:
        lab = np.array([[0], [1]], dtype=np.uint8)
        if order == "ieee80211":
            lev = np.array([-1, 1])
            axes = (("re", (0,), lev, lab),)
        else:
            lev = np.array([1, -1])
            axes = (("diag", (0,), lev, lab),)
        norm = 1.0
    else:
        k = m // 2
        L = 1 << k
        norm = math.sqrt(2.0 * (L * L - 1) / 3.0)
        lab = np.array([[(a >> (k - 1 - j)) & 1 for j in range(k)] for a in range(L)], dtype=np.uint8)
        if order == "ieee80211":
            lev = np.array([_level_80211(c) for c in lab])
            ipos, qpos = tuple(range(k)), tuple(range(k, m))
        else:
            lev = np.array([_level_3gpp(c) for c in lab])
            ipos, qpos = tuple(range(0, m, 2)), tuple(range(1, m, 2))
        axes = (("re", ipos, lev, lab), ("im", qpos, lev, lab))
    out = []
    for proj, pos, lev, lab in axes:
        Lx = len(lev)
        order_idx = np.argsort(lev)
        if not np.array_equal(lev[order_idx], np.arange(-(Lx - 1), Lx, 2)):
            raise AssertionError("levels are not the PAM grid")          # construction check
        pos2lab = np.ascontiguousarray(lab[order_idx])
        out.append((proj, pos, tuple(int(v) for v in lev), _readonly(lab.copy())[0], _readonly(pos2lab)[0]))
    # full point table, index MSB-first
    M = 1 << m
    pts = np.zeros(M, dtype=np.complex128)
    for i in range(M):
        b = [(i >> (m - 1 - j)) & 1 for j in range(m)]
        for proj, pos, lev, lab, _ in out:
            a = 0
            for j in pos:
                a = (a << 1) | b[j]
            v = lev[a] / norm
            if proj == "re":
                pts[i] += v
            elif proj == "im":
                pts[i] += 1j * v
            else:
                pts[i] += v * (1 + 1j) / math.sqrt(2)
    return _readonly(pts.astype(np.complex64))[0], tuple(out), norm


_DEV_CACHE: dict = {}


def _on_xp(host: np.ndarray, xp, key):
    if xp is np:
        return host
    k = (key, xp.cuda.Device().id)
    a = _DEV_CACHE.get(k)
    if a is None:
        a = xp.asarray(host)
        if len(_DEV_CACHE) > 128:
            _DEV_CACHE.pop(next(iter(_DEV_CACHE)))
        _DEV_CACHE[k] = a
    return a


def constellation(scheme: str, order: str = "ieee80211", xp=np):
    """`(points (M,) complex64, labels (M, m) uint8)`: point i carries the bits labels[i] = b0 .. b(m-1) with b0
    the most significant bit of i. Unit average energy. Cached and shared: do not modify."""
    pts, _, _ = _spec(scheme.lower(), _check_order(order))
    m = bits_per_symbol(scheme)
    labels = _label_table(m)
    return _on_xp(pts, xp, ("pts", scheme.lower(), order.lower())), _on_xp(labels, xp, ("labels", m))


@lru_cache(maxsize=16)
def _label_table(m: int) -> np.ndarray:
    M = 1 << m
    return _readonly(np.array([[(i >> (m - 1 - j)) & 1 for j in range(m)] for i in range(M)], dtype=np.uint8))[0]


# ============================================================================================ helpers
def _noise_scale(noise_var, y, xp):
    """1 / noise_var shaped to broadcast against y (..., n): scalar, per row y.shape[:-1], or per symbol y.shape."""
    if np.isscalar(noise_var) or (hasattr(noise_var, "ndim") and noise_var.ndim == 0):
        return xp.float32(1.0 / float(noise_var))
    nv = xp.asarray(noise_var, dtype=xp.float32)
    if nv.shape == y.shape:
        return 1.0 / nv
    if nv.shape == y.shape[:-1] or nv.size == int(np.prod(y.shape[:-1], dtype=np.int64)):
        return (1.0 / nv.reshape(y.shape[:-1]))[..., None]
    raise ValueError(f"noise_var shape {nv.shape} fits neither the rows {y.shape[:-1]} nor the symbols {y.shape}")


def _project(y, proj, xp):
    if proj == "re":
        return y.real.astype(xp.float32, copy=False)
    if proj == "im":
        return y.imag.astype(xp.float32, copy=False)
    return ((y.real + y.imag) * np.float32(1 / math.sqrt(2))).astype(xp.float32, copy=False)


def _bits_to_groups(bits, m: int):
    n = bits.shape[-1]
    if n % m:
        raise ValueError(f"{n} bits is not a multiple of {m} bits per symbol")
    return bits.reshape(bits.shape[:-1] + (n // m, m))


def _group_index(groups, xp):
    """(..., n, m) 0/1 -> (..., n) int32 index, first bit = MSB."""
    m = groups.shape[-1]
    w = xp.asarray((1 << np.arange(m - 1, -1, -1)).astype(np.int32))
    return (groups.astype(xp.int32) * w).sum(axis=-1, dtype=xp.int32)


# ============================================================================================ QAM
def map_bits(bits, scheme: str, order: str = "ieee80211"):
    """Bits (..., n*m) 0/1 -> symbols (..., n) complex64 (unit average energy) in the given bit order."""
    xp = xp_of(bits)
    m = bits_per_symbol(scheme)
    pts, _ = constellation(scheme, order, xp)
    idx = _group_index(_bits_to_groups(bits, m), xp)
    return pts[idx]


def demap_soft(y, scheme: str, order: str = "ieee80211", noise_var=1.0, llr_clip: float | None = None):
    """Max-log LLRs (..., n*m) float32 of equalised symbols y (..., n) (complex; positive LLR means bit 0).
    `noise_var` = E|n|^2 per symbol (scalar, per row or per symbol); `llr_clip` limits |LLR|."""
    xp = xp_of(y)
    m = bits_per_symbol(scheme)
    _, axes, norm = _spec(scheme.lower(), _check_order(order))
    inv = _noise_scale(noise_var, y, xp)
    out = xp.empty(y.shape + (m,), dtype=xp.float32)
    for proj, pos, lev, lab, _ in axes:
        r = _project(y, proj, xp)
        k = len(pos)
        m0 = [None] * k
        m1 = [None] * k
        for l_, a in enumerate(lev):
            d = r - np.float32(a / norm)
            d = d * d
            for j in range(k):
                tgt = m1 if lab[l_, j] else m0
                if tgt[j] is None:
                    tgt[j] = d.copy() if k > 1 else d
                else:
                    xp.minimum(tgt[j], d, out=tgt[j])
        for j in range(k):
            out[..., pos[j]] = (m1[j] - m0[j]) * inv
    out = out.reshape(y.shape[:-1] + (y.shape[-1] * m,))
    if llr_clip is not None:
        xp.clip(out, -float(llr_clip), float(llr_clip), out=out)
    return out


def demap_hard(y, scheme: str, order: str = "ieee80211"):
    """Nearest-point bits (..., n*m) uint8 of symbols y (..., n) (per-axis slicing, no LLRs)."""
    xp = xp_of(y)
    m = bits_per_symbol(scheme)
    _, axes, norm = _spec(scheme.lower(), _check_order(order))
    out = xp.empty(y.shape + (m,), dtype=xp.uint8)
    for proj, pos, lev, _, pos2lab in axes:
        L = len(lev)
        r = _project(y, proj, xp) * np.float32(norm)
        p = xp.clip(xp.floor((r + L) * 0.5), 0, L - 1).astype(xp.int32)
        lab = xp.take(_on_xp(pos2lab, xp, ("pos2lab", scheme.lower(), order.lower(), proj)), p, axis=0)
        for j, bp in enumerate(pos):
            out[..., bp] = lab[..., j]
    return out.reshape(y.shape[:-1] + (y.shape[-1] * m,))


# ============================================================================================ pi/2-BPSK
def _pi2_rot(n: int, i0, B_shape, xp, conj: bool):
    """exp(+-j pi/2 ((i0 + i) mod 2)) for i = 0..n-1, shaped (..., n) (i0 scalar or per row)."""
    if np.isscalar(i0) or (hasattr(i0, "ndim") and i0.ndim == 0):
        odd = (xp.arange(n, dtype=xp.int64) + int(i0)) % 2
    else:
        B = int(np.prod(B_shape, dtype=np.int64))
        i0r = per_row(i0, B, xp, xp.int64).reshape(tuple(B_shape) + (1,))
        odd = (xp.arange(n, dtype=xp.int64) + i0r) % 2
    j = -1j if conj else 1j
    return xp.where(odd == 1, xp.complex64(j), xp.complex64(1))


def map_pi2_bpsk(bits, i0=0):
    """TS 38.211 5.1.1 pi/2-BPSK: bits (..., n) -> d(i) = exp(j pi ((i0+i) mod 2)/2) (1 - 2b)(1 + j)/sqrt(2),
    complex64. `i0` (scalar or per row) is the index of the first bit within the codeword (srsRAN: 0)."""
    xp = xp_of(bits)
    base = (1 - 2 * bits.astype(xp.float32)) * np.float32(1 / math.sqrt(2))
    s = (base + 1j * base).astype(xp.complex64)
    return s * _pi2_rot(bits.shape[-1], i0, bits.shape[:-1], xp, conj=False)


def demap_pi2_bpsk(y, noise_var=1.0, i0=0):
    """Exact LLRs (..., n) float32 of pi/2-BPSK symbols: de-rotate odd symbols by -j, then the 3GPP BPSK LLR
    2 sqrt(2) (Re + Im) / N0 (positive = bit 0)."""
    xp = xp_of(y)
    z = y.astype(xp.complex64, copy=False) * _pi2_rot(y.shape[-1], i0, y.shape[:-1], xp, conj=True)
    return demap_soft(z, "bpsk", "3gpp", noise_var)


# ============================================================================================ QBPSK
def qbpsk_metric(y, sc=None):
    """q = (sum Q^2 - sum I^2) / (sum Q^2 + sum I^2) over the data subcarriers of every equalised OFDM symbol
    y (..., n_sc) -> (...) float32 in [-1, 1]. q > 0: the energy is on the imaginary axis (QBPSK, the 802.11
    HT-SIG / VHT-SIG-A2 test); q < 0: BPSK. `sc` selects subcarriers: None (all), integer indices or a bool
    mask over the last axis."""
    xp = xp_of(y)
    if sc is not None:
        sc = xp.asarray(sc)
        y = y[..., xp.nonzero(sc)[0]] if sc.dtype == bool else xp.take(y, sc, axis=-1)
    i2 = (y.real.astype(xp.float32) ** 2).sum(axis=-1)
    q2 = (y.imag.astype(xp.float32) ** 2).sum(axis=-1)
    den = i2 + q2
    return xp.where(den > 0, (q2 - i2) / xp.where(den > 0, den, 1), 0).astype(xp.float32)


def map_qbpsk(bits):
    """QBPSK: bit 0 -> -j, bit 1 -> +j (802.11 BPSK rotated by +90 degrees), complex64."""
    xp = xp_of(bits)
    return (1j * (2 * bits.astype(xp.float32) - 1)).astype(xp.complex64)


def demap_qbpsk(y, noise_var=1.0):
    """Exact LLRs of QBPSK symbols: -4 Im(y) / N0 (positive = bit 0)."""
    xp = xp_of(y)
    return (-4.0 * y.imag.astype(xp.float32) * _noise_scale(noise_var, y, xp)).astype(xp.float32)


# ============================================================================================ differential PSK
def dpsk_table(table) -> np.ndarray:
    """Phase changes (radians, float64, host) of a named table in DPSK_TABLES or of an explicit sequence whose
    length is a power of two, indexed by the bit group (first bit in time = MSB)."""
    if isinstance(table, str):
        try:
            t = DPSK_TABLES[table]
        except KeyError:
            raise ValueError(f"unknown DPSK table {table!r}; one of {sorted(DPSK_TABLES)}") from None
    else:
        t = table
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    M = t.size
    if M < 2 or M & (M - 1):
        raise ValueError("a DPSK table needs 2^k entries")
    return t


def diff_detect(y):
    """Differential detection z[n] = y[n + 1] conj(y[n]): (..., n) -> (..., n - 1) complex64. The angle of z
    is the phase change from one symbol to the next (a constant carrier offset becomes a constant rotation)."""
    xp = xp_of(y)
    y = y.astype(xp.complex64, copy=False)
    return y[..., 1:] * xp.conj(y[..., :-1])


def dpsk_encode(bits, table, phase0: float = 0.0):
    """Differential encoding for tests and synthesis: bits (..., n*k) -> symbols (..., n + 1) complex64, the
    first being the reference exp(j phase0), then S_i = S_(i-1) exp(j phi(group_i))."""
    xp = xp_of(bits)
    t = dpsk_table(table)
    k = int(round(math.log2(t.size)))
    idx = _group_index(_bits_to_groups(bits, k), xp)
    ph = xp.asarray(t)[idx]
    ph = xp.concatenate([xp.full(ph.shape[:-1] + (1,), float(phase0)), ph], axis=-1)
    th = xp.cumsum(ph, axis=-1)
    th = xp.mod(th, 2 * math.pi)
    return xp.exp(1j * th).astype(xp.complex64)


def _dpsk_metrics(z, t, xp):
    """Re(z exp(-j phi_k)) for every table entry: generator of (k, (...) float32)."""
    zr = z.real.astype(xp.float32)
    zi = z.imag.astype(xp.float32)
    for kk, p in enumerate(t):
        c, s = np.float32(math.cos(p)), np.float32(math.sin(p))
        yield kk, zr * c + zi * s


def dpsk_hard(z, table):
    """Hard decisions (..., n*k) uint8 from differential products z (..., n): the table entry with the largest
    Re(z exp(-j phi)) (nearest phase change), its bits first-in-time first."""
    xp = xp_of(z)
    t = dpsk_table(table)
    k = int(round(math.log2(t.size)))
    best = None
    arg = xp.zeros(z.shape, dtype=xp.int32)
    for kk, mt in _dpsk_metrics(z, t, xp):
        if best is None:
            best = mt
            continue
        better = mt > best
        arg = xp.where(better, kk, arg)
        best = xp.where(better, mt, best)
    lab = xp.take(_on_xp(_label_table(k), xp, ("labels", k)), arg, axis=0)
    return lab.reshape(z.shape[:-1] + (z.shape[-1] * k,))


def dpsk_soft(z, table, noise_var=1.0, llr_clip: float | None = None):
    """Max-log LLRs (..., n*k) float32 (positive = bit 0) from differential products z = y[n] conj(y[n-1]):
    LLR_b = [max_{phi: b=0} Re(z e^-j phi) - max_{phi: b=1} Re(z e^-j phi)] / N0. This is the max-log form of the
    two-symbol metric |y[n] - y[n-1] e^{j phi}|^2 / (2 N0), with N0 = `noise_var` = E|n|^2 of y per symbol
    (scalar, per row or per symbol of z)."""
    xp = xp_of(z)
    t = dpsk_table(table)
    k = int(round(math.log2(t.size)))
    lab = _label_table(k)
    inv = _noise_scale(noise_var, z, xp)
    mx0 = [None] * k
    mx1 = [None] * k
    for kk, mt in _dpsk_metrics(z, t, xp):
        for j in range(k):
            tgt = mx1 if lab[kk, j] else mx0
            if tgt[j] is None:
                tgt[j] = mt.copy()
            else:
                xp.maximum(tgt[j], mt, out=tgt[j])
    out = xp.empty(z.shape + (k,), dtype=xp.float32)
    for j in range(k):
        out[..., j] = (mx0[j] - mx1[j]) * inv
    out = out.reshape(z.shape[:-1] + (z.shape[-1] * k,))
    if llr_clip is not None:
        xp.clip(out, -float(llr_clip), float(llr_clip), out=out)
    return out


__all__ = ["SCHEMES", "ORDERS", "DPSK_TABLES", "bits_per_symbol", "constellation", "map_bits", "demap_soft",
           "demap_hard", "map_pi2_bpsk", "demap_pi2_bpsk", "qbpsk_metric", "map_qbpsk", "demap_qbpsk",
           "dpsk_table", "diff_detect", "dpsk_encode", "dpsk_hard", "dpsk_soft"]
