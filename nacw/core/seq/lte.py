"""LTE (E-UTRA) downlink reference sequences: PSS, SSS, CRS, PBCH scrambling, and the grid helpers to place them.

Sources (catalog record `lte_dl`, docs/catalog/04_cellular.yaml, from TS 36.211 V19.3.0; cross-checked against
srsRAN_4G sync/pss.c, sync/gen_sss.c, ch_estimation/refsignal_dl.c, common/sequence.c on 2026-12-19):

* PSS (6.11.1): d_u(n) = exp(-j pi u n (n+1) / 63), n = 0..30; exp(-j pi u (n+1)(n+2) / 63), n = 31..61, i.e. the
  length-63 Zadoff-Chu sequence with its middle element removed; roots u = 25, 29, 34 for N_ID2 = 0, 1, 2. Mapped to
  the 62 subcarriers k = n - 31 + 6 N_RB around DC (FFT bins -31..-1, +1..+31; the DC subcarrier is not used).
* SSS (6.11.2): two interleaved length-31 m-sequences, scrambled by c0 / c1 (N_ID2) and z1 (m0 / m1); the
  subframe-0 and subframe-5 versions swap s0 and s1. m0, m1 from N_ID1 (formula in `sss_m0_m1`). PCI = 3 N_ID1 + N_ID2.
* CRS (6.10.1): r(m) = QPSK of c(n) with c_init = 2^10 (7 (ns + 1) + l + 1)(2 PCI + 1) + 2 PCI + N_CP, mapped to
  k = 6 m + (v + PCI mod 6) mod 6, a(m) = r(m + N_RB^max - N_RB) with N_RB^max = 110 (the offset and 110 are from
  srsRAN refsignal_dl.c, SRSRAN_MAX_PRB = 110, and TS 36.211 6.10.1.2). v: port 0 -> 0 at l = 0, 3 at l = N_symb - 3;
  port 1 the reverse (catalog); ports 2 / 3 in l = 1 with v = 3 (ns mod 2) and 3 + 3 (ns mod 2) (srsRAN
  refsignal_cs_v; catalog gives only "ports 2/3 in l = 1").
* PBCH scrambling: c(n) with c_init = PCI (catalog), 1920 bits per 40 ms with normal CP.
* MIB CRC mask by antenna-port count (TS 36.212 Table 5.3.1.1-1, catalog): 1 -> 0x0000, 2 -> 0xFFFF, 4 -> 0x5555.
* Numerology (catalog lut.ofdm): 15 kHz, CP 160 / 144 Ts (normal; first symbol of each slot / others), 512 Ts extended,
  Ts = 1 / (15000 x 2048); FFT size per bandwidth 128 / 256 / 512 / 1024 / 1536 / 2048 for N_RB 6 / 15 / 25 / 50 / 75
  / 100 (srsRAN phy_common.c, the usual implementation choice).

Identities (N_ID1, N_ID2, PCI) may be scalars or integer arrays; arrays give a leading batch axis. Sequences come back
in the namespace `xp` (None = NumPy).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import host_ints, ns, on_xp, readonly
from .gold import gold_c, qpsk
from .lfsr import recurrence
from .zc import zadoff_chu

PSS_ROOTS = (25, 29, 34)
SYNC_BINS = readonly(np.concatenate([np.arange(-31, 0), np.arange(1, 32)]).astype(np.int64))
N_RB_MAX = 110
MIB_CRC_MASK = {1: 0x0000, 2: 0xFFFF, 4: 0x5555}
PCFICH_CFI_CODEWORDS = {   # catalog lte_dl known_structure (from srsRAN pcfich.c)
    1: "01101101101101101101101101101101",
    2: "10110110110110110110110110110110",
    3: "11011011011011011011011011011011",
}
FFT_SIZE_BY_NRB = {6: 128, 15: 256, 25: 512, 50: 1024, 75: 1536, 100: 2048}
FDD_SSS_SYMBOL, FDD_PSS_SYMBOL = 5, 6           # symbol index in slots 0 and 10, normal CP (catalog)


# ------------------------------------------------------------------------------------------------------------ PSS
@lru_cache(maxsize=4)
def _pss_host(n_id2: int) -> np.ndarray:
    z = np.asarray(zadoff_chu(PSS_ROOTS[n_id2], 63))
    return readonly(np.delete(z, 31).astype(np.complex64))


def pss(n_id2, xp=None):
    """PSS d_u(0..61) for N_ID2 (scalar or array) -> (..., 62) complex64."""
    ids = host_ints(n_id2)
    if np.any((ids < 0) | (ids > 2)):
        raise ValueError("N_ID2 must be 0, 1 or 2")
    tab = readonly(np.stack([_pss_host(i) for i in range(3)]))
    T = on_xp(tab, xp, "lte_pss")
    return T[int(ids)] if ids.ndim == 0 else T[ns(xp).asarray(ids)]


# ------------------------------------------------------------------------------------------------------------ SSS
def sss_m0_m1(n_id1):
    """(m0, m1) of TS 36.211 6.11.2.1 for N_ID1 (scalar or array): q' = floor(N_ID1 / 30),
    q = floor((N_ID1 + q'(q'+1)/2) / 30), m' = N_ID1 + q(q+1)/2, m0 = m' mod 31, m1 = (m0 + floor(m'/31) + 1) mod 31."""
    n = host_ints(n_id1)
    qp = n // 30
    q = (n + qp * (qp + 1) // 2) // 30
    mp = n + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    return m0, m1


@lru_cache(maxsize=1)
def _sss_tilde():
    init = [0, 0, 0, 0, 1]
    s = 1 - 2 * np.asarray(recurrence((0, 2), init, 31)).astype(np.int8)
    c = 1 - 2 * np.asarray(recurrence((0, 3), init, 31)).astype(np.int8)
    z = 1 - 2 * np.asarray(recurrence((0, 1, 2, 4), init, 31)).astype(np.int8)
    return s, c, z


@lru_cache(maxsize=2)
def _sss_table(subframe: int) -> np.ndarray:
    """(504, 62) float32 indexed by PCI."""
    st, ct, zt = _sss_tilde()
    n = np.arange(31)
    pci = np.arange(504)
    id1, id2 = pci // 3, pci % 3
    m0, m1 = sss_m0_m1(id1)
    s0 = st[(n[None] + m0[:, None]) % 31]
    s1 = st[(n[None] + m1[:, None]) % 31]
    c0 = ct[(n[None] + id2[:, None]) % 31]
    c1 = ct[(n[None] + id2[:, None] + 3) % 31]
    z0 = zt[(n[None] + (m0 % 8)[:, None]) % 31]
    z1 = zt[(n[None] + (m1 % 8)[:, None]) % 31]
    d = np.empty((504, 62), dtype=np.float32)
    if subframe == 0:
        d[:, 0::2] = s0 * c0
        d[:, 1::2] = s1 * c1 * z0
    else:
        d[:, 0::2] = s1 * c0
        d[:, 1::2] = s0 * c1 * z1
    return readonly(d)


def _check_subframe(subframe) -> int:
    sf = int(subframe)
    if sf not in (0, 5):
        raise ValueError("the SSS is defined for subframe 0 or 5")
    return sf


def sss_all(subframe, xp=None):
    """All 504 SSS of subframe 0 or 5 -> (504, 62) float32 (+-1), row = PCI = 3 N_ID1 + N_ID2."""
    sf = _check_subframe(subframe)
    return on_xp(_sss_table(sf), xp, ("lte_sss", sf))


def sss(n_id1, n_id2, subframe, xp=None):
    """SSS d(0..61) for N_ID1 (0..167), N_ID2 (0..2) (scalars or broadcastable arrays) -> (..., 62) float32."""
    a, b = np.broadcast_arrays(host_ints(n_id1), host_ints(n_id2))
    if np.any((a < 0) | (a > 167) | (b < 0) | (b > 2)):
        raise ValueError("N_ID1 in 0..167 and N_ID2 in 0..2")
    T = sss_all(subframe, xp=xp)
    pci = 3 * a + b
    return T[int(pci)] if pci.ndim == 0 else T[ns(xp).asarray(pci)]


# ------------------------------------------------------------------------------------------------- grid helpers
def k_to_bin(k, n_rb):
    """Downlink subcarrier index k (0 .. 12 N_RB - 1) -> signed FFT bin offset from DC (the DC subcarrier is skipped:
    k < 6 N_RB -> k - 6 N_RB, else k - 6 N_RB + 1). Works on scalars and arrays of any namespace."""
    half = 6 * int(n_rb)
    if np.isscalar(k):
        return int(k) - half + (1 if int(k) >= half else 0)
    X = ns(k)
    kk = X.asarray(k).astype(X.int64)
    return kk - half + (kk >= half).astype(X.int64)


def place(values, bins, nfft: int, xp=None):
    """Values (..., n) on signed FFT bins (n,) -> (..., nfft) complex64 frequency vectors in FFT order (bin b at
    index b mod nfft), zeros elsewhere."""
    X = ns(xp) if xp is not None else ns(values)
    v = X.asarray(values)
    b = np.asarray(bins.get() if hasattr(bins, "get") else bins, dtype=np.int64) % int(nfft)
    out = X.zeros(v.shape[:-1] + (int(nfft),), dtype=X.complex64)
    out[..., X.asarray(b)] = v
    return out


def numerology(n_rb: int) -> dict:
    """FFT size, sample rate and CP lengths (samples) for an LTE carrier of N_RB resource blocks (normal CP)."""
    n_rb = int(n_rb)
    if n_rb not in FFT_SIZE_BY_NRB:
        raise ValueError(f"N_RB must be one of {sorted(FFT_SIZE_BY_NRB)}")
    nfft = FFT_SIZE_BY_NRB[n_rb]
    return {"n_rb": n_rb, "nfft": nfft, "fs": 15000.0 * nfft, "scs": 15000.0,
            "cp_first": 160 * nfft // 2048, "cp_other": 144 * nfft // 2048, "cp_extended": 512 * nfft // 2048,
            "n_symb_slot": 7, "n_symb_slot_extended": 6, "n_used": 12 * n_rb, "slot_s": 0.5e-3}


# ------------------------------------------------------------------------------------------------------------ CRS
def crs_symbols(port: int = 0, ncp: int = 1) -> tuple:
    """Symbol indices l within a slot that carry the CRS of `port` (ncp = 1 normal CP, 0 extended)."""
    n_symb = 7 if int(ncp) == 1 else 6
    if port in (0, 1):
        return (0, n_symb - 3)
    if port in (2, 3):
        return (1,)
    raise ValueError("port must be 0..3")


def crs_c_init(pci, ns_, l, ncp: int = 1):
    """c_init of the CRS of symbol l in slot ns: 2^10 (7 (ns + 1) + l + 1)(2 PCI + 1) + 2 PCI + N_CP."""
    pci, ns_, l = np.broadcast_arrays(host_ints(pci), host_ints(ns_), host_ints(l))
    return (1 << 10) * (7 * (ns_ + 1) + l + 1) * (2 * pci + 1) + 2 * pci + int(ncp)


def crs(pci, ns_, l, n_rb, port: int = 0, ncp: int = 1, xp=None):
    """CRS of antenna `port` in OFDM symbol l of slot ns (0..19) for a carrier of n_rb RBs.

    pci, ns_, l: scalars or broadcastable integer arrays (shape S). Returns (values (*S, 2 n_rb) complex64,
    k (*S, 2 n_rb) int64): the reference values and their subcarrier indices k (0 .. 12 n_rb - 1, ascending). Use
    `k_to_bin(k, n_rb)` for FFT bins."""
    n_rb = int(n_rb)
    if not 6 <= n_rb <= N_RB_MAX:
        raise ValueError("n_rb must lie in 6..110")
    P, S, L = np.broadcast_arrays(host_ints(pci), host_ints(ns_), host_ints(l))
    allowed = crs_symbols(port, ncp)
    if not np.all(np.isin(L, allowed)):
        raise ValueError(f"port {port} has CRS only in symbols {allowed} of a slot")
    if np.any((P < 0) | (P > 503) | (S < 0) | (S > 19)):
        raise ValueError("PCI in 0..503 and slot in 0..19")
    ci = crs_c_init(P, S, L, ncp)
    c = gold_c(ci, 4 * N_RB_MAX, xp=xp)                       # r(m), m = 0 .. 2 N_RB^max - 1
    r = qpsk(c)
    off = N_RB_MAX - n_rb
    vals = r[..., off: off + 2 * n_rb]
    if port == 0:
        v = np.where(L == 0, 0, 3)
    elif port == 1:
        v = np.where(L == 0, 3, 0)
    elif port == 2:
        v = 3 * (S % 2)
    else:
        v = 3 + 3 * (S % 2)
    shift = (v + P % 6) % 6
    k = 6 * np.arange(2 * n_rb, dtype=np.int64) + shift[..., None]
    X = ns(xp)
    return vals, (X.asarray(k) if X is not np else k)


def pbch_scrambling(pci, n: int = 1920, xp=None):
    """PBCH scrambling sequence c(0 .. n-1) with c_init = PCI -> (..., n) uint8."""
    return gold_c(host_ints(pci), n, xp=xp)
