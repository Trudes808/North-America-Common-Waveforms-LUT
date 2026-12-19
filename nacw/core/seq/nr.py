"""5G NR SS/PBCH-block reference sequences: PSS, SSS, PBCH DM-RS, the SSB resource layout, and the numerology helper.

Sources (catalog record `nr_fr1_dl`, docs/catalog/04_cellular.yaml, from TS 38.211 V19.5.0 7.4.2, 7.4.1.4, 7.4.3;
cross-checked against srsRAN_4G sync/pss_nr.c, sync/sss_nr.c, ch_estimation/dmrs_pbch.c on 2026-12-19):

* PSS: d(n) = 1 - 2 x(m), m = (n + 43 N_ID2) mod 127, x(i + 7) = (x(i + 4) + x(i)) mod 2,
  [x(6) .. x(0)] = [1 1 1 0 1 1 0]. SSB symbol 0, subcarriers 56..182 of the 240-subcarrier block.
* SSS: d(n) = [1 - 2 x0((n + m0) mod 127)] [1 - 2 x1((n + m1) mod 127)], m0 = 15 floor(N_ID1 / 112) + 5 N_ID2,
  m1 = N_ID1 mod 112, x0(i + 7) = x0(i + 4) + x0(i), x1(i + 7) = x1(i + 1) + x1(i), both [x(6) .. x(0)] = [0 .. 0 1].
  SSB symbol 2, subcarriers 56..182. PCI = 3 N_ID1 + N_ID2, 0..1007.
* PBCH DM-RS: r(m) = QPSK of the Gold sequence with c_init = 2^11 (i_SSB' + 1)(floor(PCI / 4) + 1)
  + 2^6 (i_SSB' + 1) + (PCI mod 4), m = 0..143; mapped every 4th subcarrier from v = PCI mod 4 on symbols 1 and 3
  (k = v .. 236 + v) and on symbol 2 (k = v .. 44 + v and 192 + v .. 236 + v), in increasing k, then l.
  i_SSB' = 2 LSBs of the SSB index + 4 x half-frame (L_max = 4), or the 3 LSBs of the SSB index (L_max = 8).
* PBCH data REs: the 576 PBCH REs (symbols 1 and 3: k = 0..239; symbol 2: k = 0..47 and 192..239) minus the 144
  DM-RS = 432 (864 bits QPSK), in increasing k, then l.
* SS_REF (the GSCN frequency) is subcarrier k = 120 of the block; NR has no DC null.
* Numerology (catalog cp_formula): Tc = 1 / (480e3 x 4096), kappa = 64, N_u = 2048 kappa 2^-mu Tc,
  N_CP = 144 kappa 2^-mu Tc, + 16 kappa Tc for l = 0 and l = 7 x 2^mu (the first symbol of every 0.5 ms).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import host_ints, ns, on_xp, readonly
from .gold import gold_c, qpsk
from .lfsr import recurrence

SSB_SUBCARRIERS = 240
SSB_SYMBOLS = 4
SS_REF_K = 120
PSS_K = readonly(np.arange(56, 183, dtype=np.int64))
SSS_K = readonly(np.arange(56, 183, dtype=np.int64))
PSS_SYMBOL, SSS_SYMBOL = 0, 2


# ------------------------------------------------------------------------------------------------------- PSS / SSS
@lru_cache(maxsize=1)
def _pss_table() -> np.ndarray:
    x = np.asarray(recurrence((0, 4), [0, 1, 1, 0, 1, 1, 1], 127)).astype(np.int64)   # x(0)..x(6)
    n = np.arange(127)
    return readonly(np.stack([1 - 2 * x[(n + 43 * i) % 127] for i in range(3)]).astype(np.float32))


def pss(n_id2, xp=None):
    """NR PSS for N_ID2 (scalar or array) -> (..., 127) float32 (+-1)."""
    ids = host_ints(n_id2)
    if np.any((ids < 0) | (ids > 2)):
        raise ValueError("N_ID2 must be 0, 1 or 2")
    T = on_xp(_pss_table(), xp, "nr_pss")
    return T[int(ids)] if ids.ndim == 0 else T[ns(xp).asarray(ids)]


@lru_cache(maxsize=1)
def _sss_table() -> np.ndarray:
    init = [1, 0, 0, 0, 0, 0, 0]
    x0 = np.asarray(recurrence((0, 4), init, 127)).astype(np.int64)
    x1 = np.asarray(recurrence((0, 1), init, 127)).astype(np.int64)
    pci = np.arange(1008)
    id1, id2 = pci // 3, pci % 3
    m0 = 15 * (id1 // 112) + 5 * id2
    m1 = id1 % 112
    n = np.arange(127)
    d = (1 - 2 * x0[(n[None] + m0[:, None]) % 127]) * (1 - 2 * x1[(n[None] + m1[:, None]) % 127])
    return readonly(d.astype(np.float32))


def sss_all(xp=None):
    """All 1008 NR SSS -> (1008, 127) float32 (+-1), row = PCI = 3 N_ID1 + N_ID2."""
    return on_xp(_sss_table(), xp, "nr_sss")


def sss(n_id1, n_id2, xp=None):
    """NR SSS for N_ID1 (0..335) and N_ID2 (0..2) (scalars or broadcastable arrays) -> (..., 127) float32."""
    a, b = np.broadcast_arrays(host_ints(n_id1), host_ints(n_id2))
    if np.any((a < 0) | (a > 335) | (b < 0) | (b > 2)):
        raise ValueError("N_ID1 in 0..335 and N_ID2 in 0..2")
    T = sss_all(xp=xp)
    pci = 3 * a + b
    return T[int(pci)] if pci.ndim == 0 else T[ns(xp).asarray(pci)]


# ---------------------------------------------------------------------------------------------------- PBCH DM-RS
def i_ssb_bar(ssb_index, half_frame, l_max: int):
    """i_SSB' of the PBCH DM-RS: (ssb_index mod 4) + 4 half_frame for L_max = 4, ssb_index mod 8 for L_max = 8."""
    s, h = np.broadcast_arrays(host_ints(ssb_index), host_ints(half_frame))
    if int(l_max) == 4:
        return (s & 3) + 4 * (h & 1)
    if int(l_max) == 8:
        return s & 7
    raise ValueError("L_max must be 4 or 8 (FR1)")


def pbch_dmrs_c_init(pci, i_bar):
    p, i = np.broadcast_arrays(host_ints(pci), host_ints(i_bar))
    return (1 << 11) * (i + 1) * (p // 4 + 1) + (1 << 6) * (i + 1) + (p % 4)


def pbch_dmrs(pci, i_ssb_bar_, xp=None):
    """PBCH DM-RS r(0..143) for PCI (0..1007) and i_SSB' (0..7) (scalars or broadcastable arrays) -> (..., 144)
    complex64, in the order of `pbch_dmrs_positions`."""
    p, i = np.broadcast_arrays(host_ints(pci), host_ints(i_ssb_bar_))
    if np.any((p < 0) | (p > 1007) | (i < 0) | (i > 7)):
        raise ValueError("PCI in 0..1007 and i_SSB' in 0..7")
    return qpsk(gold_c(pbch_dmrs_c_init(p, i), 288, xp=xp))


@lru_cache(maxsize=4)
def _layout(v: int):
    """(dmrs l, dmrs k, data l, data k) for DM-RS offset v (host, read-only)."""
    lk = []
    for l in (1, 2, 3):
        ks = np.arange(240) if l != 2 else np.concatenate([np.arange(48), np.arange(192, 240)])
        lk.append(np.stack([np.full(ks.size, l), ks], axis=1))
    re = np.concatenate(lk)                                    # increasing k within each l, then l
    is_dmrs = (re[:, 1] % 4) == v
    d, x = re[is_dmrs], re[~is_dmrs]
    return tuple(readonly(a.astype(np.int64).copy()) for a in (d[:, 0], d[:, 1], x[:, 0], x[:, 1]))


def _positions(pci, which: int):
    p = host_ints(pci)
    if p.ndim == 0:
        lay = _layout(int(p) % 4)
        return lay[which], lay[which + 1]
    ls = np.stack([_layout(int(v) % 4)[which] for v in p.reshape(-1)]).reshape(p.shape + (-1,))
    ks = np.stack([_layout(int(v) % 4)[which + 1] for v in p.reshape(-1)]).reshape(p.shape + (-1,))
    return ls, ks


def pbch_dmrs_positions(pci):
    """(l, k) of the 144 PBCH DM-RS REs: SSB-relative symbol (1..3) and subcarrier (0..239); host int64, shape
    (144,) or (*S, 144) for an array of PCIs."""
    return _positions(pci, 0)


def pbch_data_positions(pci):
    """(l, k) of the 432 PBCH data REs, in mapping order; host int64, (432,) or (*S, 432)."""
    return _positions(pci, 2)


def ssb_bin(k):
    """SSB subcarrier k -> signed FFT bin offset from the block centre (SS_REF, k = 120)."""
    if np.isscalar(k):
        return int(k) - SS_REF_K
    X = ns(k)
    return X.asarray(k).astype(X.int64) - SS_REF_K


def ssb_grid(pci, i_ssb_bar_=0, pbch=None, xp=None):
    """The SS/PBCH block as a (..., 4, 240) complex64 grid (symbols 0..3 x subcarriers 0..239): PSS (symbol 0),
    SSS (symbol 2), PBCH DM-RS and PBCH data (`pbch` (..., 432) complex symbols in mapping order, zeros if None).
    Amplitude scaling factors (beta) are all 1."""
    X = ns(xp)
    p, i = np.broadcast_arrays(host_ints(pci), host_ints(i_ssb_bar_))
    S = p.shape
    flat_p = p.reshape(-1)
    B = flat_p.size
    g = X.zeros((B, SSB_SYMBOLS, SSB_SUBCARRIERS), dtype=X.complex64)
    g[:, PSS_SYMBOL, 56:183] = pss(flat_p % 3, xp=X)
    g[:, SSS_SYMBOL, 56:183] = sss(flat_p // 3, flat_p % 3, xp=X)
    rows = X.arange(B)[:, None]
    dl, dk = pbch_dmrs_positions(flat_p)
    g[rows, X.asarray(dl), X.asarray(dk)] = pbch_dmrs(flat_p, i.reshape(-1), xp=X)
    if pbch is not None:
        pl, pk = pbch_data_positions(flat_p)
        v = X.asarray(pbch).astype(X.complex64).reshape(B, 432)
        g[rows, X.asarray(pl), X.asarray(pk)] = v
    return g.reshape(S + (SSB_SYMBOLS, SSB_SUBCARRIERS))


# ---------------------------------------------------------------------------------------------------- numerology
def numerology(scs_hz: float, fs: float) -> dict:
    """FFT size and normal-CP lengths in samples for subcarrier spacing `scs_hz` (15e3 x 2^mu) at sample rate `fs`,
    from the catalog CP formula. Raises when the lengths are not whole samples at that rate."""
    mu = np.log2(float(scs_hz) / 15e3)
    if abs(mu - round(mu)) > 1e-9 or mu < 0:
        raise ValueError("scs must be 15 kHz x 2^mu")
    mu = int(round(mu))
    tc, kappa = 1.0 / (480e3 * 4096), 64
    per = float(fs) * tc
    vals = {"nfft": 2048 * kappa * 2.0 ** -mu * per, "cp_other": 144 * kappa * 2.0 ** -mu * per,
            "cp_extra": 16 * kappa * per}
    out = {}
    for k, v in vals.items():
        if abs(v - round(v)) > 1e-6:
            raise ValueError(f"{k} = {v} samples is not an integer at fs = {fs}")
        out[k] = int(round(v))
    out["cp_first"] = out["cp_other"] + out["cp_extra"]
    out.update({"mu": mu, "scs": float(scs_hz), "fs": float(fs), "n_symb_slot": 14, "slot_s": 1e-3 / 2 ** mu,
                "long_symbols_per_half_ms": 1, "long_every": 7 * 2 ** mu})
    return out
