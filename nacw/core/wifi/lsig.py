"""802.11 non-HT SIGNAL field (L-SIG, and RL-SIG, its HE/EHT repetition): pack, parse, rate tables, PPDU timing.

Batched over (..., 24) 0/1 arrays on NumPy or CuPy. All functions are pure bit / integer logic.

Bit order (transmission order = array order, bit 0 first):
  bits 0-3   RATE R1 R2 R3 R4 (R1 first; table below as the standard prints it, R1 leftmost)
  bit  4     reserved (0)
  bits 5-16  LENGTH, 12 bits, LSB first (PSDU octets; for HT/VHT/HE/EHT a spoofed value giving TXTIME)
  bit  17    even parity over bits 0-16
  bits 18-23 tail, six zeros

Constants and sources:
  * RATE codes 6 = 1101, 9 = 1111, 12 = 0101, 18 = 0111, 24 = 1001, 36 = 1011, 48 = 0001, 54 = 0011 (catalog
    wifi_ofdm_80211ag; identical to cloud80211phy.cc LEGACY_RATE_BITS and to gr-ieee802-11 utils.cc rate_field
    read MSB first; tested against a transcription of cloud signalCheckLegacy).
  * Per-rate N_BPSC and code rate (BPSK 1/2, BPSK 3/4, QPSK 1/2, QPSK 3/4, 16-QAM 1/2, 16-QAM 3/4, 64-QAM 2/3,
    64-QAM 3/4): gr-ieee802-11 utils.cc ofdm_param and cloud80211phy.cc signalParserL (copied). N_DBPS is derived
    as 48 data subcarriers x N_BPSC x R; the test checks N_DBPS / 4 us = the nominal rate and equality with the
    utils.cc n_dbps column.
  * Duration: 20 us + 4 us x ceil((16 + 8 LENGTH + 6) / N_DBPS) (+6 us signal extension, 2.4 GHz ERP) (catalog;
    N_SYM matches gr-ieee802-11 frame_param). Spoofed L-SIG LENGTH of later formats: LENGTH = ceil((TXTIME - SE -
    20) / 4) x 3 - 3 - m, m = 0 HT/VHT/EHT, 2 HE SU/TB, 1 HE MU (catalog wifi_ht_80211n / wifi_he_80211ax from ns-3).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec.gf2 import _on_xp

from . import _fields

RATE_BITS = {               # R1, R2, R3, R4 (R1 transmitted first)
    6: (1, 1, 0, 1), 9: (1, 1, 1, 1), 12: (0, 1, 0, 1), 18: (0, 1, 1, 1),
    24: (1, 0, 0, 1), 36: (1, 0, 1, 1), 48: (0, 0, 0, 1), 54: (0, 0, 1, 1),
}
RATE_MODULATION = {         # rate Mbps -> (N_BPSC, code rate numerator, denominator)
    6: (1, 1, 2), 9: (1, 3, 4), 12: (2, 1, 2), 18: (2, 3, 4),
    24: (4, 1, 2), 36: (4, 3, 4), 48: (6, 2, 3), 54: (6, 3, 4),
}
N_SD_NONHT = 48             # data subcarriers of a 20 MHz non-HT symbol
SYMBOL_US = 4               # 20 MHz clocking (3.2 us + 0.8 us GI)
PREAMBLE_SIG_US = 20        # L-STF 8 + L-LTF 8 + L-SIG 4
SIGNAL_EXTENSION_US_2G4 = 6
RATES_MBPS = tuple(sorted(RATE_BITS))


def n_bpsc_of(rate_mbps: int) -> int:
    return RATE_MODULATION[int(rate_mbps)][0]


def code_rate_of(rate_mbps: int) -> tuple:
    return RATE_MODULATION[int(rate_mbps)][1:]


def n_cbps_of(rate_mbps: int) -> int:
    return N_SD_NONHT * n_bpsc_of(rate_mbps)


def n_dbps_of(rate_mbps: int) -> int:
    """Data bits per OFDM symbol: 48 x N_BPSC x R (24, 36, 48, 72, 96, 144, 192, 216)."""
    nb, num, den = RATE_MODULATION[int(rate_mbps)]
    return N_SD_NONHT * nb * num // den


def rate_code(rate_mbps: int) -> int:
    """The 4-bit RATE value R1 + 2 R2 + 4 R3 + 8 R4 (R1 is bit 0, transmitted first)."""
    b = RATE_BITS[int(rate_mbps)]
    return b[0] | (b[1] << 1) | (b[2] << 2) | (b[3] << 3)


@lru_cache(maxsize=1)
def _code_tables_host():
    """code (0..15) -> rate Mbps (0 invalid), N_DBPS (0 invalid); rate (0..54) -> code (-1 invalid)."""
    rate = np.zeros(16, dtype=np.int32)
    ndbps = np.zeros(16, dtype=np.int32)
    code_of_rate = np.full(55, -1, dtype=np.int32)
    for r in RATES_MBPS:
        c = rate_code(r)
        rate[c] = r
        ndbps[c] = n_dbps_of(r)
        code_of_rate[r] = c
    for a in (rate, ndbps, code_of_rate):
        a.setflags(write=False)
    return rate, ndbps, code_of_rate


def _ndbps_of_rate_array(rate_mbps, xp):
    rate_t, ndbps_t, code_t = _code_tables_host()
    r = xp.asarray(rate_mbps).astype(xp.int32)
    ok = (r >= 0) & (r <= 54)
    code = xp.take(_on_xp(code_t, xp, ("lsig_code_of_rate",)), xp.clip(r, 0, 54))
    ok &= code >= 0
    nd = xp.take(_on_xp(ndbps_t, xp, ("lsig_ndbps",)), xp.clip(code, 0, 15))
    return xp.where(ok, nd, 0).astype(xp.int32), ok, code


def lsig_pack(rate_mbps, length, *, xp=None):
    """L-SIG bits: rate (Mbps, one of RATES_MBPS) and LENGTH (0..4095), scalars or arrays -> (..., 24) uint8 with
    reserved 0, even parity and six tail zeros. Raises ValueError for an invalid rate or length (one sync)."""
    xp = _fields.ns((rate_mbps, length), xp)
    shape = _fields.batch_shape((rate_mbps, length), xp)
    _, ok, code = _ndbps_of_rate_array(rate_mbps, xp)
    if not bool(xp.all(ok)):
        raise ValueError(f"rate must be one of {RATES_MBPS} Mbps")
    _fields.check_range("LENGTH", length, 0, 4095, xp)
    out = _fields.pack((("code", 0, 4), ("length", 5, 12)), 24, {"code": code, "length": length}, xp, shape)
    out[..., 17] = (out[..., :17].sum(axis=-1) & 1).astype(xp.uint8)
    return out


_LSIG_SPEC = (("code", 0, 4), ("reserved", 4, 1), ("length", 5, 12), ("ones", 0, 18, "count"),
              ("tail", 18, 6, "count"))


def lsig_parse(bits):
    """Parse (..., 24) L-SIG bits (hard decisions after the Viterbi). Returns a dict of (...) arrays:
      rate_mbps int32 (0 if the RATE code is invalid), rate_code int32 (R1 + 2 R2 + 4 R3 + 8 R4), length int32,
      n_dbps int32 (0 if invalid), parity_ok, tail_ok, reserved_ok, rate_valid, ok (all four) bool."""
    xp = xp_of(bits)
    if bits.shape[-1] != 24:
        raise ValueError("L-SIG has 24 bits")
    f = _fields.extract(bits, _LSIG_SPEC)
    rate_t, ndbps_t, _ = _code_tables_host()
    code = f["code"]
    rate = xp.take(_on_xp(rate_t, xp, ("lsig_rate",)), code)
    nd = xp.take(_on_xp(ndbps_t, xp, ("lsig_ndbps",)), code)
    parity_ok = (f["ones"] & 1) == 0
    tail_ok = f["tail"] == 0
    reserved_ok = f["reserved"] == 0
    rate_valid = rate > 0
    return {
        "rate_mbps": rate, "rate_code": code, "length": f["length"], "n_dbps": nd,
        "parity_ok": parity_ok, "tail_ok": tail_ok, "reserved_ok": reserved_ok, "rate_valid": rate_valid,
        "ok": parity_ok & tail_ok & reserved_ok & rate_valid,
    }


def n_data_symbols(rate_mbps, length):
    """N_SYM = ceil((16 + 8 LENGTH + 6) / N_DBPS): (...) int32, -1 where the rate is invalid."""
    xp = _fields.ns((rate_mbps, length), None)
    nd, ok, _ = _ndbps_of_rate_array(rate_mbps, xp)
    L = xp.asarray(length).astype(xp.int64)
    nsym = (22 + 8 * L + xp.maximum(nd, 1) - 1) // xp.maximum(nd, 1)
    return xp.where(ok, nsym, -1).astype(xp.int32)


def ppdu_duration_us(rate_mbps, length, signal_extension_us=0):
    """Non-HT PPDU duration in us: 20 + 4 N_SYM (+ signal extension, 6 us for 2.4 GHz ERP-OFDM).
    (...) int32, -1 where the rate is invalid."""
    xp = _fields.ns((rate_mbps, length), None)
    nsym = n_data_symbols(rate_mbps, length)
    d = PREAMBLE_SIG_US + SYMBOL_US * nsym.astype(xp.int32) + xp.asarray(signal_extension_us, dtype=xp.int32)
    return xp.where(nsym >= 0, d, -1).astype(xp.int32)


def spoofed_txtime_us(length, m=0, signal_extension_us=0):
    """Upper bound of the TXTIME encoded by the L-SIG LENGTH of an HT / VHT / HE / EHT PPDU (RATE 6 Mbps):
    TXTIME <= 20 + 4 (LENGTH + 3 + m) / 3 + SE, from LENGTH = ceil((TXTIME - SE - 20)/4) x 3 - 3 - m with m = 0
    (HT, VHT, EHT), 2 (HE SU, HE TB), 1 (HE MU). (...) float32; exact multiple of 4 us when m matches."""
    xp = _fields.ns((length, m), None)
    L = xp.asarray(length).astype(xp.float32)
    return (PREAMBLE_SIG_US + 4.0 * (L + 3.0 + xp.asarray(m, dtype=xp.float32)) / 3.0
            + xp.asarray(signal_extension_us, dtype=xp.float32)).astype(xp.float32)


__all__ = ["RATE_BITS", "RATE_MODULATION", "RATES_MBPS", "N_SD_NONHT", "SIGNAL_EXTENSION_US_2G4",
           "n_bpsc_of", "code_rate_of", "n_cbps_of", "n_dbps_of", "rate_code",
           "lsig_pack", "lsig_parse", "n_data_symbols", "ppdu_duration_us", "spoofed_txtime_us"]
