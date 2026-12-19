"""Tests of nacw.core.dsp.qam: QAM mappers / max-log demappers (802.11 and 3GPP orders), pi/2-BPSK, QBPSK, DPSK.

Reference tables below are transcribed from public implementations (downloaded 2026-12-19) as integer (I, Q)
pairs in units of the constellation's level (divide by sqrt(2), sqrt(10), sqrt(42), sqrt(170) for unit energy;
BPSK in 802.11 is unscaled, 3GPP BPSK is in units of 1/sqrt(2)). Each source's own index convention:

* GR80211_*: bastibl/gr-ieee802-11 (maint-3.10) lib/constellations_impl.cc `d_constellation[i]`; lib/utils.cc
  `split_symbols` puts the k-th bit of a group in bit k of i (first bit = LSB).
* CLOUD80211_*: cloud9477/gr-ieee80211 lib/cloud80211phy.cc `C8P_QAM_TAB_*`; `bitsToChips` packs the same way
  (first bit = LSB).
* SRSRAN4G_*: srsRAN_4G lib/src/phy/modem/lte_tables.c `set_*table` (levels from lte_tables.h); the table is
  indexed with `srsran_bit_pack` (lib/src/phy/utils/bit.c), first bit = MSB. The 256-QAM list is the output of the
  `set_256QAMtable` loop of that file, run verbatim.
* pi/2-BPSK: srsRAN_Project lib/phy/upper/channel_modulation/modulation_mapper_lut_impl.cpp `cf_table_even` /
  `cf_table_odd` (units of 1/sqrt(2)), selected by the bit index within the codeword.
* DPSK: 802.11b from sinhavikashk/Wifi-SSID-Detection-using-SDR src/wifi_dsss_rx.m (`DQ = [0 0; 0 1; 1 1; 1 0]`
  for phase changes 0, +90, 180, -90 degrees; DBPSK `real(d) < 0 -> 1`); Bluetooth EDR from the Core
  Specification 6.0 Vol 2 Part A 3.2.1.2 Tables 3.3 and 3.4.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.dsp import qam

# ------------------------------------------------------------------------------------- transcribed reference tables
GR80211_BPSK = [  # (I, Q) pairs, 2 points
    -1, 0, 1, 0
]
GR80211_QPSK = [  # (I, Q) pairs, 4 points
    -1, -1, 1, -1, -1, 1, 1, 1
]
GR80211_16QAM = [  # (I, Q) pairs, 16 points
    -3, -3, 3, -3, -1, -3, 1, -3, -3, 3, 3, 3, -1, 3, 1, 3, -3, -1, 3, -1, -1, -1, 1, -1, -3, 1, 3, 1, -1, 1, 1, 1
]
GR80211_64QAM = [  # (I, Q) pairs, 64 points
    -7, -7, 7, -7, -1, -7, 1, -7, -5, -7, 5, -7, -3, -7, 3, -7, -7, 7, 7, 7, -1, 7, 1, 7, -5, 7, 5, 7, -3, 7, 3, 7,
    -7, -1, 7, -1, -1, -1, 1, -1, -5, -1, 5, -1, -3, -1, 3, -1, -7, 1, 7, 1, -1, 1, 1, 1, -5, 1, 5, 1, -3, 1, 3, 1,
    -7, -5, 7, -5, -1, -5, 1, -5, -5, -5, 5, -5, -3, -5, 3, -5, -7, 5, 7, 5, -1, 5, 1, 5, -5, 5, 5, 5, -3, 5, 3, 5,
    -7, -3, 7, -3, -1, -3, 1, -3, -5, -3, 5, -3, -3, -3, 3, -3, -7, 3, 7, 3, -1, 3, 1, 3, -5, 3, 5, 3, -3, 3, 3, 3
]
CLOUD80211_QBPSK = [  # (I, Q) pairs, 2 points
    0, -1, 0, 1
]
CLOUD80211_16QAM = [  # (I, Q) pairs, 16 points
    -3, -3, 3, -3, -1, -3, 1, -3, -3, 3, 3, 3, -1, 3, 1, 3, -3, -1, 3, -1, -1, -1, 1, -1, -3, 1, 3, 1, -1, 1, 1, 1
]
CLOUD80211_64QAM = [  # (I, Q) pairs, 64 points
    -7, -7, 7, -7, -1, -7, 1, -7, -5, -7, 5, -7, -3, -7, 3, -7, -7, 7, 7, 7, -1, 7, 1, 7, -5, 7, 5, 7, -3, 7, 3, 7,
    -7, -1, 7, -1, -1, -1, 1, -1, -5, -1, 5, -1, -3, -1, 3, -1, -7, 1, 7, 1, -1, 1, 1, 1, -5, 1, 5, 1, -3, 1, 3, 1,
    -7, -5, 7, -5, -1, -5, 1, -5, -5, -5, 5, -5, -3, -5, 3, -5, -7, 5, 7, 5, -1, 5, 1, 5, -5, 5, 5, 5, -3, 5, 3, 5,
    -7, -3, 7, -3, -1, -3, 1, -3, -5, -3, 5, -3, -3, -3, 3, -3, -7, 3, 7, 3, -1, 3, 1, 3, -5, 3, 5, 3, -3, 3, 3, 3
]
CLOUD80211_256QAM = [  # (I, Q) pairs, 256 points
    -15, -15, 15, -15, -1, -15, 1, -15, -9, -15, 9, -15, -7, -15, 7, -15, -13, -15, 13, -15, -3, -15, 3, -15, -11,
    -15, 11, -15, -5, -15, 5, -15, -15, 15, 15, 15, -1, 15, 1, 15, -9, 15, 9, 15, -7, 15, 7, 15, -13, 15, 13, 15,
    -3, 15, 3, 15, -11, 15, 11, 15, -5, 15, 5, 15, -15, -1, 15, -1, -1, -1, 1, -1, -9, -1, 9, -1, -7, -1, 7, -1,
    -13, -1, 13, -1, -3, -1, 3, -1, -11, -1, 11, -1, -5, -1, 5, -1, -15, 1, 15, 1, -1, 1, 1, 1, -9, 1, 9, 1, -7, 1,
    7, 1, -13, 1, 13, 1, -3, 1, 3, 1, -11, 1, 11, 1, -5, 1, 5, 1, -15, -9, 15, -9, -1, -9, 1, -9, -9, -9, 9, -9, -7,
    -9, 7, -9, -13, -9, 13, -9, -3, -9, 3, -9, -11, -9, 11, -9, -5, -9, 5, -9, -15, 9, 15, 9, -1, 9, 1, 9, -9, 9, 9,
    9, -7, 9, 7, 9, -13, 9, 13, 9, -3, 9, 3, 9, -11, 9, 11, 9, -5, 9, 5, 9, -15, -7, 15, -7, -1, -7, 1, -7, -9, -7,
    9, -7, -7, -7, 7, -7, -13, -7, 13, -7, -3, -7, 3, -7, -11, -7, 11, -7, -5, -7, 5, -7, -15, 7, 15, 7, -1, 7, 1,
    7, -9, 7, 9, 7, -7, 7, 7, 7, -13, 7, 13, 7, -3, 7, 3, 7, -11, 7, 11, 7, -5, 7, 5, 7, -15, -13, 15, -13, -1, -13,
    1, -13, -9, -13, 9, -13, -7, -13, 7, -13, -13, -13, 13, -13, -3, -13, 3, -13, -11, -13, 11, -13, -5, -13, 5,
    -13, -15, 13, 15, 13, -1, 13, 1, 13, -9, 13, 9, 13, -7, 13, 7, 13, -13, 13, 13, 13, -3, 13, 3, 13, -11, 13, 11,
    13, -5, 13, 5, 13, -15, -3, 15, -3, -1, -3, 1, -3, -9, -3, 9, -3, -7, -3, 7, -3, -13, -3, 13, -3, -3, -3, 3, -3,
    -11, -3, 11, -3, -5, -3, 5, -3, -15, 3, 15, 3, -1, 3, 1, 3, -9, 3, 9, 3, -7, 3, 7, 3, -13, 3, 13, 3, -3, 3, 3,
    3, -11, 3, 11, 3, -5, 3, 5, 3, -15, -11, 15, -11, -1, -11, 1, -11, -9, -11, 9, -11, -7, -11, 7, -11, -13, -11,
    13, -11, -3, -11, 3, -11, -11, -11, 11, -11, -5, -11, 5, -11, -15, 11, 15, 11, -1, 11, 1, 11, -9, 11, 9, 11, -7,
    11, 7, 11, -13, 11, 13, 11, -3, 11, 3, 11, -11, 11, 11, 11, -5, 11, 5, 11, -15, -5, 15, -5, -1, -5, 1, -5, -9,
    -5, 9, -5, -7, -5, 7, -5, -13, -5, 13, -5, -3, -5, 3, -5, -11, -5, 11, -5, -5, -5, 5, -5, -15, 5, 15, 5, -1, 5,
    1, 5, -9, 5, 9, 5, -7, 5, 7, 5, -13, 5, 13, 5, -3, 5, 3, 5, -11, 5, 11, 5, -5, 5, 5, 5
]
SRSRAN4G_BPSK = [  # (I, Q) pairs, 2 points
    1, 1, -1, -1
]
SRSRAN4G_QPSK = [  # (I, Q) pairs, 4 points
    1, 1, 1, -1, -1, 1, -1, -1
]
SRSRAN4G_16QAM = [  # (I, Q) pairs, 16 points
    1, 1, 1, 3, 3, 1, 3, 3, 1, -1, 1, -3, 3, -1, 3, -3, -1, 1, -1, 3, -3, 1, -3, 3, -1, -1, -1, -3, -3, -1, -3, -3
]
SRSRAN4G_64QAM = [  # (I, Q) pairs, 64 points
    3, 3, 3, 1, 1, 3, 1, 1, 3, 5, 3, 7, 1, 5, 1, 7, 5, 3, 5, 1, 7, 3, 7, 1, 5, 5, 5, 7, 7, 5, 7, 7, 3, -3, 3, -1, 1,
    -3, 1, -1, 3, -5, 3, -7, 1, -5, 1, -7, 5, -3, 5, -1, 7, -3, 7, -1, 5, -5, 5, -7, 7, -5, 7, -7, -3, 3, -3, 1, -1,
    3, -1, 1, -3, 5, -3, 7, -1, 5, -1, 7, -5, 3, -5, 1, -7, 3, -7, 1, -5, 5, -5, 7, -7, 5, -7, 7, -3, -3, -3, -1,
    -1, -3, -1, -1, -3, -5, -3, -7, -1, -5, -1, -7, -5, -3, -5, -1, -7, -3, -7, -1, -5, -5, -5, -7, -7, -5, -7, -7
]
SRSRAN4G_256QAM = [  # (I, Q) pairs, 256 points
    5, 5, 5, 7, 7, 5, 7, 7, 5, 3, 5, 1, 7, 3, 7, 1, 3, 5, 3, 7, 1, 5, 1, 7, 3, 3, 3, 1, 1, 3, 1, 1, 5, 11, 5, 9, 7,
    11, 7, 9, 5, 13, 5, 15, 7, 13, 7, 15, 3, 11, 3, 9, 1, 11, 1, 9, 3, 13, 3, 15, 1, 13, 1, 15, 11, 5, 11, 7, 9, 5,
    9, 7, 11, 3, 11, 1, 9, 3, 9, 1, 13, 5, 13, 7, 15, 5, 15, 7, 13, 3, 13, 1, 15, 3, 15, 1, 11, 11, 11, 9, 9, 11, 9,
    9, 11, 13, 11, 15, 9, 13, 9, 15, 13, 11, 13, 9, 15, 11, 15, 9, 13, 13, 13, 15, 15, 13, 15, 15, 5, -5, 5, -7, 7,
    -5, 7, -7, 5, -3, 5, -1, 7, -3, 7, -1, 3, -5, 3, -7, 1, -5, 1, -7, 3, -3, 3, -1, 1, -3, 1, -1, 5, -11, 5, -9, 7,
    -11, 7, -9, 5, -13, 5, -15, 7, -13, 7, -15, 3, -11, 3, -9, 1, -11, 1, -9, 3, -13, 3, -15, 1, -13, 1, -15, 11,
    -5, 11, -7, 9, -5, 9, -7, 11, -3, 11, -1, 9, -3, 9, -1, 13, -5, 13, -7, 15, -5, 15, -7, 13, -3, 13, -1, 15, -3,
    15, -1, 11, -11, 11, -9, 9, -11, 9, -9, 11, -13, 11, -15, 9, -13, 9, -15, 13, -11, 13, -9, 15, -11, 15, -9, 13,
    -13, 13, -15, 15, -13, 15, -15, -5, 5, -5, 7, -7, 5, -7, 7, -5, 3, -5, 1, -7, 3, -7, 1, -3, 5, -3, 7, -1, 5, -1,
    7, -3, 3, -3, 1, -1, 3, -1, 1, -5, 11, -5, 9, -7, 11, -7, 9, -5, 13, -5, 15, -7, 13, -7, 15, -3, 11, -3, 9, -1,
    11, -1, 9, -3, 13, -3, 15, -1, 13, -1, 15, -11, 5, -11, 7, -9, 5, -9, 7, -11, 3, -11, 1, -9, 3, -9, 1, -13, 5,
    -13, 7, -15, 5, -15, 7, -13, 3, -13, 1, -15, 3, -15, 1, -11, 11, -11, 9, -9, 11, -9, 9, -11, 13, -11, 15, -9,
    13, -9, 15, -13, 11, -13, 9, -15, 11, -15, 9, -13, 13, -13, 15, -15, 13, -15, 15, -5, -5, -5, -7, -7, -5, -7,
    -7, -5, -3, -5, -1, -7, -3, -7, -1, -3, -5, -3, -7, -1, -5, -1, -7, -3, -3, -3, -1, -1, -3, -1, -1, -5, -11, -5,
    -9, -7, -11, -7, -9, -5, -13, -5, -15, -7, -13, -7, -15, -3, -11, -3, -9, -1, -11, -1, -9, -3, -13, -3, -15, -1,
    -13, -1, -15, -11, -5, -11, -7, -9, -5, -9, -7, -11, -3, -11, -1, -9, -3, -9, -1, -13, -5, -13, -7, -15, -5,
    -15, -7, -13, -3, -13, -1, -15, -3, -15, -1, -11, -11, -11, -9, -9, -11, -9, -9, -11, -13, -11, -15, -9, -13,
    -9, -15, -13, -11, -13, -9, -15, -11, -15, -9, -13, -13, -13, -15, -15, -13, -15, -15
]

SRSPROJ_PI2BPSK_EVEN = [1, 1, -1, -1]        # bit 0, bit 1 (units of 1/sqrt(2))
SRSPROJ_PI2BPSK_ODD = [-1, 1, 1, -1]

DSSS_M_DQ = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}       # phase change q * 90 degrees -> (d0, d1)
BT_EDR_T33 = [((0, 0), 1), ((0, 1), 3), ((1, 1), -3), ((1, 0), -1)]              # bits -> phi in units of pi/4
BT_EDR_T34 = [((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 1), 2), ((0, 1, 0), 3), ((1, 1, 0), 4), ((1, 1, 1), -3),
              ((1, 0, 1), -2), ((1, 0, 0), -1)]

NORM = {1: 1.0, 2: math.sqrt(2), 4: math.sqrt(10), 6: math.sqrt(42), 8: math.sqrt(170)}
ALL = [(s, o) for o in qam.ORDERS for s in qam.SCHEMES]


def _pairs(flat):
    a = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
    return a[:, 0] + 1j * a[:, 1]


def _bits_of_index(M, m, lsb_first):
    i = np.arange(M)
    sh = np.arange(m) if lsb_first else np.arange(m - 1, -1, -1)
    return ((i[:, None] >> sh[None, :]) & 1).astype(np.uint8)


def _check_table(scheme, order, table, lsb_first, scale):
    m = qam.bits_per_symbol(scheme)
    ref = _pairs(table) / scale
    bits = _bits_of_index(len(ref), m, lsb_first)
    got = qam.map_bits(bits.reshape(-1), scheme, order)
    np.testing.assert_allclose(got, ref, atol=1e-6)


def _awgn(shape, nv, rng):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64) * np.float32(
        math.sqrt(nv / 2))


def _qf(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


# ============================================================================================ reference tables
@pytest.mark.parametrize("scheme,table", [("bpsk", GR80211_BPSK), ("qpsk", GR80211_QPSK), ("16qam", GR80211_16QAM),
                                          ("64qam", GR80211_64QAM), ("16qam", CLOUD80211_16QAM),
                                          ("64qam", CLOUD80211_64QAM), ("256qam", CLOUD80211_256QAM)])
def test_80211_tables_match_references(scheme, table):
    _check_table(scheme, "ieee80211", table, lsb_first=True, scale=NORM[qam.bits_per_symbol(scheme)])


@pytest.mark.parametrize("scheme,table", [("bpsk", SRSRAN4G_BPSK), ("qpsk", SRSRAN4G_QPSK), ("16qam", SRSRAN4G_16QAM),
                                          ("64qam", SRSRAN4G_64QAM), ("256qam", SRSRAN4G_256QAM)])
def test_3gpp_tables_match_srsran(scheme, table):
    scale = math.sqrt(2) if scheme == "bpsk" else NORM[qam.bits_per_symbol(scheme)]
    _check_table(scheme, "3gpp", table, lsb_first=False, scale=scale)


def test_3gpp_16qam_formula_from_brief():
    bits = _bits_of_index(16, 4, lsb_first=False)
    t = 1 - 2 * bits.astype(float)
    ref = (t[:, 0] * (2 - t[:, 2]) + 1j * t[:, 1] * (2 - t[:, 3])) / math.sqrt(10)
    np.testing.assert_allclose(qam.map_bits(bits.reshape(-1), "16qam", "3gpp"), ref, atol=1e-6)


def test_constellation_labels_and_points():
    pts, lab = qam.constellation("64qam", "3gpp")
    assert pts.shape == (64,) and lab.shape == (64, 6) and pts.dtype == np.complex64
    np.testing.assert_array_equal(qam.map_bits(lab.reshape(-1), "64qam", "3gpp"), pts)
    np.testing.assert_array_equal(lab, _bits_of_index(64, 6, lsb_first=False))


# ============================================================================================ properties
@pytest.mark.parametrize("scheme,order", ALL)
def test_unit_energy_and_dtype(scheme, order):
    pts, _ = qam.constellation(scheme, order)
    assert pts.dtype == np.complex64
    assert abs(np.mean(np.abs(pts.astype(np.complex128)) ** 2) - 1) < 1e-6


@pytest.mark.parametrize("scheme,order", ALL)
def test_roundtrip_hard_and_llr_sign(scheme, order):
    rng = np.random.default_rng(3)
    m = qam.bits_per_symbol(scheme)
    bits = rng.integers(0, 2, (2, 3, 40 * m)).astype(np.uint8)
    s = qam.map_bits(bits, scheme, order)
    assert s.shape == (2, 3, 40) and s.dtype == np.complex64
    np.testing.assert_array_equal(qam.demap_hard(s, scheme, order), bits)
    llr = qam.demap_soft(s, scheme, order, noise_var=0.1)
    assert llr.shape == bits.shape and llr.dtype == np.float32
    np.testing.assert_array_equal((llr < 0).astype(np.uint8), bits)


@pytest.mark.parametrize("order", qam.ORDERS)
@pytest.mark.parametrize("scheme", ["qpsk", "16qam", "64qam", "256qam"])
def test_gray_nearest_neighbours_differ_in_one_bit(scheme, order):
    pts, lab = qam.constellation(scheme, order)
    p = pts.astype(np.complex128)
    d = np.abs(p[:, None] - p[None, :])
    dmin = 2 / NORM[qam.bits_per_symbol(scheme)]
    nb = np.isclose(d, dmin, atol=1e-6)
    ham = (lab[:, None, :] != lab[None, :, :]).sum(-1)
    assert nb.sum() > 0
    assert np.all(ham[nb] == 1)


@pytest.mark.parametrize("scheme,order", ALL)
def test_llr_sign_matches_hard_on_noisy_symbols(scheme, order):
    rng = np.random.default_rng(5)
    m = qam.bits_per_symbol(scheme)
    bits = rng.integers(0, 2, (4, 64 * m)).astype(np.uint8)
    y = qam.map_bits(bits, scheme, order) + _awgn((4, 64), 0.05, rng)
    llr = qam.demap_soft(y, scheme, order, noise_var=0.05)
    hard = qam.demap_hard(y, scheme, order)
    np.testing.assert_array_equal((llr < 0).astype(np.uint8), hard)


def test_llr_scales_with_inverse_noise_var_and_shapes():
    rng = np.random.default_rng(6)
    y = (rng.standard_normal((3, 50)) + 1j * rng.standard_normal((3, 50))).astype(np.complex64)
    a = qam.demap_soft(y, "64qam", noise_var=1.0)
    np.testing.assert_allclose(qam.demap_soft(y, "64qam", noise_var=0.25), 4 * a, rtol=1e-5, atol=1e-5)
    nv_row = np.array([1.0, 0.5, 2.0])
    b = qam.demap_soft(y, "64qam", noise_var=nv_row)
    np.testing.assert_allclose(b, a / nv_row[:, None], rtol=1e-5, atol=1e-6)
    nv_sym = rng.uniform(0.2, 2.0, (3, 50))
    c = qam.demap_soft(y, "64qam", noise_var=nv_sym)
    np.testing.assert_allclose(c, a / np.repeat(nv_sym, 6, axis=1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(qam.demap_soft(y, "64qam", llr_clip=2.0), np.clip(a, -2, 2))
    with pytest.raises(ValueError):
        qam.demap_soft(y, "64qam", noise_var=np.ones(7))


@pytest.mark.parametrize("scheme,order", ALL)
def test_maxlog_equals_brute_force(scheme, order):
    rng = np.random.default_rng(7)
    m = qam.bits_per_symbol(scheme)
    pts, lab = qam.constellation(scheme, order)
    y = (1.4 * (rng.standard_normal(300) + 1j * rng.standard_normal(300))).astype(np.complex64)
    nv = rng.uniform(0.05, 1.0, 300)
    d2 = np.abs(y.astype(np.complex128)[:, None] - pts.astype(np.complex128)[None, :]) ** 2   # (n, M)
    ref = np.empty((300, m))
    for j in range(m):
        ref[:, j] = (d2[:, lab[:, j] == 1].min(1) - d2[:, lab[:, j] == 0].min(1)) / nv
    got = qam.demap_soft(y, scheme, order, noise_var=nv).reshape(300, m)
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-3)


def test_3gpp_bpsk_llr_is_srsran_formula():
    rng = np.random.default_rng(8)
    y = (rng.standard_normal(100) + 1j * rng.standard_normal(100)).astype(np.complex64)
    np.testing.assert_allclose(qam.demap_soft(y, "bpsk", "3gpp", noise_var=0.7),
                               2 * math.sqrt(2) * (y.real + y.imag) / 0.7, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("scheme,esn0_db", [("bpsk", 6.0), ("qpsk", 9.0), ("16qam", 16.0), ("64qam", 22.0),
                                            ("256qam", 28.0)])
def test_awgn_ber_sanity(scheme, esn0_db):
    rng = np.random.default_rng(11)
    m = qam.bits_per_symbol(scheme)
    n_bits = 240_000
    bits = rng.integers(0, 2, n_bits).astype(np.uint8)
    nv = 10 ** (-esn0_db / 10)
    y = qam.map_bits(bits, scheme) + _awgn(n_bits // m, nv, rng)
    ber = float(np.mean(qam.demap_hard(y, scheme) != bits))
    ebn0 = 10 ** (esn0_db / 10) / m
    if m <= 2:
        ref = _qf(math.sqrt(2 * ebn0))
    else:
        M = 1 << m
        ref = (4 / m) * (1 - 1 / math.sqrt(M)) * _qf(math.sqrt(3 * m * ebn0 / (M - 1)))
    assert 0.7 * ref < ber < 1.3 * ref, (ber, ref)
    llr = qam.demap_soft(y, scheme, noise_var=nv)
    assert float(np.mean((llr < 0) != (qam.demap_hard(y, scheme) == 1))) == 0.0


# ============================================================================================ pi/2-BPSK
def test_pi2_bpsk_matches_srsran_project_tables():
    even = _pairs(SRSPROJ_PI2BPSK_EVEN) / math.sqrt(2)
    odd = _pairs(SRSPROJ_PI2BPSK_ODD) / math.sqrt(2)
    bits = np.array([0, 1, 0, 1, 1, 0, 1, 1], dtype=np.uint8)
    ref = np.array([(odd if i % 2 else even)[b] for i, b in enumerate(bits)])
    np.testing.assert_allclose(qam.map_pi2_bpsk(bits), ref, atol=1e-6)
    ref1 = np.array([(even if i % 2 else odd)[b] for i, b in enumerate(bits)])     # origin i0 = 1
    np.testing.assert_allclose(qam.map_pi2_bpsk(bits, i0=1), ref1, atol=1e-6)


def test_pi2_bpsk_roundtrip_llr_and_per_row_origin():
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, (3, 101)).astype(np.uint8)
    i0 = np.array([0, 1, 4])
    s = qam.map_pi2_bpsk(bits, i0=i0)
    for r in range(3):
        np.testing.assert_allclose(s[r], qam.map_pi2_bpsk(bits[r], i0=int(i0[r])), atol=0)
    y = s + _awgn(s.shape, 0.1, rng)
    llr = qam.demap_pi2_bpsk(y, noise_var=0.1, i0=i0)
    # srsRAN_Project: even symbols BPSK of y, odd symbols BPSK of (Im y, -Re y): 2 sqrt(2) (re + im) / N0
    odd = ((np.arange(101)[None, :] + i0[:, None]) % 2) == 1
    re_, im_ = np.where(odd, y.imag, y.real), np.where(odd, -y.real, y.imag)
    np.testing.assert_allclose(llr, 2 * math.sqrt(2) * (re_ + im_) / 0.1, rtol=1e-5, atol=1e-4)
    assert np.mean((llr < 0) != (bits == 1)) < 0.01


# ============================================================================================ QBPSK
def test_qbpsk_table_metric_and_demapper():
    np.testing.assert_allclose(qam.map_qbpsk(np.array([0, 1], dtype=np.uint8)), _pairs(CLOUD80211_QBPSK))
    rng = np.random.default_rng(13)
    bits = rng.integers(0, 2, (2, 5, 52)).astype(np.uint8)
    yb = qam.map_bits(bits, "bpsk") + _awgn(bits.shape, 0.1, rng)
    yq = qam.map_qbpsk(bits) + _awgn(bits.shape, 0.1, rng)
    qb, qq = qam.qbpsk_metric(yb), qam.qbpsk_metric(yq)
    assert qb.shape == (2, 5) and qb.dtype == np.float32
    assert np.all(qb < -0.7) and np.all(qq > 0.7) and np.all(np.abs(qq) <= 1)
    # subcarrier selection: indices or a mask; pilots (here forced to real) left out
    y = yq.copy()
    y[..., ::13] = 5.0
    sel = np.setdiff1d(np.arange(52), np.arange(0, 52, 13))
    mask = np.zeros(52, bool)
    mask[sel] = True
    np.testing.assert_allclose(qam.qbpsk_metric(y, sc=sel), qam.qbpsk_metric(yq[..., sel]), rtol=1e-6)
    np.testing.assert_allclose(qam.qbpsk_metric(y, sc=mask), qam.qbpsk_metric(yq[..., sel]), rtol=1e-6)
    llr = qam.demap_qbpsk(yq, noise_var=0.1)
    np.testing.assert_allclose(llr, -4 * yq.imag / 0.1, rtol=1e-5)
    assert np.mean((llr < 0) != (bits == 1)) < 0.01


# ============================================================================================ DPSK
def test_dpsk_tables_match_sources():
    t = qam.dpsk_table("80211b_dqpsk")
    for q, dd in DSSS_M_DQ.items():                       # MATLAB receiver: phase change q*90 deg -> (d0, d1)
        idx = 2 * dd[0] + dd[1]
        assert abs(np.angle(np.exp(1j * (t[idx] - q * math.pi / 2)))) < 1e-12
    t = qam.dpsk_table("80211b_dbpsk")
    assert t[0] == 0 and abs(t[1] - math.pi) < 1e-12
    for name, ref, k in [("bt_edr_pi4dqpsk", BT_EDR_T33, 2), ("bt_edr_8dpsk", BT_EDR_T34, 3)]:
        t = qam.dpsk_table(name)
        for b, ph in ref:
            idx = int("".join(map(str, b)), 2)
            assert abs(np.angle(np.exp(1j * (t[idx] - ph * math.pi / 4)))) < 1e-12


@pytest.mark.parametrize("name", sorted(qam.DPSK_TABLES))
def test_dpsk_tables_are_gray(name):
    t = qam.dpsk_table(name)
    k = int(math.log2(t.size))
    if k == 1:
        return
    order = np.argsort(np.mod(t, 2 * math.pi))
    for a, b in zip(order, np.roll(order, -1)):
        assert bin(int(a) ^ int(b)).count("1") == 1


@pytest.mark.parametrize("name", sorted(qam.DPSK_TABLES))
def test_dpsk_roundtrip_with_carrier_phase(name):
    rng = np.random.default_rng(14)
    k = int(math.log2(len(qam.DPSK_TABLES[name])))
    bits = rng.integers(0, 2, (3, 60 * k)).astype(np.uint8)
    s = qam.dpsk_encode(bits, name, phase0=0.3)
    assert s.shape == (3, 61)
    rot = np.exp(1j * rng.uniform(0, 2 * math.pi, (3, 1))).astype(np.complex64)
    z = qam.diff_detect(s * rot * np.float32(2.5))
    np.testing.assert_array_equal(qam.dpsk_hard(z, name), bits)
    llr = qam.dpsk_soft(z, name, noise_var=0.2)
    np.testing.assert_array_equal((llr < 0).astype(np.uint8), bits)


@pytest.mark.parametrize("name", ["80211b_dqpsk", "bt_edr_8dpsk"])
def test_dpsk_soft_equals_brute_force(name):
    rng = np.random.default_rng(15)
    t = qam.dpsk_table(name)
    k = int(math.log2(t.size))
    z = (rng.standard_normal(200) + 1j * rng.standard_normal(200)).astype(np.complex64)
    met = np.real(z.astype(np.complex128)[:, None] * np.exp(-1j * t)[None, :])          # (n, M)
    lab = _bits_of_index(t.size, k, lsb_first=False)
    ref = np.stack([met[:, lab[:, j] == 0].max(1) - met[:, lab[:, j] == 1].max(1) for j in range(k)], 1) / 0.5
    np.testing.assert_allclose(qam.dpsk_soft(z, name, noise_var=0.5).reshape(200, k), ref, rtol=1e-5, atol=1e-5)
    hard = lab[np.argmax(met, axis=1)].reshape(-1)
    np.testing.assert_array_equal(qam.dpsk_hard(z, name), hard)


def test_dbpsk_ber_sanity_and_custom_table():
    rng = np.random.default_rng(16)
    n = 200_000
    bits = rng.integers(0, 2, n).astype(np.uint8)
    ebn0 = 10 ** (7 / 10)
    y = qam.dpsk_encode(bits, "80211b_dbpsk") + _awgn(n + 1, 1 / ebn0, rng)
    ber = float(np.mean(qam.dpsk_hard(qam.diff_detect(y), "80211b_dbpsk") != bits))
    ref = 0.5 * math.exp(-ebn0)
    assert 0.8 * ref < ber < 1.25 * ref, (ber, ref)
    custom = [0.0, math.pi / 2, math.pi, -math.pi / 2]          # natural-order DQPSK given as an explicit table
    b2 = rng.integers(0, 2, 40).astype(np.uint8)
    np.testing.assert_array_equal(qam.dpsk_hard(qam.diff_detect(qam.dpsk_encode(b2, custom)), custom), b2)
    with pytest.raises(ValueError):
        qam.dpsk_table([0.0, 1.0, 2.0])


# ============================================================================================ GPU
@pytest.mark.gpu
@pytest.mark.parametrize("scheme,order", ALL)
def test_gpu_qam_matches_numpy(cp, scheme, order):
    rng = np.random.default_rng(21)
    m = qam.bits_per_symbol(scheme)
    bits = rng.integers(0, 2, (4, 128 * m)).astype(np.uint8)
    y = qam.map_bits(bits, scheme, order) + _awgn((4, 128), 0.05, rng)
    nv = rng.uniform(0.02, 0.1, 4)
    s_g = qam.map_bits(cp.asarray(bits), scheme, order)
    assert isinstance(s_g, cp.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(s_g), qam.map_bits(bits, scheme, order))
    np.testing.assert_array_equal(cp.asnumpy(qam.demap_hard(cp.asarray(y), scheme, order)),
                                  qam.demap_hard(y, scheme, order))
    np.testing.assert_allclose(cp.asnumpy(qam.demap_soft(cp.asarray(y), scheme, order, noise_var=cp.asarray(nv))),
                               qam.demap_soft(y, scheme, order, noise_var=nv), rtol=1e-5, atol=1e-4)


@pytest.mark.gpu
def test_gpu_pi2_qbpsk_dpsk_match_numpy(cp):
    rng = np.random.default_rng(22)
    bits = rng.integers(0, 2, (3, 96)).astype(np.uint8)
    i0 = np.array([0, 1, 3])
    np.testing.assert_array_equal(cp.asnumpy(qam.map_pi2_bpsk(cp.asarray(bits), i0=cp.asarray(i0))),
                                  qam.map_pi2_bpsk(bits, i0=i0))
    y = qam.map_pi2_bpsk(bits, i0=1) + _awgn(bits.shape, 0.1, rng)
    np.testing.assert_allclose(cp.asnumpy(qam.demap_pi2_bpsk(cp.asarray(y), 0.1, i0=1)),
                               qam.demap_pi2_bpsk(y, 0.1, i0=1), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(qam.qbpsk_metric(cp.asarray(y), sc=cp.arange(0, 96, 2))),
                               qam.qbpsk_metric(y, sc=np.arange(0, 96, 2)), rtol=1e-5)
    np.testing.assert_allclose(cp.asnumpy(qam.demap_qbpsk(cp.asarray(y), 0.1)), qam.demap_qbpsk(y, 0.1), rtol=1e-6)
    for name in qam.DPSK_TABLES:
        s = qam.dpsk_encode(bits, name)
        s_g = qam.dpsk_encode(cp.asarray(bits), name)
        np.testing.assert_allclose(cp.asnumpy(s_g), s, atol=1e-5)
        yn = s + _awgn(s.shape, 0.1, rng)
        z = qam.diff_detect(yn)
        zg = qam.diff_detect(cp.asarray(yn))
        np.testing.assert_allclose(cp.asnumpy(zg), z, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(cp.asnumpy(qam.dpsk_hard(zg, name)), qam.dpsk_hard(z, name))
        np.testing.assert_allclose(cp.asnumpy(qam.dpsk_soft(zg, name, 0.2)), qam.dpsk_soft(z, name, 0.2),
                                   rtol=1e-5, atol=1e-4)
