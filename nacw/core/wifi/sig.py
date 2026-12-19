"""HT-SIG, VHT-SIG-A, HE-SIG-A and U-SIG (EHT) field layouts: pack / parse of the decoded bits, and the SIG CRC-8.

Batched over (..., 48) or (..., 52) 0/1 arrays on NumPy or CuPy (pure bit logic). The bits are the Viterbi
output of the SIG symbols in transmission order: the first symbol's 24 (HT, VHT) or 26 (HE, U-SIG) bits, then
the second symbol's, so bit B<x> of the second half is array index 24 + x (HT, VHT) or 26 + x (HE, U-SIG).

Bit order: multi-bit fields are LSB first (lowest bit number = LSB = first transmitted); the CRC-8 is sent c7
first (MSB first) and is returned MSB first. Parsed fields come back as int32 (or bool for checks).

HT-SIG (48 bits; catalog wifi_ht_80211n, cloud80211phy.cc htSigBitsGen / signalParserHt):
  MCS B0-B6, CBW 20/40 B7, HT Length B8-B23, Smoothing B24, Not Sounding B25, Reserved B26 (= 1), Aggregation
  B27, STBC B28-B29, FEC coding B30 (1 = LDPC), Short GI B31, Number of extension spatial streams B32-B33,
  CRC B34-B41, Tail B42-B47.
VHT-SIG-A (A1 + A2, 48 bits; catalog wifi_vht_80211ac, cloud vhtSigABitsGen / signalParserVhtA):
  A1: BW B0-B1, reserved B2 (= 1), STBC B3, Group ID B4-B9, SU: NSTS B10-B12 + Partial AID B13-B21 / MU: NSTS
  of users 0-3 in B10-B12, B13-B15, B16-B18, B19-B21, TXOP_PS_NOT_ALLOWED B22, reserved B23 (= 1).
  A2: Short GI B0, SGI NSYM disambiguation B1, SU/MU[0] coding B2, LDPC extra symbol B3, SU MCS B4-B7 (MU: coding
  of users 1-3 in B4, B5, B6), Beamformed B8, reserved B9 (= 1), CRC B10-B17, tail B18-B23.
  SU when Group ID is 0 or 63 (cloud signalParserVhtA).
SIG CRC-8: x^8 + x^2 + x + 1, register preset to ones, output ones-complemented, over bits 0-33, sent c7 first
  (catalog; cloud genCrc8Bits / checkBitCrc8 transcribed in the tests).
HE-SIG-A SU / ER SU (52 bits; catalog wifi_he_80211ax, positions from Linux ath11k hal_rx.h):
  A1: Format B0 (1 = HE SU, 0 = HE TB), Beam Change B1, UL/DL B2, MCS B3-B6, DCM B7, BSS Color B8-B13, reserved
  B14, Spatial Reuse B15-B18, Bandwidth B19-B20, GI + LTF size B21-B22, NSTS and midamble periodicity B23-B25.
  A2: TXOP B0-B6, Coding B7, LDPC extra symbol B8, STBC B9, Beamformed B10, pre-FEC padding factor B11-B12, PE
  disambiguity B13, reserved B14, Doppler B15, CRC-4 B16-B19, tail B20-B25.
HE-SIG-A MU (catalog): A1: UL/DL B0, SIG-B MCS B1-B3, SIG-B DCM B4, BSS Color B5-B10, Spatial Reuse B11-B14,
  Bandwidth B15-B17, number of HE-SIG-B symbols B18-B21, SIG-B compression B22, GI + LTF B23-B24, Doppler B25;
  A2: TXOP B0-B6, number of HE-LTF symbols B8-B10 (A2 B7 and B11-B15 are not verified and are not parsed).
U-SIG (52 bits; catalog wifi_eht_80211be from radiotap U-SIG): U-SIG-1: PHY version B0-B2 (0 = EHT, 1 = UHR),
  BW B3-B5 (0 = 20, 1 = 40, 2 = 80, 3 = 160, 4 = 320-1, 5 = 320-2), UL/DL B6, BSS Color B7-B12, TXOP B13-B19,
  Disregard B20-B24, Validate B25 (= 1). U-SIG-2 (EHT MU): PPDU type and compression mode B0-B1, Validate B2
  (= 1), Punctured channel information B3-B7, Validate B8 (= 1), EHT-SIG MCS B9-B10, number of EHT-SIG symbols
  B11-B15, CRC-4 B16-B19, tail B20-B25. EHT TB: Spatial Reuse 1 / 2 in U-SIG-2 B3-B6 / B7-B10. UL/DL 0 with type
  0, 1, 2 -> EHT MU; UL/DL 1 with type 0 -> EHT TB, type 1 -> EHT MU.

NOT checked: the HE-SIG-A and U-SIG CRC-4. The catalog marks its definition (4 MSBs of the HT CRC-8) as
unverified, and the 802.11ax draft discussion shows an ambiguity in which 4 bits / which order. No second source
was found, so the parsers return the 4 received CRC bits raw (`crc4_bits`, transmission order) and
`crc_checked = False`; check them once a reference implementation is available.
"""
from __future__ import annotations

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec import gf2

from . import _fields

CRC8_POLY = 0x07            # x^8 + x^2 + x + 1 (leading term implicit)
CRC8_INIT = 0xFF
CRC8_XOROUT = 0xFF

HTSIG_FIELDS = (("mcs", 0, 7), ("cbw40", 7, 1), ("length", 8, 16), ("smoothing", 24, 1), ("not_sounding", 25, 1),
                ("reserved", 26, 1), ("aggregation", 27, 1), ("stbc", 28, 2), ("ldpc", 30, 1), ("short_gi", 31, 1),
                ("ness", 32, 2))
VHTSIGA_COMMON = (("bw", 0, 2), ("reserved_a1b2", 2, 1), ("stbc", 3, 1), ("group_id", 4, 6),
                  ("txop_ps_not_allowed", 22, 1), ("reserved_a1b23", 23, 1), ("short_gi", 24, 1),
                  ("sgi_nsym_disambiguation", 25, 1), ("coding", 26, 1), ("ldpc_extra", 27, 1), ("beamformed", 32, 1),
                  ("reserved_a2b9", 33, 1))
VHTSIGA_SU = (("su_nsts", 10, 3), ("partial_aid", 13, 9), ("su_mcs", 28, 4))
VHTSIGA_MU = (("mu_nsts0", 10, 3), ("mu_nsts1", 13, 3), ("mu_nsts2", 16, 3), ("mu_nsts3", 19, 3),
              ("mu_coding1", 28, 1), ("mu_coding2", 29, 1), ("mu_coding3", 30, 1))
_A2 = 26
HESIGA_SU_FIELDS = (("format", 0, 1), ("beam_change", 1, 1), ("ul_dl", 2, 1), ("mcs", 3, 4), ("dcm", 7, 1),
                    ("bss_color", 8, 6), ("reserved_a1b14", 14, 1), ("spatial_reuse", 15, 4), ("bw", 19, 2),
                    ("gi_ltf", 21, 2), ("nsts", 23, 3),
                    ("txop", _A2 + 0, 7), ("coding", _A2 + 7, 1), ("ldpc_extra", _A2 + 8, 1), ("stbc", _A2 + 9, 1),
                    ("beamformed", _A2 + 10, 1), ("pre_fec_padding", _A2 + 11, 2), ("pe_disambiguity", _A2 + 13, 1),
                    ("reserved_a2b14", _A2 + 14, 1), ("doppler", _A2 + 15, 1))
HESIGA_MU_FIELDS = (("ul_dl", 0, 1), ("sigb_mcs", 1, 3), ("sigb_dcm", 4, 1), ("bss_color", 5, 6),
                    ("spatial_reuse", 11, 4), ("bw", 15, 3), ("n_sigb_symbols", 18, 4), ("sigb_compression", 22, 1),
                    ("gi_ltf", 23, 2), ("doppler", 25, 1), ("txop", _A2 + 0, 7), ("n_ltf", _A2 + 8, 3))
USIG_FIELDS = (("phy_version", 0, 3), ("bw", 3, 3), ("ul_dl", 6, 1), ("bss_color", 7, 6), ("txop", 13, 7),
               ("disregard_u1", 20, 5), ("validate_u1b25", 25, 1),
               ("ppdu_type", _A2 + 0, 2), ("validate_u2b2", _A2 + 2, 1), ("punctured_channel_info", _A2 + 3, 5),
               ("validate_u2b8", _A2 + 8, 1), ("eht_sig_mcs", _A2 + 9, 2), ("n_eht_sig_symbols", _A2 + 11, 5),
               ("tb_spatial_reuse1", _A2 + 3, 4), ("tb_spatial_reuse2", _A2 + 7, 4))
CRC4_SLICE = slice(_A2 + 16, _A2 + 20)
EHT_PPDU_MU, EHT_PPDU_TB, EHT_PPDU_OTHER = 0, 1, -1


# ============================================================================================ CRC-8
def crc8_sig(bits):
    """SIG CRC-8 register of (..., n) message bits (n = 34 for HT-SIG / VHT-SIG-A, 20 for VHT-SIG-B):
    (..., 8) uint8, c7 first = transmission order. One GF(2) matrix product for the whole batch."""
    return gf2.crc_batch(bits, CRC8_POLY, 8, init=CRC8_INIT, xorout=CRC8_XOROUT)


def crc8_sig_ok(bits, n_msg: int = 34):
    """True where bits (..., n_msg + 8 [+ more]) carry a consistent CRC-8 in bits n_msg .. n_msg + 7."""
    return gf2.crc_ok(bits[..., : n_msg + 8], n_msg, CRC8_POLY, 8, init=CRC8_INIT, xorout=CRC8_XOROUT)


_CRC8_AND_TAIL = (("crc", 34, 8, "msb"), ("_tail", 42, 6, "count"))
_CRC4_TAIL = (("_tail", _A2 + 20, 6, "count"),)


def _parse(bits, spec):
    """All fields of `spec` in one matrix product (`_fields.extract`); `_tail` -> tail_ok."""
    out = _fields.extract(bits, spec)
    out["tail_ok"] = out.pop("_tail") == 0
    return out


# ============================================================================================ HT-SIG
def htsig_pack(mcs, length, *, cbw40=0, smoothing=1, not_sounding=1, aggregation=0, stbc=0, ldpc=0, short_gi=0,
               ness=0, xp=None):
    """HT-SIG bits (..., 48) uint8: fields as scalars or arrays, reserved B26 = 1, CRC-8 over B0-B33, tail zeros.
    Defaults follow cloud80211phy.cc htSigBitsGen (smoothing 1, not sounding 1)."""
    vals = dict(mcs=mcs, cbw40=cbw40, length=length, smoothing=smoothing, not_sounding=not_sounding, reserved=1,
                aggregation=aggregation, stbc=stbc, ldpc=ldpc, short_gi=short_gi, ness=ness)
    xp = _fields.ns(vals.values(), xp)
    _fields.check_range("MCS", mcs, 0, 127, xp)
    _fields.check_range("HT length", length, 0, 65535, xp)
    shape = _fields.batch_shape(vals.values(), xp)
    out = _fields.pack(HTSIG_FIELDS, 48, vals, xp, shape)
    out[..., 34:42] = crc8_sig(out[..., :34])
    return out


def ht_n_ss(mcs):
    """Spatial streams of an HT MCS (equal modulation): MCS 0-31 -> MCS // 8 + 1, MCS 32 -> 1, else 0
    (unequal-modulation MCS 33-76 are not decoded here). Linux IEEE80211_HT_MCS_CHAINS, cloud signalParserHt."""
    xp = _fields.ns((mcs,), None)
    m = xp.asarray(mcs).astype(xp.int32)
    return xp.where(m < 32, m // 8 + 1, xp.where(m == 32, 1, 0)).astype(xp.int32)


_HT_MOD = ((1, 1, 2), (2, 1, 2), (2, 3, 4), (4, 1, 2), (4, 3, 4), (6, 2, 3), (6, 3, 4), (6, 5, 6))   # MCS % 8


def ht_n_dbps(mcs, cbw40=0):
    """Data bits per OFDM symbol of HT MCS 0-31: N_SD (52 at 20 MHz, 108 at 40 MHz) x N_BPSCS x R x N_SS
    (cloud signalParserHt; 108 data tones: catalog from ns-3 ht-phy.cc). (...) int32, 0 for MCS >= 32."""
    xp = _fields.ns((mcs, cbw40), None)
    m = xp.asarray(mcs).astype(xp.int32)
    tab = np.array([nb * 52 * num // den for nb, num, den in _HT_MOD], dtype=np.int32)      # per stream, 20 MHz
    tab40 = np.array([nb * 108 * num // den for nb, num, den in _HT_MOD], dtype=np.int32)
    t = xp.where(xp.asarray(cbw40).astype(bool), xp.asarray(tab40)[m % 8], xp.asarray(tab)[m % 8])
    return xp.where((m >= 0) & (m < 32), t * (m // 8 + 1), 0).astype(xp.int32)


def htsig_parse(bits):
    """Parse (..., 48) HT-SIG bits: dict of (...) arrays with every HTSIG_FIELDS name (int32), `crc` (int32,
    c7 = MSB), `n_ss`, and checks crc_ok, reserved_ok (B26 == 1), tail_ok, ok (all three)."""
    if bits.shape[-1] != 48:
        raise ValueError("HT-SIG has 48 bits")
    out = _parse(bits, HTSIG_FIELDS + _CRC8_AND_TAIL)
    out["n_ss"] = ht_n_ss(out["mcs"])
    out["crc_ok"] = crc8_sig_ok(bits, 34)
    out["reserved_ok"] = out["reserved"] == 1
    out["ok"] = out["crc_ok"] & out["reserved_ok"] & out["tail_ok"]
    return out


# ============================================================================================ VHT-SIG-A
def vhtsiga_pack(bw=0, *, mcs=0, nsts=1, group_id=0, partial_aid=0, stbc=0, txop_ps_not_allowed=0, short_gi=0,
                 sgi_nsym_disambiguation=0, coding=0, ldpc_extra=0, beamformed=0, xp=None):
    """SU VHT-SIG-A bits (..., 48) uint8 (A1 then A2): NSTS field = nsts - 1, reserved bits B2, B23, A2 B9 = 1,
    CRC-8 over A1 B0-B23 + A2 B0-B9, tail zeros. Group ID 0 (to AP) or 63 for SU."""
    vals = dict(bw=bw, reserved_a1b2=1, stbc=stbc, group_id=group_id, txop_ps_not_allowed=txop_ps_not_allowed,
                reserved_a1b23=1, short_gi=short_gi, sgi_nsym_disambiguation=sgi_nsym_disambiguation, coding=coding,
                ldpc_extra=ldpc_extra, beamformed=beamformed, reserved_a2b9=1, partial_aid=partial_aid, su_mcs=mcs)
    xp = _fields.ns(tuple(vals.values()) + (nsts,), xp)
    _fields.check_range("NSTS", nsts, 1, 8, xp)
    vals["su_nsts"] = xp.asarray(nsts) - 1
    shape = _fields.batch_shape(vals.values(), xp)
    out = _fields.pack(VHTSIGA_COMMON + VHTSIGA_SU, 48, vals, xp, shape)
    out[..., 34:42] = crc8_sig(out[..., :34])
    return out


def vhtsiga_parse(bits):
    """Parse (..., 48) VHT-SIG-A bits: dict of (...) int32 fields (VHTSIGA_COMMON, VHTSIGA_SU and VHTSIGA_MU
    names: both interpretations, pick with `is_su`), `nsts` (SU: field + 1), `crc`, and checks crc_ok,
    reserved_ok (A1 B2, A1 B23, A2 B9 all 1), tail_ok, ok."""
    if bits.shape[-1] != 48:
        raise ValueError("VHT-SIG-A has 48 bits")
    out = _parse(bits, VHTSIGA_COMMON + VHTSIGA_SU + VHTSIGA_MU + _CRC8_AND_TAIL)
    out["is_su"] = (out["group_id"] == 0) | (out["group_id"] == 63)
    out["nsts"] = out["su_nsts"] + 1
    out["crc_ok"] = crc8_sig_ok(bits, 34)
    out["reserved_ok"] = (out["reserved_a1b2"] == 1) & (out["reserved_a1b23"] == 1) & (out["reserved_a2b9"] == 1)
    out["ok"] = out["crc_ok"] & out["reserved_ok"] & out["tail_ok"]
    return out


# ============================================================================================ HE-SIG-A / U-SIG
def _pack52(spec, values, crc4_bits, xp):
    xp = _fields.ns(tuple(values.values()) + ((crc4_bits,) if crc4_bits is not None else ()), xp)
    shape = _fields.batch_shape(values.values(), xp)
    out = _fields.pack(spec, 52, values, xp, shape)
    if crc4_bits is not None:
        out[..., CRC4_SLICE] = xp.asarray(crc4_bits, dtype=xp.uint8)
    return out


def hesiga_su_pack(*, crc4_bits=None, xp=None, **fields):
    """HE SU / ER SU / TB-layout HE-SIG-A bits (..., 52) from HESIGA_SU_FIELDS keyword values (missing = 0),
    tail zeros. The CRC-4 is NOT computed (unverified): pass `crc4_bits` (..., 4) in transmission order, or 0s."""
    unknown = set(fields) - {n for n, _, _ in HESIGA_SU_FIELDS}
    if unknown:
        raise ValueError(f"unknown HE-SIG-A fields {sorted(unknown)}")
    return _pack52(HESIGA_SU_FIELDS, fields, crc4_bits, xp)


def hesiga_su_parse(bits):
    """Parse (..., 52) HE-SIG-A bits with the SU / ER SU layout: dict of (...) int32 fields (HESIGA_SU_FIELDS),
    `is_su` (Format B0 == 1; 0 = HE TB, whose other fields differ), `crc4_bits` (..., 4) raw, `crc_checked`
    False, tail_ok."""
    if bits.shape[-1] != 52:
        raise ValueError("HE-SIG-A has 52 bits")
    out = _parse(bits, HESIGA_SU_FIELDS + _CRC4_TAIL)
    out["is_su"] = out["format"] == 1
    out["crc4_bits"] = bits[..., CRC4_SLICE]
    out["crc_checked"] = False
    return out


def hesiga_mu_parse(bits):
    """Parse (..., 52) HE MU HE-SIG-A bits: dict of the verified HESIGA_MU_FIELDS (int32), `crc4_bits` raw,
    `crc_checked` False, tail_ok."""
    if bits.shape[-1] != 52:
        raise ValueError("HE-SIG-A has 52 bits")
    out = _parse(bits, HESIGA_MU_FIELDS + _CRC4_TAIL)
    out["crc4_bits"] = bits[..., CRC4_SLICE]
    out["crc_checked"] = False
    return out


def usig_pack(*, crc4_bits=None, xp=None, **fields):
    """U-SIG bits (..., 52) from USIG_FIELDS keyword values (missing = 0; give either the MU names
    punctured_channel_info / validate_u2b8 or the TB spatial-reuse names, they overlap), tail zeros, CRC-4 as
    given (not computed)."""
    names = {n for n, _, _ in USIG_FIELDS}
    unknown = set(fields) - names
    if unknown:
        raise ValueError(f"unknown U-SIG fields {sorted(unknown)}")
    spec = tuple(f for f in USIG_FIELDS if f[0] in fields)
    return _pack52(spec, fields, crc4_bits, xp)


def usig_parse(bits):
    """Parse (..., 52) U-SIG bits: dict of (...) int32 fields (USIG_FIELDS: MU and TB views of U-SIG-2 both
    given), `eht_ppdu` (EHT_PPDU_MU 0 / EHT_PPDU_TB 1 / EHT_PPDU_OTHER -1, from UL/DL and PPDU type),
    `validate_ok` (U-SIG-1 B25 = 1, and for MU also U-SIG-2 B2 and B8 = 1), `crc4_bits` raw, `crc_checked` False,
    tail_ok."""
    if bits.shape[-1] != 52:
        raise ValueError("U-SIG has 52 bits")
    xp = xp_of(bits)
    out = _parse(bits, USIG_FIELDS + _CRC4_TAIL)
    ul, t = out["ul_dl"], out["ppdu_type"]
    is_tb = (ul == 1) & (t == 0)
    is_mu = ((ul == 0) & (t <= 2)) | ((ul == 1) & (t == 1))
    out["eht_ppdu"] = xp.where(is_mu, EHT_PPDU_MU, xp.where(is_tb, EHT_PPDU_TB, EHT_PPDU_OTHER)).astype(xp.int32)
    v1 = out["validate_u1b25"] == 1
    out["validate_ok"] = v1 & (~is_mu | ((out["validate_u2b2"] == 1) & (out["validate_u2b8"] == 1)))
    out["crc4_bits"] = bits[..., CRC4_SLICE]
    out["crc_checked"] = False
    return out


__all__ = ["CRC8_POLY", "CRC8_INIT", "CRC8_XOROUT", "HTSIG_FIELDS", "VHTSIGA_COMMON", "VHTSIGA_SU", "VHTSIGA_MU",
           "HESIGA_SU_FIELDS", "HESIGA_MU_FIELDS", "USIG_FIELDS", "EHT_PPDU_MU", "EHT_PPDU_TB", "EHT_PPDU_OTHER",
           "crc8_sig", "crc8_sig_ok", "htsig_pack", "htsig_parse", "ht_n_ss", "ht_n_dbps",
           "vhtsiga_pack", "vhtsiga_parse", "hesiga_su_pack", "hesiga_su_parse", "hesiga_mu_parse",
           "usig_pack", "usig_parse"]
