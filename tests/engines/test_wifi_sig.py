"""L-SIG, HT-SIG, VHT-SIG-A, HE-SIG-A and U-SIG field logic (nacw.core.wifi.lsig / sig), checked against
transcriptions of cloud9477 gr-ieee80211 lib/cloud80211phy.cc (legacySigBitsGen, signalCheckLegacy, htSigBitsGen,
vhtSigABitsGen, signalParserHt / VhtA, genCrc8Bits, checkBitCrc8) and gr-ieee802-11 lib/utils.cc."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec import convcode as cc
from nacw.core.wifi import lsig, sig

RNG = np.random.default_rng(1219)

# ============================================================================================ cloud transcriptions
LEGACY_RATE_BITS = ((1, 1, 0, 1), (1, 1, 1, 1), (0, 1, 0, 1), (0, 1, 1, 1),
                    (1, 0, 0, 1), (1, 0, 1, 1), (0, 0, 0, 1), (0, 0, 1, 1))     # cloud, index = mcs 0..7
CLOUD_RATES = (6, 9, 12, 18, 24, 36, 48, 54)
GR_N_DBPS = {6: 24, 9: 36, 12: 48, 18: 72, 24: 96, 36: 144, 48: 192, 54: 216}  # gr-ieee802-11 ofdm_param


def cloud_legacy_sig_bits(mcs, length):
    s = np.zeros(24, np.uint8)
    s[0:4] = LEGACY_RATE_BITS[mcs]
    s[4] = 0
    for i in range(12):
        s[5 + i] = (length >> i) & 1
    s[17] = int(s[:17].sum()) % 2
    return s


def cloud_signal_check_legacy(b):
    """-> (ok, mcs, len, nDBPS) as signalCheckLegacy."""
    if not b[3] or b[4]:
        return False, 0, 0, 0
    if (int(b[:17].sum()) & 1) ^ int(b[17]):
        return False, 0, 0, 0
    code = sum(int(b[i]) << i for i in range(4))
    table = {11: (0, 24), 15: (1, 36), 10: (2, 48), 14: (3, 72), 9: (4, 96), 13: (5, 144), 8: (6, 192), 12: (7, 216)}
    mcs, nd = table.get(code, (0, 24))
    ln = sum(int(b[i + 5]) << i for i in range(12))
    return (14 <= ln <= 4095), mcs, ln, nd


def cloud_gen_crc8(bits):
    c = 0x00FF
    for v in bits:
        c = (c << 1) & 0xFFFF
        if c & 0x0100:
            c = c + 1
            c = c ^ 0x0006
        if v:
            c = c ^ 0x0007
    c = 0x00FF - (c & 0x00FF)
    return [1 if c & (1 << (7 - i)) else 0 for i in range(8)]


def cloud_check_crc8(bits, crc_bits):
    c = 0x00FF
    for v in bits:
        c = (c << 1) & 0xFFFF
        if c & 0x0100:
            c = c + 1
            c = c ^ 0x0006
        if v:
            c = c ^ 0x0007
    for i in range(8):
        if crc_bits[i]:
            c ^= 1 << (7 - i)
    return (c & 0x00FF) == 0x00FF


def cloud_ht_sig_bits(mcs, length):
    s = np.zeros(48, np.uint8)
    for i in range(7):
        s[i] = (mcs >> i) & 1
    s[7] = 0
    for i in range(16):
        s[i + 8] = (length >> i) & 1
    s[24] = 1
    s[25] = 1
    s[26] = 1
    s[27] = 0
    s[34:42] = cloud_gen_crc8(s[:34])
    return s


def cloud_vht_siga_bits_su(nss, mcs):
    s = np.zeros(48, np.uint8)
    s[2] = 1
    for i in range(3):
        s[10 + i] = ((nss - 1) >> i) & 1
    s[23] = 1
    for i in range(4):
        s[28 + i] = (mcs >> i) & 1
    s[33] = 1
    s[34:42] = cloud_gen_crc8(s[:34])
    return s


# ============================================================================================ L-SIG
def test_rate_tables_and_ndbps():
    for mcs, r in enumerate(CLOUD_RATES):
        assert lsig.RATE_BITS[r] == LEGACY_RATE_BITS[mcs]
        assert lsig.n_dbps_of(r) == GR_N_DBPS[r]
        assert lsig.n_dbps_of(r) / 4 == r                   # N_DBPS per 4 us symbol = the nominal rate
    assert lsig.rate_code(6) == 11 and lsig.rate_code(54) == 12


def test_lsig_pack_matches_cloud_and_parse_roundtrip():
    rates = np.array(CLOUD_RATES * 3)
    lens = RNG.integers(0, 4096, size=rates.size)
    b = lsig.lsig_pack(rates, lens)
    assert b.shape == (rates.size, 24) and b.dtype == np.uint8
    for k in range(rates.size):
        np.testing.assert_array_equal(b[k], cloud_legacy_sig_bits(CLOUD_RATES.index(int(rates[k])), int(lens[k])))
    p = lsig.lsig_parse(b)
    np.testing.assert_array_equal(p["rate_mbps"], rates)
    np.testing.assert_array_equal(p["length"], lens)
    assert p["ok"].all() and p["parity_ok"].all() and p["tail_ok"].all()
    np.testing.assert_array_equal(p["n_dbps"], [GR_N_DBPS[int(r)] for r in rates])


def test_lsig_parse_matches_cloud_check_on_random_bits():
    b = RNG.integers(0, 2, size=(4000, 24), dtype=np.uint8)
    b[:, 18:] = 0
    p = lsig.lsig_parse(b)
    for k in range(b.shape[0]):
        ok, mcs, ln, nd = cloud_signal_check_legacy(b[k])
        mine_ok = bool(p["parity_ok"][k] and p["rate_valid"][k] and p["reserved_ok"][k])
        # cloud additionally needs R4 = 1 (true of every valid code) and 14 <= LENGTH
        assert ok == (mine_ok and p["length"][k] >= 14)
        if ok:
            assert p["rate_mbps"][k] == CLOUD_RATES[mcs] and p["length"][k] == ln and p["n_dbps"][k] == nd


def test_lsig_parse_flags():
    b = lsig.lsig_pack(6, 100)
    bad = np.stack([b, b, b, b])
    bad[1, 7] ^= 1                         # parity
    bad[2, 20] = 1                         # tail
    bad[3, 0:4] = (0, 0, 0, 0)             # invalid rate code, parity restored below
    bad[3, 17] = int(bad[3, :17].sum()) % 2
    p = lsig.lsig_parse(bad)
    np.testing.assert_array_equal(p["ok"], [True, False, False, False])
    np.testing.assert_array_equal(p["parity_ok"], [True, False, True, True])
    np.testing.assert_array_equal(p["tail_ok"], [True, True, False, True])
    np.testing.assert_array_equal(p["rate_mbps"], [6, 6, 6, 0])
    with pytest.raises(ValueError):
        lsig.lsig_pack(7, 10)
    with pytest.raises(ValueError):
        lsig.lsig_pack(6, 4096)


def test_ppdu_duration():
    rates = np.array([6, 54, 6, 7])
    lens = np.array([14, 1500, 0, 10])
    d = lsig.ppdu_duration_us(rates, lens)
    exp = [20 + 4 * math.ceil((16 + 8 * 14 + 6) / 24), 20 + 4 * math.ceil((16 + 8 * 1500 + 6) / 216), 24, -1]
    np.testing.assert_array_equal(d, exp)
    assert lsig.ppdu_duration_us(6, 14, signal_extension_us=6) == exp[0] + 6
    # ACK (14 octets) at 24 Mbps takes 28 us and at 6 Mbps 44 us (catalog timing ack_us_at_*)
    assert lsig.ppdu_duration_us(24, 14) == 28 and lsig.ppdu_duration_us(6, 14) == 44
    np.testing.assert_array_equal(lsig.n_data_symbols(rates, lens)[:3], [6, 56, 1])


def test_spoofed_txtime_roundtrip():
    # ns-3 / catalog: LENGTH = ceil((TXTIME - SE - 20) / 4) * 3 - 3 - m
    for m in (0, 1, 2):
        for tx in (24, 100, 5484):
            L = math.ceil((tx - 20) / 4) * 3 - 3 - m
            assert L % 3 == (0 if m == 0 else 3 - m)
            up = float(lsig.spoofed_txtime_us(L, m))
            assert up >= tx and up - tx < 4


# ============================================================================================ CRC-8 and HT-SIG
def test_crc8_matches_cloud():
    b = RNG.integers(0, 2, size=(200, 34), dtype=np.uint8)
    c = sig.crc8_sig(b)
    for k in range(200):
        assert list(c[k]) == cloud_gen_crc8(b[k])
        assert cloud_check_crc8(b[k], c[k])
    frames = np.concatenate([b, c], axis=-1)
    assert sig.crc8_sig_ok(frames).all()
    frames[:, 5] ^= 1
    assert not sig.crc8_sig_ok(frames).any()
    b20 = RNG.integers(0, 2, size=(20, 20), dtype=np.uint8)            # VHT-SIG-B CRC over 20 bits
    c20 = sig.crc8_sig(b20)
    for k in range(20):
        assert list(c20[k]) == cloud_gen_crc8(b20[k])


def test_htsig_pack_matches_cloud_and_parse():
    mcs = np.arange(0, 32)
    ln = RNG.integers(0, 65536, size=32)
    b = sig.htsig_pack(mcs, ln)
    for k in range(32):
        np.testing.assert_array_equal(b[k], cloud_ht_sig_bits(int(mcs[k]), int(ln[k])))
    p = sig.htsig_parse(b)
    np.testing.assert_array_equal(p["mcs"], mcs)
    np.testing.assert_array_equal(p["length"], ln)
    assert p["ok"].all() and (p["reserved"] == 1).all() and (p["smoothing"] == 1).all()
    np.testing.assert_array_equal(p["n_ss"], mcs // 8 + 1)
    np.testing.assert_array_equal(p["crc"], [int("".join(map(str, cloud_gen_crc8(b[k, :34]))), 2) for k in range(32)])
    q = sig.htsig_parse(sig.htsig_pack(7, 1000, cbw40=1, stbc=2, ldpc=1, short_gi=1, aggregation=1, ness=3))
    assert (q["cbw40"], q["stbc"], q["ldpc"], q["short_gi"], q["aggregation"], q["ness"]) == (1, 2, 1, 1, 1, 3)
    assert bool(q["ok"])
    bad = b.copy()
    bad[:, 26] = 0
    assert not sig.htsig_parse(bad)["reserved_ok"].any()
    bad = b.copy()
    bad[:, 10] ^= 1
    assert not sig.htsig_parse(bad)["crc_ok"].any()


def test_ht_n_dbps():
    np.testing.assert_array_equal(sig.ht_n_dbps(np.arange(8)), [26, 52, 78, 104, 156, 208, 234, 260])
    np.testing.assert_array_equal(sig.ht_n_dbps(np.arange(8), 1), [54, 108, 162, 216, 324, 432, 486, 540])
    assert sig.ht_n_dbps(15) == 520 and sig.ht_n_dbps(32) == 0
    # 6.5 / 65 Mbps at 20 MHz long GI: N_DBPS / 4 us
    assert sig.ht_n_dbps(0) / 4 == 6.5 and sig.ht_n_dbps(7) / 4 == 65


# ============================================================================================ VHT-SIG-A
def test_vhtsiga_pack_matches_cloud_and_parse():
    for nss in (1, 2, 3, 4):
        for mcs in range(10):
            b = sig.vhtsiga_pack(0, mcs=mcs, nsts=nss)
            np.testing.assert_array_equal(b, cloud_vht_siga_bits_su(nss, mcs))
    b = sig.vhtsiga_pack(np.array([0, 1, 2, 3]), mcs=np.array([0, 5, 9, 3]), nsts=2, group_id=63, partial_aid=0x155,
                         short_gi=1, coding=1, beamformed=1, stbc=1, txop_ps_not_allowed=1)
    p = sig.vhtsiga_parse(b)
    np.testing.assert_array_equal(p["bw"], [0, 1, 2, 3])
    np.testing.assert_array_equal(p["su_mcs"], [0, 5, 9, 3])
    assert (p["nsts"] == 2).all() and (p["partial_aid"] == 0x155).all() and p["is_su"].all()
    assert (p["short_gi"] == 1).all() and (p["coding"] == 1).all() and (p["beamformed"] == 1).all()
    assert (p["stbc"] == 1).all() and (p["txop_ps_not_allowed"] == 1).all()
    assert p["ok"].all()
    for k in range(4):
        assert cloud_check_crc8(b[k, :34], b[k, 34:42])


def test_vhtsiga_mu_fields():
    s = np.zeros(48, np.uint8)
    s[2] = s[23] = s[33] = 1
    gid = 17
    for i in range(6):
        s[4 + i] = (gid >> i) & 1
    for u, n in enumerate((1, 2, 0, 3)):                  # NSTS fields of users 0..3
        for i in range(3):
            s[10 + 3 * u + i] = (n >> i) & 1
    s[28], s[29], s[30] = 1, 0, 1
    s[34:42] = cloud_gen_crc8(s[:34])
    p = sig.vhtsiga_parse(s)
    assert not bool(p["is_su"]) and int(p["group_id"]) == gid
    assert [int(p[f"mu_nsts{u}"]) for u in range(4)] == [1, 2, 0, 3]
    assert [int(p[f"mu_coding{u}"]) for u in (1, 2, 3)] == [1, 0, 1]
    assert bool(p["ok"])


def test_sig2_coding_chain_roundtrip():
    b = sig.htsig_pack(np.arange(4), np.array([100, 200, 300, 400]))
    tx = cc.encode_sig2_bits(b)
    llr = cc.sig2_coded_llr((1.0 - 2.0 * tx).astype(np.float32))
    np.testing.assert_array_equal(llr < 0, cc.bcc_encode(b).astype(bool))


# ============================================================================================ HE-SIG-A, U-SIG
def test_hesiga_su_roundtrip_positions():
    vals = dict(format=1, beam_change=1, ul_dl=0, mcs=11, dcm=1, bss_color=0x2A, spatial_reuse=5, bw=3, gi_ltf=2,
                nsts=6, txop=0x55, coding=1, ldpc_extra=1, stbc=0, beamformed=1, pre_fec_padding=3,
                pe_disambiguity=1, doppler=1)
    b = sig.hesiga_su_pack(crc4_bits=np.array([1, 0, 1, 1], np.uint8), **vals)
    assert b.shape == (52,)
    p = sig.hesiga_su_parse(b)
    for k, v in vals.items():
        assert int(p[k]) == v, k
    np.testing.assert_array_equal(p["crc4_bits"], [1, 0, 1, 1])
    assert p["crc_checked"] is False and bool(p["tail_ok"]) and bool(p["is_su"])
    # spot positions: MCS at A1 B3-B6 LSB first, BSS color at B8-B13, TXOP at A2 B0-B6
    np.testing.assert_array_equal(b[3:7], [1, 1, 0, 1])
    np.testing.assert_array_equal(b[8:14], [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(b[26:33], [1, 0, 1, 0, 1, 0, 1])


def test_hesiga_mu_fields():
    b = np.zeros(52, np.uint8)
    b[0] = 1                                  # UL/DL
    b[1:4] = (1, 0, 1)                        # SIG-B MCS 5
    b[5:11] = (1, 1, 1, 1, 0, 0)              # BSS color 15
    b[15:18] = (0, 1, 0)                      # BW 2
    b[18:22] = (1, 1, 0, 0)                   # 3 SIG-B symbols field
    b[26 + 8: 26 + 11] = (1, 0, 1)            # number of HE-LTF symbols field 5
    p = sig.hesiga_mu_parse(b)
    assert (int(p["ul_dl"]), int(p["sigb_mcs"]), int(p["bss_color"]), int(p["bw"]), int(p["n_sigb_symbols"]),
            int(p["n_ltf"])) == (1, 5, 15, 2, 3, 5)


def test_usig_parse_and_ppdu_type():
    common = dict(phy_version=0, bw=4, bss_color=33, txop=100, disregard_u1=31, validate_u1b25=1)
    mu = sig.usig_pack(ul_dl=0, ppdu_type=1, validate_u2b2=1, punctured_channel_info=7, validate_u2b8=1,
                       eht_sig_mcs=2, n_eht_sig_symbols=9, **common)
    p = sig.usig_parse(mu)
    assert (int(p["phy_version"]), int(p["bw"]), int(p["bss_color"]), int(p["txop"])) == (0, 4, 33, 100)
    assert (int(p["punctured_channel_info"]), int(p["eht_sig_mcs"]), int(p["n_eht_sig_symbols"])) == (7, 2, 9)
    assert int(p["eht_ppdu"]) == sig.EHT_PPDU_MU and bool(p["validate_ok"])
    tb = sig.usig_pack(ul_dl=1, ppdu_type=0, validate_u2b2=1, tb_spatial_reuse1=9, tb_spatial_reuse2=4, **common)
    q = sig.usig_parse(tb)
    assert int(q["eht_ppdu"]) == sig.EHT_PPDU_TB
    assert (int(q["tb_spatial_reuse1"]), int(q["tb_spatial_reuse2"])) == (9, 4)
    types = []
    for ul in (0, 1):
        for t in range(4):
            types.append(int(sig.usig_parse(sig.usig_pack(ul_dl=ul, ppdu_type=t))["eht_ppdu"]))
    assert types == [0, 0, 0, -1, 1, 0, -1, -1]
    bad = mu.copy()
    bad[25] = 0
    assert not bool(sig.usig_parse(bad)["validate_ok"])


# ============================================================================================ GPU
@pytest.mark.gpu
def test_gpu_matches_numpy(cp):
    rates = np.array(CLOUD_RATES * 8)
    lens = RNG.integers(0, 4096, size=rates.size)
    b = lsig.lsig_pack(rates, lens)
    bg = lsig.lsig_pack(cp.asarray(rates), cp.asarray(lens))
    np.testing.assert_array_equal(cp.asnumpy(bg), b)
    p, pg = lsig.lsig_parse(b), lsig.lsig_parse(bg)
    for k in p:
        np.testing.assert_array_equal(cp.asnumpy(pg[k]), p[k])
    np.testing.assert_array_equal(cp.asnumpy(lsig.ppdu_duration_us(cp.asarray(rates), cp.asarray(lens))),
                                  lsig.ppdu_duration_us(rates, lens))
    h = sig.htsig_pack(np.arange(32), RNG.integers(0, 65536, size=32))
    ph, phg = sig.htsig_parse(h), sig.htsig_parse(cp.asarray(h))
    for k in ph:
        np.testing.assert_array_equal(cp.asnumpy(phg[k]), ph[k])
    v = sig.vhtsiga_pack(np.arange(4), mcs=np.array([1, 2, 3, 4]))
    pv, pvg = sig.vhtsiga_parse(v), sig.vhtsiga_parse(cp.asarray(v))
    for k in pv:
        np.testing.assert_array_equal(cp.asnumpy(pvg[k]), pv[k])
    u = RNG.integers(0, 2, size=(64, 52), dtype=np.uint8)
    pu, pug = sig.usig_parse(u), sig.usig_parse(cp.asarray(u))
    for k in pu:
        if k != "crc_checked":
            np.testing.assert_array_equal(cp.asnumpy(pug[k]), pu[k])
    ps, psg = sig.hesiga_su_parse(u), sig.hesiga_su_parse(cp.asarray(u))
    for k in ps:
        if k != "crc_checked":
            np.testing.assert_array_equal(cp.asnumpy(psg[k]), ps[k])
