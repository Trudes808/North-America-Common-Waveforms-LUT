"""P25 phase 1: golden vectors for the codes and layouts of nacw/core/fec/p25_fec.py and the stage-3 decoder, the legacy
NID defects, on-air frames, and the verifier's bound.

Independent sources of the vectors:
  * TIA-102.BAAA-A Table 19 NID generator matrix, as listed in sdrtrunk src/test/.../BCH_63_16_23_P25_Test.java;
  * MMDVMHost P25Trellis.cpp (ENCODE_TABLE_12, pointsToDibits, INTERLEAVE_TABLE), op25 p25p1_fdma.cc (deinterleave_tb,
    next_words), MMDVMHost RS634717.cpp (the TIA RS generator matrices), op25 op25_golay.h / op25_hamming.h;
  * 22 TSBKs received on a P25 control channel, sdrtrunk src/test/.../CRCP25CCITTTest.java;
  * frames received on air in the 2026-11 sweep (hard dibits as sliced by this receiver, status symbols included):
    the NAC 910 control channel at 464.550 MHz and the NAC 137 trunked system at 851-853 MHz (control channel 851.3875,
    voice channels 851.5875 / 853.275, hang-time TDULCs on 852.4125).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec import golay, hamming
from nacw.core.fec import p25_fec as pf
from nacw.core.fec.crc import poly_remainder
from nacw.core.types import Level, Payload
from nacw.stage2_verify.base import log10_pattern_p
from nacw.stage2_verify.waveforms import p25_phase1 as s2
from nacw.stage3_demod.waveforms import p25_phase1 as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms import p25_phase1 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission

# ------------------------------------------------------------------------------------------ NID
# TIA-102.BAAA-A Table 19 rows (octal, 48 bits after the 16 information bits: 47 BCH parity bits + the 64th bit), via
# sdrtrunk BCH_63_16_23_P25_Test.java; row 0 is the NAC MSB, row 15 the DUID LSB.
NID_ROWS = ["6331141367235452", "5265521614723276", "4603711461164164", "2301744630472072", "7271623073000466",
            "5605650752635660", "2702724365316730", "1341352172547354", "0560565075263566", "6141333751704220",
            "3060555764742110", "1430266772361044", "0614133375170422", "6037114611641642", "5326507063515373",
            "4662302756473127"]


def _bits_int(b) -> int:
    return int("".join(str(int(x)) for x in b), 2)


def test_nid_encoder_is_the_tia_generator_matrix():
    for i, row in enumerate(NID_ROWS):
        info = 1 << (15 - i)
        assert _bits_int(pf.nid_encode(info >> 4, info & 0xF)[16:]) == int(row, 8), f"row {i}"


def test_nid_64th_bit_is_the_duid_parity_not_even_parity():
    """op25 p25_framer.cc: parity 1 for LDU1 / LDU2, 0 for HDU, TDU, TSDU, PDU, TDULC, whatever the NAC."""
    for duid in pf.VALID_DUIDS:
        for nac in (0x293, 0x137, 0x910, 0xF7E):
            assert int(pf.nid_encode(nac, duid)[63]) == (1 if duid in (5, 10) else 0)


def test_legacy_nid_defect_fixed():
    """The legacy decoder required remainder 0 AND an even-parity 64th bit: it rejected the standard's HDU / TSDU NIDs
    of NAC 137 and 910 (seen on air) and any NID with a bit error. Now: BCH decode + DUID parity bit, counted as a
    (64,16) code; the legacy scene encoder's even-parity words still decode (one error counted)."""
    def legacy_ok(b):
        return poly_remainder(b[:63], s3.P25_BCH_GEN, 47) == 0 and (int(b[:63].sum()) & 1) == int(b[63])
    for nac, duid in ((0x137, 7), (0x137, 0), (0x910, 0)):
        b = pf.nid_encode(nac, duid)
        assert not legacy_ok(b)
        assert pf.nid_decode(b) == (nac, duid, 0)
    leg = tx.p25_nid_codeword(0x137, 7)                       # legacy scene parity
    assert (leg[:63] == pf.nid_encode(0x137, 7)[:63]).all()
    assert pf.nid_decode(leg) == (0x137, 7, 1)
    b = pf.nid_encode(0x910, 12)
    b[[3, 20, 41]] ^= 1
    assert not legacy_ok(b) and pf.nid_decode(b) == (0x910, 12, 3)


def test_bch_decoder_corrects_up_to_eleven_errors():
    rng = np.random.default_rng(5)
    for t in range(40):
        nac, duid = int(rng.integers(0, 4096)), int(rng.choice(pf.VALID_DUIDS))
        b = pf.nid_encode(nac, duid)
        n = int(rng.integers(1, 12))
        r = b.copy()
        r[rng.choice(63, n, replace=False)] ^= 1
        cw, e = pf.bch63_decode(r[:63])
        assert e == n and (cw == b[:63]).all()
        if n > pf.NID_MAX_ERR:
            assert pf.nid_decode(r)[0] is None                # beyond the accepted corrections
    assert pf.nid_decode_bits(0) == 48.0
    assert pf.nid_decode_bits(3) == pytest.approx(48 - math.log2(1 + 64 + 2016 + 41664))
    acc = sum(pf.nid_decode(rng.integers(0, 2, 64))[0] is not None for _ in range(300))
    assert acc == 0                                           # V(64, 6) / 2^48 = 2^-21.3 per random word


# ------------------------------------------------------------------------------------------ trellis, interleave, CRC
MMDVM_ENCODE_TABLE_12 = [0, 15, 12, 3, 4, 11, 8, 7, 13, 2, 1, 14, 9, 6, 5, 10]
MMDVM_POINT_SYMBOLS = {0: (1, -1), 1: (-1, -1), 2: (3, -3), 3: (-3, -3), 4: (-3, -1), 5: (3, -1), 6: (-1, -3), 7: (1, -3),
                       8: (-3, 3), 9: (3, 3), 10: (-1, 1), 11: (1, 1), 12: (1, 3), 13: (-1, 3), 14: (3, 1), 15: (-3, 1)}
OP25_DEINTERLEAVE_TB = [0, 1, 2, 3, 52, 53, 54, 55, 100, 101, 102, 103, 148, 149, 150, 151, 4, 5, 6, 7, 56, 57, 58, 59, 104,
                        105, 106, 107, 152, 153, 154, 155, 8, 9, 10, 11, 60, 61, 62, 63, 108, 109, 110, 111, 156, 157, 158,
                        159, 12, 13, 14, 15, 64, 65, 66, 67, 112, 113, 114, 115, 160, 161, 162, 163, 16, 17, 18, 19, 68, 69,
                        70, 71, 116, 117, 118, 119, 164, 165, 166, 167, 20, 21, 22, 23, 72, 73, 74, 75, 120, 121, 122, 123,
                        168, 169, 170, 171, 24, 25, 26, 27, 76, 77, 78, 79, 124, 125, 126, 127, 172, 173, 174, 175, 28, 29,
                        30, 31, 80, 81, 82, 83, 128, 129, 130, 131, 176, 177, 178, 179, 32, 33, 34, 35, 84, 85, 86, 87, 132,
                        133, 134, 135, 180, 181, 182, 183, 36, 37, 38, 39, 88, 89, 90, 91, 136, 137, 138, 139, 184, 185, 186,
                        187, 40, 41, 42, 43, 92, 93, 94, 95, 140, 141, 142, 143, 188, 189, 190, 191, 44, 45, 46, 47, 96, 97,
                        98, 99, 144, 145, 146, 147, 192, 193, 194, 195, 48, 49, 50, 51]


def test_trellis_table_matches_mmdvmhost_and_op25():
    sym_to_dibit = {3: 1, 1: 0, -1: 2, -3: 3}
    for st in range(4):
        for u in range(4):
            a, b = MMDVM_POINT_SYMBOLS[MMDVM_ENCODE_TABLE_12[st * 4 + u]]
            assert int(pf.TRELLIS_12[st, u]) == (sym_to_dibit[a] << 2) | sym_to_dibit[b]


def test_interleave_matches_op25_bit_table():
    """op25 reads coded bit b from received bit deinterleave_tb[b]; here received dibit i is coded dibit INTERLEAVE_98[i]."""
    coded_from_rx = np.empty(98, dtype=np.int64)
    coded_from_rx[pf.INTERLEAVE_98] = np.arange(98)
    for b in range(196):
        assert OP25_DEINTERLEAVE_TB[b] == 2 * coded_from_rx[b // 2] + b % 2
    assert sorted(pf.INTERLEAVE_98.tolist()) == list(range(98))


def test_trellis_round_trip_corrects_symbol_errors():
    """Soft Viterbi over noisy symbols (sigma 0.5 of the +-1 / +-3 levels: about 3 wrong dibits per block)."""
    rng = np.random.default_rng(3)
    n_wrong = 0
    for t in range(50):
        blk = pf.with_crc16(bytes(int(v) for v in rng.integers(0, 256, 10)))
        d = pf.trellis12_encode(blk)
        z = pf.DIBIT_LEVEL[d] + rng.normal(0.0, 0.5, 98)
        wrong = int(np.sum(np.argmin(np.abs(z[:, None] - pf.DIBIT_LEVEL[None, :]), axis=1) != d))
        out, ndiff = pf.trellis12_decode(z)
        assert out == blk and pf.crc16_ok(out) and ndiff == wrong
        n_wrong += wrong
    assert n_wrong > 100


ON_AIR_TSBKS = ["3C0000338D011B176C70F7BC", "3C0000338D011C17E47034A0", "89900C8000000000000068C7", "09900DC000000000000016CC",
                "3D001325E032091575621B36", "BD000322D0320A2510A28794", "3300233840640A251584484B", "330033A580640915756275FC",
                "0B90000000000000172C973D", "8B90000000000000172C7309", "85904080C000000008005F47", "05904080C00000000800BB73",
                "3B0000BEE0038D172C7013A7", "BB0000BEE0038D172C70F793", "3A0000338D010D172C70B5F1", "BA0000338D010D172C7051C5",
                "96000040FFFFFFFF0001BBFF", "16000040FFFFFFFF00015FCB", "B900010D16440416800451A2", "3900010D16B004164404D956",
                "B00000042A337E0AA532F5D4", "B00000042A337E0AA4ECEC56"]


def test_crc16_on_air_tsbks():
    for h in ON_AIR_TSBKS:
        b = bytes.fromhex(h)
        assert pf.crc16_ok(b), h
        for bit in (0, 37, 79, 85, 95):
            bad = bytearray(b)
            bad[bit // 8] ^= 0x80 >> (bit % 8)
            assert not pf.crc16_ok(bytes(bad))


def test_parse_on_air_tsbks():
    nsb = s3.parse_tsbk(bytes.fromhex("3B0000BEE0038D172C7013A7"))
    assert (nsb["name"], nsb["wacn"], nsb["system_id"], nsb["channel"], nsb["lb"]) == ("NET_STS_BCST", "BEE00", "38D", "1-1836", 0)
    rfss = s3.parse_tsbk(bytes.fromhex("BA0000338D010D172C7051C5"))
    assert (rfss["lb"], rfss["system_id"], rfss["rfss_id"], rfss["site_id"], rfss["channel"]) == (1, "38D", 1, 13, "1-1836")
    adj = s3.parse_tsbk(bytes.fromhex("3C0000338D011B176C70F7BC"))
    assert (adj["system_id"], adj["rfss_id"], adj["site_id"], adj["channel"]) == ("38D", 1, 27, "1-1900")
    iden = s3.parse_tsbk(bytes.fromhex("3D001325E032091575621B36"))
    assert (iden["iden"], iden["bw_hz"], iden["spacing_hz"], iden["base_hz"], iden["tx_offset_hz"]) == (1, 12500, 6250, 762006250, 30_000_000)
    iden0 = s3.parse_tsbk(bytes.fromhex("BD000322D0320A2510A28794"))            # 800 MHz band plan: -45 MHz uplink offset
    assert (iden0["iden"], iden0["base_hz"], iden0["spacing_hz"], iden0["tx_offset_hz"]) == (0, 851006250, 6250, -45_000_000)
    assert s3.resolve_channel("1-1836", {1: iden}) == "1-1836 (773.48125 MHz)"
    mot = s3.parse_tsbk(bytes.fromhex("0B90000000000000172C973D"))
    assert mot["mfid"] == "90" and "wacn" not in mot


# ------------------------------------------------------------------------------------------ RS, Golay, Hamming
# first and last rows of the TIA generator matrices (octal), MMDVMHost RS634717.cpp ENCODE_MATRIX_241213 / 24169 / 362017
RS_ROWS = {(24, 12): ([0o62, 0o44, 0o3, 0o25, 0o14, 0o16, 0o27, 0o3, 0o53, 0o4, 0o36, 0o47],
                      [0o71, 0o5, 0o55, 0o3, 0o71, 0o34, 0o60, 0o11, 0o74, 0o2, 0o41, 0o50]),
           (24, 16): ([0o51, 0o45, 0o67, 0o15, 0o64, 0o67, 0o52, 0o12], [0o67, 0o75, 0o45, 0o60, 0o57, 0o24, 0o6, 0o26]),
           (36, 20): ([0o74, 0o37, 0o34, 0o6, 0o2, 0o7, 0o44, 0o64, 0o26, 0o14, 0o26, 0o44, 0o54, 0o13, 0o77, 0o5],
                      [0o34, 0o35, 0o2, 0o23, 0o21, 0o27, 0o22, 0o33, 0o64, 0o42, 0o5, 0o73, 0o51, 0o46, 0o73, 0o60])}


@pytest.mark.parametrize("nk", sorted(RS_ROWS))
def test_rs_generator_matches_tia_matrix(nk):
    n, k = nk
    rs = pf.rs_code(n, k)
    first, last = RS_ROWS[nk]
    assert rs.encode([1] + [0] * (k - 1))[k:] == first
    assert rs.encode([0] * (k - 1) + [1])[k:] == last
    cw = rs.encode(list(range(1, k + 1)))
    bad = list(cw)
    for j in range((n - k) // 2):
        bad[3 * j] ^= 0o25
    fixed, e = rs.decode(bad)
    assert fixed == cw and e == (n - k) // 2


def test_golay_and_hamming_match_op25():
    enc = [0o40006165, 0o20003073, 0o10007550, 0o4003664, 0o2001732, 0o1006631, 0o403315, 0o201547, 0o106706, 0o45227,
           0o24476, 0o14353]                                        # op25 golay_24_encode
    assert [golay.encode24(1 << (11 - i)) for i in range(12)] == enc
    for h in (0, 1, 0o52, 63):                                      # HDU words: Golay(18,6,8) = low 18 bits of (24,12)
        assert golay.encode_short(h, 6) == golay.encode24(h) & 0x3FFFF
        assert golay.decode_short(golay.encode_short(h, 6) ^ 0b100000000100000001, 6) == (h, 3)
    tbl = [0, 12, 3, 15, 7, 11, 4, 8, 11, 7, 8, 4, 12, 0, 15, 3, 13, 1, 14, 2, 10, 6, 9, 5, 6, 10, 5, 9, 1, 13, 2, 14, 14, 2,
           13, 1, 9, 5, 10, 6, 5, 9, 6, 10, 2, 14, 1, 13, 3, 15, 0, 12, 4, 8, 7, 11, 8, 4, 11, 7, 15, 3, 12, 0]  # hmg1063EncTbl
    for dat in range(64):
        w = hamming.H1063.encode([(dat >> (5 - i)) & 1 for i in range(6)])
        assert _bits_int(w[6:]) == tbl[dat]


# ------------------------------------------------------------------------------------------ on-air frames
# Hard dibits (4 per octet, status symbols included) of frames received in the 2026-11 sweep, from the frame sync on.
ON_AIR = {
    "TSDU_910": ("5575F5FF77FF91075B094D418BBC894BD0BAEEC252F22B62CFC3F25888E479B55A90898A7C792492922EE05EC2BE7C8BF0B7"
                 "F0C5988A6E296D547A227CCF7B49747733C8888882667EE52222210CE22222884AB80888888A49C6"),
    "PDU_910": ("5575F5FF77FF910C76AAF0618CD30A388BB6E2EC19F822FC9F21E62E089B8A0A894EC89ECC5C92112140F42FCBFE68A98ED8"
                "9B82E49EA53924F3322D7262266158000000000000025575F5FF77FF91039A75D4C85B5400000002"),
    "TSDU_137_NSB": ("5575F5FF77FF13775E4026A4C9BF08B3B48A306C02F2E2AC26EA3E6CB3240ABD2D38800BEC78505252141E920EFA7C8919FC"
                     "BCDB188A89E82854E42262C62ACAC464BCB8E1483F9E2252288223602222CA2089A7488B0220B273"),
    "TSDU_137_RFSS": ("5575F5FF77FF13775E4026A4C9BF08888A43A53F49F2221FD7156AD48B2AE827D0088BAA0A3C56D2922E9E520E1CBC8BFC88"
                      "BCCF988A582C2858CA22C6C32AC9B8488BA7A5004F9322FF212B39B822582AB3547948B1B2B5C9F2"),
    "LDU1_137": ("5575F5FF77FF1375F21AA8976F01D9C600DEACDDFF12B53B64DA766C60E7EECAE6170A829567143D899CEBC262528260F394"
                 "F540000307047EE1DCEA92B2FA729C5334623E92B47ACF687B000003CC2326FF5A0D96A8A6FA37EE667B128A31DD02D35A85"
                 "95532529A42145AF80A3E837FE7D9EE15E71FC932E933EC0001E07895057B08F550CEE4695FB76D0848972CA4C77C81752D0"
                 "F3E4727416EE1B0025C35397545C612FF03211A9DA0009716C605582AFDED4FCBB9920755710AE4751DECBE580F55BDECE21"
                 "0ADF192D7085FA25D298795848D55F53"),
    "LDU2_137": ("5575F5FF77FF137A1EC58C3EB886E03B91E6D2D860191CD16F55D263C7299C12F57AC09E5281D989731DEF622AAAD836367C"
                 "21E2DC0F77447DDB7E6E5A96E6D6255FE8C9EBF8001E3658CBCF14A7F8B4A635E05FCC56B30C1646D4DF484CD66217FE4A0E"
                 "D6303003D4DC40EF6AE88EE764AABCBD26CBCA2E8C93E120FE4A5324C40E5D9976FA8EFF0A6BE2BFE96272FA3D15F4D86A9A"
                 "DE81AAC91C6F126DC35F783B6C8B15F777F8F7119284956528EEE60A218E9137B37F8E99FEDE36555897B66C06BD36563883"
                 "24AD7442E85CDA15A39374E614042E93"),
    "HDU_137": ("5575F5FF77FF1370AAAFB4F0227C8000000200000000000000000200000000000000000300000000000000000A3718000000"
                "0000000200000000206CD6592AEE6E6BADEE21B1A79EDBF74C16A863A9E21AC5446C0000BA28A4C769964AFCCB949F0002"),
    "TDULC_137": ("5575F5FF77FF137F47709059F5FB9883E78231D413E005210A34C2521FAC9C9D6F4BF6CE14698425C6C7AB904200293E2AA4"
                  "C9C00002"),
}


def _air(name: str) -> tuple[np.ndarray, tuple]:
    z = pf.DIBIT_LEVEL[pf.bytes_to_dibits(bytes.fromhex(ON_AIR[name]))]
    data = s3.data_symbols(z)
    return data, pf.nid_decode(s3.dibits_to_bits(s3.hard_dibits(data[24:56])))


def test_on_air_control_channel_tsbks():
    data, nid = _air("TSDU_910")
    assert nid == (0x910, 7, 0)
    ts, tried, ok = s3.decode_tsdu(data)
    assert (tried, ok) == (3, 3) and [t["name"] for t in ts[:2]] == ["NET_STS_BCST", "RFSS_STS_BCST"]
    assert (ts[0]["wacn"], ts[0]["system_id"], ts[0]["channel"]) == ("DEE00", "911", "3-2328")
    assert (ts[1]["rfss_id"], ts[1]["site_id"], ts[2]["lb"]) == (1, 99, 1)
    # the control channel announces itself: band 3 (IDEN_UP_VU base 450 MHz, 6.25 kHz) channel 2328 = 464.550 MHz
    assert s3.resolve_channel("3-2328", {3: {"opcode": "34", "base_hz": 450_000_000, "spacing_hz": 6250}}).endswith("(464.55000 MHz)")
    data, nid = _air("TSDU_137_NSB")
    ts, _, _ = s3.decode_tsdu(data)
    assert nid == (0x137, 7, 0) and ts[1]["wacn"] == "BEE09" and ts[1]["system_id"] == "13E"
    data, _ = _air("TSDU_137_RFSS")
    ts, _, _ = s3.decode_tsdu(data)
    assert (ts[1]["rfss_id"], ts[1]["site_id"], ts[2]["name"], ts[2]["site_id"]) == (1, 7, "ADJ_STS_BCST", 42)
    data, nid = _air("PDU_910")
    h, _ = s3.decode_pdu_header(data)
    assert nid == (0x910, 12, 0) and (h["format"], h["sap"], h["ambt_opcode"]) == ("17", 61, "3C")


def test_on_air_voice_encryption_sync_and_link_control():
    data, nid = _air("LDU2_137")
    es, e, bits = s3.decode_ldu(data, 10)
    assert nid == (0x137, 10, 0) and e == 0 and bits == 48.0
    assert (es["algid"], es["kid"], es["mi"]) == (0x84, 0x3913, "8B0744CD47CB835C00")       # AES-256
    data, nid = _air("LDU1_137")
    lc, e, _ = s3.decode_ldu(data, 5)
    assert nid == (0x137, 5, 0) and (lc["tgid"], lc["source"], lc["service_options"], lc["encrypted"]) == (962, 10638548, "44", True)
    data, nid = _air("HDU_137")
    hdu, e, bits = s3.decode_hdu(data)
    assert nid == (0x137, 0, 0) and (hdu["algid"], hdu["kid"], hdu["tgid"], hdu["mi"]) == (0x80, 0, 32, "0" * 18) and bits == 96.0
    data, nid = _air("TDULC_137")
    lc, e, _ = s3.decode_tdulc(data)
    assert nid == (0x137, 15, 0) and lc["lco"] == "22" and lc["raw"] == "6200313E010A148270"


def test_on_air_frames_through_the_receiver():
    """The on-air LDU1 + LDU2 and control-channel TSDUs, C4FM-modulated with noise and a carrier offset, through the
    verifier and the demodulator."""
    rng = np.random.default_rng(8)
    for names, want in ((("LDU1_137", "LDU2_137", "LDU1_137"), {"nac": "137", "algid": "84", "kid": "3913", "tgid": 962}),
                        (("TSDU_910", "TSDU_910", "PDU_910"), {"nac": "910", "wacn": "DEE00", "system_id": "911", "site_id": 99})):
        sym = np.concatenate([pf.DIBIT_LEVEL[pf.bytes_to_dibits(bytes.fromhex(ON_AIR[n]))] for n in names])
        x = np.concatenate([np.zeros(500, np.complex64), tx.c4fm(sym), np.zeros(500, np.complex64)])
        x = x * np.exp(2j * np.pi * 700.0 * np.arange(len(x)) / 48e3).astype(np.complex64)
        case = Case(add_noise(x, 48e3, 12.5e3, 15.0, rng), 48e3, 851.0125e6, 12.5e3)
        v = s2.VERIFIER.verify(emission(case))
        d = s3.DEMODULATOR.demod(emission(case), v)
        assert v.verified and d.ok and d.integrity_bits >= 24
        assert {k: d.fields.get(k) for k in want} == want, d.evidence
        assert d.payload == (Payload.ENCRYPTED if "algid" in want else Payload.CLEAR) and d.depth == "D4"


# ------------------------------------------------------------------------------------------ synth encoders
def test_synth_encoders_decode_at_symbol_level():
    rng = np.random.default_rng(1)
    z = tx.p25_tsdu_symbols(0x293, [tx.tsbk_net_status(0xBEE00, 0x38D, 0x172C), tx.tsbk_rfss_status(0x38D, 1, 13, 0x172C),
                                    tx.tsbk_group_grant(1234, 765432, 0x1050, 0x40)])
    assert len(z) == 360
    data = s3.data_symbols(z)
    ts, tried, ok = s3.decode_tsdu(data)
    assert ok == 3 and ts[0]["wacn"] == "BEE00" and ts[1]["site_id"] == 13 and ts[2]["group"] == 1234 and ts[2]["call_encrypted"]
    assert ts[2]["lb"] == 1 and ts[0]["lb"] == 0
    assert [len(tx.p25_tsdu_symbols(1, [tx.tsbk_iden_up(1, 851006250, 6250)] * n)) for n in (1, 2, 3)] == [180, 288, 360]
    mi = bytes.fromhex("0123456789ABCDEF55")
    z = tx.p25_ldu_symbols(0x293, 0xA, mi + bytes([0x84]) + (0xBEEF).to_bytes(2, "big"), rng)
    es, e, _ = s3.decode_ldu(s3.data_symbols(z), 10)
    assert len(z) == 864 and (es["mi"], es["algid"], es["kid"], e) == ("0123456789ABCDEF55", 0x84, 0xBEEF, 0)
    z = tx.p25_hdu_symbols(0x293, mi, 0x90, 0x81, 0x1234, 777)
    hdu, e, _ = s3.decode_hdu(s3.data_symbols(z))
    assert len(z) == 396 and (hdu["algid"], hdu["kid"], hdu["tgid"], hdu["mfid"]) == (0x81, 0x1234, 777, "90")
    assert len(tx.p25_tdu_symbols(5)) == 72


def test_legacy_scene_frames_still_decode():
    """nacw/synth/scenes.py keeps p25_frame_symbols (even-parity NID, rectangular CPM): their NIDs still pass."""
    rng = np.random.default_rng(4)
    for nac in (0x137, 0x910, 0x293, 0x5A5):
        sym = np.concatenate([tx.p25_frame_symbols(nac, du, 800, rng) for du in (0, 5, 10)])
        y = add_noise(sm.cpm(sym, 4800.0, 48e3, 0.75, None, 4), 48e3, 12.5e3, 15.0, rng)
        d = s3.decode_p25(y, 48e3)
        assert d.ok and not d.weak and d.fields["nac"] == f"{nac:03X}" and d.fields["nid_ok"] == 3


# ------------------------------------------------------------------------------------------ verifier bound, ladder
def test_window_bound_formula():
    assert s2.window_log10_p(0.5, 0.5) == pytest.approx(log10_pattern_p(48, 4))
    assert s2.window_log10_p(0.3, 0.5) == pytest.approx(log10_pattern_p(48, 4))          # noise: q < 1/2 is not used
    assert s2.window_log10_p(1.0, 0.5) == pytest.approx(log10_pattern_p(24, 4))          # 2-level FSK: sign bits only
    assert s2.window_log10_p(0.8, 0.6) > s2.window_log10_p(0.5, 0.5)


def test_one_frame_sync_alone_does_not_confirm():
    """A frame sync followed by random dibits (no NID) in noise: at most VERIFIED (the NID is what confirms)."""
    from nacw.pipeline.confidence import ladder
    rng = np.random.default_rng(2)
    sym = np.concatenate([s2.FS_SYMBOLS, pf.DIBIT_LEVEL[rng.integers(0, 4, 400)]])
    x = np.concatenate([np.zeros(4000, np.complex64), tx.c4fm(sym), np.zeros(8000, np.complex64)])
    case = Case(add_noise(x, 48e3, 12.5e3, 20.0, rng), 48e3, 851.0125e6, 12.5e3)
    v = s2.VERIFIER.verify(emission(case))
    d = s3.DEMODULATOR.demod(emission(case), v)
    assert v.measurements["frame_syncs"] == 1 and not d.ok
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl <= Level.VERIFIED


def test_integrity_counts_every_frame_and_block():
    """Every frame passes its NID and every block / RS word tried; the joint form (phase 6B round 2, module docstring of
    nacw/stage3_demod/waveforms/p25_phase1.py): the check sum plus one frame-sync term per frame, net of log2 C(N, frames)."""
    from nacw.stage3_demod.base import integrity_bits
    case = tx.SYNTH.case(np.random.default_rng(101), 30.0)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(emission(case), v)
    du = d.fields["duids"]
    checks = (48.0 * d.fields["nid_ok"] + 16.0 * d.fields.get("tsbk_ok", 0) + 96.0 * du.get("HDU", 0) + 48.0 * du.get("LDU2", 0)
              + 72.0 * (du.get("LDU1", 0) + du.get("TDULC", 0)))
    k, sync = d.fields["nid_ok"], -v.handoff["hit_log10_p"] / math.log10(2.0)
    assert d.n_ok == d.n_tried and d.integrity_bits == pytest.approx(integrity_bits(checks + k * sync, v.search["n"], k))


@pytest.mark.gpu
def test_numpy_and_cupy_find_the_same_frames():
    import cupy as cp

    from nacw.core.backend import free_pools
    case = tx.SYNTH.case(np.random.default_rng(9), 12.0)
    iq, fs, _ = case.iq, case.fs, None
    try:
        hn, wn, _ = s2.search(s2.front_end(iq, fs))
        hg, wg, _ = s2.search(s2.front_end(cp.asarray(iq), fs))
        assert wn == wg and [(h["sample"], h["n_err"], h["pol"]) for h in hn] == [(h["sample"], h["n_err"], h["pol"]) for h in hg]
        dn = s3.decode_p25(iq, fs)
        dg = s3.decode_p25(cp.asarray(iq), fs)
        assert dn.fields["nids"] == dg.fields["nids"] and dn.integrity_bits == pytest.approx(dg.integrity_bits)
    finally:
        free_pools()
