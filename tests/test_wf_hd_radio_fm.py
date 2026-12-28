"""HD Radio FM (NRSC-5): golden vectors of the system control sequence, scrambler, code, interleaver and SIS CRC against
transcriptions of the standard and of the two open implementations; SIS PDUs received on air; the verifier's bound on
noise and on an analog-only FM station; per-sideband verification; the demodulator's counting rules; real captures.

    python -m pytest -q tests/test_wf_hd_radio_fm.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from nacw.core.types import Event
from nacw.core.dsp import nrsc5 as N
from nacw.core.fec import nrsc5_pids as P
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import hd_radio_fm as s2
from nacw.stage3_demod.waveforms import hd_radio_fm as s3
from nacw.synth.waveforms import hd_radio_fm as S
from nacw.synth.waveforms._base import add_noise, emission, Case

SWEEP = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/"
             "n320_fm_broadcast_85.712-110.288MHz_c98M_r24p576M_g40_ch1")

# 1011s Table 11-3: RSID1:0 per column of r (columns 0..60)
TABLE_11_3 = {0: 0b10, 1: 0b01, 2: 0b00, 3: 0b11, 4: 0b10, 5: 0b01, 6: 0b00, 7: 0b11, 8: 0b10, 9: 0b01, 10: 0b00,
              11: 0b11, 12: 0b10, 13: 0b01, 14: 0b00, 15: 0b11, 16: 0b10, 17: 0b01, 18: 0b00, 19: 0b11, 20: 0b10,
              21: 0b01, 22: 0b00, 23: 0b11, 24: 0b10, 25: 0b01, 26: 0b00, 27: 0b11, 28: 0b10, 29: 0b01, 30: 0b00,
              31: 0b01, 32: 0b10, 33: 0b11, 34: 0b00, 35: 0b01, 36: 0b10, 37: 0b11, 38: 0b00, 39: 0b01, 40: 0b10,
              41: 0b11, 42: 0b00, 43: 0b01, 44: 0b10, 45: 0b11, 46: 0b00, 47: 0b01, 48: 0b10, 49: 0b11, 50: 0b00,
              51: 0b01, 52: 0b10, 53: 0b11, 54: 0b00, 55: 0b01, 56: 0b10, 57: 0b11, 58: 0b00, 59: 0b01, 60: 0b10}
# 1011s Table 12-24, MP1 column -> subcarrier
TABLE_12_24_MP1 = {0: -546, 1: -527, 2: -508, 3: -489, 4: -470, 5: -451, 6: -432, 7: -413, 8: -394, 9: -375, 10: -356,
                   50: 356, 51: 375, 52: 394, 53: 413, 54: 432, 55: 451, 56: 470, 57: 489, 58: 508, 59: 527, 60: 546}
# SIS PDUs received on air (2026-11-10 sweep, this receiver), CRC passing: (PDU hex, call sign, facility id)
ON_AIR_PDUS = [("45555c40a4804b1733b4", "KVLR", 19223),        # 92.5 MHz; Wikipedia's KVLR facility ID is 19223
               ("45555c40a4804b17222a", "KVLR", 19223),        # same station, another block (ADV ALFN differs)
               ("45549e80a4800015338f", "KUT", 21),            # 90.5 MHz: KUT broadcasts facility ID 21 (FCC: 66573)
               ("20004b4b4d4a0000439d", "KKMJ", None)]         # 95.5 MHz: universal short station name


def _bits(hexstr: str, n: int = 80) -> np.ndarray:
    v = int(hexstr, 16)
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


# ------------------------------------------------------------------------------------------ constants
def test_reference_columns_rsid_and_subcarriers():
    for col, rs in TABLE_11_3.items():
        if col != 30:
            assert N.rsid(col) == rs, col
    for col, sc in TABLE_12_24_MP1.items():
        assert N.ref_column_subcarrier(col) == sc
        assert S.REF_SC[col] == sc and S.RSID_TABLE[col] == TABLE_11_3[col]
    assert list(N.MP1_REF_SC) == [TABLE_12_24_MP1[c] for c in N.MP1_COLS]
    # nrsc5 sync.c: LB_START + 19 i and UB_END - 19 i share RSID (MIDDLE_REF_SC - i) & 3
    for i in range(11):
        assert N.rsid(i) == (30 - i) & 3 == N.rsid(60 - i)
    assert N.DF == pytest.approx(1488375 / 4096) and N.NSYM / N.FS == pytest.approx(135 / 128 * 4096 / 1488375)
    assert N.BLKSZ * N.NSYM / N.FS == pytest.approx(0.09288, abs=1e-5)


def _gr_nrsc5_primary(scid, sci, bc, psmi):
    """Transcription of gr-nrsc5 l1_fm_encoder_impl.cc primary_sc_data_seq + differential_encode."""
    out = [0, 1, 1, 0, 0, 1, 0, sci, sci, 1, (scid & 2) >> 1, scid & 1, 0]
    out.append(out[10] ^ out[11] ^ out[12])
    out += [0, 0, (bc & 8) >> 3, (bc & 4) >> 2, (bc & 2) >> 1, bc & 1]
    out.append(out[15] ^ out[16] ^ out[17] ^ out[18] ^ out[19])
    out += [1, 1, 1, 0] + [(psmi >> (5 - i)) & 1 for i in range(6)]
    out.append(out[23] ^ out[24] ^ out[25] ^ out[26] ^ out[27] ^ out[28] ^ out[29] ^ out[30])
    last, enc = 0, []
    for b in out:
        last ^= b
        enc.append(last)
    return enc


@pytest.mark.parametrize("rsid", [0, 1, 2, 3])
def test_system_control_sequence_against_gr_nrsc5_and_nrsc5_needle(rsid):
    # nrsc5 sync.c find_ref_fm needle (differentially encoded, -1 = don't care)
    needle = [0, 1, 0, 0, 0, 1, 1, -1, 1, 0, rsid >> 1, (rsid >> 1) ^ (rsid & 1), -1, 0, 0, -1,
              -1, -1, -1, -1, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0]
    for bc in range(16):
        for psmi in (1, 2, 3, 11):
            R = N.differential(N.primary_scd_bits(rsid, bc, psmi=psmi))
            assert list(R) == _gr_nrsc5_primary(rsid, 0, bc, psmi)
            assert all(n < 0 or n == int(r) for n, r in zip(needle, R))
            if psmi == 1:
                assert list(S.scd_column(rsid, bc)) == list(R)
            # the known transitions the verifier correlates with
            r = N.primary_scd_bits(rsid, bc, psmi=psmi)
            for row, bit in N.known_transitions(rsid).items():
                assert int(r[row]) == bit
            assert r[7] == r[8] and (r[12] ^ r[13]) == ((rsid >> 1) ^ rsid) & 1


def _nrsc5_crc12(bits):
    """Transcription of nrsc5 pids.c crc12 (= gr-nrsc5 sis_encoder_impl.cc crc12)."""
    poly, reg = 0xD010, 0
    for i in range(67, -1, -1):
        low = reg & 1
        reg >>= 1
        reg ^= int(bits[i]) << 15
        if low:
            reg ^= poly
    for _ in range(16):
        low = reg & 1
        reg >>= 1
        if low:
            reg ^= poly
    return (reg ^ 0x955) & 0xFFF


def test_crc_forms_agree_and_the_text_crc_differs():
    rng = np.random.default_rng(1)
    differ = 0
    for _ in range(300):
        b = rng.integers(0, 2, 80).astype(np.uint8)
        assert P.crc12_onair(b) == _nrsc5_crc12(b) == S.crc_onair(b[:68])
        differ += P.crc12_text(b) != P.crc12_onair(b)
    assert differ > 290


@pytest.mark.parametrize("hexstr,call,fid", ON_AIR_PDUS)
def test_pdus_received_on_air(hexstr, call, fid):
    """The on-air CRC passes on PDUs received from Austin stations, the 1020s text CRC does not; the station ID field
    layout (1020s 4.1) gives KVLR's FCC facility ID 19223."""
    pdu = _bits(hexstr)
    assert P.crc_ok(pdu) and not P.crc_ok(pdu, text=True)
    sis = P.parse_sis(pdu)
    names = [m.get("call_sign") or m.get("text") for m in sis["messages"]]
    assert call in names
    ids = [m["facility_id"] for m in sis["messages"] if m["msg_id"] == 0]
    if fid is not None:
        assert ids == [fid] and [m["country"] for m in sis["messages"] if m["msg_id"] == 0] == ["US"]
    # the same PDU through the synth's L2 -> L1 path and the receiver's inverse
    coded = S.conv_2_5(S.scramble(pdu.reshape(-1, 8)[:, ::-1].reshape(-1)))
    bits, metric = P.pids_viterbi(2.0 * coded - 1.0)
    assert metric == pytest.approx(1.0) and np.array_equal(P.pdu_from_coded(bits), pdu)


def test_scrambler_matches_gr_nrsc5_lfsr():
    reg, seq = 0x3FF, []
    for _ in range(80):                                     # gr-nrsc5 scramble(): next = ((reg >> 9) ^ reg) & 1
        nb = ((reg >> 9) ^ reg) & 1
        seq.append(nb)
        reg = (reg >> 1) | (nb << 10)
    assert list(P.scrambler(80)) == seq == list(S.scramble(np.zeros(80, np.uint8)))
    # maximal length: period 2047 of x^11 + x^2 + 1
    s = S.scramble(np.zeros(4094, np.uint8))
    assert np.array_equal(s[:2047], s[2047:]) and not np.array_equal(s[:1023], s[1023:2046])


def test_pids_interleaver_positions_match_nrsc5_and_the_synth():
    J, B, C, b, I0 = 20, 16, 36, 200, 365440            # nrsc5 decode.c interleaver_ii(..., bc = 0, ...)
    pos = []
    for i in range(b):
        part = P.PM_V[i % 20]
        k = ((i // J) % (b // J)) + (I0 // (J * B))
        row = (k * 11) % 32
        col = (k * 11 + k // (32 * 9)) % C
        pos.append(row * (J * C) + part * C + col)
    assert list(P.pids_positions()) == pos and len(set(pos)) == 200
    pm = np.zeros((32, 720), np.uint8)
    S.interleave_pids(np.ones(200, np.uint8), pm)
    assert set(np.flatnonzero(pm.reshape(-1))) == set(pos)


def test_conv_code_puncturing_and_tail_biting():
    rng = np.random.default_rng(2)
    for _ in range(5):
        x = rng.integers(0, 2, 80).astype(np.uint8)
        c = S.conv_2_5(x)
        assert len(c) == 200
        mother = P.CODE.encode(x, tail_biting=True).reshape(-1, 3)       # the decoder's mother code
        assert np.array_equal(c, P.depuncture(c.astype(float))[np.tile(np.array(P.PUNCTURE_2_5, bool), 40)])
        assert np.array_equal(c.reshape(-1, 5)[:, :3], mother[0::2]) and np.array_equal(c.reshape(-1, 5)[:, 3:], mother[1::2, :2])
        noisy = (2.0 * c - 1.0) + rng.normal(0, 0.6, 200)
        bits, _ = P.pids_viterbi(noisy)
        assert np.array_equal(bits, x)


def test_batched_viterbi_equals_the_single_frame_decoder():
    rng = np.random.default_rng(3)
    soft = rng.normal(0, 1.2, (9, 200)) + (2.0 * rng.integers(0, 2, (9, 200)) - 1.0)
    bits, metric = P.viterbi_tb_batch(P.depuncture(soft))
    for m in range(9):
        b1, m1 = P.pids_viterbi(soft[m])
        assert np.array_equal(b1, bits[m]) and m1 == pytest.approx(metric[m])


def test_sis_fields_1020s_examples():
    # 4.1: US = 1010010010 = 658; 4.2.1: "ABCD" = 00000 00001 00010 00011 00; 5.1: location high portion 0x89CC8E0
    b = [0, 1]
    S._put(b, 1, 4)
    b += [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    S._put(b, 0, 4)
    S._put(b, 658, 10)
    S._put(b, 0, 3)
    S._put(b, 12345, 19)
    b += [0] * (80 - len(b))
    m = P.parse_sis(np.array(b, np.uint8))["messages"]
    assert m[0]["call_sign"] == "ABCD" and m[0]["short_name"] == "ABCD"
    assert m[1]["country"] == "US" and m[1]["country_code"] == 658 and m[1]["facility_id"] == 12345
    loc = [0, 0]
    S._put(loc, 4, 4)
    S._put(loc, 0x89CC8E0 >> 1, 27)                      # 27 bits, given left-justified in 28
    loc += [0] * (80 - len(loc))
    m = P.parse_sis(np.array(loc, np.uint8))["messages"][0]
    assert m["latitude"] == pytest.approx(39.1962, abs=1e-3) and m["altitude_nibble"] == 0 and m["high"]
    loc = [0, 0]
    S._put(loc, 4, 4)
    S._put(loc, 0x6CCB9EC >> 1, 27)                      # low portion: west longitude 76.8185, altitude nibble 6
    loc += [0] * (80 - len(loc))
    m = P.parse_sis(np.array(loc, np.uint8))["messages"][0]
    assert m["longitude"] == pytest.approx(-76.8185, abs=1e-3) and m["altitude_nibble"] == 6 and not m["high"]


def test_constant_pdus_never_count():
    assert P.constant_pdu(np.zeros(80, np.uint8)) and P.constant_pdu(np.ones(80, np.uint8))
    assert P.constant_pdu(P.byte_reverse(P.scrambler(80).copy()))         # an all-zero coded stream
    assert not P.crc_ok(np.zeros(80, np.uint8))
    r = P.decode_pids(np.zeros(200))
    assert r["constant"] or not r["crc_ok"]


# ------------------------------------------------------------------------------------------ verifier
def test_bound_arithmetic():
    assert s2.LOG10_N_HYP == pytest.approx(math.log10(2160 * 21 * 32 * 2 * 3 * 2))
    for n, k in ((100, 70), (1000, 560), (1200, 1100)):
        assert N.log10_binom_tail(n, k) == pytest.approx(math.log10(stats.binom.sf(k - 1, n, 0.5)), abs=1e-6)


def test_noise_never_verifies_and_follows_the_bound():
    """40 noise records of the verify window: no verification; the bound is conservative: the best hypothesis' binomial
    tail times the hypotheses counted stays near or above 1 (measured: min log10_pfa printed in the report)."""
    vals = []
    for seed in range(40):
        rng = np.random.default_rng(4000 + seed)
        iq = ((rng.standard_normal(300000) + 1j * rng.standard_normal(300000)) / math.sqrt(2)).astype(np.complex64)
        v = s2.VERIFIER.verify_iq(iq, N.FS, S.SYNTH.fc_hz)
        assert not v.verified
        vals.append(v.log10_pfa)
    assert min(vals) > -2.0


def test_analog_fm_station_does_not_verify():
    from nacw.synth.waveforms.fm_broadcast import SYNTH as FM
    from nacw.synth.waveforms._base import resample_complex
    for seed in range(3):
        c = FM.case(np.random.default_rng(seed), 40.0)
        iq = resample_complex(c.iq, c.fs, 781250.0)
        em = emission(Case(iq, 781250.0, c.fc_hz, 400e3, {}, 40.0))
        v = s2.VERIFIER.verify(em)
        assert not v.verified, v.evidence
        d = s3.DEMODULATOR.demod(em, None)
        assert not d.ok


def test_measurements_on_a_clean_case():
    case = S.SYNTH.case(np.random.default_rng(21), 30.0, f_off_hz=1234.0)
    v = s2.VERIFIER.verify(emission(case))
    m = v.measurements
    assert v.verified and m["service_mode"] == "MP1" and m["psmi"] == 1
    assert abs(m["carrier_offset_hz"] - 1234.0) < 5.0
    assert abs(m["digital_to_analog_db"] - case.truth["dbc"]) < 1.5
    assert m["sideband_rf_upper"]["verified"] and m["sideband_rf_lower"]["verified"]
    bcs = [b for b in m["block_counts"] if b is not None]
    assert all((b2 - b1) % 16 == 1 for b1, b2 in zip(bcs, bcs[1:]))
    t_true = case.truth["t_off_s"] * case.fs
    assert abs(((m["symbol_start_s"] * N.FS - t_true + N.NSYM / 2) % N.NSYM) - N.NSYM / 2) < 3


def _one_sideband(seed: int, keep_rf_upper: bool, snr: float = 25.0) -> Case:
    rng = np.random.default_rng(seed)
    dig, truth = S.SYNTH.frames(rng, host=False)
    X = np.fft.fft(dig)
    f = np.fft.fftfreq(len(dig), 1 / S.FS_HD)
    X[(f < 0) if keep_rf_upper else (f > 0)] = 0
    dig = np.fft.ifft(X).astype(np.complex64)
    x = S.mono_fm(len(dig), S.FS_HD, rng) + dig * math.sqrt(10 ** (-17 / 10) / np.mean(np.abs(dig) ** 2) / 2)
    iq = add_noise(np.concatenate([np.zeros(777, np.complex64), x.astype(np.complex64)]), S.FS_HD, 400e3, snr, rng)
    return Case(iq, S.FS_HD, S.SYNTH.fc_hz, 400e3, truth, snr)


@pytest.mark.parametrize("keep_rf_upper", [True, False])
def test_sidebands_verify_independently(keep_rf_upper):
    case = _one_sideband(31, keep_rf_upper)
    v = s2.VERIFIER.verify(emission(case))
    m = v.measurements
    assert v.verified
    assert m["sideband_rf_upper"]["verified"] == keep_rf_upper
    assert m["sideband_rf_lower"]["verified"] == (not keep_rf_upper)


# ------------------------------------------------------------------------------------------ demodulator
def test_counting_rules():
    from nacw.stage3_demod.base import integrity_bits
    assert integrity_bits(12, 10, 1) < 24 and integrity_bits(24, 10, 2) < 24 and integrity_bits(36, 10, 3) >= 24
    ev = [Event(0.0, 0.1, 0.0, 1.0, kind="PIDS PDU", bits=12.0, group=g) for g in (1, 1, 1, 1, 2, 3)]             # equal PDUs are one check
    assert s3.pdu_check(ev[:4], 10)[1:] == (False, False) and s3.pdu_check(ev, 10) == (integrity_bits(36, 10, 3), True, False)
    assert s3.MIN_OK == 2 and s3.CHECK_BITS == 12


def test_zero_record_and_noise_do_not_demodulate():
    d = s3.decode_hd(np.zeros(500000, np.complex64), N.FS, None)
    assert not d.ok and d.n_ok == 0
    rng = np.random.default_rng(5)
    iq = ((rng.standard_normal(500000) + 1j * rng.standard_normal(500000)) / math.sqrt(2)).astype(np.complex64)
    d = s3.decode_hd(iq, N.FS, None)
    assert not d.ok and d.n_tried == 0


def test_round_trip_fields_payload_and_access():
    case = S.SYNTH.case(np.random.default_rng(41), 30.0)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v)
    f = d.fields
    assert d.ok and not d.weak and d.n_ok == d.n_tried >= 6
    assert f["call_sign"] == case.truth["call_sign"] and f["facility_id"] == case.truth["facility_id"]
    assert f["short_name"] == case.truth["call_sign"] + "-FM" and f["country"] == "US"
    assert f["audio_programs"][0] == {"type": case.truth["program_type"], "access": "public"}
    assert f["crc_text_ok"] == 0
    assert d.payload == Payload.PROPRIETARY and "program 0 public" in d.encryption and d.depth == "D3"
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


# ------------------------------------------------------------------------------------------ real capture
def _sweep():
    from nacw.core.capture import CaptureIQ
    meta = json.load(open(next(SWEEP.glob("*.sigmf-meta"))))
    g = meta["global"]
    return CaptureIQ(next(SWEEP.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"],
                     meta["captures"][0]["core:frequency"])


@pytest.mark.data
@pytest.mark.skipif(not SWEEP.exists(), reason="real capture not available")
def test_real_capture_kkmj_kut_and_an_analog_station():
    from nacw.core.types import Emission
    cap = _sweep()
    out = {}
    for f_mhz in (90.5, 95.5, 98.1):
        em = Emission(source=cap, f_lo=f_mhz * 1e6 - 150e3, f_hi=f_mhz * 1e6 + 150e3)
        v = s2.VERIFIER.verify(em)
        d = s3.DEMODULATOR.demod(em, v) if v.verified else None
        out[f_mhz] = (v, d)
    v, d = out[95.5]
    assert v.verified and v.measurements["service_mode"] == "MP3"
    assert d.ok and d.integrity_bits >= 24 and d.fields["universal_short_name"] == "KKMJ"
    v, d = out[90.5]
    assert v.verified and d.ok and d.fields["call_sign"] == "KUT"
    assert not out[98.1][0].verified
