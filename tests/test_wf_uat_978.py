"""UAT 978 MHz: the Reed-Solomon layout, the field parser, the verifier's rules and the legacy defect.

  * golden vector: the RAMPTEST Long ADS-B payload of lyusupov/UAT-test-signal (UAT_data.h) with the fields dump978's
    uat2text printed for it (README of that project): type 1, fixed-beacon qualifier, 1ABBA1, +59.6583 / +17.9617,
    150 ft barometric, RAMPTEST, emitter category 18 (service vehicle), transmit MSO 18, NIC 0;
  * the parity against an independent port of Phil Karn's encode_rs (the code dump978 links: index-form generator,
    LFSR), for the three codes, and the uplink interleaver rule of dump978 fec.c (byte i * 6 + b = byte i of block b);
  * the verifier: one isolated sync occurrence never verifies; a wrong bit rate is refused; two consistent syncs or
    one framed sync verify;
  * the legacy defect (phase 0 report section 5): syncs alone used to come back `ok`; now they reach VERIFIED at most.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec import uat_fec
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import uat_978 as s2
from nacw.stage3_demod.waveforms import uat_978 as s3
from nacw.synth.waveforms import uat_978 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

RAMPTEST = bytes.fromhex("0d1abba154d8ec198ba602f0800000000074c28d855bfd0b4aa5c2a0000000000000")
FS = sy.SYNTH.fs


# ------------------------------------------------------------------------------------------ an independent RS encoder
def _karn_encode(data: list[int], nroots: int, gfpoly: int = 0x187, fcr: int = 120, prim: int = 1) -> list[int]:
    """Port of Phil Karn's init_rs_char + encode_rs_char (the library dump978 fec.c uses), written from the C."""
    nn = 255
    alpha_to, index_of = [0] * 256, [0] * 256
    index_of[0] = nn                        # A0, log of zero
    sr = 1
    for i in range(nn):
        index_of[sr] = i
        alpha_to[i] = sr
        sr <<= 1
        if sr & 256:
            sr ^= gfpoly
        sr &= nn
    alpha_to[nn] = 0

    def modnn(x):
        while x >= nn:
            x -= nn
            x = (x >> 8) + (x & nn)
        return x

    genpoly = [0] * (nroots + 1)
    genpoly[0] = 1
    root = fcr * prim
    for i in range(nroots):
        genpoly[i + 1] = 1
        for j in range(i, 0, -1):
            if genpoly[j] != 0:
                genpoly[j] = genpoly[j - 1] ^ alpha_to[modnn(index_of[genpoly[j]] + root)]
            else:
                genpoly[j] = genpoly[j - 1]
        genpoly[0] = alpha_to[modnn(index_of[genpoly[0]] + root)]
        root += prim
    genpoly = [index_of[g] for g in genpoly]
    parity = [0] * nroots
    for d in data:
        feedback = index_of[d ^ parity[0]]
        if feedback != nn:
            for j in range(1, nroots):
                parity[j] ^= alpha_to[modnn(feedback + genpoly[nroots - j])]
        parity = parity[1:] + [0]
        parity[nroots - 1] = alpha_to[modnn(feedback + genpoly[0])] if feedback != nn else 0
    return parity


@pytest.mark.parametrize("n,k", [(30, 18), (48, 34), (92, 72)])
def test_parity_matches_karn(n, k):
    rng = np.random.default_rng(n)
    code = {30: uat_fec.RS_BASIC, 48: uat_fec.RS_LONG, 92: uat_fec.RS_UPLINK}[n]
    for _ in range(5):
        msg = [int(v) for v in rng.integers(0, 256, k)]
        assert code.parity(msg) == _karn_encode(msg, n - k)
    assert list(uat_fec.encode_adsb(RAMPTEST)[34:]) == _karn_encode(list(RAMPTEST), 14)


def test_golden_rampteset_fields_as_dump978_printed_them():
    m = s3.parse_adsb(RAMPTEST)
    assert (m["payload_type"], m["address_qualifier"], m["address"]) == (1, 5, "1ABBA1")
    assert s3.ADDRESS_QUALIFIERS[5] == "Fixed ADS-B Beacon Address"
    assert round(m["lat"], 4) == 59.6583 and round(m["lon"], 4) == 17.9617
    assert (m["altitude_ft"], m["altitude_type"]) == (150, "barometric")
    assert (m["callsign"], m["emitter_category"], m["transmit_mso"], m["nic"]) == ("RAMPTEST", 18, 18, 0)


def test_encoder_reproduces_the_golden_header_state_vector_and_callsign():
    p = sy.uat_adsb_payload(0x1ABBA1, 1, 5, 59.6583, 17.9617, 150, 0, "RAMPTEST", 18, 18, utc=False)
    # HDR + SV position / altitude / NIC; UATEncoder.py truncates the longitude where this encoder rounds: one LSB
    assert p[:9] == RAMPTEST[:9] and p[10:12] == RAMPTEST[10:12] and abs((p[9] >> 1) - (RAMPTEST[9] >> 1)) <= 1
    assert p[17:23] == RAMPTEST[17:23]                  # emitter category + base-40 callsign
    assert (p[24] >> 2) & 0x3F == 18


def test_adsb_decode_order_corrections_and_type_code_rule():
    long_cw = bytearray(uat_fec.encode_adsb(RAMPTEST))
    for i in (0, 9, 20, 33, 40, 44, 47):                # 7 byte errors: t of RS(48,34)
        long_cw[i] ^= 0x5A
    r = uat_fec.decode_adsb(bytes(long_cw))
    assert (r.kind, r.data, r.errors, r.tried) == ("long", RAMPTEST, [7], 1)
    assert 28 < r.check_bits < 31                       # 112 bits less the 7-error Hamming ball
    basic = sy.uat_adsb_payload(0xA12345, 0, 0, 40.0, -75.0)
    cw = bytearray(uat_fec.encode_adsb(basic) + bytes(18))
    cw[3] ^= 0xFF
    r = uat_fec.decode_adsb(bytes(cw))
    assert (r.kind, r.data, r.errors, r.tried) == ("basic", basic, [1], 2)
    # a Basic codeword whose first byte claims a Long payload type fails the type-code rule
    bad = bytearray(18)
    bad[0] = 1 << 3
    assert uat_fec.decode_adsb(uat_fec.encode_adsb(bytes(bad)) + bytes(18)).kind == ""


def test_uplink_interleave_rule_and_block_limits():
    rng = np.random.default_rng(4)
    data = bytes(int(v) for v in rng.integers(0, 256, 432))
    raw = uat_fec.encode_uplink(data)
    for b in range(6):
        cw = uat_fec.RS_UPLINK.encode(list(data[72 * b: 72 * b + 72]))
        assert [raw[i * 6 + b] for i in range(92)] == cw          # dump978: from[i * UPLINK_FRAME_BLOCKS + block]
    bad = bytearray(raw)
    pos = [rng.choice(92, 11, replace=False) for _ in range(6)]
    for b in range(6):                                            # 10 byte errors in every block: all corrected
        for i in pos[b][:10]:
            bad[int(i) * 6 + b] ^= int(rng.integers(1, 256))
    r = uat_fec.decode_uplink(bytes(bad))
    assert (r.kind, r.data, r.errors) == ("uplink", data, [10] * 6)
    assert r.check_bits == pytest.approx(6 * uat_fec.decode_bits(92, 72, 8, 10))
    bad[int(pos[3][10]) * 6 + 3] ^= 0x01                          # an 11th error in block 3 (> t = 10): the frame fails
    assert uat_fec.decode_uplink(bytes(bad)).kind == ""


def test_uplink_header_fields():
    p = sy.uat_uplink_payload(38.8521, -77.0377, slot_id=17, tisb_site=9, app_data=sy.uat_info_frame(b"\x01" * 10))
    h = s3.parse_uplink(p)
    assert abs(h["lat"] - 38.8521) < 1e-4 and abs(h["lon"] + 77.0377) < 1e-4
    assert (h["slot_id"], h["tisb_site_id"], h["utc_coupled"], h["app_data_valid"], h["position_valid"]) == (17, 9, True, True, True)


# ------------------------------------------------------------------------------------------ verifier rules
def _case(bursts, snr=25.0, seed=0, dur=0.03) -> Case:
    """Bit sequences placed 1 ms apart, CPFSK h 0.6 at 1.041667 Mbit/s (or a given rate), noise at snr."""
    rng = np.random.default_rng(seed)
    buf = np.zeros(int(dur * FS), dtype=np.complex64)
    t = 0.001
    for b, rate in bursts:
        x = sy._sm.cpm(b.astype(np.float64) * 2 - 1, rate, FS, 0.6 * sy.UAT_RATE / rate, None, 2)
        n0 = int(t * FS)
        buf[n0: n0 + len(x)] += x[: len(buf) - n0]
        t += len(b) / rate + 0.001
    return Case(add_noise(buf, FS, 1.3e6, snr, rng), FS, 978e6, 1.3e6, {}, snr)


def _random_with_sync(n_bits: int, at: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 2, n_bits).astype(np.uint8)
    b[at: at + 36] = s2.SYNC_ADSB_BITS
    return b


def test_one_isolated_sync_occurrence_does_not_verify():
    for at, n in ((700, 2000), (0, 1200), (0, 330)):        # inside a burst; at a burst start, wrong lengths
        c = _case([(_random_with_sync(n, at, at + n), sy.UAT_RATE)])
        v = s2.VERIFIER.verify(emission(c))
        assert v.measurements.get("sync_hits", 0) >= 1, v.evidence
        assert not v.verified, v.evidence
        assert "never verifies" in v.evidence


def test_two_consistent_syncs_verify_and_one_framed_frame_verifies():
    c = _case([(_random_with_sync(2000, 700, 1), sy.UAT_RATE), (_random_with_sync(1500, 300, 2), sy.UAT_RATE)])
    v = s2.VERIFIER.verify(emission(c))
    assert v.verified and v.measurements["consistent"] == 2 and v.measurements["framed"] == 0, v.evidence
    one = sy.uat_adsb_frame_bits(sy.uat_adsb_payload(0xA00001, 1, 0, 40.0, -100.0, 5000, 8, "N123"))
    v = s2.VERIFIER.verify(emission(_case([(one, sy.UAT_RATE)])))
    assert v.verified and v.measurements["framed"] == 1, v.evidence
    assert v.measurements["bit_rate_hz"] == pytest.approx(sy.UAT_RATE, rel=2e-3)


def test_wrong_bit_rate_is_refused():
    """Real UAT frames sent at 1.0 Mbit/s (BLE's rate, deviation kept): syncs may match, the rate test refuses them."""
    fr = [sy.uat_adsb_frame_bits(sy.uat_adsb_payload(0xA00001 + i, 1, 0, 40.0, -100.0, 5000, 8, "N1")) for i in range(4)]
    v = s2.VERIFIER.verify(emission(_case([(b, 1.0e6) for b in fr])))
    assert not v.verified, v.evidence
    assert v.measurements.get("consistent", 0) == 0


def test_bound_formula():
    n_win = 100_000
    hits = [{"consistent": True, "framed": False}] * 3
    p, _ = s2.bound(hits, n_win, 5)
    p_exp = 3 * math.log10(4 * n_win * 7807 / 2 ** 36) - math.log10(6) + math.log10(2)
    assert p == pytest.approx(p_exp, abs=1e-9)
    assert s2.bound(hits[:1], n_win, 5)[0] is None                  # one sync, not framed: no bound, never verified


# ------------------------------------------------------------------------------------------ demodulator
def test_legacy_defect_syncs_alone_are_not_ok():
    """The legacy decoder returned ok (not weak) on two syncs with no integrity check. Frames of the scenes'
    encoder (sync + random bits, no Reed-Solomon) still verify on their syncs, but never pass stage 3."""
    rng = np.random.default_rng(5)
    bursts = [(sy.uat_frame_bits(False, 420 if rng.random() < 0.5 else 276, rng), sy.UAT_RATE) for _ in range(8)]
    c = _case(bursts, 20.0, 5, 0.05)
    v = s2.VERIFIER.verify(emission(c))
    assert v.verified, v.evidence
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert not d.ok and d.integrity_bits == 0.0 and d.n_tried >= 8
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.VERIFIED


def test_round_trip_fields_and_integrity_accounting():
    case = sy.SYNTH.case(np.random.default_rng(2), 20.0)
    v = s2.VERIFIER.verify(emission(case))
    d = s3.DEMODULATOR.demod(emission(case), v)
    assert d.ok and sy.SYNTH.check(case.truth, d)
    assert set(d.fields["addresses"]) <= set(case.truth["addresses"])
    if case.truth["uplink"] is not None:
        st = d.fields["uplink_stations"][0]
        assert st["slot_id"] == case.truth["uplink"]["slot_id"] and st["tisb_site_id"] == case.truth["uplink"]["tisb_site_id"]
    assert set(d.fields["callsigns"]) <= set(case.truth["callsigns"])
    # integrity, the joint form (phase 6B round 2): decode_bits of every decoded frame (no corrections at 20 dB) net of
    # the hypotheses at its hit, plus its hit's sync term, net of log2 C(N, n_ok) over the verifier's windows
    per = {"basic": 96.0, "long": 112.0, "uplink": 960.0}
    expected = sum(per[k] * n for k, n in d.fields["frames"].items() if k in per)
    n = d.search["windows"]
    assert n == v.search["n"]
    lg = (math.lgamma(n + 1) - math.lgamma(d.n_ok + 1) - math.lgamma(n - d.n_ok + 1)) / math.log(2)
    if not any(d.fields["rs_errors"]):
        assert sum(e.bits for e in d.events) == pytest.approx(expected)
        joint = expected - sum(math.log2(e.stats["check_tries"]) for e in d.events) - d.n_ok * s2.HIT_LOG10_P / math.log10(2) - lg
        assert d.integrity_bits == pytest.approx(joint)
    assert d.payload.value == "clear" and d.depth == "D4"


def test_spectrally_inverted_capture_decodes_with_the_other_polarity():
    case = sy.SYNTH.case(np.random.default_rng(3), 25.0)
    inv = Case(np.conj(case.iq).astype(np.complex64), case.fs, case.fc_hz, case.bw_hz, case.truth, case.snr_db)
    v = s2.VERIFIER.verify(emission(inv))
    assert v.verified, v.evidence
    d = s3.DEMODULATOR.demod(emission(inv), v)
    assert d.ok and sy.SYNTH.check(case.truth, d) and d.fields["frames"].get("inverted", 0) >= 1
