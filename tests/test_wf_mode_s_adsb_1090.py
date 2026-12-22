"""Mode S / ADS-B 1090ES: CRC-24 golden vectors, the encoder, the verifier's PPM test and bound, integrity accounting.

Golden vectors (published decodes): 8D4840D6202CC371C32CE0576098 (ICAO 4840D6, TC 4, callsign KLM1023; "The 1090 MHz
Riddle", J. Sun), 8D406B902015A678D4D220AA4BDA (callsign EZY85MH; pyModeS tests/test_callsign.py),
8D40621D58C382D690C8AC2863A7 (airborne position TC 11; The 1090 MHz Riddle), 5D484FDEA248F5 (DF11 all-call, ICAO
484FDE, capability 5, SI6; pyModeS tests/test_allcall.py and its v2 note).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.bits import bits_to_int
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import mode_s_adsb_1090 as s2
from nacw.stage3_demod.waveforms import mode_s_adsb_1090 as s3
from nacw.synth.waveforms import mode_s_adsb_1090 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only

FS = 8e6


def _bits(hx: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hx), dtype=np.uint8))


@pytest.mark.parametrize("hx,icao,tc,callsign", [("8D4840D6202CC371C32CE0576098", 0x4840D6, 4, "KLM1023"),
                                                  ("8D406B902015A678D4D220AA4BDA", 0x406B90, 4, "EZY85MH"),
                                                  ("8D40621D58C382D690C8AC2863A7", 0x40621D, 11, None)])
def test_df17_golden_vectors(hx, icao, tc, callsign):
    b = _bits(hx)
    assert s3.modes_remainder(b) == 0
    kind, bb, df = s3.check_message(b)
    assert (kind, df, bits_to_int(bb[8:32]), bits_to_int(bb[32:37])) == ("clean", 17, icao, tc)
    if callsign:
        assert s3._modes_decode_callsign(bb[32:88]) == callsign
        assert np.array_equal(sy.modes_encode_df17(icao, sy.modes_me_identification(callsign, bits_to_int(b[37:40]))), b)


def test_df11_golden_vector_si6():
    b = _bits("5D484FDEA248F5")
    rem = s3.modes_remainder(b)
    assert (rem >> 4, rem & 0xF) == (1, 6)              # CL 1, IC 6: SI6 (pyModeS v2)
    kind, bb, df = s3.check_message(np.concatenate([b, np.zeros(56, dtype=np.uint8)]))
    assert (kind, df, bits_to_int(bb[8:32]), bits_to_int(bb[5:8])) == ("df11", 11, 0x484FDE, 5)


def test_single_bit_correction_restores_the_frame():
    b = _bits("8D4840D6202CC371C32CE0576098")
    for i in (6, 40, 100, 111):
        bad = b.copy()
        bad[i] ^= 1
        kind, fixed, _ = s3.check_message(bad)
        assert kind == "corrected" and np.array_equal(fixed, b)
    bad = b.copy()
    bad[[40, 41]] ^= 1
    assert s3.check_message(bad)[0] == ""


def _ppm_case(frames, snr=20.0, seed=0, dur=0.02, amp=1.0) -> Case:
    rng = np.random.default_rng(seed)
    buf = np.zeros(int(dur * FS), dtype=np.complex64)
    t = 0.001
    for b in frames:
        x = sy.modes_ppm_waveform(FS, b) * amp
        n0 = int(t * FS)
        buf[n0: n0 + len(x)] += x
        t += 0.0015
    return Case(add_noise(buf, FS, 3e6, snr, rng), FS, 1090e6, 3e6, {}, snr)


def test_one_message_verifies_and_confirms_with_its_integrity():
    c = _ppm_case([_bits("8D4840D6202CC371C32CE0576098")])
    v = s2.VERIFIER.verify(emission(c))
    assert v.verified and v.measurements["messages"] == 1
    n = v.measurements["candidates"]
    assert v.log10_pfa == pytest.approx(math.log10(n) + s2.LOG10_Q, abs=1e-9)
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert d.ok and d.fields["icao"] == ["4840D6"] and d.fields["callsigns"] == ["KLM1023"]
    # the joint form: the CRC-24 with the verifier's term of the message it accepted, net of the preamble candidates
    assert d.search["windows"] == n and [e.log10_p for e in d.events] == [s2.LOG10_Q]
    assert d.integrity_bits == pytest.approx(24 - s2.LOG10_Q / math.log10(2) - math.log2(n))
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_integrity_counts_corrections_df11_and_the_messages_tried():
    frames = [_bits("8D4840D6202CC371C32CE0576098"), _bits("5D484FDEA248F5"), _bits("5D484FDEA248F5")]
    bad = _bits("8D40621D58C382D690C8AC2863A7")
    bad[50] ^= 1                                          # transmitted with one bit error: accepted after correction
    c = _ppm_case(frames + [bad])
    v = s2.VERIFIER.verify(emission(c))
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert d.n_ok == 4 and d.fields["corrected"] == 1 and d.fields["df_counts"] == {17: 2, 11: 2}
    n = d.search["windows"]                               # the joint form: every message accepted by the verifier
    assert [e.log10_p for e in d.events] == [s2.LOG10_Q] * 4
    lg = (math.lgamma(n + 1) - math.lgamma(5) - math.lgamma(n - 3)) / math.log(2)
    assert d.integrity_bits == pytest.approx(24 + 17 + 17 + 17 - 4 * s2.LOG10_Q / math.log10(2) - lg)


def test_one_df11_alone_is_not_ok():
    c = _ppm_case([_bits("5D484FDEA248F5")])
    v = s2.VERIFIER.verify(emission(c))
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert v.verified and d.n_ok == 1 and not d.ok and ladder(0.5, v, d)[0] == Level.VERIFIED


def test_preamble_without_ppm_data_is_not_a_message():
    """Four preamble pulses followed by a constant carrier (no pulse positions), or by nothing."""
    x = sy.modes_ppm_waveform(FS, np.zeros(0, dtype=np.uint8))
    rng = np.random.default_rng(1)
    buf = np.zeros(int(0.02 * FS), dtype=np.complex64)
    for k in range(6):
        n0 = int((0.001 + 0.002 * k) * FS)
        buf[n0: n0 + len(x)] += x
        if k % 2:
            buf[n0 + 64: n0 + 64 + 112 * 8] += 1.0
    c = Case(add_noise(buf, FS, 3e6, 25.0, rng), FS, 1090e6, 3e6, {}, 25.0)
    v = s2.VERIFIER.verify(emission(c))
    assert not v.verified and v.measurements["messages"] == 0, v.evidence


def test_per_bit_ppm_pass_rate_on_noise_is_below_the_bound():
    """The bound assumes P(a noise bit passes the PPM test | preamble candidate) <= P_BIT = 0.5; measured ~0.26."""
    n_bits = n_pass = 0
    for seed in range(12):
        fe = s2.front_end(noise_only(int(0.1 * FS), np.random.default_rng(700 + seed)), FS)
        pos, lv = s2._preamble_candidates(fe)
        if len(pos):
            _, valid = s2._ppm(fe, pos, lv)
            n_bits += valid.size
            n_pass += int(valid.sum())
        assert not any(m["accepted"] for m in s2.search(fe)[0])
    assert n_bits > 1000 and n_pass / n_bits < 0.35


def test_binomial_tail():
    assert s2.log10_binom_tail(56, 51, 0.5) == pytest.approx(math.log10(sum(math.comb(56, j) for j in range(51, 57)) / 2 ** 56))
    assert s2.LOG10_Q == s2.LOG10_Q_SHORT and s2.LOG10_Q < -10
