"""The evidence ladder's confidence rules (pipeline/confidence.py) and the integrity-bit count of a searched check."""
from __future__ import annotations

import math

import pytest

from nacw.core.types import DemodResult, Level, VerifyResult
from nacw.pipeline import confidence as C
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA, log10_pattern_pfa
from nacw.stage3_demod.base import integrity_bits


def _ver(lp):
    return VerifyResult("x", attempted=True, verified=lp is not None and lp <= VERIFY_MAX_LOG10_PFA, log10_pfa=lp)


def _dem(ok=True, bits=0.0, weak=False):
    return DemodResult("x", attempted=True, ok=ok, weak=weak, integrity_bits=bits)


def test_candidate_is_capped():
    assert C.ladder(1.0, None, None)[:2] == (Level.CANDIDATE, 0.95)
    assert C.ladder(0.7, None, None)[:2] == (Level.CANDIDATE, 0.7)
    assert C.ladder(1.0, _ver(-2.0), None)[0] == Level.CANDIDATE          # a bound above 1e-4 does not verify


def test_verified_confidence_from_the_bound():
    lvl, conf, _ = C.ladder(0.5, _ver(-4.0), None)
    assert lvl == Level.VERIFIED and 0.95 < conf < 0.97
    assert C.ladder(0.5, _ver(-6.0), None)[1] == pytest.approx(0.97)
    assert C.ladder(0.5, _ver(-30.0), None)[1] == 0.99
    assert C.ladder(0.99, _ver(-12.0), None)[1] <= 0.99
    # every verified confidence is above every candidate confidence
    assert min(C.verified_confidence(x) for x in (-4, -5, -8, -12, -40)) > C.CANDIDATE_CONF_CAP


def test_confirmed_needs_24_bits_ok_and_not_weak():
    assert C.ladder(0.5, _ver(-8.0), _dem(True, 24.0))[:2] == (Level.CONFIRMED, 1.0)
    assert C.ladder(0.5, _ver(-8.0), _dem(True, 23.9))[0] == Level.VERIFIED
    assert C.ladder(0.5, _ver(-8.0), _dem(True, 200.0, weak=True))[0] == Level.VERIFIED
    assert C.ladder(0.5, _ver(-8.0), _dem(False, 200.0))[0] == Level.VERIFIED
    assert C.CONFIRM_MIN_INTEGRITY_BITS == 24.0


def test_sync_only_and_repeated_identity_stay_verified():
    # a demodulator that rests on a sync word or an identity without a check reports 0 integrity bits
    assert C.ladder(0.5, _ver(-20.0), _dem(True, 0.0))[0] == Level.VERIFIED


def test_crc16_among_thousands_of_alignments_does_not_confirm():
    bits = integrity_bits(16, 5000)                     # one CRC-16 pass found among 5000 alignments
    assert bits == pytest.approx(16 - math.log2(5000))
    lvl, _, _ = C.ladder(0.5, None, _dem(True, bits))
    assert lvl == Level.CANDIDATE                       # 3.7 bits: not even a verification
    # two CRC-16 passes among 1000 alignments: 32 - log2 C(1000, 2) = 13.1 bits, not 22
    assert integrity_bits(32, 1000, 2) == pytest.approx(32 - math.log2(1000 * 999 / 2))
    assert C.ladder(0.5, _ver(-9.0), _dem(True, integrity_bits(32, 1000, 2)))[0] == Level.VERIFIED
    # one CRC-24 frame among 8 alignments confirms (21 bits does not; 24 - 3 = 21)
    assert C.ladder(0.5, _ver(-9.0), _dem(True, integrity_bits(24, 8)))[0] == Level.VERIFIED
    assert C.ladder(0.5, _ver(-9.0), _dem(True, integrity_bits(48, 8, 2)))[0] == Level.CONFIRMED


def test_a_weak_check_alone_can_verify():
    # 16 net bits from a passed check and no verifier: verified (2^-16 < 1e-4), not confirmed
    lvl, conf, why = C.ladder(0.5, None, _dem(True, 16.0))
    assert lvl == Level.VERIFIED and "check passed" in why


def test_pattern_bound():
    # a 32-bit pattern, 1 error, one window: 33 / 2^32
    assert log10_pattern_pfa(32, 1, 1) == pytest.approx(math.log10(33) - 32 * math.log10(2))
    # k hits: (N p)^k / k!
    lp1 = log10_pattern_pfa(32, 1, 1e6, 1)
    assert log10_pattern_pfa(32, 1, 1e6, 3) == pytest.approx(3 * lp1 - math.log10(6))
    assert log10_pattern_pfa(8, 2, 1e9) == 0.0                 # a bound above 1 says nothing
