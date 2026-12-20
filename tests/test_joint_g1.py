"""The joint form (phase 6B round 2, nacw/stage3_demod/base.py joint_from) for IEEE 802.15.4 O-QPSK, Itron ERT and UAT
978: a check that passed on a packet the verifier located counts with that packet's sync term, net of log2 C(N, k)
over the verifier's windows. On each waveform's test transmitter at 20 dB:

  * the demodulator's events carry the sync term (log10_p) and the hypotheses tried at the hit (stats["check_tries"])
    of its module docstring, and search["windows"] is the verifier's N, with or without the verifier's handoff;
  * one event's bits, restricted with pipeline.attribution.restrict_demod, are the documented one-packet formula
    c - log2 m - log2 p - log2 N, and the whole band is joint_from over all of them;
  * one packet reaches 24 bits where the docstring says it does (802.15.4, UAT), and does not where it says it does not
    (ERT: one packet stays weak below 24, two confirm).

DECT stays in the integrity form: its counted sync term (7.9 bits) is below its window penalty, and the test below
shows the joint figure would be lower than today's on its test record.

    python -m pytest -q tests/test_joint_g1.py
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from nacw.core import registry
from nacw.pipeline.attribution import restrict_demod
from nacw.stage2_verify.base import log10_pattern_p
from nacw.stage2_verify.waveforms import dect as dect2
from nacw.stage2_verify.waveforms import ieee802154_oqpsk as zb2
from nacw.stage2_verify.waveforms import itron_ert as ert2
from nacw.stage2_verify.waveforms import uat_978 as uat2
from nacw.stage3_demod.base import CONFIRM_BITS, joint_from
from nacw.stage3_demod.waveforms import itron_ert as ert3
from nacw.synth.waveforms._base import emission

LOG2_10 = math.log2(10.0)
CONVERTED = ("ieee802154_oqpsk", "itron_ert", "uat_978")
_RUNS: dict = {}


def _run(wid: str, handoff: bool = True):
    """(case, verify result, demod result) of the waveform's test transmitter at 20 dB (seed 1), cached."""
    key = (wid, handoff)
    if key not in _RUNS:
        case = registry.synth(wid).case(np.random.default_rng(1), 20.0)
        v = registry.verifier(wid).verify(emission(case))
        d = registry.demodulator(wid).demod(emission(case), v if handoff else None)
        _RUNS[key] = (case, v, d)
    return _RUNS[key]


def _bits_of(lp: float) -> float:
    return -lp * LOG2_10


def _windows(wid: str, v) -> int:
    """The verifier's N as its own search reports it."""
    return int(v.search["n21"] + v.search["n24"]) if wid == "itron_ert" else int(v.search["n"])


def _expected_term(wid: str, e) -> tuple[float, int]:
    """(sync term log10 p, check hypotheses m) the module docstring gives for this event."""
    if wid == "ieee802154_oqpsk":
        return zb2.HIT_LOG10_P, 1
    if wid == "itron_ert":
        return ert2.SYNC_LOG10_P[e.stats["kind"]], ert3.CHECK_TRIES[e.stats["kind"]]
    return uat2.HIT_LOG10_P, int(e.stats["check_tries"])


def test_documented_sync_terms():
    assert _bits_of(zb2.HIT_LOG10_P) == pytest.approx(62.51, abs=0.01)                 # 2 ball(319, 80) / 2^319
    assert _bits_of(ert2.SYNC_LOG10_P["SCM"]) == pytest.approx(12.14, abs=0.01)        # 2 ball(21, 2) / 2^21
    assert _bits_of(ert2.SYNC_LOG10_P["SCM+"]) == pytest.approx(14.77, abs=0.01)       # 2 ball(24, 2) / 2^24
    assert _bits_of(uat2.HIT_LOG10_P) == pytest.approx(21.07, abs=0.01)                # 4 ball(36, 3) / 2^36
    assert ert3.CHECK_TRIES == {"SCM": 1, "SCM+": 2}


@pytest.mark.parametrize("wid", CONVERTED)
def test_events_carry_the_sync_term_and_the_tries(wid):
    assert registry.demodulator(wid).joint_form
    case, v, d = _run(wid)
    assert v.verified and d.ok and d.events and len(d.events) == d.n_ok
    assert d.search["windows"] == _windows(wid, v) and d.search["tried"] == max(d.n_tried, 1)
    for e in d.events:
        lp, m = _expected_term(wid, e)
        assert e.log10_p == pytest.approx(lp) and e.stats["check_tries"] == m
    if wid == "uat_978":                             # 3 bit phases x the codes the burst holds: Basic, + Long, + uplink
        assert all(e.stats["check_tries"] in (3, 6, 9) for e in d.events)
        assert all(e.stats["check_tries"] >= 6 for e in d.events if e.bits >= 112.0)
    # the whole band is the joint form over every event, net of the verifier's windows
    assert d.integrity_bits == pytest.approx(joint_from(d.events, d.search["windows"]))


@pytest.mark.parametrize("wid", CONVERTED)
def test_without_the_handoff_the_same_windows_and_bits(wid):
    _, v, d = _run(wid)
    _, _, d0 = _run(wid, handoff=False)
    assert d0.search["windows"] == d.search["windows"] and d0.n_ok == d.n_ok
    assert d0.integrity_bits == pytest.approx(d.integrity_bits)
    # a handoff without "windows" recomputes the same N from what it holds (no second search)
    h = v.handoff
    n = ert2.row_windows(h["_bits"]) if wid == "itron_ert" else (zb2 if wid == "ieee802154_oqpsk" else uat2).search_windows(h["_front_end"])
    assert n == _windows(wid, v)


@pytest.mark.parametrize("wid", CONVERTED)
def test_one_packet_is_the_documented_formula(wid):
    _, v, d = _run(wid)
    n = d.search["windows"]
    for e in d.events[:3]:
        lp, m = _expected_term(wid, e)
        one = restrict_demod(d, [e], "one packet")
        assert one.integrity_bits == pytest.approx(e.bits - math.log2(m) + _bits_of(lp) - math.log2(n))
        assert one.ok and one.n_ok == 1


def test_one_802154_frame_confirms():
    _, v, d = _run("ieee802154_oqpsk")
    one = restrict_demod(d, d.events[:1], "one frame")
    n = d.search["windows"]
    assert one.integrity_bits == pytest.approx(78.51 - math.log2(n), abs=0.01)         # 60.6 at N = 2.4e5
    assert one.integrity_bits >= CONFIRM_BITS and one.ok and not one.weak


def test_one_uat_frame_confirms():
    _, v, d = _run("uat_978")
    for e in d.events[:3]:
        one = restrict_demod(d, [e], "one frame")
        assert one.integrity_bits >= CONFIRM_BITS and one.ok and not one.weak
    longs = [e for e in d.events if e.bits == 112.0 and e.stats["check_tries"] == 6]
    if longs:                                        # a clean Long frame: 130.48 - log2 N (117.0 at N = 11704)
        one = restrict_demod(d, longs[:1], "one frame")
        assert one.integrity_bits == pytest.approx(130.48 - math.log2(d.search["windows"]), abs=0.01)


def test_one_ert_packet_stays_weak_two_confirm():
    _, v, d = _run("itron_ert")
    assert d.n_ok >= 2
    n = d.search["windows"]
    for e in d.events[:3]:
        one = restrict_demod(d, [e], "one packet")
        doc = (28.14 if e.stats["kind"] == "SCM" else 29.77) - math.log2(n)
        assert one.integrity_bits == pytest.approx(doc, abs=0.01)
        assert one.integrity_bits < CONFIRM_BITS and one.ok and one.weak
    two = restrict_demod(d, d.events[:2], "two packets")
    assert two.integrity_bits >= CONFIRM_BITS and two.ok and not two.weak


def test_dect_stays_in_the_integrity_form():
    """DECT's counted sync (the 16-bit word within 2 errors, 2 patterns) is 7.9 bits, below log2 N: the joint figure of
    its A-fields would be lower than the integrity form's on its own test record."""
    dem = registry.demodulator("dect")
    assert not dem.joint_form
    case = registry.synth("dect").case(np.random.default_rng(1), 20.0)
    v = registry.verifier("dect").verify(emission(case))
    d = dem.demod(emission(case), v)
    assert d.ok and d.events
    p = log10_pattern_p(dect2.SYNC_WORD_BITS, dect2.SYNC_MAX_ERR) + math.log10(2)
    assert _bits_of(p) == pytest.approx(7.90, abs=0.01)
    n = int(v.search["n"])
    assert math.log2(n) > _bits_of(p)
    joint_one = 16.0 - 1.0 + _bits_of(p) - math.log2(n)
    assert joint_one < dem.check_events(d.events[:1], d.search)[0]
    ev = [replace(e, log10_p=p, stats={**e.stats, "check_tries": 2}) for e in d.events]
    assert joint_from(ev, n) < d.integrity_bits
