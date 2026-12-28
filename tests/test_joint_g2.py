"""The joint form (phase 6B round 2, stage3_demod.base.joint_from) for Mode S / ADS-B 1090ES, POCSAG and FLEX.

On each waveform's test transmitter case at 22 dB: (a) the demodulator's events carry the sync term (log10_p) and
stats["check_tries"] its module docstring states; (b) the bits of one event, and of one packet, restricted with
pipeline.attribution.restrict_demod, equal the documented formula; (c) one packet reaches 24 bits where the docstring
says it does. POCSAG and FLEX check several words per located packet (a batch, a frame): the sync term is counted once
per packet and the window penalty counts packets (core.joint_packets). Round 3, the floor (stage3_demod.base,
JOINT_MIN_CHECK_BITS = 16): a packet's sync term is credited only when its own checks net of their hypotheses reach 16
bits; below, its words count alone net of log2 C(tried, n) over the whole search. One POCSAG codeword (7.0) or two
(15.1), and a FLEX FIW alone (15 - log2 n_f) stay below; three POCSAG codewords, a FIW and one more word of its frame,
and every Mode S parity (24 / 17) pass it. EAS / SAME is not converted (its message rule already gives one decoded
header ~157 bits; see the report of the conversion).

    python -m pytest tests/test_joint_g2.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.joint_packets import joint_packets, packet_bits
from nacw.core.types import Event, Level
from nacw.pipeline.attribution import restrict_demod
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.stage2_verify.base import log10_pattern_p
from nacw.stage2_verify.waveforms import flex as flex2
from nacw.stage2_verify.waveforms import mode_s_adsb_1090 as ms2
from nacw.stage2_verify.waveforms import pocsag as pg2
from nacw.core.joint_packets import packet_check_bits
from nacw.stage3_demod.base import JOINT_MIN_CHECK_BITS, integrity_from
from nacw.stage3_demod.waveforms import pocsag as pg3

from tests._stages import run_stages

L2 = math.log2(10.0)
SNR = 22.0


def _run(wid: str):
    case = registry.synth(wid).case(np.random.default_rng(5150 + sum(map(ord, wid))), SNR)
    v, d, lvl, _ = run_stages(wid, case)
    assert v.verified and d is not None and d.ok and lvl == Level.CONFIRMED, (wid, v.evidence, d and d.evidence)
    dem = registry.demodulator(wid)
    assert dem.joint_form
    assert dem.check_events(d.events, d.search)[0] == pytest.approx(d.integrity_bits, abs=1e-9)
    return v, d


def _lg2c(n: int, k: int) -> float:
    return math.log2(math.comb(int(n), int(k)))


# ------------------------------------------------------------------------------------------------ Mode S / 1090ES
def test_mode_s_events_carry_the_verifiers_term():
    v, d = _run("mode_s_adsb_1090")
    assert d.search["windows"] == v.search["n"] == v.measurements["candidates"]
    starts = {round(e.t0, 9) for e in v.events}                  # the messages the verifier accepted
    for e in d.events:
        assert e.stats["check_tries"] == 1 and e.bits in (24.0, 17.0)
        if round(e.t0, 9) in starts:
            assert e.log10_p == ms2.LOG10_Q
        else:
            assert e.log10_p is None
    assert any(e.log10_p is not None for e in d.events)


def test_mode_s_one_message_is_worth_its_preamble_and_crc():
    v, d = _run("mode_s_adsb_1090")
    n = d.search["windows"]
    e = next(e for e in d.events if e.stats["df"] in (17, 18) and e.bits == 24.0 and e.log10_p is not None)
    r = restrict_demod(d, [e], "box")
    want = 24.0 - ms2.LOG10_Q * L2 - math.log2(n)               # 58.0 - log2 N (docstring)
    assert r.integrity_bits == pytest.approx(want, abs=1e-9)
    assert r.ok and r.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS
    assert integrity_from([24.0], d.search["tried"]) < CONFIRM_MIN_INTEGRITY_BITS     # the integrity form: not alone
    assert ladder(0.5, v, r)[0] == Level.CONFIRMED
    e11 = next((e for e in d.events if e.stats["df"] == 11 and e.log10_p is not None), None)
    if e11 is not None:                                          # one DF11: 17 + 34 - log2 N bits, still not ok
        r11 = restrict_demod(d, [e11], "box")
        assert r11.integrity_bits == pytest.approx(17.0 - ms2.LOG10_Q * L2 - math.log2(n), abs=1e-9) and not r11.ok


def test_mode_s_messages_count_once_each_against_the_candidates():
    _, d = _run("mode_s_adsb_1090")
    ev = [e for e in d.events if e.log10_p is not None][:5]
    k, n = len(ev), d.search["windows"]
    want = sum(e.bits for e in ev) - k * ms2.LOG10_Q * L2 - _lg2c(n, k)
    assert restrict_demod(d, ev, "box").integrity_bits == pytest.approx(want, abs=1e-9)


# ------------------------------------------------------------------------------------------------ POCSAG
def _batches(d) -> dict:
    out: dict = {}
    for e in d.events:
        out.setdefault(e.group, []).append(e)
    return out


def test_pocsag_one_sync_term_per_batch():
    _, d = _run("pocsag")
    by = _batches(d)
    assert by and d.search["windows"] > 1000
    for es in by.values():
        synced = [e for e in es if e.log10_p is not None]
        assert len(synced) == 1 and synced[0] is es[0]          # on the batch's first passing codeword only
        want = pg3.ANCHOR_LOG10_P if es[0].stats["sync"] == "anchor" else pg3.FOLLOW_LOG10_P
        assert synced[0].log10_p == want
        assert {e.stats["check_tries"] for e in es} == {16} and all(e.bits == 11.0 for e in es)
    assert pg3.ANCHOR_LOG10_P == log10_pattern_p(32, pg2.SYNC_MAX_ERR)
    assert -pg3.ANCHOR_LOG10_P * L2 == pytest.approx(22.95, abs=0.01)


def _different(events):
    """Equal codewords once, as check_events counts them."""
    from nacw.core.events import distinct_checks
    return distinct_checks(events, lambda e: e.group)


def test_pocsag_one_codeword_one_batch_and_parts_of_it():
    _, d = _run("pocsag")
    n = d.search["windows"]
    tried = d.search["tried"]
    es = _different(next(iter(_batches(d).values())))
    m = 16                                                       # the codewords read, copies included
    assert len(es) >= 4
    a = -es[0].log10_p * L2
    one = restrict_demod(d, [es[0]], "box")                      # the codeword carrying the sync: 11 - log2 m < floor
    assert packet_check_bits([es[0]]) == pytest.approx(11.0 - math.log2(m)) and 11.0 - math.log2(m) < JOINT_MIN_CHECK_BITS
    assert one.integrity_bits == pytest.approx(integrity_from([11.0], tried), abs=1e-9)   # its word alone 
    assert not one.ok                                            # two codewords needed
    whole = restrict_demod(d, es, "box")                         # ONE packet: 11 j - log2 C(m, j) + a - log2 N
    j = len(es)
    assert whole.integrity_bits == pytest.approx(11.0 * j - _lg2c(m, j) + a - math.log2(n), abs=1e-9)
    assert whole.ok and whole.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS
    three, two = restrict_demod(d, es[:3], "box"), restrict_demod(d, es[:2], "box")
    assert packet_check_bits(es[:3]) >= JOINT_MIN_CHECK_BITS > packet_check_bits(es[:2])
    assert three.integrity_bits == pytest.approx(33.0 - _lg2c(m, 3) + a - math.log2(n), abs=1e-9)
    assert two.integrity_bits == pytest.approx(integrity_from([11.0, 11.0], tried), abs=1e-9)    
    assert three.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS > two.integrity_bits
    rest = restrict_demod(d, es[1:4], "box")                     # without the sync-carrying codeword: the words alone
    assert rest.integrity_bits == pytest.approx(integrity_from([11.0] * 3, tried), abs=1e-9)


def test_pocsag_window_penalty_counts_batches_not_codewords():
    _, d = _run("pocsag")
    n = d.search["windows"]
    by: dict = {}
    for e in _different(d.events):
        by.setdefault(e.group, []).append(e)
    assert all(packet_check_bits(es) >= JOINT_MIN_CHECK_BITS for es in by.values())     # full batches: all credited
    total = sum(packet_bits(es) for es in by.values())
    assert d.integrity_bits == pytest.approx(total - _lg2c(n, len(by)), abs=1e-9)
    assert len(d.events) > len(by)


# ------------------------------------------------------------------------------------------------ FLEX
def test_flex_one_sync_term_per_frame():
    v, d = _run("flex")
    assert d.search["windows"] == v.search["n"]
    by = _batches(d)
    assert by
    for fi, es in by.items():
        f = d.fields["frames"][fi]
        synced = [e for e in es if e.log10_p is not None]
        assert len(synced) == 1 and synced[0] is es[0] and synced[0].log10_p == flex2.HIT_LOG10_P
        if f["fiw_ok"]:
            assert es[0].kind == "FIW" and es[0].bits == 15.0
        assert {e.stats["check_tries"] for e in es} == {f["words_tried"] + (1 if "fiw_bch_ok" in f else 0)}
    assert -flex2.HIT_LOG10_P * L2 == pytest.approx(34.37, abs=0.01)


def test_flex_fiw_alone_stays_below_the_floor_one_more_word_confirms():
    v, d = _run("flex")
    n, tried = d.search["windows"], d.search["tried"]
    es = _batches(d)[0]
    fiw = es[0]
    assert fiw.kind == "FIW" and len(es) > 1
    n_f = fiw.stats["check_tries"]
    r = restrict_demod(d, [fiw], "box")                          # 15 - log2 n_f < 16: no sync term, the integrity form
    assert packet_check_bits([fiw]) < JOINT_MIN_CHECK_BITS
    assert r.integrity_bits == pytest.approx(integrity_from([15.0], tried), abs=1e-9)    # 11.8 at 9 words tried
    assert r.integrity_bits < CONFIRM_MIN_INTEGRITY_BITS and ladder(0.5, v, r)[0] == Level.VERIFIED
    two = restrict_demod(d, es[:2], "box")                       # the FIW and one more word of its frame pass the floor
    c2 = es[0].bits + es[1].bits - _lg2c(n_f, 2)
    assert c2 >= JOINT_MIN_CHECK_BITS
    assert two.integrity_bits == pytest.approx(c2 - flex2.HIT_LOG10_P * L2 - math.log2(n), abs=1e-9)   # 42.0 (n_f 9)
    assert two.ok and ladder(0.5, v, two)[0] == Level.CONFIRMED
    whole = restrict_demod(d, es, "box")                         # ONE frame: sum c - log2 C(n_f, j) + 34.37 - log2 N
    want = sum(e.bits for e in es) - _lg2c(n_f, len(es)) - flex2.HIT_LOG10_P * L2 - math.log2(n)
    assert whole.integrity_bits == pytest.approx(want, abs=1e-9)
    w = restrict_demod(d, [es[-1]], "box")                       # a block word without the frame's sync-carrying FIW
    assert w.integrity_bits == pytest.approx(integrity_from([es[-1].bits], tried), abs=1e-9)
    assert not w.ok


# ------------------------------------------------------------------------------------------------ without a handoff
@pytest.mark.parametrize("wid", ["mode_s_adsb_1090", "pocsag", "flex"])
def test_without_a_handoff_the_windows_come_from_the_own_search(wid):
    """Without the verifier's result the demodulator runs the stage-2 search itself: the same N, the same events and
    figure on the test transmitter's case."""
    from nacw.synth.waveforms._base import emission
    case = registry.synth(wid).case(np.random.default_rng(5150 + sum(map(ord, wid))), SNR)
    v, d, _, _ = run_stages(wid, case)
    d0 = registry.demodulator(wid).demod(emission(case), None)
    assert d0.search["windows"] == d.search["windows"] == v.search["n"]
    assert [(e.log10_p, e.stats.get("check_tries"), e.group) for e in d0.events] == \
        [(e.log10_p, e.stats.get("check_tries"), e.group) for e in d.events]
    assert d0.integrity_bits == pytest.approx(d.integrity_bits, abs=1e-9)


# ------------------------------------------------------------------------------------------------ the helper
def _ev(group, bits=11.0, lp=None, n=16):
    return Event(0.0, 1.0, 0.0, 1.0, "codeword", log10_p=lp, bits=bits, group=group, stats={"check_tries": n})


def test_joint_packets_per_packet_and_window_penalty():
    lp = -6.9
    a = [_ev(0, lp=lp)] + [_ev(0) for _ in range(4)]
    b = [_ev(1, lp=lp - 1.0, n=8), _ev(1, n=8)]
    n = 10_000
    pa = 55.0 - _lg2c(16, 5) - lp * L2
    pb = 22.0 - _lg2c(8, 2) - (lp - 1.0) * L2
    assert packet_bits(a) == pytest.approx(pa) and packet_bits(b) == pytest.approx(pb)
    assert packet_check_bits(a) >= JOINT_MIN_CHECK_BITS and packet_check_bits(b) >= JOINT_MIN_CHECK_BITS  # 42.9 / 17.2
    assert joint_packets(a + b, n, 64) == pytest.approx(pa + pb - _lg2c(n, 2))
    assert joint_packets(a[1:], n, 64) == pytest.approx(integrity_from([11.0] * 4, 64))   # no sync term: the words alone
    assert joint_packets([], n) == 0.0
    loose = [Event(0.0, 1.0, 0.0, 1.0, bits=11.0), Event(0.0, 1.0, 0.0, 1.0, bits=11.0)]           # no group, no sync
    assert joint_packets(loose, n, 64) == pytest.approx(integrity_from([11.0, 11.0], 64))
    # below the floor: packet b with one codeword (11 - log2 8 = 8) loses its sync term; a keeps it; the two parts add
    b1 = [_ev(1, lp=lp - 1.0, n=8)]
    assert joint_packets(a + b1, n, 64) == pytest.approx(pa - math.log2(n) + integrity_from([11.0], 64))
    assert joint_packets(a + b1, n, 64, min_check_bits=8.0) == pytest.approx(pa + (11.0 - 3.0 - (lp - 1.0) * L2) - _lg2c(n, 2))
    # one event per packet with check_tries = n: exactly the base joint form, floor included
    from nacw.stage3_demod.base import joint_from
    single = [_ev(0, lp=lp), _ev(1, lp=lp)]                      # 11 - 4 = 7 each: below the floor
    assert joint_packets(single, n, 64) == pytest.approx(joint_from(single, n, 64))
    assert joint_packets(single, n, 64) == pytest.approx(integrity_from([11.0] * 2, 64))
    strong = [_ev(0, bits=24.0, lp=lp, n=3), _ev(1, bits=24.0, lp=lp, n=3)]
    assert joint_packets(strong, n, 64) == pytest.approx(joint_from(strong, n, 64))
