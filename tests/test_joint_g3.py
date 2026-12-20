"""The joint form of DMR bursts and P25 phase 1 frames (phase 6B round 2): a packet's passed checks counted with the
48-bit sync the verifier located it by, the sync term once per packet and the window penalty over packets
(nacw/core/lmr_joint.py; the bounds in the docstrings of nacw/stage3_demod/waveforms/dmr.py and p25_phase1.py).

For each, on its test transmitter's case at 22 dB: (a) the demodulator's events carry the packet (the sample of the
verifier's hit), check_tries = 1 and the verifier's own per-hit term on exactly one event per packet, and
search["windows"] is the verifier's N, with or without the verifier's handoff; (b) one packet's events, restricted with
nacw.pipeline.attribution.restrict_demod, are worth the documented one-packet formula C + s - log2 N; (c) that packet
reaches 24 bits. DMR: a burst whose own checks stay below CONFIRM_BITS keeps the integrity form, and genuine syncs
around random payloads (the null the joint form does not cover) stay below 24 with that guard and would not without
it; P25: frame syncs around random dibits count nothing. P25: the whole-band figure, the formula that now replaces the
plain check sum of tests/test_wf_p25_phase1.py::test_integrity_counts_every_frame_and_block.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import lmr_joint, registry
from nacw.core.fec import p25_fec as pf
from nacw.core.types import Event
from nacw.pipeline.attribution import restrict_demod
from nacw.stage2_verify.waveforms import dmr as dmr2
from nacw.stage2_verify.waveforms import p25_phase1 as p252
from nacw.stage3_demod.base import CONFIRM_BITS, integrity_bits, integrity_from
from nacw.synth import modulators as sm
from nacw.synth.waveforms import dmr as dsy
from nacw.synth.waveforms import p25_phase1 as ptx
from nacw.synth.waveforms._base import Case, add_noise, emission

SNR = 22.0
KEY = {"dmr": "burst", "p25_phase1": "frame"}
SYNC_KIND = {"dmr": "slot type", "p25_phase1": "NID"}          # the event of a packet that carries its sync term
LOG2_10 = math.log2(10.0)


def _run(wid: str, seed: int, snr: float = SNR, handoff: bool = True):
    case = registry.synth(wid).case(np.random.default_rng(seed), snr)
    v = registry.verifier(wid).verify(emission(case))
    d = registry.demodulator(wid).demod(emission(case), v if (handoff and v.verified) else None)
    return v, d


def _packets(d, wid: str) -> dict:
    out: dict = {}
    for e in d.events:
        out.setdefault(e.stats[KEY[wid]], []).append(e)
    return out


def _verifier_terms(v) -> dict:
    """{hit sample: the verifier event's log10_p}."""
    return {int(e.stats["sample"]): e.log10_p for e in v.events}


# ------------------------------------------------------------------------------------------ (a) the events
@pytest.mark.parametrize("wid,seed", [("dmr", 0), ("dmr", 2), ("dmr", 4), ("p25_phase1", 0), ("p25_phase1", 1)])
def test_events_carry_the_packet_sync_term_and_tries(wid, seed):
    v, d = _run(wid, seed)
    assert v.verified and d.ok and d.events, d.evidence
    assert registry.demodulator(wid).joint_form
    assert d.search["windows"] == v.search["n"] and d.search["tried"] == d.n_tried
    terms = _verifier_terms(v)
    for key, evs in _packets(d, wid).items():
        assert key in terms, (key, sorted(terms))                       # every check on a located packet
        assert all(e.stats["check_tries"] == 1 for e in evs)
        lp = [e for e in evs if e.log10_p is not None]
        sync = [e for e in evs if e.kind == SYNC_KIND[wid]]
        assert lp == sync and len(lp) <= 1                              # the sync term once per packet, on that event
        if lp:
            assert lp[0].log10_p == pytest.approx(terms[key])           # the verifier's own per-hit term
    if wid == "dmr":
        assert all(e.log10_p == dmr2.HIT_LOG10_P for e in d.events if e.log10_p is not None)
    else:
        assert all(e.log10_p == pytest.approx(v.handoff["hit_log10_p"]) for e in d.events if e.log10_p is not None)
    d0 = _run(wid, seed, handoff=False)[1]                               # without the handoff: the stage-2 search's N
    assert d0.search == d.search and d0.integrity_bits == pytest.approx(d.integrity_bits)
    assert [(e.kind, e.bits, e.log10_p, e.stats) for e in d0.events] == [(e.kind, e.bits, e.log10_p, e.stats) for e in d.events]


# ------------------------------------------------------------------------------------------ (b), (c) one packet
def _one(d, evs):
    r = restrict_demod(d, evs, "one packet")
    c = sum(e.bits for e in evs)
    s = -next(e.log10_p for e in evs if e.log10_p is not None) * LOG2_10
    return r, c, s


@pytest.mark.parametrize("seed,kind", [(0, "CSBK"), (2, "voice LC header"), (4, "voice LC header")])
def test_dmr_one_burst_is_its_checks_plus_its_sync_net_of_the_windows(seed, kind):
    """One burst with a block check: C + 23.95 - log2 N (CSBK of a repeater: 31 + 23.95 - log2 22000 = 40.5), >= 24."""
    v, d = _run("dmr", seed)
    n = d.search["windows"]
    bursts = [evs for evs in _packets(d, "dmr").values() if any(e.kind == kind for e in evs)]
    assert bursts
    for evs in bursts:
        r, c, s = _one(d, evs)
        assert s == pytest.approx(23.95, abs=0.01) and c >= CONFIRM_BITS
        assert r.integrity_bits == pytest.approx(c + s - math.log2(n), abs=1e-9)
        assert r.integrity_bits >= 24 and r.ok
        if seed == 0 and len(evs) == 3:                                 # TACT + slot type + CSBK, the docstring's figure
            assert c == 31.0 and r.integrity_bits == pytest.approx(40.5, abs=0.2)


def test_dmr_burst_below_24_check_bits_keeps_the_integrity_form():
    """An idle burst (slot type 12 + TACT 3): no sync term, its checks net of every check tried, as before."""
    v, d = _run("dmr", 0)
    idle = [evs for evs in _packets(d, "dmr").values() if sorted(e.kind for e in evs) == ["TACT", "slot type"]]
    assert idle
    for evs in idle:
        r = restrict_demod(d, evs, "one burst")
        assert r.integrity_bits == pytest.approx(integrity_from([e.bits for e in evs], d.search["tried"]))
        assert r.integrity_bits < 16 and not r.ok


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_p25_one_frame_is_its_checks_plus_its_sync_net_of_the_windows(seed):
    """One frame: C + s - log2 N (a clean NID alone: 48 + 27.0 - 14.5 = 60.5 on the voice case), >= 24."""
    v, d = _run("p25_phase1", seed)
    n = d.search["windows"]
    frames = list(_packets(d, "p25_phase1").values())
    assert frames
    for evs in frames:
        r, c, s = _one(d, evs)
        assert 25.0 <= s <= 29.31                                        # 29.3 at q, r <= 1/2; q a little above here
        assert r.integrity_bits == pytest.approx(c + s - math.log2(n), abs=1e-9)
        assert r.integrity_bits >= 24 and r.ok
    nid_only = [evs for evs in frames if len(evs) == 1]
    if seed == 0:
        assert nid_only and _one(d, nid_only[0])[0].integrity_bits == pytest.approx(60.5, abs=0.3)


def test_p25_whole_band_counts_every_frame_and_block_with_its_sync():
    """tests/test_wf_p25_phase1.py::test_integrity_counts_every_frame_and_block in the joint form: every frame passes
    its NID and every block / RS word tried, and the band is worth the check sum plus one sync term per frame net of
    log2 C(N, frames)."""
    v, d = _run("p25_phase1", 101, snr=30.0)
    du = d.fields["duids"]
    checks = (48.0 * d.fields["nid_ok"] + 16.0 * d.fields.get("tsbk_ok", 0) + 96.0 * du.get("HDU", 0) + 48.0 * du.get("LDU2", 0)
              + 72.0 * (du.get("LDU1", 0) + du.get("TDULC", 0)))
    k, n, s = d.fields["nid_ok"], v.search["n"], -v.handoff["hit_log10_p"] * LOG2_10
    assert d.n_ok == d.n_tried and len(_packets(d, "p25_phase1")) == k
    assert d.integrity_bits == pytest.approx(integrity_bits(checks + k * s, n, k))
    assert d.integrity_bits > checks


# ------------------------------------------------------------------------------------------ genuine syncs, random content
def _dmr_sync_only(seed: int):
    """0.45 s of a base station's bursts with genuine syncs and random payloads (the scenes' dmr_burst_symbols)."""
    rng = np.random.default_rng(1000 + seed)
    fs = 48e3
    buf = np.zeros(int(0.45 * fs), dtype=np.complex64)
    for k in range(14):
        x = sm.cpm(dsy.dmr_burst_symbols("BS_voice" if k % 2 == 0 else "BS_data", rng), 4800.0, fs, 0.81, None, 4)
        n0 = int((0.002 + 0.030 * k) * fs)
        buf[n0: n0 + int(0.0275 * fs)] = x[: int(0.0275 * fs)]
    em = emission(Case(add_noise(buf, fs, 12.5e3, 25.0, rng), fs, dsy.SYNTH.fc_hz, 12.5e3, {}, 25.0))
    v = dmr2.VERIFIER.verify(em)
    return v, registry.demodulator("dmr").demod(em, v)


def test_dmr_syncs_around_random_payloads_never_reach_24_bits():
    """The guard of lmr_joint's min_check_bits: with every burst's sync term (min_check_bits 0) a record of genuine
    syncs around random payloads would confirm (a slot type passes a third of random words); with CONFIRM_BITS no
    burst carries its sync term, the band and every burst stay below 24 and the band is not ok."""
    dem = registry.demodulator("dmr")
    unguarded = 0.0
    for seed in range(8):
        v, d = _dmr_sync_only(seed)
        assert v.verified and len(v.handoff["hits"]) >= 10
        assert d.integrity_bits < 24 and not d.ok
        for evs in _packets(d, "dmr").values():
            assert dem.check_events(evs, d.search)[0] < 24
        unguarded = max(unguarded, lmr_joint.packet_joint_bits(d.events, d.search, "burst", 0.0))
    assert unguarded >= 24                                               # what the threshold prevents


def test_p25_frame_syncs_around_random_dibits_never_reach_24_bits():
    """Frame syncs each followed by random dibits: no NID passes (2^-21.7 each), no event, nothing counted."""
    for seed in range(8):
        rng = np.random.default_rng(2000 + seed)
        sym = np.concatenate([np.concatenate([p252.FS_SYMBOLS, pf.DIBIT_LEVEL[rng.integers(0, 4, 400)]]) for _ in range(8)])
        x = np.concatenate([np.zeros(2000, np.complex64), ptx.c4fm(sym), np.zeros(2000, np.complex64)])
        em = emission(Case(add_noise(x, 48e3, 12.5e3, 25.0, rng), 48e3, 851.0125e6, 12.5e3))
        v = p252.VERIFIER.verify(em)
        d = registry.demodulator("p25_phase1").demod(em, v if v.verified else None)
        assert v.measurements["frame_syncs"] >= 7
        assert not d.ok and d.integrity_bits < 24 and not d.events


# ------------------------------------------------------------------------------------------ the helper, by hand
def _ev(key, bits, lp=None):
    return Event(0.0, 1.0, 0.0, 1.0, kind="x", bits=bits, log10_p=lp, stats={"p": key, "check_tries": 1})


def test_lmr_joint_counts_packets_not_checks():
    s = 24.0                                                             # a sync term of 24 bits
    lp = -s / LOG2_10
    a = [_ev(1, 12.0, lp), _ev(1, 16.0), _ev(1, 3.0)]                    # one packet, three checks: 31 + 24
    b = [_ev(2, 12.0, lp), _ev(2, 24.0)]                                 # another: 36 + 24
    search = {"windows": 2 ** 15, "tried": 40}
    assert lmr_joint.packet_joint_bits(a, search, "p") == pytest.approx(31 + s - 15)
    assert lmr_joint.packet_joint_bits(a + b, search, "p") == pytest.approx(31 + 36 + 2 * s - math.log2(math.comb(2 ** 15, 2)))
    # below the threshold the packet's checks keep the integrity form, added to the joint part
    idle = [_ev(3, 12.0, lp), _ev(3, 3.0)]
    got = lmr_joint.packet_joint_bits(a + idle, search, "p", CONFIRM_BITS)
    assert got == pytest.approx((31 + s - 15) + integrity_from([12.0, 3.0], 40))
    assert lmr_joint.packet_joint_bits(idle, search, "p", CONFIRM_BITS) == pytest.approx(integrity_from([12.0, 3.0], 40))
    # a second event with a sync term on the same packet does not add a second term
    twice = [_ev(1, 12.0, lp), _ev(1, 16.0, lp)]
    assert lmr_joint.packet_joint_bits(twice, search, "p") == pytest.approx(28 + s - 15)
    assert lmr_joint.packet_joint_bits([], search, "p") == 0.0
