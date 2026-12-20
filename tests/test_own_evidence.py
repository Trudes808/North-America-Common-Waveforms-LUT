"""Own evidence labels, band evidence annotates (phase 5F): the event contract, the attribution of a cached whole-band
result to one track, and the file-mode ladder (budget, in-band and coexist columns), on stub results.

  * Support / owns: a packet inside a region is own, one on the next channel or at another time is not, a packet the
    detector clipped by a row still counts, a packet in a frame the detector never analysed is nobody's own, an
    always-on track owns its whole band, a window event needs WINDOW_FRACTION of its analysed part covered;
  * attribute: the bound and the integrity bits of the own subset come from the same code with the whole search's
    penalty (never better than the search allows), own == all returns the cached objects unchanged, the in-band rest
    gets its own level;
  * apply_ladder: the defaults (the live loop, the splitter) are today's ladder; support= labels from own evidence and
    lists the rest in `in_band`; a skipped waveform does not use a try when skips_use_tries=False; coexist=True tries
    the record's coexisting waveforms after the track settles, outside the budget, without changing the label.
"""
from __future__ import annotations

import math

import numpy as np
from types import SimpleNamespace

import pytest

from nacw.core.tracks import Region, Track
from nacw.core.types import Classification, DemodResult, Event, Level, VerifyResult
from nacw.pipeline import attribution as at
from nacw.pipeline import cascade
from nacw.stage1_lut.band_score import Match
from nacw.stage1_lut.decide import Match2
from nacw.stage2_verify.base import log10_pattern_pfa, poisson_bound
from nacw.stage3_demod.base import integrity_bits, integrity_from

ROW, BIN, FRAME = 50e-6, 100e3, 0.0256           # detector geometry of the stubs: 512 rows of 50 us per frame


def _reg(t0, dur, lo, hi, frame=None):
    return Region("cap", lo, hi, t0, dur, int(t0 // FRAME) if frame is None else frame, 100e6, 2.44e9, BIN, ROW, FRAME)


def _track(regs, tid=0):
    t = Track(tid, list(regs))
    t.f_lo, t.f_hi = min(r.f_lo for r in regs), max(r.f_hi for r in regs)
    t.fc, t.bw = 0.5 * (t.f_lo + t.f_hi), t.f_hi - t.f_lo
    return t


OBS = [(k * FRAME, (k + 1) * FRAME) for k in (0, 2, 4, 6)]          # the detector analysed every second frame
CH37 = (2401.5e6, 2402.5e6)


def _pk(t0, dur=376e-6, band=CH37, **kw):
    return Event(t0, t0 + dur, band[0], band[1], kind="packet", **kw)


# ----------------------------------------------------------------------------------------------- the bound helpers
def test_poisson_bound_is_the_pattern_bound_for_equal_terms():
    p = math.log10(2 * 821 / 2 ** 40)
    for n, k in ((1e5, 1), (3e6, 4), (20, 2)):
        assert poisson_bound([p] * k, n) == pytest.approx(log10_pattern_pfa(40, 2, n, k, n_patterns=2))
    assert poisson_bound([], 100) is None and poisson_bound([0.0], 1e9) == 0.0                 # capped at 0


def test_integrity_form_is_net_of_the_whole_search():
    assert integrity_from([24.0, 24.0], 1000) == pytest.approx(integrity_bits(48.0, 1000, 2))
    assert integrity_from([], 10) == 0.0
    assert integrity_from([24.0], 1) == 24.0


# ----------------------------------------------------------------------------------------------- support and ownership
def test_packet_inside_its_region_is_own_and_the_neighbours_are_not():
    sup = at.Support.of(_track([_reg(0.0101, 0.0004, *CH37)]), OBS)
    assert sup.owns(_pk(0.0101))
    assert not sup.owns(_pk(0.0101, band=(2402.5e6, 2403.5e6)))                   # the BR/EDR hop channel next door
    assert not sup.owns(_pk(0.0121))                                              # same channel, 2 ms later
    assert not sup.owns(_pk(0.0105))                                              # overlaps the box by a quarter only
    assert sup.pad_t == pytest.approx(ROW) and sup.pad_f == pytest.approx(BIN)


def test_packet_clipped_by_one_row_still_counts_two_rows_do_not():
    reg = _reg(0.0101 + ROW, 0.0004 - 2 * ROW, *CH37)                             # the detector cut a row at each end
    sup = at.Support.of(_track([reg]), OBS)
    assert sup.owns(_pk(0.0101, 0.0004))
    reg2 = _reg(0.0101 + 2 * ROW, 0.0004 - 4 * ROW, *CH37)
    assert not at.Support.of(_track([reg2]), OBS).owns(_pk(0.0101, 0.0004))


def test_packet_the_detector_never_looked_at_is_nobodys():
    sup = at.Support.of(_track([_reg(0.0101, 0.0004, *CH37)]), OBS)
    assert not sup.owns(_pk(FRAME + 0.0101))                                      # frame 1 was not analysed
    # a packet crossing into an unanalysed frame: only its analysed part has to be covered
    edge = _reg(2 * FRAME, 0.0002, *CH37)                                         # the detector saw it from frame 2 on
    assert at.Support.of(_track([edge]), OBS).owns(_pk(2 * FRAME - 0.0002, 0.0004))


def test_coverage_always_on_and_window_events():
    whole = [_reg(k * FRAME, FRAME, 2401e6, 2403e6) for k in (0, 2, 4, 6)]
    sup = at.Support.of(_track(whole), OBS)
    assert sup.coverage == pytest.approx(1.0) and sup.always_on
    assert sup.owns(_pk(FRAME + 0.001))                                           # an always-on track owns its whole band
    assert not sup.owns(_pk(FRAME + 0.001, band=(2405e6, 2406e6)))
    win = Event(0.0, 8 * FRAME, 2401e6, 2403e6, kind="window", window=True)
    assert sup.owns(win)
    half = at.Support.of(_track([_reg(k * FRAME, FRAME, 2401e6, 2403e6) for k in (0, 2)]), OBS)
    assert half.coverage == pytest.approx(0.5) and half.owns(win)                 # exactly WINDOW_FRACTION
    third = at.Support.of(_track([_reg(0.0, FRAME, 2401e6, 2403e6)]), OBS)
    assert not third.owns(win) and not third.always_on
    assert not sup.owns(Event(0.0, 8 * FRAME, 2410e6, 2412e6, kind="window", window=True))   # another channel


def test_frequency_overlap_is_relative_to_the_narrower_band():
    assert at.freq_overlaps(2401.5e6, 2402.5e6, 2392e6, 2412e6)                  # a narrow packet inside a wide box
    assert at.freq_overlaps(2392e6, 2412e6, 2401.5e6, 2402.5e6)                  # a wide PPDU over a narrow box
    assert not at.freq_overlaps(2401.5e6, 2402.5e6, 2402.4e6, 2403.6e6)


# ----------------------------------------------------------------------------------------------- attribute
P_BLE = math.log10(2 * 821 / 2 ** 40)


def _ble_result(times, n=2e6):
    evs = [_pk(t, log10_p=P_BLE) for t in times]
    v = VerifyResult("stub_ble", attempted=True, verified=True, log10_pfa=poisson_bound([e.log10_p for e in evs], n),
                     evidence=f"{len(evs)} packets", events=evs, search={"n": n})
    d = DemodResult("stub_ble", attempted=True, ok=True, n_ok=len(evs), n_tried=3 * len(evs),
                    integrity_bits=integrity_from([24.0] * len(evs), 3 * len(evs)), evidence="crc",
                    events=[_pk(t, bits=24.0) for t in times], search={"tried": 3 * len(evs)})
    return v, d


def test_attribute_recomputes_the_bound_with_the_whole_search():
    times = [0.0101, 0.0201, 2 * FRAME + 0.005, 4 * FRAME + 0.005, 6 * FRAME + 0.005]
    v, d = _ble_result(times)
    sup = at.Support.of(_track([_reg(0.0101, 0.0004, *CH37), _reg(0.0201, 0.0004, *CH37)]), OBS)
    a = at.attribute(sup, v, d)
    assert not a.unchanged and a.n_own == 4 and a.n_all == 10
    assert a.v.log10_pfa == pytest.approx(poisson_bound([P_BLE] * 2, 2e6))      # N of the whole search
    assert a.v.log10_pfa > v.log10_pfa and a.v.verified
    assert a.d.integrity_bits == pytest.approx(integrity_bits(48.0, 15, 2)) and a.d.ok and a.d.n_ok == 2
    assert a.band_level == Level.CONFIRMED                                        # three packets elsewhere: confirmed in band
    assert v.events is not a.v.events and len(v.events) == 5                     # the cached result is not touched
    assert a.v.evidence.startswith("own regions: 2 of 5 packets")


def test_attribute_returns_the_cached_objects_when_everything_is_own():
    v, d = _ble_result([0.0101, 0.0201])
    sup = at.Support.of(_track([_reg(0.0101, 0.0004, *CH37), _reg(0.0201, 0.0004, *CH37)]), OBS)
    a = at.attribute(sup, v, d)
    assert a.unchanged and a.v is v and a.d is d and a.band_level == Level.DETECTED


def test_nothing_own_leaves_the_track_where_stage_1_put_it():
    v, d = _ble_result([0.0101, 0.0201, 2 * FRAME + 0.005])
    sup = at.Support.of(_track([_reg(4 * FRAME + 0.001, 0.0004, 2410e6, 2411e6)]), OBS)
    a = at.attribute(sup, v, d)
    assert not a.v.verified and a.v.log10_pfa is None and not a.d.ok and a.d.integrity_bits == 0.0
    assert a.d.payload.value == "not_attempted" and a.band_level == Level.CONFIRMED


# ----------------------------------------------------------------------------------------------- the ladder in file mode
STRONG = {"measured": True, "mod": {"snr_db": 20.0}}
CAP = SimpleNamespace(rate=100e6)


def _m2(eid, conf, waveforms=(), coexist=()):
    e = {"id": eid, "label": eid.upper(), "tier": "A", "catch_all": False, "waveforms": list(waveforms), "coexist": list(coexist)}
    return Match2(e, Match(e, conf, set(), [], True), conf, 1.0, 0.0, [], [])


def _skip(w):
    return VerifyResult(w, attempted=False, evidence="skipped (box centre not on a channel of this waveform)")


@pytest.fixture
def stub(monkeypatch):
    state = {"table": {}, "calls": []}

    def run_stages(w, em, cand=None):
        state["calls"].append(w)
        return state["table"][w]
    monkeypatch.setattr(cascade, "run_stages", run_stages)
    monkeypatch.setattr(cascade, "protocols_for_entry", lambda eid, e=None: list((e or {}).get("waveforms", [])))
    monkeypatch.setattr(cascade, "_fixed_channel", lambda w: False)
    return state


def _track_ch37():
    return _track([_reg(0.0101, 0.0004, *CH37), _reg(0.0201, 0.0004, *CH37)])


def test_ladder_defaults_are_the_band_ladder(stub):
    v, d = _ble_result([2 * FRAME + 0.005, 4 * FRAME + 0.005])                  # none of them in the track's regions
    stub["table"] = {"wa": (v, d)}
    t = _track_ch37()
    best, cl = cascade.apply_ladder(t, STRONG, _m2("a", 0.8, ["wa"]), [_m2("a", 0.8, ["wa"])], CAP)
    assert cl.level == Level.CONFIRMED and cl.in_band == [] and cl.coexist == []
    best, cl = cascade.apply_ladder(t, STRONG, _m2("a", 0.8, ["wa"]), [_m2("a", 0.8, ["wa"])], CAP,
                                    support=at.Support.of(t, OBS))
    assert cl.level == Level.CANDIDATE and cl.label == "A" and cl.in_band == [("wa", Level.CONFIRMED)]
    assert cascade.in_band_text(cl.in_band) == "wa:confirmed"
    assert cl.as_annotation()["nacw:in_band"] == [{"waveform": "wa", "level": "confirmed"}]


def test_ladder_own_evidence_labels_and_the_rest_is_in_band(stub):
    v, d = _ble_result([0.0101, 0.0201, 2 * FRAME + 0.005])
    hop = [_pk(t, band=CH37, log10_p=-12.0) for t in (4 * FRAME + 0.005, 6 * FRAME + 0.005)]
    vb = VerifyResult("wb", attempted=True, verified=True, log10_pfa=poisson_bound([-12.0, -12.0], 1e6), evidence="hops",
                      events=hop, search={"n": 1e6})
    stub["table"] = {"wb": (vb, None), "wa": (v, d)}
    t = _track_ch37()
    m = [_m2("b", 0.9, ["wb"]), _m2("a", 0.8, ["wa"])]
    best, cl = cascade.apply_ladder(t, STRONG, m[0], m, CAP, support=at.Support.of(t, OBS))
    assert cl.label == "A" and cl.level == Level.CONFIRMED and stub["calls"] == ["wb", "wa"]
    assert cl.in_band == [("wb", Level.VERIFIED)]                                 # wa is confirmed on the track itself
    assert cl.verified_by.startswith("wa: own regions: 2 of 3 packets")


def test_skipped_waveforms_do_not_use_a_try_in_file_mode(stub):
    v, d = _ble_result([0.0101, 0.0201])
    stub["table"] = {"s1": (_skip("s1"), None), "s2": (_skip("s2"), None), "s3": (_skip("s3"), None), "wa": (v, d)}
    t = _track_ch37()
    m = [_m2("a", 0.8, ["s1", "s2", "s3", "wa"])]
    best, cl = cascade.apply_ladder(t, STRONG, m[0], m, CAP, max_protocols=2)
    assert stub["calls"] == ["s1", "s2"] and cl.level == Level.CANDIDATE          # today: skips use the tries
    stub["calls"].clear()
    best, cl = cascade.apply_ladder(t, STRONG, m[0], m, CAP, max_protocols=2, support=at.Support.of(t, OBS), skips_use_tries=False)
    assert stub["calls"] == ["s1", "s2", "s3", "wa"] and cl.level == Level.CONFIRMED
    assert [w for w, _ in cl.attempts] == ["s1", "s2", "s3", "wa"]


def test_budget_counts_waveforms_run(stub):
    fail = VerifyResult("x", attempted=True, verified=False, log10_pfa=-1.0, evidence="nothing", events=[], search={"n": 1})
    stub["table"] = {w: (fail, None) for w in ("r1", "r2", "s1", "r3", "r4", "r5")}
    stub["table"]["s1"] = (_skip("s1"), None)
    t = _track_ch37()
    m = [_m2("a", 0.8, ["r1", "r2", "s1", "r3", "r4", "r5"])]
    cascade.apply_ladder(t, STRONG, m[0], m, CAP, max_protocols=4, support=at.Support.of(t, OBS), skips_use_tries=False)
    assert stub["calls"] == ["r1", "r2", "s1", "r3", "r4"]


def test_coexisting_waveforms_are_tried_after_the_track_settles(stub):
    v, d = _ble_result([0.0101, 0.0201])
    co_v, co_d = _ble_result([0.0101])
    co_d.events[0].identity = {"pci": 208}
    stub["table"] = {"wa": (v, d), "wc": (co_v, co_d), "wx": (_ble_result([2 * FRAME + 0.005])[0], None)}
    t = _track_ch37()
    m = [_m2("a", 0.8, ["wa"], coexist=["wc", "wx"])]
    best, cl = cascade.apply_ladder(t, STRONG, m[0], m, CAP, max_protocols=1, support=at.Support.of(t, OBS),
                                    skips_use_tries=False, coexist=True)
    assert cl.label == "A" and cl.level == Level.CONFIRMED and cl.waveform_id == "wa"
    assert stub["calls"] == ["wa", "wc", "wx"]                                    # outside the budget of 1
    assert [(w, lv) for w, lv, _ in cl.coexist] == [("wc", Level.VERIFIED), ("wx", Level.CANDIDATE)]
    assert cl.coexist[0][2] == {"pci": 208}
    txt = cascade.coexist_text(cl.coexist)
    assert '"waveform":"wc"' in txt and '"pci":208' in txt
    assert cl.as_annotation()["nacw:coexist"][0] == {"waveform": "wc", "level": "verified", "identity": {"pci": 208}}


def test_coexist_needs_a_settled_track(stub):
    fail = VerifyResult("wa", attempted=True, verified=False, log10_pfa=-1.0, evidence="nothing", events=[], search={"n": 1})
    stub["table"] = {"wa": (fail, None), "wc": _ble_result([0.0101])}
    t = _track_ch37()
    m = [_m2("a", 0.8, ["wa"], coexist=["wc"])]
    best, cl = cascade.apply_ladder(t, STRONG, m[0], m, CAP, support=at.Support.of(t, OBS), skips_use_tries=False, coexist=True)
    assert cl.level == Level.CANDIDATE and cl.coexist == [] and stub["calls"] == ["wa"]


def test_classification_annotation_is_unchanged_without_the_new_fields():
    cl = Classification(label="X", level=Level.VERIFIED, confidence=0.97)
    assert "nacw:in_band" not in cl.as_annotation() and "nacw:coexist" not in cl.as_annotation()


# ----------------------------------------------------------------------------------------------- every waveform
# Every waveform with a verifier or a demodulator declares how its result relates to time (phase 5F), and its
# whole-band figures come from the same code the attribution uses on a subset: on its own test frames at 20 dB, the
# verifier's log10 Pfa is bound_events(all its events) and the demodulator's (integrity bits, ok, weak) is
# check_events(all its events); every event lies inside the cut and on the case's band.
from nacw.core import registry  # noqa: E402
from tests._stages import WAVEFORMS, run_stages  # noqa: E402

ALL_IDS = sorted(set(registry.available("verify")) | set(registry.available("demod")))


@pytest.mark.parametrize("wid", ALL_IDS)
def test_every_waveform_declares_its_evidence_form(wid):
    for obj in (registry.verifier(wid), registry.demodulator(wid)):
        if obj is not None:
            assert obj.evidence_form in ("events", "window"), f"{wid} {type(obj).__name__} declares no evidence_form"


def _check_events(r, case, what):
    dur = len(case.iq) / case.fs
    for e in r.events:
        assert -1e-3 <= e.t0 <= e.t1 <= dur + 1e-3, (what, e)
        assert e.f_hi > e.f_lo, (what, e)
        assert e.f_lo < case.fc_hz + case.bw_hz + 25e6 and e.f_hi > case.fc_hz - case.bw_hz - 25e6, (what, e, case.fc_hz)


@pytest.mark.parametrize("wid", sorted(WAVEFORMS))
def test_whole_band_figures_come_from_the_event_bound(wid):
    sy = registry.synth(wid)
    case = sy.case(np.random.default_rng(5150 + sum(map(ord, wid))), 20.0)
    v, d, lvl, _ = run_stages(wid, case)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    if v is not None and v.attempted:
        if ver.evidence_form == "events" or v.events is not None:
            assert v.events is not None, f"{wid}: the verifier lists no events"
            _check_events(v, case, "verify")
        if ver.evidence_form == "events" and v.verified:
            b = ver.bound_events(v.events, v.search)
            assert b is not None and b == pytest.approx(v.log10_pfa, abs=1e-6), (wid, b, v.log10_pfa)
    if d is not None and d.ok:
        if dem.evidence_form == "events" or d.events is not None:
            assert d.events is not None and d.events, f"{wid}: the demodulator lists no events"
            _check_events(d, case, "demod")
        if dem.evidence_form == "events":
            bits, ok, weak = dem.check_events(d.events, d.search)
            assert bits == pytest.approx(d.integrity_bits, abs=1e-6) and ok == d.ok and weak == d.weak, (wid, bits, ok, weak, d.integrity_bits, d.weak)
