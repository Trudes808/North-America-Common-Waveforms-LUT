"""File mode labels every detection box (phase 6B), on stub results: pipeline.boxes.

  * each box takes the events inside it (attribution.Support of one box), with the whole search's penalty;
  * evidence of a waveform the box's own track never tried labels the box (the pool is the capture's);
  * the best waveform wins (level, the track's waveform, a ladder try before a coexisting one), the rest is `also`;
  * a box of an always-on track takes the track's label and level; a box of a bursty track without own evidence takes
    the track's label as a candidate estimate, or `signal` with estimate=False; a box of an unlabelled track stays
    `signal`;
  * identity-linked scoring (stub waveform): a box's lone packet of an identity confirmed elsewhere is re-scored
    against the known identities, never against an identity only the box itself confirms (leave the box out); the
    hooks of Bluetooth BR/EDR and LE data on their own test frames (the identity named, the documented figures);
  * the per-track count columns, the pinned summary rows, lut_boxes.csv rows and the per-region annotation.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from nacw.core import registry
from nacw.core.tracks import Region, Track
from nacw.core.types import Classification, DemodResult, Event, Level, VerifyResult
from nacw.pipeline import boxes as bx
from nacw.pipeline import cascade
from nacw.stage2_verify.base import Verifier, poisson_bound
from nacw.stage3_demod.base import CONFIRM_BITS, Demodulator, integrity_bits, integrity_from

ROW, BIN, FRAME = 50e-6, 100e3, 0.0256
OBS = [(k * FRAME, (k + 1) * FRAME) for k in (0, 2, 4, 6)]
CH = (2401.5e6, 2402.5e6)
P1 = math.log10(2 * 821 / 2 ** 40)


def _reg(t0, dur=0.0004, band=CH):
    return Region("cap", band[0], band[1], t0, dur, int(t0 // FRAME), 100e6, 2.44e9, BIN, ROW, FRAME)


def _track(regs, tid=0):
    t = Track(tid, list(regs))
    t.f_lo, t.f_hi = min(r.f_lo for r in regs), max(r.f_hi for r in regs)
    t.fc, t.bw = 0.5 * (t.f_lo + t.f_hi), t.f_hi - t.f_lo
    t.core = list(regs)
    return t


def _pk(t0, dur=376e-6, band=CH, **kw):
    return Event(t0, t0 + dur, band[0], band[1], kind="packet", **kw)


def _result(w, times, n=2e6, tried=None, band=CH, bits=24.0):
    evs = [_pk(t, band=band, log10_p=P1) for t in times]
    tried = tried if tried is not None else len(times)
    v = VerifyResult(w, attempted=True, verified=True, log10_pfa=poisson_bound([e.log10_p for e in evs], n), evidence="v",
                     events=evs, search={"n": n})
    d = DemodResult(w, attempted=True, ok=True, n_ok=len(times), n_tried=tried, integrity_bits=integrity_from([bits] * len(times), tried),
                    evidence="d", events=[_pk(t, band=band, bits=bits) for t in times], search={"tried": tried})
    return v, d


def _row(t, level="detected", label="", waveform="", entry="", conf=""):
    cl = Classification(label=label or "signal", level=Level[level.upper()], waveform_id=waveform, entry_id=entry)
    est = "signal" if level == "detected" else (label if level == "confirmed" else "~" + label)
    return {"capture": "cap", "track": t.tid, "estimate": est, "level": level, "entry": entry, "confidence": conf, "_class": cl}


E_A = {"id": "rec_a", "label": "A"}
E_B = {"id": "rec_b", "label": "B"}


def _pool(*items):
    p = bx.ResultPool()
    for w, e, (v, d), role in items:
        p.add(w, e, v, d, role)
    return p


# ----------------------------------------------------------------------------------------------- own events per box
def test_each_box_takes_the_events_inside_it_with_the_whole_search_penalty():
    t = _track([_reg(0.0101), _reg(0.0201), _reg(2 * FRAME + 0.0101)])
    v, d = _result("wa", [0.0101, 0.0201, 0.0202 + 0.0004, 4 * FRAME + 0.005], tried=40)
    pool = _pool(("wa", E_A, (v, d), "ladder"))
    out = bx.label_boxes([t], [_row(t, "confirmed", "A", "wa", "rec_a", 1.0)], pool, OBS, estimate=False)[0]
    assert [b.how for b in out] == [bx.HOW_OWN, bx.HOW_OWN, bx.HOW_NONE]
    b0 = out[0]
    assert b0.level == Level.VERIFIED and b0.waveform == "wa" and b0.n_events == 1 and b0.label == "~A"
    # one CRC-24 among the 40 checks of the whole search: 24 - log2 40 bits, below CONFIRM_BITS
    assert b0.evidence.startswith("1 own packet") and integrity_bits(24, 40, 1) < CONFIRM_BITS
    assert b0.confidence < 1.0
    assert out[2].label == "signal" and out[2].level == Level.DETECTED
    # the bound of the box's one packet is the Poisson form with N of the whole search
    sup = bx.box_support(t.regions[0], OBS)
    own = [e for e in v.events if sup.owns(e)]
    assert len(own) == 1 and poisson_bound([P1], 2e6) > v.log10_pfa


def test_a_packet_the_detector_split_is_owned_by_each_piece():
    """The detector cut one packet at a row: neither box holds it whole, their union does; both pieces own it (split
    ownership), and with split=False neither does."""
    a, b = _reg(0.0101, dur=0.0002), _reg(0.0103, dur=0.0002)
    t = _track([a, b])
    pool = _pool(("wa", E_A, _result("wa", [0.0101, 4 * FRAME + 0.005], tried=6), "ladder"))
    out = bx.label_boxes([t], [_row(t)], pool, OBS, estimate=False)[0]
    assert [(x.how, x.waveform, x.n_events, x.n_split) for x in out] == [(bx.HOW_OWN, "wa", 1, 1)] * 2
    out = bx.label_boxes([t], [_row(t)], pool, OBS, estimate=False, split=False)[0]
    assert [x.how for x in out] == [bx.HOW_NONE] * 2
    # a packet only half covered by the boxes (the detector never boxed its second half) is nobody's piece
    t2 = _track([_reg(0.0101, dur=0.0002)])
    assert bx.label_boxes([t2], [_row(t2)], pool, OBS, estimate=False)[0][0].how == bx.HOW_NONE


def test_two_checks_in_one_box_confirm_it():
    t = _track([_reg(0.0101, dur=0.0012)])
    pool = _pool(("wa", E_A, _result("wa", [0.0101, 0.0106, 4 * FRAME + 0.005], tried=6), "ladder"))
    b, = bx.label_boxes([t], [_row(t, "confirmed", "A", "wa", "rec_a", 1.0)], pool, OBS)[0]
    assert b.level == Level.CONFIRMED and b.label == "A" and b.confidence == 1.0 and b.n_events == 2


def test_a_waveform_the_track_never_tried_labels_its_box():
    """The pool is the capture's: a PPDU burst whose track stage 1 never named is labelled by the channel's search."""
    t = _track([_reg(0.0101)], tid=7)
    pool = _pool(("wb", E_B, _result("wb", [0.0101, 0.0105], tried=2), "ladder"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[7]
    assert b.waveform == "wb" and b.entry == "rec_b" and b.label == "~B" and b.how == bx.HOW_OWN


def test_the_best_waveform_wins_and_the_others_are_also():
    t = _track([_reg(0.0101, dur=0.0012)])
    conf2 = _result("wb", [0.0101, 0.0106], tried=2)           # confirmed in the box
    ver1 = _result("wa", [0.0101], tried=50)                   # verified only
    pool = _pool(("wa", E_A, ver1, "ladder"), ("wb", E_B, conf2, "ladder"))
    b, = bx.label_boxes([t], [_row(t, "verified", "A", "wa", "rec_a", 0.97)], pool, OBS)[0]
    assert b.waveform == "wb" and b.level == Level.CONFIRMED and b.also == [("wa", Level.VERIFIED)]
    # same level: the track's own waveform first, then a ladder try before a coexisting waveform
    pool = _pool(("wb", E_B, _result("wb", [0.0101], tried=50), "ladder"), ("wa", E_A, _result("wa", [0.0101], tried=50), "ladder"))
    b, = bx.label_boxes([t], [_row(t, "verified", "A", "wa", "rec_a", 0.97)], pool, OBS)[0]
    assert b.waveform == "wa" and b.also == [("wb", Level.VERIFIED)]
    pool = _pool(("wc", E_A, _result("wc", [0.0101], tried=50), "coexist"), ("wb", E_B, _result("wb", [0.0101], tried=50), "ladder"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert b.waveform == "wb"


def test_the_pool_keeps_each_result_once():
    v, d = _result("wa", [0.0101, 0.0201])
    pool = bx.ResultPool()
    pool.add("wa", E_A, v, d, "coexist")
    pool.add("wa", E_A, VerifyResult("wa", attempted=True, events=list(v.events), search=dict(v.search)),
             DemodResult("wa", attempted=True, events=list(d.events), search=dict(d.search)), "ladder")
    assert len(pool) == 1 and pool.items[0].role == "ladder"
    pool.add("wa", E_A, VerifyResult("wa", attempted=False), None)          # nothing placed: not kept
    assert len(pool) == 1


# ----------------------------------------------------------------------------------------------- boxes without own evidence
def test_always_on_track_boxes_take_its_label_and_level():
    regs = [_reg(k * FRAME, FRAME, (2401e6, 2403e6)) for k in (0, 2, 4, 6)]
    t = _track(regs)
    out = bx.label_boxes([t], [_row(t, "verified", "FM", "wf", "fm", 0.97)], bx.ResultPool(), OBS)[0]
    assert {(b.label, b.level, b.how, b.confidence) for b in out} == {("~FM", Level.VERIFIED, bx.HOW_ALWAYS_ON, 0.97)}


def test_a_narrow_land_mobile_carrier_in_a_slice_of_an_always_on_track_leaves_it_its_label(monkeypatch):
    """Wave 3C: a P25 carrier at 769.2 MHz in the merged box of an LTE downlink over 734 to 783 MHz is listed (`contains`); the box stays the downlink's. A carrier over
    a larger part of the box, or packets of another waveform, still take the box out of the track's emission."""
    from nacw.pipeline import emitters
    monkeypatch.setattr(emitters, "PEAKS", (*emitters.PEAKS, "wn"))             # a stub: the real verifiers bound their own events only
    regs = [_reg(k * FRAME, FRAME, (734e6, 783e6)) for k in (0, 2, 4, 6)]
    t = _track(regs)
    row = _row(t, "confirmed", "LTE", "wl", "lte", 1.0)

    def out(waveform, width):
        band = (769.2e6 - width / 2, 769.2e6 + width / 2)
        pool = _pool((waveform, E_B, _result(waveform, [k * FRAME + 0.001 for k in (0, 0, 2, 2, 4, 4, 6, 6)], tried=8, band=band), "ladder"))
        return bx.label_boxes([t], [row], pool, OBS)[0]
    for b in out("wn", 12.5e3):
        assert (b.label, b.level, b.how, b.waveform) == ("LTE", Level.CONFIRMED, bx.HOW_ALWAYS_ON, "wl")
        assert b.contains and b.contains[0][0] == "wn"
    assert {b.how for b in out("wn", 6e6)} == {bx.HOW_CONTAINS}
    assert {b.how for b in out("wb", 12.5e3)} == {bx.HOW_CONTAINS}


def test_bursty_track_boxes_without_evidence_are_an_estimate_or_signal():
    t = _track([_reg(0.0101), _reg(0.0201)], tid=3)
    row = _row(t, "confirmed", "A", "wa", "rec_a", 1.0)
    out = bx.label_boxes([t], [row], bx.ResultPool(), OBS, stage1_conf={3: 0.82})[3]
    assert {(b.label, b.level, b.how, b.confidence) for b in out} == {("~A", Level.CANDIDATE, bx.HOW_TRACK, 0.82)}
    out = bx.label_boxes([t], [row], bx.ResultPool(), OBS, estimate=False)[3]
    assert {(b.label, b.level, b.how) for b in out} == {("signal", Level.DETECTED, bx.HOW_NONE)}
    out = bx.label_boxes([t], [_row(t)], bx.ResultPool(), OBS)[3]                 # an unlabelled track
    assert {b.label for b in out} == {"signal"}


# ----------------------------------------------------------------------------------------------- identity-linked
class _LinkVerifier(Verifier):
    waveform_id = "wl"
    evidence_form = "events"

    def bound_linked(self, events, search, known, n_known):
        ps = [e.log10_p - 6.0 + math.log10(n_known) for e in events if e.group in known]
        return poisson_bound(ps, search.get("n", 1)) if ps else None


class _LinkDemod(Demodulator):
    """A stub that confirms an identity with two checks of it (like a LAP on two distinct packets)."""

    waveform_id = "wl"
    evidence_form = "events"
    identity_linked = True

    def check_events(self, events, search):
        by = {}
        for e in events:
            by.setdefault(e.group, []).append(e)
        best = [integrity_from([e.bits for e in es], search.get("tried", 1)) for es in by.values() if len(es) >= 2]
        return (max(best), True, False) if best else (integrity_from([e.bits for e in events], search.get("tried", 1)) if events else 0.0, False, False)

    def confirmed_identities(self, events, search, owed=0.0):
        by = {}
        for e in events:
            by.setdefault(e.group, []).append(e)
        return {g: None for g, es in by.items() if len(es) >= 2 and integrity_from([e.bits for e in es], search.get("tried", 1)) - owed >= CONFIRM_BITS}

    def check_linked(self, events, search, known, n_known):
        es = [e for e in events if e.group in known]
        return (integrity_bits(sum(e.bits + 20 - math.log2(n_known) for e in es), search.get("tried", 1), len(es)), True, False) if es else (0.0, False, False)


@pytest.fixture
def linked(monkeypatch):
    ver, dem = _LinkVerifier(), _LinkDemod()
    real_v, real_d = registry.verifier, registry.demodulator
    monkeypatch.setattr(registry, "verifier", lambda w: ver if w == "wl" else real_v(w))
    monkeypatch.setattr(registry, "demodulator", lambda w: dem if w == "wl" else real_d(w))
    return ver, dem


def _link_result(packets, n=1e4, tried=10):
    """packets: [(t0, group)] -> a whole-band (v, d) whose demodulator confirms the groups seen twice."""
    ev = [_pk(t, log10_p=-12.0, group=g) for t, g in packets]
    dv = [_pk(t, bits=16.0, group=g) for t, g in packets]
    v = VerifyResult("wl", attempted=True, verified=True, log10_pfa=poisson_bound([e.log10_p for e in ev], n), events=ev, search={"n": n})
    bits, ok, weak = _LinkDemod().check_events(dv, {"tried": tried})
    d = DemodResult("wl", attempted=True, ok=ok, integrity_bits=bits, events=dv, search={"tried": tried})
    return v, d


def test_a_lone_packet_of_a_known_identity_is_linked(linked):
    # identity 1 confirmed by two packets in frame 4 (no box there); the box holds one packet of it, and one of identity 2
    v, d = _link_result([(4 * FRAME + 0.002, 1), (4 * FRAME + 0.006, 1), (0.0101, 1), (0.0201, 2)])
    pool = _pool(("wl", E_A, (v, d), "ladder"))
    ids = bx.Identities(pool)
    assert ids.known == {"wl": {1: None}} and ids.n("wl") == 1
    t = _track([_reg(0.0101), _reg(0.0201)])
    b1, b2 = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert integrity_from([16.0], 10) < CONFIRM_BITS                             # alone: one 16-bit check among 10
    assert b1.how == bx.HOW_LINKED and b1.level == Level.CONFIRMED and b1.linked == {"waveform": "wl", "known": 1, "events": 1}
    assert b2.how == bx.HOW_OWN and b2.level < Level.CONFIRMED                    # identity 2 is known nowhere


def test_an_identity_pays_for_the_windows_it_was_searched_in(linked):
    """Phase 12G: of three packets the two outside the box leave 26.5 bits: enough alone and over 4 windows, not over 8."""
    v, d = _link_result([(4 * FRAME + 0.002, 1), (4 * FRAME + 0.006, 1), (0.0101, 1)])
    bits = integrity_from([16.0, 16.0, 16.0], 10)
    for looks, helps in ((1, True), (4, True), (8, False), (2 ** 20, False)):
        pool = bx.ResultPool(looks)
        pool.add("wl", E_A, v, d, "ladder")
        assert (bx.Identities(pool).n("wl") == 1) == (bits - math.log2(looks) >= CONFIRM_BITS), looks
        assert bool(bx.Identities(pool).outside(pool, "wl", {1}, {0: {id(d.events[2])}})) == (
            integrity_from([16.0, 16.0], 10) - math.log2(looks) >= CONFIRM_BITS) == helps, looks


def test_a_box_cannot_vouch_for_its_own_identity(linked):
    """Identity 3 is confirmed only by the two packets inside one box: they confirm the box on their own, but a third
    box holding identity 3 alone is linked only because the evidence outside IT confirms 3; and a box holding one of
    two packets that confirm 3 between them is not linked (leave the box out: one packet remains)."""
    v, d = _link_result([(0.0101, 3), (0.0201, 3)])
    pool = _pool(("wl", E_A, (v, d), "ladder"))
    assert bx.Identities(pool).known == {"wl": {3: None}}
    t = _track([_reg(0.0101), _reg(0.0201)])
    out = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert all(b.how == bx.HOW_OWN and b.level < Level.CONFIRMED for b in out)
    v, d = _link_result([(0.0101, 3), (0.0201, 3), (2 * FRAME + 0.0101, 3)])
    pool = _pool(("wl", E_A, (v, d), "ladder"))
    t = _track([_reg(0.0101), _reg(0.0201), _reg(2 * FRAME + 0.0101)])
    out = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert [b.how for b in out] == [bx.HOW_LINKED] * 3


def test_known_identities_count_in_the_linked_figure(linked):
    """More known identities, a weaker link: the bound grows by log10 n_known, the bits shrink by log2 n_known."""
    ver, dem = linked
    ev = [_pk(0.0101, log10_p=-12.0, group=5)]
    assert ver.bound_linked(ev, {"n": 1e4}, {5: None}, 64) == pytest.approx(ver.bound_linked(ev, {"n": 1e4}, {5: None}, 1) + math.log10(64))
    assert ver.bound_linked(ev, {"n": 1e4}, {6: None}, 1) is None
    b1 = dem.check_linked([_pk(0.0101, bits=16.0, group=5)], {"tried": 100}, {5: None}, 1)[0]
    b64 = dem.check_linked([_pk(0.0101, bits=16.0, group=5)], {"tried": 100}, {5: None}, 64)[0]
    assert b1 - b64 == pytest.approx(6.0)


# ----------------------------------------------------------------------------------------------- outputs
def test_track_counts_and_summary_rows():
    t = _track([_reg(0.0101, dur=0.0012), _reg(0.0201), _reg(2 * FRAME + 0.0101)], tid=2)
    pool = _pool(("wa", E_A, _result("wa", [0.0101, 0.0106, 4 * FRAME + 0.002], tried=6), "ladder"))
    out = bx.label_boxes([t], [_row(t, "confirmed", "A", "wa", "rec_a", 1.0)], pool, OBS)
    c = bx.track_counts(out[2])
    assert c == {"boxes_confirmed": 1, "boxes_verified": 0, "boxes_candidate": 2, "boxes_detected": 0,
                 "box_labels": "candidate:~A:2;confirmed:A:1"}
    rows = bx.summary_rows("cap", out)
    assert rows == [{"capture": "cap", "level": "confirmed", "label": "A", "how": bx.HOW_OWN, "boxes": 1},
                    {"capture": "cap", "level": "candidate", "label": "~A", "how": bx.HOW_TRACK, "boxes": 2}]
    r = out[2][0].row("cap", "A", "confirmed")
    assert (r["label"], r["level"], r["how"], r["own_events"], r["track_label"], r["box"]) == ("A", "confirmed", bx.HOW_OWN, 2, "A", 0)


def test_annotation_carries_the_box_label_and_the_track_row():
    t = _track([_reg(0.0101, dur=0.0012), _reg(0.0201)], tid=4)
    pool = _pool(("wa", E_A, _result("wa", [0.0101, 0.0106, 4 * FRAME + 0.002], tried=6), "ladder"))
    cl = Classification(label="A", level=Level.CONFIRMED, confidence=1.0, waveform_id="wa", entry_id="rec_a", verified_by="wa: x")
    row = {"capture": "cap", "track": 4, "estimate": "A", "level": "confirmed", "entry": "rec_a", "confidence": 1.0, "evidence": "",
           "_class": cl, "_best": SimpleNamespace(entry={"id": "rec_a"}, variant="", verified=[], decode=None), "_sdw": {}, "_track": t}
    cascade.add_box_labels("cap", [t], [row], pool, OBS, {4: 0.8})
    b0, b1 = row["_boxes"]
    a0, a1, a2 = {}, {}, {}
    cascade.annotate(a0, row, region=b0.region)
    cascade.annotate(a1, row, region=b1.region)
    cascade.annotate(a2, row)                                                     # no region: the track's row, as before
    assert a0["core:label"] == "A" and a0["nacw:level"] == "confirmed" and a0["nacw:box"]["how"] == bx.HOW_OWN
    assert a1["core:label"] == "~A" and a1["nacw:level"] == "candidate" and a1["nacw:confidence"] == 0.8
    assert a1["nacw:track"]["label"] == "A" and a1["nacw:track"]["level"] == "confirmed" and a1["nacw:track"]["track"] == 4
    assert "nacw:verified_by" not in a1 and a1["nacw:track"]["verified_by"] == "wa: x"
    assert a2["core:label"] == "A" and "nacw:box" not in a2 and a2["nacw:verified_by"] == "wa: x"
    assert row["boxes_confirmed"] == 1 and row["boxes_candidate"] == 1


def test_event_coverage_counts_boxed_unboxed_and_unanalysed_events():
    """Phase 6B report numbers: where the pooled events lie relative to the detector, and what an event in a frame the
    detector did not analyse would reach as a box of its own (two checks in one burst: confirmed)."""
    t = _track([_reg(0.0101)])
    v, d = _result("wa", [0.0101, 0.0201, FRAME + 0.004, FRAME + 0.0042], tried=8)
    pool = _pool(("wa", E_A, (v, d), "ladder"))
    cov = bx.event_coverage(pool, OBS, [t])["wa"]
    assert (cov["boxed"], cov["no_box"], cov["unanalysed"]) == (1, 1, 2)
    assert cov["pseudo_boxes"] == 1 and cov["as_box"] == {"confirmed:wa": 1}       # the two overlapping events: one box


# ----------------------------------------------------------------------------------------------- the two identity-linked waveforms
@pytest.mark.parametrize("wid", ["bluetooth_classic", "bluetooth_le_data"])
def test_identity_hooks_of_the_bluetooth_waveforms(wid):
    """On the waveform's own test frames: the identity its demodulator confirms is named (the LAP; the AA with its
    CRCInit), one packet of it re-scored against it alone gets the documented figures, a foreign identity gets none."""
    import numpy as np

    from nacw.stage2_verify.waveforms import bluetooth_classic as bc2
    from nacw.stage3_demod.waveforms import bluetooth_classic as bc3
    from tests._stages import run_stages
    case = registry.synth(wid).case(np.random.default_rng(31), 25.0)
    v, d, _, _ = run_stages(wid, case)
    assert d is not None and d.ok, d.evidence if d is not None else None
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    assert dem.identity_linked
    known = dem.confirmed_identities(d.events, d.search)
    if wid == "bluetooth_classic":
        assert set(known) == {case.truth["lap"]}
        e = next(x for x in d.events if x.group == case.truth["lap"])
        h = dict(e.stats)
        n = d.search["n"]
        assert ver.bound_linked([e], d.search, known, 1) == pytest.approx(poisson_bound([bc2.hit_log10_p(h) - 24 * bc2.LOG10_2], n))
        bits = -bc2.hit_log10_p(h) / bc2.LOG10_2 + 24 - math.log2(n) + (integrity_bits(16, max(d.search["crc_tried"].get(e.group, 0), 1), 1)
                                                                       if h.get("crc_ok") else 0.0)
        assert dem.check_linked([e], d.search, known, 1)[0] == pytest.approx(bc3.linked_bits([h], n, 1, d.search["crc_tried"].get(e.group, 0)))
        assert dem.check_linked([e], d.search, known, 1)[0] == pytest.approx(bits)
    else:
        assert known == {case.truth["aa"]: case.truth["crc_init"]}
        e = d.events[0]
        n = d.search["n_win"]
        assert ver.bound_linked([e], d.search, known, 4) == pytest.approx(poisson_bound([math.log10(4) - 56 * math.log10(2)], n))
        assert dem.check_linked([e], d.search, known, 4)[0] == pytest.approx(integrity_bits(56 - 2.0, n, 1))
        assert dem.check_linked([e], d.search, {case.truth["aa"]: case.truth["crc_init"] ^ 1}, 1) == (0.0, False, False)
    assert ver.bound_linked(d.events, d.search, {}, 1) is None and dem.check_linked(d.events, d.search, {}, 1) == (0.0, False, False)
    assert CONFIRM_BITS == 24.0


# ----------------------------------------------------------------------------------------------- the track follows its boxes
def _box(level, waveform, how=bx.HOW_OWN, label=None, conf=0.97, bits=0.0):
    b = bx.BoxLabel(_reg(0.0101), 0, 0, label or ("X_" + waveform), level, conf, waveform, "rec_" + waveform, how)
    b.bits = bits
    return b


def test_from_boxes_takes_the_waveform_most_own_evidence_boxes_carry():
    bs = [_box(Level.CONFIRMED, "wa", bits=30.0), _box(Level.VERIFIED, "wb"), _box(Level.VERIFIED, "wb"),
          _box(Level.CANDIDATE, "", how=bx.HOW_TRACK), _box(Level.CONFIRMED, "wb", how=bx.HOW_LINKED, bits=40.0)]
    res = bx.from_boxes(bs, "wa")
    assert res["waveform"] == "wb" and res["count"] == 3 and res["n"] == 4 and res["level"] == Level.CONFIRMED
    assert res["best"].bits == 40.0 and bx.minority_text(res) == "wa:1"
    assert bx.from_boxes([_box(Level.CANDIDATE, "", how=bx.HOW_TRACK)]) is None
    tie = [_box(Level.VERIFIED, "wa"), _box(Level.VERIFIED, "wb")]
    assert bx.from_boxes(tie, "wb")["waveform"] == "wb" and bx.from_boxes(tie, "wa")["waveform"] == "wa"


def test_a_track_follows_its_boxes_and_never_loses_a_level_to_its_own_waveform():
    t = _track([_reg(0.0101), _reg(0.0201), _reg(2 * FRAME + 0.0101)], tid=5)
    cl = Classification(label="A", level=Level.CONFIRMED, confidence=1.0, waveform_id="wa", entry_id="rec_a")
    row = {"capture": "cap", "track": 5, "estimate": "A", "level": "confirmed", "entry": "rec_a", "variant": "", "confidence": 1.0,
           "integrity_bits": 30.0, "payload": "clear", "encryption": "", "verified_by": "wa: x", "decoded": "wa", "decode_summary": "s",
           "decode_fields": "{}", "alternatives": "", "resolved_by": "", "_class": cl}
    bs = [_box(Level.CONFIRMED, "wb", label="B/1M", bits=40.0), _box(Level.CONFIRMED, "wb", label="B/1M", bits=41.0),
          _box(Level.VERIFIED, "wa", label="~A"), _box(Level.CANDIDATE, "", how=bx.HOW_TRACK, label="~A")]
    assert cascade.follow_boxes(row, bx.from_boxes(bs, "wa"), bs)
    assert (row["estimate"], row["level"], row["entry"], row["decoded"], row["integrity_bits"], row["decode_summary"]) == \
        ("B/1M", "confirmed", "rec_wb", "wb", 41.0, "")
    assert row["verified_by"].startswith("wb: boxes: 2 of 3 own-evidence boxes") and cl.waveform_id == "wb"
    assert bs[3].label == "~B/1M" and bs[3].how == bx.HOW_TRACK                     # the estimate follows the new label
    # the same waveform at a lower level: nothing changes; at a higher level: the level rises
    row2 = dict(row, estimate="~B/1M", level="verified", _class=Classification(label="B/1M", level=Level.VERIFIED, waveform_id="wb"))
    assert not cascade.follow_boxes(row2, bx.from_boxes([_box(Level.VERIFIED, "wb")], "wb"), [])
    assert cascade.follow_boxes(row2, bx.from_boxes([_box(Level.CONFIRMED, "wb", bits=33.0)], "wb"), [])
    assert row2["estimate"] == "B/1M" and row2["level"] == "confirmed"


# ----------------------------------------------------------------------------------------------- round 3: the box's band
def test_band_cover_is_the_union_of_the_events_bands_over_the_box_width():
    evs = [_pk(0.01, band=(2401.0e6, 2401.4e6)), _pk(0.01, band=(2401.2e6, 2401.6e6)), _pk(0.01, band=(2410e6, 2411e6))]
    assert bx.band_cover(evs, 2401.0e6, 2402.0e6) == pytest.approx(0.6)
    assert bx.band_cover(evs[:1], 2401.1e6, 2401.3e6) == pytest.approx(1.0)                # the box inside the event


def test_an_event_narrower_than_the_detector_bin_counts_one_bin_wide():
    """No box is narrower than the detector's bin: a 7.6 kHz DMR burst explains the one-bin (97.7 kHz) box around it,
    covers a third of a three-bin box, and stays the contents of a 2.1 MHz box over a trunked system; eight such
    channels in a 23-bin box add their own widths, not eight bins."""
    dmr = [_pk(0.01, band=(460.0e6 - 3.8e3, 460.0e6 + 3.8e3))]
    one_bin = 25e6 / 256
    assert bx.band_cover(dmr, 460.0e6 - one_bin / 2, 460.0e6 + one_bin / 2) == pytest.approx(0.078, abs=1e-3)
    assert bx.band_cover(dmr, 460.0e6 - one_bin / 2, 460.0e6 + one_bin / 2, one_bin) == pytest.approx(1.0)
    assert bx.band_cover(dmr, 460.0e6 - 1.5 * one_bin, 460.0e6 + 1.5 * one_bin, one_bin) == pytest.approx(1 / 3)
    assert bx.band_cover(dmr, 459.0e6, 461.1e6, one_bin) < bx.BAND_COVER_MIN
    p25 = [_pk(0.01, band=(851.0e6 + k * one_bin - 4e3, 851.0e6 + k * one_bin + 4e3)) for k in range(8)]
    box = (851.0e6 - one_bin / 2, 851.0e6 + 22.5 * one_bin)
    assert bx.band_cover(p25, *box, one_bin) == pytest.approx(1 / 23)
    assert bx.band_cover(p25, *box, one_bin) < bx.BAND_COVER_MIN


def test_the_box_step_is_the_narrowest_box_of_the_capture_at_its_resolution():
    """The sweep's masks draw no box narrower than 97.7 kHz at a 24.4 kHz column: the narrowest box sets the step;
    sub-channel regions (their own resolution) are kept apart; the bin is a floor; a handful of boxes says nothing."""
    from types import SimpleNamespace as NS
    r = lambda lo, hi, b: NS(f_lo=lo, f_hi=hi, bin_hz=b)
    n = bx.BOX_QUANTUM_MIN_BOXES
    tr = [NS(regions=[r(k * 1e6, k * 1e6 + (1 + k % 3) * 97.7e3, 24.4e3) for k in range(n)]),
          NS(regions=[r(2e8 + k * 1e5, 2e8 + k * 1e5 + 12.5e3, 3.0e3) for k in range(n)]),
          NS(regions=[r(3e8 + k * 1e6, 3e8 + k * 1e6 + 1e3, 5e3) for k in range(n)]),
          NS(regions=[r(4e8, 4e8 + 20e6, 97.7e3)])]
    assert bx.box_quantum(tr) == {24.4e3: pytest.approx(97.7e3), 3.0e3: pytest.approx(12.5e3), 5e3: pytest.approx(5e3),
                                  97.7e3: pytest.approx(97.7e3)}


def test_a_flooded_mask_sets_no_box_step():
    """At 491.52 MSps the mask can flood: every box of a look is the whole band (46 boxes of 489 MHz at 480 kHz columns).
    The narrowest of them is not the step the detector draws boxes at: the step stays within BOX_QUANTUM_MAX_BINS columns,
    and a 12.5 kHz channel inside such a box is its contents, never its label."""
    from types import SimpleNamespace as NS
    b = 480e3
    tr = [NS(regions=[NS(f_lo=4.24e6, f_hi=493.84e6, bin_hz=b) for _ in range(46)])]
    q = bx.box_quantum(tr)[b]
    assert q == pytest.approx(bx.BOX_QUANTUM_MAX_BINS * b)
    ev = [NS(f_lo=464.55e6 - 6.25e3, f_hi=464.55e6 + 6.25e3)]
    assert bx.band_cover(ev, 4.24e6, 493.84e6, q) < bx.BAND_COVER_MIN
    assert bx.band_cover(ev, 4.24e6, 493.84e6, 489.6e6) >= bx.BAND_COVER_MIN      # what the uncapped step did


def test_a_narrow_event_inside_a_wide_box_is_its_contents_not_its_label():
    """A 1 MHz packet inside a 20 MHz burst box (a BLE packet in a Wi-Fi PPDU box) is the box's contents: the box is
    reported `contains`, never labelled by it; the same packet in a box of its own width labels it."""
    wide = _reg(0.0101, dur=0.0012, band=(2392e6, 2412e6))
    t = _track([wide])
    pool = _pool(("wb", E_B, _result("wb", [0.0102, 0.0106], tried=2), "ladder"))     # events on CH = 2401.5-2402.5 MHz
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert (b.label, b.level, b.how) == ("signal", Level.DETECTED, bx.HOW_CONTAINS)
    assert b.contains == [("wb", Level.CONFIRMED, 2)] and b.covers["wb"] == pytest.approx(0.05)
    assert bx.contains_text(b.contains) == "wb:confirmed:2" and bx.track_contents([b]) == "wb:confirmed:1"
    t2 = _track([_reg(0.0101, dur=0.0012)])
    b2, = bx.label_boxes([t2], [_row(t2)], pool, OBS)[0]
    assert b2.how == bx.HOW_OWN and b2.waveform == "wb" and b2.cover == pytest.approx(1.0) and not b2.contains


def test_the_track_follows_the_airtime_and_bandwidth_of_its_boxes():
    """Two narrow boxes of one waveform do not outvote one wide box of another."""
    narrow = [_box(Level.CONFIRMED, "wa"), _box(Level.CONFIRMED, "wa")]
    wide = bx.BoxLabel(_reg(0.0101, dur=0.002, band=(2392e6, 2412e6)), 0, 0, "X_wb", Level.VERIFIED, 0.97, "wb", "rec_wb", bx.HOW_OWN)
    res = bx.from_boxes(narrow + [wide], "wa")
    assert res["waveform"] == "wb" and res["count"] == 1 and res["n"] == 3 and res["area_share"] > 0.9
    assert bx.share_text(res).startswith("1/3 boxes, 0.9")


# ----------------------------------------------------------------------------------------------- coexisting parts (phase 8P)
E_FM = {"id": "rec_fm", "label": "FM", "waveforms": ["wa"], "coexist": ["wh"]}     # an FM station and its HD Radio sidebands
FM_BOX = (2401.45e6, 2402.55e6)                                                    # one 1.1 MHz box over both
CARRIER = (2401.9e6, 2402.1e6)                                                     # the analog carrier: 0.18 of the box
SIDEBANDS = [(2401.5e6, 2401.7e6), (2402.3e6, 2402.5e6)]                           # the digital sidebands: 0.36


def _hd(times):
    v, _ = _result("wh", times, band=SIDEBANDS[0])
    v.events += [_pk(t, band=SIDEBANDS[1], log10_p=P1) for t in times]
    return v, None                                                                 # verified, no decode


def test_coexisting_waveforms_of_a_record_cover_the_box_together():
    """A record's main waveform and its coexisting ones are one emission: the analog carrier alone covers 0.18 of the box
    (contents), the sidebands 0.36; together 0.54, and the box is labelled by the main waveform at its own level (FM
    confirmed), not by the sidebands (verified)."""
    t = _track([_reg(0.0101, dur=0.002, band=FM_BOX)])
    times = [0.0103, 0.0108]
    pool = _pool(("wa", E_FM, _result("wa", times, band=CARRIER), "ladder"), ("wh", E_FM, _hd(times), "coexist"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert (b.waveform, b.level, b.how) == ("wa", Level.CONFIRMED, bx.HOW_OWN)
    assert b.covers["wa"] == pytest.approx(0.2 / 1.1) and b.covers["wh"] == pytest.approx(0.4 / 1.1)
    assert b.cover == pytest.approx(0.6 / 1.1) and b.also == [("wh", Level.VERIFIED)] and not b.contains   # a part, never a label
    # the same events under a record that does not list the sidebands as coexisting: the sidebands label the box
    e_alone = {"id": "rec_fm", "label": "FM", "waveforms": ["wa"]}
    pool = _pool(("wa", e_alone, _result("wa", times, band=CARRIER), "ladder"), ("wh", e_alone, _hd(times), "coexist"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert (b.waveform, b.level) == ("wh", Level.VERIFIED) and b.contains == [("wa", Level.CONFIRMED, 2)]


def test_a_coexisting_part_never_outranks_its_main_waveform():
    """The sidebands confirmed and the analog carrier only verified in a box both cover alone: the box takes the main
    waveform at its own level (verified), the sidebands in `also`; a waveform of another record still competes by level."""
    t = _track([_reg(0.0101, dur=0.002, band=FM_BOX)])
    times = [0.0103, 0.0108]
    wide = (2401.6e6, 2402.4e6)                                                        # 0.73 of the box alone
    fm_v, _ = _result("wa", times, band=wide)
    hd = _result("wh", times, band=(2401.5e6, 2402.5e6))                               # sidebands, confirmed
    pool = _pool(("wa", E_FM, (fm_v, None), "ladder"), ("wh", E_FM, hd, "coexist"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert (b.waveform, b.level) == ("wa", Level.VERIFIED) and b.also == [("wh", Level.CONFIRMED)]
    other = _result("wx", times, band=(2401.5e6, 2402.5e6))                            # a waveform the FM record does not list
    pool = _pool(("wa", E_FM, (fm_v, None), "ladder"), ("wx", E_B, other, "ladder"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert (b.waveform, b.level) == ("wx", Level.CONFIRMED)


def test_the_main_waveform_alone_stays_contents_and_a_coexisting_one_lends_no_cover_to_others():
    t = _track([_reg(0.0101, dur=0.002, band=FM_BOX)])
    times = [0.0103, 0.0108]
    pool = _pool(("wa", E_FM, _result("wa", times, band=CARRIER), "ladder"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert b.how == bx.HOW_CONTAINS and b.contains == [("wa", Level.CONFIRMED, 2)]
    # a coexisting waveform takes no cover from the main one: alone it is judged on its own events
    e_side = {"id": "rec_hd", "label": "HD", "waveforms": ["wh"], "coexist": ["wa"]}
    v, _ = _result("wh", times, band=(2401.95e6, 2402.05e6))
    pool = _pool(("wh", {"id": "rec_x", "waveforms": ["wx"], "coexist": ["wh"]}, (v, None), "coexist"),
                 ("wa", e_side, _result("wa", times, band=CARRIER), "ladder"))
    b, = bx.label_boxes([t], [_row(t)], pool, OBS)[0]
    assert b.how == bx.HOW_CONTAINS


E_LTE = {"id": "rec_lte", "label": "LTE", "waveforms": ["wl"], "coexist": ["wn"]}    # an LTE cell and its NB-IoT anchor


def test_an_always_on_box_holding_a_coexisting_part_keeps_the_track_label():
    """A box of an always-on LTE track whose only own events are the NB-IoT anchor's (a narrow guard-band carrier: the
    box's contents) keeps the track's label, the anchor reported as its contents; under a record that does not list the
    anchor as coexisting, the box is reported as holding it (round 3's rule)."""
    regs = [_reg(k * FRAME, FRAME, (2401e6, 2403e6)) for k in (0, 2, 4, 6)]
    t = _track(regs)
    anchor = (2402.8e6, 2402.98e6)                                                     # 180 kHz in a 2 MHz box
    v, _ = _result("wn", [0.0101, 0.0151], band=anchor)
    for rec, how in ((E_LTE, bx.HOW_ALWAYS_ON), ({"id": "rec_lte", "label": "LTE", "waveforms": ["wl"]}, bx.HOW_CONTAINS)):
        pool = _pool(("wl", rec, (VerifyResult("wl", attempted=True, verified=False, evidence="no events here", events=[]), None), "ladder"),
                     ("wn", rec, (v, None), "coexist"))
        out = bx.label_boxes([t], [_row(t, "confirmed", "LTE", "wl", "rec_lte", 1.0)], pool, OBS)[0]
        b0 = out[0]
        assert b0.how == how and b0.contains == [("wn", Level.VERIFIED, 2)]
        if how == bx.HOW_ALWAYS_ON:
            assert (b0.label, b0.level) == ("LTE", Level.CONFIRMED)
        else:
            assert (b0.label, b0.level) == ("signal", Level.DETECTED)


# ------------------------------------------------------------------------------------------------ phase 11A: always on, but not theirs
def _line_track(n_pk, pk_s=0.0004, box_s=0.02, k=20):
    """A steady line, one box per frame, that `n_pk` confirmed packets cross in each frame; and what the ladder made of its track."""
    from nacw.core.tracks import Region, Track
    from nacw.core.types import Classification, DemodResult, Event, Level, VerifyResult
    from nacw.pipeline.boxes import ResultPool
    regs = [Region("c", 2457.5e6, 2457.8e6, i * box_s, box_s, i, 61.44e6, 2442e6, 60e3, 5e-5, box_s) for i in range(k)]
    t = Track(0, regs, list(regs), 2457.65e6, 0.3e6, 2457.5e6, 2457.8e6, n_frames_total=k)
    ev = [Event(i * box_s + (j + 0.5) * box_s / n_pk - pk_s / 2, i * box_s + (j + 0.5) * box_s / n_pk + pk_s / 2, 2457.2e6, 2458.2e6, "packet",
                log10_p=-12.0, bits=24.0) for i in range(k) for j in range(n_pk)]
    e = {"id": "wifi_2g4", "label": "WiFi_2.4GHz", "temporal": "bursty", "waveforms": ["wifi_ofdm_80211ag"],
         "bandwidth_hz": {"min": 14e6, "nominal": 18e6, "max": 42e6}, "burst_s": {"min": 3e-5, "max": 1e-2}}
    v = VerifyResult("wifi_ofdm_80211ag", True, True, log10_pfa=-50.0, events=ev, search={"n_lsig": 60, "n_class": 30, "bits_a": 18, "bits_b": 9})
    d = DemodResult("wifi_ofdm_80211ag", True, True, integrity_bits=400.0, n_ok=len(ev), events=ev, search={"tried": len(ev)})
    pool = ResultPool()
    pool.add("wifi_ofdm_80211ag", e, v, d)
    cl = Classification("WiFi_2.4GHz", Level.CONFIRMED, 1.0, "wifi_2g4", "wifi_ofdm_80211ag")
    cl.verify, cl.demod = [v], [d]
    row = {"track": 0, "level": "confirmed", "estimate": "WiFi_2.4GHz", "entry": "wifi_2g4", "confidence": 1.0, "_class": cl, "_track": t}
    return t, row, pool, [(0.0, k * box_s)]


@pytest.mark.parametrize("n_pk,pk_s,theirs", [(3, 0.0004, False), (10, 0.0012, True)])
def test_a_steady_line_is_not_the_packets_that_cross_it(n_pk, pk_s, theirs):
    """5625 MHz: a clock line was on for the whole second, Wi-Fi crossed it, and 41 slices of the line read "confirmed Wi-Fi". A channel its
    packets fill most of the time keeps its label. What has the width and length of a packet stays a best guess."""
    from nacw.core.types import Level
    from nacw.pipeline import cascade
    t, row, pool, obs = _line_track(n_pk, pk_s)
    s = cascade.add_box_labels("c", [t], [row], pool, obs, {}, quiet=True)
    bs = row["_boxes"]
    if theirs:
        assert row["level"] == "confirmed" and all(b.level >= Level.VERIFIED and b.how == "own events" for b in bs)
    else:
        assert row["level"] == "detected" and row["estimate"] == "signal" and "wifi_ofdm_80211ag:confirmed" in row["in_band"]
        assert all(b.level == Level.DETECTED and b.label == "signal" for b in bs)
        assert all(b.contains and b.contains[0][0] == "wifi_ofdm_80211ag" for b in bs)          # what crosses the line is still listed
    assert s["box_events"]


def test_a_box_much_wider_than_its_track_is_no_slice_of_it():
    """An FM station's track had absorbed a 19.7 MHz box, which read "FM_broadcast verified"."""
    from nacw.core.tracks import Region
    from nacw.core.types import Level
    from nacw.pipeline.boxes import ResultPool, label_boxes
    t, row, _, obs = _line_track(1)
    row["entry"], row["estimate"] = "fm_broadcast", "FM_broadcast"
    t.regions = t.regions + [Region("c", 2450e6, 2469.7e6, 0.005, 0.004, 0, 61.44e6, 2442e6, 60e3, 5e-5, 0.02)]
    bs = label_boxes([t], [row], ResultPool(), obs, {})[0]
    wide = [b for b in bs if b.region.f_hi - b.region.f_lo > 1e6]
    assert len(wide) == 1 and wide[0].level == Level.DETECTED
    assert all(b.level == Level.CONFIRMED for b in bs if b is not wide[0])


def test_a_merged_box_as_wide_as_the_channel_keeps_its_packets_label():
    """5610 to 5630 MHz, one box per frame over a Wi-Fi channel with a few PPDUs in each: Wi-Fi, though they fill 6 % of its time."""
    from nacw.core.types import Level
    from nacw.pipeline import cascade
    t, row, pool, obs = _line_track(3)
    for r in t.regions:
        r.f_lo, r.f_hi = 2457.1e6, 2458.4e6
    t.f_lo, t.f_hi, t.bw = 2457.1e6, 2458.4e6, 1.3e6
    cascade.add_box_labels("c", [t], [row], pool, obs, {}, quiet=True)
    assert row["level"] == "confirmed" and all(b.level >= Level.VERIFIED and b.how == "own events" for b in row["_boxes"])


def test_a_clock_line_in_the_uplink_is_no_phone(monkeypatch):
    """824.989 MHz, a harmonic of a 25 MHz crystal, on for the whole second: three uplink slots beside it verified the track, and its 38 slices
    read "cellular_uplink_850 verified". The slots keep the boxes they are in."""
    from nacw.core.types import Level
    from nacw.pipeline import cascade
    t, row, pool, obs = _line_track(3)
    e = pool.items[0].entry
    e.update(id="cell_850_ul", label="cellular_uplink_850", temporal="either", waveforms=["lte_ul", "nr_ul"], bandwidth_hz={"min": 1e5, "nominal": 1.5e6, "max": 25e6},
             burst_s={"min": 5e-4, "max": 1.0})
    row.update(entry="cell_850_ul", estimate="~cellular_uplink_850", level="verified")
    row["_class"].entry_id, row["_class"].label, row["_class"].level = "cell_850_ul", "cellular_uplink_850", Level.VERIFIED
    n = 2 * 3                                                            # the slots lie in the first two of the twenty boxes
    pool.items[0].v.events, pool.items[0].d.events = pool.items[0].v.events[:n], pool.items[0].d.events[:n]
    cascade.add_box_labels("c", [t], [row], pool, obs, {}, quiet=True)
    assert row["level"] == "detected"
    assert all(b.level <= Level.CANDIDATE for b in row["_boxes"][2:])
