"""Ties are named, not dropped (phase 2C): the stage-1 tie set, its label text and annotation, and how the evidence
ladder breaks a tie.

  * choose() (stage1_lut.decide): two-way and three-way ties name their records, four-way stays unlabelled, the
    support tie-break and the catch-all rule still pick the same winner as the rule before phase 2C (checked against a
    copy of that rule on random record sets), a protected record appears only next to an eligible best;
  * decide_v2() with stubbed scores: weak-and-unverified, missing requires_fields and requires_descriptors records
    never make a tie on their own;
  * band_score.decide() (the band-only rule): the same, against a copy of its rule before phase 2C;
  * the label text "~A|B", Classification.as_annotation and cascade.annotate (nacw:alternatives, nacw:resolved_by);
  * apply_ladder() with stub verifiers: none verified, exactly one verified (and confirmed), two verified (narrowed tie),
    two verified with one confirmed, a fixed-channel waveform of another entry, the protocol budget.
"""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from nacw.core.sigmf_io import estimate_labels
from nacw.core.types import Candidate, Classification, DemodResult, Level, VerifyResult
from nacw.pipeline import cascade
from nacw.stage1_lut import band_score, decide
from nacw.stage1_lut.band_score import THRESH, Match
from nacw.stage1_lut.decide import MAX_ALTERNATIVES, Match2, choose, decide_v2
from nacw.stage1_lut.descriptor_score import FieldResult


def _entry(eid, tier="A", catch_all=False, waveforms=(), **kw):
    return {"id": eid, "label": eid.upper(), "tier": tier, "catch_all": catch_all, "waveforms": list(waveforms), **kw}


def _m2(eid, conf, tier="A", support=0.0, catch_all=False, eligible=True, waveforms=()):
    e = _entry(eid, tier, catch_all, waveforms)
    m = Match2(e, Match(e, conf, set(), [], True), conf, 1.0, support, [], [])
    m.eligible = eligible
    return m


def _old_choose(matches, eligible, margin):
    """decide_v2's winner rule before phase 2C (git ba6e17b), on scored records: (best, None) or (None, (best, blocker))."""
    eligible = sorted(eligible, key=lambda m: (m.entry.get("catch_all", False), -m.conf))
    best = eligible[0]
    for m in matches:
        if m.entry["id"] == best.entry["id"]:
            continue
        if best.entry.get("catch_all") or not m.entry.get("catch_all"):
            if m.conf >= best.conf - margin and m.entry["tier"] in THRESH:
                if best.support >= m.support + 0.15:
                    continue
                if m.support >= best.support + 0.15 and m in eligible:
                    best = m
                    continue
                return None, (best, m)
    return best, None


# ----------------------------------------------------------------------------------------------- choose()
def test_two_way_tie_names_both_in_confidence_order():
    a, b, c = _m2("a", 0.85), _m2("b", 0.80), _m2("c", 0.70)
    best, alts, why = choose([a, b, c], [a, b, c], 0.10)
    assert best is None and alts == [a, b] and why.startswith("ambiguous: A 0.85 vs B 0.80")


def test_three_way_tie():
    ms = [_m2("a", 0.85), _m2("b", 0.80), _m2("c", 0.78), _m2("d", 0.70)]
    best, alts, _ = choose(ms, ms, 0.10)
    assert best is None and [m.entry["id"] for m in alts] == ["a", "b", "c"]


def test_four_way_tie_stays_unlabelled():
    ms = [_m2("a", 0.85), _m2("b", 0.82), _m2("c", 0.80), _m2("d", 0.78)]
    assert MAX_ALTERNATIVES == 3
    best, alts, why = choose(ms, ms, 0.10)
    assert best is None and alts == [] and why.startswith("ambiguous among 4")


def test_protected_record_appears_next_to_an_eligible_best():
    # p scores higher but could not be labelled alone: it is named, first by confidence, next to the eligible x
    p, x = _m2("p", 0.88, eligible=False), _m2("x", 0.82)
    best, alts, _ = choose([p, x], [x], 0.10)
    assert best is None and alts == [p, x] and not alts[0].eligible and alts[1].eligible


def test_catch_all_rule():
    s, c = _m2("specific", 0.80), _m2("generic", 0.90, catch_all=True)
    assert choose([c, s], [c, s], 0.10)[0] is s                      # a specific record beats a catch-all
    s_low = _m2("specific", 0.84, tier="B", eligible=False)          # below its tier threshold: it cannot win ...
    best, alts, _ = choose([c, s_low], [c], 0.10)                   # ... but it keeps the catch-all from winning alone
    assert best is None and alts == [c, s_low]
    s_cut = _m2("specific", 0.84, tier="C", eligible=False)          # tier C never blocks
    assert choose([c, s_cut], [c], 0.10)[0] is c


def test_support_tie_break_still_picks_a_winner():
    a, b = _m2("a", 0.85, support=0.0), _m2("b", 0.80, support=0.3)
    assert choose([a, b], [a, b], 0.10)[0] is b                      # clearly more verified support wins inside the margin
    a, b = _m2("a", 0.85, support=0.3), _m2("b", 0.80, support=0.0)
    assert choose([a, b], [a, b], 0.10)[0] is a
    a, b = _m2("a", 0.85, support=0.0), _m2("b", 0.80, support=0.3, eligible=False)
    best, alts, _ = choose([a, b], [a], 0.10)                       # an ineligible record with more support blocks, as before
    assert best is None and alts == [a, b]


def test_winner_unchanged_and_tie_holds_the_old_blocker_on_random_record_sets():
    rng = random.Random(7)
    n_tie = n_win = n_many = 0
    for _ in range(4000):
        ms = []
        for k in range(rng.randint(1, 6)):
            tier = rng.choice("AABC")
            ms.append(_m2(f"e{k}", round(rng.uniform(0.55, 1.0), 2), tier, rng.choice([0.0, 0.0, 0.1, 0.2, 0.3, 0.5]),
                          rng.random() < 0.2, eligible=tier != "C" and rng.random() < 0.6))
        ms.sort(key=lambda m: -m.conf)
        el = [m for m in ms if m.eligible]
        if not el:
            continue
        old_best, old_tie = _old_choose(ms, el, 0.10)
        best, alts, why = choose(ms, el, 0.10)
        if old_best is not None:
            n_win += 1
            assert best is old_best and alts == [] and why == "ok"
            continue
        assert best is None
        if why.startswith("ambiguous among"):
            n_many += 1
            assert alts == [] and int(why.split()[2].rstrip(":")) > MAX_ALTERNATIVES
            continue
        n_tie += 1
        assert old_tie[0] in alts and old_tie[1] in alts and 2 <= len(alts) <= MAX_ALTERNATIVES
        assert [m.conf for m in alts] == sorted((m.conf for m in alts), reverse=True)
        assert any(m.eligible for m in alts)                     # never a tie of protected records alone
        assert len({m.entry["id"] for m in alts}) == len(alts)
    assert n_win > 500 and n_tie > 200 and n_many > 5


# ----------------------------------------------------------------------------------------------- decide_v2 (stubbed scores)
def _stub_scores(monkeypatch, table):
    """decide_v2 on entries whose band score, verified fields and support come from `table` (entry id -> dict)."""
    def score_entry(t, e):
        x = table[e["id"]]
        return Match(e, x["conf"], set(), [], x.get("req", True))

    def descriptor_score(d, s, band, w):
        x = table[d["_id"]]
        return 1.0, x.get("support", 0.0), [FieldResult(n, wt, 1.0, True, n) for n, wt in x.get("verified", [])], []
    monkeypatch.setattr(decide, "score_entry", score_entry)
    monkeypatch.setattr(decide, "descriptor_score", descriptor_score)
    monkeypatch.setattr(decide, "combine", lambda v1, f, support: v1)


def _lib(*entries):
    return {"entries": [{**e, "descriptor": {"_id": e["id"]}} for e in entries]}


TRACK = SimpleNamespace(forced_label=None)
WEAK = {"measured": True, "mod": {"snr_db": 3.0}}
STRONG = {"measured": True, "mod": {"snr_db": 20.0}}


def test_decide_v2_names_a_tie_and_picks_variants(monkeypatch):
    _stub_scores(monkeypatch, {"a": {"conf": 0.86, "verified": [("symbol_rate", 3.0)]}, "b": {"conf": 0.82, "verified": [("symbol_rate", 3.0)]}})
    dn = decide_v2(TRACK, STRONG, {}, _lib(_entry("a"), _entry("b")), 0.10)
    best, matches, why = dn                                          # unpacks as before
    assert best is None and [m.entry["id"] for m in dn.alternatives] == ["a", "b"] and why.startswith("ambiguous")
    assert all(m.eligible for m in dn.alternatives) and len(matches) == 2


def test_decide_v2_weak_unverified_record_never_ties_alone(monkeypatch):
    _stub_scores(monkeypatch, {"p": {"conf": 0.90}, "q": {"conf": 0.88}})
    dn = decide_v2(TRACK, WEAK, {}, _lib(_entry("p"), _entry("q")), 0.10)
    assert dn.best is None and dn.alternatives == [] and "weak signal" in dn.why
    # next to an eligible (verified) record it is named, flagged ineligible
    _stub_scores(monkeypatch, {"p": {"conf": 0.90}, "x": {"conf": 0.84, "verified": [("symbol_rate", 3.0)]}})
    dn = decide_v2(TRACK, WEAK, {}, _lib(_entry("p"), _entry("x")), 0.10)
    assert [(m.entry["id"], m.eligible) for m in dn.alternatives] == [("p", False), ("x", True)]


def test_decide_v2_missing_required_field_or_descriptor_never_ties_alone(monkeypatch):
    lib = _lib(_entry("f", requires_fields=["symbol_rate"]), _entry("g", requires_descriptors=1))
    _stub_scores(monkeypatch, {"f": {"conf": 0.90, "verified": [("modulation", 1.0)]}, "g": {"conf": 0.88, "verified": [("modulation", 1.0)]}})
    dn = decide_v2(TRACK, STRONG, {}, lib, 0.10)
    assert dn.best is None and dn.alternatives == []
    lib = _lib(_entry("f", requires_fields=["symbol_rate"]), _entry("g", requires_descriptors=1), _entry("x"))
    _stub_scores(monkeypatch, {"f": {"conf": 0.90, "verified": [("modulation", 1.0)]}, "g": {"conf": 0.88, "verified": [("modulation", 1.0)]},
                               "x": {"conf": 0.85, "verified": [("modulation", 1.0)]}})
    dn = decide_v2(TRACK, STRONG, {}, lib, 0.10)
    assert [(m.entry["id"], m.eligible) for m in dn.alternatives] == [("f", False), ("g", False), ("x", True)]


def test_decide_v2_winner_has_no_alternatives(monkeypatch):
    _stub_scores(monkeypatch, {"a": {"conf": 0.90, "verified": [("symbol_rate", 3.0)]}, "b": {"conf": 0.70}})
    dn = decide_v2(TRACK, STRONG, {}, _lib(_entry("a"), _entry("b")), 0.10)
    assert dn.best.entry["id"] == "a" and dn.alternatives == [] and dn.why == "ok"


# ----------------------------------------------------------------------------------------------- band_score.decide
def _old_band_rule(matches, margin):
    """band_score.decide's rule before phase 2C on scored records: the label, None, or the (best, blocker) labels."""
    eligible = [m for m in matches if m.requires_ok and m.entry["tier"] in THRESH and m.conf >= THRESH[m.entry["tier"]]]
    if not eligible:
        return None, None
    eligible.sort(key=lambda m: (m.entry.get("catch_all", False), -m.conf))
    best = eligible[0]
    for m in matches:
        if m.label == best.label or m is best:
            continue
        if best.entry.get("catch_all") or not m.entry.get("catch_all"):
            if m.conf >= best.conf - margin and m.entry["tier"] in THRESH:
                return None, (best.label, m.label)
    return best.label, None


def test_band_only_rule_on_random_record_sets(monkeypatch):
    rng = random.Random(3)
    n_tie = 0
    for _ in range(3000):
        entries, confs = [], {}
        for k in range(rng.randint(1, 6)):
            e = _entry(f"e{k}", rng.choice("AABC"), rng.random() < 0.2)
            if rng.random() < 0.2:
                e["label"] = "SHARED"                                  # two records of one label never tie with each other
            entries.append(e)
            confs[e["id"]] = (round(rng.uniform(0.6, 1.0), 2), rng.random() < 0.8)
        monkeypatch.setattr(band_score, "score_entry", lambda t, e: Match(e, confs[e["id"]][0], set(), [], confs[e["id"]][1]))
        dn = band_score.decide(TRACK, {"entries": entries}, 0.10)
        ms = sorted((Match(e, *confs[e["id"]][:1], set(), [], confs[e["id"]][1]) for e in entries), key=lambda m: -m.conf)
        old_label, old_tie = _old_band_rule(ms, 0.10)
        if old_tie is None:
            assert (dn.best.label if dn.best else None) == old_label and dn.alternatives == []
            continue
        assert dn.best is None
        if dn.alternatives:
            n_tie += 1
            labels = [m.label for m in dn.alternatives]
            assert set(old_tie) <= set(labels) and len(labels) == len(set(labels)) <= MAX_ALTERNATIVES
            assert any(m.eligible for m in dn.alternatives)
        else:
            assert dn.why.startswith("ambiguous among")
    assert n_tie > 100


# ----------------------------------------------------------------------------------------------- label text, annotation
def _tie_class(level=Level.CANDIDATE, resolved_by=None):
    alts = [Candidate("bluetooth_bredr", "Bluetooth_BR_EDR", 0.83, waveforms=["bluetooth_bredr"]),
            Candidate("bluetooth_le", "Bluetooth_LE", 0.80, waveforms=["bluetooth_le"], hints={"stage2": "bluetooth_le not verified"})]
    return Classification(label="Bluetooth_BR_EDR|Bluetooth_LE", level=level, confidence=0.83, entry_id="bluetooth_bredr",
                          alternatives=alts, resolved_by=resolved_by)


def test_label_text_and_its_parser():
    cl = _tie_class()
    assert cascade.label_text(cl) == "~Bluetooth_BR_EDR|Bluetooth_LE"
    assert estimate_labels("~Bluetooth_BR_EDR|Bluetooth_LE") == ["Bluetooth_BR_EDR", "Bluetooth_LE"]
    assert estimate_labels("~cell_700_dl/LTE") == ["cell_700_dl/LTE"] and estimate_labels("FM_broadcast") == ["FM_broadcast"]
    assert estimate_labels("signal") == [] and estimate_labels("") == []


def test_annotation_of_a_tie():
    a = _tie_class().as_annotation()
    assert a["core:label"] == "~Bluetooth_BR_EDR|Bluetooth_LE" and a["nacw:level"] == "candidate" and a["nacw:entry"] == "bluetooth_bredr"
    assert a["nacw:alternatives"] == [{"entry": "bluetooth_bredr", "label": "Bluetooth_BR_EDR", "confidence": 0.83, "waveforms": ["bluetooth_bredr"]},
                                      {"entry": "bluetooth_le", "label": "Bluetooth_LE", "confidence": 0.8, "waveforms": ["bluetooth_le"],
                                       "stage2": "bluetooth_le not verified"}]
    assert "nacw:resolved_by" not in a
    assert "nacw:alternatives" not in Classification(label="X", level=Level.CANDIDATE).as_annotation()


def test_cascade_annotate_writes_the_tie_next_to_the_argus_keys():
    cl = _tie_class()
    row = {"_best": None, "_class": cl, "_sdw": {"measured": False}, "estimate": cascade.label_text(cl), "confidence": 0.83,
           "evidence": "stage-1 tie: Bluetooth_BR_EDR 0.83; Bluetooth_LE 0.80"}
    a = {"core:label": "signal", "argus:estimate_entry": "old", "nacw:level": "detected"}
    cascade.annotate(a, row)
    assert a["core:label"] == "~Bluetooth_BR_EDR|Bluetooth_LE" and a["argus:estimate_entry"] == "bluetooth_bredr"
    assert a["argus:estimate_confidence"] == 0.83 and a["argus:estimate_verified"] == [] and a["nacw:level"] == "candidate"
    assert [x["entry"] for x in a["nacw:alternatives"]] == ["bluetooth_bredr", "bluetooth_le"]
    # a settled tie keeps its alternatives and says what settled it
    assert _tie_class(Level.VERIFIED, "stage2:bluetooth_le").as_annotation()["nacw:resolved_by"] == "stage2:bluetooth_le"


# ----------------------------------------------------------------------------------------------- apply_ladder with stub verifiers
T = SimpleNamespace(forced_label=None, f_lo=1.0e6, f_hi=1.2e6, fc=1.1e6, bw=0.2e6, tid=0)
CAP = SimpleNamespace(rate=1.0e6)


def _ver(w, ok, lp=-8.0):
    return VerifyResult(w, attempted=True, verified=ok, log10_pfa=lp if ok else -1.0, evidence=f"{w} sync" if ok else f"{w} nothing")


def _dem(w, bits):
    return DemodResult(w, attempted=True, ok=True, integrity_bits=bits, evidence=f"{w} crc")


@pytest.fixture
def stub(monkeypatch):
    """Stage results from a table: waveform -> (VerifyResult, DemodResult | None); `fixed` waveforms sit on a fixed channel."""
    state = {"table": {}, "fixed": set(), "calls": []}

    def run_stages(w, em, cand=None):
        state["calls"].append(w)
        return state["table"][w]
    monkeypatch.setattr(cascade, "run_stages", run_stages)
    monkeypatch.setattr(cascade, "protocols_for_entry", lambda eid, e=None: list((e or {}).get("waveforms", [])))
    monkeypatch.setattr(cascade, "_fixed_channel", lambda w: w in state["fixed"])
    monkeypatch.setattr(cascade, "centre_for", lambda w, fc, bw, rate: [fc] if w in state["fixed"] else [])
    return state


def _alts():
    return [_m2("a", 0.86, waveforms=["wa"]), _m2("b", 0.82, waveforms=["wb"]), _m2("c", 0.80)]      # c: no verifier


def _run(alts, extra=(), max_protocols=4):
    matches = list(alts) + list(extra)
    return cascade.apply_ladder(T, STRONG, None, matches, CAP, max_protocols=max_protocols, alternatives=alts)


def test_ladder_none_verified_keeps_the_tie(stub):
    stub["table"] = {"wa": (_ver("wa", False), None), "wb": (_ver("wb", False), None)}
    best, cl = _run(_alts())
    assert best is None and cl.level == Level.CANDIDATE and cl.label == "A|B|C" and cascade.label_text(cl) == "~A|B|C"
    assert cl.confidence == 0.86 and cl.entry_id == "a" and cl.resolved_by is None
    assert "A: wa not verified" in cl.evidence and "B: wb not verified" in cl.evidence and "C: no verifier" in cl.evidence
    assert [c.hints["stage2"] for c in cl.alternatives] == ["wa not verified", "wb not verified", "no verifier"]


def test_ladder_exactly_one_verified_takes_the_label(stub):
    stub["table"] = {"wa": (_ver("wa", False), None), "wb": (_ver("wb", True), None)}
    alts = _alts()
    alts[1].variant = "stage1-variant"                                # a stage-1 variant of an alternative stays in the tie set
    best, cl = _run(alts)
    assert best is alts[1] and cl.label == "B" and cl.level == Level.VERIFIED and cl.entry_id == "b" and cl.variant == ""
    assert 0.95 < cl.confidence <= 0.99 and cl.resolved_by == "stage2:wb" and cl.verified_by.startswith("wb:")
    assert [c.entry_id for c in cl.alternatives] == ["a", "b", "c"] and cl.alternatives[1].label == "B/stage1-variant"


def test_ladder_one_verified_and_confirmed(stub):
    stub["table"] = {"wa": (_ver("wa", True), _dem("wa", 48.0)), "wb": (_ver("wb", False), None)}
    best, cl = _run(_alts())
    assert best.entry["id"] == "a" and cl.level == Level.CONFIRMED and cl.confidence == 1.0 and cl.resolved_by == "stage3:wa"
    assert cascade.label_text(cl) == "A"
    assert stub["calls"] == ["wa"]                                    # CONFIRMED stops the search


def test_ladder_two_verified_narrows_the_tie(stub):
    stub["table"] = {"wa": (_ver("wa", True, -6.0), None), "wb": (_ver("wb", True, -9.0), None)}
    best, cl = _run(_alts())
    assert best is None and cl.level == Level.VERIFIED and cl.label == "B|A" and cl.entry_id == "b"   # verified confidence order
    assert cl.resolved_by is None and cl.confidence == pytest.approx(0.98) and "C" not in cl.label.split("|")
    assert cl.verified_by.startswith("wb:") and "wa:" in cl.verified_by
    assert [c.entry_id for c in cl.alternatives] == ["a", "b", "c"]  # the stage-1 tie set is kept


def test_ladder_two_verified_one_confirmed_wins(stub):
    stub["table"] = {"wa": (_ver("wa", True), None), "wb": (_ver("wb", True), _dem("wb", 40.0))}
    best, cl = _run(_alts())
    assert best.entry["id"] == "b" and cl.level == Level.CONFIRMED and cl.resolved_by == "stage3:wb"


def test_ladder_fixed_channel_of_another_entry_settles_the_tie(stub):
    fixed = _m2("f", 0.10, waveforms=["wf"])                          # below the runner-up floor, on its fixed channel
    stub["fixed"] = {"wf"}
    stub["table"] = {"wa": (_ver("wa", False), None), "wb": (_ver("wb", False), None), "wf": (_ver("wf", True), None)}
    best, cl = _run(_alts(), [fixed])
    assert best is fixed and cl.label == "F" and cl.level == Level.VERIFIED and cl.resolved_by == "stage2:wf"


def test_ladder_budget_says_what_was_not_tried(stub):
    stub["table"] = {"wa": (_ver("wa", False), None), "wb": (_ver("wb", True), None)}
    best, cl = _run(_alts(), max_protocols=1)
    assert best is None and cl.level == Level.CANDIDATE and stub["calls"] == ["wa"]
    assert cl.alternatives[1].hints["stage2"] == "wb not tried" and "B: wb not tried" in cl.evidence


def test_ladder_without_iq_keeps_the_stage1_tie(stub):
    best, cl = cascade.apply_ladder(T, STRONG, None, _alts(), None, alternatives=_alts())
    assert best is None and cl.level == Level.CANDIDATE and cl.label == "A|B|C" and stub["calls"] == []


def test_alternatives_column_is_json():
    cl = _tie_class()
    cl.alternatives[0].hints["eligible"] = True
    col = json.loads(cascade.alternatives_text(cl.alternatives))
    assert [x["entry"] for x in col] == ["bluetooth_bredr", "bluetooth_le"] and col[0]["eligible"] is True and col[1]["stage2"]
    assert cascade.alternatives_text([]) == ""


def test_band_only_lookup_annotation_of_a_tie():
    from nacw.pipeline import lookup
    alts = [Match(_entry("a"), 0.86, {"bandwidth"}, [], True, eligible=True), Match(_entry("b"), 0.82, set(), [], True, eligible=True)]
    row = {"_best": None, "_alternatives": alts, "estimate": "~A|B", "evidence": "ambiguous: A 0.86 vs B 0.82"}
    a = {"core:label": "signal"}
    lookup.annotate_v1(a, row)
    assert a["core:label"] == "~A|B" and a["argus:estimate_entry"] == "a" and a["argus:estimate_confidence"] == 0.86
    assert [x["entry"] for x in a["nacw:alternatives"]] == ["a", "b"]
    lookup.annotate_v1(a, {"_best": None, "_alternatives": [], "estimate": "signal", "evidence": ""})
    assert a["core:label"] == "signal" and "nacw:alternatives" not in a and "argus:estimate_entry" not in a
    assert lookup.summarize([{"capture": "c", "estimate": "~A|B"}, {"capture": "c", "estimate": "signal"}])["tied"] == 1


# ----------------------------------------------------------------------------------------------- baselines
def test_stage1_check_skips_only_the_entry_of_a_new_tie():
    from tools.evaluate_ladder_changes import compare_regions as stage1_check
    old = [{"capture": "c", "track": "0", "estimate": "signal", "entry": "", "confidence": "", "verified": "", "contradictions": "", "decoded": "", "sdw_class": "fsk"},
           {"capture": "c", "track": "1", "estimate": "signal", "entry": "", "confidence": "", "verified": "", "contradictions": "", "decoded": "", "sdw_class": "fsk"}]
    new = [dict(old[0], estimate="~A|B", entry="a", confidence="0.86", level="candidate", alternatives="[]"),
           dict(old[1], estimate="~A", entry="a", confidence="0.86", level="candidate")]
    lines, s1 = stage1_check(old, new, "t")
    assert s1 == ["c track 1 entry: '' -> 'a'"]                      # a single new label is still a stage-1 change
    assert any("c track 0: signal -> ~A|B" in x for x in lines)
    new[0]["verified"] = "symbol_rate"
    assert "c track 0 verified: '' -> 'symbol_rate'" in stage1_check(old, new, "t")[1]


PRE_5F = "421a3f9"          # the ladder baselines just before phase 5F (own-evidence attribution)


def test_pinned_ladder_baselines_keep_every_labelled_row():
    """The *_ladder files as pinned before phase 5F (git 421a3f9: phase 5F relabels rows on purpose, from each track's own
    evidence, tests/data/own_evidence_changes.md) against those of phase 2A (git BASE): no labelled row moved; signal
    rows became ties or, already settled by the ladder, now record their tie set."""
    from collections import Counter

    from tests._helpers import DATA
    from tools import evaluate_alternatives_changes as T
    try:
        T.read_at(T.BASE, "real_regions_ladder.csv")
        T.read_at(PRE_5F, "real_regions_ladder.csv")
    except Exception:                                                    # noqa: BLE001  (no git history here)
        pytest.skip(f"git revision {T.BASE} or {PRE_5F} not available")
    phase2a = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "lte_downlink", "pocsag", "flex", "itron_ert",
               "p25_phase1", "dmr", "dect", "ieee802154_oqpsk", "uat_978"}

    def wave2(r):          # a later wave's waveform reached this row's level (its own re-pin lists the row)
        w = (r.get("verified_by") or "").split(":")[0] or (r.get("decoded") or "")
        return bool(w) and w not in phase2a

    for name in ("real_regions_ladder.csv", "lut_synth_regions_ladder.csv"):
        old, new = T.read_at(T.BASE, name), T.read_at(PRE_5F, name)
        assert [(r["capture"], r["track"]) for r in old] == [(r["capture"], r["track"]) for r in new]
        cats = Counter(T.category(o, n)[0] for o, n in zip(old, new) if not wave2(n))
        assert not [c for c in cats if "must not" in c or "check" in c], cats
        assert all(c.startswith("signal -> tie") or c.startswith("labelled before, unchanged") for c in cats if c), cats


def test_ladder_a_waveform_two_alternatives_list_counts_for_both(stub):
    # a catch-all and a specific record that list the same waveform: it runs once, and its verification breaks nothing
    alts = [_m2("lmr", 0.90, waveforms=["p25"]), _m2("murs", 0.88, waveforms=["p25"])]
    stub["table"] = {"p25": (_ver("p25", False), None)}
    best, cl = _run(alts)
    assert stub["calls"] == ["p25"] and [c.hints["stage2"] for c in cl.alternatives] == ["p25 not verified", "p25 not verified"]
    stub["table"] = {"p25": (_ver("p25", True), None)}
    best, cl = _run([_m2("lmr", 0.90, waveforms=["p25"]), _m2("murs", 0.88, waveforms=["p25"])])
    assert best is None and cl.level == Level.VERIFIED and cl.label == "LMR|MURS" and cl.resolved_by is None
    stub["table"] = {"p25": (_ver("p25", True), _dem("p25", 40.0))}
    best, cl = _run([_m2("lmr", 0.90, waveforms=["p25"]), _m2("murs", 0.88, waveforms=["p25"])])
    assert best.entry["id"] == "lmr" and cl.level == Level.CONFIRMED and cl.resolved_by == "stage3:p25"   # as before: the first entry
