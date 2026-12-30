"""Phase 20A: the label in the detection annotation (nacw.core.annotation, core.sigmf_io.write_recording / write_labels, `nacw classify --out-dir /
--in-place`, `nacw check-annotations`): the input stays as it is, both ways of writing give the same annotations, a second run changes nothing, masks
and snippets get one annotation per box, every `how` has a basis, and everything written keeps to the published schema.

The runs of the command are of quick mode (--quick); what the default writes more is tested in test_thorough.py.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nacw import cli
from nacw.core import annotation as an
from nacw.core.types import Classification, DemodResult, Event, Level, Payload, VerifyResult
from nacw.integrations.argus.loop import LEVELS, SnippetLabel
from nacw.pipeline import artefacts, boxes, emitters, images, leftovers, tighten
from tests._argus import cut_frames, write_sink
from tests.test_argus_loop import follower, lib, scene  # noqa: F401  (fixtures)
from tests.test_emitters import DUR, FRAME, recording
from tests.test_emitters import FS as RATE
from tests.test_live_scenario import FC, FS
from tests.test_pipeline_ladder import _ble_capture

FM = 95.0e6
BOX = (94.45e6, 95.75e6)


def boxes_of(path: Path) -> list[dict]:
    with open(path / "lut_boxes.csv", newline="") as f:
        return list(csv.DictReader(f))


def classify(inp, report, *extra) -> int:
    """The detector's boxes as they came (`--no-tighten`): this file is about their labels; the tight ones are tests/test_tighten.py's."""
    return cli.main(["classify", "--quick", str(inp), "--attempt-decode", "--no-tighten", "--quiet", "--report-dir", str(report), *extra])


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def checked(p: Path) -> dict:
    assert an.check_file(p) == []
    return load(p)


@pytest.fixture(scope="module")
def stations(tmp_path_factory):
    """Two FM stations 800 kHz apart in noise: the samples, once."""
    return recording(tmp_path_factory.mktemp("iq"), "fm", FM, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])


def fm_folder(folder: Path, iq: Path, annotated: bool = True, masks: bool = False) -> Path:
    """The recording as a detector's user has it: a link to the samples, metadata with one merged box per frame (or none, and mask arrays)."""
    folder.mkdir(parents=True)
    (folder / "fm.sigmf-data").symlink_to(iq)
    n = int(FRAME * RATE)
    anns = [{"core:sample_start": k * n, "core:sample_count": n, "core:freq_lower_edge": BOX[0], "core:freq_upper_edge": BOX[1], "core:label": "burst",
             "other:note": k} for k in range(int(DUR / FRAME))] if annotated else []
    if annotated:                                          # a remark without edges is no detection
        anns.insert(3, {"core:sample_start": 2 * n, "core:sample_count": 0, "core:comment": "somebody's remark"})
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": RATE, "core:version": "1.0.0", "core:extensions": [{"name": "other", "version": "1.0.0", "optional": True}]},
            "captures": [{"core:sample_start": 0, "core:frequency": FM}], "annotations": anns}
    (folder / "fm.sigmf-meta").write_text(json.dumps(meta))
    if masks:
        cols, rows, k = 256, 64, int(DUR / FRAME)
        m = np.zeros((k, rows, cols), dtype=np.uint8)
        c = [int((f - FM + RATE / 2) / RATE * cols) for f in BOX]
        m[:, :, c[0]:c[1]] = 1
        m[4, 10:20, 5:9] = 1                               # and a box over noise
        (folder / "masks").mkdir()
        np.savez(folder / "masks" / "M.npz", cols=cols, rows=rows, packed=np.packbits(m, axis=-1), frame_index=np.arange(k), frame_samples=n)
    return folder


# ------------------------------------------------------------------------------------------------ files
def test_the_input_stays_and_both_ways_of_writing_agree(stations, tmp_path, capsys):
    src = fm_folder(tmp_path / "in", stations)
    before = snapshot(src)
    assert classify(src / "fm.sigmf-meta", tmp_path / "r") == 0
    assert snapshot(src) == before
    out = tmp_path / "r" / "annotated" / "fm.sigmf-meta"
    j = checked(out)
    assert [p.name for p in out.parent.iterdir()] == ["fm.sigmf-meta"]                              # no data file, no temporary file
    assert [x["name"] for x in j["global"]["core:extensions"]] == ["other", "nacw"] and j["captures"] == load(src / "fm.sigmf-meta")["captures"]
    assert j["global"]["nacw:run"]["options"]["attempt_decode"] is True and "/" not in json.dumps(j["global"]["nacw:run"])
    came = [a for a in j["annotations"] if a.get("nacw:source") == "detector"]
    mine = [a for a in j["annotations"] if a.get("nacw:source") == "emitter_search"]
    rows = boxes_of(tmp_path / "r")
    assert len(came) == len(rows) == 25 and {a["argus:detector_label"] for a in came} == {"burst"}
    assert [a["other:note"] for a in came] == list(range(25))                                       # what others wrote stays
    assert [a for a in j["annotations"] if "nacw:source" not in a] == [load(src / "fm.sigmf-meta")["annotations"][3]]
    for r in rows:                                                                                    # the CSV's index counts the detector's annotations and remarks
        a = an.detector_annotations(j)[int(r["annotation"])]
        assert (a["core:label"], a["nacw:level"], a["nacw:label_type"], a["nacw:basis"]) == (r["label"], r["level"], r["label_type"], r["basis"])
        assert str(a.get("nacw:log10_pfa", "")) == r["log10_pfa"] and str(a.get("nacw:integrity_bits", "")) == r["integrity_bits"]
    # the stations have regions of their own, and the boxes over them say so
    assert {round((a["core:freq_lower_edge"] + a["core:freq_upper_edge"]) / 2e6, 1) for a in mine if a["nacw:waveform"] == "fm_broadcast"} == {94.7, 95.5}
    assert all(a["nacw:own_evidence"] and "nacw:log10_pfa" in a and 0 < a["core:sample_count"] <= DUR * RATE for a in mine)
    edges = {(a["core:freq_lower_edge"], a["core:freq_upper_edge"]) for a in mine}
    assert {(e["f_lo"], e["f_hi"]) for a in came for e in a["nacw:emitters"]} <= edges
    assert [a["core:sample_start"] for a in j["annotations"]] == sorted(a["core:sample_start"] for a in j["annotations"])
    # a second run leaves the file as it is, date included
    was = out.read_bytes()
    assert classify(src / "fm.sigmf-meta", tmp_path / "r") == 0
    assert out.read_bytes() == was
    # in place: the same annotations, and again nothing doubled on a second run
    assert classify(src / "fm.sigmf-meta", tmp_path / "r2", "--in-place") == 0
    k = checked(src / "fm.sigmf-meta")
    assert k["annotations"] == j["annotations"] and not (tmp_path / "r2" / "annotated").exists()
    was = snapshot(src)
    assert classify(src / "fm.sigmf-meta", tmp_path / "r3", "--in-place") == 0
    assert snapshot(src) == was
    # ... and what stands in the labels does not steer a run: every one of them wrong, the result is the same
    for a in k["annotations"]:
        if an.has_edges(a):
            a["core:label"], a["nacw:level"] = "~LTE", "confirmed"
    (src / "fm.sigmf-meta").write_text(json.dumps(k))
    assert classify(src / "fm.sigmf-meta", tmp_path / "r4") == 0
    assert checked(tmp_path / "r4" / "annotated" / "fm.sigmf-meta")["annotations"] == j["annotations"]
    assert boxes_of(tmp_path / "r4") == rows == boxes_of(tmp_path / "r3")
    # the detector's boxes only
    assert classify(src / "fm.sigmf-meta", tmp_path / "r5", "--no-added-regions", "--out-dir", str(tmp_path / "o5")) == 0
    assert checked(tmp_path / "o5" / "fm.sigmf-meta")["annotations"] == [a for a in j["annotations"] if not an.is_added(a)]
    # the command
    capsys.readouterr()
    assert cli.main(["check-annotations", str(tmp_path / "r"), str(src / "fm.sigmf-meta")]) == 1      # the labels made wrong above
    assert "2 files checked, 1 with errors" in capsys.readouterr().out
    assert cli.main(["check-annotations", str(tmp_path / "r")]) == 0


def test_masks_get_one_annotation_per_box(stations, tmp_path):
    src = fm_folder(tmp_path / "in", stations, annotated=False, masks=True)
    before = snapshot(src)
    assert classify(src, tmp_path / "r", "--masks", "M") == 0
    assert snapshot(src) == before
    out = tmp_path / "r" / "annotated" / "fm.sigmf-meta"
    j, rows = checked(out), boxes_of(tmp_path / "r")
    came = [a for a in j["annotations"] if a["nacw:source"] == "detector"]
    assert len(came) == len(rows) == 26 and {a["nacw:detections"] for a in came} == {"masks:M"}
    assert {a["core:label"] for a in came} >= {"signal"} and any(a["nacw:source"] == "emitter_search" for a in j["annotations"])
    by = {(a["nacw:track"]["track"], a["nacw:box"]["box"]): a for a in came}
    for r in rows:
        a = by[int(r["track"]), int(r["box"])]
        assert (a["core:label"], a["nacw:level"], a["nacw:basis"]) == (r["label"], r["level"], r["basis"])
        assert abs(a["core:sample_start"] / RATE - float(r["t0_s"])) < 1e-6 and abs(a["core:freq_lower_edge"] - float(r["f_lo_hz"])) < 0.1
    was = out.read_bytes()
    assert classify(src, tmp_path / "r", "--masks", "M") == 0 and out.read_bytes() == was
    # in place: the recording's own metadata gets them, once
    for _ in range(2):
        assert classify(src, tmp_path / "r2", "--masks", "M", "--in-place") == 0
        assert checked(src / "fm.sigmf-meta")["annotations"] == j["annotations"]
    # and that file is then an annotated recording like any other: its boxes are the detector's
    assert classify(src / "fm.sigmf-meta", tmp_path / "r3") == 0
    k = checked(tmp_path / "r3" / "annotated" / "fm.sigmf-meta")
    assert sum(not an.is_added(a) for a in k["annotations"]) == 26


def test_no_write_and_folders_that_would_be_overwritten(stations, tmp_path, capsys):
    src = fm_folder(tmp_path / "in", stations)
    before = snapshot(src)
    assert classify(src / "fm.sigmf-meta", tmp_path / "r", "--no-write", "--no-measure") == 0
    assert not [p for p in (tmp_path / "r").rglob("*") if p.is_dir() or p.suffix not in (".csv", ".json")]
    (tmp_path / "link").symlink_to(src)
    for extra in (["--out-dir", str(src)], ["--out-dir", str(tmp_path / "link")], ["--in-place", "--no-write"], ["--in-place", "--out-dir", str(tmp_path / "o")]):
        with pytest.raises(SystemExit):
            classify(src / "fm.sigmf-meta", tmp_path / "r6", *extra)
    assert snapshot(src) == before and not (tmp_path / "r6").exists()


def snippet_folder(root: Path) -> Path:
    """A preprocess_dataset.py folder without its recording: two snippets of one capture, one of them of two detections."""
    cap = root / "cap" / "cap"
    (cap / "snippets").mkdir(parents=True)
    (root / "preprocess_summary.json").write_text("{}")
    g = {"core:datatype": "ci16_le", "core:sample_rate": 100e6, "core:version": "1.0.0"}
    (cap / "cap.source.sigmf-meta").write_text(json.dumps({"global": g, "captures": [{"core:sample_start": 0, "core:frequency": 98e6}], "annotations": []}))
    with open(cap / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "sample_start", "freq_lower_edge_hz", "label"])
        for k, los in enumerate(([94.6e6], [94.6e6, 101.0e6])):
            anns = [{"core:sample_start": 0, "core:sample_count": 1000, "core:freq_lower_edge": lo, "core:freq_upper_edge": lo + 200e3, "core:label": "signal",
                     "wfgt:frame_number": k + 1, "wfgt:orig_sample_start": (k + 1) * 2359296, "wfgt:orig_sample_count": 500000} for lo in los]
            (cap / "snippets" / f"cap_f{k}.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": 250e3, "core:version": "1.0.0"},
                                                                               "captures": [{"core:sample_start": 0, "core:frequency": 94.7e6}], "annotations": anns}))
            for lo in los:
                w.writerow([f"cap_f{k}.sigmf-data", 0, lo, "signal"])
    return root


def test_snippets_get_one_file_for_the_recording_or_their_own_in_place(tmp_path):
    root = snippet_folder(tmp_path / "pre")
    before = snapshot(root)
    assert classify(root, tmp_path / "r") == 0
    assert snapshot(root) == before
    j = checked(tmp_path / "r" / "annotated" / "cap.sigmf-meta")
    assert j["global"]["core:sample_rate"] == 100e6 and len(j["annotations"]) == len(boxes_of(tmp_path / "r")) == 3
    assert [(a["core:sample_start"], a["core:sample_count"]) for a in j["annotations"]] == [(2359296, 500000)] + 2 * [(2 * 2359296, 500000)]
    assert {a["nacw:detections"] for a in j["annotations"]} == {"snippets"}
    for _ in range(2):
        assert classify(root, tmp_path / "r2", "--in-place") == 0
        got = [a for p in sorted((root / "cap" / "cap" / "snippets").iterdir()) for a in checked(p)["annotations"]]
        assert [a["core:label"] for a in got] == [a["core:label"] for a in j["annotations"]] and {a["core:sample_count"] for a in got} == {1000}
        with open(root / "cap" / "cap" / "manifest.csv", newline="") as f:
            assert [r["label"] for r in csv.DictReader(f)] == [a["core:label"] for a in got]


def test_a_decode_is_hard_and_the_look_up_keeps_to_the_schema_too(tmp_path):
    meta, _ = _ble_capture(tmp_path / "cap")
    assert classify(meta, tmp_path / "r", "--split-wide") == 0
    a = checked(tmp_path / "r" / "annotated" / "ble_test.sigmf-meta")["annotations"][0]
    assert a["nacw:label_type"] == "hard" and not a["core:label"].startswith("~") and a["nacw:basis"] in ("decoded_here", "identity_elsewhere")
    assert a["nacw:integrity_bits"] >= 24 and a["nacw:payload"] == "clear" and a["nacw:own_evidence"] == (a["nacw:basis"] == "decoded_here")
    assert classify(meta, tmp_path / "r", "--in-place") == 0
    assert cli.main(["lookup", str(meta), "--quiet", "--report-dir", str(tmp_path / "r2")]) == 0      # over the classifier's labels: none of them stays
    b = checked(meta)["annotations"][0]
    assert b["nacw:label_type"] in ("soft", "unknown") and "nacw:integrity_bits" not in b and "nacw:track" not in b


# ------------------------------------------------------------------------------------------------ the definition
HOWS = {*boxes.HOWS, tighten.HOW_SLICE, emitters.HOW_EMITTER, emitters.HOW_PIECE, artefacts.HOW_ARTEFACT, artefacts.HOW_CLOCK, leftovers.HOW_BAND, leftovers.HOW_SHARED}


def test_every_how_has_a_basis():
    assert set(an.HOW_BASIS) == HOWS and images.ENTRY == an.RECEIVER_IMAGE
    source = "".join(p.read_text() for p in Path(boxes.__file__).parent.glob("*.py"))
    assert set(re.findall(r'^HOW_[A-Z_]+ = "([^"]+)"', source, re.M)) - {emitters.HOW_AVERAGED, emitters.HOW_PLAN} <= HOWS     # a new one has to be mapped here
    for how in HOWS:
        for lv in Level:
            b = an.basis_of(how, lv.name.lower())
            assert b in an.BASES and (b == "none") == (lv == Level.DETECTED or how in (boxes.HOW_NONE, boxes.HOW_CONTAINS))
    assert an.basis_of("receiver artefact", "candidate", images.ENTRY) == "rule_receiver_image"


def test_the_schema_the_code_and_the_page_say_the_same():
    p = an.load_schema()["$defs"]["annotation"]["properties"]
    assert p["nacw:basis"]["enum"] == list(an.BASES) and p["nacw:source"]["enum"] == list(an.SOURCES) and p["nacw:label_type"]["enum"] == list(an.LABEL_TYPES)
    assert p["nacw:payload"]["enum"] == [x.value for x in Payload] and p["nacw:level_text"]["enum"] == list(LEVELS.values())
    page = (Path(an.__file__).parents[2] / "docs" / "ANNOTATIONS.md").read_text()
    assert all(f"`{k}`" in page for k in [*p, *an.BASES, *an.HOW_BASIS])
    for block in re.findall(r"```json\n(.*?)```", page, re.S):                                      # the worked examples pass the check
        a = json.loads(block)
        meta = {"global": an.declare({}, an.run_info("x", {"entries": []}, {}, {})), "annotations": [a]}
        assert an.check_meta(meta) == []


def label(**kw) -> dict:
    a = {"core:sample_start": 0, "core:sample_count": 5, "core:freq_lower_edge": 1.0, "core:freq_upper_edge": 2.0,
         **an.label_fields("~A", "verified", "matched_here", confidence=0.97, log10_pfa=-8.123)}
    a.update(kw)
    return {k: v for k, v in a.items() if v is not None}


@pytest.mark.parametrize("change,says", [
    ({}, None), ({"nacw:label_type": "hard"}, "is not hard"), ({"nacw:level": "confirmed"}, "soft at level confirmed"), ({"nacw:basis": "a hunch"}, "none of"),
    ({"nacw:confidence": 1.2}, "outside"), ({"nacw:confidence": None}, "without nacw:confidence"), ({"nacw:payload": "hello"}, "none of"),
    ({"nacw:new": 1}, "not in the schema"), ({"core:sample_start": 1.5}, "not integer"), ({"core:freq_upper_edge": 0.5}, "out of order"),
    ({"nacw:level": "candidate"}, "a bound"), ({"nacw:source": "split"}, "disagree"), ({"nacw:own_evidence": False}, "without own_evidence"),
    ({"nacw:level": None}, "missing"), ({"nacw:log10_pfa": float("nan")}, "finite"), ({"other:key": 1}, None)])
def test_the_check_finds_what_is_wrong(change, says):
    meta = {"global": an.declare({}, an.run_info("x", {"entries": []}, {}, {})), "annotations": [label(**change)]}
    errs = an.check_meta(meta)
    assert errs == [] if says is None else any(says in e for e in errs), errs


def test_a_file_without_the_extension_or_the_run_fails(tmp_path):
    p = tmp_path / "x.sigmf-meta"
    p.write_text(json.dumps({"global": {}, "annotations": [label()]}))
    assert len(an.check_file(p)) == 3 and cli.main(["check-annotations", str(p)]) == 1
    p.write_text('{"global": {}, "annotations": [{"x": NaN}]}')
    assert "cannot be read" in an.check_file(p)[0]
    assert an.declare({"core:extensions": {"other": "1.0"}}, {})["core:extensions"] == {"other": "1.0", "nacw": an.SCHEMA_VERSION}


def test_a_guess_carries_no_bound_whatever_was_tried():
    assert not {"nacw:log10_pfa", "nacw:integrity_bits"} & set(an.label_fields("~A", "candidate", "track_estimate", confidence=0.5, log10_pfa=-9.0, bits=30))
    a = an.label_fields("A", "confirmed", "decoded_here", confidence=1.0, log10_pfa=-np.inf, bits=np.float64(48.04))
    assert a["nacw:log10_pfa"] == -9999.0 and a["nacw:integrity_bits"] == 48.0


def test_the_region_of_a_split_child():
    reg = SimpleNamespace(t0=0.1, dur=0.2, f_lo=1.0e6, f_hi=1.1e6)
    v = VerifyResult("wa", attempted=True, verified=True, log10_pfa=-9.0, events=[Event(0.15, 0.16, 1.0e6, 1.1e6)])
    d = DemodResult("wa", attempted=True, ok=True, integrity_bits=40.0)
    cl = Classification(label="A", level=Level.CONFIRMED, confidence=1.0, waveform_id="wa", verify=[v], demod=[d], payload=Payload.CLEAR, attempts=[("wa", Level.CONFIRMED)])
    row = {"_region": reg, "_class": cl, "level": "confirmed", "estimate": "A", "entry": "rec", "track": "7.2", "evidence": "sub-channel 2 of track 7"}
    a = an.split_annotation(row, {"rate": 10e6, "n_total": 2_500_000})
    assert (a["core:sample_start"], a["core:sample_count"]) == (1_000_000, 1_500_000)                # cut at the recording's end
    assert (a["nacw:basis"], a["nacw:log10_pfa"], a["nacw:integrity_bits"], a["nacw:split"]) == ("decoded_here", -9.0, 40.0, {"part": "7.2", "of_track": 7})
    v.events[0] = Event(0.5, 0.6, 1.0e6, 1.1e6)            # found in its channel at another time
    b = an.split_annotation(row, {"rate": 10e6, "n_total": None})
    assert (b["nacw:basis"], b["nacw:own_evidence"]) == ("emission_slice", False)
    guess = {**row, "level": "candidate", "estimate": "~A", "_class": Classification(label="A", level=Level.CANDIDATE, confidence=0.6)}
    c = an.split_annotation(guess, {"rate": 10e6, "n_total": None})
    assert (c["nacw:basis"], c["nacw:label_type"]) == ("parameter_match", "soft")
    meta = {"global": an.declare({}, an.run_info("x", {"entries": []}, {}, {})), "annotations": [a, b, c]}
    assert an.check_meta(meta) == []


# ------------------------------------------------------------------------------------------------ the live side
def test_what_the_live_loop_says_in_the_same_words():
    def x(**kw):
        return SnippetLabel("f", 1, 0, 1.0, 2.0, 0.0, 0.1, **kw)
    hard = an.snippet_fields(x(label="A", level="confirmed", confidence=1.0, waveform="wa", payload="clear", entry="E1"))
    soft = an.snippet_fields(x(label="~A", level="confirmed", confidence=0.95, waveform="wa", entry="E1", also=["~B"]))
    image = an.snippet_fields(x(label="~receiver_image", level="best guess", confidence=0.7, evidence="the image of ..."))
    none = an.snippet_fields(x())
    packet, piece = (an.snippet_fields(x(label="~A", level="confirmed", confidence=0.95, waveform="wa", entry="E1", basis=b)) for b in ("packet_here", "emitter_piece"))
    early = an.snippet_fields(x(label="~A", level="best guess", confidence=0.5, entry="E1", basis="packet_here"))      # evidence belongs to verified and above
    assert [(a["nacw:label_type"], a["nacw:basis"], a["nacw:own_evidence"]) for a in (packet, piece, early)] == [
        ("soft", "packet_here", True), ("soft", "emitter_piece", False), ("soft", "channel_entry", False)]
    assert [(a["nacw:label_type"], a["nacw:basis"], a["nacw:own_evidence"]) for a in (hard, soft, image, none, an.snippet_fields(None))] == [
        ("hard", "decoded_here", True), ("soft", "channel_entry", False), ("soft", "rule_receiver_image", False), ("unknown", "none", False), ("unknown", "none", False)]
    assert soft["nacw:level"] == "confirmed" and soft["nacw:also"] == ["~B"] and soft["nacw:payload"] == "not_attempted" and "nacw:log10_pfa" not in hard
    where = {"core:sample_start": 0, "core:sample_count": 1, "core:freq_lower_edge": 1.0, "core:freq_upper_edge": 2.0}
    meta = {"global": an.declare({}, an.run_info("x", {"entries": []}, {}, {})), "annotations": [{**where, **a} for a in (hard, soft, image, none, packet, piece, early)]}
    assert an.check_meta(meta) == []
    for bad, says in ((dict(packet, **{"nacw:own_evidence": False}), "without own_evidence"), ({k: v for k, v in packet.items() if k != "nacw:level_text"}, "packet_here"),
                      ({k: v for k, v in piece.items() if k != "nacw:level_text"}, "soft at level confirmed"), (dict(early, **{"nacw:basis": "packet_here", "nacw:own_evidence": True}), "packet_here")):
        errs = an.check_meta({"global": meta["global"], "annotations": [{**where, **bad}]})
        assert any(says in e for e in errs), errs


def test_the_follower_s_sidecars_keep_to_the_schema(lib, scene, tmp_path):  # noqa: F811
    x, bx = scene
    sink, out = tmp_path / "sink", tmp_path / "out"
    for f, ss in cut_frames(x, FS, FC, bx).items():
        for k, s in enumerate(ss):
            write_sink(sink, [s], name=f"snip_ch0_f{f}_s{k}")
    follower(lib, sink, out, once=True, budget_fraction=50.0).run()
    files = sorted((out / "labels").iterdir())
    kinds = {a["nacw:label_type"] for p in files for a in checked(p)["annotations"]}
    assert files and kinds & {"soft", "hard"}
    assert cli.main(["check-annotations", str(out)]) == 0
