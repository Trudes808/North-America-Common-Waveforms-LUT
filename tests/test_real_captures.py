"""The classifier on nine N320 OTA stress captures (M12-S detector masks, evidence ladder on).

Expected: the stage-1 columns of every track equal tests/data/real_regions_corrected.csv (the pre-ladder run of the
corrected library, docs/catalog/CORRECTIONS_APPLIED.md: SDW summary of every track; entry, verified and contradicting
fields of the tracks without a stage-2/3 result in either run; the entry of a `signal` track that is a stage-1 tie now,
"~A|B", is its first alternative's), and every track equals the evidence-ladder baseline tests/data/real_regions_ladder.csv
(label, level, confidence, ladder columns, the tie set and what settled it, and since phase 5F the in_band and coexist
columns; re-pinned in phase 5F, when each track became labelled from its own evidence: tests/data/own_evidence_changes.md;
phase 2C's ties: tests/data/alternatives_changes.md; since phase 6B the per-track box counts boxes_* and box_labels), and the
box summary of the run (lut_boxes.csv counted by level, label and how each box was labelled) equals
tests/data/real_boxes_summary.csv. The run of the uncorrected library at
f60ea81 is kept as tests/data/real_regions_f60ea81.csv. `data` + `slow` (0.5 to 5 minutes a capture on one core); the
100 MSps capture also needs NACW_SLOW_REAL=1. A preprocessed sweep folder whose summary points to another machine is
read with --data-root (test_data_root_finds_the_recordings: the Austin RDS stations now confirm).

Each capture runs with three stage-1 measurement engines. `legacy` (measure_track per track): every assertion above,
exactly. `batch-numpy` and `batch-cupy` (stage1_lut.measure_batch; CuPy only with a GPU; in batch mode the stage-2
verifiers and stage-3 demodulators also take their IQ from the Channelizer): the same assertions with two rounding
allowances only, the confidence within tests/_helpers.CONF_TOL and the SDW summary within SDW_TOL; label, level,
entry, variant, verified / contradicting fields, integrity bits, payload, encryption, decode attempts, alternatives and
resolved_by must be identical, and verified_by, the decode summary and each alternative's stage-2 text equal under the
measured-number rule (tests/_helpers.measured_text_diff: numbers with a unit of measurement within 1e-3, dB within
0.05, every other number exact); and no batch may have fallen back to measure_track (measure_batch.FALLBACKS). Those
three run stages 2 / 3 on host arrays (`--stages host`). A fourth case, `batch-cupy-device` (phase 8P), hands stages 2
and 3 the channelizer's CuPy arrays (`--stages device`): the same assertions under the device rule
(tests/_helpers.device_normalized: also every printed log10 Pfa within 0.1; the named KNOWN_DEVICE_FLIPS, empty), and no
stage call may have failed (core.stage_engine.FALLBACKS: an exception in a verify_iq / demod_iq, an "error ..." result).
NACW_TEST_TIMINGS=<file> appends the seconds of the measurement, the ladder and the whole run of every case.

    python -m pytest -m data tests/test_real_captures.py [NACW_SLOW_REAL=1] [-k batch-numpy]

These pins are of quick mode (`nacw classify --quick`, the command's default until 2026-12-29), and every run here is made with --quick.
"""
from __future__ import annotations

import json
import os
import time

import pytest

from nacw import cli
from nacw.core import stage_engine
from nacw.core.backend import gpu_available
from nacw.stage1_lut import measure_batch as mb

from tests._helpers import (DATA, LADDER_COLUMNS, batch_normalized, box_summary, compare_box_summary, compare_regions, device_normalized,
                            ood_roots, pinned_summaries_only, read_rows, sdw_columns)
from tools.evaluate_ladder_changes import compare_regions as stage1_check

CAPTURES = ["n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1", "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1",
            "n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1",
            "n320_hdtv_uhf_499-531MHz_c515M_r31p25M_g55_ch1", "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0",
            "n320_cell850_uplink_825-835MHz_narrow_c830M_r10p24M_g60_ch1", "n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0"]
SLOW_100MSPS = "n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0"
PARAMS = [pytest.param(c, id=c.split("_")[1] + "_" + c.split("_")[2]) for c in CAPTURES] + [
    pytest.param(SLOW_100MSPS, id="ism2g4_full_100MSps",
                 marks=pytest.mark.skipif(os.environ.get("NACW_SLOW_REAL") != "1", reason="the 100 MSps capture runs only with NACW_SLOW_REAL=1"))]


def _by_capture(path):
    rows = read_rows(path)
    by = {}
    for r in rows:
        by.setdefault(r["capture"], []).append(r)
    return by, sdw_columns(list(rows[0]))


@pytest.fixture(scope="module")
def baseline():
    return _by_capture(DATA / "real_regions_corrected.csv")[0], _by_capture(DATA / "real_regions_ladder.csv")


@pytest.fixture(scope="module")
def boxes_pinned():
    by = {}
    for r in read_rows(DATA / "real_boxes_summary.csv"):
        by.setdefault(r["capture"], []).append(r)
    return by


def _check_boxes(capture, tmp_path, pinned):
    """Phase 6B: the box summary of the run (lut_boxes.csv: boxes by level, label and how) equals the pinned one, and
    every box row belongs to a track of the run."""
    boxes = read_rows(tmp_path / "lut_boxes.csv")
    tracks = {r["track"] for r in read_rows(tmp_path / "lut_regions.csv")}
    assert boxes and {b["track"] for b in boxes} <= tracks
    diffs = compare_box_summary(pinned.get(capture, []), box_summary(boxes))
    assert diffs == [], "\n".join(diffs)


# (stage-1 measurement, backend, stage-2/3 engine): the three host-stage cases are the exact reference (legacy exactly, the
# batched measurement with its rounding allowances); batch-cupy-device hands stages 2 and 3 the channelizer's CuPy
# arrays (phase 8P, core/stage_engine.py) and is compared under the device rule (tests/_helpers.device_normalized: every
# printed log10 Pfa within 0.1 besides the batch allowances; KNOWN_DEVICE_FLIPS, empty)
ENGINES = [pytest.param(("legacy", None, "host"), id="legacy"), pytest.param(("batch", "numpy", "host"), id="batch-numpy"),
           pytest.param(("batch", "cupy", "host"), id="batch-cupy", marks=pytest.mark.gpu),
           pytest.param(("batch", "cupy", "device"), id="batch-cupy-device", marks=pytest.mark.gpu)]


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("capture", PARAMS)
def test_real_capture_stage1_unchanged_and_ladder_pinned(capture, engine, ota, baseline, boxes_pinned, tmp_path, monkeypatch):
    old_by, (lad_by, sdw_cols) = baseline
    if not (ota / capture).is_dir():
        pytest.skip(f"{capture} not in {ota}")
    measure, backend, stages = engine
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    if backend:
        monkeypatch.setenv("NACW_BACKEND", backend)
    mb.reset_fallbacks()
    stage_engine.reset_fallbacks()
    clock = _time_phases(monkeypatch)
    t_start = time.perf_counter()
    assert cli.main(["classify", "--quick", str(ota / capture), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet",
                     "--report-dir", str(tmp_path), "--measure", measure, "--stages", stages]) == 0
    _record_timing(capture, measure + ("" if stages == "host" else "-" + stages), backend, clock, time.perf_counter() - t_start)
    new = read_rows(tmp_path / "lut_regions.csv")
    if measure == "legacy":
        _, s1 = stage1_check(old_by[capture], new, capture)
        assert s1 == [], "\n".join(s1)
        # the decode summary is compared wherever one is pinned (the Wi-Fi rows leave it empty on purpose), so a re-pin
        # of the ladder columns cannot leave the summary of a row behind
        diffs = compare_regions(lad_by[capture], pinned_summaries_only(lad_by[capture], new),
                                LADDER_COLUMNS + ["decode_summary"] + sdw_cols, map_old=False)
        assert diffs == [], "\n".join(diffs)
        _check_boxes(capture, tmp_path, boxes_pinned)
        return
    assert mb.fallback_count() == 0, mb.FALLBACKS["events"]           # every batch was measured by the batch path
    if stages == "device":                                             # no stage call failed on the device (phase 8P)
        assert stage_engine.fallback_count() == 0, stage_engine.fallback_events()
    norm = device_normalized if stages == "device" else batch_normalized
    new_s1, _ = norm(old_by[capture], new, sdw_cols)
    _, s1 = stage1_check(old_by[capture], new_s1, capture)
    assert s1 == [], "\n".join(s1)
    new_lad, _ = norm(lad_by[capture], new, sdw_cols)
    new_lad = pinned_summaries_only(lad_by[capture], new_lad)
    diffs = compare_regions(lad_by[capture], new_lad, LADDER_COLUMNS + ["decode_summary"] + sdw_cols, map_old=False)
    assert diffs == [], "\n".join(diffs)
    _check_boxes(capture, tmp_path, boxes_pinned)


def _time_phases(monkeypatch) -> dict:
    """Seconds spent in the stage-1 measurement and in the evidence ladder (stages 2 / 3) of one classify run."""
    from nacw.pipeline import cascade
    clock = {"measure_s": 0.0, "ladder_s": 0.0}

    def timed(fn, key):
        def w(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                clock[key] += time.perf_counter() - t
        return w
    monkeypatch.setattr(cascade, "measure_all", timed(cascade.measure_all, "measure_s"))
    monkeypatch.setattr(cascade, "apply_ladder", timed(cascade.apply_ladder, "ladder_s"))
    monkeypatch.setattr(cascade, "run_ladders", timed(cascade.run_ladders, "ladder_s"))      # phase 8P: the grouped ladder
    return clock


def _record_timing(capture: str, measure: str, backend, clock: dict, total: float) -> None:
    """With NACW_TEST_TIMINGS=<file>: one JSON line per run (capture, engine, measurement / ladder / total seconds)."""
    path = os.environ.get("NACW_TEST_TIMINGS")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"capture": capture, "engine": measure + ("-" + backend if backend else ""),
                                "measure_s": round(clock["measure_s"], 2), "ladder_s": round(clock["ladder_s"], 2),
                                "total_s": round(total, 2)}) + "\n")


@pytest.mark.data
@pytest.mark.slow
def test_data_root_finds_the_recordings(tmp_path, capsys):
    """The preprocessed sweep names a dataset_dir of the old machine: --data-root finds the recordings, so the SDW is
    measured and the RDS of the Austin FM stations decodes."""
    pre = next((r / "lut_sweep_2026-11-10_preprocessed_m12s" for r in ood_roots() if (r / "lut_sweep_2026-11-10_preprocessed_m12s").is_dir()), None)
    if pre is None:
        pytest.skip("lut_sweep_2026-11-10_preprocessed_m12s not found")
    root = pre.parent / "lut_sweep_2026-11-10"
    assert cli.main(["classify", "--quick", str(pre), "--data-root", str(root), "--select", "fm_broadcast_85", "--no-write", "--attempt-decode",
                     "--quiet", "--report-dir", str(tmp_path)]) == 0
    rows = read_rows(tmp_path / "lut_regions.csv")
    assert rows and all(r["sdw_measured"] == "True" for r in rows)
    pis = {r["decode_summary"].split()[2] for r in rows if r["decoded"] == "fm_broadcast" and r["level"] == "confirmed"
           and r["decode_summary"].startswith("RDS PI ")}
    assert {"2D2F", "114F", "2BA9"} <= pis, pis                                  # KLBJ, KAMX, KKMJ: confirmed
    assert "fm_broadcast_85" not in capsys.readouterr().err                          # no "no recording" warning for it
