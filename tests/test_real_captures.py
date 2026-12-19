"""The classifier on nine N320 OTA stress captures (M12-S detector masks, evidence ladder on).

Expected: the stage-1 columns of every track equal tests/data/real_regions_corrected.csv (the pre-ladder run of the
corrected library, docs/catalog/CORRECTIONS_APPLIED.md: SDW summary of every track; entry, verified and contradicting
fields of the tracks without a stage-2/3 result in either run; the entry of a `signal` track that is a stage-1 tie now,
"~A|B", is its first alternative's), and every track equals the evidence-ladder baseline tests/data/real_regions_ladder.csv
(label, level, confidence, ladder columns, the tie set and what settled it; re-pinned in phase 2C, which changed only the
21 Bluetooth BR/EDR | LE ties of the two 2.4 GHz captures: tests/data/alternatives_changes.md). The run of the uncorrected library at
f60ea81 is kept as tests/data/real_regions_f60ea81.csv. `data` + `slow` (0.5 to 5 minutes a capture on one core); the
100 MSps capture also needs NACW_SLOW_REAL=1. A preprocessed sweep folder whose summary points to another machine is
read with --data-root (test_data_root_finds_the_recordings: the Austin RDS stations now confirm).

    python -m pytest -m data tests/test_real_captures.py [NACW_SLOW_REAL=1]
"""
from __future__ import annotations

import os

import pytest

from nacw import cli

from tests._helpers import DATA, LADDER_COLUMNS, compare_regions, ood_roots, read_rows, sdw_columns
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


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("capture", PARAMS)
def test_real_capture_stage1_unchanged_and_ladder_pinned(capture, ota, baseline, tmp_path):
    old_by, (lad_by, sdw_cols) = baseline
    if not (ota / capture).is_dir():
        pytest.skip(f"{capture} not in {ota}")
    assert cli.main(["classify", str(ota / capture), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet", "--report-dir", str(tmp_path)]) == 0
    new = read_rows(tmp_path / "lut_regions.csv")
    _, s1 = stage1_check(old_by[capture], new, capture)
    assert s1 == []
    assert compare_regions(lad_by[capture], new, LADDER_COLUMNS + sdw_cols, map_old=False) == []


@pytest.mark.data
@pytest.mark.slow
def test_data_root_finds_the_recordings(tmp_path, capsys):
    """The preprocessed sweep names a dataset_dir of the old machine: --data-root finds the recordings, so the SDW is
    measured and the RDS of the Austin FM stations decodes."""
    pre = next((r / "lut_sweep_2026-11-10_preprocessed_m12s" for r in ood_roots() if (r / "lut_sweep_2026-11-10_preprocessed_m12s").is_dir()), None)
    if pre is None:
        pytest.skip("lut_sweep_2026-11-10_preprocessed_m12s not found")
    root = pre.parent / "lut_sweep_2026-11-10"
    assert cli.main(["classify", str(pre), "--data-root", str(root), "--select", "fm_broadcast_85", "--no-write", "--attempt-decode",
                     "--quiet", "--report-dir", str(tmp_path)]) == 0
    rows = read_rows(tmp_path / "lut_regions.csv")
    assert rows and all(r["sdw_measured"] == "True" for r in rows)
    pis = {r["decode_summary"].split()[2] for r in rows if r["decoded"] == "fm_broadcast" and r["level"] == "confirmed"
           and r["decode_summary"].startswith("RDS PI ")}
    assert {"2D2F", "114F", "2BA9"} <= pis, pis                                  # KLBJ, KAMX, KKMJ: confirmed
    assert "fm_broadcast_85" not in capsys.readouterr().err                          # no "no recording" warning for it
