"""The classifier on nine N320 OTA stress captures (M12-S detector masks, decoders on) reproduces the pinned run row for row.

Expected: tests/data/real_regions_corrected.csv, written by `nacw classify <OTA>/<capture> --masks M12S --no-write
--attempt-decode --quiet` with the corrected library (docs/catalog/CORRECTIONS_APPLIED.md): per track the same
estimate, entry, variant, confidence, verified and contradicting fields, SDW summary and decoded waveform with the legacy
measurement (`--measure legacy`); with the batched measurement (`--measure batch`, NumPy and, with a GPU, CuPy) the
same decisions, the confidence within 0.005 and the SDW summary within its rounding tolerance. The run of the
uncorrected library at f60ea81 is kept as tests/data/real_regions_f60ea81.csv (old protocol names; every row that
differs is explained in CORRECTIONS_APPLIED.md). `data` + `slow` (0.5 to 4 minutes a capture on one core); the 100 MSps
capture (5 minutes or more) also needs NACW_SLOW_REAL=1. A preprocessed sweep
folder whose summary points to another machine is read with --data-root (test_data_root_finds_the_recordings).

    python -m pytest -m data tests/test_real_captures.py [NACW_SLOW_REAL=1]
"""
from __future__ import annotations

import os

import pytest

from nacw import cli

from nacw.core.backend import gpu_available
from tests._helpers import DATA, REGION_COLUMNS, compare_decisions, compare_regions, ood_roots, read_rows, sdw_columns

CAPTURES = ["n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1", "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1",
            "n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1",
            "n320_hdtv_uhf_499-531MHz_c515M_r31p25M_g55_ch1", "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0",
            "n320_cell850_uplink_825-835MHz_narrow_c830M_r10p24M_g60_ch1", "n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0"]
SLOW_100MSPS = "n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0"
PARAMS = [pytest.param(c, id=c.split("_")[1] + "_" + c.split("_")[2]) for c in CAPTURES] + [
    pytest.param(SLOW_100MSPS, id="ism2g4_full_100MSps",
                 marks=pytest.mark.skipif(os.environ.get("NACW_SLOW_REAL") != "1", reason="the 100 MSps capture runs only with NACW_SLOW_REAL=1"))]


@pytest.fixture(scope="module")
def baseline():
    rows = read_rows(DATA / "real_regions_corrected.csv")
    by = {}
    for r in rows:
        by.setdefault(r["capture"], []).append(r)
    return by, sdw_columns(list(rows[0]))


# the stage-1 measurement engine: legacy (measure_track per track) must reproduce every column; batch
# (stage1_lut.measure_batch, NumPy and, with a GPU, CuPy) the same decisions, the confidence within 0.005 and the SDW
# summary within its rounding tolerance (tests/_helpers.SDW_TOL)
ENGINES = [pytest.param(("legacy", None), id="legacy"), pytest.param(("batch", "numpy"), id="batch-numpy"),
           pytest.param(("batch", "cupy"), id="batch-cupy", marks=pytest.mark.gpu)]


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("capture", PARAMS)
def test_real_capture_matches_corrected(capture, engine, ota, baseline, tmp_path, monkeypatch):
    by, sdw_cols = baseline
    if not (ota / capture).is_dir():
        pytest.skip(f"{capture} not in {ota}")
    measure, backend = engine
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    if backend:
        monkeypatch.setenv("NACW_BACKEND", backend)
    assert cli.main(["classify", str(ota / capture), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet",
                     "--report-dir", str(tmp_path), "--measure", measure]) == 0
    new = read_rows(tmp_path / "lut_regions.csv")
    old = by[capture]
    if measure == "legacy":
        assert compare_regions(old, new, REGION_COLUMNS + sdw_cols, map_old=False) == []
    else:
        dec, sdw = compare_decisions(old, new, sdw_cols, map_old=False)
        assert dec == [] and sdw == [], (dec, sdw)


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
    rds = [r["decode_summary"] for r in rows if r["decoded"] == "fm_broadcast"]
    assert len(rds) >= 3 and all(s.startswith("RDS PI ") for s in rds), rds       # 2026-12-19: KLBJ, KAMX, KKMJ
    assert "fm_broadcast_85" not in capsys.readouterr().err                          # no "no recording" warning for it
