"""The evidence ladder in the pipeline: `nacw classify --attempt-decode` on small SigMF captures made from the test
transmitters, the report columns, the SigMF annotations and the manifest.csv label columns.

  * a BLE advertising capture: the track is CONFIRMED, its label is written bare, confidence 1.0, the ladder columns
    are filled and every stage-1 column is still there;
  * a DMR channel whose bursts carry random payload (the scenes' sync-only frames): VERIFIED, never confirmed, `~`;
  * without --attempt-decode the same track stays a CANDIDATE with its confidence capped at 0.95;
  * write_labels finds the per-capture manifest.csv where preprocess_dataset.py nests it (<root>/<cap>/<cap>/) and
    writes nacw:level / confidence / waveform / payload next to the argus:* keys.

The runs of the command are of quick mode (--quick, without --attempt-decode the look-up alone); the default is tested in test_thorough.py.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from nacw import cli
from nacw.core.sigmf_io import manifest_files, write_labels
from nacw.pipeline import cascade
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import add_noise, frac_delay
from nacw.synth.waveforms.bluetooth_le import SYNTH as BLE
from nacw.synth.waveforms.dmr import dmr_burst_symbols


def _write_sigmf(folder: Path, stem: str, iq: np.ndarray, fs: float, fc: float, boxes: list[tuple[float, float]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    iq.astype(np.complex64).tofile(folder / f"{stem}.sigmf-data")
    anns = [{"core:sample_start": 0, "core:sample_count": len(iq), "core:freq_lower_edge": lo, "core:freq_upper_edge": hi,
             "core:label": "signal"} for lo, hi in boxes]
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": fs, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": fc}], "annotations": anns}
    p = folder / f"{stem}.sigmf-meta"
    p.write_text(json.dumps(meta, indent=1))
    return p


def _ble_capture(tmp: Path) -> Path:
    rng = np.random.default_rng(5)
    x, truth = BLE.frames(rng)
    y = add_noise(x, BLE.fs, BLE.bw_hz, 25.0, rng)
    fc = truth["fc_hz"]
    return _write_sigmf(tmp, "ble_test", y, BLE.fs, fc, [(fc - 0.9e6, fc + 0.9e6)]), truth


def _dmr_sync_only_capture(tmp: Path) -> Path:
    rng = np.random.default_rng(6)
    fs = 250e3
    buf = np.zeros(int(0.5 * 48e3), dtype=np.complex64)
    t = 0.005
    while t + 0.0275 < 0.5:
        x = sm.cpm(dmr_burst_symbols("BS_data", rng), 4800.0, 48e3, 0.81, None, 4)
        n0 = int(t * 48e3)
        buf[n0: n0 + int(0.0275 * 48e3)] += x[: int(0.0275 * 48e3)]
        t += 0.030
    up = sm.resample_to(buf, 48e3, fs)
    up = frac_delay(up, 0.0)
    fc = 462.5e6
    y = add_noise(up, fs, 12.5e3, 25.0, rng)
    return _write_sigmf(tmp, "dmr_test", y, fs, fc, [(fc - 6e3, fc + 6e3)])


def _rows(report: Path) -> list[dict]:
    with open(report / "lut_regions.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_ble_track_is_confirmed_and_written_bare(tmp_path):
    meta, truth = _ble_capture(tmp_path / "cap")
    assert cli.main(["classify", "--quick", str(meta), "--attempt-decode", "--no-write", "--quiet", "--report-dir", str(tmp_path / "r")]) == 0
    rows = _rows(tmp_path / "r")
    r = max(rows, key=lambda r: float(r["bw_hz"]))
    assert r["level"] == "confirmed", r
    assert not r["estimate"].startswith("~") and r["estimate"].startswith("Bluetooth"), r["estimate"]
    assert float(r["confidence"]) == 1.0
    assert float(r["integrity_bits"]) >= 24 and r["payload"] == "clear"
    assert r["verified_by"].startswith("bluetooth_le:") and r["decoded"] == "bluetooth_le"
    assert truth["mac"] in r["decode_fields"]
    for col in ("sdw_class", "verified", "contradictions", "entry", "v1_confidence", "runner_up", "decode_attempts"):
        assert col in r


def test_without_stages_the_candidate_is_capped(tmp_path):
    meta, _ = _ble_capture(tmp_path / "cap")
    assert cli.main(["classify", "--quick", str(meta), "--no-write", "--quiet", "--report-dir", str(tmp_path / "r")]) == 0
    for r in _rows(tmp_path / "r"):
        if r["estimate"] != "signal":
            assert r["level"] == "candidate" and r["estimate"].startswith("~") and float(r["confidence"]) <= 0.95


def test_sync_only_dmr_is_verified_not_confirmed(tmp_path):
    meta = _dmr_sync_only_capture(tmp_path / "cap")
    assert cli.main(["classify", "--quick", str(meta), "--attempt-decode", "--no-write", "--quiet", "--report-dir", str(tmp_path / "r")]) == 0
    rows = [r for r in _rows(tmp_path / "r") if "dmr" in r["decode_attempts"]]
    assert rows, "the DMR stages were not tried"
    for r in rows:
        assert r["level"] != "confirmed" and r["estimate"].startswith("~")
    assert any(r["level"] == "verified" and r["verified_by"].startswith("dmr:") for r in rows)


def test_write_labels_annotations_and_nested_manifest(tmp_path):
    root = tmp_path / "pre"
    cap = root / "ble_test" / "ble_test"
    meta, _ = _ble_capture(cap)
    (cap / "ble_test.source.sigmf-meta").write_text(meta.read_text())
    with open(cap / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sample_start", "freq_lower_edge_hz", "label"])
        w.writeheader()
        a0 = json.loads(meta.read_text())["annotations"][0]
        w.writerow({"file": "ble_test.sigmf-data", "sample_start": 0, "freq_lower_edge_hz": a0["core:freq_lower_edge"], "label": "signal"})
    assert manifest_files(root) == [cap / "manifest.csv"]
    from nacw.core.library import load_library
    from nacw.core.sigmf_io import regions_from_sigmf
    caps = regions_from_sigmf(meta, None)
    tracks, rows, _, _ = cascade.run_capture("ble_test", caps["ble_test"], load_library(), 0.10, quiet=True, attempt_decode=True)
    n = write_labels(rows, root, cascade.annotate)
    assert n >= 1
    ann = json.loads(meta.read_text())["annotations"][0]
    assert ann["nacw:level"] == "confirmed" and ann["nacw:confidence"] == 1.0 and ann["nacw:waveform"] == "bluetooth_le"
    assert ann["nacw:payload"] == "clear" and not ann["core:label"].startswith("~")
    assert ann["argus:decode"]["protocol"] == "bluetooth_le" and ann["argus:detector_label"] == "signal"
    assert ann["argus:estimate_confidence"] == 1.0
    # phase 6B: the annotation's label is its own box's; the track's row is nacw:track
    assert ann["nacw:box"]["how"] in ("own events", "identity-linked") and ann["nacw:track"]["level"] == "confirmed"
    with open(cap / "manifest.csv", newline="") as f:
        assert next(csv.DictReader(f))["label"] == ann["core:label"]
