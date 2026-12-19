"""The per-entry library (nacw/stage1_lut/waveforms/) loads to exactly what the two-file library of f60ea81 did.

The frozen JSON files were written by the unmodified manifest_io.py of f60ea81; the git test re-reads the two
original YAML files from history when the repository has them. The only intended difference is the rename of the
per-entry `decode: [<protocol>]` lists to `waveforms: [<stage-3 id>]` (plus the list on every entry the old decoder
registry served), which `old_with_waveforms` applies to the old side.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nacw.core import library as L
from tools.dev.split_library import LIBRARY, MANIFEST, old_with_waveforms, same, verify

DATA = Path(__file__).resolve().parent / "data"


def test_library_equals_f60ea81_frozen():
    old = json.loads((DATA / "library_f60ea81.json").read_text())["library"]
    new = L.load_library()
    assert [e["id"] for e in new["entries"]] == [e["id"] for e in old["entries"]]
    assert same(old_with_waveforms(old["entries"]), new["entries"], "entries") == []
    assert same({k: v for k, v in old.items() if k != "entries"},
                {k: v for k, v in new.items() if not k.startswith("_") and k != "entries"}, "top") == []
    assert new["_library_counts"] == {"extended": 55, "new": 21}


def test_band_plan_view_equals_f60ea81_manifest():
    old = json.loads((DATA / "manifest_f60ea81.json").read_text())["manifest"]
    new = L.load_manifest()
    assert same(old["entries"], new["entries"], "entries") == []


def test_library_equals_f60ea81_from_git():
    root = Path(__file__).resolve().parents[1]
    try:
        texts = [subprocess.run(["git", "-C", str(root), "show", f"f60ea81:{n}"], check=True, capture_output=True, text=True).stdout
                 for n in (MANIFEST, LIBRARY)]
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("commit f60ea81 is not in this repository")
    assert verify(L.DEFAULT_LIBRARY, *texts) == []


def test_library_checks_clean(capsys):
    assert L.check_manifest(L.load_library()) == 0
    assert L.check_manifest(L.load_manifest()) == 0
    assert "76 entries, 0 problems" in capsys.readouterr().out


def test_every_entry_file_starts_with_its_id():
    for p in sorted(L.DEFAULT_LIBRARY.glob("*.yaml")):
        if p.name == L.INDEX_FILE:
            continue
        assert p.read_text().splitlines()[0] == f"id: {p.stem}", p.name


def test_off_air_entries_and_variants_are_never_matched(tmp_path):
    """An entry or a variant marked `status: off_air` stays in its file as the record, but neither loader returns it for
    matching: the entry is listed under `_off_air`, the variant moves to the entry's `_off_air_variants`."""
    lib = tmp_path / "waveforms"
    shutil.copytree(L.DEFAULT_LIBRARY, lib)
    p = lib / "gps_l1.yaml"                                   # an entry of the band plan: both views hold it
    p.write_text(p.read_text() + "\nstatus: off_air\noff_air_since: 2030-01-01\n")
    p = lib / "lmr_800_trunked.yaml"
    text = p.read_text()
    assert text.count("{id: edacs, suffix: EDACS, ") == 1
    p.write_text(text.replace("{id: edacs, suffix: EDACS, ", "{id: edacs, suffix: EDACS, status: off_air, off_air_since: 2030-01-01, "))
    before, after = L.load_library(), L.load_library(None, lib)
    assert [e["id"] for e in after["entries"]] == [e["id"] for e in before["entries"] if e["id"] != "gps_l1"]
    assert after["_off_air"] == ["gps_l1"] and "gps_l1" not in before["_off_air"]
    lmr = L.entry_by_id(after)["lmr_800_trunked"]
    assert [v["id"] for v in lmr["variants"]] == [v["id"] for v in L.entry_by_id(before)["lmr_800_trunked"]["variants"] if v["id"] != "edacs"]
    assert [(v["id"], v["status"], v["off_air_since"]) for v in lmr["_off_air_variants"]] == [("edacs", "off_air", "2030-01-01")]
    band_plan = L.load_manifest(lib)
    assert "gps_l1" not in {e["id"] for e in band_plan["entries"]} and band_plan["_off_air"] == ["gps_l1"]
    assert len(band_plan["entries"]) == len(L.load_manifest()["entries"]) - 1
