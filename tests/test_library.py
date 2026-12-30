"""The per-entry library (nacw/stage1_lut/waveforms/): the corrected library, and its exact difference from f60ea81.

Frozen states in tests/data:
  library_f60ea81.json / manifest_f60ea81.json      what the two-file library of commit f60ea81 loaded to (unmodified
                                                     manifest_io.py): the library before the research corrections
  library_corrected.json / manifest_corrected.json  the corrected library (docs/catalog/CORRECTIONS_APPLIED.md), as
                                                     nacw.core.library loads it
  library_corrections_applied.json                  every leaf that differs between the two (entry, key path, old value,
                                                     new value) with the corrections responsible

The packaged library must load to the corrected state exactly, and its difference from f60ea81 must be exactly the
listed corrections: a change that is not a listed correction, or a listed correction that is missing, fails. The
split itself (two files of f60ea81 -> one file per entry, commit PRE_CORRECTION) is still checked from git history.
`decode: [<protocol>]` of the old files is `waveforms: [<stage-3 id>]` here (old_with_waveforms applies the rename).
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import pytest

from nacw.core import library as L
from tools.dev.split_library import LIBRARY, MANIFEST, old_with_waveforms, same, verify

DATA = Path(__file__).resolve().parent / "data"
ROOT = Path(__file__).resolve().parents[1]
PRE_CORRECTION = "ebd0f8a"          # the per-entry library as split from f60ea81, before the corrections
ABSENT = "<absent>"

# Records added to the library after the frozen states (the audit trail: a record cannot appear silently). The frozen
# records keep being compared field by field; each record here must exist, be a library-only record (`new: true`,
# outside the band-plan view) and pass its own check (test_added_records_* below).
ADDED_SINCE_FREEZE = {
    "ism900_fhss_beacon_a": "wave 3B round 3 (2026-12-22): the unidentified 9.6 kBd FHSS 2-FSK beacon of ISM 900, its hop grid as the raster",
    "receiver_clock_line": "phase 11A (2026-12-22): steady lines of the radios' and the bench's clocks, by the grids measured on the wide looks",
    "clock_interference": "phase 12G (2026-12-23): split off receiver_clock_line: clock lines that come in through the port or whose source is unknown",
    "receiver_image": "phase 17A (2026-12-24): the receiver's copy of an emission at the mirrored frequency (pipeline.images)",
    "pulses_3450": "phase 14N (2026-12-23): split off cell_cband_tdd: 3450-3550 MHz, which cellular TDD and federal radars share",
    "sirius_xm_repeater": "burst of 2026-12-27: the repeaters of satellite radio on their published centres, apart from the satellites (sirius_xm)",
    "cell_3450_tdd": "phase 14P (2026-12-23): the carrier of that band, named by its verified SS/PBCH block only (tier C, nr_fr1_dl)",
    "expresslrs_2g4": "wave 3J (2026-12-26): ExpressLRS radio control, LoRa of 812.5 kHz on its 1 MHz raster",
    "cv2x_pc5": "burst of 2026-12-27: the LTE-V2X sidelink in 5895-5925 MHz, a band no record covered",
    "wifi_halow": "2026-12-27: IEEE 802.11ah in 902-928 MHz, named by its verified PPDUs or a frame check only (tier C)",
    "dsrc_80211p": "burst of 2026-12-27: clause 17 OFDM at half clock, 5850-5925 MHz",
    "public_safety_4940": "burst of 2026-12-27: clause 17 OFDM at half clock, 4940-4990 MHz",
    "lte_laa_b46": "burst of 2026-12-27: LTE licensed-assisted access in the sub-bands of band 46 that laa_5g does not hold",
    "glonass_l1": "burst of 2026-12-27: the GLONASS L1 carriers, under the noise (glonass_l1of)",
    "galileo_e1": "burst of 2026-12-27: the Galileo E1 open service, under the noise (galileo_e1_os)",
}
# no waveform: pipeline.artefacts names the first two, pipeline.images the third, pipeline.leftovers the fourth
ARTEFACTS = {"receiver_clock_line": "receiver_artifact", "receiver_image": "receiver_artifact", "clock_interference": "unintentional_emitter", "pulses_3450": "unknown"}


def flat_diff(old_entries: list[dict], new_entries: list[dict]) -> list[dict]:
    """Every leaf that differs between two entry lists: {entry, path ("a/b/c"), old, new}; dicts are walked key by key,
    lists and scalars are compared whole (type included), a missing key or entry is "<absent>"."""
    out = []
    ob, nb = {e["id"]: e for e in old_entries}, {e["id"]: e for e in new_entries}

    def rec(eid, path, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in list(a) + [k for k in b if k not in a]:
                rec(eid, path + [k], a.get(k, ABSENT), b.get(k, ABSENT))
        elif type(a) is not type(b) or a != b:
            out.append({"entry": eid, "path": "/".join(path), "old": a, "new": b})

    for eid in list(ob) + [i for i in nb if i not in ob]:
        rec(eid, [], ob.get(eid, ABSENT), nb.get(eid, ABSENT))
    return out


def _json(x):
    return json.loads(json.dumps(x))


# waveforms of the twelve that a record lists only since the freeze
LISTED_SINCE_FREEZE = {("public_safety_700", "p25_phase1"): "wave 3C (2026-12-24): the 700 MHz P25 record named no waveform, so nothing there could be verified"}
# parts of a frozen record that it holds only since the freeze: (record, key, part) -> (value, why)
PARTS_SINCE_FREEZE = {("atsc3_tv", "raster", "more_offsets_hz"): ([177.0e6, 79.0e6], "wave 3F (2026-12-25): 473 + 6 k MHz misses every VHF television channel")}
# whole fields of a frozen record that it holds only since the freeze: (record, field) -> why
TRUTH_REPAIRS = "truth repairs of 2026-12-29: "
FIELDS_SINCE_FREEZE = {("lora_us915", "grid"): TRUTH_REPAIRS + "LoRa off LoRaWAN's raster is asked for",
                       **{(r, "shown_as"): TRUTH_REPAIRS + "a verified format names itself" for r in ("wifi_2g4", "wifi_5g", "wifi_6e", "ism_900_generic")},
                       ("drone_link_ofdm", "shown_as"): TRUTH_REPAIRS + "802.11 on a 5 MHz channel is Wi-Fi"}
PHASE2A_IDS = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "lte_downlink", "pocsag", "flex", "itron_ert",
               "p25_phase1", "dmr", "dect", "ieee802154_oqpsk", "uat_978"}


def _phase2a_waveforms(entries: list[dict]) -> list[dict]:
    """The entries with their `waveforms:` lists cut back to the twelve phase-2A ids (the frozen states predate the
    wave-2 waveforms, which only add ids to these lists; a list left empty is dropped, as the frozen entry has none).
    `coexist:` / `coexist_rare:` (phase 4S, round 2: which of those waveforms are present together) are treated the
    same way: they only name wave-2 ids today, so they are cut to nothing and dropped."""
    out = []
    for e in entries:
        e = dict(e)
        e.pop("synth_more", None)                        # wave 3C: further synthetic captures, no part of the record's facts
        for rid, key in FIELDS_SINCE_FREEZE:
            if e["id"] == rid:
                del e[key]                               # (listed and gone from the record: a KeyError)
        for (rid, key, part), (value, _) in PARTS_SINCE_FREEZE.items():
            if e["id"] == rid:
                assert e[key][part] == value
                e[key] = {k: v for k, v in e[key].items() if k != part}
        for key in ("waveforms", "coexist", "coexist_rare"):
            if key in e:
                keep = [w for w in e[key] if w in PHASE2A_IDS and (e["id"], w) not in LISTED_SINCE_FREEZE]
                if keep:
                    e[key] = keep
                else:
                    del e[key]
        out.append(e)
    return out


def _frozen_only(entries: list[dict]) -> list[dict]:
    """The entries of a loaded library without the records added since the freeze (ADDED_SINCE_FREEZE)."""
    return [e for e in entries if e["id"] not in ADDED_SINCE_FREEZE]


def test_added_records_are_listed():
    """Every record the library holds is a frozen one or listed in ADDED_SINCE_FREEZE, and every listed one exists."""
    want = {e["id"] for e in json.loads((DATA / "library_corrected.json").read_text())["library"]["entries"]}
    got = {e["id"] for e in L.load_library()["entries"]}
    assert got - want == set(ADDED_SINCE_FREEZE), "a record appeared without being listed (or a listed one is missing)"
    assert not (set(ADDED_SINCE_FREEZE) & want)


def test_added_records_are_library_only_and_name_registered_waveforms():
    from nacw.core import registry
    lib = L.entry_by_id(L.load_library())
    band_plan = {e["id"] for e in L.load_manifest()["entries"]}
    for rid in ADDED_SINCE_FREEZE:
        e = lib[rid]
        assert e.get("new") is True and rid not in band_plan
        assert e["source"] and e.get("notes")
        assert bool(e.get("waveforms")) != (rid in ARTEFACTS) and (rid not in ARTEFACTS or e["service"] == ARTEFACTS[rid])
        for w in e.get("waveforms", []):
            assert registry.verifier(w) is not None and registry.demodulator(w) is not None and registry.synth(w) is not None, w


def test_added_record_ism900_fhss_beacon_a_matches_its_waveform():
    """The beacon's record carries the waveform's own grid (raster, band edges at the outer channels) and rate, so
    stage 1 reaches its hop boxes and the splitter cuts wide boxes on the grid."""
    from nacw.core import fhss_beacon as fb
    e = L.entry_by_id(L.load_library())["ism900_fhss_beacon_a"]
    assert e["raster"]["spacing_hz"] == pytest.approx(fb.GRID_STEP, abs=1e-3)
    assert e["raster"]["offset_hz"] == pytest.approx(fb.GRID_F0, abs=1e-3)
    lo, hi = e["freq_ranges_hz"][0]
    assert lo < fb.GRID_F0 + fb.K_LO * fb.GRID_STEP and hi > fb.GRID_F0 + fb.K_HI * fb.GRID_STEP
    assert hi - lo < 1.05 * (fb.K_HI - fb.K_LO + 1) * fb.GRID_STEP
    assert e["descriptor"]["symbol_rate_hz"][0]["value"] == pytest.approx(fb.RATE, rel=1e-4)
    assert e["waveforms"] == ["ism900_fhss_beacon_a"]
    assert "unidentified" in e["name"].lower() and "unidentified" in e["notes"].lower()
    assert "ism900_fhss_beacon_a" not in L.entry_by_id(L.load_library())["ism_900_generic"].get("waveforms", [])


def test_library_equals_corrected_frozen():
    want = json.loads((DATA / "library_corrected.json").read_text())["library"]
    new = L.load_library()
    assert [e["id"] for e in _frozen_only(new["entries"])] == [e["id"] for e in want["entries"]]
    assert same(want["entries"], _json(_phase2a_waveforms(_frozen_only(new["entries"]))), "entries") == []
    assert same({k: v for k, v in want.items() if k != "entries"},
                _json({k: v for k, v in new.items() if (not k.startswith("_") or k == "_off_air") and k != "entries"}), "top") == []
    assert new["_library_counts"] == {"extended": 55, "new": 21 + len(ADDED_SINCE_FREEZE)}


def test_band_plan_view_equals_corrected_frozen():
    want = json.loads((DATA / "manifest_corrected.json").read_text())["manifest"]
    assert same(want["entries"], _json(L.load_manifest()["entries"]), "entries") == []


def test_difference_from_f60ea81_is_exactly_the_applied_corrections():
    old = json.loads((DATA / "library_f60ea81.json").read_text())["library"]
    new = L.load_library()
    new_entries = _frozen_only(new["entries"])
    assert [e["id"] for e in new_entries] == [e["id"] for e in old["entries"]]   # nothing removed or reordered; additions listed
    assert same({k: v for k, v in old.items() if k != "entries"},
                {k: v for k, v in new.items() if not k.startswith("_") and k != "entries"}, "top") == []
    listed = json.loads((DATA / "library_corrections_applied.json").read_text())["changes"]
    got = flat_diff(old_with_waveforms(old["entries"]), _json(_phase2a_waveforms(new_entries)))
    key = lambda d: (d["entry"], d["path"])
    assert sorted(map(key, got)) == sorted(map(key, listed))
    want = {key(d): (d["old"], d["new"]) for d in listed}
    for d in got:
        assert same(list(want[key(d)]), [d["old"], d["new"]], f"{d['entry']}/{d['path']}") == []
    applied = set(re.findall(r"\bC\d{3}\b", (ROOT / "docs" / "catalog" / "CORRECTIONS_APPLIED.md").read_text()))
    assert all(d["corrections"] and set(d["corrections"]) <= applied for d in listed)


def test_band_plan_difference_from_f60ea81_is_the_band_plan_part_of_the_corrections():
    old = json.loads((DATA / "manifest_f60ea81.json").read_text())["manifest"]
    new = L.load_manifest()
    band_plan_ids = {e["id"] for e in old["entries"]}
    listed = json.loads((DATA / "library_corrections_applied.json").read_text())["changes"]
    want = sorted((d["entry"], d["path"]) for d in listed
                  if d["entry"] in band_plan_ids and d["path"].split("/")[0] not in L._DESCRIPTOR_LAYER_KEYS + ("_off_air_variants",))
    got = sorted((d["entry"], d["path"]) for d in flat_diff(old["entries"], _json(new["entries"])))
    assert got == want


def test_split_from_f60ea81_from_git():
    """The two files of f60ea81 load to library_f60ea81.json, and the per-entry folder of PRE_CORRECTION (the split
    before the corrections) loads to exactly what they do, apart from decode -> waveforms."""
    try:
        texts = [subprocess.run(["git", "-C", str(ROOT), "show", f"f60ea81:{n}"], check=True, capture_output=True, text=True).stdout
                 for n in (MANIFEST, LIBRARY)]
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", PRE_CORRECTION, "nacw/stage1_lut/waveforms"], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commits f60ea81 / {PRE_CORRECTION} are not in this repository")
    with tempfile.TemporaryDirectory() as td:
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(td, filter="data")
        assert verify(Path(td) / "nacw" / "stage1_lut" / "waveforms", *texts) == []
        (Path(td) / MANIFEST).write_text(texts[0])
        (Path(td) / LIBRARY).write_text(texts[1])
        old = L.load_library(Path(td) / MANIFEST, Path(td) / LIBRARY)
    frozen = json.loads((DATA / "library_f60ea81.json").read_text())["library"]
    assert same(frozen["entries"], _json(old["entries"]), "entries") == []


def test_library_checks_clean(capsys):
    assert L.check_manifest(L.load_library()) == 0
    assert L.check_manifest(L.load_manifest()) == 0
    assert f"{76 + len(ADDED_SINCE_FREEZE)} entries, 0 problems" in capsys.readouterr().out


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


def test_noaa_apt_is_off_the_air():
    """C067: NOAA-15 / 18 / 19 were decommissioned in 2025; the APT variant of vhf_satellite_137 is kept as the record."""
    e = L.entry_by_id(L.load_library())["vhf_satellite_137"]
    assert [v["id"] for v in e["variants"]] == ["lrpt", "orbcomm"]
    assert [(v["id"], v["status"], v["off_air_since"]) for v in e["_off_air_variants"]] == [("apt", "off_air", "2025-08-19")]
    assert "status: off_air, off_air_since: 2025-08-19" in (L.DEFAULT_LIBRARY / "vhf_satellite_137.yaml").read_text()
