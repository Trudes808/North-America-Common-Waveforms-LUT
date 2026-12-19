"""Helpers of the tests: where the baselines and the real captures are, and how a classifier report is compared.

The baselines are outputs of the unmodified code of commit f60ea81 (*_f60ea81.*: the uncorrected library) or of the
corrected library (*_corrected.*). The decode_waveforms.py protocol names in the f60ea81 files ("rds", "adsb", ...)
are mapped to the stage-3 waveform ids before comparing; the corrected files already hold the stage-3 ids. Since
phase 2A (the evidence ladder) the stage-1 columns of the classifier runs are compared with the *_corrected files
(tools/evaluate_ladder_changes.py) and the *_ladder files pin the full rows.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from nacw.cli import LEGACY_PROTOCOLS

DATA = Path(__file__).resolve().parent / "data"
SHARED_OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")

# lut_regions.csv columns the restructure must leave identical (sdw_seconds is a run time)
REGION_COLUMNS = ["estimate", "entry", "variant", "confidence", "verified", "contradictions", "decoded"]
# ... and the evidence-ladder columns pinned by the *_ladder baselines (phase 2A), with the stage-1 tie set and what
# settled it (phase 2C)
LADDER_COLUMNS = REGION_COLUMNS + ["level", "integrity_bits", "payload", "encryption", "verified_by", "decode_attempts", "alternatives", "resolved_by"]


def ood_roots() -> list[Path]:
    roots = [Path(r).expanduser() for r in os.environ.get("NACW_DATA", "").split(os.pathsep) if r.strip()]
    return roots + [SHARED_OOD]


def ota_root() -> Path | None:
    for r in ood_roots():
        for cand in (r / "OTA", r):
            if cand.name == "OTA" and cand.is_dir():
                return cand
    return None


def map_protocols(value: str) -> str:
    """'rds' -> 'fm_broadcast'; 'rds:ok;flex:no' -> 'fm_broadcast:ok;flex:no' (decoded / decode_attempts columns)."""
    if not value:
        return value
    out = []
    for part in value.split(";"):
        name, _, rest = part.partition(":")
        out.append(LEGACY_PROTOCOLS.get(name, name) + (":" + rest if rest else ""))
    return ";".join(out)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sdw_columns(header: list[str]) -> list[str]:
    return [c for c in header if c.startswith("sdw_") and c != "sdw_seconds"]


def compare_regions(old: list[dict], new: list[dict], columns: list[str], map_old: bool = True) -> list[str]:
    """Row-for-row differences of two lut_regions.csv tables (keyed by capture and track) in `columns`."""
    diffs = []
    ko = [(r["capture"], r["track"]) for r in old]
    kn = [(r["capture"], r["track"]) for r in new]
    if ko != kn:
        return [f"tracks differ: {len(ko)} old vs {len(kn)} new rows; first old-only {sorted(set(ko) - set(kn))[:3]}, new-only {sorted(set(kn) - set(ko))[:3]}"]
    for a, b in zip(old, new):
        for c in columns:
            va, vb = a.get(c, ""), b.get(c, "")
            if map_old and c in ("decoded", "decode_attempts"):
                va = map_protocols(va)
            if va != vb:
                diffs.append(f"{a['capture']} track {a['track']} {c}: {va!r} -> {vb!r}")
    return diffs
