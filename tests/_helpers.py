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


# ------------------------------------------------------------------------------------------------ batch measurement
# Decisions of the batched measurement (stage1_lut.measure_batch) against the pinned baselines: these columns must
# be identical (confidence within CONF_TOL); the SDW summary columns may move by measurement rounding (SDW_TOL).
DECISION_COLUMNS = ["estimate", "entry", "variant", "verified", "contradictions", "decoded"]
CONF_TOL = 0.005
# per summary column: (relative, absolute) tolerance; columns not listed must be identical
SDW_TOL = {"sdw_obw99_hz": (2e-2, 0.0), "sdw_dev_hz": (1e-4, 1.0), "sdw_chirp_hz_s": (1e-3, 0.0), "sdw_snr_db": (0.0, 0.11),
           "sdw_carrier_db": (0.0, 0.11), "sdw_edge_db": (0.0, 0.11), "sdw_hd_db": (0.0, 0.11), "sdw_env_cv": (0.0, 1.1e-3),
           "sdw_sq_spacing": (1e-3, 0.0), "sdw_abs2_line": (1e-3, 0.0), "sdw_finst_line": (1e-3, 0.0)}


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return None


def compare_decisions(old: list[dict], new: list[dict], sdw_cols: list[str], map_old: bool = True) -> tuple[list[str], list[str]]:
    """(decision differences, SDW-summary differences beyond SDW_TOL) of two lut_regions.csv tables."""
    ko = [(r["capture"], r["track"]) for r in old]
    kn = [(r["capture"], r["track"]) for r in new]
    if ko != kn:
        return [f"tracks differ: {len(ko)} old vs {len(kn)} new rows"], []
    dec, sdw = [], []
    for a, b in zip(old, new):
        for c in DECISION_COLUMNS:
            va, vb = a.get(c, ""), b.get(c, "")
            if map_old and c == "decoded":
                va = map_protocols(va)
            if va != vb:
                dec.append(f"{a['capture']} track {a['track']} {c}: {va!r} -> {vb!r}")
        ca, cb = a.get("confidence", ""), b.get("confidence", "")
        if (ca == "") != (cb == "") or (ca and abs(float(ca) - float(cb)) > CONF_TOL):
            dec.append(f"{a['capture']} track {a['track']} confidence: {ca!r} -> {cb!r}")
        for c in sdw_cols:
            va, vb = a.get(c, ""), b.get(c, "")
            if va == vb:
                continue
            fa, fb = _num(va), _num(vb)
            rel, ab = SDW_TOL.get(c, (None, None))
            if rel is not None and fa is not None and fb is not None and abs(fa - fb) <= ab + rel * max(abs(fa), abs(fb)):
                continue
            sdw.append(f"{a['capture']} track {a['track']} {c}: {va!r} -> {vb!r}")
    return dec, sdw


def batch_normalized(old: list[dict], new: list[dict], sdw_cols: list[str], conf_cols=("confidence",)) -> tuple[list[dict], list[str]]:
    """Copies of the `new` rows (keyed by capture and track like `old`) in which the confidence columns within CONF_TOL
    and the SDW-summary columns within SDW_TOL take the value of the `old` row; every other column is left as
    measured. The exact comparisons of the legacy-engine tests then apply unchanged to the batched measurement.
    Returns the rows and the list of values that differed but are inside the tolerance."""
    by_old = {(r.get("capture"), r.get("track")): r for r in old}
    out, inside = [], []
    for n in new:
        o = by_old.get((n.get("capture"), n.get("track")))
        m = dict(n)
        if o is not None:
            for c in conf_cols:
                a, b = o.get(c, ""), n.get(c, "")
                if a != b and a and b and _num(a) is not None and _num(b) is not None and abs(float(a) - float(b)) <= CONF_TOL:
                    m[c] = a
                    inside.append(f"{n.get('capture')} {n.get('track', '')} {c}: {a} -> {b}")
            for c in sdw_cols:
                a, b = o.get(c, ""), n.get(c, "")
                if a == b:
                    continue
                fa, fb = _num(a), _num(b)
                rel, ab = SDW_TOL.get(c, (None, None))
                if rel is not None and fa is not None and fb is not None and abs(fa - fb) <= ab + rel * max(abs(fa), abs(fb)):
                    m[c] = a
                    inside.append(f"{n.get('capture')} {n.get('track', '')} {c}: {a} -> {b}")
        out.append(m)
    return out, inside
