"""Helpers of the tests: where the baselines and the real captures are, and how a classifier report is compared.

The baselines are outputs of the unmodified code of commit f60ea81 (*_f60ea81.*: the uncorrected library) or of the
corrected library (*_corrected.*). The decode_waveforms.py protocol names in the f60ea81 files ("rds", "adsb", ...)
are mapped to the stage-3 waveform ids before comparing; the corrected files already hold the stage-3 ids. Since
phase 2A (the evidence ladder) the stage-1 columns of the classifier runs are compared with the *_corrected files
(tools/evaluate_ladder_changes.py) and the *_ladder files pin the full rows.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from nacw.cli import LEGACY_PROTOCOLS

DATA = Path(__file__).resolve().parent / "data"
SHARED_OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")

# lut_regions.csv columns the restructure must leave identical (sdw_seconds is a run time)
REGION_COLUMNS = ["estimate", "entry", "variant", "confidence", "verified", "contradictions", "decoded"]
# ... and the evidence-ladder columns pinned by the *_ladder baselines (phase 2A), with the stage-1 tie set and what
# settled it (phase 2C), (phase 5F) what the band holds outside the track's own regions and the coexisting
# waveforms tried on it, and (phase 6B) how many of the track's boxes reach each level on their own and their labels
BOX_COLUMNS = ["boxes_confirmed", "boxes_verified", "boxes_candidate", "boxes_detected", "box_labels", "box_minority", "label_source",
               "label_share", "box_contains"]
LADDER_COLUMNS = REGION_COLUMNS + ["level", "integrity_bits", "payload", "encryption", "verified_by", "decode_attempts", "alternatives", "resolved_by",
                                   "in_band", "coexist"] + BOX_COLUMNS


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


# ------------------------------------------------------------------------------------------------ measured numbers in text
# verified_by, decode_summary and each alternative's stage-2 text print measurements of the IQ. The batched measurement
# hands stages 2 and 3 IQ cut by the Channelizer (on CuPy up to ~1e-6 from the legacy extract the baselines used), so a
# measured quantity may move in its last digits. Rule: the texts are equal after replacing every whole-word number by a
# placeholder; a number followed by a unit of measurement may differ by MEASURED_REL relative (dB: MEASURED_DB
# absolute); every other number (counts, windows, log10 Pfa, bits, identities, channel numbers) must be identical.
MEASURED_UNITS = ("Hz", "kHz", "MHz", "dB", "ppm", "s", "ms", "us", "%")
MEASURED_REL = 1e-3
MEASURED_DB = 0.05
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")
_UNIT = re.compile(r"\s?(kHz|MHz|Hz|dB|ppm|ms|us|s|%)(?![\w%])")


# The device engine (phase 8P, nacw/core/stage_engine.py) is compared with the host engine's pinned rows under the agreed
# tolerance: everything as for the batched measurement, plus every false-alarm bound printed in a text ("log10 Pfa <x>")
# within LOG10_PFA_TOL (log10). Labels, levels, counts, integrity bits, payload, encryption, alternatives, resolved_by and
# the box columns stay exact; KNOWN_DEVICE_FLIPS names the cells known to differ (a statistic on its own threshold), each
# with its reason; it is empty: no flip was found (docs/dev/reports/2026-12-21_phase8p_device_pipeline.md).
LOG10_PFA_TOL = 0.1
_LOG10_PFA = re.compile(r"log10[ _]Pfa\s*[:=]?\s*$", re.IGNORECASE)
# One count is no finding but the size of a search, counted off the IQ: the checks a verifier without a sync word made
# ("<n> checks in <m> bursts", "bits net of <n> checks": nordic_esb_2g4_gfsk, every preamble-like place of a burst). How
# many places look like a preamble turns on the last digits of the samples, so on the device engine that count may differ
# by MEASURED_REL (measured on the synthetic set, wave 3H review: 25721 -> 25705 and 16487 -> 16488 with the same frames,
# contents, bits and bound). The frames, bursts and bits beside it stay exact, and so does every count of the host engines.
_TRIES = re.compile(r" checks(?: in \d+ bursts\b|$)")
# (capture, track, column) -> (why it differs on the device, unit tolerances that replace MEASURED_REL / MEASURED_DB for
# that cell, e.g. {"dB": 0.25}; None: the pinned value is taken, a flip). Every entry is listed by the tests' `inside`.
KNOWN_DEVICE_FLIPS: dict[tuple[str, str, str], tuple[str, dict | None]] = {
    # empty. The one entry there was (the ATSC pilot SNR of the UHF TV capture, -7.6 dB on the host against -7.8 dB on
    # the device, from two FFT-length rules) went with phase 8S, which gives both backends one rule (_util.fft_len).
}


def _numbers(text: str) -> tuple[str, list[tuple[str, str | None, bool, bool]]]:
    """(text with every whole-word number replaced by '#', [(number, unit or None, is a printed log10 Pfa, is the size of a search), ...])."""
    nums, parts, pos = [], [], 0
    for m in _NUMBER.finditer(text):
        u = _UNIT.match(text, m.end())
        nums.append((m.group(0), u.group(1) if u else None, bool(_LOG10_PFA.search(text[max(0, m.start() - 16): m.start()])),
                     bool(_TRIES.match(text, m.end()))))
        parts.append(text[pos: m.start()])
        parts.append("#")
        pos = m.end()
    parts.append(text[pos:])
    return "".join(parts), nums


def measured_text_diff(a: str, b: str, log10_tol: float | None = None, unit_tol: dict | None = None) -> str | None:
    """None when the texts are equal under the rule above, else the first reason they are not. `log10_tol` (the device
    engine's rule): a number printed right after "log10 Pfa" may differ by that much, and the size of a search (_TRIES)
    by MEASURED_REL. `unit_tol` {unit: absolute
    tolerance} replaces the rule for those units (a known difference, KNOWN_DEVICE_FLIPS)."""
    if a == b:
        return None
    ta, na = _numbers(a or "")
    tb, nb = _numbers(b or "")
    if ta != tb or len(na) != len(nb):
        return "text differs beyond its numbers"
    for (x, ux, lx, tx), (y, uy, _, ty) in zip(na, nb):
        if x == y:
            continue
        if log10_tol is not None and lx and ux is None and uy is None:
            if abs(float(x) - float(y)) > log10_tol + 1e-9:
                return f"log10 Pfa {x} -> {y}"
            continue
        if log10_tol is not None and tx and ty:                   # the size of a search (_TRIES), the device engine only
            if abs(float(x) - float(y)) > MEASURED_REL * max(abs(float(x)), abs(float(y))):
                return f"{x} checks of a search -> {y}"
            continue
        if ux != uy or ux is None:
            return f"unitless number {x} -> {y}"
        fx, fy = float(x), float(y)
        if unit_tol and ux in unit_tol:
            if abs(fx - fy) > unit_tol[ux] + 1e-9:
                return f"{x} {ux} -> {y} {ux} (known difference, tolerance {unit_tol[ux]})"
            continue
        if ux == "dB":
            if abs(fx - fy) > MEASURED_DB:
                return f"{x} dB -> {y} dB"
        elif abs(fx - fy) > MEASURED_REL * max(abs(fx), abs(fy)):
            return f"{x} {ux} -> {y} {ux}"
    return None


def alternatives_diff(a: str, b: str, log10_tol: float | None = None) -> str | None:
    """`alternatives` JSON lists: every field identical except each alternative's stage-2 text (measured_text_diff)."""
    if a == b:
        return None
    try:
        la, lb = json.loads(a or "[]"), json.loads(b or "[]")
    except ValueError:
        return "not JSON"
    if len(la) != len(lb):
        return f"{len(la)} -> {len(lb)} alternatives"
    for x, y in zip(la, lb):
        if {k: v for k, v in x.items() if k != "stage2"} != {k: v for k, v in y.items() if k != "stage2"}:
            return f"alternative {x.get('entry')} differs beyond its stage-2 text"
        why = measured_text_diff(x.get("stage2", ""), y.get("stage2", ""), log10_tol)
        if why:
            return f"alternative {x.get('entry')}: {why}"
    return None


TEXT_RULE_COLUMNS = ("verified_by", "decode_summary")


def pinned_summaries_only(old: list[dict], new: list[dict], column: str = "decode_summary") -> list[dict]:
    """Copies of the `new` rows with `column` blanked wherever the pinned (`old`) row holds none. The baselines leave the
    decode summary of some confirmed rows empty on purpose (Wi-Fi: it would put network names read off the air into the
    repository), so that column is compared only where a summary is pinned; `verified_by` stays checked on every row."""
    by_old = {(r.get("capture"), r.get("track")): r for r in old}
    out = []
    for n in new:
        o = by_old.get((n.get("capture"), n.get("track")))
        m = dict(n)
        if o is not None and not o.get(column, ""):
            m[column] = ""
        out.append(m)
    return out


def batch_normalized(old: list[dict], new: list[dict], sdw_cols: list[str], conf_cols=("confidence",),
                     log10_tol: float | None = None, known: dict | None = None) -> tuple[list[dict], list[str]]:
    """Copies of the `new` rows (keyed by capture and track like `old`) in which the confidence columns within CONF_TOL
    and the SDW-summary columns within SDW_TOL take the value of the `old` row; every other column is left as
    measured. The exact comparisons of the legacy-engine tests then apply unchanged to the batched measurement.
    Returns the rows and the list of values that differed but are inside the tolerance. `log10_tol` and `known`: the
    device engine's rule (device_normalized)."""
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
            for c in TEXT_RULE_COLUMNS:                           # measured numbers printed in the stage-2/3 texts
                a, b = o.get(c), n.get(c)
                if a is not None and b is not None and a != b and measured_text_diff(a, b, log10_tol) is None:
                    m[c] = a
                    inside.append(f"{n.get('capture')} {n.get('track', '')} {c}: {a!r} -> {b!r}")
            a, b = o.get("alternatives"), n.get("alternatives")
            if a is not None and b is not None and a != b and alternatives_diff(a, b, log10_tol) is None:
                m["alternatives"] = a
                inside.append(f"{n.get('capture')} {n.get('track', '')} alternatives: stage-2 texts within the rule")
            for (cap, trk, c), (why, tol) in (known or {}).items():  # a named difference, reported
                if cap == n.get("capture") and trk == str(n.get("track", "")) and m.get(c) != o.get(c):
                    if tol is None:                                   # a flip: the pinned value
                        inside.append(f"{cap} {trk} {c}: KNOWN FLIP ({why}): {o.get(c)!r} -> {m.get(c)!r}")
                        m[c] = o.get(c)
                    elif measured_text_diff(o.get(c) or "", m.get(c) or "", log10_tol, tol) is None:
                        inside.append(f"{cap} {trk} {c}: KNOWN DIFFERENCE ({why}): {o.get(c)!r} -> {m.get(c)!r}")
                        m[c] = o.get(c)
        out.append(m)
    return out, inside


def device_normalized(old: list[dict], new: list[dict], sdw_cols: list[str], conf_cols=("confidence",)) -> tuple[list[dict], list[str]]:
    """batch_normalized under the device engine's rule (phase 8P): also every printed log10 Pfa within LOG10_PFA_TOL,
    and the cells of KNOWN_DEVICE_FLIPS take the pinned value (each listed in the returned `inside`)."""
    return batch_normalized(old, new, sdw_cols, conf_cols, log10_tol=LOG10_PFA_TOL, known=KNOWN_DEVICE_FLIPS)


# ------------------------------------------------------------------------------------------------ box summary (phase 6B)
def box_summary(box_rows: list[dict]) -> list[dict]:
    """The compact box summary of lut_boxes.csv rows: boxes counted by capture, level, label and how they were labelled
    (the form of tests/data/real_boxes_summary.csv; pipeline.boxes.summary_rows)."""
    from collections import Counter
    lv_rank = {"confirmed": 3, "verified": 2, "candidate": 1, "detected": 0}
    c = Counter((r["capture"], r["level"], r["label"], r["how"]) for r in box_rows)
    return [{"capture": k[0], "level": k[1], "label": k[2], "how": k[3], "boxes": str(n)}
            for k, n in sorted(c.items(), key=lambda kv: (kv[0][0], -lv_rank.get(kv[0][1], 0), kv[0][2], kv[0][3]))]


def compare_box_summary(old: list[dict], new: list[dict]) -> list[str]:
    """Differences of two box summaries (keyed by capture, level, label, how)."""
    ko = {(r["capture"], r["level"], r["label"], r["how"]): r["boxes"] for r in old}
    kn = {(r["capture"], r["level"], r["label"], r["how"]): r["boxes"] for r in new}
    return [f"{k}: {ko.get(k, '0')} -> {kn.get(k, '0')} boxes" for k in sorted(set(ko) | set(kn)) if ko.get(k, "0") != kn.get(k, "0")]
