"""What the evidence ladder changed: every report row whose label, level or confidence moved from the pre-ladder run of
the same library, by category and count, with the reason. Writes tests/data/ladder_changes.md.

    python -m tools.evaluate_ladder_changes [--out tests/data/ladder_changes.md]

Inputs (tests/data): decode_f60ea81.json vs decode_ladder.json (the decoder round trip: the decoders did not change
between f60ea81 and the corrected library), lut_synth_regions_corrected.csv vs lut_synth_regions_ladder.csv (all tracks
of the 189 synthetic captures of the corrected library), real_regions_corrected.csv vs real_regions_ladder.csv (the nine
N320 stress captures), lut_synthetic_rows_corrected.csv vs lut_synthetic_rows_ladder.csv (the scores). The *_corrected
files are the pre-ladder code on the corrected library (phase 2B), so only the ladder's own changes show. A pre-ladder
row stands for level "decoded" when its decoder passed (confidence 0.97, 0.86 for a sync-only result) and "candidate"
otherwise. Also checks that the stage-1 columns (sdw_*, and for rows without a stage-2/3 result in either run entry,
verified, contradictions) did not move; the old 'verified' column carried the stage-3 token 'decode', which is
stripped before comparing. Since phase 2C a track that was `signal` because stage 1 could not separate two or three
records is labelled with all of them ("~A|B", entry = the first alternative): for exactly those rows the entry is not
compared (its verified and contradictions columns stay empty and are), and the check lists them.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from nacw.pipeline.artefacts import NOISE

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
LEGACY = {"adsb": "mode_s_adsb_1090", "rds": "fm_broadcast", "ble_adv": "bluetooth_le", "lte": "lte_downlink", "pocsag": "pocsag",
          "flex": "flex", "ert": "itron_ert", "p25": "p25_phase1", "dmr": "dmr", "dect": "dect", "zigbee": "ieee802154_oqpsk", "uat": "uat_978"}


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def strip_decode(v: str) -> str:
    return ";".join(x for x in (v or "").split(";") if x and x != "decode")


def old_wf(r: dict) -> str:
    return LEGACY.get(r.get("decoded", ""), r.get("decoded", ""))


def new_wf(r: dict) -> str:
    vb = r.get("verified_by", "")
    return vb.split(":")[0] if vb else ""


def md_cell(x) -> str:
    """A value inside a markdown table cell: a tie label "~A|B" keeps its bar escaped."""
    return str(x).replace("|", "\\|")


def is_tie(r: dict) -> bool:
    """An open stage-1 tie: the label names two or three records, "~A|B" (phase 2C)."""
    return "|" in r.get("estimate", "")


def category(o: dict, n: dict) -> tuple[str, str]:
    """(category, reason) of one row pair; '' when nothing moved."""
    o_dec, n_lvl = bool(o.get("decoded")), n.get("level", "")
    if o["estimate"] == "signal" and is_tie(n):
        return f"signal -> tie ({n_lvl})", "stage 1 could not separate the records; the label names them all (phase 2C)"
    same_label = o["estimate"].lstrip("~") == n["estimate"].lstrip("~")
    same_conf = o["confidence"] == n["confidence"]
    if not o_dec and n_lvl in ("candidate", "detected", ""):
        if o["estimate"] == n["estimate"] and same_conf:
            return "", ""
        if o["estimate"] == n["estimate"] and o["confidence"] and float(o["confidence"]) > 0.95 and float(n["confidence"]) == 0.95:
            return "candidate: confidence capped at 0.95", "stage-1 match only; CANDIDATE never reads above 0.95"
        return "candidate: other change", f"{o['estimate']} {o['confidence']} -> {n['estimate']} {n['confidence']}"
    if o_dec and n_lvl == "confirmed":
        if same_label:
            how = "label written bare, confidence 0.97 -> 1.0"
        elif o["entry"] == n["entry"]:
            how = f"label written bare, confidence -> 1.0, variant '{o['variant']}' -> '{n['variant']}' (named by the demodulator)"
        else:
            how = f"entry moved {o['entry']} -> {n['entry']}"
        return f"decoded -> confirmed ({new_wf(n)})", how
    if o_dec and n_lvl == "verified":
        return (f"decoded -> verified ({new_wf(n)})",
                f"pre-ladder decode had {'no' if old_wf(o) in ('dmr', 'uat_978', 'lte_downlink') else 'a weaker'} integrity check; "
                f"now {n.get('integrity_bits') or 0} bits net (< 24): {n.get('decode_summary') or n.get('verified_by', '')[:120]}")
    if o_dec and n_lvl in ("candidate", "detected", ""):
        if old_wf(o) == "lte_downlink" and o["capture"].startswith("synth_"):
            return (f"decoded -> candidate ({old_wf(o)})",
                    "PSS fold at exactly 5 ms (9600 samples at 1.92 MSps) smeared: the scenes resample with a ratio limited to "
                    "denominator 64 (modulators.resample_to), so their 5 ms period is up to 0.5 % off (real cells hold it to "
                    "0.05 ppm); the pre-ladder decoder measured the period from single PSS peaks")
        return f"decoded -> candidate ({old_wf(o)})", f"verifier did not verify: {n.get('decode_attempts', '')}"
    if not o_dec and n_lvl == "confirmed":
        where = "unlabelled box" if o["estimate"] == "signal" else f"stage-1 {o['estimate']} {o['confidence']}"
        return f"newly confirmed ({new_wf(n)})", f"{where}; " + n.get("decode_summary", "")[:120]
    if not o_dec and n_lvl == "verified":
        where = ("box left unlabelled by stage 1 (the waveform came from a runner-up entry or the fixed-channel rule), signature verified: "
                 if o["estimate"] == "signal"
                 else f"stage-1 {o['estimate']} {o['confidence']}, signature verified: ")
        return f"newly verified ({new_wf(n)})", where + n.get("verified_by", "").split(": ", 1)[-1][:110]
    return "other", f"{o['estimate']} -> {n['estimate']} ({n_lvl})"


def compare_regions(old: list[dict], new: list[dict], title: str) -> tuple[list[str], list[str]]:
    """Markdown lines of the change table, and the list of stage-1 column differences (should be empty)."""
    ko = [(r["capture"], r["track"]) for r in old]
    kn = [(r["capture"], r["track"]) for r in new]
    if ko != kn:
        return [f"## {title}", "", f"**track lists differ** ({len(ko)} pre-ladder rows, {len(kn)} ladder rows)", ""], ["track lists differ"]
    cats: dict[str, list] = defaultdict(list)
    stage1 = []
    ties = []                                           # rows whose entry moved because stage 1 now names its tie
    sdw = [c for c in old[0] if c.startswith("sdw_") and c != "sdw_seconds"]
    for o, n in zip(old, new):
        for c in sdw:
            if o.get(c, "") != n.get(c, ""):
                stage1.append(f"{o['capture']} track {o['track']} {c}: {o.get(c)!r} -> {n.get(c)!r}")
        if n.get("label_source") in ("receiver artefact", "clock interference"):
            continue                                    # phase 11A: a line of the receiver or of a clock took the track's stage-1 guess (pipeline.artefacts)
        if n.get("level") == "detected" and n.get("evidence", "").endswith("withdrawn: " + NOISE):
            continue                                    # phase 12G: stage 1 made the guess as before; its boxes held nothing (cascade.follow_noise)
        untouched = not o.get("decoded") and n.get("level") in ("candidate", "detected", "")
        if untouched:
            tie = o["estimate"] == "signal" and not o.get("entry") and is_tie(n)
            if tie:
                ties.append(f"{o['capture']} track {o['track']}: signal -> {n['estimate']} (entry {n.get('entry')!r})")
            for c in (("contradictions",) if tie else ("entry", "contradictions")):
                if o.get(c, "") != n.get(c, ""):
                    stage1.append(f"{o['capture']} track {o['track']} {c}: {o.get(c)!r} -> {n.get(c)!r}")
            if strip_decode(o.get("verified", "")) != n.get("verified", ""):
                stage1.append(f"{o['capture']} track {o['track']} verified: {o.get('verified')!r} -> {n.get('verified')!r}")
        elif o.get("entry") == n.get("entry") and strip_decode(o.get("verified", "")) != n.get("verified", ""):
            stage1.append(f"{o['capture']} track {o['track']} verified (same entry): {o.get('verified')!r} -> {n.get('verified')!r}")
        cat, why = category(o, n)
        if cat:
            cats[cat].append((o, n, why))
    n_rows = len(old)
    n_changed = sum(len(v) for v in cats.values())
    L = [f"## {title}", "", f"{n_rows} rows; {n_changed} changed label, level or confidence; {n_rows - n_changed} unchanged.", "",
         "| category | rows | reason (first rows) |", "|---|---|---|"]
    for cat in sorted(cats, key=lambda c: (-len(cats[c]), c)):
        whys = Counter(w for _, _, w in cats[cat])
        L.append(f"| {cat} | {len(cats[cat])} | " + "; ".join(f"{w} (x{k})" if k > 1 else w for w, k in whys.most_common(3)).replace("|", "/") + " |")
    L.append("")
    detail = [c for c in cats if not c.startswith("candidate: confidence capped")]
    if detail:
        L += ["Rows other than the 0.95 cap:", "", "| capture | track | pre-ladder | ladder | level | why |", "|---|---|---|---|---|---|"]
        for cat in sorted(detail):
            for o, n, why in cats[cat]:
                L.append(f"| {o['capture'][:60]} | {o['track']} | {o['estimate']} {o['confidence']} {o.get('decoded', '')} | "
                         f"{md_cell(n['estimate'])} {n['confidence']} | {n.get('level')} | {why[:160].replace('|', '/')} |")
        L.append("")
    if ties:
        L += [f"Rows whose entry moved on purpose: {len(ties)} `signal` rows of the pre-ladder run are stage-1 ties now (phase 2C); "
              "the stage-1 check compares their verified and contradicting fields, not their entry:", ""] + [f"- {x}" for x in ties] + [""]
    return L, stage1


def compare_decode(old: dict, new: dict) -> list[str]:
    L = ["## Decoder round trip (tests/test_decode_synthetic.py: the f60ea81 frames, 12 waveforms x 4 SNRs)", "",
         "| case | f60ea81 | ladder | integrity bits | why |", "|---|---|---|---|---|"]
    cnt = Counter()
    for k in sorted(new):
        name, snr = k.split("@")
        leg = next(a for a, b in LEGACY.items() if b == name)
        o = old[f"{leg}@{snr}"]
        n = new[k]
        was = "decoded (0.97)" if (o["ok"] and not o["weak"]) else ("sync-only (0.86)" if o["ok"] else ("weak sync" if o["weak"] else "no decode"))
        now = n["level"]
        cnt[(was, now)] += 1
        if name in ("dmr", "uat_978") and now == "verified":
            why = "the scenes' bursts carry a sync and random payload: no check can pass"
        elif name == "lte_downlink":
            why = "PSS / SSS identity only (no PBCH in the scenes): verified, MIB needed to confirm"
        elif name == "flex" and now == "verified":
            why = "the scenes' FIW uses the pre-2A reading (sync polarity, MSB first; on air it is the complement, LSB first): sync verified, FIW / blocks fail"
        elif now == "confirmed" and was.startswith("decoded"):
            why = f"check passed, {n.get('integrity_bits')} bits net"
        elif now == "confirmed":
            why = f"now decodes ({n.get('integrity_bits')} bits net)"
        else:
            why = f"{n.get('integrity_bits', 0)} bits net"
        L.append(f"| {k} | {was} | {now} | {n.get('integrity_bits', '-')} | {why} |")
    L += ["", "| f60ea81 -> ladder | cases |", "|---|---|"] + [f"| {a} -> {b} | {c} |" for (a, b), c in sorted(cnt.items())] + [""]
    return L


def compare_scores(old: list[dict], new: list[dict]) -> list[str]:
    """The per-capture score rows of the 189 synthetic captures (tests/test_lut_synthetic.py score())."""
    L = ["## 189 synthetic captures, scored against their truth (lut_synthetic_rows)", "",
         "| status | pre-ladder (corrected) | ladder |", "|---|---|---|"]
    co, cn = Counter(r["status"] for r in old), Counter(r["status"] for r in new)
    for k in ("exact", "parent", "tie", "signal", "wrong", "none"):
        L.append(f"| {k} | {co.get(k, 0)} | {cn.get(k, 0)} |")
    lv = Counter(r.get("level", "") for r in new)
    L += ["", "Levels reached by the scored track: " + ", ".join(f"{k} {v}" for k, v in lv.most_common()) + ".", ""]
    by_entry = defaultdict(Counter)
    for r in new:
        if r.get("level") in ("verified", "confirmed"):
            by_entry[r["entry"]][r["level"]] += 1
    if by_entry:
        L += ["| entry | verified | confirmed |", "|---|---|---|"] + [f"| {e} | {c.get('verified', 0)} | {c.get('confirmed', 0)} |" for e, c in sorted(by_entry.items())] + [""]
    moved = [(o, n) for o, n in zip(old, new) if o["status"] != n["status"]]
    if moved:
        L += ["Captures whose status moved:", ""] + [f"- {o['capture']}: {o['status']} {o['estimate']} -> {n['status']} {n['estimate']} ({n.get('level')})" for o, n in moved] + [""]
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "ladder_changes.md"))
    a = ap.parse_args()
    L = ["# Ladder changes: phase 2A against the pre-ladder outputs of the same (corrected) library", "",
         "_Generated by `python -m tools.evaluate_ladder_changes` from the pinned baselines in tests/data._", "",
         "Baselines: tests/data/*_corrected.* (pre-ladder code, corrected library, phase 2B) against tests/data/*_ladder.* "
         "(this phase on the same library); the decoder round trip against decode_f60ea81.json (decoders unchanged in 2B). "
         "A row's f60ea81 / pre-ladder 'decoded' state is level 'decoded'.", "",
         "What moves on purpose: a CANDIDATE never reads above 0.95; a decode with an integrity check of >= 24 bits net of the "
         "search is CONFIRMED (1.0, label written without `~`); a sync word or a repeated identity without a check (the legacy "
         "DMR, UAT and LTE 'decodes') is VERIFIED (confidence from the verifier's false-alarm bound, 0.95-0.99). Stage-1 columns "
         "must not move: the stage-1 check of each table lists every difference (none expected).", ""]
    all_s1 = []
    if (DATA / "decode_ladder.json").exists():
        L += compare_decode(json.loads((DATA / "decode_f60ea81.json").read_text())["cases"], json.loads((DATA / "decode_ladder.json").read_text())["cases"])
    for title, old_p, new_p in (("189 synthetic captures of the corrected library, every track (lut_synth_regions)", "lut_synth_regions_corrected.csv", "lut_synth_regions_ladder.csv"),
                                ("Nine N320 stress captures (real_regions)", "real_regions_corrected.csv", "real_regions_ladder.csv")):
        if not (DATA / new_p).exists():
            L += [f"## {title}", "", f"{new_p} not pinned yet.", ""]
            continue
        lines, s1 = compare_regions(read(DATA / old_p), read(DATA / new_p), title)
        L += lines + [f"Stage-1 columns: {'unchanged' if not s1 else f'{len(s1)} differences'}.", ""] + [f"- {x}" for x in s1[:50]] + [""]
        all_s1 += s1
    if (DATA / "lut_synthetic_rows_ladder.csv").exists():
        L += compare_scores(read(DATA / "lut_synthetic_rows_corrected.csv"), read(DATA / "lut_synthetic_rows_ladder.csv"))
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}; stage-1 differences: {len(all_s1)}")
    return 0 if not all_s1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
