"""Phase 6B: the track rows that changed against the pinned baseline, by category, and the re-pin.

    python -m tools.evaluate_box_rows --runs <report dir> [...] [--pinned tests/data/real_regions_ladder.csv]
            [--summary tests/data/real_boxes_summary.csv] [--changes tests/data/box_rows_changes_round3.md]
            [--title "Phase 6B round 3"] [--follow tests/data/box_rows_changes.md] [--write-pinned]

Each report dir holds lut_regions.csv and lut_boxes.csv of `nacw classify --attempt-decode` (the legacy stage-1 engine
for a re-pin: the engine the baselines are pinned with). Every pinned column (tests/_helpers.LADDER_COLUMNS, the
decode summary, the SDW summary) is compared; a changed row is put in one category:
  * "label from its boxes: no longer" (the baseline's label came from its boxes, the run's does not: round 3's band
    rule or the airtime x bandwidth weighting);
  * "label from its boxes: label or level changed" (both from the boxes, another label or level);
  * "label from its boxes: same label and level (texts, bits)" (both from the boxes: the share of the area in
    verified_by, the bits of the boxes that still carry the label);
  * "label from its boxes: other waveform or variant" / "... higher level" / "... was unlabelled or candidate"
    (label_source boxes, the baseline's not);
  * "joint form: verified -> confirmed" (same label, the level rose with the integrity bits);
  * "joint form: confirmed -> verified" (same label, the level fell with them: round 3's floor);
  * "joint form / Wi-Fi spans: bits and texts" (same label and level; integrity bits, verified_by, decode summary);
  * "box columns only" (boxes_*, box_labels, box_minority, label_share, box_contains);
  * wave 3B round 3: "beacon record: ..." (ism900_fhss_beacon_a's own record replaces its place in ism_900_generic's
    list: which tracks try it, their ties, in-band notes, its labels), "track
    share: its boxes are below MIN_TRACK_SHARE" (the boxes no longer relabel the track), "track share: the ladder no
    longer settles the track on a small part of it";
  * phase 10W: "emitters: a track ... takes the label of the emitters inside it" (pipeline.emitters, label_source
    emitters), "emitters: unlabelled boxes ... become candidate estimates" (only signal boxes moved, to candidate);
  * phase 11A: "receiver artefact: the track takes the label ..." (pipeline.artefacts, label_source "receiver artefact"),
    "receiver artefact or licensed band: boxes without a verified label become best guesses" (only the box counts of candidates and
    signal boxes moved, and a phase-11A label is among the box labels);
    "inherited label: boxes of the track off the emitter ... are open detections" (emitters.keep_inside);
  * "other" (anything else: listed in full, should be empty).
--follow names an earlier changes file: every row of its section "label from its boxes: was unlabelled or candidate"
is listed with the baseline's and the run's label, the confirmed boxes and the run's label_share and box_contains.
The SDW summary is never re-pinned from a run. With --write-pinned every changed row takes the run's values in the
ladder columns and the decode summary (pinned only for the waveforms whose summary names no device, SUMMARY_WAVEFORMS);
the box summary of the run's captures is rewritten.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests._helpers import (BOX_COLUMNS, LADDER_COLUMNS, batch_normalized, box_summary, read_rows,  # noqa: E402
                            sdw_columns)
from nacw.pipeline.artefacts import NOISE  # noqa: E402

LEVELS = ("confirmed", "verified", "candidate", "detected")
RANK = {"detected": 0, "candidate": 1, "verified": 2, "confirmed": 3}
TEXT = ("integrity_bits", "verified_by", "decode_summary", "payload", "encryption", "decoded")
PHASE11A = ("receiver_clock_line", "clock_interference", "spur_comb", "DC_spur_LO_leakage")
SUMMARY_WAVEFORMS = {"lte_downlink", "fm_broadcast", "bluetooth_classic", "ble_beacons_trackers", "atsc_tv"}


def _bare(x: str) -> str:
    return (x or "")[1:] if (x or "").startswith("~") else (x or "")


def renamed(r: dict) -> dict:
    """A row before phase 12G as that package writes it: a clock's line is `clock_interference`, not `receiver_clock_line`, and what a clock or a comb
    explains is so by "clock interference", not by "receiver artefact"."""
    out = {k: v.replace("receiver_clock_line", "clock_interference") if isinstance(v, str) else v for k, v in r.items()}
    if out.get("label_source") == "receiver artefact" and out.get("entry") in ("clock_interference", "receiver_spur_comb"):
        out["label_source"] = "clock interference"
    if out.get("box_labels"):                            # counts sorted by number, level and label: the new name sorts elsewhere
        parts = [p.rsplit(":", 1) for p in out["box_labels"].split(";")]
        out["box_labels"] = ";".join(f"{a}:{n}" for a, n in sorted(parts, key=lambda x: (-int(x[1]), -RANK[x[0].split(":")[0]], x[0].split(":", 1)[1])))
    return out


def category(old: dict, new: dict, cols: list[str]) -> str | None:
    diff = [c for c in cols if (old.get(c) or "") != (new.get(c) or "")]
    if not diff:
        return None
    if "receiver_clock_line" in "".join(str(old.get(c) or "") for c in cols) or old.get("label_source") == "receiver artefact":
        old = renamed(old)
        diff = [c for c in cols if (old.get(c) or "") != (new.get(c) or "")]
        if not diff:
            return "phase 12G, label text only: ~receiver_clock_line is ~clock_interference (or its source text), same level and counts"
    if old.get("level") == "candidate" and new.get("level") == "detected" and NOISE in new.get("evidence", ""):
        return "phase 12G, noise: a stage-1 guess withdrawn, its boxes hold nothing but noise"
    if set(diff) <= {"boxes_candidate", "boxes_detected", "box_labels"} and int(new.get("boxes_detected") or 0) > int(old.get("boxes_detected") or 0) \
            and int(new.get("boxes_candidate") or 0) < int(old.get("boxes_candidate") or 0):
        if new.get("entry") == "receiver_dc_spur":
            return "phase 12G, centre rule: open boxes on the tuned frequency that the leakage does not explain are open again"
        return "phase 12G, noise: some boxes of the track lose its label as an estimate, the track keeps it"
    if new.get("label_source") == "emitters":
        return "emitters: a track nothing labelled (or a candidate) takes the label of the emitters inside it"
    if new.get("label_source") in ("receiver artefact", "clock interference"):
        return ("receiver artefact: the track takes the label of the receiver's line its boxes lie on; before: "
                + ("no label" if old.get("level") in ("detected", "") else "a stage-1 guess"))
    if set(diff) <= {"boxes_candidate", "boxes_detected", "box_labels"} and any(x in new.get("box_labels", "") and x not in old.get("box_labels", "")
                                                                                for x in PHASE11A):
        return "receiver artefact or licensed band: boxes without a verified label become best guesses"
    n = lambda r, k: int(r.get(k) or 0)  # noqa: E731
    if set(diff) <= {"boxes_confirmed", "boxes_verified", "boxes_candidate", "boxes_detected", "box_labels"} and n(new, "boxes_detected") > n(old, "boxes_detected"):
        return "inherited label: boxes of the track off the emitter that labelled it are open detections"
    if set(diff) <= {"boxes_candidate", "boxes_detected", "box_labels"} and n(new, "boxes_candidate") > n(old, "boxes_candidate") \
            and "cellular_uplink" in new.get("box_labels", ""):
        return "receiver artefact or licensed band: boxes without a verified label become best guesses"
    if set(diff) <= {"boxes_candidate", "boxes_detected", "box_labels"} and n(new, "boxes_candidate") > n(old, "boxes_candidate") \
            and n(new, "boxes_candidate") + n(new, "boxes_detected") == n(old, "boxes_candidate") + n(old, "boxes_detected"):
        return "emitters: unlabelled boxes inside a verified emitter become candidate estimates"
    if old.get("label_source") == "boxes" and new.get("label_source") != "boxes" and "below the track share" in new.get("label_share", ""):
        return "track share: its boxes are below MIN_TRACK_SHARE, the track keeps its own label"
    if old.get("label_source") != "boxes" and new.get("label_source") != "boxes" and old.get("level") in ("verified", "confirmed") \
            and (RANK.get(new.get("level"), 0) < RANK[old["level"]] or _bare(old["estimate"]) != _bare(new["estimate"])) \
            and (old.get("verified_by") or "").split(":")[0] in (new.get("decode_attempts") or ""):
        return "track share: the ladder no longer settles the track on a small part of it"
    beacon = ("ism900_fhss_beacon_a", "FHSS_FSK_beacon_A")
    if any(b in (r.get(c) or "") for b in beacon for r in (old, new)
           for c in ("entry", "alternatives", "decode_attempts", "in_band", "estimate", "verified_by")):
        return "beacon record: which tracks stage 1 sends to ism900_fhss_beacon_a (entry, tie, attempts, in band)"
    if old.get("label_source") == "boxes" and new.get("label_source") != "boxes":
        return "label from its boxes: no longer"
    if old.get("label_source") == "boxes" and new.get("label_source") == "boxes" and \
            (old.get("estimate") != new.get("estimate") or old.get("level") != new.get("level")):
        return "label from its boxes: label or level changed"
    if old.get("label_source") == "boxes" and new.get("label_source") == "boxes":
        return "label from its boxes: same label and level (texts, bits)"
    if new.get("label_source") == "boxes" and old.get("label_source") != "boxes":
        if old.get("level") in ("detected", "candidate", ""):
            return "label from its boxes: was unlabelled or candidate"
        if _bare(old["estimate"]) != _bare(new["estimate"]):
            return "label from its boxes: other waveform or variant"
        return "label from its boxes: higher level"
    if set(diff) <= set(BOX_COLUMNS):
        return "box columns only"
    if _bare(old["estimate"]).split("/")[0] == _bare(new["estimate"]).split("/")[0] and RANK.get(new["level"], 0) > RANK.get(old["level"], 0) \
            and old["level"] == "verified" and new["level"] == "confirmed":
        return "joint form: verified -> confirmed"
    if _bare(old["estimate"]).split("/")[0] == _bare(new["estimate"]).split("/")[0] and old["level"] == "confirmed" \
            and new["level"] == "verified":
        return "joint form: confirmed -> verified"
    if old.get("estimate") == new.get("estimate") and old.get("level") == new.get("level") and set(diff) <= set(TEXT) | set(BOX_COLUMNS):
        return "joint form / Wi-Fi spans: bits and texts"
    return "other"


def follow(path: Path, old_by: dict, new_by: dict) -> list[str]:
    """The rows of an earlier changes file's section "label from its boxes: was unlabelled or candidate": the baseline's
    label (then) and the run's (now), with the confirmed boxes of each and the run's label_share and box_contains."""
    sec = "## label from its boxes: was unlabelled or candidate"
    keys, on = [], False
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            on = line.startswith(sec)
            continue
        if on and line.startswith("| ") and not line.startswith("| capture"):
            c = [x.strip() for x in line.strip("|").split("|")]
            keys.append((c[0], c[1]))
    if not keys:
        return []
    out = [f"## followed: the {len(keys)} rows of {path.name}, \"{sec[3:]}\"", "",
           "Then: the baseline's label, level, bits and confirmed boxes. Now: the run's, with label_source, label_share "
           "(boxes carrying the label / boxes carrying anything, and their share of the airtime x bandwidth) and "
           "box_contains (confirmed or verified events narrower than their boxes).", "",
           "| capture | track | then | confirmed boxes then | now | source now | label_share | box_contains |",
           "|---|---|---|---|---|---|---|---|"]
    tally = Counter()
    for k in keys:
        o, n = old_by.get(k, {}), new_by.get(k, {})
        same = _bare(o.get("estimate", "")) == _bare(n.get("estimate", "")) and o.get("level") == n.get("level")
        tally["same label and level" if same else f"now {n.get('level', 'missing')}"] += 1
        out.append(f"| {k[0]} | {k[1]} | {o.get('estimate')} {o.get('level')} {o.get('integrity_bits') or '-'} | "
                   f"{o.get('boxes_confirmed') or 0} | {n.get('estimate')} {n.get('level')} {n.get('integrity_bits') or '-'} | "
                   f"{n.get('label_source') or '-'} | {n.get('label_share') or '-'} | {n.get('box_contains') or '-'} |")
    out += ["", "Tally: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())), ""]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pinned", default=str(ROOT / "tests/data/real_regions_ladder.csv"))
    ap.add_argument("--summary", default=str(ROOT / "tests/data/real_boxes_summary.csv"))
    ap.add_argument("--changes", default=None)
    ap.add_argument("--title", default="Phase 6B round 3")
    ap.add_argument("--follow", default=None, help="an earlier changes file whose box-labelled rows to follow")
    ap.add_argument("--write-pinned", action="store_true")
    a = ap.parse_args(argv)
    regions, boxes = [], []
    for rd in a.runs:
        regions += read_rows(Path(rd) / "lut_regions.csv")
        boxes += read_rows(Path(rd) / "lut_boxes.csv")
    pinned = read_rows(Path(a.pinned))
    sdw = sdw_columns(list(pinned[0]))
    cols = LADDER_COLUMNS + ["decode_summary"]
    new_by = {(r["capture"], r["track"]): r for r in regions}
    caps = list(dict.fromkeys(r["capture"] for r in regions))
    changes = []                                   # (capture, track, category, old, new)
    sdw_bad = 0
    for cap in caps:
        old = [r for r in pinned if r["capture"] == cap]
        new = [r for r in regions if r["capture"] == cap]
        norm, _ = batch_normalized(old, new, sdw)
        nb = {(r["capture"], r["track"]): r for r in norm}
        for o in old:
            n = nb.get((o["capture"], o["track"]))
            if n is None:
                changes.append((cap, o["track"], "other", o, {}))
                continue
            sdw_bad += sum(1 for c in sdw if (o.get(c) or "") != (n.get(c) or ""))
            # decode summaries are pinned only for the waveforms whose summary names no device (SUMMARY_WAVEFORMS, the
            # rule since phase 5F; a summary the baseline leaves empty on purpose stays empty)
            if not o.get("decode_summary") or n.get("decoded") not in SUMMARY_WAVEFORMS:
                n = dict(n, decode_summary="")
            c = category(o, n, cols)
            if c:
                changes.append((cap, o["track"], c, o, n))
    tab = Counter((c[0], c[2]) for c in changes)
    print(f"SDW summary cells differing from the pinned rows: {sdw_bad}")
    by_cat = Counter(c[2] for c in changes)
    print("changed rows by category:", dict(by_cat))
    for cap in caps:
        t = {k[1]: v for k, v in tab.items() if k[0] == cap}
        if t:
            print(f"  {cap}: " + ", ".join(f"{k} {v}" for k, v in sorted(t.items())))
    # tracks and boxes confirmed before / after
    old_s = read_rows(Path(a.summary)) if Path(a.summary).is_file() else []
    print("| capture | tracks confirmed / verified before | after | boxes confirmed / verified before | after |")
    for cap in caps:
        o = Counter(r["level"] for r in pinned if r["capture"] == cap)
        n = Counter(r["level"] for r in regions if r["capture"] == cap)
        ob = Counter()
        for r in old_s:
            if r["capture"] == cap:
                ob[r["level"]] += int(r["boxes"])
        nbx = Counter(b["level"] for b in boxes if b["capture"] == cap)
        print(f"| {cap} | {o['confirmed']} / {o['verified']} | {n['confirmed']} / {n['verified']} | {ob['confirmed']} / {ob['verified']} | "
              f"{nbx['confirmed']} / {nbx['verified']} |")
    if a.changes:
        md = [f"# {a.title}: track rows that changed", "",
              f"Generated by tools/evaluate_box_rows.py against the baseline before {a.title.split(': ')[0]}. Columns: the "
              "label as written and the level, before -> after; the integrity bits before -> after.", ""]
        for cat in sorted(by_cat):
            md.append(f"## {cat} ({by_cat[cat]})")
            md.append("")
            md.append("| capture | track | label, level before | after | bits before -> after |")
            md.append("|---|---|---|---|---|")
            for cap, tr, c, o, n in changes:
                if c == cat:
                    md.append(f"| {cap} | {tr} | {o.get('estimate')} {o.get('level')} | {n.get('estimate')} {n.get('level')} | "
                              f"{o.get('integrity_bits') or '-'} -> {n.get('integrity_bits') or '-'} |")
            md.append("")
        if a.follow:
            md += follow(Path(a.follow), {(r["capture"], r["track"]): r for r in pinned}, new_by)
        Path(a.changes).write_text("\n".join(md) + "\n")
    if a.write_pinned:
        if any(c[2] == "other" for c in changes):
            print("refusing to re-pin: rows changed outside the expected categories", file=sys.stderr)
            for cap, tr, c, o, n in changes:
                if c == "other":
                    print("  ", cap, tr, [k for k in cols if (o.get(k) or "") != (n.get(k) or "")], file=sys.stderr)
            return 1
        ch = {(c[0], c[1]): c[4] for c in changes}
        fields = list(pinned[0].keys()) + [c for c in BOX_COLUMNS if c not in pinned[0]]
        out = []
        for r in pinned:
            n = ch.get((r["capture"], r["track"]))
            m = dict(r)
            if n is not None:
                for c in cols:                         # decode_fields are never pinned (empty in every baseline row)
                    if c in n:
                        m[c] = n[c]
            for c in BOX_COLUMNS:                       # every row carries the box columns
                nn = new_by.get((r["capture"], r["track"]))
                if nn is not None:
                    m[c] = nn.get(c, "")
            out.append(m)
        with open(a.pinned, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        if Path(a.summary).name.startswith("real_"):
            keep = [r for r in old_s if r["capture"] not in set(caps)]
            summ = box_summary([b for b in boxes if b["capture"] in {r["capture"] for r in pinned}])
            with open(a.summary, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["capture", "level", "label", "how", "boxes"])
                w.writeheader()
                w.writerows(sorted(keep + summ, key=lambda r: r["capture"]) if keep else summ)
        print(f"wrote {a.pinned} ({len(ch)} changed rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
