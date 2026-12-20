"""Phase 6B: box labels of classify runs against the pinned baselines, before / after counts, and the re-pin.

    python -m tools.evaluate_box_labels --runs <report dir> [...] [--pinned tests/data/real_regions_ladder.csv]
            [--write-pinned] [--summary tests/data/real_boxes_summary.csv] [--changes tests/data/box_labels_changes.md]

Each report dir holds lut_regions.csv and lut_boxes.csv of `nacw classify --attempt-decode` (one or more captures).
  * check: every column pinned before phase 6B (tests/_helpers.LADDER_COLUMNS without BOX_COLUMNS, the decode summary
    where one is pinned, the SDW summary) is identical to the pinned row (a batch engine's run with the rounding
    allowances of the tests, tests/_helpers.batch_normalized): the box labels change no track;
  * counts per capture: boxes at each level before (each box takes its track's level, the figure before phase 6B) and
    after (its own label), how the boxes were labelled, the boxes whose own label differs from their track's;
  * --write-pinned: the pinned rows with the new per-track columns (BOX_COLUMNS) from the runs, every other column as
    pinned; the compact box summary (capture, level, label, how, boxes); the change list.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests._helpers import (BOX_COLUMNS, LADDER_COLUMNS, batch_normalized, box_summary, compare_regions,  # noqa: E402
                            pinned_summaries_only, read_rows, sdw_columns)

LEVELS = ("confirmed", "verified", "candidate", "detected")


def _bare(label: str) -> str:
    return label[1:] if label.startswith("~") else label


def counts(regions: list[dict], boxes: list[dict]) -> dict:
    """capture -> {"before": Counter(level), "after": Counter(level), "how": Counter, "differ": Counter((track label, box label)),
    "tracks": n, "boxes": n}."""
    out: dict = {}
    lv_of = {(r["capture"], r["track"]): r for r in regions}
    for r in regions:
        out.setdefault(r["capture"], {"before": Counter(), "after": Counter(), "how": Counter(), "differ": Counter(), "tracks": 0, "boxes": 0})
        out[r["capture"]]["tracks"] += 1
    for b in boxes:
        c = out[b["capture"]]
        t = lv_of[(b["capture"], b["track"])]
        c["boxes"] += 1
        c["before"][t["level"]] += 1
        c["after"][b["level"]] += 1
        c["how"][b["how"]] += 1
        if b["level"] in ("verified", "confirmed") and t["level"] in ("verified", "confirmed") and \
                _bare(b["label"]).split("/")[0] != _bare(t["estimate"]).split("/")[0]:
            c["differ"][(t["estimate"], b["label"])] += 1
    return out


def table(cnt: dict, short=None) -> str:
    short = short or (lambda s: s)
    lines = ["| capture | tracks | boxes | before: confirmed / verified / candidate / unlabelled | after | after, how |",
             "|---|---|---|---|---|---|"]
    tot_b, tot_a = Counter(), Counter()
    for cap, c in cnt.items():
        tot_b.update(c["before"])
        tot_a.update(c["after"])
        how = ", ".join(f"{h} {n}" for h, n in c["how"].most_common())
        lines.append(f"| {short(cap)} | {c['tracks']} | {c['boxes']} | " + " / ".join(str(c["before"][k]) for k in LEVELS) + " | "
                     + " / ".join(str(c["after"][k]) for k in LEVELS) + f" | {how} |")
    lines.append(f"| **all** | {sum(c['tracks'] for c in cnt.values())} | {sum(c['boxes'] for c in cnt.values())} | "
                 + " / ".join(str(tot_b[k]) for k in LEVELS) + " | " + " / ".join(str(tot_a[k]) for k in LEVELS) + " | |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pinned", default=str(ROOT / "tests/data/real_regions_ladder.csv"))
    ap.add_argument("--write-pinned", action="store_true")
    ap.add_argument("--summary", default=str(ROOT / "tests/data/real_boxes_summary.csv"))
    ap.add_argument("--changes", default=None, help="write the counts and the differing boxes as markdown here")
    a = ap.parse_args(argv)
    regions, boxes = [], []
    for rd in a.runs:
        regions += read_rows(Path(rd) / "lut_regions.csv")
        boxes += read_rows(Path(rd) / "lut_boxes.csv")
    pinned = read_rows(Path(a.pinned))
    caps = list(dict.fromkeys(r["capture"] for r in regions))
    old_cols = [c for c in LADDER_COLUMNS if c not in BOX_COLUMNS]
    sdw = sdw_columns(list(pinned[0])) if pinned else []
    bad = []
    for cap in caps:
        old = [r for r in pinned if r["capture"] == cap]
        new = [r for r in regions if r["capture"] == cap]
        if not old:
            print(f"{cap}: not pinned (skipped in the check)")
            continue
        norm, _ = batch_normalized(old, new, sdw)              # a batch engine's run: the rounding allowances of the tests
        d = compare_regions(old, pinned_summaries_only(old, norm), old_cols + ["decode_summary"] + sdw, map_old=False)
        bad += d
        print(f"{cap}: {len(new)} tracks, {sum(1 for b in boxes if b['capture'] == cap)} boxes; pinned columns: {len(d)} differences")
    for x in bad[:20]:
        print("   ", x)
    cnt = counts(regions, boxes)
    print(table(cnt))
    for cap, c in cnt.items():
        if c["differ"]:
            print(f"{cap}: verified+ boxes whose label differs from their verified+ track: " + "; ".join(f"{t} -> {b}: {n}" for (t, b), n in c["differ"].most_common(10)))
    if a.changes:
        md = ["# Phase 6B: box labels on the real captures", "", "Generated by tools/evaluate_box_labels.py. Before: every box takes its "
              "track's level (the figure before phase 6B). After: each box's own label (lut_boxes.csv).", "", table(cnt), ""]
        for cap, c in cnt.items():
            if c["differ"]:
                md.append(f"- {cap}: verified or confirmed boxes whose waveform differs from their verified or confirmed track: "
                          + "; ".join(f"track {t} -> box {b} ({n})" for (t, b), n in c["differ"].most_common()))
        Path(a.changes).write_text("\n".join(md) + "\n")
    if a.write_pinned:
        if bad:
            print("refusing to re-pin: pinned columns differ", file=sys.stderr)
            return 1
        by_new = {(r["capture"], r["track"]): r for r in regions}
        fields = list(pinned[0].keys())
        fields += [c for c in BOX_COLUMNS if c not in fields]
        out = []
        for r in pinned:
            n = by_new.get((r["capture"], r["track"]))
            m = dict(r)
            for c in BOX_COLUMNS:
                m[c] = n[c] if n is not None else r.get(c, "")
            out.append(m)
        missing = [k for k in by_new if k[0] not in {r["capture"] for r in pinned}]
        if missing:
            print(f"note: {len(missing)} run rows of unpinned captures were not added", file=sys.stderr)
        with open(a.pinned, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        pinned_caps = {r["capture"] for r in pinned}
        summ = box_summary([b for b in boxes if b["capture"] in pinned_caps])
        old_s = read_rows(Path(a.summary)) if Path(a.summary).is_file() else []
        keep = [r for r in old_s if r["capture"] not in {b["capture"] for b in boxes}]
        with open(a.summary, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["capture", "level", "label", "how", "boxes"])
            w.writeheader()
            w.writerows(sorted(keep + summ, key=lambda r: r["capture"]) if keep else summ)
        print(f"wrote {a.pinned} ({len(out)} rows, + {', '.join(BOX_COLUMNS)}) and {a.summary} ({len(summ)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
