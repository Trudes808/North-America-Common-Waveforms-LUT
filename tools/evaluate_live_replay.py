"""Replay real captures through the live loop and compare with the file pipeline (phase 4S report tables).

    python tools/evaluate_live_replay.py --out <dir> --play <capture> [--play <capture> ...] [--loops 3]
        [--budget-fraction 20] [--split-wide] [--file-json <file-mode json>] [--run-file-mode]

A <capture> is an OTA stress-capture folder (M12-S masks) or `<preprocessed dir>::<stem substring>::<data root>` for
the sweep. Several --play give a retune sequence (each played --loops times, in order); repeat a capture to return
to it. Writes to <dir>: replay.json (frames, plays, snapshot, trace), ledger.json / .csv / .md, summary.md (the
tables), file_mode.json when the file pipeline was run.

Tables: per play (detections, share explained at once, attempts and seconds of stage 1 and of stages 2 / 3, the file
pipeline's on the same recording); time to first label per channel; backlog over time; the final ledger against the
pinned file rows (tests/data/real_regions_ladder.csv, or the file-mode run for captures that are not pinned): every
track the file pipeline verifies or confirms, the ledger entry that holds its channel and the level it reached, and
what the ledger holds that the file pipeline does not (stacks, sub-channels, co-resident waveforms).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.core.sigmf_io import collect_inputs
from nacw.core.types import Level
from nacw.pipeline import cascade
from nacw.pipeline.replay import Play, replay, summary_counts
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig

LADDER = Path(__file__).resolve().parents[1] / "tests" / "data" / "real_regions_ladder.csv"
LEVELS = {"detected": 0, "candidate": 1, "verified": 2, "confirmed": 3}


def load_capture(spec: str) -> tuple[str, dict]:
    if "::" in spec:
        pre, sub, root = spec.split("::")
        caps, _, _ = collect_inputs(Path(pre), None, None, [root])
        stem = next(k for k in caps if sub in k)
        return stem, caps[stem]
    caps, _, _ = collect_inputs(Path(spec), "M12S", None)
    return next(iter(caps.items()))


def file_mode(stem: str, cap: dict, lib: dict) -> dict:
    """The file pipeline in quick mode (nacw classify --quick --attempt-decode) on one capture: rows and seconds of stage 1 and stages 2 / 3."""
    t0 = time.time()
    tracks, rows, sdws, band = cascade.run_capture(stem, cap, lib, 0.10, True, 600, True, True, 400)
    s1 = sum(float(s.get("seconds") or 0.0) for s in sdws.values())
    seen, s23, n_att = set(), 0.0, 0
    for r in rows:
        cl = r["_class"]
        n_att += len(cl.attempts)
        for x in cl.verify + cl.demod:
            if id(x) not in seen:
                seen.add(id(x))
                s23 += x.seconds
    keep = ["capture", "track", "fc_hz", "bw_hz", "f_lo_hz", "f_hi_hz", "estimate", "entry", "level", "decoded", "decode_attempts", "verified_by"]
    return {"wall_s": round(time.time() - t0, 1), "stage1_s": round(s1, 1), "stage23_s": round(s23, 1), "attempts": n_att, "n_tracks": len(tracks),
            "rows": [{k: r.get(k) for k in keep} for r in rows]}


def pinned_rows(stem: str, file_json: dict | None) -> tuple[list[dict], str]:
    rows = []
    with open(LADDER, newline="") as f:
        for r in csv.DictReader(f):
            if r["capture"] == stem:
                rows.append(r)
    if rows:
        return rows, "tests/data/real_regions_ladder.csv"
    if file_json and stem in file_json:
        return file_json[stem]["rows"], "file-mode run (not pinned)"
    return [], "none"


def _base(label: str) -> set:
    return {x.split("/")[0] for x in str(label).lstrip("~").split("|") if x}


def track_geometry(cap: dict) -> dict:
    """track id -> (f_lo, f_hi) of the file pipeline's tracks (the pinned rows carry no frequencies)."""
    from nacw.core.tracks import build_tracks
    return {str(t.tid): (t.f_lo, t.f_hi) for t in build_tracks(cap["regions"], cap["n_frames"])}


def compare(ledger, rows: list[dict], geom: dict) -> tuple[list[dict], list[dict]]:
    """File rows that verify or confirm against the ledger; ledger entries the file rows do not hold."""
    out = []
    used = set()
    ents = list(ledger.entries.values())
    for r in rows:
        lv = r.get("level", "")
        if lv not in ("verified", "confirmed"):
            continue
        f_lo, f_hi = float(r.get("f_lo_hz") or 0.0), float(r.get("f_hi_hz") or 0.0)
        if not f_hi:
            f_lo, f_hi = geom[str(r["track"])]
        labs = _base(r["estimate"])
        cands = [e for e in ents if e.f_lo < f_hi and e.f_hi > f_lo]
        same = [e for e in cands if _base(e.label) & labs or (r.get("entry") and e.library_entry == r.get("entry"))]
        fc = 0.5 * (f_lo + f_hi)

        def fit(e):
            # the entry whose channel holds the track's centre, else the one whose footprint overlaps the box most
            in_ch = bool(e.channel and abs(e.channel[0] - fc) <= 0.5 * e.channel[1])
            iou = max((max(0.0, min(fp.f_hi, f_hi) - max(fp.f_lo, f_lo)) / max(max(fp.f_hi, f_hi) - min(fp.f_lo, f_lo), 1.0)) for fp in e.footprints)
            return (in_ch, round(iou, 2), int(e.level), e.detections)
        best = max(same, key=fit, default=None)
        if best is not None:
            used.add(best.eid)
        lvl = best.level.name.lower() if best is not None else "missing"
        d = LEVELS.get(lvl, -1) - LEVELS[lv]
        out.append({"track": r["track"], "fc_mhz": round(0.5 * (f_lo + f_hi) / 1e6, 4), "file": f"{r['estimate']} ({lv})",
                    "ledger": (f"{best.eid} {best.label_text} ({lvl}, {best.state})" if best else
                               "; ".join(f"{e.eid} {e.label_text} ({e.state})" for e in cands[:3]) or "nothing at that spot"),
                    "diff": "same" if d == 0 else ("ledger higher" if d > 0 else ("missing" if best is None else "ledger lower")),
                    "note": (best.note if best is not None else "")[:140]})
    extra = [e for e in ents if e.eid not in used and e.level >= Level.VERIFIED]
    return out, [{"entry": e.eid, "fc_mhz": round(e.fc / 1e6, 4), "label": e.label_text, "kind": e.kind, "parent": e.parent, "state": e.state,
                  "identity": json.dumps(e.identity, default=str)[:80]} for e in extra]


def time_to_label(live: LiveClassifier) -> dict:
    out = {}
    for what in ("candidate", "verified", "confirmed", "settled"):
        v = [e.reached[what] - e.first_seen for e in live.ledger.entries.values() if what in e.reached and e.kind != "sibling"]
        if v:
            out[what] = {"n": len(v), "median_s": round(statistics.median(v), 3), "p90_s": round(sorted(v)[int(0.9 * (len(v) - 1))], 3), "max_s": round(max(v), 3)}
    return out


def md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "(none)\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--play", action="append", required=True)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--budget-fraction", type=float, default=20.0)
    ap.add_argument("--split-wide", action="store_true")
    ap.add_argument("--split-parked-candidates", action="store_true", help="round 1's rule: also split parked candidate boxes that are not wide")
    ap.add_argument("--no-spot-verify", action="store_true", help="spot checks compare the descriptor only")
    ap.add_argument("--drain-s", type=float, default=5.0)
    ap.add_argument("--file-json", default=None, help="file-mode results of earlier runs ({stem: {...}}), reused")
    ap.add_argument("--run-file-mode", action="store_true", help="run the file pipeline on each capture (minutes per capture)")
    ap.add_argument("--compare-only", action="store_true", help="only redo the ledger / file-row tables from <out>/ledger.json")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = load_library(None, str(DEFAULT_LIBRARY))
    caps = [load_capture(s) for s in a.play]
    file_json = json.loads(Path(a.file_json).read_text()) if a.file_json else {}
    if a.compare_only:
        from nacw.pipeline.ledger import Ledger
        led = Ledger.load(out / "ledger.json")
        md = []
        for stem in dict.fromkeys(s for s, _ in caps):
            rows, src = pinned_rows(stem, file_json)
            cmp, extra = compare(led, rows, track_geometry(dict(caps)[stem]))
            md += [f"## Ledger against the file rows: {stem}", "", f"source: {src}; {dict(Counter(x['diff'] for x in cmp))}", "",
                   md_table(cmp, ["track", "fc_mhz", "file", "ledger", "diff", "note"]), "",
                   "What the ledger holds (verified or confirmed) that the file rows do not:", "",
                   md_table(extra, ["entry", "fc_mhz", "label", "kind", "parent", "state", "identity"]), ""]
        (out / "compare.md").write_text("\n".join(md))
        print(f"wrote {out / 'compare.md'}")
        return 0
    if a.run_file_mode:
        for stem, cap in dict(caps).items():
            if stem not in file_json:
                print(f"file mode: {stem}", flush=True)
                file_json[stem] = file_mode(stem, cap, lib)
        (out / "file_mode.json").write_text(json.dumps(file_json, default=str))
    live = LiveClassifier(lib, config=LiveConfig(split_wide=a.split_wide, split_parked_candidates=a.split_parked_candidates,
                                                 spot_verify=not a.no_spot_verify))
    res = replay(live, [Play(s, c, a.loops) for s, c in caps], a.budget_fraction, quiet=False, drain_s=a.drain_s)
    live.ledger.save(out / "ledger.json")
    live.ledger.to_csv(out / "ledger.csv")
    live.ledger.to_markdown(out / "ledger.md")
    (out / "replay.json").write_text(json.dumps({"frames": res.frames, "plays": res.plays, "snapshot": live.snapshot(), "trace": live.trace,
                                                 "spot_log": live.spot_log, "args": vars(a)}, default=str))
    md = [f"# Live replay: {', '.join(s for s, _ in caps)}", "",
          f"budget {a.budget_fraction:g} x real time, {a.loops} loop(s) per play, split_wide {a.split_wide}; wall {res.wall_s:.0f} s "
          "(machine shared, load above 10: timings are noisy)", ""]
    prow = []
    for p in res.plays:
        f = file_json.get(p["capture"], {})
        prow.append({**{k: p[k] for k in ("capture", "loop", "detections", "explained_frac", "measured", "spot_checks", "attempts", "stage1_s",
                                          "stage23_s", "split_s", "children_s", "deferred", "overruns", "wall_s")},
                     "file_attempts": f.get("attempts", ""), "file_stage1_s": f.get("stage1_s", ""), "file_stage23_s": f.get("stage23_s", "")})
    for r in prow:
        r["capture"] = r["capture"][:40]
    md += ["## Plays", "", md_table(prow, list(prow[0])) if prow else "", ""]
    md += ["## Totals", "", "```", json.dumps({"stats": live.stats, "seconds": {k: round(v, 2) for k, v in live.seconds.items()},
                                                "overrun_s": round(live.overrun_s, 2), "ledger": summary_counts(live),
                                                "time_to_label": time_to_label(live), "costs": live.cost.table()}, indent=1, default=str), "```", ""]
    # backlog over time: every 10th frame
    fr = res.frames[:: max(1, len(res.frames) // 40)]
    md += ["## Backlog over time", "", md_table([{k: f[k] for k in ("capture", "loop", "t", "detections", "explained", "pending_unmeasured",
                                                                       "pending_measured", "waiting", "entries", "settled", "attempts")} for f in fr],
                                                ["capture", "loop", "t", "detections", "explained", "pending_unmeasured", "pending_measured", "waiting",
                                                 "entries", "settled", "attempts"]), ""]
    for stem in dict.fromkeys(s for s, _ in caps):
        rows, src = pinned_rows(stem, file_json)
        cmp, extra = compare(live.ledger, rows, track_geometry(dict(caps)[stem]))
        c = Counter(x["diff"] for x in cmp)
        md += [f"## Ledger against the file rows: {stem}", "", f"source: {src}; {dict(c)}", "",
               md_table(cmp, ["track", "fc_mhz", "file", "ledger", "diff", "note"]), "",
               "What the ledger holds (verified or confirmed) that the file rows do not:", "", md_table(extra, ["entry", "fc_mhz", "label", "kind", "parent", "state", "identity"]), ""]
    md += ["## Ledger", "", live.ledger.to_markdown(states=("settled", "parked"))]
    (out / "summary.md").write_text("\n".join(md))
    print(f"wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
