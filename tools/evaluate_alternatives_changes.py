"""What naming the alternatives of an ambiguous look-up changed (phase 2C): every report row whose label, level,
confidence, alternatives or resolved_by moved from the evidence-ladder baselines of phase 2A, by category, with the
reason; counts of tracks labelled, tied and resolved; the most common tie sets. Writes tests/data/alternatives_changes.md.

    python -m tools.evaluate_alternatives_changes [--base ba6e17b] [--out tests/data/alternatives_changes.md]
    python -m tools.evaluate_alternatives_changes --runs <before dir> <after dir> [--title sweep]   # two classifier runs
    python -m tools.evaluate_alternatives_changes --pin <tests/data/real_regions_ladder.csv> <report dir> ...    # re-pin

Inputs: tests/data/lut_synth_regions_ladder.csv, real_regions_ladder.csv and lut_synthetic_rows_ladder.csv as committed
at --base (phase 2A, before ties were named; read with `git show`) against the same files in the working tree. A row
labelled at the base must keep its label, entry, variant, confidence and level (the check lists any that did not:
none expected); only `signal` rows may change: to a tie ("~A|B", CANDIDATE, or VERIFIED when more than one alternative
verified), or to a label settled by stage 2 / 3. `--runs` compares two folders of `nacw classify` reports (every
lut_regions.csv below each, matched by capture and track): labelled / tied / resolved counts and the tie sets.
`--pin` writes the pinned columns (PIN_COLUMNS + the sdw_* columns) of the reports' lut_regions.csv, captures in name
order, to the given file.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
BASE = "ba6e17b"           # main when phase 2C started: the phase 2A ladder baselines
PIN_COLUMNS = ["capture", "track", "estimate", "entry", "variant", "confidence", "verified", "contradictions", "decoded", "level",
               "integrity_bits", "payload", "encryption", "verified_by", "decode_attempts", "decode_summary", "alternatives", "resolved_by"]
KEPT = ["estimate", "entry", "variant", "confidence", "level"]         # what a labelled row must keep
TABLES = [("189 synthetic captures of the corrected library, every track (lut_synth_regions)", "lut_synth_regions_ladder.csv"),
          ("Nine N320 stress captures (real_regions)", "real_regions_ladder.csv")]


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def read_at(rev: str, name: str) -> list[dict]:
    """tests/data/<name> as committed at `rev`."""
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:tests/data/{name}"], capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(StringIO(out)))


def is_tie(r: dict) -> bool:
    return "|" in r.get("estimate", "")


def labels_of(r: dict) -> list[str]:
    e = r.get("estimate", "")
    return [] if e in ("", "signal") else e.lstrip("~").split("|")


def alts_of(r: dict) -> list[dict]:
    return json.loads(r["alternatives"]) if r.get("alternatives") else []


def md(x) -> str:
    return str(x).replace("|", "\\|")


def tie_reason(n: dict) -> str:
    """Why a row is (or was) a tie: each alternative's confidence, whether it could have been labelled alone, and what
    stages 2 / 3 gave it."""
    parts = []
    for a in alts_of(n):
        parts.append(f"{a['label']} {a['confidence']}" + ("" if a.get("eligible") else " (not labelable alone)")
                     + (f": {a['stage2']}" if a.get("stage2") else ""))
    return "; ".join(parts)


def category(o: dict, n: dict) -> tuple[str, str]:
    """(category, reason) of one base / new row pair; ("", "") when nothing moved."""
    same = all(o.get(c, "") == n.get(c, "") for c in KEPT)
    if o["estimate"] != "signal":
        if not same:
            return "labelled row changed (must not happen)", "; ".join(f"{c} {o.get(c)!r} -> {n.get(c)!r}" for c in KEPT if o.get(c, "") != n.get(c, ""))
        if n.get("resolved_by"):
            return (f"labelled before, unchanged: a stage-1 tie the ladder already settled, now recorded ({n['resolved_by'].split(':')[0]})",
                    f"resolved_by {n['resolved_by']}; tie set: {tie_reason(n)}")
        if n.get("alternatives") or o.get("alternatives", "") != n.get("alternatives", ""):
            return "labelled before, other column moved (check)", f"alternatives {n.get('alternatives')!r}"
        return "", ""
    if same:
        return "", ""
    if is_tie(n):
        return f"signal -> tie ({n['level']})", tie_reason(n)
    if n.get("resolved_by"):
        return f"signal -> resolved by {n['resolved_by'].split(':')[0].replace('stage', 'stage ')}", f"{n['resolved_by']}; tie set: {tie_reason(n)}"
    return "signal -> other (check)", f"{n['estimate']} {n['level']}"


def counts(rows: list[dict]) -> Counter:
    c = Counter(tracks=len(rows))
    for r in rows:
        if r["estimate"] == "signal":
            c["signal"] += 1
            if (r.get("evidence") or "").startswith("ambiguous among"):
                c["ambiguous among > 3"] += 1
            elif (r.get("evidence") or "").startswith("ambiguous"):
                c["signal, ambiguous"] += 1
        elif is_tie(r):
            c["tied"] += 1
            c[f"tied ({r['level']})"] += 1
        else:
            c["labelled"] += 1
        if r.get("resolved_by"):
            c["resolved"] += 1
            c[f"resolved by {r['resolved_by'].split(':')[0]}"] += 1
    return c


COUNT_KEYS = ["tracks", "labelled", "tied", "tied (candidate)", "tied (verified)", "resolved", "resolved by stage2", "resolved by stage3",
              "signal", "signal, ambiguous", "ambiguous among > 3"]


def count_table(pairs: list[tuple[str, Counter]]) -> list[str]:
    L = ["| | " + " | ".join(t for t, _ in pairs) + " |", "|---" * (len(pairs) + 1) + "|"]
    for k in COUNT_KEYS:
        if any(c.get(k) for _, c in pairs) or k in ("tracks", "labelled", "tied", "resolved", "signal"):
            L.append(f"| {k} | " + " | ".join(str(c.get(k, 0)) for _, c in pairs) + " |")
    return L


def tie_sets(rows: list[dict], top: int = 10) -> list[str]:
    """The most common open tie sets (labels in alphabetical order) and, per alternative, whether a stage-2 verifier or
    stage-3 demodulator exists today for a waveform its entry lists (what could break the tie), with the entry ids."""
    from nacw.core import registry
    from nacw.core.library import entry_by_id, load_library
    by_id = entry_by_id(load_library())
    sets: Counter = Counter()
    entries: dict = defaultdict(set)
    for r in rows:
        if not is_tie(r):
            continue
        named = set(labels_of(r))
        alts = [a for a in alts_of(r) if a["label"] in named]
        key = tuple(sorted(a["label"].split("/")[0] for a in alts))
        sets[key] += 1
        for a in alts:
            entries[key].add(a["entry"])
    if not sets:
        return ["No open ties."]
    L = ["| tie set | tracks | entries | alternatives a stage 2 / 3 can test today | alternatives with none (waveforms listed) |", "|---|---|---|---|---|"]
    for key, n in sets.most_common(top):
        have, missing = [], []
        for eid in sorted(entries[key]):
            ws = by_id.get(eid, {}).get("waveforms") or []
            impl = [w for w in ws if registry.verifier(w) or registry.demodulator(w)]
            lab = by_id.get(eid, {}).get("label", eid)
            if impl:
                have.append(f"{lab} ({', '.join(impl)})")
            else:
                missing.append(f"{lab} ({', '.join(ws) if ws else 'none listed'})")
        L.append(f"| {md(' | '.join(key))} | {n} | {', '.join(sorted(entries[key]))} | {'; '.join(have) or '-'} | {'; '.join(missing) or '-'} |")
    if len(sets) > top:
        rest = sum(v for k, v in sets.items() if k not in dict(sets.most_common(top)))
        L.append(f"| ({len(sets) - top} other sets) | {rest} | | | |")
    return L


def compare(title: str, old: list[dict], new: list[dict]) -> tuple[list[str], int]:
    """Markdown lines for one table and the number of labelled rows that changed (0 expected)."""
    ko, kn = [(r["capture"], r["track"]) for r in old], [(r["capture"], r["track"]) for r in new]
    if ko != kn:
        return [f"## {title}", "", f"**track lists differ** ({len(ko)} base rows, {len(kn)} new rows)", ""], 1
    cats: dict[str, list] = defaultdict(list)
    for o, n in zip(old, new):
        cat, why = category(o, n)
        if cat:
            cats[cat].append((o, n, why))
    bad = sum(len(v) for k, v in cats.items() if "must not" in k or "check" in k)
    co, cn = counts(old), counts(new)
    L = [f"## {title}", "", f"{len(old)} rows; {sum(len(v) for v in cats.values())} rows moved; labelled rows changed: {bad}.", ""]
    L += count_table([("phase 2A (base)", co), ("phase 2C", cn)]) + [""]
    if cats:
        L += ["| category | rows |", "|---|---|"] + [f"| {k} | {len(v)} |" for k, v in sorted(cats.items(), key=lambda kv: (-len(kv[1]), kv[0]))] + [""]
        L += ["| capture | track | base | now | level | why |", "|---|---|---|---|---|---|"]
        for cat in sorted(cats):
            for o, n, why in cats[cat]:
                L.append(f"| {o['capture'][:60]} | {o['track']} | {md(o['estimate'])} {o['confidence']} | {md(n['estimate'])} {n['confidence']} | "
                         f"{n['level']} | {md(why[:300])} |")
        L.append("")
    L += ["Open tie sets:", ""] + tie_sets(new) + [""]
    return L, bad


def compare_scores(old: list[dict], new: list[dict]) -> list[str]:
    L = ["## 189 synthetic captures, scored against their truth (lut_synthetic_rows)", "",
         "| status | phase 2A (base) | phase 2C |", "|---|---|---|"]
    co, cn = Counter(r["status"] for r in old), Counter(r["status"] for r in new)
    for k in ("exact", "parent", "tie", "signal", "wrong", "none"):
        L.append(f"| {k} | {co.get(k, 0)} | {cn.get(k, 0)} |")
    moved = [(o, n) for o, n in zip(old, new) if (o["status"], o["estimate"], o.get("level")) != (n["status"], n["estimate"], n.get("level"))]
    L += [""] + (["Captures whose score row moved:", ""] + [f"- {o['capture']} (truth {o['entry']}): {o['status']} {md(o['estimate'])} -> "
                                                              f"{n['status']} {md(n['estimate'])} ({n.get('level')})" for o, n in moved]
                 if moved else ["No capture's score row moved."]) + [""]
    return L


def runs(before: Path, after: Path, title: str) -> list[str]:
    def load(d: Path) -> list[dict]:
        rows = []
        for p in sorted(d.rglob("lut_regions.csv")):
            rows += read(p)
        return rows
    b, a = load(before), load(after)
    kb = {(r["capture"], r["track"]): r for r in b}
    changed = [(kb.get((r["capture"], r["track"])), r) for r in a]
    bad = [(o, n) for o, n in changed if o is not None and o["estimate"] != "signal" and any(o.get(c, "") != n.get(c, "") for c in KEPT)]
    cats = Counter(category(o, n)[0] for o, n in changed if o is not None)
    cats.pop("", None)
    L = [f"## {title}", "", f"Before: `{before}`; after: `{after}`. {len(b)} / {len(a)} tracks; "
         f"{len({r['capture'] for r in a})} captures; labelled rows changed: {len(bad)}.", ""]
    L += count_table([("before", counts(b)), ("after", counts(a))]) + [""]
    if cats:
        L += ["| category | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in cats.most_common()] + [""]
    L += ["Open tie sets (after):", ""] + tie_sets(a) + [""]
    return L


def pin(out: Path, reports: list[Path]) -> None:
    rows = []
    for d in reports:
        for p in sorted(d.rglob("lut_regions.csv")):
            rows += read(p)
    rows.sort(key=lambda r: (r["capture"], int(r["track"])))
    sdw = [c for c in rows[0] if c.startswith("sdw_") and c != "sdw_seconds"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PIN_COLUMNS + sdw, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"pinned {len(rows)} rows of {len({r['capture'] for r in rows})} captures -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE, help="git revision of the phase 2A baselines")
    ap.add_argument("--out", default=str(DATA / "alternatives_changes.md"))
    ap.add_argument("--runs", nargs=2, default=None, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--title", default="Classifier runs")
    ap.add_argument("--pin", nargs="+", default=None, metavar=("FILE", "REPORT"))
    a = ap.parse_args()
    if a.pin:
        pin(Path(a.pin[0]), [Path(x) for x in a.pin[1:]])
        return 0
    if a.runs:
        print("\n".join(runs(Path(a.runs[0]), Path(a.runs[1]), a.title)))
        return 0
    L = ["# Alternatives changes: phase 2C (ties named, settled by the ladder) against the phase 2A ladder baselines", "",
         f"_Generated by `python -m tools.evaluate_alternatives_changes` from tests/data/*_ladder.* at git `{a.base}` (phase 2A) and in the "
         "working tree (phase 2C)._", "",
         "What moves on purpose: a track that stage 1 left as `signal` because it could not separate two or three records is "
         "labelled with all of them, `~A|B` (CANDIDATE, the best alternative's confidence, entry = the first alternative), and "
         "keeps that label unless stage 2 or 3 breaks the tie. Every track labelled at the base keeps its label, entry, variant, "
         "confidence and level; a tie the ladder had already settled before phase 2C (a runner-up's verifier) now records its "
         "tie set (`alternatives`) and what settled it (`resolved_by`). Ties among more than three records stay `signal`. "
         "(tests/data/ladder_changes.md is phase 2A's own record, against the pre-ladder runs, as generated at the base.)", ""]
    bad = 0
    for title, name in TABLES:
        lines, b = compare(title, read_at(a.base, name), read(DATA / name))
        L += lines
        bad += b
    L += compare_scores(read_at(a.base, "lut_synthetic_rows_ladder.csv"), read(DATA / "lut_synthetic_rows_ladder.csv"))
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}; labelled rows changed: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
