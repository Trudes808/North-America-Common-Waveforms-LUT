"""The scorecard of the truth run, and its comparison with a pinned table: a share that fell or a false name is a failure.

    python -m tools.truth_score card    --out <folder of truth_run score> [--direct <folder of direct runs>]       -> <folder>/scorecard.csv, printed
    python -m tools.truth_score compare --out <folder> [--floor tests/data/truth_floor.csv] [--scope full]         exit 1 and a list of what got worse
    python -m tools.truth_score run     --scope small|slow --work <scratch> --out <folder>                         runs and scores the fixed part of the sets behind tests/test_truth_sets.py (NumPy)
    python -m tools.truth_score pin     --out <folder> --scope full|small|slow                                     writes this scope's rows of the pinned table and of the list of recordings

One row of the card is one class of one set as it was presented (set, boxes, centre frequency): true emissions by outcome, and the boxes on them that carry a wrong name at verified or confirmed. Boxes on nothing
the truth names are the class "no truth". Rows with boxes = "direct" are stages 2 and 3 asked by themselves (truth_run direct); a true emission counts once there, by its best answer.

The pinned table (tests/data/truth_floor.csv)
    floor        the least share of the class's emissions with a right name at verified or confirmed: what was measured less a margin of 5 % of the emissions, rounded up to whole ones, where there are at least 10;
                 of fewer, what was measured less one, but not below one where any was found; a class of one or two keeps what was measured
    false_max    wrong names allowed at verified and confirmed: 0, always
    known_false  wrong names this tree is known to give on these recordings, with the reason in KNOWN; `compare` prints them and fails only beyond them
Raising a floor after an improvement is a `pin`; lowering one is a decision for the reviewer. tests/data/truth_recordings.csv lists what was used, as set, case and place in the set's folder: no sample, no serial number.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tools import truth_expect as X

ROOT = Path(__file__).resolve().parents[1]
FLOOR = ROOT / "tests/data/truth_floor.csv"
RECORDINGS = ROOT / "tests/data/truth_recordings.csv"
KEY = ("set", "boxes", "fc_mhz", "cls")
COLS = (*KEY, "n", "confirmed", "verified", "guess", "open", "missed", "band", "ambient", "kin", "wrong_guess", "false")
RIGHT = {"hard right": "confirmed", "soft right": "verified", "guess right": "guess"}
# (set, waveform) of false names that are known and not repaired, or that the truth is wrong about: the reason
KNOWN: dict = {}
# The fixed part of the sets behind tests/test_truth_sets.py: (run or direct, set, centre frequency or None, names of cases). small: a few minutes on NumPy; slow: with NACW_SLOW_REAL=1
SCOPES: dict = {"small": [], "slow": []}


def rows_of(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict], cols) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_scope(scope: str, work: Path, out: Path) -> int:
    """Run and score a scope; 0 when every run ended well."""
    from tools import truth_run as R
    bad = 0
    for how, name, fc, names in SCOPES[scope]:
        at = ["--fc", str(fc)] if fc else []
        if how == "run":
            bad += R.main(["run", name, "--work", str(work), "--cpu", *at, "--select", *names])
        else:
            (work / "direct").mkdir(parents=True, exist_ok=True)
            bad += R.main(["direct", name, "--out", str(work / "direct" / f"{name}.csv"), *at, "--select", *names])
    (work / "out").mkdir(parents=True, exist_ok=True)
    return bad + R.main(["score", "--work", str(work), "--out", str(out)])


def column(outcome: str) -> str:
    return RIGHT.get(outcome, "false" if outcome in ("wrong hard", "wrong soft") else outcome.replace(" ", "_"))


def wrong_name(b: dict) -> bool:
    """A box with a wrong name at verified or confirmed, the wrong generation of the right family ("kin") included."""
    return b["level"] in ("verified", "confirmed") and b["outcome"] in ("wrong hard", "wrong soft", "kin")


def false_names(bxs: list[dict], direct: list[dict] = ()) -> list[dict]:
    """Every wrong name at verified or confirmed: where, which id, its bound."""
    out = [{**{k: b[k] for k in KEY}, "case": b["case"], "waveform": b["waveform"], "level": b["level"], "log10_pfa": b["log10_pfa"], "bits": b["bits"], "t0": b["t0"], "f_lo": b["f_lo"], "label": b["label"], "outcome": b["outcome"]}
           for b in bxs if wrong_name(b)]
    return out + [{"set": r["set"], "boxes": "direct", "fc_mhz": "", "cls": r["cls"], "case": r["case"], "waveform": r["waveform"], "level": r["level"], "log10_pfa": r["log10_pfa"], "bits": r["bits"], "outcome": "wrong"}
                  for r in direct if r.get("wrong")]


def direct_rows(folder: Path | None) -> list[dict]:
    """The rows of every direct run, each with `wrong` and `ok`. The ids asked are the class's own (truth_run.home) unless the class has none: then any answer is wrong."""
    out = []
    for p in sorted(folder.glob("*.csv")) if folder else []:
        for r in rows_of(p):
            up = r["level"] in ("verified", "confirmed")
            if r.get("outcome"):
                wrong = r["outcome"] in ("wrong hard", "wrong soft")
                ok = up and "right" in r["outcome"]
            else:
                foreign = r["cls"] in X.RFC or r["cls"] in ("BPSK", "QPSK", "16QAM", "OFDM", "noise") or p.stem.startswith("foreign")
                wrong, ok = up and foreign, up and not foreign
            out.append({**r, "wrong": wrong, "ok": ok})
    return out


def card(ems: list[dict], bxs: list[dict], direct: list[dict] = ()) -> list[dict]:
    by: dict = defaultdict(Counter)
    for e in ems:
        k = tuple(e[c] for c in KEY)
        by[k]["n"] += 1
        by[k][column(e["outcome"]) if e["outcome"] not in ("wrong hard", "wrong soft") else "named_wrong"] += 1
    for b in bxs:
        by[tuple(b[c] for c in KEY)]["false"] += wrong_name(b)
    best: dict = {}
    for r in direct:
        k = (r["set"], "direct", "", r["cls"])
        q = (*k, r["case"], r["emission"])
        lv = X.LEVELS.index(r["level"]) if r["ok"] else -1
        best[q] = max(best.get(q, -1), lv)
        by[k]["false"] += r["wrong"]
    for q, lv in best.items():
        by[q[:4]]["n"] += 1
        by[q[:4]][{3: "confirmed", 2: "verified"}.get(lv, "open")] += 1
    return [{**dict(zip(KEY, k)), **{c: by[k][c] for c in COLS[4:]}} for k in sorted(by)]


def floor_of(k: int, n: int) -> float:
    if n < 3 or k == 0:
        good = k
    elif n < 10:
        good = max(k - 1, 1)
    else:
        good = max(k - math.ceil(0.05 * n), 0)
    return math.floor(1000 * good / n) / 1000 if n else 0.0


def compare(rows: list[dict], floor: list[dict]) -> tuple[list[str], list[str]]:
    """(what got worse, what is worth saying). A class of the pinned table that was not run is named in the second list; a class that is not pinned may hold no false name."""
    got = {tuple(r[c] for c in KEY): r for r in rows}
    bad, say = [], []
    for f in floor:
        k = tuple(f[c] for c in KEY)
        r = got.pop(k, None)
        if r is None or not int(r["n"]) and int(f["n"]):
            say.append(f"not run: {' '.join(k)}")
            continue
        n, good = int(r["n"]), int(r["confirmed"]) + int(r["verified"])
        if n and good / n < float(f["floor"]):
            bad.append(f"{' '.join(k)}: {good} of {n} verified or better, the floor is {float(f['floor']):.3f} (it was {f['found']} of {f['n']})")
        extra = int(r["false"]) - int(f["false_max"]) - int(f["known_false"])
        if extra > 0:
            bad.append(f"{' '.join(k)}: {r['false']} false names at verified or confirmed, {f['known_false']} are known")
        elif int(f["known_false"]):
            say.append(f"{' '.join(k)}: {r['false']} false names, {f['known_false']} known")
        if n == int(f["n"]) and good > int(f["found"]):
            say.append(f"{' '.join(k)}: {good} of {n}, better than the {f['found']} pinned")
    bad += [f"{' '.join(k)}: {r['false']} false names at verified or confirmed in a class that is not pinned" for k, r in got.items() if int(r["false"])]
    return bad, say


def used(ems: list[dict], cases: list) -> list[dict]:
    """The recordings behind the scored cases: set, case, and the file by its place in its folder (some sets' file names hold serial numbers)."""
    from tools.truth_sets import ROOT as DATA
    out, listing = [], {}
    for c in cases:
        d = c.data.parent
        if d not in listing:
            listing[d] = {p.name: i for i, p in enumerate(sorted(q for q in d.iterdir() if q.suffix == c.data.suffix))}
        inside = d.is_relative_to(DATA)
        out.append({"set": c.set, "case": c.name, "folder": str(d.relative_to(DATA)) if inside else "converted", "place": listing[d][c.data.name], "start": c.start, "count": c.count or "", "rate": c.rate})
    return out


def pin(rows: list[dict], scope: str, floor: list[dict], recordings: dict[tuple, int]) -> list[dict]:
    keep = [f for f in floor if f["scope"] != scope]
    new = []
    for r in rows:
        n, k = int(r["n"]), int(r["confirmed"]) + int(r["verified"])
        new.append({"scope": scope, **{c: r[c] for c in KEY}, "recordings": recordings.get(tuple(r[c] for c in KEY), ""), "n": n, "found": k, "confirmed": r["confirmed"], "floor": floor_of(k, n), "false_max": 0, "known_false": r["false"]})
    return keep + new


FLOOR_COLS = ("scope", *KEY, "recordings", "n", "found", "confirmed", "floor", "false_max", "known_false")


def text(rows: list[dict]) -> str:
    return "\n".join(["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)] + ["| " + " | ".join(str(r[c]) for c in COLS) + " |" for r in rows])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("card", "compare", "run", "pin"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--direct", default=None)
    ap.add_argument("--floor", default=str(FLOOR))
    ap.add_argument("--scope", default="full", choices=("full", *SCOPES))
    ap.add_argument("--work", default=None, help="run: the scratch folder; pin: the same, so that the recordings are listed")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "run":
        return run_scope(a.scope, Path(a.work), out)
    ems, bxs, direct = rows_of(out / "emissions.csv"), rows_of(out / "boxes.csv"), direct_rows(Path(a.direct) if a.direct else None)
    rows = card(ems, bxs, direct)
    write(out / "scorecard.csv", rows, COLS)
    false = false_names(bxs, direct)
    write(out / "false_names.csv", false, dict.fromkeys(k for r in false for k in r) or KEY)
    if a.cmd == "card":
        print(text(rows))
        return 0
    if a.cmd == "compare":
        bad, say = compare([{k: str(v) for k, v in r.items()} for r in rows], [f for f in rows_of(Path(a.floor)) if f["scope"] == a.scope])
        print("\n".join(["Worse:", *(bad or ["nothing"]), "", "Also:", *(say or ["nothing"])]))
        return int(bool(bad))
    recs = defaultdict(set)
    for e in [*ems, *({**r, "boxes": "direct", "fc_mhz": ""} for r in direct)]:
        recs[tuple(e[c] for c in KEY)].add(e["recording"])
    write(Path(a.floor), pin(rows, a.scope, rows_of(Path(a.floor)), {k: len(v) for k, v in recs.items()}), FLOOR_COLS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
