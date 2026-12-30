"""The truth run (phase 22T): the library over labelled datasets, scored against their truth. It measures; nothing here is part of the classifier.

    python -m tools.truth_run list  <set> [--fc 5250e6] [--select ...]                      the recordings of a set, how many true emissions of each class
    python -m tools.truth_run run   <set> --work <scratch> [--boxes truth|detector] [--fc HZ] [--select ...] [--cpu]
    python -m tools.truth_run score --work <scratch> --out <folder>                         every run in the work folder -> emissions.csv, boxes.csv
    python -m tools.truth_run tables --out <folder>                                         the four numbers, the tables per set and class, calibration, box fit
    python -m tools.truth_run direct <set> --work <scratch> [--select ...] [--ids <waveform> ...]   stages 2 and 3 on the true boxes, each on a channel of its waveform

Sets and their adapters: tools/truth_sets.py. What is right for each class: tools/truth_expect.py (docs/dev/truth_expectations.md).

`run` makes metadata of our own in <work>/in (a link to the samples, or a cut that is deleted after the run) and calls `nacw classify --no-write` as a user would: with `--quick --attempt-decode` unless
`--mode default` is given, because tests/data/truth_floor.csv was measured so. Each run's run.json has its `mode`; runs of the default lie and are scored beside the quick ones (boxes `truth_default`, `detector_default`).
--boxes truth: the true emissions are the detections (stages 1 to 3 alone). --boxes detector: the masks of the fine-tuned detector (tools/detect_look.py), made once per recording
and kept in <work>/masks. --fc presents the same samples at another centre frequency. Every run waits until no process of this account holds the GPU and no quiet slot is fresh.
Of a run lut_boxes.csv stays, and lut_regions.csv without the columns that hold what was decoded.

Matching. With true boxes a row of lut_boxes.csv belongs to the emission it was made from. With the detector's, a box belongs to the emission that holds at least half of the box's area
(time x frequency); else to every emission it shares half of the shorter duration and half of the narrower band with (a box drawn too wide, or over several emissions), and its label is
right if it is right for one. Any other box lies on nothing the truth names (`no truth`). An emission takes the best right label of its boxes, else the highest wrong one, else it is open; without a box it is `missed`.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools import truth_expect as X
from tools.truth_sets import SETS, prepare

QUIET = Path(os.environ.get("NACW_QUIET_SLOT", "/nonexistent"))
DROP = ("decode_summary", "decode_fields", "verified_by", "coexist", "encryption", "evidence", "in_band")          # lut_regions.csv: what was read off the air
RANK = {"hard right": 6, "soft right": 5, "guess right": 4, "wrong hard": 3.9, "kin": 3.5, "wrong soft": 3, "wrong guess": 2, "band": 1, "ambient": 0.5, "open": 0}
FOUR = ("BPSK", "QPSK", "16QAM", "OFDM")
SNR_FLOOR = 9.0                                   # "known waveforms found" counts captures from here up


# ------------------------------------------------------------------------------------------------ the shared machine
def gpu_holders() -> list[int]:
    """Processes of this account that hold the GPU (an open /dev/nvidia-uvm), this one left out."""
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) != os.getpid():
            try:
                if any("nvidia-uvm" in os.readlink(f) for f in (p / "fd").iterdir()):
                    out.append(int(p.name))
            except OSError:
                pass
    return out


def quiet() -> bool:
    return QUIET.exists() and time.time() - QUIET.stat().st_mtime < 45 * 60


def wait_gpu(gap_s: float = 6.0) -> float:
    t0 = time.time()
    time.sleep(gap_s)                              # leaves a gap for the others after our last job
    while quiet() or gpu_holders() or (time.sleep(1.0) or gpu_holders()):
        time.sleep(0.7)
    return time.time() - t0


# ------------------------------------------------------------------------------------------------ running
def detect(cases: list, work: Path, device: str = "cuda") -> list:
    """The detector's masks of these recordings in <work>/masks; the names it made none of (the detector makes no frame of a recording shorter than one of its frames, and
    its script then ends in an error: such a recording has no detector boxes, and the rest of the run is not lost with it). Any other failure of the detector is an error."""
    from tools import detect_look as D
    todo = []
    for c in cases:
        out = work / "masks" / c.set / f"{c.name}.npz"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            todo.append(f"{prepare(c, work / 'in' / 'detect' / c.name, 'none').resolve()} {out.resolve()}")
    if not todo:
        return []
    lst = work / f"detect_{os.getpid()}.txt"
    lst.write_text("\n".join(todo) + "\n")
    if device == "cuda":
        wait_gpu()
    ts = D.DETECTOR / "weights" / (f"{D.EXPORT}.ts" if device == "cuda" else f"{D.EXPORT}.cpu.ts")
    r = subprocess.run([str(D.PYTHON), str(Path(__file__).with_name("truth_detect.py")), str(D.DETECTOR), str(ts), device, str(lst)], capture_output=True, text=True)
    lst.unlink()
    for line in todo:
        for q in Path(line.split()[0]).parent.glob("*.sigmf-*"):
            q.unlink()
    if r.returncode:
        raise RuntimeError(f"detector failed: {r.stderr[-1500:]}")
    return [c.name for c in cases if not (work / "masks" / c.set / f"{c.name}.npz").exists()]


def trim(out: Path) -> None:
    for p in out.iterdir():                                     # everything else holds identities, or is not read here (annotated files, tight boxes, emitters, summaries)
        if p.name not in KEEP:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    p = out / "lut_regions.csv"
    if p.exists():
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            keep = [k for k in rd.fieldnames or [] if k not in DROP]
            rows = [{k: r[k] for k in keep} for r in rd]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keep)
            w.writeheader()
            w.writerows(rows)


MODES = {"quick": ("--quick", "--attempt-decode"), "default": ()}      # of `nacw classify`
KEEP = ("lut_boxes.csv", "lut_regions.csv", "run.json", "failed.json")


def run_group(cases: list, work: Path, boxes: str, cpu: bool, tag: str, mode: str = "quick", chosen: dict | None = None) -> dict:
    """run_locked under a lock of its own (<work>/locks/<tag>.lock, held by the kernel until the process ends): a run another process is doing now is left to it."""
    lock = work / "locks" / (tag.replace("/", "_") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{tag}: skipped, another process is doing it", flush=True)
            return {"rc": 0, "skipped": True}
        return run_locked(cases, work, boxes, cpu, tag, mode, chosen)


def mode_of(info: dict) -> str:
    """`quick` or `default` of a run's run.json; one written before 2026-12-29 is quick unless it was given --thorough."""
    return info.get("mode") or ("default" if "--thorough" in info.get("options", ()) else "quick")


def run_locked(cases: list, work: Path, boxes: str, cpu: bool, tag: str, mode: str, chosen: dict | None = None) -> dict:
    """One `nacw classify` over a few recordings; its report in <work>/out/<tag>. `chosen`: how the cases were drawn from their set (--fc, --n, --path, --select), kept in
    run.json so that scoring reads the set the same way."""
    out, src = work / "out" / tag, work / "in" / tag.replace("/", "_")
    if (out / "run.json").exists() and "cases" in (old := json.loads((out / "run.json").read_text())):      # (the command itself writes a run.json too: that is no end of a run)
        return old
    none = detect(cases, work, "cpu" if cpu else "cuda") if boxes == "detector" else []
    if none:
        print(f"{tag}: the detector made no frame of {len(none)} of {len(cases)} recordings (shorter than one of its frames), no boxes of them: {', '.join(none[:4])}{' ...' if len(none) > 4 else ''}", flush=True)
        cases = [c for c in cases if c.name not in none]
    if not cases:
        return {"rc": 0, "cases": [], "no_mask": none}
    for c in cases:
        if boxes == "truth":
            prepare(c, src, "truth" if c.truth else "none")
        else:
            d = src / c.name
            prepare(c, d, "none")
            (d / "masks").mkdir(exist_ok=True)
            link = d / "masks" / "M12S.npz"
            link.unlink(missing_ok=True)
            link.symlink_to((work / "masks" / c.set / f"{c.name}.npz").resolve())
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NACW_RECEIVER_PROFILES="", **({"NACW_BACKEND": "numpy", "CUDA_VISIBLE_DEVICES": ""} if cpu else {"NACW_BACKEND": "cupy"}))
    waited = 0.0 if cpu else wait_gpu()
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "nacw.cli", "classify", str(src), *(["--masks", "M12S"] if boxes == "detector" else []), "--no-write", *MODES[mode],
                        "--quiet", "--report-dir", str(out), "--measure", "batch", "--stages", "host" if cpu else "device"], env=env, capture_output=True, text=True)
    info = {"set": cases[0].set, "boxes": boxes, "fc": cases[0].fc, "cases": [c.name for c in cases], "signal_s": sum(c.seconds for c in cases), "rate": cases[0].rate,
            "run_s": round(time.time() - t0, 1), "waited_s": round(waited, 1), "cpu": cpu, "mode": mode, "options": list(MODES[mode]), "chosen": chosen or {}, "no_mask": none, "peak_gb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20, 1), "rc": r.returncode, "stderr": r.stderr[-1500:] if r.returncode else ""}
    trim(out)
    for p in src.rglob("*.sigmf-data"):
        p.unlink()
    (out / "run.json").unlink(missing_ok=True)
    if r.returncode == 0:
        (out / "run.json").write_text(json.dumps(info, indent=1))
    else:
        (out / "failed.json").write_text(json.dumps(info, indent=1))
    print(f"{tag}: rc {r.returncode}, {info['run_s']} s for {info['signal_s']:.2f} s of signal (waited {info['waited_s']} s)" + (r.stderr[-400:] if r.returncode else ""), flush=True)
    return info


def group_size(name: str) -> int:
    """File mode keeps every recording of a folder until its end, so a run holds at most 20, and long ones go alone."""
    return {"scene": 1, "scene_lte": 1, "x410": 1, "drone": 1, "powder": 10, "oracle": 4}.get(name, 20)


def chosen_of(a) -> dict:
    """How this call draws its cases from the set."""
    return {k: v for k, v in (("fc", a.fc), ("n", a.n), ("path", a.path), ("select", a.select)) if v is not None}


def cases_of(a) -> list:
    return list(SETS[a.set](**chosen_of(a)))


def cmd_run(a) -> int:
    cases, k = cases_of(a), a.group or group_size(a.set)
    groups = defaultdict(list)
    for c in cases:                                   # one rate a run
        groups[c.rate, c.fc].append(c)
    bad = 0
    for (rate, _), cs in groups.items():
        for i in range(0, len(cs), k):
            g = cs[i: i + k]
            tag = f"{a.set}/{a.boxes}{'_default' if a.mode == 'default' else ''}/{g[0].fc / 1e6:g}/" + (g[0].name if k == 1 else f"r{rate / 1e6:g}_{i // k:03d}")
            bad += run_group(g, Path(a.work), a.boxes, a.cpu, tag, a.mode, chosen_of(a))["rc"] != 0
    return int(bad > 0)


# ------------------------------------------------------------------------------------------------ scoring
_ENTRY: dict = {}


def entries_of(label: str, entry: str) -> str:
    """The records a label names, "a|b": a tie's from their labels (the entry column has the first one only)."""
    if not _ENTRY:
        from nacw.core.library import load_library
        for e in load_library(None)["entries"]:
            _ENTRY.setdefault(e["label"], []).append(e["id"])
    if "|" not in label:
        return entry
    names = [s.split("/")[0] if s.split("/")[0] in _ENTRY else s for s in label.lstrip("~").split("|")]
    return "|".join(sorted({i for s in names for i in _ENTRY.get(s, [])} | {entry}))


def match(boxes: np.ndarray, truth: np.ndarray) -> list[list[int]]:
    """For every box (t0, t1, f_lo, f_hi) the emissions it belongs to (see the head of this file)."""
    out = []
    area_t = np.maximum((truth[:, 1] - truth[:, 0]) * (truth[:, 3] - truth[:, 2]), 1e-12) if len(truth) else np.zeros(0)
    for t0, t1, f0, f1 in boxes:
        if not len(truth):
            out.append([])
            continue
        ov = np.maximum(np.minimum(t1, truth[:, 1]) - np.maximum(t0, truth[:, 0]), 0) * np.maximum(np.minimum(f1, truth[:, 3]) - np.maximum(f0, truth[:, 2]), 0)
        inside = np.flatnonzero(ov >= 0.5 * max((t1 - t0) * (f1 - f0), 1e-12))
        if len(inside):
            out.append([int(inside[np.argmin(area_t[inside])])])              # the tightest of nested emissions
            continue
        t = np.maximum(np.minimum(t1, truth[:, 1]) - np.maximum(t0, truth[:, 0]), 0) >= 0.5 * np.minimum(t1 - t0, truth[:, 1] - truth[:, 0])
        f = np.maximum(np.minimum(f1, truth[:, 3]) - np.maximum(f0, truth[:, 2]), 0) >= 0.5 * np.minimum(f1 - f0, truth[:, 3] - truth[:, 2])
        out.append([int(i) for i in np.flatnonzero(t & f)])
    return out


def sharing(em: list[dict], i: int) -> list[int]:
    """The emissions on the air at the same time as emission i in at least a fifth of its band (T-PRIME's overlapping pairs)."""
    a = em[i]
    return [j for j, b in enumerate(em) if j != i and min(a["t1"], b["t1"]) > max(a["t0"], b["t0"]) and min(a["f_hi"], b["f_hi"]) - max(a["f_lo"], b["f_lo"]) >= 0.2 * (a["f_hi"] - a["f_lo"])]


def score_case(c, rows: list[dict], boxes: str, mode: str = "") -> tuple[list[dict], list[dict]]:
    """(one row per true emission, one row per output box)."""
    em = c.emissions()
    xs = [X.expect(e) for e in em]
    if boxes == "truth":
        links = [[int(r["annotation"])] if r["annotation"] != "" else [] for r in rows] if em else [[] for _ in rows]
    else:
        links = match(np.array([[float(r[k]) for k in ("t0_s", "t1_s", "f_lo_hz", "f_hi_hz")] for r in rows]).reshape(-1, 4),
                      np.array([[e["t0"], e["t1"], e["f_lo"], e["f_hi"]] for e in em]).reshape(-1, 4))
    nothing = X.unknown("no emission of the truth here")
    out_b, of = [], defaultdict(list)
    base = {"set": c.set, "boxes": boxes + mode, "fc_mhz": c.fc / 1e6, "case": c.name, "recording": c.recording or c.name, "snr": "" if c.snr is None else c.snr}
    for r, ls in zip(rows, links):
        ents = entries_of(r["label"], r["entry"])
        judged = [X.judge(xs[i], r["level"], r["waveform"], ents, r["label"]) for i in ls] or [X.judge(nothing, r["level"], r["waveform"], ents, r["label"])]
        k = max(range(len(judged)), key=lambda i: ("right" in judged[i], RANK[judged[i]]))
        word = judged[k]
        if not ls and r["entry"] == "receiver_dc_spur":              # the receiver's line at the tuned frequency is there in every recording and in no truth
            word = "band"
        if ls and "right" not in word and word != "open":            # right for another emission that shares a fifth of the box: the label is, this emission's outcome is not
            others = [X.judge(xs[i], r["level"], r["waveform"], ents, r["label"]) for i in sharing(em, ls[k])]
            word = next((w for w in others if "right" in w), word)
        out_b.append({**base, "t0": r["t0_s"], "t1": r["t1_s"], "f_lo": r["f_lo_hz"], "f_hi": r["f_hi_hz"], "label": r["label"], "level": r["level"], "waveform": r["waveform"], "entry": ents,
                      "how": r["how"], "confidence": r["confidence"], "log10_pfa": r["log10_pfa"], "bits": r["integrity_bits"], "outcome": word, "cls": em[ls[k]]["cls"] if ls else "no truth",
                      "var": em[ls[k]].get("var", "") if ls else "", "known": int(bool(ls) and xs[ls[k]].known), "n_emissions": len(ls), "evidence": r["evidence"]})
        for i, j in zip(ls, judged):
            of[i].append((j, r))
    out_e = []
    for i, (e, x) in enumerate(zip(em, xs)):
        got = of.get(i, [])
        best = max(got, key=lambda g: RANK[g[0]]) if got else None
        named = [g for g in got if g[0] != "open"]
        row = {**base, "emission": i, "cls": e["cls"], "var": e.get("var", ""), "dur": e["t1"] - e["t0"], "bw": e["f_hi"] - e["f_lo"], "f_lo": e["f_lo"], "f_hi": e["f_hi"], "t0": e["t0"], "known": int(x.known),
               "ceiling": x.ceiling, "outcome": best[0] if best else "missed", "label": best[1]["label"] if best else "", "n_boxes": len(got), "n_named": len(named),
               "worst": max((g[1]["level"] for g in named), key=X.LEVELS.index, default="") if named else "", **{k: e[k] for k in ("sf",) if k in e}}
        if boxes == "detector" and got:
            b = np.array([[float(g[1][k]) for k in ("t0_s", "t1_s", "f_lo_hz", "f_hi_hz")] for g in got])
            w = (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2])
            lo, hi, t0, t1 = float(np.average(b[:, 2], weights=w)), float(np.average(b[:, 3], weights=w)), b[:, 0].min(), b[:, 1].max()
            i_f = max(min(hi, e["f_hi"]) - max(lo, e["f_lo"]), 0) / (max(hi, e["f_hi"]) - min(lo, e["f_lo"]))
            i_t = max(min(t1, e["t1"]) - max(t0, e["t0"]), 0) / (max(t1, e["t1"]) - min(t0, e["t0"]))
            row.update(iou=round(i_f * i_t, 4), iou_f=round(i_f, 4), iou_t=round(i_t, 4), d_lo=round(lo - e["f_lo"]), d_hi=round(hi - e["f_hi"]), d_t0=round(t0 - e["t0"], 7), d_t1=round(t1 - e["t1"], 7))
        out_e.append(row)
    return out_e, out_b


def write(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_score(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ems, bxs, runs, index, gone = [], [], [], {}, []
    for rj in sorted((Path(a.work) / "out").rglob("run.json")):
        info = json.loads(rj.read_text())
        if "cases" not in info:                           # the command's own run.json of a run that was cut off
            continue
        kw = info.get("chosen")
        if kw is None:                                    # a run from before 2026-12-30 does not say how its cases were drawn: as this call says, else as the set gives them
            kw = {"fc": info["fc"]} if info["set"] in ("scene", "scene_lte", "loraiq", "oracle", "rfchallenge") or (info["set"], info["fc"]) == ("powder", 2452e6) else {}
            kw.update({k: v for k, v in (("path", a.path), ("n", a.n)) if v is not None})
        key = (info["set"], info["fc"], json.dumps(kw, sort_keys=True, default=str))
        if key not in index:
            index[key] = {c.name: c for c in SETS[info["set"]](**kw)}
        by = defaultdict(list)
        with open(rj.with_name("lut_boxes.csv"), newline="") as f:
            for r in csv.DictReader(f):
                by[r["capture"]].append(r)
        runs.append({k: v for k, v in info.items() if k not in ("cases", "stderr")})
        for name in info["cases"]:
            if name not in index[key]:
                gone.append(name)
                continue
            e, b = score_case(index[key][name], by.get(name, []), info["boxes"], "_default" if mode_of(info) == "default" else "")
            ems += e
            bxs += b
    write(out / "emissions.csv", ems)
    write(out / "boxes.csv", bxs)
    write(out / "runs.csv", runs)
    print(f"{len(runs)} runs, {len(ems)} true emissions, {len(bxs)} boxes -> {out}")
    if gone:
        print(f"NOT SCORED: {len(gone)} recordings are not in their set as it is read now ({', '.join(gone[:4])}{' ...' if len(gone) > 4 else ''}): "
              "a run from before 2026-12-30 keeps no --n, --select or --path: give the run's own, and NACW_TRUTH_WISIG as the run had it")
    return 0


# ------------------------------------------------------------------------------------------------ the numbers
def interval(rows: list[dict], good, n_boot: int = 2000, seed: int = 0) -> dict:
    """The share of rows with good(row), its 95 % interval from resampling recordings, and the counts. All or none good: the bound 1 - 0.05^(1/recordings)."""
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        g[r["recording"]][0] += bool(good(r))
        g[r["recording"]][1] += 1
    v = np.array(list(g.values()), float).reshape(-1, 2)
    n, k = int(v[:, 1].sum()), int(v[:, 0].sum())
    if not n:
        return {"n": 0, "k": 0, "share": None, "lo": None, "hi": None, "recordings": 0}
    if k in (0, n):
        edge = 1.0 - 0.05 ** (1.0 / len(v))
        lo, hi = (0.0, edge) if k == 0 else (1.0 - edge, 1.0)
    else:
        pick = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
        s = v[pick].sum(axis=1)
        lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return {"n": n, "k": k, "share": round(k / n, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "recordings": len(v)}


def text(d: dict) -> str:
    return "-" if not d["n"] else f"{100 * d['share']:.1f} % ({100 * d['lo']:.1f} to {100 * d['hi']:.1f}; {d['k']} of {d['n']}, {d['recordings']} rec.)"


def four_numbers(ems: list[dict], bxs: list[dict]) -> dict:
    owed = [e for e in ems if e["known"] == "1" and e["ceiling"] in ("verified", "confirmed") and e["cls"] != "smart_meter" and (e["snr"] == "" or float(e["snr"]) >= SNR_FLOOR)]
    four = [e for e in ems if e["cls"] in FOUR and e["outcome"] != "missed"]
    return {"hard labels right": interval([b for b in bxs if b["level"] == "confirmed"], lambda b: b["outcome"] == "hard right"),
            "soft labels right (verified)": interval([b for b in bxs if b["level"] == "verified"], lambda b: b["outcome"] == "soft right"),
            "best guesses right": interval([b for b in bxs if b["level"] == "candidate" and b["outcome"] != "band"], lambda b: b["outcome"] == "guess right"),
            "known waveforms found": interval(owed, lambda e: e["outcome"] in ("hard right", "soft right")),
            "unknown left without a name": interval(four, lambda e: e["outcome"] == "open"),
            "unknown without a verified or confirmed name": interval(four, lambda e: e["worst"] not in ("verified", "confirmed"))}


def load(folder: Path) -> tuple[list, list, list]:
    return tuple(list(csv.DictReader(open(folder / f"{n}.csv", newline=""))) for n in ("emissions", "boxes", "runs"))


def table(rows: list[dict], keys, col: str = "outcome") -> str:
    """Counts of `col` per value of `keys`, as Markdown."""
    names = [*X.OUTCOMES, "missed"]
    by = defaultdict(Counter)
    for r in rows:
        by[tuple(r[k] for k in keys)][r[col]] += 1
    used = [n for n in names if any(c[n] for c in by.values())]

    def order(k):
        return tuple((0, float(x), "") if x.replace(".", "", 1).replace("-", "", 1).isdigit() else (1, 0.0, x) for x in k)
    lines = ["| " + " | ".join([*keys, "n", *used]) + " |", "|" + "---|" * (len(keys) + 1 + len(used))]
    for k in sorted(by, key=order):
        c = by[k]
        lines.append("| " + " | ".join([*k, str(sum(c.values())), *(str(c[u]) for u in used)]) + " |")
    return "\n".join(lines)


PFA_BINS = (0, -4, -5, -6, -8, -12, -20, -50, -1e9)


def calibration(bxs: list[dict]) -> str:
    lines = ["| level | stated | boxes | wrong | observed error | expected at most |", "|---|---|---|---|---|---|"]
    for lv in ("verified", "confirmed"):
        rs = [(float(b["log10_pfa"]), b) for b in bxs if b["level"] == lv and b["log10_pfa"] != ""]
        for hi, lo in zip(PFA_BINS, PFA_BINS[1:]):
            s = [b for p, b in rs if lo < p <= hi]
            if s:
                w = sum("right" not in b["outcome"] for b in s)
                lines.append(f"| {lv} | log10_pfa {hi} to {lo if lo > -1e8 else 'less'} | {len(s)} | {w} | {w / len(s):.4f} | 10^{hi} |")
    cs = [(float(b["confidence"]), b) for b in bxs if b["level"] in ("candidate", "verified") and b["confidence"] != "" and b["outcome"] != "band"]
    for lo, hi in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, .9501), (.9501, .97), (.97, .98), (.98, 1.0)):
        s = [(c, b) for c, b in cs if lo < c <= hi]
        if s:
            w = sum("right" not in b["outcome"] for _, b in s)
            lines.append(f"| confidence | {lo:g} to {hi:g} (mean {np.mean([c for c, _ in s]):.3f}) | {len(s)} | {w} | {w / len(s):.4f} | {1 - np.mean([c for c, _ in s]):.3f} |")
    return "\n".join(lines)


def fit(ems: list[dict]) -> str:
    lines = ["| class | emissions with a box | median IoU | IoU in frequency | IoU in time | median edge error, share of the width (low, high) | IoU at least 0.5 |", "|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for e in ems:
        if e.get("iou"):
            by[e["cls"]].append(e)
    for c, es in sorted(by.items()):
        v = np.array([[float(e[k]) for k in ("iou", "iou_f", "iou_t")] + [float(e["d_lo"]) / float(e["bw"]), float(e["d_hi"]) / float(e["bw"])] for e in es])
        m = np.median(v, axis=0)
        lines.append(f"| {c} | {len(es)} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:+.3f}, {m[4]:+.3f} | {np.mean(v[:, 0] >= 0.5):.2f} |")
    return "\n".join(lines)


def cmd_tables(a) -> int:
    ems, bxs, runs = load(Path(a.out))
    parts = []

    def section(title, e, b):
        parts.append(f"\n## {title}\n")
        parts.extend(f"- {k}: {text(v)}" for k, v in four_numbers(e, b).items())
    def clock_right(r):              # recordings whose stated rate or centre is not the signal's are kept apart (their corrected twins are in)
        return r["set"] != "tprime" and not (r["set"] == "powder" and r["case"].split("_")[1] in ("4G", "5G") and not r["case"].endswith("_r768"))
    section("All runs with the right clock", [e for e in ems if clock_right(e)], [b for b in bxs if clock_right(b)])
    for bx in ("truth", "detector"):
        section(f"The same, {bx} boxes", [e for e in ems if clock_right(e) and e["boxes"] == bx], [b for b in bxs if clock_right(b) and b["boxes"] == bx])
    section("Every run", ems, bxs)
    for s, bx, fc in sorted({(r["set"], r["boxes"], r["fc_mhz"]) for r in ems + bxs}):
        def sel(rows):
            return [r for r in rows if (r["set"], r["boxes"], r["fc_mhz"]) == (s, bx, fc)]
        e, b = sel(ems), sel(bxs)
        section(f"{s}, {bx} boxes, {fc} MHz", e, b)
        parts += ["\nTrue emissions:\n", table(e, ("cls", "known", "ceiling")), "\nOutput boxes:\n", table(b, ("cls", "level"))]
        if bx == "detector":
            parts += ["\nFit of the boxes:\n", fit(e)]
    parts += ["\n## Calibration, all runs\n", calibration(bxs), "\n## Wrong confirmed labels\n"]
    parts += [f"- {b['set']} {b['boxes']} {b['fc_mhz']} {b['case']} t {b['t0']} s, {float(b['f_lo']) / 1e6:.3f}-{float(b['f_hi']) / 1e6:.3f} MHz: {b['label']} ({b['waveform']}) on {b['cls']} {b['var']}; {b['how']}; {b['bits']} bits"
              for b in bxs if b["level"] == "confirmed" and b["outcome"] != "hard right"]
    parts += ["\n## Time\n", "| set | boxes | MHz | rate, MSps | engine | runs | s of signal | s of run | run s per signal s |", "|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in runs:
        g[r["set"], r["boxes"], float(r["fc"]) / 1e6, float(r["rate"]) / 1e6, "NumPy" if r["cpu"] == "True" else "device"].append(r)
    for k, rs in sorted(g.items()):
        s, t = sum(float(r["signal_s"]) for r in rs), sum(float(r["run_s"]) for r in rs)
        parts.append("| " + " | ".join(f"{x:g}" if isinstance(x, float) else x for x in k) + f" | {len(rs)} | {s:.1f} | {t:.0f} | {t / s:.1f} |")
    (Path(a.out) / "tables.md").write_text("\n".join(parts) + "\n")
    print("\n".join(parts[:9]))
    return 0


def cmd_list(a) -> int:
    n, k = Counter(), 0
    for c in cases_of(a):
        k += 1
        for e in c.emissions():
            x = X.expect(e)
            n[e["cls"], "known" if x.known else "unknown", x.ceiling] += 1
    print(k, "recordings")
    for key, v in sorted(n.items()):
        print(*key, v)
    return 0


# ------------------------------------------------------------------------------------------------ stages 2 and 3 alone
def home(e: dict) -> tuple[list[str], float] | None:
    """(waveform ids to ask, the channel the emission is moved to): each class on a channel of its own waveform."""
    c, var, bw = e["cls"], e.get("var", ""), e["f_off_hi"] - e["f_off_lo"]
    if c == "802_11ax":
        return ["wifi_he_80211ax"], {1: 5180e6, 2: 5190e6, 4: 5210e6, 8: 5250e6}[max(1, round(bw / 20e6))]
    if c == "Bluetooth":
        return (["bluetooth_classic"], 2441e6) if "_le" not in var else (["bluetooth_le", "bluetooth_le_data", "bluetooth_le_ext_adv"], 2426e6)
    if c == "5G_Downlink":
        return ["nr_fr1_dl"], 2593e6
    if c == "LTE":
        return ["lte_downlink"], 2145e6
    if c == "wifi_n":                               # T-PRIME's files of this name hold VHT frames (2026-12-29)
        return ["wifi_ht_80211n", "wifi_vht_80211ac"], 2442e6
    if c in ("wifi_b", "wifi_g", "wifi_ax"):
        return [{"wifi_b": "wifi_80211b_dsss", "wifi_g": "wifi_ofdm_80211ag", "wifi_ax": "wifi_he_80211ax"}[c]], 2442e6
    if c == "NBIoT_915":
        return ["nbiot"], 915e6
    if c == "5GNR_915":
        return ["nr_fr1_dl"], 915e6
    if c == "LTE_POWDER":
        return ["lte_downlink"], 2685e6
    if c == "NR_POWDER":
        return ["nr_fr1_dl"], 2685e6
    if c == "wifi_a":
        return ["wifi_ofdm_5mhz"], 2452e6
    if c == "wifi_cut":
        return ["wifi_ofdm_80211ag"], 2462e6
    return None


PAD_S = 0.0005


def cmd_direct(a) -> int:
    """Per true emission: the verifier, the demodulator when it verified, and the level the ladder gives. NumPy."""
    from nacw.core import registry
    from nacw.core.capture import CaptureIQ, SnippetSource
    from nacw.core.types import Emission
    from nacw.pipeline.confidence import ladder
    rows = []
    for c in cases_of(a):
        if c.set == "loraiq":
            rows += direct_lora(c)
            continue
        if c.set == "drone":
            rows += direct_drone(c)
            write(Path(a.out), rows)
            print(c.name, len(rows), flush=True)
            continue
        size = np.dtype(NP_OF[c.dtype]).itemsize
        for i, e in enumerate(c.truth):
            h = home(e) if not a.ids else (a.ids, a.at)
            if h is None or (a.classes and e["cls"] not in a.classes) or (e["t1"] - e["t0"]) < a.min_dur:
                continue
            ids, ch = h
            fc = ch - 0.5 * (e["f_off_lo"] + e["f_off_hi"])
            s = max(0, c.start + int((e["t0"] - PAD_S) * c.rate))
            n = min(int((e["t1"] - e["t0"] + 2 * PAD_S) * c.rate), c.data.stat().st_size // size - s)
            iq = CaptureIQ(c.data, c.dtype, c.rate, fc, max_samples=max(n, 1 << 16), backend="numpy", start=s) if c.resample is None else SnippetSource(c.samples(), c.rate, fc)
            t0 = e["t0"] - (s - c.start) / c.rate if c.resample is None else e["t0"]
            em = Emission(source=iq, f_lo=fc + e["f_off_lo"], f_hi=fc + e["f_off_hi"], t0=max(t0 - 2e-5, 0.0), t1=t0 + e["t1"] - e["t0"] + 2e-5)
            for w in ids:
                v = registry.verifier(w).verify(em)
                d = registry.demodulator(w).demod(em, v) if v.verified and registry.demodulator(w) is not None else None
                level, _, _ = ladder(0.0, v, d)
                rows.append({"set": c.set, "case": c.name, "recording": c.recording, "snr": "" if c.snr is None else c.snr, "emission": i, "cls": e["cls"], "var": e.get("var", ""), "dur": e["t1"] - e["t0"],
                             "bw": e["f_off_hi"] - e["f_off_lo"], "waveform": w, "attempted": int(v.attempted), "level": level.name.lower(), "log10_pfa": "" if v.log10_pfa is None else round(v.log10_pfa, 2),
                             "bits": round(d.integrity_bits, 1) if d is not None else "", **c.meta})
            if c.resample is None:
                iq.free()
        print(c.name, Counter((r["cls"], r["level"]) for r in rows if r["case"] == c.name).most_common(12), flush=True)
        write(Path(a.out), rows)
    write(Path(a.out), rows)
    return 0


def direct_drone(c) -> list[dict]:
    """The channel search of tools/drone_truth.py (what file mode searches these channels with, no detector) and the Wi-Fi ids on seven channels: one row per find, or one that says none."""
    from tools import drone_truth as D
    e = c.emissions()[0]
    x = X.expect(e)
    got = D.one((str(c.data), c.meta["condition"], c.meta["folder"], c.meta["place"], True, "numpy", D.IDS))["found"]
    base = {"set": c.set, "case": c.name, "recording": c.recording, "snr": "", "emission": 0, "cls": e["cls"], "var": e["var"], "dur": e["t1"] - e["t0"], "bw": "", **c.meta}
    return [{**base, "waveform": w, "attempted": 1, "level": lv, "log10_pfa": p, "bits": "", "link": D.link_of(w, v) or "", "mhz": mhz, "outcome": X.judge(x, lv, w, "", v or "")}
            for w, lv, v, mhz, p in got] or [{**base, "waveform": "", "attempted": 1, "level": "detected", "log10_pfa": "", "bits": "", "link": "", "mhz": "", "outcome": "open"}]


def direct_lora(c) -> list[dict]:
    """A LoRaIQ recording is narrower than the band the LoRa verifier cuts, so the two stages get the samples themselves (verify_iq, demod_iq)."""
    from nacw.core import registry
    from nacw.pipeline.confidence import ladder
    x = np.fromfile(c.data, dtype=np.complex64)
    e = c.truth[0]
    v = registry.verifier("lora_us915").verify_iq(x, c.rate, 915e6)
    d = registry.demodulator("lora_us915").demod_iq(x, c.rate, 915e6, v) if v.verified else None
    level, _, _ = ladder(0.0, v, d)
    m = v.measurements or {}
    return [{"set": c.set, "case": c.name, "recording": c.recording, "snr": c.snr, "emission": 0, "cls": "LoRa", "var": f"sf{e['sf']}", "dur": e["t1"] - e["t0"], "bw": e["bw"], "waveform": "lora_us915",
             "attempted": int(v.attempted), "level": level.name.lower(), "log10_pfa": "" if v.log10_pfa is None else round(v.log10_pfa, 2), "bits": round(d.integrity_bits, 1) if d is not None else "",
             "area": c.meta["area"], "found_sf": m.get("sf", ""), "found_bw": m.get("bw_hz", m.get("bandwidth_hz", "")), "error": "" if v.attempted else v.evidence[:80]}]


NP_OF = {"cf32_le": np.complex64, "cf64_le": np.complex128}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("list", cmd_list), ("run", cmd_run), ("score", cmd_score), ("tables", cmd_tables), ("direct", cmd_direct)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        if name in ("list", "run", "direct"):
            p.add_argument("set", choices=sorted(SETS))
            p.add_argument("--select", nargs="*", default=None)
            p.add_argument("--fc", type=float, default=None)
        if name in ("list", "run", "direct", "score"):
            p.add_argument("--n", type=int, default=None, help="how many recordings are drawn (the adapter says of what)")
            p.add_argument("--path", default=None, help="set `folder`: the folder")
        if name in ("run", "score"):
            p.add_argument("--work", required=True)
        if name in ("score", "tables", "direct"):
            p.add_argument("--out", required=True)
        if name == "run":
            p.add_argument("--boxes", choices=("truth", "detector"), default="truth")
            p.add_argument("--cpu", action="store_true")
            p.add_argument("--group", type=int, default=None)
            how = p.add_mutually_exclusive_group()
            how.add_argument("--mode", choices=tuple(MODES), default="quick", help="quick: `nacw classify --quick --attempt-decode`, what the pinned floors were measured with; default: the command as it is, every possibility. Kept and scored apart")
            how.add_argument("--thorough", dest="mode", action="store_const", const="default", help="--mode default")
        if name == "direct":
            p.add_argument("--ids", nargs="*", default=None, help="ask these waveforms instead of the class's own, at --at")
            p.add_argument("--at", type=float, default=2441e6)
            p.add_argument("--classes", nargs="*", default=None)
            p.add_argument("--min-dur", type=float, default=0.0)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
