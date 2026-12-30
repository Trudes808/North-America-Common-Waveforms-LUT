#!/usr/bin/env python3
"""Where stages 2 and 3 spend their time: seconds per waveform and stage (verify / demodulate) per capture, from the
same runs the real-capture tests make, with every pinned row checked while it measures.

    python tools/bench_ladder.py [--captures fm cell700 ...] [--engines batch-numpy batch-cupy legacy] [--slow]
           [--out bench.md] [--json bench.json] [--profile <dir>]

Each run is `nacw classify --quick <OTA capture> --masks M12S --no-write --attempt-decode --quiet --measure <engine>` (as
tests/test_real_captures.py runs it; NACW_BACKEND set per engine), with timers around

    measure    stage1_lut.measure_all (the stage-1 measurement of every track)
    ladder     pipeline.cascade.apply_ladder and run_ladders (stages 2 / 3 of every track, attribution and coexist included;
               phase 8P: run_ladders is the grouped ladder, every track in lockstep)
    boxes      pipeline.cascade.add_box_labels (phase 6B: every detector box labelled from the pooled events; absent before)
    verify     every Verifier.verify call, per waveform: calls, calls that ran (not skipped), seconds (own time: a stage
               call made inside another is charged to the inner one), seconds of signal cut for it (the length of
               every band it extracted from the recording, cached cuts not counted again)
    demod      the same for every Demodulator.demod call

On CuPy the device is synchronised around every stage call (the seconds are the call's, not a queue's). After the
run the rows are compared with the pinned baselines exactly as the test does (tests/_helpers; legacy: identical;
batch engines: the measured-number rule), so a speed change that moves a result shows up here. Exit status 1 when a
run does not reproduce its pinned rows or a batch fell back to the legacy measurement, or (engine batch-cupy-device, stages 2 / 3
on device arrays, phase 8P) a stage call failed (core.stage_engine.FALLBACKS; counted and reported for every engine).

`--profile <dir>` also writes a cProfile of every run (<dir>/<capture>-<engine>.pstats). Writes into its report files
and a scratch report folder only, never into a dataset.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CAPTURES = {"fm": "n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1", "cell700": "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1",
            "ism900": "n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "adsb": "n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1",
            "hdtv": "n320_hdtv_uhf_499-531MHz_c515M_r31p25M_g55_ch1", "wifi5g": "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0",
            "cell850ul": "n320_cell850_uplink_825-835MHz_narrow_c830M_r10p24M_g60_ch1",
            "ism2g4n": "n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0",
            "ism2g4f": "n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0"}
SLOW = ("ism2g4f",)
# engine -> (stage-1 measurement, backend, stage-2/3 engine: host arrays, or the device's own, phase 8P core/stage_engine.py;
# ladder: None the default (grouped, pipeline/grouped.py), "per-track" the ladder before phase 8P)
ENGINES = {"legacy": ("legacy", None, "host", None), "batch-numpy": ("batch", "numpy", "host", None),
           "batch-cupy": ("batch", "cupy", "host", None), "batch-cupy-device": ("batch", "cupy", "device", None),
           "batch-cupy-pertrack": ("batch", "cupy", "host", "per-track")}


class StageClock:
    """Own seconds, calls and cut signal seconds per (waveform, stage) over the verify / demod calls of a run."""

    def __init__(self, sync):
        self.sync = sync
        self.rows = defaultdict(lambda: {"calls": 0, "ran": 0, "s": 0.0, "signal_s": 0.0, "samples": 0})
        self.stack: list[list] = []                       # [key, t_start, child seconds]

    def wrap(self, obj, method: str, stage: str):
        """Replace obj.<method> by a timed call; returns what to restore (an instance attribute it had, else None)."""
        own = obj.__dict__.get(method)
        fn = getattr(obj, method)
        key = (obj.waveform_id, stage)

        def timed(*a, **kw):
            self.sync()
            self.stack.append([key, time.perf_counter(), 0.0])
            try:
                r = fn(*a, **kw)
            finally:
                self.sync()
                k, t0, child = self.stack.pop()
                dt = time.perf_counter() - t0
                row = self.rows[k]
                row["calls"] += 1
                row["s"] += dt - child
                if self.stack:
                    self.stack[-1][2] += dt
            for x in (r if isinstance(r, list) else [r]):
                if getattr(x, "attempted", False):
                    row["ran"] += 1
            return r
        setattr(obj, method, timed)
        return own

    def cut(self, n: int, fs: float) -> None:
        if self.stack and fs:
            row = self.rows[self.stack[-1][0]]
            row["signal_s"] += n / fs
            row["samples"] += int(n)


@contextlib.contextmanager
def instrumented(sync):
    """Timers on every registered verifier / demodulator, on Emission.extract, measure_all and apply_ladder."""
    from nacw.core import registry
    from nacw.core.types import Emission
    from nacw.pipeline import cascade
    clock = StageClock(sync)
    saved = []
    for stage, meth, objs in (("verify", "verify", [registry.verifier(w) for w in registry.available("verify")]),
                              ("demod", "demod", [registry.demodulator(w) for w in registry.available("demod")]),
                              # phase 8P: the grouped ladder's many-emission calls (their nested verify / demod calls are
                              # charged to themselves; calls then counts both)
                              ("verify", "verify_many", [registry.verifier(w) for w in registry.available("verify")]),
                              ("demod", "demod_many", [registry.demodulator(w) for w in registry.available("demod")])):
        for o in objs:
            if o is not None:
                saved.append((o, meth, clock.wrap(o, meth, stage)))
    ext = Emission.extract

    def extract(self, *a, **kw):
        y, fs, ts = ext(self, *a, **kw)
        clock.cut(len(y), fs)
        return y, fs, ts
    Emission.extract = extract
    phases = {"measure_s": 0.0, "ladder_s": 0.0, "boxes_s": 0.0}

    def timed(fn, key):
        def w(*a, **k):
            sync()
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                sync()
                phases[key] += time.perf_counter() - t
        return w
    saved_c = (cascade.measure_all, cascade.apply_ladder, getattr(cascade, "add_box_labels", None), getattr(cascade, "run_ladders", None))
    cascade.measure_all = timed(cascade.measure_all, "measure_s")
    cascade.apply_ladder = timed(cascade.apply_ladder, "ladder_s")
    if saved_c[3] is not None:                            # phase 8P: the grouped ladder (every track's stage calls in rounds)
        cascade.run_ladders = timed(saved_c[3], "ladder_s")
    if saved_c[2] is not None:
        cascade.add_box_labels = timed(saved_c[2], "boxes_s")
    try:
        yield clock, phases
    finally:
        for o, meth, own in saved:
            if own is None:
                delattr(o, meth)                          # back to the class method
            else:
                setattr(o, meth, own)
        Emission.extract = ext
        cascade.measure_all, cascade.apply_ladder = saved_c[:2]
        if saved_c[2] is not None:
            cascade.add_box_labels = saved_c[2]
        if saved_c[3] is not None:
            cascade.run_ladders = saved_c[3]


def check_rows(capture: str, measure: str, report: Path, stages: str = "host") -> list[str]:
    """The test's assertions as a list of differences (empty: the pinned rows are reproduced); the device engine's rows
    under the device rule (tests/_helpers.device_normalized)."""
    from tests._helpers import (DATA, LADDER_COLUMNS, batch_normalized, compare_regions, device_normalized, pinned_summaries_only, read_rows,
                                sdw_columns)
    norm = device_normalized if stages == "device" else batch_normalized
    from tools.evaluate_ladder_changes import compare_regions as stage1_check

    def by_capture(path):
        rows = read_rows(path)
        by = {}
        for r in rows:
            by.setdefault(r["capture"], []).append(r)
        return by, sdw_columns(list(rows[0]))
    old_by = by_capture(DATA / "real_regions_corrected.csv")[0]
    lad_by, sdw_cols = by_capture(DATA / "real_regions_ladder.csv")
    new = read_rows(report / "lut_regions.csv")
    box_diffs = []
    if (DATA / "real_boxes_summary.csv").exists():                 # phase 6B: the pinned box summary, as the test checks it
        from tests._helpers import box_summary, compare_box_summary
        pinned = [r for r in read_rows(DATA / "real_boxes_summary.csv") if r["capture"] == capture]
        boxes = read_rows(report / "lut_boxes.csv") if (report / "lut_boxes.csv").exists() else []
        tracks = {r["track"] for r in new}
        box_diffs = compare_box_summary(pinned, box_summary(boxes)) if boxes else ["no lut_boxes.csv"]
        box_diffs += [] if {b["track"] for b in boxes} <= tracks else ["box rows of unknown tracks"]
    if measure == "legacy":
        _, s1 = stage1_check(old_by[capture], new, capture)
        diffs = compare_regions(lad_by[capture], pinned_summaries_only(lad_by[capture], new), LADDER_COLUMNS + ["decode_summary"] + sdw_cols,
                                map_old=False)
        return s1 + diffs + box_diffs
    new_s1, _ = norm(old_by[capture], new, sdw_cols)
    _, s1 = stage1_check(old_by[capture], new_s1, capture)
    new_lad, _ = norm(lad_by[capture], new, sdw_cols)
    new_lad = pinned_summaries_only(lad_by[capture], new_lad)
    return s1 + compare_regions(lad_by[capture], new_lad, LADDER_COLUMNS + ["decode_summary"] + sdw_cols, map_old=False) + box_diffs


def run_one(ota: Path, capture: str, engine: str, scratch: Path, profile_dir: Path | None) -> dict:
    from nacw import cli
    from nacw.core import stage_engine
    from nacw.core.backend import free_pools
    from nacw.stage1_lut import measure_batch as mb
    measure, backend, stages, ladder = ENGINES[engine]
    old_env = os.environ.get("NACW_BACKEND")
    if backend:
        os.environ["NACW_BACKEND"] = backend
    sync = (lambda: None)
    if backend == "cupy":
        import cupy
        sync = (lambda: cupy.cuda.Device().synchronize())
    report = Path(tempfile.mkdtemp(prefix=f"{capture[:24]}-{engine}-", dir=scratch))
    mb.reset_fallbacks()
    stage_engine.reset_fallbacks()
    prof = None
    if profile_dir is not None:
        import cProfile
        prof = cProfile.Profile()
    try:
        with instrumented(sync) as (clock, phases):
            t0 = time.perf_counter()
            if prof is not None:
                prof.enable()
            rc = cli.main(["classify", "--quick", str(ota / capture), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet",
                           "--report-dir", str(report), "--measure", measure, "--stages", stages]
                          + (["--ladder", ladder] if ladder else []))
            if prof is not None:
                prof.disable()
            total = time.perf_counter() - t0
    finally:
        if old_env is None:
            os.environ.pop("NACW_BACKEND", None)
        else:
            os.environ["NACW_BACKEND"] = old_env
        free_pools()
    if prof is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        prof.dump_stats(str(profile_dir / f"{capture}-{engine}.pstats"))
    diffs = check_rows(capture, measure, report, stages) if rc == 0 else [f"classify returned {rc}"]
    fb = mb.fallback_count() if measure == "batch" else 0
    sfb = stage_engine.fallback_count()                     # stage-2/3 calls that failed (phase 8P); must be 0 on the device
    stage_rows = {f"{w}/{s}": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for (w, s), r in sorted(clock.rows.items())}
    return {"capture": capture, "mode": "quick", "engine": engine, "total_s": round(total, 2), "measure_s": round(phases["measure_s"], 2),
            "ladder_s": round(phases["ladder_s"], 2), "boxes_s": round(phases["boxes_s"], 2),
            "stages_s": round(sum(r["s"] for r in clock.rows.values()), 2),
            "pinned_ok": not diffs and fb == 0 and (sfb == 0 or stages == "host"), "diffs": diffs[:50], "n_diffs": len(diffs),
            "fallbacks": fb, "stage_engine": stages, "stage_fallbacks": sfb, "stage_fallback_events": stage_engine.fallback_events()[:20],
            "stages": stage_rows,
            "report": str(report)}


def table(results: list[dict]) -> str:
    engines = list(dict.fromkeys(r["engine"] for r in results))
    caps = list(dict.fromkeys(r["capture"] for r in results))
    by = {(r["capture"], r["engine"]): r for r in results}
    L = ["## Per capture, quick mode (seconds: measurement / ladder / box labels / whole run; pinned rows reproduced?)", "",
         "| capture | " + " | ".join(engines) + " |", "|---|" + "---|" * len(engines)]
    for c in caps:
        cells = []
        for e in engines:
            r = by.get((c, e))
            cells.append("" if r is None else f"{r['measure_s']:.1f} / {r['ladder_s']:.1f} / {r.get('boxes_s', 0.0):.2f} / {r['total_s']:.1f} "
                         f"{'ok' if r['pinned_ok'] else 'DIFF ' + str(r['n_diffs']) + (' fb ' + str(r['fallbacks']) if r['fallbacks'] else '')}"
                         f"{' stage fallbacks ' + str(r.get('stage_fallbacks', 0)) if r.get('stage_fallbacks') else ''}")
        L.append(f"| {c[:44]} | " + " | ".join(cells) + " |")
    L.append("| **sum** | " + " | ".join(f"{sum(by[(c, e)]['measure_s'] for c in caps if (c, e) in by):.1f} / "
                                        f"{sum(by[(c, e)]['ladder_s'] for c in caps if (c, e) in by):.1f} / "
                                        f"{sum(by[(c, e)].get('boxes_s', 0.0) for c in caps if (c, e) in by):.2f} / "
                                        f"{sum(by[(c, e)]['total_s'] for c in caps if (c, e) in by):.1f}" for e in engines) + " |")
    pairs = [(a, b) for a, b in (("batch-cupy-pertrack", "batch-cupy-device"), ("batch-cupy", "batch-cupy-device")) if a in engines and b in engines]
    if pairs:                                                  # phase 8P: host arrays against device arrays, side by side
        a, b = pairs[0]
        L += ["", f"## Stages 2 / 3: {a} against {b} (ladder seconds, whole run, pinned rows, stage fallbacks)", "",
              f"| capture | ladder s {a} | ladder s {b} | x | run s {a} | run s {b} | pinned {a} / {b} | stage fallbacks {a} / {b} |",
              "|---|---:|---:|---:|---:|---:|---|---|"]
        for c in caps:
            ra, rb = by.get((c, a)), by.get((c, b))
            if ra is None or rb is None:
                continue
            L.append(f"| {c[:44]} | {ra['ladder_s']:.1f} | {rb['ladder_s']:.1f} | {ra['ladder_s'] / max(rb['ladder_s'], 1e-3):.1f} | "
                     f"{ra['total_s']:.1f} | {rb['total_s']:.1f} | {'ok' if ra['pinned_ok'] else 'DIFF ' + str(ra['n_diffs'])} / "
                     f"{'ok' if rb['pinned_ok'] else 'DIFF ' + str(rb['n_diffs'])} | {ra.get('stage_fallbacks', 0)} / {rb.get('stage_fallbacks', 0)} |")
        sa = sum(by[(c, a)]['ladder_s'] for c in caps if (c, a) in by and (c, b) in by)
        sb = sum(by[(c, b)]['ladder_s'] for c in caps if (c, a) in by and (c, b) in by)
        L.append(f"| **sum** | {sa:.1f} | {sb:.1f} | {sa / max(sb, 1e-3):.1f} | | | | |")
    L += ["", "## Per waveform and stage (own seconds; calls / ran; seconds of signal cut; s per signal-second)", ""]
    for e in engines:
        L += [f"### {e}", "", "| capture | waveform / stage | calls | ran | seconds | signal s | s per signal s |", "|---|---|---:|---:|---:|---:|---:|"]
        rows = []
        for c in caps:
            r = by.get((c, e))
            if r is None:
                continue
            for k, v in r["stages"].items():
                if v["calls"]:
                    rows.append((v["s"], c, k, v))
        for s, c, k, v in sorted(rows, key=lambda x: -x[0]):
            if s < 0.05:
                continue
            L.append(f"| {c[5:30]} | {k} | {v['calls']} | {v['ran']} | {s:.2f} | {v['signal_s']:.2f} | "
                     f"{(s / v['signal_s']) if v['signal_s'] else float('nan'):.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", nargs="*", default=None, help=f"short names ({', '.join(CAPTURES)}); default all but the slow ones")
    ap.add_argument("--slow", action="store_true", help="include the 100 MSps capture (as NACW_SLOW_REAL=1)")
    ap.add_argument("--engines", nargs="*", default=["batch-numpy", "batch-cupy"], choices=list(ENGINES))
    ap.add_argument("--scratch", default=None, help="report folders of the runs (default: a temporary folder)")
    ap.add_argument("--profile", default=None, help="write a cProfile of every run into this folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    from nacw.core.backend import gpu_available
    from tests._helpers import ota_root
    ota = ota_root()
    if ota is None:
        print("OOD_captures/OTA not found", file=sys.stderr)
        return 2
    names = a.captures or [k for k in CAPTURES if k not in SLOW or a.slow]
    engines = [e for e in a.engines if e != "batch-cupy" or gpu_available()]
    scratch = Path(a.scratch or tempfile.mkdtemp(prefix="bench_ladder-"))
    scratch.mkdir(parents=True, exist_ok=True)
    results = []
    for n in names:
        cap = CAPTURES.get(n, n)
        for e in engines:
            r = run_one(ota, cap, e, scratch, Path(a.profile) if a.profile else None)
            results.append(r)
            top = sorted(r["stages"].items(), key=lambda kv: -kv[1]["s"])[:4]
            print(f"{n:10s} {e:17s} measure {r['measure_s']:7.1f}  ladder {r['ladder_s']:7.1f}  boxes {r['boxes_s']:5.2f}  total {r['total_s']:7.1f}  "
                  f"{'pinned ok' if r['pinned_ok'] else 'PINNED DIFF ' + str(r['n_diffs'])}  stage fallbacks {r['stage_fallbacks']}  top: "
                  + ", ".join(f"{k} {v['s']:.1f}" for k, v in top), flush=True)
            for d in r["diffs"][:5]:
                print("     ", d, flush=True)
            if a.json:
                Path(a.json).write_text(json.dumps(results, indent=1))
    text = table(results)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0 if all(r["pinned_ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
