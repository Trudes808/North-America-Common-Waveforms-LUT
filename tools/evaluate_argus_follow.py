#!/usr/bin/env python3
"""How fast and how completely `nacw argus-follow` labels a sink folder that fills while it runs (docs/ARGUS_BRIDGE.md).

    python tools/evaluate_argus_follow.py --out <scratch> --select fm_broadcast_73 wifi_2g4_2387 [--speeds 1 2 4] [--loops 5] [--runs 1]

Two processes per run, as in use: the follower (compiled for the band first, `--warm-up-rate`) and tools/argus_replay_sink.py, which links the recorded
files into an empty folder at the pace of the radio (`--speeds` times it). Latencies are the follower's own (summary.json): from the moment a file's link was
made. "Final" is the last time a label changed while the run lasted. A loop is the same second again: from the second on, most boxes are known.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.evaluate_argus_snippets import find, recording  # noqa: E402


def one(name: str, folder: Path, data: Path, out: Path, speed: float, loops: int, extra: list, drain_s: float = 3.0) -> dict:
    _, rate, fc = recording(data)
    out.mkdir(parents=True, exist_ok=True)
    sink, res, ready = out / "sink", out / "follow", out / "ready"
    for p in (sink, res):
        if p.exists():
            raise SystemExit(f"{p} exists: use a new --out")
    ready.unlink(missing_ok=True)
    f = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "nacw.cli", "argus-follow", str(sink), "--out", str(res), "--center-hz", str(fc), "--warm-up-rate", str(rate),
                          "--idle-exit", str(drain_s), "--ready-file", str(ready), "--quiet", *extra], cwd=ROOT)
    try:
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "argus_replay_sink.py"), str(folder), str(sink), "--speed", str(speed), "--loops", str(loops),
                            "--wait-for", str(ready)], cwd=ROOT, capture_output=True, text=True, timeout=900, check=True)
        f.wait(timeout=300)
    finally:
        if f.poll() is None:
            f.kill()
    s = json.loads((res / "summary.json").read_text())
    s["replay"] = json.loads(r.stdout.strip().splitlines()[-1])
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--select", nargs="+", required=True)
    ap.add_argument("--speeds", nargs="+", type=float, default=[1.0])
    ap.add_argument("--loops", type=int, default=5)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--follow-args", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    rows = []
    g = lambda d, k: d.get(k, float("nan"))                                                                        # noqa: E731
    for name, folder, data in find(a.select):
        for speed in a.speeds:
            for run in range(a.runs):
                s = one(name, folder, data, a.out / f"{name.replace('/', '__')}_x{speed:g}_{run}", speed, a.loops, a.follow_args)
                rows.append({"capture": name, "speed": speed, "run": run, **s})
                (a.out / "rows.json").write_text(json.dumps(rows, indent=1))
                sub, fst, fin = s["arrival_to_submitted_s"], s["arrival_to_first_label_s"], s["arrival_to_last_change_s"]
                print(f"{name.split('/')[1][:40]:40s} {speed:g}x | {s['snippets'] / max(s['replay']['seconds'], 1e-9):6.0f} snippets/s | labelled {100 * s['share_labelled']:5.1f}% "
                      f"(verified+ {100 * s['share_verified_or_better']:5.1f}%) | taken in p50 {1e3 * g(sub, 'p50'):4.0f} p99 {1e3 * g(sub, 'p99'):5.0f} ms | first label p50 {1e3 * g(fst, 'p50'):5.0f} "
                      f"p90 {1e3 * g(fst, 'p90'):5.0f} ms, within 0.1 s {100 * s['at_once']:3.0f}% | final p50 {1e3 * g(fin, 'p50'):5.0f} p90 {1e3 * g(fin, 'p90'):5.0f} ms | "
                      f"work/stream {s['work_per_stream_s']:.2f} | ledger {s['ledger']} | left {sum(s['still_queued'].values())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
