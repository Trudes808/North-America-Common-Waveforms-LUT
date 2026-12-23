#!/usr/bin/env python3
"""Make a recorded ARGUS sink folder appear again, file by file, as the running application would write it.

    python tools/argus_replay_sink.py <recorded folder | .../snippets> <scratch folder> [--speed 1] [--loops 1] [--pace stream|written] [--wait-for <file>]

Only symbolic links are made (nothing is copied): the samples' first, then the metadata's, as the sink writes them. `--pace stream` (default): a frame's
files appear together when the frame ends on the radio, `--speed` times faster than real time; `written`: with the gaps the files were written with
(offline preprocessing: about the same rate, without the radio's rhythm). `--loops`: the folder again, under new names; its frame numbers start
over, which is what a restart of the application looks like. `--wait-for`: start when this file exists (`nacw argus-follow --ready-file`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nacw.integrations.argus.geometry import frame_geometry  # noqa: E402

META, DATA = ".sigmf-meta", ".sigmf-data"


def snippets_dir(p: Path) -> Path:
    p = Path(p)
    if p.name == "snippets" or any(p.glob("*" + META)) and not any(p.glob("*.source" + META)):
        return p
    hits = sorted(q for q in p.rglob("snippets") if q.is_dir())
    if len(hits) != 1:
        raise SystemExit(f"{p}: {len(hits)} snippets folders; name one")
    return hits[0]


def schedule(folder: Path, pace: str = "stream") -> tuple[list, float]:
    """[(seconds from the start, file stem)] and the length of the recording in seconds."""
    rows, end = [], 0.0
    for m in sorted(folder.glob("*" + META)):
        stem = m.name[: -len(META)]
        j = json.loads(m.read_text())
        a = j["annotations"]
        rate = float(j["global"].get("wfgt:orig_sample_rate") or j["global"]["core:sample_rate"])
        fs = frame_geometry(rate)["frame_samples"]
        f = max(int(x.get("wfgt:frame_number", 0)) for x in a)
        t = f * fs / rate
        end = max(end, t)
        rows.append((t if pace == "stream" else (folder / (stem + DATA)).stat().st_mtime_ns * 1e-9, f, stem))
    rows.sort()
    if pace == "written" and rows:
        t0 = rows[0][0]
        rows = [(t - t0, f, s) for t, f, s in rows]
        end = rows[-1][0]
    return [(t, s) for t, _, s in rows], end


def play(folder: Path, out: Path, speed: float = 1.0, loops: int = 1, pace: str = "stream", clock=time.monotonic) -> dict:
    rows, length = schedule(folder, pace)
    out.mkdir(parents=True, exist_ok=True)
    t0, late, n = clock(), 0.0, 0
    for k in range(loops):
        for t, stem in rows:
            due = t0 + (k * length + t) / speed
            while (d := due - clock()) > 0:
                time.sleep(min(d, 0.05))
            late = max(late, -d)
            name = stem if loops == 1 else f"r{k:03d}_{stem}"
            for ext in (DATA, META):
                if (folder / (stem + ext)).exists():
                    os.symlink(folder / (stem + ext), out / (name + ext))
            n += 1
    return {"files": n, "seconds": round(clock() - t0, 3), "stream_s": round(length * loops, 3), "speed": speed, "latest_s": round(late, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--pace", choices=("stream", "written"), default="stream")
    ap.add_argument("--wait-for", type=Path, default=None)
    a = ap.parse_args()
    folder = snippets_dir(a.folder)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty")
    while a.wait_for is not None and not a.wait_for.exists():
        time.sleep(0.05)
    print(json.dumps(play(folder, a.out, a.speed, a.loops, a.pace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
