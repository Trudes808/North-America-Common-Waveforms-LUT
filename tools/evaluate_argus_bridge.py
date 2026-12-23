#!/usr/bin/env python3
"""How long does `classify_batch` hold its caller, and do the device buffers come back? (docs/ARGUS_BRIDGE.md, tier 1)

    python tools/evaluate_argus_bridge.py --select wifi_2g4_2387 [--loops 5] [--budget 0.5]

A recorded sink folder is put on the GPU and handed over frame by frame at the pace of the radio, as bare device pointers with an owner each, while the
classifier works in its own thread of this process (one interpreter lock for both, as in the C++ operator).
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nacw.integrations.argus import ArgusClassifier, SignalSnippet, SnippetBatchMessage  # noqa: E402
from nacw.integrations.argus.geometry import frame_geometry  # noqa: E402
from nacw.integrations.argus.sink import read_folder  # noqa: E402
from tools.evaluate_argus_snippets import find, frames_of, recording  # noqa: E402


class Owner:
    alive = 0

    def __init__(self, a):
        self.a = a
        Owner.alive += 1

    def __del__(self):
        Owner.alive -= 1


def main() -> int:
    import cupy as cp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", nargs="+", required=True)
    ap.add_argument("--loops", type=int, default=5)
    ap.add_argument("--budget", type=float, default=0.5)
    a = ap.parse_args()
    for name, folder, data in find(a.select):
        _, rate, fc = recording(data)
        frames = frames_of(read_folder(folder, fc))
        frame_s = frame_geometry(rate)["frame_s"]
        dev = {f: [cp.asarray(s.device_iq) for s in ss] for f, ss in frames.items()}
        clf = ArgusClassifier(center_hz=fc, budget_fraction=a.budget, warm_up=(rate, fc), hold_s=2.0)
        took, level, refused, peak, late = [], {}, 0, 0, 0.0
        t0 = time.perf_counter()
        for k in range(a.loops):
            for f, ss in frames.items():
                due = t0 + (k * max(frames) + f) * frame_s
                time.sleep(max(0.0, due - time.perf_counter()))
                late = max(late, time.perf_counter() - due)
                sn = []
                for i, (s, x) in enumerate(zip(ss, dev[f])):
                    y = x.copy()                           # the snipper's pool: a buffer of its own each time
                    sn.append(SignalSnippet(f, s.orig_sample_start, s.orig_sample_count, rate, s.sample_rate_hz, s.center_freq_hz, s.n_iq, int(y.data.ptr), s.annotations,
                                            owner=Owner(y), ref=(k, f, i)))
                del y
                cp.cuda.get_current_stream().synchronize()
                b = SnippetBatchMessage(sn, f)
                t1 = time.perf_counter()
                r = clf.classify_batch(b)
                took.append(time.perf_counter() - t1)
                refused += not r.accepted
                level.update({q.ref: q.level for q in r.snippets})
                peak = max(peak, Owner.alive)
                del sn, b, r
        at_once = Counter(level.values())
        clf.wait(5.0)
        level.update({u.ref: u.level for u in clf.updates()})
        clf.close()
        gc.collect()
        ms = 1e3 * np.array(took)
        n = max(len(level), 1)
        print(f"{name.split('/')[1][:40]:40s} {n / (a.loops * max(frames) * frame_s):6.0f} snippets/s | classify_batch p50 {np.percentile(ms, 50):.2f} p99 {np.percentile(ms, 99):.1f} "
              f"max {ms.max():.1f} ms | labelled in the answer {100 * (1 - at_once['open detection'] / n):.1f}%, after updates {100 * (1 - Counter(level.values())['open detection'] / n):.1f}% "
              f"| refused {refused} of {len(took)} batches | buffers held at most {peak}, left {Owner.alive} | errors {clf.stats['errors']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
