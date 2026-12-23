#!/usr/bin/env python3
"""A synthetic 2.4 GHz scene for ARGUS's snippet_classifier_core_test (branch live_demo_sage_dev of the Holohub clone; docs/ARGUS_BRIDGE.md).

    python tools/argus_bridge_scene.py <folder>        writes iq.cf32, boxes.txt and args.txt (the arguments that follow <python>)

0.8 s at 8 MSps around 2425.5 MHz: a Bluetooth LE advertiser on channel 38, from 0.3 s on an 802.15.4 network on channel 15; the boxes on the
detector's rows and columns, cut at its frame edges, as tests/test_argus_loop.py has them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nacw.integrations.argus.geometry import frame_geometry  # noqa: E402
from tests._argus import cut_frames  # noqa: E402
from tests.test_live_scenario import BIN, FC, FS, band_a  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    x, boxes = band_a(np.random.default_rng(7), 0.8, zig_from=0.3)
    (x / 30.0).astype(np.complex64).tofile(out / "iq.cf32")
    b = [(np.floor((f - w / 2) / BIN) * BIN, np.ceil((f + w / 2) / BIN) * BIN, t, d) for f, w, t, d in boxes]
    n = frame_geometry(FS)["frame_samples"]
    with open(out / "boxes.txt", "w") as f:
        for k, ss in cut_frames(x, FS, FC, b).items():
            for s in ss:
                a = s.annotations[0]
                f.write(f"{k} {s.orig_sample_start - (k - 1) * n} {s.orig_sample_count} {a.freq_lower_hz:.6f} {a.freq_upper_hz:.6f}\n")
    (out / "args.txt").write_text("\n".join([str(out / "iq.cf32"), f"{FS:.0f}", f"{FC:.0f}", str(n), str(out / "boxes.txt"),
                                             json.dumps({"center_hz": FC, "budget_fraction": 1.0})]) + "\n")
    print((out / "args.txt").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
