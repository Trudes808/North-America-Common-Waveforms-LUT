"""A synthetic wide look with an ATSC 3.0 station between two ATSC 1.0 stations and beside an LTE downlink, from their test transmitters.

    python -m tools.wave3f_scene --out <folder> [--snr 15] [--seconds 0.5]
    nacw classify --quick <folder> --attempt-decode --no-write --report-dir <report>

561.28 to 622.72 MHz at 61.44 MSps, built as tools/wave3c_scene.py builds its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.wave3c_scene import build

SCENE = [("atsc_tv", 569e6, None), ("atsc3_tv", 575e6, None), ("atsc_tv", 581e6, None), ("lte_downlink", 619.5e6, None)]
RATE, CENTRE = 61.44e6, 592e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snr", type=float, default=15.0)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(build(Path(a.out), RATE, CENTRE, a.seconds, a.snr, a.seed, SCENE, name="wave3f_scene"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
