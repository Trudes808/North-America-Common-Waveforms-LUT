"""Detection curves: probability of verification and of confirmation against SNR, -5 to 30 dB in 5 dB steps.

For every waveform with a SYNTH test transmitter, NACW_CURVE_TRIALS cases (default 10) per SNR with random carrier
and timing offsets go through the verifier and, when it verifies, the demodulator; the ladder decides the level.
Writes tests/results/detection_curves.md (table + the lowest SNR with >= 90 % verification / confirmation) and
.json. `slow`.

    python -m pytest -m slow tests/test_detection_curves.py
    python -m tests.test_detection_curves [--trials 20] [--only dmr]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level

from tests._stages import WAVEFORMS, run_stages

SNRS = tuple(float(s) for s in range(-5, 31, 5))
RESULTS = Path(__file__).resolve().parent / "results"


def curve(wid: str, trials: int, snrs=SNRS) -> dict:
    sy = registry.synth(wid)
    out = {}
    for snr in snrs:
        nv = nc = 0
        t0 = time.time()
        for k in range(trials):
            rng = np.random.default_rng(zlib.crc32(f"{wid}/{snr}/{k}".encode()))
            try:
                v, d, lvl, _ = run_stages(wid, sy.case(rng, snr))
            except Exception:  # noqa: BLE001  a crash counts as a miss and is reported by the round-trip tests
                continue
            nv += int(v is not None and v.verified)
            nc += int(lvl == Level.CONFIRMED)
        out[snr] = {"verified": nv / trials, "confirmed": nc / trials, "seconds": round(time.time() - t0, 2)}
    return out


def min_snr(c: dict, key: str, p: float = 0.9):
    """Lowest SNR from which every higher step stays >= p (None if 30 dB does not reach it)."""
    best = None
    for snr in sorted(c, reverse=True):
        if c[snr][key] >= p:
            best = snr
        else:
            break
    return best


def write(curves: dict, trials: int) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = ["# Detection curves (synthetic frames, random carrier and timing offsets)", "",
         f"{trials} trials per point. P(verified) / P(confirmed) per SNR (dB, signal on-power over the SYNTH reference bandwidth).", "",
         "| waveform | " + " | ".join(f"{s:g}" for s in SNRS) + " | 90 % verified | 90 % confirmed |",
         "|---|" + "---|" * len(SNRS) + "---|---|"]
    for wid, c in curves.items():
        cells = [f"{c[s]['verified']:.1f} / {c[s]['confirmed']:.1f}" for s in SNRS]
        mv, mc = min_snr(c, "verified"), min_snr(c, "confirmed")
        L.append(f"| {wid} | " + " | ".join(cells) + f" | {'-' if mv is None else f'{mv:g} dB'} | {'-' if mc is None else f'{mc:g} dB'} |")
    p = RESULTS / "detection_curves.md"
    p.write_text("\n".join(L) + "\n")
    (RESULTS / "detection_curves.json").write_text(json.dumps({"trials": trials, "curves": {w: {str(k): v for k, v in c.items()} for w, c in curves.items()}}, indent=1))
    return p


@pytest.mark.slow
def test_detection_curves():
    trials = int(os.environ.get("NACW_CURVE_TRIALS", "10"))
    curves = {w: curve(w, trials) for w in WAVEFORMS}
    write(curves, trials)
    for wid, c in curves.items():
        assert c[30.0]["verified"] >= 0.9, f"{wid} does not verify at 30 dB"
        if registry.synth(wid).confirm_expected:
            assert c[30.0]["confirmed"] >= 0.9, f"{wid} does not confirm at 30 dB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    curves = {}
    for w in WAVEFORMS:
        if a.only and w not in a.only:
            continue
        curves[w] = curve(w, a.trials)
        print(w, {k: (v["verified"], v["confirmed"]) for k, v in curves[w].items()}, flush=True)
    print(write(curves, a.trials))
    return 0


if __name__ == "__main__":
    sys.exit(main())
