"""Three synthetic wide looks with the wave-3E waveforms among those that were there before, from their test transmitters.

    python -m tools.wave3e_scene --out <folder> [--snr 20] [--band vhf uhf lmr]
    nacw classify --quick <folder> --attempt-decode --no-write --report-dir <report>

`vhf`: 127.28 to 188.72 MHz, `uhf`: 424.28 to 485.72 MHz, `lmr`: 811.28 to 872.72 MHz, all at 61.44 MSps. Built as tools/wave3c_scene.py builds its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.wave3c_scene import build

VHF = [("acars_vhf", 131.55e6, None), ("aprs_ax25_1200", 144.39e6, None), ("dstar", 145.67e6, None), ("ysf_c4fm", 146.94e6, None), ("mdc1200", 152.3e6, None), ("lmr_analog_nbfm", 154.265e6, None),
       ("p25_phase1", 155.6475e6, None), ("lmr_analog_nbfm", 159.21e6, None), ("ais", 161.975e6, None), ("noaa_weather_radio", 162.55e6, None), ("dmr", 171.1e6, None)]
UHF = [("ysf_c4fm", 443.2e6, None), ("dstar", 444.8125e6, None), ("dmr", 451.8e6, None), ("lmr_analog_nbfm", 453.4625e6, None), ("mdc1200", 456.0875e6, None), ("nxdn", 458.9e6, "4800"),
       ("p25_phase1", 460.025e6, None), ("p25_phase1_lsm", 463.4875e6, None)]
LMR = [("p25_phase1_lsm", 851.3875e6, None), ("p25_phase1", 852.0125e6, None), ("p25_phase1_lsm", 853.8625e6, None), ("p25_phase2_tdma_outbound", 855.4625e6, None), ("dmr", 857.4375e6, None),
       ("lmr_analog_nbfm", 859.9625e6, None), ("nxdn", 861.7125e6, "9600"), ("p25_phase1_lsm", 866.2375e6, None)]
BANDS = {"vhf": (VHF, 158e6), "uhf": (UHF, 455e6), "lmr": (LMR, 842e6)}
RATE, SECONDS = 61.44e6, 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", nargs="*", default=list(BANDS), choices=list(BANDS))
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for b in a.band:
        scene, fc = BANDS[b]
        print(build(Path(a.out), RATE, fc, SECONDS, a.snr, a.seed, scene, name=f"wave3e_scene_{b}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
