"""Two synthetic wide looks with the aviation waveforms among those that were there before, from their test transmitters (wave 3D).

    python -m tools.wave3d_scene --out <folder> [--snr 20] [--band vhf | nav]
    nacw classify --quick <folder> --attempt-decode --no-write --report-dir <report>

`vhf`: 109.28 to 170.72 MHz at 61.44 MSps, voice, ACARS and VDL2 beside weather radio and land-mobile carriers. `nav` and `nav_high`: 962.6 to 1085.4 and 1050.6 to
1173.4 MHz at 122.88 MSps, DME of both kinds, interrogations, UAT, Mode S and Mode A / C replies. Built as tools/wave3c_scene.py builds its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.wave3c_scene import build

VHF = [("air_band_voice", 119.1e6, None), ("air_band_voice", 121.9e6, None), ("air_band_voice", 124.35e6, None), ("air_band_voice", 127.85e6, None), ("air_band_voice", 134.675e6, None),
       ("acars_vhf", 129.125e6, None), ("acars_vhf", 131.55e6, None), ("acars_vhf", 131.725e6, None), ("vdl2_136975", 136.725e6, None), ("vdl2_136975", 136.975e6, None),
       ("p25_phase1", 155.0025e6, None), ("dmr", 158.4e6, None), ("noaa_weather_radio", 162.55e6, None)]
NAV_LOW = [("uat_978", 978e6, None), ("dme", 1001e6, "beacon"), ("dme", 1017e6, "beacon"), ("ssr_interrogation_1030", 1030e6, None), ("dme", 1041e6, None), ("dme", 1072e6, None)]
NAV_HIGH = [("dme", 1066e6, None), ("mode_s_adsb_1090", 1090e6, None), ("ssr_mode_ac_reply_1090", 1090e6, None), ("dme", 1101e6, None), ("dme", 1127e6, None), ("dme", 1160e6, "beacon")]
BANDS = {"vhf": (VHF, 61.44e6, 140e6, 1.0), "nav": (NAV_LOW, 122.88e6, 1024e6, 0.3), "nav_high": (NAV_HIGH, 122.88e6, 1112e6, 0.3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", nargs="*", default=list(BANDS), choices=list(BANDS))
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for b in a.band:
        scene, rate, fc, seconds = BANDS[b]
        print(build(Path(a.out), rate, fc, seconds, a.snr, a.seed, scene, name="wave3d_scene"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
