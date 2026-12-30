"""A synthetic look of the 2.4 GHz band with the links of small aircraft beside Wi-Fi, Bluetooth and 802.15.4 (wave 3J).

    python -m tools.wave3j_scene --out <dir> [--rate 100e6] [--fc 2443e6] [--seconds 0.25] [--snr 20]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import wave3c_scene

SCENE = [("bluetooth_classic", 2403.0e6, None), ("wifi_ofdm_80211ag", 2412.0e6, None), ("ieee802154_oqpsk", 2425.0e6, None), ("dji_lightbridge_uplink", 2428.0e6, None), ("wifi_ofdm_5mhz", 2432.0e6, None),
         ("expresslrs_2g4", 2436.4e6, "250"), ("drone_wifi_link", 2447.0e6, None), ("dji_ocusync_link", 2466.5e6, "2"), ("dji_ocusync_uplink", 2477.5e6, "2")]


def build(out: Path, rate: float = 100e6, fc: float = 2443e6, seconds: float = 0.25, snr: float = 20.0, seed: int = 1, scene=SCENE) -> Path:
    return wave3c_scene.build(out, rate, fc, seconds, snr, seed, scene=scene, name="wave3j_scene")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    for k, v in (("rate", 100e6), ("fc", 2443e6), ("seconds", 0.25), ("snr", 20.0)):
        ap.add_argument(f"--{k}", type=float, default=v)
    a = ap.parse_args()
    print(build(Path(a.out), a.rate, a.fc, a.seconds, a.snr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
