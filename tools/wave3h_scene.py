"""A synthetic look of 2400-2483 MHz: Wi-Fi, Bluetooth in three forms and 802.15.4 beside the ids of wave 3H: an Enhanced ShockBurst link, extended advertising at 2 Msym/s and in LE Coded, a microwave oven.

    python -m tools.wave3h_scene --out <dir> [--rate 100e6] [--fc 2437.5e6] [--seconds 0.4] [--snr 22]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import wave3c_scene

# (waveform, MHz, mode). The LE ones say the channel index their packets are whitened for.
SCENE = [("wifi_ofdm_80211ag", 2412e6, None), ("bluetooth_le", 2426e6, None), ("nordic_esb_2g4_gfsk", 2431e6, None), ("bluetooth_le_ext_adv", 2440e6, 17), ("ieee802154_oqpsk", 2445e6, None),
         ("microwave_oven", 2460e6, "transformer"), ("bluetooth_classic", 2475e6, None), ("bluetooth_le_ext_adv", 2478e6, 36)]


def build(out: Path, rate: float = 100e6, fc: float = 2437.5e6, seconds: float = 0.4, snr: float = 22.0, seed: int = 1, scene=SCENE) -> Path:
    return wave3c_scene.build(out, rate, fc, seconds, snr, seed, scene=scene, name="wave3h_scene")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    for k, v in (("rate", 100e6), ("fc", 2437.5e6), ("seconds", 0.4), ("snr", 22.0)):
        ap.add_argument(f"--{k}", type=float, default=v)
    a = ap.parse_args()
    print(build(Path(a.out), a.rate, a.fc, a.seconds, a.snr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
