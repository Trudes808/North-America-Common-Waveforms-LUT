"""Test transmitter of a drone's Wi-Fi link: beacons, RTS, CTS and protected data frames between two stations whose made-up addresses begin with a prefix of a drone maker (nacw.core.wifi.tx, 802.11 non-HT PPDUs, so
the non-HT verifier rightly takes them too)."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth

MAKERS = {"DJI": "60:60:1f", "Parrot": "90:03:b7", "Skydio": "38:1d:14"}


def address(rng, prefix: str) -> str:
    return prefix + "".join(f":{int(v):02x}" for v in rng.integers(0, 256, 3))


def control(kind: int, to: str, by: str | None = None) -> bytes:
    f = bytes([kind << 4 | 4, 0, 0x40, 0]) + tx.mac_addr(to) + (tx.mac_addr(by) if by else b"")
    return f + tx.crc32(f)


class DroneWifiSynth(Synth):
    waveform_id = "drone_wifi_link"
    also_valid_as = ("wifi_ofdm_80211ag",)
    fs = 20e6
    fc_hz = 2437e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        maker = str(rng.choice(list(MAKERS)))
        air, ground = address(rng, MAKERS[maker]), address(rng, MAKERS[maker])
        seed = lambda: int(rng.integers(1, 128))                                             # noqa: E731
        ppdus = [tx.nonht_ppdu(tx.beacon(air, "TEST", 6, tsf_us=int(rng.integers(1, 1 << 40)), seq=1), 6, seed())]
        for i in range(3):
            ppdus += [tx.nonht_ppdu(control(11, ground, air), 24, seed()), tx.nonht_ppdu(control(12, air), 24, seed()),
                      tx.nonht_ppdu(tx.data_frame(air, ground, int(rng.integers(40, 300)), rng, seq=i), 12, seed())]
        x, _ = tx.scene(ppdus, rng)
        return x, {"maker": maker, "kind": maker}

    def check(self, truth, d):
        return bool(d.ok and list(d.fields.get("makers", {})) == [truth["maker"]] and d.variant == f"{truth['maker']}_WiFi")


SYNTH = DroneWifiSynth()
