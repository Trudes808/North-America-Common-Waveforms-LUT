"""Test transmitter of Remote ID over Wi-Fi: beacons with the vendor element or NAN service frames, a message pack of random contents behind right headers, among an access point's ordinary beacons."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import ODID_NAMES, odid_message
from ...core.wifi import tx
from ._base import Synth


class RemoteIdWifiSynth(Synth):
    waveform_id = "remote_id_wifi"
    also_valid_as = ("wifi_ofdm_80211ag", "wifi_direct_nan")
    fs = 20e6
    fc_hz = 2437e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        air = tx.random_mac(rng)
        nan = bool(rng.random() < 0.5)
        kinds = [0, 1, 4] + ([5] if rng.random() < 0.5 else [])
        ppdus = []
        for i in range(3):
            pack = bytes([0xF2, 25, len(kinds)]) + b"".join(odid_message(rng, k) for k in kinds)
            if nan:
                head = bytes([0xD0, 0, 0, 0]) + bytes.fromhex("516f9a010000") + tx.mac_addr(air) + bytes.fromhex("506f9a0100ff") + bytes([i << 4, 0])
                info = bytes.fromhex("8869199d9209") + bytes([1, 0, 0x10, len(pack) + 1, i]) + pack
                f = head + bytes.fromhex("0409506f9a13") + bytes([3]) + len(info).to_bytes(2, "little") + info
            else:
                e = bytes.fromhex("fa0bbc0d") + bytes([i]) + pack
                f = tx.beacon(air, "TEST", 6, tsf_us=int(rng.integers(1, 1 << 40)), seq=i)[:-4] + bytes([221, len(e)]) + e
            ppdus.append(tx.nonht_ppdu(f + tx.crc32(f), 6, int(rng.integers(1, 128))))
            ppdus.append(tx.nonht_ppdu(tx.beacon(tx.random_mac(rng), "OTHER", 6, seq=i), 6, int(rng.integers(1, 128))))
        x, _ = tx.scene(ppdus, rng)
        return x, {"carrier": "NAN" if nan else "beacon", "kinds": sorted(ODID_NAMES[k] for k in kinds), "n": 3, "kind": "NAN" if nan else "beacon"}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f["carriers"] == [truth["carrier"]] and sorted(f["message_types"]) == truth["kinds"] and f["frames_checked"] <= truth["n"])


SYNTH = RemoteIdWifiSynth()
