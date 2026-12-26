"""Test transmitter of Remote ID in Bluetooth LE legacy advertising: one made-up sender, messages in turn whose contents are random octets behind a right header, and a plain advertiser beside it."""
from __future__ import annotations

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place
from .ble_beacons_trackers import CHANNEL_HZ, ad, adv_packet_bits

NAMES = ("basic id", "location", "authentication", "self id", "system", "operator id")


def message(rng, kind: int) -> bytes:
    return bytes([kind << 4 | 2]) + bytes(rng.integers(0, 256, 24, dtype=np.uint8).tolist())


class RemoteIdBleSynth(Synth):
    waveform_id = "remote_id_astm_f3411"
    fs = 8e6
    fc_hz = 2426e6
    bw_hz = 1.2e6
    max_f_off_hz = 60e3
    max_t_off_s = 2e-3
    duration_s = 0.1
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        ch = int(rng.choice([37, 38, 39]))
        air, plain = (bytes(rng.integers(0, 256, 6, dtype=np.uint8).tolist()) for _ in range(2))
        t, sent = 0.001, []
        while t < self.duration_s - 0.005:
            k = (0, 1, 4, 3, 5, 2)[len(sent) % 6]
            for who, data in ((air, ad(0x16, b"\xfa\xff\x0d" + bytes([len(sent)]) + message(rng, k))), (plain, ad(0x09, b"ARGUS"))):
                p = who[::-1] + data
                place(buf, _sm.cpm(adv_packet_bits(bytes([0x42, len(p)]) + p, ch).astype(np.float64) * 2 - 1, 1e6, self.fs, 0.5, 0.5, 2), self.fs, t)
                t += float(rng.uniform(0.002, 0.006))
            sent.append(NAMES[k])
        return buf, {"fc_hz": CHANNEL_HZ[ch], "sent": sent}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f["senders"] == 1 and set(f["message_types"]) <= set(truth["sent"]) and sum(f["message_types"].values()) == f["pdus"])


SYNTH = RemoteIdBleSynth()
