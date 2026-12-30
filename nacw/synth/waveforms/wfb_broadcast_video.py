"""Test transmitter of a WFB-ng video link: broadcast data frames with its header and random contents as HT PPDUs (one stream, MCS 1 to 3), beside an access point's data."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WfbSynth(Synth):
    waveform_id = "wfb_broadcast_video"
    also_valid_as = ("wifi_ht_80211n",)
    fs = 20e6
    fc_hz = 5805e6
    channels_hz = (5180e6, 5200e6, 5220e6, 5240e6, 5745e6, 5765e6, 5785e6, 5805e6)
    bw_hz = 20e6
    max_f_off_hz = 50e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        link = b"WB" + bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())
        ppdus = []
        for i in range(6):
            f = bytes([8, 1, 0, 0]) + b"\xff" * 6 + link + link + (i << 4).to_bytes(2, "little") + bytes([1]) + bytes(rng.integers(0, 256, int(rng.integers(200, 700)), dtype=np.uint8).tolist())
            ppdus.append(tx.ht_ppdu(f + tx.crc32(f), int(rng.integers(1, 4)), int(rng.integers(1, 128))))
        ppdus.append(tx.ht_ppdu(tx.data_frame(tx.random_mac(rng), tx.random_mac(rng), 200, rng, seq=1), 1, 17))
        x, _ = tx.scene(ppdus, rng)
        return x, {"n": 6}

    def check(self, truth, d):
        return bool(d.ok and d.fields["links"] == 1 and 1 <= d.fields["frames_checked"] <= truth["n"])


SYNTH = WfbSynth()
