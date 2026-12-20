"""Test transmitter of Apple AWDL: two peers on 5 GHz channel 149 sending AWDL action frames (PSF and MIF: broadcast,
the AWDL BSSID 00:25:00:ff:94:73, category 127, OUI 00:17:f2, type 8, version 1.0, TLVs of random content) at
6 Mbps as non-HT PPDUs (nacw.core.wifi.tx), with the timing of an availability window. The frames are 802.11
non-HT PPDUs, so the non-HT verifier legitimately verifies and confirms them too (`also_valid_as`)."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth

AWDL_BSSID = "00:25:00:ff:94:73"


def awdl_frame(src: str, subtype: int, rng, seq: int = 0) -> bytes:
    hdr = bytes([0xD0, 0x00, 0x00, 0x00]) + b"\xff" * 6 + tx.mac_addr(src) + tx.mac_addr(AWDL_BSSID)
    hdr += (seq << 4).to_bytes(2, "little")
    body = bytes([0x7F, 0x00, 0x17, 0xF2, 0x08, 0x10, subtype, 0x00])
    body += int(rng.integers(0, 1 << 32)).to_bytes(4, "little") + int(rng.integers(0, 1 << 32)).to_bytes(4, "little")
    for t in (4, 5, 6, 7, 18):                                 # TLVs: type, LE16 length, value (random content)
        n = int(rng.integers(4, 24))
        body += bytes([t]) + n.to_bytes(2, "little") + bytes(rng.integers(0, 256, n, dtype=np.uint8).tolist())
    f = hdr + body
    return f + tx.crc32(f)


class WifiAwdlSynth(Synth):
    waveform_id = "wifi_awdl_apple"
    also_valid_as = ("wifi_ofdm_80211ag",)
    fs = 20e6
    fc_hz = 5745e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        peers = [tx.random_mac(rng) for _ in range(2)]
        ppdus = []
        for i in range(4):
            ppdus.append(tx.nonht_ppdu(awdl_frame(peers[i % 2], 0 if i < 2 else 3, rng, seq=i), 6, int(rng.integers(1, 128))))
        x, starts = tx.scene(ppdus, rng, gap_us=(200.0, 1500.0))
        return x, {"peers": peers, "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("protocol_frames", {}).get("awdl_action", 0) >= 1
                    and d.fields.get("n_transmitters", 0) >= 1)


SYNTH = WifiAwdlSynth()
