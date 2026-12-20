"""Test transmitter of Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery: on 2.4 GHz channel 6, a P2P group owner
(a printer-like DIRECT-xx group: beacons with the WFA P2P element, OUI type 9, and RSN) and a NAN device (NAN
service discovery frames to 51:6f:9a:01:00:00 with a Service Descriptor attribute, and a NAN cluster beacon), all
at 6 Mbps as non-HT PPDUs (nacw.core.wifi.tx). The frames are 802.11 non-HT PPDUs, so the non-HT verifier
legitimately verifies and confirms them too (`also_valid_as`)."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


def nan_sdf(src: str, cluster: str, service_id: bytes, rng, seq: int = 0) -> bytes:
    hdr = bytes([0xD0, 0x00, 0x00, 0x00]) + bytes.fromhex("516f9a010000") + tx.mac_addr(src) + tx.mac_addr(cluster)
    hdr += (seq << 4).to_bytes(2, "little")
    body = bytes([0x04, 0x09, 0x50, 0x6F, 0x9A, 0x13])
    sda = service_id + bytes([1, 0, 0x10]) + bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())
    body += bytes([0x03]) + len(sda).to_bytes(2, "little") + sda             # Service Descriptor attribute
    f = hdr + body
    return f + tx.crc32(f)


def nan_beacon(src: str, cluster: str, rng) -> bytes:
    hdr = bytes([0x80, 0x00, 0x00, 0x00]) + b"\xff" * 6 + tx.mac_addr(src) + tx.mac_addr(cluster) + b"\x00\x00"
    body = int(rng.integers(1, 1 << 40)).to_bytes(8, "little") + (512).to_bytes(2, "little") + (0x0420).to_bytes(2, "little")
    nan_ie = bytes([0x50, 0x6F, 0x9A, 0x13, 0x00, 0x0D, 0x00]) + bytes(rng.integers(0, 256, 13, dtype=np.uint8).tolist())
    body += bytes([221, len(nan_ie)]) + nan_ie
    f = hdr + body
    return f + tx.crc32(f)


def p2p_beacon(bssid: str, ssid: str, rng) -> bytes:
    p2p_ie = bytes([0x50, 0x6F, 0x9A, 0x09, 0x02, 0x02, 0x00, 0x25, 0x00])   # P2P Capability attribute
    return tx.beacon(bssid, ssid, 6, tsf_us=int(rng.integers(1, 1 << 40)), extra_elements=bytes([221, len(p2p_ie)]) + p2p_ie)


class WifiDirectNanSynth(Synth):
    waveform_id = "wifi_direct_nan"
    also_valid_as = ("wifi_ofdm_80211ag",)
    fs = 20e6
    fc_hz = 2437e6
    bw_hz = 20e6
    max_f_off_hz = 50e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        go = tx.random_mac(rng)
        ssid = "DIRECT-" + "".join(chr(int(c)) for c in rng.integers(97, 123, 2)) + "-NACW Printer"
        nan_dev = tx.random_mac(rng)
        cluster = "50:6f:9a:01:" + ":".join(f"{int(v):02x}" for v in rng.integers(0, 256, 2))
        sid = bytes(rng.integers(0, 256, 6, dtype=np.uint8).tolist())
        ppdus = [tx.nonht_ppdu(p2p_beacon(go, ssid, rng), 6, int(rng.integers(1, 128))),
                 tx.nonht_ppdu(nan_beacon(nan_dev, cluster, rng), 6, int(rng.integers(1, 128))),
                 tx.nonht_ppdu(nan_sdf(nan_dev, cluster, sid, rng, 1), 6, int(rng.integers(1, 128))),
                 tx.nonht_ppdu(p2p_beacon(go, ssid, rng), 6, int(rng.integers(1, 128))),
                 tx.nonht_ppdu(nan_sdf(nan_dev, cluster, sid, rng, 2), 6, int(rng.integers(1, 128)))]
        x, starts = tx.scene(ppdus, rng, gap_us=(200.0, 1200.0))
        return x, {"ssid": ssid, "service_id": sid.hex(), "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        return bool(d.ok and (truth["ssid"] in d.fields.get("ssids", [])
                              or truth["service_id"] in d.fields.get("nan_service_ids", {})))


SYNTH = WifiDirectNanSynth()
