"""Test transmitter of Wi-Fi non-HT OFDM (802.11a / g): one access point on 5 GHz channel 36 sending beacons at
6 Mbps (SSID, country, RSN) and protected data / ACK MPDUs at random legacy rates, as complete non-HT PPDUs
(nacw.core.wifi.tx: scramble, BCC, puncture, interleave, map, pilots, IFFT), at 20 MSps with random gaps, carrier
offset (+-100 kHz) and start delay. Only non-HT PPDUs: other generations have their own transmitters."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WifiNonHtSynth(Synth):
    waveform_id = "wifi_ofdm_80211ag"
    fs = 20e6
    fc_hz = 5180e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        bssid = tx.random_mac(rng, local=False)
        ssid = "NACW-" + "".join(chr(int(c)) for c in rng.integers(65, 91, 5))
        sta = tx.random_mac(rng)
        ppdus = []
        for i in range(2):
            ppdus.append(tx.nonht_ppdu(tx.beacon(bssid, ssid, 36, tsf_us=int(rng.integers(1, 1 << 40)), seq=i), 6,
                                       int(rng.integers(1, 128))))
        for i in range(3):
            rate = int(rng.choice([12, 18, 24, 36, 48, 54]))
            ppdus.append(tx.nonht_ppdu(tx.data_frame(bssid, sta, int(rng.integers(40, 400)), rng, seq=i), rate,
                                       int(rng.integers(1, 128))))
            ppdus.append(tx.nonht_ppdu(tx.ack_frame(sta), 24, int(rng.integers(1, 128))))
        x, starts = tx.scene(ppdus, rng)
        return x, {"ssid": ssid, "bssid": bssid, "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        return bool(d.ok and truth["ssid"] in d.fields.get("ssids", []))


SYNTH = WifiNonHtSynth()
