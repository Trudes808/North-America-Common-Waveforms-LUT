"""Test transmitter of Wi-Fi 4 / 802.11n HT: HT-mixed PPDUs of one 2.4 GHz network on channel 6, one spatial
stream, BCC, 20 MHz (nacw.core.wifi.tx.ht_ppdu: legacy preamble, spoofed L-SIG, HT-SIG with CRC-8, HT-STF, HT-LTF,
DATA with the HT interleaver): a beacon and protected QoS data frames at MCS 0-7, some aggregated (A-MPDU), some
with the short GI. Only HT PPDUs."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WifiHtSynth(Synth):
    waveform_id = "wifi_ht_80211n"
    fs = 20e6
    fc_hz = 2437e6
    bw_hz = 20e6
    max_f_off_hz = 50e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        bssid = tx.random_mac(rng, local=False)
        ssid = "NACW-" + "".join(chr(int(c)) for c in rng.integers(65, 91, 5))
        sta = tx.random_mac(rng)
        mcs_list = []
        ppdus = [tx.ht_ppdu(tx.beacon(bssid, ssid, 6), 0, int(rng.integers(1, 128)))]
        mcs_list.append(0)
        for i in range(5):
            m = int(rng.integers(0, 8))
            mcs_list.append(m)
            d = tx.data_frame(bssid, sta, int(rng.integers(60, 500)), rng, seq=i)
            if rng.random() < 0.4:
                ppdus.append(tx.ht_ppdu(tx.ampdu([d, tx.data_frame(bssid, sta, 80, rng, seq=i + 10)]), m,
                                        int(rng.integers(1, 128)), aggregation=True, short_gi=bool(rng.random() < 0.5)))
            else:
                ppdus.append(tx.ht_ppdu(d, m, int(rng.integers(1, 128)), short_gi=bool(rng.random() < 0.3)))
        x, starts = tx.scene(ppdus, rng)
        return x, {"ssid": ssid, "mcs": sorted(set(mcs_list)), "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        got = {int(k) for k in d.fields.get("mcs", {})}
        return bool(d.ok and got and got <= set(truth["mcs"]))


SYNTH = WifiHtSynth()
