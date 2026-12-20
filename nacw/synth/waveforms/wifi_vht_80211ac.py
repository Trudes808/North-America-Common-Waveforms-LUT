"""Test transmitter of Wi-Fi 5 / 802.11ac VHT: SU VHT PPDUs at 20 MHz on 5 GHz channel 36 (nacw.core.wifi.tx.vht_ppdu:
legacy preamble, L-SIG, VHT-SIG-A with CRC-8 and the reserved bits, VHT-STF, VHT-LTF, VHT-SIG-B and random data
tones; the receivers stop at VHT-SIG-A), from one station (Group ID 0, its partial AID) and its AP (Group ID 63).
Only VHT PPDUs."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WifiVhtSynth(Synth):
    waveform_id = "wifi_vht_80211ac"
    fs = 20e6
    fc_hz = 5180e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        paid = int(rng.integers(1, 512))
        mcs_used = set()
        ppdus = []
        for i in range(6):
            m = int(rng.integers(0, 9))
            mcs_used.add(m)
            gid = 0 if i % 2 else 63
            ppdus.append(tx.vht_ppdu(int(rng.integers(6, 40)), m, rng=rng, group_id=gid, partial_aid=paid if gid == 0 else 0))
        x, starts = tx.scene(ppdus, rng)
        return x, {"mcs": sorted(mcs_used), "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        got = {int(k) for k in d.fields.get("mcs_su", {})}
        return bool(d.ok and got and got <= set(truth["mcs"]))


SYNTH = WifiVhtSynth()
