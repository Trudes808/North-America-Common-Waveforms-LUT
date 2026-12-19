"""Test transmitter of Wi-Fi 6 / 802.11ax HE: HE SU PPDUs at 20 MHz on 5 GHz channel 36 of one BSS colour
(nacw.core.wifi.tx.he_su_ppdu: legacy preamble, L-SIG and RL-SIG with LENGTH mod 3 = 1, HE-SIG-A with the CRC-4,
HE-STF, HE-LTF and random 78.125 kHz data symbols; the receivers stop at HE-SIG-A), eight per case so that the
CRC-4s add up to a confirmation. Only HE PPDUs."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WifiHeSynth(Synth):
    waveform_id = "wifi_he_80211ax"
    fs = 20e6
    fc_hz = 5180e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.012
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        color = int(rng.integers(1, 64))
        ppdus = [tx.he_su_ppdu(int(rng.integers(4, 20)), rng=rng, mcs=int(rng.integers(0, 12)), bss_color=color,
                               txop=int(rng.integers(0, 128)), ul_dl=int(rng.integers(0, 2))) for _ in range(8)]
        x, starts = tx.scene(ppdus, rng)
        return x, {"bss_color": color, "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        return bool(d.ok and str(truth["bss_color"]) in {str(k) for k in d.fields.get("bss_colors", {})})


SYNTH = WifiHeSynth()
