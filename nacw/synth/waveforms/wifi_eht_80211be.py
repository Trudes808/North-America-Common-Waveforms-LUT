"""Test transmitter of Wi-Fi 7 / 802.11be EHT: EHT MU PPDUs (SU type) at 20 MHz on 6 GHz channel 5 of one BSS
colour (nacw.core.wifi.tx.eht_mu_ppdu: legacy preamble, L-SIG and RL-SIG with LENGTH mod 3 = 0, U-SIG with the
CRC-4, PHY version 0 and the validate bits, EHT-SIG, EHT-STF / LTF and random data symbols; the receivers stop at
U-SIG), eight per case. Only EHT PPDUs."""
from __future__ import annotations

import numpy as np

from ...core.wifi import tx
from ._base import Synth


class WifiEhtSynth(Synth):
    waveform_id = "wifi_eht_80211be"
    fs = 20e6
    fc_hz = 5975e6
    bw_hz = 20e6
    max_f_off_hz = 100e3
    max_t_off_s = 0.5e-3
    duration_s = 0.012
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        color = int(rng.integers(1, 64))
        ppdus = [tx.eht_mu_ppdu(int(rng.integers(4, 16)), rng=rng, n_eht_sig=int(rng.integers(1, 3)), bss_color=color,
                                txop=int(rng.integers(0, 128))) for _ in range(8)]
        x, starts = tx.scene(ppdus, rng)
        return x, {"bss_color": color, "n_ppdus": len(ppdus)}

    def check(self, truth, d):
        return bool(d.ok and str(truth["bss_color"]) in {str(k) for k in d.fields.get("bss_colors", {})})


SYNTH = WifiEhtSynth()
