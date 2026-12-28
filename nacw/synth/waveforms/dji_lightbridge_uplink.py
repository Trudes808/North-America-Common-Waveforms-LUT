"""Test transmitter of one channel of a Lightbridge 2 uplink: hops of 5 to 25 symbols of 108 carriers (10.9375 kHz, prefix an eighth) at 5.6 MHz, random QPSK, a short plain carrier before some of them as
the recordings show it."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import data, ofdm
from ._base import Synth


class LightbridgeUplinkSynth(Synth):
    """SNR in 1.19 MHz, of a hop while it is on."""

    waveform_id = "dji_lightbridge_uplink"
    fs = 5.6e6
    fc_hz = 2424e6
    bw_hz = 1.19e6
    duration_s = 0.05
    max_f_off_hz = 8e3
    max_t_off_s = 2e-3
    confirm_expected = False
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=complex)
        t, hops = 0.001, 0
        while t < self.duration_s - 0.003:
            m = int(rng.integers(5, 26))
            b = np.concatenate([ofdm(data(rng, 54), 54, 512, 64) for _ in range(m)])
            a = int(t * self.fs)
            if rng.random() < 0.5:
                x[a - 2000: a] += 0.05
            x[a: a + len(b)] += b[: len(x) - a]
            hops += 1
            t += m * 103e-6 + float(rng.uniform(5e-3, 12e-3))
        return x.astype(np.complex64), {"hops": hops}

    def check(self, truth, d):
        return 0 < d.fields.get("hops", 0) <= truth["hops"] and abs(d.fields["width_mhz"] - 1.19) < 0.2


SYNTH = LightbridgeUplinkSynth()
