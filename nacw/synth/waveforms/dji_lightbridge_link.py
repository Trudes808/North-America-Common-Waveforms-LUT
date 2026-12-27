"""Test transmitter of a Lightbridge 2 downlink: bursts of a preamble without prefix and 10 to 60 symbols of 864 carriers (prefix an eighth) at 22.4 MHz, the data symbols random QPSK (the frame is not public)."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import data, ofdm
from ._base import Synth


def generator(n: int) -> list[int]:
    """x^11 + x^2 + 1 from ones, as a shift register."""
    r, out = [1] * 11, []
    for _ in range(n):
        out.append(r[-1])
        r = [r[-1] ^ r[1]] + r[:-1]
    return out


class LightbridgeDownlinkSynth(Synth):
    """SNR in 9.46 MHz, of a burst while it is on."""

    waveform_id = "dji_lightbridge_link"
    fs = 22.4e6
    fc_hz = 2426.5e6
    channels_hz = (2416.5e6, 2426.5e6, 2436.5e6, 2446.5e6, 2456.5e6, 2466.5e6)
    bw_hz = 9.46e6
    duration_s = 0.02
    max_f_off_hz = 8e3
    max_t_off_s = 1e-3
    confirm_expected = False
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        v = np.zeros(865, dtype=complex)
        even = [k for k in range(-432, 433, 2) if k]
        v[np.array(even) + 432] = (2.0 * np.array(generator(436)[4:]) - 1) * np.sqrt(2)
        first = ofdm(v, 432, 2048, 0)
        out, n, bursts = [], 0, 0
        while n < self.duration_s * self.fs:
            m = int(rng.integers(10, 60))
            b = [first] + [ofdm(data(rng, 432), 432, 2048, 256) for _ in range(m)] + [np.zeros(int(rng.integers(3000, 40000)), dtype=complex)]
            out += b
            n += sum(len(x) for x in b)
            bursts += 1
        return np.concatenate(out).astype(np.complex64), {"bursts": bursts}

    def check(self, truth, d):
        return 0 < d.fields.get("preambles", 0) <= truth["bursts"] and d.variant == "DJI_Lightbridge_2_downlink"


SYNTH = LightbridgeDownlinkSynth()
