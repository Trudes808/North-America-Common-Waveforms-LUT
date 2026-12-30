"""Test transmitter of an EDACS control channel: 288-bit frames with arbitrary messages and valid coding, 9600 bit/s Gaussian FSK (BT 0.5), +-2.8 kHz. In memory only."""
from __future__ import annotations

import numpy as np

from ...core.fec import edacs as fec
from .. import modulators as _sm
from ._base import Synth


class EdacsSynth(Synth):
    waveform_id = "edacs_control"
    fs = 76800.0
    fc_hz = 857.4375e6
    bw_hz = 16e3
    max_f_off_hz = 1.0e3
    max_t_off_s = 0.02
    duration_s = 1.0
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 12.0

    def frames(self, rng):
        n = 34
        m = rng.integers(0, 2, (n, 2, 28)).astype(np.uint8)
        idle = np.arange(n) % 3 == 2                              # what an idle channel repeats
        m[idle] = m[2]
        at = int(rng.integers(0, fec.FRAME))
        bits = fec.encode(m).reshape(-1)[at:]
        return _sm.cpm(2.0 * bits - 1.0, 9600.0, self.fs, 2 * 2.8e3 / 9600.0, 0.5, 2), {"distinct": len({x.tobytes() for x in m.reshape(-1, 28)})}

    def check(self, truth, d):
        return bool(d.ok and 3 <= d.fields["distinct_words"] <= truth["distinct"])


SYNTH = EdacsSynth()
