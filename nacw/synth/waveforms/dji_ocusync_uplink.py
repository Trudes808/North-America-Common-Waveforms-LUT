"""Test transmitter of one channel of an OcuSync control uplink: hops of seven symbols of 72 carriers at 3.84 MHz with random QPSK, the reference symbols where the generation has them (measured, see
nacw/core/uas/ocusync.py), one hop every 8 to 14 ms (a hopper returns to a channel seldom)."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import chu, data, ofdm
from ._base import Synth

ROOTS = {1: 40, 2: 50, 3: 26}
REFERENCES = {1: (0, 5, 6), 2: (0, 5), 3: (0, 6)}


class OcuSyncUplinkSynth(Synth):
    """SNR in 1.1 MHz, of a hop while it is on."""

    waveform_id = "dji_ocusync_uplink"
    fs = 3.84e6
    fc_hz = 2431.5e6
    bw_hz = 1.1e6
    duration_s = 0.06
    max_f_off_hz = 6e3
    max_t_off_s = 2e-3
    confirm_expected = False
    confirm_min_snr_db = 99.0
    generation: int | None = None
    mode: str | None = None              # the generation, as scenes name it

    def frames(self, rng):
        g = int(self.generation or self.mode or rng.integers(1, 4))
        ref = chu(ROOTS[g], 73)
        x = np.zeros(int(self.duration_s * self.fs), dtype=complex)
        t, hops = 0.0005, 0
        while t < self.duration_s - 0.001:
            size = [18, 18] if g != 2 else [11, 10]                       # prefixes at 3.84 MHz (generation 2: a symbol of 266.7 samples)
            b = np.concatenate([ofdm(ref if i in REFERENCES[g] else data(rng, 36), 36, 256, size[i % 2]) for i in range(7)])
            a = int(t * self.fs)
            x[a: a + len(b)] += b[: len(x) - a]
            hops += 1
            t += float(rng.uniform(8e-3, 14e-3))
        return x.astype(np.complex64), {"generation": g, "hops": hops, "kind": f"generation {g}"}

    def check(self, truth, d):
        return d.fields.get("generation") == truth["generation"] and 0 < d.fields.get("hops", 0) <= truth["hops"]


SYNTH = OcuSyncUplinkSynth()
