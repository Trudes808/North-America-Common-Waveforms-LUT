"""Test transmitter of an OcuSync video downlink: bursts of 15 symbols (reference, six data, reference, six data, reference; the layout of the ocusync2 notes) of 1,200 carriers at 30.72 MHz with random QPSK
or 16-QAM, the root of one of the three generations, gaps between bursts. No payload format is known, so the data symbols are random."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import chu, data, ofdm
from ._base import Synth

ROOTS = {1: 193, 2: 822, 3: 734}


class OcuSyncDownlinkSynth(Synth):
    """SNR in 18 MHz, of a burst while it is on."""

    waveform_id = "dji_ocusync_link"
    fs = 30.72e6
    fc_hz = 2432.5e6
    bw_hz = 18e6
    duration_s = 0.012
    max_f_off_hz = 5e3
    max_t_off_s = 1e-3
    confirm_expected = False
    confirm_min_snr_db = 99.0
    generation: int | None = None
    mode: str | None = None              # the generation, as scenes name it

    def frames(self, rng):
        g = int(self.generation or self.mode or rng.integers(1, 4))
        ref, order = chu(ROOTS[g], 1201), int(rng.choice([4, 16]))
        out = []
        n = 0
        while n < self.duration_s * self.fs:
            b = [ofdm(ref if i % 7 == 0 else data(rng, 600, 4 if i == 1 else order), 600, 2048, 160 if i % 7 == 0 else 144) for i in range(15)]
            gap = np.zeros(int(rng.choice([0, rng.integers(2000, 40000)])), dtype=complex)
            out += b + [gap]
            n += sum(len(x) for x in b) + len(gap)
        return np.concatenate(out).astype(np.complex64), {"generation": g, "kind": f"generation {g}"}

    def check(self, truth, d):
        return d.fields.get("generation") == truth["generation"] and d.variant == f"DJI_OcuSync_{truth['generation']}_downlink"


SYNTH = OcuSyncDownlinkSynth()
