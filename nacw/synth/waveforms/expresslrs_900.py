"""Test transmitter of one channel of an ExpressLRS link at 900 MHz: visits of two to four LoRa packets at the interval of an air rate (preamble 8 to 14 chirps, two sync symbols, 2.25 down-chirps, random data
symbols: header, coding and check are left out), in either chirp direction."""
from __future__ import annotations

import numpy as np

from ...core.uas.tx import chirp
from ._base import Synth

RATES = ((200, 6, 5e-3, 8, 21), (100, 6, 10e-3, 8, 40), (100, 7, 10e-3, 8, 21), (50, 8, 20e-3, 10, 21), (25, 9, 40e-3, 10, 14))
BW = 500e3


class ExpressLrs900Synth(Synth):
    """SNR in the chirp's bandwidth, of a packet while it is on."""

    waveform_id = "expresslrs_900"
    fs = 4 * BW
    fc_hz = 915.5e6
    bw_hz = BW
    max_f_off_hz = 5e3
    max_t_off_s = 2e-3
    duration_s = 0.17
    confirm_expected = False
    verify_min_snr_db = 99.0         # other LoRa links keep such intervals too: a best guess at most (stage 2)
    confirm_min_snr_db = 99.0
    also_valid_as = ("lora_us915",)
    rate: int | None = None
    mode: str | None = None              # the air rate, as scenes name it

    def packet(self, rng, sf: int, pre: int, data: int) -> np.ndarray:
        up, down = chirp(sf, 0, 4), chirp(sf, 0, 4, down=True)
        return np.concatenate([up] * pre + [chirp(sf, 8, 4), chirp(sf, 16, 4), down, down, down[: len(down) // 4]] + [chirp(sf, int(v), 4) for v in rng.integers(0, 1 << sf, data)])

    def frames(self, rng):
        want = self.rate or (int(self.mode) if self.mode else None)
        table = [r for r in RATES if want in (None, r[0])]
        rate, sf, step, pre, data = table[int(rng.integers(0, len(table)))]
        x = np.zeros(int(self.duration_s * self.fs), dtype=complex)
        t = 0.001
        n = 0
        while t + 4 * step < self.duration_s:
            for i in range(4):
                p = self.packet(rng, sf, pre, data) * np.exp(2j * np.pi * rng.random())
                a = int(round((t + i * step) * self.fs))
                x[a: a + len(p)] += p
                n += 1
            t += (4 + int(rng.integers(3, 9))) * step
        if rng.random() < 0.5:
            x = x.conj()
        return x.astype(np.complex64), {"rate": rate, "packets": n, "kind": f"{rate} Hz"}

    def check(self, truth, d):
        return d.fields.get("air_rate_hz") == truth["rate"] and 3 <= d.fields["packets"] <= truth["packets"]


SYNTH = ExpressLrs900Synth()
