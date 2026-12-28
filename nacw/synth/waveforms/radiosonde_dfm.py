"""Reference transmitter of DFM frames, apart from the receiver: random nibbles in Hamming (8, 4) by a generator table, interleaved, Manchester, GFSK at 2500 chips/s, frame behind frame. In memory
only; no frame holds a sonde's identity, a place or a measurement. Frames follow one another without a gap, as on a received recording of a DFM-09
(docs/dev/reports, 2026-12-27); the deviation (2.4 kHz) is an assumption: no source gives it.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, gmsk

GENERATOR = ("10000111", "01001011", "00101101", "00011110")
DEVIATION_HZ = 2400.0


def codeword(n: int) -> list[int]:
    w = 0
    for j, row in enumerate(GENERATOR):
        w ^= int(row, 2) if n >> (3 - j) & 1 else 0
    return [w >> (7 - j) & 1 for j in range(8)]


def frame(nibbles: list[int]) -> list[int]:
    """280 bits of 33 nibbles."""
    out, i = [int(c) for c in format(0x45CF, "016b")], 0
    for n in (7, 13, 13):
        ws = [codeword(v) for v in nibbles[i: i + n]]
        out += [ws[c][b] for b in range(8) for c in range(n)]
        i += n
    return out


def chips(bits: list[int]) -> list[int]:
    return [c for b in bits for c in ((0, 1) if b else (1, 0))]


class DfmSynth(Synth):
    """1.2 s of one sonde at 48 kHz, frames one after another; one in three mirrored. SNR in 10 kHz."""

    waveform_id = "radiosonde_dfm"
    fs = 48e3
    fc_hz = 402.7e6
    bw_hz = 10e3
    duration_s = 1.2
    max_f_off_hz = 1000.0
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        n = 5
        bits = [b for _ in range(n) for b in frame([int(v) for v in rng.integers(0, 16, 33)])]
        baud = 2500.0 * (1 + rng.uniform(-3e-5, 3e-5))
        x = gmsk(chips(bits), self.fs, baud, 0.5, h=2 * DEVIATION_HZ / 2500.0)
        return (np.conj(x) if rng.random() < 1 / 3 else x), {"frames": n}

    def check(self, truth, d):
        return bool(d.ok and 1 <= d.fields["frames_ok"] <= truth["frames"] and d.fields["frames_whole"] <= truth["frames"])


SYNTH = DfmSynth()
