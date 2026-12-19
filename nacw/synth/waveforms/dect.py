"""Reference transmitter of DECT: a P32 packet (S-field, A-field with R-CRC, random B-field).

dect_packet_bits() is the encoder of the synthetic scenes (moved unchanged from decode_waveforms.py). dect_a_field()
and dect_p32_bits() build any A-field header (TA, Q1, BA) for the test transmitter SYNTH (DectSynth): a base station
(RFP) whose bursts sit on one slot of the 10 ms / 24-slot frame (NT identity with its RFPI, now and then a QT), and
a handset (PP) answering 12 slots (5 ms) later, 1.152 Mbit/s GFSK BT 0.5, h 0.5 (288 kHz deviation).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bytes_to_bits_msb, int_to_bits
from ...stage3_demod.waveforms.dect import DECT_SYNC_PP, DECT_SYNC_RFP, dect_rcrc
from .. import modulators as _sm
from ._base import Synth, place


def dect_packet_bits(rfp: bool, rfpi: bytes | None, rng) -> np.ndarray:
    """P32 packet: S-field + A-field (header TA=3 identity with RFPI, or TA=0) + R-CRC + random B-field + X-CRC (random)."""
    s = int_to_bits(DECT_SYNC_RFP if rfp else DECT_SYNC_PP, 32)
    if rfpi is not None:
        header = (3 << 5) | (0 << 4) | (0 << 1)        # TA=3 (Nt), Q1=0, BA=000, Q2=0
        tail = bytes_to_bits_msb(rfpi)
    else:
        header = (0 << 5) | (0 << 1)                   # TA=0 Ct
        tail = rng.integers(0, 2, 40).astype(np.uint8)
    a48 = np.concatenate([int_to_bits(header, 8), tail])
    a = np.concatenate([a48, int_to_bits(dect_rcrc(a48), 16)])
    b = rng.integers(0, 2, 320 + 4).astype(np.uint8)
    return np.concatenate([s, a, b])


def dect_a_field(ta: int, tail40: np.ndarray, q1: int = 0, ba: int = 0, q2: int = 0) -> np.ndarray:
    """64-bit A-field: header (TA a0-a2, Q1 a3, BA a4-a6, Q2 a7) + 40-bit tail + R-CRC (EN 300 175-3 6.2.1, 7.1.2)."""
    header = ((ta & 7) << 5) | ((q1 & 1) << 4) | ((ba & 7) << 1) | (q2 & 1)
    a48 = np.concatenate([int_to_bits(header, 8), np.asarray(tail40, dtype=np.uint8)])
    return np.concatenate([a48, int_to_bits(dect_rcrc(a48), 16)])


def dect_p32_bits(rfp: bool, a_field: np.ndarray, rng) -> np.ndarray:
    """P32 packet: S-field (RFP / PP) + the given A-field + random B-field (320) + X-field (4, random here)."""
    s = int_to_bits(DECT_SYNC_RFP if rfp else DECT_SYNC_PP, 32)
    return np.concatenate([s, a_field, rng.integers(0, 2, 320 + 4).astype(np.uint8)])


class DectSynth(Synth):
    """A DECT base (RFP) on one slot of three consecutive 10 ms frames (NT identity = RFPI, every fourth frame a QT
    with random content), and a handset (PP, TA = Ct) 12 slots later in most frames, on carrier c = 25."""

    waveform_id = "dect"
    fs = 4.608e6
    fc_hz = 1924.992e6
    bw_hz = 1.2e6
    duration_s = 0.032
    max_f_off_hz = 50e3             # EN 300 175-2: carrier within +- 50 kHz
    max_t_off_s = 1e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        rfpi = bytes(int(v) for v in rng.integers(0, 256, 5))
        slot = int(rng.integers(0, 12))
        t_slot = 0.01 / 24
        f0 = int(rng.integers(0, 4))
        n_rfp = n_pp = 0
        for f in range(3):
            t = 0.0005 + f * 0.01 + slot * t_slot
            if (f0 + f) % 4 == 3:
                a = dect_a_field(4, rng.integers(0, 2, 40).astype(np.uint8))
            else:
                a = dect_a_field(3, bytes_to_bits_msb(rfpi))
            place(buf, _sm.cpm(dect_p32_bits(True, a, rng).astype(np.float64) * 2 - 1, 1.152e6, self.fs, 0.5, 0.5, 2), self.fs, t)
            n_rfp += 1
            if rng.random() < 0.7:
                a = dect_a_field(0, rng.integers(0, 2, 40).astype(np.uint8))
                place(buf, _sm.cpm(dect_p32_bits(False, a, rng).astype(np.float64) * 2 - 1, 1.152e6, self.fs, 0.5, 0.5, 2),
                      self.fs, t + 12 * t_slot)
                n_pp += 1
        return buf, {"rfpi": rfpi.hex().upper(), "slot": slot, "n_rfp": n_rfp, "n_pp": n_pp}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("rfpi") and d.fields["rfpi"][0] == truth["rfpi"])


SYNTH = DectSynth()
