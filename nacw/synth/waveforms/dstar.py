"""Reference transmitter of D-STAR voice transmissions (DV mode), a transcription of MMDVM's DStarTX.cpp for the header (its convolution, interleaving by the printed rule, scrambling octet
by octet) and of the frame layout of the catalogue record: bit sync, frame sync, header, 20 ms frames of 72 voice and 24 data bits, the resynchronisation pattern in every 21st,
slow data with a copy of the header or filler. GMSK at 4800 bit/s, BT 0.35 or 0.5. Call signs are made up (with a Q in second place); voice bits are random.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth
from .ais import gmsk
from .aprs_ax25_1200 import check_sequence

SYNC15 = [int(c) for c in "111011001010000"]
DATA_SYNC = [int(c) for c in "101010101011010001101000"]
END = [1, 0] * 16 + [int(c) for c in "000100110101111"] + [0]


def lsb(octets) -> list[int]:
    return [(v >> j) & 1 for v in octets for j in range(8)]


def scrambled(bits: list[int]) -> list[int]:
    reg, out = 0x7F, []
    for b in bits:
        x = ((reg >> 6) ^ (reg >> 3)) & 1
        out.append(b ^ x)
        reg = ((reg << 1) | x) & 0x7F
    return out


def header_octets(rng, via_repeater: bool, emergency: bool) -> bytes:
    pick = lambda s, n: "".join(s[int(rng.integers(len(s)))] for _ in range(n))  # noqa: E731
    call = "KQ" + pick("0123456789", 1) + pick("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3)
    f1 = (0x40 if via_repeater else 0) | (0x08 if emergency else 0)
    rpt = ("WQ0" + pick("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3)).ljust(7) if via_repeater else "DIRECT "
    b = bytes([f1, 0, 0]) + (rpt + "G").encode() + (rpt + "B").encode() + b"CQCQCQ  " + call.ljust(8).encode() + b"5100"
    return b + check_sequence(b)


def header_bits(octets: bytes) -> list[int]:
    d1 = d2 = 0
    coded = []
    for d in lsb(octets) + [0, 0]:
        coded += [(d + d1 + d2) & 1, (d + d2) & 1]
        d2, d1 = d1, d
    rows = [[] for _ in range(24)]
    for i, b in enumerate(coded):
        rows[i % 24].append(b)
    return scrambled([b for r in rows for b in r])


class DstarSynth(Synth):
    """0.8 to 1.1 s of a 2 m repeater channel at 48 kHz: a transmission from its header on, or joined in its middle."""

    waveform_id = "dstar"
    fs = 48e3
    fc_hz = 145.11e6
    bw_hz = 6.25e3
    duration_s = 1.1
    max_f_off_hz = 300.0
    max_t_off_s = 0.03
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        late = rng.random() < 0.4
        head = header_octets(rng, bool(rng.random() < 0.7), bool(rng.random() < 0.1))
        copies = [bytes([0x50 | min(5, 41 - i)]) + (head + bytes(5))[i: i + 5] for i in range(0, 41, 5)] + [bytes([0x66] * 6)]
        slow = b"".join(copies)
        bits, n = [], int(rng.integers(38, 48))
        first = int(rng.integers(1, 21)) if late else 0
        if not late:
            bits = [1, 0] * 32 + SYNC15 + header_bits(head)
        for k in range(first, first + n):
            bits += [int(b) for b in rng.integers(0, 2, 72)]
            j = k % 21
            bits += DATA_SYNC if j == 0 else [a ^ b for a, b in zip(lsb(slow[3 * (j - 1): 3 * j]), lsb([0x70, 0x4F, 0x93]))]
        if not late:
            bits = bits[: int(1.05 * 4800)]
        x = gmsk(bits + END, self.fs, 4800.0 * (1 + rng.uniform(-3e-5, 3e-5)), float(rng.choice([0.35, 0.5])))
        return np.concatenate([x, np.zeros(int(0.02 * self.fs), dtype=np.complex64)]), {"late": bool(late), "repeater": bool(head[0] & 0x40), "emergency": bool(head[0] & 0x08)}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f.get("via_repeater") == truth["repeater"] and f.get("emergency") == truth["emergency"] and (truth["late"] or f.get("headers", 0) >= 1))


SYNTH = DstarSynth()
