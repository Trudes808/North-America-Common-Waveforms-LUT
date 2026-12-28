"""Test transmitter of a Motorola Type II control channel: signalling words with arbitrary content and valid coding, one after the other, 3600 bit/s, +-3 kHz; the pair that announces the system's
number and the status word every second or so. In memory only."""
from __future__ import annotations

import numpy as np

from ...core.fec import smartnet as fec
from .. import modulators as _sm
from ._base import Synth


def _word(field16: int, bit: int, low10: int) -> int:
    return (field16 & 0xFFFF) << 11 | (bit & 1) << 10 | low10 & 0x3FF


def words(rng, n: int, system: int) -> np.ndarray:
    w = [_word(int(rng.integers(0, 1 << 16)), int(rng.integers(0, 2)), int(rng.integers(0, 0x2F0))) for _ in range(n)]
    for i in range(1, n - 3, 16):
        w[i], w[i + 1], w[i + 2] = _word(system, 0, 0x308), _word(0b001010 << 10 | int(rng.integers(0, 0x2F0)), 0, 0x30B), _word(int(rng.integers(0, 1 << 16)), 0, 0x3C0)
    return np.array([[v >> (26 - j) & 1 for j in range(27)] for v in w], dtype=np.uint8)


class MotorolaType2Synth(Synth):
    waveform_id = "motorola_type2_control"
    fs = 57600.0
    fc_hz = 855.2375e6
    bw_hz = 12.5e3
    max_f_off_hz = 1.0e3
    max_t_off_s = 0.02
    duration_s = 1.0
    verify_min_snr_db = 8.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        system = int(rng.integers(1, 1 << 16))
        d = words(rng, 44, system)
        at = int(rng.integers(0, fec.FRAME))                      # a capture begins anywhere in a word
        bits = fec.encode(d).reshape(-1)[at:]
        return _sm.cpm(2.0 * bits - 1.0, 3600.0, self.fs, 2 * 3.0e3 / 3600.0, None, 2), {"system_id": f"{system:04X}", "words": len(d)}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("system_id") == truth["system_id"])


SYNTH = MotorolaType2Synth()
