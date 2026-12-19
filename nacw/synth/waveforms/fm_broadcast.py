"""Reference transmitter of RDS: 0A / 2A groups with their check words and the biphase baseband.

rds_groups() builds the group bit stream, rds_baseband() the differential + biphase coded subcarrier baseband that
synth.modulators.fm_stereo puts on 57 kHz (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ...core.bits import int_to_bits
from ...core.dsp.basic import resample
from ...core.fec.crc import poly_remainder
from ...stage3_demod.waveforms.fm_broadcast import RDS_BIT_RATE, RDS_GEN, RDS_OFFSETS


def rds_block(info16: int, offset: str) -> np.ndarray:
    info = int_to_bits(info16, 16)
    crc = poly_remainder(np.concatenate([info, np.zeros(10, dtype=np.uint8)]), RDS_GEN, 10)
    return np.concatenate([info, int_to_bits(crc ^ RDS_OFFSETS[offset], 10)])


def rds_groups(pi: int, ps: str = "ARGUS FM", pty: int = 10, n_groups: int = 60, rng=None) -> np.ndarray:
    """Alternating 0A (PS name) and 2A (RadioText) groups: the bits of n_groups groups (26 x 4 each)."""
    rng = rng or np.random.default_rng(0)
    ps = (ps + "        ")[:8]
    rt = ("ARGUS LUT CLASSIFIER " * 4)[:64]
    out = []
    seg0 = 0
    seg2 = 0
    for g in range(n_groups):
        if g % 2 == 0:
            b = (0 << 12) | (0 << 11) | (1 << 10) | (pty << 5) | (1 << 4) | (1 << 2) | seg0       # 0A, TP, PTY, TA=0, MS=1, DI, segment
            c = 0xE2C9                                                                     # AF: one AF + filler
            dchars = ps[2 * seg0: 2 * seg0 + 2]
            dd = (ord(dchars[0]) << 8) | ord(dchars[1])
            out += [rds_block(pi, "A"), rds_block(b, "B"), rds_block(c, "C"), rds_block(dd, "D")]
            seg0 = (seg0 + 1) % 4
        else:
            b = (2 << 12) | (0 << 11) | (1 << 10) | (pty << 5) | (0 << 4) | seg2                    # 2A, segment address 0..15
            chars = rt[4 * seg2: 4 * seg2 + 4]
            c = (ord(chars[0]) << 8) | ord(chars[1])
            dd = (ord(chars[2]) << 8) | ord(chars[3])
            out += [rds_block(pi, "A"), rds_block(b, "B"), rds_block(c, "C"), rds_block(dd, "D")]
            seg2 = (seg2 + 1) % 16
    return np.concatenate(out)


def rds_baseband(fs: float, dur: float, bits: np.ndarray, t_offset_bits: int = 0) -> np.ndarray:
    """Differential + biphase coded RDS data stream (real, unit peak) at fs, 1187.5 bps, band-limited to 2.4 kHz."""
    fs_r = 228e3
    n_bits = int(dur * RDS_BIT_RATE) + 4
    reps = int(math.ceil((n_bits + t_offset_bits) / max(len(bits), 1)))
    b = np.tile(bits, reps)[t_offset_bits: t_offset_bits + n_bits]
    # differential encoding: t_k = m_k xor t_{k-1}
    t = np.zeros(len(b), dtype=np.uint8)
    prev = 0
    for i, m in enumerate(b):
        prev ^= int(m)
        t[i] = prev
    sym = (t.astype(np.float32) * 2 - 1)
    half = 96
    bb = np.zeros(len(sym) * 192, dtype=np.float32)
    bb[0::192] = sym
    bb[half::192] = -sym
    # hold each impulse for a half bit, then band-limit (the spec's 100 % cosine roll-off, 2.4 kHz) with a window
    bb = np.convolve(bb, np.ones(half, dtype=np.float32), mode="full")[: len(sym) * 192]
    h = sps.firwin(401, 2.4e3, fs=fs_r)
    bb = np.convolve(bb, h, mode="same")
    out, _ = resample(bb.astype(np.float32), fs_r, fs)
    n = int(dur * fs)
    out = np.concatenate([out, np.zeros(max(n - len(out), 0), dtype=np.float32)])[:n]
    return out / max(np.max(np.abs(out)), 1e-9)
