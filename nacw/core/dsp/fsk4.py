"""4-level FSK symbols of the 4800 sym/s land-mobile standards: P25 phase 1 (C4FM) and DMR.

Dibit <-> symbol maps, soft symbols at every symbol phase and the scale-invariant sync correlation, shared by
stage3_demod/waveforms/p25_phase1.py and dmr.py and their encoders (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

LMR_FS = 48000.0                   # 10 samples per symbol
DIBIT_TO_SYM = {0b01: 3, 0b00: 1, 0b10: -1, 0b11: -3}
SYM_TO_DIBIT = {3: 0b01, 1: 0b00, -1: 0b10, -3: 0b11}


def dibits_to_symbols(bits: np.ndarray) -> np.ndarray:
    return np.array([DIBIT_TO_SYM[(int(bits[i]) << 1) | int(bits[i + 1])] for i in range(0, len(bits) - 1, 2)], dtype=np.float64)


def symbols_to_bits(sym: np.ndarray) -> np.ndarray:
    out = np.zeros(2 * len(sym), dtype=np.uint8)
    for i, s in enumerate(sym):
        db = SYM_TO_DIBIT[int(s)]
        out[2 * i], out[2 * i + 1] = db >> 1, db & 1
    return out


def _lmr_symbols_all_phases(f: np.ndarray, sps_: int):
    """Soft 4-level symbols for each symbol phase, normalised so the outer levels sit at +-3."""
    out = []
    n = (len(f) - sps_) // sps_
    if n < 40:
        return out
    for ph in range(sps_):
        s = f[ph: ph + n * sps_].reshape(n, sps_)[:, sps_ // 4: sps_ - sps_ // 4].mean(axis=1)
        outer = np.percentile(np.abs(s), 92)
        if outer <= 0:
            continue
        out.append((ph, s * (3.0 / outer)))
    return out


def _sync_corr(sym: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Cosine similarity (1 = exact) of a +-3 sync pattern against every window of the soft symbol stream: scale
    invariant, so a wrong level normalisation (bursts merged with noise gaps) cannot push a wrong pattern above the
    right one."""
    n = len(pattern)
    if len(sym) < n:
        return np.zeros(0)
    c = np.correlate(sym, pattern, mode="valid")
    e = np.convolve(sym * sym, np.ones(n), mode="valid")
    return c / (np.sqrt(e * float(np.sum(pattern * pattern))) + 1e-9)
