"""Reference transmitter of Mode S / ADS-B 1090ES: DF17 / DF11 frames and their PPM waveform.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...stage3_demod.waveforms.mode_s_adsb_1090 import MODES_CHARSET, modes_remainder


def modes_encode_df17(icao: int, me_bits: np.ndarray, ca: int = 5) -> np.ndarray:
    head = np.concatenate([int_to_bits(17, 5), int_to_bits(ca, 3), int_to_bits(icao, 24), me_bits])
    par = modes_remainder(np.concatenate([head, np.zeros(24, dtype=np.uint8)]))
    return np.concatenate([head, int_to_bits(par, 24)])


def modes_encode_df11(icao: int, ca: int = 5, ii: int = 0) -> np.ndarray:
    head = np.concatenate([int_to_bits(11, 5), int_to_bits(ca, 3), int_to_bits(icao, 24)])
    par = modes_remainder(np.concatenate([head, np.zeros(24, dtype=np.uint8)])) ^ ii
    return np.concatenate([head, int_to_bits(par, 24)])


def modes_me_identification(callsign: str, category: int = 3) -> np.ndarray:
    cs = (callsign.upper() + "        ")[:8]
    out = [int_to_bits(4, 5), int_to_bits(category, 3)]
    for ch in cs:
        out.append(int_to_bits(MODES_CHARSET.index(ch) if ch in MODES_CHARSET else 32, 6))
    return np.concatenate(out)


def modes_me_airborne_position(rng) -> np.ndarray:
    tc = int(rng.integers(9, 19))
    return np.concatenate([int_to_bits(tc, 5), rng.integers(0, 2, 51).astype(np.uint8)])


def modes_random_message(rng, icao: int | None = None, long: bool = True) -> np.ndarray:
    icao = int(rng.integers(0xA00000, 0xAFFFFF)) if icao is None else icao      # US registry block
    if not long:
        return modes_encode_df11(icao)
    if rng.random() < 0.35:
        cs = "N" + "".join(str(int(rng.integers(0, 10))) for _ in range(int(rng.integers(3, 6))))
        return modes_encode_df17(icao, modes_me_identification(cs))
    return modes_encode_df17(icao, modes_me_airborne_position(rng))


def modes_ppm_waveform(fs: float, bits: np.ndarray) -> np.ndarray:
    """Preamble (pulses at 0, 1, 3.5, 4.5 us) + PPM data: a 1 is a 0.5 us pulse in the first half of its 1 us chip."""
    n = int(round((8.0 + len(bits) + 1) * 1e-6 * fs))
    x = np.zeros(n, dtype=np.float32)
    w = max(1, int(round(0.5e-6 * fs)))
    for t in (0.0, 1.0, 3.5, 4.5):
        i = int(round(t * 1e-6 * fs))
        x[i: i + w] = 1.0
    for k, b in enumerate(bits):
        i = int(round((8.0 + k + (0.0 if b else 0.5)) * 1e-6 * fs))
        x[i: i + w] = 1.0
    return x.astype(np.complex64)
