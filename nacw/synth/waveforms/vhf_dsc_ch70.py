"""Reference transmitter of digital selective calls on VHF channel 70, written from Recommendation ITU-R M.493-16 Annex 1 (clauses 1.1, 1.2, 1.3.2, 3, 4, 9, 10, Figure A1-1, Tables
A1-4.1 to A1-4.10) and not from the receiver. Phase modulation of index 2.0 by a subcarrier of 1300 Hz (Y, a one) or 2100 Hz (B, a zero) at 1200 bit/s. Every character of a call's
content is drawn at random: no identity, position or time of anybody is in it.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

DOTS = 20                                                      # 3.4.2
# kind -> (format specifier, characters between it and the end-of-sequence character), Tables A1-4.1, A1-4.5, A1-4.7 / 4.8
KINDS = {"distress": (112, 14), "all ships": (116, 14), "group": (114, 19), "individual": (120, 19)}


def ten_bits(symbol: int) -> str:
    """Table A1-1 as its rule (1.1.1) states it, in Y and B, bit 1 first."""
    info = f"{symbol:07b}"[::-1].replace("1", "Y").replace("0", "B")
    return info + f"{info.count('B'):03b}".replace("1", "Y").replace("0", "B")


def call_symbols(fmt: int, content: list[int], eos: int, ecc: int | None = None) -> list[int]:
    """The characters in the order sent (Figure A1-1b): DX and RX in turn, the RX copy five places behind its DX."""
    total = fmt ^ eos
    for c in content:
        total ^= c
    info = [fmt, fmt, *content, eos, total if ecc is None else ecc]
    dx = [125] * 6 + info + [eos, eos]
    rx = [111, 110, 109, 108, 107, 106, 105, 104] + info
    return [v for pair in zip(dx, rx) for v in pair]


def line(symbols: list[int], dots: int = DOTS) -> str:
    return ("BY" * dots)[:dots] + "".join(ten_bits(s) for s in symbols)


def modulate(bits: str, fs: float, index: float = 2.0, tones=(1300.0, 2100.0), baud: float = 1200.0, carrier_hz: float = 0.0, phase: float = 0.0) -> np.ndarray:
    n = int(len(bits) / baud * fs)
    k = np.minimum((np.arange(n) / fs * baud).astype(int), len(bits) - 1)
    f = np.where(np.frombuffer(bits.encode(), np.uint8)[k] == ord("Y"), tones[0], tones[1])
    sub = 2 * np.pi * np.cumsum(f) / fs
    return np.exp(1j * (index * np.sin(sub) + 2 * np.pi * carrier_hz * np.arange(n) / fs + phase)).astype(np.complex64)


class DscSynth(Synth):
    """0.62 s of channel 70 at 50 kHz: one call."""

    waveform_id = "vhf_dsc_ch70"
    fs = 50e3
    fc_hz = 156.525e6
    bw_hz = 16e3
    duration_s = 0.62
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        kind = sorted(KINDS)[int(rng.integers(len(KINDS)))]
        fmt, m = KINDS[kind]
        content = [int(v) for v in rng.integers(0, 100, m)]
        eos = (117, 122, 127)[int(rng.integers(3))] if kind == "individual" else 127
        b = modulate(line(call_symbols(fmt, content, eos)), self.fs, 2.0 * rng.uniform(0.9, 1.1), (1300 + rng.uniform(-10, 10), 2100 + rng.uniform(-10, 10)),
                     1200 * (1 + rng.uniform(-30e-6, 30e-6)), rng.uniform(-500, 500), rng.uniform(0, 6.28))
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        at = int(rng.uniform(0.01, 0.03) * self.fs)
        x[at: at + len(b)] = b[: len(x) - at]
        return x, {"kind": kind, "characters": m + 2, "t0": at / self.fs, "t1": (at + len(b)) / self.fs}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("kinds") == {truth["kind"]: 1} and d.fields.get("lengths") == {truth["characters"]: 1})


SYNTH = DscSynth()
