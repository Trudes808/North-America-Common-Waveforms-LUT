"""Reference transmitter of MDC1200 signalling bursts, a transcription of the public encoder (mdc-encode-decode, mdc_encode.c: _enc_leader, _enc_str, tone choice) with its shift
register and its bit order, not the receiver's tables. The burst rides on an FM voice transmission: before the speech, after it, or alone. Unit numbers are made up.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, speech_like

LEADER = [0x55] * 7 + [0x07, 0x09, 0x2A, 0x44, 0x6F]
KINDS = {"PTT ID, start": (0x01, 0x80), "PTT ID, end": (0x01, 0x00), "emergency": (0x00, 0x80), "radio check": (0x63, 0x85), "other": (0x46, 0x05)}


def docrc(p: list[int]) -> int:
    crc = 0
    for v in p:
        c = int(f"{v:08b}"[::-1], 2)
        for j in (0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1):
            bit = crc & 0x8000
            crc = (crc << 1) & 0xFFFF
            if c & j:
                bit ^= 0x8000
            if bit:
                crc ^= 0x1021
    return int(f"{crc:016b}"[::-1], 2) ^ 0xFFFF


def enc_str(op: int, arg: int, unit: int) -> list[int]:
    data = [op, arg, unit >> 8, unit & 0xFF]
    c = docrc(data)
    data += [c & 0xFF, c >> 8, 0]
    csr, parity = [0] * 7, []
    for v in data:
        out = 0
        for j in range(8):
            csr = [(v >> j) & 1] + csr[:6]
            out |= ((csr[0] + csr[2] + csr[5] + csr[6]) & 1) << j
        parity.append(out)
    lbits, k, m = [0] * 112, 0, 0
    for v in data + parity:
        for j in range(8):
            lbits[k] = (v >> j) & 1
            k += 16
            if k > 111:
                m += 1
                k = m
    return [int("".join(map(str, lbits[8 * i: 8 * i + 8])), 2) for i in range(14)]


def burst_audio(octets: list[int], fs: float) -> np.ndarray:
    bits, last, f = [(v >> (7 - j)) & 1 for v in octets for j in range(8)], 0, []
    for b in bits:
        f.append(1800.0 if b != last else 1200.0)
        last = b
    n = int(len(bits) / 1200.0 * fs)
    k = np.minimum((np.arange(n) / fs * 1200.0).astype(int), len(bits) - 1)
    return np.sin(2 * np.pi * np.cumsum(np.array(f)[k]) / fs)


class Mdc1200Synth(Synth):
    """0.9 s of one land-mobile channel at 50 kHz."""

    waveform_id = "mdc1200"
    overlaps = ("lmr_analog_nbfm", "noaa_weather_radio")      # the bursts ride on FM voice, which each of these verifies (on a weather channel any FM voice does: HARD_LIMITS)
    fs = 50e3
    fc_hz = 155.0e6
    bw_hz = 12.5e3
    duration_s = 0.9
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0
    voice = True

    def frames(self, rng):
        fs, n = self.fs, int(self.duration_s * self.fs)
        kind = sorted(KINDS)[int(rng.integers(len(KINDS)))]
        dev = 5000.0 if rng.random() < 0.5 else 2500.0
        b = burst_audio(LEADER + enc_str(*KINDS[kind], int(rng.integers(1, 0xDEEE))), fs * (1 + rng.uniform(-1e-4, 1e-4)))
        lead = int(rng.uniform(0.03, 0.1) * fs)
        f = np.zeros(n)
        where = ("before", "after", "alone")[int(rng.integers(3))] if self.voice else "alone"
        at = lead if where != "after" else max(n - len(b) - int(0.05 * fs), 0)
        b = b[: n - at]
        f[at: at + len(b)] = b * rng.uniform(0.6, 0.9)
        if where != "alone":
            v = np.clip(speech_like(rng, fs, self.duration_s), -1, 1)
            on = slice(at + len(b) + int(0.02 * fs), n) if where == "before" else slice(0, at - int(0.02 * fs))
            f[on] = v[on]
        x = np.exp(1j * (2 * np.pi * np.cumsum(f * dev) / fs + rng.uniform(0, 6.28))).astype(np.complex64)
        if where == "alone":
            x[: max(at - lead // 2, 0)] = 0
            x[at + len(b) + int(0.03 * fs):] = 0
        return x, {"kind": kind, "where": where, "t0": at / fs, "t1": (at + len(b)) / fs}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("operations") == {truth["kind"]: 1})


SYNTH = Mdc1200Synth()
