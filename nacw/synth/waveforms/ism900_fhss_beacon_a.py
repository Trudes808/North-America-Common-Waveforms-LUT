"""Test transmitter of the unidentified ISM 900 FHSS beacon A, from the frame measured on air.

Per 31.25 ms slot one packet on one channel of the case: ~0.95 ms of unmodulated carrier, the 32-bit preamble, the
31-bit sync, then the 16-bit slot count (0xFFFF minus the slot number) and its CRC-16 from the system's preset, then
12 zeros, all after the bit stuffing (a complement bit after 8 identical bits, the count running on from the sync),
2-FSK without shaping at 9595.87 Bd (+- 20 ppm) and +-19.5-20.5 kHz. The preset is drawn per case (the demodulator must
recover it), the channels are the 14 grid channels of one tile of the verifier (k = 43..56, 915.71-920.42 MHz), visited in
a random order. Written apart from
the receiver: the CRC here is bit-serial (reflected 0xA001), the stuffing its own loop.
"""
from __future__ import annotations

import numpy as np

from ...core import fhss_beacon as fb
from ._base import Synth

K_SET = tuple(range(43, 57))                               # one verifier tile: 14 channels, 915.71-920.42 MHz


def crc16_bitwise(data: bytes, preset: int) -> int:
    c = preset & 0xFFFF
    for byte in data:
        c ^= byte
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return c


def stuffed(bits: str, prev: str) -> str:
    run_bit, run = prev[-1], 1
    for c in reversed(prev[:-1]):
        if c != run_bit:
            break
        run += 1
    out = []
    for c in bits:
        out.append(c)
        if c == run_bit:
            run += 1
        else:
            run_bit, run = c, 1
        if run == 8:
            x = "1" if c == "0" else "0"
            out.append(x)
            run_bit, run = x, 1
    return "".join(out)


def packet_bits(field: int, preset: int) -> str:
    chk = crc16_bitwise(bytes([field >> 8, field & 0xFF]), preset)
    return fb.PREAMBLE + fb.SYNC + stuffed(f"{field:016b}{chk:016b}" + "0" * 12, fb.SYNC)


def fsk(bits: str, fs: float, rate: float, dev: float, lead_s: float, phase: float) -> np.ndarray:
    sp = fs / rate
    n = int(np.ceil(len(bits) * sp))
    sym = np.array([1.0 if c == "1" else -1.0 for c in bits])
    f = dev * sym[np.minimum((np.arange(n) / sp).astype(np.int64), len(sym) - 1)]
    f = np.concatenate([np.zeros(int(lead_s * fs)), f])
    return np.exp(1j * (phase + 2 * np.pi * np.cumsum(f) / fs)).astype(np.complex64)


class FhssBeaconSynth(Synth):
    waveform_id = "ism900_fhss_beacon_a"
    fs = 5.6e6                        # holds the tile's 5.4 MHz cut
    fc_hz = fb.GRID_F0 + 0.5 * (K_SET[0] + K_SET[-1]) * fb.GRID_STEP
    bw_hz = 120e3                     # SNR in one channel (and the emission box)
    duration_s = 0.33                 # ~10 slots
    max_f_off_hz = 3e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        n_slots = int(self.duration_s / fb.SLOT_S) - 1
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        preset = int(rng.integers(0, 65536))
        first = int(rng.integers(0xF880 + n_slots, 0x10000))
        order = list(rng.permutation(K_SET))
        rate = fb.RATE * (1 + float(rng.uniform(-2e-5, 2e-5)))
        dev = float(rng.uniform(19.5e3, 20.5e3))
        sent = []
        for s in range(n_slots):
            k = int(order[s % len(order)])
            field = first - s
            x = fsk(packet_bits(field, preset), self.fs, rate, dev, fb.LEAD_S * float(rng.uniform(0.8, 1.2)), float(rng.uniform(0, 2 * np.pi)))
            x = x * np.exp(2j * np.pi * (fb.GRID_F0 + k * fb.GRID_STEP - self.fc_hz) / self.fs * np.arange(len(x))).astype(np.complex64)
            n0 = int((0.002 + s * fb.SLOT_S + float(rng.uniform(0, 0.5e-3))) * self.fs)
            m = min(len(x), len(buf) - n0)
            if m > 0:
                buf[n0: n0 + m] += x[:m]
            sent.append((k, field))
        return buf, {"preset": preset, "sent": sent, "n_packets": len(sent), "first_field": first}

    def check(self, truth, d):
        got = d.fields.get("system_preset")
        return bool(d.ok and got is not None and int(got, 16) == truth["preset"])


SYNTH = FhssBeaconSynth()
