"""Reference transmitter of Enhanced ShockBurst and ShockBurst, apart from the receiver: frames from text strings of bits, the check by polynomial division. Addresses and payloads are random numbers.

SYNTH: 60 ms of one channel: a device that sends every few milliseconds and the receiver that acknowledges each packet 130 us later with a frame of no payload (Enhanced ShockBurst), or a device alone
(ShockBurst: no control field, one length); the carrier is on for 5 to 50 us before each preamble, as a transmitter's settling is on air.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place

RATES = {"2M": 2e6, "1M": 1e6, "250k": 250e3}
DEVIATION_HZ = {"2M": 320e3, "1M": 160e3, "250k": 160e3}           # nRF24L01+ product specification, table 5


def check(text: str, bits: int) -> str:
    """CRC of a string of bits by long division, the start value put in front as the register's first contents."""
    g, start = {16: (0x11021, 0xFFFF), 8: (0x107, 0xFF)}[bits]
    v = int(text + "0" * bits, 2) ^ (start << len(text))
    while v.bit_length() > bits:
        v ^= g << (v.bit_length() - bits - 1)
    return format(v, f"0{bits}b")


def octets(b: bytes) -> str:
    return "".join(format(x, "08b") for x in b)


def frame_text(address: bytes, payload: bytes, pid: int = 0, no_ack: bool = False, crc: int = 16, enhanced: bool = True) -> str:
    body = octets(address) + (format(len(payload), "06b") + format(pid, "02b") + str(int(no_ack)) if enhanced else "") + octets(payload)
    return ("10101010" if body[0] == "1" else "01010101") + body + check(body, crc)


def burst(text: str, rate: str, fs: float, lead_s: float, deviation_hz: float | None = None, bt: float = 0.5) -> np.ndarray:
    r = RATES[rate]
    x = _sm.cpm(np.array([1.0 if c == "1" else -1.0 for c in text]), r, fs, 2 * (deviation_hz or DEVIATION_HZ[rate]) / r, bt, 2)
    return np.concatenate([np.full(int(lead_s * fs), x[0]), x]).astype(np.complex64)


class NordicEsbSynth(Synth):
    """SNR in 2 MHz whatever the rate."""

    waveform_id = "nordic_esb_2g4_gfsk"
    fs = 8e6
    fc_hz = 2417e6
    bw_hz = 2e6
    duration_s = 0.06
    max_f_off_hz = 60e3
    max_t_off_s = 0.5e-3
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 15.0
    rate: str | None = None
    enhanced: bool | None = None

    def frames(self, rng):
        rate = self.rate or str(rng.choice(list(RATES)))
        enhanced = (rng.random() < 0.8) if self.enhanced is None else self.enhanced
        crc = 16 if not enhanced or rng.random() < 0.8 else 8
        rnd = lambda n: bytes(int(v) for v in rng.integers(0, 256, n))  # noqa: E731
        address = rnd(int(rng.integers(3, 6)))
        buf, t, pid, sent = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), 0.3e-3, 0, Counter()
        every = float(rng.choice([2e-3, 4e-3])) if rate != "250k" else 5e-3
        lengths = [int(v) for v in rng.integers(4, 23, 2)] if enhanced else [int(rng.integers(max(1, 8 - len(address)), 23))]
        df = [float(v) for v in rng.uniform(-20e3, 20e3, 2)]                          # the two ends' own crystals
        lead = [float(v) for v in rng.uniform(5e-6, 50e-6, 2)]
        while True:
            n = int(rng.choice(lengths))
            x = burst(frame_text(address, rnd(n), pid, False, crc, enhanced), rate, self.fs, lead[0])
            end = t + len(x) / self.fs
            if end + 1.2e-3 > self.duration_s:
                break
            place(buf, x * np.exp(2j * np.pi * df[0] * np.arange(len(x)) / self.fs), self.fs, t)
            sent[n] += 1
            if enhanced:
                y = burst(frame_text(address, b"", pid, False, crc), rate, self.fs, lead[1]) * 0.8
                place(buf, y * np.exp(2j * np.pi * df[1] * np.arange(len(y)) / self.fs), self.fs, end + 130e-6)
                sent[0] += 1
            pid = (pid + 1) % 4
            t += every
        return buf, {"rate": rate, "enhanced": bool(enhanced), "crc": crc, "sent": dict(sent)}

    def check(self, truth, d):
        f = d.fields
        got = {int(k): v for k, v in f.get("payload_octets", {}).items()}
        return bool(d.ok and list(f["rates"]) == [truth["rate"]] and f["devices"] == 1 and f["check_bits"] == [truth["crc"]]
                    and set(got) <= set(truth["sent"]) and all(v <= truth["sent"][k] for k, v in got.items()))


SYNTH = NordicEsbSynth()
