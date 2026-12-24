"""Reference transmitter of Z-Wave (ITU-T G.9959), apart from the receiver: frames built byte by byte, the CRC bit-serial from its polynomial, Manchester as frequency
steps, plain FSK (9.6 and 40 kbit/s) or Gaussian FSK with BT 0.6 (100 kbit/s), each device with its own carrier, clock and deviation inside the Recommendation's limits (27 ppm, 20 %).

A home network in 0.35 s: a controller and some devices exchange singlecast frames (status, commands, security encapsulated or not) and their acknowledgements, now and then a
multicast; on 908.4 MHz also a wake-up beam (back-to-back beam frames). SYNTH draws the channel's rates per case: `mode` fixes one.
"""
from __future__ import annotations

import numpy as np

from ...core.types import Payload
from ._base import Synth

RATE = {"R1": 9600.0, "R2": 40000.0, "R3": 100000.0}
PREAMBLE_BYTES = {"R1": 10, "R2": 10, "R3": 40}


def xor8(data) -> int:
    x = 0xFF
    for b in data:
        x ^= b
    return x


def crc16_serial(data) -> int:
    r = 0x1D0F
    for byte in data:
        for i in range(7, -1, -1):
            top = r >> 15 ^ byte >> i & 1
            r = r << 1 & 0xFFFF
            if top & 1:
                r ^= 0x1021
    return r


def mpdu(mode: str, home: int, src: int, dst: int, kind: int, seq: int, payload, ack: bool = False) -> list[int]:
    fc0 = kind | (0x40 if ack else 0)
    n = 9 + len(payload) + (2 if mode == "R3" else 1)
    b = list(home.to_bytes(4, "big")) + [src, fc0, seq & 15, n, dst] + list(payload)
    return b + (list(crc16_serial(b).to_bytes(2, "big")) if mode == "R3" else [xor8(b)])


def tones(mode: str, octets, preamble: int, violations: bool = True) -> np.ndarray:
    """+1 / -1 per half bit: NRZ 1 = the lower tone; Manchester 1 falls, 0 rises."""
    out = []
    for o in [0x55] * preamble + [0xF0] + list(octets):
        for i in range(7, -1, -1):
            b = o >> i & 1
            out += ([1, -1] if b else [-1, 1]) if mode == "R1" else ([-1, -1] if b else [1, 1])
    if mode == "R1" and violations:
        out += [1, 1] * 8
    return np.array(out, dtype=np.float64)


def fsk(x: np.ndarray, mode: str, fs: float, rng, dev: float, clock: float) -> np.ndarray:
    half = 2 * RATE[mode] * (1 + clock)
    n = int(len(x) * fs / half)
    f = x[np.minimum((np.arange(n) * half / fs).astype(np.int64), len(x) - 1)]
    if mode == "R3":                                       # Gaussian, BT 0.6
        s = np.sqrt(np.log(2)) / (2 * np.pi * 0.6) * fs / RATE[mode]
        t = np.arange(-int(4 * s) - 1, int(4 * s) + 2)
        g = np.exp(-0.5 * (t / s) ** 2)
        f = np.convolve(np.pad(f, len(t), mode="edge"), g / g.sum(), mode="same")[len(t): -len(t)]
    return np.exp(1j * (2 * np.pi * dev * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)))


class ZwaveSynth(Synth):
    """0.35 s of one Z-Wave channel at 800 kHz. SNR in 200 kHz."""

    waveform_id = "zwave_908"
    fs = 800e3
    fc_hz = 916.0e6
    bw_hz = 200e3
    duration_s = 0.35
    max_f_off_hz = 5e3
    max_t_off_s = 4e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    mode: str | None = None
    _mode = "R3"                               # what `frames` sends until draw_mode() or cases() drew another

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        self.draw_mode(rng)
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = 916.0e6 if self._mode == "R3" else 908.41e6
        return c

    def draw_mode(self, rng):
        self._mode = self.mode or str(rng.choice(["R1+R2", "R2", "R3", "R3"]))

    def frames(self, rng):
        modes = self._mode.split("+")
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        home = int(rng.integers(0xC0000000, 0xFFFFFFFF))
        nodes = [1] + [int(v) for v in rng.integers(2, 233, 4)]
        offs = {n: (float(rng.uniform(-10e3, 10e3)), float(rng.uniform(-27e-6, 27e-6)), float(rng.uniform(0.85, 1.15))) for n in nodes}
        secure = bool(rng.random() < 0.5)
        t, seq, sent, beams = 0.004, int(rng.integers(1, 16)), [], 0

        def send(mode, node, octets, preamble, scale=1.0):
            nonlocal t
            off, clock, dev = offs[node]
            x = fsk(tones(mode, octets, preamble), mode, self.fs, rng, dev * (29e3 if mode == "R3" else 20e3), clock)
            x = x * np.exp(2j * np.pi * (off + (10e3 if mode == "R1" else -10e3 if mode == "R2" else 0.0)) * np.arange(len(x)) / self.fs)
            a = int(t * self.fs)
            if a + len(x) > len(buf):
                return False
            buf[a: a + len(x)] = scale * x
            t += len(x) / self.fs
            return True
        while True:
            mode = modes[len(sent) // 2 % len(modes)]
            a, b = (nodes[0], nodes[1 + int(rng.integers(4))])[:: 1 if rng.random() < 0.5 else -1]
            body = ([0x9F, 0x03] if rng.random() < 0.7 else [0x98, 0x81]) if secure else [int(rng.choice([0x25, 0x20, 0x31, 0x71])), int(rng.integers(1, 6))]
            body += [int(v) for v in rng.integers(0, 256, int(rng.integers(2, 20 if secure else 6)))]
            f = mpdu(mode, home, a, b, 1, seq, body, ack=True)
            if not send(mode, a, f, PREAMBLE_BYTES[mode]):
                break
            sent.append((mode, "singlecast"))
            t += float(rng.uniform(1.0e-3, 1.5e-3))
            if not send(mode, b, mpdu(mode, home, b, a, 3, seq, []), PREAMBLE_BYTES[mode]):
                break
            sent.append((mode, "acknowledgement"))
            seq = seq % 15 + 1
            t += float(rng.uniform(4e-3, 20e-3))
            if mode == "R2" and beams == 0 and rng.random() < 0.3:
                one = np.concatenate([tones("R2", [0x55, nodes[2], int(rng.integers(0, 256))], 20) for _ in range(8)])
                off, clock, dev = offs[1]
                x = fsk(one, "R2", self.fs, rng, dev * 20e3, clock) * np.exp(2j * np.pi * (off - 10e3) * np.arange(int(len(one) * self.fs / (2 * RATE["R2"] * (1 + clock)))) / self.fs)
                n = int(t * self.fs)
                if n + len(x) < len(buf):
                    buf[n: n + len(x)] = x
                    beams, t = 8, t + len(x) / self.fs + 0.01
        return buf, {"kind": self._mode, "sent": sent, "secure": secure, "beams": beams, "home": home}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f["networks"] == 1 and set(f["header_types"]) <= {k for _, k in truth["sent"]} and d.payload == (Payload.ENCRYPTED if truth["secure"] else Payload.CLEAR))


SYNTH = ZwaveSynth()
