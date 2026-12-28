"""Reference transmitter of Z-Wave Long Range, apart from the receiver: chips by bit arithmetic on the code word, half-sine O-QPSK evaluated at each sample's own time (any rate, any
clock error), the CRC bit by bit from its polynomial. Arbitrary content, in memory only.

A star network in 0.09 s: singlecast frames between the hub and end devices, each acknowledged after about 1 ms; `beams` adds a train of wake-up beams (short preamble, three octets,
no check). Every device has a carrier and a chip clock of its own within 27 ppm. SNR in 1 MHz.
"""
from __future__ import annotations

import numpy as np

from ...core.types import Payload
from ._base import Synth

CODE = 0xC8DD7892
CHIP_RATE = 800e3


def crc16_serial(data) -> int:
    r = 0x1D0F
    for byte in data:
        for i in range(7, -1, -1):
            r = (r << 1 & 0xFFFF) ^ (0x1021 if (r >> 15 ^ byte >> i) & 1 else 0)
    return r


def symbols_of(octets, preamble: int = 80) -> list[int]:
    out = [0] * preamble
    for o in [0x5E] + list(octets):
        out += [o & 15, o >> 4]
    return out


def chips_of(symbols) -> np.ndarray:
    return np.array([(CODE >> (i - 4 * (s & 7)) % 32 & 1) ^ (s >> 3 & i & 1) for s in symbols for i in range(32)], dtype=np.int8)


def oqpsk(chips: np.ndarray, fs: float, clock: float = 0.0) -> np.ndarray:
    """Even chips on I, odd ones on Q a chip later, each a half sine two chips long."""
    a = 2.0 * chips - 1
    t = np.arange(int((len(a) + 1) * fs / (CHIP_RATE * (1 + clock)))) * CHIP_RATE * (1 + clock) / fs      # in chips
    out = []
    for first in (0, 1):
        u = (t - first) / 2
        k = np.floor(u).astype(np.int64)
        c = a[first::2]
        out.append(np.where((k >= 0) & (k < len(c)), c[np.clip(k, 0, len(c) - 1)], 0) * np.sin(np.pi * (u - k)))
    return (out[0] + 1j * out[1]).astype(np.complex64)


def mpdu(home: int, src: int, dst: int, kind: int, seq: int, payload, ack: bool = False) -> list[int]:
    b = list(home.to_bytes(4, "big")) + list((src << 12 | dst).to_bytes(3, "big")) + [14 + len(payload), kind | (0x80 if ack else 0), seq & 255, 0xA0, 14] + list(payload)
    return b + list(crc16_serial(b).to_bytes(2, "big"))


class ZwaveLrSynth(Synth):
    waveform_id = "zwave_lr_912"
    fs = 4e6
    fc_hz = 912.0e6
    bw_hz = 1.0e6
    duration_s = 0.09
    max_f_off_hz = 25e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    beams = False

    def frames(self, rng):
        fs = self.fs
        buf = np.zeros(int(self.duration_s * fs), dtype=np.complex64)
        home, nodes = int(rng.integers(0xC0000000, 0xFFFFFFFF)), [1] + [int(v) for v in rng.integers(256, 4001, 3)]
        radio = {n: (float(rng.uniform(-8e3, 8e3)), float(rng.uniform(-27e-6, 27e-6))) for n in nodes}
        t, sent, spans, seq, beams = 0.002, [], [], int(rng.integers(256)), 0

        def send(node, octets, preamble=80):
            nonlocal t
            off, clock = radio[node]
            x = oqpsk(chips_of(symbols_of(octets, preamble)), fs, clock)
            a = int(t * fs)
            if a + len(x) > len(buf) - int(self.max_t_off_s * fs) - 8:
                return False
            buf[a: a + len(x)] = x * np.exp(1j * (2 * np.pi * off * np.arange(len(x)) / fs + rng.uniform(0, 2 * np.pi)))
            spans.append((t, t + len(x) / fs))
            t += len(x) / fs
            return True
        if self.beams:
            while beams < 8 and send(nodes[0], [0x55, int(rng.integers(256)), int(rng.integers(256))], 16):
                beams += 1
            t += 5e-3
        while True:
            a, b = (nodes[0], nodes[1 + int(rng.integers(3))])[:: 1 if rng.random() < 0.5 else -1]
            body = [0x9F, 0x03] + [int(v) for v in rng.integers(0, 256, int(rng.integers(12, 60)))]
            if not send(a, mpdu(home, a, b, 1, seq, body, ack=True)):
                break
            sent.append(("singlecast", 14 + len(body)))
            t += float(rng.uniform(0.9e-3, 1.3e-3))
            if not send(b, mpdu(home, b, a, 3, seq, [0xB0])):
                break
            sent.append(("acknowledgement", 15))
            seq += 1
            t += float(rng.uniform(3e-3, 9e-3))
        return buf, {"sent": sent, "beams": beams, "spans": spans}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f["networks"] == 1 and set(f["lengths"]) <= {n for _, n in truth["sent"]} and set(f["header_types"]) <= {k for k, _ in truth["sent"]}
                    and (d.payload == Payload.ENCRYPTED) == ("singlecast" in f["header_types"]))


SYNTH = ZwaveLrSynth()
