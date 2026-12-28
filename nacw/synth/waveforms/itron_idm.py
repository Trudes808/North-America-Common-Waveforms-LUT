"""Reference transmitter of Itron ERT interval data messages (IDM and NetIDM), apart from the receiver: the checks by polynomial division, the packet as a text of bits. All contents and
endpoint numbers are random. A one is on then off.

SYNTH: 0.25 s of one channel with a packet every 60 to 85 ms, each of a meter of its own with a chip rate within 1.2 % of 32,768 (1.1 % high was seen on air with SCM).
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

CHIP_RATE = 32768.0


def crc_by_division(msg: bytes) -> bytes:
    """CRC-16 0x1021 from ones, sent inverted: the remainder of the message with its first 16 bits inverted."""
    v = (int.from_bytes(msg, "big") ^ 0xFFFF << 8 * len(msg) - 16) << 16
    while v.bit_length() > 16:
        v ^= 0x11021 << (v.bit_length() - 17)
    return (v ^ 0xFFFF).to_bytes(2, "big")


def packet(number: bytes, endpoint_type: int, content: bytes) -> bytes:
    """92 bytes: preamble, sync, type, length, its check byte and version (0xC6, 4), endpoint type and number, 75 bytes of content, the number's check, the packet's."""
    if len(number) != 4 or len(content) != 75:
        raise ValueError("4 bytes of number, 75 of content")
    body = bytes([0x1C, 0x5C, 0xC6, 0x04, endpoint_type]) + number + content + crc_by_division(number)
    return bytes.fromhex("555516A3") + body + crc_by_division(body)


def bits_of(p: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(p, dtype=np.uint8))


def keyed(bits: np.ndarray, rate: float, fs: float) -> np.ndarray:
    """The envelope of Manchester keyed bits, edges of two samples."""
    chips = np.stack([bits, 1 - bits], axis=1).reshape(-1).astype(np.float32)
    k = np.minimum((np.arange(int(len(chips) * fs / rate)) * rate / fs).astype(np.int64), len(chips) - 1)
    return np.convolve(chips[k], np.full(2, 0.5, dtype=np.float32), mode="same").astype(np.complex64)


class ItronIdmSynth(Synth):
    waveform_id = "itron_idm"
    fs = 524288.0
    fc_hz = 912.6e6
    bw_hz = 100e3
    duration_s = 0.25
    max_f_off_hz = 20e3
    max_t_off_s = 5e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        buf, t, sent = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), 0.004, []
        while t < self.duration_s - 0.047:
            net = bool(rng.random() < 0.3)
            number = int(rng.integers(1, 2 ** 32)).to_bytes(4, "big")
            p = packet(number, 0x18 if net else int(rng.choice([0x07, 0x17, 0x04])), bytes(int(v) for v in rng.integers(0, 256, 75)))
            x = keyed(bits_of(p), CHIP_RATE * (1 + float(rng.uniform(-0.012, 0.012))), self.fs)
            i = int(t * self.fs)
            buf[i: i + len(x)] = x * np.complex64(float(rng.uniform(0.8, 1.0)) * np.exp(2j * np.pi * rng.random()))
            sent.append("NetIDM" if net else "IDM")
            t += len(x) / self.fs + float(rng.uniform(0.015, 0.04))
        return buf, {"kinds": sent}

    def check(self, truth, d):
        k = d.fields.get("kinds", {})
        return bool(d.ok and k and all(n <= truth["kinds"].count(w) for w, n in k.items()))


SYNTH = ItronIdmSynth()
