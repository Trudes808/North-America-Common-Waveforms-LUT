"""Reference transmitter of Landis+Gyr Gridstream frames, apart from the receiver: characters from a text string, the CRC by polynomial division of the message with the start value XORed onto its
first two octets, continuous-phase FSK of index 1. All contents and addresses are random numbers.

SYNTH: 0.4 s of one hop channel: frames of one made-up network (its start value drawn at random, one time in three a published one), each with its own carrier, clock and power.
"""
from __future__ import annotations

import numpy as np

from ...core.types import Payload
from ._base import Synth

RATES = {"9.6k": 9600.0, "19.2k": 19200.0, "38.4k": 38400.0}


def crc_by_division(msg: bytes, start: int) -> int:
    v = int.from_bytes(bytes([msg[0] ^ start >> 8, msg[1] ^ start & 255]) + msg[2:] + b"\0\0", "big")
    g = 0x11021
    while v.bit_length() > 16:
        v ^= g << (v.bit_length() - 17)
    return v


def frame_text(kind: str, start: int, rng, preamble: int) -> str:
    rnd = lambda n: bytes(int(x) for x in rng.integers(0, 256, n))  # noqa: E731
    if kind == "encrypted":
        part = b"\x52" + rnd(int(rng.integers(20, 90)))
        body = bytes([0x2A, 0xD2, len(part)]) + part
    else:
        n = {"broadcast": 0x21, "addressed": int(rng.integers(20, 100)), "short": int(rng.integers(12, 60))}[kind]
        part = {"broadcast": b"\x30", "addressed": b"\x22", "short": b"\x21"}[kind] + rnd(n)
        part += crc_by_division(part, start).to_bytes(2, "big")
        body = bytes([0x2A, {"broadcast": 0x55, "addressed": 0xD5, "short": 0xD2}[kind]]) + (bytes([len(part)]) if kind == "short" else len(part).to_bytes(2, "big")) + part
    line = "".join("0" + format(b, "08b")[::-1] + "1" for b in body)
    return "10" * (preamble // 2) + "0000000001" + str(rng.choice(["0111111111", "1111111111", "11111111111"])) + line


class GridstreamSynth(Synth):
    """SNR in 50 kHz whatever the rate."""

    waveform_id = "landis_gyr_gridstream_900"
    fs = 400e3
    fc_hz = 915.5e6
    bw_hz = 50e3
    duration_s = 0.4
    max_f_off_hz = 2e3
    max_t_off_s = 3e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0
    rate: str | None = None

    def frames(self, rng):
        rate = self.rate or str(rng.choice(list(RATES)))
        start = int(rng.choice([0x5FD6, 0x23D1, 0x142A])) if rng.random() < 1 / 3 else int(rng.integers(1, 65536))
        buf, t, sent = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), 0.004, []
        plan = ["addressed", "broadcast"] + [str(rng.choice(["addressed", "broadcast", "short", "encrypted"])) for _ in range(20)]
        for kind in plan:
            text = frame_text(kind, start, rng, 2 * int(rng.integers(16, 28)))
            a = np.array([1.0 if c == "1" else -1.0 for c in text])
            r = RATES[rate] * (1 + float(rng.uniform(-20e-6, 20e-6)))
            n = int(len(a) * self.fs / r)
            ph = np.concatenate([[0.0], np.cumsum(a)])                    # half turns at the bit edges; straight lines between: continuous phase
            u = np.arange(n) * r / self.fs
            x = np.exp(1j * np.pi * np.interp(u, np.arange(len(ph)), ph) + 2j * np.pi * float(rng.uniform(-1e3, 1e3)) * np.arange(n) / self.fs)
            i = int(t * self.fs)
            if i + n > len(buf):
                break
            buf[i: i + n] = float(rng.uniform(0.8, 1.0)) * x
            sent.append(kind)
            t += n / self.fs + float(rng.uniform(4e-3, 10e-3))
        return buf, {"kind": rate, "rate": rate, "sent": sent}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and list(f["rates"]) == [truth["rate"]] and f["networks"] == 1 and set(f["frame_kinds"]) <= {"short" if k == "encrypted" else k for k in truth["sent"]}
                    and (d.payload == Payload.ENCRYPTED) == (f["encrypted_frames"] > 0) and f["encrypted_frames"] <= truth["sent"].count("encrypted"))


SYNTH = GridstreamSynth()
