"""Test transmitter of the DroneID burst, for sample files the tests read. The message is no aircraft's: its length and type are right, everything a real one would say (serial number, positions, clock) is random
octets, and the checks are made for it. Coding: nacw/core/fec/lte_turbo.py `encode` (the same trellis the decoder uses; that both are right is shown by the recordings of DroneDetect V2, whose checks hold)."""
from __future__ import annotations

import numpy as np

from ...core.fec.lte_turbo import encode
from ...core.uas.tx import chu, data, ofdm
from ._base import Synth

HALF, N = 300, 2048


def _crc(bits, poly: int, width: int, start: int = 0) -> int:
    r = start
    for b in bits:
        r = (r << 1 | int(b)) & (1 << width + 1) - 1
        if r >> width & 1:
            r ^= 1 << width | poly
    for _ in range(width):
        r = r << 1
        if r >> width & 1:
            r ^= 1 << width | poly
    return r


def _mirror(v: int, n: int) -> int:
    return int(format(v, f"0{n}b")[::-1], 2)


def message_check(octets: bytes) -> bytes:
    """CRC-16 0x1021, octets first bit last, started from 0x3692, by the register of the mirrored code: a start value is the same as that value added to the first 16 bits."""
    bits = [int(c) for o in octets for c in format(o, "08b")[::-1]]
    for i, c in enumerate(format(_mirror(0x3692, 16), "016b")):
        bits[i] ^= int(c)
    v = _mirror(_crc(bits, 0x1021, 16), 16)
    return bytes([v & 255, v >> 8])


def gold(n: int, seed: int) -> np.ndarray:
    """The length-31 Gold sequence of TS 36.211 7.2, bit by bit."""
    a, b, out = 1, seed, []
    for i in range(1600 + n):
        if i >= 1600:
            out.append((a ^ b) & 1)
        a |= ((a >> 3 ^ a) & 1) << 31
        b |= ((b >> 3 ^ b >> 2 ^ b >> 1 ^ b) & 1) << 31
        a >>= 1
        b >>= 1
    return np.array(out)


class DroneIdSynth(Synth):
    """SNR in 9 MHz, of a burst."""

    waveform_id = "dji_droneid_ocusync"
    fs = 30.72e6
    fc_hz = 2429.5e6
    channels_hz = (2414.5e6, 2429.5e6, 2444.5e6, 2459.5e6, 5741.5e6, 5776.5e6, 5796.5e6)
    bw_hz = 9e6
    duration_s = 0.02
    max_f_off_hz = 5e3
    max_t_off_s = 1e-3
    bursts = 2

    def burst(self, rng, content: bytes | None = None) -> np.ndarray:
        body = bytes(rng.integers(0, 256, 86, dtype=np.uint8).tolist()) if content is None else content
        head = bytes([len(body) + 2, 0x10, 2]) + body
        m = head + message_check(head)
        m += bytes(173 - len(m))
        bits = [int(c) for o in m for c in format(o, "08b")]
        c = _crc(bits, 0x864CFB, 24)
        bits += [int(v) for v in format(c, "024b")]
        e = encode(bits, 7200) ^ gold(7200, 0x12345678)
        sym = ((1 - 2.0 * e[0::2]) + 1j * (1 - 2.0 * e[1::2])).reshape(6, 600) / np.sqrt(2)
        sym = np.insert(sym * np.exp(1j * np.pi / 2 * int(rng.integers(0, 4))), HALF, 0.2, axis=1)
        order = [data(rng, HALF), sym[0], sym[1], chu(600, 601), sym[2], chu(147, 601), sym[3], sym[4], sym[5]]
        return np.concatenate([ofdm(v, HALF, N, 160 if i in (0, 8) else 144) for i, v in enumerate(order)])

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=complex)
        t = 0.0005
        for _ in range(self.bursts):
            b = self.burst(rng)
            a = int(t * self.fs)
            x[a: a + len(b)] += b
            t += float(rng.uniform(2e-3, 8e-3))
        return x.astype(np.complex64), {"bursts": self.bursts}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and 1 <= f["messages_checked"] <= truth["bursts"] and f["message_types"] == {"flight record": f["messages_checked"]} and f["message_lengths"] == [88] and f["versions"] == [2])


SYNTH = DroneIdSynth()
