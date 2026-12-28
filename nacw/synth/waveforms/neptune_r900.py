"""Reference transmitter of Neptune R900 consumption messages, apart from the receiver: the parity as the solution of the five root equations (elimination over GF(32) with a shift-and-add
product), words from a text table, on-off keying whose pulses are stretched by up to 14 us (seen on the public recordings of meters: pulses of 44 us, gaps of 17 us for one chip of
30.5 us). All contents are random numbers.

SYNTH: 0.25 s of one hop channel with a message every 10 to 40 ms (a street of meters: one meter sends every 14 s), each with its own carrier, clock and power.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

WORD = ("0011", "0101", "0110", "1100", "1010", "1001")
HEAD = "".join("10" if c == "1" else "01" for c in "00000000000000001110010101100100")
RATE = 32768.0


def times(a: int, b: int) -> int:
    v = 0
    for i in range(5):
        if b >> i & 1:
            v ^= a << i
    for i in range(8, 4, -1):
        if v >> i & 1:
            v ^= 0x25 << (i - 5)
    return v


def power(a: int, n: int) -> int:
    v = 1
    for _ in range(n % 31):
        v = times(v, a)
    return v


def parity_by_elimination(data) -> list[int]:
    """The five symbols p with sum d_i r^(30 - i) + sum p_j r^(4 - j) = 0 at r = 2^29 .. 2^33."""
    rows = []
    for e in range(29, 34):
        r = power(2, e)
        s = 0
        for i, d in enumerate(data):
            s ^= times(d, power(r, 30 - i))
        rows.append([power(r, 4 - j) for j in range(5)] + [s])
    for j in range(5):
        k = next(i for i in range(j, 5) if rows[i][j])
        rows[j], rows[k] = rows[k], rows[j]
        inv = power(rows[j][j], 30)
        rows[j] = [times(v, inv) for v in rows[j]]
        for i in range(5):
            if i != j and rows[i][j]:
                f = rows[i][j]
                rows[i] = [v ^ times(f, w) for v, w in zip(rows[i], rows[j])]
    return [r[5] for r in rows]


def message_text(data, parity=None) -> str:
    """The 232 chips of 16 data symbols (0 to 31)."""
    data = [int(v) for v in data]
    return HEAD + "".join(WORD[v // 6] + WORD[v % 6] for v in data + (parity_by_elimination(data) if parity is None else list(parity)))


def keyed(text: str, fs: float, rate: float = RATE, stretch_s: float = 0.0) -> np.ndarray:
    """The envelope of the chips: on where a chip is on or was within the last `stretch_s`; edges of about 3 us."""
    on = np.array([c == "1" for c in text])
    n = int((len(text) / rate + stretch_s) * fs)
    t = np.arange(n * 8) / (8 * fs)
    at = lambda u: np.where((u >= 0) & (u * rate < len(on)), on[np.clip((u * rate).astype(int), 0, len(on) - 1)], False)  # noqa: E731
    e = (at(t) | at(t - stretch_s)).astype(np.float64)
    k = int(3e-6 * 8 * fs)
    e = np.convolve(e, np.ones(k) / k, mode="same") if k > 1 else e
    return e.reshape(n, 8).mean(axis=1)


class R900Synth(Synth):
    waveform_id = "neptune_r900"
    fs = 400e3
    fc_hz = 911.081472e6 + 9 * 131.072e3
    bw_hz = 100e3
    duration_s = 0.25
    max_f_off_hz = 20e3
    max_t_off_s = 3e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        buf, t, sent = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), 0.004, 0
        while t < self.duration_s - 0.009:
            e = keyed(message_text(rng.integers(0, 32, 16)), self.fs, RATE * (1 + float(rng.uniform(-50e-6, 50e-6))), float(rng.uniform(0, 14e-6)))
            x = float(rng.uniform(0.8, 1.0)) * e * np.exp(2j * np.pi * (float(rng.uniform(-1e3, 1e3)) * np.arange(len(e)) / self.fs + rng.random()))
            i = int(t * self.fs)
            buf[i: i + len(x)] = x
            sent += 1
            t += len(x) / self.fs + float(rng.uniform(0.01, 0.04))
        return buf, {"messages": sent}

    def check(self, truth, d):
        return bool(d.ok and 0 < d.fields["messages_ok"] <= truth["messages"])


SYNTH = R900Synth()
