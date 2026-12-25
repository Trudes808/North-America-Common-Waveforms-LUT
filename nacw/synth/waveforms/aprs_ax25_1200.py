"""Reference transmitter of APRS packets (AX.25 UI frames, Bell 202 AFSK at 1200 baud on narrowband FM), written from the catalogue record aprs_ax25_1200 and the AX.25 2.2
frame format, not from the receiver: the check sequence by table, bit stuffing and NRZI bit by bit, the audio as a phase-continuous tone. Call signs, positions and texts are made up
(call signs with a Q in second place, which no licence has).
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"


def _table() -> list[int]:
    out = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        out.append(c)
    return out


CRC_TABLE = _table()


def check_sequence(data: bytes) -> bytes:
    r = 0xFFFF
    for v in data:
        r = (r >> 8) ^ CRC_TABLE[(r ^ v) & 0xFF]
    r ^= 0xFFFF
    return bytes([r & 0xFF, r >> 8])


def address(call: str, ssid: int, last: bool, used: bool = False) -> bytes:
    return bytes([ord(c) << 1 for c in call.ljust(6)]) + bytes([0x60 | (0x80 if used else 0) | (ssid << 1) | int(last)])


def ui_frame(rng, kind: str, hops: int) -> bytes:
    pick = lambda s, n: "".join(s[int(rng.integers(len(s)))] for _ in range(n))  # noqa: E731
    call = "KQ" + pick(DIGITS, 1) + pick(LETTERS, 3)
    text = pick(LETTERS + DIGITS + " ", int(rng.integers(5, 40)))
    body = {"position": f"!{int(rng.integers(10, 89)):02d}{int(rng.integers(60)):02d}.{int(rng.integers(100)):02d}N/{int(rng.integers(180)):03d}{int(rng.integers(60)):02d}.{int(rng.integers(100)):02d}W>" + text,
            "status": ">" + text, "message": ":" + ("WQ1" + pick(LETTERS, 3)).ljust(9) + ":" + text, "telemetry": f"T#{int(rng.integers(999)):03d},001,002,003,004,005,00000000",
            "weather": f"_{pick(DIGITS, 8)}c{pick(DIGITS, 3)}s{pick(DIGITS, 3)}g{pick(DIGITS, 3)}t0{pick(DIGITS, 2)}"}[kind]
    a = address("AP" + pick(LETTERS + DIGITS, 4), 0, False) + address(call, int(rng.integers(16)), hops == 0)
    for h in range(hops):
        a += address("WIDE" + str(1 + h), 1, h == hops - 1, used=bool(rng.random() < 0.5))
    return a + b"\x03\xf0" + body.encode()


def line_bits(frame: bytes, flags_before: int, flags_after: int) -> list[int]:
    """Flags, stuffed frame and check, flags; NRZI coded (0: change)."""
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    out, ones = flag * flags_before, 0
    for v in frame + check_sequence(frame):
        for j in range(8):
            x = (v >> j) & 1
            out.append(x)
            ones = ones + 1 if x else 0
            if ones == 5:
                out.append(0)
                ones = 0
    out += flag * flags_after
    level, line = 1, []
    for x in out:
        level = level if x else 1 - level
        line.append(level)
    return line


def afsk_audio(line: list[int], fs: float, baud: float = 1200.0, tones=(2200.0, 1200.0), twist_db: float = 0.0) -> np.ndarray:
    """Phase-continuous tones (tones[1] for a 1); the higher tone twist_db stronger than the lower."""
    n = int(len(line) / baud * fs)
    k = np.minimum((np.arange(n) / fs * baud).astype(int), len(line) - 1)
    f = np.where(np.array(line)[k] == 1, tones[1], tones[0])
    g = np.where(f == max(tones), 10 ** (twist_db / 40), 10 ** (-twist_db / 40))
    return g * np.sin(2 * np.pi * np.cumsum(f) / fs)


class AprsSynth(Synth):
    """1.2 s of 144.39 MHz at 50 kHz: one or two packets of different stations, each on its own carrier."""

    waveform_id = "aprs_ax25_1200"
    fs = 50e3
    fc_hz = 144.39e6
    bw_hz = 12.5e3
    duration_s = 1.2
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, kinds = float(rng.uniform(0.02, 0.06)), []
        for _ in range(2):
            kind = ("position", "status", "message", "telemetry", "weather")[int(rng.integers(5))]
            line = line_bits(ui_frame(rng, kind, int(rng.integers(3))), int(rng.integers(8, 30)), int(rng.integers(1, 4)))
            a = afsk_audio(line, self.fs * (1 + rng.uniform(-1e-4, 1e-4)), twist_db=float(rng.uniform(-4, 6)))
            i = int(t * self.fs)
            if i + len(a) + 1000 > len(x):
                if kinds:
                    break
                line = line_bits(ui_frame(rng, "telemetry", 0), 8, 1)
                kind, a = "telemetry", afsk_audio(line, self.fs)
            f = float(rng.uniform(2500, 3500)) * a / np.abs(a).max() + rng.uniform(-500, 500)
            x[i: i + len(a)] = np.exp(1j * (2 * np.pi * np.cumsum(f) / self.fs + rng.uniform(0, 6.28))) * rng.uniform(0.7, 1.0)
            kinds.append(kind)
            t += len(a) / self.fs + float(rng.uniform(0.06, 0.2))
        return x, {"kinds": sorted(kinds)}

    def check(self, truth, d):
        got = [k for k, n in d.fields.get("contents", {}).items() for _ in range(n)]
        return bool(d.ok and got and all(got.count(k) <= truth["kinds"].count(k) for k in got))


SYNTH = AprsSynth()
