"""Reference transmitter of NXDN (NXDN TS 1-A v1.3), written apart from the receiver: its coders work bit by bit from the
standard's shift registers and matrices, the scrambler is a list of nine cells, the interleaver a table that is filled by rows and
read by columns, and the modulator follows the standard's own filter chain (impulses x root raised cosine x sinc, here a held
symbol through a root raised cosine).

    frame_bits(lich, parts)       384 bits: sync word, LICH, coded channels in their order, scrambled
    voice_call / data_call / control_channel(rng, n)     n frames of a transmission and what they carry
    fsk4(symbols, mode, fs)       4-level FSK, +-1050 / +-350 Hz at 2400 sym/s or +-2400 / +-800 Hz at 4800 sym/s

SYNTH (NxdnSynth): 0.6 s at 48 kHz of a conventional or trunked voice call (single SACCH and two FACCH1 with the call message,
then superframes, some with stolen halves), a data transmission (FACCH2 header, UDCH), or a control channel (CAC), either rate,
random RAN, numbers, cipher type; a conventional transmission begins with the preamble.
"""
from __future__ import annotations

import numpy as np

from ...core.dsp.filters import rrc_taps
from ...core.types import Payload
from ._base import Synth

LEVEL = {(0, 1): 3.0, (0, 0): 1.0, (1, 0): -1.0, (1, 1): -3.0}
FSW = "11001101111101011001"                              # CDF59
PREAMBLE = "010101110111010111111101"                     # 5775FD
MODE = {"4800": (2400.0, 350.0), "9600": (4800.0, 800.0)}
# matrix rows of the puncturing patterns (top: G1, bottom: G2)
P_SACCH, P_FACCH1, P_UDCH = ("111", "110"), ("11", "01"), ("1111111", "1011101")


def bits_of(v: int, n: int) -> list[int]:
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def crc_cells(bits, width: int, taps: tuple) -> list[int]:
    """The CRC shift register of figure 4.5-13 (all cells one at the start), read out from the highest cell; taps: the powers of
    the generator below its degree."""
    s = [1] * width                                         # s[i]: the coefficient of x^i
    for b in bits:
        fb = s[width - 1] ^ b
        s = [((s[i - 1] if i else 0) ^ (fb if i in taps else 0)) for i in range(width)]
    return s[::-1]


CRC6, CRC12, CRC15, CRC16 = (6, (5, 2, 1, 0)), (12, (11, 3, 2, 1, 0)), (15, (14, 11, 10, 7, 6, 2, 0)), (16, (12, 5, 0))


def convolve(bits) -> list[tuple[int, int]]:
    d = [0, 0, 0, 0]
    out = []
    for b in bits:
        out.append((b ^ d[2] ^ d[3], b ^ d[0] ^ d[1] ^ d[3]))        # 1 + D^3 + D^4, 1 + D + D^2 + D^4
        d = [b] + d[:3]
    return out


def code_channel(info, nulls: int, crc, puncture, width: int) -> list[int]:
    x = list(info) + [0] * nulls
    x = x + crc_cells(x, *crc) + [0, 0, 0, 0]
    y = []
    for i, (a, b) in enumerate(convolve(x)):
        if puncture is None or puncture[0][i % len(puncture[0])] == "1":
            y.append(a)
        if puncture is None or puncture[1][i % len(puncture[1])] == "1":
            y.append(b)
    rows = [y[i: i + width] for i in range(0, len(y), width)]
    return [r[c] for c in range(width) for r in rows]


def sacch(structure: int, ran: int, part18) -> list[int]:
    return code_channel(bits_of(structure, 2) + bits_of(ran, 6) + list(part18), 0, CRC6, P_SACCH, 12)


def facch1(octets10) -> list[int]:
    return code_channel([b for o in octets10 for b in bits_of(o, 8)], 0, CRC12, P_FACCH1, 16)


def udch(structure: int, ran: int, octets22) -> list[int]:
    return code_channel(bits_of(structure, 2) + bits_of(ran, 6) + [b for o in octets22 for b in bits_of(o, 8)], 0, CRC15, P_UDCH, 12)


def cac(structure: int, ran: int, octets18) -> list[int]:
    return code_channel(bits_of(structure, 2) + bits_of(ran, 6) + [b for o in octets18 for b in bits_of(o, 8)], 3, CRC16, P_UDCH, 12)


def lich(rf: int, func: int, option: int, outbound: int) -> list[int]:
    v = bits_of(rf, 2) + bits_of(func, 2) + bits_of(option, 2) + [outbound]
    v = v + [sum(v[:4]) % 2]
    return [x for b in v for x in (b, 1)]


def frame_bits(lich16, body: list[int], unscrambled_tail: int = 0) -> list[int]:
    """Sync word, then LICH and body (364 bits) with the first bit of every dibit XORed by the scrambler; the last `unscrambled_tail`
    bits are sent as they are."""
    b = list(lich16) + list(body)
    assert len(b) == 364
    cells = [0, 1, 1, 1, 0, 0, 1, 0, 0]                    # S8 .. S0
    for i in range(0, 364, 2):
        if i < 364 - unscrambled_tail:
            b[i] ^= cells[8]
        cells = [cells[4] ^ cells[8]] + cells[:8]
    return [int(c) for c in FSW] + b


def vcall(call: int, src: int, dst: int, cipher: int, key: int) -> list[int]:
    return [0x01, 0x00, call << 5, src >> 8, src & 255, dst >> 8, dst & 255, cipher << 6 | key]


def fsk4(symbols, mode: str, fs: float) -> np.ndarray:
    """Phase-continuous 4-level FSK through the standard's modulation filter (rate and deviation of `mode`), with its settling time cut."""
    rate, unit = MODE[mode]
    sps = int(round(fs / rate))
    assert abs(sps * rate - fs) < 1e-6
    held = np.repeat(np.asarray(symbols, dtype=np.float64), sps)          # P(f): the sinc of 3.4
    h = rrc_taps(0.2, sps, 10, dtype=np.float64)
    f = np.convolve(held, h / h.sum(), mode="same") * unit
    return np.exp(2j * np.pi * np.cumsum(f) / fs).astype(np.complex64)


def to_symbols(bits) -> list[float]:
    return [LEVEL[(bits[i], bits[i + 1])] for i in range(0, len(bits), 2)]


def voice_call(rng, n: int, ran: int, rf: int, outbound: int, truth: dict) -> list[list[int]]:
    cipher = int(rng.choice([0, 0, 1, 2, 3]))
    m = vcall(int(rng.choice([1, 4])), int(rng.integers(1, 65520)), int(rng.integers(1, 65520)), cipher, int(rng.integers(1, 64)) if cipher else 0)
    truth.update(cipher=cipher, type="VCALL", l3=m)
    m72 = [b for o in m + [0] for b in bits_of(o, 8)][:72]
    single = frame_bits(lich(rf, 0, 0, outbound), sacch(0, ran, bits_of(0x10, 8) + [0] * 10) + facch1(m + [0, 0]) * 2)
    out = [single] if rng.random() < 0.7 else []
    k0 = int(rng.integers(0, 4)) if not out else 0
    for i in range(n - len(out)):
        k = (k0 + i) % 4
        s = sacch(3 - k, ran, m72[18 * k: 18 * k + 18])
        v = [int(x) for x in rng.integers(0, 2, 288)]
        steal = int(rng.choice([3, 3, 3, 3, 2, 1]))
        if steal == 2:
            v = v[:144] + facch1(m + [0, 0])
        elif steal == 1:
            v = facch1(m + [0, 0]) + v[144:]
        out.append(frame_bits(lich(rf, 2, steal, outbound), s + v))
    return out


def data_call(rng, n: int, ran: int, rf: int, outbound: int, truth: dict) -> list[list[int]]:
    truth.update(cipher=None, type="DCALL header")
    head = [0x09] + [int(v) for v in rng.integers(0, 256, 21)]
    out = [frame_bits(lich(rf, 1, 0, outbound), udch(0, ran, head))]
    while len(out) < n:
        out.append(frame_bits(lich(rf, 1, 3, outbound), udch(int(rng.integers(0, 4)), ran, [int(v) for v in rng.integers(0, 256, 22)])))
    return out


def control_channel(rng, n: int, ran: int, truth: dict) -> list[list[int]]:
    site = [int(v) for v in rng.integers(0, 256, 3)]
    truth.update(cipher=None, type="SITE_INFO", location_id=bytes(site).hex().upper())
    out = []
    for i in range(n):
        if i % 3 == 0:
            m = [0x18] + site + [int(v) for v in rng.integers(0, 256, 14)]
        else:
            m = [int(rng.choice([0x19, 0x04, 0x10]))] + [int(v) for v in rng.integers(0, 256, 17)]
        tail = [int(v) for v in rng.integers(0, 2, 24)] + [int(c) for c in PREAMBLE]
        out.append(frame_bits(lich(0, 0, 0 if i % 3 == 0 else int(rng.integers(0, 3)), 1), cac(0, ran, m) + tail, unscrambled_tail=24))
    return out


class NxdnSynth(Synth):
    """One NXDN transmission (module docstring). SNR in the 12.5 kHz channel at either rate."""

    waveform_id = "nxdn"
    fs = 48e3
    fc_hz = 453.1375e6
    bw_hz = 12.5e3
    duration_s = 0.6
    max_f_off_hz = 5e3
    max_t_off_s = 0.03
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    mode: str | None = None                    # one of MODE, or None: drawn per case

    def frames(self, rng):
        mode = self.mode or str(rng.choice(["4800", "9600"]))
        rate, _ = MODE[mode]
        kind = str(rng.choice(["voice", "data", "control"], p=[0.6, 0.15, 0.25]))
        ran, n = int(rng.integers(1, 64)), int(self.duration_s * rate / 192)
        truth = {"mode": mode, "kind": kind, "ran": ran}
        if kind == "control":
            fr = control_channel(rng, n, ran, truth)
        else:
            rf, outbound = int(rng.choice([1, 2])), int(rng.integers(0, 2))
            fr = (voice_call if kind == "voice" else data_call)(rng, n, ran, rf, outbound, truth)
        sym = []
        if kind != "control":
            sym += [3.0, 3.0, -3.0, -3.0] * int(rng.integers(2, 6)) + to_symbols([int(c) for c in PREAMBLE])
        for f in fr:
            sym += to_symbols(f)
        x = fsk4(sym + [3.0, 3.0, 3.0], mode, self.fs)
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        buf[: min(len(x), len(buf))] = x[: len(buf)]
        truth["n_frames"] = n
        return buf, truth

    def check(self, truth, d):
        f = d.fields
        if not d.ok or f["ran"] != truth["ran"] or f["mode"] != truth["mode"] + " bit/s" or truth["type"] not in f["messages"]:
            return False
        if truth["kind"] == "control":
            return f["location_id"] == truth["location_id"] and d.payload == Payload.UNKNOWN
        if truth["cipher"] is None:
            return d.payload == Payload.UNKNOWN
        return d.payload == (Payload.ENCRYPTED if truth["cipher"] else Payload.CLEAR) and all(c["cipher"] == truth["cipher"] for c in f["voice_calls"])


SYNTH = NxdnSynth()
