"""Test transmitter of the Iridium downlink, in memory only: bursts with a valid lead-in, unique word and block codes, and random symbols everywhere else (satellite, beam and all that follows
a checked word are random numbers). Written from the sources named in the verifier: 25,000 symbols/s, root raised cosine 0.4, 64 or 16 symbols of lead-in, 0x789 in BPSK, phase changes 00 10 11 01.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

RATE, ROLL = 25000.0, 0.4
CHANNEL, FIRST = 41666.6667, 1616.0208333e6
RING = 1626.2708333e6
QUARTERS = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
KINDS = ("ring alert", "broadcast", "traffic", "paging", "time and location")


def divide(bits: list, poly: str) -> list:
    """Remainder of bits x^(degree) by the generator, long division on lists."""
    g = [int(c) for c in poly]
    r = list(bits) + [0] * (len(g) - 1)
    for i in range(len(bits)):
        if r[i]:
            for k, c in enumerate(g):
                r[i + k] ^= c
    return r[len(bits):]


def code_word(info: list) -> list:
    w = info + divide(info, "10010110111")
    return w + [sum(w) % 2]


def spread(words: list) -> list:
    """Words of 32 bits over the symbols of a block: the block's last symbol opens the first word, the one before it the second, and so on. Pairs of bits, in the order sent."""
    out = []
    for i in range(16):
        for w in words:
            out.append((w[2 * i], w[2 * i + 1]))
    return out[::-1]


def link_word(rng) -> list:
    """The 46 bits of a link control word as 23 pairs: three code words, one check bit of the second left out, laid out from the end in pairs."""
    a = rng.integers(0, 2, 3).tolist()
    b = [1] + rng.integers(0, 2, 5).tolist()
    c = rng.integers(0, 2, 21).tolist()
    row = a + divide(a, "11101") + b + divide(b, "111010001")[:-1] + c + divide(c, "101001")
    sent, k = [0] * 47, 0
    for top in [40 - 4 * i for i in range(10)]:
        sent[top], sent[top - 1] = row[k], row[k + 1]
        k += 2
    sent[41] = row[k]
    k += 1
    for top in [38 - 4 * i for i in range(10)]:
        sent[top], sent[top - 1] = row[k], row[k + 1]
        k += 2
    for at in (46, 45, 44, 43, 42):
        sent[at] = row[k]
        k += 1
    return [(sent[i + 1], sent[i]) for i in range(1, 46, 2)]


def bits_of(v: int, n: int) -> list:
    return [int(c) for c in f"{v:0{n}b}"]


def burst(rng, kind: str, symbols: int | None = None, bits: list | None = None) -> tuple:
    """(symbols of one burst, what it says). `bits`: pairs to send behind the word instead of the kind's own."""
    noise = lambda n: [tuple(p) for p in rng.integers(0, 2, (n, 2)).tolist()]                         # noqa: E731
    lead, total, says = 64 if kind in ("ring alert", "paging", "time and location") else 16, symbols, {}
    if kind == "ring alert":
        sat, beam = int(rng.integers(1, 120)), int(rng.integers(0, 49))
        info = bits_of(sat, 7) + bits_of(beam, 6) + rng.integers(0, 2, 50).tolist()
        pairs = spread([code_word(info[i: i + 21]) for i in (0, 21, 42)])
        says, total = {"satellite": sat, "beam": beam}, total or int(rng.integers(5, 28)) * 16
    elif kind == "broadcast":
        sat, beam = int(rng.integers(1, 120)), int(rng.integers(0, 49))
        info = bits_of(sat, 7) + bits_of(beam, 6) + rng.integers(0, 2, 29).tolist()
        pairs = [(0, 0)] * 3 + spread([code_word(info[:21]), code_word(info[21:])])
        says, total = {"satellite": sat, "beam": beam}, total or 119
    elif kind == "traffic":
        pairs, total = link_word(rng), total or 179
    elif kind == "paging":
        pairs, total = [(int(a), int(b)) for a, b in "00 11 00 11 11 11 00 11 00 11 00 11 11 11 00 11".split()], total or int(rng.integers(5, 27)) * 16
    else:
        pairs, total = [(1, 1)] + [(0, 0)] * 47, total or 432
    pairs = (pairs if bits is None else bits)[:total]
    pairs = pairs + noise(total - len(pairs))
    turn = [0] * lead + [2 * b for b in (0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1)]
    for p in pairs:
        turn.append((turn[-1] + QUARTERS[p]) % 4)
    return np.exp(0.5j * np.pi * (np.array(turn) + 0.5)), says


def shape(a: np.ndarray, fs: float, rate: float = RATE) -> np.ndarray:
    """Symbols through the root raised cosine, cut at half a symbol outside the first and last: the first symbol lies half a symbol in."""
    n = int(round(len(a) / rate * fs))
    t = (np.arange(n) + 0.5) / fs * rate - 0.5
    x = np.zeros(n, dtype=complex)
    for i in range(-10, 12):
        j = np.floor(t).astype(int) + i
        ok = (j >= 0) & (j < len(a))
        u = t[ok] - j[ok] + 1e-9
        den = np.pi * u * (1 - (4 * ROLL * u) ** 2)
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        x[ok] += a[j[ok]] * (np.sin(np.pi * u * (1 - ROLL)) + 4 * ROLL * u * np.cos(np.pi * u * (1 + ROLL))) / den
    return x


def scene(rng, fs: float, fc_hz: float, dur: float, sent: list, snr_db: float | None = None) -> tuple:
    """Many bursts on several channels. sent: (kind, channel centre in Hz, start s, level dB), the carrier up to 36 kHz off by Doppler unless given as a fifth. (samples, what was sent)"""
    x, out = np.zeros(int(dur * fs), dtype=np.complex64), []
    for kind, f, t, level, *off in sent:
        a, says = burst(rng, kind)
        d = off[0] if off else float(rng.uniform(-36e3, 36e3))
        w, i = shape(a, fs), int(t * fs)
        w = w[: len(x) - i] * 10 ** (level / 20) * np.exp(1j * rng.uniform(0, 6.28))
        x[i: i + len(w)] += (w * np.exp(2j * np.pi * (f + d - fc_hz) * np.arange(len(w)) / fs)).astype(np.complex64)
        out.append(dict(says, kind=kind, carrier_hz=f + d, t0=t, t1=t + len(w) / fs))
    if snr_db is not None:
        p = 10 ** (-snr_db / 10) * fs / 31.5e3
        x = x + (np.sqrt(p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
    return x, out


class IridiumSynth(Synth):
    """0.4 s of the ring alert channel at 250 kHz: one ring alert in most frames of 90 ms."""

    waveform_id = "iridium"
    fs = 250e3
    fc_hz = RING
    bw_hz = 31.5e3
    duration_s = 0.4
    max_f_off_hz = 18e3
    max_t_off_s = 3e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        x, says = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), []
        for k in range(4):
            if k and rng.random() < 0.3:
                continue
            a, s = burst(rng, "ring alert")
            w, i = shape(a, self.fs), int((0.004 + 0.09 * k) * self.fs)
            x[i: i + len(w)] += (w * np.exp(1j * rng.uniform(0, 6.28)) * rng.uniform(0.7, 1.0)).astype(np.complex64)
            says.append(s)
        return x, {"satellites": sorted(s["satellite"] for s in says), "beams": sorted(s["beam"] for s in says)}

    def check(self, truth, d):
        got = d.fields.get("satellites", {})
        return bool(d.ok and got and all(n <= truth["satellites"].count(k) for k, n in got.items()))


SYNTH = IridiumSynth()
