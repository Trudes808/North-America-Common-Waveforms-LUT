"""The identification burst DJI aircraft with OcuSync send in the clear about every 640 ms ("DroneID"): its two reference symbols, demodulation and checks.

The published work names OcuSync 2 and later; the Mavic Pro (OcuSync 1) sends it too (DroneDetect V2: its checks hold).

Nine OFDM symbols (eight in older aircraft: the first is missing) of 600 carriers 15 kHz apart, QPSK; the fourth and the sixth are Zadoff-Chu sequences of length 601, roots 600 and 147. The other
seven carry 1,200 bits each; the first is a repeat of the scrambler and holds nothing; the six others are 7,200 bits of an LTE turbo code (1,408 bits, redundancy version 0), scrambled with the
length-31 Gold sequence of LTE from 0x12345678. The block ends in CRC-24A; the message in it (length octet, type, version, contents) ends in a reflected CRC-16 0x1021 from 0x3692.
Sources: N. Schiller et al., "Drone Security and the Mysterious Case of DJI's DroneID", NDSS 2023, and its project DroneSecurity (AGPL-3.0); D. Protzman, dji_droneid (MIT). Read, not copied.

**What the burst says of an aircraft stays here.** The message holds a serial number and the positions of the aircraft, its home point and its pilot. `decode` checks it and returns the length, the
type, the version and the checks; the bits are dropped, and a digest lives in memory only as long as a call needs to tell equal messages apart (`Message.same`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..dsp.known_symbol import Bank
from ..fec import lte_turbo
from ..seq.gold import gold_c
from .ocusync import SCS, reference

N, CP, LONG = 1024, 72, 80
LENGTH, ROOTS = 601, (600, 147)
GAP = 2 * (N + CP)                     # samples from the first reference symbol to the second
SYMBOLS = 9
K, E = 1408, 7200
SEED = 0x12345678
CHANNELS_HZ = (2399.5e6, 2414.5e6, 2429.5e6, 2444.5e6, 2459.5e6, 2474.5e6, 5721.5e6, 5731.5e6, 5741.5e6, 5756.5e6, 5776.5e6, 5786.5e6, 5796.5e6, 5816.5e6, 5831.5e6)
BURST_S = ((SYMBOLS * (N + CP)) + 2 * (LONG - CP)) / (N * SCS)
CHECK_BITS = 40                        # CRC-24A and CRC-16


@lru_cache(maxsize=None)
def bank() -> Bank:
    before, after = 3 * (N + CP) + LONG, 5 * (N + CP) + LONG
    return Bank("droneid", N * SCS, np.array([reference(LENGTH, u, 300, N) for u in ROOTS]), ROOTS, 300, offsets_hz=(-3e3, 3e3), min_rho=0.05, pre=before, post=after)


def carriers(z: np.ndarray, start: int) -> np.ndarray:
    """(600,) carriers -300..300 without the middle one of the symbol whose N samples start at `start`."""
    X = np.fft.fft(z[start: start + N])
    return np.concatenate([X[-300:], X[1: 301]])


@lru_cache(maxsize=None)
def _refs() -> np.ndarray:
    return np.array([carriers(reference(LENGTH, u, 300, N), 0) for u in ROOTS])


@lru_cache(maxsize=None)
def scrambler() -> np.ndarray:
    return np.asarray(gold_c(SEED, E)).astype(np.int8)


def crc24a(bits: np.ndarray) -> np.ndarray:
    """(B,) remainder of (B, n) bits under CRC-24A (0x864CFB), first bit first."""
    r = np.zeros(len(bits), dtype=np.int64)
    for c in bits.T.astype(np.int64):
        top = (r >> 23 & 1) ^ c
        r = (r << 1 & 0xFFFFFF) ^ top * 0x864CFB
    return r


def crc16(data: bytes) -> int:
    """The message's check: 0x1021 reflected, from 0x3692."""
    r = 0x3692
    for b in data:
        r ^= b
        for _ in range(8):
            r = r >> 1 ^ (0x8408 if r & 1 else 0)
    return r


@dataclass
class Message:
    """What is kept of one burst. `same`: a digest that lives in memory only, to count equal messages once."""

    ok: bool
    block_ok: bool = False             # CRC-24A
    length: int = 0
    kind: int = -1
    version: int = -1
    snr_db: float = 0.0
    same: int = field(default=0, repr=False)


def demodulate(z: np.ndarray, at: int, offset_hz: float) -> tuple[np.ndarray, float]:
    """(4, 7200) values of the coded bits, positive for 0, one row for each quarter turn of the constellation, and the SNR (dB) between the two reference symbols. `z` at 15.36 MHz, `at` the start of the
    first reference symbol in it."""
    # carrier offset from the cyclic prefixes of the whole burst
    starts = [at + (i - 3) * (N + CP) for i in range(8)] + [at + 5 * (N + CP) + LONG - CP]
    acc = sum(np.vdot(z[s - CP + 8: s], z[s - CP + 8 + N: s + N]) for s in starts[1:] if s - CP >= 0 and s + N <= len(z))
    f = float(np.angle(acc)) / (2 * np.pi) * SCS
    z = z * np.exp(-2j * np.pi * f / (N * SCS) * np.arange(len(z)))
    early = 12                                                             # the window starts inside the prefix; the phase ramp this makes is the same in every symbol
    k = np.concatenate([np.arange(-300, 0), np.arange(1, 301)])
    ramp = np.exp(2j * np.pi * k * early / N)
    Y = np.array([carriers(z, s - early) * ramp if s - early >= 0 and s - early + N <= len(z) else np.zeros(600, complex) for s in starts])
    refs = _refs()
    h = np.array([Y[3] / refs[0], Y[5] / refs[1]])
    slope = np.angle((h[:, 1:] * h[:, :-1].conj()).sum())
    flat = np.exp(-1j * slope * k)
    g = np.array([np.convolve(v * flat, np.ones(7) / 7, mode="same") for v in h])
    turn = np.angle(np.vdot(g[0], g[1])) / 2                               # what is left of the carrier offset, per symbol
    g[1] *= np.exp(-2j * turn)
    H = 0.5 * (g[0] + g[1]) * flat.conj()
    noise = float(np.mean(np.abs(h[0] * flat - h[1] * flat * np.exp(-2j * turn)) ** 2)) / 2
    snr = 10 * np.log10(max(float(np.mean(np.abs(H) ** 2)) / max(noise, 1e-30), 1e-3))
    data = np.array([Y[i] * np.exp(-1j * turn * (i - 3)) for i in (1, 2, 4, 6, 7, 8)]) * H.conj()
    # the constellation's own angle against the reference symbols: a common turn, taken from the fourth power; which quarter it is, the check decides
    a = np.angle(-(data ** 4 / np.maximum(np.abs(data) ** 3, 1e-30)).sum()) / 4
    d = data * np.exp(-1j * a)
    out = []
    for q in range(4):
        x = d * 1j ** q
        b = np.stack([x.real, x.imag], axis=-1).reshape(-1)
        out.append(b * (1 - 2 * scrambler()))
    return np.array(out, dtype=np.float32), snr


def decode(bursts: list[tuple[np.ndarray, int, float]]) -> list[Message]:
    """One Message per burst (samples, start of the first reference symbol, carrier offset)."""
    if not bursts:
        return []
    rows, snrs = zip(*(demodulate(*b) for b in bursts))
    bits, ok = lte_turbo.decode(np.concatenate(rows), K, lambda b: (crc24a(b) == 0) & b.any(axis=1))
    out = []
    for i, snr in enumerate(snrs):
        m = Message(False, snr_db=float(snr))
        for q in np.flatnonzero(ok[4 * i: 4 * i + 4]):
            data = np.packbits(bits[4 * i + q]).tobytes()
            n = data[0]
            m.block_ok, m.length = True, n
            if 4 <= n <= 170 and any(data[1: n + 1]) and crc16(data[: n + 1]) == data[n + 1] | data[n + 2] << 8:
                m.ok, m.kind, m.same = True, data[1], hash(data)
                m.version = data[2] if data[1] == 0x10 else -1             # only the flight record has it there; in the other kind the octet is content
        out.append(m)
    return out
