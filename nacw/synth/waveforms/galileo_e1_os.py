"""Test transmitter: several satellites of the Galileo E1 open service at once, data and pilot, each with its own codes, Doppler and delay.

Written from the interface control document (issue 2.2), not from the receiver: Eq. 11 and 12 with the full CBOC(6,1,1/11) sub-carriers, pages of arbitrary bits with a CRC from a running
remainder (5.1.9.4), rate 1/2 code with the second branch turned over, interleaver, sync pattern (4.1.4, 4.3.2), the pilot's secondary code (Table 22). The word type is 63 (dummy) and nothing in
the bits is a time, an orbit or a health word; delays and Dopplers are drawn independently of each other, and the samples exist in memory only. The primary codes are the document's own table.

SNR is that of all satellites together in 4.092 MHz: C/N0 (data and pilot) = SNR + 66.1 dB for one alone."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft as sfft

import nacw.core

from ._base import Synth

CHIP_HZ, CARRIER_HZ = 1.023e6, 1575.42e6
SECONDARY = "0011100000001010110110010"
SSP = ("00000100", "00101011", "00101111")


@lru_cache(maxsize=1)
def _codes() -> dict:
    return json.loads((Path(nacw.core.__file__).parent / "galileo_e1.json").read_text())


@lru_cache(maxsize=None)
def code(svid: int, part: str) -> np.ndarray:
    return np.array([1.0 - 2.0 * int(c) for h in _codes()[part][svid - 1] for c in f"{int(h, 16):04b}"])


def crc(bits) -> list[int]:
    reg = 0
    for b in bits:
        top = (reg >> 23) ^ int(b)
        reg = ((reg << 1) & 0xFFFFFF) ^ (0x864CFB if top else 0)
    return [reg >> i & 1 for i in range(23, -1, -1)]


def part_symbols(bits114) -> np.ndarray:
    """250 symbols: sync, then 114 bits and the tail, encoded and interleaved."""
    u = [0] * 6 + [int(b) for b in bits114] + [0] * 6
    enc = []
    for i in range(6, len(u)):
        w = u[i - 6: i + 1][::-1]                                  # now, one ago, ... six ago
        enc += [w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[6], 1 ^ w[0] ^ w[2] ^ w[3] ^ w[5] ^ w[6]]
    return np.concatenate([[0, 1, 0, 1, 1, 0, 0, 0, 0, 0], np.array(enc).reshape(30, 8).T.ravel()]).astype(np.int8)


def page(rng, turn: int = 0, bits=None) -> np.ndarray:
    """500 symbols: an even and an odd part with arbitrary content (or `bits`: 192) and a valid CRC."""
    b = rng.integers(0, 2, 192) if bits is None else np.asarray(bits)
    if bits is None:
        b[:6] = 1
    even = [0, 0, *b[:112]]
    odd = [1, 0, *b[112:192]]
    return np.concatenate([part_symbols(even), part_symbols([*odd, *crc([*even, *odd]), *map(int, SSP[turn % 3])])])


def _wave(svid: int) -> tuple[np.ndarray, np.ndarray]:
    """The running sums of data and pilot over one period, twelve steps a chip (CBOC, Eq. 12)."""
    a, b = np.sqrt(10 / 11), np.sqrt(1 / 11)
    slow, fast = np.repeat([1.0, -1.0], 6), np.tile([1.0, -1.0], 6)
    return tuple(np.concatenate([[0.0], np.cumsum((code(svid, p)[:, None] * (a * slow + s * b * fast)[None, :]).ravel())]) for p, s in (("E1B", 1), ("E1C", -1)))


def satellite(svid: int, fs: float, n: int, offset: float, doppler: float, delay_s: float, symbols: np.ndarray, second: int, turn: float) -> np.ndarray:
    data, pilot = _wave(svid)
    out, w = np.empty(n, np.complex64), 12 * CHIP_HZ / fs
    cs = np.array([1 - 2 * int(c) for c in SECONDARY])
    L = 12 * 4092
    grid = np.arange(L + 1)
    for a in range(0, n, 1 << 20):
        t = np.arange(a, min(n, a + (1 << 20))) / fs
        u = (t * (1 + doppler / CARRIER_HZ) - delay_s) * 12 * CHIP_HZ + L
        m, m2 = np.floor(u / L).astype(int), np.floor((u + w) / L).astype(int)
        lo, hi = u - L * m, u + w - L * m2

        def comp(run, sign):
            one = np.interp(hi, grid, run) - np.interp(lo, grid, run)                       # (both codes are balanced: a whole period adds nothing)
            split = m2 != m
            if split.any():
                one[split] = sign[m[split]] * (run[-1] - np.interp(lo[split], grid, run)) + sign[m2[split]] * np.interp(hi[split], grid, run)
            one[~split] *= sign[m[~split]]
            return one / w
        k = np.arange(m[-1] + 3)
        y = comp(data, 1.0 - 2.0 * symbols[: len(k)]) - comp(pilot, cs[(k + second) % 25].astype(float))
        out[a: a + len(t)] = y * np.sqrt(0.5) * np.exp(2j * np.pi * (((offset + doppler) * t + turn) % 1.0))
    return out


def sky(rng, fs: float, seconds: float, svids, levels_db=None, dopplers=None, off_hz: float = 0.0, lead: int | None = None) -> tuple[np.ndarray, dict]:
    """Satellites in a band whose centre is off_hz below the carrier; `lead`: symbols of the first page that went by before the start."""
    q = max(int(fs // 4.1e6), 1)                                   # made at fs / q each, summed there, and set on its place among the lines of the whole
    n = int(seconds * fs) // q * q
    m, x = n // q, np.zeros(n // q, np.complex64)
    lead = int(rng.integers(0, 500)) if lead is None else lead
    levels = rng.uniform(-4, 0, len(svids)) if levels_db is None else np.asarray(levels_db, float)
    dop = rng.uniform(-5e3, 5e3, len(svids)) if dopplers is None else np.asarray(dopplers, float)
    p = 10 ** (levels / 10)
    k = int(seconds * 250) + 8
    at = int(round(off_hz * n / fs))
    for i, s in enumerate(svids):
        sym = np.concatenate([page(rng, j) for j in range((k + lead) // 500 + 1)])[lead: lead + k]
        x += np.float32(np.sqrt(p[i] / p.sum())) * satellite(s, fs / q, m, off_hz - at * fs / n, dop[i], float(rng.uniform(0, 0.004)), sym, lead % 25, float(rng.random()))
    if q > 1 or at:
        lines = np.zeros(n, np.complex64)
        lines[(np.fft.fftfreq(m, 1 / m).astype(np.int64) + at) % n] = np.float32(q) * sfft.fft(x)
        x = sfft.ifft(lines, overwrite_x=True)
    return x, {"svids": [int(s) for s in svids], "doppler_hz": dop.tolist()}


class GalileoE1OsSynth(Synth):
    waveform_id = "galileo_e1_os"
    fs = 5e6
    fc_hz = CARRIER_HZ
    bw_hz = 4.092e6
    max_f_off_hz = 50.0
    max_t_off_s = 1e-3
    duration_s = 2.304                # one whole page of every satellite: the start is drawn so that it fits
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        s = sorted(int(c) for c in rng.choice(np.arange(1, 37), 4, replace=False))
        x, truth = sky(rng, self.fs, self.duration_s, s, lead=int(rng.integers(435, 500)))
        return x[:-8], truth                                       # (`case` puts eight zeros behind it)

    def check(self, truth, d):
        got = set(d.fields.get("svids", ()))
        return bool(got) and got <= set(truth["svids"])


SYNTH = GalileoE1OsSynth()
