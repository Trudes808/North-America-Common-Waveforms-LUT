"""Test transmitter of ATSC 3.0: whole frames of bootstrap, preamble (L1-Basic, L1-Detail) and subframes of OFDM symbols.

The round-trip oracle of nacw/stage2_verify/waveforms/atsc3_tv.py and nacw/stage3_demod/waveforms/atsc3_tv.py. It takes the numbers of the standards from
nacw/core/atsc3/tables.json and no code of the receiver; it goes the way a transmitter goes:
  * bootstrap: each symbol as the sum of its 1498 carriers of 3 kHz at 6.912 MSps (2304 points, where C and B are 585 and 567 samples), the cyclic shift as a phase
    over the carriers (the receiver works at 6.144 MSps with shifts in samples);
  * L1 blocks bit by bit: fields, CRC register, scrambler register, BCH division, zeros and shortening, LDPC accumulators row by row, parity groups, repetition,
    puncturing, columns, cells (the receiver follows places through a table);
  * preamble and subframes: cells through the frequency interleaver of each symbol's own register run, pilots, inverse transform, guard interval.
The PLP cells are random 256-QAM. Scattered pilots stand at carriers k with k mod (Dx Dy) = Dx (symbol mod Dy), at every Dx-th carrier in boundary symbols.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._base import Synth, frac_delay

FS = 6.912e6
GI = (192, 384, 512, 768, 1024, 1536, 2048, 2432, 3072, 3648, 4096, 4864)
TU = (8192, 16384, 32768)
NAMES = ("8K", "16K", "32K")
ROWS = [(0, g) for g in range(1, 8)] + [(1, g) for g in range(1, 12)] + [(2, g) for g in (1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 10, 11, 12)]
L1B = {1: (9360, 2), 2: (11460, 2), 3: (12360, 2), 4: (12292, 4), 5: (12350, 6)}
L1D = {1: (7, 2, 0, 2), 2: (2, 1, 6036, 2), 3: (11, 16, 4653, 2), 4: (29, 32, 3200, 4), 5: (3, 4, 4284, 6), 6: (11, 16, 4900, 8), 7: (49, 256, 8246, 8)}


@lru_cache(maxsize=1)
def T() -> dict:
    return json.loads((Path(__file__).resolve().parents[2] / "core/atsc3/tables.json").read_text())


# ============================================================================================ bootstrap
def pn_bits(seed: int, n: int) -> list[int]:
    reg = [seed >> i & 1 for i in range(16)]                       # reg[0] leaves
    out = []
    for _ in range(n):
        out.append(reg[0])
        reg = reg[1:] + [reg[0] ^ reg[1] ^ reg[14] ^ reg[15]]
    return out


def gray_shift(byte: int) -> int:
    """8 signalled bits, first one highest -> cyclic shift relative to the symbol before."""
    b = [byte >> (7 - i) & 1 for i in range(8)]
    m = [0] * 11
    m[2] = 1
    for i in range(3, 11):
        m[i] = sum(b[: 11 - i]) % 2
    return sum(v << i for i, v in enumerate(m))


def bootstrap(signal: tuple) -> np.ndarray:
    """(13824,) samples at 6.912 MSps of the four symbols for three signalled bytes, unit power."""
    pn = pn_bits(T()["pn_seed"]["0"][0], 4 * 749)
    k = np.arange(-749, 750)
    n = k + 749
    zc = np.exp(-1j * np.pi * 137 * ((n * (n + 1)) % 2998) / 1499)
    out, shift = [], 0
    for s in range(4):
        q = pn[749 * s: 749 * (s + 1)]
        sign = np.array([1 - 2 * v for v in q] + [0] + [1 - 2 * v for v in reversed(q)])
        if s:
            shift = (shift - gray_shift(signal[s - 1])) % 2048
        f = np.zeros(2304, dtype=complex)
        f[k % 2304] = zc * sign * np.exp(-2j * np.pi * k * shift / 2048)
        a = np.fft.ifft(f) * 2304 / math.sqrt(1498)
        if s == 3:
            a = -a
        c = a[-585:]
        j = np.arange(567)
        if s == 0:
            out.append(np.concatenate([c, a, a[-567:] * np.exp(2j * np.pi * (j + 585) / 2304)]))
        else:
            out.append(np.concatenate([a[2304 - 585: 2304 - 585 + 567] * np.exp(-2j * np.pi * (j - 585) / 2304), c, a]))
    return np.concatenate(out)


# ============================================================================================ L1 blocks
def bits_of(fields) -> list[int]:
    return [v >> (w - 1 - i) & 1 for v, w in fields for i in range(w)]


def crc_bits(b: list[int]) -> list[int]:
    reg = [1] * 32                                                  # reg[0]: x^31; polynomial x^32 + x^21 + x^16 + x^11 + 1
    for v in b:
        f = reg[0] ^ v
        reg = reg[1:] + [0]
        if f:
            for p in (21, 16, 11, 0):
                reg[31 - p] ^= 1
    return reg


def scramble(b: list[int]) -> list[int]:
    r, out = 0x018F, []
    for i in range(0, len(b), 8):
        for j, tap in enumerate((2, 3, 4, 5, 9, 12, 13, 15)):
            if i + j < len(b):
                out.append(b[i + j] ^ (r >> tap & 1))
        low = r & 1
        r >>= 1
        if low:
            r ^= 0xD31C
    return out


@lru_cache(maxsize=1)
def bch_poly() -> int:
    """Generator as a number, bit i the coefficient of x^i."""
    g = 1
    for p in T()["bch_short"]:
        v = 0
        for i, c in enumerate(p):
            if c:
                v ^= g << i
        g = v
    return g


def bch_parity(b: list[int]) -> list[int]:
    g, r = bch_poly(), 0
    n = g.bit_length() - 1
    for v in b:
        r = r << 1 | v
        if r >> n & 1:
            r ^= g
    for _ in range(n):
        r <<= 1
        if r >> n & 1:
            r ^= g
    return [r >> (n - 1 - i) & 1 for i in range(n)]


def ldpc_word(info: np.ndarray) -> np.ndarray:
    """16200-bit code word: the accumulators of A/322 6.1.3 for 3240 (structure A) or 6480 (structure B) information bits."""
    k = len(info)
    M = 16200 - k
    p = np.zeros(M, dtype=np.uint8)
    if k == 6480:
        q = M // 360
        for r, row in enumerate(T()["ldpc_6_15"]):
            for m in np.nonzero(info[360 * r: 360 * r + 360])[0]:
                p[[(x + int(m) * q) % M for x in row]] ^= 1
        p = np.cumsum(p) % 2
        return np.concatenate([info, p.reshape(360, q).T.reshape(-1)]).astype(np.uint8)
    rows = T()["ldpc_3_15"]
    m1, q1, q2 = 1080, 3, 33
    m2 = M - m1

    def add(r, block):
        for m in np.nonzero(block)[0]:
            for x in rows[r]:
                p[(x + int(m) * q1) % m1 if x < m1 else m1 + (x - m1 + int(m) * q2) % m2] ^= 1
    for r in range(9):
        add(r, info[360 * r: 360 * r + 360])
    p[:m1] = np.cumsum(p[:m1]) % 2
    first = p[:m1].reshape(360, q1).T.reshape(-1)
    for r in range(3):
        add(9 + r, first[360 * r: 360 * r + 360])
    return np.concatenate([info, first, p[m1:].reshape(360, q2).T.reshape(-1)]).astype(np.uint8)


def block_cells(b: list[int], detail: bool, mode: int) -> np.ndarray:
    """A block with its CRC -> cells."""
    s = scramble(b)
    outer = s + bch_parity(s)
    if detail:
        A, D, B, m = L1D[mode]
        k, tab = 3240 if mode < 3 else 6480, mode
    else:
        (B, m), A, D, k, tab = L1B[mode], 0, 1, 3240, 0
    free = np.ones(k, dtype=bool)
    left = k - len(outer)
    for g in T()["shortening"][tab]:
        n = min(left, 360)
        free[360 * g: 360 * g + n] = False
        left -= n
        if not left:
            break
    info = np.zeros(k, dtype=np.uint8)
    info[free] = outer
    w = ldpc_word(info)
    parity = np.concatenate([w[360 * g: 360 * g + 360] for g in T()["parity_groups"][tab]])
    punct = A * (k - len(outer)) // D + B
    sent = len(outer) + 16200 - k - punct
    up = -(-sent // m) * m
    punct -= up - sent
    rep = (2 * (61 * len(outer) // 16) - 508 if detail else 3672) if mode == 1 else 0
    v = np.concatenate([np.array(outer, dtype=np.uint8), parity[:rep], parity[: len(parity) - punct]])
    v = v.reshape(m, -1).T                                          # written by columns, read by rows
    if m > 2:
        v = np.stack([np.roll(r, -(i % m)) for i, r in enumerate(v)])
    num = (v * (1 << np.arange(m - 1, -1, -1))).sum(axis=1)
    if m == 2:
        pts = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / math.sqrt(2)
    else:
        q = np.array([complex(*c) for c in T()["qam_quadrant"][f"l1_mode{mode}"]])
        pts = np.concatenate([q, -np.conj(q), np.conj(q), -q])
    return pts[num]


# ============================================================================================ OFDM
@lru_cache(maxsize=1)
def pilot_prbs() -> np.ndarray:
    reg, out = [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], []
    for _ in range(27649):
        out.append(1.0 - 2.0 * reg[0])
        reg = reg[1:] + [reg[0] ^ reg[1] ^ reg[3] ^ reg[4]]
    return np.array(out)


@lru_cache(maxsize=64)
def spread(fft: int, n_cells: int, symbol: int) -> np.ndarray:
    """Frequency interleaver: the cell that goes to each data carrier."""
    deg = 12 + fft
    ta = ((0, 1, 4, 6), (0, 1, 4, 5, 9, 11), (0, 1, 2, 12))[fft]
    to = ((0, 1, 4, 5, 9, 11), (0, 1, 2, 12), (0, 1))[fft]
    perm = T()["fi_perm"][NAMES[fft]][symbol & 1]
    toggle = (1 << (deg + 1)) - 1
    for _ in range(symbol // 2):
        toggle = toggle >> 1 | (sum(toggle >> t for t in to) & 1) << deg
    out, r = [], 0
    for j in range(1 << (deg + 1)):
        if j == 2:
            r = 1
        elif j > 2:
            r = r >> 1 | (sum(r >> t for t in ta) & 1) << (deg - 1)
        a = sum((r >> i & 1) << p for i, p in enumerate(perm)) + ((j & 1) << deg)
        a ^= toggle
        if a < n_cells:
            out.append(a)
    h = np.array(out)
    if fft == 2 and not symbol & 1:
        inv = np.zeros_like(h)
        inv[h] = np.arange(len(h))
        return inv
    return h


def ofdm_symbol(fft: int, gi: int, K: int, pilots: np.ndarray, boost_db: float, continual: np.ndarray, cells) -> np.ndarray:
    """Guard interval and symbol, unit power. `cells(n)` gives the n data cells in carrier order."""
    n = TU[fft]
    kind = np.zeros(K, dtype=np.int8)
    kind[continual] = 1
    kind[pilots] = 2
    x = np.zeros(K, dtype=complex)
    s = pilot_prbs()[:K]
    x[kind == 1] = 2.5 * s[kind == 1]                                # continual pilots about 8 dB over the cells (nothing reads them)
    x[kind == 2] = (s * 10 ** (boost_db / 20))[kind == 2]
    d = np.nonzero(kind == 0)[0]
    x[d] = cells(len(d))
    f = np.zeros(n, dtype=complex)
    f[(np.arange(K) - (K - 1) // 2) % n] = x
    t = np.fft.ifft(f) * n / math.sqrt(K)
    return np.concatenate([t[-GI[gi - 1]:], t])


def continual(fft: int, reduction: int) -> np.ndarray:
    K, full = T()["carriers"][fft][reduction], T()["carriers"][fft][0]
    c = np.array(T()["continual_pilots"][NAMES[fft]]) - (full - K) // 2
    return c[(c > 0) & (c < K)]


class Station:
    """One station's fixed parameters; `frame(rng, start)` makes the frame that begins `start` samples after a whole second."""

    def __init__(self, rng, frame_s: float = 0.055, preamble: int | None = None, detail_mode: int | None = None, preamble_symbols: int = 1, subframes: int = 1):
        self.ps = int(rng.choice([10, 16, 26, 42, 55, 58, 66])) if preamble is None else preamble
        self.fft, self.gi = ROWS[self.ps // 5]
        self.dx, self.boost = T()["preamble_dx"][self.ps // 5], T()["preamble_boost_db"][self.ps // 5]
        self.mode = self.ps % 5 + 1
        self.dmode = int(rng.integers(1, 4)) if detail_mode is None else detail_mode
        self.P = preamble_symbols
        self.bsid = int(rng.integers(1, 0xFFFF))
        self.wake = int(rng.integers(0, 4))
        self.sub = []
        for i in range(subframes):
            fft = int(rng.integers(0, 3)) if i or subframes > 1 else int(rng.integers(0, 2))
            s = {"fft": fft, "gi": int(rng.integers(3, 6)), "pp": int(rng.choice([4, 5, 8, 9])), "boost": int(rng.integers(0, 5))}
            sym = (TU[fft] + GI[s["gi"] - 1]) / FS
            s["n"] = max(4, int(round(frame_s / subframes / sym)))
            self.sub.append(s)
        self.sec = int(rng.integers(1_700_000_000, 1_900_000_000))
        room = T()["preamble_cells"][self.ps // 5]
        while sum(len(c) for c in self.l1(0)) > room[4] + (self.P - 1) * room[0]:                # as many preamble symbols as L1 needs
            self.P += 1
        self.samples = 13824 + self.P * (TU[self.fft] + GI[self.gi - 1]) + sum(s["n"] * (TU[s["fft"]] + GI[s["gi"] - 1]) for s in self.sub)
        ms = 1e3 * self.samples / FS
        self.mttn = max(i for i, v in enumerate(T()["min_time_ms"]) if v <= max(ms, 50.0))

    def _sub_bits(self, s):
        return [(0, 1), (0, 2), (s["fft"], 2), (0, 3), (s["gi"], 4), (s["n"] - 1, 11), (s["pp"], 5), (s["boost"], 3), (1, 1), (1, 1)]

    def l1(self, start: int):
        f = [(1, 4), (0, 3), (self.sec + start // 6912000, 32), (start // 6912 % 1000, 10)]
        for i, s in enumerate(self.sub):
            f += self._sub_bits(s) if i else []
            f += ([(0, 1)] if len(self.sub) > 1 else []) + [(1, 1), (0, 13), (0, 6)]                    # one PLP
            f += [(i, 6), (int(i == 0), 1), (0, 2), (0, 24), (90000 + i, 24), (0, 2), (1, 4), (3, 4), (6 + i, 4), (0, 2), (17 * i, 15), (0, 1)]
        f += [(self.bsid, 16)]
        d = bits_of(f)
        d += [1] * (-len(d) % 8)
        d += crc_bits(d)
        dc = block_cells(d, True, self.dmode)
        b = bits_of([(0, 3), (0, 1), (1, 1), (1, 2), (0, 1), (0, 2), (1, 1), (start % 6912, 16), (0, 7), (len(self.sub) - 1, 8), (self.P - 1, 3), (0, 3), (0, 2),
                     (len(d) // 8, 13), (self.dmode - 1, 3), (0, 2), (len(dc), 19)] + self._sub_bits(self.sub[0]) + [((1 << 48) - 1, 48)])
        return block_cells(b + crc_bits(b), False, self.mode), dc

    def frame(self, rng, start: int) -> np.ndarray:
        rnd = lambda n: ((2 * rng.integers(0, 16, n) - 15) + 1j * (2 * rng.integers(0, 16, n) - 15)) / math.sqrt(170)       # noqa: E731
        out = [bootstrap(((self.wake >> 1) << 7 | self.mttn << 2, (self.wake & 1) << 7 | 2, self.ps))]
        basic, det = self.l1(start)
        P, n = self.P, len(det)
        order = [r * P + c for c in range(P) for r in range(n // P)] + list(range(n // P * P, n))
        stream = np.concatenate([basic, det[order]])
        for i in range(P):
            red = 4 if i == 0 else 0
            K = T()["carriers"][self.fft][red]

            def fill(m, i=i):
                nonlocal stream
                c = stream[:m]
                stream = stream[m:]
                c = np.concatenate([c, rnd(m - len(c))])
                return c[spread(self.fft, m, i)]
            out.append(ofdm_symbol(self.fft, self.gi, K, np.arange(0, K, self.dx), self.boost, continual(self.fft, red), fill))
        for s in self.sub:
            dx = (3, 4, 6, 8, 12, 16, 24, 32)[s["pp"] // 2]
            dy = 2 if s["pp"] % 2 == 0 else 4
            K = T()["carriers"][s["fft"]][0]
            db = T()["scattered_boost_db"][s["pp"]][s["boost"]]
            for q in range(s["n"]):
                k = np.arange(0, K, dx) if q in (0, s["n"] - 1) else np.unique(np.concatenate([[0, K - 1], np.arange(dx * (q % dy), K, dx * dy)]))
                out.append(ofdm_symbol(s["fft"], s["gi"], K, k, db, continual(s["fft"], 0), rnd))
        return np.concatenate(out)


class Atsc3TvSynth(Synth):
    """An ATSC 3.0 station with random parameters, joined at a random place of a frame; in half of the cases a second path inside the guard interval. `duration_s`: at least one whole
    bootstrap and preamble lie in the 0.13 s of a case."""

    waveform_id = "atsc3_tv"
    fs = FS
    fc_hz = 575e6
    bw_hz = 5.83e6
    duration_s = 0.13
    max_f_off_hz = 1.5e3
    max_t_off_s = 1e-3
    verify_min_snr_db = 0.0
    confirm_min_snr_db = 10.0
    frame_s = 0.055
    preamble = None                         # a preamble_structure value, or None: drawn

    def frames(self, rng, echoes=None, station=None):
        st = Station(rng, self.frame_s, preamble=self.preamble) if station is None else station
        n = int(self.duration_s * FS)
        start = int(rng.integers(0, 6912000 - 1))
        skip = int(rng.integers(0, st.samples))
        x, have = [], 0
        while have < skip + n:
            x.append(st.frame(rng, start).astype(np.complex64))
            have += st.samples
            start += st.samples
        x = np.concatenate(x)[skip: skip + n]
        if echoes is None:
            echoes = [(float(rng.uniform(0.5, 25.0)), complex(rng.uniform(0.2, 0.7) * np.exp(2j * np.pi * rng.random())))] if rng.random() < 0.5 else []
        y = x.copy()
        for d_us, g in echoes:
            d = d_us * 1e-6 * FS
            e = np.concatenate([np.zeros(int(d), dtype=np.complex64), frac_delay(x, d - int(d))])[: len(x)]
            y += np.complex64(g) * e
        first = -skip % st.samples
        truth = {"preamble_structure": st.ps, "bsid": st.bsid, "frame_samples": st.samples, "frame_ms": 1e3 * st.samples / FS, "first_bootstrap_s": first / FS,
                 "subframe": [{"fft": NAMES[s["fft"]], "guard": f"GI{s['gi']}_{GI[s['gi'] - 1]}", "symbols": s["n"]} for s in st.sub], "l1_detail_mode": st.dmode, "echoes": echoes}
        return y, truth

    def check(self, truth, d):
        f = d.fields
        if not d.ok or {k: f.get("first_subframe", {}).get(k) for k in truth["subframe"][0]} != truth["subframe"][0]:
            return False
        return f.get("bsid") in (None, truth["bsid"]) and ("frame_ms" not in f or abs(f["frame_ms"] - truth["frame_ms"]) < 0.01)


SYNTH = Atsc3TvSynth()
