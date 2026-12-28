"""Reference transmitter of the LTE-V2X sidelink (PC5, transmission modes 3 and 4): subframes of a 10 or 20 MHz carrier, in memory only.

Written from the standards, not from the receiver's code path (only the two phase tables of TS 36.211 5.5.1.2 and the Gold sequence of 7.2 come from nacw.core):
  * control channel: SCI format 1 (TS 36.212 5.4.3.1.2) with ARBITRARY field values that fit the pool, CRC-16, tail-biting convolutional code (5.1.3.1), rate matching (5.1.4.2),
    the time-first interleaver over 10 columns, scrambling, QPSK, transform precoding, 3 dB above the shared channel per resource element (TS 36.213 14.2.1.3);
  * shared channel: ARBITRARY QPSK / 16QAM / 64QAM symbols (no transport block, no code: there is nothing to decode), reference symbols from the control block's CRC (TS 36.211 9.8);
  * synchronisation subframe: PSSS, SSSS, PSBCH with a random but valid MasterInformationBlock-SL-V2X (TS 36.331);
  * the last symbol of every subframe is not sent.
`carrier(rng, ...)` builds one carrier; the registry's case is one unit on a 10 MHz carrier.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.lte.uplink import PHI_12, PHI_24
from ...core.seq.gold import gold_c
from ._base import Synth

SCS = 15e3
CARRIER_HZ = 5900e6                             # 5895-5905 MHz (47 CFR 90.390 and 95.3203: channels of 10 and 20 MHz in 5895-5925 MHz)
POOLS = {50: ((10, 5), (5, 10), (15, 3), (50, 1)), 100: ((10, 10), (20, 5), (5, 20))}      # (resource blocks of a sub-channel, sub-channels)
MODS = {2: (0, 10), 4: (11, 20), 6: (21, 28)}
GEN = (0o133, 0o171, 0o165)
PERM = (1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30)     # TS 36.212 Table 5.1.4-2


def crc16(bits) -> int:
    r = 0
    for b in bits:
        r = ((r << 1) ^ (0x1021 if ((r >> 15) ^ int(b)) & 1 else 0)) & 0xFFFF
    return r


def encode(info, e_len: int) -> np.ndarray:
    """Information bits -> CRC-16 -> tail-biting code -> rate matching to e_len bits."""
    p = crc16(info)
    c = [int(b) for b in info] + [(p >> (15 - i)) & 1 for i in range(16)]
    n = len(c)
    d = [[0] * n for _ in range(3)]
    for k in range(n):
        for s, g in enumerate(GEN):
            d[s][k] = sum(c[k - j] for j in range(7) if (g >> (6 - j)) & 1) % 2       # (c[-1] .. c[-6]: the register starts with the last six bits)
    rows = -(-n // 32)
    w = []
    for s in range(3):
        y = [None] * (32 * rows - n) + d[s]
        w += [y[r * 32 + PERM[j]] for j in range(32) for r in range(rows)]
    w = [b for b in w if b is not None]
    return np.array([w[i % len(w)] for i in range(e_len)], dtype=np.int64)


def interleave(e: np.ndarray, columns: int) -> np.ndarray:
    """QPSK symbols written by rows, read by columns (TS 36.212 5.2.2.8 without control information)."""
    return e.reshape(-1, columns, 2).transpose(1, 0, 2).reshape(-1)


def c_seq(c_init: int, n: int) -> np.ndarray:
    return np.asarray(gold_c(int(c_init), int(n))).astype(np.int64)


def qpsk(b: np.ndarray) -> np.ndarray:
    b = b.reshape(-1, 2)
    return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / math.sqrt(2)


def qam_noise(rng, order: int, n: int) -> np.ndarray:
    """n arbitrary points of the constellation."""
    side = {2: 2, 4: 4, 6: 8}[order]
    a = 2 * rng.integers(0, side, (2, n)) - (side - 1)
    return (a[0] + 1j * a[1]) / math.sqrt(2 * (side * side - 1) / 3)


def rbar(u: int, m: int) -> np.ndarray:
    if m == 12:
        return np.exp(1j * PHI_12[u] * np.pi / 4)
    if m == 24:
        return np.exp(1j * PHI_24[u] * np.pi / 4)
    nzc = next(p for p in range(m - 1, 1, -1) if all(p % q for q in range(2, int(p ** 0.5) + 1)))
    q = math.floor(nzc * (u + 1) / 31.0 + 0.5)
    i = np.arange(m) % nzc
    return np.exp(-1j * np.pi * q * i * (i + 1) / nzc)


def spread(d: np.ndarray, m: int) -> np.ndarray:
    """Transform precoding of whole symbols: (n, m)."""
    return np.fft.fft(d.reshape(-1, m), axis=1) / math.sqrt(m)


def riv(length: int, start: int, n: int) -> int:
    return n * (length - 1) + start if length - 1 <= n / 2 else n * (n - length + 1) + (n - 1 - start)


def sci(rng, n_sub: int, length: int, start: int, mcs: int) -> np.ndarray:
    q = math.ceil(math.log2(n_sub * (n_sub + 1) / 2)) if n_sub > 1 else 0
    parts = [(int(rng.integers(0, 8)), 3), (int(rng.integers(0, 13)), 4), (riv(length, start, n_sub), q), (int(rng.integers(0, 16)), 4), (mcs, 5), (int(rng.integers(0, 2)), 1)]
    b = [(v >> (n - 1 - i)) & 1 for v, n in parts for i in range(n)]
    return np.array(b + [0] * (32 - len(b)))


def unit_subframe(rng, n_rb: int, size: int, n_sub: int, first: int, length: int, order: int, k_mod: int) -> tuple:
    """One vehicle's or roadside unit's control and shared channel in sub-channels first .. first + length - 1: the (14, 12 n_rb) grid and what was sent."""
    G = np.zeros((14, 12 * n_rb), dtype=np.complex128)
    rb0 = (n_rb - size * n_sub) // 2 + first * size
    lo, hi = MODS[order]
    mcs = int(rng.integers(lo, hi + 1))
    a = sci(rng, n_sub, length, first, mcs)
    n_x = crc16(a)
    d = qpsk((interleave(encode(a, 480), 10) + c_seq(510, 480)) % 2)
    z = spread(d, 24)
    n_cs = int(rng.choice([0, 3, 6, 9]))
    k = 12 * rb0
    g = math.sqrt(2.0)                                           # 10^(3/10) in power
    data = [l for l in range(14) if l not in (2, 5, 8, 11)]
    for i, l in enumerate(data[:9]):
        G[l, k: k + 24] = g * z[i]
    for l in (2, 5, 8, 11):
        G[l, k: k + 24] = g * rbar(8, 24) * np.exp(2j * np.pi * n_cs * np.arange(24) / 12)
    w = max(x for x in range(1, length * size - 1) if all(p in (2, 3, 5) for p in _factors(x)))
    m = 12 * w
    k += 24
    for l in data[:9]:
        G[l, k: k + m] = spread(qam_noise(rng, order, m), m)[0]
    c = c_seq(n_x // 30, 320)
    for i, l in enumerate((2, 5, 8, 11)):
        ns = 2 * (2 * k_mod + i // 2) + i % 2
        u = (int(sum(int(c[8 * ns + j]) << j for j in range(8))) % 30 + (n_x // 16) % 30) % 30
        sign = -1 if n_x % 2 and i % 2 else 1
        G[l, k: k + m] = sign * rbar(u, m) * np.exp(2j * np.pi * ((n_x // 2) % 8) * np.arange(m) / 12)
    return G, {"mcs": mcs, "rb0": rb0, "rb": 2 + w, "shared_rb": w, "n_cs": n_cs}


def _factors(x: int) -> list:
    out, p = [], 2
    while x > 1:
        while x % p == 0:
            out.append(p)
            x //= p
        p += 1
    return out


def _m_sequence(taps: tuple) -> np.ndarray:
    x = [0, 0, 0, 0, 1]
    while len(x) < 31:
        x.append(sum(x[len(x) - 5 + t] for t in taps) % 2)
    return 1 - 2 * np.array(x)


def ssss(n_sl: int, form: int = 5) -> np.ndarray:
    """TS 36.211 6.11.2.1 for subframe 5 (form 0: for subframe 0, as modes 1 and 2 send it) with N_ID1 = N mod 168, N_ID2 = N // 168."""
    n1, n2 = n_sl % 168, n_sl // 168
    qp = n1 // 30
    q = (n1 + qp * (qp + 1) // 2) // 30
    mp = n1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    if form == 0:
        m0, m1 = m1, m0
    s, c, z = _m_sequence((0, 2)), _m_sequence((0, 3)), _m_sequence((0, 1, 2, 4))
    n = np.arange(31)
    d = np.zeros(62)
    d[0::2] = s[(n + m1) % 31] * c[(n + n2) % 31]
    d[1::2] = s[(n + m0) % 31] * c[(n + n2 + 3) % 31] * z[(n + m1 % 8) % 31]
    return d


def sync_subframe(rng, n_rb: int, n_sl: int, form: int = 5) -> tuple:
    """Synchronisation signals and broadcast channel on the six middle resource blocks."""
    G = np.zeros((14, 12 * n_rb), dtype=np.complex128)
    k = 6 * n_rb - 36
    n = np.arange(63)
    p = np.delete(np.exp(-1j * np.pi * (26 if n_sl < 168 else 37) * n * (n + 1) / 63), 31) * math.sqrt(72 / 62)
    for l in (1, 2):
        G[l, k + 5: k + 67] = p
    for l in (11, 12):
        G[l, k + 5: k + 67] = ssss(n_sl, form)
    a = np.concatenate([[(3 >> i) & 1 if n_rb == 50 else (5 >> i) & 1 for i in (2, 1, 0)], rng.integers(0, 2, 18), np.zeros(27, dtype=np.int64)]).astype(np.int64)
    z = spread(qpsk((interleave(encode(a, 1008), 7) + c_seq(n_sl, 1008)) % 2), 72)
    for i, l in enumerate((0, 3, 5, 7, 8, 10)):
        G[l, k: k + 72] = z[i]
    r = rbar((n_sl // 16) % 30, 72) * np.exp(2j * np.pi * ((n_sl // 2) % 8) * np.arange(72) / 12)
    for i, l in enumerate((4, 6, 9)):
        G[l, k: k + 72] = -r if n_sl % 2 and i == 1 else r
    return G, {"n_sl": n_sl}


def waveform(G: np.ndarray, nfft: int) -> np.ndarray:
    """TS 36.211 5.6 of a subframe's grid at nfft x 15 kHz; the last symbol stays empty."""
    K = G.shape[1]
    out = []
    for l in range(14):
        cp = (160 if l % 7 == 0 else 144) * nfft // 2048
        t = np.arange(-cp, nfft)
        X = np.zeros(nfft, dtype=np.complex128)
        X[(np.arange(K) - K // 2) % nfft] = G[l]
        y = np.fft.ifft(X) * math.sqrt(nfft)
        out.append(y[t % nfft] * np.exp(1j * np.pi * t / nfft))
    return np.concatenate(out)


def carrier(rng, n_rb: int = 50, sync: bool = False, units: int = 1, n_sf: int = 20, sent: int | None = None) -> tuple:
    """One carrier of n_rb resource blocks for n_sf subframes: `units` senders, each on sub-channels of its own in `sent` subframes; with `sync` a synchronisation subframe also.
    (iq at 15.36 or 30.72 MSps, fs, truth)."""
    nfft = {50: 1024, 100: 2048}[n_rb]
    fs = nfft * SCS
    size, n_sub = POOLS[n_rb][int(rng.integers(0, len(POOLS[n_rb])))]
    units = min(units, n_sub)
    cuts = np.sort(rng.choice(np.arange(1, n_sub), units - 1, replace=False)) if units > 1 else np.zeros(0, np.int64)
    edges = [0, *[int(c) for c in cuts], n_sub]
    L = int(fs * 1e-3)
    x = np.zeros(n_sf * L, dtype=np.complex128)
    blocks, syncs = [], []
    sf_sync = int(rng.integers(0, n_sf)) if sync else -1
    for i in range(units):
        free = edges[i + 1] - edges[i]
        length = int(rng.integers(1, free + 1))
        first = edges[i] + int(rng.integers(0, free - length + 1))
        order = int(rng.choice([2, 4, 6], p=[0.6, 0.3, 0.1]))
        ph = np.exp(2j * np.pi * rng.random())
        f = float(rng.uniform(-300, 300))                       # each unit's own oscillator and motion
        sfs = np.sort(rng.choice([s for s in range(n_sf) if s != sf_sync], sent or int(rng.integers(3, 7)), replace=False))
        for s in sfs:
            G, info = unit_subframe(rng, n_rb, size, n_sub, first, length, order, int(s) % 10)
            y = waveform(G, nfft) * ph * np.exp(2j * np.pi * f * np.arange(L) / fs)
            d = int(rng.integers(2, max(3, nfft // 128)))        # an echo inside the cyclic prefix
            y[d:] += 0.2 * np.exp(2j * np.pi * rng.random()) * y[:-d]
            y[-(nfft + 144 * nfft // 2048):] = 0.0
            x[s * L: (s + 1) * L] += y
            blocks.append(dict(info, t0=float(s) * 1e-3, order=order))
    if sync:
        G, info = sync_subframe(rng, n_rb, int(rng.integers(0, 336)))
        x[sf_sync * L: (sf_sync + 1) * L] += waveform(G, nfft)
        syncs.append(dict(info, t0=sf_sync * 1e-3))
    truth = {"n_rb": n_rb, "subchannel_rb": size, "n_subchannels": n_sub, "blocks": sorted(blocks, key=lambda b: (b["t0"], b["rb0"])), "syncs": syncs}
    return x.astype(np.complex64), fs, truth


class CV2xSynth(Synth):
    """One unit on a 10 MHz carrier: 3 to 6 of 20 subframes, one allocation, no synchronisation signal (it keeps satellite time)."""

    waveform_id = "cv2x_pc5"
    fs = 15.36e6
    fc_hz = CARRIER_HZ
    bw_hz = 9.0e6
    max_f_off_hz = 4000.0                       # the receiver's oscillator at 5.9 GHz
    max_t_off_s = 1e-3
    duration_s = 0.02
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        x, _, truth = carrier(rng)
        return x, truth

    def check(self, truth, d):
        f = d.fields
        return bool(0 < f.get("control_blocks", 0) <= len(truth["blocks"]) and set(f.get("mcs", {})) <= {b["mcs"] for b in truth["blocks"]})


SYNTH = CV2xSynth()
