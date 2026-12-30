"""The Galileo E1 open service (E1-B data, E1-C pilot, 1575.42 MHz): its codes, their acquisition, the pilot that is followed and the check of the I/NAV pages.

Galileo Open Service Signal-In-Space Interface Control Document, issue 2.2 (November 2025): 2.3.3 with Table 10 and Eq. 11, 12 (carrier, sub-carriers), Annex C.7 and C.8 (primary codes: the
document's own attachments, in nacw/core/galileo_e1.json), Table 22 (secondary code CS25), 3.6.1 (code n belongs to satellite n, 1 to 36), 4.1.4 (rate 1/2 code, interleaver), 4.3.2 (pages), 5.1.9.4 (CRC).

Both components carry 4092 chips in 4 ms, each chip a square wave of one period (BOC(1,1); the 1/11 of the power in the six times faster one lies outside the band used). A data symbol lasts
one code period; the pilot is turned over by a secondary code of 25. The acquisition is that of ca_code with a Family of 4 ms and 16384 lines.

NumPy or CuPy, whichever owns the array."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..backend import to_host, xp_of
from ..fec.viterbi_batch import viterbi_batch
from . import ca_code as ca
from ._util import fft_of
from .resample import mix, resample_to

CHIPS, PER, CODE_MS, CHIP_HZ = 4092, 16384, 4, 1.023e6
RATE = PER / (CODE_MS * 1e-3)
SVIDS = tuple(range(1, 37))
CS25 = np.array([int(c) for c in f"{0x380AD90:028b}"[:25]], np.int8)
SYNC = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0], np.int8)                        # 4.3.2.1
PART, CRC_POLY, CRC_BITS = 250, 0x1864CFB, 24                                   # symbols a page part; (1 + X) P(X)


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads((Path(__file__).parent.parent / "galileo_e1.json").read_text())


@lru_cache(maxsize=None)
def chips(svid: int, part: str = "E1C") -> np.ndarray:
    """The 4092 chips (0 / 1) of a primary code; part E1B or E1C."""
    return np.unpackbits(np.frombuffer(bytes.fromhex("0" + _table()[part][svid - 1]), np.uint8))[4:].astype(np.int8)


@lru_cache(maxsize=8)
def _spectra_host(ids: tuple, part: str) -> np.ndarray:
    """(P, 16384) lines 250 Hz apart of each code with its BOC(1,1) chips, chip 0 as +1, unit energy."""
    k = np.fft.fftfreq(PER, 1 / PER)
    u = k / CHIPS                                                                # frequency times chip length
    c = np.fft.fft(1.0 - 2.0 * np.array([chips(p, part) for p in ids]), axis=1)[:, k.astype(int) % CHIPS]
    c = c * np.sinc(u / 2) * np.exp(-0.5j * np.pi * u) * (1 - np.exp(-1j * np.pi * u))
    c[:, PER // 2] = 0
    return (c / np.sqrt((np.abs(c) ** 2).sum(axis=1, keepdims=True))).astype(np.complex64)


def spectra(ids, xp, part: str = "E1C"):
    if xp is np:
        return _spectra_host(tuple(ids), part)
    from ._util import device_const
    return device_const(("galileo_code", part, tuple(ids)), lambda: _spectra_host(tuple(ids), part))


FAMILY = ca.Family(spectra, per=PER, ms=CODE_MS)


def to_rate(iq, fs: float, ms: int, start: int = 0):
    """`ms` milliseconds (a multiple of 4) of iq from sample `start` on at about RATE: (samples, the rate they really have)."""
    n = int(round(ms * 1e-3 * fs))
    return resample_to(iq[start: start + n], fs, RATE, n_out=ms // CODE_MS * PER)


# ------------------------------------------------------------------------------------------------ following the pilot
def follow(iq, fs: float, svid: int, doppler_hz: float, phase: float, seconds: float) -> dict:
    """{symbols: E1-B, one a code period, real, 0 as +; doppler_hz; cn0_dbhz: of the pilot; pilot: share of the pilot's power that is one line once the secondary code is taken off; at: start of
    symbol 0 in s}. In pieces of a second: the secondary code (25 places) and the carrier left over (one line, +-125 Hz) are found together in the first; the pilot's phase over 100 ms
    turns the data, so that their polarity is known: the data stand against the pilot (Eq. 12)."""
    xp, F = xp_of(iq), fft_of(iq)
    C = xp.conj(xp.concatenate([spectra((svid,), xp, "E1C"), spectra((svid,), xp, "E1B")]))
    k = xp.asarray(np.fft.fftfreq(PER, 1 / PER), dtype=xp.float32)
    tau, f, turn, place = phase / RATE, float(doppler_hz), 0.0, None
    t0, T = tau, CODE_MS * 1e-3
    total = int((min(seconds, len(iq) / fs) - tau) * 1e3 - 0.01) // CODE_MS * CODE_MS
    taps = np.arange(-6, 7) * 0.05                                              # in chips: the acquisition's grid is a quarter of one, and the peak only a third of one wide
    lead = xp.exp(2j * np.pi * 250.0 * k[:, None] * xp.asarray(taps / CHIP_HZ, dtype=xp.float32)[None, :]).astype(xp.complex64)
    out, dop, zs, done = [], [], [], 0
    while total - done >= 200:
        ms = 1000 if total - done >= 1500 else total - done
        n = ms // CODE_MS
        a = max(int(round((done * 1e-3 + tau) * fs)), 0)                          # every block is one code period: the next one may be turned over
        lag = a / fs - done * 1e-3
        y, r = to_rate(iq, fs, ms, a)
        m = np.arange(n)
        for again in range(2 if place is None else 1):                          # the first piece twice: with the carrier and the code where they were found
            slip = f / ca.L1_HZ + (RATE / r - 1.0)
            Y = F.fft(mix(y, -f, r).reshape(n, PER), axis=-1)
            at = (tau - lag) - slip * (m + 0.5) * T
            Y = Y * xp.exp(2j * np.pi * 250.0 * (xp.asarray(at, dtype=xp.float64)[:, None] * k[None, :])).astype(xp.complex64)
            z = to_host((Y * C[0]) @ lead)                                      # the pilot, early to late
            e = np.mean(np.abs(z) ** 2, axis=0)
            i = int(np.clip(e.argmax(), 1, len(taps) - 2))
            late = (taps[i] + 0.05 * float(np.clip(0.5 * (e[i + 1] - e[i - 1]) / max(2 * e[i] - e[i + 1] - e[i - 1], 1e-30), -1, 1))) / CHIP_HZ
            N = 1 << int(math.ceil(math.log2(8 * n)))
            w = np.fft.fftfreq(N, T)
            tries = range(25) if place is None else (place,)
            zi = z[:, i if place is None else len(taps) // 2]
            q = np.abs(np.fft.fft(np.stack([zi * (1.0 - 2.0 * CS25[(m + o) % 25]) for o in tries]), N, axis=1)) ** 2
            if place is not None:
                q[:, np.abs(w) > 12.0] = 0
            o, j = np.unravel_index(int(q.argmax()), q.shape)
            df = float(w[j])
            if place is None:
                place, share = int(o), float(q.max() / (n * np.sum(np.abs(zi) ** 2) + 1e-30))
                f, tau = f + df, tau + late
                t0 = tau
        t = (m + 0.5) * T
        spin = np.exp(-2j * np.pi * (df * t + turn))
        p = z[:, len(taps) // 2] * (1.0 - 2.0 * CS25[(m + place) % 25]) * spin
        b = to_host((Y * C[1]).sum(axis=1)) * spin
        out.append(b)
        zs.append(p)
        turn = (turn + (f + df) * n * T) % 1.0
        tau += float(np.clip(late, -0.1 / CHIP_HZ, 0.1 / CHIP_HZ)) - (f + df) / ca.L1_HZ * n * T
        f += df
        place = (place + n) % 25
        dop.append(f)
        done += ms
    if not out:
        return {"symbols": np.zeros(0), "doppler_hz": doppler_hz, "cn0_dbhz": 0.0, "pilot": 0.0, "at": t0}
    p, b = np.concatenate(zs), np.concatenate(out)
    u = np.convolve(p, np.ones(25), mode="same")
    u = np.conj(u) / np.maximum(np.abs(u), 1e-30)
    s, v = p * u, b * u
    amp, noise = max(float(np.mean(s.real)), 1e-12), float(np.mean(s.imag ** 2))
    return {"symbols": -v.real / amp, "doppler_hz": float(np.mean(dop)), "cn0_dbhz": 10 * math.log10(amp ** 2 / max(2 * noise, 1e-30) / T), "pilot": share, "at": t0}


# ------------------------------------------------------------------------------------------------ pages
def crc_ok(bits: np.ndarray) -> np.ndarray:
    """(..., n) bits with their 24 check bits behind them: the remainder is zero (5.1.9.4)."""
    b = np.array(bits, np.int8, copy=True)
    g = np.array([int(c) for c in f"{CRC_POLY:b}"], np.int8)
    for i in range(b.shape[-1] - CRC_BITS):
        b[..., i: i + 25] ^= b[..., i: i + 1] & g
    return ~b[..., -CRC_BITS:].any(axis=-1)


def decode_part(soft: np.ndarray) -> np.ndarray:
    """(..., 240) received symbols (0 as +) -> (..., 114) bits: the interleaver written by columns of 30, read by rows of 8 (Table 27), the second branch turned over (Fig. 13), Viterbi with the tail."""
    s = np.asarray(soft, np.float32).reshape(-1, 8, 30).transpose(0, 2, 1).reshape(-1, 240).copy()
    s[:, 1::2] *= -1
    got = viterbi_batch(s, 120, end=np.full(len(s), 120), K=7, gens=(0o171, 0o133))[0]
    return got.astype(np.int8)[:, :114].reshape(*np.shape(soft)[:-1], 114)


def pages_of(symbols: np.ndarray) -> dict:
    """The whole nominal pages in the symbols: {at: symbol a page part begins at, sync: the least number of its ten sync symbols that agree on average, parts, pages: [(220 bits, passed, live)]}.
    The place is the one of the 250 where the sync patterns agree best; the CRC has no say in it. A page is an even part and the odd one behind it, told by their first bit. `live`:
    the bits say something (zeros satisfy every CRC)."""
    s = np.asarray(symbols, float)
    n = len(s) - PART + 1
    if n < 1:
        return {"at": 0, "sync": 0.0, "parts": 0, "pages": []}
    m = np.correlate(np.clip(s, -1.5, 1.5), 1.0 - 2.0 * SYNC, mode="valid")
    p = int(np.argmax([m[i: n: PART].sum() if i < n else -99.0 for i in range(PART)]))      # (summed: ten symbols of data look like one pattern in 1024 places, like two in a million)
    starts = list(range(p, n, PART))
    bits = decode_part(np.stack([s[i + 10: i + 250] for i in starts]))
    out = []
    for a, b in zip(bits, bits[1:]):
        if a[0] == 0 and b[0] == 1 and a[1] == 0 and b[1] == 0:
            w = np.concatenate([a, b[:106]])                                # the 196 bits the CRC is over, and its 24
            data = np.concatenate([a[2:], b[2:82]])
            out.append((w, bool(crc_ok(w)), 10 <= int(data.sum()) <= len(data) - 10 and int((data[1:] ^ data[:-1]).sum()) >= 10))
    agree = float(np.mean([((s[i: i + 10] < 0) == SYNC).sum() for i in starts]))
    return {"at": p, "sync": agree, "parts": len(starts), "pages": out}


def pages_together(per: list[list]) -> dict:
    """The CRCs of all satellites' pages judged together, strongest satellite first: 24 bits a page that passes, less the choice of which, less the 500 places a page may begin at for every
    satellite (the sync pattern finds the place, so this is more than is owed) and the choice of how many satellites. A page of the same content counts once, whichever satellite sends it."""
    seen, K, N, best = set(), 0, 0, {"bits": 0.0, "passed": 0, "read": 0, "satellites": 0}
    for j, rows in enumerate(per, 1):
        for b, ok, live in rows:
            if live and b.tobytes() not in seen:
                seen.add(b.tobytes())
                N, K = N + 1, K + ok
        if K:
            ways = (math.lgamma(N + 1) - math.lgamma(K + 1) - math.lgamma(N - K + 1)) / math.log(2)
            bits = CRC_BITS * K - ways - j * math.log2(2 * PART) - math.log2(len(per))
            if bits > best["bits"] or not best["read"]:
                best = {"bits": max(bits, 0.0), "passed": K, "read": N, "satellites": j}
    return best
