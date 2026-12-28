"""The GLONASS L1 standard-precision signal (L1OF): its code, its channels, the acquisition on them and the navigation strings' check.

GLONASS Interface Control Document, L1 / L2, edition 5.1 (2008): 3.3.1.1 (carriers), 3.3.2.1 (ranging code), 3.3.2.2 (data, meander, time mark), 4.3.3 (string), 4.7 with Table 4.13 (check).

One code for every satellite: 511 chips of a 9-stage register at 511 kchip/s, 1 ms. The satellites differ in carrier, 1602 MHz + k x 562.5 kHz, k = -7 to +6; two on opposite sides of the
Earth share one. Each channel is cut out and searched with the acquisition of ca_code (Family), which carries the statistic, its tail and what keeps other signals out.

A string is 2 s: 85 bits of 20 ms, each sent as two halves of 10 ms of which the second is turned over (the 100 Hz meander), then the time mark, 30 known elements of 10 ms. The bits are sent
in relative code (an element says whether the bit changes), so a polarity that is open costs nothing. Eight of the 85 bits are a Hamming check over all.

NumPy or CuPy, whichever owns the array."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import ca_code as ca
from .resample import mix, resample_to

F0_HZ, STEP_HZ, CHANNELS = 1602.0e6, 562.5e3, tuple(range(-7, 7))
CHIP_HZ, CHIPS = 511e3, 511
CENTRE_HZ = F0_HZ - 0.5 * STEP_HZ                                 # the middle of the 14 carriers
ELEMENT_MS, STRING, DATA_BITS, CHECK_BITS = 10, 200, 85, 8        # elements of 10 ms in a string
MARK = np.array([int(c) for c in "111110001101110101000010010110"], np.int8)                                         # 3.3.2.2
MARK_MIN = 27                                                     # elements of a time mark that must agree


def _span(*parts) -> tuple:
    return tuple(i for p in parts for i in (range(p[0], p[1] + 1) if isinstance(p, tuple) else (p,)))


CHECKS = ((1, _span(9, 10, 12, 13, 15, 17, 19, 20, 22, 24, 26, 28, 30, 32, 34, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63, 65, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84)),
          (2, _span(9, 11, 12, 14, 15, 18, 19, 21, 22, 25, 26, 29, 30, 33, 34, 36, 37, 40, 41, 44, 45, 48, 49, 52, 53, 56, 57, 60, 61, 64, 65, 67, 68, 71, 72, 75, 76, 79, 80, 83, 84)),
          (3, _span((10, 12), (16, 19), (23, 26), (31, 34), (38, 41), (46, 49), (54, 57), (62, 65), (69, 72), (77, 80), 85)),
          (4, _span((13, 19), (27, 34), (42, 49), (58, 65), (73, 80))), (5, _span((20, 34), (50, 65), (81, 85))), (6, _span((35, 65))), (7, _span((66, 85))))          # Table 4.13: C1 to C7


@lru_cache(maxsize=1)
def chips() -> np.ndarray:
    """The 511 chips (0 / 1): 1 + X^5 + X^9 from all ones, taken at stage 7 (3.3.2.1)."""
    r, out = [1] * 9, []
    for _ in range(CHIPS):
        out.append(r[6])
        r = [r[4] ^ r[8]] + r[:8]
    return np.array(out, np.int8)


@lru_cache(maxsize=1)
def _spectrum_host() -> np.ndarray:
    """(1, 2048) lines of the code within its main lobe, unit energy (the neighbours' carriers lie beyond)."""
    k = np.fft.fftfreq(ca.PER_MS, 1 / ca.PER_MS)
    c = np.fft.fft(1.0 - 2.0 * chips())[k.astype(int) % CHIPS] * np.sinc(k / CHIPS) * np.exp(-1j * np.pi * k / CHIPS)
    c[np.abs(k) >= CHIPS] = 0
    return (c / np.sqrt((np.abs(c) ** 2).sum()))[None].astype(np.complex64)


def _spectra(ids, xp):
    if xp is np:
        return np.repeat(_spectrum_host(), len(ids), axis=0)
    from ._util import device_const
    return xp.repeat(device_const(("glonass_code",), _spectrum_host), len(ids), axis=0)


FAMILY = ca.Family(_spectra, carrier=F0_HZ, alone=True)


def carrier(k: int) -> float:
    return F0_HZ + k * STEP_HZ


def cutter(k: int, fc: float):
    """ca_code.to_rate for channel k of a band centred on fc: the channel at 0 Hz, its phase that of the whole recording."""
    f = carrier(k) - fc

    def cut(iq, fs, ms, start=0):
        n = int(round(ms * 1e-3 * fs))
        return resample_to(mix(iq[start: start + n], -f, fs, n0=start), fs, ca.RATE, n_out=ms * ca.PER_MS)
    return cut


def held(fs: float, fc: float) -> tuple[int, ...]:
    """The channels whose main lobe lies in the band."""
    return tuple(k for k in CHANNELS if abs(carrier(k) - fc) + CHIP_HZ <= 0.5 * fs)


# ------------------------------------------------------------------------------------------------ strings
def string_checks(b: np.ndarray) -> np.ndarray:
    """The eight checks (True: agrees) of strings (..., 85), first bit sent (number 85) first. Only a string that needs no correction passes."""
    v = np.asarray(b, np.int8)[..., ::-1]                          # v[..., i - 1] is bit number i
    own = [v[..., q - 1] ^ (v[..., np.array(of) - 1].sum(axis=-1) & 1).astype(np.int8) for q, of in CHECKS]
    return np.stack([*own, (v.sum(axis=-1) & 1).astype(np.int8)], axis=-1) == 0


def strings_of(e: np.ndarray) -> dict:
    """The whole strings in the elements e (0 / 1, 10 ms each, polarity open): {at: element a string begins at, marks: time marks that agree (MARK_MIN of 30), strings: [(bits, passed, live)]}.
    The place is the one of the 200 where the time marks agree best; the check has no say in it. A string is read only with its own mark. Its halves must be opposite in 80 of the 85 bits.
    `live`: the data say something: not constant, not alternating (zeros satisfy every check)."""
    e = np.asarray(e, np.int8)
    n = len(e) - len(MARK) + 1
    if n < STRING // 2:
        return {"at": 0, "marks": 0, "strings": []}
    m = np.abs(np.correlate(1.0 - 2.0 * e, 1.0 - 2.0 * MARK, mode="valid"))          # 30: all agree, in either polarity
    p = int(np.argmax([m[i::STRING].mean() if i < n else 0.0 for i in range(STRING)]))
    marks = [i for i in range(p, n, STRING) if m[i] >= 2 * MARK_MIN - len(MARK)]
    out = []
    for i in marks:
        if i < 2 * DATA_BITS:
            continue
        h = e[i - 2 * DATA_BITS: i].reshape(DATA_BITS, 2)
        if int((h[:, 0] ^ h[:, 1]).sum()) < DATA_BITS - 5:
            continue
        t = h[:, 0]
        b = np.concatenate([[0], t[1:] ^ t[:-1]]).astype(np.int8)                     # the first is the idle one, 0
        turns = int((b[2:77] ^ b[1:76]).sum())                                        # over the 76 bits that are not check bits
        out.append((b, bool(string_checks(b).all()), 8 <= turns <= 68 and 6 <= int(b[1:77].sum()) <= 70))
    return {"at": (p - 2 * DATA_BITS) % STRING, "marks": len(marks), "strings": out}


def strings_together(per: list[list]) -> dict:
    """The checks of all satellites' strings judged together, strongest satellite first: K of the N strings of the first j satellites pass, by chance C(N, K) 2^-8K. Paid for: j, and the 200 places
    a string may begin at, once and one bit more for every further satellite (the time mark finds the place and the check has no say in it, so this is more than is owed). A string of
    the same content counts once, whichever satellite sends it: the almanac is the same from all of them."""
    seen, K, N, best = set(), 0, 0, {"bits": 0.0, "passed": 0, "read": 0, "satellites": 0}
    for j, rows in enumerate(per, 1):
        for b, ok, live in rows:
            if live and b.tobytes() not in seen:
                seen.add(b.tobytes())
                N, K = N + 1, K + ok
        if K:
            ways = (math.lgamma(N + 1) - math.lgamma(K + 1) - math.lgamma(N - K + 1)) / math.log(2)
            bits = CHECK_BITS * K - ways - math.log2(STRING) - (j - 1) - math.log2(len(per))
            if bits > best["bits"] or not best["read"]:
                best = {"bits": max(bits, 0.0), "passed": K, "read": N, "satellites": j}
    return best
