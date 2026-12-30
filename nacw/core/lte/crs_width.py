"""How wide an LTE carrier is, from its own reference signals: the cell-specific reference signals of antenna port 0 (3GPP TS 36.211 6.10.1) of a cell whose identity and frame timing are known lie on every sixth
subcarrier of the whole carrier, and only of the carrier.

    n_rb = carrier_rb(x, fs, pci, cfo_hz, frame_starts, duplex)      # x: baseband centred on the carrier; 6 when nothing beyond the central six resource blocks is shown

The values are counted from the carrier's centre (r(m') with m' = 110 + j for the j-th from the centre), so one read at one centre serves every bandwidth. The spectrum between two standard bandwidths is a shell, one
part below and one above the centre. In a part, Q = sum z_i conj(z_i+1) over neighbours in frequency of one symbol, z = received x conj(known value): a channel turns little over 90 kHz, so for this cell's carrier the
products add up; for anything else the known values, which are random +-1 +-j, make their phases uniform, |Q|^2 / sum |z_i z_i+1|^2 is about a unit exponential and passes log10 p = -x / ln 10. A width counts
when both parts of every shell up to it pass MAX_LOG10_P; at most 10 parts are looked at. The width widens the band an event states (what of a detector's box the carrier explains). It is no part of a bound.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host
from ..dsp.resample import resample_to
from ..fec.lte_bch import gold_sequence

WIDTHS_RB = (6, 15, 25, 50, 75, 100)
RB_HZ = 180e3
SCS = 15e3
MAX_LOG10_P = -5.0
N_MAX = 110
MIN_PAIRS = 24
DL_SLOTS = {"FDD": tuple(range(20)), "TDD": (0, 1, 10, 11)}         # subframes 0 and 5 are downlink in every TDD configuration


def known(pci: int, ns: int, l: int, half: int) -> tuple[np.ndarray, np.ndarray]:
    """(subcarrier offsets from the centre, values) of port 0 in symbol l (0 or 4) of slot ns, `half` resource blocks to each side of the centre."""
    c = gold_sequence(1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1, 4 * N_MAX)
    j = np.arange(-half, half)
    m = N_MAX + j
    k = 6 * j + ((0 if l == 0 else 3) + pci % 6) % 6
    return np.where(k >= 0, k + 1, k), ((1.0 - 2.0 * c[2 * m]) + 1j * (1.0 - 2.0 * c[2 * m + 1])) / math.sqrt(2.0)


def carrier_rb(x, fs: float, pci: int, cfo_hz: float, frame_starts_s, duplex: str = "FDD", max_rb: int = 100) -> int:
    """The widest standard bandwidth (resource blocks) this cell's reference signals fill. `frame_starts_s`: start of any radio frame of the cell in x, seconds (may be negative)."""
    widths = [n for n in WIDTHS_RB if n <= max_rb and n * RB_HZ <= 0.95 * fs]
    if len(widths) < 2 or not len(frame_starts_s):
        return 6
    n_fft = next(n for n in (256, 512, 1024, 2048) if n * SCS >= widths[-1] * RB_HZ * 1.05)
    y, f2 = resample_to(to_host(x), fs, n_fft * SCS, method="fft")
    y = np.asarray(y)
    unit = f2 / 30.72e6                                             # one Ts in samples
    f0 = float(frame_starts_s[0])
    f0 -= math.ceil(f0 / 0.01) * 0.01                               # the first frame that may begin before the record
    half = widths[-1]
    num, den, pairs = (np.zeros((len(widths), 2), dtype=t) for t in (complex, float, int))
    edges = np.array(widths) * 6
    for f in range(int(math.ceil((len(y) / f2 - f0) / 0.01))):
        for ns in DL_SLOTS[duplex]:
            for l, ts in ((0, 160), (4, 160 + 4 * (2048 + 144))):    # normal cyclic prefix
                a = int(round((f0 + 0.01 * f + 0.0005 * ns) * f2 + (ts - 72) * unit))        # half a prefix early: a turn over frequency that a neighbour's product keeps
                if a < 0 or a + n_fft > len(y):
                    continue
                k, r = known(pci, ns, l, half)
                w = y[a: a + n_fft] * np.exp(-2j * np.pi * cfo_hz / f2 * np.arange(n_fft))
                z = np.fft.fft(w)[k % n_fft] * np.conj(r)
                q, p = z[1:] * np.conj(z[:-1]), np.abs(z[1:]) ** 2 * np.abs(z[:-1]) ** 2
                lo, hi = np.minimum(np.abs(k[1:]), np.abs(k[:-1])), np.maximum(np.abs(k[1:]), np.abs(k[:-1]))
                side = (k[1:] > 0).astype(int)
                for s in range(1, len(widths)):
                    for u in (0, 1):
                        g = (side == u) & (lo >= edges[s - 1]) & (hi <= edges[s] + 1)
                        num[s, u] += q[g].sum()
                        den[s, u] += p[g].sum()
                        pairs[s, u] += int(g.sum())
    best = 6
    for s in range(1, len(widths)):
        x2 = np.abs(num[s]) ** 2 / np.maximum(den[s], 1e-30)
        if pairs[s].min() < MIN_PAIRS or (-x2 / math.log(10)).max() > MAX_LOG10_P:
            break
        best = widths[s]
    return best
