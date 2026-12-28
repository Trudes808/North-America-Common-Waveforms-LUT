"""Reference transmitter of an LTE licensed-assisted carrier (frame structure type 3, band 46): bursts of a 20 MHz downlink with no broadcast channel, in memory only.

Frames come from lte_downlink's grid (CRS, PSS / SSS, random QPSK); what frame structure type 3 changes (3GPP TS 36.211 V19.3.0): no PBCH (6.6: its places carry
data here), a burst starts at a slot boundary and its last subframe is whole or as long as a DwPTS (4.3), PSS / SSS only in subframes 0 and 5 of which at least 12
symbols are sent (6.11.1.2, 6.11.2.2), and a discovery signal of 12 symbols in any subframe, whose CRS and SSS are numbered as subframe 0's or 5's (6.10.1.1, 6.11A).
"""
from __future__ import annotations

import math
import sys

import numpy as np

from ...core import registry
from ._base import Synth

FS, NFFT, CP = 30.72e6, 2048, (160, 144)
SF = 30720                                         # samples of a subframe
DWPTS = (3, 6, 9, 10, 11, 12)                      # TS 36.211 Table 4.2-1, normal cyclic prefix
DRS_SYMBOLS = 12


def _lte():
    """The lte_downlink test transmitter's module (frame grid, reference and synchronisation signals, OFDM modulator)."""
    return sys.modules[type(registry.synth("lte_downlink")).__module__]


def symbol_starts() -> np.ndarray:
    """First sample (cyclic prefix included) of the 14 symbols of a subframe, and its end."""
    n = [CP[0] if s % 7 == 0 else CP[1] for s in range(14)]
    return np.concatenate([[0], np.cumsum(np.array(n) + NFFT)])


def frame_grid(pci: int, n_rb: int, ports: int, rng) -> np.ndarray:
    """One radio frame (ports, 140, 12 n_rb) with data where the broadcast block of an ordinary carrier would be."""
    G = _lte().lte_dl_frame_grid(pci, n_rb, ports, 0, _lte().lte_mib_bits(n_rb, 0, 0, 0), rng)
    ls, ks = _lte().pbch_re(pci)
    c0 = 6 * n_rb - 36
    G[:, 7 + ls, c0 + ks] = 0
    G[0, 7 + ls, c0 + ks] = (rng.choice([-1, 1], len(ks)) + 1j * rng.choice([-1, 1], len(ks))) / math.sqrt(2)
    return G


def discovery_grid(pci: int, n_rb: int, ports: int, half: int) -> np.ndarray:
    """The discovery signal alone, (ports, 14, 12 n_rb): the reference and synchronisation signals of subframe 0 or 5 over 12 symbols, no data."""
    G = np.zeros((ports, 14, 12 * n_rb), dtype=np.complex128)
    for p in range(ports):
        for s in (0, 4, 7, 11):
            ns, l = 10 * half + s // 7, s % 7
            G[p, s, 6 * np.arange(2 * n_rb) + (_lte().crs_v(p, ns, l) + pci % 6) % 6] = _lte()._crs_full(pci, ns, l, n_rb)
    c = 6 * n_rb - 31
    G[0, 6, c: c + 62] = _lte().lte_pss_freq(pci % 3)
    G[0, 5, c: c + 62] = _lte().lte_sss_freq(pci // 3, pci % 3, 5 * half)
    return G


class LteLaaSynth(Synth):
    """A 20 MHz licensed-assisted carrier with 1 or 2 CRS ports, a random identity and raster offset (up to two 100 kHz steps), each port through its own static channel
    (a gain and a weak echo inside the prefix): bursts of 1 to 10 ms with gaps of 1 to 8 ms, whole or partial first and last subframes, and a discovery signal by
    itself in one of the gaps. The SNR is a burst's over the occupied 18 MHz."""

    waveform_id = "lte_laa_b46"
    fs = FS
    fc_hz = 5180e6
    bw_hz = 18e6
    max_f_off_hz = 13e3               # 2.5 parts in a million
    max_t_off_s = 1e-3
    duration_s = 0.045
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0
    overlaps = ("lte_downlink", "lte_m")      # an LTE cell with a broadcast channel is one still: only the band tells them apart (tests/test_wf_lte_laa_b46.py)

    def schedule(self, rng, n_sf: int):
        """[(first symbol, end symbol, discovery?)] in symbols from the frame's start: one burst over a subframe 0 or 5 at least, and one discovery signal alone."""
        out, sf = [], int(rng.integers(0, 3))
        while sf < n_sf - 1:
            n = min(int(rng.integers(1, 11)), n_sf - sf)
            first = 14 * sf + (7 if n > 1 and rng.random() < 0.3 else 0)
            end = 14 * (sf + n) - (14 - int(rng.choice(DWPTS)) if n > 1 and rng.random() < 0.4 else 0)
            out.append((first, end, False))
            sf += n + int(rng.integers(1, 9))
            if len(out) == 1 and sf < n_sf - 1:
                out.append((14 * sf, 14 * sf + DRS_SYMBOLS, True))
                sf += 1 + int(rng.integers(1, 4))
        return out

    def frames(self, rng, n_rb: int = 100, sched=None, pci=None):
        pci = int(rng.integers(0, 504)) if pci is None else int(pci)
        ports = int(rng.choice([1, 2]))
        n_sf = int(round(self.duration_s * 1e3))
        sched = self.schedule(rng, n_sf) if sched is None else sched
        nf = -(-n_sf // 10)
        G = np.concatenate([frame_grid(pci, n_rb, ports, rng) for _ in range(nf)], axis=1)
        on = np.zeros(140 * nf, dtype=bool)
        for a, b, drs in sched:
            on[a: b] = True
            if drs:
                G[:, a: a + 14] = discovery_grid(pci, n_rb, ports, (a // 14) % 10 // 5)
        G[:, ~on] = 0
        pss = [s for s in range(14 * n_sf) if s % 70 == 6]
        for s in pss:                                                       # subframes 0 and 5 of fewer than 12 symbols: no synchronisation signals
            a = s - 6
            if on[a: a + 14].sum() < 12 and on[s]:
                c = 6 * n_rb - 31
                G[0, s - 1: s + 1, c: c + 62] = (rng.choice([-1, 1], (2, 62)) + 1j * rng.choice([-1, 1], (2, 62))) / math.sqrt(2)
        sig = _lte().lte_dl_ofdm(G, NFFT, CP)[:, : n_sf * SF]
        x = np.zeros(sig.shape[1], dtype=np.complex128)
        for p in range(ports):
            d, g = int(rng.integers(1, 16)), float(rng.uniform(0.5, 1.0)) * np.exp(2j * np.pi * rng.random())
            x += g * sig[p]
            x[d:] += g * 0.2 * np.exp(2j * np.pi * rng.random()) * sig[p][:-d]
        edge = symbol_starts()
        at = lambda s: (s // 14) * SF + int(edge[s % 14])                     # noqa: E731
        keep = np.zeros(len(x), dtype=bool)
        for a, b, _ in sched:
            keep[at(a): at(b)] = True
        x[~keep] = 0
        off = 100e3 * int(rng.integers(-2, 3))
        x = x * np.exp(2j * np.pi * off * np.arange(len(x)) / FS)
        x = (x / math.sqrt(np.mean(np.abs(x[keep]) ** 2))).astype(np.complex64)
        return x, {"pci": pci, "n_rb": n_rb, "ports": ports, "raster_offset_hz": off, "bursts": [(at(a) / FS, at(b) / FS) for a, b, _ in sched]}

    def check(self, truth, d):
        return d.fields.get("pci") == truth["pci"]


SYNTH = LteLaaSynth()
