"""LTE-M (eMTC) on the downlink of an LTE cell: the PBCH repetition of TS 36.211 6.6.4 and the narrowband count.

    r = pbch_repetition(x, fs, frame_starts, pci, cfo_hz)   # x at 1.92 MSps (the LTE verifier's front end)

A cell that serves coverage-enhanced BL/CE devices may be "configured with repetition of the physical broadcast
channel" (TS 36.211 V19.3.0 6.6.4, local text): every PBCH symbol of slot 1 of subframe 0 (the 72 central
subcarriers, core REs and the CRS of those symbols) is copied to further symbols. Frame structure type 1, normal CP,
Table 6.6.4-1 (frame offset i, slot n_s', symbol l'):
    l = 0: (1, 18, 3), (1, 19, 0), (1, 19, 4), (0, 0, 4)
    l = 1: (1, 18, 4), (1, 19, 1), (1, 19, 5), (0, 1, 4)
    l = 2: (1, 18, 5), (1, 19, 2), (1, 19, 6), (0, 1, 5)
    l = 3: (1, 18, 6), (1, 19, 3), (0, 0, 3), (0, 1, 6)
(i = 1: in the previous radio frame), not applicable with 6 RB. LTE has no per-symbol phase reset, so an original and
its copy see the same channel: the test is a coherent correlation of the two symbols' central subcarriers.

Statistic: for every (original, copy) pair m inside the record, over the 48 central subcarriers that carry no CRS of
ports 0-3 in either symbol (k mod 3 != PCI mod 3), a_m the original's values, b_m the copy's: F = sum_m |<a_m, b_m>|^2 /
|a_m|^2 / sum_m |b_m|^2. Given the originals, under noise (b_m i.i.d. circular Gaussian of one variance) F is the
energy of b in M orthonormal directions of a 48 M-dimensional space: Beta(M, 47 M) exactly, so log10 p =
log10 P(Beta(M, 47 M) > F). A cell without repetition has independent PDSCH / PDCCH data (or nothing) in the copy
positions. Narrowbands: N_NB = floor(N_RB / 6) (TS 36.211 6.2.7).
"""
from __future__ import annotations

import math

import numpy as np

from ..nr.ssb import log10_beta_tail

FS_LTE = 1.92e6
N_FFT = 128
SLOT = 960
FRAME = 19200
CP0, CP = 10, 9
REPETITION_FDD = {0: ((1, 18, 3), (1, 19, 0), (1, 19, 4), (0, 0, 4)),
                  1: ((1, 18, 4), (1, 19, 1), (1, 19, 5), (0, 1, 4)),
                  2: ((1, 18, 5), (1, 19, 2), (1, 19, 6), (0, 1, 5)),
                  3: ((1, 18, 6), (1, 19, 3), (0, 0, 3), (0, 1, 6))}
CONTROL_MAX_LOG10 = -3.0           # four places without a copy pass this once in 250 records by chance
CONTROL_SLOTS = (4, 6, 8, 14)      # the copies' places moved by so many slots: none holds a copy (they lie in slots 18, 19, 0 and 1)
SC72 = np.concatenate([np.arange(-36, 0), np.arange(1, 37)])       # FFT bins of the 72 central subcarriers (DC skipped)
BACKOFF = 2


def symbol_start(ns: int, l: int) -> int:
    """Useful-part start (1.92 MSps samples from the frame start) of symbol l of slot ns, normal CP."""
    return SLOT * ns + CP0 + (N_FFT + CP) * l


def narrowbands(n_rb: int | None) -> int | None:
    return None if not n_rb else int(n_rb) // 6


def _fft72(x, starts, cfo: float, fs: float):
    """The 72 central subcarriers of the windows at `starts` (x NumPy or CuPy; complex128 as the host computes it)."""
    from ..backend import xp_of
    xp = xp_of(x)
    st = xp.asarray(np.asarray(starts, dtype=np.int64) - BACKOFF)
    idx = st[:, None] + xp.arange(N_FFT)[None, :]
    w = x[idx] * xp.exp(-2j * np.pi * cfo * idx / fs)
    return xp.fft.fft(w, axis=1)[:, xp.asarray(SC72 % N_FFT)]


def repetition_beyond_chance(x, fs: float, frame_starts, pci: int, cfo_hz: float) -> dict:
    """pbch_repetition, and `control_log10_p`: the strongest of the same statistic at CONTROL_SLOTS, where nothing is repeated. In a cell on the air two symbols can be alike
    without a copy (a line in the band, a neighbour's cell): then every place gives a small p and the statistic says nothing (phase 19L: a cell whose MIB schedules no SIB1-BR
    gave 10^-7 to 10^-20 at the copies' places and 10^-4 to 10^-24 elsewhere). `beyond_log10_p` is what the copies' places give beyond the others, 0 when those are below
    CONTROL_MAX_LOG10 themselves."""
    out = pbch_repetition(x, fs, frame_starts, pci, cfo_hz)
    out["control_log10_p"] = min((pbch_repetition(x, fs, frame_starts, pci, cfo_hz, k)["log10_p"] for k in CONTROL_SLOTS), default=0.0) if out["log10_p"] <= -2.0 else 0.0
    out["beyond_log10_p"] = 0.0 if out["control_log10_p"] <= CONTROL_MAX_LOG10 else min(0.0, out["log10_p"] - out["control_log10_p"])
    return out


def pbch_repetition(x, fs: float, frame_starts, pci: int, cfo_hz: float, moved: int = 0) -> dict:
    """The PBCH-repetition statistic of one FDD cell over every frame of the record (x at 1.92 MSps, NumPy or CuPy:
    phase 8F2, on the device the statistic and the median correlation come back in one read). `moved`: the copies' places moved by so many slots."""
    keep = (np.arange(72) % 3) != (int(pci) % 3)
    orig, dest = [], []
    n = len(x)
    for f0 in frame_starts:
        for l, copies in REPETITION_FDD.items():
            o = f0 + symbol_start(1, l)
            for i, ns, lp in copies:
                dpos = f0 - i * FRAME + symbol_start((ns + moved) % 20, lp)
                if min(o, dpos) - BACKOFF >= 0 and max(o, dpos) + N_FFT <= n:
                    orig.append(o)
                    dest.append(dpos)
    M = len(orig)
    out = {"pairs": M, "stat": 0.0, "log10_p": 0.0, "corr": None}
    if M == 0:
        return out
    from ..backend import to_host, xp_of
    xp = xp_of(x)
    if xp is not np:
        kd = xp.asarray(np.flatnonzero(keep))
        A = _fft72(x, orig, cfo_hz, fs)[:, kd]
        B = _fft72(x, dest, cfo_hz, fs)[:, kd]
        ea = xp.maximum((xp.abs(A) ** 2).sum(axis=1), 1e-30)
        num = xp.abs((B * xp.conj(A)).sum(axis=1)) ** 2 / ea
        eb = (xp.abs(B) ** 2).sum()
        h = to_host(xp.stack([num.sum(), eb, xp.median(num / xp.maximum((xp.abs(B) ** 2).sum(axis=1), 1e-30))]))
        F = float(h[0] / h[1]) if h[1] > 0 else 0.0
        L = int(keep.sum())
        out.update({"stat": F, "log10_p": log10_beta_tail(M, (L - 1) * M, F), "corr": round(float(h[2]), 3)})
        return out
    A = _fft72(x, orig, cfo_hz, fs)[:, keep]
    B = _fft72(x, dest, cfo_hz, fs)[:, keep]
    ea = np.maximum((np.abs(A) ** 2).sum(axis=1), 1e-30)
    num = np.abs((B * np.conj(A)).sum(axis=1)) ** 2 / ea
    eb = float((np.abs(B) ** 2).sum())
    F = float(num.sum() / eb) if eb > 0 else 0.0
    L = int(keep.sum())
    out.update({"stat": F, "log10_p": log10_beta_tail(M, (L - 1) * M, F),
                "corr": round(float(np.median(num / np.maximum((np.abs(B) ** 2).sum(axis=1), 1e-30))), 3)})
    return out


__all__ = ["REPETITION_FDD", "symbol_start", "narrowbands", "pbch_repetition", "repetition_beyond_chance"]
