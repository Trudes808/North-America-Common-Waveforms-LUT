"""2-FSK paging receive front end (POCSAG, FLEX) and a sync search against a bank of bit patterns, NumPy or CuPy.

    fe = paging_front_end(iq, fs)
        the legacy paging chain (decode_waveforms.py decode_pocsag / decode_flex) on the batched primitives of
        nacw.core.dsp.fsk: resample to 76.8 kHz (PAGING_FS, a multiple of every POCSAG / FLEX rate), 30 kHz
        channel filter, bursts (2 ms smoothing, >= 80 ms), carrier centring (PSD centroid), 10 kHz filter,
        discriminator; then the legacy DC removal per burst: the midpoint of the 8th and 92nd percentiles of the
        discriminator inside the burst (robust to unbalanced 2-level data, where a median is not). Samples between
        bursts keep their value minus the DC of the burst before them (a FLEX carrier fades but never stops).
    hits = find_sync_bank(bits, bank, max_err, sps, start, end, phase_step, min_sep_sym)
        `fsk.find_sync` for a bank of patterns (polarities, mode codes) in one FFT correlation: windows with at
        most max_err errors inside the segments [start, end), hits of one transmission merged (fewest errors, then
        the middle phase); `whole_record(fe)` gives the record as one segment (what the POCSAG, FLEX and 802.15.4
        verifiers search: near 5-10 dB the burst detector keeps only fragments of the bursts).
    v = soft_at(soft, rows, syms, n)          host copy of n soft values after each (row, symbol), NaN past the ends
    rate = bit_rate_from_crossings(f, fs, sps)  bit rate of an alternating stretch (preamble, bit sync)
Shared by the POCSAG / FLEX verifiers (and, for find_sync_bank, the 802.15.4 one).

Bit slicing: `fsk.phases_soft(fe.f, sps, step)` gives the mid-bit means at the phases 0, step, 2 step, ...; a bit
is `soft > 0` (bit 1 = the higher frequency).
"""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from .correlate import hard_pattern_search
from .fsk import FskFront, _pick, fsk_front_end, hit_table, in_bursts
from .ragged import segment_percentile

PAGING_FS = 76800.0                # 150 / 64 / 32 samples per bit at 512 / 1200 / 2400 bit/s; 48 / 24 at 1600 / 3200 sym/s
PAGING_DC_Q = (8.0, 92.0)          # legacy remove_dc percentiles


def paging_front_end(iq, fs: float) -> FskFront:
    """76.8 kHz discriminator of a paging channel with the per-burst DC removed (see the module docstring)."""
    fe = fsk_front_end(iq, fs, PAGING_FS, pre_cut=30e3, smooth_s=2e-3, min_len_s=0.08, gap_s=0.0, post_cut=10e3,
                       dc="none")
    xp = xp_of(fe.f)
    k = len(fe.start)
    if k == 0:
        return fe
    if xp is np:
        qs = []
        for a, b in zip(fe.start, fe.end):                 # a short host list of bursts
            seg = fe.f[int(a): int(b)]
            qs.append(xp.percentile(seg, list(PAGING_DC_Q)) if int(b) > int(a) else xp.zeros(2))
        q = to_host(xp.stack(qs)).astype(np.float64)
    else:                     # every burst at once with NumPy's percentile arithmetic: one sort, one transfer
        st, en = xp.asarray(fe.start), xp.asarray(fe.end)
        lo, hi = segment_percentile(fe.f.reshape(1, -1).astype(xp.float32), xp.zeros(k, dtype=xp.int64), st, en,
                                    list(PAGING_DC_Q))
        q = to_host(xp.where((en > st)[:, None], xp.stack([lo, hi], axis=1), 0)).astype(np.float64)
    dc = 0.5 * (q[:, 0] + q[:, 1])
    idx = xp.searchsorted(xp.asarray(fe.start), xp.arange(fe.n), side="right") - 1
    dcv = xp.asarray(dc.astype(np.float32))[xp.clip(idx, 0, k - 1)]
    fe.f = (fe.f - dcv).astype(xp.float32)
    fe.dc = dc
    return fe


def whole_record(fe: FskFront) -> tuple[np.ndarray, np.ndarray]:
    """The record as one search segment: the verifiers search every window, not only those inside detected bursts
    (near 5-10 dB the 8 dB burst margin keeps only fragments of the bursts, and a hit outside them would be lost)."""
    return np.zeros(1, dtype=np.int64), np.full(1, int(fe.n), dtype=np.int64)


def find_sync_bank(bits, bank, max_err: int, sps: int, start: np.ndarray, end: np.ndarray, phase_step: int = 1,
                   min_sep_sym: int | None = None) -> list[dict]:
    """Hard-decision search of every pattern of `bank` (K, m) in every phase row of `bits` (P, n_sym): windows
    with at most max_err errors lying inside a burst; hits closer than min_sep_sym symbols (default m) are one
    transmission: the fewest errors, then the middle phase, is kept. Returns host dicts {sample, phase, row, sym,
    n_err, pattern, n_phases_hit} sorted by sample (sample = sym * sps + phase)."""
    xp = xp_of(bits)
    bk = np.atleast_2d(np.asarray(bank, dtype=np.uint8))
    m = bk.shape[1]
    if bits.shape[-1] < m:
        return []
    hit, nerr = hard_pattern_search(bits, xp.asarray(bk), max_err=max_err)       # (P, K, W)
    tab = hit_table(hit, nerr)                                                     # one read, one transfer
    if tab is None:
        return []
    (row, pat, sym), err = tab
    phase = row * int(phase_step)
    sample = sym * int(sps) + phase
    keep = in_bursts(sample, m * int(sps), start, end)
    return merge_bank_hits(row[keep], pat[keep], sym[keep], err[keep], m, sps, phase_step, min_sep_sym)


def merge_bank_hits(row, pat, sym, err, m: int, sps: int, phase_step: int = 1, min_sep_sym: int | None = None) -> list[dict]:
    """The one-hit-per-transmission rule of find_sync_bank on the matching windows of one record (host arrays: phase row,
    pattern, symbol, errors; patterns m bits long)."""
    phase = row * int(phase_step)
    sample = sym * int(sps) + phase
    order = np.argsort(sample, kind="stable")
    sep = (m if min_sep_sym is None else int(min_sep_sym)) * int(sps)
    out: list[dict] = []
    group: list[int] = []

    def flush():
        h = _pick(group, phase, sample, sym, err)
        j = int(np.flatnonzero((sample == h["sample"]) & (err == h["n_err"]))[0])
        h["pattern"] = int(pat[j])
        h["row"] = int(row[j])
        out.append(h)

    for j in order:
        if group and sample[j] - sample[group[0]] >= sep:
            flush()
            group = []
        group.append(int(j))
    if group:
        flush()
    return out


def bit_rate_from_crossings(f_host: np.ndarray, fs: float, sps: float, min_crossings: int = 24) -> float | None:
    """Bit rate of an alternating stretch (preamble, bit sync) of a host discriminator: least-squares slope of the zero
    crossing positions against their bit index (nominal sps samples per bit). None when too few crossings."""
    s = np.sign(np.asarray(f_host, dtype=np.float64))
    x = np.flatnonzero(s[1:] * s[:-1] < 0).astype(np.float64)
    if len(x) < min_crossings:
        return None
    k = np.round((x - x[0]) / sps)
    if len(np.unique(k)) < min_crossings * 2 // 3:
        return None
    A = np.stack([k, np.ones_like(k)], axis=1)
    slope = float(np.linalg.lstsq(A, x, rcond=None)[0][0])
    return fs / slope if slope > 0 else None


def soft_at(soft, rows, syms, n: int):
    """soft[rows[i], syms[i] + j] for j < n (host float64 (len(rows), n)); positions past the end are NaN. One
    device-to-host copy for the whole list."""
    xp = xp_of(soft)
    if len(rows) == 0:
        return np.zeros((0, n))
    P, N = soft.shape
    r = xp.asarray(np.asarray(rows, dtype=np.int64))
    s = xp.asarray(np.asarray(syms, dtype=np.int64))
    idx = s[:, None] + xp.arange(n)[None, :]
    v = soft[r[:, None], xp.clip(idx, 0, N - 1)].astype(xp.float64)
    v = xp.where((idx >= 0) & (idx < N), v, np.nan)
    return to_host(v)
