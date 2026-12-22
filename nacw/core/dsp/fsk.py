"""The receive front end of the FSK / OOK burst waveforms, on NumPy or CuPy, and the sync search after it.

Every burst-mode verifier (BLE, DECT, UAT, POCSAG, FLEX, P25, DMR, ERT) starts the same way the legacy decoders
did, now with the batched primitives so the band can stay on the GPU:

    fe = fsk_front_end(iq, fs, fs_out=8e6, pre_cut=1.1e6, smooth_s=4e-6, min_len_s=40e-6, gap_s=2e-6, post_cut=0.75e6)
        resample to the waveform's canonical rate (polyphase, the legacy ratio)
        -> channel low-pass -> bursts against the quiet floor -> carrier offset from the PSD centroid of the bursts
        -> tight low-pass -> frequency discriminator -> per-burst DC removed (median of the burst)
    soft = phases_soft(fe.f, sps)                          # (sps / step, n_sym) mid-symbol means, every phase
    hits = find_sync(soft > 0, pattern, max_err, fe, sps)  # distinct sync positions inside bursts (host list)

`FskFront.start / end` (host int64) are the bursts; `n_windows(...)` counts the windows a search looked at, for
the false-alarm bound of the verifier. The discriminator `f` stays on the backend of the input.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from .bursts import find_segments
from .correlate import hard_pattern_search
from .filters import fir_filter, lowpass_taps
from .fm import inst_freq
from .resample import resample_to
from .segments import run_labels, segment_median
from .sync import center, segments_mask, slice_all_phases


def lowpass(y, fs: float, cutoff: float, taps: int = 97):
    """The legacy decoder channel filter (`firwin(taps, cutoff)`, 'same' convolution) on any backend; a cutoff at or
    above 0.48 fs returns y unchanged."""
    if cutoff >= 0.48 * fs:
        return y
    xp = xp_of(y)
    h = lowpass_taps(taps, cutoff, fs, xp=xp)
    return fir_filter(y, h, mode="same").astype(y.dtype)


@dataclass
class FskFront:
    y: object                     # complex baseband at fs after the tight filter (backend of the input)
    fs: float
    f: object                     # discriminator output (Hz), per-burst DC removed (0 outside bursts)
    start: np.ndarray             # bursts [start, end) in samples at fs (host)
    end: np.ndarray
    f_off: float                  # carrier offset removed (Hz)
    dc: np.ndarray = field(default_factory=lambda: np.zeros(0))     # per-burst DC removed (Hz, host)
    whole: bool = False           # no burst structure: the whole record is one segment

    @property
    def n(self) -> int:
        return int(self.f.shape[-1])


def fsk_front_end(y, fs_in: float, fs_out: float, pre_cut: float, smooth_s: float, min_len_s: float, gap_s: float = 0.0,
                  post_cut: float | None = None, margin_db: float = 8.0, dc: str = "median", envelope: bool = False,
                  max_segments: int | None = None) -> FskFront:
    """The legacy decoder chain (resample, lowpass, find_bursts, center, lowpass, inst_freq, remove_dc) on any
    backend. dc="median" subtracts each burst's median frequency (the carrier offset of that burst's transmitter);
    dc="none" keeps the discriminator as it is. envelope=True returns |y| in `f` instead (OOK waveforms)."""
    xp = xp_of(y)
    yr, fs = resample_to(y, fs_in, fs_out, method="poly")
    yr = lowpass(yr, fs, pre_cut)
    st, en, cnt = find_segments(yr, fs, smooth_s, min_len_s, margin_db=margin_db, gap_s=gap_s, max_segments=max_segments)
    n = int(yr.shape[-1])
    on = segments_mask(st[None, :], en[None, :], xp.asarray(cnt).reshape(1), n)[0]
    yr, off = center(yr, fs, on=on)
    if post_cut is not None:
        yr = lowpass(yr, fs, post_cut)
    K = int(st.shape[-1])                      # the segment table in one transfer (it was three)
    se = to_host(xp.concatenate([xp.asarray(cnt).reshape(1).astype(xp.int64), st.reshape(-1).astype(xp.int64),
                                 en.reshape(-1).astype(xp.int64)]))
    k = int(se[0])
    start = se[1: 1 + K][:k].astype(np.int64)
    end = se[1 + K:][:k].astype(np.int64)
    whole = k == 1 and start[0] == 0 and end[0] == n
    if envelope:
        f = xp.abs(yr).astype(xp.float32)
        return FskFront(yr, fs, f, start, end, float(to_host(off)), np.zeros(k), whole)
    f = inst_freq(yr, fs, same_length=True)
    dcv = np.zeros(k)
    if dc == "median" and k:
        row = xp.zeros(k, dtype=xp.int64)
        s_x, e_x = xp.asarray(start), xp.asarray(end)
        med = segment_median(f[None, :], row, s_x, e_x)
        lab = run_labels(row, s_x, e_x, (1, n), xp)
        f = xp.where(lab >= 0, f - med[xp.maximum(lab, 0)], 0).astype(xp.float32)
        om = to_host(xp.concatenate([xp.asarray(off, dtype=xp.float64).reshape(1), med.astype(xp.float64)]))
        return FskFront(yr, fs, f, start, end, float(om[0]), om[1:].astype(np.float64), whole)   # one transfer
    return FskFront(yr, fs, f, start, end, float(to_host(off)), dcv, whole)


def phases_soft(f, sps: int, step: int = 1):
    """Mid-symbol means of f at the phases 0, step, ... < sps: (n_phases, n_sym), n_sym = (N - sps) // sps."""
    return slice_all_phases(f, int(sps), step=int(step))


def in_bursts(pos_samples: np.ndarray, length_samples: int, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """True where the window [pos, pos + length) lies inside one burst (host arrays)."""
    if len(start) == 0:
        return np.zeros(len(pos_samples), dtype=bool)
    i = np.searchsorted(start, pos_samples, side="right") - 1
    ok = i >= 0
    i = np.maximum(i, 0)
    return ok & (pos_samples + length_samples <= end[i])


def n_windows(start: np.ndarray, end: np.ndarray, sps: int, n_phases: int, length_sym: int) -> int:
    """Number of (phase, position) windows of length_sym symbols that fit inside the bursts: the search size of a
    sync search restricted to bursts."""
    per = np.maximum((end - start) // int(sps) - int(length_sym) + 1, 0)
    return int(per.sum()) * int(n_phases)


def find_sync(bits, pattern, max_err: int, sps: int, start: np.ndarray, end: np.ndarray, phase_step: int = 1,
              min_sep_sym: int | None = None) -> list[dict]:
    """Hard-decision sync search over every phase row of `bits` (n_phases, n_sym) (backend arrays): windows with at
    most max_err errors that lie inside a burst; hits of one transmission (within min_sep_sym symbols, default the
    pattern length) are merged, the fewest errors (then the middle phase) kept. Returns host dicts
    {sample, phase, sym, n_err} sorted by sample, where sample = sym * sps + phase."""
    xp = xp_of(bits)
    pat = np.asarray(pattern, dtype=np.uint8)
    m = len(pat)
    hit, nerr = hard_pattern_search(bits, xp.asarray(pat), max_err=max_err)
    tab = hit_table(hit, nerr)
    if tab is None:
        return []
    (ph_h, sym_h), err_h = tab
    phase = ph_h * int(phase_step)
    sample = sym_h * int(sps) + phase
    keep = in_bursts(sample, m * int(sps), start, end)
    return merge_hits(phase[keep], sample[keep], sym_h[keep], err_h[keep], (m if min_sep_sym is None else int(min_sep_sym)) * int(sps))


def merge_hits(phase, sample, sym, err, sep: int) -> list[dict]:
    """The one-hit-per-transmission rule of find_sync on the matching windows of one record (host arrays): windows within
    `sep` samples of a group's first are one transmission; the fewest errors (then the middle phase) kept."""
    order = np.argsort(sample, kind="stable")
    out: list[dict] = []
    group: list[int] = []
    for j in order:
        if group and sample[j] - sample[group[0]] >= sep:
            out.append(_pick(group, phase, sample, sym, err))
            group = []
        group.append(int(j))
    if group:
        out.append(_pick(group, phase, sample, sym, err))
    return out


def hit_table(hit, nerr):
    """The True entries of a hit array and their error counts, on the host: `((index arrays, one per axis), err)`
    int64 in row-major order (as `xp.nonzero`), or None when there is none. On CuPy one read (the count) and one
    transfer of the packed (2, H) table (it was one transfer per index array and one for the errors)."""
    xp = xp_of(hit)
    flat = xp.nonzero(hit.reshape(-1))[0]
    if int(flat.shape[0]) == 0:
        return None
    tab = to_host(xp.stack([flat.astype(xp.int64), nerr.reshape(-1)[flat].astype(xp.int64)]))
    return np.unravel_index(tab[0], hit.shape), tab[1]


def _pick(group, phase, sample, sym, err) -> dict:
    g = np.asarray(group)
    best = g[err[g] == err[g].min()]
    j = int(best[len(best) // 2])
    return {"sample": int(sample[j]), "phase": int(phase[j]), "sym": int(sym[j]), "n_err": int(err[j]), "n_phases_hit": len(g)}
