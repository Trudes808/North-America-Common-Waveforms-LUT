"""Differential QPSK by the phase change over one symbol, many rows at once on NumPy or CuPy: P25 phase 2 outbound (6000 sym/s) and phase 1 from simulcast
sites (4800 sym/s). Moved from stage2_verify/waveforms/p25_phase2_tdma_outbound.py (wave 3E); `sps` is new, the arithmetic is unchanged."""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from .sync import segments_mask


def burst_mask(y, start, end):
    """(1, N) bool: inside a burst of the record y."""
    xp = xp_of(y)
    return segments_mask(xp.asarray(start)[None, :], xp.asarray(end)[None, :], xp.asarray(np.array([len(start)])), int(y.shape[-1]))


def burst_mask_rows(b):
    """(B, N) bool: inside a burst of its row, for a device front end (fsk_rows.FskRows)."""
    cp = xp_of(b.y)
    k = np.diff(b.ranges())
    se = np.zeros((2, b.B, max(int(k.max()), 1)), dtype=np.int64)
    for i in range(b.B):
        se[0, i, : k[i]], se[1, i, : k[i]] = b.bt.start[i], b.bt.end[i]
    se = cp.asarray(se)
    return segments_mask(se[0], se[1], cp.asarray(k), b.N)


def mean_turn(y, n) -> np.ndarray:
    """(B,) rad per sample: the power-weighted mean frequency of every row of y (B, N), its first lag's angle. On CQPSK carriers it lies within 250 Hz of the carrier,
    where the centroid of the spectrum's strongest part (sync.carrier_offset_psd_centroid) is off by up to 800."""
    xp = xp_of(y)
    ok = xp.arange(1, y.shape[1])[None, :] < xp.asarray(np.asarray(n, dtype=np.int64))[:, None]
    z = xp.where(ok, y[:, 1:] * xp.conj(y[:, :-1]), 0).sum(axis=1, dtype=xp.complex128)
    return np.angle(to_host(z))


def soft_symbols(y, n, on, sps: int, near=None):
    """(soft (B, P, S) float32 rad, n_sym (B,), offset (B,) rad per symbol, coherence (B,)) of rows y (B, N) of lengths n; on (B, N) bool: inside a burst. Symbol k
    of phase p is the phase change from sample sps k + p to sps (k + 1) + p, the row's carrier offset removed. The fourth power leaves
    that offset open by multiples of 90 degrees: the one nearest to 0 is taken, or nearest to `near` (B,) rad per symbol (mean_turn)."""
    xp = xp_of(y)
    B, N = y.shape
    n = np.asarray(n, dtype=np.int64)
    ns = np.maximum(n // sps - 2, 0)
    S = max(int(ns.max()), 1)
    if N < (S + 2) * sps:                                    # a record shorter than one symbol period
        y = xp.concatenate([y, xp.zeros((B, (S + 2) * sps - N), dtype=y.dtype)], axis=1)
        on = xp.concatenate([on, xp.zeros((B, (S + 2) * sps - N), dtype=bool)], axis=1)
    Y = y[:, : (S + 1) * sps].reshape(B, S + 1, sps)
    d = Y[:, 1:] * xp.conj(Y[:, :-1])                        # (B, S, P)
    s = xp.arctan2(d.imag, d.real).astype(xp.float32)
    O = on[:, : (S + 1) * sps].reshape(B, S + 1, sps)
    use = O[:, 1:] & O[:, :-1] & (xp.arange(S)[None, :, None] < xp.asarray(ns)[:, None, None])
    c = xp.where(use, xp.cos(4 * s), 0).sum(axis=1, dtype=xp.float64)
    q = xp.where(use, xp.sin(4 * s), 0).sum(axis=1, dtype=xp.float64)
    m = to_host(xp.stack([c, q, use.sum(axis=1).astype(xp.float64)]))
    z = (m[0] + 1j * m[1]) / np.maximum(m[2], 1)
    p = np.abs(z).argmax(axis=1)
    z = z[np.arange(B), p]
    off = np.where(np.abs(z) > 0, np.angle(-z) / 4, 0.0)
    if near is not None:
        off = off + np.pi / 2 * np.round((np.asarray(near, dtype=np.float64) - off) / (np.pi / 2))
    s = s - xp.asarray(off.astype(np.float32))[:, None, None]
    s = xp.where(s > np.pi, s - np.float32(2 * np.pi), xp.where(s < -np.pi, s + np.float32(2 * np.pi), s)).astype(xp.float32)
    return xp.ascontiguousarray(s.transpose(0, 2, 1)), ns, off, np.abs(z)
