"""Symbol-rate line spectra of a batch: the legacy `rate_lines` and the frequency-transition line of
`finst_features`, batched.

    r = rate_spectra(y, fs, bw, on=mask)                   # |y|^2, y^2, y^4 line spectra and their lines
    r["abs2"].freq, r["sq"].snr_db, r["quad"].count        # (B, k) / (B,), from spectral.find_lines
    r["sq_spacing_hz"]                                     # (B,) NaN when fewer than two lines
    f = finst_rate_spectrum(yt, fst, bw, on=mask_t)        # |d f_inst / dt| line (the FSK symbol rate)
    rate_row(r, i), r["finst"] ...                         # the legacy dict of row i

Lines of the |y|^2 spectrum sit at the symbol rate of linear modulations; y^2 and y^4 show lines at 2 f_c +- h Rs
(CPM / FSK) and 4 f_c (QPSK); the spectrum of |d f_inst / dt| inside the on-segments carries the symbol rate of
FSK. `on` gates the samples (zeros outside), as the legacy code does for bursty emissions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import flat, per_row, unflat
from .segments import runs, segment_median
from .spectral import find_lines, psd_welch

_FINST_MAX = 1 << 21          # legacy cap on the on-samples analysed


@dataclass
class Lines:
    freq: object      # (..., k) Hz, NaN padded
    snr_db: object    # (..., k)
    count: object     # (...,)
    f: object = None  # the spectrum's frequency axis
    P_db: object = None   # the spectrum (..., F) in dB (kept for callers that look further)

    def row(self, i, ndigits: int = 1) -> list[list[float]]:
        fr, sn, ct = to_host(self.freq), to_host(self.snr_db), to_host(self.count).reshape(-1)
        fr = fr.reshape(-1, fr.shape[-1])[i]
        sn = sn.reshape(-1, sn.shape[-1])[i]
        return [[float(fr[k]), float(round(float(sn[k]), ndigits))] for k in range(int(ct[i]))]


def _lines(z, fs, fmin, fmax, max_lines, keep_spectrum, **kw):
    f, P = psd_welch(z, fs, db=True)
    fr, sn, ct = find_lines(f, P, fmin, fmax, max_lines=max_lines, **kw)
    return Lines(fr, sn, ct, f if keep_spectrum else None, P if keep_spectrum else None)


def rate_spectra(y, fs: float, bw=None, on=None, which=("abs2", "sq", "quad"), keep_spectra: bool = False) -> dict:
    """The legacy `rate_lines` on every row of `(..., N)` complex y: lines of |y|^2 (mean removed, one-sided,
    above max(50 Hz, bw / 50), 4 lines), y^2 (two-sided, 6 lines) and y^4 (two-sided, 4 lines), plus the spacing
    of the two strongest y^2 / y^4 lines. `bw` may be per row (None: the |y|^2 search starts at 50 Hz). Rows
    shorter than 4096 samples are not measured."""
    xp = xp_of(y)
    y2, bshape = flat(y)
    B, N = y2.shape
    out = {"measured": unflat(xp.full(B, N >= 4096), bshape)}
    if N < 4096:
        return out
    fmin = xp.maximum(50.0, per_row(0.0 if bw is None else bw, B, xp) / 50.0)
    fmax = fs / 2
    yy = y2.astype(xp.complex64) if on is None else xp.where(on.reshape(B, N), y2, 0).astype(xp.complex64)
    if "abs2" in which:
        z1 = (xp.abs(yy) ** 2).astype(xp.float32)
        z1 = z1 - z1.mean(axis=1, keepdims=True, dtype=xp.float64).astype(xp.float32)
        out["abs2"] = _lines(z1, fs, fmin, fmax, 4, keep_spectra)
    z2 = (yy * yy).astype(xp.complex64)
    if "sq" in which:
        out["sq"] = _lines(z2, fs, 0.0, fmax, 6, keep_spectra)
    if "quad" in which:
        out["quad"] = _lines((z2 * z2).astype(xp.complex64), fs, 0.0, fmax, 4, keep_spectra)
    for key, name in (("sq", "sq_spacing_hz"), ("quad", "quad_spacing_hz")):
        if key in out:
            L = out[key]
            sp = xp.abs(L.freq[:, 0] - L.freq[:, 1]) if L.freq.shape[1] >= 2 else xp.full(B, np.nan)
            out[name] = xp.where(L.count >= 2, sp, np.nan)
    for k, v in list(out.items()):
        if isinstance(v, Lines):
            out[k] = Lines(unflat(v.freq, bshape), unflat(v.snr_db, bshape), unflat(v.count, bshape), v.f,
                           None if v.P_db is None else unflat(v.P_db, bshape))
        elif k.endswith("spacing_hz"):
            out[k] = unflat(v, bshape)
    return out


def rate_row(r: dict, i) -> dict:
    """The legacy rate_lines dict of row i."""
    if not bool(to_host(r["measured"]).reshape(-1)[i]):
        return {"measured": False}
    out = {"measured": True}
    for k in ("abs2", "sq", "quad"):
        if k in r:
            out[k] = r[k].row(i)
    for k in ("sq_spacing_hz", "quad_spacing_hz"):
        if k in r:
            v = float(to_host(r[k]).reshape(-1)[i])
            if np.isfinite(v):
                out[k] = round(v, 1)
    return out


def finst_transitions(yt, fst: float, on=None):
    """The legacy `finst_features` frequency-transition series `d_full` of every row of `(..., N)` yt, length
    N - 2: |diff(f_inst - median)| inside every on-run of at least 16 samples (the first 2^21 on-samples), 0
    elsewhere. Returns `(d (..., N - 2) float32, measured (...,) bool)`; a row is measured when it has at least
    256 on-samples (all samples count as on when `on` is None or empty)."""
    xp = xp_of(yt)
    y2, bshape = flat(yt)
    B, N = y2.shape
    sel = xp.ones((B, N), dtype=bool) if on is None else on.reshape(B, N).astype(bool)
    sel = xp.where(sel.any(axis=1, keepdims=True), sel, True)
    measured = sel.sum(axis=1) >= 256
    sel &= xp.cumsum(sel, axis=1) <= _FINST_MAX
    r = runs(sel)
    keep = (r.end - r.start) >= 16
    row, s, e = r.row[keep], r.start[keep], r.end[keep]
    scale = xp.float32(fst / (2 * np.pi))
    fi = xp.angle(y2[:, 1:] * xp.conj(y2[:, :-1])).astype(xp.float32) * scale     # fi[k]: samples k, k + 1
    # per-run median of fi over the run's own pairs [s, e - 1)
    med = segment_median(fi, row, s, e - 1)
    from .segments import run_labels
    lab = run_labels(row, s, e - 1, (B, N - 1), xp).reshape(B, N - 1)
    inrun = lab >= 0
    medf = xp.where(inrun, med[xp.maximum(lab, 0)] if med.shape[0] else 0, 0).astype(xp.float32)
    fic = xp.where(inrun, fi - medf, 0).astype(xp.float32)
    dd = xp.abs(fic[:, 1:] - fic[:, :-1])
    # d[i] valid where pairs i and i + 1 are both in the same run: i in [s, e - 3]
    both = inrun[:, 1:] & inrun[:, :-1] & (lab[:, 1:] == lab[:, :-1])
    d = xp.where(both, dd, 0).astype(xp.float32)
    return unflat(d, bshape), unflat(measured & (d.shape[-1] > 0), bshape)


def finst_rate_spectrum(yt, fst: float, bw=None, on=None, keep_spectrum: bool = False) -> Lines:
    """The legacy `finst_lines`: lines of the spectrum of the mean-removed frequency-transition series
    (`finst_transitions`) above max(50 Hz, bw / 50), when at least 1024 transitions are non-zero; count 0
    otherwise."""
    xp = xp_of(yt)
    d, measured = finst_transitions(yt, fst, on)
    d2, bshape = flat(d)
    B = d2.shape[0]
    nz = d2 > 0
    nnz = nz.sum(axis=1)
    mean = xp.where(nz, d2, 0).sum(axis=1, dtype=xp.float64) / xp.maximum(nnz, 1)
    d2 = xp.where(nz, d2 - mean[:, None].astype(xp.float32), 0).astype(xp.float32)
    use = measured.reshape(-1) & (nnz >= 1024)
    L = _lines(d2, fst, xp.maximum(50.0, per_row(0.0 if bw is None else bw, B, xp) / 50.0), fst / 2, 4, keep_spectrum)
    cnt = xp.where(use, L.count, 0)
    return Lines(unflat(L.freq, bshape), unflat(L.snr_db, bshape), unflat(cnt, bshape), L.f,
                 None if L.P_db is None else unflat(L.P_db, bshape))
