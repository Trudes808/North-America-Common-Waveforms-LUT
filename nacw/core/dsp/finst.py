"""Instantaneous-frequency features of a batch: the legacy `finst_features` (stage1_lut.measure), batched.

    fx = finst_features(yt, fst, bw, on)          # yt (B, N) complex, bw (B,), on (B, N) the burst mask
    fx["dev_std"], fx["p90"], fx["p99"]           # (B,) deviation statistics of the smoothed discriminator
    lv = level_histogram(fx, lim)                 # 81-bin histogram of the smoothed discriminator within +-lim
    fx["chirp_rate"], fx["chirp_consistency"]     # (B,) median chirp slope over the bursts, and its consistency
    fx["lines"]                                   # cyclo.Lines: the symbol-rate line of the frequency transitions

Per row, inside every on-run of at least 16 samples (of the first 2^21 on-samples): the discriminator
`angle(y[n + 1] conj(y[n])) fs / 2 pi`, minus the run's median, smoothed by a running mean of
`round(2 fs / bw)` samples with the run's own edge samples repeated (ndimage "nearest" per run). From that:
deviation std and |f| percentiles over all runs; a histogram of discrete levels; the chirp slope of every long run
(median frequency step at strides w, 2w, ... 16w, refined by a 48-bin histogram of the steps near the median, the
stride with the most consistent sign winning); and the spectrum of |d f / dt| (FSK symbol-rate line).

The legacy per-run loops become: one run-length encoding, one global sort for the run medians, a cumulative sum for
every run's running mean, flat arrays of (run, stride) step series for the chirp, and NumPy-exact histograms
(ragged.histogram_bins). Levels are finished on the host from the 81-bin histograms (a handful of peaks per row).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from .cyclo import Lines
from .fm import inst_freq
from .peaks import find_peaks
from .ragged import (bincount_rows, histogram_bins, segment_median_fast, segment_median_sorted, sorted_flat_segments,
                     top_percentiles, uniform_reflect)
from .segments import row_counts, run_labels, runs
from .spectral import find_lines, psd_welch

MAX_ON = 1 << 21
STRIDES = (1, 2, 4, 8, 16)


def smooth_width(fst: float, bw) -> np.ndarray:
    """The legacy smoothing width `max(1, int(round(fst / max(bw, 1) * 2)))` per row (host ints)."""
    return np.array([max(1, int(round(fst / max(float(b), 1.0) * 2))) for b in np.atleast_1d(bw)], dtype=np.int64)


def _run_smooth_exact_np(fic, row, s, L, w):
    """NumPy: ndimage.uniform_filter1d(run, w, mode="nearest") of every run, bit for bit. ndimage keeps a running
    window sum in double (first window summed in order, then `tmp += new - old`) and divides at every output;
    `np.cumsum` accumulates in the same order, so runs padded into 2-D blocks (grouped by width and by length
    class, zeros after the end) and accumulated along the rows give the identical float32 result."""
    B, M = fic.shape
    out = fic.copy()
    if row.shape[0] == 0:
        return out
    wr = w[row]
    cls = np.ceil(np.log2(np.maximum(L, 1))).astype(np.int64)
    for wv in np.unique(wr):
        if wv <= 1:
            continue
        lp, rp = wv // 2, wv - wv // 2 - 1
        for c in np.unique(cls[wr == wv]):
            ids = np.flatnonzero((wr == wv) & (cls == c))
            Lmax = int(L[ids].max())
            E = np.zeros((ids.size, Lmax + wv - 1), dtype=np.float64)
            j = np.arange(Lmax + wv - 1)[None, :]
            src = np.clip(j - lp, 0, L[ids][:, None] - 1)                   # nearest: clamp into the run
            vals = fic[row[ids][:, None], s[ids][:, None] + src]
            E[:] = np.where(j < (L[ids][:, None] + wv - 1), vals, 0.0)
            t0 = np.add.accumulate(E[:, :wv], axis=1)[:, -1]
            T = np.cumsum(np.concatenate([t0[:, None], E[:, wv:] - E[:, :-wv]], axis=1), axis=1)
            sm = (T / wv).astype(np.float32)
            jj = np.arange(sm.shape[1])[None, :]
            m = jj < L[ids][:, None]
            rr = np.broadcast_to(row[ids][:, None], m.shape)[m]
            cc = (s[ids][:, None] + jj)[m]
            out[rr, cc] = sm[m]
    return out


_KSRC = r"""
extern "C" __global__ void run_box(const float* x, const int* lab, const long long* rs, const long long* rl,
                                   const long long* rrow, const long long* w, long long M, long long n, float* y) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int r = lab[t];
    if (r < 0) { y[t] = x[t]; return; }
    long long b = rrow[r];
    long long wr = w[b];
    if (wr <= 1) { y[t] = x[t]; return; }
    long long s = rs[r], L = rl[r];
    long long j = (t - b * M) - s;
    long long lo = j - wr / 2;
    const float* xr = x + b * M + s;
    double acc = 0.0;
    for (long long k = 0; k < wr; k++) {
        long long q = lo + k;
        q = q < 0 ? 0 : (q >= L ? L - 1 : q);
        acc += (double)xr[q];
    }
    y[t] = (float)(acc / (double)wr);
}

extern "C" __global__ void level_hist(const float* x, const unsigned char* use, const float* first, const float* last,
                                      const double* denom, const float* edges, long long M, int nb,
                                      unsigned long long* counts, long long per_block) {
    // one block per (row, chunk): NumPy's histogram bin rule, counts in shared memory, then added to the row
    extern __shared__ unsigned int h[];
    long long b = blockIdx.y;
    long long c0 = (long long)blockIdx.x * per_block;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const float* xr = x + b * M;
    const unsigned char* ur = use + b * M;
    const float* er = edges + b * (nb + 1);
    float f0 = first[b], f1 = last[b];
    double dn = denom[b];
    long long c1 = c0 + per_block < M ? c0 + per_block : M;
    for (long long i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        if (!ur[i]) continue;
        float v = xr[i];
        if (!(v >= f0 && v <= f1)) continue;
        float d = __fsub_rn(v, f0);
        double fi = __dmul_rn(__ddiv_rn((double)d, dn), (double)nb);
        long long k = (long long)fi;
        if (k == nb) k = nb - 1;
        if (k < 0) k = 0;
        if (k > nb - 1) k = nb - 1;
        if (v < er[k]) k -= 1;
        if (k < 0) k = 0;
        if (v >= er[k + 1] && k != nb - 1) k += 1;
        atomicAdd(&h[k], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nb; i += blockDim.x) if (h[i]) atomicAdd(&counts[b * nb + i], (unsigned long long)h[i]);
}
"""
_KMOD = None


def _kmod():
    global _KMOD
    if _KMOD is None:
        import cupy as cp
        _KMOD = cp.RawModule(code=_KSRC, options=("--std=c++14",))
    return _KMOD


def _run_smooth_gpu(fic, row, s, L, lab, w):
    """CuPy: the per-run running mean as one kernel (every output sums its window, clamped to its run, in double)."""
    import cupy as cp
    B, M = fic.shape
    x = cp.ascontiguousarray(fic, dtype=cp.float32)
    lab32 = cp.ascontiguousarray(lab.astype(cp.int32))
    y = cp.empty_like(x)
    n = B * M
    k = _kmod().get_function("run_box")
    k(((n + 255) // 256,), (256,), (x, lab32, cp.ascontiguousarray(s.astype(cp.int64)), cp.ascontiguousarray(L.astype(cp.int64)),
                                    cp.ascontiguousarray(row.astype(cp.int64)), cp.ascontiguousarray(w.astype(cp.int64)),
                                    cp.int64(M), cp.int64(n), y))
    return y


def _run_smooth(fic, row, s, L, lab, w, xp):
    """Per-run running mean of width w[row] with the run's edge samples repeated, on the (B, M) array fic (zero
    outside runs); `lab` the flat run label of every sample (-1 outside). NumPy: bit-exact with ndimage
    (`_run_smooth_exact_np`); CuPy: window sums from one float64 cumulative sum per row."""
    if xp is np:
        return _run_smooth_exact_np(fic, row, s, L, w)
    return _run_smooth_gpu(fic, row, s, L, lab, w)


def _run_smooth_cumsum(fic, row, s, L, lab, w, xp):
    """The first CuPy formulation (window sums from one float64 cumulative sum per row); kept as a reference."""
    B, M = fic.shape
    c = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(fic, axis=1, dtype=xp.float64)], axis=1).reshape(-1)
    flat = xp.nonzero(lab >= 0)[0]
    rid = lab[flat].astype(xp.int64)
    b = row[rid]
    col = flat - b * M
    s_r = s[rid]
    L_r = L[rid]
    wr = w[b]
    j = col - s_r
    lo = j - wr // 2
    hi = lo + wr
    base = b * (M + 1) + s_r
    tot = c[base + xp.clip(hi, 0, L_r)] - c[base + xp.clip(lo, 0, L_r)]
    first = fic.reshape(-1)[b * M + s_r].astype(xp.float64)
    last = fic.reshape(-1)[b * M + s_r + L_r - 1].astype(xp.float64)
    tot = tot + xp.clip(-lo, 0, wr).astype(xp.float64) * first + xp.clip(hi - L_r, 0, wr).astype(xp.float64) * last
    out = fic.copy().reshape(-1)
    sm = (tot / wr).astype(xp.float32)
    out[flat] = xp.where(wr > 1, sm, fic.reshape(-1)[flat])
    return out.reshape(B, M)


def finst_features(yt, fst: float, bw, on, fi=None, max_on: int = MAX_ON, lines: bool = True) -> dict:
    """Instantaneous-frequency statistics of every row (see the module docstring). `bw` (B,) host or device
    values; `on` (B, N) bool, already the legacy fallback (all True when the row has no on-samples). Returns a dict
    of (B,) arrays: measured, dev_std, p90, p99, chirp_rate, chirp_consistency, has_chirp; plus `fsm` (B, N - 1)
    and its mask `inrun` for the level histogram, and `lines` (cyclo.Lines of the transition spectrum)."""
    xp = xp_of(yt)
    if xp is not np:
        return _finst_features_device(yt, fst, bw, on, fi, max_on, lines)
    B, N = yt.shape
    bw_h = np.asarray(to_host(bw), dtype=np.float64).reshape(-1)
    w_h = smooth_width(fst, bw_h)
    w = xp.asarray(w_h)
    n_on = on.sum(axis=1)
    sel = on & (xp.cumsum(on, axis=1) <= max_on)
    rowok = n_on >= 256
    if fi is None:
        fi = inst_freq(yt, fst)                                      # (B, N - 1) float32, angle * (fs / 2 pi)
    M = N - 1
    r = runs(sel)
    keep = ((r.end - r.start) >= 16) & rowok[r.row]
    row, s, e = r.row[keep], r.start[keep], r.end[keep]
    L = e - s - 1                                                    # discriminator samples of the run
    R = int(row.shape[0])
    nruns = xp.bincount(row, minlength=B) if R else xp.zeros(B, dtype=xp.int64)
    measured = rowok & (nruns > 0)
    out = {"measured": measured}
    if R == 0:
        nan = xp.full(B, np.nan)
        out.update({"dev_std": nan, "p90": nan, "p99": nan, "chirp_rate": nan, "chirp_consistency": nan,
                    "has_chirp": xp.zeros(B, dtype=bool), "fsm": None, "inrun": None,
                    "lines": Lines(xp.full((B, 4), np.nan), xp.full((B, 4), np.nan), xp.zeros(B, dtype=xp.int64))})
        return out
    med = segment_median_fast(fi, row, s, s + L)
    lab = run_labels(row, s, s + L, (B, M), xp)
    inr = (lab >= 0).reshape(B, M)
    labc = xp.maximum(lab, 0)
    fic = xp.where(lab >= 0, fi.reshape(-1) - med[labc], xp.float32(0.0)).astype(xp.float32).reshape(B, M)
    fsm = _run_smooth(fic, row, s, L, lab, w, xp)
    # ---- deviation
    nf = inr.sum(axis=1)
    nn = xp.maximum(nf, 1).astype(xp.float64)
    f64 = fsm.astype(xp.float64)
    mean = xp.where(inr, f64, 0.0).sum(axis=1) / nn
    std = xp.sqrt(xp.where(inr, (f64 - mean[:, None]) ** 2, 0.0).sum(axis=1) / nn)
    del f64
    out["p90"], out["p99"] = top_percentiles(xp.abs(fsm), inr, (90, 99))
    out["dev_std"] = std
    out["fsm"], out["inrun"] = fsm, inr
    # ---- chirp slope of the long runs
    out.update(_chirp(fsm, row, s, L, w, fst, B, xp))
    # ---- symbol-rate line of the frequency transitions (legacy d_full)
    if lines:
        both = inr[:, 1:] & inr[:, :-1] & (lab.reshape(B, M)[:, 1:] == lab.reshape(B, M)[:, :-1])
        d = xp.where(both, xp.abs(fic[:, 1:] - fic[:, :-1]), xp.float32(0.0)).astype(xp.float32)
        nz = d > 0
        nnz = nz.sum(axis=1)
        dm = xp.where(nz, d, 0).sum(axis=1, dtype=xp.float64) / xp.maximum(nnz, 1)
        d = xp.where(nz, d - dm[:, None].astype(xp.float32), xp.float32(0.0)).astype(xp.float32)
        f, P = psd_welch(d, fst, db=True)
        fr, sn, ct = find_lines(f, P, xp.maximum(50.0, xp.asarray(bw_h) / 50.0), fst / 2, max_lines=4)
        use = measured & (nnz >= 1024)
        out["lines"] = Lines(fr, sn, xp.where(use, ct, 0))
        out["n_transitions"] = nnz
    return out

@lru_cache(maxsize=1)
def _elementwise():
    import cupy as cp
    centred = cp.ElementwiseKernel("float32 fi, int32 lab, raw float32 med", "float32 y", "y = lab >= 0 ? fi - med[lab] : 0.0f;", "nacw_run_centred")
    step = cp.ElementwiseKernel("raw float32 fic, raw int32 lab, int64 M", "float32 d", """
        const long long b = i / (M - 1), k = i + b;                              // (B, M - 1) differences of a (B, M) array
        d = (lab[k] >= 0 && lab[k] == lab[k + 1]) ? fabsf(fic[k + 1] - fic[k]) : 0.0f;""", "nacw_run_steps")
    level = cp.ElementwiseKernel("float32 d, float32 m", "float32 y", "y = d > 0.0f ? d - m : 0.0f;", "nacw_unmean")
    return centred, step, level


def _finst_features_device(yt, fst: float, bw, on, fi, max_on: int, lines: bool) -> dict:
    """finst_features on CuPy: the same quantities, over the head of the rows that holds their first `max_on` on-samples (`fsm` and `inrun` end there), the
    moments and the transition series each in one kernel (phase 13S)."""
    import cupy as xp
    from .row_gpu import first_columns, row_sums_of
    B, N_all = yt.shape
    bw_h = np.asarray(to_host(bw), dtype=np.float64).reshape(-1)
    w = xp.asarray(smooth_width(fst, bw_h))
    n_on = row_counts(on)
    cut = first_columns(on, max_on)
    N = max(int(cut.max(initial=0)), min(N_all, 1024))
    sel = on[:, :N]
    if not (cut >= N).all():
        sel = sel & (xp.arange(N, dtype=xp.int64)[None, :] < xp.asarray(cut)[:, None])
    rowok = n_on >= 256
    fi = inst_freq(yt[:, :N], fst) if fi is None else xp.ascontiguousarray(fi[:, : N - 1])     # (B, N - 1) float32, angle * (fs / 2 pi)
    M = N - 1
    r = runs(sel)
    del sel
    keep = ((r.end - r.start) >= 16) & rowok[r.row]
    row, s, e = r.row[keep], r.start[keep], r.end[keep]
    L = e - s - 1                                                    # discriminator samples of the run
    R = int(row.shape[0])
    nruns = xp.bincount(row, minlength=B) if R else xp.zeros(B, dtype=xp.int64)
    measured = rowok & (nruns > 0)
    out = {"measured": measured}
    if R == 0:
        nan = xp.full(B, np.nan)
        out.update({"dev_std": nan, "p90": nan, "p99": nan, "chirp_rate": nan, "chirp_consistency": nan,
                    "has_chirp": xp.zeros(B, dtype=bool), "fsm": None, "inrun": None,
                    "lines": Lines(xp.full((B, 4), np.nan), xp.full((B, 4), np.nan), xp.zeros(B, dtype=xp.int64))})
        return out
    centred, step, unmean = _elementwise()
    lab = run_labels(row, s, s + L, (B, M), xp).astype(xp.int32, copy=False)
    med = segment_median_fast(fi, row, s, s + L)
    fic = centred(fi, lab.reshape(B, M), med)
    del fi
    fsm = _run_smooth(fic, row, s, L, lab, w, xp)
    # ---- deviation
    nf, sf = row_sums_of("const bool r = lab[i] >= 0;", ("r ? 1.0 : 0.0", "r ? (double)f[i] : 0.0"), {"f": fsm, "lab": lab}, M, B)
    nn = xp.maximum(nf, 1.0)
    sd, = row_sums_of("const double d = lab[i] >= 0 ? (double)f[i] - m[b] : 0.0;", ("d * d",), {"f": fsm, "lab": lab, "m": sf / nn}, M, B)
    inr = (lab >= 0).reshape(B, M)
    out["p90"], out["p99"] = top_percentiles(xp.abs(fsm), inr, (90, 99))
    out["dev_std"] = xp.sqrt(sd / nn)
    out["fsm"], out["inrun"] = fsm, inr
    # ---- chirp slope of the long runs
    out.update(_chirp(fsm, row, s, L, w, fst, B, xp))
    # ---- symbol-rate line of the frequency transitions (legacy d_full); past the head it is zero, and so is its spectrum
    if lines:
        d = step(fic, lab, xp.int64(M), size=B * (M - 1)).reshape(B, M - 1)
        del fic, lab
        nz, dm = row_sums_of("const bool z = d[i] > 0.0f;", ("z ? 1.0 : 0.0", "z ? (double)d[i] : 0.0"), {"d": d}, M - 1, B)
        nnz = nz.astype(xp.int64)
        d = unmean(d, (dm / xp.maximum(nz, 1.0)).astype(xp.float32)[:, None])
        f, P = psd_welch(d, fst, db=True, length=N_all - 2)
        fr, sn, ct = find_lines(f, P, xp.maximum(50.0, xp.asarray(bw_h) / 50.0), fst / 2, max_lines=4)
        out["lines"] = Lines(fr, sn, xp.where(measured & (nnz >= 1024), ct, 0))
        out["n_transitions"] = nnz
    return out


def _chirp(fsm, row, s, L, w, fst, B, xp) -> dict:
    """Median chirp slope over the long runs of every row and the median sign consistency (legacy loop over
    strides k = 1, 2, 4, 8, 16: break when the run is shorter than 10 strides or gives fewer than 64 steps, skip a
    zero median, refine the median by a 48-bin histogram of the steps within [0.4, 1.6] x median, keep the last
    stride with the highest consistency)."""
    if xp is not np:
        return _chirp_device(fsm, row, s, L, w, fst, B)
    R = int(row.shape[0])
    M = fsm.shape[1]
    wr = w[row]
    cand = L >= 8 * wr + 16
    K = len(STRIDES)
    st = wr[:, None] * xp.asarray(np.array(STRIDES, dtype=np.int64))[None, :]            # (R, K)
    m = (L[:, None] + st - 1) // st
    nd = m - 1
    ok = cand[:, None] & (L[:, None] >= 10 * st) & (nd >= 64)
    ok = xp.cumprod(ok.astype(xp.int8), axis=1).astype(bool)                            # break: a prefix of strides
    nan = xp.full(B, np.nan)
    if not bool(ok.any()):
        return {"chirp_rate": nan, "chirp_consistency": nan, "has_chirp": xp.zeros(B, dtype=bool)}
    rr, kk = xp.nonzero(ok)                                                             # segments, run-major
    S = int(rr.shape[0])
    cnt = nd[rr, kk]
    seg = xp.repeat(xp.arange(S, dtype=xp.int64), cnt)
    offs = xp.cumsum(cnt) - cnt
    j = xp.arange(seg.shape[0], dtype=xp.int64) - offs[seg]
    sts = st[rr, kk][seg]
    rrs = rr[seg]
    base = row[rrs] * M + s[rrs]
    ff = fsm.reshape(-1)
    scale = (fst / st[rr, kk].astype(xp.float64)).astype(xp.float32)
    v = ((ff[base + (j + 1) * sts] - ff[base + j * sts]).astype(xp.float32) * scale[seg]).astype(xp.float32)
    vs, off, ln = sorted_flat_segments(v, seg, S)
    med = segment_median_sorted(vs, off, ln)                                          # float32
    sg_v = xp.sign(v)
    sg_m = xp.sign(med)[seg]
    agree = xp.bincount(seg, weights=(sg_v == sg_m).astype(xp.float64), minlength=S)
    c = agree / cnt.astype(xp.float64)
    med64 = med.astype(xp.float64)
    t04 = (0.4 * med64).astype(xp.float32)[seg]
    t16 = (1.6 * med64).astype(xp.float32)[seg]
    pos = (med > 0)[seg]
    selv = xp.where(pos, (v > t04) & (v < t16), (v < t04) & (v > t16))
    nsel = xp.bincount(seg, weights=selv.astype(xp.float64), minlength=S).astype(xp.int64)
    refine = nsel >= 16
    final = med.copy()
    if bool(refine.any()):
        big = xp.float32(np.inf)
        lo = xp.full(S, big, dtype=xp.float32)
        hi = xp.full(S, -big, dtype=xp.float32)
        xp.minimum.at(lo, seg[selv], v[selv])
        xp.maximum.at(hi, seg[selv], v[selv])
        ri = xp.nonzero(refine)[0]
        lo_h, hi_h = to_host(lo[ri]), to_host(hi[ri])
        eq = lo_h == hi_h
        lo_h = np.where(eq, lo_h - np.float32(0.5), lo_h).astype(np.float32)
        hi_h = np.where(eq, hi_h + np.float32(0.5), hi_h).astype(np.float32)
        edges_h = np.linspace(lo_h, hi_h, 49, dtype=np.float32).T                      # NumPy's float32 linspace
        edges_h = np.ascontiguousarray(edges_h)
        # the refined segments' selected values as padded rows
        sel_seg = seg[selv]
        sel_val = v[selv]
        remap = xp.full(S, -1, dtype=xp.int64)
        remap[ri] = xp.arange(ri.shape[0], dtype=xp.int64)
        keep = remap[sel_seg] >= 0
        rs, rv = remap[sel_seg][keep], sel_val[keep]
        rc = xp.bincount(rs, minlength=ri.shape[0]).astype(xp.int64)
        from .segments import pad_ragged
        X, _ = pad_ragged(rv, rs, rc, None, fill=np.float32(np.inf))
        lo_d, hi_d = xp.asarray(lo_h), xp.asarray(hi_h)
        idx = histogram_bins(X, lo_d, hi_d, xp.asarray(edges_h), 48, denom=(hi_d - lo_d), f32_index=True)
        idx = xp.where(xp.isfinite(X), idx, -1)
        h = bincount_rows(idx, 48)
        hs = uniform_reflect(h, 5)
        im = xp.argmax(hs, axis=1)
        ed = xp.asarray(edges_h)
        e0 = xp.take_along_axis(ed, im[:, None], axis=1)[:, 0]
        e1 = xp.take_along_axis(ed, (im + 1)[:, None], axis=1)[:, 0]
        final[ri] = (xp.float32(0.5) * (e0 + e1)).astype(xp.float32)
    return _best_stride(R, K, rr, kk, c, final, med != 0, row, B, xp)


def _best_stride(Rc, K, rr, kk, c, final, valid, row, B, xp) -> dict:
    """The chirp slope and consistency of every row from those of its (run, stride) step series."""
    # best stride per run: the last k with the highest consistency among valid strides
    best_c = xp.full(Rc, -np.inf)
    best_m = xp.full(Rc, np.nan)
    have = xp.zeros(Rc, dtype=bool)
    tab_c = xp.full((Rc, K), -np.inf)
    tab_m = xp.full((Rc, K), np.nan)
    tab_v = xp.zeros((Rc, K), dtype=bool)
    tab_c[rr, kk] = c
    tab_m[rr, kk] = final.astype(xp.float64)
    tab_v[rr, kk] = valid
    for k in range(K):
        upd = tab_v[:, k] & (tab_c[:, k] >= best_c)
        best_c = xp.where(upd, tab_c[:, k], best_c)
        best_m = xp.where(upd, tab_m[:, k], best_m)
        have |= upd
    from .envelope import _padded_median
    rate, n_r = _padded_median(best_m[have], row[have], B)
    cons, _ = _padded_median(best_c[have], row[have], B)
    return {"chirp_rate": rate, "chirp_consistency": cons, "has_chirp": n_r > 0}


_CHIRP_SRC = r"""
__device__ __forceinline__ long long owner(const long long* first, long long R, long long t) {
    long long lo = 0, hi = R - 1;
    while (lo < hi) { const long long m = (lo + hi + 1) / 2; if (first[m] <= t) lo = m; else hi = m - 1; }
    return lo;
}
__device__ __forceinline__ float value(unsigned long long key) {
    const unsigned int k = (unsigned int)key;
    return __uint_as_float((k >> 31) ? (k & 0x7FFFFFFFu) : ~k);
}
// steps of the smoothed discriminator: f[base + (j + 1) stride] - f[base + j stride], times the rate over the stride; packed for the sort
extern "C" __global__ void chirp_keys(const float* f, const long long* base, const long long* stride, const float* scale, const long long* off, long long S, long long n,
                                      unsigned long long* key) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const long long q = owner(off, S, t), j = t - off[q];
    const float* x = f + base[q];
    const float v = (x[(j + 1) * stride[q]] - x[j * stride[q]]) * scale[q];
    const unsigned int b = __float_as_uint(v);
    key[t] = ((unsigned long long)q << 32) | ((b >> 31) ? ~b : (b | 0x80000000u));
}
__device__ long long below(const unsigned long long* k, long long n, float x, bool or_equal) {     // how many sorted values are < x (<= x)
    long long lo = 0, hi = n;
    while (lo < hi) { const long long m = (lo + hi) / 2; const float v = value(k[m]); if (or_equal ? v <= x : v < x) lo = m + 1; else hi = m; }
    return lo;
}
// of every series: its median, how many steps have the median's sign, and which (sorted) lie strictly between 0.4 and 1.6 times it
extern "C" __global__ void chirp_stats(const unsigned long long* key, const long long* off, const long long* cnt, long long S, float* med, long long* agree, long long* from,
                                       long long* nsel, float* lo, float* hi) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= S) return;
    const unsigned long long* k = key + off[q];
    const long long n = cnt[q];
    const float m = (value(k[(n - 1) / 2]) + value(k[n / 2])) * 0.5f, a = (float)(0.4 * (double)m), b = (float)(1.6 * (double)m);
    med[q] = m;
    agree[q] = m > 0.0f ? n - below(k, n, 0.0f, true) : m < 0.0f ? below(k, n, 0.0f, false) : below(k, n, 0.0f, true) - below(k, n, 0.0f, false);
    const long long i0 = below(k, n, m > 0.0f ? a : b, true), i1 = below(k, n, m > 0.0f ? b : a, false);
    from[q] = i0;
    nsel[q] = i1 > i0 ? i1 - i0 : 0;
    lo[q] = i1 > i0 ? value(k[i0]) : 0.0f;
    hi[q] = i1 > i0 ? value(k[i1 - 1]) : 0.0f;
}
// np.histogram(values, 48) in its float32 index arithmetic, with its two corrections by the edges
extern "C" __global__ void chirp_hist(const unsigned long long* key, const long long* at, const long long* cnt, const long long* first, long long S, long long piece,
                                      const float* lo, const float* hi, const float* edges, unsigned int* counts) {
    __shared__ unsigned int h[48];
    const long long t = blockIdx.x, q = owner(first, S, t), c0 = (t - first[q]) * piece, c1 = c0 + piece < cnt[q] ? c0 + piece : cnt[q];
    if (threadIdx.x < 48) h[threadIdx.x] = 0;
    __syncthreads();
    const unsigned long long* k = key + at[q];
    const float* e = edges + q * 49;
    const float l = lo[q], g = hi[q], w = __fsub_rn(g, l);
    for (long long i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float v = value(k[i]);
        if (!(v >= l && v <= g)) continue;
        long long b = (long long)__fmul_rn(__fdiv_rn(__fsub_rn(v, l), w), 48.0f);
        if (b > 47) b = 47;
        if (b < 0) b = 0;
        if (v < e[b]) b = b > 0 ? b - 1 : 0;
        if (v >= e[b + 1] && b != 47) b++;
        atomicAdd(&h[b], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 48 && h[threadIdx.x]) atomicAdd(&counts[q * 48 + threadIdx.x], h[threadIdx.x]);
}
"""


@lru_cache(maxsize=1)
def _chirp_module():
    import cupy as cp
    return cp.RawModule(code=_CHIRP_SRC, options=("--std=c++17",))


def _chirp_device(fsm, row, s, L, w, fst, B) -> dict:
    """_chirp on CuPy (phase 13S): which runs and strides are looked at, the smoothed histograms and the choice of the stride are small tables, done on the host; the
    device makes the step series, sorts them once and reads everything else off the sorted values. Host arrays."""
    import cupy as cp
    row, s, L, w = (to_host(v) for v in (row, s, L, w))
    R, M, K = int(row.shape[0]), fsm.shape[1], len(STRIDES)
    wr = w[row]
    st = wr[:, None] * np.array(STRIDES, dtype=np.int64)[None, :]
    nd = (L[:, None] + st - 1) // st - 1
    ok = (L >= 8 * wr + 16)[:, None] & (L[:, None] >= 10 * st) & (nd >= 64)
    ok = np.cumprod(ok.astype(np.int8), axis=1).astype(bool)                            # break: a prefix of strides
    if not ok.any():
        nan = np.full(B, np.nan)
        return {"chirp_rate": nan, "chirp_consistency": nan, "has_chirp": np.zeros(B, dtype=bool)}
    rr, kk = np.nonzero(ok)                                                             # series, run-major
    S, cnt, stride = int(rr.shape[0]), nd[rr, kk], st[rr, kk]
    end = np.cumsum(cnt)
    n = int(end[-1])
    off, scale = end - cnt, (fst / stride.astype(np.float64)).astype(np.float32)
    mod = _chirp_module()
    key = cp.empty(n, dtype=cp.uint64)
    d_off, d_cnt = cp.asarray(off), cp.asarray(cnt)
    mod.get_function("chirp_keys")(((n + 255) // 256,), (256,), (cp.ascontiguousarray(fsm), cp.asarray(row[rr] * M + s[rr]), cp.asarray(stride), cp.asarray(scale), d_off,
                                                                 np.int64(S), np.int64(n), key))
    key = cp.sort(key)
    out = [cp.empty(S, dtype=t) for t in (cp.float32, cp.int64, cp.int64, cp.int64, cp.float32, cp.float32)]
    mod.get_function("chirp_stats")(((S + 63) // 64,), (64,), (key, d_off, d_cnt, np.int64(S), *out))
    med, agree, at, nsel, lo, hi = (to_host(v) for v in out)
    final = med.copy()
    ri = np.flatnonzero(nsel >= 16)
    if ri.size:
        lo, hi, nsel = lo[ri], hi[ri], nsel[ri]
        eq = lo == hi
        lo, hi = np.where(eq, lo - np.float32(0.5), lo).astype(np.float32), np.where(eq, hi + np.float32(0.5), hi).astype(np.float32)
        edges = np.ascontiguousarray(np.linspace(lo, hi, 49, dtype=np.float32).T)       # NumPy's float32 linspace
        piece = 1 << 14
        parts = (nsel + piece - 1) // piece
        first = np.cumsum(parts) - parts
        h = cp.zeros((ri.size, 48), dtype=cp.uint32)
        mod.get_function("chirp_hist")((int(parts.sum()),), (256,), (key, cp.asarray(off[ri] + at[ri]), cp.asarray(nsel), cp.asarray(first), np.int64(ri.size),
                                                                     np.int64(piece), cp.asarray(lo), cp.asarray(hi), cp.asarray(edges), h))
        im = np.argmax(uniform_reflect(to_host(h).astype(np.int64), 5), axis=1)
        k = np.arange(ri.size)
        final[ri] = (np.float32(0.5) * (edges[k, im] + edges[k, im + 1])).astype(np.float32)
    return _best_stride(R, K, rr, kk, agree / cnt.astype(np.float64), final, med != 0, row, B, np)


def level_histogram(fsm, inrun, lim_h):
    """The legacy discrete-level histogram of every row: `np.histogram(fsm[|fsm| <= lim], 81, (-lim, lim))`
    (lim per row, host floats), smoothed by `uniform_filter1d(.., 3)`, and its peaks with prominence >= 0.08 x max
    and distance 4. Returns host arrays `(edges (B, 82) float32, peaks (B, 81) bool)`."""
    xp = xp_of(fsm)
    B = fsm.shape[0]
    lim_h = np.asarray(lim_h, dtype=np.float64)
    edges_h = np.stack([np.linspace(-L, L, 82, dtype=np.float32) for L in lim_h])
    lim32 = xp.asarray(lim_h.astype(np.float32))
    first = xp.asarray((-lim_h).astype(np.float32))
    if xp is not np:                                  # one pass: bins and block-local counts in one kernel
        import cupy as cp
        x = cp.ascontiguousarray(fsm, dtype=cp.float32)
        use = cp.ascontiguousarray((inrun & (cp.abs(fsm) <= lim32[:, None])).astype(cp.uint8))
        M = x.shape[1]
        h = cp.zeros((B, 81), dtype=cp.uint64)
        per = 1 << 16
        k = _kmod().get_function("level_hist")
        k(((M + per - 1) // per, B), (256,), (x, use, first, lim32, cp.asarray(lim_h - (-lim_h)), cp.asarray(edges_h),
                                             cp.int64(M), np.int32(81), h, cp.int64(per)), shared_mem=81 * 4)
        h = h.astype(cp.int64)
    else:
        X = xp.where(inrun & (xp.abs(fsm) <= lim32[:, None]), fsm, xp.float32(np.inf))
        idx = histogram_bins(X, first, lim32, xp.asarray(edges_h), 81, denom=xp.asarray(lim_h - (-lim_h)))
        idx = xp.where(xp.isfinite(X), idx, -1)
        h = bincount_rows(idx, 81)
    hs = uniform_reflect(h, 3)
    pmin = (xp.float32(0.08) * hs.max(axis=1)).astype(xp.float32)
    pk = find_peaks(hs.astype(xp.float64), prominence=pmin.astype(xp.float64), distance=4)
    return edges_h, to_host(pk)


def levels_row(edges: np.ndarray, peaks: np.ndarray) -> dict:
    """n_levels, level_spacing_hz and dev_levels_hz of one row (legacy rounding)."""
    pk = np.flatnonzero(peaks)
    out = {"n_levels": int(len(pk))}
    if len(pk) >= 2:
        centers = np.sort(0.5 * (edges[pk] + edges[pk + 1]))
        out["level_spacing_hz"] = round(float(np.median(np.diff(centers))), 1)
        out["dev_levels_hz"] = round(float(0.5 * (centers[-1] - centers[0])), 1)
    return out
