"""The FSK / OOK burst front end and the sync search over many rows at once, on the device (phase 8F5/6).

`fsk.fsk_front_end`, `fsk.phases_soft`, `fsk.find_sync` and `paging_fe` take one record; they are the reference and what the
host runs. This module does the same steps for a batch of rows of DIFFERENT lengths in one pass on CuPy, for the
waveforms that are short, narrow and many (a band of land-mobile channels, a paging band, an ISM band of narrow
emitters), where the cost of a call is its kernel launches and its reads back, not its samples:

    fr = front_end_rows(X, nv, fs, fs_out, pre_cut=.., smooth_s=.., min_len_s=.., gap_s=.., post_cut=..)     # FskRows
    fr.set_f(...)                                   # per-burst DC, by the waveform's own rule (burst_order / burst_means)
    s = soft_rows(fr.f, fr.n, sps, step)            # SoftRows: (B, P, S) mid-symbol means, row b valid to s.n_sym[b]
    h = sync_hits([s.plane("pos")], bank, max_err, s)    # one host table for the call: row, phase, sym, pattern, err
    v = fetch(s.windows(row, phase, sym, n), ...)   # every hit's soft values in one transfer
    fr.row(b)                                       # row b as the FskFront the single-row functions take

What a row gives does not depend on the rows it shares the call with, or on how far it is padded: every filter here is
a direct sum over the row's own samples (`fir_rows`: one kernel, no FFT blocks whose size follows the padded length), the
percentiles are order statistics of the row's (or the burst's) own values, and every length-dependent choice (Welch
segment, symbol count, burst rule at the record's end) is taken from the row's own length. tests/test_narrowband_rows.py
holds a row equal to the row alone, and the device equal to `fsk_front_end` on the host.

Where the arithmetic is a handful of numbers per row (percentile interpolation, the threshold, gap bridging, the PSD
centroid) it is done on the host in NumPy's own arithmetic from one small transfer: a read back costs about as much as
two or three kernel launches, and the device version of such a step is ten to thirty launches. A front end is four
reads and about thirty launches whatever the number of rows.

Device only: every function takes and returns CuPy arrays (host arrays for the tables). On NumPy the callers loop over
the single-row functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..ble.rows import BurstTable
from ._util import _window_host, device_const, fft_of
from .filters import _lowpass_host
from .fsk import FskFront
from .resample import _poly_taps_host, rational


# ================================================================================================ kernels
@lru_cache(maxsize=None)
def _kernel(name: str):
    import cupy as cp
    i, o, body, pre = _SRC[name]
    return cp.ElementwiseKernel(i, o, body, "nacw_rows_" + name, preamble=pre)


_OWN: dict = {}


def kernel(name: str, inputs: str, outputs: str, body: str, preamble: str = ""):
    """A waveform's own elementwise kernel, compiled once per name (raw arrays in, one array out)."""
    k = _OWN.get(name)
    if k is None:
        import cupy as cp
        k = _OWN[name] = cp.ElementwiseKernel(inputs, outputs, body, "nacw_rows_" + name, preamble=preamble)
    return k


_LAST_LE = r"""
/* the last k in [a, b) with v[k] <= x; a - 1 when there is none */
template<typename V> __device__ long long nacw_last_le(V& v, long long a, long long b, long long x) {
    long long lo = a, hi = b;
    while (lo < hi) { long long m = (lo + hi) >> 1; if ((long long)v[m] <= x) lo = m + 1; else hi = m; }
    return lo - 1;
}
"""
_FKEY = r"""
__device__ unsigned int nacw_fkey(float v) {
    unsigned int b; memcpy(&b, &v, 4);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}
"""
_FIR = """
    long long b = i / N, n = i - b * N;
    T acc = T(0);
    if (n < m[2 * B + b]) {
        long long t = n * down + half;
        long long k0 = t % up, q = t / up, x0 = m[b], nin = m[B + b];
        long long j0 = q - (nin - 1); if (j0 < 0) j0 = 0;
        long long j1 = (L - 1 - k0) / up; if (j1 > q) j1 = q;
        for (long long j = j0; j <= j1; ++j) acc += x[x0 + q - j] * h[k0 + j * up];
    }
    y = acc;
"""
_WIN = r"""
/* errors of pattern k at bit s of the packed streams of (row, phase) index r, summed over the Q planes */
template<typename U, typename V>
__device__ int nacw_errs(U& W, V& pat, long long r, long long s, int k, int Q, long long Wd, long long BPW, int Mw, int m) {
    int e = 0, sh = (int)(s & 31);
    long long w0 = r * Wd + (s >> 5);
    for (int q = 0; q < Q; ++q)
        for (int j = 0; j < Mw; ++j) {
            unsigned int w = W[q * BPW + w0 + j] >> sh;
            if (sh) w |= W[q * BPW + w0 + j + 1] << (32 - sh);
            w ^= pat[(k * Q + q) * Mw + j];
            int left = m - 32 * j;
            if (left < 32) w &= (1u << left) - 1u;
            e += __popc(w);
        }
    return e;
}
"""

_SRC = {
    # resampling / filtering: y[n] = sum_j h[k0 + j up] x[q - j], the row's own samples only
    "fir_c": ("raw complex64 x, raw float32 h, raw int64 m, int64 B, int64 N, int64 L, int64 half, int64 up, int64 down",
              "complex64 y", _FIR.replace("T acc = T(0)", "complex<float> acc(0.0f, 0.0f)"), ""),
    "fir_r": ("raw float32 x, raw float32 h, raw int64 m, int64 B, int64 N, int64 L, int64 half, int64 up, int64 down",
              "float32 y", _FIR.replace("T acc = T(0)", "float acc = 0.0f"), ""),
    # smoothed power (float64 sum of the window centred as np.convolve(p, ones(w) / w, "same"), zero past the row's ends)
    "power": ("raw complex64 y, raw int64 nv, int64 N, int64 w", "float32 p", """
        long long b = i / N, n = i - b * N, nb = nv[b];
        double acc = 0.0;
        if (n < nb) {
            long long a = n - w / 2, e = a + w;
            if (a < 0) a = 0;
            if (e > nb) e = nb;
            for (long long k = b * N + a; k < b * N + e; ++k) { const complex<float> v = y[k]; acc += (double)(v.real() * v.real() + v.imag() * v.imag()); }
        }
        p = (float)(acc / (double)w);""", ""),
    # sort keys of the values of segments [g0, g0 + len) of a flat array, segment index above the value's order bits
    "keys64": ("raw float32 x, raw int64 g0, raw int64 cum, int64 K", "uint64 k", """
        long long g = nacw_last_le(cum, 0, K, (long long)i);
        k = ((unsigned long long)g << 32) | nacw_fkey(x[g0[g] + (long long)i - cum[g]]);""", _LAST_LE + _FKEY),
    "keys32": ("raw float32 x, raw int64 g0, raw int64 cum, int64 K", "uint32 k", """
        long long g = nacw_last_le(cum, 0, K, (long long)i);
        k = nacw_fkey(x[g0[g] + (long long)i - cum[g]]);""", _LAST_LE + _FKEY),
    # edges of the runs of p > thr of every row (N + 1 columns: a run open at the row's end closes there)
    "edges": ("raw float32 p, raw float32 thr, raw int64 nv, int64 N", "bool e", """
        long long b = i / (N + 1), n = i - b * (N + 1), nb = nv[b];
        bool on = n < nb && p[b * N + n] > thr[b];
        bool before = n > 0 && n - 1 < nb && p[b * N + n - 1] > thr[b];
        e = on != before;""", ""),
    # Welch segment j of the on-samples of a row, the row's bursts laid end to end (bc: burst offsets in that line)
    "welch": ("raw complex64 y, raw int64 ws, raw int64 rb, raw int64 br, raw int64 bs, raw int64 bc, int64 R, int64 ns, int64 step",
              "complex64 s", """
        long long g = i / ns, q = i - g * ns;
        if (g >= ws[R]) { s = complex<float>(0.0f, 0.0f); }
        else {
            long long r = nacw_last_le(ws, 0, R, g);
            long long c = (g - ws[r]) * step + q;
            long long k = nacw_last_le(bc, br[r], br[r + 1], c);
            s = y[rb[r] + bs[k] + c - bc[k]];
        }""", _LAST_LE),
    "psum": ("raw complex64 X, raw int64 b0, int64 ns", "float64 p", """
        long long g = i / ns, k = i - g * ns;
        double acc = 0.0;
        for (long long j = b0[g]; j < b0[g + 1]; ++j) { const complex<float> v = X[j * ns + k]; acc += (double)(v.real() * v.real() + v.imag() * v.imag()); }
        p = acc;""", ""),
    "psum2": ("raw float64 P, raw int64 b0, int64 ns", "float32 p", """
        long long g = i / ns, k = i - g * ns;
        double acc = 0.0;
        for (long long j = b0[g]; j < b0[g + 1]; ++j) acc += P[j * ns + k];
        p = (float)acc;""", ""),
    # subtract a DC per burst. mode 0: inside bursts, 0 outside; 1: the DC of the burst at or before the sample (the first
    # burst's before it); 2: the burst's DC inside, the row's own (glob) outside
    "dc": ("raw float32 f, raw float64 dc, raw float64 glob, raw int64 s, raw int64 e, raw int64 br, raw int64 nv, int64 N, int32 mode",
           "float32 g", """
        long long b = i / N, n = i - b * N;
        if (n >= nv[b]) { g = 0.0f; }
        else {
            long long k = nacw_last_le(s, br[b], br[b + 1], n);
            bool in = k >= br[b] && n < e[k];
            double v = (double)f[i];
            if (mode == 1) g = (float)(v - dc[k < br[b] ? br[b] : k]);
            else if (in) g = (float)(v - dc[k]);
            else g = mode == 2 ? (float)(v - glob[b]) : 0.0f;
        }""", _LAST_LE),
    "inside": ("raw int64 s, raw int64 e, raw int64 br, raw int64 nsym, int64 P, int64 S, int64 sps, int64 step, int64 off, int64 n1", "bool o", """
        long long r = i / S, k = i - r * S, b = r / P, p = r - b * P;
        if (k >= nsym[b]) { o = false; }
        else {
            long long n = p * step + k * sps + off;
            long long g = nacw_last_le(s, br[b], br[b + 1], n);
            o = g >= br[b] && n < e[g];
        }""", _LAST_LE),
    # mean of f over [a, b) of every symbol period at every phase
    "soft": ("raw float32 f, raw int64 nsym, int64 N, int64 P, int64 S, int64 sps, int64 step, int64 a, int64 c", "float32 v", """
        long long r = i / S, k = i - r * S, b = r / P, p = r - b * P;
        if (k >= nsym[b]) { v = 0.0f; }
        else {
            double acc = 0.0;
            const long long x = b * N + p * step + k * sps;
            for (long long j = x + a; j < x + c; ++j) acc += (double)f[j];
            v = (float)(acc / (double)(c - a));
        }""", ""),
    # hard decisions packed 32 per word, bit j of the stream = bit (j & 31) of word j >> 5
    "pack": ("raw float32 v, raw float32 thr, raw int64 nsym, int64 P, int64 S, int64 Wd, int32 op, float32 c0, float32 c1", "uint32 w", """
        long long r = i / Wd, j = i - r * Wd, n = nsym[r / P];
        unsigned int acc = 0;
        for (int t = 0; t < 32; ++t) {
            long long k = 32 * j + t;
            if (k >= n) break;
            const float x = v[r * S + k];
            const bool on = op == 0 ? x > 0.0f : op == 1 ? x < 0.0f : op == 2 ? (fabsf(x) > c0 && fabsf(x) < c1) : fabsf(x) > thr[r];
            acc |= (unsigned int)on << t;
        }
        w = acc;""", ""),
    # the MSK view of a complex baseband: bit c of phase p = the phase advances over one symbol (lag samples) at c * lag + p
    "packdiff": ("raw complex64 y, raw int64 nsym, int64 N, int64 lag, int64 Wd", "uint32 w", """
        long long r = i / Wd, j = i - r * Wd, b = r / lag, p = r - b * lag, n = nsym[b];
        unsigned int acc = 0;
        for (int t = 0; t < 32; ++t) {
            long long k = 32 * j + t;
            if (k >= n) break;
            const complex<float> u = y[b * N + k * lag + p + lag], v = y[b * N + k * lag + p];
            acc |= (unsigned int)(u.imag() * v.real() - u.real() * v.imag() > 0.0f) << t;
        }
        w = acc;""", ""),
    "match": ("raw uint32 W, raw uint32 pat, raw int32 maxe, raw int64 nsym, int64 P, int64 S1, int64 Wd, int64 BPW, int32 Q, int32 K, int32 Mw, int32 m",
              "bool h", """
        long long r = i / S1, s = i - r * S1;
        bool any = false;
        if (s + m <= nsym[r / P])
            for (int k = 0; k < K && !any; ++k) any = nacw_errs(W, pat, r, s, k, Q, Wd, BPW, Mw, m) <= maxe[k];
        h = any;""", _WIN),
    "errs": ("raw uint32 W, raw uint32 pat, raw int64 at, int64 S1, int64 Wd, int64 BPW, int32 Q, int32 K, int32 Mw, int32 m", "int32 e", """
        long long h = i / K, r = at[h] / S1;
        e = nacw_errs(W, pat, r, at[h] - r * S1, (int)(i - h * K), Q, Wd, BPW, Mw, m);""", _WIN),
    # symbol means at a fractional symbol period: symbol k starts at floor(n0 + k sp); NaN where it leaves the row
    "symmeans": ("raw float32 f, raw float64 d, raw int64 t, int64 H, int64 M", "float64 m", """
        long long h = i / M, k = i - h * M;
        m = nan("");
        if (k < t[2 * H + h]) {
            long long a = (long long)floor(d[h] + (double)k * d[H + h]), w0 = t[3 * H + h], w1 = t[4 * H + h];
            if (a + w0 >= 0 && a + w1 <= t[H + h]) {
                double acc = 0.0;
                for (long long j = a + w0; j < a + w1; ++j) acc += (double)f[t[h] + j];
                m = acc / (double)(w1 - w0);
            }
        }""", ""),
    # eye energy of those symbols about a DC at the offsets -half .. half: -inf where a symbol leaves the row
    "eye": ("raw float32 f, raw float64 d, raw int64 t, int64 H, int64 O", "float64 e", """
        long long h = i / O, o = (i - h * O) - t[5 * H + h], w0 = t[3 * H + h], w1 = t[4 * H + h], n = t[2 * H + h];
        double acc = 0.0;
        bool ok = o <= t[5 * H + h];
        for (long long k = 0; k < n && ok; ++k) {
            long long a = (long long)floor(d[h] + (double)k * d[H + h]) + o;
            if (a + w0 < 0 || a + w1 > t[H + h]) { ok = false; break; }
            double s = 0.0;
            for (long long j = a + w0; j < a + w1; ++j) s += (double)f[t[h] + j];
            s = s / (double)(w1 - w0) - d[2 * H + h];
            acc += s * s;
        }
        e = ok ? acc / (double)n : -1.0 / 0.0;""", ""),
    # windows of L values from flat positions g (NaN outside [lo, hi)), stride st
    "take_f": ("raw float32 a, raw int64 t, int64 H, int64 L, int64 st", "float32 v", """
        long long h = i / L, k = t[h] + (i - h * L) * st;
        v = (k >= t[H + h] && k < t[2 * H + h]) ? (float)a[k] : nanf("");""", ""),
    "take_c": ("raw complex64 a, raw int64 t, int64 H, int64 L, int64 st", "complex64 v", """
        long long h = i / L, k = t[h] + (i - h * L) * st;
        if (k >= t[H + h] && k < t[2 * H + h]) v = a[k]; else v = complex<float>(nanf(""), nanf(""));""", ""),
}


# ================================================================================================ small helpers
def fetch(*arrays) -> list[np.ndarray]:
    """Several device arrays on the host in ONE transfer (each comes back with its dtype and shape)."""
    import cupy as cp
    if not arrays:
        return []
    if len(arrays) == 1:
        return [cp.asnumpy(arrays[0])]
    flat = [cp.ascontiguousarray(a).reshape(-1).view(cp.uint8) for a in arrays]
    buf = cp.asnumpy(cp.concatenate(flat))
    out, p = [], 0
    for a in arrays:
        n = int(a.nbytes)
        out.append(np.frombuffer(buf[p: p + n].tobytes(), dtype=a.dtype).reshape(a.shape).copy())
        p += n
    return out


def _i64(*cols):
    """Host integer arrays of one length as one uploaded flat int64 array, column after column."""
    import cupy as cp
    return cp.asarray(np.concatenate([np.asarray(c, dtype=np.int64).reshape(-1) for c in cols]))


def flat_rows(X, nv) -> tuple[object, np.ndarray]:
    """The valid samples of every row of X (an (R, N) array or a sequence of rows) end to end in one complex64 array, and
    each row's offset in it."""
    import cupy as cp
    nv = np.asarray(nv, dtype=np.int64)
    off = np.cumsum(nv) - nv
    if len(nv) == 1:
        return cp.ascontiguousarray(X[0][: int(nv[0])]).astype(cp.complex64, copy=False), off
    return cp.concatenate([X[r][: int(n)].astype(cp.complex64, copy=False) for r, n in enumerate(nv)]), off


def fir_rows(x, h, n_in, n_out, off=None, up: int = 1, down: int = 1, key=None):
    """Every row filtered by the odd-length taps h centred on the sample (`np.convolve(row, h, "same")`), and with up / down
    the polyphase resampler (`scipy.signal.resample_poly`'s output, h its prototype times up): direct sums over the
    row's own samples in one kernel. x: flat (rows at `off`) or (B, N_in). Returns (B, max(n_out))."""
    import cupy as cp
    n_in, n_out = np.asarray(n_in, dtype=np.int64), np.asarray(n_out, dtype=np.int64)
    B, N = len(n_in), int(n_out.max())
    if off is None:
        off = np.arange(B, dtype=np.int64) * int(x.shape[-1])
    hd = device_const(("fir_rows",) + key, lambda: np.asarray(h, dtype=np.float32), 128) if key else cp.asarray(np.asarray(h, dtype=np.float32))
    L = int(hd.shape[0])
    cplx = x.dtype.kind == "c"
    y = cp.empty((B, N), dtype=cp.complex64 if cplx else cp.float32)
    _kernel("fir_c" if cplx else "fir_r")(x, hd, _i64(off, n_in, n_out), B, N, L, (L - 1) // 2, int(up), int(down), y)
    return y


def lowpass_rows(y, n, fs: float, cutoff: float, taps: int = 97):
    """`fsk.lowpass` on every row (returned unchanged at or above 0.48 fs)."""
    if cutoff >= 0.48 * fs:
        return y
    key = (int(taps), float(cutoff), float(fs), "hamming", np.dtype(np.float32).str)
    return fir_rows(y, _lowpass_host(*key), n, n, key=key)


def resample_rows(X, nv, fs_in: float, fs_out: float):
    """`resample_to(row, fs_in, fs_out, method="poly")` on rows of lengths nv: ((B, N), n (B,), fs)."""
    flat, off = flat_rows(X, nv)
    nv = np.asarray(nv, dtype=np.int64)
    if abs(fs_in - fs_out) <= 1e-9 * fs_out:
        return fir_rows(flat, np.ones(1), nv, nv, off, key=("one",)), nv, fs_in
    up, down = rational(fs_in, fs_out)
    n = -(-nv * up // down)
    if up == down:
        return fir_rows(flat, np.ones(1), nv, nv, off, key=("one",)), nv, fs_in
    h = _poly_taps_host(up, down, np.dtype(np.float32).str) * np.float32(up)
    return fir_rows(flat, h, nv, n, off, up, down, key=("poly", up, down)), n, fs_in * up / down


# ================================================================================================ order statistics
def _lerp32(a, b, g):
    """NumPy's percentile interpolation of float32 data (ragged._lerp_np, on the host)."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    d = b - a
    return np.where(g >= 0.5, b - d * (1.0 - g).astype(np.float32), a + d * g.astype(np.float32)).astype(np.float32)


def _ranks(L, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vi = (np.maximum(L, 1) - 1).astype(np.float64) * float(np.true_divide(q, 100))
    prev = np.floor(vi)
    top = vi >= (np.maximum(L, 1) - 1)
    lo = np.where(top, np.maximum(L, 1) - 1, prev.astype(np.int64))
    hi = np.where(top, lo, lo + 1)
    return lo, hi, np.where(top, 0.0, vi - prev)


LONG_SEGMENT = 50_000      # samples from which a segment is sorted on its own (see segment_quantiles)


def segment_quantiles(x, g0, L, qs) -> list[np.ndarray]:
    """`np.percentile(x.reshape(-1)[g0[k]: g0[k] + L[k]], q)` of every segment k (float32 arithmetic, NumPy's), for each q
    of qs; q = "median" is `np.median`'s mean of the middle values. Host arrays (NaN for an empty segment), one transfer
    of the order statistics. Short segments share one sort of 64-bit keys (segment, value); segments of LONG_SEGMENT
    samples or more are sorted one by one on 32-bit keys, which CuPy does several times faster than the shared sort at
    that length (measured on the GB10, 32 segments of 960 000: 3.7 ms against 21.5; of 24 000: 1.0 against 0.33)."""
    import cupy as cp
    g0, L = np.asarray(g0, dtype=np.int64), np.asarray(L, dtype=np.int64)
    K = len(L)
    want = []
    for q in qs:
        if q == "median":
            n1 = np.maximum(L, 1) - 1
            want.append((n1 // 2, np.maximum(L, 1) // 2, None))
        else:
            want.append(_ranks(L, q))
    v = np.full((len(qs), 2, K), np.nan, dtype=np.float32)
    xf = x.reshape(-1)
    big = L >= LONG_SEGMENT
    if K == 1:
        big[:] = L > 0
    reads, where = [], []
    for ids, wide in ((np.flatnonzero(big), False), (np.flatnonzero(~big & (L > 0)), True)):
        if not len(ids):
            continue
        cum = np.cumsum(L[ids]) - L[ids]
        T = int(L[ids].sum())
        keys = cp.empty(T, dtype=cp.uint64 if wide else cp.uint32)
        _kernel("keys64" if wide else "keys32")(xf, _i64(g0[ids]), _i64(cum), len(ids), keys)
        if wide:
            keys.sort()
        else:
            for c, n in zip(cum.tolist(), L[ids].tolist()):
                keys[c: c + n].sort()
        pos = np.stack([np.stack([w[0][ids] + cum, w[1][ids] + cum]) for w in want])
        reads.append(keys[cp.asarray(pos.reshape(-1))].astype(cp.uint32))
        where.append((ids, pos.shape))
    for (ids, shape), k in zip(where, fetch(*reads)):
        v[:, :, ids] = np.where(k >> 31, k & 0x7FFFFFFF, ~k).astype(np.uint32).view(np.float32).reshape(shape)
    return [((r[0] + r[1]) * np.float32(0.5)).astype(np.float32) if w[2] is None else _lerp32(r[0], r[1], w[2]) for r, w in zip(v, want)]


# ================================================================================================ bursts
def _segments_host(row, s, e, nv, g: int, min_len: int, whole) -> BurstTable:
    """The end of `bursts.find_segments` on the runs of every row (flat, row-major; host), with each row's own length:
    gaps under g samples bridged, groups under min_len dropped, a row that keeps none (or `whole`) is one segment."""
    B, R = len(nv), len(row)
    if R:
        newrow = np.ones(R, dtype=bool)
        newrow[1:] = row[1:] != row[:-1]
        bridged = np.zeros(R, dtype=bool)
        partial = np.zeros(R, dtype=bool)
        if g > 0:
            near = ((s[1:] - e[:-1]) <= g - 1) & ~newrow[1:]
            Nr = nv[row[1:]]
            bridged[1:] = near & (s[1:] + g <= Nr)
            partial[:-1] = near & (s[1:] + g > Nr)
        first = np.flatnonzero(newrow | ~bridged)
        last = np.concatenate([first[1:] - 1, [R - 1]]).astype(np.int64)
        gend = np.where(partial[last], np.maximum(e[last], nv[row[last]] - g), e[last])
        gr, ga = row[first], s[first]
        ok = (gend - ga) >= min_len
        gr, ga, gb = gr[ok], ga[ok], gend[ok]
    else:
        gr = ga = gb = np.zeros(0, dtype=np.int64)
    whole = whole | (np.bincount(gr, minlength=B) == 0)
    keep = ~whole[gr]
    wr = np.flatnonzero(whole)
    gr = np.concatenate([gr[keep], wr])
    ga = np.concatenate([ga[keep], np.zeros(len(wr), dtype=np.int64)])
    gb = np.concatenate([gb[keep], nv[wr]])
    o = np.argsort(gr, kind="stable")
    gr, ga, gb = gr[o].astype(np.int64), ga[o].astype(np.int64), gb[o].astype(np.int64)
    cut = np.searchsorted(gr, np.arange(B + 1))
    return BurstTable([ga[cut[b]: cut[b + 1]] for b in range(B)], [gb[cut[b]: cut[b + 1]] for b in range(B)], gr, ga, gb,
                      int(nv.max()) if B else 0)


def segments_rows(y, n, fs: float, smooth_s: float, min_len_s: float, margin_db: float = 8.0, gap_s: float = 0.0) -> BurstTable:
    """`bursts.find_segments` on rows of y (B, N) of lengths n: the bursts of every row, on the host. Three reads: the
    percentiles, the number of run edges, the edges."""
    import cupy as cp
    B, N = y.shape
    n = np.asarray(n, dtype=np.int64)
    nd = _i64(n)
    p = cp.empty((B, N), dtype=cp.float32)
    _kernel("power")(y, nd, N, max(1, int(round(smooth_s * fs))), p)
    floor, p999 = (v.astype(np.float64) for v in segment_quantiles(p, np.arange(B, dtype=np.int64) * N, n, (10, 99.9)))
    thr = floor * 10 ** (margin_db / 10)
    ed = cp.empty(B * (N + 1), dtype=bool)
    _kernel("edges")(p, cp.asarray(thr.astype(np.float32)), nd, N, ed)
    at = cp.asnumpy(cp.flatnonzero(ed)).astype(np.int64)
    row, col = at // (N + 1), at % (N + 1)
    s, e, row = col[0::2], col[1::2], row[0::2]
    on = np.bincount(row, weights=(e - s).astype(np.float64), minlength=B)
    whole = (p999 <= thr) | (on / np.maximum(n, 1) > 0.9)
    return _segments_host(row, s, e, n, int(round(gap_s * fs)), int(min_len_s * fs), whole)


def _burst_ranges(bt: BurstTable, B: int) -> np.ndarray:
    return np.searchsorted(bt.row, np.arange(B + 1)).astype(np.int64)


def _round_up(g: int) -> int:
    """The next of 1, 2, 3, 4, 6, 8, 12, 16, ... : few distinct FFT batch sizes, so the plans are reused."""
    k = 1
    while k < g:
        if k >= 2 and 3 * k // 2 >= g:
            return 3 * k // 2
        k *= 2
    return k


_BLOCK = 64


def centroid_rows(y, fs: float, bt: BurstTable, max_frac: float = 0.45) -> np.ndarray:
    """`sync.carrier_offset_psd_centroid` of every row over its bursts (host float64 (B,)): the Welch PSD of the burst
    samples laid end to end on the device, one transfer of the PSDs, the centroid of their excess on the host."""
    import cupy as cp
    B, N = y.shape
    br = _burst_ranges(bt, B)
    ln = bt.e - bt.s
    cn = np.concatenate([[0], np.cumsum(ln)])
    tot = cn[br[1:]] - cn[br[:-1]]                                          # burst samples per row
    bc = cn[:-1] - cn[br[:-1]][bt.row] if len(ln) else ln
    nseg = np.where(tot >= 256, np.minimum(1024, 1 << np.floor(np.log2(np.maximum(tot, 4) / 4)).astype(np.int64)), 0)
    out = np.zeros(B)
    parts, groups = [], []
    bsd, bcd = (_i64(bt.s), _i64(bc)) if (nseg > 0).any() else (None, None)
    for ns in np.unique(nseg[nseg > 0]).tolist():
        rows = np.flatnonzero(nseg == ns)
        step = ns - ns // 2
        k = (tot[rows] - ns) // step + 1                                    # Welch segments per row
        ws = np.concatenate([[0], np.cumsum(k)])
        G = _round_up(int(ws[-1]))
        # the rows' burst ranges need not be adjacent: give each row its own (start, stop) through a compact table
        sel = np.concatenate([np.arange(br[r], br[r + 1]) for r in rows])
        rr = np.concatenate([[0], np.cumsum(br[rows + 1] - br[rows])])
        whole = len(rows) == B
        seg = cp.empty((G, ns), dtype=cp.complex64)
        _kernel("welch")(y, _i64(ws), _i64(rows * N), _i64(rr), bsd if whole else _i64(bt.s[sel]), bcd if whole else _i64(bc[sel]),
                         len(rows), ns, step, seg)
        seg -= seg.mean(axis=1, keepdims=True)
        seg *= device_const(("hann32", ns), lambda ns=ns: _window_host("hann", ns).astype(np.float32))
        X = fft_of(seg).fft(seg, axis=-1)
        b0 = np.concatenate([np.arange(ws[j], ws[j + 1], _BLOCK) for j in range(len(rows))] + [[ws[-1]]]).astype(np.int64)
        P = cp.empty((len(b0) - 1, ns), dtype=cp.float64)
        _kernel("psum")(X, _i64(b0), ns, P)
        nb = np.concatenate([[0], np.cumsum(-(-k // _BLOCK))])
        P2 = cp.empty((len(rows), ns), dtype=cp.float32)
        _kernel("psum2")(P, _i64(nb), ns, P2)
        parts.append(P2)
        groups.append((rows, ns, k))
    for (rows, ns, k), P in zip(groups, fetch(*parts)):
        win = _window_host("hann", ns).astype(np.float64)
        f = np.fft.fftshift(np.fft.fftfreq(ns, 1.0 / fs))
        P = (np.fft.fftshift(P.astype(np.float64), axes=-1) / k[:, None] / (fs * float(np.sum(win * win)))).astype(np.float32)
        keep = np.abs(f) <= max_frac * fs
        f, P = f[keep], P[:, keep].astype(np.float64)
        ex = P - np.median(P, axis=1, keepdims=True)
        ex = np.where(ex < 0.2 * ex.max(axis=1, keepdims=True), 0.0, ex)
        t = ex.sum(axis=1)
        out[rows] = np.where(t > 0, (ex * f[None, :]).sum(axis=1) / np.where(t > 0, t, 1.0), 0.0)
    return out


def mix_rows(y, shift_hz, fs: float):
    """`resample.mix(y, shift, fs)` with a host shift per row (unchanged when every shift is 0)."""
    import cupy as cp

    from ._kernels import mix_gpu
    if not np.any(shift_hz):
        return y
    sh = np.asarray(shift_hz, dtype=np.float64) / float(fs)
    d = cp.asarray(np.concatenate([sh, np.zeros_like(sh)]))
    return mix_gpu(cp.ascontiguousarray(y), d[: len(sh)], d[len(sh):], 0)


# ================================================================================================ the front end
@dataclass
class FskRows:
    """`fsk.FskFront` of every row of a call (fields as there; device arrays padded to the longest row)."""
    y: object                     # (B, N) complex64
    f: object                     # (B, N) float32
    n: np.ndarray                 # (B,) samples of each row at fs
    fs: float
    bt: BurstTable                # every row's bursts (host)
    f_off: np.ndarray             # (B,) carrier offset removed (Hz)
    dc: list                      # per row: the DC removed from each of its bursts
    memo: dict = field(default_factory=dict)      # what the waveform keeps of the batch for stage 3 (its soft arrays)

    @property
    def B(self) -> int:
        return len(self.n)

    @property
    def N(self) -> int:
        return int(self.y.shape[-1])

    def row(self, b: int) -> FskFront:
        n = int(self.n[b])
        s, e = self.bt.start[b], self.bt.end[b]
        return FskFront(self.y[b, :n], self.fs, self.f[b, :n], s, e, float(self.f_off[b]), self.dc[b],
                        len(s) == 1 and s[0] == 0 and e[0] == n)

    def ranges(self) -> np.ndarray:
        return _burst_ranges(self.bt, self.B)

    def split(self, v) -> list:
        """A flat per-burst host array as one array per row."""
        r = self.ranges()
        return [np.asarray(v[r[b]: r[b + 1]]) for b in range(self.B)]

    def burst_quantiles(self, qs) -> list[np.ndarray]:
        """np.percentile of the discriminator over every burst, flat (segment_quantiles)."""
        return segment_quantiles(self.f, self.bt.row * self.N + self.bt.s, self.bt.e - self.bt.s, qs)

    def burst_means(self) -> np.ndarray:
        """Mean of the discriminator over every burst (float64 sums), flat, on the host."""
        import cupy as cp

        from .segments import segment_sum
        ln = self.bt.e - self.bt.s
        t = _i64(self.bt.row, self.bt.s, self.bt.e).reshape(3, -1)
        return cp.asnumpy(segment_sum(self.f, t[0], t[1], t[2])) / np.maximum(ln, 1)

    def subtract(self, dc, mode: int = 0, glob=None) -> None:
        """f minus a DC per burst (flat host array): mode 0 zero outside the bursts, 1 the DC of the burst before, 2 the
        row's `glob` outside; the DCs are kept in `dc` per row."""
        import cupy as cp
        dc = np.asarray(dc, dtype=np.float64)
        g = np.zeros(self.B) if glob is None else np.asarray(glob, dtype=np.float64)
        out = cp.empty(self.f.shape, dtype=cp.float32)
        d = cp.asarray(np.concatenate([dc, g]))
        _kernel("dc")(self.f, d[: len(dc)], d[len(dc):], _i64(self.bt.s), _i64(self.bt.e), _i64(self.ranges()), _i64(self.n),
                      self.N, int(mode), out)
        self.f = out
        self.dc = [v.astype(np.float64) for v in self.split(dc)]


def inst_freq_rows(y, fs: float):
    from ._kernels import inst_freq_gpu
    return inst_freq_gpu(y, fs, decode=True)


def front_end_rows(X, nv, fs_in: float, fs_out: float, pre_cut: float, smooth_s: float, min_len_s: float, gap_s: float = 0.0,
                   post_cut: float | None = None, margin_db: float = 8.0, dc: str = "median", envelope: bool = False) -> FskRows:
    """`fsk.fsk_front_end` over rows of lengths nv (same parameters, same steps, every row by its own samples)."""
    import cupy as cp
    y, n, fs = resample_rows(X, nv, fs_in, fs_out)
    y = lowpass_rows(y, n, fs, pre_cut)
    bt = segments_rows(y, n, fs, smooth_s, min_len_s, margin_db=margin_db, gap_s=gap_s)
    off = centroid_rows(y, fs, bt)
    y = mix_rows(y, np.where(np.abs(off) < 1e-3 * fs, 0.0, -off), fs)
    if post_cut is not None:
        y = lowpass_rows(y, n, fs, post_cut)
    f = cp.abs(y).astype(cp.float32) if envelope else inst_freq_rows(y, fs)
    fr = FskRows(y, f, n, fs, bt, off, [np.zeros(len(s)) for s in bt.start])
    if dc == "median" and not envelope:
        fr.subtract(fr.burst_quantiles(["median"])[0])
    return fr


def paging_front_end_rows(X, nv, fs: float) -> FskRows:
    """`paging_fe.paging_front_end` over rows."""
    from .paging_fe import PAGING_DC_Q, PAGING_FS
    fr = front_end_rows(X, nv, fs, PAGING_FS, pre_cut=30e3, smooth_s=2e-3, min_len_s=0.08, gap_s=0.0, post_cut=10e3, dc="none")
    q = [v.astype(np.float64) for v in fr.burst_quantiles(list(PAGING_DC_Q))]
    dc = 0.5 * (q[0] + q[1])
    fr.subtract(dc.astype(np.float32), mode=1)
    fr.dc = fr.split(dc)
    return fr


# ================================================================================================ symbols
@dataclass
class SoftRows:
    """Soft symbols of every row at every phase: v (B, P, S), row b valid to n_sym[b]; sample = sym * sps + phase * step."""
    v: object
    n_sym: np.ndarray
    sps: int
    step: int

    @property
    def P(self) -> int:
        return int(self.v.shape[1])

    @property
    def S(self) -> int:
        return int(self.v.shape[2])

    def row(self, b: int):
        """(P, n_sym) of row b, as `fsk.phases_soft` returns it."""
        return self.v[b, :, : int(self.n_sym[b])]

    def plane(self, op: str, c0: float = 0.0, c1: float = 0.0, thr=None):
        """Hard decisions packed 32 per word (B * P, words): "pos" v > 0, "neg" v < 0, "band" c0 < |v| < c1, "above"
        |v| > thr (B, P) (device float32)."""
        import cupy as cp
        B, P, S = self.v.shape
        Wd = S // 32 + 2
        w = cp.empty((B * P, Wd), dtype=cp.uint32)
        t = self.v if thr is None else cp.ascontiguousarray(thr)
        _kernel("pack")(self.v, t, _i64(self.n_sym), P, S, Wd, {"pos": 0, "neg": 1, "band": 2, "above": 3}[op], np.float32(c0),
                        np.float32(c1), w)
        return w

    def windows(self, row, phase_row, sym, n: int):
        """v[row, phase_row, sym : sym + n] of every hit, NaN outside the row's symbols (device (H, n) float32; the values
        of `paging_fe.soft_at`)."""
        base = (np.asarray(row, dtype=np.int64) * self.P + np.asarray(phase_row, dtype=np.int64)) * self.S
        return take(self.v, base + np.asarray(sym, dtype=np.int64), base, base + self.n_sym[np.asarray(row, dtype=np.int64)], n)


def take(a, start, lo, hi, n: int, stride: int = 1):
    """a.reshape(-1)[start[h] + stride * j] for j < n, NaN outside [lo[h], hi[h]): device (H, n), one kernel."""
    import cupy as cp
    H = len(start)
    cplx = a.dtype.kind == "c"
    v = cp.empty((H, int(n)), dtype=cp.complex64 if cplx else cp.float32)
    if H and n:
        _kernel("take_c" if cplx else "take_f")(a, _i64(start, lo, hi), H, int(n), int(stride), v)
    return v


def take_samples(a, row, start, n_valid, n: int, stride: int = 1):
    """Windows of n samples of the rows of a (B, N) from (row, start), NaN outside the row."""
    base = np.asarray(row, dtype=np.int64) * int(a.shape[-1])
    return take(a, base + np.asarray(start, dtype=np.int64), base, base + np.asarray(n_valid, dtype=np.int64)[np.asarray(row, dtype=np.int64)],
                n, stride)


def soft_rows(f, n, sps: int, step: int = 1, whole: bool = False) -> SoftRows:
    """`fsk.phases_soft(row, sps, step)` of every row in one kernel: means over the middle half of each symbol period
    (whole=True: over the whole period, UAT's integrate and dump)."""
    import cupy as cp
    B, N = f.shape
    sps, step = int(sps), max(1, int(step))
    P = len(range(0, sps, step))
    ns = np.maximum((np.asarray(n, dtype=np.int64) - sps) // sps, 0)
    S = max(int(ns.max()), 1)
    v = cp.empty((B, P, S), dtype=cp.float32)
    a, c = (0, sps) if whole else (sps // 4, sps - sps // 4)
    _kernel("soft")(f, _i64(ns), N, P, S, sps, step, a, c, v)
    return SoftRows(v, ns, sps, step)


def symbol_means(fr: FskRows, row, n0, period, n_sym, dc=None, half=None):
    """Means of the discriminator over the middle half of each symbol of a stretch that starts at the sample n0 (fractional)
    of a row with a fractional symbol period: device (H, max n_sym) float64, NaN where a symbol leaves the row. With dc
    and half: instead, the mean square of those means about dc at every integer offset -half .. half ((H, 2 max half + 1),
    -inf where a symbol leaves the row or past a stretch's own half)."""
    import cupy as cp
    row, n_sym, period = np.asarray(row, dtype=np.int64), np.asarray(n_sym, dtype=np.int64), np.asarray(period, dtype=np.float64)
    H = len(row)
    w0, w1 = (period // 4).astype(np.int64), np.array([int(round(p - p // 4)) for p in period.tolist()], dtype=np.int64)
    cols = [row * fr.N, fr.n[row], n_sym, w0, w1]
    if dc is None:
        out = cp.empty((H, int(n_sym.max())), dtype=cp.float64)
        _kernel("symmeans")(fr.f, cp.asarray(np.concatenate([n0, period])), _i64(*cols), H, out.shape[1], out)
        return out
    out = cp.empty((H, 2 * int(np.max(half)) + 1), dtype=cp.float64)
    _kernel("eye")(fr.f, cp.asarray(np.concatenate([n0, period, dc])), _i64(*cols, half), H, out.shape[1], out)
    return out


def symbols_in_bursts(fr: FskRows, s: SoftRows, off: int):
    """(B, P, S) bool: the sample `off` into each symbol lies inside a burst of its row."""
    import cupy as cp
    B, P, S = s.v.shape
    o = cp.empty((B, P, S), dtype=bool)
    _kernel("inside")(_i64(fr.bt.s), _i64(fr.bt.e), _i64(fr.ranges()), _i64(s.n_sym), P, S, s.sps, s.step, int(off), 0, o)
    return o


# ================================================================================================ sync search
@dataclass
class HitTable:
    """The windows of a call that matched, on the host: row, phase row, symbol, pattern, errors (row-major, patterns of one
    window in order)."""
    row: np.ndarray
    phase: np.ndarray
    sym: np.ndarray
    pat: np.ndarray
    err: np.ndarray

    def of(self, b: int) -> "HitTable":
        a, e = np.searchsorted(self.row, [b, b + 1])
        return HitTable(self.row[a:e], self.phase[a:e], self.sym[a:e], self.pat[a:e], self.err[a:e])

    def __len__(self) -> int:
        return len(self.row)


def _pack_host(bits) -> np.ndarray:
    """(..., m) 0/1 -> (..., ceil(m / 32)) uint32, bit j in bit j & 31 of word j >> 5."""
    b = np.asarray(bits, dtype=np.uint32)
    m = b.shape[-1]
    Mw = (m + 31) // 32
    p = np.zeros(b.shape[:-1] + (32 * Mw,), dtype=np.uint32)
    p[..., :m] = b
    return (p.reshape(b.shape[:-1] + (Mw, 32)) << np.arange(32, dtype=np.uint32)).sum(axis=-1, dtype=np.uint64).astype(np.uint32)


def _bank_spec(planes: list, bank, max_err, P: int, n_sym, S: int) -> dict:
    """One search of match_many: every window of the packed bit planes ((B * P, words) each) within max_err errors of a
    pattern. bank: (K, m) bits, or (K, Q, m) for Q planes whose errors add; max_err one number or one per pattern."""
    import cupy as cp
    bk = np.asarray(bank, dtype=np.uint8)
    if bk.ndim == 2:
        bk = bk[:, None, :]
    pat = _pack_host(bk)
    K, Q, m = bk.shape
    R, Wd = planes[0].shape
    return {"W": cp.concatenate(planes) if len(planes) > 1 else planes[0], "K": K, "Q": Q, "m": m, "Mw": pat.shape[-1], "R": R,
            "Wd": Wd, "P": int(P), "S1": int(S) - m + 1, "n_sym": np.asarray(n_sym, dtype=np.int64), "me": np.broadcast_to(np.asarray(max_err, dtype=np.int32), (K,)).copy(),
            "pat": device_const(("sync bank", pat.tobytes(), pat.shape), lambda: pat, 128)}


def match_many(specs: list) -> list[HitTable]:
    """The matching windows of several searches (`_bank_spec`), one table each, through one `nonzero` and its read. The
    number of errors is an exact count of bits (`correlate.hard_pattern_search`'s). At most three reads: how many, which,
    and their errors (two for a single search)."""
    import cupy as cp
    empty = HitTable(*[np.zeros(0, dtype=np.int64) for _ in range(5)])
    out: list = [empty] * len(specs)
    run = [i for i, q in enumerate(specs) if q["S1"] > 0 and (q["n_sym"] >= q["m"]).any()]
    if not run:
        return out
    size = np.array([specs[i]["R"] * specs[i]["S1"] for i in run], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(size)])
    h = cp.empty(int(off[-1]), dtype=bool)
    for j, i in enumerate(run):
        q = specs[i]
        _kernel("match")(q["W"], q["pat"], cp.asarray(q["me"]), _i64(q["n_sym"]), q["P"], q["S1"], q["Wd"], q["R"] * q["Wd"], q["Q"], q["K"],
                         q["Mw"], q["m"], h[off[j]: off[j + 1]])
    at = cp.flatnonzero(h)
    if int(at.shape[0]) == 0:
        return out
    at = at.astype(cp.int64)

    def errs(q, where):
        e = cp.empty((int(where.shape[0]), q["K"]), dtype=cp.int32)
        _kernel("errs")(q["W"], q["pat"], where, q["S1"], q["Wd"], q["R"] * q["Wd"], q["Q"], q["K"], q["Mw"], q["m"], e)
        return e
    if len(run) == 1:
        ah, eh = fetch(at, errs(specs[run[0]], at))
        parts = [(ah, eh)]
    else:
        ah = cp.asnumpy(at)
        cut = np.searchsorted(ah, off)
        got = fetch(*[errs(specs[i], at[cut[j]: cut[j + 1]] - int(off[j])) for j, i in enumerate(run) if cut[j + 1] > cut[j]])
        parts = []
        for j in range(len(run)):
            parts.append((ah[cut[j]: cut[j + 1]] - off[j], got.pop(0)) if cut[j + 1] > cut[j] else None)
    for i, part in zip(run, parts):
        if part is None:
            continue
        q, (w, e) = specs[i], part
        g, k = np.nonzero(e <= q["me"][None, :])
        r = w[g] // q["S1"]
        out[i] = HitTable(r // q["P"], r % q["P"], w[g] - r * q["S1"], k.astype(np.int64), e[g, k].astype(np.int64))
    return out


def sync_spec(s: SoftRows, planes: list, bank, max_err) -> dict:
    return _bank_spec(planes, bank, max_err, s.P, s.n_sym, s.S)


def sync_hits(s: SoftRows, planes: list, bank, max_err) -> HitTable:
    """match_many of one search on planes of s (`SoftRows.plane`)."""
    return match_many([sync_spec(s, planes, bank, max_err)])[0]


# ================================================================================================ reductions the searches share
@lru_cache(maxsize=None)
def _reduction(name: str):
    import cupy as cp
    body = {"abs": ("fabsf(v)", "float64"), "neg": ("v < 0.0f ? 1 : 0", "int64"), "above": ("fabsf(v) > t ? 1 : 0", "int64")}[name]
    if name == "above":
        return cp.ReductionKernel("float32 v, bool o, float32 t", body[1] + " s", f"o ? ({body[0]}) : 0", "a + b", "s = a", "0", "nacw_rows_r_above")
    return cp.ReductionKernel("float32 v, bool o", body[1] + " s", f"o ? ({body[0]}) : 0", "a + b", "s = a", "0", "nacw_rows_r_" + name)


def slicer_counts(v, on):
    """Per (row, phase) over the symbols where `on`: (count, mean |v| (float32, device: the magnitude threshold), how many
    are negative, how many exceed the threshold), all device arrays (B, P)."""
    import cupy as cp
    cnt = on.sum(axis=2, dtype=cp.int64)
    thr = (_reduction("abs")(v, on, axis=2) / cp.maximum(cnt, 1)).astype(cp.float32)
    return cnt, thr, _reduction("neg")(v, on, axis=2), _reduction("above")(v, on, thr[:, :, None], axis=2)


# ================================================================================================ the batched contract
MAX_PAD = 4            # rows of one pass: the shortest at least 1 / MAX_PAD of the longest (padding costs memory and time)


def buckets(nv) -> list[list[int]]:
    """Row indices grouped so that no row is padded to more than MAX_PAD times its length, longest group first."""
    o = sorted(range(len(nv)), key=lambda r: -int(nv[r]))
    out: list[list[int]] = []
    for r in o:
        if out and int(nv[r]) * MAX_PAD >= int(nv[out[-1][0]]):
            out[-1].append(r)
        else:
            out.append([r])
    return out


class DeviceRows:
    """Mixin of a verifier with a multi-row device implementation, `rows_on_device(X, nv, fs, rows) -> results`: on NumPy
    verify_rows is the per-row loop over verify_iq (the reference); on the device the rows go through rows_on_device in
    buckets of similar length, and verify_iq of one device array is the one-row call (`one_row`), so both take one path."""
    rows_native = True

    def verify_rows(self, X, fs: float, rows: list) -> list:
        from ..backend import on_gpu
        if not on_gpu(X[0]):
            return [self.row_result(X[r], fs, row) for r, row in enumerate(rows)]
        nv = np.array([int(row.n_valid or len(X[r])) for r, row in enumerate(rows)], dtype=np.int64)
        out: list = [None] * len(rows)
        for ids in buckets(nv):
            for r, v in zip(ids, self.rows_on_device([X[r] for r in ids], nv[ids], fs, [rows[r] for r in ids])):
                out[r] = v
        return out

    def one_row(self, iq, fs: float, fc: float):
        from ..types import StageRow
        return self.rows_on_device([iq], np.array([len(iq)], dtype=np.int64), fs, [StageRow(None, fc, 0.0, len(iq))])[0]


class DeviceDemodRows:
    """Mixin of a demodulator that reads its frames from the verifier's batch (handoff "_batch", the FskRows or the state
    of the call, and "_row"): `frames_of(batch, handoffs)` fetches what every row's decode needs in one transfer per batch,
    and `decode(iq, fs, handoff, fc, data)` is the waveform's own host decode with that row's data (None: it reads its own).
    Device rows without a usable verify result (never in the pipeline) are searched together by the stage-2 rows path
    first (`stage2`, the waveform's VERIFIER)."""
    rows_native = True
    stage2 = None

    @staticmethod
    def own_search(handoff: dict) -> dict:
        """The handoff of a search made for stage 3 itself, whatever the verifier concluded from it (default: as it is)."""
        return handoff

    def _handoffs(self, X, fs: float, rows: list) -> list:
        from ...stage3_demod.base import usable_handoff
        from ..backend import on_gpu
        hs = [usable_handoff(row.ver, row.fc, fs) for row in rows]
        miss = [r for r, h in enumerate(hs) if h is None and on_gpu(X[r])]
        if miss:
            for r, v in zip(miss, self.stage2.verify_rows([X[r] for r in miss], fs, [rows[r] for r in miss])):
                hs[r] = self.own_search(v.handoff)
        return hs

    def _data(self, hs: list) -> list:
        """What frames_of gives for each handoff that names a row of a device batch (None for the others)."""
        out: list = [None] * len(hs)
        by: dict = {}
        for i, h in enumerate(hs):
            if h is not None and h.get("_batch") is not None:
                by.setdefault(id(h["_batch"]), []).append(i)
        for ids in by.values():
            for i, d in zip(ids, self.frames_of(hs[ids[0]]["_batch"], [hs[i] for i in ids])):
                out[i] = d
        return out

    def demod_rows(self, X, fs: float, rows: list) -> list:
        hs = self._handoffs(X, fs, rows)
        return [self.decode(X[r][: int(row.n_valid)] if row.n_valid else X[r], fs, hs[r], row.fc, d)
                for r, (row, d) in enumerate(zip(rows, self._data(hs)))]

    def demod_row(self, iq, fs, fc, ver=None):
        """demod_iq's body (defined in each class, so the base class guards it)."""
        from ..types import StageRow
        return DeviceDemodRows.demod_rows(self, [iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]
