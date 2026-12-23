"""Sums, order statistics and compaction over many segments of long rows on the device (phase 13S; internal, behind segments.py and ragged.py).

    sa, sp = segment_sums_of("", ("(double)a[i]", "(double)p[i]"), {"a": a, "p": p}, start, length)
    top, = segment_sums_of("", ("(double)p[i]",), {"p": p}, start, length, op="max")
    keys = segment_keys(x, start, length)                       # (segment << 32 | order key) of every sample, segment by segment
    v = segment_ranks(x, start, length, ranks_of)               # the values at some ranks of long segments, by counting
    y, count = compact_rows(x, mask, k, fill)

`start` are flat indexes into the (B * N,) samples, `length` the segments' lengths, both (R,) int64. A segment longer than PIECE is cut into pieces from its start:
one warp sums a piece (what segments.segment_sum always did for a whole segment, however long: a band that is on all the time was summed by one warp),
one thread adds the pieces in order. No result depends on the other segments.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .order_stats import PASSES
from .row_gpu import _CTYPE

PIECE = 1 << 16

_FIND = r"""
#include <cupy/complex.cuh>
#include <cupy/math_constants.h>
// the segment that piece (or sample) t belongs to: the last q with first[q] <= t among segments that are not empty
__device__ __forceinline__ long long owner(const long long* first, long long R, long long t) {
    long long lo = 0, hi = R - 1;
    while (lo < hi) { const long long m = (lo + hi + 1) / 2; if (first[m] <= t) lo = m; else hi = m - 1; }
    return lo;
}
"""
_SUM_SRC = _FIND + r"""
#define JOIN(x, y) %(join)s
extern "C" __global__ void piece_reduce(%(params)s, const long long* start, const long long* len, const long long* first, long long R, long long n, double* out) {
    const long long t = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= n || t >= first[R - 1] + (len[R - 1] + %(piece)dLL - 1) / %(piece)dLL) return;         // whole warps leave together
    const long long q = owner(first, R, t), c0 = (t - first[q]) * %(piece)dLL;
    const long long c1 = c0 + %(piece)dLL < len[q] ? c0 + %(piece)dLL : len[q], s = start[q];
    double acc[%(K)d];
    for (int k = 0; k < %(K)d; k++) acc[k] = %(zero)s;
    for (long long j = c0 + lane; j < c1; j += 32) {
        const long long i = s + j;
        %(body)s
    }
    for (int k = 0; k < %(K)d; k++) {
        for (int o = 16; o > 0; o >>= 1) { const double v = __shfl_down_sync(0xffffffffu, acc[k], o); acc[k] = JOIN(acc[k], v); }
        if (lane == 0) out[t * %(K)d + k] = acc[k];
    }
}
extern "C" __global__ void join_pieces(const double* in, const long long* first, const long long* len, long long R, double* out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= R * %(K)d) return;
    const long long q = t / %(K)d, k = t - q * %(K)d, e = first[q] + (len[q] + %(piece)dLL - 1) / %(piece)dLL;
    double a = %(zero)s;
    for (long long p = first[q]; p < e; p++) a = p == first[q] ? in[p * %(K)d + k] : JOIN(a, in[p * %(K)d + k]);
    out[t] = a;
}
"""
_OPS = {"sum": ("((x) + (y))", "0.0"), "max": ("fmax(x, y)", "-CUDART_INF"), "min": ("fmin(x, y)", "CUDART_INF")}

_SRC = _FIND + r"""
__device__ __forceinline__ unsigned int order_key(float v) {
    const unsigned int b = __float_as_uint(v);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}
extern "C" __global__ void nacw_segment_keys(const float* x, const long long* start, const long long* off, long long R, long long n, unsigned long long* key) {
    const long long base = (long long)blockIdx.x * 256;
    if (base + threadIdx.x >= n) return;
    long long q = owner(off, R, base);                                 // one search a block, then a walk
    const long long t = base + threadIdx.x;
    if (q + 1 < R && off[q + 1] <= t) q = owner(off, R, t);
    key[t] = ((unsigned long long)q << 32) | order_key(x[start[q] + t - off[q]]);
}
extern "C" __global__ void nacw_segment_bits(const float* x, const long long* start, const long long* len, const long long* first, long long R, long long piece, int T,
                                             int shift, int bits, const unsigned int* prefix, unsigned int* counts) {
    extern __shared__ unsigned int h[];
    const long long t = blockIdx.x, q = owner(first, R, t), c0 = (t - first[q]) * piece, c1 = c0 + piece < len[q] ? c0 + piece : len[q];
    const int nb = 1 << bits, total = T * nb, top = shift + bits;
    for (int i = threadIdx.x; i < total; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const float* xr = x + start[q];
    const unsigned int* pr = prefix + q * T;
    for (long long i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const unsigned int k = order_key(xr[i]), lo = (k >> shift) & (nb - 1);
        if (top >= 32) { atomicAdd(&h[lo], 1u); continue; }
        const unsigned int hi = k >> top;
        for (int j = 0; j < T; j++) if (hi == pr[j]) atomicAdd(&h[j * nb + lo], 1u);
    }
    __syncthreads();
    unsigned int* cr = counts + q * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) if (h[i]) atomicAdd(&cr[i], h[i]);
}
// compaction: how many samples every piece of a row selects; then every piece writes its own behind those before it
extern "C" __global__ void nacw_mask_count(const unsigned char* m, long long N, long long P, long long piece, int* out) {
    __shared__ int sh[256];
    const long long b = blockIdx.x / P, p = blockIdx.x - b * P, c0 = p * piece, c1 = c0 + piece < N ? c0 + piece : N;
    const int t = threadIdx.x;
    int a = 0;
    for (long long j = c0 + t; j < c1; j += 256) a += m[b * N + j] ? 1 : 0;
    sh[t] = a;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
    if (t == 0) out[blockIdx.x] = sh[0];
}
template <typename T> __device__ void compact(const T* x, const unsigned char* m, const long long* before, long long N, long long P, long long piece, long long K, T* y) {
    __shared__ int sh[257];
    const long long b = blockIdx.x / P, p = blockIdx.x - b * P, c0 = p * piece, c1 = c0 + piece < N ? c0 + piece : N;
    const int t = threadIdx.x;
    const long long w = (piece + 255) / 256, a0 = c0 + t * w, a1 = a0 + w < c1 ? a0 + w : c1;
    const unsigned char* mr = m + b * N;
    int n = 0;
    for (long long j = a0; j < a1; j++) n += mr[j] ? 1 : 0;
    sh[t] = n;
    __syncthreads();
    if (t == 0) { int a = 0; for (int i = 0; i < 256; i++) { const int v = sh[i]; sh[i] = a; a += v; } }
    __syncthreads();
    long long o = before[blockIdx.x] + sh[t];
    const T* xr = x + b * N;
    T* yr = y + b * K;
    for (long long j = a0; j < a1 && o < K; j++) if (mr[j]) yr[o++] = xr[j];
}
extern "C" __global__ void nacw_compact_4(const unsigned int* x, const unsigned char* m, const long long* before, long long N, long long P, long long piece, long long K, unsigned int* y)
{ compact<unsigned int>(x, m, before, N, P, piece, K, y); }
extern "C" __global__ void nacw_compact_8(const unsigned long long* x, const unsigned char* m, const long long* before, long long N, long long P, long long piece, long long K, unsigned long long* y)
{ compact<unsigned long long>(x, m, before, N, P, piece, K, y); }
"""


@lru_cache(maxsize=1)
def _module():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=("--std=c++17",))


@lru_cache(maxsize=64)
def _sum_module(params: str, body: str, K: int, op: str):
    import cupy as cp
    join, zero = _OPS[op]
    return cp.RawModule(code=_SUM_SRC % {"params": params, "K": K, "piece": PIECE, "body": body, "join": join, "zero": zero}, options=("--std=c++17",))


def _pieces(length, piece: int, within: int | None = None):
    """(index of every segment's first piece, number of pieces); an empty segment has none. For segments known to be disjoint inside `within` samples the
    number is an upper bound that needs no read-back."""
    import cupy as cp
    n = (length + piece - 1) // piece
    first = cp.cumsum(n)
    total = int(first[-1]) if within is None else int(length.shape[0]) + int(within) // piece
    return first - n, total


def segment_sums_of(pre: str, terms: tuple, arrays: dict, start, length, op: str = "sum", within: int | None = None):
    """For every segment the sum (op "max", "min": the extreme) of each expression of `terms` over its samples, a tuple of (R,) float64 arrays. `pre` and
    the terms are kernel code over the names of `arrays`: `i` is the flat index of the sample, `q` the segment, `j` the sample's place in it. An empty segment gives the
    operation's neutral value. `within`: see _pieces."""
    import cupy as cp
    R, K = int(start.shape[0]), len(terms)
    if R == 0:
        return tuple(cp.zeros(0, dtype=cp.float64) for _ in terms)
    names = sorted(arrays)
    arr = [cp.ascontiguousarray(arrays[k]) for k in names]
    params = ", ".join(f"const {_CTYPE[a.dtype.char]}* {k}" for k, a in zip(names, arr))
    m = _sum_module(params, pre + " " + " ".join(f"acc[{k}] = JOIN(acc[{k}], ({e}));" for k, e in enumerate(terms)), K, op)
    length = cp.maximum(length, 0).astype(cp.int64)
    start = cp.ascontiguousarray(start.astype(cp.int64))
    first, n = _pieces(length, PIECE, within)
    part, out = cp.empty((n, K), dtype=cp.float64), cp.empty((R, K), dtype=cp.float64)
    if n:
        m.get_function("piece_reduce")(((n * 32 + 255) // 256,), (256,), (*arr, start, length, first, np.int64(R), np.int64(n), part))
    m.get_function("join_pieces")(((R * K + 127) // 128,), (128,), (part, first, length, np.int64(R), out))
    return tuple(out[:, k] for k in range(K))


def segment_keys(x, start, length):
    """Every sample of every segment as (segment << 32) | order key of its float32 value, segment by segment (uint64); and the segments' offsets in that list."""
    import cupy as cp
    length = cp.maximum(length, 0).astype(cp.int64)
    end = cp.cumsum(length)
    n = int(end[-1]) if length.shape[0] else 0
    off = end - length
    key = cp.empty(n, dtype=cp.uint64)
    if n:
        _module().get_function("nacw_segment_keys")(((n + 255) // 256,), (256,), (cp.ascontiguousarray(x), cp.ascontiguousarray(start.astype(cp.int64)), off,
                                                                                np.int64(length.shape[0]), np.int64(n), key))
    return key, off, length


def segment_ranks(x, start, length, ranks):
    """The float32 values at the ranks `ranks` (R, T) int64 of every (non-empty) segment, by counting key bits (order_stats): no sort."""
    import cupy as cp
    from .order_stats import _module as order_module
    x = cp.ascontiguousarray(x, dtype=cp.float32)
    R, T = int(ranks.shape[0]), int(ranks.shape[1])
    rank = cp.ascontiguousarray(ranks.astype(cp.int64)).copy()
    start, length = cp.ascontiguousarray(start.astype(cp.int64)), cp.ascontiguousarray(length.astype(cp.int64))
    first, n = _pieces(length, PIECE)
    prefix = cp.zeros((R, T), dtype=cp.uint32)
    pick = order_module().get_function("nacw_pick_bin")
    for k, (shift, bits) in enumerate(PASSES):
        Tk = 1 if k == 0 else T
        counts = cp.zeros((R, Tk << bits), dtype=cp.uint32)
        _module().get_function("nacw_segment_bits")((n,), (256,), (x, start, length, first, np.int64(R), np.int64(PIECE), np.int32(Tk), np.int32(shift),
                                                                   np.int32(bits), prefix, counts), shared_mem=(Tk << bits) * 4)
        pick(((R * T + 63) // 64,), (64,), (counts, np.int64(R * T), np.int32(T), np.int32(bits), np.int32(k == 0), rank, prefix))
    pos = (prefix >> 31).astype(bool)
    return cp.where(pos, prefix & cp.uint32(0x7FFFFFFF), ~prefix).view(cp.float32)


def count_rows(mask):
    """`mask.sum(axis=1)` of a (B, N) bool array, (B,) int64: eight times as fast as CuPy's reduction over a row of 16 Mi samples."""
    import cupy as cp
    return _mask_counts(mask)[2].sum(axis=1, dtype=cp.int64)


def _mask_counts(mask, piece: int = 1 << 14):
    """(mask as bytes, pieces per row, samples selected in every piece (B, P) int32)."""
    import cupy as cp
    B, N = mask.shape
    P = max(1, (N + piece - 1) // piece)
    m = cp.ascontiguousarray(mask).view(cp.uint8)
    part = cp.zeros((B, P), dtype=cp.int32)
    if B and N:
        _module().get_function("nacw_mask_count")((B * P,), (256,), (m, np.int64(N), np.int64(P), np.int64(piece), part))
    return m, P, part


def compact_rows(x, mask, k: int | None, fill):
    """segments.compact on the device: (y (B, K), count (B,)) without an index array."""
    import cupy as cp
    B, N = x.shape
    piece = 1 << 14
    m, P, part = _mask_counts(mask, piece)
    before = cp.cumsum(part, axis=1, dtype=cp.int64)
    count = before[:, -1].copy()
    before = cp.ascontiguousarray(before - part)
    if k is None:
        k = int(count.max()) if B else 0
    y = cp.full((B, k), fill, dtype=x.dtype)
    if k and B:
        wide = {4: ("nacw_compact_4", cp.uint32), 8: ("nacw_compact_8", cp.uint64)}[x.dtype.itemsize]
        _module().get_function(wide[0])((B * P,), (256,), (cp.ascontiguousarray(x), m, before, np.int64(N), np.int64(P), np.int64(piece), np.int64(k), y))
    return y, cp.minimum(count, k)
