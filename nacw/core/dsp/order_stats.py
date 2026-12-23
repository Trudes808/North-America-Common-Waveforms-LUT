"""Order statistics of long float32 rows on the device by counting instead of sorting (phase 13S).

    v = select_ranks(x, mask, ranks_of)          # x (B, N) float32: the values at the asked ranks of every row's selected samples

The k-th smallest value of a row is found from the bits of its order-preserving key (_util.float_order_key), the most significant first:
one pass counts how many samples share each value of the top 11 bits, which names the bin that holds the k-th; the next pass counts the next 11
bits of that bin's samples only; the last pass the remaining 10. Three reads of the row whatever its length, no copy of it, no sort. The
result is the exact sample a sort would put there. One block counts one piece of one row in its own shared memory, and integer counts add
up to the same numbers in any order, so a row's result depends on its own samples only.

CuPy only: on NumPy `np.partition` / `np.percentile` do this already (ragged.top_percentiles).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

PASSES = ((21, 11), (10, 11), (0, 10))         # (shift, bits) of the key, most significant first
AT_ONCE = 4                                    # ranks followed in one pass: their counts share one block's memory (8 kB each)
PER_BLOCK = 1 << 16                            # samples one block counts

_SRC = r"""
__device__ __forceinline__ unsigned int order_key(float v) {
    unsigned int b = __float_as_uint(v);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}

extern "C" __global__ void nacw_count_bits(const float* x, const unsigned char* mask, long long N, long long stride, const long long* len,
                                           long long per_block, int T, int shift,
                                           int bits, const unsigned int* prefix, unsigned int* counts) {
    extern __shared__ unsigned int h[];
    const long long b = blockIdx.y, c0 = (long long)blockIdx.x * per_block;
    const long long L = len ? len[b] : N, c1 = c0 + per_block < L ? c0 + per_block : L;
    const int nb = 1 << bits, total = T * nb, top = shift + bits;
    for (int i = threadIdx.x; i < total; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const float* xr = x + b * stride;
    const unsigned char* mr = mask ? mask + b * stride : 0;
    const unsigned int* pr = prefix + b * T;
    for (long long i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        if (mr && !mr[i]) continue;
        const unsigned int k = order_key(xr[i]), lo = (k >> shift) & (nb - 1);
        if (top >= 32) { atomicAdd(&h[lo], 1u); continue; }
        const unsigned int hi = k >> top;
        for (int t = 0; t < T; t++) if (hi == pr[t]) atomicAdd(&h[t * nb + lo], 1u);
    }
    __syncthreads();
    unsigned int* cr = counts + b * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) if (h[i]) atomicAdd(&cr[i], h[i]);
}

// one thread per (row, target): the bin that holds the target's rank; the rank becomes the rank inside that bin
extern "C" __global__ void nacw_pick_bin(const unsigned int* counts, long long n, int T, int bits, int first, long long* rank, unsigned int* prefix) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    const int nb = 1 << bits;
    const unsigned int* c = counts + (first ? q / T : q) * nb;
    long long r = rank[q];
    int k = 0;
    for (; k < nb - 1; k++) { if (r < (long long)c[k]) break; r -= c[k]; }
    rank[q] = r;
    prefix[q] = first ? (unsigned int)k : ((prefix[q] << bits) | (unsigned int)k);
}
"""


@lru_cache(maxsize=1)
def _module():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=("--std=c++17",))


def _count(x, mask, N, lens, T, shift, bits, prefix):
    import cupy as cp
    B, stride = x.shape
    counts = cp.zeros((B, T << bits), dtype=cp.uint32)
    blocks = (N + PER_BLOCK - 1) // PER_BLOCK
    _module().get_function("nacw_count_bits")(
        (blocks, B), (256,), (x, mask if mask is not None else np.uint64(0), np.int64(N), np.int64(stride),
                              lens if lens is not None else np.uint64(0), np.int64(PER_BLOCK), np.int32(T), np.int32(shift),
                              np.int32(bits), prefix, counts), shared_mem=(T << bits) * 4)
    return counts


def select_ranks(x, mask, ranks_of, lens=None):
    """`x` (B, N) float32 on the device, `mask` (B, N) bool or None (every sample). `ranks_of(n)` is given the number of selected samples of
    every row, (B,) int64 on the host, and returns the (B, T) ranks wanted (0 = the smallest), clipped here into the row. `lens` (B,) host integers: only the
    head of every row counts. Returns `(values (B, T) float32 on the device, n)`; the values of a row without samples mean nothing. One read-back (n) when there
    is a mask, none otherwise."""
    import cupy as cp
    x = cp.ascontiguousarray(x, dtype=cp.float32)
    if mask is not None:
        mask = cp.ascontiguousarray(mask).view(cp.uint8)
    B, N = x.shape
    n = np.full(B, N, dtype=np.int64) if lens is None else np.asarray(lens, dtype=np.int64)
    if lens is not None:
        N = max(1, int(np.max(lens)))
        lens = cp.asarray(n)
    shift, bits = PASSES[0]
    counts = _count(x, mask, N, lens, 1, shift, bits, np.uint64(0))
    if mask is not None:
        n = cp.asnumpy(counts.sum(axis=1, dtype=cp.int64))
    rank = np.clip(ranks_of(n), 0, np.maximum(n - 1, 0)[:, None]).astype(np.int64)
    out = [_descend(x, mask, N, lens, counts, cp.asarray(np.ascontiguousarray(rank[:, k: k + AT_ONCE]))) for k in range(0, rank.shape[1], AT_ONCE)]
    return (out[0] if len(out) == 1 else cp.concatenate(out, axis=1)), n


def _descend(x, mask, N, lens, counts, rank):
    """The values at `rank` (B, T), T <= AT_ONCE, given the counts of the first pass."""
    import cupy as cp
    B, T = rank.shape
    prefix = cp.zeros((B, T), dtype=cp.uint32)
    pick = _module().get_function("nacw_pick_bin")
    for k, (shift, bits) in enumerate(PASSES):
        if k:
            counts = _count(x, mask, N, lens, T, shift, bits, prefix)
        pick(((B * T + 63) // 64,), (64,), (counts, np.int64(B * T), np.int32(T), np.int32(bits), np.int32(k == 0), rank, prefix))
    pos = (prefix >> 31).astype(bool)
    return cp.where(pos, prefix & cp.uint32(0x7FFFFFFF), ~prefix).view(cp.float32)
