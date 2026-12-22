"""Batched Viterbi decoding of rate-1/n binary convolutional codes (802.11 BCC) on NumPy or CuPy.

    bits, end_state, metric = viterbi_batch(llr, n_bits)                  # llr (B, 2 T): A0 B0 A1 B1 ..., 0 = erased
    bits, end_state, metric = viterbi_batch(llr, n_bits, end=t_end)       # traceback from state 0 at step t_end (per row)

Every row of the batch is decoded at once: the forward recursion is vectorised over (rows, states) and loops over
the trellis steps (24 to a few thousand for 802.11 SIG fields and PSDUs); the traceback loops over the steps the
same way. Rows may have different lengths: pad their LLRs with zeros (erasures) and pass `end` (the step at which
the row's encoder is known to be in state 0, e.g. after the six tail bits of an 802.11 DATA field), or leave
`end` None for the free (unterminated) end, where the best final state is taken (SIG fields decoded this way
keep their six tail bits as a genuine check: noise ends in a zero state with probability 1/64).

On CuPy the forward recursion runs in one custom kernel (one thread block per row, one thread per state, the
decisions kept as 64-bit masks), so a long PSDU costs one launch instead of five per step; NumPy keeps the
vectorised loop. Both give identical decisions (ties break towards the lower predecessor index).

Code convention (the one of nacw.core.fec.viterbi and convcode): the generator read MSB first taps (current
input, previous input, ...); state = the last K-1 inputs, the most recent at the MSB; next state
(u << (K-2)) | (s >> 1). LLR convention of nacw.core.dsp.qam: positive = bit 0. 802.11: K = 7, (133, 171)
octal, the encoder starts in state 0. Output order per input bit: generator 0 first (A0 B0 A1 B1 ...).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import on_gpu, xp_of
from ..blas import blas_threads
from .gf2 import _on_xp

WIFI_K = 7
WIFI_GENS = (0o133, 0o171)


@lru_cache(maxsize=8)
def _trellis(K: int, gens: tuple):
    """Host tables: pred_s (S, 2) predecessor states of s', pred_u (S,) the input bit entering s', and
    sign (S, 2, n) = 1 - 2 * output bit of the transition pred_s[s', b] -> s' (float32)."""
    S = 1 << (K - 1)
    sp = np.arange(S)
    pred_u = (sp >> (K - 2)).astype(np.int64)
    pred_s = np.stack([((sp << 1) & (S - 1)) | b for b in (0, 1)], axis=1).astype(np.int64)
    n = len(gens)
    sign = np.zeros((S, 2, n), dtype=np.float32)
    for b in (0, 1):
        reg = (pred_u << (K - 1)) | pred_s[:, b]
        for i, g in enumerate(gens):
            par = np.array([bin(int(r) & int(g)).count("1") & 1 for r in reg], dtype=np.float32)
            sign[:, b, i] = 1.0 - 2.0 * par
    for a in (pred_u, pred_s, sign):
        a.setflags(write=False)
    return pred_s, pred_u, sign


def _forward_numpy(llr3, ps, sign, start0: bool):
    """llr3 (B, T, n) float32; returns decisions (T, B, S) uint8 and final metrics (B, S) float32."""
    B, T, n = llr3.shape
    S = ps.shape[0]
    pm = np.full((B, S), -1e30, dtype=np.float32) if start0 else np.zeros((B, S), dtype=np.float32)
    if start0:
        pm[:, 0] = 0.0
    dec = np.empty((T, B, S), dtype=np.uint8)
    # branch metric of (s', b): sum_i sign[s', b, i] * llr[t, i]  ->  (B, S, 2) per step as one product
    sg = sign.reshape(S * 2, n).T                                        # (n, 2S)
    with blas_threads(1):                       # one small product per step: 20 BLAS threads cost 100x under load
        for t in range(T):
            bm = (llr3[:, t, :] @ sg).reshape(B, S, 2)
            cand = pm[:, ps] + bm                                        # (B, S, 2)
            ch = cand[:, :, 1] > cand[:, :, 0]
            dec[t] = ch
            pm = np.where(ch, cand[:, :, 1], cand[:, :, 0])
            if t & 31 == 31:
                pm -= pm[:, :1]                                          # the GPU kernel's renormalisation
    return dec, pm


_KERNEL_SRC = r"""
extern "C" __global__ void vit_fwd(const float* __restrict__ llr, const int T, const int n,
                                   const int* __restrict__ ps, const float* __restrict__ sign,
                                   unsigned long long* __restrict__ dec, float* __restrict__ pm_out,
                                   const int start0) {
    // one block per row, S = blockDim.x threads (one per state, S <= 64)
    const int S = blockDim.x;
    const int s = threadIdx.x;
    const int row = blockIdx.x;
    __shared__ float pm[64];
    __shared__ float nl[8];
    __shared__ unsigned long long bits;
    pm[s] = (start0 && s != 0) ? -1e30f : 0.0f;
    const int p0 = ps[2 * s], p1 = ps[2 * s + 1];
    float sg0[8], sg1[8];
    for (int i = 0; i < n; ++i) { sg0[i] = sign[(2 * s) * n + i]; sg1[i] = sign[(2 * s + 1) * n + i]; }
    const float* L = llr + (size_t)row * T * n;
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        if (s < n) nl[s] = L[(size_t)t * n + s];
        if (s == 0) bits = 0ULL;
        __syncthreads();
        float b0 = 0.f, b1 = 0.f;
        for (int i = 0; i < n; ++i) { b0 += sg0[i] * nl[i]; b1 += sg1[i] * nl[i]; }
        float c0 = pm[p0] + b0, c1 = pm[p1] + b1;
        int ch = c1 > c0;
        float v = ch ? c1 : c0;
        if (ch) atomicOr(&bits, 1ULL << s);
        __syncthreads();
        pm[s] = v;
        __syncthreads();
        if ((t & 31) == 31) {
            // renormalise: subtract state 0's metric (any common offset keeps the decisions)
            float ref = pm[0];
            __syncthreads();
            pm[s] -= ref;
            __syncthreads();
        }
        if (s == 0) dec[(size_t)t * gridDim.x + row] = bits;
    }
    pm_out[(size_t)row * S + s] = pm[s];
}
"""


_TRACE_SRC = r"""
extern "C" __global__ void vit_trace(const unsigned long long* __restrict__ dec, const int T, const int B,
                                     const long long* __restrict__ t_end, const long long* __restrict__ s0,
                                     const int K, unsigned char* __restrict__ bits) {
    // one thread per row: serial traceback from state s0 at step t_end (bits at and after t_end are 0)
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;
    const int S = 1 << (K - 1);
    long long te = t_end[row];
    if (te > T) te = T;
    int s = (int)s0[row];
    unsigned char* out = bits + (size_t)row * T;
    for (long long t = T - 1; t >= te; --t) out[t] = 0;
    for (long long t = te - 1; t >= 0; --t) {
        int b = (int)((dec[(size_t)t * B + row] >> s) & 1ULL);
        out[t] = (unsigned char)(s >> (K - 2));
        s = ((s << 1) & (S - 1)) | b;
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    import cupy as cp
    return cp.RawKernel(_KERNEL_SRC, "vit_fwd")


@lru_cache(maxsize=1)
def _trace_kernel():
    import cupy as cp
    return cp.RawKernel(_TRACE_SRC, "vit_trace")


def _forward_cupy(llr3, ps, sign, start0: bool):
    """Same as _forward_numpy on the GPU: decisions (T, B) uint64 masks (bit s = choice of state s)."""
    import cupy as cp
    B, T, n = llr3.shape
    S = ps.shape[0]
    if S > 64 or n > 8:
        raise ValueError("the GPU kernel handles K <= 7 and rate >= 1/8")
    l = cp.ascontiguousarray(llr3.astype(cp.float32, copy=False))
    dec = cp.empty((T, B), dtype=cp.uint64)
    pm = cp.empty((B, S), dtype=cp.float32)
    ps_d = _on_xp(np.ascontiguousarray(ps.astype(np.int32)), cp, ("vit_ps", S))
    sg_d = _on_xp(np.ascontiguousarray(sign), cp, ("vit_sign", S, n, sign.tobytes()))
    if B and T:
        _kernel()((B,), (S,), (l, np.int32(T), np.int32(n), ps_d, sg_d, dec, pm, np.int32(1 if start0 else 0)))
    elif B:
        pm[:] = 0
        if start0:
            pm[:, 1:] = -1e30
    return dec, pm


def viterbi_batch(llr, n_bits: int | None = None, *, end=None, K: int = WIFI_K, gens: tuple = WIFI_GENS,
                  start_zero: bool = True):
    """Decode every row of `llr` (B, n T) (rate-1/n mother-code LLRs in output order, positive = 0, 0 = erased).
    `n_bits`: decode only the first n_bits steps (default T). `end`: None (free end: trace back from the best
    final state) or per-row steps (B,) int at which the encoder is in state 0 (trace back from state 0 there; bits
    at and after `end` are returned as 0). Returns (bits (B, n_bits) uint8, end_state (B,) int64 of the free-end
    traceback (0 when `end` is given), metric (B,) float32 = path metric / sum |llr| over the decoded steps
    (1 = every coded bit agrees with full confidence)) in the namespace of `llr`."""
    xp = xp_of(llr)
    gens = tuple(int(g) for g in gens)
    n = len(gens)
    ps, pu, sign = _trellis(int(K), gens)
    S = ps.shape[0]
    l2 = xp.asarray(llr).astype(xp.float32)
    if l2.ndim == 1:
        l2 = l2[None]
    B = l2.shape[0]
    T = l2.shape[1] // n if n_bits is None else int(n_bits)
    l3 = l2[:, : T * n].reshape(B, T, n)
    gpu = on_gpu(l3)
    if gpu:
        dec, pm = _forward_cupy(l3, ps, sign, start_zero)
    else:
        dec, pm = _forward_numpy(np.asarray(l3), ps, sign, start_zero)
    ps_x = _on_xp(ps, xp, ("vit_ps64", S))
    pu_x = _on_xp(pu, xp, ("vit_pu", S))
    rows = xp.arange(B)
    if end is None:
        s = xp.argmax(pm, axis=1).astype(xp.int64)
        end_state = s.copy()
        t_end = xp.full(B, T, dtype=xp.int64)
    else:
        t_end = xp.asarray(end).astype(xp.int64).reshape(B)
        s = xp.zeros(B, dtype=xp.int64)
        end_state = xp.zeros(B, dtype=xp.int64)
    if gpu:
        bits = xp.empty((B, T), dtype=xp.uint8)
        if B and T:
            _trace_kernel()(((B + 127) // 128,), (128,), (dec, np.int32(T), np.int32(B), xp.ascontiguousarray(t_end),
                                                           xp.ascontiguousarray(s), np.int32(K), bits))
    else:
        bits = np.zeros((B, T), dtype=np.uint8)
        for t in range(T - 1, -1, -1):
            active = t < t_end
            b = dec[t][rows, s].astype(np.int64)
            bits[:, t] = np.where(active, pu_x[s], 0).astype(np.uint8)
            s = np.where(active, ps_x[s, b], s)
    # path metric of the decided bits: re-encode and correlate (cheap, vectorised over steps)
    metric = _path_metric(l3, bits, t_end, K, gens, xp)
    return bits, end_state, metric


def _path_metric(l3, bits, t_end, K, gens, xp):
    """sum over decoded steps of sum_i (1 - 2 c_i) llr_i / sum |llr|, from re-encoding `bits` from state 0."""
    B, T, n = l3.shape
    if T == 0:
        return xp.zeros(B, dtype=xp.float32)
    b = bits.astype(xp.int32)
    pad = xp.zeros((B, K - 1), dtype=xp.int32)
    full = xp.concatenate([pad, b], axis=1)                         # u[t - K + 1 .. t]
    out = []
    for g in gens:
        taps = [(int(g) >> (K - 1 - j)) & 1 for j in range(K)]     # j = delay
        c = xp.zeros((B, T), dtype=xp.int32)
        for j, tp in enumerate(taps):
            if tp:
                c ^= full[:, K - 1 - j: K - 1 - j + T]
        out.append(c)
    coded = xp.stack(out, axis=-1).astype(xp.float32)               # (B, T, n)
    m = (xp.arange(T)[None, :] < t_end[:, None])[..., None]
    num = xp.where(m, (1.0 - 2.0 * coded) * l3, 0).sum(axis=(1, 2))
    den = xp.where(m, xp.abs(l3), 0).sum(axis=(1, 2))
    return xp.where(den > 0, num / xp.where(den > 0, den, 1), 0).astype(xp.float32)


def viterbi_tailbiting(llr, *, K: int = 7, gens: tuple = (0o133, 0o171, 0o165)):
    """Tail-biting decoding of every row of `llr` (B, n T) (LLRs, positive = bit 0) by the wrap-around Viterbi of
    `nacw.core.fec.viterbi.ConvCode.decode(tail_biting=True)` (three copies of the block, equal start metrics, the
    best final state, the middle copy's decisions), batched: one `viterbi_batch` call for all rows. Defaults: the LTE
    BCH / PBCH code (TS 36.212 5.1.3.1). Returns (bits (B, T) uint8, metric (B,) float32 = sum of (1 - 2 c) llr over
    the re-encoded tail-biting codeword / sum |llr|, ConvCode's metric). Path metrics run in float32 here and in
    float64 in ConvCode, so a near-tie can decide differently (measured in tests/dsp/test_device_coders.py)."""
    xp = xp_of(llr)
    gens = tuple(int(g) for g in gens)
    n = len(gens)
    l2 = xp.asarray(llr).astype(xp.float32)
    if l2.ndim == 1:
        l2 = l2[None]
    B = l2.shape[0]
    T = l2.shape[1] // n
    l2 = l2[:, : n * T]
    ext = xp.concatenate([l2, l2, l2], axis=1)
    bits3, _, _ = viterbi_batch(ext, K=int(K), gens=gens, start_zero=False)
    bits = xp.ascontiguousarray(bits3[:, T: 2 * T])
    # metric of the tail-biting codeword of the decided bits (the encoder starts in the state of the last K - 1 bits)
    b = bits.astype(xp.int32)
    full = xp.concatenate([b[:, T - (K - 1):], b], axis=1) if T >= K - 1 else b
    coded = []
    for g in gens:
        c = xp.zeros((B, T), dtype=xp.int32)
        for j in range(K):                                        # j = delay
            if (g >> (K - 1 - j)) & 1:
                c ^= full[:, K - 1 - j: K - 1 - j + T]
        coded.append(c)
    cw = xp.stack(coded, axis=-1).reshape(B, n * T).astype(xp.float32)
    num = ((1.0 - 2.0 * cw) * l2).sum(axis=1)
    den = xp.abs(l2).sum(axis=1)
    return bits, xp.where(den > 0, num / xp.where(den > 0, den, 1), 0).astype(xp.float32)


__all__ = ["viterbi_batch", "viterbi_tailbiting", "WIFI_K", "WIFI_GENS"]
