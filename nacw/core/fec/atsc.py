"""ATSC 1.0 (8-VSB) forward error correction, receive side: 12-way trellis decoding, byte de-interleaving,
RS(207,187), de-randomising; batched on NumPy or CuPy.

    sym (B, n_dseg, 828) equalised data symbols (levels +-1 .. +-7), d0 = data-segment index of row 0 (from a field start)
    dib = trellis_decode(sym, d0)                    -> bytes (B, n_dseg, 207) uint8 (interleaved RS bytes), ok mask
    pk = deinterleave(bytes, ok, d0)                 -> RS words (B, P, 207), complete mask, packet index from a field start
    words, n_err = RsBatch(0x11D, 0, 20).decode(...) (fec/rs_batch.py)
    ts = derandomize(words[..., :187], k_packet)     -> 188-byte MPEG-2 TS packets (0x47 restored)

Transmit chain (A/53 Part 2; constants from GNU Radio gr-dtv, which the catalog record `atsc_tv` cites because the
A/53 PDFs were not reachable): randomiser (16-bit LFSR, reset at every field) -> RS(207,187) over GF(256), poly
0x11D, first root alpha^0, 20 roots -> convolutional byte interleaver (52 branches, branch c holds 4 c bytes) -> 12
interleaved rate-2/3 trellis encoders (X2 precoded, X1 through a 4-state rate-1/2 code) -> 8 levels.

Trellis code (gr-dtv atsc_basic_trellis_encoder next_state / out_symbol tables, 8 states = precoder bit + 2 code
bits; decoded here into the explicit form and checked against the table in the tests): input dibit (X2, X1) =
bits 7:6, 5:4, 3:2, 1:0 of a byte (MSB first); Z2 = X2 xor P, P' = Z2 (the precoder); Z1 = X1; Z0 = D0; D0' = X1 xor
D1, D1' = D0; level = 2 (4 Z2 + 2 Z1 + Z0) - 7. The decoder runs the 4-state (D1, D0) trellis with the two Z2 levels
of each (Z1, Z0) subset as parallel branches (squared Euclidean metric), then the post-coder X2 = Z2 xor Z2_prev of
the same encoder (gr-dtv atsc_single_viterbi). Each encoder stream is decoded in chunks of `chunk` symbols with
`overlap` symbols of run-in and run-out on both sides (sliding-window Viterbi, all chunks of all rows as one batch:
the paths of this 4-state code merge within ~20 symbols; gr-dtv keeps a 32-symbol traceback).

Trellis-to-byte map (gr-dtv atsc_trellis_encoder_impl encode_helper): over a group of 12 data segments (aligned to
the field: 312 = 26 x 12), the 12 x 207 interleaved bytes are loaded 12 at a time into the 12 encoders (starting at
encoder 0, the start bumped by 4 at every segment sync), each byte giving 4 dibits on its encoder; the output
symbols visit the encoders in turn. `trellis_map()` replays that loop on indices only.

De-interleaver: transmitted byte t (counted from the first data byte of a field, data segments only, 207 bytes each)
carries original byte p = t - 208 (t mod 52) (branch c = t mod 52 delays by 52 x 4 c bytes; a field's 64584 bytes are a
multiple of 52, so the commutator is 0 at every field start). Original byte p is byte p mod 207 of RS packet p // 207.

De-randomiser (gr-dtv atsc_randomize): Galois LFSR, state preload 0x018F (0xF180 bit-reversed), clock: if state & 1:
state = ((state ^ 0xA638) >> 1) | 0x8000 else state >>= 1; output byte bits 0..7 from state bits 0x8000, 0x2000,
0x1000, 0x0200, 0x0020, 0x0010, 0x0008, 0x0004; reset at the first data segment of every field, clocked once per data
byte of the 312 packets (187 bytes each; the MPEG sync byte 0x47 is not sent and is restored).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import xp_of

N_CODERS = 12
SEG_DATA_SYMBOLS = 828
SEG_BYTES = 207                 # RS-encoded packet = one data segment
RS_K = 187
DATA_SEGMENTS = 312             # per field
FIELD_BYTES = DATA_SEGMENTS * SEG_BYTES          # 64584 = 1242 x 52
INTERLEAVE_I, INTERLEAVE_J = 52, 4
RS_POLY, RS_FCR, RS_NROOTS = 0x11D, 0, 20
TS_SYNC = 0x47

# gr-dtv atsc_basic_trellis_encoder: index = (state << 2) + dibit
GR_NEXT_STATE = (0, 1, 4, 5, 2, 3, 6, 7, 1, 0, 5, 4, 3, 2, 7, 6, 4, 5, 0, 1, 6, 7, 2, 3, 5, 4, 1, 0, 7, 6, 3, 2)
GR_OUT_SYMBOL = (0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7, 4, 6, 0, 2, 5, 7, 1, 3, 4, 6, 0, 2, 5, 7, 1, 3)


# ============================================================================================ trellis map
@lru_cache(maxsize=1)
def trellis_map():
    """For the 12 x 828 data symbols of a 12-segment group, in transmission order: (encoder (9936,), byte index in
    the group's 2484 interleaved bytes (9936,), bit shift 6 / 4 / 2 / 0 (9936,)) int64, read-only. Replays gr-dtv's
    encode_helper on indices (sync symbols left out)."""
    enc_of, byte_of, shift_of = [], [], []
    encoder = N_CODERS - 4
    skip = False
    out = 0
    next_seg = 0
    src = [0] * N_CODERS
    for chunk in range(0, SEG_BYTES * N_CODERS, N_CODERS):
        if out >= next_seg:
            encoder = (encoder + 4) % N_CODERS
            skip = True
        for i in range(N_CODERS):
            src[encoder] = chunk + i
            encoder = (encoder + 1) % N_CODERS
        for shift in (6, 4, 2, 0):
            if out >= next_seg:
                out += 4                                   # the segment sync
                next_seg = out + SEG_DATA_SYMBOLS
                if not skip:
                    encoder = (encoder + 4) % N_CODERS
                skip = False
            for _ in range(N_CODERS):
                enc_of.append(encoder)
                byte_of.append(src[encoder])
                shift_of.append(shift)
                out += 1
                encoder = (encoder + 1) % N_CODERS
    arrs = tuple(np.asarray(a, dtype=np.int64) for a in (enc_of, byte_of, shift_of))
    for a in arrs:
        a.setflags(write=False)
    return arrs


@lru_cache(maxsize=1)
def encoder_streams():
    """(12, 828) int64: for each encoder, the group positions (0 .. 9935) of its symbols in time order."""
    enc, _, _ = trellis_map()
    idx = np.stack([np.nonzero(enc == e)[0] for e in range(N_CODERS)])
    idx.setflags(write=False)
    return idx


# ============================================================================================ Viterbi
# 4-state trellis (D1, D0), state s = 2 D1 + D0. Into state s' = (D1', D0') come the states p = (b, D1') for b = 0, 1
# with X1 = D0' xor b; the subset of the branch is (Z1, Z0) = (X1, D1'), index 2 Z1 + Z0.
_PRED = np.array([[2 * b + (s >> 1) for b in (0, 1)] for s in range(4)], dtype=np.int64)            # (4, 2)
_SUB = np.array([[2 * ((s & 1) ^ b) + (s >> 1) for b in (0, 1)] for s in range(4)], dtype=np.int64)   # (4, 2)
_X1 = np.array([[(s & 1) ^ b for b in (0, 1)] for s in range(4)], dtype=np.uint8)                   # (4, 2)
_LEV0 = np.array([2 * (2 * z1 + z0) - 7 for z1 in (0, 1) for z0 in (0, 1)], dtype=np.float32)       # Z2 = 0


def branch_metrics(y, valid=None):
    """(..., T) equalised symbols -> (metric (..., T, 4) float32, z2 (..., T, 4) uint8): for each subset (Z1, Z0) the
    squared distance to the nearer of its two levels and which (Z2). Invalid symbols cost 0 on every branch."""
    xp = xp_of(y)
    lev0 = xp.asarray(_LEV0)
    d0 = (y[..., None] - lev0) ** 2
    d1 = (y[..., None] - (lev0 + 8.0)) ** 2
    z2 = (d1 < d0).astype(xp.uint8)
    m = xp.minimum(d0, d1).astype(xp.float32)
    if valid is not None:
        m = xp.where(valid[..., None], m, 0).astype(xp.float32)
    return m, z2


def viterbi_rows(y, valid=None):
    """Plain Viterbi over each row of y (R, T) (start in any state, end in the best one). Returns (X2 X1 dibits
    (R, T) uint8 with X2 from the post-coder (the first symbol's X2 uses Z2_prev = 0), Z2 (R, T) uint8, mean path metric
    per symbol (R,) float32)."""
    xp = xp_of(y)
    R, T = y.shape
    bm, z2 = branch_metrics(y, valid)
    pred, sub = xp.asarray(_PRED), xp.asarray(_SUB)
    pm = xp.zeros((R, 4), dtype=xp.float32)
    dec = xp.zeros((T, R, 4), dtype=xp.uint8)
    for t in range(T):
        b_t = bm[:, t, :]                                         # (R, 4)
        c0 = pm[:, pred[:, 0]] + b_t[:, sub[:, 0]]
        c1 = pm[:, pred[:, 1]] + b_t[:, sub[:, 1]]
        ch = c1 < c0
        dec[t] = ch
        pm = xp.where(ch, c1, c0)
        if (t & 63) == 63:
            pm = pm - pm.min(axis=1, keepdims=True)
    rows = xp.arange(R)
    s = xp.argmin(pm, axis=1)
    metric = (pm.min(axis=1) / max(T, 1)).astype(xp.float32)
    x1 = xp.zeros((R, T), dtype=xp.uint8)
    zz = xp.zeros((R, T), dtype=xp.uint8)
    X1 = xp.asarray(_X1)
    for t in range(T - 1, -1, -1):
        b = dec[t][rows, s].astype(xp.int64)
        sb = sub[s, b]
        x1[:, t] = X1[s, b]
        zz[:, t] = z2[rows, t, sb]
        s = pred[s, b]
    prev = xp.concatenate([xp.zeros((R, 1), dtype=xp.uint8), zz[:, :-1]], axis=1)
    return ((zz ^ prev) << 1 | x1).astype(xp.uint8), zz, metric


def viterbi_streams(y, valid=None, chunk: int = 512, overlap: int = 48, max_rows: int = 8192):
    """Sliding-window Viterbi over long streams y (M, T): every stream cut into chunks of `chunk` symbols with
    `overlap` symbols on both sides, all chunks decoded as one batch (`viterbi_rows`), the middle kept. The post-coder
    is applied on the joined Z2 decisions. Returns (dibits (M, T) uint8 X2 X1, Z2 (M, T) uint8).

    On CuPy the chunks are decoded by one kernel (phase 8F3, `_chunks_gpu`: one thread per chunk runs viterbi_rows'
    recursion and traceback over its chunk, with NumPy's float32 arithmetic operation for operation), instead of the
    step loop's ~14 launches per trellis step; the decisions are identical (tests/engines/test_atsc_chain.py)."""
    xp = xp_of(y)
    M, T = y.shape
    n_ch = max(1, -(-T // chunk))
    if xp is not np and M and T:
        z2, x1 = _chunks_gpu(y, valid, n_ch, int(chunk), int(overlap))
        prev = xp.concatenate([xp.zeros((M, 1), dtype=xp.uint8), z2[:, :-1]], axis=1)
        return (((z2 ^ prev) << 1) | x1).astype(xp.uint8), z2
    L = chunk + 2 * overlap
    starts = xp.arange(n_ch, dtype=xp.int64) * chunk - overlap                # (n_ch,)
    pos = starts[:, None] + xp.arange(L, dtype=xp.int64)[None, :]             # (n_ch, L)
    inb = (pos >= 0) & (pos < T)
    posc = xp.clip(pos, 0, T - 1)
    ok = valid if valid is not None else xp.ones((M, T), dtype=bool)
    Y = y[:, posc].reshape(M * n_ch, L)
    V = (ok[:, posc] & inb[None, :, :]).reshape(M * n_ch, L)
    zz = xp.zeros((M * n_ch, chunk), dtype=xp.uint8)
    xx = xp.zeros((M * n_ch, chunk), dtype=xp.uint8)
    for r0 in range(0, M * n_ch, max_rows):
        dib, z2, _ = viterbi_rows(Y[r0: r0 + max_rows], V[r0: r0 + max_rows])
        zz[r0: r0 + max_rows] = z2[:, overlap: overlap + chunk]
        xx[r0: r0 + max_rows] = dib[:, overlap: overlap + chunk] & 1
    z2 = zz.reshape(M, n_ch * chunk)[:, :T]
    x1 = xx.reshape(M, n_ch * chunk)[:, :T]
    prev = xp.concatenate([xp.zeros((M, 1), dtype=xp.uint8), z2[:, :-1]], axis=1)
    return (((z2 ^ prev) << 1) | x1).astype(xp.uint8), z2


_VIT_SRC = r"""
// One thread per chunk of one encoder stream: viterbi_rows (this module) on the symbols chunk * c - overlap ..
// chunk * (c + 1) + overlap - 1 of stream m (positions clipped to the stream as viterbi_streams gathers them; positions
// outside it, or invalid, cost 0 on every branch), the middle `chunk` decisions written out. Every float operation is
// the NumPy expression's, in the same order and in IEEE single precision without contraction (the module is compiled
// with --fmad=false): d = y - level, d * d, the minimum, pm + metric, the strict `c1 < c0`, renormalisation by the
// minimum every 64 steps, the first minimum at the end; so the decisions equal the host's bit for bit.
extern "C" __global__ void atsc_vit_chunks(const float* __restrict__ ys, const unsigned char* __restrict__ vs,
                                           const int M, const int T, const int n_ch, const int chunk, const int overlap,
                                           unsigned char* __restrict__ dec, unsigned char* __restrict__ z2o,
                                           unsigned char* __restrict__ x1o) {
    const long long R = (long long)M * n_ch;
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const int m = (int)(r / n_ch), c = (int)(r % n_ch);
    const int L = chunk + 2 * overlap;
    const long long start = (long long)c * chunk - overlap;
    const float* y = ys + (long long)m * T;
    const unsigned char* v = vs + (long long)m * T;
    // trellis: into state s come pred[s][b] (b = 0, 1) on subset sub[s][b] with X1 = x1t[s][b]
    const int pred[4][2] = {{0, 2}, {0, 2}, {1, 3}, {1, 3}};
    const int sub[4][2] = {{0, 2}, {2, 0}, {1, 3}, {3, 1}};
    const int x1t[4][2] = {{0, 1}, {1, 0}, {0, 1}, {1, 0}};
    const float lev0[4] = {-7.0f, -5.0f, -3.0f, -1.0f};
    float pm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < L; ++t) {
        long long p = start + t;
        const bool inb = (p >= 0) && (p < T);
        if (p < 0) p = 0;
        if (p > T - 1) p = T - 1;
        const float yv = y[p];
        const bool ok = inb && (v[p] != 0);
        float bm[4];
        unsigned char zb = 0;
        for (int j = 0; j < 4; ++j) {
            const float a0 = __fsub_rn(yv, lev0[j]);
            const float a1 = __fsub_rn(yv, __fadd_rn(lev0[j], 8.0f));
            const float d0 = __fmul_rn(a0, a0);
            const float d1 = __fmul_rn(a1, a1);
            if (d1 < d0) zb |= (unsigned char)(1u << j);
            bm[j] = ok ? fminf(d0, d1) : 0.0f;
        }
        float np_[4];
        unsigned char db = 0;
        for (int s = 0; s < 4; ++s) {
            const float c0 = __fadd_rn(pm[pred[s][0]], bm[sub[s][0]]);
            const float c1 = __fadd_rn(pm[pred[s][1]], bm[sub[s][1]]);
            const bool ch = c1 < c0;
            if (ch) db |= (unsigned char)(1u << s);
            np_[s] = ch ? c1 : c0;
        }
        for (int s = 0; s < 4; ++s) pm[s] = np_[s];
        if ((t & 63) == 63) {
            const float mn = fminf(fminf(pm[0], pm[1]), fminf(pm[2], pm[3]));
            for (int s = 0; s < 4; ++s) pm[s] = __fsub_rn(pm[s], mn);
        }
        dec[(long long)t * R + r] = (unsigned char)(db | (zb << 4));
    }
    int s = 0;
    for (int k = 1; k < 4; ++k) if (pm[k] < pm[s]) s = k;          // the first minimum (argmin)
    const long long o = (long long)m * n_ch * chunk + (long long)c * chunk;
    for (int t = L - 1; t >= 0; --t) {
        const unsigned char d = dec[(long long)t * R + r];
        const int b = (d >> s) & 1;
        const int sb = sub[s][b];
        if (t >= overlap && t < overlap + chunk) {
            z2o[o + t - overlap] = (unsigned char)((d >> (4 + sb)) & 1);
            x1o[o + t - overlap] = (unsigned char)x1t[s][b];
        }
        s = pred[s][b];
    }
}
"""


@lru_cache(maxsize=1)
def _vit_kernel():
    import cupy as cp
    return cp.RawModule(code=_VIT_SRC, options=("--fmad=false",)).get_function("atsc_vit_chunks")


def _chunks_gpu(y, valid, n_ch: int, chunk: int, overlap: int):
    """viterbi_streams' chunks on the GPU (one kernel): (Z2 (M, T), X1 (M, T)) uint8, the middle decisions of every chunk."""
    import cupy as cp
    M, T = y.shape
    ys = cp.ascontiguousarray(y.astype(cp.float32, copy=False))
    vs = (cp.ones((M, T), dtype=cp.uint8) if valid is None
          else cp.ascontiguousarray(valid.astype(cp.uint8, copy=False)))
    R = M * n_ch
    dec = cp.empty((chunk + 2 * overlap, R), dtype=cp.uint8)
    z2 = cp.empty((M, n_ch * chunk), dtype=cp.uint8)
    x1 = cp.empty((M, n_ch * chunk), dtype=cp.uint8)
    threads = 128
    _vit_kernel()(((R + threads - 1) // threads,), (threads,),
                  (ys, vs, np.int32(M), np.int32(T), np.int32(n_ch), np.int32(chunk), np.int32(overlap), dec, z2, x1))
    return z2[:, :T], x1[:, :T]


def trellis_decode(sym, d0: int, valid=None, chunk: int = 512, overlap: int = 48):
    """Equalised data symbols sym (B, n_dseg, 828) of consecutive data segments, the first being data segment d0
    counted from a field start (may be negative: data segments of the previous field) -> (interleaved bytes
    (B, n_dseg, 207) uint8, byte_ok (B, n_dseg, 207) bool: every symbol of the byte valid and its encoder stream
    decoded from a valid neighbourhood (the first symbol's post-coder needs the previous Z2), z2 reliability is not
    reported). The 12 encoder streams of every row are decoded as one batch."""
    xp = xp_of(sym)
    B, nd, _ = sym.shape
    g0 = int(np.floor(d0 / 12))                                   # first 12-segment group
    off = int(d0 - 12 * g0)                                       # data segments of the group before row 0
    G = -(-(off + nd) // 12)
    full = xp.zeros((B, G * 12, SEG_DATA_SYMBOLS), dtype=xp.float32)
    vfull = xp.zeros((B, G * 12, SEG_DATA_SYMBOLS), dtype=bool)
    full[:, off: off + nd] = sym.astype(xp.float32)
    vfull[:, off: off + nd] = True if valid is None else valid
    full = full.reshape(B, G, 12 * SEG_DATA_SYMBOLS)
    vfull = vfull.reshape(B, G, 12 * SEG_DATA_SYMBOLS)
    st = xp.asarray(encoder_streams())                            # (12, 828)
    ys = full[:, :, st].transpose(0, 2, 1, 3).reshape(B * 12, G * SEG_DATA_SYMBOLS)        # (B 12, G 828)
    vs = vfull[:, :, st].transpose(0, 2, 1, 3).reshape(B * 12, G * SEG_DATA_SYMBOLS)
    dib, _ = viterbi_streams(ys, vs, chunk=chunk, overlap=overlap)
    vprev = xp.concatenate([xp.zeros((B * 12, 1), dtype=bool), vs[:, :-1]], axis=1)
    good = vs & vprev
    dib = dib.reshape(B, 12, G, SEG_DATA_SYMBOLS).transpose(0, 2, 1, 3)          # (B, G, 12, 828)
    good = good.reshape(B, 12, G, SEG_DATA_SYMBOLS).transpose(0, 2, 1, 3)
    pos = xp.asarray(byte_positions())                            # (2484, 4) into the (12 x 828) encoder-major layout
    dflat = dib.reshape(B, G, 12 * SEG_DATA_SYMBOLS)
    gflat = good.reshape(B, G, 12 * SEG_DATA_SYMBOLS)
    out = ((dflat[:, :, pos[:, 0]] << 6) | (dflat[:, :, pos[:, 1]] << 4) | (dflat[:, :, pos[:, 2]] << 2)
           | dflat[:, :, pos[:, 3]]).astype(xp.uint8)
    okb = gflat[:, :, pos].all(axis=-1)
    out = out.reshape(B, G * 12, SEG_BYTES)[:, off: off + nd]
    okb = okb.reshape(B, G * 12, SEG_BYTES)[:, off: off + nd]
    return out, okb


@lru_cache(maxsize=1)
def byte_positions():
    """(2484, 4) int64: for every interleaved byte of a 12-segment group, the positions e * 828 + k (encoder e, its
    k-th symbol in time) of its dibits for the shifts 6, 4, 2, 0 (bits 7:6 first)."""
    st = encoder_streams()
    _, byte_of, shift_of = trellis_map()
    out = np.full((12 * SEG_BYTES, 4), -1, dtype=np.int64)
    for e in range(N_CODERS):
        for k in range(SEG_DATA_SYMBOLS):
            q = st[e, k]
            out[byte_of[q], (6 - shift_of[q]) // 2] = e * SEG_DATA_SYMBOLS + k
    assert (out >= 0).all()
    out.setflags(write=False)
    return out


# ============================================================================================ de-interleaver
def deinterleave(seg_bytes, byte_ok, d0: int):
    """Interleaved bytes of consecutive data segments (B, n_dseg, 207), the first being data segment d0 from a field
    start -> (RS words (B, P, 207) uint8, complete (B, P) bool: every byte present and decoded, packet index k (P,)
    int64 counted from that field start, so packet k lies in field k // 312 at position k % 312). Only packets whose
    bytes all fall inside the given segments are returned."""
    xp = xp_of(seg_bytes)
    B, nd, _ = seg_bytes.shape
    t0 = d0 * SEG_BYTES
    t1 = t0 + nd * SEG_BYTES                                          # transmitted bytes [t0, t1)
    # original byte p sits at t = p + 208 (p mod 52); packet k spans p = 207 k .. 207 k + 206
    k_lo = -(-t0 // SEG_BYTES)                                        # p >= t0 needed for every byte (t >= p)
    k_hi = (t1 - INTERLEAVE_I * INTERLEAVE_J * (INTERLEAVE_I - 1)) // SEG_BYTES   # t <= p + 10608 < t1
    ks = np.arange(k_lo, max(k_lo, k_hi), dtype=np.int64)
    if ks.size == 0:
        return xp.zeros((B, 0, SEG_BYTES), dtype=xp.uint8), xp.zeros((B, 0), dtype=bool), ks
    p = ks[:, None] * SEG_BYTES + np.arange(SEG_BYTES)[None, :]
    t = p + INTERLEAVE_I * INTERLEAVE_J * np.mod(p, INTERLEAVE_I)
    inside = (t >= t0) & (t < t1)
    ti = xp.asarray(np.clip(t - t0, 0, nd * SEG_BYTES - 1))
    flat = seg_bytes.reshape(B, -1)
    fok = byte_ok.reshape(B, -1)
    words = flat[:, ti]
    comp = (fok[:, ti] & xp.asarray(inside)[None]).all(axis=2)
    return words.astype(xp.uint8), comp, ks


# ============================================================================================ de-randomiser
@lru_cache(maxsize=1)
def randomizer_field_bytes() -> np.ndarray:
    """(312, 187) uint8: the randomiser bytes XORed onto the data bytes of the 312 packets of every field."""
    out = np.zeros(DATA_SEGMENTS * RS_K, dtype=np.uint8)
    st = 0x018F
    for i in range(out.size):
        o = 0
        for bit, mask in enumerate((0x8000, 0x2000, 0x1000, 0x0200, 0x0020, 0x0010, 0x0008, 0x0004)):
            if st & mask:
                o |= 1 << bit
        out[i] = o
        st = (((st ^ 0xA638) >> 1) | 0x8000) if st & 1 else (st >> 1)
    out = out.reshape(DATA_SEGMENTS, RS_K)
    out.setflags(write=False)
    return out


def derandomize(data187, ks):
    """RS-decoded data bytes (B, P, 187) of packets ks (P,) (from a field start) -> MPEG-2 TS packets (B, P, 188)
    with the 0x47 sync byte restored."""
    xp = xp_of(data187)
    prbs = xp.asarray(randomizer_field_bytes()[np.mod(np.asarray(ks), DATA_SEGMENTS)])
    d = data187.astype(xp.uint8) ^ prbs[None]
    sync = xp.full(d.shape[:-1] + (1,), TS_SYNC, dtype=xp.uint8)
    return xp.concatenate([sync, d], axis=-1)
