"""Batched Reed-Solomon decoding over GF(2^8): thousands of codewords at once, on NumPy or CuPy.

    dec = RsBatch(0x11D, fcr=0, nroots=20)                 # ATSC RS(207,187) (A/53; gr-dtv atsc_rs_decoder)
    fixed, n_err = dec.decode(words)                       # words (P, n) uint8 -> (P, n) uint8, (P,) int (-1: failure)

The same code as `rs.ReedSolomon` (errors-only Berlekamp-Massey, Chien search, Forney), written over arrays so one
call decodes a whole capture's packets: the syndromes are one GF(2) matrix product (a multiplication by a constant
of GF(2^8) is linear over GF(2), so the 2 t syndrome bytes are a fixed (8 n x 16 t) bit matrix applied to the word's
bits: `gf2.syndromes`), and the words with a non-zero syndrome go through a Berlekamp-Massey iteration vectorised over
the words (2 t steps), a Chien search over every position of every word and Forney's formula, all as table look-ups
(exp / log of the field) on integer arrays. A corrected word is accepted only when its syndrome is zero again and
the number of roots found equals the degree of the error locator (<= t); otherwise n_err = -1.

Conventions (as rs.ReedSolomon and Phil Karn's init_rs_char): symbol 0 of a word is the highest-order coefficient;
a shortened code (n < 255) has virtual leading zeros; the generator's roots are alpha^(fcr + i), i < nroots
(prim = 1). Checked against `rs.ReedSolomon` on random words with 0 .. t + 2 errors (tests/engines/test_atsc_chain.py).
Integrity of a decode with e corrections: `rs.decode_bits(n, k, 8, e)`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import xp_of
from . import gf2


@lru_cache(maxsize=8)
def _tables(prim_poly: int):
    exp = np.zeros(512, dtype=np.int32)
    log = np.full(256, -1, dtype=np.int32)
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= prim_poly
    exp[255:510] = exp[:255]
    exp.setflags(write=False)
    log.setflags(write=False)
    return exp, log


def _gf_mul_const_matrix(c: int, exp, log) -> np.ndarray:
    """(8, 8) 0/1: column j = bits (MSB first) of c * x^j ... as the map v -> c v on bit vectors (MSB first)."""
    M = np.zeros((8, 8), dtype=np.uint8)
    for j in range(8):                       # input bit j (MSB first) = basis element 2^(7 - j)
        v = 1 << (7 - j)
        p = 0 if c == 0 else int(exp[(int(log[c]) + int(log[v])) % 255])
        for i in range(8):
            M[i, j] = (p >> (7 - i)) & 1
    return M


@lru_cache(maxsize=16)
def _syndrome_matrix_host(prim_poly: int, fcr: int, nroots: int, n: int) -> np.ndarray:
    """H (8 nroots, 8 n) uint8 over GF(2): bits (MSB first per byte) of the word -> bits of S_0 .. S_{nroots-1}."""
    exp, log = _tables(prim_poly)
    H = np.zeros((8 * nroots, 8 * n), dtype=np.uint8)
    for i in range(nroots):
        for j in range(n):
            e = (fcr + i) * (n - 1 - j)
            c = int(exp[e % 255])
            H[8 * i: 8 * i + 8, 8 * j: 8 * j + 8] = _gf_mul_const_matrix(c, exp, log)
    H.setflags(write=False)
    return H


class RsBatch:
    """Errors-only decoder of RS(n, n - nroots) over GF(256) for a batch of words of one length n."""

    def __init__(self, prim_poly: int = 0x11D, fcr: int = 0, nroots: int = 20):
        self.poly, self.fcr, self.nroots = int(prim_poly), int(fcr), int(nroots)
        self.t = self.nroots // 2
        self._exp, self._log = _tables(self.poly)

    # ---------------------------------------------------------------------------------------------- helpers
    def _xp_tables(self, xp):
        if xp is np:
            return self._exp, self._log
        return _dev_tables(self.poly)

    def syndromes(self, words):
        """(P, n) uint8 -> (P, nroots) int32 syndrome bytes S_i = w(alpha^(fcr + i))."""
        xp = xp_of(words)
        P, n = words.shape
        H = _syndrome_matrix_host(self.poly, self.fcr, self.nroots, int(n))
        sh = xp.arange(8, dtype=xp.uint8)[::-1]
        bits = ((words.astype(xp.uint8)[:, :, None] >> sh) & 1).reshape(P, 8 * n)     # MSB first per byte
        sb = gf2.syndromes(bits, H if xp is np else _dev_H(self.poly, self.fcr, self.nroots, int(n)))
        w = (1 << sh.astype(xp.int32))
        return (sb.reshape(P, self.nroots, 8).astype(xp.int32) * w).sum(axis=2).astype(xp.int32)

    def decode(self, words, fused: bool = False):
        """Decode every row. Returns (corrected words (P, n) uint8, n_err (P,) int32: symbols corrected, -1 = failure).
        `fused` (phase 8F3, used by ATSC): on CuPy every word goes through one kernel (`_correct_fused`, one thread per
        word: the same Berlekamp-Massey / Chien / Forney arithmetic as `_correct`, exact integer arithmetic, so the
        results are identical) instead of the vectorised loops' ~2 800 launches and the read that selects the words
        with a non-zero syndrome. NumPy, or fused=False: the vectorised decoder."""
        xp = xp_of(words)
        words = xp.asarray(words).astype(xp.uint8)
        P, n = words.shape
        out = words.copy()
        nerr = xp.zeros(P, dtype=xp.int32)
        if P == 0:
            return out, nerr
        S = self.syndromes(words)
        if fused and xp is not np:
            return self._correct_fused(words, S)
        bad = xp.nonzero(S.any(axis=1))[0]
        if int(bad.size) == 0:
            return out, nerr
        fixed, ne = self._correct(words[bad], S[bad])
        out[bad] = fixed
        nerr[bad] = ne
        return out, nerr

    # ---------------------------------------------------------------------------------------------- the decoder
    def _correct(self, w, S):
        xp = xp_of(w)
        exp, log = self._xp_tables(xp)
        Q, n = w.shape
        T = self.nroots

        def mul(a, b):
            z = (a == 0) | (b == 0)
            return xp.where(z, 0, exp[(log[xp.where(a == 0, 1, a)] + log[xp.where(b == 0, 1, b)]) % 255]).astype(xp.int32)

        def div(a, b):                      # b != 0 where used
            z = (a == 0) | (b == 0)
            return xp.where(z, 0, exp[(log[xp.where(a == 0, 1, a)] - log[xp.where(b == 0, 1, b)]) % 255]).astype(xp.int32)

        # Berlekamp-Massey, vectorised over the words (rs.ReedSolomon.decode, same recurrences)
        lam = xp.zeros((Q, T + 1), dtype=xp.int32)
        lam[:, 0] = 1
        b = lam.copy()
        L = xp.zeros(Q, dtype=xp.int32)
        m = xp.ones(Q, dtype=xp.int32)
        bb = xp.ones(Q, dtype=xp.int32)
        kk = xp.arange(T + 1, dtype=xp.int32)
        for r in range(T):
            d = xp.zeros(Q, dtype=xp.int32)
            for i in range(r + 1):
                d ^= mul(lam[:, i], S[:, r - i])
            nz = d != 0
            coef = div(d, bb)
            src = kk[None, :] - m[:, None]
            shifted = xp.where(src >= 0, xp.take_along_axis(b, xp.clip(src, 0, T), axis=1), 0)
            nl = lam ^ mul(coef[:, None], shifted)
            grow = nz & (2 * L <= r)
            b = xp.where(grow[:, None], lam, b)
            bb = xp.where(grow, d, bb)
            L = xp.where(grow, r + 1 - L, L)
            m = xp.where(grow, 1, m + 1)
            lam = xp.where(nz[:, None], nl, lam)
        deg = xp.max(xp.where(lam != 0, kk[None, :], 0), axis=1)
        # Chien search over the positions of the (shortened) word: position j is the coefficient of x^(n-1-j)
        e = (n - 1 - xp.arange(n, dtype=xp.int32))                                    # (n,)
        val = xp.zeros((Q, n), dtype=xp.int32)
        for k in range(T + 1):
            ck = lam[:, k]
            term = xp.where(ck[:, None] == 0, 0,
                            exp[(log[xp.where(ck == 0, 1, ck)][:, None] - (e[None, :] * k)) % 255])
            val ^= term.astype(xp.int32)
        root = val == 0
        nroot = root.sum(axis=1).astype(xp.int32)
        ok = (deg >= 1) & (deg <= self.t) & (nroot == deg)
        # Forney: Omega = S Lambda mod x^T; e_j = X^(1 - fcr) Omega(X^-1) / Lambda'(X^-1), X = alpha^(n-1-j)
        om = xp.zeros((Q, T), dtype=xp.int32)
        for k in range(T + 1):
            if k >= T:
                break
            prod = mul(lam[:, k][:, None], S[:, : T - k])
            om[:, k:] ^= prod
        num = xp.zeros((Q, n), dtype=xp.int32)
        for k in range(T):
            ck = om[:, k]
            num ^= xp.where(ck[:, None] == 0, 0,
                            exp[(log[xp.where(ck == 0, 1, ck)][:, None] - (e[None, :] * k)) % 255]).astype(xp.int32)
        den = xp.zeros((Q, n), dtype=xp.int32)
        for k in range(1, T + 1, 2):
            ck = lam[:, k]
            den ^= xp.where(ck[:, None] == 0, 0,
                            exp[(log[xp.where(ck == 0, 1, ck)][:, None] - (e[None, :] * (k - 1))) % 255]).astype(xp.int32)
        okd = ~(root & (den == 0)).any(axis=1)
        q = div(num, xp.where(den == 0, 1, den))
        xf = exp[(e * (1 - self.fcr)) % 255][None, :]                                    # X^(1 - fcr)
        mag = mul(xp.broadcast_to(xf, q.shape), q)
        fixed = w.astype(xp.int32) ^ xp.where(root, mag, 0)
        fixed = fixed.astype(xp.uint8)
        ok &= okd
        S2 = self.syndromes(fixed)
        ok &= ~S2.any(axis=1)
        ne = xp.where(ok, deg, -1).astype(xp.int32)
        fixed = xp.where(ok[:, None], fixed, w)
        return fixed, ne


    def _correct_fused(self, w, S):
        """`_correct` (and the clean words' pass-through of `decode`) for every word in one CUDA kernel."""
        import cupy as cp
        Q, n = w.shape
        T = self.nroots
        if T > 64:
            raise ValueError("the fused RS kernel handles up to 64 roots")
        exp, log = _dev_tables(self.poly)
        fixed = cp.ascontiguousarray(w.copy())
        ne = cp.empty(Q, dtype=cp.int32)
        threads = 128
        _rs_kernel()(((Q + threads - 1) // threads,), (threads,),
                     (fixed, cp.ascontiguousarray(S.astype(cp.int32)), exp, log, np.int32(Q), np.int32(n), np.int32(T),
                      np.int32(self.t), np.int32(self.fcr), ne))
        return fixed, ne


_RS_SRC = r"""
// RsBatch._correct for one word per thread (phase 8F3): errors-only Berlekamp-Massey over the syndromes, Chien search,
// Forney, then the syndromes of the corrected word must vanish; a word whose syndromes are all zero is clean (0
// corrections). Integer GF(2^8) arithmetic through the exp (512) / log (256) tables, so the result is the vectorised
// decoder's exactly. ne = corrections, -1 = failure (the word is then left as it was).
__device__ __forceinline__ int gmul(const int a, const int b, const int* ex, const int* lg) {
    return (a == 0 || b == 0) ? 0 : ex[(lg[a] + lg[b]) % 255];
}
__device__ __forceinline__ int gdiv(const int a, const int b, const int* ex, const int* lg) {
    return (a == 0 || b == 0) ? 0 : ex[((lg[a] - lg[b]) % 255 + 255) % 255];
}
__device__ __forceinline__ int gpow(const int c, const int e, const int* ex, const int* lg) {   // c * alpha^-e
    return c == 0 ? 0 : ex[((lg[c] - e) % 255 + 255) % 255];
}
extern "C" __global__ void rs_correct(unsigned char* __restrict__ w, const int* __restrict__ S_all,
                                      const int* __restrict__ ex, const int* __restrict__ lg, const int Q, const int n,
                                      const int T, const int t, const int fcr, int* __restrict__ ne) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    const int* S = S_all + (long long)q * T;
    unsigned char* x = w + (long long)q * n;
    int any = 0;
    for (int i = 0; i < T; ++i) any |= S[i];
    if (!any) { ne[q] = 0; return; }
    int lam[65], bp[65], nl[65], om[64];
    for (int k = 0; k <= T; ++k) { lam[k] = 0; bp[k] = 0; }
    lam[0] = 1; bp[0] = 1;
    int L = 0, m = 1, bb = 1;
    for (int r = 0; r < T; ++r) {
        int d = 0;
        for (int i = 0; i <= r; ++i) d ^= gmul(lam[i], S[r - i], ex, lg);
        const int coef = gdiv(d, bb, ex, lg);
        for (int k = 0; k <= T; ++k) {
            const int src = k - m;
            const int sh = src >= 0 ? bp[src] : 0;
            nl[k] = lam[k] ^ gmul(coef, sh, ex, lg);
        }
        const bool nz = d != 0;
        const bool grow = nz && (2 * L <= r);
        if (grow) { for (int k = 0; k <= T; ++k) bp[k] = lam[k]; bb = d; L = r + 1 - L; m = 1; } else { m = m + 1; }
        if (nz) for (int k = 0; k <= T; ++k) lam[k] = nl[k];
    }
    int deg = 0;
    for (int k = 0; k <= T; ++k) if (lam[k] != 0) deg = k;
    for (int k = 0; k < T; ++k) om[k] = 0;
    for (int k = 0; k < T; ++k)
        for (int i = 0; i < T - k; ++i) om[k + i] ^= gmul(lam[k], S[i], ex, lg);
    // Chien and Forney over the positions; the corrected word's syndromes from the error values (linear)
    int nroot = 0, okd = 1;
    int S2[64];
    for (int i = 0; i < T; ++i) S2[i] = S[i];
    int emag[64], epos[64];
    int ne_ = 0;
    for (int j = 0; j < n; ++j) {
        const int e = n - 1 - j;
        int val = 0;
        for (int k = 0; k <= T; ++k) val ^= gpow(lam[k], (e * k) % 255, ex, lg);
        if (val != 0) continue;
        ++nroot;
        int num = 0, den = 0;
        for (int k = 0; k < T; ++k) num ^= gpow(om[k], (e * k) % 255, ex, lg);
        for (int k = 1; k <= T; k += 2) den ^= gpow(lam[k], (e * (k - 1)) % 255, ex, lg);
        if (den == 0) okd = 0;
        const int qv = gdiv(num, den == 0 ? 1 : den, ex, lg);
        const int xf = ex[(((e * (1 - fcr)) % 255) + 255) % 255];
        const int mag = gmul(xf, qv, ex, lg);
        if (ne_ < 64) { emag[ne_] = mag; epos[ne_] = e; }
        ++ne_;
    }
    bool ok = (deg >= 1) && (deg <= t) && (nroot == deg) && okd;
    if (ok) {
        for (int u = 0; u < ne_ && u < 64; ++u)
            for (int i = 0; i < T; ++i)                   // S_i += mag alpha^((fcr + i) e)
                S2[i] ^= gmul(emag[u], ex[(((fcr + i) * epos[u]) % 255 + 255) % 255], ex, lg);
        for (int i = 0; i < T; ++i) if (S2[i] != 0) ok = false;
    }
    if (ok) for (int u = 0; u < ne_; ++u) x[n - 1 - epos[u]] ^= (unsigned char)emag[u];
    ne[q] = ok ? deg : -1;
}
"""


@lru_cache(maxsize=1)
def _rs_kernel():
    import cupy as cp
    return cp.RawKernel(_RS_SRC, "rs_correct")


@lru_cache(maxsize=4)
def _dev_tables(poly: int):
    import cupy as cp
    exp, log = _tables(poly)
    return cp.asarray(exp), cp.asarray(log)


@lru_cache(maxsize=8)
def _dev_H(poly: int, fcr: int, nroots: int, n: int):
    import cupy as cp
    return cp.asarray(_syndrome_matrix_host(poly, fcr, nroots, n))
