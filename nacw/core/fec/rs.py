"""Reed-Solomon codes over GF(2^m): systematic encoder and an errors-only decoder (Berlekamp-Massey, Chien, Forney).

One class covers every code the waveforms use, through the usual four parameters (as in Phil Karn's `init_rs_char`):

    field      GF(2^m) with primitive polynomial `prim_poly` (0x187 for UAT, 0x11D for DMR, 0x43 for P25's GF(64))
    nroots     n - k parity symbols
    fcr        first consecutive root of the generator: g(x) = prod_{i<nroots} (x - alpha^(prim*(fcr+i)))
    prim       step between the roots (1 for all codes here)

A shortened code (n < 2^m - 1) is handled by the virtual leading zeros of the full-length code. Symbols are
integers, the first symbol is the highest-order coefficient (the order of the bytes on air for UAT and DMR).

    rs = ReedSolomon(8, 0x187, 120, 1, 12)              # UAT basic ADS-B, RS(30,18)
    cw = rs.encode(msg18)                               # 18 data + 12 parity
    fixed, n_err = rs.decode(rx30)                      # (None, -1) when the word is not within t of a codeword

`false_accept_log2(n, k, q_bits, e)` is the strength of a decode that corrected e symbol errors: the
probability that a random word lies within distance e of some codeword is V_q(n, e) / q^(n - k), so a passed
decode is worth  (n - k) log2 q - log2 V_q(n, e)  bits of integrity (the full n - k symbols when e = 0).
Host code (protocol parsing): a few hundred bytes per frame.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


class GF2m:
    """GF(2^m) by exp / log tables of the primitive element alpha = x."""

    def __init__(self, m: int, prim_poly: int):
        self.m, self.poly = int(m), int(prim_poly)
        self.q = 1 << self.m
        self.n = self.q - 1
        exp = np.zeros(2 * self.q, dtype=np.int64)
        log = np.full(self.q, -1, dtype=np.int64)
        x = 1
        for i in range(self.n):
            exp[i] = x
            if log[x] != -1:
                raise ValueError(f"0x{prim_poly:X} is not primitive for GF(2^{m})")
            log[x] = i
            x <<= 1
            if x & self.q:
                x ^= self.poly
        exp[self.n: 2 * self.n] = exp[: self.n]
        self.exp, self.log = exp, log

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return int(self.exp[self.log[a] + self.log[b]])

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError
        if a == 0:
            return 0
        return int(self.exp[(self.log[a] - self.log[b]) % self.n])

    def pow_alpha(self, e: int) -> int:
        return int(self.exp[e % self.n])

    def inv(self, a: int) -> int:
        return self.div(1, a)

    def poly_eval(self, p: list[int], x: int) -> int:
        """p[0] is the highest-order coefficient."""
        y = 0
        for c in p:
            y = self.mul(y, x) ^ c
        return y


@lru_cache(maxsize=None)
def gf(m: int, prim_poly: int) -> GF2m:
    return GF2m(m, prim_poly)


class ReedSolomon:
    """RS(n, n - nroots) over GF(2^m); n defaults to the full length 2^m - 1, shortened codes just pass shorter words."""

    def __init__(self, m: int, prim_poly: int, fcr: int, prim: int, nroots: int):
        self.f = gf(m, prim_poly)
        self.fcr, self.prim, self.nroots = int(fcr), int(prim), int(nroots)
        g = [1]
        for i in range(self.nroots):
            root = self.f.pow_alpha(self.prim * (self.fcr + i))
            # g(x) <- g(x) (x - root): highest-order first
            ng = g + [0]
            for j in range(len(g)):
                ng[j + 1] ^= self.f.mul(g[j], root)
            g = ng
        self.gen = g                                   # nroots + 1 coefficients, gen[0] = 1

    # ---------------------------------------------------------------------------------- encode
    def parity(self, msg) -> list[int]:
        """The nroots parity symbols of `msg` (highest-order first): remainder of msg(x) x^nroots mod g(x)."""
        rem = [0] * self.nroots
        for s in msg:
            fb = int(s) ^ rem[0]
            rem = rem[1:] + [0]
            if fb:
                for j in range(self.nroots):
                    rem[j] ^= self.f.mul(fb, self.gen[j + 1])
        return rem

    def encode(self, msg) -> list[int]:
        m = [int(s) for s in msg]
        return m + self.parity(m)

    # ---------------------------------------------------------------------------------- decode
    def syndromes(self, word) -> list[int]:
        w = [int(s) for s in word]
        return [self.f.poly_eval(w, self.f.pow_alpha(self.prim * (self.fcr + i))) for i in range(self.nroots)]

    def is_codeword(self, word) -> bool:
        return not any(self.syndromes(word))

    def decode(self, word, max_errors: int | None = None) -> tuple[list[int] | None, int]:
        """(corrected word, number of symbol errors corrected), or (None, -1) when decoding fails or would need
        more than `max_errors` corrections (default: the code's t = nroots // 2)."""
        f = self.f
        if self.prim != 1:
            raise NotImplementedError("decode supports prim = 1 (every code used here)")
        w = [int(s) for s in word]
        n = len(w)
        if n > f.n or n <= self.nroots:
            raise ValueError("word length outside (nroots, 2^m - 1]")
        t = self.nroots // 2 if max_errors is None else min(int(max_errors), self.nroots // 2)
        S = self.syndromes(w)
        if not any(S):
            return w, 0
        # Berlekamp-Massey: error locator Lambda(x), lowest-order first
        lam, b = [1], [1]
        L, mshift, bb = 0, 1, 1
        for r in range(self.nroots):
            d = S[r]
            for i in range(1, L + 1):
                if i < len(lam):
                    d ^= f.mul(lam[i], S[r - i])
            if d == 0:
                mshift += 1
                continue
            coef = f.div(d, bb)
            nl = lam + [0] * max(0, len(b) + mshift - len(lam))
            for i, bi in enumerate(b):
                nl[i + mshift] ^= f.mul(coef, bi)
            if 2 * L <= r:
                b, L, bb, mshift = lam, r + 1 - L, d, 1
            else:
                mshift += 1
            lam = nl
        while len(lam) > 1 and lam[-1] == 0:
            lam.pop()
        nerr = len(lam) - 1
        if nerr == 0 or nerr > t:
            return None, -1
        # Chien search over the positions of this (possibly shortened) word: position j (0 = first symbol) is the
        # coefficient of x^(n-1-j); its locator is X = alpha^(prim * (n-1-j))
        pos, xs = [], []
        for j in range(n):
            e = n - 1 - j
            xinv = f.pow_alpha(-self.prim * e)
            v = 0
            for c in reversed(lam):
                v = f.mul(v, xinv) ^ c
            if v == 0:
                pos.append(j)
                xs.append(f.pow_alpha(self.prim * e))
        if len(pos) != nerr:
            return None, -1
        # Forney: Omega(x) = S(x) Lambda(x) mod x^nroots, S(x) = sum S_i x^i
        omega = [0] * self.nroots
        for i, si in enumerate(S):
            for k, lk in enumerate(lam):
                if i + k < self.nroots:
                    omega[i + k] ^= f.mul(si, lk)
        out = list(w)
        for j, X in zip(pos, xs):
            Xinv = f.inv(X)
            num = 0
            for k in range(len(omega) - 1, -1, -1):
                num = f.mul(num, Xinv) ^ omega[k]
            den = 0                                   # Lambda'(X^-1) = sum over odd k of lambda_k X^-(k-1)
            for k in range(1, len(lam), 2):
                den ^= f.mul(lam[k], f.pow_alpha(-(k - 1) * int(f.log[X])))
            if den == 0:
                return None, -1
            # e_j = X^(1 - fcr) * Omega(X^-1) / Lambda'(X^-1)  (roots alpha^(prim (fcr + i)), prim = 1 here)
            mag = f.mul(f.pow_alpha(int(f.log[X]) * (1 - self.fcr)), f.div(num, den))
            out[j] ^= mag
        if not self.is_codeword(out):
            return None, -1
        return out, nerr


# ------------------------------------------------------------------------------------------ strength of a decode
def log2_hamming_ball(n: int, e: int, q: int) -> float:
    """log2 of the number of words within Hamming distance e of a word of length n over an alphabet of q symbols."""
    return math.log2(sum(math.comb(n, i) * (q - 1) ** i for i in range(int(e) + 1)))


def false_accept_log2(n: int, k: int, q_bits: int, e: int) -> float:
    """log2 P(a random word of n q-ary symbols decodes with at most e corrections) = log2 V_q(n, e) - (n - k) q_bits."""
    return log2_hamming_ball(n, e, 1 << q_bits) - (n - k) * q_bits


def decode_bits(n: int, k: int, q_bits: int, e: int) -> float:
    """Integrity bits of one block that decoded after correcting e symbols: -false_accept_log2, floored at 0."""
    return max(0.0, -false_accept_log2(n, k, q_bits, e))
