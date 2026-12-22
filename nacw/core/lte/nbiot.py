"""NB-IoT downlink anchor carrier (3GPP TS 36.211 Rel-13 10.2, TS 36.212 6.4.1, TS 36.331 MasterInformationBlock-NB):
sequences, resource maps, and a batched receive chain on NumPy or CuPy (rows of complex baseband, one call per batch,
nothing per frame or per block in Python on the hot path; per-row tables are built on the host from the PCI).

Physical layer facts used (sources: TS 36.211 10.2.4 NPBCH, 10.2.6 NRS, 10.2.7 NPSS / NSSS as summarised in the catalog
record nbiot (docs/catalog/04_cellular.yaml); srsRAN_4G lib/src/phy/sync/npss.c, nsss.c, lib/include/srsran/phy/sync/
nsss.h (the b_q table), lib/src/phy/phch/npbch.c (mapping, rotation, coding); checked on air: a guard-band anchor beside
a Band 13 LTE carrier decodes MIB-NB with its CRC-16 block after block):

  numerology      15 kHz subcarriers, 12 per carrier, LTE normal-CP symbols (14 per 1 ms subframe, long CP on 0 / 7)
  NPSS            subframe 5 of every frame, symbols 3..13, subcarriers 0..10: S(l) exp(-j pi 5 n (n + 1) / 11),
                  S = [1 1 1 1 -1 -1 1 1 1 -1 1]
  NSSS            subframe 9 of even frames, symbols 3..13, all 12 subcarriers, k first then l (132 REs):
                  b_q(n mod 128) exp(-j 2 pi theta_f n) exp(-j pi u n' (n' + 1) / 131), n' = n mod 131,
                  u = PCI mod 126 + 3, q = PCI // 126, theta_f = (floor(n_f / 2) mod 4) / 4; b_q = rows 0, 31, 63, 127 of
                  the 128-point Sylvester-Hadamard matrix (TS 36.211 Table 10.2.7.2.1-1 as srsRAN tabulates it)
  NRS             symbols 5, 6 of each slot; k = 6 m + (v + PCI mod 6) mod 6, m = 0, 1; port 2000: v = 0 at symbol 5, 3 at
                  6; port 2001 the other way round; value r(m + 109) of the LTE CRS sequence of
                  c_init = 2^10 (7 (ns + 1) + l + 1)(2 PCI + 1) + 2 PCI + 1
  NPBCH           subframe 0, symbols 3..13, k first then l, skipping in symbols 4..8, 11..13 the subcarriers with
                  k mod 3 = PCI mod 3 (LTE CRS of 4 ports and NRS of 2 ports assumed): 100 REs, QPSK, 200 bits per frame;
                  MIB-NB 34 bits + CRC-16 (0x1021, masked 0x0000 / 0xFFFF for 1 / 2 ports), tail-biting K = 7 rate 1/3
                  (133, 171, 165 octal), rate matched to 1600 bits = 8 blocks of 200; block b is sent in the 8 frames with
                  floor((n_f mod 64) / 8) = b; scrambled by the Gold sequence of c_init = PCI (bits 200 b .. 200 b + 199);
                  each frame's symbol i multiplied by theta_f(i) in {1, -1, j, -j} from (c(2i), c(2i+1)) of the Gold
                  sequence of c_init = (PCI + 1)((n_f mod 8) + 1)^3 2^9 + PCI; two ports: SFBC (TS 36.211 6.3.4.3)
  symbol phase    an anchor received at f_r from the receiver's centre can carry a phase 2 pi f_r t on each symbol (t: the
                  start of the symbol's useful part): it was generated about its own centre and shifted with a continuous
                  oscillator. Seen on air (18.5 deg per symbol and 160 deg across the long CP at 4.5975 MHz, 15.36 MSps);
                  found here by a search over f_r on the NPSS (rotation_search) and removed before any coherent sum.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..dsp._util import fft_of
from ..dsp.resample import fft_resample
from ..fec.gf2 import _on_xp, bits_to_uint, crc_value
from ..fec.lte_bch import TBCC_GENERATORS, gold_sequence, rm_conv_positions
from ..fec.viterbi_batch import viterbi_batch

DF = 15e3
NPSS_S = np.array([1, 1, 1, 1, -1, -1, 1, 1, 1, -1, 1], dtype=np.float64)
_n11 = np.arange(11)
NPSS_D = np.exp(-1j * np.pi * 5 * _n11 * (_n11 + 1) / 11)
HADAMARD_ROWS = (0, 31, 63, 127)
MIB_BITS = 34
CRC_MASK = {1: 0x0000, 2: 0xFFFF}
NSSS_HYPS = 504 * 4 * 2              # PCI x theta_f of the first even frame x which frames are even
NPBCH_HYPS = 8 * 2                   # block of the 64-frame period x port count (CRC mask)
ROT_STEP_HZ = 100.0                  # rotation_search grid (phase error <= 0.04 cycles across the 11 NPSS symbols)


def subframe_layout(nf: int) -> tuple[np.ndarray, int, int]:
    """(useful-part starts of the 14 symbols in a subframe, CP of symbols 0 / 7, other CP) for an NF-point symbol."""
    cp0, cp = (160 * nf) // 2048, (144 * nf) // 2048
    st, p = [], 0
    for l in range(14):
        p += cp0 if l in (0, 7) else cp
        st.append(p)
        p += nf
    return np.array(st, dtype=np.int64), cp0, cp


def hadamard_row(r: int, n: int = 128) -> np.ndarray:
    m = np.arange(n)
    return np.array([1.0 - 2.0 * (bin(r & int(x)).count("1") & 1) for x in m])


@lru_cache(maxsize=2)
def nsss_base() -> np.ndarray:
    """(504, 132) NSSS of every PCI at theta_f = 0 (host, read-only)."""
    n = np.arange(132)
    nn, m = n % 131, n % 128
    bq = np.stack([hadamard_row(r) for r in HADAMARD_ROWS])[:, m]
    pci = np.arange(504)
    u = (pci % 126 + 3)[:, None]
    out = bq[pci // 126] * np.exp(-1j * np.pi * u * nn[None, :] * (nn[None, :] + 1) / 131)
    out.setflags(write=False)
    return out


def nsss_sequence(pci: int, theta: float) -> np.ndarray:
    n = np.arange(132)
    return nsss_base()[pci] * np.exp(-2j * np.pi * theta * n)


@lru_cache(maxsize=1024)
def nrs(pci: int) -> tuple[np.ndarray, np.ndarray]:
    """NRS of one subframe: positions (2 ports, 8) as l * 12 + k over symbols 5, 6, 12, 13, and values (2, 8)."""
    pos = np.zeros((2, 4, 2), dtype=np.int64)
    val = np.zeros((2, 4, 2), dtype=np.complex128)
    for i, (ns, l) in enumerate(((0, 5), (0, 6), (1, 5), (1, 6))):
        cinit = 2 ** 10 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1
        c = gold_sequence(cinit, 2 * 112)
        mp = np.array([109, 110])
        r = ((1 - 2.0 * c[2 * mp]) + 1j * (1 - 2.0 * c[2 * mp + 1])) / np.sqrt(2)
        for p in (0, 1):
            v = (0 if l == 5 else 3) if p == 0 else (3 if l == 5 else 0)
            ks = np.array([6 * m + (v + pci % 6) % 6 for m in (0, 1)])
            pos[p, i] = (7 * ns + l) * 12 + ks
            val[p, i] = r
    pos, val = pos.reshape(2, 8), val.reshape(2, 8)
    pos.setflags(write=False)
    val.setflags(write=False)
    return pos, val


@lru_cache(maxsize=1024)
def npbch_res(pci: int) -> np.ndarray:
    """The 100 NPBCH resource elements of subframe 0 as l * 12 + k, k first then l."""
    out = [l * 12 + k for l in range(3, 14) for k in range(12)
           if not (l in (4, 5, 6, 7, 8, 11, 12, 13) and k % 3 == pci % 3)]
    a = np.array(out, dtype=np.int64)
    a.setflags(write=False)
    return a


@lru_cache(maxsize=1024)
def npbch_rotation(pci: int) -> np.ndarray:
    """theta_f(i), (8, 100): row n_f mod 8."""
    out = np.empty((8, 100), dtype=np.complex128)
    for nf8 in range(8):
        c = gold_sequence((pci + 1) * (nf8 + 1) ** 3 * 2 ** 9 + pci, 200)
        out[nf8] = np.array([1, -1, 1j, -1j])[2 * c[0::2] + c[1::2]]
    out.setflags(write=False)
    return out


@lru_cache(maxsize=1024)
def npbch_scrambling(pci: int) -> np.ndarray:
    """(8, 200) +-1: 1 - 2 c(200 b + j) of block b."""
    c = gold_sequence(pci, 1600).astype(np.float64)
    out = (1.0 - 2.0 * c).reshape(8, 200)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=1)
def _derate_table() -> np.ndarray:
    """(8, 200, 150) float32 one-hot: soft bit j of block b -> its coded bit in ConvCode order (circular buffer of 150
    read from position 200 b; rm_conv_positions maps buffer positions to ConvCode order)."""
    pos = rm_conv_positions(50)
    t = np.zeros((8, 200, 150), dtype=np.float32)
    j = np.arange(200)
    for b in range(8):
        t[b, j, pos[(200 * b + j) % 150]] = 1.0
    t.setflags(write=False)
    return t


# ------------------------------------------------------------------------------------------ front end
def grid_rate(fs: float) -> tuple[float, int]:
    """(fs_z, NF): the LTE rate 1.92 MSps x 2^j nearest to fs and its FFT size."""
    j = max(0, int(round(math.log2(fs / 1.92e6))))
    return 1.92e6 * 2 ** j, 128 * 2 ** j


def resample_to(x, fs: float, fs_out: float):
    """Rows x (R, N) at fs -> rows at fs_out (Fourier method). When fs_out / fs is a ratio with a denominator up to 2^20
    the rows are zero-padded to a multiple of it, so the output rate is exact; otherwise it is off by < 1 / (2 N)."""
    xp = xp_of(x)
    N = x.shape[-1]
    ratio = Fraction(fs_out / fs).limit_denominator(1 << 20)
    if abs(float(ratio) - fs_out / fs) <= 1e-12 * fs_out / fs:
        if ratio == 1:
            return x
        Np = -(-N // ratio.denominator) * ratio.denominator
        if Np > N:
            x = xp.concatenate([x, xp.zeros((x.shape[0], Np - N), dtype=x.dtype)], axis=1)
        return fft_resample(x, Np * ratio.numerator // ratio.denominator)
    return fft_resample(x, int(round(N * fs_out / fs)))


def symbol_timing(z, nf: int, fs_z: float):
    """Per row of z (R, N): the slot-start offset o (0 .. half a subframe) that best fits the cyclic prefixes (CP
    correlation folded modulo one subframe over the record) and the carrier offset modulo the subcarrier spacing from
    the phase of those correlations. Returns (o (R,) int64, f_frac (R,) float64) on the device.

    The CP pattern repeats every slot (7 symbols, exactly half a subframe), so o and o + SF / 2 have the same 14 CP starts
    and the same score: searched over a whole subframe the argmax was decided by the last bit of a float64 sum, and NumPy
    and CuPy differed (phase 8N). Only the first of the two is a candidate; which slot starts a subframe is the NPSS's to
    say (npss_pick, 140 symbol slots a frame)."""
    xp = xp_of(z)
    R, N = z.shape
    st, cp0, cp = subframe_layout(nf)
    SF = int(round(fs_z * 1e-3))
    c = z[:, nf:] * xp.conj(z[:, :-nf])
    cs = xp.zeros((R, c.shape[1] + 1), dtype=xp.complex128)
    cs[:, 1:] = xp.cumsum(c.astype(xp.complex128), axis=1)
    cm = cs[:, cp:] - cs[:, :-cp]                                        # CP-long sums
    L = (cm.shape[1] // SF) * SF
    fold = cm[:, :L].reshape(R, -1, SF).sum(axis=1)                      # (R, SF)
    cps = xp.asarray(st - np.array([cp0 if l in (0, 7) else cp for l in range(14)]))
    idx = (xp.arange(SF // 2)[:, None] + cps[None, :]) % SF               # (SF / 2, 14) CP starts
    score = xp.abs(fold[:, idx]).sum(axis=2)                             # (R, SF / 2)
    o = xp.argmax(score, axis=1)
    ph = xp.angle(fold[xp.arange(R)[:, None], idx[o]].sum(axis=1))
    return o, ph / (2 * np.pi * nf / fs_z)


def _symbol_ffts(z, starts, nf: int):
    """FFT (fftshifted) of the nf samples from every start (R, ...) of z (R, N)."""
    xp = xp_of(z)
    R, N = z.shape
    idx = xp.clip(starts[..., None] + xp.arange(nf), 0, N - 1)
    rr = xp.arange(R).reshape((R,) + (1,) * (idx.ndim - 1))
    X = fft_of(z).fft(z[rr, idx], axis=-1)
    return xp.fft.fftshift(X, axes=-1)


def npss_scan(z, o, nf: int, fs_z: float, n_frames: int, chunk: int = 8):
    """Q (R, 140, NF) float32: at every symbol slot of a frame (from offset o) and subcarrier k, the NPSS correlation
    |sum_n X(k + n) D*(n)|^2 / sum_n |X(k + n)|^2 (mean 1 on noise, 11 on a clean NPSS symbol) summed over the frames."""
    xp = xp_of(z)
    R = z.shape[0]
    st, _, _ = subframe_layout(nf)
    SF = int(round(fs_z * 1e-3))
    slot = (xp.arange(10)[:, None] * SF + xp.asarray(st)[None, :]).reshape(140)
    D = NPSS_D.astype(np.complex64)
    Q = xp.zeros((R, 140, nf), dtype=xp.float32)
    for f0 in range(0, n_frames, chunk):
        nfr = min(chunk, n_frames - f0)
        starts = o[:, None, None] + (xp.arange(f0, f0 + nfr)[None, :, None] * 10 * SF + slot[None, None, :])
        X = _symbol_ffts(z, starts, nf).astype(xp.complex64)              # (R, nfr, 140, NF)
        Xp = xp.concatenate([X, X[..., :10]], axis=-1)
        c = Xp[..., 0:nf] * np.conj(D[0])
        e = xp.abs(Xp[..., 0:nf]) ** 2
        for k in range(1, 11):
            c = c + Xp[..., k:k + nf] * np.conj(D[k])
            e = e + xp.abs(Xp[..., k:k + nf]) ** 2
        Q += (xp.abs(c) ** 2 / xp.maximum(e, 1e-30)).sum(axis=1)
    return Q


def npss_pick(Q):
    """The NPSS position of every row from Q (npss_scan): for each subframe start j (a symbol slot) and subcarrier k, the
    median over the 11 NPSS symbols (j + 3 .. j + 13) of Q, over the median of the same at the 9 other subframe starts
    j + 14 m (its null: what that subcarrier holds in the other subframes). Returns (median (R,), null (R,), j (R,),
    k (R,)) of the best ratio on the device; the last 11 subcarriers are not candidates (the carrier would wrap)."""
    xp = xp_of(Q)
    R, _, NF = Q.shape
    T = Q[:, (xp.arange(140)[:, None] + xp.arange(3, 14)[None, :]) % 140, :]     # (R, 140, 11, NF)
    med = xp.sort(T, axis=2)[:, :, 5, :]                                         # (R, 140, NF)
    others = xp.stack([xp.roll(med, -14 * m, axis=1) for m in range(1, 10)], axis=1)
    null = xp.sort(others, axis=1)[:, 4]
    ratio = med / xp.maximum(null, 1e-30)
    ratio[..., NF - 11:] = 0.0
    best = xp.argmax(ratio.reshape(R, -1), axis=1)
    j, k = best // NF, best % NF
    r_ = xp.arange(R)
    # the median is blind to a slip of up to 5 symbols: among j - 5 .. j + 5 at the same k take the best mean over the 11
    # symbols (the bound is a union over every (j, k), so the choice among them does not change it)
    jj = (j[:, None] + xp.arange(-5, 6)[None, :]) % 140                            # (R, 11)
    mean = T.mean(axis=2)                                                         # (R, 140, NF)
    j2 = jj[r_, xp.argmax(mean[r_[:, None], jj, k[:, None]], axis=1)]
    return med[r_, j2, k], null[r_, j2, k], j2, k


def subframe_start(o, j, nf: int, fs_z: float):
    """The sample (of z) where the subframe that starts at symbol slot j of the grid from o really starts (its long CP
    included): the CP fold that gave o can land a few symbols off the slot boundary (the long CP is only 2 samples
    longer at 3.84 MSps), the NPSS subframe cannot. Modulo one frame, 0 .. 10 subframes: the slot index j wraps, so two
    grids (o, j) of one alignment can name starts a frame apart; the frames analysed are those from the first start in
    the record, whichever grid found it (phase 8N)."""
    xp = xp_of(o)
    st, cp0, cp = subframe_layout(nf)
    SF = int(round(fs_z * 1e-3))
    cps = xp.asarray(st - np.array([cp0 if l in (0, 7) else cp for l in range(14)]))
    return (o + (j // 14) * SF + cps[j % 14]) % (10 * SF)


def anchor_grid(z, o, j, k, nf: int, fs_z: float, n_frames: int):
    """The anchor's 12 subcarriers (from k) in the NPSS subframe (start symbol j of every frame), the NSSS subframe (4
    later) and the NPBCH subframe (5 later): Y (R, F, 3, 14, 12) complex64, and the absolute useful-part start (samples
    of z) of each symbol (R, F, 3, 14)."""
    xp = xp_of(z)
    R = z.shape[0]
    st, _, _ = subframe_layout(nf)
    SF = int(round(fs_z * 1e-3))
    G = (xp.arange(n_frames)[None, :, None, None] * 140 + j[:, None, None, None]
         + xp.asarray(np.array([0, 56, 70]))[None, None, :, None] + xp.arange(14)[None, None, None, :])
    start = o[:, None, None, None] + (G // 140) * 10 * SF + ((G % 140) // 14) * SF + xp.asarray(st)[G % 14]
    Y = xp.empty((R, n_frames, 3, 14, 12), dtype=xp.complex64)
    kk = k[:, None, None, None, None] + xp.arange(12)[None, None, None, None, :]   # (R, 1, 1, 1, 12)
    for f0 in range(0, n_frames, 8):
        X = _symbol_ffts(z, start[:, f0:f0 + 8], nf)                            # (R, n, 3, 14, NF)
        Y[:, f0:f0 + 8] = xp.take_along_axis(X, xp.broadcast_to(kk, X.shape[:-1] + (12,)), axis=-1)
    return Y, start


def rotation_search(Y, start, fs_z: float, step_hz: float = ROT_STEP_HZ):
    """The per-symbol phase rate f_r (module docstring) of every row: on a grid over one period (fs over the common factor
    of the symbol starts), the f_r that maximises the mean over frames of |sum_l c_l exp(-j 2 pi f_r n_l / fs)|^2 /
    (121 sum |X|^2), c_l the NPSS symbol l correlated with D and its cover code (1 for a clean NPSS). Returns (f_r (R,),
    that coherent fraction (R,), the fraction at f_r = 0 (R,))."""
    xp = xp_of(Y)
    R = Y.shape[0]
    c = (Y[:, :, 0, 3:14, :11] * xp.asarray(np.conj(NPSS_D).astype(np.complex64))).sum(axis=-1) \
        * xp.asarray(NPSS_S.astype(np.float32))
    e = (xp.abs(Y[:, :, 0, 3:14, :11]) ** 2).sum(axis=(-1, -2))                 # (R, F)
    rel = (start[:, 0, 0, 3:14] - start[:, 0, 0, 3:4]).astype(xp.float64)        # (R, 11), the same in every frame
    nf = int(round(fs_z / 15e3))
    st, _, _ = subframe_layout(nf)
    period = fs_z / math.gcd(*[int(v) for v in np.diff(st)], int(round(fs_z * 1e-3)))
    fr = xp.arange(0.0, period, step_hz)                                          # (G,)
    ph = xp.exp(-2j * np.pi * rel[:, :, None] * fr[None, None, :] / fs_z).astype(xp.complex64)   # (R, 11, G)
    s = xp.abs(xp.matmul(c.astype(xp.complex64), ph)) ** 2                        # (R, F, G)
    coh = (s / xp.maximum(121.0 * e, 1e-30)[..., None]).mean(axis=1)             # (R, G)
    b = xp.argmax(coh, axis=1)
    r_ = xp.arange(R)
    f = fr[b]
    f = xp.where(f > period / 2, f - period, f)
    return f, coh[r_, b], coh[:, 0]


def derotate(Y, start, f_r, fs_z: float):
    xp = xp_of(Y)
    return (Y * xp.exp(-2j * np.pi * f_r[:, None, None, None] * start / fs_z)[..., None]).astype(xp.complex64)


def nsss_search(Yn):
    """NSSS of every row: Yn (R, F, 132) (the NSSS subframe's REs, k first then l, in every frame) -> per row the best
    (frame parity, theta0, PCI) of the sum over the frames of that parity of |sum_n Y(n) d*(n)|^2 / sum_n |Y(n)|^2
    (mean 1 on noise, 132 for a clean NSSS) with theta_f = (theta0 + e) mod 4 / 4 on the e-th even frame. Returns
    (best (R,), median over the 504 PCIs of that hypothesis (R,), hypothesis = parity * 4 + theta0 (R,), PCI (R,),
    frames summed (R,)) on the device."""
    xp = xp_of(Yn)
    R, F, _ = Yn.shape
    E = (xp.abs(Yn) ** 2).sum(axis=-1)
    Bc = xp.conj(_on_xp(nsss_base().astype(np.complex64), xp, ("nbiot_nsss",))).T   # (132, 504)
    nn = np.arange(132)
    P = xp.stack([xp.abs((Yn * xp.asarray(np.exp(2j * np.pi * 0.25 * t * nn).astype(np.complex64))) @ Bc) ** 2 for t in range(4)],
                 axis=2)
    P = P / xp.maximum(E, 1e-30)[:, :, None, None]                              # (R, F, 4, 504)
    f = np.arange(F)
    W = np.zeros((8, F, 4), dtype=np.float32)                                   # frame / theta weights of each hypothesis
    for par in (0, 1):
        use = (f - par) % 2 == 0
        for t0 in range(4):
            W[par * 4 + t0, f[use], (t0 + (f[use] - par) // 2) % 4] = 1.0
    A = xp.einsum("hft,rftp->rhp", xp.asarray(W), P.astype(xp.float32))         # (R, 8, 504)
    hb = xp.argmax(A.reshape(R, -1), axis=1)
    hyp, pci = hb // 504, hb % 504
    r_ = xp.arange(R)
    nframes = xp.asarray(W.sum(axis=(1, 2)))[hyp]
    return A.reshape(R, -1)[r_, hb], xp.median(A[r_, hyp, :], axis=1), hyp, pci, nframes


# ------------------------------------------------------------------------------------------ NPBCH
def npbch_decode_batch(Yb, pcis, nf8_first):
    """Decode the NPBCH blocks of every row: Yb (R, F, 14, 12) the NPBCH subframes (per-symbol phase removed), pcis (R,)
    host ints, nf8_first (R,) host ints: n_f mod 8 of the row's frame 0. Every block of 8 consecutive frames from
    n_f mod 8 = 0 in the record is combined (each frame's theta_f removed; 1-port MRC and 2-port SFBC both), then for each
    of the 8 block positions b of the 64-frame period descrambled, de-rate-matched, tail-biting Viterbi decoded and its
    CRC-16 checked against the port count's mask (16 hypotheses per block). Returns host arrays (one transfer): ok (R, NB)
    bool, b (R, NB), ports (R, NB), MIB bits (R, NB, 34) uint8, Viterbi metric (R, NB), first frame (R, NB) (-1: the
    record holds no such block)."""
    xp = xp_of(Yb)
    R, F = Yb.shape[:2]
    pcis = [int(p) for p in pcis]
    f0 = np.array([(-int(n)) % 8 for n in nf8_first], dtype=np.int64)
    nb = np.maximum(0, (F - f0) // 8)
    NB = int(nb.max()) if R else 0
    first = np.where(np.arange(NB)[None, :] < nb[:, None], f0[:, None] + 8 * np.arange(NB)[None, :], -1)
    if NB <= 0:
        return (np.zeros((R, 0), bool), np.zeros((R, 0), int), np.zeros((R, 0), int), np.zeros((R, 0, MIB_BITS), np.uint8),
                np.zeros((R, 0)), first)
    res = xp.asarray(np.stack([npbch_res(p) for p in pcis]))                     # (R, 100)
    rot = xp.asarray(np.stack([npbch_rotation(p) for p in pcis]).astype(np.complex64))   # (R, 8, 100)
    nrs_pos = xp.asarray(np.stack([nrs(p)[0] for p in pcis]))                    # (R, 2, 8)
    nrs_val = xp.asarray(np.stack([nrs(p)[1] for p in pcis]).astype(np.complex64))
    scr = xp.asarray(np.stack([npbch_scrambling(p) for p in pcis]).astype(np.float32))   # (R, 8, 200)
    nf8 = (xp.asarray(np.asarray(nf8_first, dtype=np.int64))[:, None] + xp.arange(F)[None, :]) % 8   # (R, F)
    Yf = Yb.reshape(R, F, 168)
    r3 = xp.arange(R)[:, None, None]
    f3 = xp.arange(F)[None, :, None]
    h = (Yf[r3[..., None], f3[..., None], nrs_pos[:, None]] / nrs_val[:, None]).mean(axis=-1)    # (R, F, 2)
    y = Yf[r3, f3, res[:, None, :]] / rot[xp.arange(R)[:, None], nf8]            # (R, F, 100), theta_f removed
    h0, h1 = h[..., 0:1], h[..., 1:2]
    x1 = xp.conj(h0) * y                                                          # 1 port
    y0, y1 = y[..., 0::2], y[..., 1::2]
    a0 = xp.conj(h0) * y0 + h1 * xp.conj(y1)                                      # 2 ports: SFBC pairs
    a1 = xp.conj(h0) * y1 - h1 * xp.conj(y0)
    x2 = xp.stack([a0, a1], axis=-1).reshape(R, F, 100)
    X = xp.stack([x1, x2], axis=2)                                                # (R, F, 2, 100)
    soft = xp.stack([X.real, X.imag], axis=-1).reshape(R, F, 2, 200).astype(xp.float32)   # positive = bit 0
    fi = xp.asarray(f0)[:, None, None] + 8 * xp.arange(NB)[None, :, None] + xp.arange(8)[None, None, :]   # (R, NB, 8)
    valid = xp.asarray(np.arange(NB)[None, :] < nb[:, None])                      # (R, NB)
    S = soft[xp.arange(R)[:, None, None], xp.clip(fi, 0, F - 1)].sum(axis=2)     # (R, NB, 2, 200)
    Sb = S[:, :, :, None, :] * scr[:, None, None, :, :]                           # (R, NB, 2, 8, 200)
    T = _on_xp(_derate_table(), xp, ("nbiot_derate",))                            # (8, 200, 150)
    coded = xp.einsum("rnpbj,bjc->rnpbc", Sb, T)                                  # (R, NB, 2, 8, 150) ConvCode order
    llr = coded.reshape(-1, 150)
    bits, _, metric = viterbi_batch(xp.concatenate([llr, llr, llr], axis=1), K=7, gens=TBCC_GENERATORS, start_zero=False)
    bits = bits[:, 50:100]
    a = bits[:, :MIB_BITS]
    crc = crc_value(a, 0x1021, 16).astype(xp.int64)
    rx = bits_to_uint(bits[:, MIB_BITS:], "msb").astype(xp.int64)
    two = xp.tile(xp.asarray(np.repeat(np.array([0, 1]), 8)), R * NB)              # hypothesis order: (ports, b)
    ok = ((crc ^ xp.where(two == 0, CRC_MASK[1], CRC_MASK[2])) == rx) & (a.sum(axis=1) > 0)
    ok = ok.reshape(R, NB, 16) & valid[..., None]
    best = xp.argmax(ok, axis=2)
    rr, nn = xp.arange(R)[:, None], xp.arange(NB)[None, :]
    pack = xp.concatenate([ok[rr, nn, best][..., None].astype(xp.float64), best[..., None].astype(xp.float64),
                           metric.reshape(R, NB, 16)[rr, nn, best][..., None].astype(xp.float64),
                           a.reshape(R, NB, 16, MIB_BITS)[rr, nn, best].astype(xp.float64)], axis=-1)
    h_ = to_host(pack)                                                            # (R, NB, 37): the one transfer
    besth = h_[..., 1].astype(int)
    return h_[..., 0] > 0.5, besth % 8, besth // 8 + 1, h_[..., 3:].astype(np.uint8), h_[..., 2], first


def parse_mib_nb(a) -> dict:
    """MasterInformationBlock-NB (TS 36.331, 34 bits, UPER): systemFrameNumber-MSB (4), hyperSFN-LSB (2),
    schedulingInfoSIB1 (4), systemInfoValueTag (5), ab-Enabled (1), operationModeInfo (2 + 5), spare (11)."""
    b = [int(x) for x in a]

    def u(i, n):
        return int("".join(str(x) for x in b[i:i + n]), 2)
    mode = ("inband-SamePCI", "inband-DifferentPCI", "guardband", "standalone")[u(16, 2)]
    out = {"sfn_msb4": u(0, 4), "hyper_sfn_lsb2": u(4, 2), "scheduling_info_sib1": u(6, 4), "si_value_tag": u(10, 5),
           "ab_enabled": bool(b[15]), "operation_mode": mode}
    if mode == "guardband":
        out["raster_offset_khz"] = (-7.5, -2.5, 2.5, 7.5)[u(18, 2)]
    elif mode == "inband-DifferentPCI":
        out["eutra_crs_ports"] = ("same", "four")[b[18]]
        out["raster_offset_khz"] = (-7.5, -2.5, 2.5, 7.5)[u(19, 2)]
    elif mode == "inband-SamePCI":
        out["eutra_crs_sequence_info"] = u(18, 5)
    return out


# ------------------------------------------------------------------------------------------ the whole receive chain
def row_frames(n_valid, fs: float, max_frames: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(F, n_cut) per row of valid length n_valid (host ints): the frames receive_batch analyses in that row and the
    input samples it resamples for them (min(n_valid, what F + 2 frames need)). A row's whole chain (Fourier resampling
    to fs_z, the folds over its F frames) depends on these two numbers alone."""
    nv = np.asarray(n_valid, dtype=np.int64).reshape(-1)
    fs_z, _ = grid_rate(fs)
    SF = int(round(fs_z * 1e-3))
    F = np.minimum(int(max_frames), (np.floor(nv * fs_z / fs).astype(np.int64) - 2 * SF) // (10 * SF) - 1)
    cut = np.minimum(nv, np.ceil((F + 2) * 10 * SF * fs / fs_z).astype(np.int64) + 64)
    return F.astype(np.int64), cut.astype(np.int64)


def receive_batch(x, fs: float, n_valid=None, max_frames: int = 100) -> tuple[np.ndarray, dict]:
    """Stage 2's search on rows x (R, N) at fs: resample to the LTE rate nearest fs, symbol timing and fractional CFO,
    NPSS scan and pick, anchor grid, per-symbol phase search, NSSS search. Returns (host (R, 15) array: NPSS median, its
    null, j, k, f_frac, o, f_r, coherent fraction at f_r, at 0, NSSS best, NSSS null, hypothesis, PCI, NSSS frames,
    frames F; the one transfer) and the device state {Y (R, F, 3, 14, 12) derotated, fs_z, NF, F, start} for stage 3.
    Rows shorter than 4 frames (n_valid) get F = 0.

    Row independence (phase 8F2): every row is analysed over its OWN frames (row_frames: F and the samples resampled
    follow from its own n_valid), never the batch's shortest row's. Rows with the same (F, n_cut) run as one batch (the
    Fourier resampling and the folds see exactly the samples the row alone gives them); rows with other lengths run as
    their own batches. The state then holds `parts`: [(rows of x (host int array), that batch's state)] and `part`,
    `index` (R,): the part of every row and its row in that part's Y (a single part: the state is that part's, with
    `part` all 0 and `index` = arange(R))."""
    x2 = x if x.ndim == 2 else x[None, :]
    R, N = x2.shape
    nv = np.full(R, N, dtype=np.int64) if n_valid is None else np.asarray(to_host(n_valid), dtype=np.int64).reshape(R)
    Fr, cut = row_frames(nv, fs, max_frames)
    keys = sorted(set(zip(Fr.tolist(), cut.tolist())), key=lambda k: (-k[1], -k[0]))
    if len(keys) == 1:
        h, st = _receive_rows(x2, fs, int(Fr[0]), int(cut[0]))
        st.update(part=np.zeros(R, dtype=np.int64), index=np.arange(R), parts=[(np.arange(R), st)])
        return h, st
    h = np.zeros((R, 15))
    part = np.zeros(R, dtype=np.int64)
    index = np.zeros(R, dtype=np.int64)
    parts = []
    for pi, (F, c) in enumerate(keys):
        rows = np.flatnonzero((Fr == F) & (cut == c))
        hp, stp = _receive_rows(x2[rows] if len(rows) < R else x2, fs, int(F), int(c))
        h[rows] = hp
        part[rows], index[rows] = pi, np.arange(len(rows))
        parts.append((rows, stp))
    fs_z, NF = grid_rate(fs)
    st = {"F": int(max(Fr.max(), 0)), "fs_z": fs_z, "NF": NF, "SF": int(round(fs_z * 1e-3)), "part": part, "index": index,
          "parts": parts}
    return h, st


def _receive_rows(x2, fs: float, F: int, n_cut: int) -> tuple[np.ndarray, dict]:
    """receive_batch on rows that all analyse F frames from their first n_cut samples."""
    xp = xp_of(x2)
    R = x2.shape[0]
    fs_z, NF = grid_rate(fs)
    SF = int(round(fs_z * 1e-3))
    if F < 4:
        return np.zeros((R, 15)), {"F": 0, "fs_z": fs_z, "NF": NF, "SF": SF}
    z = resample_to(x2[:, :n_cut], fs, fs_z)
    o, ffr = symbol_timing(z, NF, fs_z)
    from ..dsp.resample import mix
    z = mix(z, -ffr, fs_z)
    Q = npss_scan(z, o, NF, fs_z, F)
    med, null, j, k = npss_pick(Q)
    o = subframe_start(o, j, NF, fs_z)                                          # frame f: the NPSS subframe from o + f 10 ms
    F = F - 1
    Y, start = anchor_grid(z, o, xp.zeros_like(j), k, NF, fs_z, F)
    f_r, coh, coh0 = rotation_search(Y, start, fs_z)
    Y = derotate(Y, start, f_r, fs_z)
    nb, nnull, hyp, pci, nfr = nsss_search(Y[:, :, 1, 3:14, :].reshape(R, F, 132))
    out = xp.stack([med.astype(xp.float64), null.astype(xp.float64), j.astype(xp.float64), k.astype(xp.float64),
                    ffr.astype(xp.float64), o.astype(xp.float64), f_r.astype(xp.float64), coh.astype(xp.float64),
                    coh0.astype(xp.float64), nb.astype(xp.float64), nnull.astype(xp.float64), hyp.astype(xp.float64),
                    pci.astype(xp.float64), nfr.astype(xp.float64), xp.full(R, float(F))], axis=1)
    return to_host(out), {"Y": Y, "fs_z": fs_z, "NF": NF, "F": F, "start": start, "SF": SF}
