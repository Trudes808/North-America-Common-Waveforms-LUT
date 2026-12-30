"""ATSC 1.0 (8-VSB) after the front end: every field sync of a capture, and a block least-squares equaliser.

    fp = field_phase(fe.fieldsync.segment_corr)      # (B,) segment index (mod 313) of the field syncs, fold score
    ag = pn511_agreement(fe.symbols, S, fp.phase)    # sign agreements with PN511 over every field sync
    eq = equalize(fe.symbols, S, fp.phase, ...)      # (B, S, 832) float32 symbols on the +-1 .. +-7 scale

Field syncs (`field_phase`). The front end (dsp/vsb.py) correlates every segment with PN511 (`segment_corr`) and
keeps the best one. A capture longer than a field holds one field sync every 313 segments: the correlations folded
modulo 313 give the phase with every field sync's evidence added up, which finds them at SNRs where a single field
sync is lost in the data.

PN511 sign test (`pn511_agreement`): the real part of the symbol stream at the 511 PN symbols of every field-sync
segment (row mean removed), sign against the PN (binary 1 -> +). Under noise, or any emission without this sequence,
each sign agrees with probability 1/2 (independent of the template), so k agreements out of n are a binomial tail;
the caller multiplies by the hypotheses searched.

Equaliser (`equalize`), A/53 receivers use an adaptive decision-feedback equaliser trained on the field sync; here a
batched block least-squares form of the same idea, with no sample-by-sample recursion:
  * model: the real 8-level symbol a[n] = Re(sum_j w_j z[n + j]) + d, z the complex symbol-rate stream of the front
    end (Re: the VSB symbols with the pilot DC; Im: the quadrature component), taps j = -n_post .. n_pre (a delayed
    echo needs taps at negative j, a pre-echo at positive j). Taking the real part of a complex FIR is the widely
    linear equaliser a real VSB stream calls for; the constant d absorbs the pilot.
  * blocks: every segment goes to its nearest field sync (one block per field, about 313 segments, 24 ms; the
    channel of a fixed receiver is taken as constant over a block).
  * training: least squares on the symbols known in the block: the 728 known symbols of the field-sync segment (sync,
    PN511, 3 x PN63 of the measured parity, mode word) and the 4 segment-sync symbols of every segment (about 2000
    equations), ridge-regularised.
  * decision directed: the output sliced to the nearest level (known symbols kept), then least squares over every
    symbol of the block with the normal equations from FFT auto / cross correlations (Toeplitz form), `dd_iters` times.
  * phase: after each pass, the residual carrier phase of every segment from the decisions
    (theta = sum (a - Re y) Im y / sum (Im y)^2, smoothed over 3 segments) is removed from z before the next pass, so
    phase noise faster than a block is followed segment by segment.
Outputs are scaled to the +-1 .. +-7 grid; `mer_db` per segment against the decisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_of
from .vsb import FIELD_SEGMENTS, PN511_LEN, PN511_START, PN63_LEN, PN63_STARTS, SEGMENT_SYMBOLS, SEGMENT_SYNC

KNOWN_FS = 728                     # sync + PN511 + 3 x PN63 + mode word: the known part of a field-sync segment
LEVELS = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)


# ============================================================================================ field syncs
@dataclass
class FieldPhase:
    phase: object          # (B,) int64 segment index (0 .. 312) of the first field sync in the stream
    score: object          # (B,) float32 mean PN511 correlation at that phase
    second: object         # (B,) float32 the best other phase (mean correlation)
    n_fields: object       # (B,) int64 field syncs inside the stream at that phase


def field_phase(segment_corr) -> FieldPhase:
    """Fold the per-segment PN511 correlations (B, S) modulo 313: the phase with the largest mean."""
    xp = xp_of(segment_corr)
    c = segment_corr.astype(xp.float32)
    B, S = c.shape
    K = -(-S // FIELD_SEGMENTS)
    pad = xp.zeros((B, K * FIELD_SEGMENTS), dtype=xp.float32)
    cnt = xp.zeros((K * FIELD_SEGMENTS,), dtype=xp.float32)
    pad[:, :S] = c
    cnt[:S] = 1
    s = pad.reshape(B, K, FIELD_SEGMENTS).sum(axis=1)
    n = cnt.reshape(K, FIELD_SEGMENTS).sum(axis=0)
    m = s / xp.maximum(n, 1)[None, :]
    ph = xp.argmax(m, axis=1)
    rows = xp.arange(B)
    best = m[rows, ph]
    m2 = m.copy()
    m2[rows, ph] = -1e9
    second = m2.max(axis=1)
    nf = n[ph].astype(xp.int64)
    return FieldPhase(ph.astype(xp.int64), best.astype(xp.float32), second.astype(xp.float32), nf)


def field_segments(phase: int, n_segments: int) -> np.ndarray:
    """Segment indices of the field syncs of one row (host)."""
    return np.arange(int(phase), int(n_segments), FIELD_SEGMENTS, dtype=np.int64)


def pn511_agreement(ys, n_segments: int, phase):
    """Per row: (agreements k (B,) int64, compared n (B,) int64, per-field agreements (B, K) int64 (-1 past the
    stream)) of sign(Re ys - row mean) with the PN511 (binary 1 -> +) at every field-sync segment of the phase."""
    from .vsb import field_templates
    xp = xp_of(ys)
    B = ys.shape[0]
    S = int(n_segments)
    t511, _ = field_templates(xp)
    yr = ys.real[:, : S * SEGMENT_SYMBOLS].astype(xp.float32)
    yr = yr - yr.mean(axis=1, keepdims=True)
    K = -(-S // FIELD_SEGMENTS)
    segs = xp.asarray(phase).astype(xp.int64)[:, None] + FIELD_SEGMENTS * xp.arange(K, dtype=xp.int64)[None, :]
    inside = segs < S
    pos = xp.clip(segs, 0, max(S - 1, 0))[:, :, None] * SEGMENT_SYMBOLS + PN511_START + xp.arange(PN511_LEN)[None, None, :]
    v = xp.take_along_axis(yr, pos.reshape(B, -1), axis=1).reshape(B, K, PN511_LEN)
    agree = ((v > 0) == (t511 > 0)[None, None, :]).sum(axis=2).astype(xp.int64)
    agree = xp.where(inside, agree, -1)
    k = xp.where(inside, agree, 0).sum(axis=1)
    n = inside.sum(axis=1).astype(xp.int64) * PN511_LEN
    return k, n, agree


ALIKE_SEGMENTS = tuple(d for d in range(-40, 41) if abs(d) >= 8)       # data segments around each field sync that are compared from field to field
ALIKE_LEAST = 1.05                                                    # below this the fields are taken for different ones (81 000 signs a pair: chance reaches 1.01)


def fields_alike(ys, n_segments: int, phase):
    """(B,) host: how many times over the field syncs of a window are counted, 1 for fields that differ and their number for one field sent again and again. The signs of the data symbols around
    the syncs are compared field with field: a station's data differ, so do two stretches of noise; what repeats with the field period brings a chance match with the PN511 back in every field.
    The variance of a sum of K equally distributed signs grows by the sum of their K x K correlations over K, which is what is returned."""
    xp = xp_of(ys)
    B, S = ys.shape[0], int(n_segments)
    K = -(-S // FIELD_SEGMENTS)
    if K < 2:
        return np.ones(B)
    yr = ys.real[:, : S * SEGMENT_SYMBOLS].astype(xp.float32)
    yr = (yr - yr.mean(axis=1, keepdims=True)).reshape(B, S, SEGMENT_SYMBOLS)
    sync = xp.asarray(phase).astype(xp.int64)[:, None] + FIELD_SEGMENTS * xp.arange(K, dtype=xp.int64)[None, :]
    seg = sync[:, :, None] + xp.asarray(np.array(ALIKE_SEGMENTS, dtype=np.int64))[None, None, :]
    inside = (seg >= 0) & (seg < S)
    v = yr[xp.arange(B)[:, None, None], xp.clip(seg, 0, S - 1)][..., 4:]                   # (B, K, D, 828), without the segment syncs
    v = xp.where(v > 0, xp.float32(1), xp.float32(-1)) * inside[..., None]
    have = inside.astype(xp.float32)
    R = xp.einsum("bids,bjds->bij", v, v)
    n = xp.einsum("bid,bjd->bij", have, have) * v.shape[3]
    R = xp.where(n > 0, R / xp.maximum(n, 1), 1.0)                                          # nothing to compare: taken for the same
    real = (sync < S).astype(xp.float32)
    R = xp.where(xp.eye(K, dtype=bool)[None], 1.0, R) * real[:, :, None] * real[:, None, :]
    a = to_host(R.sum(axis=(1, 2)) / xp.maximum(real.sum(axis=1), 1)).astype(np.float64)
    return np.where(a > ALIKE_LEAST, a, 1.0)


def log10_binom_tail_half(n: int, k: int) -> float:
    """log10 P(Bin(n, 1/2) >= k) (exact sum in log space for n <= 20000, Chernoff-Hoeffding beyond)."""
    n, k = int(n), int(k)
    if k <= n / 2:
        return 0.0
    if n <= 20000:
        lg = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(k, n + 1)]
        mx = max(lg)
        return (mx + math.log(sum(math.exp(v - mx) for v in lg)) - n * math.log(2)) / math.log(10)
    p = k / n
    kl = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p)) if p < 1 else math.log(2)
    return -n * kl / math.log(10)


# ============================================================================================ equaliser
def known_symbols(n_segments: int, fs_segments, parities, xp=np):
    """(values (S, 832) float32, known (S, 832) bool) of one row: segment syncs everywhere, the 728 known symbols of
    every field-sync segment with its parity (1 = middle PN63 inverted)."""
    from nacw.core.seq import atsc as seq_atsc
    S = int(n_segments)
    val = np.zeros((S, SEGMENT_SYMBOLS), dtype=np.float32)
    kn = np.zeros((S, SEGMENT_SYMBOLS), dtype=bool)
    val[:, :4] = np.asarray(SEGMENT_SYNC, dtype=np.float32)
    kn[:, :4] = True
    for s, par in zip(fs_segments, parities):
        if 0 <= s < S:
            lev, known = seq_atsc.field_sync_segment(int(par) & 1)
            lev = np.asarray(lev)
            known = np.asarray(known)
            val[s, :KNOWN_FS] = lev[:KNOWN_FS]
            kn[s, :KNOWN_FS] = True
            kn[s, KNOWN_FS:] = False
    return (val, kn) if xp is np else (xp.asarray(val), xp.asarray(kn))


def _slice(y, xp):
    return xp.clip(2 * xp.floor(y * 0.5) + 1, -7, 7)


def _corr_normal(zr, zi, a, nl: int, xp, F):
    """Normal equations of the block LS in Toeplitz form, from FFT correlations, for rows (nb, L): output m uses
    z[m + tau], tau = 0 .. nl - 1; a (nb, L) the targets at m (0 where none). Returns (R (nb, D, D) float64,
    p (nb, D) float64), D = 2 nl + 1 (Re taps, Im taps, constant)."""
    nb, L = zr.shape
    nfft = int(F.next_fast_len(L + nl + 1, real=True))     # linear: each backend's fastest
    Xr = F.rfft(zr, nfft, axis=1)
    Xi = F.rfft(zi, nfft, axis=1)
    A = F.rfft(a, nfft, axis=1)
    G = lambda u, v: F.irfft(xp.conj(u) * v, nfft, axis=1).astype(xp.float64)  # noqa: E731  sum_m u[m] v[m + tau]
    crr, cii, cri = G(Xr, Xr), G(Xi, Xi), G(Xr, Xi)
    car, cai = G(A, Xr), G(A, Xi)
    tau = xp.arange(nl)
    idx = (tau[None, :] - tau[:, None]) % nfft                          # [t1, t2] -> t2 - t1
    D = 2 * nl + 1
    R = xp.zeros((nb, D, D), dtype=xp.float64)
    Rri = cri[:, idx]
    R[:, :nl, :nl] = crr[:, idx]
    R[:, nl: 2 * nl, nl: 2 * nl] = cii[:, idx]
    R[:, :nl, nl: 2 * nl] = Rri
    R[:, nl: 2 * nl, :nl] = xp.swapaxes(Rri, 1, 2)
    sr = zr.sum(axis=1, dtype=xp.float64)
    si = zi.sum(axis=1, dtype=xp.float64)
    R[:, :nl, -1] = sr[:, None]
    R[:, -1, :nl] = sr[:, None]
    R[:, nl: 2 * nl, -1] = si[:, None]
    R[:, -1, nl: 2 * nl] = si[:, None]
    R[:, -1, -1] = (a != 0).sum(axis=1)
    p = xp.concatenate([car[:, :nl], cai[:, :nl], a.sum(axis=1, dtype=xp.float64)[:, None]], axis=1)
    return R, p


def _apply(zr, zi, c, nl: int, n_out: int, xp, F):
    """y[m] = sum_tau cr zr[m + tau] + ci zi[m + tau] + d and the quadrature yq[m] = sum cr zi[m + tau] - ci zr[m + tau],
    m < n_out, rows (nb, L), via FFT. Returns (y, yq) (nb, n_out) float32."""
    nb, L = zr.shape
    nfft = int(F.next_fast_len(L + nl, real=True))         # linear: each backend's fastest
    cr = c[:, :nl].astype(xp.float32)
    ci = c[:, nl: 2 * nl].astype(xp.float32)
    d = c[:, -1].astype(xp.float32)
    Zr, Zi = F.rfft(zr, nfft, axis=1), F.rfft(zi, nfft, axis=1)
    Cr = F.rfft(cr[:, ::-1], nfft, axis=1)
    Ci = F.rfft(ci[:, ::-1], nfft, axis=1)
    y = F.irfft(Zr * Cr + Zi * Ci, nfft, axis=1)[:, nl - 1: nl - 1 + n_out] + d[:, None]
    yq = F.irfft(Zi * Cr - Zr * Ci, nfft, axis=1)[:, nl - 1: nl - 1 + n_out]
    return y.astype(xp.float32), yq.astype(xp.float32)


def _spd_solve(A, p, xp):
    """Solve A c = p for every block (A (nb, D, D) symmetric positive definite: normal equations plus a ridge). Host:
    numpy.linalg.solve (LU, the reference). Device: batched Cholesky (cuSOLVER potrfBatched) and two triangular solves,
    2.3 ms for 12 blocks of 291 x 291 against 14.5 ms for cupy.linalg.solve's per-matrix LU loop (measured, phase 8F3);
    the solutions agree to about 1e-17 absolute on such systems."""
    if xp is np:
        return xp.linalg.solve(A, p[:, :, None])[:, :, 0]
    import cupyx.scipy.linalg as csl
    L = xp.linalg.cholesky(A)
    y = csl.solve_triangular(L, p[:, :, None], lower=True)
    return csl.solve_triangular(L, y, lower=True, trans="T")[:, :, 0]


def _known_device(ph_h, par_h, B: int, S: int, xp):
    """known_symbols of every row, built on the device from two cached field-sync rows (one per parity) and the rows'
    field-sync segments (a few small integers uploaded): the same values as the host's known_symbols."""
    from ._util import device_const

    def rows_host():
        from nacw.core.seq import atsc as seq_atsc
        v = np.zeros((2, SEGMENT_SYMBOLS), dtype=np.float32)
        for par in (0, 1):
            lev, _ = seq_atsc.field_sync_segment(par)
            v[par, :KNOWN_FS] = np.asarray(lev)[:KNOWN_FS]
        return v
    tv = device_const(("atsc_known_rows",), rows_host)                      # (2, 832): the two field-sync rows
    W = SEGMENT_SYMBOLS
    known_v = xp.zeros((B, S, W), dtype=xp.float32)
    known_m = xp.zeros((B, S, W), dtype=bool)
    known_v[:, :, :4] = xp.asarray(np.asarray(SEGMENT_SYNC, dtype=np.float32))
    known_m[:, :, :4] = True
    trip = []
    for b in range(B):
        fss = field_segments(int(ph_h[b]), S)
        pars = (par_h[b] + np.arange(fss.size)) & 1
        trip += [(b, int(s_), int(q)) for s_, q in zip(fss, pars) if 0 <= s_ < S]
    if trip:
        t = xp.asarray(np.array(trip, dtype=np.int64).T)
        known_v[t[0], t[1]] = tv[t[2]]
        known_m[t[0], t[1], :KNOWN_FS] = True
    return known_v, known_m


@dataclass
class Equalized:
    symbols: object        # (B, S, 832) float32, +-1 .. +-7 scale (0 where not equalised)
    valid: object          # (B, S) bool: segment equalised
    mer_db: object         # (B, S) float32 per segment, data symbols against the decisions
    phase: object          # (B, S) float32 residual carrier phase removed per segment (rad)
    n_taps: int = 0
    n_blocks: int = 0
    mer_known_db: object = None   # (B, S) float32 per block (copied to its segments): output against the KNOWN symbols
                                  # (field and segment syncs), not against slicer decisions (those lock and flatter)


def _blocks(phase_h, n_segments: int):
    """Host block table: one block per field sync, every segment to its nearest field sync.
    Returns [(row, s0, s1, field_sync_segments_in_block (array), index of the block's field sync among the row's)]."""
    S = int(n_segments)
    seg = np.arange(S)
    out = []
    for b, ph in enumerate(phase_h):
        fss = field_segments(int(ph), S)
        if fss.size == 0:
            continue
        owner = np.argmin(np.abs(seg[:, None] - fss[None, :]), axis=1)
        for k in range(fss.size):
            ss = np.nonzero(owner == k)[0]
            out.append((b, int(ss[0]), int(ss[-1]) + 1, k))
    return out


def equalize(ys, n_segments: int, phase, parity0, n_post: int = 96, n_pre: int = 48, dd_iters: int = 2,
             ridge: float = 1e-2, max_blocks: int = 12) -> Equalized:
    """Block least-squares equaliser of the symbol stream ys (B, >= S * 832) complex (from the front end) with the field
    syncs at segments phase + 313 k (`phase` (B,), `parity0` (B,) the parity of the first one; parities alternate).
    Every block of every row is solved in one batch (`max_blocks` at a time). See the module docstring. On the host the
    normal equations and the batched solves (291 x 291) run on one BLAS thread (core.blas.blas_threads): with the
    machine's 20 they took up to 99 s per capture on a loaded host instead of 4 (phase 7S round 2)."""
    if xp_of(ys) is np:
        from ..blas import blas_threads
        with blas_threads(1):
            return _equalize(ys, n_segments, phase, parity0, n_post, n_pre, dd_iters, ridge, max_blocks)
    return _equalize(ys, n_segments, phase, parity0, n_post, n_pre, dd_iters, ridge, max_blocks)


def _equalize(ys, n_segments: int, phase, parity0, n_post: int, n_pre: int, dd_iters: int, ridge: float, max_blocks: int) -> Equalized:
    xp = xp_of(ys)
    F = fft_of(ys)
    B = ys.shape[0]
    S = int(n_segments)
    N = S * SEGMENT_SYMBOLS
    W = SEGMENT_SYMBOLS
    ph_h = np.asarray(phase.get() if hasattr(phase, "get") else phase).astype(np.int64).reshape(-1)
    par_h = np.asarray(parity0.get() if hasattr(parity0, "get") else parity0).astype(np.int64).reshape(-1)
    nl = n_post + n_pre + 1
    out = xp.zeros((B, S, W), dtype=xp.float32)
    valid = xp.zeros((B, S), dtype=bool)
    mer = xp.full((B, S), -99.0, dtype=xp.float32)
    phs = xp.zeros((B, S), dtype=xp.float32)
    merk = xp.full((B, S), -99.0, dtype=xp.float32)
    blocks = _blocks(ph_h, S)
    if not blocks:
        return Equalized(out, valid, mer, phs, nl, 0, merk)
    # normalised streams: mean removed, E|Re| scaled to the 8-level mean |a| = 4
    z = ys[:, :N].astype(xp.complex64)
    z = z - z.mean(axis=1, keepdims=True)
    z = z / (xp.abs(z.real).mean(axis=1, keepdims=True) / 4.0 + 1e-12)
    zpad = xp.concatenate([xp.zeros((B, n_post), dtype=xp.complex64), z, xp.zeros((B, n_pre), dtype=xp.complex64)], axis=1)
    dev = xp is not np                 # phase 8F3: the device builds its tables itself and solves by Cholesky (below)
    if dev:
        known_v, known_m = _known_device(ph_h, par_h, B, S, xp)
    else:
        known_v = xp.zeros((B, S, W), dtype=xp.float32)
        known_m = xp.zeros((B, S, W), dtype=bool)
        for b in range(B):
            fss = field_segments(int(ph_h[b]), S)
            pars = (par_h[b] + np.arange(fss.size)) & 1
            v, m = known_symbols(S, fss, pars, xp)
            known_v[b], known_m[b] = v, m
    kvf = known_v.reshape(B, N)
    kmf = known_m.reshape(B, N)
    for c0 in range(0, len(blocks), max_blocks):
        bl = blocks[c0: c0 + max_blocks]
        nb = len(bl)
        Lseg = max(s1 - s0 for _, s0, s1, _ in bl)
        n_out = Lseg * W
        rows = np.array([r for r, _, _, _ in bl])
        s0s = np.array([s0 for _, s0, _, _ in bl])
        nseg = np.array([s1 - s0 for _, s0, s1, _ in bl])
        # z of each block: output m <-> stream n = s0 * 832 + m; taps z[n + j], j = -n_post .. n_pre
        if dev:                        # the same integer index tables, made on the device (were 10-25 MB uploads)
            rs0n = xp.asarray(np.stack([rows, s0s, nseg]).astype(np.int64))
            rwd, s0d, nsd = rs0n[0], rs0n[1], rs0n[2]
            m_ = xp.arange(n_out + nl - 1, dtype=xp.int64)
            inb = m_[None, :] < (nsd[:, None] * W + nl - 1)
            srcx = xp.where(inb, s0d[:, None] * W + m_[None, :], 0)
            Zb = xp.where(inb, zpad[rwd[:, None], srcx], 0).astype(xp.complex64)
            mo = xp.arange(n_out, dtype=xp.int64)
            ownx = mo[None, :] < (nsd[:, None] * W)
            opos = xp.where(ownx, s0d[:, None] * W + mo[None, :], 0)
            rws = rwd[:, None]
            segm = xp.arange(Lseg)[None, :] < nsd[:, None]
            ridx = xp.minimum(xp.clip((m_ - n_post) // W, 0, None)[None, :], (nsd - 1)[:, None])
        else:
            m_ = np.arange(n_out + nl - 1)
            src = (s0s[:, None] * W + m_[None, :])                                   # index into zpad
            inb = m_[None, :] < (nseg[:, None] * W + nl - 1)
            srcx = xp.asarray(np.where(inb, src, 0))
            Zb = xp.where(xp.asarray(inb), zpad[xp.asarray(rows)[:, None], srcx], 0).astype(xp.complex64)
            mo = np.arange(n_out)
            own = mo[None, :] < (nseg[:, None] * W)                                  # output positions of the block
            opos = xp.asarray(np.where(own, s0s[:, None] * W + mo[None, :], 0))
            rws = xp.asarray(rows)[:, None]
            ownx = xp.asarray(own)
            segm = xp.asarray(np.arange(Lseg)[None, :] < nseg[:, None])
            ridx = None
        kv = xp.where(ownx, kvf[rws, opos], 0)
        km = ownx & kmf[rws, opos]
        # ---- training on the known symbols
        kcount = km.sum(axis=1)
        K = int(kcount.max())
        if dev:                        # known positions first, in index order (the stable sort's order, by a scatter)
            order = xp.zeros((nb, K + 1), dtype=xp.int64)
            col = xp.where(km, xp.cumsum(km, axis=1) - 1, K)
            order[xp.arange(nb)[:, None], col] = xp.arange(n_out, dtype=xp.int64)[None, :]
            order = order[:, :K]
            kmask = xp.arange(K)[None, :] < kcount[:, None]
        else:
            order = xp.argsort(~km, axis=1, kind="stable")[:, :K]                      # known positions first
            kmask = xp.take_along_axis(km, order, axis=1)
        tau = xp.arange(nl)
        pos = order[:, :, None] + tau[None, None, :]                               # (nb, K, nl) into Zb
        Zt = xp.take_along_axis(Zb[:, None, :], pos.reshape(nb, 1, -1), axis=2).reshape(nb, K, nl)
        U = xp.concatenate([Zt.real, Zt.imag, xp.ones((nb, K, 1), dtype=xp.float32)], axis=2)
        U = xp.where(kmask[:, :, None], U, 0).astype(xp.float64)
        tgt = xp.where(kmask, xp.take_along_axis(kv, order, axis=1), 0).astype(xp.float64)
        R = xp.matmul(xp.swapaxes(U, 1, 2), U)
        p = xp.matmul(xp.swapaxes(U, 1, 2), tgt[:, :, None])[:, :, 0]
        eye = xp.eye(R.shape[1])[None]
        lam = ridge * xp.trace(R, axis1=1, axis2=2) / R.shape[1]
        c = _spd_solve(R + lam[:, None, None] * eye, p, xp)
        del U, Zt, pos
        # ---- decision-directed passes with per-segment phase
        rot = xp.zeros((nb, Lseg), dtype=xp.float32)
        for it in range(dd_iters + 1):
            # rotation per output segment, extended to the tap margins by the edge segments' values
            if not dev:
                ridx = xp.asarray(np.clip((m_ - n_post) // W, 0, None))
                ridx = xp.minimum(ridx[None, :], xp.asarray(nseg - 1)[:, None])
            Zr_ = Zb * xp.exp(-1j * xp.take_along_axis(rot, ridx, axis=1)).astype(xp.complex64)
            y, yq = _apply(Zr_.real, Zr_.imag, c, nl, n_out, xp, F)
            dec = xp.where(km, kv, _slice(y, xp))
            dec = xp.where(ownx, dec, 0)
            ys_, qs_, ds_ = (a.reshape(nb, Lseg, W) for a in (y, yq, dec))
            if it == dd_iters:
                break
            th = ((ds_ - ys_) * qs_).sum(axis=2) / xp.maximum((qs_ * qs_).sum(axis=2), 1e-9)
            th = xp.where(segm, xp.clip(th, -0.3, 0.3), 0)
            if Lseg >= 3:
                th = xp.concatenate([th[:, :1], (th[:, :-2] + th[:, 1:-1] + th[:, 2:]) / 3.0, th[:, -1:]], axis=1)
            rot = rot + th.astype(xp.float32)
            Zr_ = Zb * xp.exp(-1j * xp.take_along_axis(rot, ridx, axis=1)).astype(xp.complex64)
            a = xp.concatenate([dec, xp.zeros((nb, nl - 1), dtype=xp.float32)], axis=1)
            R, p = _corr_normal(Zr_.real, Zr_.imag, a, nl, xp, F)
            lam = ridge * 1e-2 * xp.trace(R, axis1=1, axis2=2) / R.shape[1]
            c = _spd_solve(R + lam[:, None, None] * eye, p, xp)
        data = (~km).reshape(nb, Lseg, W) & ownx.reshape(nb, Lseg, W)
        err = (((ys_ - ds_) ** 2) * data).sum(axis=2)
        pw = ((ds_ ** 2) * data).sum(axis=2)
        merb = (10 * xp.log10(xp.maximum(pw, 1e-9) / xp.maximum(err, 1e-9))).astype(xp.float32)
        ek = xp.where(km, (y - kv) ** 2, 0).sum(axis=1)
        pk = xp.where(km, kv ** 2, 0).sum(axis=1)
        mkb = (10 * xp.log10(xp.maximum(pk, 1e-9) / xp.maximum(ek, 1e-9))).astype(xp.float32)
        if dev:                        # every block's segments in one scatter (was five assignments per block)
            ix = xp.asarray(np.concatenate([np.stack([np.full(s1 - s0, i), np.arange(s1 - s0), np.full(s1 - s0, r),
                                                      np.arange(s0, s1)]) for i, (r, s0, s1, _) in enumerate(bl)], axis=1))
            bi, li, rr, ss = ix[0], ix[1], ix[2], ix[3]
            out[rr, ss] = ys_[bi, li]
            mer[rr, ss] = merb[bi, li]
            merk[rr, ss] = mkb[bi]
            phs[rr, ss] = rot[bi, li]
            valid[rr, ss] = True
            continue
        for i, (r, s0, s1, _) in enumerate(bl):
            n_ = s1 - s0
            out[r, s0:s1] = ys_[i, :n_]
            mer[r, s0:s1] = merb[i, :n_]
            merk[r, s0:s1] = mkb[i]
            phs[r, s0:s1] = rot[i, :n_]
            valid[r, s0:s1] = True
    return Equalized(out, valid, mer, phs, nl, len(blocks), merk)
