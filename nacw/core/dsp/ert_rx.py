"""The receiver of Itron's on-off keyed Manchester packets at 32.768 kchip/s, on NumPy or CuPy: front end, chip rate per burst, Manchester bits at the best clock offset, SCM and SCM+ syncs.

Shared by the waveforms itron_ert (whose module says how it works and what its hits are worth) and itron_idm (which looks for its own packets in the bits it returns).
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host, xp_of
from ..bits import int_to_bits
from . import fsk_rows as fr
from .correlate import hard_pattern_search
from .fsk import FskFront, fsk_front_end
from .ragged import row_sums

ERT_CHIP_RATE = 32768.0
ERT_FS = 524288.0                  # 16 samples per chip, 32 per bit
SCM_PREAMBLE = int("111110010101001100000", 2)                  # 0x1F2A60, 21 bits
SCMPLUS_PREAMBLE = 0x16A3
SCMPLUS_PROTOCOL_ID = 0x1E
SCM_BITS = 96
SCMPLUS_BITS = 128
SCM_SYNC = int_to_bits(SCM_PREAMBLE, 21)
SCMPLUS_SYNC = int_to_bits((SCMPLUS_PREAMBLE << 8) | SCMPLUS_PROTOCOL_ID, 24)
IDM_PROTOCOL_ID = 0x1C              # behind the same 16 bits: an IDM or NetIDM packet, one bit from SCM+ (itron_idm)
IDM_SYNC = int_to_bits((SCMPLUS_PREAMBLE << 8) | IDM_PROTOCOL_ID, 24)
SYNC_MAX_ERR = 2
RATE_BAND = (0.94, 1.06)           # chip-rate search band around 32768 Hz
CLOCK_OFFSETS = 32                 # chip-integration offsets per bit (two chips)
MANCHESTER_RATIO = 0.4             # a bit's chips differ by more than this share of their sum
MANCHESTER_MIN = 0.75              # share of valid bits a hit needs
PIECE_S, PIECE_HOP_S = 0.06, 0.05  # long bursts / records are searched in 60 ms pieces (a packet <= 8 ms fits one)
MARGIN = 64                        # samples added before / after each burst
MAX_ROWS = 400
ROW_CHUNK = 32                     # rows processed together (bounds the (rows, 32 offsets, bits) arrays)
OCCUPIED_HZ = 2 * ERT_CHIP_RATE    # an event's band: the main lobe of 32.768 kchip/s Manchester OOK


def front_end(iq, fs: float) -> FskFront:
    """524288 Sa/s, 90 kHz filter, bursts, centring, 60 kHz filter, envelope (`f` holds |y|)."""
    return fsk_front_end(iq, fs, ERT_FS, pre_cut=90e3, smooth_s=0.4e-3, min_len_s=2.5e-3, gap_s=1e-3, post_cut=60e3,
                         envelope=True)


FRONT = dict(fs_out=ERT_FS, pre_cut=90e3, smooth_s=0.4e-3, min_len_s=2.5e-3, gap_s=1e-3, post_cut=60e3, envelope=True)    # front_end's


def _rows(fe: FskFront, pieces: tuple[float, float] = (PIECE_S, PIECE_HOP_S)) -> list[tuple[int, int]]:
    """The stretches searched; `pieces` (s): the length and step a long burst is cut in (itron_idm, whose packet is 45 ms, asks for longer ones)."""
    n = fe.n
    piece, hop = int(pieces[0] * ERT_FS), int(pieces[1] * ERT_FS)
    out = []
    for a, b in zip(fe.start.tolist(), fe.end.tolist()):
        a0, b0 = max(int(a) - MARGIN, 0), min(int(b) + MARGIN, n)
        if b0 - a0 <= piece:
            out.append((a0, b0))
            continue
        s = a0
        while True:
            out.append((s, min(s + piece, b0)))
            if s + piece >= b0:
                break
            s += hop
    min_len = int(64 * 2 * ERT_FS / ERT_CHIP_RATE)        # 64 bits
    return [r for r in out if r[1] - r[0] >= min_len][:MAX_ROWS]


def chip_rates(e, valid, fs: float):
    """Chip rate of every row of the envelope e (R, L) from the line of the squared derivative within RATE_BAND;
    (rate (R,) host, ratio (R,) host) where ratio = line power / median power of 10-60 kHz (rate = nominal when the
    line is not 10 x above it)."""
    xp = xp_of(e)
    g = xp.diff(e, axis=1) ** 2
    vg = valid[:, 1:] & valid[:, :-1]
    cnt = xp.maximum(vg.sum(axis=1, keepdims=True), 1)
    g = xp.where(vg, g - (xp.where(vg, g, 0).sum(axis=1, keepdims=True) / cnt), 0).astype(xp.float32)
    L = int(g.shape[1])
    nfft = 1 << int(math.ceil(math.log2(max(L, 1024) * 4)))
    G = xp.abs(xp.fft.rfft(g, nfft, axis=1)) ** 2
    df = fs / nfft
    k0, k1 = int(math.ceil(RATE_BAND[0] * ERT_CHIP_RATE / df)), int(math.floor(RATE_BAND[1] * ERT_CHIP_RATE / df))
    band = G[:, k0: k1 + 1]
    j = xp.argmax(band, axis=1)
    kk = j + k0
    pk = xp.take_along_axis(G, kk[:, None], axis=1)[:, 0]
    lo = xp.take_along_axis(G, (kk - 1)[:, None], axis=1)[:, 0]
    hi = xp.take_along_axis(G, (kk + 1)[:, None], axis=1)[:, 0]
    la, l0, lb = xp.log(lo + 1e-30), xp.log(pk + 1e-30), xp.log(hi + 1e-30)
    den = la - 2 * l0 + lb
    dk = xp.where(den != 0, 0.5 * (la - lb) / xp.where(den != 0, den, 1), 0)
    rate = (kk + dk) * df
    ref = xp.median(G[:, int(10e3 / df): int(60e3 / df)], axis=1)
    ratio = pk / xp.maximum(ref, 1e-30)
    rate = xp.where(ratio > 10, rate, ERT_CHIP_RATE)
    return to_host(rate).astype(np.float64), to_host(ratio).astype(np.float64)


def chip_soft(e, valid, spc):
    """Manchester soft bits of every row at CLOCK_OFFSETS offsets per bit: e (R, L) envelope, spc (R,) samples per
    chip (host). Returns v (R, K, nb) = chip0 - chip1, en (R, K, nb) = chip0 + chip1, ok (R, K, nb) inside the row."""
    xp = xp_of(e)
    R, L = e.shape
    c = xp.concatenate([xp.zeros((R, 1), dtype=xp.float64), xp.cumsum(xp.where(valid, e, 0), axis=1, dtype=xp.float64)], axis=1)
    lens = valid.sum(axis=1)
    s = xp.asarray(spc, dtype=xp.float64)[:, None, None]
    nb = int(L // (2 * float(np.min(spc)))) - 1
    k = xp.arange(CLOCK_OFFSETS, dtype=xp.float64)[None, :, None] * (2 * s / CLOCK_OFFSETS)
    t = k + xp.arange(2 * nb + 1, dtype=xp.float64)[None, None, :] * s           # chip edges (R, K, 2 nb + 1)
    i = xp.clip(xp.floor(t).astype(xp.int64), 0, L - 1)
    fr = xp.clip(t - i, 0.0, 1.0)
    flat_i = i.reshape(R, -1)
    c0 = xp.take_along_axis(c, flat_i, axis=1).reshape(t.shape)
    c1 = xp.take_along_axis(c, flat_i + 1, axis=1).reshape(t.shape)
    ct = c0 + fr * (c1 - c0)
    chips = (ct[..., 1:] - ct[..., :-1]).astype(xp.float32)
    v = chips[..., 0::2] - chips[..., 1::2]
    en = chips[..., 0::2] + chips[..., 1::2]
    ok = t[..., 2::2] <= lens[:, None, None]
    return v, en, ok


def search(fe: FskFront, pieces: tuple[float, float] = (PIECE_S, PIECE_HOP_S)) -> tuple[list[dict], dict]:
    """SCM / SCM+ sync hits (one per packet, each with its Manchester-valid share) and the search bookkeeping.
    Returns (hits, info): info holds the window counts for the bound, the rows, the per-row chip rates and the host
    bits of every row."""
    f = fe.f
    xp = xp_of(f)
    rows = _rows(fe, pieces)
    info = {"rows": rows, "n21": 0, "n24": 0, "rates": np.zeros(0), "line_ratio": np.zeros(0), "_bits": [], "_valid": []}
    if not rows:
        return [], info
    a_all = np.array([r[0] for r in rows], dtype=np.int64)
    b_all = np.array([r[1] for r in rows], dtype=np.int64)
    hits: list[dict] = []
    rates_all, ratio_all, bits_rows, good_rows, nvalid_all = [], [], [], [], []
    for c0 in range(0, len(rows), ROW_CHUNK):
        a, b = a_all[c0: c0 + ROW_CHUNK], b_all[c0: c0 + ROW_CHUNK]
        L = int((b - a).max())
        ax, bx = xp.asarray(a), xp.asarray(b)
        idx = ax[:, None] + xp.arange(L)[None, :]
        valid = idx < bx[:, None]
        e = xp.where(valid, f[xp.minimum(idx, fe.n - 1)], 0).astype(xp.float32)
        rates, ratio = chip_rates(e, valid, fe.fs)
        spc = fe.fs / rates
        v, en, ok = chip_soft(e, valid, spc)
        nb = int(v.shape[2])
        eye = xp.where(ok, xp.abs(v), 0).sum(axis=2) / xp.maximum(xp.where(ok, en, 0).sum(axis=2), 1e-12)
        kbest = xp.argmax(eye, axis=1)
        vb = xp.take_along_axis(v, kbest[:, None, None], axis=1)[:, 0]
        eb = xp.take_along_axis(en, kbest[:, None, None], axis=1)[:, 0]
        okb = xp.take_along_axis(ok, kbest[:, None, None], axis=1)[:, 0]
        bits = (vb > 0).astype(xp.uint8)
        good = (xp.abs(vb) > MANCHESTER_RATIO * eb) & okb
        nvalid = to_host(okb.sum(axis=1)).astype(np.int64)
        koff = to_host(kbest).astype(np.int64)
        good_h, bits_h = to_host(good), to_host(bits).astype(np.uint8)
        for kind, pat, n_pkt in (("SCM", SCM_SYNC, SCM_BITS), ("SCM+", SCMPLUS_SYNC, SCMPLUS_BITS)):
            m = len(pat)
            if nb < m:
                continue
            bank = xp.asarray(np.stack([pat, 1 - pat]))
            hit, nerr = hard_pattern_search(bits, bank, max_err=SYNC_MAX_ERR)          # (R, 2, nb - m + 1)
            pos_ok = (xp.arange(nb - m + 1)[None, :] + m) <= xp.asarray(nvalid)[:, None]
            hit = hit & pos_ok[:, None, :]
            r_i, p_i, s_i = (to_host(x).astype(np.int64) for x in xp.nonzero(hit))
            if len(r_i) == 0:
                continue
            err = to_host(nerr[xp.asarray(r_i), xp.asarray(p_i), xp.asarray(s_i)]).astype(np.int64)
            for r, p, s, ne in zip(r_i, p_i, s_i, err):
                if kind == "SCM+" and is_idm(bits_h[r, s: s + m], p):
                    continue
                hits.append(_hit(kind, n_pkt, int(c0 + r), good_h[r], int(nvalid[r]), int(p), int(s), int(ne), int(a[r]),
                                 float(rates[r]), fe.fs, int(koff[r])))
        rates_all.append(rates)
        ratio_all.append(ratio)
        nvalid_all.append(nvalid)
        for r in range(len(a)):
            bits_rows.append(bits_h[r, : nvalid[r]])
            good_rows.append(good_h[r, : nvalid[r]])
    nvalid = np.concatenate(nvalid_all)
    info.update({"n21": int(np.maximum(nvalid - 21 + 1, 0).sum()), "n24": int(np.maximum(nvalid - 24 + 1, 0).sum()),
                 "rates": np.concatenate(rates_all), "line_ratio": np.concatenate(ratio_all)})
    info["_bits"] = bits_rows
    info["_valid"] = good_rows
    return _one_per_packet(hits), info


def _hit(kind: str, n_pkt: int, row: int, good, nvalid: int, p: int, s: int, ne: int, a: int, rate: float, fs: float, koff: int) -> dict:
    """One sync hit of piece `row` (its first sample a, chip rate, clock offset koff) at bit s, with the Manchester-valid
    share of the bits of its packet."""
    span = good[s: min(s + n_pkt, nvalid)]
    bit_samp = 2 * (fs / rate)
    return {"kind": kind, "row": row, "bit": s, "inv": bool(p == 1), "n_err": ne,
            "sample": int(a + round(koff * bit_samp / CLOCK_OFFSETS + s * bit_samp)), "chip_rate_hz": round(rate, 1),
            "manchester": round(float(span.mean()) if len(span) else 0.0, 3)}


def is_idm(bits24, inv) -> bool:
    """These 24 bits are exactly the sync and protocol id of an IDM packet: no SCM+ packet with an error."""
    return bool(np.array_equal(np.asarray(bits24) ^ int(inv), IDM_SYNC))


def _one_per_packet(hits: list[dict]) -> list[dict]:
    """One hit per packet: hits closer than one sync length (in samples) are the same packet; a Manchester-valid one with
    the fewest errors is kept."""
    def rank(h):
        return (h["manchester"] < MANCHESTER_MIN, h["n_err"], -h["manchester"])
    hits.sort(key=lambda h: (h["sample"], h["n_err"]))
    merged: list[dict] = []
    for h in hits:
        if merged and abs(h["sample"] - merged[-1]["sample"]) < 21 * 32:
            if rank(h) < rank(merged[-1]):
                merged[-1] = h
            continue
        merged.append(h)
    return merged


# ------------------------------------------------------------------------------------------ many emissions (device)
EYE_BLOCK = 32                     # bits of one partial eye sum
PIECES_PER_PASS = 96               # pieces of one device pass (of any number of emissions)

_CHIP = r"""
/* the envelope of a piece integrated over [t0, t1) samples (fractional ends), zero past its len samples */
template<typename T> __device__ double ert_chip(T& e, long long base, long long len, double t0, double t1) {
    long long i0 = (long long)floor(t0), i1 = (long long)floor(t1);
    double acc = 0.0;
    for (long long j = i0; j < i1 && j < len; ++j) acc += (double)e[base + j];
    if (i1 < len) acc += (t1 - (double)i1) * (double)e[base + i1];
    if (i0 < len) acc -= (t0 - (double)i0) * (double)e[base + i0];
    return acc;
}
"""


def _chip_rates_rows(f, base, ln, nfft: int, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """chip_rates of pieces of the flat envelope f (starts `base`, lengths `ln`; host arrays) at one FFT length: host rates
    and line ratios."""
    cp = xp_of(f)
    R, L = len(base), int(ln.max()) - 1
    t = fr._i64(base, ln)
    g = cp.empty((R, L), dtype=cp.float32)
    fr.kernel("ert_diff", "raw float32 e, raw int64 t, int64 R, int64 L", "float32 g", """
        long long r = i / L, j = i - r * L;
        float d = 0.0f;
        if (j + 1 < t[R + r]) d = e[t[r] + j + 1] - e[t[r] + j];
        g = d * d;""")(f, t, R, L, g)
    mean = (row_sums(g, ln - 1) / cp.maximum(t[R:] - 1, 1)).astype(cp.float32)
    g = cp.where(cp.arange(L)[None, :] < t[R:, None] - 1, g - mean[:, None], 0).astype(cp.float32)
    G = cp.fft.rfft(g, nfft, axis=1)
    G = (G.real ** 2 + G.imag ** 2).astype(cp.float32)
    df, K = fs / nfft, int(G.shape[1])
    k0, k1 = int(math.ceil(RATE_BAND[0] * ERT_CHIP_RATE / df)), int(math.floor(RATE_BAND[1] * ERT_CHIP_RATE / df))
    kk = cp.asnumpy(cp.argmax(G[:, k0: k1 + 1], axis=1)).astype(np.int64) + k0
    at = np.arange(R, dtype=np.int64) * K
    lo, pk, hi = fr.fetch(fr.take(G, at + kk - 1, at, at + K, 3))[0].astype(np.float64).T
    a, b = int(10e3 / df), int(60e3 / df)
    ref = fr.segment_quantiles(G, at + a, np.full(R, b - a, dtype=np.int64), ["median"])[0].astype(np.float64)
    la, l0, lb = np.log(lo + 1e-30), np.log(pk + 1e-30), np.log(hi + 1e-30)
    den = la - 2 * l0 + lb
    rate = (kk + np.where(den != 0, 0.5 * (la - lb) / np.where(den != 0, den, 1), 0)) * df
    ratio = pk / np.maximum(ref, 1e-30)
    return np.where(ratio > 10, rate, ERT_CHIP_RATE), ratio


def _bits_rows(f, base, ln, spc, cap) -> tuple[np.ndarray, np.ndarray]:
    """The Manchester bits of every piece at its best clock offset (chip_soft and the eye of `search`, chips integrated
    directly): (offset (R,), code (R, max cap) uint8) on the host; code = bit | Manchester-valid << 1, 255 past the piece's
    bits (at most cap of them)."""
    cp = xp_of(f)
    R, nb = len(base), max(int(cap.max()), 1)
    t, s = fr._i64(base, ln, cap), cp.asarray(spc)
    Q = -(-nb // EYE_BLOCK)                              # partial sums over 32 bits, then their sum: short kernels
    part = cp.empty((R, CLOCK_OFFSETS, Q), dtype=cp.complex128)
    fr.kernel("ert_eye", "raw float32 e, raw int64 t, raw float64 s, int64 R, int64 K, int64 Q, int64 M", "complex128 y", """
        long long q = i % Q, k = (i / Q) % K, r = i / Q / K, len = t[R + r], n = t[2 * R + r];
        double sp = s[r], t0 = (double)k * (2.0 * sp / (double)K), sv = 0.0, se = 0.0;
        for (long long j = q * M; j < n && j < (q + 1) * M; ++j) {
            double a = t0 + (double)(2 * j) * sp, b = t0 + (double)(2 * j + 1) * sp, c = t0 + (double)(2 * j + 2) * sp;
            if (!(c <= (double)len)) break;
            double x = ert_chip(e, t[r], len, a, b), z = ert_chip(e, t[r], len, b, c);
            sv += fabs(x - z); se += x + z;
        }
        y = complex<double>(sv, se);""", _CHIP)(f, t, s, R, CLOCK_OFFSETS, Q, EYE_BLOCK, part)
    eye = cp.empty((R, CLOCK_OFFSETS), dtype=cp.float64)
    fr.kernel("ert_eye2", "raw complex128 p, int64 Q", "float64 y", """
        double sv = 0.0, se = 0.0;
        for (long long q = 0; q < Q; ++q) { const complex<double> v = p[i * Q + q]; sv += v.real(); se += v.imag(); }
        y = sv / fmax(se, 1e-12);""")(part, Q, eye)
    k = cp.argmax(eye, axis=1).astype(cp.int64)
    code = cp.empty((R, nb), dtype=cp.uint8)
    fr.kernel("ert_bits", "raw float32 e, raw int64 t, raw float64 s, raw int64 kb, int64 R, int64 K, int64 nb, float64 ratio", "uint8 c", """
        long long r = i / nb, j = i - r * nb, len = t[R + r], n = t[2 * R + r];
        double sp = s[r], t0 = (double)kb[r] * (2.0 * sp / (double)K);
        double a = t0 + (double)(2 * j) * sp, b = t0 + (double)(2 * j + 1) * sp, d = t0 + (double)(2 * j + 2) * sp;
        c = 255;
        if (j < n && d <= (double)len) {
            double x = ert_chip(e, t[r], len, a, b), z = ert_chip(e, t[r], len, b, d);
            c = (unsigned char)((x - z > 0.0) | ((fabs(x - z) > ratio * (x + z)) << 1));
        }""", _CHIP)(f, t, s, k, R, CLOCK_OFFSETS, nb, MANCHESTER_RATIO, code)
    k, code = fr.fetch(k, code)
    return k, code


def _find_syncs(bits: np.ndarray, nvalid: np.ndarray, pat: np.ndarray):
    """Windows of the bits (R, nb) within SYNC_MAX_ERR errors of the pattern or its complement, inside each row's valid
    bits: (row, polarity, bit, errors) in that order, as hard_pattern_search finds them."""
    m, W = len(pat), bits.shape[1] - len(pat) + 1
    if W <= 0:
        return [np.zeros(0, dtype=np.int64)] * 4
    code = np.zeros((bits.shape[0], W), dtype=np.uint32)
    for j in range(m):
        code = (code << np.uint32(1)) | bits[:, j: j + W]
    want = np.uint32(int("".join(str(int(b)) for b in pat), 2))
    e0 = np.bitwise_count(code ^ want).astype(np.int64)
    err = np.stack([e0, m - e0], axis=1)
    hit = (err <= SYNC_MAX_ERR) & ((np.arange(W) + m)[None, None, :] <= nvalid[:, None, None])
    r, p, s = np.nonzero(hit)
    return r, p, s, err[r, p, s]


def search_rows(b: "fr.FskRows", pieces: tuple[float, float] = (PIECE_S, PIECE_HOP_S)) -> list[tuple[list[dict], dict]]:
    """search of every row of a device front end: the 60 ms pieces of all emissions together (each with the FFT length and
    bit count it has in its own emission's search), their bits in one transfer per pass, the syncs found on the host's
    bits, and every Manchester-valid hit's carrier (`_lag1`, what hit_events reads). Each row's result is search's."""
    out: list = []
    pc: list = []                                        # (emission, chunk, start, end) of every piece
    for i in range(b.B):
        rows = _rows(b.row(i), pieces)
        out.append(([], {"rows": rows, "n21": 0, "n24": 0, "rates": np.zeros(0), "line_ratio": np.zeros(0), "_bits": [], "_valid": []}))
        pc += [(i, j // ROW_CHUNK, x, y) for j, (x, y) in enumerate(rows)]
    if not pc:
        return out
    em, ch, a, e = (np.array(v, dtype=np.int64) for v in zip(*pc))
    ln = e - a
    base = em * b.N + a
    key = em * (1 << 20) + ch                            # one chunk of one emission's own search
    _, inv = np.unique(key, return_inverse=True)
    Lc = np.zeros(inv.max() + 1, dtype=np.int64)
    np.maximum.at(Lc, inv, ln)
    nfft = np.array([1 << int(math.ceil(math.log2(max(int(v) - 1, 1024) * 4))) for v in Lc], dtype=np.int64)[inv]
    f = b.f.reshape(-1)
    rates, ratio = np.zeros(len(em)), np.zeros(len(em))
    for nf in np.unique(nfft):
        ids = np.flatnonzero(nfft == nf)
        for j in range(0, len(ids), PIECES_PER_PASS):
            k = ids[j: j + PIECES_PER_PASS]
            rates[k], ratio[k] = _chip_rates_rows(f, base[k], ln[k], int(nf), b.fs)
    spc = b.fs / rates
    smin = np.full(len(Lc), np.inf)
    np.minimum.at(smin, inv, spc)
    cap = np.maximum((Lc // (2 * smin)).astype(np.int64) - 1, 0)[inv]
    order = np.argsort(-ln, kind="stable")
    bits: list = [None] * len(em)
    good: list = [None] * len(em)
    koff = np.zeros(len(em), dtype=np.int64)
    nvalid = np.zeros(len(em), dtype=np.int64)
    raw: dict = {}
    for j in range(0, len(order), PIECES_PER_PASS):
        k = order[j: j + PIECES_PER_PASS]
        koff[k], code = _bits_rows(f, base[k], ln[k], spc[k], cap[k])
        nvalid[k] = (code != 255).sum(axis=1)
        bt, gd = code & 1, (code & 2) != 0
        bt[code == 255] = 0
        gd[code == 255] = False
        for x, q in enumerate(k):
            bits[q], good[q] = bt[x, : nvalid[q]].copy(), gd[x, : nvalid[q]].copy()
        for kind, pat, n_pkt in (("SCM", SCM_SYNC, SCM_BITS), ("SCM+", SCMPLUS_SYNC, SCMPLUS_BITS)):
            for r, p, s, ne in zip(*(v.tolist() for v in _find_syncs(bt, nvalid[k], pat))):
                if not (kind == "SCM+" and is_idm(bt[r, s: s + len(pat)], p)):
                    raw.setdefault((int(k[r]), kind), []).append((n_pkt, p, s, ne))
    first = np.searchsorted(em, np.arange(b.B + 1))
    for i, (hits, info) in enumerate(out):
        q0, q1 = int(first[i]), int(first[i + 1])
        for c0 in range(q0, q1, ROW_CHUNK):               # the order `search` finds them in: chunk, kind, piece, polarity, bit
            for kind in ("SCM", "SCM+"):
                for q in range(c0, min(c0 + ROW_CHUNK, q1)):
                    for n_pkt, p, s, ne in raw.get((q, kind), ()):
                        hits.append(_hit(kind, n_pkt, q - q0, good[q], int(nvalid[q]), p, s, ne, int(a[q]), float(rates[q]), b.fs, int(koff[q])))
        nv = nvalid[q0: q1]
        info.update({"n21": int(np.maximum(nv - 21 + 1, 0).sum()), "n24": int(np.maximum(nv - 24 + 1, 0).sum()), "rates": rates[q0: q1],
                     "line_ratio": ratio[q0: q1], "_bits": bits[q0: q1], "_valid": good[q0: q1]})
        out[i] = (_one_per_packet(hits), info)
    valid = [(i, h) for i, (hits, _) in enumerate(out) for h in hits if h["manchester"] >= MANCHESTER_MIN]
    if valid:
        cp = xp_of(b.y)
        sp = [packet_span(b.row(i), h) for i, h in valid]
        z = cp.empty(len(valid), dtype=cp.complex128)
        fr.kernel("ert_lag1", "raw complex64 y, raw int64 t, int64 H", "complex128 z", """
            double re = 0.0, im = 0.0;
            for (long long j = t[i]; j + 1 < t[H + i]; ++j) {
                const complex<float> u = y[j + 1], v = y[j];
                re += (double)(u.real() * v.real() + u.imag() * v.imag());
                im += (double)(u.imag() * v.real() - u.real() * v.imag());
            }
            z = complex<double>(re, im);""")(b.y, fr._i64([i * b.N + x for (i, _), (x, _) in zip(valid, sp)],
                                                          [i * b.N + y for (i, _), (_, y) in zip(valid, sp)]), len(valid), z)
        for (_, h), v in zip(valid, fr.fetch(z)[0]):
            h["_lag1"] = complex(v)
    return out


def packet_span(fe: FskFront, h: dict) -> tuple[int, int]:
    """[a, b) samples at fe.fs of hit h's packet: 96 (SCM) / 128 (SCM+) bits of two chips from its sync, clipped."""
    n_bits = SCM_BITS if h["kind"] == "SCM" else SCMPLUS_BITS
    a = min(max(int(h["sample"]), 0), int(fe.n))
    b = int(h["sample"]) + int(round(2 * n_bits * fe.fs / float(h.get("chip_rate_hz") or ERT_CHIP_RATE)))
    return a, max(min(b, int(fe.n)), a + 1)
