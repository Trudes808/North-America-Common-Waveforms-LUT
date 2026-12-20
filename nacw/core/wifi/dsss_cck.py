"""802.11b HR/DSSS complementary code keying (CCK, 5.5 / 11 Mbit/s): payload demodulation from the band cut, at
the chip timing and carrier offset of the PPDU's Barker-spread preamble and header. NumPy or CuPy.

    C, lab = codebook(11.0)                          # (64, 8) codewords with phi1 = 0, (64, 6) their bits d2..d7
    res = demod_ppdus(y, fs, ppdus)                  # per PPDU: CckPayload (descrambled PSDU bits ...) or None

Chain (per PPDU, batched over the PPDUs of one rate):
1. Chip instants. The Barker symbols' code epochs (`Ppdu.hdr_times`, from the one before the SFD to the header's
   last) are fitted by a line (epoch = e0 + m T); chip j after e0 is centred at e0 + (j + 1/2) T / 11 - 1/2 samples
   (a sample stands for the instant half a sample after it: the template convention of nacw.core.dsp.dsss). The
   payload's chips follow the header's without a gap.
2. Chip equaliser. The received band (carrier offset removed) is interpolated (Keys cubic) at each chip centre
   +- d half chips, d = -EQ_HALF .. EQ_HALF; a linear equaliser over those 2 EQ_HALF + 1 taps is fitted by least
   squares (ridge EQ_RIDGE) to the known chips of the SFD and the PLCP header (Barker-11 times the symbol phases
   decided on them; the header passed its CRC-16), and applied to the payload chips. It absorbs the transmit pulse,
   the receiver's band limit, residual timing and multipath within +-EQ_HALF / 2 chips.
3. CCK decisions. Every 8 chips are correlated with the codewords (phi1 = 0); the largest |correlation| gives
   phi2..phi4 (the codeword's bits) and its angle phi1. The phase change of phi1 from the previous symbol (the
   first symbol: from the PLCP header's last symbol), less pi on odd symbols (numbered from 0), gives d0 d1 by
   the DQPSK table.
4. The scrambled bit stream (d0 first in each symbol) is descrambled continuing from the header's last 7
   scrambled bits (decided on the header symbols).

Constants and sources (IEEE 802.11-2020 16.3.6 HR/DSSS, as transcribed in the catalog's reference implementation
sinhavikashk/Wifi-SSID-Detection-using-SDR src/wifi_dsss_rx.m, functions cck_chips / cck_codebook / demod_cck,
read 2026-12-19):
  * codeword c = (e^{j(p1+p2+p3+p4)}, e^{j(p1+p3+p4)}, e^{j(p1+p2+p4)}, -e^{j(p1+p4)}, e^{j(p1+p2+p3)},
    e^{j(p1+p3)}, -e^{j(p1+p2)}, e^{j p1}), c0 sent first;
  * 11 Mbit/s: (d2 d3), (d4 d5), (d6 d7) -> p2, p3, p4 by the QPSK table 00 -> 0, 01 -> pi/2, 10 -> pi,
    11 -> 3 pi/2; 5.5 Mbit/s: p2 = d2 pi + pi/2, p3 = 0, p4 = d3 pi;
  * p1 by the DQPSK table of the 2 Mbit/s mode (`qam.dpsk_table("80211b_dqpsk")`), relative to the header's last
    symbol, with an extra pi on every odd-numbered symbol. The reference tries both symbol parities and keeps the
    one whose FCS passes; here only the standard's (odd symbols, numbered from 0) is used, so an FCS pass on a real
    capture checks it.
  * PSDU octets from LENGTH: `dsss_plcp.psdu_octets` (11 Mbit/s: SERVICE b7 length extension).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import qam
from ..seq import wifi as _w
from . import dsss_plcp

EQ_HALF = 3                     # equaliser taps at chip centre + d half chips, d = -EQ_HALF .. EQ_HALF
EQ_RIDGE = 1e-3                 # ridge, relative to the mean regressor power
BITS_PER_SYMBOL = {5.5: 4, 11.0: 8}


@lru_cache(maxsize=4)
def codebook(rate: float):
    """(K, 8) complex64 CCK codewords with phi1 = 0 and their (K, m) uint8 bits (d2 .. d7 for 11 Mbit/s, d2 d3 for
    5.5 Mbit/s), host, read-only."""
    def chips(p2, p3, p4):
        e = np.exp
        return np.array([e(1j * (p2 + p3 + p4)), e(1j * (p3 + p4)), e(1j * (p2 + p4)), -e(1j * p4),
                         e(1j * (p2 + p3)), e(1j * p3), -e(1j * p2), 1.0], dtype=np.complex128)
    words, labels = [], []
    if float(rate) == 11.0:
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    words.append(chips(a * np.pi / 2, b * np.pi / 2, c * np.pi / 2))
                    labels.append([a >> 1, a & 1, b >> 1, b & 1, c >> 1, c & 1])
    elif float(rate) == 5.5:
        for d2 in range(2):
            for d3 in range(2):
                words.append(chips(d2 * np.pi + np.pi / 2, 0.0, d3 * np.pi))
                labels.append([d2, d3])
    else:
        raise ValueError("CCK rates are 5.5 and 11 Mbit/s")
    C = np.asarray(words).astype(np.complex64)
    L = np.asarray(labels, dtype=np.uint8)
    C.setflags(write=False)
    L.setflags(write=False)
    return C, L


def _interp(y, pos):
    """Keys cubic (a = -1/2) interpolation of the 1-D row y at float positions pos (any shape); 0 outside."""
    xp = xp_of(y)
    N = int(y.shape[0])
    i0 = xp.floor(pos)
    t = (pos - i0).astype(xp.float32)
    i0 = i0.astype(xp.int64)
    t2, t3 = t * t, t * t * t
    w = (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)
    out = None
    for j, wj in zip(range(-1, 3), w):
        v = y[xp.clip(i0 + j, 0, N - 1)] * wj
        out = v if out is None else out + v
    return xp.where((pos >= 0) & (pos <= N - 1), out, 0).astype(xp.complex64)


def header_decisions(sym: np.ndarray, short: bool, cfo_hz: float, period: float, fs: float):
    """From the despread symbols of the one before the SFD to the header's last (host): the decided phase of every
    symbol relative to the first (radians, (n,)) and the scrambled bits of the header (48,) in transmission order."""
    z = sym[1:] * np.conj(sym[:-1])
    z = z * np.exp(-2j * np.pi * cfo_hz * period / fs)
    n_sfd = 16
    n_hdr = 24 if short else 48
    ang = np.angle(z)
    d = np.where(np.cos(ang) < 0, np.pi, 0.0)                         # DBPSK decisions (SFD, long header)
    s_bits = (d > 0).astype(np.uint8)
    hdr_bits = s_bits[n_sfd: n_sfd + 48]
    if short:
        t = qam.dpsk_table("80211b_dqpsk")                            # index = 2 d0 + d1
        zz = z[n_sfd: n_sfd + n_hdr]
        k = np.argmax(np.real(zz[:, None] * np.exp(-1j * t[None, :])), axis=1)
        d[n_sfd: n_sfd + n_hdr] = t[k]
        hdr_bits = np.stack([k >> 1, k & 1], axis=1).reshape(-1).astype(np.uint8)
    theta = np.concatenate([[0.0], np.cumsum(d)])
    return theta, hdr_bits


@dataclass
class CckPayload:
    """The demodulated payload of one CCK PPDU (host)."""

    bits: np.ndarray            # descrambled PSDU bits, octets x 8, transmission order
    power_ratio: float          # mean received power at the payload's chips / at the SFD + header chips
    chip_snr_db: float          # training fit: chip power / residual of the equaliser on the SFD + header


def demod_ppdus(y, fs: float, ppdus) -> list:
    """CckPayload of every 5.5 / 11 Mbit/s CCK PPDU in `ppdus` (nacw.core.wifi.dsss_burst.Ppdu with crc_ok and a
    complete payload inside y), None for the others (and for PBCC, SERVICE b3). Batched per rate on y's device."""
    out: list = [None] * len(ppdus)
    for rate in (5.5, 11.0):
        idx = [i for i, p in enumerate(ppdus)
               if p.crc_ok and p.rate_mbps == rate and p.payload_complete and p.hdr_symbols is not None
               and not (p.service >> 3) & 1]
        if idx:
            res = _demod_rate(y, fs, [ppdus[i] for i in idx], rate)
            for i, r in zip(idx, res):
                out[i] = r
    return out


def _demod_rate(y, fs: float, pp: list, rate: float) -> list:
    xp = xp_of(y)
    C, lab = codebook(rate)
    m = BITS_PER_SYMBOL[rate]
    B = len(pp)
    n_oct = [int(dsss_plcp.psdu_octets(p.length_us, p.signal, p.service)) for p in pp]
    n_sym = [max(0, 8 * o // m) for o in n_oct]
    S = max(max(n_sym), 1)
    n_tr = max(len(p.hdr_symbols) - 1 for p in pp)                     # training symbols (SFD + header)
    D = 2 * EQ_HALF + 1
    barker = np.asarray(_w.barker11(), dtype=np.float64)
    # host tables: chip positions, training targets, masks, reference phases, descrambler prefixes
    tr_pos = np.zeros((B, n_tr * 11), dtype=np.float64)
    tr_x = np.zeros((B, n_tr * 11), dtype=np.complex64)
    tr_ok = np.zeros((B, n_tr * 11), dtype=bool)
    pay_pos = np.zeros((B, S * 8), dtype=np.float64)
    pay_ok = np.zeros((B, S), dtype=bool)
    ref = np.zeros(B, dtype=np.float64)
    prefix = np.zeros((B, 7), dtype=np.uint8)
    cfo = np.zeros(B, dtype=np.float64)
    for b, p in enumerate(pp):
        short = p.preamble == "short"
        theta, hbits = header_decisions(np.asarray(p.hdr_symbols), short, p.cfo_hz, p.period, fs)
        times = np.asarray(p.hdr_times, dtype=np.float64)
        k = np.arange(times.size, dtype=np.float64)
        T, e0 = np.polyfit(k, times, 1)                                  # epoch = e0 + k T
        Tc = T / 11.0
        n = times.size - 1                                               # SFD + header symbols (after the first)
        j = np.arange(11 * n, dtype=np.float64)
        tr_pos[b, : 11 * n] = e0 + T + (j + 0.5) * Tc - 0.5
        tr_x[b, : 11 * n] = (np.repeat(np.exp(1j * theta[1:]), 11) * np.tile(barker, n)).astype(np.complex64)
        tr_ok[b, : 11 * n] = True
        jp = np.arange(8 * n_sym[b], dtype=np.float64)
        pay_pos[b, : jp.size] = e0 + (n + 1) * T + (jp + 0.5) * Tc - 0.5
        pay_ok[b, : n_sym[b]] = True
        ref[b] = theta[-1]
        prefix[b] = hbits[-7:]
        cfo[b] = p.cfo_hz
    d_off = np.arange(-EQ_HALF, EQ_HALF + 1, dtype=np.float64)

    def regress(pos_h, Tc_h):
        pos = xp.asarray(pos_h)[:, :, None] + xp.asarray(Tc_h)[:, None, None] * 0.5 * xp.asarray(d_off)[None, None, :]
        r = _interp(y, pos)                                              # (B, n, D)
        rot = xp.exp(-2j * np.pi * xp.asarray(cfo)[:, None, None] * pos / fs).astype(xp.complex64)
        return r * rot
    Tc_all = np.array([np.polyfit(np.arange(len(p.hdr_times)), np.asarray(p.hdr_times, np.float64), 1)[0] / 11.0
                       for p in pp])
    R = regress(tr_pos, Tc_all)                                          # (B, ntr, D)
    okm = xp.asarray(tr_ok)[:, :, None]
    R = xp.where(okm, R, 0)
    X = xp.asarray(tr_x)
    G = xp.einsum("bnd,bne->bde", xp.conj(R), R)                         # (B, D, D)
    h = xp.einsum("bnd,bn->bd", xp.conj(R), X)                           # (B, D)
    lam = EQ_RIDGE * xp.real(xp.trace(G, axis1=1, axis2=2)) / D
    G = G + lam[:, None, None] * xp.eye(D, dtype=G.dtype)[None]
    if xp is np:                                                         # a small batched solve: one BLAS thread (core.blas)
        from ..blas import blas_threads
        with blas_threads(1):
            w = xp.linalg.solve(G, h[:, :, None])[:, :, 0]               # (B, D)
    else:
        w = xp.linalg.solve(G, h[:, :, None])[:, :, 0]
    res = xp.where(okm[:, :, 0], (R @ w[:, :, None])[:, :, 0] - X, 0)
    n_tr_b = xp.maximum(okm[:, :, 0].sum(axis=1), 1)
    snr_tr = 10 * xp.log10(1.0 / xp.maximum((xp.abs(res) ** 2).sum(axis=1) / n_tr_b, 1e-12))
    Rp = regress(pay_pos, Tc_all)                                        # (B, 8 S, D)
    okp = xp.repeat(xp.asarray(pay_ok), 8, axis=1)
    p_tr = (xp.abs(R[:, :, EQ_HALF]) ** 2).sum(axis=1) / n_tr_b
    p_pay = xp.where(okp, xp.abs(Rp[:, :, EQ_HALF]) ** 2, 0).sum(axis=1) / xp.maximum(okp.sum(axis=1), 1)
    ratio = to_host(p_pay / xp.maximum(p_tr, 1e-30))
    snr_h = to_host(snr_tr)
    chips = (Rp @ w[:, :, None])[:, :, 0].reshape(B, S, 8)
    Z = chips @ xp.conj(xp.asarray(C)).T                                 # (B, S, K)
    kk = xp.argmax(xp.abs(Z), axis=2)
    ph = xp.angle(xp.take_along_axis(Z, kk[:, :, None], axis=2)[:, :, 0]).astype(xp.float64)
    prev = xp.concatenate([xp.asarray(ref)[:, None], ph[:, :-1]], axis=1)
    odd = (xp.arange(S) % 2).astype(xp.float64)[None, :]
    dphi = ph - prev - np.pi * odd
    t = qam.dpsk_table("80211b_dqpsk")                                   # index = 2 d0 + d1
    q = xp.argmax(xp.cos(dphi[:, :, None] - xp.asarray(t)[None, None, :]), axis=2)
    d01 = xp.stack([q >> 1, q & 1], axis=2).astype(xp.uint8)             # (B, S, 2)
    rest = xp.asarray(lab)[kk]                                           # (B, S, m - 2)
    sbits = xp.concatenate([d01, rest], axis=2).reshape(B, S * m)
    full = xp.concatenate([xp.asarray(prefix), sbits], axis=1)
    dsc = _w.descramble_selfsync(full)[:, 7:]
    dsc_h = to_host(dsc)
    out = []
    for b in range(B):
        nb = 8 * n_oct[b]
        if n_oct[b] > 0 and nb <= dsc_h.shape[1]:
            out.append(CckPayload(np.asarray(dsc_h[b, :nb], dtype=np.uint8), float(ratio[b]), float(snr_h[b])))
        else:
            out.append(None)
    return out


__all__ = ["codebook", "header_decisions", "demod_ppdus", "CckPayload", "EQ_HALF", "BITS_PER_SYMBOL"]
