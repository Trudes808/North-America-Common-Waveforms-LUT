"""LTE downlink: PSS (Zadoff-Chu) + SSS (m-sequences) -> physical cell identity, FDD/TDD, 5 ms repetition.

Stage-3 demodulator of an LTE carrier's synchronisation signals: the three PSS roots correlated at 1.92 MSps, the
5 ms repetition checked, the SSS decoded coherently against the PSS channel estimate under both duplex hypotheses,
votes over the half-frames. There is no CRC: the identity is consistent, not proven. lte_candidates() finds the
carriers inside a merged or cut box from its PSD. Moved from decode_waveforms.py (decode_lte, lte_candidates).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import signal as sps

from ...core.channels import centres_for
from ...core.dsp.basic import resample
from ...core.types import DemodResult
from ..base import Demodulator

WAVEFORM_ID = "lte_downlink"


LTE_FS = 1.92e6
LTE_N = 128
LTE_CP = 9                     # normal CP at 1.92 MSps (symbols 1-6 of a slot); symbol 0 has 10
LTE_SYM = LTE_N + LTE_CP
LTE_HALF_FRAME = 9600          # 5 ms


def lte_pss_freq(nid2: int) -> np.ndarray:
    u = (25, 29, 34)[nid2]
    n = np.arange(62)
    d = np.where(n <= 30, np.exp(-1j * np.pi * u * n * (n + 1) / 63), np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63))
    return d.astype(np.complex128)


def lte_place_center(seq62: np.ndarray, N: int) -> np.ndarray:
    """Place 62 values on subcarriers -31..-1, 1..31 of an N-point grid (bin 0 = DC)."""
    X = np.zeros(N, dtype=np.complex128)
    k = np.concatenate([np.arange(-31, 0), np.arange(1, 32)])
    X[k % N] = seq62
    return X


def lte_pss_time(nid2: int) -> np.ndarray:
    return np.fft.ifft(lte_place_center(lte_pss_freq(nid2), LTE_N)) * math.sqrt(LTE_N)


def _mseq(taps_fn) -> np.ndarray:
    x = [0, 0, 0, 0, 1]
    for i in range(26):
        x.append(taps_fn(x, i))
    return 1 - 2 * np.array(x, dtype=np.float64)


_S = _mseq(lambda x, i: (x[i + 2] + x[i]) % 2)
_C = _mseq(lambda x, i: (x[i + 3] + x[i]) % 2)
_Z = _mseq(lambda x, i: (x[i + 4] + x[i + 2] + x[i + 1] + x[i]) % 2)


def lte_sss_m0m1(nid1: int) -> tuple[int, int]:
    qp = nid1 // 30
    q = (nid1 + qp * (qp + 1) // 2) // 30
    mp = nid1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    return m0, m1


LTE_M_TO_NID1 = {lte_sss_m0m1(n): n for n in range(168)}


def lte_sss_freq(nid1: int, nid2: int, subframe: int) -> np.ndarray:
    m0, m1 = lte_sss_m0m1(nid1)
    n = np.arange(31)
    s0 = _S[(n + m0) % 31]
    s1 = _S[(n + m1) % 31]
    c0 = _C[(n + nid2) % 31]
    c1 = _C[(n + nid2 + 3) % 31]
    z0 = _Z[(n + (m0 % 8)) % 31]
    z1 = _Z[(n + (m1 % 8)) % 31]
    d = np.zeros(62, dtype=np.complex128)
    if subframe == 0:
        d[0::2] = s0 * c0
        d[1::2] = s1 * c1 * z0
    else:
        d[0::2] = s1 * c0
        d[1::2] = s0 * c1 * z1
    return d


def decode_lte(y: np.ndarray, fs: float, min_peaks: int = 2) -> DemodResult:
    """PSS correlation at 1.92 MSps (3 roots), 5 ms repetition check, SSS decode (FDD: symbol before PSS; TDD: three
    symbols before) with the PSS channel estimate -> NID1 / NID2 / PCI."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    x, fsl = resample(y, fs, LTE_FS)
    n = len(x)
    if n < 3 * LTE_HALF_FRAME:
        d.seconds = time.time() - t0
        return d
    x = x / (np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-12)
    pss_t = [lte_pss_time(k) for k in range(3)]
    # normalised correlation via FFT
    nfft = 1 << int(math.ceil(math.log2(n + LTE_N)))
    X = np.fft.fft(x, nfft)
    pw = np.convolve(np.abs(x) ** 2, np.ones(LTE_N), mode="full")[LTE_N - 1: LTE_N - 1 + n - LTE_N + 1]
    best = None
    corr = []
    for k in range(3):
        P = np.fft.fft(np.conj(pss_t[k][::-1]), nfft)
        c = np.fft.ifft(X * P)[LTE_N - 1: n]                   # c[i] = sum_j x[i+j] conj(p[j])
        c = np.abs(c[: len(pw)]) ** 2 / (pw * LTE_N + 1e-12)   # 1 for a perfect match
        corr.append(c)
        i = int(np.argmax(c))
        if best is None or c[i] > best[0]:
            best = (float(c[i]), k, i)
    peak, nid2, i0 = best
    d.fields = {"pss_peak": round(peak, 3), "nid2": nid2}
    if peak < 0.08:
        d.seconds = time.time() - t0
        return d
    c = corr[nid2]
    # all occurrences of this PSS: local maxima above half the best peak
    cand = np.flatnonzero(c > 0.5 * peak)
    peaks = []
    for i in cand:
        lo, hi = max(0, i - 20), min(len(c), i + 21)
        if c[i] >= c[lo:hi].max():
            peaks.append(int(i))
    # 5 ms repetition: positions congruent to i0 modulo the half-frame. The period is measured from the peak spacings
    # (a sample-rate error of 0.5 % moves it by 48 samples) and must lie within 1 % of 9600 samples.
    period = float(LTE_HALF_FRAME)
    if len(peaks) >= 3:
        dd = np.diff(np.sort(peaks)).astype(float)
        near = dd[(dd > 0.99 * LTE_HALF_FRAME) & (dd < 1.01 * LTE_HALF_FRAME)]
        if len(near) >= 2:
            period = float(np.median(near))
    rep = [p for p in peaks if abs(((p - i0 + period / 2) % period) - period / 2) <= 6]
    d.fields["half_frame_samples"] = round(period, 1)
    d.n_tried = len(peaks)
    d.fields["pss_repeats"] = len(rep)
    if len(rep) < min_peaks:
        d.seconds = time.time() - t0
        return d
    # SSS: coherent with the PSS channel estimate, two duplex hypotheses
    kbins = np.concatenate([np.arange(-31, 0), np.arange(1, 32)]) % LTE_N
    pss_f = lte_pss_freq(nid2)
    votes = {}
    for p in rep[:12]:
        if p < 3 * LTE_SYM + 2 or p + LTE_N > n:
            continue
        H = np.fft.fft(x[p: p + LTE_N])[kbins] / pss_f
        for duplex, off in (("FDD", LTE_SYM), ("TDD", 3 * LTE_SYM + 1)):
            q = p - off
            if q < 0:
                continue
            S = np.fft.fft(x[q: q + LTE_N])[kbins] / (H + 1e-9)
            even, odd = S[0::2], S[1::2]
            nn = np.arange(31)
            c0 = _C[(nn + nid2) % 31]
            c1 = _C[(nn + nid2 + 3) % 31]
            # a residual carrier offset rotates the whole SSS symbol against the PSS channel estimate by one common
            # phase: correlate the even half complex, take its phase as the reference for the odd half
            sc = np.array([np.sum(even * c0 * _S[(nn + m) % 31]) for m in range(31)])
            m_e = int(np.argmax(np.abs(sc)))
            ref = np.exp(-1j * np.angle(sc[m_e]))
            o = np.real(odd * c1 * _Z[(nn + (m_e % 8)) % 31] * ref)
            so = np.array([np.sum(o * _S[(nn + m) % 31]) for m in range(31)])
            m_o = int(np.argmax(so))
            sca = np.abs(sc)
            margin = min(sca[m_e] / (np.sort(sca)[-2] + 1e-9), so[m_o] / (max(np.sort(so)[-2], 1e-9)))
            for sf, (m0, m1) in ((0, (m_e, m_o)), (5, (m_o, m_e))):
                nid1 = LTE_M_TO_NID1.get((m0, m1))
                if nid1 is None:
                    continue
                key = (nid1, duplex)
                votes.setdefault(key, []).append(float(margin))
    if not votes:
        d.seconds = time.time() - t0
        return d
    (nid1, duplex), margins = max(votes.items(), key=lambda kv: (len(kv[1]), np.mean(kv[1])))
    n_votes = len(margins)
    pci = 3 * nid1 + nid2
    d.n_ok = n_votes
    d.fields.update({"nid1": nid1, "pci": pci, "duplex": duplex, "sss_margin": round(float(np.median(margins)), 2),
                     "votes": {f"{k[0]}/{k[1]}": len(v) for k, v in votes.items()}})
    total = sum(len(v) for v in votes.values())
    d.ok = n_votes >= 2 and n_votes >= 0.6 * total and float(np.median(margins)) >= 1.6
    if d.ok:
        d.evidence = f"LTE PCI {pci} (NID1 {nid1}, NID2 {nid2}, {duplex}), PSS peak {peak:.2f} repeating every 5 ms x{len(rep)}, SSS agreed {n_votes}/{total}"
        d.variant = "LTE"
    d.seconds = time.time() - t0
    return d


CENTRE_RULE = "grid:100e3"         # the 100 kHz raster around the box centre, widened by the detector resolution (the old "lte" rule)


def lte_candidates(cap, fc_box: float, bw_box: float, max_cands: int = 15) -> list[float]:
    """Carrier centres inside a (possibly merged or cut) box: occupied blocks >= 1 MHz in the box's PSD, each
    snapped to the 100 kHz raster with its neighbours; falls back to the raster around the box centre."""
    bw = max(bw_box, 1.4e6)
    y, fs, _ = cap.extract(fc_box, bw, oversample=1.3)
    if len(y) < 4096:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    nseg = 1 << int(round(math.log2(max(fs / 15e3, 64))))
    f, P = sps.welch(y[: min(len(y), 1 << 21)], fs=fs, nperseg=nseg, return_onesided=False)
    f, P = np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(P) + 1e-30)
    keep = np.abs(f) <= 0.5 * bw * 1.1
    f, P = f[keep], P[keep]
    floor = float(np.percentile(P, 10))
    occ = P > floor + 6.0
    bin_hz = fs / nseg
    cands: list[float] = []
    i, n = 0, len(occ)
    while i < n:
        if occ[i]:
            j = i
            gap = 0
            while j < n and (occ[j] or gap < 10):
                gap = 0 if occ[j] else gap + 1
                j += 1
            j -= gap
            width = (j - i) * bin_hz
            if width >= 1.0e6:
                lo_edge, hi_edge = fc_box + f[i], fc_box + f[j - 1]
                centres = [0.5 * (lo_edge + hi_edge)]
                # a block wider than one carrier may be several merged carriers: standard widths from either edge
                for occ_w in (4.5e6, 9.0e6, 13.5e6, 18.0e6):
                    if width >= occ_w + 2.0e6:
                        centres += [lo_edge + occ_w / 2, hi_edge - occ_w / 2]
                for centre in centres:
                    base = round(centre / 100e3) * 100e3
                    cands += [base - 100e3, base, base + 100e3]
            i = j
        else:
            i += 1
    if not cands:
        return centres_for(CENTRE_RULE, fc_box, bw_box, cap.rate)
    out = []
    for c in cands:
        if all(abs(c - o) > 1.0 for o in out):
            out.append(c)
    return out[:max(max_cands, 30)]


class LteDownlink(Demodulator):
    """PSS / SSS cell identity of an LTE downlink carrier."""

    waveform_id = WAVEFORM_ID
    name = "LTE downlink (PSS / SSS cell identity)"
    bandwidth_hz = 1.08e6
    oversample = 1.8
    centre_rule = CENTRE_RULE
    min_snr_db = 0.0
    integrity = "none: a PSS/SSS identity repeated every 5 ms with agreeing SSS votes (no CRC until the MIB is decoded)"
    open_fields = ("pss_peak", "nid2", "half_frame_samples", "pss_repeats", "nid1", "pci", "duplex", "sss_margin", "votes")
    encryption = "not read yet (PSS/SSS carry no payload)"
    sources = ("3GPP TS 36.211 sections 6.11.1-6.11.2",)

    def centres(self, em, ver=None):
        """Carrier centres from the box's PSD (merged or cut boxes hold several carriers), not the box centre."""
        if ver is not None and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return lte_candidates(em.source, em.fc, em.bw)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_lte(iq, fs)


DEMODULATOR = LteDownlink()
