"""FM broadcast RDS: 57 kHz BPSK 1187.5 bps, biphase, block syndromes (offset words), PI / PTY / PS.

Stage-3 demodulator of an FM broadcast station: FM demodulation, the RDS subcarrier recovered against the 19 kHz
pilot, biphase + differential decoding and block synchronisation by the 10-bit syndromes of the offset words; a
group (four blocks in sequence) is the integrity unit. Moved from decode_waveforms.py (decode_rds).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import signal as sps

from ...core.bits import bits_to_int
from ...core.dsp.basic import inst_freq, lowpass, resample
from ...core.fec.crc import poly_remainder
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "fm_broadcast"


RDS_GEN = 0x5B9                                                 # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
RDS_OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
RDS_SEQ = {"A": ("B",), "B": ("C", "C'"), "C": ("D",), "C'": ("D",), "D": ("A",)}
RDS_BIT_RATE = 1187.5


def _lowpass_complex(x: np.ndarray, fs: float, f_shift: float, bw: float, decim: int) -> np.ndarray:
    t = np.arange(len(x)) / fs
    z = x * np.exp(-2j * np.pi * f_shift * t)
    h = sps.firwin(int(4 * fs / bw) | 1, bw, fs=fs)
    z = sps.lfilter(h, 1.0, z)
    return z[::decim]


def rds_pi_to_callsign(pi: int) -> str:
    """US RBDS PI code -> 4-letter call sign (K... 0x1000-0x54A7, W... 0x54A8-0x994F); '' otherwise."""
    if 0x1000 <= pi <= 0x54A7:
        n, first = pi - 0x1000, "K"
    elif 0x54A8 <= pi <= 0x994F:
        n, first = pi - 0x54A8, "W"
    else:
        return ""
    return first + chr(65 + n // 676) + chr(65 + (n // 26) % 26) + chr(65 + n % 26)


def decode_rds(y: np.ndarray, fs: float) -> DemodResult:
    """FM demodulate the station, recover the 57 kHz BPSK stream, biphase + differential decode, block sync by
    syndromes. Returns PI, PTY, group types and the PS name when all four segments were received."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if fs < 300e3 or len(y) < int(0.2 * fs):
        return d
    mpx = inst_freq(lowpass(y, fs, 110e3), fs)
    mpx -= float(np.mean(mpx))
    m228, fsr = resample(mpx, fs, 228e3)
    fsr = 228e3
    t = np.arange(len(m228)) / fsr
    # RDS subcarrier to baseband (complex), 4.8 kHz wide
    r = m228 * np.exp(-2j * np.pi * 57e3 * t)
    h = sps.firwin(301, 3.0e3, fs=fsr)
    r = sps.lfilter(h, 1.0, r)[150:]
    # pilot-locked carrier: the 57 kHz subcarrier is the third harmonic of the 19 kHz pilot
    p = m228 * np.exp(-2j * np.pi * 19e3 * t)
    hp = sps.firwin(801, 400.0, fs=fsr)
    p = sps.lfilter(hp, 1.0, p)[150:]
    n = min(len(r), len(p))
    r, p = r[:n], p[:n]
    pilot_db = 10 * np.log10(np.mean(np.abs(p) ** 2) / max(np.mean(np.abs(m228) ** 2), 1e-12) + 1e-12)
    if np.mean(np.abs(p) ** 2) > 1e-6 * np.mean(np.abs(m228) ** 2):
        ph = np.angle(p)
        z = r * np.exp(-3j * ph)
    else:
        z = r
    # residual constant frequency / phase: squaring estimate
    z2 = z * z
    nfft = 1 << int(math.ceil(math.log2(len(z2))))
    Z = np.abs(np.fft.fft(z2, nfft))
    k = int(np.argmax(Z))
    f2 = k / nfft * fsr
    if f2 > fsr / 2:
        f2 -= fsr
    if abs(f2) > 50.0:                    # pilot lock failed: correct the residual frequency
        z = z * np.exp(-1j * np.pi * f2 * np.arange(len(z)) / fsr)
    theta = 0.5 * np.angle(np.mean(z * z))
    b = np.real(z * np.exp(-1j * theta)).astype(np.float32)
    # biphase: bit k = sign(sum first half - sum second half) at the best clock phase
    L = 192
    nb = (len(b) - L) // L
    best = None
    for off in range(0, L, 6):
        seg = b[off: off + nb * L].reshape(nb, L)
        v = seg[:, :96].sum(axis=1) - seg[:, 96:].sum(axis=1)
        q = float(np.mean(np.abs(v))) / (float(np.std(v)) + 1e-9)
        eye = float(np.percentile(np.abs(v), 20)) / (float(np.percentile(np.abs(v), 80)) + 1e-9)
        score = eye
        if best is None or score > best[0]:
            best = (score, off, v)
    _, off, v = best
    raw = (v > 0).astype(np.uint8)
    bits = raw[1:] ^ raw[:-1]
    # block sync: syndrome of every 26-bit window equals the offset word of a valid block
    offs_by_val = {v_: k_ for k_, v_ in RDS_OFFSETS.items()}
    synd = np.full(len(bits), -1, dtype=np.int32)
    for i in range(0, len(bits) - 26):
        synd[i] = poly_remainder(bits[i: i + 26], RDS_GEN, 10)
    names = [offs_by_val.get(int(s), "") for s in synd]
    groups, pi_votes, ptys, gtypes, ps_segs = 0, {}, {}, {}, {}
    i = 0
    n_blocks_ok = 0
    while i < len(bits) - 26 * 4:
        if names[i] == "A" and names[i + 26] == "B" and names[i + 52] in ("C", "C'") and names[i + 78] == "D":
            A = bits_to_int(bits[i: i + 16])
            B = bits_to_int(bits[i + 26: i + 42])
            C = bits_to_int(bits[i + 52: i + 68])
            D = bits_to_int(bits[i + 78: i + 94])
            groups += 1
            n_blocks_ok += 4
            pi_votes[A] = pi_votes.get(A, 0) + 1
            gt = f"{B >> 12}{'B' if (B >> 11) & 1 else 'A'}"
            gtypes[gt] = gtypes.get(gt, 0) + 1
            pty = (B >> 5) & 0x1F
            ptys[pty] = ptys.get(pty, 0) + 1
            if (B >> 12) == 0:
                seg = B & 0x3
                ps_segs[seg] = chr((D >> 8) & 0x7F) + chr(D & 0x7F)
            i += 104
        else:
            if names[i] in RDS_OFFSETS:
                n_blocks_ok += 1
            i += 1
    d.n_tried = max(nb // 104, 1)
    d.n_ok = groups
    d.fields = {"pilot_db": round(float(pilot_db), 1), "groups": groups, "blocks_ok": n_blocks_ok}
    if groups >= 2:
        pi = max(pi_votes.items(), key=lambda kv: kv[1])[0]
        pty = max(ptys.items(), key=lambda kv: kv[1])[0]
        d.ok = True
        call = rds_pi_to_callsign(pi)
        d.fields.update({"pi": f"{pi:04X}", "callsign": call, "pty": pty, "group_types": gtypes})
        ps = "".join(ps_segs.get(s, "??") for s in range(4)) if len(ps_segs) >= 2 else ""
        if ps:
            d.fields["ps"] = ps
        d.evidence = f"RDS PI {pi:04X}" + (f" ({call})" if call else "") + f", {groups} groups ({', '.join(f'{k} x{v}' for k, v in sorted(gtypes.items()))})" + (f", PS '{ps.strip()}'" if ps else "")
        d.variant = ""
    d.integrity_bits = integrity_bits(4 * 10 * groups, d.n_tried)      # 10-bit block syndrome x 4 blocks per group
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class FmBroadcast(Demodulator):
    """RDS / RBDS on an FM broadcast station (200 kHz raster from 87.9 MHz)."""

    waveform_id = WAVEFORM_ID
    name = "FM broadcast (RDS / RBDS)"
    bandwidth_hz = 240e3
    oversample = 1.6
    centre_rule = "raster:200e3:87.9e6"
    min_snr_db = 8.0
    integrity = "RDS block syndromes: four 26-bit blocks in A-B-C/C'-D order, each with its offset word; two groups needed"
    open_fields = ("pilot_db", "groups", "blocks_ok", "pi", "callsign", "pty", "group_types", "ps")
    encryption = "none: RDS is broadcast in the clear"
    sources = ("NRSC-4-B (RBDS)", "IEC 62106 (RDS)", "47 CFR 73.310 / 73.322")

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_rds(iq, fs)


DEMODULATOR = FmBroadcast()
