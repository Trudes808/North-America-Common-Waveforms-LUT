"""Mode S / ADS-B 1090ES: preamble, 112/56-bit PPM, CRC-24 (DF17/18 parity, DF11 all-call).

Stage-3 demodulator of the 1090 MHz Mode S replies: the four-pulse preamble is found on |y|^2 at 8 MSps, the PPM chips
are sliced, DF17/18 extended squitters must pass the 24-bit parity (single-bit correction allowed, dump1090 style)
and DF11 all-call replies the parity with an II/SI code. Moved from decode_waveforms.py (decode_adsb).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int
from ...core.dsp.basic import lowpass, resample
from ...core.fec.crc import poly_remainder
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "mode_s_adsb_1090"


MODES_GEN = 0x1FFF409          # x^24 + ... (24-bit CRC generator with the leading 1)
MODES_CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"


def modes_remainder(bits) -> int:
    return poly_remainder(bits, MODES_GEN, 24)


def _modes_syndromes(n_bits: int) -> dict:
    out = {}
    for i in range(n_bits):
        e = np.zeros(n_bits, dtype=np.uint8)
        e[i] = 1
        out[modes_remainder(e)] = i
    return out


MODES_SYND_112 = _modes_syndromes(112)


def _modes_decode_callsign(me: np.ndarray) -> str:
    s = "".join(MODES_CHARSET[bits_to_int(me[8 + 6 * i: 14 + 6 * i])] for i in range(8))
    return s.replace("#", "").strip()


def decode_adsb(y: np.ndarray, fs: float, max_msgs: int = 400) -> DemodResult:
    """Mode S preamble + PPM decoder on |y|^2 at 8 MSps (4 samples per half chip)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    y8, fs8 = resample(y, fs, 8e6)
    y8 = lowpass(y8, fs8, 2.6e6, 65)
    m = (np.abs(y8) ** 2).astype(np.float32)
    n = len(m)
    if n < 2000:
        return d
    # half-chip energies on a 4-sample grid for every offset: e[i] = sum m[i:i+4]
    e = np.convolve(m, np.ones(4, dtype=np.float32), mode="full")[3:]        # e[i] = m[i-3..i] -> shift
    e = np.concatenate([e[3:], np.zeros(3, dtype=np.float32)])                # e[i] = sum m[i:i+4]
    floor = float(np.percentile(m, 50)) * 4
    pre = e[0: n - 40] + e[8: n - 32] + e[28: n - 12] + e[36: n - 4]          # the four preamble pulses
    quiet = e[4: n - 36] + e[12: n - 28] + e[20: n - 20] + e[24: n - 16]      # between them
    score = pre - quiet
    thr = max(8.0 * floor, 0.25 * float(np.percentile(pre, 99.9)))
    cand = np.flatnonzero((pre > 4 * quiet + 4 * floor) & (pre > thr))
    if len(cand) == 0:
        d.seconds = time.time() - t0
        return d
    # local maxima of the preamble score among candidates
    keep = []
    for i in cand:
        lo, hi = max(0, i - 6), min(len(score), i + 7)
        if score[i] >= score[lo:hi].max():
            keep.append(int(i))
    icaos, dfs, calls = {}, {}, set()
    n_ok = 0
    n_corr = 0
    last = -1000
    for i in keep[:20000]:
        if i - last < 60:          # one message per preamble
            continue
        start = i + 64              # data begins 8 us after the preamble
        if start + 112 * 8 > n:
            break
        d.n_tried += 1
        first = e[start: start + 112 * 8: 8]
        second = e[start + 4: start + 112 * 8: 8]
        bits = (first > second).astype(np.uint8)
        df = bits_to_int(bits[:5])
        ok = False
        if df in (17, 18):
            rem = modes_remainder(bits[:112])
            if rem != 0 and rem in MODES_SYND_112:           # single-bit correction (dump1090 style)
                bits = bits.copy()
                bits[MODES_SYND_112[rem]] ^= 1
                df = bits_to_int(bits[:5])
                rem = modes_remainder(bits[:112]) if df in (17, 18) else 1
                n_corr += 1 if rem == 0 else 0
        else:
            rem = 1
        if df in (17, 18) and rem == 0:
            ok = True
            icao = bits_to_int(bits[8:32])
            icaos[icao] = icaos.get(icao, 0) + 1
            tc = bits_to_int(bits[32:37])
            if 1 <= tc <= 4:
                calls.add(_modes_decode_callsign(bits[32:88]))
            dfs[df] = dfs.get(df, 0) + 1
            n_ok += 1
        elif df == 11 and modes_remainder(bits[:56]) < 128:
            ok = True
            icao = bits_to_int(bits[8:32])
            icaos[icao] = icaos.get(icao, 0) + 1
            dfs[11] = dfs.get(11, 0) + 1
            n_ok += 1
        if ok:
            last = i
        if n_ok >= max_msgs:
            break
    d.n_ok = n_ok
    d.ok = any(k in (17, 18) for k in dfs) or dfs.get(11, 0) >= 2
    d.fields = {"icao": [f"{k:06X}" for k, _ in sorted(icaos.items(), key=lambda kv: -kv[1])[:12]], "df_counts": dfs, "callsigns": sorted(calls)[:12],
                "n_preambles": len(keep), "corrected": n_corr}
    if d.ok:
        d.evidence = f"{n_ok} Mode S frames with valid parity (" + ", ".join(f"DF{k} x{v}" for k, v in sorted(dfs.items())) + \
            f"), {len(icaos)} aircraft" + (f" incl. {', '.join(sorted(calls)[:3])}" if calls else "")
        d.variant = "ModeS"
    # check bits of the passed frames: CRC-24 for a clean DF17/18; 17 for a frame accepted after the 1-bit
    # correction (one of 112 syndromes) and for DF11 (any of 128 II/SI remainders)
    n11 = dfs.get(11, 0)
    d.integrity_bits = integrity_bits(24 * (n_ok - n11 - n_corr) + 17 * (n_corr + n11), d.n_tried)
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class ModeSAdsb1090(Demodulator):
    """Mode S replies and ADS-B 1090ES squitters at 1090 MHz."""

    waveform_id = WAVEFORM_ID
    name = "Mode S / ADS-B 1090ES"
    bandwidth_hz = 4e6
    oversample = 2.0
    centre_rule = "fixed:1090e6"
    min_snr_db = 6.0
    integrity = "CRC-24 parity: DF17/18 (single-bit correction allowed), DF11 all-call with an II/SI code (two needed)"
    open_fields = ("icao", "df_counts", "callsigns", "n_preambles", "corrected")
    encryption = "none: Mode S and 1090ES carry no encryption"
    sources = ("ICAO Annex 10 Vol IV", "RTCA DO-260B")

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_adsb(iq, fs)


DEMODULATOR = ModeSAdsb1090()
