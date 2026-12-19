"""UAT 978 MHz: 36-bit ADS-B / uplink sync words (<= 2 errors), frame class.

Stage-3 demodulator of UAT: CPFSK discrimination at 1.041667 Mbit/s and the ADS-B and ground-uplink 36-bit sync
words (at most two bit errors) at every bit phase; the payload length gives the frame class. Sync-only: one sync is
a weak result, more are evidence without an integrity check (Reed-Solomon not decoded). Moved from
decode_waveforms.py (decode_uat).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import find_pattern, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, remove_dc, resample, slice_bits
from ...core.types import DemodResult
from ..base import Demodulator

WAVEFORM_ID = "uat_978"


UAT_RATE = 1041666.67
UAT_FS = 4 * UAT_RATE
UAT_SYNC_ADSB = 0xEACDDA4E2
UAT_SYNC_UPLINK = 0x153225B1D


def decode_uat(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, UAT_FS)
    yr = lowpass(yr, fsr, 1.1e6)
    segs = find_bursts(yr, fsr, 2e-6, 150e-6, gap_s=10e-6)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 0.8e6), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    sps_ = 4
    pats = {"ADS-B": int_to_bits(UAT_SYNC_ADSB, 36), "uplink": int_to_bits(UAT_SYNC_UPLINK, 36)}
    hits, lengths = {}, []
    for a, b in segs[:400]:
        fseg = remove_dc(f[a:b])
        d.n_tried += 1
        found = []
        for ph in range(sps_):
            bits = slice_bits(fseg, sps_, ph, 0, (b - a) // sps_)
            for kind, pat in pats.items():
                for pos in find_pattern(bits, pat, 2):
                    found.append((pos * sps_ + ph, kind, len(bits) - pos - 36))
        found.sort()
        last = -10 ** 9
        for samp, kind, rest in found:
            if samp - last < 200 * sps_:
                continue
            last = samp
            hits[kind] = hits.get(kind, 0) + 1
            lengths.append(rest)
    n = sum(hits.values())
    d.n_ok = n
    d.fields.update({"bursts": len(segs), "syncs": hits, "payload_bits_p50": (int(np.median(lengths)) if lengths else None)})
    if n >= 1:
        d.ok = True
        d.weak = n < 2
        cls = ""
        if lengths:
            m = int(np.median(lengths))
            cls = " (short ADS-B)" if 200 <= m <= 300 else (" (long ADS-B)" if 340 <= m <= 450 else (" (uplink)" if m > 4000 else ""))
        d.evidence = f"UAT sync x{n} (" + ", ".join(f"{k} x{v}" for k, v in hits.items()) + ")" + cls
    d.seconds = time.time() - t0
    return d


class Uat978(Demodulator):
    """UAT ADS-B and ground uplink frames at 978 MHz."""

    waveform_id = WAVEFORM_ID
    name = "UAT 978 MHz"
    bandwidth_hz = 1.3e6
    oversample = 2.0
    centre_rule = "fixed:978e6"
    min_snr_db = 6.0
    integrity = "none yet: 36-bit sync words with <= 2 errors (Reed-Solomon not decoded)"
    open_fields = ("carrier_offset_hz", "bursts", "syncs", "payload_bits_p50")
    encryption = "none: UAT ADS-B and FIS-B are broadcast in the clear (payload not decoded yet)"
    sources = ("RTCA DO-282B",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_uat(iq, fs)


DEMODULATOR = Uat978()
