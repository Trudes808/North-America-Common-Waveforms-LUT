"""DECT: S-field sync (RFP / PP), A-field R-CRC -> header / RFPI.

Stage-3 demodulator of DECT (6.0) bursts: GFSK discrimination at 1.152 Mbit/s, the fixed-part and portable-part
S-field syncs at every bit phase and polarity, and the A-field checked by its 16-bit R-CRC; identity (TA = 3) headers
give the RFPI. Moved from decode_waveforms.py (decode_dect).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int, find_pattern, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, remove_dc, resample, slice_bits
from ...core.fec.crc import crc_msb
from ...core.types import DemodResult
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "dect"


DECT_FS = 4.608e6                  # 4 samples per bit at 1.152 Mbps
DECT_SYNC_RFP = 0xAAAAE98A
DECT_SYNC_PP = 0x55551675
DECT_RCRC_GEN = 0x0589             # x^16 + x^10 + x^8 + x^7 + x^3 + 1
DECT_P32_BITS = 420                # S 32 + A 64 + B 320 + X 4


def dect_rcrc(bits48: np.ndarray) -> int:
    return crc_msb(bits48, DECT_RCRC_GEN, 16, 0, 0) ^ 0x0001


def decode_dect(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, DECT_FS)
    yr = lowpass(yr, fsr, 1.3e6)
    segs = find_bursts(yr, fsr, 2e-6, 150e-6, gap_s=5e-6)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 0.9e6), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    sps_ = 4
    pats = {"RFP": int_to_bits(DECT_SYNC_RFP, 32), "PP": int_to_bits(DECT_SYNC_PP, 32)}
    kinds, rfpis, tas, n_sync = {}, {}, {}, 0
    n_ok = 0
    for a, b in segs[:400]:
        fseg = remove_dc(f[a:b])
        done = []                                   # sample positions of decoded packets (one per 420 bits)
        for ph in range(sps_):
            bits = slice_bits(fseg, sps_, ph, 0, (b - a) // sps_)
            for inv in (False, True):
                bb = 1 - bits if inv else bits
                for kind, pat in pats.items():
                    for p in find_pattern(bb, pat, 1):
                        samp = p * sps_ + ph
                        if p + 32 + 64 > len(bb) or any(abs(samp - q) < 400 * sps_ for q in done):
                            continue
                        n_sync += 1
                        a48 = bb[p + 32: p + 80]
                        crc_rx = bits_to_int(bb[p + 80: p + 96])
                        if dect_rcrc(a48) == crc_rx:
                            n_ok += 1
                            done.append(samp)
                            kinds[kind] = kinds.get(kind, 0) + 1
                            ta = bits_to_int(a48[:3])
                            tas[ta] = tas.get(ta, 0) + 1
                            if ta == 3:
                                rfpi = bits_to_int(a48[8:48])
                                rfpis[f"{rfpi:010X}"] = rfpis.get(f"{rfpi:010X}", 0) + 1
        d.n_tried += 1
    d.n_ok = n_ok
    d.fields.update({"bursts": len(segs), "syncs": n_sync, "kinds": kinds, "ta": {str(k): v for k, v in tas.items()}, "rfpi": list(rfpis)[:4]})
    if n_ok >= 1:
        d.ok = True
        d.evidence = f"DECT {n_ok} A-fields pass the R-CRC (" + ", ".join(f"{k} x{v}" for k, v in kinds.items()) + ")" + (f", RFPI {list(rfpis)[0]}" if rfpis else "")
        d.variant = ""
    d.integrity_bits = integrity_bits(16 * n_ok, d.n_tried)            # R-CRC per A-field
    d.seconds = time.time() - t0
    return d


class Dect(Demodulator):
    """DECT 6.0 bursts on the five US carriers."""

    waveform_id = WAVEFORM_ID
    name = "DECT 6.0"
    bandwidth_hz = 1.728e6
    oversample = 2.0
    centre_rule = "set:1921.536e6,1923.264e6,1924.992e6,1926.72e6,1928.448e6:0.9e6"
    min_snr_db = 6.0
    integrity = "A-field R-CRC (16 bits) after an RFP / PP S-field sync"
    open_fields = ("carrier_offset_hz", "bursts", "syncs", "kinds", "ta", "rfpi")
    encryption = "not read yet (DSC / CCM ciphering of the B-field is not examined)"
    sources = ("ETSI EN 300 175-2", "ETSI EN 300 175-3")

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_dect(iq, fs)


DEMODULATOR = Dect()
