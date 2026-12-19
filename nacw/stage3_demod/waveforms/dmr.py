"""ETSI DMR 4FSK: 48-bit sync patterns (BS / MS / direct mode), burst spacing.

Stage-3 demodulator of DMR bursts: 4-level discrimination at 4800 sym/s and the nine sync patterns correlated at
every symbol phase, one sync per 27.5 ms burst; two or more syncs (three, or a 30 / 60 ms spacing, for a strong
result) are evidence but no integrity check: the result is weak (sync-only). Moved from decode_waveforms.py
(decode_dmr).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, resample
from ...core.dsp.fsk4 import LMR_FS, _lmr_symbols_all_phases, _sync_corr, dibits_to_symbols
from ...core.types import DemodResult
from ..base import Demodulator

WAVEFORM_ID = "dmr"


DMR_SYNCS = {"BS_voice": 0x755FD7DF75F7, "BS_data": 0xDFF57D75DF5D, "MS_voice": 0x7F7D5DD57DFD, "MS_data": 0xD5D7F77FD757, "MS_RC": 0x77D55F7DFD77,
             "DM_TS1_voice": 0x5D577F7757FF, "DM_TS1_data": 0xF7FDD5DDFD55, "DM_TS2_voice": 0x7DFFD5F55D5F, "DM_TS2_data": 0xD7557F5FF7F5}


def decode_dmr(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, LMR_FS)
    yr = lowpass(yr, fsr, 20e3)
    segs = find_bursts(yr, fsr, 0.5e-3, 0.02, gap_s=1e-3)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 7.5e3), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    sps_ = 10
    pats = {k: dibits_to_symbols(int_to_bits(v, 48)) for k, v in DMR_SYNCS.items()}
    hits, times = {}, []
    for a, b in segs[:200]:
        fseg = f[a:b] - float(np.mean(f[a:b]))
        d.n_tried += 1
        found = []                                  # (time, score, name) over all phases and patterns
        for ph, s in _lmr_symbols_all_phases(fseg, sps_):
            for name, pat in pats.items():
                c = _sync_corr(s, pat)
                if len(c) == 0:
                    continue
                for i in np.flatnonzero(c >= 0.9):
                    if c[i] >= c[max(0, i - 3): i + 4].max():
                        found.append(((a + i * sps_ + ph) / fsr, float(c[i]), name))
        found.sort()
        merged = []                                 # one sync per burst (27.5 ms): the strongest candidate wins
        for tt, sc, name in found:
            if merged and tt - merged[-1][0] < 0.020:
                if sc > merged[-1][1]:
                    merged[-1] = (tt, sc, name)
                continue
            merged.append((tt, sc, name))
        for tt, sc, name in merged:
            hits[name] = hits.get(name, 0) + 1
            times.append(tt)
    n = sum(hits.values())
    d.n_ok = n
    spacing = ""
    if len(times) >= 3:
        dt = np.diff(sorted(times))
        med = float(np.median(dt))
        if abs(med - 0.030) < 0.002 or abs(med - 0.060) < 0.003:
            spacing = f", bursts every {med * 1e3:.1f} ms"
    d.fields.update({"syncs": hits, "burst_spacing_s": (round(float(np.median(np.diff(sorted(times)))), 4) if len(times) >= 3 else None)})
    if n >= 2:                                      # one 48-bit sync alone is never enough
        d.ok = True
        d.weak = n < 3 and not spacing
        d.evidence = f"DMR sync x{n} (" + ", ".join(f"{k} x{v}" for k, v in hits.items()) + ")" + spacing
        d.variant = "DMR"
    d.seconds = time.time() - t0
    return d


class Dmr(Demodulator):
    """ETSI DMR (tier II/III) burst syncs."""

    waveform_id = WAVEFORM_ID
    name = "ETSI DMR"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 6.0
    integrity = "none yet: 48-bit sync patterns only (slot type Golay / CACH not decoded)"
    open_fields = ("carrier_offset_hz", "syncs", "burst_spacing_s")
    encryption = "not read yet (privacy indicators of the PI header / voice LC are not decoded)"
    sources = ("ETSI TS 102 361-1",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_dmr(iq, fs)


DEMODULATOR = Dmr()
