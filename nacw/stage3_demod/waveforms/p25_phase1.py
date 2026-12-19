"""APCO P25 C4FM: 48-bit frame sync, NID BCH(63,16) -> NAC / DUID (status symbols skipped).

Stage-3 demodulator of P25 phase 1 voice / data channels: 4-level discrimination at 4800 sym/s, the frame sync found
by scale-invariant correlation at every symbol phase, then the network identifier after it (status symbols removed)
checked by BCH(63,16) + parity. Syncs without a passing NID are reported as weak, not as a decode. Moved from
decode_waveforms.py (decode_p25).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, resample
from ...core.dsp.fsk4 import LMR_FS, _lmr_symbols_all_phases, _sync_corr, dibits_to_symbols, symbols_to_bits
from ...core.fec.crc import poly_remainder
from ...core.types import DemodResult
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "p25_phase1"


P25_FS = 0x5575F5FF77FF
P25_BCH_GEN = 0xCD930BDD3B2B       # BCH(63,16,23) generator (degree 47), primitive x^6 + x + 1
P25_DUID = {0: "HDU", 3: "TDU", 5: "LDU1", 7: "TSDU", 10: "LDU2", 12: "PDU", 15: "TDULC"}


def p25_strip_status(sym: np.ndarray) -> np.ndarray:
    """Remove status symbols (every 36th symbol counting from the frame sync start)."""
    return np.array([s for i, s in enumerate(sym) if (i + 1) % 36 != 0])


def decode_p25(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, LMR_FS)
    yr = lowpass(yr, fsr, 20e3)
    segs = find_bursts(yr, fsr, 2e-3, 0.05)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 7.5e3), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    sps_ = 10
    fs_pat = dibits_to_symbols(int_to_bits(P25_FS, 48))
    nids, n_fs, n_ok = {}, 0, 0
    for a, b in segs[:30]:
        fseg = f[a:b] - float(np.mean(f[a:b]))
        best = None
        for ph, s in _lmr_symbols_all_phases(fseg, sps_):
            c = _sync_corr(s, fs_pat)
            if len(c) == 0:
                continue
            i = int(np.argmax(c))
            if best is None or c[i] > best[0]:
                best = (float(c[i]), ph, s, c)
        if best is None or best[0] < 0.8:
            continue
        _, ph, s, c = best
        d.n_tried += 1
        peaks = [int(i) for i in np.flatnonzero(c >= 0.8) if c[i] >= c[max(0, i - 5): i + 6].max()]
        for p in peaks:
            n_fs += 1
            seg = s[p: p + 24 + 33]
            if len(seg) < 57:
                continue
            seg = p25_strip_status(seg)[24: 56]
            if len(seg) < 32:
                continue
            levels = np.array([3, 1, -1, -3], dtype=np.float64)
            hard = levels[np.argmin(np.abs(seg[:, None] - levels[None, :]), axis=1)]
            bits = symbols_to_bits(hard)
            if poly_remainder(bits[:63], P25_BCH_GEN, 47) == 0 and (int(bits[:63].sum()) & 1) == int(bits[63]):
                nac, duid = bits_to_int(bits[:12]), bits_to_int(bits[12:16])
                nids[(nac, duid)] = nids.get((nac, duid), 0) + 1
                n_ok += 1
    d.n_ok = n_ok
    d.fields.update({"frame_syncs": n_fs, "nid_ok": n_ok, "nids": [{"nac": f"{k[0]:03X}", "duid": P25_DUID.get(k[1], str(k[1])), "n": v} for k, v in sorted(nids.items(), key=lambda kv: -kv[1])[:6]]})
    if n_ok >= 1:
        d.ok = True
        nac = max(nids.items(), key=lambda kv: kv[1])[0][0]
        d.evidence = f"P25 frame sync x{n_fs}, {n_ok} NID pass BCH(63,16): NAC {nac:03X} (" + ", ".join(f"{P25_DUID.get(k[1], k[1])} x{v}" for k, v in nids.items()) + ")"
        d.variant = "P25"
    elif n_fs >= 2:
        # frame syncs without one passing NID are reported but do not count as a decode (a real P25 channel at this
        # level passes the BCH within a few frames; 18 syncs with 0 NIDs on air turned out to be something else)
        d.ok, d.weak = False, True
        d.evidence = f"P25 frame sync x{n_fs} but no NID passes BCH: not accepted"
    d.integrity_bits = integrity_bits(48 * n_ok, d.n_tried)            # BCH(63,16) + parity per NID
    d.seconds = time.time() - t0
    return d


class P25Phase1(Demodulator):
    """P25 phase 1 C4FM: frame sync and network identifier."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1 (C4FM)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 6.0
    integrity = "BCH(63,16) + parity of the NID after a 48-bit frame sync (sync alone: weak, not accepted)"
    open_fields = ("carrier_offset_hz", "frame_syncs", "nid_ok", "nids")
    encryption = "not read yet (the ALGID / key id of HDU and LDU2 are not decoded)"
    sources = ("TIA-102.BAAA-A",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_p25(iq, fs)


DEMODULATOR = P25Phase1()
