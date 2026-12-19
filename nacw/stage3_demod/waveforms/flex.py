"""FLEX: 1600 bps sync (A word + 0xA6C6AAAA marker), Frame Information Word BCH + checksum, cycle / frame.

Stage-3 demodulator of FLEX pagers: 2-FSK discrimination at 1600 bps, the sync-1 marker with its A word and
complement, and the frame information word checked by BCH(31,21) + parity (its nibble checksum is reported). Moved
from decode_waveforms.py (decode_flex).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int, find_pattern, hamming, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, remove_dc, resample
from ...core.dsp.paging import PAGING_FS, _paging_bits_all_phases
from ...core.fec.bch import bch3121_check
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "flex"


FLEX_MARKER = 0xA6C6AAAA
FLEX_MODES = {0x870C: ("1600/2", 1600, 2), 0xB068: ("1600/4", 1600, 4), 0x7B18: ("3200/2", 3200, 2), 0xDEA0: ("3200/4", 3200, 4), 0x4C7C: ("3200/4", 3200, 4)}


def decode_flex(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, PAGING_FS)
    yr = lowpass(yr, fsr, 30e3)
    segs = find_bursts(yr, fsr, 2e-3, 0.08)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 10e3), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    marker = int_to_bits(FLEX_MARKER, 32)
    sps_ = 48
    found = []
    for a, b in segs[:20]:
        fseg = remove_dc(f[a:b])
        for ph, inv, bits in _paging_bits_all_phases(fseg, sps_):
            for p in find_pattern(bits, marker, 3):
                if p < 16 or p + 32 + 16 + 16 + 32 > len(bits):
                    continue
                A = bits[p - 16: p]
                Abar = bits[p + 32: p + 48]
                if hamming(A, 1 - Abar) > 3:
                    continue
                aw = bits_to_int(A)
                mode = min(FLEX_MODES.items(), key=lambda kv: bin(kv[0] ^ aw).count("1"))
                if bin(mode[0] ^ aw).count("1") > 3:
                    continue
                fiw = bits_to_int(bits[p + 48 + 16: p + 48 + 48])
                if not bch3121_check(fiw):
                    continue
                w = fiw >> 11
                chk = (sum((w >> sh) & 0xF for sh in (0, 4, 8, 12, 16)) + ((w >> 20) & 1)) & 0xF
                cyc, frm = (w >> 4) & 0xF, (w >> 8) & 0x7F
                if cyc > 14:                       # BCH(31,21) + parity is the integrity check; the nibble checksum is reported
                    continue
                found.append({"mode": mode[1][0], "a_word": f"{aw:04X}", "cycle": cyc, "frame": frm, "checksum_ok": chk == 0xF, "inverted": inv,
                              "t_s": round((a + (p + ph) * sps_) / fsr, 4)})
                break
            if found:
                break
        if found:
            break
    d.n_tried = len(segs)
    d.n_ok = len(found)
    d.ok = bool(found)
    d.fields["frames"] = found[:4]
    if d.ok:
        fr = found[0]
        d.evidence = f"FLEX sync A={fr['a_word']} ({fr['mode']}), FIW passes BCH{' + checksum' if fr['checksum_ok'] else ''}: cycle {fr['cycle']}, frame {fr['frame']}"
        d.variant = "FLEX"
    d.integrity_bits = integrity_bits(11 * len(found), d.n_tried)      # BCH(31,21) + parity of the FIW
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class Flex(Demodulator):
    """FLEX paging (sync 1 and the frame information word)."""

    waveform_id = WAVEFORM_ID
    name = "FLEX paging"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    integrity = "BCH(31,21) + even parity of the frame information word after a sync-1 marker with matching A / not-A words"
    open_fields = ("carrier_offset_hz", "frames")
    encryption = "none in the protocol (only sync and frame information are decoded)"
    sources = ("ITU-R M.584-2 Annex 3 (FLEX)",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_flex(iq, fs)


DEMODULATOR = Flex()
