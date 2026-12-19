"""POCSAG 512/1200/2400: sync word, BCH(31,21) + parity codewords, addresses (RIC) / functions.

Stage-3 demodulator of POCSAG pagers: 2-FSK discrimination, the 32-bit sync codeword searched at every rate, bit
phase and polarity, then every codeword of the batches after it checked by BCH(31,21) + even parity; address
codewords give the RIC and function bits. Moved from decode_waveforms.py (decode_pocsag).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int, find_pattern, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, remove_dc, resample
from ...core.dsp.paging import PAGING_FS, _paging_bits_all_phases
from ...core.fec.bch import BCH3121_GEN, bch3121_check
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "pocsag"


POCSAG_GEN = BCH3121_GEN         # BCH(31,21) generator (core.fec.bch)
POCSAG_SYNC = 0x7CD215D8
POCSAG_IDLE = 0x7A89C197
POCSAG_RATES = (1200.0, 2400.0, 512.0)


def decode_pocsag(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, PAGING_FS)
    yr = lowpass(yr, fsr, 30e3)
    segs = find_bursts(yr, fsr, 2e-3, 0.08)
    yr, f_off = center(yr, fsr, segs)
    f = inst_freq(lowpass(yr, fsr, 10e3), fsr)
    d.fields["carrier_offset_hz"] = round(f_off)
    sync = int_to_bits(POCSAG_SYNC, 32)
    best = None
    for a, b in segs[:20]:
        fseg = remove_dc(f[a:b])
        for rate in POCSAG_RATES:
            sps_ = int(round(PAGING_FS / rate))
            for ph, inv, bits in _paging_bits_all_phases(fseg, sps_):
                pos = find_pattern(bits, sync, 2)
                if not pos:
                    continue
                # decode batches from every sync position
                n_ok, n_idle, addrs, n_cw = 0, 0, {}, 0
                i = 0
                starts = [p for p in pos]
                used = set()
                for p in starts:
                    if any(abs(p - u) < 544 for u in used):
                        continue
                    used.add(p)
                    q = p + 32
                    for fr in range(8):
                        for k in range(2):
                            if q + 32 > len(bits):
                                break
                            cw = bits_to_int(bits[q: q + 32])
                            q += 32
                            n_cw += 1
                            if bch3121_check(cw):
                                n_ok += 1
                                if cw == POCSAG_IDLE:
                                    n_idle += 1
                                elif not (cw >> 31) & 1:
                                    ric = (((cw >> 13) & 0x3FFFF) << 3) | fr
                                    func = (cw >> 11) & 3
                                    addrs[(ric, func)] = addrs.get((ric, func), 0) + 1
                if best is None or n_ok > best[0]:
                    best = (n_ok, rate, n_cw, n_idle, addrs, len(used), inv)
    if best is None:
        d.seconds = time.time() - t0
        return d
    n_ok, rate, n_cw, n_idle, addrs, n_sync, inv = best
    d.n_ok, d.n_tried = n_ok, n_cw
    d.fields.update({"baud": rate, "syncs": n_sync, "codewords_ok": n_ok, "codewords": n_cw, "idle": n_idle,
                "addresses": [{"ric": r, "func": fn, "n": n} for (r, fn), n in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]], "inverted": inv})
    d.ok = n_sync >= 1 and n_ok >= 6
    if d.ok:
        d.evidence = f"POCSAG {rate:g} bps: {n_sync} sync, {n_ok}/{n_cw} codewords pass BCH ({n_idle} idle), {len(addrs)} addresses" + \
            (f" e.g. RIC {list(addrs)[0][0]}" if addrs else "")
        d.variant = "POCSAG"
    d.integrity_bits = integrity_bits(11 * n_ok, d.n_tried)            # BCH(31,21) + parity per codeword
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class Pocsag(Demodulator):
    """POCSAG paging at 512, 1200 and 2400 bps."""

    waveform_id = WAVEFORM_ID
    name = "POCSAG paging"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    integrity = "BCH(31,21) + even parity on every codeword after a sync codeword (six needed)"
    open_fields = ("carrier_offset_hz", "baud", "syncs", "codewords_ok", "codewords", "idle", "addresses", "inverted")
    encryption = "none in the protocol (message codewords are not decoded yet; addresses and functions are)"
    sources = ("ITU-R M.584-2 (CCIR Radiopaging Code No. 1)",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_pocsag(iq, fs)


DEMODULATOR = Pocsag()
