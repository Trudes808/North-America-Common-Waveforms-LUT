"""Itron ERT (SCM BCH 0x6F63, SCM+ CRC-CCITT) OOK Manchester 32.768 kchip/s: meter id / type / reading.

Stage-3 demodulator of ERT meter transmissions: envelope detection, the chip rate measured per burst (meters run a
few tenths of a percent off), Manchester slicing and the SCM / SCM+ preambles; a packet counts when its 16-bit check
passes. Moved from decode_waveforms.py (decode_ert).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...core.bits import bits_to_int, find_pattern, int_to_bits
from ...core.dsp.basic import center, find_bursts, lowpass, resample
from ...core.fec.crc import crc16_ccitt_false, crc16_poly
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "itron_ert"


ERT_CHIP_RATE = 32768.0
ERT_FS = 524288.0                  # 16 samples per chip, 32 per bit
SCM_PREAMBLE = int("111110010101001100000", 2)
SCMPLUS_PREAMBLE = 0x16A3


def scm_parse(bits96: np.ndarray) -> dict | None:
    data = bits_to_int(bits96).to_bytes(12, "big")
    if crc16_poly(data[2:12], 0x6F63, 0) != 0:
        return None
    b = bits96
    ert_id = (bits_to_int(b[21:23]) << 24) | bits_to_int(b[56:80])
    return {"kind": "SCM", "id": ert_id, "type": bits_to_int(b[26:30]), "tamper_phy": bits_to_int(b[24:26]), "tamper_enc": bits_to_int(b[30:32]),
            "consumption": bits_to_int(b[32:56])}


def scmplus_parse(bits128: np.ndarray) -> dict | None:
    data = bits_to_int(bits128).to_bytes(16, "big")
    if data[2] != 0x1E:
        return None
    crc_rx = int.from_bytes(data[14:16], "big")
    c = crc16_ccitt_false(data[2:14], 0xFFFF)
    if c == crc_rx:
        form = "ccitt"
    elif (c ^ 0x1D0F) == crc_rx:
        form = "ccitt^1D0F"
    else:
        return None
    eid = int.from_bytes(data[4:8], "big")
    if eid == 0:
        return None
    return {"kind": "SCM+", "id": eid, "type": data[3], "consumption": int.from_bytes(data[8:12], "big"), "tamper": int.from_bytes(data[12:14], "big"), "crc_form": form}


def decode_ert(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, ERT_FS)
    yr = lowpass(yr, fsr, 90e3)
    segs = find_bursts(yr, fsr, 0.4e-3, 2.5e-3, gap_s=1e-3)      # smoothing longer than a chip: Manchester must not fragment the packet
    yr, f_off = center(yr, fsr, segs)
    yr = lowpass(yr, fsr, 60e3)
    m = np.abs(yr).astype(np.float32)
    d.fields["carrier_offset_hz"] = round(f_off)
    pre_scm = int_to_bits(SCM_PREAMBLE, 21)
    pre_plus = int_to_bits(SCMPLUS_PREAMBLE, 16)
    pkts = []
    spb = 32
    rates = []
    for a, b in segs[:200]:
        a = max(0, a - 2 * spb)
        seg = m[a: b + 2 * spb]
        # meters run a few tenths of a percent off 32.768 kchip/s: measure the chip rate on the envelope and resample
        e = seg - seg.mean()
        nfft = 1 << int(math.ceil(math.log2(max(len(e), 1024) * 4)))
        E = np.abs(np.fft.rfft(e, nfft))
        fr = np.fft.rfftfreq(nfft, 1 / fsr)
        band = (fr >= 0.94 * ERT_CHIP_RATE) & (fr <= 1.06 * ERT_CHIP_RATE)
        if band.any():
            k = int(np.argmax(E[band]))
            cr = float(fr[band][k])
            if E[band][k] > 3 * np.median(E[(fr > 10e3) & (fr < 60e3)]):
                seg = resample(seg.astype(np.float32), fsr, fsr * ERT_CHIP_RATE / cr)[0]
                rates.append(cr)
        n_bits = len(seg) // spb - 1
        if n_bits < 60:
            continue
        d.n_tried += 1
        got = False
        for ph in range(0, spb, 2):
            x = seg[ph: ph + n_bits * spb].reshape(n_bits, spb)
            v = x[:, :16].mean(axis=1) - x[:, 16:].mean(axis=1)
            for inv in (False, True):
                bits = (v < 0).astype(np.uint8) if inv else (v > 0).astype(np.uint8)
                for p in find_pattern(bits, pre_scm, 1):
                    if p + 96 <= len(bits):
                        r = scm_parse(bits[p: p + 96])
                        if r:
                            pkts.append(r)
                            got = True
                            break
                if not got:
                    for p in find_pattern(bits, pre_plus, 0):
                        if p + 128 <= len(bits):
                            r = scmplus_parse(bits[p: p + 128])
                            if r:
                                pkts.append(r)
                                got = True
                                break
                if got:
                    break
            if got:
                break
    d.n_ok = len(pkts)
    d.ok = bool(pkts)
    ids = {}
    for p in pkts:
        ids[(p["kind"], p["id"])] = ids.get((p["kind"], p["id"]), 0) + 1
    d.fields.update({"packets": pkts[:12], "bursts": len(segs), "chip_rate_hz": (round(float(np.median(rates))) if rates else None)})
    if d.ok:
        kinds = sorted({p["kind"] for p in pkts})
        d.evidence = f"{len(pkts)} ERT {'/'.join(kinds)} packets pass the checksum: " + ", ".join(f"{k} id {i} (type {next(p['type'] for p in pkts if p['id'] == i)})" for (k, i), _ in list(ids.items())[:3])
        d.variant = "ERT_meter"
    d.integrity_bits = integrity_bits(16 * len(pkts), d.n_tried)       # SCM BCH-16 / SCM+ CRC-16 per packet
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class ItronErt(Demodulator):
    """Itron ERT SCM / SCM+ meter readings in the 900 MHz ISM band."""

    waveform_id = WAVEFORM_ID
    name = "Itron ERT (SCM / SCM+)"
    bandwidth_hz = 150e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    integrity = "SCM: 16-bit BCH code 0x6F63; SCM+: CRC-16/CCITT (plain or ^0x1D0F) with the 0x1E protocol byte and a non-zero id"
    open_fields = ("carrier_offset_hz", "packets", "bursts", "chip_rate_hz")
    encryption = "none: SCM / SCM+ readings are sent in the clear"
    sources = ("rtlamr (bemasher) protocol notes for Itron SCM / SCM+",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_ert(iq, fs)


DEMODULATOR = ItronErt()
