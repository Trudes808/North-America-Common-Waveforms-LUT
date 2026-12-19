"""Reference transmitter of Itron ERT: SCM and SCM+ packets and their Manchester chips.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py; the
scenes use them, so scmplus_packet keeps its f60ea81 default xorout 0x1D0F). SYNTH (ItronErtSynth) is the test
transmitter of the stage tests: SCM and SCM+ packet trains of one to three meters, the SCM+ CRC in its on-air form
(sent inverted, rtlamr residue 0x1D0F), OOK Manchester at a meter chip rate a little off 32.768 kchip/s.
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bits_to_int, bytes_to_bits_msb, int_to_bits
from ...core.fec.crc import crc16_ccitt_false, crc16_poly
from ...stage3_demod.waveforms.itron_ert import ERT_CHIP_RATE, SCM_PREAMBLE, SCMPLUS_XOROUT
from ._base import Synth


def scm_packet(ert_id: int, ert_type: int, consumption: int, tamper_phy: int = 0, tamper_enc: int = 0) -> np.ndarray:
    """96 bits: preamble 21 | id[25:24] 2 | reserved 1 | tamper_phy 2 | type 4 | tamper_enc 2 | consumption 24 | id[23:0] 24 | BCH 16."""
    bits = np.concatenate([int_to_bits(SCM_PREAMBLE, 21), int_to_bits((ert_id >> 24) & 3, 2), np.zeros(1, dtype=np.uint8), int_to_bits(tamper_phy, 2),
                           int_to_bits(ert_type, 4), int_to_bits(tamper_enc, 2), int_to_bits(consumption & 0xFFFFFF, 24), int_to_bits(ert_id & 0xFFFFFF, 24)])
    data = bits_to_int(bits).to_bytes(10, "big")                    # 80 bits
    crc = crc16_poly(data[2:10], 0x6F63, 0)
    return np.concatenate([bits, int_to_bits(crc, 16)])


def scmplus_packet(endpoint_id: int, endpoint_type: int, consumption: int, tamper: int = 0, xorout: int = 0x1D0F) -> np.ndarray:
    body = bytes([0x16, 0xA3, 0x1E, endpoint_type & 0xFF]) + endpoint_id.to_bytes(4, "big") + consumption.to_bytes(4, "big") + tamper.to_bytes(2, "big")
    crc = crc16_ccitt_false(body[2:], 0xFFFF) ^ xorout
    return np.concatenate([bytes_to_bits_msb(body), int_to_bits(crc, 16)])


def ert_manchester_chips(bits: np.ndarray) -> np.ndarray:
    """bit 1 -> (1, 0), bit 0 -> (0, 1) chips (the rtlamr matched filter convention)."""
    out = np.zeros(2 * len(bits), dtype=np.float32)
    out[0::2] = bits
    out[1::2] = 1 - bits
    return out


def ook_chips(chips: np.ndarray, chip_rate: float, fs: float, rise_samples: int = 2) -> np.ndarray:
    """Complex OOK baseband of 0/1 chips at an arbitrary chip rate (sample n takes chip floor(n chip_rate / fs)),
    edges softened by a short moving average."""
    n = int(np.ceil(len(chips) * fs / chip_rate))
    k = np.minimum((np.arange(n) * chip_rate / fs).astype(np.int64), len(chips) - 1)
    x = chips[k].astype(np.float32)
    if rise_samples > 1:
        x = np.convolve(x, np.ones(rise_samples, dtype=np.float32) / rise_samples, mode="same")
    return x.astype(np.complex64)


class ItronErtSynth(Synth):
    """One to three ERT meters (each SCM or SCM+) bubbling up packets every 8-40 ms over 0.25 s, OOK Manchester at
    a chip rate within +- 1.2 % of 32768 chip/s per packet (the meters' own clocks; 1.1 % high was seen on air)."""

    waveform_id = "itron_ert"
    fs = 524288.0
    fc_hz = 912.6e6                 # rtlamr's default tuning
    bw_hz = 100e3
    duration_s = 0.25
    max_f_off_hz = 20e3
    max_t_off_s = 5e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        meters = []
        for _ in range(int(rng.integers(1, 4))):
            kind = "SCM" if rng.random() < 0.6 else "SCM+"
            eid = int(rng.integers(1, 2 ** 26)) if kind == "SCM" else int(rng.integers(1, 2 ** 32))
            meters.append((kind, eid, int(rng.integers(0, 16)) if kind == "SCM" else int(rng.choice([0x9C, 0xAB, 0x05]))))
        t, sent = 0.005, []
        while t < self.duration_s - 0.012:
            kind, eid, typ = meters[int(rng.integers(0, len(meters)))]
            cons = int(rng.integers(0, 2 ** 24))
            bits = scm_packet(eid, typ, cons) if kind == "SCM" else scmplus_packet(eid, typ, cons, xorout=SCMPLUS_XOROUT)
            cr = ERT_CHIP_RATE * (1 + float(rng.uniform(-0.012, 0.012)))
            x = ook_chips(ert_manchester_chips(bits), cr, self.fs)
            n0 = int(t * self.fs)
            m = min(len(x), len(buf) - n0)
            buf[n0: n0 + m] += x[:m] * np.complex64(np.exp(2j * np.pi * rng.random()))
            sent.append((kind, eid))
            t += len(x) / self.fs + float(rng.uniform(0.008, 0.04))
        return buf, {"meters": [(k, i) for k, i, _ in meters], "types": {f"{k}:{i}": ty for k, i, ty in meters},
                     "sent": sent, "n_packets": len(sent)}

    def check(self, truth, d):
        got = {(p["kind"], p["id"]) for p in d.fields.get("packets", [])}
        want = {tuple(m) for m in truth["meters"]}
        return bool(d.ok and got and got <= want)


SYNTH = ItronErtSynth()
