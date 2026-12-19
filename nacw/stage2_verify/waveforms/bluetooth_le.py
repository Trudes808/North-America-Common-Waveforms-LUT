"""Bluetooth LE advertising (LE 1M), signature: the preamble + advertising access address 0x8E89BED6 at 1 Mbit/s GFSK.

Reference implementation of a stage-2 verifier (see nacw/stage2_verify/base.py for the conventions):

  front_end(iq, fs)   resample to 8 MSps (8 samples per bit), channel filter, bursts, carrier centring, discriminator,
                      per-burst DC removal (nacw.core.dsp.fsk), on NumPy or CuPy
  search(fe)          the 40-bit preamble + access address, at most 2 bit errors, at every bit phase inside the
                      bursts (two preambles: the standard's and the complement the pre-2A test encoder sends);
                      one hit per packet
  VERIFIER            BluetoothLeVerifier: verified when the hits are too many for chance (Poisson / union bound over
                      every window searched), with the deviation and the bit rate measured on them

False alarm: a hit is a 40-bit window within 2 errors of one of the 2 patterns, p = 821 / 2^40 per window and pattern;
N = windows inside bursts x 8 phases; P(>= k distinct hits) <= (2 N p)^k / k!. Every hit also needs the measured deviation of its
access-address bits inside 120-420 kHz (nominal 250 kHz, h = 0.5) — a measurement, not counted in the bound.
Sources: Bluetooth Core Specification 5.4 Vol 6 Part B 2.1 (preamble, access address), 1.2 (advertising AA).
"""
from __future__ import annotations

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.bits import bytes_to_bits_lsb
from ...core.dsp.fsk import FskFront, find_sync, fsk_front_end, n_windows, phases_soft
from ..base import Verifier, log10_pattern_pfa

WAVEFORM_ID = "bluetooth_le"

BLE_ADV_AA = 0x8E89BED6
BLE_ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}
BLE_FS = 8e6                          # 8 samples per bit
BLE_SPS = 8
BLE_BIT_RATE = 1e6
AA_BITS = bytes_to_bits_lsb(BLE_ADV_AA.to_bytes(4, "little"))                         # air order, LSB first
# the preamble alternates and its last bit differs from the access address's first (Core 5.4 Vol 6 Part B 2.1.1: 0xAA
# for an AA whose LSB is 0, sent LSB first: 0 1 0 1 0 1 0 1, then AA 0 1 1 0 ...); checked on air (2026-12-19: 8314
# access addresses in the ism2g4 stress capture, none with the other preamble)
PREAMBLE_BITS = np.array([(i + int(AA_BITS[0])) % 2 for i in range(8)], dtype=np.uint8)
# the pre-phase-2A test encoder (synth ble_adv_bits, used by the pinned scenes) sends the complement of that preamble
LEGACY_PREAMBLE_BITS = 1 - PREAMBLE_BITS
SYNC_BITS = np.concatenate([PREAMBLE_BITS, AA_BITS])                                     # 40 bits
SYNC_BANK = (SYNC_BITS, np.concatenate([LEGACY_PREAMBLE_BITS, AA_BITS]))
SYNC_MAX_ERR = 2
DEV_RANGE_HZ = (120e3, 420e3)


def front_end(iq, fs: float) -> FskFront:
    """8 MSps, 1.1 MHz channel filter, bursts (4 us smoothing, >= 40 us), centring, 0.75 MHz filter, discriminator."""
    return fsk_front_end(iq, fs, BLE_FS, pre_cut=1.1e6, smooth_s=4e-6, min_len_s=40e-6, gap_s=2e-6, post_cut=0.75e6)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Preamble + access-address hits inside the bursts, one per packet, with the deviation of their AA bits.
    Returns (hits, windows searched)."""
    soft = phases_soft(fe.f, BLE_SPS)
    hits = []
    for pat in SYNC_BANK:                         # the air preamble and the legacy test encoder's (counted: 2 patterns)
        for h in find_sync(soft > 0, pat, SYNC_MAX_ERR, BLE_SPS, fe.start, fe.end, min_sep_sym=80):
            if all(abs(h["sample"] - o["sample"]) >= 80 * BLE_SPS for o in hits):
                hits.append(h)
    hits.sort(key=lambda h: h["sample"])
    if hits:
        xp = xp_of(soft)
        ph = xp.asarray(np.array([h["phase"] for h in hits]))
        sy = xp.asarray(np.array([h["sym"] for h in hits]))
        idx = sy[:, None] + xp.arange(8, 40)[None, :]
        vals = to_host(xp.abs(soft[ph[:, None], xp.minimum(idx, soft.shape[1] - 1)]).mean(axis=1))
        for h, v in zip(hits, vals):
            h["dev_hz"] = float(v)
    return hits, n_windows(fe.start, fe.end, BLE_SPS, BLE_SPS, len(SYNC_BITS))


class BluetoothLeVerifier(Verifier):
    """LE 1M advertising: preamble + access address 0x8E89BED6 on the three primary advertising channels."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE advertising (1M)"
    bandwidth_hz = 2e6
    oversample = 2.0
    centre_rule = "set:2402e6,2426e6,2480e6:1.3e6"
    min_snr_db = 6.0
    signature = "8-bit preamble + 32-bit advertising access address 0x8E89BED6 (<= 2 errors), 1 Mbit/s GFSK, deviation 120-420 kHz"
    false_alarm = ("union bound: P(>= k packets) <= (2 N 821 / 2^40)^k / k!, N = 40-bit windows inside bursts x 8 phases, 2 preambles; "
                   "the deviation window is an extra test not counted")
    sources = ("Bluetooth Core Specification 5.4 Vol 6 Part B 2.1",)

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        hits, n_win = search(fe)
        good = [h for h in hits if DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= DEV_RANGE_HZ[1]]
        k = len(good)
        pfa = log10_pattern_pfa(len(SYNC_BITS), SYNC_MAX_ERR, max(n_win, 1), max(k, 1), n_patterns=len(SYNC_BANK)) if k else 0.0
        dev = float(np.median([h["dev_hz"] for h in good])) if good else None
        meas = {"carrier_offset_hz": round(fe.f_off), "packets": k, "sync_hits": len(hits), "windows": n_win,
                "bursts": int(len(fe.start)), "deviation_hz": (round(dev) if dev else None), "bit_rate_hz": BLE_BIT_RATE,
                "sync_errors": [h["n_err"] for h in good[:12]]}
        ev = (f"{k} packets with preamble + AA 8E89BED6 (<= {SYNC_MAX_ERR} errors) in {n_win} windows, deviation "
              f"{meas['deviation_hz']} Hz, log10 Pfa {pfa:.1f}") if k else f"no access address in {len(fe.start)} bursts"
        return self.result(pfa if k else None, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": good, "_front_end": fe, "channel": BLE_ADV_CHANNELS.get(fc, 37)})


VERIFIER = BluetoothLeVerifier()
