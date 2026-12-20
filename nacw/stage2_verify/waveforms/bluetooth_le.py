"""Bluetooth LE advertising (LE 1M), signature: the preamble + advertising access address 0x8E89BED6 at 1 Mbit/s GFSK.

Reference implementation of a stage-2 verifier (see nacw/stage2_verify/base.py for the conventions). The receive chain
is nacw/core/ble/adv_phy.py, shared with the formats that ride on these packets (ble_beacons_trackers):

  front_end(iq, fs)   resample to 8 MSps (8 samples per bit), channel filter, bursts (hysteresis: above floor + 8 dB
                      somewhere, kept while above floor + 4 dB), carrier centring, discriminator, per-burst DC removal,
                      on NumPy or CuPy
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

from ...core.ble import adv_phy
from ...core.ble.adv_phy import (AA_BITS, DEV_RANGE_HZ, LEGACY_PREAMBLE_BITS, PREAMBLE_BITS, SYNC_BANK,  # noqa: F401
                                 SYNC_BITS, SYNC_MAX_ERR)
from ...core.dsp.fsk import FskFront, phases_soft  # noqa: F401  (stage 3 slices through this module)
from ..base import Verifier, log10_pattern_pfa  # noqa: F401  (the bound adv_phy.HIT_LOG10_P reproduces)

WAVEFORM_ID = "bluetooth_le"

BLE_ADV_AA = adv_phy.ADV_AA
BLE_ADV_CHANNELS = adv_phy.ADV_CHANNELS
BLE_FS = adv_phy.FS                   # 8 samples per bit
BLE_SPS = adv_phy.SPS
BLE_BIT_RATE = adv_phy.BIT_RATE


def front_end(iq, fs: float) -> FskFront:
    """8 MSps, 1.1 MHz channel filter, bursts (4 us smoothing, >= 40 us, hysteresis 8 / 4 dB), centring, 0.75 MHz
    filter, discriminator (nacw/core/ble/adv_phy.py)."""
    return adv_phy.front_end(iq, fs)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Preamble + access-address hits inside the bursts, one per packet, with the deviation of their AA bits.
    Returns (hits, windows searched)."""
    return adv_phy.search(fe)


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

    evidence_form = "events"            # one event per packet (its burst, its carrier), term adv_phy.HIT_LOG10_P

    def verify_iq(self, iq, fs, fc):
        pfa, score, ev, meas, handoff, events, size = adv_phy.signature(iq, fs, fc, self.bound_events, search_fn=search,
                                                                        front_end_fn=front_end)
        return self.result(pfa, score=score, evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)


VERIFIER = BluetoothLeVerifier()
