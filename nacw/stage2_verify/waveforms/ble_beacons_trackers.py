"""BLE beacon and item-tracker advertising formats, signature: the LE 1M advertising signature of `bluetooth_le`.

The formats (iBeacon, Eddystone, Find My, Find My Device, SmartTag, Tile, Fast Pair, Exposure Notification, Microsoft
beacons) are application data inside legacy advertising PDUs: on air they are BLE advertising packets and nothing
else, so their signature is the bluetooth_le one (preamble + access address 0x8E89BED6 on 2402 / 2426 / 2480 MHz,
deviation 120-420 kHz, the same false-alarm bound). This waveform rides on that verifier instead of copying it: the
bluetooth_le stage-2 module is reached through the registry at run time (`base()`), so lifting this waveform out needs
bluetooth_le's four files as well. The family itself is named in stage 3, from CRC-checked PDUs.

front_end / search delegate to bluetooth_le's (so a demodulator that runs alone searches once, here).
"""
from __future__ import annotations

import importlib

from ...core import registry
from ..base import Verifier

WAVEFORM_ID = "ble_beacons_trackers"
BASE_ID = "bluetooth_le"


def base():
    """The bluetooth_le stage-2 module (front end, search, constants)."""
    return importlib.import_module(type(registry.verifier(BASE_ID)).__module__)


def front_end(iq, fs):
    return base().front_end(iq, fs)


def search(fe):
    return base().search(fe)


class BleBeaconsTrackersVerifier(Verifier):
    """The bluetooth_le advertising signature, reported for the beacon / tracker formats."""

    waveform_id = WAVEFORM_ID
    rides_on = BASE_ID                  # a format inside bluetooth_le's packets: the same signature, by design
    name = "BLE beacon / tracker advertising (on LE 1M advertising)"
    bandwidth_hz = 2e6                  # = bluetooth_le's (tests/test_wf_ble_beacons_trackers.py checks they agree)
    oversample = 2.0
    centre_rule = "set:2402e6,2426e6,2480e6:1.3e6"
    min_snr_db = 6.0
    signature = "the bluetooth_le advertising signature: preamble + access address 0x8E89BED6 (<= 2 errors), 1 Mbit/s GFSK"
    false_alarm = "bluetooth_le's: P(>= k packets) <= (2 N 821 / 2^40)^k / k!; the family is not part of the signature"
    sources = ("Bluetooth Core Specification 5.4 Vol 6 Part B 2.1", "nacw/stage2_verify/waveforms/bluetooth_le.py")

    def verify_iq(self, iq, fs, fc):
        r = registry.verifier(BASE_ID).verify_iq(iq, fs, fc)
        r.waveform_id = WAVEFORM_ID
        r.evidence = f"bluetooth_le signature: {r.evidence}"
        return r


VERIFIER = BleBeaconsTrackersVerifier()
