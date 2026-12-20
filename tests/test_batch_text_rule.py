"""The comparison rule the batch-engine end-to-end tests apply to the stage-2/3 texts (tests/_helpers.measured_text_diff,
alternatives_diff): equal text and equal unitless numbers; a number followed by a unit of measurement may move by 1e-3
relative (dB: 0.05 absolute)."""
from __future__ import annotations

import json

import pytest

from tests._helpers import alternatives_diff, batch_normalized, measured_text_diff

BLE = "bluetooth_le: 271 packets with preamble + AA 8E89BED6 (<= 2 errors) in 636232 windows, deviation {} Hz, log10 Pfa {}"
LTE = "lte_downlink: LTE PSS root 25 (NID2 0) at one offset modulo 5 ms over 16 half-frames (x 265, log10 Pfa -62.2), SSS z {} -> PCI {} (NID1 85, FDD), CFO {} Hz"


@pytest.mark.parametrize("a,b", [
    (BLE.format(226172, -1362.3), BLE.format(226172, -1362.3)),           # identical
    (BLE.format(226172, -1362.3), BLE.format(226098, -1362.3)),           # deviation 3.3e-4: a measurement
    (LTE.format(8.5, 255, 1520.0), LTE.format(8.5, 255, 1521.2)),          # CFO in Hz: 7.9e-4
    ("pilot injection 9.512 %", "pilot injection 9.519 %"),               # percent
    ("pilot injection 9.512%", "pilot injection 9.519%"),                 # percent written without a space
    ("SNR 12.31 dB", "SNR 12.35 dB"),                                     # dB: 0.04 absolute
    ("burst 5.000 ms, gap 120 us", "burst 5.004 ms, gap 120.1 us"),
    ("offset 2.3 kHz", "offset 2.3015 kHz"), ("1.2e-06 s", "1.2005e-06 s"), ("drift 0.4 ppm", "drift 0.4003 ppm"),
])
def test_rule_accepts(a, b):
    assert measured_text_diff(a, b) is None


@pytest.mark.parametrize("a,b", [
    (BLE.format(226172, -1362.3), BLE.format(225000, -1362.3)),           # deviation 5e-3 > 1e-3
    (BLE.format(226172, -1362.3), BLE.format(226172, -1362.4)),           # a false-alarm bound that differs
    (BLE.format(226172, -1362.3), BLE.format(226172, -1362.3).replace("271 packets", "270 packets")),   # count off by one
    (BLE.format(226172, -1362.3), BLE.format(226172, -1362.3).replace("636232 windows", "636233 windows")),
    (BLE.format(226172, -1362.3), BLE.format(226172, -1362.3).replace("8E89BED6", "8E89BED7")),         # identity
    (LTE.format(8.5, 255, 1520.0), LTE.format(8.5, 254, 1520.0)),          # PCI
    (LTE.format(8.5, 255, 1520.0), LTE.format(8.6, 255, 1520.0)),          # a measured z printed without unit: exact
    ("SNR 12.3 dB", "SNR 12.4 dB"),                                       # dB: 0.1 > 0.05
    ("24 integrity bits", "25 integrity bits"), ("channel 37", "channel 38"),
    ("deviation 226172 Hz", "deviation 226172 kHz"),                       # the unit itself changed
    ("deviation 226172 Hz", "deviation 226172 Hz, CRC ok"),                # text added
    ("2 frames", "2 frames 3"),                                            # a number added
])
def test_rule_rejects(a, b):
    assert measured_text_diff(a, b) is not None


def test_alternatives_rule_and_normalisation():
    alt = [{"entry": "bluetooth_le", "label": "Bluetooth_LE", "confidence": 0.95, "verified": "modulation", "stage2": BLE.format(226172, -1362.3)},
           {"entry": "bluetooth_classic", "label": "Bluetooth_BR_EDR", "confidence": 0.95, "verified": "burst", "stage2": "no verifier"}]
    moved = json.loads(json.dumps(alt))
    moved[0]["stage2"] = BLE.format(226098, -1362.3)
    assert alternatives_diff(json.dumps(alt), json.dumps(moved)) is None
    other = json.loads(json.dumps(moved))
    other[0]["stage2"] = BLE.format(226098, -1362.4)
    assert alternatives_diff(json.dumps(alt), json.dumps(other)) is not None
    other = json.loads(json.dumps(moved))
    other[1]["verified"] = "burst;hop"
    assert alternatives_diff(json.dumps(alt), json.dumps(other)) is not None
    assert alternatives_diff(json.dumps(alt), json.dumps(alt[:1])) is not None
    old = [{"capture": "c", "track": "1", "verified_by": BLE.format(226172, -1362.3), "alternatives": json.dumps(alt), "confidence": "0.99"}]
    new = [{"capture": "c", "track": "1", "verified_by": BLE.format(226098, -1362.3), "alternatives": json.dumps(moved), "confidence": "0.992"}]
    norm, inside = batch_normalized(old, new, [])
    assert norm == old and len(inside) == 3
    bad = [{**new[0], "verified_by": BLE.format(226098, -1362.4)}]
    assert batch_normalized(old, bad, [])[0][0]["verified_by"] == bad[0]["verified_by"]      # left as measured: the test fails
