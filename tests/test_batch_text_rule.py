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


# ------------------------------------------------------------------------------------------------ the device engine's rule (phase 8P)
from tests import _helpers as H  # noqa: E402

ATSC = ("atsc_tv: PN511 {}/{} signs over 12 field syncs (field phase 3, parities 01010101), comb z 9.1, pilot +12 Hz at {} dB, "
        "log10 Pfa {}")
MERGED = "2 channels verified (557.000 MHz log10 Pfa {}, 563.000 MHz log10 Pfa -40.2), log10 Pfa {} over the 3 searched"


@pytest.mark.parametrize("a,b", [
    (ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5000, 6132, -7.63, -120.5)),     # the bound by 0.1
    (ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5000, 6132, -7.65, -120.4)),     # a measurement in dB
    (MERGED.format(-12.3, -51.0), MERGED.format(-12.2, -51.1)),                            # every printed bound
    ("own regions: 3 of 5 field syncs found, log10 Pfa -12.1; whole band: log10 Pfa -30.0",
     "own regions: 3 of 5 field syncs found, log10 Pfa -12.0; whole band: log10 Pfa -30.1"),
    ("(x 265, log10 Pfa -62.2)", "(x 265, log10 Pfa -62.3)"),
])
def test_device_rule_accepts(a, b):
    assert measured_text_diff(a, b, H.LOG10_PFA_TOL) is None


@pytest.mark.parametrize("a,b", [
    (ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5000, 6132, -7.63, -120.6)),     # the bound by 0.2
    (ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5001, 6132, -7.63, -120.4)),     # a count: exact
    (ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5000, 6132, -7.83, -120.4)),     # dB beyond 0.05
    (MERGED.format(-12.3, -51.0), MERGED.format(-12.3, -51.0).replace("3 searched", "4 searched")),
    ("confirmed: 58 integrity bits", "confirmed: 57 integrity bits"),                       # integrity bits: exact
    ("verified by signature, log10 Pfa -5.3", "verified by check passed, log10 Pfa -5.3"),  # text
    ("score 12.3, log10 Pfa -5.3", "score 12.4, log10 Pfa -5.3"),                          # only the bound is relaxed
])
def test_device_rule_rejects(a, b):
    assert measured_text_diff(a, b, H.LOG10_PFA_TOL) is not None


def test_host_rule_keeps_the_bound_exact():
    """The three host-engine cases keep the exact rule: a printed bound that moves by 0.1 fails without the tolerance."""
    assert measured_text_diff(ATSC.format(5000, 6132, -7.63, -120.4), ATSC.format(5000, 6132, -7.63, -120.5)) is not None


def test_device_normalized_and_known_flips(monkeypatch):
    old = [{"capture": "c", "track": "1", "verified_by": ATSC.format(5000, 6132, -7.63, -120.4), "level": "verified", "confidence": "0.99",
            "alternatives": ""},
           {"capture": "c", "track": "2", "verified_by": "x", "level": "confirmed", "confidence": "1.0", "alternatives": ""}]
    new = [dict(old[0], verified_by=ATSC.format(5000, 6132, -7.63, -120.5)), dict(old[1], level="verified")]
    norm, inside = H.device_normalized(old, new, [])
    assert norm[0] == old[0] and len(inside) == 1
    assert norm[1]["level"] == "verified"                     # a level is never relaxed: the comparison fails on it
    assert H.batch_normalized(old, new, [])[0][0]["verified_by"] == new[0]["verified_by"]     # host rule: exact
    monkeypatch.setitem(H.KNOWN_DEVICE_FLIPS, ("c", "2", "level"), ("a statistic on its own threshold (test)", None))
    norm, inside = H.device_normalized(old, new, [])
    assert norm == old and any("KNOWN FLIP" in x for x in inside)


def test_known_measurement_difference_has_its_own_tolerance(monkeypatch):
    old = [{"capture": "c", "track": "1", "verified_by": ATSC.format(5000, 6132, -7.63, -120.4), "alternatives": ""}]
    moved = [dict(old[0], verified_by=ATSC.format(5000, 6132, -7.82, -120.4))]       # dB by 0.19: beyond the rule
    assert H.device_normalized(old, moved, [])[0][0]["verified_by"] == moved[0]["verified_by"]
    monkeypatch.setitem(H.KNOWN_DEVICE_FLIPS, ("c", "1", "verified_by"), ("pilot FFT length (test)", {"dB": 0.25}))
    norm, inside = H.device_normalized(old, moved, [])
    assert norm == old and any("KNOWN DIFFERENCE" in x for x in inside)
    worse = [dict(old[0], verified_by=ATSC.format(5000, 6132, -7.63, -120.4).replace("5000/", "5001/"))]
    assert H.device_normalized(old, worse, [])[0][0]["verified_by"] == worse[0]["verified_by"]     # a count: never
    far = [dict(old[0], verified_by=ATSC.format(5000, 6132, -7.93, -120.4))]
    assert H.device_normalized(old, far, [])[0][0]["verified_by"] == far[0]["verified_by"]         # beyond its tolerance


def test_known_device_differences():
    """The named list is empty: no flip (a label, level or count) and no printed measurement outside the rule. It held
    one entry, the ATSC pilot SNR of the UHF TV capture, until both backends got one FFT-length rule (phase 8S). An
    entry added later must say why and must not be a flip without its cause."""
    assert all(tol is not None for _, tol in H.KNOWN_DEVICE_FLIPS.values())
    assert list(H.KNOWN_DEVICE_FLIPS) == []


# The size of a search without a sync word (wave 3H review): the device engine may count a few preamble-like places more or less.
ESB_V = "nordic_esb_2g4_gfsk: {} Enhanced ShockBurst frames (2M x{}) of 1 address, contents that count 153, CRC-16 holds; {} checks in {} bursts, log10 Pfa -549.8"
ESB_D = "{} frames whose CRC-16 holds, 1 address, 2M, 496 acknowledgements; {} bits net of {} checks"


@pytest.mark.parametrize("a,b", [
    (ESB_V.format(987, 987, 25721, 1000), ESB_V.format(987, 987, 25705, 1000)),
    (ESB_D.format(987, 1826, 25721), ESB_D.format(987, 1826, 25705)),
    (ESB_D.format(996, 737, 16487), ESB_D.format(996, 737, 16488)),
])
def test_device_rule_accepts_the_size_of_a_search_within_a_thousandth(a, b):
    assert measured_text_diff(a, b, H.LOG10_PFA_TOL) is None
    assert measured_text_diff(a, b) is not None                                              # the host engines count alike


@pytest.mark.parametrize("a,b", [
    (ESB_V.format(987, 987, 25721, 1000), ESB_V.format(987, 987, 25600, 1000)),             # more than a thousandth
    (ESB_V.format(987, 987, 25721, 1000), ESB_V.format(986, 986, 25721, 1000)),             # frames: exact
    (ESB_V.format(987, 987, 25721, 1000), ESB_V.format(987, 987, 25721, 999)),              # bursts: exact
    (ESB_D.format(987, 1826, 25721), ESB_D.format(987, 1825, 25721)),                        # bits: exact
    (ESB_V.format(987, 987, 812, 40), ESB_V.format(987, 987, 813, 40)),                      # a small search: one more is more than a thousandth
    ("NRSC-5 reference sync 5000/6132 checks (primary), shift +0", "NRSC-5 reference sync 5000/6133 checks (primary), shift +0"),     # checks of a structure, no search
    ("own regions: 12 of 3400 checks passed", "own regions: 12 of 3401 checks passed"),
])
def test_device_rule_keeps_every_other_count_exact(a, b):
    assert measured_text_diff(a, b, H.LOG10_PFA_TOL) is not None
