"""ble_beacons_trackers: AD parsing and the family table (nacw/core/ble), the ride on bluetooth_le, the synth round trip."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.ble import adv_data, families
from nacw.stage2_verify.waveforms import ble_beacons_trackers as s2
from nacw.synth.waveforms import ble_beacons_trackers as sy
from nacw.synth.waveforms._base import emission


def _pdu(addr_msb_first: bytes, data: bytes, tx_add: int = 1, pdu_type: int = 2) -> bytes:
    payload = addr_msb_first[::-1] + data
    return bytes([pdu_type | tx_add << 6, len(payload)]) + payload


def test_parse_pdu_address_types_and_ad():
    data = sy.ad(0x01, b"\x06") + sy.ad(0x09, b"tag")
    for top, want in ((0xC0, "random static"), (0x40, "resolvable private"), (0x00, "non-resolvable private"), (0x80, "random reserved")):
        p = adv_data.parse_pdu(_pdu(bytes([top | 0x12, 1, 2, 3, 4, 5]), data))
        assert p.addr_type == want and p.type_name == "ADV_NONCONN_IND" and adv_data.local_names(p.ad) == ["tag"]
    assert adv_data.parse_pdu(_pdu(bytes(6), data, tx_add=0)).addr_type == "public"
    p = adv_data.parse_pdu(_pdu(bytes(6), b"\x05\xff\x4c\x00"))            # length runs past the end
    assert p.malformed and p.ad == []
    assert adv_data.parse_pdu(b"").adv_addr == ""                         # nothing raises on junk
    assert adv_data.parse_pdu(_pdu(bytes(6), b"", pdu_type=3)).ad == []      # SCAN_REQ carries no AD


def test_every_format_is_named():
    rng = np.random.default_rng(2)
    for name in sy.FAMILIES:
        ad, bad = adv_data.parse_ad(sy.family_ad(name, rng))
        fams = families.classify(ad)
        assert not bad and [f.name for f in fams if f.tracker] == [name], (name, fams)
    want = {"iBeacon": "static", "Apple Find My": "rotating", "Eddystone-UID": "static", "Eddystone-URL": "static",
            "Google Find My Device": "rotating", "Exposure Notification": "rotating, encrypted", "Tile": "not read",
            "Samsung SmartTag": "not read", "Google Fast Pair": "static"}
    for name, ident in want.items():
        ad, _ = adv_data.parse_ad(sy.family_ad(name, rng))
        assert families.classify(ad)[0].identifier == ident


def test_eddystone_frames_and_fmdn_mode():
    for frame, name in ((0x00, "Eddystone-UID"), (0x10, "Eddystone-URL"), (0x20, "Eddystone-TLM"), (0x30, "Eddystone-EID"),
                        (0x40, "Google Find My Device"), (0x41, "Google Find My Device")):
        f = families.classify([(0x16, bytes([0xAA, 0xFE, frame]) + bytes(20))])[0]
        assert f.name == name
    f = families.classify([(0x16, b"\xaa\xfe\x41" + bytes(21))])[0]
    assert f.detail["unwanted_tracking_protection"] and f.detail["eid_octets"] == 20


def test_continuity_presence_is_named_but_not_a_tracker():
    f = families.classify([(0xFF, b"\x4c\x00\x10\x05\x01\x18\x00\x00\x00")])
    assert [x.name for x in f] == ["Apple Continuity (Nearby Info)"] and not f[0].tracker
    assert not families.classify([(0xFF, b"\x06\x00\x03\x00\x80")])[0].tracker          # Microsoft, scenario 3: not counted
    assert families.classify([(0xFF, b"\x06\x00\x01" + bytes(26))])[0].name == "Microsoft CDP"


def test_rides_on_bluetooth_le():
    """The same cut, and the same receive chain (nacw/core/ble/adv_phy.py), imported by both waveforms' files: neither
    reaches the other through the registry, so either lifts out with nacw/core."""
    import inspect
    from nacw.stage2_verify.waveforms import bluetooth_le as ble2
    from nacw.stage3_demod.waveforms import ble_beacons_trackers as b3
    from nacw.stage3_demod.waveforms import bluetooth_le as ble3
    ble = registry.verifier("bluetooth_le")
    v = s2.VERIFIER
    assert (v.bandwidth_hz, v.oversample, v.centre_rule) == (ble.bandwidth_hz, ble.oversample, ble.centre_rule)
    for mod in (s2, b3, ble2, ble3):
        src = inspect.getsource(mod)
        assert "adv_phy" in src and "registry" not in src.split('"""', 2)[2], mod.__name__


def test_plain_advertising_is_not_a_beacon():
    from nacw.synth.waveforms.bluetooth_le import SYNTH as BLE
    c = BLE.case(np.random.default_rng(3), 25.0)
    d = registry.demodulator("ble_beacons_trackers").demod(emission(c), None)
    assert not d.ok and d.fields["pdus_crc_ok"] > 0
    v = registry.verifier("ble_beacons_trackers").verify(emission(c))     # the BLE signature is there, no format marker
    assert not v.verified and v.log10_pfa < -4 and v.measurements["format_markers"] == {}, v.evidence
    assert registry.verifier("bluetooth_le").verify(emission(c)).verified


def test_round_trip_names_the_families():
    c = sy.SYNTH.case(np.random.default_rng(5), 20.0)
    v = registry.verifier("ble_beacons_trackers").verify(emission(c))
    d = registry.demodulator("ble_beacons_trackers").demod(emission(c), v)
    assert v.verified and d.ok and sy.SYNTH.check(c.truth, d)
    assert d.fields["tracker_advertisers"] == len(c.truth["families"]) and d.fields["advertisers"] == len(c.truth["families"]) + 1
    assert d.payload.value == "clear" and d.depth == "D4"
