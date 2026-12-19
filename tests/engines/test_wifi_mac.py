"""802.11 MAC header, FCS, security header, management bodies, information elements and the AWDL / NAN / P2P
classifier (nacw.core.wifi.mac / ies), on hand-built frames. FCS values come from zlib.crc32 (independent of the
module's table and GF(2) implementations)."""
from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from nacw.core.wifi import ies, mac
from nacw.core.wifi.mac import Status

RNG = np.random.default_rng(80211)
BCAST = bytes([0xFF] * 6)
STA = bytes.fromhex("02a1b2c3d4e5")            # locally administered
BSSID = bytes.fromhex("f09fc2112233")


def with_fcs(b: bytes) -> bytes:
    return b + struct.pack("<I", zlib.crc32(b) & 0xFFFFFFFF)


def el(eid, payload, ext=None):
    return ies.build_element(eid, payload, ext)


def mgmt_header(subtype, a1, a2, a3, seq=1234, frag=0, flags=0):
    fc = (subtype << 4) | flags
    return struct.pack("<HH", fc, 0x013A) + a1 + a2 + a3 + struct.pack("<H", (seq << 4) | frag)


RSN = (struct.pack("<H", 1) + bytes.fromhex("000fac04") + struct.pack("<H", 1) + bytes.fromhex("000fac04")
       + struct.pack("<H", 2) + bytes.fromhex("000fac08") + bytes.fromhex("000fac02") + struct.pack("<H", 0x00CC))
HT_CAP = struct.pack("<HB", 0x016E, 0x17) + bytes([0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0]) + struct.pack("<H", 300) \
    + bytes([0x01, 0, 0, 0]) + struct.pack("<HIB", 0, 0, 0)
HT_OP = bytes([6, 0x05]) + struct.pack("<HH", 0x0004, 0) + bytes(16)
VHT_CAP = struct.pack("<I", 0x0F8B69B6 & ~0xC | (1 << 2)) + struct.pack("<HHHH", 0xFFFA, 0, 0xFFFA, 0)
VHT_OP = bytes([1, 42, 0]) + struct.pack("<H", 0xFFFC)
HE_OP = bytes([0x04, 0x40, 0x00, 0x2A]) + struct.pack("<H", 0xFFFC)
COUNTRY = b"US " + bytes([1, 11, 30, 36, 4, 23, 201, 128, 0])
P2P_IE = bytes.fromhex("506f9a09") + bytes([2, 2, 0, 0x25, 0])
WMM_IE = bytes.fromhex("0050f2020101800003a4000027a4000042435e0062322f00")
BEACON_IES = (el(0, b"lab-net") + el(1, bytes([0x82, 0x84, 0x8B, 0x96, 0x0C, 0x12, 0x18, 0x24])) + el(3, bytes([6]))
              + el(5, bytes([0, 3, 0, 0])) + el(7, COUNTRY) + el(48, RSN) + el(45, HT_CAP) + el(61, HT_OP)
              + el(50, bytes([0x30, 0x48, 0x60, 0x6C, 0xFF])) + el(191, VHT_CAP) + el(192, VHT_OP)
              + el(255, HE_OP, 36) + el(255, bytes(20), 35) + el(255, bytes(15), 108) + el(221, WMM_IE))


def beacon(extra=b"", cap=0x0411):
    body = struct.pack("<QHH", 0x0102030405060708, 100, cap) + BEACON_IES + extra
    return with_fcs(mgmt_header(8, BCAST, BSSID, BSSID) + body)


def probe_req(p2p=True):
    body = el(0, b"") + el(1, bytes([0x02, 0x04, 0x0B, 0x16])) + (el(221, P2P_IE) if p2p else b"")
    return with_fcs(mgmt_header(4, BCAST, STA, BCAST) + body)


def awdl(subtype=0):
    body = bytes([127]) + bytes.fromhex("0017f2") + bytes([8, 0x10, subtype, 0]) + struct.pack("<II", 1, 2) \
        + bytes([4, 3, 0, 1, 2, 3])
    return with_fcs(mgmt_header(13, BCAST, STA, bytes.fromhex("002500ff9473")) + body)


def nan_sdf():
    body = bytes([4, 9]) + bytes.fromhex("506f9a13") + bytes([3, 4, 0, 1, 2, 3, 4])
    return with_fcs(mgmt_header(13, bytes.fromhex("516f9a010000"), STA, bytes.fromhex("506f9a0100ff")) + body)


def p2p_action():
    body = bytes([4, 9]) + bytes.fromhex("506f9a09") + bytes([0, 1])
    return with_fcs(mgmt_header(13, STA, BSSID, BSSID) + body)


def nan_beacon():
    body = struct.pack("<QHH", 5, 512, 0x0200) + el(221, bytes.fromhex("506f9a13") + bytes(6))
    return with_fcs(mgmt_header(8, bytes.fromhex("516f9a010000"), STA, bytes.fromhex("506f9a0100ff")) + body)


def qos_data_4addr_ccmp():
    fc = 0x0088 | 0x0100 | 0x0200 | 0x4000 | 0x8000
    hdr = struct.pack("<HH", fc, 44) + BSSID + STA + bytes.fromhex("0a0b0c0d0e0f") + struct.pack("<H", (77 << 4) | 3) \
        + bytes.fromhex("102030405060") + struct.pack("<H", 0x0086) + struct.pack("<I", 0xDEADBEEF)
    pn = 0x0000_0102_0304
    ccmp = bytes([pn & 0xFF, (pn >> 8) & 0xFF, 0, 0x20 | (1 << 6), (pn >> 16) & 0xFF, (pn >> 24) & 0xFF,
                  (pn >> 32) & 0xFF, (pn >> 40) & 0xFF])
    return with_fcs(hdr + ccmp + bytes(range(28)))


def wep_data():
    hdr = struct.pack("<HH", 0x4008 | 0x0100, 0) + BSSID + STA + BCAST + struct.pack("<H", 5 << 4)
    return with_fcs(hdr + bytes([0x12, 0x34, 0x56, 2 << 6]) + bytes(12))


def ack():
    return with_fcs(struct.pack("<HH", 0x00D4, 0) + STA)


def cts():
    return with_fcs(struct.pack("<HH", 0x00C4, 100) + STA)


def rts():
    return with_fcs(struct.pack("<HH", 0x00B4, 300) + BSSID + STA)


VALID = {"beacon": beacon, "probe_req": probe_req, "awdl": awdl, "nan_sdf": nan_sdf, "p2p_action": p2p_action,
         "nan_beacon": nan_beacon, "qos": qos_data_4addr_ccmp, "wep": wep_data, "ack": ack, "cts": cts, "rts": rts}


# ============================================================================================ FCS
def test_crc32_check_value_and_zlib():
    assert mac.crc32_ieee(b"123456789") == mac.CRC32_CHECK == 0xCBF43926
    for n in (0, 1, 7, 100, 1500):
        d = RNG.integers(0, 256, size=n, dtype=np.uint8).tobytes()
        assert mac.crc32_ieee(d) == zlib.crc32(d) & 0xFFFFFFFF
    assert mac.fcs_ok(beacon()) and not mac.fcs_ok(beacon()[:-1] + b"\x00")


def test_crc32_batch_equals_table():
    frames = RNG.integers(0, 256, size=(3, 5, 64), dtype=np.uint8)
    c = mac.crc32_batch(frames)
    assert c.shape == (3, 5) and c.dtype == np.uint64
    for i in range(3):
        for j in range(5):
            assert int(c[i, j]) == mac.crc32_ieee(frames[i, j].tobytes())
    assert int(mac.crc32_batch(np.frombuffer(b"123456789", np.uint8))) == 0xCBF43926
    good = np.stack([np.frombuffer(with_fcs(f.tobytes()), np.uint8) for f in frames.reshape(15, 64)])
    ok = mac.fcs_ok_batch(good)
    assert ok.all()
    good[3, 10] ^= 0x40
    assert mac.fcs_ok_batch(good).tolist() == [k != 3 for k in range(15)]


# ============================================================================================ headers
def test_beacon_header_body_and_elements():
    f = mac.parse_frame(beacon())
    h = f.header
    assert f.status == Status.OK and f.kind == "beacon"
    assert (h.ftype, h.subtype, h.header_len) == (0, 8, 24) and h.fcs_ok
    assert h.addr1 == "ff:ff:ff:ff:ff:ff" and h.bssid == "f0:9f:c2:11:22:33" and h.sa == h.bssid
    assert (h.seq_num, h.frag_num, h.duration_id) == (1234, 0, 0x013A)
    b = f.body
    assert b["timestamp_us"] == 0x0102030405060708 and b["beacon_interval_tu"] == 100
    assert b["privacy"] and b["ess"] and not b["ibss"]
    e = b["elements"]
    assert e["status"] == ies.STATUS_OK
    assert e["ssid"]["text"] == "lab-net" and not e["ssid"]["hidden"]
    assert e["rates"]["rates_mbps"] == [1, 2, 5.5, 11, 6, 9, 12, 18, 24, 36, 48, 54]
    assert e["rates"]["selectors"] == ["HT_PHY"]                   # 0xFF = basic flag + 127
    assert e["rates"]["basic_mbps"] == [1, 2, 5.5, 11]
    assert e["channel"] == 6 and e["tim"]["dtim_period"] == 3
    assert e["country"]["country"] == "US" and e["country"]["subbands"][0] == \
        {"first_channel": 1, "num_channels": 11, "max_power_dbm": 30}
    assert e["country"]["operating"] == [{"extension_id": 201, "operating_class": 128, "coverage_class": 0}]
    rsn = e["rsn"]
    assert rsn["ok"] and rsn["version"] == 1 and rsn["group_cipher"]["name"] == "CCMP"
    assert [s["name"] for s in rsn["pairwise"]] == ["CCMP"]
    assert [s["name"] for s in rsn["akm"]] == ["SAE", "PSK"] and rsn["akm"][0]["oui"] == "00-0F-AC"
    assert rsn["capabilities"] == 0x00CC and rsn["pmkid_count"] is None
    ht = e["ht_cap"]
    assert ht["ok"] and ht["width_20_40"] and ht["sgi_20"] and ht["sgi_40"] and not ht["ldpc"]
    assert ht["n_rx_streams"] == 2 and ht["rx_highest_mbps"] == 300
    assert e["ht_op"]["primary_channel"] == 6 and e["ht_op"]["secondary_offset"] == 1
    assert e["ht_op"]["sta_channel_width_any"]
    assert e["vht_cap"]["supported_channel_width_set"] == 1 and e["vht_cap"]["n_rx_streams"] == 2
    assert e["vht_op"]["channel_width_name"] == "80MHZ" and e["vht_op"]["center_seg0"] == 42
    assert e["he_op"]["bss_color"] == 0x2A and not e["he_op"]["bss_color_disabled"]
    assert e["he_op"]["vht_oper_info_present"]                     # 0x4000 in he_oper_params
    assert e["has_ht"] and e["has_vht"] and e["has_he"] and e["has_eht"] and not e["has_p2p"]
    assert [v["name"] for v in e["vendor"]] == ["MICROSOFT_WMM"]


def test_classifier_labels():
    labels = {k: mac.parse_frame(fn()).kind for k, fn in VALID.items()}
    assert labels == {"beacon": "beacon", "probe_req": "p2p_probe_request", "awdl": "awdl_psf", "nan_sdf": "nan_sdf",
                      "p2p_action": "p2p_action", "nan_beacon": "nan_beacon", "qos": "data", "wep": "data",
                      "ack": "control", "cts": "control", "rts": "control"}
    assert mac.parse_frame(awdl(3)).kind == "awdl_mif" and mac.parse_frame(awdl(5)).kind == "awdl_action"
    assert mac.parse_frame(probe_req(p2p=False)).kind == "probe_request"
    a = mac.parse_frame(awdl())
    assert a.header.bssid == mac.AWDL_BSSID and a.body["awdl_version"] == 0x10 and a.body["payload_start"] == 16
    n = mac.parse_frame(nan_sdf())
    assert n.header.addr1 == mac.NAN_SDF_DESTINATION and n.body["oui"] == "50:6F:9A" and n.body["oui_type"] == 0x13
    p = mac.parse_frame(probe_req())
    assert p.body["elements"]["ssid"]["hidden"] and p.body["elements"]["has_p2p"]
    assert p.header.sa == "02:a1:b2:c3:d4:e5"


def test_data_and_security_headers():
    f = mac.parse_frame(qos_data_4addr_ccmp())
    h = f.header
    assert f.status == Status.OK and h.is_qos_data and h.protected and h.order
    assert h.header_len == 36 and h.addr4 == "10:20:30:40:50:60" and h.sa == h.addr4 and h.da == h.addr3
    assert h.n_addresses == 4 and mac.parse_frame(wep_data()).header.n_addresses == 3
    assert (h.tid, h.eosp, h.ack_policy, h.amsdu_present) == (6, False, 0, True)
    assert h.ht_ctl == 0xDEADBEEF and (h.seq_num, h.frag_num) == (77, 3)
    s = f.security
    assert s["ext_iv"] and s["key_id"] == 1 and s["pn"] == 0x0102_0304 and s["header_len"] == 8
    w = mac.parse_frame(wep_data())
    assert w.status == Status.OK and not w.security["ext_iv"] and w.security["key_id"] == 2
    assert w.security["iv"] == 0x123456 and w.security["header_len"] == 4
    assert w.header.da == w.header.addr3 and w.header.sa == w.header.addr2      # To DS only


def test_control_frames():
    a = mac.parse_frame(ack()).header
    assert (a.header_len, a.addr1, a.addr2, a.length) == (10, "02:a1:b2:c3:d4:e5", None, 14)
    assert a.subtype_name == "ack" and a.status == Status.OK and a.n_addresses == 1
    c = mac.parse_frame(cts()).header
    assert c.subtype_name == "cts" and c.length == 14 and c.duration_id == 100
    r = mac.parse_frame(rts()).header
    assert r.n_addresses == 2 and mac.parse_frame(beacon()).header.n_addresses == 3
    assert r.subtype_name == "rts" and r.length == 20 and r.ta == "02:a1:b2:c3:d4:e5" and r.ra == "f0:9f:c2:11:22:33"


def test_protected_mgmt_unsupported_and_bad_version():
    deauth = with_fcs(mgmt_header(12, STA, BSSID, BSSID, flags=0x4000) + bytes([0x55, 0x01, 0, 0x60, 0, 0, 0, 0])
                      + bytes(10))
    f = mac.parse_frame(deauth)
    assert f.kind == "mgmt_protected" and f.security["pn"] == 0x0155 and f.body == {}
    ext = with_fcs(struct.pack("<H", 0x000C) + bytes(20))
    assert mac.parse_frame(ext).status == Status.UNSUPPORTED
    bad = with_fcs(struct.pack("<H", 0x0081) + bytes(30))
    g = mac.parse_frame(bad)
    assert g.status == Status.BAD_VERSION and g.kind == "invalid"
    auth = mac.parse_frame(with_fcs(mgmt_header(11, BSSID, STA, BSSID) + struct.pack("<HHH", 3, 1, 0) + bytes(4)))
    assert auth.body["auth_alg_name"] == "sae" and auth.body["auth_transaction"] == 1
    da = mac.parse_frame(with_fcs(mgmt_header(10, STA, BSSID, BSSID) + struct.pack("<H", 8)))
    assert da.body["reason_code"] == 8 and da.kind == "mgmt_other"


def test_bad_fcs_still_parses_body():
    f = bytearray(beacon())
    f[-1] ^= 0xFF
    p = mac.parse_frame(bytes(f))
    assert p.status == Status.BAD_FCS and p.header.fcs_ok is False
    assert p.body["elements"]["ssid"]["text"] == "lab-net"
    q = mac.parse_frame(bytes(f), check_fcs=False)
    assert q.status == Status.OK and q.header.fcs_ok is None


@pytest.mark.parametrize("name", sorted(VALID))
def test_every_truncation_is_an_error_without_exceptions(name):
    full = VALID[name]()
    assert mac.parse_frame(full).status == Status.OK
    for n in range(len(full)):
        cut = full[:n]
        p = mac.parse_frame(cut)                                     # must not raise
        assert p.status != Status.OK, (name, n)
        mac.parse_frame(cut, has_fcs=False)                          # must not raise either
        mac.parse_mac_header(np.frombuffer(cut, np.uint8))
    # without an FCS, cutting the elements mid-way is reported by the element walk
    body_ies = mac.parse_frame(full[:-4], has_fcs=False)
    assert body_ies.status == Status.OK


def test_element_walk_truncation():
    buf = BEACON_IES
    els, st = ies.walk_elements(buf)
    assert st == ies.STATUS_OK and len(els) == 15
    bounds = {0}
    for e in els:
        bounds.add(e.offset + e.length)
    for n in range(len(buf)):
        out, st = ies.walk_elements(buf[:n])
        assert st == (ies.STATUS_OK if n in bounds else ies.STATUS_TRUNCATED), n
        assert all(e.offset + e.length <= n for e in out)
        ies.parse_elements(buf[:n])                                  # never raises
    # an RSN element whose AKM count runs past its end
    short_rsn = struct.pack("<H", 1) + bytes.fromhex("000fac04") + struct.pack("<H", 1) + bytes.fromhex("000fac04") \
        + struct.pack("<H", 5) + bytes.fromhex("000fac02")
    r = ies.parse_rsn(short_rsn)
    assert not r["ok"] and r["truncated"]
    for n in range(len(RSN)):
        ies.parse_rsn(RSN[:n])
    for fn in (ies.parse_ht_cap, ies.parse_ht_op, ies.parse_vht_cap, ies.parse_vht_op, ies.parse_he_op,
               ies.parse_tim, ies.parse_country, ies.parse_vendor):
        assert fn(b"")["ok"] is False


@pytest.mark.gpu
def test_gpu_fcs_batch(cp):
    frames = RNG.integers(0, 256, size=(64, 200), dtype=np.uint8)
    good = np.stack([np.frombuffer(with_fcs(f.tobytes()), np.uint8) for f in frames])
    good[::3, 7] ^= 1
    ref = mac.fcs_ok_batch(good)
    out = mac.fcs_ok_batch(cp.asarray(good))
    np.testing.assert_array_equal(cp.asnumpy(out), ref)
    np.testing.assert_array_equal(cp.asnumpy(mac.crc32_batch(cp.asarray(frames))), mac.crc32_batch(frames))
    assert mac.parse_frame(cp.asarray(np.frombuffer(beacon(), np.uint8))).kind == "beacon"
