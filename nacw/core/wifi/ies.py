"""802.11 information elements (management frame bodies): a bounds-checked element walk and parsers for the elements
that identify a network, its PHY generation, its channel and its security.

Host code on `bytes` (frames arrive from stage 3 as packed bytes). Nothing here raises on malformed input: every
parser returns a dict with `ok` (enough bytes for the fixed part) and the walk returns a status; a truncated
element stops the walk cleanly with status TRUNCATED and keeps everything before it.

Byte order: multi-octet integer fields are little-endian (802.11 convention; Linux __le16 / __le32 fields).
Suite selectors (RSN) are OUI (3 octets, in order) + suite type (1 octet), written 'xx-xx-xx:type'.

Constants and sources (Linux include/linux/ieee80211.h, ieee80211-ht.h, -vht.h, -he.h, downloaded 2026-12-19):
  * element IDs SSID 0, Supported Rates 1, DS Parameter Set 3, TIM 5, Country 7, BSS Load 11, ERP 42,
    HT Capabilities 45, RSN 48, Extended Supported Rates 50, HT Operation 61, Multiple BSSID 71, MMIE 76,
    Extended Capabilities 127, VHT Capabilities 191, VHT Operation 192, Reduced Neighbor Report 201,
    Vendor Specific 221, RSNX 244, Extension 255; extension IDs HE Capabilities 35, HE Operation 36,
    EHT Operation 106, Multi-Link 107, EHT Capabilities 108 (enum ieee80211_eid / ieee80211_eid_ext; the catalog's
    common_layers.wifi_mac list agrees).
  * cipher suites 00-0F-AC:0..13 and AKM suites 00-0F-AC:1..20, WFA:2 (DPP): names = the Linux
    WLAN_CIPHER_SUITE_* / WLAN_AKM_SUITE_* macro names (verifies the catalog's unverified CCMP-128 = 4, PSK = 2,
    SAE = 8, OWE = 18).
  * vendor OUIs: WFA 50-6F-9A with types P2P 9, NAN 0x13, DPP 0x1A; Microsoft 00-50-F2 with WPA 1, WMM 2, WPS 4,
    TPC 8 (WLAN_OUI_*). P2P type 9 verifies the catalog's unverified value.
  * Supported Rates: 500 kbit/s units in the low 7 bits, 0x80 = basic rate (opendroneid wifi.c writes 0x8C for
    "6 Mbps"); BSS membership selectors 120..127 (Linux BSS_MEMBERSHIP_SELECTOR_*).
  * TIM: DTIM count, DTIM period, bitmap control, partial virtual bitmap (struct ieee80211_tim_ie).
  * Country: 3-octet country string, then 3-octet triplets: (first channel, number of channels, max power in
    dBm, signed) or, when the first octet >= 201 (IEEE80211_COUNTRY_EXTENSION_ID), (extension id, operating
    class, coverage class) (struct ieee80211_country_ie_triplet).
  * HT Capabilities (26 octets, struct ieee80211_ht_cap): cap info LE16 (LDPC 0x0001, 20/40 0x0002, SGI-20 0x0020,
    SGI-40 0x0040), A-MPDU params, MCS set (rx_mask[10], rx_highest LE16 & 0x3FF, tx_params, 3 reserved),
    extended caps LE16, TxBF LE32, ASEL. HT Operation (22 octets): primary channel, ht_param (secondary channel
    offset & 0x03: 1 above, 3 below; STA channel width 0x04), operation mode LE16, STBC param LE16, basic MCS[16].
  * VHT Capabilities (12 octets): cap info LE32 (max MPDU & 0x3, supported channel width set (& 0xC) >> 2),
    rx_mcs_map, rx_highest, tx_mcs_map, tx_highest (LE16; 2 bits per stream, 3 = not supported).
    VHT Operation (5 octets): channel width (0 use HT, 1 80, 2 160, 3 80+80), centre segment 0, 1, basic MCS LE16.
  * HE Operation (ext 36): he_oper_params LE32 = 3 octets of parameters + BSS Color Information; BSS color
    (>> 24) & 0x3F, partial BSS color 0x40000000, BSS color disabled 0x80000000, VHT operation info present
    0x4000, co-hosted BSS 0x8000, 6 GHz operation info present 0x20000; HE-MCS/NSS set LE16.
"""
from __future__ import annotations

from typing import NamedTuple

STATUS_OK = "ok"
STATUS_TRUNCATED = "truncated"

EID_SSID, EID_SUPP_RATES, EID_DS_PARAMS, EID_TIM, EID_COUNTRY = 0, 1, 3, 5, 7
EID_BSS_LOAD, EID_ERP_INFO, EID_HT_CAPABILITY, EID_RSN, EID_EXT_SUPP_RATES = 11, 42, 45, 48, 50
EID_HT_OPERATION, EID_MULTIPLE_BSSID, EID_MMIE, EID_EXT_CAPABILITY = 61, 71, 76, 127
EID_VHT_CAPABILITY, EID_VHT_OPERATION, EID_REDUCED_NEIGHBOR_REPORT = 191, 192, 201
EID_VENDOR_SPECIFIC, EID_RSNX, EID_EXTENSION = 221, 244, 255
EXT_HE_CAPABILITY, EXT_HE_OPERATION, EXT_EHT_OPERATION, EXT_EHT_MULTI_LINK, EXT_EHT_CAPABILITY = 35, 36, 106, 107, 108

ELEMENT_NAMES = {
    0: "SSID", 1: "Supported Rates", 3: "DS Parameter Set", 5: "TIM", 7: "Country", 11: "BSS Load", 42: "ERP",
    45: "HT Capabilities", 48: "RSN", 50: "Extended Supported Rates", 61: "HT Operation", 71: "Multiple BSSID",
    76: "MMIE", 127: "Extended Capabilities", 191: "VHT Capabilities", 192: "VHT Operation",
    201: "Reduced Neighbor Report", 221: "Vendor Specific", 244: "RSNX", 255: "Extension",
}
EXT_ELEMENT_NAMES = {35: "HE Capabilities", 36: "HE Operation", 106: "EHT Operation", 107: "Multi-Link",
                     108: "EHT Capabilities"}

OUI_IEEE80211 = bytes((0x00, 0x0F, 0xAC))
OUI_WFA = bytes((0x50, 0x6F, 0x9A))
OUI_MICROSOFT = bytes((0x00, 0x50, 0xF2))
WFA_TYPE_P2P, WFA_TYPE_NAN, WFA_TYPE_DPP = 0x09, 0x13, 0x1A

CIPHER_SUITE_NAMES = {0: "USE_GROUP", 1: "WEP40", 2: "TKIP", 4: "CCMP", 5: "WEP104", 6: "AES_CMAC", 8: "GCMP",
                      9: "GCMP_256", 10: "CCMP_256", 11: "BIP_GMAC_128", 12: "BIP_GMAC_256", 13: "BIP_CMAC_256"}
AKM_SUITE_NAMES = {1: "8021X", 2: "PSK", 3: "FT_8021X", 4: "FT_PSK", 5: "8021X_SHA256", 6: "PSK_SHA256", 7: "TDLS",
                   8: "SAE", 9: "FT_OVER_SAE", 10: "AP_PEER_KEY", 11: "8021X_SUITE_B", 12: "8021X_SUITE_B_192",
                   13: "FT_8021X_SHA384", 14: "FILS_SHA256", 15: "FILS_SHA384", 16: "FT_FILS_SHA256",
                   17: "FT_FILS_SHA384", 18: "OWE", 19: "FT_PSK_SHA384", 20: "PSK_SHA384"}
WFA_AKM_SUITE_NAMES = {2: "WFA_DPP"}
VENDOR_NAMES = {(OUI_MICROSOFT, 1): "MICROSOFT_WPA", (OUI_MICROSOFT, 2): "MICROSOFT_WMM",
                (OUI_MICROSOFT, 4): "MICROSOFT_WPS", (OUI_MICROSOFT, 8): "MICROSOFT_TPC",
                (OUI_WFA, WFA_TYPE_P2P): "WFA_P2P", (OUI_WFA, WFA_TYPE_NAN): "WFA_NAN",
                (OUI_WFA, WFA_TYPE_DPP): "WFA_DPP"}
BSS_MEMBERSHIP_SELECTORS = {127: "HT_PHY", 126: "VHT_PHY", 125: "GLK", 124: "EPD", 123: "SAE_H2E", 122: "HE_PHY",
                            121: "EHT_PHY", 120: "UHR_PHY"}
COUNTRY_EXTENSION_ID = 201


class Element(NamedTuple):
    eid: int
    ext_id: int | None        # extension element id (eid 255 with at least one payload octet), else None
    offset: int               # offset of the payload (after the length octet; for eid 255 after the ext id)
    length: int               # payload length (for eid 255 excluding the ext id octet)
    data: bytes


def _u16(b: bytes, i: int) -> int:
    return b[i] | (b[i + 1] << 8)


def _u32(b: bytes, i: int) -> int:
    return b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24)


def oui_str(oui: bytes, sep: str = ":") -> str:
    return sep.join(f"{x:02X}" for x in oui)


def walk_elements(buf, start: int = 0, end: int | None = None):
    """Split buf[start:end] into elements. Returns (list[Element], status): STATUS_OK when the walk ends exactly
    at `end`, STATUS_TRUNCATED when an element header or body runs past it (that element is dropped)."""
    b = bytes(buf)
    end = len(b) if end is None else min(int(end), len(b))
    i = max(int(start), 0)
    out = []
    while i < end:
        if i + 2 > end:
            return out, STATUS_TRUNCATED
        eid, ln = b[i], b[i + 1]
        if i + 2 + ln > end:
            return out, STATUS_TRUNCATED
        p = i + 2
        if eid == EID_EXTENSION and ln >= 1:
            out.append(Element(eid, b[p], p + 1, ln - 1, b[p + 1: p + ln]))
        else:
            out.append(Element(eid, None, p, ln, b[p: p + ln]))
        i = p + ln
    return out, STATUS_OK


# ============================================================================================ element parsers
def parse_ssid(data: bytes) -> dict:
    """SSID: raw bytes, UTF-8 text (errors replaced), hidden (zero length or all zero octets)."""
    return {"ok": len(data) <= 32, "raw": bytes(data), "text": bytes(data).decode("utf-8", errors="replace"),
            "hidden": len(data) == 0 or not any(data)}


def parse_rates(data: bytes) -> dict:
    """Supported / Extended Supported Rates: rates_mbps, basic_mbps (rates flagged 0x80), selectors (names of BSS
    membership selectors)."""
    rates, basic, sel = [], [], []
    for x in data:
        v = x & 0x7F
        if x & 0x80 and v in BSS_MEMBERSHIP_SELECTORS:
            sel.append(BSS_MEMBERSHIP_SELECTORS[v])
            continue
        rates.append(v * 0.5)
        if x & 0x80:
            basic.append(v * 0.5)
    return {"ok": len(data) >= 1, "rates_mbps": rates, "basic_mbps": basic, "selectors": sel}


def parse_ds(data: bytes) -> dict:
    return {"ok": len(data) >= 1, "channel": data[0] if len(data) >= 1 else None}


def parse_tim(data: bytes) -> dict:
    if len(data) < 4:
        return {"ok": False}
    return {"ok": True, "dtim_count": data[0], "dtim_period": data[1], "bitmap_control": data[2],
            "partial_virtual_bitmap": bytes(data[3:])}


def parse_country(data: bytes) -> dict:
    if len(data) < 3:
        return {"ok": False}
    out = {"ok": True, "country": bytes(data[:2]).decode("ascii", errors="replace"), "environment": data[2],
           "subbands": [], "operating": []}
    i = 3
    while i + 3 <= len(data):
        a, b_, c = data[i], data[i + 1], data[i + 2]
        if a >= COUNTRY_EXTENSION_ID:
            out["operating"].append({"extension_id": a, "operating_class": b_, "coverage_class": c})
        else:
            out["subbands"].append({"first_channel": a, "num_channels": b_, "max_power_dbm": c - 256 if c > 127 else c})
        i += 3
    return out


def _suite(b: bytes, i: int) -> dict:
    oui, t = bytes(b[i: i + 3]), b[i + 3]
    return {"oui": oui_str(oui, "-"), "type": t, "oui_bytes": oui}


def _named(s: dict, table: dict, wfa_table: dict | None = None) -> dict:
    name = None
    if s["oui_bytes"] == OUI_IEEE80211:
        name = table.get(s["type"])
    elif wfa_table is not None and s["oui_bytes"] == OUI_WFA:
        name = wfa_table.get(s["type"])
    s["name"] = name
    return s


def parse_rsn(data: bytes) -> dict:
    """RSN element: version, group_cipher, pairwise (list), akm (list), capabilities, pmkid_count,
    group_mgmt_cipher; each suite {oui, type, name}. Optional trailing fields may be absent (None).
    `ok` False (and `truncated` True) when a list count runs past the element."""
    out = {"ok": False, "truncated": False, "version": None, "group_cipher": None, "pairwise": [], "akm": [],
           "capabilities": None, "pmkid_count": None, "group_mgmt_cipher": None}
    n = len(data)
    if n < 2:
        return out
    out["version"] = _u16(data, 0)
    out["ok"] = True
    i = 2
    if i + 4 > n:
        return out
    out["group_cipher"] = _named(_suite(data, i), CIPHER_SUITE_NAMES)
    i += 4
    for key, table, wfa in (("pairwise", CIPHER_SUITE_NAMES, None), ("akm", AKM_SUITE_NAMES, WFA_AKM_SUITE_NAMES)):
        if i + 2 > n:
            return out
        cnt = _u16(data, i)
        i += 2
        if i + 4 * cnt > n:
            out["ok"], out["truncated"] = False, True
            return out
        out[key] = [_named(_suite(data, i + 4 * k), table, wfa) for k in range(cnt)]
        i += 4 * cnt
    if i + 2 > n:
        return out
    out["capabilities"] = _u16(data, i)
    i += 2
    if i + 2 > n:
        return out
    cnt = _u16(data, i)
    i += 2
    if i + 16 * cnt > n:
        out["ok"], out["truncated"] = False, True
        return out
    out["pmkid_count"] = cnt
    i += 16 * cnt
    if i + 4 <= n:
        out["group_mgmt_cipher"] = _named(_suite(data, i), CIPHER_SUITE_NAMES)
    return out


def parse_ht_cap(data: bytes) -> dict:
    if len(data) < 26:
        return {"ok": False}
    cap = _u16(data, 0)
    rx_mask = bytes(data[3:13])
    return {"ok": True, "cap_info": cap, "ldpc": bool(cap & 0x0001), "width_20_40": bool(cap & 0x0002),
            "sgi_20": bool(cap & 0x0020), "sgi_40": bool(cap & 0x0040), "ampdu_params": data[2],
            "rx_mcs_mask": rx_mask, "n_rx_streams": sum(1 for x in rx_mask[:4] if x),
            "rx_highest_mbps": _u16(data, 13) & 0x3FF, "tx_params": data[15],
            "extended_cap": _u16(data, 19), "txbf_cap": _u32(data, 21), "asel_cap": data[25]}


def parse_ht_op(data: bytes) -> dict:
    if len(data) < 22:
        return {"ok": False}
    p = data[1]
    off = p & 0x03
    return {"ok": True, "primary_channel": data[0], "ht_param": p,
            "secondary_offset": {0: 0, 1: +1, 3: -1}.get(off, 0), "secondary_offset_code": off,
            "sta_channel_width_any": bool(p & 0x04), "operation_mode": _u16(data, 2), "stbc_param": _u16(data, 4),
            "basic_mcs_set": bytes(data[6:22])}


def _mcs_map_streams(m: int) -> int:
    return sum(1 for s in range(8) if ((m >> (2 * s)) & 3) != 3)


def parse_vht_cap(data: bytes) -> dict:
    if len(data) < 12:
        return {"ok": False}
    cap = _u32(data, 0)
    rx_map, tx_map = _u16(data, 4), _u16(data, 8)
    return {"ok": True, "cap_info": cap, "max_mpdu_code": cap & 0x3, "supported_channel_width_set": (cap & 0xC) >> 2,
            "rx_mcs_map": rx_map, "rx_highest": _u16(data, 6), "tx_mcs_map": tx_map, "tx_highest": _u16(data, 10),
            "n_rx_streams": _mcs_map_streams(rx_map), "n_tx_streams": _mcs_map_streams(tx_map)}


VHT_CHANWIDTH_NAMES = {0: "USE_HT", 1: "80MHZ", 2: "160MHZ", 3: "80P80MHZ"}


def parse_vht_op(data: bytes) -> dict:
    if len(data) < 5:
        return {"ok": False}
    return {"ok": True, "channel_width": data[0], "channel_width_name": VHT_CHANWIDTH_NAMES.get(data[0]),
            "center_seg0": data[1], "center_seg1": data[2], "basic_mcs_set": _u16(data, 3)}


def parse_he_op(data: bytes) -> dict:
    """HE Operation payload (after the extension id): BSS color and flags from he_oper_params."""
    if len(data) < 6:
        return {"ok": False}
    p = _u32(data, 0)
    return {"ok": True, "he_oper_params": p, "bss_color": (p >> 24) & 0x3F,
            "partial_bss_color": bool(p & 0x40000000), "bss_color_disabled": bool(p & 0x80000000),
            "vht_oper_info_present": bool(p & 0x4000), "co_hosted_bss": bool(p & 0x8000),
            "six_ghz_op_info_present": bool(p & 0x20000), "he_mcs_nss_set": _u16(data, 4),
            "optional": bytes(data[6:])}


def parse_vendor(data: bytes) -> dict:
    """Vendor Specific: oui ('XX:XX:XX'), oui_type (first octet after the OUI, or None), name (VENDOR_NAMES)."""
    if len(data) < 3:
        return {"ok": False, "oui": None, "oui_type": None, "name": None, "data": bytes(data)}
    oui = bytes(data[:3])
    t = data[3] if len(data) >= 4 else None
    return {"ok": True, "oui": oui_str(oui), "oui_bytes": oui, "oui_type": t, "name": VENDOR_NAMES.get((oui, t)),
            "data": bytes(data[4:])}


# ============================================================================================ summary
def parse_elements(buf, start: int = 0, end: int | None = None) -> dict:
    """Walk and parse every known element of buf[start:end]. Returns a dict:
      status (STATUS_OK / STATUS_TRUNCATED), elements [(eid, ext_id, length)], ssid (parse_ssid dict or None),
      rates (Supported + Extended merged: rates_mbps, basic_mbps, selectors), channel (DS), tim, country, rsn,
      ht_cap, ht_op, vht_cap, vht_op, he_op (dict or None), he_cap_raw, eht_cap_raw, eht_op_raw, multi_link_raw
      (bytes or None), vendor (list of parse_vendor dicts), and flags has_p2p, has_nan, has_wpa1, has_ht, has_vht,
      has_he, has_eht. The first instance of a repeated element wins (vendor elements are all kept)."""
    els, status = walk_elements(buf, start, end)
    out = {"status": status, "elements": [(e.eid, e.ext_id, e.length) for e in els], "ssid": None, "rates": None,
           "channel": None, "tim": None, "country": None, "rsn": None, "ht_cap": None, "ht_op": None,
           "vht_cap": None, "vht_op": None, "he_op": None, "he_cap_raw": None, "eht_cap_raw": None,
           "eht_op_raw": None, "multi_link_raw": None, "vendor": []}
    rates = {"ok": True, "rates_mbps": [], "basic_mbps": [], "selectors": []}
    seen_rates = False
    simple = {EID_SSID: ("ssid", parse_ssid), EID_TIM: ("tim", parse_tim), EID_COUNTRY: ("country", parse_country),
              EID_RSN: ("rsn", parse_rsn), EID_HT_CAPABILITY: ("ht_cap", parse_ht_cap),
              EID_HT_OPERATION: ("ht_op", parse_ht_op), EID_VHT_CAPABILITY: ("vht_cap", parse_vht_cap),
              EID_VHT_OPERATION: ("vht_op", parse_vht_op)}
    for e in els:
        if e.eid in simple:
            key, fn = simple[e.eid]
            if out[key] is None:
                out[key] = fn(e.data)
        elif e.eid in (EID_SUPP_RATES, EID_EXT_SUPP_RATES):
            r = parse_rates(e.data)
            seen_rates = True
            for k in ("rates_mbps", "basic_mbps", "selectors"):
                rates[k] += r[k]
        elif e.eid == EID_DS_PARAMS:
            if out["channel"] is None:
                out["channel"] = parse_ds(e.data)["channel"]
        elif e.eid == EID_VENDOR_SPECIFIC:
            out["vendor"].append(parse_vendor(e.data))
        elif e.eid == EID_EXTENSION and e.ext_id is not None:
            if e.ext_id == EXT_HE_OPERATION and out["he_op"] is None:
                out["he_op"] = parse_he_op(e.data)
            elif e.ext_id == EXT_HE_CAPABILITY and out["he_cap_raw"] is None:
                out["he_cap_raw"] = e.data
            elif e.ext_id == EXT_EHT_CAPABILITY and out["eht_cap_raw"] is None:
                out["eht_cap_raw"] = e.data
            elif e.ext_id == EXT_EHT_OPERATION and out["eht_op_raw"] is None:
                out["eht_op_raw"] = e.data
            elif e.ext_id == EXT_EHT_MULTI_LINK and out["multi_link_raw"] is None:
                out["multi_link_raw"] = e.data
    if seen_rates:
        out["rates"] = rates
    names = {v["name"] for v in out["vendor"]}
    out["has_p2p"] = "WFA_P2P" in names
    out["has_nan"] = "WFA_NAN" in names
    out["has_wpa1"] = "MICROSOFT_WPA" in names
    out["has_ht"] = out["ht_cap"] is not None or out["ht_op"] is not None
    out["has_vht"] = out["vht_cap"] is not None or out["vht_op"] is not None
    out["has_he"] = out["he_cap_raw"] is not None or out["he_op"] is not None
    out["has_eht"] = out["eht_cap_raw"] is not None or out["eht_op_raw"] is not None
    return out


def build_element(eid: int, payload: bytes, ext_id: int | None = None) -> bytes:
    """Element bytes (for tests and synthesis): id, length, [ext id,] payload. Raises if longer than 255."""
    body = (bytes((ext_id,)) if ext_id is not None else b"") + bytes(payload)
    if len(body) > 255:
        raise ValueError("an element payload is at most 255 octets")
    return bytes((eid, len(body))) + body


__all__ = ["Element", "STATUS_OK", "STATUS_TRUNCATED", "ELEMENT_NAMES", "EXT_ELEMENT_NAMES", "CIPHER_SUITE_NAMES",
           "AKM_SUITE_NAMES", "VENDOR_NAMES", "OUI_WFA", "OUI_MICROSOFT", "OUI_IEEE80211", "WFA_TYPE_P2P",
           "WFA_TYPE_NAN", "walk_elements", "parse_elements", "parse_ssid", "parse_rates", "parse_ds", "parse_tim",
           "parse_country", "parse_rsn", "parse_ht_cap", "parse_ht_op", "parse_vht_cap", "parse_vht_op",
           "parse_he_op", "parse_vendor", "build_element", "oui_str"]
