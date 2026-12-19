"""802.11 MAC frames: header parsing, FCS (CRC-32), the clear security header of protected frames, management
bodies, and a classifier for beacons, probes, AWDL, NAN and Wi-Fi Direct (P2P) frames.

Host code on packed bytes (an MPDU as stage 3 delivers it: header + body [+ FCS]), plus one batched device path
(`fcs_ok_batch`, `crc32_batch`) for many equal-length frames through `nacw.core.fec.gf2`.

Never raises on malformed input and never reads past the end: every parse returns a status (Status.OK,
TRUNCATED, BAD_VERSION, UNSUPPORTED, BAD_FCS) and fills only the fields that are present.

Byte / bit order: multi-octet fields are little-endian (Frame Control, Duration/ID, Sequence Control, QoS and HT
Control, FCS, beacon fixed fields). Frame Control bit b0 is the LSB of the first octet. MAC addresses are
returned as 'aa:bb:cc:dd:ee:ff' in transmission order. The FCS is the CRC-32 of the preceding octets, stored
LSB-octet first.

Constants and sources:
  * Frame Control masks (version 0x0003, type 0x000C, subtype 0x00F0, To DS 0x0100, From DS 0x0200, More Frag
    0x0400, Retry 0x0800, Power Mgmt 0x1000, More Data 0x2000, Protected 0x4000, +HTC/Order 0x8000), subtype
    values, QoS Control (TID 0x000F, EOSP 0x0010, ack policy 0x0060, A-MSDU present 0x0080), header lengths
    (24 + 6 for 4 addresses + 2 QoS + 4 HT Control when Order is set on QoS data or management frames; control
    frames 10 octets for ACK and CTS, 16 for the others; extension frames unsupported), SA / DA selection
    (ieee80211_get_SA / _DA), management body layouts (struct ieee80211_mgmt: beacon / probe response timestamp
    LE64, beacon interval LE16 (TU), capability LE16; auth algorithm / transaction / status; reason codes; assoc /
    reassoc request and response), Privacy = capability bit 4 (WLAN_CAPABILITY_PRIVACY: verifies the catalog's
    unverified b4), action categories public 4 and vendor specific 127, public action vendor specific 9: Linux
    include/linux/ieee80211.h and net/wireless/util.c ieee80211_hdrlen (downloaded 2026-12-19).
  * Security header (catalog common_layers.wifi_mac.encryption_indicator; layout confirmed by Linux
    net/mac80211/wpa.c ccmp_pn2hdr / ccmp_hdr2pn and wep.c): with Ext IV (0x20 in octet 3) the 8-octet
    CCMP / GCMP header PN0 PN1 reserved KeyID-octet PN2 PN3 PN4 PN5, PN = PN0 + 2^8 PN1 + ... + 2^40 PN5, key id =
    octet 3 >> 6; without Ext IV the 4-octet WEP IV (3 IV octets, Linux writes them most significant first) +
    KeyID octet. TKIP also sets Ext IV but orders its TSC differently (TSC1, WEPSeed, TSC0, ...): the cipher is
    known only from the BSS's RSN element, so `pn` is the CCMP/GCMP reading and `raw` is given.
  * FCS: CRC-32 IEEE 802.3 (poly 0x04C11DB7, init 0xFFFFFFFF, reflected in and out, xorout 0xFFFFFFFF); check
    value CRC-32("123456789") = 0xCBF43926 (test), table and gf2 paths compared in the tests.
  * AWDL (catalog wifi_awdl_apple, from seemoo-lab/owl src/frame.h struct awdl_action): action category 127,
    OUI 00:17:F2, type 8, then version, subtype (0 PSF, 3 MIF), reserved, phy_tx (4), target_tx (4), TLVs;
    BSSID 00:25:00:FF:94:73.
  * NAN (catalog wifi_direct_nan, from opendroneid-core-c wifi.c): SDF = public action (category 4) with action
    code 9 (vendor specific), OUI 50:6F:9A, OUI type 0x13; destination 51:6F:9A:01:00:00; NAN beacons carry a
    vendor element with the same OUI / type. Wi-Fi Direct (P2P): WFA OUI type 9 (Linux WLAN_OUI_TYPE_WFA_P2P).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache

import numpy as np

from nacw.core.backend import to_host, xp_of
from nacw.core.fec import gf2

from . import ies


class Status(IntEnum):
    OK = 0
    TRUNCATED = 1           # shorter than its header (or FCS) says it must be
    BAD_VERSION = 2         # protocol version != 0
    UNSUPPORTED = 3         # extension-type frames (DMG / S1G beacons)
    BAD_FCS = 4             # complete, but the CRC-32 does not match


FC_VERSION, FC_FTYPE, FC_STYPE = 0x0003, 0x000C, 0x00F0
FC_TODS, FC_FROMDS, FC_MOREFRAGS, FC_RETRY = 0x0100, 0x0200, 0x0400, 0x0800
FC_PM, FC_MOREDATA, FC_PROTECTED, FC_ORDER = 0x1000, 0x2000, 0x4000, 0x8000
TYPE_MGMT, TYPE_CTRL, TYPE_DATA, TYPE_EXT = 0, 1, 2, 3
TYPE_NAMES = {0: "mgmt", 1: "ctrl", 2: "data", 3: "ext"}

# subtypes (IEEE80211_STYPE_* >> 4)
ST_ASSOC_REQ, ST_ASSOC_RESP, ST_REASSOC_REQ, ST_REASSOC_RESP = 0, 1, 2, 3
ST_PROBE_REQ, ST_PROBE_RESP, ST_BEACON, ST_ATIM = 4, 5, 8, 9
ST_DISASSOC, ST_AUTH, ST_DEAUTH, ST_ACTION = 10, 11, 12, 13
ST_TRIGGER, ST_CTL_EXT, ST_BACK_REQ, ST_BACK, ST_PSPOLL = 2, 6, 8, 9, 10
ST_RTS, ST_CTS, ST_ACK, ST_CFEND, ST_CFENDACK = 11, 12, 13, 14, 15
MGMT_SUBTYPE_NAMES = {0: "assoc_req", 1: "assoc_resp", 2: "reassoc_req", 3: "reassoc_resp", 4: "probe_req",
                      5: "probe_resp", 8: "beacon", 9: "atim", 10: "disassoc", 11: "auth", 12: "deauth",
                      13: "action"}
CTRL_SUBTYPE_NAMES = {2: "trigger", 6: "ctl_ext", 8: "block_ack_req", 9: "block_ack", 10: "ps_poll", 11: "rts",
                      12: "cts", 13: "ack", 14: "cf_end", 15: "cf_end_ack"}

QOS_TID_MASK, QOS_EOSP, QOS_ACK_POLICY_MASK, QOS_AMSDU_PRESENT = 0x000F, 0x0010, 0x0060, 0x0080
CAP_ESS, CAP_IBSS, CAP_PRIVACY = 0x0001, 0x0002, 0x0010
AUTH_ALG_NAMES = {0: "open", 1: "shared_key", 2: "ft", 3: "sae"}

CATEGORY_PUBLIC, CATEGORY_VENDOR_SPECIFIC = 4, 127
PUBLIC_ACTION_VENDOR_SPECIFIC = 9
AWDL_OUI = bytes((0x00, 0x17, 0xF2))
AWDL_TYPE = 8
AWDL_SUBTYPE_PSF, AWDL_SUBTYPE_MIF = 0, 3
AWDL_BSSID = "00:25:00:ff:94:73"
NAN_SDF_DESTINATION = "51:6f:9a:01:00:00"

EXT_IV = 0x20

CRC32_POLY = 0x04C11DB7
CRC32_CHECK = 0xCBF43926          # CRC-32("123456789"), the published check value


# ============================================================================================ CRC-32 / FCS
def _reflect(v: int, width: int) -> int:
    out = 0
    for _ in range(width):
        out = (out << 1) | (v & 1)
        v >>= 1
    return out


@lru_cache(maxsize=1)
def _crc32_table() -> tuple:
    rpoly = _reflect(CRC32_POLY, 32)                  # 0xEDB88320
    tab = []
    for n in range(256):
        c = n
        for _ in range(8):
            c = (c >> 1) ^ rpoly if c & 1 else c >> 1
        tab.append(c)
    return tuple(tab)


def _as_bytes(frame) -> bytes:
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    return np.asarray(to_host(frame), dtype=np.uint8).tobytes()


def crc32_ieee(data) -> int:
    """CRC-32 (IEEE 802.3, reflected, init / xorout 0xFFFFFFFF) of host bytes: table-driven."""
    tab = _crc32_table()
    c = 0xFFFFFFFF
    for x in _as_bytes(data):
        c = (c >> 8) ^ tab[(c ^ x) & 0xFF]
    return c ^ 0xFFFFFFFF


def fcs_ok(frame) -> bool:
    """True when the last 4 octets of `frame` are the CRC-32 of the rest (LSB octet first)."""
    b = _as_bytes(frame)
    if len(b) < 4:
        return False
    return crc32_ieee(b[:-4]) == int.from_bytes(b[-4:], "little")


def crc32_batch(data):
    """CRC-32 of every row of (..., L) uint8 octets, on NumPy or CuPy: (...) uint64. One GF(2) matrix product
    (nacw.core.fec.gf2) for the whole batch of equal-length frames."""
    bits = gf2.unpack_bits(data)
    return gf2.crc_value(bits, CRC32_POLY, 32, init=0xFFFFFFFF, xorout=0xFFFFFFFF, refin=True, refout=True)


def fcs_ok_batch(frames):
    """(..., L) uint8 frames with their FCS in the last 4 octets -> (...) bool, on the device of `frames`."""
    xp = xp_of(frames)
    if frames.shape[-1] < 5:
        raise ValueError("frames need at least one octet plus the 4-octet FCS")
    crc = crc32_batch(frames[..., :-4])
    f = frames[..., -4:].astype(xp.uint64)
    sh = xp.asarray(np.array([0, 8, 16, 24], dtype=np.uint64))
    want = (f << sh).sum(axis=-1, dtype=xp.uint64)
    return crc == want


# ============================================================================================ header
def mac_str(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


@dataclass
class MacHeader:
    status: Status
    length: int                          # octets in the frame as given
    fc: int | None = None
    version: int | None = None
    ftype: int | None = None
    subtype: int | None = None
    to_ds: bool = False
    from_ds: bool = False
    more_frag: bool = False
    retry: bool = False
    pwr_mgmt: bool = False
    more_data: bool = False
    protected: bool = False
    order: bool = False
    duration_id: int | None = None
    addr1: str | None = None
    addr2: str | None = None
    addr3: str | None = None
    addr4: str | None = None
    seq_ctl: int | None = None
    seq_num: int | None = None
    frag_num: int | None = None
    qos_ctl: int | None = None
    tid: int | None = None
    eosp: bool | None = None
    ack_policy: int | None = None
    amsdu_present: bool | None = None
    ht_ctl: int | None = None
    header_len: int = 0                  # expected header length from Frame Control (0 if unknown)
    body_start: int = 0
    body_end: int = 0                    # exclusive; excludes the FCS
    fcs: int | None = None
    fcs_ok: bool | None = None

    @property
    def type_name(self) -> str | None:
        return TYPE_NAMES.get(self.ftype) if self.ftype is not None else None

    @property
    def subtype_name(self) -> str | None:
        if self.ftype == TYPE_MGMT:
            return MGMT_SUBTYPE_NAMES.get(self.subtype)
        if self.ftype == TYPE_CTRL:
            return CTRL_SUBTYPE_NAMES.get(self.subtype)
        if self.ftype == TYPE_DATA and self.subtype is not None:
            return "qos_data" if self.subtype & 0x8 else "data"
        return None

    @property
    def is_qos_data(self) -> bool:
        return self.ftype == TYPE_DATA and self.subtype is not None and bool(self.subtype & 0x8)

    @property
    def n_addresses(self) -> int:
        """Address fields the header carries: ACK / CTS 1, other control frames 2, management 3, data 3, or 4
        when To DS and From DS are both set; 0 for extension frames or an unknown type."""
        if self.ftype == TYPE_CTRL:
            return 1 if self.header_len == 10 else 2
        if self.ftype == TYPE_MGMT:
            return 3
        if self.ftype == TYPE_DATA:
            return 4 if self.to_ds and self.from_ds else 3
        return 0

    @property
    def sa(self) -> str | None:
        """Source address (Linux ieee80211_get_SA): A4 with 4 addresses, A3 when From DS, else A2."""
        if self.ftype not in (TYPE_MGMT, TYPE_DATA):
            return None
        if self.to_ds and self.from_ds:
            return self.addr4
        return self.addr3 if self.from_ds else self.addr2

    @property
    def da(self) -> str | None:
        """Destination address (Linux ieee80211_get_DA): A3 when To DS, else A1."""
        if self.ftype not in (TYPE_MGMT, TYPE_DATA):
            return None
        return self.addr3 if self.to_ds else self.addr1

    @property
    def bssid(self) -> str | None:
        """BSSID of a management frame (struct ieee80211_mgmt: A3)."""
        return self.addr3 if self.ftype == TYPE_MGMT else None

    @property
    def ta(self) -> str | None:
        return self.addr2

    @property
    def ra(self) -> str | None:
        return self.addr1


def _header_len(fc: int) -> int:
    """Linux net/wireless/util.c ieee80211_hdrlen()."""
    ftype = (fc & FC_FTYPE) >> 2
    if ftype == TYPE_EXT:
        return 4
    if ftype == TYPE_DATA:
        n = 30 if (fc & FC_TODS) and (fc & FC_FROMDS) else 24
        if fc & 0x0080:                              # QoS data subtypes
            n += 2
            if fc & FC_ORDER:
                n += 4
        return n
    if ftype == TYPE_MGMT:
        return 24 + (4 if fc & FC_ORDER else 0)
    return 10 if (fc & 0x00E0) == 0x00C0 else 16     # control: ACK and CTS 10, all others 16


def parse_mac_header(frame, has_fcs: bool = True, check_fcs: bool = True) -> MacHeader:
    """Parse the MAC header of one MPDU (bytes, bytearray, memoryview or a 1-D uint8 array). Fields that do not
    fit in the frame stay None. `has_fcs`: the last 4 octets are the FCS (checked when `check_fcs`)."""
    b = _as_bytes(frame)
    n = len(b)
    h = MacHeader(status=Status.OK, length=n)
    if n < 2:
        h.status = Status.TRUNCATED
        return h
    fc = b[0] | (b[1] << 8)
    h.fc = fc
    h.version = fc & FC_VERSION
    h.ftype = (fc & FC_FTYPE) >> 2
    h.subtype = (fc & FC_STYPE) >> 4
    h.to_ds, h.from_ds = bool(fc & FC_TODS), bool(fc & FC_FROMDS)
    h.more_frag, h.retry = bool(fc & FC_MOREFRAGS), bool(fc & FC_RETRY)
    h.pwr_mgmt, h.more_data = bool(fc & FC_PM), bool(fc & FC_MOREDATA)
    h.protected, h.order = bool(fc & FC_PROTECTED), bool(fc & FC_ORDER)
    hl = _header_len(fc)
    h.header_len = hl
    if n >= 4:
        h.duration_id = b[2] | (b[3] << 8)
    if h.ftype == TYPE_EXT:
        h.status = Status.UNSUPPORTED
    elif h.version != 0:
        h.status = Status.BAD_VERSION
    if h.ftype != TYPE_EXT:
        n_addr = 1 if h.ftype == TYPE_CTRL and hl == 10 else (2 if h.ftype == TYPE_CTRL else 3)
        for k in range(n_addr):
            o = 4 + 6 * k
            if o + 6 <= n:
                setattr(h, f"addr{k + 1}", mac_str(b[o: o + 6]))
        if h.ftype in (TYPE_MGMT, TYPE_DATA):
            if n >= 24:
                sc = b[22] | (b[23] << 8)
                h.seq_ctl, h.frag_num, h.seq_num = sc, sc & 0x000F, (sc & 0xFFF0) >> 4
            o = 24
            if h.ftype == TYPE_DATA and h.to_ds and h.from_ds:
                if o + 6 <= n:
                    h.addr4 = mac_str(b[o: o + 6])
                o += 6
            if h.is_qos_data:
                if o + 2 <= n:
                    q = b[o] | (b[o + 1] << 8)
                    h.qos_ctl, h.tid, h.eosp = q, q & QOS_TID_MASK, bool(q & QOS_EOSP)
                    h.ack_policy, h.amsdu_present = (q & QOS_ACK_POLICY_MASK) >> 5, bool(q & QOS_AMSDU_PRESENT)
                o += 2
            if hl - o == 4 and o + 4 <= n:
                h.ht_ctl = b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)
    need = hl + (4 if has_fcs else 0)
    if n < need:
        if h.status == Status.OK:
            h.status = Status.TRUNCATED
        h.body_start = h.body_end = min(hl, n)
        return h
    h.body_start, h.body_end = hl, n - (4 if has_fcs else 0)
    if has_fcs:
        h.fcs = int.from_bytes(b[-4:], "little")
        if check_fcs:
            h.fcs_ok = crc32_ieee(b[:-4]) == h.fcs
            if not h.fcs_ok and h.status == Status.OK:
                h.status = Status.BAD_FCS
    return h


# ============================================================================================ security header
def parse_security_header(body) -> dict:
    """The clear security header at the start of a protected frame body. Returns {status, ext_iv, key_id,
    header_len (8 with Ext IV, else 4), pn (48-bit CCMP/GCMP packet number, Ext IV only), iv (WEP 24-bit IV,
    first octet most significant, no Ext IV only), raw (the header octets)}."""
    b = _as_bytes(body)
    out = {"status": Status.OK, "ext_iv": None, "key_id": None, "header_len": None, "pn": None, "iv": None,
           "raw": b[:8]}
    if len(b) < 4:
        out["status"] = Status.TRUNCATED
        return out
    k = b[3]
    out["ext_iv"] = bool(k & EXT_IV)
    out["key_id"] = k >> 6
    if out["ext_iv"]:
        out["header_len"] = 8
        if len(b) < 8:
            out["status"] = Status.TRUNCATED
            return out
        out["pn"] = b[0] | (b[1] << 8) | (b[4] << 16) | (b[5] << 24) | (b[6] << 32) | (b[7] << 40)
    else:
        out["header_len"] = 4
        out["iv"] = (b[0] << 16) | (b[1] << 8) | b[2]
        out["raw"] = b[:4]
    return out


# ============================================================================================ management bodies
def parse_mgmt_body(subtype: int, body) -> dict:
    """Fixed fields and elements of an unprotected management frame body. Returns a dict with `status`
    (Status), the fixed fields of the subtype, and `elements` (ies.parse_elements dict) where the body has them.
    Beacon / probe response: timestamp (us), beacon_interval_tu, capability, privacy, ess, ibss. Probe request:
    elements only. Auth: auth_alg (+ name), auth_transaction, status_code. Deauth / disassoc: reason_code.
    Action: category, plus action_code / oui / oui_type for public and vendor-specific actions and the AWDL
    header (awdl_version, awdl_subtype) when the vendor OUI is Apple's AWDL type."""
    b = _as_bytes(body)
    n = len(b)
    out = {"status": Status.OK}

    def need(k):
        if n < k:
            out["status"] = Status.TRUNCATED
            return False
        return True

    def elements(start):
        e = ies.parse_elements(b, start)
        out["elements"] = e
        if e["status"] != ies.STATUS_OK:
            out["status"] = Status.TRUNCATED

    if subtype in (ST_BEACON, ST_PROBE_RESP):
        if not need(12):
            return out
        cap = b[10] | (b[11] << 8)
        out.update(timestamp_us=int.from_bytes(b[0:8], "little"), beacon_interval_tu=b[8] | (b[9] << 8),
                   capability=cap, privacy=bool(cap & CAP_PRIVACY), ess=bool(cap & CAP_ESS),
                   ibss=bool(cap & CAP_IBSS))
        elements(12)
    elif subtype == ST_PROBE_REQ:
        elements(0)
    elif subtype in (ST_ASSOC_REQ, ST_REASSOC_REQ):
        fixed = 4 if subtype == ST_ASSOC_REQ else 10
        if not need(fixed):
            return out
        cap = b[0] | (b[1] << 8)
        out.update(capability=cap, privacy=bool(cap & CAP_PRIVACY), listen_interval=b[2] | (b[3] << 8))
        if subtype == ST_REASSOC_REQ:
            out["current_ap"] = mac_str(b[4:10])
        elements(fixed)
    elif subtype in (ST_ASSOC_RESP, ST_REASSOC_RESP):
        if not need(6):
            return out
        cap = b[0] | (b[1] << 8)
        out.update(capability=cap, privacy=bool(cap & CAP_PRIVACY), status_code=b[2] | (b[3] << 8),
                   aid=b[4] | (b[5] << 8))
        elements(6)
    elif subtype == ST_AUTH:
        if not need(6):
            return out
        alg = b[0] | (b[1] << 8)
        out.update(auth_alg=alg, auth_alg_name=AUTH_ALG_NAMES.get(alg), auth_transaction=b[2] | (b[3] << 8),
                   status_code=b[4] | (b[5] << 8))
    elif subtype in (ST_DEAUTH, ST_DISASSOC):
        if not need(2):
            return out
        out["reason_code"] = b[0] | (b[1] << 8)
    elif subtype == ST_ACTION:
        if not need(1):
            return out
        cat = b[0]
        out["category"] = cat
        if cat == CATEGORY_PUBLIC:
            if not need(2):
                return out
            out["action_code"] = b[1]
            if b[1] == PUBLIC_ACTION_VENDOR_SPECIFIC:
                if not need(6):
                    return out
                out["oui"], out["oui_type"] = ies.oui_str(b[2:5]), b[5]
                out["oui_bytes"] = b[2:5]
                out["payload_start"] = 6
        elif cat == CATEGORY_VENDOR_SPECIFIC:
            if not need(4):
                return out
            out["oui"], out["oui_bytes"] = ies.oui_str(b[1:4]), b[1:4]
            if n >= 5:
                out["oui_type"] = b[4]
            if b[1:4] == AWDL_OUI and n >= 5 and b[4] == AWDL_TYPE:
                if not need(16):                     # category, OUI, type, version, subtype, reserved, 2 x 4
                    return out
                out.update(awdl_version=b[5], awdl_subtype=b[6], awdl_phy_tx_raw=b[8:12],
                           awdl_target_tx_raw=b[12:16], payload_start=16)
    return out


# ============================================================================================ frame + classifier
@dataclass
class ParsedFrame:
    status: Status
    header: MacHeader
    kind: str
    body: dict = field(default_factory=dict)
    security: dict | None = None


def classify(header: MacHeader, body: dict) -> str:
    """Label of a frame from its header and `parse_mgmt_body` dict:
    management: 'awdl_psf', 'awdl_mif', 'awdl_action' (other AWDL subtypes), 'nan_sdf' (NAN public action),
    'p2p_action', 'nan_beacon', 'p2p_beacon', 'beacon', 'p2p_probe_request', 'probe_request',
    'p2p_probe_response', 'probe_response', 'action', 'mgmt_protected' (encrypted robust management frame),
    'mgmt_other'; other types: 'control', 'data', 'extension', or 'invalid' when the header is unusable."""
    if header.ftype is None or header.status in (Status.BAD_VERSION,):
        return "invalid"
    if header.ftype == TYPE_CTRL:
        return "control"
    if header.ftype == TYPE_DATA:
        return "data"
    if header.ftype == TYPE_EXT:
        return "extension"
    if header.protected:
        return "mgmt_protected"
    st = header.subtype
    el = body.get("elements") or {}
    if st == ST_ACTION:
        cat, ob, ot = body.get("category"), body.get("oui_bytes"), body.get("oui_type")
        if cat == CATEGORY_VENDOR_SPECIFIC and ob == AWDL_OUI and ot == AWDL_TYPE:
            sub = body.get("awdl_subtype")
            return {AWDL_SUBTYPE_PSF: "awdl_psf", AWDL_SUBTYPE_MIF: "awdl_mif"}.get(sub, "awdl_action")
        if cat == CATEGORY_PUBLIC and body.get("action_code") == PUBLIC_ACTION_VENDOR_SPECIFIC and ob == ies.OUI_WFA:
            if ot == ies.WFA_TYPE_NAN:
                return "nan_sdf"
            if ot == ies.WFA_TYPE_P2P:
                return "p2p_action"
        return "action"
    if st == ST_BEACON:
        if el.get("has_nan"):
            return "nan_beacon"
        return "p2p_beacon" if el.get("has_p2p") else "beacon"
    if st == ST_PROBE_REQ:
        return "p2p_probe_request" if el.get("has_p2p") else "probe_request"
    if st == ST_PROBE_RESP:
        return "p2p_probe_response" if el.get("has_p2p") else "probe_response"
    return "mgmt_other"


def parse_frame(frame, has_fcs: bool = True, check_fcs: bool = True) -> ParsedFrame:
    """Header, body and label of one MPDU. `status` is the header status, or TRUNCATED when the body is cut
    inside a fixed field or an element (bodies are parsed even when the FCS fails, so a damaged frame still
    yields what is readable; trust them only with status OK). Protected frames: `security` holds the clear
    security header and the (encrypted) body is not parsed."""
    b = _as_bytes(frame)
    h = parse_mac_header(b, has_fcs=has_fcs, check_fcs=check_fcs)
    body: dict = {}
    sec = None
    usable = h.ftype is not None and h.status in (Status.OK, Status.BAD_FCS) and h.body_end >= h.body_start
    status = h.status
    if usable:
        payload = b[h.body_start: h.body_end]
        if h.protected and h.ftype in (TYPE_MGMT, TYPE_DATA) and payload:
            sec = parse_security_header(payload)
            if sec["status"] != Status.OK and status == Status.OK:
                status = sec["status"]
        elif h.ftype == TYPE_MGMT and not h.protected:
            body = parse_mgmt_body(h.subtype, payload)
            if body["status"] != Status.OK and status == Status.OK:
                status = body["status"]
    return ParsedFrame(status=status, header=h, kind=classify(h, body), body=body, security=sec)


__all__ = ["Status", "MacHeader", "ParsedFrame", "parse_mac_header", "parse_mgmt_body", "parse_security_header",
           "parse_frame", "classify", "crc32_ieee", "fcs_ok", "crc32_batch", "fcs_ok_batch", "mac_str",
           "CRC32_CHECK", "AWDL_OUI", "AWDL_BSSID", "NAN_SDF_DESTINATION", "TYPE_MGMT", "TYPE_CTRL", "TYPE_DATA",
           "TYPE_EXT", "ST_BEACON", "ST_PROBE_REQ", "ST_PROBE_RESP", "ST_ACTION", "ST_ACK", "ST_CTS", "ST_RTS"]
