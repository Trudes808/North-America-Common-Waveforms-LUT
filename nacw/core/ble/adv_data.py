"""Legacy advertising PDUs and their AD structures (Core 6.0 Vol 6 Part B 2.3; Core Specification Supplement Part A).

parse_pdu(pdu) takes header (2 octets) + payload as received (de-whitened, CRC-24 checked) and returns the PDU type,
the advertiser address as printed (most significant octet first), its type (public, or the random sub-type from the
two most significant bits: 11 static, 01 resolvable private, 00 non-resolvable private), and the AD structures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PDU_TYPES = {0: "ADV_IND", 1: "ADV_DIRECT_IND", 2: "ADV_NONCONN_IND", 3: "SCAN_REQ", 4: "SCAN_RSP", 5: "CONNECT_IND",
             6: "ADV_SCAN_IND", 7: "ADV_EXT_IND"}
ADV_WITH_DATA = (0, 2, 4, 6)           # AdvA followed by AdvData / ScanRspData
AD_FLAGS, AD_UUID16_INC, AD_UUID16, AD_UUID32_INC, AD_UUID32, AD_UUID128_INC, AD_UUID128 = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
AD_NAME_SHORT, AD_NAME, AD_TX_POWER = 0x08, 0x09, 0x0A
AD_SERVICE_DATA16, AD_SERVICE_DATA32, AD_SERVICE_DATA128, AD_MSD = 0x16, 0x20, 0x21, 0xFF


@dataclass
class AdvPdu:
    pdu_type: int
    type_name: str
    tx_add: int
    adv_addr: str = ""
    addr_type: str = ""
    ad: list[tuple[int, bytes]] = field(default_factory=list)
    malformed: bool = False


def address_type(tx_add: int, addr_msb_first: bytes) -> str:
    """Core 6.0 Vol 6 Part B 1.3: TxAdd 0 = public; random: the two most significant bits of the address."""
    if not tx_add:
        return "public"
    if not addr_msb_first:
        return "random"
    top = addr_msb_first[0] >> 6
    return {3: "random static", 1: "resolvable private", 0: "non-resolvable private"}.get(top, "random reserved")


def parse_ad(data: bytes) -> tuple[list[tuple[int, bytes]], bool]:
    """AD structures (length, type, value) until the data ends; (structures, malformed)."""
    out, j = [], 0
    while j < len(data):
        ln = data[j]
        if ln == 0:                                      # early termination (padding)
            return out, False
        if j + 1 + ln > len(data):
            return out, True
        out.append((data[j + 1], bytes(data[j + 2: j + 1 + ln])))
        j += 1 + ln
    return out, False


def parse_pdu(pdu: bytes) -> AdvPdu:
    t = pdu[0] & 0xF if pdu else -1
    p = AdvPdu(t, PDU_TYPES.get(t, str(t)), (pdu[0] >> 6) & 1 if pdu else 0)
    payload = pdu[2:]
    if t in ADV_WITH_DATA and len(payload) >= 6:
        a = bytes(payload[5::-1])
        p.adv_addr = ":".join(f"{x:02X}" for x in a)
        p.addr_type = address_type(p.tx_add, a)
        p.ad, p.malformed = parse_ad(payload[6:])
    return p


def uuid16s(ad: list[tuple[int, bytes]]) -> list[int]:
    out = []
    for typ, v in ad:
        if typ in (AD_UUID16_INC, AD_UUID16):
            out += [v[i] | v[i + 1] << 8 for i in range(0, len(v) - 1, 2)]
    return out


def service_data16(ad: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    return [(v[0] | v[1] << 8, v[2:]) for typ, v in ad if typ == AD_SERVICE_DATA16 and len(v) >= 2]


def manufacturer_data(ad: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    return [(v[0] | v[1] << 8, v[2:]) for typ, v in ad if typ == AD_MSD and len(v) >= 2]


def local_names(ad: list[tuple[int, bytes]]) -> list[str]:
    return [v.decode("utf-8", "replace") for typ, v in ad if typ in (AD_NAME_SHORT, AD_NAME)]
