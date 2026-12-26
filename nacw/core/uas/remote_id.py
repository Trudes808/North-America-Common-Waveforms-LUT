"""Broadcast Remote ID (ASTM F3411-22a; 14 CFR 89): its framing in Bluetooth LE legacy advertising and in Wi-Fi beacons and NAN service frames (wave 3J).

    BLE     service data (AD type 0x16) of UUID 0xFFFA: application code 0x0D, a counter, one message of 25 octets
    Wi-Fi   beacon: vendor element FA:0B:BC type 0x0D, a counter, a message pack; NAN: public action frame 04 09 50:6F:9A 13 to 51:6F:9A:01:00:00 with the service 88:69:19:9D:92:09
    message first octet: type (high nibble: 0 basic id, 1 location, 2 authentication, 3 self id, 4 system, 5 operator id, 15 pack) and version (low nibble)
    pack    0xF?, 25 (octets a message), n <= 9, n messages
Sources: opendroneid-core-c (Apache-2.0; libopendroneid/opendroneid.h, wifi.c), opendroneid wireshark dissector. Not built: Bluetooth 5 long range (the coded PHY) and the pack in extended advertising.

**The messages say who flies what and where.** Only the first octet of each is looked at. No identifier, position, name or time is parsed, kept or returned.
"""
from __future__ import annotations

from collections import Counter

TYPES = {0: "basic id", 1: "location", 2: "authentication", 3: "self id", 4: "system", 5: "operator id"}
UUID = 0xFFFA
APP = 0x0D
SIZE = 25
OUI = bytes.fromhex("fa0bbc")
NAN_TO = bytes.fromhex("516f9a010000")
SERVICE = bytes.fromhex("8869199d9209")
BLE_BITS = 38              # UUID, application code and a header with one of 6 types and of 3 versions: 16 + 8 + 3.8 bits, and the AD type and length: 8 + 2


def _header(o: int) -> str | None:
    return TYPES.get(o >> 4) if o & 15 <= 2 else None


def messages(m: bytes) -> list[str] | None:
    """Kinds of the message (or of those in a pack) that starts at m[0]; None when it is none."""
    if not m:
        return None
    if m[0] >> 4 == 15:
        if len(m) < 3 or m[0] & 15 > 2 or m[1] != SIZE or not 1 <= m[2] <= 9 or len(m) < 3 + SIZE * m[2]:
            return None
        kinds = [_header(m[3 + SIZE * i]) for i in range(m[2])]
        return None if None in kinds else kinds
    return [_header(m[0])] if len(m) >= SIZE and _header(m[0]) else None


def in_service_data(items) -> list[str] | None:
    """`items`: [(uuid, octets)] of a PDU's 16-bit service data."""
    for u, v in items:
        if u == UUID and len(v) >= 2 + SIZE and v[0] == APP:
            return messages(v[2:])
    return None


def in_mpdu(f: bytes) -> tuple[str, list[str]] | None:
    """(carrier, kinds) of one management frame with its FCS."""
    if len(f) < 40:
        return None
    if f[0] == 0x80:
        i, end = 36, len(f) - 4
        while i + 2 <= end:
            n = f[i + 1]
            if f[i] == 221 and n >= 5 + SIZE and i + 2 + n <= end and f[i + 2: i + 5] == OUI and f[i + 5] == APP:
                k = messages(f[i + 7: i + 2 + n])
                return ("beacon", k) if k else None
            i += 2 + n
        return None
    if f[0] in (0xD0, 0xE0) and f[4: 10] == NAN_TO and f[24: 30] == bytes.fromhex("0409506f9a13"):
        i, end = 30, len(f) - 4
        while i + 3 <= end:
            n = f[i + 1] | f[i + 2] << 8
            a = f[i + 3: i + 3 + n]
            if f[i] == 3 and a[:6] == SERVICE:                    # service descriptor: id, instance, requestor, control, length, counter, pack
                k = messages(a[11:]) or messages(a[10:])
                return ("NAN", k) if k else None
            i += 3 + n
    return None


def counts(kinds: list[list[str]]) -> dict:
    return dict(Counter(k for ks in kinds for k in ks).most_common())
