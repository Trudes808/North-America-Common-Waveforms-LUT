"""Beacon and item-tracker formats inside BLE advertising data, named from the company id, the 16-bit service UUID and
the frame type, as the format definitions give them; whether the identifier is static or rotating comes from the
format, never from the entropy of the bytes.

| family | where | identifier (from the format) | sources |
|---|---|---|---|
| iBeacon | MSD 0x004C, Apple type 0x02, length 0x15: UUID 16, major 2, minor 2, power 1 | static | Sniffle msd_apple.py; catalog |
| Apple Find My | MSD 0x004C, Apple type 0x12 | rotating (public-key fragment) | Sniffle msd_apple.py; catalog |
| Apple Continuity (<type>) | MSD 0x004C, other Apple types (0x05 AirDrop, 0x07 Proximity Pairing, 0x0C Handoff, 0x0F Nearby Action, 0x10 Nearby Info, ...) | not read | Sniffle msd_apple.py |
| Eddystone-UID / -URL / -TLM | service data 0xFEAA, frame 0x00 / 0x10 / 0x20 | static (UID, URL), telemetry (TLM) | Eddystone protocol-specification.md; SIG member UUIDs |
| Eddystone-EID | service data 0xFEAA, frame 0x30 | rotating, encrypted | Eddystone protocol-specification.md |
| Google Find My Device | service data 0xFEAA, frame 0x40 (0x41: unwanted-tracking protection on) | rotating (ephemeral identifier, 20 or 32 octets) | Google Fast Pair FMDN / Find Hub Network extension |
| Google Fast Pair | service data / UUID 0xFE2C | static model id (3 octets, discoverable) or salted account-key filter | SIG member UUIDs; catalog |
| Samsung SmartTag | 0xFD5A | not read | SIG member UUIDs (Samsung) |
| Tile | 0xFEED / 0xFEEC | not read | SIG member UUIDs (Tile) |
| Exposure Notification | 0xFD6F: rolling proximity identifier 16 + encrypted metadata 4 | rotating, encrypted | SIG member UUIDs (Apple); catalog |
| Microsoft CDP | MSD 0x0006, 27 octets, scenario 0x01: salt + device hash | rotating (salted hash) | Sniffle msd_microsoft.py (MS-CDP) |
| Microsoft (scenario n) | MSD 0x0006, other scenarios (Swift Pair among them; its layout has no second source here) | not read, not counted as a beacon | Sniffle constants (company 0x0006) |

`TRACKER_FAMILIES` are the beacon / tracker formats of the catalog record ble_beacons_trackers; Apple Continuity
presence frames are named but are not beacon or tracker formats.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .adv_data import manufacturer_data, service_data16, uuid16s

APPLE, MICROSOFT = 0x004C, 0x0006
UUID_EDDYSTONE, UUID_FAST_PAIR, UUID_SMARTTAG, UUID_EN = 0xFEAA, 0xFE2C, 0xFD5A, 0xFD6F
UUID_TILE = (0xFEED, 0xFEEC)
APPLE_TYPES = {0x02: "iBeacon", 0x03: "AirPrint", 0x05: "AirDrop", 0x06: "HomeKit", 0x07: "Proximity Pairing", 0x08: "Hey Siri",
               0x09: "AirPlay Target", 0x0A: "AirPlay Source", 0x0B: "MagicSwitch", 0x0C: "Handoff", 0x0D: "Tethering Target Presence",
               0x0E: "Tethering Source Presence", 0x0F: "Nearby Action", 0x10: "Nearby Info", 0x12: "Find My"}
EDDYSTONE_FRAMES = {0x00: ("Eddystone-UID", "static"), 0x10: ("Eddystone-URL", "static"), 0x20: ("Eddystone-TLM", "telemetry"),
                    0x30: ("Eddystone-EID", "rotating, encrypted"), 0x40: ("Google Find My Device", "rotating"),
                    0x41: ("Google Find My Device", "rotating")}
TRACKER_FAMILIES = ("iBeacon", "Apple Find My", "Eddystone-UID", "Eddystone-URL", "Eddystone-TLM", "Eddystone-EID",
                    "Google Find My Device", "Google Fast Pair", "Samsung SmartTag", "Tile", "Exposure Notification",
                    "Microsoft CDP")


@dataclass
class Family:
    name: str
    identifier: str                    # static | rotating | rotating, encrypted | telemetry | not read
    detail: dict = field(default_factory=dict)

    @property
    def tracker(self) -> bool:
        return self.name in TRACKER_FAMILIES


def _apple_messages(data: bytes) -> list[tuple[int, bytes]]:
    """Apple Continuity TLVs (type, length, value); type 0x01 runs to the end (as Sniffle reads it)."""
    out, i = [], 0
    while i + 1 < len(data):
        t = data[i]
        ln = len(data) - i - 2 if t == 0x01 else data[i + 1]
        if i + 2 + ln > len(data):
            break
        out.append((t, bytes(data[i + 2: i + 2 + ln])))
        i += 2 + ln
    return out


def classify(ad: list[tuple[int, bytes]]) -> list[Family]:
    """Every beacon / tracker / Continuity format named by the AD structures of one PDU."""
    fams: list[Family] = []
    for cid, v in manufacturer_data(ad):
        if cid == APPLE:
            for t, val in _apple_messages(v):
                if t == 0x02 and len(val) == 21:
                    fams.append(Family("iBeacon", "static", {"uuid": val[:16].hex(), "major": int.from_bytes(val[16:18], "big"),
                                                              "minor": int.from_bytes(val[18:20], "big")}))
                elif t == 0x12:
                    fams.append(Family("Apple Find My", "rotating", {"length": len(val)}))
                else:
                    fams.append(Family(f"Apple Continuity ({APPLE_TYPES.get(t, f'0x{t:02X}')})", "not read", {"length": len(val)}))
        elif cid == MICROSOFT and v:
            if v[0] == 0x01 and len(v) == 27:                    # Sniffle's MS-CDP beacon: 27 octets, scenario 1
                fams.append(Family("Microsoft CDP", "rotating", {"scenario": 1}))
            else:
                fams.append(Family("Microsoft", "not read", {"scenario": int(v[0])}))
    sd = service_data16(ad)
    for u, val in sd:
        if u == UUID_EDDYSTONE and val:
            name, ident = EDDYSTONE_FRAMES.get(val[0], (f"Eddystone (frame 0x{val[0]:02X})", "not read"))
            det = {"frame": int(val[0])}
            if val[0] in (0x40, 0x41):
                det["unwanted_tracking_protection"] = val[0] == 0x41
                det["eid_octets"] = max(len(val) - 2, 0)
            fams.append(Family(name, ident, det))
        elif u == UUID_FAST_PAIR:
            fams.append(Family("Google Fast Pair", "static" if len(val) == 3 else "rotating", {"discoverable": len(val) == 3}))
        elif u == UUID_SMARTTAG:
            fams.append(Family("Samsung SmartTag", "not read", {"length": len(val)}))
        elif u in UUID_TILE:
            fams.append(Family("Tile", "not read", {"uuid": f"{u:04X}"}))
        elif u == UUID_EN:
            fams.append(Family("Exposure Notification", "rotating, encrypted", {"length": len(val)}))
    named = {f.name for f in fams}
    for u in uuid16s(ad):                              # a UUID list without service data still names the family
        if u in UUID_TILE and "Tile" not in named:
            fams.append(Family("Tile", "not read", {"uuid": f"{u:04X}"}))
        elif u == UUID_SMARTTAG and "Samsung SmartTag" not in named:
            fams.append(Family("Samsung SmartTag", "not read", {}))
        elif u == UUID_FAST_PAIR and "Google Fast Pair" not in named:
            fams.append(Family("Google Fast Pair", "not read", {}))
    return fams
