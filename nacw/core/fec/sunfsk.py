"""IEEE 802.15.4 SUN FSK frame coding (802.15.4-2020 clause 19): the PHY header, PN9 data whitening, the frame check sequence, and what of the MAC header is open.

PHR, 16 bits, first bit first: mode switch | 2 reserved | FCS type (0: 32 bits, 1: 16) | data whitening | 11-bit PSDU length, most significant first. The PSDU's
octets are sent least significant bit first; whitening is the XOR with PN9 (x^9 + x^5 + 1) from the ninth output bit on of a register of ones, that is 0000 1111 0111 0000 1011 0011
0110 11 .. (IEEE P802.15-10-0113, which lists the first 30 bits). FCS: CRC-16/KERMIT or the CRC-32 of IEEE 802.3, lowest octet first.

Second sources: contiki-ng prop-mode.c (PHR bits 0x10, 0x08; sync word 0x0055904E), the Amazon Sidewalk specification 1.0 rev A.2 (PHR, polynomials, bit 1 = the higher tone), and
parheliatech/us915-survey-kit tools/wisun_decode.py, whose bit orders, PN9 offset and FCS passed on frames received on the air.
"""
from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np

from .crc import crc16_kermit

MAX_PSDU = 2047
FRAME_TYPES = ("beacon", "data", "acknowledgement", "command", "reserved", "multipurpose", "fragment", "extended")
# frame type of the Wi-SUN unicast timing element (header element 0x2A, sub-id 1)
WISUN_TYPES = {0: "PAN advertisement", 1: "PAN advertisement solicit", 2: "PAN configuration", 3: "PAN configuration solicit", 4: "data", 5: "acknowledgement", 6: "EAPOL"}


@lru_cache(maxsize=1)
def pn9() -> np.ndarray:
    r, out = 0x1FF, []
    for _ in range(8 * MAX_PSDU + 9):
        out.append(r & 1)
        r = r >> 1 | ((r ^ r >> 5) & 1) << 8
    a = np.array(out[9:], dtype=np.uint8)
    a.setflags(write=False)
    return a


def phr(bits) -> dict:
    b = [int(v) for v in bits[:16]]
    return {"mode_switch": b[0], "reserved": b[1] << 1 | b[2], "fcs_bits": 16 if b[3] else 32, "whitened": bool(b[4]), "length": int("".join(map(str, b[5:])), 2)}


def psdu(bits, whitened: bool) -> bytes:
    b = np.asarray(bits, dtype=np.uint8)
    if whitened:
        b = b ^ pn9()[: len(b)]
    return np.packbits(b.reshape(-1, 8), axis=1, bitorder="little").tobytes()


def fcs_ok(p: bytes, fcs_bits: int) -> bool:
    n = fcs_bits // 8
    if len(p) <= n:
        return False
    want = int.from_bytes(p[-n:], "little")
    return (crc16_kermit(p[:-2]) if n == 2 else zlib.crc32(p[:-4])) == want


def mac_summary(m: bytes) -> dict:
    """Frame type, version, security (enabled, level) and the Wi-SUN frame type of a MAC frame (without its FCS). The addresses are walked over, not returned."""
    if len(m) < 3:
        return {"type": "short", "security": False, "level": 0, "wisun": None}
    c = m[0] | m[1] << 8
    ver, dam, sam, panc = c >> 12 & 3, c >> 10 & 3, c >> 14 & 3, c >> 6 & 1
    out = {"type": FRAME_TYPES[c & 7], "version": ver, "security": bool(c >> 3 & 1), "level": 0, "wisun": None}
    size = {0: 0, 1: 0, 2: 2, 3: 8}
    i = 2 + (0 if ver == 2 and c >> 8 & 1 else 1)                    # sequence number unless suppressed
    if ver == 2:
        pans = (not panc) if (dam or sam) else panc
        i += 2 * int(bool(pans))
    else:
        i += 2 * int(dam != 0) + 2 * int(sam != 0 and not panc)
    i += size[dam] + size[sam]
    if out["security"] and i < len(m):
        s = m[i]
        out["level"] = s & 7
        i += 1 + (0 if s >> 5 & 1 else 4) + (0, 1, 5, 9)[s >> 3 & 3]
    if ver == 2 and c >> 9 & 1:                                      # information elements: header elements first
        while i + 2 <= len(m):
            d = m[i] | m[i + 1] << 8
            n, eid = d & 0x7F, d >> 7 & 0xFF
            if i + 2 + n > len(m) or d >> 15:
                break
            e = m[i + 2: i + 2 + n]
            if eid == 0x2A and len(e) >= 2 and e[0] == 1:
                out["wisun"] = WISUN_TYPES.get(e[1] & 15, "other")
            i += 2 + n
            if eid in (0x7E, 0x7F):
                break
    return out
