"""Commands of an EPC Gen2 (ISO/IEC 18000-63) reader: the command codes and lengths of GS1 Gen2 v2.0.1 table 6.28, CRC-5 (x^5 + x^3 + 1, preset 01001) and CRC-16 (0x1021, preset ones, sent inverted).

`command(bits, trcal)` gives {name, check: "CRC-5", "CRC-16" or "", ok, ...}; of a Query the link parameters; of the others nothing but the name and the length: masks, handles, RN16 numbers and
data stay in the bits.
"""
from __future__ import annotations

ENCODINGS = ("FM0", "Miller-2", "Miller-4", "Miller-8")
# 8-bit access commands: name, shortest length
ACCESS = {0xC1: ("Req_RN", 40), 0xC2: ("Read", 58), 0xC3: ("Write", 58), 0xC4: ("Kill", 59), 0xC5: ("Lock", 60), 0xC6: ("Access", 56), 0xC7: ("BlockWrite", 66), 0xC8: ("BlockErase", 58)}


def remainder(bits, poly: int, width: int, start: int) -> int:
    r = start
    for b in bits:
        top = r >> (width - 1) & 1 ^ int(b)
        r = r << 1 & (1 << width) - 1
        if top:
            r ^= poly
    return r


def crc5_ok(bits) -> bool:
    return remainder(bits, 0x09, 5, 0x09) == 0


def crc16_ok(bits) -> bool:
    return remainder(bits, 0x1021, 16, 0xFFFF) == 0x1D0F


def command(bits, trcal: bool) -> dict | None:
    """The command these bits are, None when code, length and preamble fit none."""
    b = [int(v) for v in bits]
    n, num = len(b), lambda i, j: int("".join(map(str, b[i:j])), 2)  # noqa: E731
    if trcal:                                                   # only a Query has the long preamble
        if n != 22 or b[:4] != [1, 0, 0, 0]:
            return None
        return {"name": "Query", "check": "CRC-5", "ok": crc5_ok(b), "dr": 64 / 3 if b[4] else 8.0, "encoding": ENCODINGS[num(5, 7)], "pilot": bool(b[7]), "session": f"S{num(10, 12)}",
                "target": "AB"[b[12]], "q": num(13, 17)}
    if n == 4 and b[:2] == [0, 0]:
        return {"name": "QueryRep", "check": "", "ok": None}
    if n == 18 and b[:2] == [0, 1]:
        return {"name": "ACK", "check": "", "ok": None}
    if n == 9 and b[:4] == [1, 0, 0, 1] and num(6, 9) in (0, 3, 6):
        return {"name": "QueryAdjust", "check": "", "ok": None}
    if n == 8 and num(0, 8) == 0xC0:
        return {"name": "NAK", "check": "", "ok": None}
    if n >= 44 and b[:4] == [1, 0, 1, 0]:
        return {"name": "Select", "check": "CRC-16", "ok": crc16_ok(b)}
    if n >= 40 and num(0, 8) in ACCESS and n >= ACCESS[num(0, 8)][1]:
        return {"name": ACCESS[num(0, 8)][0], "check": "CRC-16", "ok": crc16_ok(b)}
    return None
