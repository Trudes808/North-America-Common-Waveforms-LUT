"""The packets of the InterMet iMet radiosondes with Bell 202 tones (iMet-1-RS, iMet-4), as the protocol sheet published by NOAA gives them ("iMet-1-RSB Radiosonde Protocol", version 1.11, 2009).

    1200 baud, characters of a start bit (0), eight bits, least significant first, and a stop bit (1)
    octet 0      0x01
    octet 1      kind: 1 PTU (14 octets in all), 2 GPS (18), 3 an instrument's (octet 2 says how many follow before the check), 4 PTUX (20), 5 GPSX (30)
    last two     CRC-16, 0x1021, over all octets before it. The sheet does not give the start value: 0x1D0F in two open decoders, and right on received packets
                 (docs/dev/reports, 2026-12-27); high octet first
What a packet holds is not described here, and nothing in the library reads it.
"""
from __future__ import annotations

import math

from .crc import crc16_ccitt_false

BAUD = 1200.0
TONES = (1200.0, 2200.0)                       # 1, 0 (Bell 202)
LENGTH = {1: 14, 2: 18, 4: 20, 5: 30}
KINDS = {1: "PTU", 2: "GPS", 3: "instrument", 4: "PTUX", 5: "GPSX"}
MAX_OCTETS = 5 + 255


def octets_of(kind: int, third: int) -> int:
    """Octets of a packet, 0 where there is no such packet."""
    return LENGTH.get(kind, 5 + third if kind == 3 and third else 0)


def check(p: bytes) -> bool:
    """Whether the check holds; a packet whose octets between kind and check are all alike says nothing and has none."""
    return len(set(p[2:-2])) > 1 and crc16_ccitt_false(p, init=0x1D0F) == 0


def log10_framing(n: int, bad: int) -> float:
    """log10 of the chance that at most `bad` of n start and stop bits are wrong in random bits."""
    return min(0.0, math.log10(sum(math.comb(n, i) for i in range(bad + 1))) - n * math.log10(2.0))
