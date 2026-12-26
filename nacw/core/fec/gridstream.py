"""Landis+Gyr Gridstream framing: 8N1 characters, the published check, and the check's start value worked out from a frame.

The CRC-16 (polynomial 0x1021, not reflected, no final XOR) starts from a value each network sets for itself. PUBLISHED holds the values the open decoder rtl_433
(src/devices/gridstream.c, read 2026-12-25; no code copied) lists. They are used as numbers only: which one fits says whose network it is, and is not returned by any stage.
"""
from __future__ import annotations

import numpy as np

PUBLISHED = (0xE623, 0x5FD6, 0xD553, 0x45F8, 0x62C1, 0x23D1, 0x2C22, 0x142A, 0x47F7, 0x22C6, 0x8819, 0x4E2D, 0x1D65, 0xB9A9, 0xD1FF, 0xBA1F)
SUBTYPES = {0x55: "broadcast", 0xD2: "short", 0xD5: "addressed"}


def char(b: int) -> list[int]:
    """One octet as it is sent: start bit 0, eight bits lowest first, stop bit 1."""
    return [0] + [b >> i & 1 for i in range(8)] + [1]


def octets(bits) -> tuple[bytes, np.ndarray]:
    """(octets, framing errors per character) of hard bits from a character's start on."""
    w = np.asarray(bits, dtype=np.uint8)[: len(bits) // 10 * 10].reshape(-1, 10)
    return bytes((w[:, 1:9] @ (1 << np.arange(8))).astype(np.uint8)), w[:, 0].astype(int) + (w[:, 9] == 0)


def layout(head: bytes) -> tuple[int, int] | None:
    """(octets before the counted part, octets counted) from the first four octets: type 0x2A, a published subtype, the length."""
    if len(head) < 4 or head[0] != 0x2A or head[1] not in SUBTYPES:
        return None
    return (3, head[2]) if head[1] == 0xD2 else (4, head[2] << 8 | head[3])


def start_value(counted: bytes) -> int:
    """The register's start value for which the counted part's last two octets are its check: the register run backwards."""
    c = counted[-2] << 8 | counted[-1]
    for x in reversed(counted[:-2]):
        for _ in range(8):
            c = (c ^ 0x1021) >> 1 | 0x8000 if c & 1 else c >> 1
        c ^= x << 8
    return c
