"""The AX.25 address field as a signature (AX.25 2.2 sections 3.9, 3.12): what the verifiers of its line codes share (aprs_ax25_1200, packet_9600_g3ruh)."""
from __future__ import annotations

import math

import numpy as np

MIN_BYTES, MAX_BYTES = 17, 332                 # two addresses, control, check; ten addresses, 256 octets
MAX_BAD = 2                                     # of the twelve characters
CALL = np.zeros(256, dtype=bool)                # an octet that is a character of a call sign, shifted by one
CALL[[ord(c) << 1 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "]] = True
CHARS = np.r_[0:6, 7:13]
P_CHAR = 37 / 256


def frame_log10_p(bad: int) -> float:
    """log10 P(a flag and an address field with at most `bad` wrong characters at one bit place of random bits), the choice of tier paid."""
    tail = sum(math.comb(12, i) * (1 - P_CHAR) ** i * P_CHAR ** (12 - i) for i in range(bad + 1))
    return math.log10(tail) - 9 * math.log10(2) + math.log10(MAX_BAD + 1)
