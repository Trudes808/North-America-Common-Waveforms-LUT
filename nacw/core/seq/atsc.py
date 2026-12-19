"""ATSC 1.0 (8-VSB) sync sequences: segment sync, PN511 and PN63 field-sync sequences, the field-sync segment.

Sources (catalog record `atsc_tv`, docs/catalog/01_broadcast.yaml, taken there from GNU Radio gr-dtv atsc_pnXXX_impl.h
and atsc_field_sync_mux_impl.cc because the A/53 PDFs were not reachable):

* Segment sync: +5 -5 -5 +5 (binary 1001), the first 4 symbols of every 832-symbol segment.
* PN511: the 511 bits of the catalog hex (MSB first). Generated here by the recurrence of
  x^9 + x^7 + x^6 + x^4 + x^3 + x + 1, x(i + 9) = x(i + 7) + x(i + 6) + x(i + 4) + x(i + 3) + x(i + 1) + x(i), from
  x(0..8) = 0 0 0 0 0 0 0 1 0 (the catalog's preload 010000000 written last-output-first); the test asserts the
  generated sequence equals the catalog hex bit for bit and is an m-sequence.
* PN63: x^6 + x + 1, x(i + 6) = x(i + 1) + x(i), from x(0..5) = 1 1 1 0 0 1 (preload 100111 written last-output-first);
  equals the catalog bit string; sent three times, the middle copy inverted in every second field.
* Two-level mapping: bit 1 -> +5, 0 -> -5. VSB mode word 0x0A5F5A (24 bits, MSB first).
* Field-sync segment (832 symbols): 4 sync + 511 PN511 (symbols 4..514) + 3 x 63 PN63 (515..703) + 24 mode
  (704..727) + 92 reserved (728..819) + 12 precode (820..831, the last 12 symbols of the previous segment). The
  reserved and precode symbols are not known to the receiver: `field_sync_segment` marks them in `known`.
* Symbol rate 4.5 MHz x 684 / 286; 313 segments per field (1 field sync + 312 data); pilot (6 MHz - fsym / 2) / 2
  above the lower channel edge; data levels +-1, +-3, +-5, +-7; RRC roll-off 0.1152 at fsym / 2.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import on_xp, readonly
from .lfsr import recurrence

SYMBOL_RATE = 4.5e6 * 684 / 286
SEGMENT_SYMBOLS = 832
FIELD_SEGMENTS = 313
DATA_SEGMENTS = 312
SEGMENT_SYNC = readonly(np.array([5, -5, -5, 5], dtype=np.float32))
LEVELS = readonly(np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32))
PILOT_FROM_EDGE_HZ = (6e6 - SYMBOL_RATE / 2) / 2
RRC_ROLLOFF = 0.1152
MODE_WORD = 0x0A5F5A
PN511_HEX = ("017FCAAE66889E1D7D353B3A458F2147CF514C31043F0540CFEEA966377B4A4E717434FB15BCDAED96DC92E397A3584D"
             "F12BC6508C1EFD6AC991DC2D06C0901C")
PN63_BITS = "111001001011011101100110101011111100000100001100010100111101000"
PN511_TAPS, PN511_INIT = (0, 1, 3, 4, 6, 7), (0, 0, 0, 0, 0, 0, 0, 1, 0)
PN63_TAPS, PN63_INIT = (0, 1), (1, 1, 1, 0, 0, 1)
PN511_START, PN63_START, MODE_START, RESERVED_START, PRECODE_START = 4, 515, 704, 728, 820


@lru_cache(maxsize=1)
def _pn511() -> np.ndarray:
    return readonly(np.asarray(recurrence(PN511_TAPS, PN511_INIT, 511)).copy())


@lru_cache(maxsize=1)
def _pn63() -> np.ndarray:
    return readonly(np.asarray(recurrence(PN63_TAPS, PN63_INIT, 63)).copy())


def pn511(xp=None):
    """PN511 bits (511,) uint8."""
    return on_xp(_pn511(), xp, "atsc_pn511")


def pn63(xp=None):
    """PN63 bits (63,) uint8."""
    return on_xp(_pn63(), xp, "atsc_pn63")


def two_level(bits) -> np.ndarray:
    """0/1 -> -5 / +5 (float32, host)."""
    return (10.0 * np.asarray(bits, dtype=np.float32) - 5.0).astype(np.float32)


@lru_cache(maxsize=2)
def _field_sync(field: int):
    lev = np.zeros(SEGMENT_SYMBOLS, dtype=np.float32)
    known = np.zeros(SEGMENT_SYMBOLS, dtype=bool)
    lev[:4] = SEGMENT_SYNC
    lev[PN511_START: PN511_START + 511] = two_level(_pn511())
    p63 = two_level(_pn63())
    for j in range(3):
        sgn = -1.0 if (j == 1 and field == 1) else 1.0
        lev[PN63_START + 63 * j: PN63_START + 63 * (j + 1)] = sgn * p63
    mode = [(MODE_WORD >> (23 - i)) & 1 for i in range(24)]
    lev[MODE_START: MODE_START + 24] = two_level(mode)
    known[:RESERVED_START] = True
    return readonly(lev), readonly(known)


def field_sync_segment(field: int = 0, xp=None):
    """The field-sync segment of field 0 (first) or 1 (second, middle PN63 inverted): (levels (832,) float32,
    known (832,) bool). Unknown symbols (reserved, precode) are 0 in `levels`."""
    f = int(field)
    if f not in (0, 1):
        raise ValueError("field is 0 or 1")
    lev, known = _field_sync(f)
    return on_xp(lev, xp, ("atsc_fs", f)), on_xp(known, xp, ("atsc_fs_known", f))
