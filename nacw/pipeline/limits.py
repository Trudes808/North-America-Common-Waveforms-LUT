"""The bands file mode's comb (all runs but `--quick`) keeps out of, whatever a record or a verifier says: one table, read before an ask is planned (pipeline.thorough, emitters.find_rare, cascade.run_capture).

The project identifies civil transmissions on the receive side. In the bands below quick mode does what docs/PLAN.md allows (at 3450-3550 MHz the search for the block every 5G carrier sends) and the
thorough mode adds nothing to it, except the ids a row names, each on the channel the row names. The rule does not rest on the records: a record or a verifier added later that would put a waveform here is
dropped here, and counted (`band_limited` in run.json; `unasked` of the box: "<waveform>:band_limit").

A channel is what an emission of the waveform occupies; one that overlaps a band by any part is in it. An ask that lies outside only touches the edge."""
from __future__ import annotations

from dataclasses import dataclass, field

WORD = "band_limit"           # after a waveform in `unasked`


@dataclass(frozen=True)
class Limit:
    f_lo: float
    f_hi: float
    allowed: dict = field(default_factory=dict)       # waveform -> the channel it may be asked on, Hz (None: any channel of the band)
    why: str = ""


LIMITS = (
    Limit(225e6, 400e6, why="nothing is asked"),
    Limit(960e6, 1215e6, {"dme": None, "ssr_interrogation_1030": 1030e6, "mode_s_adsb_1090": 1090e6, "ssr_mode_ac_reply_1090": 1090e6, "uat_978": 978e6, "uat_978_ground_uplink": 978e6},
          "DME pulse pairs, the civil formats at 1030 and 1090 MHz and UAT at 978 MHz only"),
    Limit(1215e6, 1400e6, why="nothing is asked"),
    Limit(3450e6, 3550e6, why="nothing beyond quick mode's search for the 5G block"),
)
BANDS = tuple((x.f_lo, x.f_hi) for x in LIMITS)


def touches(f_lo: float, f_hi: float) -> bool:
    """Does [f_lo, f_hi] reach into a band of the table?"""
    return any(f_lo < x.f_hi and f_hi > x.f_lo for x in LIMITS)


def barred(waveform: str, f_lo: float, f_hi: float) -> bool:
    """May this waveform not be asked on the channel [f_lo, f_hi]?"""
    for x in LIMITS:
        if f_lo < x.f_hi and f_hi > x.f_lo:
            if waveform not in x.allowed:
                return True
            at = x.allowed[waveform]
            if at is not None and abs(0.5 * (f_lo + f_hi) - at) > 0.25 * (f_hi - f_lo):
                return True
    return False


def outside(waveform: str, bands: list) -> list:
    """The parts of the bands [(lo, hi)] in which this waveform may be asked at all (an allowed one: the whole)."""
    out = []
    for a, b in bands:
        for x in LIMITS:
            if waveform in x.allowed or b <= x.f_lo or a >= x.f_hi:
                continue
            if a < x.f_lo:
                out.append((a, x.f_lo))
            a = max(a, x.f_hi)
            if a >= b:
                break
        if a < b:
            out.append((a, b))
    return out


def within(xs: list, cap: int, free=None) -> list:
    """The first `cap` of xs, and of the rest those `free` (a test) lets through: without --quick there is no cap on tracks but in the bands of the table, where quick mode's stays."""
    return xs[:cap] if free is None else [x for i, x in enumerate(xs) if i < cap or free(x)]


__all__ = ["BANDS", "LIMITS", "Limit", "WORD", "barred", "outside", "touches", "within"]
