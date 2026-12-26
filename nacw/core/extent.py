"""Where a confirmed emission begins and ends (phase 21T): the one declaration every waveform makes beside its signature.

    class SomeVerifier(Verifier):
        extent = Extent(STANDARD, 7.6e3, "emission designator 7K60FXD", FRAMES, "each burst from its sync, 27.5 ms", join_s=5e-3)

A detector box is where a mask found energy. Once stage 2 or 3 has placed a frame, the waveform knows better where that frame lies, or it does not, and says so. An `Extent` says for
each axis what the figure rests on:

    band   DECODED      the frame says it (a bandwidth field, a data rate, an allocation): the band of the stage's own event
           STANDARD     `band_hz`, the width the standard gives the emission, about the carrier as measured
           MEASURED     read off the averaged spectrum by the search that found it (an NR carrier)
           NOT_STATED
    time   BURST        one packet: from its first sample to its last, whether or not a box holds all of it
           FRAMES       frames that follow one another in one transmission: from the first found to the last, within the box; `join_s`: a gap up to this long is a frame that was missed
           STRETCH      on for as long as it is looked at: the box's own time
           NOT_STATED   the frames found do not say when the transmitter was keyed (a preamble or a carrier of unknown length around them): the box's own time

`band_hz` is occupied bandwidth (99 % of the power, or the designator's necessary bandwidth, or the main lobe of hard-keyed pulses), never channel spacing.
An event whose attribution span is not the emission's own place carries that place in `Event.emission` (a burst's preamble in front of its sync, a PPDU of 80 MHz found on one of its
20 MHz channels). pipeline.tighten is the only reader; nothing here touches a bound, a threshold or a label.
"""
from __future__ import annotations

from dataclasses import dataclass

DECODED, STANDARD, MEASURED, NOT_STATED = "decoded", "standard", "measured", "not stated"
BURST, FRAMES, STRETCH = "burst", "frames", "stretch"
BANDS, TIMES = (DECODED, STANDARD, MEASURED, NOT_STATED), (BURST, FRAMES, STRETCH, NOT_STATED)


@dataclass(frozen=True)
class Extent:
    """What one waveform can state of an emission of its own that was found (module docstring)."""

    band: str
    band_hz: float                 # the standard's width; 0 where the frame or the spectrum says it
    band_from: str                 # the clause or the source of the figure, or why there is none
    time: str
    time_from: str
    join_s: float = 0.0            # FRAMES: the longest gap between two frames of one transmission
    keyed: bool = False            # FRAMES: the edges are a carrier's, measured, and not a frame's

    def __post_init__(self):
        if self.band not in BANDS or self.time not in TIMES:
            raise ValueError(f"an extent is stated as {BANDS} and {TIMES}, not {self.band!r}, {self.time!r}")
        if (self.band == STANDARD) != (self.band_hz > 0):
            raise ValueError("band_hz is the standard's width, and only that")

    def of(self, e) -> tuple:
        """(t0, t1, f_lo, f_hi) of the emission behind one event (core.types.Event), None where it is not stated."""
        t0, t1, lo, hi = e.emission if e.emission is not None else (e.t0, e.t1, e.f_lo, e.f_hi)
        if self.time not in (BURST, FRAMES):
            t0 = t1 = None
        if self.band == STANDARD:
            c = e.fc
            lo, hi = c - 0.5 * self.band_hz, c + 0.5 * self.band_hz
        elif self.band == NOT_STATED:
            lo = hi = None
        return t0, t1, lo, hi


__all__ = ["BANDS", "BURST", "DECODED", "Extent", "FRAMES", "MEASURED", "NOT_STATED", "STANDARD", "STRETCH", "TIMES"]
