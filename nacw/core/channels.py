"""From a detector box to the carrier centres a verifier or demodulator should try.

A detector box is only bin-accurate and may be cut, merged or off-centre, while a receiver needs the
channel centre. Each waveform names a rule:

    "box"                              the box centre as it is
    "fixed:<hz>"                       one channel (1090 MHz); used when the box lies on or near it
    "raster:<spacing>:<offset>[:tol]"  snap to a channel raster (FM 200 kHz from 87.9 MHz)
    "set:<hz,hz,...>:<tol>"            the nearest of a few channels (BLE advertising, DECT carriers)
    "grid:<spacing>"                   every raster point the box could mean, given the detector's resolution
"""
from __future__ import annotations

import math

NWR_CHANNELS_HZ = (162.400e6, 162.425e6, 162.450e6, 162.475e6, 162.500e6, 162.525e6, 162.550e6)        # NOAA Weather Radio


def centres_for(rule: str, fc_box: float, bw_box: float, rate: float, detector_cols: int = 1024) -> list[float]:
    if rule.startswith("fixed:"):
        f = float(rule.split(":")[1])
        return [f] if abs(f - fc_box) <= max(0.6 * bw_box, 1.5e6) else []
    if rule.startswith("raster:"):
        parts = rule.split(":")
        spacing, offset = float(parts[1]), float(parts[2])
        tol = float(parts[3]) if len(parts) > 3 else 0.5 * spacing
        f = offset + round((fc_box - offset) / spacing) * spacing
        return [f] if abs(f - fc_box) <= tol else []
    if rule.startswith("set:"):
        parts = rule.split(":")
        chans = [float(x) for x in parts[1].split(",")]
        tol = float(parts[2])
        f = min(chans, key=lambda c: abs(c - fc_box))
        return [f] if abs(f - fc_box) <= tol else []
    if rule.startswith("grid:"):
        spacing = float(rule.split(":")[1])
        span = 2 * rate / detector_cols + 0.6 * spacing
        base = round(fc_box / spacing) * spacing
        k = int(math.ceil(span / spacing))
        return [base + spacing * i for i in range(-k, k + 1)]
    return [fc_box]
