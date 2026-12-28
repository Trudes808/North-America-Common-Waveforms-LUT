"""Terrestrial repeaters of satellite radio (2320-2345 MHz), signature: the cyclic prefix at the published symbol time, on the published channel.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Three channels, each with one numerology (nacw.core.sdars, where every constant has its source):
  2326.25 MHz            Sirius: 250.0 us behind a guard interval of 22.46 us, every 272.46 us
  2337.49, 2340.02 MHz   XM: 256.82 us behind 53.55 us; after every 23rd symbol 61.54 us of something else, so the grid repeats after 7.2 ms
The place fixes the numerology: what is searched is where the grid starts (every sample of one period). Beside its channel (a cut from elsewhere) both are tried and paid for.
A multicarrier signal of any other symbol time (LTE and NR 14 to 67 us, Wi-Fi 3.2 and 12.8 us, television 1.2 to 4.7 ms) has no such prefix.

No public description gives a check, so the level stops at VERIFIED. The Sirius numerology has two sources, the XM one a single patent; both were found on air
in a stored recording with bounds below 10^-90 and with each other's numerology at no better than chance (docs/dev/reports/2026-12-27_burst-sdars.md).
"""
from __future__ import annotations

from ...core import sdars
from ...core.extent import DECODED, STRETCH, Extent
from ...core.types import Level
from ..base import Verifier

WAVEFORM_ID = "sirius_xm_terrestrial"
PLAN = sdars.TERRESTRIAL


def search(x, fs: float, f) -> list[dict]:
    """The cyclic prefix of every row of (B, N) at the numerology f (core.sdars.search); the demodulator calls it when no verifier ran."""
    return sdars.search(x, fs, f)


class SiriusXmTerrestrialVerifier(sdars.PlanRows, Verifier):
    """Cyclic prefix of the repeaters' multicarrier signals."""

    waveform_id = WAVEFORM_ID
    name = "SiriusXM terrestrial repeater (multicarrier)"
    bandwidth_hz = 4.2e6
    oversample = 1.2
    centre_rule = "set:" + ",".join(f"{c:.0f}" for c, _ in PLAN) + ":1.0e6"
    min_snr_db = -15.0
    min_duration_s = 0.015                      # XM: two frames of 7.2 ms
    cost = 10.0
    ceiling = Level.VERIFIED
    signature = ("cyclic prefix of the symbols: 22.46 us copied 250.0 us later, every 272.46 us (Sirius, 2326.25 MHz), or 53.55 us copied 256.82 us later, 23 symbols and "
                 "61.54 us in 7.2 ms (XM, 2337.49 and 2340.02 MHz)")
    false_alarm = ("exp(-|sum (r - b)|^2 / sum (|r|^2 + |b|^2)) over the symbols of 0.25 s, r a symbol's normalised prefix correlation, b its mean elsewhere in the symbol, x every start of the grid "
                   "(2232 or 57416 samples) x channels tried x numerologies tried; the exponent divided by the row's own figure at 32 other distances (1 but for a signal that comes back)")
    sources = ("US 8,260,192 B2 / WO 2008/121413 (figures 8, 10, 12)", "US 9,036,720 B2 (1275 symbols, 2.8787 frames a second)", "FCC 10-82 and FCC 07-215 (repeater blocks)")
    evidence_form = "window"
    extent = Extent(DECODED, 0.0, "the numerology found says whose channel it is: 1003 x 4.0001 kHz or 637 x 3.8938 kHz", STRETCH, "a repeater is on all the time")
    all_channels = True
    rows_native = True
    max_rows = 8
    row_bytes_factor = 60.0
    plan = PLAN
    what = "cyclic prefix"

    verify_iq = sdars.PlanRows.verify_iq      # named here so that Verifier.__init_subclass__ guards it (core.stage_engine)

    def look(self, x, fs, f):
        return search(x, fs, f)


VERIFIER = SiriusXmTerrestrialVerifier()
