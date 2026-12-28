"""Motorola Type II (SmartNet / SmartZone) trunking control channel: 3600 bit/s two-level FSK, one 84-bit outbound signalling word after the other, each behind the preamble 10101100.
Search and bound: core.trunk.verify. N = 8 bit phases x 84 places x 2 polarities (1344) a second; three distinct words with every preamble whole are 24 bits against 10.4 of search: 10^-4.1."""
from __future__ import annotations

from ...core.dsp.frame_train import Frame
from ...core.fec import smartnet as fec
from ...core.trunk.verify import TrunkControlVerifier, stretch

WAVEFORM_ID = "motorola_type2_control"
RATE = 3600.0
WIDTH_HZ = 10.2e3                          # deviation 3 kHz: 2 x (3.0 + 1.8) kHz by Carson, 99 % of the test transmitter's power


class MotorolaType2Verifier(TrunkControlVerifier):
    waveform_id = WAVEFORM_ID
    name = "Motorola Type II trunking control channel"
    what = "Motorola Type II control channel"
    bandwidth_hz = 25e3
    occupied_hz = WIDTH_HZ
    rate, sps, step, cuts = RATE, 16, 2, (12.5e3, 7e3)
    frame = Frame(length=fec.FRAME, sync=fec.SYNC, max_err=1.0, differ=20, stretch=43)
    min_duration_s = 0.12
    signature = "the 8-bit preamble 10101100 every 84 bits at 3600 bit/s, over words that differ from one another"
    false_alarm = ("N V(8 m, e) / 2^(8 m) for m distinct words of a second with e wrong preamble bits (at most one a word on average), N = 8 bit phases x 84 places x 2 polarities x seconds x "
                   "channels; a signal that repeats every 84 bits counts as one word")
    sources = ("US 4,312,070", "US 5,784,388 figs. 2, 6", "US 4,692,945 (3600 bit/s)")
    extent = stretch(WIDTH_HZ, "Carson's rule: 3 kHz deviation (public descriptions) at 3600 bit/s")


VERIFIER = MotorolaType2Verifier()


def search(iq, fs: float):
    """(locks, places searched, carrier offset) of a cut: what stage 3 calls when no verifier result is handed over."""
    return VERIFIER.locks(iq, fs)
