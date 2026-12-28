"""EDACS control channel: 9600 bit/s two-level (Gaussian) FSK, 288-bit frames of 30 ms, each opened by 16 dotting bits, a 16-bit Barker field and 16 dotting bits (5555 5712 5555).
Search and bound: core.trunk.verify. Only the Barker field counts: dotting is what an idle data link sends too. N = 8 bit phases x 288 places x 2 polarities (4608) a second: two distinct frames
with the field whole are 32 bits against 12.2 of search, 10^-6. The 4800 bit/s narrow-band variant is not searched for: its frame has one public description only."""
from __future__ import annotations

from ...core.dsp.frame_train import Frame
from ...core.fec import edacs as fec
from ...core.trunk.verify import TrunkControlVerifier, stretch

WAVEFORM_ID = "edacs_control"
RATE = 9600.0
WIDTH_HZ = 12.4e3
LEAD = 16


class EdacsVerifier(TrunkControlVerifier):
    waveform_id = WAVEFORM_ID
    name = "EDACS control channel"
    what = "EDACS control channel"
    bandwidth_hz = 25e3
    occupied_hz = WIDTH_HZ
    rate, sps, step, cuts = RATE, 8, 1, (15e3, 9e3)
    frame = Frame(length=fec.FRAME, sync=tuple(int(b) for b in fec.SYNC48[LEAD: 2 * LEAD]), max_err=2.0, differ=40, stretch=32, lead=LEAD)
    min_duration_s = 0.1
    signature = "the 16-bit Barker field 5712 every 288 bits at 9600 bit/s, over frames that differ from one another"
    false_alarm = ("N V(16 m, e) / 2^(16 m) for m distinct frames of a second with e wrong bits in their Barker fields (at most two a frame on average), N = 8 bit phases x 288 places x 2 "
                   "polarities x seconds x channels; the 32 dotting bits beside the field and frames that repeat count for nothing")
    sources = ("US 5,864,762", "US 4,939,746", "US 7,546,135")
    extent = stretch(WIDTH_HZ, "12.4 kHz (sigidwiki, EDACS wideband)")


VERIFIER = EdacsVerifier()


def search(iq, fs: float):
    """(locks, places searched, carrier offset) of a cut: what stage 3 calls when no verifier result is handed over."""
    return VERIFIER.locks(iq, fs)
