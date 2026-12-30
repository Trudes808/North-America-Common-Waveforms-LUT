"""4.9 GHz band (47 CFR 90 subpart Y), clause 17 OFDM at 10 MHz channel spacing. Stage-3 demodulator: the frame check sequence (CRC-32) of every frame the verifier found (nacw.core.wifi.half_clock).
Returned: channel width, rates, lengths, counts. Never an address, a header field or a body.
"""
from __future__ import annotations

import time

from ...core.wifi import half_clock as hc
from ...stage2_verify.waveforms import public_safety_4940 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


class PublicSafety4940Demodulator(hc.HalfClockDecodePart, Demodulator):
    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    channels_hz = s2.CHANNELS_HZ
    step_hz = s2.STEP_HZ
    integrity = "frame check sequence CRC-32 of a whole frame, net of the frames tried; a frame of one repeated octet does not count"
    open_fields = ("width_mhz", "fcs_per_rate", "octets", "frames_ok")
    encryption = "not read: neither the header nor the body of a frame is looked at"
    sources = s2.VERIFIER.sources

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        fe = self.handed(ver, fc, fs)
        return self.read([s2.search(iq, fs) if fe is None else fe], [fc], t0)[0]


DEMODULATOR = PublicSafety4940Demodulator()
