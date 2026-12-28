"""4.9 GHz band, clause 17 OFDM at 10 and 5 MHz channel spacing: the frame check sequence (CRC-32) of every frame the verifier found (nacw.core.wifi.clocked). Returned: channel width, rates,
lengths, counts. Never an address, a header field or a body.
"""
from __future__ import annotations

from ...core.wifi import clocked
from ...stage2_verify.waveforms import public_safety_4940 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


class PublicSafety4940Demodulator(clocked.ClockedDecode, Demodulator):
    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    plan = s2.PLAN
    integrity = "frame check sequence CRC-32 of a whole frame, net of the frames tried; a frame of one repeated octet does not count"
    open_fields = ("width_mhz", "fcs_per_rate", "octets", "frames_ok")
    encryption = "not read: neither the header nor the body of a frame is looked at"
    sources = s2.VERIFIER.sources

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.decode_one(s2.search, iq, fs, fc, ver)


DEMODULATOR = PublicSafety4940Demodulator()
