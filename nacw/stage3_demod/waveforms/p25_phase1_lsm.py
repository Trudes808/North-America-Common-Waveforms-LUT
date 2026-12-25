"""P25 phase 1 from a simulcast site (LSM, CQPSK): the frames of p25_phase1 to the same checks and fields.

The verifier (stage2_verify/waveforms/p25_phase1_lsm.py) hands over the phase steps of every symbol in the units of p25_phase1's slicer, so that module decodes them
(decode_p25): network id BCH(63,16) -> NAC and data unit, TSBKs of a control channel (trellis, CRC-16) -> WACN, system, RFSS and site, link control and encryption
sync words (Reed-Solomon). Checks, integrity bits and payload state are those of p25_phase1. The variant names the modulation.
Sources: those of p25_phase1; TIA-102.BAAA-A 9.3 (CQPSK).
"""
from __future__ import annotations

from ...stage2_verify.waveforms import p25_phase1_lsm as s2
from .p25_phase1 import P25Phase1

WAVEFORM_ID = s2.WAVEFORM_ID


class P25Phase1Lsm(P25Phase1):
    """P25 phase 1 CQPSK: p25_phase1's decode behind the differential phase detector."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1, simulcast (LSM / CQPSK)"
    min_snr_db = 0.0
    stage2 = s2.VERIFIER
    modulation_name = "P25 phase 1 LSM"
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = P25Phase1Lsm()
