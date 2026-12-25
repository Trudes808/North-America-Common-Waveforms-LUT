"""P25 phase 1 from a simulcast site (LSM, CQPSK): the frames of p25_phase1 to the same checks and fields.

The verifier (stage2_verify/waveforms/p25_phase1_lsm.py) hands over the phase steps of every symbol in the units of p25_phase1's slicer, so that module decodes them
(decode_p25): network id BCH(63,16) -> NAC and data unit, TSBKs of a control channel (trellis, CRC-16) -> WACN, system, RFSS and site, link control and encryption
sync words (Reed-Solomon). Checks, integrity bits and payload state are those of p25_phase1. The variant names the modulation.
Unit and talk-group numbers are not returned.
Sources: those of p25_phase1; TIA-102.BAAA-A 9.3 (CQPSK).
"""
from __future__ import annotations

from ...core.p25.frames_demod import Phase1Demod
from ...stage2_verify.waveforms import p25_phase1_lsm as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


class P25Phase1Lsm(Phase1Demod, Demodulator):
    """P25 phase 1 CQPSK: p25_phase1's decode behind the differential phase detector."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1, simulcast (LSM / CQPSK)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("NID BCH(63,16,23) + DUID parity bit (48 check bits, <= 6 corrections), CRC-16 per TSBK / PDU header, Reed-Solomon words of HDU, LDU1, LDU2 and TDULC; each "
                 "frame's checks count with its 48-bit frame sync net of the windows of the sync search")
    open_fields = ("carrier_offset_hz", "frame_syncs", "nid_ok", "nids", "nac", "duids", "tsbks", "wacn", "system_id", "rfss_id", "site_id", "adjacent_sites", "control_channels",
                   "iden_up", "algid", "kid")
    encryption = "ALGID and key id of the HDU / LDU2 encryption sync; else the protected bit of the link control; on a control channel the TSBK protected flag; 'not read' otherwise"
    sources = ("TIA-102.BAAA-A", "TIA-102.AABB / AABC", "op25 p25p1_fdma.cc")
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    modulation_name = "P25 phase 1 LSM"
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = P25Phase1Lsm()
