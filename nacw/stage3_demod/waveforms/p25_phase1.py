"""APCO P25 phase 1 C4FM: NID BCH(63,16) -> NAC / DUID, then per data unit: TSBKs (trellis 1/2 + CRC-16) -> WACN /
system / RFSS / site / channels, PDU header (trellis 1/2 + CRC-16), HDU (Golay(18,6) + RS(36,20,17)) and LDU2 encryption
sync (Hamming(10,6) + RS(24,16,9)) -> MI / ALGID / KID, LDU1 / TDULC link control (RS(24,12,13)) -> talkgroup, source,
service options.

Stage-3 demodulator. It takes the frame syncs the verifier found (stage2_verify/waveforms/p25_phase1.py: front end,
hard-decision 48-bit sync search) and, without searching again, slices each frame at the hit's sampling phase: the
24 sync symbols give the frame's own level scale and DC (least squares on +-3), status dibits (every 36th) are
removed, the 64-bit NID is BCH-decoded and the data unit it announces is decoded at its fixed layout. Without a
verifier result it runs the stage-2 front end and search itself.

Checks, per frame, each counted net of the corrections it made:
  * NID: BCH(63,16,23) + the DUID parity bit = a (64,16) code with 48 check bits; e <= 6 errors corrected (the
    parity bit included): 48 - log2 V(64, e) bits (nacw.core.fec.p25_fec.nid_decode_bits; 21.7 at e = 6).
  * TSBK and PDU header: CRC-16, 16 bits per block (the trellis is decoded by Viterbi; its own redundancy is not
    counted).
  * HDU RS(36,20,17), LDU2 RS(24,16,9), LDU1 / TDULC RS(24,12,13): (n - k) 6 - log2 V_64(n, e) bits after e symbol
    corrections (nacw.core.fec.rs.decode_bits); the inner Golay / Hamming words are decoded but not counted.
  Each is tried once on its frame (the hit's phase and polarity, the fixed layout of the data unit the NID names; the
  TSBKs block by block until a CRC fails or the last-block flag): m = 1. Every check attempted is counted in n_tried.
Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py per frame, nacw/core/lmr_joint.py): every check
is tied to the frame the verifier LOCATED by its frame sync (<= 4 of 48 bits, both polarities), whose per-window term
is the verifier event's log10_p, 2 p with p = window_log10_p(q_eff, r_eff) at the band's slicer statistics (stage2
band_log10_p; the microslot-grid factor of the verifier's bound is not used): s = -log2 (2 p) = 29.3 bits at q, r <= 1/2
(p = V(48, 4) / 2^48: equiprobable C4FM, noise), 26-28 bits on the test transmitter at 22 dB (outer fraction q a
little above 1/2), down to 9.3 for 2-level FSK (sign bits only). The checks of one frame are one joint event: C = the
sum of its passed checks' bits, and k such frames among the N windows of the verifier's whole search (24-symbol windows
inside the bursts x 10 phases, search()'s second value) are worth sum (C + s) - log2 C(N, k). The NID alone is >= 21.7
bits, as a BLE CRC-24 at 3 phases (22.4), so every frame with a passed NID carries its sync term (above the floor
JOINT_MIN_CHECK_BITS = 16 of stage3_demod.base: random content passes a NID with 2^-22.9 per frame). One frame of the test transmitter (N about 23000 windows in its 0.5 s, s = 27.0) whose only check is
a clean NID is worth 48 + 27.0 - 14.5 = 60.5 bits (before: 48 - log2 7 = 45.2 among its 7 checks); a NID with 6
corrections 21.7 + 27.0 - 14.5 = 34.2, where the integrity form gave 21.7 - log2(tried), never 24; a control-channel
TSDU with its NID and one TSBK 76.4 (before 55.8 among 25 checks).
  Events (phase 5F): one per check that passed, in the order counted (NID, each TSBK, PDU header, RS word), over its
  frame (the sync to the end of the data unit its DUID names) on the burst's carrier, with its bits; the NID carries the
  NAC, a network / RFSS status TSBK its WACN / system / RFSS / site as identity. stats["frame"] = the hit's sample,
  stats["check_tries"] = 1; the NID event carries the frame's sync term (log10_p = the verifier event's: handoff
  "hit_log10_p", or band_log10_p + log10 2 of the own search), the others None. search = {"tried": the checks tried,
  "windows": N}; check_events: the figure above, ok with one NID among the events.
Payload: ALGID of the HDU / LDU2 (0x80 clear, anything else encrypted: 0x81 DES-OFB, 0x84 AES-256, 0xAA ADP), else the
P (protected) bit of the service options of an LDU1 / TDULC link control, else on a control channel the protected bit
of the TSBKs (the signalling itself; a grant's service options are reported as the granted call's protection); "not
read" when none of these was decoded.
Legacy defects fixed: the NID was accepted only with an exact BCH remainder and with an even-parity 64th bit, which
is not the standard's bit (TIA Table 19: XOR of the two low DUID bits), so every NID of a NAC / DUID pair whose
codeword parity differs was rejected (on air, 2026-11 sweep: the 11 TSDUs of the NAC 910 control channel at 464.550
MHz, the 9 TSDUs of the NAC 137 control channel at 851.3875 MHz, the 22 TDULCs at 852.4125 MHz); its integrity was
counted net of the bursts with a sync, not of the frames tried.
Sources: TIA-102.BAAA-A (CAI: 5-9), TIA-102.AABB / AABC (TSBK formats and opcodes); op25 p25p1_fdma.cc, p25_framer.cc,
op25_imbe_frame.h; MMDVMHost P25Data.cpp, P25Trellis.cpp, RS634717.cpp; sdrtrunk tsbk/standard/osp/*.java,
LDU2Message.java, HDUMessage.java, CRCP25CCITTTest.java (see nacw/core/fec/p25_fec.py for the code tables).
"""
from __future__ import annotations

from ...core.p25.frames_demod import (  # noqa: F401  the engine, under the names it had here
    ALGIDS, DU_SPAN_DIBITS, Decoded, ES_STARTS, FRAME_SYM, P25_BCH_GEN, P25_DUID, P25_FS, Phase1Demod, RS_MAX, STATUS_IDENTITY, TSBK_NAMES,
    TSDU_DIBITS, _fields, _frames, _ldu_hexbits, _long_enough, _payload, _rs, data_symbols, decode_hdu, decode_ldu, decode_p25, decode_pdu_header,
    decode_tdulc, decode_tsdu, dibits_to_bits, hard_dibits, normalise, p25_strip_status, parse_lc, parse_tsbk, resolve_channel)
from ...stage2_verify.waveforms import p25_phase1 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


class P25Phase1(Phase1Demod, Demodulator):
    """P25 phase 1 C4FM: NID, TSBKs of a control channel, PDU headers, HDU / LDU encryption sync and link control."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1 (C4FM)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("NID BCH(63,16,23) + DUID parity bit (48 check bits, <= 6 corrections), CRC-16 per TSBK / PDU header, "
                 "RS(36,20,17) HDU, RS(24,16,9) LDU2, RS(24,12,13) LDU1 / TDULC; net of corrections; each frame's checks "
                 "count with its 48-bit frame sync (29.3 bits for C4FM) net of the windows of the sync search")
    open_fields = ("carrier_offset_hz", "frame_syncs", "nid_ok", "nids", "nac", "duids", "tsbks", "wacn", "system_id",
                   "rfss_id", "site_id", "adjacent_sites", "control_channels", "iden_up", "grants", "pdu_headers", "hdu",
                   "ess", "algid", "kid", "mi", "link_control", "tgid", "source_id")
    encryption = ("ALGID (0x80 clear; 0x81 DES-OFB, 0x84 AES-256, 0xAA ADP, ...) and key id of the HDU / LDU2 encryption "
                  "sync; else the protected bit of the link-control service options; on a control channel the TSBK "
                  "protected flag; 'not read' otherwise")
    sources = ("TIA-102.BAAA-A", "TIA-102.AABB / AABC", "op25 p25p1_fdma.cc", "MMDVMHost P25Data.cpp / P25Trellis.cpp",
               "sdrtrunk module/decode/p25/phase1")
    evidence_form = "events"            # one event per check that passed (NID, TSBK, PDU header, RS word) with its bits
    joint_form = True                   # per frame: the NID event carries the frame's sync term (module docstring)
    stage2 = s2.VERIFIER
    modulation_name = "P25 phase 1 C4FM"
    subscribers = True

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = P25Phase1()
