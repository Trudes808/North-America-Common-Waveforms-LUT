"""APCO P25 phase 1 C4FM, signature: the 48-bit frame sync 0x5575F5FF77FF at 4800 sym/s, 4-level FSK (+-600 / +-1800 Hz).

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, pattern in bluetooth_le.py):

  front_end(iq, fs)   resample to 48 kSps (10 samples per symbol), 20 kHz channel filter, bursts, carrier centring,
                      7.5 kHz filter, discriminator, the mean frequency of each burst removed (nacw.core.dsp.fsk), on
                      NumPy or CuPy
  search(fe)          mid-symbol means at the 10 sampling phases; each symbol sliced into its two dibit bits (sign: the
                      first bit, 1 for a negative level; magnitude: the second bit, 1 for an outer level, threshold =
                      the mean |frequency| of the burst symbols at that phase, which is the 1200 Hz boundary of
                      equiprobable C4FM levels); the 48 bits of the frame sync (24 outer symbols) searched with at most
                      SYNC_MAX_ERR bit errors at every symbol position and phase inside the bursts, for both polarities
                      (nacw.core.dsp.correlate.hard_pattern_search); hits of one frame merged
  VERIFIER            P25Phase1Verifier: verified when the hits are too many for chance, with the deviation of their
                      sync symbols (outer level 1000-2800 Hz) and the frame structure measured
  hit_events(fe, ..)  one core.types.Event per frame sync (phase 5F): its frame (from the sync to the next sync of the
                      same burst, or the burst's end, at most one LDU), on the burst's own carrier, OCCUPIED_HZ wide;
                      stats = sample and burst, so bound_events recounts the microslot-grid spacings of any subset

False alarm: a window matches when its 24 sign bits and 24 magnitude bits differ from the sync in at most K = 4 places.
Under noise or a foreign signal, a sign bit matches with probability r_eff = max(r, 1 - r) and a magnitude bit (always
1 in the sync) with q_eff = max(q, 1/2), r and q being the fractions of negative and of outer decisions measured in
the bursts (for an equiprobable 4-level signal or noise both are <= 1/2, and p = V(48, 4) / 2^48 = 10^-9.12; a
2-level FSK at the outer deviation gives q -> 1 and leaves only the 24 sign bits). Phase 17V: q is also measured in the
frames themselves, against each sync's own outer level (payload_outer): the band's threshold, the mean level, hides a
2-level signal (random 2-FSK at 4800 Bd verified in 8 of 124 trials). N = windows inside bursts x 10
phases x 2 polarities; P(>= k distinct hits) <= (N p)^k / k!. Timing coincidence: P25 data units are whole numbers
of 36-dibit microslots (HDU 396, LDU1 / LDU2 864, TDU 72, TDULC 216, TSDU 180 / 288 / 360 dibits), so consecutive
frames of one transmission start 360 m samples apart; for chance hits that happens within +-3 samples with probability
7 / 360 per spacing, so m aligned spacings among k - 1 multiply the bound by C(k - 1, m) (7 / 360)^m.
Measured (2026-12): on 200 noise records of 0.5 s (9.5 M windows) the best window had 7 bit errors (the bound
expects 0.5 windows <= 6); on the frames of the eleven other waveforms at 20 dB on this channel (5 cases each) the
best windows had 5 errors (POCSAG / FLEX: 2-level FSK, q = 0.74-0.86, so q_eff weakens their windows to the sign
bits; their deviation, 4.5-4.8 kHz, is also outside the outer-level range), 7 (Itron ERT), 8 (DMR: its syncs are
>= 9 sign bits from this one), >= 9 for the others; no hit with <= 4 errors anywhere.
Measurements: carrier offset, symbol rate from the spacing of the farthest hits of one burst, outer / inner
deviation and their ratio (nominal 1800 / 600 Hz = 3), sync spacings and the data units they fit, the status dibit
inside the NID. The NID BCH stays in stage 3.
C4FM or CQPSK (wave 3E): the discriminator reads the frame syncs of a simulcast site's linear modulation as well. The sync is a known waveform in either modulation; the one that explains
more of the syncs' energy (modulation_fit) is the one sent, and this verifier takes a signal only where that is C4FM. The other is p25_phase1_lsm's. The code of both is nacw/core/p25/.

Sources: TIA-102.BAAA-A 8.1 (frame sync, Table 8-1), 9.2 (symbol mapping and deviation, Table 9-1), 8.2 / 8.4 (status
symbols every 70 bits, data-unit lengths); op25 frame_sync_magics.h (P25_FRAME_SYNC_MAGIC 0x5575F5FF77FF),
p25_framer.cc (max_frame_lengths HDU 792, TDU 144, TSDU 720 bits); MMDVMHost P25Defines.h (HDR 99, LDU 216, TERM 18,
TERMLC 54, TSDU 45 bytes; status bits 70 / 71, every 72 bits).
"""
from __future__ import annotations

from ...core.extent import FRAMES, STANDARD, Extent
from ...core.p25.frames_verify import (  # noqa: F401  the engine, under the names it had here
    CQPSK_ROLLOFF, DEV_INNER_HZ, DEV_OUTER_HZ, DIBIT_LEVEL, DISC_CUT_HZ, DU_DIBITS, FIT_OFFSETS_HZ, FIT_SPAN, FS_DIBITS, FS_SIGN, FS_SYMBOLS,
    GRID_TOL, LOG10_2, MAX_FRAME_DIBITS, MERGE_SYM, MODULATION, N_AFTER, N_NEAR, OCCUPIED_HZ, OUTER_RANGE_HZ, P25_FS, P25_RATE, P25_SPS,
    P25_SYMBOL_RATE, P_GRID, Phase1Verify, STATUS_PERIOD, SYNC_LEN, SYNC_MAX_ERR, SYNC_PLANES, _dc_at, _fits_from, _measure_from, _measure_hits,
    _merge, _pick, band_log10_p, bound_of, burst_offset_hz, frame_end, frame_structure, front_end, front_end_rows, grid_spacings, hit_events,
    in_noise, measure_fits, modulation_fit, payload_outer, search, search_rows, sync_waveforms, window_log10_p)
from ..base import Verifier

WAVEFORM_ID = "p25_phase1"


class P25Phase1Verifier(Phase1Verify, Verifier):
    """P25 phase 1 C4FM: 48-bit frame sync (<= 4 bit errors) with C4FM deviation, frame structure measured."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1 (C4FM)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 6.0
    signature = ("48-bit frame sync 0x5575F5FF77FF (24 outer dibits, <= 4 of 48 bit errors) at 4800 sym/s, 4-level FSK "
                 "with outer deviation 1000-2800 Hz (nominal +-1800 / +-600 Hz); sync spacing on the 36-dibit microslot grid")
    false_alarm = ("union bound P(>= k frames) <= (N p)^k / k!, N = 24-symbol windows inside bursts x 10 phases x 2 "
                   "polarities, p = P(<= 4 of 48 bits differ) with sign bits matching w.p. max(r, 1 - r) and magnitude "
                   "bits w.p. max(q, 1/2) measured on the bursts and on the symbols around each sync against its own outer level (V(48,4) / 2^48 = 10^-9.1 for 4-level C4FM or noise); "
                   "x C(k - 1, m) (7 / 360)^m for m spacings on the microslot grid; measured: best window 7 errors on 200 "
                   "noise records of 0.5 s (9.5 M windows), 5 on POCSAG / FLEX frames (2-level FSK, q 0.74-0.86), >= 7 on "
                   "the other waveforms at 20 dB")
    sources = ("TIA-102.BAAA-A 8.1, 8.2, 9.2", "op25 frame_sync_magics.h / p25_framer.cc", "MMDVMHost P25Defines.h")

    evidence_form = "events"            # one event per frame sync (its frame, its burst's carrier); stats for the grid
    extent = Extent(STANDARD, 8.1e3, "emission designator 8K10F1E (C4FM, TIA-102.BAAA)", FRAMES, "frames from their sync, up to 180 ms", join_s=0.19)
    row_bytes_factor = 7.0           # measured: device memory a call holds per byte of its rows

    def verify_iq(self, iq, fs, fc):
        return self.one_record(iq, fs, fc)


VERIFIER = P25Phase1Verifier()
