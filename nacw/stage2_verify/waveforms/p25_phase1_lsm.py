"""APCO P25 phase 1 from a simulcast site (LSM, CQPSK), signature: the frame sync 0x5575F5FF77FF of phase 1 in the phase steps of a linear
4800 sym/s modulation.

Stage-2 verifier. The bits, the frames and the sync search are p25_phase1's (that module's docstring); three things are not:

  front_end(iq, fs)   resampling and centring as there, the whole record one piece, then CHANNEL_CUT_HZ after the 7.5 kHz filter and no discriminator
  soft_symbols(..)    the phase change over one symbol at each of the 10 sample phases (nacw.core.dsp.dqpsk), the carrier offset taken out by the fourth
                      power, which is one value for +-45 and +-135 degrees. Expressed as the mean frequency over the symbol, 135 degrees in 1 / 4800 s is 1800 Hz: the
                      levels of C4FM, so that p25_phase1's search, slicer, measurements and bound hold as they are
  modulation_fit      (p25_phase1) what tells the two modulations apart, measured on the frame syncs found: the sync is a known waveform in either modulation, and the
                      one that explains more of the syncs' energy is the one sent. This verifier takes a signal where that is CQPSK, p25_phase1 one where it
                      is C4FM: a P25 signal is one or the other

                      A sync of which neither explains FIT_MIN is none: beside a line of a clock comb the phase steps of the noise made two of them 4 bits wrong at most (10^-5.1 by the bound
                      below, on a recording at 444.065 MHz), and the waveform explained 0.11 and 0.13 of their energy

False alarm: p25_phase1's bound (2 N p)^k / k! x C(k - 1, m) (7 / 360)^m with the shares of outer and of negative steps measured on the bursts and beside each sync; the
modulation is a condition and is not in the number.

Sources: TIA-102.BAAA-A 8.1, 9.2, 9.3 (CQPSK: the phase steps of Table 9-2, H(f)); op25 p25_demodulator (CQPSK chain: differential detector, 45-degree slicer).
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import dqpsk
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import FskFront, fsk_front_end, lowpass
from ...core.extent import FRAMES, STANDARD, Extent
from ...core.p25 import frames_verify as p1
from ..base import Verifier

WAVEFORM_ID = "p25_phase1_lsm"
HZ = p1.P25_SYMBOL_RATE / (2 * np.pi)                 # Hz of a phase step of 1 rad per symbol
CHANNEL_CUT_HZ = 3.0e3                                 # 3.0 / 3.6 / 4.0 / 4.5 kHz tried: at 0 to 2 dB 3.0 finds the most, from 6 dB up all are equal
# no burst search: two sites beat, and in a fade the power falls to the level a burst search takes for the floor. No group is as long as a year: the record is one piece
FRONT = dict(pre_cut=20e3, smooth_s=2e-3, min_len_s=3e7, gap_s=0.0, post_cut=7.5e3, dc="none")
FIT_MIN = 0.25                                         # genuine syncs: 0.28 and more at 0 dB in 12.5 kHz (136), 0.43 and more at 15 dB; 0.07 to 0.18 on lines with noise beside them
END_STEP, END_RUN, END_DROP = 12, 20, 0.05               # 0.25 ms, 5 ms, -13 dB
END_READS = p1.MAX_FRAME_DIBITS * p1.P25_SPS // END_STEP
SYNC_READS = p1.SYNC_LEN * p1.P25_SPS // END_STEP
OCCUPIED_HZ = 8.7e3                                    # 8K70D1W


def front_end(iq, fs: float) -> tuple[FskFront, object]:
    """(front end, soft symbols (10, n_sym) in Hz) of one record; the offset the fourth power found is the DC of every burst."""
    fe = fsk_front_end(iq, fs, p1.P25_RATE, **FRONT)
    y = lowpass(fe.y, fe.fs, CHANNEL_CUT_HZ)
    soft, ns, off, _ = dqpsk.soft_symbols(y[None, :], [fe.n], dqpsk.burst_mask(y, fe.start, fe.end), p1.P25_SPS,
                                         p1.P25_SPS * dqpsk.mean_turn(fe.y[None, :], [fe.n]))
    fe.dc = np.full(len(fe.start), float(off[0]) * HZ)
    return fe, soft[0, :, : int(ns[0])] * np.float32(HZ)


def front_end_rows(X, nv, fs: float) -> tuple["fr.FskRows", "fr.SoftRows"]:
    b = fr.front_end_rows(X, nv, fs, p1.P25_RATE, **FRONT)
    y = fr.lowpass_rows(b.y, b.n, b.fs, CHANNEL_CUT_HZ)
    soft, ns, off, _ = dqpsk.soft_symbols(y, b.n, dqpsk.burst_mask_rows(b), p1.P25_SPS, p1.P25_SPS * dqpsk.mean_turn(b.y, b.n))
    b.dc = [np.full(len(s), float(o) * HZ) for s, o in zip(b.bt.start, off)]
    return b, fr.SoftRows(soft * np.float32(HZ), ns, p1.P25_SPS, 1)


def _ends_from(hits: list[dict], p: np.ndarray) -> None:
    """Where the carrier of every sync goes off: the first END_RUN reads of its power (|y|^2 every END_STEP samples from the sync on) below END_DROP of the sync's."""
    for h, v in zip(hits, p):
        ref = float(np.nanmean(v[: SYNC_READS])) * END_DROP
        low = np.convolve(np.nan_to_num(v), np.ones(END_RUN) / END_RUN, "valid") < ref
        h["end"] = int(h["sample"] + (int(low[SYNC_READS:].argmax()) + SYNC_READS if low[SYNC_READS:].any() else len(v)) * END_STEP)


def search(iq, fs: float) -> tuple:
    """(front end, (frame syncs, windows, slicer statistics)) of one record: p25_phase1's search in the phase steps, the carrier's end behind every sync."""
    fe, soft = front_end(iq, fs)
    found = p1.search(fe, soft)
    hits = found[0]
    if hits:
        idx = np.array([h["sample"] for h in hits])[:, None] + END_STEP * np.arange(END_READS)[None, :]
        _ends_from(hits, np.where(idx < fe.n, np.abs(to_host(fe.y[xp_of(fe.y).asarray(np.minimum(idx, fe.n - 1))])) ** 2, np.nan))
    p1.measure_fits(fe, hits)
    return fe, found


def search_rows(X, nv, fs: float) -> tuple:
    """(the rows' front end, search's second value of every row) on the device."""
    b, s = front_end_rows(X, nv, fs)
    found = p1.search_rows(b, s)
    hits = [(i, h) for i, f in enumerate(found) for h in f[0]]
    if hits:
        y = fr.fetch(fr.take_samples(b.y, [i for i, _ in hits], [h["sample"] for _, h in hits], b.n, END_READS, END_STEP))[0]
        _ends_from([h for _, h in hits], np.abs(y) ** 2)
    return b, found


class P25Phase1LsmVerifier(p1.Phase1Verify, Verifier):
    """P25 phase 1 CQPSK: 48-bit frame sync (<= 4 bit errors) in the phase steps, sent as a linear modulation."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1, simulcast (LSM / CQPSK)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 0.0
    signature = ("48-bit frame sync 0x5575F5FF77FF (<= 4 of 48 bit errors) in differential phase steps of +-135 degrees at 4800 sym/s, whose waveform fits CQPSK better "
                 "than C4FM; sync spacing on the 36-dibit microslot grid")
    false_alarm = ("p25_phase1's: (N p)^k / k!, N = 24-symbol windows inside bursts x 10 phases x 2 polarities, p from the shares of outer and negative steps "
                   "measured on the bursts and beside each sync (10^-9.1 at 1/2), x C(k - 1, m) (7 / 360)^m for m spacings on the microslot grid; the modulation is a condition, not counted")
    sources = ("TIA-102.BAAA-A 8.1, 9.2, 9.3", "op25 p25_demodulator", "op25 frame_sync_magics.h")
    occupied_hz = OCCUPIED_HZ
    evidence_form = "events"
    extent = Extent(STANDARD, 8.7e3, "emission designator 8K70D1W (CQPSK, TIA-102.BAAA)", FRAMES, "frames from their sync, up to 180 ms", join_s=0.19)
    extra_try = True                   # it shares its records with p25_phase1: pipeline.cascade.uses_try
    linear = True
    min_fit = FIT_MIN
    row_bytes_factor = 9.0             # 6.0 measured, 20 rows

    def rows_on_device(self, X, nv, fs, rows):
        b, found = search_rows(X, nv, fs)
        return self.batch_results(b, found, rows)

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe, found = search(iq, fs)
        return self._result(fe, *found, fc)


VERIFIER = P25Phase1LsmVerifier()
