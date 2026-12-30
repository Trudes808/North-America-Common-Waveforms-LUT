"""LoRa CSS (Semtech chirp spread spectrum: LoRaWAN US915 and every other LoRa user of 902-928 MHz), signature: runs of
consecutive symbol windows whose dechirped spectrum collapses into one bin, at one bandwidth / spreading-factor pair and
on one symbol grid; then, inside a run, the preamble (identical symbols), the sync word (two symbols offset by multiples
of 8 bins) and the start-of-frame down-chirps.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; front end: nacw/core/dsp/css.py):

  search(iq, fs)      the cut's carrier from its spectrum (the box centre when no band stands out); for every bandwidth
                      BW in 62.5 / 125 / 250 / 500 kHz the cut at 2 x BW, and for every SF 5..12 whose symbol fits the
                      record 4 times: windows of one symbol at 8 offsets of the symbol grid, folded dechirp spectra,
                      each window's p-value under noise (css.window_scores) and its purity (css.window_purity: share of
                      its power over the noise in the peak bin +-1); a HIT is a window with log10 p <= -3 and purity
                      >= 0.45; a RUN is >= 3 consecutive hits on one grid. Runs of one emission found under several grids
                      or hypotheses are one packet (the band it occupies picks the bandwidth, then the best bound); a
                      run of data symbols after a framed run's preamble / sync windows joins it. A packet counts only
                      when LoRa-structured: a frame (preamble + SFD) or >= 16 data symbols. Returns (packets, size).
  frame(...)          inside a packet: preamble (>= 4 identical symbols), sync word (the next two symbols, 8 x nibble
                      bins after the preamble bin), SFD (the next two windows dechirp as down-chirps) -> where the data
                      symbols start, for stage 3.
  VERIFIER            LoraVerifier: verified when the Poisson bound over the packets is below 1e-4.

False alarm, noise: the folded FFT bins of white Gaussian noise are i.i.d. Gamma(2); css.log10_p_window is exact for one
window and takes the union over its 2^SF bins (measured on 1.3e5 noise windows: 0.0096 of them at p <= 0.01). A packet of
n windows whose p-values multiply to pi has, at one start position and length, probability log10_gamma_tail(n, -ln pi)
(the product of n independent uniform p-values). Over the search: poisson_bound with N = sum over the hypotheses (BW, SF,
8 grid offsets) of W^2 (start positions x run lengths, W the windows of that hypothesis). The purity gate and the
structure rule only remove hits, so the bound holds as stated.
Other waveforms: a strong signal that follows the chirp for part of a window (FM with tone modulation, FSK, pulses) beats
the noise model, so the noise bound alone does not protect against it (without the two rules below 7 of the 31 other test
transmitters verified at 20 dB: BR/EDR, DMR, FLEX, FM broadcast, HD Radio, ERT, Mode S). What they do not have: (1) a
dechirped symbol is ONE tone, so most of a window's power over the noise sits in the peak bin and its neighbours (purity
0.42-0.9 for LoRa at -5 to 30 dB; most foreign hits 0.3 or less); (2) a LoRa packet is a frame (identical up-chirps, then
two down-chirps) or a long run of data symbols, whose values are random (phase 17V, lora_structured: a chirp repeated with a
period near the symbol's verified in 13 of 84 trials); (3) without the chirp nothing of it is left (follows_anything:
keyed and stepped carriers at SF 5, 2 of 1,000 draws of 2026-12-28, down to 10^-222). Measured on the negative sets (tests/test_negative_sets.py: 0 of 31 at 20
dB, 0 of 25 noise records) and on the real ISM 900 tracks (none of the 9.6 kbit/s FSK hopper's bursts verifies).

Measured: bandwidth, SF, symbol count, carrier offset (spectrum), preamble length, sync word, SFD.

Sources: Semtech AN1200.22 (LoRa modulation basics: symbol = 2^SF / BW, chirp slope BW^2 / 2^SF); LoRa Alliance RP002-1.0.4
(US902-928 channel plan); gr-lora_sdr (EPFL, J. Tapparel; lib/modulate_impl.cc: preamble up-chirps, sync word symbols
((sw & 0xF0) >> 4) << 3 and (sw & 0x0F) << 3, 2.25 down-chirps; lib/fft_demod_impl.cc: dechirp by the conjugate base
chirp, value = argmax - 1); checked on two real transmissions (62.5 kHz SF7, sync 0x12, 32-symbol preamble).
"""
from __future__ import annotations

import numpy as np

from ...core.backend import xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.lora_search import (  # noqa: F401  (the search; stage 3 and the tests use it through this module)
    BWS, CHUNK_ELEMENTS, GRID, HIT_LOG10_P, LONG_RUN, PRE_MIN, PURITY_MIN, RUN_MIN, SFS, STEPS_ALIKE_MAX, SYNC_WORDS, WINDOW_FLOOR, _dedupe_batch, _frame_batch, _groups, _hypotheses, _link, _scan, _scan_all, ldro, lora_structured, packet_events, packet_log10_p, packet_log10_p_sum, search, search_batch,
)
from ...core.extent import BURST, DECODED, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, poisson_bound

WAVEFORM_ID = "lora_us915"

class LoraVerifier(fr.DeviceRows, Verifier):
    """LoRa CSS: dechirped symbol runs at one BW / SF, preamble, sync word, SFD."""

    waveform_id = WAVEFORM_ID
    name = "LoRa CSS (LoRaWAN US915 and other LoRa in 902-928 MHz)"
    bandwidth_hz = 500e3
    oversample = 2.5
    centre_rule = "box"
    min_snr_db = -10.0
    cost = 6.0
    signature = ("runs of >= 3 consecutive symbol windows whose dechirped spectrum (2 samples per chip, pre- and post-wrap "
                 "halves folded) puts its power in one of 2^SF bins, at one BW (62.5 / 125 / 250 / 500 kHz) and SF (5-12), "
                 "on one symbol grid; inside a run the preamble, sync word and the 2.25 down-chirps")
    false_alarm = ("per window: union over 2^SF bins of P(Gamma(2) / mean of 2^SF - 1 other Gamma(2) > x) (exact for white "
                   "noise); per packet: gamma tail of the product of its window p-values; poisson_bound over the packets "
                   "with N = sum over BW x SF x 8 grid offsets of W^2 (starts x lengths). Other waveforms: hits need purity "
                   ">= 0.45 and a packet a frame (preamble + SFD) or >= 16 data symbols that neither repeat one value nor advance by "
                   "one step (a repeated sweep does), and that collapse with this chirp only, not with the opposite one or with none; 0 verified of 31 other test "
                   "transmitters at 20 dB and of 25 noise records")
    sources = ("Semtech AN1200.22 LoRa modulation basics", "LoRa Alliance RP002-1.0.4 US902-928",
               "gr-lora_sdr (EPFL): modulate_impl.cc, fft_demod_impl.cc")
    evidence_form = "events"            # one event per LoRa packet (run of dechirped symbols), log10_p its own bound
    extent = Extent(DECODED, 0.0, "the spreading bandwidth the packet was dechirped at", BURST, "first preamble symbol to the last data symbol, to one symbol")

    row_bytes_factor = 12.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        cp = xp_of(X[0])
        x = cp.zeros((len(X), int(nv.max())), dtype=cp.complex64)
        for i, (y, n) in enumerate(zip(X, nv.tolist())):
            x[i, :n] = y[:n]
        return self.verify_batch(x, fs, [r.fc for r in rows], n_valid=nv)

    def verify_iq(self, iq, fs, fc):
        return self.verify_batch(iq, fs, [fc])[0]

    def verify_batch(self, x, fs: float, fcs, n_valid=None) -> list:
        """Batched stage 2: rows of x ((R, N) or (N,), NumPy or CuPy) cut at fs around carriers fcs (R,), valid lengths
        n_valid (R,): one VerifyResult per row (times relative to the row's start), the device state shared by their
        handoffs (stage 3 decodes the whole batch from it without searching again)."""
        x2 = x if x.ndim == 2 else x[None, :]
        packets, st = search_batch(x2, fs, n_valid)
        fcs = np.broadcast_to(np.asarray(fcs, dtype=np.float64), (x2.shape[0],))
        return [self._result_of(packets[r], st, r, float(fcs[r])) for r in range(x2.shape[0])]

    def _result_of(self, packets: list[dict], st: dict, r: int, fc: float):
        f_off = float(st["f_off"][r])
        batch = {} if st["xp"] is np else {"_batch": st}      # stage 3 decodes the rows of one device call together
        events = packet_events(packets, fc, f_off)
        search_size = {"n": float(st["n"][r])}
        meas = {"carrier_offset_hz": round(f_off), "packets": len(packets), "dechirp_runs": int(st["runs"][r])}
        if not packets:
            return self.result(None, 0.0, "no dechirped symbol run", meas, {"_packets": [], "f_off": f_off, "_state": st, "_row": r, **batch},
                               events=events, search=search_size)
        best = packets[0]
        fr = best["frame"]
        sw = fr.get("sync_word")
        good = [p for p in packets if poisson_bound([p["log10_p"]], search_size["n"]) <= VERIFY_MAX_LOG10_PFA]
        meas.update({"bw_hz": best["bw"], "sf": best["sf"], "symbols": int(best["n"]), "preamble_symbols": fr.get("preamble", 0),
                     "sync_word": (f"0x{sw:02X}" if sw is not None else None), "sfd": bool(fr.get("sfd", False)),
                     "t_s": round(best["t0"], 4), "verified_packets": len(good)})
        pfa = self.bound_events(events, search_size)
        ev = (f"LoRa {best['bw'] / 1e3:g} kHz SF{best['sf']}: {best['n']} dechirped symbols"
              + (f", preamble of {fr['preamble']}" if fr.get("preamble") else "")
              + (f", sync word 0x{sw:02X} ({SYNC_WORDS.get(sw, 'other')})" if sw is not None else "")
              + (", SFD" if fr.get("sfd") else "") + f"; {len(packets)} packet(s), log10 Pfa {pfa:.1f}")
        handoff = {"_packets": packets, "f_off": f_off, "packets": len(packets), "runs": st["runs"][r], "_state": st, "_row": r, **batch}
        return self.result(pfa, score=float(-pfa), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=search_size)


VERIFIER = LoraVerifier()
