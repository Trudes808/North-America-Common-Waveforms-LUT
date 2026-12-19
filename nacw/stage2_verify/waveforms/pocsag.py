"""POCSAG (ITU-R M.584-2 Annex 1), signature: the 32-bit sync codeword 0x7CD215D8 at 512 / 1200 / 2400 bit/s, with
the batch structure (the next sync codeword exactly 544 bits later) and the bit-reversal preamble as coincidences.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; pattern: waveforms/bluetooth_le.py):

  front_end(iq, fs)   76.8 kHz discriminator, bursts, per-burst DC (nacw.core.dsp.paging_fe), NumPy or CuPy
  search(fe)          at each rate, every bit phase (step sps / 8) and both polarities: the sync codeword with at most
                      2 errors (the anchor); then, at the anchor's phase and polarity, the 64 bits before it against
                      the alternating preamble and the positions k x 544 bits after it (k = 1 .. 16) against the sync
                      codeword again. One chain per transmission. Returns (chains, windows searched).
  VERIFIER            PocsagVerifier: verified when the best chain's bound is below 1e-4.

False alarm (random bits; every term a fixed threshold, so their product bounds the joint event):
  log10 Pfa = log10(N p(32, 2))                         anchor: N = 32-bit windows of the record, summed over the three
                                                        rates x bit phases x 2 polarities; p(n, e) = ball(n, e) / 2^n
            + log10(2 p(64, 8))          if present     preamble: the 64 bits before the anchor within 8 errors of one of
                                                        the two alternating patterns
            + log10(C(M, m) p(32, 3)^m)  if m >= 1      batch structure: m of the M = min(16, record / 544) positions
                                                        k x 544 bits after the anchor hold the sync within 3 errors
            + log10(2 (M + 1))                          the evidence types (with / without preamble, m = 0 .. M) chosen
                                                        after the fact
  log10 p(32, 2) = -6.9, p(32, 3) = -5.9, p(64, 8) = -9.6. A 2 s record holds N ~ 2.7e5 windows: the anchor alone
  is -0.7 (not verified on its own in any record longer than ~10 ms), with the preamble -10.0, with the preamble and
  the next batch's sync -15.6, with the next sync but no preamble -6.3.
Measured: bit rate (zero-crossing regression over the 64 preamble bits when present; else only the rate searched),
deviation (mean |discriminator| over the sync bits), carrier offset (PSD centroid + burst DC), polarity.

Sources: ITU-R M.584-2 Annex 1 (preamble >= 576 reversals, batch = sync + 8 frames x 2 codewords, sync codeword table
1, idle codeword table 2, BCH(31,21) generator, even parity, 512 / 1200 / 2400 bit/s); multimon-ng pocsag.c (commit
4b396ad: POCSAG_SYNC 0x7CD215D8, POCSAG_IDLE 0x7A89C197, BCH generator 0x769) - the catalog record paging_pocsag.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host
from ...core.bits import int_to_bits
from ...core.dsp.fsk import FskFront, n_windows, phases_soft
from ...core.dsp.paging_fe import bit_rate_from_crossings, find_sync_bank, paging_front_end, soft_at, whole_record
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_pattern_p

WAVEFORM_ID = "pocsag"

POCSAG_SYNC = 0x7CD215D8
POCSAG_IDLE = 0x7A89C197
POCSAG_RATES = (1200.0, 2400.0, 512.0)
BATCH_BITS = 544                    # sync + 16 codewords
SYNC_BITS = int_to_bits(POCSAG_SYNC, 32)
SYNC_BANK = np.stack([SYNC_BITS, 1 - SYNC_BITS])      # as sliced (bit 1 = higher frequency) / inverted
SYNC_MAX_ERR = 2                    # the anchor
FOLLOW_MAX_ERR = 3                  # a sync codeword exactly k x 544 bits after the anchor
MAX_FOLLOW = 16
PRE_BITS = 64
PRE_MAX_ERR = 8
ALT = np.stack([np.arange(PRE_BITS) % 2, 1 - np.arange(PRE_BITS) % 2]).astype(np.uint8)


def front_end(iq, fs: float) -> FskFront:
    """76.8 kHz discriminator of the channel (nacw.core.dsp.paging_fe.paging_front_end)."""
    return paging_front_end(iq, fs)


def rate_sps(fs: float, rate: float) -> tuple[int, int]:
    """(samples per bit, phase step) of a POCSAG rate at the front-end rate."""
    sps = int(round(fs / rate))
    return sps, max(1, sps // 8)


def _log10_comb(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def chain_log10_pfa(n_win: int, pre_err: int | None, m: int, m_rec: int) -> float:
    """The bound of the module docstring for one chain."""
    lp = math.log10(max(n_win, 1)) + log10_pattern_p(32, SYNC_MAX_ERR)
    if pre_err is not None and pre_err <= PRE_MAX_ERR:
        lp += math.log10(2.0) + log10_pattern_p(PRE_BITS, PRE_MAX_ERR)
    if m >= 1:
        lp += _log10_comb(max(m_rec, m), m) + m * log10_pattern_p(32, FOLLOW_MAX_ERR)
    lp += math.log10(2.0 * (m_rec + 1))
    return min(0.0, lp)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Sync-codeword chains (anchor + preamble + later batches) at every rate, phase and polarity, best bound first.
    Returns (chains, windows searched); every chain carries its own log10_pfa (module docstring)."""
    rates = []
    n_win = 0
    st, en = whole_record(fe)
    for rate in POCSAG_RATES:
        sps, step = rate_sps(fe.fs, rate)
        soft = phases_soft(fe.f, sps, step)
        n_win += 2 * n_windows(st, en, sps, int(soft.shape[0]), 32)
        rates.append((rate, sps, step, soft))
    chains: list[dict] = []
    for rate, sps, step, soft in rates:
        P, n_sym = soft.shape
        if n_sym < 32:
            continue
        hits = find_sync_bank(soft > 0, SYNC_BANK, SYNC_MAX_ERR, sps, st, en, step, min_sep_sym=32)
        if not hits:
            continue
        m_rec = int(min(MAX_FOLLOW, max(0, (n_sym - 32) // BATCH_BITS)))
        span = PRE_BITS + 32 + BATCH_BITS * MAX_FOLLOW
        v = soft_at(soft, [h["row"] for h in hits], [h["sym"] - PRE_BITS for h in hits], span)
        used: set[int] = set()
        samples = np.array([h["sample"] for h in hits], dtype=np.int64)
        for i, h in enumerate(hits):
            if i in used:
                continue
            inv = h["pattern"] == 1
            row = v[i]
            pre = row[:PRE_BITS]
            pre_err = None
            if np.all(np.isfinite(pre)):
                pb = (pre > 0).astype(np.uint8)
                pre_err = int(min(np.count_nonzero(pb != ALT[0]), np.count_nonzero(pb != ALT[1])))
            follow = []
            for k in range(1, m_rec + 1):
                w = row[PRE_BITS + BATCH_BITS * k: PRE_BITS + BATCH_BITS * k + 32]
                if len(w) < 32 or not np.all(np.isfinite(w)):
                    break
                wb = ((w > 0) ^ inv).astype(np.uint8)
                e = int(np.count_nonzero(wb != SYNC_BITS))
                if e <= FOLLOW_MAX_ERR:
                    follow.append((k, e))
                    near = np.flatnonzero(np.abs(samples - (h["sample"] + BATCH_BITS * k * sps)) <= sps // 2)
                    used.update(int(j) for j in near)
            lp = chain_log10_pfa(n_win, pre_err, len(follow), m_rec)
            dev = float(np.mean(np.abs(row[PRE_BITS: PRE_BITS + 32])))
            chains.append({"rate": rate, "sps": sps, "step": step, "row": h["row"], "phase": h["phase"], "inverted": bool(inv),
                           "sym": h["sym"], "sample": h["sample"], "n_err": h["n_err"],
                           "pre_err": pre_err if (pre_err is not None and pre_err <= PRE_MAX_ERR) else None,
                           "syncs": [h["sym"]] + [h["sym"] + BATCH_BITS * k for k, _ in follow],
                           "follow_err": [e for _, e in follow], "m_rec": m_rec, "dev_hz": dev, "log10_pfa": lp})
    chains.sort(key=lambda c: c["log10_pfa"])
    return chains, n_win


class PocsagVerifier(Verifier):
    """POCSAG: sync codeword + batch structure + preamble at 512 / 1200 / 2400 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "POCSAG paging"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    signature = ("32-bit sync codeword 0x7CD215D8 (<= 2 errors, every phase and polarity, 512 / 1200 / 2400 bit/s); "
                 "coincidences: the next sync exactly 544 bits later (<= 3 errors) and >= 64 alternating preamble bits before it")
    false_alarm = ("anchor N p(32,2) x [preamble 2 p(64,8)] x [C(M,m) p(32,3)^m for m later batches] x 2(M+1) evidence "
                   "types, N = 32-bit windows x phases x 2 polarities x 3 rates; one sync alone stays above 0.1. "
                   "Measured: 0 verified of 200 noise records (2 s) and of 55 records of the 11 other waveforms at 20 dB")
    sources = ("ITU-R M.584-2 Annex 1", "multimon-ng pocsag.c (4b396ad)")

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        chains, n_win = search(fe)
        good = [c for c in chains if c["log10_pfa"] <= VERIFY_MAX_LOG10_PFA]
        best = chains[0] if chains else None
        meas = {"carrier_offset_hz": round(fe.f_off), "windows": n_win, "bursts": int(len(fe.start)),
                "transmissions": len(good), "sync_hits": len(chains)}
        if best is None:
            return self.result(None, 0.0, f"no sync codeword in {len(fe.start)} bursts", meas, {"chains": [], "_front_end": fe})
        rate_meas = None
        if best["pre_err"] is not None:
            a = max(0, best["sample"] - PRE_BITS * best["sps"])
            rate_meas = bit_rate_from_crossings(to_host(fe.f[a: best["sample"]]), fe.fs, best["sps"])
        bi = int(np.clip(np.searchsorted(fe.start, best["sample"], side="right") - 1, 0, max(len(fe.start) - 1, 0)))
        dc = float(fe.dc[bi]) if len(fe.dc) else 0.0
        meas.update({"bit_rate_hz": best["rate"], "bit_rate_measured_hz": (round(rate_meas, 1) if rate_meas else None),
                     "deviation_hz": round(best["dev_hz"]), "carrier_offset_hz": round(fe.f_off + dc),
                     "inverted": best["inverted"],
                     "polarity": "ITU (bit 1 = lower frequency)" if best["inverted"] else "reversed (bit 1 = higher frequency)",
                     "syncs": len(best["syncs"]), "sync_errors": [best["n_err"]] + best["follow_err"],
                     "preamble_errors": best["pre_err"], "t_s": round(best["sample"] / fe.fs, 4)})
        ev = (f"POCSAG {best['rate']:g} bit/s: sync codeword ({best['n_err']} errors)"
              + (f", preamble ({best['pre_err']} errors in {PRE_BITS})" if best["pre_err"] is not None else "")
              + (f", {len(best['syncs']) - 1} more sync(s) at the 544-bit batch spacing" if len(best["syncs"]) > 1 else "")
              + f"; {len(good)} transmission(s), log10 Pfa {best['log10_pfa']:.1f}")
        return self.result(best["log10_pfa"], score=float(-best["log10_pfa"]), evidence=ev, measurements=meas,
                           handoff={"chains": good, "_front_end": fe})


VERIFIER = PocsagVerifier()
