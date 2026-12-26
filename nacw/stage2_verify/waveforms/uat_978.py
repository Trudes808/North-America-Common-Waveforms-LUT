"""UAT 978 MHz, signature: the 36-bit ADS-B sync 0xEACDDA4E2 or its complement, the ground-uplink sync 0x153225B1D, in
binary CPFSK at 1.041667 Mbit/s (+-312.5 kHz), with the bit rate, the deviation and the burst framing that go with it.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions):

  front_end(iq, fs)   resample to 4.1667 MSps (4 samples per bit), 1.1 MHz channel filter, bursts (2 us smoothing,
                      >= 150 us, 10 us gaps bridged), 0.65 MHz filter, discriminator, per-burst DC by two-level means,
                      whole-bit means at the 4 sampling phases (the batched primitives of nacw.core.dsp); the DC is
                      measured again on each sync (below)
  search(fe)          both 36-bit patterns (<= SYNC_MAX_ERR errors) at every bit phase inside the bursts; one hit
                      per transmission; for every hit, on its own samples: the DC and deviation from the 20 one-bits
                      and 16 zero-bits of the sync, the bit rate (the rate whose bit grid best fits the zero crossings
                      of the burst after the sync, scanned over +-4 %) and the framing (sync at the burst start, burst
                      length 276 / 420 / 4452 bits)
  VERIFIER            Uat978Verifier; its handoff carries every hit, the front end and the windows searched (the
                      stage-3 joint form's N, path A's; HIT_LOG10_P is path A's per-window term)

A sync occurrence counts only when it is CONSISTENT: deviation inside DEV_RANGE_HZ and the measured bit rate within
RATE_TOL of 1.041667 Mbit/s with a crossing coherence >= COH_MIN (crossings off the bit grid give ~1 / sqrt(number),
below 0.1 here). One consistent occurrence is never enough on its own (the Inmarsat Std-C unique word
0x07EACDDA4E2F28C2 contains the ADS-B sync; any long bit stream can hold it):

  path A   >= 2 consistent hits: bound over every window searched, N = windows inside the (padded) bursts x 4 phases,
           4 patterns (two sync words x two polarities): P <= (4 N p(36, SYNC_MAX_ERR))^k / k!
  path B   >= 1 consistent hit that is also FRAMED (<= FRAMED_MAX_ERR errors, sync within FRAME_START_TOL bits of a
           burst start, burst length within FRAME_LEN_TOL bits of a UAT frame): the windows are only those at the
           burst starts, N_f = bursts x (2 FRAME_START_TOL + 1) x 4 phases: P <= (4 N_f p(36, FRAMED_MAX_ERR))^k / k!
  log10 Pfa = min(A, B) + log10 2 (either path may decide). The deviation, rate and length tests are extra, not counted.
Events (phase 5F): one per consistent sync (the only hits the bound counts): its frame (the frame class its burst
length names, else the detected burst holding it, at most an uplink frame), on its own carrier (the burst's DC + the
DC measured on the sync), OCCUPIED_HZ wide; stats = framed / errors, so bound_events = `bound` over any subset (path
A needs two of its syncs, path B one framed sync) with the windows and bursts of the whole search.

Measured: on noise (75 seeds x 50 ms) 1 sync hit in all, none consistent; on the other eleven waveforms' frames at
20 dB on 978 MHz (3 cases each) no sync hit at all; UAT frames sent at 1.0 Mbit/s (BLE's rate) fail the bit-rate test
(tests/test_wf_uat_978.py).
Sources: mutability/dump978 (uat.h, dump978.c: sync words, 36 bits MSB first, dphi > 0 = 1, frame lengths
240 / 384 / 4416 bits after the sync, 2.083334 MSps); RTCA DO-282B via dump978; the rate (1.041667 Mbit/s) and
deviation (+-312.5 kHz, h = 0.6; catalog: unverified) agree with the legacy decoder and synthetic scenes; the
deviation window here is wide (150-480 kHz) so the unverified value only sets a plausibility range.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_rows as fr
from ...core.dsp.uat import (  # noqa: F401  (stage 3 and the tests read them here)
    BASIC_BITS, BURST_PAD_BITS, COH_MIN, DEV_NOMINAL_HZ, DEV_RANGE_HZ, FRAMED_MAX_ERR, FRAME_BITS,
    FRAME_LEN_TOL, FRAME_START_TOL, HEAD_BITS, LONG_BITS, MIN_SEP_SYM, N_PATTERNS, OCCUPIED_HZ, POST_CUT_HZ,
    RATE_MAX_BITS, RATE_SCAN, RATE_STEP, RATE_TOL, SYNC_ADSB_BITS, SYNC_LEN, SYNC_MAX_ERR, SYNC_UPLINK_BITS,
    UAT_FS, UAT_RATE, UAT_SPS, UAT_SYNC_ADSB, UAT_SYNC_UPLINK, UPLINK_BITS, UatFront, _burst_of, _judge,
    _measure, _one_per_frame, _pad, _rate_fit, _rate_fit_rows, _sync_levels, _two_means, bit_soft,
    frame_span, front_end, front_end_rows, front_of, hit_events, hit_offset_hz, search, search_rows,
    search_windows, two_level_dc,
)
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "uat_978"

# a hit's own per-window term in path A: 4 patterns x ball(36, SYNC_MAX_ERR) / 2^36 (21.1 bits); the stage-3 joint form's p
HIT_LOG10_P = log10_pattern_p(SYNC_LEN, SYNC_MAX_ERR) + math.log10(N_PATTERNS)


def bound(hits: list[dict], n_win: int, n_bursts: int) -> tuple[float | None, str]:
    """log10 Pfa of the consistent hits (path A: >= 2 anywhere; path B: >= 1 framed), the better path + log10 2."""
    k = sum(h["consistent"] for h in hits)
    kf = sum(h["framed"] for h in hits)
    paths = []
    if k >= 2:
        paths.append((log10_pattern_pfa(SYNC_LEN, SYNC_MAX_ERR, max(n_win, 1), k, N_PATTERNS), f"{k} consistent syncs"))
    if kf >= 1:
        n_f = max(n_bursts, 1) * (2 * FRAME_START_TOL + 1) * UAT_SPS
        paths.append((log10_pattern_pfa(SYNC_LEN, FRAMED_MAX_ERR, n_f, kf, N_PATTERNS), f"{kf} framed syncs"))
    if not paths:
        return None, ""
    p, why = min(paths)
    return p + LOG10_2, why


class Uat978Verifier(fr.DeviceRows, Verifier):
    """UAT ADS-B and ground-uplink sync words with the bit rate, deviation and framing of UAT."""

    waveform_id = WAVEFORM_ID
    name = "UAT 978 MHz"
    bandwidth_hz = 1.3e6
    oversample = 2.0
    centre_rule = "fixed:978e6"
    min_snr_db = 6.0
    signature = (f"36-bit sync 0xEACDDA4E2 (ADS-B) / 0x153225B1D (ground uplink), <= {SYNC_MAX_ERR} errors, either "
                 "polarity, in CPFSK with deviation 150-480 kHz (nominal 312.5) and a measured bit rate within 0.4 % of "
                 "1.041667 Mbit/s; >= 2 such syncs, or one at the start of a burst of UAT frame length (276 / 420 / 4452 bits)")
    false_alarm = ("union bound, 4 patterns (2 words x 2 polarities) x 4 bit phases: path A P(>= k consistent syncs) <= "
                   "(4 N 7807 / 2^36)^k / k!, N = 36-bit windows inside bursts, k >= 2; path B (framed) P <= "
                   "(4 N_f 667 / 2^36)^k / k!, N_f = bursts x 13 positions x 4 phases; min of the two + log10 2. Rate, "
                   "deviation and burst-length tests are extra (not counted). Measured: noise 75 seeds 1 hit, 0 "
                   "consistent; the other 11 waveforms at 20 dB: no hit")
    sources = ("mutability/dump978 uat.h, dump978.c", "RTCA DO-282B (through dump978)")

    evidence_form = "events"            # one event per consistent sync (its frame, its carrier); stats for both paths
    extent = Extent(STANDARD, 1.3e6, "CPFSK at 1.041667 Mbit/s, index 0.6 (RTCA DO-282B): 99 % of the power", BURST, "sync to the length its type states")

    def bound_events(self, events, search):
        """`bound` (path A: >= 2 consistent syncs anywhere; path B: >= 1 framed) over these syncs, with the windows and
        the detected bursts of the whole search (search["n"], search["n_bursts"]); None when neither path holds."""
        return bound([dict(e.stats) for e in events], int(search.get("n", 1)), int(search.get("n_bursts", 0)))[0]

    row_bytes_factor = 4.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = front_end_rows(X, nv, fs)
        out = [self._result(front_of(b, i), *f, rows[i].fc) for i, f in enumerate(search_rows(b))]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, n_win, fc):
        _, why = bound(hits, n_win, len(fe.det_start))
        cons = [h for h in hits if h["consistent"]]
        events = hit_events(fe, cons, fc, kind="sync")
        size = {"n": int(n_win), "n_bursts": int(len(fe.det_start))}
        pfa = self.bound_events(events, size)           # = bound(hits, ...): only consistent hits count in it
        kinds: dict[str, int] = {}
        for h in cons:
            key = h["frame_class"] or h["pattern"]
            kinds[key] = kinds.get(key, 0) + 1
        meas = {"carrier_offset_hz": round(fe.f_off), "sync_hits": len(hits), "consistent": len(cons),
                "framed": sum(h["framed"] for h in hits), "windows": n_win * N_PATTERNS, "bursts": int(len(fe.start)),
                "bit_rate_hz": (round(float(np.median([h["rate_hz"] for h in cons]))) if cons else None),
                "deviation_hz": (round(float(np.median([abs(h["dev_hz"]) for h in cons]))) if cons else None),
                "frame_classes": kinds, "sync_errors": [h["n_err"] for h in hits[:12]]}
        if pfa is not None:
            ev = (f"{why} ({', '.join(f'{k} x{v}' for k, v in sorted(kinds.items()))}) of {len(hits)} UAT sync hits, bit "
                  f"rate {meas['bit_rate_hz']} Hz, deviation {meas['deviation_hz']} Hz, log10 Pfa {pfa:.1f}")
        elif hits:
            ev = f"{len(hits)} UAT sync hit(s), {len(cons)} consistent: not enough (one sync occurrence never verifies)"
        else:
            ev = f"no UAT sync in {len(fe.start)} bursts"
        return self.result(pfa, score=float(len(cons)), evidence=ev, measurements=meas,
                           handoff={"hits": hits, "_front_end": fe, "windows": max(int(n_win), 1)}, events=events, search=size)


VERIFIER = Uat978Verifier()
