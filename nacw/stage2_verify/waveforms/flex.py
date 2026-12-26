"""FLEX paging, signature: Sync 1 = A word (16-bit mode code) + marker 0xA6C6AAAA + inverted A word, 64 bits at
1600 bit/s 2-FSK, every bit phase, both polarities, the five mode codes.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; pattern: waveforms/bluetooth_le.py):

  front_end(iq, fs)   76.8 kHz discriminator, bursts, per-burst DC (nacw.core.dsp.paging_fe), NumPy or CuPy
  search(fe)          the 64-bit window code:A6C6AAAA:~code against the 5 mode codes x 2 polarities, at most 6 errors,
                      8 bit phases, over the whole record; one hit per frame. Returns (hits, windows searched).
  VERIFIER            FlexVerifier: verified when the hits are too many for chance; handoff = the hits, the front end
                      and `windows` (N, for stage 3's joint form)
  hit_events(fe, ..)  one core.types.Event per Sync-1 hit (phase 5F): its 1.875 s frame from bit sync 1, on its own
                      carrier (front-end offset + burst DC + the bit-sync mean), OCCUPIED_HZ wide, term HIT_LOG10_P
                      (one 64-bit window against the 5 mode codes x 2 polarities); bound_events = the Poisson form.

Frame layout at 1600 bit/s 2-level (sync convention: the bits in which the marker reads A6C6AAAA):
  32 bits bit sync 1 (alternating) | A = mode code (16) | A6C6AAAA (32) | ~A (16) | 16 bits | FIW (32) || Sync 2 (25 ms
  at the data rate) | 11 blocks of 160 ms. The 16 bits after ~A are ~A6C6 = 0x5939 on air (929.616 and 931.062 MHz,
  2026-11-10; 929.6625 MHz, 2026-11-17); multimon-ng skips them as dotting and gen_flex.c sends dotting there. They are
  reported (`sync1_tail`), not tested.
The mode code names the rate of everything after the FIW: 870C 1600 sym/s 2-level, B068 1600 4-level, 7B18 3200
2-level, DEA0 3200 4-level, 4C7C 3200 4-level (multimon-ng; the meaning of 4C7C is not in a second source).

False alarm: P(>= k frames) <= (N x 10 x p)^k / k!, p = ball(64, 6) / 2^64 = 4.5e-12, N = 64-bit windows of the record
x 8 phases (log10_pattern_pfa(64, 6, N, k, 10)). A 1 s record with one sync: N ~ 1.3e4 -> log10 Pfa ~ -6.2.
Measured: bit rate (zero-crossing regression over the 32-bit bit sync 1; two syncs 1.875 s apart override it),
outer deviation (mean |discriminator| over the 64 sync bits), carrier offset (PSD centroid + burst DC + the bit-sync
mean), mode and data rate.

Sources: multimon-ng demod_flex.c (commit 4b396ad): FLEX_SYNC_MARKER 0xA6C6AAAA, the 64-bit window
code:marker:~code, the mode table {870C 1600/2, B068 1600/4, 7B18 3200/2, DEA0 3200/4, 4C7C 3200/4}, sync bits read
inverted relative to the data bits; ITU-R M.584-2 Annex 2 (frame 1.875 s, Sync 1 + FIW at 1600 bit/s, +-4.8 kHz).
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu, to_host
from ...core.bits import int_to_bits
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import FskFront, n_windows, phases_soft
from ...core.dsp.paging_fe import bit_rate_from_crossings, find_sync_bank, merge_bank_hits, paging_front_end, soft_at, whole_record
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ..base import Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "flex"

FLEX_MARKER = 0xA6C6AAAA
FLEX_MODES = {0x870C: ("1600/2", 1600, 2), 0xB068: ("1600/4", 1600, 4), 0x7B18: ("3200/2", 3200, 2),
              0xDEA0: ("3200/4", 3200, 4), 0x4C7C: ("3200/4", 3200, 4)}
MODE_CODES = tuple(FLEX_MODES)
SYNC1_RATE = 1600.0
SPS1 = 48                           # samples per bit at 76.8 kHz
PHASE_STEP = 6                      # 8 bit phases
BITSYNC_BITS = 32
SYNC_BITS = 64                      # A + marker + ~A
TAIL_BITS = 16                      # ~A6C6 on air, dotting in multimon-ng
FIW_OFFSET = SYNC_BITS + TAIL_BITS  # FIW starts 80 bits after the A word
SYNC2_OFFSET = FIW_OFFSET + 32      # Sync 2 starts 112 bits after the A word
SYNC2_S = 0.025                     # Sync 2 lasts 25 ms at the data rate (multimon-ng demod_flex.c)
FRAME_S = 1.875
SYNC_MAX_ERR = 6
OCCUPIED_HZ = 16e3                  # an event's band: emission designator 16K0F1D / F2D (25 kHz paging channel)


def sync_pattern(code: int) -> np.ndarray:
    """The 64 bits code : A6C6AAAA : ~code, MSB first, in the sync convention."""
    a = int_to_bits(code, 16)
    return np.concatenate([a, int_to_bits(FLEX_MARKER, 32), 1 - a]).astype(np.uint8)


SYNC_BANK = np.stack([sync_pattern(c) for c in MODE_CODES] + [1 - sync_pattern(c) for c in MODE_CODES])
# a hit's own false-alarm term: one 64-bit window within SYNC_MAX_ERR errors of one of the 10 patterns (5 mode codes x
# 2 polarities), 10 V(64, 6) / 2^64; the Poisson form over k hits is log10_pattern_pfa(64, 6, N, k, 10)
HIT_LOG10_P = log10_pattern_p(SYNC_BITS, SYNC_MAX_ERR) + float(np.log10(len(SYNC_BANK)))


def front_end(iq, fs: float) -> FskFront:
    """76.8 kHz discriminator of the channel (nacw.core.dsp.paging_fe.paging_front_end)."""
    return paging_front_end(iq, fs)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Sync-1 hits (one per frame) with mode, polarity, the bit-sync DC and the outer level measured on them.
    Returns (hits, windows searched per pattern)."""
    sps = int(round(fe.fs / SYNC1_RATE))
    soft = phases_soft(fe.f, sps, PHASE_STEP)
    P = int(soft.shape[0])
    st, en = whole_record(fe)
    n_win = n_windows(st, en, sps, P, SYNC_BITS)
    if soft.shape[-1] < SYNC_BITS:
        return [], n_win
    hits = find_sync_bank(soft > 0, SYNC_BANK, SYNC_MAX_ERR, sps, st, en, PHASE_STEP, min_sep_sym=SYNC_BITS)
    if not hits:
        return [], n_win
    v = soft_at(soft, [h["row"] for h in hits], [h["sym"] - BITSYNC_BITS for h in hits], HEAD_BITS)
    _measure(hits, v, sps)
    return hits, n_win


HEAD_BITS = BITSYNC_BITS + SYNC_BITS + TAIL_BITS       # the soft bits a hit is measured on, from its bit sync


def _measure(hits: list[dict], v: np.ndarray, sps: int) -> None:
    """Mode, polarity, DC, outer level and tail of every hit from its soft bits (hits, HEAD_BITS) on the host."""
    for h, row in zip(hits, v):
        code = MODE_CODES[h["pattern"] % len(MODE_CODES)]
        inv = h["pattern"] >= len(MODE_CODES)
        sy = row[BITSYNC_BITS: BITSYNC_BITS + SYNC_BITS]
        ref = row[: BITSYNC_BITS + SYNC_BITS]                    # bit sync + sync: balanced, its mean is the DC
        dc = float(np.mean(ref[np.isfinite(ref)]))
        tail = row[BITSYNC_BITS + SYNC_BITS:]
        tail_bits = (((tail - dc) > 0) ^ inv).astype(np.uint8) if np.all(np.isfinite(tail)) else None
        h.update({"code": code, "a_word": f"{code:04X}", "mode": FLEX_MODES[code][0], "sym_rate": FLEX_MODES[code][1],
                  "levels": FLEX_MODES[code][2], "inverted": bool(inv), "sps": sps, "step": PHASE_STEP,
                  "dc_hz": dc, "level_hz": float(np.mean(np.abs(sy - dc))),
                  "sync1_tail": (f"{int(''.join(map(str, tail_bits)), 2):04X}" if tail_bits is not None else None)})


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], int]]:
    """search of every row of a device front end (one hit table, one gather). Each row's result is search's."""
    sps = int(round(b.fs / SYNC1_RATE))
    s = b.memo["soft"] = fr.soft_rows(b.f, b.n, sps, PHASE_STEP)
    tab = fr.sync_hits(s, [s.plane("pos")], SYNC_BANK, SYNC_MAX_ERR)
    out = [(merge_bank_hits(t.phase, t.pat, t.sym, t.err, SYNC_BITS, sps, PHASE_STEP, SYNC_BITS),
            max(int(n) // sps - SYNC_BITS + 1, 0) * s.P) for t, n in zip(map(tab.of, range(b.B)), b.n)]
    flat = [(i, h) for i, (hs, _) in enumerate(out) for h in hs]
    if flat:
        v = fr.fetch(s.windows([i for i, _ in flat], [h["row"] for _, h in flat], [h["sym"] - BITSYNC_BITS for _, h in flat], HEAD_BITS))[0]
        _measure([h for _, h in flat], v.astype(np.float64), sps)
    return out


def bitsync_span(h: dict) -> tuple[int, int]:
    """The samples of a hit's bit sync 1 (clipped to the record), whose zero crossings measure the bit rate."""
    return max(0, h["sample"] - BITSYNC_BITS * h["sps"]), h["sample"]


def hit_offset_hz(fe: FskFront, h: dict) -> float:
    """A hit's carrier relative to the cut's centre: front-end offset + its burst's DC + the bit-sync mean."""
    bi = int(np.clip(np.searchsorted(fe.start, h["sample"], side="right") - 1, 0, max(len(fe.start) - 1, 0)))
    return float(fe.f_off) + (float(fe.dc[bi]) if len(fe.dc) else 0.0) + float(h.get("dc_hz", 0.0))


def hit_events(fe: FskFront, hits: list[dict], fc: float) -> list:
    """One Event per Sync-1 hit: its frame (FRAME_S from bit sync 1, clipped to the record), its carrier, OCCUPIED_HZ
    wide, term HIT_LOG10_P."""
    out = []
    for h in hits:
        a = max(int(h["sample"]) - BITSYNC_BITS * int(h["sps"]), 0)
        b = min(int(h["sample"]) - BITSYNC_BITS * int(h["sps"]) + int(round(FRAME_S * fe.fs)), int(fe.n))
        out.append(span_event(a / fe.fs, max(b, a + 1) / fe.fs, fc + hit_offset_hz(fe, h), OCCUPIED_HZ, "frame",
                              log10_p=HIT_LOG10_P))
    return out


class FlexVerifier(fr.DeviceRows, Verifier):
    """FLEX: Sync 1 (mode code + A6C6AAAA + ~mode code) at 1600 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "FLEX paging"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    signature = ("Sync 1: 16-bit mode code (870C / B068 / 7B18 / DEA0 / 4C7C) + marker A6C6AAAA + inverted mode code, "
                 "64 bits (<= 6 errors) at 1600 bit/s 2-FSK, every phase and both polarities; the mode names the data rate")
    false_alarm = ("union bound P(>= k frames) <= (10 N p(64,6))^k / k!, N = 64-bit windows x 8 phases, 10 = 5 mode "
                   "codes x 2 polarities. Measured: 0 verified of 200 noise records (1 s) and of 55 records of the 11 "
                   "other waveforms at 20 dB")
    sources = ("multimon-ng demod_flex.c (4b396ad)", "ITU-R M.584-2 Annex 2")

    evidence_form = "events"            # one event per Sync-1 hit (its frame, its carrier), term HIT_LOG10_P
    extent = Extent(STANDARD, 16e3, "emission designator 16K0F1D",
                    NOT_STATED, "a frame of 1.875 s is placed; a paging transmitter is keyed before it and stays on between frames")

    def bound_events(self, events, search):
        """(10 N p)^k / k! over these k frames, N the windows of the whole search: the base Poisson form over their
        equal terms HIT_LOG10_P, computed as log10_pattern_pfa(64, 6, N, k, 10) (the same figure to the last bit)."""
        if not events:
            return None
        return log10_pattern_pfa(SYNC_BITS, SYNC_MAX_ERR, max(search.get("n", 1), 1), len(events), n_patterns=len(SYNC_BANK))

    row_bytes_factor = 7.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.paging_front_end_rows(X, nv, fs)
        found = search_rows(b)
        at = [i for i, (hs, _) in enumerate(found) if hs]
        f_sync: dict = {}
        if at:                                          # the first hits' bit syncs, one transfer for the call
            sp = [bitsync_span(found[i][0][0]) for i in at]
            v = fr.fetch(fr.take_samples(b.f, at, [a for a, _ in sp], b.n, max(max(e - a for a, e in sp), 1)))[0]
            f_sync = {i: x[: e - a] for i, x, (a, e) in zip(at, v, sp)}
        out = [self._result(b.row(i), hs, n, rows[i].fc, f_sync.get(i)) for i, (hs, n) in enumerate(found)]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        hits, n_win = search(fe)
        return self._result(fe, hits, n_win, fc, to_host(fe.f[slice(*bitsync_span(hits[0]))]) if hits else None)

    def _result(self, fe, hits, n_win, fc, f_sync):
        k = len(hits)
        meas = {"carrier_offset_hz": round(fe.f_off), "windows": n_win, "bursts": int(len(fe.start)), "frames": k}
        events = hit_events(fe, hits, fc)
        size = {"n": max(n_win, 1)}
        if not k:
            return self.result(None, 0.0, f"no FLEX sync 1 in {len(fe.start)} bursts", meas,
                               {"hits": [], "_front_end": fe, "windows": max(n_win, 1)}, events=events, search=size)
        pfa = self.bound_events(events, size)          # (10 N p)^k / k! = log10_pattern_pfa(64, 6, N, k, 10)
        h0 = hits[0]
        bi = int(np.clip(np.searchsorted(fe.start, h0["sample"], side="right") - 1, 0, max(len(fe.start) - 1, 0)))
        dc_burst = float(fe.dc[bi]) if len(fe.dc) else 0.0
        rate_meas = bit_rate_from_crossings(f_sync - h0["dc_hz"], fe.fs, h0["sps"], min_crossings=20)
        if k >= 2:
            d = (hits[1]["sample"] - h0["sample"]) / fe.fs
            n_frames = round(d / FRAME_S)
            if n_frames >= 1 and abs(d - n_frames * FRAME_S) < 0.01:
                rate_meas = n_frames * FRAME_S * SYNC1_RATE / d          # 3000 bits per frame / the time they took
        meas.update({"mode": h0["mode"], "a_word": h0["a_word"], "symbol_rate_hz": h0["sym_rate"], "levels": h0["levels"],
                     "data_rate_bps": h0["sym_rate"] * (2 if h0["levels"] == 4 else 1), "bit_rate_hz": SYNC1_RATE,
                     "bit_rate_measured_hz": (round(rate_meas, 2) if rate_meas else None),
                     "deviation_hz": round(h0["level_hz"]), "carrier_offset_hz": round(fe.f_off + dc_burst + h0["dc_hz"]),
                     "inverted": h0["inverted"], "sync_errors": [h["n_err"] for h in hits[:8]], "sync1_tail": h0["sync1_tail"],
                     "t_s": round(h0["sample"] / fe.fs, 4)})
        ev = (f"{k} FLEX sync 1 (A={h0['a_word']}, {h0['mode']}, {h0['n_err']} errors in 64) in {n_win} windows x 10 patterns, "
              f"deviation {meas['deviation_hz']} Hz, log10 Pfa {pfa:.1f}")
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": hits, "_front_end": fe, "windows": max(n_win, 1)}, events=events, search=size)


VERIFIER = FlexVerifier()
