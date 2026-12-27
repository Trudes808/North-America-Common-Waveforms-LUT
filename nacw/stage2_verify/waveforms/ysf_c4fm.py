"""Yaesu System Fusion (YSF, C4FM), signature: the 40-bit frame sync D471C9634D on 4-level FSK at 4800 sym/s, every 100 ms.

  search   the discriminator behind the receive filter of the standard (root raised cosine, 0.2; nacw.core.dsp.fm_sync); the 20 symbols of the sync fitted at every sample, with their own
           carrier offset and deviation: +-2700 / +-900 Hz (wide) or half of that (narrow), UNIT_HZ covers both
  frames   the sync's 40 bits sliced with that fit, at most MAX_ERR wrong; a frame whose symbols repeat an earlier frame's is a copy and does not count
  bound    frames on one grid of 480 symbols (nacw.core.dsp.sync_grid)

False alarm. V(40, e) / 2^40 a sample, tier e charged MAX_ERR + 1; the first frame anywhere among N samples (8 a symbol), each other one within GRID_TOL samples of a point of its grid. The sync
has 13 outer and 7 inner symbols: a 2-level signal has no 1 : 3 levels to fit and cannot come within MAX_ERR. One frame without an error among the 38,000 places of a second: 10^-6.9; two: beyond
10^-15.
The syncs of P25, DMR and NXDN have outer symbols only or are shorter (tests/test_wf_ysf_c4fm.py: nearest place over 200 frames of each).

Sources: Yaesu, Amateur Radio Digital Standards 1.0, 3.2 (modulation), 4.1 (frame sync); MMDVMHost YSFDefines.h; MMDVM YSFTX.cpp (levels, narrow mode).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.dsp.sync_grid import grid_bound, on_grid
from ...core.events import span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ..base import Verifier, log10_pattern_p

WAVEFORM_ID = "ysf_c4fm"

BAUD, HALF_HZ = 4800.0, 5.0e3
SYNC_BITS = np.array([(0xD471C9634D >> (39 - i)) & 1 for i in range(40)], dtype=np.uint8)
SYNC = np.array([1.0, 3.0, -1.0, -3.0])[2 * SYNC_BITS[0::2] + SYNC_BITS[1::2]]
RHO_MIN = 0.80
UNIT_HZ = (330.0, 1150.0)             # 450 narrow, 900 wide
WIDE_FROM_HZ = 640.0
MAX_ERR = 3
FRAME = 480                           # symbols
GRID_TOL = 3                          # samples of 1/8 symbol
COPY_SHARE = 0.95
OCCUPIED_HZ = 9.4e3                   # 9K36F7W


def frame_log10_p(e: int) -> float:
    return log10_pattern_p(40, e) + math.log10(MAX_ERR + 1)


def bits_of(v):
    """(H, n) soft symbols -> the two bits of each dibit (sign, outer), uint8 on the backend."""
    xp = xp_of(v)
    return (v < 0).astype(xp.uint8), (xp.abs(v) > 2).astype(xp.uint8)


def drop_copies(sym: np.ndarray, skip: int) -> list[bool]:
    """For every frame (H, n) of hard symbols in order: does it repeat an earlier one (COPY_SHARE of the symbols after `skip` that both have; -1: not there)?"""
    out = []
    for i, s in enumerate(sym):
        copy = False
        for k in range(i):
            both = (s[skip:] >= 0) & (sym[k][skip:] >= 0)
            copy |= bool(both.sum() >= 40 and (s[skip:] == sym[k][skip:])[both].mean() >= COPY_SHARE)
        out.append(copy)
    return out


def search(X, fs: float) -> tuple:
    """(Symbols, [frames of each row], places a row, soft symbols (H, FRAME)). A frame: {k (row of the soft symbols), sample, unit, dc, err, copy}."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ, pulse="rrc")
    h = fm_sync.find(b, SYNC, RHO_MIN, 30, UNIT_HZ)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    if not len(h):
        return b, out, h.places, None
    v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, FRAME)
    s, m = bits_of(v)
    xp = xp_of(v)
    hard = to_host(xp.where(xp.isnan(v), -1, (2 * s + m).astype(xp.int8))).astype(np.int8)
    err = ((hard[:, :20] >> 1) != SYNC_BITS[0::2]).sum(axis=1) + ((hard[:, :20] & 1) != SYNC_BITS[1::2]).sum(axis=1)
    for r in range(X.shape[0]):
        use = np.flatnonzero((h.row == r) & (err <= MAX_ERR) & (hard[:, 19] >= 0))
        copy = drop_copies(hard[use], 20)
        out[r] = [{"k": int(i), "sample": int(h.sample[i]), "unit": float(h.unit[i]), "dc": float(h.dc[i]), "err": int(err[i]), "copy": c} for i, c in zip(use, copy)]
    return b, out, h.places, v


class YsfVerifier(Verifier):
    """System Fusion: 40-bit frame sync on the 100 ms grid, 4-level FSK at 4800 sym/s."""

    waveform_id = WAVEFORM_ID
    name = "Yaesu System Fusion (C4FM)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.1
    extra_try = True
    signature = (f"40-bit frame sync D471C9634D (<= {MAX_ERR} bits wrong) every 480 symbols, 4-level FSK at 4800 sym/s of outer deviation 2700 Hz (wide) or 1350 Hz (narrow)")
    false_alarm = ("V(40, e) / 2^40 over every sample (8 a symbol) for the first frame, over the points of its 480-symbol grid for the others; frames that repeat an earlier one's symbols "
                   "are not counted")
    sources = ("Yaesu Amateur Radio Digital Standards 1.0, 3.2, 4.1", "MMDVMHost YSFDefines.h", "MMDVM YSFTX.cpp")
    evidence_form = "events"
    extent = Extent(STANDARD, 9.4e3, "emission designator 9K36F7W", FRAMES, "frames of 100 ms from their sync", join_s=0.105)
    occupied_hz = OCCUPIED_HZ
    search_constants = ("samples",)
    rows_native = True
    row_bytes_factor = 12.0            # 5.8 measured, 20 rows

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        b, found, places, soft = search(X, fs)
        return [self._result(fc, q, places, b, soft) for fc, q in zip(fcs, found)]

    def bound_events(self, events, search):
        e = [x for x in events if not x.stats.get("copy")] or list(events)[:1]
        return grid_bound([x.stats["symbol"] for x in e], [x.log10_p for x in e], FRAME, GRID_TOL / 8 + 0.01, search["n"], search["samples"] / 8) if e else None

    def _result(self, fc, hits, places, b, soft):
        size = {"n": max(places, 1.0), "samples": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no System Fusion frame sync", events=[], search=size, handoff={"_frames": [], "_soft": None})
        end = b.f.shape[1] / b.fs
        ev = []
        for i, h in enumerate(hits):
            t = h["sample"] / b.fs
            nxt = hits[i + 1]["sample"] / b.fs if i + 1 < len(hits) else end
            ev.append(span_event(max(t - 0.5 / BAUD, 0.0), max(min(t + FRAME / BAUD, nxt, end), t + 20 / BAUD), fc + h["dc"], OCCUPIED_HZ, "frame", log10_p=frame_log10_p(h["err"]),
                                 stats={"symbol": round(h["sample"] / b.sps, 3), "n_err": h["err"], "copy": h["copy"]}))
        pfa = self.bound_events(ev, size)
        g = on_grid([e.stats["symbol"] for e in ev], FRAME, GRID_TOL / 8 + 0.01)
        unit = float(np.median([hits[i]["unit"] for i in g]))
        meas = {"carrier_offset_hz": round(float(np.median([hits[i]["dc"] for i in g]))), "frames": len(hits), "on_grid": len(g), "deviation_outer_hz": round(3 * unit),
                "deviation": "wide" if unit >= WIDE_FROM_HZ else "narrow", "sync_errors": [h["err"] for h in hits][:16]}
        if len(g) >= 2:
            d = ev[g[-1]].stats["symbol"] - ev[g[0]].stats["symbol"]
            meas["symbol_rate_hz"] = round(BAUD * round(d / FRAME) * FRAME / d, 1)
        return self.result(pfa, score=float(len(g)), evidence=(f"{len(g)} System Fusion frame syncs D471C9634D (bits wrong of 40: {meas['sync_errors'][:4]}) on one 100 ms grid, deviation "
                           f"{meas['deviation_outer_hz']} Hz ({meas['deviation']}), {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_frames": [(h, e) for h, e in zip(hits, ev)], "_soft": soft}, events=ev, search=size)


VERIFIER = YsfVerifier()
