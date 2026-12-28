"""UAT ground uplink (978 MHz), signature: the uplink's own 36-bit sync 0x153225B1D at the start of a burst of 4452 bits, in CPFSK of UAT's bit rate and deviation.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). The front end and the search are UAT's (nacw/core/dsp/uat.py, as `uat_978` uses them, which looks for every UAT frame and also
reports uplinks). This id answers one question more: is a ground station there? Only upright uplink syncs with the measured bit rate and deviation count.

  path B   a sync with at most 2 errors within 6 bits of the start of a burst whose length is that of an uplink within 10 bits: 667 / 2^36 for each of 13 places x 4 bit phases of every
           burst found; one frame of a quiet record is worth 10^-6
  path A   two or more such syncs anywhere inside bursts, 7807 / 2^36 a window; the length is then not asked
The better of the two, times two. A station sends one frame a second in each of its slots, so a look of a second holds one.
An aircraft's message has the complement of this word: read with the spectrum the wrong way round it would be an uplink's sync, but not at the start of 4452 bits.
Sources: mutability/dump978 uat.h, dump978.c (sync words, 4416 bits after the sync), read for this package; RTCA DO-282B through it.
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_rows as fr
from ...core.dsp import uat
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "uat_978_ground_uplink"
HIT_LOG10_P = log10_pattern_p(uat.SYNC_LEN, uat.SYNC_MAX_ERR)
PLACES = (2 * uat.FRAME_START_TOL + 1) * uat.UAT_SPS


def search(fe) -> tuple:
    """(sync hits of every UAT frame, windows searched) of one front end."""
    return uat.search(fe)


class UatUplinkVerifier(fr.DeviceRows, Verifier):
    """The ground uplink's sync with its framing."""

    waveform_id = WAVEFORM_ID
    name = "UAT ground uplink"
    bandwidth_hz = 1.3e6
    oversample = 2.0
    centre_rule = "fixed:978e6"
    min_snr_db = 0.0
    extra_try = True
    signature = "36-bit sync 0x153225B1D (2 errors at most) at the start of a burst of 4452 bits, or two such syncs; bit rate within 0.4 % of 1.041667 Mbit/s, deviation 150-480 kHz"
    false_alarm = "(N_f 667 / 2^36)^k / k!, N_f = bursts x 13 places x 4 bit phases, or (N 7807 / 2^36)^k / k! for k >= 2 syncs in N windows; the better times 2"
    sources = ("mutability/dump978 uat.h, dump978.c", "RTCA DO-282B (through dump978)")
    evidence_form = "events"
    extent = Extent(STANDARD, 1.3e6, "CPFSK at 1.041667 Mbit/s, index 0.6 (RTCA DO-282B): 99 % of the power", BURST, "sync to the last of 4416 bits (DO-282B)")
    occupied_hz = uat.OCCUPIED_HZ
    row_bytes_factor = 4.0

    def bound_events(self, events, search):
        k, kf = len(events), sum(bool(e.stats.get("framed")) for e in events)
        p = []
        if k >= 2:
            p.append(log10_pattern_pfa(uat.SYNC_LEN, uat.SYNC_MAX_ERR, max(search.get("n", 1), 1), k))
        if kf:
            p.append(log10_pattern_pfa(uat.SYNC_LEN, uat.FRAMED_MAX_ERR, max(search.get("n_bursts", 1), 1) * PLACES, kf))
        return min(p) + LOG10_2 if p else None

    def rows_on_device(self, X, nv, fs, rows):
        b = uat.front_end_rows(X, nv, fs)
        return [self._result(uat.front_of(b, i), *f, rows[i].fc) for i, f in enumerate(uat.search_rows(b))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = uat.front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, n_win, fc):
        up = [h for h in hits if h["pattern"] == "uplink" and h["dev_hz"] > 0 and h["consistent"]]
        for h in up:
            h["framed"] = bool(h["framed"] and h["frame_class"] == "uplink")
        ev = uat.hit_events(fe, up, fc, kind="sync", n_bits=[uat.FRAME_BITS["uplink"]] * len(up))
        size = {"n": int(n_win), "n_bursts": int(len(fe.det_start))}
        pfa = self.bound_events(ev, size)
        meas = {"carrier_offset_hz": round(fe.f_off), "syncs": len(up), "framed": sum(h["framed"] for h in up), "bursts": len(fe.det_start),
                "bit_rate_hz": round(float(np.median([h["rate_hz"] for h in up]))) if up else None, "deviation_hz": round(float(np.median([h["dev_hz"] for h in up]))) if up else None}
        text = f"{len(up)} uplink syncs, {meas['framed']} at the start of a burst of 4452 bits" if up else f"no uplink sync in {len(fe.det_start)} bursts"
        return self.result(pfa, score=len(up), evidence=text + (f", log10 Pfa {pfa:.1f}" if pfa is not None else ""), measurements=meas,
                           handoff={"_hits": up, "_front_end": fe, "windows": max(int(n_win), 1)}, events=ev, search=size)


VERIFIER = UatUplinkVerifier()
