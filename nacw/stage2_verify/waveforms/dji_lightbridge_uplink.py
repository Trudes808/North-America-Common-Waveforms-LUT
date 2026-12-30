"""DJI Lightbridge 2 control uplink (controller to aircraft): OFDM hops of 1.2 MHz whose symbols repeat after 91.43 us.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; nacw/core/uas/lightbridge.py `uplink_search`). No symbol of a hop is known, so what is tested is the numerology: four symbols in a row, 102.86 us
apart, whose first 10 us are the last 10 us of the same symbol.

False alarm: (1 - |c|^2)^(D - 1) for the coherence c over the four prefixes, D = 40 us times the width that is filled (the energy's own, not the filter's), times every sample tried. That is against
signals without a repetition. Against those that have one:
  * the middle of the symbols must not repeat: a line, a clock or noise repeated after 91.43 us does (at most half the coherence of the prefixes);
  * the emission has to be 1.05 to 1.40 MHz wide with room on both sides: the 9.5 MHz downlink has the same symbols.
  * the envelope has to be that of many carriers (<|z|^4> / <|z|^2>^2 between 1.6 and 3.0, 2 in theory): a Bluetooth packet
    is 1 MHz wide, holds few independent samples and may repeat its data; a shorter hop of another link (OcuSync's 0.5 ms) fills a part of the four symbols only.
A WiMAX uplink has them too; none is in this band. The channels of the maker are not published: every MHz is searched and a hop belongs to the MHz its middle lies in.
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu
from ...core.extent import Extent, MEASURED, NOT_STATED
from ...core.types import Event
from ...core.uas import lightbridge as lb
from ...core.uas import links
from ..base import Verifier

WAVEFORM_ID = "dji_lightbridge_uplink"
WIDTH = (1.05e6, 1.40e6)
OFF_CENTRE = 0.55e6
KEEP = -7.0
SPREAD = (1.6, 3.0)


def search(x, fs: float, anywhere: bool = False) -> tuple[list, float]:
    """(hops that pass every condition, places tried)."""
    hops, n = lb.uplink_search(x, fs)
    good = [h for h in hops if h.log10_p <= KEEP and h.between <= 0.5 * h.coherence and SPREAD[0] <= h.spread <= SPREAD[1] and WIDTH[0] <= h.hi_hz - h.lo_hz <= WIDTH[1] and abs(h.hi_hz + h.lo_hz) <= 2 * OFF_CENTRE
            and max(abs(h.hi_hz), abs(h.lo_hz)) < 0.47 * min(fs, lb.FS_UL)]
    return good, n


class LightbridgeUplink(links.KeptRows, Verifier):
    """DJI Lightbridge 2 control uplink: cyclic prefixes of 11.43 us in symbols of 102.86 us, 1.2 MHz wide."""

    waveform_id = WAVEFORM_ID
    name = "DJI Lightbridge 2 control uplink"
    bandwidth_hz = 2.4e6
    oversample = 1.2
    centre_rule = "raster:1e6:0"
    min_snr_db = 0.0
    min_duration_s = 5.1e-4
    signature = "four OFDM symbols in a row of 91.43 us and a prefix of 11.43 us, 1.05 to 1.40 MHz wide"
    false_alarm = "(1 - |c|^2)^(D - 1), c the coherence over four prefixes, D = 40 us x the width filled, times every sample; no repetition between the prefixes, both edges seen"
    sources = ("o-gs/dji-firmware-tools wiki, P3X OFDM receiver board (derived from WiMAX)", "IEEE 802.16 (numerology)", "width and hops: measured on DroneDetect V2")
    evidence_form = "events"
    extent = Extent(MEASURED, 0.0, "the hop's band from its spectrum (1.19 MHz)", NOT_STATED, "the stretch where symbols repeat is found; it can begin after and end before the hop")
    occupied_hz = 1.19e6
    row_bytes_factor = 12.0
    max_rows = 16
    channels_at_once = 32
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = lb.UL_CHANNELS_HZ

    def centres(self, em, cand=None):
        """The nearest MHz at 2.4 GHz; elsewhere the box's own middle."""
        return super().centres(em, cand) if 2399e6 < em.fc < 2485e6 else [em.fc]

    def bound_events(self, events, search):
        return links.bound(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        return [self._result(*search(X[r][: int(nv[r])], fs), row.fc) for r, row in enumerate(rows)]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        return self._result(*search(iq, fs), fc)

    def _result(self, hops, n, fc):
        size = {"n": max(n, 1.0)}
        runs: list[list] = []
        for h in sorted(hops, key=lambda h: h.start):                 # runs of one hop, joined
            if runs and h.start - runs[-1][-1].stop < 8e-4:
                runs[-1].append(h)
            else:
                runs.append([h])
        events = []
        for r in runs:
            b = min(r, key=lambda h: h.log10_p)
            mid = fc + 0.5 * (b.lo_hz + b.hi_hz)
            events.append(Event(r[0].start, max(h.stop for h in r), mid - 0.5 * self.occupied_hz, mid + 0.5 * self.occupied_hz, kind="hop", log10_p=b.log10_p,
                                stats={"coherence": round(b.coherence, 3), "between": round(b.between, 3)}))
        pfa = self.bound_events(events, size)
        meas: dict = {"hops": len(events)}
        if events:
            meas.update(width_mhz=round(float(np.median([h.hi_hz - h.lo_hz for h in hops])) / 1e6, 2), centre_mhz=round(float(np.median([e.fc for e in events])) / 1e6, 2))
            ev = f"{len(events)} hops of symbols of 102.86 us ({max(h.coherence for h in hops):.2f} of the prefix repeated, {meas['width_mhz']} MHz wide), log10 Pfa {pfa:.1f}"
        else:
            ev = "no hop of 1.2 MHz with Lightbridge symbols"
        return self.result(pfa, score=float(len(events)), evidence=ev, measurements=meas, handoff={"hops": len(events)}, events=events, search=size)


VERIFIER = LightbridgeUplink()
