"""DJI Lightbridge 2 video downlink (aircraft to controller), 10 MHz: the preamble in front of each burst.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). One period of 91.43 us without a prefix, BPSK on the 432 even carriers of 10.9375 kHz, the bits of a shift register of 11 (that of the 802.16 pilots read backwards;
nacw/core/uas/lightbridge.py: what is public of this link, and what was measured on two aircraft). Correlated at every sample and four carrier offsets.

False alarm: (1 - rho)^(D - 1) of the best preamble, D the independent carriers of its window (up to 390), times samples x 4 offsets. The search looks at 9.5 MHz; a filter edge inside it is levelled.
A WiMAX base station has the same carriers but another preamble (every third carrier); none is in these bands.
"""
from __future__ import annotations

from ...core.backend import on_gpu
from ...core.dsp import known_symbol as ks
from ...core.extent import Extent, NOT_STATED, STANDARD
from ...core.uas import lightbridge as lb
from ...core.uas import links
from ..base import Verifier

WAVEFORM_ID = "dji_lightbridge_link"
KEEP = -6.0
REACH_S = 12e-3                        # bursts of up to 8 ms were seen


def search(X, nv, fs: float) -> list:
    """[(hits, their log10 p)] per row."""
    bank = lb.downlink_bank()
    out = []
    for hits in ks.search_rows(X, nv, fs, bank, max_hits=512, spacing=1100):
        ps = [ks.log10_p(h, bank, lb.HALF) for h in hits]
        sel = [i for i, p in enumerate(ps) if p <= KEEP]
        out.append(([hits[i] for i in sel], [ps[i] for i in sel]))
    return out


class LightbridgeDownlink(links.KeptRows, Verifier):
    """DJI Lightbridge 2 video downlink: the BPSK preamble on the even carriers."""

    waveform_id = WAVEFORM_ID
    name = "DJI Lightbridge 2 video downlink"
    bandwidth_hz = 9.6e6
    oversample = 1.25
    centre_rule = "raster:10e6:2406.5e6"
    min_snr_db = 0.0
    min_duration_s = 1e-4
    signature = "a preamble of 91.43 us: BPSK on 432 even carriers of 10.9375 kHz, bits of x^11 + x^2 + 1 from ones"
    false_alarm = "(1 - rho)^(D - 1) of the best preamble, D the independent carriers of its window, times samples x 4 offsets"
    sources = ("o-gs/dji-firmware-tools wiki, P3X OFDM receiver board (derived from WiMAX)", "IEEE 802.16 (numerology, pilot generator)", "preamble: measured on DroneDetect V2")
    evidence_form = "events"
    extent = Extent(STANDARD, 9.45e6, "864 carriers of 10.9375 kHz, measured (wave 3J)", NOT_STATED, "the preamble is placed; the burst's length is not said, 1 to 8 ms")
    occupied_hz = 9.46e6
    row_bytes_factor = 8.0
    max_rows = 8
    channels_at_once = 8
    probes = (4, 0.05)
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = lb.DL_CHANNELS_HZ

    def centres(self, em, cand=None):
        """The nearest channel of the raster seen at 2.4 GHz; elsewhere the box's own middle, the raster there is not known."""
        return super().centres(em, cand) if 2399e6 < em.fc < 2485e6 else [em.fc]

    def bound_events(self, events, search):
        return links.bound(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        return [self._result(*r, int(n), fs, row.fc) for r, n, row in zip(search(X, nv, fs), nv, rows)]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        return self._result(*search([iq], [len(iq)], fs)[0], len(iq), fs, fc)

    def _result(self, hits, ps, n, fs, fc):
        bank = lb.downlink_bank()
        size = {"n": ks.trials(n, fs, bank)}
        events = links.symbol_events(hits, ps, bank, fc, self.occupied_hz, REACH_S, "preamble", KEEP)
        pfa = self.bound_events(events, size)
        ev = (f"{len(events)} Lightbridge preambles, the best holds {max(e.stats['rho'] for e in events):.2f} of its window's energy, log10 Pfa {pfa:.1f}" if events else "no Lightbridge preamble")
        return self.result(pfa, score=float(len(events)), evidence=ev, measurements={"preambles": len(events)}, handoff={"preambles": len(events)}, events=events, search=size)


VERIFIER = LightbridgeDownlink()
