"""DJI OcuSync video downlink (aircraft to controller), 20 MHz: the reference symbols of its bursts.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Every 7 OFDM symbols or so a burst has a reference symbol, a Zadoff-Chu sequence of length 1201 on 15 kHz carriers; its root is another one in
each generation (nacw/core/uas/ocusync.py says what is public and what was measured). The three symbols, each at two carrier offsets, are correlated at every sample with the middle 9 MHz of the
channel (nacw/core/dsp/known_symbol.py).

False alarm: (1 - rho)^(D - 1) of the best symbol, D the independent carriers its window really holds (up to 540), times every sample, symbol and offset searched. Other formats with 15 kHz carriers (LTE,
NR) have other sequences and other lengths; a Zadoff-Chu sequence of another root agrees in 1 / 1201 of its energy. A sweep is a Zadoff-Chu sequence of some root: the root itself is measured on the best
symbol (`root_error`) and has to be this one to a tenth.

The centre is known to 2 MHz only: a Zadoff-Chu sequence shifted in frequency looks like itself shifted in time, and the raster of the maker is not published.
"""
from __future__ import annotations

from collections import Counter

from ...core.backend import on_gpu
from ...core.dsp import known_symbol as ks
from ...core.extent import Extent, NOT_STATED
from ...core.uas import links, ocusync as oc
from ..base import Verifier

WAVEFORM_ID = "dji_ocusync_link"
KEEP = -7.0
REACH_S = 9 * 71.4e-6
ROOT_SLACK = 0.12


def search(X, nv, fs: float) -> list:
    """[(hits, their log10 p, best generation)] per row."""
    bank = oc.downlink_bank()
    out = []
    for hits in ks.search_rows(X, nv, fs, bank, max_hits=1024):
        ps = [ks.log10_p(h, bank) for h in hits]
        good = sorted([(p, i) for i, p in enumerate(ps) if p <= KEEP])
        kept = {hits[i].k for _, i in good[:1] if abs(oc.root_error(ks.carriers_of(hits[i].snip[bank.pre: bank.pre + bank.n], bank, hits[i].offset_hz), oc.DL_LENGTH, oc.DL_ROOTS[bank.names[hits[i].k]])) <= ROOT_SLACK}
        sel = [i for _, i in good if hits[i].k in kept]              # one aircraft sends one generation: the best symbol names it
        out.append(([hits[i] for i in sel], [ps[i] for i in sel]))
    return out


class OcuSyncDownlink(links.KeptRows, Verifier):
    """DJI OcuSync 1, 2 and 3 video downlink: Zadoff-Chu reference symbols of the generation's root."""

    waveform_id = WAVEFORM_ID
    name = "DJI OcuSync video downlink"
    bandwidth_hz = 9.2e6
    oversample = 1.25
    centre_rule = "raster:2e6:2402.5e6"
    min_snr_db = 0.0
    min_duration_s = 1e-4
    signature = "reference symbols on 15 kHz carriers: Zadoff-Chu, length 1201, root 193, 822 or 734 (OcuSync 1, 2, 3), seen over the middle 9 MHz"
    false_alarm = "(1 - rho)^(D - 1) of the best symbol, D the independent carriers of its window, times samples x 3 symbols x 2 offsets; the root measured on it within 0.12"
    sources = ("dji/ocusync2 notes of T. Binns (numerology, lengths)", "Schiller et al., NDSS 2023", "roots: measured on DroneDetect V2")
    evidence_form = "events"
    extent = Extent(NOT_STATED, 0.0, "1200 carriers of 15 kHz fill 18 MHz, but the centre is known only to about 3 MHz: a box must not be cut by it", NOT_STATED, "reference symbols are placed; bursts are 1 to 6 ms")
    occupied_hz = 18e6
    row_bytes_factor = 8.0
    max_rows = 8
    channels_at_once = 8                # pipeline.emitters: 0.13 GB a channel and second
    probes = (4, 0.05)                  # every channel is asked in so many pieces of so many seconds, the ones that answer are read whole
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = oc.DL_CHANNELS_HZ
    same_within_hz = 17e6               # the same downlink answers on neighbouring channels of the raster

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
        bank = oc.downlink_bank()
        size = {"n": ks.trials(n, fs, bank)}
        events = links.symbol_events(hits, ps, bank, fc, self.occupied_hz, REACH_S, "reference symbol", KEEP)
        pfa = self.bound_events(events, size)
        gen = Counter(e.stats["generation"] for e in events).most_common(1)[0][0] if events else 0
        meas = {"generation": gen, "reference_symbols": len(events)}
        if events:
            meas["on_s"] = round(float(sum(e.t1 - e.t0 for e in events)), 4)
            ev = f"OcuSync {gen} downlink: {len(events)} reference symbols (Zadoff-Chu 1201, root {oc.DL_ROOTS[gen]}), the best holds {max(e.stats['rho'] for e in events):.2f} of its window's energy, log10 Pfa {pfa:.1f}"
        else:
            ev = "no OcuSync reference symbol"
        return self.result(pfa, score=float(len(events)), evidence=ev, measurements=meas, handoff={"generation": gen}, events=events, search=size)


VERIFIER = OcuSyncDownlink()
