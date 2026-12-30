"""DJI OcuSync control uplink (controller to aircraft): hops of 1.1 MHz, 0.4 to 0.5 ms long, on channels 2 MHz apart, with one or more reference symbols.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). A hop is 6 or 7 OFDM symbols of 72 carriers 15 kHz apart; its first symbol and its sixth or seventh are a Zadoff-Chu sequence of length 73 whose
root is another one in each generation (nacw/core/uas/ocusync.py). The symbol is correlated at every sample and three carrier offsets (nacw/core/dsp/known_symbol.py).

False alarm: (1 - rho)^(D - 1) of the best symbol, D the independent carriers its window really holds (up to 65), times every sample, symbol and offset. 72 carriers are few, so:
  * the root is measured on the best symbol and has to be this one within ROOT_SLACK: LTE's uplink reference symbols of six blocks have length 71, and one of their roots lies 0.1 beside;
  * a weak fit is refused where a clean sequence of another root stands within one symbol of it (`another_chirp`);
  * the carriers just outside the hop have to be empty: the downlink of generation 2 has all but the same sequence and goes on there;
  * the second reference symbol of the hop is looked for where the generation has it. It is reported, not counted: noise that repeats at that distance would come back there.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import known_symbol as ks
from ...core.extent import BURST, Extent, STANDARD
from ...core.types import Event
from ...core.uas import links, ocusync as oc
from ..base import Verifier

WAVEFORM_ID = "dji_ocusync_uplink"
KEEP = -9.0
ROOT_SLACK = 0.06
CHECKED = 8
BESIDE = 0.7                           # the carriers just outside a hop hold at most 1 - BESIDE x rho of the power of those inside (1 - rho when it is noise)
CLEAR_RHO = 0.7                        # below it a window may hold a piece of another sequence


def partner(h, bank) -> bool:
    """A second reference symbol of the same hop where the generation has one, before or after this one."""
    gen = bank.names[h.k]
    t = bank.symbols[h.k]
    t = t / np.linalg.norm(t)
    ds = oc.UL_PARTNER[gen] + ((137.0,) if gen == 1 else ())
    for d in ds + tuple(-d for d in ds):
        for e in (-2, -1, 0, 1, 2):
            a = bank.pre + int(round(d)) + e
            w = h.snip[a: a + bank.n] if a >= 0 else h.snip[:0]
            if len(w) == bank.n:
                p = float((np.abs(w) ** 2).sum())
                if p > 0 and abs(np.vdot(t * np.exp(2j * np.pi * h.offset_hz * np.arange(bank.n) / bank.fs), w)) ** 2 > 0.4 * p:
                    return True
    return False


def _own_root(h, bank) -> bool:
    root = oc.UL_ROOTS[bank.names[h.k]]
    if abs(oc.root_error(ks.carriers_of(h.snip[bank.pre: bank.pre + bank.n], bank, h.offset_hz), oc.UL_LENGTH, root)) > ROOT_SLACK:
        return False
    return h.rho >= CLEAR_RHO or not oc.another_chirp(h.snip, bank.pre, bank.n, bank.half, oc.UL_LENGTH, root)


def search(X, nv, fs: float) -> list:
    """[(hits, their log10 p)] per row: the symbols whose measured root is the one they were found with."""
    bank = oc.uplink_bank()
    out = []
    for hits in ks.search_rows(X, nv, fs, bank, max_hits=1024, spacing=96):
        got = []
        asked: Counter = Counter()
        for h in hits:                                                   # best first
            p = ks.log10_p(h, bank)
            if p > KEEP:
                continue
            asked[h.k] += 1
            if (asked[h.k] <= CHECKED or h.rho < CLEAR_RHO) and not _own_root(h, bank):      # a strong fit after CHECKED of its kind is taken as they were
                continue
            got.append((h, p))
        # the 20 MHz downlink of generation 2 has all but the same sequence (822 / 1201 = 0.6844, 50 / 73 = 0.6849): seen through a hop's channel it fits, but it goes on beside it
        io = [oc.beside(h.snip[bank.pre:], bank.n, bank.half, bank.guard) + (1 - BESIDE * h.rho,) for h, _ in got]
        strong = [(g, q) for g, q in zip(got, io) if g[0].rho >= 0.5]                                       # one by one where a symbol stands well above the noise
        alone = [(g, q) for g, q in strong if q[0] <= q[1] * q[2]]
        gone = {g[0].k for g, _ in strong if sum(a[0][0].k == g[0].k for a in alone) < 0.1 * sum(b[0][0].k == g[0].k for b in strong)}      # nine in ten go on beside the channel: so do the rest
        got = [(g, q) for g, q in zip(got, io) if g[0].rho < 0.5 or g[0].k not in gone and q[0] <= q[1] * q[2]]
        for k in {g[0].k for g, _ in got}:                                                                  # and all weaker ones of a kind together
            weak = [q for g, q in got if g[0].k == k and g[0].rho < 0.5]
            if weak and sum(q[0] for q in weak) > sum(q[1] * q[2] for q in weak):
                got = [(g, q) for g, q in got if g[0].k != k or g[0].rho >= 0.5]
        got = [g for g, _ in got]
        out.append(([h for h, _ in got], [p for _, p in got]))
    return out


class OcuSyncUplink(links.KeptRows, Verifier):
    """DJI OcuSync 1, 2 and 3 control uplink: Zadoff-Chu reference symbols of its hops."""

    waveform_id = WAVEFORM_ID
    name = "DJI OcuSync control uplink"
    bandwidth_hz = 1.3e6
    oversample = 1.25
    centre_rule = "raster:2e6:2401.5e6"
    min_snr_db = 0.0
    min_duration_s = 1e-4
    signature = "hops of 72 carriers of 15 kHz with a Zadoff-Chu reference symbol, length 73, root 40, 50 or 26 (OcuSync 1, 2, 3)"
    false_alarm = "(1 - rho)^(D - 1) of the best symbol, D the independent carriers of its window, times samples x 3 symbols x 3 offsets; the root measured on it within 0.06"
    sources = ("dji/ocusync2 notes of T. Binns (numerology)", "Schiller et al., NDSS 2023, DroneSecurity (73 carriers, 7 symbols, references first and last)", "roots and raster: measured on DroneDetect V2")
    evidence_form = "events"
    extent = Extent(STANDARD, 1.08e6, "72 carriers of 15 kHz (measured: 1.1 MHz)", BURST, "the hop's own edges about its reference symbol, measured")
    occupied_hz = 1.1e6
    row_bytes_factor = 8.0
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = oc.UL_CHANNELS_HZ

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
        bank = oc.uplink_bank()
        size = {"n": ks.trials(n, fs, bank)}
        hops: list[Event] = []
        paired = 0
        for h, p in sorted(zip(hits, ps), key=lambda q: q[1]):       # one event per hop: its strongest symbol, over the burst's own length
            a, b = links.edges(h.snip, bank.fs)
            t0, t1 = (h.pos - bank.pre + a) / bank.fs, (h.pos - bank.pre + b) / bank.fs
            if any(t0 < e.t1 and e.t0 < t1 for e in hops):
                continue
            two = partner(h, bank)
            paired += two
            hops.append(Event(max(t0, 0.0), t1, fc - 0.5 * self.occupied_hz, fc + 0.5 * self.occupied_hz, kind="hop", log10_p=float(p), stats={"generation": bank.names[h.k], "rho": round(h.rho, 3), "second": two}))
        pfa = self.bound_events(hops, size)
        gen = Counter(e.stats["generation"] for e in hops).most_common(1)[0][0] if hops else 0
        meas = {"generation": gen, "hops": len(hops), "hops_with_second_reference": paired}
        if hops:
            meas["hop_ms_median"] = round(float(np.median([e.t1 - e.t0 for e in hops])) * 1e3, 3)
            ev = f"OcuSync {gen} uplink: {len(hops)} hops with the reference symbol (Zadoff-Chu 73, root {oc.UL_ROOTS[gen]}), {paired} with a second one in its place, log10 Pfa {pfa:.1f}"
        else:
            ev = "no OcuSync uplink reference symbol"
        return self.result(pfa, score=float(len(hops)), evidence=ev, measurements=meas, handoff={"generation": gen}, events=hops, search=size)


VERIFIER = OcuSyncUplink()
