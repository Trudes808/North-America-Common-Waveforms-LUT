"""LTE licensed-assisted access in band 46 (5150-5925 MHz), signature: one PSS and SSS name a cell, its reference signal over the whole 20 MHz carrier proves it.

A secondary cell in unlicensed spectrum (frame structure type 3): bursts of 1 to 10 ms after listen-before-talk, no broadcast channel, so nothing of lte_downlink's
confirmation (the MIB's CRC) exists and its fold over many half-frames asks for more synchronisation signals than a burst holds. The search and the derivation of the bound
are in nacw/core/lte/laa.py. Each burst found is an event of its own; the ceiling is VERIFIED: what carries a check in such a carrier (the control channels, 16 bits masked
with a device's own number) is not read.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import xp_of
from ...core.dsp.resample import fft_resample, mix
from ...core.extent import BURST, DECODED, Extent
from ...core.lte import laa
from ...core.types import Event, Level
from ..base import Verifier

WAVEFORM_ID = "lte_laa_b46"
# the 20 MHz carriers of band 46 (TS 36.104 V18.8.0 5.7.3, NOTE 3), each allowed up to two 100 kHz steps off it
CHANNELS_HZ = tuple(1e6 * f for f in (*range(5160, 5341, 20), *range(5480, 5721, 20), *range(5745, 5906, 20)))
OFFSETS_HZ = (0.0, -100e3, 100e3, -200e3, 200e3)
SEGMENT_S = 0.165                       # one search covers this much: a discovery signal comes every 40, 80 or 160 ms
MAX_SEGMENTS = 6                        # ... and so many of them are read from a long box
OCCUPIED_HZ = 18.0e6
MAX_CHANNELS = 8


class LteLaaVerifier(Verifier):
    """Cell reference signal of the identity one PSS and SSS give, per burst."""

    waveform_id = WAVEFORM_ID
    name = "LTE licensed-assisted carrier (PSS / SSS and CRS)"
    bandwidth_hz = 18.4e6
    oversample = 1.05
    occupied_hz = OCCUPIED_HZ
    centre_rule = "box"                 # centres() below: the channels of the band's own list
    min_snr_db = -6.0
    min_duration_s = 0.8e-3
    cost = 4.0
    ceiling = Level.VERIFIED
    all_channels = True
    signature = ("PSS (3 roots x 5 carrier offsets) and SSS (168 x subframe 0 / 5) once, then the cell reference signal of the identity they give: 796 products of neighbouring "
                 "pilots over the four reference symbols and 100 resource blocks of that subframe; every other subframe on the same clock for the extent of the bursts")
    false_alarm = ("log10 Pfa = log10(places at 1.92 MSps x 5 raster offsets x channels x 504 identities x 10 subframe numbers) + log10 8 - 0.854 T / ln 10, T = |sum w conj(rho)|^2 / "
                   "sum |w|^2: a Hoeffding bound over the pseudo-random QPSK reference sequence, for any received signal that does not hold it, noise or not (nacw/core/lte/laa.py). "
                   "The PSS and SSS are extra conditions, not counted")
    sources = ("3GPP TS 36.211 V19.3.0 4.3, 6.6, 6.10.1, 6.11.1, 6.11.2, 6.11A", "3GPP TS 36.104 V18.8.0 5.7.3 (the carriers of band 46)", "3GPP TS 37.213 V18.4.0 4.1.1")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the resource blocks in which the cell's reference signal is found x 180 kHz (3GPP TS 36.211, 6.10.1)",
                    BURST, "each burst, from its first to its last symbol on the cell's own clock (3GPP TS 36.211, 4.3)")

    def centres(self, em, cand=None):
        """The channels at least half of which the box covers, or that cover half of it; nearest first."""
        lo, hi = em.fc - 0.5 * em.bw, em.fc + 0.5 * em.bw
        got = [f for f in CHANNELS_HZ if min(hi, f + 9e6) - max(lo, f - 9e6) >= 0.5 * min(em.bw, OCCUPIED_HZ)]
        return sorted(got, key=lambda f: abs(f - em.fc))[:MAX_CHANNELS]

    def bound_events(self, events, search):
        """The best single burst times everything searched: each burst's term holds for any identity, place and subframe number."""
        ps = [e.log10_p for e in events if e.log10_p is not None]
        return min(0.0, math.log10(max(float(search.get("n", 1.0)), 1.0)) + min(ps)) if ps else None

    def channel_summary(self, r):
        return {k: r.measurements[k] for k in ("pci", "carrier_mhz", "bursts") if k in r.measurements}

    def verify_iq(self, iq, fs, fc):
        xp = xp_of(iq)
        seg = int(SEGMENT_S * fs)
        parts = [(a, iq[a: a + seg]) for a in range(0, min(len(iq), MAX_SEGMENTS * seg), seg)]
        parts = [(a, x) for a, x in parts if len(x) >= self.min_duration_s * fs]
        n_hyp, events, cells = 0.0, [], {}
        for a, x in parts:
            n = len(x)
            n23, n192 = int(round(n * laa.FS_CRS / fs)), int(round(n * laa.LTE_FS / fs))
            x23 = fft_resample(x, n23) if n23 != n else x.astype(xp.complex64)
            off = np.array(OFFSETS_HZ)
            x192 = xp.stack([fft_resample(mix(x, -o, fs) if o else x, n192) for o in off])
            n_hyp += laa.hypotheses(n192, len(off))
            for c in laa.find(x23, n23 / n * fs, x192, n192 / n * fs, off):
                k = cells.setdefault(c.pci, {"cell": c, "bursts": 0, "syncs": 0, "n_rb": 0})
                k["bursts"] += len(c.bursts)
                k["syncs"] += c.syncs
                k["n_rb"] = max(k["n_rb"], c.n_rb)
                f = fc + c.offset_hz + c.cfo_hz
                half = 0.5 * c.n_rb * 180e3
                events += [Event(a / fs + b.t0, a / fs + b.t1, f - half, f + half, kind="downlink burst", log10_p=b.log10_p, group=c.pci,
                                 identity={"pci": int(c.pci)}, stats={"subframes": b.subframes, "synced": b.synced}) for b in c.bursts]
        search = {"n": n_hyp, "window_s": len(iq) / fs}
        if not cells:
            return self.result(None, evidence=f"no cell reference signal behind the synchronisation signals of {fc / 1e6:g} MHz", events=[], search=search)
        lp = self.bound_events(events, search)
        top = max(cells.values(), key=lambda k: -k["cell"].log10_p)
        c = top["cell"]
        events.sort(key=lambda e: e.t0)
        meas = {"pci": int(c.pci), "cells": sorted(int(p) for p in cells), "carrier_mhz": round(top["n_rb"] / 5), "bursts": top["bursts"], "sync_signals": top["syncs"],
                "raster_offset_hz": int(c.offset_hz), "carrier_offset_hz": int(round(c.cfo_hz)), "longest_burst_ms": round(1e3 * max(e.t1 - e.t0 for e in events), 2)}
        ev = (f"LTE cell {c.pci} without a broadcast channel at {fc / 1e6:g} MHz: PSS / SSS in {top['syncs']} subframes, its reference signal over {top['n_rb']} resource blocks in "
              f"{top['bursts']} bursts (log10 Pfa {lp:.1f})")
        return self.result(lp, score=-lp, evidence=ev, measurements=meas, handoff={k: meas[k] for k in ("pci", "carrier_mhz", "bursts")}, events=events, search=search)


VERIFIER = LteLaaVerifier()
