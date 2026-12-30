"""LTE licensed-assisted access in band 46 (5150-5925 MHz), signature: one PSS and SSS name a cell, its reference signal over the whole 20 MHz carrier proves it.

A secondary cell in unlicensed spectrum (frame structure type 3): bursts of 1 to 10 ms after listen-before-talk, no broadcast channel, so nothing of lte_downlink's
confirmation (the MIB's CRC) exists and its fold over many half-frames asks for more synchronisation signals than a burst holds. The search and the derivation of the bound
are in nacw/core/lte/laa.py. Each burst found is an event of its own; the ceiling is VERIFIED: what carries a check in such a carrier (the control channels, 16 bits masked
with a device's own number) is not read.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.backend import xp_of
from ...core.dsp._util import fft_of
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
MIN_S = 0.8e-3                          # a discovery signal lasts 12 symbols, 0.86 ms
OCCUPIED_HZ = 18.0e6
MAX_CHANNELS = 8


def _cuts(x, n23: int, n192: int, shifts):
    """The record at 23.04 MSps (n23,) and its middle at 1.92 MSps about each raster offset (O, n192), all from one Fourier transform; shifts: the offsets in its bins."""
    xp, F = xp_of(x), fft_of(x)
    n = len(x)
    X = F.fft(x.astype(xp.complex64))

    def part(m, shift):
        m2 = min(m, n)
        k = np.arange(-(m2 // 2), m2 - m2 // 2)
        Y = xp.zeros(m, dtype=xp.complex64)
        Y[xp.asarray(k % m)] = X[xp.asarray((k + shift) % n)]
        return Y * (m / n)
    return F.ifft(part(n23, 0)), F.ifft(xp.stack([part(n192, int(s)) for s in shifts]), axis=-1)


def search(iq, fs: float) -> list:
    """[(first sample, its cells (laa.find), hypotheses counted)] of the segments of a carrier's cut. A cell found in one segment is followed on its clock in those where none of
    its synchronisation signals was found: the count of the search holds for any cell and place, so nothing is added to it."""
    seg, off = int(SEGMENT_S * fs), np.array(OFFSETS_HZ)
    out, records = [], []
    for a in range(0, min(len(iq), MAX_SEGMENTS * seg), seg):
        x = iq[a: a + seg]
        n = len(x)
        if n < MIN_S * fs:
            continue
        n23, n192 = int(round(n * laa.FS_CRS / fs)), int(round(n * laa.LTE_FS / fs))
        x23, x192 = _cuts(x, n23, n192, np.rint(off * n / fs).astype(int))
        out.append((a, laa.find(x23, n23 / n * fs, x192, n192 / n * fs, off), laa.hypotheses(n192, len(off))))
        records.append((x23, n23 / n * fs))
    known = [(a, c) for a, cells, _ in out for c in cells]
    for (a, cells, _), (x23, fs23) in zip(out, records):
        for pci in {c.pci for _, c in known} - {c.pci for c in cells}:
            b, c = min(((b, c) for b, c in known if c.pci == pci), key=lambda k: abs(k[0] - a))
            more = laa.follow(x23, fs23, c, c.clock + (b - a) / fs)
            if more is not None:
                cells.append(more)
    return out


def _joined(events: list, seg_s: float) -> list:
    """A burst that runs over the seam of two segments is one: the subframe on the seam is whole in neither, so up to 1.1 ms there may be unread."""
    out: list = []
    for e in events:
        p = out[-1] if out else None
        seam = round(e.t0 / seg_s) * seg_s
        if p is not None and p.group == e.group and seam > 0 and seam - 1.1e-3 <= p.t1 <= seam + 1e-6 and e.t0 - p.t1 <= 1.1e-3:
            st = {"subframes": p.stats["subframes"] + e.stats["subframes"], "synced": p.stats["synced"] or e.stats["synced"]}
            out[-1] = replace(p, t1=e.t1, log10_p=min(p.log10_p, e.log10_p), stats=st)
        else:
            out.append(e)
    return out


class LteLaaVerifier(Verifier):
    """Cell reference signal of the identity one PSS and SSS give, per burst."""

    waveform_id = WAVEFORM_ID
    name = "LTE licensed-assisted carrier (PSS / SSS and CRS)"
    bandwidth_hz = 18.4e6
    oversample = 1.05
    occupied_hz = OCCUPIED_HZ
    centre_rule = "box"                 # centres() below: the channels of the band's own list
    min_snr_db = -6.0
    min_duration_s = MIN_S
    cost = 4.0
    ceiling = Level.VERIFIED
    all_channels = True
    signature = ("PSS (3 roots x 5 carrier offsets) and SSS (168 x subframe 0 / 5) once, then the cell reference signal of the identity they give: 796 products of neighbouring "
                 "pilots over the four reference symbols and 100 resource blocks of that subframe; every other subframe on the same clock for the extent of the bursts")
    false_alarm = ("log10 Pfa = log10(places at 1.92 MSps x 5 raster offsets x channels x 504 identities x 10 subframe numbers) + log10 48 - 0.854 T / ln 10, T = |sum w conj(rho)|^2 / "
                   "sum |w|^2, the best of six weightings of the symbols: a Hoeffding bound over the pseudo-random QPSK reference sequence, for any received signal that does not hold it, noise or not (nacw/core/lte/laa.py). "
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
        n_hyp, events, cells = 0.0, [], {}
        for a, found, n in search(iq, fs):
            n_hyp += n
            for c in found:
                k = cells.setdefault(c.pci, {"cell": c, "syncs": 0, "n_rb": 0})
                k["syncs"] += c.syncs
                k["n_rb"] = max(k["n_rb"], c.n_rb)
                f = fc + c.offset_hz + c.cfo_hz
                half = 0.5 * c.n_rb * 180e3
                events += [Event(a / fs + b.t0, a / fs + b.t1, f - half, f + half, kind="downlink burst", log10_p=b.log10_p, group=c.pci,
                                 identity={"pci": int(c.pci)}, stats={"subframes": b.subframes, "synced": b.synced}) for b in c.bursts]
        size = {"n": n_hyp, "window_s": len(iq) / fs}
        if not cells:
            return self.result(None, evidence=f"no cell reference signal behind the synchronisation signals of {fc / 1e6:g} MHz", events=[], search=size)
        events = _joined(sorted(events, key=lambda e: (e.group, e.t0)), int(SEGMENT_S * fs) / fs)
        for p, k in cells.items():
            k["bursts"] = sum(e.group == p for e in events)
        lp = self.bound_events(events, size)
        top = max(cells.values(), key=lambda k: -k["cell"].log10_p)
        c = top["cell"]
        events.sort(key=lambda e: e.t0)
        meas = {"pci": int(c.pci), "cells": sorted(int(p) for p in cells), "carrier_mhz": round(top["n_rb"] / 5), "bursts": top["bursts"], "sync_signals": top["syncs"],
                "raster_offset_hz": int(c.offset_hz), "carrier_offset_hz": int(round(c.cfo_hz)), "longest_burst_ms": round(1e3 * max(e.t1 - e.t0 for e in events), 2)}
        ev = (f"LTE cell {c.pci} at {fc / 1e6:g} MHz: PSS / SSS in {top['syncs']} subframes, its reference signal over {top['n_rb']} resource blocks in "
              f"{top['bursts']} bursts (log10 Pfa {lp:.1f})")
        return self.result(lp, score=-lp, evidence=ev, measurements=meas, handoff={k: meas[k] for k in ("pci", "carrier_mhz", "bursts")}, events=events, search=size)


VERIFIER = LteLaaVerifier()
