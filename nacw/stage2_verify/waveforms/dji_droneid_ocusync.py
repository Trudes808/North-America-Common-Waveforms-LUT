"""The identification burst of DJI aircraft with OcuSync ("DroneID"), signature: its two reference symbols in their places.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Zadoff-Chu sequences of length 601, roots 600 and 147, two symbols (142.7 us) apart, in a burst of 9 MHz and 0.65 ms sent about every
0.64 s on one of a few centres (nacw/core/uas/droneid.py has the sources). Both are correlated at every sample at two carrier offsets; a burst counts when the second stands where the first puts it.

False alarm: (1 - rho)^(D - 1) of the better of the two symbols, D the independent carriers of its window, times samples x 2 symbols x 2 offsets. The other one is a condition and is not counted.
Stage 3 decodes the burst from the samples the search kept.
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import known_symbol as ks
from ...core.extent import BURST, Extent, STANDARD
from ...core.types import Event
from ...core.uas import droneid as di
from ...core.uas import links
from ..base import Verifier

WAVEFORM_ID = "dji_droneid_ocusync"
SLACK = 3                              # samples the second symbol may stand off its place
OTHER_RHO = 0.03                       # what the second symbol has to hold there: five times what noise does
KEEP = -7.0


def search(X, nv, fs: float) -> list[list[dict]]:
    """Per row the bursts: {"at": first reference symbol (canonical samples), "p", "rho", "z": the burst's samples, "offset"}."""
    bank = di.bank()
    out = []
    for hits in ks.search_rows(X, nv, fs, bank, max_hits=256, spacing=256):
        got: list[dict] = []
        for h in hits:
            first = h.k == 0
            at = h.pos if first else h.pos - di.GAP
            if any(abs(at - g["at"]) < di.GAP for g in got):
                continue
            p = ks.log10_p(h, bank)
            if p > KEEP or _beside(h, bank, di.GAP if first else -di.GAP) < OTHER_RHO:
                continue
            got.append({"at": at, "p": p, "rho": h.rho, "z": h.snip, "from": bank.pre if first else bank.pre - di.GAP, "offset": h.offset_hz})
        out.append(got)
    return out


def _beside(h, bank, d: int) -> float:
    """rho of the other reference symbol, `d` samples on."""
    t = bank.symbols[1 - h.k]
    t = t / np.linalg.norm(t) * np.exp(2j * np.pi * h.offset_hz * np.arange(bank.n) / bank.fs)
    best = 0.0
    for e in range(-SLACK, SLACK + 1):
        a = bank.pre + d + e
        w = h.snip[a: a + bank.n] if a >= 0 else h.snip[:0]
        if len(w) == bank.n and np.any(w):
            best = max(best, abs(np.vdot(t, w)) ** 2 / float((np.abs(w) ** 2).sum()))
    return best


def burst_event(b: dict, fc: float, **kw) -> Event:
    t = (b["at"] - 3 * (di.N + di.CP) - di.LONG) / (di.N * di.SCS)
    return Event(max(t, 0.0), t + di.BURST_S, fc - 4.5e6, fc + 4.5e6, kind="burst", log10_p=float(b["p"]), stats={"rho": round(b["rho"], 3), "at": b["at"]}, **kw)


class DroneIdVerifier(links.KeptRows, Verifier):
    """DroneID burst: Zadoff-Chu symbols 600 and 147 of length 601, two symbols apart."""

    waveform_id = WAVEFORM_ID
    name = "DJI DroneID burst (OcuSync)"
    bandwidth_hz = 9.6e6
    oversample = 1.25
    centre_rule = "set:" + ",".join(f"{f:.0f}" for f in di.CHANNELS_HZ) + ":3e6"
    min_snr_db = 0.0
    min_duration_s = 6e-4
    signature = "two reference symbols on 601 carriers of 15 kHz, Zadoff-Chu roots 600 and 147, 142.7 us apart"
    false_alarm = "(1 - rho)^(D - 1) of the better symbol, D the independent carriers of its window, times samples x 2 symbols x 2 offsets; the other symbol is a condition"
    sources = ("Schiller et al., Drone Security and the Mysterious Case of DJI's DroneID, NDSS 2023", "DroneSecurity (AGPL-3.0)", "dji_droneid (MIT)")
    evidence_form = "events"
    extent = Extent(STANDARD, 9.0e6, "600 carriers of 15 kHz (Schiller et al., NDSS 2023)", BURST, "nine symbols, 0.643 ms, from the first reference symbol")
    occupied_hz = 9e6
    row_bytes_factor = 8.0
    max_rows = 8
    channels_at_once = 6
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = di.CHANNELS_HZ

    def bound_events(self, events, search):
        return links.bound(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        return [self._result(b, int(n), fs, row.fc) for b, n, row in zip(search(X, nv, fs), nv, rows)]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        return self._result(search([iq], [len(iq)], fs)[0], len(iq), fs, fc)

    def _result(self, bursts, n, fs, fc):
        size = {"n": ks.trials(n, fs, di.bank())}
        bursts = sorted(bursts, key=lambda b: b["at"])
        events = [burst_event(b, fc) for b in bursts]
        pfa = self.bound_events(events, size)
        ev = (f"{len(bursts)} bursts with both reference symbols (Zadoff-Chu 601, roots 600 and 147), the best holds {max(b['rho'] for b in bursts):.2f} of its window's energy, log10 Pfa {pfa:.1f}"
              if bursts else "no DroneID burst")
        return self.result(pfa, score=float(len(bursts)), evidence=ev, measurements={"bursts": len(bursts)}, handoff={"_bursts": bursts}, events=events, search=size)


VERIFIER = DroneIdVerifier()
