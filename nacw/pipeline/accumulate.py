"""LE-data evidence that adds up over a channel's searches (phase 11L, the live loop on 2.4 GHz).

LE data verifies when two different packets of one link are found, and a link sends a packet on one channel only now and then. Until
phase 11L a longer search of a channel analysed the earlier window again, and two packets of one link in two searches never
met. Here a search analyses only the signal since the last one, and the packets of all of them are judged together:

  * the search is the verifier's own (BluetoothLeDataVerifier: front end, packet search, both rates), which keeps the packets of
    both rates instead of the better rate's;
  * the packets found so far on the channel at one rate are bounded by the verifier's own `bound_events`, with the size of the whole
    search so far (`search_size` over all of them; windows summed), and checked by the demodulator's own `check_events`.

The figure is what one search over all that signal would give, less a packet cut by a window's edge. A repeated packet (a
retransmission, a recording that loops) is the same PDU and counts once, as within one search. Packets stay in memory only."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..core.ble.rows import by_length, stack_rows
from ..core.types import DemodResult, Payload
from ..stage2_verify.waveforms import bluetooth_le_data as s2
from ..stage3_demod.waveforms import bluetooth_le_data as s3

WAVEFORM = s2.WAVEFORM_ID
OVERLAP_S = 1e-3                 # the longest packet (2.1 ms at 1M is rare; data packets are 0.1 to 1 ms) across two windows
MAX_EVENTS = 3000                # per rate, the newest


class _BothRates(s2.BluetoothLeDataVerifier):
    """The verifier with every rate's packets kept in the result (handoff["_both"]: [(rate, events, windows)])."""

    def verify_rows(self, X, fs, rows):
        out: list = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._verify_group(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def _result(self, cands: list, ch):
        r = super()._result(cands, ch)
        r.handoff["_both"] = [(c[1], c[7], c[4]) for c in cands]
        return r


SEARCH = _BothRates()


@dataclass
class Evidence:
    """The LE-data packets found on one channel so far (event times in stream seconds)."""

    events: dict = field(default_factory=dict)             # rate -> [Event]
    windows: dict = field(default_factory=dict)            # rate -> windows searched
    seconds: float = 0.0                                   # signal analysed

    def add(self, both: list, t0: float, dur: float) -> None:
        for rate, evs, n_win in both:
            self.events[rate] = (self.events.get(rate, []) + [e.shifted(t0) for e in evs])[-MAX_EVENTS:]
            self.windows[rate] = self.windows.get(rate, 0) + int(n_win)
        self.seconds += dur

    def judge(self, fc: float, t0: float) -> tuple:
        """(VerifyResult, DemodResult) of everything found so far, times relative to stream time t0; the better rate."""
        best = None
        for rate in s2.RATES:
            evs = self.events.get(rate, [])
            pk = [e.stats["packet"] for e in evs]
            size = dict(s2.search_size(pk), rate=rate, n_win=self.windows.get(rate, 0))
            p = s2.VERIFIER.bound_events(evs, size)
            if best is None or (p is not None and (best[0] is None or p < best[0])):
                best = (p, rate, evs, size)
        p, rate, evs, size = best
        evs = [e.shifted(-t0) for e in evs]
        v = s2.VERIFIER.result(p, score=float(len(evs)), events=evs, search=size, measurements={"rate_hz": rate, "windows": size["n_win"]},
                               handoff={"fc_hz": fc, "rate_hz": rate},
                               evidence=f"LE {rate / 1e6:.0f}M: {len(evs)} packets in {self.seconds:.2f} s of the channel" + (f", log10 Pfa {p:.1f}" if p is not None else
                                                                                                      ", no access address with two distinct PDUs on one CRCInit"))
        bits, ok, weak = s3.DEMODULATOR.check_events(evs, size)
        d = DemodResult(WAVEFORM, attempted=True, ok=ok, weak=weak, integrity_bits=float(bits), n_ok=len(evs) if ok else 0, n_tried=len(evs), search=size,
                        events=evs, evidence=f"LE {rate / 1e6:.0f}M: distinct PDUs of one link agree, {bits:.0f} integrity bits over {self.seconds:.2f} s of the channel")
        if ok:
            d.variant, d.payload, d.depth = f"{rate / 1e6:.0f}M", Payload.UNKNOWN, "D3"
            d.encryption = "not read: an LE data PDU header carries no encryption flag (a MIC only lengthens the payload)"
        return v, d


def search(ems: list) -> list:
    """The verifier's search of each emission (a channel over its new signal), batched: [[(rate, events, windows)] or None]."""
    from ..core import stage_engine
    from ..core.blas import blas_threads
    t0 = time.perf_counter()
    with blas_threads(1), stage_engine.stage_scope():
        vs = SEARCH.verify_many(ems, [None] * len(ems))
    out = [v.handoff.get("_both") for v in vs]
    for v in vs:
        v.seconds = (time.perf_counter() - t0) / max(len(vs), 1)
    return out


__all__ = ["Evidence", "OVERLAP_S", "SEARCH", "WAVEFORM", "search"]
