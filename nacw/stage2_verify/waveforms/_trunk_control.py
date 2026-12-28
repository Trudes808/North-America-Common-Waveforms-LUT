"""Stage 2 of the trunked control channels (motorola_type2_control, edacs_control): a continuous 2-level FSK carrier whose sync word comes back at the frame length (core.dsp.frame_train).

Bound, per lock (one stretch of about a second): N V(m b, e) / 2^(m b), b the sync bits that count, m the frames of the stretch that differ from one another, e their wrong sync bits, N = bit
phases x places in the frame x 2 polarities x stretches of the whole search. The record's bound is its best lock's; the channels of a box add their N (merge_search)."""
from __future__ import annotations

from ...core.dsp import frame_train as ft
from ...core.events import span_event
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier


class TrunkControlVerifier(Verifier):
    rate: float = 0.0
    sps: int = 0                       # samples per bit of the discriminator
    step: int = 1                      # samples between two bit phases tried
    cuts: tuple = (0.0, 0.0)           # Hz: channel filter before and after the carrier is centred
    frame: ft.Frame | None = None
    what: str = ""

    centre_rule = "box"
    oversample = 2.0
    min_snr_db = 6.0
    evidence_form = "events"           # one event per frame of a lock, group = the lock

    def locks(self, iq, fs):
        f, f_off = ft.discriminator(iq, fs, self.rate, self.sps, *self.cuts)
        found, n = ft.search(f, self.sps, self.frame, self.step)
        return found, n, f_off

    def bound_events(self, events, search):
        by: dict = {}
        for e in events:
            if e.stats.get("new"):
                by.setdefault(e.group, []).append(e.stats["n_err"])
        return min((ft.bound(v, self.frame, float(search.get("n", 1.0))) for v in by.values()), default=None)

    def verify_iq(self, iq, fs, fc):
        found, n, f_off = self.locks(iq, fs)
        size = {"n": n}
        good = [k for k in found if k["log10_pfa"] <= VERIFY_MAX_LOG10_PFA]
        lead, rate = self.frame.lead, self.rate
        ev = [span_event(max(0.0, t / (rate * self.sps) - lead / rate), t / (rate * self.sps) + (self.frame.length - lead) / rate, fc + f_off + k["dc"], self.occupied_hz, "frame", group=i,
                         stats={"n_err": int(e), "new": bool(w)}) for i, k in enumerate(good) for t, e, w in zip(k["t"], k["err"], k["new"])]
        if not good:
            best = min((k["log10_pfa"] for k in found), default=None)
            return self.result(best, evidence=f"no {self.what} sync word at its frame length", events=[], search=size, handoff={"_locks": [], "_f_off": f_off},
                               measurements={"carrier_offset_hz": round(f_off)})
        best = min(good, key=lambda k: k["log10_pfa"])
        frames, wrong, new = sum(len(k["t"]) for k in good), int(sum(k["err"].sum() for k in good)), int(sum(k["new"].sum() for k in good))
        pfa = self.bound_events(ev, size)
        meas = {"carrier_offset_hz": round(f_off + best["dc"]), "bit_rate_hz": rate, "frames": frames, "distinct_frames": new, "sync_bits_wrong": wrong, "sync_bits": frames * len(self.frame.sync),
                "deviation_hz": round(best["dev"]), "inverted": best["inverted"]}
        return self.result(pfa, score=float(-best["log10_pfa"]), measurements=meas, events=ev, search=size, handoff={"_locks": good, "_f_off": f_off},
                           evidence=(f"{self.what} {rate:g} bit/s: the sync word opens {frames} frames of {self.frame.length} bits one after the other ({wrong} of {meas['sync_bits']} bits wrong, "
                                     f"{new} frames differ), log10 Pfa {pfa:.1f}"))


def stretch(width_hz: float, why: str) -> Extent:
    return Extent(STANDARD, width_hz, why, STRETCH, "a control channel is keyed without a pause")
