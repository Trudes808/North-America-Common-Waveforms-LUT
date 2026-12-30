"""ExpressLRS radio control at 900 MHz, signature: three or more LoRa packets of one spreading factor on a channel at the interval of one of its air rates.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). The packets are found by the LoRa search shared with lora_us915 (nacw/core/dsp/lora_search.py) at 500 kHz, in both chirp directions; the interval
and the spreading factor name the rate (nacw/core/uas/elrs.py, from the open firmware). Such packets are LoRa of 500 kHz and verify as lora_us915; this says whose they may be.

**Stops at candidate** (2026-12-28). The LoRa search's bound says that LoRa packets are there, not whose they are: only their interval says ExpressLRS, and that it is this one of a few round numbers of milliseconds has no bound here. Of
300 recordings of a private LoRa link with random pauses three had three packets at such an interval; a link that sends every 10 or 20 ms by its own design has them always. So the interval is reported (measurements, evidence, and as a
field that supports the best guess ~ExpressLRS) and nothing is verified by it; the packets verify as what they are, lora_us915. No check is readable without the bind phrase.
"""
from __future__ import annotations

from ...core.dsp import lora_search as ls
from ...core.extent import BURST, Extent, STANDARD
from ...core.types import Level
from ...core.uas import elrs
from ..base import Verifier

WAVEFORM_ID = "expresslrs_900"
BAND = "900"


def search(iq, fs: float):
    """(trains, search size)."""
    packets, size = elrs.search(iq, fs, BAND)
    return elrs.trains(packets, BAND), size


class ExpressLrs900(Verifier):
    """ExpressLRS at 900 MHz: LoRa packets at an air rate's interval."""

    waveform_id = WAVEFORM_ID
    name = "ExpressLRS radio control, 900 MHz LoRa"
    bandwidth_hz = 500e3
    oversample = 2.2
    centre_rule = "raster:0.6e6:903.5e6"
    min_snr_db = -10.0
    min_duration_s = 0.006
    cost = 6.0
    signature = "LoRa packets of 500 kHz, SF 6 to 9, at least three at the exact interval of one air rate (200, 100, 50, 25 Hz)"
    false_alarm = "none stated: the LoRa search's bound is for LoRa packets, not for ExpressLRS; another link's packets meet an air rate's interval by chance or by design"
    sources = ("ExpressLRS firmware src/src/common.cpp, src/lib/FHSS/FHSS.cpp (GPL-3.0; read, not copied)", "Semtech AN1200.22")
    ceiling = Level.CANDIDATE
    extra_try = True
    evidence_form = "events"
    extent = Extent(STANDARD, 500e3, "the spreading bandwidth of every LoRa rate", BURST, "the run of symbols, to about one symbol; a train is several bursts")
    occupied_hz = 500e3

    def bound_events(self, events, search):
        return None

    def verify_iq(self, iq, fs, fc):
        found, size = search(iq, fs)
        events = [e for t in found for e in self._events(t, fc, size["f_off"])]
        n = {"n": size["n"]}
        lora = super().bound_events(events, n)
        meas = {"trains": len(found), "packets": len(events)}
        if found:
            t = found[0]
            meas.update(air_rate_hz=t["rate"], sf=t["sf"], carrier_offset_hz=round(size["f_off"]))
            ev = f"{len(events)} LoRa packets of SF{t['sf']} at the interval of ExpressLRS's {t['rate']} Hz rate (as LoRa packets log10 Pfa {lora:.1f}); the interval is no proof of whose they are"
            meas["supports"] = {"name": "packet interval", "weight": 1.0, "evidence": f"{len(t['packets'])} LoRa packets at the interval of {t['rate']} Hz"}
        else:
            ev = "no train of LoRa packets at an ExpressLRS rate"
        return self.result(None, score=float(len(events)), evidence=ev, measurements=meas, handoff={"rate": meas.get("air_rate_hz", 0)}, events=events, search=n)

    @staticmethod
    def _events(t: dict, fc: float, f_off: float) -> list:
        out = ls.packet_events(t["packets"], fc, f_off)
        w = 0.5 * elrs.BANDS[BAND]["bw"]
        for e in out:
            e.f_lo, e.f_hi = fc + f_off - w, fc + f_off + w
            e.stats["rate"] = t["rate"]
        return out


VERIFIER = ExpressLrs900()
