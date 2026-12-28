"""ExpressLRS radio control at 900 MHz, signature: three or more LoRa packets of one spreading factor on a channel at the interval of one of its air rates.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). The packets are found by the LoRa search shared with lora_us915 (nacw/core/dsp/lora_search.py) at 500 kHz, in both chirp directions; the interval
and the spreading factor name the rate (nacw/core/uas/elrs.py, from the open firmware). Such packets are LoRa of 500 kHz and verify as lora_us915 too; this names whose.

False alarm: the LoRa search's, a Poisson bound over the packets of the train (each the product of its dechirped windows' chances) net of every grid, spreading factor and direction searched. The interval is a
condition and is not counted. What it cannot tell: another LoRa link that copies the rates. No check is readable without the bind phrase: verified is the ceiling.
"""
from __future__ import annotations

from ...core.dsp import lora_search as ls
from ...core.extent import BURST, Extent, STANDARD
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
    false_alarm = "the LoRa search's: poisson_bound over the packets of the train, every grid offset, spreading factor and chirp direction paid for; the interval is a condition"
    sources = ("ExpressLRS firmware src/src/common.cpp, src/lib/FHSS/FHSS.cpp (GPL-3.0; read, not copied)", "Semtech AN1200.22")
    extra_try = True
    evidence_form = "events"
    extent = Extent(STANDARD, 500e3, "the spreading bandwidth of every LoRa rate", BURST, "the run of symbols, to about one symbol; a train is several bursts")
    occupied_hz = 500e3

    def verify_iq(self, iq, fs, fc):
        found, size = search(iq, fs)
        events = [e for t in found for e in self._events(t, fc, size["f_off"])]
        n = {"n": size["n"]}
        pfa = self.bound_events(events, n)
        meas = {"trains": len(found), "packets": len(events)}
        if found:
            t = found[0]
            meas.update(air_rate_hz=t["rate"], sf=t["sf"], carrier_offset_hz=round(size["f_off"]))
            ev = f"{len(events)} LoRa packets of SF{t['sf']} at the interval of ExpressLRS's {t['rate']} Hz rate, log10 Pfa {pfa:.1f}"
        else:
            ev = "no train of LoRa packets at an ExpressLRS rate"
        return self.result(pfa, score=float(len(events)), evidence=ev, measurements=meas, handoff={"rate": meas.get("air_rate_hz", 0)}, events=events, search=n)

    @staticmethod
    def _events(t: dict, fc: float, f_off: float) -> list:
        out = ls.packet_events(t["packets"], fc, f_off)
        w = 0.5 * elrs.BANDS[BAND]["bw"]
        for e in out:
            e.f_lo, e.f_hi = fc + f_off - w, fc + f_off + w
            e.stats["rate"] = t["rate"]
        return out


VERIFIER = ExpressLrs900()
