"""Waveforms the live loop looks for beside its boxes (docs/dev/reports/2026-12-26_wave3h_ism2g4.md, "Live loop: what the new ids cost and the repair").

The rule: until a waveform outside `WAITED` is verified on one of the channels a box can mean, the loop treats that box as if no record named the waveform.

What the loop does with a box hangs on the list of waveforms the box admits: whether an entry explains it, how long it waits, whether it is measured and when, which box an entry counts
next, and through that count which channels are asked for again. One id more on that list changes all of it, on the air or not: on a recording that holds none of wave 3H's three ids, three
confirmed Bluetooth channels were lost because the search that had found them was never asked for. So an id is on the list only by name:

  * `WAITED`: the waveforms boxes wait for, with the reason each is on it (`WAITS`). Being common is not enough to be put on it: Enhanced ShockBurst, waited for, is found no sooner than beside
    the boxes and costs the others a tenth of their entries at real time. A waveform the band's own search looks for (live_emitters.EMIT) is not a box's business either way.
  * Any other id a record lists under `waveforms:` is looked for beside the boxes. `split` takes it out of the records the loop works with; every box of a recording asks for the channels it could
    mean of it (`_aside`: the look-up on the box alone, over those records only); the searches are those of pipeline.intake (`_sweep`), in a queue of their own, with `LiveConfig.beside_share`
    of the budget and what is left when nothing else is due. Nothing waits for them and they answer for nothing.
  * Once one of them is verified on a channel, it is there like any other: the boxes that hold its packets are its boxes, and a box that could mean that channel admits it (`_with_found`).
  * A snippet holds its own packet only: nothing can be searched beside it, and its ladder tries every waveform of its records (`_library_of`).

A record's `coexist:` waveforms are not concerned: they are probed on entries that settled, each into an entry of its own (scheduler._sibling). Those marked `coexist_rare:` are looked for here
as well, as file mode does (emitters._pulsed): Bluetooth's extended advertising is mostly on channels where nothing else of its record settles."""
from __future__ import annotations

import math
from collections import deque

from ..core import registry
from ..core.types import Emission, Level
from .ledger import waveform_ceiling
from .live_emitters import EMIT

# Who waits, and why: what a receiver in a city, a laboratory, on a campus or a test range is likely to have on the air now, for what one search of a channel costs. The one place where this is said.
WAITS = {
    "an indoor receiver has it at all times; 1 to 5 ms a channel": "bluetooth_classic bluetooth_le bluetooth_le_data ieee802154_oqpsk wifi_80211b_dsss wifi_ofdm_80211ag",
    "carried by nearly every access point of the last ten years; tried on the box only": "wifi_he_80211ax wifi_vht_80211ac wifi_eht_80211be",
    "a cell is on the air wherever people are; its band is licensed to it": "lte_downlink lte_ul lte_m nbiot nr_fr1_dl nr_ul",
    "on the air all day over every city, on channels of its own": "fm_broadcast hd_radio_fm atsc_tv atsc3_tv noaa_weather_radio eas_same_afsk",
    "police, fire, works and business radio of every county; a narrow channel is cheap (1 to 3 ms)": "p25_phase1 p25_phase1_lsm p25_phase2_tdma_outbound dmr nxdn ysf_c4fm dstar lmr_analog_nbfm mdc1200",
    "paging and packet radio on fixed channels, minutes apart at most; cheap": "flex pocsag aprs_ax25_1200",
    "aircraft are in sight of every city; pulses and short messages on fixed channels": "mode_s_adsb_1090 ssr_mode_ac_reply_1090 ssr_interrogation_1030 uat_978 uat_978_ground_uplink dme acars_vhf vdl2_136975 air_band_voice",
    "ships, where there is a coast or a river; two channels": "ais",
    "the meters, readers, alarms and sensors of the 902-928 MHz band; every street and store has some": "itron_ert landis_gyr_gridstream_900 wisun_sun_fsk_900 zwave_908 lora_us915 uhf_rfid_gen2_reader_900 ism900_fhss_beacon_a",
    "cordless telephones in offices; ten channels": "dect",
}
WAITED = frozenset(w for ws in WAITS.values() for w in ws.split())
# The chance that a channel some box could mean holds it, before any was searched: what is looked for first among the ids no box waits for. An id not named here: UNLIKELY.
UNLIKELY = 0.02
LIKELY = {"nordic_esb_2g4_gfsk": 0.2,                      # wireless mice, keyboards and presenters: every office and laboratory
          "bluetooth_le_ext_adv": 0.1,                     # telephones and beacons since Bluetooth 5
          "itron_idm": 0.1, "neptune_r900": 0.1,           # electricity and water meters: many US cities
          "sensor_telemetry_433": 0.1,                     # weather stations, tyre pressure sensors
          "sirius_xm": 0.2, "sirius_xm_terrestrial": 0.2,  # satellites over all of the country, repeaters in cities
          "wireless_mic_uhf": 0.05, "lte_laa_b46": 0.05, "microwave_oven": 0.05,        # halls, city centres, kitchens
          "dji_droneid_ocusync": 0.05, "dji_ocusync_link": 0.05, "dji_ocusync_uplink": 0.05}      # drones: test ranges
MIN_CONF = 0.2                     # the look-up's least score for a record to be tried (scheduler.ladder_waveforms)


def is_beside(w: str, waited=()) -> bool:
    return w not in WAITED and w not in waited and w not in EMIT and registry.verifier(w) is not None


def split(library: dict, waited=()) -> tuple[dict, dict]:
    """`waited`: waveforms boxes wait for besides `WAITED` (a configuration's own `sweep_waveforms`). Returns (the library without the waveforms looked for beside the boxes, {such a waveform: its records as they are})."""
    beside: dict = {}
    entries = []
    for e in library.get("entries", []):
        ws = [w for w in e.get("waveforms") or [] if is_beside(w, waited)]
        cross = e.get("kind") == "cross_track"
        for w in dict.fromkeys(ws + [w for w in e.get("coexist_rare") or [] if is_beside(w, waited)]) if not cross else ():
            if waveform_ceiling(w) >= Level.VERIFIED:      # (one that never verifies by design: a search would find nothing to say)
                beside.setdefault(w, []).append(e)
        if ws and not cross:
            e = {k: v for k, v in e.items() if k != "waveforms"} | ({"waveforms": left} if (left := [w for w in e["waveforms"] if w not in ws]) else {})
        entries.append(e)
    return (dict(library, entries=entries), beside) if any(a is not b for a, b in zip(entries, library.get("entries", []))) or beside else (library, {})


class LiveBeside:
    """The part of LiveClassifier that looks for these waveforms (mixed into it; see the module docstring)."""

    def _init_beside(self) -> None:
        self._asides: dict[tuple, object] = {}             # box geometry -> its sighting over the beside records
        self._aside_libs: dict[tuple, dict | None] = {}    # tuned band -> those of them whose bands it touches
        self._beside_due: deque | None = None              # the channels due, best first; None: to be listed
        self._no_aside = None

    def _library_of(self, d) -> dict:
        """The records a measurement of this detection is matched with."""
        return self.library if not self._beside or self._sweepable(d) else self._whole

    def _swept(self, w: str) -> bool:
        """Is this waveform searched for by channel?"""
        return w in self.cfg.sweep_waveforms or w in self._beside

    # ------------------------------------------------------------------ what a box asks for
    def _aside(self, d):
        """The sighting (Intake.sight) of a box over the beside records alone: which of their waveforms it could be, on which channels."""
        from . import scheduler as S
        from .intake import Sighting, _Rate
        if self._no_aside is None:
            self._no_aside = Sighting()
        rate, fcc = d.rate or getattr(d.source, "rate", 0.0), d.fc_cap or getattr(d.source, "fc", 0.0)
        band = (rate, fcc)
        if band not in self._aside_libs:
            lo, hi = fcc - 0.5 * rate, fcc + 0.5 * rate
            recs = list({id(e): e for es in self._beside.values() for e in es if any(a <= hi and b >= lo for a, b in e.get("freq_ranges_hz", [(-math.inf, math.inf)]))}.values())
            self._aside_libs[band] = dict(self._whole, entries=recs) if recs else None
        lib = self._aside_libs[band]
        if lib is None:
            return self._no_aside
        q, key = self._box_key(d)
        s = self._asides.get(key)
        if s is None:
            if len(self._asides) > 20000:
                self._asides.clear()
            s = self._asides[key] = Sighting()
            em = Emission(source=_Rate(rate, fcc), f_lo=d.f_lo, f_hi=d.f_hi)
            for m in S.decide_v2(self._box_track(d, 2.0 ** (0.5 * q)), {}, {}, lib, self.cfg.margin)[1]:
                for w in [*(m.entry.get("waveforms") or []), *(m.entry.get("coexist_rare") or [])] if m.conf >= MIN_CONF else ():
                    if w not in self._beside or w in s.records:      # (the best record first)
                        continue
                    ver = registry.verifier(w)
                    room = 0.49 * rate - 0.5 * ver.bandwidth_hz      # how far from the look's centre its cut may lie
                    fs = [float(f) for f in ver.centres(em)] if room >= 0 else []
                    if not S._channelized(ver):            # no channel of its own: the cut is moved into the look
                        fs = [min(max(f, fcc - room), fcc + room) for f in fs]
                    keys = [(w, f) for f in fs if abs(f - fcc) <= room]
                    if keys:
                        s.waveforms.append(w)
                        s.keys += keys
                        s.score[w], s.records[w] = float(m.conf), m.entry
                        s.burst_max[w] = (m.entry.get("burst_s") or {}).get("max")
        return s

    def _beside_ask(self, d) -> None:
        """Every box asks: which boxes were counted, and to what entry, plays no part."""
        from .intake import _note
        for w, f in self._aside(d).keys:
            _note(self._channel(w, f), d, self.now, self.cfg.iq_horizon_s)
            self._beside_due = None

    def _with_found(self, d, s):
        """The sighting of a box with the beside waveforms that are held on a channel it could mean; `s` itself when there is none."""
        if not self._beside:
            return s
        a = self._aside(d)                                 # (a remembered box has no samples any more: live_names)
        keys = [(w, f) for w, f in a.keys if (c := self._channel(w, f)).level >= Level.VERIFIED or c.last is None and self._holder(w, f) is not None]      # (snippets ask for no search)
        if not keys:
            return s
        from .intake import Sighting
        ws = list(dict.fromkeys(w for w, _ in keys))
        pick = lambda x: {w: x[w] for w in ws if w in x}                                                                                # noqa: E731
        return Sighting([*s.waveforms, *ws], [*s.keys, *keys], {**s.score, **pick(a.score)}, {**s.records, **pick(a.records)}, s.named, {**s.burst_max, **pick(a.burst_max)})

    def _beside_windows(self, w: str, ws: tuple) -> tuple:
        """The windows of its searches: none shorter than its verifier needs, and none twice."""
        least = 1.5 * float(getattr(registry.verifier(w), "min_duration_s", 0.0) or 0.0)
        return ws if ws[0] >= least else (least, *(x for x in ws if x >= 1.5 * least))

    def _beside_half(self, w: str, fc: float, half: float, src) -> float:
        """Half the width of the box a search hands to the stages: `half`, or as much as makes the verifier name the channel it is about (some ask that a box cover their channel)."""
        from .intake import _Rate
        ver = registry.verifier(w)
        for h in (half, 0.25 * ver.bandwidth_hz, 0.45 * ver.bandwidth_hz, 0.6 * ver.bandwidth_hz):
            fs = ver.centres(Emission(source=_Rate(src.rate, src.fc), f_lo=fc - h, f_hi=fc + h)) if h >= half else []
            if len(fs) and abs(float(fs[0]) - fc) < 1.0:
                return h
        return half

    # ------------------------------------------------------------------ the queue
    def _beside_next(self) -> list[tuple]:
        """The channels of one waveform that are due, the most promising waveform first ([]: nothing is)."""
        if not self._beside:
            return []
        if self._beside_due is None:
            self._beside_due = deque(x[-1] for x in sorted(self._sweep_items(beside=True), key=lambda x: (x[0], x[1])))
        due = self._beside_due
        return [k for k in due if k[0] == due[0][0]][: self.cfg.sweep_group_max] if due else []

    def _beside_work(self, keys: list[tuple], credit: float) -> tuple[str, int]:
        """Search as many of these channels as the credit and a bounded debt pay for (as every channel search: a batch costs a third per channel of single ones; `beside_share` holds over the whole
        run, so a large batch is followed by a longer pause), and at least one. Returns (waveform, channels searched)."""
        group, tot = [], 0.0
        for k in keys:
            tot += self._estimate(("sweep", k))
            if group and tot > credit + self.cfg.sweep_max_debt_s:
                break
            group.append(k)
        self._beside_due = None
        return keys[0][0], self._sweep(group)


__all__ = ["LiveBeside", "WAITED", "is_beside", "split"]
