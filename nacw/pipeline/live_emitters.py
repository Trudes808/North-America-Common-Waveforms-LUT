"""The channels inside the detector's boxes, for the live loop (PLAN 3.6, phase 11L).

At 50 MSps and above the detector merges neighbours: two FM stations, a dozen P25 channels or a whole cellular band are one
box, and no record fits it. File mode answers "which channels does this box hold" after its ladder (pipeline.emitters). Here
the same question is live work: ordered by what it is expected to label per second, charged to the budget, each channel
searched once and then only re-sighted.

  * `Band`: one per tuned band whose records hold an always-on or narrow-peak waveform (`emitters.RASTER`, `PEAKS`, LTE, NR).
    `LiveCover` counts which detector columns boxes cover (a fifth of the recent time, as in file mode).
  * A *scan* averages the power spectrum from the channelizer's chunk spectra (which the searches read anyway: a few ms) and
    lists the channels the covered columns hold: FM / TV / weather raster, narrow peaks, the LTE raster, NR windows. The LTE raster
    is ordered by the carrier's empty DC sub-carrier (or a leaking oscillator there): on the recorded wide looks nearly every
    LTE carrier is among the first dozen of several hundred raster points.
  * A *search* runs one waveform's two stages on the channels due, batched, on windows that grow until the channel confirms.
    The search over channels is paid for as emitters._judge pays for it, over every channel LISTED for the waveform in this
    band so far, times the looks taken: at least what file mode pays. Not paid for: a channel a detector box named by itself
    (`_emit_name`). There the detector chose where to look, and the find is judged alone, as the ladder judges a box.
  * What is found is a ledger entry on its own channel (its co-resident waveforms are probed as for any entry). The boxes over it are explained at the gate:
    a piece of an always-on emitter's band, or a merged box of whose power the emitters of one record hold at least half
    (emitters.explain). Both are estimates that name their entries.
  * A new box in covered columns waits for this search (`sighted`), not for a measurement. When every channel under it was
    looked at and nothing explains it, it goes the way of any other box, without repeating what was searched.

A box that is on for less than a fifth of the time, a snippet, and a band without such records never come here."""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from ..core import registry, stage_engine
from ..core.backend import to_host, xp_of
from ..core.blas import blas_threads
from ..core.capture import CaptureIQ
from ..core.channelizer import CHUNK, HOP, Channelizer
from ..core.types import Classification, Emission, Level, StageRow
from .emitters import (ALWAYS, BAND, CUT, FM_SKIRT_DB, FM_SKIRT_HZ, HOW_AVERAGED, LTE_CARRIERS_IN_BOUND, LTE_EDGE, LTE_RASTER, LTE_WIDTHS, MIN_COVER,
                       MIN_ON, NR_STEP, NR_WINDOW, PEAKS, PIECE_COVER, PULSED, RASTER, SWING_HZ, Cover, Emitter, Spectrum, _clip_to_band, _judge, _nr_apart, explain,
                       fm_peak, narrow_peaks)
from .due import REMEMBER
from .fm_programme import programme_correlation, verdict
from .ledger import Entry, Footprint, Params, waveform_ceiling

CELLS = ("lte_downlink", "nr_fr1_dl")
FIXED = {w: PULSED[w] for w in ('vhf_dsc_ch70',)}          # seldom bursts on channels of their own: a box over one asks for it (_emit_fixed), however short it is
FIXED_COVERED = ("cv2x_pc5",)                             # fixed channels wide enough for boxes to cover: asked for from the covered columns (_emit_list), by any part of the channel; a box in columns not covered still asks for its own
EMIT = tuple(RASTER) + PEAKS + CELLS + tuple(FIXED) + FIXED_COVERED     # what is searched for by channel here (HD Radio, NB-IoT, LTE-M: coexist)
BY_BAND = set(RASTER) | set(CELLS) | set(FIXED)                       # their channels are the band's: a box never asks for one of its own
WINDOWS = {"iridium": (0.25, 1.0), "fm_broadcast": (0.25, 0.5, 1.0), "atsc_tv": (0.05, 0.2), "atsc3_tv": (0.1, 0.5), "noaa_weather_radio": (0.4, 1.0), "p25_phase1": (0.25, 0.5, 1.0),
           "dmr": (0.25, 0.5, 1.0), "nxdn": (0.25, 0.5, 1.0), "p25_phase1_lsm": (0.25, 0.5, 1.0), "ysf_c4fm": (0.25, 0.5, 1.0),
           "dstar": (0.5, 1.0), "aprs_ax25_1200": (0.5, 1.0), "packet_9600_g3ruh": (0.25, 1.0), "ais": (0.25, 1.0), "lmr_analog_nbfm": (0.75, 1.0), "p25_phase2_tdma_outbound": (0.25, 0.5, 1.0),
           "acars_vhf": (0.5, 1.0), "vdl2_136975": (0.5, 1.0), "air_band_voice": (0.5, 1.0), "vor": (0.1, 0.5), "ils_localizer": (0.25, 1.0), "flex": (0.25, 1.0), "pocsag": (0.25, 1.0), "vhf_dsc_ch70": (1.0,), "lte_downlink": (0.06, 0.15, 0.5, 1.0), "nr_fr1_dl": (0.105, 0.105), "cv2x_pc5": (0.12, 0.45)}
WINDOWS.update(radiosonde_rs41=(0.5, 1.6), radiosonde_dfm=(0.5, 1.6), radiosonde_imet4=(0.5, 1.6), radiosonde_lms6=(0.5, 1.6))      # one frame or pair of packets a second, 0.53 s long: 1.6 s hold a whole one from any instant
WINDOWS["meteor_m_lrpt"] = (0.25, 1.0)                     # 228 ms hold a whole frame from any instant; frames of zeros confirm nothing
UNFOUND_LOOKS = {"lte_downlink": 2}                       # its search reads 0.1 s whatever the window (the MIB of a held carrier reads all of it)
ONE_BY_ONE = ("nr_fr1_dl",)                               # a batch saves nothing per window, and a cell found makes its neighbours pointless
COST_S = {"iridium": 4e-3, "fm_broadcast": 1e-3, "atsc_tv": 0.05, "atsc3_tv": 0.02, "noaa_weather_radio": 2e-3, "p25_phase1": 1e-3, "dmr": 1e-3, "nxdn": 2e-3, "p25_phase2_tdma_outbound": 2e-3, "p25_phase1_lsm": 2e-3, "ysf_c4fm": 2e-3, "dstar": 2e-3, "aprs_ax25_1200": 3e-3, "packet_9600_g3ruh": 4e-3, "ais": 2e-3, "lmr_analog_nbfm": 2e-3, "flex": 2e-3, "pocsag": 2e-3,
          "acars_vhf": 2e-3, "vdl2_136975": 2e-3, "air_band_voice": 2e-3, "vor": 5e-3, "ils_localizer": 2e-3,
          "radiosonde_rs41": 2e-3, "radiosonde_dfm": 2e-3, "radiosonde_imet4": 3e-3, "radiosonde_lms6": 5e-3, "vhf_dsc_ch70": 2e-3,
          "lte_downlink": 2e-3, "nr_fr1_dl": 0.055, "cv2x_pc5": 0.1}       # seconds per channel before any was timed
P_FIRST = {"iridium": 0.2, "fm_broadcast": 0.8, "atsc_tv": 0.6, "atsc3_tv": 0.2, "noaa_weather_radio": 0.3, "p25_phase1": 0.4, "dmr": 0.1, "nxdn": 0.05, "p25_phase2_tdma_outbound": 0.1, "p25_phase1_lsm": 0.4, "ysf_c4fm": 0.05, "dstar": 0.05, "aprs_ax25_1200": 0.2, "packet_9600_g3ruh": 0.05, "ais": 0.1, "lmr_analog_nbfm": 0.2, "flex": 0.1, "pocsag": 0.05,
           "acars_vhf": 0.05, "vdl2_136975": 0.05, "air_band_voice": 0.1, "vor": 0.3, "ils_localizer": 0.3,
           "radiosonde_rs41": 0.1, "radiosonde_dfm": 0.05, "radiosonde_imet4": 0.05, "radiosonde_lms6": 0.02, "vhf_dsc_ch70": 0.2,
           "lte_downlink": 0.2, "nr_fr1_dl": 0.3, "cv2x_pc5": 0.3}         # chance that a listed channel holds it, before any was tried
COST_S["meteor_m_lrpt"], P_FIRST["meteor_m_lrpt"] = 0.02, 0.2
for _w in ("motorola_type2_control", "edacs_control"):      # on all the time: a quarter of a second holds eight frames or more
    WINDOWS[_w], COST_S[_w], P_FIRST[_w] = (0.25, 0.5, 1.0), 2e-3, 0.05
WINDOWS["iem_ifb_fm_stereo"], COST_S["iem_ifb_fm_stereo"], P_FIRST["iem_ifb_fm_stereo"] = (0.05, 0.25), 3e-3, 0.1
WIDTH = {"lte_downlink": 9e6, "nr_fr1_dl": 12e6, "atsc_tv": 6e6, "atsc3_tv": 6e6}       # what a find is expected to label (else BAND)
LTE_FIRST, LTE_DIP_DB = 32, 3.0                           # raster points searched first: the best of the DC test, and every one this clear
P_LTE_REST = 0.004                                        # chance per raster point after those
REST_BATCH = 32
PSD_CHUNKS = 8
STEP_HZ = {"iridium": RASTER["iridium"][0], "fm_broadcast": 200e3, "atsc_tv": 6e6, "atsc3_tv": 6e6, "noaa_weather_radio": 25e3}      # channel spacing (a narrow peak: its record's raster, else BAND)
NAMED_SLACK_DB = 3.0                                      # a named FM channel is searched unless a neighbour is this much stronger (which of two level
                                                          # neighbours is the peak changes from scan to scan)
NAMED_STEPS = 1.5                                         # a box narrower than this many channel steps holds one channel only
FORGET_S = 2.0                                            # the cover's memory
FIXED_AFTER_S = 0.55                                       # the longest usual call of channel 70, 0.533 s
RESCAN_S = (0.25, 5.0)                                    # a scan again at the earliest, doubling to the latest


class LiveSpectrum(Spectrum):
    """emitters.Spectrum over the recent signal, from the channelizer's chunk spectra (the searches read the same ones)."""

    def __init__(self, ch: Channelizer, t0: float, t1: float, res: float = 1500.0):
        ks = np.unique(np.linspace(int(t0 * ch.rate) // HOP, max(int(t1 * ch.rate) // HOP - 1, int(t0 * ch.rate) // HOP), PSD_CHUNKS).astype(int))
        m = max(1, int(round(res / (ch.rate / CHUNK))))
        n = CHUNK // m * m
        xp = ch.xp
        c = 1 << max(0, int(round(math.log2(SWING_HZ / (ch.rate / CHUNK)))))
        acc, steps = 0.0, []
        for k in ks:
            X = ch.chunk_fft(int(k))
            p = X.real ** 2 + X.imag ** 2
            acc = acc + p
            steps.append(p.reshape(-1, c).mean(axis=1))
        steps = xp.maximum(xp.stack(steps), 1e-30)
        self.swing = 10 * np.log10(np.fft.fftshift(to_host(steps.max(axis=0) / steps.min(axis=0))).astype(np.float64))
        self.frames, self.swing_hz, self.lo = len(ks), c * ch.rate / CHUNK, ch.fc - 0.5 * ch.rate
        self.P = to_host(xp.concatenate([acc[CHUNK // 2:], acc[: CHUNK // 2]])[:n].reshape(-1, m).mean(axis=1)).astype(np.float64)
        self.df = ch.rate / CHUNK * m
        self.f0 = ch.fc - 0.5 * ch.rate + 0.5 * (self.df - ch.rate / CHUNK)
        self._cum = np.concatenate([[0.0], np.cumsum(self.P)])

    def dc_test(self, fcs: np.ndarray) -> np.ndarray:
        """|dB| by which the 9 kHz at each centre differ from the 100 kHz on both sides (the empty or leaking DC sub-carrier)."""
        i = np.round((np.asarray(fcs) - self.f0) / self.df).astype(int)
        h, a, b = max(1, int(round(4e3 / self.df))), int(round(15e3 / self.df)), int(round(110e3 / self.df))
        at = lambda k: self.P[np.clip(i[:, None] + k[None, :], 0, len(self.P) - 1)]                      # noqa: E731
        side = np.median(at(np.concatenate([np.arange(-b, -a), np.arange(a, b)])), axis=1)
        mid = at(np.arange(-h, h + 1)).mean(axis=1)
        return np.abs(10 * np.log10(np.maximum(side, 1e-30) / np.maximum(mid, 1e-30)))


class BoxGuard:
    """A spectrum whose `quietest` piece between two carriers is where the detector's boxes stop: the place that boxes cross for the least time (phase 19N). A burst fills its own
    carrier's resource blocks and never reaches over the guard band. Where no place stands out (GUARD_SHARE of what crosses the stretch as a rule) the spectrum is asked after all."""

    GUARD_SHARE = 0.9

    def __init__(self, sp, boxes: np.ndarray, col_hz: float):
        self.sp, self.boxes, self.df, self.col = sp, boxes, sp.df, float(col_hz)

    def quietest(self, lo: float, hi: float) -> float:
        f = np.arange(lo + self.col, hi - self.col, self.col)
        if not len(f) or not len(self.boxes):
            return self.sp.quietest(lo, hi)
        a, b, t = self.boxes.T
        over = ((a[None, :] < f[:, None] - 1.5 * self.col) & (b[None, :] > f[:, None] + 1.5 * self.col)) @ t      # (a box drawn a column too wide does not cross)
        k = int(over.argmin())
        if over[k] > self.GUARD_SHARE * float(np.median(over)):
            return self.sp.quietest(lo, hi)
        z = k
        while z + 1 < len(f) and over[z + 1] <= over[k] + 1e-9:
            z += 1
        return 0.5 * float(f[k] + f[z])


class LiveCover(Cover):
    """emitters.Cover of a stream: the share of the last FORGET_S seconds that boxes cover each detector column."""

    def __init__(self, fc: float, rate: float, bin_hz: float):
        self.df, self.lo = float(bin_hz) or rate / 1024, fc - 0.5 * rate
        self.n = int(math.ceil(rate / self.df)) + 1
        self.acc, self.seen = np.zeros(self.n), 0.0
        self.on = np.zeros(self.n, dtype=bool)

    def add(self, dets: list, frame_s: float) -> None:
        k = math.exp(-frame_s / FORGET_S)
        d = np.zeros(self.n + 1)
        if dets:
            a = np.clip(np.round((np.array([x.f_lo for x in dets]) - self.lo) / self.df), 0, self.n - 1).astype(int)
            b = np.clip(np.round((np.array([x.f_hi for x in dets]) - self.lo) / self.df), a + 1, self.n).astype(int)
            w = np.array([x.dur for x in dets])
            np.add.at(d, a, w)
            np.add.at(d, b, -w)
        self.acc = k * self.acc + np.cumsum(d)[:-1]
        self.seen = k * self.seen + frame_s
        self.on = self.acc >= MIN_ON * max(self.seen, 1e-9)

    def weight(self, lo: float, hi: float) -> float:
        """The share of the recent time boxes cover [lo, hi], averaged over its columns."""
        a, b = (int(round((f - self.lo) / self.df)) for f in (lo, hi))
        return float(self.acc[max(a, 0): max(b, a + 1, 1)].mean()) / max(self.seen, 1e-9)


@dataclass
class Spot:
    """One channel of the search (an LTE raster point, an NR window, a station, a narrow peak)."""

    waveform: str
    fc: float
    entry: dict                                            # its record
    f_lo: float
    f_hi: float
    p: float                                               # chance that it holds the waveform
    first: bool = True                                     # the boxes over it wait for its first look
    n: int = 0
    window_s: float = 0.0
    t1: float = -math.inf
    next_ok: float = -math.inf
    level: Level = Level.DETECTED
    eid: str = ""
    done: bool = False
    recheck: bool = False                                  # listed because the emitter held there was missed: not retired for its sake


@dataclass
class Band:
    """The emitter search of one tuned band."""

    look: str
    records: dict                                          # waveform -> its records in this band
    cover: LiveCover
    last: object = None                                    # newest detection (its source is the recording searched)
    before: object = None                                  # the newest one of the source played before (its IQ may still be held)
    frame_s: float = 0.0
    spots: dict = field(default_factory=dict)              # waveform -> [Spot]
    listed: Counter = field(default_factory=Counter)       # waveform -> channels listed so far (paid for)
    sp: LiveSpectrum | None = None
    guard_sp: LiveSpectrum | None = None                   # the same with file mode's frames over a second, to place the guard between two NR carriers (pipeline.live_average)
    emitters: list = field(default_factory=list)           # [(Emitter, entry id)] held in this band
    version: int = 0
    known: dict = field(default_factory=dict)              # box edges -> (version, entry ids, how, label, level) or (version, None)
    scans: int = 0
    next_scan: float = -math.inf
    scanned_t: float = -math.inf
    on_at_scan: object = None
    first_t: float = -math.inf                             # stream time of its first frame
    fresh_at: deque = field(default_factory=lambda: deque(maxlen=REMEMBER))      # when boxes came that wait and came after the last scan
    past: deque = field(default_factory=lambda: deque(maxlen=REMEMBER))      # (stream time, cover, newest detections, named and asked channels) of the frames within the IQ horizon (pipeline.due)
    waiting: set = field(default_factory=set)
    relisted: dict = field(default_factory=dict)           # entry -> when its channel was searched for a newcomer
    named: dict = field(default_factory=dict)              # waveform -> centres of the channels a box of their own named
    boxes: set = field(default_factory=set)                # box shapes asked for that already
    averaged: dict = field(default_factory=dict)           # NR raster position -> (looks, stream time) of its averaged block (pipeline.live_average)
    avg_centres: tuple = (None, ())                        # ... those due: (when that was asked, the list)
    avg_job: object = None                                 # ... the stretch in work
    pieces: deque = field(default_factory=lambda: deque(maxlen=20000))      # (detection, edges, bin) of the newest boxes where a carrier may be found that way
    asked: set = field(default_factory=set)                # FM channels a box outside the covered columns named (looked at again by each scan)

    @property
    def fresh(self) -> bool:
        return bool(self.fresh_at)

    def ranges(self, w: str) -> list[tuple]:
        return [b for e in self.records.get(w, []) for b in e["freq_ranges_hz"]]

    def record_at(self, w: str, f: float) -> dict:
        es = self.records[w]
        return next((e for e in es if any(lo - 1e6 <= f <= hi + 1e6 for lo, hi in e["freq_ranges_hz"])), es[0])


def _channel_width(w: str) -> float:
    """The width of an entry's channel: the verifier's band where the waveform has channels of its own (as every other entry), the
    emission's own width for a narrow peak or an NR synchronisation block."""
    from .scheduler import _channelized
    ver = registry.verifier(w)
    return float(ver.bandwidth_hz) if _channelized(ver) else BAND[w]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


class LiveEmitters:
    """The part of LiveClassifier that searches the channels inside boxes (mixed into it; module docstring)."""

    def _init_emitters(self) -> None:
        self._ebands: dict[str, Band | None] = {}
        self._emit_cost: dict[str, float] = {}
        self._emit_wins: dict[str, list] = {}             # waveform -> [channels that held it, channels tried]
        self._scan_s = 0.01
        self.skirt_s = 0.0                                 # of stage23: comparing weak stations with strong neighbours (_fm_distinct)
        self._emit_merged = 0                              # merged boxes explained since the last check of one

    # ------------------------------------------------------------------ the tuned band
    def _eband(self, d) -> Band | None:
        """The emitter search of the detection's tuned band, or None (no such record there, a snippet, switched off)."""
        if d.look in self._ebands:
            return self._ebands[d.look]
        b = None
        if self.cfg.emitters and d.kind == "recording" and isinstance(d.source, (CaptureIQ, Channelizer)) and d.rate > 0:
            lo, hi = d.fc_cap - 0.5 * d.rate, d.fc_cap + 0.5 * d.rate
            recs: dict = {}
            for e in self.library.get("entries", []):
                if e.get("kind") == "cross_track" or not any(a < hi and z > lo for a, z in e.get("freq_ranges_hz", [])):
                    continue
                for w in e.get("waveforms") or []:
                    if w in EMIT and registry.verifier(w) is not None:
                        recs.setdefault(w, []).append(e)
            if recs:
                b = Band(d.look, recs, LiveCover(d.fc_cap, d.rate, d.bin_hz))
        self._ebands[d.look] = b
        return b

    def _emit_frame(self, dets: list, look: str | None) -> None:
        """One detector frame: the cover, the newest detection. `dets` may be empty (a frame without boxes)."""
        by: dict = {look: []} if look else {}
        for d in dets:
            by.setdefault(d.look, []).append(d)
        for lk, ds in by.items():
            b = self._eband(ds[0]) if ds else self._ebands.get(lk)
            if b is None:
                continue
            if ds:
                b.frame_s = float(ds[0].frame_s or max(x.end for x in ds) - min(x.t0 for x in ds))
                if b.last is not None and (b.last.source is not ds[-1].source or b.last.src_t0 != ds[-1].src_t0):
                    b.before = b.last
                b.last = ds[-1]
            b.first_t = max(b.first_t, self.now) if b.first_t == -math.inf else b.first_t
            b.cover.add(ds, b.frame_s)
            for d in ds:
                self._emit_name(b, d)
            self._emit_fixed(b, ds)
            n, was = (sum(map(len, b.named.values())), len(b.asked)), b.past[-1] if b.past else None
            same = was is not None and n == (sum(map(len, was[6].values())), len(was[7]))
            b.past.append((self.now, b.cover.acc, b.cover.seen, b.cover.on, b.last, b.before, was[6] if same else {w: list(v) for w, v in b.named.items()}, was[7] if same else set(b.asked)))
            while len(b.past) > 1 and b.past[1][0] < self._held_from():
                b.past.popleft()

    def _emit_fixed(self, b: Band, ds: list) -> None:
        """A box over a channel of FIXED asks for it FIXED_AFTER_S later, when a call that has just begun is over; one already waiting is not put off. The columns' cover is not
        asked: half a second in two is hardly any. Every look pays for the ones before it (Spot.n is not set back)."""
        for w, fs in FIXED.items():
            for f in fs if w in b.records else ():
                if not any(d.f_lo <= f <= d.f_hi for d in ds):
                    continue
                s = next((s for s in b.spots.get(w, ()) if abs(s.fc - f) < 1.0), None)
                if s is None:
                    s = Spot(w, f, b.record_at(w, f), f - 0.5 * BAND[w], f + 0.5 * BAND[w], P_FIRST[w], done=True)
                    b.spots.setdefault(w, []).append(s)
                    b.listed[w] += 1
                if s.done and s.level < Level.CONFIRMED:
                    s.done, s.next_ok = False, self.now + FIXED_AFTER_S

    def _emit_name(self, b: Band, d) -> None:
        """A detection of its own names a channel: the look-up on the box alone admits the waveform, the box is narrower than NAMED_STEPS
        channel steps, and its centre lies within half a step of the channel. LTE and NR are not named: a box says nothing of
        their raster point or their synchronisation block."""
        ws = [w for w in b.records if w in STEP_HZ or w in PEAKS]
        if not ws or not any(d.bw < NAMED_STEPS * self._emit_step(b, w, d.fc) for w in ws):
            return
        key = (round(d.f_lo), round(d.f_hi), round(2.0 * math.log2(max(d.dur, 1e-6))))
        if key in b.boxes:
            return
        if len(b.boxes) > 20000:
            b.boxes.clear()
        b.boxes.add(key)
        admits = set(self.sight(d).waveforms)
        for w in ws:
            step = self._emit_step(b, w, d.fc)
            if w not in admits or d.bw >= NAMED_STEPS * step or not any(lo <= d.fc <= hi for lo, hi in b.ranges(w)):
                continue
            f = d.fc
            if w in ("atsc_tv", "atsc3_tv"):
                from ..stage2_verify.waveforms.atsc_tv import CHANNEL_CENTRES_HZ
                f = min(CHANNEL_CENTRES_HZ, key=lambda c: abs(c - d.fc))
            elif w in RASTER:
                f = RASTER[w][1] + round((d.fc - RASTER[w][1]) / RASTER[w][0]) * RASTER[w][0]
            if abs(f - d.fc) > 0.5 * step or any(abs(f - g) < 1.0 for g in b.named.get(w, ())):
                continue
            b.named.setdefault(w, []).append(f)
            for s in b.spots.get(w, ()):                   # looked at in vain while it had to pay: once more
                if s.done and s.level < Level.VERIFIED and self._emit_named(b, w, s.fc):
                    s.done, s.n = False, min(s.n, len(WINDOWS[w]) - 1)

    @staticmethod
    def _emit_step(b: Band, w: str, f: float) -> float:
        return STEP_HZ.get(w) or float((b.record_at(w, f).get("raster") or {}).get("spacing_hz") or BAND[w])

    def _emit_named(self, b: Band, w: str, f: float) -> bool:
        """The channel at f was named by a box of its own."""
        half = 1.0 if w in STEP_HZ else 0.5 * self._emit_step(b, w, f)
        return any(abs(f - g) <= half for g in b.named.get(w, ()))

    # ------------------------------------------------------------------ the gate's question: does an emitter explain this box?
    def _emit_hits(self, b: Band, f_lo: float, f_hi: float) -> tuple | None:
        """(entry ids, "piece" or "merged", label, level) of the emitters that explain a box, or None. Remembered per box; asked
        again when the band's emitters or its spectrum changed. `piece`: PIECE_COVER of the box lies in one always-on emitter's
        band (in the one that holds most of it, whatever its level). `merged`: the emitters of one record hold ENERGY_SHARE of its power and
        fill it (emitters.fills)."""
        if not b.emitters:
            return None
        key = (round(f_lo), round(f_hi))
        k = b.known.get(key)
        if k is not None and k[0] == b.version:
            return k[1]
        ans = None
        best = max(((e, i) for e, i in b.emitters if e.always and _overlap(e.f_lo, e.f_hi, f_lo, f_hi) >= PIECE_COVER * (f_hi - f_lo)),
                   key=lambda x: (round(_overlap(x[0].f_lo, x[0].f_hi, f_lo, f_hi) / (f_hi - f_lo), 3), int(x[0].level), -abs(x[0].fc - 0.5 * (f_lo + f_hi)), x[0].fc), default=None)
        if best is not None:
            ans = ([best[1]], "piece", best[0].label, best[0].level)
        elif b.sp is not None:
            ex = explain(b.sp, [e for e, _ in b.emitters], f_lo, f_hi, b.cover.df)
            if ex is not None:
                ids = {id(e): i for e, i in b.emitters}
                es = sorted(ex[3], key=lambda e: (-int(e.level), e.log10_pfa if e.log10_pfa is not None else 0.0, e.fc))
                ans = (list(dict.fromkeys(ids[id(e)] for e in es)), "merged", ex[0], ex[2])
        if len(b.known) > 20000:
            b.known.clear()
        b.known[key] = (b.version, ans)
        return ans

    def _emit_gate(self, d) -> tuple | None:
        """(entries, how, label, level) at the gate, or None."""
        b = self._eband(d)
        k = self._emit_hits(b, d.f_lo, d.f_hi) if b is not None else None
        if k is None:
            return None
        es = [self.ledger.entries[i] for i in k[0] if i in self.ledger.entries]
        if not es:                                         # its entries left the ledger (expired, merged): ask again
            b.known.pop((round(d.f_lo), round(d.f_hi)), None)
            self._emit_sync(b)
            return None
        return (es, *k[1:])

    def _emit_waits(self, d) -> bool:
        """A new box this search answers for: at least half of it in covered columns inside the bands of its records."""
        b = self._eband(d)
        if b is None or b.cover.fraction(d.f_lo, d.f_hi) < 0.5:
            return False
        inside = max((_overlap(lo, hi, d.f_lo, d.f_hi) for w in b.records for lo, hi in b.ranges(w)), default=0.0)
        return inside >= 0.5 * d.bw

    def _maybe_emit_check(self, d, hits: list) -> None:
        """A merged box says nothing new about the channels in it: every spot_check_every-th merged box, one of the emitters that
        explain it (in turn, each at most once per emit_spot_interval_s) is spot-checked on its own channel, so that a newcomer on a
        held channel is found although the detector never draws that channel."""
        if not self.cfg.spot_check_every or d.source is None:
            return
        self._emit_merged += 1
        if self._emit_merged < self.cfg.spot_check_every:
            return
        e = min(hits, key=lambda e: self._last_spot.get(e.eid, e.first_seen))
        if e.averaged or not e.channel or self.now - self._last_spot.get(e.eid, e.first_seen) < self.cfg.emit_spot_interval_s:
            return
        from .scheduler import Detection
        self._emit_merged = 0
        self._last_spot[e.eid] = self.now
        c, w = e.channel
        self._spots.append((Detection(c - 0.5 * w, c + 0.5 * w, d.t0, d.dur, d.source, d.src_t0, d.kind, d.frame, min(d.bin_hz, 0.5 * w), d.row_s, d.frame_s,
                                      d.look, d.rate, d.fc_cap, d.data_path, d.dtype, meta=dict(d.meta)), e.eid))

    def _emit_relist(self, e: Entry, why: str) -> bool:
        """The verifier of a held narrow channel missed twice on a strong signal: the other narrow waveforms of the band are looked for on
        that channel (once per resweep_after_s). False: nothing to look for, the measured check opens an entry as elsewhere."""
        b = self._ebands.get(e.look)
        ws = [w for w in PEAKS if w in (b.records if b is not None else ()) and w != e.waveform_id]
        if e.waveform_id not in PEAKS or not ws or self.now - b.relisted.get(e.eid, -math.inf) < (self.cfg.resweep_after_s or math.inf):
            return False
        b.relisted[e.eid] = self.now
        for w in ws:
            ss = b.spots.setdefault(w, [])
            s = next((s for s in ss if abs(s.fc - e.fc) < 0.6 * BAND[w]), None)
            if s is None:
                ss.append(s := Spot(w, e.fc, b.record_at(w, e.fc), e.fc - 0.5 * BAND[w], e.fc + 0.5 * BAND[w], P_FIRST[w]))
                b.listed[w] += 1
            elif s.level >= Level.VERIFIED:
                continue
            s.fc, s.n, s.window_s, s.done, s.first, s.recheck, s.next_ok = e.fc, 0, 0.0, False, True, True, self.now
        self.stats["emit_relisted"] += 1
        if len(self.spot_log) < 200:
            self.spot_log.append({"t": round(self.now, 4), "entry": e.eid, "label": e.label, "fc_mhz": round(e.fc / 1e6, 4), "bw_khz": round(e.params.bw_hz / 1e3, 1),
                                  "why": why, "by": "verifier: channel searched again"})
        return True

    def _emitter_entry(self, e: Entry) -> bool:
        """An entry on a channel of the emitter search, verified."""
        return bool(self.cfg.emitters and e.waveform_id in EMIT and e.channel and e.level >= Level.VERIFIED and e.kind != "child"
                    and self._ebands.get(e.look) is not None)

    def _emit_enlist(self, e: Entry, d) -> None:
        b = self._ebands[d.look]
        e.stage = "sighted"
        e.sighting["emit"] = True
        b.waiting.add(e.eid)
        b.fresh_at.append(self.now)
        if b.scans:                                        # its columns were scanned: hold it only for channels still to be looked at
            c = b.cover
            i0, i1 = int(math.floor((d.f_lo - c.lo) / c.df)), int(math.ceil((d.f_hi - c.lo) / c.df))
            if b.on_at_scan[max(i0, 0): max(i1, 0)].all() and not self._emit_first(b, d.f_lo, d.f_hi):
                b.waiting.discard(e.eid)
                self._emit_release(e)

    def _emit_ask(self, e: Entry, d, s) -> bool:
        """A box outside the covered columns (a station that flickers in the mask) that admits a raster waveform lists the raster
        channel under its centre when that is a peak of the spectrum and was not listed: the box waits for its first look."""
        b = self._ebands[d.look]
        if "fm_broadcast" not in s.waveforms:
            return False
        step, off = RASTER["fm_broadcast"]
        f = off + round((d.fc - off) / step) * step
        if any(abs(x.fc - f) < 1.0 for x in b.spots.get("fm_broadcast", ())):
            wait = self._emit_first(b, f - 1.0, f + 1.0)
        elif b.sp is None:                                 # the first scan lists it
            b.asked.add(round(f))
            wait = True
            b.fresh_at.append(self.now)
        else:
            b.asked.add(round(f))
            wait = fm_peak(b.sp, f, NAMED_SLACK_DB if self._emit_named(b, "fm_broadcast", f) else 0.0) and any(lo <= f <= hi for lo, hi in b.ranges("fm_broadcast"))
            if wait:
                b.spots.setdefault("fm_broadcast", []).append(Spot("fm_broadcast", f, b.record_at("fm_broadcast", f), f - 0.5 * BAND["fm_broadcast"],
                                                                   f + 0.5 * BAND["fm_broadcast"], 0.5 * P_FIRST["fm_broadcast"], next_ok=self.now))
                b.listed["fm_broadcast"] += 1
        if wait:
            e.stage = "sighted"
            e.sighting["emit"] = True
            b.waiting.add(e.eid)
        return wait

    @staticmethod
    def _emit_first(b: Band, f_lo: float, f_hi: float) -> bool:
        """A channel under [f_lo, f_hi] still waits for its first look."""
        return any(s.first and not s.done and s.n == 0 and _overlap(s.f_lo, s.f_hi, f_lo, f_hi) > 0 for ss in b.spots.values() for s in ss)

    # ------------------------------------------------------------------ what is due
    def _emit_view(self, b: Band, L: float) -> tuple | None:
        """(detection, start, end) in source time: the newest L seconds of the recording being played, else of the one before it
        while its IQ is still held (a loop or a retune starts a new source; a receiver's ring buffer holds both)."""
        h = self.cfg.iq_horizon_s
        for d in (b.last, b.before):
            if d is None:
                continue
            dur = d.source.duration
            end, LL = min(dur, self.now - d.src_t0), min(L, dur)
            if end < LL - 1e-9 or (h is not None and d.src_t0 + end - LL < self._held_from()):
                continue
            return d, max(0.0, end - LL), end
        return None

    def _next_len(self, s: Spot) -> float:
        ws = WINDOWS[s.waveform]
        return ws[min(s.n, len(ws) - 1)]

    def _emit_scan_due(self, b: Band) -> bool:
        if b.last is None or self.now < b.next_scan or not b.cover.on.any():
            return False
        if b.scans == 0 or b.fresh and b.fresh_at[0] <= self.now or (self.cfg.resweep_after_s is not None and self.now - b.scanned_t >= self.cfg.resweep_after_s):
            return True
        if not any(b.spots.values()) and not b.emitters:   # the scan listed nothing: it may have come at the first instant of a transmission (a radiosonde's frame), and boxes keep coming
            return b.last.end > b.scanned_t
        return bool((b.cover.on & ~b.on_at_scan).any())

    def _emit_due(self, b: Band, w: str) -> list[Spot]:
        """The channels of waveform w that can be searched now, best chance first."""
        out = []
        avail: dict = {}
        for s in b.spots.get(w, ()):
            if s.done or s.next_ok > self.now:
                continue
            L = self._next_len(s)
            if L not in avail:
                v = self._emit_view(b, L)
                avail[L] = None if v is None else v[0].src_t0 + v[2]
            if avail[L] is None or avail[L] <= s.t1 + 1e-9:
                continue
            out.append(s)
        return out

    def _emit_ready(self, b: Band, s: Spot) -> bool:
        """The signal of this channel's next look is there."""
        v = self._emit_view(b, self._next_len(s)) if s.next_ok <= self.now else None
        return v is not None and v[0].src_t0 + v[2] > s.t1 + 1e-9

    def _emit_value(self, b: Band, s: Spot) -> float:
        """What a find here is expected to label, in channels: one, and one more per MHz of covered band under it that no held
        cell or station explains (a cell's fragments are boxes all over its carrier); half for a channel held already that a
        longer look may confirm."""
        if s.level >= Level.VERIFIED:
            return 0.5
        w = WIDTH.get(s.waveform, 0.0)
        if not w:
            return 1.0
        lo = min(max(s.fc, s.f_lo), s.f_hi) - 0.5 * w
        held = sum(max(0.0, _overlap(e.f_lo, e.f_hi, lo, lo + w)) for e, _ in b.emitters)
        return 1.0 + max(0.0, b.cover.fraction(lo, lo + w) * w - held) / 1e6

    def _emit_p(self, b: Band, s: Spot) -> float:
        won, tried = self._emit_wins.get(s.waveform, (0, 0))
        prior = s.p
        if s.waveform == "lte_downlink" and any(e.waveform == "nr_fr1_dl" and e.f_lo < s.fc < e.f_hi for e, _ in b.emitters):
            return 0.05 * prior * 0.5 ** s.n               # inside a held NR carrier: only when the two share it
        return (won + 4.0 * prior) / (tried + 4.0) * 0.5 ** s.n if s.first else prior * 0.5 ** s.n

    def _emit_items(self) -> list[tuple]:
        """[(0, -score, "emit", (look, waveform or "scan"))]: V x P / C as every other work, one item per waveform."""
        out = []
        for look, b in self._ebands.items():
            if b is None:
                continue
            if self._emit_scan_due(b) and self._emit_view(b, max(b.frame_s, 0.01)) is not None:
                out.append((0, -1.0 / max(self._scan_s, 1e-3) * (10.0 if b.scans == 0 else 0.5), "emit", (look, "scan")))
            for w in b.spots:
                due = self._emit_due(b, w)
                if due:
                    c = self._emit_cost.get(w, COST_S[w])
                    s = max(self._emit_value(b, x) * self._emit_p(b, x) for x in due[:64]) / max(c, 1e-4)
                    out.append((0, -s, "emit", (look, w)))
        return out

    def _emit_soon(self) -> bool:
        """A band was just scanned and first looks of its channels wait for signal (at most half a second of stream)."""
        return any(b is not None and self.now - b.first_t < 0.5 and (not b.scans or any(s.first and not s.done and s.n == 0 for ss in b.spots.values() for s in ss))
                   for b in self._ebands.values())

    def _emit_estimate(self, key: tuple) -> float:
        if key[1] == "scan":
            return self._scan_s
        c = self._emit_cost.get(key[1], COST_S[key[1]])
        due = self._emit_due(self._ebands[key[0]], key[1])
        if due and not any(s.first for s in due):          # the unlikely rest of a raster waits for the credit of a full batch: a batch
            return c * min(len(due), REST_BATCH)           # of three points costs per point four times one of thirty
        return c

    def _emit_valid(self, key: tuple) -> bool:
        b = self._ebands.get(key[0])
        return b is not None and (self._emit_scan_due(b) if key[1] == "scan" else bool(self._emit_due(b, key[1])))

    # ------------------------------------------------------------------ the scan: which channels do the boxes hold?
    def _emit_channelizer(self, src) -> Channelizer:
        if isinstance(src, Channelizer):
            return src
        return src.channelizer(None if src.backend in ("numpy", "cupy") else np)

    def _emit_scan(self, b: Band) -> None:
        t0 = time.perf_counter()
        d, w0, w1 = self._emit_view(b, max(b.frame_s, 0.01))
        w0 = max(0.0, w1 - 0.5, w1 - (self.cfg.iq_horizon_s or math.inf))
        b.sp = LiveSpectrum(self._emit_channelizer(d.source), w0, w1)
        self._emit_sync(b)
        for w in b.records:
            for s in self._emit_list(b, w):
                b.spots.setdefault(w, []).append(s)
                b.listed[w] += 1
        if self.cfg.resweep_after_s is not None:           # searched to the end without success long ago: one more look
            for s in (x for ss in b.spots.values() for x in ss):
                if s.done and s.level < Level.VERIFIED and self.now - s.t1 >= self.cfg.resweep_after_s:
                    s.done, s.n = False, len(WINDOWS[s.waveform]) - 1
        b.scans += 1
        b.scanned_t, b.next_scan = self.now, self.now + min(RESCAN_S[1], RESCAN_S[0] * 2 ** (b.scans - 1))
        b.on_at_scan = b.cover.on.copy()
        while b.fresh_at and b.fresh_at[0] <= self.now:
            b.fresh_at.popleft()
        b.version += 1
        self._emit_resolve(b)
        self._scan_s = 0.5 * self._scan_s + 0.5 * (time.perf_counter() - t0)

    def _emit_list(self, b: Band, w: str) -> list[Spot]:
        """The channels of waveform w under covered columns that are not listed yet."""
        have = b.spots.get(w, [])
        held = [e for e, _ in b.emitters]
        cov, sp = b.cover, b.sp
        cap_lo, cap_hi = cov.lo, cov.lo + b.last.rate
        out: list[Spot] = []

        def add(fc, half, p=None, first=True, lo=None, hi=None):
            out.append(Spot(w, float(fc), b.record_at(w, fc), fc - half if lo is None else lo, fc + half if hi is None else hi, P_FIRST[w] if p is None else p, first, next_ok=self.now))
        runs = [(max(a, lo, cap_lo), min(z, hi, cap_hi)) for a, z in cov.runs() for lo, hi in b.ranges(w) if min(z, hi, cap_hi) > max(a, lo, cap_lo)]
        runs = sorted(set(runs))
        if w == "fm_broadcast":
            step, off = RASTER[w]
            fs = [off + k * step for lo, hi in runs for k in range(math.ceil((lo - off) / step), math.floor((hi - off) / step) + 1)]
            fs = [f for f in fs if cov.fraction(f - 75e3, f + 75e3) >= MIN_COVER]
            for f in dict.fromkeys(fs + sorted(float(x) for x in b.asked) + sorted(b.named.get(w, ()))):
                if any(abs(s.fc - f) < 1.0 for s in have) or any(e.waveform == w and abs(e.fc - f) < 0.5 * step for e in held):
                    continue
                if fm_peak(sp, f, NAMED_SLACK_DB if self._emit_named(b, w, f) else 0.0):
                    add(f, 0.5 * BAND[w])
        elif w in ("atsc_tv", "atsc3_tv"):
            from ..stage2_verify.waveforms.atsc_tv import CHANNEL_CENTRES_HZ
            for f in CHANNEL_CENTRES_HZ:
                if cap_lo + 3e6 <= f <= cap_hi - 3e6 and any(lo <= f <= hi for lo, hi in b.ranges(w)) and cov.fraction(f - 2.8e6, f + 2.8e6) >= 0.3 \
                        and not any(abs(x.fc - f) < 1e6 for x in have + [e for e in held if e.waveform in ("atsc_tv", "atsc3_tv")]):
                    add(f, 3e6)
        elif w in ("noaa_weather_radio", "iridium"):
            step, off = RASTER[w]
            for f in (off + k * step for k in range(7 if w == "noaa_weather_radio" else 252)):
                if cap_lo < f < cap_hi and cov.fraction(f - 8e3, f + 8e3) >= MIN_COVER and not any(abs(x.fc - f) < 1e3 for x in have + [e for e in held if e.waveform == w]):
                    add(f, 0.5 * BAND[w])
        elif w in FIXED_COVERED:
            for f in PULSED[w]:
                if cap_lo < f - 0.5 * BAND[w] and f + 0.5 * BAND[w] < cap_hi and any(a < f + 0.5 * BAND[w] and z > f - 0.5 * BAND[w] for a, z in runs) and not any(abs(s.fc - f) < 1.0 for s in have):
                    add(f, 0.5 * BAND[w])
        elif w in PEAKS:
            taken = [e.fc for e in held if e.waveform in PEAKS] + [s.fc for s in have]
            for f in narrow_peaks(sp, cov, [(max(lo, cap_lo), min(hi, cap_hi)) for lo, hi in b.ranges(w) if min(hi, cap_hi) > max(lo, cap_lo)], BAND[w]):
                if all(abs(f - g) >= 0.6 * BAND[w] for g in taken):
                    add(f, 0.5 * BAND[w])
        elif w == "lte_downlink":
            seen = {round(s.fc) for s in have}
            grid = sorted({k * LTE_RASTER for lo, hi in runs for k in range(math.ceil((lo + LTE_EDGE) / LTE_RASTER), math.floor((hi - LTE_EDGE) / LTE_RASTER) + 1)})
            grid = np.array([f for f in grid if round(f) not in seen and not self._in_lte(b, f)])
            if len(grid):
                t = sp.dc_test(grid)
                for j, i in enumerate(np.argsort(-t)):
                    top = j < LTE_FIRST or t[i] >= LTE_DIP_DB
                    add(grid[i], LTE_EDGE, None if top else P_LTE_REST, first=bool(top))
        elif w == "nr_fr1_dl":
            for lo, hi in runs:
                f = lo
                while f < hi - 4e6 or f == lo:
                    a, z = f, min(f + NR_WINDOW, max(hi, f + 4e6))
                    f += NR_STEP
                    if a < cap_lo or z > cap_hi or any(abs(s.f_lo - a) < 0.5 * NR_STEP and s.f_hi >= z - 0.5 * NR_STEP for s in have + out):
                        continue
                    add(0.5 * (a + z), 0.0, lo=a, hi=z)
        return out

    def _in_lte(self, b: Band, f: float) -> bool:
        """Inside the band of a held LTE carrier no other LTE carrier has its centre."""
        return any(e.waveform == "lte_downlink" and (e.f_lo < f < e.f_hi or abs(e.fc - f) < 1.4e6) for e, _ in b.emitters)

    # ------------------------------------------------------------------ the search
    def _emit_work(self, key: tuple) -> int:
        """One scan, or one batched search of the channels of a waveform that the credit pays for, on the signal it was due on. Returns the channels."""
        with self._at(self._emit_time(key)):
            return self._emit_do(key)

    def _emit_do(self, key: tuple) -> int:
        b = self._ebands[key[0]]
        w = key[1]
        self.stats["emit_scans" if w == "scan" else "emit_searches"] += 1
        if w == "scan":
            self._emit_scan(b)
            return 0
        due = self._emit_due(b, w)
        if any(s.first and s.n == 0 for s in due) and self.now - b.first_t < 0.5:
            self._hold_end = max(self._hold_end, self.now)      # (_emit_soon)
        due.sort(key=lambda s: -self._emit_value(b, s) * self._emit_p(b, s))
        L = self._next_len(due[0])
        cost = self._emit_cost.get(w, COST_S[w])
        n = max(1, min(self.cfg.sweep_group_max, int((max(self.credit, 0.0) + (self.cfg.sweep_max_debt_s if due[0].first else 0.0)) / max(cost, 1e-4))))
        n = min(n, 1 if w in ONE_BY_ONE else n)
        batch = [s for s in due if self._next_len(s) == L and s.first == due[0].first][:n]
        d, w0, w1 = self._emit_view(b, L)
        t0 = time.perf_counter()
        res = self._emit_lte(d, batch, w0, w1) if w == "lte_downlink" else self._emit_stages(d, w, batch, w0, w1)
        dt = time.perf_counter() - t0
        x = dt / len(batch)
        old = self._emit_cost.get(w)
        self._emit_cost[w] = x if old is None else min(old, x) if old > 3 * x else 0.7 * old + 0.3 * x
        self.stats["emit_channels"] += len(batch)
        found = []
        from .scheduler import WindowSource
        view = WindowSource(d.source, w0, w1)
        view.src_t0 = d.src_t0
        looks = 1 + max(s.n for s in batch)
        tried = b.listed[w] * looks / (LTE_CARRIERS_IN_BOUND if w == "lte_downlink" else 1)
        for s, (fc, v, dd) in zip(batch, res):
            named = self._emit_named(b, w, s.fc)
            em = _judge(w, v, dd, 1 if named else tried, b.record_at(w, fc), fc)
            if em is not None and em.level > s.level:
                em = self._own_emitter(em, view, d.src_t0, b.look)        # what rests on the receiver's image of another emission is none
            if em is not None:
                em.source = "box" if named else "search"
            s.n += 1
            s.window_s = max(s.window_s, w1 - w0)
            s.t1 = max(s.t1, d.src_t0 + w1)
            if s.n == 1 and s.first:
                r = self._emit_wins.setdefault(w, [0, 0])
                r[0], r[1] = r[0] + (em is not None), r[1] + 1
            if em is not None:
                found.append((s, em))
        for s, em in sorted(self._emit_distinct(b, w, found, view), key=lambda x: x[1].log10_pfa):
            if em.level > s.level:
                self._emit_found(b, s, em, view, x)
        for s in batch:
            # the next look is longer, or (a short recording, NR) as long and later: _emit_due waits for new signal
            more = s.n < (len(WINDOWS[w]) if s.level >= Level.VERIFIED else UNFOUND_LOOKS.get(w, len(WINDOWS[w])))
            top = s.level == Level.CONFIRMED or (s.level == Level.VERIFIED and waveform_ceiling(w) <= Level.VERIFIED)
            if top or not more or not s.first:
                s.done = True
                e = self.ledger.entries.get(s.eid)
                if e is not None and e.state == "pending" and e.stage == "swept":
                    self._settle(e, f"verified; not confirmed in {s.n} searches of the channel")
            else:
                s.next_ok = self.now + self.cfg.sweep_backoff_s
        self._emit_retire(b)
        self._emit_resolve(b)
        return len(batch)

    def _emit_stages(self, d, w: str, batch: list, w0: float, w1: float) -> list[tuple]:
        """[(centre, verify, demod)] of the waveform's two stages on each channel, in one batched call."""
        from .grouped import run_stages_many
        from .scheduler import WindowSource
        view = WindowSource(d.source, w0, w1)
        if w == "nr_fr1_dl":
            ems = [Emission(source=view, f_lo=s.f_lo, f_hi=s.f_hi) for s in batch]
        else:
            half = 0.5 * CUT.get(w, BAND[w])
            ems = [Emission(source=view, f_lo=s.fc - half, f_hi=s.fc + half) for s in batch]
        out = []
        for s, (v, dd) in zip(batch, run_stages_many(w, ems)):
            fc = s.fc
            if w == "nr_fr1_dl" and v is not None and v.verified:
                fc = float(v.measurements["ssb_centre_hz"])
            out.append((fc, v, dd))
        return out

    def _emit_lte(self, d, batch: list, w0: float, w1: float, decode: bool = True) -> list[tuple]:
        """LTE on raster points: PSS / SSS on every point in one batch, the MIB on the points that verified (emitters._lte)."""
        from .scheduler import WindowSource
        ver, dem = registry.verifier("lte_downlink"), registry.demodulator("lte_downlink")
        ch = self._emit_channelizer(d.source)
        out = []
        with blas_threads(1), stage_engine.stage_scope():
            cut = ch.extract_many([(s.fc, ver.bandwidth_hz, ver.oversample, w0, min(w1, w0 + 0.105)) for s in batch])
            rs = ver.run_rows([c[0] for c in cut], cut[0][1], [StageRow(None, s.fc, 0.0, len(c[0])) for s, c in zip(batch, cut)])
            view = WindowSource(d.source, w0, w1)
            for s, r in zip(batch, rs):
                v, dd = r, None
                if r.verified and decode:
                    em = Emission(source=view, f_lo=s.fc - LTE_EDGE, f_hi=s.fc + LTE_EDGE)
                    iq, fs, _ = em.extract_cached(s.fc, ver.bandwidth_hz, ver.oversample)
                    v = ver.verify_iq(iq, fs, s.fc)
                    v.handoff.update(fc_hz=s.fc, fs_hz=fs)
                    dd = dem.demod(em, v) if v.verified else None
                    ver.place(v, s.fc, 0.0, len(iq), fs)
                for k in [k for k in v.handoff if k.startswith("_")]:
                    del v.handoff[k]
                out.append((s.fc, v, dd))
        return out

    def _emit_distinct(self, b: Band, w: str, found: list, view) -> list:
        """One find per emitter: not a strong station's programme in its skirts, one centre per LTE carrier and per NR cell, one
        channel for a narrow carrier the receiver pulls in from its neighbour."""
        found = sorted(found, key=lambda x: (-int(x[1].level), x[1].log10_pfa))
        held = [e for e, _ in b.emitters if e.waveform == w]
        if w == "fm_broadcast":
            return self._fm_distinct(b, found, held, view)
        near = {"lte_downlink": 1.4e6, "nr_fr1_dl": 1e6}.get(w, 0.8 * BAND[w])
        out: list = []
        for s, em in found:
            if any(abs(em.fc - o.fc) < near for _, o in out):
                continue
            h = next(((e, i) for e, i in b.emitters if e.waveform == w and abs(e.fc - em.fc) < near), None)
            if h is not None:                              # held already (another NR window over the same cell): only a better level counts
                s.eid, s.level = h[1], max(s.level, h[0].level)
            out.append((s, em))
        return out

    def _fm_distinct(self, b: Band, found: list, held: list, view) -> list:
        """Stations of their own among the finds. A new one within FM_SKIRT_HZ of a station FM_SKIRT_DB stronger is compared with it on the
        window of the search (fm_programme): the same programme is that station's skirt, an unclear one waits for its next, longer look."""
        step = RASTER["fm_broadcast"][0]                   # stations are never one channel apart: of two such finds the stronger pilot stands
        snr = lambda e: float((e.v.measurements or {}).get("pilot_snr_db") or 0.0) if getattr(e, "v", None) is not None else 0.0      # noqa: E731
        found = [x for x in found if x[0].level >= Level.VERIFIED or not (any(0 < abs(h.fc - x[1].fc) < 1.5 * step for h in held)
                 or any(0 < abs(o.fc - x[1].fc) < 1.5 * step and snr(o) > snr(x[1]) for _, o in found))]
        lev = {e.fc: b.sp.mean_db(e.fc - 50e3, e.fc + 50e3) for e in [x[1] for x in found] + held}
        ask = {i: [f for f in lev if 0 < abs(f - em.fc) <= FM_SKIRT_HZ and lev[f] >= lev[em.fc] + FM_SKIRT_DB]
               for i, (s, em) in enumerate(found) if s.level < Level.VERIFIED}
        ask = {i: fs for i, fs in ask.items() if fs}
        if not ask:
            return found
        t0 = time.perf_counter()
        fcs = sorted({found[i][1].fc for i in ask} | {f for fs in ask.values() for f in fs})
        cut = self._emit_channelizer(view.base).extract_many([(f, CUT["fm_broadcast"], 1.6, view.w0, view.w1) for f in fcs])
        X = [c[0] for c in cut]
        row = {f: k for k, f in enumerate(fcs)}
        pairs = [(row[found[i][1].fc], row[f]) for i, fs in ask.items() for f in fs]
        corr = iter(programme_correlation(xp_of(X[0]).stack(X), cut[0][1], pairs))
        out = [x for i, x in enumerate(found) if i not in ask]
        for i, fs in ask.items():
            s = found[i][0]
            says = {verdict(next(corr), view.duration, s.n >= len(WINDOWS["fm_broadcast"])) for _ in fs}
            self.stats["emit_skirt_tests"] += 1
            if says == {"own"}:
                out.append(found[i])
            elif "same" in says:
                self.stats["emit_skirts"] += 1
        self.skirt_s += time.perf_counter() - t0
        return out

    def _emit_found(self, b: Band, s: Spot, em: Emitter, view, seconds: float) -> None:
        """A find becomes (or raises) the entry of its channel."""
        w = em.waveform
        self.stats["emit_found"] += 1
        d = b.last
        e = self.ledger.entries.get(s.eid) if s.eid else None
        if e is None:
            tol = max(0.6 * BAND[w], 1.0) if w not in CELLS else 1e6
            e = next((x for x in self.ledger.entries.values() if x.waveform_id == w and x.level >= Level.VERIFIED and x.channel and x.kind != "sibling"
                      and abs(x.channel[0] - em.fc) < tol), None)
        rec = em.entry
        self._records.setdefault(rec.get("id", ""), rec)
        if e is None:
            e = Entry(self.ledger.new_id(), [Footprint(em.f_lo, em.f_hi, d.bin_hz)], Params(em.fc, em.f_hi - em.f_lo), stage="swept", look=b.look,
                      first_seen=self.now, last_seen=self.now, detections=0, frames=1)
            self.ledger.add(e)
            self._frame0[e.eid] = d.meta.get("look_frame", 0)
            self._last_det[e.eid] = d
        cl = Classification(label=em.label + (f"/{em.variant}" if em.variant else ""), level=em.level, confidence=em.confidence, entry_id=rec.get("id", ""),
                            variant=em.variant, waveform_id=w, attempts=[(w, em.level)], evidence=em.evidence)
        cl.verify.append(em.v)
        cl.verified_by = f"{w}: {em.d.evidence if em.d is not None and em.d.ok else em.v.evidence}"
        if em.d is not None:
            cl.demod.append(em.d)
            cl.payload, cl.encryption = em.d.payload, em.d.encryption
        cl.integrity_bits = em.bits
        e.attempts.append({"t": round(self.now, 4), "window_s": round(view.duration, 4), "level": em.level.name.lower(), "seconds": round(seconds, 4),
                           "waveforms": f"{w}:{em.level.name.lower()}", "why": "named by its own box" if em.source == "box" else
                           f"block averaged over {view.duration:.2f} s, {em.tried} positions tried" if em.source == HOW_AVERAGED else f"channel inside boxes, {em.tried} tried"})
        e.stage23_s += seconds
        self._won_view[e.eid] = view
        s.level, s.eid = em.level, e.eid
        if e.state == "pending":
            e.stage = "swept"
        b.emitters = [(x, i) for x, i in b.emitters if i != e.eid]
        b.emitters.append((em, e.eid))
        self._emit_extent(b, em)
        if any(x.kind == "sibling" and x.parent == e.eid and x.waveform_id == "hd_radio_fm" for x in self.ledger.entries.values()):
            self._emit_widen(e, "hd_radio_fm")
        self._verified(e, cl, None, place=((em.fc, _channel_width(w)), self._emit_carrier(em)))
        if e.eid not in self.ledger.entries:               # merged into the entry that held the channel
            o = self.ledger.same_channel(w, em.fc)
            b.emitters[-1] = (em, o.eid if o is not None else e.eid)
            s.eid = b.emitters[-1][1]
        if w in CELLS:
            self._emit_extents(b)
        if (x := self.ledger.entries.get(s.eid)) is not None:
            self._queue_siblings(x)                        # beside a station that is verified, without waiting for it to confirm
        b.version += 1

    # ------------------------------------------------------------------ how wide is it
    def _emit_extent(self, b: Band, e: Emitter) -> None:
        """The band an emitter occupies: a cell's from its MIB, else from the spectrum (LTE: the widest standard carrier the
        block around it holds; NR: the block, up to its record's band and the LTE carriers beside it)."""
        if e.waveform not in CELLS or b.sp is None:
            return
        sp = b.sp
        if e.waveform == "lte_downlink":
            f = (e.d.fields or {}) if (e.d is not None and e.d.ok) else {}
            rb = f.get("dl_bandwidth_rb")
            if rb:
                w = 180e3 * int(rb)
            else:
                lo, hi = sp.extent(e.fc, LTE_EDGE, 9.1e6)
                w = max([x for x in LTE_WIDTHS if x <= 2.2 * min(e.fc - lo, hi - e.fc)] or [LTE_WIDTHS[0]])
            e.f_lo, e.f_hi = e.fc - 0.5 * w, e.fc + 0.5 * w
        else:
            scs = float((e.v.measurements or {}).get("scs_hz", 15e3)) if e.v is not None else 15e3
            lo, hi = sp.extent(e.fc, 120 * scs, 25e6 if scs < 20e3 else 50e6)
            for c, _ in b.emitters:
                if c.waveform == "lte_downlink" and not c.f_lo < e.fc < c.f_hi:
                    if c.fc > e.fc:
                        hi = min(hi, max(c.f_lo, e.fc + 120 * scs))
                    else:
                        lo = max(lo, min(c.f_hi, e.fc - 120 * scs))
            e.f_lo, e.f_hi = lo, hi
        for lo, hi in e.entry.get("freq_ranges_hz", []):
            if lo <= e.fc <= hi:
                e.f_lo, e.f_hi = max(e.f_lo, lo), min(e.f_hi, hi)

    @staticmethod
    def _emit_carrier(e: Emitter) -> tuple | None:
        return (0.5 * (e.f_lo + e.f_hi), e.f_hi - e.f_lo) if e.waveform in CELLS or e.waveform in ("atsc_tv", "atsc3_tv") else None

    def _emit_extents(self, b: Band) -> None:
        """Every cell's band again, now that another carrier is known beside it."""
        for e, i in sorted(b.emitters, key=lambda x: x[0].waveform != "lte_downlink"):
            if e.waveform in CELLS and e.v is not None:
                self._emit_extent(b, e)
        nr = [e for e, _ in b.emitters if e.waveform == "nr_fr1_dl" and e.v is not None]
        if len(nr) > 1 and b.sp is not None:               # phase 17A: a box between two carriers is one's or the other's
            _nr_apart(nr, self._emit_guards(b))
            for e in nr:
                _clip_to_band(e)
        for e, i in b.emitters:
            if e.waveform in CELLS and e.v is not None and (x := self.ledger.entries.get(i)) is not None:
                x.carrier = self._emit_carrier(e)

    def _emit_widen(self, e: Entry, w: str) -> None:
        """A station with HD Radio is as wide as its digital sidebands (emitters._whole_stations)."""
        b = self._ebands.get(e.look)
        for em, i in b.emitters if b is not None and w == "hd_radio_fm" else ():
            if i == e.eid and em.f_hi - em.f_lo < BAND[w]:
                em.f_lo, em.f_hi = em.fc - 0.5 * BAND[w], em.fc + 0.5 * BAND[w]
                b.version += 1

    def _emit_guards(self, b: Band):
        """What says where one NR carrier ends and the next begins. A stream of the plug-in's cut-outs has no spectrum between them: what was not delivered is a filler, and the
        filler changes least of all. There the detector's boxes are asked (BoxGuard)."""
        sp, src = b.guard_sp or b.sp, getattr(b.last, "source", None)
        if src is None or not hasattr(src, "whole_only") or src.whole_only():
            return sp
        ds = [self._boxes[x[0]] for x in b.pieces if x[0] in self._boxes]
        return BoxGuard(sp, np.array([(d.f_lo, d.f_hi, d.dur) for d in ds]).reshape(-1, 3), b.cover.df)

    def _emit_sync(self, b: Band) -> None:
        """The emitters the ledger holds in this band, whoever found them (a measured entry, a ledger loaded from disk)."""
        lo, hi = b.cover.lo, b.cover.lo + b.cover.n * b.cover.df
        keep = [(e, i) for e, i in b.emitters if i in self.ledger.entries]
        have = {i for _, i in keep}
        for x in self.ledger.entries.values():
            if x.eid in have or x.waveform_id not in b.records or x.level < Level.VERIFIED or x.kind == "sibling" or not lo <= x.fc <= hi:
                continue
            w = x.waveform_id
            f_lo, f_hi = (x.carrier[0] - 0.5 * x.carrier[1], x.carrier[0] + 0.5 * x.carrier[1]) if x.carrier else (x.fc - 0.5 * BAND[w], x.fc + 0.5 * BAND[w])
            keep.append((Emitter(w, b.record_at(w, x.fc), x.fc, f_lo, f_hi, x.level, x.confidence, None, x.integrity_bits, "ledger"), x.eid))
            if x.state == "pending" and x.stage == "swept" and x.look != b.look and w != "nr_fr1_dl":
                # verified in a look the receiver left before it confirmed: its longer searches go on here
                b.spots.setdefault(w, []).append(Spot(w, x.fc, b.record_at(w, x.fc), f_lo, f_hi, P_FIRST[w], n=1, level=x.level, eid=x.eid))
                b.listed[w] += 1
                x.look = b.look
        b.emitters = keep

    def _emit_retire(self, b: Band) -> None:
        """Channels that a held emitter makes pointless: raster points inside an LTE carrier, NR windows mostly inside a cell, and narrow
        waveforms on a channel another one holds."""
        for s in b.spots.get("lte_downlink", ()):
            if not s.done and s.level < Level.VERIFIED and self._in_lte(b, s.fc):
                s.done = True
        cells = [e for e, _ in b.emitters if e.waveform in CELLS and (e.level == Level.CONFIRMED or e.waveform == "nr_fr1_dl") and e.source != HOW_AVERAGED]
        for s in b.spots.get("nr_fr1_dl", ()):
            if not s.done and s.level < Level.VERIFIED and any(_overlap(e.f_lo, e.f_hi, s.f_lo, s.f_hi) >= 0.75 * (s.f_hi - s.f_lo) for e in cells):
                s.done = True
        nar = [e for e, _ in b.emitters if e.waveform in PEAKS]
        for w in PEAKS:
            for s in b.spots.get(w, ()):
                if not s.done and not s.recheck and s.level < Level.VERIFIED and any(e.waveform != w and abs(e.fc - s.fc) < 0.6 * BAND[w] for e in nar):
                    s.done = True

    # ------------------------------------------------------------------ the boxes that waited
    def _emit_resolve(self, b: Band) -> None:
        """Boxes an emitter explains join its entry; a box whose channels were all looked at once without one goes on."""
        led = self.ledger
        for eid in list(b.waiting):
            e = led.entries.get(eid)
            if e is None or e.state != "pending" or not e.sighting.get("emit"):
                b.waiting.discard(eid)
        lo, hi = b.cover.lo, b.cover.lo + b.cover.n * b.cover.df
        todo = [e for e in led.entries.values() if e.eid in b.waiting or (e.look == b.look and e.stage_level < Level.CANDIDATE and e.kind == "detection"
                and (e.state == "parked" or (e.state == "pending" and e.stage == "unmeasured")) and lo <= e.params.fc_hz <= hi)]
        todo += [e for e in led.entries.values() if e.state == "parked" and e.look == b.look and e.stage_level == Level.CANDIDATE and lo <= e.params.fc_hz <= hi
                 and any(self._guess_of(e, led.entries[i]) for _, i in b.emitters if i in led.entries)]      # stage 1's guess at what is found now (phase 19M)
        for e in todo:
            fp = max(e.footprints, key=lambda f: f.n)
            k = self._emit_hits(b, fp.f_lo, fp.f_hi)
            into = next((led.entries[i] for i in k[0] if i in led.entries), None) if k is not None else None
            if into is not None and e.stage_level == Level.CANDIDATE and e.eid not in b.waiting and not self._guess_of(e, into):
                continue
            if into is not None and into.eid != e.eid:
                b.waiting.discard(e.eid)
                self._fold(e, into, "folded_emitter", footprints=k[1] == "piece", text=(k[2], k[3]))
        for eid in list(b.waiting):
            e = led.entries.get(eid)
            if e is None or (e.first_seen > b.scanned_t and b.fresh):
                continue                                   # came after the last scan
            if self._emit_first(b, e.f_lo, e.f_hi):
                continue
            b.waiting.discard(eid)
            self._emit_release(e)

    def _emit_release(self, e: Entry) -> None:
        """Nothing here explains the box: on to what else it admits. The waveforms searched for here are not tried again."""
        b = self._ebands.get(e.look)                       # it waited for the last of the looks under it, whichever was made last
        looks = [s.t1 for ss in b.spots.values() for s in ss if s.n and _overlap(s.f_lo, s.f_hi, e.f_lo, e.f_hi) > 0] if b is not None else []
        self._stage_at[e.eid] = max(self.now, e.first_seen, *looks)
        e.sighting.pop("emit", None)
        if e.level >= Level.VERIFIED:                      # found meanwhile by a search beside the boxes: it waits for nothing here
            return
        s, ev = self._sight_of.get(e.eid), self._seen_of(e.eid)
        self.stats["emit_released"] += 1
        left = [w for w in s.waveforms if w not in EMIT] if s is not None else []
        if s is not None and ev and left:
            e.stage = "unmeasured"
            if self._enlist(e, ev[-1], s, emit=False) or not e.sighting.get("low"):
                return
        e.stage = "unmeasured"
        e.sighting["low"] = True
        b = self._ebands.get(e.look)
        if b is not None:                                  # whatever a measurement names: these were searched for under the box
            e.sighting["searched"] = sorted(set(b.records) | set(s.waveforms if s is not None else ()))
        if self._wants_split(e):
            self._split_queue.setdefault(e.eid, self.now)
        self._guess_ask(e)

    def _emit_only(self, e: Entry) -> bool:
        """The channels under this box were searched (_emit_release), and no record there has a waveform that is not searched for
        here: splitting it (pipeline.subchannels) would list the same channels again."""
        b = self._ebands.get(e.look)
        if b is None or not b.scans or not set(b.records) <= set(e.sighting.get("searched") or ()):
            return False
        recs = [x for x in self.library.get("entries", []) if x.get("kind") != "cross_track" and any(lo < e.f_hi and hi > e.f_lo for lo, hi in x.get("freq_ranges_hz", []))]
        return bool(recs) and all(set(x.get("waveforms") or []) - set(x.get("coexist") or []) <= set(EMIT) | {"nr_ul"} for x in recs)

    # ------------------------------------------------------------------ warm-up
    def _warm_up_emitters(self, source) -> None:
        """Compile what the searches of this band run on the device: one scan with every column taken as covered, then the likeliest
        channels of each waveform at its first two windows, decodes included (LTE's first cell cost 0.6 s of compiling). On the
        recording warm_up() was given, whose caches are dropped afterwards; nothing is kept."""
        if not self.cfg.emitters or stage_engine.current_engine() != "device":
            return
        from .scheduler import Detection
        d = Detection(source.fc - 1e5, source.fc + 1e5, 0.0, 1e-3, source, 0.0, look="warm-up", rate=source.rate, fc_cap=source.fc, bin_hz=source.rate / 1024)
        b = self._eband(d)
        self._ebands.pop("warm-up", None)
        if b is None:
            return
        b.last, b.cover.on[:] = d, True
        t0 = 0.0137 * source.duration
        try:
            b.sp = LiveSpectrum(self._emit_channelizer(source), t0, min(source.duration, t0 + 0.1))
            for w in b.records:
                ss = sorted(self._emit_list(b, w), key=lambda s: -s.p)[: 1 if w in ("nr_fr1_dl", "atsc_tv", "atsc3_tv") else 16]
                for L in WINDOWS[w][:2] if ss else ():
                    w1 = min(source.duration, t0 + L)
                    self._emit_lte(d, ss, t0, w1) if w == "lte_downlink" else self._emit_stages(d, w, ss, t0, w1)
                    if w == "fm_broadcast" and len(ss) > 1:
                        cut = self._emit_channelizer(source).extract_many([(s.fc, CUT[w], 1.6, t0, w1) for s in ss[:2]])
                        programme_correlation(xp_of(cut[0][0]).stack([c[0] for c in cut]), cut[0][1], [(0, 1)])
        except Exception:  # noqa: BLE001  (a warm-up that fails changes nothing)
            pass


def paid(v, d, tried: int) -> tuple:
    """(verify, demod) of a co-resident waveform with the search over `tried` channels paid for, as emitters._judge does."""
    from dataclasses import replace

    from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
    if tried <= 1:
        return v, d
    if v is not None and v.log10_pfa is not None:
        lp = min(0.0, float(v.log10_pfa) + math.log10(tried))
        v = replace(v, log10_pfa=lp, verified=bool(v.verified and lp <= VERIFY_MAX_LOG10_PFA))
        if not v.verified:
            d = None
    if d is not None:
        d = replace(d, integrity_bits=max(0.0, d.integrity_bits - math.log2(tried)))
    return v, d


def spot_window(w: str) -> float:
    """The window a spot check of an emitter's channel runs its verifier on."""
    return WINDOWS[w][0] if w in WINDOWS else 0.0


__all__ = ["ALWAYS", "BY_BAND", "BoxGuard", "EMIT", "Band", "LiveCover", "LiveEmitters", "LiveSpectrum", "Spot", "paid", "spot_window"]
