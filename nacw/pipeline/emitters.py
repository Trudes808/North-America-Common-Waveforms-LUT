"""The emitters inside the detector's boxes (phase 10W): file mode searches the channels a merged box covers.

At 50 MSps and above a detector column is 49 to 480 kHz wide and the mask closes the gaps between neighbours: two FM
stations 800 kHz apart are one 1.9 MHz box, twelve P25 channels one 1.2 MHz box, a whole PCS downlink (an NR carrier and
three LTE carriers) one 54 MHz box. Stage 1 measures such a box as one signal, no record fits its width, and the ladder
never hands the waveforms' own stages the band they would confirm on. On the 44 recorded wide looks that was the main loss of
labels (docs/dev/reports, phase 10W): with the band handed over, the same stages verified nearly every known emitter.

`find_emitters` closes the gap after the ladder. Where the boxes cover a channel for at least MIN_ON of the analysed time
and no track of its own settled it, the waveforms of the records of that band are run on the channel itself:

  * raster (FM stations, ATSC channels, NOAA): every raster channel that is mostly covered (for ATSC 3.0, whose bootstrap shows 20 dB below the noise, any TV
    channel a box touches, over all of the recording: `_atsc3`); an FM channel also has to be a
    peak of the spectrum, because a strong station's skirts carry its own pilot 200 to 400 kHz away;
  * peaks (P25 of both phases and modulations, DMR, NXDN, System Fusion, D-STAR, APRS, AIS, land-mobile FM voice, FLEX, POCSAG, ACARS, VDL2, air-band voice): narrow peaks of the averaged spectrum inside the boxes;
  * pulses (DME, secondary radar, UAT; `_pulsed`): their fixed channels inside any box, however briefly it lasted;
  * cells (LTE, NR downlinks): LTE's PSS / SSS search on the 100 kHz raster, NR's SSB search on overlapping windows, and an
    NB-IoT anchor beside each LTE carrier found; HD Radio beside each FM station found. On the C-band and 2.5 GHz records an NR
    carrier whose block does not show in the first 0.1 s is searched for by averaging the block over the whole recording (phase 14N).

The thresholds are the waveforms' own and the search over channels is paid for: log10 of the channels tried is added to
every bound, log2 of it taken from every count of integrity bits, before the ladder (pipeline.confidence) reads them.

What it does to labels (`label_from_emitters`):
  * an always-on track that nothing labelled, or that only has a stage-1 candidate, takes the record's label when emitters
    of one record hold at least ENERGY_SHARE of the power in the track's band above the floor, at the level
    those emitters reach together (the best level at which they still hold that share);
  * a box nothing labelled that lies inside the band of an always-on emitter (a station, a cell, a TV channel) is a piece of
    it and takes its label as a candidate estimate ("piece of an emitter"), as the live loop treats a licensed carrier's
    band; so does a box whose power the emitters inside it explain (for a channel that keys on and off, P25,
    DMR or paging, only when the box holds frames of it);
  * nothing at verified or confirmed is changed, and no label is taken away.
Every emitter found, and those the ladder had settled, is a row of lut_emitters.csv and is listed in the annotations of the
boxes over it (nacw:emitters): what a merged box contains, by channel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import registry, stage_engine
from ..core.backend import to_host, xp_of
from ..core.blas import blas_threads
from ..core.capture import SnippetSource
from ..core.channelizer import CHUNK
from ..core.library import shown_as
from ..core.types import Emission, Level, OutOfSpan, StageRow
from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
from ..stage2_verify.waveforms.neptune_r900 import CHANNELS_HZ as NEPTUNE_HZ
from . import limits
from .asks import note
from .confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder

MIN_ON = 0.2                  # a channel is searched where boxes cover it for this fraction of the analysed time
MIN_COVER = 0.6               # ... over at least this fraction of the channel's width
ENERGY_SHARE = 0.5            # emitters of one record holding this share of a box's power above the floor label the box
PIECE_COVER = 0.5             # a box with this much of its width inside an always-on emitter's band is a piece of it
NAME_SHARE = 0.5              # emitters of one record name a box only when their bands cover this much of its width (cover_share; phase 19N)
DRAWN_HZ = 400e3              # a narrow emission is drawn at most this wide, or a detector column: it counts as filling no more
STEP_BINS = 8                 # the widest step the detector draws a narrow emission at (boxes.BOX_QUANTUM_MAX_BINS)
HOW_EMITTER = "emitters"      # a box labelled from the emitters inside it
HOW_PIECE = "piece of an emitter"

RASTER = {"iridium": (1e7 / 240, 1616e6 + 0.5e7 / 240), "fm_broadcast": (200e3, 87.9e6), "atsc_tv": None, "atsc3_tv": None, "noaa_weather_radio": (25e3, 162.4e6)}
PEAKS = ("p25_phase1", "p25_phase1_lsm", "p25_phase2_tdma_outbound", "dmr", "nxdn", "ysf_c4fm", "dstar", "aprs_ax25_1200", "packet_9600_g3ruh", "ais", "lmr_analog_nbfm", "flex", "pocsag", "acars_vhf",
         "vdl2_136975", "air_band_voice",
         "vor", "ils_localizer", "radiosonde_rs41", "radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6")
PEAKS += ("meteor_m_lrpt",)
PEAKS += ("motorola_type2_control", "edacs_control", "iem_ifb_fm_stereo")
RIDERS = ("mdc1200",)          # bursts inside another waveform's transmissions: searched on the narrow peaks too, and what they are found on is searched on (file mode)
AIR_HZ = (118.0e6, 25e3)      # the raster of the air band: a narrow peak there asks for its channel, whatever line in it made the peak (wave 3D)
AIR = ("acars_vhf", "vdl2_136975", "air_band_voice", "vor", "ils_localizer")
PULSED = {"mode_s_adsb_1090": (1090e6,), "ssr_mode_ac_reply_1090": (1090e6,), "ssr_interrogation_1030": (1030e6,), "uat_978": (978e6,), "uat_978_ground_uplink": (978e6,),
          "dme": tuple(float(f) for f in range(962_000_000, 1_213_000_001, 1_000_000))}      # microseconds now and then on fixed channels (_pulsed)
PULSED["landis_gyr_gridstream_900"] = tuple(902.1e6 + 100e3 * k for k in range(259))      # no pulses: frames of 10 to 100 ms on hop channels, each channel seldom (wave 3G)
PULSED["uhf_rfid_gen2_reader_900"] = tuple(902.75e6 + 500e3 * k for k in range(50))       # a reader stays up to 0.4 s on a channel: any box over it will do
PULSED["nordic_esb_2g4_gfsk"] = tuple(2401e6 + 1e6 * k for k in range(82))                # no hopping: a link stays on one channel until it is disturbed (wave 3H)
PULSED["bluetooth_le_ext_adv"] = tuple(2402e6 + 2e6 * k for k in range(40))
PULSED["microwave_oven"] = (2427e6, 2447e6, 2467e6)      # cuts of 24 MHz that overlap: the carrier wanders over a few of them
PULSED["iridium"] = tuple(RASTER["iridium"][1] + RASTER["iridium"][0] * k for k in range(252))      # bursts of 5 to 20 ms, each channel seldom; a row takes any carrier within half a step (Doppler)
PULSED["vhf_dsc_ch70"] = (156.525e6,)          # no pulses: calls of half a second, a few an hour, on one channel
PULSED["cv2x_pc5"] = (5900e6, 5910e6, 5920e6)      # subframes of 1 ms from many senders in channels of 10 MHz, two of which may be one carrier of 20 (burst of 2026-12-27)
PULSED["neptune_r900"] = NEPTUNE_HZ           # one message of 7 ms every 14 s, on another of 50 channels each time
UNBOXED = {"landis_gyr_gridstream_900", "microwave_oven", "neptune_r900"}      # ... and often no box is drawn on one: every channel is searched once the look has any box in the band
PULSED.update({w: tuple(registry.verifier(w).raster_hz) for w in ("dji_ocusync_uplink", "dji_ocusync_link", "dji_droneid_ocusync", "dji_lightbridge_uplink", "dji_lightbridge_link", "wifi_ofdm_5mhz")})      # wave 3J: hops and bursts of a drone's link
UNBOXED |= set(PULSED) & {"dji_ocusync_uplink", "dji_ocusync_link", "dji_droneid_ocusync", "dji_lightbridge_link"}
BURIED = {"gps_l1_ca": (1575.42e6, 12.0), "glonass_l1of": (1601.71875e6, 10.5), "galileo_e1_os": (1575.42e6, 8.0)}      # under the noise: no box is ever theirs, so they are asked for whenever the look holds the channel, and they explain no box (centre, seconds stage 3 can use)
BURIED_SAMPLES = 1 << 30       # ... and at most so many samples are read for stage 3 (2 s at 500 MSps)
PULSED_AT_ONCE = 64           # channels cut in one pass over the recording (2 GB of device memory for a second of them)
ALWAYS = {"fm_broadcast", "hd_radio_fm", "atsc_tv", "atsc3_tv", "noaa_weather_radio", "lte_downlink", "nr_fr1_dl", "nbiot", "sirius_xm", "sirius_xm_terrestrial"}
BAND = {"iridium": 31.5e3, "fm_broadcast": 260e3, "hd_radio_fm": 400e3, "atsc_tv": 6e6, "atsc3_tv": 6e6, "noaa_weather_radio": 16e3, "p25_phase1": 12.5e3, "p25_phase1_lsm": 12.5e3, "dmr": 12.5e3, "nxdn": 12.5e3,
        "ysf_c4fm": 12.5e3, "dstar": 12.5e3, "aprs_ax25_1200": 16e3, "packet_9600_g3ruh": 16e3, "ais": 25e3, "lmr_analog_nbfm": 12.5e3, "mdc1200": 12.5e3, "vhf_dsc_ch70": 16e3,
        "p25_phase2_tdma_outbound": 12.5e3, "flex": 16e3, "pocsag": 16e3, "acars_vhf": 25e3, "vdl2_136975": 25e3, "air_band_voice": 25e3, "vor": 25e3, "ils_localizer": 25e3, "mode_s_adsb_1090": 2.6e6,
        "ssr_mode_ac_reply_1090": 3e6, "ssr_interrogation_1030": 6e6, "uat_978": 1.3e6, "uat_978_ground_uplink": 1.3e6, "dme": 0.5e6, "landis_gyr_gridstream_900": 40e3, "uhf_rfid_gen2_reader_900": 500e3,
        "dji_ocusync_uplink": 1.1e6, "dji_ocusync_link": 18e6, "dji_droneid_ocusync": 9e6, "dji_lightbridge_uplink": 1.2e6, "dji_lightbridge_link": 9.5e6, "wifi_ofdm_5mhz": 4.2e6, "nordic_esb_2g4_gfsk": 2e6, "bluetooth_le_ext_adv": 2e6, "microwave_oven": 20e6, "cv2x_pc5": 9e6, "neptune_r900": 131e3, "lte_downlink": 4.5e6, "nr_fr1_dl": 3.6e6, "nbiot": 180e3,
        "radiosonde_rs41": 12.5e3, "radiosonde_dfm": 12.5e3, "radiosonde_imet4": 12.5e3, "radiosonde_lms6": 17e3, "sirius_xm": 4.5e6, "sirius_xm_terrestrial": 4.0e6, "gps_l1_ca": 2.046e6, "glonass_l1of": 8.3345e6, "galileo_e1_os": 4.092e6}
BAND.update(motorola_type2_control=12.5e3, edacs_control=16e3)
BAND["iem_ifb_fm_stereo"] = 200e3      # (a microphone's tone cannot pay for a search over channels: its own bound is 10^-4.1 at best)
CUT = {"fm_broadcast": 200e3, "hd_radio_fm": 400e3, "atsc_tv": 5.6e6, "atsc3_tv": 5.8e6, "sirius_xm": 1.8e6, "sirius_xm_terrestrial": 1.8e6}      # the box width handed to the stages (else BAND)
BAND["meteor_m_lrpt"] = 124e3   # 115 kHz, and 4 kHz of Doppler shift to either side
FM_PEAK_DB = 0.0              # an FM channel is searched where it is no weaker than both neighbours 200 kHz away
FM_SKIRT_HZ, FM_SKIRT_DB = 401e3, 8.0      # a pilot this close to a station this much stronger may be that station's, in its skirts: the programmes decide
FM_PROGRAMME_S = 1.0          # over this much of the recording (the live loop's last window)
PEAK_DB = 8.0                 # a narrow peak stands this far above its surroundings
NARROW_SPAN = 6e6             # narrow channels this close together are read from one cut of a long recording
MAX_PEAKS = 96                # narrow peaks tried per record, strongest first
LTE_RASTER = 100e3
LTE_EDGE = 0.54e6             # half of LTE's central six resource blocks
LTE_CARRIERS_IN_BOUND = 15    # the carriers lte_downlink's own bound already counts
NR_WINDOW, NR_STEP = 12e6, 4e6      # an SS/PBCH block at 30 kHz is 7.2 MHz wide: windows overlap by more than that
NR_AVERAGED = ("cell_cband_tdd", "cell_2500_tdd")      # the records whose carriers are also searched for by averaging their block (_nr_averaged)
NR_SPAN, NR_CUTS = 32e6, 4          # block centres this close together share one cut of the recording; so many cuts are held at once (0.5 GB each)
HOW_AVERAGED = "search over the whole recording"
HOW_PLAN = "search of the band's fixed channels"      # box or no box (_sdars)
LTE_WIDTHS = (1.08e6, 2.7e6, 4.5e6, 9.0e6, 13.5e6, 18.0e6)      # what 1.4 to 20 MHz carriers occupy
PSD_N, PSD_FRAMES = 1 << 20, 16
SWING_HZ, GUARD_HZ = 200e3, 1.4e6   # the guard between two NR carriers: the piece this wide, in steps of about 200 kHz, whose power changes least (Spectrum.quietest)
NR_MAX = 100e6                      # the widest NR carrier there is below 6 GHz


@dataclass
class Emitter:
    """One emitter of the capture, at a channel of its own."""

    waveform: str
    entry: dict
    fc: float
    f_lo: float
    f_hi: float
    level: Level
    confidence: float
    log10_pfa: float | None
    bits: float
    source: str                                    # "search" (found here) or "track <id>" (the ladder settled it)
    evidence: str = ""
    variant: str = ""
    tried: int = 1                                 # channels searched for this waveform (in the bound and the bits)
    v: object = field(default=None, repr=False)
    d: object = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return shown_as(self.entry, self.waveform, self.variant).split("/")[0]

    @property
    def always(self) -> bool:
        return self.waveform in ALWAYS

    def row(self, capture: str, k: int, tracks: list) -> dict:
        lab = shown_as(self.entry, self.waveform, self.variant)
        inside = [t.tid for t in tracks if min(t.f_hi, self.f_hi) - max(t.f_lo, self.f_lo) >= 0.5 * min(t.bw, self.f_hi - self.f_lo)]
        return {"capture": capture, "part": f"E{k}", "waveform": self.waveform, "entry": self.entry.get("id", ""),
                "estimate": lab if self.level == Level.CONFIRMED else "~" + lab, "level": self.level.name.lower(),
                "confidence": round(self.confidence, 3), "fc_hz": round(self.fc, 1), "f_lo_hz": round(self.f_lo, 1), "f_hi_hz": round(self.f_hi, 1),
                "log10_pfa": round(self.log10_pfa, 1) if self.log10_pfa is not None else "", "integrity_bits": round(self.bits, 1),
                "channels_tried": self.tried, "source": self.source, "tracks": ";".join(map(str, inside[:40])), "verified_by": self.evidence[:300]}


# ------------------------------------------------------------------------------------------------ the averaged spectrum
class Spectrum:
    """Mean power spectrum of the analysed recording (PSD_FRAMES transforms of PSD_N samples spread over it, NumPy on every
    engine, so the channels chosen do not depend on the engine) in bins of about `res` Hz."""

    def __init__(self, capiq, res: float = 1500.0):
        n = min(PSD_N, 1 << int(math.floor(math.log2(max(capiq.n, 1024)))))
        k = max(1, min(PSD_FRAMES, capiq.n // n))
        starts = np.linspace(0, capiq.n - n, k).astype(int)
        acc = np.zeros(n, dtype=np.float64)
        win = np.hanning(n).astype(np.float32)
        c = min(n, 1 << max(0, int(round(math.log2(SWING_HZ / (capiq.rate / n))))))
        steps = []                                            # power of every frame in steps of c bins (a power of two: it divides n)
        for s in starts:
            X = np.fft.fft(capiq.read(int(s), n) * win)
            p = X.real.astype(np.float64) ** 2 + X.imag.astype(np.float64) ** 2
            acc += p
            steps.append(p.reshape(-1, c).mean(axis=1))
        acc = np.fft.fftshift(acc)
        steps = np.maximum(np.fft.fftshift(np.array(steps), axes=1), 1e-30)
        self.swing = 10 * np.log10(steps.max(axis=0) / steps.min(axis=0))      # dB between the strongest and the weakest frame, a step
        self.frames, self.swing_hz, self.lo = k, c * capiq.rate / n, capiq.fc - 0.5 * capiq.rate
        m = max(1, int(round(res / (capiq.rate / n))))
        self.P = acc[: n // m * m].reshape(-1, m).mean(axis=1)
        self.df = capiq.rate / n * m
        self.f0 = capiq.fc - 0.5 * capiq.rate + 0.5 * (self.df - capiq.rate / n)      # centre of the first bin
        self._cum = np.concatenate([[0.0], np.cumsum(self.P)])

    def index(self, f: float) -> int:
        return int(np.clip(round((f - self.f0) / self.df), 0, len(self.P)))

    def power(self, lo: float, hi: float) -> float:
        """Summed power over [lo, hi]."""
        a, b = self.index(lo), self.index(hi)
        return float(self._cum[max(b, a + 1) if a + 1 < len(self._cum) else a] - self._cum[a])

    def mean_db(self, lo: float, hi: float) -> float:
        a, b = self.index(lo), max(self.index(hi), self.index(lo) + 1)
        return 10 * math.log10(max(self.power(lo, hi) / (b - a), 1e-30))

    def floor(self, lo: float, hi: float, margin: float = 1.0) -> float:
        """Power per bin of the quiet part of the band and its surroundings (10th percentile over (1 + 2 margin) widths)."""
        w = (hi - lo) * margin
        a, b = self.index(lo - w), max(self.index(hi + w), self.index(lo - w) + 1)
        return float(np.percentile(self.P[a:b], 10)) if b > a else 0.0

    def share(self, lo: float, hi: float, bands: list[tuple[float, float]]) -> float:
        """The fraction of the power above the floor in [lo, hi] that lies in `bands` (their union)."""
        a, b = self.index(lo), max(self.index(hi), self.index(lo) + 1)
        p = np.maximum(self.P[a:b] - self.floor(lo, hi), 0.0)
        tot = float(p.sum())
        if tot <= 0:
            return 0.0
        m = np.zeros(b - a, dtype=bool)
        for x, y in bands:
            i, j = self.index(max(x, lo)) - a, self.index(min(y, hi)) - a
            if y > lo and x < hi:
                m[max(i, 0): max(j, i + 1)] = True
        return float(p[m].sum()) / tot

    def extent(self, fc: float, half_min: float, half_max: float, drop_db: float = 6.0, gap_hz: float = 150e3) -> tuple[float, float]:
        """The edges of the flat block around fc: outwards from fc +- half_min until the power stays drop_db below the
        block's median for gap_hz (the guard band between two carriers), at most half_max."""
        ref = float(np.median(self.P[self.index(fc - half_min): max(self.index(fc + half_min), self.index(fc - half_min) + 1)]))
        lim, need = ref * 10 ** (-drop_db / 10), max(1, int(gap_hz / self.df))
        out = []
        for sgn in (-1, 1):
            i, run = self.index(fc + sgn * half_min), 0
            stop = self.index(fc + sgn * half_max)
            while 0 <= i < len(self.P) and i != stop:
                run = run + 1 if self.P[i] < lim else 0
                if run >= need:
                    i -= sgn * run
                    break
                i += sgn
            out.append(self.f0 + min(max(i, 0), len(self.P) - 1) * self.df)
        return out[0], out[1]

    def quietest(self, lo: float, hi: float, width: float = GUARD_HZ) -> float:
        """The centre of the piece of [lo, hi], `width` wide, whose power changes least from frame to frame (the median of its steps, so that a
        steady or a keyed line in it does not count): the guard band between two carriers that send in bursts."""
        a, b = math.ceil((lo - self.lo) / self.swing_hz), math.floor((hi - self.lo) / self.swing_hz)
        a, b = max(a, 0), min(b, len(self.swing))
        k = max(1, int(round(width / self.swing_hz)))
        if b - a <= k or self.frames < 4:                     # no room to choose, or too few frames to tell a change
            return 0.5 * (lo + hi)
        v = np.median(np.lib.stride_tricks.sliding_window_view(self.swing[a:b], k), axis=1)
        return self.lo + (a + int(v.argmin()) + 0.5 * k) * self.swing_hz


# ------------------------------------------------------------------------------------------------ where to look
class Cover:
    """How much of the analysed time detector boxes cover each detector column."""

    def __init__(self, tracks: list, capiq, observed_s: float, min_on: float = MIN_ON):
        regs = [r for t in tracks for r in t.regions]
        self.df = min((float(r.bin_hz) for r in regs), default=capiq.rate / 1024)
        self.lo = capiq.fc - 0.5 * capiq.rate
        n = int(math.ceil(capiq.rate / self.df)) + 1
        d = np.zeros(n + 1)
        for r in regs:
            a = int(np.clip(round((r.f_lo - self.lo) / self.df), 0, n))
            b = int(np.clip(round((r.f_hi - self.lo) / self.df), a + 1 if a < n else a, n))
            d[a] += r.dur
            d[b] -= r.dur
        self.on = np.cumsum(d)[:-1] / max(observed_s, 1e-9) >= min_on

    def fraction(self, lo: float, hi: float) -> float:
        """The part of [lo, hi] in columns that are on (a channel narrower than a column takes its column's state)."""
        a, b = (lo - self.lo) / self.df, (hi - self.lo) / self.df
        i0, i1 = int(math.floor(a)), int(math.ceil(b))
        tot = 0.0
        for i in range(max(i0, 0), min(i1, len(self.on))):
            if self.on[i]:
                tot += min(b, i + 1) - max(a, i)
        return tot / max(b - a, 1e-9)

    def runs(self) -> list[tuple[float, float]]:
        x = np.flatnonzero(np.diff(np.concatenate([[0], self.on.astype(np.int8), [0]])))
        return [(self.lo + a * self.df, self.lo + b * self.df) for a, b in zip(x[::2], x[1::2])]


def _beyond(runs, old) -> list[tuple[float, float]]:
    """The parts of the bands `runs` that lie outside the bands `old`."""
    out = []
    for a, b in runs:
        for lo, hi in old:
            if hi <= a or lo >= b:
                continue
            if lo > a:
                out.append((a, lo))
            a = max(a, hi)
        if b > a:
            out.append((a, b))
    return out


def _inside(runs, bands) -> list[tuple[float, float]]:
    return [(max(a, lo), min(b, hi)) for a, b in runs for lo, hi in bands if min(b, hi) > max(a, lo)]


# ------------------------------------------------------------------------------------------------ what the ladder settled
def ladder_emitters(tracks: list, rows: list[dict], entries: dict) -> list[Emitter]:
    """The always-on emitters the ladder verified or confirmed on a track, each at its own channel."""
    out: list[Emitter] = []
    for t, r in zip(tracks, rows):
        cl = r.get("_class")
        if cl is None or cl.level < Level.VERIFIED or r.get("temporal") == "bursty":
            continue
        found = [(cl.waveform_id, cl.level)] + [(w, Level(lv)) for w, lv, _ in cl.coexist if lv >= Level.VERIFIED]
        for w, lv in found:
            if w not in ALWAYS:
                continue
            v = next((x for x in reversed(cl.verify) if x.waveform_id == w and x.verified), None)
            d = next((x for x in reversed(cl.demod) if x.waveform_id == w), None)
            if v is None:                                     # verified on a part of its evidence only: the search places it
                continue
            m = v.measurements or {}
            chans = [(float(c["fc_hz"]), c.get("log10_pfa")) for c in m.get("channels") or [] if isinstance(c, dict) and c.get("fc_hz")]
            if w == "nbiot" and v.events:      # the anchor's own place, not the centre of the cut
                chans = [(v.events[0].fc, v.log10_pfa)]
            if not chans:
                fc = m.get("ssb_centre_hz") or (v.handoff or {}).get("fc_hz") or t.fc
                chans = [(float(fc), v.log10_pfa)]
            for fc, lp in chans:
                if any(e.waveform == w and abs(e.fc - fc) < 50e3 for e in out):
                    continue
                e = Emitter(w, entries.get(cl.entry_id, {"id": cl.entry_id, "label": cl.label}), fc, fc - 0.5 * BAND[w], fc + 0.5 * BAND[w],
                            lv, r.get("confidence") or 0.0, lp, cl.integrity_bits if w == cl.waveform_id else 0.0, f"track {t.tid}",
                            v.evidence, v=v, d=d)
                out.append(e)
    return out


# ------------------------------------------------------------------------------------------------ the search
def band_of(w: str) -> float:
    """The width an emitter of this waveform is drawn with: BAND's, else what its verifier states (its extent, the band of its events, its cut)."""
    if w in BAND:
        return BAND[w]
    ver = registry.verifier(w)
    ex = getattr(ver, "extent", None)
    return float(getattr(ex, "band_hz", 0.0) or getattr(ver, "occupied_hz", 0.0) or getattr(ver, "bandwidth_hz", 0.0) or 1.0)


def _judge(w: str, v, d, tried: float, entry: dict, fc: float, source: str = "search") -> Emitter | None:
    """An emitter from one channel's results with the search over `tried` channels paid for; None below verified."""
    if v is None or not v.verified or v.log10_pfa is None:
        return None
    lp = min(0.0, float(v.log10_pfa) + math.log10(max(tried, 1.0)))
    if lp > VERIFY_MAX_LOG10_PFA:
        return None
    v2 = replace(v, log10_pfa=lp)
    d2 = replace(d, integrity_bits=max(0.0, d.integrity_bits - math.log2(max(tried, 1.0)))) if d is not None else None
    level, conf, _ = ladder(0.0, v2, d2)
    if level < Level.VERIFIED:
        return None
    half = 0.5 * band_of(w)
    return Emitter(w, entry, fc, fc - half, fc + half, level, conf, lp, d2.integrity_bits if d2 is not None else 0.0, source,
                   v.evidence, d.variant if d is not None and (d.ok or getattr(registry.demodulator(w), "names_variant", False)) else "", int(max(tried, 1)), v, d)


def _run(w: str, capiq, centres: list[float], entry: dict, sources: dict | None = None, cuts: dict | None = None, tried: int = 0) -> list[Emitter]:
    """The waveform's two stages on each channel (batched as the grouped ladder batches), judged with len(centres) tried (or `tried`, when the channels come in parts).
    `sources`: where a centre's channel is cut from (_narrow_sources), else the capture. `cuts`: what earlier waveforms cut at the same centres of the same sources
    ({(source, centre): {Emission.cut_key: cut}}; wave 3E): the waveforms that ask for the same band get the same samples without another transform of the source."""
    from .grouped import run_stages_many
    if not centres:
        return []
    cut = CUT.get(w, BAND[w])
    ems = [Emission(source=(sources or {}).get(f, capiq), f_lo=f - 0.5 * cut, f_hi=f + 0.5 * cut) for f in centres]
    if cuts is not None:
        for e in ems:
            e.cache.update(cuts.get((id(e.source), e.fc), {}))
    out = []
    results = run_stages_many(w, ems)
    if cuts is not None:
        for e in ems:
            cuts.setdefault((id(e.source), e.fc), {}).update({k: c for k, c in e.cache.items() if isinstance(k, tuple) and k[0] == "extract"})
    for f, (v, d) in zip(centres, results):
        e = _judge(w, v, d, tried or len(centres), entry, f)
        if e is not None:
            out.append(e)
    return out


def _narrow_sources(capiq, centres: list[float], kept: dict | None = None) -> dict[float, object]:
    """{centre: the source its narrow channel is cut from}. A look past CaptureIQ's max_samples is analysed only in part
    (0.137 s of a second at 491.52 MSps), less than a trunked or paging channel needs to pay for the search; its narrow
    channels are read over the whole recording: the few MHz around them cut in ONE pass (Channelizer.extract_many) and kept
    in memory (SnippetSource, the recording's own time). `kept` {(first, last centre): source}: groups an earlier waveform read, which are not read again."""
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    if long is capiq or not centres:
        return {f: capiq for f in centres}
    groups: list[list[float]] = []
    for f in sorted(centres):
        if groups and f - groups[-1][0] <= NARROW_SPAN:
            groups[-1].append(f)
        else:
            groups.append([f])
    ch = long.channelizer(None if long.backend in ("numpy", "cupy") else np)
    kept = {} if kept is None else kept
    new = [g for g in groups if (g[0], g[-1]) not in kept]
    for g, (y, fs, _) in zip(new, ch.extract_many([(0.5 * (g[0] + g[-1]), g[-1] - g[0] + 0.4e6, 1.5) for g in new]) if new else []):
        kept[g[0], g[-1]] = SnippetSource(to_host(y), fs, long.fc + round((0.5 * (g[0] + g[-1]) - long.fc) / long.rate * CHUNK) * long.rate / CHUNK)
    return {f: kept[g[0], g[-1]] for g in groups for f in g}


def fm_peak(sp, f: float, slack_db: float = 0.0) -> bool:
    """An FM channel is searched where it is no weaker than the channels 200 kHz away. A neighbour that is only the slope of a station
    another 200 kHz on, FM_SKIRT_DB stronger than this channel, does not count: 95.9 MHz lies below 95.7, which is 95.5's slope.
    `slack_db`: how much stronger a neighbour may be (NAMED_SLACK_DB for a channel the detector named)."""
    step = RASTER["fm_broadcast"][0]
    at = lambda x: sp.mean_db(x - 50e3, x + 50e3)                                                      # noqa: E731
    p = at(f)
    return all(p >= at(f + s * step) + FM_PEAK_DB - slack_db or (at(f + s * step) < at(f + 2 * s * step) and at(f + 2 * s * step) >= p + FM_SKIRT_DB) for s in (-1, 1))


def _pulsed(capiq, tracks: list, by_wave: dict, pool) -> list[Emitter]:
    """The waveforms that send pulses or packets of microseconds on fixed channels (PULSED; wave 3D). They are on for a thousandth of the time and less, so no channel of theirs
    is ever "covered" (MIN_ON), and at 100 MSps and above the box drawn over them is as wide as whatever shares its frame. Every channel inside any box is searched, over the
    whole recording; the channels searched are paid for."""
    regs = [(r.f_lo, r.f_hi) for t in tracks for r in t.regions]
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    device = stage_engine.current_engine() == "device"
    out: list[Emitter] = []
    for w, channels in PULSED.items():
        if w not in by_wave:
            continue
        ver, dem = registry.verifier(w), registry.demodulator(w)
        cs = [f for f in channels if abs(f - capiq.fc) + 0.5 * ver.bandwidth_hz <= 0.49 * capiq.rate
              and (any(a <= f <= b for a, b in regs) or w in UNBOXED and any(a < channels[-1] and b > channels[0] for a, b in regs))]
        if w == "microwave_oven" and not cs and ver.bandwidth_hz <= 0.98 * capiq.rate and any(a < channels[-1] and b > channels[0] for a, b in regs):
            cs = [capiq.fc]                                   # it has no channels: a look too narrow for one of the three cuts is searched whole
        at_once, n_all, mine = int(getattr(ver, "channels_at_once", PULSED_AT_ONCE)), len(cs), []
        named, cs = cs, _answering(ver, long, cs, at_once, device)
        note(w, long, [f for f in named if f not in cs], ver.occupied_hz or ver.bandwidth_hz)      # asked in short pieces, silent in all: the comb does not read them whole
        for i in range(0, len(cs), at_once):
            here = cs[i: i + at_once]
            with blas_threads(1), stage_engine.stage_scope():
                cuts = long.channelizer(None if long.backend in ("numpy", "cupy") else np).extract_many([(f, ver.bandwidth_hz, ver.oversample) for f in here])
                ys = [c[0] if device else to_host(c[0]) for c in cuts]
                fs = cuts[0][1]
                vs = ver.run_rows(ys, fs, [StageRow(None, f, float(c[2] or 0.0), len(y)) for f, c, y in zip(here, cuts, ys)])
                note(w, long, here, ver.occupied_hz or ver.bandwidth_hz)
                for f, c, y, v in zip(here, cuts, ys, vs):
                    v.attempted = True
                    v.handoff.setdefault("fc_hz", f)
                    v.handoff.setdefault("fs_hz", fs)
                    ver.place(v, f, float(c[2] or 0.0), len(y), fs)
                    d = None
                    if v.verified:                            # the same cut: these demodulators ask for the verifier's band and rate
                        d = dem.run_rows([y], fs, [StageRow(None, f, float(c[2] or 0.0), len(y), ver=v)])[0]
                        d.attempted = True
                        d.fields.setdefault("fc_hz", f)
                        dem.place(d, f, float(c[2] or 0.0), len(y), fs)
                    for k in [k for k in v.handoff if k.startswith("_")]:
                        del v.handoff[k]
                    e = _judge(w, v, d, n_all, next((x for x in by_wave[w] if any(lo - 1e6 <= f <= hi + 1e6 for lo, hi in x["freq_ranges_hz"])), by_wave[w][0]), f)
                    if e is not None and w == "iridium":      # drawn at its bursts' own carrier, up to half a step from the channel (Doppler)
                        e.fc = float(np.median([x.fc for x in v.events]))
                        e.f_lo, e.f_hi = e.fc - 0.5 * BAND[w], e.fc + 0.5 * BAND[w]
                    if e is not None:
                        mine.append(e)
                del cuts, ys, vs
        for e in _apart(mine, float(getattr(ver, "same_within_hz", 0.0))):
            out.append(e)
            if pool is not None:
                pool.add(w, e.entry, e.v, e.d, "ladder", looks=n_all)
        if w in UNBOXED and hasattr(dem, "frames_together"):
            _hops_together(w, [e for e in out if e.waveform == w])
    return out


def _apart(found: list[Emitter], near: float) -> list[Emitter]:
    """The finds of one waveform without those less than `near` Hz (Verifier.same_within_hz) from a better one: a wide signal answers on neighbouring channels of its raster
    too. Better is the higher level, and of one level the better bound."""
    out: list[Emitter] = []
    for e in found if not near else sorted(found, key=lambda e: (-int(e.level), e.log10_pfa)):
        if not near or all(abs(k.fc - e.fc) >= near for k in out):
            out.append(e)
    return out


def _answering(ver, long, cs: list[float], at_once: int, device: bool) -> list[float]:
    """The channels worth reading whole: all of them, or, for a waveform that names `probes` (count, seconds), those on which it verifies in one of that many short pieces spread over the recording."""
    n, sec = getattr(ver, "probes", (0, 0.0))
    if not n or not cs or long.duration <= 2 * n * sec:
        return cs
    out = []
    for i in range(0, len(cs), at_once):
        here = cs[i: i + at_once]
        with blas_threads(1), stage_engine.stage_scope():
            ask = [(f, ver.bandwidth_hz, ver.oversample, t, t + sec) for f in here for t in ((long.duration - sec) * k / (n - 1) for k in range(n))]
            cuts = long.channelizer(None if long.backend in ("numpy", "cupy") else np).extract_many(ask)
            ys = [c[0] if device else to_host(c[0]) for c in cuts]
            vs = ver.run_rows(ys, cuts[0][1], [StageRow(None, a[0], float(c[2] or 0.0), len(y)) for a, c, y in zip(ask, cuts, ys)])
            out += [f for f in here if any(v.verified for a, v in zip(ask, vs) if a[0] == f)]
    return out


def _buried(capiq, library: dict) -> list[Emitter]:
    """The waveforms of BURIED on their own channel, wherever the look is tuned as long as it holds it. The verifier reads the first `search_s` of the recording; what it finds is read on
    for as long as stage 3 has use for."""
    out = []
    for w, (f, most_s) in BURIED.items():
        ver, dem = registry.verifier(w), registry.demodulator(w)
        entry = next((e for e in library["entries"] if w in (e.get("waveforms") or [])), None)
        if entry is None or abs(f - capiq.fc) + 0.5 * ver.bandwidth_hz > 0.49 * capiq.rate:
            continue
        long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
        dur, device = long.n / long.rate, stage_engine.current_engine() == "device"
        if dur < ver.min_duration_s:
            continue
        with blas_threads(1), stage_engine.stage_scope():
            ch = long.channelizer(None if long.backend in ("numpy", "cupy") else np)

            def ask(stage, seconds, v=None):
                y, fs, t = ch.extract_many([(f, ver.bandwidth_hz, ver.oversample, 0.0, min(dur, seconds))])[0]
                note(w, long, [f], ver.occupied_hz or ver.bandwidth_hz)
                y = y if device else to_host(y)
                r = stage.run_rows([y], fs, [StageRow(None, f, float(t or 0.0), len(y), ver=v)])[0]
                r.attempted = True
                if v is None:
                    r.handoff.update(fc_hz=f, fs_hz=fs)
                else:
                    r.fields.setdefault("fc_hz", f)
                return stage.place(r, f, float(t or 0.0), len(y), fs)
            v = ask(ver, ver.search_s)
            d = ask(dem, max(ver.search_s, min(most_s, BURIED_SAMPLES / long.rate)), v) if v.verified else None
        e = _judge(w, v, d, 1, entry, f)
        if e is not None:
            out.append(e)
    return out


def _hops_together(w: str, hops: list[Emitter]) -> None:
    """A hopper seldom sends twice on a channel, and one frame may not be enough for "confirmed": the checks of all the channels it verified on are judged together (the
    demodulator's `frames_together`: frames of different content that agree on what they share), the channels searched paid for once, and the channels whose frames took part
    have that many bits."""
    bits, part = registry.demodulator(w).frames_together([e.d.events if e.d is not None else [] for e in hops])
    bits -= math.log2(max([e.tried for e in hops], default=1))
    for e, on in zip(hops, part):
        if on and bits > e.bits:
            level, conf, _ = ladder(0.0, replace(e.v, log10_pfa=e.log10_pfa), replace(e.d, integrity_bits=bits, ok=bits >= CONFIRM_MIN_INTEGRITY_BITS))
            if level > e.level:
                e.level, e.confidence, e.bits = level, conf, bits


def _fm_centres(sp: Spectrum, cover: Cover, bands, known: list[Emitter]) -> list[float]:
    step, off = RASTER["fm_broadcast"]
    out = []
    for lo, hi in bands:
        for k in range(math.ceil((lo - off) / step), math.floor((hi - off) / step) + 1):
            f = off + k * step
            if any(e.waveform == "fm_broadcast" and abs(e.fc - f) < 0.5 * step for e in known) or cover.fraction(f - 75e3, f + 75e3) < MIN_COVER:
                continue
            if fm_peak(sp, f):
                out.append(f)
    return out


def _fm_own(capiq, fm: list[Emitter], level: dict[float, float]) -> list[Emitter]:
    """The finds that are stations of their own (as the live loop judges them, LiveEmitters._fm_distinct). Stations are never one channel apart: of two such finds
    the stronger pilot stands. A find within FM_SKIRT_HZ of a station FM_SKIRT_DB stronger (`level`: dB of every station by its frequency) is that
    station in its skirt when it carries its programme over the first second (fm_programme). A recording shorter than the live loop's last window must say so more clearly."""
    from .fm_programme import programme_correlation, verdict
    step = RASTER["fm_broadcast"][0]
    snr = lambda e: float((e.v.measurements or {}).get("pilot_snr_db") or 0.0) if e.v is not None else 0.0                          # noqa: E731
    new = {e.fc for e in fm}
    fm = [e for e in fm if not any(0 < abs(f - e.fc) < 1.5 * step for f in level if f not in new)
          and not any(0 < abs(o.fc - e.fc) < 1.5 * step and snr(o) > snr(e) for o in fm)]
    ask = {e.fc: [f for f in level if 0 < abs(f - e.fc) <= FM_SKIRT_HZ and level[f] >= level[e.fc] + FM_SKIRT_DB] for e in fm}
    fcs = sorted({f for fc, strong in ask.items() if strong for f in (fc, *strong)})
    if not fcs:
        return fm
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    T = min(FM_PROGRAMME_S, long.duration)
    cut = long.channelizer(None if long.backend in ("numpy", "cupy") else np).extract_many([(f, CUT["fm_broadcast"], 1.6, 0.0, T) for f in fcs])
    X = [c[0] for c in cut]
    pairs = [(fc, f) for fc, strong in ask.items() for f in strong]
    says: dict[float, set] = {}
    for (fc, _), c in zip(pairs, programme_correlation(xp_of(X[0]).stack(X), cut[0][1], [(fcs.index(a), fcs.index(b)) for a, b in pairs])):
        says.setdefault(fc, set()).add(verdict(c, T, T >= 0.99 * FM_PROGRAMME_S))
    return [e for e in fm if says.get(e.fc, {"own"}) == {"own"}]


def narrow_peaks(sp: Spectrum, cover: Cover, bands, width: float = 12.5e3) -> list[float]:
    """Centres of narrow emissions inside the covered columns: local maxima of the spectrum smoothed to 0.6 channels,
    PEAK_DB above the 20th percentile of the 1 MHz around, at their power centroid, strongest first."""
    n = max(1, int(round(0.6 * width / sp.df)))
    out = []
    for lo, hi in bands:
        a, b = sp.index(lo - 0.5e6), sp.index(hi + 0.5e6)
        P = np.convolve(sp.P[a:b], np.ones(n) / n, mode="same")
        half = max(1, int(round(0.5 * width / sp.df)))
        for lo1, hi1 in _inside(cover.runs(), [(lo, hi)]):
            for i in range(max(sp.index(lo1) - a, half), min(sp.index(hi1) - a, len(P) - half)):
                w = P[i - half: i + half + 1]
                if P[i] < w.max() or P[i] <= 0:
                    continue
                r = max(1, int(0.5e6 / sp.df))
                ref = float(np.percentile(P[max(0, i - r): i + r], 20))
                if ref > 0 and P[i] >= ref * 10 ** (PEAK_DB / 10):
                    j = np.arange(a + i - half, a + i + half + 1)
                    q = np.maximum(sp.P[j] - ref, 0.0)
                    out.append((float(P[i] / ref), sp.f0 + float((j * q).sum() / max(q.sum(), 1e-30)) * sp.df))
    kept: list[float] = []
    for _, f in sorted(out, reverse=True):
        if all(abs(f - g) >= 0.5 * width for g in kept):
            kept.append(f)
    return kept[:MAX_PEAKS]


def _lte(capiq, bands, entry_of, known: list[Emitter], sp: Spectrum) -> list[Emitter]:
    """LTE carriers on the 100 kHz raster of the bands, except where one is known. A verified raster point is the best of
    its neighbourhood; its stage 3 reads the MIB."""
    ver, dem = registry.verifier("lte_downlink"), registry.demodulator("lte_downlink")
    grid = sorted({k * LTE_RASTER for lo, hi in bands for k in range(math.ceil((lo + LTE_EDGE) / LTE_RASTER), math.floor((hi - LTE_EDGE) / LTE_RASTER) + 1)
                   if not any(e.waveform == "lte_downlink" and abs(e.fc - k * LTE_RASTER) < 1.4e6 for e in known)})
    hits = []
    device = stage_engine.current_engine() == "device"
    for i in range(0, len(grid), 48):
        fcs = grid[i: i + 48]
        with blas_threads(1), stage_engine.stage_scope():
            if device:
                cut = capiq.channelizer().extract_many([(f, ver.bandwidth_hz, ver.oversample, 0.0, 0.105) for f in fcs])
                rs = ver.run_rows([c[0] for c in cut], cut[0][1], [StageRow(None, f, 0.0, len(c[0])) for f, c in zip(fcs, cut)])
            else:
                rs = []
                for f in fcs:
                    y, fs, _ = capiq.extract(f, ver.bandwidth_hz, ver.oversample, 0.0, 0.105)
                    rs.append(ver.verify_iq(y, fs, f))
        hits += [(f, r) for f, r in zip(fcs, rs) if r.verified]
    out: list[Emitter] = []
    for f, r in sorted(hits, key=lambda x: x[1].log10_pfa):
        if any(abs(e.fc - f) < 1.4e6 for e in out):
            continue
        em = Emission(source=capiq, f_lo=f - LTE_EDGE, f_hi=f + LTE_EDGE)
        with blas_threads(1), stage_engine.stage_scope():
            iq, fs, _ = em.extract_cached(f, ver.bandwidth_hz, ver.oversample)
            v = ver.verify_iq(iq, fs, f)
            v.handoff.update(fc_hz=f, fs_hz=fs)
            d = dem.demod(em, v) if v.verified else None
        for k in [k for k in v.handoff if k.startswith("_")]:
            del v.handoff[k]
        e = _judge("lte_downlink", v, d, len(grid) / LTE_CARRIERS_IN_BOUND, entry_of(f), f)
        if e is not None:
            out.append(e)
    return out


def _resource_blocks(e: Emitter) -> int | None:
    """The carrier width its MIB states (in resource blocks), when stage 3 read one."""
    if e.d is None:
        return None
    rb = next((ev.identity["dl_bandwidth_rb"] for ev in e.d.events or [] if (ev.identity or {}).get("dl_bandwidth_rb")), None)
    return rb or ((e.d.fields or {}).get("dl_bandwidth_rb") if e.d.ok else None)


def _lte_band(e: Emitter, sp: Spectrum) -> None:
    rb = _resource_blocks(e)
    if rb:
        w = 180e3 * int(rb)
    else:                                                 # no MIB: the widest standard carrier the block around it holds,
        lo, hi = sp.extent(e.fc, LTE_EDGE, 9.1e6)         # symmetric about the centre as every LTE carrier is
        w = max([x for x in LTE_WIDTHS if x <= 2.2 * min(e.fc - lo, hi - e.fc)] or [LTE_WIDTHS[0]])
    e.f_lo, e.f_hi = e.fc - 0.5 * w, e.fc + 0.5 * w


def _lte_apart(cells: list[Emitter]) -> None:
    """LTE carriers do not overlap: one whose MIB was not read, and whose width came from the spectrum (`_lte_band`), is no wider than its
    neighbours leave room for (731.5 MHz, 5 MHz wide, ran into the 739 MHz carrier that follows without a gap: 728 to 740.5 MHz)."""
    for e in cells:
        if _resource_blocks(e):
            continue
        room = min((abs(o.fc - e.fc) - (0.5 * (o.f_hi - o.f_lo) if _resource_blocks(o) else LTE_EDGE) for o in cells if o is not e and abs(o.fc - e.fc) > 1e5),
                   default=math.inf)
        w = max([x for x in LTE_WIDTHS if x <= min(e.f_hi - e.f_lo, 2 * room) + 1e3] or [LTE_WIDTHS[0]])
        e.f_lo, e.f_hi = e.fc - 0.5 * w, e.fc + 0.5 * w


def _nr_scs(e: Emitter) -> float:
    return float((e.v.measurements or {}).get("scs_hz", 15e3)) if e.v is not None else 15e3


def _nr_reach(e: Emitter) -> float:
    """How far to each side of its block an NR carrier is followed in the spectrum: half of the widest there is at its spacing."""
    return 25e6 if _nr_scs(e) < 20e3 else 50e6


def _nr_apart(cells: list[Emitter], sp: Spectrum) -> None:
    """NR carriers do not overlap (phase 17A). `Spectrum.extent` ends a carrier where the averaged power falls 6 dB; a TDD carrier that sends now
    and then stands 1 to 4 dB above the noise in the average, so nothing ever falls by 6 dB and it reached 50 MHz to both sides of its block, over
    its neighbours (3809.28 MHz: 3759 to 3859 MHz, where 3800 to 3840 MHz is right). Between two blocks the carriers meet in the guard band: the
    piece whose power changes least from frame to frame. Each ends there; one that was only cut off by the search's reach is drawn up to it."""
    half = {id(e): 120 * _nr_scs(e) for e in cells}
    low, high = ({id(e) for e in cells if sgn * (end(e) - e.fc) >= _nr_reach(e) - 2 * sp.df} for sgn, end in ((-1, lambda e: e.f_lo), (1, lambda e: e.f_hi)))
    for e in cells:
        _clip_to_band(e)
    places: list[list[Emitter]] = []                          # one carrier may be listed twice: found by the search and settled by a track
    for e in sorted(cells, key=lambda e: e.fc):
        if places and e.fc - places[-1][0].fc < 1e6:
            places[-1].append(e)
        else:
            places.append([e])
    for a, b in zip(places, places[1:]):
        if max(e.f_hi for e in a) <= min(e.f_lo for e in b):
            continue
        g = sp.quietest(max(e.fc + half[id(e)] for e in a), min(e.fc - half[id(e)] for e in b))
        for e in a:
            e.f_hi = min(g, max(e.f_lo + NR_MAX, e.fc + half[id(e)])) if id(e) in high else min(e.f_hi, g)
        for e in b:
            e.f_lo = g if id(e) in low else max(e.f_lo, g)
    for e in cells:                                           # drawn down to a guard before its upper end was known
        e.f_lo = max(e.f_lo, min(e.f_hi - NR_MAX, e.fc - half[id(e)]))


def _clip_to_band(e: Emitter) -> None:
    """A carrier measured from the spectrum ends at its record's band: a neighbouring service may follow without a gap."""
    for lo, hi in e.entry.get("freq_ranges_hz", []):
        if lo <= e.fc <= hi:
            e.f_lo, e.f_hi = max(e.f_lo, lo), min(e.f_hi, hi)
            return


def _nr(capiq, bands, entry_of, known: list[Emitter]) -> list[Emitter]:
    """NR carriers by their SSB: windows of NR_WINDOW every NR_STEP over the bands."""
    from .grouped import run_stages_many
    ems = []
    for lo, hi in bands:
        f = lo
        while f < hi - 4e6 or f == lo:
            ems.append(Emission(source=capiq, f_lo=f, f_hi=min(f + NR_WINDOW, max(hi, f + 4e6))))
            f += NR_STEP
    cap_lo, cap_hi = capiq.fc - 0.5 * capiq.rate, capiq.fc + 0.5 * capiq.rate
    ems = [e for e in ems if e.f_lo >= cap_lo and e.f_hi <= cap_hi]
    out: list[Emitter] = []
    for em, (v, d) in zip(ems, run_stages_many("nr_fr1_dl", ems) if ems else []):
        if v is None or not v.verified:
            continue
        fc = float(v.measurements["ssb_centre_hz"])
        e = _judge("nr_fr1_dl", v, d, len(ems), entry_of(fc), fc)
        if e is None or any(abs(k.fc - fc) < 1e6 and k.waveform == "nr_fr1_dl" and k.level >= e.level for k in known + out):
            continue
        out = [k for k in out if abs(k.fc - fc) >= 1e6] + [e]
    return out


def _nr_averaged(capiq, bands, entry_of, known: list[Emitter]) -> list[Emitter]:
    """NR carriers by their SS/PBCH block averaged over the whole recording (core.nr.accumulate; at most 1.3 s of it): every raster position of the bands whose block does
    not overlap that of a carrier already found. All positions are paid for. Verified at most: there is no decode."""
    from ..core.nr import accumulate as A
    from ..core.nr.ssb import SSB_SC
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    if not bands or not hasattr(long, "channelizer") or long.duration < A.MIN_SECONDS:
        return []
    block = SSB_SC * A.SCS
    centres = sorted({f for lo, hi in bands for f in A.band_centres(lo, hi) if abs(f - long.fc) + 0.5 * A.FS <= 0.5 * long.rate
                      and not any(k.waveform == "nr_fr1_dl" and abs(k.fc - f) < block for k in known)})
    groups: list[list[float]] = []
    for f in centres:
        if groups and f - groups[-1][0] <= NR_SPAN:
            groups[-1].append(f)
        else:
            groups.append([f])
    ver, device = registry.verifier("nr_fr1_dl"), stage_engine.current_engine() == "device"
    ch = long.channelizer(None if long.backend in ("numpy", "cupy") else np)
    out: list[Emitter] = []
    for i in range(0, len(groups), NR_CUTS):
        here = groups[i: i + NR_CUTS]
        with blas_threads(1), stage_engine.stage_scope():
            cuts = ch.extract_many([(0.5 * (g[0] + g[-1]), g[-1] - g[0] + A.FS, 1.0, 0.0, A.MAX_SECONDS) for g in here])
            for g in here:
                y, fs, t0 = cuts.pop(0)
                fc = long.fc + round((0.5 * (g[0] + g[-1]) - long.fc) / long.rate * CHUNK) * long.rate / CHUNK            # where the cut really lies
                for f, v in zip(g, ver.verify_band(y if device else to_host(y), fs, fc, g, float(t0 or 0.0))):
                    e = _judge("nr_fr1_dl", v, None, len(centres), entry_of(f), f, HOW_AVERAGED)
                    if e is not None:
                        out.append(e)
                del y
    kept: list[Emitter] = []
    for e in sorted(out, key=lambda e: e.log10_pfa):
        if all(abs(e.fc - k.fc) >= block for k in kept):
            kept.append(e)
    return kept


def _nbiot(capiq, lte: list[Emitter]) -> list[Emitter]:
    out = []
    for c in lte:
        with blas_threads(1), stage_engine.stage_scope():
            em = Emission(source=capiq, f_lo=min(c.f_lo, c.fc - 5e6), f_hi=max(c.f_hi, c.fc + 5e6))
            try:
                v = registry.verifier("nbiot").verify(em)
            except OutOfSpan:
                continue
            d = registry.demodulator("nbiot").demod(em, v) if v.verified else None
        if v.verified and v.events:
            fc = 0.5 * (v.events[0].f_lo + v.events[0].f_hi)
            e = _judge("nbiot", v, d, len(lte), c.entry, fc)
            if e is not None and all(abs(e.fc - k.fc) > 90e3 for k in out):
                out.append(e)
    return out


ATSC3_AT_ONCE = 8             # TV channels cut from the whole recording in one pass (60 to 100 MB each)


def _atsc3(capiq, tracks: list, entry_of, known: list[Emitter]) -> list[Emitter]:
    """ATSC 3.0 on every TV channel a detector box touches and no television station holds, over all of the recording (a frame lasts up to 5 s): wave 3F."""
    from ..stage2_verify.waveforms.atsc_tv import CHANNEL_CENTRES_HZ
    cs = [f for f in CHANNEL_CENTRES_HZ if abs(f - capiq.fc) + 3e6 <= 0.5 * capiq.rate and any(min(t.f_hi, f + 2.8e6) > max(t.f_lo, f - 2.8e6) for t in tracks)
          and not any(e.waveform in ("atsc_tv", "atsc3_tv") and abs(e.fc - f) < 1e6 for e in known)]
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    out = []
    for i in range(0, len(cs), ATSC3_AT_ONCE):
        here = cs[i: i + ATSC3_AT_ONCE]
        out += _run("atsc3_tv", long, here, {}, tried=len(cs))
    for e in out:
        e.entry = entry_of(e.fc)
    return out


def _sdars(capiq, entries: dict, known: list[Emitter]) -> list[Emitter]:
    """Satellite radio on every channel of its plan the capture covers, box or no box: its repeaters show 15 dB below the noise, where no box is drawn. Every channel is paid for."""
    from ..core.sdars import SATELLITE, TERRESTRIAL
    plan = {"sirius_xm_terrestrial": (TERRESTRIAL, "sirius_xm_repeater"), "sirius_xm": (SATELLITE, "sirius_xm")}
    cs = {w: [f for f, x in p if abs(f - capiq.fc) + 0.5 * x.band_hz <= 0.5 * capiq.rate and not any(e.waveform == w and abs(e.fc - f) < 0.5e6 for e in known)]
          for w, (p, r) in plan.items() if r in entries}
    if not any(cs.values()):
        return []
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    out = [e for w in cs for e in _run(w, long, cs[w], entries[plan[w][1]], tried=sum(map(len, cs.values())))]
    for e in out:
        half = 0.5 * next(x.band_hz for f, x in plan[e.waveform][0] if f == e.fc)                    # (known ones: BAND's width)
        e.f_lo, e.f_hi, e.source = e.fc - half, e.fc + half, HOW_PLAN
    return out


def find_emitters(capiq, tracks: list, rows: list[dict], library: dict, observed, pool=None) -> tuple[list[Emitter], Spectrum | None]:
    """Every always-on emitter the ladder settled, and those found by searching the channels the detector's boxes cover
    (module docstring). Results of the traffic waveforms (P25, DMR, paging) are added to `pool`, so that each box over
    them is labelled or listed as containing them from its own events (pipeline.boxes)."""
    entries = {e["id"]: e for e in library["entries"]}
    known = ladder_emitters(tracks, rows, entries)
    planned = _sdars(capiq, entries, known) + _buried(capiq, library)
    if not tracks:
        return known + planned, None
    obs_s = sum(b - a for a, b in observed) if observed else tracks[0].n_frames_total * tracks[0].regions[0].frame_s
    cover = Cover(tracks, capiq, obs_s)
    runs = cover.runs()
    # what a track of its own width settled needs no search; a merged track's band does
    recs = [e for e in library["entries"] if e.get("waveforms") and e.get("kind") != "cross_track" and _inside(runs, e.get("freq_ranges_hz", []))]
    by_wave: dict = {}
    for e in recs:
        for w in e["waveforms"]:
            by_wave.setdefault(w, []).append(e)
    pulsed: dict = {}
    for e in library["entries"]:                             # their bursts leave no column covered: any box will do
        for w in list(e.get("waveforms") or []) + list(e.get("coexist_rare") or []):
            if w in PULSED and e.get("kind") != "cross_track":
                pulsed.setdefault(w, []).append(e)
    found: list[Emitter] = _pulsed(capiq, tracks, pulsed, pool) + planned
    if not set(by_wave) & (set(RASTER) | set(PEAKS) | {"lte_downlink", "nr_fr1_dl"}):
        return sorted(known + found, key=lambda e: (e.f_lo, e.f_hi)), None
    sp = Spectrum(capiq)

    def bands_of(w):
        return _inside(runs, [b for e in by_wave.get(w, []) for b in e["freq_ranges_hz"]])

    def entry_of(w):
        return lambda f: next((e for e in by_wave[w] if any(lo - 1e6 <= f <= hi + 1e6 for lo, hi in e["freq_ranges_hz"])), by_wave[w][0])
    if "fm_broadcast" in by_wave:
        fm = _run("fm_broadcast", capiq, _fm_centres(sp, cover, bands_of("fm_broadcast"), known), by_wave["fm_broadcast"][0])
        level = {e.fc: sp.mean_db(e.fc - 50e3, e.fc + 50e3) for e in fm + [k for k in known if k.waveform == "fm_broadcast"]}
        fm = _fm_own(capiq, fm, level)
        hd = {e.fc for e in known if e.waveform == "hd_radio_fm"}
        stations = sorted(e.fc for e in fm + [k for k in known if k.waveform == "fm_broadcast"] if e.fc not in hd)
        found += fm + _run("hd_radio_fm", capiq, stations, by_wave["fm_broadcast"][0])
    if "atsc_tv" in by_wave:
        from ..stage2_verify.waveforms.atsc_tv import CHANNEL_CENTRES_HZ
        cs = [f for f in CHANNEL_CENTRES_HZ if cover.fraction(f - 2.8e6, f + 2.8e6) >= 0.3 and abs(f - capiq.fc) + 3e6 <= 0.5 * capiq.rate
              and not any(e.waveform == "atsc_tv" and abs(e.fc - f) < 1e6 for e in known)]
        for e in _run("atsc_tv", capiq, cs, {}):
            e.entry = entry_of("atsc_tv")(e.fc)
            found.append(e)
    if "atsc3_tv" in by_wave:
        found += _atsc3(capiq, tracks, entry_of("atsc3_tv"), known + found)
    if "noaa_weather_radio" in by_wave:
        step, off = RASTER["noaa_weather_radio"]
        found += _run("noaa_weather_radio", capiq, [off + k * step for k in range(7) if cover.fraction(off + k * step - 8e3, off + k * step + 8e3) >= MIN_COVER
                                                    and not any(e.waveform == "noaa_weather_radio" and abs(e.fc - off - k * step) < 1e3 for e in known)],
                      by_wave["noaa_weather_radio"][0])
    narrow_tracks = [(t.f_lo, t.f_hi, r["_class"].waveform_id) for t, r in zip(tracks, rows)
                     if r.get("_class") is not None and r["_class"].level >= Level.CONFIRMED and r["_class"].waveform_id in PEAKS and t.bw <= 2 * cover.df]
    done: list[float] = []
    kept: dict = {}                                       # what one waveform read and cut, for the next: most of them ask for the same band of the same peaks
    cuts: dict = {}
    long = capiq.whole() if callable(getattr(capiq, "whole", None)) else capiq
    sp_n = sp if long is capiq or not any(w in by_wave for w in PEAKS) else Spectrum(long)      # a channel may come on late
    for w in RIDERS + PEAKS:
        if w not in by_wave:
            continue
        cs = narrow_peaks(sp_n, cover, bands_of(w), BAND[w])
        if sp_n is not sp:                                # and what only the first part shows: a page of 0.1 s in a second
            cs += [f for f in narrow_peaks(sp, cover, bands_of(w), BAND[w]) if all(abs(f - g) >= 0.5 * BAND[w] for g in cs)]
        if w in AIR:
            cs = list(dict.fromkeys(AIR_HZ[0] + round((f - AIR_HZ[0]) / AIR_HZ[1]) * AIR_HZ[1] for f in cs))
        cs = [f for f in cs if not any(lo <= f <= hi for lo, hi, _ in narrow_tracks)
              and not any(abs(f - g) < 0.6 * BAND[w] for g in done)]
        for e in sorted(_run(w, capiq, cs, {}, _narrow_sources(capiq, cs, kept), cuts), key=lambda e: (-int(e.level), e.log10_pfa)):
            if any(abs(e.fc - k.fc) < 0.8 * BAND[w] for k in found if k.waveform == w):
                continue                                  # the receiver pulls a neighbour's channel in: one emitter
            e.entry = entry_of(w)(e.fc)
            found.append(e)
            if w not in RIDERS:
                done.append(e.fc)
            if pool is not None:
                pool.add(w, e.entry, e.v, e.d, "ladder", looks=1)      # one search, over all of the recording
    lte_new: list[Emitter] = []
    if "lte_downlink" in by_wave:
        lte_new = _lte(capiq, bands_of("lte_downlink"), entry_of("lte_downlink"), known, sp)
        found += lte_new
    if "nr_fr1_dl" in by_wave:
        lte_all = [e for e in known + lte_new if e.waveform == "lte_downlink"]
        for e in lte_all:
            _lte_band(e, sp)
        _lte_apart(lte_all)
        for e in lte_all:
            _clip_to_band(e)
        nr = _nr(capiq, bands_of("nr_fr1_dl"), entry_of("nr_fr1_dl"), known)
        weak = [b for e in by_wave["nr_fr1_dl"] if e["id"] in NR_AVERAGED for b in e["freq_ranges_hz"]]
        nr += _nr_averaged(capiq, _inside(runs, weak), entry_of("nr_fr1_dl"), known + nr)
        found += nr
        nr_all = [k for k in known if k.waveform == "nr_fr1_dl"] + nr
        for e in nr_all:
            e.f_lo, e.f_hi = sp.extent(e.fc, 120 * _nr_scs(e), _nr_reach(e))
        _nr_apart(nr_all, sp)
        for e in nr_all:
            scs = _nr_scs(e)
            _clip_to_band(e)
            for c in lte_all:                             # an LTE carrier beside it ends it
                if c.f_lo < e.fc < c.f_hi:
                    continue
                if c.fc > e.fc:
                    e.f_hi = min(e.f_hi, max(c.f_lo, e.fc + 120 * scs))
                else:
                    e.f_lo = max(e.f_lo, min(c.f_hi, e.fc - 120 * scs))
        found += [e for e in _nbiot(capiq, lte_all) if not any(k.waveform == "nbiot" and abs(k.fc - e.fc) < 90e3 for k in known)]
    return sorted(known + found, key=lambda e: (e.f_lo, e.f_hi)), sp


# ------------------------------------------------------------------------------------------------ labels
def in_channel_share(e: Emitter) -> float | None:
    """The part of its channel's power that is a station's own, for one that is searched for below the noise and is flat over its channel (ATSC 3.0, satellite radio): from the SNR of its
    pilots, else of its bootstraps, or from the coherence of its cyclic prefix. None for every other waveform."""
    if e.waveform not in ("atsc3_tv", "sirius_xm", "sirius_xm_terrestrial"):
        return None
    m, f = getattr(e.v, "measurements", None) or {}, getattr(e.d, "fields", None) or {}
    for c in m.get("channels") or []:                     # several stations in one result: this one's figures
        if abs(float(c.get("fc_hz", 0.0)) - e.fc) < 1e3:
            m = c
    if (m.get("path") == "body" or "system" in m) and m.get("coherence"):
        return float(m["coherence"])
    snr = [float(x) for x in (m.get("snr_db"), None if f.get("channels") else f.get("snr_db")) if x is not None]
    return 1.0 - 1.0 / (1.0 + 10 ** (max(snr) / 10)) if snr else None


def makes(sp: Spectrum | None, e: Emitter, lo: float, hi: float) -> bool:
    """Can [lo, hi] show this emitter? A station below the noise draws no box: the receiver's DC spur or a carrier line in its channel is not a piece of it. It must hold
    ENERGY_SHARE of the power there above the channel's noise; over half the channel or more the median bin is asked, which a line does not move (wave 3F)."""
    q = in_channel_share(e)
    if q is None or sp is None:
        return True
    a, b = sp.index(e.f_lo + 0.3e6), sp.index(e.f_hi - 0.3e6)
    level = float(np.median(sp.P[a:b])) if b > a else 0.0        # station and noise together, a bin
    lo, hi = max(lo, e.f_lo), min(hi, e.f_hi)
    if hi <= lo or level <= 0:
        return True
    i, j = sp.index(lo), max(sp.index(hi), sp.index(lo) + 1)
    here = float(np.median(sp.P[i:j])) if hi - lo >= 0.5 * (e.f_hi - e.f_lo) else float(np.mean(sp.P[i:j]))
    return q * level >= ENERGY_SHARE * (here - (1.0 - q) * level)


def _by_record(emitters: list[Emitter], lo: float, hi: float) -> dict:
    out: dict = {}
    for e in emitters:
        if min(e.f_hi, hi) - max(e.f_lo, lo) > 0:
            out.setdefault((e.label, e.entry.get("id", "")), []).append(e)
    return out


def cover_share(bands: list[tuple[float, float]], lo: float, hi: float, col_hz: float) -> float:
    """The part of [lo, hi] these bands cover together. None counts as narrower than the detector may draw it: STEP_BINS of its columns, at most DRAWN_HZ, at
    least one column."""
    from .attribution import _merge
    step, iv = max(col_hz, min(STEP_BINS * col_hz, DRAWN_HZ)), []
    for a, b in bands:
        if b - a < step:
            a, b = 0.5 * (a + b - step), 0.5 * (a + b + step)
        if min(b, hi) > max(a, lo):
            iv.append((max(a, lo), min(b, hi)))
    return sum(b - a for a, b in _merge(iv)) / max(hi - lo, 1e-9)


def fills(es: list[Emitter], lo: float, hi: float, col_hz: float) -> bool:
    """Do these emitters cover the larger part of [lo, hi], NAME_SHARE of it? A region that holds a station is not that station: a 21 MHz box is not P25 because its one
    channel holds half of its power (phase 11A), nor a 149 MHz one ATSC because 42 MHz of it are stations (phase 19N)."""
    return cover_share([(e.f_lo, e.f_hi) for e in es], lo, hi, col_hz) >= NAME_SHARE


def explain(sp: Spectrum, emitters: list[Emitter], lo: float, hi: float, col_hz: float = 0.0, stations: bool = False) -> tuple | None:
    """(label, record id, level, emitters, power share) of the record whose emitters hold at least ENERGY_SHARE of the power
    above the floor in [lo, hi], at the best level at which they still do, and fill it (`fills`, with the detector's column); None when no
    record does. `stations`: always-on emitters need not fill it (a track merged over the FM band is its stations'; what each of its boxes
    is, keep_inside decides)."""
    best = None
    for (lab, eid), es in _by_record([e for e in emitters if e.waveform not in BURIED and makes(sp, e, lo, hi)], lo, hi).items():
        for lv in (Level.CONFIRMED, Level.VERIFIED):
            at = [e for e in es if e.level >= lv]
            sh = sp.share(lo, hi, [(e.f_lo, e.f_hi) for e in at]) if at else 0.0
            if sh >= ENERGY_SHARE and (col_hz <= 0 or stations and at[0].always or fills(at, lo, hi, col_hz)):
                if best is None or (int(lv), sh) > (int(best[2]), best[4]):
                    best = (lab, eid, lv, at, sh)
                break
    return best


def label_tracks(tracks: list, rows: list[dict], emitters: list[Emitter], sp: Spectrum | None, observed) -> int:
    """Always-on tracks without a label, or with a stage-1 candidate of the same record, take the label their emitters give
    (module docstring). Returns how many rows changed."""
    from .attribution import Support
    n = 0
    if sp is None or not emitters:
        return 0
    for t, r in zip(tracks, rows):
        cl = r.get("_class")
        if cl is None or cl.level >= Level.VERIFIED or t.forced_label or not t.regions or not Support.of(t, observed).always_on:
            continue
        ex = explain(sp, emitters, t.f_lo, t.f_hi, t.bin_hz, stations=True)
        if ex is None or (cl.level == Level.CANDIDATE and r.get("entry") not in ("", ex[1])):
            continue
        lab, eid, lv, es, sh = ex
        lead = min(es, key=lambda e: (-int(e.level), e.log10_pfa if e.log10_pfa is not None else 0.0))
        r["estimate"], r["entry"], r["variant"] = (lab if lv == Level.CONFIRMED else "~" + lab), eid, ""
        r["level"], r["confidence"] = lv.name.lower(), round(min(e.confidence for e in es), 3)
        r["integrity_bits"] = round(lead.bits, 1)
        r["label_source"] = HOW_EMITTER
        r["verified_by"] = (f"{lead.waveform}: {len(es)} emitter{'s' if len(es) != 1 else ''} hold {sh:.2f} of the box's power: "
                            + ", ".join(f"{e.waveform} {e.fc / 1e6:.4f} MHz {e.level.name.lower()}" for e in es))[:300]
        cl.label, cl.level, cl.confidence, cl.waveform_id, cl.entry_id = lab, lv, float(r["confidence"]), lead.waveform, eid
        cl.verified_by, cl.integrity_bits = r["verified_by"], lead.bits
        n += 1
    return n


HOW_INHERITED = ("always-on track", "track estimate")      # labels a box has from its track, not from anything in it (pipeline.boxes)
IN_BOX = 0.1                  # a carrier over this much of a box's width is in it


def _whole_stations(es: list[Emitter]) -> list[Emitter]:
    """Emitters of one record at one centre are parts of one emission (an FM station and its HD Radio sidebands): each stands for the band of all of them."""
    out = []
    for e in es:
        same = [x for x in es if abs(x.fc - e.fc) < 50e3 and x.entry.get("id") == e.entry.get("id")]
        out.append(e if len(same) < 2 else replace(e, f_lo=min(x.f_lo for x in same), f_hi=max(x.f_hi for x in same)))
    return out


def carriers_of(es: list[Emitter], lo: float, hi: float, col_hz: float, pad_hz: float = 0.0) -> tuple[Level, list[Emitter], list[Emitter]] | None:
    """What the carriers in a box give it (phase 17A): (the best level one of them earned, the carriers that give it that level, the widest part of
    the box first, every carrier in the box). A carrier is in the box when it holds IN_BOX of its width. It gives the box its level when it fills it
    (`fills`), or when the box holds at least half of the carrier: a slice of a neighbour at the edge of a box says nothing of the rest of it. Where
    none does alone, carriers of one level that fill it together do. `pad_hz`: what a carrier may be drawn wider by on both sides (a detector column)
    when it is asked whether it fills the box; whether it is in the box is asked of its own band. None when all of them together do not fill it."""
    def full(some):
        return fills([replace(e, f_lo=e.f_lo - pad_hz, f_hi=e.f_hi + pad_hz) for e in some], lo, hi, col_hz)

    def part(e):
        return min(e.f_hi, hi) - max(e.f_lo, lo)
    if not full(es):
        return None
    inside = [e for e in es if part(e) >= IN_BOX * (hi - lo)]
    for some in (inside, es):                                 # es: only narrow carriers beside or in a much wider box
        for lv in (Level.CONFIRMED, Level.VERIFIED):
            of = [e for e in some if e.level >= lv]
            at = [e for e in of if full([e]) or some is inside and part(e) >= 0.5 * (e.f_hi - e.f_lo)] or (of if full(of) else [])
            if at:
                return lv, sorted(at, key=lambda e: (-part(e), e.log10_pfa if e.log10_pfa is not None else 0.0)), inside
    return None


def keep_inside(by_tid: dict, rows: list[dict], emitters: list[Emitter] | None, library: dict, sp: Spectrum | None = None) -> int:
    """A label a box only inherits from its track holds where the emitter is, not wherever the track is (phase 11A). A track can be far
    wider than its emitter: a merged box over 851 to 884 MHz verified by the NR carrier at 869.0 to 883.6 MHz had written "cellular
    downlink confirmed" on 832 boxes below 869 MHz. So an inherited label is taken back to an open detection when
      * the box's centre lies outside its record's bands (a detector column of tolerance), or
      * the track is always on, emitters of the record were placed in the look within the track's boxes, and they do not fill the box
        (`fills`: a column of padding, none counted narrower than the detector may draw it). Not for a trunked or paging channel the ladder
        settled on the track itself: those are not in the list of emitters, which holds what the search found.
    And it is worth what the carrier in the box earned, not what another one of the track did (phase 17A; a track over 2121 to 2154 MHz, confirmed by
    the LTE carriers at 2137.5 and 2150 MHz, wrote "confirmed" on 169 boxes of the one at 2125 MHz, which was only verified). The box takes
      * the level of the best carrier in it (`carriers_of`); so of two carriers it spans it takes the better one. Never a better one than the track's
        where the ladder settled the track; a track labelled from these very carriers has the level they reach together, and each box its own;
      * the waveform of a carrier at that level in it: the track's own where one of them has it, else that of the carrier with the widest part of the box.
    Other waveforms at verified or above in the box are named in `also`. A carrier found by averaging its block counts as verified (it was not
    decoded). The track keeps its label and level: it does hold the carrier that earned them. Returns how many boxes changed."""
    ranges = {e["id"]: e.get("freq_ranges_hz") or [] for e in library["entries"] if not e.get("relative_to_capture_center")}
    settled = {r["track"] for r in rows if r.get("label_source") != HOW_EMITTER and r.get("_class") is not None and r["_class"].waveform_id in PEAKS}
    joint = {r["track"] for r in rows if r.get("label_source") == HOW_EMITTER}
    n = 0
    for tid, bs in by_tid.items():
        if not bs:
            continue
        t_lo, t_hi = min(float(b.region.f_lo) for b in bs), max(float(b.region.f_hi) for b in bs)
        for i, b in enumerate(bs):
            if b.level <= Level.DETECTED or b.how not in HOW_INHERITED or b.entry not in ranges:
                continue
            lo, hi, col = float(b.region.f_lo), float(b.region.f_hi), float(b.region.bin_hz)
            c = 0.5 * (lo + hi)
            ok = not ranges[b.entry] or any(x - col <= c <= y + col for x, y in ranges[b.entry])
            if ok and b.how == HOW_INHERITED[0] and tid not in settled:
                es = [e for e in emitters or [] if e.entry.get("id") == b.entry and e.f_hi > t_lo and e.f_lo < t_hi]
                here = carriers_of(_whole_stations(es), lo, hi, col, col)
                ok = (not es or here is not None) and (here is None or any(makes(sp, e, lo, hi) for e in here[1]))
                if here is not None and b.level >= Level.VERIFIED:
                    bs[i] = _of_its_carrier(b, *here, lift=tid in joint)
                    n += (bs[i].level, bs[i].waveform) != (b.level, b.waveform)
            if not ok:
                bs[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how="none",
                                evidence="outside the emitter that labelled its track")
                n += 1
    return n


def _of_its_carrier(b, lv: Level, at: list[Emitter], inside: list[Emitter], lift: bool = False):
    """The label a box inherited, at the level and with the waveform of the carriers in it (carriers_of). `lift`: a better one than the track's as well."""
    level = lv if lift else min(lv, b.level)
    e = next((x for x in at if x.waveform == b.waveform), at[0])
    also = dict(b.also)
    for x in inside:
        if x.waveform != e.waveform:
            also[x.waveform] = max(also.get(x.waveform, x.level), x.level)
    b = replace(b, also=sorted(((w, k) for w, k in also.items() if w != e.waveform), key=lambda x: (-int(x[1]), x[0])))
    if level == b.level and e.waveform == b.waveform:
        return b
    how = "verified by its averaged block" if e.source == HOW_AVERAGED else e.level.name.lower()
    return replace(b, label=e.label if level == Level.CONFIRMED else "~" + e.label, level=level, confidence=e.confidence if level > b.level else min(b.confidence, e.confidence), waveform=e.waveform,
                   evidence=f"{b.evidence}; here the {'' if e.source == HOW_AVERAGED else e.waveform + ' '}carrier at {e.fc / 1e6:.4f} MHz, {how}")


def drop_mixed_variants(tracks: list, rows: list[dict], emitters: list[Emitter]) -> int:
    """A verified track over carriers of both kinds (a merged PCS downlink: one NR carrier, three LTE carriers) is not all of the variant
    its ladder found: the label loses it ("cellular_downlink_1900", not ".../NR_FDD"); nacw:emitters names each carrier."""
    n = 0
    for t, r in zip(tracks, rows):
        cl = r.get("_class")
        if cl is None or cl.level < Level.VERIFIED or not r.get("variant") or cl.waveform_id not in ("lte_downlink", "nr_fr1_dl"):
            continue
        held = {e.waveform for e in emitters if e.waveform in ("lte_downlink", "nr_fr1_dl") and t.f_lo <= e.fc <= t.f_hi}
        if len(held) < 2 or not cl.label.endswith("/" + r["variant"]):
            continue
        cl.label = cl.label[: -len(r["variant"]) - 1]
        cl.variant = r["variant"] = ""
        r["estimate"] = cl.label if cl.level == Level.CONFIRMED else "~" + cl.label
        if r.get("_best") is not None:
            r["_best"].variant = ""
        n += 1
    return n


def label_boxes_from(by_tid: dict, emitters: list[Emitter], sp: Spectrum | None) -> int:
    """Boxes still without a label: a piece of an always-on emitter, or a box whose power its emitters explain, takes their
    label as a candidate estimate; at the level of its own events when the box holds verified events of that waveform.
    Returns how many boxes changed."""
    if sp is None or not emitters:
        return 0
    always = [e for e in emitters if e.always]
    n = 0
    for bs in by_tid.values():
        for i, b in enumerate(bs):
            if b.level > Level.DETECTED:
                continue
            lo, hi = float(b.region.f_lo), float(b.region.f_hi)
            piece = max((e for e in always if min(e.f_hi, hi) - max(e.f_lo, lo) >= PIECE_COVER * (hi - lo) and makes(sp, e, lo, hi)),
                        key=lambda e: (int(e.level), min(e.f_hi, hi) - max(e.f_lo, lo)), default=None)
            if piece is not None:
                lab, eid, lv, how = piece.label, piece.entry.get("id", ""), Level.CANDIDATE, HOW_PIECE
                why, conf, wave = f"inside the band of {piece.waveform} at {piece.fc / 1e6:.4f} MHz ({piece.level.name.lower()})", piece.confidence, ""
            else:
                ex = explain(sp, emitters, lo, hi, float(b.region.bin_hz))
                if ex is None:
                    continue
                lab, eid, _, es, sh = ex
                own = {w: Level(lv) for w, lv, _ in b.contains}
                if not es[0].always and not any(e.waveform in own for e in es):
                    continue                              # a trunked or paging channel keys on and off: only a box with its frames
                lv = max((own[e.waveform] for e in es if e.waveform in own), default=Level.CANDIDATE)
                how, conf = HOW_EMITTER, min(e.confidence for e in es)
                wave = es[0].waveform if lv >= Level.VERIFIED else ""
                why = f"{len(es)} {es[0].waveform} emitter{'s' if len(es) != 1 else ''} hold {sh:.2f} of its power"
            from .confidence import CANDIDATE_CONF_CAP
            bs[i] = replace(b, label=lab if lv == Level.CONFIRMED else "~" + lab, level=lv, entry=eid, how=how, evidence=why, waveform=wave,
                            confidence=conf if lv >= Level.VERIFIED else min(conf, CANDIDATE_CONF_CAP))
            n += 1
    return n


def not_filled(by_tid: dict, emitters: list[Emitter]) -> int:
    """Last of what emitters say of boxes (phase 19N): a box that has a name of an emitter's kind, however it came by it (its track, its own frames, the search), while the
    emitters placed in it cover less than NAME_SHARE of it, is not that. It is open and lists them in `contains`. Nothing is asked of a box in which no emitter of its record was
    placed, nor of packets: what a box holds of those is its own events' to say (pipeline.boxes). Returns how many boxes changed."""
    from .boxes import HOW_CONTAINS, _merge_contents
    n = 0
    for bs in by_tid.values():
        for i, b in enumerate(bs):
            if b.level <= Level.DETECTED or b.how not in (*HOW_INHERITED, "own events", HOW_EMITTER, HOW_PIECE):
                continue
            lo, hi = float(b.region.f_lo), float(b.region.f_hi)
            es = [e for e in emitters if e.entry.get("id") == b.entry and e.f_hi > lo and e.f_lo < hi and (e.always or e.waveform in PEAKS)]
            if not es or b.waveform and b.waveform not in {e.waveform for e in es} or fills(_whole_stations(es), lo, hi, float(b.region.bin_hz)):
                continue
            held: dict = {}
            for e in es:
                if min(e.f_hi, hi) - max(e.f_lo, lo) >= 0.5 * (e.f_hi - e.f_lo):
                    held.setdefault(e.waveform, []).append(e.level)
            bs[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_CONTAINS if held or b.contains else "none", bits=0.0, log10_pfa=None,
                            contains=_merge_contents([*b.contains, *((w, max(lv), len(lv)) for w, lv in held.items())]),
                            evidence=f"holds {', '.join(f'{len(lv)} {w}' for w, lv in held.items()) or 'an edge of ' + es[0].waveform}, which do not fill it")
            n += 1
    return n


def annotation(emitters: list[Emitter], lo: float, hi: float, limit: int = 32) -> list[dict]:
    """nacw:emitters of one region: every emitter whose band overlaps it by half the narrower of the two."""
    es = [e for e in emitters if min(e.f_hi, hi) - max(e.f_lo, lo) >= 0.5 * min(hi - lo, e.f_hi - e.f_lo)]
    return [{"waveform": e.waveform, "label": e.label if e.level == Level.CONFIRMED else "~" + e.label, "level": e.level.name.lower(),
             "f_lo": round(e.f_lo, 1), "f_hi": round(e.f_hi, 1)} for e in es[:limit]]


# ------------------------------------------------------------------------------------------------ stations and cells that boxes touch only now and then (phase 23E)
TOUCHED = 1e-6                # not with --quick: any box at all


def find_rare(capiq, tracks: list, known: list[Emitter], library: dict, observed, waves: int = 1) -> tuple[list[Emitter], Spectrum | None, dict, dict]:
    """Not with `--quick`, after find_emitters: stations (FM, TV, weather radio), LTE and NR carriers on the channels boxes cover for less than MIN_ON of the time (a weak one of which the detector draws
    a piece now and then). The same searches on the rest of the band; its channels (of FM and TV every channel there is), times `waves` kinds of emitter, are paid for. Nothing is searched in the bands of
    pipeline.limits. Returns them, the spectrum, {waveform: channels asked} and {waveform: channels those bands kept from being asked}."""
    obs_s = sum(b - a for a, b in observed) if observed else tracks[0].n_frames_total * tracks[0].regions[0].frame_s
    often, any_ = Cover(tracks, capiq, obs_s).runs(), Cover(tracks, capiq, obs_s, TOUCHED)
    rest = _beyond(any_.runs(), often)
    by_wave: dict = {}
    for e in library["entries"]:
        for w in e.get("waveforms") or [] if e.get("kind") != "cross_track" and _inside(rest, e.get("freq_ranges_hz", [])) else []:
            if w in ("fm_broadcast", "atsc_tv", "noaa_weather_radio", "lte_downlink", "nr_fr1_dl"):
                by_wave.setdefault(w, []).append(e)
    lost: dict = {}
    count = {"lte_downlink": lambda a, b: int((b - a) / LTE_RASTER), "nr_fr1_dl": lambda a, b: int((b - a) / NR_STEP) + 1}
    for w, es in by_wave.items():
        n = sum(count.get(w, lambda a, b: 1)(a, b) for a, b in _inside(_inside(rest, [b for e in es for b in e["freq_ranges_hz"]]), [x for x in limits.BANDS if limits.barred(w, *x)]))
        if n:
            lost[w] = n
    by_wave = {w: es for w, es in by_wave.items() if limits.outside(w, _inside(rest, [b for e in es for b in e["freq_ranges_hz"]]))}
    if not by_wave:
        return [], None, {}, lost
    sp, out, asked = Spectrum(capiq), [], {}

    def bands_of(w):
        """(A band under 4 MHz gets a window of 4 MHz in the search for NR: none that would reach over the edge.)"""
        return [(a, b) for a, b in limits.outside(w, _inside(rest, [b for e in by_wave[w] for b in e["freq_ranges_hz"]])) if w != "nr_fr1_dl" or not limits.barred(w, a, max(b, a + 4e6))]

    def entry_of(w):
        return lambda f: next((e for e in by_wave[w] if any(lo - 1e6 <= f <= hi + 1e6 for lo, hi in e["freq_ranges_hz"])), by_wave[w][0])

    def channels(w, cs, half):
        """Of these the ones that reach into the rest, the first round had not and no emitter known holds."""
        return [f for f in cs if any(min(hi, f + half) - max(lo, f - half) >= 0.6 * half for lo, hi in rest) and not any(e.waveform == w and abs(e.fc - f) < half for e in known)
                and abs(f - capiq.fc) + 0.5 * CUT.get(w, BAND[w]) <= 0.49 * capiq.rate and not limits.barred(w, f - 0.5 * BAND[w], f + 0.5 * BAND[w])]

    def run(w, cs, n):
        asked[w] = len(cs)
        got = _run(w, capiq, cs, {}, tried=max(n, 1) * waves)
        for e in got:
            e.entry = entry_of(w)(e.fc)
        return got

    def again(es):
        """The carriers of the first round's own searches, which pay for this round's channels: for the kinds of emitter too."""
        return [x for x in (_judge(e.waveform, e.v, e.d, e.tried * waves, e.entry, e.fc) for e in es) if x is not None]
    if "fm_broadcast" in by_wave:
        step, off = RASTER["fm_broadcast"]
        lo, hi = by_wave["fm_broadcast"][0]["freq_ranges_hz"][0]
        cs = channels("fm_broadcast", [off + k * step for k in range(math.ceil((lo - off) / step), math.floor((hi - off) / step) + 1) if fm_peak_in(sp, capiq, off + k * step)], 0.5 * step)
        fm = run("fm_broadcast", cs, 100)
        level = {e.fc: sp.mean_db(e.fc - 50e3, e.fc + 50e3) for e in fm + [k for k in known if k.waveform == "fm_broadcast"]}
        out += _fm_own(capiq, fm, level)
    if "atsc_tv" in by_wave:
        from ..stage2_verify.waveforms.atsc_tv import CHANNEL_CENTRES_HZ
        out += run("atsc_tv", channels("atsc_tv", CHANNEL_CENTRES_HZ, 2.8e6), len(CHANNEL_CENTRES_HZ))
    if "noaa_weather_radio" in by_wave:
        step, off = RASTER["noaa_weather_radio"]
        out += run("noaa_weather_radio", channels("noaa_weather_radio", [off + k * step for k in range(7)], 8e3), 7)
    if "lte_downlink" in by_wave:
        out += again(_lte(capiq, bands_of("lte_downlink"), entry_of("lte_downlink"), known, sp))
        asked["lte_downlink"] = sum(int((b - a) / LTE_RASTER) for a, b in bands_of("lte_downlink"))
    if "nr_fr1_dl" in by_wave:
        near = [k for k in known if k.waveform == "nr_fr1_dl"]
        out += again(_nr(capiq, bands_of("nr_fr1_dl"), entry_of("nr_fr1_dl"), near))
        asked["nr_fr1_dl"] = sum(int((b - a) / NR_STEP) + 1 for a, b in bands_of("nr_fr1_dl"))
    return out, sp, asked, lost


def fm_peak_in(sp, capiq, f: float) -> bool:
    return abs(f - capiq.fc) + 0.4e6 <= 0.49 * capiq.rate and fm_peak(sp, f)
