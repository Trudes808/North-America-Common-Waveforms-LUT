"""Phase 21T: tight boxes (core.extent, pipeline.tighten, pipeline.live_tight). Every waveform states the extent it can, and its own test transmitter's frames lie there; a box that is
clearly too wide for what was found in it gives way to one box per emission; what is left stays open; nothing gets a better label, level or name than its emission; `--no-tighten`
writes the detector's boxes.

The runs of the command are of quick mode (--quick); what the default writes more is tested in test_thorough.py.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from nacw import cli
from nacw.core import annotation as an
from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.extent import BURST, DECODED, FRAMES, NOT_STATED, STANDARD, STRETCH, Extent
from nacw.core.library import load_library
from nacw.core.tracks import Region, Track
from nacw.core.types import Emission, Event, Level
from nacw.pipeline import boxes as bx
from nacw.pipeline import tighten as tg
from nacw.pipeline.cascade import run_stages
from nacw.pipeline.ledger import Entry, Footprint, Params
from nacw.pipeline.scheduler import Detection, DetectionLabel, LiveClassifier, LiveConfig
from nacw.synth.waveforms._base import Case, add_noise, emission, on_power, resample_complex
from tests._argus import cut_frames, write_sink
from tests.test_annotations import FM, fm_folder, load
from tests.test_argus_loop import follower, lib, loop_of, play, scene as band  # noqa: F401  (fixtures)
from tests.test_emitters import recording

IDS = registry.available("verify")
FS, FC, DUR = 20e6, 2430e6, 0.02
ROWS, COL, ROW = 1024, FS / 1024, 1024 / FS

# id -> (band, time) as the table of docs/dev/reports (phase 21T) has them; a change here is a change of what a tight box may claim
TABLE = {
    "acars_vhf": (STANDARD, NOT_STATED), "air_band_voice": (STANDARD, FRAMES), "ais": (STANDARD, BURST), "aprs_ax25_1200": (STANDARD, NOT_STATED), "atsc3_tv": (STANDARD, STRETCH),
    "atsc_tv": (STANDARD, STRETCH), "ble_beacons_trackers": (STANDARD, BURST), "bluetooth_classic": (STANDARD, BURST), "bluetooth_le": (STANDARD, BURST), "bluetooth_le_data": (DECODED, BURST),
    "dect": (STANDARD, BURST), "dme": (STANDARD, BURST), "dmr": (STANDARD, FRAMES), "dstar": (STANDARD, FRAMES), "eas_same_afsk": (NOT_STATED, NOT_STATED), "flex": (STANDARD, NOT_STATED),
    "fm_broadcast": (STANDARD, STRETCH), "hd_radio_fm": (STANDARD, STRETCH), "ieee802154_oqpsk": (STANDARD, BURST), "ism900_fhss_beacon_a": (STANDARD, BURST), "itron_ert": (STANDARD, BURST), "itron_idm": (STANDARD, BURST),
    "landis_gyr_gridstream_900": (DECODED, BURST), "lmr_analog_nbfm": (STANDARD, FRAMES), "lora_us915": (DECODED, BURST), "lte_downlink": (DECODED, STRETCH), "lte_m": (NOT_STATED, STRETCH),
    "lte_ul": (DECODED, FRAMES), "mdc1200": (STANDARD, NOT_STATED), "mode_s_adsb_1090": (STANDARD, BURST), "nbiot": (STANDARD, STRETCH), "neptune_r900": (STANDARD, BURST), "noaa_weather_radio": (STANDARD, STRETCH),
    "nr_fr1_dl": ("measured", STRETCH), "nr_ul": (DECODED, NOT_STATED), "nxdn": (DECODED, FRAMES), "p25_phase1": (STANDARD, FRAMES), "p25_phase1_lsm": (STANDARD, FRAMES),
    "p25_phase2_tdma_outbound": (STANDARD, FRAMES), "packet_9600_g3ruh": (STANDARD, NOT_STATED), "pocsag": (STANDARD, NOT_STATED), "ssr_interrogation_1030": (STANDARD, BURST), "ssr_mode_ac_reply_1090": (STANDARD, BURST),
    "uat_978": (STANDARD, BURST), "uat_978_ground_uplink": (STANDARD, BURST), "uhf_rfid_gen2_reader_900": (STANDARD, NOT_STATED), "vdl2_136975": (STANDARD, BURST), "vhf_dsc_ch70": (STANDARD, BURST),
    "wifi_80211b_dsss": (STANDARD, BURST), "wifi_awdl_apple": (DECODED, BURST), "wifi_direct_nan": (DECODED, BURST), "wifi_eht_80211be": (DECODED, BURST), "wifi_he_80211ax": (DECODED, BURST),
    "wifi_ht_80211n": (DECODED, BURST), "wifi_ofdm_80211ag": (DECODED, BURST), "wifi_vht_80211ac": (DECODED, BURST), "wisun_sun_fsk_900": (DECODED, BURST), "ysf_c4fm": (STANDARD, FRAMES),
    "zwave_908": (DECODED, BURST),
    "bluetooth_le_ext_adv": (DECODED, BURST), "microwave_oven": ("measured", BURST), "nordic_esb_2g4_gfsk": (DECODED, BURST),
    "zwave_lr_912": (STANDARD, BURST), "gps_l1_ca": (STANDARD, STRETCH), "glonass_l1of": (STANDARD, STRETCH), "galileo_e1_os": (STANDARD, STRETCH)}                                     # wave 3H
# hard-keyed pulses have no edge at 99 %: the main lobe is stated. Voice under a designator fills less of it than the designator allows. An NB-IoT frame of the transmitter is keyed.
LOBES = {"mode_s_adsb_1090", "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "nbiot"}
WIDER = {"air_band_voice", "fm_broadcast", "lmr_analog_nbfm", "mdc1200", "noaa_weather_radio", "p25_phase1_lsm", "radiosonde_lms6", "ysf_c4fm"}
# the product specification states a 20 dB bandwidth: 0.8 MHz at 250 kbit/s, of which the test transmitter (BT 0.5 at every rate) fills 0.48 MHz at 99 %
SPEC = {"nordic_esb_2g4_gfsk": 1.75}


# ------------------------------------------------------------------------------------------------ the declarations
def test_every_waveform_states_what_the_table_says():
    for w in IDS:
        e = registry.verifier(w).extent
        assert isinstance(e, Extent) and e.band_from and e.time_from, w
        if w in TABLE:                                     # (a waveform added since states its own)
            assert (e.band, e.time) == TABLE[w], w
    assert set(TABLE) <= set(IDS)
    with pytest.raises(ValueError):
        Extent(STANDARD, 0.0, "no width", BURST, "")
    with pytest.raises(ValueError):
        Extent("guessed", 0.0, "", BURST, "")


def occupied(x, fs: float, part: float = 0.99) -> float:
    n = 4096
    x = np.concatenate([x, np.zeros(max(0, n - len(x)), dtype=np.complex64)])
    w, p = np.hanning(n), np.zeros(n)
    for s in range(0, len(x) - n + 1, max(n // 2, len(x) // 1000)):
        p += np.abs(np.fft.fftshift(np.fft.fft(x[s: s + n] * w))) ** 2
    c = np.cumsum(p) / p.sum()
    return (np.searchsorted(c, 1 - (1 - part) / 2) - np.searchsorted(c, (1 - part) / 2)) * fs / n


def bursts_of(x, fs: float, gap_s: float) -> list:
    a = np.abs(x)
    e = np.flatnonzero(np.diff(np.concatenate([[0], (a > 1e-3 * math.sqrt(np.mean(a[a > 0] ** 2))).astype(np.int8), [0]])))
    out: list = []
    for i, j in zip(e[::2], e[1::2]):
        if out and i - out[-1][1] <= gap_s * fs:
            out[-1][1] = j
        else:
            out.append([i, j])
    return [(i / fs, j / fs) for i, j in out]


@pytest.mark.parametrize("w", IDS)
def test_the_extent_stated_is_the_transmitter_s(w):
    """A packet's stated start and stop are its burst's to a twentieth of it (a tenth where a symbol is longer), a transmission's frames begin and end with it, and the stated width holds the power
    without reaching far beyond it."""
    sy, ex = registry.synth(w), registry.verifier(w).extent
    rng = np.random.default_rng(0)
    if hasattr(sy, "draw_mode"):
        sy.draw_mode(rng)
    x, tr = sy.frames(rng)
    lead = int(1.3e-3 * sy.fs)
    x = np.concatenate([np.zeros(lead, np.complex64), np.asarray(x, np.complex64), np.zeros(lead, np.complex64)])
    gap = {"dme": 14e-6, "ssr_interrogation_1030": 25e-6, "lte_laa_b46": 3e-4}.get(w, 5e-6 if sy.fs > 1e6 else 3e-4)
    truth = bursts_of(x, sy.fs, gap)
    v, d = run_stages(w, emission(Case(add_noise(x, sy.fs, sy.bw_hz, 20.0, rng, on_power(x)), sy.fs, sy.fc_hz, sy.bw_hz, tr, 20.0)))
    got = [ex.of(e) for r in (v, d) if r is not None for e in r.events or [] if not e.window]
    one = x[int(truth[0][0] * sy.fs): int(truth[0][1] * sy.fs)] if w == "ism900_fhss_beacon_a" else x      # (a hopper: one of its packets)
    obw = occupied(one, sy.fs)
    widths = [hi - lo for _, _, lo, hi in got if lo is not None] or ([ex.band_hz] if ex.band == STANDARD else [])
    if ex.band in (STANDARD, DECODED) and widths and w not in LOBES and w != "lte_downlink":      # (its width is the MIB's: tests/test_emitters.py)
        assert 0.75 * obw <= np.median(widths) <= SPEC.get(w, 3.5 if w in WIDER else 1.45) * obw, (np.median(widths), obw)
    if ex.time == BURST:
        assert got or w in ("bluetooth_le_data", "lora_us915"), "nothing was placed"
        starts: list = []
        for t0, t1, _, _ in got:
            if t0 is None:
                continue
            a, b = max(truth, key=lambda t: min(t[1], t1) - max(t[0], t0))
            slack = (0.1 if w in ("ais", "vdl2_136975", "lora_us915", "landis_gyr_gridstream_900") else 0.05) * (b - a) + 5e-6
            if w in ("dme", "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "itron_ert"):      # pulses with gaps, which `truth` takes apart, and one chance sync the demodulator turns down
                starts.append(abs(t0 - a))
                continue
            assert abs(t0 - a) <= slack and abs(t1 - b) <= slack, (t0 - a, t1 - b, b - a)
        assert not starts or np.median(starts) < 1e-5
    elif ex.time == FRAMES:
        a, b, t0, t1 = truth[0][0], truth[-1][1], min(g[0] for g in got), max(g[1] for g in got)
        assert abs(t0 - a) <= 0.02 * (b - a) + 6e-3 and abs(t1 - b) <= 0.02 * (b - a) + 0.031, (t0 - a, t1 - b)
    else:
        assert all(g[0] is None for g in got)


def test_a_wide_ppdu_is_placed_by_the_raster():
    from nacw.core.wifi.ofdm_verify import wide_centre
    assert [wide_centre(f, w) for f, w in ((5180e6, 40e6), (5200e6, 40e6), (5240e6, 80e6), (5765e6, 80e6), (5300e6, 160e6), (5955e6, 160e6))] == [5190e6, 5190e6, 5210e6, 5775e6, 5250e6, 6025e6]
    assert wide_centre(2437e6, 40e6) is None and wide_centre(5955e6, 320e6) is None and wide_centre(5885e6, 40e6) == 5875e6 and wide_centre(5885e6, 80e6) == 5855e6


# ------------------------------------------------------------------------------------------------ the rule, on places alone
def found(t0, t1, lo, hi, level=Level.CONFIRMED, whole=True, own=None):
    return tg.Found("x", (t0, t1, lo, hi), own or (t0, t1, lo, hi), whole, level)


CELL = (1e-4, 1e5)


def test_clearly_too_wide():
    e = found(1.0, 1.002, 100e6, 101e6)
    at = lambda *b: tg.wide_for(e, b, CELL)                                                              # noqa: E731
    assert at(1.0, 1.002, 100e6, 101e6) == (False, False)
    assert at(0.9999, 1.0021, 99.9e6, 101.1e6) == (False, False)                                         # a cell on each side is the detector's grid
    assert at(0.999, 1.004, 100e6, 101e6) == (True, False) and at(1.0, 1.002, 99e6, 102e6) == (False, True)
    assert at(1.0005, 1.0015, 100.2e6, 100.8e6) == (False, False)                                        # a piece of it is not too wide for it
    assert at(1.001, 1.01, 100e6, 101e6) == (True, False)                                                # one that sticks out on one side can still be too long on the other
    unsaid = found(1.0, 1.002, 100e6, 101e6, own=(None, None, 100e6, 101e6))
    assert tg.wide_for(unsaid, (0.9, 1.1, 100e6, 101e6), CELL) == (False, False)


def test_what_replaces_a_box():
    a, b = found(1.0, 1.001, 100e6, 101e6), found(1.002, 1.004, 105e6, 106e6, Level.VERIFIED)
    wide = (0.999, 1.01, 99e6, 108e6)
    assert tg.replaced_by([a, b], wide, CELL, Level.CONFIRMED) == [a, b]                                 # the verified one beside it is not lost
    assert tg.replaced_by([b], wide, CELL, Level.CONFIRMED) == [] and tg.replaced_by([b], wide, CELL, Level.VERIFIED) == [b]
    fits = found(0.999, 1.01, 99e6, 108e6, Level.VERIFIED)
    assert tg.replaced_by([a, fits], wide, CELL, Level.CONFIRMED) == [] and tg.replaced_by([], wide, CELL, Level.VERIFIED) == []
    dumb = found(0.999, 1.01, 102e6, 103e6, own=(None,) * 4)                                             # nothing stated: it cannot be drawn, and does not stand in the way
    assert tg.replaced_by([a, dumb], wide, CELL, Level.CONFIRMED) == [a] and tg.replaced_by([dumb], wide, CELL, Level.CONFIRMED) == []


def test_what_is_left_is_the_box_less_its_children():
    box, kids = (0.0, 1.0, 0.0, 10.0), [(0.2, 0.4, 2.0, 4.0), (0.6, 1.2, 3.0, 5.0), (0.2, 0.4, 7.0, 8.0)]
    rest = tg.remains(box, kids)
    inside = lambda t, f, bs: sum(a <= t < b and lo <= f < hi for a, b, lo, hi in bs)                    # noqa: E731
    for t in np.arange(0.05, 1.0, 0.1):
        for f in np.arange(0.25, 10.0, 0.5):
            assert inside(t, f, rest) == (0 if inside(t, f, kids) else 1)
    assert tg.remains(box, []) == [box] and tg.remains(box, [(-1.0, 2.0, -1.0, 11.0)]) == []


# ------------------------------------------------------------------------------------------------ scenes with known places
class Memory(SnippetSource):
    """A recording in memory, as pipeline.tighten reads one."""

    backend = "numpy"

    def __init__(self, x):
        super().__init__(x, FS, FC)
        self.n_total = len(x)

    def read_rows(self, starts, counts, width, xp=np):
        return np.stack([self.iq[s: s + n] for s, n in zip(starts, counts)])


def packets(parts, extra=None, snr_db=22.0):
    """parts: [(waveform, carrier, start)], one packet each. Returns (source, pool, true places)."""
    rng = np.random.default_rng(3)
    x, truth = np.zeros(int(DUR * FS), np.complex64), []
    for w, f, t0 in parts:
        sy = registry.synth(w)
        y, tr = sy.frames(rng)
        while tr.get("channel", 38) != 38:                 # (an advertiser's whitening is its channel's: 2426 MHz)
            y, tr = sy.frames(rng)
        a, b = max(bursts_of(np.asarray(y), sy.fs, 5e-6), key=lambda t: t[1] - t[0])
        y = resample_complex(np.asarray(y[int(a * sy.fs): int(b * sy.fs)], np.complex64), sy.fs, FS)
        n0 = int(t0 * FS)
        x[n0: n0 + len(y)] += (y * np.exp(2j * np.pi * (f - FC) * np.arange(len(y)) / FS) / math.sqrt(on_power(y))).astype(np.complex64)
        half = 0.5 * registry.verifier(w).extent.band_hz
        truth.append((t0, t0 + len(y) / FS, f - half, f + half))
    if extra is not None:
        x += extra
    n0 = 10 ** (-snr_db / 10) * FS / 2e6
    src = Memory((x + math.sqrt(n0 / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64))
    pool, lib = bx.ResultPool(), {w: e for e in load_library()["entries"] for w in e.get("waveforms") or []}
    for w, f in dict.fromkeys((w, f) for w, f, _ in parts):
        v, d = run_stages(w, Emission(source=src, f_lo=f - 0.45 * registry.verifier(w).bandwidth_hz, f_hi=f + 0.45 * registry.verifier(w).bandwidth_hz))
        assert d is not None and d.ok, (w, f)
        pool.add(w, lib[w], v, d)
    return src, pool, truth


def drawn(pool, *places):
    """Detector boxes at these places (moved out to its cells), each a track of its own, labelled as file mode labels them."""
    tracks = []
    for k, (t0, t1, lo, hi) in enumerate(places):
        t0, t1 = math.floor(t0 / ROW) * ROW, math.ceil(t1 / ROW) * ROW
        lo, hi = FC + math.floor((lo - FC) / COL) * COL, FC + math.ceil((hi - FC) / COL) * COL
        r = Region("m", lo, hi, t0, t1 - t0, 0, FS, FC, COL, ROW, DUR)
        tracks.append(Track(k, [r], [r], 0.5 * (lo + hi), hi - lo, lo, hi))
    by = bx.label_boxes(tracks, [], pool, [(0.0, 1.0)])      # (a second was looked at: none of them is on all the time)
    return [b for t in tracks for b in by[t.tid]]


def iou(a, b) -> float:
    i = max(0.0, tg.overlap(a[0], a[1], b[0], b[1])) * max(0.0, tg.overlap(a[2], a[3], b[2], b[3]))
    return i / (tg.area(a) + tg.area(b) - i)


def places(out, kind):
    return [(p.label.region.t0, p.label.region.t0 + p.label.region.dur, p.label.region.f_lo, p.label.region.f_hi) for p in out.pieces if p.kind == kind]


ZB = "ieee802154_oqpsk"


def test_two_of_one_waveform_side_by_side():
    src, pool, truth = packets([(ZB, 2425e6, 5e-3), (ZB, 2435e6, 5.1e-3)])
    b = drawn(pool, (4.8e-3, max(t[1] for t in truth) + 2e-4, 2422e6, 2438e6))
    out = tg.tighten(b, tg.Emissions(pool), src)
    kids = places(out, tg.CHILD)
    assert len(kids) == 2 and all(max(iou(k, t) for k in kids) > 0.95 for t in truth) and all(iou(places(SimpleNamespace(pieces=[tg.Piece(tg.BOX, b[0])]), tg.BOX)[0], t) < 0.2 for t in truth)
    assert not places(out, tg.REMAINDER) and not places(out, tg.PARENT) and out.stats["at_the_floor"] >= 3
    assert {p.label.label for p in out.pieces} == {"ZigBee_802.15.4"} or all(p.label.level == Level.CONFIRMED and not p.label.label.startswith("~") for p in out.pieces)
    assert out.stats["divided"] == 1 and all(p.of == [b[0]] for p in out.pieces)


def test_two_waveforms_in_one_box():
    src, pool, truth = packets([(ZB, 2435e6, 5e-3), ("bluetooth_le", 2426e6, 9e-3)])
    out = tg.tighten(drawn(pool, (4.9e-3, truth[1][1] + 1e-4, 2420e6, 2440e6)), tg.Emissions(pool), src)
    kids = {p.label.waveform: k for p, k in zip([p for p in out.pieces if p.kind == tg.CHILD], places(out, tg.CHILD))}
    assert set(kids) == {ZB, "bluetooth_le"} and iou(kids[ZB], truth[0]) > 0.95 and iou(kids["bluetooth_le"], truth[1]) > 0.9


def test_a_box_four_times_too_long_and_one_it_sticks_out_of():
    src, pool, truth = packets([(ZB, 2425e6, 5e-3)])
    (a, z, lo, hi), = truth
    n = z - a
    for box in ((a - 1.5 * n, z + 1.5 * n, lo, hi), (a - 2 * n, a + 0.7 * n, lo, hi)):
        out = tg.tighten(drawn(pool, box), tg.Emissions(pool), src)
        assert len(places(out, tg.CHILD)) == 1 and iou(places(out, tg.CHILD)[0], truth[0]) > 0.95 and not places(out, tg.REMAINDER)
    # half of it cut off at both ends by two boxes that are otherwise right: they stay
    out = tg.tighten(drawn(pool, (a, a + 0.5 * n, lo, hi), (a + 0.5 * n, z, lo, hi)), tg.Emissions(pool), src)
    assert [p.kind for p in out.pieces] == [tg.BOX, tg.BOX]
    # and one emission reached from two boxes too large for it is one child
    out = tg.tighten(drawn(pool, (a - n, a + 0.6 * n, lo, hi), (a + 0.3 * n, z + n, lo - 3e6, hi)), tg.Emissions(pool), src)
    assert len(places(out, tg.CHILD)) == 1 and len(next(p for p in out.pieces if p.kind == tg.CHILD).of) == 2


def test_what_is_left_is_open_and_never_named():
    """An unknown signal beside the packet: with it, the box leaves a strip that holds energy; without it, nothing."""
    rng = np.random.default_rng(9)
    n, t = int(DUR * FS), np.arange(int(DUR * FS)) / FS
    k = np.convolve(rng.standard_normal(n) + 1j * rng.standard_normal(n), np.hanning(16) / 8, mode="same")
    other = (0.5 * k * np.exp(2j * np.pi * 5e6 * t) * ((t > 5.2e-3) & (t < 5.7e-3))).astype(np.complex64)
    box = (4.9e-3, 6.6e-3, 2422e6, 2438e6)
    for extra, left in ((other, True), (None, False)):
        src, pool, truth = packets([(ZB, 2425e6, 5e-3)], extra)
        out = tg.tighten(drawn(pool, box), tg.Emissions(pool), src)
        rest = [p for p in out.pieces if p.kind in (tg.REMAINDER, tg.PARENT)]
        assert bool(rest) == left and iou(places(out, tg.CHILD)[0], truth[0]) > 0.95
        for p in rest:
            assert (p.label.label, p.label.level, p.label.waveform, p.label.entry) == ("signal", Level.DETECTED, "", "")
    # nothing is known of the energy without the samples: the box stays, open, as the parent of its child
    out = tg.tighten(drawn(pool, box), tg.Emissions(pool), None)
    parent, = [p for p in out.pieces if p.kind == tg.PARENT]
    assert parent.label.label == "signal" and [out.pieces[k].kind for k in parent.children] == [tg.CHILD] and parent.label.contains == [(ZB, Level.CONFIRMED, 1)]


def test_a_child_is_never_more_than_its_emission():
    src, pool, _ = packets([(ZB, 2425e6, 5e-3), (ZB, 2435e6, 5.1e-3)])
    em = tg.Emissions(pool)
    for ask in tg.LEVELS.values():
        out = tg.tighten(drawn(pool, (4.8e-3, 8e-3, 2422e6, 2438e6)), em, src, ask)
        for p in out.pieces:
            if p.kind == tg.CHILD:
                assert (p.label.level, p.label.waveform, p.label.label) == (p.found.level, p.found.waveform, p.found.label.label)
    # an inherited label with nothing found in the box, and a best guess, tighten nothing
    b = drawn(pool, (12e-3, 14e-3, 2422e6, 2438e6))[0]
    for level, how in ((Level.CONFIRMED, bx.HOW_ALWAYS_ON), (Level.CANDIDATE, bx.HOW_TRACK)):
        b.label, b.level, b.how, b.waveform = "~x", level, how, ZB
        assert [p.kind for p in tg.tighten([b], em, src, Level.VERIFIED).pieces] == [tg.BOX]


def test_packets_that_confirm_only_together_are_one():
    """Frames whose checks reach the box's level only together stay together: from the first to the last, at that level."""
    src, pool, truth = packets([(ZB, 2425e6, 5e-3), (ZB, 2425e6, 9e-3)])
    b = drawn(pool, (3e-3, 15e-3, 2424e6, 2426e6))
    assert b[0].level == Level.CONFIRMED
    em = tg.Emissions(pool)
    for u in em.units:
        em._settle(u)
        u.level = Level.VERIFIED
        u.label.level, u.label.label = Level.VERIFIED, "~" + u.label.label
    out = tg.tighten(b, em, src)
    (k,), p = places(out, tg.CHILD), next(p for p in out.pieces if p.kind == tg.CHILD)
    assert abs(k[0] - truth[0][0]) < 1e-5 and abs(k[1] - truth[1][1]) < 1e-5 and p.label.level == Level.CONFIRMED and p.label.label == b[0].label


def test_two_packets_in_one_energy_burst_are_two():
    """A detector of energy joins packets that follow closely; their decodes place each (Event.emission), and the finds that only know the burst belong to both."""
    burst = lambda: Event(1.0, 1.001, 2401.5e6, 2402.5e6, "packet")                                      # noqa: E731
    placed = [Event(1.0, 1.001, 2401.5e6, 2402.5e6, "PDU", emission=(t, t + 3e-4, 2401.5e6, 2402.5e6)) for t in (1.0, 1.0005)]
    ex = registry.verifier("bluetooth_le").extent
    rows = lambda es: [(*ex.of(e), False, False, e) for e in es]                                         # noqa: E731
    got = sorted(tg._runs_of(rows([burst(), burst(), *placed]), False, 0.0))
    assert [(round(g[0], 6), round(g[1], 6), len(g[4])) for g in got] == [(1.0, 1.0003, 3), (1.0005, 1.0008, 3)]
    assert [tuple(g[:2]) for g in tg._runs_of(rows([burst(), burst()]), False, 0.0)] == [(1.0, 1.001)]
    moved = placed[0].shifted(2.0)
    assert moved.emission[:2] == (3.0, 3.0003) and Event(0, 1, 0, 1, emission=(None, None, 0, 1)).shifted(1.0).emission == (None, None, 0, 1)


# ------------------------------------------------------------------------------------------------ files
def classify(inp, report, *extra) -> dict:
    assert cli.main(["classify", "--quick", str(inp), "--attempt-decode", "--quiet", "--report-dir", str(report), *extra]) == 0
    return load(report / "annotated" / "fm.sigmf-meta") if (report / "annotated" / "fm.sigmf-meta").exists() else {}


def table(p) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def test_the_output_of_two_stations_in_one_box(tmp_path):
    iq = recording(tmp_path, "fm", FM, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    src = fm_folder(tmp_path / "in", iq)
    j = classify(src / "fm.sigmf-meta", tmp_path / "r")
    assert an.check_file(tmp_path / "r" / "annotated" / "fm.sigmf-meta") == []
    kids = [a for a in j["annotations"] if a.get("nacw:source") == "tightened"]
    assert len(kids) == 50 and not [a for a in j["annotations"] if a.get("nacw:source") == "detector"]
    for a in kids:
        c = 0.5 * (a["core:freq_lower_edge"] + a["core:freq_upper_edge"])
        assert min(abs(c - 94.7e6), abs(c - 95.5e6)) < 1.0 and a["nacw:tight"]["stated"] == {"band": "standard"} and "argus:decode" not in a
        d, = a["nacw:detected"]
        assert (d["annotation"]["core:freq_lower_edge"], d["annotation"]["core:freq_upper_edge"], d["annotation"]["core:label"]) == (94.45e6, 95.75e6, "burst")
    rows = table(tmp_path / "r" / "lut_tight.csv")
    assert sum(r["kind"] == "tightened" for r in rows) == 50 and {a["nacw:tight"]["part"] for a in kids} == {r["part"] for r in rows if r["kind"] == "tightened"}
    # a run on that file starts from the detector's boxes again
    assert an.detector_annotations(j) == load(src / "fm.sigmf-meta")["annotations"]
    shutil.copy(tmp_path / "r" / "annotated" / "fm.sigmf-meta", src / "fm.sigmf-meta")
    assert classify(src / "fm.sigmf-meta", tmp_path / "r2")["annotations"] == j["annotations"]
    # without it: the detector's boxes, and nothing of this in the files
    k = classify(src / "fm.sigmf-meta", tmp_path / "r3", "--no-tighten")
    text = json.dumps(k)
    assert sum(a.get("nacw:source") == "detector" for a in k["annotations"]) == 25 and not (tmp_path / "r3" / "lut_tight.csv").exists()
    assert "nacw:tight" not in text and "nacw:detected" not in text and "tighten" not in text and k["global"]["nacw:run"]["schema"] == an.SCHEMA_BOXES
    assert [x["version"] for x in k["global"]["core:extensions"] if x["name"] == "nacw"] == [an.SCHEMA_BOXES]
    # what file mode decides is the same either way
    for name in ("lut_boxes.csv", "lut_emitters.csv", "lut_regions.csv"):
        a, b = table(tmp_path / "r2" / name), table(tmp_path / "r3" / name)
        assert [{k: v for k, v in r.items() if k != "sdw_seconds"} for r in a] == [{k: v for k, v in r.items() if k != "sdw_seconds"} for r in b]


# ------------------------------------------------------------------------------------------------ live
@pytest.fixture()
def live():
    return LiveClassifier(load_library(), config=LiveConfig())


def held_entry(live, eid, w, fc, level=Level.CONFIRMED, carrier=None, width=1e6):
    return live.ledger.add(Entry(eid, [Footprint(fc - 0.5 * width, fc + 0.5 * width, 50e3)], Params(fc, width), state="settled", waveform_id=w, level=level, channel=(fc, width), carrier=carrier,
                                 label=eid, confidence=0.9, look="x"))


def detection(live, i, t0, dur, lo, hi, **lab):
    d = Detection(lo, hi, t0, dur, None, 0.0, bin_hz=50e3, row_s=1e-4, look="x", det_id=i)
    live._boxes[i] = d
    live.labels[i] = DetectionLabel(i, **lab)
    if lab.get("label", "signal") != "signal":
        live._named[i] = live.labels[i]
    return d


def test_the_live_label_carries_the_same_children(live):
    a = held_entry(live, "A", "bluetooth_le", 2426e6)
    detection(live, 1, 0.010, 4e-3, 2423e6, 2429e6, label="~A", status="explained", entry_level="confirmed", explained_by=["A"])
    pk = [Event(t, t + 3e-4, 2425.5e6, 2426.5e6, "packet") for t in (0.0105, 0.0125)]
    live._tight_packets(a, "bluetooth_le", pk, 0.0, [1])
    assert live.pop_tight() == [1] and live.pop_tight() == []
    kids = live.tight_of(1)
    assert [(k["label"], k["level"], k["basis"], k["stated"]) for k in kids] == [("~A", "confirmed", "packet_here", ["time", "band"])] * 2
    assert [round(k["t0"], 6) for k in kids] == [0.0105, 0.0125] and all(abs(k["f_hi"] - k["f_lo"] - 1.05e6) < 1 for k in kids)
    # named for its channel, nothing found in it: the frequency axis alone
    detection(live, 2, 0.020, 4e-3, 2423e6, 2429e6, label="~A", status="explained", entry_level="confirmed", explained_by=["A"])
    k, = live.tight_of(2)
    assert (k["t0"], k["t1"], k["stated"], k["basis"]) == (0.020, 0.024, ["band"], "channel_entry")
    # a box that fits stays, a best guess tightens nothing, and a verified entry only where that is asked for
    detection(live, 3, 0.0105, 3e-4, 2425.45e6, 2426.55e6, label="~A", status="explained", entry_level="confirmed", explained_by=["A"])
    assert live.tight_of(3) == []
    a.level = Level.VERIFIED
    assert live.tight_of(2) == []
    live.cfg.tighten_level = "verified"
    live.labels[2].entry_level = "verified"
    assert len(live.tight_of(2)) == 1
    a.level = Level.CANDIDATE
    assert live.tight_of(2) == []
    live.cfg.tighten = False
    assert live.tight_of(1) == []


def test_two_held_channels_that_name_a_live_box(live):
    """Beside each other they are two emissions; on one place, two names for one."""
    held_entry(live, "A", "p25_phase1_lsm", 851.0e6, width=12.5e3)
    held_entry(live, "B", "p25_phase1_lsm", 851.1e6, width=12.5e3)
    held_entry(live, "C", "bluetooth_le", 2426e6)
    held_entry(live, "D", "bluetooth_classic", 2426e6)
    detection(live, 1, 0.0, 0.01, 850.9e6, 851.4e6, label="~P25", status="explained", entry_level="confirmed", explained_by=["A", "B"])
    detection(live, 2, 0.0, 0.01, 2424e6, 2428e6, label="~C|D", status="explained", entry_level="confirmed", explained_by=["C", "D"])
    assert [(k["label"], round(0.5 * (k["f_lo"] + k["f_hi"]))) for k in live.tight_of(1)] == [("~A", 851000000), ("~B", 851100000)]
    k, = live.tight_of(2)
    assert k["label"] == "~C|D" and round(k["f_hi"] - k["f_lo"]) == 1050000
    held_entry(live, "E", "bluetooth_classic", 2430e6)      # of two hop channels one sent the packet, and which is not known: one emission, somewhere in both
    detection(live, 3, 0.0, 0.01, 2418e6, 2434e6, label="~D|E", status="explained", entry_level="confirmed", explained_by=["D", "E"])
    k, = live.tight_of(3)
    assert k["label"] == "~D|E" and (k["f_lo"], k["f_hi"]) == (2425.5e6, 2430.5e6)


def test_a_live_box_over_two_carriers(live):
    held_entry(live, "C", "lte_downlink", 2137.5e6, carrier=(2137.5e6, 13.5e6)).identity["dl_bandwidth_rb"] = 75
    held_entry(live, "D", "lte_downlink", 2150e6, carrier=(2150e6, 9e6)).identity["dl_bandwidth_rb"] = 50
    detection(live, 1, 0.0, 0.01, 2120e6, 2160e6, label="signal")
    live._held_ids[1] = ["C", "D"]
    kids = live.tight_of(1)
    assert [(k["label"], round(k["f_lo"]), round(k["f_hi"]), k["t0"], k["t1"]) for k in kids] == [("~C", 2130750000, 2144250000, 0.0, 0.01), ("~D", 2145500000, 2154500000, 0.0, 0.01)]
    del live.ledger.entries["C"].identity["dl_bandwidth_rb"]      # no MIB: what is known of its width is a guess
    assert [k["label"] for k in live.tight_of(1)] == ["~D"]


def drawn_wider(boxes):
    """Every fifth box of the band's scene as a detector that overestimates draws it: four times as long, 1.5 MHz wider."""
    return [(lo - 0.7e6, hi + 0.8e6, max(0.0, t - 1.5 * d), 4 * d) if k % 5 == 0 else (lo, hi, t, d) for k, (lo, hi, t, d) in enumerate(boxes)]


def test_the_plug_in_s_labels_and_sidecars_have_the_children(lib, band, tmp_path):  # noqa: F811
    """A Bluetooth LE advertiser and an 802.15.4 network through ARGUS's cuts, some boxes too large: the children lie on the packets, the label beside them is what it is without them, and the
    follower's sidecars hold them."""
    from tests.test_live_scenario import FC as F0
    from tests.test_live_scenario import FS as R0
    x, boxes = band
    frames = cut_frames(x, R0, F0, drawn_wider(boxes))
    lp, plain = loop_of(lib), loop_of(lib, tighten=False)
    for y in (lp, plain):
        play(y, frames)
        y.changes()
    got = [y for y in lp.labels.values() if y.children]
    assert len(got) >= 5
    near = total = 0
    for y in got:
        for c in y.children:
            assert c["label"].lstrip("~") and c["level"] == "confirmed" and y.f_lo_hz - 1e5 <= 0.5 * (c["f_lo_hz"] + c["f_hi_hz"]) <= y.f_hi_hz + 1e5
            if "time" in c["stated"]:
                total += 1
                near += any(iou((c["t0_s"], c["t1_s"], 0, 1), (t, t + d, 0, 1)) > 0.8 and lo - 1e5 <= 0.5 * (c["f_lo_hz"] + c["f_hi_hz"]) <= hi + 1e5 for lo, hi, t, d in boxes)
    assert total >= 2 and near == total, (near, total)                    # (the others are named for their channel: the band alone)
    said = lambda z: sorted((y.t0_s, y.f_lo_hz, y.label, y.level, y.basis, y.waveform) for y in z.labels.values())                    # noqa: E731
    assert said(lp) == said(plain) and not any(y.children for y in plain.labels.values())
    sink, out = tmp_path / "sink", tmp_path / "out"
    for f, ss in frames.items():
        for k, s in enumerate(ss):
            write_sink(sink, [s], name=f"snip_ch0_f{f}_s{k}")
    follower(lib, sink, out, once=True, budget_fraction=50.0).run()
    assert cli.main(["check-annotations", str(out)]) == 0
    files = [load(p) for p in sorted((out / "labels").iterdir())]
    with_kids = [j for j in files if len(j["annotations"]) > 1]
    assert with_kids
    for j in with_kids:
        parent, *kids = j["annotations"]
        assert parent["core:label"] == "signal" and parent["nacw:source"] == "detector" and len(parent["nacw:tight"]["children"]) == len(kids)
        assert all(k["nacw:source"] == "tightened" and k["nacw:label_type"] != "unknown" and k["nacw:detected"] == [] for k in kids)
        assert an.detector_annotations(j) == [parent]
