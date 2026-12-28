"""Phase 23E: file mode without a clock (nacw.pipeline.thorough). What a box is asked, what it pays, what a budget leaves, on recordings with known contents."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import Emission, Level
from nacw.pipeline import asks, cascade
from nacw.pipeline import thorough as th
from nacw.synth.waveforms._base import on_power, resample_complex

FS, FRAME, ROW = 8e6, 0.02, 0.02 / 512


@pytest.fixture(scope="module")
def library():
    return load_library()


class Band:
    """A recording's place without samples."""

    def __init__(self, fc, rate):
        self.fc, self.rate, self.n, self.n_total, self.duration = fc, rate, 1, 1, 1.0

    def extract(self, *a, **k):
        raise AssertionError("no samples are needed to plan these")


def box(f_lo, f_hi, t0=0.0, t1=0.02, tid=0):
    return t0, t1, f_lo, f_hi, tid, Region("x", f_lo, f_hi, t0, t1 - t0, 0, FS, 0.0, 8e3, ROW, FRAME)


def scene(tmp_path, fc, bursts, dur=0.3, seed=1, name="s"):
    """bursts: [(waveform, f, t0, snr dB in the sample rate)]; returns the path and the seconds each burst lasts."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5)).astype(np.complex64)
    lens = []
    for w, f, t0, snr in bursts:
        sy = registry.synth(w)
        y = resample_complex(np.asarray(sy.frames(rng)[0], dtype=np.complex64), sy.fs, FS)
        i = int(t0 * FS)
        y = y[: n - i] * math.sqrt(10 ** (snr / 10) / on_power(y))
        x[i: i + len(y)] += (y * np.exp(2j * np.pi * (f - fc) * np.arange(i, i + len(y)) / FS)).astype(np.complex64)
        lens.append(len(y) / FS)
    p = tmp_path / f"{name}.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    return p, lens


def classify(p, fc, boxes, library, dur=0.3, **kw):
    regs = [Region("s", lo, hi, a, b - a, int(a / FRAME), FS, fc, 8e3, ROW, FRAME) for a, b, lo, hi in boxes]
    cap = {"regions": regs, "n_frames": int(dur / FRAME), "data_path": p, "dtype": "cf32_le", "rate": FS, "fc": fc, "observed": [(0.0, dur)]}
    tracks, rows, _, _ = cascade.run_capture("s", cap, library, 0.10, quiet=True, attempt_decode=True, **kw)
    return tracks, rows, cap


def bs(rows):
    return [b for r in rows for b in r["_boxes"]]


# ------------------------------------------------------------------------------------------------ the plan
def test_every_verifier_has_places(library):
    """An id is searched by what it declares already: for each built id of a record that lies in some band, the comb or the emitter search has a way to its channels."""
    src = Band(1e9, 2e6)
    kinds = {w: th.kind_of(registry.verifier(w), src, [(1e9 - 1e6, 1e9 + 1e6)]) for w in registry.available("verify")}
    assert set(kinds.values()) <= {"fixed", "centres", "all", "band", "energy"}
    assert kinds["mode_s_adsb_1090"] == "fixed" and kinds["ieee802154_oqpsk"] == "centres"
    assert th.kind_of(registry.verifier("ism900_fhss_beacon_a"), Band(915e6, 30e6), [(902e6, 928e6)]) == "all"
    assert kinds["itron_ert"] == kinds["lmr_analog_nbfm"] == "energy" and kinds["lte_ul"] == "band"


def test_a_plan_of_its_own_goes_beyond_the_records_of_the_band(library):
    """802.11ax at 2.4 GHz: no record of the band lists it, its channel plan holds the place; and a rule without a plan (a tuner that takes any centre) does not count as one."""
    plan = th.Plan(Band(2440e6, 80e6), library, [box(2402e6, 2422e6)], asks.Notes())
    got = {w: [a.f for a in plan.asks(w, [0])] for w in plan.main}
    assert 2412e6 in got["wifi_he_80211ax"] and 2412e6 in got["wifi_ht_80211n"]
    assert plan.entry("wifi_he_80211ax", 2412e6)["id"] == "wifi_2g4"
    assert not th.plan_of_its_own(registry.verifier("lmr_analog_nbfm"), Band(150e6, 8e6))
    assert not th.Plan(Band(1.3e9, 80e6), library, [], asks.Notes()).main.get("wifi_he_80211ax")


def test_the_raster_inside_a_wide_box(library):
    plan = th.Plan(Band(2440e6, 80e6), library, [box(2409.6e6, 2415.4e6)], asks.Notes())
    assert [a.f for a in plan.asks("bluetooth_classic", [0])] == [2410e6, 2411e6, 2412e6, 2413e6, 2414e6, 2415e6]
    assert [a.f for a in plan.asks("bluetooth_le_data", [0])] == [2410e6, 2412e6, 2414e6]


@pytest.mark.parametrize("wid", sorted(th.TOLERANCE))
def test_off_its_centre_by_the_tolerance_stated(wid):
    from nacw.core.capture import SnippetSource
    ver = registry.verifier(wid)
    for k in range(2):
        c = registry.synth(wid).case(np.random.default_rng(100 + k), 20.0)
        fs = max(4 * ver.bandwidth_hz, c.fs)
        src = SnippetSource(c.iq if fs == c.fs else resample_complex(c.iq, c.fs, fs), fs, c.fc_hz)
        f = c.fc_hz + th.tolerance(ver) * (1 if k else -1)
        bits = [cascade.run_stages(wid, Emission(source=src, f_lo=x - 5e3, f_hi=x + 5e3))[1].integrity_bits for x in (c.fc_hz, f)]
        assert bits[1] >= 0.8 * bits[0] > 0


def test_a_recording_of_one_channel_holds_that_channel(library):
    plan = th.Plan(Band(2442e6, 20e6), library, [box(2432e6, 2452e6)], asks.Notes())
    assert 2442e6 in [a.f for a in plan.asks("wifi_he_80211ax", [0])]


def test_a_channel_searched_before_is_not_asked_again(library):
    notes = asks.Notes()
    plan = th.Plan(Band(2440e6, 80e6), library, [box(2409.6e6, 2415.4e6)], notes)
    notes.add("bluetooth_classic", None, [2412e6], 1e6)
    assert 2412e6 not in [a.f for a in plan.asks("bluetooth_classic", [0])]


def test_a_search_of_one_window_is_not_one_of_the_recording():
    class Part:
        n, n_total, start = 10, 30, 0
    notes = asks.Notes(3)
    for start in (0, 10):
        Part.start = start
        notes.add("ais", Part, [162e6], 25e3)
    assert not notes.asked("ais", 162e6, 1.0)
    Part.start = 20
    notes.add("ais", Part, [162e6], 25e3)
    assert notes.asked("ais", 162e6, 1.0)


def test_what_a_find_pays_for():
    """W waveforms times c channels of the box that is asked most: the chances of all of a box's asks add up to no more than one ask's."""
    a = [th.Ask("a", {}, f, 0, 0, [0]) for f in (1.0, 2.0, 3.0)] + [th.Ask("b", {}, 1.0, 0, 0, [0, 1])]
    th.charge(a)
    assert [x.looks for x in a] == [6 * th.ROUNDS] * 3 + [2 * th.ROUNDS]
    for k in (0, 1):
        assert sum(1 / x.looks for x in a if k in x.boxes) <= 1 / th.ROUNDS + 1e-9


# ------------------------------------------------------------------------------------------------ recordings
def test_a_packet_in_a_box_four_times_too_wide(tmp_path, library):
    """802.15.4 in a box of 7.4 MHz: the default asks nothing that fits, the comb finds it on its channel; the box lists it and what was asked in vain."""
    fc = 2440e6
    p, (d,) = scene(tmp_path, fc, [("ieee802154_oqpsk", 2440e6, 0.05, 15)])
    wide = [(0.045, 0.05 + 3 * d, fc - 3.7e6, fc + 3.7e6)]
    _, rows, cap = classify(p, fc, wide, library)
    assert not bs(rows)[0].contains and bs(rows)[0].attempts is None
    _, rows, cap = classify(p, fc, wide, library, thorough=th.Budget())
    b = bs(rows)[0]
    assert (b.contains and b.contains[0][:2] == ("ieee802154_oqpsk", Level.CONFIRMED)) or (b.waveform, b.level) == ("ieee802154_oqpsk", Level.CONFIRMED)
    said = dict(b.attempts)
    assert said["ieee802154_oqpsk"] == "confirmed" and said["bluetooth_classic"] == "refused" and not b.unasked


def test_a_second_emitter_under_a_confirmed_one_is_asked_for(tmp_path, library):
    """A box one confirmed packet fits is explained, and is asked everything else all the same, last; its name stays."""
    fc = 2425e6
    p, (d,) = scene(tmp_path, fc, [("ieee802154_oqpsk", 2425e6, 0.05, 25)])
    _, rows, cap = classify(p, fc, [(0.0495, 0.0505 + d, 2425e6 - 1.4e6, 2425e6 + 1.4e6)], library)
    e = max((e for it in cap["box_stats"]["_ctx"]["pool"].items for e in it.d.events), key=lambda e: e.t1 - e.t0)
    here = [(e.t0 - ROW, e.t1 + ROW, 2425e6 - 1.4e6, 2425e6 + 1.4e6)]
    _, rows, cap = classify(p, fc, here, library, thorough=th.Budget())
    b, stats = bs(rows)[0], cap["combed"].stats
    assert b.level == Level.CONFIRMED and b.waveform == "ieee802154_oqpsk" and stats["left_open"] == 0 and stats["asks_under_confirmed"] > 0
    assert {(w, x) for w, x in b.attempts if w != "ieee802154_oqpsk"} >= {("bluetooth_le", "refused"), ("bluetooth_classic", "refused"), ("bluetooth_le_data", "refused")}


def test_what_lies_under_a_confirmed_box_never_takes_its_name():
    """Results of the last round come into the pool in a role that ranks behind the ladder's and the comb's at the same level."""
    from nacw.core.types import DemodResult, Event, VerifyResult
    from nacw.pipeline.boxes import ResultPool, label_boxes
    from types import SimpleNamespace
    pool = ResultPool()
    r = Region("x", 0.0, 1e6, 0.0, 0.01, 0, FS, 0.0, 8e3, ROW, FRAME)
    for w, role in (("bluetooth_classic", "under"), ("ieee802154_oqpsk", "ladder")):
        ev = [Event(0.001, 0.009, 0.1e6, 0.9e6, log10_p=-30.0)]
        pool.add(w, {"id": w, "label": w}, VerifyResult(w, attempted=True, verified=True, log10_pfa=-20.0, events=ev, search={"n": 1}), DemodResult(w, ok=True, integrity_bits=50.0, events=ev, search={}), role)
    t = SimpleNamespace(tid=0, regions=[r], core=[r], f_lo=0.0, f_hi=1e6)
    b = label_boxes([t], [{"track": 0, "level": "detected", "estimate": "signal", "_class": None}], pool, [(0.0, 0.3)])[0][0]
    assert b.waveform == "ieee802154_oqpsk" and [w for w, _ in b.also] == ["bluetooth_classic"]


def test_a_budget_that_is_over_says_what_it_left(tmp_path, library):
    fc = 2440e6
    p, (d,) = scene(tmp_path, fc, [("ieee802154_oqpsk", 2440e6, 0.05, 15)])
    _, rows, cap = classify(p, fc, [(0.045, 0.05 + 3 * d, fc - 3.7e6, fc + 3.7e6)], library, thorough=th.Budget(0.0))
    b, left = bs(rows)[0], cap["combed"].stats["unasked"]
    assert "ieee802154_oqpsk" in left and set(b.unasked) == {w for w in left} and not cap["combed"].stats["asks"]


def lte(tmp_path, library, on, boxes, extra=(), name="lte"):
    """An LTE downlink that is on in the stretches `on`, at 15 dB."""
    fc, dur = 2140e6, 0.3
    rng = np.random.default_rng(3)
    n = int(dur * FS)
    sy = registry.synth("lte_downlink")
    y, m = [], 0
    while m < n:
        c = resample_complex(np.asarray(sy.frames(rng)[0], dtype=np.complex64), sy.fs, FS)
        y.append(c)
        m += len(c)
    y = np.concatenate(y)[:n]
    y *= math.sqrt(10 ** 1.5 / on_power(y))
    t = np.arange(n) / FS
    keyed = np.zeros(n, dtype=bool)
    for a, b in on:
        keyed |= (t >= a) & (t < b)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5) + y * keyed
    for a, b, amp in extra:                                  # flat noise-like bursts over the same band
        z = np.fft.ifft(np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (np.abs(np.fft.fftfreq(n, 1 / FS)) < 0.7e6))
        x += amp * z / np.sqrt(np.mean(np.abs(z) ** 2)) * ((t >= a) & (t < b))
    p = tmp_path / f"{name}.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    return classify(p, fc, [(a, b, fc - 0.7e6, fc + 0.7e6) for a, b in boxes], library, thorough=th.Budget())


def test_a_cell_that_sends_in_bursts(tmp_path, library):
    """20 ms of LTE is a fifth of the window its test looks at; asked on its own time the box is LTE's."""
    _, rows, cap = lte(tmp_path, library, [(0.1, 0.12)], [(0.1, 0.12)])
    b = bs(rows)[0]
    assert b.waveform == "lte_downlink" and b.level >= Level.VERIFIED, (b, cap["combed"].stats)


def test_a_cell_that_sends_in_bursts_owns_no_band(tmp_path, library):
    """Found on its channel by the search for seldom drawn stations, it is no emitter that is always on: another burst in its band stays open."""
    _, rows, cap = lte(tmp_path, library, [(0.02, 0.05)], [(0.02, 0.05), (0.2, 0.205)], [(0.2, 0.205, 5.0)], "burst")
    b = sorted(bs(rows), key=lambda b: b.region.t0)[-1]
    assert b.level < Level.VERIFIED and "emitter" not in b.how, b
    assert not [e for e in cap["emitters"] if e.waveform == "lte_downlink" and e.source == "search"]


def test_a_burst_over_a_cell_that_is_always_on_is_not_the_cell(tmp_path, library):
    """The same box over a carrier that is on all the time: the carrier shows beside the box as well, so what was found in it names nothing."""
    _, rows, cap = lte(tmp_path, library, [(0.0, 0.3)], [(0.1, 0.12)], [(0.1, 0.12, 6.0)], "always")
    b = bs(rows)[0]
    assert b.waveform != "lte_downlink" or b.level < Level.VERIFIED, (b, cap["combed"].stats)


def test_noise_in_every_band_names_nothing(tmp_path, library):
    """Boxes of noise, asked everything there is: nothing verified."""
    for i, fc in enumerate((2440e6, 915e6, 155e6, 460e6, 1925e6)):
        p, _ = scene(tmp_path, fc, [], seed=20 + i, name=f"n{i}")
        _, rows, cap = classify(p, fc, [(0.02, 0.06, fc - 2.2e6, fc - 0.2e6), (0.1, 0.13, fc + 0.4e6, fc + 0.6e6), (0.2, 0.22, fc - 3e6, fc + 3e6)], library, thorough=th.Budget())
        assert all(b.level < Level.VERIFIED and not b.contains for b in bs(rows)) and not cap["combed"].stats["found"]
        assert all({x for _, x in b.attempts} <= {"refused", "absent"} and b.attempts for b in bs(rows) if fc != 1925e6), fc


def test_the_command_writes_what_was_asked_and_nothing_new_without_the_option(tmp_path):
    """run.json, the columns and the annotations of --thorough keep to the schema; without it there is no trace of them."""
    import csv
    import json

    from nacw import cli
    from nacw.core import annotation
    fc = 2440e6
    p, (d,) = scene(tmp_path, fc, [("ieee802154_oqpsk", 2440e6, 0.05, 15)], dur=0.1, name="z")
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": FS, "core:version": "1.0.0"}, "captures": [{"core:sample_start": 0, "core:frequency": fc}],
            "annotations": [{"core:sample_start": int(0.045 * FS), "core:sample_count": int((0.005 + 3 * d) * FS), "core:freq_lower_edge": fc - 3.7e6, "core:freq_upper_edge": fc + 3.7e6,
                             "core:label": "signal"}]}
    m = p.with_suffix(".sigmf-meta")
    m.write_text(json.dumps(meta))
    for name, more in (("plain", ["--attempt-decode"]), ("all", ["--thorough"]), ("none", ["--thorough", "--time-budget", "0"])):
        out = tmp_path / name
        assert cli.main(["classify", str(m), "--quiet", "--report-dir", str(out), *more]) == 0
        a = out / "annotated" / "z.sigmf-meta"
        assert annotation.check_file(a) == []
        with open(out / "lut_boxes.csv", newline="") as f:
            row = next(csv.DictReader(f))
        if name == "plain":
            assert "attempts" not in row and not (out / "run.json").exists() and '"thorough"' not in a.read_text() and '"thorough"' not in (out / "lut_summary.json").read_text()
            continue
        run = json.loads((out / "run.json").read_text())["thorough"]["captures"]["z"]
        assert ("ieee802154_oqpsk:confirmed" in row["attempts"], "ieee802154_oqpsk" in row["unasked"], "ieee802154_oqpsk" in run["unasked"]) == ((True, False, False) if name == "all" else (False, True, True))
    with pytest.raises(SystemExit):
        cli.main(["classify", str(m), "--time-budget", "5"])
