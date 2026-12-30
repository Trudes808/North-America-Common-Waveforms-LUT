"""Phase 23E: file mode without a clock (nacw.pipeline.thorough). What a box is asked, what it pays, what a budget leaves, on recordings with known contents."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import Emission, Level
from nacw.pipeline import asks, cascade, limits
from nacw.pipeline import thorough as th
from nacw.pipeline.ledger import waveform_ceiling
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
    got = {w: [a.f for a in plan.asks(w, [0])] for w in ("wifi_he_80211ax", "wifi_ht_80211n")}
    assert set(got) <= set(plan.main) and 2412e6 in got["wifi_he_80211ax"] and 2412e6 in got["wifi_ht_80211n"]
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
        h = 0.5 * th.width_of(ver)                             # the emission the comb hands over
        (v0, d0), (v1, d1) = (cascade.run_stages(wid, Emission(source=src, f_lo=x - h, f_hi=x + h)) for x in (c.fc_hz, f))
        assert v0.verified and v1.verified and d1.integrity_bits >= 0.8 * d0.integrity_bits
        assert d0.integrity_bits > 0 or waveform_ceiling(wid) == Level.VERIFIED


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
    assert said["ieee802154_oqpsk"] == "confirmed" and said["bluetooth_classic"] == "refused" and b.unasked == ["expresslrs_2g4:best_guess_only"] and "expresslrs_2g4" not in said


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
    assert "ieee802154_oqpsk" in left and {w for w in b.unasked if ":" not in w} == set(left) and not cap["combed"].stats["asks"]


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


def test_the_command_writes_what_was_asked_and_quick_mode_nothing_of_it(tmp_path):
    """Without an option every possibility is gone through: run.json, the columns and the annotations say what was asked and keep to the schema, and --thorough, the old spelling, changes nothing.
    With --quick there is no trace of them, and every file says which mode wrote it."""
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
    for name, more in (("plain", ["--quick", "--attempt-decode"]), ("all", []), ("old", ["--thorough"]), ("none", ["--time-budget", "0"])):
        out = tmp_path / name
        assert cli.main(["classify", str(m), "--quiet", "--report-dir", str(out), *more]) == 0
        a = out / "annotated" / "z.sigmf-meta"
        assert annotation.check_file(a) == []
        with open(out / "lut_boxes.csv", newline="") as f:
            row = next(csv.DictReader(f))
        mode = "quick" if name == "plain" else "thorough"
        assert json.loads(a.read_text())["global"]["nacw:run"]["options"]["mode"] == json.loads((out / "lut_summary.json").read_text())["mode"] == mode
        if name == "plain":
            assert "attempts" not in row and not (out / "run.json").exists() and '"thorough"' not in a.read_text() and '"thorough"' not in (out / "lut_summary.json").read_text()
            continue
        run = json.loads((out / "run.json").read_text())["thorough"]["captures"]["z"]
        assert ("ieee802154_oqpsk:confirmed" in row["attempts"], "ieee802154_oqpsk" in row["unasked"], "ieee802154_oqpsk" in run["unasked"]) == ((True, False, False) if name != "none" else (False, True, True))
    assert (tmp_path / "old" / "lut_boxes.csv").read_bytes() == (tmp_path / "all" / "lut_boxes.csv").read_bytes()


# ------------------------------------------------------------------------------------------------ the bands the mode keeps out of (nacw.pipeline.limits): planned on made-up boxes, no samples
def spots(lo, hi):
    """Boxes in, over and at the edges of a band."""
    w = hi - lo
    return [box(lo + a * w, lo + b * w, 0.0, 0.05, tid=k) for k, (a, b) in enumerate([(0.0, 1.0), (0.3, 0.5), (0.61, 0.612), (0.4, 0.40002), (-0.01, 0.01), (0.99, 1.01), (-0.02, 1.02)])]


LOOKS = [(lo, hi, fc, rate) for lo, hi in limits.BANDS for fc, rate in ((0.5 * (lo + hi), 1.2 * (hi - lo)), (hi, 491.52e6))]


def everywhere(library, lo, hi):
    """The library with one record more, which puts every waveform there is, cells and stations too, into [lo, hi] and 20 MHz to each side."""
    e = {"id": "made_up", "label": "made up", "waveforms": sorted(registry.available("verify")), "freq_ranges_hz": [(lo - 20e6, hi + 20e6)]}
    return {**library, "entries": [*library["entries"], e]}


def touching(asked):
    return [a for a in asked if limits.barred(a.waveform, a.f_lo, a.f_hi)]


@pytest.mark.parametrize("lo,hi,fc,rate", LOOKS)
@pytest.mark.parametrize("more", (False, True), ids=("the records as they are", "every waveform put there"))
def test_no_ask_is_planned_in_the_bands_kept_out_of(library, more, lo, hi, fc, rate):
    """Every way the comb plans an ask, on boxes in, over and at the edges of the band. No sample may be read: `Band.extract` raises, and so a box is not even cut to look for its pieces there."""
    lib = everywhere(library, lo, hi) if more else library
    boxes = [b for b in spots(lo, hi) if b[2] >= lo and b[3] <= hi]
    plan = th.Plan(Band(fc, rate), lib, boxes, asks.Notes())
    got = {w: plan.asks(w, list(range(len(boxes)))) for w in [*plan.main, *plan.riders]}
    assert not touching(a for xs in got.values() for a in xs)
    row = next(x for x in limits.LIMITS if x.f_lo == lo)
    here = {a.waveform for xs in got.values() for a in xs if a.f_lo < hi and a.f_hi > lo}
    assert here <= set(row.allowed)
    if lo == 960e6:
        assert here == set(row.allowed)                        # what the table allows is asked as before
        assert {a.f for a in got["uat_978"]} == {978e6} and {a.f for a in got["mode_s_adsb_1090"]} == {1090e6}
    if more:
        dropped = {w for w in got if plan.limited.get(w)}
        assert dropped >= {"analog_video_fpv", "lora_us915", "nr_ul"} and all(plan.limited_in[k] for k in range(len(boxes)))


@pytest.mark.parametrize("lo,hi,fc,rate", LOOKS)
def test_stations_cells_and_bursts_on_their_own_time_are_not_asked_there_either(library, monkeypatch, lo, hi, fc, rate):
    """The two other ways in: the search of seldom drawn channels (find_rare) and a box's own time. Their stage calls are replaced by a list of the channels asked."""
    from types import SimpleNamespace

    from nacw.pipeline import emitters as em
    lib, boxes, src = everywhere(library, lo, hi), spots(lo, hi), Band(fc, rate)
    asked = []
    monkeypatch.setattr(em, "Spectrum", lambda *_: SimpleNamespace(mean_db=lambda *_: 0.0))
    monkeypatch.setattr(em, "fm_peak_in", lambda *_: True)
    monkeypatch.setattr(em, "_run", lambda w, c, cs, *a, **k: asked.extend((w, f - 0.5 * em.BAND[w], f + 0.5 * em.BAND[w]) for f in cs) or [])
    monkeypatch.setattr(em, "_lte", lambda c, bands, *a: asked.extend(("lte_downlink", *b) for b in bands) or [])
    monkeypatch.setattr(em, "_nr", lambda c, bands, *a: asked.extend(("nr_fr1_dl", a, max(b, a + 4e6)) for a, b in bands) or [])
    tracks = [SimpleNamespace(regions=[b[5]], tid=k) for k, b in enumerate(boxes)]
    _, _, n, lost = em.find_rare(src, tracks, [], lib, [(0.0, 1.0)], 5)
    assert lost.get("nr_fr1_dl") and lost.get("lte_downlink") and not [x for x in asked if limits.barred(*x)]
    plan = th.Plan(src, lib, boxes, asks.Notes())
    monkeypatch.setattr(th, "_look", lambda s, w, a, b, *_: asked.append((w, a, b)) or (registry.verifier(w).skipped("not run"), None))
    late = th.own_time(src, lib, boxes, [(ROW, 8e3)] * len(boxes), list(range(len(boxes))), set(), [(0.0, 1.0)], [], th.Budget(), {"seconds_by_waveform": __import__("collections").defaultdict(float)}, plan)
    assert not touching(late) and not [x for x in asked if limits.barred(*x)]
    assert "nr_fr1_dl" in plan.limited_in[0] and "nr_fr1_dl" in plan.limited_in[1]


def test_a_verifier_tuned_into_a_band_kept_out_of_is_not_asked(library, monkeypatch):
    """A verifier added later with channels of its own there: known places are asked box or no box, but not here; nor UAT on another channel than its own."""
    ver = type(registry.verifier("zwave_lr_912"))()
    ver.centre_rule = "set:3500e6,3560e6:0.7e6"
    uat = type(registry.verifier("uat_978"))()
    uat.centre_rule = "set:978e6,1100e6"
    real = registry.verifier
    monkeypatch.setattr(registry, "verifier", lambda w: ver if w == "zwave_lr_912" else uat if w == "uat_978" else real(w))
    e = {"id": "made_up", "label": "x", "waveforms": ["zwave_lr_912", "uat_978"], "freq_ranges_hz": [(3400e6, 3600e6), (960e6, 1215e6)]}
    lib = {**library, "entries": [*library["entries"], e]}
    plan = th.Plan(Band(3500e6, 200e6), lib, [box(3480e6, 3520e6)], asks.Notes())
    assert [a.f for a in plan.asks("zwave_lr_912", [0])] == [3560e6] and plan.limited == {"zwave_lr_912": {3500000000}} and plan.limited_in == {0: {"zwave_lr_912"}}
    plan = th.Plan(Band(1080e6, 240e6), lib, [box(1099e6, 1101e6)], asks.Notes())
    assert [a.f for a in plan.asks("uat_978", [0])] == [978e6] and plan.limited["uat_978"] == {1100000000}


def test_the_table_is_the_projects_rule():
    assert limits.BANDS == ((225e6, 400e6), (960e6, 1215e6), (1215e6, 1400e6), (3450e6, 3550e6))
    assert [sorted(x.allowed) for x in limits.LIMITS] == [[], ["dme", "mode_s_adsb_1090", "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "uat_978", "uat_978_ground_uplink"], [], []]
    assert limits.outside("nr_ul", [(3400e6, 3600e6)]) == [(3400e6, 3450e6), (3550e6, 3600e6)] and limits.outside("dme", [(962e6, 1213e6)]) == [(962e6, 1213e6)]
    assert limits.barred("nr_ul", 3549e6, 3551e6) and not limits.barred("nr_ul", 3550e6, 3560e6) and limits.barred("uat_978", 1000e6, 1001e6) and not limits.barred("dme", 1000e6, 1001e6)


def test_the_caps_on_tracks_stay_in_those_bands():
    """No cap holds a track back in this mode; in the bands of the table the default's does."""
    f = [100e6, 3500e6, 3501e6, 101e6, 1300e6, 102e6]
    assert limits.within(f, 2) == f[:2] and limits.within(f, 2, lambda x: not limits.touches(x, x + 1e4)) == [100e6, 3500e6, 101e6, 102e6]


# ------------------------------------------------------------------------------------------------ the ids of the integrated tree
def test_an_id_that_cannot_verify_is_not_asked(library):
    """ExpressLRS stops at a best guess by design: whatever its test says names nothing, so it is no question (and no share of the price) of the comb."""
    plan = th.Plan(Band(915e6, 30e6), library, [box(910e6, 916e6)], asks.Notes())
    assert "expresslrs_900" not in plan.main and "expresslrs_900" not in plan.riders and "expresslrs_900" in plan.guesses and "lora_us915" in plan.main
    assert all(waveform_ceiling(w) >= Level.VERIFIED for w in [*plan.main, *plan.riders])


def test_every_built_id_has_a_way_in(library):
    """Each of the ids is the comb's in some band of its records, or the emitter search's (stations and cells, what rides on them), or cannot verify."""
    left = set()
    for w in registry.available("verify"):
        es = [e for e in library["entries"] if w in [*(e.get("waveforms") or []), *(e.get("coexist") or [])]]
        lo, hi = es[0]["freq_ranges_hz"][0]
        plan = th.Plan(Band(0.5 * (lo + hi), max(1.5 * (hi - lo), 60e6)), library, [], asks.Notes())
        if not (w in plan.main or w in plan.riders or w in th.ON_CARRIERS or w in plan.guesses):
            left.add(w)
    assert not left


def test_what_the_emitter_search_went_through_is_not_asked_again(library):
    """Signals under the noise are asked on their channel by the emitter search, box or no box, and explain no box; a hopper all of whose channels it searched is not asked beside them."""
    notes = asks.Notes()
    plan = th.Plan(Band(1575e6, 20e6), library, [box(1570e6, 1580e6)], notes)
    assert [(a.f, a.boxes, a.known) for a in plan.asks("gps_l1_ca", [0])] == [(1575.42e6, [], True)]
    notes.add("gps_l1_ca", None, [1575.42e6], 2e6)
    assert plan.asks("gps_l1_ca", [0]) == []
    notes.add("neptune_r900", None, [911e6], 131e3)
    assert th.Plan(Band(915e6, 30e6), library, [box(912e6, 912.1e6)], notes).asks("neptune_r900", [0]) == []


def test_known_places_are_asked_without_a_box(library):
    plan = th.Plan(Band(113e6, 20e6), library, [], asks.Notes())
    got = plan.asks("vor", [])
    assert len(got) == 160 and all(a.known and not a.boxes for a in got)
    th.charge(got)
    assert {a.looks for a in got} == {th.ROUNDS * 160}


def test_the_channels_at_the_edge_that_the_emitter_search_leaves_out_are_asked(library):
    """DroneID is searched box or no box, but not on a channel whose cut the recording just fails to hold; the comb asks that one, since the emission itself is in."""
    src, notes = Band(2437e6, 85e6), asks.Notes()
    ver = registry.verifier("dji_droneid_ocusync")
    inside = [f for f in ver.raster_hz if abs(f - src.fc) + 0.5 * ver.bandwidth_hz <= 0.49 * src.rate]
    notes.add("dji_droneid_ocusync", None, inside, 9e6)
    left = [a.f for a in th.Plan(src, library, [box(2396e6, 2478e6)], notes).asks("dji_droneid_ocusync", [0])]
    assert left == [2474.5e6] and not set(left) & set(inside)


@pytest.mark.parametrize("option", (["--quick", "--attempt-decode"], [], ["--split-wide", "--quick", "--attempt-decode"], ["--no-write"]), ids=("quick", "default", "split-wide", "no-write"))
def test_a_folder_run_keeps_no_recording(tmp_path, monkeypatch, option):
    """When a capture of a folder is done its samples go: none of the recordings opened is alive when the next one starts."""
    import json
    import weakref

    from nacw import cli
    from nacw.core.capture import CaptureIQ
    fc, opened, left = 2440e6, [], []
    for k in range(3):
        p, (d,) = scene(tmp_path, fc, [("ieee802154_oqpsk", 2440e6, 0.05, 15)], dur=0.1, seed=k, name=f"f{k}")
        meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": FS, "core:version": "1.0.0"}, "captures": [{"core:sample_start": 0, "core:frequency": fc}],
                "annotations": [{"core:sample_start": int(0.045 * FS), "core:sample_count": int((0.005 + 3 * d) * FS), "core:freq_lower_edge": fc - 3.7e6, "core:freq_upper_edge": fc + 3.7e6,
                                 "core:label": "signal"}]}
        p.with_suffix(".sigmf-meta").write_text(json.dumps(meta))
    init, go = CaptureIQ.__init__, cascade.let_go
    monkeypatch.setattr(CaptureIQ, "__init__", lambda s, *a, **k: (init(s, *a, **k), opened.append(weakref.ref(s)))[0])
    monkeypatch.setattr(cascade, "let_go", lambda cap: (go(cap), left.append(sum(r() is not None for r in opened)))[0])
    assert cli.main(["classify", str(tmp_path), "--quiet", "--report-dir", str(tmp_path / "out"), *option]) == 0
    assert len(opened) >= 3 and left == [0, 0, 0]


# ------------------------------------------------------------------------------------------------ the two modes of the command (2026-12-29: thorough is what it does, --quick what it did)
# Every option of `nacw classify` and how it stands to the two modes. A new option has to be put here, or test_every_option_... fails: decide first.
BOTH = {"input", "library", "manifest", "masks", "cols", "select", "no_measure", "in_place", "no_write", "out_dir", "no_added_regions", "no_tighten", "tighten_level", "margin", "report_dir", "no_box_estimates",
        "no_emitters", "no_artefacts", "receiver_profile", "measure", "stages", "ladder", "data_root", "split_wide", "quiet"}
QUICK = {"max_tracks": ["--max-tracks", "10"], "max_decode_tracks": ["--max-decode-tracks", "10"], "band_evidence": ["--band-evidence"], "first_part_only": ["--first-part-only"]}      # an error without --quick
DEFAULT = {"time_budget": ["--time-budget", "5"]}                  # an error with --quick
ALWAYS_ON = {"attempt_decode"}                                      # done anyway in the default; --quick stops after stage 1 without it
CHOOSES = {"quick", "thorough"}


def parser():
    import argparse

    from nacw import cli
    p = argparse.ArgumentParser()
    cli.add_classify(p.add_subparsers(dest="command"))
    return p


def test_every_option_says_how_it_stands_to_the_two_modes(capsys):
    from nacw import cli
    p = parser()
    groups = [BOTH, set(QUICK), set(DEFAULT), ALWAYS_ON, CHOOSES]
    have = set(vars(p.parse_args(["classify", "x"]))) - {"command", "func", "_parser"}
    assert have == set().union(*groups) and sum(map(len, groups)) == len(have), have ^ set().union(*groups)
    assert set(cli.QUICK_ONLY) == set(QUICK)
    for more, fine in [(x, ["--quick"]) for x in QUICK.values()] + [(x, []) for x in DEFAULT.values()]:
        cli.settle_mode(p.parse_args(["classify", "x", *more, *fine]))
        with pytest.raises(SystemExit):
            cli.settle_mode(p.parse_args(["classify", "x", *more, *([] if fine else ["--quick"])]))
        assert "--quick" in capsys.readouterr().err.splitlines()[-1]
    with pytest.raises(SystemExit):
        p.parse_args(["classify", "x", "--quick", "--thorough"])


def test_what_the_modes_hand_on():
    """--quick leaves the options what they were: caps of 600 and 400, stage 1 alone without --attempt-decode. A cap of 0 is a cap."""
    from nacw import cli
    p = parser()

    def options(*more):
        a = p.parse_args(["classify", "x", *more])
        cli.settle_mode(a)
        return cli.label_options(a)
    q, d = options("--quick"), options()
    assert (q["mode"], q["attempt_decode"], q["max_tracks"], q["max_decode_tracks"]) == ("quick", False, 600, 400) and "time_budget_s" not in q
    assert (d["mode"], d["attempt_decode"], d["time_budget_s"]) == ("thorough", True, 0) and options("--thorough") == d == options("--attempt-decode")
    assert options("--quick", "--attempt-decode")["attempt_decode"] and options("--quick", "--max-tracks", "0")["max_tracks"] == 0


def test_files_written_before_the_mode_was_recorded_still_validate():
    from nacw.core import annotation
    old = annotation.run_info("t", {"entries": []}, {}, {"attempt_decode": True})
    for o in ({"attempt_decode": True}, {"attempt_decode": True, "thorough": True, "time_budget_s": 0}, {"mode": "quick"}, {"mode": "thorough"}):
        meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 1.0, "core:version": "1.0.0", "core:extensions": [], "nacw:run": {**old, "options": o}}, "captures": [], "annotations": []}
        said = [x for x in annotation.check_meta(meta) if "options" in x or "mode" in x]
        assert not said, said
    meta["global"]["nacw:run"]["options"] = {"mode": "slow"}
    assert any("mode" in x for x in annotation.check_meta(meta))


def test_a_wide_downlink_silent_in_its_short_pieces_is_not_read_whole(library, monkeypatch):
    """OcuSync's and Lightbridge's downlinks are asked in four short pieces of the recording on every channel by the emitter search; the comb asks no channel again that was silent in them (2026-12-29:
    none of the finds on DroneDetect V2 lay on such a channel, and reading them whole took half of the comb's time at 200 MSps)."""
    from types import SimpleNamespace

    from nacw.pipeline import emitters as em
    w, src, notes = "dji_ocusync_link", Band(2440e6, 60e6), asks.Notes()
    src.backend, src.window = "numpy", None
    monkeypatch.setattr(em, "_answering", lambda *a: [])
    with asks.noting(notes):
        assert em._pulsed(src, [SimpleNamespace(regions=[box(2430e6, 2450e6)[5]])], {w: [{"freq_ranges_hz": [(2400e6, 2483.5e6)]}]}, None) == []
    named = [f for f in em.PULSED[w] if abs(f - src.fc) + 0.5 * registry.verifier(w).bandwidth_hz <= 0.49 * src.rate]
    assert len(named) > 10 and all(notes.asked(w, f, 1.0) for f in named)
    left = [a.f for a in th.Plan(src, library, [box(2412e6, 2468e6)], notes).asks(w, [0])]
    assert not set(left) & set(named)
    assert th.Plan(src, library, [box(2412e6, 2468e6)], asks.Notes()).asks(w, [0])
