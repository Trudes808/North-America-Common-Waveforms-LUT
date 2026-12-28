"""How the live loop takes in new detections (pipeline.intake, phase 9L): what is folded, what is searched for, what is measured
and when, the state shown, the counters, and the gate's cost inside the accounts. Stub stages as in test_live_scheduler."""
from __future__ import annotations

import time

import numpy as np
import pytest

from nacw.core.types import Level
from nacw.pipeline.ledger import Entry, Footprint, Ledger, Params
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
from tests._clock import Clock
from tests.test_live_scheduler import LIB, det, run, world  # noqa: F401  (world: the stub stages)

BR = {"label": "Bluetooth_BR_EDR", "waveform": "bluetooth_classic"}


def entries(live, **kw):
    return [e for e in live.ledger.entries.values() if all(getattr(e, k) == v for k, v in kw.items())]


def test_a_box_that_admits_a_packet_waveform_is_searched_for_not_measured(world):
    """Three box shapes on one hop channel: one search of the channel answers for all of them, nothing is measured, one
    entry holds the channel with every detection counted."""
    w = world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    frames = [[det(2430.0, 1000, 0.02 * i, i), det(2430.0, 400, 0.02 * i + 0.002, i), det(2430.0, 2200, 0.02 * i + 0.004, i)] for i in range(10)]
    run(live, frames, 1.0)
    assert not w.measures and not w.calls
    assert [x[:2] for x in w.sweeps] == [(2430.0, "bluetooth_classic")] and w.sweeps[0][2] == pytest.approx(0.1)
    e, = live.ledger.entries.values()
    assert e.level == Level.CONFIRMED and e.state == "settled" and e.channel[0] == 2430e6
    assert live.stats["sighted"] == 3 and live.stats["folded_packets"] == 2 and e.detections == 30
    assert e.label_text == "Bluetooth_BR_EDR" and live.labels[0].label == "~Bluetooth_BR_EDR"     # a folded box is an estimate


def test_a_sighted_entry_shows_what_it_is(world):
    """Placed by geometry, no IQ looked at: level DETECTED, label `signal`, the state and what the box admits in the table."""
    world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(split_wide=False))
    lab = live.submit([det(2430.0, 1000, 0.0, 0)], 0.02, "A")[0]
    e, = live.ledger.entries.values()
    assert e.stage == "sighted" and e.level == Level.DETECTED and e.label_text == "signal" and lab.label == "signal"
    row, = live.ledger.table_rows()
    assert row["state"] == "pending (sighted)" and row["admits"] == "Bluetooth_BR_EDR" and row["label"] == "signal"
    assert live.backlog()["unmeasured"] == 1 and live.backlog()["sighted"] == 1
    assert live.intake_summary()["queued"] == {"sighted, waiting for a search of its channel": 1}
    assert Ledger.from_json(live.ledger.to_json()).entries[e.eid].sighting["admits"] == ["Bluetooth_BR_EDR"]


def test_a_new_shape_on_a_searched_channel_is_known_a_new_waveform_is_not(world):
    """Once a channel is settled a box of a new shape that admits nothing else is a re-sighting (no entry, no work); one that
    admits a waveform never searched for there brings a search, and the stack grows."""
    w = world({2430.0: dict(BR, later={"waveforms": ["bluetooth_classic", "bluetooth_le_data"]}, sweep_also={"bluetooth_le_data": "VERIFIED"})})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, sweep_windows_s=(0.1, 0.2)))
    end = run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(10)], 1.0)
    assert len(live.ledger) == 1
    lab = live.submit([det(2430.0, 400, end, 10)], end + 0.02, "A")[0]
    assert lab.status == "explained" and len(live.ledger) == 1 and live.stats["known_channel"] == 1 and len(w.sweeps) == 1
    long = live.submit([det(2430.0, 400, end, 10, dur=0.019)], end + 0.02, "A")[0]           # no record of the stub limits a burst
    assert long.status == "explained"
    w.later.add(2430.0)
    live._sights.clear()
    end = run(live, [[det(2430.0, 400, end + 0.02 * i, 11 + i)] for i in range(20)], 1.0, t0=end)
    assert {x[1] for x in w.sweeps} == {"bluetooth_classic", "bluetooth_le_data"} and not w.measures
    assert sorted(e.waveform_id for e in live.ledger.entries.values()) == ["bluetooth_classic", "bluetooth_le_data"]


def test_a_burst_longer_than_the_record_allows_is_not_a_resighting(world):
    world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    end = run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(10)], 1.0)
    d = det(2430.0, 400, end, 10, dur=0.02)
    s = live.sight(d)
    s.burst_max["bluetooth_classic"] = 3.2e-3
    assert live.known(d, s)[0] == [] and live.known(det(2430.0, 400, end, 10, dur=2e-3), s)[1] == "channel"


def test_searches_that_find_nothing_hand_the_box_to_the_measurement(world):
    """The windows grow to the last one; then the box is measured (last), and the ladder does not repeat what was searched."""
    w = world({2430.0: dict(BR, need_s=99.0)})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, sweep_windows_s=(0.1, 0.2), resweep_after_s=None))
    run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(40)], 1.0)
    assert [x[2] for x in w.sweeps] == [pytest.approx(0.1), pytest.approx(0.2)]
    assert len(w.measures) == 1 and not w.calls
    e, = live.ledger.entries.values()
    assert e.state == "parked" and e.level == Level.CANDIDATE and e.label_text == "~Bluetooth_BR_EDR"
    assert e.sighting["searched"] == ["bluetooth_classic"] and live.stats["swept_nothing"] == 1 and live.stats["described"] == 1


def test_a_waveform_searched_without_success_is_looked_for_again_later(world):
    w = world({2430.0: dict(BR, from_t=1.5)})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, sweep_windows_s=(0.1,), resweep_after_s=1.0))
    w.now_fn = lambda: live.now
    run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(110)], 1.0)
    assert [x[3] for x in w.sweeps] == ["CANDIDATE", "CANDIDATE", "CONFIRMED"]
    assert [e.level for e in entries(live, waveform_id="bluetooth_classic")] == [Level.CONFIRMED]


def test_boxes_that_name_nothing_are_measured_last(world, monkeypatch):
    """Unlabelled channels first: the search of a hop channel runs before the measurement of a box no waveform fits, though that
    came first and is seen more often; with little credit the measurement stays queued, with its reason."""
    monkeypatch.setattr(time, "perf_counter", Clock(1e-5))                                # (the first budget is 15 ms)
    w = world({2430.0: BR, 2440.5: {"label": None}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, measure_max_debt_s=0.0))
    live.submit([det(2440.5, 100, 0.12 + 0.001 * k, 6) for k in range(5)] + [det(2430.0, 1000, 0.13, 6)], 0.14, "A")
    live.step(0.015)
    low, = [e for e in live.ledger.entries.values() if e.sighting.get("low")]
    assert len(w.sweeps) == 1 and not w.measures and live._waits_for(low) == "unmeasured, names no waveform to test"
    assert live.stats["deferred"] >= 1 and low.detections == 5
    live.step(1.0)
    assert w.measures == [2440.5] and low.state == "parked"


def test_a_fragment_of_a_held_channel_costs_nothing(world):
    """A box that names no waveform, inside the nominal width of a held packet channel: the channel's fragment. Outside it, or
    narrower than channel_min_frac of it: not."""
    world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    end = run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(10)], 1.0)
    live._records["bluetooth_br_edr"] = {"id": "bluetooth_br_edr", "bandwidth_hz": {"nominal": 1e6}, "burst_s": {"max": 3.2e-3}}
    from nacw.pipeline.intake import Sighting
    none = Sighting()
    assert live.known(det(2430.3, 300, end, 10), none)[1] == "fragment"
    assert live.known(det(2430.3, 100, end, 10), none)[0] == []                          # a tenth of the channel
    assert live.known(det(2430.6, 300, end, 10), none)[0] == []                          # beyond its edge
    assert live.known(det(2430.3, 300, end, 10, dur=0.02), none)[0] == []                # longer than its longest burst


def test_the_gate_is_charged_to_the_budget(world, monkeypatch):
    """submit's time comes out of the credit and is in the accounts: a gate that takes the whole stream leaves nothing for work."""
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB)
    gate = live._gate
    monkeypatch.setattr(live, "_gate", lambda d, same: (time.sleep(0.03), gate(d, same))[1])
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(5)], 0.02)
    assert live.seconds["gate"] >= 0.15 and live.credit <= 5 * 0.02 - 0.15 + 1e-3 and not w.calls
    s = live.snapshot()
    assert s["seconds"]["gate"] >= 0.15 and "scheduling" in s["seconds"]


def test_the_choice_of_work_is_charged_too(world, monkeypatch):
    world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB)
    items = live._backlog_items
    monkeypatch.setattr(live, "_backlog_items", lambda: (time.sleep(0.02), items())[1])
    live.submit([det(100.0, 200, 0.0, 0)], 0.02, "A")
    c0 = live.credit
    live.step(0.5)
    spent = sum(live.seconds.values()) - live.seconds["gate"]
    assert live.seconds["scheduling"] >= 0.02 and live.credit == pytest.approx(c0 + 0.5 - spent, abs=5e-3)


def test_the_real_time_tool_counts_the_gate(monkeypatch):
    """tools/evaluate_live_realtime.py: the loop's fraction of the stream holds submit and all of step, timed from outside."""
    from tools.evaluate_live_realtime import WORK, charge_outside
    assert {"gate", "scheduling"} <= set(WORK)
    clock = Clock(0.0)
    monkeypatch.setattr(time, "perf_counter", clock)

    class L:
        def submit(self, *a):
            clock.sleep(0.02)

        def step(self, *a):
            clock.sleep(0.01)
            self.submit()                                   # a split's sub-channels: inside step, counted once
    live = L()
    out = charge_outside(live)
    live.submit()
    live.step()
    assert out["submit"] == pytest.approx(0.02) and out["step"] == pytest.approx(0.03)


def test_footprint_index_is_geometry_match():
    """The gate's array comparison answers as Ledger.geometry_match for random boxes and ledgers, and follows changes."""
    rng = np.random.default_rng(5)
    led = Ledger()
    for i in range(120):
        c, b = 2.4e9 + 80e6 * rng.random(), 10 ** rng.uniform(5, 7.3)
        led.add(Entry(led.new_id(), [Footprint(c - b / 2, c + b / 2, 97.7e3)], Params(c, b), state=("settled", "parked", "pending")[i % 3]))
    es = list(led.entries.values())
    for _ in range(3):
        c, b = 2.4e9 + 80e6 * rng.random(300), 10 ** rng.uniform(5, 7.3, 300)
        got = led.footprint_index().match(c - b / 2, c + b / 2, np.full(300, 97.7e3))
        for k in range(300):
            want = led.geometry_match(c[k] - b[k] / 2, c[k] + b[k] / 2, 97.7e3, ("settled", "parked", "pending"))
            assert {e.eid for e in got[k]} == {e.eid for e in want}
        es[int(rng.integers(100))].add_footprint(2.41e9, 2.4123e9, 97.7e3)
        led.remove(es[int(rng.integers(100, 119))].eid)


def test_a_waveform_that_fits_as_well_keeps_its_boxes_until_it_is_searched_for(world):
    """BR/EDR is held; a box that fits LE data and BR/EDR equally is explained only when LE data was searched for to the end, one
    that fits BR/EDR clearly better as soon as LE data was looked for once."""
    world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    end = run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(10)], 1.0)
    d = det(2430.0, 1100, end, 10)
    s = live.sight(d)
    s.waveforms, s.keys = ["bluetooth_classic", "bluetooth_le_data"], [("bluetooth_classic", 2430e6), ("bluetooth_le_data", 2430e6)]
    s.records["bluetooth_le_data"] = {"id": "bluetooth_le"}
    le = live._channel("bluetooth_le_data", 2430e6)
    s.score = {"bluetooth_classic": 0.89, "bluetooth_le_data": 0.89}
    assert live.known(d, s) == ([], "channel not searched yet")
    le.n = 1
    assert live.known(d, s) == ([], "a waveform that fits as well is still searched for")
    s.score["bluetooth_le_data"] = 0.5
    assert live.known(d, s)[1] == "channel"
    s.score["bluetooth_le_data"] = 0.89
    le.done = True
    assert live.known(d, s)[1] == "channel"


def test_a_sub_channel_that_names_nothing_is_not_measured(world):
    w = world({2440.5: {"label": None}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    live.submit([det(2440.5, 9000, 0.0, 0)], 0.02, "A")
    parent, = live.ledger.entries
    kid = det(2440.5, 100, 0.0, 0)
    kid.parent = parent
    lab, = live.submit([kid], 0.02, "A", count_frame=False)
    assert lab.status == "dropped" and len(live.ledger) == 1 and live.stats["children_dropped"] == 1 and not w.measures


def test_the_ladder_does_not_repeat_a_search(world):
    """A box whose geometry named nothing, whose measurement names a waveform its channel was already searched for without
    success: parked, not laddered; a waveform nobody searched for is tried."""
    w = world({2440.0: {"label": None, "later": {"label": "Bluetooth_BR_EDR", "waveform": "bluetooth_classic", "waveforms": ["bluetooth_classic"]}},
               100.0: {"label": None, "later": {"label": "FM", "waveform": "fm_broadcast"}}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    live.submit([det(2440.0, 1000, 0.0, 0), det(100.0, 200, 0.0, 0)], 0.02, "A")
    assert all(e.sighting["low"] for e in live.ledger.entries.values())
    c = live._channel("bluetooth_classic", 2440e6)
    c.n, c.done = 1, True
    w.later |= {2440.0, 100.0}
    live.step(10.0)
    live.submit([], 1.0, "A")
    live.step(10.0)
    assert sorted(w.measures) == [100.0, 2440.0] and {k for k, _, _ in w.calls} == {100.0}
    assert {e.label: e.state for e in live.ledger.entries.values()} == {"Bluetooth_BR_EDR": "parked", "FM": "settled"}


def test_searches_go_first_by_what_they_label_per_second(world):
    """A due search goes before a measurement that labels less per second, and before spot checks beyond check_min_share; a longer
    look that no box waits for goes behind the coexisting waveforms, before the measurements (queue class 1.1); a waveform found
    on hardly any channel of the band gets one look per channel."""
    world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    live.submit([det(2430.0, 1000, 0.12, 6)], 0.14, "A")
    cls, score, kind, key = live._sweep_items()[0]
    assert (cls, kind, key[0]) == (0, "sweep", "bluetooth_classic") and live._top_sweep == pytest.approx(-score)
    live.cost.stage1_entry_s = 0.1
    assert live._sweep_first(("measure", "E1"))
    live.cost.stage1_entry_s = 1e-3
    assert not live._sweep_first(("measure", "E1")) and not live._sweep_first(("recheck", "E1"))
    live._budget_total = 1.0
    assert not live._sweep_first(("spot", 0))                               # the checks have had less than their least share
    live.seconds["spot"] = 0.05
    assert live._sweep_first(("spot", 0))
    c = live._channel("bluetooth_classic", 2430e6)
    c.n, c.window_s = 1, 0.1
    live.now = 1.0
    assert live._sweep_items()[0][0] == 0 and live._more_windows(c, 10.0)   # its box still waits
    c.waiting.clear()
    assert live._sweep_items()[0][0] == 1.1
    live.cost.sweep["bluetooth_classic"] = [50, 0.05, 0, 50]                 # 0 of 50 found, 20 ms for the longer window: under 1 per s
    assert live._more_windows(c, 10.0) and not live._worth(c, 0.4)          # made all the same, behind the others
    live.cost.sweep["bluetooth_classic"] = [50, 0.005, 0, 50]                # the same at 2 ms: worth it
    assert live._more_windows(c, 10.0)


def test_a_snippet_is_measured_as_before(world):
    """A snippet holds its own packet only: no channel to search, the measured path."""
    from nacw.pipeline.scheduler import snippet_detection
    w = world({2430.0: BR})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    d = snippet_detection(np.zeros(2000, np.complex64), 2e6, 2430e6, 2429.5e6, 2430.5e6, 0.0)
    live.submit([d], 0.02, "A")
    assert not live.ledger.entries[next(iter(live.ledger.entries))].sighting
    live.step(1.0)
    assert w.measures == [2430.0] and not w.sweeps and w.calls


def test_the_network_next_door_is_not_a_second_one():
    from nacw.pipeline.intake import _shared
    a = [(0.0, 1e-3), (5e-3, 6e-3), (9e-3, 9.5e-3)]
    assert _shared(a, [(0.0, 1e-3), (5.1e-3, 6e-3), (20e-3, 21e-3)]) == pytest.approx(2 / 3)
    assert _shared(a, [(1.1e-3, 4.9e-3)]) == 0.0


def test_spot_checks_of_channel_entries_measure_nothing_while_the_verifier_finds_them(world, monkeypatch):
    from nacw.core import registry
    from nacw.core.types import VerifyResult
    w = world({2430.0: BR})
    real = registry.verifier("bluetooth_classic")
    found = [True]
    monkeypatch.setattr(real, "verify_many", lambda ems, cands: [VerifyResult("bluetooth_classic", True, found[0]) for _ in ems], raising=False)
    monkeypatch.setattr(real, "verify", lambda em, cand=None: VerifyResult("bluetooth_classic", True, found[0]), raising=False)
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=10, split_wide=False))
    end = run(live, [[det(2430.0, 1000, 0.02 * i, i)] for i in range(40)], 1.0)
    assert live.stats["spot_ok"] >= 2 and not w.measures and len(live.ledger) == 1
    found[0] = False                                                         # the verifier misses: the measured check decides, as before
    run(live, [[det(2430.0, 1000, end + 0.02 * i, 40 + i)] for i in range(40)], 1.0, t0=end)
    assert w.measures and live.stats["spot_new"] >= 1
