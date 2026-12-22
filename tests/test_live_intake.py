"""How the live loop takes in new detections (pipeline.intake, phase 9L): what is folded, what is searched for, what is measured
and when, the state shown, the counters, and the gate's cost inside the accounts. Stub stages as in test_live_scheduler."""
from __future__ import annotations

import time

import numpy as np
import pytest

from nacw.core.types import Level
from nacw.pipeline.ledger import Entry, Footprint, Ledger, Params
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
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


def test_boxes_that_name_nothing_are_measured_last(world):
    """Unlabelled channels first: the search of a hop channel runs before the measurement of a box no waveform fits, though that
    came first and is seen more often; with little credit the measurement stays queued, with its reason."""
    w = world({2430.0: BR, 2440.5: {"label": None}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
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


def test_the_real_time_tool_counts_the_gate():
    """tools/evaluate_live_realtime.py: the loop's fraction of the stream holds submit and all of step, timed from outside."""
    from tools.evaluate_live_realtime import WORK, charge_outside
    assert {"gate", "scheduling"} <= set(WORK)

    class L:
        def submit(self, *a):
            time.sleep(0.02)

        def step(self, *a):
            time.sleep(0.01)
            self.submit()                                   # a split's sub-channels: inside step, counted once
    live = L()
    out = charge_outside(live)
    live.submit()
    live.step()
    assert 0.02 <= out["submit"] < 0.03 and 0.03 <= out["step"] < 0.045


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
