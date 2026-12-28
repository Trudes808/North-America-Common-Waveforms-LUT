"""Phase 11L: the live loop searches the channels under merged and always-on boxes (nacw.pipeline.live_emitters), adds up what the
searches of an LE-data channel find (nacw.pipeline.accumulate), and places 802.11b by the channel its beacons name."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import DemodResult, Emission, Level, VerifyResult
from nacw.pipeline import accumulate, live_emitters
from nacw.pipeline.replay import Play, replay
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
from tests._clock import Clock
from tests.test_emitters import BIN, DUR, FRAME, FS, recording


@pytest.fixture(scope="module")
def library():
    return load_library()


def capture(path, fc, boxes, dur=DUR):
    """boxes: (f_lo, f_hi[, first frame]) in every frame (from the first one on)."""
    k = int(dur / FRAME)
    regs = [Region("scene", b[0], b[1], i * FRAME, FRAME, i, FS, fc, BIN, FRAME / 512, FRAME) for i in range(k) for b in boxes if i >= (b[2] if len(b) > 2 else 0)]
    return {"regions": regs, "n_frames": k, "data_path": path, "dtype": "cf32_le", "rate": FS, "fc": fc, "geometry": {"frame_s": FRAME}}


def live_run(cap, library, loops=2, budget=1000.0, **kw):
    live = LiveClassifier(library, config=LiveConfig(measure_engine="batch", max_credit_s=1e6, **kw))
    replay(live, [Play("scene", cap, loops)], budget, warm_up=False)
    return live


def held(live, w):
    return sorted((e for e in live.ledger.entries.values() if e.waveform_id == w and e.level >= Level.VERIFIED), key=lambda e: e.fc)


@pytest.fixture(autouse=True)
def numpy_engine(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")


def test_two_stations_under_one_box_are_found_once_and_left_alone(tmp_path, library):
    """The merged box fits no record. Its channels are searched, each station gets its own entry, the box is an estimate that
    names both; no box is measured, and once the stations are settled no channel is searched again."""
    fc = 95.0e6
    p = recording(tmp_path, "fm", fc, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    cap = capture(p, fc, [(94.45e6, 95.75e6)])
    live = live_run(cap, library, loops=1)
    fm = held(live, "fm_broadcast")
    assert [round(e.fc / 1e6, 1) for e in fm] == [94.7, 95.5]
    assert live.stats["measured"] == 0 and live.stats["emit_channels"] <= 3 * len(live._ebands["scene"].spots["fm_broadcast"])
    last = live.labels[max(live.labels)]
    assert last.label == "~FM_broadcast" and set(last.explained_by) == {e.eid for e in fm} and last.entry_level in ("verified", "confirmed")
    first = live.labels[0]
    assert first.label == "~FM_broadcast" and first.status == "explained"          # it waited, sighted, for the search
    from nacw.pipeline.ledger import Ledger
    again = Ledger.from_json(live.ledger.to_json())
    assert again.merged == live.ledger.merged and [m["label"] for m in again.merged.values()] == ["FM_broadcast"]
    replay(live, [Play("scene", cap, 2)], 1000.0, warm_up=False)                 # every listed channel (the gap between them too) has had its looks
    n = live.stats["emit_channels"]
    replay(live, [Play("scene", cap, 3)], 1000.0, warm_up=False)
    assert live.stats["emit_channels"] == n and live.stats["measured"] == 0 and len(held(live, "fm_broadcast")) == 2


def test_without_the_search_the_merged_box_stays_open(tmp_path, library):
    fc = 95.0e6
    p = recording(tmp_path, "fm", fc, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    live = live_run(capture(p, fc, [(94.45e6, 95.75e6)]), library, loops=1, emitters=False, split_wide=False)
    assert not held(live, "fm_broadcast") and live.labels[max(live.labels)].label == "signal"


def test_three_p25_channels_under_one_box(tmp_path, library):
    fc = 853.0e6
    want = [852.9375e6, 853.1e6, 853.275e6]
    p = recording(tmp_path, "p25", fc, [("p25_phase1", f, 12.5e3) for f in want])
    live = live_run(capture(p, fc, [(852.8e6, 853.4e6)]), library, loops=1)
    got = held(live, "p25_phase1")
    assert len(got) == 3 and all(abs(e.fc - f) < 2e3 and e.level == Level.CONFIRMED for e, f in zip(got, want))
    assert live.labels[max(live.labels)].label == "~LMR_800MHz_trunked" and live.stats["splits"] == 0


def test_a_newcomer_beside_a_settled_station_is_found(tmp_path, library):
    """A station settled in the first play; a box on another channel appears: only new channels are searched."""
    fc = 95.0e6
    both = recording(tmp_path, "fm2", fc, [("fm_broadcast", 94.1e6, 200e3), ("fm_broadcast", 95.9e6, 200e3)])
    live = live_run(capture(both, fc, [(94.0e6, 94.2e6)]), library, loops=1)
    assert [round(e.fc / 1e6, 1) for e in held(live, "fm_broadcast")] == [94.1]
    before = {id(s): s.n for s in live._ebands["scene"].spots["fm_broadcast"]}
    replay(live, [Play("scene", capture(both, fc, [(94.0e6, 94.2e6), (95.8e6, 96.0e6)]), 1)], 1000.0, warm_up=False)
    assert [round(e.fc / 1e6, 1) for e in held(live, "fm_broadcast")] == [94.1, 95.9]
    assert all(s.n == before[id(s)] for s in live._ebands["scene"].spots["fm_broadcast"] if id(s) in before)


def test_a_newcomer_on_a_held_channel_of_a_merged_box_is_found(tmp_path, library):
    """One of three P25 channels under a box the detector always draws whole becomes DMR: the check of the merged box's emitters in
    turn finds the P25 verifier silent on a strong channel, and a new entry holds the DMR."""
    fc, box = 853.0e6, [(852.8e6, 853.4e6)]
    a = recording(tmp_path, "a", fc, [("p25_phase1", f, 12.5e3) for f in (852.9375e6, 853.1e6, 853.275e6)])
    b = recording(tmp_path, "b", fc, [("p25_phase1", 852.9375e6, 12.5e3), ("dmr", 853.1e6, 12.5e3), ("p25_phase1", 853.275e6, 12.5e3)], seed=6)
    live = live_run(capture(a, fc, box), library, loops=1, spot_check_every=5, emit_spot_interval_s=0.2)
    assert len(held(live, "p25_phase1")) == 3 and not held(live, "dmr")
    replay(live, [Play("scene", capture(b, fc, box), 6)], 1000.0, warm_up=False)
    assert [round(e.fc / 1e6, 2) for e in held(live, "dmr")] == [853.1] and len(held(live, "p25_phase1")) == 3
    assert live.stats["emit_relisted"] == 1 and live.stats["spot_new"] == 0 and len(live.ledger) == 4


@pytest.mark.parametrize("box,parts", [((156.50e6, 156.55e6), True), ((155.9e6, 157.1e6), True), ((155.9e6, 157.1e6), False)])
def test_a_call_on_channel_70_is_waited_for(tmp_path, library, box, parts):
    """Half a second of a call in two of a look covers nothing: a box over the channel, a second late here, asks for it once the call is over, whatever its width. Noise under the
    box is searched every half second at most and named nothing."""
    fc = 158.0e6
    p = recording(tmp_path, "dsc", fc, [("vhf_dsc_ch70", 156.525e6, 16e3)] if parts else [], dur=2.4)
    live = live_run(capture(p, fc, [(*box, 50)], dur=2.4), library, loops=1)
    got = held(live, "vhf_dsc_ch70")
    assert [(e.level, round(e.fc / 1e6, 2)) for e in got] == ([(Level.CONFIRMED, 156.53)] if parts else [])
    s, = live._ebands["scene"].spots["vhf_dsc_ch70"]
    assert abs(s.fc - 156.525e6) < 1 and 1 <= s.n <= 3


@pytest.mark.parametrize("fc,box,parts", [(95.0e6, (93.5e6, 96.5e6), []), (853.0e6, (851.2e6, 854.8e6), []),
                                          (95.0e6, (93.5e6, 96.5e6), [("flat", 95.0e6, 2.4e6)]), (853.0e6, (851.5e6, 854.5e6), [("flat", 853.0e6, 2.4e6)]),
                                          (1952.5e6, (1949.5e6, 1955.5e6), [("flat", 1952.5e6, 4.5e6)])])
def test_noise_and_flat_signals_label_nothing(tmp_path, library, fc, box, parts):
    p = recording(tmp_path, "none", fc, parts, seed=11)
    live = live_run(capture(p, fc, [box]), library, loops=2)
    assert not [e for e in live.ledger.entries.values() if e.level >= Level.VERIFIED]
    e, = live.ledger.entries.values()
    assert e.state != "pending" and live.stats["emit_released"] == 1 and live.stats["splits"] == 0         # searched, then described


def test_the_search_is_paid_for(tmp_path, library, monkeypatch):
    """Every result is judged with at least the channels listed so far for its waveform in this band, times the looks taken."""
    seen = []
    judge = live_emitters._judge
    monkeypatch.setattr(live_emitters, "_judge", lambda w, v, d, tried, entry, fc, *a: seen.append((w, tried)) or judge(w, v, d, tried, entry, fc, *a))
    fc = 853.0e6
    p = recording(tmp_path, "p25", fc, [("p25_phase1", f, 12.5e3) for f in (852.9375e6, 853.1e6, 853.275e6)])
    live = live_run(capture(p, fc, [(852.8e6, 853.4e6)]), library, loops=2)
    b = live._ebands["scene"]
    p25 = [t for w, t in seen if w == "p25_phase1"]
    assert p25 and min(p25) >= 3 and max(p25) >= len(b.spots["p25_phase1"]) and b.listed["p25_phase1"] == len(b.spots["p25_phase1"])
    v = VerifyResult("hd_radio_fm", attempted=True, verified=True, log10_pfa=-4.5)
    d = DemodResult("hd_radio_fm", attempted=True, ok=True, integrity_bits=26.0)
    v2, d2 = live_emitters.paid(v, d, 2)
    assert v2.verified and v2.log10_pfa == pytest.approx(-4.5 + math.log10(2)) and d2.integrity_bits == 25.0
    v8, d8 = live_emitters.paid(v, d, 8)
    assert not v8.verified and d8 is None and v.verified


def test_a_retune_does_not_strand_a_verified_station(tmp_path, library, monkeypatch):
    """A look ends before its station could confirm; the next look at the same band (another recording) goes on with it, and the
    waveforms beside it are probed without waiting for that."""
    fc = 95.0e6
    a = recording(tmp_path, "a", fc, [("fm_broadcast", 94.7e6, 200e3)], dur=0.28)
    b = recording(tmp_path, "b", fc, [("fm_broadcast", 94.7e6, 200e3)], seed=6, dur=1.0)
    judge = live_emitters._judge
    monkeypatch.setattr(live_emitters, "_judge", lambda w, v, d, *x: judge(w, v, None, *x))          # nothing decoded yet: verified at best
    live = live_run(capture(a, fc, [(94.6e6, 94.8e6)], dur=0.28), library, loops=1)
    monkeypatch.setattr(live_emitters, "_judge", judge)
    e, = held(live, "fm_broadcast")
    assert "hd_radio_fm" in e.absent or live.stats["siblings_tried"] >= 1
    assert e.state == "pending" and e.stage == "swept"
    replay(live, [Play("other", capture(b, fc, [(94.6e6, 94.8e6)], dur=1.0), 2)], 1000.0, warm_up=False)
    assert e.state == "settled" and e.look == "other" and len(held(live, "fm_broadcast")) == 1


@pytest.mark.parametrize("w,fc,own,merged,channel", [("fm_broadcast", 95.0e6, (94.61e6, 94.79e6), (94.3e6, 94.9e6), 94.7e6),
                                                     ("p25_phase1", 853.0e6, (853.094e6, 853.106e6), (853.0e6, 853.2e6), 853.1e6),
                                                     ("atsc_tv", 521.0e6, (518.3e6, 523.7e6), (512.0e6, 524.0e6), 521.0e6)])
def test_a_box_of_its_own_names_a_channel_and_a_merged_one_does_not(library, w, fc, own, merged, channel):
    from nacw.core.channelizer import Channelizer
    from nacw.pipeline.scheduler import Detection
    rate = 20e6
    ch = Channelizer.from_array(np.zeros(1 << 16, np.complex64), rate, fc, xp=np)
    det = lambda box: Detection(*box, 0.0, FRAME, ch, 0.0, bin_hz=1e3, row_s=FRAME / 512, frame_s=FRAME, look="x", rate=rate, fc_cap=fc)      # noqa: E731
    for box, named in ((merged, False), (own, True)):
        live = LiveClassifier(library)
        live._emit_frame([det(box)], "x")
        assert live._emit_named(live._ebands["x"], w, channel) is named
    off = tuple(f + 0.51 * live._emit_step(live._ebands["x"], w, channel) for f in own)       # nearer to the next channel
    live = LiveClassifier(library)
    live._emit_frame([det(off)], "x")
    assert not live._emit_named(live._ebands["x"], w, channel)


def test_a_named_channel_does_not_pay_for_the_search(tmp_path, library, monkeypatch):
    """The same station at a bound that passes alone and not when the channels and looks are paid for: verified under a box of its
    own, not under a merged one; the entry says which it was."""
    from dataclasses import replace
    judge = live_emitters._judge
    monkeypatch.setattr(live_emitters, "_judge", lambda w, v, d, *x: judge(w, replace(v, log10_pfa=-4.2) if v is not None and v.verified else v, None, *x))
    fc = 95.0e6
    p = recording(tmp_path, "fm", fc, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    merged = live_run(capture(p, fc, [(94.45e6, 95.75e6)]), library, loops=2)
    assert not held(merged, "fm_broadcast") and merged._ebands["scene"].listed["fm_broadcast"] >= 2
    named = live_run(capture(p, fc, [(94.61e6, 94.79e6), (95.3e6, 96.7e6)]), library, loops=2)
    e, = held(named, "fm_broadcast")
    assert round(e.fc / 1e6, 1) == 94.7 and e.attempts[0]["why"] == "named by its own box"
    monkeypatch.setattr(live_emitters, "_judge", judge)
    paid = live_run(capture(p, fc, [(94.45e6, 95.75e6)]), library, loops=1)
    assert {e.attempts[0]["why"].split(",")[0] for e in held(paid, "fm_broadcast")} == {"channel inside boxes"}


def test_no_debt_is_made_before_the_first_searches(tmp_path, library, monkeypatch):
    """The stations need a quarter second of signal; until then boxes that can only be described wait, so that the search starts
    with its credit. A box under the search is `sighted` meanwhile. (The budget is as long as the stream: on a made-up clock, or a busy machine never gets to the description.)"""
    fc = 95.0e6
    p = recording(tmp_path, "fm", fc, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    live = LiveClassifier(library, config=LiveConfig(measure_engine="batch"))
    cap = capture(p, fc, [(94.45e6, 95.75e6), (97.0e6, 97.05e6)])
    states = []
    step = live.step

    def watch(budget):
        r = step(budget)
        states.extend(live._waits_for(e) for e in live.ledger.entries.values() if e.f_lo < 95e6 and e.state == "pending" and live.now < 0.2)
        return r
    live.step = watch
    monkeypatch.setattr(time, "perf_counter", Clock(1e-3))
    replay(live, [Play("scene", cap, 6)], 1.0, warm_up=False)
    items = [(x["item"], x["entry"]) for x in live.trace]
    assert items.index(("emit", "fm_broadcast")) < [k for k, _ in items].index("describe")
    assert set(states) == {"sighted, waiting for the search of the channels under it"}


def test_le_data_searches_add_up(tmp_path):
    """Two packets of one link in two windows: neither window verifies, the evidence of both does, with the figure of one search
    over all of it; a repeated window adds nothing."""
    rng = np.random.default_rng(3)
    sy = registry.synth("bluetooth_le_data")
    fs = 8e6
    y, info = sy.frames(rng)
    fc = info["fc_hz"]
    from nacw.synth.waveforms._base import resample_complex
    y = resample_complex(np.asarray(y, dtype=np.complex64), sy.fs, fs)
    noise = lambda n: (0.03 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)      # noqa: E731
    x = y / np.sqrt(np.mean(np.abs(y[np.abs(y) > 0.1 * np.abs(y).max()]) ** 2)) + noise(len(y))
    from nacw.core.channelizer import Channelizer
    ch = Channelizer.from_array(x, fs, fc, xp=np)
    whole, = accumulate.search([Emission(source=ch, f_lo=fc - 0.5e6, f_hi=fc + 0.5e6)])
    all_ev = accumulate.Evidence()
    all_ev.add(whole, 0.0, len(x) / fs)
    v, d = all_ev.judge(fc, 0.0)
    assert v.verified and d.ok
    rate = v.search["rate"]
    evs = next(e for r, e, _ in whole if r == rate)
    link = [e for e in evs if e.group == max({q.group for q in evs}, key=lambda g: sum(q.group == g for q in evs))]
    pdus = list({e.stats["packet"].extra["pdu"]: e for e in link}.values())[:2]
    assert len(pdus) == 2
    ev = accumulate.Evidence()
    ev.add([(rate, pdus[:1], 1000)], 5.0, 0.1)
    assert not ev.judge(fc, 5.0)[0].verified
    ev.add([(rate, pdus[:1], 1000)], 6.0, 0.1)
    assert not ev.judge(fc, 6.0)[0].verified                       # the same packet again
    ev.add([(rate, pdus[1:], 1000)], 7.0, 0.1)
    v, d = ev.judge(fc, 7.0)
    assert v.verified and d.ok and v.search["n_win"] == 3000 and v.log10_pfa == pytest.approx(-24 * math.log10(2) + math.log10(2), abs=1e-6)
    assert sorted(round(e.t0, 3) for e in v.events) == sorted(round(e.t0 + t, 3) for e, t in ((pdus[0], -2.0), (pdus[0], -1.0), (pdus[1], 0.0)))


def test_80211b_goes_to_the_channel_its_beacons_name(library):
    live = LiveClassifier(library)
    c = live._channel("wifi_80211b_dsss", 2427e6)
    d = lambda ds, ok=True: DemodResult("wifi_80211b_dsss", attempted=True, ok=ok, fields={"ds_channels": ds} if ds is not None else {})      # noqa: E731
    assert live._named_channel(c, d({6: 2})).fc == 2437e6
    assert live._named_channel(c, d({6: 2, 4: 1})) is c             # one of them is on this channel
    assert live._named_channel(c, d({"3": 1, "5": 2})).fc == 2432e6
    assert live._named_channel(c, d(None)) is c and live._named_channel(c, d({6: 2}, ok=False)) is c and live._named_channel(c, None) is c
    ofdm = live._channel("wifi_ofdm_80211ag", 2427e6)
    assert live._named_channel(ofdm, d({6: 2})) is ofdm


def test_the_dc_test_ranks_an_lte_carrier_first():
    """An empty (or leaking) sub-carrier at the centre stands out from every other raster point of a flat block."""
    sp = live_emitters.LiveSpectrum.__new__(live_emitters.LiveSpectrum)
    sp.df, sp.f0 = 1500.0, 1950e6
    sp.P = np.random.default_rng(0).gamma(200, 1 / 200, 8000)
    for f, g in ((1953.5e6, 0.2), (1957.0e6, 8.0)):
        i = int(round((f - sp.f0) / sp.df))
        sp.P[i - 4: i + 5] *= g
    grid = np.arange(1951e6, 1961e6, 1e5)
    t = sp.dc_test(grid)
    assert set(np.round(grid[np.argsort(-t)[:2]] / 1e6, 1)) == {1953.5, 1957.0} and np.sort(t)[-3] < live_emitters.LTE_DIP_DB


def test_a_busy_sidelink_channel_is_searched_under_its_boxes(tmp_path, library, monkeypatch):
    """A box over a 10 MHz channel of the 5.9 GHz band and more: the channel is searched, the C-V2X control blocks confirm it once, on its own centre; noise under the same box names nothing."""
    from tests import test_emitters as te
    monkeypatch.setattr(te, "FS", 20e6)                        # (the channel is wider than this module's recordings)
    monkeypatch.setitem(globals(), "FS", 20e6)
    for parts, want in (([("cv2x_pc5", 5900e6, 9e6)], [5900.0]), ([], [])):
        p = recording(tmp_path, f"its{len(parts)}", 5900e6, parts, snr_db=12.0)
        live = live_run(capture(p, 5900e6, [(5895.2e6, 5904.8e6)]), library, loops=1)
        es = held(live, "cv2x_pc5")
        assert [round(e.fc / 1e6, 1) for e in es] == want and all(e.level == Level.CONFIRMED for e in es)
        assert live._emit_wins["cv2x_pc5"] == [len(want), 1]                 # by the search of the one channel, not by the ladder on the box
