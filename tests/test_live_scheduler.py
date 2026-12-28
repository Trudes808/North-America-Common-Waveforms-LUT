"""The live scheduler (pipeline.scheduler) with stub stages: gate, one pending entry per channel and parameter set,
order, budget, back-off, parking, the ceiling rule, spot checks, merge on verify, snippets, restart.

Stage 1 (measure_track, decide_v2) and the ladder (cascade.apply_ladder) are replaced by stubs driven by a table
keyed by the box centre: what stage 1 measures there and what the ladder reaches for a given window of signal."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pytest

from nacw.core.types import Classification, DemodResult, Event, Level, VerifyResult
from nacw.pipeline import cascade, grouped, scheduler
from nacw.pipeline.ledger import Ledger
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig
from nacw.stage1_lut.band_score import Decision
from tests._clock import Clock

LIB = {"entries": []}


class Src:
    """A recording that holds everything (geometry only: the stubs never cut IQ)."""

    rate, fc, duration = 20e6, 100e6, 1000.0

    def extract(self, *a, **k):  # pragma: no cover
        raise AssertionError("stubs do not extract")


@dataclass
class FakeMatch:
    entry: dict
    conf: float = 0.8
    variant: str = ""
    decode: object = None

    @property
    def label(self):
        return self.entry["label"]


class World:
    """spec[fc_mhz] = {label, waveform, snr, cls, dev, burst, duty, need_s (window that verifies / confirms), level
    (reached with need_s), sleep_s (cost per attempt), channel (Hz) or None}. `phase` switches a spot to its 'later'
    descriptor (a new emitter on the same footprint)."""

    def __init__(self, spec):
        self.spec = spec
        self.calls = []                  # (fc_mhz, window_s, level)
        self.sib_calls = []              # (fc_mhz, waveform, window_s, level)
        self.now_fn = lambda: 0.0
        self.measures = []
        self.sweeps = []                 # (fc_mhz, waveform, window_s, level) of every channel searched
        self.later = set()

    def key(self, fc):
        return min(self.spec, key=lambda k: abs(k * 1e6 - fc))

    def measure_track(self, t, view, want_fm=True):
        k = self.key(t.fc)
        s = dict(self.spec[k], **(self.spec[k].get("later", {}) if k in self.later else {}))
        self.measures.append(k)
        return {"measured": True, "fc_hz": t.fc, "fs_hz": 1e6, "mod": {"snr_db": s.get("snr", 20.0), "class": s.get("cls", "fsk"), "class_conf": 0.9,
                                                                   "dev_est_hz": s.get("dev", 100e3)},
                "lines": {}, "coarse": {"dur_p50": s.get("burst", 1e-3), "duty": s.get("duty", 0.2), "bursts": []}, "ofdm": {}}

    def decide_v2(self, t, sdw, band, library, margin):
        k = self.key(t.fc)
        s = dict(self.spec[k], **(self.spec[k].get("later", {}) if k in self.later else {}))
        if s.get("label") is None:
            return Decision(None, [], "no entry passes")
        wfs = s.get("waveforms") or ([s["waveform"]] if s.get("waveform") else [])
        m = FakeMatch({"id": s["label"].lower(), "label": s["label"], "waveforms": wfs,
                       **({"coexist": s["coexist"]} if "coexist" in s else {}), **({"coexist_rare": s["coexist_rare"]} if "coexist_rare" in s else {})})
        return Decision(m, [m], "ok")

    def apply_ladder(self, t, s, best, matches, capiq, max_protocols=4, cache=None, alternatives=None):
        k = self.key(t.fc)
        sp = dict(self.spec[k], **(self.spec[k].get("later", {}) if k in self.later else {}))
        time.sleep(sp.get("sleep_s", 0.0))
        win = capiq.duration
        lvl = Level[sp.get("level", "CONFIRMED")] if win >= sp.get("need_s", 0.0) - 1e-9 else Level.CANDIDATE
        w = sp["waveform"]
        cl = Classification(label=sp["label"], level=lvl, confidence={3: 1.0, 2: 0.97}.get(int(lvl), 0.8), entry_id=sp["label"].lower(),
                            waveform_id=w if lvl >= Level.VERIFIED else "", attempts=[(w, lvl)])
        cl.verify.append(VerifyResult(w, True, lvl >= Level.VERIFIED, handoff={"fc_hz": sp.get("channel", k * 1e6)}, seconds=sp.get("sleep_s", 0.0)))
        if lvl == Level.CONFIRMED:
            cl.demod.append(DemodResult(w, True, True, integrity_bits=40, fields={"fc_hz": sp.get("channel", k * 1e6), "pi": "2D2F", "adv_addresses": ["x"]}))
        self.calls.append((k, round(win, 4), lvl.name))
        return best, cl

    def run_stages_many(self, w, ems, cands=None):
        """A batched channel search (phase 9L): spec[fc] of the channel, when `w` is its waveform (or one of `sweep_also`:
        {waveform: level}), reached with need_s of signal; one packet event over the whole window unless `packets` is False."""
        out = []
        for em in ems:
            k = self.key(em.fc)
            sp = self.spec[k] if abs(k * 1e6 - em.fc) < 5e3 else {}
            time.sleep(sp.get("sleep_s", 0.0) / 4)
            also = sp.get("sweep_also", {})
            hit = (w == sp.get("waveform") or w in also) and em.source.duration >= sp.get("need_s", 0.0) - 1e-9 and self.now_fn() >= sp.get("from_t", 0.0)
            lvl = Level[also.get(w) or sp.get("level", "CONFIRMED")] if hit else Level.CANDIDATE
            ev = [Event(0.0, em.source.duration, em.fc - 0.5e6, em.fc + 0.5e6, "packet", -8.0)] if hit and sp.get("packets", True) else []
            self.sweeps.append((round(em.fc / 1e6, 4), w, round(em.source.duration, 4), lvl.name))
            v = VerifyResult(w, True, lvl >= Level.VERIFIED, log10_pfa=-8.0 if lvl >= Level.VERIFIED else None, handoff={"fc_hz": em.fc}, events=ev)
            out.append((v, DemodResult(w, True, True, integrity_bits=40, fields={"fc_hz": em.fc}, events=ev) if lvl == Level.CONFIRMED else None))
        return out

    def run_stages(self, w, em, cand=None):
        """Co-resident waveforms: spec[fc]["siblings"][w] = {level, need_s, from_t (stream time it is on air)}."""
        k = self.key(em.fc)
        if w == self.spec[k].get("waveform") and "followup_fields" in self.spec[k]:            # an identity follow-up decode
            self.sib_calls.append((k, w, round(em.source.duration, 4), "FOLLOWUP"))
            ff = self.spec[k]["followup_fields"]
            return (VerifyResult(w, True, True, log10_pfa=-8.0),
                    DemodResult(w, True, True, integrity_bits=40.0, fields=ff(em.source.duration) if callable(ff) else dict(ff)))
        sp = self.spec[k].get("siblings", {}).get(w, {})
        win = em.source.duration
        on = self.now_fn() >= sp.get("from_t", 0.0) and win >= sp.get("need_s", 0.0) - 1e-9 and sp.get("level")
        lvl = Level[sp["level"]] if on else Level.CANDIDATE
        self.sib_calls.append((k, w, round(win, 4), lvl.name))
        v = VerifyResult(w, True, lvl >= Level.VERIFIED, log10_pfa=-8.0 if lvl >= Level.VERIFIED else None, handoff={"fc_hz": k * 1e6})
        d = DemodResult(w, True, lvl == Level.CONFIRMED, integrity_bits=40.0 if lvl == Level.CONFIRMED else 0.0, fields={"fc_hz": k * 1e6})
        return v, d


@pytest.fixture
def world(monkeypatch):
    def make(spec):
        w = World(spec)
        monkeypatch.setattr(scheduler, "measure_track", w.measure_track)
        monkeypatch.setattr(scheduler, "decide_v2", w.decide_v2)
        monkeypatch.setattr(cascade, "apply_ladder", w.apply_ladder)
        monkeypatch.setattr(cascade, "apply_ladders", lambda calls: [w.apply_ladder(*c) for c in calls])   # phase 8P: grouped attempts
        monkeypatch.setattr(cascade, "run_stages", w.run_stages)
        monkeypatch.setattr(grouped, "run_stages_many", w.run_stages_many)
        return w
    return make


SRC = Src()


def det(fc_mhz, bw_khz, t0, frame, dur=1e-3, look="A", src=SRC, kind="recording"):
    f = fc_mhz * 1e6
    return Detection(f - bw_khz * 500, f + bw_khz * 500, t0, dur, src, 0.0, kind, frame, bin_hz=20e3, row_s=1e-4, frame_s=0.02,
                     look=look, rate=20e6, fc_cap=100e6)


def run(live, frames, budget_s, t0=0.0, dt=0.02, look="A"):
    """Submit each frame's detections at its time and step with the budget."""
    for i, dets in enumerate(frames):
        now = t0 + (i + 1) * dt
        live.submit(dets, now, look)
        live.step(budget_s)
    return t0 + len(frames) * dt


def test_one_pending_entry_per_channel_and_parameter_set(world):
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast", "need_s": 0.0}})
    live = LiveClassifier(LIB)
    for i in range(20):                                   # 20 detections of one emitter before any work
        live.submit([det(100.0, 200, i * 0.02, i)], (i + 1) * 0.02, "A")
    pend = [e for e in live.ledger.entries.values() if e.state == "pending"]
    assert len(pend) == 1 and pend[0].detections == 20 and len(live._evidence[pend[0].eid]) == 20
    live.step(10.0)
    assert len(w.measures) == 1 and len(w.calls) == 1   # measured once, decoded once
    e = next(iter(live.ledger.entries.values()))
    assert e.state == "settled" and e.level == Level.CONFIRMED and e.identity == {"pi": "2D2F"}   # no device addresses kept


def test_decoded_once_then_explained_for_free(world):
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0))
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(200)], 1.0)
    assert len(w.calls) == 1 and len(w.measures) == 1
    labs = [live.labels[i] for i in sorted(live.labels)]
    assert labs[-1].label == "~FM_broadcast" and labs[-1].status == "explained" and labs[-1].entry_level == "confirmed"
    assert labs[-1].confidence <= 0.95 and labs[-1].explained_by == [next(iter(live.ledger.entries))]
    assert sum(lab.status == "explained" for lab in labs) >= 198


def test_order_always_on_and_strong_first_weak_and_rare_last(world):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "snr": 25.0, "sleep_s": 0.01},     # always on, strong
               101.0: {"label": "B", "waveform": "fm_broadcast", "snr": -5.0, "sleep_s": 0.01},     # seen once, weak
               102.0: {"label": "C", "waveform": "fm_broadcast", "snr": 3.0, "sleep_s": 0.01}})     # always on, weaker
    live = LiveClassifier(LIB, config=LiveConfig(intake_share=1.0))
    for i in range(10):
        f = [det(100.0, 200, 0.02 * i, i), det(102.0, 200, 0.02 * i, i)] + ([det(101.0, 200, 0.02 * i, i)] if i == 9 else [])
        live.submit(f, (i + 1) * 0.02, "A")
    live.step(100.0)
    assert [k for k, _, _ in w.calls] == [100.0, 102.0, 101.0]


def test_order_cheap_verifier_first(world):
    w = world({100.0: {"label": "A", "waveform": "lte_downlink"}, 102.0: {"label": "C", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(intake_share=1.0))
    for i in range(10):
        live.submit([det(100.0, 200, 0.02 * i, i), det(102.0, 200, 0.02 * i, i)], (i + 1) * 0.02, "A")
    live.cost.wf["lte_downlink"] = [5, 50.0, 3, 5]       # learned: LTE costs 50 s per signal-second here
    live.cost.wf["fm_broadcast"] = [5, 1.0, 3, 5]
    live.step(100.0)
    assert [k for k, _, _ in w.calls] == [102.0, 100.0]


def test_score_formula_terms(world):
    world({100.0: {"label": "A", "waveform": "fm_broadcast", "snr": 25.0}, 101.0: {"label": "B", "waveform": "fm_broadcast", "snr": 25.0}})
    live = LiveClassifier(LIB, config=LiveConfig(intake_share=1.0))
    for i in range(10):
        live.submit([det(100.0, 200, 0.02 * i, i)] + ([det(101.0, 200, 0.02 * i, i)] if i == 0 else []), (i + 1) * 0.02, "A")
    while live._intake_items():
        live._run(live._intake_items()[0])
    a = next(e for e in live.ledger.entries.values() if e.label == "A")
    b = next(e for e in live.ledger.entries.values() if e.label == "B")
    sa, va, pa, ca = live.score(a)
    sb, vb, pb, cb = live.score(b)
    assert va == pytest.approx(1.0) and vb == pytest.approx(0.55) and sa > sb        # persistence 1 vs 1 / 10
    live.cost.learn_attempt("fm_broadcast", 10.0, 0.1, False)                           # learned cost raises C
    assert live.score(a)[3] > ca


def test_budget_credit_deferral_and_overrun(world, monkeypatch):
    clock = Clock(0.0)                                    # the attempt takes 0.05 s of it, all else nothing
    monkeypatch.setattr(time, "perf_counter", clock)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "sleep_s": 0.05}})
    live = LiveClassifier(LIB, config=LiveConfig(max_credit_s=1.0))
    live.cost.stage1_s = 0.0
    live.cost.wf["fm_broadcast"] = [1, 0.5, 1, 1]       # learned 0.5 s per signal-second: 0.075 s for the 0.15 s window
    live.submit([det(100.0, 200, 0.18, 0)], 0.2, "A")     # 0.2 s of the recording exist: the 0.15 s window is ready
    live.step(0.01)                                       # intake only (stage 1 is cheap); the attempt cannot fit 0.01 s
    assert w.calls == [] and live.stats["deferred"] >= 1
    n = 0
    while not w.calls and n < 20:
        live.submit([det(100.0, 200, 0.2 + 0.02 * n, n + 1)], 0.22 + 0.02 * n, "A")
        live.step(0.01)
        n += 1
    assert len(w.calls) == 1 and 6 <= n <= 9               # ran once about 0.075 s of credit had accumulated
    assert live.credit < 0.045                             # the attempt (0.05 s) was paid from the credit


def test_overrun_is_counted_and_paid_back(world):
    world({100.0: {"label": "A", "waveform": "fm_broadcast", "sleep_s": 0.08}})
    live = LiveClassifier(LIB, config=LiveConfig(max_credit_s=0.05))
    live.cost.stage1_s = 0.0
    live.submit([det(100.0, 200, 0.0, 0)], 0.2, "A")
    live.step(0.05)                                        # stage 1; the attempt (prior 0.45 s) waits for a full credit
    live.step(0.05)                                        # full credit: it runs, and overruns (0.08 s > 0.05 s)
    assert live.stats["overruns"] == 1 and live.credit < 0
    d = live.step(0.01)
    assert d["items"] == 0                                 # still in debt: no work


def test_backoff_growing_windows_then_park(world):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "need_s": 99.0}})   # never verifies
    cfg = LiveConfig(max_attempts=3, backoff_s=0.2, first_window_s=0.02, window_growth=4.0, max_window_s=1.0, spot_check_every=0, split_wide=False)
    live = LiveClassifier(LIB, config=cfg)
    end = run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(150)], 10.0)
    wins = [x[1] for x in w.calls]
    assert len(wins) == 3 and wins[0] == pytest.approx(0.15) and wins[1] == pytest.approx(0.6) and wins[2] == pytest.approx(1.0)
    ts = [a["t"] for a in next(iter(live.ledger.entries.values())).attempts]
    assert ts[1] - ts[0] >= 0.2 - 1e-9 and ts[2] - ts[1] >= 0.4 - 1e-9          # back-off 0.2 s x 2^k
    e = next(iter(live.ledger.entries.values()))
    assert e.state == "parked" and "attempts failed" in e.note
    n = len(w.calls)
    run(live, [[det(100.0, 200, end + 0.02 * i, 150 + i)] for i in range(50)], 10.0, t0=end)
    assert len(w.calls) == n and live.labels[max(live.labels)].label == "~A"        # parked: explains, costs nothing


def test_more_signal_confirms_on_a_later_attempt(world):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "need_s": 0.5}})
    live = LiveClassifier(LIB, config=LiveConfig(backoff_s=0.05))
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(60)], 10.0)
    assert [x[2] for x in w.calls] == ["CANDIDATE", "CONFIRMED"] and w.calls[1][1] > w.calls[0][1]
    assert next(iter(live.ledger.entries.values())).state == "settled"


def test_verified_settles_only_when_the_waveform_cannot_do_better(world, monkeypatch):
    from nacw.core import registry
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "level": "VERIFIED"},
               200.0: {"label": "B", "waveform": "lte_downlink", "level": "VERIFIED"}})
    monkeypatch.setattr(registry.demodulator("lte_downlink"), "ceiling", Level.VERIFIED, raising=False)
    live = LiveClassifier(LIB, config=LiveConfig(backoff_s=0.05, max_attempts=3))
    run(live, [[det(100.0, 200, 0.02 * i, i), det(200.0, 200, 0.02 * i, i)] for i in range(80)], 10.0)
    by = {e.label: e for e in live.ledger.entries.values()}
    assert by["B"].state == "settled" and len(by["B"].attempts) == 1 and "cannot do better" in by["B"].note
    assert by["A"].state == "settled" and len(by["A"].attempts) == 3 and "not confirmed in 3 attempts" in by["A"].note
    assert by["A"].level == Level.VERIFIED


def test_spot_check_catches_a_new_emitter_on_the_same_footprint(world):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "cls": "fsk", "dev": 250e3, "burst": 0.3e-3, "duty": 0.05,
                       "later": {"label": "B", "waveform": "bluetooth_le", "dev": 150e3, "burst": 2e-3}}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=10))
    end = run(live, [[det(100.0, 1000, 0.02 * i, i)] for i in range(30)], 10.0)
    assert len(live.ledger) == 1 and live.stats["spot_ok"] >= 1
    w.later.add(100.0)                                     # another waveform starts using the same footprint
    run(live, [[det(100.0, 1000, end + 0.02 * i, 30 + i)] for i in range(40)], 10.0, t0=end)
    labels = sorted(e.label for e in live.ledger.entries.values())
    assert labels == ["A", "B"] and live.stats["spot_new"] == 1                     # exactly one new entry


def test_merge_on_verify_same_channel(world):
    world({100.0: {"label": "FM", "waveform": "fm_broadcast", "channel": 100.1e6},
           100.25: {"label": "FM", "waveform": "fm_broadcast", "channel": 100.1e6}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0))
    end = run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(10)], 10.0)
    run(live, [[det(100.25, 60, end + 0.02 * i, 10 + i)] for i in range(10)], 10.0, t0=end)   # not inside the channel
    assert len(live.ledger) == 1 and live.stats["merged_on_verify"] == 1
    e = next(iter(live.ledger.entries.values()))
    assert len(e.footprints) == 2 and e.channel == (100.1e6, 240e3)


def test_retune_new_band_works_old_band_free(world):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast"}, 900.0: {"label": "B", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0))
    end = run(live, [[det(100.0, 200, 0.02 * i, i, look="A")] for i in range(20)], 10.0, look="A")
    n_a = len(w.calls)
    end = run(live, [[det(900.0, 200, end + 0.02 * i, i, look="B")] for i in range(20)], 10.0, t0=end, look="B")
    assert len(w.calls) == n_a + 1                         # the new band produced work
    n_b, m_b = len(w.calls), len(w.measures)
    run(live, [[det(100.0, 200, end + 0.02 * i, i, look="A")] for i in range(20)], 10.0, t0=end, look="A")
    assert len(w.calls) == n_b and len(w.measures) == m_b  # back to band A: nothing to do


def test_restart_keeps_what_was_learned(world, tmp_path):
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0))
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(10)], 10.0)
    path = live.ledger.save(tmp_path / "ledger.json")
    n = len(w.calls)
    live2 = LiveClassifier(LIB, ledger=Ledger.load(path), config=LiveConfig(spot_check_every=0))
    run(live2, [[det(100.0, 200, 0.02 * i, i)] for i in range(10)], 10.0)
    assert len(w.calls) == n and live2.stats["explained"] == 10


def test_a_ledger_saved_in_the_middle_of_the_work_can_be_gone_on_from(world, tmp_path):
    """`nacw live --ledger-in` (phase 15L): an entry that was measured and waited for its next attempt, one waiting for its measurement and a verified one
    waiting to confirm. The measurements stayed in the old process: before, the first attempt of the new loop was a KeyError."""
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "need_s": 0.8}, 102.0: {"label": "B", "waveform": "fm_broadcast", "level": "VERIFIED"}, 104.0: {"label": None}})
    cfg = dict(spot_check_every=0, split_wide=False)
    live = LiveClassifier(LIB, config=LiveConfig(**cfg))
    run(live, [[det(100.0, 200, 0.02 * i, i), det(102.0, 200, 0.02 * i, i)] for i in range(20)], 10.0)
    live.submit([det(104.0, 200, 0.4, 20)], 0.42, "A")
    was = {round(e.fc / 1e6): (e.state, e.stage, e.level) for e in live.ledger.entries.values()}
    assert was[100] == ("pending", "measured", Level.CANDIDATE) and was[104] == ("pending", "unmeasured", Level.DETECTED) and was[102][2] == Level.VERIFIED
    led = Ledger.load(live.ledger.save(tmp_path / "ledger.json"))
    live2 = LiveClassifier(LIB, ledger=led, config=LiveConfig(**cfg))
    assert [round(e.fc / 1e6) for e in led.entries.values()] == [102]                  # a verified one stays, whatever it waited for
    n = len(w.measures)
    run(live2, [[det(f, 200, 0.42 + 0.02 * i, i) for f in (100.0, 102.0, 104.0)] for i in range(120)], 10.0, t0=0.42)
    got = {round(e.fc / 1e6): (e.state, e.level) for e in live2.ledger.entries.values()}
    assert got[100] == ("settled", Level.CONFIRMED) and got[104] == ("parked", Level.DETECTED) and got[102][1] == Level.VERIFIED and len(w.measures) >= n + 2


def test_no_candidate_parks_unknown_and_explains_later(world):
    w = world({100.0: {"label": None}})
    live = LiveClassifier(LIB, config=LiveConfig(split_wide=False, spot_check_every=0))
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(30)], 10.0)
    e = next(iter(live.ledger.entries.values()))
    assert e.state == "parked" and e.label_text == "signal" and w.calls == [] and len(w.measures) == 1
    assert live.labels[max(live.labels)].status == "explained"


def test_snippets_bounded_and_never_joined(world):
    from nacw.core.capture import SnippetSource
    w = world({100.0: {"label": "A", "waveform": "fm_broadcast", "need_s": 99.0}})
    cfg = LiveConfig(max_snippets_per_entry=3, max_snippet_bytes=3 * 2000 * 8, max_snippets_per_attempt=2, backoff_s=0.0, max_attempts=3, split_wide=False)
    live = LiveClassifier(LIB, config=cfg)
    for i in range(10):
        src = SnippetSource(np.zeros(2000, np.complex64), 1e6, 100e6)
        live.submit([Detection(99.9e6, 100.1e6, 0.02 * i, src.duration, src, 0.02 * i, "snippet", i, 20e3, 1e-4, 0.02, "A", 20e6, 100e6)],
                    0.02 * (i + 1), "A")
    eid = next(iter(live.ledger.entries))
    ev = live._evidence[eid]
    assert len(ev) == 3 and sum(x.nbytes() for x in ev) <= cfg.max_snippet_bytes    # bounded per entry and overall
    live.step(10.0)
    wins = [x[1] for x in w.calls]
    assert wins and all(x == pytest.approx(0.002) for x in wins)                    # each snippet alone: 2000 / 1 MSps
    assert len(w.calls) <= 4


def test_coresident_waveforms_after_settling(world):
    """An FM station confirmed through RDS: the other waveforms its record lists are tried afterwards, at low priority.
    One verifies (stands in for HD Radio sidebands): its own stack entry. One is absent (stands in for SAME, on air only
    during an alert): tried with growing windows, remembered as absent, re-tried on its slow schedule, found when on."""
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast", "waveforms": ["fm_broadcast", "lte_downlink", "pocsag", "dmr"],
                       "coexist": ["lte_downlink", "pocsag", "dmr"], "coexist_rare": ["pocsag"],
                       "siblings": {"lte_downlink": {"level": "VERIFIED"}, "pocsag": {"level": "CONFIRMED", "from_t": 3.0}}}})
    from nacw.core import registry
    cfg = LiveConfig(spot_check_every=0, split_wide=False, backoff_s=0.05, rare_retry_s=1.0)
    live = LiveClassifier(LIB, config=cfg)
    w.now_fn = lambda: live.now
    assert registry.verifier("lte_downlink") and registry.demodulator("pocsag")
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(100)], 10.0)          # 2 s
    by = {e.waveform_id or e.label: e for e in live.ledger.entries.values()}
    main = next(e for e in live.ledger.entries.values() if e.kind != "sibling")
    assert len(w.calls) == 1 and main.level == Level.CONFIRMED                          # the ladder ran once
    hd = by["lte_downlink"]
    assert hd.kind == "sibling" and hd.parent == main.eid and hd.level == Level.VERIFIED and hd.label == "FM_broadcast/lte_downlink"
    assert set(main.absent) == {"pocsag", "dmr"}                                         # tried, absent
    tried = [c for c in w.sib_calls if c[1] == "dmr"]
    assert len(tried) == 3 and tried[0][2] < tried[1][2] < tried[2][2]                   # growing windows, then never again
    n_pocsag = sum(c[1] == "pocsag" for c in w.sib_calls)
    assert {e.eid for e in live.ledger.stack(100e6)} == {main.eid, hd.eid}
    lab = live.labels[max(live.labels)]
    assert lab.label == "~FM_broadcast" and lab.coresident == ["~FM_broadcast/lte_downlink"] and set(lab.explained_by) == {main.eid, hd.eid}
    run(live, [[det(100.0, 200, 2.0 + 0.02 * i, 100 + i)] for i in range(150)], 10.0, t0=2.0)     # 2 s .. 5 s: the alert starts at 3 s
    assert sum(c[1] == "dmr" for c in w.sib_calls) == 3                                    # no schedule for it: not re-tried
    later = [c for c in w.sib_calls if c[1] == "pocsag"][n_pocsag:]
    assert 1 <= len(later) <= 4 and later[-1][3] == "CONFIRMED"                            # slow schedule, then found
    assert "pocsag" not in main.absent and len(live.ledger.stack(100e6)) == 3


def test_coresident_waveforms_wait_behind_ordinary_work(world):
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast", "waveforms": ["fm_broadcast", "lte_downlink"], "coexist": ["lte_downlink"],
                       "siblings": {"lte_downlink": {"level": "VERIFIED"}}},
               101.0: {"label": "B", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, intake_share=1.0))
    w.now_fn = lambda: live.now
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(10)], 0.0)                     # nothing worked yet
    live.submit([det(101.0, 200, 0.2, 10)], 0.22, "A")
    live.step(10.0)
    seq = [t["item"] for t in live.trace if t["item"] in ("attempt", "sibling")]
    assert seq == ["attempt", "attempt", "sibling"]


def test_alternatives_are_not_probed_and_coexisting_ones_are_not_laddered(world):
    """A record listing P25 or DMR (alternatives, no `coexist:`): nothing is probed after the entry settles. A record
    whose `coexist:` names a waveform: the ladder of the live loop does not try it; it is probed after settling."""
    w = world({100.0: {"label": "LMR", "waveform": "p25_phase1", "waveforms": ["p25_phase1", "dmr"]},
               200.0: {"label": "AM", "waveforms": ["pocsag"], "coexist": ["pocsag"], "coexist_rare": ["pocsag"],
                       "siblings": {"pocsag": {"level": "CONFIRMED"}}}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False))
    w.now_fn = lambda: live.now
    run(live, [[det(100.0, 12, 0.02 * i, i), det(200.0, 10, 0.02 * i, i)] for i in range(40)], 10.0)
    lmr = next(e for e in live.ledger.entries.values() if e.label == "LMR")
    am = next(e for e in live.ledger.entries.values() if e.label == "AM")
    assert lmr.state == "settled" and live._siblings_of(lmr) == [] and not any(c[1] == "dmr" for c in w.sib_calls)
    assert am.waveforms == [] and am.state == "settled" and am.level == Level.CANDIDATE    # nothing for the ladder to try
    assert [c[1] for c in w.sib_calls if c[0] == 200.0] == ["pocsag"]                     # the co-resident one was probed
    assert any(e.kind == "sibling" and e.parent == am.eid for e in live.ledger.entries.values())
    assert all(k != 200.0 for k, _, _ in w.calls)                                         # and never by the ladder


def test_library_coexist_field_is_validated(tmp_path):
    import pytest as _pt
    from nacw.core.library import check_coexist, coexisting
    check_coexist({"id": "x", "waveforms": ["a", "b"], "coexist": ["b"], "coexist_rare": ["b"]})
    assert coexisting({"coexist": ["b"], "coexist_rare": ["b"]}) == (["b"], ["b"])
    check_coexist({"id": "x", "waveforms": ["a"], "coexist": ["b"]})                       # only probed by the live ledger
    with _pt.raises(ValueError):
        check_coexist({"id": "x", "waveforms": ["a", "b"], "coexist": ["a"]})             # the main waveform cannot coexist with itself
    with _pt.raises(ValueError):
        check_coexist({"id": "x", "waveforms": ["a", "b"], "coexist": ["b"], "coexist_rare": ["a"]})   # rare not in coexist
    with _pt.raises(ValueError):
        check_coexist({"id": "x", "waveforms": ["a", "b"], "coexist": "b"})               # not a list


def test_spot_check_runs_the_verifier_and_opens_an_entry_when_it_misses_twice(world, monkeypatch):
    """Same descriptor, different waveform (a DMR newcomer on a P25 channel): the descriptor test cannot see it; the
    entry's verifier on a strong spot-checked detection can. One miss is not enough; two in a row open one entry."""
    from nacw.core import registry
    w = world({851.0: {"label": "P25", "waveform": "p25_phase1", "snr": 25.0, "later": {"label": "DMR", "waveform": "dmr"}}})
    real = registry.verifier
    calls = []

    class FakeVer:
        min_snr_db, min_duration_s, cost = 6.0, 0.0, 1.0

        def __init__(self, wid):
            self.waveform_id = wid

        def verify(self, em, cand=None):
            calls.append(em.source.duration)
            on_air = "dmr" if 851.0 in w.later else "p25_phase1"
            return VerifyResult(self.waveform_id, True, self.waveform_id == on_air)

    monkeypatch.setattr(registry, "verifier", lambda wid: FakeVer(wid) if wid in ("p25_phase1", "dmr") else real(wid))
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=10, split_wide=False, sweeps=False))
    end = run(live, [[det(851.0, 25, 0.02 * i, i)] for i in range(60)], 10.0)
    assert live.stats["spot_verify_runs"] >= 3 and live.stats["spot_verify_opens"] == 0 and len(live.ledger) == 1
    assert all(L >= 0.2 - 1e-9 for L in calls)                                           # a window long enough for a P25 sync
    w.later.add(851.0)
    run(live, [[det(851.0, 25, end + 0.02 * i, 60 + i)] for i in range(60)], 10.0, t0=end)
    labels = sorted(e.label for e in live.ledger.entries.values())
    assert labels == ["DMR", "P25"] and live.stats["spot_verify_opens"] == 1 and live.stats["spot_suspect"] >= 1
    live.cfg.spot_verify = False                                                           # the descriptor alone would not have


def test_identity_followups_fill_missing_fields_within_a_bound(world):
    """A confirmed FM entry without a call sign: up to identity_followups longer decodes, lowest priority, until its
    demodulator's identity fields are filled; the level and label do not change."""
    w = world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast",
                       "followup_fields": lambda dur: {"pi": "2D2F", "callsign": "KLBJ"} if dur >= 0.5 else {"pi": "2D2F"}}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, split_wide=False, identity_followups=2, backoff_s=0.05))
    w.now_fn = lambda: live.now
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(100)], 10.0)
    e = next(iter(live.ledger.entries.values()))
    fol = [a for a in e.attempts if a.get("followup")]
    assert e.level == Level.CONFIRMED and e.identity.get("callsign") == "KLBJ" and e.identity["pi"] == "2D2F"
    assert 1 <= len(fol) <= 2 and fol[-1]["window_s"] >= 0.5 and len(w.calls) == 1           # the ladder ran once
    assert live.stats["followups"] == len(fol) and live.stats["followup_fields"] >= 1


def test_children_over_their_parents_work_cap_are_dropped_while_the_backlog_is_listed(world, monkeypatch):
    """Listing the backlog drops the sub-channels of a parent whose children used up their work cap. Dropping removes
    ledger entries; the listing must not iterate the ledger while they go (the 800 MHz replay crashed here)."""
    from nacw.pipeline.ledger import Entry, Footprint, Params
    live = LiveClassifier(LIB)
    led = live.ledger
    parent = Entry(led.new_id(), [Footprint(851.0e6, 853.7e6, 24.4e3)], Params(852.35e6, 2.7e6), state="parked", stage="measured")
    led.add(parent)
    kids = []
    for k in range(3):
        f = 851.2e6 + 0.5e6 * k
        e = Entry(led.new_id(), [Footprint(f - 6.25e3, f + 6.25e3, 24.4e3)], Params(f, 12.5e3), state="pending", stage="measured",
                  parent=parent.eid, kind="child")
        led.add(e)
        kids.append(e.eid)
    monkeypatch.setattr(live, "_ready", lambda e: True)
    live._child_work[parent.eid] = live.cfg.max_child_work_s + 1.0
    items = live._backlog_items()                      # RuntimeError before the fix: dictionary changed size during iteration
    assert items == []
    assert all(k not in led.entries for k in kids) and parent.eid in led.entries
    assert live.stats["children_dropped"] == 3



def test_a_split_parent_seen_again_checks_its_settled_children(world, monkeypatch):
    """Phase 7S: the detector keeps drawing the merged parent box, never its sub-channels. Every child_check_every-th
    sighting of the parent measures one settled child's channel on that sighting and, when the channel is on and strong,
    runs the child's verifier there: found, nothing happens; missed twice in a row (a newcomer), the child is re-opened.
    A channel that is off (too weak to test) tells nothing."""
    from nacw.core import registry
    from nacw.pipeline.ledger import Entry, Footprint, Params
    w = world({851.0: {"label": None}, 851.3: {"label": "P25", "waveform": "p25_phase1", "snr": 25.0}})
    real = registry.verifier
    on_air = {"p25_phase1": True}

    class FakeVer:
        min_snr_db, min_duration_s, cost = 6.0, 0.0, 1.0

        def __init__(self, wid):
            self.waveform_id = wid

        def verify(self, em, cand=None):
            return VerifyResult(self.waveform_id, True, on_air.get(self.waveform_id, False))

    monkeypatch.setattr(registry, "verifier", lambda wid: FakeVer(wid) if wid == "p25_phase1" else real(wid))
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=0, child_check_every=5, split_wide=False))
    led = live.ledger
    parent = Entry(led.new_id(), [Footprint(850.0e6, 852.0e6, 20e3)], Params(851.0e6, 2.0e6), state="parked", stage="measured")
    led.add(parent)
    kid = Entry(led.new_id(), [Footprint(851.29e6, 851.31e6, 20e3)], Params(851.3e6, 12.5e3, snr_db=25.0), state="settled",
                stage="measured", level=Level.CONFIRMED, label="P25", waveform_id="p25_phase1", channel=(851.3e6, 12.5e3),
                parent=parent.eid, kind="child")
    led.add(kid)
    parent.children = {"labelled": [{"entry": kid.eid}]}
    end = run(live, [[det(851.0, 2000, 0.02 * i, i)] for i in range(20)], 10.0)
    assert live.stats["child_checks"] == 4 and live.stats["child_check_ok"] == 4 and kid.state == "settled"
    on_air["p25_phase1"] = False                                     # something else on the sub-channel now
    n0 = len(w.calls)
    run(live, [[det(851.0, 2000, end + 0.02 * i, 20 + i)] for i in range(7)], 10.0, t0=end)
    assert live.stats["child_check_misses"] == 2 and live.stats["child_reopened"] == 1      # the 2nd miss re-opens it
    assert len(w.calls) > n0                                                                # ... and the ladder runs on it again


def test_spot_checks_take_at_most_their_share_of_the_budget(world, monkeypatch):
    """Phase 7S: spot and child checks re-examine what is settled; on a tight budget they take at most check_share of
    the budget given so far and wait otherwise (they took the whole stream on LMR 800 at 2x real time)."""
    world({100.0: {"label": "FM_broadcast", "waveform": "fm_broadcast"}})
    live = LiveClassifier(LIB, config=LiveConfig(spot_check_every=1, spot_verify=False, split_wide=False, check_share=0.1))
    real = live._spot_check

    def slow(d, eid):
        time.sleep(0.01)
        live.seconds["spot"] += 0.01
        return real(d, eid)
    monkeypatch.setattr(live, "_spot_check", slow)
    run(live, [[det(100.0, 200, 0.02 * i, i)] for i in range(100)], 0.02)
    budget = 100 * 0.02
    assert live.stats["spot_checks"] >= 1
    assert live.seconds["spot"] <= 0.1 * budget + 0.05                 # one check may start just under the share
    assert len(live._spots) > 0                                         # the rest wait


def test_pow2_windows_end_where_they_ended_and_share_lengths():
    """Phase 7S round 2: a stage-1 window is 2^k samples of its measured band (between the floor and the cap), ending
    where its evidence ends: two windows of one decimation and nearby lengths get the same length (one batch)."""
    from nacw.pipeline.scheduler import pow2_window
    rate, q = 100e6, 64
    a = pow2_window(0.30, 0.3123, rate, q, 1 << 12, 1 << 20)
    b = pow2_window(0.41, 0.4245, rate, q, 1 << 12, 1 << 20)
    na, nb = int(a[1] * rate) - int(a[0] * rate), int(b[1] * rate) - int(b[0] * rate)
    assert na == nb == (1 << 15) * q and int(a[1] * rate) == int(0.3123 * rate)          # ends where it ended
    c = pow2_window(0.0, 0.9, rate, q, 1 << 12, 1 << 10)                                 # long evidence: the newest part
    assert int(c[1] * rate) - int(c[0] * rate) == (1 << 10) * q
    d = pow2_window(0.0, 0.001, rate, q, 1 << 12, 1 << 20)                               # near the start: never before 0
    assert d[0] > 0 and int(d[0] * rate) == 0


# ------------------------------------------------------------------------------------------------ grouped attempts (phase 8P)
def _ledger_view(live):
    return sorted((round(e.fc / 1e6, 4), e.label, e.level.name, e.state, len(e.attempts)) for e in live.ledger.entries.values())


@pytest.mark.parametrize("budget", [100.0, 0.05])
def test_grouped_attempts_give_the_one_by_one_outcome(world, budget):
    """The attempts of a step run their first ladders together (LiveConfig.group_attempts, cascade.apply_ladders); the
    ledger and the ladder calls are those of the attempts one after the other, with a large budget and with one that fits
    a few attempts per step."""
    spec = {100.0: {"label": "A", "waveform": "fm_broadcast", "snr": 25.0, "need_s": 0.05},
            102.0: {"label": "C", "waveform": "fm_broadcast", "snr": 3.0},
            104.0: {"label": "D", "waveform": "pocsag", "snr": 12.0, "level": "VERIFIED"},
            106.0: {"label": "E", "waveform": "fm_broadcast", "snr": 10.0, "need_s": 5.0}}
    out = {}
    for grouped in (False, True):
        w = world(spec)
        live = LiveClassifier(LIB, config=LiveConfig(intake_share=1.0, group_attempts=grouped))
        for i in range(30):
            live.submit([det(k, 200, 0.02 * i, i) for k in spec], (i + 1) * 0.02, "A")
            live.step(budget)
        out[grouped] = (_ledger_view(live), sorted(w.calls), live.stats["grouped_steps"])
    assert out[True][0] == out[False][0] and out[True][1] == out[False][1]
    assert out[False][2] == 0 and (out[True][2] > 0 or budget < 1.0)
