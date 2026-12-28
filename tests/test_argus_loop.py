"""The live loop on snippets (nacw.integrations.argus.loop), the entry on device buffers (bridge) and the follower of a sink folder (follow),
on a synthetic 2.4 GHz band with real stages: a Bluetooth LE advertiser and an 802.15.4 network."""
from __future__ import annotations

import gc
import json
import threading
import time

import numpy as np
import pytest

from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.core.types import Level
from nacw.integrations.argus.bridge import ArgusClassifier
from nacw.integrations.argus.follow import Follower
from nacw.integrations.argus.loop import LABEL_IDENTITY, StreamLoop, restart_ledger, wanted_cuts
from nacw.integrations.argus.messages import SignalSnippet, SnippetBatchMessage, UnsupportedCodec
from nacw.pipeline.scheduler import LiveConfig
from tests._argus import cut_frames, noise, write_sink
from tests._clock import Clock
from tests.test_live_scenario import BIN, FC, FS, band_a


@pytest.fixture(scope="module")
def lib():
    return load_library(None, str(DEFAULT_LIBRARY))


@pytest.fixture(scope="module")
def scene():
    """(samples, boxes on the detector's columns): 0.8 s, the 802.15.4 network from 0.3 s on."""
    x, boxes = band_a(np.random.default_rng(7), 0.8, zig_from=0.3)
    x = (x / 30.0).astype(np.complex64)
    b = [(np.floor((f - w / 2) / BIN) * BIN, np.ceil((f + w / 2) / BIN) * BIN, t, d) for f, w, t, d in boxes]
    return x, b


def loop_of(lib, **kw) -> StreamLoop:
    kw.setdefault("center_hz", FC)
    return StreamLoop(lib, config=LiveConfig(split_wide=False, max_credit_s=1e6), **kw)


WHATEVER_IT_TAKES = 1e7            # seconds of work per second of stream: after each frame all that is due is done, on a busy machine too (LiveConfig.max_credit_s caps it at 1e6 s)


def play(lp, frames, budget=WHATEVER_IT_TAKES):
    for f, ss in frames.items():
        lp.feed(SnippetBatchMessage(ss, f))
        lp.work(budget * 0.0655)


def found(live) -> dict:
    return {(e.waveform_id, round(e.fc / 1e6)): e.level for e in live.ledger.entries.values() if e.level >= Level.VERIFIED}


@pytest.fixture(scope="module")
def band_ledger(lib, scene):
    """What the loop holds after the same boxes at the same times with the wide samples behind them."""
    from nacw.core.channelizer import Channelizer
    from nacw.integrations.argus.geometry import frame_geometry
    from nacw.pipeline.scheduler import Detection, LiveClassifier
    x, boxes = scene
    g, live, src = frame_geometry(FS), LiveClassifier(lib, config=LiveConfig(split_wide=False, max_credit_s=1e6)), Channelizer.from_array(x, FS, FC, xp=np)
    for f, ss in cut_frames(x, FS, FC, boxes).items():
        live.submit([Detection(a.freq_lower_hz, a.freq_upper_hz, s.orig_sample_start / FS, s.orig_sample_count / FS, src, 0.0, "recording", f, g["bin_hz"], g["row_s"],
                               g["frame_s"], "band", FS, FC) for s in ss for a in s.annotations], f * g["frame_s"], "band")
        live.step(WHATEVER_IT_TAKES * g["frame_s"])
    return found(live)


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
def test_the_band_is_labelled_from_snippets_alone(lib, scene, band_ledger, mode):
    x, boxes = scene
    lp = loop_of(lib)
    play(lp, cut_frames(x, FS, FC, boxes, mode))
    got = found(lp.live)
    assert got.get(("bluetooth_le", 2426)) == Level.CONFIRMED, lp.live.ledger.to_markdown()
    assert ("ieee802154_oqpsk", 2425) in got
    assert got == band_ledger                                                                          # neither more nor less than from the band itself
    lv = [x.level for x in lp.labels.values()]
    assert len(lv) == sum(len(s.annotations) for ss in cut_frames(x, FS, FC, boxes, mode).values() for s in ss)
    assert np.mean([v in ("verified", "confirmed") for v in lv]) > 0.85


def test_gaps_and_noise_verify_nothing(lib):
    """Boxes on noise, most of the band and most of the time not delivered: no entry gets past a best guess."""
    rng = np.random.default_rng(5)
    x = noise(rng, int(0.8 * FS), 1e-3)
    boxes = [(FC + f, FC + f + w, t, d) for f, w in ((0.2e6, 1e6), (-1.5e6, 2.2e6), (2e6, 0.4e6), (-3.5e6, 1.1e6)) for t, d in ((0.01, 0.03), (0.2, 0.05), (0.33, 0.3))]
    lp = loop_of(lib)
    play(lp, cut_frames(x, FS, FC, boxes))
    assert not found(lp.live) and lp.stats["frames"] >= 5
    assert lp.live.stats["sweep_channels"] + lp.live.stats["attempts"] > 0                              # it did look


def test_frames_without_a_detection_are_counted_and_a_restart_goes_on(lib, scene):
    x, boxes = scene
    fr = cut_frames(x, FS, FC, boxes)
    lp = loop_of(lib)
    lp.feed(SnippetBatchMessage(fr[1], 1))
    lp.feed(SnippetBatchMessage(fr[2], 2))
    t = lp.tuned[0]
    look = lp.live.look_frames[t.look]
    lp.feed(SnippetBatchMessage(fr[6], 6))
    assert lp.stats["empty_frames"] == 3 and lp.live.look_frames[t.look] == look + 4
    lp.feed(SnippetBatchMessage(fr[5][:1], 5))                                                          # late: taken in, not a new frame
    assert lp.stats["late_frames"] == 1 and lp.live.look_frames[t.look] == look + 4 and lp.tuned[0] is t
    now = lp.live.now
    lp.feed(SnippetBatchMessage(fr[1], 1))                                                              # the application started again
    assert lp.stats["restarts"] == 1 and lp.tuned[0] is not t and lp.live.now > now and t.src.held_bytes == 0
    assert lp.tuned[0].src_t0 == pytest.approx(now)


def test_the_tuned_centre_is_guessed_when_nobody_says_it(lib, scene, capsys):
    x, boxes = scene
    lp = loop_of(lib, center_hz=None)
    fr = cut_frames(x, FS, FC, boxes)
    for f in (6, 7):
        lp.feed(SnippetBatchMessage(fr[f], f))
    t = lp.tuned[0]
    assert "no tuned centre" in capsys.readouterr().err and lp.stats["retunes"] == 0
    assert all(t.fc - FS / 2 <= a.freq_lower_hz and a.freq_upper_hz <= t.fc + FS / 2 for f in (6, 7) for s in fr[f] for a in s.annotations)
    lp = loop_of(lib, center_hz=None)
    lp.feed(SnippetBatchMessage(cut_frames(x, FS, FC, boxes, "time_only")[6], 6))                       # time-only snippets do say it
    assert lp.tuned[0].fc == FC


def test_samples_that_were_not_kept_still_get_labels_by_geometry(lib, scene):
    """write_iq: false: the ledger explains what it knows, and nothing is searched."""
    x, boxes = scene
    lp = loop_of(lib)
    fr = cut_frames(x, FS, FC, boxes)
    play(lp, fr)
    led = lp.live.ledger
    bare = loop_of(lib, ledger=led)
    for s in fr[8]:
        s.device_iq = None
    labels = bare.feed(SnippetBatchMessage(fr[8], 8))
    bare.work(1.0)
    assert np.mean([x.level in ("verified", "confirmed") for x in labels]) > 0.9 and bare.live.stats["sweeps"] == 0


def test_a_ledger_saved_in_mid_work_can_be_gone_on_from(lib, scene, tmp_path, monkeypatch):
    monkeypatch.setattr(time, "perf_counter", Clock(1e-4))
    x, boxes = scene
    fr = cut_frames(x, FS, FC, boxes)
    lp = loop_of(lib)
    play(lp, {f: fr[f] for f in (1, 2, 3)})
    lp.feed(SnippetBatchMessage(fr[7], 7))                                                              # pending entries, never worked
    lp.live.ledger.save(tmp_path / "ledger.json")
    pend = [e for e in lp.live.ledger.entries.values() if e.state == "pending"]
    led = restart_ledger(tmp_path / "ledger.json")
    assert pend and not [e for e in led.entries.values() if e.state == "pending" and e.level < Level.VERIFIED]
    again = loop_of(lib, ledger=led)
    assert again.live.now == pytest.approx(max(e.last_seen for e in led.entries.values()))
    play(again, fr)
    got = found(again.live)
    assert got.get(("bluetooth_le", 2426)) == Level.CONFIRMED and ("ieee802154_oqpsk", 2425) in got


def test_what_it_would_ask_the_snipper_for(lib, scene):
    x, boxes = scene
    lp = loop_of(lib)
    play(lp, cut_frames(x, FS, FC, boxes))
    e = next(e for e in lp.live.ledger.entries.values() if e.waveform_id == "bluetooth_le")
    assert not [c for c in wanted_cuts(lp) if c.waveform == "bluetooth_le" and "receiver's image" not in c.reason]                              # confirmed: nothing to ask
    e.level = Level.VERIFIED
    c = next(c for c in wanted_cuts(lp) if c.waveform == "bluetooth_le")
    assert c.f_center_hz == e.fc and c.width_hz >= 2e6 and c.duration_s >= 0.25 and "not confirmed" in c.reason


# ------------------------------------------------------------------------------------------------ classify_batch
class Owner:
    alive = 0

    def __init__(self):
        Owner.alive += 1

    def __del__(self):
        Owner.alive -= 1


def test_classify_batch_answers_at_once_and_lets_go_of_every_buffer(lib, scene):
    x, boxes = scene
    fr = cut_frames(x, FS, FC, boxes)
    gone: list = []
    Owner.alive = 0
    clf = ArgusClassifier(lib, center_hz=FC, budget_fraction=1.0, on_release=gone.append, config=LiveConfig(split_wide=False))
    try:
        refs, slow, first = [], 0.0, None
        for f, ss in fr.items():
            for k, s in enumerate(ss):
                s.owner, s.ref = Owner(), (f, k)
                refs.append(s.ref)
            t0 = time.perf_counter()
            r = clf.classify_batch(SnippetBatchMessage(ss, f))
            slow = max(slow, time.perf_counter() - t0)
            assert r.accepted and [q.ref for q in r.snippets] == [s.ref for s in ss]
            first = first or r
            time.sleep(0.05)
        ss = s = None
        fr.clear()
        assert {q.level for q in first.snippets} == {"open detection"}                                 # nothing known yet, and it did not wait
        assert clf.wait(900.0), clf.stats                                                              # (it returns when the work is done; the ceiling is for one that never is)
        ups = {(u.ref, u.annotation): u for u in clf.updates()}
        assert len(ups) == len(refs) and np.mean([u.level in ("verified", "confirmed") for u in ups.values()]) > 0.9
        assert clf.updates() == []
        # the same band again: known, so labelled in the answer itself
        r = clf.classify_batch(SnippetBatchMessage(cut_frames(x, FS, FC, boxes)[8], 13))
        assert np.mean([q.level in ("verified", "confirmed") for q in r.snippets]) > 0.9
        assert all(q.label.startswith("~") and q.entry and q.payload for q in r.snippets if q.level == "confirmed")
        assert clf.stats["errors"] == 0, clf.last_error
        assert slow < 0.5                                                                              # (a loaded machine; tools measure it)
    finally:
        clf.close()
    gc.collect()
    assert set(refs) <= set(gone) and Owner.alive == 0


def test_classify_batch_refuses_what_it_cannot_take(lib, scene):
    x, boxes = scene
    gone: list = []
    clf = ArgusClassifier(lib, center_hz=FC, max_queue=1, on_release=gone.append, start=False)          # (a worker that never comes)
    fr = cut_frames(x, FS, FC, boxes)
    with pytest.raises(UnsupportedCodec, match="lz77"):
        clf.classify_batch(SnippetBatchMessage([SignalSnippet(1, 0, 10, FS, FS, FC, 10, codec="lz77", device_comp=np.zeros(4, np.uint8))], 1))
    fr[2][0].ref = "late"
    assert clf.classify_batch(SnippetBatchMessage(fr[1], 1)).accepted
    r = clf.classify_batch(SnippetBatchMessage(fr[2], 2))
    assert not r.accepted and "late" in gone and clf.stats["refused"] == 1
    clf.close()


def test_the_shared_classifier_of_an_embedded_interpreter(lib, scene):
    from nacw.integrations import argus
    x, boxes = scene
    ss = cut_frames(x, FS, FC, boxes)[1]
    argus.configure(library=lib, center_hz=FC, snipper={"fir_num_taps": 129})
    try:
        r = argus.classify_batch({"frame_number": 1, "channel": 0, "snippets": [
            {"frame_number": 1, "orig_sample_start": s.orig_sample_start, "orig_sample_count": s.orig_sample_count, "orig_sample_rate_hz": FS, "ref": i,
             "sample_rate_hz": s.sample_rate_hz, "center_freq_hz": s.center_freq_hz, "n_iq": s.n_iq, "device_iq": s.device_iq,
             "annotations": [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations]} for i, s in enumerate(ss)]})
        assert r.accepted and [q.ref for q in r.snippets] == list(range(len(ss)))
    finally:
        argus.shutdown()


# ------------------------------------------------------------------------------------------------ the follower
def follower(lib, folder, out, **kw) -> Follower:
    led = kw.pop("ledger", None)
    kw.setdefault("center_hz", FC)
    return Follower(folder, out, loop_of(lib, ledger=led), **kw)


def lines(out) -> dict:
    """The last line of every (file, annotation)."""
    return {(j["file"], j["annotation"]): j for j in map(json.loads, (out / "labels.jsonl").read_text().splitlines())}


def test_a_finished_folder_is_labelled_once(lib, scene, tmp_path):
    x, boxes = scene
    sink, out = tmp_path / "sink", tmp_path / "out"
    n = 0
    for f, ss in cut_frames(x, FS, FC, boxes).items():
        for k, s in enumerate(ss):                         # labels of an earlier run lie in the metadata: they must not be believed
            write_sink(sink, [s], name=f"snip_ch0_f{f}_s{k}", label="LTE_downlink", extra={"nacw:level": "confirmed", "nacw:identity": {"pci": 7}})
            n += 1
    before = {p.name: p.read_bytes() for p in sink.iterdir()}
    f = follower(lib, sink, out, once=True, budget_fraction=WHATEVER_IT_TAKES, metrics_out=tmp_path / "rt_metrics.json")
    s = f.run()
    assert {p.name: p.read_bytes() for p in sink.iterdir()} == before                                   # the sink's files are only read
    assert s["snippets"] == n and s["share_verified_or_better"] > 0.9
    got = lines(out)
    assert len(got) == n and not any("LTE" in j["label"] for j in got.values())
    for (name, k), j in got.items():
        m = json.loads((out / "labels" / f"{name}.sigmf-meta").read_text())
        a = m["annotations"][k]
        assert (a["core:label"], a["nacw:level_text"], a["nacw:entry"]) == (j["label"], j["level"], j["entry"])
        assert a["core:sample_count"] and a["wfgt:frame_number"] == j["frame"] and m["global"]["core:dataset"] == f"{name}.sigmf-data"
        assert set(j["identity"]) <= set(LABEL_IDENTITY)
    text = (out / "labels.jsonl").read_text() + "".join(p.read_text() for p in (out / "labels").iterdir())
    assert "ARGUS" not in text.replace("nacw argus", "") and "C3:11" not in text.upper() and "c31122" not in text.lower()   # the advertiser's name, its address
    led = json.loads((out / "ledger.json").read_text())
    assert any(e["waveform_id"] == "bluetooth_le" and e["level"] == "confirmed" for e in led["entries"])
    d = json.loads((tmp_path / "rt_metrics.json").read_text())                                          # the dashboard's own fields
    mk = d["recent_decodes"]
    assert d["snippets_seen"] == n and mk and all(set(m) == {"f_hz", "mod", "crc_ok", "f_lo_hz", "f_hi_hz", "age_s"} for m in mk)
    assert any(m["crc_ok"] and abs(m["f_hz"] - 2426e6) < 1 and "Bluetooth" in m["mod"] for m in mk)


def test_a_folder_that_fills_while_it_is_followed_and_a_restart(lib, scene, tmp_path):
    x, boxes = scene
    fr = cut_frames(x, FS, FC, boxes)
    sink, out = tmp_path / "sink", tmp_path / "out"
    sink.mkdir()
    f = follower(lib, sink, out, budget_fraction=20.0, flush_s=0.2)
    th = threading.Thread(target=lambda: f.run(idle_exit_s=60.0))
    th.start()
    half = list(fr)[: len(fr) - 3]
    try:
        for k in half:
            write_sink(sink, fr[k], "container", name=f"snip_pack{k}")
            time.sleep(0.07)
        end = time.monotonic() + 60
        while time.monotonic() < end and not (f.stats["files"] == len(half) and f.loop.live.idle()):
            time.sleep(0.05)
    finally:
        f.stop = True
        th.join(60)
    a = lines(out)
    assert f.stats["files"] == len(half) and len(a) == sum(len(fr[k]) for k in half)
    assert any(j["level"] == "confirmed" for j in a.values()) and all(j["after_s"] >= 0 for j in a.values())
    # a new process goes on: it reads only what came since, and what it knew explains it at once
    for k in list(fr)[len(fr) - 3:]:
        write_sink(sink, fr[k], "container", name=f"snip_pack{k}")
    state = json.loads((out / "state.json").read_text())
    g = follower(lib, sink, out, ledger=restart_ledger(out / "ledger.json"), resume=state, once=True)
    s = g.run()
    assert s["files"] == 3 and s["snippets"] == sum(len(fr[k]) for k in list(fr)[len(fr) - 3:])
    first = [json.loads(q) for q in (out / "labels.jsonl").read_text().splitlines()][-s["stats"]["label_lines"]:][: len(fr[list(fr)[-3]])]
    assert np.mean([j["level"] in ("verified", "confirmed") for j in first]) > 0.8


def test_the_command_refuses_to_write_into_the_sink(tmp_path, capsys):
    from nacw.cli import main
    (tmp_path / "sink").mkdir()
    assert main(["argus-follow", str(tmp_path / "sink"), "--out", str(tmp_path / "sink" / "labels")]) == 2
    assert "must not lie inside" in capsys.readouterr().err


def test_the_replayer_links_and_paces(tmp_path, scene):
    from tools.argus_replay_sink import play as replay
    x, boxes = scene
    rec, out = tmp_path / "rec", tmp_path / "out"
    for f, ss in list(cut_frames(x, FS, FC, boxes).items())[:3]:
        write_sink(rec, ss, "container", name=f"snip_pack{f}")
    r = replay(rec, out, speed=4.0, loops=2)
    names = sorted(p.name for p in out.iterdir())
    assert r["files"] == 6 and all(p.is_symlink() for p in out.iterdir()) and len(names) == 12
    assert r["stream_s"] == pytest.approx(2 * 3 * 0.065536, abs=1e-3) and r["stream_s"] / 4 - 1e-3 <= r["seconds"] < r["stream_s"] / 4 + 0.5      # both are rounded to a millisecond


def test_frames_of_two_runs_of_the_application_are_not_mixed_when_the_follower_is_behind(lib, scene, tmp_path):
    x, boxes = scene
    fr = cut_frames(x, FS, FC, boxes)
    sink = tmp_path / "sink"
    for run in (0, 1):
        for k in (1, 2, 3, 4, 5):
            write_sink(sink, fr[k], "container", name=f"r{run}_snip_pack{k}")
            time.sleep(0.002)
    f = follower(lib, sink, tmp_path / "out")
    f.poll()
    assert [p[1] for p in f.pend] == [1, 2, 3, 4, 5] * 2 and all(len(p[2]) == len(fr[p[1]]) for p in f.pend)
