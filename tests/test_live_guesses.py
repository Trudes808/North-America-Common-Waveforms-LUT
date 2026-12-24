"""The last best guesses in the live loop (pipeline.live_guesses, phase 15L): file mode's last rules asked of ledger entries, on recordings and on
snippets. Stage 1 is a stub that names nothing (or one record), so every entry gets where a real unknown gets: parked. The recordings are synthetic, those
in 3450-3550 MHz included."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.types import Classification, Level
from nacw.integrations.argus.geometry import frame_geometry
from nacw.integrations.argus.loop import StreamLoop
from nacw.integrations.argus.messages import SnippetBatchMessage
from nacw.integrations.argus.stream import SnippetStream
from nacw.pipeline import artefacts as af
from nacw.pipeline import leftovers as lo
from nacw.pipeline import scheduler
from nacw.pipeline.ledger import Ledger
from nacw.pipeline.live_guesses import FIRST_S, Seen, spread
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig
from nacw.stage1_lut.band_score import Decision
from tests._argus import cut_frames
from tests.test_artefacts import CLOCK, noise, ofdm

FS = 20e6
FRAME, ROW, BIN = 0.0125, 25e-6, FS / 1024
X410 = "USRP X410, RX ch0"


@pytest.fixture(scope="module")
def library():
    return load_library()


class Match:
    def __init__(self, entry, conf=0.6):
        self.entry, self.conf, self.variant, self.decode, self.label = entry, conf, "", None, entry["label"]


@pytest.fixture
def stage1(monkeypatch):
    """What stage 1 says of every box: nothing, or `stage1.record`."""
    class S:
        record = None
    s = S()
    monkeypatch.setattr(scheduler, "measure_track", lambda t, view, want_fm=True: {
        "measured": True, "fc_hz": t.fc, "fs_hz": 1e6, "mod": {"snr_db": 12.0, "class": "noise", "class_conf": 0.9}, "lines": {}, "coarse": {}, "ofdm": {}})

    def decide(*a, **k):
        if s.record is None:
            return Decision(None, [], "no entry passes")
        m = Match({**s.record, "waveforms": []})
        return Decision(m, [m], "ok")
    monkeypatch.setattr(scheduler, "decide_v2", decide)
    return s


def tone(f, fc, amp, n, t0=0.0, t1=1e9):
    t = np.arange(n) / FS
    return (amp * np.exp(2j * np.pi * (f - fc) * t) * ((t >= t0) & (t < t1))).astype(np.complex64)


def recording(folder, x, fc, hw=X410, backend="numpy"):
    p = folder / "look.sigmf-data"
    x.astype(np.complex64).tofile(p)
    p.with_name("look.sigmf-meta").write_text(json.dumps({"global": {"core:sample_rate": FS, "core:datatype": "cf32_le", "core:hw": hw}}))
    return CaptureIQ(p, "cf32_le", FS, fc, backend=backend)


def live_of(library, ledger=None, **kw):
    kw = {"split_wide": False, "sweeps": False, "emitters": False, "measure_engine": "legacy", "spot_check_every": 0, "receiver_profile": "none",
          "max_credit_s": 1e6, **kw}
    return LiveClassifier(library, ledger=ledger, config=LiveConfig(**kw))


def play(live, iq, boxes, seconds, budget=10.0, t0=0.0, look="A"):
    """boxes [(centre, width, time, duration)], submitted frame by frame as they end."""
    for k in range(int(round(seconds / FRAME))):
        a, b = k * FRAME, (k + 1) * FRAME
        live.submit([Detection(f - w / 2, f + w / 2, t0 + t, d, iq, t0, "recording", k, BIN, ROW, FRAME, look, FS, iq.fc) for f, w, t, d in boxes if a <= t < b], t0 + b, look)
        live.step(budget)
    return live


def only(live):
    es = list(live.ledger.entries.values())
    assert len(es) == 1, live.ledger.to_markdown()
    return es[0]


def every(f, w, dur, n=40, first=1, step=1):
    return [(f, w, FRAME * k + 0.002, dur) for k in range(first, n, step)]


# ------------------------------------------------------------------------------------------------ a line
@pytest.fixture(scope="module")
def clock(tmp_path_factory):
    """0.5 s of noise with a clock line of the X410's tree."""
    n = int(0.5 * FS)
    return recording(tmp_path_factory.mktemp("clock"), noise(n) + tone(CLOCK, 948e6, 0.1, n), 948e6)


def test_a_clock_line_is_found_once_and_then_only_seen_again(clock, library, stage1):
    live = play(live_of(library), clock, every(CLOCK, 0.2e6, 0.002), 0.5)
    e = only(live)
    assert (e.label, e.level, e.library_entry, e.how) == ("clock_interference", Level.CANDIDATE, "clock_interference", af.HOW_CLOCK)
    assert "30.72 MHz clock tree x 31" in e.evidence and "source unknown" in e.evidence and e.state == "parked" and e.waveform_id == ""
    assert e.stage_level == Level.DETECTED and e.was["label"] == "signal"
    labs = [live.labels[i] for i in sorted(live.labels)]
    assert len(labs) == 39 and {(x.label, x.entry_level, x.status) for x in labs} == {("~clock_interference", "candidate", "explained")}      # the ones before it too
    assert all(0 < x.confidence <= 0.95 for x in labs)
    assert live.stats["guess_boxes"] <= live.cfg.guess_boxes and live.stats["measured"] == 1 and live.stats["guessed_line"] == 1
    assert live.seconds["guesses"] > 0 and FIRST_S <= e.reached["guessed"] < FIRST_S + 3 * FRAME


def test_nothing_past_the_time_reached_is_read(clock, library, stage1, monkeypatch):
    """And the same recording cut off at a time gives the same answer up to there."""
    live = live_of(library)
    seen = []
    real = CaptureIQ.read_rows

    def spy(self, starts, counts, width, xp=np):
        seen.extend((live.now, int(a) + int(n)) for a, n in zip(starts, counts))
        assert all(int(a) + int(n) <= live.now * FS + 1 for a, n in zip(starts, counts))
        return real(self, starts, counts, width, xp)
    monkeypatch.setattr(CaptureIQ, "read_rows", spy)
    play(live, clock, every(CLOCK, 0.2e6, 0.002), 0.4)
    assert len(seen) > 32 and only(live).how == af.HOW_CLOCK


def test_a_line_that_ends_is_taken_back_by_a_longer_average(tmp_path, library, stage1):
    n = int(1.2 * FS)
    iq = recording(tmp_path, noise(n) + tone(CLOCK, 948e6, 0.1, n, 0.0, 0.27), 948e6)
    live = live_of(library)
    boxes = every(CLOCK, 0.2e6, 0.002, 20) + every(945e6, 0.2e6, 0.002, 95)
    play(live, iq, boxes, 0.3)
    at = lambda: next(e for e in live.ledger.entries.values() if abs(e.fc - CLOCK) < 1e5)                                 # noqa: E731
    assert at().how == af.HOW_CLOCK
    for k in range(24, 96):
        live.submit([], (k + 1) * FRAME, "A")
        live.step(10.0)
    e = at()
    assert e.how == "" and e.was == {} and e.label_text == "signal" and live.stats["guess_undone"] == 1 and live.stats["guess_averages"] >= 3
    assert all(x.label == "signal" for x in live.labels.values())


@pytest.mark.parametrize("case", ["off the grid", "another radio", "a burst on top", "half and half", "a stage named it"])
def test_what_is_no_line_stays_open(tmp_path, library, stage1, case):
    fc, n, f, hw = 948e6, int(0.5 * FS), CLOCK, X410
    if case == "off the grid":
        f += 37e3
    if case == "another radio":
        hw = "USRP N320"
    x = noise(n) + tone(f, fc, 0.1, n)
    boxes = every(f, 0.2e6, 0.002)
    if case in ("a burst on top", "half and half"):
        for i, (_, _, t, d) in enumerate(boxes):
            if case == "a burst on top" or i % 4:                        # three boxes of four
                a, b = int(t * FS), int((t + d) * FS)
                x[a:b] += np.convolve(noise(b - a, 5 + i), np.sinc(np.arange(-200, 201) / 100.0) / 100.0, "same") * 5 * np.exp(2j * np.pi * (f - fc) * np.arange(b - a) / FS)
    live = live_of(library)
    if case == "a stage named it":
        play(live, recording(tmp_path, x, fc, hw), boxes[:3], 0.1)
        e = only(live)
        e.unguess()
        live._apply_cl(e, Classification("LMR_800MHz_trunked/P25", Level.VERIFIED, 0.97, "lmr_800_trunked", waveform_id="p25_phase1"), None)
        live.stats["guess_averages"] = 0
        play(live, recording(tmp_path, x, fc, hw), boxes, 0.5, t0=0.1)
        assert (e.label, e.level, e.how, e.was) == ("LMR_800MHz_trunked/P25", Level.VERIFIED, "", {}) and not live.stats["guessed_line"]
        return
    e = only(play(live, recording(tmp_path, x, fc, hw), boxes, 0.5))
    assert e.label_text == "signal" and e.level == Level.DETECTED and not e.was and live.stats["guess_averages"] >= 1


# ------------------------------------------------------------------------------------------------ a band's licence
def bursts(folder, library, fc, steady=False, backend="numpy", w=8e6, seconds=0.5, dur=0.001):
    n = int(seconds * FS)
    x = noise(n)
    at = every(fc + 1e6, w, dur, int(seconds / FRAME))
    s = ofdm(n if steady else int(dur * FS) + 8, 30e3, w) * 0.8
    if steady:
        x += s[:n] * np.exp(2j * np.pi * 1e6 * np.arange(n) / FS)
    else:
        for _, _, t, d in at:
            a = int(t * FS)
            x[a: a + int(d * FS)] += s[: int(d * FS)] * np.exp(2j * np.pi * 1e6 * np.arange(int(d * FS)) / FS)
    return recording(folder, x.astype(np.complex64), fc, "a receiver", backend), at


def test_a_burst_in_a_licensed_band_is_a_best_guess(tmp_path, library, stage1):
    iq, at = bursts(tmp_path, library, 3800.3e6)
    e = only(play(live_of(library), iq, at, 0.5))
    assert (e.label, e.level, e.how) == ("cellular_TDD_C-band", Level.CANDIDATE, lo.HOW_BAND)
    assert e.confidence == lo.HIGH and "30 kHz subcarriers" in e.evidence and "licensed to this service alone" in e.evidence


@pytest.mark.parametrize("fc,steady", [(3800.3e6, True), (3500.3e6, True), (3551.0e6, False), (2450.3e6, False)])
def test_no_guess_without_a_burst_or_a_band_of_one(tmp_path, library, stage1, fc, steady):
    iq, at = bursts(tmp_path, library, fc, steady)
    e = only(play(live_of(library), iq, at, 0.5))
    assert e.label_text == "signal" and not e.was


def test_a_burst_where_two_services_share_takes_the_shared_label_and_nothing_is_measured_to_tell_them_apart(tmp_path, library, stage1, monkeypatch):
    iq, at = bursts(tmp_path, library, 3500.3e6)
    monkeypatch.setattr(lo, "prefix_sigmas", lambda *a: pytest.fail("a cyclic prefix was looked for"))
    monkeypatch.setattr(CaptureIQ, "extract", lambda *a, **k: pytest.fail("the band was cut out"))
    e = only(play(live_of(library), iq, at, 0.5))
    assert (e.label, e.library_entry, e.level, e.how, e.confidence) == ("pulses_3.45GHz_cellular_or_radar", "pulses_3450", Level.CANDIDATE, lo.HOW_SHARED, lo.LOW)
    assert "subcarriers" not in e.evidence and not e.attempts and e.waveform_id == ""


# ------------------------------------------------------------------------------------------------ nothing but noise
@pytest.mark.parametrize("case", ["noise", "one burst"])
def test_a_guess_of_stage_1_on_nothing_but_noise_is_withdrawn(tmp_path, library, stage1, case):
    rec = next(e for e in library["entries"] if e["id"] == "cell_850_ul")
    assert rec["id"] in af.burst_records(library)
    stage1.record = rec
    n, fc = int(0.5 * FS), 836.3e6
    x = noise(n, 2)                                                       # (one box of noise in some hundreds steps up by 5 sigma, and one is enough to keep the guess)
    boxes = every(fc + 3e6, 0.4e6, 0.002)
    if case == "one burst":
        for _, _, t, d in boxes[::3]:
            a, b = int(t * FS), int((t + d) * FS)
            x[a:b] += tone(fc + 3e6, fc, 0.4, b - a)
    live = play(live_of(library), recording(tmp_path, x, fc, "a receiver"), boxes, 0.5)
    e = only(live)
    assert e.stage_level == Level.CANDIDATE and e.stage_label == rec["label"]
    if case == "noise":
        assert (e.label, e.level, e.library_entry, e.how, e.evidence) == ("signal", Level.DETECTED, "", "none", af.NOISE)
        assert {x.label for x in live.labels.values()} == {"signal"} and live.stats["guess_withdrawn"] == 1
    else:
        assert e.label == rec["label"] and e.level == Level.CANDIDATE and not e.was


# ------------------------------------------------------------------------------------------------ the loop around it
def test_a_guess_costs_credit_and_waits_for_it(clock, library, stage1):
    live = live_of(library, max_credit_s=30.0)
    play(live, clock, every(CLOCK, 0.2e6, 0.002), 0.2, budget=1.0)
    live._guess_cost["average"] = 5.0
    live.credit = 0.0
    play_on = [(k + 1) * FRAME for k in range(16, 39)]
    for t in play_on:
        live.submit([], t, "A")
        done = live.step(0.05)
    assert live.stats["guess_averages"] == 0 and done["deferred"] == 1 and live._guess_due() == ("average", "A") and not live.idle()
    live.step(10.0)
    assert live.stats["guess_averages"] == 1 and only(live).how == af.HOW_CLOCK and live.idle()
    kinds = [x["item"] for x in live.trace]
    assert kinds.index("measure") < kinds.index("guess")


def test_switched_off_the_loop_is_as_it_was(clock, library, stage1):
    live = play(live_of(library, guesses=False), clock, every(CLOCK, 0.2e6, 0.002), 0.5)
    e = only(live)
    assert e.label_text == "signal" and live.seconds["guesses"] == 0 and not live._watched


def test_the_loop_decides_by_what_the_stages_said(clock, library, stage1):
    """A guessed entry ranks, folds and matches as the unknown it is, and a stage's result replaces the guess."""
    live = play(live_of(library), clock, every(CLOCK, 0.2e6, 0.002), 0.5)
    e = only(live)
    assert not live._spot_labelled(e) and live.ledger.geometry_match(e.f_lo, e.f_hi, BIN) == [e]
    live._apply_cl(e, Classification("X/Y", Level.CONFIRMED, 1.0, "x", waveform_id="p25_phase1"), None)
    assert (e.label, e.level, e.how, e.evidence, e.was, e.stage_level) == ("X/Y", Level.CONFIRMED, "", "", {}, Level.CONFIRMED)


def test_a_guess_given_before_the_measurement_does_not_keep_a_box_from_being_split(clock, library, stage1):
    """A box that names no waveform is asked while it waits to be described; then it is measured, parked, and split like any unknown."""
    cut = []
    live = live_of(library, sweeps=True, split_wide=True)
    live.splitter = lambda lv, e: (cut.append(e.eid), ([], {"method": "test"}))[1]
    live._low, low = (lambda: []), live._low                               # nothing is described yet
    boxes = every(CLOCK, 0.2e6, 0.002)
    live._splittable = lambda e: True
    play(live, clock, boxes, 0.4)
    e = only(live)
    assert (e.state, e.stage, e.how) == ("pending", "unmeasured", af.HOW_CLOCK) and e.stage_level == Level.DETECTED
    assert {(x.label, x.status) for x in live.labels.values()} == {("~clock_interference", "pending")}
    for x in (live._split_queue, live._split_done, cut):                 # (it was queued when it came: again after the measurement)
        x.clear()
    live._low = low
    live.step(10.0)
    assert e.state == "parked" and e.how == af.HOW_CLOCK and cut == [e.eid] and {x.status for x in live.labels.values()} == {"explained"}


def test_a_saved_guess_is_read_back_and_asked_again(clock, library, stage1, tmp_path):
    live = play(live_of(library), clock, every(CLOCK, 0.2e6, 0.002), 0.5)
    path = live.ledger.save(tmp_path / "ledger.json")
    row = next(iter(json.loads(path.read_text())["entries"]))
    assert row["label"] == "clock_interference" and row["level"] == "candidate" and row["how"] == af.HOW_CLOCK
    led = Ledger.load(path)
    e = next(iter(led.entries.values()))
    assert e.stage_level == Level.DETECTED and e.label_text == "~clock_interference"
    again = live_of(library, ledger=led)
    again.now = 0.5
    play(again, clock, every(CLOCK, 0.2e6, 0.002), 0.5, t0=0.5)
    assert len(again.ledger) == 1 and e.how == af.HOW_CLOCK and again.stats["measured"] == 0 and again.stats["guess_boxes"] >= 1


def test_transforms_are_spread_over_what_is_held():
    see = Seen(type("S", (), {"rate": 1e6, "fc": 0.0, "backend": "numpy", "n": 10 ** 7})(), 0, 10 ** 7)
    out = spread([(see, 0, 1000), (see, 5000, 5000 + 64000)], 1000, 32)
    assert sum(len(s) for _, s, _ in out) == 32 and sum(w for _, _, w in out) == pytest.approx(0.065)
    assert all((s >= 5000).all() and (s <= 68000).all() for _, s, _ in out[1:]) and out[0][1].tolist() == [0]
    assert [s.tolist() for _, s, _ in spread([(see, 10, 2010)], 1000, 32)] == [[10, 510, 1010]] and spread([], 1000, 32) == []


def test_an_average_forgets():
    g = af.Growing(FS, 0.0, FIRST_S, np)
    assert 16.5 * g.n <= FIRST_S * FS < 33 * g.n
    g.passed(af.MEMORY_S)
    g.seconds, g.squares = 4.0, 1.0
    assert g.share == 0.5
    g.passed(af.MEMORY_S / 2)
    assert g.span == af.MEMORY_S and g.seconds == 2.0 and g.squares == 0.25


# ------------------------------------------------------------------------------------------------ on the device
@pytest.mark.gpu
def test_the_device_says_what_numpy_says(tmp_path, library, stage1):
    got = {}
    for backend in ("numpy", "cupy"):
        d = tmp_path / backend
        d.mkdir()
        iq, at = bursts(d, library, 3800.3e6, backend=backend)
        e = only(play(live_of(library), iq, at, 0.5))
        got[backend] = (e.label, e.level, e.how, e.confidence, e.evidence)
        n = int(0.5 * FS)
        (d / "line").mkdir()
        e = only(play(live_of(library), recording(d / "line", noise(n) + tone(CLOCK, 948e6, 0.1, n), 948e6, backend=backend), every(CLOCK, 0.2e6, 0.002), 0.5))
        got[backend] += (e.label, e.level, e.how, e.confidence, e.evidence)
    assert got["numpy"] == got["cupy"]


@pytest.mark.gpu
def test_a_prefix_on_the_device_is_the_hosts_and_alone_or_among_others_the_same():
    import cupy as cp
    ys = [noise(20000, 3), ofdm(20000, 30e3, 8e6) + 0.3 * noise(20000, 4), ofdm(7001, 15e3, 8e6), noise(300, 5), ofdm(140000, 30e3, 8e6)]
    fs = [20e6, 20e6, 20e6, 20e6, 20e6]
    for scs in (15e3, 30e3):
        host = lo.prefix_sigmas(ys, fs, scs)
        assert host == [lo.prefix_sigma(y, f, scs) for y, f in zip(ys, fs)]
        dev = lo.prefix_sigmas([cp.asarray(y) for y in ys], fs, scs)
        np.testing.assert_allclose(dev, host, rtol=2e-3, atol=1e-6)
        assert dev == [lo.prefix_sigmas([cp.asarray(y)], [f], scs)[0] for y, f in zip(ys, fs)]
    assert host[1] > lo.PREFIX_SIGMA > host[0]


# ------------------------------------------------------------------------------------------------ snippets
SFS = 12.5e6                                                   # (frames of 512 rows of 1024: 42 ms)
G = frame_geometry(SFS)


def stream(library, x, fc, boxes, mode, **kw):
    lp = StreamLoop(library, center_hz=fc, receiver={"core:hw": X410}, backend="numpy", config=LiveConfig(
        split_wide=False, sweeps=False, emitters=False, measure_engine="legacy", spot_check_every=0, receiver_profile="none", max_credit_s=1e6), **kw)
    changed = []
    for f, ss in cut_frames(x, SFS, fc, boxes, mode).items():
        lp.feed(SnippetBatchMessage(ss, f))
        lp.work(10.0)
        changed += lp.changes()
    return lp, changed


def scene(kind, seconds=0.8):
    """(samples, centre, boxes): a steady line on a clock's grid, or steady emission in a licensed band, or short bursts of it."""
    n = int(seconds * SFS)
    x, t = noise(n, 9), np.arange(n) / SFS
    frame = G["frame_s"]
    if kind == "line":
        fc = 948.4e6
        x += (0.1 * np.exp(2j * np.pi * (CLOCK - fc) * t)).astype(np.complex64)
        return x, fc, [(CLOCK - 0.1e6, CLOCK + 0.1e6, 0.0, seconds)]
    fc, w = 3800.3e6, 4e6
    s = noise(n, 10)
    X = np.fft.fft(s)
    X[np.abs(np.fft.fftfreq(n, 1 / SFS)) > w / 2] = 0
    s = np.fft.ifft(X).astype(np.complex64) * 1.5
    at = [(k * frame + 0.010, 0.002) for k in range(int(seconds / frame))]
    if kind == "steady":
        x += s
    else:
        for a, d in at:
            i, j = int(a * SFS), int((a + d) * SFS)
            x[i:j] += s[i:j]
    return x, fc, [(fc - w / 2, fc + w / 2, a, d) for a, d in at]


def zero_filled(monkeypatch):
    """The stream as it must not be: what was not delivered is taken for samples, all zero."""
    def rows(self, starts, counts, width, xp=np):
        out = xp.zeros((len(starts), width), xp.complex64)
        for r, (a, n) in enumerate(zip(starts, counts)):
            for s in self.snips:
                y = s.iq if s.D == 1 else np.repeat(s.iq, s.D)
                i, j = max(a, s.s0), min(a + n, s.s0 + len(y))
                if j > i:
                    out[r, i - a: j - a] += y[i - s.s0: j - s.s0] * np.exp(2j * np.pi * s.nu * np.arange(i, j))
        return out
    monkeypatch.setattr(SnippetStream, "holds", lambda self, a, n: a >= 0)
    monkeypatch.setattr(SnippetStream, "held_runs", lambda self, a, b: [(a, b)])
    monkeypatch.setattr(SnippetStream, "read_rows", rows)


def test_time_only_snippets_of_an_always_busy_band_show_a_line(library, stage1):
    x, fc, boxes = scene("line")
    lp, changed = stream(library, x, fc, boxes, "time_only")
    e = only(lp.live)
    assert e.how == af.HOW_CLOCK and e.level == Level.CANDIDATE and "30.72 MHz clock tree" in e.evidence
    assert {(y.label, y.level) for y in lp.labels.values()} == {("~clock_interference", "best guess")} and changed[-1].label == "~clock_interference"


@pytest.mark.parametrize("mode", ["time_only", "frequency"])
@pytest.mark.parametrize("kind", ["steady", "bursts"])
def test_no_label_comes_from_samples_that_were_not_delivered(library, stage1, monkeypatch, mode, kind):
    """A box cut out exactly: before and after it nothing was delivered. Whether it steps up in power, nobody knows, so nothing names it, burst or not. Read as
    zeros, the gap would make a burst of either."""
    x, fc, boxes = scene(kind)
    lp, _ = stream(library, x, fc, boxes, mode)
    e = only(lp.live)
    assert e.label_text == "signal" and not e.was
    if mode == "frequency":
        assert lp.live.stats["guess_boxes"] == 0
    zero_filled(monkeypatch)
    lp, _ = stream(library, x, fc, boxes, mode)
    assert only(lp.live).how == lo.HOW_BAND                              # so this test would see it


def test_a_burst_inside_a_longer_whole_band_snippet_is_measured(library, stage1):
    x, fc, boxes = scene("bursts")
    other = [(fc + 5e6, fc + 5.5e6, t - 0.009, d + 0.02) for _, _, t, d in boxes]                 # something else that keeps the snippet open
    x += (0.5 * np.exp(2j * np.pi * 5.25e6 * np.arange(len(x)) / SFS)).astype(np.complex64)
    lp, _ = stream(library, x, fc, boxes + other, "time_only")
    e = min(lp.live.ledger.entries.values(), key=lambda e: abs(e.params.fc_hz - fc))
    assert e.how == lo.HOW_BAND and e.label == "cellular_TDD_C-band"


def test_a_band_seen_only_while_something_is_on_has_no_steady_lines(library, stage1):
    """An unmodulated burst on a clock's frequency: in every snippet it is on from end to end. Whether it is always there, the snippets cannot say."""
    n = int(0.8 * SFS)
    fc, frame = 948.4e6, G["frame_s"]
    at = [(k * frame + 0.010, 0.020) for k in range(int(0.8 / frame))]
    x = noise(n, 9)
    for a, d in at:
        i, j = int(a * SFS), int((a + d) * SFS)
        x[i:j] += (0.3 * np.exp(2j * np.pi * (CLOCK - fc) * np.arange(i, j) / SFS)).astype(np.complex64)
    lp, _ = stream(library, x, fc, [(CLOCK - 0.1e6, CLOCK + 0.1e6, a, d) for a, d in at], "time_only")
    e = only(lp.live)
    look = next(iter(lp.live._watched.values()))
    assert e.label_text == "signal" and isinstance(look.art.av, af.NoAverage) and look.growing.share < 0.75


def test_a_box_too_wide_to_be_decimated_is_not_taken_for_the_whole_band():
    """A frequency-mode snippet at the full rate, in the middle of the band: low-passed to its box, so what lies beside the box is not there."""
    x = noise(30000)
    st = SnippetStream(SFS, 0.0, backend="numpy")
    st.add([(0, x[:9000], SFS, 0.0, [(-3e6, 3e6)], None)])
    assert st.held_runs(0, 9000) == [] and not st.holds(100, 100)
    st.add([(9000, x[9000:20000], SFS, 0.0, [(-3e6, 3e6), (1e6, 2e6)], None)])
    assert st.held_runs(0, 30000) == [(9000, 20000)]


def test_the_stream_reads_what_it_holds_and_nothing_else():
    x = noise(30000)
    st = SnippetStream(SFS, 0.0, backend="numpy")
    st.add([(1000, x[1000:9000], SFS, 0.0, [], None)])
    st.add([(9000, x[9000:12000], SFS, 0.0, [], None), (20000, x[20000:30000], SFS, 0.0, [], None)])
    assert st.held_runs(0, 40000) == [(1000, 12000), (20000, 30000)] and st.held_runs(5000, 21000) == [(5000, 12000), (20000, 21000)]
    assert st.holds(1000, 11000) and not st.holds(999, 10) and not st.holds(11990, 20) and not st.holds(13000, 10)
    y = st.read_rows([8000, 20000], [2000, 100], 2048)
    assert (y[0, :2000] == x[8000:10000]).all() and not y[0, 2000:].any() and (y[1, :100] == x[20000:20100]).all()
    with pytest.raises(ValueError, match="not delivered"):
        st.read_rows([11990], [20], 32)
