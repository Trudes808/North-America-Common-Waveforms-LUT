"""Phase 18I: the receiver's image asked of frequency-mode snippets (nacw.integrations.argus.mirror), and of packets a search does not count.

An image (mirrored about the tuned frequency, spectrum reversed, 36 dB weaker) is recognised from the two cut-outs with the number the whole band gives. Two emissions of
one waveform with content of their own at mirrored frequencies at the same time stay two, however unequal: Bluetooth BR, LE 1M, DMR."""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.types import Event, Level, VerifyResult
from nacw.integrations.argus.loop import StreamLoop, wanted_cuts
from nacw.integrations.argus.messages import SnippetBatchMessage
from nacw.integrations.argus.stream import SnippetStream
from nacw.pipeline import images as im
from nacw.pipeline.scheduler import LiveConfig
from tests._argus import cut_frames, snip, time_only
from tests.test_images import DUR, FC, FS, STRONG, frames, record, result

BACKENDS = ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)]
KINDS = [("bluetooth_classic", 20e6, 2440e6, 6e6, 1e6, 0.12), ("bluetooth_le", 20e6, 2440e6, 6e6, 2e6, 0.12), ("dmr", 4e6, 460e6, 700e3, 12.5e3, 0.4)]


@pytest.fixture(scope="module")
def library():
    return load_library()


def load(path):
    return np.fromfile(path, np.complex64)


def stream(snips, fs, fc, backend="numpy", origin=0):
    st = SnippetStream(fs, fc, backend=backend, origin=origin)
    xp = st._ch.xp
    st.add([(s.orig_sample_start, xp.asarray(s.device_iq), s.sample_rate_hz, s.center_freq_hz, [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations], None) for s in snips])
    return st


def bursts_of(waveform, bursts, seconds):
    """The events of the packets of a scene, and the times of its boxes."""
    b = [(s, e) for s, e in bursts if e - s > 2e-4 and e < 0.95 * seconds] if waveform != "dmr" else [(0.1 * seconds, 0.3 * seconds), (0.5 * seconds, 0.9 * seconds)]
    assert len(b) >= 2
    return b[:12]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("waveform,fs,fc,off,width,seconds", KINDS)
def test_an_image_is_one_and_an_emission_of_its_own_is_none(tmp_path, waveform, fs, fc, off, width, seconds, backend):
    x, b = frames(waveform, 7, seconds, fs)
    same = {"same transmitter a moment later": frames(waveform, 7, seconds, fs, 0.0317 * seconds)[0], "another": frames(waveform, 11, seconds, fs)[0]}
    # ... and the worst case: the same transmitter's packets begin together (one access code, sync word or address at the same instant), and go on differently
    first = {"image": np.conj(x), **same}
    b = bursts_of(waveform, b, seconds)
    ev = [Event(s, e, fc + k * off - width / 2, fc + k * off + width / 2) for s, e in b for k in (1, -1)]
    box = max(1.2 * width, 40e3)
    seen = {}
    for name, y in first.items():
        for db in (20.5, 25.0, 36.0) if name != "image" else (25.0, 36.0):
            p = record(tmp_path, "scene", [(x, off, 60.0), (y, -off, 60.0 - db)], fs, fc, bw=width)
            z = load(p)
            row = int(1e-5 * fs)                                                   # the detector's edges: a little before and after
            cuts = [snip(z, fs, fc, fc + k * off - box / 2, fc + k * off + box / 2, max(0, int(s * fs) - row * (1 + (k < 0))), int((e - s) * fs) + 3 * row)
                    for s, e in b for k in (1, -1)]
            asked: dict = {}
            got = im.find_images(stream(cuts, fs, fc, backend), [result(waveform, *ev)], asked)
            whole = im.find_images(CaptureIQ(p, "cf32_le", fs, fc, backend="numpy"), [result(waveform, *ev)])
            assert not asked["missing"] and len(asked["answered"]) == len(ev)
            assert [(c.t0, c.fc) for c in got] == [(c.t0, c.fc) for c in whole], (name, db)
            assert len(got) == (len(b) if name == "image" else 0) and all(c.fc < fc and abs(c.db - db) < 1.5 for c in got), (name, db)
            if got:
                assert max(abs(c.db - w.db) for c, w in zip(got, whole)) < 0.5 and max(abs(c.share - w.share) for c, w in zip(got, whole)) < 0.05
            seen[name, db] = max(m[1] for m in stream(cuts, fs, fc).mirrored([(s, e, -off, width) for s, e in b]))
    assert max(v for (n, _), v in seen.items() if n != "image") < 0.1 and min(v for (n, _), v in seen.items() if n == "image") > 0.5, seen


def test_packets_that_begin_together_with_one_access_code_are_two(tmp_path):
    """Two transmitters of one piconet or trunked system begin with the same bits at the same instant: only a mirrored copy counts."""
    for waveform, fs, fc, off, width, seconds in KINDS:
        x, b = frames(waveform, 7, seconds, fs)
        s, e = bursts_of(waveform, b, seconds)[0]
        n = int(max(64 / width, 20e-6) * fs) + int(s * fs)
        y = np.concatenate([x[:n], frames(waveform, 11, seconds, fs)[0][n:]])       # the first instant is the very same signal, not mirrored
        z = load(record(tmp_path, "together", [(x, off, 60.0), (y, -off, 30.0)], fs, fc, bw=width))
        box = max(1.2 * width, 40e3)
        cuts = [snip(z, fs, fc, fc + k * off - box / 2, fc + k * off + box / 2, int(s * fs), int((e - s) * fs)) for k in (1, -1)]
        ev = [Event(s, e, fc + k * off - width / 2, fc + k * off + width / 2) for k in (1, -1)]
        asked: dict = {}
        assert im.find_images(stream(cuts, fs, fc), [result(waveform, *ev)], asked) == [] and len(asked["answered"]) == 2


def test_what_was_not_delivered_is_said_and_never_guessed(tmp_path):
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    z = load(record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)]))
    s, e = max(b, key=lambda q: q[1] - q[0])
    n0, n = int(s * FS), int((e - s) * FS)
    cut = lambda k, a, m: snip(z, FS, FC, FC + k * 6e6 - 6e5, FC + k * 6e6 + 6e5, a, m)                       # noqa: E731
    find = result("bluetooth_classic", Event(s, e, FC - 6.5e6, FC - 5.5e6))
    for cuts, images, missing in (([cut(-1, n0, n)], 0, 1), ([cut(-1, n0, n), cut(1, n0 + n + 1000, 4000)], 0, 1), ([cut(-1, n0, n), cut(1, n0, 300)], 0, 1),
                                  ([cut(-1, n0, n), cut(1, n0 + n // 4, n)], 1, 0), ([cut(-1, n0, n), cut(1, n0, n)], 1, 0)):
        asked: dict = {}
        assert len(im.find_images(stream(cuts, FS, FC), [find], asked)) == images and len(asked["missing"]) == missing
    # a burst that begins with an image and goes on, where nothing was delivered at the mirrored place, with a packet of its own
    own, b2 = frames("bluetooth_classic", 6, DUR, FS)
    y = np.conj(x) * 10 ** (-36 / 20)
    m = n0 + n // 4
    q = own[int(max(b2, key=lambda q: q[1] - q[0])[0] * FS):][: n0 + n - m]
    y[m: m + len(q)] = 10 ** (-15 / 20) * q
    z = load(record(tmp_path, "burst", [(x, 6e6, STRONG), (y, -6e6, STRONG)]))
    asked = {}
    assert im.find_images(stream([cut(-1, n0, n), cut(1, n0, n // 4)], FS, FC), [find], asked) == [] and asked["answered"]


def test_a_neighbour_folded_into_a_cut_can_hide_an_image_and_makes_none(tmp_path):
    fs, fc = 80e6, 2440e6
    x, b = frames("bluetooth_classic", 5, 0.03, fs)
    y, c = frames("bluetooth_classic", 6, 0.03, fs)
    s, e = max(b, key=lambda q: q[1] - q[0])
    y = np.roll(y, int((s - max(c, key=lambda q: q[1] - q[0])[0]) * fs))
    n0, n = int(s * fs), int((e - s) * fs)
    ev = result("bluetooth_classic", Event(s, e, fc - 12.5e6, fc - 11.5e6))
    boxes = [(12e6, 1.2e6), (-12e6, 1.2e6), (-13.7e6, 1.2e6)]                       # the third one's low-pass reach covers the second
    for low, found in ((np.conj(x), 1), (frames("bluetooth_classic", 9, 0.03, fs)[0], 0)):
        z = load(record(tmp_path, "fold", [(x, 12e6, 60.0), (low, -12e6, 30.0), (y, -13.7e6, 30.0)], fs, fc))
        st = stream([snip(z, fs, fc, fc + f - w / 2, fc + f + w / 2, n0, n) for f, w in boxes], fs, fc)
        assert st.snips[1].used() < 1.0
        assert len(im.find_images(st, [ev])) == found


# ------------------------------------------------------------------------------------------------ the loop
def play(library, z, boxes, fs=FS, fc=FC, mode="frequency", **kw):
    lp = StreamLoop(library, center_hz=fc, backend="numpy", config=LiveConfig(split_wide=False, max_credit_s=1e6, **kw))
    for _ in range(2):
        for f, ss in cut_frames(z, fs, fc, boxes, mode).items():
            lp.feed(SnippetBatchMessage(ss, f))
            lp.work(20.0)
    lp.changes()
    at = lambda s: [y for y in lp.labels.values() if (0.5 * (y.f_lo_hz + y.f_hi_hz) - fc) * s > 0]            # noqa: E731
    held = sorted({round((e.fc - fc) / 1e5) / 10 for e in lp.live.ledger.entries.values() if e.level >= Level.VERIFIED})
    return lp, held, at


def boxes_of(*groups):
    return [(FC + f - 6e5, FC + f + 6e5, s, e - s) for f, bursts in groups for s, e in bursts]


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
def test_the_plug_in_confirms_no_image(tmp_path, library, monkeypatch, mode):
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    z = load(record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)]))
    _, held, _ = play(library, z, boxes_of((6e6, b), (-6e6, b)), mode=mode, images=False)
    assert held == [-6.0, 6.0]
    lp, held, at = play(library, z, boxes_of((6e6, b), (-6e6, b)), mode=mode)
    assert held == [6.0] and lp.live.stats["copies_refused"] >= 1
    assert all(y.level in ("open detection", "best guess") for y in at(-1)) and sum(y.level == "confirmed" for y in at(1)) >= 5
    if mode == "frequency":
        named = [y for y in at(-1) if y.label == "~receiver_image"]
        assert len(named) >= 0.8 * len(at(-1)) and all(re.search(r"about the tuned 2440.0000 MHz, 3[56]\.\d dB weaker", y.evidence) and y.final and not y.waveform for y in named)
        assert not any(y.label == "~receiver_image" for y in at(1))
    else:
        assert not lp.stats["image_boxes"] and not lp.live.unasked                 # time-only: the path of phase 17A


def test_the_plug_in_keeps_two_piconets_at_mirrored_frequencies(tmp_path, library, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, b1 = frames("bluetooth_classic", 5, DUR, FS)
    y, b2 = frames("bluetooth_classic", 6, DUR, FS)
    z = load(record(tmp_path, "two", [(x, 6e6, STRONG), (y, -6e6, STRONG - 25)]))
    lp, held, at = play(library, z, boxes_of((6e6, b1), (-6e6, b2)))
    assert held == [-6.0, 6.0] and not lp.live.stats["copies"] and not lp.stats["image_boxes"]
    assert sum(q.level == "confirmed" for q in at(-1)) >= 5


def test_an_entry_says_that_the_question_could_not_be_asked(tmp_path, library, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    z = load(record(tmp_path, "alone", [(x, 6e6, 30.0)]))
    lp, held, _ = play(library, z, boxes_of((6e6, b)))
    assert held == [6.0] and lp.live.stats["images_unasked"] and not lp.live.stats["images_asked"]
    e = next(e for e in lp.live.ledger.entries.values() if e.level >= Level.VERIFIED)
    assert re.search(r"not asked whether it is the receiver's image: nothing was delivered at 243[34]\.\d\d MHz then$", e.verified_by)
    cuts = [c for c in wanted_cuts(lp) if "receiver's image" in c.reason]
    assert len(cuts) == 1 and abs(cuts[0].f_center_hz - 2434e6) < 1e5 and cuts[0].waveform == "bluetooth_classic"
    lp, _, _ = play(library, z, boxes_of((6e6, b)), mode="time_only")
    assert not lp.live.unasked and "not asked" not in next(e for e in lp.live.ledger.entries.values() if e.level >= Level.VERIFIED).verified_by


# ------------------------------------------------------------------------------------------------ packets a search does not count
def test_a_packet_that_is_not_counted_only_names_a_place(tmp_path):
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    iq = CaptureIQ(record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)]), "cf32_le", FS, FC, backend="numpy")
    s, e = b[2]
    at = [Event(s, e, FC + k * 6e6 - 1e6, FC + k * 6e6 + 1e6) for k in (1, -1)]
    v = VerifyResult("bluetooth_le_data", True, False, events=[], places=at)
    out = im.find_images(iq, [("bluetooth_le_data", v, None)])
    assert len(out) == 1 and out[0].fc < FC and not out[0].listed and not out[0].twin and "what lies at 2446.00 MHz" in out[0].why()
    assert im.Copies(out).of("bluetooth_le_data", at[1]) is None                    # no event is taken out for it
    from nacw.pipeline.boxes import ResultPool
    pool = ResultPool()
    pool.add("bluetooth_le_data", {}, v, None)
    assert len(pool) == 0 and len(pool.places) == 1


def test_le_data_lists_no_packet_with_an_address_no_link_may_have(monkeypatch):
    from nacw.core import registry
    from nacw.core.ble import le_phy
    from nacw.stage2_verify.waveforms import bluetooth_le_data as s2
    sy = registry.synth("bluetooth_le_data")
    y, truth = sy.frames(np.random.default_rng(3))
    y, fc = np.asarray(y, np.complex64), truth["fc_hz"]
    y = y / np.sqrt(np.mean(np.abs(y) ** 2)) + 0.01 * np.random.default_rng(1).standard_normal((len(y), 2)).astype(np.float32).view(np.complex64)[:, 0]
    r = s2.VERIFIER.verify_iq(y, sy.fs, fc)
    assert r.events and not r.places
    monkeypatch.setattr(le_phy, "link_aa_allowed", lambda aa: False)
    q = s2.BluetoothLeDataVerifier().verify_iq(y.copy(), sy.fs, fc)
    assert not q.verified and not q.events and len(q.places) == len(r.events) and all(p.stats == {} and p.group is None for p in q.places)
    s2.VERIFIER.place(q, fc, 0.5, len(y), sy.fs)
    assert min(p.t0 for p in q.places) >= 0.5
    assert math.isclose(q.places[0].t0 - 0.5, r.events[0].t0, abs_tol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_answer_does_not_depend_on_what_else_is_asked(tmp_path, backend):
    """Long cuts of narrow channels and short cuts of wide ones in one call."""
    x, b = frames("bluetooth_classic", 5, 0.05, FS)
    z = load(record(tmp_path, "mix", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)]))
    places, cuts = [], []
    for i, (s, e) in enumerate(b[:8]):
        w = (0.5e6, 1e6, 2e6, 5e6)[i % 4]
        d = (e - s) * (1.0 if i % 2 else 0.6)
        places.append((s, s + d, -6e6, w))
        cuts += [snip(z, FS, FC, FC + k * 6e6 - 0.6 * w, FC + k * 6e6 + 0.6 * w, int(s * FS), int(d * FS)) for k in (1, -1)]
    st = stream(cuts, FS, FC, backend)
    together, alone = st.mirrored(places), [st.mirrored([p])[0] for p in places]
    assert len(places) >= 6 and all(a is not None and np.allclose(a, t, atol=2e-3) for a, t in zip(alone, together))
    assert sum(im.is_image(a, im.SAME) for a in alone) >= 4


def test_a_loop_that_is_behind_asks_the_boxes_later(tmp_path, library, monkeypatch):
    """The questions take a share of the time given: what does not fit waits."""
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    z = load(record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)]))
    lp = StreamLoop(library, center_hz=FC, backend="numpy", config=LiveConfig(split_wide=False))
    for f, ss in cut_frames(z, FS, FC, boxes_of((6e6, b), (-6e6, b))).items():
        lp.feed(SnippetBatchMessage(ss, f))
    n = len(lp._mirrors)
    assert n >= 2
    lp.work(1e-6)
    assert len(lp._mirrors) == n - 1 and lp._mirror_credit < 0
    lp.work(1e-6)
    assert len(lp._mirrors) == n - 1
    lp.work(40.0)
    assert not lp._mirrors and lp.stats["image_boxes"] >= 5
