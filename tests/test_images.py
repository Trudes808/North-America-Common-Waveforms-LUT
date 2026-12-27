"""Phase 17A: the receiver's image of an emission is not a second emitter (nacw.pipeline.images), on recordings with known contents.

A piconet's packets with their image (mirrored about the tuned frequency, 36 dB weaker, spectrum reversed) keep one label and one confirmed channel; the
boxes on the image say what they are. Two piconets, two P25 channels of one system or two FM stations with content of their own at mirrored frequencies keep
their labels, however unequal their powers. The edge of a complex band is one frequency, not two."""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import Event, Level, VerifyResult
from nacw.pipeline import artefacts as af
from nacw.pipeline import cascade
from nacw.pipeline import images as im
from nacw.synth.waveforms._base import on_power, resample_complex

from tests.test_own_evidence_scene import _bursts

FS, FC, DUR = 20e6, 2440e6, 0.21
BIN, ROW = FS / 1024, 51.2e-6
STRONG = 50.0                                   # dB over the noise in the packets' own megahertz


@pytest.fixture(scope="module")
def library():
    return load_library()


def frames(waveform, seed, seconds, fs, skip=0.0):
    """(clean unit-power signal at fs, its bursts)"""
    sy, rng = registry.synth(waveform), np.random.default_rng(seed)
    x, n = [], 0
    while n < (seconds + skip) * sy.fs + 1:
        y = np.asarray(sy.frames(rng)[0], dtype=np.complex64)
        x.append(y)
        n += len(y)
    x = np.concatenate(x)[int(skip * sy.fs):]
    b = _bursts(x, sy.fs)
    y = resample_complex(x, sy.fs, fs)[: int(seconds * fs)]
    return y / math.sqrt(on_power(y)), [(s, e) for s, e in b if e < seconds]


def record(tmp_path, name, parts, fs=FS, fc=FC, noise=1.0, bw=1e6):
    """parts: [(signal, offset Hz, dB over the noise in bw)], in white noise."""
    n = min(len(y) for y, _, _ in parts)
    rng, t = np.random.default_rng(3), np.arange(n) / fs
    x = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5 * fs / bw)
    for y, off, db in parts:
        x = x + y[:n] * np.exp(2j * np.pi * off * t) * 10 ** (db / 20)
    p = tmp_path / f"{name}.sigmf-data"
    (x * 1e-3).astype(np.complex64).tofile(p)
    return p


def classify(path, boxes, library, **kw):
    regs = [Region("scene", FC + f - 0.6e6, FC + f + 0.6e6, a, b - a, int(a / 0.02), FS, FC, BIN, ROW, 0.02) for f, bursts in boxes for a, b in bursts]
    cap = {"regions": regs, "n_frames": 11, "data_path": path, "dtype": "cf32_le", "rate": FS, "fc": FC, "observed": [(0.0, DUR)]}
    _, rows, _, _ = cascade.run_capture("scene", cap, library, 0.10, quiet=True, attempt_decode=True, **kw)
    return cap, rows, lambda f: [b for r in rows for b in r["_boxes"] if abs(0.5 * (b.region.f_lo + b.region.f_hi) - FC - f) < 1e3]


def test_a_packet_and_its_image(tmp_path, library, monkeypatch):
    x, bursts = frames("bluetooth_classic", 5, DUR, FS)
    p = record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)])
    boxes = [(6e6, bursts), (-6e6, bursts)]
    with monkeypatch.context() as m:                                     # what the stages say without the test: right waveform, wrong frequency
        m.setattr(cascade, "copies_in", lambda *a: im.Copies([]))
        _, _, at = classify(p, boxes, library)
        assert sum(b.level == Level.CONFIRMED and b.waveform == "bluetooth_classic" for b in at(-6e6)) >= 5
    cap, rows, at = classify(p, boxes, library)
    assert sum(b.level == Level.CONFIRMED and b.waveform == "bluetooth_classic" for b in at(6e6)) >= 5
    assert all(b.waveform == "" and b.level <= Level.CANDIDATE for b in at(-6e6))
    named = [b for b in at(-6e6) if b.entry == im.ENTRY]
    assert len(named) >= 5 and {(b.label, b.level, b.how) for b in named} == {("~receiver_image", Level.CANDIDATE, af.HOW_ARTEFACT)}
    assert all(re.search(r"bluetooth_classic emission at 24(45.9|46.0)\d MHz .* 3[56]\.\d dB weaker, its spectrum reversed$", b.evidence) for b in named)
    assert cap["box_stats"]["copies"]["boxes"] == len(named) and cap["box_stats"]["copies"]["image:bluetooth_classic"] == len(cap["copies"].copies)
    assert all(35 < c.db < 37 and c.share > 0.8 and c.kind == "image" and c.reversed for c in cap["copies"].copies)
    for r in rows:
        if r["fc_hz"] < FC:
            assert r["level"] in ("detected", "candidate") and r["boxes_confirmed"] == r["boxes_verified"] == 0
    # nothing is guessed when the receiver's artefacts are not asked for, and the label does not come back
    _, _, at = classify(p, boxes, library, artefacts=False)
    assert all(b.level == Level.DETECTED for b in at(-6e6) if "receiver's image" in b.evidence) and not any(b.waveform for b in at(-6e6))


def test_two_piconets_at_mirrored_frequencies(tmp_path, library):
    x, b1 = frames("bluetooth_classic", 5, DUR, FS)
    y, b2 = frames("bluetooth_classic", 6, DUR, FS)
    p = record(tmp_path, "two", [(x, 6e6, STRONG), (y, -6e6, STRONG - 25)])
    cap, _, at = classify(p, [(6e6, b1), (-6e6, b2)], library)
    assert not cap["copies"]
    for f in (6e6, -6e6):
        assert sum(b.level == Level.CONFIRMED and b.waveform == "bluetooth_classic" for b in at(f)) >= 5


def result(w, *events):
    return w, VerifyResult(w, True, True, log10_pfa=-9.0, events=list(events)), None


@pytest.mark.parametrize("waveform,fs,off,width,seconds", [("p25_phase1", 2e6, 300e3, 12.5e3, 0.5), ("fm_broadcast", 4e6, 900e3, 200e3, 0.3),
                                                           ("wifi_80211b_dsss", 80e6, 25e6, 22e6, 0.01), ("dmr", 2e6, 300e3, 12.5e3, 0.5)])
def test_every_waveform_alike(tmp_path, waveform, fs, off, width, seconds):
    """An image, and the same transmitter a moment later 30 dB weaker (one identity, content of its own): the recording tells them apart."""
    x, _ = frames(waveform, 7, seconds, fs, 0.0)
    later, _ = frames(waveform, 7, seconds, fs, 0.0317 * seconds)
    n = min(len(x), len(later))
    ev = [Event(a * n / fs, (a + 0.2) * n / fs, 460e6 + s * off - width / 2, 460e6 + s * off + width / 2, group=1) for a in (0.1, 0.4, 0.7) for s in (1, -1)]
    for y, found in ((np.conj(x), 3), (later, 0)):
        p = record(tmp_path, "any", [(x, off, 55.0), (y, -off, 25.0)], fs, 460e6, bw=width)
        out = im.find_images(CaptureIQ(p, "cf32_le", fs, 460e6, backend="numpy"), [result(waveform, *ev)])
        assert len(out) == found and all(c.fc < 460e6 and 29 < c.db < 31 and c.reversed is None for c in out)


def test_the_margin_and_finds_without_a_twin(tmp_path):
    x, _ = frames("p25_phase1", 7, 0.5, 2e6)
    f = lambda t, s: Event(t, t + 0.05, 460e6 + s * 300e3 - 6e3, 460e6 + s * 300e3 + 6e3)          # noqa: E731
    ev = [f(0.1, 1)] + [f(0.02 + 0.05 * k, -1) for k in range(9)]        # the image was found nine times, the emission itself once
    for db, n in ((im.MARGIN_DB - 5, 0), (im.MARGIN_DB + 5, 9)):
        iq = CaptureIQ(record(tmp_path, "m", [(x, 300e3, 55.0), (np.conj(x), -300e3, 55.0 - db)], 2e6, 460e6, bw=12.5e3), "cf32_le", 2e6, 460e6, backend="numpy")
        out = im.find_images(iq, [result("p25_phase1", *ev)])
        assert len(out) == n and all(c.of_hz > 460e6 for c in out)
    assert [c.twin for c in out] == [k == 2 for k in range(9)]
    out = im.find_images(iq, [result("p25_phase1", *ev[1:])])            # the emission itself was not found: the image is one all the same
    assert len(out) == 9 and not any(c.twin for c in out) and "image of what lies at 460.30 MHz" in out[0].why()


def test_the_edge_of_the_band_is_one_frequency():
    class Cap:
        rate, fc, n_total, backend = 20e6, 2462e6, 1 << 20, "numpy"

        def read_rows(self, starts, counts, width, xp=np):
            return np.zeros((len(starts), width), dtype=np.complex64)
    ev = [Event(0.01, 0.0104, f - 5e5, f + 5e5) for f in (2452.02e6, 2472.02e6, 2460e6)]
    out = im.find_images(Cap(), [result("bluetooth_classic", *ev)])
    assert len(out) == 1 and out[0].kind == "edge" and out[0].fc == 2472.02e6 and out[0].of_hz == 2452.02e6


def test_a_pool_without_copies_is_left_alone():
    from nacw.pipeline.boxes import ResultPool
    pool = ResultPool()
    pool.add("p25_phase1", {}, *result("p25_phase1", Event(0, 1, 1e6, 2e6))[1:])
    assert im.Copies([]).clean(pool) is pool and im.Copies([]).label({}, None, {}) == 0
    c = im.Copies([im.Copy("p25_phase1", 0.0, 1.0, 5e6, 6e6, False, 0.0, 0.0)])
    assert c.clean(pool).items[0].v is pool.items[0].v and c.clean(pool) is c.clean(pool)
    pool.add("p25_phase1", {}, *result("p25_phase1", Event(2, 3, 1e6, 2e6))[1:])                       # (--split-wide adds results later)
    assert len(c.clean(pool)) == 2


def test_a_burst_that_begins_with_an_image_and_goes_on_with_a_packet_of_its_own(tmp_path):
    x, _ = frames("bluetooth_classic", 5, 0.01, 8e6)
    y, _ = frames("bluetooth_classic", 6, 0.01, 8e6)
    z = np.conj(x) * 10 ** (-36 / 20)
    z[int(3e-4 * 8e6):] = 10 ** (-15 / 20) * y[int(3e-4 * 8e6):]
    p = record(tmp_path, "burst", [(x, 2e6, 55.0), (z, -2e6, 55.0)], 8e6, FC)
    out = im.find_images(CaptureIQ(p, "cf32_le", 8e6, FC, backend="numpy"), [result("bluetooth_classic", Event(0.0, 2.5e-3, FC - 2.5e6, FC - 1.5e6))])
    assert out == []


# ------------------------------------------------------------------------------------------------ the live loop
def live_run(path, boxes, library, fs, fc, width, dur, frame=0.02, plays=2, **kw):
    """boxes: [(offset, bursts or None for every frame)]"""
    from nacw.pipeline.replay import Play, replay
    from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
    k = int(dur / frame)
    regs = [Region("scene", fc + f - width / 2, fc + f + width / 2, a, b - a, int(a / frame), fs, fc, fs / 1024, frame / 512, frame)
            for f, bursts in boxes for a, b in (bursts or [(i * frame, (i + 1) * frame) for i in range(k)])]
    cap = {"regions": regs, "n_frames": k, "data_path": path, "dtype": "cf32_le", "rate": fs, "fc": fc, "geometry": {"frame_s": frame}}
    live = LiveClassifier(library, config=LiveConfig(measure_engine="batch", max_credit_s=1e6, **kw))
    replay(live, [Play("scene", cap, plays)], 1000.0, warm_up=False)
    return live, lambda w: sorted({round((e.fc - fc) / 1e5) / 10 for e in live.ledger.entries.values() if e.waveform_id == w and e.level >= Level.VERIFIED})


def test_the_live_loop_opens_no_entry_for_an_image(tmp_path, library, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, b1 = frames("bluetooth_classic", 5, DUR, FS)
    y, b2 = frames("bluetooth_classic", 6, DUR, FS)
    p = record(tmp_path, "image", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)])
    _, at = live_run(p, [(6e6, b1), (-6e6, b1)], library, FS, FC, 1.2e6, DUR, images=False)
    assert at("bluetooth_classic") == [-6.0, 6.0]
    live, at = live_run(p, [(6e6, b1), (-6e6, b1)], library, FS, FC, 1.2e6, DUR, plays=6)      # what is left is called an image once every waveform of the band was tried on it (wave 3J added seven)
    assert at("bluetooth_classic") == [6.0] and live.stats["copies"] >= 2 and live.stats["copies_refused"] >= 1
    low = [e for e in live.ledger.entries.values() if e.fc < FC]
    assert low and {(e.label_text, e.level, e.how) for e in low if e.was} == {("~receiver_image", Level.CANDIDATE, af.HOW_ARTEFACT)}
    assert all(e.level <= Level.CANDIDATE for e in low)
    p = record(tmp_path, "two", [(x, 6e6, STRONG), (y, -6e6, STRONG - 25)])
    live, at = live_run(p, [(6e6, b1), (-6e6, b2)], library, FS, FC, 1.2e6, DUR)
    assert at("bluetooth_classic") == [-6.0, 6.0] and not live.stats["copies"]


def test_the_live_search_of_channels_opens_no_entry_for_an_image(tmp_path, library, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    fs, fc = 8e6, 853.0e6
    x, _ = frames("p25_phase1", 7, 0.5, fs)
    p = record(tmp_path, "p25", [(x, 400e3, 60.0), (np.conj(x), -400e3, 24.0)], fs, fc, bw=12.5e3)
    _, at = live_run(p, [(400e3, None), (-400e3, None)], library, fs, fc, 60e3, 0.5, images=False)
    assert at("p25_phase1") == [-0.4, 0.4]
    live, at = live_run(p, [(400e3, None), (-400e3, None)], library, fs, fc, 60e3, 0.5)
    assert at("p25_phase1") == [0.4] and live.stats["copies_refused"] >= 1


def test_a_box_beside_a_carrier_is_its_own_carriers():
    """A narrow box at the edge of a verified carrier lies in the slack of its confirmed neighbour too: it is not lent the neighbour's level."""
    from nacw.pipeline.ledger import Entry, Footprint, Ledger, Params
    led = Ledger()
    for eid, c, w, lv in (("E1", 3820e6, 40e6, Level.CONFIRMED), ("E2", 3870e6, 60e6, Level.VERIFIED)):
        led.add(Entry(eid, [Footprint(c - w / 2, c + w / 2, 2e5)], Params(c, w), state="settled", waveform_id="nr_fr1_dl", level=lv, channel=(c, 7e6), carrier=(c, w)))
    assert [e.eid for e in led.carrier_match(3840.2e6, 3840.8e6, 2e5)] == ["E2"]                  # (phase 19L: nothing of it lies in the first)
    assert [e.eid for e in led.carrier_match(3839.0e6, 3839.6e6, 2e5)] == ["E1"]
    assert [e.eid for e in led.carrier_match(3839.3e6, 3840.5e6, 2e5)] == ["E1", "E2"]           # most of it in the first


@pytest.mark.gpu
def test_the_device_says_what_the_host_says(tmp_path):
    pytest.importorskip("cupy")
    x, b = frames("bluetooth_classic", 5, DUR, FS)
    p = record(tmp_path, "gpu", [(x, 6e6, STRONG), (np.conj(x), -6e6, STRONG - 36)])
    ev = [Event(s, e, FC + f - 5e5, FC + f + 5e5) for f in (6e6, -6e6) for s, e in b]
    host, dev = (im.find_images(CaptureIQ(p, "cf32_le", FS, FC, backend=k), [result("bluetooth_classic", *ev)]) for k in ("numpy", "cupy"))
    assert len(host) == len(b) == len(dev) and [(c.t0, c.fc, c.kind) for c in host] == [(c.t0, c.fc, c.kind) for c in dev]
    assert max(abs(c.db - d.db) for c, d in zip(host, dev)) < 1e-3 and max(abs(c.share - d.share) for c, d in zip(host, dev)) < 1e-4


def test_a_box_a_copy_fills_says_so_whatever_crosses_it(library):
    """A 13 MHz box of the image of an 802.11b frame that one Bluetooth packet crosses: the image is the box, the packet its contents."""
    from nacw.pipeline.boxes import BoxLabel
    r = Region("s", 2456e6, 2468e6, 0.0, 1e-3, 0, 200e6, 2450e6, 195e3, 5e-6, 1e-3)
    c = im.Copies([im.Copy("wifi_80211b_dsss", 0.0, 1e-3, 2451e6, 2473e6, False, 2438e6, 2450e6, db=35.1, twin=False),
                   im.Copy("bluetooth_classic", 0.0, 2e-3, 2466.5e6, 2467.5e6, False, 2433e6, 2450e6, db=37.0, twin=False)])
    inside = [("bluetooth_classic", Level.CONFIRMED, 1)]
    by = {0: [BoxLabel(r, 0, 0, how="contains", contains=inside), BoxLabel(r, 0, 1, "X", Level.VERIFIED, 0.9, "nr_ul", "e", "own events")]}
    assert c.label(by, [(0.0, 1.0)], library) == 1
    a, b = by[0]
    assert (a.label, a.level, a.how, a.contains) == ("~receiver_image", Level.CANDIDATE, af.HOW_ARTEFACT, inside) and b.label == "X"
    assert "2438.00 MHz" in a.evidence


def test_a_piece_of_a_copy_is_the_copys(library):
    """A detector box that ends in the middle of a packet's image."""
    from nacw.pipeline.boxes import BoxLabel
    c = im.Copies([im.Copy("bluetooth_classic", 0.0, 3e-3, 2426.6e6, 2427.6e6, False, 2422.9e6, 2425e6, db=36.0)])
    by = {0: [BoxLabel(Region("s", 2426.4e6, 2427.7e6, t, d, 0, 12.5e6, 2425e6, 12.2e3, 5e-6, 1e-2), 0, k) for k, (t, d) in enumerate([(0.0, 1.5e-3), (2.9e-3, 5e-3)])]}
    assert c.label(by, [(0.0, 1.0)], library) == 1 and [b.label for b in by[0]] == ["~receiver_image", "signal"]      # the second only touches it
