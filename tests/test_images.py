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


# ------------------------------------------------------------------------------------------------ products of a clipping or mixing receiver (audit of 2026-12-28)
METERS = ("neptune_r900", "itron_idm", "itron_ert")
P_FS = 6e6


def message(w, seed, fs=P_FS, seconds=None):
    """One frame (or `seconds` of frames) at fs, its largest sample 1."""
    s = registry.synth(w)
    x = np.asarray(s.frames(np.random.default_rng(seed))[0], np.complex64)
    y = resample_complex(x if seconds is None else x[: int(seconds * s.fs)], s.fs, fs)
    return y / np.abs(y).max()


def clipped(y, c):
    return np.clip(y.real, -c, c) + 1j * np.clip(y.imag, -c, c)


def moved(y, f, fs=P_FS):
    return y * np.exp(2j * np.pi * f * np.arange(len(y)) / fs)


def begin_together(y, z):
    """z moved so that its first sample on is y's."""
    on = [int(np.flatnonzero(np.abs(v) > 0.3 * np.abs(v).max())[0]) for v in (y, z)]
    n = min(len(y), len(z))
    return y[:n], np.roll(z, on[0] - on[1])[:n]


def held_in_memory(tmp_path, x, fs, fc, bw, snr=50.0):
    rng = np.random.default_rng(3)
    p = tmp_path / "p.sigmf-data"
    x = x + math.sqrt(0.5 * 10 ** (-snr / 10) * fs / bw) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    (x * 0.1).astype(np.complex64).tofile(p)
    return CaptureIQ(p, "cf32_le", fs, fc, backend="numpy")


def judged(w, iq, places):
    """What stages 2 and 3 reach at each place, before and after the copies are taken out; the copies."""
    from nacw.core.types import Emission
    from nacw.pipeline.confidence import ladder
    bw, res = registry.synth(w).bw_hz, []
    for f in places:
        e = Emission(source=iq, f_lo=iq.fc + f - bw / 2, f_hi=iq.fc + f + bw / 2)
        v = registry.verifier(w).verify(e)
        res.append((w, v, registry.demodulator(w).demod(e, v if v.verified else None)))
    c = im.Copies(im.find_images(iq, res))
    return [(ladder(0.0, v, d)[0], ladder(0.0, *c.without(w, v, d))[0]) for _, v, d in res], c.copies


@pytest.mark.parametrize("w", METERS)
def test_a_clipped_message_is_one_emitter(tmp_path, w):
    """The audit's case: one message, each arm clipped at 0.6 of its peak, is confirmed at -3 f as well, 15 to 21 dB down."""
    fc, bw = registry.synth(w).fc_hz, registry.synth(w).bw_hz
    (m, p), copies = judged(w, held_in_memory(tmp_path, clipped(moved(message(w, 1), 0.5e6), 0.6), P_FS, fc, bw), (0.5e6, -1.5e6))
    assert m == (Level.CONFIRMED, Level.CONFIRMED) and p[0] == Level.CONFIRMED and p[1] < Level.VERIFIED
    assert copies and all(c.kind == "product" and abs(c.of_hz - fc - 0.5e6) < 2e4 and 14 < c.db < 22 for c in copies)
    assert "a product of the receiver" in copies[0].why() and "-2.0" in copies[0].why()


@pytest.mark.parametrize("w", METERS)
def test_two_senders_and_one_frame_on_two_channels_keep_their_labels(tmp_path, w):
    fc, bw = registry.synth(w).fc_hz, registry.synth(w).bw_hz
    y, z = begin_together(message(w, 1), message(w, 51))
    for x, f in ((moved(y, 0.5e6) + 10 ** (-25 / 20) * moved(z, -1.5e6), -1.5e6),          # content of its own where a product would lie, at one instant
                 (moved(y, 0.5e6) + 10 ** (-25 / 20) * moved(z, 2.5e6), 2.5e6),
                 (moved(y, 0.5e6) + moved(y, -1.5e6), -1.5e6),                              # one frame at like power
                 (moved(y, 0.5e6) + 0.5 * moved(y, -0.9e6), -0.9e6)):
        got, copies = judged(w, held_in_memory(tmp_path, x, P_FS, fc, bw), (0.5e6, f))
        assert copies == [] and got == [(Level.CONFIRMED, Level.CONFIRMED)] * 2


def test_what_mixing_copies_is_taken_whatever_the_waveform(tmp_path):
    """Two strong carriers and a front end that clips: P25 is confirmed at f + a - b too; alone, clipped, it is found once. O-QPSK decodes at -3 f."""
    w, fs, f, a, b = "p25_phase1", 8e6, 0.6e6, 1.4e6, -1.2e6
    fc, bw = registry.synth(w).fc_hz - f, registry.synth(w).bw_hz
    y = moved(message(w, 0, fs, 0.2), f, fs)
    x = y + moved(np.ones(len(y)), a, fs) + moved(np.ones(len(y)), b, fs)
    (m, p), copies = judged(w, held_in_memory(tmp_path, clipped(x, 0.6 * np.abs(x).max()), fs, fc, bw), (f, f + a - b))
    assert m == (Level.CONFIRMED, Level.CONFIRMED) and p[0] == Level.CONFIRMED and p[1] < Level.VERIFIED and all(20 < c.db < 26 and c.share > 0.9 for c in copies)
    w, fs, f = "ieee802154_oqpsk", 40e6, -2.5e6
    fc, bw = registry.synth(w).fc_hz - f, registry.synth(w).bw_hz
    (m, p), copies = judged(w, held_in_memory(tmp_path, clipped(moved(message(w, 0, fs, 0.02), f, fs), 0.6), fs, fc, bw), (f, -3 * f))
    assert m == (Level.CONFIRMED, Level.CONFIRMED) and p[0] == Level.CONFIRMED and p[1] < Level.VERIFIED and all(c.share > 0.8 for c in copies)


def test_the_margins_of_products():
    at = lambda a, b: im.order_at(a, b, 8e6, 100e3)                                   # noqa: E731
    assert [at(0.5e6, b) for b in (-1.5e6, 2.5e6, -3.5e6, -3.5e6 + 30e3, 1.5e6)] == [-3, 5, -7, -7, 0] and at(1.5e6, 3.5e6) == -3      # -4.5 MHz folded
    assert im.margin_of(0) == im.MARGIN_DB and 12.9 < im.margin_of(5) < 13 and 8.5 < im.margin_of(-3) < 8.6
    assert at(0.5e6, -0.5e6) == -1 and im.margin_of(-1) == im.MARGIN_DB


@pytest.mark.parametrize("fc", (912.9e6, None))
def test_file_mode_shows_one_emitter_for_a_clipped_message(tmp_path, library, fc):
    """The audit's scene: one R900 message at 911.475 MHz was confirmed on one or two more channels, and verified on a third."""
    from nacw.stage2_verify.waveforms.neptune_r900 import CHANNELS_HZ
    from tests.test_emitters import FS as E_FS, capture, classify as file_mode
    fc, f0 = fc or 0.5 * (CHANNELS_HZ[3] + CHANNELS_HZ[20]) + 3e3, CHANNELS_HZ[3]
    y = message("neptune_r900", 12, E_FS)
    x = np.zeros(int(0.3 * E_FS), complex)
    x[int(0.05 * E_FS):][: len(y)] = y[: len(x) - int(0.05 * E_FS)]
    iq = held_in_memory(tmp_path, clipped(moved(x, f0 - fc, E_FS), 0.6), E_FS, fc, 100e3)
    cap = capture(iq.path if hasattr(iq, "path") else tmp_path / "p.sigmf-data", fc, [(fc - 1e5, fc + 1e5)], 0.3)
    _, _, found = file_mode(cap, library)
    assert [(e.waveform, round(e.fc / 1e6, 2), e.level) for e in found] == [("neptune_r900", round(f0 / 1e6, 2), Level.CONFIRMED)]
    assert "the receiver's products of it were seen at" in found[0].row("scene", 0, [])["verified_by"] and cap["box_stats"]["copies"]["product:neptune_r900"] >= 1


def test_one_frame_of_many_sent_by_two_channels_at_once(tmp_path):
    """A site sends the same short frame on two channels now and then (seen on a recorded P25 site): the weaker channel's other frames are its own. A product copies all."""
    fs, fc, bw, T = 2e6, 853e6, 12.5e3, 0.02
    y, z = (message("p25_phase1", k, fs, 0.2)[: int(4 * T * fs)] for k in (1, 2))
    part = np.arange(len(y)) < T * fs
    ev = [Event((k + 0.1) * T, (k + 0.9) * T, fc + f - bw / 2, fc + f + bw / 2) for k in range(4) for f in (3e5, -5e5)]
    for weak, n in ((np.where(part, y, z), 0), (y, 4)):
        iq = held_in_memory(tmp_path, moved(y, 3e5, fs) + 10 ** (-25 / 20) * moved(weak, -5e5, fs), fs, fc, bw)
        assert len(im.find_images(iq, [result("p25_phase1", *ev)])) == n


def test_a_found_emitter_that_rests_on_products_in_part(library):
    """One frame of its own and one product: judged on its own frame."""
    from nacw.pipeline.emitters import _judge
    from nacw.stage3_demod.waveforms import neptune_r900 as d3
    from nacw.core.types import DemodResult
    ev = [Event(t, t + 0.007, 914.8e6, 914.93e6, bits=28.6, log10_p=-9.0, group=t) for t in (0.1, 0.2)]
    entry = next(e for e in library["entries"] if "neptune_r900" in (e.get("waveforms") or []))
    size = {"n": 100, "tried": 2, "windows": 100}
    v = VerifyResult("neptune_r900", True, True, log10_pfa=-9.0, events=ev, search=size)
    d = DemodResult("neptune_r900", True, True, integrity_bits=60.0, events=ev, search=size)
    d.integrity_bits, d.ok, d.weak = d3.DEMODULATOR.check_events(ev, size)
    em = _judge("neptune_r900", v, d, 50, entry, 914.865e6)
    whole = em.bits
    c = lambda *ts: im.Copies([im.Copy("neptune_r900", t, t + 0.007, 914.8e6, 914.93e6, False, 911.5e6, 913e6, "product", 20.0) for t in ts])      # noqa: E731
    assert c(0.1, 0.2).settle_found([em]) == []
    assert c(0.3).settle_found([em]) == [em] and em.bits == whole
    assert c(0.1).settle_found([em]) == [em] and em.bits < whole and [e.t0 for e in em.d.events] == [0.2]


@pytest.mark.gpu
def test_the_device_finds_the_same_products(tmp_path):
    pytest.importorskip("cupy")
    y = moved(message("neptune_r900", 1), 0.5e6)
    iq = held_in_memory(tmp_path, clipped(y, 0.6), P_FS, 912e6, 100e3)
    dev = CaptureIQ(tmp_path / "p.sigmf-data", "cf32_le", P_FS, 912e6, backend="cupy")
    n = len(y) / P_FS
    ask = [(0.1 * n, 0.9 * n, 0.5e6, -1.5e6, 131e3, -3, 0), (0.1 * n, 0.9 * n, 0.5e6, -0.9e6, 131e3, 0, 0)]
    for h, d in zip(im.line_share(iq, ask), im.line_share(dev, ask)):
        assert h[0] == pytest.approx(d[0], abs=1e-2) and h[1] == pytest.approx(d[1], abs=1e-3)
