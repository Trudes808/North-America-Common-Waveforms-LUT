"""Phase 19M: a label of the live loop is a function of the snippets received, not of what else was searched or of what came first. The noise that fills the gaps between snippets
depends on the snippets alone (integrations.argus.stream), and boxes parked at a best guess go to the entry of that guess when it verifies later (scheduler._take_parked,
live_emitters._emit_resolve)."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.backend import to_host
from nacw.core.library import load_library
from nacw.core.types import Classification, Emission, Level
from nacw.integrations.argus.loop import StreamLoop
from nacw.integrations.argus.messages import SnippetBatchMessage
from nacw.integrations.argus.stream import SnippetStream
from nacw.pipeline.ledger import Params
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig, WindowSource
from tests._clock import Clock
from tests._argus import cut_frames, noise, snip
from tests.test_live_scenario import BIN, FC, FS, band_a

BACKENDS = ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)]


@pytest.fixture(scope="module")
def library():
    return load_library()


# ------------------------------------------------------------------------------------------------ the noise in the gaps
@pytest.fixture(scope="module")
def frames():
    x, boxes = band_a(np.random.default_rng(7), 0.8, zig_from=0.3)
    b = [(np.floor((f - w / 2) / BIN) * BIN, np.ceil((f + w / 2) / BIN) * BIN, t, d) for f, w, t, d in boxes]
    return cut_frames((x / 30.0).astype(np.complex64), FS, FC, b)


def same(x, y, backend: str) -> bool:
    """The same spectrum: to the bit on NumPy; on the device, which adds overlapping snippets in no fixed order, to the rounding of single precision."""
    return np.array_equal(x, y) if backend == "numpy" else float(np.abs(x - y).max()) <= 3e-6 * float(np.abs(x).max())


def play(library, frames, extra: str = ""):
    """The loop on the frames, and on after the last one until its work is done: how much of it a budget in seconds pays for is the machine's affair (a loop behind its budget has
    labelled less so far, whatever is in the library), what it finds is not. `lp.behind`: it was in debt when the frames ended. With `extra`, after each of them one more waveform is looked for, on a channel nobody sends on, over all the time there is."""
    lp = StreamLoop(library, config=LiveConfig(split_wide=False, max_credit_s=1e6), center_hz=FC)
    for f, ss in frames.items():
        lp.feed(SnippetBatchMessage(ss, f))
        st = next(iter(lp.tuned.values())).src
        if extra:
            v = registry.verifier(extra).verify(Emission(source=WindowSource(st, 0.0, st.newest / FS), f_lo=FC + 5e6, f_hi=FC + 5.02e6))
            assert not v.verified
        lp.work(3.0)
    lp.behind = lp.live.credit <= 0
    for _ in range(100):
        if not lp.live.step(1e6)["items"]:
            return lp, next(iter(lp.tuned.values())).src
    raise AssertionError("the backlog does not end")


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_more_waveform_moves_neither_the_floor_nor_a_label(library, frames, backend, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", backend)
    (a, sa), (b, sb) = play(library, frames), play(library, frames, "nxdn")
    assert sb._ch.stats["built"] > sa._ch.stats["built"]                                   # the search did make chunks, earlier and in another order
    assert sa._floor_at == sb._floor_at and sa._floor_is == sb._floor_is and len(sa._floor_is) == len(frames)
    n = int(sa.newest // sa.hop) + 1
    assert all(same(to_host(sa._ch.chunk_fft(k)), to_host(sb._ch.chunk_fft(k)), backend) for k in range(n))
    say = lambda lp: [(x.label, x.level, x.basis, x.entry, x.waveform, x.payload) for x in lp.labels.values()]                      # noqa: E731
    assert say(a) == say(b) and any(x.level == "confirmed" for x in a.labels.values())
    assert [(e.eid, e.label, e.level, e.verified_by) for e in a.live.ledger.entries.values()] == [(e.eid, e.label, e.level, e.verified_by) for e in b.live.ledger.entries.values()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_chunk_is_the_same_whenever_it_is_made(backend):
    """Asked for early, backwards, twice or at the end; frames of another level on the way. A chunk made ahead of a frame that reaches into it is made again."""
    rng = np.random.default_rng(3)
    n = 1 << 18
    fr = [[snip(noise(rng, n, p), FS, FC, FC - 3e6, FC - 1e6, 0, n), snip(noise(rng, n, p), FS, FC, FC + 2e6, FC + 2.5e6, 0, n)] for p in (1e-3, 1e-3, 4e-3, 1e-2, 1e-3, 1e-3, 1e-3, 5e-4, 1e-3, 1e-3)]

    def run(ask):
        st = SnippetStream(FS, FC, backend=backend)
        xp = st.channelizer().xp
        for i, ss in enumerate(fr):
            st.add([(i * n, xp.asarray(s.device_iq), s.sample_rate_hz, s.center_freq_hz, [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations], None) for s in ss])
            for k in ask(i):
                st._ch.chunk_fft(k)
        return st, [to_host(st._ch.chunk_fft(k)) for k in range(4)]
    ref, want = run(lambda i: ())
    for ask in (lambda i: range(4), lambda i: (3, 0, 2, 1), lambda i: (i % 4, 0) if i % 2 else ()):
        st, got = run(ask)
        assert st._floor_is == ref._floor_is and all(same(x, y, backend) for x, y in zip(want, got))
    assert ref._floor_is[0] == pytest.approx(1e-3, rel=0.35) and ref._floor_is[-1] == pytest.approx(1e-3, rel=0.4)


def test_the_floor_is_that_of_the_band(backend="numpy"):
    """What wide and narrow, decimated and whole snippets show of white noise, beside a strong signal in one of them."""
    rng = np.random.default_rng(5)
    n = 1 << 18
    x = noise(rng, n, 2e-3) + np.exp(2j * np.pi * 0.151 * np.arange(n)).astype(np.complex64)
    for boxes in ([(FC - 9e6, FC - 8.9e6)], [(FC - 6e6, FC - 2e6)], [(FC - 6e6, FC + 6e6)], [(FC + 2.9e6, FC + 3.3e6), (FC - 5e6, FC - 4e6), (FC - 8e6, FC - 7e6)]):
        st = SnippetStream(FS, FC, backend=backend)
        ss = [snip(x, FS, FC, lo, hi, 0, n) for lo, hi in boxes]
        st.add([(0, s.device_iq, s.sample_rate_hz, s.center_freq_hz, [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations], None) for s in ss])
        assert abs(10 * np.log10(st.floor(n) / 2e-3)) < 1.5, boxes


# ------------------------------------------------------------------------------------------------ parked boxes
def result(w: str, record: str, label: str, fc: float, bw: float, level=Level.VERIFIED):
    return Classification(label=label, level=level, confidence=0.95, entry_id=record, waveform_id=w, attempts=[(w, level)], evidence="found"), ((fc, bw), None)


def both_orders(library, w, record, label, fc, bw, boxes, guess, params=None):
    """Labels of `boxes` when the entry on (fc, bw) was there first, and when they had been parked at `guess` (record, label) before it verified."""
    out = []
    for first in (True, False):
        live = LiveClassifier(library, config=LiveConfig())
        cl, place = result(w, record, label, fc, bw)
        at = lambda lo, hi, t: Detection(lo, hi, t, 1e-3, None, 0.0, bin_hz=2e4, row_s=1e-4, frame_s=0.02, look="x")                      # noqa: E731

        def entry_verifies(t):
            live.submit([at(fc - 0.25 * bw, fc + 0.25 * bw, t)], t, "x")                              # (seen by a narrower box)
            e = next(e for e in live.ledger.entries.values() if e.same_footprint(fc - 0.25 * bw, fc + 0.25 * bw, 2e4))
            e.stage, e.sighting = "swept", {}
            live._verified(e, cl, None, place=place)
            live._settle(e, "test") if e.state == "pending" else None
            return e
        if first:
            entry_verifies(0.1)
        ds = [at(lo, hi, 0.2 + 0.01 * i) for i, (lo, hi) in enumerate(boxes)]
        live.submit(ds, 0.5, "x")
        if first:                                                                                     # what the gate left open is measured, and compared (_intake)
            for o in [o for o in live.ledger.entries.values() if o.state == "pending"]:
                hit = live.ledger.novelty(o.f_lo, o.f_hi, 2e4, params or Params(o.fc, o.f_hi - o.f_lo), ("settled", "parked"), exclude=(o.eid,))
                live._fold(o, hit, "merged_into_entry") if hit is not None else None
        else:
            for o in list(live.ledger.entries.values()):
                o.level, o.library_entry, o.label, o.confidence, o.params = Level.CANDIDATE, guess[0], guess[1], 0.6, params or Params(o.fc, o.f_hi - o.f_lo)
                o.sighting = {}
                live._park(o, "attempts failed")
            assert {live.labels[d.det_id].label for d in ds} == {"~" + guess[1]}
            entry_verifies(0.6)
        live.step(0.0)                                                                                # names are asked again after work
        out.append(([(live.labels[d.det_id].label, live.labels[d.det_id].entry_level, live.basis(d.det_id, d.f_lo, d.f_hi)) for d in ds], live.stats["parked_taken"], len(live.ledger.entries)))
    return out


BLE = ("bluetooth_le", "bluetooth_le", "Bluetooth_LE/1M", 2402e6, 2e6)


def test_parked_boxes_go_to_the_entry_that_verifies_later(library):
    (a, n, _), (b, m, left) = both_orders(library, *BLE, [(2401e6, 2403e6), (2401.02e6, 2403e6)], ("bluetooth_le", "Bluetooth_LE"))
    assert a == b == [("~Bluetooth_LE/1M", "verified", "channel_entry")] * 2 and (n, m, left) == (0, 1, 1)


@pytest.mark.parametrize("guess,params,boxes", [
    (("bluetooth_classic", "Bluetooth_BR_EDR"), None, [(2401e6, 2403e6)]),                                       # another waveform's record
    (("bluetooth_le", "Bluetooth_LE|Bluetooth_BR_EDR"), None, [(2401e6, 2403e6)]),                               # a tie
    (("bluetooth_le", "Bluetooth_LE"), None, [(2404e6, 2406e6)])])                                               # the next channel
def test_other_parked_boxes_stay(library, guess, params, boxes):
    _, (b, m, left) = both_orders(library, *BLE, boxes, guess, params)
    assert m == 0 and left == 2 and b[0][:2] == ("~" + guess[1], "candidate")


def test_a_box_that_measured_otherwise_stays(library):
    live = LiveClassifier(library, config=LiveConfig())
    from nacw.pipeline.ledger import Entry, Footprint
    P = lambda cls, rate: Params(2402e6, 1e6, mod_class=cls, class_conf=0.95, rate_hz=rate, rate_snr_db=30.0, snr_db=25.0)                                # noqa: E731
    for eid, p in (("A", P("gfsk", 1.0e6)), ("B", P("gfsk", 0.31e6))):
        live.ledger.add(Entry(eid, [Footprint(2401e6, 2403e6, 2e4)], p, state="parked", level=Level.CANDIDATE, label="Bluetooth_LE", library_entry="bluetooth_le", look="x"))
    c = live.ledger.add(Entry("C", [Footprint(2401e6, 2403e6, 2e4)], P("gfsk", 1.0e6), state="settled", level=Level.VERIFIED, waveform_id="bluetooth_le", label="Bluetooth_LE/1M",
                              library_entry="bluetooth_le", channel=(2402e6, 2e6), look="x"))
    d = live.ledger.add(Entry("D", [Footprint(2401e6, 2403e6, 2e4)], P("gfsk", 1.0e6), state="settled", level=Level.CONFIRMED, waveform_id="bluetooth_classic", label="Bluetooth_BR_EDR",
                              library_entry="bluetooth_classic", channel=(2402e6, 1e6), look="x"))
    live._take_parked(c)
    assert set(live.ledger.entries) == {"A", "B", "C", "D"}          # another waveform is known better on the same shape: a new box would go there
    live.ledger.remove(d.eid)
    live._take_parked(c)
    assert set(live.ledger.entries) == {"B", "C"} and live.stats["parked_taken"] == 1


def test_boxes_parked_beside_a_station_found_later(library):
    """The search by channel (FM): boxes of its band parked at stage 1's FM go to the station, those of another guess and those of the next channel do not."""
    from nacw.pipeline.emitters import Emitter
    from nacw.pipeline.ledger import Entry, Footprint
    from nacw.pipeline.live_emitters import Band, LiveCover
    live = LiveClassifier(library, config=LiveConfig())
    rec = live._records["fm_broadcast"]
    add = lambda eid, lo, hi, **k: live.ledger.add(Entry(eid, [Footprint(lo, hi, 5e4)], Params(0.5 * (lo + hi), hi - lo), look="x", **k))                 # noqa: E731
    guess = dict(state="parked", level=Level.CANDIDATE, library_entry="fm_broadcast", confidence=0.6)
    add("A", 105.80e6, 106.00e6, label="FM_broadcast", **guess)
    add("B", 105.82e6, 105.98e6, label="signal|x", **guess)
    add("D", 106.10e6, 106.30e6, label="FM_broadcast", **guess)
    add("S", 105.77e6, 106.03e6, state="settled", level=Level.VERIFIED, waveform_id="fm_broadcast", label="FM_broadcast", library_entry="fm_broadcast", channel=(105.9e6, 260e3))
    b = Band("x", {}, LiveCover(105e6, 4e6, 5e3))
    em = Emitter.__new__(Emitter)
    em.__dict__.update(waveform="fm_broadcast", entry=rec, label="FM_broadcast", level=Level.VERIFIED, fc=105.9e6, f_lo=105.77e6, f_hi=106.03e6, log10_pfa=-12.0, variant="", confidence=0.95)
    b.emitters = [(em, "S")]
    from nacw.pipeline.live_guesses import Ask
    from nacw.pipeline.scheduler import DetectionLabel
    live.labels[1] = DetectionLabel(1, "~FM_broadcast", "explained", "candidate", 0.6, ["A"], "fm_broadcast")
    live._asks["A"] = Ask("x", deque(maxlen=4), deque(maxlen=4))
    live._asks["A"].ids = [1]
    live._watched["x"] = SimpleNamespace(asks={"A"}, fresh={})
    live._emit_resolve(b)
    assert set(live.ledger.entries) == {"B", "D", "S"}
    assert (live.labels[1].label, live.labels[1].entry_level, live.labels[1].explained_by) == ("~FM_broadcast", "verified", ["S"]) and 1 in live.pop_guessed()


# ------------------------------------------------------------------------------------------------ what is found nowhere (phase 19N)
ABSENT = ("bluetooth_classic", "bluetooth_le_data", "wifi_ofdm_80211ag", "wifi_80211b_dsss")            # in the 2.4 GHz records, nowhere in the scene


@pytest.fixture(scope="module")
def crowd():
    """LE advertising at 2426 MHz and 802.15.4 at 2425 MHz, whose boxes the detector now and then draws too wide, too narrow or over both, and a wide box over everything in every fourth frame."""
    x, boxes = band_a(np.random.default_rng(11), 0.7, zig_from=0.1)
    x, rng = (x / 30.0).astype(np.complex64), np.random.default_rng(5)
    rows = []
    for i, (f, w, t, d) in enumerate(boxes):
        k = i % 5
        w, f = (w, f) if k < 2 else (2.6 * w, f) if k == 2 else (0.5 * w, f + 0.1e6) if k == 3 else (4.4e6, 2425.5e6)
        rows.append((np.floor((f - w / 2) / BIN) * BIN, np.ceil((f + w / 2) / BIN) * BIN, t, d))
    rows += [(FC - 0.45 * FS, FC + 0.45 * FS, 0.0210 * k * 4 + float(rng.uniform(0, 1e-3)), 0.015) for k in range(8)]
    return x, sorted(rows, key=lambda r: r[2])


def said_of(library, frames, drop=()):
    """The entries at verified or better and what every box is called, with the waveforms `drop` taken out of every record; and whether the
    loop was behind its budget when the frames ended."""
    import copy
    lib = copy.deepcopy(library)
    for e in lib["entries"]:
        for k in ("waveforms", "coexist"):
            if e.get(k):
                e[k] = [w for w in e[k] if w not in drop]
    lp, _ = play(lib, frames)
    lp.changes()
    return ([(v.waveform_id, v.level, v.channel) for v in sorted(lp.live.ledger.entries.values(), key=lambda v: (v.waveform_id, v.fc)) if v.level >= Level.VERIFIED],
            [(y.label, y.level, y.basis, y.waveform, y.contains) if y.level in ("verified", "confirmed") else (y.contains,) for y in lp.labels.values()]), lp.behind


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_name_does_not_depend_on_waveforms_found_nowhere(library, crowd, backend, mode, monkeypatch):
    """One absent waveform, and all of them, taken out of every record: the boxes named at verified or better, their levels, bases and contents stay, and so do the entries."""
    monkeypatch.setenv("NACW_BACKEND", backend)
    x, rows = crowd
    fr = cut_frames(x, FS, FC, rows, mode)
    ref, _ = said_of(library, fr)
    assert {e[0] for e in ref[0]} >= {"bluetooth_le", "ieee802154_oqpsk"} and not {e[0] for e in ref[0]} & set(ABSENT)
    assert sum(len(y) > 1 for y in ref[1]) > 30 and any("|" in y[0] for y in ref[1] if len(y) > 1)
    assert said_of(library, fr, ABSENT[:1])[0] == ref and said_of(library, fr, ABSENT)[0] == ref


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_name_does_not_depend_on_how_busy_the_machine_is(library, crowd, backend, monkeypatch):
    """The same frames on a machine that keeps up and on two that fall behind: the searches come frames late, and in between waveforms that are nowhere are searched for or
    not. The names are the same. (Before 2026-12-27 a late search read later signal: LE advertising under 802.15.4 frames, verified there and never confirmed.)"""
    import time
    monkeypatch.setenv("NACW_BACKEND", backend)
    x, rows = crowd
    fr = cut_frames(x, FS, FC, rows, "frequency")

    def at(step, drop=()):
        with monkeypatch.context() as m:
            m.setattr(time, "perf_counter", Clock(step))
            return said_of(library, fr, drop)
    ref, behind = at(1e-6)
    assert not behind and ("bluetooth_le", Level.CONFIRMED) in {e[:2] for e in ref[0]}
    for step, drop in ((0.3, ()), (0.5, ()), (0.5, ABSENT)):
        got, behind = at(step, drop)
        assert behind and got == ref, (step, drop)


def test_a_late_search_reads_the_signal_it_was_due_on(library):
    """Channel searches by the clock of the stream (Intake._sweep_window): the same window at once and any number of frames later; past the IQ horizon the first that is whole."""
    from nacw.pipeline.intake import _key
    live = LiveClassifier(library, config=LiveConfig(iq_horizon_s=1.0, emitters=False, guesses=False))
    src = SimpleNamespace(rate=20e6, fc=2426e6, duration=1e3)
    key, at_once, late = _key("bluetooth_le", 2426e6), None, []
    for k in range(1, 61):
        t = 0.05 * k
        live.submit([Detection(2425e6, 2427e6, t - 0.02, 1e-3, src, 0.0, frame=k, bin_hz=2e4, row_s=1e-4, frame_s=0.05, look="x", rate=20e6, fc_cap=2426e6)], t, "x")
        win = live._sweep_window(live._chan[key])
        if win is not None and at_once is None:
            at_once = win
        if win is not None:
            late.append((t, win))
    assert at_once[1:3] == pytest.approx((0.0, 0.1))
    assert all(w[1:3] == at_once[1:3] for t, w in late if t < 1.0)
    gone = [(t, w) for t, w in late if t > 1.05]
    assert len(gone) > 30 and all(w[1] >= t - 1.0 - 1e-9 and w[2] - w[1] == pytest.approx(0.1) and w[2] <= t for t, w in gone)


# ------------------------------------------------------------------------------------------------ an id more in the library (wave 3H, live loop)
def later_ids(library) -> tuple:
    """Every id of the records that came after the ones boxes wait for were listed, coexisting ones and those the band's own search looks for included."""
    from nacw.pipeline.beside import WAITED
    before = WAITED | {"ble_beacons_trackers", "wifi_awdl_apple", "wifi_direct_nan", "wifi_ht_80211n"}
    return tuple(sorted({w for e in library["entries"] for k in ("waveforms", "coexist") for w in e.get(k) or []} - before))


WAVE_3H = ("nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", "microwave_oven")


def without(library, drop):
    import copy
    lib = copy.deepcopy(library)
    for e in lib["entries"]:
        for k in ("waveforms", "coexist", "coexist_rare"):
            if e.get(k):
                e[k] = [w for w in e[k] if w not in drop]
    return lib


def everywhere(library, ids):
    """`ids` under `waveforms:` of every record that touches 2400-2483.5 MHz and has a waveform."""
    lib = without(library, ids)
    for e in lib["entries"]:
        if e.get("waveforms") and any(a < 2483.5e6 and b > 2400e6 for a, b in e.get("freq_ranges_hz", [])):
            e["waveforms"] = [*e["waveforms"], *ids]
    return lib


@pytest.fixture(scope="module")
def bluetooth_only():
    """Two piconets over the channels 2422 to 2429 MHz for a second, some channels seldom; the detector draws the boxes as wide as the packet, wider, cut, over two channels, or longer than any packet."""
    from nacw.synth.waveforms import bluetooth_classic as br
    rng = np.random.default_rng(0)
    dur = 1.0
    x = np.zeros(int(dur * FS), np.complex64)
    n = np.arange(len(x))
    rows, slot = [], 6
    nets = [(0x2A96EF, 0x47, 4 * 12345), (0x51C3B7, 0x9D, 4 * 777)]
    while (slot + 6) * br.SLOT_S < dur:
        lap, uap, clk0 = nets[int(rng.integers(2))]
        f = 2422e6 + 1e6 * int(rng.choice(8, p=[0.02, 0.28, 0.02, 0.3, 0.02, 0.3, 0.03, 0.03]))
        y = br.packet_iq(lap, uap, clk0 + 2 * slot, int(rng.choice([br.TYPE_POLL, br.TYPE_DM1, br.TYPE_DH1, br.TYPE_DH3])), 1, FS, 0.32, rng)
        a = int(slot * br.SLOT_S * FS)
        x[a: a + len(y)] += y * np.exp(2j * np.pi * (f - FC) / FS * n[a: a + len(y)]).astype(np.complex64)
        w, c = [(1.1e6, f), (1.1e6, f), (2.3e6, f + 0.2e6), (3.6e6, f - 0.4e6), (0.5e6, f + 0.3e6), (4.6e6, f + 0.5e6)][int(rng.integers(6))]
        rows.append((np.floor((c - w / 2) / BIN) * BIN, np.ceil((c + w / 2) / BIN) * BIN, a / FS, len(y) / FS + (0.007 if rng.random() < 0.1 else 0.0)))
        slot += int(rng.integers(5, 14))
    return (x + noise(rng, len(x), 0.01 * FS / 1e6)).astype(np.complex64) / 30.0, rows


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_id_more_that_is_found_nowhere_changes_no_entry_and_no_box(library, bluetooth_only, backend, mode, monkeypatch):
    """Bluetooth BR/EDR only. The library without wave 3H's three ids, with them, and with them in every record of the band: the same entries and the same boxes, best guesses and open ones included. (Before the repair, and while a late search
    read later signal, the channel at 2422 MHz was lost: boxes that waited for the absent link were folded later, the count of the entry they went to was another one, and which boxes ask for a channel again hangs on that count.)"""
    monkeypatch.setenv("NACW_BACKEND", backend)
    fr = cut_frames(bluetooth_only[0], FS, FC, bluetooth_only[1], mode)

    def said(lib):
        lp, _ = play(lib, fr)
        lp.changes()
        es = lp.live.ledger.entries.values()
        return ([(e.eid, e.waveform_id, e.level, e.label, e.channel, e.detections, e.state) for e in es], [(y.label, y.level, y.basis, y.waveform, y.contains) for y in lp.labels.values()]), lp
    ref, _ = said(without(library, later_ids(library)))
    assert sum(e[1:3] == ("bluetooth_classic", Level.CONFIRMED) for e in ref[0]) >= 5 and {e[1] for e in ref[0]} <= {"", "bluetooth_classic"}
    for lib in (library, everywhere(library, WAVE_3H)):
        got, lp = said(lib)
        assert got == ref
        assert {c.waveform for c in lp.live._chan.values() if c.n and c.waveform in lp.live._beside} >= ({"nordic_esb_2g4_gfsk"} if lib is library else set(WAVE_3H[:2]))      # looked for (an oven's 24 MHz do not fit into this band)


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
def test_an_id_more_that_is_there_is_found_beside_and_then_names_its_boxes(library, bluetooth_only, mode, monkeypatch):
    """The same band with a ShockBurst link at 2424 MHz: it is found and names the boxes on its channel; what lies on channels it cannot mean keeps its name."""
    from nacw.synth.waveforms.nordic_esb_2g4_gfsk import SYNTH
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    x, rows = bluetooth_only
    case = SYNTH.case(np.random.default_rng(4), 30.0, 0.0, 0.0)
    y = case.iq[:: int(round(case.fs / FS))] if case.fs > FS else case.iq
    assert abs(case.fs / int(round(case.fs / FS)) - FS) < 1
    y = y / np.sqrt(np.mean(np.abs(y[np.abs(y) > 0.5 * np.abs(y).max()]) ** 2)) / 30.0
    at = int(0.05 * FS)
    z = x.copy()
    n = np.arange(len(y))
    z[at: at + len(y)] += (y * np.exp(2j * np.pi * (2424e6 - FC) / FS * n)).astype(np.complex64)[: len(z) - at]
    on = np.convolve(np.abs(y) > 0.5 / 30.0, np.ones(80), "same") > 40
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    link = [(np.floor(2422.9e6 / BIN) * BIN, np.ceil(2425.1e6 / BIN) * BIN, (at + a) / FS, (b - a) / FS) for a, b in zip(edges[::2], edges[1::2]) if b - a > 400]
    assert len(link) >= 8

    def said(rows, x, lib):
        lp, _ = play(lib, cut_frames(x, FS, FC, sorted(rows, key=lambda r: r[2]), mode))
        lp.changes()
        return lp
    a, b = said(rows + link, z, without(library, later_ids(library))), said(rows + link, z, library)
    held = lambda lp: {(e.waveform_id, e.channel[0]) for e in lp.live.ledger.entries.values() if e.level == Level.CONFIRMED}                       # noqa: E731
    assert held(b) - held(a) == {("nordic_esb_2g4_gfsk", 2424e6)} and held(a) - held(b) == set()
    of = lambda lp: {(round(v.t0_s, 6), v.f_lo_hz, v.f_hi_hz): v for v in lp.labels.values()}                                                      # noqa: E731
    la, lb = of(a), of(b)
    assert la.keys() == lb.keys()
    far = [k for k in la if k[1] > 2426.2e6]
    assert len(far) > 30 and all((la[k].label, la[k].level) == (lb[k].label, lb[k].level) for k in far)
    its = [v.label for k, v in lb.items() if abs(0.5 * (k[1] + k[2]) - 2424e6) < 5e4 and abs(k[2] - k[1] - 2.2e6) < 1e5]
    assert its and np.mean(["ESB" in t for t in its]) > 0.9


def test_which_waveforms_are_looked_for_beside_the_boxes(library):
    """Those no list names: every id that came later, and any a record lists from now on. The records the loop works with do not list them; what a record says of coexisting waveforms stays."""
    from nacw.pipeline import beside
    lib, aside = beside.split(library)
    from nacw.pipeline.live_emitters import EMIT
    listed = {w for e in library["entries"] if e.get("kind") != "cross_track" for w in [*(e.get("waveforms") or []), *(e.get("coexist_rare") or [])]}
    never = {"expresslrs_2g4", "wireless_mic_uhf"}                            # these reach candidate only, by design: nothing to search for
    assert set(aside) == listed - beside.WAITED - set(EMIT) - never >= {"nordic_esb_2g4_gfsk", "microwave_oven", "gps_l1_ca"} and lib is not library
    assert {w for e in lib["entries"] for w in e.get("waveforms") or []} == {w for e in library["entries"] for w in e.get("waveforms") or []} - set(aside) - never
    assert "bluetooth_le_ext_adv" in aside
    assert [e.get("coexist") for e in lib["entries"]] == [e.get("coexist") for e in library["entries"]]
    assert beside.split(lib)[1].keys() == {"bluetooth_le_ext_adv"} and "microwave_oven" not in beside.split(library, ("microwave_oven",))[1]
    assert set(LiveConfig().sweep_waveforms) <= beside.WAITED and all(registry.verifier(w) is not None for w in beside.WAITED)
    live = LiveClassifier(library)
    assert live._windows_of("microwave_oven") == pytest.approx((0.15, 0.4)) and live._windows_of("nordic_esb_2g4_gfsk") == LiveConfig().sweep_windows_s
    d = Detection(2423e6, 2425e6, 0.1, 3e-4, None, 0.0, bin_hz=BIN, row_s=1e-4, frame_s=0.02, look="x", rate=FS, fc_cap=FC)
    assert live._library_of(d) is library and "nordic_esb_2g4_gfsk" not in live.sight(d).waveforms and "nordic_esb_2g4_gfsk" in live._aside(d).waveforms
    oven = [live._aside(Detection(f - 5e6, f + 5e6, 0.1, 8e-3, None, 0.0, bin_hz=BIN, row_s=1e-4, frame_s=0.02, look="x", rate=30e6, fc_cap=2450e6)).keys for f in (2441e6, 2450e6)]
    oven = [[k for k in ks if k[0] == "microwave_oven"] for ks in oven]
    assert oven == [[("microwave_oven", 2447.3e6)], [("microwave_oven", 2450e6)]]      # it has no channels: its cut is moved into the look
    assert LiveClassifier(library, config=LiveConfig(sweeps=False)).library is library


# ------------------------------------------------------------------------------------------------ late work (pipeline.due)
@pytest.mark.parametrize("w,mode", [("motorola_type2_control", "frequency"), ("zwave_lr_912", "frequency"), ("zwave_lr_912", "time_only"), ("sensor_telemetry_433", "time_only"), ("nordic_esb_2g4_gfsk", "frequency")])
def test_a_loop_that_falls_behind_ends_where_one_that_keeps_up_does(library, w, mode, monkeypatch):
    """The band searches of land mobile, the meters and hoppers of 900 MHz, 433 MHz, 2.4 GHz: worked at once, and worked nearly all after the stream is over: the same entries and boxes."""
    from tools import live_bands as B
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    cap = B.scene(library, w, 1.2)
    a, b = B.play(cap, library, mode), B.play(cap, library, mode, step=0.02)
    assert b["left"]["unmeasured"] + b["left"]["measured"] > 0 and len(B.entries(a)) >= 1
    assert B.entries(a) == B.entries(b)
    x, y = B.boxes(a), B.boxes(b)
    assert x.keys() == y.keys() and [k for k in x if x[k][1] in ("verified", "confirmed") and x[k] != y[k]] == []


def test_a_box_whose_signal_is_gone_says_so_and_is_not_measured(library):
    from nacw.core.capture import SnippetSource
    from nacw.pipeline.due import GONE
    src = SnippetSource(noise(np.random.default_rng(1), int(2.0 * FS)), FS, FC)
    live = LiveClassifier(library, config=LiveConfig(iq_horizon_s=0.3, emitters=False, guesses=False, split_wide=False, sweeps=False))
    box = lambda t, k: Detection(FC - 0.2e6, FC + 0.2e6, t, 0.01, src, 0.0, "recording", k, BIN, 1e-4, 0.02, "x", FS, FC)                      # noqa: E731
    live.submit([box(0.1, 0)], 0.12, "x")
    live.submit([], 1.0, "x")                                                                                     # nothing was worked meanwhile
    live.step(10.0)
    e, = live.ledger.entries.values()
    assert e.note == GONE and e.state == "pending" and e.stage == "unmeasured" and live.stats["measured"] == 0
    live.submit([box(1.1, 5)], 1.12, "x")
    live.step(10.0)
    assert live.stats["measured"] == 1 and e.note != GONE


def test_work_as_of_a_frame_sees_what_had_come(library):
    live = LiveClassifier(library, config=LiveConfig(emitters=False, guesses=False, sweeps=False))
    src = SimpleNamespace(rate=FS, fc=FC, duration=10.0)
    for k in range(1, 8):
        live.submit([Detection(FC - 1e5, FC + 1e5, 0.1 * k - 0.05, 0.01, src, 0.0, "recording", k, BIN, 1e-4, 0.02, "x", FS, FC)], 0.1 * k, "x")
    e, = live.ledger.entries.values()
    with live._at(0.3):
        assert live.now == 0.3 and len(live._seen_of(e.eid)) == 3 and live._last_det.get(e.eid).frame == 3 and live._held_from() == pytest.approx(0.7 - 5.0)
        with live._at(0.1):
            assert len(live._seen_of(e.eid)) == 1
        assert live.now == 0.3
    assert live.now == pytest.approx(0.7) and live._last_det.get(e.eid).frame == 7 and live._measure_due(e.eid) == pytest.approx(0.1)
    assert live._first_time(0.25, lambda: live.now > 0.45) == pytest.approx(0.5) and live._first_time(0.0, lambda: False) == live.now


NEVER_VERIFIED = {"expresslrs_2g4", "expresslrs_900", "wireless_mic_uhf"}      # what their transmitters send reaches candidate only, in file mode too


@pytest.mark.slow
@pytest.mark.parametrize("part", range(6))
def test_each_later_id_is_found_where_it_is_on_the_air_and_takes_nothing_where_it_is_not(library, part, monkeypatch):
    """One made-up stream an id: its transmitter among the usual signals of its band. Alone, the usual signals are named as without all the later ids; with it, it is found."""
    from tools import live_bands as B
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    later = B.later_ids(library)
    ref = without(library, later)
    for w in later[part::6]:
        cap = B.scene(library, w, 1.2, present=False)
        if cap["regions"]:
            a, b = B.play(cap, ref), B.play(cap, library)
            assert B.entries(a) == B.entries(b) and B.boxes(a) == B.boxes(b), w
        if w not in NEVER_VERIFIED:
            r = B.play(B.scene(library, w, 2.8 if w.startswith("radiosonde") else 1.6), library)
            assert w in {e[0] for e in B.entries(r)}, w
