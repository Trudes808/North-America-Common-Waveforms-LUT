"""Phase 19L: the live loop averages the NR block over a second of stream (nacw.pipeline.live_average), in the two bands file mode does and in no other; what a
neighbour's carrier had taken is given to the carrier it finds."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.library import load_library
from nacw.core.nr import accumulate as A
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import live_average
from nacw.pipeline.ledger import Ledger
from nacw.pipeline.replay import Play, replay
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
from nacw.synth.waveforms import nr_fr1_dl as sy
from nacw.synth.waveforms._base import resample_complex

FS, FRAME, BIN = 61.44e6, 0.02, 60e3
STRONG, WEAK = 3750.24e6, 3750.24e6 + 11 * 1.44e6
FC = 3757e6


@pytest.fixture(scope="module")
def library():
    return load_library()


@pytest.fixture(autouse=True)
def numpy_engine(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")


@pytest.fixture(scope="module")
def look(tmp_path_factory):
    """0.6 s at 61.44 MSps: a carrier 20 dB up, one 8 dB below the noise 15.84 MHz above it, on two raster positions."""
    n = int(0.6 * FS)
    rng = np.random.default_rng(3)
    x = ((rng.standard_normal(n, dtype=np.float32) + 1j * rng.standard_normal(n, dtype=np.float32)) * math.sqrt(0.5)).astype(np.complex64)
    pcis = []
    for f, snr, seed in ((STRONG, 20.0, 1), (WEAK, -8.0, 2)):
        case = sy.SYNTH.long_case(np.random.default_rng(seed), 60.0, 0.6)
        y = resample_complex(case.iq, case.fs, FS)[:n]
        k = np.arange(len(y), dtype=np.float64) * ((f - FC) / FS)
        x[: len(y)] += (y / np.sqrt(np.mean(np.abs(y) ** 2)) * math.sqrt(10 ** (snr / 10) * case.bw_hz / FS) * np.exp(2j * np.pi * (k - np.floor(k)))).astype(np.complex64)
        pcis.append(case.truth["pci"])
    p = tmp_path_factory.mktemp("look") / "look.sigmf-data"
    (x * 0.01).tofile(p)
    return p, case.bw_hz, pcis


def capture(path, boxes, fc=FC, dur=0.6):
    k = int(dur / FRAME)
    regs = [Region("scene", lo, hi, i * FRAME, FRAME, i, FS, fc, BIN, FRAME / 512, FRAME) for i in range(k) for lo, hi in boxes]
    return {"regions": regs, "n_frames": k, "data_path": path, "dtype": "cf32_le", "rate": FS, "fc": fc, "geometry": {"frame_s": FRAME}}


def run(cap, library, loops=1, budget=1000.0, **kw):
    live = LiveClassifier(library, config=LiveConfig(measure_engine="batch", max_credit_s=1e6 if budget > 100 else 30.0, **kw))
    replay(live, [Play("scene", cap, loops)], budget, warm_up=False)
    return live


def cells(live):
    return sorted((e for e in live.ledger.entries.values() if e.waveform_id == "nr_fr1_dl" and e.level >= Level.VERIFIED), key=lambda e: e.fc)


def test_a_carrier_only_the_average_shows_takes_its_boxes_back(look, library):
    p, bw, pcis = look
    own, weak, part = (STRONG - 0.5 * bw, STRONG + 0.5 * bw), (WEAK - 0.5 * bw, WEAK + 0.5 * bw), (WEAK - 2e6, WEAK - 1e6)
    past = (WEAK - 0.3 * bw, WEAK + 0.62 * bw)                          # most of it in the weak carrier, its end past the edge
    cap = capture(p, [own, weak, part, past])
    a, = cells(run(cap, library, nr_average=False))
    live = run(cap, library)
    s, w = cells(live)
    assert (s.level, w.level, s.averaged, w.averaged, w.state) == (Level.CONFIRMED, Level.VERIFIED, False, True, "settled")
    assert abs(w.fc - WEAK) < 1.0 and f"PCI {pcis[1]} " in w.verified_by and w.integrity_bits == 0 and "averaged over" in w.attempts[-1]["why"]
    assert s.carrier[0] + 0.5 * s.carrier[1] <= w.carrier[0] - 0.5 * w.carrier[1] + 1.0                # they meet and do not overlap
    by = {(r.f_lo, r.f_hi): set() for r in cap["regions"]}
    for (i, lab), r in zip(sorted(live.labels.items()), cap["regions"]):
        by[(r.f_lo, r.f_hi)].add((lab.explained_by[0], lab.entry_level, lab.label))
    text = "~" + s.label.split("/")[0]
    assert {x[:2] for x in by[own]} == {(s.eid, "confirmed")} and {x[:2] for x in by[weak]} == {x[:2] for x in by[part]} == {x[:2] for x in by[past]} == {(w.eid, "verified")}
    assert all(x[2].startswith(text) for v in by.values() for x in v)
    assert live.stats["average_boxes"] + live.stats["merged_into_carrier"] > 0 and live.pop_guessed() and a.eid      # (phase 19M: parked boxes come with their entry)
    n = live.stats["average_positions"]
    assert n == live.stats["average_positions"] and live._avg_items() == []                          # once, not again
    again = Ledger.from_json(live.ledger.to_json())
    assert [e.averaged for e in sorted(again.entries.values(), key=lambda e: e.fc) if e.waveform_id == "nr_fr1_dl"] == [False, True]


def test_an_averaged_carrier_is_not_spot_checked_away(look, library):
    """The ordinary verifier does not see it: two misses would open a new entry on it."""
    p, bw, _ = look
    live = run(capture(p, [(WEAK - 0.5 * bw, WEAK + 0.5 * bw), (WEAK - 2e6, WEAK - 1e6)]), library, loops=3, spot_check_every=2, emit_spot_interval_s=0.0)
    w, = cells(live)
    assert w.averaged and live.stats["spot_new"] == 0 and live.stats["spot_verify_runs"] == 0


def test_nowhere_else(look, library, monkeypatch):
    """Not in 3450-3550 MHz, not in the CBRS band, not in an LTE band: no position is ever listed there, whatever boxes cover."""
    p, _, _ = look
    monkeypatch.setattr(A, "search_band", lambda *a, **k: pytest.fail("averaged outside the two bands"))
    for fc in (3500e6, 3600e6, 2140e6):
        live = run(capture(p, [(fc - 25e6, fc + 25e6)], fc, 0.24), library)
        assert not live.stats["average_cuts"] and not live._avg_items()
        assert all(b is None or not live._avg_ranges(b) for b in live._ebands.values())


def test_a_position_waits_for_a_second_and_for_the_ordinary_windows(look, library):
    p, bw, _ = look
    live = LiveClassifier(library, config=LiveConfig(measure_engine="batch", max_credit_s=1e6))
    seen = []
    real = live._avg_cut
    live._avg_cut = lambda b: (seen.append((live.now, all(s.done or not s.first for s in b.spots["nr_fr1_dl"]))), real(b))[1]
    replay(live, [Play("scene", capture(p, [(WEAK - 0.5 * bw, WEAK + 0.5 * bw)]), 1)], 1000.0, warm_up=False)
    assert seen and seen[0][0] >= min(live_average.AVERAGE_S, 0.6) - 1e-6 and all(x[1] for x in seen)


def test_noise_and_a_strong_neighbour_verify_nothing_more(look, library, tmp_path):
    """Only noise beside the strong carrier: every position is looked at and none is a carrier."""
    _, bw, _ = look
    n = int(0.6 * FS)
    rng = np.random.default_rng(8)
    case = sy.SYNTH.long_case(np.random.default_rng(1), 60.0, 0.6)
    y = resample_complex(case.iq, case.fs, FS)[:n]
    k = np.arange(len(y), dtype=np.float64) * ((STRONG - FC) / FS)
    z = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5)).astype(np.complex64)
    z[: len(y)] += (y / np.sqrt(np.mean(np.abs(y) ** 2)) * math.sqrt(1e2 * bw / FS) * np.exp(2j * np.pi * (k - np.floor(k)))).astype(np.complex64)
    q = tmp_path / "strong.sigmf-data"
    (z * 0.01).astype(np.complex64).tofile(q)
    live = run(capture(q, [(FC - 28e6, FC + 28e6)]), library)
    assert [abs(e.fc - STRONG) < 5e3 for e in cells(live)] == [True] and live.stats["average_positions"] > 15


# ------------------------------------------------------------------------------------------------ on ARGUS's snippets
def snippets(path, boxes, mode):
    """The look's frames as ARGUS hands them over: one cut a box, or the whole band while anything is on."""
    from nacw.integrations.argus.messages import SignalSnippet, SnipAnnotation, SnippetBatchMessage
    from nacw.integrations.argus.snipper import ddc
    x, n = np.fromfile(path, dtype=np.complex64), int(FRAME * FS)
    for k in range(len(x) // n):
        cut = x[k * n: (k + 1) * n]
        an = [SnipAnnotation(lo, hi) for lo, hi in boxes]
        if mode == "time_only":
            yield SnippetBatchMessage([SignalSnippet(k + 1, k * n, n, FS, FS, FC, n, cut, an, band_center_hz=FC)], k + 1)
            continue
        out = []
        for a in an:
            f, bw = 0.5 * (a.freq_lower_hz + a.freq_upper_hz), a.freq_upper_hz - a.freq_lower_hz
            y, q = ddc(cut, f - FC, FS, bw)
            out.append(SignalSnippet(k + 1, k * n, n, FS, FS / q, f, len(y), y, [a], band_center_hz=FC))
        yield SnippetBatchMessage(out, k + 1)


@pytest.mark.parametrize("mode", ["frequency", "time_only"])
def test_from_snippets(look, library, mode):
    """Both ways: the carrier is found where its block was delivered, and the labels given before are changed."""
    from nacw.integrations.argus.loop import StreamLoop
    p, bw, pcis = look
    boxes = [(STRONG - 0.5 * bw, STRONG + 0.5 * bw), (WEAK - 0.5 * bw, WEAK + 0.5 * bw), (WEAK + 6e6, WEAK + 8e6)]
    lp = StreamLoop(library, config=LiveConfig(measure_engine="batch", max_credit_s=1e6), center_hz=FC, backend="numpy", hold_bytes=8 << 30)
    lp.live.credit = 1e6
    for m in snippets(p, boxes, mode):
        lp.feed(m)
        t = next(iter(lp.tuned.values()))
        t.src.n = t.src._ch.n = int(0.6 * FS)                       # (the end is known here: a stream would wait for its first whole second)
        lp.work(1000.0)
    moved = lp.changes()
    s, w = cells(lp.live)
    assert (s.level, w.level, w.averaged) == (Level.CONFIRMED, Level.VERIFIED, True) and f"PCI {pcis[1]} " in w.verified_by
    of = [x for x in lp.labels.values() if abs(x.f_lo_hz - boxes[1][0]) < 1]
    assert len(of) == 30 and {(x.entry, x.level, x.basis) for x in of} == {(w.eid, "verified", "emitter_piece")} and moved
    if mode == "frequency":                                          # nothing was asked where no snippet holds a whole block
        lo, hi = min(b[0] for b in boxes), max(b[1] for b in boxes[:2])
        assert all(lo - 1e6 <= f <= hi + 1e6 for f in lp.live._ebands[t.look].averaged)


def test_what_snippets_cover():
    from nacw.integrations.argus.snipper import ddc
    from nacw.integrations.argus.stream import SnippetStream
    st, n = SnippetStream(FS, FC, backend="numpy", hold_bytes=8 << 30), int(FRAME * FS)
    x = np.random.default_rng(1).standard_normal(2 * n, dtype=np.float32).view(np.complex64)
    for k in range(4):
        y, q = ddc(x, 5e6, FS, 10e6)
        st.add([(k * n, y[: len(y) // (1 + k % 2)], FS / q, FC + 5e6, [(FC, FC + 10e6)], None)])
    c = st.covered([(FC + 2e6, FC + 9e6), (FC - 2e6, FC + 5e6), (FC + 11.5e6, FC + 13e6)], 0.0, 4 * FRAME)
    assert c[0] == pytest.approx(0.75, abs=0.01) and c[1] == c[2] == 0.0
