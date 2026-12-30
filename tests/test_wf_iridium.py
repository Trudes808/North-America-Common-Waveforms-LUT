"""Iridium downlink: the short codes and the words they must refuse, every kind of burst on several channels at once, carriers anywhere in a channel, what is no burst of it, and that pages stay unread."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.fec import iridium as fec
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import iridium as s2
from nacw.synth.waveforms import iridium as sy
from nacw.synth.waveforms._base import emission, noise_only
from tests._stages import foreign_case
from tools.audit_false_positives import other_trial

V, D = registry.verifier("iridium"), registry.demodulator("iridium")
NEIGHBOURS = ("ais", "vdl2_136975", "uat_978")


def channel(k: int) -> float:
    return 1616e6 + (k - 0.5) * 1e7 / 240


def changes(pairs) -> np.ndarray:
    return np.array([sy.QUARTERS[tuple(p)] for p in pairs])


def box(x, fs, fc, f, w=35e3, **kw) -> Emission:
    return Emission(source=SnippetSource(x, fs, fc), f_lo=f - 0.5 * w, f_hi=f + 0.5 * w, **kw)


def run(em):
    v = V.verify(em)
    d = D.demod(em, v)
    return v, d, ladder(0.5, v, d)[0]


# ------------------------------------------------------------------------------------------------ the codes
def test_words_are_mended_and_told_apart():
    rng = np.random.default_rng(0)
    w = np.array(sy.code_word(rng.integers(0, 2, 21).tolist()), dtype=np.uint8)
    assert fec.word(w)[1] == 0
    for e in (1, 2):
        for at in itertools.combinations(range(32), e):
            b = w.copy()
            b[list(at)] ^= 1
            got, n = fec.word(b)
            assert np.array_equal(got, w) and n == e
    for at in itertools.combinations(range(0, 32, 3), 3):                       # distance 6 with the parity: three errors are seen, never mended into another word
        b = w.copy()
        b[list(at)] ^= 1
        assert fec.word(b)[0] is None
    assert [round(x, 1) for x in fec.WORTH] == [11.0, 6.0, 2.0]


def test_what_the_codes_say():
    rng = np.random.default_rng(1)
    for kind, read in (("ring alert", fec.ring_alert), ("broadcast", fec.broadcast)):
        for _ in range(30):
            a, says = sy.burst(rng, kind)
            got = read(np.round(np.angle(a[1:] * np.conj(a[:-1])) / (np.pi / 2)).astype(int)[(64 if kind == "ring alert" else 16) + 11:] % 4)
            assert {k: got[k] for k in says} == says and got["bits"] == (33.0 if kind == "ring alert" else 26.0) and got["mended"] == 0
            assert set(got) <= {"satellite", "beam", "bits", "mended"}
    assert all(fec.link_control(changes(sy.link_word(rng))) == 16.0 for _ in range(30))


def test_chance_passes_at_the_rate_the_bits_say():
    rng = np.random.default_rng(2)
    c = rng.integers(0, 4, (40000, 48))
    assert sum(fec.link_control(x) > 0 for x in c) <= 6                          # 2^-16 a try: 0.6 expected
    assert not any((r := fec.ring_alert(x)) and r["bits"] >= 16 for x in c[:15000])


def test_dull_words_pass_the_codes_and_are_refused():
    """Zeros pass every one of these codes and ones pass the BCH with its parity: neither counts, nor does anything that repeats within four symbols."""
    assert fec.word(np.zeros(32, np.uint8)) [1] == 0 and fec.word(np.zeros(32, np.uint8))[0] is not None
    assert fec.word(np.ones(32, np.uint8))[1] == 0 and fec.word(np.ones(32, np.uint8))[0] is not None
    for p in (1, 2, 3, 4):
        for q in itertools.product(range(4), repeat=p):
            c = np.resize(q, 48)
            assert fec.ring_alert(c) is None and fec.broadcast(c) is None and fec.link_control(c) == 0


@pytest.mark.parametrize("pair,kind", list(itertools.product(((0, 0), (1, 1), (1, 0)), ("ring alert", "broadcast"))))
def test_a_burst_of_one_symbol_repeated(pair, kind):
    rng = np.random.default_rng(3)
    a, _ = sy.burst(rng, kind, 120, bits=[pair] * 120)
    x = np.concatenate([np.zeros(1500), sy.shape(a, 250e3), np.zeros(1500)]).astype(np.complex64) + 0.05 * noise_only(3000 + len(sy.shape(a, 250e3)), rng)
    v, d, level = run(box(x, 250e3, sy.RING, sy.RING))
    assert not v.verified and not d.ok and level < Level.VERIFIED


# ------------------------------------------------------------------------------------------------ bursts
@pytest.mark.parametrize("fs,fc,snr", ((2e6, 1626.1e6, 12.0), (5e6, 1624.5e6, 10.0), (12.5e6, 1621.3e6, 20.0)))
def test_every_kind_on_its_own_channel(fs, fc, snr):
    rng = np.random.default_rng(int(fs))
    plan = [("ring alert", 247, 0.002, 0), ("time and location", 243, 0.002, -3), ("paging", 251, 0.002, 2), ("broadcast", 235, 0.05, 0), ("traffic", 238, 0.05, 3), ("traffic", 231, 0.0585, -2)]
    off = {k: float(rng.uniform(-36e3, 36e3)) for _, k, _, _ in plan}
    x, sent = sy.scene(rng, fs, fc, 0.18, [(kind, channel(k), 0.09 * i + t, lv, off[k]) for i in range(2) for kind, k, t, lv in plan], snr)
    for kind, k, _, _ in plan:
        f = channel(k) + off[k]
        own = [s for s in sent if s["carrier_hz"] == f]
        v, d, level = run(box(x, fs, fc, f))
        assert v.verified and len(v.events) == 2 and d.fields["kinds"] == {kind: 2}, (kind, v.evidence, d.evidence)
        assert level == (Level.VERIFIED if kind in ("paging", "time and location") else Level.CONFIRMED), kind
        assert all(abs(e.fc - f) < 150 and abs(e.t0 - s["t0"]) < 1e-4 and abs(e.t1 - s["t1"]) < 2.4e-4 for e, s in zip(v.events, own))
        assert abs(v.measurements["symbol_rate_hz"] - 25e3) < 25
        if "satellite" in own[0]:
            assert sum(d.fields["satellites"].values()) == 2 and set(d.fields["satellites"]) == {s["satellite"] for s in own}
        assert d.payload.value == ("clear" if "satellite" in own[0] else "unknown" if kind == "traffic" else "not_attempted")
    wide = Emission(source=SnippetSource(x, fs, fc), f_lo=channel(229), f_hi=channel(252))                 # one box over all of them: every burst once
    v, d, level = run(wide)
    assert level == Level.CONFIRMED and len(v.events) == 12


def test_one_burst_alone():
    """One ring alert or broadcast burst confirms; one traffic, paging or time and location burst verifies."""
    for i, kind in enumerate(sy.KINDS):
        rng = np.random.default_rng(i)
        x, sent = sy.scene(rng, 1e6, 1625e6, 0.03, [(kind, 1625.1e6, 0.003, 0, 0.0)], 15.0)
        v, d, level = run(box(x, 1e6, 1625e6, 1625.1e6, t0=0.001, t1=0.029))
        assert level == (Level.CONFIRMED if kind in ("ring alert", "broadcast") else Level.VERIFIED), (kind, v.evidence, d.integrity_bits)


@pytest.mark.parametrize("part", (-0.5, -0.49, -0.25, 0.0, 0.3, 0.499))
def test_a_carrier_anywhere_in_a_channel(part):
    f = channel(200) + part * 1e7 / 240
    x, _ = sy.scene(np.random.default_rng(5), 1e6, f + 113e3, 0.1, [("broadcast", f, 0.01, 0, 0.0), ("broadcast", f, 0.06, 0, 0.0)], 15.0)
    v, d, level = run(box(x, 1e6, f + 113e3, f))
    assert level == Level.CONFIRMED and len(v.events) == 2 and abs(v.events[0].fc - f) < 100


@pytest.mark.parametrize("up", (10, 25))
def test_beside_a_stronger_channel(up):
    rng = np.random.default_rng(6)
    x, _ = sy.scene(rng, 1e6, 1622e6, 0.1, [("broadcast", channel(145), 0.01, 0, 0.0), ("traffic", channel(146), 0.0101, up, 0.0), ("broadcast", channel(145), 0.05, 0, 0.0), ("traffic", channel(144), 0.0501, up, 0.0)], 15.0)
    v, d, level = run(box(x, 1e6, 1622e6, channel(145), 30e3))
    assert level == Level.CONFIRMED and d.fields["kinds"].get("broadcast") == 2


# ------------------------------------------------------------------------------------------------ what it is not
def test_noise_and_carriers():
    fs, n = 250e3, 125000
    t = np.arange(n) / fs
    rng = np.random.default_rng(7)
    for i in range(10):
        assert V.verify_iq(noise_only(n, rng), fs, sy.RING).score == 0
    for x in (np.ones(n), np.exp(2j * np.pi * 9e3 * t), np.exp(2j * np.pi * 3e3 * t) * (t % 0.09 < 0.00828), np.exp(2j * np.pi * (5e3 * t + 30 * t ** 2))):
        for noise in (0.0, 0.1):
            assert V.verify_iq((x + noise * noise_only(n, rng)).astype(np.complex64), fs, sy.RING).score == 0


def test_a_lead_in_with_another_word():
    """The same lead-in, rate and filter with random symbols, the uplink's word or the word turned over: another system's burst."""
    rng = np.random.default_rng(8)
    up = np.array([2, 2, 0, 0, 0, 2, 0, 0, 2, 0, 2, 2])
    for i in range(24):
        a, _ = sy.burst(rng, "broadcast" if i % 2 else "ring alert")
        lead = 16 if i % 2 else 64
        a[lead: lead + 12] = np.exp(0.5j * np.pi * (0.5 + (up if i < 4 else 2 - s2.WORD if i < 8 else rng.integers(0, 4, 12))))
        w = sy.shape(a, 250e3)
        x = np.concatenate([np.zeros(2000), w, np.zeros(2000)]) + 0.1 * noise_only(4000 + len(w), rng)
        assert V.verify_iq(x.astype(np.complex64), 250e3, sy.RING).score == 0, i


@pytest.mark.parametrize("source", NEIGHBOURS)
def test_neighbours_both_ways(source):
    for k in range(3):
        for target, src in (("iridium", source), (source, "iridium")):
            c = foreign_case(target, src, np.random.default_rng(k), 20.0)
            v, d = registry.verifier(target).verify(emission(c)), registry.demodulator(target).demod(emission(c), None)
            assert v.attempted and not v.verified and not d.ok, (target, src, k, v.evidence)


@pytest.mark.parametrize("seed", (1, 2, 5, 11))
def test_a_carrier_keyed_in_two_phases(seed):
    """An RFID reader's carrier with reversals at about this rate: each of these gave a word with one error in the first form, seed 11 two of them and so a false verification."""
    v = V.verify(emission(foreign_case("iridium", "uhf_rfid_gen2_reader_900", np.random.default_rng(seed), 20.0)))
    assert v.attempted and v.score == 0, v.evidence


def test_a_lead_in_and_the_word_before_two_phases():
    """The very word, then BPSK: no QPSK behind it."""
    a, _ = sy.burst(np.random.default_rng(13), "traffic")
    a[28:] = a[0] * np.random.default_rng(14).choice([-1, 1], len(a) - 28)
    x = np.concatenate([np.zeros(1500), sy.shape(a, 250e3), np.zeros(1500)])
    assert V.verify_iq((x + 0.05 * noise_only(len(x), np.random.default_rng(15))).astype(np.complex64), 250e3, sy.RING).score == 0


@pytest.mark.parametrize("source,snr,trials", (("GFSK", 30.0, (0, 1, 5)), ("QPSK", 30.0, (0, 1)), ("pi/4-DQPSK", 30.0, (0, 1)), ("periodic noise", 10.0, (0, 1, 2)), ("tone", 30.0, (0, 1)), ("chirp", 30.0, (0, 1))))
def test_nearest_of_the_hard_sources(source, snr, trials):
    for k in trials:
        _, em = other_trial("iridium", source, snr, k)
        v = V.verify(em)
        assert v.attempted and v.score == 0, v.evidence


def test_rows_together_equal_each_alone():
    from tests.test_stage_rows import _cuts, _rows, _same
    cuts = _cuts("iridium", 5, frac=(1.0, 0.8))
    got = V.verify_rows([y for y, _, _ in cuts], cuts[0][1], _rows(cuts))
    assert any(r.verified for r in got) and not all(r.verified for r in got)
    for (y, fs, fc), r in zip(cuts, got):
        _same(V.verify_iq(y, fs, fc), r, tol=1e-6)


# ------------------------------------------------------------------------------------------------ the bound, and what is kept
def test_the_bound_counts_the_search():
    a, b = math.log10(1 / 4 ** 12), math.log10(37 / 4 ** 12)
    assert abs(s2.log10_word(0) - a) < 1e-9 and abs(s2.log10_word(1) - b) < 1e-9
    v, _, _ = run(emission(sy.SYNTH.case(np.random.default_rng(9), 20.0)))
    secs = len(sy.SYNTH.case(np.random.default_rng(9), 20.0).iq) / sy.SYNTH.fs
    assert v.search["leads"] == pytest.approx(4 * secs / 5e-3, rel=0.01) and v.search["n"] > secs * 1e5 * 100          # every sample by every carrier line
    one = V.bound_events(v.events[:1], v.search)
    assert one == pytest.approx(a + math.log10(v.search["leads"])) and V.bound_events(v.events, v.search) < one
    assert V.bound_events(v.events[:1], {"n": v.search["n"], "leads": 4e3}) > -4                                     # one word in five seconds of lead-ins proves nothing


def test_the_same_burst_again_is_one_burst():
    """A generator that repeats one traffic burst: its 15 net bits do not add up, so it stays verified; two different ones confirm (test_every_kind_on_its_own_channel)."""
    a, _ = sy.burst(np.random.default_rng(11), "traffic")
    w = sy.shape(a, 250e3)
    x = np.concatenate([np.zeros(1000), *([w, np.zeros(4000)] * 5)])
    x = (x + 0.1 * noise_only(len(x), np.random.default_rng(12))).astype(np.complex64)
    v, d, level = run(box(x, 250e3, sy.RING, sy.RING))
    assert v.score == 5 and d.fields["kinds"] == {"traffic": 5} and d.integrity_bits < 16.1 and level == Level.VERIFIED


def test_nothing_of_a_page_or_payload_is_kept():
    rng = np.random.default_rng(10)
    x, _ = sy.scene(rng, 1e6, 1626.3e6, 0.1, [("ring alert", channel(247), 0.002, 0, 0.0), ("paging", channel(251), 0.03, 0, 0.0), ("traffic", channel(243), 0.06, 0, 0.0)], 20.0)
    for k in (247, 251, 243):
        v, d, _ = run(box(x, 1e6, 1626.3e6, channel(k)))
        assert set(d.fields) <= {"channel", "kinds", "bursts_checked", "satellites", "beams", "words_mended", "fc_hz"}
        assert set(v.measurements) <= {"channel", "carrier_mhz", "bursts", "kinds", "snr_db", "level_db", "burst_ms", "symbol_rate_hz"}
        assert all(len(h["changes"]) <= 48 for h in v.handoff["_hits"]) and set(v.handoff) == {"_hits", "fc_hz", "fs_hz"}     # what the codes ask for and no symbol more, dropped after stage 3
        assert all(set(e.identity) <= {"satellite", "beam"} for e in d.events)


# ------------------------------------------------------------------------------------------------ several channels under one box (the pipeline's search)
def merged(tmp_path, sent, frames, name="merged"):
    """(capture of 10 MSps centred on 1624 MHz with one box of 1 MHz over channels 202 to 225 wherever a burst is on, the carriers sent)."""
    from nacw.core.tracks import Region
    fs, fc, dur, f_s = 10e6, 1624e6, 0.09 * frames, 0.02
    x, out = sy.scene(np.random.default_rng(21), fs, fc, dur, sent, 15.0)
    p = tmp_path / f"{name}.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    lo, hi = channel(202) - 2e4, channel(225) + 2e4
    regs = [Region("scene", lo, hi, i * f_s, f_s, i, fs, fc, fs / 1024, f_s / 512, f_s) for i in range(int(dur / f_s)) if any(s["t0"] < (i + 1) * f_s and s["t1"] > i * f_s for s in out)]
    return {"regions": regs, "n_frames": int(dur / f_s), "data_path": p, "dtype": "cf32_le", "rate": fs, "fc": fc, "observed": [(0.0, dur)], "geometry": {"frame_s": f_s}}, \
        sorted({s["carrier_hz"] for s in out})


BUSY = [("broadcast", 204, 9e3), ("traffic", 208, -20e3), ("traffic", 214, 3e3), ("broadcast", 221, -12e3)]


def busy(frames):
    return [(kind, channel(k), 0.09 * i + 0.002 + 0.0084 * (n % 2), 0, off) for i in range(frames) for n, (kind, k, off) in enumerate(BUSY)]


def test_channels_under_one_box_in_file_mode(tmp_path):
    """Every channel in the box is searched and paid for; each emitter is drawn at its own carrier."""
    from nacw.core.library import load_library
    from nacw.pipeline import cascade
    cap, want = merged(tmp_path, busy(3), 3)
    cascade.run_capture("scene", cap, load_library(), 0.10, quiet=True, attempt_decode=True)
    got = sorted((e for e in cap["emitters"] if e.waveform == "iridium"), key=lambda e: e.fc)
    assert len(got) == 4 and all(abs(e.fc - f) < 200 and abs(0.5 * (e.f_lo + e.f_hi) - e.fc) < 1 and abs(e.f_hi - e.f_lo - 31.5e3) < 1 for e, f in zip(got, want))
    assert all(e.tried == 24 and e.level == Level.CONFIRMED for e in got)


def test_one_ring_alert_does_not_pay_for_a_box_of_a_megahertz(tmp_path):
    """24 channels: one clean burst is 10^-3.4 in 0.36 s, short of verified; two are enough."""
    from nacw.core.library import load_library
    from nacw.pipeline import cascade
    for n in (1, 2):
        cap, want = merged(tmp_path, [("ring alert", channel(214), 0.002 + 0.09 * i, 0, 5e3) for i in range(n)], 4, f"ring{n}")
        cascade.run_capture("scene", cap, load_library(), 0.10, quiet=True, attempt_decode=True)
        got = [e for e in cap["emitters"] if e.waveform == "iridium"]
        assert len(got) == n - 1 and all(e.level == Level.CONFIRMED and abs(e.fc - want[0]) < 200 for e in got)
    assert s2.log10_word(0) + math.log10(4 * 0.36 / s2.LEADS_S) + math.log10(24) == pytest.approx(-3.4, abs=0.05)


def test_channels_under_one_box_in_the_live_loop(tmp_path, monkeypatch):
    """The channels of the raster under the covered columns are searched, each once found is one entry, at its channel."""
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    from nacw.core.library import load_library
    from nacw.pipeline.replay import Play, replay
    from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
    cap, want = merged(tmp_path, busy(8), 8)
    live = LiveClassifier(load_library(), config=LiveConfig(measure_engine="batch", max_credit_s=1e6, split_wide=False))
    replay(live, [Play("scene", cap, 1)], 1000.0, warm_up=False)
    got = sorted((e for e in live.ledger.entries.values() if e.waveform_id == "iridium" and e.level >= Level.VERIFIED), key=lambda e: e.fc)
    assert len(got) == 4 and all(abs(e.fc - f) <= s2.REACH_HZ and e.level == Level.CONFIRMED for e, f in zip(got, want))
    b = live._ebands["scene"]
    assert b.listed["iridium"] == 24 and live.stats["emit_channels"] <= 48
