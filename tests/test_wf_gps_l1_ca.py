"""Civil GPS L1 C/A and SBAS L1 (gps_l1_ca): the codes and the parity against the published tables, acquisition under the noise at many rates and tunings, what repeats or stands in lines,
the words judged together, and the search without a box."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ, SnippetSource
from nacw.core.dsp import ca_code as ca
from nacw.core.library import load_library
from nacw.core.types import Emission, Level, StageRow
from nacw.pipeline import emitters as em
from nacw.stage2_verify.waveforms import gps_l1_ca as s2
from nacw.synth.waveforms import gps_l1_ca as tx
from nacw.synth.waveforms._base import noise_only

FC = 1575.42e6
VER, DEM = s2.VERIFIER, registry.demodulator("gps_l1_ca")
# first ten chips, octal: IS-GPS-200N Table 3-Ia, and the PRN code assignments of January 2026
FIRST = dict(zip(range(1, 33), "1440 1620 1710 1744 1133 1455 1131 1454 1626 1504 1642 1750 1764 1772 1775 1776 1156 1467 1633 1715 1746 1763 1063 1706 1743 1761 1770 1774 1127 1453 1625 1712".split()))
FIRST |= {120: "0671", 131: "1226", 133: "0046", 135: "0561", 138: "1327", 148: "1442", 158: "0235"}


def under_noise(rng, fs, seconds, cn0, prns, sbas=(), off_hz=0.0, **kw):
    """Satellites at C/N0 (dB-Hz, one number each) in unit noise, tuned off_hz below the carrier."""
    x, truth = tx.sky(rng, fs, seconds, prns, sbas, levels_db=cn0, **kw)
    a = math.sqrt(sum(10 ** (c / 10) for c in cn0) / fs)
    x = a * x * np.exp(2j * np.pi * off_hz * np.arange(len(x)) / fs) + noise_only(len(x), rng)
    return x.astype(np.complex64), truth


# ------------------------------------------------------------------------------------------------ the tables
def test_codes_are_the_published_ones():
    for p, octal in FIRST.items():
        assert int("".join(map(str, ca.chips(p)[:10])), 2) == int(octal, 8), p
    for p in (*tx.TAPS, *tx.SBAS_G2):                      # two-tap or initial setting (transmitter), delay (receiver)
        assert np.array_equal((1 - tx.code(p)) / 2, ca.chips(p)), p
    assert all(int(ca.chips(p).sum()) == 512 for p in ca.DELAY) and len({ca.chips(p).tobytes() for p in ca.DELAY}) == 71
    F = np.fft.fft(1 - 2.0 * np.array([ca.chips(p) for p in ca.GPS_DELAY]), axis=1)
    cross = np.abs(np.fft.ifft(F[0] * np.conj(F[1:]), axis=1))
    assert cross.max() == pytest.approx(65)                # the family's three-valued cross-correlation


def test_parity_of_the_words():
    b = tx.words(np.random.default_rng(1), 200, 3).astype(np.int8)
    ok, live = ca.word_checks(b)
    at = np.arange(28, len(ok), 30)                        # word k + 1 begins at bit 30 (k + 1): two bits before it is index 28 + 30 k
    assert ok[at].all() and live[at].all() and np.array_equal(ca.word_checks(1 - b)[0], ok)      # either polarity
    r = ca.word_checks(np.random.default_rng(3).integers(0, 2, 60000))[0]
    assert abs(r.mean() - 1 / 64) < 0.003                  # six bits' worth on random bits
    for i in range(30):                                    # one wrong bit of a word is always seen
        c = b.copy()
        c[300 + i] ^= 1
        assert not ca.word_checks(c)[0][298]


@pytest.mark.parametrize("word", ["zeros", "ones", "alternating"])
def test_a_dead_bit_stream_says_nothing(word):
    b = {"zeros": np.zeros(900), "ones": np.ones(900), "alternating": np.arange(900) % 2}[word].astype(np.int8)
    ok, live = ca.word_checks(b)
    assert not live.any() and (word == "alternating" or ok.all())      # zeros satisfy every equation: they are refused all the same
    assert ca.words_together([(b, 0)] * 6)["bits"] == 0


def test_repeated_words_count_once():
    one = tx.words(np.random.default_rng(5), 2, 0)
    b = np.tile(one, 20)
    w = ca.words_together([(b, 0)])
    assert w["words"] <= 3 and w["bits"] < 24


def test_words_of_random_bits_stay_under_what_is_claimed():
    rng = np.random.default_rng(2)
    got = np.array([ca.words_together([(rng.integers(0, 2, int(rng.integers(70, 200))), float(rng.integers(0, 40))) for _ in range(rng.integers(1, 7))])["bits"] for _ in range(1500)])
    for b in (1, 2, 4, 6):
        assert (got >= b).mean() <= 2.0 ** -b
    assert got.max() < 16


def test_five_words_of_one_satellite_are_enough_and_four_are_not():
    for n, enough in ((5, True), (4, False)):
        b = tx.words(np.random.default_rng(n), n + 1, 0)[28:]
        w = ca.words_together([(b, 0)])
        assert w["passed"] == n and (w["bits"] >= 24) == enough, w


# ------------------------------------------------------------------------------------------------ the search
@pytest.mark.parametrize("fs,off", [(4e6, 0.8e6), (5e6, -1.3e6), (12.5e6, 4.9e6), (30.72e6, -11e6)])
def test_found_under_the_noise_at_any_rate_and_tuning(fs, off):
    x, truth = under_noise(np.random.default_rng(int(fs)), fs, 0.102, (45, 42, 41, 43), (3, 14, 27), (135,), off)
    v = VER.verify(Emission(source=SnippetSource(x, fs, FC - off), f_lo=FC - 1e6, f_hi=FC + 1e6))
    assert v.verified and v.log10_pfa < -20, v.evidence
    assert set(v.measurements["prns"]) == {3, 14, 27} and v.measurements["sbas_prns"] == [135]
    want = dict(zip((3, 14, 27, 135), truth["doppler_hz"]))
    for p, f in zip(v.measurements["prns"], v.measurements["doppler_hz"]):
        assert abs(f - want[p]) <= 100      # (a data edge inside the blocks moves the peak by up to a bin)
    assert v.measurements["power_share"] < 0.05


def test_twenty_milliseconds():
    x, _ = under_noise(np.random.default_rng(4), 2.8e6, 0.021, (44,), (9,))
    s = s2.search(x, 2.8e6)
    assert s["ms"] == 20 and [k["prn"] for k in s["found"]] == [9] and s["cells"] == (32 * 402 + 11 * 42) * 2048


def test_the_tail_is_that_of_blocks_with_something_in_common():
    rng, M, n = np.random.default_rng(7), 10, 400000
    for c in (0.0, 0.2, 0.6):
        g = lambda *k: (rng.standard_normal(k) + 1j * rng.standard_normal(k)) * math.sqrt(0.5)                 # noqa: E731
        S = (np.abs(math.sqrt(c) * g(n, 1) + math.sqrt(1 - c) * g(n, M)) ** 2).sum(axis=1)
        for q in (0.1, 0.01, 1e-3):
            x = float(np.quantile(S, 1 - q))
            assert float(ca.log10_tail(M, c, x)) == pytest.approx(math.log10(q), abs=0.06), (c, q)


def test_noise_shares_nothing_between_blocks_and_repetition_everything():
    rng = np.random.default_rng(6)
    n, prns = 10 * 20480, tuple(range(1, 9))
    a = ca.acquire(noise_only(n, rng), ca.RATE, prns, 10, 2e3)
    assert a.common.max() < 0.1 and (a.log10_p + math.log10(a.cells)).min() > -3
    x = (3 * np.tile(noise_only(20480, rng), 10) + 0.1 * noise_only(n, rng)).astype(np.complex64)
    a = ca.acquire(x, ca.RATE, prns, 10, 2e3)
    assert a.common.min() > 0.8 and a.ratio.max() > 5 and (a.log10_p + math.log10(a.cells)).min() > -3
    assert float(ca.log10_tail(10, 0.0, 60.0)) < -10      # what the same sum would have been worth in noise


@pytest.mark.parametrize("kind", ["carrier", "comb", "pulses", "sweep every ms", "1.023 Mchip/s at random", "carrier without noise"])
def test_what_is_not_a_code_is_not_taken(kind):
    fs, rng = 2.8e6, np.random.default_rng(8)
    t = np.arange(int((0.301 if kind == "carrier without noise" else 0.1) * fs)) / fs
    x = {"carrier": lambda: 100 * np.exp(2j * np.pi * 12345.6 * t), "comb": lambda: 30 * sum(np.exp(2j * np.pi * (1e5 * k * t + rng.random())) for k in range(-9, 10)),
         "pulses": lambda: 100.0 * (np.arange(len(t)) % 280 < 3), "sweep every ms": lambda: 30 * np.exp(2j * np.pi * (-1e6 * (t % 1e-3) + 1e9 * (t % 1e-3) ** 2)),
         "carrier without noise": lambda: 1e4 * np.exp(2j * np.pi * 4321 * t), "1.023 Mchip/s at random": lambda: 10 * np.exp(0.5j * np.pi * rng.integers(0, 4, 200000))[(t * 1.023e6).astype(int)]}[kind]()
    s = s2.search((x + noise_only(len(t), rng) * (kind != "carrier without noise")).astype(np.complex64), fs, looks_ms=(100, 300) if kind == "carrier without noise" else (100,))
    assert not s["found"], (kind, s["best"])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noise_repeated_every_ten_milliseconds_as_loud_as_the_rest(seed):
    """The case the first form of the bound put at 10^-3.8 (0.3 s, 0 dB): half of every block is the same as in the one before."""
    fs, rng = 2.8e6, np.random.default_rng(seed)
    n, m = int(0.32 * fs), int(0.01 * fs)
    x = noise_only(n, rng) + np.tile(noise_only(m, rng), n // m + 1)[:n]
    s = s2.search(x.astype(np.complex64), fs)
    print(f"periodic 10 ms, 0 dB, seed {seed}: best bound 10^{s['best']:.2f}")
    assert s["ms"] == 300 and not s["found"] and s["best"] > -3


@pytest.mark.parametrize("looks", [4, pytest.param(24, marks=pytest.mark.slow)])
def test_looks_of_white_noise_stay_above_their_bound(looks):
    """P(best bound of a look <= 10^-b) <= 10^-b: of 24 looks 2.4 at 10^-1 on average at most."""
    b = np.array([s2.search(noise_only(int(0.1002 * 2.8e6), np.random.default_rng(9000 + k)), 2.8e6, looks_ms=(100,))["best"] for k in range(looks)])
    print("noise looks, best bounds:", np.round(np.sort(b), 2))
    assert b.min() > -3 and (b <= -1).sum() <= 6


def test_a_strong_satellite_is_not_listed_as_others():
    x, _ = under_noise(np.random.default_rng(9), 2.8e6, 0.101, (62, 45), (7, 19), dopplers=(1000.0, -2300.0))
    assert [k["prn"] for k in s2.search(x, 2.8e6)["found"]] == [7, 19]


def test_a_box_there_is_something_else():
    """Under a detector's box the codes count only when they are the box: a carrier with satellites beneath it is no satellite; a repeater far above the noise is."""
    fs = 2.8e6
    x, _ = under_noise(np.random.default_rng(3), fs, 0.05, (50, 49), (5, 6))
    row = lambda y, tid: StageRow(Emission(source=SnippetSource(y, fs, FC), f_lo=FC - 1e6, f_hi=FC + 1e6, track_id=tid), FC, 0.0, len(y))      # noqa: E731
    r = VER.run_rows([x], fs, [row(x, 4)])[0]
    assert not r.verified and "something else" in r.evidence and VER.run_rows([x], fs, [row(x, None)])[0].verified
    y, _ = under_noise(np.random.default_rng(3), fs, 0.05, (78,), (5,))
    assert VER.run_rows([y], fs, [row(y, 4)])[0].verified


# ------------------------------------------------------------------------------------------------ without a box
def write(tmp_path, x):
    p = tmp_path / "look.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    return p


def test_the_pipeline_finds_it_without_a_box(tmp_path):
    fs = 5e6
    x, truth = under_noise(np.random.default_rng(12), fs, 1.9, (44, 43, 42, 41, 42), (2, 12, 21, 25), (131,), 1.2e6)
    src = CaptureIQ(write(tmp_path, x), "cf32_le", fs, FC - 1.2e6)
    got, sp = em.find_emitters(src, [], [], load_library(), None)
    assert sp is None and [e.waveform for e in got] == ["gps_l1_ca"]
    e = got[0]
    assert e.level == Level.CONFIRMED and e.bits >= 24 and e.fc == FC and e.label == "GPS_L1"
    assert set(e.v.measurements["prns"]) == {2, 12, 21, 25} and sum(e.d.fields["words_passed"]) == e.d.n_ok >= 7
    said = repr((e.d.fields, e.v.measurements, e.v.events, e.d.events))
    assert not any(w in said for w in ("lat", "lon", "tow", "week", "ephem", "bits_hex"))
    spec = em.Spectrum(src)
    assert em.explain(spec, got, FC - 1e6, FC + 1e6) is None                    # it explains no box


def test_a_carrier_over_the_satellites_keeps_its_box(tmp_path):
    """The whole file pipeline: a detector's box on a wide interferer at L1 with satellites beneath it. The satellites are a row of the emitter table; the box is not theirs."""
    from nacw.core.tracks import Region
    from nacw.pipeline import cascade
    fs, fc, dur, frame = 5e6, FC - 1.2e6, 0.5, 0.02
    rng = np.random.default_rng(13)
    x, _ = under_noise(rng, fs, dur, (47, 46, 45), (2, 12, 21), (), 1.2e6)
    j = np.fft.fft(noise_only(len(x), rng))
    j[np.abs(np.fft.fftfreq(len(x), 1 / fs)) > 1.0e6] = 0
    x = x + 1.4 * np.fft.ifft(j) * np.exp(2j * np.pi * 1.2e6 * np.arange(len(x)) / fs)
    k = int(dur / frame)
    regs = [Region("scene", FC - 1e6, FC + 1e6, i * frame, frame, i, fs, fc, fs / 1024, frame / 512, frame) for i in range(k)]
    cap = {"regions": regs, "n_frames": k, "data_path": write(tmp_path, x), "dtype": "cf32_le", "rate": fs, "fc": fc, "observed": [(0.0, dur)]}
    _, rows, _, _ = cascade.run_capture("scene", cap, load_library(), 0.10, quiet=True, attempt_decode=True)
    assert [(e.waveform, e.level) for e in cap["emitters"]] == [("gps_l1_ca", Level.VERIFIED)]
    assert set(cap["emitters"][0].v.measurements["prns"]) == {2, 12, 21}
    for r in rows:
        assert r["level"] not in ("verified", "confirmed"), (r["estimate"], r["verified_by"])


def test_not_asked_for_off_its_channel(tmp_path):
    src = CaptureIQ(write(tmp_path, noise_only(200000, np.random.default_rng(1))), "cf32_le", 5e6, FC + 2.4e6)
    assert em.find_emitters(src, [], [], load_library(), None) == ([], None)


def test_too_short_to_read_is_verified():
    x, _ = under_noise(np.random.default_rng(14), 2.8e6, 0.3, (45,), (30,))
    src = Emission(source=SnippetSource(x, 2.8e6, FC), f_lo=FC - 1e6, f_hi=FC + 1e6)
    v = VER.verify(src)
    d = DEM.demod(src, v)
    assert v.verified and not d.ok and d.fields["prns"] == [30] and d.integrity_bits == 0


@pytest.mark.parametrize("cn0", [30, 38, 46])
def test_an_oscillator_that_wanders_costs_no_words_and_no_level(cn0):
    """A free-running receiver's phase drifts by tens of degrees a data bit (seen on public recordings, 2026-12-27): the bits are read all the same, and C/N0 is that of the noise."""
    rng, n = np.random.default_rng(cn0), 4000
    data = tx.words(rng, 8, 0)[: n // 20].astype(np.int8)
    t = np.arange(n) * 1e-3
    phase = 2 * np.pi * (1.5 * np.cos(2 * np.pi * 0.3 * t) + 0.02 * np.sin(2 * np.pi * 3 * t))
    z = np.repeat(1 - 2.0 * data, 20) * np.exp(1j * phase) * math.sqrt(10 ** (cn0 / 10) * 1e-3) + noise_only(n, rng)
    b, at, _, got = ca.bits_of(z)
    assert at == 0 and abs(got - cn0) < 1.0
    assert ca.words_together([(b, 0)])["passed"] >= 5


def test_one_satellite_alone_in_four_seconds():
    x, truth = under_noise(np.random.default_rng(15), 2.8e6, 4.0, (38,), (17,), dopplers=(-3210.0,))
    src = Emission(source=SnippetSource(x, 2.8e6, FC), f_lo=FC - 1e6, f_hi=FC + 1e6)
    v = VER.verify(src)
    d = DEM.demod(src, v)
    assert d.ok and d.integrity_bits >= 24 and d.fields["words_passed"][0] >= 5, d.evidence
    assert abs(d.fields["doppler_hz"][0] + 3210.0) < 2 and abs(d.fields["cn0_dbhz"][0] - 38) < 2.5
