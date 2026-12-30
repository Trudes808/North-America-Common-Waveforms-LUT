"""The second look of lmr_analog_nbfm: squelch signalling below 300 Hz in a transmission nobody speaks in. A DCS word verifies it, a CTCSS tone is reported and raises the best guess. What it finds, what it needs, what it refuses, and what it cannot
tell. Test transmitter: synth/waveforms/lmr_analog_nbfm.squelch_only."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import nbfm, subaudible as sa
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import lmr_analog_nbfm as s2
from nacw.synth.waveforms import lmr_analog_nbfm as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, resample_complex

V, D = registry.verifier("lmr_analog_nbfm"), registry.demodulator("lmr_analog_nbfm")
FS, FC = 50e3, 462.5625e6


def sent(rng, dur, kind, snr, fs=FS, **k):
    return add_noise(tx.squelch_only(rng, fs, dur, kind, **k), fs, 12.5e3, snr, rng)


def fm(rng, f, snr=20.0):
    return add_noise(np.exp(1j * (2 * np.pi * np.cumsum(f) / FS + rng.uniform(0, 6.28))).astype(np.complex64), FS, 12.5e3, snr, rng)


def through(iq, fs, fc=FC):
    em = emission(Case(iq, fs, fc, 12.5e3))
    v = V.verify(em)
    d = D.demod(em, v) if v.verified else None
    return v, d, ladder(0.5, v, d)[0]


@pytest.mark.parametrize("tone", [t for t in sa.TONES if t != 179.9])
def test_every_tone(tone):
    """0.8 s, 15 dB, the encoder up to 0.3 % off: named right, reported as what speaks for the record, and not verified."""
    rng = np.random.default_rng(int(10 * tone))
    v, d, level = through(sent(rng, 0.8, "ctcss", 15.0, tone_hz=tone, sub_dev=float(rng.uniform(300, 750)), ppm=float(rng.uniform(-3000, 3000))), FS)
    assert not v.verified and level == Level.CANDIDATE and not v.events and v.log10_pfa is None and d is None
    m = v.measurements
    assert m["ctcss_hz"] == tone and m["supports"]["name"] == "ctcss_tone" and f"CTCSS {tone:.1f} Hz" in v.evidence, v.evidence


@pytest.mark.parametrize("word", sorted(tx.WORDS))
@pytest.mark.parametrize("inverted", (False, True))
def test_a_code_word_of_either_polarity(word, inverted):
    rng = np.random.default_rng(int(word) + inverted)
    v, d, level = through(sent(rng, 0.8, "dcs", 15.0, word=tx.WORDS[word], inverted=inverted, ppm=float(rng.uniform(-2500, 2500)), turn_off=False), FS)
    assert v.verified and v.measurements["by"] == "dcs" and level == Level.VERIFIED, v.evidence
    f = d.fields
    assert f["dcs"] and f["ctcss_hz"] is None and not f["dcs_turn_off"] and not d.ok and d.integrity_bits == 0
    assert 6 <= f["sub_audible"]["dcs_net_bits"] <= 9.2                        # one word, however often it comes back: far from the 24 that confirm


def test_no_result_names_the_code():
    """The number of a code is not in any field, measurement, evidence or event."""
    x = sent(np.random.default_rng(1), 1.0, "dcs", 20.0, word=tx.WORDS["754"])
    v, d, _ = through(x, FS)
    held = repr((v.measurements, v.evidence, v.events, v.search, d.fields, d.evidence, d.events))
    assert v.verified and all(w not in held for w in ("754", tx.WORDS["754"], tx.WORDS["754"][::-1]))
    assert not any("code" in k for k in (*d.fields, *d.fields["sub_audible"], *D.open_fields))


def test_the_turn_off_code():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        v, d, _ = through(sent(rng, 1.0, "dcs", 15.0, turn_off=True, lead_s=0.05), FS)
        assert v.verified and d.fields["dcs_turn_off"]
        v, d, _ = through(sent(rng, 1.0, "dcs", 15.0, lead_s=0.05), FS)
        assert v.verified and not d.fields["dcs_turn_off"]
    t = np.arange(int(FS)) / FS                                                    # and by itself it is neither tone nor code
    assert not V.verify_iq(fm(rng, 500 * np.sign(np.sin(2 * np.pi * 134.4 * t))), FS, FC).verified


def test_under_speech():
    """The same over soft speech, whichever way it verifies: the tone or the word is reported."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        kind = ("ctcss", "dcs")[seed % 2]
        v, d, _ = through(sent(rng, 1.0, kind, 20.0, sub_dev=300.0, voice_dev=2000.0), FS)
        assert v.verified or kind == "ctcss", v.evidence
        assert (d.fields["ctcss_hz"] == 100.0 if kind == "ctcss" else d.fields["dcs"]) if v.verified else v.measurements["ctcss_hz"] == 100.0


def test_what_it_needs():
    """min_duration_s of each: a tone five pieces of 140 ms, a code three words of 171 ms; the stored looks of 20 to 30 ms and a second look there say nothing."""
    assert 10 ** sa.log10_tone(5, 5) * s2.WAYS <= 1e-4 < 10 ** sa.log10_tone(4, 4) * s2.WAYS
    rng = np.random.default_rng(0)
    for dur, tone, code in ((0.55, False, False), (0.62, False, True), (0.76, True, True)):
        assert ("supports" in V.verify_iq(sent(rng, dur, "ctcss", 15.0), FS, FC).measurements) == tone and V.verify_iq(sent(rng, dur, "dcs", 15.0), FS, FC).verified == code, dur
    v = V.verify(emission(Case(sent(rng, 0.03, "dcs", 30.0), FS, FC, 12.5e3)))
    assert not v.attempted and "needs" in v.evidence


@pytest.mark.parametrize("snr,least", [(5.0, 18), (8.0, 19), (12.0, 19)])
def test_most_verify(snr, least):
    for kind in ("ctcss", "dcs"):
        vs = [V.verify_iq(sent(np.random.default_rng(s), 1.0, kind, snr, sub_dev=600.0), FS, FC) for s in range(20)]
        assert sum(v.verified if kind == "dcs" else "supports" in v.measurements for v in vs) >= least and not (kind == "ctcss" and any(v.verified for v in vs))


@pytest.mark.parametrize("fs,off", [(10e6 / 8, 310e3), (50e6 / 32, -520e3), (61.44e6 / 64, 201e3), (100e6 / 64, 404e3)])
def test_other_rates_off_the_centre(fs, off):
    """A channel far off the centre of a decimated wideband stream (typical master clocks), through the channelizer of the stages."""
    for kind in ("ctcss", "dcs"):
        rng = np.random.default_rng(3)
        x = resample_complex(tx.squelch_only(rng, FS, 1.0, kind, tone_hz=123.0), FS, fs)
        x = add_noise(x * np.exp(2j * np.pi * off * np.arange(len(x)) / fs), fs, 12.5e3, 15.0, rng, 1.0)
        from nacw.core.capture import SnippetSource
        from nacw.core.types import Emission
        em = Emission(source=SnippetSource(x.astype(np.complex64), fs, FC), f_lo=FC + off - 6e3, f_hi=FC + off + 6e3)
        v = V.verify(em)
        if kind == "ctcss":
            assert not v.verified and v.measurements["ctcss_hz"] == 123.0 and abs(v.measurements["carrier_offset_hz"]) < 60, v.evidence
            continue
        assert v.verified and v.measurements["by"] == kind, (kind, v.evidence)
        e = v.events[0]
        assert abs(0.5 * (e.f_lo + e.f_hi) - FC - off) < 60 and e.t1 - e.t0 > 0.95


# ------------------------------------------------------------------------------------------ what it refuses
def drift(rng, t):
    k = int(rng.integers(3))
    return [rng.uniform(-1500, 1500) * t, rng.uniform(100, 1000) * np.sin(2 * np.pi * rng.uniform(0.3, 20) * t), np.cumsum(rng.standard_normal(len(t))) * rng.uniform(1, 12)][k]


def hum(rng, t):
    f = sum(rng.uniform(0.1, 1) * np.sin(2 * np.pi * 60 * k * (1 + rng.uniform(-4e-4, 4e-4)) * t + rng.uniform(0, 6)) for k in (1, 2, 3, 4))
    return rng.uniform(100, 900) * f


def one_line_of_hum(rng, t):
    return rng.uniform(150, 1000) * np.sin(2 * np.pi * 60 * int(rng.integers(1, 5)) * (1 + rng.uniform(-4e-4, 4e-4)) * t)


@pytest.mark.parametrize("source", (lambda rng, t: 0 * t, drift, hum, one_line_of_hum), ids=("carrier", "drift", "hum", "one line of hum"))
def test_carriers_without_signalling(source):
    t = np.arange(int(FS)) / FS
    for seed in range(40):
        rng = np.random.default_rng(seed)
        v = V.verify_iq(fm(rng, source(rng, t), float(rng.choice([8, 12, 20, 30]))), FS, FC)
        assert not v.verified, v.evidence


def tdma(rng, n, period_s=0.06, fixed=0.6):
    """4-FSK at 4800 sym/s whose frames of 60 ms (or 80 ms) repeat most of their symbols, as an idle repeater's do: a comb of lines at the frame rate below 300 Hz."""
    m = int(round(4800 * period_s))
    lead, k = rng.integers(0, 4, m), int(n / FS / period_s) + 2
    s = np.where(np.arange(m) < fixed * m, lead, rng.integers(0, 4, (k, m))).ravel()
    y = np.convolve(np.repeat(1296.0 * (s - 1.5), 2), [0.25, 0.5, 0.25], mode="same")
    return np.interp(np.arange(n) / FS * 9600, np.arange(len(y)), y)


@pytest.mark.parametrize("period_s", (0.03, 0.04, 0.06, 0.08))
def test_the_frame_rates_of_digital_voice(period_s):
    """Seen on air: an idle TDMA carrier has lines within 0.3 % of 100.0, 199.5 and 233.6 Hz, as strong and as steady as a tone."""
    read = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        v = V.verify_iq(fm(rng, tdma(rng, int(FS), period_s, float(rng.uniform(0.3, 1.0)))), FS, FC)
        assert not v.verified, v.evidence
        read += "CTCSS" in v.evidence
    assert period_s in (0.03, 0.04) or read >= 1                                    # (the source is hard enough: a tone was read)


def test_words_that_are_none():
    """All zeros, all ones, and words with a valid check but no listed code (0 0 0 with its fixed bits) do not pass; words drawn at random pass about as rarely as dcs_net_bits says."""
    words = sa._words()
    assert len(words) == 104 * 23 and all((1 << 23) - 1 - w in words for w in words)          # inverted, every listed word is another listed one: no polarity to report
    assert 0 not in words and (1 << 23) - 1 not in words
    zero_code = "".join(map(str, sa.dcs_word(0)))
    rng = np.random.default_rng(0)
    for w in ("0" * 23, "1" * 23, zero_code):
        v = V.verify_iq(sent(rng, 1.0, "dcs", 20.0, word=w[::-1]), FS, FC)
        assert not v.verified, v.evidence
    draws = rng.integers(0, 1 << 23, 400_000)
    assert abs(np.isin(draws, np.array(sorted(words))).mean() / (len(words) / 2 ** 23) - 1) < 0.25


def slow(rng, bits, rate, fl, n):
    """NRZ of `bits`, again and again, below 260 Hz: the sub-audible signal as _code gets it."""
    t = np.arange(8 * n) / (8 * fl)
    x = np.where(bits[np.floor((t + rng.uniform(0, 1)) * rate).astype(int) % len(bits)] > 0, 500.0, -500.0)
    h = np.sinc(2 * 260 / (8 * fl) * (np.arange(161) - 80)) * np.hamming(161)
    return np.convolve(x, h / h.sum(), mode="same")[::8] + 20 * rng.standard_normal(n)


def test_slow_senders_that_are_none():
    """What the DCS bound is worth against structure (measured on 30,000 of each; here 400). Data that does not repeat never fits; a wave of one period never reads as a listed word, at any phase and
    duty; a frame that repeats at any rate fits after 171.1 ms in under 1 of 50; and one word at the right period is one chance in 3,500, which alone would not verify."""
    words, fl, n = sa._words(), 1344.0, 1344
    for k in range(1, 12):                                                          # the waves with a whole number of periods in 23 bits
        for dc in np.linspace(-0.9, 0.9, 19):
            b = np.sin(2 * np.pi * (k * (np.arange(23) + 0.5) / 23 + np.arange(0, 1, 1 / 92)[:, None])) > dc
            assert not {int(v) for v in b @ (1 << np.arange(22, -1, -1))} & set(words)
    fits = {"data": 0, "own rate": 0, "134.4": 0}
    for seed in range(400):
        rng = np.random.default_rng(seed)
        frame = rng.integers(0, 2, int(rng.integers(4, 65)))
        for name, x in (("data", slow(rng, rng.integers(0, 2, 2000), 134.4, fl, n)), ("own rate", slow(rng, frame, rng.uniform(50, 300), fl, n)), ("134.4", slow(rng, frame, 134.4, fl, n))):
            q = sa._code(x, fl)
            fits[name] += q["dcs_fit"] >= sa.DCS_FIT
            assert not q["dcs"], name
    assert fits["data"] == 0 and fits["own rate"] <= 8 and fits["134.4"] <= 16
    word, lock = len(words) / 2 ** 23, 0.0153
    assert word * s2.WAYS > 1e-4 > 10 ** s2.FLOOR_DCS >= word * lock * s2.WAYS


def test_repeats_and_keyings_of_one_word_count_once():
    long, short = (V.verify_iq(sent(np.random.default_rng(0), d, "dcs", 20.0), FS, FC) for d in (3.0, 0.8))
    assert long.log10_pfa == short.log10_pfa == s2.FLOOR_DCS
    twice = np.concatenate([sent(np.random.default_rng(0), 0.8, "dcs", 20.0, lead_s=0.1)] * 2)
    v = V.verify_iq(twice, FS, FC)
    assert v.measurements["transmissions"] == 2 and v.log10_pfa >= s2.FLOOR_DCS


def test_the_place_of_the_strongest_line_without_a_tone():
    """P_DENSE: in carriers with noise, speech or drift the strongest line of a piece lies at any one listed tone no more often than the bound charges; and no transmission holds 3 of 4 pieces."""
    t = np.arange(int(FS)) / FS
    for name, src in (("noise", None), ("speech", "v"), ("drift", drift)):
        near, n = np.zeros(len(sa.TONES)), 0
        for seed in range(150):
            rng = np.random.default_rng(seed)
            f = 0 * t if src is None else drift(rng, t) if src is drift else None
            x = fm(rng, f, 15.0) if f is not None else add_noise(tx.nbfm_voice(rng, FS, 1.0, 2500.0), FS, 12.5e3, 15.0, rng)
            a = nbfm.nbfm_rows(x[None], FS)
            r = sa.subaudible(a)
            assert all(q.get("tone_pieces", 0) < 0.75 * q.get("pieces", 1) for q in r if q), (name, r)
            k = int(round(a.fa / 1500))
            y = np.asarray(a.audio)[:, : a.audio.shape[1] // k * k].reshape(len(a), -1, k).mean(axis=2).astype(np.float32)
            for hz, _, _ in sa._pieces(y, a.fa / k, [(int((p + 0.02) * a.fa / k), int((q - 0.02) * a.fa / k)) for p, q in zip(a.t0, a.t1)]):
                near += [(np.abs(hz - f0) <= sa.SEG_HZ + sa.TONE_TOL * f0).sum() for f0 in sa.TONES]
                n += len(hz)
        q = near / n
        charged = np.array([sa.P_DENSE * 2 * (sa.SEG_HZ + sa.TONE_TOL * f0) / 202 for f0 in sa.TONES])
        assert (q <= charged + 3 * np.sqrt(charged * (1 - charged) / n)).all(), (name, q / charged)


def test_why_a_tone_does_not_verify():
    """Another steady line within half a percent of a listed tone IS a tone to it: two of five lines anywhere in the band are reported as one, and none verifies."""
    t = np.arange(int(FS)) / FS
    k = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        v = V.verify_iq(fm(rng, rng.uniform(300, 1000) * np.sin(2 * np.pi * rng.uniform(60, 260) * t)), FS, FC)
        k += "supports" in v.measurements
        assert not v.verified, v.evidence
    assert 0.2 <= k / 60 <= 0.55


def test_the_bound_counts():
    """More pieces or words lower it, misses and trials raise it."""
    assert sa.log10_tone(7, 7) < sa.log10_tone(6, 6) < sa.log10_tone(6, 7) < 0 and sa.log10_tone(2, 2) == 0
    assert sa.log10_code(92, 0, 30) < sa.log10_code(69, 0, 30) < sa.log10_code(69, 4, 30) and math.isclose(sa.log10_code(92, 0, 300) - sa.log10_code(92, 0, 30), 1.0)


# ------------------------------------------------------------------------------------------ the neighbours, both ways
@pytest.mark.parametrize("other", ("noaa_weather_radio", "air_band_voice", "p25_phase1", "dmr", "nxdn", "mdc1200", "aprs_ax25_1200", "ysf_c4fm", "dstar", "pocsag", "flex"))
def test_the_neighbours_do_not_take_it(other):
    w = registry.verifier(other)
    fc = registry.synth(other).fc_hz
    for kind in ("ctcss", "dcs"):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            fs = max(FS, 1.05 * w.bandwidth_hz * w.oversample)
            x = resample_complex(tx.squelch_only(rng, FS, max(1.0, 1.3 * w.min_duration_s), kind, tone_hz=float(rng.choice(sa.TONES))), FS, fs)
            v = w.verify(emission(Case(add_noise(x, fs, 12.5e3, 20.0, rng, 1.0), fs, fc, 12.5e3)))
            assert not v.verified, v.evidence


@pytest.mark.parametrize("other", ("air_band_voice", "p25_phase1", "p25_phase1_lsm", "dmr", "nxdn", "aprs_ax25_1200", "ysf_c4fm", "dstar", "pocsag", "flex"))
def test_it_does_not_take_the_neighbours(other):
    s = registry.synth(other)
    for seed in range(8):
        rng = np.random.default_rng(200 + seed)
        parts = []
        while sum(map(len, parts)) < 1.2 * s.fs:
            parts.append(s.case(rng, 25.0).iq)
        v = V.verify_iq(resample_complex(np.concatenate(parts)[: int(1.2 * s.fs)], s.fs, FS), FS, FC)
        assert not v.verified, v.evidence


def test_a_weather_channel_stays_the_weather_radio_s():
    v = V.verify_iq(sent(np.random.default_rng(0), 1.0, "ctcss", 20.0), FS, 162.55e6)
    assert not v.verified and "weather" in v.evidence


def test_rows_equal_each_row_alone():
    from nacw.core.types import StageRow
    X = [sent(np.random.default_rng(s), 1.0 if s % 3 else 0.8, ("ctcss", "dcs", "none")[s % 3], 15.0) for s in range(6)]
    rows = [StageRow(None, FC, 0.0, len(x)) for x in X]
    for x, r in zip(X, V.verify_rows(X, FS, rows)):
        one = V.verify_iq(x, FS, FC)
        assert (one.verified, one.evidence, one.measurements) == (r.verified, r.evidence, r.measurements) and one.log10_pfa == r.log10_pfa


@pytest.mark.gpu
def test_the_device_gives_the_same():
    cp = pytest.importorskip("cupy")
    for s in range(6):
        x = sent(np.random.default_rng(s), 1.0, ("ctcss", "dcs", "none")[s % 3], 15.0)
        h, g = V.verify_iq(x, FS, FC), V.verify_iq(cp.asarray(x), FS, FC)
        assert h.verified == g.verified and h.measurements["by"] == g.measurements["by"] and h.log10_pfa == g.log10_pfa


@pytest.mark.parametrize("fc,channels,label", [(459.7e6, (462.5625e6, 462.6125e6, 462.7e6), "FRS_GMRS"), (144.2e6, (146.94e6, 147.12e6, 145.23e6), "Amateur_2m")])
def test_file_mode_names_the_transmission(fc, channels, label, tmp_path, monkeypatch):
    """A look of 10 MSps with three keyed carriers nobody speaks into: the one with a code is verified; the one with a tone stays a candidate, the tone among its verified fields and its confidence
    above the bare carrier's."""
    import csv

    from nacw.cli import main
    from tools import wave3c_scene
    kinds = iter(("ctcss", "dcs", "none"))
    monkeypatch.setattr(wave3c_scene, "clean", lambda w, mode, seconds, rng: (tx.squelch_only(rng, FS, seconds - 0.1, next(kinds), tone_hz=123.0, lead_s=0.05), FS, 12.5e3))
    wave3c_scene.build(tmp_path / "x", 10e6, fc, 1.0, 18.0, scene=[("lmr_analog_nbfm", c, None) for c in channels], name="squelch")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    rows = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    for c, level in zip(channels, ("candidate", "verified", "candidate")):
        here = [r for r in rows if abs(0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])) - c) < 10e3]
        assert here and {r["level"] for r in here} == {level}, (c, here)
        assert level == "candidate" or all(r["waveform"] == "lmr_analog_nbfm" and label in r["label"] and "analog_FM" in r["label"] for r in here)
    tracks = list(csv.DictReader(open(tmp_path / "r" / "lut_regions.csv")))
    tone, bare = (next(r for r in tracks if abs(float(r["fc_hz"]) - c) < 10e3) for c in (channels[0], channels[2]))
    assert "CTCSS 123.0 Hz" in tone["evidence"] and "CTCSS" not in bare["evidence"]
    assert ("ctcss_tone" in tone["verified"]) == ("|" not in tone["estimate"]) and "ctcss_tone" not in bare["verified"]      # (at 462 MHz two records tie: the tone speaks for both)


def test_a_tone_raises_the_best_guess():
    """The look-up's own formula, one more field that agrees; the level stays, a second search of the same track does not count it twice, another waveform's record gets nothing."""
    from types import SimpleNamespace

    from nacw.core.types import Classification
    from nacw.pipeline.cascade import _supported
    v = V.verify_iq(sent(np.random.default_rng(0), 1.0, "ctcss", 20.0), FS, FC)
    for names, up in ((["lmr_analog_nbfm"], True), (["dmr"], False)):
        best = SimpleNamespace(entry={"waveforms": names, "descriptor": {"modulation": ["fm"], "deviation_hz": {"peak_max": 6e3}}}, verified=[], conf=0.6)
        cl = Classification(verify=[v], level=Level.CANDIDATE, confidence=0.6)
        _supported(best, cl)
        first = best.conf
        _supported(best, cl)
        assert best.conf == first and (0.6 < first < 0.9) == up and cl.level == Level.CANDIDATE and cl.confidence == first and len(best.verified) == up