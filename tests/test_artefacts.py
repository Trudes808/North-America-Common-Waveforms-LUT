"""The receiver's own lines and the licensed-band guess (phase 11A: pipeline.artefacts, pipeline.leftovers): what they name, and
above all what they must not."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import artefacts as af
from nacw.pipeline import leftovers as lo
from nacw.pipeline import receiver_profile as rp
from nacw.pipeline.boxes import HOW_OWN, BoxLabel

FS, SECONDS = 20e6, 0.25
CLOCK = 952.32e6                     # 31 x 30.72 MHz: the X410's clock tree, on no grid of the N320
BIN, ROW, FRAME = FS / 1024, 25e-6, 0.0125


@pytest.fixture(scope="module")
def library():
    return load_library()


def noise(n, seed=1):
    r = np.random.default_rng(seed)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) * np.sqrt(0.5)).astype(np.complex64)


def tone(f, fc, amp, n, t0=0.0, t1=SECONDS):
    t = np.arange(n) / FS
    return (amp * np.exp(2j * np.pi * (f - fc) * t) * ((t >= t0) & (t < t1))).astype(np.complex64)


def recording(tmp_path, x, fc, hw="USRP X410, RX ch0"):
    p = tmp_path / "look.sigmf-data"
    x.astype(np.complex64).tofile(p)
    (tmp_path / "look.sigmf-meta").write_text(json.dumps({"global": {"core:sample_rate": FS, "core:datatype": "cf32_le", "core:hw": hw}}))
    return CaptureIQ(p, "cf32_le", FS, fc)


def box(f, w, t0, dur, fc, **kw):
    return BoxLabel(Region("look", f - w / 2, f + w / 2, t0, dur, int(t0 // FRAME), FS, fc, BIN, ROW, FRAME), 0, 0, **kw)


def run(iq, boxes, library):
    by = {0: list(boxes)}
    n = af.label_open(by, iq, library, profile="none")
    return by[0], n


def test_a_clock_line_is_a_best_guess_of_unknown_source_and_never_more(tmp_path, library):
    fc, n = 948e6, int(FS * SECONDS)
    iq = recording(tmp_path, noise(n) + tone(CLOCK, fc, 0.1, n), fc)
    out, (n_art, n_band, _) = run(iq, [box(CLOCK, 0.2e6, 0.05 + 0.0125 * k, 0.002, fc) for k in range(6)], library)
    assert (n_art, n_band) == (6, 0)
    for b in out:
        assert b.label == "~clock_interference" and b.level == Level.CANDIDATE and b.waveform == "" and b.how == af.HOW_CLOCK
        assert "30.72 MHz clock tree x 31" in b.evidence and "source unknown" in b.evidence


@pytest.mark.parametrize("case", ["off the grid", "modulated", "a burst on top", "another radio", "no radio", "too wide", "labelled"])
def test_what_is_not_a_clock_line_stays_as_it_was(tmp_path, library, case):
    fc, n = 948e6, int(FS * SECONDS)
    x, f, w, hw, kw = noise(n), CLOCK, 0.2e6, "USRP X410", {}
    if case == "off the grid":
        f = CLOCK + 37e3
        x += tone(f, fc, 0.1, n)
    elif case == "modulated":                    # a 4800 Bd FSK carrier exactly on the clock's frequency (a trunking channel)
        dev = np.repeat(np.random.default_rng(3).choice([-1800.0, -600.0, 600.0, 1800.0], n // 4166 + 1), 4166)[:n]
        x += (0.1 * np.exp(2j * np.pi * (np.cumsum(dev) / FS + (f - fc) * np.arange(n) / FS))).astype(np.complex64)
    elif case == "a burst on top":               # the line is there, and in the box 30 times its power of something else
        x += tone(f, fc, 0.1, n)
        a, b = int(0.05 * FS), int(0.052 * FS)
        x[a:b] += np.convolve(noise(b - a, 5), np.sinc(np.arange(-200, 201) / 100.0) / 100.0, "same")[: b - a] * 5 * np.exp(
            2j * np.pi * (f - fc) * np.arange(b - a) / FS).astype(np.complex64)
    else:
        x += tone(f, fc, 0.1, n)
        hw = {"another radio": "USRP N320", "no radio": "a receiver"}.get(case, hw)
        w = 18e6 if case == "too wide" else w
        kw = dict(label="LMR_800MHz_trunked", level=Level.CONFIRMED, how=HOW_OWN) if case == "labelled" else {}
    before = box(f if w < 1e6 else fc, w, 0.05, 0.002, fc, **kw)
    out, (n_art, n_band, _) = run(recording(tmp_path, x, fc, hw), [before], library)
    assert n_art == n_band == 0 and out == [before]


def test_centre_leakage_that_flickers(tmp_path, library):
    """The deaf look of phase 10W: the leakage at the tuned frequency comes and goes, and was a guess at an ISM 900 device."""
    fc, n = 920.76e6, int(FS * SECONDS)
    x = noise(n)
    for k in range(10):
        x += tone(fc + 200.0, fc, 0.2, n, 0.02 * k, 0.02 * k + 0.004)
    iq = recording(tmp_path, x, fc, "")                                       # known of every radio
    out, (n_art, _, _) = run(iq, [box(fc, 3 * BIN, 0.02 * k, 0.004, fc) for k in range(1, 6)] + [box(fc + 1e6, 3 * BIN, 0.02, 0.004, fc)], library)
    assert n_art == 5 and all(b.label == "~DC_spur_LO_leakage" and b.level == Level.CANDIDATE for b in out[:5])
    assert out[5].label == "signal"


def lines(fs):
    return [af.Line(f, 20.0, 300.0) for f in sorted(fs)]


def test_combs_and_spread_spectrum_clocks_are_told_from_channel_rasters():
    rng = np.random.default_rng(7)
    c = af.fit_comb(lines([831.782e6 + 1.0034e6 * k for k in range(30)] + list(rng.uniform(820e6, 870e6, 20))), 120.0)
    assert c is not None and c[0] == pytest.approx(1.0034e6, abs=100) and 28 <= len(c[2]) <= 34
    s = af.fit_spread_clocks(lines([865.0e6 + 33.145e3 * k for k in range(0, 60, 2)] + list(rng.uniform(864.5e6, 867.5e6, 6))), 120.0)
    assert s and s[0][2] == pytest.approx(33.145e3, rel=2e-3) and len(s[0][3]) >= 28
    # no comb and no clock: random lines; trunking channels on 12.5 and 25 kHz; stations on 200 kHz; 15 and 30 kHz subcarriers
    assert af.fit_comb(lines(rng.uniform(820e6, 870e6, 60)), 120.0) is None
    for fs in (rng.uniform(860e6, 864e6, 60), 851.0e6 + 25e3 * rng.choice(160, 40, False), 851.0e6 + 12.5e3 * rng.choice(320, 40, False),
               88.1e6 + 200e3 * np.arange(20), 751e6 + 15e3 * rng.choice(260, 80, False), 3500e6 + 30e3 * rng.choice(130, 60, False)):
        assert af.fit_spread_clocks(lines(fs), 120.0) == [], fs[:3]


def test_grids_rarely_catch_a_random_line(library):
    """The grids name what lies on them by a few parts in 10^6; a line put anywhere is caught seldom."""
    rng = np.random.default_rng(11)
    for radio in ("n320", "x410"):
        g = af.Grids(library, radio)
        f = rng.uniform(400e6, 6e9, 20000)
        assert np.mean([bool(g.name(x, 500.0)) for x in f]) < 0.03


def test_the_sites_clocks_are_for_the_sites_radios_only(library):
    assert af.Grids(library, "n320").name(937.5e6, 100.0) and af.Grids(library, "n320", "3459703").name(937.5e6, 100.0)
    for g in (af.Grids(library, "n320", "1234567"), af.Grids(library, "n310"), af.Grids(library, "")):
        assert g.grids == [] and g.name(937.5e6, 100.0) == ""


def test_a_clock_is_known_by_its_harmonics_in_one_look(library):
    """Without a word about the radio: seven harmonics of a 24.0003 MHz clock among other lines; stations and random lines are no clock."""
    from types import SimpleNamespace
    rng = np.random.default_rng(4)
    ls = lines([24.0003e6 * k for k in range(75, 83) if k != 77] + list(rng.uniform(1.8e9, 2.0e9, 40)))
    av = SimpleNamespace(df=400.0, fc=1.9e9 + 137e3, rate=200e6)
    af.name_lines(ls, av, af.Grids(library, ""), 2e5)
    named = [x for x in ls if x.kind]
    assert len(named) == 7 and all(x.kind == "clock" and "24.0003 MHz clock (7 harmonics" in x.name for x in named)
    assert not any(rp.fit_clocks(rng.uniform(4e8, 6e9, n)) for n in (5, 20, 60, 150) for _ in range(12))
    stations = 1e5 * (881 + 2 * rng.choice(100, 45, False)) + rng.normal(0, 150.0, 45)
    pilots = 470.309441e6 + 6e6 * np.arange(23)
    assert rp.fit_clocks(stations) == [] and rp.fit_clocks(pilots) == []


def test_thousands_of_lines_do_not_stop_the_search_for_clocks(tmp_path, library):
    """Noise that repeats every 0.1 ms at 5.7 GHz shows thousands of steady lines; the search among all of them took more than 8 minutes, in the live loop too (phase 19L).
    The strongest CLOCK_MAX_LINES are looked at, and a clock among them is still found."""
    import time
    from nacw.core.capture import CaptureIQ
    rng = np.random.default_rng(3)
    fs, n = 50e6, int(0.1 * 50e6)
    b = (rng.standard_normal(5000) + 1j * rng.standard_normal(5000)).astype(np.complex64)
    p = tmp_path / "x.sigmf-data"
    (np.tile(b, n // 5000) + 0.3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64).tofile(p)
    av = af.Average(CaptureIQ(p, "cf32_le", fs, 5.7e9 + 137e3, backend="numpy"))
    ls = af.find_lines(av)
    assert len([x for x in ls if x.narrow]) > 2 * rp.CLOCK_MAX_LINES
    t = time.perf_counter()
    af.name_lines(ls, av, af.Grids(library, ""), 49e3)
    assert time.perf_counter() - t < 20.0                          # 2 s on a free machine
    f = np.concatenate([5.65e9 + rng.uniform(0, 1e8, 4000), 24.0003e6 * np.arange(100, 160)])
    c = rp.fit_clocks(f, strength=np.r_[np.zeros(4000), np.full(60, 20.0)])
    assert [round(x["spacing_hz"], -1) for x in c] == [24000300.0] and c[0]["lines"] >= 60


def test_a_line_past_the_usable_band_is_read_where_it_folded_from(library):
    g = af.Grids(library, "x410")
    assert g.name(1741.5487e6, 938.0) == "" and "156.25 MHz Ethernet clock x 8" in g.folded(1741.5487e6, 938.0, 1500e6, 491.52e6)
    assert g.folded(1650.1e6, 938.0, 1500e6, 491.52e6) == ""                  # inside the usable band nothing folds
    assert g.folded(1741.9e6, 938.0, 1500e6, 491.52e6) == ""                  # nor does what is on no grid there
    assert af.Grids(library, "n320").folded(1741.5487e6, 938.0, 1500e6, 491.52e6) == ""


# ------------------------------------------------------------------------------------------------ the licensed band
def ofdm(n, scs, w, seed=2):
    """An OFDM signal of `scs` subcarriers over w Hz with a 7 % cyclic prefix, unit power, at FS."""
    rng = np.random.default_rng(seed)
    N = int(FS / scs)
    out = []
    while sum(map(len, out)) < n:
        X = np.zeros(N, complex)
        k = np.arange(-int(w / scs / 2), int(w / scs / 2))
        X[k] = rng.choice([1, -1, 1j, -1j], len(k))
        y = np.fft.ifft(X)
        out.append(np.concatenate([y[-N * 7 // 100:], y]))
    y = np.concatenate(out)[:n]
    return (y / np.sqrt(np.mean(np.abs(y) ** 2))).astype(np.complex64)


def licensed(tmp_path, library, fc, amp=0.8, w=8e6, dur=0.001, steady=False, box_w=None):
    n = int(FS * SECONDS)
    x = noise(n)
    a, b = (0, n) if steady else (int(0.05 * FS), int((0.05 + dur) * FS))
    x[a:b] += amp * ofdm(b - a, 30e3, w)
    return run(recording(tmp_path, x, fc), [box(fc, box_w or w, 0.05, dur, fc)], library)


def test_a_burst_in_a_band_of_one_service_is_a_best_guess(tmp_path, library):
    out, (n_art, n_band, _) = licensed(tmp_path, library, 3800.3e6)
    assert (n_art, n_band) == (0, 1)
    assert out[0].label == "~cellular_TDD_C-band" and out[0].level == Level.CANDIDATE and out[0].how == lo.HOW_BAND and out[0].waveform == ""
    assert "30 kHz subcarriers" in out[0].evidence and out[0].confidence == lo.HIGH


@pytest.mark.parametrize("fc,kw", [(3800.3e6, {"amp": 0.0}), (3800.3e6, {"steady": True}), (3500.3e6, {"amp": 0.0}), (3500.3e6, {"steady": True}),
                                   (2437.3e6, {}), (3300.3e6, {}), (98.3e6, {}), (5210.3e6, {})],
                         ids=["noise", "steady", "noise at 3.5 GHz", "steady at 3.5 GHz", "a shared band", "no record", "a continuous service", "wifi"])
def test_no_guess_without_a_burst_or_an_exclusive_band(tmp_path, library, fc, kw):
    out, (_, n_band, _) = licensed(tmp_path, library, fc, **kw)
    assert n_band == 0 and out[0].label == "signal"


def test_a_burst_where_cellular_and_radar_share_is_unknown_pulses(tmp_path, library, monkeypatch):
    """3450-3550 MHz (phase 14N): from the band and from being a burst alone, whatever the burst is: nothing else is measured on it."""
    def never(*a, **k):
        raise AssertionError("the band's record measures no cyclic prefix")
    monkeypatch.setattr(lo, "prefix_sigma", never)
    monkeypatch.setattr(CaptureIQ, "extract", never)
    for kw in ({}, {"w": 1e6, "dur": 100e-6, "amp": 3.0}, {"w": 0.4e6, "dur": 4e-3, "amp": 0.5}):          # slots of OFDM, a pulse, a long narrow pulse
        out, (n_art, n_band, _) = licensed(tmp_path, library, 3500.3e6, **kw)
        b = out[0]
        assert (n_art, n_band) == (0, 1) and b.label == "~pulses_3.45GHz_cellular_or_radar" and b.level == Level.CANDIDATE and b.confidence == lo.LOW
        assert b.how == lo.HOW_SHARED and b.waveform == "" and b.entry == "pulses_3450" and "unknown pulses" in b.evidence
        assert "potentially cellular or radar" in b.evidence and "subcarrier" not in b.evidence and "licensed" not in b.evidence


def test_a_line_in_the_shared_band_keeps_its_name(tmp_path, library):
    fc, n = 3500.3e6, int(FS * SECONDS)
    for f, want in ((114 * 30.72e6, "~clock_interference"), (fc, "~DC_spur_LO_leakage")):
        out, (n_art, n_band, _) = run(recording(tmp_path, noise(n) + tone(f, fc, 0.1, n), fc), [box(f, 0.2e6, 0.05, 0.002, fc)], library)
        assert (n_art, n_band) == (1, 0) and out[0].label == want


def test_a_box_no_carrier_fills_is_not_the_service(library):
    e = next(x for x in library["entries"] if x["id"] == "cbrs_3550")
    m = {"on_db": 6.0, "snr_db": 8.0, "obw_hz": 100e6}
    assert not lo.guess(e, m, 120e6, 0.001) and lo.guess(e, {**m, "obw_hz": 15e6}, 20e6, 0.001)
    assert not lo.guess(e, {**m, "obw_hz": 15e6}, 20e6, 0.021)               # a whole frame is no TDD burst


def test_the_prefix_test_knows_its_numerology_and_noise():
    y = ofdm(int(0.002 * FS), 30e3, 10e6) + noise(int(0.002 * FS))
    assert lo.prefix_sigma(y, FS, 30e3) > 10 and lo.prefix_sigma(y, FS, 15e3) < lo.PREFIX_SIGMA
    assert max(lo.prefix_sigma(noise(40000, s), FS, 30e3) for s in range(200)) < lo.PREFIX_SIGMA


def test_a_guess_at_the_centre_gives_way_only_to_a_line(tmp_path, library):
    """Stage 1's guess about a narrowband emission the radio is tuned to stays; the same guess on the leakage does not."""
    fc, n = 853.1e6, int(FS * SECONDS)
    dev = np.repeat(np.random.default_rng(3).choice([-1800.0, -600.0, 600.0, 1800.0], n // 4166 + 1), 4166)[:n]
    fsk = (0.1 * np.exp(2j * np.pi * np.cumsum(dev) / FS)).astype(np.complex64)
    guess = dict(label="~LMR_800MHz_trunked", level=Level.CANDIDATE, entry="lmr_800_trunked", how="track estimate")
    # the third: leakage so weak that it holds a tenth of a 1 ms box's power (a deaf port of the N320: 136 boxes read "ISM 900 device")
    for x, dur, want in ((fsk, 0.0125, "~LMR_800MHz_trunked"), (tone(fc, fc, 0.1, n), 0.0125, "~DC_spur_LO_leakage"),
                         (tone(fc, fc, 0.03, n), 0.001, "~DC_spur_LO_leakage")):
        out, _ = run(recording(tmp_path, noise(n) + x, fc, ""), [box(fc, 6 * BIN, 0.05, dur, fc, **guess)], library)
        assert out[0].label == want and out[0].level == Level.CANDIDATE


def test_packets_that_cross_a_line_stay_its_contents(tmp_path, library):
    """A box on a clock line that holds a confirmed packet: the line's when the line holds its power, with the packet listed; open when not."""
    fc, n = 948e6, int(FS * SECONDS)
    x = noise(n) + tone(CLOCK, fc, 0.1, n)
    a, b = int(0.055 * FS), int(0.0554 * FS)
    burst = np.convolve(noise(b - a, 5), np.sinc(np.arange(-200, 201) / 20.0) / 20.0, "same")[: b - a] * np.exp(2j * np.pi * (CLOCK - fc) * np.arange(b - a) / FS)
    held = [("bluetooth_classic", Level.CONFIRMED, 1)]
    for amp, dur, want in ((0.2, 0.0125, "~clock_interference"), (6.0, 0.0008, "signal")):
        y = x.copy()
        y[a:b] += (amp * burst).astype(np.complex64)
        out, _ = run(recording(tmp_path, y, fc), [box(CLOCK, 0.3e6, 0.055 - 0.2 * dur, dur, fc, how="contains", contains=list(held))], library)
        assert out[0].label == want and out[0].contains == held


def test_two_lines_do_not_explain_a_box_of_a_whole_channel(tmp_path, library):
    """A 6 MHz box (307 columns) with one clock line in it is not the line's, however strong the line."""
    fc, n = 948e6, int(FS * SECONDS)
    iq = recording(tmp_path, noise(n) + tone(CLOCK, fc, 1.0, n), fc)
    out, (n_art, _, _) = run(iq, [box(CLOCK, 6e6, 0.05, 0.0125, fc), box(CLOCK, 20 * BIN, 0.05, 0.0125, fc)], library)
    assert n_art == 1 and [b.label for b in out] == ["signal", "~clock_interference"]


def test_no_licensed_guess_where_the_radio_folds(tmp_path, library, monkeypatch):
    """1742 MHz in the X410's look at 1500 MHz is +242 MHz from the centre: what is there may come from 1250 MHz, not from a phone."""
    n = int(FS * SECONDS)
    x = noise(n)
    a, b = int(0.05 * FS), int(0.051 * FS)
    x[a:b] += 0.8 * ofdm(b - a, 15e3, 5e6)
    iq = recording(tmp_path, x, 1742e6)
    assert run(iq, [box(1742e6, 5e6, 0.05, 0.001, 1742e6)], library)[1][1] == 1
    wide = dict(library, entries=[dict(e, usable_hz={"x410": 1e3}) if e["id"] == "receiver_clock_line" else e for e in library["entries"]])
    out, (_, n_band, _) = run(iq, [box(1742.1e6, 5e6, 0.05, 0.001, 1742e6)], wide)
    assert n_band == 0 and out[0].label == "signal"


# ------------------------------------------------------------------------------------------------ phase 12G
def test_a_short_burst_on_the_tuned_frequency_is_not_the_leakage(tmp_path, library):
    """The X410's 2.4 GHz look: open boxes of 0.1 ms and 3.8 MHz at 2450 MHz read as leakage because the average had some there."""
    fc, n = 2450e6, int(FS * SECONDS)
    x = noise(n) + tone(fc, fc, 0.05, n)
    a, b = int(0.05 * FS), int(0.0501 * FS)
    x[a:b] += 4 * noise(b - a, 9)
    out, (n_art, _, _) = run(recording(tmp_path, x, fc, ""), [box(fc, 3.8e6, 0.05, 1e-4, fc), box(fc, 6 * BIN, 0.1, 0.001, fc)], library)
    assert [b.label for b in out] == ["signal", "~DC_spur_LO_leakage"] and n_art == 1


@pytest.mark.parametrize("case", ["fills the recording", "a burst over the leakage", "a keyed carrier", "a symmetric carrier that fills the recording"])
def test_an_emission_on_the_tuned_frequency_is_not_the_leakage(tmp_path, library, case):
    """x410_recordings, tuned to 915 MHz: a keyed carrier's own spectrum has steady lines, one of them within 2 kHz of the tuned frequency, and its box, which fills the
    recording, read as leakage (9 of 9 surrogate meters). The leakage in the same places keeps its name."""
    fc, n = 915e6, int(FS * SECONDS)
    r = np.random.default_rng(3)
    dev = np.repeat(np.tile(r.permutation([-1.0, 1.0] * 16), n // 12800 + 1), 400)[:n] * 12.5e3       # one word of 32 symbols again and again, 50 kBd: a line every 1.6 kHz
    keyed = (0.3 * np.exp(2j * np.pi * np.cumsum(dev) / FS)).astype(np.complex64)
    leak = tone(fc, fc, 0.03, n)
    if case == "a symmetric carrier that fills the recording":
        f = np.fft.fftfreq(n, 1 / FS)
        cusp = np.sqrt(1 + (0.8e6 / np.maximum(np.abs(f), 2e4)) ** 1.5 * 2)
        x, b = np.fft.ifft(np.fft.fft(noise(n, 3)) * cusp).astype(np.complex64), [box(fc, 3e6, 0.0, SECONDS, fc)]
    elif case == "fills the recording":
        x, b = noise(n) + keyed, [box(fc, 6 * BIN, 0.0, SECONDS, fc)]
    elif case == "a keyed carrier":                                            # the composed scene's FM without speech at 5250 MHz; the same at the recording's start: the receiver settling
        x, b = noise(n) + leak + tone(fc, fc, 1.0, n, 0.05, 0.07) + tone(fc, fc, 1.0, n, 0.0, 0.01), [box(fc, 3 * BIN, 0.05, 0.02, fc), box(fc, 3 * BIN, 0.0, 0.01, fc)]
    else:
        gate = np.zeros(n, np.float32)
        gate[int(0.05 * FS): int(0.0503 * FS)] = 1
        x, b = noise(n) + leak + keyed * gate, [box(fc, 6 * BIN, 0.05, 0.0003, fc), box(fc, 6 * BIN, 0.1, 0.004, fc)]
    out, _ = run(recording(tmp_path, x, fc, ""), b, library)
    assert [o.label for o in out] == ["signal", "~DC_spur_LO_leakage"][:len(b)]
    if case == "fills the recording":                                          # the leakage itself, in a box that fills the recording
        out, _ = run(recording(tmp_path, noise(n) + leak, fc, ""), b, library)
        assert out[0].label == "~DC_spur_LO_leakage"


@pytest.mark.parametrize("case", ["noise", "a weak burst", "a weak steady carrier", "a continuous service", "verified", "radar pulses"])
def test_a_guess_on_nothing_but_noise_is_withdrawn(tmp_path, library, case):
    """A deaf port: 40 of 131 boxes of receiver noise read "ISM 900 device". A burst 3 dB over the noise in its box, or a carrier that stands in
    the average, keeps the guess; so does what is no burst's record, and what a stage verified."""
    fc, f, n = 920.76e6, 922.3e6, int(FS * SECONDS)
    x = noise(n)
    band = lambda k, seed: (np.convolve(noise(k, seed), np.sinc(np.arange(-400, 401) / 200.0) / 200.0, "same") * np.exp(  # noqa: E731  100 kHz, unit noise density
        2j * np.pi * (f - fc) * np.arange(k) / FS)).astype(np.complex64)
    if case == "a weak burst":
        a, b = int(0.05 * FS), int(0.052 * FS)
        x[a:b] += band(b - a, 5)
    elif case == "a weak steady carrier":
        x += 0.5 * band(n, 6)
    kw = dict(label="~ISM_900MHz_device", level=Level.CANDIDATE, entry="ism_900_generic", how="track estimate")
    if case == "a continuous service":
        kw.update(label="~FM_broadcast", entry="fm_broadcast")
    if case == "radar pulses":                   # 1 us, 20 dB over the noise, one in the box: its mean power moves by 0.2 dB
        for k in range(200):
            a = int((0.0012 * k + 0.0003) * FS)
            x[a: a + 20] += 10 * np.exp(2j * np.pi * (f - fc) * np.arange(20) / FS).astype(np.complex64)
        kw.update(label="~L-band_radar_ATC", entry="l_band_radar")
    if case == "verified":
        kw.update(level=Level.VERIFIED, how=HOW_OWN)
    before = box(f, 1e5, 0.05, 0.002, fc, **kw)
    out, _ = run(recording(tmp_path, x, fc, ""), [before], library)
    if case == "noise":
        assert (out[0].label, out[0].level, out[0].how, out[0].entry, out[0].evidence) == ("signal", Level.DETECTED, "none", "", af.NOISE)
    else:
        assert out == [before]


def test_a_track_follows_its_boxes_to_noise():
    from types import SimpleNamespace

    from nacw.core.types import Classification
    from nacw.pipeline.cascade import follow_noise
    gone = BoxLabel(None, 0, 0, evidence=af.NOISE)
    kept = BoxLabel(None, 0, 1, label="~ISM_900MHz_device", level=Level.CANDIDATE, how="track estimate")
    for boxes, level, changed in (([gone, gone], Level.CANDIDATE, True), ([gone, kept], Level.CANDIDATE, False), ([gone], Level.VERIFIED, False), ([], Level.CANDIDATE, False)):
        row = {"estimate": "~ISM_900MHz_device", "level": level.name.lower(), "entry": "ism_900_generic", "_track": SimpleNamespace(forced_label="", ),
               "_class": Classification(label="ISM_900MHz_device", entry_id="ism_900_generic", level=level, confidence=0.9)}
        assert follow_noise(row, boxes) == changed
        assert (row["estimate"], row["level"], row["_class"].label) == (("signal", "detected", "signal") if changed else
                                                                       ("~ISM_900MHz_device", level.name.lower(), "ISM_900MHz_device"))


def test_the_oscillators_phase_noise_is_known_by_its_shape(tmp_path, library):
    """An X310's deaf port: a cusp about the tuned frequency; 29 of 64 boxes on it read "ISM 900 device". An emission beside the centre is on one
    side only, and a carrier the radio is tuned to is flat."""
    fc, n = 922.7e6, int(FS * SECONDS)
    f = np.fft.fftfreq(n, 1 / FS)
    cusp = np.sqrt(1 + (0.8e6 / np.maximum(np.abs(f), 2e4)) ** 1.5 * 2)
    shaped = lambda g, seed: np.fft.ifft(np.fft.fft(noise(n, seed)) * g).astype(np.complex64)  # noqa: E731
    guess = dict(label="~ISM_900MHz_device", level=Level.CANDIDATE, entry="ism_900_generic", how="track estimate")
    boxes = lambda: [box(fc - 0.7e6, 2e5, 0.05, 0.002, fc, **guess), box(fc, 3e6, 0.1, 0.0125, fc), box(fc + 1.0e6, 2e5, 0.05, 0.002, fc)]  # noqa: E731
    out, _ = run(recording(tmp_path, shaped(cusp, 3), fc, ""), boxes(), library)
    assert [b.label for b in out] == ["~DC_spur_LO_leakage"] * 3 and all("phase-noise skirt" in b.evidence for b in out)
    x = shaped(cusp, 3)                                                        # a burst on both sides, as a Wi-Fi frame on the tuned channel is
    a, b = int(0.05 * FS), int(0.052 * FS)
    x[a:b] *= 3
    out, _ = run(recording(tmp_path, x, fc, ""), boxes()[:1], library)
    assert out[0].label == "~ISM_900MHz_device"
    one_sided = np.where(np.abs(f + 0.7e6) < 0.15e6, 6.0, 1.0)                  # a real emission at the first box
    flat = np.where(np.abs(f) < 2.5e6, 4.0, 1.0)                              # a 5 MHz carrier the radio is tuned to
    for g, first in ((one_sided, "~ISM_900MHz_device"), (flat, "signal")):        # inside the carrier nothing of a narrow burst is there
        out, (n_art, _, _) = run(recording(tmp_path, shaped(g, 4), fc, ""), boxes(), library)
        assert n_art == 0 and [b.label for b in out] == [first, "signal", "signal"]
