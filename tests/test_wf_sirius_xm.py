"""Satellite radio (2320-2345 MHz), both ids: the plan and its numerologies against one another, both systems of both ids through the stages at several rates and offsets, what must
not verify, and the stored recording, where the repeaters are on air."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core import registry, sdars
from nacw.core.capture import SnippetSource
from nacw.core.library import load_library
from nacw.core.types import Emission, Level
from nacw.synth.waveforms import sirius_xm as sat, sirius_xm_terrestrial as ter
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, resample_complex
from tests._stages import foreign_case, run_stages

SYNTHS = {"Sirius terrestrial": ter.SYNTH, "XM terrestrial": ter.XM_SYNTH, "Sirius satellite": sat.SYNTH, "XM satellite": sat.XM_SYNTH}
LOOK = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/n320_sirius_xm_2316.88-2348.12MHz_c2332p5M_r31p25M_g60_ch0")


# ================================================================================ the plan
def test_the_sources_agree_with_one_another():
    s, x = sdars.SIRIUS_T, sdars.XM_T
    assert s.period / s.rate == pytest.approx(1 / (1275 * 2.878676471), rel=1e-7)              # US 9,036,720's frame rate gives US 8,260,192's symbol time
    assert s.rate / s.period * 1024 == pytest.approx(sdars.SIRIUS_S.symbol_rate_hz, rel=1e-7)     # one multicarrier symbol a frame of the satellites
    assert s.lag / s.rate == pytest.approx(250.0e-6, abs=0.01e-6) and s.part / s.rate == pytest.approx(22.45e-6, abs=0.02e-6)
    assert x.period / x.rate == pytest.approx(310.368e-6, abs=1e-9) and x.part / x.rate == pytest.approx(53.512e-6, abs=0.05e-6) and x.insert / x.rate == pytest.approx(61.538e-6, abs=5e-9)
    assert x.cycle / x.rate == pytest.approx(7.2e-3)
    assert 205 * sdars.XM_S.period / sdars.XM_S.rate == pytest.approx(0.432, abs=2e-4)               # 205 preambles in a master frame of 432 ms


def test_the_channels_lie_in_their_halves_and_do_not_overlap():
    plan = sorted(((c, f) for c, f in sdars.TERRESTRIAL + sdars.SATELLITE), key=lambda t: t[0])
    edges = [(c - 0.5 * f.band_hz, c + 0.5 * f.band_hz) for c, f in plan]
    assert edges[0][0] > 2320e6 and edges[-1][1] < 2345e6 and len(plan) == 9
    assert all(a[1] < b[0] + 0.36e6 for a, b in zip(edges, edges[1:]))                          # (the Sirius carriers' roll-off reaches under its repeaters' band)
    assert all((c < 2332.5e6) == f.name.startswith("Sirius") for c, f in plan)
    rec = {e["id"]: e for e in load_library()["entries"]}
    assert {c for c, _ in sdars.TERRESTRIAL} <= set(rec["sirius_xm_repeater"]["channel_centers_hz"])
    assert rec["sirius_xm_repeater"]["waveforms"] == ["sirius_xm_terrestrial"] and rec["sirius_xm"]["waveforms"] == ["sirius_xm", "sirius_xm_terrestrial"]


def test_a_box_names_its_channels():
    v, box = registry.verifier("sirius_xm_terrestrial"), lambda lo, hi: Emission(source=None, f_lo=lo * 1e6, f_hi=hi * 1e6)      # noqa: E731
    assert v.centres(box(2324.2, 2328.3)) == [2326.25e6]
    assert sorted(v.centres(box(2336.2, 2341.3))) == [2337.49e6, 2340.02e6]
    assert v.centres(box(2338.9, 2341.2)) == [2340.02e6] and v.centres(box(2337.0, 2338.2)) == [2337.49e6]
    assert v.centres(box(2350.5, 2359.5)) == [] and v.centres(box(2305.5, 2314.5)) == [] and v.centres(box(2325.0, 2325.2)) == []
    assert len(registry.verifier("sirius_xm").centres(box(2320.0, 2345.0))) == 6


# ================================================================================ the transmitters through both stages
@pytest.mark.parametrize("name", SYNTHS)
@pytest.mark.parametrize("snr", (10.0, 0.0))
def test_round_trip_stops_at_verified(name, snr):
    s = SYNTHS[name]
    c = s.case(np.random.default_rng(1), snr)
    v, d, lvl, _ = run_stages(s.waveform_id, c)
    assert lvl == Level.VERIFIED and v.log10_pfa < -10 and v.measurements["system"] == name, v.evidence
    assert not d.ok and d.integrity_bits == 0 and s.check(c.truth, d) and set(d.fields) <= {"fc_hz", "channel_mhz", "system", "carrier_offset_hz", "snr_db"}
    lag_s = sdars.formats_at(s.fc_hz, registry.verifier(s.waveform_id).plan)[0]
    turn = lag_s.rate / lag_s.lag                                                              # the offset is known modulo one carrier (one frame)
    assert abs((d.fields["carrier_offset_hz"] - c.truth["f_off_hz"] + turn / 2) % turn - turn / 2) < 0.03 * turn
    assert abs(d.fields["snr_db"] - snr) < (3.5 if s.waveform_id == "sirius_xm" else 2.0)            # (the symbols beside the word reach into its ends: read low)
    e, = v.events
    assert e.window and e.fc == pytest.approx(s.fc_hz) and e.f_hi - e.f_lo == pytest.approx(lag_s.band_hz)


@pytest.mark.parametrize("name", SYNTHS)
@pytest.mark.parametrize("fs,off", ((12.5e6, 2.1e6), (31.25e6, -9.0e6), (61.44e6, 20.0e6)))
def test_rates_and_places_off_the_centre(name, fs, off):
    """The channel somewhere in a wider look: cut by the library's own channeliser."""
    s = SYNTHS[name]
    rng = np.random.default_rng(2)
    x, _ = s.frames(rng)
    x = resample_complex(x[: int(0.12 * s.fs)], s.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * off / fs * np.arange(len(x))), fs, s.bw_hz, 6.0, rng)
    v = registry.verifier(s.waveform_id).verify(Emission(source=SnippetSource(x, fs, s.fc_hz - off), f_lo=s.fc_hz - 0.5 * s.bw_hz, f_hi=s.fc_hz + 0.5 * s.bw_hz))
    assert v.verified and v.measurements["system"] == name, v.evidence


def test_both_ensembles_of_one_box():
    rng = np.random.default_rng(3)
    fs, n = 12.5e6, int(0.1 * 12.5e6)
    x = np.zeros(n, np.complex64)
    for fc in (2337.49e6, 2340.02e6):
        y = resample_complex(ter.XM_SYNTH.frames(rng)[0][: int(0.11 * ter.XM_SYNTH.fs)], ter.XM_SYNTH.fs, fs)[:n]
        x += y * np.exp(2j * np.pi * (fc - 2338e6) / fs * np.arange(n)).astype(np.complex64)
    em = Emission(source=SnippetSource(add_noise(x, fs, 5e6, 10.0, rng), fs, 2338e6), f_lo=2336.2e6, f_hi=2341.3e6)
    v = registry.verifier("sirius_xm_terrestrial").verify(em)
    assert v.verified and [c["fc_hz"] for c in v.measurements["channels"]] == [2337.49e6, 2340.02e6] and len(v.events) == 2


# ================================================================================ what must not verify
def test_the_bound_on_noise():
    """64 rows of noise a numerology: the bound is a probability (no row far below 1 / rows), and it is not idle (some reach below 1)."""
    rng, least = np.random.default_rng(4), []
    for f in (sdars.SIRIUS_T, sdars.XM_T, sdars.SIRIUS_S, sdars.XM_S):
        for _ in range(8):
            x = noise_only(8 * int(0.056 * 6e6), rng).reshape(8, -1)
            least += [r["log10_p"] for r in sdars.search(x, 6e6, f)]
            if f.symbol_rate_hz:
                least += [r["log10_p"] for r in sdars.line(x, 6e6, f)]
    least = np.array(least)
    for p in (-1.0, -2.0):
        assert np.mean(least <= p) <= 1.5 * 10 ** p + 2 / len(least), (p, np.mean(least <= p))
    assert least.min() > -4.0


@pytest.mark.parametrize("name", SYNTHS)
def test_not_each_other(name):
    """Each signal on each other channel of the plan, 20 dB: the numerologies are told apart, and a satellite is no repeater."""
    s, rng = SYNTHS[name], np.random.default_rng(5)
    c = s.case(rng, 20.0)
    for wid in ("sirius_xm_terrestrial", "sirius_xm"):
        v = registry.verifier(wid)
        for fc, f in {f.name: (fc, f) for fc, f in v.plan}.values():
            if f.name == name:
                continue
            iq = resample_complex(c.iq, c.fs, 8.4e6)
            r = v.verify_iq(iq, 8.4e6, fc)
            assert not r.verified, (name, "at", f.name, r.evidence)


NEIGHBOURS = ("lte_downlink", "nr_fr1_dl", "atsc3_tv", "wifi_ofdm_80211ag", "wifi_he_80211ax", "lte_ul", "nr_ul")


@pytest.mark.parametrize("wid", ("sirius_xm_terrestrial", "sirius_xm"))
@pytest.mark.parametrize("source", NEIGHBOURS)
def test_neighbours_are_not_taken(wid, source):
    s0 = [s for s in SYNTHS.values() if s.waveform_id == wid]
    for k, s in enumerate(s0):
        c = foreign_case(wid, source, np.random.default_rng(10 + k), 25.0)
        n = int(0.12 * c.fs)
        v = registry.verifier(wid).verify(emission(Case(c.iq[:n], c.fs, s.fc_hz, s.bw_hz, {}, 25.0)))
        assert v.attempted and not v.verified, v.evidence


@pytest.mark.parametrize("target", ("lte_downlink", "nr_fr1_dl", "atsc3_tv", "wifi_ofdm_80211ag"))
@pytest.mark.parametrize("name", [n for n in SYNTHS if n != "Sirius satellite"])
def test_neighbours_do_not_take_it(target, name):
    s, t = SYNTHS[name], registry.synth(target)
    c = s.case(np.random.default_rng(20), 25.0)
    v = registry.verifier(target)
    fs = max(c.fs, 1.05 * v.bandwidth_hz * v.oversample)
    iq = resample_complex(c.iq[: int(max(0.06, 1.3 * v.min_duration_s) * c.fs)], c.fs, fs)
    r = v.verify(emission(Case(iq, fs, t.fc_hz, t.bw_hz, {}, 25.0)))
    assert not r.verified and not registry.demodulator(target).demod(emission(Case(iq, fs, t.fc_hz, t.bw_hz, {}, 25.0)), None).ok, r.evidence


def test_a_short_cut_is_said_to_be_short():
    s = ter.SYNTH
    c = s.case(np.random.default_rng(0), 20.0)
    v = registry.verifier(s.waveform_id).verify(emission(Case(c.iq[: int(0.01 * c.fs)], c.fs, s.fc_hz, s.bw_hz)))
    assert not v.attempted and "needs" in v.evidence
    assert sdars.search(c.iq[None, : int(3e-3 * c.fs)], c.fs, sdars.SIRIUS_T)[0]["log10_p"] == 0.0


# ================================================================================ on air
@pytest.mark.skipif(not LOOK.is_dir(), reason="the stored look is not on this machine")
def test_the_repeaters_of_the_stored_look():
    """0.25 s of the 31.25 MSps look centred on 2332.5 MHz: all three repeater signals, one receiver clock; not one of them at the other system's numerology."""
    fs, fc = 31.25e6, 2332.5e6
    raw = np.fromfile(next(LOOK.glob("*.sigmf-data")), dtype="<i2", count=2 * int(0.25 * fs)).astype(np.float32).view(np.complex64)
    src, v = SnippetSource(raw, fs, fc), registry.verifier("sirius_xm_terrestrial")
    off = []
    for c, f in v.plan:
        r = v.verify(Emission(source=src, f_lo=c - 0.5 * f.band_hz, f_hi=c + 0.5 * f.band_hz))
        assert r.verified and r.log10_pfa < -50 and r.measurements["system"] == f.name, r.evidence
        off.append(r.measurements["cfo_hz"] / c * 1e6)
        iq, rate, _ = src.extract(c, v.bandwidth_hz, v.oversample)[:3]
        other = next(g for g in (sdars.SIRIUS_T, sdars.XM_T) if g != f)
        assert sdars.search(iq[None], rate, other)[0]["log10_p"] > -2
    assert np.ptp(off) < 0.1 and math.fabs(np.mean(off)) < 1.0                                   # ppm: one clock error for the three


def test_the_fixed_channels_are_searched_without_a_box():
    """File mode asks every channel of the plan a capture covers, detector boxes or none: a repeater 6 dB below the noise is placed on its published channel, and every channel is paid for."""
    from nacw.pipeline import emitters as em
    rng, fs = np.random.default_rng(6), 12.5e6
    x = resample_complex(ter.SYNTH.frames(rng)[0][: int(0.1 * ter.SYNTH.fs)], ter.SYNTH.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * -0.95e6 / fs * np.arange(len(x))), fs, 4e6, -6.0, rng)
    src = SnippetSource(x, fs, 2327.2e6)
    (e,), sp = em.find_emitters(src, [], [], load_library(), None)
    assert sp is None and (e.waveform, e.fc, e.level, e.source, e.entry["id"]) == ("sirius_xm_terrestrial", 2326.25e6, Level.VERIFIED, em.HOW_PLAN, "sirius_xm_repeater")
    assert e.f_hi - e.f_lo == pytest.approx(1003 * 4000.067, rel=1e-5) and e.tried == 3                # 2322.293, 2326.25 and 2330.207 MHz lie whole in the capture
    assert e.log10_pfa == pytest.approx(e.v.log10_pfa + math.log10(3))
    assert em.find_emitters(SnippetSource(x, fs, 2427.2e6), [], [], load_library(), None) == ([], None)
