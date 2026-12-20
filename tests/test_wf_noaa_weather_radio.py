"""NOAA Weather Radio: the channel rule, the envelope bound on noise, the digital-FSK vetoes, the WAT measurement, SAME
on NWR (the only way NWR confirms), and what the verifier cannot tell apart.

    python -m pytest -q tests/test_wf_noaa_weather_radio.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import noaa_weather_radio as s2
from nacw.stage3_demod.waveforms import noaa_weather_radio as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms import eas_same_afsk as enc
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, resample_complex
from nacw.synth.waveforms.dmr import fsk4_rrc
from nacw.synth.waveforms.noaa_weather_radio import SYNTH, nwr_audio
from nacw.synth.waveforms.p25_phase1 import P25_RATE, c4fm

FS = 50e3
FC = SYNTH.fc_hz


def _case(x: np.ndarray, fs: float, snr: float, rng, bw: float = 16e3, fc: float = FC, f_off: float | None = None) -> Case:
    if fs != FS:
        x = resample_complex(x, fs, FS)
    f_off = rng.uniform(-1500, 1500) if f_off is None else f_off
    x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / FS)).astype(np.complex64)
    return Case(add_noise(x, FS, bw, snr, rng), FS, fc, bw, {}, snr)


def _run(case: Case):
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


# ------------------------------------------------------------------------------------------ channels and bounds
def test_the_seven_channels():
    from nacw.core.channels import centres_for
    for c in s2.NWR_CHANNELS_HZ:
        assert centres_for(s2.VERIFIER.centre_rule, c + 3e3, 16e3, 5e6) == [c]
    assert centres_for(s2.VERIFIER.centre_rule, 162.30e6, 16e3, 5e6) == []
    assert centres_for(s2.VERIFIER.centre_rule, 162.58e6, 16e3, 5e6) == []


@pytest.mark.parametrize("k,n", [(0, 100), (20, 100), (40, 100), (100, 100), (61, 189)])
def test_binomial_tail_is_exact(k, n):
    exact = stats.binom.logsf(k - 1, n, 0.2) / math.log(10) if k > 0 else 0.0
    assert s2.log10_binom_sf(k, n, 0.2) == pytest.approx(exact, abs=1e-6)


def test_envelope_pairs_on_noise_follow_the_binomial_null():
    """Under white Gaussian noise each pair agrees with probability exactly 0.2 (uniform power ratio): over 300 noise
    records the agreeing fraction averages 0.2 and the bound is never below -4 (it would be with probability 3e-2 at
    most over all records, by the bound itself)."""
    ks, Ks, lows = [], [], 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        fe = s2.front_end(noise_only(int(0.8 * FS), rng), FS)
        K, k = s2.envelope_pairs(fe)
        ks.append(int(k[0]))
        Ks.append(K)
        lows += s2.log10_binom_sf(int(k[0]), K, 0.2) <= -2.0
    frac = sum(ks) / sum(Ks)
    assert frac == pytest.approx(0.2, abs=0.01)
    assert lows <= 9                                   # P(bound <= 1e-2) <= 0.01 per record: expect <= 3, allow 9
    assert min(s2.log10_binom_sf(k, K, 0.2) for k, K in zip(ks, Ks)) > -4.0


def test_noise_never_verifies_and_demod_never_passes():
    for seed in range(20):
        c = Case(noise_only(int(0.8 * 52.5e3), np.random.default_rng(seed)), 52.5e3, FC, 16e3, {}, -math.inf)
        v, d, lvl = _run(c)
        assert not v.verified and lvl < Level.VERIFIED
        assert not s3.DEMODULATOR.demod(emission(c), None).ok


# ------------------------------------------------------------------------------------------ what it tells apart
@pytest.mark.parametrize("snr", [10.0, 15.0, 20.0, 30.0])
def test_continuous_digital_fsk_is_rejected(snr):
    """A continuous carrier of P25 C4FM, DMR 4-FSK, POCSAG 2-FSK at three rates and AFSK-1200 (APRS / MDC) on an NWR
    channel: constant envelope and an in-range deviation, rejected by the symbol-rate line with discrete levels or by
    the constant audio levels."""
    rng = np.random.default_rng(int(snr))
    sym = rng.choice([-3, -1, 1, 3], int(0.8 * 4800))
    sigs = [("p25", c4fm(sym, P25_RATE), P25_RATE), ("dmr", fsk4_rrc(sym, 48000.0), 48000.0)]
    for rate in (512.0, 1200.0, 2400.0):
        b = rng.integers(0, 2, int(0.8 * rate))
        sigs.append((f"pocsag{rate:.0f}", sm.cpm(1.0 - 2.0 * b, rate, 76800.0, 2 * 4.5e3 / rate, None, 2), 76800.0))
    fs = 48000.0
    b = rng.integers(0, 2, int(0.8 * 1200))
    k = np.minimum((np.arange(int(0.8 * fs)) * 1200 / fs).astype(int), len(b) - 1)
    a = np.sin(2 * np.pi * np.cumsum(np.where(b[k] == 1, 1200.0, 2200.0)) / fs)
    sigs.append(("afsk1200", np.exp(2j * np.pi * np.cumsum(3000 * a) / fs).astype(np.complex64), fs))
    for name, x, fs_x in sigs:
        v, d, lvl = _run(_case(x, fs_x, snr, rng, bw=12.5e3))
        assert not v.verified, f"{name} at {snr} dB verified as NWR: {v.evidence}"
        assert "digital" in v.evidence or "levels" in v.evidence, (name, v.evidence)


def test_am_carrier_and_fm_broadcast_slice_are_rejected():
    rng = np.random.default_rng(3)
    dev, _ = nwr_audio(rng, FS, 0.8, "voice")
    am = (1 + 0.8 * dev / np.max(np.abs(dev))).astype(np.complex64)
    v, _, _ = _run(_case(am, FS, 25.0, rng))
    assert not v.verified and "deviation" in v.evidence
    fm = sm.fm_stereo(480e3, 0.8, 15e3, True, False, False, rng=rng)
    v, _, _ = _run(_case(fm, 480e3, 25.0, rng, bw=200e3))
    assert not v.verified and "envelope" in v.evidence


def test_carrier_off_channel_is_not_verified():
    """NWR-like NBFM voice 12.5 kHz off the raster: the cut at the nearest NWR channel holds half of it."""
    rng = np.random.default_rng(4)
    dev, _ = nwr_audio(rng, FS, 0.8, "voice")
    x = np.exp(2j * np.pi * np.cumsum(dev) / FS).astype(np.complex64)
    c = _case(x, FS, 30.0, rng, f_off=12.5e3)
    c.fs = FS
    c.iq = resample_complex(c.iq, FS, 100e3)
    c.fs = 100e3
    v, _, _ = _run(c)
    assert not v.verified


def test_other_nbfm_voice_on_an_nwr_channel_is_verified_floor_only():
    """What the verifier cannot tell apart: any analog NBFM voice on an NWR channel passes every test; the bound is the
    channel-plan floor, never the envelope test's noise number."""
    rng = np.random.default_rng(5)
    dev, _ = nwr_audio(rng, FS, 0.8, "voice")
    v, d, lvl = _run(_case(np.exp(2j * np.pi * np.cumsum(0.6 * dev) / FS).astype(np.complex64), FS, 30.0, rng))
    assert v.verified and v.log10_pfa == s2.LOG10_FLOOR and v.measurements["log10_noise_bound"] < -50
    assert lvl == Level.VERIFIED and not d.ok and d.depth == "D1"


# ------------------------------------------------------------------------------------------ measurements
def test_wat_is_measured_and_never_confirms():
    rng = np.random.default_rng(6)
    for _ in range(4):
        dev, truth = nwr_audio(rng, FS, 0.8, "wat")
        x = np.exp(2j * np.pi * np.cumsum(dev) / FS).astype(np.complex64)
        v, d, lvl = _run(_case(x, FS, 20.0, rng))
        assert v.verified and "WAT" in v.evidence
        assert d.fields["wat_present"] and abs(d.fields["wat_hz"] - truth["wat_hz"]) < 1.0
        assert d.fields["wat_in_rule"] and d.fields["wat_duration_s"] >= 0.7
        assert d.fields["wat_deviation_hz"] == pytest.approx(truth["deviation_hz"], rel=0.1)
        assert not d.ok and lvl == Level.VERIFIED and d.payload == Payload.CLEAR and d.variant == "WAT"


def test_voice_measurements_and_no_audio_kept():
    rng = np.random.default_rng(7)
    c = SYNTH.case(rng, 25.0, f_off_hz=700.0)
    v, d, lvl = _run(c)
    assert v.verified and abs(v.measurements["carrier_offset_hz"] - 700) < 60
    assert 3000 <= v.measurements["deviation_p999_hz"] <= 6000
    for val in d.fields.values():                     # identify, do not intercept: nothing audio-sized is returned
        assert not isinstance(val, np.ndarray) and not (isinstance(val, (list, tuple)) and len(val) > 64)


def test_batched_search_matches_one_by_one():
    rng = np.random.default_rng(8)
    cases = [SYNTH.case(rng, snr) for snr in (5.0, 12.0, 25.0)]
    n = min(len(c.iq) for c in cases)
    X = np.stack([c.iq[:n] for c in cases])
    r = s2.search(s2.front_end(X, FS))
    for i, c in enumerate(cases):
        one = s2.search(s2.front_end(c.iq[:n], FS))
        assert s2.decide(r, i)[0] == s2.decide(one, 0)[0]
        assert r["k"][i] == one["k"][0] and r["log10_env"][i] == pytest.approx(one["log10_env"][0])


# ------------------------------------------------------------------------------------------ SAME on NWR
def _nwr_same(rng, snr: float, header: str, eom: bool = True, attention: str = "wat"):
    a, ev = enc.transmission(rng, FS, header, copies=3, eom=eom, attention=attention, lead_s=0.3)
    x = enc.nbfm(a, FS, rng.uniform(4000, 5000))
    return _case(x, FS, snr, rng), ev


@pytest.mark.parametrize("snr", [10.0, 20.0])
def test_same_on_nwr_confirms_with_the_header_fields(snr):
    rng = np.random.default_rng(int(snr) + 20)
    header, truth = enc.random_header(rng)
    c, ev = _nwr_same(rng, snr, header)
    v, d, lvl = _run(c)
    assert v.verified and lvl == Level.CONFIRMED and d.ok and not d.weak
    assert d.fields["same_header"] == header and d.fields["sender"] == truth["sender"]
    assert d.fields["locations"] == truth["locations"] and d.fields["event"] == truth["event"]
    assert d.fields["same_copies"] == 3 and d.fields["same_eom_bursts"] == 3 and d.fields["wat_present"]
    n = 8 * (len(header) - 4)
    assert d.integrity_bits == pytest.approx(s3.same.GRAMMAR_ANY_BITS + 2 * n - 0.0, abs=0.5)
    assert d.depth == "D3" and d.payload == Payload.CLEAR and d.variant == "SAME"


def test_one_header_copy_confirms_on_grammar_and_an_eom_window_only_verifies():
    rng = np.random.default_rng(30)
    header, _ = enc.random_header(rng, n_loc=1)
    c, ev = _nwr_same(rng, 20.0, header)
    hdr = [e for e in ev if e[0] == "header"][1]
    i0, i1 = int((hdr[1] - 0.05) * FS), int((hdr[2] + 0.05) * FS)
    one = Case(c.iq[i0:i1], FS, FC, 16e3, {}, 20.0)
    v, d, lvl = _run(one)
    assert lvl == Level.CONFIRMED and d.fields["same_copies"] == 1
    assert d.integrity_bits == pytest.approx(s3.same.GRAMMAR_ANY_BITS, abs=0.01) and d.fields["same_repetition_bits"] == 0
    eoms = [e for e in ev if e[0] == "eom"]
    i0, i1 = int((eoms[0][1] - 0.2) * FS), int((eoms[1][2] + 0.1) * FS)
    win = Case(c.iq[i0:i1], FS, FC, 16e3, {}, 20.0)
    v, d, lvl = _run(win)
    assert v.verified and "SAME sync" in v.evidence and d.fields["same_eom_bursts"] == 2
    assert not d.ok and lvl == Level.VERIFIED


def test_same_header_on_a_non_nwr_signature_does_not_make_nwr_ok():
    """SAME on an AM carrier at an NWR channel: the NWR demodulator listens to the discriminator only and needs the NWR
    signature; nothing passes."""
    rng = np.random.default_rng(31)
    header, _ = enc.random_header(rng)
    a, _ = enc.transmission(rng, FS, header, copies=3)
    c = _case(enc.am(a, 0.8), FS, 25.0, rng)
    v, d, lvl = _run(c)
    assert not v.verified and not s3.DEMODULATOR.demod(emission(c), None).ok


# ------------------------------------------------------------------------------------------ real captures (`-m data`)
def _look(rel: str, max_samples: int | None = None):
    import json
    from pathlib import Path

    from nacw.core.capture import CaptureIQ
    from tests._helpers import ood_roots
    for root in ood_roots():
        d = Path(root) / rel
        if d.is_dir():
            meta = json.load(open(next(d.glob("*.sigmf-meta"))))
            g = meta["global"]
            kw = {} if max_samples is None else {"max_samples": max_samples}
            return CaptureIQ(next(d.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"],
                             meta["captures"][0]["core:frequency"], **kw)
    pytest.skip(f"{rel} not found")


def _channel(cap, ch):
    from nacw.core.types import Emission
    em = Emission(source=cap, f_lo=ch - 8e3, f_hi=ch + 8e3)
    v = s2.VERIFIER.verify(em)
    return v, s3.DEMODULATOR.demod(em, v if v.verified else None)


@pytest.mark.data
def test_real_x410_vhf_look_verifies_the_162400_station():
    """X410, 2026-11-16, 4-496 MHz at 491.52 MSps: the 162.400 MHz NWR station at about 8 dB CNR (band power 8.8 dB
    over the floor) verifies; the other six channels hold noise only and do not. No WAT and no SAME in the second."""
    cap = _look("x410_491_2026-11-16/x410_atsc_tv_vhf_high_4.24-495.76MHz_c250M_r491p52M_g40_ch0", int(491.52e6))
    for ch in s2.NWR_CHANNELS_HZ:
        v, d = _channel(cap, ch)
        assert v.verified == (ch == 162.400e6), (ch, v.evidence)
        if v.verified:
            assert v.log10_pfa == s2.LOG10_FLOOR and v.measurements["log10_noise_bound"] < -6
            assert not d.ok and d.depth == "D1" and not d.fields["wat_present"] and d.fields["same_sync_bursts"] == 0


@pytest.mark.data
def test_real_n320_nwr_look_holds_no_verifiable_station():
    """N320 NWR look, 2026-11-10 (162.49 MHz, 5 MSps): every channel's envelope pairs agree at the noise rate."""
    cap = _look("lut_sweep_2026-11-10/n320_noaa_weather_radio_159.99-164.99MHz_c162p49M_r5M_g60_ch1")
    for ch in s2.NWR_CHANNELS_HZ:
        v, d = _channel(cap, ch)
        assert not v.verified and not d.ok
        assert v.measurements["envelope_agree"] < 0.3 * v.measurements["envelope_pairs"]
