"""Galileo E1 open service (galileo_e1_os): the document's codes and its worked example of the page coding, acquisition at several rates and tunings, GPS on the same carrier both ways, what repeats
or stands in lines, the pages judged together, and the search without a box."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ, SnippetSource
from nacw.core.dsp import ca_code as ca
from nacw.core.dsp import galileo_code as ga
from nacw.core.library import load_library
from nacw.core.types import Emission, Level, StageRow
from nacw.pipeline import emitters as em
from nacw.stage2_verify.waveforms import galileo_e1_os as s2
from nacw.stage2_verify.waveforms import gps_l1_ca as gps
from nacw.synth.waveforms import galileo_e1_os as tx
from nacw.synth.waveforms import gps_l1_ca as gps_tx
from nacw.synth.waveforms._base import noise_only

FC = 1575.42e6
VER, DEM = s2.VERIFIER, registry.demodulator("galileo_e1_os")
FS = 4.8e6
# ICD issue 2.2, Annex D.2: a page part before the encoder (120 bits with the tail) and after the interleaver (240 symbols)
D2_IN = "111111111111000011001100101010100000000000001111001100110101010111100011111011001101111110001010000111000001001101000000"
D2_OUT = ("101000000101111110001100111100000101111010100000000110011110001110101000010100000100111101010111011110001000011011111010"
          "111001111001100000011111111000100000100111110110000010011100011101100000100101110100100011000110110110010000011100111010")


def under_noise(rng, fs, seconds, cn0, svids, off_hz=0.0, **kw):
    """Satellites at C/N0 (data and pilot together, dB-Hz, one number each) in unit noise, tuned off_hz below the carrier."""
    x, truth = tx.sky(rng, fs, seconds, svids, levels_db=cn0, off_hz=off_hz, **kw)
    a = math.sqrt(sum(10 ** (c / 10) for c in cn0) / fs)
    return (a * x + noise_only(len(x), rng)).astype(np.complex64), truth


def box(x, fs, fc=FC):
    return Emission(source=SnippetSource(x, fs, fc), f_lo=FC - 2e6, f_hi=FC + 2e6)


# ------------------------------------------------------------------------------------------------ the document's constants
def test_the_codes_are_the_document_s():
    t = ga._table()
    for p in ("E1B", "E1C"):
        assert len(t[p]) == 50 and {len(c) for c in t[p]} == {1023} and hashlib.sha256("\n".join(t[p]).encode()).hexdigest() == t[p + "_sha256"]
        c = 1 - 2.0 * np.array([ga.chips(i, p) for i in range(1, 51)])
        assert (c.sum(axis=1) == 0).all() and len({q.tobytes() for q in c}) == 50                          # every code is balanced
        F = np.fft.fft(c, axis=1)
        side = np.fft.ifft(np.abs(F) ** 2, axis=1).real
        assert np.allclose(side[:, [1, -1]], 0, atol=1e-6) and np.abs(side[:, 1:]).max() < 0.055 * 4092    # and its correlation one chip off is nought: one wrong chip would show in either
        assert max(np.abs(np.fft.ifft(F[i] * np.conj(F[j]))).max() for i in (0, 20) for j in range(50) if j != i) < 0.06 * 4092
        assert np.array_equal(c[11], tx.code(12, p))
    assert t["E1B"][0].startswith("F5D710130573541B9DBD4FD9E9B20A0D") and t["E1C"][0].startswith("B39340CA1C817D81EF4FAE4E95BF3504")
    assert "".join(map(str, ga.CS25)) == "0011100000001010110110010" == tx.SECONDARY                        # 3.5.1 writes it out


def test_the_document_s_worked_page_part():
    bits, sent = (np.array([int(c) for c in s]) for s in (D2_IN, D2_OUT))
    assert np.array_equal(ga.decode_part(1 - 2.0 * sent), bits[:114])
    assert np.array_equal(tx.part_symbols(bits[:114])[10:], sent)


def test_the_crc():
    g = 0b11                                               # (1 + X) P(X) of Eq. 25, 26
    p, out = sum(1 << e for e in (23, 17, 13, 12, 11, 9, 8, 7, 5, 3, 0)), 0
    for i in range(2):
        out ^= (p << i) * (g >> i & 1)
    assert out == ga.CRC_POLY
    rng = np.random.default_rng(1)
    s = np.concatenate([tx.page(rng, i) for i in range(6)])
    r = ga.pages_of(1 - 2.0 * s[77:])
    assert r["at"] == 173 and r["sync"] == 10 and len(r["pages"]) == 5 and all(ok and live for _, ok, live in r["pages"])
    w = r["pages"][0][0]
    for i in range(220):
        b = w.copy()
        b[i] ^= 1
        assert not ga.crc_ok(b)
    assert ga.crc_ok(rng.integers(0, 2, (100000, 220))).sum() <= 1


@pytest.mark.parametrize("data", ["zeros", "ones", "alternating"])
def test_a_page_that_says_nothing_is_refused(data):
    b = {"zeros": np.zeros(192, int), "ones": np.ones(192, int), "alternating": np.arange(192) % 2}[data]
    r = ga.pages_of(1 - 2.0 * np.tile(tx.page(None, 0, b), 5))
    assert len(r["pages"]) >= 4 and all(ok for _, ok, _ in r["pages"])
    assert data == "alternating" or not any(live for _, _, live in r["pages"])
    assert ga.pages_together([r["pages"]] * 6)["bits"] < 24                       # the same page counts once
    assert ga.crc_ok(np.zeros(220, int)) and not any(ok and live for _, ok, live in ga.pages_of(np.ones(2000))["pages"])


def test_two_pages_are_enough_and_one_is_not():
    rng = np.random.default_rng(2)
    a, b = (ga.pages_of(1 - 2.0 * tx.page(rng))["pages"] for _ in range(2))
    assert ga.pages_together([a])["bits"] == pytest.approx(24 - math.log2(500)) and ga.pages_together([a, a])["bits"] < 24
    assert ga.pages_together([a, b])["bits"] >= 24 and ga.pages_together([a + b])["bits"] >= 24


# ------------------------------------------------------------------------------------------------ the search
@pytest.mark.parametrize("fs,off", [(4.8e6, 0.0), (12.5e6, 3.9e6), (30.72e6, -12e6)])
def test_found_under_the_noise_at_any_rate_and_tuning(fs, off):
    x, truth = under_noise(np.random.default_rng(int(fs)), fs, 0.044, (46, 45, 44), (3, 14, 27), off)
    v = VER.verify(box(x, fs, FC - off))
    assert v.verified and v.log10_pfa < -10, v.evidence
    m = v.measurements
    assert set(m["svids"]) == {3, 14, 27} and m["power_share"] < 0.1
    want = dict(zip(truth["svids"], truth["doppler_hz"]))
    for k, f in zip(m["svids"], m["doppler_hz"]):
        assert abs(f - want[k]) <= 190


@pytest.mark.parametrize("kind", ["noise", "carrier", "carrier without noise", "comb", "repeats every ms", "repeats every 4 ms", "repeats every 10 ms", "BOC at random", "wide interferer"])
def test_what_is_not_a_code_is_not_taken(kind):
    n, rng = int(0.04 * FS), np.random.default_rng(8)
    t = np.arange(n) / FS
    noise = noise_only(n, rng)
    x = {"noise": lambda: 0 * t, "carrier": lambda: 100 * np.exp(2j * np.pi * 312345.6 * t), "carrier without noise": lambda: 1e4 * np.exp(2j * np.pi * 4321 * t),
         "comb": lambda: 30 * sum(np.exp(2j * np.pi * (1e5 * k * t + rng.random())) for k in range(-20, 21)),
         "repeats every ms": lambda: 3 * np.tile(noise_only(4800, rng), 40), "repeats every 4 ms": lambda: 3 * np.tile(noise_only(19200, rng), 10), "repeats every 10 ms": lambda: 3 * np.tile(noise_only(48000, rng), 4),
         "BOC at random": lambda: 10 * (1 - 2.0 * rng.integers(0, 2, 50000))[(t * 1.023e6).astype(int)] * np.where((t * 1.023e6) % 1 < 0.5, 1, -1), "wide interferer": lambda: 10 * noise_only(n, rng)}[kind]()
    s = s2.search((x + noise * (kind != "carrier without noise")).astype(np.complex64), FS)
    assert not s["found"] and s["best"] > -3, (kind, s["best"])


def test_gps_on_the_same_carrier_both_ways():
    """Without noise, one system alone against the codes of the other: its cross-correlation, in dB under a satellite's own peak. Then both in noise: each finds its own only."""
    rng, ms = np.random.default_rng(5), 40
    kw = dict(dopplers=(1000.0, -2250.0, 3375.0))
    g, _ = gps_tx.sky(rng, FS, 0.041, (3, 14, 27), levels_db=(0, 0, 0), **kw)
    e, _ = tx.sky(rng, FS, 0.041, (3, 14, 27), levels_db=(0, 0, 0), **kw)
    nz = noise_only(len(g), rng)
    assert not s2.search((3 * g + nz).astype(np.complex64), FS)["found"]                       # GPS alone, 76 dB-Hz: no Galileo
    y, r = ca.to_rate((3 * e + nz).astype(np.complex64), FS, ms)
    assert not gps.search(y, r, looks_ms=(ms,))["found"]                                       # Galileo alone: no GPS
    a = math.sqrt(3 * 10 ** 4.7 / FS)
    both = (a * (g + e) + nz).astype(np.complex64)
    assert {s["svid"] for s in s2.search(both, FS)["found"]} == {3, 14, 27}
    y, r = ca.to_rate(both, FS, ms)
    assert {s["prn"] for s in gps.search(y, r, looks_ms=(ms,))["found"]} == {3, 14, 27}


def test_a_strong_satellite_is_not_listed_as_others():
    x, _ = under_noise(np.random.default_rng(9), FS, 0.041, (68, 52), (7, 19), dopplers=(1000.0, -2300.0))
    assert [k["svid"] for k in s2.search(x, FS)["found"]] == [7, 19]


def test_a_box_there_is_something_else():
    x, _ = under_noise(np.random.default_rng(3), FS, 0.05, (54, 53), (5, 6))
    row = lambda y, tid: StageRow(Emission(source=SnippetSource(y, FS, FC), f_lo=FC - 2e6, f_hi=FC + 2e6, track_id=tid), FC, 0.0, len(y))      # noqa: E731
    r = VER.run_rows([x], FS, [row(x, 4)])[0]
    assert not r.verified and "something else" in r.evidence and VER.run_rows([x], FS, [row(x, None)])[0].verified


# ------------------------------------------------------------------------------------------------ the pages, and without a box
def test_too_short_to_read_is_verified():
    x, _ = under_noise(np.random.default_rng(14), FS, 0.1, (47,), (30,))
    v = VER.verify(box(x, FS))
    d = DEM.demod(box(x, FS), v)
    assert v.verified and not d.ok and d.fields["svids"] == [30] and d.integrity_bits == 0


def test_one_satellite_alone_in_six_seconds():
    x, truth = under_noise(np.random.default_rng(15), FS, 6.05, (44,), (17,), dopplers=(-3210.0,), lead=3)
    v = VER.verify(box(x, FS))
    d = DEM.demod(box(x, FS), v)
    assert d.ok and d.integrity_bits >= 24 and d.fields["pages_passed"][0] >= 2, d.evidence
    assert abs(d.fields["doppler_hz"][0] + 3210.0) < 2 and abs(d.fields["cn0_dbhz"][0] - 40) < 2                    # the pilot is half of the power, and 1 dB lies outside the band


def test_the_pipeline_finds_it_without_a_box(tmp_path):
    fs = 6e6
    x, _ = under_noise(np.random.default_rng(12), fs, 2.3, (46, 45, 44), (2, 12, 21), 0.7e6, lead=460)
    p = tmp_path / "look.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    src = CaptureIQ(p, "cf32_le", fs, FC - 0.7e6)
    got, _ = em.find_emitters(src, [], [], load_library(), None)
    assert [(e.waveform, e.label, e.level) for e in got] == [("galileo_e1_os", "Galileo_E1", Level.CONFIRMED)]          # and no GPS
    e = got[0]
    assert set(e.v.measurements["svids"]) == {2, 12, 21} and e.bits >= 24 and e.d.n_ok == 3
    said = repr((e.d.fields, e.v.measurements, e.v.events, e.d.events))
    assert not any(w in said for w in ("lat", "lon", "tow", "week", "ephem", "bits_hex", "osnma"))
    assert em.explain(em.Spectrum(src), got, FC - 1e6, FC + 1e6) is None                    # it explains no box
