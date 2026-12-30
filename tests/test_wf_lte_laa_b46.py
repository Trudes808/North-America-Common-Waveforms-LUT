"""LTE licensed-assisted access (band 46): the bound of the cell reference signal, a cell named by one synchronisation signal, its bursts, and Wi-Fi on the same channel both ways."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import entry_by_id, load_library
from nacw.core.lte import laa
from nacw.core.types import Level
from nacw.stage2_verify.waveforms import lte_laa_b46 as s2
from nacw.synth.waveforms import lte_laa_b46 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, on_power, resample_complex
from tests._stages import foreign_case, run_stages

V, D, S = registry.verifier("lte_laa_b46"), registry.demodulator("lte_laa_b46"), registry.synth("lte_laa_b46")
WIFI = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax")


def _case(sched, seed=0, snr=20.0, pci=None, n_rb=100, fs=tx.FS, f=0.0):
    rng = np.random.default_rng(seed)
    x, truth = S.frames(rng, n_rb=n_rb, sched=sched, pci=pci)
    p = on_power(x)
    if fs != tx.FS:
        x = resample_complex(x, tx.FS, fs)
    x = (x * np.exp(2j * np.pi * f * np.arange(len(x)) / fs)).astype(np.complex64)
    return Case(add_noise(x, fs, 18e6, snr, rng, p), fs, S.fc_hz, 18e6, truth, snr)


# ================================================================================ the parts
def test_the_reference_signal_is_the_transmitter_s():
    m = tx._lte()
    for pci in (0, 5, 167, 503):
        for sf in (0, 3, 9):
            for j, s in enumerate(laa.SYMBOLS):
                r = m._crs_full(pci, 2 * sf + s // 7, s % 7, 100)
                assert np.allclose(np.conj(r[1:] * np.conj(r[:-1])), laa.crs_ratios(pci)[sf, j], atol=1e-6)
                assert (m.crs_v(0, 2 * sf + s // 7, s % 7) + pci % 6) % 6 == laa.crs_shift(pci, 0, s)
    e = tx.symbol_starts() / tx.FS
    assert np.allclose(laa.SYM_EDGE, e, atol=1e-9) and np.allclose(laa.SYM_USEFUL + 2048 / tx.FS, e[1:], atol=1e-9)


@pytest.mark.parametrize("kind", ["noise", "one strong pilot", "constant", "alternating", "another cell"])
def test_the_bound_holds_for_any_signal_without_the_sequence(kind):
    """T of 100 received subframes against 40 identities x 10 subframe numbers: P(T >= t) stays below 48 exp(-0.854 t)."""
    rng = np.random.default_rng(3)
    Y = (rng.standard_normal((100, 4, 200)) + 1j * rng.standard_normal((100, 4, 200))) / math.sqrt(2)
    if kind == "one strong pilot":
        Y[:, :, 40:43] *= 100
    elif kind == "constant":
        Y = np.ones_like(Y) + 0.01 * Y
    elif kind == "alternating":
        Y = np.exp(1j * np.pi * np.arange(200) * rng.random((100, 4, 1))) + 0.01 * Y
    elif kind == "another cell":
        r = np.concatenate([np.ones((10, 4, 1)), np.cumprod(np.conj(laa.crs_ratios(77)), axis=2)], axis=2)
        Y = np.tile(r, (10, 1, 1)) + 0.1 * Y
    w = (Y[..., 1:] * np.conj(Y[..., :-1])).astype(np.complex64)
    pcis = [p for p in rng.permutation(504)[:41] if p != 77][:40]
    T = np.concatenate([laa.crs_stat(w, laa.crs_ratios(int(p)))[0] for p in pcis]).ravel()
    for t in (5.0, 7.0, 9.0):
        assert np.mean(T >= t) <= min(1.0, 8 * laa.FORMS * math.exp(-laa.COS2 * t)), (kind, t)
    assert T.max() < 40


def test_channels_are_the_standard_s():
    assert len(s2.CHANNELS_HZ) == 32 and {5160e6, 5340e6, 5480e6, 5720e6, 5745e6, 5905e6} <= set(s2.CHANNELS_HZ)
    lib = entry_by_id(load_library())
    assert set(lib["lte_laa_b46"]["channel_centers_hz"]) <= set(s2.CHANNELS_HZ)
    assert lib["laa_5g"]["waveforms"] == lib["lte_laa_b46"]["waveforms"] == ["lte_laa_b46"]


# ================================================================================ what is found
def test_a_discovery_signal_alone_is_enough():
    """12 symbols in 45 ms, in a subframe that is neither 0 nor 5: numbered as subframe 0 or 5 all the same."""
    for sf, seed in ((3, 1), (7, 2)):
        a = 14 * (10 + sf)
        v, d, lvl, _ = run_stages("lte_laa_b46", _case([(a, a + 12, True)], seed))
        assert lvl == Level.VERIFIED and v.log10_pfa < -50 and len(v.events) == 1
        assert {k: d.fields[k] for k in D.open_fields} == {"pci": v.measurements["pci"], "carrier_mhz": 20, "bursts": 1} and not d.ok
        assert abs(v.events[0].t0 - (10 + sf) * 1e-3) < 2e-5 and abs(v.events[0].t1 - v.events[0].t0 - 12 / 14 * 1e-3) < 2e-5


def test_a_burst_without_synchronisation_signals_is_found_on_the_clock_of_another():
    v = V.verify(emission(_case([(14 * 4, 14 * 6, False), (14 * 11, 14 * 14, False), (14 * 21 + 7, 14 * 23 + 6, False)], 4)))
    assert v.verified and [e.stats["synced"] for e in v.events] == [True, False, False]
    assert np.allclose([(e.t0, e.t1) for e in v.events], v and [(4e-3, 6e-3), (11e-3, 14e-3), (21.5e-3, 23e-3 + tx.symbol_starts()[6] / tx.FS)], atol=2e-5)
    alone = V.verify(emission(_case([(14 * 11, 14 * 14, False)], 4)))
    assert not alone.verified                                                        # a burst that holds none, with none elsewhere, names no cell


@pytest.mark.parametrize("fs", [25e6, 50e6, 61.44e6, 100e6])
@pytest.mark.parametrize("f", [-4.9e3, 12e3])
def test_rates_and_offsets(fs, f):
    c = _case([(14 * 4, 14 * 9, False), (14 * 20, 14 * 21, False)], int(fs / 1e6), 10.0, fs=fs, f=f)
    v = V.verify(emission(c))
    assert v.verified and v.measurements["pci"] == c.truth["pci"] and v.measurements["bursts"] == 2
    assert v.measurements["raster_offset_hz"] == c.truth["raster_offset_hz"] and abs(v.measurements["carrier_offset_hz"] - f) < 600


def test_off_the_centre_of_a_wider_look():
    c = _case([(14 * 4, 14 * 9, False)], 8, 15.0)
    x = resample_complex(c.iq, tx.FS, 4 * tx.FS) * np.exp(2j * np.pi * 27e6 * np.arange(4 * len(c.iq)) / (4 * tx.FS))
    wide = Case(x.astype(np.complex64), 4 * tx.FS, 5500e6 - 27e6, 90e6, c.truth, 15.0)
    v = V.verify(emission(wide))
    assert v.verified and v.measurements["pci"] == c.truth["pci"] and abs(v.handoff["fc_hz"] - 5500e6) < 1
    d = D.demod(emission(wide), v)
    assert d.fields["pci"] == c.truth["pci"] and not d.ok


def test_a_burst_over_the_seam_of_two_segments_is_one(monkeypatch):
    monkeypatch.setattr(s2, "SEGMENT_S", 0.0173)
    v = V.verify(emission(_case([(14 * 13, 14 * 22, False), (14 * 25, 14 * 28, False), (14 * 32, 14 * 37, False)], 3)))
    assert v.verified and v.measurements["bursts"] == 3
    assert np.allclose([(e.t0, e.t1) for e in v.events], [(13e-3, 22e-3), (25e-3, 28e-3), (32e-3, 37e-3)], atol=2e-5)


def test_a_cell_is_followed_where_it_sends_no_synchronisation_signal(monkeypatch):
    monkeypatch.setattr(s2, "SEGMENT_S", 0.0151)
    v = V.verify(emission(_case([(14 * 1, 14 * 3, False), (14 * 19, 14 * 22, False), (14 * 31, 14 * 34, False)], 3)))
    assert v.verified and [e.stats["synced"] for e in v.events] == [False, True, False] and v.measurements["sync_signals"] == 1
    assert np.allclose([(e.t0, e.t1) for e in v.events], [(1e-3, 3e-3), (19e-3, 22e-3), (31e-3, 34e-3)], atol=2e-5)


@pytest.mark.parametrize("n", tx.DWPTS)
def test_a_last_subframe_of_a_few_symbols_ends_where_it_does(n):
    """Of 3 symbols only one carries the reference signal: the burst does not run on to the subframe's end."""
    v = V.verify(emission(_case([(14 * 4, 14 * 7 + n, False)], n)))
    assert len(v.events) == 1 and abs(v.events[0].t1 - 7e-3 - tx.symbol_starts()[n] / tx.FS) < 2e-5


def test_two_cells_on_one_channel():
    a, b = _case([(14 * 3, 14 * 9, False)], 5, 60.0, pci=100), _case([(14 * 18, 14 * 22, False)], 6, 60.0, pci=301)
    v = V.verify(emission(Case(add_noise(a.iq + b.iq, tx.FS, 18e6, 15.0, np.random.default_rng(1), 1.0), tx.FS, S.fc_hz, 18e6, {}, 15.0)))
    assert v.verified and v.measurements["cells"] == [100, 301]
    assert [(e.identity["pci"], round(1e3 * e.t0)) for e in v.events] == [(100, 3), (301, 18)]


def test_a_10_mhz_carrier_is_called_one():
    v = V.verify(emission(_case([(14 * 4, 14 * 9, False)], 9, 20.0, n_rb=50)))
    assert v.verified and v.measurements["carrier_mhz"] == 10 and abs(v.events[0].f_hi - v.events[0].f_lo - 9e6) < 1


# ================================================================================ what is not
def test_synchronisation_signals_without_the_cell_s_reference_signal_do_not_verify():
    """The PSS and SSS of cell 100 every 5 ms over cell 200's reference signal: the correlations are perfect, the proof is not there."""
    rng = np.random.default_rng(2)
    m = tx._lte()
    G = tx.frame_grid(200, 100, 1, rng)
    for s in (6, 76):
        G[0, s, 569: 631], G[0, s - 1, 569: 631] = m.lte_pss_freq(100 % 3), m.lte_sss_freq(100 // 3, 100 % 3, 0 if s == 6 else 5)
    x = np.tile(m.lte_dl_ofdm(G, tx.NFFT, tx.CP)[0], 4)
    v = V.verify(emission(Case(add_noise(x, tx.FS, 18e6, 25.0, rng), tx.FS, S.fc_hz, 18e6, {}, 25.0)))
    assert not v.verified, v.evidence


@pytest.mark.parametrize("other", WIFI)
def test_wifi_on_the_same_channel(other):
    for seed in range(3):
        v = V.verify(emission(foreign_case("lte_laa_b46", other, np.random.default_rng(seed), 25.0)))
        assert v.attempted and not v.verified and "error" not in v.evidence, v.evidence
        c = foreign_case(other, "lte_laa_b46", np.random.default_rng(seed), 25.0)
        w, d, lvl, _ = run_stages(other, c)
        assert w.attempted and not w.verified and "error" not in w.evidence, w.evidence
        alone = registry.demodulator(other).demod(emission(c), None)
        assert not alone.ok, alone.evidence


@pytest.mark.parametrize("other", ["nr_fr1_dl", "lte_ul"])
def test_the_other_cellular_waveforms(other):
    for seed in range(2):
        assert not V.verify(emission(foreign_case("lte_laa_b46", other, np.random.default_rng(seed), 25.0))).verified
        w, _, _, _ = run_stages(other, foreign_case(other, "lte_laa_b46", np.random.default_rng(seed), 25.0))
        assert w.attempted and not w.verified, w.evidence


def test_the_boundary_with_an_ordinary_downlink():
    """An LTE cell is an LTE cell: each verifier may take the other's signal, and only the band tells them apart. lte_downlink confirms by the broadcast block, which is not there."""
    for seed in range(3):
        c = foreign_case("lte_downlink", "lte_laa_b46", np.random.default_rng(seed), 25.0)
        assert not registry.demodulator("lte_downlink").demod(emission(c), None).ok
    lib = load_library()["entries"]
    assert not [e["id"] for e in lib if "lte_downlink" in e.get("waveforms", []) and any(lo < 5925e6 and hi > 5150e6 for lo, hi in e["freq_ranges_hz"])]


def test_a_burst_of_wifi_between_the_bursts_changes_nothing():
    c = _case([(14 * 4, 14 * 9, False), (14 * 20, 14 * 24, False)], 11, 60.0)
    w = foreign_case("lte_laa_b46", "wifi_ofdm_80211ag", np.random.default_rng(3), 60.0)
    x, y = c.iq.copy(), resample_complex(w.iq, w.fs, tx.FS)
    a, b = int(9.2e-3 * tx.FS), int(19.8e-3 * tx.FS)
    y = np.resize(y, b - a)
    x[a: b] += 2 * y / math.sqrt(np.mean(np.abs(y) ** 2))
    v = V.verify(emission(Case(add_noise(x, tx.FS, 18e6, 15.0, np.random.default_rng(1), 1.0), tx.FS, S.fc_hz, 18e6, {}, 15.0)))
    assert v.verified and np.allclose([(e.t0, e.t1) for e in v.events], [(4e-3, 9e-3), (20e-3, 24e-3)], atol=1e-4)


def test_a_burst_ends_where_the_carrier_does_and_not_where_the_power_does():
    """Wi-Fi 10 dB stronger from 0.1 ms after a burst's last symbol, inside its last subframe; and right behind a discovery signal, whose own symbols are far weaker."""
    y = foreign_case("lte_laa_b46", "wifi_ofdm_80211ag", np.random.default_rng(3), 60.0).iq
    y = y[np.abs(y) > 0.3 * np.sqrt(np.mean(np.abs(y) ** 2))]
    y = np.resize(y / np.sqrt(np.mean(np.abs(y) ** 2)), int(0.4e-3 * tx.FS)) * math.sqrt(10)
    for sched, t1 in (([(14 * 4, 14 * 7 + 6, False)], 7e-3 + tx.symbol_starts()[6] / tx.FS), ([(14 * 13, 14 * 13 + 12, True)], 13e-3 + tx.symbol_starts()[12] / tx.FS)):
        c = _case(sched, 11, 60.0)
        a = int((t1 + (0.1e-3 if t1 < 10e-3 else 0.03e-3)) * tx.FS)
        x = c.iq.copy()
        x[a: a + len(y)] += y
        v = V.verify(emission(Case(add_noise(x, tx.FS, 18e6, 15.0, np.random.default_rng(1), 1.0), tx.FS, S.fc_hz, 18e6, {}, 15.0)))
        assert v.verified and len(v.events) == 1
        assert abs(v.events[0].t0 - c.truth["bursts"][0][0]) < 2e-5 and abs(v.events[0].t1 - t1) < 2e-5, v.events


def test_nothing_in_noise_and_short_cuts():
    for seed in range(5):
        v = V.verify(emission(Case(noise_only(int(0.17 * tx.FS), np.random.default_rng(seed)), tx.FS, S.fc_hz, 18e6)))
        assert v.attempted and not v.verified
    for n in (100, 20000, 30000):
        v = V.verify(emission(Case(noise_only(n, np.random.default_rng(1)), tx.FS, S.fc_hz, 18e6)))
        assert not v.verified and "error" not in v.evidence
