"""The NR SS/PBCH block averaged over the whole recording (phase 14N: nacw.core.nr.accumulate, NrFr1DlVerifier.verify_band, pipeline.emitters._nr_averaged):
it finds a cell the ordinary search does not, at every period of TS 38.213 4.1; nothing that merely repeats itself verifies; it never confirms."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.nr import accumulate as A
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import emitters as em
from nacw.pipeline.boxes import HOW_ALWAYS_ON, BoxLabel
from nacw.stage2_verify.waveforms import nr_fr1_dl as s2
from nacw.synth.waveforms import lte_downlink as lte
from nacw.synth.waveforms import nr_fr1_dl as sy
from nacw.synth.waveforms._base import emission, resample_complex

FS = 15.36e6


def noise(n, seed=0):
    r = np.random.default_rng(seed)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) * math.sqrt(0.5)).astype(np.complex64)


def one(x, fs=FS, fc=3750.24e6, f=None):
    return s2.VERIFIER.verify_band(x, fs, fc, [fc if f is None else f])[0]


# ------------------------------------------------------------------------------------------------ what it finds
def test_the_raster():
    c = A.band_centres(3700e6, 3980e6)
    assert len(c) == len(set(c)) and 3851.04e6 in c and 3809.28e6 in c and min(c) - 3.6e6 >= 3700e6 and max(c) + 3.6e6 <= 3980e6
    assert all(s2.gscn(f)[1] == pytest.approx(0, abs=1e-3) for f in c) and np.allclose(np.diff(c), 1.44e6)
    c = A.band_centres(2496e6, 2690e6)
    g = [s2.gscn(f) for f in c]
    assert g[0][0] == 6252 and g[-1][0] == 6714 and all(d == pytest.approx(0, abs=1e-3) for _, d in g) and set(np.diff([x for x, _ in g])) == {3}


@pytest.mark.parametrize("seed", range(4))
def test_a_weak_block_only_the_average_shows(seed):
    case = sy.SYNTH.long_case(np.random.default_rng(seed), -8.0, clock_ppm=(-0.6, 0.0, 0.35, 1.2)[seed])
    v = s2.VERIFIER.verify(emission(case))
    assert not v.verified, v.evidence
    v = one(case.iq, case.fs, case.fc_hz)
    m = v.measurements
    assert v.verified and v.log10_pfa < -10 and (m["pci"], m["ssb_indices"]) == (case.truth["pci"], case.truth["ssb_indices"]), v.evidence
    assert m["ssb_period_ms"] == 20 and m["periods"] >= 24 and m["averaged"]
    e, = v.events
    assert e.window and s2.VERIFIER.bound_events([e], v.search) == v.log10_pfa and e.f_lo == pytest.approx(case.fc_hz - 3.6e6)


@pytest.mark.parametrize("period_ms", [5, 10, 40, 80])
def test_every_period_of_the_standard(period_ms):
    case = sy.SYNTH.long_case(np.random.default_rng(9), -4.0, 0.6, period_ms)
    v = one(case.iq, case.fs, case.fc_hz)
    assert v.verified and v.measurements["pci"] == case.truth["pci"] and v.measurements["ssb_indices"] == case.truth["ssb_indices"], v.evidence


def test_a_position_does_not_depend_on_the_others():
    case = sy.SYNTH.long_case(np.random.default_rng(2), -8.0, 0.25)
    c = [case.fc_hz - 1.44e6, case.fc_hz, case.fc_hz + 1.44e6]
    together = A.search_band(case.iq, case.fs, case.fc_hz, c)
    assert together == [A.search_band(case.iq, case.fs, case.fc_hz, [f])[0] for f in c] == A.search_band(case.iq, case.fs, case.fc_hz, c[::-1])[::-1]
    assert [r.verified for r in together] == [False, True, False]


# ------------------------------------------------------------------------------------------------ what it must not find
def ofdm(n, fs, w, t_sym, scs, seed):
    """Wi-Fi's OFDM (QPSK on 312.5 kHz subcarriers over w) at fs."""
    r = np.random.default_rng(seed)
    N, G = int(round(fs / scs)), int(round(fs * t_sym)) - int(round(fs / scs))
    m = n // (N + G) + 1
    X = np.zeros((m, N), complex)
    k = np.r_[-int(0.45 * w / scs): 0, 1: int(0.45 * w / scs) + 1]
    X[:, k] = (r.choice([-1, 1], (m, len(k))) + 1j * r.choice([-1, 1], (m, len(k))))
    y = np.fft.ifft(X, axis=1)
    y = np.concatenate([y[:, N - G:], y], axis=1).reshape(-1)[:n]
    return (y / np.sqrt(np.mean(np.abs(y) ** 2))).astype(np.complex64)


def negative(kind):
    """(x, fs): 0.4 s at 15 to 25 dB, each repeating itself every 5 ms where it can: the worst a fold over that period can meet."""
    T, u = 0.4, 5e-3
    fs = 80e6 if kind == "wifi80" else 40e6 if kind == "wifi40" else 20e6 if kind == "wifi20" else FS
    n, k = int(T * fs), int(u * fs)
    t = np.arange(n) / fs
    if kind == "noise":
        return noise(n, 5), fs
    if kind == "zeros":
        return np.zeros(n, np.complex64), fs
    if kind == "lte_tdd":
        rng = np.random.default_rng(4)
        x = np.concatenate([lte.lte_dl_ofdm(lte.lte_dl_frame_grid(77, 25, 1, f, lte.lte_mib_bits(25, 0, 0, f), rng, duplex="TDD"))[0] for f in range(int(T * 100))])
        x = resample_complex(x.astype(np.complex64), lte.LTE_SYNTH_FS, fs)[:n]
        return 10 * x / np.sqrt(np.mean(np.abs(x) ** 2)) + noise(len(x), 5), fs
    if kind.startswith("wifi"):                                    # the same 2 ms burst every 5 ms: a repeated packet
        b = ofdm(int(2e-3 * fs), fs, float(kind[4:]) * 1e6, 4e-6, 312.5e3, 6)
        p = np.zeros(k, np.complex64)
        p[1000: 1000 + len(b)] = 10 * b
    elif kind == "repeated_noise":                                 # anything at all that repeats: a control channel, a reference signal
        p = 10 * noise(k, 7)
    elif kind == "pulses":                                         # 2 us pulses every 1 ms
        p = (30 * ((np.arange(k) / fs) % 1e-3 < 2e-6)).astype(np.complex64)
    elif kind == "clock_line":
        return (5 * np.exp(2j * np.pi * 311e3 * t)).astype(np.complex64) + noise(n, 5), fs
    elif kind == "spread_clock":                                   # a clock swept 1.2 MHz by a 32 kHz triangle
        f = 1.2e6 * (np.abs(((32e3 * t) % 1.0) - 0.5) * 2 - 0.5)
        return (5 * np.exp(2j * np.pi * np.cumsum(f) / fs)).astype(np.complex64) + noise(n, 5), fs
    return np.tile(p, n // k) + noise(n // k * k, 5), fs


KINDS = ("noise", "zeros", "repeated_noise", "lte_tdd", "wifi20", "wifi40", "wifi80", "pulses", "clock_line", "spread_clock")


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_else_verifies(kind):
    x, fs = negative(kind)
    fc = 3750.24e6
    for v in s2.VERIFIER.verify_band(x, fs, fc, [fc + k * 1.44e6 for k in (-2, 0, 1)]):
        assert not v.verified and (v.log10_pfa is None or v.log10_pfa > -4) and not v.events, v.evidence


def test_beside_a_strong_cell_nothing_verifies():
    """The skirts of a strong cell repeat with it: summed energies took them for cells, averages do not."""
    case = sy.SYNTH.long_case(np.random.default_rng(3), 25.0, 0.4)
    c = [case.fc_hz + k * 1.44e6 for k in (-2, -1, 0, 1, 2)]
    assert [v.verified for v in s2.VERIFIER.verify_band(case.iq, case.fs, case.fc_hz, c)] == [False, False, True, False, False]


def test_the_null_is_calibrated():
    """On noise the bound of a position (its candidates paid for) passes 10^t no more often than that."""
    b = np.array([r.log10_pfa for s in range(3) for r in A.search_band(noise(int(0.2 * 46.08e6), 50 + s), 46.08e6, 3750.24e6, [3750.24e6 + 1.44e6 * k for k in range(-12, 13)])])
    assert len(b) == 75 and np.mean(b <= -1.0) <= 0.1 + 3 * math.sqrt(0.09 / 75) and b.min() > -4


# ------------------------------------------------------------------------------------------------ the arrays of both backends
@pytest.mark.gpu
@pytest.mark.parametrize("snr", [-8.0, 5.0])
def test_the_device_gives_what_numpy_gives(snr):
    import cupy as cp
    case = sy.SYNTH.long_case(np.random.default_rng(6), snr, 0.3)
    c = [case.fc_hz - 1.44e6, case.fc_hz]
    host, dev = A.search_band(case.iq, case.fs, case.fc_hz, c), A.search_band(cp.asarray(case.iq), case.fs, case.fc_hz, c)
    a, b = host[1], dev[1]
    assert (a.pci, a.ibar, a.agree, a.n_cand, a.verified) == (b.pci, b.ibar, b.agree, b.n_cand, b.verified) and a.pci == case.truth["pci"]
    assert b.log10_pfa == pytest.approx(a.log10_pfa, rel=0.02) and not host[0].verified and not dev[0].verified
    assert dev == [A.search_band(cp.asarray(case.iq), case.fs, case.fc_hz, [f])[0] for f in c]


# ------------------------------------------------------------------------------------------------ in the file pipeline
def look(tmp_path, snr_db, seconds=0.5):
    """A 61.44 MSps look tuned 14 MHz below a weak carrier, in white noise."""
    case = sy.SYNTH.long_case(np.random.default_rng(1), 60.0, seconds)
    x = resample_complex(case.iq, case.fs, 4 * case.fs)
    fs, fc = 4 * case.fs, case.fc_hz - 14e6
    x = x / np.sqrt(np.mean(np.abs(x) ** 2)) * math.sqrt(10 ** (snr_db / 10) * case.bw_hz / fs) * np.exp(2j * np.pi * 14e6 * np.arange(len(x)) / fs)
    p = tmp_path / "look.sigmf-data"
    (x + noise(len(x), 8)).astype(np.complex64).tofile(p)
    return CaptureIQ(p, "cf32_le", fs, fc, backend="numpy"), case


def test_a_carrier_is_found_off_centre_and_never_confirmed(tmp_path):
    iq, case = look(tmp_path, -8.0)
    e = next(x for x in load_library()["entries"] if x["id"] == "cell_cband_tdd")
    band = [(case.fc_hz - 8e6, case.fc_hz + 8e6)]
    assert em._nr(iq, band, lambda f: e, []) == []
    out = em._nr_averaged(iq, band, lambda f: e, [])
    assert len(out) == 1 and out[0].fc == case.fc_hz and out[0].level == Level.VERIFIED and out[0].bits == 0 and out[0].source == em.HOW_AVERAGED
    assert out[0].tried == len(A.band_centres(*band[0])) and out[0].v.measurements["pci"] == case.truth["pci"]
    assert em._nr_averaged(iq, band, lambda f: e, out) == []                   # what is known is not searched for again
    short = tmp_path / "short.sigmf-data"
    iq.read(0, int(0.15 * iq.rate)).astype(np.complex64).tofile(short)
    assert em._nr_averaged(CaptureIQ(short, "cf32_le", iq.rate, iq.fc, backend="numpy"), band, lambda f: e, []) == []      # too short to gain anything


def test_only_the_two_bands_are_averaged():
    lib = {e["id"]: e for e in load_library()["entries"]}
    assert [lib[i]["freq_ranges_hz"] for i in em.NR_AVERAGED] == [[[3700e6, 3980e6]], [[2496e6, 2690e6]]]


def test_a_box_that_only_an_averaged_carrier_fills_is_verified_at_most():
    e = next(x for x in load_library()["entries"] if x["id"] == "cell_cband_tdd")
    col = 195e3

    def carrier(lo, hi, level, source):
        return em.Emitter("nr_fr1_dl", e, 0.5 * (lo + hi), lo, hi, level, 0.9, -20.0, 0.0, source)

    def box(lo, hi):
        r = Region("look", lo, hi, 0.0, 0.02, 0, 200e6, 3800e6, col, 2e-5, 0.02)
        return BoxLabel(r, 0, 0, "cellular_TDD_C-band", Level.CONFIRMED, 1.0, "nr_fr1_dl", e["id"], HOW_ALWAYS_ON)
    decoded, averaged = carrier(3760e6, 3840e6, Level.CONFIRMED, "search"), carrier(3840e6, 3900e6, Level.VERIFIED, em.HOW_AVERAGED)
    by = {0: [box(3765e6, 3835e6), box(3845e6, 3895e6), box(3905e6, 3910e6)]}
    assert em.keep_inside(by, [], [decoded, averaged], load_library()) == 2
    assert [(b.label, b.level) for b in by[0]] == [("cellular_TDD_C-band", Level.CONFIRMED), ("~cellular_TDD_C-band", Level.VERIFIED), ("signal", Level.DETECTED)]
