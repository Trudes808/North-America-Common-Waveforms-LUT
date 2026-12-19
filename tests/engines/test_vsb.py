"""Tests of nacw.core.dsp.vsb: the ATSC 1.0 8-VSB front end.

Synthesis (all here): a run of segments with random 8-level data (no trellis / RS: the front end does not need
them), segment syncs +5 -5 -5 +5, one field-sync segment from `seq.atsc.field_sync_segment(field)` (its unknown
reserved symbols filled with random two-level values, the precode with random 8-level values), the capture
starting mid-segment; the pilot as a DC of +1.25 added to the real symbols (the catalog's pilot amplitude is
UNVERIFIED: it is used only to synthesise, the receiver measures it); VSB pulse shaping with the same complex
filter as the receiver (`vsb.vsb_taps`: RRC at fsym/2 shifted by fsym/4) at 2 fsym; a 3-path channel (fractional
delays applied in the frequency domain); the channel moved to its nominal pilot position plus a carrier offset;
FFT resampling to the SDR rate (8 to 21.5 MSps) with a symbol-clock offset; complex white noise.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core.dsp import vsb
from nacw.core.dsp.filters import fir_filter
from nacw.core.dsp.resample import fft_resample

pytest.importorskip("nacw.core.seq")
from nacw.core.seq import atsc  # noqa: E402

FS_SYM = vsb.SYMBOL_RATE
LEVELS8 = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
PILOT_SYNTH = 1.25            # catalog atsc_tv: "+1.25 on the +-7 scale" -- UNVERIFIED, synthesis only
ECHOES = ((0.3, 2.1e-6, 1.0), (0.2, 7.3e-6, -2.0))     # (amplitude, delay s, phase rad)


def field_sync_levels(field, rng):
    lv, known = (np.asarray(a) for a in atsc.field_sync_segment(field=field))
    lv = lv.astype(np.float32).copy()
    unk = ~known.astype(bool)
    lv[unk] = 5.0 * (1 - 2 * rng.integers(0, 2, unk.sum()))               # reserved: two-level
    lv[vsb.SEGMENT_SYMBOLS - 12:][unk[vsb.SEGMENT_SYMBOLS - 12:]] = rng.choice(LEVELS8, int(unk[-12:].sum()))
    return lv


def make_capture(fs, rng, *, n_seg=28, field_at=9, parity=0, offset=300, df=23.4e3, ppm=3.0, echoes=ECHOES,
                 snr_db=25.0, pilot=PILOT_SYNTH, f_center=0.0):
    segs = []
    for s in range(n_seg):
        if s == field_at:
            segs.append(field_sync_levels(parity, rng))
        else:
            d = rng.choice(LEVELS8, vsb.SEGMENT_SYMBOLS)
            d[:4] = vsb.SEGMENT_SYNC
            segs.append(d)
    sym = np.concatenate(segs)[offset:] + pilot
    n2 = 2 * sym.size
    up = np.zeros(n2, np.complex64)
    up[::2] = sym
    x2 = np.asarray(fir_filter(up, vsb.vsb_taps()), dtype=np.complex128)
    f = np.fft.fftfreq(n2, 1 / (2 * FS_SYM))
    H = np.ones(n2, dtype=np.complex128)
    for a, tau, ph in echoes:
        H += a * np.exp(1j * ph) * np.exp(-2j * np.pi * f * tau)
    x2 = np.fft.ifft(np.fft.fft(x2) * H).astype(np.complex64)
    n_out = int(round(n2 * fs / (2 * FS_SYM * (1 + ppm * 1e-6))))
    r = n_out / n2                                     # output samples per 2 fsym sample
    # move the channel to its place before resampling (the band must not be cut at a low fs): the x2 samples
    # are at fs / r in the output's time base
    fp = vsb.pilot_nominal_hz(f_center) + df
    x2 = (x2 * np.exp(1j * (2 * np.pi * fp * np.arange(n2) / (fs / r) + rng.uniform(-np.pi, np.pi))))
    y = np.asarray(fft_resample(x2.astype(np.complex64), n_out)) if n_out != n2 else x2.astype(np.complex64)
    p = float(np.mean(np.abs(y) ** 2))
    y = y + math.sqrt(p / 10 ** (snr_db / 10) / 2) * (rng.standard_normal(n_out) + 1j * rng.standard_normal(n_out))
    seg0 = (vsb.SEGMENT_SYMBOLS - offset) % vsb.SEGMENT_SYMBOLS
    truth = dict(seg_start=2 * seg0 * r, field_start=2 * (field_at * vsb.SEGMENT_SYMBOLS - offset) * r, df=df,
                 parity=parity, ppm=(fs * n2 / (2 * n_out * FS_SYM) - 1) * 1e6, sym_per_sample=n2 / (2 * n_out))
    return y.astype(np.complex64), truth


def make_batch(fs, rng, n_rows=4, **kw):
    rows, truth = [], []
    for b in range(n_rows):
        x, t = make_capture(fs, rng, parity=b % 2, offset=int(rng.integers(0, 832)),
                            df=float(rng.uniform(-60e3, 60e3)), ppm=float(rng.uniform(-5, 5)),
                            field_at=int(rng.integers(2, 20)), **kw)
        rows.append(x)
        truth.append(t)
    n = min(r.size for r in rows)
    return np.stack([r[:n] for r in rows]), truth


def check_front_end(fe, truth, fs, echoes=True):
    for b, t in enumerate(truth):
        spt = t["sym_per_sample"]
        assert abs(float(fe.pilot_offset_hz[b]) - t["df"]) < 20.0, (b, float(fe.pilot_offset_hz[b]), t["df"])
        assert float(fe.pilot.snr_db[b]) > 6.0
        # segment start (modulo one segment: a capture that begins on a segment boundary may report the next one)
        # and field start: the right symbol, with a fraction of a symbol of timing error
        d = (float(fe.seg_start[b]) - t["seg_start"]) * spt
        d -= vsb.SEGMENT_SYMBOLS * round(d / vsb.SEGMENT_SYMBOLS)
        assert abs(d) < 0.25, (b, float(fe.seg_start[b]), t["seg_start"])
        assert bool(fe.field_found[b])
        assert abs(float(fe.field_start[b]) - t["field_start"]) * spt < 0.25, b
        assert int(fe.field_parity[b]) == t["parity"], b
        assert float(fe.pn511_corr[b]) > 0.8
        assert float(fe.pn511_psr_db[b]) > 18.0
        assert float(fe.comb_z[b]) > 6.0 and float(fe.comb_coherence[b]) > 0.9
        assert abs(float(fe.clock_ppm[b]) - t["ppm"]) < 15.0
        assert 0.6 < float(fe.pilot_level[b]) < 2.0          # measured on the +-7 scale (synthesised 1.25)
        if echoes:
            d = np.asarray(fe.echo_delay_us[b], dtype=np.float64)
            rel = np.asarray(fe.echo_rel_db[b], dtype=np.float64)
            for a, tau, _ in ECHOES:
                hit = np.abs(d - tau * 1e6) < 0.2
                assert hit.any(), (b, d, tau)
                assert abs(rel[hit][0] - 20 * math.log10(a)) < 2.0, (b, rel, a)


# ============================================================================================ constants
def test_constants_match_seq_and_catalog():
    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[2]
    doc = yaml.safe_load((root / "docs/catalog/01_broadcast.yaml").read_text())
    rec = next(r for r in doc["waveforms"] if isinstance(r, dict) and r.get("id") == "atsc_tv")
    assert vsb.SYMBOL_RATE == pytest.approx(rec["lut"]["symbol_rate_hz"], rel=1e-9)
    assert vsb.ROLLOFF == pytest.approx(rec["lut"]["rolloff"])
    assert vsb.SYMBOL_RATE == pytest.approx(atsc.SYMBOL_RATE, rel=1e-12)
    assert vsb.SEGMENT_SYMBOLS == atsc.SEGMENT_SYMBOLS and vsb.FIELD_SEGMENTS == atsc.FIELD_SEGMENTS
    assert tuple(float(v) for v in atsc.SEGMENT_SYNC) == vsb.SEGMENT_SYNC
    assert vsb.PILOT_FROM_EDGE_HZ == pytest.approx(atsc.PILOT_FROM_EDGE_HZ, abs=1e-3)
    assert vsb.PILOT_FROM_EDGE_HZ == pytest.approx(309440.6, abs=0.05)       # catalog spectral mark
    # the field-sync layout the receiver assumes, against the sequence module's segment
    t511, t63 = vsb.field_templates()
    for field in (0, 1):
        lv, known = (np.asarray(a) for a in atsc.field_sync_segment(field=field))
        np.testing.assert_array_equal(lv[:4], vsb.SEGMENT_SYNC)
        np.testing.assert_array_equal(lv[vsb.PN511_START: vsb.PN511_START + 511], 5 * t511)
        for i, s0 in enumerate(vsb.PN63_STARTS):
            sg = -1 if (i == 1 and field == 1) else 1
            np.testing.assert_array_equal(lv[s0: s0 + 63], 5 * sg * t63)
        assert known[: vsb.PN63_STARTS[2] + 63].all()


def test_vsb_filter_is_isi_free_on_the_real_axis():
    """The derivation in the module docstring: Re(g * g) at the symbol instants (every 2nd sample from the
    centre) vanishes except at 0, while the imaginary part carries the quadrature ISI at odd symbol lags."""
    g = vsb.vsb_taps().astype(np.complex128)
    gg = np.convolve(g, g)
    c = (gg.size - 1) // 2
    m = np.arange(-30, 31)
    r = gg[c + 2 * m] / gg[c]
    assert abs(r[30] - 1) < 1e-9
    assert np.max(np.abs(r.real[m != 0])) < 2e-3
    assert np.max(np.abs(r.imag)) > 0.5                   # +-0.64 j at +-1 symbol


# ============================================================================================ front end
@pytest.mark.parametrize("fs", [12.5e6, 2 * FS_SYM, 8e6])
def test_front_end_batch(fs):
    rng = np.random.default_rng(int(fs) % 997)
    X, truth = make_batch(fs, rng)
    fe = vsb.vsb_front_end(X, fs)
    check_front_end(fe, truth, fs)
    assert fe.symbols.shape == (4, fe.n_segments * vsb.SEGMENT_SYMBOLS)


def test_front_end_offset_channel_and_no_echo():
    """Channel centre given (f_center), no multipath: higher MER, no echoes reported."""
    rng = np.random.default_rng(23)
    fs = 12.5e6
    rows, truth = [], []
    for b in range(2):
        x, t = make_capture(fs, rng, parity=b, offset=111 + 300 * b, df=-35e3 + 50e3 * b, echoes=(),
                            f_center=150e3, n_seg=26, field_at=5 + 10 * b)
        rows.append(x)
        truth.append(t)
    n = min(r.size for r in rows)
    fe = vsb.vsb_front_end(np.stack([r[:n] for r in rows]), fs, f_center=150e3)
    check_front_end(fe, truth, fs, echoes=False)
    assert np.all(np.isnan(np.asarray(fe.echo_delay_us)))
    assert np.all(np.asarray(fe.mer_db) > 18.0)
    assert np.all(np.abs(np.asarray(fe.pilot_level) - PILOT_SYNTH) < 0.15)


def test_front_end_noise_only():
    rng = np.random.default_rng(29)
    fs = 12.5e6
    x = ((rng.standard_normal((2, 30000)) + 1j * rng.standard_normal((2, 30000))) / math.sqrt(2)).astype(np.complex64)
    fe = vsb.vsb_front_end(x, fs)
    assert not np.any(np.asarray(fe.field_found))
    assert np.all(np.asarray(fe.field_parity) == -1)
    assert np.all(np.asarray(fe.comb_z) < 4.0)                 # cross-validated: N(0, 1) for noise
    assert np.all(np.abs(np.asarray(fe.comb_coherence)) < 0.8)
    assert np.all(np.asarray(fe.pilot.snr_db) < 6.0)


def test_pilot_search_alone():
    rng = np.random.default_rng(31)
    x, t = make_capture(12.5e6, rng, df=41.7e3, n_seg=14, field_at=3)
    pl = vsb.pilot_search(x, 12.5e6)
    assert abs(float(pl.offset_hz) - 41.7e3) < 20.0
    assert abs(float(pl.freq_hz) - (vsb.pilot_nominal_hz() + 41.7e3)) < 20.0
    assert float(pl.phase_rms) < 0.1


# ============================================================================================ GPU == CPU
@pytest.mark.gpu
def test_front_end_gpu_matches_cpu(cp):
    rng = np.random.default_rng(37)
    fs = 12.5e6
    X, truth = make_batch(fs, rng)
    a = vsb.vsb_front_end(X, fs)
    g = vsb.vsb_front_end(cp.asarray(X), fs)
    for k in ("field_found", "field_segment", "field_parity"):
        np.testing.assert_array_equal(cp.asnumpy(getattr(g, k)), np.asarray(getattr(a, k)), err_msg=k)
    assert g.n_segments == a.n_segments
    np.testing.assert_allclose(cp.asnumpy(g.pilot_offset_hz), a.pilot_offset_hz, atol=0.05)
    np.testing.assert_allclose(cp.asnumpy(g.seg_start), a.seg_start, atol=2e-3)
    np.testing.assert_allclose(cp.asnumpy(g.field_start), a.field_start, atol=2e-3)
    np.testing.assert_allclose(cp.asnumpy(g.clock_ppm), a.clock_ppm, atol=0.2)
    np.testing.assert_allclose(cp.asnumpy(g.pn511_corr), a.pn511_corr, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(g.echo_delay_us), a.echo_delay_us, atol=1e-3, equal_nan=True)
    np.testing.assert_allclose(cp.asnumpy(g.echo_rel_db), a.echo_rel_db, atol=0.05, equal_nan=True)
    np.testing.assert_allclose(cp.asnumpy(g.mer_db), a.mer_db, atol=0.05)
    np.testing.assert_allclose(cp.asnumpy(g.symbols), a.symbols, atol=5e-3 * float(np.abs(a.symbols).max()))
    check_front_end(a, truth, fs)
