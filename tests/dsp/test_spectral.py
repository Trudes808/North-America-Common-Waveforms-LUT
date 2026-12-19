"""spectral.py against the frozen legacy `_welch`, `_baseline`, `_lines` and `modulation_features` outputs."""
from __future__ import annotations

import numpy as np
import pytest

import _signals as S
from _helpers import check_input, js, ref
from nacw.core.dsp import spectral as sp

LINE_SETS = {
    "default": dict(fmin=0.0),
    "abs2": dict(fmin=max(50.0, 125e3 / 50.0)),
    "pilot": dict(fmin=20.0, min_snr_db=10.0, max_lines=10),
    "band": dict(fmin=30e3, min_snr_db=6.0, max_lines=6, exclude_dc_hz=1e3),
    "sep": dict(fmin=0.0, max_lines=8, min_sep_hz=2e3),
}


def _inputs():
    """The legacy spectral inputs (same construction as make_refs.spectral_inputs)."""
    out = []
    x, fs = S.tones_in_noise(11)
    out.append(("tones", x, fs, None))
    y, fs = S.psk_signal(12, order=2, f_off=20e3)
    out.append(("bpsk", y, fs, None))
    z1 = (np.abs(y) ** 2).astype(np.float32)
    z1 -= z1.mean()
    out.append(("bpsk_abs2", z1, fs, False))
    out.append(("bpsk_sq", (y * y).astype(np.complex64), fs, None))
    fm, fsf = S.fm_with_pilot(13)
    fi = np.angle(fm[1:] * np.conj(fm[:-1])).astype(np.float32) * (fsf / (2 * np.pi))
    fi -= fi.mean()
    out.append(("fm_disc", fi, fsf, False))
    out.append(("short100", x[:100], 1e6, None))
    out.append(("short300", x[:300], 1e6, None))
    out.append(("odd_len", x[:50001], 1e6, None))
    return out


INPUTS = _inputs()
R = ref("spectral")


def _kw(tag, fs):
    kw = dict(LINE_SETS[tag])
    kw.setdefault("fmax", fs / 2)
    if tag == "band":
        kw["fmax"] = 0.3 * fs
    return kw


@pytest.mark.parametrize("name,z,fs,cin", INPUTS, ids=[i[0] for i in INPUTS])
def test_psd_welch_equals_legacy(name, z, fs, cin):
    check_input(z, R[f"{name}__fp"])
    f, P = sp.psd_welch(z, fs, db=True)
    ends = R[f"{name}__f_ends"]
    assert f.shape[0] == int(ends[0])
    if f.shape[0] > 1:
        assert np.allclose([f[0], f[1], f[-1]], ends[1:], rtol=0, atol=1e-9 * fs)
    Pl = R[f"{name}__P"].astype(np.float64)
    assert P.shape == Pl.shape
    lin, lin_ref = 10 ** (P / 10), 10 ** (Pl / 10)
    assert np.max(np.abs(lin - lin_ref)) <= 2e-6 * np.max(lin_ref)
    strong = Pl > Pl.max() - 50
    assert np.max(np.abs(P - Pl)[strong]) < 2e-4


def test_psd_welch_batch_and_valid_length():
    x, fs = S.tones_in_noise(11)
    xb = np.stack([x, x * 2, x[::-1].copy()])
    f, P = sp.psd_welch(xb, fs)
    for b in range(3):
        _, Pb = sp.psd_welch(xb[b], fs)
        assert np.allclose(P[b], Pb, rtol=1e-6)
    # a row padded with zeros and given its valid length equals the unpadded row with the same segment length
    n = 40000
    pad = np.concatenate([x[:n], np.zeros(len(x) - n, np.complex64)])
    _, Pv = sp.psd_welch(np.stack([x, pad]), fs, nperseg=4096, n_valid=np.array([len(x), n]))
    _, Pr = sp.psd_welch(x[:n], fs, nperseg=4096)
    assert np.allclose(Pv[1], Pr, rtol=1e-5)
    assert np.allclose(Pv[0], sp.psd_welch(x, fs, nperseg=4096)[1], rtol=1e-6)


def test_psd_welch_detrend_matches_scipy():
    import scipy.signal as sps
    x, fs = S.tones_in_noise(11)
    x = x + (3 + 2j)
    f, P = sp.psd_welch(x[None], fs, nperseg=1024, detrend="constant")
    fr, Pr = sps.welch(x, fs=fs, nperseg=1024, return_onesided=False, scaling="density")
    assert np.allclose(P[0], np.fft.fftshift(Pr), rtol=2e-5, atol=1e-12)
    assert np.allclose(f, np.fft.fftshift(fr))


@pytest.mark.parametrize("name,z,fs,cin", [i for i in INPUTS if not i[0].startswith("short")], ids=[i[0] for i in INPUTS if not i[0].startswith("short")])
def test_baseline_equals_legacy(name, z, fs, cin):
    P = R[f"{name}__P"]
    for key in R:
        if key.startswith(f"{name}__base"):
            w = int(key.split("__base")[1])
            got = sp.baseline(P, w)
            assert np.max(np.abs(got - R[key])) < 1e-4, (name, w)
            # the general (per-row w) path gives the same numbers
            got2 = sp.baseline(np.stack([P, P]), np.array([w, w]))
            assert np.max(np.abs(got2[1] - R[key])) < 1e-4


def test_baseline_per_row_widths_and_lengths():
    rng = np.random.default_rng(5)
    P = rng.standard_normal((3, 1000)).astype(np.float32)
    ws, nv = np.array([8, 37, 100]), np.array([1000, 700, 433])
    got = sp.baseline(P, ws, n_valid=nv)
    for b in range(3):
        want = sp.baseline(P[b, : nv[b]], int(ws[b]))
        assert np.allclose(got[b, : nv[b]], want, atol=1e-6)


def _legacy_lines(name, tag):
    return js(R[f"{name}__lines_{tag}"])


def _compare_lines(got, want, df):
    assert len(got) == len(want), (got, want)
    for (fg, sg), (fw, sw) in zip(got, want):
        assert abs(fg - fw) <= 1e-6 * max(abs(fw), 1.0) + 1e-9, (got, want)
        assert abs(sg - sw) <= 0.1 + 1e-9, (got, want)


@pytest.mark.parametrize("name,z,fs,cin", [i for i in INPUTS if not i[0].startswith("short")], ids=[i[0] for i in INPUTS if not i[0].startswith("short")])
@pytest.mark.parametrize("tag", list(LINE_SETS))
def test_find_lines_equals_legacy(name, z, fs, cin, tag):
    f, P = sp.psd_welch(z, fs, db=True)
    fr, sn, ct = sp.find_lines(f, P, **_kw(tag, fs))
    got = sp.lines_row(fr, sn, ct)
    _compare_lines(got, _legacy_lines(name, tag), f[1] - f[0])


def test_find_lines_batch_and_per_row_band():
    """Rows with zero, one and many lines in one batch; per-row bands equal single-row calls."""
    x, fs = S.tones_in_noise(11)
    rng = np.random.default_rng(3)
    noise = S.cnoise(rng, len(x))
    one = noise + S.tone(len(x), 77e3, fs, 2.0)
    xb = np.stack([noise, one, x])
    f, P = sp.psd_welch(xb, fs, db=True)
    fr, sn, ct = sp.find_lines(f, P, 0.0, fs / 2, max_lines=6)
    assert list(ct) == [0, 1, 4]
    assert abs(fr[1, 0] - 77e3) < 2 * (f[1] - f[0])
    for b in range(3):
        fb, sb, cb = sp.find_lines(f, P[b], 0.0, fs / 2, max_lines=6)
        assert sp.lines_row(fb, sb, cb) == sp.lines_row(fr, sn, ct, b)
    lo, hi = np.array([0.0, 60e3, 100e3]), np.array([fs / 2, 100e3, 400e3])
    fr2, sn2, ct2 = sp.find_lines(f, P, lo, hi, max_lines=6)
    for b in range(3):
        fb, sb, cb = sp.find_lines(f, P[b], float(lo[b]), float(hi[b]), max_lines=6)
        assert sp.lines_row(fb, sb, cb) == sp.lines_row(fr2, sn2, ct2, b)


def test_occupied_bw_and_centroid_equal_legacy():
    """obw99 and the centroid of modulation_features. The obw quantile is sensitive at the 1e-6 level: on the
    tones reference the cumulative power crosses 0.995 within 1.2e-6 of the threshold, so storing the legacy
    float64 dB spectrum as float32 alone moves the edge by one bin (61 Hz). Allowed: one bin."""
    for key, (sig, bw, n0) in {"modfeat_bpsk": (S.psk_signal(12, order=2, f_off=20e3), 160e3, 0.01),
                               "modfeat_tones": (S.tones_in_noise(11), 700e3, 1.0)}.items():
        (y, fs) = sig
        want = js(R[key])
        f, P = sp.psd_welch(y, fs, db=True)
        df = float(f[1] - f[0])
        kw = dict(f_lim=1.25 * bw, noise_psd_lin=n0 / fs)
        obw = float(sp.occupied_bw(f, P, **kw))
        cen = float(sp.centroid(f, P, **kw))
        assert abs(obw - want["obw99_hz"]) <= df + 0.06, (key, obw, want["obw99_hz"])
        assert abs(cen - want["centroid_hz"]) <= 0.5, (key, cen, want["centroid_hz"])


@pytest.mark.gpu
def test_spectral_gpu_equal_numpy(cp):
    x, fs = S.tones_in_noise(11)
    y, _ = S.psk_signal(12, order=2, f_off=20e3)
    xb = np.stack([x, y])
    f, P = sp.psd_welch(xb, fs, db=True)
    fg, Pg = sp.psd_welch(cp.asarray(xb), fs, db=True)
    assert np.allclose(cp.asnumpy(fg), f)
    assert np.max(np.abs(cp.asnumpy(Pg) - P)[P > P.max() - 60]) < 1e-3
    for kw in (dict(fmin=0.0, fmax=fs / 2), dict(fmin=30e3, fmax=0.3 * fs, exclude_dc_hz=1e3, max_lines=6)):
        a = sp.find_lines(f, P, **kw)
        b = sp.find_lines(fg, cp.asarray(P), **kw)
        for r in range(2):
            assert sp.lines_row(*a, row=r, ndigits=3) == sp.lines_row(*b, row=r, ndigits=3)
    base = sp.baseline(P, 37)
    assert np.allclose(cp.asnumpy(sp.baseline(cp.asarray(P), 37)), base, atol=1e-5)
    assert np.allclose(cp.asnumpy(sp.baseline(cp.asarray(P), cp.asarray([8, 37]))), sp.baseline(P, np.array([8, 37])), atol=1e-5)
    kw = dict(f_lim=1.25 * 160e3, noise_psd_lin=0.01 / fs)
    o = sp.occupied_bw(f, P, **kw)
    og = sp.occupied_bw(fg, cp.asarray(P), **kw)
    assert np.allclose(cp.asnumpy(og), o, atol=float(f[1] - f[0]) + 1e-6)
    assert np.allclose(cp.asnumpy(sp.centroid(fg, cp.asarray(P), **kw)), sp.centroid(f, P, **kw), rtol=1e-9, atol=1e-3)
