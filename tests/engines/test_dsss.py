"""Tests of nacw.core.dsp.dsss: code templates, the generic despread / peak-train tracker, and the 802.11b
1 / 2 Mbit/s receiver.

Everything is synthesised here:
* chips are rectangular pulses smoothed by a Gaussian (sigma = 0.2 chip; erf edges), evaluated at the exact
  sample instants, so the sample rate need not be a multiple of the chip rate (20 / 22 / 25 MSps for 11 Mchip/s)
  and a chip-clock error (ppm) and a fractional start are exact;
* 802.11b PPDUs: long preamble = 128 ones, SFD 0xF3A0 LSB first, PLCP header (`dsss_plcp.plcp_header_pack`), all
  DBPSK; short preamble = 56 zeros, SFD 0x05CF, header DQPSK; payload DBPSK (1 Mbit/s) or DQPSK (2 Mbit/s); the
  whole bit stream scrambled with `seq.wifi.scramble_selfsync` from an ARBITRARY non-zero state (the standard's
  preamble seeds are unverified in the catalog and a self-synchronising descrambler does not need them);
  differential encoding with the `qam` 80211b tables; Barker-11 spreading from `seq.wifi.barker11`;
* channel: carrier offset, fractional timing, chip-clock error, complex white noise.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import erf

from nacw.core.dsp import dsss, qam
from nacw.core.wifi import dsss_plcp

pytest.importorskip("nacw.core.seq")
from nacw.core.seq import lfsr, wifi  # noqa: E402

CATALOG_BARKER = "+1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1"     # catalog wifi_80211b_dsss lut.spreading.code


# ============================================================================================ synthesis
def chip_wave(chips, chip_rate, fs, n0, ppm, N, sigma=0.2):
    """Complex samples x[n] = sum_k chips[k] p((n - n0) / spc - k), p = [0, 1) rectangle smoothed by a Gaussian
    of `sigma` chips, spc = fs / (chip_rate (1 + ppm 1e-6))."""
    spc = fs / (chip_rate * (1 + ppm * 1e-6))
    chips = np.asarray(chips, dtype=np.complex128)
    u = (np.arange(N) - n0) / spc
    k0 = np.floor(u).astype(np.int64)
    x = np.zeros(N, dtype=np.complex128)
    s2 = sigma * math.sqrt(2.0)
    for j in range(-2, 3):
        k = k0 + j
        ok = (k >= 0) & (k < chips.size)
        t = u - k
        p = 0.5 * (erf(t / s2) - erf((t - 1.0) / s2))
        x += np.where(ok, chips[np.clip(k, 0, chips.size - 1)] * p, 0.0)
    return x


def add_channel(x, fs, cfo, snr_db, rng, phase=0.0):
    n = np.arange(x.size)
    y = x * np.exp(1j * (2 * np.pi * cfo * n / fs + phase))
    s = 10 ** (-snr_db / 20.0) / math.sqrt(2.0)
    return (y + s * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))).astype(np.complex64)


DQ = qam.dpsk_table("80211b_dqpsk")


def ppdu_symbols(preamble, signal, payload_bits, state):
    """Differentially encoded 802.11b PPDU symbols (unit magnitude) and the header fields."""
    rate = {0x0A: 1, 0x14: 2}[signal]
    length_us = payload_bits.size // rate
    hdr = np.asarray(dsss_plcp.plcp_header_pack(signal, length_us))
    if preamble == "long":
        pre = np.concatenate([np.ones(128, np.uint8), np.asarray(dsss_plcp.sfd_bits(False))])
    else:
        pre = np.concatenate([np.zeros(56, np.uint8), np.asarray(dsss_plcp.sfd_bits(True))])
    bits = np.concatenate([pre, hdr, payload_bits]).astype(np.uint8)
    s = np.asarray(wifi.scramble_selfsync(bits, state=state)).astype(np.int64)
    n_pre = pre.size
    hdr_dq = preamble == "short"
    d = []
    i = 0
    seg = [(n_pre, 1), (48, 2 if hdr_dq else 1), (payload_bits.size, rate)]
    for nb, k in seg:
        blk = s[i: i + nb]
        i += nb
        if k == 1:
            d.append(np.pi * blk)
        else:
            g = blk.reshape(-1, 2)
            d.append(DQ[g[:, 0] * 2 + g[:, 1]])
    dph = np.concatenate(d)
    sym = np.exp(1j * (0.7 + np.cumsum(dph)))
    return sym, dict(signal=signal, length_us=length_us, n_sync=128 if preamble == "long" else 56, header=hdr)


def make_ppdu_rows(fs, cases, rng, N=None, snr_db=3.0):
    """cases: (preamble, signal, n_payload_bits, n0, ppm, cfo). Returns (x (B, N) complex64, truths)."""
    barker = np.asarray(wifi.barker11(), dtype=np.float64)
    rows, truth = [], []
    for preamble, signal, nbits, n0, ppm, cfo in cases:
        pay = rng.integers(0, 2, nbits).astype(np.uint8)
        sym, t = ppdu_symbols(preamble, signal, pay, state=int(rng.integers(1, 128)))
        chips = (sym[:, None] * barker[None, :]).ravel()
        spc = fs / (11e6 * (1 + ppm * 1e-6))
        n_need = int(n0 + chips.size * spc) + 200
        rows.append((chips, n0, ppm, cfo, n_need))
        t.update(payload=pay, n0=n0, ppm=ppm, cfo=cfo, P=11 * spc,
                 sfd_time=n0 + t["n_sync"] * 11 * spc)
        truth.append(t)
    N = N or max(r[-1] for r in rows)
    X = np.stack([add_channel(chip_wave(c, 11e6, fs, n0, ppm, N), fs, cfo, snr_db, rng, phase=rng.uniform(0, 6))
                  for c, n0, ppm, cfo, _ in rows])
    return X, truth


CASES = [  # preamble, SIGNAL, payload bits, start sample, chip ppm, CFO Hz  (PPDUs of 0.6 .. 0.9 ms)
    ("long", 0x0A, 640, 333.3, 25.0, 50e3),
    ("long", 0x14, 1024, 71.8, -25.0, -50e3),
    ("short", 0x14, 1280, 517.2, 12.0, 31e3),
    ("long", 0x0A, 400, 1210.6, -8.0, -120e3),
]


def check_rx(rx, truth, fs):
    for b, t in enumerate(truth):
        assert bool(rx.sfd_found[b]), b
        assert int(rx.preamble[b]) == (1 if t["n_sync"] == 128 else 2), b
        assert abs(float(rx.sfd_time[b]) - t["sfd_time"]) < 0.3, (b, float(rx.sfd_time[b]), t["sfd_time"])
        assert bool(rx.header["crc_ok"][b]), b
        assert int(rx.header["signal"][b]) == t["signal"]
        assert int(rx.header["length_us"][b]) == t["length_us"]
        np.testing.assert_array_equal(np.asarray(rx.header_bits[b]), t["header"])
        nb = int(rx.payload_nbits[b])
        assert nb == t["payload"].size, b
        np.testing.assert_array_equal(np.asarray(rx.payload_bits[b, :nb]), t["payload"])
        assert bool(rx.payload_supported[b]) and bool(rx.payload_complete[b])
        assert abs(float(rx.cfo_hz[b]) - t["cfo"]) < 2.5e3, (b, float(rx.cfo_hz[b]), t["cfo"])
        assert abs(float(rx.track.chip_rate_ppm[b]) - t["ppm"]) < 10.0, (b, float(rx.track.chip_rate_ppm[b]))
        pt = t["sfd_time"] + (16 + (48 if t["n_sync"] == 128 else 24)) * t["P"]
        assert abs(float(rx.payload_time[b]) - pt) < 0.5
        assert float(rx.snr_db[b]) > 10.0


# ============================================================================================ templates
def test_barker_matches_catalog():
    want = np.array([float(v) for v in CATALOG_BARKER.split()], dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(wifi.barker11()), want)
    np.testing.assert_array_equal(np.asarray(dsss.barker11()), want)


def test_template_integer_and_fractional_spc():
    b = np.asarray(wifi.barker11(), dtype=np.float64)
    t = dsss.code_template(b, 11e6, 22e6)
    assert t.period == 22.0 and t.lead == 0.5 and t.taps.size == 22
    np.testing.assert_allclose(t.taps.real, np.repeat(b, 2), atol=1e-6)    # box average of whole chips
    t20 = dsss.code_template(b, 11e6, 20e6)
    assert t20.period == pytest.approx(20.0) and t20.taps.size == 20
    # the box average preserves the waveform's integral: sum(taps) = sum(chips) * samples per chip
    assert float(t20.taps.real.sum()) == pytest.approx(b.sum() * 20 / 11, abs=1e-3)
    assert np.all(np.abs(t20.taps) <= 1.0 + 1e-6)
    # half-sine O-QPSK template: odd chips on Q, support two chips
    c = dsss.oqpsk_code(np.array([1, 0, 1, 1]))
    np.testing.assert_allclose(c, [1, -1j, 1, 1j])
    th = dsss.code_template(c, 2e6, 8e6, pulse="half_sine")
    assert th.period == 16.0 and th.taps.size == 20                        # (4 - 1 + 2) chips * 4 samples


# ============================================================================================ generic despread
def test_despread_m_sequence_fractional_period():
    """Length-31 m-sequence (x^5 + x^2 + 1) at 2.6 Mchip/s, fs = 10 MSps: 119.23 samples per period."""
    m = np.asarray(lfsr.m_sequence(0b100101)).astype(np.int64)
    assert m.size == 31 and m.sum() == 16                                  # balanced m-sequence
    code = 1.0 - 2.0 * m
    ac = np.array([np.dot(code, np.roll(code, k)) for k in range(31)])
    assert ac[0] == 31 and np.all(ac[1:] == -1)                           # two-valued periodic autocorrelation
    rng = np.random.default_rng(11)
    fs, rc = 10e6, 2.6e6
    rows, tru = [], []
    for ppm, n0 in ((20.0, 37.4), (-15.0, 250.9), (0.0, 5.2)):
        d = rng.integers(0, 2, 150)
        sym = np.exp(1j * np.pi * np.cumsum(d))
        N = int(150 * 31 * fs / rc) + 600
        x = add_channel(chip_wave((sym[:, None] * code[None, :]).ravel(), rc, fs, n0, ppm, N), fs, 1.5e3, 0.0, rng)
        rows.append(x)
        tru.append((n0, ppm, d))
    tr = dsss.despread_code(np.stack(rows), code, rc, fs, block=8)
    for b, (n0, ppm, d) in enumerate(tru):
        r = tr.row(b)
        P = 31 * fs / (rc * (1 + ppm * 1e-6))
        k = np.rint((r["times"] - n0) / P).astype(np.int64)
        inb = (k >= 0) & (k < d.size)
        assert inb.sum() == d.size
        assert np.all(np.diff(k) == 1)
        assert np.max(np.abs(r["times"][inb] - (n0 + k[inb] * P))) < 0.15
        y = r["symbols"][inb]
        dec = (np.real(y[1:] * np.conj(y[:-1])) < 0).astype(np.int64)
        np.testing.assert_array_equal(dec, d[1:])
        assert abs(r["chip_rate_ppm"] - ppm) < 6.0
        assert r["pmr"] > 10.0
    assert tr.symbols.shape[0] == 3 and tr.count.shape == (3,)


def test_despread_linear_and_block_tracking_long_burst():
    """12 ms of Barker at 80 ppm chip error: a fixed-period fold would smear by 21 samples."""
    rng = np.random.default_rng(2)
    fs = 22e6
    b = np.asarray(wifi.barker11(), dtype=np.float64)
    n = 12000
    sym = np.exp(1j * np.pi * rng.integers(0, 2, n))
    x = add_channel(chip_wave((sym[:, None] * b[None, :]).ravel(), 11e6, fs, 500.3, -80.0, int(fs * 12.2e-3)),
                    fs, 20e3, 0.0, rng)
    P = 22 / (1 - 80e-6)
    for track, tol in (("linear", 0.05), ("block", 0.3)):
        r = dsss.despread_code(x, b, 11e6, fs, block=16, track=track).row(0)
        k = np.rint((r["times"] - 500.3) / P).astype(np.int64)
        inb = (k >= 0) & (k < n)
        assert inb.sum() == n and np.all(np.diff(k[inb]) == 1)
        assert np.max(np.abs(r["times"][inb] - (500.3 + k[inb] * P))) < tol, track
        assert abs(r["chip_rate_ppm"] + 80.0) < 2.0


def test_despread_oqpsk_half_sine():
    """O-QPSK half-sine chips (the 802.15.4 waveform shape) through the generic tracker."""
    rng = np.random.default_rng(4)
    chips = rng.integers(0, 2, 32)
    code = dsss.oqpsk_code(chips)
    fs, rc, n0, nrep = 8e6, 2e6, 21.3, 40
    spc = fs / rc
    full = np.tile(code, nrep)
    N = int(n0 + full.size * spc + 64)
    u = (np.arange(N) - n0) / spc
    x = np.zeros(N, dtype=np.complex128)
    k0 = np.floor(u).astype(np.int64)
    for j in range(0, 3):                 # pulse support [k, k + 2) chips
        k = k0 - j
        ok = (k >= 0) & (k < full.size)
        t = u - k
        x += np.where(ok & (t >= 0) & (t < 2), full[np.clip(k, 0, full.size - 1)] * np.sin(np.pi * t / 2), 0)
    x = add_channel(x, fs, 0.0, 6.0, rng)
    r = dsss.despread_code(x, code, rc, fs, pulse="half_sine", block=8).row(0)
    P = 32 * spc
    k = np.rint((r["times"] - n0) / P).astype(np.int64)
    inb = (k >= 0) & (k < nrep)
    assert inb.sum() >= nrep - 1
    assert np.max(np.abs(r["times"][inb] - (n0 + k[inb] * P))) < 0.15


# ============================================================================================ 802.11b
@pytest.mark.parametrize("fs", [22e6, 20e6])
def test_rx_80211b_batch(fs):
    rng = np.random.default_rng(int(fs) % 1000 + 7)
    X, truth = make_ppdu_rows(fs, CASES, rng)
    rx = dsss.rx_80211b(X, fs)
    check_rx(rx, truth, fs)
    assert rx.payload_symbols.shape[0] == len(CASES)


def test_rx_80211b_25msps_and_batch_axes():
    fs = 25e6
    rng = np.random.default_rng(5)
    X, truth = make_ppdu_rows(fs, CASES, rng)
    rx = dsss.rx_80211b(X, fs)
    check_rx(rx, truth, fs)
    rx4 = dsss.rx_80211b(X.reshape(2, 2, -1), fs)
    assert rx4.sfd_found.shape == (2, 2) and rx4.header["crc_ok"].shape == (2, 2)
    np.testing.assert_array_equal(rx4.payload_bits.reshape(4, -1), rx.payload_bits)
    np.testing.assert_array_equal(rx4.header["length_us"].reshape(4), rx.header["length_us"])
    np.testing.assert_allclose(rx4.sfd_time.reshape(4), rx.sfd_time)
    assert rx4.track.symbols.shape[:2] == (2, 2)


def test_rx_80211b_noise_and_soft():
    rng = np.random.default_rng(9)
    fs = 22e6
    X, truth = make_ppdu_rows(fs, CASES[:2], rng)
    noise = add_channel(np.zeros(X.shape[1]), fs, 0.0, 0.0, rng)[None, :]
    rx = dsss.rx_80211b(np.concatenate([X, noise]), fs, soft=True)
    assert not bool(rx.sfd_found[2]) and int(rx.preamble[2]) == 0 and int(rx.payload_nbits[2]) == 0
    assert np.isnan(float(rx.cfo_hz[2]))
    for b in range(2):
        nb = int(rx.payload_nbits[b])
        llr = np.asarray(rx.payload_llr[b, :nb])
        np.testing.assert_array_equal((llr < 0).astype(np.uint8), truth[b]["payload"])
        assert np.all(np.abs(llr) > 0)
    # a capture cut inside the payload: header found, payload flagged incomplete
    cut = X[:1, : int(truth[0]["sfd_time"] + (16 + 48 + 40) * truth[0]["P"])]
    rc = dsss.rx_80211b(cut, fs)
    assert bool(rc.header["crc_ok"][0]) and not bool(rc.payload_complete[0])
    assert 0 < int(rc.payload_nbits[0]) < truth[0]["payload"].size


# ============================================================================================ GPU == CPU
@pytest.mark.gpu
def test_rx_80211b_gpu_matches_cpu(cp):
    rng = np.random.default_rng(21)
    fs = 20e6
    X, truth = make_ppdu_rows(fs, CASES, rng)
    a = dsss.rx_80211b(X, fs, soft=True)
    g = dsss.rx_80211b(cp.asarray(X), fs, soft=True)
    for k in ("sfd_found", "preamble", "sfd_symbol", "payload_bits", "payload_nbits", "header_bits",
              "payload_count", "payload_supported"):
        np.testing.assert_array_equal(cp.asnumpy(getattr(g, k)), np.asarray(getattr(a, k)), err_msg=k)
    for k in ("signal", "length_us", "crc_ok"):
        np.testing.assert_array_equal(cp.asnumpy(g.header[k]), np.asarray(a.header[k]))
    np.testing.assert_allclose(cp.asnumpy(g.sfd_time), a.sfd_time, atol=1e-3)
    np.testing.assert_allclose(cp.asnumpy(g.cfo_hz), a.cfo_hz, atol=5.0)
    np.testing.assert_allclose(cp.asnumpy(g.payload_symbols), a.payload_symbols, atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(cp.asnumpy(g.track.chip_rate_ppm), a.track.chip_rate_ppm, atol=0.05)
    np.testing.assert_allclose(cp.asnumpy(g.snr_db), a.snr_db, atol=0.05)
    check_rx(a, truth, fs)


@pytest.mark.gpu
def test_despread_gpu_matches_cpu(cp):
    rng = np.random.default_rng(3)
    m = np.asarray(lfsr.m_sequence(0b100101)).astype(np.float64)
    code = 1 - 2 * m
    fs, rc = 10e6, 2.6e6
    x = np.stack([add_channel(chip_wave(np.tile(code, 60) * np.repeat(np.exp(1j * np.pi * rng.integers(0, 2, 60)), 31),
                                        rc, fs, n0, 10.0, 7800), fs, 0.0, 3.0, rng) for n0 in (12.5, 77.1)])
    a = dsss.despread_code(x, code, rc, fs, block=8)
    g = dsss.despread_code(cp.asarray(x), code, rc, fs, block=8)
    np.testing.assert_array_equal(cp.asnumpy(g.count), a.count)
    np.testing.assert_allclose(cp.asnumpy(g.times), a.times, atol=1e-3, equal_nan=True)
    np.testing.assert_allclose(cp.asnumpy(g.symbols), a.symbols, atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(cp.asnumpy(g.pmr), a.pmr, rtol=1e-4)
