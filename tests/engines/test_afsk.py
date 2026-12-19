"""Tests of nacw.core.dsp.afsk: non-coherent AFSK demodulation with fractional-period timing recovery, and the
LSB-first byte framing helpers (EAS / SAME).

Constants: Bell 202 mark 1200 Hz, space 2200 Hz, 1200 baud (catalog record aprs_ax25_1200). SAME (catalog record
eas_same_afsk): bit 1.92 ms, mark = 4 cycles and space = 3 cycles per bit, LSB first, no start / stop bits,
preamble 0xAB x 16 then 'ZCZC'. The tests use the exact derived values baud = 1 / 1.92e-3 = 520.8333 Bd,
mark = 4 baud = 2083.333 Hz, space = 3 baud = 1562.5 Hz, and check the catalog's rounded values (2083.3 Hz,
520.83 Bd) decode too.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.dsp import afsk

SAME_BAUD = 1.0 / 1.92e-3
SAME_MARK = 4.0 * SAME_BAUD
SAME_SPACE = 3.0 * SAME_BAUD
HEADER = b"ZCZC-WXR-TOR-048453+0030-3211800-KEWX/NWS-"
LONG_HEADER = ("ZCZC-WXR-TOR-" + "-".join("0484%02d" % i for i in range(31)) + "+0030-3211800-KEWX/NWS-").encode()
SYNC = afsk.byte_pattern_bits(b"\xab" * 4 + b"ZCZC")        # last 4 preamble bytes + header start
HDR_OFF = 32                                                # the header (from "ZCZC") starts 4 bytes into SYNC


def fsk_audio(bits, fs, mark, space, baud, t0, n_total, amp=1.0, amp_space=None, phase0=0.0):
    """Phase-continuous binary FSK (1 = mark): bit k occupies t in [t0 + k / baud, t0 + (k + 1) / baud)."""
    n = np.arange(n_total)
    k = np.floor((n / fs - t0) * baud).astype(np.int64)
    inside = (k >= 0) & (k < len(bits))
    b = np.asarray(bits)[np.clip(k, 0, len(bits) - 1)]
    f = np.where(inside, np.where(b == 1, mark, space), 0.0)
    ph = 2 * np.pi * np.cumsum(f) / fs + phase0
    a = np.where(b == 1, amp, amp if amp_space is None else amp_space)
    return (a * np.cos(ph) * inside).astype(np.float32)


def noise(n, fs, baud, ebn0_db, rng, amp=1.0):
    """White noise for a given Eb/N0 of a tone of amplitude amp (Eb = amp^2 / 2 / baud, N0 = 2 sigma^2 / fs)."""
    sigma = amp * math.sqrt(fs / (4 * baud * 10 ** (ebn0_db / 10)))
    return (sigma * rng.standard_normal(n)).astype(np.float32)


def same_burst(header, fs, rng, ebn0_db=16.0, baud=SAME_BAUD, lead=None, tail=0.05):
    data = b"\xab" * 16 + header
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    t0 = rng.uniform(0.02, 0.2) if lead is None else lead
    n = int((t0 + len(bits) / baud + tail) * fs)
    x = fsk_audio(bits, fs, 4 * baud, 3 * baud, baud, t0, n, phase0=rng.uniform(0, 2 * np.pi))
    return x + noise(n, fs, SAME_BAUD, ebn0_db, rng), bits, t0


def decode_same(r, n_bytes):
    pos, n_err = afsk.find_preamble(r.bits, SYNC, max_err=2, count=r.count)
    hdr, n_ok = afsk.bytes_lsb_first(r.bits, start=pos + HDR_OFF, n_bytes=n_bytes, count=r.count)
    return pos, n_err, hdr, n_ok


def aligned(r, t0, fs, n):
    """The demodulated bits that line up with transmitted bits 0..n-1 (row of a 1-row result)."""
    off = int(round((t0 * fs - float(r.phase)) / float(r.sps)))
    return r.bits[off: off + n], off


# ============================================================================================ Bell 202
@pytest.mark.parametrize("fs", [48000.0, 22050.0])          # 40 and 18.375 samples per bit
def test_bell202_random_bits_several_snrs(fs):
    rng = np.random.default_rng(1)
    baud = 1200.0
    results = {}
    for ebn0 in (30.0, 18.0, 10.0):
        errs = 0
        for trial in range(4):
            bits = rng.integers(0, 2, 500).astype(np.uint8)
            t0 = rng.uniform(0.001, 0.01)
            n = int((t0 + 500 / baud + 0.004) * fs)
            x = fsk_audio(bits, fs, 1200.0, 2200.0, baud, t0, n, phase0=rng.uniform(0, 2 * np.pi))
            x = x + noise(n, fs, baud, ebn0, rng)
            r = afsk.afsk_demod(x, fs, 1200.0, 2200.0, baud)
            got, off = aligned(r, t0, fs, 500)
            assert got.size == 500 and off >= 0
            errs += int(np.sum(got != bits))
            T = fs / baud
            ph_err = ((float(r.phase) - t0 * fs + T / 2) % T) - T / 2
            if ebn0 >= 18:
                assert abs(ph_err) < 0.08 * T, ph_err          # bit start found to within a few samples
                assert abs(float(r.baud) / baud - 1) < 2e-3
        results[ebn0] = errs / 2000
    assert results[30.0] == 0 and results[18.0] == 0
    assert results[10.0] < 0.02                               # non-coherent FSK at Eb/N0 10 dB: a few 1e-3


def test_result_fields_shapes_and_counts():
    rng = np.random.default_rng(2)
    fs, baud = 22050.0, 1200.0
    bits = rng.integers(0, 2, 200).astype(np.uint8)
    x = np.stack([fsk_audio(bits, fs, 1200, 2200, baud, 0.002 * (i + 1), 4000) for i in range(6)]).reshape(2, 3, 4000)
    r = afsk.afsk_demod(x, fs, 1200, 2200, baud, track=False)
    assert r.soft.shape[:2] == (2, 3) and r.soft.dtype == np.float32
    assert r.count.shape == (2, 3) and r.phase.shape == (2, 3) and r.eye.shape == (2, 3)
    assert r.bit_start.shape == r.soft.shape and r.bits.dtype == np.uint8
    T = fs / baud
    np.testing.assert_allclose(r.sps, T)
    assert np.all((r.phase >= 0) & (r.phase < T))
    # count: every counted window lies inside the row, and one more would not
    last = r.phase + (r.count - 1) * T
    assert np.all(last + T <= 4000 + 1e-6) and np.all(last + 2 * T > 4000)
    k = np.arange(r.soft.shape[-1])
    pad = k[None, None, :] >= r.count[..., None]
    assert np.all(r.soft[pad] == 0) and np.all(np.isnan(r.bit_start[pad]))
    np.testing.assert_allclose(r.bit_start[~pad], (r.phase[..., None] + k * T)[~pad])
    assert np.all(np.abs(r.soft) <= 1) and np.all(r.eye > 0.8)
    r2 = afsk.afsk_demod(x, fs, 1200, 2200, baud, track=False, n_bits=50)
    assert r2.soft.shape == (2, 3, 50) and np.all(r2.count == 50)
    np.testing.assert_array_equal(r2.soft, r.soft[..., :50])


def test_discriminator_range_sign_and_fractional_window():
    fs, baud = 22050.0, 1200.0
    bits = np.array([1] * 20 + [0] * 20, dtype=np.uint8)
    x = fsk_audio(bits, fs, 1200, 2200, baud, 0.0, int(40 * fs / baud))
    d = afsk.afsk_discriminator(x, fs, 1200, 2200, baud)
    assert d.shape == x.shape and d.dtype == np.float32 and np.all(np.abs(d) <= 1)
    T = fs / baud
    assert np.all(d[int(2 * T): int(17 * T)] > 0.8) and np.all(d[int(22 * T): int(37 * T)] < -0.8)
    # complex input at the positive tone frequencies gives the same decisions
    n = np.arange(x.size)
    k = np.minimum((n / T).astype(int), 39)
    ph = 2 * np.pi * np.cumsum(np.where(bits[k] == 1, 1200.0, 2200.0)) / fs
    dc = afsk.afsk_discriminator(np.exp(1j * ph).astype(np.complex64), fs, 1200, 2200, baud)
    assert np.all(dc[int(2 * T): int(17 * T)] > 0.9) and np.all(dc[int(22 * T): int(37 * T)] < -0.9)


def test_twist_balance_helps():
    rng = np.random.default_rng(3)
    fs = 48000.0
    errs = {False: 0, True: 0}
    for trial in range(4):
        bits = rng.integers(0, 2, 500).astype(np.uint8)
        t0 = rng.uniform(0.002, 0.01)
        n = int((t0 + 0.42) * fs)
        x = fsk_audio(bits, fs, 1200, 2200, 1200, t0, n, amp=1.0, amp_space=0.3, phase0=rng.uniform(0, 6.28))
        x = x + noise(n, fs, 1200, 18.0, rng)
        for bal in (False, True):
            got, _ = aligned(afsk.afsk_demod(x, fs, 1200, 2200, 1200, balance=bal, track=False), t0, fs, 500)
            errs[bal] += int(np.sum(got != bits))
    assert errs[True] < errs[False]
    assert errs[True] / 2000 < 0.01


def test_noise_rows_keep_nominal_rate_and_short_rows_are_empty():
    x = np.random.default_rng(10).standard_normal((6, 24000)).astype(np.float32)
    r = afsk.afsk_demod(x, 48000.0, 1200, 2200, 1200)
    np.testing.assert_array_equal(r.baud, 1200.0)            # incoherent block rotation: no rate estimate
    assert np.all(np.abs(r.eye - 0.5) < 0.1)                  # |d| of noise alone is about uniform on [0, 1]
    r0 = afsk.afsk_demod(np.zeros((2, 30), np.float32), 48000.0, 1200, 2200, 1200)   # shorter than one bit
    assert r0.soft.shape == (2, 0) and np.all(r0.count == 0)


# ============================================================================================ SAME
@pytest.mark.parametrize("fs", [48000.0, 24000.0])           # 92.16 and 46.08 samples per bit
def test_same_header_decodes_exactly(fs):
    rng = np.random.default_rng(4)
    for trial in range(3):
        x, bits, t0 = same_burst(HEADER, fs, rng, ebn0_db=14.0)
        r = afsk.afsk_demod(x, fs, SAME_MARK, SAME_SPACE, SAME_BAUD)
        pos, n_err, hdr, n_ok = decode_same(r, len(HEADER))
        assert int(pos) >= 0 and int(n_err) == 0
        assert bytes(hdr.tolist()) == HEADER and int(n_ok) == len(HEADER)
        assert abs(float(r.baud) / SAME_BAUD - 1) < 1e-3


def test_same_catalog_rounded_constants_decode():
    rng = np.random.default_rng(5)
    x, _, _ = same_burst(HEADER, 24000.0, rng)
    r = afsk.afsk_demod(x, 24000.0, 2083.3, 1562.5, 520.83)
    _, _, hdr, _ = decode_same(r, len(HEADER))
    assert bytes(hdr.tolist()) == HEADER


def test_same_long_header_with_clock_offset_needs_tracking():
    """268-byte header (31 location codes) sent 0.1 % fast: a fixed grid slips about 2 bits by the end; the
    tracked bit rate decodes it and measures the offset."""
    rng = np.random.default_rng(6)
    fs = 24000.0
    assert len(LONG_HEADER) + 16 == 268
    x, _, _ = same_burst(LONG_HEADER, fs, rng, ebn0_db=16.0, baud=SAME_BAUD * 1.001)
    r = afsk.afsk_demod(x, fs, SAME_MARK, SAME_SPACE, SAME_BAUD, track=True)
    _, _, hdr, _ = decode_same(r, len(LONG_HEADER))
    assert bytes(hdr.tolist()) == LONG_HEADER
    assert abs(float(r.baud) / (SAME_BAUD * 1.001) - 1) < 1e-4
    rf = afsk.afsk_demod(x, fs, SAME_MARK, SAME_SPACE, SAME_BAUD, track=False)
    _, _, hdr_f, _ = decode_same(rf, len(LONG_HEADER))
    assert bytes(hdr_f.tolist()) != LONG_HEADER


def test_per_row_parameters_bell202_and_same_in_one_call():
    rng = np.random.default_rng(7)
    fs = 48000.0
    rows, n_valid, truth = [], [], []
    for kind in ("same", "bell", "same", "bell"):
        if kind == "same":
            x, _, _ = same_burst(HEADER, fs, rng)
            truth.append(("same", None, None))
        else:
            bits = rng.integers(0, 2, 300).astype(np.uint8)
            t0 = rng.uniform(0.002, 0.01)
            n = int((t0 + 300 / 1200 + 0.003) * fs)
            x = fsk_audio(bits, fs, 1200, 2200, 1200, t0, n) + noise(n, fs, 1200, 20.0, rng)
            truth.append(("bell", bits, t0))
        rows.append(x)
        n_valid.append(x.size)
    N = max(n_valid)
    X = np.zeros((4, N), np.float32)
    for i, x in enumerate(rows):
        X[i, : x.size] = x
    mark = np.array([SAME_MARK, 1200, SAME_MARK, 1200])
    space = np.array([SAME_SPACE, 2200, SAME_SPACE, 2200])
    baud = np.array([SAME_BAUD, 1200, SAME_BAUD, 1200])
    r = afsk.afsk_demod(X, fs, mark, space, baud, n_valid=np.array(n_valid))
    np.testing.assert_allclose(r.baud, baud, rtol=2e-3)
    for i, (kind, bits, t0) in enumerate(truth):
        T = fs / baud[i]
        assert float(r.phase[i] + (r.count[i] - 1) * T + T) <= n_valid[i] + 1e-6
        if kind == "same":
            pos, _ = afsk.find_preamble(r.bits[i], SYNC, max_err=2, count=r.count[i])
            hdr, _ = afsk.bytes_lsb_first(r.bits[i], start=int(pos) + HDR_OFF, n_bytes=len(HEADER))
            assert bytes(hdr.tolist()) == HEADER
        else:
            off = int(round((t0 * fs - float(r.phase[i])) / float(r.sps[i])))
            np.testing.assert_array_equal(r.bits[i, off: off + 300], bits)
            assert r.count[i] < r.count.max()                 # the shorter rows stop at their own n_valid


# ============================================================================================ framing helpers
def test_framing_helpers():
    pat = afsk.byte_pattern_bits(b"\xab")
    np.testing.assert_array_equal(pat, [1, 1, 0, 1, 0, 1, 0, 1])            # catalog: on-air 1,1,0,1,0,1,0,1
    np.testing.assert_array_equal(afsk.byte_pattern_bits(b"\xab", order="msb"), [1, 0, 1, 0, 1, 0, 1, 1])
    rng = np.random.default_rng(8)
    payload = b"ZCZC-EAS-RWT"
    bits = np.zeros((3, 200), np.uint8)
    starts = [5, 40, 77]
    for i, s in enumerate(starts):
        bits[i] = rng.integers(0, 2, 200)
        seq = afsk.byte_pattern_bits(b"\xab\xab" + payload)
        bits[i, s: s + seq.size] = seq
    bits[1, 40 + 3] ^= 1                                                    # one error inside row 1's preamble
    target = afsk.byte_pattern_bits(b"\xab\xab" + b"ZCZC")
    pos, n_err = afsk.find_preamble(bits, target, max_err=1)
    np.testing.assert_array_equal(pos, starts)
    np.testing.assert_array_equal(n_err, [0, 1, 0])
    pos0, _ = afsk.find_preamble(bits, target, max_err=0)
    assert pos0[1] == -1 or pos0[1] > 40
    # count limit: a pattern that does not end within count is not reported
    pos_c, _ = afsk.find_preamble(bits, target, max_err=1, count=np.array([200, 200, 77 + 40]))
    assert pos_c[2] == -1 or pos_c[2] + target.size <= 117
    hdr, n_ok = afsk.bytes_lsb_first(bits, start=np.array(starts) + 16, n_bytes=len(payload))
    for i in range(3):
        assert bytes(hdr[i].tolist()) == payload
    np.testing.assert_array_equal(n_ok, len(payload))
    # short rows and negative starts
    hdr2, n2 = afsk.bytes_lsb_first(bits, start=np.array([-1, 190, 21]), n_bytes=4, count=np.array([200, 200, 45]))
    np.testing.assert_array_equal(n2, [0, 1, 3])
    assert np.all(hdr2[0] == 0) and np.all(hdr2[1, 1:] == 0) and hdr2[2, 3] == 0
    hdr3, n3 = afsk.bytes_lsb_first(bits[0], start=0)
    assert hdr3.shape == (25,) and int(n3) == 25
    np.testing.assert_array_equal(hdr3, np.packbits(bits[0], bitorder="little"))


# ============================================================================================ GPU
@pytest.mark.gpu
def test_gpu_afsk_matches_numpy(cp):
    rng = np.random.default_rng(9)
    fs = 24000.0
    rows, nv = [], []
    for kind in ("same", "bell", "same"):
        if kind == "same":
            x, _, _ = same_burst(HEADER, fs, rng)
        else:
            bits = rng.integers(0, 2, 400).astype(np.uint8)
            x = fsk_audio(bits, fs, 1200, 2200, 1200, 0.004, int(0.35 * fs)) + noise(int(0.35 * fs), fs, 1200, 15, rng)
        rows.append(x)
        nv.append(x.size)
    X = np.zeros((3, max(nv)), np.float32)
    for i, x in enumerate(rows):
        X[i, : x.size] = x
    mark = np.array([SAME_MARK, 1200, SAME_MARK])
    space = np.array([SAME_SPACE, 2200, SAME_SPACE])
    baud = np.array([SAME_BAUD, 1200, SAME_BAUD])
    for track, bal in ((True, False), (False, True)):
        rn = afsk.afsk_demod(X, fs, mark, space, baud, n_valid=np.array(nv), track=track, balance=bal)
        rg = afsk.afsk_demod(cp.asarray(X), fs, cp.asarray(mark), cp.asarray(space), cp.asarray(baud),
                             n_valid=cp.asarray(nv), track=track, balance=bal)
        assert isinstance(rg.soft, cp.ndarray)
        np.testing.assert_array_equal(cp.asnumpy(rg.count), rn.count)
        np.testing.assert_allclose(cp.asnumpy(rg.phase), rn.phase, atol=1e-3)
        np.testing.assert_allclose(cp.asnumpy(rg.baud), rn.baud, rtol=1e-5)
        # float32 reductions are ordered differently on the GPU: phases agree to ~1e-4 samples, soft bits to ~1e-4
        np.testing.assert_allclose(cp.asnumpy(rg.soft), rn.soft, atol=1e-3)
        sure = np.abs(rn.soft) > 2e-3
        np.testing.assert_array_equal(cp.asnumpy(rg.bits)[sure], rn.bits[sure])
        dn = afsk.afsk_discriminator(X, fs, mark, space, baud, n_valid=np.array(nv), balance=bal)
        dg = afsk.afsk_discriminator(cp.asarray(X), fs, mark, space, baud, n_valid=np.array(nv), balance=bal)
        np.testing.assert_allclose(cp.asnumpy(dg), dn, atol=1e-5)
    pos_n, err_n = afsk.find_preamble(rn.bits, SYNC, max_err=2, count=rn.count)
    pos_g, err_g = afsk.find_preamble(cp.asarray(rn.bits), cp.asarray(SYNC), max_err=2, count=cp.asarray(rn.count))
    np.testing.assert_array_equal(cp.asnumpy(pos_g), pos_n)
    np.testing.assert_array_equal(cp.asnumpy(err_g), err_n)
    hb_n, nb_n = afsk.bytes_lsb_first(rn.bits, start=pos_n + HDR_OFF, n_bytes=len(HEADER), count=rn.count)
    hb_g, nb_g = afsk.bytes_lsb_first(cp.asarray(rn.bits), start=cp.asarray(pos_n + HDR_OFF), n_bytes=len(HEADER),
                                      count=cp.asarray(rn.count))
    np.testing.assert_array_equal(cp.asnumpy(hb_g), hb_n)
    np.testing.assert_array_equal(cp.asnumpy(nb_g), nb_n)
    assert bytes(hb_n[0].tolist()) == HEADER and bytes(hb_n[2].tolist()) == HEADER
