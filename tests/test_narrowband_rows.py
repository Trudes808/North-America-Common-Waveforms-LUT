"""Phase 8F5/6: the narrowband waveforms' multi-row device path (nacw.core.dsp.fsk_rows and the stages on it).

  * the shared front end over rows of different lengths equals fsk.fsk_front_end / paging_fe.paging_front_end on the host
    (bursts exactly, offsets, DCs and samples to rounding) and each row equals the row alone;
  * the packed sync search equals correlate.hard_pattern_search, window for window;
  * every converted waveform: verify_rows / demod_rows over rows of several lengths, one cut twice and noise rows, equal
    verify_iq / demod_iq on each row alone (structure exactly, log10 Pfa and bits to 1e-6), on NumPy and on CuPy, and
    the device's rows equal the host's under the device rule.

    python -m pytest -q tests/test_narrowband_rows.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.backend import gpu_available, to_host
from nacw.core.capture import SnippetSource
from nacw.core.types import StageRow

from tests._stages import shows

BACKENDS = [pytest.param("numpy"), pytest.param("cupy", marks=pytest.mark.gpu)]
VERIFY = ("p25_phase1", "p25_phase2_tdma_outbound", "dmr", "nxdn", "pocsag", "flex", "dect", "itron_ert", "uat_978", "mode_s_adsb_1090",
          "ieee802154_oqpsk", "lora_us915", "zwave_908", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", "nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", "microwave_oven", "neptune_r900", "itron_idm", "zwave_lr_912", "acars_vhf", "air_band_voice", "dme",
          "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "vdl2_136975", "uat_978_ground_uplink",
          "p25_phase1_lsm", "lmr_analog_nbfm", "aprs_ax25_1200", "mdc1200", "ais", "ysf_c4fm", "dstar",
          "dji_ocusync_link", "dji_ocusync_uplink", "dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink", "vor", "ils_localizer", "radiosonde_rs41", "radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6", "vhf_dsc_ch70", "packet_9600_g3ruh", "iem_ifb_fm_stereo", "wireless_mic_uhf")
DEMOD = ("p25_phase1", "p25_phase2_tdma_outbound", "dmr", "nxdn", "pocsag", "flex", "dect", "itron_ert", "uat_978", "mode_s_adsb_1090",
          "ieee802154_oqpsk", "lora_us915", "zwave_908", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", "nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", "neptune_r900", "itron_idm", "zwave_lr_912",
         "p25_phase1_lsm", "lmr_analog_nbfm", "aprs_ax25_1200", "mdc1200", "ais", "ysf_c4fm", "dstar", "dji_droneid_ocusync", "radiosonde_rs41", "radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6", "vhf_dsc_ch70", "packet_9600_g3ruh")
# SNR of the signal rows (dB); three rows in a call are weaker, near the waveform's threshold
SNR = {"lora_us915": 12.0}
# a printed measurement that is a float32 reduction may round to the next unit on the device
UNIT = 1.0


def _cp():
    if not gpu_available():
        pytest.skip("no GPU")
    import cupy
    return cupy


def _on(y, backend):
    return y if backend == "numpy" else _cp().asarray(y)


def cuts(wid: str, n: int = 9, seed: int = 61, frac=(1.0, 0.62, 0.83, 0.35)) -> list:
    """n rows of `wid` as its verifier cuts them: signal at SNR, near its threshold and noise in turn, of several lengths, the
    last row the first one again: [(iq, fs, fc)]."""
    sy, ver = registry.synth(wid), registry.verifier(wid)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n - 1):
        snr = (SNR.get(wid, 22.0), float(sy.verify_min_snr_db) + 1.0, SNR.get(wid, 22.0), -40.0)[i % 4]
        c = sy.case(rng, snr)
        src = SnippetSource(c.iq, c.fs, c.fc_hz)
        fc = ver.centres(type("E", (), {"fc": c.fc_hz, "bw": c.bw_hz, "source": src})())[0]
        y, fs, _ = src.extract(fc, ver.bandwidth_hz, ver.oversample)
        out.append((np.asarray(y)[: int(frac[(i // 2) % len(frac)] * len(y))], fs, fc))
    return out + [out[0]]


def close(a, b, what: str, rel: float = 1e-6, unit: float = 0.0):
    """Equal structure, numbers to `rel` (or `unit`), keys starting with "_" and seconds left out."""
    if isinstance(a, dict):
        ka, kb = ({k for k in x if not str(k).startswith("_") and k != "seconds"} for x in (a, b))
        assert ka == kb, what
        for k in ka:
            close(a[k], b[k], f"{what}.{k}", rel, unit)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{what}[{i}]", rel, unit)
    elif isinstance(a, float) or isinstance(b, float):
        assert (a is None) == (b is None), what
        if a is not None and not (math.isnan(a) and math.isnan(b)):
            assert abs(a - b) <= max(rel * max(1.0, abs(a)), unit), f"{what}: {a} {b}"
    elif isinstance(a, int) and not isinstance(a, bool) and unit:
        assert abs(a - b) <= unit, f"{what}: {a} {b}"
    else:
        assert a == b, f"{what}: {a!r} {b!r}"


def evs(r):
    return [{"t0": e.t0, "t1": e.t1, "f_lo": e.f_lo, "f_hi": e.f_hi, "kind": e.kind, "log10_p": e.log10_p, "bits": e.bits,
             "group": e.group, "stats": e.stats, "identity": e.identity} for e in (r.events or [])]


def same_verify(a, b, what: str):
    assert (a.verified, a.attempted) == (b.verified, b.attempted), what
    assert (a.log10_pfa is None) == (b.log10_pfa is None), what
    if a.log10_pfa is not None:
        assert abs(a.log10_pfa - b.log10_pfa) <= 1e-6 * max(1.0, abs(a.log10_pfa)), (what, a.log10_pfa, b.log10_pfa)
    close(evs(a), evs(b), what + " events")
    close(a.search, b.search, what + " search")
    close(a.measurements, b.measurements, what + " measurements")
    assert a.evidence == b.evidence, what


def same_demod(a, b, what: str):
    k = ("ok", "weak", "n_ok", "n_tried", "payload", "depth", "variant", "evidence", "encryption")
    assert [getattr(a, x) for x in k] == [getattr(b, x) for x in k], what
    assert abs(a.integrity_bits - b.integrity_bits) <= 1e-6 * max(1.0, abs(a.integrity_bits)), what
    close(a.fields, b.fields, what + " fields")
    close(evs(a), evs(b), what + " events")


def run_rows(wid, cs, backend):
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    fs = cs[0][1]
    X = [_on(y, backend) for y, _, _ in cs]
    rows = [StageRow(em=None, fc=fc, n_valid=len(y)) for y, _, fc in cs]
    vs = ver.verify_rows(X, fs, rows)
    for v, (_, _, fc) in zip(vs, cs):
        v.handoff.setdefault("fc_hz", fc)
        v.handoff.setdefault("fs_hz", fs)
    ds = dem.demod_rows(X, fs, [StageRow(em=None, fc=fc, n_valid=len(y), ver=v) for (y, _, fc), v in zip(cs, vs)])
    return vs, ds


def run_alone(wid, cs, backend):
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    vs, ds = [], []
    for y, fs, fc in cs:
        x = _on(y, backend)
        v = ver.verify_iq(x, fs, fc)
        v.handoff.setdefault("fc_hz", fc)
        v.handoff.setdefault("fs_hz", fs)
        vs.append(v)
        ds.append(dem.demod_iq(x, fs, fc, v))
    return vs, ds


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("wid", VERIFY)
def test_rows_equal_rows_alone(wid, backend):
    cs = cuts(wid)
    vs, ds = run_rows(wid, cs, backend)
    va, da = run_alone(wid, cs, backend)
    assert any(shows(wid, v) for v in va) and not all(shows(wid, v) for v in va)
    assert registry.verifier(wid).rows_native and registry.demodulator(wid).rows_native == (wid in DEMOD)
    for i in range(len(cs)):
        same_verify(vs[i], va[i], f"{wid} row {i}")
        same_demod(ds[i], da[i], f"{wid} row {i}")
    if registry.synth(wid).confirm_min_snr_db < 90:
        assert any(d.ok for d in ds)


@pytest.mark.gpu
@pytest.mark.parametrize("wid", VERIFY)
def test_device_rows_equal_the_host(wid):
    """Labels, counts, stats and bits as the host's; log10 Pfa to 0.1; measurements to rounding."""
    _cp()
    cs = cuts(wid, n=13, seed=62)
    vs, ds = run_rows(wid, cs, "cupy")
    vh, dh = run_alone(wid, cs, "numpy")
    for i, (v, h, d, e) in enumerate(zip(vs, vh, ds, dh)):
        what = f"{wid} row {i}"
        assert (v.verified, len(v.events or [])) == (h.verified, len(h.events or [])), what
        assert (v.log10_pfa is None) == (h.log10_pfa is None), what
        if h.log10_pfa is not None:
            assert abs(v.log10_pfa - h.log10_pfa) <= 0.1, what
        close([x.stats for x in v.events or []], [x.stats for x in h.events or []], what + " stats", rel=1e-3)
        close([[x.t0, x.t1] for x in v.events or []], [[x.t0, x.t1] for x in h.events or []], what + " times")
        assert (d.ok, d.weak, d.n_ok, d.n_tried, d.payload, d.depth, d.variant) == \
               (e.ok, e.weak, e.n_ok, e.n_tried, e.payload, e.depth, e.variant), what
        assert abs(d.integrity_bits - e.integrity_bits) <= 0.1 + 1e-4 * abs(e.integrity_bits), what


# ------------------------------------------------------------------------------------------------ the shared front end
def _bursty(rng, n, fs, dev, bursts):
    f = np.repeat(rng.choice([-1, -1 / 3, 1 / 3, 1], n // 10 + 1), 10)[:n] * dev + 0.03 * fs * (rng.random() - 0.5)
    g = np.zeros(n)
    for a, b in bursts:
        g[int(a * n): int(b * n)] = 1
    x = np.exp(2j * np.pi * np.cumsum(f) / fs) * g * rng.uniform(0.5, 3)
    return (x + 0.05 * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)


LENGTHS = [22500, 13001, 9000, 3000, 22499, 400]
BURSTS = [[(0, 1)], [(.1, .3), (.31, .6), (.8, .99)], [(.2, .5)], [], [(.05, .5), (.7, 1)], [(0, 1)]]
FE = dict(fs_out=48e3, pre_cut=20e3, smooth_s=2e-3, min_len_s=10e-3, gap_s=5e-3, post_cut=7.5e3)


@pytest.fixture(scope="module")
def front_rows():
    rng = np.random.default_rng(1)
    return [_bursty(rng, n, 45e3, 1800, b) for n, b in zip(LENGTHS, BURSTS)]


@pytest.mark.gpu
@pytest.mark.parametrize("dc", ["none", "median"])
def test_front_end_rows(front_rows, dc):
    cp = _cp()
    from nacw.core.dsp import fsk
    from nacw.core.dsp import fsk_rows as fr
    X = [cp.asarray(x) for x in front_rows]
    b = fr.front_end_rows(X, LENGTHS, 45e3, dc=dc, **FE)
    s = fr.soft_rows(b.f, b.n, 10)
    for i, x in enumerate(front_rows):
        h, r = fsk.fsk_front_end(x, 45e3, dc=dc, **FE), b.row(i)
        assert (h.n, h.whole) == (r.n, r.whole) and np.array_equal(h.start, r.start) and np.array_equal(h.end, r.end)
        assert abs(h.f_off - r.f_off) < 1e-3 and np.abs(h.dc - r.dc).max(initial=0) < 0.1
        y = to_host(r.y)
        assert np.abs(h.y - y).max() < 1e-4 * np.abs(h.y).max()
        soft = fsk.phases_soft(h.f, 10)
        assert soft.shape == s.row(i).shape and np.median(np.abs(soft - to_host(s.row(i)))) < 0.1
        a = fr.front_end_rows([X[i]], [LENGTHS[i]], 45e3, dc=dc, **FE).row(0)         # the row alone, bit for bit
        assert a.f_off == pytest.approx(r.f_off, abs=1e-9) and np.array_equal(to_host(a.y), y)
        assert np.array_equal(to_host(a.f), to_host(r.f)) and np.array_equal(a.dc, r.dc)


@pytest.mark.gpu
def test_paging_front_end_rows(front_rows):
    cp = _cp()
    from nacw.core.dsp import fsk_rows as fr
    from nacw.core.dsp import paging_fe as pf
    b = fr.paging_front_end_rows([cp.asarray(x) for x in front_rows], LENGTHS, 45e3)
    for i, x in enumerate(front_rows):
        h, r = pf.paging_front_end(x, 45e3), b.row(i)
        assert np.array_equal(h.start, r.start) and np.array_equal(h.end, r.end)
        assert np.abs(h.dc - r.dc).max() < 0.1 and np.median(np.abs(h.f - to_host(r.f))) < 0.1


@pytest.mark.gpu
@pytest.mark.parametrize("m,max_err", [(9, 2), (32, 7), (33, 8), (64, 22), (319, 140)])
def test_sync_hits_equal_the_correlator(front_rows, m, max_err):
    cp = _cp()
    from nacw.core.dsp import fsk_rows as fr
    from nacw.core.dsp.correlate import hard_pattern_search
    from nacw.core.dsp.paging_fe import soft_at
    rng = np.random.default_rng(3)
    f = rng.normal(size=(4, 9000)).astype(np.float32)
    n = np.array([9000, 7001, 5000, 40])
    s = fr.soft_rows(cp.asarray(f), n, 8, 2)
    bank = rng.integers(0, 2, (3, m)).astype(np.uint8)
    t = fr.sync_hits(s, [s.plane("pos")], bank, max_err)
    assert len(t)
    for b in range(4):
        q, bits = t.of(b), to_host(s.row(b)) > 0
        if bits.shape[1] < m:
            assert len(q) == 0
            continue
        hit, err = hard_pattern_search(bits, bank, max_err=max_err)
        p, k, y = np.nonzero(hit)
        o = np.lexsort((k, y, p))
        assert np.array_equal(np.stack([p[o], y[o], k[o], err[p, k, y][o]]), np.stack([q.phase, q.sym, q.pat, q.err]))
    v = fr.fetch(s.windows(t.row, t.phase, t.sym - 20, 200))[0].astype(np.float64)
    for b in range(4):
        i = np.flatnonzero(t.row == b)
        if len(i):
            assert np.array_equal(v[i], soft_at(s.row(b), t.phase[i], t.sym[i] - 20, 200), equal_nan=True)


# ------------------------------------------------------------------------------------------------ batched host decoders
def test_p25_batch_decoders_equal_the_scalar_ones():
    """nid_decode_batch / trellis12_decode_batch against nid_decode / trellis12_decode: clean, corrupted and random words,
    and soft values full of exact ties."""
    from nacw.core.fec import p25_fec as pf
    rng = np.random.default_rng(5)
    w = []
    for i in range(300):
        b = pf.nid_encode(int(rng.integers(0, 4096)), int(rng.choice(pf.VALID_DUIDS))) if i % 5 else rng.integers(0, 2, 64).astype(np.uint8)
        b = b.copy()
        b[rng.choice(64, i % 9, replace=False)] ^= 1
        w.append(b)
    assert pf.nid_decode_batch(np.stack(w)) == [pf.nid_decode(b) for b in w]
    z = []
    for i in range(60):
        s = pf.DIBIT_LEVEL[pf.trellis12_encode(rng.integers(0, 256, 12).astype(np.uint8).tobytes())]
        z.append(s + rng.normal(size=98) * (i % 6) * 0.3 if i % 3 else rng.integers(-3, 4, 98).astype(float))
    assert pf.trellis12_decode_batch(np.stack(z)) == [pf.trellis12_decode(s) for s in z]


def test_bptc_early_exit_is_the_full_decode():
    """bptc_decode returns at once on a word whose checks all hold; corrupted words take the passes as before."""
    from nacw.core.fec import bptc
    rng = np.random.default_rng(6)
    for i in range(60):
        d = rng.integers(0, 2, 96).astype(np.uint8)
        w = bptc.bptc_encode(d)
        w[rng.choice(196, i % 4, replace=False)] ^= 1
        m = bptc.deinterleave(w)
        clean = bptc._checks_ok(m)
        assert clean == (not np.any((bptc._H_ALL @ m.astype(np.float32)).astype(int) & 1))
        got, n, ok = bptc.bptc_decode(w)
        if clean:                                       # the passes would find no word to correct: data as received
            assert (n, ok) == (0, True) and np.array_equal(got, m[bptc._DATA_POS])
            assert all(c.decode(m[p])[1] == 0 for c, p in [(bptc.H15113_2, 1 + 15 * r + np.arange(15)) for r in range(9)]
                       + [(bptc.H1393, 1 + c + 15 * np.arange(13)) for c in range(15)])
        else:
            assert n > 0 or not ok


def test_bch3121_check_batch_equals_the_scalar_check():
    from nacw.core.bits import int_to_bits
    from nacw.core.fec import bch
    rng = np.random.default_rng(7)
    w = [bch.bch3121_codeword(int(v)) for v in rng.integers(0, 1 << 21, 100)]
    w = [v ^ (1 << int(rng.integers(0, 32))) if i % 3 == 0 else v for i, v in enumerate(w)] + [int(v) for v in rng.integers(0, 1 << 32, 3000)]
    got = bch.bch3121_check_batch(np.stack([int_to_bits(v, 32) for v in w]))
    assert got.tolist() == [bch.bch3121_check(v) for v in w] and got.any() and not got.all()


@pytest.mark.gpu
def test_uat_hypotheses_decoded_together_equal_the_scalar_coder():
    """stage3 uat_978._Decoded against uat_fec on every hypothesis: Basic, Long and uplink frames of either polarity with
    0 to t + 2 symbol errors, and noise, at three bit phases."""
    cp = _cp()
    from nacw.core.dsp import fsk_rows as fr
    from nacw.core.fec import uat_fec
    from nacw.stage3_demod.waveforms import uat_978 as d3
    rng = np.random.default_rng(8)
    soft, pat, sym = [], [], []
    for i in range(24):
        kind = ("basic", "long", "uplink", "noise")[i % 4]
        d = {"basic": lambda: bytes([rng.integers(0, 8)] + rng.integers(0, 256, 17).tolist()),
             "long": lambda: bytes([rng.integers(8, 256)] + rng.integers(0, 256, 33).tolist()),
             "uplink": lambda: rng.integers(0, 256, 432).astype(np.uint8).tobytes(), "noise": lambda: b""}[kind]()
        w = np.frombuffer(uat_fec.encode_uplink(d) if kind == "uplink" else uat_fec.encode_adsb(d) if d else b"", dtype=np.uint8).copy()
        for k in rng.choice(len(w), int(rng.integers(0, 9)), replace=False) if len(w) else ():
            w[k] ^= int(rng.integers(1, 256))
        inv = i % 8 >= 4
        b = np.unpackbits(w).astype(float) * 2 - 1
        v = rng.normal(size=(4, 4600)) * 0.3
        v[i % 4, 30: 30 + len(b)] += b * (-1 if inv else 1)
        soft.append(v.astype(np.float32))
        pat.append({False: "uplink", True: "adsb"}[(kind == "uplink") == inv])
        sym.append(30)
    s = fr.SoftRows(cp.asarray(np.stack(soft)), np.full(24, 4600), 4, 1)
    row = np.repeat(np.arange(24), 4)
    ph = np.tile(np.arange(4), 24)
    nb = np.where(row % 5 == 4, 300, 4500)
    dc = np.zeros(len(row))
    dec = d3._Decoded(s, row, ph, np.repeat(sym, 4), dc, [pat[r] for r in row], nb)
    vals = np.stack([soft[r][p, 30: 30 + 4416] for r, p in zip(row, ph)])
    n = 0
    for k in range(len(row)):
        for code, inv in d3._hypotheses(pat[row[k]]):
            if nb[k] < (uat_fec.BASIC_BITS if code == "adsb" else uat_fec.UPLINK_BITS):
                continue
            a, h = dec.decode(k, code, inv, int(nb[k])), d3._host_decode(vals, k, code, inv, int(nb[k]))
            assert (a.kind, a.data, a.errors, a.tried) == (h.kind, h.data, h.errors, h.tried) and abs(a.check_bits - h.check_bits) < 1e-9
            n += bool(h.kind)
    assert n >= 10


@pytest.mark.gpu
@pytest.mark.parametrize("bw,sf", [(125e3, 7), (62.5e3, 5), (62.5e3, 12)])         # the last with low-data-rate optimisation
def test_lora_blind_search_equals_the_host(bw, sf):
    """The unframed packets' hypothesis search: the fused device kernel gives _blind_batch's six numbers on coded symbols, on
    random ones (many tied hypotheses) and on constant runs."""
    cp = _cp()
    from nacw.core.fec import lora as lc
    from nacw.stage2_verify.waveforms import lora_us915 as v2
    from nacw.stage3_demod.waveforms import lora_us915 as d3
    assert v2.ldro(sf, bw) == (sf == 12)
    rng = np.random.default_rng(9)
    M, W = 1 << sf, 60
    am = rng.integers(0, M, (6, v2.GRID, W))
    app = sf - 2 if v2.ldro(sf, bw) else sf
    for r, cr in ((0, 1), (1, 3)):                          # rows of codewords that hold, at an offset
        Lc = 4 + cr
        for b in range((W - 5) // Lc):
            c = rng.integers(0, 2, (app, Lc))
            c0, c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
            par = [c0 ^ c1 ^ c2 ^ c3] if cr == 1 else [c0 ^ c1 ^ c2, c1 ^ c2 ^ c3, c0 ^ c1 ^ c3]
            c[:, 4:] = np.stack(par, axis=1)
            for i in range(Lc):
                g = sum(int(c[q, i]) << (app - 1 - (i - q - 1) % app) for q in range(app))
                s = g
                for k in range(1, sf):
                    s ^= g >> k                              # Gray: g = s ^ (s >> 1)
                am[r, 3, 5 + b * Lc + i] = ((s << (sf - app)) + 11) % M
    am[2] = 4
    ps = [{"row": r, "g": 3, "w0": 5, "n": n} for r, n in ((0, 50), (1, 55), (2, 40), (3, 55), (4, 17), (5, 6))]
    host = d3._blind_batch({"xp": np, "am": {(bw, sf): am}}, ps, bw, sf)
    dev = d3._blind_batch({"xp": cp, "am": {(bw, sf): cp.asarray(am)}}, ps, bw, sf)
    ok = host[:, 5] > 0
    assert ok[0] and ok[1] and not ok[2] and np.array_equal(host[ok], to_host(dev).T[ok])
    assert not to_host(dev).T[~ok, 1:].any() and lc.CHECK_BITS[int(host[0, 1])] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("wid", VERIFY)
def test_degenerate_rows(wid):
    """Silence, a constant tone, a very short cut and plain noise in one device call: nothing raises (a failure would be a
    counted fallback) and every row is judged as on the host."""
    cp = _cp()
    from nacw.core import stage_engine
    ver = registry.verifier(wid)
    fs = cuts(wid, n=2)[0][1]
    rng = np.random.default_rng(10)
    n = int(max(0.04 * fs, 6000))
    noise = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
    Y = [np.zeros(n, dtype=np.complex64), np.exp(0.3j * np.arange(n)).astype(np.complex64), noise[:300], noise]
    rows = [StageRow(em=None, fc=1e8, n_valid=len(y)) for y in Y]
    stage_engine.reset_fallbacks()
    got = ver.verify_rows([cp.asarray(y) for y in Y], fs, rows)
    for i, (y, r) in enumerate(zip(Y, got)):
        h = ver.verify_iq(y, fs, 1e8)
        assert (r.verified, len(r.events or [])) == (h.verified, len(h.events or [])) and not r.evidence.startswith("error"), i
        d = registry.demodulator(wid).demod_iq(cp.asarray(y), fs, 1e8, None)
        e = registry.demodulator(wid).demod_iq(y, fs, 1e8, None)
        assert (d.ok, d.n_ok, d.n_tried) == (e.ok, e.n_ok, e.n_tried), i
    assert stage_engine.fallback_count() == 0
