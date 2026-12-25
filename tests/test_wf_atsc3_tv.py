"""ATSC 3.0: the tables on their own, the bootstrap and its bound, the body without a bootstrap, L1 in every mode, several frames together, and the stored recordings."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.atsc3 import body, bootstrap as boot, l1, ldpc, preamble as pre, tables as T
from nacw.core.types import Level
from nacw.pipeline import emitters as em
from nacw.stage3_demod.waveforms import atsc3_tv as s3
from nacw.synth.waveforms import atsc3_tv as tx
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("atsc3_tv"), registry.demodulator("atsc3_tv")
OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")


def _run(y, snr, seed=0, fs=tx.FS):
    c = Case(add_noise(y, fs, 5.83e6, snr, np.random.default_rng(seed)), fs, 575e6, 5.83e6, {}, snr)
    v = V.verify(emission(c))
    return v, D.demod(emission(c), v)


def _synth(duration_s, frame_s=0.055, preamble=None):
    s = tx.Atsc3TvSynth()
    s.duration_s, s.frame_s, s.preamble = duration_s, frame_s, preamble
    return s


# ================================================================================ tables
def test_the_tables_are_what_codes_need():
    t = T.tables()
    for r in t["shortening"]:
        assert sorted(r) == list(range(len(r)))
    for i, r in enumerate(t["parity_groups"]):
        assert sorted(r) == list(range(9 if i < 3 else 18, 45))
    for f, n in enumerate(T.FFTS):
        for sym in range(4):
            h = T.interleaver(f, t["carriers"][f][0] - 500, sym)
            assert np.array_equal(np.sort(h), np.arange(len(h)))
            assert np.array_equal(h, tx.spread(f, len(h), sym))                      # the transmitter's register run
    for row, cells in enumerate(t["preamble_cells"]):                              # the standard's cell counts follow from carriers, pilots and continual pilots
        assert [len(pre.carrier_map(row, c)[2]) for c in range(5)] == cells
    assert len(t["min_time_ms"]) == 31 and len(T.bch_generator()) == 169


def test_ldpc_and_bch_against_the_systematic_encoder():
    rng = np.random.default_rng(1)
    for k in (3240, 6480):
        info = rng.integers(0, 2, (3, k)).astype(np.uint8)
        w = np.stack([tx.ldpc_word(i) for i in info])
        assert ldpc.syndrome_free(w, k).all() and np.array_equal(w, ldpc.encode(info))
        w[0, 17] ^= 1
        assert ldpc.syndrome_free(w, k).tolist() == [False, True, True]
    b = rng.integers(0, 2, 200).tolist()
    word = b + tx.bch_parity(b)
    r = 0
    for v in word:                                                                  # the generator divides the word
        r = r << 1 | v
        if r >> 168 & 1:
            r ^= sum(int(c) << i for i, c in enumerate(T.bch_generator()))
    assert r == 0 and l1.bch_ok(np.array([word], dtype=np.uint8)).all()


def test_crc_and_constant_blocks():
    rng = np.random.default_rng(2)
    b = rng.integers(0, 2, 168).tolist()
    assert l1.crc_ok(np.array([b + tx.crc_bits(b)], dtype=np.uint8)).all()
    zero = np.zeros(168, dtype=np.uint8)
    assert l1.crc32(zero) not in (0, 0xFFFFFFFF)                                    # a block of 200 zeros fails its check
    llr = np.full((1, ldpc.N), 5.0, dtype=np.float32)                               # the all-zero code word: the decoder is content, the block is the scrambler's sequence
    got = l1.decode_words(llr, False, 1, 200)
    assert got["parity"].all() and got["bch"].all() and not got["crc"].any()
    # a block of equal fields with a right check is refused
    c = tx.block_cells([0] * 168 + tx.crc_bits([0] * 168), False, 1)
    s = l1.soft_bits(c[None], np.full((1, 1), 0.1), False, 1)
    got = l1.decode_words(l1.word_llr(s, False, 1, 200), False, 1, 200)
    assert got["bch"].all() and l1.crc_ok(got["bits"]).all() and not got["crc"].any()


@pytest.mark.parametrize("detail,mode", [(False, m) for m in l1.BASIC_MODES] + [(True, m) for m in l1.DETAIL_MODES])
def test_every_l1_mode(detail, mode):
    rng = np.random.default_rng(mode)
    for n in ((200,) if not detail else (400, 1600)):
        b = rng.integers(0, 2, n - 32).tolist()
        b += tx.crc_bits(b)
        c = tx.block_cells(b, detail, mode)
        c = c + 0.05 * (rng.standard_normal(len(c)) + 1j * rng.standard_normal(len(c)))
        assert len(c) * l1.DETAIL_MODES[mode][4 if detail else 4] == len(l1.layout(detail, mode, n)[0]) if detail else True
        got = l1.decode_words(l1.word_llr(l1.soft_bits(c[None], np.full((1, 1), 0.005), detail, mode), detail, mode, n), detail, mode, n)
        assert got["crc"].all() and got["bch"].all() and got["bits"][0].tolist() == b


# ================================================================================ bootstrap
def test_the_channel_plan_is_the_one_of_atsc_1():
    from nacw.core.library import load_library
    from nacw.stage2_verify.waveforms import atsc_tv
    assert T.TV_CHANNELS_HZ == atsc_tv.CHANNEL_CENTRES_HZ and T.CENTRE_RULE == atsc_tv.CENTRE_RULE
    ras = next(e for e in load_library()["entries"] if e["id"] == "atsc3_tv")["raster"]
    for f in T.TV_CHANNELS_HZ:                                                      # every channel is on the record's raster
        assert any((f - o) % 6e6 == 0 for o in [ras["offset_hz"], *ras["more_offsets_hz"]]), f


def test_shifts_are_gray_coded():
    s = [boot.shift_of(b) for b in range(256)]
    assert len(set(s)) == 256 and {v % 8 for v in s} == {4} and s == [tx.gray_shift(b) for b in range(256)]
    assert boot.fields_of((boot.shift_of(0b10001100), boot.shift_of(0b00000010), boot.shift_of(55))) == {
        "wake_up": 2, "min_time_to_next": 3, "system_bandwidth": 0, "bsr_coefficient": 2, "preamble_structure": 55}
    assert T.min_time_ms(3) == (200.0, 250.0) and T.min_time_ms(31) is None


def test_the_transmitter_s_bootstrap_is_the_receiver_s():
    """Made at 6.912 MSps from its carriers, found at 6.144 MSps: all four symbols nearly whole."""
    x = np.concatenate([np.zeros(30000), tx.bootstrap((12, 2, 10)), np.zeros(30000)]).astype(np.complex64)
    x = add_noise(x, tx.FS, 5.83e6, 30.0, np.random.default_rng(0))
    r = boot.search(x[None], tx.FS)[0]
    u, = r["found"]
    assert abs(u.t - 30000 / tx.FS) < 0.2e-6 and u.fields["preamble_structure"] == 10 and min(u.e) > 1.5 * boot.DOF and abs(u.cfo_hz) < 3


@pytest.mark.parametrize("snr", (0.0, 20.0, 35.0))
def test_every_whole_bootstrap_of_a_cut_and_no_other(snr):
    """A frame cut off by the end of the row leaves a ghost 2 kHz and half a millisecond away; at 35 dB the timing between samples moves the figure of a whole one by 10 dB."""
    for seed in range(6):
        r = np.random.default_rng(seed)
        st = tx.Station(r, 0.055)
        y, truth = _synth(0.3).frames(r, echoes=[], station=st)
        u = boot.search(add_noise(y, tx.FS, 5.83e6, snr, r)[None], tx.FS)[0]["found"]
        want = truth["first_bootstrap_s"] + np.arange(10) * st.samples / tx.FS
        want = want[want + boot.LENGTH_S < 0.3 - 1e-5]
        assert len(u) == len(want) and np.allclose([v.t for v in u], want, atol=0.3e-6), (seed, [v.t for v in u], want)


def test_the_bound_of_four_symbols():
    """Sums of the statistic on noise at places chosen beforehand against the tail of four unit exponentials."""
    rng = np.random.default_rng(3)
    n = 4 * boot.NSYM
    y = (rng.standard_normal((1, 3000 * 2990 + n)) + 1j * rng.standard_normal((1, 3000 * 2990 + n))).astype(np.complex64)
    X = np.fft.fft(y, axis=1)                                                       # the band of the bootstrap only, as the search has it
    f = np.fft.fftfreq(X.shape[1], 1 / T.FS_BOOT)
    X[:, np.abs(f) > 0.5 * boot.BAND_HZ] = 0
    y = np.fft.ifft(X, axis=1).astype(np.complex64)
    import scipy.fft as sf
    at = np.arange(3000) * 2990
    e, _, _ = boot._rest(y, np.zeros(3000, dtype=int), at, np.zeros(3000), np, sf)
    assert 0.95 < e[:, 0].mean() < 1.06                                               # unit exponential where nothing was chosen
    for q in (1.0, 2.0, 3.0):
        assert (e[:, 0] > q).mean() < 1.25 * math.exp(-q) + 0.003
    assert np.quantile(e[:, 1:], 0.5) < math.log(256) + 1.0                         # the best of 256 shifts
    assert abs(boot.log10_tail(20.0) - math.log10(math.exp(-20) * (1 + 20 + 200 + 8000 / 6))) < 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_round_trip(seed):
    c = tx.SYNTH.case(np.random.default_rng(seed), 15.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and v.measurements["path"] == "bootstrap" and d.ok and tx.SYNTH.check(c.truth, d), (v.evidence, d.evidence)
    assert d.fields["bsid"] == c.truth["bsid"] and d.integrity_bits > 50
    if v.measurements["bootstraps"] > 1:
        assert v.measurements["fits_signalled_time"] and d.fields["frame_length_fits"]
    assert set(d.fields) <= {*D.open_fields, "fc_hz", "frames", "words_tried", "snr_db", "l1_basic_frames", "time_offset_samples", "l1_detail_bytes", "frame_length_fits", "frames_combined"}


@pytest.mark.slow
@pytest.mark.parametrize("ps", range(160))
def test_every_preamble_structure(ps):
    """Every transform, guard interval, pilot spacing and L1-Basic mode; one to three preamble symbols, one or two subframes, every L1-Detail mode."""
    r = np.random.default_rng(ps)
    st = tx.Station(r, 0.06, preamble=ps, detail_mode=1 + ps % 7, preamble_symbols=1 + (ps % 7 == 3) + (ps % 11 == 5), subframes=1 + (ps % 5 == 2))
    y, truth = _synth(0.17).frames(r, echoes=[] if ps % 2 else [(4.0, 0.4j)], station=st)
    v, d = _run(y, 25.0, ps)
    assert v.verified and d.ok and tx.SYNTH.check(truth, d) and d.fields["bsid"] == truth["bsid"], d.evidence


def test_a_station_too_weak_for_one_frame():
    """Mode 1 at -13 dB: no frame passes by itself, four together do, with a time offset that goes round a millisecond."""
    r = np.random.default_rng(5)
    st = tx.Station(r, 0.055, preamble=10)
    y, truth = _synth(5 * st.samples / tx.FS).frames(r, echoes=[], station=st)
    v, d = _run(y, -13.0, 5)
    assert v.verified and d.ok and d.fields["frames_combined"] >= 4 and d.fields["l1_basic_frames"] == 0 and tx.SYNTH.check(truth, d), d.evidence
    assert 24 < d.integrity_bits < 32
    _, d = _run(add_noise(np.zeros_like(y), tx.FS, 5.83e6, 0.0, r, 1.0), 0.0)         # nothing there: nothing decoded
    assert not d.ok


@pytest.mark.parametrize("wrap", pre.WRAPS)
def test_time_offsets_count_modulo_a_millisecond_or_a_16_bit_word(wrap):
    """The code is linear: a changed time offset flips known bits, whichever way the station counts (one on the air counts modulo 2^16)."""
    r = np.random.default_rng(7)
    base = r.integers(0, 2, 168).tolist()
    base[10] = 1
    frame, w = 1725952, []
    for f in range(4):
        t = (5000 + f * frame) % wrap
        b = base[:4] + [f % 2] + base[5:11] + [t >> (15 - i) & 1 for i in range(16)] + base[27:]
        c = tx.block_cells(b + tx.crc_bits(b), False, 1)
        c = c * math.sqrt(10 ** -1.3) + (r.standard_normal(len(c)) + 1j * r.standard_normal(len(c))) / math.sqrt(2)
        w.append(l1.word_llr(l1.soft_bits(c[None] / math.sqrt(10 ** -1.3), np.full((1, 1), 10 ** 1.3), False, 1), False, 1, 200)[0])
    got = pre.combine(np.stack(w), np.arange(4), frame / T.FS, 1)
    assert got["ok"] and l1.parse_basic(got["bits"])["time_offset"] == 5000 and got["tried"] == pre.STARTS_TRIED + 1
    assert not l1.decode_words(np.stack(w), False, 1, 200)["crc"].all()


# ================================================================================ body
def _body_only(seed, seconds=0.1, snr=3.0, preamble=55):
    """A cut between two bootstraps."""
    r = np.random.default_rng(seed)
    st = tx.Station(r, 2 * seconds, preamble=preamble)
    x = st.frame(r, 0)
    a = 13824 + 20000
    return add_noise(x[a: a + int(seconds * tx.FS)].astype(np.complex64), tx.FS, 5.83e6, snr, r), st


@pytest.mark.parametrize("seed", range(4))
def test_the_body_without_a_bootstrap(seed):
    x, st = _body_only(seed)
    c = Case(x, tx.FS, 575e6, 5.83e6, {}, 3.0)
    v = V.verify(emission(c))
    s = st.sub[0]
    assert v.verified and v.measurements["path"] == "body" and v.measurements["fft"] == tx.NAMES[s["fft"]] and v.measurements["guard"].startswith(f"GI{s['gi']}_"), v.evidence
    d = D.demod(emission(c), v)
    assert not d.ok and "nothing to decode" in d.evidence                           # verified, never confirmed


@pytest.mark.parametrize("Tu", T.FFTS)
def test_noise_that_repeats_after_a_symbol_is_not_a_body(Tu):
    r = np.random.default_rng(Tu)
    p = r.standard_normal(Tu) + 1j * r.standard_normal(Tu)
    x = np.tile(p, -(-700000 // Tu))[:700000].astype(np.complex64)
    q, = body.search(add_noise(x, tx.FS, 5.83e6, 10.0, r)[None], tx.FS)
    assert q["log10_p"] > -3


def test_a_signal_without_noise_is_not_a_body():
    """A constant: whitening leaves rounding errors and two transients, which agree with themselves (10^-22 before the condition on steadiness)."""
    q, = body.search(np.full((1, 1000000), 1 + 1j, dtype=np.complex64), 7.68e6)
    assert q["log10_p"] == 0.0


# ================================================================================ labels
def test_a_spur_in_a_weak_station_s_channel_is_not_the_station():
    """Station 11 dB below the noise at 575 MHz, the receiver's DC spur on its centre (a stored look has exactly this)."""
    P = np.ones(4000)
    P[1980:2021] = 40.0
    sp = em.Spectrum.__new__(em.Spectrum)
    sp.P, sp.df, sp.lo, sp.f0 = P, 5e3, 565e6, 565e6 + 2.5e3
    sp._cum = np.concatenate([[0.0], np.cumsum(P)])

    def station(snr):
        return em.Emitter("atsc3_tv", {"id": "atsc3_tv", "label": "ATSC3_TV"}, 575e6, 572e6, 578e6, Level.CONFIRMED, 1.0, -80.0, 28.0, "search",
                          v=SimpleNamespace(measurements={"path": "bootstrap", "snr_db": snr}), d=SimpleNamespace(fields={"snr_db": snr}))
    assert not em.makes(sp, station(-11.0), 574.96e6, 575.04e6) and em.makes(sp, station(-11.0), 572.5e6, 574.5e6)
    assert not em.makes(sp, station(15.0), 574.96e6, 575.04e6) and em.makes(sp, station(15.0), 572e6, 578e6)
    other = em.Emitter("atsc_tv", {"id": "atsc_tv_uhf"}, 575e6, 572e6, 578e6, Level.CONFIRMED, 1.0, -80.0, 28.0, "search")
    assert em.makes(sp, other, 574.96e6, 575.04e6)                                  # every other waveform as before


# ================================================================================ engines
@pytest.mark.gpu
def test_the_same_on_the_device():
    import cupy as cp
    from nacw.core.types import StageRow
    cases = [tx.SYNTH.case(np.random.default_rng(s), 12.0) for s in range(4)]
    n = min(len(c.iq) for c in cases)
    X = np.stack([c.iq[:n] for c in cases] + [_body_only(1, n / tx.FS)[0][:n]])
    rows = [StageRow(None, 575e6, 0.0, n) for _ in X]
    host, dev = V.verify_rows(X, tx.FS, rows), V.verify_rows(cp.asarray(X), tx.FS, rows)
    for a, b in zip(host, dev):
        assert a.verified == b.verified and a.measurements["path"] == b.measurements["path"] and abs(a.log10_pfa - b.log10_pfa) < 0.01 * abs(a.log10_pfa) + 0.2
        for r in (a, b):
            r.handoff.update(fc_hz=575e6, fs_hz=tx.FS)
    for x, a, b in zip(X, host, dev):
        p, q = D.demod_iq(x, tx.FS, 575e6, a), D.demod_iq(cp.asarray(x), tx.FS, 575e6, b)
        assert p.ok == q.ok and p.n_ok == q.n_ok
        assert {k: v for k, v in p.fields.items() if k != "snr_db"} == {k: v for k, v in q.fields.items() if k != "snr_db"}


# ================================================================================ stored recordings
STATIONS = [("x410_491_2026-11-16/x410_atsc_tv_uhf_354.24-845.76MHz_c600M_r491p52M_g40_ch0", 473e6, "16K GI5_1024", 117.8519, 1.0),
            ("OTA/n320_hdtv_uhf_565-585MHz_c575M_r20M_g55_ch1", 575e6, "8K GI3_512", 249.7037, 1.0)]


@pytest.mark.data
@pytest.mark.parametrize("look,fc,preamble,frame_ms,seconds", STATIONS)
def test_the_two_stations_of_the_stored_recordings(look, fc, preamble, frame_ms, seconds):
    folder = OOD / look
    if not folder.exists():
        pytest.skip("recording not here")
    from nacw.core.channelizer import Channelizer
    ch = Channelizer.from_sigmf(next(folder.glob("*.sigmf-meta")), xp=np, max_samples=10 ** 9)
    y, fs, _ = ch.extract(fc, V.bandwidth_hz, V.oversample)
    v = V.verify_iq(y, fs, fc)
    assert v.verified and v.measurements["fits_signalled_time"] and v.measurements["same_fields"] == v.measurements["bootstraps"]
    v.handoff.update(fc_hz=fc, fs_hz=fs)
    d = D.demod_iq(y, fs, fc, v)
    assert d.ok and d.integrity_bits > 24 and d.fields["preamble"].startswith(preamble) and abs(d.fields["frame_ms"] - frame_ms) < 2e-3
    if fc == 473e6:
        assert d.fields["l1_basic_frames"] == d.fields["frames"] == 9 and d.fields["frame_length_fits"] and d.fields["plps"] == 1
    else:                                                                          # 2 + 20 symbols of 8K; what is left of the frame is 90 whole symbols of the 16K body
        f = d.fields
        left = round(f["frame_ms"] * 1e-3 * T.FS) - 13824 - 22 * (8192 + 512)
        assert f["frames_combined"] == 4 and f["preamble_symbols"] == 2 and f["first_subframe"]["symbols"] == 20 and abs(left - 90 * (16384 + 512)) <= 2
        q, = body.search(y[None], fs)
        assert (q["fft"], q["guard"]) == (1, 3) and q["log10_p"] < -4


def test_the_table_file_names_its_sources():
    t = json.loads((Path(T.__file__).with_name("tables.json")).read_text())
    assert "gr-atsc3" in t["source"] and "min_time_ms" in t["single_source"] and t["zc_root"]["0"] == 137 and t["pn_seed"]["0"][0] == 0x19D
    assert s3.TAI_UTC_S == 37
