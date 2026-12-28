"""LTE-V2X sidelink (cv2x_pc5): what the verifier finds, what the demodulator proves, and what neither lets out.

  * one and several units, 10 and 20 MHz carriers, with and without a synchronisation subframe: every control block found at its place, its CRC passes, the shared channel's width,
    the modulation and coding indices and the pool are the transmitter's;
  * the carrier off the centre of a wide recording, a box on one allocation only, other sample rates; -3 dB on the channel;
  * genuine reference symbols around arbitrary content verify and do not confirm; a repeated word counts once; a constant word is refused;
  * no CRC value, identity or decoded word leaves the stages;
  * (where NACW_SIDELINK_SIGNALS names a folder with them) the sidelink test signals of the srsRAN 4G project, sent by two instruments, a Huawei unit and a commercial chipset: not in this repository;
  * the same fixed sequence in every symbol, or twice a subframe as an LTE uplink has it, is not claimed."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.lte import sidelink as S
from nacw.core.seq.lte import sss_all
from nacw.core.types import Emission, Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import cv2x_pc5 as s2
from nacw.stage3_demod.waveforms import cv2x_pc5 as s3
from nacw.synth.waveforms import cv2x_pc5 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, on_power, resample_complex

FC = 5900e6


def stages(em):
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v)
    return v, d, ladder(0.5, v, d)[0]


def carrier(seed, snr, n_rb=50, f_off=1700.0, **kw):
    rng = np.random.default_rng(seed)
    x, fs, tr = sy.carrier(rng, n_rb, **kw)
    x = np.concatenate([np.zeros(int(0.7e-3 * fs), np.complex64), x, np.zeros(int(0.3e-3 * fs), np.complex64)])
    x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / fs)).astype(np.complex64)
    return Case(add_noise(x, fs, 180e3 * n_rb, snr, rng, on_power(x)), fs, FC, 180e3 * n_rb, tr, snr)


# ------------------------------------------------------------------------------------------------ the sequences and the code, written twice
def test_the_synchronisation_sequence_is_the_standard_s():
    for n in (0, 77, 167, 168, 250, 335):
        for form in (5, 0):
            assert np.array_equal(sy.ssss(n, form), np.asarray(sss_all(form))[3 * (n % 168) + n // 168])


def test_the_control_code_round_trip_and_its_check():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.integers(0, 2, 32)
        b = (sy.interleave(sy.encode(a, 480), 10) + sy.c_seq(510, 480)) % 2
        sym = sy.qpsk(b).reshape(10, 24)
        sym[9] = 0.0                                              # the last symbol is not sent
        got = S._blocks(sym[None, None].astype(np.complex64), [510], 32)[0]
        assert got is not None and np.array_equal(got[0], a) and got[1] == sy.crc16(a)
        sym[:, ::2] = sym[::-1, ::2]
        got = S._blocks(sym[None, None].astype(np.complex64), [510], 32)[0]
        assert got is None or np.array_equal(got[0], a)


@pytest.mark.parametrize("word", (0, 1))
def test_a_constant_word_is_refused(word):
    a = np.full(32, word)
    b = (sy.interleave(sy.encode(a, 480), 10) + sy.c_seq(510, 480)) % 2
    assert S._blocks(sy.qpsk(b).reshape(1, 1, 10, 24).astype(np.complex64), [510], 32) == [None]


def test_allocation_values_of_the_resource_field():
    for n in S.N_SUBCH:
        seen = {}
        for length in range(1, n + 1):
            for start in range(n - length + 1):
                v = sy.riv(length, start, n)
                assert v not in seen and v < 2 ** S.riv_bits(n) and S.riv_length(v, n) == (length, start)
                seen[v] = 1
        assert S.riv_bits(n) == (0 if n == 1 else math.ceil(math.log2(n * (n + 1) / 2)))
    assert [S.riv_bits(n) for n in S.N_SUBCH] == [0, 3, 4, 6, 6, 7, 8]


# ------------------------------------------------------------------------------------------------ the transmitter through both stages
@pytest.mark.parametrize("seed,n_rb,sync,units,snr", [(0, 50, True, 1, 15.0), (1, 100, False, 2, 15.0), (2, 50, False, 3, 10.0), (3, 100, True, 1, 10.0), (4, 50, True, 2, 20.0),
                                                      (5, 100, False, 3, 5.0), (6, 50, False, 1, 0.0), (7, 100, True, 2, 0.0)])
def test_every_block_is_found_and_read(seed, n_rb, sync, units, snr):
    c = carrier(seed, snr, n_rb, sync=sync, units=units)
    v, d, level = stages(emission(c))
    tr = c.truth
    assert v.verified and level == Level.CONFIRMED and d.integrity_bits > 40, (v.evidence, d.evidence)
    ctl = sorted((e for e in d.events if e.kind == "control"), key=lambda e: (e.t0, e.f_lo))
    assert len(ctl) == len(tr["blocks"]) and d.fields["broadcast_blocks"] == len(tr["syncs"])
    for e, b in zip(ctl, tr["blocks"]):
        assert abs(e.t0 - 0.7e-3 - b["t0"]) < 2e-6 and abs(e.t1 - e.t0 - 0.9287e-3) < 1e-6
        lo = FC + (12 * b["rb0"] - 6 * n_rb) * 15e3 + 1700.0
        assert abs(e.f_lo - lo) < 16e3 and abs(e.f_hi - e.f_lo - b["rb"] * 180e3) < 1.0
    f = d.fields
    assert {"subchannels": tr["n_subchannels"], "subchannel_rb": tr["subchannel_rb"]} in f["pools"]
    if "mcs" in f:
        assert sum(f["mcs"].values()) == len(ctl) and set(f["mcs"]) == {b["mcs"] for b in tr["blocks"]}
    assert set(f["shared_channel_rb"]) == {b["shared_rb"] for b in tr["blocks"]}
    if sync:
        assert f["channel_rb"] == n_rb
    assert d.payload == Payload.CLEAR and "shared channel" in d.encryption and "not decoded" in d.encryption


@pytest.mark.parametrize("rate,off", [(50e6, 13.3e6), (62.5e6, -17.21e6), (30e6, 4.4e6)])
def test_off_the_centre_of_a_wide_recording(rate, off):
    """The whole channel's box, then the box of one allocation, in a recording tuned elsewhere."""
    c = carrier(11, 100.0, 50, units=2)
    x = resample_complex(c.iq, c.fs, rate)
    x = (x * np.exp(2j * np.pi * off * np.arange(len(x)) / rate)).astype(np.complex64)
    x = add_noise(x, rate, 9e6, 12.0, np.random.default_rng(5), on_power(c.iq) / 1.0)
    src = SnippetSource(x, rate, FC - off)
    v, d, level = stages(Emission(source=src, f_lo=FC - 4.5e6, f_hi=FC + 4.5e6))
    assert level == Level.CONFIRMED and d.fields["control_blocks"] == len(c.truth["blocks"]), d.evidence
    b = c.truth["blocks"][0]
    lo = FC + (12 * b["rb0"] - 300) * 15e3
    v, d, level = stages(Emission(source=src, f_lo=lo, f_hi=lo + b["rb"] * 180e3))
    mine = [e for e in d.events if abs(e.f_lo - lo) < 20e3]
    assert level == Level.CONFIRMED and len(mine) == sum(x["rb0"] == b["rb0"] for x in c.truth["blocks"])


def test_one_subframe_is_enough_and_a_box_of_it():
    c = carrier(21, 10.0, 50, sent=1, n_sf=3)
    b = c.truth["blocks"][0]
    t0 = 0.7e-3 + b["t0"]
    em = Emission(source=SnippetSource(c.iq, c.fs, FC), f_lo=FC - 4.5e6, f_hi=FC + 4.5e6, t0=max(0.0, t0 - 0.3e-3), t1=t0 + 1.3e-3)
    v, d, level = stages(em)
    assert level == Level.CONFIRMED and d.fields["control_blocks"] == 1
    assert abs(d.events[0].t0 - t0) < 3e-6


# ------------------------------------------------------------------------------------------------ what does not confirm, what is not claimed
def grid_case(fill, seed=0, snr=20.0, n=6):
    """n subframes, one in two on the air, their grid given by fill(rng, G)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n):
        G = np.zeros((14, 600), dtype=np.complex128)
        fill(rng, G)
        parts += [sy.waveform(G, 1024), np.zeros(15360)]
    x = np.concatenate([np.zeros(5000), *parts]).astype(np.complex64)
    return Case(add_noise(x, 15.36e6, 9e6, snr, rng, on_power(x)), 15.36e6, FC, 9e6, {}, snr)


def arbitrary(rng, G, k, m):
    for l in range(13):
        G[l, k: k + m] = sy.spread(sy.qam_noise(rng, 2, m), m)[0]


def test_genuine_reference_symbols_around_arbitrary_content_verify_only():
    def fill(rng, G):
        arbitrary(rng, G, 120, 24)
        for l in (2, 5, 8, 11):
            G[l, 120:144] = sy.rbar(8, 24)
    v, d, level = stages(emission(grid_case(fill)))
    assert v.verified and v.measurements["control_blocks"] == 6
    assert level == Level.VERIFIED and not d.ok and d.integrity_bits == 0


def test_a_word_counts_once():
    rng = np.random.default_rng(3)
    one = sy.unit_subframe(rng, 50, 10, 5, 1, 2, 2, 0)[0]

    def fill(_, G):
        G[:] = one
    v, d, level = stages(emission(grid_case(fill)))
    assert d.fields["control_blocks"] == 6 and d.fields["distinct_words"] == 1
    single = max(s3.DEMODULATOR.check_events([e], d.search)[0] for e in d.events)
    assert d.integrity_bits == pytest.approx(single)


@pytest.mark.parametrize("snr", (25.0, 10.0, 3.0))
def test_only_the_vehicular_form_of_the_synchronisation_is_taken(snr):
    """The same subframe with the secondary signal in its subframe-5 form (modes 3 and 4) and in its subframe-0 form (modes 1 and 2): the first is found and its broadcast block read, the
    second is not claimed, though all else in it is the same."""
    for k, n_sl in enumerate((0, 84, 167, 169, 252, 335)):
        for form in (5, 0):
            c = grid_case(lambda rng, G: G.__iadd__(sy.sync_subframe(rng, 50, n_sl, form)[0]), seed=k, snr=snr, n=2)
            v, d, level = stages(emission(c))
            if form == 5:
                assert v.measurements["sync_subframes"] == 2 and level == Level.CONFIRMED and d.fields["broadcast_blocks"] == 2, (n_sl, v.evidence, d.evidence)
            else:
                assert not v.events and not v.verified and not d.ok, (n_sl, v.evidence)


def test_the_same_sequence_elsewhere_is_not_claimed():
    def everywhere(rng, G):                                       # in every symbol
        G[:13, 120:144] = sy.rbar(8, 24)

    def uplink(rng, G):                                           # two resource blocks of an LTE uplink of a cell with the same group: symbols 3 and 10
        arbitrary(rng, G, 120, 24)
        G[(3, 10), 120:144] = sy.rbar(8, 24)

    def other_group(rng, G):
        arbitrary(rng, G, 120, 24)
        for l in (2, 5, 8, 11):
            G[l, 120:144] = sy.rbar(9, 24)
    for fill in (everywhere, uplink, other_group):
        v, d, _ = stages(emission(grid_case(fill, snr=25.0)))
        assert not v.verified and not d.ok, (fill.__name__, v.evidence)


def test_nothing_said_on_the_air_leaves_the_stages():
    """No CRC value, synchronisation identity or word: neither in the results' fields nor in their events, handoff keys aside (in-process, dropped by the ladder)."""
    c = carrier(3, 20.0, 100, sync=True, units=2)
    v, d, _ = stages(emission(c))
    assert set(d.fields) <= {"control_blocks", "broadcast_blocks", "distinct_words", "subframes_found", "shared_channel_rb", "shared_channel_matches", "pools", "mcs", "modulation",
                             "channel_rb", "fc_hz"}
    assert set(v.measurements) <= {"control_blocks", "sync_subframes", "places_searched", "segments", "resource_blocks", "sync_roots", "log10_pfa"}
    for e in [*v.events, *d.events]:
        assert not e.identity and set(e.stats) <= {"rb", "snr_db", "index", "check_tries"} and (e.group is None or 0 <= e.group < len(d.events))
    assert [k for k in v.handoff if not k.startswith("_")] == ["band_hz", "fc_hz", "fs_hz"]


def test_too_short_and_empty():
    r = s2.VERIFIER.verify_iq(np.zeros(5000, np.complex64), 15.36e6, FC)
    assert not r.verified and "shorter" in r.evidence
    for x in (np.zeros(80000, np.complex64), np.ones(80000, np.complex64)):
        assert not s2.VERIFIER.verify_iq(x, 15.36e6, FC).verified and not s3.DEMODULATOR.demod_iq(x, 15.36e6, FC).ok


# ------------------------------------------------------------------------------------------------ signals nobody here wrote
SIGNALS = Path(os.environ.get("NACW_SIDELINK_SIGNALS", "/nonexistent"))
# file (srsRAN_4G lib/src/phy/phch/test/signal_sidelink_*.dat) -> rate, carrier, control blocks, broadcast blocks, shared channel's resource blocks, pool and MCS where its name gives them
RECORDED = {"cmw500_f5.92e9_s11.52e6_50prb_0offset_1ms": (11.52e6, 50, 1, 0, 8, None, None), "cmw500_f5.92e9_s11.52e6_50prb_slss_id169": (11.52e6, 50, 0, 1, None, None, None),
            "huawei_s11.52e6_50prb_10prb_offset_with_retx": (11.52e6, 50, 2, 0, 36, None, None), "qc9150_f5.92e9_s15.36e6_50prb_20offset": (15.36e6, 50, 1, 0, 18, None, None),
            "uxm_s15.36e6_50prb_0prb_offset_mcs12": (15.36e6, 50, 2, 0, 8, (10, 5), None), "uxm_s15.36e6_50prb_0prb_offset_mcs28_padding_5ms": (15.36e6, 50, 5, 0, 20, (10, 5), 28),
            "uxm_s23.04e6_100prb_1prb_offset_mcs12_padding": (23.04e6, 100, 4, 0, 48, (10, 10), 12), "uxm_s30.72e6_100prb_1prb_offset_mcs12_its": (30.72e6, 100, 1, 0, 48, (10, 10), 12)}


@pytest.mark.parametrize("name", RECORDED)
def test_signals_of_instruments_and_a_chipset(name):
    p = SIGNALS / f"signal_sidelink_{name}.dat"
    if not p.exists():
        pytest.skip("NACW_SIDELINK_SIGNALS does not hold the srsRAN sidelink test signals")
    fs, n_rb, n_ctl, n_bch, shared, pool, mcs = RECORDED[name]
    x = np.fromfile(p, np.complex64)
    gap = np.zeros(int(0.4e-3 * fs), np.complex64)                # the files begin and end with their subframes
    x = add_noise(np.concatenate([gap, x, gap]), fs, 180e3 * n_rb, 25.0, np.random.default_rng(0), on_power(x))
    v, d, level = stages(emission(Case(x, fs, 5920e6, 180e3 * n_rb, {}, 25.0)))
    f = d.fields
    assert level == Level.CONFIRMED and (f["control_blocks"], f["broadcast_blocks"]) == (n_ctl, n_bch), d.evidence
    assert shared is None or f["shared_channel_rb"] == {shared: n_ctl}
    assert pool is None or {"subchannels": pool[0], "subchannel_rb": pool[1]} in f["pools"]
    assert mcs is None or f["mcs"] == {mcs: n_ctl}
    assert not n_bch or f["channel_rb"] == n_rb


def test_the_places_of_the_blocks_narrow_the_pool():
    """One block of two sub-channels of 10 fits several pools; a second one 30 resource blocks above leaves those whose sub-channels have places for both."""
    rng = np.random.default_rng(2)
    a, b = sy.sci(rng, 5, 2, 0, 4), sy.sci(rng, 5, 1, 3, 7)
    one = S.pools([(a, 18, 0.0)])
    two = S.pools([(a, 18, 0.0), (b, 8, 30.01)])
    assert (5, 10) in two and set(two) < set(one)
    assert all((30 / q) % 1 == 0 and 30 / q < n for n, q in two)


@pytest.mark.parametrize("fc", (5900e6, 5910e6, 5920e6))
def test_half_rate_80211a_is_not_taken(fc):
    """802.11p is 802.11a at half its clock: that transmitter's frames played at half the rate, 10 MHz wide, on the band's three channels. (The pair with dsrc_80211p's own transmitter is
    owed after the merge of its branch.)"""
    from nacw.core import registry
    for k, snr in enumerate((8.0, 15.0, 25.0)):
        c = registry.synth("wifi_ofdm_80211ag").case(np.random.default_rng(100 + k), snr)
        x = np.concatenate([c.iq] * math.ceil(0.004 * c.fs / 2 / len(c.iq)))
        em = Emission(source=SnippetSource(x, c.fs / 2, fc), f_lo=fc - 4.2e6, f_hi=fc + 4.2e6)
        v = s2.VERIFIER.verify(em)
        d = s3.DEMODULATOR.demod(em, None)
        assert v.attempted and v.search["n"] > 0 and not v.events and not v.verified and d.attempted and not d.ok, (v.evidence, d.evidence)


@pytest.mark.parametrize("name", ("p6_c0_s1.92e6", "p15_c84_s3.84e6", "p25_c168_s7.68e6", "p50_c252_s15.36e6", "p100_c335_s30.72e6"))
def test_signals_of_the_device_to_device_mode_are_not_taken(name):
    p = SIGNALS / f"signal_sidelink_ideal_tm2_{name}.dat"
    if not p.exists():
        pytest.skip("NACW_SIDELINK_SIGNALS does not hold the srsRAN sidelink test signals")
    n_rb, fs = int(name.split("_")[0][1:]), float(name.split("_s")[1])
    x = np.fromfile(p, np.complex64)
    for snr in (60.0, 25.0, 10.0):
        v, d, _ = stages(emission(Case(add_noise(x, fs, 180e3 * n_rb, snr, np.random.default_rng(0), on_power(x)), fs, 5920e6, 180e3 * n_rb, {}, snr)))
        assert not v.verified and not v.events and not d.ok, v.evidence


# ------------------------------------------------------------------------------------------------ many boxes in one call
def _figures(v, d):
    """What two runs of one row must share: structure exactly, figures to 1e-6 (the rule of tests/test_row_independence.py)."""
    ev = [(e.kind, e.stats["rb"]) for e in v.events], [(e.kind, e.group, e.stats["rb"]) for e in d.events]
    num = [v.log10_pfa, v.search.get("n", 0.0), d.integrity_bits] + [x for e in [*v.events, *d.events] for x in (e.t0 * 1e6, e.t1 * 1e6, e.f_lo / 1e3, e.f_hi / 1e3, e.log10_p)]
    return (v.verified, d.ok, v.measurements, {k: x for k, x in d.fields.items() if k != "fc_hz"}, ev), np.array(num, dtype=float)


def _alike(a, b):
    assert a[0] == b[0] and len(a[1]) == len(b[1])
    np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-6)


def _boxes():
    """Eleven bands of two rates and several lengths: one to three units, a synchronisation subframe in some, noise alone, one too short to try."""
    rng = np.random.default_rng(5)
    out = []
    for k in range(9):
        c = carrier(40 + k, (15.0, 5.0, 0.0)[k % 3], 100 if k % 4 == 3 else 50, sync=k % 2 == 0, units=1 + k % 3, n_sf=8 + k % 4)
        out.append(emission(c))
    for n in (90000, 9000):
        x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / 2).astype(np.complex64)
        out.append(Emission(source=SnippetSource(x, 15.36e6, FC), f_lo=FC - 4.5e6, f_hi=FC + 4.5e6))
    return out


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_rows_equal_each_row_alone(backend):
    from nacw.core.types import StageRow
    V, D = s2.VERIFIER, s3.DEMODULATOR
    ems = [e for e in _boxes() if e.source.rate == 15.36e6]
    X = [e.source.iq for e in ems]
    if backend == "cupy":
        import cupy
        X = [cupy.asarray(x) for x in X]
    fs, rows = 15.36e6, [StageRow(None, FC, 0.0, len(x) - (k % 3) * 777) for k, x in enumerate(X)]
    got = V.verify_rows(X, fs, rows)
    for r, v in zip(rows, got):
        v.handoff.update(fc_hz=FC, fs_hz=fs)
        r.ver = v
    dem = D.demod_rows(X, fs, rows)
    assert sum(v.verified for v in got) == len(ems) - 2 and sum(len(v.events) for v in got) > 20
    for x, r, v, d in zip(X, rows, got, dem):
        one = V.verify_iq(x[: r.n_valid], fs, FC)
        one.handoff.update(fc_hz=FC, fs_hz=fs)
        _alike(_figures(v, d), _figures(one, D.demod_iq(x[: r.n_valid], fs, FC, one)))
        _alike(_figures(v, d), _figures(V.verify_rows([x], fs, [r])[0], D.demod_rows([x], fs, [StageRow(None, FC, 0.0, r.n_valid)])[0]))      # (alone, and with a search of its own)


def test_many_boxes_equal_each_box_alone():
    """The device engine's path (one search and one decode for all boxes), here on host arrays: each box gets what verify() and demod() give it alone, whatever its rate and length."""
    V, D, ems = s2.VERIFIER, s3.DEMODULATOR, _boxes()
    vs = V._verify_many_device(ems)
    ds = D._demod_many_device(ems, vs)
    for em, v, d in zip(ems, vs, ds):
        one = V.verify(em)
        _alike(_figures(v, d), _figures(one, D.demod(em, one)))
        assert (v.attempted, v.evidence, d.evidence) == (one.attempted, one.evidence, D.demod(em, one).evidence)
