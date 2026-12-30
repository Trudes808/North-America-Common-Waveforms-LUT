"""Wi-Fi HaLow: the SIG field against the draft's own example, every rate of the three widths, one PPDU and more, what a constant word gives, places off centre, other senders of the band and Wi-Fi at a
tenth of its clock in both directions, the look-up record, and what is not returned."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Level, Payload
from nacw.core.wifi import s1g, s1g_tx, tx
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import wifi_halow_80211ah as s2
from nacw.synth.waveforms import wifi_halow_80211ah as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only

WID = "wifi_halow_80211ah"
V, D, SY = registry.verifier(WID), registry.demodulator(WID), registry.synth(WID)
NEIGHBOURS = ("lora_us915", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "itron_ert", "zwave_908", "ism900_fhss_beacon_a", "uhf_rfid_gen2_reader_900", "lte_downlink", "nbiot")
WIFI = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be", "wifi_80211b_dsss")


def _case(ppdus, snr=25.0, fs=4e6, off=0.0, fc=915e6, seed=1, gap=1200, cfo=6e3):
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.zeros(gap)] + [np.concatenate([p, np.zeros(gap)]) for p in ppdus])
    x = (x * np.exp(2j * np.pi * (off + cfo) / fs * np.arange(len(x)))).astype(np.complex64)
    return Case(add_noise(x, fs, 2e6, snr, rng, 1.0), fs, fc, 2e6)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_crc4_is_the_draft_s():
    m = np.array([int(c) for c in "11011001110110100111101111"], dtype=np.uint8)            # P802.11ah/D0.1 24.3.8.2.1.5: { 0101 }
    assert s1g.sig_crc(m[None])[0].tolist() == [0, 1, 0, 1]
    b = s1g_tx.sig_bits(s1g.LONG, mcs=7, aggregation=1, length=36, response=2, travelling=1, uplink=1, ident=0x121)
    assert s1g.sig_ok(b[None], s1g.LONG)[0]
    for i in range(48):
        w = b.copy()
        w[i] ^= 1
        assert not s1g.sig_ok(w[None], s1g.LONG)[0]


def test_a_constant_sig_field_is_no_ppdu():
    """All zeros fail the CRC-4 (its register starts at ones and is complemented), all ones the tail."""
    for fmt, n in ((s1g.SHORT, 48), (s1g.LONG, 48), (s1g.ONE, 36)):
        assert not s1g.sig_ok(np.zeros((1, n), dtype=np.uint8), fmt)[0] and not s1g.sig_ok(np.ones((1, n), dtype=np.uint8), fmt)[0]


@pytest.mark.parametrize("fill", [0x00, 0xFF, 0x4E])
def test_a_constant_payload_confirms_nothing(fill):
    v, d, level = _run(_case([s1g_tx.ppdu(bytes([fill]) * 60, 1), s1g_tx.ppdu(bytes([fill]) * 60, 2)], fs=2e6))
    assert v.verified and not d.ok and d.n_ok == 0 and level == Level.VERIFIED


@pytest.mark.parametrize("mhz,fmt", [(1, s1g.ONE), (2, s1g.SHORT), (2, s1g.LONG), (4, s1g.SHORT), (4, s1g.LONG)])
def test_every_rate_to_its_fcs(mhz, fmt):
    rng = np.random.default_rng(3)
    off, n = {1: 0.5e6, 2: 0.0, 4: 1e6}[mhz], 0
    for mcs in range(11):
        if not s1g.n_dbps(mcs, mhz):
            continue
        for trav, sgi, agg in ((0, 0, 0), (1, 1, 1), (1, 0, 0), (0, 1, 1)):
            f = [sy.mpdu(k, rng) for k in (66, 41)]
            x = s1g_tx.ppdu(tx.ampdu(f) if agg else f[0], mcs, mhz, fmt, fs=8e6, aggregation=bool(agg), travelling=bool(trav), short_gi=bool(sgi), seed=int(rng.integers(1, 128)))
            more = [s1g_tx.ppdu(sy.mpdu(30, rng), 0, 4, fmt, fs=8e6)] if mhz == 4 else []      # (one long symbol of 81 octets fits so many LENGTHs that a single PPDU does not verify)
            v, d, level = _run(_case([x] + more, 34.0, 8e6, off, fc=917e6))
            assert d.ok and d.n_ok == 1 + agg + len(more) and d.n_tried == d.n_ok and level == Level.CONFIRMED, (mcs, trav, sgi, agg, d.evidence)
            assert d.fields["bw_mhz"] == {mhz: 1 + len(more)} and mcs in d.fields["mcs"] and list(d.fields["formats"]) == [fmt] and set(d.fields["mpdu_octets"]) == ({41, 66} if agg else {66}) | ({30} if more else set())
            e = d.events[0]
            assert abs(e.fc - (917e6 + (0.5e6 if mhz == 1 else 1e6 if mhz == 4 else 0) + 6e3)) < 100 and abs((e.t1 - e.t0) - len(x) / 8e6) < 5e-6 and abs(e.t0 - 150e-6) < 3e-6
            n += 1
    assert n >= 36


def test_length_rounded_up_to_four_octets_is_found_and_counted():
    f = sy.mpdu(45, np.random.default_rng(4))
    v, d, level = _run(_case([s1g_tx.ppdu(f + b"\0\0\0", 1)], fs=2e6))
    assert d.ok and d.n_tried == 4 and d.integrity_bits == pytest.approx(32 - 2 - d.events[0].log10_p / np.log10(2)) and d.fields["mpdu_octets"] == {45: 1} and level == Level.CONFIRMED


def test_one_ppdu_verifies_by_its_end_and_a_repeat_adds_nothing():
    rng = np.random.default_rng(5)
    bad = sy.mpdu(60, rng)[:-1] + b"\x00"
    a, b = s1g_tx.ppdu(bad, 1), s1g_tx.ppdu(bad[:-9], 2)
    one, same, two = (_run(_case(x, fs=2e6)) for x in ([a], [a, a], [a, b]))
    assert one[0].verified and one[2] == Level.VERIFIED and not one[1].ok
    assert -6 < one[0].log10_pfa < -4 and same[0].log10_pfa >= one[0].log10_pfa and two[0].log10_pfa < -7
    cut = V.verify(emission(_case([a[: len(a) * 2 // 3]], fs=2e6)))                              # it stops before its SIG says so: the end is not counted, and one such PPDU is not enough
    assert not cut.verified and cut.measurements["ppdus"] == 1 and cut.measurements["ends_as_stated"] == 0
    ndp = [s1g_tx.ppdu(None, mhz=1, fmt=s1g.ONE, ndp=True, response=r) for r in (0, 1)]
    assert not V.verify(emission(_case(ndp[:1], fs=2e6, off=0.5e6))).verified and V.verify(emission(_case(ndp, fs=2e6, off=0.5e6))).verified


@pytest.mark.parametrize("fs,at", [(5e6, 0.7e6), (12.5e6, -4e6), (30.72e6, 11e6), (50e6, -7e6)])
def test_off_the_centre_of_a_wider_look(fs, at):
    from scipy import signal as sps
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    rng = np.random.default_rng(6)
    x = np.concatenate([np.zeros(4000)] + [np.concatenate([s1g_tx.ppdu(sy.mpdu(70, rng), m, fs=4e6), np.zeros(4000)]) for m in (0, 3)])
    up = sps.resample(x, int(len(x) * fs / 4e6))
    y = add_noise((up * np.exp(2j * np.pi * at / fs * np.arange(len(up)))).astype(np.complex64), fs, 2e6, 15.0, rng, 1.0)
    src = SnippetSource(y, fs, 915e6 - at)
    em = Emission(source=src, f_lo=914.1e6, f_hi=915.9e6)
    v = V.verify(em)
    d = D.demod(em, v)
    assert v.verified and d.ok and d.n_ok == 2, (v.evidence, d.evidence)


def test_a_4_mhz_ppdu_seen_on_both_halves_counts_once():
    rng = np.random.default_rng(7)
    c = _case([s1g_tx.ppdu(sy.mpdu(80, rng), 2, 4, fs=8e6), s1g_tx.ppdu(sy.mpdu(50, rng), 3, 4, s1g.LONG, fs=8e6)], fs=8e6, fc=914e6)
    c.bw_hz = 4e6
    v, d, level = _run(c)
    assert len(v.events) == 2 and d.n_ok == 2 and len(d.events) == 2 and level == Level.CONFIRMED


def test_one_frame_is_worth_the_same_on_a_busy_channel():
    """The penalty is the places searched: a box with one frame of a thousand is confirmed by it alone, two failed ends and a wrong frame are not."""
    v, d, _ = _run(_case([s1g_tx.ppdu(sy.mpdu(60, np.random.default_rng(11)), 1)], fs=2e6))
    one = D.check_events(d.events, d.search)
    busy = D.check_events(d.events, {"tried": 4000, "windows": 1000})
    assert one[1] and busy[1] and one[0] - busy[0] == pytest.approx(np.log2(1000), abs=0.1) and not D.check_events([], d.search)[1]


def test_channels_of_the_us_plan():
    assert s2.CHANNELS[0] == 903e6 and s2.CHANNELS[-1] == 927e6 and len(s2.CHANNELS) == 13
    assert sorted({s2.wide_centre(c, 4) for c in s2.CHANNELS[1:]}) == [906e6 + 4e6 * k for k in range(6)] and s2.wide_centre(903e6, 4) is None
    assert sorted({s2.wide_centre(c, 8) for c in s2.CHANNELS[1:]}) == [908e6, 916e6, 924e6]
    e = entry_by_id(load_library())["wifi_halow"]
    assert e["waveforms"] == [WID] and e["tier"] == "C" and all(abs((c - e["raster"]["offset_hz"]) / 5e5 % 1) < 1e-9 for c in s2.CHANNELS)


def test_noise_long():
    for k in range(3):
        x = noise_only(2_000_000, np.random.default_rng(k))
        r = V.verify_iq(x, 2e6, 915e6)
        assert not r.verified and not r.events, r.evidence


def _foreign(wid, seed, snr=25.0):
    """Another waveform's frames where HaLow is looked for; Wi-Fi at a tenth of its clock."""
    s = registry.synth(wid)
    c = s.case(np.random.default_rng(seed), snr)
    if wid in WIFI:
        return Case(c.iq, c.fs / 10, 915e6, c.bw_hz / 10)
    if c.fs < 2.2e6:
        from nacw.synth.waveforms._base import resample_complex
        c.iq, c.fs = resample_complex(c.iq, c.fs, 2.5e6), 2.5e6
    return Case(c.iq, c.fs, 915e6, 2e6)


@pytest.mark.parametrize("wid", NEIGHBOURS + WIFI)
def test_not_taken_for_a_neighbour(wid):
    for seed in range(3):
        v, d, level = _run(_foreign(wid, seed))
        assert v.attempted and not v.verified and not d.ok, (seed, v.evidence, d.evidence)


@pytest.mark.parametrize("wid", NEIGHBOURS)
def test_no_neighbour_takes_it(wid):
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    for seed in range(3):
        c = SY.case(np.random.default_rng(100 + seed), 25.0)
        c.fc_hz = registry.synth(wid).fc_hz
        v = ver.verify(emission(c, bw_hz=registry.synth(wid).bw_hz))
        d = dem.demod(emission(c, bw_hz=registry.synth(wid).bw_hz), v)
        assert not v.verified and not d.ok, (seed, v.evidence, d.evidence)


@pytest.mark.parametrize("wid", WIFI)
def test_wifi_at_ten_times_the_clock_does_not_take_it(wid):
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    SY2 = type(SY)()
    SY2.mhz = 2
    for seed in range(3):
        c = SY2.case(np.random.default_rng(200 + seed), 25.0)
        fc = 2437e6 if wid == "wifi_80211b_dsss" else 5180e6
        c = Case(c.iq, c.fs * 10, fc, 20e6)
        v = ver.verify(emission(c))
        d = dem.demod(emission(c), v)
        assert not v.verified and not d.ok, (seed, v.evidence, d.evidence)


def test_rows_equal_each_row_alone():
    rng = np.random.default_rng(8)
    X = np.stack([_case([s1g_tx.ppdu(sy.mpdu(60, rng), m)], fs=2e6, seed=m, gap=6000).iq[4000:10000] for m in (0, 3)] + [noise_only(6000, rng)])
    for f, x in zip(s1g.front_end(X, 2e6), X):
        g = s1g.front_end(x, 2e6)[0]
        assert [(p.fmt, p.start, p.bits, p.ends) for p in f.ppdus] == [(p.fmt, p.start, p.bits, p.ends) for p in g.ppdus] and f.n_sigs == g.n_sigs


def test_no_address_and_no_payload_leaves():
    rng = np.random.default_rng(9)
    f = sy.mpdu(64, rng)
    v, d, _ = _run(_case([s1g_tx.ppdu(f, 1, ident=0x1A5)], fs=2e6))
    text = json.dumps([v.evidence, v.measurements, d.evidence, d.fields, d.encryption], default=str).lower()
    assert d.ok and d.payload == Payload.ENCRYPTED and "ident" not in text and not re.search(r"([0-9a-f]{2}[:-]){3}", text)
    assert not any(f[i: i + 4].hex() in text for i in range(0, 60)) and str(0x1A5) not in text


def test_random_words_pass_the_sig_as_often_as_the_bound_says():
    """Random soft values through the decoder: the CRC-4 and the tail hold in 2^-10 of them, and the bound of what is kept is never below its own rate."""
    from nacw.core.fec import convcode as cc
    from nacw.core.fec.viterbi_batch import viterbi_batch
    llr = np.random.default_rng(10).normal(size=(40000, 96)).astype(np.float32)
    bits = viterbi_batch(cc.sig2_coded_llr(llr), 48)[0]
    assert 20 <= int(s1g.sig_ok(bits, s1g.SHORT).sum()) <= 62                                   # 39 expected
    p = s1g.Ppdu(s1g.SHORT, 2, 0, {}, b"", 0.0, 0.0, 14, 96, 2, 0.0)
    assert s1g.log10_random_sig(p) == pytest.approx(-12 * np.log10(2)) and s1g.log10_random_sig(s1g.Ppdu(s1g.SHORT, 2, 0, {}, b"", 0.0, 0.0, 0, 96, 2, 0.0)) < -17


def test_boxes_of_a_look_get_its_label(tmp_path):
    """File mode end to end, 12.5 MSps: a 2 MHz, a 4 MHz and a 1 MHz network, each on its own channel. A PPDU without a frame that passes (an NDP) stays the track's estimate."""
    import csv

    from nacw.cli import main
    from tools import wave3c_scene
    wave3c_scene.build(tmp_path / "x", 12.5e6, 908.3e6, 0.12, 22.0, seed=4, scene=[(WID, 905e6, "2"), (WID, 911e6, "4"), (WID, 913e6, "1")], name="halow")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    rows = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    for f, width in ((905e6, 1.78e6), (910e6, 3.66e6), (912.5e6, 0.84e6)):
        on = [r for r in rows if abs(0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])) - f) < 1e5]
        assert len(on) > 20 and {r["entry"] for r in on} == {"wifi_halow"} and {r["level"] for r in on} <= {"confirmed", "verified", "candidate"}, (f, len(on))
        assert np.mean([r["level"] == "confirmed" for r in on]) > 0.7
        assert abs(np.median([float(r["f_hi_hz"]) - float(r["f_lo_hz"]) for r in on]) - width) < 0.15e6


@pytest.mark.gpu
def test_the_same_on_the_device():
    import cupy as cp
    for mhz in (1, 2, 4):
        t = type(SY)()
        t.mhz = mhz
        for seed in range(3):
            c = t.case(np.random.default_rng(seed), 15.0)
            em = emission(c)
            iq, fs, _ = em.extract_cached(915e6, V.bandwidth_hz, V.oversample)
            a, b = s1g.front_end(np.asarray(iq), fs)[0], s1g.front_end(cp.asarray(iq), fs)[0]
            assert [(p.fmt, p.mhz, p.start, p.bits, p.ends) for p in a.ppdus] == [(p.fmt, p.mhz, p.start, p.bits, p.ends) for p in b.ppdus] and a.ppdus
            for x, f in ((a.x, a), (b.x, b)):
                f.got = [(d.n_tried, d.mpdus) for d in s1g.decode(x, [p for p in f.ppdus if s1g.decodable(p, (1, 2))], 2)]
            assert a.got == b.got
