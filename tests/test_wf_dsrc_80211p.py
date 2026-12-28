"""dsrc_80211p and public_safety_4940: clause 17 frames at half clock. Both stages at several rates and places off the centre; how many frames a verdict needs; what never leaves; the
20 MHz Wi-Fi ids and the cellular uplinks both ways, frames of 5 MHz channel spacing one way (the id wifi_ofdm_5mhz is on another branch); noise; rows of a batch equal to each alone."""
import json

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Emission, StageRow
from nacw.core.wifi import half_clock as hc
from nacw.core.wifi import half_clock_tx as htx
from nacw.core.wifi import ofdm_verify, tx
from nacw.stage2_verify.waveforms import dsrc_80211p as s2
from nacw.stage2_verify.waveforms import public_safety_4940 as p2
from nacw.synth.waveforms._base import add_noise, emission, on_power, resample_complex
from tests._half_clock_foreign import FS as FS_WIDE
from tests._half_clock_foreign import approach, cellular
from tests._stages import foreign_case, noise_case

NEW = ("dsrc_80211p", "public_safety_4940")
WIFI = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be")
CELL = ("lte_ul", "nr_ul", "lte_downlink")


def look(x, fs_x: float, fs: float, shift_hz: float, fc: float, bw: float, snr_db: float = 25.0, seed: int = 0) -> Emission:
    """x (at fs_x, a divisor of fs) at the carrier fc, `shift_hz` off the centre of a look at fs; the box is bw wide."""
    y = htx.at_rate(x, fs_x, fs)
    p = on_power(x)
    y = (y * np.exp(2j * np.pi * shift_hz / fs * np.arange(len(y)))).astype(np.complex64)
    y = add_noise(y, fs, bw, snr_db, np.random.default_rng(seed), p)
    return Emission(source=SnippetSource(y, fs, fc - shift_hz), f_lo=fc - 0.5 * bw, f_hi=fc + 0.5 * bw)


def both(wid, em):
    v = registry.verifier(wid).verify(em)
    return v, (registry.demodulator(wid).demod(em, v) if v.verified else None)


@pytest.mark.parametrize("wid,fc", [("dsrc_80211p", 5890e6), ("dsrc_80211p", 5920e6), ("public_safety_4940", 4965e6), ("public_safety_4940", 4980e6)])
@pytest.mark.parametrize("fs,shift", [(20e6, 1.3e6), (40e6, -11e6), (100e6, 23.4e6)])
def test_off_centre_at_several_rates(wid, fc, fs, shift):
    x, tr = htx.case(np.random.default_rng(3), 20e6)
    v, d = both(wid, look(x, 20e6, fs, shift, fc, 8.3e6))
    assert v.verified and v.log10_pfa < -10 and v.measurements["width_mhz"] == 10
    assert d.ok and d.n_ok == tr["n_frames"] and d.variant == "10MHz" and d.integrity_bits >= 150
    assert all(abs(0.5 * (e.f_lo + e.f_hi) - fc) < 5e3 and abs(e.f_hi - e.f_lo - 8.3e6) < 1 for e in v.events + d.events)
    assert 0.3 * len(x) / 20e6 < sum(e.t1 - e.t0 for e in v.events) < len(x) / 20e6


@pytest.mark.parametrize("rate", htx.RATES)
def test_every_rate_and_its_length(rate):
    rng = np.random.default_rng(rate)
    x = htx.train(rng, [htx.frame(rng, 123, rate)] * 2, 20e6)
    v, d = both("dsrc_80211p", look(x, 20e6, 20e6, 0.0, 5900e6, 8.3e6, 30.0))
    assert d.ok and d.fields["fcs_per_rate"] == {f"{rate / 2:g} Mbit/s": "2/2"} and d.fields["octets"] == {"min": 123, "median": 123, "max": 123}
    n_sym = -(-(16 + 8 * 123 + 6) // (rate * 4))
    assert abs(v.events[0].t1 - v.events[0].t0 - (40 + 8 * n_sym) * 1e-6) < 1e-9


def test_one_frame_verifies_unless_it_is_at_the_lowest_rate():
    """At the lowest rate a later format of the same clock is the alternative, and only 9 bits stand against it."""
    rng = np.random.default_rng(1)
    one = lambda r, n=1: both("dsrc_80211p", look(htx.train(rng, [htx.frame(rng, 200, r) for _ in range(n)], 20e6), 20e6, 20e6, 0.0, 5900e6, 8.3e6))  # noqa: E731
    v, d = one(12)
    assert v.verified and -5.2 < v.log10_pfa < -5.0 and d.ok and d.integrity_bits == 32.0
    v, d = one(6)
    assert not v.verified and v.measurements["passed"] == 1 and d is None
    v, d = one(6, 2)
    assert v.verified and d.ok


def test_the_bound_counts_the_whole_search():
    b = hc.bound
    assert b(0, 0, 9, 9) is None
    assert b(1, 1, 1, 0) == pytest.approx(-18 * hc.LOG10_2 + hc.LOG10_2) and b(1, 1, 100, 0) == pytest.approx(b(1, 1, 1, 0) + 2)
    assert b(1, 0, 1, 1) == pytest.approx(-8 * hc.LOG10_2) and b(1, 1, 13, 0) <= -4 < b(1, 1, 14, 0)
    assert b(5, 0, 5, 5) > b(5, 0, 5, 1) and b(3, 1, 3, 2) <= b(1, 1, 3, 2)


def test_a_later_format_at_half_clock_is_not_non_ht():
    """HT, VHT, HE and EHT PPDUs sent at half clock carry a right L-SIG; none is counted."""
    rng = np.random.default_rng(2)
    later = [tx.ht_ppdu(rng.integers(0, 256, 100, dtype=np.uint8).tobytes(), 0)] * 2 + [tx.vht_ppdu(6, rng=rng), tx.he_su_ppdu(5, rng=rng), tx.eht_mu_ppdu(5, rng=rng)] * 2
    v, _ = both("dsrc_80211p", look(htx.train(rng, later, 20e6), 20e6, 20e6, 0.0, 5900e6, 8.3e6))
    assert not v.verified and v.measurements["ppdus"] == len(later) and v.measurements["in_class"] == 0


def test_a_constant_frame_confirms_nothing():
    """A frame of one repeated octet, and frames whose check is wrong: verified by their signalling, never confirmed. An all-zero frame does not pass the CRC to begin with."""
    rng = np.random.default_rng(4)
    assert tx.crc32(bytes(96)) != bytes(4)
    wrong = bytearray(rng.integers(0, 256, 100, dtype=np.uint8).tobytes())
    for psdu in (bytes(100), b"\xff" * 100, bytes(wrong)):
        x = htx.train(rng, [tx.nonht_ppdu(psdu, 12, 77)] * 3, 20e6)
        v, d = both("dsrc_80211p", look(x, 20e6, 20e6, 0.0, 5900e6, 8.3e6))
        assert v.verified and not d.ok and d.n_ok == 0 and d.n_tried == 3 and d.integrity_bits == 0


def test_no_address_and_no_body_leaves():
    """A beacon with a name and addresses at half clock: confirmed, and neither is in anything the stages return."""
    mac = "02:5a:a5:3c:c3:71"
    psdu = tx.beacon(mac, "NOT-TO-BE-READ", 180)
    rng = np.random.default_rng(5)
    v, d = both("dsrc_80211p", look(htx.train(rng, [tx.nonht_ppdu(psdu, 12, 9), tx.nonht_ppdu(psdu, 6, 5)], 20e6), 20e6, 20e6, 0.0, 5900e6, 8.3e6))
    assert d.ok and d.n_ok == 2
    text = json.dumps([d.fields, d.evidence, d.encryption, d.variant, d.search, [[e.kind, e.stats, e.group] for e in d.events], v.evidence, v.measurements, v.search], default=str).lower()
    for s in ("not-to-be-read", mac, mac.replace(":", ""), "ssid", "bssid"):
        assert s not in text
    assert set(d.fields) <= {"channel_mhz", "fc_hz", "width_mhz", "frames_ok", "frames_tried", "octets", "fcs_per_rate"} | {"fs_hz"}


# the cellular cases that came nearest among 320 (2026-12-27: 20 a pair, 10 and 20 MHz carriers, 5-30 dB, on the channel and 2.5 and 5 MHz off it)
@pytest.mark.parametrize("wid,kind,mhz,seed,snr,off", [("public_safety_4940", "lte_ul", 10, 152135, 15, 5e6), ("public_safety_4940", "lte_ul", 20, 177062, 15, -5e6), ("dsrc_80211p", "lte_ul", 10, 27709, 30, -5e6),
                                                       ("dsrc_80211p", "nr_ul", 20, 82593, 30, 2.5e6), ("dsrc_80211p", "nr_ul", 10, 50396, 15, 5e6), ("dsrc_80211p", "lte_downlink", 20, 28720, 30, 0.0),
                                                       ("public_safety_4940", "nr_fr1_dl", 20, 156606, 30, 0.0)])
def test_wide_cellular_carriers_stay_away_from_the_later_tests(wid, kind, mhz, seed, snr, off):
    """The repetition test alone does not keep them out (an NR uplink reached 0.96 of 1); that the channel it gives is not compact does: 0.53 at most, 0.7 needed."""
    fc = registry.synth(wid).fc_hz
    em = Emission(source=SnippetSource(cellular(kind, mhz, seed, snr, off), FS_WIDE, fc), f_lo=fc - 4.5e6, f_hi=fc + 4.5e6)
    ofdm_verify.clear_cache()
    with approach() as a:
        v = registry.verifier(wid).verify(em)
    assert v.attempted and not v.verified and v.measurements["lsig_decodes"] == 0 and max(a["compact"], default=0.0) < 0.6
    assert not registry.demodulator(wid).demod(em, None).ok


@pytest.mark.parametrize("wid,old,seed,snr,off", [("dsrc_80211p", "wifi_ofdm_80211ag", 19, 15, 2.5e6), ("dsrc_80211p", "wifi_ofdm_80211ag", 10, 25, 2.5e6), ("public_safety_4940", "wifi_he_80211ax", 1024, 20, -5e6),
                                                  ("dsrc_80211p", "wifi_ht_80211n", 25, 25, -5e6)])
def test_20_mhz_frames_do_not_pass_the_first_repetition_test(wid, old, seed, snr, off):
    """The nearest of the 20 MHz frames at 5-30 dB: 0.58 at most of the 0.7 the pre-test asks, so nothing is synchronised."""
    c = foreign_case(wid, old, np.random.default_rng(seed), snr)
    c.iq = (c.iq * np.exp(2j * np.pi * off / c.fs * np.arange(len(c.iq)))).astype(np.complex64)
    ofdm_verify.clear_cache()
    with approach() as a:
        v = registry.verifier(wid).verify(emission(c))
    assert v.measurements["plateaus"] > 0 and not v.verified and not a["lag64"]


@pytest.mark.parametrize("target,new,seed,snr,bw", [("nr_fr1_dl", "public_safety_4940", 507, 15, 18e6), ("nr_ul", "dsrc_80211p", 519, 30, 9e6)])
def test_the_nearest_half_clock_frames_are_not_nr(target, new, seed, snr, bw):
    """The nearest of 320 cases against the cellular ids: one block of an NR cell at 10^-2 (one never verifies), an NR uplink comb at 10^-0.1."""
    c = foreign_case(target, new, np.random.default_rng(seed), snr)
    c.iq, c.fs, c.bw_hz = resample_complex(c.iq, c.fs, FS_WIDE), FS_WIDE, bw
    v = registry.verifier(target).verify(emission(c))
    assert v.attempted and not v.verified and (v.log10_pfa or 0.0) > -3, v.evidence


@pytest.mark.parametrize("wid", NEW)
def test_noise(wid):
    for k in range(6):
        c = noise_case(wid, np.random.default_rng(40 + k), 0.05)
        v, d = registry.verifier(wid).verify(emission(c)), registry.demodulator(wid).demod(emission(c), None)
        assert v.attempted and not v.verified and v.measurements["lsig_decodes"] == 0 and not d.ok


@pytest.mark.parametrize("new,old", [(n, o) for n in NEW for o in WIFI + CELL])
def test_neighbours_both_ways(new, old):
    """A 20 MHz frame is not one of half the clock and the reverse: not one plateau of the other's reaches a SIGNAL decode. The cellular uplinks and downlink neither."""
    for a, b in ((new, old), (old, new)):
        c = foreign_case(a, b, np.random.default_rng(len(old)), 25.0)
        v, d = registry.verifier(a).verify(emission(c)), registry.demodulator(a).demod(emission(c), None)
        assert v.attempted and not v.verified and not d.ok, (a, b, v.evidence)
        assert v.measurements.get("lsig_decodes", 0) == 0


def test_a_wifi_channel_beside_it_does_not_hide_it():
    """A 20 MHz frame at 5865 MHz and DSRC at 5890 MHz in one look of 100 MSps: each id finds its own."""
    rng = np.random.default_rng(6)
    x, tr = htx.case(rng, 20e6)
    w, _ = tx.scene([tx.nonht_ppdu(tx.data_frame("02:00:00:00:00:01", "02:00:00:00:00:02", 200, rng), 24, 5)] * 4, rng)
    a, b = look(x, 20e6, 100e6, 15e6, 5890e6, 8.3e6), look(w, 20e6, 100e6, -10e6, 5865e6, 16.6e6)
    n = max(len(a.source.iq), len(b.source.iq))
    s = np.zeros(n, np.complex64)
    s[: len(a.source.iq)] += a.source.iq
    s[: len(b.source.iq)] += b.source.iq
    src = SnippetSource(s, 100e6, 5875e6)
    for wid, fc, bw, n_ok in (("dsrc_80211p", 5890e6, 8.3e6, tr["n_frames"]), ("wifi_ofdm_80211ag", 5865e6, 16.6e6, 4)):
        v, d = both(wid, Emission(source=src, f_lo=fc - bw / 2, f_hi=fc + bw / 2))
        assert v.verified and d.ok and d.n_ok == n_ok, wid


def test_rows_of_a_batch_equal_each_alone():
    ver, dem = registry.verifier("dsrc_80211p"), registry.demodulator("dsrc_80211p")
    sy = registry.synth("dsrc_80211p")
    X = [add_noise(sy.frames(np.random.default_rng(k))[0], 20e6, 10e6, 20.0, np.random.default_rng(k)) for k in range(3)]
    rows = [StageRow(em=None, fc=5900e6, n_valid=len(x)) for x in X]
    got = ver.verify_rows(X, 20e6, rows)
    assert all(v.verified for v in got)
    for x, v, row in zip(X, got, rows):
        ofdm_verify.clear_cache()
        alone = ver.verify_iq(x, 20e6, 5900e6)
        assert (v.log10_pfa, v.evidence, v.measurements, v.search) == (alone.log10_pfa, alone.evidence, alone.measurements, alone.search)
        v.handoff.update(fc_hz=5900e6, fs_hz=20e6)
        row.ver = v
    for x, row, d in zip(X, rows, dem.demod_rows(X, 20e6, rows)):
        one = dem.demod_iq(x, 20e6, 5900e6)
        assert d.ok and (d.fields, d.n_ok, d.integrity_bits) == (one.fields, one.n_ok, one.integrity_bits)


def test_the_batched_front_end_equals_each_row(monkeypatch):
    """The device engine's path (rows of one length in one front end call), run on host arrays: the same frames, bound and checks to rounding."""
    from nacw.core.lte import rows as lte_rows
    ver, dem, sy = registry.verifier("dsrc_80211p"), registry.demodulator("dsrc_80211p"), registry.synth("dsrc_80211p")
    n = 60000
    X = [add_noise(np.resize(sy.frames(np.random.default_rng(k))[0], n), 20e6, 10e6, 20.0, np.random.default_rng(k)) for k in range(3)] + [np.zeros(n - 1000, np.complex64)]
    rows = [StageRow(em=None, fc=5900e6, n_valid=len(x)) for x in X]
    alone = [ver.verify_iq(x, 20e6, 5900e6) for x in X]
    monkeypatch.setattr(lte_rows, "device_engine", lambda: True)
    got = ver.verify_rows(X, 20e6, rows)
    assert [(v.log10_pfa, v.search, v.measurements["passed"]) for v in got] == [(v.log10_pfa, v.search, v.measurements["passed"]) for v in alone] and got[0].verified and not got[3].verified
    assert [d.n_ok for d in dem.demod_rows(X, 20e6, rows)] == [dem.demod_iq(x, 20e6, 5900e6).n_ok for x in X]


def test_frames_of_5_mhz_spacing_are_not_half_clocked():
    """The quarter clock is wifi_ofdm_5mhz's: its frames, on the channel's centre and on either half of it, are not taken."""
    for k, off in enumerate((0.0, 2.5e6, -2.5e6)):
        rng = np.random.default_rng(20 + k)
        x = htx.train(rng, [htx.frame(rng, 200, r) for r in (6, 12, 24, 12)], 20e6, fs_in=5e6)
        x = (x * np.exp(2j * np.pi * off / 20e6 * np.arange(len(x)))).astype(np.complex64)
        em = look(x, 20e6, 20e6, 0.0, 5900e6, 8.3e6)
        v = registry.verifier("dsrc_80211p").verify(em)
        assert v.attempted and not v.verified and v.measurements["lsig_decodes"] == 0 and not registry.demodulator("dsrc_80211p").demod(em, None).ok


def test_a_look_below_10_msps_is_not_tried():
    v = registry.verifier("dsrc_80211p").verify(Emission(source=SnippetSource(np.ones(8192, np.complex64), 8e6, 5900e6), f_lo=5896e6, f_hi=5904e6))
    assert not v.attempted and not v.verified


def test_the_channels_are_the_records():
    lib = entry_by_id(load_library())
    for wid, m in (("dsrc_80211p", s2), ("public_safety_4940", p2)):
        e = lib[wid]
        (lo, hi), r = e["freq_ranges_hz"][0], e["raster"]
        assert e["waveforms"] == [wid]
        assert all(lo <= c - 5e6 and c + 5e6 <= hi and (c - r["offset_hz"]) % r["spacing_hz"] == 0 for c in m.CHANNELS_HZ)
    at = lambda fc, bw: hc.centres(s2.CHANNELS_HZ, s2.STEP_HZ, fc, bw)                             # noqa: E731
    assert at(5901e6, 8.3e6) == [5900e6] and at(5180e6, 20e6) == [] and set(at(5887.5e6, 75e6)) == set(s2.CHANNELS_HZ)
