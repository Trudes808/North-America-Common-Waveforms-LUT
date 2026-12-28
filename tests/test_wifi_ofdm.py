"""The shared Wi-Fi OFDM receive code (nacw/core/wifi: ppdu, psdu, ofdm_verify, special, tx) and the batched Viterbi.

Golden vectors from air: signalling fields decoded from the OTA 5 GHz channel 36 capture (2026-11-03) whose
checks pass; they pin the CRC-4 definition of HE-SIG-A (settled on 74 of 75 real HE PPDUs) and the CRC-8 layout
independently of the test transmitter. `data` tests re-run the front end on that capture.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from nacw.core.fec import convcode as cc
from nacw.core.fec.viterbi_batch import viterbi_batch
from nacw.core.wifi import detect, lsig, ofdm_verify, ppdu, psdu, sig, special, tx

AIR_HE_SIGA = ("1100110010000010000001010011111111100110100101000000",
               "1100010010000010000001010011111111100001100110000000")
AIR_VHT_SIGA = "001011111101011000000011101011100101111101000000"
AIR_LSIG_24MBPS_28 = "100100011100000001000000"


def _bits(s):
    return np.array([int(c) for c in s], dtype=np.uint8)


def _scene(parts, snr_db, rng, cfo=33e3, csd=0):
    x, _ = tx.scene(parts, rng)
    if csd:                                     # a second transmit antenna with a cyclic shift: two paths
        x = x + 0.8 * np.roll(x, csd)
    p0 = np.mean(np.abs(np.concatenate(parts)) ** 2)
    n = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))) * np.sqrt(p0 / 10 ** (snr_db / 10) / 2)
    return ((x + n) * np.exp(2j * np.pi * cfo * np.arange(len(x)) / 20e6)).astype(np.complex64)


# ------------------------------------------------------------------------------------------ golden vectors from air
def test_crc4_definition_matches_real_he_siga():
    for s in AIR_HE_SIGA:
        b = _bits(s)
        assert bool(ppdu.sig_crc4_ok(b[None])[0])
        assert sig.hesiga_su_parse(b[None])["tail_ok"][0]
        # the alternatives the catalog discussion left open do not match
        c8 = np.asarray(sig.crc8_sig(b[None, :42]))[0]
        assert not np.array_equal(c8[4:], b[42:46])


def test_vht_siga_and_lsig_from_air():
    v = sig.vhtsiga_parse(_bits(AIR_VHT_SIGA)[None])
    assert v["ok"][0] and v["crc_ok"][0] and v["reserved_ok"][0]
    l = lsig.lsig_parse(_bits(AIR_LSIG_24MBPS_28)[None])
    assert l["ok"][0] and l["rate_mbps"][0] == 24 and l["length"][0] == 28


def test_transmitter_signalling_fields_pass_their_checks():
    he = tx.he_siga_bits(bss_color=33)
    assert bool(ppdu.sig_crc4_ok(he[None])[0])
    u = tx.usig_bits(bss_color=5)
    p = sig.usig_parse(u[None])
    assert bool(ppdu.sig_crc4_ok(u[None])[0]) and p["validate_ok"][0] and p["phy_version"][0] == 0


# ------------------------------------------------------------------------------------------ Viterbi
@pytest.mark.parametrize("terminated", [False, True])
def test_viterbi_batch_decodes_noisy_codewords(terminated):
    rng = np.random.default_rng(3)
    B, T = 40, 200
    u = rng.integers(0, 2, (B, T)).astype(np.uint8)
    u[:, -6:] = 0
    llr = (1 - 2.0 * cc.bcc_encode(u)) * 2 + rng.normal(0, 1.1, (B, 2 * T))
    bits, end_state, metric = viterbi_batch(llr.astype(np.float32), end=np.full(B, T) if terminated else None)
    assert np.array_equal(bits, u)
    assert np.all(metric > 0.8)


def test_viterbi_batch_variable_lengths():
    rng = np.random.default_rng(4)
    L = rng.integers(30, 120, 16)
    llr = np.zeros((16, 240), np.float32)
    want = np.zeros((16, 120), np.uint8)
    for i, n in enumerate(L):
        u = rng.integers(0, 2, n).astype(np.uint8)
        u[-6:] = 0
        llr[i, : 2 * n] = 3 * (1 - 2.0 * cc.bcc_encode(u[None])[0])
        want[i, :n] = u
    bits, _, _ = viterbi_batch(llr, end=L)
    assert np.array_equal(bits, want)


def test_random_llrs_pass_the_sig_checks_at_their_bit_rate():
    """The bits counted in the bounds (ofdm_verify): L-SIG 9, HT-SIG 15 (CRC 8, tail 6, reserved 1)."""
    rng = np.random.default_rng(0)
    b, _, _ = viterbi_batch(cc.lsig_coded_llr(rng.normal(0, 3, (60000, 48)).astype(np.float32)), 24)
    rate = float(lsig.lsig_parse(b)["ok"].mean())
    assert 0.5 * 2 ** -9 < rate < 1.5 * 2 ** -9
    b, _, _ = viterbi_batch(cc.sig2_coded_llr(rng.normal(0, 3, (120000, 96)).astype(np.float32)), 48)
    assert float(sig.htsig_parse(b)["ok"].mean()) < 3 * 2 ** -15


# ------------------------------------------------------------------------------------------ front end
def test_front_end_classifies_every_format_and_passes_its_checks():
    rng = np.random.default_rng(1)
    b = tx.beacon("02:11:22:33:44:55", "T", 6)
    parts = [tx.nonht_ppdu(b, 6, 0x5D), tx.nonht_ppdu(b, 36, 0x11), tx.ht_ppdu(b, 3), tx.vht_ppdu(8, rng=rng),
             tx.he_su_ppdu(6, rng=rng, bss_color=33), tx.eht_mu_ppdu(5, rng=rng, bss_color=7)]
    fe = ppdu.front_end(_scene(parts, 20.0, rng), 20e6)
    assert fe.n == 6
    names = [detect.FORMAT_NAMES[c] for c in fe.host("fmt")]
    assert names == ["NON_HT", "NON_HT", "HT_MF", "VHT", "HE_SU", "EHT"]
    for g, i in (("non_ht", 0), ("non_ht", 1), ("ht", 2), ("vht", 3), ("he", 4), ("eht", 5)):
        _, ok = ofdm_verify.passes(fe, g)
        assert ok[i], g
    assert int(fe.he["bss_color"][4]) == 33 and int(fe.usig["bss_color"][5]) == 7


def test_cyclic_shift_diversity_does_not_defeat_the_ltf_tests():
    """A two-antenna legacy preamble with a 200 ns cyclic shift halves the time-domain L-LTF correlation; the
    channel-blind tests (lag-64 repetition, compact channel) still pass."""
    rng = np.random.default_rng(2)
    b = tx.beacon("02:11:22:33:44:55", "T", 6)
    fe = ppdu.front_end(_scene([tx.nonht_ppdu(b, 6, 9)] * 3, 25.0, rng, csd=4), 20e6)
    assert fe.n == 3
    assert np.all(fe.host("compact") > 0.9) and np.all(fe.host("lag64_corr") > 0.9)


def test_noise_and_tones_give_no_ppdu():
    rng = np.random.default_rng(5)
    n = (rng.standard_normal(400000) + 1j * rng.standard_normal(400000)).astype(np.complex64)
    assert ppdu.front_end(n, 20e6).n == 0
    t = np.arange(400000)
    tone = (np.exp(2j * np.pi * 1.25e6 * t / 20e6) + 0.05 * n).astype(np.complex64)     # repeats at lag 16 and 64
    assert ppdu.front_end(tone, 20e6).n == 0


def test_channel_compactness():
    rng = np.random.default_rng(6)
    flat = np.ones((4, 52), np.complex64)
    noise = (rng.standard_normal((200, 52)) + 1j * rng.standard_normal((200, 52))).astype(np.complex64)
    assert np.all(ppdu.channel_compactness(flat) > 0.95)
    assert np.all(ppdu.channel_compactness(noise) < 0.7)


def test_resampled_band_cut():
    """A band cut at 25 MSps (a 100 / 200 MSps capture decimated by 4 / 8) is resampled to 20 MSps."""
    from scipy.signal import resample_poly
    rng = np.random.default_rng(7)
    b = tx.beacon("02:11:22:33:44:55", "T", 6)
    x = _scene([tx.nonht_ppdu(b, 6, 9), tx.ht_ppdu(b, 2)], 25.0, rng)
    fe = ppdu.front_end(resample_poly(x, 5, 4).astype(np.complex64), 25e6)
    assert fe.n == 2 and fe.host("service_ok")[0] and bool(fe.ht["ok"][1])


# ------------------------------------------------------------------------------------------ DATA field
@pytest.mark.parametrize("rate", lsig.RATES_MBPS)
def test_nonht_psdu_round_trip_every_rate(rate):
    rng = np.random.default_rng(rate)
    f = tx.data_frame("02:11:22:33:44:55", "0a:00:00:00:00:01", 200, rng)
    fe = ppdu.front_end(_scene([tx.nonht_ppdu(f, rate, int(rng.integers(1, 128)))], 30.0, rng), 20e6)
    res = psdu.decode(fe, [0])
    assert res and res[0].fcs_ok and res[0].mpdus[0] == f


@pytest.mark.parametrize("mcs,sgi", [(0, False), (3, True), (5, False), (7, True)])
def test_ht_psdu_round_trip(mcs, sgi):
    rng = np.random.default_rng(10 + mcs)
    f = tx.data_frame("02:11:22:33:44:55", "0a:00:00:00:00:01", 300, rng)
    fe = ppdu.front_end(_scene([tx.ht_ppdu(f, mcs, 77, short_gi=sgi)], 32.0, rng), 20e6)
    res = psdu.decode(fe, [0])
    assert res and res[0].fcs_ok and res[0].mpdus[0] == f


def test_ampdu_walk_checks_each_subframe_by_its_fcs():
    rng = np.random.default_rng(12)
    m = [tx.data_frame("02:11:22:33:44:55", "0a:00:00:00:00:01", n, rng) for n in (50, 77, 120)]
    a = bytearray(tx.ampdu(m))
    subs = psdu.ampdu_walk(bytes(a))
    assert [ok for _, ok in subs] == [True, True, True]
    a[30] ^= 0xFF                                           # corrupt the first MPDU: its FCS fails, the rest pass
    subs = psdu.ampdu_walk(bytes(a))
    assert [ok for _, ok in subs] == [False, True, True]
    assert psdu.ampdu_walk(b"\x00" * 64) == []              # an all-zero PSDU yields no subframe


def test_special_patterns():
    from nacw.synth.waveforms import wifi_awdl_apple as aw
    from nacw.synth.waveforms import wifi_direct_nan as dn
    rng = np.random.default_rng(13)
    assert special.match(aw.awdl_frame("02:00:00:00:00:01", 0, rng), ("awdl",)) == "awdl_action"
    assert special.match(dn.nan_sdf("02:00:00:00:00:02", "50:6f:9a:01:12:34", b"\x01" * 6, rng), ("nan", "p2p")) == "nan_sdf"
    assert special.match(dn.p2p_beacon("02:00:00:00:00:03", "DIRECT-ab-X", rng), ("nan", "p2p")) == "p2p_go"
    assert special.match(tx.beacon("02:11:22:33:44:55", "DIRECTOR", 6), ("nan", "p2p")) is None
    assert special.match(aw.awdl_frame("02:00:00:00:00:01", 0, rng), ("nan", "p2p")) is None


def test_channel_centres_and_box_rule():
    assert ofdm_verify.channel_centres(2437e6, 20e6) == [2437e6]
    assert ofdm_verify.channel_centres(5210e6, 80e6) == [5200e6, 5220e6, 5180e6, 5240e6]
    # a Bluetooth-sized box gets its Wi-Fi channel since phase 5F (the file pipeline labels it only from the PPDUs inside
    # its own regions); W2-A's 12 MHz rule is still there as an argument
    assert ofdm_verify.channel_centres(2437e6, 2e6) == [2437e6]
    assert ofdm_verify.channel_centres(2437e6, 2e6, min_box_hz=12e6) == []
    assert ofdm_verify.channel_centres(5975e6, 20e6) == [5975e6]


# ------------------------------------------------------------------------------------------ real capture
OTA = Path(os.environ.get("NACW_DATA", "/srv/shared/Datasets/ARGUS/OOD_captures")) / "OTA"
CH36 = OTA / "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0" / "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0.sigmf-data"


@pytest.mark.data
@pytest.mark.skipif(not CH36.exists(), reason="OTA channel 36 capture not available")
def test_real_channel_36_capture():
    from nacw.core.capture import read_iq
    from nacw.core.wifi.frames import FrameSummary
    fe = ppdu.front_end(read_iq(CH36, "ci16_le", 0, 20_000_000).astype(np.complex64), 20e6)
    f = fe.host("fmt")
    assert fe.n >= 110
    assert ofdm_verify.passes(fe, "he")[1].sum() >= 2 and ofdm_verify.passes(fe, "vht")[1].sum() >= 10
    res = psdu.decode(fe, np.nonzero(f == detect.NON_HT)[0])
    s = FrameSummary()
    for r in res:
        for m in r.mpdus:
            s.add(m, r.kind)
    assert s.n >= 100 and "eduroam" in s.ssids and s.awdl.get("awdl_mif", 0) >= 5


def test_ht_data_pilots_turn_by_a_place_a_symbol():
    """802.11-2020 19.3.11.10: in DATA symbol n pilot j has base value (n + j) mod 4 of (1, 1, 1, -1); received HT frames have them so (docs/dev/reports/2026-12-27_burst-halow.md, section 9). Transmitter
    and receiver are held to it apart, so that they cannot agree on something else."""
    from nacw.core.seq import wifi as wseq
    p = np.asarray(wseq.PILOT_POLARITY)
    want = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1], [1, 1, 1, -1]]
    assert np.array_equal(wseq.pilots(5, first=3, rotate=True), np.array(want) * p[3:8, None])
    assert np.array_equal(wseq.pilots(5, first=3), np.array([want[0]] * 5) * p[3:8, None])           # non-HT and the SIG fields: held still
    x = tx.ht_ppdu(bytes(range(60)), 0)
    for n in range(4):
        X = np.fft.fft(x[720 + 80 * n + 16: 720 + 80 * n + 80])[[-21, -7, 7, 21]]
        assert np.allclose(X, np.array(want[n]) * p[3 + n], atol=1e-4)
