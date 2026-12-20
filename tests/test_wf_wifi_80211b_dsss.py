"""What is specific to the 802.11b DSSS / HR-DSSS id (wifi_80211b_dsss): the PLCP constants against on-air data and
the independent test transmitter, the short-preamble SFD and DQPSK question, the multi-PPDU burst finder, the CCK
payload, the decoder on known frames, sample rates, negatives (CW, OFDM Wi-Fi PPDUs, GFSK, zeros) and the bound.

On-air golden data (no identities: PLCP header symbols only): despread Barker symbols, carrier offset removed,
normalised, x 100, from the 2026-11-03 OTA capture n320_ism2g4_2452-2472MHz_ch11_c2462M_r20M_g45_ch0 (2462 MHz,
20 MSps): 7 SYNC symbols, the 16 SFD symbols and the header of
  * a short-preamble PPDU at 0.524 s (SIGNAL 0x6E, SERVICE 0x84, LENGTH 11 us: a 14-octet ACK at 11 Mbit/s),
  * a long-preamble PPDU at 0.531 s (SIGNAL 0x0A, SERVICE 0x04, LENGTH 680 us; its FCS passes in the capture).
The registry-driven round-trip / negative / GPU / curve tests cover the rest.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.dsp import qam
from nacw.core.seq import wifi as seqwifi
from nacw.core.types import Emission, Payload
from nacw.core.wifi import dsss_burst, dsss_cck, dsss_plcp, mac
from nacw.stage2_verify.waveforms import wifi_80211b_dsss as s2
from nacw.stage3_demod.base import integrity_bits
from nacw.stage3_demod.waveforms import wifi_80211b_dsss as s3
from nacw.synth.waveforms import wifi_80211b_dsss as tx
from nacw.synth.waveforms._base import add_noise, noise_only

FS = 20e6

AIR_SHORT_RE = (-100, -97, 118, 75, 60, 37, -129, 98, -101, -78, -117, -98, 94, -81, -89, -102, -120, 79, -134, 106, -63, 91,
                -87, 110, -6, -26, 6, -14, -37, -106, 61, 6, -113, 17, 5, 1, 88, 84, -15, -95, 36, 31, -115, 137, 15, -2, -52,
                108)
AIR_SHORT_IM = (11, 44, 12, 13, -37, -23, 22, 17, 35, -2, 54, 52, -7, 10, 25, 38, 8, -51, -9, 4, 60, 7, 31, 12, 83, -106, 89,
                -94, -76, 64, -22, 99, 14, -122, 83, -111, -11, -26, -67, 14, 136, 90, -1, -25, 114, -113, 32, -33)
AIR_LONG_RE = (51, 54, -54, 48, 52, -50, 53, 50, 49, 48, 52, 52, -52, -51, -51, 47, 49, -51, -48, -48, 50, 50, 43, -48, -54, 51,
               54, -52, -49, 56, -52, 53, -51, 53, -47, 50, 54, 55, 47, 48, -50, 53, -52, 51, -51, -54, 52, -54, -47, -49, -52,
               -49, -52, 52, -49, -45, -47, 48, 53, -48, -50, 47, 50, -55, -50, 50, -46, 49, -49, 50, 49, -46)
AIR_LONG_IM = (-84, -85, 92, -86, -88, 84, -86, -84, -80, -82, -85, -88, 83, 82, 87, -87, -87, 86, 85, 91, -87, -86, -88, 85, 84,
               -84, -86, 88, 86, -89, 89, -89, 93, -87, 88, -85, -81, -81, -86, -87, 94, -90, 90, -90, 83, 81, -85, 83, 83, 86, 88,
               84, 85, -91, 85, 87, 88, -83, -91, 88, 82, -88, -88, 86, 87, -91, 89, -86, 87, -86, -88, 84)
# (SIGNAL, SERVICE, LENGTH) -> CRC-16 as sent (MSB first), read on air in that capture and in the 2026-11-10 ch11 look
AIR_HEADERS = {(0x6E, 0x84, 11): 47618, (0x6E, 0x04, 15): 35796, (0x6E, 0x04, 21): 3266, (0x0A, 0x04, 616): 27091,
               (0x0A, 0x04, 680): 15488, (0x0A, 0x04, 3016): 5535, (0x0A, 0x04, 112): 43981, (0x0A, 0x04, 568): 34328,
               (0x0A, 0x04, 3272): 59569}


def _octets(bits):
    return s3.octets_lsb(np.asarray(bits, dtype=np.uint8))


def _air(re, im):
    return (np.asarray(re) + 1j * np.asarray(im)) / 100.0


def _bits_of_int(v, n):
    return [(v >> i) & 1 for i in range(n)]


# ============================================================================================ PLCP constants
def test_header_crc_on_air_and_independent_transmitter():
    """The on-air (SIGNAL, SERVICE, LENGTH, CRC) quadruples: dsss_plcp and the transmitter's own bitwise CRC-16
    (written separately) both reproduce every CRC read on air."""
    for (sig, svc, ln), crc in AIR_HEADERS.items():
        h = np.asarray(dsss_plcp.plcp_header_pack(sig, ln, svc))
        assert int("".join(str(int(b)) for b in h[32:]), 2) == crc
        bits = _bits_of_int(sig, 8) + _bits_of_int(svc, 8) + _bits_of_int(ln, 16)
        assert tx.crc16_plcp(bits) == [int(b) for b in h[32:]]
        p = dsss_plcp.plcp_header_parse(h)
        assert bool(p["crc_ok"]) and int(p["signal"]) == sig and int(p["length_us"]) == ln


def test_length_extension_matches_on_air_frames():
    """SERVICE b7 at 11 Mbit/s: the on-air LENGTH 11 us with b7 set is a 14-octet ACK, LENGTH 15 us without it a
    20-octet RTS; the transmitter's LENGTH rule (16.2.3.5) gives the same pairs."""
    assert int(dsss_plcp.psdu_octets(11, 0x6E, 0x84)) == 14
    assert int(dsss_plcp.psdu_octets(15, 0x6E, 0x04)) == 20
    for octets, ln, svc in ((14, 11, 0x84), (20, 15, 0x04)):
        _, L, S = tx.plcp_header(11.0, octets)
        assert (L, S) == (ln, svc)
    for n in range(14, 400):
        for rate in (1.0, 2.0, 5.5, 11.0):
            _, L, S = tx.plcp_header(rate, n)
            assert int(dsss_plcp.psdu_octets(L, tx.SIGNAL[rate], S)) == n, (rate, n)


def test_sfd_bits():
    """SFDs in transmission order (LSB first); the short one is the time reverse of the long one."""
    lo, sh = np.asarray(dsss_plcp.sfd_bits(False)), np.asarray(dsss_plcp.sfd_bits(True))
    assert "".join(map(str, lo)) == "0000010111001111"
    np.testing.assert_array_equal(sh, lo[::-1])
    assert list(lo) == _bits_of_int(tx.SFD_LONG, 16) and list(sh) == _bits_of_int(tx.SFD_SHORT, 16)


def _decode_air(sym: np.ndarray, short: bool, dq_table) -> tuple[np.ndarray, np.ndarray]:
    """Scrambled bits of the 7 SYNC + 16 SFD (DBPSK) and header (DBPSK / DQPSK with dq_table) symbols ->
    (descrambled SFD bits, descrambled header bits)."""
    z = sym[1:] * np.conj(sym[:-1])
    s = list((z[:23].real < 0).astype(np.uint8))
    if short:
        t = np.asarray(dq_table)
        k = np.argmax(np.real(z[23:47, None] * np.exp(-1j * t[None, :])), axis=1)
        for v in k:
            s += [v >> 1, v & 1]
    else:
        s += list((z[23:71].real < 0).astype(np.uint8))
    d = np.asarray(seqwifi.descramble_selfsync(np.asarray(s, dtype=np.uint8)))
    return d[7:23], d[23:71]


def test_short_preamble_sfd_and_dqpsk_table_on_air():
    """The open question of the phase 3E engines, settled on air: after the short SYNC, the descrambled DBPSK bits
    are the short SFD 0x05CF exactly, and the 24 DQPSK header symbols decoded with the 80211b_dqpsk table (00 -> 0,
    01 -> pi/2, 11 -> pi, 10 -> -pi/2) give a header whose CRC-16 passes (SIGNAL 11 Mbit/s, LENGTH 11 us, SERVICE
    0x84). Every other assignment of the four dibits to the four phase changes fails the CRC."""
    sym = _air(AIR_SHORT_RE, AIR_SHORT_IM)
    table = qam.dpsk_table("80211b_dqpsk")
    sfd, hdr = _decode_air(sym, True, table)
    np.testing.assert_array_equal(sfd, np.asarray(dsss_plcp.sfd_bits(True)))
    p = dsss_plcp.plcp_header_parse(hdr)
    assert bool(p["crc_ok"]) and int(p["signal"]) == 0x6E and int(p["length_us"]) == 11 and int(p["service"]) == 0x84
    import itertools
    passes = []
    for perm in itertools.permutations(range(4)):
        t = [table[i] for i in perm]
        _, h = _decode_air(sym, True, t)
        passes.append(bool(dsss_plcp.plcp_header_parse(h)["crc_ok"]))
    assert sum(passes) == 1


def test_long_preamble_sfd_and_header_on_air():
    sym = _air(AIR_LONG_RE, AIR_LONG_IM)
    sfd, hdr = _decode_air(sym, False, None)
    np.testing.assert_array_equal(sfd, np.asarray(dsss_plcp.sfd_bits(False)))
    p = dsss_plcp.plcp_header_parse(hdr)
    assert bool(p["crc_ok"]) and int(p["signal"]) == 0x0A and int(p["length_us"]) == 680


def test_transmitter_tables_agree_with_the_receiver():
    """The test transmitter's own scrambler, DQPSK table, CCK codewords and CRC-32 against the receiver's."""
    rng = np.random.default_rng(3)
    d = rng.integers(0, 2, 300).astype(np.uint8)
    for seed in (tx.SEED["long"], tx.SEED["short"], 0x55):
        s = tx.scramble(d, seed)
        # tx seed bit 6 = z^-1 (newest); seq.wifi state bit 0 = s[-1] (newest)
        st = int("".join(str((seed >> i) & 1) for i in range(7)), 2)
        np.testing.assert_array_equal(s, np.asarray(seqwifi.scramble_selfsync(d, state=st)))
        np.testing.assert_array_equal(np.asarray(seqwifi.descramble_selfsync(s))[7:], d[7:])
    t = qam.dpsk_table("80211b_dqpsk")
    for (a, b), ph in tx.DQPSK.items():
        assert abs(np.exp(1j * t[2 * a + b]) - np.exp(1j * ph)) < 1e-9
    for rate, m in ((11.0, 6), (5.5, 2)):
        C, L = dsss_cck.codebook(rate)
        k = 8 if rate == 11.0 else 4
        for word, lab in zip(C, L):
            d4 = [0, 0] + [int(v) for v in lab]
            if rate == 11.0:
                p2, p3, p4 = tx.QPSK[(d4[2], d4[3])], tx.QPSK[(d4[4], d4[5])], tx.QPSK[(d4[6], d4[7])]
            else:
                p2, p3, p4 = d4[2] * math.pi + math.pi / 2, 0.0, d4[3] * math.pi
            e = lambda a: np.exp(1j * a)  # noqa: E731
            want = np.array([e(p2 + p3 + p4), e(p3 + p4), e(p2 + p4), -e(p4), e(p2 + p3), e(p3), -e(p2), 1.0])
            np.testing.assert_allclose(word, want, atol=1e-6)
        assert len(C) == 2 ** m and k == m + 2
    for n in (0, 1, 13, 100):
        b = bytes(rng.integers(0, 256, n).astype(np.uint8))
        assert zlib.crc32(b) & 0xFFFFFFFF == mac.crc32_ieee(b)


# ============================================================================================ synthetic scenes
def _ppdu(psdu, rate, pre, ppm=0.0, amp=1.0, df=0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    x = tx.chips_to_iq(tx.ppdu_chips(psdu, rate, pre), ppm, float(rng.uniform()))
    n = np.arange(x.size)
    return (amp * x * np.exp(2j * np.pi * df * n / FS + 1j * rng.uniform(0, 2 * np.pi))).astype(np.complex64)


def _ofdm_ppdu(rng, n_sym=40):
    """A legacy OFDM Wi-Fi PPDU at 20 MSps: L-STF, L-LTF, then random QPSK symbols (64-FFT, CP 16)."""
    parts = [np.asarray(seqwifi.lstf_time()), np.asarray(seqwifi.lltf_time())]
    used = np.r_[1:27, 38:64]
    for _ in range(n_sym):
        X = np.zeros(64, np.complex64)
        X[used] = (rng.choice([-1, 1], used.size) + 1j * rng.choice([-1, 1], used.size)) / math.sqrt(2)
        s = np.fft.ifft(X) * 8
        parts.append(np.concatenate([s[-16:], s]))
    x = np.concatenate(parts).astype(np.complex64)
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def _gfsk(rng, n_bits=400, df=3e6):
    from nacw.synth import modulators
    sym = rng.integers(0, 2, n_bits) * 2.0 - 1
    x = modulators.cpm(sym, 1e6, FS, 0.5, 0.5, 2)
    return (x * np.exp(2j * np.pi * df * np.arange(x.size) / FS)).astype(np.complex64)


def _scene(rng, snr_db=12.0):
    """~20 ms: DSSS PPDUs (two transmitters, a data frame and its ACK 10 us apart, short and long preambles, all
    four rates) among OFDM PPDUs and Bluetooth GFSK bursts."""
    ap, sta = tx.mac_addr(rng), tx.mac_addr(rng)
    bcn = tx.mgmt_frame(8, b"\xff" * 6, ap, ap, 1, tx.beacon_body("SCENE-NET", 6, rng, 123456))
    plan = [(0.4e-3, bcn, 1.0, "long", 1.0, 0.0),
            (3.0e-3, tx.protected_data(sta, ap, 2, 300, rng), 2.0, "short", 0.7, 12e3),
            (None, tx.ack(sta), 1.0, "long", 1.0, 0.0),                 # SIFS after the previous one
            (9.0e-3, tx.protected_data(sta, ap, 3, 120, rng), 11.0, "short", 0.8, -9e3),
            (None, tx.ack(sta), 2.0, "short", 1.0, 0.0),
            (13.0e-3, tx.protected_data(sta, ap, 4, 60, rng), 5.5, "long", 0.9, 5e3),
            (None, tx.ack(sta), 1.0, "long", 1.0, 0.0),
            (17.0e-3, bcn, 1.0, "long", 1.0, 0.0)]
    buf = np.zeros(int(21e-3 * FS), np.complex64)
    t_next = 0
    starts = []
    for t0, psdu, rate, pre, amp, df in plan:
        x = _ppdu(psdu, rate, pre, ppm=float(rng.uniform(-20, 20)), amp=amp, df=df, rng=rng)
        n0 = int(t0 * FS) if t0 is not None else t_next + int(10e-6 * FS)
        buf[n0: n0 + x.size] += x
        starts.append(n0)
        t_next = n0 + x.size - 160 // 4             # the low-pass tail is not air time
    for t0 in (2.0e-3, 7.5e-3, 11.0e-3, 15.5e-3):
        x = _ofdm_ppdu(rng)
        buf[int(t0 * FS): int(t0 * FS) + x.size] += x
    for t0 in (1.6e-3, 6.0e-3, 12.2e-3, 19.5e-3):
        x = _gfsk(rng)
        buf[int(t0 * FS): int(t0 * FS) + x.size] += x
    y = add_noise(buf, FS, 20e6, snr_db, rng, p_on=1.0)
    return y, plan, starts, ap


def test_burst_finder_and_receive_find_every_ppdu_in_a_mixed_scene():
    rng = np.random.default_rng(21)
    y, plan, starts, ap = _scene(rng)
    rec = s2.search(y, FS)
    hd = rec.headers
    assert len(hd) == len(plan), [(round(p.t_sfd / FS * 1e3, 3), p.rate_mbps) for p in hd]
    assert [p.rate_mbps for p in hd] == [p[2] for p in plan]
    assert [p.preamble for p in hd] == [p[3] for p in plan]
    for p, n0, pl in zip(hd, starts, plan):
        sync = 128 if pl[3] == "long" else 56
        assert abs((p.t_sfd - sync * 20) - n0) < 40                       # SYNC start within 2 us
    # every payload decodes to its FCS
    res = dsss_cck.demod_ppdus(y, FS, hd)
    for p, c in zip(hd, res):
        bits = p.payload_bits if p.rate_mbps <= 2 else c.bits
        assert mac.fcs_ok(_octets(bits)), (p.rate_mbps, p.preamble)
    # positions examined: a few times the air time of the DSSS PPDUs, far below the record
    assert rec.n_positions < 0.6 * len(y) / 20


def test_decoder_fields_encryption_and_integrity_on_known_frames():
    rng = np.random.default_rng(5)
    y, plan, _, ap = _scene(rng)
    v = s2.VERIFIER.verify_iq(y, FS, 2437e6)
    assert v.verified and v.log10_pfa < -20
    assert v.measurements["preambles"] == {"long": 5, "short": 3}
    v.handoff.update(fc_hz=2437e6, fs_hz=FS)
    d = s3.DEMODULATOR.demod_iq(y, FS, 2437e6, v)
    f = d.fields
    assert d.ok and d.n_ok == len(plan) and d.n_tried == len(plan)
    assert d.integrity_bits == pytest.approx(32 * len(plan))
    assert f["ssids"] == ["SCENE-NET"] and f["n_bssids"] == 1 and f["bssids"] == [mac.mac_str(ap)]
    assert f["ds_channels"] == {"6": 2} or f["ds_channels"] == {6: 2}
    assert f["countries"] == {"US": 2}
    assert f["protected_mpdus"] == 3 and f["frame_kinds"]["beacon"] == 2
    assert d.payload == Payload.ENCRYPTED and "Protected bit set on 3 of 8" in d.encryption and "CCMP" in d.encryption
    assert d.depth == "D4" and d.variant == "HR-DSSS" and f["channel"] == 6
    assert "phy_rates" in f and f["plcp"]["short 11 Mbit/s"] == 1
    # no data-frame body is returned anywhere
    assert not any(isinstance(x, (bytes, bytearray)) for x in f.values())


def test_integrity_bits_are_net_of_the_candidates():
    assert integrity_bits(32, 1, 1) == 32
    assert integrity_bits(32 * 2, 10, 2) == pytest.approx(64 - math.log2(45))


def test_cck_symbol_parity_matters():
    """A CCK PPDU whose extra pi sits on the even symbols instead of the odd ones fails the FCS (the decoder would
    have told the two apart on air); the standard's passes."""
    rng = np.random.default_rng(8)
    for rate, pre in ((11.0, "short"), (5.5, "long")):
        psdu = tx.protected_data(tx.mac_addr(rng), tx.mac_addr(rng), 1, 80, rng)
        ch = tx.ppdu_chips(psdu, rate, pre)
        n_bark = 11 * ((128 + 16 + 48) if pre == "long" else (56 + 16 + 24))
        wrong = ch.copy()
        n_cck = (ch.size - n_bark) // 8
        for m in range(0, n_cck, 2):
            wrong[n_bark + 8 * m: n_bark + 8 * m + 8] *= -1
        for chips, want in ((ch, True), (wrong, False)):
            x = tx.chips_to_iq(chips, 3.0, 0.3)
            y = np.concatenate([np.zeros(400, np.complex64), x, np.zeros(400, np.complex64)])
            y = add_noise(y, FS, 20e6, 25.0, rng, p_on=1.0)
            rec = dsss_burst.receive(y, FS)
            hd = rec.headers
            assert len(hd) == 1 and hd[0].rate_mbps == rate
            c = dsss_cck.demod_ppdus(y, FS, hd)[0]
            assert mac.fcs_ok(_octets(c.bits)) is want, (rate, want)


@pytest.mark.parametrize("fs", [25e6, 30.72e6, 22e6])
def test_other_sample_rates(fs):
    """The band cut of a 100 / 200 MSps capture is 25 MSps, of a 61.44 MSps one 30.72 MSps (a fractional period)."""
    from nacw.synth.waveforms._base import resample_complex
    case = tx.SYNTH.case(np.random.default_rng(4), 15.0)
    iq = resample_complex(case.iq, FS, fs)
    em = Emission(source=SnippetSource(iq, fs, case.fc_hz), f_lo=case.fc_hz - 10e6, f_hi=case.fc_hz + 10e6)
    v = s2.VERIFIER.verify(em)
    assert v.verified, v.evidence
    assert abs(v.handoff["fs_hz"] - fs) < 1
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and tx.SYNTH.check(case.truth, d) and d.n_ok == 7


def test_ppdu_cut_by_the_end_of_the_record_is_not_counted():
    rng = np.random.default_rng(2)
    bcn = tx.mgmt_frame(8, b"\xff" * 6, tx.mac_addr(rng), tx.mac_addr(rng), 1, tx.beacon_body("CUT", 1, rng, 1))
    x = _ppdu(bcn, 1.0, "long", rng=rng)
    y = np.concatenate([np.zeros(2000, np.complex64), x[: x.size * 2 // 3]])
    y = add_noise(y, FS, 20e6, 20.0, rng, p_on=1.0)
    v = s2.VERIFIER.verify_iq(y, FS, 2412e6)
    assert v.measurements["headers_ok"] == 1                          # the header is there ...
    d = s3.decode(y, FS, 1, None)
    assert not d.ok and d.n_tried == 0                                # ... the payload is not complete


# ============================================================================================ negatives
def _negative(y, fs=FS):
    v = s2.VERIFIER.verify_iq(y, fs, 2437e6)
    d = s3.decode(y, fs, 6, None)
    return v, d


def test_negatives_cw_zeros_ofdm_gfsk():
    rng = np.random.default_rng(13)
    n = int(20e-3 * FS)
    t = np.arange(n) / FS
    cases = {
        "cw": (np.exp(2j * np.pi * 1.3e6 * t) + 0.05 * noise_only(n, rng)).astype(np.complex64),
        "zeros": np.zeros(n, np.complex64),
        "constant": np.ones(n, np.complex64),
    }
    ofdm = np.zeros(n, np.complex64)
    for k in range(8):
        x = _ofdm_ppdu(rng, n_sym=int(rng.integers(20, 120)))
        a = int(k * 2.4e-3 * FS)
        ofdm[a: a + x.size] += x[: n - a]
    cases["ofdm"] = add_noise(ofdm, FS, 20e6, 25.0, rng, p_on=1.0)
    g = np.zeros(n, np.complex64)
    for k in range(12):
        x = _gfsk(rng, 600, df=float(rng.uniform(-8e6, 8e6)))
        a = int(k * 1.6e-3 * FS)
        g[a: a + x.size] += x[: n - a]
    cases["gfsk"] = add_noise(g, FS, 20e6, 25.0, rng, p_on=1.0)
    for name, y in cases.items():
        v, d = _negative(y)
        assert not v.verified, (name, v.evidence)
        assert not d.ok, (name, d.evidence)


def test_bound_numbers():
    """Per position and preamble: 17/2^16 x 697/2^16 (SYNC + SFD), x 2^-22 with the header (CRC-16, SIGNAL)."""
    assert s2.LOG10_P_SFD == pytest.approx(math.log10(2 * 17 * 697 / 2 ** 32))
    assert s2.LOG10_P_HDR == pytest.approx(math.log10(2 * 17 * 697 / 2 ** 54))
    rec = dsss_burst.DsssReceive(n_positions=10 ** 6, period=20.0)
    rec.ppdus = [dsss_burst.Ppdu(t_sfd=1000.0 * i, preamble="long", crc_ok=True, signal=0x0A, service=4,
                                 length_us=100, rate_mbps=1.0) for i in range(1, 3)]
    pfa, k_hdr, k_sfd = s2.bound(rec)
    lam = 6 + s2.LOG10_P_HDR
    assert (k_hdr, k_sfd) == (2, 2)
    assert pfa == pytest.approx(2 * lam - math.log10(2) + math.log10(2))


# ============================================================================================ real captures (`data`)
def _capture(rel: str):
    import json
    from pathlib import Path

    from nacw.core.capture import CaptureIQ

    from tests._helpers import ood_roots
    for root in ood_roots():
        d = Path(root) / rel
        if d.is_dir():
            meta = json.loads(next(d.glob("*.sigmf-meta")).read_text())
            g = meta["global"]
            return CaptureIQ(next(d.glob("*.sigmf-data")), g["core:datatype"], float(g["core:sample_rate"]),
                             float(meta["captures"][0]["core:frequency"]))
    pytest.skip(f"{rel} not found (NACW_DATA)")


def _run_band(rel: str, fc: float):
    cap = _capture(rel)
    em = Emission(source=cap, f_lo=fc - 10e6, f_hi=fc + 10e6)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v) if v.verified else None
    return v, d


@pytest.mark.data
def test_air_cck_short_preamble_and_length_extension():
    """OTA 2026-11-03, 61.44 MSps look, channel 11 (2462 MHz, cut at 30.72 MSps): QoS-null data frames, RTS and
    ACKs at 11 Mbit/s CCK, long and short preamble, all with a valid FCS: the CCK codewords, the phi1 DQPSK table with
    the odd-symbol pi, the first symbol's reference, the short SFD and DQPSK header, and SERVICE b7 (the 14-octet
    ACKs) checked on air."""
    v, d = _run_band("OTA/n320_ism2g4_2411-2473MHz_c2442M_r61p44M_g50_ch0", 2462e6)
    assert v.verified and v.measurements["preambles"]["short"] >= 2
    assert d is not None and d.ok
    ok = d.fields["fcs_ok_by_plcp"]
    assert ok.get("long 11 Mbit/s", 0) >= 3 and ok.get("short 11 Mbit/s", 0) >= 2, ok


@pytest.mark.data
def test_air_short_preamble_headers():
    """OTA 2026-11-03, channel 11 at 20 MSps: short-preamble PPDUs whose DQPSK PLCP header passes the CRC-16."""
    v, d = _run_band("OTA/n320_ism2g4_2452-2472MHz_ch11_c2462M_r20M_g45_ch0", 2462e6)
    assert v.verified and v.measurements["preambles"]["short"] >= 10, v.measurements


@pytest.mark.data
def test_air_beacons_confirm():
    """LUT sweep 2026-11-10, channel 11 at 20 MSps: 1 Mbit/s long-preamble beacons / probes / control frames with a
    valid FCS; the band is CONFIRMED with SSIDs and the network's RSN suites."""
    v, d = _run_band("lut_sweep_2026-11-10/n320_wifi_2g4_ch11_2452-2472MHz_c2462M_r20M_g50_ch0", 2462e6)
    assert v.verified and d is not None and d.ok and d.n_ok >= 40 and d.integrity_bits >= 1000
    assert "DIRECT-0f-HP MRG488 Laserjet" in d.fields["ssids"] and d.fields.get("rsn")
    assert d.fields["ds_channels"] == {11: d.fields["frame_kinds"]["beacon"]}


def test_coherent_decisions_make_fewer_bit_errors(monkeypatch):
    """1 Mbit/s long-preamble payloads: the coherent re-decision (square-law reference) makes fewer bit errors than
    rx_80211b's differential detection near the FCS threshold (theory: about half)."""
    rng = np.random.default_rng(9)
    err = {False: 0, True: 0}
    for _ in range(6):
        ap = tx.mac_addr(rng)
        psdu = tx.mgmt_frame(8, b"\xff" * 6, ap, ap, 1, tx.beacon_body("X" * 10, 6, rng, 5))
        truth = tx.octet_bits(psdu)
        y = np.concatenate([np.zeros(2000, np.complex64), _ppdu(psdu, 1.0, "long", ppm=5.0, df=23e3, rng=rng),
                            np.zeros(2000, np.complex64)])
        y = add_noise(y, FS, 20e6, -5.0, rng, p_on=1.0)
        got = {}
        for coh in (False, True):
            monkeypatch.setattr(dsss_burst, "COHERENT", coh)
            hd = [p for p in dsss_burst.receive(y, FS).headers if p.payload_bits is not None]
            got[coh] = hd[0].payload_bits[: truth.size] if hd else None
        if got[False] is not None and got[True] is not None:
            for coh in (False, True):
                err[coh] += int(np.sum(got[coh] != truth))
    assert err[False] > 0 and err[True] < 0.7 * err[False], err
