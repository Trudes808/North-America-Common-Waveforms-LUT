"""802.11b PLCP (nacw.core.wifi.dsss_plcp), checked against a transcription of the reference receiver cited by the
catalog: sinhavikashk/Wifi-SSID-Detection-using-SDR src/wifi_dsss_rx.m (crc16_plcp, sfd, header field reads)."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.wifi import dsss_plcp as p

RNG = np.random.default_rng(11)


def ref_crc16_plcp(bits):
    """wifi_dsss_rx.m crc16_plcp(): reg = 0xFFFF; fb = msb ^ bit; reg <<= 1; if fb: reg ^= 0x1021; ~reg."""
    reg = 65535
    for b in bits:
        fb = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 65535
        if fb:
            reg ^= 4129
    return (~reg) & 0xFFFF


def ref_header(signal, service, length_us):
    """Header in transmission order as wifi_dsss_rx.m reads it: h(1:8) SIGNAL, h(9:16) SERVICE, h(17:32) LENGTH,
    all sum(h .* 2.^(0:n-1)) (LSB first), h(33:48) = bitshift(crc, -(15:-1:0)) (MSB first)."""
    h = [(signal >> i) & 1 for i in range(8)] + [(service >> i) & 1 for i in range(8)]
    h += [(length_us >> i) & 1 for i in range(16)]
    crc = ref_crc16_plcp(h)
    h += [(crc >> s) & 1 for s in range(15, -1, -1)]
    return np.array(h, np.uint8)


def ref_sfd():
    """wifi_dsss_rx.m: sfd = bitand(bitshift(hex2dec('F3A0'), -(0:15)), 1)."""
    return np.array([(0xF3A0 >> i) & 1 for i in range(16)], np.uint8)


def test_sfd_bits():
    np.testing.assert_array_equal(p.sfd_bits(), ref_sfd())
    np.testing.assert_array_equal(p.sfd_bits(), [0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1])
    # the short SFD 0x05CF, sent LSB first, is the time reverse of the long SFD as sent (the standard's rule)
    np.testing.assert_array_equal(p.sfd_bits(short=True), p.sfd_bits()[::-1])


def test_header_pack_matches_reference_and_parse():
    sigs = np.array([0x0A, 0x14, 0x37, 0x6E] * 5)
    serv = RNG.integers(0, 256, size=sigs.size)
    lens = RNG.integers(0, 65536, size=sigs.size)
    h = p.plcp_header_pack(sigs, lens, serv)
    assert h.shape == (sigs.size, 48) and h.dtype == np.uint8
    for k in range(sigs.size):
        np.testing.assert_array_equal(h[k], ref_header(int(sigs[k]), int(serv[k]), int(lens[k])))
    q = p.plcp_header_parse(h)
    np.testing.assert_array_equal(q["signal"], sigs)
    np.testing.assert_array_equal(q["service"], serv)
    np.testing.assert_array_equal(q["length_us"], lens)
    assert q["crc_ok"].all() and q["signal_valid"].all()
    np.testing.assert_array_equal(q["rate_mbps"], np.array([1, 2, 5.5, 11] * 5, np.float32))
    np.testing.assert_array_equal(q["crc"], [ref_crc16_plcp(ref_header(int(s), int(v), int(l))[:32])
                                             for s, v, l in zip(sigs, serv, lens)])


def test_parse_reference_built_headers_and_errors():
    refs = np.stack([ref_header(0x0A, 0, 8 * n) for n in (14, 100, 1500)])
    q = p.plcp_header_parse(refs)
    assert q["crc_ok"].all()
    np.testing.assert_array_equal(p.psdu_octets(q["length_us"], q["signal"], q["service"]), [14, 100, 1500])
    bad = refs.copy()
    bad[:, 20] ^= 1
    assert not p.plcp_header_parse(bad)["crc_ok"].any()
    odd = p.plcp_header_parse(ref_header(0x0B, 0, 100))
    assert bool(odd["crc_ok"]) and not bool(odd["signal_valid"]) and float(odd["rate_mbps"]) == 0
    with pytest.raises(ValueError):
        p.plcp_header_pack(0x0A, 70000)


def test_psdu_octets_rules():
    # wifi_dsss_rx.m: 11 Mbps floor(L*11/8) - SERVICE b7; 5.5 Mbps floor(L*11/16); 1 Mbps L/8
    np.testing.assert_array_equal(p.psdu_octets(np.array([112, 112, 1000, 1000, 1000, 500]),
                                                np.array([0x0A, 0x14, 0x37, 0x6E, 0x6E, 0x01]),
                                                np.array([0, 0, 0, 0, 0x80, 0])),
                                  [14, 28, 687, 1375, 1374, -1])
    assert int(p.ppdu_duration_us(112)) == 304 and int(p.ppdu_duration_us(112, "short")) == 208


@pytest.mark.gpu
def test_gpu_matches_numpy(cp):
    sigs = np.array([0x0A, 0x14, 0x37, 0x6E] * 16)
    lens = RNG.integers(0, 65536, size=sigs.size)
    h = p.plcp_header_pack(sigs, lens)
    hg = p.plcp_header_pack(cp.asarray(sigs), cp.asarray(lens))
    np.testing.assert_array_equal(cp.asnumpy(hg), h)
    noisy = h ^ (RNG.random(h.shape) < 0.01).astype(np.uint8)
    a, b = p.plcp_header_parse(noisy), p.plcp_header_parse(cp.asarray(noisy))
    for k in a:
        np.testing.assert_array_equal(cp.asnumpy(b[k]), a[k])
    np.testing.assert_array_equal(cp.asnumpy(p.sfd_bits(xp=cp)), p.sfd_bits())
