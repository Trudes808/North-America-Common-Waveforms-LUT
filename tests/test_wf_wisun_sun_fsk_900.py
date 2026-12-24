"""SUN FSK (IEEE 802.15.4g): the frame coding against published sequences and a second implementation, one frame's bound, other packet radios, and what is not reported.

Golden vectors: the first 30 bits of PN9 in IEEE P802.15-10-0113-00-004g 6.11.2.2; CRC check values of "123456789" (KERMIT 0x2189, IEEE 802.3 0xCBF43926); the PHR of contiki-ng prop-mode.c
(octet 1 = length bits 10:8 | 0x10 for a 16-bit FCS | 0x08 for whitening, most significant bit first).
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import sunfsk as fec
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import wisun_sun_fsk_900 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "wisun_sun_fsk_900"
V, D = registry.verifier(WID), registry.demodulator(WID)


def _case(x, snr=20.0, seed=0):
    x = np.concatenate([np.zeros(6000), x, np.zeros(6000)]).astype(np.complex64)
    return Case(add_noise(x, 1.2e6, 200e3, snr, np.random.default_rng(seed)), 1.2e6, 915e6, 200e3)


def test_whitening_and_check_sequences():
    want = "000011110111000010110011011011"
    assert "".join(map(str, fec.pn9()[:30])) == want and sy.pn9_bits(5000) == fec.pn9()[:5000].tolist()
    m = b"123456789"
    bits = sy.lsb_first(m)
    c16, c32 = (np.packbits(sy.crc_sent(bits, *a), bitorder="little").tobytes() for a in ((16, 0x1021, 0, False), (32, 0x04C11DB7, 0xFFFFFFFF, True)))
    assert c16 == (0x2189).to_bytes(2, "little") and c32 == (0xCBF43926).to_bytes(4, "little")
    assert fec.fcs_ok(m + c16, 16) and fec.fcs_ok(m + c32, 32) and not fec.fcs_ok(m + c32[::-1], 32) and not fec.fcs_ok(bytes(20), 32)


def test_the_phy_header_is_contikis():
    b = sy.frame_bits(bytes(300), True, True)
    n = 300 + 2
    octets = [(n >> 8) + 0x10 + 0x08, n & 0xFF]
    head = b[64 + 16: 64 + 32]
    assert head == [o >> i & 1 for o in octets for i in range(7, -1, -1)]
    assert fec.phr(head) == {"mode_switch": 0, "reserved": 0, "fcs_bits": 16, "whitened": True, "length": n}


@pytest.mark.parametrize("mode", list(sy.MODES))
def test_one_frame_confirms(mode):
    rng = np.random.default_rng(3)
    m = sy.mac("data", rng)
    b = sy.frame_bits(m, False, True)
    c = _case(sy.gfsk(b, *sy.MODES[mode], 1.2e6, 15e-6, rng), 22.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and -8.1 < v.log10_pfa < -6.5 and ladder(0.5, v, d)[0] == Level.CONFIRMED and d.payload == Payload.ENCRYPTED
    assert d.fields["wisun_frames"] == {"data": 1} and list(d.fields["rates"]) == [f"{sy.MODES[mode][0] / 1e3:g} kbit/s"]
    e = v.events[0]
    assert abs((e.t1 - e.t0) - (len(b) - 48) / sy.MODES[mode][0]) < 4 / sy.MODES[mode][0]


def test_a_long_frame_and_a_clock_error():
    """1,500 octets at 60 ppm: 0.7 symbols from one end to the other."""
    rng = np.random.default_rng(5)
    b = sy.frame_bits(sy.mac("advertisement", rng) + bytes(int(v) for v in rng.integers(0, 256, 1500)), False, True)
    for clock in (60e-6, -60e-6):
        c = _case(sy.gfsk(b, 300e3, 0.5, 1.2e6, clock, rng), 24.0)
        assert D.demod(emission(c), None).ok


def test_the_mac_header():
    rng = np.random.default_rng(6)
    for kind, typ, sec in (("advertisement", "PAN advertisement", False), ("data", "data", True), ("ack", "acknowledgement", False)):
        s = fec.mac_summary(sy.mac(kind, rng))
        assert s["wisun"] == typ and s["security"] == sec and s["level"] == (6 if sec else 0)
    assert fec.mac_summary(b"\x41\x88\x01\x34\x12\xff\xff\x00\x00\x07")["type"] == "data" and fec.mac_summary(b"")["type"] == "short"
    for _ in range(300):                                   # whatever the octets, no failure
        fec.mac_summary(rng.integers(0, 256, int(rng.integers(0, 40)), dtype=np.uint8).tobytes())


def test_no_identifier_is_reported():
    c = sy.SYNTH.case(np.random.default_rng(4), 20.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert d.ok and not {"pan", "pan_id", "address", "netname", "eui"} & set(d.fields) and all(not e.identity for e in d.events)


class _OtherRadio(sy.SunFskSynth):
    """The same transmitter with another sync word."""
    sfd = 0xD391

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t = 0.004
        while True:
            n = int(rng.integers(20, 120))
            b = [0, 1] * 40 + [int(c) for c in f"{self.sfd:016b}"] + [int(v) for v in rng.integers(0, 2, 8 * n + 16)]
            x = sy.gfsk(b, 100e3, 0.5, self.fs, 0.0, rng)
            a = int(t * self.fs)
            if a + len(x) > len(buf):
                return buf, {}
            buf[a: a + len(x)] = x
            t += len(x) / self.fs + 2e-3


@pytest.mark.parametrize("sfd", (0xD391, 0x2DD4, 0x5555, 0x904E))
def test_another_packet_radio(sfd):
    """Its sync word is not the delimiter; or it is (0x904E), and the PHY header must fit by chance."""
    t = _OtherRadio()
    t.sfd = sfd
    for seed in range(8):
        c = t.case(np.random.default_rng(seed), 25.0)
        v = V.verify(emission(c))
        assert not v.verified and not D.demod(emission(c), None).ok, v.evidence
