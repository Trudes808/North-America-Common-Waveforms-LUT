"""Z-Wave (ITU-T G.9959): frames against the algorithms of the Recommendation and of an independent implementation, the bound against another packet radio, and what is not reported.

Independent references: baol/waving-z wavingz.h: the checksum rule (std::accumulate from 0xff with bit_xor) and the field order (packet_t); G.9959 8.1.3.8
GenerateCheckSum; the CRC-16 from 0x1D0F of "123456789" is the catalogue's CRC-16/SPI-FUJITSU check value 0xE5CC.
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import zwave_908 as s2
from nacw.stage3_demod.waveforms import zwave_908 as d3
from nacw.synth.waveforms import zwave_908 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("zwave_908"), registry.demodulator("zwave_908")


def _case(x, snr=20.0, fc=908.41e6, seed=0):
    x = np.concatenate([np.zeros(3000), x, np.zeros(3000)]).astype(np.complex64)
    return Case(add_noise(x, 800e3, 200e3, snr, np.random.default_rng(seed)), 800e3, fc, 200e3)


def _send(mode, octets, preamble=None, seed=0, dev=None):
    rng = np.random.default_rng(seed)
    return sy.fsk(sy.tones(mode, octets, preamble or sy.PREAMBLE_BYTES[mode]), mode, 800e3, rng, dev or (29e3 if mode == "R3" else 20e3), 0.0)


def test_checks():
    assert sy.crc16_serial(b"123456789") == 0xE5CC
    body = bytes(range(30))
    assert d3.check("R3", body + sy.crc16_serial(body).to_bytes(2, "big")) == (True, 16.0) and d3.check("R3", body + b"\0\0")[0] is False
    f = bytes(sy.mpdu("R2", 0xC1234567, 1, 5, 1, 3, [0x25, 1, 0xFF], ack=True))
    x = 0xFF
    for b in f[:-1]:
        x ^= b
    assert f[-1] == x and d3.check("R2", f) == (True, 8.0) and len(f) == f[7] and f[5] == 0x41 and f[8] == 5
    assert d3.command_class("R2", f) == 0x25 and d3.command_class("R2", bytes(sy.mpdu("R2", 1, 5, 1, 3, 3, []))) is None


@pytest.mark.parametrize("mode", ("R1", "R2", "R3"))
def test_one_frame(mode):
    """One frame verifies; it confirms only where its check has 16 bits."""
    f = sy.mpdu(mode, 0xDEADBEEF, 7, 1, 1, 5, [0x31, 5, 1, 2, 3], ack=True)
    c = _case(_send(mode, f), fc=916.0e6 if mode == "R3" else 908.41e6)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and -5.5 < v.log10_pfa < -4.5 and d.fields["frames_ok"] == 1 and d.payload == Payload.CLEAR
    assert (ladder(0.5, v, d)[0] == Level.CONFIRMED) == (mode == "R3")
    e = v.events[0]
    want = (8 * (len(f) + 1) + s2.PRE_BITS) / s2.RATES[mode]
    assert abs((e.t1 - e.t0) - want) < 20 / s2.RATES[mode] and abs(v.measurements["deviation_hz"] / (29e3 if mode == "R3" else 20e3) - 1) < 0.2


def test_a_repeated_frame_counts_once():
    f = _send("R2", sy.mpdu("R2", 0xDEADBEEF, 7, 1, 1, 5, [0x31, 5, 1]))
    c = _case(np.concatenate([np.concatenate([f, np.zeros(2400)])] * 6))
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.measurements["frames"] == 6 and v.log10_pfa > -5.5 and d.integrity_bits == 8.0 and ladder(0.5, v, d)[0] == Level.VERIFIED


def test_no_identifier_is_reported():
    c = sy.SYNTH.case(np.random.default_rng(4), 20.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    shown = (str(d.fields) + d.evidence + v.evidence + str(v.measurements) + str([(e.identity, e.stats) for e in v.events + d.events])).lower()
    assert d.ok and f"{c.truth['home']:08x}" not in shown and str(c.truth["home"]) not in shown and "home" not in shown


class _OtherRadio:
    """Packet radio of the same rate and deviation with an alternating preamble: its own sync word, random content of random length."""

    def __init__(self, sync):
        self.sync = sync

    def case(self, rng, mode):
        parts = []
        for _ in range(12):
            octets = [self.sync & 255] + [int(v) for v in rng.integers(0, 256, int(rng.integers(12, 40)))]
            t = sy.tones(mode, octets, 12, violations=False)
            keep = np.ones(len(t), bool)
            keep[2 * 8 * 12: 2 * 8 * 13] = False                # without 0xF0
            parts += [sy.fsk(t[keep], mode, 800e3, rng, 20e3, 0.0), np.zeros(4000)]
        return _case(np.concatenate(parts), 25.0, seed=int(rng.integers(1 << 30)))


@pytest.mark.parametrize("sync", (0xF0, 0xD3, 0xAA, 0x2D))
def test_another_packet_radio(sync):
    """Even with 0xF0 for its sync word: 12 packets a record, whose length byte, type and source fit by chance once in 500."""
    n = 0
    for seed in range(15):
        v = V.verify(emission(_OtherRadio(sync).case(np.random.default_rng(seed), "R2")))
        n += v.verified
    assert n <= (1 if sync == 0xF0 else 0)                       # 180 packets x 2.0e-3 expect 0.36 with 0xF0 itself


def test_beams():
    one = sy.tones("R2", [0x55, 17, 0x3C], 20)
    c = _case(sy.fsk(np.concatenate([one] * 10), "R2", 800e3, np.random.default_rng(1), 20e3, 0.0))
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and v.measurements["beams"] >= 9 and v.log10_pfa > -5.0 and not d.ok and ladder(0.5, v, d)[0] == Level.VERIFIED


@pytest.mark.parametrize("source", ("GFSK", "4-FSK", "OOK", "periodic noise", "spread-spectrum clock", "tone"))
def test_hard_sources_on_the_other_channel(source):
    """tests/test_negative_sets.py shows the 916 MHz channel; here 908.4 MHz with its two rates."""
    from tools.audit_false_positives import NO_NOISE, other_trial
    for snr in (10.0,) if source in NO_NOISE else (10.0, 30.0):
        for k in range(3):
            e = other_trial("zwave_908", source, snr, k)[1].source
            assert not V.verify(emission(Case(e.iq, e.rate, 908.41e6, 200e3))).verified
