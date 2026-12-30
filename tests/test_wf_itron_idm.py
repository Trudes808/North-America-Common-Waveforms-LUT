"""Itron IDM and NetIDM: the checks against two other forms, what they give on constant words, one packet through both stages at several rates, clocks and offsets, SCM+ beside IDM both ways, and
what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec.crc import crc16_ccitt_false
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import itron_ert as ert
from nacw.stage2_verify.waveforms import itron_idm as s2
from nacw.stage3_demod.waveforms import itron_idm as s3
from nacw.synth.waveforms import itron_idm as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only
from nacw.synth.waveforms.itron_ert import ERT_CHIP_RATE, ert_manchester_chips, ook_chips, scmplus_packet

WID, FC = "itron_idm", sy.SYNTH.fc_hz
V, D = registry.verifier(WID), registry.demodulator(WID)


def _packet(seed, kind=0x07):
    r = np.random.default_rng(seed)
    return sy.packet(bytes(int(v) for v in r.integers(1, 256, 4)), kind, bytes(int(v) for v in r.integers(0, 256, 75)))


def _case(packets, snr=20.0, fs=524288.0, off=0.0, ppm=0.0, seed=1):
    x = [np.zeros(int(6e-3 * fs))]
    for p in packets:
        bits = sy.bits_of(p) if isinstance(p, bytes) else p
        x += [ook_chips(ert_manchester_chips(bits), ERT_CHIP_RATE * (1 + ppm * 1e-6), fs), np.zeros(int(12e-3 * fs))]
    x = np.concatenate(x)
    x = x * np.exp(2j * np.pi * off * np.arange(len(x)) / fs)
    return Case(add_noise(x.astype(np.complex64), fs, 100e3, snr, np.random.default_rng(seed)), fs, FC, 100e3)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_checks_against_rtlamr_and_rtl_433():
    for k in range(20):
        p = _packet(k)
        assert len(p) == 92 and s3.checks(p) and not s3.empty(p)
        assert crc16_ccitt_false(p[4:92], 0xFFFF) == 0x1D0F == crc16_ccitt_false(p[9:13] + p[88:90], 0xFFFF)     # rtlamr's residue
        assert crc16_ccitt_false(p[4:90], 0xD895) == int.from_bytes(p[90:92], "big")                               # rtl_433's start value, sent as it is
        for i in (4 * 8 + k, 9 * 8 + k, 40 * 8 + k, 88 * 8 + k % 16, 90 * 8 + k % 16):
            q = bytearray(p)
            q[i // 8] ^= 128 >> i % 8
            assert not s3.checks(bytes(q))


def test_constant_words_fail_and_empty_packets_are_refused():
    assert not any(s3.checks(bytes([v]) * 92) for v in range(256))
    good = b"\x12\x34\x56\x78"
    empties = [sy.packet(bytes(4), 7, _packet(1)[13:88]), sy.packet(bytes(4), 7, bytes(75)), sy.packet(good, 7, bytes(75)), sy.packet(good, 7, b"\xff" * 75), sy.packet(good, 7, (b"\x55\xaa" * 38)[:75])]
    assert all(s3.checks(p) and s3.empty(p) for p in empties)              # their checks are right: they are refused for what they hold
    for p in empties:
        v, d, level = _run(_case([p], 25.0))
        assert not d.ok and d.integrity_bits == 0 and level < Level.CONFIRMED


@pytest.mark.parametrize("fs,off,ppm", [(300e3, 20e3, 0), (524288.0, 0.0, 11000), (524288.0, -25e3, -11000), (1.0e6, 30e3, 300), (2.4e6, -10e3, 5000), (12.5e6, 15e3, 0)])
def test_one_packet_confirms(fs, off, ppm):
    v, d, level = _run(_case([_packet(3)], 15.0, fs, off, ppm))
    assert v.verified and v.log10_pfa <= -4 and d.integrity_bits == 32 and level == Level.CONFIRMED and d.payload == Payload.CLEAR and d.fields["kinds"] == {"IDM": 1}
    (e,) = d.events
    assert abs(e.fc - FC - off) < 500 and abs(e.t0 - 6e-3) < 3e-4 and abs(e.t1 - e.t0 - 44.92e-3 / (1 + ppm * 1e-6)) < 2e-4


def test_kinds_repeats_and_a_failed_check():
    a, b = _packet(4), _packet(5, 0x18)
    assert _run(_case([a, b]))[1].fields["kinds"] == {"IDM": 1, "NetIDM": 1}
    assert _run(_case([a, a]))[1].integrity_bits <= 32 < _run(_case([a, b]))[1].integrity_bits
    q = bytearray(a)
    q[50] ^= 1
    v, d, level = _run(_case([bytes(q)]))
    assert v.verified and not d.ok and level == Level.VERIFIED and d.fields["packets_ok"] == 0
    v, d, level = _run(_case([1 - sy.bits_of(a)]))                           # the other Manchester convention
    assert level == Level.CONFIRMED


def test_scm_plus_and_idm_do_not_take_each_other():
    """One bit apart in the byte behind one sync word."""
    plus = [scmplus_packet(77 + k, 0x5C, 1234 + k, xorout=0xFFFF) for k in range(3)]            # its endpoint type is even IDM's length byte
    v, d, _ = _run(_case(plus))
    assert not v.verified and v.score == 0 and not d.ok
    assert ert.VERIFIER.verify(emission(_case(plus))).verified
    r = ert.VERIFIER.verify(emission(_case([_packet(k) for k in range(5)])))
    assert not r.verified and "SCM+" not in r.measurements["kinds"]


def test_a_long_burst_holds_every_packet():
    """Packets back to back make one burst of 0.45 s: whichever piece a packet ends in, one holds all of it."""
    x = np.concatenate([sy.bits_of(_packet(10 + k)) for k in range(10)])
    assert _run(_case([x]))[1].fields["packets_ok"] == 10


def test_noise_and_what_is_not_returned():
    for k in range(8):
        assert V.verify(emission(Case(noise_only(131072, np.random.default_rng(k)), 524288.0, FC, 1e5))).score == 0
    p = _packet(6)
    v, d, _ = _run(_case([p]))
    assert set(d.fields) - {"fc_hz"} == set(D.open_fields) and all(set(e.stats) == {"n_err", "manchester"} for e in d.events)
    text = str(d.fields) + d.evidence + v.evidence + str(v.measurements)
    assert str(int.from_bytes(p[9:13], "big")) not in text and p[9:13].hex() not in text
