"""bluetooth_le_data: channel map, CRCInit recovery, the distinct-PDU rule, the bound, LE 1M / 2M round trip."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.ble import le_phy
from nacw.stage2_verify.waveforms import bluetooth_le_data as s2
from nacw.synth.waveforms import bluetooth_le_data as sy
from nacw.synth.waveforms._base import emission


def test_channel_index_map():
    assert [le_phy.channel_index(f) for f in (2402e6, 2404e6, 2424e6, 2426e6, 2428e6, 2478e6, 2480e6)] == [37, 0, 10, 38, 11, 36, 39]
    assert le_phy.channel_index(2403e6) is None
    assert all(le_phy.channel_index(f) == k for k, f in sy.DATA_CHANNEL_HZ.items())


def test_whitening_equals_bluetooth_le_receiver():
    from nacw.stage3_demod.waveforms.bluetooth_le import ble_whitening_seq
    for ch in (0, 9, 17, 36, 37, 38, 39):
        assert le_phy.whitening(ch, 200).tolist() == ble_whitening_seq(ch, 200).tolist()


def test_crc_init_recovered_from_any_packet():
    rng = np.random.default_rng(1)
    for _ in range(200):
        init = int(rng.integers(0, 1 << 24))
        bits = rng.integers(0, 2, int(rng.integers(16, 400))).astype(np.uint8)
        r = le_phy.crc24(bits, init)
        crc = np.array([(r >> (23 - k)) & 1 for k in range(24)], dtype=np.uint8)
        assert le_phy.crc_init_from(bits, crc) == init
    # the advertising CRC of the bluetooth_le receiver gives back 0x555555
    from nacw.stage3_demod.waveforms.bluetooth_le import ble_crc24
    bits = rng.integers(0, 2, 120).astype(np.uint8)
    assert le_phy.crc_init_from(bits, ble_crc24(bits)) == 0x555555


def _pk(aa, init, pdu):
    p = le_phy.LePacket(0, 0, 0, aa, 0, crc_init=init, dev_hz=300e3)
    p.extra["pdu"] = pdu
    return p


def test_identical_copies_do_not_agree_with_themselves():
    copies = [_pk(0x12345678, 0xABCDEF, b"\x01\x00") for _ in range(6)]
    assert le_phy.confirmed_links(copies) == {}
    two = copies + [_pk(0x12345678, 0xABCDEF, b"\x05\x00")]
    assert le_phy.confirmed_links(two)[0x12345678]["agree"] == 2


def test_bound():
    pk = [_pk(0x12345678, 0xABCDEF, b"\x01\x00"), _pk(0x12345678, 0xABCDEF, b"\x05\x00"), _pk(0x12345678, 0x111111, b"\x09\x00")]
    pk += [_pk(0x1000 + i, i, bytes([i, 0])) for i in range(50)]                 # 50 singleton groups: no pair to count
    conf, b, kind = s2.links(pk, 2e6)
    assert list(conf) == [0x12345678] and b == pytest.approx(math.log10(3) - 24 * math.log10(2))


def test_round_trip_both_rates_and_fields():
    for seed, want in ((0, None), (2, None)):
        c = sy.SYNTH.case(np.random.default_rng(100 + seed), 25.0)
        v = registry.verifier("bluetooth_le_data").verify(emission(c))
        d = registry.demodulator("bluetooth_le_data").demod(emission(c), v)
        assert v.verified and sy.SYNTH.check(c.truth, d), (c.truth, d.fields)
        lk = d.fields["links"][f"{c.truth['aa']:08X}"]
        assert "empty PDU" in lk["pdu_kinds"] and lk["gap_us_within_events"]


def test_ble_advertising_and_classic_are_not_links():
    from nacw.synth.waveforms.bluetooth_classic import SYNTH as BR
    from nacw.synth.waveforms.bluetooth_le import SYNTH as BLE
    for S in (BLE, BR):
        c = S.case(np.random.default_rng(9), 30.0)
        c.fc_hz = 2426e6 if S is BLE else 2440e6
        v = registry.verifier("bluetooth_le_data").verify(emission(c))
        assert not v.verified, v.evidence
