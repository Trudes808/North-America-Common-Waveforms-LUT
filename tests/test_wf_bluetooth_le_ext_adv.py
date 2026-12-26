"""Bluetooth LE extended advertising: the code and the mapper against the specification's text, every PHY to its CRC-24, the channel's whitening, broken packets, legacy packets left to bluetooth_le, and what is not
returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.ble import adv_phy
from nacw.core.ble import ext_adv as xa
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth import modulators as _sm
from nacw.synth.waveforms import bluetooth_le_ext_adv as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "bluetooth_le_ext_adv"
V, D = registry.verifier(WID), registry.demodulator(WID)


def _case(symbols, ch, rate=1e6, snr=25.0, n=1):
    x = _sm.cpm(np.array(symbols, dtype=float) * 2 - 1, rate, 8e6, 0.5, 0.5, 2)
    x = np.concatenate([np.zeros(4000)] + [np.concatenate([x, np.zeros(4000)])] * n).astype(np.complex64)
    return Case(add_noise(x, 8e6, 1.2e6, snr, np.random.default_rng(1)), 8e6, sy.channel_hz(ch), 1.2e6)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_patterns_against_the_transmitter_s():
    pdu = b"\x07\x01\x00"
    for phy, name in (("1M", "1M"), ("2M", "2M"), ("Coded S=8", "Coded")):
        p = xa.patterns()[name]
        assert sy.symbols(pdu, 5, phy)[: len(p)] == p.tolist()
    # Core 6.0 Vol 6 Part B 3.3.1: from state 0 a single 1 gives the code's two generators in turn: 11, 10, 11, 11
    assert xa.encode([1, 0, 0, 0]).tolist() == [1, 1, 1, 0, 1, 1, 1, 1] == sy.convolve([1, 0, 0, 0])


@pytest.mark.parametrize("phy", sy.PHYS)
@pytest.mark.parametrize("ch", [0, 11, 36])
def test_one_packet_of_each_phy_confirms(phy, ch):
    rng = np.random.default_rng(ch)
    pdu = sy.aux_adv_ind(rng, sy.ad(0x16, bytes(range(30))))
    v, d, level = _run(_case(sy.symbols(pdu, ch, phy), ch, 2e6 if phy == "2M" else 1e6))
    assert level == Level.CONFIRMED and d.fields["phys"] == {phy: 1} and d.fields["channel"] == ch and d.fields["data_octets"] == {32: 1} and d.fields["ad_types"] == {"0x16": 1}
    assert d.payload == Payload.CLEAR and d.fields["header_fields"] == {"AdvA": 1, "AdvDataInfo": 1, "TxPower": 1} and d.integrity_bits > 24


def test_a_wrong_bit_or_another_channel_s_whitening_does_not_confirm():
    s = sy.symbols(sy.aux_adv_ind(np.random.default_rng(0), sy.ad(0x16, bytes(20))), 7, "1M")
    broken = s[:120] + [1 - s[120]] + s[121:]
    assert not _run(_case(broken, 7))[1].ok
    assert not _run(_case(s, 8))[1].ok


def test_legacy_packets_on_a_primary_channel_are_not_its():
    from nacw.synth.waveforms.ble_beacons_trackers import adv_packet_bits
    c = _case(adv_packet_bits(bytes([0x02, 12]) + bytes(range(1, 13)), 37), 37, n=6)
    assert registry.verifier("bluetooth_le").verify(emission(c)).verified and not V.verify(emission(c)).verified


def test_noise_and_the_access_address_alone():
    v = V.verify(emission(Case(add_noise(np.zeros(200000, np.complex64) + 1e-9, 8e6, 1.2e6, 0.0, np.random.default_rng(5), p_on=1.0), 8e6, 2440e6, 1.2e6)))
    assert not v.verified
    s = xa.patterns()["1M"].tolist() + np.random.default_rng(2).integers(0, 2, 300).tolist()        # its packets' preamble and address, no packet
    assert not _run(_case(s, 10))[1].ok


def test_nothing_that_names_a_device():
    rng = np.random.default_rng(9)
    pdu = sy.aux_adv_ind(rng, sy.ad(0x09, b"KITCHEN"))
    v, d, level = _run(_case(sy.symbols(pdu, 3, "2M"), 3, 2e6))
    said = repr((v.evidence, v.measurements, d.evidence, d.fields)).lower()
    address = pdu[4:10]
    assert level == Level.CONFIRMED and set(d.fields) - {"fc_hz"} == set(D.open_fields)
    assert "kitchen" not in said and address.hex() not in said and address[::-1].hex() not in said and ":".join(f"{x:02x}" for x in address[::-1]) not in said


def test_the_payload_a_rider_reads():
    pdu = sy.aux_adv_ind(np.random.default_rng(1), sy.ad(0x16, b"\xfa\xff" + bytes(24)))
    assert xa.payload(pdu) == sy.ad(0x16, b"\xfa\xff" + bytes(24)) and xa.split(b"\x07") == (0, [], b"") and xa.split(b"\x02\x05hello") == (0, [], b"")
    assert adv_phy.PDU_TYPES[7] == "ADV_EXT_IND"
