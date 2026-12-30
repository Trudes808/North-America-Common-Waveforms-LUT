"""Z-Wave Long Range: the constants against the published radio configuration, the check and what it gives on constant words, one frame, a beam, the 802.15.4 signal at this chip rate, rates and
offsets off centre, and what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.channels import centres_for
from nacw.core.fec.crc import crc16_poly
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import ieee802154_oqpsk as zb
from nacw.stage2_verify.waveforms import zwave_lr_912 as s2
from nacw.stage3_demod.waveforms import zwave_lr_912 as s3
from nacw.synth.waveforms import ieee802154_oqpsk as zigbee
from nacw.synth.waveforms import zwave_lr_912 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, on_power, resample_complex

WID = "zwave_lr_912"
V, D = registry.verifier(WID), registry.demodulator(WID)
FRAME = tx.mpdu(0xC1234567, 1, 300, 1, 7, [0x9F, 0x03] + list(range(20)), ack=True)


def _case(parts, snr=20.0, fs=4e6, fc=912e6, off=0.0, seed=0):
    """Octet strings [(octets, preamble symbols)] 2 ms apart."""
    gap = np.zeros(int(2e-3 * fs), np.complex64)
    x = np.concatenate([gap] + [y for o, n in parts for y in (tx.oqpsk(tx.chips_of(tx.symbols_of(o, n)), fs), gap)])
    x = x * np.exp(2j * np.pi * off * np.arange(len(x)) / fs)
    return Case(add_noise(x, fs, 1e6, snr, np.random.default_rng(seed), on_power(x)), fs, fc, 1e6)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_chips_are_not_those_of_802_15_4():
    assert "".join(map(str, s2.CHIPS[0])) == format(0xC8DD7892, "032b")[::-1]
    assert int("".join(map(str, zb.ZB_CHIPS[0]))[::-1], 2) == 0x744AC39B              # the same notation gives the code the configuration lists for 802.15.4
    assert all((tx.chips_of([s]) == s2.CHIPS[s]).all() for s in range(16))
    for own, other in ((s2.TEMPLATE, zb.ZB_DIFF_TABLE), (zb.SYNC_TEMPLATE, s2.TABLE)):      # a run of any symbol of the one at any turn, either polarity, is far from the other's template
        far = min(int((np.roll(np.tile(r ^ inv, 10), k)[:319] != own).sum()) for r in other for k in range(32) for inv in (0, 1))
        assert far > s2.MAX_ERR + 20
    d = [(a[1:] != b[1:]).sum() for i, a in enumerate(s2.TABLE) for b in s2.TABLE[:i]]
    assert min(d) >= 9


def test_the_check_and_constant_words():
    assert crc16_poly(b"123456789", 0x1021, 0x1D0F) == 0xE5CC                        # CRC-16/SPI-FUJITSU of the catalogue of parametrised CRCs
    assert s3.frame_of(bytes(FRAME)) == bytes(FRAME) and s3.frame_of(bytes(FRAME) + b"\x55") == bytes(FRAME)
    assert s3.frame_of(bytes(FRAME[:-1])) is None and s3.frame_of(bytes([FRAME[0] ^ 1] + FRAME[1:])) is None
    assert s3.frame_of(bytes(256)) is None
    for v in range(256):
        assert s3.frame_of(bytes([v]) * 256) is None
        if 14 <= v <= 192:
            assert crc16_poly(bytes([v]) * (v - 2), 0x1021, 0x1D0F) != v * 257       # none would pass the CRC either


@pytest.mark.parametrize("fs,fc,off", [(4e6, 912e6, 0.0), (5e6, 912.3e6, -3e5), (12.5e6, 918.2e6, 1.8e6), (30.72e6, 915e6, -3e6), (50e6, 902e6, 10e6)])
def test_one_frame_confirms_at_any_rate_and_offset(fs, fc, off):
    c = _case([(FRAME, 80)], fs=fs, fc=fc, off=off)
    em = emission(c)
    em.f_lo, em.f_hi = fc + off - 0.55e6, fc + off + 0.55e6
    v = V.verify(em)
    d = D.demod(em, v)
    assert v.verified and v.measurements["frames"] == 1 and abs(v.measurements["carrier_offset_hz"]) < 5e3 and v.measurements["preamble_symbols"] == [80]
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED and d.n_ok == 1 and d.integrity_bits > 24 and d.payload == Payload.ENCRYPTED
    assert d.fields["lengths"] == [len(FRAME)] and d.fields["header_types"] == {"singlecast": 1}
    e = d.events[0]
    assert abs(e.t0 - 2e-3) < 60e-6 and abs(e.t1 - e.t0 - (82 + 2 * len(FRAME)) * 40e-6) < 60e-6 and abs(e.fc - fc - off) < 5e3


def test_a_wrong_check_and_a_beam_stop_at_verified():
    """(40 zero octets are preamble to the search: where they end in noise it may see a second delimiter.)"""
    for parts in ([(FRAME[:-1] + [FRAME[-1] ^ 4], 80)], [([0x55, 0x12, 0x34], 16)] * 4, [([0] * 40, 80)], [([0x20] * 32, 80)]):
        v, d, level = _run(_case(parts))
        n = v.measurements["frames"]
        assert v.verified and (n == len(parts) or n >= 1 and not any(parts[0][0])) and not d.ok and d.integrity_bits == 0 and level == Level.VERIFIED


def test_ieee802154_at_this_chip_rate_is_not_taken():
    """Its frames with the clock slowed to 800 kchip/s, the length and check of its own: another chip sequence."""
    for k in range(6):
        c = zigbee.SYNTH.case(np.random.default_rng(k), 25.0)
        v, d, level = _run(Case(c.iq, c.fs * 0.4, 912e6, 1e6))
        assert not v.verified and not d.ok, v.evidence
    c = tx.SYNTH.case(np.random.default_rng(1), 25.0)                             # and the other way about, at 2 Mchip/s
    c = Case(resample_complex(c.iq, 4e6, 3.2e6), 8e6, 2425e6, 2e6)
    assert not registry.verifier("ieee802154_oqpsk").verify(emission(c)).verified


def test_noise():
    for k in range(20):
        x = noise_only(200_000, np.random.default_rng(k))
        v, d, _ = _run(Case(x, 4e6, 912e6, 1e6))
        assert not v.verified and not d.ok and not v.events


def test_an_inverted_spectrum_and_the_transmitter_s_beams():
    c = _case([(FRAME, 80)])
    v, d, level = _run(Case(np.conj(c.iq), c.fs, c.fc_hz, c.bw_hz))
    assert v.measurements["inverted"] and level == Level.CONFIRMED
    t = tx.ZwaveLrSynth()
    t.beams = True
    k = t.case(np.random.default_rng(3), 15.0)
    v, d, level = _run(k)
    assert k.truth["beams"] == 8 and v.measurements["frames"] == 8 + len(k.truth["sent"]) and d.n_ok == len(k.truth["sent"]) and d.fields["beams"] == 8 and level == Level.CONFIRMED


def test_channels():
    assert list(centres_for(V.centre_rule, 912.2e6, 1e6, 30e6)) == [912e6] and list(centres_for(V.centre_rule, 919.9e6, 1e6, 30e6)) == [920e6]
    assert 916e6 not in list(centres_for(V.centre_rule, 916e6, 1e6, 30e6))


def test_nothing_that_names_a_home_or_a_node():
    k = tx.SYNTH.case(np.random.default_rng(4), 25.0)
    v, d, _ = _run(k)
    assert d.ok and set(d.fields) - {"fc_hz"} == {"frames", "beams", "frames_ok", "lengths", "header_types", "flags", "networks", "payloads"}
    assert all(not e.identity for r in (v, d) for e in r.events)
