"""Enhanced ShockBurst: the check against a published reference value, what one and more frames are worth, contents that depend on each other, constant words, senders with the same control field and another
check, Bluetooth of the same modulation, two links side by side, the entry point for formats that ride on it, and what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import esb
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import nordic_esb_2g4_gfsk as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "nordic_esb_2g4_gfsk"
V, D = registry.verifier(WID), registry.demodulator(WID)
FS, FC = 8e6, 2417e6
ADDRESS = bytes([0x31, 0x9C, 0x07, 0xE2, 0x5B])


def _case(texts, rate="2M", snr=25.0, gap=0.4e-3, lead=10e-6, seed=1):
    x = np.concatenate([np.zeros(3000)] + [np.concatenate([sy.burst(t, rate, FS, lead), np.zeros(int(gap * FS))]) for t in texts]).astype(np.complex64)
    return Case(add_noise(x, FS, 2e6, snr, np.random.default_rng(seed)), FS, FC, 2e6)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def _payloads(n, size, seed=0):
    rng = np.random.default_rng(seed)
    return [bytes(int(x) for x in rng.integers(0, 256, size)) for _ in range(n)]


def test_the_check():
    assert sy.check(sy.octets(b"123456789"), 16) == format(0x29B1, "016b")            # CRC-16/IBM-3740 (0x1021 from 0xFFFF), the published check value
    assert sy.check(sy.octets(b"123456789"), 8) == format(0xFB, "08b")                # CRC-8 0x07 from 0xFF (CRC-8/ROHC without reflection)


@pytest.mark.parametrize("rate", list(sy.RATES))
def test_frames_confirm_together(rate):
    p = _payloads(6, 10)
    v, d, level = _run(_case([sy.frame_text(ADDRESS, x, i % 4) for i, x in enumerate(p)], rate))
    assert level == Level.CONFIRMED and d.fields["frames"] == 6 and d.fields["devices"] == 1 and list(d.fields["rates"]) == [rate] and d.fields["payload_octets"] == {10: 6}
    v, d, level = _run(_case([sy.frame_text(ADDRESS, p[0], 1)] * 6, rate))              # one frame six times is one frame
    assert level < Level.CONFIRMED and d.integrity_bits < 16


def test_contents_that_depend_on_each_other_count_once():
    """The check is linear: of the contents 0, a, b and a ^ b the fourth passes when the others do."""
    f = lambda pid: esb.Frame("2M", 0, 0, 0, "ESB", 16, 5, 4, pid, False, b"k", np.packbits([int(c) for c in sy.frame_text(ADDRESS, b"abcd", pid)[8:]]).tobytes())  # noqa: E731
    assert [esb.independent([f(p) for p in range(n)]) for n in (1, 2, 3, 4)] == [1, 2, 3, 3]
    assert esb.log2_chance(3, 16, 1000, 3) == pytest.approx(np.log2(1000) - 48)
    assert esb.log2_chance(3, 16, 1000, 10) == pytest.approx(np.log2(1000) - 48 + np.log2(36))


@pytest.mark.parametrize("octet", [0x00, 0xFF, 0x55, 0xAA])
def test_constant_words(octet):
    """A run of zeros or ones after a preamble is no frame; an address of 01 or 10 has no beginning a receiver could know."""
    text = ("01010101" if octet < 0x80 else "10101010") + sy.octets(bytes([octet]) * 20)
    v, d, level = _run(_case([text] * 6))
    assert not v.verified and not d.ok and level < Level.VERIFIED


def test_the_same_control_field_with_another_start_value_does_not_verify():
    """Three senders of the stored recordings (docs/dev/reports, wave 3H, class D): preamble, control field and polynomial as here, the check from another start value."""
    texts = []
    for i, p in enumerate(_payloads(12, 7)):
        t = sy.frame_text(ADDRESS, p, i % 4)
        body = t[8:-16]
        v = int(body + "0" * 16, 2) ^ (0x1D0F << len(body))
        while v.bit_length() > 16:
            v ^= 0x11021 << (v.bit_length() - 17)
        texts.append(t[:8] + body + format(v, "016b"))
    v, d, _ = _run(_case(texts))
    assert not v.verified and not d.ok


def test_a_link_and_its_acknowledgements_and_a_second_link():
    p = _payloads(10, 10)
    other = bytes([0xC4, 0x11, 0x80, 0x3E])
    texts = [t for i, x in enumerate(p) for t in (sy.frame_text(ADDRESS, x, i % 4), sy.frame_text(ADDRESS, b"", i % 4), sy.frame_text(other, x[:7], i % 4, no_ack=True))]
    v, d, level = _run(_case(texts, gap=0.15e-3))
    f = d.fields
    assert level == Level.CONFIRMED and f["devices"] == 2 and f["acknowledgements"] == 10 and f["no_ack_frames"] == 10 and f["packet_ids"] == 4 and f["payload_octets"] == {0: 10, 7: 10, 10: 10}
    assert d.payload == Payload.UNKNOWN


def test_the_entry_point_for_formats_that_ride_on_the_frames():
    p = _payloads(5, 12)
    c = _case([sy.frame_text(ADDRESS, x, i % 4) for i, x in enumerate(p)], "1M")
    rows = esb.read([c.iq], [len(c.iq)], c.fs)
    assert [f.payload() for f in rows[0]] == p and {f.device for f in rows[0]} == {0} and [f.pid for f in rows[0]] == [0, 1, 2, 3, 0] and all(f.layout == "ESB" and f.length == 12 for f in rows[0])
    c = _case([sy.frame_text(ADDRESS, x, enhanced=False) for x in p], "1M")
    assert [f.payload() for f in esb.read([c.iq], [len(c.iq)], c.fs)[0]] == [ADDRESS + x for x in p]


def test_nothing_that_names_a_device_or_what_it_sends():
    p = [b"pass" + bytes([i]) * 4 for i in range(65, 72)]
    v, d, level = _run(_case([sy.frame_text(ADDRESS, x, i % 4) for i, x in enumerate(p)]))
    assert level == Level.CONFIRMED
    assert set(d.fields) - {"fc_hz"} <= set(D.open_fields)
    said = repr((v.evidence, v.measurements, d.evidence, d.fields, d.encryption)).lower()
    for secret in [ADDRESS.hex(), str(list(ADDRESS)), str(ADDRESS), str(int.from_bytes(ADDRESS, "big"))] + [x.hex() for x in p] + ["pass"]:
        assert secret.lower() not in said
    assert "word" not in repr(d.events) and ADDRESS.hex() not in repr([e.stats for e in d.events])


@pytest.mark.parametrize("source", ["bluetooth_le_data", "bluetooth_le", "bluetooth_classic"])
def test_bluetooth_and_esb_do_not_take_each_other(source):
    from tests._stages import foreign_case
    for target, src in ((WID, source), (source, WID)):
        for k in range(3):
            c = foreign_case(target, src, np.random.default_rng(k), 25.0)
            assert not registry.verifier(target).verify(emission(c)).verified, (target, src, k)


def test_shockburst_frames_are_not_split_by_those_that_also_read_as_enhanced():
    """Behind a frame that passes, a zero passes too: with a payload that looks like a length field a few ShockBurst frames read as Enhanced ShockBurst one bit longer."""
    p = [bytes([0x1C if k % 4 == 0 else k]) + x for k, x in enumerate(_payloads(16, 7))]
    v, d, level = _run(_case([sy.frame_text(ADDRESS[:3], x, enhanced=False) + "0" for x in p], "1M"))
    assert level == Level.CONFIRMED and d.fields["devices"] == 1 and d.fields["shockburst_frames"] >= 14
