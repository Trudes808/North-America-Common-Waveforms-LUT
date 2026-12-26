"""Gridstream: the check against a published reference value and long division, what one and more frames are worth, constant words, other 8N1 senders, and what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import gridstream as gs
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage3_demod.waveforms.landis_gyr_gridstream_900 import check_bits
from nacw.synth.waveforms import landis_gyr_gridstream_900 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "landis_gyr_gridstream_900"
V, D = registry.verifier(WID), registry.demodulator(WID)


def _wave(text, rate=9600.0, fs=400e3):
    a = np.array([1.0 if c == "1" else -1.0 for c in text])
    return np.exp(1j * np.pi * np.interp(np.arange(int(len(a) * fs / rate)) * rate / fs, np.arange(len(a) + 1), np.concatenate([[0], np.cumsum(a)])))


def _case(texts, snr=20.0, rate=9600.0):
    x = np.concatenate([np.zeros(4000)] + [np.concatenate([_wave(t, rate), np.zeros(4000)]) for t in texts]).astype(np.complex64)
    return Case(add_noise(x, 400e3, 50e3, snr, np.random.default_rng(1)), 400e3, 915.5e6, 50e3)


def _text(body: bytes) -> str:
    return "10" * 20 + "0000000001" + "11111111111" + "".join("0" + format(b, "08b")[::-1] + "1" for b in body)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_check():
    m = b"123456789"
    assert sy.crc_by_division(m, 0xFFFF) == 0x29B1                    # CRC-16/IBM-3740, the published check value
    for s in (0xFFFF, 0x0001, 0x5FD6):
        assert gs.start_value(m + sy.crc_by_division(m, s).to_bytes(2, "big")) == s


@pytest.mark.parametrize("rate", list(sy.RATES))
def test_one_frame_verifies_and_more_confirm(rate):
    rng = np.random.default_rng(5)
    a, b, c = (sy.frame_text("addressed", 0x1234, rng, 40) for _ in range(3))
    v, d, level = _run(_case([a], rate=sy.RATES[rate]))
    assert v.verified and not d.ok and d.integrity_bits == 0 and level == Level.VERIFIED
    v, d, level = _run(_case([a, a], rate=sy.RATES[rate]))               # the same frame again adds nothing
    assert v.verified and not d.ok and level == Level.VERIFIED
    v, d, level = _run(_case([a, b], rate=sy.RATES[rate]))
    assert d.integrity_bits == 16 and level == Level.VERIFIED             # under the ladder's floor for confirmed
    v, d, level = _run(_case([a, b, c], rate=sy.RATES[rate]))
    assert d.ok and d.integrity_bits == 32 and level == Level.CONFIRMED and d.payload == Payload.UNKNOWN and list(d.fields["rates"]) == [rate]
    two = _run(_case([sy.frame_text("addressed", 0x142A, rng, 40) for _ in range(2)], rate=sy.RATES[rate]))
    assert two[1].integrity_bits == 28 and two[2] == Level.CONFIRMED
    published = _run(_case([sy.frame_text("addressed", 0x142A, rng, 40)], rate=sy.RATES[rate]))
    assert published[1].fields["frames_ok"] == 1 and published[1].integrity_bits == 12 and published[2] == Level.VERIFIED


def test_check_bits():
    assert check_bits([]) == (0.0, 0) and check_bits([7]) == (0.0, 1) and check_bits([7, 7]) == (16.0, 2) and check_bits([0x142A]) == (12.0, 1)
    assert check_bits([7, 8, 9])[0] == 0 and check_bits([7, 7, 9])[0] < 16       # which two of three agree is a choice


@pytest.mark.parametrize("octet", [0x00, 0xFF, 0x55])
def test_a_constant_word_is_no_frame(octet):
    body = bytes([0x2A, 0xD5, 0, 30]) + bytes([octet]) * 30
    v, d, level = _run(_case([_text(body), _text(body + bytes([octet]) * 3)]))
    assert not v.verified and not d.ok and level < Level.VERIFIED


def test_other_senders_of_characters_do_not_verify():
    rng = np.random.default_rng(8)
    rnd = lambda n: bytes(int(x) for x in rng.integers(0, 256, n))  # noqa: E731
    texts = {"another subtype": bytes([0x2A, 0x99, 0, 30]) + rnd(30), "a length past the end": bytes([0x2A, 0xD5, 0, 60]) + rnd(30)}
    for what, body in texts.items():
        v, d, _ = _run(_case([_text(body)] * 2))
        assert not v.verified and not d.ok, what


def test_encrypted_frames_and_nothing_that_names_a_device():
    rng = np.random.default_rng(11)
    texts = [sy.frame_text(k, 0x4321, rng, 40) for k in ("addressed", "broadcast", "addressed", "encrypted")]
    v, d, level = _run(_case(texts))
    assert level == Level.CONFIRMED and d.payload == Payload.ENCRYPTED and d.fields["encrypted_frames"] == 1 and d.fields["networks"] == 1
    assert set(d.fields) - {"fc_hz"} == {"frames", "frames_ok", "rates", "frame_kinds", "frame_octets", "networks", "encrypted_frames"}
    assert "4321" not in (d.evidence + v.evidence).lower() and str(0x4321) not in str(d.fields)


def test_a_cut_without_a_quiet_part_and_a_frame_alone_in_its_box():
    rng = np.random.default_rng(3)
    x = np.concatenate([_wave(sy.frame_text("addressed", 0x142A, rng, 40)) for _ in range(3)]).astype(np.complex64)
    v, d, level = _run(Case(add_noise(x, 400e3, 50e3, 20.0, rng), 400e3, 915.5e6, 50e3))
    assert d.fields["frames_ok"] == 3 and level == Level.CONFIRMED
