"""EPC Gen2 reader: the checks against published values, what each command is worth, look-alikes that lack a check, and what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import gen2
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import uhf_rfid_gen2_reader_900 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "uhf_rfid_gen2_reader_900"
V, D = registry.verifier(WID), registry.demodulator(WID)


def _case(cmds, tari=12.5, one=22.5, tr=60.0, snr=25.0, delimiter=12.5):
    """Commands [(bits, long preamble)] keyed into a carrier, 300 us apart."""
    segs = [(300.0, 1.0)]
    for bits, full in cmds:
        segs.append((delimiter, 0.0))
        for w in [tari, tari + one] + [tr] * full + [one if b == "1" else tari for b in bits]:
            segs += [(w - 5.0, 1.0), (5.0, 0.0)]
        segs.append((300.0, 1.0))
    x = np.concatenate([np.full(int(round(4 * t)), a) for t, a in segs]).astype(np.complex64)
    return Case(add_noise(x, 4e6, 500e3, snr, np.random.default_rng(2)), 4e6, 915.25e6, 500e3)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_checks():
    bits = "".join(format(b, "08b") for b in b"123456789")
    assert int(sy.divide(bits, 0x1021, 16, 0xFFFF), 2) ^ 0xFFFF == 0xD64E          # CRC-16/GENIBUS, the check of ISO/IEC 13239 as Gen2 sends it
    assert int(sy.divide(bits, 0x09, 5, 0x09), 2) == 0x00                          # CRC-5/EPC-C1G2
    assert gen2.crc16_ok([int(b) for b in sy.with_crc16(bits)]) and gen2.crc5_ok([int(b) for b in sy.with_crc5(bits)])
    for word in ([0] * 22, [1] * 22, [0] * 40, [1] * 40):
        c = gen2.command(word, True) or gen2.command(word, False)
        assert c is None or not c["ok"]                                            # no constant word is a command with a check that holds


def test_a_query_verifies_and_two_long_commands_confirm():
    rng = np.random.default_rng(1)
    q = sy.query(rng, 1, 2, 1, 3)
    rn = [sy.with_crc16("11000001" + "".join(map(str, rng.integers(0, 2, 16)))) for _ in range(2)]
    v, d, level = _run(_case([(q, True)] * 4))
    assert v.verified and level == Level.VERIFIED and d.integrity_bits == 5 and d.fields["session"] == ["S1"] and d.fields["encoding"] == ["Miller-4"] and d.fields["q"] == [3]
    assert abs(d.fields["link_frequency_khz"] - 64 / 3 / 60.0 * 1e3) < 5
    v, d, level = _run(_case([(q, True), (rn[0], False)]))
    assert level == Level.VERIFIED and d.integrity_bits == 21
    v, d, level = _run(_case([(q, True), (rn[0], False), (rn[1], False)]))
    assert level == Level.CONFIRMED and d.payload == Payload.CLEAR and d.fields["commands"] == {"Query": 1, "Req_RN": 2}


@pytest.mark.parametrize("what", ["wrong check", "no check", "another delimiter", "carrier"])
def test_what_does_not_verify(what):
    q = sy.query(np.random.default_rng(1), 1, 2, 1, 3)
    cmds = {"wrong check": [(q[:-1] + str(1 - int(q[-1])), True)] * 5, "no check": [("0001", False), ("01" + "1011" * 4, False)] * 5, "another delimiter": [(q, True)] * 5, "carrier": []}[what]
    v, d, level = _run(_case(cmds or [("", False)], delimiter=20.0 if what == "another delimiter" else 12.5))
    assert not v.verified and not d.ok and level < Level.VERIFIED


def test_nothing_that_names_a_tag():
    k = registry.synth(WID).case(np.random.default_rng(4), 25.0)
    d = D.demod(emission(k), None)
    assert d.ok and set(d.fields) - {"fc_hz"} == {"commands", "commands_checked", "tari_us", "link_frequency_khz", "encoding", "session", "target", "q"}
