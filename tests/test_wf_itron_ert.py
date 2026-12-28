"""Itron ERT SCM / SCM+: the checks against rtlamr / rtl_433, the chip-rate measurement, the Manchester validity, the
"one packet is not a confirmation" rule and the legacy defect (a meter's type looked up by (kind, id)).

    python -m pytest -q tests/test_wf_itron_ert.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.bits import bits_to_int
from nacw.core.fec.crc import crc16_ccitt_false, crc16_poly
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import itron_ert as s2
from nacw.stage3_demod.waveforms import itron_ert as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import Case, add_noise, emission
from nacw.synth.waveforms.itron_ert import SYNTH, ert_manchester_chips, ook_chips, scm_packet, scmplus_packet

FS = SYNTH.fs


def _bytes(bits) -> bytes:
    return bits_to_int(bits).to_bytes(len(bits) // 8, "big")


def test_sync_words():
    assert s2.SCM_PREAMBLE == 0x1F2A60
    assert "".join(map(str, s2.SCM_SYNC)) == "111110010101001100000"                    # rtlamr scm.go
    assert "".join(map(str, s2.SCMPLUS_SYNC[:16])) == "0001011010100011"                # rtlamr scmplus.go
    assert bits_to_int(s2.SCMPLUS_SYNC) == 0x16A31E                                      # rtl_433 scmplus.c


def test_scmplus_on_air_crc_matches_rtlamr_and_rtl_433():
    """rtlamr: CRC-16/CCITT init 0xFFFF over bytes 2-15 (CRC included) leaves the residue 0x1D0F; rtl_433:
    crc16(bytes 2-13, poly 0x1021, init 0x0971) equals bytes 14-15. Both hold for the on-air form (CRC ^ 0xFFFF)."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = _bytes(scmplus_packet(int(rng.integers(1, 2 ** 32)), int(rng.integers(0, 256)), int(rng.integers(0, 2 ** 32)),
                                  int(rng.integers(0, 2 ** 16)), xorout=s3.SCMPLUS_XOROUT))
        assert crc16_ccitt_false(p[2:16], 0xFFFF) == 0x1D0F
        assert crc16_ccitt_false(p[2:14], 0x0971) == int.from_bytes(p[14:16], "big")
        r = s3.scmplus_parse(scmplus_packet(5, 0x9C, 7, xorout=s3.SCMPLUS_XOROUT))
        assert r and r["crc_form"] == "genibus"


def test_scmplus_forms_accepted_and_rejected():
    assert s3.scmplus_parse(scmplus_packet(77, 0x9C, 1234))["crc_form"] == "legacy^1D0F"     # f60ea81 scenes
    assert s3.scmplus_parse(scmplus_packet(77, 0x9C, 1234, xorout=0)) is None              # no longer accepted
    bad = scmplus_packet(77, 0x9C, 1234, xorout=s3.SCMPLUS_XOROUT)
    bad[60] ^= 1
    assert s3.scmplus_parse(bad) is None
    assert s3.scmplus_parse(scmplus_packet(0, 0x9C, 1, xorout=s3.SCMPLUS_XOROUT)) is None   # id 0 rejected (rtlamr)


def test_scm_bch_matches_rtl_433_and_fields_match_rtlamr():
    rng = np.random.default_rng(2)
    for _ in range(20):
        eid, typ, cons, tp, te = (int(rng.integers(1, 2 ** 26)), int(rng.integers(0, 16)), int(rng.integers(0, 2 ** 24)),
                                  int(rng.integers(0, 4)), int(rng.integers(0, 4)))
        b = scm_packet(eid, typ, cons, tp, te)
        by = _bytes(b)
        assert crc16_poly(by[2:12], 0x6F63, 0) == 0                                     # rtl_433 ert_scm.c
        assert (((by[2] & 0x06) << 23) | (by[7] << 16) | (by[8] << 8) | by[9]) == eid   # rtl_433 id extraction
        r = s3.scm_parse(b)
        assert r == {"kind": "SCM", "id": eid, "type": typ, "tamper_phy": tp, "tamper_enc": te, "consumption": cons}
        b[40] ^= 1
        assert s3.scm_parse(b) is None


def _train(packets, snr=25.0, seed=0, rate_err=0.0):
    rng = np.random.default_rng(seed)
    buf = np.zeros(int(0.12 * FS), dtype=np.complex64)
    t = 0.005
    for bits in packets:
        x = ook_chips(ert_manchester_chips(bits), s2.ERT_CHIP_RATE * (1 + rate_err), FS)
        n0 = int(t * FS)
        buf[n0: n0 + len(x)] += x
        t += len(x) / FS + 0.015
    return Case(add_noise(buf, FS, 100e3, snr, rng), FS, SYNTH.fc_hz, SYNTH.bw_hz, {}, snr)


def test_legacy_defect_type_is_looked_up_by_kind_and_id():
    """f60ea81 printed the type of the first packet with that id, whatever its kind."""
    pkts = [{"kind": "SCM", "id": 4242, "type": 7}, {"kind": "SCM+", "id": 4242, "type": 0x9C}]
    assert s3.meter_summary(pkts) == "SCM id 4242 (type 7), SCM+ id 4242 (type 0x9C)"
    case = _train([scm_packet(4242, 7, 100), scmplus_packet(4242, 0x9C, 200, xorout=s3.SCMPLUS_XOROUT),
                   scm_packet(4242, 7, 101), scmplus_packet(4242, 0x9C, 201, xorout=s3.SCMPLUS_XOROUT)])
    d = s3.DEMODULATOR.demod(emission(case), None)
    assert d.ok and d.n_ok == 4
    assert "SCM id 4242 (type 7)" in d.evidence and "SCM+ id 4242 (type 0x9C)" in d.evidence


def test_chip_rate_is_measured_per_burst():
    case = _train([scm_packet(99, 3, 5 + i) for i in range(3)], rate_err=0.011)        # 1.1 % high, as seen on air
    v = s2.VERIFIER.verify(emission(case))
    assert v.verified, v.evidence
    assert v.measurements["chip_rate_hz"] == pytest.approx(s2.ERT_CHIP_RATE * 1.011, rel=1e-3)
    d = s3.DEMODULATOR.demod(emission(case), v)
    assert d.ok and not d.weak and d.n_ok == 3 and ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_one_packet_is_never_a_confirmation():
    case = _train([scm_packet(123456, 4, 77)])
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    assert not v.verified                                       # one 21-bit sync is not enough for the bound
    d = s3.DEMODULATOR.demod(em, None)
    assert d.ok and d.weak and d.n_ok == 1 and d.integrity_bits < 24
    assert ladder(0.5, s2.VERIFIER.result(-10.0), d)[0] == Level.VERIFIED


def test_copies_of_one_packet_are_one_check():
    """Six times one reading: one check, verified. A second reading among them: two, confirmed."""
    for pkts, level in (([scm_packet(99, 3, 5)] * 6, Level.VERIFIED), ([scm_packet(99, 3, 5)] * 3 + [scm_packet(99, 3, 6)] * 3, Level.CONFIRMED)):
        case = _train(pkts)
        v = s2.VERIFIER.verify(emission(case))
        d = s3.DEMODULATOR.demod(emission(case), v if v.verified else None)
        assert d.n_ok == 6 and d.ok and ladder(0.5, v, d)[0] == level, d.evidence


def test_constant_envelope_bursts_are_not_manchester():
    """FSK bursts carrying the SCM preamble pattern in their bits: the envelope chips are equal, so nothing is
    Manchester-valid and nothing verifies."""
    rng = np.random.default_rng(4)
    buf = np.zeros(int(0.12 * FS), dtype=np.complex64)
    for k in range(5):
        chips = ert_manchester_chips(scm_packet(99, 3, k)).astype(np.float64) * 2 - 1
        x = sm.cpm(chips, s2.ERT_CHIP_RATE, FS, 1.0)
        n0 = int((0.005 + 0.02 * k) * FS)
        buf[n0: n0 + len(x)] += x[: len(buf) - n0]
    case = Case(add_noise(buf, FS, 100e3, 25.0, rng), FS, SYNTH.fc_hz, SYNTH.bw_hz, {}, 25.0)
    v = s2.VERIFIER.verify(emission(case))
    assert not v.verified and v.measurements["packets"] == 0


def test_inverted_polarity_is_found():
    """Bits as the second chip high (the other Manchester convention) are found as inverted hits and still decode."""
    packets = [1 - scm_packet(555, 2, k) for k in range(3)]
    case = _train(packets, seed=5)
    v = s2.VERIFIER.verify(emission(case))
    assert v.verified and all(h["inv"] for h in v.handoff["hits"])
    d = s3.DEMODULATOR.demod(emission(case), v)
    assert d.ok and {p["id"] for p in d.fields["packets"]} == {555} and all(p["inverted"] for p in d.fields["packets"])


def test_bound_tiers():
    hits = [{"n_err": 0}] * 3
    pf, tier = s2.log10_pfa_hits(hits, 1000, 1000)
    lam = 2 * 1000 * (2 ** -21 + 2 ** -24)
    assert tier == 0 and pf == pytest.approx(3 * np.log10(lam) - np.log10(6) + np.log10(3), abs=1e-9)
    assert s2.log10_pfa_hits([], 1000, 1000) == (0.0, -1)
