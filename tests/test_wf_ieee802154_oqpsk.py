"""IEEE 802.15.4 O-QPSK: the chip tables against an independent implementation, the FCS against published values,
the MAC security header, and the ladder (phase 6B round 2, the joint form: one CRC-16 frame confirms with the
preamble + SFD the verifier located it by; it stayed VERIFIED at 16 bits net of the frames tried).

Golden vectors:
  * gr-ieee802-15-4 lib/packet_sink.cc (commit a210b11) CHIP_MAPPING: the 16 symbols as 32 FM-demodulated (MSK-view)
    chips, first chip in bit 31, compared on the bits it compares itself (mask 0x7FFFFFFE);
  * CRC-16/KERMIT check value 0x2189 for "123456789" (CRC RevEng catalogue);
  * the FCS example of IEEE 802.15.4 (7.2.1.9 in the 2006 edition; quoted from memory, the document was not
    re-opened here): imm-ACK MHR bits 0100 0000 0000 0000 0101 0110 (= bytes 02 00 6A) -> FCS bits
    0010 0111 1001 1110 (first bit sent first) = 0x79E4; crc16_kermit reproduces it exactly;
  * symbol 0's chips 11011001110000110101001000101110 (IEEE 802.15.4-2020 table 12-1; catalog record).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec.crc import crc16_kermit
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import ieee802154_oqpsk as s2
from nacw.stage3_demod.waveforms import ieee802154_oqpsk as s3
from nacw.synth.waveforms._base import add_noise, place
from nacw.synth.waveforms.ieee802154_oqpsk import (SYNTH, oqpsk_chips_waveform, zigbee_ack_bytes, zigbee_chips,
                                                   zigbee_frame_bytes, zigbee_ppdu_symbols, zigbee_secured_frame_bytes)

FS = 8e6
GR_CHIP_MAPPING = [1618456172, 1309113062, 1826650030, 1724778362, 778887287, 2061946375, 2007919840, 125494990,
                   529027475, 838370585, 320833617, 422705285, 1368596360, 85537272, 139563807, 2021988657]


def test_chip_table_and_msk_table_match_the_standard_and_gr_ieee802_15_4():
    assert "".join(map(str, s2.ZB_CHIPS[0])) == "11011001110000110101001000101110"
    T = s2.zb_diff_table()
    for s in range(16):
        v = int("".join(map(str, T[s])), 2)
        assert (v ^ GR_CHIP_MAPPING[s]) & 0x7FFFFFFE == 0, s
    assert s3.ZB_DIFF is T and s3.oqpsk_chips_waveform is s2.oqpsk_chips_waveform      # legacy names re-exported


def test_sync_template_is_preamble_and_sfd():
    T = s2.zb_diff_table()
    expect = np.concatenate([T[s] for s in s2.ZB_PRE_SFD_SYMBOLS])[1:]
    diff = np.flatnonzero(expect != s2.SYNC_TEMPLATE)
    assert len(s2.SYNC_TEMPLATE) == 319 and all((i + 1) % 32 == 0 for i in diff)     # only symbol-boundary chips differ


def test_fcs_golden_values():
    assert crc16_kermit(b"123456789") == 0x2189
    assert crc16_kermit(bytes([0x02, 0x00, 0x6A])) == 0x79E4
    assert zigbee_ack_bytes(0x6A) == bytes([0x02, 0x00, 0x6A, 0xE4, 0x79])


@pytest.mark.parametrize("level", range(8))
@pytest.mark.parametrize("kim", range(4))
def test_aux_security_header_parse(level, kim):
    psdu = zigbee_secured_frame_bytes(b"\x11" * 12, 7, 0x1A2B, 0x0000, 0x0042, level, kim, 0x01020304, 5)
    fr = s3.parse_mac(psdu)
    assert fr["type"] == "data" and fr["pan"] == "1A2B" and fr["dst"] == "0000" and fr["src"] == "0042" and fr["seq"] == 7
    sec = fr["security"]
    assert sec["enabled"] and sec["level"] == level and sec["key_id_mode"] == kim and sec["frame_counter"] == 0x01020304
    assert sec["level_name"] == s3.SEC_LEVELS[level] and (kim == 0 or sec["key_index"] == 5)
    clear = s3.parse_mac(zigbee_frame_bytes(b"\x00" * 4, 1, 0x1A2B, 1, 2))
    assert clear["security"] == {"enabled": False} and clear["pan"] == "1A2B"


def _burst(psdus, snr=25.0, seed=0, conj=False):
    rng = np.random.default_rng(seed)
    buf = np.zeros(int(0.02 * FS), dtype=np.complex64)
    t = 0.001
    for p in psdus:
        x = oqpsk_chips_waveform(FS, zigbee_chips(zigbee_ppdu_symbols(p)))
        place(buf, x, FS, t)
        t += len(x) / FS + 0.0015
    y = add_noise(buf, FS, 2e6, snr, rng)
    return np.conj(y) if conj else y


def _run(y):
    v = s2.VERIFIER.verify_iq(y, FS, 2425e6)
    v.handoff.update(fc_hz=2425e6, fs_hz=FS)
    return v, s3.DEMODULATOR.demod_iq(y, FS, 2425e6, v)


def test_payload_state_from_the_security_header():
    enc = [zigbee_secured_frame_bytes(b"\xA5" * 20, k, 0xBEEF, 0, 9, 5, 1, 100 + k, 1, b"\x01\x02\x03\x04") for k in range(2)]
    v, d = _run(_burst(enc))
    assert d.payload == Payload.ENCRYPTED and "level 5 (ENC-MIC-32)" in d.encryption and "key id mode 1" in d.encryption
    mic = [zigbee_secured_frame_bytes(b"\xA5" * 20, k, 0xBEEF, 0, 9, 2, 1, 100 + k, 1) for k in range(2)]
    v, d = _run(_burst(mic))
    assert d.payload == Payload.CLEAR and "MIC-64" in d.encryption and "not encrypted" in d.encryption
    v, d = _run(_burst([zigbee_frame_bytes(b"\x10" * 9, k, 0xBEEF, 0, 9) for k in range(2)]))
    assert d.payload == Payload.CLEAR and "Security Enabled = 0" in d.encryption and d.depth == "D4"


def _joint(d, k: int) -> float:
    """The joint form of k located frames (stage3_demod.base.joint_from): k (16 - log2 p) - log2 C(N, k), p the hit's
    preamble + SFD term, N the verifier's windows."""
    n = d.search["windows"]
    return k * (16.0 - s2.HIT_LOG10_P / math.log10(2)) - (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)


def test_one_crc16_frame_confirms_with_its_preamble_and_sfd():
    one = [zigbee_frame_bytes(b"\x33" * 10, 1, 0x1234, 0, 5)]
    v, d = _run(_burst(one))
    assert v.verified and d.ok and d.n_ok == 1 and d.search["windows"] == v.search["n"]
    assert d.integrity_bits == pytest.approx(_joint(d, 1)) and d.integrity_bits >= 24
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED
    v, d = _run(_burst(one + [zigbee_frame_bytes(b"\x44" * 10, 2, 0x1234, 0, 5)]))
    assert d.n_ok == 2 and d.n_tried == 2 and d.integrity_bits == pytest.approx(_joint(d, 2))
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_every_hit_is_tried():
    """A corrupted FCS frame is tried and fails (its window is one of the N the bits are net of). A run of 8 identical
    symbols s <= 7 is the preamble shifted by 4 s chips (symbols 1-7 are rotations of symbol 0), so a repetitive
    payload can add a hit: it is tried too."""
    rng = np.random.default_rng(6)
    good = zigbee_frame_bytes(bytes(rng.integers(0, 256, 8).tolist()), 3, 0x0F0F, 0, 5)
    bad = bytearray(zigbee_frame_bytes(bytes(rng.integers(0, 256, 8).tolist()), 4, 0x0F0F, 0, 5))
    bad[-1] ^= 0x10
    v, d = _run(_burst([good, bytes(bad), good]))
    assert d.n_tried == 3 and d.n_ok == 2 and abs(d.integrity_bits - _joint(d, 2)) < 1e-9
    rep = zigbee_frame_bytes(b"\x66" * 8, 4, 0x0F0F, 0, 5)
    v, d = _run(_burst([good, rep, good]))
    assert d.n_ok == 3 and d.n_tried == v.measurements["frames"] >= 3
    assert abs(d.integrity_bits - _joint(d, 3)) < 1e-6


def test_spectrum_inversion_and_carrier_offset():
    psdus = [zigbee_frame_bytes(b"\x01" * 6, k, 0xCAFE, 0, 7) for k in range(3)]
    y = _burst(psdus, conj=True)
    y = (y * np.exp(2j * np.pi * 80e3 * np.arange(len(y)) / FS)).astype(np.complex64)
    v, d = _run(y)
    assert v.verified and v.measurements["inverted"] is True and abs(v.measurements["carrier_offset_hz"] - 80e3) < 10e3
    assert d.n_ok == 3 and d.fields["pans"] == ["CAFE"]


def test_synth_round_trip():
    case = SYNTH.case(np.random.default_rng(3), 15.0)
    v, d = _run(case.iq)
    assert SYNTH.check(case.truth, d)
