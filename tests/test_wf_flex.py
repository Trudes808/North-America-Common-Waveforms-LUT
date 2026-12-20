"""FLEX: the frame information word read on air, the codeword / block layouts of multimon-ng, and the ladder
(one FIW is VERIFIED, block 0 confirms).

Golden vectors:
  * the two FIWs received on 2026-11-10 18:50:37 UTC at 929.616 and 931.062 MHz (lut_sweep_2026-11-10 paging
    capture), as the 32 bits read in the sync polarity: both decode to cycle 12 (= minute 50 / 4) frame 93 with the
    nibble checksum 0xF only in multimon-ng's convention (data bits = complement of the sync bits, LSB first);
  * the three BIWs of that capture (00040B, 000807, 000C03: address field at word 1, vector field at word 1 / 2 / 3);
  * multimon-ng bch.c (4b396ad): a FLEX word is valid when its syndromes S1, S3 over GF(2^5) (x^5 + x^2 + 1) are 0
    with bit b of the 31-bit word at alpha^(30 - b); gen_flex.c puts even parity in bit 31;
  * multimon-ng demod_flex.c read_data: data bit c of a phase goes to word ((c >> 5) & ~7) | (c & 7), shifted in at
    the top (so it ends as bit (c >> 3) & 31).
"""
from __future__ import annotations


import numpy as np

from nacw.core.fec.bch import bch3121_check
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import flex as s2
from nacw.stage3_demod.waveforms import flex as s3
from nacw.synth.waveforms._base import add_noise
from nacw.synth.waveforms.flex import (SYNTH, flex_address_info, flex_biw_info, flex_fiw_info, flex_frame_levels,
                                       flex_phase_words, flex_waveform, flex_word)

FS = 76800.0
AIR_FIW_SYNC_POLARITY = {"929.616": ("10111100010001011000011001110101", 60), "931.062": ("01111100010001011111101011101011", 0)}


def _bits(s: str) -> np.ndarray:
    return np.array([int(c) for c in s], dtype=np.uint8)


def _multimon_word(arrival_bits: np.ndarray) -> int:
    return int(sum(int(b) << i for i, b in enumerate(arrival_bits)))


def _multimon_valid(w: int) -> bool:
    exp = [0] * 62
    v = 1
    for i in range(31):
        exp[i] = exp[i + 31] = v
        v = (v << 1) ^ (0x25 if v & 0x10 else 0)
    s1 = s3 = 0
    for b in range(31):
        if (w >> b) & 1:
            s1 ^= exp[(30 - b) % 31]
            s3 ^= exp[(3 * (30 - b)) % 31]
    return s1 == 0 and s3 == 0 and ((w >> 31) & 1) == bin(w & 0x7FFFFFFF).count("1") % 2


def test_on_air_fiw_decodes_in_the_multimon_convention():
    for _, (s, fix3) in AIR_FIW_SYNC_POLARITY.items():
        data = 1 - _bits(s)                                   # data bits are the complement of the sync bits
        cw, info = s3.flex_words(data[None, :])
        v = int(info[0])
        assert bch3121_check(int(cw[0])) and _multimon_valid(_multimon_word(data))
        assert s3.flex_checksum_ok(v)
        assert ((v >> 4) & 0xF, (v >> 8) & 0x7F, (v >> 15) & 0x3F) == (12, 93, fix3)
        assert flex_word(flex_fiw_info(12, 93, fix3)).tolist() == data.tolist()      # the encoder reproduces the air


def test_legacy_fiw_convention_was_wrong():
    """The old decoder read the FIW in the sync polarity, MSB first: BCH passes (the all-ones word is a codeword),
    the fields are garbage and the checksum fails on both stations."""
    for _, (s, _) in AIR_FIW_SYNC_POLARITY.items():
        cw = int(s, 2)
        w = cw >> 11
        assert bch3121_check(cw)
        assert ((sum((w >> sh) & 0xF for sh in (0, 4, 8, 12, 16)) + ((w >> 20) & 1)) & 0xF) != 0xF
        assert ((w >> 4) & 0xF, (w >> 8) & 0x7F) == (11, 8)


def test_word_layout_matches_multimon_bch_and_parity():
    rng = np.random.default_rng(1)
    for v in [0, 0x1FFFFF, 0x00040B] + [int(x) for x in rng.integers(0, 1 << 21, 200)]:
        b = flex_word(v)
        w = _multimon_word(b)
        assert _multimon_valid(w) and (w & 0x1FFFFF) == v
        assert not _multimon_valid(w ^ (1 << int(rng.integers(0, 31))))


def test_biw_and_address_layouts():
    assert [flex_biw_info(1, vo) for vo in (1, 2, 3)] == [0x00040B, 0x000807, 0x000C03]      # seen on air
    for vo in (1, 2, 3, 40):
        v = flex_biw_info(1, vo)
        assert s3.flex_checksum_ok(v) and ((v >> 8) & 3) + 1 == 1 and (v >> 10) & 0x3F == vo
    assert flex_address_info(1798820) == 1798820 + 0x8000


def test_block_interleave_matches_multimon_read_data():
    rng = np.random.default_rng(2)
    words = {"A": flex_phase_words(rng, [123456, 654321])}
    _, data = flex_frame_levels(0x870C, 3, 17, words, n_blocks=2)
    bits = (data[40:] > 0).astype(np.uint8)                  # after the 40 symbols of Sync 2
    buf = [0] * 16
    for c, bit in enumerate(bits):
        idx = ((c >> 5) & 0xFFF8) | (c & 7)
        buf[idx] = (buf[idx] >> 1) | (int(bit) << 31)
    assert buf == [_multimon_word(flex_word(v)) for v in words["A"][:16]]


def _clean_frame(code: int, caps_by_phase: dict, n_blocks: int = 2, data_override=None, snr: float = 30.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    _, R, _ = s2.FLEX_MODES[code]
    pw = {p: flex_phase_words(rng, c) for p, c in caps_by_phase.items()}
    head, data = flex_frame_levels(code, 4, 55, pw, n_blocks)
    if data_override is not None:
        data = data_override(data)
    x = flex_waveform(FS, [(rng.choice([-3.0, 3.0], 200), float(R)), (head, 1600.0), (data, float(R))])
    return add_noise(np.concatenate([x, np.zeros(400, np.complex64)]), FS, 20e3, snr, rng)


def test_3200_4level_all_phases_and_capcodes():
    caps = {"A": [1001, 2002], "B": [3003], "C": [4004, 5005, 6006], "D": [7007]}
    y = _clean_frame(0xDEA0, caps)
    v = s2.VERIFIER.verify_iq(y, FS, 0.0)
    assert v.verified and v.measurements["mode"] == "3200/4" and v.measurements["data_rate_bps"] == 6400
    v.handoff.update(fc_hz=0.0, fs_hz=FS)
    d = s3.DEMODULATOR.demod_iq(y, FS, 0.0, v)
    f = d.fields["frames"][0]
    assert d.ok and f["fiw_ok"] and (f["cycle"], f["frame"]) == (4, 55)
    assert sorted(d.fields["capcodes"]) == sorted(c for cc in caps.values() for c in cc)
    assert {p: f["phases"][p]["capcodes"] for p in "ABCD"} == caps
    assert d.payload == Payload.UNKNOWN and "not retained" in d.encryption
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_one_fiw_alone_is_verified_not_confirmed():
    """Block data replaced by a constant level (all-0 words, excluded): only the FIW's 15 bits remain. They stay below
    the joint form's floor (stage3_demod.base.JOINT_MIN_CHECK_BITS = 16), so the frame's Sync-1 term is not credited:
    the FIW counts alone, 15 bits net of the one word tried, VERIFIED (round 2 credited the sync and confirmed)."""
    y = _clean_frame(0x870C, {"A": [42]}, data_override=lambda d: np.concatenate([d[:40], np.full(len(d) - 40, -3.0)]))
    v = s2.VERIFIER.verify_iq(y, FS, 0.0)
    v.handoff.update(fc_hz=0.0, fs_hz=FS)
    d = s3.DEMODULATOR.demod_iq(y, FS, 0.0, v)
    assert d.ok and d.n_tried == 1 and d.n_ok == 1 and d.search["windows"] > 1
    assert d.events[0].log10_p == s2.HIT_LOG10_P and abs(d.integrity_bits - 15.0) < 1e-9
    assert d.fields["frames"][0]["constant_words"] == 8 and d.fields["frames"][0]["blocks"] == 1
    assert ladder(0.5, v, d)[0] == Level.VERIFIED


def test_sync_tail_and_polarity_reported():
    case = SYNTH.case(np.random.default_rng(4), 20.0)
    v = s2.VERIFIER.verify_iq(case.iq, case.fs, 0.0)
    assert v.verified and v.measurements["sync1_tail"] == "5939" and v.measurements["inverted"] is True
    d = s3.decode_flex(np.conj(case.iq), case.fs)          # spectrum inversion: the other polarity, same fields
    assert SYNTH.check(case.truth, d) and d.fields["frames"][0]["inverted"] is False


def test_bound_counts_mode_codes_and_polarities():
    assert s2.SYNC_BANK.shape == (10, 64)
    from nacw.stage2_verify.base import log10_pattern_pfa
    assert log10_pattern_pfa(64, s2.SYNC_MAX_ERR, 12_000, 1, 10) < -6
    assert log10_pattern_pfa(64, s2.SYNC_MAX_ERR, 12_000 * 1000, 1, 10) > -4    # a 1000 s record: one sync is not enough
