"""DECT: the R-CRC against gr-dect2's table-driven form, the S-field words, the slot-grid timing, "one S-field does
not verify", "one A-field does not confirm", and an inverted receiver.

    python -m pytest -q tests/test_wf_dect.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.bits import bits_to_int, bytes_to_bits_msb
from nacw.core.fec.gf2 import crc_value
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import dect as s2
from nacw.stage3_demod.waveforms import dect as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import Case, add_noise, emission, place
from nacw.synth.waveforms.dect import SYNTH, dect_a_field, dect_p32_bits

# gr-dect2 lib/packet_decoder_impl.cc: the first row of its R-CRC nibble table
GR_DECT2_TABLE_ROW0 = [0x0000, 0x0589, 0x0B12, 0x0E9B, 0x1624, 0x13AD, 0x1D36, 0x18BF]


def _nibble_table():
    t = []
    for i in range(16):
        c = i << 12
        for _ in range(4):
            c = ((c << 1) ^ 0x0589) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        t.append(c)
    return t


def _gr_dect2_rcrc(data6: bytes) -> int:
    """calc_rcrc of gr-dect2: crc = 0, two table steps per byte (high nibble, low nibble), result ^ 0x0001."""
    t = _nibble_table()
    crc = 0
    for b in data6:
        crc = (t[(crc >> 12) ^ (b >> 4)] ^ (crc << 4)) & 0xFFFF
        crc = (t[(crc >> 12) ^ (b & 0xF)] ^ (crc << 4)) & 0xFFFF
    return crc ^ 0x0001


def test_rcrc_matches_gr_dect2():
    assert _nibble_table()[:8] == GR_DECT2_TABLE_ROW0
    rng = np.random.default_rng(1)
    for _ in range(50):
        a48 = rng.integers(0, 2, 48).astype(np.uint8)
        want = _gr_dect2_rcrc(bits_to_int(a48).to_bytes(6, "big"))
        assert s3.dect_rcrc(a48) == want
        assert int(crc_value(a48[None, :], 0x0589, 16, init=0, xorout=1)[0]) == want
        a = dect_a_field(int(rng.integers(0, 8)), a48[8:])
        assert bits_to_int(a[48:]) == s3.dect_rcrc(a[:48])


def test_s_field_words():
    rfp, pp = s2.SYNC_BITS["RFP"], s2.SYNC_BITS["PP"]
    assert "".join(map(str, rfp)) == "1010" * 4 + "1110100110001010"       # EN 300 175-2: preamble + E98A
    assert np.array_equal(pp, 1 - rfp)                                     # PP is the bit inverse of RFP


def _bursts(times_slots, rfpi=b"\x12\x34\x56\x78\x9a", snr=25.0, seed=0, conj=False, dur=0.032, other=()):
    """RFP bursts (NT identity; a random Qt in the slots `other`) at the given slot indexes (480-bit grid) from t = 0.5 ms."""
    rng = np.random.default_rng(seed)
    fs = SYNTH.fs
    buf = np.zeros(int(dur * fs), dtype=np.complex64)
    for s in times_slots:
        a = dect_a_field(4, rng.integers(0, 2, 40).astype(np.uint8)) if s in other else dect_a_field(3, bytes_to_bits_msb(rfpi))
        bits = dect_p32_bits(True, a, rng)
        place(buf, sm.cpm(bits.astype(np.float64) * 2 - 1, 1.152e6, fs, 0.5, 0.5, 2), fs, 0.0005 + s * 0.01 / 24)
    if conj:
        buf = np.conj(buf)
    return Case(add_noise(buf, fs, 1.2e6, snr, rng), fs, SYNTH.fc_hz, SYNTH.bw_hz, {"rfpi": rfpi.hex().upper()}, snr)


def test_one_s_field_does_not_verify():
    v = s2.VERIFIER.verify(emission(_bursts([3])))
    assert v.measurements["packets"] == 1 and not v.verified and v.log10_pfa > -2


def test_sync_bound_counts_only_the_sync_word():
    pf, e = s2.sync_log10_pfa([{"n_err": 0}, {"n_err": 1}], 10000)
    lam0 = 10000 * 2 * 2 ** -16
    lam1 = 10000 * 2 * 17 * 2 ** -16
    assert e in (0, 1)
    assert pf == pytest.approx(min(np.log10(lam0), 2 * np.log10(lam1) - np.log10(2)) + np.log10(3), abs=1e-9)


def test_slot_grid_coincidences_strengthen_the_bound():
    on = s2.VERIFIER.verify(emission(_bursts([2, 26, 50])))                # three frames, same slot
    assert on.verified and on.measurements["on_slot_grid"] == 2 and on.measurements["frame_repeats"] == 2
    assert on.measurements["log10_pfa_timing"] == pytest.approx(2 * np.log10(4 / 480), abs=0.01)
    tim = s2.slot_timing([{"sample": 0}, {"sample": 4 * (480 * 5 + 100)}])  # off the grid by 100 bits
    assert tim["on_grid"] == 0 and tim["log10_p"] == 0.0


def test_one_a_field_does_not_confirm():
    case = _bursts([5])
    d = s3.DEMODULATOR.demod(emission(case), None)
    assert d.ok and d.weak and d.n_ok == 1 and d.integrity_bits < 24
    assert ladder(0.5, s2.VERIFIER.result(-10.0), d)[0] == Level.VERIFIED


def test_equal_a_fields_are_one_check():
    """Three frames with the identity alone: one check, verified; with a Qt among them: two, confirmed."""
    for other, level in (((), Level.VERIFIED), ((26,), Level.CONFIRMED)):
        em = emission(_bursts([2, 26, 50], other=other))
        v = s2.VERIFIER.verify(em)
        d = s3.DEMODULATOR.demod(em, v)
        assert v.verified and d.ok and d.n_ok == 3 and ladder(0.5, v, d)[0] == level, d.evidence


def test_inverted_receiver_decodes_as_pp_hits():
    case = _bursts([1, 25, 49], conj=True, seed=3, other=(49,))
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["kinds"] == {"PP": 3}
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and d.fields["rfpi"] == ["123456789A"] and d.fields["kinds"] == {"RFP": 3}
    assert all(a["inverted"] for a in d.fields["a_fields"])
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_payload_and_encryption_are_not_read():
    case = SYNTH.case(np.random.default_rng(2), 25.0)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and d.payload.value == "unknown" and d.encryption.startswith("not read") and d.depth == "D3"
    assert SYNTH.check(case.truth, d)
