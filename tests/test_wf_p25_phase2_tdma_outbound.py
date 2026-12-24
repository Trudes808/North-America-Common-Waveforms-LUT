"""P25 phase 2 outbound: code tables against a second implementation, the scrambling seed solved from a block's parity, the bound on signals that are not phase 2,
and what the demodulator may not claim.

Golden vectors: op25 p25p2_isch.cc isch_map (a sample of its 128 words, transcribed; the receiver uses sdrtrunk's generator), op25 p25p2_duid.cc _duid_lookup, dsd-fme
p25p2_frame.c process_Frame_Scramble (the register, transcribed).
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import p25p2 as fec
from nacw.core.fec.rs import ReedSolomon
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import p25_phase2_tdma_outbound as s2
from nacw.stage3_demod.waveforms import p25_phase2_tdma_outbound as d3
from nacw.synth.waveforms import p25_phase2_tdma_outbound as sy
from nacw.synth.waveforms._base import emission

WID = "p25_phase2_tdma_outbound"
OP25 = {0: 0x184229D461, 3: 0x182EDFFBB8, 7: 0x18B37C5AC9, 13: 0x11EF3A6BF5, 21: 0x1AE3B00778, 31: 0x13BFF63644, 42: 0x1D1EB134D3, 55: 0x16BBA57CB8,
        63: 0x1FBF28E7CA, 77: 0x01E0717CAD, 89: 0x0375D52A23, 100: 0x04D01FB3C6, 113: 0x06718660DF, 127: 0x0FB063F092}


def _hexword(v):
    return np.array([(v >> (39 - i)) & 1 for i in range(40)], dtype=np.uint8)


def test_isch_words_are_op25s_and_correct_errors():
    assert all(fec.isch_word(v) == w for v, w in OP25.items())
    assert all(sum(a << s for a, s in zip([int(b) for b in sy.i_isch(v >> 5, v >> 3 & 3, v >> 2 & 1, v & 3)], range(39, -1, -1))) == w for v, w in OP25.items())
    rng = np.random.default_rng(0)
    for v, w in OP25.items():
        b = _hexword(w)
        b[rng.choice(40, 5, replace=False)] ^= 1
        got, e = fec.isch_decode(b)
        assert (int(got[0]), int(e[0])) == (v, 5)
    assert fec.isch_decode(_hexword(fec.S_ISCH))[0][0] == -1               # the sync word is 14 bits from the nearest
    assert fec.isch_bits(0) == 31.0 and fec.isch_bits(5) < 12


def test_duid_words():
    """op25's table: the word of every value, and every single error."""
    for k, w in {0: 0x00, 3: 0x39, 6: 0x65, 9: 0x9A, 12: 0xC6, 13: 0xD1, 15: 0xFF}.items():
        assert fec.duid_decode(w) == (k, 0) and all(fec.duid_decode(w ^ 1 << b) == (k, 1) for b in range(8))
    assert fec.duid_decode(0x03)[0] == -1


def test_scrambler_is_dsd_fmes():
    seed = 0x12345 << 24 | 0x678 << 12 | 0x9AB
    r, out = seed, []
    for _ in range(4320):
        out.append(r >> 43 & 1)
        bit = (r >> 33 ^ r >> 19 ^ r >> 14 ^ r >> 8 ^ r >> 3 ^ r >> 43) & 1
        r = (r << 1 | bit) & (1 << 64) - 1
    assert fec.scramble_bits(seed).tolist() == out == sy.scrambler(0x12345, 0x678, 0x9AB)
    assert fec.slot_sequence(seed, 3).tolist() == out[20 + 1080: 340 + 1080] and fec.seed_fields(seed) == {"wacn": "12345", "system_id": "678", "nac": "9AB"}


def test_reed_solomon_with_erasures():
    rng, rs = np.random.default_rng(1), ReedSolomon(6, 0x43, 1, 1, 28)
    for er, e in ((0, 14), (6, 11), (9, 9), (28, 0)):
        c = np.array(rs.encode(rng.integers(0, 64, 35)))
        w, at = c.copy(), rng.choice(63, er + e, replace=False)
        w[at] ^= rng.integers(1, 64, er + e)
        got, n = fec.rs_decode(w, at[:er])
        assert np.array_equal(got, c) and n == e
    w = rng.integers(0, 64, (200, 63))
    assert sum(fec.rs_decode(x, range(57, 63))[0] is not None for x in w) == 0


@pytest.mark.parametrize("kind,left", (("sacch", 88), ("facch", 70)))
def test_a_block_gives_the_seed_away(kind, left):
    """The seed from the parity of one scrambled block of unknown content; wrong bits leave no solution unless they are given up."""
    rng, seed = np.random.default_rng(2), 0xBEE001C7013
    b = np.array(sy.mac_burst([int(v) for v in rng.integers(0, 256, 18 if kind == "facch" else 21)], kind == "facch", rng), dtype=np.uint8)
    rx = (b ^ fec.slot_sequence(seed, 7))[fec.block_bits(kind)]
    assert fec.solve_seed(kind, rx, 7) == (seed, left)
    bad = rx.copy()
    bad[[13, 100]] ^= 1
    assert fec.solve_seed(kind, bad, 7)[0] is None and fec.solve_seed(kind, bad, 7, [2, 16, 30])[0] == seed
    assert fec.solve_seed(kind, rng.integers(0, 2, len(rx)), 7)[0] is None
    info, _, e, _ = fec.decode_block(kind, b[fec.block_bits(kind)])
    assert e == 0 and fec.crc12_ok(info)


@pytest.mark.parametrize("alpha", (0.2, 0.35, 1.0))
def test_transmit_filters(alpha):
    """The standard's transmit filter is not known here: the receiver must not depend on it."""
    t = sy.P25Phase2Synth()
    t.alpha = alpha
    for seed in range(4):
        c = t.case(np.random.default_rng(60 + seed), 9.0)
        v = registry.verifier(WID).verify(emission(c))
        d = registry.demodulator(WID).demod(emission(c), v)
        assert v.verified and t.check(c.truth, d), d.evidence
        assert abs(v.measurements["carrier_offset_hz"] - c.truth["f_off_hz"]) < 60 and abs(v.measurements["symbol_rate_hz"] / 6000 - 1) < 1e-3


def test_what_is_reported():
    c = sy.SYNTH.case(np.random.default_rng(5), 20.0)
    v = registry.verifier(WID).verify(emission(c))
    d = registry.demodulator(WID).demod(emission(c), v)
    want = {fec.MAC_NAMES[m] for m in c.truth["macs"]}
    assert set(d.fields["mac"]) == want and d.depth in ("D3", "D4") and not {"src", "dst", "source", "talkgroup", "ids"} & set(d.fields)
    if d.payload == Payload.ENCRYPTED:
        assert "key id" in d.encryption


class _RandomBursts(sy.P25Phase2Synth):
    """The genuine sync words, all else random."""

    def frames(self, rng):
        bits = []
        for i in range(24):
            bits += sy.n2b(sy.S_ISCH, 40) if i % 4 >= 2 else [int(v) for v in rng.integers(0, 2, 40)]
            bits += [int(v) for v in rng.integers(0, 2, 320)]
        return np.concatenate([sy.dqpsk(bits, self.fs, 1.0), np.zeros(100, np.complex64)]), {}


def test_sync_words_around_random_content_never_confirm():
    for seed in range(40):
        c = _RandomBursts().case(np.random.default_rng(800 + seed), 25.0)
        v = registry.verifier(WID).verify(emission(c))
        d = registry.demodulator(WID).demod(emission(c), v if v.verified else None)
        assert ladder(0.5, v, d)[0] < Level.CONFIRMED and not d.ok, d.evidence


def test_bound():
    w = lambda *s: [{"sync": x} for x in s]  # noqa: E731
    size = {"n": 48000, "slots": 24, "q": 0.5, "r": 0.5, "share": 0.9}
    f = s2.bound_of
    assert f(w(1), size) is None and f(w(1, 1), size) < -6 and f(w(1, 0), size) < -5 and f(w(1, 1, 0, 0), size) < f(w(1, 1, 0), size) < f(w(1, 1), size)
    assert f(w(1, 1), {**size, "q": 1.0}) > -4 and f(w(1, 1, 0), {**size, "share": 0.1}) == 0.0
    rng = np.random.default_rng(3)                                           # the share of random words within the limit
    b = rng.integers(0, 2, (400_000, 40), dtype=np.uint8)
    p = float((fec.isch_decode(b[:40_000], 6)[0] >= 0).mean())
    assert p <= 1.3 * 512 * 10 ** s2.word_log10_p(6)


def test_repeated_chirps_do_not_verify():
    """tools/audit_false_positives.py `other`: the trials that verified before the words between were asked for."""
    from tools.audit_false_positives import other_trial
    for snr, k in ((0.0, 15), (0.0, 35), (10.0, 192), (30.0, 123)):
        r = registry.verifier(WID).verify(other_trial(WID, "chirp", snr, k)[1])
        assert not r.verified, r.evidence
