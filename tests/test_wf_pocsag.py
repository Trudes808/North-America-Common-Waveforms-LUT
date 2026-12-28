"""POCSAG: golden codewords, the verifier's bound (one sync codeword alone does not verify), the demodulator's
integrity count and payload state.

Golden vectors: ITU-R M.584-2 Annex 1 table 1 (sync codeword 7CD215D8) and table 2 (idle codeword 7A89C197) are
BCH(31,21) + even-parity codewords; checked with the library's polynomial division and, independently, with the
syndromes S1, S3 over GF(2^5) (x^5 + x^2 + 1) of the BCH(31,21) code as multimon-ng bch.c computes them.
"""
from __future__ import annotations

import math

import numpy as np

from nacw.core.bits import int_to_bits
from nacw.core.fec.bch import bch3121_check
from nacw.core.types import Payload
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.stage2_verify.waveforms import pocsag as s2
from nacw.stage3_demod.waveforms import pocsag as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import add_noise
from nacw.synth.waveforms.pocsag import SYNTH, pocsag_address_codeword, pocsag_message_codeword, pocsag_stream

FS = 76800.0


def _gf32():
    exp = [0] * 62
    v = 1
    for i in range(31):
        exp[i] = exp[i + 31] = v
        v <<= 1
        if v & 0x20:
            v ^= 0x25
    return exp


def _independent_bch_ok(cw32: int) -> bool:
    """S1 = c(alpha), S3 = c(alpha^3) of the 31-bit polynomial (first bit = x^30), and even parity over 32 bits."""
    exp = _gf32()
    c31 = cw32 >> 1
    s1 = s3 = 0
    for k in range(31):
        if (c31 >> k) & 1:                  # bit k of the 31-bit word is the coefficient of x^k
            s1 ^= exp[k % 31]
            s3 ^= exp[(3 * k) % 31]
    return s1 == 0 and s3 == 0 and bin(cw32).count("1") % 2 == 0


def _fsk(bits: np.ndarray, rate: float) -> np.ndarray:
    return sm.cpm(1.0 - 2.0 * bits.astype(np.float64), rate, FS, 2 * 4.5e3 / rate, None, 2)


def test_itu_sync_and_idle_codewords_are_bch_codewords():
    for cw in (0x7CD215D8, 0x7A89C197):
        assert bch3121_check(cw) and _independent_bch_ok(cw)
    assert s2.POCSAG_SYNC == 0x7CD215D8 and s3.POCSAG_IDLE == 0x7A89C197
    rng = np.random.default_rng(3)
    for _ in range(50):
        a = pocsag_address_codeword(int(rng.integers(0, 1 << 21)), int(rng.integers(0, 4)))
        m = pocsag_message_codeword(int(rng.integers(0, 1 << 20)))
        assert _independent_bch_ok(a) and _independent_bch_ok(m) and bch3121_check(a) and bch3121_check(m)
        assert not bch3121_check(a ^ (1 << int(rng.integers(0, 32))))


def test_bound_one_sync_alone_never_verifies():
    """A sync codeword with no preamble and no second batch: the anchor term alone, near 1e-2 even for a short record."""
    for n_win in (2_000, 65_000, 1_000_000):
        assert s2.chain_log10_pfa(n_win, None, 0, 0) > VERIFY_MAX_LOG10_PFA
    assert s2.chain_log10_pfa(65_000, 3, 0, 1) < -8            # + preamble
    assert s2.chain_log10_pfa(65_000, None, 1, 2) < -6         # + the next batch's sync


def test_one_sync_codeword_in_a_long_record_does_not_verify():
    rng = np.random.default_rng(5)
    rate = 1200.0
    bits = rng.integers(0, 2, 12000).astype(np.uint8)          # 10 s of random 2-FSK
    bits[6000: 6032] = s2.SYNC_BITS
    y = add_noise(_fsk(bits, rate), FS, 20e3, 20.0, rng)
    v = s2.VERIFIER.verify_iq(y, FS, 0.0)
    assert not v.verified and (v.log10_pfa is None or v.log10_pfa > VERIFY_MAX_LOG10_PFA), v.evidence
    assert v.measurements.get("sync_hits", 0) >= 1               # it was found, the bound says it is not enough
    bits[6000 - 64: 6000] = np.arange(64) % 2                    # the same codeword after a preamble: verified
    y = add_noise(_fsk(bits, rate), FS, 20e3, 20.0, rng)
    v = s2.VERIFIER.verify_iq(y, FS, 0.0)
    assert v.verified and v.measurements["bit_rate_hz"] == rate, v.evidence
    assert abs(v.measurements["bit_rate_measured_hz"] - rate) < 0.01 * rate


def test_demodulator_counts_every_codeword_and_reads_addresses():
    rng = np.random.default_rng(8)
    bits, rics = pocsag_stream(rng, 2, 576)
    y = add_noise(np.concatenate([np.zeros(3000, np.complex64), _fsk(bits, 2400.0), np.zeros(3000, np.complex64)]),
                  FS, 20e3, 25.0, rng)
    d = s3.decode_pocsag(y, FS)
    assert d.ok and d.fields["baud"] == 2400.0 and d.n_tried == 32 and d.n_ok == 32
    syncs = [e.log10_p for e in d.events if e.log10_p is not None]          # the joint form: one sync term per batch
    assert len(syncs) == 2
    words = {e.stats["word"] for e in d.events}                             # the idle word fills the batches: equal codewords are one check
    first = [{e.stats["word"] for e in d.events if e.group == g} for g in (1, 2)]
    new = len(first[1] - first[0])
    assert d.search["tried"] == 32 and len(words) == len(first[0]) + new
    j = [k for k in (len(first[0]), new) if 11 * k - math.log2(math.comb(16, k)) >= 16]          # the batches above the floor
    assert len(j) == 2
    want = sum(11 * k - math.log2(math.comb(16, k)) for k in j) - sum(syncs) / math.log10(2) - math.log2(math.comb(d.search["windows"], 2))
    assert abs(d.integrity_bits - want) < 1e-6
    got = {a["ric"] for a in d.fields["addresses"]}
    assert got and got <= set(rics)          # pocsag_stream's message words may overwrite a later page's address
    assert d.payload == Payload.UNKNOWN and "not retained" in d.encryption and d.depth == "D3"
    assert d.fields["message_codewords"] >= 1 and "message" not in str(d.fields["addresses"])


def test_integrity_is_net_of_the_codewords_tried():
    """Corrupt 12 of 16 codewords: 4 pass, integrity 44 - log2 C(16, 4) + the anchor's sync term - log2 N (the joint
    form: one batch among the N windows of the search)."""
    rng = np.random.default_rng(9)
    bits, _ = pocsag_stream(rng, 1, 576)
    for j in range(12):
        p = 576 + 32 + 32 * j + 5
        bits[p] ^= 1
        bits[p + 9] ^= 1
        bits[p + 17] ^= 1
    y = add_noise(np.concatenate([np.zeros(2000, np.complex64), _fsk(bits, 1200.0), np.zeros(2000, np.complex64)]),
                  FS, 20e3, 30.0, rng)
    d = s3.decode_pocsag(y, FS)
    assert d.n_tried == 16 and d.n_ok == 4
    a = -s3.ANCHOR_LOG10_P / math.log10(2)
    assert len({e.stats["word"] for e in d.events}) == 4
    assert abs(d.integrity_bits - (44 - math.log2(math.comb(16, 4)) + a - math.log2(d.search["windows"]))) < 1e-9


def test_an_idle_transmission_does_not_confirm():
    """Two batches of the idle codeword: 32 times one word, one check of 11 bits."""
    rng = np.random.default_rng(12)
    one = np.concatenate([s2.SYNC_BITS] + [((s3.POCSAG_IDLE >> np.arange(31, -1, -1)) & 1).astype(np.uint8)] * 16)
    bits = np.concatenate([(np.arange(576) + 1) % 2, one, one]).astype(np.uint8)
    d = s3.decode_pocsag(add_noise(np.concatenate([np.zeros(2000, np.complex64), _fsk(bits, 1200.0), np.zeros(2000, np.complex64)]), FS, 20e3, 30.0, rng), FS)
    assert d.n_ok == 32 and not d.ok and d.integrity_bits < 24


def test_a_dead_carrier_after_the_sync_does_not_confirm():
    """All-zero / all-one words are valid BCH codewords: a constant tone after a sync must earn nothing."""
    rng = np.random.default_rng(10)
    pre = (np.arange(576) + 1) % 2
    bits = np.concatenate([pre, s2.SYNC_BITS, np.zeros(512, np.uint8), s2.SYNC_BITS, np.ones(512, np.uint8)]).astype(np.uint8)
    y = add_noise(np.concatenate([np.zeros(2000, np.complex64), _fsk(bits, 1200.0), np.zeros(2000, np.complex64)]),
                  FS, 20e3, 30.0, rng)
    v = s2.VERIFIER.verify_iq(y, FS, 0.0)
    assert v.verified                                          # the signature is there ...
    v.handoff.update(fc_hz=0.0, fs_hz=FS)
    d = s3.DEMODULATOR.demod_iq(y, FS, 0.0, v)
    assert not d.ok and d.n_tried == 0 and d.fields["constant_words"] == 32     # ... the check is not


def test_synth_case_round_trip_and_polarity():
    case = SYNTH.case(np.random.default_rng(12), 20.0)
    v = s2.VERIFIER.verify_iq(case.iq, case.fs, 0.0)
    assert v.verified and v.measurements["inverted"] is True    # ITU polarity: bit 1 = lower frequency
    d = s3.decode_pocsag(np.conj(case.iq), case.fs)              # spectrum inversion: the other polarity
    assert d.ok and SYNTH.check(case.truth, d) and d.fields["inverted"] is False
    assert int_to_bits(s2.POCSAG_SYNC, 32).tolist() == s2.SYNC_BITS.tolist()
