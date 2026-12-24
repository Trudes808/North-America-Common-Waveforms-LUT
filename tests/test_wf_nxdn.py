"""NXDN (TS 1-A): the coders against tables and routines of an independent implementation, what the bound is worth on signals that are
not NXDN, and the limits of the demodulator.

Golden vectors: MMDVMHost (G4KLX) NXDNControl.cpp SCRAMBLER, NXDNSACCH / NXDNFACCH1 / NXDNUDCH.cpp INTERLEAVE_TABLE and PUNCTURE_LIST,
NXDNCRC.cpp createCRC6 / 12 / 15, NXDNConvolution.cpp encode, NXDNLICH.cpp encode, transcribed below; dsd-fme nxdn_deperm.c crc16cac.
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import nxdn as fec
from nacw.core.fec import p25_fec
from nacw.core.types import Event, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import dmr as dmr2
from nacw.stage2_verify.waveforms import nxdn as s2
from nacw.stage2_verify.waveforms import p25_phase1 as p25
from nacw.stage3_demod.waveforms import nxdn as d3
from nacw.synth.waveforms import nxdn as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

SCRAMBLER = bytes.fromhex("00000082A0888A00A2A8828A820220088A20AAA28208228AAA0828882828000A02822028822AAA202280A88A08A0AA02")
P_SACCH = [5 + 6 * i for i in range(12)]
P_FACCH1 = [1 + 4 * i for i in range(48)]
P_UDCH = [3 + 14 * (i // 2) + 8 * (i % 2) for i in range(58)]
I_SACCH = [5 * c + r for r in range(5) for c in range(12)]
I_FACCH1 = [9 * c + r for r in range(9) for c in range(16)]
I_UDCH = [29 * c + r for r in range(29) for c in range(12)]


def mmdvm_crc(bits, width, poly):
    crc, top, mask = (1 << width) - 1, 1 << (width - 1), (1 << width) - 1
    for b in bits:
        x = bool(b) ^ bool(crc & top)
        crc = (crc << 1) & 0xFFFF
        if x:
            crc ^= poly
    return crc & mask


def mmdvm_channel(info, width, poly, n_mother, puncture, table):
    """encode() of the three channel classes: CRC, convolution, puncturing, interleaving."""
    b = list(info) + [(mmdvm_crc(info, width, poly) >> (width - 1 - i)) & 1 for i in range(width)] + [0] * 8
    d1 = d2 = d3_ = d4 = 0
    x = []
    for d in b[: (n_mother + 1) // 2]:
        x += [(d + d3_ + d4) & 1, (d + d1 + d2 + d4) & 1]
        d4, d3_, d2, d1 = d3_, d2, d1, d
    kept = [v for i, v in enumerate(x[:n_mother]) if i not in set(puncture)]
    out = [0] * len(kept)
    for i, v in enumerate(kept):
        out[table[i]] = v
    return out


def test_scrambler_is_mmdvms():
    b = np.unpackbits(np.frombuffer(SCRAMBLER, dtype=np.uint8))
    assert np.array_equal(b[20::2] == 1, fec.scramble_signs() < 0) and not b[1::2].any()


@pytest.mark.parametrize("name,width,poly,n,punct,table", [("sacch", 6, 0x27, 72, P_SACCH, I_SACCH), ("facch1_1", 12, 0x80F, 192, P_FACCH1, I_FACCH1),
                                                           ("udch", 15, 0x4CC5, 406, P_UDCH, I_UDCH)])
def test_channels_decode_mmdvms_encoder(name, width, poly, n, punct, table):
    ch, rng = fec.CHANNELS[name], np.random.default_rng(1)
    msg = rng.integers(0, 2, (12, ch.info))
    llr = np.zeros((12, 364), dtype=np.float32)
    for i, m in enumerate(msg):
        c = mmdvm_channel([int(v) for v in m], width, poly, n, punct, table)
        assert len(c) == ch.n
        llr[i, ch.start: ch.start + ch.n] = 1.0 - 2.0 * np.array(c)
    for i in range(12):                                    # some coded bits wrong
        for j in rng.choice(ch.n, i % 4, replace=False):
            llr[i, ch.start + j] *= -0.5
    bits, ok = fec.decode(ch, llr)
    assert ok.all() and np.array_equal(bits, msg)
    assert not fec.decode(ch, np.zeros((1, 364), np.float32))[1][0] and not fec.decode(ch, np.ones((1, 364), np.float32))[1][0]


def test_cac_crc_is_dsd_fmes():
    """crc16cac runs an augmented register from 0xC3EE and wants 0xFFFF at the end: over 155 bits, the standard's register of ones."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        m = [int(v) for v in rng.integers(0, 2, 155)]
        w = m + sy.crc_cells(m, *sy.CRC16)
        r = 0xC3EE
        for b in w:
            r = ((r << 1) | b) & 0x1FFFF
            if r & 0x10000:
                r = (r & 0xFFFF) ^ 0x1021
        assert r == 0xFFFF
        assert fec.crc_rows(np.array([m]), 16, 0x1021)[0] == int("".join(map(str, w[155:])), 2)


def test_transmitter_and_mmdvm_send_the_same_bits():
    rng = np.random.default_rng(3)
    m = [int(v) for v in rng.integers(0, 256, 10)]
    bits = [b for o in m for b in sy.bits_of(o, 8)]
    assert sy.facch1(m) == mmdvm_channel(bits, 12, 0x80F, 192, P_FACCH1, I_FACCH1)
    part = [int(v) for v in rng.integers(0, 2, 18)]
    assert sy.sacch(2, 41, part) == mmdvm_channel(sy.bits_of(2, 2) + sy.bits_of(41, 6) + part, 6, 0x27, 72, P_SACCH, I_SACCH)
    for rf, func in ((2, 0), (2, 3), (1, 2)):              # NXDNLICH.cpp getParity: odd for 0x80 and 0xB0
        w = sy.lich(rf, func, 3, 1)
        assert w[1::2] == [1] * 8 and w[14] == int((rf << 2 | func) in (0x8, 0xB))


def test_messages_come_out_whole():
    """Bit-exact layer 3 through the air interface (the fields leave out the subscriber numbers)."""
    for seed in range(6):
        c = sy.SYNTH.case(np.random.default_rng(seed), 15.0)
        v = registry.verifier("nxdn").verify(emission(c))
        got = [np.packbits(m[: len(m) // 8 * 8]).tolist() for m in d3.messages(v.handoff["_frames"], d3.decode_frames(v.handoff["_frames"]))]
        d = registry.demodulator("nxdn").demod(emission(c), v)
        assert d.ok and sy.SYNTH.check(c.truth, d)
        if "l3" in c.truth:
            assert c.truth["l3"] in [m[:8] for m in got]
            shown = str(d.fields) + d.evidence + str([(e.identity, e.stats) for e in d.events])
            assert not {"src", "dst", "ids", "unit", "group_id"} & set(d.fields) and "source" not in shown


@pytest.mark.parametrize("mode", ("4800", "9600"))
def test_both_rates(mode):
    t = sy.NxdnSynth()
    t.mode = mode
    for seed in range(4):
        c = t.case(np.random.default_rng(50 + seed), 8.0)
        v = registry.verifier("nxdn").verify(emission(c))
        d = registry.demodulator("nxdn").demod(emission(c), v)
        assert v.verified and v.measurements["mode"] == mode and d.ok and d.variant == f"NXDN {mode}"
        assert abs(v.measurements["deviation_hz"] / s2.MODES[mode]["dev"] - 1) < 0.08 and abs(v.measurements["symbol_rate_hz"] / s2.MODES[mode]["rate"] - 1) < 1e-3
        assert abs(v.measurements["carrier_offset_hz"] - c.truth["f_off_hz"]) < 150


# ------------------------------------------------------------------------------------------ the bound
def test_window_probability_bounds_random_bits():
    """The share of random windows within e errors, for fair bits and for the levels of a 2-level signal."""
    rng = np.random.default_rng(4)
    want = np.r_[np.ones(8, bool), np.zeros(2, bool)]
    for q in (0.5, 0.8):
        n = 2_000_000
        sign, outer, inner, lich = rng.random((n, 10)) < 0.5, rng.random((n, 8)) < q, rng.random((n, 2)) < 0.5, rng.random((n, 8)) < q
        e = (~sign).sum(1) + (~outer).sum(1) + (~inner).sum(1)
        for m in (2, 3):
            p = float(((e <= 2) & (e + (~lich).sum(1) <= m)).mean())
            b = 10 ** s2.window_log10_p(m, q)
            assert p <= b * (1 + 4 / np.sqrt(max(b * n, 1))) and b <= 1.5 * p + 5 / n
    assert want.sum() == 8 and s2.window_log10_p(3, 1.0) > -3.0 > -5.0 > s2.window_log10_p(3, 0.5)


def test_frames_must_share_the_grid_and_differ():
    fr = lambda t, e=0, m="4800": {"mode": m, "tenth": t, "n_err": e}  # noqa: E731
    size = {"n": 30000, "q": 0.5, "r": 0.5, "tenths_4800": 12000, "tenths_9600": 24000}
    assert s2.bound_of([fr(0), fr(1920)], size) < -7 and s2.bound_of([fr(0), fr(1924), fr(9598)], size) < -12
    assert s2.bound_of([fr(0)], size) is None and s2.bound_of([fr(0), fr(1900)], size) is None and s2.bound_of([fr(0), fr(1920, m="9600")], size) is None
    assert s2.bound_of([fr(0), fr(1920)], {**size, "q": 0.95}) > -4
    x = np.random.default_rng(5).normal(size=192)
    a, b = {"_soft": x, "n": 1}, {"_soft": x + 0.01, "n": 2}
    c = {"_soft": np.random.default_rng(6).normal(size=192), "n": 3}
    assert [h["n"] for h in s2._drop_copies([a, b, c])] == [1, 3]


def _symbols(bits):
    lv = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
    return np.array([lv[(int(bits[i]), int(bits[i + 1]))] for i in range(0, len(bits), 2)])


def test_the_family_s_own_sync_words_are_far():
    """DMR syncs are at least 3 of the sync word's 20 bits away at every place (2 are allowed); a P25 frame sync with its NID passes at 3 of the
    28 for one in a thousand NAC and DUID pairs only, and its deviation is 0.75 of NXDN's."""
    F = fec.FSW_SYMBOLS

    def errors(s):
        w = np.lib.stride_tricks.sliding_window_view(s, 18)
        f = ((w[:, :10] < 0) != (F < 0)).sum(1) + ((np.abs(w[:, :10]) == 3) != (np.abs(F) == 3)).sum(1)
        return f, f + (np.abs(w[:, 10:]) != 3).sum(1)
    assert min(errors(np.asarray(s, dtype=int))[0].min() for s in dmr2.SYNC_SYMS) >= 3
    near = 0
    for nac in range(0, 4096, 5):
        for duid in p25_fec.VALID_DUIDS:
            f, t = errors(np.concatenate([p25.FS_SYMBOLS, _symbols(p25_fec.nid_encode(nac, duid))]))
            assert t[f <= 2].min(initial=99) >= 3
            near += int(t[f <= 2].min(initial=99) == 3)
    assert near <= 15 and 1800 / 2400 < s2.DEV_TOL[0] and 1944 / 2400 < s2.DEV_TOL[0]


class _RandomBody(sy.NxdnSynth):
    """Genuine sync words and LICH, random bits in every channel."""

    def frames(self, rng):
        self.mode = str(rng.choice(["4800", "9600"]))
        n = int(self.duration_s * sy.MODE[self.mode][0] / 192)
        sym = []
        for _ in range(n):
            w = sy.lich(int(rng.integers(1, 4)), int(rng.choice([0, 2])), int(rng.integers(0, 4)), int(rng.integers(0, 2)))
            sym += sy.to_symbols(sy.frame_bits(w, [int(v) for v in rng.integers(0, 2, 348)]))
        x = sy.fsk4(sym, self.mode, self.fs)
        return np.concatenate([x, np.zeros(200, np.complex64)]), {"n": n}


def test_sync_and_lich_alone_never_confirm():
    """The other null: a transmitter with NXDN's sync and LICH around a content that is not NXDN's. It verifies; its checks are the evidence."""
    t, best, passed, tried = _RandomBody(), 0.0, 0, 0
    for seed in range(60):
        c = t.case(np.random.default_rng(900 + seed), 25.0)
        v = registry.verifier("nxdn").verify(emission(c))
        d = registry.demodulator("nxdn").demod(emission(c), v)
        assert v.verified and ladder(0.5, v, d)[0] < Level.CONFIRMED, (seed, d.evidence)
        best, passed, tried = max(best, d.integrity_bits), passed + d.n_ok, tried + d.n_tried
    assert best < 24 and passed <= 0.03 * tried


def test_a_lone_frame_and_a_subset():
    c = sy.SYNTH.case(np.random.default_rng(3), 20.0)
    v = registry.verifier("nxdn").verify(emission(c))
    ver = registry.verifier("nxdn")
    assert v.log10_pfa == pytest.approx(ver.bound_events(v.events, v.search)) and ver.bound_events(v.events[:1], v.search) is None
    half = ver.bound_events(v.events[: len(v.events) // 2], v.search)
    assert half is not None and v.log10_pfa < half
    fake = [Event(0, 1, 0, 1, stats=e.stats) for e in v.events]
    assert ver.bound_events(fake, v.search) == pytest.approx(v.log10_pfa)


def test_an_empty_or_constant_record():
    for x in (np.zeros(20000, np.complex64), np.ones(20000, np.complex64)):
        c = Case(add_noise(x + 1e-9, 48e3, 12.5e3, 40.0, np.random.default_rng(0)), 48e3, sy.SYNTH.fc_hz, 12.5e3)
        assert not registry.verifier("nxdn").verify(emission(c)).verified and not registry.demodulator("nxdn").demod(emission(c), None).ok
