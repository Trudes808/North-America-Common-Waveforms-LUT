"""Meteor-M LRPT downlink: the coding against published words, words that say nothing, how little signal verifies and confirms, rates and offsets, drift, look-alikes, and that no content comes
out."""
from __future__ import annotations

import os

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.fec import ccsds
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import meteor_m_lrpt as s2
from nacw.stage3_demod.waveforms import meteor_m_lrpt as s3
from nacw.synth.waveforms import meteor_m_lrpt as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only

V, D = registry.verifier("meteor_m_lrpt"), registry.demodulator("meteor_m_lrpt")
FC = 137.1e6


def run(em):
    v = V.verify(em)
    d = D.demod(em, v)
    return v, d, ladder(0.5, v, d)[0]


def shaped(coded, rng, dur: float, snr: float, offset: bool, fs: float = 288e3, rate: float = 72e3, roll: float = 0.6, f: float | None = None, drift: float = 0.0, start: int | None = None) -> Case:
    n = int(dur * rate)
    s = int(rng.integers(0, len(coded) - n - 30)) if start is None else start
    x = sy.waveform(coded[s: s + n + 24], fs, offset, rate, roll)
    t = np.arange(len(x)) / fs
    f = rng.uniform(-4000, 4000) if f is None else f
    x = x * np.exp(2j * np.pi * (f * t + 0.5 * drift * t * t + rng.uniform()))
    return Case(add_noise(x.astype(np.complex64), fs, 115.2e3, snr, rng), fs, FC, 115.2e3)


def piece(rng, dur: float, snr: float = 15.0, offset: bool = False, rate: float = 72e3, content=sy.content, **kw) -> Case:
    return shaped(sy.stream(rng, int(dur * rate / 8192) + 3, 7, offset, content), rng, dur, snr, offset, rate=rate, **kw)


# ------------------------------------------------------------------------------------------------ the coding
def test_published_words():
    assert ccsds.randomiser()[:5].tobytes().hex().upper() == "FF480EC09A" and sy.pn(5) == list(bytes.fromhex("FF480EC09A"))          # CGMS 04 4.6
    m = np.unpackbits(np.frombuffer(bytes.fromhex("1ACFFC1D"), np.uint8))
    assert (~np.packbits(sy.code(m, False))).tobytes().hex() == "fca2b63db00d9794"                                                     # the catalogue's encoded marker (either way up)
    assert (~np.packbits(sy.code(m, True))).tobytes().hex() == "fc4ef4fd0cc2df89"                                                      # and behind NRZ-M
    assert sy._generator()[0] == 1 and sy._generator() == sy._generator()[::-1]                                                       # CCSDS 131.0-B 4.3: a palindrome


def test_the_two_reed_solomon_codes_agree_and_correct():
    rng = np.random.default_rng(0)
    f = np.array([sy.frame(sy.content(rng, 3, k), False)[4:] for k in range(3)], dtype=np.uint8)
    w, n = ccsds.rs_words(f)
    assert (n == 0).all() and (w.transpose(0, 2, 1).reshape(3, -1) == f).all()
    bad = f.copy()
    bad[0, 4 * np.arange(16)] ^= 0x55                         # sixteen symbols of one word
    bad[1, 4 * np.arange(17) + 1] ^= 0x55                     # seventeen: too many
    w, n = ccsds.rs_words(bad)
    assert n[0].tolist() == [16, 0, 0, 0] and n[1].tolist() == [0, -1, 0, 0] and (w[0].T.reshape(-1) == f[0]).all()
    assert s3.BITS[16] > 44 and s3.BITS[0] == 256


def test_parity_is_a_fair_coin_on_random_bits_and_holds_on_the_code():
    rng = np.random.default_rng(1)
    r = rng.integers(0, 2, (2, 400_000)).astype(np.uint8)
    v = ccsds.parity(r[:1], r[1:])[0]
    assert abs(v.mean() - 0.5) < 4 * 0.5 / np.sqrt(len(v)) and abs(np.corrcoef(v[1:], v[:-1])[0, 1]) < 0.01
    c = sy.code(rng.integers(0, 2, 5000), True).astype(np.uint8)[6:]
    assert ccsds.parity(c[None, :, 0], c[None, :, 1]).all() and not ccsds.parity(1 - c[None, :, 0], c[None, :, 1]).any()


# ------------------------------------------------------------------------------------------------ words that say nothing
@pytest.mark.parametrize("kind", ("zeros", "ones", "one byte", "three bytes", "five bytes", "dead stream"))
def test_words_that_pass_and_say_nothing(kind):
    pn = np.array(sy.pn(1020), dtype=np.uint8)
    f = {"zeros": np.zeros(1020, np.uint8), "ones": np.full(1020, 255, np.uint8), "one byte": np.full(1020, 0x5A, np.uint8), "three bytes": np.tile([1, 77, 200], 340).astype(np.uint8),
         "five bytes": np.tile([9, 1, 77, 200, 3], 204).astype(np.uint8), "dead stream": pn.copy()}[kind]
    (right, bits, nothing, version, number), = s3.check((f ^ pn)[None])
    assert right == 4 and nothing == 4 and bits == 0 and version is None and number is None
    good = np.array(sy.frame(sy.content(np.random.default_rng(2), 9, 1))[4:], dtype=np.uint8)
    assert s3.check(good[None]) == [(4, 1024.0, 0, 1, 9)]


def test_frames_of_zeros_are_named_and_confirm_nothing():
    """The real downlink fills with them. Randomised, they carry the code and the marker: verified; the check symbols of zeros are zeros: not confirmed."""
    zeros = lambda rng, sat, k: [0] * 892                                                                 # noqa: E731
    for offset in (False, True):
        v, d, lvl = run(emission(piece(np.random.default_rng(3), 0.4, offset=offset, content=zeros)))
        assert lvl == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.fields["frames_of_zeros"] == d.fields["frames"] >= 2 and "spacecraft_number" not in d.fields
    mixed = lambda rng, sat, k: [0] * 892 if k % 3 else sy.content(rng, sat, k)                           # noqa: E731
    v, d, lvl = run(emission(piece(np.random.default_rng(3), 0.6, content=mixed)))
    assert lvl == Level.CONFIRMED and 1 <= d.fields["frames_ok"] <= 2 and d.fields["spacecraft_number"] == 7


# ------------------------------------------------------------------------------------------------ how much signal
@pytest.mark.parametrize("offset", (False, True))
def test_how_much_signal_it_takes(offset):
    for ms, snr in ((20, 10.0), (30, 6.0)):
        for k in range(8):
            v, d, lvl = run(emission(piece(np.random.default_rng(k), ms * 1e-3, snr, offset)))
            assert lvl == Level.VERIFIED and v.measurements["modulation"] == ("OQPSK" if offset else "QPSK") and v.log10_pfa < -5, (ms, k, v.evidence)
    for k in range(6):
        v, d, lvl = run(emission(piece(np.random.default_rng(k), 0.23, 5.0, offset)))
        assert lvl == Level.CONFIRMED and d.fields["spacecraft_number"] == 7 and d.fields["differential"] == offset, (k, v.evidence, d.evidence)


def test_one_frame_exactly():
    rng = np.random.default_rng(5)
    c = sy.stream(rng, 3, 7)
    v, d, lvl = run(emission(shaped(c, rng, (8192 + 60) / 72e3, 15.0, False, start=8192 - 40)))
    assert lvl == Level.CONFIRMED and d.fields["frames"] == 1 and d.integrity_bits == pytest.approx(1024 - np.log2(4 * 8192 * s2.HYPOTHESES))


# ------------------------------------------------------------------------------------------------ rates, offsets, clocks
@pytest.mark.parametrize("fs,df", ((400e3, 30e3), (2.4e6, -0.7e6), (10e6, 3.1e6), (50e6, -13.7e6)))
def test_rates_and_places_off_centre(fs, df):
    rng, dur = np.random.default_rng(6), 0.24
    c = piece(rng, dur, 90.0, True, f=0.0)
    n, F = int(dur * fs), np.fft.fft(c.iq[: int(dur * 288e3)])
    k, q = int(round((df + 2100.0) * dur)), np.arange(-len(F) // 3, len(F) // 3)
    Y = np.zeros(n, np.complex64)
    Y[(q + k) % n] = F[q % len(F)] * (n / len(F))
    x = add_noise(np.fft.ifft(Y).astype(np.complex64), fs, 115.2e3, 12.0, rng)
    v, d, lvl = run(Emission(source=SnippetSource(x, fs, FC - df), f_lo=FC - 60e3, f_hi=FC + 64e3))
    assert lvl == Level.CONFIRMED and abs(v.measurements["carrier_offset_hz"] - 2100) < 30, v.evidence


@pytest.mark.parametrize("offset", (False, True))
def test_drift_of_a_pass_clock_and_roll_off(offset):
    v, d, lvl = run(emission(piece(np.random.default_rng(7), 1.2, 8.0, offset, drift=-45.0, rate=72e3 * (1 + 50e-6))))
    assert lvl == Level.CONFIRMED and d.fields["frames_ok"] == d.fields["frames"] >= 9 and abs(d.fields["symbol_rate_hz"] - 72003.6) < 1.0, (v.evidence, d.evidence)
    assert run(emission(piece(np.random.default_rng(8), 0.24, 8.0, offset, roll=0.5)))[2] == Level.CONFIRMED


# ------------------------------------------------------------------------------------------------ look-alikes
def look_alike(kind: str, rng, dur: float = 0.25) -> Case:
    n = int(dur * 72e3) + 60
    rnd = lambda m=n: rng.integers(0, 2, m)                                                               # noqa: E731
    if kind in ("QPSK 72000, other bits", "OQPSK 72000, other bits"):
        return shaped(np.stack([rnd(), rnd()], 1), rng, dur, 20.0, kind[0] == "O")
    if kind.startswith("the same frames at "):
        return piece(rng, dur, 20.0, rate=float(kind.split()[-1]))
    if kind == "another rate-1/2 code":                                                                    # connection vectors 1110101 and 1001111
        p = np.concatenate([np.zeros(6, int), rnd()])
        e = [p[6 - j: len(p) - j] for j in range(7)]
        return shaped(np.stack([e[0] ^ e[1] ^ e[2] ^ e[4] ^ e[6], e[0] ^ e[3] ^ e[4] ^ e[5] ^ e[6]], 1), rng, dur, 20.0, False)
    if kind == "the code without a frame":
        return shaped(sy.code(rnd(), False), rng, dur, 20.0, False)
    if kind == "the code on zeros":
        return shaped(np.zeros((n, 2), int), rng, dur, 20.0, True)
    if kind == "the code on a repeated byte":
        return shaped(sy.code(np.tile([0, 1, 0, 1, 1, 0, 0, 1], n // 8 + 1), False), rng, dur, 20.0, False)
    m = int(dur * 288e3)
    if kind == "carrier":
        return Case(add_noise(np.exp(2j * np.pi * rng.uniform(-3000, 3000) / 288e3 * np.arange(m)).astype(np.complex64), 288e3, 115.2e3, 20.0, rng), 288e3, FC, 115.2e3)
    return Case(noise_only(m, rng), 288e3, FC, 115.2e3)


@pytest.mark.parametrize("kind", ("QPSK 72000, other bits", "OQPSK 72000, other bits", "the same frames at 57600", "the same frames at 80000", "the same frames at 70000", "the same frames at 72060", "another rate-1/2 code",
                                  "the code without a frame", "the code on zeros", "the code on a repeated byte", "carrier", "noise"))
def test_look_alikes_are_not_taken(kind):
    for k in range(6):
        v, d, lvl = run(emission(look_alike(kind, np.random.default_rng(k))))
        assert lvl < Level.VERIFIED and not d.ok, (kind, k, v.evidence)


def test_noise_gives_no_bound_worth_the_name():
    lp = [V.verify(emission(Case(noise_only(int(0.02 * 288e3), np.random.default_rng(k)), 288e3, FC, 115.2e3))).log10_pfa or 0.0 for k in range(150)]
    assert min(lp) > -2.5


@pytest.mark.parametrize("wid", ("noaa_weather_radio", "lmr_analog_nbfm", "air_band_voice", "vdl2_136975", "acars_vhf"))
def test_neighbours_both_ways(wid):
    for k in range(3):
        for snr in (12.0, 25.0):
            c = registry.synth(wid).case(np.random.default_rng(k), snr)
            v = V.verify(Emission(source=SnippetSource(c.iq, c.fs, FC), f_lo=FC - 0.45 * min(c.fs, 115e3), f_hi=FC + 0.45 * min(c.fs, 115e3)))
            assert not v.verified, (wid, k, v.evidence)
            o = registry.verifier(wid)
            f = registry.synth(wid).fc_hz
            m = sy.SYNTH.case(np.random.default_rng(k), snr)
            w = o.verify(Emission(source=SnippetSource(m.iq, m.fs, f), f_lo=f - 0.5 * c.bw_hz, f_hi=f + 0.5 * c.bw_hz))
            assert not w.verified, (wid, k, w.evidence)


# ------------------------------------------------------------------------------------------------ what comes out
def test_counts_come_out_and_no_content():
    v, d, lvl = run(emission(sy.SYNTH.case(np.random.default_rng(9), 20.0)))
    assert lvl == Level.CONFIRMED and set(d.fields) <= set(D.open_fields) | {"fc_hz"}
    assert all(k.startswith("_") or k in ("fc_hz", "fs_hz") for k in v.handoff)
    assert all(not e.identity and not e.stats and all(isinstance(w, int) for w, _ in e.group) for e in d.events)      # (group: hashes that tell copies apart, never written out)


@pytest.mark.skipif(not os.environ.get("NACW_LRPT_FRAMES"), reason="NACW_LRPT_FRAMES: the public file of received frames named in docs/dev/reports/2026-12-27_burst-meteor-lrpt.md")
def test_received_frames_are_words_of_the_code():
    a = np.fromfile(os.environ["NACW_LRPT_FRAMES"], np.uint8).reshape(-1, 1024)
    got = s3.check(a[:, 4:] ^ ccsds.randomiser())                     # (the file has the randomiser taken off)
    assert all(g[0] == 4 for g in got) and {g[3] for g in got} == {None, 1} and {g[4] for g in got} == {None, 0}
    assert 0.4 < np.mean([g[2] == 4 for g in got]) < 0.55             # frames of zeros


def test_a_long_look_is_read_in_pieces_and_each_frame_counted_once():
    v, d, lvl = run(emission(piece(np.random.default_rng(11), 3.0, 6.0, True, drift=-45.0, f=2000.0)))
    assert lvl == Level.CONFIRMED and 25 <= d.fields["frames"] <= 26 and d.fields["frames_ok"] == d.fields["frames"], (v.evidence, d.evidence)
    t = np.array([e.t0 for e in d.events])
    assert np.allclose(np.diff(t), 8192 / 72e3, atol=1e-3) and s2.pieces(int(3 * 3e5), 3e5)[0][-1] + int(0.4 * 3e5) == int(3 * 3e5)


def test_rows_of_a_long_look_read_as_each_alone():
    from nacw.core.types import StageRow
    cs = [piece(np.random.default_rng(20 + k), 0.8, 5.0, bool(k)) for k in range(2)] + [Case(noise_only(int(0.8 * 288e3), np.random.default_rng(3)), 288e3, FC, 115.2e3)]
    n = min(len(c.iq) for c in cs)
    X = np.stack([c.iq[:n] for c in cs])
    for x, r in zip(X, V.verify_rows(X, 288e3, [StageRow(None, FC, 0.0, n) for _ in cs])):
        one = V.verify_iq(x, 288e3, FC)
        assert one.log10_pfa == r.log10_pfa and one.measurements == r.measurements and one.evidence == r.evidence and len(one.handoff.get("_pieces", [])) == len(r.handoff.get("_pieces", []))


@pytest.mark.parametrize("fc", (137.1e6, 137.9e6, 137.9125e6))
def test_every_channel_is_found_under_a_box_drawn_beside_it(fc):
    for k, off in enumerate((-24e3, 0.0, 24e3)):                      # half a detector column of a wide look
        c = piece(np.random.default_rng(30 + k), 0.24, 10.0, bool(k & 1), fs=400e3)
        v, d, lvl = run(Emission(source=SnippetSource(c.iq, c.fs, fc), f_lo=fc + off - 60e3, f_hi=fc + off + 60e3))
        assert lvl == Level.CONFIRMED and abs(v.handoff["fc_hz"] - fc) < 1, (off, v.evidence)
