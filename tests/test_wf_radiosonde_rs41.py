"""RS41 radiosonde: the frame against an independent coder, what a constant gives, what a part of a frame reaches, either polarity, rates and offsets, and no sonde's data in the output."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import rs41 as fr
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.base import LOG10_2, log10_ball
from nacw.stage2_verify.waveforms import radiosonde_rs41 as s2
from nacw.synth.waveforms import radiosonde_rs41 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, gmsk, resample_complex
from tests._stages import foreign_case, noise_case

W = "radiosonde_rs41"
V, D = registry.verifier(W), registry.demodulator(W)
ALL = np.ones(fr.LONG, dtype=bool)


def octets(f: bytes) -> np.ndarray:
    return np.frombuffer(f, dtype=np.uint8)


def air(f: bytes, snr: float = 20.0, cut=(0.0, 0.62), fs: float = 48e3, seed: int = 0, mirror: bool = False, f_off: float = 0.0) -> Case:
    """One frame on the air, from cut[0] to cut[1] seconds after its first alternating bit."""
    y = gmsk(tx.on_air(f), fs, 4800.0, 0.5, h=1.0)
    y = np.concatenate([y, np.zeros(int(0.02 * fs), np.complex64)])[int(cut[0] * fs): int(cut[1] * fs)]
    y = np.conj(y) if mirror else y
    y = y * np.exp(2j * np.pi * f_off * np.arange(len(y)) / fs)
    return Case(add_noise(y.astype(np.complex64), fs, 10e3, snr, np.random.default_rng(seed)), fs, 403.5e6, 10e3, {}, snr)


def run(c: Case):
    v = V.verify(emission(c))
    d = D.demod(emission(c), v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


def test_the_frame_against_the_other_coder():
    rng = np.random.default_rng(1)
    for size in (fr.SHORT, fr.LONG):
        f = octets(tx.frame(rng, size))
        assert len(f) == size and bytes(f[:8]) == fr.HEADER and f[fr.DATA] == fr.TYPES[size]
        fixed, n = fr.correct(f[None])
        assert (n == 0).all() and (fixed[0] == f).all()
        good, tried = fr.blocks(f, ALL)
        assert tried == len(good) == (5 if size == fr.SHORT else 6)
        bad = f.copy()
        at = np.concatenate([rng.choice(np.arange(fr.DATA + k, size, 2), 12, replace=False) for k in range(2)])      # as many as the code corrects, in each codeword
        bad[at] ^= rng.integers(1, 256, 24).astype(np.uint8)
        fixed, n = fr.correct(bad[None])
        assert (n == 12).all() and (fixed[0] == f).all()
        assert [p for p, _, _ in good][:5] == list(fr.PLACES[:5])
    assert fr.whiten(fr.HEADER) == bytes.fromhex("10B6CA11229612F8")
    # from octet 24 on every octet of the whitening is the sum of four before it: no octet of the table is mistyped
    assert all(fr.MASK[i] == fr.MASK[i - 10] ^ fr.MASK[i - 12] ^ fr.MASK[i - 14] ^ fr.MASK[i - 16] for i in range(24, 64))


def test_a_constant_passes_nothing():
    for v in range(256):
        f = np.full(fr.SHORT, v, dtype=np.uint8)
        assert fr.blocks(f, ALL) == ([], 0) and (v or (fr.correct(f[None])[1] == -1).all())
        assert fr.blocks(octets(fr.whiten(bytes(f))), ALL)[0] == []
    f = octets(fr.FILLER)
    assert fr.blocks(np.concatenate([np.zeros(fr.FILLER_AT, np.uint8), f]), ALL) == ([], 0)            # its check is right, and says nothing


def test_a_frame_of_constant_blocks_verifies_and_is_not_confirmed():
    body = b"".join(tx.block(k, bytes([v]) * n) for (k, n), v in zip(tx.PLAIN, (0, 255, 0, 7, 0)))
    f = tx.frame(None, 320, body + tx.block(0x76, bytes(320 - 57 - len(body) - 4)))
    v, d, lvl = run(air(f))
    assert v.verified and lvl == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.n_ok == 0
    zeros = tx.frame(None, 320, bytes(263))
    v, d, lvl = run(air(zeros))
    assert lvl == Level.VERIFIED and d.integrity_bits == 0


@pytest.mark.parametrize("cut,level", [
    ((0.0, 0.066), Level.CANDIDATE),                   # the alternating bits alone: a tone
    ((0.060, 0.085), Level.VERIFIED),                  # a look of 25 ms on the header
    ((0.570, 0.595), Level.VERIFIED),                  # ... on the filler
    ((0.200, 0.225), Level.CANDIDATE), ((0.300, 0.400), Level.CANDIDATE),      # ... in between: nothing known
    ((0.060, 0.240), Level.VERIFIED),                  # the header and one block: 16 bits
    ((0.060, 0.330), Level.CONFIRMED),                 # ... three blocks
    ((0.300, 0.602), Level.CONFIRMED),                 # the later half, placed by the filler: two blocks
    ((0.0, 0.602), Level.CONFIRMED)])
def test_what_a_part_of_a_frame_reaches(cut, level):
    for seed in range(4):
        v, d, lvl = run(air(tx.frame(np.random.default_rng(seed)), cut=cut, seed=seed))
        assert lvl == level, (cut, seed, v.evidence, d.evidence)
        assert not v.verified or v.log10_pfa < -10


def test_net_bits():
    from nacw.stage3_demod.waveforms.radiosonde_rs41 import frame_net_bits
    assert frame_net_bits(5, 5, 1) == 80 and frame_net_bits(0, 5, 1) == 0
    assert frame_net_bits(1, 5, 2) < 13 and frame_net_bits(2, 5, 2) > 24                # one of five blocks in two tries; two
    rng = np.random.default_rng(3)
    w = (rng.random((2_000_000, 64)) < 0.5).sum(axis=1)
    assert (w <= 18).mean() < 1.2 * 10 ** (log10_ball(64, 18) - 64 * LOG10_2)
    # no frame of random octets with the right kinds and lengths passes twice
    f = octets(tx.frame(rng)).copy()
    for p, (_, n) in zip(fr.PLACES, tx.PLAIN):
        f[p + 2: p + 4 + n] = rng.integers(0, 256, n + 2)
    assert len(fr.blocks(f, ALL)[0]) < 2 and (fr.correct(f[None])[1] == -1).all()


def test_either_polarity_long_frames_and_a_mistuned_box():
    for seed, (size, mirror, off) in enumerate([(320, True, 0.0), (518, False, 0.0), (518, True, 900.0), (320, False, 2000.0), (320, False, -2000.0)]):
        v, d, lvl = run(air(tx.frame(np.random.default_rng(seed), size), cut=(0.0, 1.0), mirror=mirror, f_off=off, seed=seed))
        assert lvl == Level.CONFIRMED and v.measurements["mirrored"] == mirror and v.measurements["frames"] == 1, (seed, v.evidence)
        assert d.fields["frame_octets"] == {str(size): 1} and d.fields["frames_whole"] == 1 and abs(v.measurements["carrier_offset_hz"] - off) < 200
        assert d.integrity_bits == 16 * (5 if size == 320 else 6)


@pytest.mark.parametrize("fs,centre", [(192e3, 31e3), (1e6, -310e3), (2.5e6, 0.9e6)])
def test_off_the_centre_of_a_wider_record(fs, centre):
    """A sonde away from the centre of a wider recording, its box as a detector draws it: a little off and too wide."""
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    c = tx.SYNTH.case(np.random.default_rng(5), 60.0)
    x = resample_complex(c.iq, c.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * centre * np.arange(len(x)) / fs), fs, 10e3, 12.0, np.random.default_rng(6), p_on=1.0)
    fc = 403.5e6 + centre
    v = V.verify(em := Emission(source=SnippetSource(x, fs, 403.5e6), f_lo=fc - 7e3, f_hi=fc + 8e3))
    d = D.demod(em, v)
    assert v.verified and d.ok and d.integrity_bits >= 24 and tx.SYNTH.check(c.truth, d), d.evidence
    assert abs(d.fields["channel_mhz"] - (fc + c.truth["f_off_hz"]) / 1e6) < 1e-3 and abs(d.fields["bit_rate_hz"] - 4800) < 0.5


def test_frames_a_second_apart():
    for seed in range(40):
        c = tx.SYNTH.case(np.random.default_rng(seed), 15.0)
        v, d, lvl = run(c)
        assert lvl == Level.CONFIRMED and tx.SYNTH.check(c.truth, d), seed
        if v.measurements["frames"] > 1:
            assert abs(v.measurements["frame_period_s"] - 1.0) < 2e-3


def test_nothing_of_the_sonde_is_returned():
    """Counts, kinds, rates, lengths and the channel; no octet of any block, in any form."""
    c = tx.SYNTH.case(np.random.default_rng(2), 25.0)
    v, d, _ = run(c)
    assert set(d.fields) <= {*D.open_fields, "fc_hz"}
    assert set(d.fields["blocks"]) <= set(fr.KINDS.values())
    text = json.dumps([d.fields, d.evidence, v.evidence, v.measurements, [e.stats for e in d.events], [e.identity for e in d.events]])
    assert len(text) < 2500 and not any(isinstance(x, (bytes, bytearray)) for x in d.fields.values())


def test_the_neighbours_and_noise():
    """Land mobile just above 406 MHz, paging, a carrier, noise: none is a sonde; a sonde is none of them."""
    near = ("lmr_analog_nbfm", "p25_phase1", "dmr", "nxdn", "pocsag", "flex")
    for w in near:
        for seed in range(4):
            v = V.verify(emission(foreign_case(W, w, np.random.default_rng(seed), 25.0)))
            assert v.attempted and not v.evidence.startswith("error") and not v.verified, (w, seed, v.evidence)
            r = registry.verifier(w).verify(emission(foreign_case(w, W, np.random.default_rng(seed), 25.0)))
            assert r.attempted and not r.evidence.startswith("error") and not r.verified, (w, seed, r.evidence)
    n = int(1.75 * 48e3)
    for f in (0.0, 700.0, 2400.0):
        x = np.exp(2j * np.pi * f * np.arange(n) / 48e3).astype(np.complex64)
        for snr in (10.0, 40.0):
            v = V.verify(emission(Case(add_noise(x, 48e3, 10e3, snr, np.random.default_rng(1)), 48e3, 403.5e6, 10e3)))
            assert v.attempted and not v.verified
    for seed in range(20):
        v = V.verify(emission(noise_case(W, np.random.default_rng(seed))))
        assert v.log10_pfa is None and v.attempted


def test_the_record():
    e = entry_by_id(load_library())["radiosonde_403"]
    assert e["waveforms"][0] == W and e["freq_ranges_hz"] == [[400.15e6, 406.0e6]]
