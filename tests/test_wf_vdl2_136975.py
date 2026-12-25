"""VDL Mode 2: header code, Reed-Solomon with untransmitted check octets, frames, another transmit filter, and that nobody is named."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import vdl2
from nacw.core.fec.rs import ReedSolomon
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import vdl2_136975 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("vdl2_136975"), registry.demodulator("vdl2_136975")


def test_header_code():
    """Every single error is found and mended; the code words come from the transmitter's own rows."""
    for n in (64, 777, 0x3FFF, 5000):
        bits = np.array(sy.burst_bits([[0, 1] * 30]), dtype=np.uint8)[:25]                  # any header, replaced below
        head = int("000" + f"{n:017b}"[::-1] + "00000", 2)
        head |= sum((bin(head & h).count("1") & 1) << (4 - i) for i, h in enumerate(sy.CHECK_ROWS))
        bits = np.array([int(c) for c in f"{head:025b}"], dtype=np.uint8)
        assert vdl2.header(bits) == (n, 0)
        for k in range(3, 25):
            b = bits.copy()
            b[k] ^= 1
            assert vdl2.header(b) == (n, 1)


@pytest.mark.parametrize("n", (3, 30, 31, 67, 68, 200, 249))
def test_blocks(n):
    rng, rs = np.random.default_rng(n), ReedSolomon(8, 0x187, 120, 1, 6)
    r = vdl2.check_octets(n)
    for errors in range(r // 2 + 2):
        for _ in range(4):
            d = rng.integers(0, 256, n).tolist()
            c = rs.parity(d + [0] * (249 - n))[:r]
            w = d + c
            for p in rng.choice(len(w), min(errors, len(w)), replace=False):
                w[p] ^= int(rng.integers(1, 256))
            got, k = vdl2.decode_block(w[:n], w[n:])
            assert (got == d and k == errors) if errors <= r // 2 else got != d


def test_long_burst_of_several_blocks():
    rng = np.random.default_rng(5)
    f = [sy.avlc(rng, 1, 4, 0x00, bytes(rng.integers(0, 256, 180).astype(np.uint8))) for _ in range(4)]
    x = np.concatenate([np.zeros(800), sy.waveform(sy.burst_bits(f), 84e3), np.zeros(800)]).astype(np.complex64)
    c = Case(add_noise(x, 84e3, 16.8e3, 24.0, rng, 1.0), 84e3, 136.975e6, 16.8e3)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert d.fields["frames_ok"] == 4 and d.fields["directions"] == {"aircraft to ground": 4} and d.fields["frame_types"] == {"I": 4} and ladder(0.5, v, d)[0] == Level.CONFIRMED


def test_a_root_filter_at_the_transmitter_is_read_too():
    """The standard gives the overall response; which part is the transmitter's the sources leave open."""
    ok = 0
    for k in range(10):
        c = sy.SYNTH.case(np.random.default_rng(k), 60.0)
        f = np.abs(np.fft.fftfreq(len(c.iq), 1 / c.fs)) / 10500.0
        rc = np.where(f < 0.2, 1.0, np.where(f < 0.8, 0.5 * (1 + np.cos(np.pi / 0.6 * (f - 0.2))), 0.0))
        x = np.fft.ifft(np.fft.fft(c.iq) * np.where(rc > 1e-3, 1 / np.sqrt(np.maximum(rc, 1e-3)), 0)).astype(np.complex64)
        c = Case(add_noise(x, c.fs, 16.8e3, 25.0, np.random.default_rng(k), 1.0), c.fs, c.fc_hz, c.bw_hz, c.truth)
        d = D.demod(emission(c), V.verify(emission(c)))
        ok += d.ok and sy.SYNTH.check(c.truth, d)
    assert ok >= 8


def test_nobody_is_named():
    c = sy.SYNTH.case(np.random.default_rng(6), 25.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert d.ok and set(d.fields) <= {"fc_hz", "channel_mhz", "bursts_ok", "frames_ok", "directions", "frame_types", "octets_corrected"}
    assert all(set(e.stats) <= {"check_tries", "frames"} and not e.identity for e in d.events)
