"""Interrogations at 1030 MHz: the uplink parity against an independent implementation, what each format is worth, and what is passed over."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import ssr_uplink
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import ssr_interrogation_1030 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("ssr_interrogation_1030"), registry.demodulator("ssr_interrogation_1030")
FS = 20e6


def _run(patterns, snr=20.0, seed=0):
    x = np.zeros(int(0.012 * FS), dtype=np.complex64)
    for k, y in enumerate(patterns):
        i = int((0.7e-3 + 2.31e-3 * k) * FS)
        x[i: i + len(y)] = y
    c = Case(add_noise(x, FS, 6e6, snr, np.random.default_rng(seed), 1.0), FS, 1030e6, 6e6)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    return v, d, ladder(0.5, v, d)[0]


def _pymodes_uplink_icao(n: int, length: int) -> int:
    """junzis/pyModeS decoder/uplink.py uplink_icao (the shift register that takes the address out of an uplink message)."""
    poly, data, parity, address, top = 0xFFFA0480 << (length - 56), n >> 24, n & 0xFFFFFF, 0, 1 << (length - 25)
    for j in range(length):
        if data & top:
            data ^= poly
        data = (data << 1) | ((parity >> 23) & 1)
        parity <<= 1
        if j > length - 26:
            address = (address + ((data >> (length - 25)) & 1)) << 1
    return address >> 2 & 0xFFFFFF


def test_uplink_parity():
    rng = np.random.default_rng(1)
    for n in (32, 88):
        for address in (0xFFFFFF, 0x5A5A5A, 1):
            m = sy.uplink("".join(rng.choice(["0", "1"], n)), f"{address:024b}")
            assert _pymodes_uplink_icao(int(m, 2), n + 24) == address
            assert ssr_uplink.to_everybody(np.array([int(c) for c in m])) == (address == 0xFFFFFF)


@pytest.mark.parametrize("n", (32, 88))
def test_to_everybody_confirms_and_addressed_does_not(n):
    rng = np.random.default_rng(n)
    data = ("01011" if n == 32 else "10100") + "".join(rng.choice(["0", "1"], n - 5))
    v, d, lvl = _run([sy.pattern(FS, "S", rng, sy.uplink(data, "1" * 24))])
    assert lvl == Level.CONFIRMED and d.fields["mode_s_to_all"] == 1
    v, d, lvl = _run([sy.pattern(FS, "S", rng, sy.uplink(data, f"{0x123456:024b}"))] * 3)
    assert lvl == Level.VERIFIED and d.fields["mode_s_addressed"] == 3 and not d.ok and "123456" not in str(d.fields) + d.evidence + v.evidence


def test_mode_a_and_c_need_a_run():
    rng = np.random.default_rng(3)
    v1, _, l1 = _run([sy.pattern(FS, "A", rng)])
    v4, d4, l4 = _run([sy.pattern(FS, "AC"[k % 2], rng) for k in range(4)])
    assert v1.measurements["formats"] == {"A": 1} and l1 < Level.VERIFIED and l4 == Level.VERIFIED and d4.fields["formats"] == {"A": 2, "C": 2} and not d4.ok
    _, d, _ = _run([sy.pattern(FS, "A/C all-call", rng)] * 3)
    assert d.fields["formats"] == {"A/C all-call": 3}


def test_other_patterns_are_passed_over():
    t = np.arange(int(40e-6 * FS)) / FS * 1e6 - 1.0
    pair = sy.pulse(t, 0.0, 0.8) + sy.pulse(t, 2.0, 0.8)
    for y in (pair + sy.pulse(t, 13.0, 0.8), pair, pair + sy.pulse(t, 3.5, 16.25), sy.pulse(t, 0.0, 0.8) + sy.pulse(t, 12.0, 0.8)):
        v, d, lvl = _run([y.astype(complex)] * 4)
        assert "formats" not in v.measurements and d.fields["formats"] == {} and lvl < Level.VERIFIED
