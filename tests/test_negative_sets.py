"""Negative sets: no verifier verifies and no demodulator passes on noise or on another waveform's frames.

For every waveform with a SYNTH test transmitter: its verifier, and its demodulator run on its own (no verifier
result, the full search), against
  * noise only: NOISE_FAST seeds in the quick set, NOISE_SLOW seeds with `-m slow`;
  * the synthetic frames of each of the other waveforms at 20 dB, centred on this waveform's channel (`-m slow`;
    one sample pair per source in the quick set).
Zero false verifications, zero false demodulator passes (ok), zero confirmations. A failure here is a bug in the
verifier or demodulator, not a test to loosen. The one exception is declared by the source's transmitter: frames that
ARE emissions of the target as well (`SYNTH.also_valid_as`: NAN and AWDL action frames are 802.11 non-HT PPDUs, which
the non-HT verifier rightly verifies) are not a negative case for that target.

    python -m pytest -m slow tests/test_negative_sets.py [-k dmr]
"""
from __future__ import annotations

import zlib

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import emission

from tests._stages import WAVEFORMS, foreign_case, noise_case, rides_on

NOISE_FAST, NOISE_SLOW = 3, 25


def _assert_negative(wid: str, case, what: str, signature_shared: bool = False):
    em = emission(case)
    v = registry.verifier(wid).verify(em)
    assert signature_shared or not v.verified, f"{wid} verified {what}: {v.evidence} (log10 Pfa {v.log10_pfa})"
    d = registry.demodulator(wid).demod(emission(case), None)
    assert not d.ok, f"{wid} demodulator passed on {what}: {d.evidence} ({d.integrity_bits:.1f} bits)"
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl < (Level.CONFIRMED if signature_shared else Level.VERIFIED)


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_noise_fast(wid):
    for i in range(NOISE_FAST):
        _assert_negative(wid, noise_case(wid, np.random.default_rng(500 + i)), f"noise seed {500 + i}")


@pytest.mark.slow
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_noise_many_seeds(wid):
    for i in range(NOISE_SLOW):
        _assert_negative(wid, noise_case(wid, np.random.default_rng(900 + i)), f"noise seed {900 + i}")


def overlap(target: str, source: str) -> bool:
    """A pair whose frames legitimately belong to both waveforms (an LTE-M cell is an LTE cell): declared by either
    test transmitter's `overlaps` tuple. Such a pair is not a negative; each declaring waveform tests the real
    boundary in its own tests/test_wf_<id>.py (e.g. lte_m must not confirm an LTE cell whose MIB names no SIB1-BR)."""
    return (target in getattr(registry.synth(source), "overlaps", ())) or (source in getattr(registry.synth(target), "overlaps", ()))


def _also(source: str) -> tuple:
    return tuple(getattr(registry.synth(source), "also_valid_as", ()))


def _pairs():
    return [(t, s) for t in WAVEFORMS for s in WAVEFORMS if s != t and not overlap(t, s) and t not in _also(s)]


@pytest.mark.slow
@pytest.mark.parametrize("target,source", _pairs())
def test_other_waveforms(target, source):
    if rides_on(source, target):
        pytest.skip(f"{source} frames are {target} packets")
    rng = np.random.default_rng(zlib.crc32(f"{target}<{source}".encode()))
    _assert_negative(target, foreign_case(target, source, rng, 20.0), f"{source} frames at 20 dB", rides_on(target, source))


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_other_waveforms_fast(wid):
    """One foreign source per target in the quick set (the next waveform in the list)."""
    others = [w for w in WAVEFORMS if w != wid and not overlap(wid, w) and wid not in _also(w)]
    if not others:
        pytest.skip("only one waveform has a test transmitter")
    src = others[WAVEFORMS.index(wid) % len(others)]
    if rides_on(src, wid):
        pytest.skip(f"{src} frames are {wid} packets")
    _assert_negative(wid, foreign_case(wid, src, np.random.default_rng(77), 20.0), f"{src} frames at 20 dB", rides_on(wid, src))
