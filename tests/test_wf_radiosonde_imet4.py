"""iMet-4 radiosonde: the packets against an independent coder, what constants, single packets and other senders of characters reach, rates and offsets, and no sonde's data in the output."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import imet as fr
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import radiosonde_imet4 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, resample_complex, speech_like
from tests._stages import foreign_case, noise_case

W = "radiosonde_imet4"
V, D = registry.verifier(W), registry.demodulator(W)


def run(text: str, snr=25.0, seed=0, idle=120):
    x = tx.carrier("1" * idle + text + "1" * idle, 48e3)
    em = emission(Case(add_noise(x, 48e3, 12.5e3, snr, np.random.default_rng(seed)), 48e3, 403.0e6, 12.5e3))
    v = V.verify(em)
    d = D.demod(em, v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


def test_the_packets_against_the_other_coder():
    rng = np.random.default_rng(0)
    for kind in fr.KINDS:
        for _ in range(20):
            p = tx.random_packet(rng, kind)
            assert fr.octets_of(p[1], p[2]) == len(p) and fr.check(p)
            i, b = int(rng.integers(2, len(p))), int(rng.integers(8))
            assert not fr.check(p[:i] + bytes([p[i] ^ 1 << b]) + p[i + 1:])
    assert fr.octets_of(0, 9) == fr.octets_of(6, 9) == fr.octets_of(3, 0) == 0


@pytest.mark.parametrize("value", [0, 255, 0x55, 1])
def test_a_constant_counts_nothing(value):
    p = tx.packet(2, bytes([value]) * 14)
    assert not fr.check(p)                                             # its CRC is right, and it is refused
    v, d, lvl = run(tx.line(p) * 4)
    assert not v.verified and lvl != Level.CONFIRMED and d.integrity_bits == 0 and not d.ok
    v, d, lvl = run(tx.line(bytes([value])) * 80)
    assert not v.verified and not d.ok


def test_one_packet_verifies_and_a_different_second_one_confirms():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        a, b = tx.line(tx.random_packet(rng, 2)), tx.line(tx.random_packet(rng, 4))
        v, d, lvl = run(a, seed=seed)
        assert len(v.events) == 1 and v.verified and -5 < v.log10_pfa < -4 and lvl == Level.VERIFIED and d.integrity_bits == 16
        v, d, lvl = run(a * 3, seed=seed)                                        # copies say what one says
        assert v.log10_pfa > -5 and lvl == Level.VERIFIED and d.integrity_bits == 16
        v, d, lvl = run(a + b, seed=seed)
        assert v.verified and v.log10_pfa < -5 and lvl == Level.CONFIRMED and d.integrity_bits == 32
        broken = b[:55] + ("0" if b[55] == "1" else "1") + b[56:]
        v, d, lvl = run(a + broken, seed=seed)
        assert lvl == Level.VERIFIED and d.n_ok == 1 and d.integrity_bits < 24


def test_other_senders_of_characters():
    """Text and random octets at 1200 baud in the same tones: not a sonde's packets."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        o = rng.integers(0, 256, 400) if seed % 2 else rng.integers(32, 127, 400)
        v, d, lvl = run(tx.line(bytes(int(x) for x in o)), seed=seed)
        assert v.attempted and not v.verified and not d.ok, v.evidence


def test_a_message_that_begins_like_a_packet_verifies_nothing_however_often_it_comes():
    """The audit of 2026-12-28, finding 5: a sender of Bell 202 characters whose messages begin with the octets 01 02. The same one twice reached 10^-4.4, verified, in 10 of 10; two different ones do as well by their framing alone. So
    "verified" asks for a packet whose check holds."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        msg = lambda: tx.line(bytes([1, 2]) + bytes(int(v) for v in rng.integers(0, 256, 30))) + "1" * 60                      # noqa: E731
        a, b, c = msg(), msg(), msg()
        for text in (a * 2, a * 4, a + b, a + b + c + a):
            v, d, lvl = run(text, seed=seed)
            assert not v.verified and lvl == Level.CANDIDATE and v.measurements["packets"] >= 2 and v.measurements["packets_checked"] == 0, v.evidence


def test_short_looks_reach_nothing():
    c = tx.SYNTH.case(np.random.default_rng(1), 25.0)
    for t in np.arange(0.0, 1.5, 0.1):
        x = c.iq[int(t * c.fs): int((t + 0.03) * c.fs)]
        v = V.verify(emission(Case(x, c.fs, c.fc_hz, c.bw_hz)))
        assert not v.verified


@pytest.mark.parametrize("fs,centre", [(192e3, 31e3), (1e6, -310e3), (2.5e6, 0.9e6)])
def test_off_the_centre_of_a_wider_record(fs, centre):
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    c = tx.SYNTH.case(np.random.default_rng(5), 60.0)
    x = resample_complex(c.iq, c.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * centre * np.arange(len(x)) / fs), fs, 12.5e3, 15.0, np.random.default_rng(6), p_on=1.0)
    fc = 403.0e6 + centre
    v = V.verify(em := Emission(source=SnippetSource(x, fs, 403.0e6), f_lo=fc - 7e3, f_hi=fc + 8e3))
    d = D.demod(em, v)
    assert v.verified and tx.SYNTH.check(c.truth, d) and d.integrity_bits >= 24, d.evidence
    assert abs(d.fields["channel_mhz"] - (fc + c.truth["f_off_hz"]) / 1e6) < 1.2e-3


def test_nothing_of_the_sonde_is_returned():
    c = tx.SYNTH.case(np.random.default_rng(2), 25.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert set(d.fields) <= {*D.open_fields, "fc_hz"} and set(d.fields["kinds"]) <= set(fr.KINDS.values())
    assert all("octets" not in h for h, _ in v.handoff["_packets"])       # not even handed on in memory
    assert len(json.dumps([d.fields, d.evidence, v.evidence, v.measurements, [e.stats for e in d.events]])) < 2000


def test_the_neighbours_voice_and_noise():
    for w in ("lmr_analog_nbfm", "p25_phase1", "dmr", "nxdn", "pocsag", "flex", "aprs_ax25_1200", "mdc1200", "radiosonde_rs41", "radiosonde_dfm"):
        for seed in range(3):
            v = V.verify(emission(foreign_case(W, w, np.random.default_rng(seed), 25.0)))
            assert v.attempted and not v.evidence.startswith("error") and not v.verified, (w, seed, v.evidence)
            r = registry.verifier(w).verify(emission(foreign_case(w, W, np.random.default_rng(seed), 25.0)))
            assert r.attempted and not r.evidence.startswith("error") and not r.verified, (w, seed, r.evidence)
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = np.exp(2j * np.pi * np.cumsum(3000 * speech_like(rng, 48e3, 2.0)) / 48e3).astype(np.complex64)
        assert not V.verify(emission(Case(add_noise(x, 48e3, 12.5e3, 25.0, rng), 48e3, 403.0e6, 12.5e3))).verified
        v = V.verify(emission(noise_case(W, rng)))
        assert v.attempted and not v.verified


def test_the_record():
    assert W in entry_by_id(load_library())["radiosonde_403"]["waveforms"]
