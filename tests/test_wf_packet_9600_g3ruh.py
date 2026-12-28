"""AX.25 at 9600 bit/s behind the G3RUH scrambler: the descrambler against a shift register, the bound against random bits, constant words refused, short looks, rates and offsets, nothing
personal returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import hdlc
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS
from nacw.stage2_verify.waveforms import packet_9600_g3ruh as s2
from nacw.stage3_demod.waveforms import packet_9600_g3ruh as d3
from nacw.synth.waveforms import packet_9600_g3ruh as tx
from nacw.synth.waveforms._base import Case, add_noise, check_sequence, emission, line_bits, noise_only, resample_complex

from tests._stages import foreign_case

W = "packet_9600_g3ruh"
V, D = registry.verifier(W), registry.demodulator(W)
FLAG = list(hdlc.FLAG)


def both(iq, fs=50e3, off=0.0):
    c = Case(iq, fs, 435.5e6 + off, 16e3)
    v = V.verify(emission(c))
    return v, D.demod(emission(c), v)


def confirmed(d) -> bool:
    return bool(d.ok and d.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS)


def keyed(line, snr=25.0, seed=0, pad=0.004, state=12345):
    """A line behind the scrambler, on the air with noise before and after it."""
    x = tx.modulate(tx.scramble(line, state), 50e3)
    z = np.zeros(int(pad * 50e3), np.complex64)
    return add_noise(np.concatenate([z, x, z]), 50e3, 16e3, snr, np.random.default_rng(seed), 1.0)


def raw_line(octets: bytes, flags=60):
    """Flags, stuffed octets as they are (no check added), flags; NRZI."""
    bits, ones = [], 0
    for v in octets:
        for j in range(8):
            bits.append((v >> j) & 1)
            ones = ones + 1 if bits[-1] else 0
            if ones == 5:
                bits.append(0)
                ones = 0
    level, out = 1, []
    for b in FLAG * flags + bits + FLAG * 3:
        level = level if b else 1 - level
        out.append(level)
    return out


def test_descrambler_undoes_a_shift_register_in_either_polarity():
    rng = np.random.default_rng(1)
    data = [int(b) for b in rng.integers(0, 2, 500)]
    level, line = 1, []
    for b in data:
        level = level if b else 1 - level
        line.append(level)
    sent = np.array([tx.scramble(line, 777)], np.uint8)
    for s in (sent, sent ^ 1):
        assert s2.descrambled(s)[0].tolist() == data[s2.MEMORY:]


def test_a_run_of_flags_is_as_rare_as_the_bound_says(monkeypatch):
    """Runs of two flags in random line bits: 2^-16 a place."""
    monkeypatch.setattr(s2, "RUN", 2)
    rng = np.random.default_rng(2)
    n = places = 0
    for _ in range(40):
        line = rng.integers(0, 2, (64, 6018)).astype(np.uint8)
        n += len(s2.flag_runs(s2.descrambled(line), line, np.full(64, 6000)))
        places += 64 * 6000
    assert 0.6 * places / 65536 < n < 1.4 * places / 65536
    assert s2.run_log10_p(6) == pytest.approx(-47 * np.log10(2)) and s2.frame_log10_p(0) < s2.frame_log10_p(2) < -8.5


def test_runs_are_counted_whole():
    """Runs of 5 to 40 flags between random bits: found from RUN flags on, each at its place with its number."""
    rng = np.random.default_rng(8)
    for k in (5, 6, 7, 9, 15, 40):
        data = [int(b) for b in rng.integers(0, 2, 101)] + [1] * 9 + FLAG * k + [1] * 9 + [int(b) for b in rng.integers(0, 2, 200)]
        level, line = 1, []
        for b in data:
            level = level if b else 1 - level
            line.append(level)
        s = np.array([tx.scramble(line, 4242)], np.uint8)
        assert s2.flag_runs(s2.descrambled(s), s, np.array([s.shape[1] - s2.MEMORY])) == ([(0, 110 - s2.MEMORY, k)] if k >= s2.RUN else [])


def test_a_line_that_repeats_after_eight_bits_is_no_run_of_flags():
    rows = np.array([[(v >> (j % 8)) & 1 for j in range(600)] for v in range(256)], np.uint8)
    bits = s2.descrambled(rows)
    word = np.array(FLAG * 60, np.uint8)
    assert any((bits[:, k: k + 480] == word).all(axis=1).any() for k in range(8)), "no such line: the guard would be idle"
    assert s2.flag_runs(bits, rows, np.full(256, 582)) == []


def test_constant_and_zero_frames_are_refused():
    """What the check gives on a constant word: an all-zero frame fails it; a repeated octet with a check computed for it passes it, and has no address field."""
    assert hdlc.fcs(bytes(40)) != 0
    for octets in (bytes(42), *(bytes([v]) * 40 + check_sequence(bytes([v]) * 40) for v in (0x00, 0x40, 0x82, 0x55, 0xFF, 0xAA)), (bytes([0x40] * 6 + [0x60]) * 2 + b"\x03\xf0" + b"\x40" * 30)):
        v, d = both(keyed(raw_line(octets, flags=3)))
        assert not v.verified and not d.ok, (octets[:3], v.evidence)
        v, d = both(keyed(raw_line(octets)))                      # behind 60 flags: the flags verify, nothing confirms
        assert v.verified and not d.ok and v.measurements["frames"] == 0


def test_flags_alone_verify_and_never_confirm():
    v, d = both(keyed(raw_line(b"", 40), pad=0.0)[: int(0.025 * 50e3)])
    assert v.verified and not d.ok and v.measurements["flag_runs"], v.evidence


@pytest.mark.parametrize("ms", (20, 30))
def test_a_stored_look_of_20_to_30_ms(ms):
    """A look holds a frame only if it holds all of it: 18 octets do, four flags in front of them (the descrambler needs 18 bits before the last flag); the beginning of a long one verifies by its address field."""
    n = int(ms * 1e-3 * 50e3)
    rng = np.random.default_rng(3)
    short = keyed(line_bits(tx.frame(rng, "UI", 0), 4, 1), pad=0.0)
    assert len(short) <= n + 100
    v, d = both(np.concatenate([short, noise_only(max(n - len(short), 0), rng) * 0.05]))
    assert v.verified and confirmed(d) and d.fields["octets"] == [18], (v.evidence, d.evidence)
    v, d = both(keyed(line_bits(tx.frame(rng, "UI", 200), 4, 1), pad=0.0)[:n])
    assert v.verified and not d.ok, v.evidence


@pytest.mark.parametrize("fs", (50e3, 250e3, 1e6))
@pytest.mark.parametrize("off", (-3e3, 0.0, 3e3))
def test_rates_and_offsets(fs, off):
    """Several sample rates, the box up to 3 kHz off the carrier (the Doppler shift that a measured box leaves)."""
    c = tx.SYNTH.case(np.random.default_rng(5), 18.0)
    v, d = both(resample_complex(c.iq, 50e3, fs), fs, off)
    assert v.verified and confirmed(d) and tx.SYNTH.check(c.truth, d), (v.evidence, d.evidence)


def test_noise():
    rng = np.random.default_rng(6)
    for _ in range(60):
        v, d = both(noise_only(50000, rng))
        assert not v.verified and not d.ok


@pytest.mark.parametrize("src", ("aprs_ax25_1200", "lmr_analog_nbfm", "dmr", "nxdn", "p25_phase1", "ysf_c4fm", "dstar", "pocsag", "ais"))
def test_neighbours_both_ways(src):
    other, dem = registry.verifier(src), registry.demodulator(src)
    for seed in range(6):
        em = emission(foreign_case(W, src, np.random.default_rng(seed), 25.0))
        v = V.verify(em)
        assert not v.verified and not D.demod(em, v).ok, v.evidence
        em = emission(foreign_case(src, W, np.random.default_rng(seed), 25.0))
        v = other.verify(em)
        assert not v.verified, v.evidence
        assert dem is None or not confirmed(dem.demod(em, v))


def test_flags_in_front_of_a_damaged_address_still_count():
    e = V.verify(emission(tx.SYNTH.case(np.random.default_rng(3), 20.0))).events[0]
    assert e.kind == "frame" and e.stats["flags"] >= 40
    e.log10_p = s2.frame_log10_p(2)
    assert V.bound_events([e], {"n": 1e7}) < -80
    e.stats["flags"] = 1
    assert V.bound_events([e], {"n": 1e7}) > -4


def test_nothing_personal_is_returned():
    for seed in range(10):
        c = tx.SYNTH.case(np.random.default_rng(seed), 20.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert confirmed(d) and tx.SYNTH.check(c.truth, d) and d.n_ok == len(c.truth["kinds"])
        shown = str(d.fields) + d.evidence + v.evidence + str(v.measurements) + str([(e.identity, e.group, e.stats) for e in d.events + v.events])
        assert "KQ" not in shown and "WQ" not in shown and set(d.fields) <= {*D.open_fields, "fc_hz"}


def test_kinds():
    rng = np.random.default_rng(4)
    for k in tx.CONTROL:
        f = tx.frame(rng, k, 5, 2) + b"\0\0"
        assert d3.kind(np.frombuffer(f, np.uint8), len(f)) == k
    assert d3.kind(np.zeros(40, np.uint8), 40) == "none"
