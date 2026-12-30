"""433 MHz sensor telemetry: the repeats, the checks, what each is worth, and what must not pass.

    python -m pytest -q tests/test_wf_sensor_telemetry_433.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.library import load_library
from nacw.core.types import Level
from nacw.pipeline.cascade import run_stages
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import sensor_telemetry_433 as s2
from nacw.stage3_demod.waveforms import sensor_telemetry_433 as s3
from nacw.synth.waveforms import sensor_telemetry_433 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, resample_complex
from tests.test_negative_sets import foreign_case

ID = "sensor_telemetry_433"


def synth(kind, transmissions=3):
    s = sy.SensorTelemetrySynth()
    s.kind, s.transmissions = kind, transmissions
    return s


def run(x, fs=400e3, snr=25.0, seed=0, bw=50e3):
    x = np.concatenate([np.zeros(4000, np.complex64), np.asarray(x, np.complex64), np.zeros(4000, np.complex64)])
    return run_stages(ID, emission(Case(add_noise(x, fs, bw, snr, np.random.default_rng(seed)), fs, 433.92e6, bw, {}, snr)))


def level(v, d):
    return ladder(0.5, v, d)[0]


def train(kind, frames, copies):
    parts = []
    for b in frames:
        parts += [sy.keyed(sy.pulses(kind, list(b), copies), 400e3), np.zeros(40000, np.complex64)]
    return np.concatenate(parts)


# ------------------------------------------------------------------------------------------------ round trip
@pytest.mark.parametrize("kind,bits", [("acurite_txr", None), ("lacrosse_tx141th", 40), ("lacrosse_tx141w", 64), ("ambient_f007th", 65), ("inkbird_ith20r", 144)])
@pytest.mark.parametrize("snr", [10.0, 15.0, 30.0])
def test_three_different_frames_confirm(kind, bits, snr):
    s = synth(kind)
    for seed in range(3):
        c = s.case(np.random.default_rng(seed), snr)
        v, d = run_stages(ID, emission(c))
        assert v.verified and v.measurements["coding"] == {"ambient_f007th": "MC", "inkbird_ith20r": "FSK"}.get(kind, "PWM") and s.check(c.truth, d)
        if kind == "acurite_txr":                                             # its check is a plain sum: likely, not proven
            assert level(v, d) == Level.VERIFIED and d.integrity_bits == 0 and d.fields["likely_format"] == kind
        else:                                                                 # (three 8-bit checks: a chance second reading of a frame costs them the confirmation)
            assert level(v, d) == Level.CONFIRMED or kind != "inkbird_ith20r" and d.integrity_bits < 24
        assert d.fields["frame_bits"] == ([bits] if bits else c.truth["frame_bits"])


@pytest.mark.parametrize("rate,off", [(1e6, 180e3), (5e6, -1.4e6), (12.5e6, 3.1e6)])
def test_off_centre_in_a_wider_recording(rate, off):
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    c = synth("lacrosse_tx141w", 4).case(np.random.default_rng(4), 60.0, f_off_hz=0.0)
    x = resample_complex(c.iq, c.fs, rate)
    x = add_noise(x * np.exp(2j * np.pi * off * np.arange(len(x)) / rate), rate, 50e3, 20.0, np.random.default_rng(1))
    f = 433.92e6
    v, d = run_stages(ID, Emission(source=SnippetSource(x, rate, f - off), f_lo=f - 30e3, f_hi=f + 30e3, snr_db=20.0))
    assert v.verified and level(v, d) == Level.CONFIRMED
    e = v.events[0]
    assert abs(e.fc - f) < 500


def test_a_gap_coded_frame_without_a_check_stops_at_verified():
    c = synth("ppm").case(np.random.default_rng(2), 20.0)
    v, d = run_stages(ID, emission(c))
    assert v.verified and v.measurements["coding"] == "PPM" and v.measurements["frame_bits"] == 36 and v.measurements["copies"] == 7
    assert not d.ok and level(v, d) == Level.VERIFIED


# ------------------------------------------------------------------------------------------------ what a repeat and a check are worth
def test_equal_frames_are_one_frame():
    """Four transmissions of one frame: the bound and the bits of one."""
    b = sy.tx141w_frame(np.random.default_rng(3))
    v1, d1 = run(train("lacrosse_tx141w", [b], 4))
    v4, d4 = run(train("lacrosse_tx141w", [b] * 4, 4))
    assert v1.verified and v4.verified and v4.measurements["transmissions"] == 4 and len({e.emission for e in v4.events}) == 4
    assert v4.log10_pfa >= v1.log10_pfa                                      # the larger search, the same evidence
    assert d1.integrity_bits == d4.integrity_bits == 8.0 and d4.fields["distinct_frames"] == 1
    assert level(v4, d4) == Level.VERIFIED


def test_three_la_crosse_frames_confirm_and_no_number_of_tower_frames():
    r = np.random.default_rng(5)
    v, d = run(train("acurite_txr", [sy.acurite_frame(r) for _ in range(2)], 3))
    assert d.integrity_bits == 0.0 and level(v, d) == Level.VERIFIED and d.fields["distinct_frames"] == 2
    f = [sy.tx141th_frame(r) for _ in range(3)]
    v, d = run(train("lacrosse_tx141th", f[:2], 12))
    assert d.integrity_bits == 16.0 and level(v, d) == Level.VERIFIED
    v, d = run(train("lacrosse_tx141th", f, 12))
    assert d.integrity_bits == 24.0 and level(v, d) == Level.CONFIRMED


def foreign_sum(rng, n: int):
    """Two reports of another maker's sensor: random identity, two octets of measurement that change, a plain sum last; drawn until both have AcuRite's type, length and parity."""
    while True:
        a = rng.integers(0, 256, n - 1)
        b = a.copy()
        b[rng.integers(3, n - 1, 2)] = rng.integers(0, 256, 2)
        f = [np.unpackbits(np.r_[o, o.sum() & 255].astype(np.uint8)) for o in (a, b)]
        if not np.array_equal(*f) and all(s3.check("acurite_txr", x) for x in f):
            return f


def test_a_remote_control_verifies_as_what_it_is():
    """The audit's finding 7: a gate remote of 40 bits repeats one frame. The label of the record says remote; so do name and evidence now, and none of them says sensor alone."""
    b = np.random.default_rng(1).integers(0, 2, 40)
    row = [(800 if v else 400, 1200 - (800 if v else 400)) for v in b]
    row[-1] = (row[-1][0], row[-1][1] + 6000)
    v, d = run(sy.keyed(row * 5, 400e3))
    assert level(v, d) == Level.VERIFIED
    for text in (s2.VERIFIER.name, s3.DEMODULATOR.name, s2.VERIFIER.signature, v.evidence):
        assert "sensor telemetry" not in text and "keyed frame" in text or "frame sent" in text
    assert "remote control or a sensor" in v.evidence and "remote control or sensor" in s2.VERIFIER.name


@pytest.mark.parametrize("octets", (7, 8))
def test_another_makers_sum_confirms_nothing(octets):
    """The audit of 2026-12-28, finding 1: 250 / 500 us in 700 us, three copies a report, two reports: it was confirmed as acurite_txr with 24.0 bits."""
    f = foreign_sum(np.random.default_rng(octets), octets)

    def report(bits):
        pg = []
        for _ in range(3):
            row = [(500 if x else 250, 700 - (500 if x else 250)) for x in bits]
            row[-1] = (row[-1][0], row[-1][1] + 5000)
            pg += [(700, 700)] * 2 + row
        return sy.keyed([(p * 0.97, g * 0.97) for p, g in pg], 400e3)
    v, d = run(np.concatenate([report(f[0]), np.zeros(60000), report(f[1])]), snr=20.0)
    assert v.verified and level(v, d) == Level.VERIFIED and d.integrity_bits == 0 and not d.variant
    assert d.fields["likely_format"] == "acurite_txr" and "likely" in d.evidence


def test_two_inkbird_frames_confirm_and_a_repeat_of_one_does_not():
    r = np.random.default_rng(11)
    a, b = sy.inkbird_frame(r), sy.inkbird_frame(r)
    gap = np.zeros(20000, np.complex64)
    v, d = run(np.concatenate([sy.fsk(a, 400e3), gap, sy.fsk(a, 400e3)]))
    assert v.verified and d.integrity_bits == 16.0 and level(v, d) == Level.VERIFIED
    v1, _ = run(sy.fsk(a, 400e3))
    assert v.log10_pfa >= v1.log10_pfa
    v, d = run(np.concatenate([sy.fsk(a, 400e3), gap, np.conj(sy.fsk(b, 400e3))]))                          # (either polarity)
    assert d.integrity_bits == 32.0 and level(v, d) == Level.CONFIRMED and d.fields["formats"] == {"inkbird_ith20r": 2}
    c = np.zeros(144, np.uint8)
    c[:24] = a[:24]
    assert s3.check("inkbird_ith20r", c) is None                             # nothing but the constant octets


def test_other_links_with_the_same_sync():
    """AA 2DD4 is a radio chip's default: forty packets with other content behind it verify nothing."""
    r = np.random.default_rng(12)
    x = np.concatenate([np.concatenate([sy.fsk(r.integers(0, 2, 144), 400e3), np.zeros(4000, np.complex64)]) for _ in range(40)])
    v, d = run(x)
    assert not v.verified and not (d is not None and d.ok)


def test_numbered_copies_are_worth_nothing_either():
    b = sy.acurite_frame(np.random.default_rng(6), 0x38)
    o = np.packbits(b).astype(int)
    rows = []
    for k in range(3):                                                       # the copy number in octet 0, the sum follows
        p = o.copy()
        p[0] = p[0] & 0xCF | k << 4
        p[-1] = p[:-1].sum() & 0xFF
        rows.append([int(v) for v in np.unpackbits(p.astype(np.uint8))])
    x = np.concatenate([sy.keyed(sy.pulses("acurite_txr", w, 1), 400e3) for w in rows])
    v, d = run(x)
    assert v.verified and v.measurements["copies_numbered"] and v.measurements["copies"] == 3
    assert d.fields["distinct_frames"] == 3 and d.integrity_bits == 0      # (a sum and parity are worth nothing, numbered or not)


def test_a_constant_passes_no_check():
    for fmt, n in (("acurite_txr", 56), ("acurite_txr", 64), ("lacrosse_tx141th", 40), ("lacrosse_tx141w", 64), ("ambient_f007th", 48), ("inkbird_ith20r", 144)):
        assert s3.check(fmt, np.zeros(n, np.uint8)) is None and s3.check(fmt, np.ones(n, np.uint8)) is None
    assert s3.digest([0, 0, 0, 0]) == 0                                      # what it would have passed
    assert s2.log10_agreement(np.zeros(40)) == s2.log10_agreement(np.ones(40)) == s2.log10_agreement(np.arange(40) % 2) == 0.0
    assert s2.log10_agreement(np.tile([1, 1, 0, 1, 0, 0, 0, 1], 5)) == 0.0


def test_random_frames_pass_as_often_as_the_check_says():
    r = np.random.default_rng(7)
    b = r.integers(0, 2, (60000, 40)).astype(np.uint8)
    n = sum(s3.check("lacrosse_tx141th", x) is not None for x in b)
    assert 170 < n < 300                                                     # 234 expected at 2^-8
    b = r.integers(0, 2, (60000, 48)).astype(np.uint8)
    b[:, :8] = [0, 1, 0, 0, 0, 1, 0, 1]
    assert 170 < sum(s3.check("ambient_f007th", x) is not None for x in b) < 300


# ------------------------------------------------------------------------------------------------ what must not pass
def test_square_wave_keyed_carrier_and_morse():
    r = np.random.default_rng(8)
    n = 400
    for pg in ([(306, 306)] * n, [(220, 392)] * n, [(408, 204)] * n, [(500, 2000)] * 150, [(220, 392), (408, 204)] * (n // 2), [(500, 500)] * n, [(1000, 1000)] * n, [(500, 1000), (1000, 500)] * (n // 2), [(300000, 100000)] * 2):
        v, d = run(sy.keyed(pg, 400e3))
        assert not v.verified and not (d is not None and d.ok), (pg[0], v.evidence)
    dots = [(60000 * (3 if q else 1), 60000 * (3 if g else 1)) for q, g in r.integers(0, 2, (12, 2))]        # 20 words a minute
    v, d = run(sy.keyed(dots * 3, 400e3))
    assert not v.verified


def test_frames_that_do_not_repeat_and_unpublished_lengths():
    r = np.random.default_rng(9)
    x = np.concatenate([sy.keyed(sy.pulses("lacrosse_tx141th", [int(b) for b in r.integers(0, 2, 40)], 1), 400e3) for _ in range(12)])
    v, d = run(x)
    assert not v.verified and v.search["n"] > 50 and level(v, d) < Level.CONFIRMED
    v, _ = run(train("ppm", [r.integers(0, 2, 29)], 8))
    assert not v.verified


def test_noise():
    for s in range(20):
        c = Case(noise_only(400000, np.random.default_rng(s)), 400e3, 433.92e6, 50e3, {}, 0.0)
        v, d = run_stages(ID, emission(c))
        assert not v.verified and not (d is not None and d.ok)


NEIGHBOURS = ("lmr_analog_nbfm", "dmr", "p25_phase1", "aprs_ax25_1200", "lora_us915", "itron_ert", "pocsag", "ysf_c4fm", "dstar")


@pytest.mark.parametrize("other", NEIGHBOURS)
def test_neighbours_both_ways(other):
    """The 70 cm band's own emissions, chirps and the other keyed telemetry: neither takes the other."""
    for seed in range(3):
        for target, source in ((ID, other), (other, ID)):
            v, d = run_stages(target, emission(foreign_case(target, source, np.random.default_rng(seed), 25.0)))
            assert not v.verified, (target, source, seed, v.evidence)
            assert d is None or level(v, d) < Level.VERIFIED, (target, source, seed, d.evidence)


def test_the_record_and_what_is_never_returned():
    e = next(e for e in load_library()["entries"] if e["id"] == "ism_433")
    assert e["waveforms"] == [ID] and e["freq_ranges_hz"] == [[433.05e6, 434.79e6]]
    v, d = run(train("acurite_txr", [sy.acurite_frame(np.random.default_rng(i)) for i in range(2)], 3))
    assert set(d.fields) - {"fc_hz"} == set(s3.DEMODULATOR.open_fields)
    assert all(not e.identity for e in (v.events or []) + (d.events or []))
    assert set(v.measurements) == {"transmissions", "coding", "short_us", "long_us", "bit_rate_bps", "frame_bits", "copies", "copies_numbered", "distinct_frames", "carrier_offset_hz"}


def test_end_to_end_in_a_recording_with_a_box_on_every_pulse(tmp_path):
    """12.5 MSps centred 3 MHz off: the look-up reaches the id, and boxes shorter than a transmission are its own."""
    import csv

    from nacw.cli import main
    from tools import wave3c_scene
    wave3c_scene.build(tmp_path / "x", 12.5e6, 437e6, 1.2, 20.0, 1, scene=[(ID, 433.92e6, None), ("dmr", 442.5e6, None)], name="s433")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    rows = {round(float(r["fc_hz"]) / 1e6, 1): r for r in csv.DictReader(open(tmp_path / "r" / "lut_regions.csv"))}
    assert rows[433.9]["level"] == "confirmed" and rows[433.9]["variant"] == "lacrosse_tx141w" and rows[442.5]["decoded"] == "dmr"
    boxes = [r for r in csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")) if float(r["f_hi_hz"]) < 435e6]
    assert len(boxes) > 200 and sum(r["level"] == "verified" and r["waveform"] == ID for r in boxes) > 0.6 * len(boxes)
