"""ism900_fhss_beacon_a, the unidentified 9.6 kBd FHSS beacon of ISM 900: what the registry-driven stage tests do not cover.

  * the check: the device CRC equals the test transmitter's bit-serial CRC, the preset map is a bijection, a packet's
    implied preset is the one it was sent with, the measured table differences (0xC0C1, 0xC181) hold;
  * the stuffing: destuff_rows (device form) equals the string form, and undoes the transmitter's;
  * a system with another preset confirms (the preset is recovered, not assumed);
  * genuine preamble + sync around random bodies (the structured negative of the identity check): nothing confirms, as a
    whole, per box, and no identity is confirmed;
  * the identity-linked figures of one packet (the arithmetic of the module docstrings);
  * the batched entry equals the per-cut search; NumPy against CuPy (gpu);
  * the real ISM 900 looks (data): one preset shared by most packets of every look, the same in every look (the value
    itself is a system identity: not written here).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from nacw.core import fhss_beacon as fb
from nacw.core import registry
from nacw.core.backend import gpu_available
from nacw.core.tracks import Region
from nacw.core.types import Event, Level
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.synth.waveforms import ism900_fhss_beacon_a as sy_mod
from nacw.synth.waveforms._base import emission

WID = "ism900_fhss_beacon_a"
SY = registry.synth(WID)
VER = registry.verifier(WID)
DEM = registry.demodulator(WID)


def test_check_matches_the_transmitter_and_the_measured_differences():
    rng = np.random.default_rng(0)
    fields = rng.integers(0, 65536, 300)
    presets = rng.integers(0, 65536, 300)
    for f, p in zip(fields, presets):
        assert fb.crc16_a001(bytes([f >> 8, f & 255]), int(p)) == sy_mod.crc16_bitwise(bytes([f >> 8, f & 255]), int(p))
    dev = fb.crc16_a001_words(fields.astype(np.uint32), presets.astype(np.uint32), np)
    assert all(int(d) == fb.crc16_a001(bytes([f >> 8, f & 255]), int(p)) for d, f, p in zip(dev, fields, presets))
    got = fb.implied_preset(fields.astype(np.uint32), dev, np)
    assert np.array_equal(got, presets.astype(np.uint32))
    a, b, c = (fb.crc16_a001(bytes([0xFC, x]), 0x1234) for x in (0xEF, 0xEE, 0xED))
    assert a ^ b == 0xC0C1 and a ^ c == 0xC181


def test_destuff_rows_equals_the_string_form():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(200):
        body = "".join(rng.choice(["0", "1", "11111111", "00000000"], size=10))[:32].ljust(32, "0")
        rows.append(sy_mod.stuffed(body, fb.SYNC)[:fb.RAW_BODY].ljust(fb.RAW_BODY, "0"))
    bits = np.array([[int(c) for c in r] for r in rows], np.uint8)
    out, kept = fb.destuff_rows(bits)
    for r, o, k in zip(rows, out, kept):
        want = fb.destuff(r)
        assert "".join(str(int(x)) for x in o[:k]) == want
    assert fb.destuff(fb.stuff("1111111100001100")) == "1111111100001100"
    assert sy_mod.stuffed("1111111100001100", fb.SYNC) == fb.stuff("1111111100001100")


@pytest.mark.parametrize("seed", range(4))
def test_another_preset_confirms(seed):
    case = SY.case(np.random.default_rng(500 + seed), 15.0)
    v = VER.verify(emission(case))
    d = DEM.demod(emission(case), v)
    level, _, _ = ladder(0.5, v, d)
    assert level == Level.CONFIRMED and SY.check(case.truth, d)
    assert DEM.confirmed_identities(d.events, d.search) == {case.truth["preset"]: case.truth["preset"]}
    assert f"{case.truth['preset']:04X}" not in d.evidence.upper()        # the identity stays out of the evidence text


class _RandomBodies(sy_mod.FhssBeaconSynth):
    """Genuine preamble + sync, then a random 16-bit field and a random 16-bit check per packet (stuffed as on air)."""

    duration_s = 1.0

    def frames(self, rng):
        n_slots = int(self.duration_s / fb.SLOT_S) - 1
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        for s in range(n_slots):
            k = int(rng.choice(sy_mod.K_SET))
            body = f"{int(rng.integers(0, 65536)):016b}{int(rng.integers(0, 65536)):016b}" + "0" * 12
            bits = fb.PREAMBLE + fb.SYNC + sy_mod.stuffed(body, fb.SYNC)
            x = sy_mod.fsk(bits, self.fs, fb.RATE, 20e3, fb.LEAD_S, float(rng.uniform(0, 2 * np.pi)))
            x = x * np.exp(2j * np.pi * (fb.GRID_F0 + k * fb.GRID_STEP - self.fc_hz) / self.fs * np.arange(len(x))).astype(np.complex64)
            n0 = int((0.002 + s * fb.SLOT_S) * self.fs)
            m = min(len(x), len(buf) - n0)
            buf[n0: n0 + m] += x[:m]
        return buf, {"n_packets": n_slots}


ROW, BIN, FRAME = 51.2e-6, 30e3, 512 * 51.2e-6


@pytest.mark.parametrize("seed", range(int(os.environ.get("NACW_BEACON_NEG_SEEDS", "6"))))
def test_genuine_sync_random_bodies_never_confirm(seed):
    src = _RandomBodies()
    case = src.case(np.random.default_rng(900 + seed), 20.0)
    v = VER.verify(emission(case))
    assert v.verified and v.measurements["packets"] >= case.truth["n_packets"] - 1     # the sync is genuine: located
    for d in (DEM.demod(emission(case), v), DEM.demod(emission(case))):
        level, _, _ = ladder(0.5, v, d)
        assert level < Level.CONFIRMED, d.evidence
        assert DEM.confirmed_identities(d.events, d.search) == {}
        for e in d.events:                                  # every packet in a box of its own
            bits, ok, _ = DEM.check_events([e], d.search)
            assert bits < CONFIRM_MIN_INTEGRITY_BITS
        # any two packets that happen to share a preset (2^-16 per pair) stay below the confirmation line
        bits, _, _ = DEM.check_events(d.events, d.search)
        assert bits < CONFIRM_MIN_INTEGRITY_BITS


def test_one_linked_packet_the_arithmetic():
    """A packet under a preset confirmed elsewhere: joint form, 16 - log2 p - log2 N (module docstring); the same packet
    under two known presets falls below the floor and counts its check alone."""
    p = {"log10_p": float(fb.log10_pattern_p([0])[0]), "preset": 7, "field": 0xFCF0, "k": 40, "f_hz": 915e6, "t": 0.1,
         "complete": True, "errors": 0}
    e = Event(0.1, 0.11, 915e6 - 6e4, 915e6 + 6e4, log10_p=p["log10_p"], group=7, stats={"packet": p})
    N = 12_600_000
    bits, ok, _ = DEM.check_linked([e], {"windows": N, "tried": 30}, {7: 7}, 1)
    assert ok and abs(bits - (16 + 63 - math.log2(N))) < 1e-6
    bits2, _, _ = DEM.check_linked([e], {"windows": N, "tried": 30}, {7: 7, 9: 9}, 2)
    assert abs(bits2 - (16 - math.log2(30))) < 1e-6 and bits2 < CONFIRM_MIN_INTEGRITY_BITS
    lp = VER.bound_linked([e], {"n": N}, {7: 7}, 1)
    assert abs(lp - (math.log10(N) + p["log10_p"] - 16 * math.log10(2))) < 1e-9
    assert VER.bound_linked([e], {"n": N}, {8: 8}, 1) is None


def test_own_agreement_arithmetic():
    """k distinct packets on one preset among n complete ones: 16 (k - 1) - log2 C(n, k)."""
    evs = [Event(0, 0, 0, 0, group=3, stats={"packet": {"preset": 3, "field": i}}) for i in range(4)]
    evs += [Event(0, 0, 0, 0, group=100 + i, stats={"packet": {"preset": 100 + i, "field": 50 + i}}) for i in range(6)]
    bits, ok, _ = DEM.check_events(evs, {"tried": 10})
    assert ok and abs(bits - (48 - math.log2(math.comb(10, 4)))) < 1e-9
    assert DEM.check_events(evs[:1], {"tried": 10}) == (0.0, False, False)


def test_verify_rows_equals_each_row_alone():
    """The batched contract: verify_rows / demod_rows over several cuts equal verify_iq / demod_iq on each cut alone (rows
    of different lengths share a call; the memo is off so every row is computed)."""
    from nacw.core.types import StageRow
    from nacw.stage2_verify.waveforms import ism900_fhss_beacon_a as s2
    old = s2.CACHE
    s2.CACHE = False
    try:
        cases = [SY.case(np.random.default_rng(700 + i), 12.0) for i in range(3)]
        X = [c.iq[: len(c.iq) - 1000 * i] for i, c in enumerate(cases)]
        rows = [StageRow(emission(c), SY.fc_hz, 0.0, len(x)) for c, x in zip(cases, X)]
        many = VER.verify_rows(X, SY.fs, rows)
        for x, r in zip(X, many):
            one = VER.verify_iq(x, SY.fs, SY.fc_hz)
            assert (r.verified, r.log10_pfa, r.search, len(r.events)) == (one.verified, one.log10_pfa, one.search, len(one.events))
            assert [(e.t0, e.f_lo, e.group) for e in r.events] == [(e.t0, e.f_lo, e.group) for e in one.events]
        drows = [StageRow(row.em, row.fc, 0.0, row.n_valid, ver=v) for row, v in zip(rows, many)]
        dm = DEM.demod_rows(X, SY.fs, drows)
        for x, d, v in zip(X, dm, many):
            one = DEM.demod_iq(x, SY.fs, SY.fc_hz, v)
            assert (d.ok, d.integrity_bits, d.search) == (one.ok, one.integrity_bits, one.search)
        bare = [StageRow(row.em, row.fc, 0.0, row.n_valid) for row in rows]          # no handoff: searched in one batch
        for x, d in zip(X, DEM.demod_rows(X, SY.fs, bare)):
            one = DEM.demod_iq(x, SY.fs, SY.fc_hz)
            assert (d.ok, d.integrity_bits, d.search) == (one.ok, one.integrity_bits, one.search)
    finally:
        s2.CACHE = old


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("NACW_TEST_GPU", "1") == "0" or not gpu_available(), reason="no GPU")
def test_numpy_and_cupy_agree():
    import cupy as cp
    from nacw.stage2_verify.waveforms import ism900_fhss_beacon_a as s2
    for i in range(3):
        c = SY.case(np.random.default_rng(800 + i), 8.0)
        h, nwh, _ = s2.search(c.iq, SY.fs, SY.fc_hz)
        g, nwg, _ = s2.search(cp.asarray(c.iq), SY.fs, SY.fc_hz)
        assert nwh == nwg
        assert [(p["k"], p["field"], p["preset"], p["errors"]) for p in h] == [(p["k"], p["field"], p["preset"], p["errors"]) for p in g]
        assert max((abs(a["t"] - b["t"]) for a, b in zip(h, g)), default=0.0) < 1e-9


OTA = Path("/srv/shared/Datasets/ARGUS/OOD_captures")
LOOKS = ["OTA/n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "OTA/n320_ism900_914-926MHz_narrow_c920M_r12p5M_g60_ch1",
         "lut_sweep_2026-11-10/n320_ism_900_generic_899.64-930.36MHz_c915M_r30p72M_g60_ch1",
         "lut_sweep_2026-11-10/n320_ism_900_generic_narrow_913.75-926.25MHz_c920M_r12p5M_g60_ch1"]


@pytest.mark.data
@pytest.mark.slow
def test_real_looks_one_system():
    from nacw.core.capture import CaptureIQ
    from nacw.core.types import Emission
    presets = []
    for rel in LOOKS:
        stem = rel.split("/")[1]
        meta = OTA / rel / f"{stem}.sigmf-meta"
        if not meta.exists():
            pytest.skip("captures not mounted")
        m = json.loads(meta.read_text())
        g = m["global"]
        cap = CaptureIQ(meta.with_suffix(".sigmf-data"), g["core:datatype"], g["core:sample_rate"], m["captures"][0]["core:frequency"],
                        max_samples=10 ** 10, backend="numpy")
        em = Emission(source=cap, f_lo=915e6 - 5e4, f_hi=915e6 + 5e4)
        v = VER.verify(em)
        d = DEM.demod(em, v)
        assert v.verified and d.ok
        assert ladder(0.5, v, d)[0] == Level.CONFIRMED
        assert d.fields["packets_of_system"] >= 0.9 * d.fields["complete"] >= 10
        assert abs(d.fields["field_change_per_s"] + 32.0) < 0.05
        presets.append(d.fields["system_preset"])
    assert len(set(presets)) == 1                               # one system in every look (value not written here)
