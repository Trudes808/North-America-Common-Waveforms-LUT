"""P25 phase 1 from simulcast sites: the two modulations told apart, several sites at once, the carrier offset, and what does not leave the demodulator."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.backend import gpu_available
from nacw.core.dsp import dqpsk
from nacw.core.p25 import frames_verify as fv
from nacw.core.p25.frames_demod import without_subscribers
from nacw.core.types import StageRow
from nacw.stage2_verify.waveforms import p25_phase1_lsm as s2
from nacw.synth.waveforms import p25_phase1_lsm as tx
from nacw.synth.waveforms._base import add_noise, emission, frac_delay

LSM, C4 = registry.verifier("p25_phase1_lsm"), registry.verifier("p25_phase1")


@pytest.mark.parametrize("snr", (4.0, 10.0, 25.0))
def test_a_signal_is_one_modulation_or_the_other(snr):
    """20 records of each modulation: its own verifier takes it, the other's never, and says why."""
    for src, own, other in (("p25_phase1", C4, LSM), ("p25_phase1_lsm", LSM, C4)):
        n = 0
        for seed in range(20):
            c = registry.synth(src).case(np.random.default_rng(seed), snr)
            v, w = own.verify(emission(c)), other.verify(emission(c))
            n += v.verified
            assert not w.verified, f"{src} seed {seed}: {w.evidence}"
            if snr >= 10 and w.measurements["sync_hits"]:
                assert "sent as" in w.evidence
        assert n >= (14 if snr < 5 else 20)


def test_lsm_is_found_below_the_discriminator_s_limit():
    """At 2 dB in 12.5 kHz the differential detector verifies nearly every record; the discriminator misses most of C4FM there."""
    ok = [LSM.verify(emission(tx.SYNTH.case(np.random.default_rng(s), 2.0))).verified for s in range(30)]
    assert sum(ok) >= 27


@pytest.mark.parametrize("delay_us,down_db", ((40, 3.0), (60, 6.0), (80, 10.0)))
def test_two_sites(delay_us, down_db):
    """The second site's echo up to 80 us behind the first (0.38 symbol)."""
    one = copy.copy(tx.SYNTH)
    one.max_sites = 1
    n = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        x, truth = one.frames(rng)
        y = x + 10 ** (-down_db / 20) * frac_delay(x, delay_us * 1e-6 * one.fs) * np.exp(1j * (2 * np.pi * 3.0 * np.arange(len(x)) / one.fs + rng.uniform(0, 6)))
        c = one.case(rng, 20.0)
        c.iq, c.truth = add_noise(y, one.fs, one.bw_hz, 20.0, rng), truth
        v = LSM.verify(emission(c))
        n += bool(v.verified and one.check(truth, registry.demodulator("p25_phase1_lsm").demod(emission(c), v)))
    assert n >= 7


def test_carrier_offset_beyond_the_fourth_power_s_range():
    """The fourth power leaves the offset open by 1200 Hz; the mean turn of the signal settles it (on a recording two carriers in five lay beyond 600 Hz of the centroid)."""
    for f in (-1500.0, -900.0, 650.0, 1400.0):
        c = tx.SYNTH.case(np.random.default_rng(3), 15.0, f_off_hz=f)
        v = LSM.verify(emission(c))
        assert v.verified and abs(v.measurements["carrier_offset_hz"] - f) < 60


def test_mean_turn_and_burst_mask():
    t = np.arange(4800)
    y = np.exp(2j * np.pi * 0.01 * t)[None, :].astype(np.complex64)
    assert dqpsk.mean_turn(y, [4800])[0] == pytest.approx(2 * np.pi * 0.01, rel=1e-3)
    m = dqpsk.burst_mask(y[0], np.array([10, 100]), np.array([20, 200]))
    assert m.shape == (1, 4800) and int(m.sum()) == 110


def test_sync_waveforms_explain_themselves():
    """Every template has unit energy; no template of one bank is explained by the other bank beyond 0.93."""
    a, b = fv.sync_waveforms()
    assert np.allclose(np.linalg.norm(a, axis=1), 1) and np.allclose(np.linalg.norm(b, axis=1), 1)
    zero = len(fv.FIT_OFFSETS_HZ) + len(fv.FIT_OFFSETS_HZ) // 2                     # on time, no offset
    k = 3 * len(fv.FIT_OFFSETS_HZ)
    for bank, other in ((a, b), (b, a)):
        for i in range(zero, len(bank), k):
            assert (np.abs(other @ np.conj(bank[i])) ** 2).max() < 0.93


def test_no_unit_or_group_number_leaves():
    for seed in range(12):
        c = tx.SYNTH.case(np.random.default_rng(seed), 20.0)
        d = registry.demodulator("p25_phase1_lsm").demod(emission(c), LSM.verify(emission(c)))
        shown = str(d.fields) + d.evidence + str([(e.identity, e.stats) for e in d.events])
        assert d.ok and d.variant.startswith("P25 phase 1 LSM") and not any(f"'{k}'" in shown for k in ("tgid", "source", "source_id", "group", "group_a", "target", "raw", "mi", "llid"))
    assert without_subscribers({"a": [{"tgid": 1, "b": {"source": 2, "c": 3}}], "grants": 1}) == {"a": [{"b": {"c": 3}}]}


def test_a_frame_ends_where_the_carrier_does():
    """The record is searched as one piece: the event of a last frame ends at the carrier's end, not after the longest data unit."""
    x, _ = registry.synth("p25_phase1").frames(np.random.default_rng(1))
    s = copy.copy(tx.SYNTH)
    y, _ = s.frames(np.random.default_rng(1))
    y = np.concatenate([y, np.zeros(int(0.4 * s.fs), np.complex64)])
    end = np.flatnonzero(np.abs(y) > 0.05)[-1] / s.fs
    v = LSM.verify_iq(add_noise(y, s.fs, s.bw_hz, 20.0, np.random.default_rng(2), 1.0), s.fs, s.fc_hz)
    assert v.verified and max(e.t1 for e in v.events) <= end + 0.01


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="no GPU")
def test_rows_on_the_device_equal_the_host():
    import cupy as cp
    cs = [tx.SYNTH.case(np.random.default_rng(s), 8.0) for s in range(6)]
    rows = [StageRow(None, c.fc_hz, 0.0, len(c.iq)) for c in cs]
    dev = LSM.verify_rows([cp.asarray(c.iq) for c in cs], 48e3, rows)
    for c, r in zip(cs, dev):
        h = LSM.verify_iq(c.iq, 48e3, c.fc_hz)
        assert r.verified == h.verified and abs(r.log10_pfa - h.log10_pfa) < 0.3 and r.measurements["frame_syncs"] == h.measurements["frame_syncs"]


def test_a_sync_must_have_the_waveform_of_one():
    """Phase steps with the right bits and nothing of the sync's waveform (noise beside a clock line on a recording, 0.11 and 0.13 of the energy explained) are no sync."""
    c = tx.SYNTH.case(np.random.default_rng(1), 15.0)
    fe, found = s2.search(c.iq, c.fs)
    assert LSM._result(fe, *found, c.fc_hz).verified
    weak = [dict(h, e_c4fm=0.11 * h["energy"], e_cqpsk=0.13 * h["energy"]) for h in found[0]]
    r = LSM._result(fe, weak, *found[1:], c.fc_hz)
    assert not r.verified and r.log10_pfa is None and r.measurements["sync_hits"] == len(weak)
