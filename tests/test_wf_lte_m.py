"""LTE-M on the downlink: the boundary with lte_downlink, the PBCH-repetition test, and the on-air cells.

  * an LTE cell whose MIB says schedulingInfoSIB1-BR = 0 and whose PBCH is not repeated is not LTE-M: lte_m does not
    verify and its demodulator does not pass (the lte_downlink / lte_m pair is declared `overlaps`, so the registry's
    negative sets skip it and this file tests the boundary instead), also on the lte_downlink transmitter's own cells;
  * a repeated PBCH verifies even with schedulingInfoSIB1-BR = 0, but only SIB1-BR confirms;
  * the PBCH-repetition statistic: the exact Beta(M, 47 M) tail holds on noise and on LTE cells without repetition;
  * the transmitter's copies follow TS 36.211 Table 6.6.4-1 (a direct check of the grid);
  * the MIB decode is lte_downlink's (reused, not duplicated): the same fields and integrity bits;
  * on air (`data`): PCI 319 at 751 MHz (schedulingInfoSIB1-BR 7, PBCH repeated) and PCI 208 at 739 MHz
    (schedulingInfoSIB1-BR 13, no repetition) are LTE-M; PCI 340 at 889 MHz (schedulingInfoSIB1-BR 0) is not.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.lte import lte_m as LM
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import lte_m as s2
from nacw.stage3_demod.waveforms import lte_m as s3
from nacw.synth.waveforms import lte_m as sy
from nacw.synth.waveforms._base import emission, noise_only

OTA = Path("/srv/shared/Datasets/ARGUS/OOD_captures/OTA")


def _run(case):
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v) if v.verified else None
    return v, d, ladder(0.5, v, d)[0]


def test_lte_cell_without_sib1_br_or_repetition_is_not_lte_m():
    for seed in range(3):
        case = sy.SYNTH.case(np.random.default_rng(seed), 20.0, sib1_br=0, repetition=False)
        v, d, lvl = _run(case)
        assert not v.verified and lvl < Level.VERIFIED, v.evidence
        assert v.measurements.get("mib_ok") and v.measurements.get("sib1_br_scheduling") == 0
        alone = s3.DEMODULATOR.demod(emission(case), None)
        assert not alone.ok and "schedulingInfoSIB1-BR = 0" in alone.evidence


def test_lte_downlink_cells_never_confirm_lte_m_unless_their_mib_schedules_sib1_br():
    ld = registry.synth("lte_downlink")
    seen = {0: 0, 1: 0}
    for seed in range(10):
        case = ld.case(np.random.default_rng(4000 + seed), 20.0)
        v, d, lvl = _run(case)
        has = int(case.truth["sib1_br"] != 0)
        seen[has] += 1
        if has:
            assert lvl == Level.CONFIRMED and d.fields["sib1_br_scheduling"] == case.truth["sib1_br"], v.evidence
        else:
            assert lvl < Level.VERIFIED, v.evidence
    assert seen[0] and seen[1]


def test_repetition_alone_verifies_but_does_not_confirm():
    case = sy.SYNTH.case(np.random.default_rng(9), 20.0, sib1_br=0, repetition=True)
    v, d, lvl = _run(case)
    assert v.verified and v.measurements["pbch_repetition_log10_p"] < -100, v.evidence
    assert not d.ok and lvl == Level.VERIFIED


def test_repetition_statistic_null():
    """Noise and LTE cells without repetition: P(log10 p <= t) <= 10^t (+ a small sampling margin)."""
    lp = []
    rng = np.random.default_rng(5)
    for i in range(300):
        x = noise_only(19200 * 7, rng)
        r = LM.pbch_repetition(x, 1.92e6, [19200 * k + 300 for k in range(1, 6)], int(rng.integers(0, 504)), 0.0)
        lp.append(r["log10_p"])
    lp = np.array(lp)
    for t in (-1.0, -2.0):
        assert np.mean(lp <= t) <= 10 ** t + 0.03
    for seed in range(4):
        v, d, lvl = _run(sy.SYNTH.case(np.random.default_rng(100 + seed), 25.0, repetition=False))
        assert v.measurements["pbch_repetition_log10_p"] > -3, v.measurements


def test_transmitter_copies_follow_table_6_6_4_1():
    L = sys.modules[type(registry.synth("lte_downlink")).__module__]
    rng = np.random.default_rng(3)
    pci, n_rb, ports = 101, 25, 2
    grids = [L.lte_dl_frame_grid(pci, n_rb, ports, f, L.lte_mib_bits(n_rb, 0, 0, f, 5), rng) for f in range(3)]
    orig = [g.copy() for g in grids]
    sy.add_pbch_repetition(grids, pci, n_rb, ports)
    c0 = 6 * n_rb - 36
    free = (np.arange(72) % 3) != pci % 3
    for l, copies in LM.REPETITION_FDD.items():
        for i, ns, lp in copies:
            f = 2
            assert np.array_equal(grids[f - i][:, 7 * ns + lp, c0: c0 + 72][:, free], orig[f][:, 7 + l, c0: c0 + 72][:, free])
    assert np.array_equal(grids[2][:, 7: 11], orig[2][:, 7: 11])            # the core PBCH symbols are untouched


def test_mib_decode_is_lte_downlinks():
    case = sy.SYNTH.case(np.random.default_rng(21), 20.0)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v)
    dl = v.handoff["_search"]["lte_demod"]
    assert dl.waveform_id == "lte_downlink" and d.integrity_bits == dl.integrity_bits
    assert d.fields["sib1_br_scheduling"] == dl.fields["sib1_br_scheduling"] == case.truth["sib1_br"]


@pytest.mark.data
@pytest.mark.parametrize("look,fc,pci,sib,rep", [
    ("n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1", 751e6, 319, 7, True),
    ("n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1", 739e6, 208, 13, False),
    ("n320_cell850_downlink_869-894MHz_c881p5M_r25M_g55_ch1", 889e6, 340, 0, False)])
def test_on_air_lte_m(look, fc, pci, sib, rep):
    d = OTA / look
    if not d.is_dir():
        pytest.skip("OTA capture not found")
    from nacw.core.capture import CaptureIQ
    meta = json.loads(next(d.glob("*.sigmf-meta")).read_text())
    cap = CaptureIQ(next(d.glob("*.sigmf-data")), meta["global"]["core:datatype"], meta["global"]["core:sample_rate"],
                    meta["captures"][0]["core:frequency"])
    em = Emission(source=cap, f_lo=fc - 5e6, f_hi=fc + 5e6, t0=0.0, t1=0.1)
    v = s2.VERIFIER.verify(em)
    s = v.handoff["_search"]
    assert s["lte_demod"] is not None and s["lte_demod"].ok and s["lte_demod"].fields["pci"] == pci
    assert s["sib1_br"] == sib
    assert (s["repetition"]["log10_p"] <= -100) == rep
    d3 = s3.DEMODULATOR.demod(em, v)
    assert d3.ok == bool(sib) and v.verified == bool(sib or rep)
